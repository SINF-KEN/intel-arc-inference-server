#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""d1-Omni-2B's and d1-2B's text model as torch modules AutoRound can tune: tools/oracle/d1_ref.py's
`D1Text.forward`, one module a layer, its linears `nn.Linear`s.

    text = d1_ref.D1Text(snapshot, torch.float32)
    m = build(text)                                   # the same weights, fused as D1Text fuses them
    hidden = m(input_ids, attention_mask, state, question)   # = text.forward(...), bitwise

The linears are the ones d1 serves and the engine fuses: a conv layer's `conv.in_proj` (B, C, x) and
`conv.out_proj`, an attention layer's `self_attn.qkvg` (q||k||v||gate, one input) and `self_attn.o_proj`, every
layer's `feed_forward.w13` (w1||w3) and `feed_forward.w2`. Per-channel weights and one quantised row a token make
the fused linear's int8 the separate linears' int8, column for column. The embedding, the norms, the conv taps and
the attention are parameters outside any linear and stay as loaded; there is no head module (d1 reads the tied
embedding at slot rows only).

`fold(m)` is the l0-int8 pass's rotation folded in: every linear's weight becomes W R_K (fp64 product, stored in the
weight's dtype) over K zero-extended to a multiple of 1024, and a forward pre-hook turns the linear's input x into
x R_K - R_K = D_K blockdiag(H_1024) / 32, D_K the std::mt19937(K) signs of src/runtime/prefill/int8_signs.h, in
pf_quant_had's order (signs, the FWHT per 1024 block, x 1/32; tools/oracle/int8_sim.py's pieces). y = x W^T =
(x R)(W R)^T since R R^T = I, so the folded model computes the same outputs up to rounding.
"""
from __future__ import annotations

import os
import sys

import torch
import torch.nn.functional as F
from torch import nn

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from tools.oracle import d1_ref as ref  # noqa: E402
from tools.oracle.int8_sim import fwht_blocks, int8_signs  # noqa: E402

ROT_BLOCK = 1024


def padded_k(K: int) -> int:
    """runtime/buffer_sizes.h int8_padded_k: K rounded up to whole 1024-k rotation blocks."""
    return (K + ROT_BLOCK - 1) // ROT_BLOCK * ROT_BLOCK


_SIGNS: dict = {}


def rotate(x: torch.Tensor, K: int) -> torch.Tensor:
    """x [..., K] -> x R_K [..., padded_k(K)] in fp32 (fp64 for an fp64 x): zero-extended, times D_K, the FWHT per
    1024 block, x 1/32."""
    Kq = padded_k(K)
    work = torch.float64 if x.dtype == torch.float64 else torch.float32
    key = (Kq, x.device, work)
    if key not in _SIGNS:
        _SIGNS[key] = int8_signs(Kq).to(device=x.device, dtype=work)
    v = F.pad(x.to(work), (0, Kq - K)) * _SIGNS[key]
    return fwht_blocks(v) * (1.0 / 32.0)


def _rotate_input(module, args):
    return (rotate(args[0], module.b70_k).to(args[0].dtype), *args[1:])


def fold(model) -> None:
    """Every linear of `model.linears()` to W R_K with its input rotated by a pre-hook, in place (the module objects
    stay: AutoRound has already attached its per-layer settings to them). Idempotent."""
    for lin in model.linears().values():
        if hasattr(lin, "b70_k"):
            continue
        K = lin.in_features
        w = lin.weight.detach()   # the product in fp64 on the CPU (a card may have no fp64)
        lin.weight.data = rotate(w.cpu().double(), K).to(dtype=w.dtype, device=w.device)
        lin.in_features = padded_k(K)
        lin.b70_k = K
        lin.register_forward_pre_hook(_rotate_input, prepend=True)


class Weight(nn.Module):
    """A tensor outside any linear (norm weight, conv taps, embedding table) kept under its checkpoint name."""

    def __init__(self, t: torch.Tensor):
        super().__init__()
        self.weight = nn.Parameter(t, requires_grad=False)


def linear(w: torch.Tensor) -> nn.Linear:
    with torch.device("meta"):
        lin = nn.Linear(w.shape[1], w.shape[0], bias=False)
    lin.weight = nn.Parameter(w, requires_grad=False)
    return lin


def rope_tables(freq: torch.Tensor, t: int, dtype, device):
    """`D1Text.tables` for one layer kind: cos and sin [1, T, head_dim], rounded to the run's dtype."""
    emb = torch.arange(t)[None, :, None].float() * freq
    emb = torch.cat((emb, emb), dim=-1)
    return (emb.cos() * 1.0).to(dtype).to(device), (emb.sin() * 1.0).to(dtype).to(device)


class Conv(nn.Module):
    def __init__(self, w: dict, p: str):
        super().__init__()
        self.in_proj = linear(w[p + "in_proj.weight"])
        self.conv = Weight(w[p + "conv.weight"])
        self.out_proj = linear(w[p + "out_proj.weight"])

    def forward(self, x, pad):
        """`D1Text.conv`."""
        if pad is not None:
            x = (x * pad[:, :, None]).to(x.dtype)
        bcx = self.in_proj(x).transpose(-1, -2)
        b, c, x = bcx.chunk(3, dim=-2)
        y = b * x
        if pad is not None:
            y = y * pad[:, None, :].to(y.dtype)
        taps = self.conv.weight[:, 0]
        y = F.conv1d(F.pad(y.to(taps.dtype), (taps.shape[-1] - 1, 0)), taps[:, None], groups=y.shape[1]).to(y.dtype)
        y = (c * y).transpose(-1, -2).contiguous()
        return self.out_proj(y)


class Attention(nn.Module):
    def __init__(self, w: dict, p: str, text):
        super().__init__()
        self.qkvg = linear(w[p + "qkvg"])
        self.o_proj = linear(w[p + "o_proj.weight"])
        self.q_norm = Weight(w[p + "q_norm.weight"])
        self.k_norm = Weight(w[p + "k_norm.weight"])
        self.heads, self.kv, self.head_dim, self.eps = text.heads, text.kv, text.head_dim, text.eps

    def forward(self, x, cos, sin, sliding, window, state, question, real):
        """`D1Text.attention`."""
        b, t, _ = x.shape
        q, k, v, gate = self.qkvg(x).split(
            [self.heads * self.head_dim, self.kv * self.head_dim, self.kv * self.head_dim, self.heads], dim=-1)
        q = ref.rms(q.view(b, t, -1, self.head_dim), self.q_norm.weight, self.eps).transpose(1, 2)
        k = ref.rms(k.view(b, t, -1, self.head_dim), self.k_norm.weight, self.eps).transpose(1, 2)
        v = v.view(b, t, -1, self.head_dim).transpose(1, 2)
        cos, sin = cos[:, None].float(), sin[:, None].float()
        q = ((q.float() * cos) + (ref.rotate_half(q.float()) * sin)).to(q.dtype)
        k = ((k.float() * cos) + (ref.rotate_half(k.float()) * sin)).to(k.dtype)
        scale = self.head_dim ** -0.5
        if sliding:
            if t <= window:
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale, enable_gqa=True)
            else:
                o = ref.windowed(q, k, v, window, scale)
        else:
            starts = range(0, t, ref.CHUNK) if t > ref.CHUNK else (0,)
            o = torch.cat([F.scaled_dot_product_attention(
                q[:, :, s:s + ref.CHUNK], k, v, scale=scale, enable_gqa=True,
                attn_mask=ref.set_mask(s, min(ref.CHUNK, t - s), state, question, real).to(q.device))
                for s in starts], dim=2)
        o = (o.transpose(1, 2) * torch.sigmoid(gate).unsqueeze(-1)).reshape(b, t, -1).contiguous()
        return self.o_proj(o)


class FeedForward(nn.Module):
    def __init__(self, w: dict, p: str, ff: int):
        super().__init__()
        self.w13 = linear(w[p + "w13"])
        self.w2 = linear(w[p + "w2.weight"])
        self.ff = ff

    def forward(self, x):
        gate, up = self.w13(x).split(self.ff, dim=-1)
        return self.w2(F.silu(gate) * up)


class Layer(nn.Module):
    """One iteration of `D1Text.forward`'s layer loop."""

    def __init__(self, text, i: int):
        super().__init__()
        w, p = text.w, f"layers.{i}."
        self.kind = text.kinds[i]
        for norm in ("operator_norm", "ffn_norm", "post_operator_norm", "post_ffn_norm"):
            setattr(self, norm, Weight(w[p + norm + ".weight"]))
        if self.kind == "conv":
            self.conv = Conv(w, p + "conv.")
        else:
            self.self_attn = Attention(w, p + "self_attn.", text)
            self.freq = text.rope[self.kind]   # a plain attribute: a dtype cast of the model leaves it fp32
        self.feed_forward = FeedForward(w, p + "feed_forward.", text.c.intermediate_size)
        self.eps, self.window, self.sandwich = text.eps, text.window, text.sandwich

    def forward(self, hidden_states, state=None, question=None, mask=None):
        """`hidden_states` [B, T, D]; `state` [B] each row's state length, `question` [B, T] each token's question
        (-1 on the state and the padding), `mask` [B, T] 1 on real tokens."""
        x = hidden_states
        real = mask.bool()
        pad = None if real.all() else mask
        h = ref.rms(x, self.operator_norm.weight, self.eps)
        if self.kind == "conv":
            h = self.conv(h, pad)
        else:
            cos, sin = rope_tables(self.freq, x.shape[1], x.dtype, x.device)
            h = self.self_attn(h, cos, sin, self.kind == "sliding_attention", self.window, state.cpu(),
                               question.cpu(), real.cpu())
        if self.sandwich:
            h = ref.rms(h, self.post_operator_norm.weight, self.eps)
        x = h + x
        f = self.feed_forward(ref.rms(x, self.ffn_norm.weight, self.eps))
        if self.sandwich:
            f = ref.rms(f, self.post_ffn_norm.weight, self.eps)
        return x + f


def _classes():
    from transformers import PretrainedConfig, PreTrainedModel

    class D1CalibConfig(PretrainedConfig):
        model_type = "d1_text_calib"

    class D1Calib(PreTrainedModel):
        config_class = D1CalibConfig
        base_model_prefix = "d1_text_calib"
        _no_split_modules = ["Layer"]

        def __init__(self, config, text):
            super().__init__(config)
            self.embed_tokens = Weight(text.w["embed_tokens.weight"])
            self.layers = nn.ModuleList(Layer(text, i) for i in range(len(text.kinds)))
            self.embedding_norm = Weight(text.w["embedding_norm.weight"])
            self.eps = text.eps
            self._linears = {}
            for i, layer in enumerate(self.layers):
                mixer = {"conv.in_proj": layer.conv.in_proj, "conv.out_proj": layer.conv.out_proj} \
                    if layer.kind == "conv" else {"self_attn.qkvg": layer.self_attn.qkvg,
                                                  "self_attn.o_proj": layer.self_attn.o_proj}
                for n, lin in {**mixer, "feed_forward.w13": layer.feed_forward.w13,
                               "feed_forward.w2": layer.feed_forward.w2}.items():
                    self._linears[f"layers.{i}.{n}"] = lin

        def linears(self) -> dict:
            """Every quantised linear by its engine name, the module objects themselves (an AutoRound wrapper
            around one keeps the same object as `orig_layer`)."""
            return dict(self._linears)

        def forward(self, input_ids=None, attention_mask=None, state=None, question=None, use_cache=None, **_):
            """`D1Text.forward`: the final-normed hidden states of right-padded rows."""
            if attention_mask is None:
                attention_mask = torch.ones_like(input_ids)
            x = F.embedding(input_ids, self.embed_tokens.weight)
            for layer in self.layers:
                x = layer(x, state=state, question=question, mask=attention_mask)
            return ref.rms(x, self.embedding_norm.weight, self.eps)

    return D1CalibConfig, D1Calib


def blocks(model) -> list[list[str]]:
    """AutoRound's `to_quant_block_names`: the decoder layers, tuned in order."""
    return [[f"layers.{i}" for i in range(len(model.layers))]]


def build(text):
    """The calibration model over `text`'s tensors (shared, not copied), in `text`'s dtype."""
    D1CalibConfig, D1Calib = _classes()
    c = text.c
    config = D1CalibConfig(
        hidden_size=c.hidden_size, intermediate_size=c.intermediate_size, num_hidden_layers=len(text.kinds),
        num_attention_heads=text.heads, num_key_value_heads=text.kv, head_dim=text.head_dim,
        vocab_size=c.vocab_size, rms_norm_eps=text.eps, tie_word_embeddings=False)
    return D1Calib(config, text).eval()
