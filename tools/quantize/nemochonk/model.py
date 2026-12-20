#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""Mistral 5 Nano (NemoChonk-Nano-95B-A7B) as torch modules AutoRound can tune: the decoder stack of the release,
read from the makers' vLLM fork (`vllm/models/mistral/mistral_large5/nvidia/`), batched [B, T].

    cfg = Cfg.read(snapshot)                      # params.json
    m = load(snapshot, dtype=torch.bfloat16)      # the release's tensors; the gated-delta projections rotated
    streams = m(input_ids)                        # [B, T, 3 x 3072] residual streams after the last block
    h = m.final_hidden(streams)                   # the readout + norm (bf16); m.logits(h) in fp32

The arithmetic is the one the fork serves with, at its kernels' rounding points:
- residual: 3 bf16 streams; the token's embedding copied into each. A read is
  `mix = sum_s fma(bf16(sigmoid(read_logit_s)), x_s, mix)` in fp32, s ascending, then RMSNorm on bf16(mix):
  `bf16(x * rsqrt(mean(x^2) + eps) * w)` (wide_residual.py `_fused_wide_read_rms_norm_kernel`, `_rms_norm_store`).
  A write is `bf16(fma(update, 2 sigmoid(write_logit), x * (1 - max_forget sigmoid(-retention_logit))))` in fp32,
  an MoE's two halves summed in fp32 first (same kernel, `WRITE`, `EXTRA_UPDATE`). The block reads its mixer input
  and, with an MoE, the shortcut from the same streams before the mixer writes (model.py
  `MistralLarge5DecoderLayer.forward`).
- gated delta (gdp.py `MistralGDPAttention.forward`, `_forward_non_spec`, `gated_delta_net_prefill`): q, k (3 a
  token), v (3 a token) and the output gate from the normed input, the decay and beta logits from the same input,
  all bf16 GEMMs; the causal depthwise conv (kernel 4) over q|3k|3v with SiLU, fp32 inside, bf16 out;
  `g = -exp(A_log) softplus(decay + dt_bias)`, `beta = sigmoid(logit)` in fp32; q and k l2-normalised (eps 1e-6,
  rounded back to bf16 as the vendored kernel's l2norm_fwd does), q scaled by 128^-0.5; each token three
  delta-rule steps, the decay on the first only, the query reading the state after the third, state fp32;
  `o_norm(o * silu(gate))` over groups of 64 (vLLM `RMSNormGated`, fp32, bf16 out), then `wo`.
- sparse attention (sparse_mqa.py): q|k|v from the norm output, 16 query heads on 1 KV head of 256, no rotation,
  K / V through the FP8 cache row (one power-of-two scale a group of 128, rounded up; sparse_mqa_fp8_cache.py),
  scale 256^-0.5, softmax fp32, probabilities rounded to bf16 before the product with V, then `wo`. Every
  sequence is at most 2048 tokens (asserted): the indexer's top 2048 then keeps every earlier token, so the
  sparse attention is causal attention and the indexer is not computed.
- MoE (moe.py `MistralLatentMoE`): the router and the latent down projection read the normed shortcut; router
  logits in fp32, key `sigmoid(logit) + bias` (a NaN key first), top 10 with ties to the lower id, weights
  `sigmoid / sum x 3.16`; the latent (768) through each chosen expert (MXFP4 decoded exactly to bf16: the fork's
  `dequantize_mxfp4_e8m0`, even element in the low nibble), `relu(bf16(16 tanh(x / 16)))^2`, w2, the weighted sum
  in fp32, `routed_expert_norm` (vLLM RMSNorm: normalise in fp32, round, times the weight), `routed_expert_up_proj`;
  the shared expert (FP8) reads the normed post-mixer streams. Dense FFN (mlp.py): FP8 w1, `relu(16 tanh(x / 16))^2`
  in fp32 rounded once, FP8 w2.
- FP8 linears: the file's bf16 weight rounded at load to E4M3 with its power-of-two block scale (model.py
  `quantize_weight_to_mxfp8`), held as the exact bf16 product. With `act_fp8` (the default; the B200 kernels and
  the engine) the activation each FP8 linear and routed expert reads is rounded to MXFP8 (32 columns, a
  power-of-two scale rounded up from amax / 448, E4M3 round to nearest even, `_rms_norm_store`'s rule); the fork on
  an H100 serves those linears with unquantised activations (HummingMxfp8LinearKernel's fallback), which
  `act_fp8=False` reproduces.

The AutoRound path quantises only the gated-delta projections, held as nn.Linear in the rotated space: W' = W R
with R = blockdiag(H) over the input (H the orthonormal Hadamard of 128 of tools/quantize/qwen4exp/gptq_experts.py;
3072 = 24 x 128, 1536 = 12 x 128), fed x' = x R. The six projections that read the normed input share one
rotation of it; `wo` reads the rotated `o_norm` output. Everything else is a non-persistent buffer used through
F.linear, so AutoRound neither tunes nor exports it. `w_decay` and `w_beta` are one nn.Linear, `w_decay_beta` (rows
0..23 then 24..95; finalize.py splits it back); `keep_gates_bf16` holds that pair unrotated as a buffer (not
quantised).

The delta rule runs in a chunked form (`gdn_chunk`, the WY form of the gated delta rule over 64 steps, autograd
through torch) for AutoRound's backward; `gdn_loop` is the plain recurrent loop it is held to
(test_nemochonk_quant.py, `check.py`).
"""
from __future__ import annotations

import glob
import importlib.util
import json
import math
import os
import re
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_LEN = 2048                 # the indexer's top-k: at or below it the sparse attention is causal attention
GDP_LINEARS = ("wq", "wk", "wv", "wo_gate", "w_beta", "w_decay", "wo")
INPUT_LINEARS = ("wq", "wk", "wv", "wo_gate", "w_beta", "w_decay")   # read the normed input, one rotation
GATES = ("w_beta", "w_decay")
GATE_PAIR = "w_decay_beta"     # one nn.Linear of w_decay (rows 0..Hv-1) then w_beta: 24 + 72 = 96 rows, a multiple of
                               # 32 (AutoRound keeps a linear with 24 or 72 rows in bf16); the fork's own GEMM pairs them
CHUNK = 64


def _gptq_experts():
    spec = importlib.util.spec_from_file_location(
        "q4exp_gptq_experts", os.path.join(HERE, "..", "qwen4exp", "gptq_experts.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_GE = _gptq_experts()
hadamard, rot_block = _GE.hadamard, _GE.rot_block


def rot_last(x: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    """x [..., K] -> x @ blockdiag(H) over contiguous H-wide blocks (gptq_experts.rot_last)."""
    return _GE.rot_last(x, H)


def rotation(K: int) -> torch.Tensor:
    """The H block for an input width K: 128 when it divides K (the release: 3072, 1536), else the largest power of
    two dividing it (the tiny model)."""
    return hadamard(rot_block(K))


# ------------------------------------------------------------------------------------------------
# config and tensors

def parse_pattern(pattern: str) -> list[tuple[str, str | None, int, int | None]]:
    """layer_pattern.py `parse_hybrid_layer_pattern`: blocks of a mixer (M / *) and at most one feed-forward (- / E)
    right after it -> [(mixer, ffn, mixer sublayer, ffn sublayer)]."""
    out = []
    for i, s in enumerate(pattern):
        if s in "M*":
            out.append([s, None, i, None])
        elif s in "-E" and out and out[-1][1] is None:
            out[-1][1], out[-1][3] = s, i
        else:
            raise ValueError(f"unexpected {s!r} at {i} of {pattern!r}")
    return [tuple(b) for b in out]


def blocks_of_sublayers(pattern: str) -> list[int]:
    blocks, b = [], -1
    for s in pattern:
        if s in "M*":
            b += 1
        blocks.append(b)
    return blocks


@dataclass
class Cfg:
    dim: int
    eps: float
    pattern: str
    vocab: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    gdp_heads: int
    gdp_v_heads: int
    gdp_dk: int
    gdp_dv: int
    conv: int
    householder: int
    decay_lower_bound: float | None
    n_experts: int
    topk: int
    routed_scale: float
    latent: int
    expert_hidden: int
    clamp: float
    streams: int
    max_forget: float
    raw: dict

    @classmethod
    def from_params(cls, p: dict) -> "Cfg":
        g, m, wr = p["gdp"], p["moe"], p["residual"]["wide_residual"]
        if g["output_gate"] != "mamba2" or g["decay"]["activation"] != "softplus":
            raise NotImplementedError(f"gdp {g}")
        if m["renorm_strategy"] != "NORMALIZED_SIGMOID" or m["router_bias_space"] != "score":
            raise NotImplementedError(f"moe {m}")
        if p.get("ffn_type") != "squared_relu" or p.get("nope") != "nope" or wr["wide_embedding"]:
            raise NotImplementedError("the forward covers squared-ReLU FFNs, no rotary embedding, no wide embedding")
        return cls(dim=p["dim"], eps=p["norm_eps"], pattern=p["hybrid_layer_pattern"], vocab=p["vocab_size"],
                   n_heads=p["n_heads"], n_kv_heads=p["n_kv_heads"], head_dim=p["head_dim"],
                   gdp_heads=g["n_qk_heads"], gdp_v_heads=g["n_v_heads"], gdp_dk=g["qk_head_dim"],
                   gdp_dv=g["v_head_dim"], conv=g["conv_kernel_size"], householder=g["num_householder"],
                   decay_lower_bound=g["decay"]["lower_bound"], n_experts=m["num_experts"],
                   topk=m["num_experts_per_tok"], routed_scale=m["routed_scale"], latent=m["expert_latent_dim"],
                   expert_hidden=m["expert_hidden_dim"], clamp=p["squared_relu_tanh_clamp_scale"],
                   streams=wr["num_residuals"], max_forget=wr["retention"]["max_forget"], raw=p)

    @classmethod
    def read(cls, snapshot: str) -> "Cfg":
        with open(os.path.join(snapshot, "params.json")) as f:
            return cls.from_params(json.load(f))

    @property
    def blocks(self):
        return parse_pattern(self.pattern)


class Source:
    """The release's tensors by name, read lazily from its consolidated safetensors."""

    def __init__(self, snapshot: str):
        from safetensors import safe_open
        idx = os.path.join(snapshot, "consolidated.safetensors.index.json")
        if os.path.isfile(idx):
            with open(idx) as f:
                wm = json.load(f)["weight_map"]
            files = sorted(set(wm.values()))
        else:
            files = [os.path.basename(p) for p in sorted(glob.glob(os.path.join(snapshot, "consolidated*.safetensors")))]
            wm = {}
        self.snapshot = snapshot
        self.handles = {fn: safe_open(os.path.join(snapshot, fn), "pt") for fn in files}
        if not wm:
            wm = {n: fn for fn, h in self.handles.items() for n in h.keys()}
        self.map = wm
        self._mm, self._hdr = {}, {}

    def mapped(self, n) -> torch.Tensor:
        """Tensor n without a copy: a read-only view of the file's page cache (the kernel may drop and re-read it,
        so the 48 GB of packed experts never hold host memory beside AutoRound's activation cache)."""
        import mmap
        import struct
        import warnings
        fn = self.map[n]
        if fn not in self._mm:
            with open(os.path.join(self.snapshot, fn), "rb") as f:
                size = struct.unpack("<Q", f.read(8))[0]
                self._hdr[fn] = (8 + size, json.loads(f.read(size)))
                self._mm[fn] = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        base, hdr = self._hdr[fn]
        e = hdr[n]
        dt = {"U8": torch.uint8, "BF16": torch.bfloat16, "F32": torch.float32}[e["dtype"]]
        a, b = e["data_offsets"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")          # the buffer is read-only; nothing writes to it
            t = torch.frombuffer(self._mm[fn], dtype=torch.uint8, count=b - a, offset=base + a)
        return t.view(dt).view(e["shape"])

    def __contains__(self, n):
        return n in self.map

    def __getitem__(self, n) -> torch.Tensor:
        return self.handles[self.map[n]].get_tensor(n)

    def names(self, prefix: str) -> list[str]:
        return sorted(n for n in self.map if n.startswith(prefix))


def block_tensors(src: Source, cfg: Cfg, b: int) -> dict[str, torch.Tensor]:
    """Block b's tensors, names relative to their `layers.<sublayer>.` (a dense FFN's own index, an MoE's under its
    mixer's: model.py `map_ml5_weight_name` with `blocks_of_sublayers`); the routed experts mapped, not read."""
    sub = blocks_of_sublayers(cfg.pattern)
    out = {}
    for s in [i for i, bb in enumerate(sub) if bb == b]:
        p = f"layers.{s}."
        for n in src.names(p):
            rel = n[len(p):]
            if rel in out:
                raise ValueError(f"block {b}: {rel} twice")
            out[rel] = src.mapped(n) if ".experts." in n else src[n]
    return out


# ------------------------------------------------------------------------------------------------
# rounding points

E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def dequant_mxfp4(weight: torch.Tensor, scale: torch.Tensor, dtype=torch.bfloat16) -> torch.Tensor:
    """mxfp4_utils.py `dequantize_mxfp4_e8m0`: uint8 [..., K/2] (even element in the low nibble) and E8M0 bytes
    [..., K/32] -> [..., K], scaled in fp32 (exact), cast to dtype."""
    lut = torch.tensor(E2M1, dtype=torch.float32, device=weight.device)
    w = weight.view(torch.uint8)
    v = torch.stack((lut[(w & 0xF).int()], lut[(w >> 4).int()]), -1).view(*scale.shape, 32)
    s = (scale.to(torch.int32) << 23).view(torch.float32)          # 2^(e - 127); e = 0 is 2^-127 as a denormal
    s = torch.where(scale == 0, torch.full_like(s, 2.0 ** -127), s)
    return (v * s.unsqueeze(-1)).view(*w.shape[:-1], -1).to(dtype)


def fp8_weight(weight: torch.Tensor, qscale: torch.Tensor) -> torch.Tensor:
    """model.py `quantize_weight_to_mxfp8` then the exact dequantisation: bf16 [N, K] / fp32 scale [N, K/32]
    (powers of two) clamped to +-448, E4M3 round to nearest even, times the scale -> bf16 (exact)."""
    m, n = qscale.shape
    bm, bn = weight.shape[0] // m, weight.shape[1] // n
    s = qscale.float().view(m, 1, n, 1)
    q = (weight.view(m, bm, n, bn) / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (q.float() * s).reshape(weight.shape).to(torch.bfloat16)


def mxfp8_act(x: torch.Tensor) -> torch.Tensor:
    """wide_residual.py `_rms_norm_store` QUANTIZE: per 32 columns, e8m0 = the exponent of amax * (1/448) rounded up
    (a nonzero mantissa rounds up; a denormal only above half), capped at 254; x * 2^(127 - e8m0) clamped to +-448,
    E4M3 round to nearest even; returned dequantised (exact in bf16) in x's dtype."""
    sh = x.shape
    y = x.float().reshape(*sh[:-1], sh[-1] // 32, 32)
    bits = (y.abs().amax(-1) * (1.0 / 448.0)).view(torch.int32)
    exp, man = (bits >> 23) & 0xFF, bits & 0x7FFFFF
    up = (man != 0) & ((exp != 0) | (man > 0x400000))
    e8 = torch.clamp(exp + up.to(torch.int32), max=254)
    inv = torch.where(e8 == 0, torch.zeros_like(y[..., 0]), ((254 - e8) << 23).view(torch.float32))
    q = torch.clamp(y * inv.unsqueeze(-1), -448.0, 448.0).to(torch.float8_e4m3fn).float()
    scale = torch.where(e8 == 0, torch.zeros_like(inv), (e8 << 23).view(torch.float32))   # 2^(e8 - 127)
    return (q * scale.unsqueeze(-1)).reshape(sh).to(x.dtype)


def fp8_cache_row(x: torch.Tensor) -> torch.Tensor:
    """sparse_mqa_fp8_cache.py `_write_fp8_rows_kernel` and its read back: per 128 values, scale = amax / 448 rounded
    up to a power of two (bits + 0x7FFFFF masked to the exponent), x / scale clamped to +-448 as E4M3, times the
    scale; returned in x's dtype (exact in bf16)."""
    sh = x.shape
    y = x.float().reshape(*sh[:-1], sh[-1] // 128, 128)
    s = (y.abs().amax(-1) / 448.0).view(torch.int32)
    s = ((s + 0x7FFFFF) & 0x7F800000).view(torch.float32)
    inv = torch.where(s == 0, torch.zeros_like(s), 1.0 / s)
    q = torch.clamp(y * inv.unsqueeze(-1), -448.0, 448.0).to(torch.float8_e4m3fn).float()
    return (q * s.unsqueeze(-1)).reshape(sh).to(x.dtype)


def _fma(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """fp32 fma(a, b, c) with one rounding: the product of two fp32 values is exact in fp64."""
    return (a.double() * b.double() + c.double()).float()


def sigmoid32(x: torch.Tensor) -> torch.Tensor:
    """1 / (1 + exp(-x)) in fp32 (the kernels' `div_rn(1, 1 + exp(-logit))`)."""
    return 1.0 / (1.0 + torch.exp(-x.float()))


def wide_read(streams: torch.Tensor, read_logit: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """The fused read + RMSNorm: streams [..., S x D] bf16 -> bf16 [..., D]."""
    S = read_logit.numel()
    xs = streams.unflatten(-1, (S, -1))
    f = sigmoid32(read_logit).to(streams.dtype).float()
    mix = torch.zeros(xs.shape[:-2] + xs.shape[-1:], dtype=torch.float32, device=streams.device)
    for s in range(S):
        mix = _fma(f[s].expand_as(mix), xs[..., s, :].float(), mix)
    x = mix.to(w.dtype).float()
    var = (x * x).sum(-1, keepdim=True) / x.shape[-1]
    return (x * torch.rsqrt(var + eps) * w.float()).to(w.dtype)


def wide_write(streams: torch.Tensor, update: torch.Tensor, write_logit: torch.Tensor,
               retention_logit: torch.Tensor, max_forget: float) -> torch.Tensor:
    """The fused write: `update` fp32 (an MoE's halves already summed in fp32) -> new bf16 streams."""
    S = write_logit.numel()
    xs = streams.unflatten(-1, (S, -1))
    write = (sigmoid32(write_logit) * 2.0).view(S, 1)
    retention = _fma(sigmoid32(-retention_logit.float()), torch.tensor(-max_forget, dtype=torch.float32),
                     torch.tensor(1.0)).view(S, 1)
    out = _fma(update.float().unsqueeze(-2), write.to(update.device), xs.float() * retention.to(update.device))
    return out.to(streams.dtype).flatten(-2)


def rms_norm_vllm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """vLLM RMSNorm (`ir.ops.layernorm.rms_norm`): normalise in fp32, round to the weight's dtype, times the weight."""
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (y.to(w.dtype) * w).to(x.dtype)


def rms_norm_gated(x: torch.Tensor, z: torch.Tensor, w: torch.Tensor, eps: float, group: int) -> torch.Tensor:
    """vLLM `RMSNormGated.forward_static`, norm_before_gate False, SiLU: rms_norm(x * silu(z)) over groups."""
    y = x.float() * F.silu(z.float())
    g = y.unflatten(-1, (-1, group))
    g = g * torch.rsqrt(g.pow(2).mean(-1, keepdim=True) + eps)
    return (g.flatten(-2) * w.float()).to(x.dtype)


def l2norm_bf16(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """The vendored l2norm_fwd: x * rsqrt(sum x^2 + eps) in fp32, stored in x's dtype; returned as fp32."""
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).sum(-1, keepdim=True) + eps)).to(x.dtype).float()


def causal_conv_silu(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """causal_conv1d_fn with SiLU, a fresh state: x [B, T, C] bf16, w [C, W] -> bf16 [B, T, C];
    out[t] = silu(sum_j w[:, j] x[t - (W - 1) + j]) in fp32."""
    B, T, C = x.shape
    W = w.shape[1]
    xp = F.pad(x.float(), (0, 0, W - 1, 0))
    acc = torch.zeros(B, T, C, dtype=torch.float32, device=x.device)
    for j in range(W):
        acc = acc + xp[:, j:j + T] * w[:, j].float()
    return F.silu(acc).to(x.dtype)


# ------------------------------------------------------------------------------------------------
# the gated delta rule: three steps a token

def expand_steps(q, k, v, g, beta):
    """Per token q [B, T, H, K], k [B, T, H, N, K], v [B, T, H, N, V], g [B, T, H], beta [B, T, H, N] -> the steps
    (gdp.py `_expand_householder_updates`) as [B, H, T N, .]: the decay on a token's first step, q on its last."""
    B, T, H, N, K = k.shape
    qs = q.new_zeros(B, T, N, H, K)
    qs[:, :, -1] = q
    gs = g.new_zeros(B, T, N, H)
    gs[:, :, 0] = g
    ks = k.transpose(2, 3).reshape(B, T * N, H, K)
    vs = v.transpose(2, 3).reshape(B, T * N, H, v.shape[-1])
    bs = beta.transpose(2, 3).reshape(B, T * N, H)
    tr = lambda t: t.transpose(1, 2)
    return tr(qs.reshape(B, T * N, H, K)), tr(ks), tr(vs), tr(gs.reshape(B, T * N, H)), tr(bs)


def gdn_loop(q, k, v, g, beta, scale: float):
    """The plain recurrent form in fp32: per step S <- S exp(g); S <- S + beta (v - S k) k^T; o = S q scale.
    Inputs as `gdn_chunk`'s; returns o [B, T, H, V] fp32 (the read after each token's last step)."""
    qs, ks, vs, gs, bs = expand_steps(q.float(), k.float(), v.float(), g.float(), beta.float())
    B, H, L, K = ks.shape
    V = vs.shape[-1]
    N = k.shape[3]
    S = torch.zeros(B, H, V, K, dtype=torch.float32, device=q.device)
    out = []
    for t in range(L):
        S = S * torch.exp(gs[:, :, t])[..., None, None]
        kt = ks[:, :, t]
        u = (vs[:, :, t] - torch.einsum("bhvk,bhk->bhv", S, kt)) * bs[:, :, t, None]
        S = S + u[..., None] * kt[..., None, :]
        if t % N == N - 1:
            out.append(torch.einsum("bhvk,bhk->bhv", S, qs[:, :, t] * scale))
    return torch.stack(out, 1)


def gdn_chunk(q, k, v, g, beta, scale: float, chunk: int = CHUNK):
    """The same recurrence over chunks of `chunk` steps (the WY form of the chunked gated delta rule, fp32, plain
    torch so autograd runs through it). Within a chunk, with c the cumulative log decay and D[i, j] = exp(c_i - c_j):
    the corrections u solve (I + tril_-1(diag(beta) K K^T o D)) u = diag(beta) (V - exp(c) K S^T) (a unit lower
    triangular solve); the reads are q_i (exp(c_i) S + sum_{j<=i} D[i, j] u_j k_j^T); the state leaves the chunk as
    exp(c_last) S + sum_j exp(c_last - c_j) u_j k_j^T. Steps past the end are padded with k = v = beta = g = 0 (no
    update, no decay). q [B, T, H, K], k [B, T, H, N, K], v [B, T, H, N, V], g [B, T, H] log decays, beta
    [B, T, H, N]; returns o [B, T, H, V] fp32."""
    qs, ks, vs, gs, bs = expand_steps(q.float(), k.float(), v.float(), g.float(), beta.float())
    B, H, L, K = ks.shape
    V = vs.shape[-1]
    N = k.shape[3]
    pad = (-L) % chunk
    if pad:
        qs, ks, vs = (F.pad(t, (0, 0, 0, pad)) for t in (qs, ks, vs))
        gs, bs = F.pad(gs, (0, pad)), F.pad(bs, (0, pad))
    n = (L + pad) // chunk
    qs, ks, vs = (t.reshape(B, H, n, chunk, t.shape[-1]) for t in (qs, ks, vs))
    gs, bs = gs.reshape(B, H, n, chunk), bs.reshape(B, H, n, chunk)
    c = gs.cumsum(-1)
    D = torch.exp((c[..., :, None] - c[..., None, :]).tril()).tril()          # [.., i, j], 0 above the diagonal
    eye = torch.eye(chunk, dtype=torch.float32, device=q.device)
    kk = ks @ ks.transpose(-1, -2)
    lower = (bs[..., :, None] * kk * D).tril(-1)
    T_ = torch.linalg.solve_triangular(eye + lower, eye.expand_as(lower), upper=False, unitriangular=True)
    wv = T_ @ (bs[..., None] * vs)                                   # u = wv - wk S^T
    wk = T_ @ (bs[..., None] * torch.exp(c)[..., None] * ks)
    qk = (qs @ ks.transpose(-1, -2)) * D                              # [.., i, j], j <= i
    qd = qs * torch.exp(c)[..., None]
    tail = torch.exp(c[..., -1:] - c)[..., None] * ks               # exp(c_last - c_j) k_j
    S = torch.zeros(B, H, V, K, dtype=torch.float32, device=q.device)
    outs = []
    for i in range(n):
        u = wv[:, :, i] - wk[:, :, i] @ S.transpose(-1, -2)          # [B, H, C, V]
        outs.append(qd[:, :, i] @ S.transpose(-1, -2) + qk[:, :, i] @ u)
        S = S * torch.exp(c[:, :, i, -1])[..., None, None] + u.transpose(-1, -2) @ tail[:, :, i]
    o = torch.stack(outs, 2).reshape(B, H, n * chunk, V)[:, :, :L]
    o = o[:, :, N - 1::N] * scale
    return o.transpose(1, 2)


GDN_CORE = {"chunk": gdn_chunk, "loop": gdn_loop}


# ------------------------------------------------------------------------------------------------
# modules

def _buf(m: nn.Module, name: str, t: torch.Tensor):
    m.register_buffer(name, t, persistent=False)


def _conn(m: nn.Module, prefix: str, t: dict, writer: bool):
    """A connection's logits as fp32 buffers (the fork's fp32 parameters, loaded from the file's bf16)."""
    _buf(m, prefix + "_read", t[prefix + ("_connection.reader.read_logit" if writer else "_reader.read_logit")].float())
    if writer:
        _buf(m, prefix + "_write", t[prefix + "_connection.writer.write_logit"].float())
        _buf(m, prefix + "_retention", t[prefix + "_connection.writer.discount.retention_logit"].float())


class GDP(nn.Module):
    def __init__(self, cfg: Cfg, t: dict, dtype, keep_gates_bf16: bool, rotate: bool = True):
        super().__init__()
        self.cfg, self.keep_gates = cfg, keep_gates_bf16
        D, H, Hv, dk, dv, N = cfg.dim, cfg.gdp_heads, cfg.gdp_v_heads, cfg.gdp_dk, cfg.gdp_dv, cfg.householder
        Ho = Hv * dv
        _buf(self, "R_in", rotation(D) if rotate else torch.eye(1))
        _buf(self, "R_out", rotation(Ho) if rotate else torch.eye(1))
        self.rotate = rotate
        for n in ("wq", "wk", "wv", "wo_gate", GATE_PAIR, "wo"):
            if n == GATE_PAIR:
                w = torch.cat([t["attention.w_decay.weight"], t["attention.w_beta.weight"]])
                if keep_gates_bf16:
                    _buf(self, n, w.to(dtype))
                    continue
            else:
                w = t[f"attention.{n}.weight"]
            R = self.R_out if n == "wo" else self.R_in
            lin = nn.Linear(w.shape[1], w.shape[0], bias=False, dtype=dtype)
            lin.weight.data = (rot_last(w.float(), R) if rotate else w.float()).to(dtype)
            setattr(self, n, lin)
        _buf(self, "conv_w", torch.cat([t["attention.q_conv1d.weight"], t["attention.k_conv1d.weight"],
                                        t["attention.v_conv1d.weight"]], 0).to(dtype))
        _buf(self, "A_log", t["attention.decay.A_log"].float())
        _buf(self, "dt_bias", t["attention.decay.dt_bias"].float())
        _buf(self, "o_norm", t["attention.o_norm.weight"].to(dtype))
        self.dims = (H, Hv, dk, dv, N)

    def rot(self, x, R):
        return rot_last(x.float(), R).to(x.dtype) if self.rotate else x

    def proj(self, n: str, x: torch.Tensor, xr: torch.Tensor) -> torch.Tensor:
        """Linear n of the normed input (rotated xr for a tuned linear, the plain x for a bf16 gate buffer). A tuned
        linear runs under bf16 autocast: AutoRound's wrapper may hold its fake-quantised weight in fp32, the product
        is the bf16 GEMM the card's dequantised weight gives."""
        if self.keep_gates and n == GATE_PAIR:
            return F.linear(x, getattr(self, n))
        with torch.autocast(xr.device.type, dtype=torch.bfloat16):
            return getattr(self, n)(xr).to(xr.dtype)

    def forward(self, x: torch.Tensor, core: str = "chunk") -> torch.Tensor:
        H, Hv, dk, dv, N = self.dims
        B, T, _ = x.shape
        xr = self.rot(x, self.R_in)
        q, k, v = (self.proj(n, x, xr) for n in ("wq", "wk", "wv"))
        gate = self.proj("wo_gate", x, xr)
        decay, beta_logit = self.proj(GATE_PAIR, x, xr).split([Hv, Hv * N], -1)
        mixed = causal_conv_silu(torch.cat([q, k, v], -1), self.conv_w)
        q, k, v = mixed.split([H * dk, H * N * dk, Hv * N * dv], -1)
        g = -torch.exp(self.A_log) * F.softplus(decay.float() + self.dt_bias)
        if self.cfg.decay_lower_bound is not None:
            g = g.clamp_min(self.cfg.decay_lower_bound)
        beta = torch.sigmoid(beta_logit.float()).view(B, T, Hv, N)
        qn = l2norm_bf16(q.view(B, T, H, dk))
        kn = l2norm_bf16(k.view(B, T, H, N, dk))
        o = GDN_CORE[core](qn, kn, v.view(B, T, Hv, N, dv), g, beta, dk ** -0.5).to(x.dtype)
        o = rms_norm_gated(o.reshape(B, T, Hv * dv), gate, self.o_norm, self.cfg.eps, dv)
        return self.proj("wo", None, self.rot(o, self.R_out)).to(o.dtype)


def _lin(x: torch.Tensor, w: torch.Tensor, act_fp8: bool) -> torch.Tensor:
    """An FP8 linear (weight already the exact bf16 of its E4M3 rounding), its input rounded to MXFP8 if act_fp8."""
    return F.linear(mxfp8_act(x) if act_fp8 else x, w)


def relu2_dense(x: torch.Tensor, clamp: float) -> torch.Tensor:
    """mlp.py `_clamped_relu2_kernel`: relu(clamp tanh(x / clamp))^2 in fp32, rounded once."""
    c = clamp * torch.tanh(x.float() * (1.0 / clamp))
    return torch.relu(c).square().to(x.dtype)


def relu2_expert(x: torch.Tensor, clamp: float) -> torch.Tensor:
    """moe.py `clamped_relu2`: clamp tanh(x / clamp) rounded to bf16, then relu and the square (exact in fp32, one
    rounding)."""
    c = (clamp * torch.tanh(x.float() / clamp)).to(x.dtype)
    return torch.relu(c.float()).square().to(x.dtype)


class SparseAttn(nn.Module):
    def __init__(self, cfg: Cfg, t: dict, dtype):
        super().__init__()
        self.cfg = cfg
        for n in ("wq", "wk", "wv", "wo"):
            _buf(self, n, fp8_weight(t[f"attention.{n}.weight"], t[f"attention.{n}.qscale_weight"]).to(dtype))

    def forward(self, x: torch.Tensor, act_fp8: bool) -> torch.Tensor:
        c = self.cfg
        B, T, _ = x.shape
        assert T <= MAX_LEN, f"sequence of {T} tokens: the sparse attention is causal attention only up to {MAX_LEN}"
        xi = mxfp8_act(x) if act_fp8 else x
        q = F.linear(xi, self.wq).view(B, T, c.n_heads, c.head_dim).transpose(1, 2)
        k = fp8_cache_row(F.linear(xi, self.wk)).view(B, T, c.n_kv_heads, c.head_dim).transpose(1, 2)
        v = fp8_cache_row(F.linear(xi, self.wv)).view(B, T, c.n_kv_heads, c.head_dim).transpose(1, 2)
        s = (q.float() @ k.float().transpose(-1, -2)) * (c.head_dim ** -0.5)
        mask = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        p = torch.softmax(s.masked_fill(~mask, float("-inf")), -1).to(x.dtype)
        o = (p.float() @ v.float()).to(x.dtype).transpose(1, 2).reshape(B, T, -1)
        return _lin(o, self.wo, act_fp8)


class DenseFFN(nn.Module):
    def __init__(self, cfg: Cfg, t: dict, dtype):
        super().__init__()
        self.clamp = cfg.clamp
        for n in ("w1", "w2"):
            _buf(self, n, fp8_weight(t[f"ffn.ffn.{n}.weight"], t[f"ffn.ffn.{n}.qscale_weight"]).to(dtype))

    def forward(self, x, act_fp8):
        return _lin(relu2_dense(_lin(x, self.w1, act_fp8), self.clamp), self.w2, act_fp8)


class MoE(nn.Module):
    def __init__(self, cfg: Cfg, t: dict, dtype):
        super().__init__()
        self.cfg = cfg
        _buf(self, "gate", t["gate.weight"].to(dtype))
        _buf(self, "bias", t["router_biases"].float())
        _buf(self, "down", t["routed_expert_down_proj.weight"].to(dtype))
        _buf(self, "up", t["routed_expert_up_proj.weight"].to(dtype))
        _buf(self, "lnorm", t["routed_expert_norm.weight"].to(dtype))
        for n in ("w1", "w2"):
            _buf(self, "s" + n, fp8_weight(t[f"shared_experts.{n}.weight"], t[f"shared_experts.{n}.qscale_weight"]).to(dtype))
        # the packed experts are plain attributes, not buffers: Module.to() leaves them where they are (mapped from
        # the file), and `experts(device, dtype)` keeps one block's dequantised copy on the device at a time
        self.packed = [tuple(t[f"experts.{e}.{n}"] for n in ("w1.weight", "w1.weight_scale", "w2.weight",
                                                            "w2.weight_scale")) for e in range(cfg.n_experts)]
        self._dev = None

    _resident = None        # the MoE whose experts sit on the device

    def experts(self, device: torch.device, dtype) -> list:
        """Each expert's (w1 in dtype, w2 in fp32), dequantised once for the block: on the device one block's experts
        at a time (512 x (6.3 MB w1 + 12.6 MB w2) = 9.7 GB on the GPU), on the CPU each call."""
        deq = lambda e: (dequant_mxfp4(e[0], e[1], dtype), dequant_mxfp4(e[2], e[3], dtype).float())
        if device.type == "cpu":
            return [deq(e) for e in self.packed]
        if self._dev is None or self._dev[0] != device:
            if MoE._resident is not None and MoE._resident is not self:
                MoE._resident._dev = None
                torch.cuda.empty_cache()
            self._dev = (device, [deq(tuple(x.to(device, non_blocking=True) for x in e)) for e in self.packed])
            MoE._resident = self
        return self._dev[1]

    def route(self, xs: torch.Tensor):
        """The router: fp32 logits, key sigmoid + bias (a NaN key first), top-k ties to the lower id, weights
        sigmoid / sum x routed_scale. xs [N, D] -> ids [N, k], weights [N, k] fp32."""
        logits = xs.float() @ self.gate.float().t()
        keys = torch.sigmoid(logits) + self.bias
        keys = torch.where(torch.isnan(keys), torch.full_like(keys, float("inf")), keys)
        ids = torch.sort(keys, dim=-1, descending=True, stable=True).indices[:, :self.cfg.topk]
        w = torch.sigmoid(logits.gather(1, ids))
        return ids, w / w.sum(-1, keepdim=True) * self.cfg.routed_scale

    def routed(self, xs: torch.Tensor, act_fp8: bool) -> torch.Tensor:
        """The routed half from the normed shortcut xs [N, D] -> bf16 [N, D] (its weights take no gradient: the
        routed experts read the block's input, not the mixer's output)."""
        c = self.cfg
        ids, w = self.route(xs)
        lat = F.linear(xs, self.down)
        lat_in = mxfp8_act(lat) if act_fp8 else lat
        acc = torch.zeros(lat.shape, dtype=torch.float32, device=xs.device)
        flat = ids.flatten()
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=c.n_experts).tolist()
        start = 0
        weights = self.experts(xs.device, lat.dtype)
        for e, cnt in enumerate(counts):
            if not cnt:
                continue
            sel = order[start:start + cnt]
            start += cnt
            rows = sel // c.topk
            w1, w2 = weights[e]
            h = relu2_expert(F.linear(lat_in[rows], w1), c.clamp)
            y = F.linear((mxfp8_act(h) if act_fp8 else h).float(), w2)    # fp32 until the weighted sum
            acc.index_add_(0, rows, y * w.flatten()[sel, None])
        r = rms_norm_vllm(acc.to(lat.dtype), self.lnorm, c.eps)
        return F.linear(r, self.up)

    def shared(self, x, act_fp8):
        return _lin(relu2_dense(_lin(x, self.sw1, act_fp8), self.cfg.clamp), self.sw2, act_fp8)


class Block(nn.Module):
    """A decoder block: a mixer (gated delta or sparse attention) and at most one feed-forward (dense or MoE)."""

    def __init__(self, cfg: Cfg, b: int, t: dict, dtype, keep_gates_bf16: bool = False, rotate: bool = True,
                 act_fp8: bool = True):
        super().__init__()
        self.cfg, self.b, self.act_fp8, self.core = cfg, b, act_fp8, "chunk"
        mixer, ffn, self.mixer_sub, self.ffn_sub = cfg.blocks[b]
        self.kind = mixer + (ffn or "")
        _conn(self, "attention", t, True)
        _buf(self, "attention_norm", t["attention_norm.weight"].to(dtype))
        self.attention = GDP(cfg, t, dtype, keep_gates_bf16, rotate) if mixer == "M" else SparseAttn(cfg, t, dtype)
        self.ffn = None
        if ffn:
            _conn(self, "ffn", t, True)
            _buf(self, "ffn_norm", t["ffn_norm.weight"].to(dtype))
            self.ffn = MoE(cfg, t, dtype) if ffn == "E" else DenseFFN(cfg, t, dtype)
            if ffn == "E":
                _conn(self, "shortcut_moe", t, False)
                _buf(self, "shortcut_norm", t["shortcut_moe_pre_norm.weight"].to(dtype))

    _cache: dict = {}       # (block, sample fingerprint) -> routed half; one block's entries at a time
    _cache_block = None
    CACHE_MAX = 1024        # AutoRound's 960 samples (12.6 MB each at 2048 x 3072 bf16, on the device)

    def routed_cached(self, xs: torch.Tensor) -> torch.Tensor:
        """The routed half reads only the block's input, which stays the same for a sample through all of the
        block's tuning iterations; it is computed once per sample (xs [B, T, D]) and kept. A sample is known by its
        normed input's first channel at every position (its bytes)."""
        if xs.dim() != 3 or self.cfg.dim != xs.shape[-1]:
            return self.ffn.routed(xs.flatten(0, -2), self.act_fp8).view_as(xs)
        if Block._cache_block is not self:
            Block._cache.clear()
            Block._cache_block = self
        keys = [(xs.shape[1], xs[b, :, 0].contiguous().view(torch.int16).cpu().numpy().tobytes())
                for b in range(xs.shape[0])]
        miss = [b for b, k in enumerate(keys) if k not in Block._cache]
        if miss:
            r = self.ffn.routed(xs[miss].flatten(0, -2), self.act_fp8).view(len(miss), *xs.shape[1:])
            for j, b in enumerate(miss):
                if len(Block._cache) >= self.CACHE_MAX:
                    Block._cache.pop(next(iter(Block._cache)))
                Block._cache[keys[b]] = r[j]
        return torch.stack([Block._cache[k] for k in keys])

    def forward(self, hidden_states: torch.Tensor, *args, **kw) -> torch.Tensor:
        """AutoRound runs a block under bf16 autocast; every rounding point here is explicit, so autocast is off
        inside (the tuned linears turn it back on for their own GEMM)."""
        with torch.autocast(hidden_states.device.type, enabled=False):
            return self._forward(hidden_states)

    def _forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        c, s = self.cfg, hidden_states
        x = wide_read(s, self.attention_read, self.attention_norm, c.eps)
        routed = None
        if isinstance(self.ffn, MoE):
            xs = wide_read(s, self.shortcut_moe_read, self.shortcut_norm, c.eps)
            with torch.no_grad():
                routed = self.routed_cached(xs)
        if isinstance(self.attention, GDP):
            out = self.attention(x, self.core)
        else:
            out = self.attention(x, self.act_fp8)
        s = wide_write(s, out.float(), self.attention_write, self.attention_retention, c.max_forget)
        if self.ffn is None:
            return s
        y = wide_read(s, self.ffn_read, self.ffn_norm, c.eps)
        if routed is not None:
            update = routed.float() + self.ffn.shared(y, self.act_fp8).float()
        else:
            update = self.ffn(y, self.act_fp8).float()
        return wide_write(s, update, self.ffn_write, self.ffn_retention, c.max_forget)


def _calib_classes():
    from transformers import PretrainedConfig, PreTrainedModel

    class CalibConfig(PretrainedConfig):
        model_type = "nemochonk_calib"

    class NemoChonkCalib(PreTrainedModel):
        config_class = CalibConfig
        base_model_prefix = "nemochonk_calib"
        _no_split_modules = ["Block"]

        def __init__(self, config, cfg: Cfg, blocks: list[Block], embed: torch.Tensor, readout: dict):
            super().__init__(config)
            self.nc = cfg
            self.layers = nn.ModuleList(blocks)
            _buf(self, "embed", embed)
            for k, v in readout.items():
                _buf(self, k, v)

        def forward(self, input_ids=None, attention_mask=None, use_cache=None, **_):
            """`attention_mask` is AutoRound's bookkeeping; the blocks are causal, a right pad never reaches a real
            token."""
            assert input_ids.shape[-1] <= MAX_LEN, f"{input_ids.shape[-1]} tokens: at most {MAX_LEN}"
            s = self.embed[input_ids.to(self.embed.device)].to(self.embed.dtype)
            s = s.repeat(*([1] * (s.dim() - 1)), self.nc.streams)
            for layer in self.layers:
                s = layer(s.to(next(layer.buffers()).device))
            return s

        def final_hidden(self, streams):
            return wide_read(streams, self.readout_logit.to(streams.device), self.final_norm.to(streams.device),
                             self.nc.eps)

    return CalibConfig, NemoChonkCalib


def load(snapshot: str, dtype=torch.bfloat16, keep_gates_bf16: bool = False, rotate: bool = True,
         act_fp8: bool = True, blocks: list[int] | None = None):
    """The calibration model with the release's tensors (blocks: a subset for checks; default every block)."""
    CalibConfig, NemoChonkCalib = _calib_classes()
    cfg = Cfg.read(snapshot)
    src = Source(snapshot)
    ids = range(len(cfg.blocks)) if blocks is None else blocks
    mods = [Block(cfg, b, block_tensors(src, cfg, b), dtype, keep_gates_bf16, rotate, act_fp8) for b in ids]
    config = CalibConfig(hidden_size=cfg.dim, num_hidden_layers=len(mods), vocab_size=cfg.vocab,
                         rms_norm_eps=cfg.eps, tie_word_embeddings=False)
    readout = {"readout_logit": src["wide_residual_readout.read_logit"].float(),
               "final_norm": src["norm.weight"].to(dtype)}
    m = NemoChonkCalib(config, cfg, mods, src.mapped("tok_embeddings.weight"), readout)
    return m.eval()


def export_name(cfg: Cfg, name: str) -> str:
    """The calibration model's `layers.<block>.attention.<linear>` -> the release's `layers.<sublayer>.attention.
    <linear>` (a gated-delta mixer's sublayer)."""
    m = re.match(r"^layers\.(\d+)\.attention\.(.+)$", name)
    if not m:
        raise ValueError(f"{name}: not a gated-delta projection")
    return f"layers.{cfg.blocks[int(m[1])][2]}.attention.{m[2]}"


def gdp_blocks(cfg: Cfg) -> list[int]:
    return [b for b, blk in enumerate(cfg.blocks) if blk[0] == "M"]
