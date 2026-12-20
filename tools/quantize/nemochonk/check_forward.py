#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""model.py held to the makers' fork, run in the fork's venv (vLLM importable).

    check_forward.py pieces [--device cpu|cuda]
        Each rounding point against the fork's own function on random inputs: on cuda its Triton kernels (the fused
        wide read / write + RMSNorm + MXFP8, the vendored chunked gated delta rule through `gated_delta_net_prefill`,
        the FP8 cache row writer, the sigmoid top-k router, the dense clamped squared ReLU); on both its torch forms
        (`compute_log_decay`, `RMSNormGated.forward_static`, `_expand_householder_updates`, `clamped_relu2`,
        `quantize_weight_to_mxfp8`, `dequantize_mxfp4_e8m0`, `_mxfp8_e4m3_quantize_torch`, vLLM's rms_norm, the
        torch router).
    check_forward.py blocks <snapshot> [--device ..] [--tokens 40] [--blocks 0,1,..] [--ids <json>]
        Block by block: model.Block (unrotated, so its products are the fork's; chunked and loop delta rule) against
        the same block composed from the fork's functions, on the streams model.py carries into that block. Run on
        the tiny model (tiny.py) and on one real block (`--blocks 6 --tokens 256`).
    check_forward.py served <snapshot> <served_logprobs.json> [--device cuda]
        The whole stack (rotated, as tuned, chunked delta rule, act_fp8 off: the fork's H100 path) on the samples
        whose prompt logprobs the served fork returned: per position the served top-1 against ours, the logprob of the
        served top-20 tokens, the max and mean difference.

Every line prints the largest absolute difference, the elements that differ and the largest difference in bf16
units of the reference's magnitude; a nonzero line names the rounding order it comes from.
"""
import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M  # noqa: E402


def fork():
    from vllm.models.mistral.mistral_large5.nvidia import gdp, moe, model as fm, wide_residual  # noqa: F401
    from vllm.model_executor.layers.layernorm import RMSNormGated
    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import dequantize_mxfp4_e8m0
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import _mxfp8_e4m3_quantize_torch
    from vllm.ir.ops.layernorm import rms_norm
    return dict(gdp=gdp, moe=moe, fm=fm, wr=wide_residual, RMSNormGated=RMSNormGated,
                mxfp4=dequantize_mxfp4_e8m0, mxfp8=_mxfp8_e4m3_quantize_torch, rms_norm=rms_norm)


def report(name: str, a: torch.Tensor, b: torch.Tensor, note: str = "") -> float:
    a, b = a.float(), b.float()
    d = (a - b).abs()
    mx = d.max().item() if d.numel() else 0.0
    ulp = (d / (b.abs().clamp_min(1e-30) * 2.0 ** -8)).max().item() if d.numel() else 0.0
    n = int((d > 0).sum())
    rel = mx / max(b.abs().max().item(), 1e-30)
    print(f"{name:<44} max {mx:.3e}  rel {rel:.2e}  differ {n}/{d.numel()}  bf16 units {ulp:.2f}"
          + (f"  ({note})" if mx and note else ""), flush=True)
    return mx


def mx8_deq(fk, x):
    q, s = fk["mxfp8"](x)
    sc = torch.exp2(s.float() - 127.0)
    return (q.float().view(*x.shape[:-1], -1, 32) * sc.unsqueeze(-1)).view(x.shape).to(x.dtype)


# ------------------------------------------------------------------------------------------------

def pieces(dev: str) -> None:
    fk = fork()
    g = torch.Generator().manual_seed(1)
    rn = lambda *s: torch.randn(*s, generator=g)
    T, D = 64, 256
    # gates
    A, dtb, dec = rn(24), rn(24) - 2, rn(T, 24).bfloat16()
    mine = -torch.exp(A) * F.softplus(dec.float() + dtb)
    report("compute_log_decay", mine, fk["gdp"].compute_log_decay(A, dec, dtb, None))
    # gated norm
    x, z, w = rn(T, 96).bfloat16(), rn(T, 96).bfloat16(), (1 + 0.1 * rn(96)).bfloat16()
    report("RMSNormGated (groups of 16)", M.rms_norm_gated(x, z, w, 1e-5, 16),
           fk["RMSNormGated"].forward_static(x, z, w, 1e-5, torch.bfloat16, 16, False, "silu"))
    # step layout
    q, k, v = rn(5, 2, 8), rn(5, 2, 3, 8), rn(5, 2, 3, 4)
    gg, be = rn(5, 2), rn(5, 2, 3)
    ref = fk["gdp"]._expand_householder_updates(q, k, v, gg, be)
    mine = M.expand_steps(q[None], k[None], v[None], gg[None], be[None])
    for nm, a, b in zip("qkvgb", mine, ref):
        report(f"expand steps: {nm}", a.transpose(1, 2), b)
    # squared ReLUs
    h = (rn(T, D) * 20).bfloat16()
    report("clamped_relu2 (expert, moe.py)", M.relu2_expert(h, 16.0), fk["moe"].clamped_relu2(h, 16.0))
    # FP8 weights, MXFP4 experts, MXFP8 activations, vLLM RMSNorm
    W = (rn(64, D) * 0.05).bfloat16()
    sc = torch.exp2(torch.ceil(torch.log2(W.float().view(64, -1, 32).abs().amax(-1) / 448)))
    qw, qs = fk["fm"].quantize_weight_to_mxfp8(W, sc)
    report("FP8 weight (quantize_weight_to_mxfp8)", M.fp8_weight(W, sc),
           fk["fm"].dequantize_fp8_weight_to_bf16(qw, qs).cpu())
    pk = torch.randint(0, 256, (16, 64), generator=g, dtype=torch.uint8)
    ps = torch.randint(110, 130, (16, 4), generator=g, dtype=torch.uint8)
    report("MXFP4 decode (dequantize_mxfp4_e8m0)", M.dequant_mxfp4(pk, ps), fk["mxfp4"](pk, ps, torch.bfloat16))
    a = (rn(T, D) * torch.exp2(rn(T, D) * 4)).bfloat16()
    report("MXFP8 activation vs the torch quantiser", M.mxfp8_act(a), mx8_deq(fk, a),
           "amax / 448 by a division and ceil(log2) there, by the reciprocal and the bits in the norm kernel")
    nw = (1 + 0.1 * rn(D)).bfloat16()
    report("vLLM RMSNorm (ir rms_norm)", M.rms_norm_vllm(a, nw, 1e-5), fk["rms_norm"](a, nw, 1e-5))
    # router, torch form (ties broken by torch.topk there)
    logits = rn(T, 32)
    logits[:, 11] = logits[:, 3]
    bias = rn(32) * 0.01
    bias[11] = bias[3]
    w_ref, id_ref = fk["moe"].sigmoid_bias_routing(None, logits, 4, True, router_biases=bias, routed_scale=3.16,
                                                   bias_space="score")
    ids, wts = route_logits(logits, bias, 4, 3.16)
    same = (ids.sort(-1).values == id_ref.long().sort(-1).values).all(-1)
    print(f"{'router (torch form): expert sets equal':<44} {int(same.sum())}/{T} rows", flush=True)
    if dev == "cuda":
        gpu_pieces(fk, g)


def route_logits(logits, bias, k, scale):
    keys = torch.sigmoid(logits) + bias
    keys = torch.where(torch.isnan(keys), torch.full_like(keys, float("inf")), keys)
    ids = torch.sort(keys, dim=-1, descending=True, stable=True).indices[:, :k]
    w = torch.sigmoid(logits.gather(1, ids))
    return ids, w / w.sum(-1, keepdim=True) * scale


def gpu_pieces(fk, g) -> None:
    from vllm.models.mistral.mistral_large5.nvidia import mlp, sparse_mqa_fp8_cache
    dev = "cuda"
    rn = lambda *s: torch.randn(*s, generator=g).to(dev)
    T, D = 300, 3072
    s = (rn(T, 3 * D) * 0.7).bfloat16()
    rl, ww, rr = rn(3), rn(3) - 1, rn(3) + 5
    nw = (1 + 0.1 * rn(D)).bfloat16()
    upd, ext = (rn(T, D) * 0.3).bfloat16(), (rn(T, D) * 0.3).bfloat16()
    op = torch.ops.vllm.mistral_large5_fused_wide_write_read_rms_norm
    _, out, qd, qsc, *_ = op(s, None, None, None, None, 0.0, rl, nw, 1e-5, True, True, None, None, 0.0, False, False)
    report("wide read + RMSNorm (Triton)", M.wide_read(s, rl, nw, 1e-5), out)
    new, out2, *_ = op(s, upd, ext, ww, rr, 0.1, rl, nw, 1e-5, True, False, None, None, 0.0, False, False)
    report("wide write, two halves (Triton)", M.wide_write(s, upd.float() + ext.float(), ww, rr, 0.1), new,
           "fp32 fma emulated in fp64: a double rounding")
    report("wide write then read (Triton)", M.wide_read(new, rl, nw, 1e-5), out2)
    # MXFP8 of the norm output: the swizzled scale bytes back to rows
    rows = torch.arange(T, device=dev)[:, None]
    grp = torch.arange(D // 32, device=dev)[None, :]
    off = (grp % 4) + (grp // 4) * 512 + (rows % 32) * 16 + ((rows % 128) // 32) * 4 + (rows // 128) * 128 * (D // 32)
    e8 = qsc[off].to(torch.int32)
    deq = (qd.float().view(T, -1, 32) * torch.exp2(e8.float() - 127).unsqueeze(-1)).view(T, D)
    report("MXFP8 of the norm output (Triton)", M.mxfp8_act(out), deq)
    # FP8 cache row
    kk, vv = (rn(T, 256) * 3).bfloat16(), (rn(T, 256) * 0.01).bfloat16()
    cache = torch.zeros(T, 1, 528, dtype=torch.uint8, device=dev)
    sparse_mqa_fp8_cache.write_fp8_rows(kk, vv, cache.view(T, 1, 528), torch.arange(T, device=dev))
    c = cache.view(T, 528)
    scl = c[:, 512:].contiguous().view(torch.float32)
    rk = (c[:, :256].view(torch.float8_e4m3fn).float().view(T, 2, 128) * scl[:, :2, None]).view(T, 256)
    rv = (c[:, 256:512].view(torch.float8_e4m3fn).float().view(T, 2, 128) * scl[:, 2:, None]).view(T, 256)
    report("FP8 cache row: K (Triton)", M.fp8_cache_row(kk), rk)
    report("FP8 cache row: V (Triton)", M.fp8_cache_row(vv), rv)
    # router kernel, ties planted
    logits = rn(T, 512)
    logits[:, 300] = logits[:, 7]
    bias = rn(512) * 0.01
    bias[300] = bias[7]
    w_ref, id_ref = fk["moe"].sigmoid_bias_topk(logits.contiguous(), bias.contiguous(), 10, 3.16, "score")
    ids, wts = route_logits(logits, bias, 10, 3.16)
    report("router ids (Triton, ties to the lower id)", ids.float(), id_ref.float())
    report("router weights (Triton)", wts, w_ref)
    # dense squared ReLU
    h = (rn(T, 4096) * 20).bfloat16()
    report("clamped_relu2 dense (Triton)", M.relu2_dense(h, 16.0), torch.ops.vllm.mistral_large5_clamped_relu2(h, 16.0))
    # the gated delta rule: the vendored chunked kernel against the loop and the chunk form
    Tg, H, N, K, V = 512, 24, 3, 128, 64
    q = M.l2norm_bf16(rn(Tg, H, K).bfloat16())
    k = M.l2norm_bf16(rn(Tg, H, N, K).bfloat16())
    v = rn(Tg, H, N, V).bfloat16()
    gl = -torch.rand(Tg, H, generator=g).to(dev) * 3
    beta = torch.rand(Tg, H, N, generator=g).to(dev)
    o_ref, _ = fk["gdp"].gated_delta_net_prefill(q.bfloat16(), k.bfloat16(), v, gl, beta,
                                                 torch.zeros(1, H, V, K, device=dev),
                                                 torch.tensor([0, Tg], dtype=torch.int32, device=dev))
    loop = M.gdn_loop(q[None], k[None], v[None].float(), gl[None], beta[None], K ** -0.5)[0]
    chunk = M.gdn_chunk(q[None], k[None], v[None].float(), gl[None], beta[None], K ** -0.5)[0]
    report("delta rule: loop vs vendored kernel", loop.to(torch.bfloat16), o_ref,
           "the kernel's WY chunks with bf16 intermediates against an fp32 loop")
    report("delta rule: chunk vs loop (fp32)", chunk, loop)


# ------------------------------------------------------------------------------------------------

def fork_block(fk, blk: M.Block, src_t: dict, s: torch.Tensor) -> torch.Tensor:
    """blk's arithmetic composed from the fork's functions (Triton on cuda, the torch forms on the CPU); s [1, T, 3D]."""
    cfg = blk.cfg
    dev = s.device
    cuda = dev.type == "cuda"
    s = s[0]
    T = s.shape[0]
    eps = cfg.eps
    t = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in src_t.items()}
    f32 = lambda n: t[n].float().contiguous()

    def read(streams, logit, w):
        if cuda:
            op = torch.ops.vllm.mistral_large5_fused_wide_write_read_rms_norm
            return op(streams, None, None, None, None, 0.0, logit, w, eps, True, False, None, None, 0.0, False, False)[1]
        return M.wide_read(streams, logit, w, eps)      # the kernel's form: `pieces --device cuda` holds it

    def write(streams, update, wl, rl, extra=None):
        if cuda:
            op = torch.ops.vllm.mistral_large5_fused_wide_write_read_rms_norm
            return op(streams, update, extra, wl, rl, cfg.max_forget, wl, t["attention_norm.weight"], eps, True,
                      False, None, None, 0.0, False, False)[0]
        return M.wide_write(streams, update.float() + (0 if extra is None else extra.float()), wl, rl,
                            cfg.max_forget)

    def fp8w(n):
        q, sc = fk["fm"].quantize_weight_to_mxfp8(t[n + ".weight"], t[n + ".qscale_weight"])
        return fk["fm"].dequantize_fp8_weight_to_bf16(q, sc)

    def act(x):
        return mx8_deq(fk, x) if blk.act_fp8 else x

    def relu2_dense(h):
        return torch.ops.vllm.mistral_large5_clamped_relu2(h.contiguous(), cfg.clamp) if cuda else M.relu2_dense(h, cfg.clamp)

    x = read(s, f32("attention_connection.reader.read_logit"), t["attention_norm.weight"])
    routed = None
    if blk.kind == "*E" or blk.kind == "ME":
        xs = read(s, f32("shortcut_moe_reader.read_logit"), t["shortcut_moe_pre_norm.weight"])
        logits = xs.float() @ t["gate.weight"].float().t()
        if cuda:
            wts, ids = fk["moe"].sigmoid_bias_topk(logits.contiguous(), f32("router_biases"), cfg.topk,
                                                    cfg.routed_scale, "score")
        else:
            wts, ids = fk["moe"].sigmoid_bias_routing(None, logits, cfg.topk, True, router_biases=t["router_biases"],
                                                      routed_scale=cfg.routed_scale, bias_space="score")
        lat = F.linear(xs, t["routed_expert_down_proj.weight"])
        acc = torch.zeros(T, cfg.latent, device=dev)
        for r in range(T):
            for j in range(cfg.topk):
                e = int(ids[r, j])
                w1 = fk["mxfp4"](t[f"experts.{e}.w1.weight"], t[f"experts.{e}.w1.weight_scale"], torch.bfloat16)
                w2 = fk["mxfp4"](t[f"experts.{e}.w2.weight"], t[f"experts.{e}.w2.weight_scale"], torch.bfloat16)
                h = fk["moe"].clamped_relu2(F.linear(act(lat[r:r + 1]), w1), cfg.clamp)
                acc[r] += wts[r, j] * F.linear(act(h).float(), w2.float())[0]
        rn_ = fk["rms_norm"](acc.to(torch.bfloat16), t["routed_expert_norm.weight"], eps)
        routed = F.linear(rn_, t["routed_expert_up_proj.weight"])
    if blk.kind[0] == "M":
        gd = blk.attention
        H, Hv, dk, dv, N = gd.dims
        W = lambda n: t[f"attention.{n}.weight"]
        qkvg = F.linear(x, torch.cat([W("wq"), W("wk"), W("wv"), W("wo_gate")]))
        db = F.linear(x, torch.cat([W("w_decay"), W("w_beta")]))
        mixed, gate = qkvg.split([H * dk + H * N * dk + Hv * N * dv, Hv * dv], -1)
        decay, beta_l = db.split([Hv, Hv * N], -1)
        cw = torch.cat([W("q_conv1d"), W("k_conv1d"), W("v_conv1d")])
        conv = F.conv1d(mixed.float().t()[None], cw.float()[:, None, :], padding=cfg.conv - 1, groups=cw.shape[0])
        mixed = F.silu(conv[0, :, :T].t()).to(torch.bfloat16)
        q, k, v = mixed.split([H * dk, H * N * dk, Hv * N * dv], -1)
        q, k, v = q.view(T, H, dk), k.view(T, H, N, dk), v.view(T, Hv, N, dv)
        gl = fk["gdp"].compute_log_decay(f32("attention.decay.A_log"), decay, f32("attention.decay.dt_bias"), None)
        beta = beta_l.float().sigmoid().view(T, Hv, N)
        if cuda:
            o, _ = fk["gdp"].gated_delta_net_prefill(q, k, v, gl, beta, torch.zeros(1, Hv, dv, dk, device=dev),
                                                     torch.tensor([0, T], dtype=torch.int32, device=dev))
        else:
            o = fla_loop(fk, q, k, v, gl, beta).to(torch.bfloat16)
        on = fk["RMSNormGated"].forward_static(o.reshape(T, -1), gate, t["attention.o_norm.weight"], eps,
                                               torch.bfloat16, dv, False, "silu")
        out = F.linear(on, W("wo"))
    else:
        xi = act(x)
        q = F.linear(xi, fp8w("attention.wq")).view(T, cfg.n_heads, cfg.head_dim).transpose(0, 1)
        kk = M.fp8_cache_row(F.linear(xi, fp8w("attention.wk")))
        vv = M.fp8_cache_row(F.linear(xi, fp8w("attention.wv")))
        sc = (q.float() @ kk.float().t()) * cfg.head_dim ** -0.5
        p = torch.softmax(sc.masked_fill(~torch.ones(T, T, dtype=torch.bool, device=dev).tril(), float("-inf")),
                          -1).to(torch.bfloat16)
        o = (p.float() @ vv.float()).to(torch.bfloat16).transpose(0, 1).reshape(T, -1)
        out = F.linear(act(o), fp8w("attention.wo"))
    s = write(s, out, f32("attention_connection.writer.write_logit"),
              f32("attention_connection.writer.discount.retention_logit"))
    if blk.ffn is None:
        return s[None]
    y = read(s, f32("ffn_connection.reader.read_logit"), t["ffn_norm.weight"])
    pre = "shared_experts" if routed is not None else "ffn.ffn"
    upd = F.linear(act(relu2_dense(F.linear(act(y), fp8w(pre + ".w1")))), fp8w(pre + ".w2"))
    s = write(s, routed if routed is not None else upd, f32("ffn_connection.writer.write_logit"),
              f32("ffn_connection.writer.discount.retention_logit"), upd if routed is not None else None)
    return s[None]


def fla_loop(fk, q, k, v, g, beta):
    """FLA's recurrent reference form on the fork's step layout (`_expand_householder_updates`), h [K, V], fp32;
    l2norm of q and k as the kernel's (bf16 out)."""
    qn, kn = M.l2norm_bf16(q).to(q.dtype), M.l2norm_bf16(k).to(k.dtype)
    qs, ks, vs, gs, bs = fk["gdp"]._expand_householder_updates(qn, kn, v, g, beta)
    qs, ks, vs, gs, bs = (z[0].float() for z in (qs, ks, vs, gs, bs))
    L, H, K = ks.shape
    h = torch.zeros(H, K, vs.shape[-1], device=q.device)
    out = []
    N = k.shape[2]
    for i in range(L):
        h = h * gs[i].exp()[:, None, None]
        vn = bs[i][:, None] * (vs[i] - (h * ks[i][:, :, None]).sum(1))
        h = h + ks[i][:, :, None] * vn[:, None, :]
        if i % N == N - 1:
            out.append((h * (qs[i] * K ** -0.5)[:, :, None]).sum(1))
    return torch.stack(out)


def blocks(snapshot: str, dev: str, ids: list[int] | None, T: int, token_ids: list[int] | None) -> None:
    fk = fork()
    cfg = M.Cfg.read(snapshot)
    src = M.Source(snapshot)
    want = ids if ids is not None else list(range(len(cfg.blocks)))
    g = torch.Generator().manual_seed(2)
    tok = torch.tensor(token_ids[:T]) if token_ids else torch.randint(0, cfg.vocab, (T,), generator=g)
    emb = src["tok_embeddings.weight"][tok].to(torch.bfloat16)
    s = emb.repeat(1, cfg.streams)[None].to(dev)
    for b in range(max(want) + 1):
        t = M.block_tensors(src, cfg, b)
        blk = M.Block(cfg, b, t, torch.bfloat16, rotate=False, act_fp8=b in want).to(dev)
        with torch.no_grad():
            if b in want:
                ref = fork_block(fk, blk, t, s)
                for core in ("chunk", "loop"):
                    blk.core = core
                    report(f"block {b} ({blk.kind}) {core} vs fork [{dev}]", blk(s), ref,
                           "the delta rule's summation order" + (" (fp32 loop against the kernel's bf16 WY chunks)"
                                                                 if dev == "cuda" else ""))
                blk.core = "chunk"
                rb = M.Block(cfg, b, t, torch.bfloat16, rotate=True, act_fp8=True).to(dev)
                report(f"block {b} ({blk.kind}) rotated vs unrotated", rb(s), blk(s),
                       "W R and x R each rounded to bf16") if blk.kind[0] == "M" else None
            blk.act_fp8 = False
            s = blk(s)
        del blk


def served(snapshot: str, path: str, dev: str) -> None:
    m = M.load(snapshot, act_fp8=False)
    head = M.Source(snapshot)["output.weight"].to(dev)
    for smp in json.load(open(path)):
        ids = torch.tensor(smp["ids"])[None]
        with torch.no_grad():
            s = ids
            st = m.embed[ids].to(torch.bfloat16).repeat(1, 1, m.nc.streams).to(dev)
            for layer in m.layers:
                layer.to(dev)
                st = layer(st)
                layer.to("cpu")
            h = m.final_hidden(st)[0]
            lp = torch.log_softmax(h.float() @ head.float().t(), -1)
        diffs, top_same, n = [], 0, 0
        for i, ent in enumerate(smp["prompt_logprobs"][1:]):
            if not ent:
                continue
            served_top = min(ent.items(), key=lambda kv: kv[1]["rank"])[0]
            top_same += int(int(served_top) == int(lp[i].argmax()))
            for tid, e in ent.items():
                diffs.append(abs(e["logprob"] - lp[i, int(tid)].item()))
            n += 1
        d = torch.tensor(diffs)
        print(f"served sample {smp['id']} ({ids.shape[1]} tokens): top-1 equal {top_same}/{n}, logprob of the served "
              f"top-20 max diff {d.max():.4f}, mean {d.mean():.5f}, p99 {d.quantile(0.99):.4f}", flush=True)
        del s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("pieces", "blocks", "served"))
    ap.add_argument("args", nargs="*")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tokens", type=int, default=40)
    ap.add_argument("--blocks")
    ap.add_argument("--ids", help="a json file of token ids (or served_logprobs.json: its first sample)")
    a = ap.parse_args()
    if a.mode == "pieces":
        pieces(a.device)
    elif a.mode == "blocks":
        tok = None
        if a.ids:
            j = json.load(open(a.ids))
            tok = j[0]["ids"] if isinstance(j, list) and isinstance(j[0], dict) else j
        blocks(a.args[0], a.device, [int(x) for x in a.blocks.split(",")] if a.blocks else None, a.tokens, tok)
    else:
        served(a.args[0], a.args[1], a.device)


if __name__ == "__main__":
    main()
