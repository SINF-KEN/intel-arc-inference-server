#!/usr/bin/env python3
"""the vision tower's new kernels (src/kernels/vision/*.cl) on the CPU through PoCL, against transformers' own steps.

Two phases, because the references need torch and the kernels need an OpenCL CPU runtime:

  1. references (the b70-vis venv: torch, transformers 5.26, safetensors; no OpenCL), per oracle case of
     tools/oracle/qwen4_vision_ref.py - the real block-0 / merger weights and the oracle's real activations:

       vision_pocl.py refs --weights <snapshot dir | visual.safetensors> --config <snapshot dir | config.json> \\
                           --oracle <oracle dir> --work <work dir> [--cases small,tall,wide]

  2. kernels (a throwaway container with PoCL and pyopencl; nothing else is installed on the host):

       docker build -t vis-pocl - <<'EOF'
       FROM ubuntu:24.04
       ENV DEBIAN_FRONTEND=noninteractive
       RUN apt-get update && apt-get install -y --no-install-recommends pocl-opencl-icd ocl-icd-libopencl1 \\
           python3-pyopencl python3-numpy && rm -rf /var/lib/apt/lists/*
       EOF
       docker run --rm -v <repo>:/repo:ro -v <work dir>:/work vis-pocl \\
           python3 /repo/tools/probe/vision_pocl.py run --repo /repo --work /work [--cases small,tall,wide] [--attn-heads 16]

A third command, `tower`, runs the whole tower on the CPU the way runtime::vision::VisionTower lays it out - the
weights transposed and zero-padded for pf_gemm, the GEMMs in 2,048-row chunks (`--chunk`) over padded buffers at their
pitches, the norm output reused for the attention output - with these kernels and numpy matmuls standing in for
pf_gemm, and prints the gap to the oracle's bf16 and fp32 runs that tests/runtime/qwen4_vision_test.cc judges:

       docker run --rm -v <repo>:/repo:ro -v <oracle dir>:/oracle:ro -v <visual.safetensors dir>:/w:ro vis-pocl \
           python3 /repo/tools/probe/vision_pocl.py tower --repo /repo --oracle /oracle --weights /w/visual.safetensors \
           [--cases small,tall] [--chunk 2048] [--attn vis_attn]

(the walk launches vis_flash_attn, with NaN in the q, k, v rows no patch wrote; `--attn vis_attn` walks the reference
attention instead)

`run` builds every source with the same options and -D defines as src/kernels/vision/CMakeLists.txt gives its
binary (the defines are read from that file; -cl-intel-256-GRF-per-thread is ocloc's and is left out), launches it
on the reference's inputs and prints, per kernel and case: elements, the share bit-equal to the reference, the
largest bf16-ulp distance, the largest absolute error, and that error relative to the reference's largest value.
Exit 1 if a kernel is over its bar. The GEMM is not here (pf_gemm is DPAS): the fp32 sums a GEMM leaves in C are made
in torch from the bf16 operands, so each kernel sees the inputs it gets on the card.

vis_flash_attn uses Intel's 2D block reads and matrix multiply-add, which PoCL does not have: the probe puts
tools/probe/intel_matrix_emu.h (the same builtins in plain OpenCL C over PoCL's sub-groups, with the hardware's
zero fill outside a surface and a loud failure when a call breaks the 2D block rules) in front of its source and
runs it, launch for launch, beside vis_attn on the same inputs: q, k, v in a buffer of pad256(n) rows whose every
row outside the frame being run is NaN or infinity, an output of sentinels (nothing outside the frame's rows and the
heads run may change), the oracle's frames and, for the grids of 400 to 1,000 patches, four frames of 108, 252,
n - 364 and 4 patches. It is judged against fp32 attention (the oracle's, or numpy in float64 for the four frames),
against torch's bf16 attention and against vis_attn. The emulation sums in the order of the loop in it, not the
card's, so this proves the kernel's layout, masking and logic, not its bits on the card.

The bars (bf16 ulps of the reference, over the elements at least 1% of the largest; every element also within 2^-7 of
the largest): the layer norm, the epilogues and the rope kernel differ from torch only where an fp32 sum, a
transcendental or a different summation order lands on the other side of a bf16 rounding tie: 1 ulp (the embed's two
roundings, of the position sum and of the add: 2). The attention is held to an fp32 sdpa on the same bf16 q, k, v (the
exact reference) at 1 ulp; torch's bf16 sdpa rounds its softmax weights to bf16 and is itself several ulps from that
(the "(sdpa bf16 vs fp32)" line), so against it the bar is 4. vis_flash_attn rounds its softmax weights to bf16
too: it is held to 6 ulps of the fp32 attention and of vis_attn, to 4 of torch's bf16 attention, and to a mean of 0.25
ulp (FLASH_* below).
"""
import argparse
import importlib.util
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = "small,tall,wide"


def bf16_to_f32(a):
    return (a.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16(f):
    u = np.ascontiguousarray(f, dtype=np.float32).view(np.uint32)
    return ((u + ((u >> 16) & 1) + 0x7FFF) >> 16).astype(np.uint16)


def bf16_key(a):
    a = a.astype(np.int32)
    return np.where(a & 0x8000, -(a & 0x7FFF), a)


def pad(v, m):
    return (v + m - 1) // m * m


def kernel_source(repo, src):
    """The text of src/kernels/vision/<src>; a kernel that uses the Intel matrix extensions gets tools/probe/
    intel_matrix_emu.h in front of it (the kernel itself includes no emulation)."""
    text = open(os.path.join(repo, "src/kernels/vision", src)).read()
    if "intel_sub_group_" in text:
        text = open(os.path.join(HERE, "intel_matrix_emu.h")).read() + "\n" + text
    return text


def flash_shape(repo):
    """(sub-groups a work-group, query rows a work-group) of vis_flash_attn, from its source; the host's must agree."""
    text = open(os.path.join(repo, "src/kernels/vision/vis_flash_attn.cl")).read()
    rb, nsg = (int(re.search(r"#define %s (\d+)" % n, text).group(1)) for n in ("RB", "NSG"))
    header = open(os.path.join(repo, "src/kernels/vision/vision_kernels.h")).read()
    host = int(re.search(r"kFlashQueries = (\d+)", header).group(1))
    assert host == 8 * rb * nsg, "kFlashQueries (%d) is not 8 * RB * NSG (%d)" % (host, 8 * rb * nsg)
    return nsg, 8 * rb * nsg


# ---------------------------------------------------------------------------------------------------------------
# phase 1: the references


def make_refs(args):
    import json
    import torch
    import torch.nn.functional as F
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeVisionConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeVisionModel, apply_rotary_pos_emb_vision
    from transformers.vision_utils import get_vision_position_ids

    spec = importlib.util.spec_from_file_location("qwen4_vision_ref", os.path.join(HERE, "..", "oracle", "qwen4_vision_ref.py"))
    oracle = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(oracle)

    cfg_path = args.config if args.config.endswith(".json") else os.path.join(args.config, "config.json")
    vcfg = Qwen4MoeVisionConfig(**json.load(open(cfg_path))["vision_config"])
    vcfg._attn_implementation = "sdpa"
    model = Qwen4MoeVisionModel(vcfg).eval()
    model.load_state_dict({k: v.float() for k, v in oracle.load_visual_state(args.weights).items()}, strict=True)
    model = model.to(torch.bfloat16)
    blk, merger, pe = model.blocks[0], model.merger, model.patch_embed
    bf = torch.bfloat16

    def raw(path, shape):
        return np.fromfile(path, dtype=np.uint16).reshape(shape)

    def tobf(a):
        return torch.from_numpy(a.astype(np.int16)).view(bf)

    def save(d, name, t):
        t = t.detach().contiguous()
        np.save(os.path.join(d, name), t.view(torch.int16).numpy().view(np.uint16) if t.dtype == bf else t.numpy())

    for case in args.cases.split(","):
        src = os.path.join(args.oracle, case)
        meta = json.load(open(os.path.join(src, "case.json")))
        t, h, w = meta["grid"]
        n = meta["patches"]
        d = os.path.join(args.work, case)
        os.makedirs(d, exist_ok=True)
        json.dump(meta, open(os.path.join(d, "case.json"), "w"))
        patches = tobf(raw(os.path.join(src, "patches.bf16"), (n, 1536)))
        x0 = tobf(raw(os.path.join(src, "embed.bf16"), (n, 1152)))
        last = tobf(raw(os.path.join(src, "last.bf16"), (n, 1152)))
        with torch.no_grad():
            # the patch embed's fp32 sums (what pf_gemm leaves in C), and what the model made of them
            save(d, "embed_c.npy", patches.float() @ pe.proj.weight.reshape(1152, -1).float().T)
            save(d, "embed_x.npy", x0)
            # layer norm
            save(d, "ln_x.npy", x0)
            ln1 = blk.norm1(x0)
            save(d, "ln_y.npy", ln1)
            # qkv + rope
            c_qkv = ln1.float() @ blk.attn.qkv.weight.float().T
            save(d, "qkv_c.npy", c_qkv)
            u = (c_qkv + blk.attn.qkv.bias.float()).to(bf)
            q, k, v = u.reshape(n, 3, 16, 72).permute(1, 0, 2, 3).unbind(0)
            pos = get_vision_position_ids(torch.tensor([[t, h, w]]), 2)
            cos, sin = model.rotary_emb(x0, pos)
            q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
            hm = torch.stack([q, k, v]).permute(0, 2, 1, 3).contiguous()   # [3][16][n][72]
            save(d, "qkv_y.npy", hm)
            np.save(os.path.join(d, "inv_freq.npy"), model.rotary_emb.inv_freq.float().numpy())
            # attention, each frame on its own
            qh, kh, vh = hm[0][None], hm[1][None], hm[2][None]
            fr = h * w
            o16, o32 = [], []
            for f in range(t):
                sl = slice(f * fr, (f + 1) * fr)
                o16.append(F.scaled_dot_product_attention(qh[:, :, sl], kh[:, :, sl], vh[:, :, sl]))
                o32.append(F.scaled_dot_product_attention(qh[:, :, sl].float(), kh[:, :, sl].float(), vh[:, :, sl].float()))
            a16 = torch.cat(o16, 2)[0].transpose(0, 1).reshape(n, 1152)
            a32 = torch.cat(o32, 2)[0].transpose(0, 1).reshape(n, 1152)
            save(d, "attn_y16.npy", a16)
            save(d, "attn_y32.npy", a32)
            # attn.proj: the residual epilogue
            # (each epilogue's reference starts from the same fp32 sums C the kernel gets, rounded as the Linear rounds:
            # a bf16 F.linear sums in another order and its 1-ulp rounding flips would otherwise be charged to the kernel)
            def lin_of(c, b):
                return (c + b.float()).to(bf)

            c_proj = a16.float() @ blk.attn.proj.weight.float().T
            lin = lin_of(c_proj, blk.attn.proj.bias)
            save(d, "proj_c.npy", c_proj)
            save(d, "proj_y1.npy", x0 + lin)
            # the MLP: fc1 + gelu_tanh on the real second norm
            ln2 = blk.norm2(x0 + lin)
            c_fc1 = ln2.float() @ blk.mlp.linear_fc1.weight.float().T
            save(d, "fc1_c.npy", c_fc1)
            save(d, "fc1_y.npy", blk.mlp.act_fn(lin_of(c_fc1, blk.mlp.linear_fc1.bias)))
            # the merger: norm, fc1 + exact gelu, fc2
            mln = merger.norm(last)
            save(d, "mln_x.npy", last)
            save(d, "mln_y.npy", mln)
            m4 = mln.reshape(n // 4, 4608)
            c_m1 = m4.float() @ merger.linear_fc1.weight.float().T
            save(d, "mfc1_c.npy", c_m1)
            mact = merger.act_fn(lin_of(c_m1, merger.linear_fc1.bias))
            save(d, "mfc1_y.npy", mact)
            c_m2 = mact.float() @ merger.linear_fc2.weight.float().T
            save(d, "mfc2_c.npy", c_m2)
            save(d, "mfc2_y.npy", lin_of(c_m2, merger.linear_fc2.bias))
            for name, p in (("embed_b", pe.proj.bias), ("pos", model.pos_embed.weight), ("ln_w", blk.norm1.weight),
                            ("ln_b", blk.norm1.bias), ("qkv_b", blk.attn.qkv.bias), ("proj_b", blk.attn.proj.bias),
                            ("fc1_b", blk.mlp.linear_fc1.bias), ("mln_w", merger.norm.weight), ("mln_b", merger.norm.bias),
                            ("mfc1_b", merger.linear_fc1.bias), ("mfc2_b", merger.linear_fc2.bias)):
                save(d, f"w_{name}.npy", p)
        print(f"{case}: references written to {d}", flush=True)


# ---------------------------------------------------------------------------------------------------------------
# phase 2: the kernels


def cmake_defines(repo):
    """name -> (source file, [-D options]) of every add_ocloc_kernel line of src/kernels/vision/CMakeLists.txt."""
    out = {}
    text = open(os.path.join(repo, "src/kernels/vision/CMakeLists.txt")).read()
    for line in text.splitlines():
        m = re.match(r"add_ocloc_kernel\((\w+) SOURCE \$\{VIS_CL\}/(\S+)(.*)\)$", line)
        if not m:
            continue
        rest = m.group(3)
        dm = re.search(r"DEFINES (.*?)(?: OPTIONS|$)", rest)
        out[m.group(1)] = (m.group(2), ["-D" + x for x in (dm.group(1).split() if dm else [])])
    return out


# The bars of vis_flash_attn, bf16 ulps over the elements at least 1% of the reference's largest, and the mean ulp
# distance over the same elements. It rounds its softmax weights to bf16 like torch's bf16 attention does, so against
# the fp32 attention it is where torch's bf16 run is (that run is 2-6 ulps from fp32 here), and against vis_attn,
# which keeps the weights in fp32, the same; against torch's bf16 attention it is closer.
FLASH_FP32 = 6
FLASH_BF16 = 4
FLASH_REF = 6
FLASH_MEAN = 0.25
NAN_ROWS = np.array([0x7FC0, 0xFFC1, 0x7F80, 0xFF80], np.uint16)   # quiet NaN, NaN, +inf, -inf
SENTINEL = 0xA5A5


def sdpa_f64(qkv, ln):
    """softmax(q k^T / sqrt(72)) v in float64 over qkv [3][heads][ln][72] (bf16 words): [ln][heads][72] in fp32."""
    q_, k_, v_ = (bf16_to_f32(x).astype(np.float64) for x in qkv)
    s = q_ @ k_.transpose(0, 2, 1) / np.sqrt(72.0)
    s = np.exp(s - s.max(-1, keepdims=True))
    return (s / s.sum(-1, keepdims=True) @ v_).transpose(1, 0, 2).astype(np.float32)


def attention(prog, q, buf, fetch, name, ref, frames, n, heads, scale_log2, flash):
    """Run attention kernel `name` once per (seg0, seg_len) of `frames` over ref [3][16][n][72] in a buffer of
    pad256(n) rows, every row outside the frame NaN, into an output of sentinels; returns the output's first n rows
    and `heads` heads as [n][heads][72], after checking that no row or column outside the frames was written."""
    rows_total = pad(n, 256)
    out = np.full((rows_total, 1152), SENTINEL, np.uint16)
    ob = buf(out)
    nsg, wg_rows = flash
    for seg0, ln in frames:
        qkv = np.empty((3, 16, rows_total, 72), np.uint16)
        qkv[:] = np.resize(NAN_ROWS, rows_total * 72).reshape(1, 1, rows_total, 72)
        qkv[:, :, seg0:seg0 + ln] = ref[:, :, seg0:seg0 + ln]
        if name == "vis_attn":
            gx, lx = (ln + 63) // 64 * 64, 64
        else:
            gx, lx = (ln + wg_rows - 1) // wg_rows * 16 * nsg, 16 * nsg
        getattr(prog(name), name)(q, (gx, heads), (lx, 1), buf(qkv), ob, np.uint32(seg0), np.uint32(ln),
                                  np.uint32(rows_total), scale_log2)
    got = fetch(ob, out).reshape(rows_total, 16, 72)
    owned = np.zeros((rows_total, 16, 72), bool)
    for seg0, ln in frames:
        owned[seg0:seg0 + ln, :heads] = True
    assert (got[~owned] == SENTINEL).all(), f"{name} wrote outside its frames and heads"
    return got[:n, :heads]


def run_kernels(args):
    import json
    import pyopencl as cl

    kern = cmake_defines(args.repo)
    ctx = cl.create_some_context(interactive=False)
    q = cl.CommandQueue(ctx)
    mf = cl.mem_flags
    progs = {}
    flash = flash_shape(args.repo)

    def prog(name):
        if name not in progs:
            src, defs = kern[name]
            opts = ["-cl-std=CL3.0", "-cl-fp32-correctly-rounded-divide-sqrt", "-I" + os.path.join(args.repo, "src/kernels")] + defs
            progs[name] = cl.Program(ctx, kernel_source(args.repo, src)).build(options=" ".join(opts))
        return progs[name]

    def buf(a):
        return cl.Buffer(ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(a))

    def fetch(b, like):
        out = np.empty_like(like)
        cl.enqueue_copy(q, out, b)
        return out

    bad = []

    def report(kernel, case, got, ref, bar, mean=False, top=None):
        """bf16 words `got` against `ref` (bf16 words, or fp32 values rounded to bf16 first). The ulp distance is
        taken over the elements with |ref| >= 1% of the largest (`top`: the largest of the whole reference, when `ref`
        holds only some of its heads): near zero a few ulps are a tiny absolute error (a
        cancelling sum), which the abs columns show."""
        got = got.reshape(ref.shape)
        if ref.dtype == np.float32:
            ref = f32_to_bf16(ref)
        exact = float((got == ref).mean())
        g, r = bf16_to_f32(got), bf16_to_f32(ref)
        sig = np.abs(r) >= 0.01 * (np.abs(r).max() if top is None else top)
        ulp = int(np.abs(bf16_key(got) - bf16_key(ref))[sig].max())
        ae = float(np.abs(g - r).max())
        rel = ae / max(float(np.abs(r).max()), 1e-30)
        ok = ulp <= bar and rel <= 2 ** -7
        avg = ""
        if mean:
            mu = float(np.abs(bf16_key(got) - bf16_key(ref))[sig].mean())
            avg = f"  mean {mu:.3f} ulp (bar {FLASH_MEAN}), mean abs {float(np.abs(g - r).mean()):.3g}"
            ok = ok and mu <= FLASH_MEAN
        print(f"  {kernel:22s} {case:6s} {ref.size:9d} elems  bit-equal {100 * exact:7.3f}%  max {ulp} ulp (|ref| >= 1% max)  "
              f"max abs {ae:.4g} ({rel:.2e} of max |ref|){avg}  bar {bar} ulp {'ok' if ok else '**OVER**'}", flush=True)
        if not ok:
            bad.append((kernel, case))

    for case in args.cases.split(","):
        d = os.path.join(args.work, case)
        L = lambda name: np.load(os.path.join(d, name))
        meta = json.load(open(os.path.join(d, "case.json")))
        t, h, w = meta["grid"]
        n = meta["patches"]
        inv = L("inv_freq.npy")

        # vis_embed_pos: two chunks, the second starting mid-image
        c = L("embed_c.npy")
        x = np.zeros((n, 1152), np.uint16)
        xb = buf(x)
        for lo, hi in ((0, n // 2), (n // 2, n)):
            prog("vis_embed_pos").vis_embed_pos(q, ((hi - lo) * 128,), (128,), buf(c[lo:hi]), np.uint32(1152),
                                               buf(L("w_embed_b.npy")), buf(L("w_pos.npy")), xb, np.uint32(lo),
                                               np.uint32(h), np.uint32(w))
        report("vis_embed_pos", case, fetch(xb, x), L("embed_x.npy"), 2)

        # vis_ln: block 0's norm1 and the merger's norm
        for tag, xin, w_, b_, yref in (("vis_ln (norm1)", "ln_x.npy", "w_ln_w.npy", "w_ln_b.npy", "ln_y.npy"),
                                       ("vis_ln (merger)", "mln_x.npy", "w_mln_w.npy", "w_mln_b.npy", "mln_y.npy")):
            xi = L(xin)
            yb = buf(np.zeros_like(xi))
            prog("vis_ln").vis_ln(q, (n * 128,), (128,), buf(xi), buf(L(w_)), buf(L(b_)), yb)
            report(tag, case, fetch(yb, xi), L(yref), 1)

        # vis_qkv: bias + rope + head-major
        cq = L("qkv_c.npy")
        ref = L("qkv_y.npy")
        yb = buf(np.zeros(ref.shape, np.uint16))
        prog("vis_qkv").vis_qkv(q, (n * 144,), (144,), buf(cq), np.uint32(3456), buf(L("w_qkv_b.npy")), buf(inv), yb,
                                np.uint32(0), np.uint32(n), np.uint32(h), np.uint32(w))
        got = fetch(yb, ref)
        for i, name in enumerate("qkv"):
            report(f"vis_qkv ({name})", case, got[i], ref[i], 1)

        # the attention kernels on the reference's own q, k, v (rope's one-ulp noise is not in it), one launch a frame.
        # Every row outside the frame being computed holds NaN, as uninitialised pad rows may: a kernel that reads one
        # shows it. The rows past the last frame, and the output's columns of the heads not run, must stay untouched.
        heads = args.attn_heads
        a16, a32 = L("attn_y16.npy"), L("attn_y32.npy")
        scale_log2 = np.float32(np.float32(72 ** -0.5) * np.float32(1.4426950408889634))
        fr = h * w
        top = float(np.abs(a32).max())   # the 1% line of every head, whichever heads run
        sdpa16 = a16.reshape(n, 16, 72)[:, :heads]
        sdpa32 = a32.reshape(n, 16, 72)[:, :heads]
        frames = [(f * fr, fr) for f in range(t)]
        ref_attn = attention(prog, q, buf, fetch, "vis_attn", ref, frames, n, heads, scale_log2, flash)
        report("vis_attn vs sdpa fp32", case, ref_attn, sdpa32, 1, top=top)
        report("(sdpa bf16 vs fp32)", case, sdpa16, sdpa32, 8, top=top)
        report("vis_attn vs sdpa bf16", case, ref_attn, sdpa16, 4, top=top)
        got = attention(prog, q, buf, fetch, "vis_flash_attn", ref, frames, n, heads, scale_log2, flash)
        report("flash vs sdpa fp32", case, got, sdpa32, FLASH_FP32, mean=True, top=top)
        report("flash vs sdpa bf16", case, got, sdpa16, FLASH_BF16, mean=True, top=top)
        report("flash vs vis_attn", case, got, ref_attn, FLASH_REF, mean=True, top=top)
        if 400 <= n <= 1000:
            # frames of lengths that are no multiple of the tile or the row block, at offsets inside the buffer
            lens = [108, 252, n - 364, 4]
            odd = [(sum(lens[:i]), ln) for i, ln in enumerate(lens)]
            tag = f"{case}/{len(odd)}fr"
            ref_odd = attention(prog, q, buf, fetch, "vis_attn", ref, odd, n, heads, scale_log2, flash)
            exact = np.concatenate([sdpa_f64(ref[:, :heads, a0:a0 + ln], ln) for a0, ln in odd])
            got = attention(prog, q, buf, fetch, "vis_flash_attn", ref, odd, n, heads, scale_log2, flash)
            report("vis_attn vs sdpa fp32", tag, ref_odd, exact, 1, top=top)
            report("flash vs sdpa fp32", tag, got, exact, FLASH_FP32, mean=True, top=top)
            report("flash vs vis_attn", tag, got, ref_odd, FLASH_REF, mean=True, top=top)

        # vis_epi: bias, residual, gelu tanh, gelu erf
        for kernel, cname, bname, yref, ncols, y0 in (
                ("vis_epi_bias", "mfc2_c.npy", "w_mfc2_b.npy", "mfc2_y.npy", 2048, None),
                ("vis_epi_resid", "proj_c.npy", "w_proj_b.npy", "proj_y1.npy", 1152, "embed_x.npy"),
                ("vis_epi_gelu_tanh", "fc1_c.npy", "w_fc1_b.npy", "fc1_y.npy", 4304, None),
                ("vis_epi_gelu_erf", "mfc1_c.npy", "w_mfc1_b.npy", "mfc1_y.npy", 4608, None)):
            cc = L(cname)
            ref = L(yref)
            y = L(y0).copy() if y0 else np.zeros(ref.shape, np.uint16)
            yb = buf(y)
            prog(kernel).vis_epi(q, (cc.shape[0] * 256,), (256,), buf(cc), np.uint32(ncols), buf(L(bname)), yb,
                                 np.uint32(ncols), np.uint32(ncols))
            report(kernel, case, fetch(yb, y), ref, 1)
    if bad:
        print("OVER the bar:", bad)
        sys.exit(1)


def read_safetensors(path):
    """name -> uint16 array (every tensor of the file is bf16), by memory map: the header is 8 bytes of length + JSON."""
    import json
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))
    base = 8 + n
    out = {}
    for name, t in header.items():
        if name == "__metadata__":
            continue
        assert t["dtype"] == "BF16", name
        a, b = t["data_offsets"]
        out[name] = np.memmap(path, dtype=np.uint16, mode="r", offset=base + a, shape=(b - a) // 2).reshape(t["shape"])
    return out


def run_tower(args):
    """VisionTower::run's walk (src/runtime/vision/vision_tower.cc), step for step, on the CPU."""
    import json
    import pyopencl as cl

    kern = cmake_defines(args.repo)
    ctx = cl.create_some_context(interactive=False)
    q = cl.CommandQueue(ctx)
    mf = cl.mem_flags
    progs = {}
    flash = flash_shape(args.repo)

    def prog(name):
        if name not in progs:
            src, defs = kern[name]
            opts = ["-cl-std=CL3.0", "-cl-fp32-correctly-rounded-divide-sqrt", "-I" + os.path.join(args.repo, "src/kernels")] + defs
            progs[name] = cl.Program(ctx, kernel_source(args.repo, src)).build(options=" ".join(opts))
        return progs[name]

    W = {k[len("model.visual."):]: v for k, v in read_safetensors(args.weights).items() if k.startswith("model.visual.")}
    H, QKV, MLP, MLPK, MW, OUT, PD = 1152, 3456, 4304, 4320, 4608, 2048, 1536
    n_h, n_qkv, n_fc1, n_mw, n_out = pad(H, 256), pad(QKV, 256), pad(MLP, 256), pad(MW, 256), pad(OUT, 256)

    def linear(name, Kp, Np):          # [N][K] -> [Kp][Np], zero padded
        w = np.asarray(W[name])
        out = np.zeros((Kp, Np), np.uint16)
        out[:w.shape[1], :w.shape[0]] = w.T
        return out

    def vec(name, padded):
        out = np.zeros(padded, np.uint16)
        v = np.asarray(W[name])
        out[:v.shape[0]] = v
        return out

    pe_w = np.zeros((PD, n_h), np.uint16)
    pe_w[:, :H] = np.asarray(W["patch_embed.proj.weight"]).reshape(H, PD).T
    inv = (np.float32(1) / np.power(np.float32(10000), np.arange(0, 36, 2, dtype=np.float32) / np.float32(36))).astype(np.float32)
    blocks = []
    for l in range(27):
        p = f"blocks.{l}."
        blocks.append(dict(
            ln1w=vec(p + "norm1.weight", H), ln1b=vec(p + "norm1.bias", H), qkvw=linear(p + "attn.qkv.weight", H, n_qkv),
            qkvb=vec(p + "attn.qkv.bias", QKV), projw=linear(p + "attn.proj.weight", H, n_h), projb=vec(p + "attn.proj.bias", H),
            ln2w=vec(p + "norm2.weight", H), ln2b=vec(p + "norm2.bias", H), fc1w=linear(p + "mlp.linear_fc1.weight", H, n_fc1),
            fc1b=vec(p + "mlp.linear_fc1.bias", MLPK), fc2w=linear(p + "mlp.linear_fc2.weight", MLPK, n_h),
            fc2b=vec(p + "mlp.linear_fc2.bias", H)))
    mw_ = dict(lnw=vec("merger.norm.weight", H), lnb=vec("merger.norm.bias", H), m1=linear("merger.linear_fc1.weight", MW, n_mw),
               b1=vec("merger.linear_fc1.bias", MW), m2=linear("merger.linear_fc2.weight", MW, n_out), b2=vec("merger.linear_fc2.bias", OUT))
    pos = np.asarray(W["pos_embed.weight"])
    embed_b = vec("patch_embed.proj.bias", H)

    def B(a):
        return cl.Buffer(ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(a))

    def gemm(A, rows, K, Wm, Np):      # the fp32 sums pf_gemm leaves in C: [rows][Np] (rows past `rows` are never read)
        return (bf16_to_f32(A[:rows, :K]) @ bf16_to_f32(Wm)).astype(np.float32)

    for case in args.cases.split(","):
        d = os.path.join(args.oracle, case)
        meta = json.load(open(os.path.join(d, "case.json")))
        t, h, w = meta["grid"]
        n = meta["patches"]
        ch = min(pad(n, 256), args.chunk)
        rows_cap = pad(n, 256)
        patches = np.fromfile(os.path.join(d, "patches.bf16"), np.uint16).reshape(n, PD)
        x = np.zeros((rows_cap, H), np.uint16)
        xn = np.zeros((max(rows_cap * H, pad(n // 4, 256) * MW),), np.uint16)   # one buffer, viewed [rows][1152] and [rows/4][4608]
        qkv = np.empty((3, 16, rows_cap, 72), np.uint16)   # vis_qkv writes rows below n; the rest is uninitialised
        qkv[:] = np.resize(NAN_ROWS, rows_cap * 72).reshape(1, 1, rows_cap, 72)
        xb, xnb, qkvb_ = B(x), B(xn), B(qkv)

        def launch(name, entry, grid, local, *a):
            getattr(prog(name), entry)(q, grid, local, *a)

        def dev_get(buf, like):
            out = np.empty_like(like)
            cl.enqueue_copy(q, out, buf)
            return out

        for r0 in range(0, n, ch):
            r = min(ch, n - r0)
            c = gemm(patches[r0:r0 + r], r, PD, pe_w, n_h)
            launch("vis_embed_pos", "vis_embed_pos", (r * 128,), (128,), B(c), np.uint32(n_h), B(embed_b), B(pos), xb,
                   np.uint32(r0), np.uint32(h), np.uint32(w))
        scale_log2 = np.float32(np.float32(72 ** -0.5) * np.float32(1.4426950408889634))
        invb = B(inv)
        frame = h * w

        def norm(src, dst, wv, bv, rows):
            launch("vis_ln", "vis_ln", (rows * 128,), (128,), src, B(wv), B(bv), dst)

        def epi(kernel, c, rows, ncols, bias, y, ldy, ldc):
            launch(kernel, "vis_epi", (rows * 256,), (256,), B(c), np.uint32(ldc), B(bias), y, np.uint32(ldy), np.uint32(ncols))

        def rows_of(buf, rows, cols):
            return dev_get(buf, np.zeros(buf.size // 2, np.uint16))[:rows * cols].reshape(rows, cols)

        for l, b in enumerate(blocks):
            norm(xb, xnb, b["ln1w"], b["ln1b"], n)
            for r0 in range(0, n, ch):
                r = min(ch, n - r0)
                a = rows_of(xnb, n, H)[r0:r0 + r]
                c = gemm(a, r, H, b["qkvw"], n_qkv)
                launch("vis_qkv", "vis_qkv", (r * 144,), (144,), B(c), np.uint32(n_qkv), B(b["qkvb"]), invb, qkvb_, np.uint32(r0),
                       np.uint32(rows_cap), np.uint32(h), np.uint32(w))
            for f in range(t):
                if args.attn == "vis_attn":
                    grid, local = (((frame + 63) // 64) * 64, 16), (64, 1)
                else:
                    grid, local = ((frame + flash[1] - 1) // flash[1] * 16 * flash[0], 16), (16 * flash[0], 1)
                launch(args.attn, args.attn, grid, local, qkvb_, xnb, np.uint32(f * frame), np.uint32(frame),
                       np.uint32(rows_cap), scale_log2)
            for r0 in range(0, n, ch):
                r = min(ch, n - r0)
                a = rows_of(xnb, n, H)[r0:r0 + r]
                c = gemm(a, r, H, b["projw"], n_h)
                epi("vis_epi_resid", c, r, H, b["projb"], xb.get_sub_region(r0 * H * 2, r * H * 2), H, n_h)   # x + r0 * H
            norm(xb, xnb, b["ln2w"], b["ln2b"], n)
            for r0 in range(0, n, ch):
                r = min(ch, n - r0)
                a = rows_of(xnb, n, H)[r0:r0 + r]
                c = gemm(a, r, H, b["fc1w"], n_fc1)
                actb = B(np.zeros((ch, MLPK), np.uint16))
                epi("vis_epi_gelu_tanh", c, r, MLPK, b["fc1b"], actb, MLPK, n_fc1)
                act = dev_get(actb, np.zeros((ch, MLPK), np.uint16))
                c2 = gemm(act, r, MLPK, b["fc2w"], n_h)
                epi("vis_epi_resid", c2, r, H, b["fc2b"], xb.get_sub_region(r0 * H * 2, r * H * 2), H, n_h)
            print(f"  {case}: block {l} done", flush=True) if args.verbose else None
        hidden = dev_get(xb, x)[:n]
        norm(xb, xnb, mw_["lnw"], mw_["lnb"], n)
        merged = n // 4
        out = np.zeros((merged, OUT), np.uint16)
        xn_h = dev_get(xnb, xn)
        for m0 in range(0, merged, ch):
            r = min(ch, merged - m0)
            a = xn_h[m0 * MW:(m0 + r) * MW].reshape(r, MW)
            c = gemm(a, r, MW, mw_["m1"], n_mw)
            actb = B(np.zeros((ch, MW), np.uint16))
            epi("vis_epi_gelu_erf", c, r, MW, mw_["b1"], actb, MW, n_mw)
            act = dev_get(actb, np.zeros((ch, MW), np.uint16))
            c2 = gemm(act, r, MW, mw_["m2"], n_out)
            fb = B(np.zeros((ch, OUT), np.uint16))
            epi("vis_epi_bias", c2, r, OUT, mw_["b2"], fb, OUT, n_out)
            out[m0:m0 + r] = dev_get(fb, np.zeros((ch, OUT), np.uint16))[:r]

        def stats(a, b):
            a, b = bf16_to_f32(a) if a.dtype == np.uint16 else a, bf16_to_f32(b) if b.dtype == np.uint16 else b
            cos = (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))
            return cos.mean(), cos.min(), np.abs(a - b).max()
        for what, ours, bf, f32 in (("hidden", hidden, "last", n * H), ("features", out, "out", merged * OUT)):
            ref16 = np.fromfile(os.path.join(d, bf + ".bf16"), np.uint16).reshape(ours.shape)
            ref32 = np.fromfile(os.path.join(d, bf + ".f32"), np.float32).reshape(ours.shape)
            g16, g32 = stats(ref16, ref32), stats(ours, ref32)
            gb = stats(ours, ref16)
            e = 1 - g16[0]
            ok = 1 - g32[0] <= 1.5 * e + 1e-4 and 1 - gb[0] <= 3 * e + 1e-4 and g32[2] <= 3 * g16[2] + 1e-3
            print(f"  {what:8s} {case:7s} bf16 oracle vs fp32: cos mean {g16[0]:.6f} min {g16[1]:.6f} max|d| {g16[2]:.4g} | "
                  f"ours vs fp32: cos mean {g32[0]:.6f} min {g32[1]:.6f} max|d| {g32[2]:.4g} | ours vs bf16: cos mean {gb[0]:.6f} "
                  f"min {gb[1]:.6f} max|d| {gb[2]:.4g}  {'ok' if ok else '**OUTSIDE THE BARS**'}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="the vision tower's kernels on the CPU (PoCL) against transformers")
    sub = ap.add_subparsers(dest="phase", required=True)
    r = sub.add_parser("refs")
    r.add_argument("--weights", required=True)
    r.add_argument("--config", required=True)
    r.add_argument("--oracle", required=True)
    r.add_argument("--work", required=True)
    r.add_argument("--cases", default=CASES)
    k = sub.add_parser("run")
    k.add_argument("--repo", required=True)
    k.add_argument("--work", required=True)
    k.add_argument("--cases", default=CASES)
    k.add_argument("--attn-heads", type=int, default=16, help="heads of the attention kernels to run (a big case)")
    t = sub.add_parser("tower")
    t.add_argument("--repo", required=True)
    t.add_argument("--oracle", required=True)
    t.add_argument("--weights", required=True)
    t.add_argument("--cases", default="small")
    t.add_argument("--chunk", type=int, default=2048, help="GEMM rows a chunk (the tower's is 2048)")
    t.add_argument("--attn", default="vis_flash_attn", choices=["vis_flash_attn", "vis_attn"],
                   help="the attention kernel the walk launches (the tower's is vis_flash_attn)")
    t.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    {"refs": make_refs, "run": run_kernels, "tower": run_tower}[args.phase](args)


if __name__ == "__main__":
    main()
