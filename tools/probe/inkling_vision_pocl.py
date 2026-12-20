#!/usr/bin/env python3
"""Inkling 2 Mini's vision tower kernels (src/kernels/vision/*.cl, the Inkling builds) on the CPU through PoCL, against
transformers' own steps. The sibling of vision_pocl.py, which does the same for the Qwen tower; this file imports that
one's helpers.

Two phases, because the references need torch and the kernels need an OpenCL CPU runtime:

  1. references (the b70-vis venv: torch, transformers 5.26, safetensors; no OpenCL), per oracle case of
     tools/oracle/inkling2_vision_ref.py - the real block-0 / projector weights and the oracle's real activations:

       inkling_vision_pocl.py refs --weights <snapshot dir | visual.safetensors> --config <snapshot dir | config.json> \\
                                   --oracle <oracle dir> --work <work dir> [--cases small,tall,wide]

  2. kernels (the vis-pocl container of vision_pocl.py's docstring: PoCL and pyopencl, nothing else):

       docker run --rm -v <repo>:/repo:ro -v <work dir>:/work vis-pocl \\
           python3 /repo/tools/probe/inkling_vision_pocl.py run --repo /repo --work /work [--cases small,tall,wide]

A third command, `tower`, runs the whole tower on the CPU the way runtime::vision::InklingTower lays it out - the
weights transposed and zero-padded for pf_gemm (q, k, v stacked into one Linear; the patch embed's K 1,200 padded to
1,216), the class token's row in front of the patches, the GEMMs in 2,048-row chunks (`--chunk`) over padded buffers at
their pitches, the projector reading the patch rows from row 1 - with these kernels and numpy matmuls standing in for
pf_gemm, and prints the gap to the oracle's bf16 and fp32 runs that tests/runtime/inkling_vision_test.cc judges:

       docker run --rm -v <repo>:/repo:ro -v <oracle dir>:/oracle:ro -v <visual.safetensors dir>:/w:ro vis-pocl \\
           python3 /repo/tools/probe/inkling_vision_pocl.py tower --repo /repo --oracle /oracle \\
           --weights /w/inkling_visual.safetensors [--cases small,tall] [--chunk 2048]

`run` builds every source with the same options and -D defines as src/kernels/vision/CMakeLists.txt gives its binary
(the defines are read from that file; -cl-intel-256-GRF-per-thread is ocloc's and is left out), launches it on the
reference's inputs and prints, per kernel and case: elements, the share bit-equal to the reference, the largest
bf16-ulp distance, the largest absolute error, and that error relative to the reference's largest value. Exit 1 if a
kernel is over its bar. The GEMM is not here (pf_gemm is DPAS): the fp32 sums a GEMM leaves in C are made in torch from
the bf16 operands, so each kernel sees the inputs it gets on the card. The bars are vision_pocl.py's: 1 bf16 ulp (the
embed's two roundings: 2) over the elements at least 1% of the largest, every element also within 2^-7 of the largest;
the attention is held to an fp32 sdpa on the same bf16 q, k, v at 1 ulp and to torch's bf16 sdpa (which rounds its
softmax weights to bf16) at 4.

The tower launches vis_flash_attn_hd64, the matrix-engine attention (vis_flash_attn.cl with HD=64), which uses Intel's
2D block reads and matrix multiply-add: like vision_pocl.py, `run` and `tower` put tools/probe/intel_matrix_emu.h in
front of its source. Both phases run it on q, k, v in buffers of pad256(seq) rows whose rows from seq on hold NaN or
infinity (uninitialised memory in the tower), with the output's rows from seq on a sentinel that must stay untouched,
and judge it as vision_pocl.py does (vis_attn_hd64, the plain kernel, stays as its reference: `tower --attn
vis_attn_hd64` walks that one). It proves the layout, the masking and the logic, not the card's bits.
"""
import argparse
import importlib.util
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = "small,tall,wide"
H, HEADS, HD, MLP, MW, PROJ, OUT, PD, PDK, SIDE = 1024, 16, 64, 4096, 4096, 4096, 2304, 1200, 1216, 32


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


vp = _load("vision_pocl", os.path.join(HERE, "vision_pocl.py"))
bf16_to_f32, f32_to_bf16, bf16_key = vp.bf16_to_f32, vp.f32_to_bf16, vp.bf16_key


# ---------------------------------------------------------------------------------------------------------------
# phase 1: the references


def make_refs(args):
    import torch
    import torch.nn.functional as F
    from transformers.models.inkling2.configuration_inkling2 import Inkling2VisionConfig
    from transformers.models.inkling2.modeling_inkling2 import Inkling2VisionModel, apply_rotary_pos_emb_vision
    from transformers.vision_utils import get_vision_position_ids

    oracle = _load("inkling2_vision_ref", os.path.join(HERE, "..", "oracle", "inkling2_vision_ref.py"))
    ref = oracle.load_ref_helpers()
    cfg_path = args.config if args.config.endswith(".json") else os.path.join(args.config, "config.json")
    vcfg = Inkling2VisionConfig(**json.load(open(cfg_path))["vision_config"])
    vcfg._attn_implementation = "sdpa"
    model = Inkling2VisionModel(vcfg).eval()
    model.load_state_dict({k: v.float() for k, v in oracle.to_model_names(ref.load_visual_state(args.weights)).items()}, strict=True)
    inv_freq = model.rotary_emb.inv_freq.detach().clone().float()
    model = model.to(torch.bfloat16)
    model.rotary_emb.inv_freq = inv_freq
    blk, merger, emb = model.layers[0], model.merger, model.embeddings
    bf = torch.bfloat16

    def raw(path, shape):
        return np.fromfile(path, dtype=np.uint16).reshape(shape)

    def tobf(a):
        return torch.from_numpy(a.astype(np.int16)).view(bf)

    def save(d, name, t):
        t = t.detach().contiguous()
        np.save(os.path.join(d, name), t.view(torch.int16).numpy().view(np.uint16) if t.dtype == bf else t.numpy())

    def lin_of(c, b):          # a Linear's bf16 output from the fp32 sums C: one rounding
        return (c + b.float()).to(bf)

    for case in args.cases.split(","):
        src = os.path.join(args.oracle, case)
        meta = json.load(open(os.path.join(src, "case.json")))
        t, rows, cols = meta["grid"]
        n, seq = meta["patches"], meta["patches"] + 1
        h, w = 2 * rows, 2 * cols
        d = os.path.join(args.work, case)
        os.makedirs(d, exist_ok=True)
        json.dump(meta, open(os.path.join(d, "case.json"), "w"))
        patches = tobf(raw(os.path.join(src, "patches.bf16"), (n, PD)))
        x0 = tobf(raw(os.path.join(src, "embed.bf16"), (seq, H)))
        last = tobf(raw(os.path.join(src, "last.bf16"), (seq, H)))
        grid = torch.tensor([[1, h, w]])
        patch_index = torch.arange(n) + 1
        # the pixels as the processor makes them: undo the cut into patches
        pixels = patches.reshape(rows * cols, 2, 2, 20, 20, 3).transpose(2, 3).reshape(rows * cols, 40, 40, 3)
        with torch.no_grad():
            e_out = emb(pixels, grid, patch_index)              # the class row and the patch rows, before ln_pre
            # the patch embed's fp32 sums (what pf_gemm leaves in C)
            save(d, "embed_c.npy", patches.float() @ emb.patch_embedding.weight.float().T)
            save(d, "embed_x.npy", e_out)
            ln_pre = model.pre_layernorm(e_out)
            assert torch.equal(ln_pre, x0), "the oracle's embed.bf16 is not ln_pre(embeddings)"
            save(d, "lnp_y.npy", ln_pre)
            ln1 = blk.layernorm_before(x0)
            save(d, "ln_x.npy", x0)
            save(d, "ln_y.npy", ln1)
            wq, wk, wv = (blk.self_attn.q_proj, blk.self_attn.k_proj, blk.self_attn.v_proj)
            w_qkv = torch.cat([wq.weight, wk.weight, wv.weight]).float()
            b_qkv = torch.cat([wq.bias, wk.bias, wv.bias])
            c_qkv = ln1.float() @ w_qkv.T
            save(d, "qkv_c.npy", c_qkv)
            u = (c_qkv + b_qkv.float()).to(bf)
            q, k, v = u.reshape(seq, 3, HEADS, HD).permute(1, 0, 2, 3).unbind(0)
            pos = get_vision_position_ids(grid, 2)
            pos = pos.new_zeros(seq, 2).index_copy(0, patch_index, pos + 1)
            cos, sin = model.rotary_emb(x0, pos)
            q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
            hm = torch.stack([q, k, v]).permute(0, 2, 1, 3).contiguous()   # [3][16][seq][64]
            save(d, "qkv_y.npy", hm)
            np.save(os.path.join(d, "inv_freq.npy"), inv_freq.numpy())
            # attention: the image and its class token are one segment
            qh, kh, vh = hm[0][None], hm[1][None], hm[2][None]
            a16 = F.scaled_dot_product_attention(qh, kh, vh)[0].transpose(0, 1).reshape(seq, H)
            a32 = F.scaled_dot_product_attention(qh.float(), kh.float(), vh.float())[0].transpose(0, 1).reshape(seq, H)
            save(d, "attn_y16.npy", a16)
            save(d, "attn_y32.npy", a32)
            # out_proj: the layer-scaled residual epilogue (each epilogue's reference starts from the same fp32 sums C
            # the kernel gets, rounded as the Linear rounds: a bf16 F.linear sums in another order)
            c_proj = a16.float() @ blk.self_attn.out_proj.weight.float().T
            save(d, "proj_c.npy", c_proj)
            lin = lin_of(c_proj, blk.self_attn.out_proj.bias)
            y1 = x0 + blk.lambda_1 * lin
            save(d, "proj_y1.npy", y1)
            # the MLP: c_fc + gelu on the real second norm, then c_proj's layer-scaled residual
            ln2 = blk.layernorm_after(y1)
            c_fc1 = ln2.float() @ blk.mlp.fc1.weight.float().T
            save(d, "fc1_c.npy", c_fc1)
            fc1_y = blk.mlp.activation_fn(lin_of(c_fc1, blk.mlp.fc1.bias))
            save(d, "fc1_y.npy", fc1_y)
            c_fc2 = fc1_y.float() @ blk.mlp.fc2.weight.float().T
            save(d, "fc2_c.npy", c_fc2)
            save(d, "fc2_y.npy", y1 + blk.lambda_2 * lin_of(c_fc2, blk.mlp.fc2.bias))
            # the projector (no bias): the patch rows of the last block's output, four patches a row
            m4 = last[1:].reshape(n // 4, MW)
            c_m1 = m4.float() @ merger.linear_1.weight.float().T
            save(d, "mfc1_c.npy", c_m1)
            mact = merger.act(c_m1.to(bf))
            save(d, "mfc1_y.npy", mact)
            c_m2 = mact.float() @ merger.linear_2.weight.float().T
            save(d, "mfc2_c.npy", c_m2)
            save(d, "mfc2_y.npy", c_m2.to(bf))
            save(d, "mln_x.npy", last)
            for name, p in (("pos", emb.position_embedding.weight), ("lnp_w", model.pre_layernorm.weight),
                            ("lnp_b", model.pre_layernorm.bias), ("ln_w", blk.layernorm_before.weight),
                            ("ln_b", blk.layernorm_before.bias), ("qkv_b", b_qkv), ("proj_b", blk.self_attn.out_proj.bias),
                            ("g1", blk.lambda_1), ("fc1_b", blk.mlp.fc1.bias), ("fc2_b", blk.mlp.fc2.bias), ("g2", blk.lambda_2)):
                save(d, f"w_{name}.npy", p)
        print(f"{case}: references written to {d}", flush=True)


# ---------------------------------------------------------------------------------------------------------------
# phase 2: the kernels


def make_programs(args):
    import pyopencl as cl

    kern = vp.cmake_defines(args.repo)
    ctx = cl.create_some_context(interactive=False)
    progs = {}

    def prog(name):
        if name not in progs:
            src, defs = kern[name]
            opts = ["-cl-std=CL3.0", "-cl-fp32-correctly-rounded-divide-sqrt", "-I" + os.path.join(args.repo, "src/kernels")] + defs
            progs[name] = cl.Program(ctx, vp.kernel_source(args.repo, src)).build(options=" ".join(opts))
        return progs[name]

    return cl, ctx, cl.CommandQueue(ctx), prog


def run_kernels(args):
    cl, ctx, q, prog = make_programs(args)
    flash = vp.flash_shape(args.repo)
    mf = cl.mem_flags

    def buf(a):
        return cl.Buffer(ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(a))

    def fetch(b, like):
        out = np.empty_like(like)
        cl.enqueue_copy(q, out, b)
        return out

    bad = []

    def report(kernel, case, got, ref, bar, mean=False):
        """bf16 words `got` against `ref` (bf16 words, or fp32 values rounded to bf16 first); the ulp distance is taken
        over the elements with |ref| >= 1% of the largest (near zero a cancelling sum is a tiny absolute error)."""
        got = got.reshape(ref.shape)
        if ref.dtype == np.float32:
            ref = f32_to_bf16(ref)
        exact = float((got == ref).mean())
        g, r = bf16_to_f32(got), bf16_to_f32(ref)
        sig = np.abs(r) >= 0.01 * np.abs(r).max()
        ulp = int(np.abs(bf16_key(got) - bf16_key(ref))[sig].max())
        ae = float(np.abs(g - r).max())
        rel = ae / max(float(np.abs(r).max()), 1e-30)
        ok = ulp <= bar and rel <= 2 ** -7
        avg = ""
        if mean:
            mu = float(np.abs(bf16_key(got) - bf16_key(ref))[sig].mean())
            avg = f"  mean {mu:.3f} ulp (bar {vp.FLASH_MEAN})"
            ok = ok and mu <= vp.FLASH_MEAN
        print(f"  {kernel:28s} {case:6s} {ref.size:9d} elems  bit-equal {100 * exact:7.3f}%  max {ulp} ulp (|ref| >= 1% max)  "
              f"max abs {ae:.4g} ({rel:.2e} of max |ref|){avg}  bar {bar} ulp {'ok' if ok else '**OVER**'}", flush=True)
        if not ok:
            bad.append((kernel, case))

    for case in args.cases.split(","):
        d = os.path.join(args.work, case)
        L = lambda name: np.load(os.path.join(d, name))
        meta = json.load(open(os.path.join(d, "case.json")))
        _, rows, cols = meta["grid"]
        n = meta["patches"]
        seq = n + 1
        h, w = 2 * rows, 2 * cols
        inv = L("inv_freq.npy")
        zero = np.zeros(PROJ, np.uint16)

        # the table the host builds (the kernels read it): the model's own, and the host's formula, as the tower makes it
        host_inv = (np.float32(1) / np.power(np.float32(10000), np.arange(0, 32, 2, dtype=np.float32) / np.float32(32))).astype(np.float32)
        print(f"  inv_freq: model's table vs the host formula: max |diff| {float(np.abs(inv - host_inv).max()):.3g}, "
              f"{int((inv != host_inv).sum())} of {inv.size} differ")

        # vis_embed_pos_halfpix: two chunks, the second starting mid-image; rows 1 .. n (row 0 is the host's class row)
        c = L("embed_c.npy")
        ref = L("embed_x.npy")
        x = np.zeros((seq, H), np.uint16)
        xb = buf(x)
        for lo, hi in ((0, n // 2), (n // 2, n)):
            prog("vis_embed_pos_halfpix").vis_embed_pos(q, ((hi - lo) * 128,), (128,), buf(c[lo:hi]), np.uint32(H), buf(zero[:H]),
                                                         buf(L("w_pos.npy")), xb, np.uint32(lo), np.uint32(h), np.uint32(w))
        report("vis_embed_pos_halfpix", case, fetch(xb, x)[1:], ref[1:], 2)

        # vis_ln_1024: ln_pre on the embeddings, and block 0's ln_1
        for tag, xin, w_, b_, yref in (("vis_ln_1024 (ln_pre)", "embed_x.npy", "w_lnp_w.npy", "w_lnp_b.npy", "lnp_y.npy"),
                                       ("vis_ln_1024 (ln_1)", "ln_x.npy", "w_ln_w.npy", "w_ln_b.npy", "ln_y.npy")):
            xi = L(xin)
            yb = buf(np.zeros_like(xi))
            prog("vis_ln_1024").vis_ln(q, (seq * 128,), (128,), buf(xi), buf(L(w_)), buf(L(b_)), yb)
            report(tag, case, fetch(yb, xi), L(yref), 1)

        # vis_qkv_pairs: bias + pairwise rope + head-major, planes padded to the tower's 256-row multiple, two chunks
        cq = L("qkv_c.npy")
        ref = L("qkv_y.npy")
        rows_cap = (seq + 255) // 256 * 256
        yb = buf(np.zeros((3, HEADS, rows_cap, HD), np.uint16))
        for lo, hi in ((0, seq // 2), (seq // 2, seq)):
            prog("vis_qkv_pairs").vis_qkv(q, ((hi - lo) * 128,), (128,), buf(cq[lo:hi]), np.uint32(3 * H), buf(L("w_qkv_b.npy")),
                                           buf(inv), yb, np.uint32(lo), np.uint32(rows_cap), np.uint32(h), np.uint32(w))
        got = fetch(yb, np.zeros((3, HEADS, rows_cap, HD), np.uint16))[:, :, :seq]
        for i, name in enumerate("qkv"):
            report(f"vis_qkv_pairs ({name})", case, got[i], ref[i], 1)

        # the attention kernels on the reference's own q, k, v (rope's one-ulp noise is not in it): one segment, the class
        # token first. The rows from seq to rows_cap hold NaN or infinity, as uninitialised memory may, and the output's
        # rows from seq on a sentinel: a kernel that reads or writes past the segment shows it.
        a16, a32 = L("attn_y16.npy"), L("attn_y32.npy")
        planes = np.empty((3, HEADS, rows_cap, HD), np.uint16)
        planes[:] = np.resize(vp.NAN_ROWS, rows_cap * HD).reshape(1, 1, rows_cap, HD)
        planes[:, :, :seq] = ref
        scale_log2 = np.float32(np.float32(HD ** -0.5) * np.float32(1.4426950408889634))
        nsg, wg_rows = flash

        def attend(name, entry, grid_x, local_x):
            ob = buf(np.full((rows_cap, H), vp.SENTINEL, np.uint16))
            getattr(prog(name), entry)(q, (grid_x, HEADS), (local_x, 1), buf(planes), ob, np.uint32(0), np.uint32(seq),
                                       np.uint32(rows_cap), scale_log2)
            out = fetch(ob, np.zeros((rows_cap, H), np.uint16))
            assert (out[seq:] == vp.SENTINEL).all(), f"{name} wrote past the segment"
            return out[:seq]

        plain = attend("vis_attn_hd64", "vis_attn_hd", (seq + 63) // 64 * 64, 64)
        report("vis_attn_hd64 vs sdpa fp32", case, plain, a32, 1)
        report("(sdpa bf16 vs fp32)", case, a16, a32, 8)
        report("vis_attn_hd64 vs sdpa bf16", case, plain, a16, 4)
        got = attend("vis_flash_attn_hd64", "vis_flash_attn", (seq + wg_rows - 1) // wg_rows * 16 * nsg, 16 * nsg)
        report("flash_hd64 vs sdpa fp32", case, got, a32, vp.FLASH_FP32, mean=True)
        report("flash_hd64 vs sdpa bf16", case, got, a16, vp.FLASH_BF16, mean=True)
        report("flash_hd64 vs vis_attn_hd64", case, got, plain, vp.FLASH_REF, mean=True)

        # vis_epi: the layer-scaled residuals, exact gelu, plain bias
        for kernel, cname, bname, yref, ncols, y0, gamma in (
                ("vis_epi_resid_scaled (attn)", "proj_c.npy", "w_proj_b.npy", "proj_y1.npy", H, "ln_x.npy", "w_g1.npy"),
                ("vis_epi_gelu_erf (c_fc)", "fc1_c.npy", "w_fc1_b.npy", "fc1_y.npy", MLP, None, None),
                ("vis_epi_resid_scaled (mlp)", "fc2_c.npy", "w_fc2_b.npy", "fc2_y.npy", H, "proj_y1.npy", "w_g2.npy"),
                ("vis_epi_gelu_erf (proj_in)", "mfc1_c.npy", None, "mfc1_y.npy", PROJ, None, None),
                ("vis_epi_bias (proj_out)", "mfc2_c.npy", None, "mfc2_y.npy", OUT, None, None)):
            cc = L(cname)
            ref = L(yref)
            y = L(y0).copy() if y0 else np.zeros(ref.shape, np.uint16)
            yb = buf(y)
            name = kernel.split(" ")[0]
            bias = buf(L(bname)) if bname else buf(zero)
            extra = (buf(L(gamma)),) if gamma else ()
            prog(name).vis_epi(q, (cc.shape[0] * 256,), (256,), buf(cc), np.uint32(ncols), bias, yb, np.uint32(ncols),
                               np.uint32(ncols), *extra)
            report(kernel, case, fetch(yb, y), ref, 1)
    if bad:
        print("OVER the bar:", bad)
        sys.exit(1)


def run_tower(args):
    """InklingTower::Device::run's walk (src/runtime/vision/inkling_tower.cc), step for step, on the CPU."""
    cl, ctx, q, prog = make_programs(args)
    mf = cl.mem_flags
    flash = vp.flash_shape(args.repo)

    def pad(v, m):
        return (v + m - 1) // m * m

    W = {k[len("model.visual."):]: v for k, v in vp.read_safetensors(args.weights).items() if k.startswith("model.visual.")}
    n_h, n_qkv, n_mlp, n_proj, n_out = pad(H, 256), pad(3 * H, 256), pad(MLP, 256), pad(PROJ, 256), pad(OUT, 256)

    def linear(names, Kp, Np):        # [N][K] (stacked along N) -> [Kp][Np], zero padded
        ws = [np.asarray(W[nm]) for nm in names]
        out = np.zeros((Kp, Np), np.uint16)
        col = 0
        for wm in ws:
            out[:wm.shape[1], col:col + wm.shape[0]] = wm.T
            col += wm.shape[0]
        return out

    def vec(names):
        return np.concatenate([np.asarray(W[nm]) for nm in names])

    e = "backbone.embeddings."
    pe_w = linear([e + "patch_embedding.weight"], PDK, n_h)
    pos = np.asarray(W[e + "position_embedding"])
    cls = f32_to_bf16(bf16_to_f32(np.asarray(W[e + "class_embedding"])) + bf16_to_f32(np.asarray(W[e + "cls_position_embedding"])))
    inv = (np.float32(1) / np.power(np.float32(10000), np.arange(0, 32, 2, dtype=np.float32) / np.float32(32))).astype(np.float32)
    lnp_w, lnp_b = vec(["backbone.ln_pre.weight"]), vec(["backbone.ln_pre.bias"])
    blocks = []
    for l in range(23):
        p = f"backbone.layers.{l}."
        a = p + "self_attn."
        blocks.append(dict(
            ln1w=vec([p + "ln_1.weight"]), ln1b=vec([p + "ln_1.bias"]),
            qkvw=linear([a + "q_proj.weight", a + "k_proj.weight", a + "v_proj.weight"], H, n_qkv),
            qkvb=vec([a + "q_proj.bias", a + "k_proj.bias", a + "v_proj.bias"]),
            projw=linear([a + "out_proj.weight"], H, n_h), projb=vec([a + "out_proj.bias"]), g1=vec([p + "ls_1.gamma"]),
            ln2w=vec([p + "ln_2.weight"]), ln2b=vec([p + "ln_2.bias"]), fc1w=linear([p + "mlp.c_fc.weight"], H, n_mlp),
            fc1b=vec([p + "mlp.c_fc.bias"]), fc2w=linear([p + "mlp.c_proj.weight"], MLP, n_h), fc2b=vec([p + "mlp.c_proj.bias"]),
            g2=vec([p + "ls_2.gamma"])))
    m1, m2 = linear(["proj_in.weight"], MW, n_proj), linear(["proj_out.weight"], PROJ, n_out)
    zero = np.zeros(PROJ, np.uint16)

    def B(a):
        return cl.Buffer(ctx, mf.READ_WRITE | mf.COPY_HOST_PTR, hostbuf=np.ascontiguousarray(a))

    def gemm(A, rows, K, Wm, Np):     # the fp32 sums pf_gemm leaves in C: [rows][Np] (rows past `rows` are never read)
        return (bf16_to_f32(A[:rows, :K]) @ bf16_to_f32(Wm)).astype(np.float32)

    for case in args.cases.split(","):
        d = os.path.join(args.oracle, case)
        meta = json.load(open(os.path.join(d, "case.json")))
        _, rows, cols = meta["grid"]
        n = meta["patches"]
        seq = n + 1
        h, w = 2 * rows, 2 * cols
        ch = min(pad(seq, 256), args.chunk)
        rows_cap = pad(seq, 256)
        patches = np.fromfile(os.path.join(d, "patches.bf16"), np.uint16).reshape(n, PD)
        x = np.zeros((max(rows_cap * H, H + pad(n // 4, 256) * MW),), np.uint16)   # viewed [rows][1024] and [rows][4096] from row 1
        xn = np.zeros((rows_cap, H), np.uint16)
        qkv = np.empty((3, HEADS, rows_cap, HD), np.uint16)   # rows from seq on are never written: NaN, as in the tower
        qkv[:] = np.resize(vp.NAN_ROWS, rows_cap * HD).reshape(1, 1, rows_cap, HD)
        xb, xnb, qkvb_ = B(x), B(xn), B(qkv)

        def launch(name, entry, grid, local, *a):
            getattr(prog(name), entry)(q, grid, local, *a)

        def dev_get(b, like):
            out = np.empty_like(like)
            cl.enqueue_copy(q, out, b)
            return out

        def x_rows(r0, r):
            return dev_get(xb, x)[r0 * H:(r0 + r) * H].reshape(r, H)

        cl.enqueue_copy(q, xnb, cls)    # the class token's row: the embeddings go to xn, ln_pre normalises them into x
        invb = B(inv)
        for r0 in range(0, n, ch):
            r = min(ch, n - r0)
            stage = np.zeros((r, PDK), np.uint16)
            stage[:, :PD] = patches[r0:r0 + r]
            c = gemm(stage, r, PDK, pe_w, n_h)
            launch("vis_embed_pos_halfpix", "vis_embed_pos", (r * 128,), (128,), B(c), np.uint32(n_h), B(zero[:H]), B(pos), xnb,
                   np.uint32(r0), np.uint32(h), np.uint32(w))
        launch("vis_ln_1024", "vis_ln", (seq * 128,), (128,), xnb, B(lnp_w), B(lnp_b), xb)
        scale_log2 = np.float32(np.float32(HD ** -0.5) * np.float32(1.4426950408889634))

        def norm(src, dst, wv, bv):
            launch("vis_ln_1024", "vis_ln", (seq * 128,), (128,), src, B(wv), B(bv), dst)

        def epi(kernel, c, r, ncols, bias, y, ldy, ldc, gamma=None):
            extra = (B(gamma),) if gamma is not None else ()
            launch(kernel, "vis_epi", (r * 256,), (256,), B(c), np.uint32(ldc), B(bias), y, np.uint32(ldy), np.uint32(ncols), *extra)

        for l, b in enumerate(blocks):
            norm(xb, xnb, b["ln1w"], b["ln1b"])
            for r0 in range(0, seq, ch):
                r = min(ch, seq - r0)
                c = gemm(dev_get(xnb, xn)[r0:r0 + r], r, H, b["qkvw"], n_qkv)
                launch("vis_qkv_pairs", "vis_qkv", (r * 128,), (128,), B(c), np.uint32(n_qkv), B(b["qkvb"]), invb, qkvb_,
                       np.uint32(r0), np.uint32(rows_cap), np.uint32(h), np.uint32(w))
            if args.attn == "vis_attn_hd64":
                grid, local = (((seq + 63) // 64) * 64, HEADS), (64, 1)
                entry = "vis_attn_hd"
            else:
                grid, local = ((seq + flash[1] - 1) // flash[1] * 16 * flash[0], HEADS), (16 * flash[0], 1)
                entry = "vis_flash_attn"
            launch(args.attn, entry, grid, local, qkvb_, xnb, np.uint32(0), np.uint32(seq), np.uint32(rows_cap), scale_log2)
            for r0 in range(0, seq, ch):
                r = min(ch, seq - r0)
                c = gemm(dev_get(xnb, xn)[r0:r0 + r], r, H, b["projw"], n_h)
                epi("vis_epi_resid_scaled", c, r, H, b["projb"], xb.get_sub_region(r0 * H * 2, r * H * 2), H, n_h, b["g1"])
            norm(xb, xnb, b["ln2w"], b["ln2b"])
            for r0 in range(0, seq, ch):
                r = min(ch, seq - r0)
                c = gemm(dev_get(xnb, xn)[r0:r0 + r], r, H, b["fc1w"], n_mlp)
                actb = B(np.zeros((ch, MLP), np.uint16))
                epi("vis_epi_gelu_erf", c, r, MLP, b["fc1b"], actb, MLP, n_mlp)
                act = dev_get(actb, np.zeros((ch, MLP), np.uint16))
                c2 = gemm(act, r, MLP, b["fc2w"], n_h)
                epi("vis_epi_resid_scaled", c2, r, H, b["fc2b"], xb.get_sub_region(r0 * H * 2, r * H * 2), H, n_h, b["g2"])
            if args.verbose:
                print(f"  {case}: block {l} done", flush=True)
        xh = dev_get(xb, x)
        hidden = xh[:seq * H].reshape(seq, H)
        merged = n // 4
        out = np.zeros((merged, OUT), np.uint16)
        for m0 in range(0, merged, ch):
            r = min(ch, merged - m0)
            a = xh[H + m0 * MW:H + (m0 + r) * MW].reshape(r, MW)
            c = gemm(a, r, MW, m1, n_proj)
            actb = B(np.zeros((ch, PROJ), np.uint16))
            epi("vis_epi_gelu_erf", c, r, PROJ, zero, actb, PROJ, n_proj)
            act = dev_get(actb, np.zeros((ch, PROJ), np.uint16))
            c2 = gemm(act, r, PROJ, m2, n_out)
            fb = B(np.zeros((ch, OUT), np.uint16))
            epi("vis_epi_bias", c2, r, OUT, zero, fb, OUT, n_out)
            out[m0:m0 + r] = dev_get(fb, np.zeros((ch, OUT), np.uint16))[:r]

        if args.dump:
            os.makedirs(os.path.join(args.dump, case), exist_ok=True)
            np.save(os.path.join(args.dump, case, "hidden.npy"), hidden)
            np.save(os.path.join(args.dump, case, "out.npy"), out)

        def stats(a, b):
            a, b = bf16_to_f32(a) if a.dtype == np.uint16 else a, bf16_to_f32(b) if b.dtype == np.uint16 else b
            cos = (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))
            return cos.mean(), cos.min(), np.abs(a - b).max()
        for what, ours, bf, rws in (("hidden", hidden, "last", seq), ("features", out, "out", merged)):
            ref16 = np.fromfile(os.path.join(d, bf + ".bf16"), np.uint16).reshape(ours.shape)
            ref32 = np.fromfile(os.path.join(d, bf + ".f32"), np.float32).reshape(ours.shape)
            g16, g32 = stats(ref16, ref32), stats(ours, ref32)
            gb = stats(ours, ref16)
            e = 1 - g16[0]
            ok = 1 - g32[0] <= 2 * e + 1e-4 and 1 - gb[0] <= 3 * e + 1e-4 and g32[2] <= 3 * g16[2] + 1e-3
            print(f"  {what:8s} {case:7s} bf16 oracle vs fp32: cos mean {g16[0]:.6f} min {g16[1]:.6f} max|d| {g16[2]:.4g} | "
                  f"ours vs fp32: cos mean {g32[0]:.6f} min {g32[1]:.6f} max|d| {g32[2]:.4g} | ours vs bf16: cos mean {gb[0]:.6f} "
                  f"min {gb[1]:.6f} max|d| {gb[2]:.4g}  {'ok' if ok else '**OUTSIDE THE BARS**'}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Inkling's vision tower kernels on the CPU (PoCL) against transformers")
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
    t = sub.add_parser("tower")
    t.add_argument("--repo", required=True)
    t.add_argument("--oracle", required=True)
    t.add_argument("--weights", required=True)
    t.add_argument("--cases", default="small")
    t.add_argument("--chunk", type=int, default=2048, help="GEMM rows a chunk (the tower's is 2048)")
    t.add_argument("--attn", default="vis_flash_attn_hd64", choices=["vis_flash_attn_hd64", "vis_attn_hd64"],
                   help="the attention kernel the walk launches (the tower's is vis_flash_attn_hd64)")
    t.add_argument("--verbose", action="store_true")
    t.add_argument("--dump", help="a directory to write each case's final hidden rows and features to (.npy, bf16 words)")
    args = ap.parse_args()
    {"refs": make_refs, "run": run_kernels, "tower": run_tower}[args.phase](args)


if __name__ == "__main__":
    main()
