#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""d1-Omni-2B or d1-2B (text model) -> our W8A8 file: AutoRound INT8_W8A8 over the model rotated by the l0-int8
pass's R_K. The model is the snapshot's (d1_ref.model_of: its config.json model_type), at d1_ref's pinned revision;
the header records its repository and revision, which the engine checks.

    d1_w8a8.py quant SNAPSHOT --out DIR [--iters 200] [--nsamples 128] [--seqlen 2048] [--batch-size 8]
                                        [--seed 42] [--device cpu|xpu] [--threads 22]
    d1_w8a8.py check SNAPSHOT DIR/d1-w8a8.safetensors
    d1_w8a8.py calib SNAPSHOT [--nsamples 128] [--seqlen 2048] [--seed 42]      the calibration set's summary

quant: model.py's D1Calib (d1_ref's forward as modules) in fp32, every layer linear's input side rotated by R_K
(`R_KRotation`, an AutoRound `BaseRotation`: model.fold, W R_K with x R_K in a pre-hook - the rotation the engine's
int8 pass applies, the same signs and blocks), then AutoRound with the INT8_W8A8 scheme (int8 weights symmetric per
output channel, int8 activations symmetric per row, dynamic) whose activation rounding is the engine's own
(`int_b70`: s = max|x R_K| / 127, q = sat_rte(x R_K / s), pf_had_quant's form, in place of AutoRound's max / 128
with a clip), sign-SGD `--iters` iterations on calib.py's synthetic d1 requests (`--nsamples` x `--seqlen` tokens,
packed by d1's own prompt and `set` packing). `--iters 0` runs AutoRound's plain RTN: a quick smoke test of the
pipeline, not a product. fp32 throughout (`amp` off): the box CPU has no bf16 (`--device cpu`), and on a card
(`--device xpu`) bf16 would round W R_K before its int8 rounding. The file is written from the tuned layers' own
int8 and scales (no AutoRound export format): FILE, its layout in `HEADER_LAYOUT`.

check: the file against the checkpoint - names, shapes, the padding, and every int8 within 1 of a direct rounding of
W R_K (from the bf16 checkpoint) at the file's own scales, clamped as AutoRound clamps; the last line is
"D1 W8A8: OK <file>" or "D1 W8A8: FAIL ...".
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import model as M  # noqa: E402
from calib import CalibData  # noqa: E402

ref = M.ref
FILE = "d1-w8a8.safetensors"
FORMAT, VERSION = "b70-d1-w8a8", 1
HEADER_LAYOUT = {
    "w8": "<name>.w8: int8 [Kq/4][Np][4] = u32 [Kq/4][Np] in VNNI-4 (byte k % 4 of word (k / 4, n) is q[n][k]), the "
          "layout pf_gemm_i8 reads and Int8State::make_resident holds, one slab over all Np columns (ldb = Np)",
    "ws": "<name>.ws: fp32 [Np], the column scales: W R_K ~= q x ws; AutoRound's symmetric full range (q in "
          "[-128, 127], the largest-magnitude weight of a column at -128, so ws may be negative)",
    "padding": "Kq = K rounded up to 1024 (x and W zero-extended before rotating, as pf_quant_had / pf_requant_rot "
               "PAD_K); Np = N rounded up to 1024 (the slab width), the padded columns q 0 and ws 1",
    "activations": "the engine quantises each row of x R_K: s = max|x R_K| / 127, q = sat_rte(x R_K x (1 / s))",
}
ROTATION = {"form": "R_K = D_K blockdiag(H_1024) / 32, x' = x R_K, W' = W R_K (y = x' W'^T)", "block": 1024,
            "signs": "D_K: std::mt19937 seeded with Kq, one output per k in order, odd -> -1 "
                     "(src/runtime/prefill/int8_signs.h)",
            "hadamard": "natural-order Sylvester H_1024, H[i][j] = (-1)^popcount(i & j)"}
KEPT_BF16 = ["embed_tokens (the tied head)", "every norm (operator / ffn / post / q / k / embedding_norm)",
             "conv taps (conv.conv.weight)", "attention", "vision, audio, projectors, codebook, depth decoder (unused)"]


class NoTokenizer:
    """AutoRound wants a tokenizer for a model object; the samples carry their own attention_mask."""
    pad_token = pad_token_id = eos_token_id = None


def check_snapshot(snapshot: Path) -> None:
    """The weights at the code's pinned revision: a Hugging Face cache snapshot is named by its commit."""
    name, model = snapshot.resolve().name, ref.model_of(snapshot)
    if len(name) == 40 and all(c in "0123456789abcdef" for c in name) and name != model.revision:
        raise SystemExit(f"{snapshot} is revision {name} of {model.repo}; d1_ref pins {model.revision}")


def engine_parts(text, i: int) -> dict:
    """Each linear's engine name -> (fuse, [(checkpoint part, rows)]) of layer i, in the file's column order."""
    p, ff = f"layers.{i}.", text.c.intermediate_size
    if text.kinds[i] == "conv":
        d = text.hidden
        mixer = {p + "conv.in_proj": ("single", [("conv.in_proj (B, C, x)", 3 * d)]),
                 p + "conv.out_proj": ("single", [("conv.out_proj", d)])}
    else:
        q, kv = text.heads * text.head_dim, text.kv * text.head_dim
        mixer = {p + "self_attn.qkvg": ("concat", [("self_attn.q_proj", q), ("self_attn.k_proj", kv),
                                                   ("self_attn.v_proj", kv), ("self_attn.gate_proj", text.heads)]),
                 p + "self_attn.o_proj": ("single", [("self_attn.o_proj", text.hidden)])}
    return {**mixer, p + "feed_forward.w13": ("interleave16", [("feed_forward.w1", ff), ("feed_forward.w3", ff)]),
            p + "feed_forward.w2": ("single", [("feed_forward.w2", text.hidden)])}


def interleave16(rows: torch.Tensor) -> torch.Tensor:
    """gate||up stacked [2F][...] -> 16 gate rows, 16 up rows, ... (common/repack.h cols_interleave16)."""
    f = rows.shape[0] // 2
    if f % 16:
        raise ValueError(f"interleave16 needs 16-divisible halves, not {f}")
    g, u = rows[:f].reshape(f // 16, 16, *rows.shape[1:]), rows[f:].reshape(f // 16, 16, *rows.shape[1:])
    return torch.stack([g, u], 1).reshape(rows.shape)


def to_engine(q: torch.Tensor, ws: torch.Tensor, fuse: str) -> tuple[torch.Tensor, torch.Tensor]:
    """q [N][Kq] int8 and ws [N] in D1Text's row order -> the file's: fused order, N padded to 1024."""
    if fuse == "interleave16":
        q, ws = interleave16(q), interleave16(ws)
    pad = (-q.shape[0]) % M.ROT_BLOCK
    q = torch.cat([q, torch.zeros(pad, q.shape[1], dtype=q.dtype)])
    ws = torch.cat([ws, torch.ones(pad, dtype=ws.dtype)])
    return q, ws


def tuned_int8(lin) -> tuple[torch.Tensor, torch.Tensor]:
    """A quantised linear's int8 and fp32 scales from AutoRound's result on the layer: the fake-quantised weight
    (scale x q) and `scale` [N, 1]."""
    if getattr(lin, "scale", None) is None:
        raise RuntimeError("the linear carries no AutoRound scale: it was not quantised")
    w = lin.weight.detach().float().cpu()
    s = lin.scale.detach().float().cpu().reshape(-1)
    v = w / s[:, None]
    q = torch.round(v)
    if (v - q).abs().max() > 1e-3 or q.min() < -128 or q.max() > 127:
        raise RuntimeError(f"the weight is not int8 x scale (off by {(v - q).abs().max():.3g}, "
                           f"range {q.min():.0f}..{q.max():.0f})")
    return q.to(torch.int8), s


def write_file(path: Path, tensors: dict, header: dict) -> None:
    """tensors: name -> (q [Np][Kq] int8, ws [Np] fp32), written as <name>.w8 (VNNI-4) and <name>.ws."""
    from safetensors.torch import save_file

    out = {}
    for name, (q, ws) in tensors.items():
        n, kq = q.shape
        out[name + ".w8"] = q.reshape(n, kq // 4, 4).transpose(0, 1).contiguous()
        out[name + ".ws"] = ws.float().contiguous()
    save_file(out, str(path), metadata={"b70": json.dumps(header)})


def read_file(path: Path) -> tuple[dict, dict]:
    """(header, name -> (q [Np][Kq] int8, ws [Np] fp32)): write_file's inverse."""
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as f:
        header = json.loads(f.metadata()["b70"])
        names = sorted({k.rsplit(".", 1)[0] for k in f.keys()})
        tensors = {}
        for n in names:
            w8 = f.get_tensor(n + ".w8")
            tensors[n] = (w8.transpose(0, 1).reshape(w8.shape[1], w8.shape[0] * 4).contiguous(), f.get_tensor(n + ".ws"))
    return header, tensors


def autoround_info() -> dict:
    import auto_round

    return {"version": auto_round.__version__, "path": os.path.dirname(auto_round.__file__),
            "commit": os.environ.get("AR_COMMIT", "?"), "base": os.environ.get("AR_BASE", "?"),
            "ref": os.environ.get("AR_REF", "?"), "repo": os.environ.get("AR_REPO", "?"),
            "patched": os.environ.get("AR_PATCH", "?")}


def autoround_parts():
    """The rotation and the engine's activation rounding, registered with AutoRound (imported here: `check` and
    `calib` run without it)."""
    from auto_round.algorithms.transforms.base import BaseRotation, BaseRotationConfig
    from auto_round.data_type.register import QUANT_FUNC_WITH_DTYPE, register_dtype
    from auto_round.data_type.utils import round_ste

    @dataclasses.dataclass
    class R_KConfig(BaseRotationConfig):
        """No fields of its own: R_K is fixed by each linear's K."""
        algorithm: str = "b70_rk"

        def can_compile_block_forward(self) -> bool:
            return False

    if "b70_rk" not in BaseRotation._REGISTRY:
        @BaseRotation.register("b70_rk")
        class R_KRotation(BaseRotation):
            """The l0-int8 pass's R_K folded into every layer linear's input side (model.fold)."""

            def apply_to_model(self, model, data_type="int", **kwargs):
                M.fold(model)
                return model

    if "int_b70_sym" not in QUANT_FUNC_WITH_DTYPE:
        @register_dtype("int_b70_sym")
        def quant_rows_engine(tensor, bits=8, group_size=-1, **kwargs):
            """pf_had_quant's rows on the already rotated x: s = max|x| / 127 per row, q = round(x / s) (half
            to even, straight-through), de-quantised. The tuning coefficients AutoRound passes for activations
            (max_scale, min_scale) stay 1 for dynamic rows and are not applied."""
            if bits != 8 or group_size != -1:
                raise ValueError(f"int_b70 is int8 per row, not {bits} bits group {group_size}")
            x = tensor.float()
            s = x.abs().amax(-1, keepdim=True) / 127.0
            iv = torch.where(s == 0, torch.zeros_like(s), 1.0 / s)
            q = torch.clamp(round_ste(x * iv), -128.0, 127.0)
            return (q * s).to(tensor.dtype), s, None

    return R_KConfig


def run(snapshot: Path, out: Path, iters: int, nsamples: int, seqlen: int, batch_size: int, seed: int,
        device: str, threads: int):
    """quant: AutoRound over the rotated model, the file written. Returns (file, model, linears, calibration)."""
    from auto_round import AutoRound
    from auto_round.schemes import preset_name_to_scheme

    torch.set_num_threads(threads)
    if device == "xpu" and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        raise SystemExit(f"--device xpu: torch {torch.__version__} at {torch.__file__} sees no xpu device")
    check_snapshot(snapshot)
    R_KConfig = autoround_parts()
    t0 = time.time()
    r = ref.reader(ref.d1_package(ref.model_of(snapshot)))(snapshot, torch.float32)
    data = CalibData(r, nsamples, seqlen, seed)
    summary = data.summary()
    print("calibration: " + json.dumps(summary), flush=True)
    text = r.text
    model = M.build(text)
    text.w.clear()   # the model holds the tensors; fold replaces the linears' own
    lins = model.linears()
    scheme = dataclasses.replace(preset_name_to_scheme("INT8_W8A8"), act_data_type="int_b70")
    kw = {"iters": iters, "nsamples": nsamples, "seqlen": seqlen, "batch_size": batch_size, "seed": seed,
          "device_map": device, "amp": False, "scale_dtype": "fp32", "low_cpu_mem_usage": False,
          "low_gpu_mem_usage": device != "cpu", "disable_model_free": True, "enable_torch_compile": False,
          "to_quant_block_names": M.blocks(model)}
    algorithm = "signround" if iters > 0 else "rtn"
    call = (f"AutoRound(D1Calib, tokenizer=NoTokenizer(), scheme={scheme!r}, alg_configs=[{algorithm!r}, "
            f"R_KConfig()], dataset=CalibData(...), " + ", ".join(f"{k}={v!r}" for k, v in kw.items()) +
            ").quantize()")
    print(call, flush=True)
    ar = AutoRound(model, tokenizer=NoTokenizer(), scheme=scheme, alg_configs=[algorithm, R_KConfig()],
                   dataset=data, **kw)
    ar.quantize()
    tensors, meta = {}, {}
    for i in range(len(text.kinds)):
        for name, (fuse, parts) in engine_parts(text, i).items():
            lin = lins[name]
            q, ws = to_engine(*tuned_int8(lin), fuse)
            tensors[name] = (q, ws)
            meta[name] = {"K": lin.b70_k, "Kq": lin.in_features, "N": lin.out_features, "Np": q.shape[0],
                          "fuse": fuse, "parts": parts}
    header = {
        "format": FORMAT, "version": VERSION,
        "model": {"repo": text.model.repo, "revision": text.model.revision, "snapshot": snapshot.resolve().name,
                  "layer_types": text.kinds},
        "rotation": ROTATION, "layout": HEADER_LAYOUT, "tensors": meta, "kept_bf16": KEPT_BF16,
        "autoround": {**autoround_info(), "call": call, "algorithm": algorithm,
                      "scheme": "INT8_W8A8, activations int_b70 (the engine's per-row rounding)",
                      "smoke_test_only": iters == 0},
        "calibration": summary, "torch": torch.__version__, "seconds": round(time.time() - t0),
        "made": time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime()),
    }
    out.mkdir(parents=True, exist_ok=True)
    path = out / FILE
    write_file(path, tensors, header)
    print(f"wrote {path}: {len(tensors)} linears, {sum(q.numel() for q, _ in tensors.values()) / 2**20:.0f} MiB of "
          f"int8, {header['seconds']} s", flush=True)
    return path, model, lins, data


def source_rows(text, name: str, fuse: str) -> torch.Tensor:
    """The checkpoint's weight [N][K] of an engine linear, in D1Text's row order (before interleave16)."""
    key = {"single": name + ".weight", "concat": name, "interleave16": name}[fuse]
    return text.w[key]


def check(snapshot: Path, path: Path) -> bool:
    header, tensors = read_file(path)
    ok = header.get("format") == FORMAT and header.get("version") == VERSION
    if not ok:
        print(f"{path}: format {header.get('format')!r} version {header.get('version')!r}, not {FORMAT} {VERSION}")
    text = ref.D1Text(snapshot, torch.float32)
    if (header["model"]["repo"], header["model"]["revision"]) != (text.model.repo, text.model.revision):
        print(f"quantised from {header['model']['repo']} {header['model']['revision']}, the snapshot is "
              f"{text.model.repo} {text.model.revision}")
        return False
    if header["model"]["layer_types"] != text.kinds:
        print("layer types differ from the checkpoint's")
        return False
    want = {n: v for i in range(len(text.kinds)) for n, v in engine_parts(text, i).items()}
    if set(want) != set(tensors):
        print(f"linears: missing {sorted(set(want) - set(tensors))[:4]}, extra {sorted(set(tensors) - set(want))[:4]}")
        return False
    worst, moved, total = 0, 0, 0
    for name, (fuse, _) in want.items():
        q, ws = tensors[name]
        w = source_rows(text, name, fuse)
        n, k = w.shape
        kq, np_ = M.padded_k(k), -(-n // M.ROT_BLOCK) * M.ROT_BLOCK
        meta = header["tensors"][name]
        if q.shape != (np_, kq) or ws.shape != (np_,) or (meta["K"], meta["Kq"], meta["N"], meta["Np"]) != (k, kq, n, np_):
            print(f"{name}: q {tuple(q.shape)} ws {tuple(ws.shape)}, want ({np_}, {kq}) and ({np_},)")
            ok = False
            continue
        if q[n:].any() or not torch.equal(ws[n:], torch.ones(np_ - n)):
            print(f"{name}: a padded column is not q 0, ws 1")
            ok = False
        wr = M.rotate(w.double(), k)
        if fuse == "interleave16":
            wr = interleave16(wr)
        direct = torch.clamp(torch.round(wr / ws[:n, None].double()), -128, 127)
        d = (q[:n].double() - direct).abs()
        worst, moved, total = max(worst, int(d.max())), moved + int((d > 0).sum()), total + d.numel()
        if d.max() > 1:
            print(f"{name}: an int8 is {int(d.max())} from the direct rounding of W R_K at the file's scales")
            ok = False
    print(f"{len(tensors)} linears; int8 off the direct rounding of W R_K: {moved} of {total} "
          f"({100 * moved / max(total, 1):.2f} %), at most {worst}")
    print(("D1 W8A8: OK " if ok else "D1 W8A8: FAIL - the lines above say what - ") + str(path))
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("quant", "check", "calib"):
        p = sub.add_parser(name)
        p.add_argument("snapshot", type=Path)
        if name == "check":
            p.add_argument("file", type=Path)
            continue
        p.add_argument("--nsamples", type=int, default=128)
        p.add_argument("--seqlen", type=int, default=2048)
        p.add_argument("--seed", type=int, default=42)
        if name == "quant":
            p.add_argument("--out", type=Path, required=True)
            p.add_argument("--iters", type=int, default=200)
            p.add_argument("--batch-size", type=int, default=8)
            p.add_argument("--device", choices=("cpu", "xpu"), default="cpu")
            p.add_argument("--threads", type=int, default=22)
    a = ap.parse_args()
    if a.command == "check":
        sys.exit(0 if check(a.snapshot, a.file) else 1)
    if a.command == "calib":
        # the prompts only: the smaller load
        r = ref.reader(ref.d1_package(ref.model_of(a.snapshot)))(a.snapshot, torch.bfloat16)
        print(json.dumps(CalibData(r, a.nsamples, a.seqlen, a.seed).summary(), indent=1))
        return
    if a.device == "cpu":
        from tools.oracle import cpu_lock

        cpu_lock.hold()
    run(a.snapshot, a.out, a.iters, a.nsamples, a.seqlen, a.batch_size, a.seed, a.device, a.threads)


if __name__ == "__main__":
    main()
