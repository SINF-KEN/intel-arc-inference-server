#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""Stage `export` of tools/quantize/quantize_nemochonk.sh: AutoRound's raw export -> the sidecar.

    finalize.py <raw export dir> <release snapshot> <sidecar dir> [--repo <org/name>]

- tensor names back to the release's: model.py's `layers.<block>.attention.<linear>` ->
  `layers.<sublayer>.attention.<linear>` (the gated-delta mixer's sublayer), plus `.qweight` / `.scales` /
  `.qzeros`; the tuned `w_decay_beta` split back into `w_decay` (its first 24 output columns) and `w_beta` (the
  other 72): qweight [K/8, N], scales [K/64, N] and qzeros [K/64, N/8] run along the output in their last
  dimension, and 24 is a whole qzeros word;
- refused (exit 1): any tensor that is not one of those three, a packed set that is not 7 linears x 32 sublayers
  (5 x 32 for a `--keep-gates-bf16` export), a shape that does not fit the release tensor;
- sidecar.safetensors: the int4 tensors only (everything else is the release's, loaded from it unchanged);
- config.json: AutoRound's quantization_config (extra_config keys renamed the same way) with the rotation
  (`input_rotation`) and the release it belongs to; nemochonk_gdn_recipe.json without local paths; README.md.
"""
import argparse
import glob
import json
import os
import re
import shutil
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M  # noqa: E402

INT4 = (".qweight", ".scales", ".qzeros")
RELEASE = "mistralai/NemoChonk-Nano-95B-A7B-Preview"


def raw_dir(root: str) -> str:
    hits = sorted(glob.glob(os.path.join(root, "**", "config.json"), recursive=True), key=len)
    if not hits:
        sys.exit(f"finalize: no config.json under {root}")
    return os.path.dirname(hits[0])


def read_all(d: str) -> dict:
    out = {}
    for p in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
        with safe_open(p, "pt") as f:
            for n in f.keys():
                out[n] = f.get_tensor(n)
    return out


def rename(cfg: M.Cfg, n: str) -> list[tuple[str, slice | None]]:
    """A raw linear name -> [(release linear name, output columns)]: the gate pair gives two."""
    base = M.export_name(cfg, n)
    if base.endswith("." + M.GATE_PAIR):
        stem = base[: -len(M.GATE_PAIR)]
        hv = cfg.gdp_v_heads
        return [(stem + "w_decay", slice(0, hv)), (stem + "w_beta", slice(hv, None))]
    return [(base, None)]


def split_cols(t: torch.Tensor, suffix: str, cols: slice | None) -> torch.Tensor:
    if cols is None:
        return t
    if suffix == ".qzeros":
        cols = slice(cols.start // 8, None if cols.stop is None else cols.stop // 8)
    return t[:, cols].contiguous()


HF_SNAPSHOT = re.compile(r"[^\s'\"]*/models--([^/\s'\"]+?)--([^/\s'\"]+)/snapshots/([0-9a-f]{12})[0-9a-f]*/?")
LOCAL_PATH = re.compile(r"(?:/home/|/Users/|/root/|/tmp/)[^\s'\"]*")


def public_name(text: str) -> str:
    text = HF_SNAPSHOT.sub(lambda m: f"{m[1]}/{m[2]}@{m[3]}", text)
    return LOCAL_PATH.sub(lambda m: os.path.basename(os.path.normpath(m[0])), text)


def public_recipe(recipe: dict) -> dict:
    """The recipe as it ships: no local path (an HF snapshot path becomes <org>/<name>@<revision, 12 hex>)."""
    def walk(v):
        if isinstance(v, dict):
            return {k: walk(x) for k, x in v.items() if k != "path"}
        if isinstance(v, list):
            return [walk(x) for x in v]
        return public_name(v) if isinstance(v, str) else v
    return walk(recipe)


def readme(recipe: dict, repo: str, n_packed: int, gates: bool) -> str:
    ar, s, c = recipe["autoround"], recipe["settings"], recipe["calibration"]
    q = recipe["quantised"]
    shares = ", ".join(f"{k} {v}" for k, v in c["per_share"].items())
    rev = recipe["snapshot"].split("@")[-1]
    return f"""---
license: other
license_name: mistral-5-ecosystem-open-weight-license
license_link: LICENSE.md
base_model: {RELEASE}
tags: [int4, autoround, gptq, sidecar]
---
# {repo.split("/")[-1]}

The gated-delta projections of [{RELEASE}](https://huggingface.co/{RELEASE}) (revision `{rev}`) in int4,
group 64, symmetric, tuned by AutoRound: a sidecar of {n_packed} packed linears ({len(q["sublayers"])} gated-delta
sublayers x {", ".join(q["linears"])}). Every other weight is the release's, unchanged: the sidecar is used beside
the release, not instead of it. It is made for, and runs on, the B70 inference engine (Intel Arc Pro B70 / B65),
which loads the release and this sidecar together; no other runtime reads it as is.

## Format

- `sidecar.safetensors`: `<release name>.qweight` (int32 [in/8, out], 8 codes a word along the input, lowest first),
  `.scales` (fp16 [in/64, out]), `.qzeros` (0x77777777: symmetric, `w = (q - 8) * scale`): the layout of
  `auto_round:auto_gptq`, no act-order. Names are the release's (`layers.<n>.attention.wq` ...).
- **Pre-rotated:** the stored weight is W' = W R, R block-diagonal with blocks of 128 on the input (H_128 / sqrt(128),
  Sylvester order). The runtime rotates the activation, x' = x R, before the int4 GEMM; the dequantised weight times
  R^T is the weight. {"wq, wk, wv, wo_gate, w_decay, w_beta" if gates else "wq, wk, wv, wo_gate"} share the rotation
  of the normed input; wo reads the rotated o_norm output.{"" if gates else " w_decay and w_beta are not in this sidecar: they stay bf16 as released."}

## Provenance

- AutoRound {ar["version"]} at intel/auto-round `{ar["base"][:12]}` with two local patches ({ar["patched"]})
- scheme {s["scheme"]}, group {s["group_size"]}, sym {s["sym"]}, {s["iters"]} iterations, {s["nsamples"]} samples,
  batch {s["batch_size"]}, seed {s["seed"]}; the blocks tuned in order, each on the previous block's quantised output
- calibration: {c["samples"]} sequences of the model's own continuations in its own chat format (temperature 1.0,
  top-p 1.0, min-p 0.005), at most {c["max_len"]} tokens, {c["tokens"]} tokens in all ({shares}); 64 more held out
  for evaluation; the datasets and their licences are in `nemochonk_gdn_recipe.json`
- the forward AutoRound tuned through restates the makers' reference serving code (fork commit
  `{recipe["fork_commit"][:12]}`) in plain torch, held to it block by block
- made {recipe["made"]}

## Evaluation

No quality evaluation was run on this sidecar: no perplexity, KL or task scores against the release. The only check
is structural (`check_gptq_export.py --nemochonk-gdn`: the packed set, the scales, and every unpacked weight rotated
back within 1.5 int4 steps of the release's, or clipped at an end code; the largest unclipped error measured
0.94 steps).

## Licence

Derived from {RELEASE}; under the release's licence, the Mistral 5 Ecosystem Open-Weight License (`LICENSE.md`,
copied from the release, attribution notice included).
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw")
    ap.add_argument("snapshot")
    ap.add_argument("out")
    ap.add_argument("--repo", default="urakozz/NemoChonk-Nano-95B-A7B-Preview-W4A16-g64-AutoRound")
    a = ap.parse_args()
    cfg = M.Cfg.read(a.snapshot)
    src = M.Source(a.snapshot)
    raw = raw_dir(a.raw)
    with open(os.path.join(raw, "config.json")) as f:
        qc = json.load(f)["quantization_config"]
    t, errs = {}, []
    for n, v in read_all(raw).items():
        suf = next((s for s in INT4 if n.endswith(s)), None)
        if suf is None:
            errs.append(f"{n}: not an int4 tensor")
            continue
        for name, cols in rename(cfg, n[: -len(suf)]):
            t[name + suf] = split_cols(v, suf, cols)
    linears = sorted({n.rsplit(".", 1)[0] for n in t})
    for ln in linears:
        if ln + ".weight" not in src:
            errs.append(f"{ln}: not a release linear")
            continue
        out_f, in_f = src.handles[src.map[ln + ".weight"]].get_slice(ln + ".weight").get_shape()
        ng = -(-in_f // 64)   # a partial last group is padded
        want = {".qweight": [in_f // 8, out_f], ".scales": [ng, out_f], ".qzeros": [ng, out_f // 8]}
        for s, shp in want.items():
            if ln + s not in t or list(t[ln + s].shape) != shp:
                errs.append(f"{ln}{s}: {list(t[ln + s].shape) if ln + s in t else 'missing'}, want {shp}")
    gates = any(ln.endswith(".w_beta") for ln in linears)
    n_want = len(M.gdp_blocks(cfg)) * (7 if gates else 5)
    if len(linears) != n_want:
        errs.append(f"{len(linears)} packed linears, want {n_want}")
    if errs:
        for e in errs[:20]:
            print("REFUSED:", e)
        sys.exit(f"finalize: {len(errs)} problem(s)")
    if isinstance(qc.get("extra_config"), dict):
        qc["extra_config"] = {rename(cfg, k)[0][0]: v for k, v in qc["extra_config"].items()}
    qc["block_name_to_quantize"] = "layers"
    qc["input_rotation"] = {"kind": "block_hadamard", "block": 128, "normalised": True, "order": "sylvester",
                            "stored": "W R", "runtime": "x R"}
    os.makedirs(a.out, exist_ok=True)
    tmp = os.path.join(a.out, "sidecar.safetensors.tmp")
    save_file(t, tmp, metadata={"format": "pt"})
    os.replace(tmp, os.path.join(a.out, "sidecar.safetensors"))
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump({"base_model": RELEASE, "base_revision": os.path.basename(os.path.normpath(a.snapshot)),
                   "sidecar": "sidecar.safetensors", "quantization_config": qc}, f, indent=2)
    with open(os.path.join(raw, "..", "nemochonk_gdn_recipe.json") if not os.path.isfile(
            os.path.join(a.raw, "nemochonk_gdn_recipe.json")) else os.path.join(a.raw, "nemochonk_gdn_recipe.json")) as f:
        recipe = public_recipe(json.load(f))
    with open(os.path.join(a.out, "nemochonk_gdn_recipe.json"), "w") as f:
        json.dump(recipe, f, indent=1)
    with open(os.path.join(a.out, "README.md"), "w") as f:
        f.write(readme(recipe, a.repo, len(linears), gates))
    if os.path.isfile(os.path.join(a.snapshot, "LICENSE.md")):
        shutil.copyfile(os.path.join(a.snapshot, "LICENSE.md"), os.path.join(a.out, "LICENSE.md"))
    print(f"finalize: {len(linears)} packed linears ({'gates int4' if gates else 'gates bf16'}) -> {a.out}")


if __name__ == "__main__":
    main()
