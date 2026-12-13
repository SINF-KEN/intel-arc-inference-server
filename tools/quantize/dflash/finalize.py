#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""Stage `export` of tools/quantize/quantize_dflash.sh: AutoRound's raw export -> the drafter checkpoint.

    finalize.py <raw export dir> <source drafter snapshot> <checkpoint dir>

- tensor names back to the checkpoint's (model.py's `encoder.fc.*` / `encoder.hidden_norm.*` -> `fc.*` /
  `hidden_norm.*`), in the tensors and in quantization_config (extra_config keys, block_name_to_quantize);
- every unpacked tensor is the source's, bit for bit: the norms, the conv base kernels, the selector codebooks.
  AutoRound on a CPU without bf16 writes them as fp32 widenings: those are checked to be exactly the widened source
  and replaced by the source's bytes; anything else is refused (exit 1);
- every source tensor is either packed (`.qweight` / `.scales` / `.qzeros`) or shipped unpacked; no embedding,
  no head (the target's are shared);
- config.json = the source's (architectures DFlash2DraftModel, dflash_config) + AutoRound's quantization_config;
  `mask_embedding.pt` / `mask_embedding.safetensors` copied byte for byte when the source ships one;
- dflash_recipe.json (autoround_run.py) and README.md with the provenance, both without a local path (public_recipe):
  a snapshot in the HF cache becomes `<org>/<name>@<revision, 8 hex>`, AutoRound its version and upstream commit, the
  taps and the output folder are left out;
- DSpine: serial_tables.safetensors, the refinement's tables from the target's bf16 lm_head (`--target-head`, the
  head the drafter was trained against) and the source's bridge, in fp32 sums rounded to bf16 once (build_serial_tables):
  tg [vocab][rank] = bf16(bf16(head * norm.weight) @ feature_write_weights[last]), tsv [vocab][2 rank] =
  bf16(bf16(sqrt(code_size) codebook) @ [predecessor_gate; prev]^T). `--serial-tables` writes only them into an
  existing export.
"""
import argparse
import glob
import json
import math
import os
import re
import shutil
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M  # noqa: E402

INT4 = (".qweight", ".scales", ".qzeros", ".g_idx")
MASK_FILES = ("mask_embedding.pt", "mask_embedding.safetensors")
# DSpine: not shipped - the codebook (the engine reads TSV, built from it), the zero terminal projection, the version
# scalars (checked 1); the rest of the code bridge ships as the source's bytes (model.py keeps it out of AutoRound)
DSPINE_DROPPED = ("selected_prefix_bridge.codebook", "selected_prefix_bridge.out.weight",
                  "draft_block_causal_version", "last_write_refine_version",
                  "selected_prefix_bridge.independent_write_version", "selected_prefix_bridge.terminal_disabled_version")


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


def rename_qc(qc: dict) -> dict:
    qc = dict(qc)
    if isinstance(qc.get("extra_config"), dict):
        qc["extra_config"] = {M.export_name(k): v for k, v in qc["extra_config"].items()}
    def fc(b):
        if isinstance(b, list):
            return [fc(x) for x in b]
        return ",".join("fc" if s == "encoder" else s for s in b.split(","))
    if qc.get("block_name_to_quantize") is not None:
        qc["block_name_to_quantize"] = fc(qc["block_name_to_quantize"])
    return qc


HF_SNAPSHOT = re.compile(r"[^\s'\"]*/models--([^/\s'\"]+?)--([^/\s'\"]+)/snapshots/([0-9a-f]{8})[0-9a-f]*/?")
LOCAL_PATH = re.compile(r"(?:/home/|/Users/|/root/|/tmp/)[^\s'\"]*")


def public_name(text: str) -> str:
    """`text` with every HF cache snapshot path as <org>/<name>@<revision, 8 hex> and any other local path as its last
    component."""
    text = HF_SNAPSHOT.sub(lambda m: f"{m[1]}/{m[2]}@{m[3]}", text)
    return LOCAL_PATH.sub(lambda m: os.path.basename(os.path.normpath(m[0])), text)


def public_recipe(recipe: dict) -> dict:
    """The recipe as it ships: no local path. AutoRound is its version and the upstream intel/auto-round commit our
    checkout sits on (the checkout's own commit only adds a dataset cache this calibration does not read); the call's
    output folder and the taps folder are left out."""
    def walk(v):
        if isinstance(v, dict):
            return {k: walk(x) for k, x in v.items()}
        if isinstance(v, list):
            return [walk(x) for x in v]
        return public_name(v) if isinstance(v, str) else v
    ar = recipe["autoround"]
    out = walk({k: v for k, v in recipe.items() if k != "autoround"})
    out["autoround"] = {"version": ar["version"], "commit": ar.get("base") or ar["commit"], "patched": ar["patched"]}
    if "call" in recipe:
        out["call"] = public_name(re.sub(r"quantize_and_save\('[^']*', ", "quantize_and_save(", recipe["call"]))
    out["calibration"].pop("taps", None)
    return out


def readme(recipe: dict, source: str, repo: str) -> str:
    ar, s, c = recipe["autoround"], recipe["settings"], recipe["calibration"]
    dspine = bool(recipe.get("dropped"))
    quantised = ("fc, every layer's q/k/v/o_proj, gate/up/down_proj" if dspine else
                 "fc, every layer's q/k/v/o_proj, gate/up/down_proj, attention_conv / mlp_conv kernel_projection,\n"
                 "  candidate_selector.hidden_projection")
    dropped = f"; not shipped: {', '.join(recipe['dropped'])}" if dspine else ""
    return f"""# {repo.split("/")[-1]}, W4A16 g64 (AutoRound, tuned)

`{repo}` (`{os.path.basename(os.path.normpath(source))[:8]}`) quantised by
`tools/quantize/quantize_dflash.sh`: int4 symmetric, group 64, `auto_round:auto_gptq`
(`w = (q - 8) * scale`, qzeros 0x77777777, no act-order).

## Quantisation provenance

- tool: auto-round {ar['version']} at intel/auto-round commit `{ar['commit']}` (AR_PATCH={ar['patched']})
- recipe: scheme {s['scheme']}, group_size {s['group_size']}, sym {s['sym']}, iters {s['iters']}, nsamples
  {s['nsamples']}, batch_size {s['batch_size']}, seed {s['seed']}, format {s['format']}, quant_lm_head
  {s['quant_lm_head']} (the embedding and head are the target's); the full call is in dflash_recipe.json
- quantised: {quantised}; kept at source precision (bitwise): {', '.join(recipe['kept_source_precision'])}{dropped}
- calibration: the {"DSpineDraftModel" if dspine else "DFlash2DraftModel"} forward (block size {c['block_size']}, {c['anchors_per_sample']}
  blocks per sample, {c['context_rows']} context rows) on the quantised target's taps at layers
  {c['target_layer_ids']} (`{c['target']}`), {c['samples']} samples over {c['requests_used']} requests of
  {', '.join(c['recordings'])}; held out: {', '.join(c['held_out'])}
- made {recipe['made']} in {recipe['seconds']} s (torch {recipe['torch']})
"""


def target_lm_head(target: str) -> torch.Tensor:
    """The target's lm_head.weight (bf16 as stored), from its index's shard."""
    with open(os.path.join(target, "model.safetensors.index.json")) as f:
        wm = json.load(f)["weight_map"]
    names = [n for n in wm if n.endswith("lm_head.weight") and not n.startswith("mtp.")]
    if len(names) != 1:
        sys.exit(f"finalize: {target}: lm_head.weight ambiguous: {names}")
    with safe_open(os.path.join(target, wm[names[0]]), "pt") as f:
        return f.get_tensor(names[0])


def serial_tables(source: str, target: str, out: str, chunk: int = 8192) -> None:
    src_map = M.ref._weight_map(source)

    def src(n):
        with safe_open(src_map[n], "pt") as f:
            return f.get_tensor(n)

    with open(os.path.join(source, "config.json")) as f:
        code = json.load(f)["dflash_config"]["selected_prefix_code_bridge"]["code_size"]
    bp = "selected_prefix_bridge."
    head, nw = target_lm_head(target), src("norm.weight").float()
    wb = src(bp + "feature_write_weights")[-1].float()                                   # [H, R]
    pv = torch.cat([src(bp + "predecessor_gate.weight"), src(bp + "prev.weight")], 0).float()   # [2R, C]
    codebook = src(bp + "codebook")
    if head.shape[0] != codebook.shape[0] or head.shape[1] != wb.shape[0]:
        sys.exit(f"finalize: the target's lm_head {list(head.shape)} does not fit the drafter's codebook / bridge")
    tg, tsv = [], []
    for a in range(0, head.shape[0], chunk):
        b = min(a + chunk, head.shape[0])
        tg.append(torch.matmul((head[a:b].float() * nw).to(torch.bfloat16).float(), wb).to(torch.bfloat16))
        tsv.append(torch.matmul((math.sqrt(code) * codebook[a:b].float()).to(torch.bfloat16).float(), pv.t())
                   .to(torch.bfloat16))
    os.makedirs(out, exist_ok=True)
    tmp = os.path.join(out, "serial_tables.safetensors.tmp")
    save_file({"tg": torch.cat(tg).contiguous(), "tsv": torch.cat(tsv).contiguous()}, tmp, metadata={"format": "pt"})
    os.replace(tmp, os.path.join(out, "serial_tables.safetensors"))
    print(f"finalize: serial tables tg {list(head.shape[:1]) + [wb.shape[1]]}, tsv {list(head.shape[:1]) + [pv.shape[0]]}"
          f" from {target}'s lm_head -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw")
    ap.add_argument("source")
    ap.add_argument("out")
    ap.add_argument("--drafter-repo", default="z-lab/Qwen3.8-27B-DFlash2", help="the source drafter's repo id (the README)")
    ap.add_argument("--target-head", help="DSpine: the target snapshot whose bf16 lm_head the serial tables are built from")
    ap.add_argument("--serial-tables", action="store_true", help="DSpine: only the serial tables, into OUT (RAW unread)")
    a = ap.parse_args()
    if a.serial_tables:
        if not a.target_head:
            sys.exit("finalize: --serial-tables needs --target-head")
        serial_tables(a.source, a.target_head, a.out)
        return
    raw = raw_dir(a.raw)
    with open(os.path.join(raw, "config.json")) as f:
        qc = rename_qc(json.load(f)["quantization_config"])
    with open(os.path.join(a.source, "config.json")) as f:
        cfg = json.load(f)
    src_map = M.ref._weight_map(a.source)
    handles = {}

    def src(n):
        if src_map[n] not in handles:
            handles[src_map[n]] = safe_open(src_map[n], "pt")
        return handles[src_map[n]].get_tensor(n)

    t = {M.export_name(n): v for n, v in read_all(raw).items()}
    dspine = M.is_dspine(a.source)
    if dspine:
        for n in src_map:
            if n.startswith("selected_prefix_bridge.") and n not in DSPINE_DROPPED:
                t[n] = src(n)
            if n in DSPINE_DROPPED and n.endswith("_version") and int(src(n)) != 1:
                sys.exit(f"finalize: {n} is {int(src(n))}, not 1")
    errs, restored = [], 0
    for n in list(t):
        if n.endswith(INT4):
            continue
        if n not in src_map:
            errs.append(f"{n}: not a source tensor")
            continue
        s = src(n)
        if t[n].dtype == s.dtype and torch.equal(t[n], s):
            continue
        if t[n].dtype == torch.float32 and s.dtype != torch.float32 and torch.equal(t[n], s.float()):
            t[n] = s
            restored += 1
        else:
            errs.append(f"{n}: {t[n].dtype} {list(t[n].shape)} is not the source's {s.dtype} {list(s.shape)}")
    for n in src_map:
        if dspine and n in DSPINE_DROPPED:
            continue
        if n not in t and n[: -len(".weight")] + ".qweight" not in t:
            errs.append(f"{n}: in the source, neither shipped nor packed")
    if errs:
        for e in errs[:20]:
            print("REFUSED:", e)
        sys.exit(f"finalize: {len(errs)} problem(s)")
    os.makedirs(a.out, exist_ok=True)
    save_file(t, os.path.join(a.out, "model.safetensors.tmp"), metadata={"format": "pt"})
    os.replace(os.path.join(a.out, "model.safetensors.tmp"), os.path.join(a.out, "model.safetensors"))
    cfg["quantization_config"] = qc
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    for m in MASK_FILES:
        if os.path.isfile(os.path.join(a.source, m)):
            shutil.copyfile(os.path.join(a.source, m), os.path.join(a.out, m))
    recipe_path = os.path.join(a.raw, "dflash_recipe.json")
    with open(recipe_path) as f:
        recipe = public_recipe(json.load(f))
    with open(os.path.join(a.out, "dflash_recipe.json"), "w") as f:
        json.dump(recipe, f, indent=1)
    with open(os.path.join(a.out, "README.md"), "w") as f:
        f.write(readme(recipe, a.source, a.drafter_repo))
    if dspine and a.target_head:
        serial_tables(a.source, a.target_head, a.out)
    elif dspine:
        print("finalize: no --target-head: serial_tables.safetensors not built (finalize.py --serial-tables)")
    packed = sum(1 for n in t if n.endswith(".qweight"))
    print(f"finalize: {packed} packed linears, {len(t) - 3 * packed} source tensors bitwise "
          f"({restored} restored from fp32) -> {a.out}")


if __name__ == "__main__":
    main()
