#!/usr/bin/env python3
"""Refuse an AutoRound export unless the engine's loader would take it, byte for byte.

What `loader::QuantConfig::parse`, `LinearSrc::classify` and
`assert_quant_invariants` (src/loader/quant.{h,cc}, docs/13-loader.md) accept,
checked offline on the safetensors headers plus the few tensors whose *values*
matter (every .qzeros word, every .scales f16, every .g_idx):

  config   quantization_config: bits 4, group_size 64 (or --group), sym true,
           desc_act false or absent, quant_method gptq | auto-round,
           packing_format auto_round:auto_gptq when present, `dynamic` only
           "-:" exclusion rules, every `extra_config` module either bits 16
           (left in fp) or bits 4 g64/g128 sym.
  tensors  every <prefix>.qweight has .qzeros and .scales beside it, no
           <prefix>.weight left over; qweight I32 [K/8][N], scales F16
           [K/g][N] and finite, qzeros I32 [K/g][N/8] and every word 0x77777777
           (GPTQ v1 zeros, symmetric zero point 8), g_idx absent or the identity
           k / g.
  lm_head  --lm-head quant: lm_head.{qweight,qzeros,scales} shipped and declared
           (extra_config["lm_head"] bits 4) - auto-round after 0.14.2 drops
           exactly this packing on its default RTN path; --lm-head keep:
           lm_head.weight shipped, no lm_head.qweight.
  coverage --source DIR (the unquantised model): every 2-D `.weight` of the
           source except the embeddings is either packed in the export or
           excluded by the config (extra_config bits 16 / dynamic "-:" / an
           lm_head left in fp) - so a silently skipped linear is a FAIL
           (--skip-prefix P: source tensors under P are not counted - a tower
           the engine never loads, e.g. model.visual. of Flash-Next). Also
           WARNs (not fatal) for every unpacked tensor whose dtype differs from
           the source's: AutoRound on a CPU without bf16 writes them as F32.
  int3     --bits 3 [--expert-group 64|128] (tools/quantize/quantize_qwen4exp.sh BITS=3): the routed
           experts (`.mlp.experts.<e>.{gate,up,down}_proj`) are 3-bit at that group - qweight I32
           [K*3/32][N] (GPTQ's bit stream along K), qzeros [K/g][N*3/32] every value 3 (zero point
           4), extra_config / its regex at bits 3 - every other linear as above (int4 g64).
  int8     --bits 8 (tools/quantize/quantize_qwen4.sh BITS=8, W8A16): every linear 8-bit at --group -
           config bits 8, qweight I32 [K/4][N], qzeros [K/g][N/4] every word 0x7f7f7f7f (zero point
           128), extra_config entries bits 16 or bits 8 at the group.
  dflash   --dflash --source DRAFTER (tools/quantize/quantize_dflash.sh's export): the packed set is
           exactly the drafter's linears (every 2-D .weight of the source: fc, q/k/v/o, gate/up/down,
           both convs' kernel_projection, candidate_selector.hidden_projection), nothing excluded;
           every other source tensor (norms, conv base kernels, selector codebooks) shipped with
           the source's dtype, shape and bytes; no other tensor, no embedding or head (the
           target's are shared); mask_embedding.{pt,safetensors} byte-identical when the source
           has one; config.json keeps the source's architectures and dflash_config; and
           dflash_recipe.json records a 40-hex AutoRound commit and this recipe (W4A16, the
           group, sym, auto_round:auto_gptq, no quant_lm_head, the dflash_config's block size and
           tap layers, no request of the held-out opencode-session-2), README.md the commit; README.md,
           dflash_recipe.json and config.json name no local path (/home/..., /Users/...).

  nemochonk-gdn --nemochonk-gdn --source SNAPSHOT (tools/quantize/quantize_nemochonk.sh's sidecar of
           Mistral 5 Nano's gated-delta projections): the packed set is exactly wq, wk, wv, wo_gate, w_decay,
           w_beta, wo of every gated-delta sublayer of the release (the sublayers with attention.w_decay),
           7 x 32, or 5 x 32 without w_decay / w_beta (bf16 as released); no other tensor; each linear
           unpacked and rotated back (x R^T, R the block Hadamard of 128 of quantization_config's
           input_rotation) within int4 g64 rounding of the release weight: in the rotated space every value
           within 1.5 steps (its group's |scale|: AutoRound's learned rounding moves a value by up to one step,
           its tuned scale stored in f16) of W R, or at an end code with W R beyond it (a clipped value); nemochonk_gdn_recipe.json complete (40-hex AutoRound
           and fork commits, W4A16 g64 sym, 400 iterations, 960 samples, batch 8, seed 42, the rotation,
           the calibration datasets with their licences, the snapshot); README.md, the recipe and
           config.json name no local path. The last line is `NEMOCHONK GDN QUANT: OK <dir>` or
           `NEMOCHONK GDN QUANT: FAIL <reason>`.

numpy is the only dependency (no torch): any venv with numpy, or on the Mac
`uv run --with numpy`. Exit 0 and one VERIFIED line, or exit 1 with every
failure listed.

  python3 tools/quantize/check_gptq_export.py OUT_DIR --lm-head quant [--source SRC_DIR]
  uv run --with numpy tools/quantize/check_gptq_export.py OUT_DIR ...
"""

import argparse
import glob
import json
import os
import re
import struct
import sys

import numpy as np

PACKING = "auto_round:auto_gptq"
EXPERT = re.compile(r"\.mlp\.experts\.\d+\.(gate|up|down)_proj$")


def zero_words(bits, n):
    """GPTQ v1 qzeros of a symmetric row of n values: each value 2^(bits-1) - 1, packed as one bit stream."""
    v, words, acc, used = (1 << (bits - 1)) - 1, [], 0, 0
    for _ in range(n):
        acc |= v << used
        used += bits
        while used >= 32:
            words.append(acc & 0xFFFFFFFF)
            acc >>= 32
            used -= 32
    if used:
        words.append(acc)
    return np.array(words, dtype="<u4")


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return h, 8 + n


def tensor_bytes(path, data_start, t):
    a, b = t["data_offsets"]
    with open(path, "rb") as f:
        f.seek(data_start + a)
        return f.read(b - a)


def index_dir(d):
    """{name: (tensor_info, file, data_start)} over every *.safetensors in d."""
    out = {}
    for p in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
        h, start = read_header(p)
        for k, t in h.items():
            out[k] = (t, p, start)
    return out


def find_config(root):
    hits = sorted(glob.glob(os.path.join(root, "**", "config.json"), recursive=True),
                  key=lambda p: p.count(os.sep))
    hits = [p for p in hits if "quantization_config" in json.load(open(p))]
    if not hits:
        sys.exit(f"FAIL: no config.json with a quantization_config under {root}")
    return hits[0]


def excluded_by_config(name, qc):
    """True when the config says module `name` is left in fp."""
    mod = name[: -len(".weight")]
    ec = qc.get("extra_config") or {}
    for key, rule in ec.items():
        if not isinstance(rule, dict) or rule.get("bits", qc["bits"]) != 16:
            continue
        if key == mod or (any(c in key for c in "*^$[]()+?\\") and re.fullmatch(key, mod)):
            return True
    for rule in (qc.get("dynamic") or {}):
        if rule.startswith("-:") and re.match(rule[2:], mod):
            return True
    return False


def check_dflash(d, src_dir, ts, group, fails):
    """--dflash: packed = the drafter's linears exactly, the rest the source's bytes, recipe recorded."""
    src = index_dir(src_dir)
    with open(os.path.join(src_dir, "config.json")) as f:
        dspine = (json.load(f).get("architectures") or [""])[0] == "DSpineDraftModel"
    # DSpine: the code bridge ships as the source's bytes (not packed); its codebook, zero terminal projection and
    # version scalars are not shipped (finalize.py's DSPINE_DROPPED)
    dropped = {"selected_prefix_bridge.codebook", "selected_prefix_bridge.out.weight", "draft_block_causal_version",
               "last_write_refine_version", "selected_prefix_bridge.independent_write_version",
               "selected_prefix_bridge.terminal_disabled_version"} if dspine else set()
    linears = sorted(k[: -len(".weight")] for k, (t, _, _) in src.items()
                     if k.endswith(".weight") and len(t["shape"]) == 2
                     and not (dspine and k.startswith("selected_prefix_bridge.")))
    packed = sorted(k[: -len(".qweight")] for k in ts if k.endswith(".qweight"))
    for p in sorted(set(linears) - set(packed)):
        fails.append(f"dflash: linear {p} is not packed")
    for p in sorted(set(packed) - set(linears)):
        fails.append(f"dflash: {p} is packed but is not a 2-D .weight of the source")
    kept = []
    for k, (t, f, start) in sorted(src.items()):
        if k[: -len(".weight")] in linears and k.endswith(".weight") or k in dropped:
            continue
        if k not in ts:
            fails.append(f"dflash: source tensor {k} is not shipped")
            continue
        e, ef, es = ts[k]
        if (e["dtype"], e["shape"]) != (t["dtype"], t["shape"]) or tensor_bytes(ef, es, e) != tensor_bytes(f, start, t):
            fails.append(f"dflash: {k} {e['dtype']} {e['shape']} is not the source's {t['dtype']} {t['shape']} bytes")
            continue
        kept.append(k)
    allowed = set(src) | {p + s for p in packed for s in (".qweight", ".qzeros", ".scales", ".g_idx")}
    for k in sorted(set(ts) - allowed):
        fails.append(f"dflash: unexpected tensor {k}")
    for k in ts:
        if "embed_tokens" in k or k.startswith("lm_head."):
            fails.append(f"dflash: {k} shipped (the embedding and head are the target's)")
    for m in ("mask_embedding.pt", "mask_embedding.safetensors"):
        a, b = os.path.join(src_dir, m), os.path.join(d, m)
        if os.path.isfile(a) and (not os.path.isfile(b) or open(a, "rb").read() != open(b, "rb").read()):
            fails.append(f"dflash: {m} is not the source's file")
    with open(os.path.join(src_dir, "config.json")) as f:
        scfg = json.load(f)
    with open(os.path.join(d, "config.json")) as f:
        ecfg = json.load(f)
    for key in ("architectures", "dflash_config"):
        if ecfg.get(key) != scfg.get(key):
            fails.append(f"dflash: config.json {key} {ecfg.get(key)!r} is not the source's {scfg.get(key)!r}")
    dc = scfg.get("dflash_config") or {}
    rp = os.path.join(d, "dflash_recipe.json")
    commit = None
    if not os.path.isfile(rp):
        fails.append("dflash: no dflash_recipe.json (the AutoRound commit and the recipe)")
    else:
        with open(rp) as f:
            r = json.load(f)
        commit = str((r.get("autoround") or {}).get("commit"))
        if not re.fullmatch(r"[0-9a-f]{40}", commit):
            fails.append(f"dflash: recipe autoround.commit {commit!r} is not a 40-hex commit")
        s, c = r.get("settings") or {}, r.get("calibration") or {}
        want = {"scheme": "W4A16", "group_size": group, "sym": True, "format": PACKING, "quant_lm_head": False}
        for key, v in want.items():
            if s.get(key) != v:
                fails.append(f"dflash: recipe settings.{key} = {s.get(key)!r}, need {v!r}")
        for key in ("iters", "nsamples", "seed"):
            if not isinstance(s.get(key), int):
                fails.append(f"dflash: recipe settings.{key} missing")
        block = dc.get("block_size", scfg.get("block_size"))   # DSpine: at the config's top level
        if c.get("block_size") != block or c.get("target_layer_ids") != dc.get("target_layer_ids"):
            fails.append(f"dflash: recipe block size / tap layers {c.get('block_size')} {c.get('target_layer_ids')} "
                         f"are not the config's {block} {dc.get('target_layer_ids')}")
        held = [n for n in c.get("requests") or [] if n.startswith("opencode-session-2/")]
        if held or not c.get("requests"):
            fails.append(f"dflash: recipe calibration requests {'include held-out ' + str(held[:3]) if held else 'missing'}")
        rd = os.path.join(d, "README.md")
        if not os.path.isfile(rd) or commit not in open(rd).read():
            fails.append("dflash: README.md does not record the AutoRound commit")
    for name in ("README.md", "dflash_recipe.json", "config.json"):   # what ships names no machine's folders
        p = os.path.join(d, name)
        if os.path.isfile(p):
            local = re.findall(r"(?:/home/|/Users/)[^\s'\"`)]*", open(p).read())
            if local:
                fails.append(f"dflash: {name} names a local path ({local[0]})")
    return len(packed), kept, commit


GDN_LINEARS = ("wq", "wk", "wv", "wo_gate", "w_decay", "w_beta", "wo")
LOCAL = re.compile(r"/home/|/Users/|/root/")


def bf16_array(path, start, t):
    u = np.frombuffer(tensor_bytes(path, start, t), dtype="<u2").astype(np.uint32) << 16
    return u.view(np.float32).reshape(t["shape"])


def hadamard_np(n):
    h = np.ones((1, 1), dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(n)


def check_nemochonk(d, src_dir, ts, qc, fails):
    """The sidecar of the gated-delta projections: (packed linears, gates int4?, worst rel error, clipped values)."""
    src = index_dir(src_dir)
    subl = sorted({int(k.split(".")[1]) for k in src if k.endswith(".attention.w_decay.weight")})
    packed = sorted({k.rsplit(".", 1)[0] for k in ts if k.endswith(".qweight")})
    gates = any(p.endswith(".w_beta") for p in packed)
    want = [f"layers.{i}.attention.{n}" for i in subl for n in GDN_LINEARS if gates or n not in ("w_decay", "w_beta")]
    if packed != sorted(want):
        fails.append(f"packed set: {len(packed)} linears, want {len(want)} ({len(subl)} sublayers x "
                     f"{7 if gates else 5}); extra {sorted(set(packed) - set(want))[:3]}, missing "
                     f"{sorted(set(want) - set(packed))[:3]}")
    other = sorted(k for k in ts if not k.endswith((".qweight", ".scales", ".qzeros")))
    if other:
        fails.append(f"tensors other than the int4 triples: {other[:5]}")
    rot = qc.get("input_rotation") or {}
    if rot.get("kind") != "block_hadamard" or rot.get("block") != 128 or rot.get("normalised") is not True:
        fails.append(f"config: input_rotation {rot!r}, need a normalised block_hadamard of 128")
    H = hadamard_np(128)
    worst, clipped, worst_step = 0.0, 0, 0.0
    for p in packed:
        if p + ".weight" not in src or p + ".scales" not in ts:
            continue
        qt, qf, qs = ts[p + ".qweight"]
        st, sf, ss = ts[p + ".scales"]
        W = bf16_array(*src[p + ".weight"][1:], src[p + ".weight"][0]).astype(np.float64)
        N, K = W.shape
        if qt["shape"] != [K // 8, N] or K % 128:
            fails.append(f"{p}: qweight {qt['shape']} for a [{N}, {K}] weight (need [K/8, N], K a multiple of 128)")
            continue
        q = np.frombuffer(tensor_bytes(qf, qs, qt), dtype="<u4").reshape(K // 8, N)
        codes = ((q[:, None, :] >> (4 * np.arange(8, dtype=np.uint32))[None, :, None]) & 0xF).reshape(K, N)
        sc = np.frombuffer(tensor_bytes(sf, ss, st), dtype="<f2").astype(np.float64).reshape(K // 64, N)
        s_full = np.repeat(sc, 64, 0)
        Wq = (codes.astype(np.float64) - 8.0) * s_full                     # W' [K, N], rotated space
        WR = (W.reshape(N, K // 128, 128) @ H).reshape(N, K).T             # W R, as [K, N]
        err = np.abs(WR - Wq)
        step = np.abs(s_full)                      # AutoRound's symmetric scale carries the sign of its group's max
        ok = err <= step * 1.5 + 1e-3 * np.abs(WR).max()
        clip = ((codes == 0) | (codes == 15)) & (np.sign(WR) == np.sign(Wq)) & (np.abs(WR) > np.abs(Wq))
        bad = ~(ok | clip)
        if bad.any():
            i = np.argwhere(bad)[0]
            fails.append(f"{p}: {int(bad.sum())} values beyond 1.5 steps of W R and not clipped (first k {i[0]} "
                         f"n {i[1]}: W R {WR[i[0], i[1]]:.4g}, unpacked {Wq[i[0], i[1]]:.4g}, step "
                         f"{step[i[0], i[1]]:.4g})")
        clipped += int((clip & ~ok).sum())
        worst_step = max(worst_step, float((err / step)[~clip].max()))
        back = (Wq.T.reshape(N, K // 128, 128) @ H).reshape(N, K)           # W' R^T (H symmetric)
        worst = max(worst, float(np.linalg.norm(back - W) / np.linalg.norm(W)))
    rp = os.path.join(d, "nemochonk_gdn_recipe.json")
    if not os.path.isfile(rp):
        fails.append("nemochonk_gdn_recipe.json missing")
        return len(packed), gates, worst, clipped, worst_step
    r = json.load(open(rp))
    s = r.get("settings", {})
    need = {"scheme": "W4A16", "group_size": 64, "sym": True, "iters": 400, "nsamples": 960, "batch_size": 8,
            "seed": 42, "format": PACKING}
    for k, v in need.items():
        if s.get(k) != v:
            fails.append(f"recipe: settings.{k} = {s.get(k)!r}, need {v!r}")
    for k in ("commit", "base"):
        if not re.fullmatch(r"[0-9a-f]{40}", str(r.get("autoround", {}).get(k, ""))):
            fails.append(f"recipe: autoround.{k} {r.get('autoround', {}).get(k)!r} is not a 40-hex commit")
    if not re.fullmatch(r"[0-9a-f]{40}", str(r.get("fork_commit", ""))):
        fails.append(f"recipe: fork_commit {r.get('fork_commit')!r} is not a 40-hex commit")
    if "@" not in str(r.get("snapshot", "")):
        fails.append(f"recipe: snapshot {r.get('snapshot')!r} is not <repo>@<revision>")
    if "block" not in json.dumps(r.get("rotation", {})):
        fails.append("recipe: no rotation definition")
    ds = (r.get("calibration", {}).get("manifest") or {}).get("datasets")
    if not ds or not all("licen" in json.dumps(x).lower() for x in (ds.values() if isinstance(ds, dict) else ds)):
        fails.append("recipe: calibration.manifest.datasets missing or without a licence per dataset")
    if r.get("calibration", {}).get("samples") != 960:
        fails.append(f"recipe: calibration.samples {r.get('calibration', {}).get('samples')!r}, need 960")
    for fn in ("README.md", "nemochonk_gdn_recipe.json", "config.json"):
        fp = os.path.join(d, fn)
        if not os.path.isfile(fp):
            fails.append(f"{fn} missing")
        elif LOCAL.search(open(fp, encoding="utf-8").read()):
            fails.append(f"{fn} names a local path")
    return len(packed), gates, worst, clipped, worst_step


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", help="the export directory (config.json is searched recursively)")
    ap.add_argument("--group", type=int, default=64, help="the group size the recipe asked for (64)")
    ap.add_argument("--bits", type=int, choices=[3, 4, 8], default=4,
                    help="the routed experts' width (3), or 8: every linear's (W8A16)")
    ap.add_argument("--expert-group", type=int, choices=[64, 128], help="the routed experts' group (default --group)")
    ap.add_argument("--lm-head", choices=["quant", "keep"], default="quant")
    ap.add_argument("--source", help="the unquantised model directory, for the coverage check")
    ap.add_argument("--skip-prefix", action="append", default=[],
                    help="coverage: ignore source tensors under this prefix (repeatable)")
    ap.add_argument("--dflash", action="store_true",
                    help="a DFlash drafter export (quantize_dflash.sh): needs --source, replaces --lm-head")
    ap.add_argument("--nemochonk-gdn", action="store_true",
                    help="Mistral 5 Nano's gated-delta sidecar (quantize_nemochonk.sh): needs --source (the release)")
    a = ap.parse_args()
    if a.nemochonk_gdn and not a.source:
        ap.error("--nemochonk-gdn needs --source (the release snapshot)")
    if a.dflash and not a.source:
        ap.error("--dflash needs --source (the unquantised drafter)")

    fails = []
    eg = a.expert_group or a.group
    db = 8 if a.bits == 8 else 4      # the bits of every linear but the routed experts
    cfg_path = find_config(a.out)
    d = os.path.dirname(cfg_path)
    qc = json.load(open(cfg_path))["quantization_config"]

    # --- config, as QuantConfig::parse reads it ---
    if qc.get("bits") != db or qc.get("group_size") != a.group or qc.get("sym") is not True:
        fails.append(f"config: bits={qc.get('bits')} group_size={qc.get('group_size')} sym={qc.get('sym')}, "
                     f"need {db} / {a.group} / true")
    if qc.get("desc_act") not in (None, False):
        fails.append(f"config: desc_act={qc.get('desc_act')}")
    if qc.get("quant_method") not in (None, "gptq", "auto-round"):
        fails.append(f"config: quant_method {qc.get('quant_method')!r}")
    if qc.get("packing_format") not in (None, PACKING):
        fails.append(f"config: packing_format {qc.get('packing_format')!r}, need {PACKING!r}")
    for rule in (qc.get("dynamic") or {}):
        if not rule.startswith("-:"):
            fails.append(f"config: dynamic rule {rule!r} is not a '-:' exclusion")
    ec = qc.get("extra_config") or {}
    for mod, rule in ec.items():
        if not isinstance(rule, dict):
            fails.append(f"config: extra_config[{mod!r}] is not an object")
            continue
        mb = rule.get("bits", qc.get("bits"))
        if mb == 16:
            continue
        mg, ms = rule.get("group_size", qc.get("group_size")), rule.get("sym", qc.get("sym"))
        if a.bits != 4 and mb == a.bits and mg == eg and ms is True:
            continue
        if mb != 4 or mg not in (64, 128) or ms is not True:
            fails.append(f"config: extra_config[{mod!r}] bits={mb} group_size={mg} sym={ms}")
    if a.bits == 3:
        rot = qc.get("expert_rotation") or {}
        if rot != {"type": "hadamard", "block": 128, "dims": "input", "norm": "orthonormal"}:
            fails.append(f"config: --bits 3 needs expert_rotation "
                         f"{{'type': 'hadamard', 'block': 128, 'dims': 'input', 'norm': 'orthonormal'}}, "
                         f"got {rot!r}")

    # --- tensors, as classify + assert_quant_invariants read them ---
    ts = index_dir(d)
    prefixes = sorted(k[: -len(".qweight")] for k in ts if k.endswith(".qweight"))
    if not prefixes:
        fails.append("tensors: no .qweight anywhere - nothing was packed")
    zeros_words = 0
    for p in prefixes:
        qw = ts[p + ".qweight"][0]
        missing = [s for s in (".qzeros", ".scales") if p + s not in ts]
        if missing:
            fails.append(f"{p}: qweight without {missing}")
            continue
        if p + ".weight" in ts:
            fails.append(f"{p}: both .qweight and an unpacked .weight shipped")
        sc, sc_file, sc_start = ts[p + ".scales"]
        qz, qz_file, qz_start = ts[p + ".qzeros"]
        if qw["dtype"] != "I32" or sc["dtype"] != "F16" or qz["dtype"] != "I32":
            fails.append(f"{p}: dtypes qweight {qw['dtype']} scales {sc['dtype']} qzeros {qz['dtype']}, "
                         f"need I32 / F16 / I32")
            continue
        if len(qw["shape"]) != 2 or len(sc["shape"]) != 2 or len(qz["shape"]) != 2:
            fails.append(f"{p}: non rank-2 qweight/scales/qzeros")
            continue
        b, g = (a.bits, eg) if EXPERT.search(p) and not p.startswith("mtp.") else (db, a.group)
        K, N = qw["shape"][0] * 32 // b, qw["shape"][1]
        if sc["shape"] != [K // g, N] or qz["shape"] != [K // g, N * b // 32] or K % g:
            fails.append(f"{p}: K={K} N={N}: scales {sc['shape']} qzeros {qz['shape']}, "
                         f"need [{K // g}, {N}] / [{K // g}, {N * b // 32}] (int{b} group {g})")
            continue
        z = np.frombuffer(tensor_bytes(qz_file, qz_start, qz), dtype="<u4").reshape(K // g, -1)
        bad = np.nonzero((z != zero_words(b, N)).any(1))[0]
        if bad.size:
            fails.append(f"{p}.qzeros row {bad[0]} = {[hex(int(x)) for x in z[bad[0], :3]]}, need the "
                         f"symmetric int{b} zero point ({bad.size} of {z.shape[0]} rows differ)")
        zeros_words += z.size
        s = np.frombuffer(tensor_bytes(sc_file, sc_start, sc), dtype="<f2")
        if not np.isfinite(s).all():
            fails.append(f"{p}.scales: non-finite f16 at {int(np.nonzero(~np.isfinite(s))[0][0])}")
        if p + ".g_idx" in ts:
            gi, gf, gs = ts[p + ".g_idx"]
            v = np.frombuffer(tensor_bytes(gf, gs, gi), dtype="<i4")
            if not np.array_equal(v, np.arange(K, dtype=np.int32) // g):
                fails.append(f"{p}.g_idx is not the identity k / {g} (an activation-order permutation)")

    # --- lm_head ---
    lm_keys = sorted(k for k in ts if k.startswith("lm_head."))
    if a.nemochonk_gdn:
        n_packed, gates, worst, clipped, worst_step = check_nemochonk(d, a.source, ts, qc, fails)
    elif a.dflash:
        n_packed, kept, commit = check_dflash(d, a.source, ts, a.group, fails)
    elif a.lm_head == "quant":
        if "lm_head.qweight" not in ts:
            fails.append(f"lm_head NOT packed (asked for --quant_lm_head); shipped only {lm_keys}")
        lm_rule = ec.get("lm_head")
        if not isinstance(lm_rule, dict) or lm_rule.get("bits", qc.get("bits")) != 4:
            fails.append(f"config: extra_config['lm_head'] = {lm_rule!r}, need a bits-4 entry")
    else:
        if "lm_head.weight" not in ts or "lm_head.qweight" in ts:
            fails.append(f"lm_head should stay in fp; shipped {lm_keys}")

    # --- coverage against the source model ---
    covered = None
    if a.source and not a.dflash and not a.nemochonk_gdn:
        src = index_dir(a.source)
        covered = 0
        for k, (t, _, _) in sorted(src.items()):
            if not k.endswith(".weight") or len(t["shape"]) != 2 or "embed" in k or k.startswith(tuple(a.skip_prefix)):
                continue
            p = k[: -len(".weight")]
            if p + ".qweight" in ts:
                covered += 1
            elif not (excluded_by_config(k, qc) or (p == "lm_head" and a.lm_head == "keep")):
                fails.append(f"coverage: source linear {p} is neither packed nor excluded by the config")
        widened = sorted(f"{k} {src[k][0]['dtype']}->{t['dtype']}" for k, (t, _, _) in ts.items()
                         if k in src and t["dtype"] != src[k][0]["dtype"])
        if widened:
            print(f"WARN: {len(widened)} unpacked tensor(s) changed dtype from the source "
                  f"(e.g. {widened[:3]}) - AutoRound on a CPU without bf16 writes them as F32")

    if fails:
        print(f"FAIL: {len(fails)} problem(s) in {d}:")
        for f in fails:
            print("  - " + f)
        if a.nemochonk_gdn:
            print(f"NEMOCHONK GDN QUANT: FAIL {fails[0]}")
        sys.exit(1)
    if a.nemochonk_gdn:
        print(f"{n_packed} packed linears ({'gates int4' if gates else 'gates bf16'}), {zeros_words} qzeros words "
              f"all 0x77777777, unpacked x R^T within {worst:.4f} of the release (worst relative Frobenius), "
              f"the largest unclipped error {worst_step:.2f} steps, {clipped} clipped values, recipe complete")
        print(f"NEMOCHONK GDN QUANT: OK {d}")
        return
    if a.dflash:
        print(f"VERIFIED DFLASH: int4 g{a.group} sym, {qc.get('quant_method')} / {qc.get('packing_format')}, "
              f"{n_packed} packed linears = every drafter linear, {len(kept)} tensors at source precision "
              f"({sum('norm' in k for k in kept)} norms, {sum('base_kernel' in k for k in kept)} conv base kernels, "
              f"{sum('codebook' in k for k in kept)} codebooks), "
              f"{zeros_words} qzeros words all 0x77777777, AutoRound {commit} and the recipe recorded -> {d}")
        return
    excl = sum(1 for r in ec.values() if isinstance(r, dict) and r.get("bits") == 16)
    print(f"VERIFIED B70-READY: int{db} g{a.group} sym{f', routed experts int{a.bits} g{eg}' if a.bits not in (4, 8) else ''}, {qc.get('quant_method')} / {qc.get('packing_format')}, "
          f"{len(prefixes)} packed linears{f' (all {covered} source linears accounted for)' if covered is not None else ''}, "
          f"{zeros_words} qzeros words all {int(zero_words(db, 8)[0]):#x}, lm_head "
          f"{'int4' if a.lm_head == 'quant' else 'fp'}, {excl} extra_config fp exclusions, "
          f"autoround_version {qc.get('autoround_version')} -> {d}")


if __name__ == "__main__":
    main()
