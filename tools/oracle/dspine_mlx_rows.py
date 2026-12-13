#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""dspine_ref.py's rows of one block against the reference: Tencent's MLX port (github.com/Tencent/DSpine,
dspine_mlx on PYTHONPATH; mlx and mlx-lm installed, the CPU build is enough) on the same block.

    dspine_mlx_rows.py --drafter D --target T --taps F.taps.safetensors --rows-file rows.safetensors

rows.safetensors is `dspine_ref.py rows`'s output (the anchor and the block size in it). The reference runs its own
generate path for one round: a fresh context cache, the taps of positions < anchor through append-free combined
forward (DSpineDraftModel.__call__ with the caches), RefinementTail.greedy and .sampled_table over the TG / TSV of
build_serial_tables (over the rows it reads). Prints each tensor's max |difference| (and its scale), the candidate and chain agreement.
"""
import argparse
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != _HERE]

import mlx.core as mx  # noqa: E402
import mlx.nn as nn
import numpy as np
from safetensors import safe_open

from dspine_mlx.bridge import build_serial_tables
from dspine_mlx.model import load_draft
from dspine_mlx.propose import RefinementTail
from dspine_mlx.target import HeadAccess


def target_tensor(target_dir: str, suffix: str) -> mx.array:
    with open(os.path.join(target_dir, "model.safetensors.index.json")) as f:
        wm = json.load(f)["weight_map"]
    (name,) = [n for n in wm if n.endswith(suffix) and not n.startswith(("mtp.", "model.visual", "visual"))]
    return mx.load(os.path.join(target_dir, wm[name]))[name]


def f32(a) -> np.ndarray:
    return np.array(a.astype(mx.float32)) if isinstance(a, mx.array) else a.astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drafter", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--taps", required=True)
    ap.add_argument("--rows-file", required=True)
    ap.add_argument("--sdpa-f32", action="store_true",
                    help="the reference's attention with fp32 scores and softmax (the fused GPU kernels' form; MLX's CPU "
                         "fallback rounds q.k to bf16)")
    a = ap.parse_args()
    if a.sdpa_f32:
        import dspine_mlx.model as ref_model

        def sdpa(q, k, v, scale, mask):
            g = q.shape[1] // k.shape[1]
            k, v = mx.repeat(k, g, axis=1).astype(mx.float32), mx.repeat(v, g, axis=1).astype(mx.float32)
            s = (q.astype(mx.float32) * scale) @ k.swapaxes(-1, -2)
            L, K = s.shape[-2], s.shape[-1]
            if isinstance(mask, str):
                mask = mx.arange(K)[None, :] <= mx.arange(K - L, K)[:, None]
            s = mx.where(mask, s, -mx.inf)
            return (mx.softmax(s, axis=-1) @ v).astype(q.dtype)

        ref_model.mx.fast.scaled_dot_product_attention = sdpa
    ours = {}
    with safe_open(a.rows_file, framework="pt", device="cpu") as f:
        for k in f.keys():
            t = f.get_tensor(k)
            ours[k] = t.float().numpy() if t.is_floating_point() else t.numpy()
    p = int(ours["anchor"][0])
    T = ours["rows"].shape[0]
    draft, cfg = load_draft(a.drafter)
    dump = mx.load(a.taps)
    hidden = mx.concatenate([dump[f"tap.L{i}"][:p] for i in cfg.target_layer_ids], -1)[None]
    ids = ours["ids"]

    class Target:
        pass

    tgt = Target()
    tgt.embed_tokens = nn.Embedding(*target_tensor(a.target, "embed_tokens.weight").shape)
    tgt.embed_tokens.weight = target_tensor(a.target, "embed_tokens.weight")
    lm = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
    lm.weight = target_tensor(a.target, "lm_head.weight")
    head = HeadAccess(lm)
    draft.bind(tgt)
    draft.set_block_size(T)
    bridge = draft.selected_prefix_bridge
    block = mx.array([[int(ids[p])] + [cfg.mask_token_id] * (T - 1)], dtype=mx.int32)
    out, stash = draft(hidden, block, draft.make_cache())
    rows = out[0, 1:]
    # build_serial_tables over the rows the refinement reads (the candidates and the anchor), scattered into
    # vocabulary-wide tables: the same bf16 products a row, without the whole vocabulary's on one CPU thread
    probe = RefinementTail(draft, head, None, None)
    need = mx.array(sorted(set(np.array(probe.candidates(rows)).reshape(-1).tolist()) | {int(ids[p])}), dtype=mx.int32)
    tg_n, tsv_n = build_serial_tables(head_rows=lambda s, e: head.rows(need[s:e]), vocab_size=need.shape[0],
                                      norm_w=draft.norm.weight, write_w=bridge.feature_write_weights[-1],
                                      pv_w=bridge.packed_weight[bridge.rank:], codebook=bridge.codebook[need])
    tg = mx.zeros((cfg.vocab_size, tg_n.shape[1]), dtype=tg_n.dtype)
    tsv = mx.zeros((cfg.vocab_size, tsv_n.shape[1]), dtype=tsv_n.dtype)
    tg[need] = tg_n
    tsv[need] = tsv_n
    tail = RefinementTail(draft, head, tg, tsv)
    chain, cand = tail.greedy(rows, stash, int(ids[p]))
    table, _ = tail.sampled_table(rows, stash, int(ids[p]))
    mx.eval(out, chain, cand, table)
    ref = {"rows": f32(out[0]), "raw": f32(stash["raw"]), "rms": f32(stash["rms"]), "packed": f32(stash["packed"]),
           "table": f32(table)}
    print(f"one block of {T} rows at anchor {p} (context {p} positions)")
    same = (np.array(cand) == ours["cand"]).all(-1)
    same = same & np.concatenate([[True], same[:-1]])      # a row's table also reads the row before's candidates
    ref["table"], ours["table"] = ref["table"][same], ours["table"][same]
    for k, v in ref.items():
        d = np.abs(v - ours[k])
        big = np.abs(v) > 1e-3 * np.abs(v).max()                         # entries past the near-zero ones
        ulp = np.exp2(np.floor(np.log2(np.abs(v[big]))) - 7)               # a bf16 ulp at the reference's value
        u = d[big] / ulp
        print(f"  {k:7s} max |diff| {d.max():.6g} (max |ref| {np.abs(v).max():.6g}), bf16 ulp median {np.median(u):.2f} "
              f"p99 {np.percentile(u, 99):.1f}, rows differing {int((d.reshape(d.shape[0], -1).max(-1) > 0).sum())} "
              f"of {d.shape[0]}")
    if os.environ.get("DSPINE_ROWS_DEBUG"):
        np.set_printoptions(precision=3, suppress=True, linewidth=200)
        print("ref table[0,0]", ref["table"][0, 0], "\nour table[0,0]", ours["table"][0, 0])
        print("ref table[1,:3,:4]", ref["table"][1, :3, :4], "\nour", ours["table"][1, :3, :4])
    rc, oc = np.array(cand), ours["cand"]   # table above: the rows whose candidates agree
    print(f"  cand    {int((rc == oc).all(-1).sum())} of {rc.shape[0]} rows the same top {rc.shape[1]}")
    print(f"  chain   ours {ours['chain'].tolist()}")
    print(f"          ref  {np.array(chain).tolist()}  ({'same' if np.array_equal(np.array(chain), ours['chain']) else 'DIFFERENT'})")


if __name__ == "__main__":
    main()
