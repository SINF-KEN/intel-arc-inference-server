#!/usr/bin/env python3
"""The routed experts' work in a prompt pass's MoE GEMMs, from the counts B70_MOE_COUNTS=<file> recorded.

Each record (qwen4exp_prefill.cc's MoeCounts) is one MoE block of one walk: u32 {layer, the walk's first position, its
rows, experts} and each routed expert's rows. Per walk (its records grouped by first position and rows), per layer and
summed over the layers, this prints what the grouped GEMMs (pf_moe_q4gemm) get from the sort (pf_moe_sort_mw):
  distinct   experts with at least one row
  hist       experts by their rows: 1-8, 9-16, 17-32, 33-64, 65-128, 129-256, past 256
  tiles      sum of ceil(rows / TM) - the DPAS work, padding included; fill = the rows over tiles x TM
  items      sum of ceil(tiles / (MI / TM)) - the work-groups along y; their valid rows (min / median / max) and the
             most items one expert takes
  bytes      the int4 weights (and their bf16 group scales) the GEMMs read: once a distinct expert (the DRAM floor) and
             once an item (each work-group reads its expert's columns), the gate||up and the down together
  floor ms   those bytes at --gbs GB/s
  dpas ms    the GEMMs' work at --tflops (step_budget.py --prompt's bf16 rate): 6 x hidden x inter flops a row (gate, up,
             down), the routed rows as computed (every tile's TM rows, padding included) and as useful (the rows alone),
             the shared expert's rows (the walk's, in TM tiles) in both
The weight shapes are Qwen4-35B-A3B's by default; --tp halves the expert columns a card holds (its gate||up half and
its down's K half). Each walk's figures are a block's average times --layers (a walk of every layer).

usage: moe_routing.py <counts file> [--rows N] [--tp] [--per-layer] [--hidden 2048] [--inter 512] [--group 64]
"""
import argparse
import statistics
import struct
import sys
from collections import OrderedDict

TM, MI = 32, 64   # pf_moe_sort_mw_E256_T8's tile rows and item rows (src/kernels/prefill/CMakeLists.txt)
BUCKETS = [(1, 8), (9, 16), (17, 32), (33, 64), (65, 128), (129, 256), (257, 1 << 31)]


def records(path):
    data = open(path, "rb").read()
    o = 0
    while o + 16 <= len(data):
        layer, pos, rows, experts = struct.unpack_from("<4I", data, o)
        o += 16
        counts = struct.unpack_from(f"<{experts}I", data, o)
        o += 4 * experts
        yield layer, pos, rows, counts


def block(counts):
    """One MoE block's numbers from its experts' rows."""
    live = [n for n in counts if n]
    tiles = [(n + TM - 1) // TM for n in live]
    items, valid, most = 0, [], 0
    for n, t in zip(live, tiles):
        k = (t + MI // TM - 1) // (MI // TM)
        items += k
        most = max(most, k)
        valid += [min(MI, n - i * MI) for i in range(k)]
    return {
        "distinct": len(live),
        "hist": [sum(1 for n in live if lo <= n <= hi) for lo, hi in BUCKETS],
        "rows": sum(live),
        "tiles": sum(tiles),
        "items": items,
        "valid": valid,
        "most": most,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("counts")
    ap.add_argument("--rows", type=int, default=0, help="only walks of this many rows")
    ap.add_argument("--tp", action="store_true", help="a tp card's half of every expert")
    ap.add_argument("--per-layer", action="store_true")
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--inter", type=int, default=512)
    ap.add_argument("--group", type=int, default=64)
    ap.add_argument("--gbs", type=float, default=600.0)
    ap.add_argument("--tflops", type=float, default=183.5, help="the bf16 DPAS rate (step_budget.py's peak)")
    ap.add_argument("--layers", type=int, default=40)
    a = ap.parse_args()
    inter = a.inter // 2 if a.tp else a.inter
    # int4 weights, a bf16 scale a group of K: gate||up [hidden][2 inter], down [inter][hidden]
    gu = a.hidden * 2 * inter // 2 + a.hidden // a.group * 2 * inter * 2
    dn = inter * a.hidden // 2 + inter // a.group * a.hidden * 2
    walks = OrderedDict()
    for layer, pos, rows, counts in records(a.counts):
        if a.rows and rows != a.rows:
            continue
        walks.setdefault((pos, rows), []).append((layer, counts))
    if not walks:
        sys.exit("no records" + (f" of {a.rows} rows" if a.rows else ""))
    print(f"expert bytes a card: gate||up {gu / 1e6:.3f} MB, down {dn / 1e6:.3f} MB (int4 + bf16 scales a group of "
          f"{a.group}); TM {TM}, MI {MI}; floor at {a.gbs:.0f} GB/s")
    for (pos, rows), blocks in walks.items():
        per = [(layer, block(c)) for layer, c in blocks]
        tot = {k: sum(b[k] for _, b in per) for k in ("distinct", "rows", "tiles", "items")}
        hist = [sum(b["hist"][i] for _, b in per) for i in range(len(BUCKETS))]
        valid = [v for _, b in per for v in b["valid"]]
        most = max(b["most"] for _, b in per)
        L = len(per)
        scale = a.layers / L   # a block's average times the walk's layers
        b_floor = tot["distinct"] * (gu + dn) * scale
        b_items = tot["items"] * (gu + dn) * scale
        shared = (rows + TM - 1) // TM * TM * L
        per_row = 6 * a.hidden * inter   # gate, up and down a row on this card
        f_pad = (tot["tiles"] * TM + shared) * per_row * scale
        f_use = (tot["rows"] + rows * L) * per_row * scale
        print(f"walk at {pos}, {rows} rows, {L} MoE blocks (figures for {a.layers} layers):")
        print(f"  distinct experts {tot['distinct'] / L:.1f} a block; experts by rows "
              + ", ".join(f"{lo}-{hi if hi < 1 << 30 else ''}: {h / L:.1f}" for (lo, hi), h in zip(BUCKETS, hist)))
        print(f"  tiles {tot['tiles'] / L:.1f} a block, fill {tot['rows'] / (tot['tiles'] * TM):.3f}; items "
              f"{tot['items'] / L:.1f} a block, valid rows min {min(valid)} median {statistics.median(valid):.0f} "
              f"max {max(valid)}, one expert at most {most} items")
        print(f"  bytes: distinct experts {b_floor / 1e9:.3f} GB ({b_floor / a.gbs / 1e6:.2f} ms), every item "
              f"{b_items / 1e9:.3f} GB ({b_items / a.gbs / 1e6:.2f} ms)")
        print(f"  dpas: computed rows {f_pad / 1e9:.0f} GFLOP ({f_pad / a.tflops / 1e9:.2f} ms), useful rows "
              f"{f_use / 1e9:.0f} GFLOP ({f_use / a.tflops / 1e9:.2f} ms); rows an item "
              f"{(tot['rows'] / tot['items']):.1f}, weight bytes a useful row {b_items / (tot['rows'] * scale) / 1e3:.1f} KB")
        if a.per_layer:
            for layer, b in per:
                print(f"    layer {layer:2d}: distinct {b['distinct']:3d} tiles {b['tiles']:4d} items {b['items']:4d} "
                      f"most {b['most']:3d} hist {b['hist']}")


if __name__ == "__main__":
    main()
