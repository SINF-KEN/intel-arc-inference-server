#!/usr/bin/env python3
"""A verify list's (or the plain step's) device time against its bytes, kernel group by kernel group.

Reads a profiled list's per-launch lines (tools/probe/qwen4_dflash_rounds ... --launches: "launch <M>-row <us> us
d<dev> <layer> <entry> <variant>") of one card or a tp card and prints, per group, the bytes the group reads and writes
on one card, the floor at --gbs GB/s, the measured ms and the floor as a share of the measured time; a group under 60 %
is marked. Host gaps are the list's wall less its launches' sum. Two groups are not bound by bytes: the tp
exchange's floor is its crossings x --cross-us plus the bytes that cross over --link-gbs, the host gaps' the launches x
--launch-us (a list of as many empty kernels replayed).

The byte counts come from the shapes in each variant's name and the model's widths (--model, MODELS below):
int4 weights K x N / 2 with an fp16 scale a 64-k group, int8 weights K x N with their scales, bf16 K x N x 2,
the rows' activations in and the outputs out. The routed experts a layer read are --experts distinct experts (the
default: the measured distinct routed experts of 8 consecutive prompt rows, 32.8, and of two requests' 8-row lists, 61)
plus the shared expert (another model: --experts, else rows x top-k as an upper bound); a tp card reads each expert's
half. Attention reads its selected positions' int8 K and V, each row its own list (--list positions, 2048).

The launch lines are the qwen4_exp engine's (Qwen4-35B-A3B, Qwen3.8-Flash-Next: qwen4_dflash_rounds --launches, or
b70-decode with B70_Q4_PROFILE=R); its kernel names place each launch in a group. Qwen3.8-27B's lists (probe_dflash_iter
--verify-profile or probe_tp_rows_step --profile, with --launches) read the same way: its MLP, GDN and attention
linears by shape and layer, the GDN state step, the full attention against --list positions of bf16 K and V, the
norms / residual / SiLU launches as their own group (a gated candidate head reads part of its vocabulary: its share
may pass 100 %). Kernels whose names this file does not know are counted under
"other" at their activations' bytes.

usage: step_budget.py <profile.out> [--model qwen4-35b-a3b] [--device 0] [--wall ms] [--experts n] [--gbs 600] [--rows M]

--prompt: the prompt pass instead, from b70-decode --bench --prefill-length 4096,32768 run with B70_PREFILL_PROFILE=2
(one card: the per-launch trace after each "pp:" line or before it; a qwen4_exp tp pair: the "tp prompt profile" table
of each card; Inkling 2 Mini, one card or tp: its "prompt profile" lines). Per kernel group it prints the chunk walk's
FLOPs (int ops on the int8 paths) against the card's matrix peak for the dtype the group runs (32 Xe-cores x 2048 bf16
FLOP a clock x --ghz, twice that for int8), its bytes against --gbs, the larger of the two as the floor, and the floor
as a share of the measured kernel time. The work comes from the model's shapes (PROMPT below) and the prompt length,
not from the launches: the dense linears and the hyper-connections' GEMMs (int4 / int8 weights once a chunk, the rows'
activations in and out), the experts (each row's top-k plus the shared one; every expert's weights once a chunk, the rows in and out), the
GDN core (a fused chunked delta rule: its q, k, v, z and gates in, its output out; 64-row sub-chunks), the attention
core (each row's QK^T and PV over its positions: QSA's indexer budget, a sliding window or the whole prefix; the K and V
once a chunk), the QSA indexer and select (scores written and read once), the hyper-connections' combine and norm
(the four streams in and out), the MoE glue (the router GEMM's rows in and logits out: the sort, gather and combine
move nothing a fused MoE would). The int8 pass (--int8) runs the dense
linears, Inkling's experts and the full attention's scores at the int8 rate. Host gaps are the wall less the kernels'
sum, against launches x --launch-us. The profiled run's wall carries its phase waits and events: pass the unprofiled
run's rate (--tps 4096=10235,32768=9521, from a plain --bench) for the wall. A profile of "-" prints only the whole
floor against --tps (Qwen3.8-27B's tp pass has no profile).

usage: step_budget.py --prompt <bench.log> --model qwen4-35b-a3b [--tp] [--int8] [--tps N=t/s,...] [--ghz 2.8]

d1-Omni-2B (--model d1-omni-2b): b70-decode <d1> --bench --prefill-length 200,1024,4096,16384 with
B70_PREFILL_PROFILE=2 prints each length's launches by stage (one pass, one chunk); each linear shape is its own
group, the int8 pass's rotation + quantisation of the linears no norm or conv feeds another, the norms as fused
sandwiches.

--audio (with --prompt, d1-Omni-2B): the audio encoder instead, from b70-decode <d1> --bench --audio-seconds 10,60,600
with B70_PREFILL_PROFILE=2 (each length's encode trace before its "audio:" line; the passes' traces are read as
--prompt reads them). Per encoder group (AUDIO_STAGES) the work of a clip of n rows (T = 8 n frames): the downsampler's
3x3 stride-2 convolutions (one input channel to 256, then two depthwise; their maps written and read once, bf16), its
1x1 linears and lin_out (bf16 weights once, the maps in, fp32 sums out and read by the bias + SiLU epilogue, bf16
out), the 17 LFM2 layers' linears (weights once a clip, rows in, fp32 sums out; gate||up's SiLU epilogue writes its
bf16 half), the short conv, the attention prep, the window-32 attention, the residual folds and norms, and the
projector; the encode's wall is the unprofiled "encode ms" of the bench table, the host gaps its rest against
launches x --launch-us.

--draft: the DFlash drafter's lists instead, from qwen4_dflash_rounds --launches ("launch draft <list> <us> us <layer>
<entry> <variant>" and each list's "draft <list>: <ms> ms wall"): per list and kernel group its launches, bytes, floor
at --gbs and measured ms. The widths come from the variant names: gemm_sm LAYOUT 1 int4 g64 (K N / 2 + an f16 scale a
64-k group), LAYOUT 3 the 2-bit candidate head (288-byte tiles a 16 x 64 block), the rows in and fp32 out; the
candidates' top 64 reads the rows' logits; the rescore reads each candidate's int8 column in whole 256-byte
[16 k][16 n] tiles (K x 16 bytes a candidate); the attention each request's window of bf16 K and V (R positions;
a list named "N requests" reads N rings, else the variant's) and its partials, written by the part and read again by
the reduce; DSpine's bridge linears (gemv_bf16) their bf16 weights; a tp card's all-reduces (tp_send / tp_sum)
--cross-us a crossing plus its rows' fp32 sums at --link-gbs. Qwen3.8-27B's tp drafter: tp_dflash_test <model> <drafter> cost <depth> with B70_TP_LAUNCHES.

usage: step_budget.py --draft <rounds.out> [--gbs 600]
"""
import argparse
import re
import sys
from collections import defaultdict

# hidden, hyper-connection streams / low rank, expert width, top-k, head dim, the indexer's heads x dim, its top-B, the
# vocabulary, the int4 scale group
MODELS = {
    "qwen4-35b-a3b": dict(hidden=2048, hc=4, low=256, inter=512, top_k=8, head_dim=256, idx_heads=4, idx_dim=128,
                          topb=512, vocab=248320, group=64),
    "flash-next": dict(hidden=2560, hc=4, low=320, inter=640, top_k=10, head_dim=256, idx_heads=4, idx_dim=128,
                       topb=512, vocab=248320, group=128),
    "qwen3.8-27b": dict(hidden=5120, hc=1, low=0, inter=17408, top_k=0, head_dim=256, idx_heads=0, idx_dim=0, topb=0,
                        vocab=248320, group=128),
    "inkling-2-mini": dict(hidden=2304, hc=1, low=0, inter=0, top_k=0, head_dim=128, idx_heads=0, idx_dim=0, topb=0,
                           vocab=200064, group=32),
}
HIDDEN = HC = LOW = INTER = HEAD_DIM = IDX_DIM = IDX_HEADS = TOPB = VOCAB = GROUP = 0
LIST = 2048   # the positions a QSA row attends (the 4k prompt: kernels::qwen4exp::kListMax's 2048 at most)
DEPTH = 4096  # the positions the indexer scores (the prompt's length)


def use_model(name):
    global HIDDEN, HC, LOW, INTER, HEAD_DIM, IDX_DIM, IDX_HEADS, TOPB, VOCAB, GROUP
    m = MODELS[name]
    HIDDEN, HC, LOW, INTER, HEAD_DIM = m["hidden"], m["hc"], m["low"], m["inter"], m["head_dim"]
    IDX_DIM, IDX_HEADS, TOPB, VOCAB, GROUP = m["idx_dim"], m["idx_heads"], m["topb"], m["vocab"], m["group"]
    return m


def i4(k, n):
    return k * n / 2 + k / GROUP * n * 2


def i3(k, n):   # int3 g64 (an _X3 binary's routed experts): 3 bits a weight and an fp16 scale a 64-k group
    return k * n * 3 / 8 + k / 64 * n * 2


def i8(k, n, group_scales=True):
    return k * n + (k / 32 * n * 2 if group_scales else n * 4)


def num(pattern, name, default=None):
    m = re.search(pattern, name)
    return int(m.group(1)) if m else default


def launch_bytes(entry, v, rows, tp, experts):
    """(group, bytes) of one launch; rows: the list's rows (the variant's own M may be a request's)."""
    M = num(r"_M(\d+)", v, rows)
    hcn = HC * HIDDEN
    if entry.startswith("q4_hc_"):
        if entry == "q4_hc_down_i8":
            n = num(r"_N(\d+)", v)
            return "HC", i8(hcn, n) + M * hcn * 2 + M * n * 4
        if entry == "q4_hc_up_mix":
            return "HC", i8(LOW, hcn) + M * hcn * 2 + M * (LOW + 16) * 4 + M * HIDDEN * 2
        return "HC", M * hcn * 2 * 3 + M * HIDDEN * 4   # combine + norm: H in and out, xn out, the folded source
    if entry in ("q4_moe_gate_up", "q4_moe_down"):
        inter = num(r"_I(\d+)", v, INTER)
        per = i4(HIDDEN, 2 * inter) if entry == "q4_moe_gate_up" else i4(inter, HIDDEN)
        routed = per
        if "_X3" in v:   # an int3 layer: the routed experts int3, the shared one int4
            routed = i3(HIDDEN, 2 * inter) if entry == "q4_moe_gate_up" else i3(inter, HIDDEN)
        return "MoE (routed + shared)", experts * routed + per + M * HIDDEN * 2 * (9 if entry == "q4_moe_down" else 1)
    if entry.startswith("q4_rot_"):   # an int3 layer's input rotations: the rows in and out (x, or the SwiGLU rows)
        return "MoE (routed + shared)", M * (HIDDEN if entry.startswith("q4_rot_x") else 2 * INTER) * 2 * 2
    if entry in ("q4_moe_plan", "q4_route", "q4_moe_finish"):
        return "MoE (routed + shared)", M * 1024
    if entry in ("q4_moe_finish_mail", "tp_sum"):
        return "tp exchange", M * HIDDEN * 4 * 3
    if entry in ("gemm_sm", "gemm_sm_wide", "gemv", "gemm_sm_i8w", "gemv_i8w", "gemv_bf16"):
        k, n = num(r"_K(\d+)", v), num(r"_N(\d+)", v)
        s = num(r"_S(\d+)_L", v, 1)
        if entry in ("gemm_sm_i8w", "gemv_i8w"):
            w = i8(k, n, group_scales=False)
        elif entry == "gemv_bf16":
            w = k * n * 2
        else:
            w = i4(k, n)
        b = w + M * k * 2 + s * M * n * 4
        if n >= 100000:
            return "head", b
        if HC == 1 and INTER and (k in (INTER, INTER // 2) or n in (2 * INTER, INTER)):
            return "MLP linears", b   # Qwen3.8-27B: down (K the width or a tp card's half), gate||up
        if n == 10240:
            return "PLE, embed, taps", b
        if entry == "gemv_bf16" and n in (272, 528):
            return "MoE (routed + shared)", b   # the router + the shared expert's gate (256 / 512 experts + 16)
        return "linear", b   # placed by its layer below
    # the GDN value heads: the variant's V<n> (Qwen3.8-27B's builds name none on one card: its 48); a RUNS<r> build
    # steps r requests in one launch, each its own state and its M rows
    if entry in ("gdn_step",):
        gv, runs = num(r"V(\d+)", v, 48), num(r"_RUNS(\d+)", v, 1)
        return "GDN core", runs * (gv * 128 * 128 * 4 * 2 + M * gv * 128 * 2 * 4)
    if entry in ("prep_gated_head", "gdn_rows_prep"):
        gv = num(r"V(\d+)", v, 48)
        return "GDN core", M * gv * 128 * 2 * 3
    # Qwen3.8-27B's full attention (24 / 4 heads one card, Q12KV2 on a tp card): the cores read the depth's bf16 K and V
    # (--list: the positions), the prep and reduce the rows' q, k, v and partials
    if entry in ("attn_decode_v2", "attn_verify_dpas"):
        q, kv = num(r"Q(\d+)", v, 24), num(r"KV(\d+)", v, 4)
        return "attention core", LIST * kv * HEAD_DIM * 2 * 2 + M * q * HEAD_DIM * 2 * 2
    if entry in ("attn_prep", "attn_reduce_v2"):
        return "attention core", M * num(r"Q(\d+)", v, 24) * HEAD_DIM * 2 * 2
    if entry == "attn_verify_slice_merge":   # a tp card's split walk: the partial and two slices read, the partial written
        return "attention core", 4 * num(r"_T(\d+)", v, 8) * M * num(r"Q(\d+)", v, 24) * (HEAD_DIM + 2) * 4
    if entry in ("tp_send", "tp_res_fold"):
        return "tp exchange", M * HIDDEN * 4 * 3
    if entry in ("prep_res_fold", "prep_norm_finish"):
        return "norms, residual, SiLU", M * HIDDEN * 4 * 3
    if entry == "prep_silu_mul":
        return "norms, residual, SiLU", M * num(r"_I(\d+)", v, INTER) * 2 * 3
    if entry in ("head_cand_gather", "head_cand_argmax", "df_candidate_select1", "df_candidate_stage2"):
        return "head", M * 1024
    if entry in ("q4_qsa_attn", "q4_qsa_reduce", "attn_prep_kv8", "attn_prep") or entry.startswith("q4_qsa_"):
        kv = num(r"KV(\d+)", v, 2)
        if entry == "q4_qsa_attn":   # each row its own list of up to LIST positions: int8 K and V with their scales
            return "QSA core", M * LIST * kv * (HEAD_DIM * 2 + 4) + M * 16 * HEAD_DIM * 2 * 2
        if entry == "q4_qsa_score":   # each request's int4 index keys of the depth once (a block of 4 positions: the
            # nibbles and an fp32 scale a 64-dim group); a RUNS build scores every request of the list (runs of 4 rows)
            reqs = rows // 4 if "_RUNS" in v else 1
            return "QSA core", reqs * DEPTH // 4 * (IDX_DIM // 2 + IDX_DIM // 64 * 4)
        return "QSA core", M * 16 * HEAD_DIM * 2 * 2
    if "argmax" in entry:
        return "head", M * num(r"_N(\d+)", v, VOCAB) * 4
    if entry in ("embed_gather", "tap_mean") or entry.startswith("q4_ple") or entry.startswith("q4_pf_ple"):
        return "PLE, embed, taps", M * HIDDEN * 2 * 4
    return "other", M * HIDDEN * 2 * 4


def inkling(a):
    """Inkling 2 Mini's b70-decode --profile (one card): its per-stage sums ("Inkling decode profile: <M>-row target
    ...", then "<ms> ms <n> launches  <stage> <entry>"), the experts' bytes as the profile reports them."""
    lines = open(a.profile).read().splitlines()
    hd, q, kv, dh, layers = 2304, 24, 8, 128, 24
    for i, l in enumerate(lines):
        m = re.match(r"Inkling decode profile: (\d+)-row target at (\d+), (\d+) launches, ([\d.]+) ms wall", l)
        if not m or int(m.group(1)) != (a.rows or 8):
            continue
        rows, depth, nl, wall = int(m.group(1)), int(m.group(2)), int(m.group(3)), float(m.group(4))
        us, by, n = defaultdict(float), defaultdict(float), defaultdict(int)
        moe_mb = 0.0
        for l2 in lines[i + 1:]:
            e = re.match(r"Inkling %d-row experts fp[48]: .* ([\d.]+) MB of weights read" % rows, l2)
            if e:
                moe_mb += float(e.group(1))
                continue
            t = re.match(r"^\s+([\d.]+) ms\s+(\d+) launches\s+(.+)$", l2)
            if not t:
                if l2.startswith("Inkling decode profile") or l2.startswith("Inkling draft profile"):
                    break
                continue
            ms, cnt, what = float(t.group(1)), int(t.group(2)), t.group(3)
            if what.startswith("experts") or what.startswith("router"):
                g, b = "MoE (routed)", 0.0
            elif what.startswith("qkv gemm"):
                g, b = "attention linears", cnt * (hd * (q + 2 * kv) * dh * 1.03 + rows * hd * 2)
            elif what.startswith("o_proj gemm"):
                g, b = "attention linears", cnt * (q * dh * hd * 1.03 + rows * hd * 2)
            elif what.startswith("attention window kol_attn_decode"):
                g, b = "attention core", cnt * min(depth, 1024) * kv * dh * 2 * 2
            elif what.startswith("attention full kol_attn_decode"):
                g, b = "attention core", cnt * depth * kv * dh * 2 * 2
            elif what.startswith("attention"):
                g, b = "attention core", 0.0
            else:
                g, b = "glue (no byte floor: controller, mixes, taps, head)", 0.0
            us[g] += ms * 1000
            by[g] += b
            n[g] += cnt
        by["MoE (routed)"] = moe_mb * 1e6
        if a.tp:   # a card holds half of every expert, of the heads and of the linears' columns
            for g in by:
                by[g] /= 2
        total = sum(us.values()) / 1000
        print(f"{a.profile} (inkling-2-mini): {rows}-row target at depth {depth}, {'tp card' if a.tp else 'one card'}, floor at {a.gbs:g} GB/s "
              f"(attention: bf16 K and V of the window / the full depth)")
        print("| group | launches | MB | floor ms | measured ms | floor / measured |")
        print("|---|---|---|---|---|---|")
        fl_sum = 0.0
        for g in sorted(us, key=lambda g: -us[g]):
            if by[g] == 0:
                print(f"| {g} | {n[g]} | | | {us[g] / 1000:.3f} | |")
                continue
            floor = by[g] / (a.gbs * 1e6)
            fl_sum += floor
            share = floor / (us[g] / 1000)
            mark = " **under 60 %**" if share < 0.6 else ""
            print(f"| {g} | {n[g]} | {by[g] / 1e6:.1f} | {floor:.3f} | {us[g] / 1000:.3f} | {share * 100:.0f} %{mark} |")
        gap_floor = nl * a.launch_us / 1000
        gaps = wall - total
        print(f"| host gaps (wall - sum) | | | {gap_floor:.3f} | {gaps:.3f} | "
              f"{gap_floor / gaps * 100 if gaps > 0 else 100:.0f} % |")
        print(f"| wall | {nl} | | {fl_sum + gap_floor:.3f} | {wall:.3f} | |")
        return
    sys.exit("no Inkling decode profile of that row count")


# --prompt: each model's shapes (config.json). q4: a qwen4_exp model (GDN / QSA layers, top-k + shared experts, four
# hyper-connection streams); dense: Qwen3.8-27B (GDN / full attention, a dense MLP); ink: Inkling 2 Mini's 48 visits
# (40 window visits of 1,024 keys, 8 full), experts without a shared one.
PROMPT = {
    "qwen4-35b-a3b": dict(kind="q4", H=2048, layers=40, attn=10, gk=16, gv=32, dh=128, q=16, kv=2, hd=256, E=256, k=8,
                          I=512, hc=4, low=256, idxh=4, idxd=128, budget=2048, comp=4, vocab=248320),
    "flash-next": dict(kind="q4", H=2560, layers=48, attn=12, gk=16, gv=48, dh=128, q=24, kv=2, hd=256, E=512, k=10,
                       I=640, hc=4, low=320, idxh=4, idxd=128, budget=2048, comp=4, vocab=248320),
    "qwen3.8-27b": dict(kind="dense", H=5120, layers=64, attn=16, gk=16, gv=48, dh=128, q=24, kv=4, hd=256, inter=17408,
                        vocab=248320),
    "inkling-2-mini": dict(kind="ink", H=2304, layers=48, attn=8, q=24, kv=8, hd=128, window=1024, E=128, k=8, I=1152,
                           vocab=201024),
    "d1-omni-2b": dict(kind="lfm3", H=2048, layers=24, attn=11, conv=13, full=6, sliding=5, window=256, q=16, kv=4, hd=128,
                       qkvg=3088, inter=7680, vocab=128000, asked=52),
}
LFM3_LINEARS = {"conv_in": "conv in_proj (2048 -> 6144)", "qkvg": "q||k||v||gate (2048 -> 3088)",
                "conv_out": "out_proj + o_proj (2048 -> 2048)", "o_proj": "out_proj + o_proj (2048 -> 2048)",
                "w13": "gate||up (2048 -> 15360)", "w2": "down (7680 -> 2048)"}
LFM3_STAGES = {"conv": "short conv", "attn_prep": "attention prep", "flash_full": "attention core (full, set)",
               "flash_sliding": "attention core (sliding 256)", "sandwich": "norms + sandwich", "norm": "norms + sandwich",
               "head": "head", "embed": "PLE, embed"}
GROUPS = ["dense linears + HC GEMMs", "dense linears", *dict.fromkeys(LFM3_LINEARS.values()), "rotation + quantisation",
          "experts", "MoE glue", "GDN core", "short conv", "attention prep", "attention core",
          "attention core (full, set)", "attention core (sliding 256)", "QSA indexer + select", "HC combine + norm",
          "norms, residual, SiLU", "norms + sandwich", "glue (mixes, controllers, norms)", "PLE, embed", "head", "other"]


def span(n, cap):
    """sum over a prompt's rows p = 0 .. n-1 of min(p + 1, cap): the positions each row attends"""
    if cap >= n:
        return n * (n + 1) / 2
    return cap * (cap + 1) / 2 + (n - cap) * cap


def prompt_work(name, n, chunk, tp, int8, routed_bits=4):
    """group -> ({dtype: FLOPs}, bytes) of an n-row prompt pass in chunks of `chunk` rows on one card (tp: a card's
    half of the heads, experts and linears' columns; the hyper-connections, router, indexer and PLE stay whole)"""
    m = PROMPT[name]
    t = 2 if tp else 1
    H, L, A = m["H"], m["layers"], m["attn"]
    chunks = -(-n // chunk)
    lin = "int8" if int8 else "bf16"
    w = {}

    def add(g, flops, dt, by):
        f, b = w.setdefault(g, ({}, 0.0))
        f[dt] = f.get(dt, 0.0) + flops
        w[g] = (f, b + by)

    def linears(g, shapes, dt, wbytes):   # shapes: (K, N, count) a row; weights once a chunk, activations in and out
        add(g, n * sum(2 * k * c * cnt for k, c, cnt in shapes), dt,
            chunks * sum(k * c * cnt * wbytes for k, c, cnt in shapes) + n * sum((k + c) * 2 * cnt for k, c, cnt in shapes))

    def gdn(g, layers):   # a fused chunked delta rule (64-row sub-chunks): QK^T, A, the output's two terms and the state update
        gk, gv, dh = m["gk"] // t, m["gv"] // t, m["dh"]
        # bytes a row and layer through its stages, each writing what the next reads back (K = a q or k row, V = a v,
        # z or o row, bf16): front q k v in, conv'd out (4K + 2V); intra k v in, w / u / A2 out (K + 4V); scan q k and
        # w / u / A2 in, o out (2K + 4V); gated head z and o in, y out (3V); the gates (a, b) f32
        K, V = gk * dh * 2, gv * dh * 2
        add(g, n * layers * gv * (2 * 64 * dh * 3 + 6 * dh * dh), "bf16", n * layers * (7 * K + 13 * V + 2 * gv * 4))

    def prep(layers):   # the writer a row and layer: q, k and v's fp32 sums in; q out (int8 + its scale, or bf16), K and V
        # into the cache (int8 + an fp16 scale a head, or bf16)
        q, kv, hd = m["q"] // t, max(1, m["kv"] // t), m["hd"]
        out = q * (hd + 4) + 2 * kv * (hd + 2) if int8 else (q + 2 * kv) * hd * 2
        add("attention prep", 0.0, "bf16", n * layers * ((q + 2 * kv) * hd * 4 + out))

    def attention(g, layers, cap, kv_bytes, int8_scores):   # QK^T and PV over each row's positions, K and V once a chunk
        q, kv, hd = m["q"] // t, max(1, m["kv"] // t), m["hd"]
        f = 2 * q * hd * span(n, cap) * layers
        add(g, f, "int8" if int8_scores else "bf16", 0.0)
        ends = sum(min((c + 1) * chunk, n) for c in range(chunks))
        add(g, f, "bf16", layers * (ends * kv * hd * 2 * kv_bytes + n * q * hd * 2 * 3))

    if m["kind"] == "q4":
        G = L - A
        gk, gv, dh, q, kv, hd, hcn, low, E, k, I = (m["gk"], m["gv"], m["dh"], m["q"], m["kv"], m["hd"], m["hc"] * H,
                                                     m["low"], m["E"], m["k"], m["I"])
        g = "dense linears + HC GEMMs"
        linears(g, [(H, (2 * gk * dh + 2 * gv * dh + 2 * gv) // t, G), (gv * dh // t, H, G),
                    (H, (2 * q * hd + 2 * kv * hd) // t, A), (q * hd // t, H, A)], lin, 1 if int8 else 0.5)
        linears(g, [(H, m["idxh"] * m["idxd"] + m["idxd"] + m["idxh"], A)], "bf16", 2)
        linears(g, [(hcn, low + 16, 2 * L), (2 * low, hcn, 2 * L)], "bf16", 1)   # the HC down||inject and up GEMMs, int8 weights
        wb = 3.25 / 8 if routed_bits == 3 else 0.53   # a routed weight's bytes: int3 g64, or int4 g64
        add("experts", n * L * (k + 1) * 6 * H * I / t, lin,   # the int8 pass's expert GEMMs (pf_moe_i8_*) at the int8 rate
            chunks * L * (E * wb + 0.53) * 3 * H * I / t + n * L * H * 2 * 2)
        add("MoE glue", n * L * 2 * H * E, "bf16", n * L * (H * 2 + E * 4 * 2))
        gdn("GDN core", G)
        prep(A)
        attention("attention core", A, m["budget"], 2, False)
        add("QSA indexer + select", 2 * m["idxh"] * m["idxd"] * span(n, n) / m["comp"] * A, "bf16",
            A * (span(n, n) / m["comp"] * 4 * 2 + n * m["budget"] * 4))
        add("HC combine + norm", 0.0, "bf16", n * 2 * L * (2 * hcn * 2 + 2 * H * 2))
        add("PLE, embed", 0.0, "bf16", n * H * 2 * 4)
        add("head", 2 * H * m["vocab"] / t, "bf16", H * m["vocab"] / t)
    elif m["kind"] == "dense":
        G = L - A
        gk, gv, dh, q, kv, hd, I = m["gk"], m["gv"], m["dh"], m["q"], m["kv"], m["hd"], m["inter"]
        linears("dense linears", [(H, (2 * gk * dh + 2 * gv * dh + 2 * gv) // t, G), (gv * dh // t, H, G),
                                  (H, (2 * q * hd + 2 * kv * hd) // t, A), (q * hd // t, H, A),
                                  (H, 2 * I // t, L), (I // t, H, L)], lin, 1 if int8 else 0.5)
        gdn("GDN core", G)
        prep(A)
        attention("attention core", A, n, 1 if int8 else 2, int8)
        add("norms, residual, SiLU", 0.0, "bf16", n * L * 2 * (H * 4 * 2 + H * 2))   # SiLU: the gate||up's epilogue
        add("PLE, embed", 0.0, "bf16", n * H * 2)
        add("head", 2 * H * m["vocab"] / t, "bf16", H * m["vocab"] * 2 / t)
    elif m["kind"] == "lfm3":
        # d1's one pass (n rows, one chunk): every linear's weights once, its rows in (int8 + a scale, or bf16) and its
        # output out (fp32 sums, the int8 pass's bf16 store of them; gate||up: the SiLU epilogue's bf16 half); the int8
        # pass's rotation + quantisation of the linears whose input no norm or conv writes (o_proj, down: bf16 in,
        # int8 over K rounded to 1024 out; the int8 pass's conv writes out_proj's int8 rows + scales); the norms as fused sandwiches (the partials, the residual in and out, the next linear's rows out); attention's
        # useful work (the full layers' `set` mask: about every row against every row; the sliding window of 256)
        C, F, S, q, kv, hd, I, N3 = m["conv"], m["full"], m["sliding"], m["q"], m["kv"], m["hd"], m["inter"], m["qkvg"]
        wb, xb, pb = (1, 1, 2) if int8 else (2, 2, 4)
        for g, k, c, cnt, silu in ((LFM3_LINEARS["conv_in"], H, 3 * H, C, False),
                                   (LFM3_LINEARS["qkvg"], H, N3, F + S, False),
                                   (LFM3_LINEARS["o_proj"], q * hd, H, L, False),
                                   (LFM3_LINEARS["w13"], H, 2 * I, L, True),
                                   (LFM3_LINEARS["w2"], I, H, L, False)):
            add(g, 2 * n * k * c * cnt, lin, cnt * (k * c * wb + (c * 4 if int8 else 0) + n * k * xb +
                                                    n * (c if silu else c * pb)))
        if int8:
            add("rotation + quantisation", 0.0, "bf16", (F + S) * n * (H * 2 + H + 4) + L * n * (I * 2 + 8192 + 4))
        add("norms + sandwich", 0.0, "bf16", n * H * (2 + xb) + 2 * L * n * H * (pb + 4 + xb) + n * H * (2 - xb))
        add("short conv", 0.0, "bf16", C * n * (3 * H * pb + (H + 4 if int8 else H * 2)))
        add("attention prep", 0.0, "bf16", (F + S) * n * (3328 * pb + q * hd * 2 + 2 * kv * hd * 2 + q * 4))   # q bf16
        per_row = n * (2 * kv * hd * 2 + q * hd * 2 + q * hd * 2)
        add("attention core (full, set)", 4 * q * hd * n * n * F, "bf16", F * per_row)
        add("attention core (sliding 256)", 4 * q * hd * span(n, m["window"]) * S, "bf16", S * per_row)
        add("PLE, embed", 0.0, "bf16", n * H * 2 * 2)
        # the head at the bench's asked ids (cli/d1.h kAsked): their embedding rows gathered (read and written), read
        # by the GEMM, the slot's row in, fp32 logits out
        add("head", 2 * H * m["asked"], "bf16", m["asked"] * H * 2 * 3 + H * 2 + m["asked"] * 4)
    else:
        q, kv, hd, E, k, I = m["q"], m["kv"], m["hd"], m["E"], m["k"], m["I"]
        linears("dense linears", [(H, (2 * q + 2 * kv) * hd // t, L), (q * hd // t, H, L)], "int8", 1)   # q, gate, k, v; o
        add("experts", n * L * k * 6 * H * I / t, lin,
            chunks * L * E * 3 * H * I * 0.6 / t + n * L * H * 2 * 2)
        add("MoE glue", n * L * 2 * H * E, "bf16", n * L * (H * 2 + E * 4 * 2))
        # the prep a row and visit: q and relative read and written (fp32), k and v's projections in (fp32), K and V
        # into the cache (the window visits bf16, the full ones int8 + an fp16 scale a head on the int8 pass)
        qh, kvh, hd = q // t, kv // t, m["hd"]
        full = 2 * kvh * (hd + 2) if int8 else 2 * kvh * hd * 2
        add("attention prep", 0.0, "bf16",
            n * (L * (qh * hd * 8 + qh * 16 * 8 + 2 * kvh * hd * 4) + (L - A) * 2 * kvh * hd * 2 + A * full))
        attention("attention core", L - A, m["window"], 2, False)
        attention("attention core", A, n, 1 if int8 else 2, int8)
        add("glue (mixes, controllers, norms)", 0.0, "bf16", n * L * H * 2 * 8)
        add("PLE, embed", 0.0, "bf16", n * H * 2)
        add("head", 2 * H * m["vocab"] / t, "bf16", H * m["vocab"] / t)
    return w


def prompt_group(model, stage, entry):
    kind = PROMPT[model]["kind"]
    if kind == "lfm3":
        if entry == "pf_quant_had":
            return "rotation + quantisation"
        return LFM3_LINEARS.get(stage) or LFM3_STAGES.get(stage, "other")
    if kind == "ink":
        if stage.startswith(("fp4", "fp8")):
            return "experts"
        if stage.startswith("linear") or entry in ("pf_gemm", "pf_gemm_i8", "pf_gemm_small", "ink_quant_rot") or \
                entry.startswith("pf_ink_"):
            return "dense linears"
        if entry == "ink_qkv_prep":
            return "attention prep"
        if stage in ("window", "full") or entry.startswith("kol_pf_flash"):
            return "attention core"
        if entry in ("kol_route", "kol_pf_gather", "pf_moe_hist", "pf_moe_scan", "pf_moe_scatter", "pf_moe_gather_i8g",
                     "ink_prefill_moe_combine") or entry.startswith("pf_moe_"):
            return "MoE glue" if not entry.startswith(("pf_moe_q4gemm", "pf_moe_w4a8")) else "experts"
        if "argmax" in entry:
            return "head"
        if entry.startswith("ink_embed"):
            return "PLE, embed"
        return "glue (mixes, controllers, norms)"
    if "argmax" in entry or stage == "head" or entry in ("gemv_i8w", "gemv_bf16", "q4_hc_down_i8", "q4_hc_up_mix"):
        return "head"
    if entry.startswith(("pf_moe_q4gemm", "pf_moe_w4a8", "pf_moe_i8_gu", "pf_moe_i8_dn", "q4_rot_")):   # q4_rot_: int3 layers
        return "experts"
    if stage in ("moe_route", "moe_sort", "moe_gather", "moe_combine") or entry.startswith(
            ("q4_route", "pf_moe_", "q4_pf_gather_routed", "q4_pf_moe_combine", "pf_quant_g64")):
        return "MoE glue"
    if entry.startswith(("pf_gdn", "pf_gated_head")) or stage.startswith("gdn_") and entry != "pf_gemm":
        return "GDN core"
    if entry.startswith("q4_qsa_"):
        return "QSA indexer + select"
    if entry in ("attn_prep_kv8", "pf_attn_prep"):
        return "attention prep"
    if entry.startswith(("pf_flash_attn", "q4_pf_sparse_attn", "pf_attn", "attn_prep", "pf_softmax")):
        return "attention core"
    if entry.startswith(("q4_hc_combine_norm", "q4_hc_up_act", "q4_hc_up_fin")):
        return "HC combine + norm"
    if entry.startswith(("pf_embed_gather", "q4_pf_ple", "q4_ple")):
        return "PLE, embed"
    if entry.startswith(("pf_res_fold", "pf_res_norm", "pf_norm_finish", "pf_silu", "pf_rms")):
        return "norms, residual, SiLU"
    if entry.startswith(("pf_gemm", "pf_dequant", "pf_int4_slab", "kol_pf_bf16_slab", "q4_hc_slab_i8",
                         "q4_hc_up_slab_i8", "pf_quant_had", "pf_requant_rot", "pf_route_slab")):
        return "dense linears + HC GEMMs" if kind == "q4" else "dense linears"
    return "other"


def prompt_blocks(path):
    """[{ids, wall, launches, chunk, cards: [{(stage, entry): [launches, ms]}]}], one a timed prompt pass (the last of
    each length: a bench's untimed warm-up pass of the first length comes first)"""
    lines = open(path).read().splitlines()
    out, traces, pps = {}, [], []
    chunk = 4096
    i = 0
    while i < len(lines):
        l = lines[i]
        m = re.search(r"chunk (\d+)", l)
        if m and (l.startswith("prefill") or l.startswith("pp:")):
            chunk = int(m.group(1))
        m = re.match(r"^pp: (\d+) ids in ([\d.]+) ms .*?(\d+) L0\s+launches", l)
        if m:
            pps.append((int(m.group(1)), float(m.group(2)), int(m.group(3)), chunk))
        if l.startswith("  per-launch trace"):
            each = {}
            i += 1
            while i < len(lines):
                t = re.match(r"^\s{4}(\S+)\s+(\S+)\s+(\d+)\s+([\d.]+)$", lines[i])
                if not t:
                    break
                each[(t.group(1), t.group(2))] = [int(t.group(3)), float(t.group(4))]
                i += 1
            if not (i < len(lines) and lines[i].startswith("audio: ")):   # an encode's trace is audio_blocks'
                traces.append(each)
            continue
        m = re.match(r"^tp prompt profile: (\d+) ids in ([\d.]+) ms; card 0 kernels [\d.]+ ms in (\d+) launches", l)
        if m:
            cards = [{}, {}]
            i += 1
            while i < len(lines):
                t = re.match(r"^\s+([\d.]+)\s+[\d.]+ %\s+(\d+)\s+[\d.]+ ms \|\s+([\d.]+)\s+[\d.]+ %\s+(\d+)\s+[\d.]+ ms \| (\S+)",
                             lines[i])
                if not t:
                    if lines[i].lstrip().startswith("card 0 ms"):
                        i += 1
                        continue
                    break
                cards[0][("", t.group(5))] = [int(t.group(2)), float(t.group(1))]
                cards[1][("", t.group(5))] = [int(t.group(4)), float(t.group(3))]
                i += 1
            out[int(m.group(1))] = dict(ids=int(m.group(1)), wall=float(m.group(2)), launches=int(m.group(3)),
                                        chunk=chunk, cards=cards)
            continue
        m = re.match(r"^Inkling (?:tp card (\d) )?prompt profile: (\d+) ids, (\d+) launches, ([\d.]+) ms wall", l)
        if m:
            each = {}
            i += 1
            while i < len(lines):
                t = re.match(r"^\s+([\d.]+) ms\s+(\d+) launches\s+(.+)$", lines[i])
                if not t:
                    break
                parts = t.group(3).rsplit(" ", 1)
                key = (parts[0], parts[1]) if len(parts) == 2 else ("", parts[0])
                e = each.setdefault(key, [0, 0.0])
                e[0] += int(t.group(2))
                e[1] += float(t.group(1))
                i += 1
            ids, card = int(m.group(2)), int(m.group(1) or 0)
            b = out.get(ids)
            if b is None or card == 0:
                b = out[ids] = dict(ids=ids, wall=float(m.group(4)), launches=int(m.group(3)), chunk=chunk, cards=[])
            b["cards"].append(each)
            continue
        i += 1
    for ids, _, _, ch in pps:   # a profile block comes before its pass's pp line, which names the chunk rows it walked
        if ids in out:
            out[ids]["chunk"] = ch
    for each, (ids, wall, nl, ch) in zip(traces[len(traces) - len(pps):], pps):   # a warm-up's trace has no pp line
        out[ids] = dict(ids=ids, wall=wall, launches=nl, chunk=ch, cards=[each])
    return [out[k] for k in sorted(out)]


AUDIO_STAGES = {"ds_conv": "downsampler convs (3x3 s2)", "ds_lin": "downsampler 1x1 + lin_out",
                "conv_in": "conv in_proj (768 -> 2304)", "qkv": "q||k||v (768 -> 1536)",
                "conv_out": "out_proj + o_proj (768 -> 768)", "o_proj": "out_proj + o_proj (768 -> 768)",
                "w13": "gate||up (768 -> 3584)", "w2": "down (1792 -> 768)", "conv": "short conv (3 taps)",
                "attn_prep": "attention prep", "flash": "attention core (window 32)", "fold": "residual + norms",
                "proj": "projector (LayerNorm, 768 -> 2048 -> 2048)"}


def audio_work(n):
    """group -> ({"bf16": FLOPs}, bytes) of one encode of an n-row clip (8 n frames; spec of the encoder: 128 mel bins,
    256 channels, 17 LFM2 layers of 768 - 10 conv, 7 attention, 8 / 4 heads of 96, window 32 - gate||up 2 x 1792, the
    projector 768 -> 2048 -> 2048)"""
    H, C, M, L, LC, LA, I, P = 768, 256, 128, 17, 10, 7, 1792, 2048
    T, t1, t2 = 8 * n, 4 * n, 2 * n
    w = {}

    def add(g, flops, by):
        f, b = w.setdefault(AUDIO_STAGES[g], ({}, 0.0))
        f["bf16"] = f.get("bf16", 0.0) + flops
        w[AUDIO_STAGES[g]] = (f, b + by)

    # conv_in: the mel map in, its 64 x 256 map out; conv_mid and conv_end: each map in, the next out (bf16)
    add("ds_conv", 2 * 9 * C * (64 * t1 + 32 * t2 + 16 * n),
        T * M * 2 + 64 * C * t1 * 2 + (64 * C * t1 + 32 * C * t2) * 2 + (32 * C * t2 + 16 * C * n) * 2)
    for k, nout, rows in ((C, C, 32 * t2), (C, C, 16 * n), (16 * C, H, n)):   # lin_mid, lin_end, lin_out
        add("ds_lin", 2 * rows * k * nout, k * nout * 2 + rows * (k * 2 + nout * 4) + rows * nout * (4 + 2))
    for g, k, c, cnt, silu in (("conv_in", H, 3 * H, LC, False), ("qkv", H, 2 * H, LA, False),
                               ("conv_out", H, H, LC, False), ("o_proj", H, H, LA, False),
                               ("w13", H, 2 * I, L, True), ("w2", I, H, L, False)):
        add(g, 2 * n * k * c * cnt, cnt * (k * c * 2 + n * k * 2 + n * (c if silu else c * 4)))
    add("conv", 0.0, LC * n * (3 * H * 4 + H * 2))
    add("attn_prep", 0.0, LA * n * (2 * H * 4 + H * 2 + 2 * (H // 2) * 2))
    add("flash", 4 * 8 * 96 * span(n, 32) * LA, LA * n * (H * 2 + 2 * (H // 2) * 2 + H * 2))
    add("fold", 0.0, 2 * L * n * H * (4 + 2 + 2 + 2 + 2))   # partial in, residual in and out, the norm's in and out
    add("proj", 2 * n * (H * P + P * P),
        n * H * 4 + (H * P + P * P) * 2 + n * (H * 2 + P * 4 + P * 4 + P * 2 + P * 2 + P * 4 + P * 4 + P * 2))
    return w


def audio_blocks(path):
    """[{seconds, rows, wall (the unprofiled encode ms), launches, trace}], one an encoded clip length"""
    lines = open(path).read().splitlines()
    walls, out, i = {}, [], 0
    while i < len(lines):
        t = re.match(r"^\| (\d+) \| (\d+) \| [\d.]+ \| ([\d.]+) \|", lines[i])
        if t:
            walls[int(t.group(1))] = float(t.group(3))
        if lines[i].startswith("  per-launch trace"):
            each = {}
            i += 1
            while i < len(lines):
                t = re.match(r"^\s{4}(\S+)\s+(\S+)\s+(\d+)\s+([\d.]+)$", lines[i])
                if not t:
                    break
                each[(t.group(1), t.group(2))] = [int(t.group(3)), float(t.group(4))]
                i += 1
            m = re.match(r"^audio: (\d+) s, (\d+) rows in ([\d.]+) ms .*?(\d+) L0 launches", lines[i]) \
                if i < len(lines) else None
            if m:
                s_ = int(m.group(1))
                out.append(dict(seconds=s_, rows=int(m.group(2)), wall=walls.get(s_, float(m.group(3))),
                                profiled=s_ not in walls, launches=int(m.group(4)), trace=each))
            continue
        i += 1
    return out


def audio(a):
    peak = 32 * 2048 * a.ghz * 1e9
    for blk in audio_blocks(a.profile):
        n, wall = blk["rows"], blk["wall"]
        w = audio_work(n)
        us, cnt = defaultdict(float), defaultdict(int)
        for (stage, entry), (nl, ms) in blk["trace"].items():
            g = AUDIO_STAGES.get(stage, "other")
            us[g] += ms
            cnt[g] += nl
        total = sum(us.values())
        print(f"\n{a.profile} (d1-Omni-2B audio encoder, one card, bf16): a {blk['seconds']} s clip, {n} rows, encode "
              f"wall {wall:.2f} ms ({'PROFILED' if blk['profiled'] else 'unprofiled'}); peaks bf16 {peak / 1e12:.1f} "
              f"TFLOP/s, {a.gbs:g} GB/s")
        print("| group | launches | GFLOP (dtype) | GB | compute floor ms | byte floor ms | floor ms | measured ms "
              "| % of floor | share of wall |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        fl_sum = 0.0
        for g in list(dict.fromkeys(AUDIO_STAGES.values())) + sorted(set(us) - set(AUDIO_STAGES.values())):
            if g not in us and g not in w:
                continue
            fs, by = w.get(g, ({}, 0.0))
            cf = sum(fs.values()) / peak * 1000
            bf = by / (a.gbs * 1e6)
            floor = max(cf, bf)
            fl_sum += floor
            ms = us.get(g, 0.0)
            gf = f"{sum(fs.values()) / 1e9:,.2f} bf16" if sum(fs.values()) else "-"
            share = f"{floor / ms * 100:.0f} %" if ms else "-"
            mark = " **under 30 %**" if ms and floor / ms < 0.3 else ""
            print(f"| {g} | {cnt.get(g, 0)} | {gf} | {by / 1e9:.3f} | {cf:.3f} | {bf:.3f} | {floor:.3f} | {ms:.3f} "
                  f"| {share}{mark} | {ms / wall * 100:.1f} % |")
        nl = sum(cnt.values())
        gap_floor, gaps = nl * a.launch_us / 1000, wall - total
        print(f"| kernels (sum) | {nl} | | | | | {fl_sum:.3f} | {total:.3f} | {fl_sum / total * 100:.0f} % | "
              f"{total / wall * 100:.1f} % |")
        print(f"| launches, host gaps (wall - sum) | {nl} | | | | | {gap_floor:.3f} | {gaps:.3f} | "
              f"{gap_floor / gaps * 100 if gaps > 0 else 100:.0f} % | {gaps / wall * 100:.1f} % |")
        print(f"| wall | | | | | | {fl_sum + gap_floor:.3f} | {wall:.3f} | {(fl_sum + gap_floor) / wall * 100:.0f} % "
              f"| {blk['seconds'] / (fl_sum + gap_floor) * 1000:,.0f} s of audio a second at the floor |")


def prompt(a):
    peak = {"bf16": 32 * 2048 * a.ghz * 1e9, "int8": 2 * 32 * 2048 * a.ghz * 1e9}
    tps = {int(k): float(v) for k, v in (x.split("=") for x in a.tps.split(","))} if a.tps else {}
    mode = f"{'tp card' if a.tp else 'one card'}, {'l0-int8' if a.int8 else 'l0 (bf16)'}"
    if a.profile == "-":
        for n, r in sorted(tps.items()):
            w = prompt_work(a.model, n, a.chunk, a.tp, a.int8, a.routed_bits)
            fl = sum(max(sum(f / peak[d] for d, f in fs.items()), b / (a.gbs * 1e9)) for fs, b in w.values()) * 1000
            wall = n / r * 1000
            print(f"{a.model} {mode}, {n} ids: floor {fl:.1f} ms ({n / fl * 1000:,.0f} t/s) against {wall:.1f} ms "
                  f"({r:,.0f} t/s): {fl / wall * 100:.0f} % (no profile: the groups are not split)")
        return
    for blk in prompt_blocks(a.profile):
        n, chunk = blk["ids"], blk["chunk"]
        wall = n / tps[n] * 1000 if n in tps else blk["wall"]
        w = prompt_work(a.model, n, chunk, a.tp, a.int8, a.routed_bits)
        for ci, each in enumerate(blk["cards"]):
            if ci != a.device_n:
                continue
            us, cnt = defaultdict(float), defaultdict(int)
            for (stage, entry), (nl, ms) in each.items():
                g = prompt_group(a.model, stage, entry)
                us[g] += ms
                cnt[g] += nl
            total = sum(us.values())
            print(f"\n{a.profile} ({a.model}, {mode}{', card ' + str(ci) if a.tp else ''}): {n} ids in {chunk}-row "
                  f"chunks, wall {wall:.1f} ms ({n / wall * 1000:,.0f} t/s{', unprofiled' if n in tps else ', PROFILED'}); "
                  f"peaks bf16 {peak['bf16'] / 1e12:.1f} TFLOP/s, int8 {peak['int8'] / 1e12:.1f} TOP/s, {a.gbs:g} GB/s")
            print("| group | launches | GFLOP (dtype) | GB | compute floor ms | byte floor ms | floor ms | measured ms "
                  "| % of floor | share of wall |")
            print("|---|---|---|---|---|---|---|---|---|---|")
            fl_sum = 0.0
            for g in GROUPS + sorted(set(us) - set(GROUPS)):
                if g not in us and g not in w:
                    continue
                fs, by = w.get(g, ({}, 0.0))
                cf = sum(f / peak[d] for d, f in fs.items()) * 1000
                bf = by / (a.gbs * 1e6)
                floor = max(cf, bf)
                fl_sum += floor
                ms = us.get(g, 0.0)
                gf = " + ".join(f"{f / 1e9:,.0f} {d}" for d, f in fs.items() if f) or "-"
                share = f"{floor / ms * 100:.0f} %" if ms else "-"
                mark = " **under 30 %**" if ms and floor / ms < 0.3 else ""
                print(f"| {g} | {cnt.get(g, 0)} | {gf} | {by / 1e9:.2f} | {cf:.2f} | {bf:.2f} | {floor:.2f} | {ms:.2f} "
                      f"| {share}{mark} | {ms / wall * 100:.1f} % |")
            nl = sum(cnt.values())
            gap_floor = nl * a.launch_us / 1000
            gaps = wall - total
            print(f"| kernels (sum) | {nl} | | | | | {fl_sum:.2f} | {total:.2f} | {fl_sum / total * 100:.0f} % | "
                  f"{total / wall * 100:.1f} % |")
            print(f"| host gaps, idle (wall - sum) | | | | | | {gap_floor:.2f} | {gaps:.2f} | "
                  f"{gap_floor / gaps * 100 if gaps > 0 else 100:.0f} % | {gaps / wall * 100:.1f} % |")
            print(f"| wall | | | | | | {fl_sum + gap_floor:.2f} | {wall:.2f} | {(fl_sum + gap_floor) / wall * 100:.0f} % "
                  f"| {n / (fl_sum + gap_floor) * 1000:,.0f} t/s at the floor |")


def draft_bytes(entry, v, reqs=None):
    """(group, bytes) of one drafter launch; reqs: the requests the list drafts (its name's "N requests"), else the
    variant's rings."""
    M = num(r"_M(\d+)", v) or num(r"_R(\d+)", v, 8)
    H = num(r"_H(\d+)", v, 2048)
    if entry == "gemm_sm_rowsum":   # the 2-bit head past 8 rows: its rows' sums a 64-k group, read before the pass
        k = num(r"_K(\d+)", v)
        return "candidate pass (2-bit head)", M * k * 2 + M * k // 64 * 4
    if entry in ("gemm_sm", "gemm_sm_wide"):
        k, n, lay = num(r"_K(\d+)", v), num(r"_N(\d+)", v), num(r"_L(\d+)", v, 1)
        w = k * n * 288 / (16 * 64) if lay == 3 else k * n / 2 + k / 64 * n * 2
        b = w + M * k * 2 + M * n * 4
        if lay == 3:
            return "candidate pass (2-bit head)", b
        if n == 256:
            return "rescore, top-16, selector", b
        return "layer linears", b
    if entry in ("df_candidate_select1", "df_candidate_select2"):
        n, c = num(r"_N(\d+)", v), num(r"_K(\d+)", v, 64)
        return "top-64", M * n * 4 if entry.endswith("1") else M * ((n + 4095) // 4096) * c * 8 + M * c * 4
    if entry in ("df_rerank", "df_rerank_top", "df_rerank_merge", "df_select"):
        if entry == "df_rerank":
            return "rescore, top-16, selector", M * num(r"_C(\d+)", v, 64) * (num(r"_K(\d+)", v) * 16 + 4)
        if entry == "df_rerank_top":
            return "rescore, top-16, selector", M * num(r"_C(\d+)", v, 64) * 8 + M * 16 * 8
        return "rescore, top-16, selector", M * 16 * 8 * 2
    if entry in ("df_attn_part", "df_attn_reduce"):
        q, kv, d, r = num(r"Q(\d+)", v), num(r"KV(\d+)", v), num(r"_D(\d+)", v), num(r"_R(\d+)", v)
        # the partials {m, l, acc[D]} fp32 a q head, ring block of P positions and row: written by the part, read again
        # by the reduce
        parts = q * (r // num(r"_P(\d+)", v, 64)) * M * (d + 2) * 4
        if entry == "df_attn_part":
            # a request's own ring (its K and V, bf16): the batched forms (SEQS) bind four rings, eight at SEQS8 and M 64
            rings = 1
            if "_SEQS" in v:
                rings = 8 if v.endswith("_SEQS8") or M >= 64 else 4
                rings = min(reqs, rings) if reqs else rings
            return "attention + reduce", rings * r * kv * d * 2 * 2 + M * (q + 2 * kv) * d * 4 + parts
        return "attention + reduce", M * q * d * 4 * 2 + parts
    if entry == "df_norm":
        return "norms", M * H * (4 + 4 + 2)
    if entry == "gemv_bf16":   # DSpine's code bridge (a ROWG build's M is its group's rows; the weights read once)
        k, n = num(r"_K(\d+)", v), num(r"_N(\d+)", v)
        return "bridge linears (bf16)", k * n * 2 + M * k * 2 + M * n * 4
    if entry in ("tp_send", "tp_sum"):   # a tp card's all-reduce: its rows' fp32 sums over the link (tp_send's bytes)
        return "tp all-reduces", M * num(r"_K(\d+)", v) * 4 if entry == "tp_send" else 0
    I = num(r"_I(\d+)", v, 3 * H)
    if entry == "df_silu_mul":
        return "conv, q/k prep, SiLU, embed", M * I * 2 * 4 + M * I * 2
    return "conv, q/k prep, SiLU, embed", M * H * 4 * 3


def draft(a):
    lines = open(a.profile).read().splitlines()
    rx = re.compile(r"^launch draft (.+?)\s+([\d.]+) us\s+(\S+) (\S+) (\S+)$")
    lists = {}
    for l in lines:
        m = rx.match(l)
        if m:
            lists.setdefault(m.group(1), []).append(m.groups()[1:])
    if not lists:
        sys.exit("no 'launch draft' lines (qwen4_dflash_rounds ... --launches)")
    walls = {}
    for l in lines:
        m = re.match(r"^draft (.+?): ([\d.]+) ms wall", l)
        if m:
            walls[m.group(1)] = float(m.group(2))
    order = ["candidate pass (2-bit head)", "top-64", "rescore, top-16, selector", "attention + reduce",
             "layer linears", "bridge linears (bf16)", "tp all-reduces", "norms", "conv, q/k prep, SiLU, embed"]
    print(f"{a.profile}: the drafter's lists, floor at {a.gbs:g} GB/s")
    print("| list | group | launches | MB | floor ms | measured ms | floor / measured |")
    print("|---|---|---|---|---|---|---|")
    for name, ls in lists.items():
        us, by, n = defaultdict(float), defaultdict(float), defaultdict(int)
        reqs = num(r"^(\d+) requests", name)
        for t, _, entry, v in ls:
            g, b = draft_bytes(entry, v, reqs)
            us[g] += float(t)
            by[g] += b
            n[g] += 1
        fl_sum = 0.0
        for g in order + sorted(set(us) - set(order)):
            if g not in us:
                continue
            floor = by[g] / (a.gbs * 1e6)
            if g == "tp all-reduces":   # a crossing's fixed cost each (the send's launches), the bytes at the link's rate
                floor = sum(1 for _, _, e, _ in ls if e == "tp_send") * a.cross_us / 1000 + by[g] / (a.link_gbs * 1e6)
            fl_sum += floor
            print(f"| {name} | {g} | {n[g]} | {by[g] / 1e6:.1f} | {floor:.3f} | {us[g] / 1000:.3f} | "
                  f"{floor / (us[g] / 1000) * 100:.0f} % |")
        total = sum(us.values()) / 1000
        print(f"| {name} | launches (sum) | {len(ls)} | {sum(by.values()) / 1e6:.1f} | {fl_sum:.3f} | {total:.3f} | "
              f"{fl_sum / total * 100:.0f} % |")
        if name in walls:
            gap_floor = len(ls) * a.launch_us / 1000
            print(f"| {name} | wall (host gaps {walls[name] - total:.3f}) | | | {fl_sum + gap_floor:.3f} | "
                  f"{walls[name]:.3f} | {(fl_sum + gap_floor) / walls[name] * 100:.0f} % |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("profile")
    ap.add_argument("--model", default="qwen4-35b-a3b", choices=sorted(set(MODELS) | set(PROMPT)))
    ap.add_argument("--device", default="0")
    ap.add_argument("--wall", type=float, help="the list's wall ms when the file has no wall line")
    ap.add_argument("--experts", type=float, help="distinct routed experts a layer")
    ap.add_argument("--gbs", type=float, default=600.0)
    ap.add_argument("--list", type=int, default=2048, help="the positions a QSA row attends")
    ap.add_argument("--depth", type=int, default=4096, help="the positions the QSA indexer scores (the prompt's length)")
    ap.add_argument("--cross-us", type=float, default=5.0,
                    help="a crossing's fixed cost (the P2P writes' latency, measured ~5 us)")
    ap.add_argument("--link-gbs", type=float, default=8.0, help="the P2P link's rate (measured 6.5-9 GB/s)")
    ap.add_argument("--moe-wire-bytes", type=int, default=4, help="a value of the MoE crossing on the wire (fp32 4)")
    ap.add_argument("--launch-us", type=float, default=0.45,
                    help="a replayed list's launch with no work (measured 0.434-0.464 us)")
    ap.add_argument("--tp", action="store_true", help="Inkling: the profile is a tp card's (half the bytes)")
    ap.add_argument("--rows", type=int, help="the list size to read when the file holds several (default: the first)")
    ap.add_argument("--prompt", action="store_true", help="the prompt pass's profile (B70_PREFILL_PROFILE=2)")
    ap.add_argument("--int8", action="store_true", help="--prompt: the run's --prefill-backend l0-int8")
    ap.add_argument("--tps", help="--prompt: the unprofiled run's rate a length, 4096=10235,32768=9521")
    ap.add_argument("--routed-bits", type=int, default=4, choices=(3, 4),
                    help="--prompt, qwen4_exp: the routed experts' bits (3: Flash-Next's int3 export)")
    ap.add_argument("--ghz", type=float, default=2.8, help="--prompt: the clock the matrix peak is taken at")
    ap.add_argument("--chunk", type=int, default=4096, help="--prompt with no profile: the chunk rows")
    ap.add_argument("--draft", action="store_true", help="the DFlash drafter's lists (qwen4_dflash_rounds --launches)")
    ap.add_argument("--audio", action="store_true", help="--prompt: d1-Omni-2B's audio encoder (--audio-seconds runs)")
    a = ap.parse_args()
    if a.draft:
        return draft(a)
    if a.prompt:
        a.model = a.model if a.model in PROMPT else sys.exit(f"--prompt knows {sorted(PROMPT)}")
        a.device_n = int(a.device)
        return audio(a) if a.audio else prompt(a)
    if a.model == "inkling-2-mini":
        return inkling(a)
    model = use_model(a.model)
    global LIST, DEPTH
    LIST, DEPTH = a.list, a.depth
    lines = open(a.profile).read().splitlines()
    rx = re.compile(r"^launch (\d+)-row\s+([\d.]+) us\s+d(\d+) (\S+) (\S+) (\S+)")
    launches = [m.groups() for m in map(rx.match, lines) if m]
    if not launches:
        sys.exit("no launch lines (run the probe with --launches)")
    rows = a.rows or int(launches[0][0])
    launches = [l for l in launches if int(l[0]) == rows]
    if not launches:
        sys.exit(f"no {rows}-row launch lines")
    tp = any(l[2] == "1" for l in launches)
    wall = a.wall
    for l in lines:
        m = re.match(r"^%d-row list: ([\d.]+) ms wall" % rows, l)
        if m and wall is None:
            wall = float(m.group(1))
    if a.experts is not None:
        experts = a.experts
    elif a.model == "qwen4-35b-a3b":
        experts = 32.8 if rows <= 8 else 61.0
    else:
        experts = rows * model["top_k"]
    mine = [l for l in launches if l[2] == a.device]
    qsa_layers = {l[3] for l in mine if l[4] == "q4_qsa_attn"}
    attn_layers = {l[3] for l in mine if l[4] in ("attn_decode_v2", "attn_verify_dpas")}
    us, by, n = defaultdict(float), defaultdict(float), defaultdict(int)
    link = 0.0   # the bytes that cross to the peer: the MoE's routed and shared halves, the mixer's sum
    for _, t, _, layer, entry, v in mine:
        if entry == "q4_moe_finish_mail":
            link += rows * 2 * HIDDEN * a.moe_wire_bytes
        elif entry == "tp_sum":
            link += rows * HIDDEN * 4
        g, b = launch_bytes(entry, v, rows, tp, experts)
        if g == "linear":
            if layer == "--":
                g = "head"   # the drafter's candidate pass beside the head
            elif layer in attn_layers:
                g = "attention linears"
            else:
                g = "QSA linears" if layer in qsa_layers else "GDN linears"
        us[g] += float(t)
        by[g] += b
        n[g] += 1
    total = sum(us.values()) / 1000
    print(f"{a.profile} ({a.model}): {rows}-row list, {'tp card ' + a.device if tp else 'one card'}, {experts:g} routed experts a "
          f"layer, floor at {a.gbs:g} GB/s")
    print(f"| group | launches | MB a card | floor ms | measured ms | floor / measured |")
    print(f"|---|---|---|---|---|---|")
    order = ["MoE (routed + shared)", "HC", "MLP linears", "GDN linears", "GDN core", "QSA linears", "QSA core",
             "attention linears", "attention core", "head", "tp exchange", "norms, residual, SiLU", "PLE, embed, taps"]
    fl_sum = 0.0
    for g in order + sorted(set(us) - set(order)):
        if g not in us:
            continue
        if g == "tp exchange":   # latency-bound: a crossing's fixed cost plus its bytes over the cards' link
            floor = n[g] * a.cross_us / 1000 + link / (a.link_gbs * 1e6)
        else:
            floor = by[g] / (a.gbs * 1e6)
        fl_sum += floor
        share = floor / (us[g] / 1000)
        mark = " **under 60 %**" if share < 0.6 else ""
        print(f"| {g} | {n[g]} | {by[g] / 1e6:.1f} | {floor:.3f} | {us[g] / 1000:.3f} | {share * 100:.0f} %{mark} |")
    print(f"| launches (sum) | {len(mine)} | {sum(by.values()) / 1e6:.1f} | {fl_sum:.3f} | {total:.3f} | "
          f"{fl_sum / total * 100:.0f} % |")
    if wall is not None:
        gap_floor = len(mine) * a.launch_us / 1000
        gaps = wall - total
        mark = " **under 60 %**" if gaps > 0 and gap_floor / gaps < 0.6 else ""
        print(f"| host gaps (wall - sum) | | | {gap_floor:.3f} | {gaps:.3f} | "
              f"{gap_floor / gaps * 100 if gaps > 0 else 100:.0f} %{mark} |")
        print(f"| wall | | | {fl_sum + gap_floor:.3f} | {wall:.3f} | {(fl_sum + gap_floor) / wall * 100:.0f} % |")


if __name__ == "__main__":
    main()
