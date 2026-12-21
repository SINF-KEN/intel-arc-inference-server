# Kernels

This is the reference for the engine's device kernels (a kernel is a function that runs on the GPU). For each
kernel it says what it computes, how the work is spread over the hardware and why, what was rejected and on what
evidence, and the numbers that decided it. It is for readers who want to understand why a kernel is shaped the way
it is, or who are about to change one.

The kernels are OpenCL C in `src/kernels/`, compiled ahead of time for the B70 with `ocloc`; the host code that
launches them is in `src/runtime/`. The doc covers the kernels of the main model, Qwen3.8-27B, for decode
(generating one token at a time) and for prefill (reading the prompt in chunks), then the mixture-of-experts
prompt pass. The other models' own kernels are listed at the end.

## Map

| part | kernels | what decides their shape |
|---|---|---|
| decode linears | `gemv`, `gemv_i8w`, `gemv_bf16`, `gemm_sm`, `gemm_sm_wide` | reading weights at the memory system's rate; split-K to fill the card at one row; a row's bits the same in every list |
| between the linears | `prep_*`, `embed_gather`, `argmax` | matching torch's bf16 rounding points exactly; enough sub-groups |
| GDN decode | `gdn_step` | a 128 x 128 fp32 state per head, updated in place |
| decode attention | `attn_prep`, `attn_decode_v2`, `attn_reduce_v2`, `attn_verify_dpas` | a fixed grid under replay, a fixed softmax merge order |
| prefill linears | `pf_dequant_slab` + `pf_gemm`, `pf_gemm_small`, `pf_gemm_q4`, the int8 path | DPAS throughput; no host waits |
| prefill attention and GDN | `pf_flash_attn`, `gdn_chunk` (`pf_gdn_*`) | register pressure; the chunked delta rule's precision |
| MoE prompt pass | `pf_moe_*`, the routing, `pf_gdn_front`, `pf_gdn_intra` | many small expert GEMMs; the glue between them |
| vision towers | `vis_ln`, `vis_embed_pos`, `vis_qkv`, `vis_flash_attn` (`vis_attn` its reference; `vis_attn_hd64` the reference at Inkling's head size), `vis_epi` | torch's bf16 rounding points; an attention on the matrix engine that runs on the CPU too, through an emulation |

**Contents**

- [The decode step these kernels add up to](#the-decode-step-these-kernels-add-up-to)
- Decode linears: [`gemv`](#gemv---int4-g64--bf16-m--1), [`gemv_i8w`](#gemv_i8w---the-int8-lm_head),
  [`gemv_bf16`](#gemv_bf16---bf16--bf16), [`gemm_sm` and `gemm_sm_wide`](#gemm_sm-and-gemm_sm_i8w---the-small-batch-gemms)
- [`prep`, the between-GEMV kernels](#prep---the-between-gemv-kernels)
- Token boundary: [`embed_gather`](#embed_gather---the-token-id-to-the-residual-stream),
  [`argmax`](#argmax---deterministic-greedy-sampling-in-two-fixed-stages)
- [`gdn_step`, the gated delta-rule decode step](#gdn_step---the-gated-delta-rule-decode-step)
- [Decode attention](#decode-attention), including the int8 KV cache and the verify attention
- [Prefill kernels](#prefill-kernels), including [the MoE prompt pass](#the-moe-prompt-pass) and
  [how the prefill kernels got here](#how-the-prefill-kernels-got-here)
- [Vision tower kernels](#vision-tower-kernels)
- [Inkling's vision tower](#inklings-vision-tower)
- [Kernels of the other models](#kernels-of-the-other-models)

## Words used throughout

- *Xe-core*: one of the card's 32 compute blocks.
- *Sub-group*: 16 lanes that execute together (SIMD16), the unit of hardware parallelism.
- *Work-group*: a set of sub-groups scheduled together on one Xe-core (64 to 256 lanes here).
- *SLM*: shared local memory, a fast scratch shared by one work-group, at most 64 KB.
- *GRF*: the general register file; a kernel compiles for 128 or 256 registers per thread.
- *DPAS*: the matrix-engine instruction (dot-product-accumulate-systolic) that the XMX units run.
- *GEMV / GEMM*: matrix times vector, matrix times matrix.
- *Split-K*: cutting a dot product's long K axis into slices handled by different threads, whose partial sums are
  added afterwards.
- *GQA*: grouped-query attention, several query heads sharing one key/value head.
- *GDN*: gated delta-net, a linear-attention layer whose memory is a fixed-size recurrent state instead of a KV
  cache.
- *Command list and replay*: the decode step is recorded once as a Level Zero command list and re-executed for
  every token.
- *Golden gate*: the end-to-end test that compares the engine's output tokens with a reference
  ([14-golden-gate.md](14-golden-gate.md)).
- *RNE*: round to nearest, ties to even, the rounding torch uses when it casts to bf16. `rne_bf16(x)` in the
  pseudocode below.
- *ulp*: unit in the last place, the gap between adjacent representable numbers.

## Where the numbers come from

Three instruments produce the numbers in this doc:

- standalone probes in `tools/probe/`, which time one kernel in a closed command list with nothing else running;
- `b70-decode --profile`, which reads Level Zero kernel timestamps off the replayed decode list, so every launch
  of a real step has a duration. Method and caveats are in [15-step-anatomy.md](15-step-anatomy.md). Figures taken
  this way are called in situ below;
- timing loops inside a kernel's own test, for the two token-boundary kernels whose cost is a few microseconds.
  Those loops print and never assert.

Figures are measured unless the text says they are computed (arithmetic over measured inputs) or projected.

Weight buffers in every probe are filled with random nibbles, never a repeated value. The B70 losslessly
compresses device-local memory, so a buffer of one repeated word reads back faster than the 638 GB/s peak, and
any timing taken from it is fiction ([01-hardware.md](01-hardware.md)). Real weights are incompressible within a
cache line, and so is the probes' data.

Most per-kernel numbers were taken on the first driver stack, on one card at a context depth of 4096. They are
kept as evidence for why a kernel is shaped as it is, not as the current speed. The current speeds are in the
[README](../README.md#performance).

---

## The decode step these kernels add up to

Qwen3.8-27B has 64 layers: 48 GDN layers and 16 full-attention layers. The hidden size is 5120, the MLP width
17408, and attention has 24 query heads and 4 key/value heads of 256 dimensions ([03-models.md](03-models.md)).
One decode token is 774 kernels' work, 758 of them launched, in 19 modules, recorded once and replayed;
`tests/runtime/replay_determinism_test.cc` pins these numbers. One layer on one card is:

| step | GDN layer | full-attention layer |
|---|---|---|
| residual add + RMSNorm (2 launches) | `prep_res_fold`, `prep_norm_finish` | `prep_res_fold`; the finish runs inside q‖k‖v's `gemm_sm` |
| mixer, 5 launches | `gemm_sm` qkv‖z, `gemv_bf16` a‖b, `gdn_step`, `prep_gated_head`, `gemm_sm` out_proj | `gemm_sm` q‖k‖v, `attn_prep`, `attn_verify_dpas`, `attn_reduce_v2`, `gemm_sm` o_proj |
| residual add + RMSNorm (2 launches) | the same | the same |
| MLP, 3 launches | `gemm_sm` gate‖up, `prep_silu_mul`, `gemm_sm` down | the same |

That is 12 kernels a layer, 11 launched in a full-attention layer. The other 6 are `embed_gather` first, then the
final norm (2), the `lm_head` and the two argmax stages: 12 x 64 + 6 = 774, less the 16 folded finishes = 758. The
`lm_head` is int8 (`gemm_sm_i8w` at one row) by default.

Speculative decoding guesses several tokens ahead and checks them in one verify step of several rows. Its lists
bind the same kernels compiled for M rows. The plain step binds the forms the verify rows bind (`gemm_sm` at one
row, `attn_verify_dpas` at the same key blocks), so a verify row is bitwise the plain step's row at the same position
and greedy speculative text is the plain greedy text.

Plain decode (MTP off) on one card runs at about 35 tokens/s at depth 4096, with the int8 `lm_head` and a bf16
KV cache. Decode is a stream of weight reads, and the GEMV family was about 69% of the step in the anatomy
below, so most of the work in this doc is about reading the weights at the memory system's rate.

### The first per-launch anatomy

This is the only complete per-launch breakdown. The step then was 42.141 ms/token, with the bf16 `lm_head`, the
first attention kernel and 645 launches, every row measured in situ on an idle machine:

| group | ms/token | share |
|---|---|---|
| `gemv` + `gemv_bf16` (`lm_head`) | 29.005 | 68.8% |
| decode attention | 5.782 | 13.7% |
| the between-GEMV `prep` kernels | 3.573 | 8.5% |
| the a‖b GEMV | 2.335 | 5.5% |
| `gdn_step` | 0.733 | 1.7% |
| everything else | 0.7 | 1.7% |

Three kernel changes in the same session took the step to 36.32 ms: splitting the a‖b GEMV's K axis 16 ways (2.335 to
0.256 ms), splitting the residual norm over 20 work-groups (2.893 to 0.484 ms), and shrinking the attention block
from 256 to 64 positions (6.058 to 3.839 ms for the attention family). Each has its section below, and the full
before and after is in [15-step-anatomy.md](15-step-anatomy.md). The per-kernel shares were not re-measured on
later stacks, so none of them is re-based onto a later step time here.

---

## `gemv` - int4 g64 × bf16, M = 1

`src/kernels/gemv.cl`, variants `gemv_M<M>_K<K>_N<N>_S<S>_L<LAYOUT>`. These are the decode linears of every
layer. The kernel is written for M in [1,8]; the engine binds it at M = 1 for the shapes `gemm_sm` is not built for
at one row, and `gemm_sm` takes over at M >= 2 (`runtime::gemv_kind`, see below).

### What it computes

```
out[s][m][n] = Σ_{k ∈ slice s} x[m][k] · (q[k][n] − 8) · scale[k/64][n]
```

`q` is the 4-bit nibble, symmetric with the constant zero point 8 (the checkpoint's `qzeros` is dropped at load,
[02-formats.md](02-formats.md)). `scale` is one f16 per 64 consecutive `k` per column, and `x` is bf16 `[M][K]`.
The output is fp32 partials `[S][M][N]`, summed by `prep`. There is nothing else in the kernel (no residual,
activation or norm), so split-K stays deterministic and the GEMV stays one thing.

### Work assignment, and why

Lane per `n`. Lane `l` of a sub-group owns output column `n_tile·16 + l` and keeps its accumulator in a register
for the whole K range. The weight read is coalesced by construction (16 lanes want 16 adjacent columns, which are
adjacent words in both layouts), and there is no cross-lane reduction anywhere: no shuffle tree, no SLM, no
barrier, one store per lane. The alternative, lane per `k` with one output per sub-group and a reduction at the
end, costs a 4-deep shuffle reduction per output column and buys nothing on a kernel whose whole cost is the
weight stream.

SIMD16 (`intel_reqd_sub_group_size(16)`; the device offers 16 and 32, [01-hardware.md](01-hardware.md)). 16 lanes
× 4 bytes is exactly one 64-byte cache line per lane-step, and `intel_sub_group_block_read8` becomes 512
contiguous bytes in one instruction. 16 is also the width everything else is cut to: the tiled layout's tile, the
bf16 tile and the loader's `gate‖up` interleave are all 16 columns wide, so the lane holding `gate[n]` also holds
`up[n]` at a fixed offset. SIMD32 was not measured.

64 `n` per work-group (4 sub-groups, `reqd_work_group_size(64,1,1)`), so the grid is `(N/64) × S`. Four
sub-groups is the smallest group that still hands an Xe-core a useful bundle per dispatch, and a larger group
would coarsen the grid exactly where the grid is already the problem (N = 5120 is 80 groups). It also keeps
`N % 64 == 0` as the only shape constraint.

Split-K on grid dimension 1, into separate partials. Work-group `(gn, s)` covers k-groups `[s·G/S, (s+1)·G/S)`
(`G = K/64`) and writes `out[s][m][n]`; `prep` sums the `S` slices in the next kernel.

Split-K exists because at `S = 1` the grid is only `N/16` sub-groups. At N = 5120 that is 320 sub-groups for 256
execution units, too few loads in flight to saturate DRAM. The measurements below show this costs half the
bandwidth and that `S` recovers it. At N = 14336 or 16384 the grid already fills the device and `S = 1` is best.

The slices go to separate partials rather than atomics because a `float` atomic add depends on arrival order, so
two replays of the same command list would give different logits. The runtime's premise is one list replayed per
token, and the golden tests compare bitwise. The price is `S ×` the output bytes: 0.6% of the weight bytes at
`gate‖up`, about 2% at `out_proj`, and growing with M (about 16% at M = 8 for the worst shape), which is part of
why M >= 2 has its own kernel.

### The two layouts, and what the engine binds

Both layouts hold the same 4.25 bits per weight (nibbles plus one f16 scale per 64).

- Layout 0, GPTQ-native: `qweight[K/8][N]` u32 and `scales[K/64][N]` f16, exactly as the checkpoint ships them.
  A lane covering 64 `k` reads 8 words at a stride of `N·4` bytes plus one scale from a second array, with no
  repack. With `GEMV_BLOCK2D=8` the eight words come from one 2D block read (a single hardware message fetching 16
  columns × 8 rows) instead of eight strided loads.
- Layout 1, tiled: per `(n_tile of 16, k_group of 64)`, one 544-byte block (128 u32 of nibbles ordered
  `[k_octet][lane]`, then the 16 f16 scales). A sub-group walks one contiguous run of memory across its whole K
  range, and the scales travel with the nibbles, so the address stream does not depend on `N` at all. It costs a
  load-time repack (`repack()`) and loses the zero-copy mapping.

Dequantisation has two spellings. One is mask-and-subtract. The other (`GEMV_DEQ_SHIFT=1`) is one word-wide xor
with `0x88888888` and a left/right shift pair per nibble, since for every `q` in [0,16) the sign-extended `q ^ 8`
equals `q − 8`. Both give the identical integer, so the output is bit-identical; `gemv_test` drives all 16
nibbles through the shift form against a control build (`gemv_control_M1_K6144_N5120_S4_L0`).

What the engine binds for Qwen3.8 (the table `kQwen38Tuning` in `src/model/model_desc.cc`, and the per-shape
defines in `src/kernels/CMakeLists.txt`):

| linear | K×N | layers | layout | S | weight load | dequant |
|---|---|---|---|---|---|---|
| in_proj qkv‖z | 5120×16384 | 48 GDN | 1 | 1 | tiled block read | mask |
| out_proj / o_proj | 6144×5120 | 48 + 16 | 0 | 4 | 2D block read | shift |
| q‖k‖v | 5120×14336 | 16 FA | 0 | 2 | 2D block read | shift |
| gate‖up | 5120×34816 | 64 | 0 | 8 | strided loads | shift |
| down | 17408×5120 | 64 | 0 | 4 | 2D block read | shift |

Under tensor parallel (every layer split over both cards) each card's halves take the one-card cell's settings.
`qkv‖z` is the one place the tiled layout still wins (next section); the other four shapes read the checkpoint's
own layout, so most weights are mapped without a repack. Each of these shapes also has a `gemm_sm` row built at one
row, which Qwen3.8's one-row lists bind (see `gemm_sm`'s dispatch), so the weights are laid out for both kernels.

### Measured

The layout and `S` matrix was measured with `probe_gemv` on the first driver stack: M = 1, random
weights, each configuration 40 launches in one list cycling enough weight copies to miss the 24 MB L2, GB/s
counting weight bytes only, and every one of the 50 int4 configurations checked against a double-precision CPU
reference. Best GB/s per layout at each shape:

| shape | K×N | layout 0 best | layout 1 best |
|---|---|---|---|
| out/o_proj | 6144×5120 | 549 | 533 |
| q‖k‖v | 5120×14336 | 577 | 541 |
| qkv‖z | 5120×16384 | 419 | 559 |
| gate‖up | 5120×34816 | 555 | 549 |
| down | 17408×5120 | 567 | 531 |

What it showed, and what still holds:

1. Layout 1 loses four shapes of five. It won the sum only because of `qkv‖z`, the one shape whose `N` is a power
   of two. At N = 16384 layout 0's row stride is exactly 64 KB, and layout 0 never exceeds 419 GB/s at any `S`,
   while layout 1 reaches 559. The cause is presumably DRAM channel or bank aliasing on the power-of-two stride.
   That is an inference from the data, not a measured cause, since nothing in this project reads a
   memory-controller counter. What is measured is that the penalty is real, reproducible and confined to N = 2^k,
   and that is why `qkv‖z` is layout 1.
2. Split-K is worth about 2× exactly at N = 5120 (259 to 533 GB/s, and 261 to 531, at `S = 16` in that run) and is
   not universal: at N = 14336 and 16384 splitting costs a few percent.
3. The `S` curve is not monotonic (`out_proj` read 259 / 451 / 467 / 453 / 533 across S = 1..16), and one cell of
   a second run differed by 11%. Do not assume a bigger `S` is better, and do not trust a single cell to better
   than about 10% without a second run.
4. The probe's 5-shape sum, transplanted into the real step, came out 2.3% under the in situ time (28.35 against
   29.00 ms for the same 257 launches), worst at `out_proj` (+7%, the shape entered straight from the two kernels
   with the least data in flight). A probe floor is a floor.

The production map above is not that run's. That run picked layout 1 with `S` = 16 / 1 / 1 / 4 / 16. The present
cells came from a later load-path probe (`tools/probe/probe_gemv_loads.cl`, which removes one load-message source
at a time); its numbers are not kept here, so treat the binding table as the engine's choice, not as a result
reproduced in this doc.

### Rejected or not measured

- Shuffle-broadcast of the activations (hold `x` in registers and broadcast to all lanes) instead of the plain
  `vload8` whose 16 lanes read one cache line: not measured. `x` is 10 KB and stays in L1, against a weight stream
  three orders of magnitude larger. The 533 to 584 GB/s the linears reach (90 to 99% of the measured 590 GB/s; 83
  to 92% of the 638 GB/s peak, computed) is consistent with that, though not proof. It is the first thing to try
  if a profile ever disagrees.
- SIMD32: not measured; it halves the sub-group count where the fill is already the problem.
- fp32 against half accumulation: fp32 was chosen because the partials are summed by another kernel and the bf16
  activations already spend the precision budget (worst error 4.2e-05 against a 6.7e-03 tolerance).
- Atomics instead of partials: rejected on determinism, not measured.

### The int4 `lm_head`, a sixth shape

When a checkpoint ships a packed head, `lm_head` is a `gemv` at 5120×248320, S = 1, layout 1 (variant
`gemv_M1_K5120_N248320_S1_L1`), instead of a `gemv_bf16`. `S = 1` is what lets the output go straight into
`logits`: `gemv` writes `out[(s·M + m)·N + n]`, which at `S = 1` is the fp32 `[M][N]` layout the argmax reads, so
there is no partial slice and no extra kernel. `N/64 = 3880` work-groups (15,520 sub-groups) already fill the
device. Measured in situ: 1178 µs, 573 GB/s (97% of the 590 GB/s the device streams), against the
bf16 head's 4381 µs for 3.8× the bytes. The published Qwen3.8 checkpoint ships a bf16 head, which the engine
quantises to int8 at load, so this int4 form is a compiled capability for checkpoints that ship a packed head, not
the default.

---

## `gemv_i8w` - the int8 `lm_head`

`src/kernels/gemv_i8w.cl`, variant `gemv_i8w_M<M>_K5120_N248320`, the default head of `b70-serve` and
`b70-decode`. The loader quantises the bf16 head to int8 at load with one fp32 scale per output column
(`src/loader/lm_head_int8.h`), so a token reads 1.272 GB of head instead of bf16's 2.543 GB.

The structure is `gemv_bf16`'s at its `lm_head` tiling (`{64, 1}`: four 16-column tiles a work-group, no K split).
The weight is stored in 256-byte `[16 k][16 n]` tiles, so one `intel_sub_group_block_read_uc16` gives lane `n` its
16 `k` bytes, and the scale is applied once to the fp32 sum, `(x · q) · s`, rather than per element. It is one
ascending chain over `k` with no atomic and no data-dependent branch, so replays are bitwise. An output head's tiles
are k-major in blocks of 8 steps, `[k16 / 8][n_tile][8]` (`GEMV_KMAJOR` + `GEMV_KMAJOR_B`, set for the loader and
every head reader by `loader::kInt8HeadKMajor` / `kInt8HeadKBlock`); other int8 tensors stay n-major,
`[n_tile][k16]`. On Qwen3.8's head (`probe_gemv --tiles i8head`, bitwise): +3.0 % at M = 1, +0.8 % at 4 and 8. Plain
k-major (blocks of 1) lost 6-8 % on the 64-row `gemm_sm_i8w`: that build reads ~410 GB/s with one weight read in
flight a thread, and a work-group's next k-group lands N/16 tiles away rather than continuing its slab. Blocks of 8
plus reading the next k-group's tiles one iteration ahead (`I8_AHEAD`, the 32 / 64-row head builds) give +6.8 % at
32 rows and -1 % at 64.

Measured in situ: 2205 µs at 577 GB/s, 99.6% of
the bf16 launch's rate, so the halved bytes are the whole 2.0 ms a token saved. The accuracy rules for the head
are in that section.

---

## `gemv_bf16` - bf16 × bf16

`src/kernels/gemv_bf16.cl`, variants `gemv_bf16_M<M>_K<K>_N<N>[_C<cols>][_S<ksplit>]`. It serves the GDN
`in_proj_a ‖ in_proj_b` projection (a‖b, N = 96 zero-padded to 128), the MTP head's linears (MTP is the model's
multi-token-prediction head, used as a draft for speculative decoding), the MoE routers of the other models, and
`lm_head` where the head is left in bf16 (tests and the byte-matched vLLM comparison).

```
out[m][n] = Σ_k x[m][k] · w[k][n]        (w bf16, no scales, no split-K)
```

### Work assignment

The skeleton is `gemv`'s: lane per `n`, SIMD16, an fp32 accumulator, one store per lane. Two compile-time knobs
shape the grid. `COLS_PER_WG` is the number of output columns a work-group owns. `KSPLIT` is how many sub-groups
split one 16-column tile's K, each into its own accumulator, merged through SLM. The pair is a function of `N`:
`kernels::gemv_bf16_tiling(N)` gives `{64, 1}` when the default grid already puts a work-group on every Xe-core,
and `{16, 16}` otherwise.

`lm_head` (N = 248320) needs neither knob: 3880 work-groups, 584 GB/s in the probe (99% of the 590 GB/s the
bandwidth probe measures through the same launch path; 92% of the 638 GB/s peak, computed). There is nothing to
recover.

### a‖b, and the lesson it taught

a‖b is the shape that needed both knobs. At `{64, 1}` the whole launch is 8 sub-groups reading 1.31 MB at 26.9
GB/s. In situ, three changes that did not help, then the one that did:

| change | sub-groups | µs/launch |
|---|---|---|
| `{64, 1}` as first shipped | 8 | 48.774 |
| `COLS_PER_WG` 16 (2 work-groups to 8), bit-identical | 8 | 49.127 |
| plus 4 block reads in flight per sub-group, bit-identical | 8 | 49.052 (and `lm_head` 1.3% slower) |
| `{16, 4}`, K split four ways | 32 | 13.115 |
| `{16, 16}`, K split sixteen ways (shipped) | 128 | 5.340 |

A sub-group pulls 3.4 / 3.1 / 1.9 GB/s at 8 / 32 / 128 of them. The launch was slow because it only ever had
eight sub-groups. The unit of parallelism on this device is the sub-group, not the work-group: two kernels with
the same sub-group count run the same however the work-groups are arranged. `COLS_PER_WG` 16 stays in the shipped
pair for the other half of the job, spreading the 128 sub-groups over eight Xe-cores instead of packing them on
one. The a‖b launch went from 2.341 to 0.256 ms/token. At 245 GB/s it takes 2.4× the time its 1.31 MB is worth
at full bandwidth, so at most about 0.15 ms/token is left in it.

### The split's merge order is part of the contract

Sub-group `q` of a tile holds `k ∈ [q·K/KSPLIT, (q+1)·K/KSPLIT)`, and the work-group collapses the slices with
`prep.cl`'s pairwise tree (`for stride = KSPLIT/2 … 1: if q < stride: red[q] += red[q + stride]`, a barrier after
each step; strides 8, 4, 2, 1 at KSPLIT 16). There is no atomic and no data-dependent branch. This is not the
unsplit kernel's single ascending chain. The golden gate accepted it (element-exact), and the split build is
closer to a double-precision reference than the unsplit one (4.77e-07 against 2.38e-06 on the test's inputs),
which is what pairwise summation does.

No test pins the merge order, and none can cheaply: the test's bar is the reference tolerance (3.11e-04 against
an observed 2.15e-06, about 150× of slack). What holds the order is the kernel text and the golden gate.

Restructuring the K loop for `KSPLIT` also changed IGC's output at `KSPLIT == 1`, so `lm_head`'s binary is not
byte-identical to before even though its defines are. That its speed did not move (4378.555 to 4379.089 µs) is
secondary evidence; the primary evidence is the gate. The build flags pin correctly rounded `/` and `sqrt` but say
nothing about `FP_CONTRACT` (whether the compiler may fuse a multiply and add), so "same defines imply same
numerics" is not airtight for any kernel here. That is why the gate, not a hash, is the arbiter.

### Layout

There is only one: the canonical bf16 tile `[n_tile][k_octet][8 k][16 n]` ushort, so one
`intel_sub_group_block_read_us8` streams 256 contiguous bytes. There is no layout-0 equivalent: reading the
checkpoint's row-major `[N][K]` with a lane per `n` would give each lane a 10 KB stride on the largest tensor in
the model, so it was not built.

### Rejected

Split-K for `lm_head`, argued away by the 99%; a future small-`N` bf16 matrix on the decode path needs measuring
again. A separate small-`N` kernel for a‖b: what it needed was two `#define`s here.

---

## `gemm_sm` and `gemm_sm_i8w` - the small-batch GEMMs

A speculative-decoding verify list checks M = 2..8 guessed rows at once, and the DFlash drafter's block adds M = 7,
8 and 16 (DFlash is a separate small draft model that proposes a block of tokens). `gemv` is a matrix-vector
kernel: at M rows it re-reads and re-dequantises each weight tile once per row, so verifying 8 rows cost 3.17 plain
steps. `gemm_sm` (`src/kernels/gemm_sm.cl`) reads each int4 g64 weight tile once, dequantises it once and
multiplies it against all M rows on the DPAS, with the weights as the DPAS B operand, in bf16. It reads exactly the
bytes `gemv` reads and writes exactly the output `gemv` writes, with the same kernel arguments, so a capture site
swaps only the variant name, work-group and grid. `gemm_sm_i8w` is the same for the int8 `lm_head` and the DFlash
drafter's int8 linears.

### Dispatch

`runtime::gemv_kind(M)` (`src/runtime/gemv_kind.h`) decides. M >= 2 binds `gemm_sm` for the shapes that have a row
in `kernels::kSmallMTuning`, and `gemv` for the rest. At M = 1 a target's one-row lists (the plain step and
`verify(0)`) bind `gemm_sm` wherever the shape's row is built at one row (`kernels::pool_plain_tuning`): every Qwen3.8
linear and its int8 head, one card and `tp`; on one card also Qwen4-35B-A3B's qkv‖z, out_proj / o_proj,
q‖gate‖k‖v and int8 head, and Inkling 2 Mini's fused attention projection and heads. The rest keep `gemv` /
`gemv_i8w`. With the row property below, a row's bits then do not depend on the list that computes it: on one card
a verify row is bitwise the plain step's row ([14-golden-gate.md](14-golden-gate.md)). There is no user flag
(`CaptureOptions::force_linear` exists for tests and probes).

### Tuning

`kSmallMTuning` has one row per weight shape and, on purpose, no M column (see the row property below). A row
holds the split-K slice count `S` and three speed knobs:

- `wg`, the split-K inside the work-group: 2 column sub-groups × 8 K-slice sub-groups, reduced through SLM,
  writing one slice;
- `magic`, a magic-exponent dequant: the nibble is OR'd into the mantissa of bf16 `0x4300`, giving 128 + q, and
  136 is subtracted in fp32. It is the same exact integer as the shift form;
- `blk2d`, the 2D block weight read.

All three are speed only: the output bits do not change.

### The row property

`tests/kernels/gemm_sm_test.cc` holds this at every built M: a DPAS output row depends only on its own A row. The
per-group order (4 × k16 DPAS from a zero accumulator, then `acc += group × scale` in fp32), the row block of 8,
`S` and the work-group shape do not depend on M. So row m's output is bitwise the same at every M (one row too, where the shape is built
there), whatever the other rows hold, and that is why the tuning table needs no M column.

### Measured

On one card with the int8 head at depth 4096, on a busy machine, the verify step costs 1.04 / 1.09 / 1.14 /
1.18 / 1.30 / 1.36 / 1.57 plain steps at M = 2..8, against `gemv`'s 1.16 up to 3.17.

### `gemm_sm_wide` - the same rows past 16

`gemm_sm` holds every row's activations of a group in one sub-group's registers. At 32 rows that needs the 256-GRF
mode, and at 64 it spills in either mode: a token's int4 linears took 42.1 ms at 32 rows and about 1.65 s at 64,
against 27.2 ms at 16. `gemm_sm_wide` (`src/kernels/gemm_sm_wide.cl`, used only by the 32- and 64-row verify lists of
prompt lookup, which guesses by copying text the prompt already contains) keeps `gemm_sm`'s per-row arithmetic and
changes the thread shape:

- Row chunks in the work-group (`RC 32`, 256 GRF): the sub-group for (column, K-slice, row chunk) runs 32 rows
  against the same 16 weight columns as its siblings, so the weights come from memory once and from cache for the
  other chunk. Every int4 shape at 64 rows and four at 32 take this form. One sub-group for every row (`SWAP 1`,
  128 GRF: the group's dequantised weights kept, then row block by row block) is faster for `out_proj` / `o_proj`
  at 32.
- The rows are fetched by 2D block reads (`intel_sub_group_2d_block_read_16b_8r16x2c`, two k16 steps of an 8-row
  block per read, straight into the DPAS operand). This removed the row loads and moves that were the cost: 53.6 to
  44.1 ms at 64 rows, at probe level.
- The output, the arguments and the per-row chain are `gemm_sm`'s: four k16 DPAS from a zero group accumulator in
  k order, `acc += group x scale` in fp32, the same split-K and SLM reduce order. So row m at 32 or 64 rows is
  bitwise row m of `gemm_sm` at 16. `gemm_sm_test` checks rows 16..63 against the same inputs in `gemm_sm`'s rows
  0..15, 1,000 trials a shape, and every binary has 0 spill and 0 private memory.

Measured on production binaries, a token's int4 linears take 30.40 ms at 32 rows and 45.00 ms at 64. Putting the
row chunks on the grid instead (more work-groups) was slower on every shape: the sibling sub-groups sharing one
work-group's weight reads is what pays. The oneDNN library's matmul is close on time but changes its tile with the
row count, so its rows are not independent of M and it cannot be a verify kernel here.

---

## `prep` - the between-GEMV kernels

`src/kernels/prep.cl`, one file with several entry points. Everything between two GEMVs of a decode step lives
here: sum the previous GEMV's split-K partials, add the residual, normalise, activate. The bound set is
`prep_res_fold` + `prep_norm_finish` (the residual add and RMSNorm as two launches), `prep_silu_mul` and
`prep_gated_head`. `prep_res_norm`, the single-launch predecessor of the pair, is still compiled and still run by
`prep_test`, as the pair's reference.

### Rounding discipline, the substance of these kernels

The oracle is torch, and torch rounds per op: a linear's output is bf16, and every elementwise op widens to fp32
internally and rounds its result back to bf16. These kernels follow the same discipline wherever it is cheap, so
the engine's residual stream stays comparable to the golden tensors op for op:

- a GEMV's split-K partials are summed in fp32 and rounded to bf16 once, because that bf16 value is the linear's
  output in the reference;
- the residual add is `rne_bf16(f32(resid) + f32(mixer_b))`, exactly torch's bf16 add;
- a norm widens the bf16 input to fp32, multiplies by the fp32 `(1 + w)` weight (baked in by the loader,
  [13-loader.md](13-loader.md)) and rounds to bf16, the reference's `type_as(x)`;
- accumulation inside an op (the variance sum) stays fp32 and is not matched to torch term for term. That residual
  drift is what the golden gate absorbs: exact tokens are the gate, tensor cosines are diagnostics.

The payoff is that `tests/kernels/prep_ref.h` is the same op chain in the same order, so `prep_test` asserts
bit-exact equality rather than a tolerance. Two spellings are pinned to get there:

1. `1.0f / sqrt(x)`, never `rsqrt(x)`. `rsqrt` is a roughly 2-ulp approximation with no cross-implementation
   guarantee, whereas correctly rounded `sqrt` and divide are reproducible on the host. The rule binds the GDN and
   attention kernels too.
2. The square-accumulate is an explicit `fma`, so no two compilers' `-ffp-contract` defaults have to agree.

There is also one build option. `-cl-fp32-correctly-rounded-divide-sqrt` is required on any kernel compared
bit-exactly that divides or takes a square root, because OpenCL's default allows 2.5 ulp on both. This is not
theoretical: without the flag the device's `1/sqrt(mean + 1e-6)` came out 1 to 2 ulp below the host's, and one
`x_out` element in 5120 fell on the other side of a rounding tie (5119 of 5120 exact, exactly the "almost" a
tolerance would have hidden). It is the project-wide default in `cmake/ocloc.cmake`, because "the next kernel with
a divide must remember the flag" is not a rule anyone can be relied on to follow. `-cl-denorms-are-zero` is
forbidden project-wide.

The variance tree order is stated identically in `prep.cl` and `prep_ref.h`. Each of the work-group's WG lanes
accumulates its own strided slice (lane `i` takes `k = i, i+WG, …` ascending) into one fp32 register with `fma`
and writes it to SLM. A fixed pairwise tree then collapses SLM: for `stride = WG/2 … 1`,
`red[i] += red[i + stride]`, with a barrier after every step. With no data-dependent branch and no atomic, a
replayed list gives the same bits.

### `prep_res_fold` + `prep_norm_finish` - residual add and RMSNorm in two launches

```
stage A  prep_res_fold(partials, resid, sumsq)        grid (G, M), WG 256
  mixer_b = rne_bf16(Σ_s partials[s][m][k])           (skipped when S_PREV == 0)
  r_b     = rne_bf16(f32(resid[m][k]) + f32(mixer_b))
  resid[m][k] = r_b
  sumsq[g][m] = tree_lanes(Σ_{k ∈ chunk g} f32(r_b)²)

stage B  prep_norm_finish(sumsq, resid, norm_w, x)    grid (W, M), WG 256
  rstd        = 1 / sqrt(Σ_{g=0}^{G-1} sumsq[g][m] / K + 1e-6)
  x_out[m][k] = rne_bf16(f32(resid[m][k]) · rstd · norm_w[k])
```

Why two launches: the single-launch form (`prep_res_norm`) ran RMSNorm's whole-row reduction in one work-group,
which is one Xe-core (16 sub-groups). In situ it took 22.3 µs at 17.0 GB/s, 129 times a token, because one core's
issue rate, not DRAM, was the limit (the 320 KB of partials it folds had just been written by the GEMV before it,
so most of that traffic was L2). Splitting it onto 20 work-groups each (`G = W = 20`, 320 sub-groups instead of
16) cut the site from 2893 to 484 µs/token (stage A 2.0 µs, stage B 1.7 µs a launch, in situ). A third
run with stage B on one work-group (`W = 1`) saved only 1.45 of the 2.41 ms: the rescale pass is the same
latency-bound walk and needed the same treatment.

`G = 20` at K = 5120 is one element per lane. Both counts are `runtime::DecodeBuffers::kNormGroups` and appear in
both variant names, so a host that pairs mismatched grids names a binary that does not exist and throws at
capture. Stage A keeps no row in SLM (the value a lane squares is the one it just wrote), so SLM falls from 21 KB
to 1 KB. Stage B re-reads `resid` from memory, since SLM does not survive a launch, and those bytes are warm in L2.

Numerics: stage A's per-element chain is the single-work-group kernel's verbatim, so `resid` comes out
bit-identical, and `prep_test` asserts it. The one thing that changes is the global Σx² tree (G chunk trees, then
a fixed ascending-`g` fold), which can move `x` in the last bf16 ulp; the golden gate accepted it. Determinism is
unaffected, since G is fixed at compile time and there is no atomic.

Stage B folded into the next linear: on Qwen3.8's one-card plain step (one row) the 16 full-attention layers' input
norms launch no `prep_norm_finish`. q‖k‖v binds its `gemm_sm` build with `NORM_X` (`_nx20`), which reads `resid`,
the G sums and `norm_w`, takes rstd as stage B does and loads x as `rne_bf16(f32(resid) · rstd · norm_w)`: stage B's
chain, so the DPAS operands are bitwise stage B's x and so is every output (`tests/kernels/gemm_sm_norm_test.cc`).
A site: 65.2 us as finish + linear, 64.4 us as the one build. Every other site keeps stage B, because there the build
loses: each work-group normalizes x again, an ALU cost that grows with the rows. qkv‖z with `_xo` (also writing x for
a‖b) 79.7 -> 94.7 us at one row and 84.6 -> 388.8 at 16; gate‖up with `_silu` (`prep_silu_mul`'s chain as the 2x8
work-group's epilogue) 168.0 -> 177.1 at one row; q‖k‖v itself 68.7 -> 74.4 at 8 rows; a tp card's rows lose 1.7 to
4.3 us at one row. The `_xo` and `_silu` forms stay in `gemm_sm.cl`, unbuilt.

Variants: `S_PREV` (the previous GEMV's split-K width, so the fold reads the right number of slices; layer 0's
first norm is `S_PREV = 0`), `X_STRIDE` and `ZERO_RESID` for the MTP head, and `M`

### `prep_silu_mul` - the MLP activation

```
gflat = (k/16)·32 + k%16 ;  uflat = gflat + 16
g_b = rne_bf16(Σ_s partials[s][m][gflat]) ;  u_b likewise
s_b = rne_bf16(silu_f32(f32(g_b)))
x_out[m][k] = rne_bf16(f32(s_b) · f32(u_b))
```

with `silu(x) = x / (1 + exp(-x))`, using plain `exp`, never `native_exp`. The index arithmetic is the loader's
`cols_interleave16`: `gate‖up` is one fused linear whose columns interleave in 16-wide blocks, so the lane holding
`gate[n]` also holds `up[n]` at a fixed offset, and this kernel is the consumer that pays for that layout. The grid
is `(5, M)` with WG 256, and there is no reduction, no SLM and no barrier: five chunks of 4096 cover 17408 (the
last covers 1024). `SILU_S` (8) is a copy of the gate‖up split-K, and `Capture::check_sizes` asserts it, so a
retune of the table throws at capture instead of summing the wrong number of slices.

### `prep_gated_head` - `Qwen3_5RMSNormGated`, one v-head per work-group

```
o_b = rne_bf16(gdn_o[m][h][i])                    (recurrence output -> bf16)
z_b = rne_bf16(Σ_s qkvz_partials[s][m][10240 + h·128 + i])
var = mean_i(f32(o_b)²)                           (128-lane tree)
n_b = rne_bf16(f32(o_b) · (1 / sqrt(var + 1e-6)))
t_b = rne_bf16(f32(gated_w[i]) · f32(n_b))
x_out[m][h·128+i] = rne_bf16(f32(t_b) · silu_f32(f32(z_b)))
```

This is the model's op chain exactly ([03-models.md](03-models.md)). `gated_w` is the plain bf16 `w` with no `+1`,
the one norm in the model without the increment. The grid is `(48, M)` with WG 128 and one lane per channel: the
head dimension is the reduction domain, so the variance tree is exactly the work-group's 128 lanes with one term
each (hence no `fma`). The silu factor is deliberately the last op: everything through `t_b` is a rounded scalar
chain the host reproduces exactly, and only the final product carries `exp`'s slack.

### What the test asserts

`tests/kernels/prep_test.cc` runs against `prep_ref.h` on random inputs:

- the norm kernels (`prep_res_norm` in both prep modes, and the two-stage pair against both the single-stage and
  the two-stage reference, including `W = 1`): `resid`, `sumsq` and `x_out` bit-exact;
- `prep_silu_mul` and `prep_gated_head`: within 2 bf16 ulp. With the silu argument forced to 30.0, `exp(-30)` is
  below `2^-24`, so `1 + exp(-30)` is exactly `1.0f` on any conforming implementation and the result is asserted
  bit-exact. That pins `s_b` and the gated head's `n_b`/`t_b` chain, the intermediates that otherwise never leave
  the kernel.

The 2-ulp bar is a contract, not an observation. OpenCL allows 3 ulp on `exp` where the host's `expf` is about
0.5, and the driver matches the host on every value tested. The bar stays so that a driver update may change
`exp` without failing the test, while a change in the arithmetic still will.

The `resid` check has a known weakness, found by mutating the kernel. `resid` bit-identity is a necessary but weak
check of the order of stage A's `s = 0 … S_PREV-1` fold: reversing that loop did not fail `prep_test`, because the
fp32 sum is rounded to bf16 immediately, and an fp32 last-ulp reordering only survives if it lands on a bf16
rounding boundary (about 0.3 expected crossings over 5120 elements, usually none). `prep_res_norm` is
still run against a reference with the same loop text, and the golden gate walks 64 layers of real rows, which pin
the order, but an edit to stage A's `s` loop alone is not covered. Closing the gap would mean checking the fp32 sum
before it is rounded.

### Rejected

- Fusing the norm into the next GEMV's prologue. It would remove about 128 launches a token, but the per-kernel
  dispatch cost inside a replayed list is 0.73 µs (in situ), so the 241 between-GEMV launches cost about 0.18 ms
  (0.4% of the step then), and the traffic these kernels add is about 0.6% of the token's weight bytes. Fusion also
  has a real cost: the reduction is over the whole row, so every GEMV work-group would either reduce it redundantly
  or need a cross-work-group barrier the split-K design deliberately lacks.
- Atomics in the GEMV to sum the partials: rejected on determinism, as for `gemv`
- Sub-group reductions (`sub_group_reduce_add`) instead of the SLM tree: not used. The SLM tree's order can be
  written down, and the whole bit-exactness contract rests on the reference reproducing it. Probably faster, on a
  kernel whose reduction is not the bottleneck; not measured.
- `native_exp` / `native_rsqrt`: rejected outright, since they put the residual stream somewhere the host cannot
  follow.

---

## `embed_gather` - the token id to the residual stream

`src/kernels/embed_gather.cl`, variants `embed_gather_M<M>` (M up to 8, the size of `Control::cur_token`). It is
the first kernel of a decode step:

```
row            = ctrl[CTRL_CUR + m]        (runtime::Control::cur_token[m])
resid[m][0..K) = embed[row][0..K)          K = 5120, bf16, copied verbatim
```

There is no arithmetic and no rounding: the embedding table is bf16, the residual stream is bf16, and the
reference op is a gather.

### Why it reads the control block instead of taking the id as an argument

This is the kernel that makes the record-once, replay-per-token design work. Level Zero resolves a kernel's
arguments when `zeCommandListAppendLaunchKernel` is called, not when the list executes;
`tests/l0/arg_capture_test.cc` proves it by binding two buffers between two appends of the same kernel. An id
passed as an argument would be frozen into the list when it was recorded, and every replay would gather the same
row forever. So the id lives in the control block, a `zeMemAllocShared` allocation whose contents are read when
the kernel runs. `embed_gather` is the only reader of `cur_token` inside the list and `argmax_stage2` its only
writer; the host writes it only during prompt ingestion. `tests/kernels/embed_gather_test.cc` asserts the property:
one closed list, executed twice with nothing rebound and only `cur_token[0]` changed, must produce two different
rows.

Work assignment: grid `(1, M)`, one work-group of 256 per token. 5120/256 = 20 elements per work-item, lane `i`
taking `k = i, i+256, …`, so each iteration is one coalesced 512-byte read and write per sub-group. There is
nothing to reduce, and a wider grid would only add launch cost to a kernel that moves 20 KB.

Out-of-range ids: `row >= VOCAB` is not clamped. An id outside the table cannot come out of this engine (argmax
masks at the used vocabulary), so one means the control block is wrong, and clamping would hide that behind a
plausible-looking continuation. Instead the kernel writes nothing, leaves the residual stream as it was, and sets
`Control::debug_flag = 0xDEAD0001`. The test covers both `kVocab` and `0xFFFFFFFF` and then replays a valid id to
show the list still works.

Rejected: `zeCommandListAppendMemoryCopy`, whose source address is captured at append time like a kernel argument,
so it cannot express this; re-recording the list per token, which defeats the capture; a wider grid.

Measured: 3.65 µs per token, the median of 5 replays of a closed list of 512 back-to-back launches,
printed by `embed_gather_test`. At 64 launches per execution the same kernel reads 6.59 µs, so short bursts cost
more (cause not established; clock ramp-up is a guess), and the 512-launch figure is the marginal cost on a device
already working. It is about 0.01% of the step.

Other models bake a different hidden size, and the variant gets a `_D<hidden>` suffix (`kernels::hidden_suffix`);
Qwen3.8's 5120 carries none.

---

## `argmax` - deterministic greedy sampling, in two fixed stages

`src/kernels/argmax.cl`, entry points `argmax_stage1` (variants `argmax_stage1_M<M>`) and `argmax_stage2`.
Together they turn one row of `lm_head` logits into the next token and move the control block on by one step:

```
stage 1  grid (243, M), WG 256 - group g reduces logits[m][g·1024 … +1024)
                                 to one (value, index) pair in part[m][g]
stage 2  grid (1, 1),   WG 256 - folds each active token's 243 pairs, writes
                                 ctrl.out_token[m]; then lane 0 sets
                                 ctrl.cur_token[0] = out_token[n_active-1]
                                 and ctrl.pos += n_active
```

`argmax_stage2` is the only writer of `pos` and `cur_token` inside the list. That is what makes the list advance
itself: the host writes the control block once at prompt ingestion and afterwards only reads `out_token[0]` after
each fence.

### Why two fixed stages and not atomics

A global atomic max over 248320 candidates (OpenCL has no float atomic max, so it would be a compare-exchange
loop) depends on order by construction: which of two equal logits counts as "already the max" depends on which
work-group arrives first. Equal logits are not exotic at the top of a peaked distribution, and two spellings of the
same word is exactly where greedy decoding is fragile, so an atomic argmax could emit a different token on two
replays. The golden gate's bar is token-exact output, which rules it out before speed is even asked. A two-stage
tree has no data-dependent order at all. The atomic version was never built.

### The comparator and the tie rule

One function, `argmax_better`, is used by both stages and by the test's host reference:
`(a.v > b.v) || (a.v == b.v && a.i < b.i)`. Strictly greater wins, and an exact tie takes the lower index. Because
of that, the bracketing of the reduction cannot change the answer, so stage 1 and stage 2 may use different tree
widths and still agree with a sequential scan. It is also the oracle's rule (`torch.argmax` returns the first
maximum). Idle lanes start from `(-INFINITY, 0x7FFFFFFF)`, which loses to every real logit and every tie.

### The 248077 mask

`lm_head` is `[5120][248320]` because the tiling wants a round row count, but the tokenizer defines only 248077
ids (`Qwen35::kVocabUsed`, the checkpoint's `vocab_size`). The logits of rows 248077..248319 are ordinary finite
numbers that can be the row maximum, and emitting one would produce an id the tokenizer cannot decode. So a
candidate at index `>= VOCAB_USED` contributes `(-INFINITY, idx)` and never wins (baked as
`-D VOCAB_USED=248077`). `argmax_test` plants the row's two largest logits inside the masked tail.

### Work assignment

Stage 1 uses chunks of 1024 (`DecodeBuffers::kArgmaxChunk`): 243 = ⌈248320/1024⌉ work-groups, about 7.6 per
Xe-core, enough to fill the device without making stage 2's fold wide enough to need a third stage. Stage 2 is one
work-group with `m` looped inside, because it owns the control block's per-step bookkeeping, which exactly one lane
may do. The loop bound `n_active` is read uniformly so all lanes reach the barriers, and `n_active == 0` writes
nothing rather than something plausible. The index travels as a float, which is lossless here: every integer below
2^24 is exact in fp32, and the largest index is 248319.

Under tensor parallel, `tp_argmax_stage1/2` in `tp.cl` runs the same reduction over each card’s vocabulary half.
The host picks the larger value and breaks ties in favor of the lower id.

### Test, rejected, measured

`tests/kernels/argmax_test.cc` covers a unique maximum, an exact three-way tie across two stage-1 groups, the two
largest logits in the masked tail, all logits equal, the last usable index, and a random row against the host
reference, through one closed list replayed once per case. After every replay `out_token[0]`, `cur_token[0]` and
`pos` must have advanced by exactly `n_active`

Rejected: a global atomic max (determinism); one work-group scanning all 248320 logits (993 KB of streaming on one
Xe-core of 32); `work_group_reduce_max`, which cannot carry the index and whose order cannot be stated; packing
(value, index) into a `ulong` (not needed). Sampling with temperature, top-p and top-k is not this kernel. A sampled
row's best 64 ids and logits are found on the card by `df_candidate_stage1` (each 4,096-logit chunk's best 64) and
`df_candidate_values` (the row's best 64 of those, best first), both in `dflash/df_candidate.cl`; only those 512 bytes
come back, and the host draws the token from them. Greedy decoding does not use them.

Measured: 4.39 µs per token for both stages, with the same method and short-burst caveat as
`embed_gather`. These two token-boundary kernels are the only numbers in this doc small enough to stop thinking
about.

---

## `gdn_step` - the gated delta-rule decode step

`src/kernels/gdn_step.cl`, variants `gdn_step_M<M>` and, for speculative decoding, `gdn_step_defer_M<M>` (below).
48 of the model's 64 layers run this. No library implements it and `sycl-tla` has no example for it: it is the
engine's own original kernel, and the one that decides whether the golden gate can pass.

One kernel does the whole GDN mixer between the qkv‖z GEMV and `prep_gated_head`: the depthwise conv1d update and
its SiLU, the q/k l2norm, and the recurrent state update.

```
gdn_step(ctrl, qkvz_partials, ab_out, gdn_small, conv_ring, state, gdn_o)

a_b, b_b = rne_bf16(ab_out[m][h]), rne_bf16(ab_out[m][48+h])
g        = negA[h] · softplus(f32(a_b) + dt_bias[h])      (fp32; negA = -exp(A_log), baked)
beta     = 1 / (1 + exp(-f32(b_b)))                       (fp32)
raw_b    = rne_bf16(qkvz_partials[0][m][ch])              -> conv_ring[(pos+m)%16][ch]
conv     = Σ_{t=0..3} w[ch][t] · f32(window_t)            (window_3 = this token)
x_b      = rne_bf16(silu_f32(conv))
qn_b     = rne_bf16(f32(q_b) · 1/sqrt(Σ q² + 1e-6))  ;  qf = f32(qn_b) · 1/√128
kn_b     = rne_bf16(f32(k_b) · 1/sqrt(Σ k² + 1e-6))  ;  kf = f32(kn_b)
S       *= exp(g) ;  kv[v] = Σ_k S[k][v]·kf[k]
Δ[v]     = (f32(v_b[v]) − kv[v])·beta ;  S[k][v] += kf[k]·Δ[v]
gdn_o[m][h][v] = Σ_k qf[k]·S[k][v]                        (fp32; prep_gated_head rounds it)
```

That is the model's GDN block op for op ([03-models.md](03-models.md)); `tests/kernels/gdn_ref.h` is the same chain
on the host, trees included.

### Work assignment, and why

The grid is `(48 heads, 4 chunks)` with work-groups of 256 = 16 sub-groups × 16 lanes. Work-group `(h, c)` owns
state columns `[32c, 32c+32)` of head `h`. Work-item `(sgid, lane)` owns an 8 k × 2 v tile (k-rows
`8·sgid … 8·sgid+7`, columns `32c+lane` and `32c+lane+16`): 16 fp32 of state per work-item, in registers.

- Why (head, chunk) and not one work-group per head: 48 work-groups on 32 Xe-cores is 1.5 per core, leaving half
  the machine idle on the layer type that runs 48 times a token, with no second work-group to hide the state load's
  latency. Four chunks give 192 work-groups, six per core, at the cost of convolving each head's channels four
  times. The state slice per work-group is 128 × 32 × 4 B = 16 KB: registers, not SLM.
- Why the lane picks the column and the sub-group picks the k-band: `state` is k-major, so a row's 128 `v` are
  contiguous. Under this mapping a sub-group's 16 lanes read 16 consecutive fp32, one full 64 B cache line, per
  access. The obvious alternative (the lane picks the k-row) makes every access a 16-way gather of 8 B at a 4 KB
  stride: the same arithmetic, an order of magnitude apart on the load that dominates the traffic.
- Why 8×2: columns are independent under the rank-1 update, so the update needs no communication at all (no
  atomics, no barrier). Only the two contractions cross work-items, and for a fixed column they cross exactly the
  16 sub-groups, a 16-wide SLM tree. Two columns per lane spread that tree's cost over two results.

The trees are stated once and obeyed twice (`gdn_step.cl` and `gdn_ref.h` carry this text verbatim):

- `kv[v] = Σ_k S[k][v]·kf[k]`: band `sgid` sums its 8 rows in ascending kk with an explicit `fma` into
  `kv_red[sgid][v−32c]`, and the 16 band partials collapse pairwise (`stride = 8, 4, 2, 1`, a barrier after each
  step);
- `o[v] = Σ_k qf[k]·S[k][v]`: the same shape, in `o_red`;
- the two l2norm sums: lane `lid < 128` contributes `f32(q_b[lid])²` (one term per lane, plain multiply) and lane
  `128+i` the k term; each 128-wide array collapses with `stride = 64 … 1`

A tree's order is a property of the bands, not of `c` or `lane`, so the host reference can walk whole 128-column
heads and land on the same bits, and no atomic is needed: two replays give identical bytes.

The one-row plain step (`GDN_ROW1`, on by default at M = 1) computes the same trees with fewer waits: the state tile
is read before the conv, so its loads are in flight under the conv's reads; each l2norm is one sub-group's (the same
tree, its last strides by xor shuffle), one barrier in place of nine; and the kv and o trees are summed in registers
(`band_sum`), one barrier each in place of five. Every value is the per-row form's.

SLM use is 6912 B (conv outputs, l2norm sums, normalised q/k, and two reduction arrays laid out `[16 bands][32
columns]` so writes and every tree step are lane-contiguous). The compiler reports 128 GRF, SIMD16, one barrier,
and neither a `private_size` nor a `spill_mem_size` entry, so the state stays in registers, which was the design's
one real risk.

### The conv in the prologue, and the four-fold redundancy it costs

Each work-group convolves 384 channels: the 128 q and 128 k of k-head `h/3` (the model's
`repeat_interleave(·, 3)`) and the 128 v of head `h`. Every one of a head's four chunks computes all 384, so each
channel is convolved 4 times and each q/k channel 12 times. That is deliberate. A separate conv kernel would cost a
launch per GDN layer and a DRAM round trip of the convolved qkv, and would not even avoid the redundant reads,
since every work-group still needs the full 128-wide q and k for the l2norm. The redundant reads are about 1.9 MB a
layer against the state's 6.3 MB, and they stay in L2. The measurement below shows the redundancy costs nothing
noticeable.

### Ring ownership

The conv state is a ring of 16 slots × 10240 channels of bf16 per layer (`DecodeBuffers::conv_ring`), holding raw
qkv values (the reference's `conv_states` likewise hold the input sequence). Up to 12 work-groups compute the same
raw value, so exactly one stores it: `c == 0` writes this head's v channels, and `c == 0 && h % 3 == 0` also writes
the q and k channels of k-head `h/3`. Together those cover all 10240 channels once. Which work-group owns a channel
is a bandwidth decision, not a correctness one.

The correctness argument is about slots. A work-group writes slots `(pos+m) % 16` for `m < n_active` and reads
`(pos−1)`, `(pos−2)`, `(pos−3)` `% 16`. With a ring depth of 16 ≥ M + 3 the two sets cannot intersect, so no
work-group ever reads a slot any work-group is writing in this step. That, not a barrier, is what makes 192
independent work-groups safe (Level Zero has no cross-work-group barrier inside one launch anyway). Within a
work-group each item reads its channel's history before the loop that writes. `gdn_step_test` pins this without
the reference: at `pos = 5` it blanks slots 2 to 4 and requires `gdn_o` to move, then blanks the other thirteen
slots and requires `gdn_o` to be bitwise unchanged.

### Speculative-decoding variants

Qwen3.8's verify lists, with the MTP head or a drafter, on one card and `tp`, bind the deferred build
(`gdn_step_defer_M<M>`, `DEFERRED`). It writes no per-row state: each row's recurrence inputs (k, v, the decay and
beta) go to a pending-row buffer, and committing j accepted drafts is the host setting a count. The next launch reads
the state, replays those j + 1 rows (the chain's own operations on the chain's own values, so the state is bitwise the
state after row j), stores it back in place and only then runs its own rows. A sequence therefore holds one state
however many rows it verifies. The deferred build runs the column form (`GDN_COLS` 64 or 128, whichever keeps the
grid in one wave): a work-item holds a whole state column's 128 k-rows in the 256-register file and takes both
contractions alone, the 16 bands' chains side by side and then the band tree in registers, so the values are the
band-tree kernel's with no SLM tree and no barrier a row. The row lists of several requests (`BATCH_ROWS`) replay
each sequence's rows at its turn; the 16-row draft-tree list (`TREE`) runs the tree's rows in a depth-first schedule
that saves and restores columns, and a chain-shaped tree is bitwise `gdn_step_defer_M16`.

`gdn_step_slots_M<M>` (built with `SPEC_SLOTS`) instead writes the state after row `m` into slot
`(live + m) % N_SLOTS` of a separate spec buffer (4 slots for MTP; the `_N8` builds have 8 for DFlash), for a shape
without the deferred build. `gdn_step_slots_test` covers them.

### What the test asserts

`tests/kernels/gdn_step_test.cc` runs against `gdn_ref.h` on seeded random inputs. The reference reproduces every
rounding and every tree, so what is left between host and device is only the libm functions OpenCL does not
require to be correctly rounded: `exp` (3 ulp) and `log1p` (2 ulp). The bars are: `state` relative error ≤ 1e-5
(observed about 3.3e-07 to 4.6e-07), `gdn_o` ≤ 1e-3 (about 4e-07 to 5.6e-07), `conv_ring` bit-exact, and every
case replayed bitwise identical.

The cases are `pos = 0` (history below zero), `pos = 5`, `pos = 1` (partial clamp), and `pos = 15` with M = 2 (the
write wraps to slots 15 and 0). The M = 2 variants exist because nothing else covers the conv window's path within
one step: at `m = 1`, two of the window's four entries are this step's own raw values. "Relative error" is floored
at the tensor's own RMS, because `Δ = (v − kv)·β` is a difference of similar-sized numbers and an individual state
cell can cancel to near zero. The margins are about 20× on `state` and 1800× on `gdn_o`; the bars stay where they
are because they are the bars a driver change must not break.

### Rejected

- SIMD32, the shape the SYCL reference uses (8 sub-groups of 32, 4 k-rows × 4 columns a lane): not measured. Its
  contraction would reduce inside one sub-group, which is faster but gives up the fixed reduction order the
  bit-comparable reference rests on.
- State in SLM instead of registers: 16 KB would fit, but every recurrence access would then go through SLM, and
  occupancy would cap at four work-groups per core. The register form compiles with no spill. Not measured.
- `sub_group_reduce_add`, `native_exp` and atomics for the contractions: as for `prep`
- A separate conv kernel and one work-group per head (48): argued above.

### Measured: 0.733 ms/token, 1.09× its own floor

In situ: 48 launches of 15.276 µs each, 0.733 ms/token (1.7% of the step then). The traffic is the
state, read and written once: 48 × 128 × 128 × 4 B = 3.146 MB per layer, about 396 MB a token with the redundant
conv reads. That is 540 GB/s effective, 92% of the measured 590, and 1.09× the floor of 0.671 ms. The kernel is at
its lower bound: making it perfect would be worth about 0.06 ms. The occupancy problem it was first suspected of
was in the one-work-group residual norm and a‖b, not here.

---

## Decode attention

Each of the 16 full-attention layers runs three kernels, in order: `attn_prep`, `attn_decode_v2`,
`attn_reduce_v2`. `attn_prep` is in `src/kernels/attn.cl`; the pair is in `src/kernels/attn_v2.cl`. On one card every
list binds `attn_verify_dpas` in the middle (below), which writes the same partials. The
first-generation pair in `attn.cl` (`attn_decode` + `attn_reduce`, "v1") is now test-only: it is the reference
`attn_v2_test` grades v2 against, and `attn_test` grades it against its host twin. The int8 KV cache has twins of
all three in `src/kernels/kv8.cl` (see "The int8 KV cache" below).

```
attn_prep(ctrl, qkv_partials, fa_small, rope, attn_q, attn_gate, kv_k, kv_v)

x_b    = rne_bf16(qkv_partials[0][m][col])                  (the linear's bf16 out)
rstd   = 1 / sqrt(mean_i(f32(x_b)²) + 1e-6)                 (fp32; never rsqrt)
nrm[i] = f32(rne_bf16(f32(x_b[i]) · rstd · w[i]))           (fp32 (1+w) weight)
RoPE over dims 0..63, pairs (i, i+32); dims 64..255 pass through
  q-head  h: attn_q[m][h][i] = roped ;  attn_gate[m][h][i] = f32(rne_bf16(gate col))
  kv-head j: kv_k[pos+m][j][i] = rne_bf16(roped)
             kv_v[pos+m][j][i] = rne_bf16(v col)            (never normed or roped)

attn_decode_v2(ctrl, attn_q, kv_k, kv_v, attn_part)         grid (4 kv-heads, 32), WG 256

  per (kv-head j, block), per token m, per q-head of j's six:
    score_p = (Σ_d attn_q[m][qh][d] · f32(kv_k[p][j][d])) / 16   for p <= pos+m
    online softmax in waves of 16 positions -> (mx, sm) and acc[256]
    attn_part[qh][block][m] = {mx, sm, acc[256]}               (258 fp32)

attn_reduce_v2(ctrl, attn_part, attn_gate, attn_out)         grid (24, M), WG 256

  merge the row's blocks in ascending order ; out = acc/sm
  attn_out[m][h·256+d] = rne_bf16(f32(rne_bf16(out)) · sigmoid_f32(attn_gate[m][h][d]))
```

That is the model's full-attention block op for op; `tests/kernels/attn_ref.h` is the same chain on the host,
trees, waves and merge order included.

The column map is easy to get wrong and silent when wrong. `q_proj ‖ k_proj ‖ v_proj` is 12288 + 1024 + 1024 =
14336 columns, and inside `q_proj` the 24 heads are interleaved per head, not stored as two halves: head `h` is
`[h·512, h·512+256)` and its output gate is the next 256. k-head `j` is at `12288 + j·256`, v-head `j` at
`13312 + j·256`. GQA is 6:1, so q-head `h` reads kv-head `h/6`. The KV caches are `[pos][4][256]` bf16.

### `attn_prep`: grid (28, M), work-group 256

A head is exactly 256 wide and so is the work-group: work-item `i` owns dim `i`, and the RMSNorm's reduction
domain is the work-group. Work-groups 0..23 are q-heads (each also writing its gate) and 24..27 are the four
kv-heads. It is 28 and not 32 because k and v of a kv-head share a work-group: v is never normed or roped, so it
costs one extra `rne_bf16` on a work-item already resident. The one piece of cross-lane traffic is RoPE, which
pairs dim `i` with `i ± 32`, which is why the normalised head goes through SLM (1 KB).

### `attn_decode_v2`: many positions per work-group, a stride that depends only on the row

Decode attention has to read the whole KV cache for every layer, and the cache grows with the context, so the
kernel has to stay fast from 4k to 128k keys and beyond. Two decisions define v2:

1. The stride is per row, and a function of that row's key count alone. Row `m` attends to `L_m = pos + m + 1`
   positions and walks them in blocks of `ppw(L) = max(64, roundup64(ceil(L / 32)))` positions per work-group, so
   at most 32 blocks for any `L`. `ppw` moves only every 2048 keys, so the rows of one launch have at most two
   different strides. Each row therefore sees exactly the blocks, waves and orders of the one-row step at that
   position, and a verify row is bitwise the plain step at the same position (`attn_v2_test`). The stride is
   recomputed from `pos` every step, with no control word, so a snapshot copied back from the prefix cache or a
   rewound `pos` needs nothing extra.
2. The grid is (4 kv-heads, 32) at every `max_len`, and the partial table is `[24][32][M][258]`. No row needs more
   than 32 work-groups, so one binary per `M` (`attn_v2_M<M>_T32`) serves every context length and there is no
   idle grid. The first-generation pair had to launch for `max_len` and let most work-groups exit early.

Inside a work-group there are 16 sub-groups, and sub-group `s` owns position `p0 + s` of a 16-position wave. K is
read by two sub-group block reads per row (lane `l`, element `t` = dim `l + 16t`), and V by one 2D block read per
sub-group per wave. One K/V wave feeds all 6 × M (q-head, row) pairs ("register-packed GQA"): the K and V values
are loaded into private registers once and reused by the other five heads, instead of being fetched six times. The
per-head arithmetic order does not change, only the order in which independent heads consume an already-loaded
wave. One barrier per wave publishes the raw dot products.

In the first-generation kernel this one change (six passes over the same K/V down to one) took a launch from 228.0
to 160.8 µs in production, −1.08 ms/token, and matched the controlled probe to 0.28% of a launch. The untouched
sibling kernels drifted by 2 to 4% over the same runs, which is why a before/after on a kernel you did not change
is a noise control, not a saving. One small lesson from the same change: deleting a redundant barrier that sat two
instructions before a surviving one saved only 39% of what pricing it at the average barrier cost predicted. An
ablation that removes all the barriers prices the average barrier, which is the wrong number for removing one of
seven.

v1 against v2, measured with `probe_decode_attn ab` (one engine with both lists captured over the same buffers,
bf16 head): the whole decode step took
33.72 against 31.84 ms at depth 4096, and 98.36 against 49.68 ms at depth 130816 (10.2 to 20.1 tokens/s). v2
matches v1 on real data to one bf16 ulp (cosine 0.999999491 at 65536 keys).

`exp` and not `exp2`: an `exp2` form with the scale folded in was faster in the probe but failed the golden gate (a
row flipped), so v2 uses `exp` and the 1/16 scale, as `attn.cl` does. The build option for it has been removed.

### The wave: an online softmax with a fixed order

A block's positions are walked in waves of 16, one per sub-group. Everything below is stated identically in the
kernel and in `attn_ref.h`, because the reference reproducing it bit for bit is what allows the tight bars.

The score dot: sub-group `s` owns the wave's position, and lane `l` accumulates the 16 elements `d = l + 16t`,
`t = 0..15`, in ascending order with an explicit `fma`. The 16 lane partials collapse with a fixed pairwise tree
(`stride = 8, 4, 2, 1`), and the sum times `1/16 = 1/√256` is the score. A masked position skips the dot and is
overwritten with −INF, so an unwritten cache slot never reaches the arithmetic.

The update is computed redundantly by all lanes from the same SLM words in the same order:

```
nmx   = max(mx, sc[0], …, sc[15])                 (ascending s)
resc  = exp(mx − nmx)                              (0 when mx = −INF)
sc[s] = exp(sc[s] − nmx) ;  ssum = Σ_s sc[s]       (ascending s)
sm    = fma(sm, resc, ssum) ;  mx = nmx
t     = Σ_s fma(sc[s], f32(kv_v[p_s][j][d]), t)    (ascending s, the lane owning dim d)
acc   = fma(acc, resc, t)
```

Two properties carry the design. First, the −INF algebra works out on its own: `exp(−INF − finite) = 0`, so a
masked position gets zero weight and a first wave with `mx = −INF` gets `resc = 0`, both without a branch. The one
case that does not work out is `nmx = −INF` (every position of the wave masked and no earlier valid one), where
`exp(−INF − −INF)` is a NaN, so that wave is skipped whole. Second, redundant is cheaper than elected: letting one
sub-group own `(mx, sm)` and publish the weights costs an extra barrier per wave and idles 240 lanes through a
serial loop, while recomputing the same scalars everywhere costs 16 SLM reads and ALU work that is free next to the
KV loads, and is more obviously deterministic.

### `attn_reduce_v2`: the block merge

It merges in ascending block order: `nmx = max(mx, bmx); a = exp(mx − nmx); bs = exp(bmx − nmx);
sm = fma(sm, a, bsm·bs); acc = fma(acc, a, bacc·bs)`, the standard flash-attention rescale, with `mx = −INF` on
entry so the first merge is a plain copy. `nmx` is never −INF inside the loop, because a block read by row `m`
starts at or before `pos + m` and so contains at least its first position. The block headers are staged in SLM in
one pass, and every work-item runs the identical scalar merge alongside its own `acc` (identical inputs, identical
order, identical bits), which is cheaper than electing one item and broadcasting.

### The RoPE rounding, the one op this family does not match torch on

RoPE (rotary position embedding, which rotates pairs of dimensions by a position-dependent angle) is applied to the
fp32 widened normalised value: `attn_q` keeps the fp32 result, and the k written to the cache is `rne_bf16` of it,
one rounding for the whole pair. torch reaches the same value through bf16 tensor ops and rounds once more inside
the cos/sin multiply-add. This difference of at most one op is deliberate, and it is the only place the family is
not a per-op transcription of the oracle. The rotation itself is one rounded product plus one `fma`, spelled
identically on both sides (`out_i = fma(x_i, cos_i, −(x_{i+32}·sin_i))`,
`out_{i+32} = fma(x_{i+32}, cos_i, x_i·sin_i)`), with `cos/sin` from the loader's table computed in `double`
([13-loader.md](13-loader.md)). Dims 64..255 pass through (`partial_rotary_factor 0.25`).

### M-RoPE: the `_MR` twins

The images of Qwen3.8-27B, Qwen3.8-Flash-Next and Qwen4-35B-A3B give a token three rotary positions (see
[03-models.md](03-models.md)). The target's attention (and the Qwen4 engines' indexer) preps that serve them are built a
second time under `-DMROPE`, named with an `_MR` after the shape suffix and before the other tags
(`attn_prep_M1_MR`, `attn_prep_M1_Q16KV2_MR_KV8`, `attn_prep_M5_Q12KV2_MR_KV8_ROWS_PG2048`,
`pf_attn_prep_q16_MR`, `pf_attn_prep_kv8_I8S_Q12KV2_MR_PG2048`, `q4_qsa_M1_T512_W1024_MR_I4H`, Flash-Next's
`attn_prep_M1_Q24KV2_MR` and a tensor-parallel card's `attn_prep_M1_Q12KV1_MR`). On `runtime::Engine`, `add_mr_twin` (in
`src/kernels/CMakeLists.txt` and `src/kernels/prefill/CMakeLists.txt`) makes each from the plain binary's own command
line plus the M-RoPE defines, at every M, KV form (bf16, int8, int8 with int8 q, a tensor-parallel card's own rows),
row build and page of the 24 / 4 (Qwen3.8) and 12 / 2 (a tensor-parallel Qwen3.8 card) shapes; a twin of a kernel
table's row (`tp`) is a row of its own beside it. The Qwen4 shape sets build both forms (`add_q4_shape_set` and its
pool block with MR). The MTP head's writers (`_S1`, `_KVO`) have none: the head keeps index positions. Flash-Next's
indexer is the 4 x 128 one Qwen4-35B-A3B's is, so the `q4_qsa` twins are one set of binaries for both.
`src/kernels/mrope.h` holds the one rule: frequency `i` reads stream h when `i % 3 == 1 and i < MROPE_H_END`,
stream w when `i % 3 == 2 and i < MROPE_W_END`, else stream t. Three forms:

- the decode, verify and wide forms (`-DMROPE`): row `p` is roped at `p + ctrl[CTRL_SHIFT]` on every stream
  (`runtime::Control::rope_shift`, written by `set_media` and kept across `reset()`); with the shift 0 the bits are the
  plain kernel's. The compressed key of the group a step completes is roped at its group's first token, the same rule.
- the row-table forms (`_ROWS`, a step of several requests): row `m` is roped at `p + rows[m][BROW_SHIFT]` - the
  row's own request's shift (`runtime::BatchRow::shift`), the table word at index 7.
- the prompt-pass forms (`-DMROPE_ROWS`): a last argument `rpos`, `u32 [pos % 4 + C][3]`, holds the (t, h, w) of the
  tokens from the group start (a multiple of 4) before the chunk to the chunk's last, written by the host beside the
  chunk's ids and copied to device memory once a chunk (once a pass of several runs) on the walk's own list before its
  first launch. A chunk that starts inside an image, or a restore that cuts one, therefore ropes from the right tokens.
  A row whose three positions are equal (every text token, at any shift) is one table row, which the attention preps
  block-read as the plain build does; an image token's frequencies are read from their axes' rows.

Each stream's cos/sin is a row of the table the single-position kernels read, so an all-equal triple reads the row
it always read. `tools/probe/mrope_pocl.py` runs the twins on the CPU through PoCL: identity positions are bit-equal
to the plain kernels, and shifted and 3D positions are bit-equal to a numpy model of transformers'
`apply_rotary_pos_emb` with the recomposed cos/sin (the int8-KV writers: to the plain binary at the shifted position).
It covers the decode, paged, row-table and prompt-pass builds at the three shapes and the int8-KV forms. On a card,
`qwen4exp_kv8_test` (section 4) runs every `_MR` KV writer built at every head form against its plain twin on the same
inputs, every output byte: the plain binary's bytes at identity positions, and at shifted and 3D positions the plain
binary's bytes over a rope table whose rows hold each frequency's axis row. Step 0 and 1 of `qwen_media_test` and
`qwen4exp_media_test` load the model without the tower (the plain builds) and then with it (the `_MR` builds) and
require one text prompt's logits row and ids bit for bit across the two, and against identity media.

**What a start without `--vision` runs.** The plain builds. Whether a tower is loaded is a start-time flag of the
loaded model (`loader::LoadedModel::mrope` for Qwen3.8-27B, `model::Qwen4ExpDesc::mrope` for Qwen3.8-Flash-Next and
Qwen4-35B-A3B, both set by `b70-serve --vision`). Without it every list binds the plain attention and indexer preps
(`kernels::qwen4exp::shapes_of` gives the set's plain form, `runtime::tp_decode_names(false)`), no chunk stages
positions, and `set_media` refuses images. With it the target's attention and indexer preps are their `_MR` twins and
every chunk stages positions (a text request's are its index, its shift 0). The names tests list every list builder
both ways (one card, tp, the pool, both prompt passes, both KV forms, MTP and the DFlash rows): without the tower no
name carries `_MR`; with it the names are the same with only target KV writers swapped for their twins. Qwen3.8-27B's
one-card lists form their three writer names in `runtime/capture.cc` from the same flag; no host function lists them.
`runtime::Control` is 832 bytes: the shift word (`rope_shift`, word 192), then the cut rows' word. Image input adds
381 kernel binaries and changes no other one's command line or preprocessed source: 345 `_MR` builds of `attn.cl`,
`kv8.cl`, `prefill/pf_attn_prep.cl` and `qwen4exp/q4_qsa.cl`, the 21 work-group twins (`_SG0`) of `_MR` prompt-pass
writers that `pf_attn_prep_sg_test` builds, and 15 `vis_*`.

### What the tests assert

`tests/kernels/attn_test.cc` checks the first-generation pair and `attn_prep` against `attn_ref.h`, and
`tests/kernels/attn_v2_test.cc` checks v2 against v1 and the plain-step bitwise claim above. Both use seeded random
inputs with the entire KV cache filled with random bf16, not just the prefix, so a read past the causal bound shows
up as noise rather than a convenient zero. The one libm function left between host and device is `exp` (3 ulp);
`1.0f/sqrt` is not among them, so the norm, the RoPE and the KV cache are held bit-exact, and the untouched cache
slots prove `attn_prep` writes only `pos … pos+n_active−1`. `attn_out` carries two bars, and the second decides:

- (a) relative error ≤ 8e-3 = 2^-7, floored at the tensor's RMS, because `acc/sm` is a weighted average of signed
  values and a dim can cancel to near zero;
- (b) at most 2 bf16 ulp on every element with `|ref| ≥ rms/8`. bf16 has 7 explicit mantissa bits, so one ulp is
  3.9e-3 to 7.8e-3 of the element, and 2 ulp is the arithmetic of the final chain (it rounds to bf16 twice, and 3
  ulp of `exp` slack can push a boundary value one ulp at each), not a fudge.

If a change ever trips (a), read (b) before believing the kernel broke. A bar of 1e-3 on (a) was inconsistent with
(b) from the start and only held while the device happened to reproduce the host bit for bit. The measured worst
gated distance is 1 ulp on one word, in each of two of 11 cases. The M = 2 runs exist because they are the only
cover for per-row causal masking.

### Rejected

- SLM-staged K/V tiles instead of private registers: the staging cost 9.7 µs per launch (149.5 against 139.8) in
  the controlled probe.
- One work-group walking the whole `max_len` per (q-head, token): 24 work-groups a layer on 32 Xe-cores, three
  quarters of the machine idle. Splitting into blocks costs the two-pass structure and one extra launch.
- One work-group per (q-head, block): the same bytes, six times the work-groups, and the six passes scattered over
  independent work-groups instead of back to back.
- A two-pass softmax over the block: simpler, but it does not generalise; the online form lets the block grow
  without the score array growing.
- `sub_group_reduce_add` for the score dot: not used, to keep a fixed order. A sub-group-scope barrier on three of
  the four tree steps changes no arithmetic and measured 3.9% faster, a ceiling of about 0.14 ms/token; it is
  recorded but was not taken.
- `attn_part` in bf16: that would round the accumulator rather than an op's output, which the rounding discipline
  forbids.
- `native_exp` and atomics for the block merge: as everywhere.

### Measured

These are the first-generation pair's numbers, kept because they explain the shape of the kernel family and
because the method carries over. In situ, depth 4096:

- With 256 positions per work-group (the first choice), `attn_decode` took 361 to 370 µs a launch, 5.8 to 5.9
  ms/token, the largest non-GEMV row of the step, with 68 of 256 work-groups live at depth 4096.
- Shrinking the block to 64 positions (one constant, `ATTN_BLOCK`) took the family from 6.058 to 3.839 ms/token
  with no arithmetic rewritten. `attn_reduce` got 2.4× slower (it merges 65 blocks instead of 17), a 20:1 trade.
  The sweep over 256 / 128 / 64 / 32 gave the family 6.058 / 4.931 / 3.839 / 3.769 ms. 64 is not a knee: 32 was
  0.07 ms better, within a run's drift, but `attn_reduce` was on a steep ramp and the scratch would double. Each
  halving cost about 73 µs less a launch, a local description over three points and not a law.
- Cost models fitted to this kernel have a bad record. Four were written down with predictions before the run, and
  all four missed, twice by nearly 40% in opposite directions. What replaced fitting is a probe that removes one
  term at a time.
- What a launch spends, removing one term at a time from a copy of `attn_decode` (`tools/probe/probe_attn`,
  device-clocked, base 207 µs): both KV global loads were 55% of the launch (39% the load messages, 16% cache
  service), the whole online-softmax update 26%, the work-group barriers 17%, `exp` 15%, the loop-carried chain
  1.3%, and one wave of K prefetch 0.5%. The dominant term is the KV load path, and it is throughput-shaped, not a
  latency chain. The kernel issues about 3.2 M 32-byte load messages per launch.
- A methodology pitfall nearly voided that table. The obvious way to price a cache miss is to hold the address
  constant so every access hits L1, but that address was loop-invariant over a `restrict` pointer, and IGC hoisted
  the V load out of the loop, so the variant measured a quarter of the messages (141 µs against the hoist-proof
  control's 174). An ablation must be a function of the loop index, or the compiler will answer a different
  question. The correction inverted which half of the cost was bigger.

The full before/after rows and the cost-model post-mortem are in [15-step-anatomy.md](15-step-anatomy.md).

### The int8 KV cache

`--kv-cache int8` stores K and V as int8 with fp16 scales after a rotation (the "rotkv" scheme), which raises the
context that fits on one card from 171008 to 262144 tokens with MTP on. `src/kernels/kv8.cl` holds every kernel
that writes or reads it, one source built per family by a define:

- `attn_prep_kv8`, the writer: q, K and V rotated, K and V quantised into the cache;
- `attn_decode_v2_kv8` and `attn_reduce_v2_kv8`, v2's pair reading int8 K/V plus scales, with the output
  un-rotated per head before the gate;
- `pf_attn_gate_kv8` and `pf_flash_attn_kv8`, for prefill;
- `kv8_widen`, which widens the int8 cache exactly to bf16 once per layer and chunk, so that long int8 prefill can
  run the plain flash kernel.

The decode and verify lists use the same grid and partials as the bf16 pair.

### `attn_verify_dpas` - the verify step's attention on the matrix engine

A speculative-decoding verify list attends M rows at once. `attn_verify_dpas` and `attn_verify_dpas_kv8`
(`src/kernels/attn_verify_dpas.cl`) compute the same attention on DPAS with exactly v2's blocking, and write v2's
partials, so the reduce is the existing `attn_reduce_v2`. The 6 × M (q-head, row) pairs of a kv-head are the DPAS A
rows, 8 to a row block. K is read through the transposed 2D block read and V through the VNNI-transform read (int8
K/V are widened to exact bf16 per message), and the online softmax per row is in fp32 with `exp`

q and P are carried as a high plus a low bf16 limb (`QSPLIT`, `PSPLIT`: `hi = rne_bf16(x)`, `lo = rne_bf16(x −
hi)`, two DPAS per atom), about 16 significant bits instead of 8. That fixed a failure: with P
rounded to bf16, the row error grew to 1 − cos of about 2e-5 against fp64 (v2: about 1e-8), which over 16 layers
moved a DFlash verify row's logits by up to 9 and its argmax off the f32 top. Random-data tests (cosine about
0.99999 either way) cannot see this; only a real-weights f32 check did.

Which attention a list binds comes from `runtime/verify_attn.h`. On one card every list of the target binds one form
(`one_form_attn`): `attn_verify_dpas` at 8 key blocks with v2's reduce, at every row count - one row (the plain step
and `verify(0)`, their own M = 1 builds), 2 to 8 rows, and in bf16 the 16-, 32- and 64-row lists as the 8-row build
in row chunks of 8 (`RCHUNK`). v2's fp32 dot and the DPAS round apart, and the key blocks split a row's keys, so
binding one form at one block count is what makes a row's bits independent of the list that computes it
(`verify_rows_bitwise_*_test`). Over the 16 attention layers at 512 / 4k / 32k keys one row costs 0.72 / 0.95 / 4.76
ms against v2's 0.25 / 0.80 / 4.55, and 6 rows 0.76 / 1.29 / 4.78 against the 32-block DPAS line's 1.29 / 2.43 /
7.36. A several-request server binds the same form at 8 key blocks a row in every list, one card and `tp`.

A `tp` card with one request keeps the measured table, by M, KV form and key count: v2 at M = 1 always, and DPAS at
M >= 2 from a measured depth. For bf16: M = 2 from 11585 keys, M = 3..5 from 4096, M = 6..8 always. For int8: M = 2
from 11585, M = 3..4 from 4096, M = 5..8 always. The paired v2/DPAS time ratio at 32768 keys is 1.22 (bf16, M = 2),
1.71 (M = 4) and 8.22 (M = 8), timed on a busy machine. Its 16-row tap list (DSpine's block) binds the one form at
the card's heads. A later long-context rework (int8 K by 2D reads,
S split by key atom, P·V by dimension atom) made the whole verify step at 150k keys 11.4% faster in bf16 and 20.5%
faster in int8, bitwise the previous kernel. Re-timing on that kernel would move four of the thresholds, but each
move changes rounding, so they stay until the f32 judge has checked them.

The 5..8-row lines (both KV forms) use the `SOLO` split: the plain one (one sub-group per row block owning all 256
dims) spilled 6.6 to 10.6 KB of registers at 256 GRF. `SOLO` has no spill and is bitwise the same
(`attn_verify_bitwise_test`); at 8 rows and 8 key blocks it ran 1.47 / 1.15 / 0.94 / 0.87x the plain line's time at 1k /
4k / 32k / 128k keys (bf16, 16 attention layers).

A tensor-parallel card holds 2 of the 4 kv heads, so its 8-row line at 8 key blocks is 16 work-groups for 32 Xe
cores. There each block's 4 key slices run over two work-groups (`SLICE_WG 2`, the `_SW2` binaries): each walks
its two slices' tiles exactly as before, the first merges its slices into the partial, the second writes its slices'
own states after the partials, and `attn_verify_slice_merge` adds them in slice order with the walk's merge, so every
partial word is the one-work-group kernel's (`attn_slice_wg_test`, which also times the two with `--bench`).

The table's 16-row line (32 key blocks), which tests and probes bind beside the one form, takes the same split at
one key slice. Each row block's two
sub-groups compute one key atom of the scores each and swap them through SLM (`PAIR`); 8 more sub-groups make 32
(`PVX`); and P·V is owned by dimension atom over half the row blocks (`PVR 2`), so V is read twice a work-group
instead of twelve times and the register file holds no P staging. SLM use is 129,024 of 131,072 bytes, with no
spill. It is bitwise the previous 16-row line (`attn_verify_bitwise_test`) and 1.43x / 1.63x faster at 32,768 /
98,304 keys (kernel level, 16 layers: 16.5 to 11.5 ms, and 50.0 to 29.4 ms).

A timing pitfall turned up on the way. At a position where a launch's rows cross a block-size change (pos 32,767:
row 0 at 1,024 keys a block, the rest at 1,088), every work-group walks its block once per row group, twice the
work. Time at a position whose rows share one block size.

The wide lists run a narrower line in row chunks (`RCHUNK`, on grid dimension 0, so a block's chunks run side by
side and share its K / V tiles through the cache): the one form's 16-, 32- and 64-row lists the 8-row line in chunks
of 8, the table's 32- and 64-row builds the 16-row line in chunks of 16. Work-group (chunk c, head, block) is exactly
the narrow kernel's work-group launched at pos + 8 c (or 16 c), so every row is bitwise the narrow list's row at the
same key count (`attn_verify_dpas_test` part W), and `attn_reduce_v2` is built on its own at the list's rows
(`REDUCE_ONLY`). The cache serves the K / V re-reads, and what remains is each row's own scores and P·V.

A draft tree in the one-card 16-row list (DSpine's) binds the one form's TREE twin: row m at depth d walks exactly
the keys a chain list's row d walks, its list keys its ancestors, in two launches (the walk, then
`attn_verify_tree_pv` for the rows off the top-1 chain) before the reduce; a chain-shaped tree is bitwise the 16-row
list.

Their delta-net step is a chain of the 16-row deferred launch (`gdn_step.cl` with `ROW0` 0 / 16 / 32 / 48). Link b
starts from the scratch state link b − 1 stored, and links past the first write their rows' conv inputs to a conv
scratch; the session's ring stays 32 deep, so the snapshot format did not change. `gdn_ring_commit` copies a
commit's newest rows from the scratch into the ring. The next launch replays the accepted rows from the committed
state, as for every deferred list, and loads the replayed rows' keys 16 at a time (a window sized for all 64
pending rows doubled the 16-row link's cost through its SLM).

---

## Prefill kernels

Everything below runs only on `Engine::prefill`'s walk. None of it is bound by `src/runtime/capture.cc`, and the
decode list is the same with or without it. Sources are in `src/kernels/prefill/`, plus `kv8.cl` for the int8 KV
cache.

Two rules hold across the whole family:

- `M` is a runtime argument, never a `-D` and never in a variant name, so one binary set serves every chunk width.
  What stays in a name is what the binary bakes in as a stride or a grid: `K`, the previous linear's split-K width
  `S_PREV`, the norm's group counts, a dequant shape.
- `S = 1` everywhere. Decode's split-K exists to buy hardware threads at `M = 1`; at `M = C` (the chunk's rows) the
  row axis already fills the grid. Leaving decode's `S` in place when these kernels were first widened cost 361 to
  473 ms per chunk, against 130 ms at `S = 1`

The prefill path runs entirely on Level Zero. A chunk never waits on the host, and every GEMM is one of the
engine's own OpenCL C kernels on the same in-order command list as everything else (they replaced a sycl-tla
backend, now removed). With the default flash attention a full chunk is `1 + 48 × 135 + 16 × 123 =
8449` launches (derived from the walk in `src/runtime/prefill/step.cc`, and asserted by `prefill_smoke_test`
through `Context::launches()`); `step_head` adds 5 once per `prefill()`. Short chunks use fewer launches (below).
`B70_PREFILL_PROFILE=1` prints where the time goes, per phase.

### The small kernels, transcribed from decode

`pf_res_fold`, `pf_norm_finish`, `pf_silu_mul`, `pf_embed_gather`, `pf_gated_head` and `pf_ab_proj` are `prep.cl`,
`embed_gather.cl` and `gemv_bf16.cl` at runtime `M`, with three kinds of edit and nothing else: `M` becomes an
`m_count` argument in every index expression, the split-K widths become 1, and `m = get_group_id(1)` needs no mask
because the grid's y extent is `M`. Every rounding, both bf16 RNE steps, the `fma` square-accumulate,
`1.0f / sqrt(x)` and both reduction trees are the decode file's text, which is what lets
`tests/prefill/pf_prep_test.cc` hold the `M = 1` output bit-identical to the decode binaries. `pf_embed_gather`
drops decode's `debug_flag` channel for an out-of-vocabulary id, so `Engine::prefill` bounds every id on the host
and throws by name.

### `pf_dequant_slab` + `pf_gemm` - one int4 linear, on one in-order list

This is the prefill path's largest phase. `pf_dequant_slab` expands one 1024-column slab of an int4 linear into a
bf16 scratch, and `pf_gemm` multiplies the chunk's activations by that slab into the output columns it covers. For
`n0 = 0, 1024, … < N` the pair alternates on the in-order list with no host wait between the two, between slabs or
before the consumer (`src/runtime/prefill/linear_l0.cc`). The int4 contract is `gemv.cl`'s shift path,
`(q − 8) × scale` with the product in fp32 and exactly one RNE cast to bf16, held bit-exact against
`tools/oracle/dequant.py` by `tests/prefill/dequant_test.cc`

`pf_gemm` is the engine's own DPAS GEMM, in `src/kernels/prefill/pf_gemm.cl`:

```
C[l][m][n] fp32 = Σ_k A[l][m][k] · B[l][k][n]
```

It has a 32-dpas k-tile body, 2D block loads, a two-deep prefetch and a split work-group barrier, and one 256 × 256
output tile per work-group. `lda`, `ldb`, `ldc` are runtime arguments, and a batch index `l = get_group_id(2)`
offsets A, B and C, so one launch serves a batched GEMM. The variants:

- `pf_gemm_T0`: B stored `[K][N]`, the ordinary weight orientation.
- `pf_gemm_T1`: B stored `[N][K]` with K contiguous, which is the KV cache's layout. The DPAS B operand for one
  k-step is, per lane `n`, eight 32-bit words holding `(B[2t][n], B[2t+1][n])` pairs. With K contiguous those pairs
  are adjacent 16-bit words, so a transposed 2D block load delivers lane `n`'s 8 k-pairs directly. The DPAS
  instructions and the k order are the same, so T0 and T1 are bitwise equal, and tests confirm it.
- `pf_gemm_T0_SILU`: the `gate‖up` epilogue. A sub-group's four 16-wide n-atoms sit at `n0 + 64·sn + 16·b` with
  `n0` a multiple of 256, so atom `b = 2p` is a gate block and `2p+1` its up block, both already in this
  sub-group's registers one lane per column, with no cross-lane traffic. The epilogue runs `pf_silu_mul`'s whole
  chain and stores bf16, so the fp32 `[M][34816]` intermediate is never written. It removes one launch a layer.
- `pf_gemm_T0_R` / `pf_gemm_T0_SILU_R` (`RASTER=1`), with `pf_dequant_slab_*_BS` (`BLOCK_STORE=1`): Qwen3.8's walk
  for a chunk wider than 2048 rows. The work-groups are numbered N-fastest, so a wave of 32 covers 8 row blocks × 4
  column blocks of a slab, and each row block of the activations is read once a slab instead of once a wave (at
  2048 rows a slab is one wave either way). The conversion stores each word's eight values as one 2D block
  message. The tiles, DPAS chain and values are the same, so the output is bit-identical. With these, a 4096-row
  chunk makes the prompt pass 5.6% faster from 4,096 to 32,768 prompt tokens on `l0`. Qwen3.8 takes 4096-row chunks
  where the memory plan has room for them - always under `--max-len auto` on `l0`, which sizes the context for them
  - and runs them to the prompt's end, so a prefix-cache hit after a turn restarts at most 4,095 rows back
  (a cold 4k prompt's first token 2.18 -> 2.04 s against 2048-row chunks there). The MoE models' dense linears and every chunk
  up to 2048 rows keep the plain binaries.

`runtime::prefill::gemm_l0` asserts every requirement before launching: `M % 256 == 0` and `N % 256 == 0` (the
caller pads, and the padding is computed but never read), `K % 32 == 0`, every base 64-byte aligned, and leading
dimensions multiples of 16 bytes. The `width` of every 2D block descriptor is the logical matrix width in bytes and
the `pitch` is the leading dimension, so a read never clamps inside the matrix or reaches past it.

Measured: the probe this kernel generalises reached 156.53 TFLOP/s and was bitwise equal to `sycl-tla`
([08-decode-vs-prefill.md](08-decode-vs-prefill.md), "How prefill got here"). In production it runs at 161.7
TFLOP/s, about 88% of the measured 183.45 TFLOP/s bf16 DPAS peak. Separating the two halves with one wait per slab
(a 4096-token prompt, 7616 launches each) gave `slab_dequant` 274.5 ms and `slab_gemm` 1344.3 ms (first driver stack).

What was tried and dropped, each on a number:

- Fusing the int4 dequant into the GEMM mainloop. Both variants were bitwise identical to the two-pass path over
  all 71,303,168 outputs, and both were slower. The dequant pass already runs at about 546 GB/s (93% of the measured
  590; 86% of the 638 GB/s peak, computed), so only 0.826 ms is in it at that shape, while doing the same arithmetic
  in the mainloop cost 2.759 ms even issued once per weight.
- W4A8 on the mixed 4-bit by 8-bit DPAS: 1.017× the bf16 control (0.965× counting the activation quantiser),
  against a bar of 1.53×, and 2.79% relative L2 error from activation outliers (see
  [16-int8-prefill.md](16-int8-prefill.md) for the int8 path that was built instead).
- oneDNN's fused int4 W4A16 matmul: 98.28 TFLOP/s on `gate‖up` at M = 2048, below the two-pass path.
- bf16 intermediate buffers: halving the bytes changed nothing, because `ocloc` exposes no 16-bit block write wider
  than 8 rows, so the epilogue is bound by the store message count, not bytes.

### Short chunks: `pf_gemm_small` and `pf_gemm_q4`

A full chunk is 2048 or 4096 rows, but a chat turn's chunk is often a few hundred. `pf_gemm` gives each 256 × 256
output tile one work-group, so a 1024-column slab is only 4 work-groups for any chunk up to 256 rows: 4 of 32
Xe-cores, each doing a whole tile's DPAS for the few rows the chunk has. The slab dequant (about 110 ms of a Qwen3.8
chunk) is paid whatever the row count.

- `pf_gemm_small` (up to 1024 rows): a sub-group owns `NA` row blocks of 8 × `NB` 16-column atoms, a work-group
  holds `SN` such sub-groups side by side, and the grid covers only the rows that exist, so a short chunk's slab
  becomes many small work-groups spread over every core.
- `pf_gemm_q4` (an int4 linear of up to 384 rows; the `gate‖up` SiLU form up to 320): `pf_gemm_small` reading the
  int4 words directly and converting them to bf16 in registers, one launch for the linear's whole N, with no slab.
  The conversion runs once per row tile, so it wins only for few rows.

Both are bit-identical to the slab walk (the same conversion statement for statement, the same DPAS chain per
accumulator from zero, and a DPAS output row depends only on its own A row), so the choice is about speed only. With
the first, a chunk of 1 / 54 / 237 / 1024 ids went from 696 / 709 / 729 / 857 ms to 229 / 238 / 288 / 660 ms; the
second makes a short chunk's linears fewer launches.

### The int8 prefill linears

`pf_quant_had`, `pf_requant_rot`, `pf_colmax_rot` and `pf_gemm_i8` (`src/kernels/prefill/pf_int8.cl`) are the
opt-in `--prefill-backend l0-int8` path. Activations and weights are rotated by a Hadamard transform, quantised to
int8, multiplied on the int8 matrix engine at twice the bf16 rate, and rescaled in the epilogue. The design, the
rejected alternatives and the accuracy evidence are in [16-int8-prefill.md](16-int8-prefill.md).

### `pf_attn_prep` and `pf_flash_attn` - prefill attention

`pf_attn_prep` is `attn_prep` widened to a chunk: q/k RMSNorm, partial RoPE over dims 0..63, and the chunk's K and V
written into the cache at absolute positions `[pos, pos+C)`. The grid is `(24 q-heads + 4 kv-heads, C)` with
work-groups of 256, so work-item `i` owns dim `i` and the norm's reduction domain is the work-group. Two binaries
come from one source. `pf_attn_prep` writes fp32 `attn_q` and `attn_gate` and is held bit-identical to
`attn_prep_M1` by `tests/prefill/pf_attn_test.cc`. `pf_attn_prep_q16` (`-D Q_BF16=1`) writes bf16 `attn_q`, since
DPAS needs bf16 operands, and no gate, since the gate kernel reads the gate columns straight out of `qkv_partials`.
Everything above the store is one piece of text, so the bf16 variant is provably one `rne_bf16` at the store and
nothing else (`attn_chunk_test` asserts it word for word).

`pf_flash_attn` (`src/kernels/prefill/pf_flash_attn.cl`) is the attention the engine runs: one fused launch per
full-attention layer for all four kv-groups, with no score scratch. The grid is `(ceil(C/8), 4)` and a work-group
has 6 sub-groups, one per q-head of the group, with 8 query rows per sub-group, built with `KT=64` keys per tile and
256 registers per thread. Each sub-group holds its O accumulator (8 rows × 256 dims) in registers. S for one key
tile has the row in the component and the key in the lane, which is exactly the bf16 DPAS A-operand layout, so P
goes to the P·V product with no data movement. K comes through the transposed 2D read and V through the
VNNI-transform read, the softmax is fp32 online with P rounded to bf16 as the P·V operand, and the score scale is
folded with `log2(e)` so the exponential is `exp2` (the flash research below explains why that matters).
`pf_attn_gate` (`pf_attn.cl`) is `attn_reduce`'s tail, `rne_bf16(f32(rne_bf16(o)) · sigmoid(gate))`, with the gate
read from `qkv_partials`

Whole chunks on Qwen3.8 run the same source's pair form, `pf_flash_attn_pair` (`PAIR=1`). With 8 rows a sub-group, every K and V operand
feeds one `dpas.8x8`: 68 KB of operand reads per 128 DPAS a 64-key tile, which held the kernel near 21 % of the bf16
peak at any depth. In the pair form two sub-groups share 16 rows of one head. Sub-group k computes the scores of key
atoms 2k and 2k+1 for both 8-row blocks. The row maxima meet in SLM, sub-group 0 hands its `p0 + p1` to sub-group 1,
which finishes the row sum in the original order, and both publish P in SLM. Each then accumulates half of O's
dimensions over all four key atoms in order. Every operand feeds two row blocks, so the reads fall to 43 KB per 128
DPAS, and since no value, operand or order changes the output is bitwise the 8-row kernel's. A work-group is two
such pairs, two q-heads, on the same 16 rows. Measured with `tools/probe/probe_pf_attn_long` on one layer, a
2048-row chunk: 0.62 to 0.75 of the 8-row kernel's time at 2k to 128k keys on Qwen3.8 (34 % of peak). The int8 KV cache's whole chunks on Qwen3.8 run the same
structure over the widened rows, `pf_flash_attn_kv8_raw_pair` (`kv8.cl`, `KV8_PAIR=1`): each sub-group multiplies
its own key atoms' scores by their K scales and its own P atoms by their V scales before publishing them, so the
output is bitwise `pf_flash_attn_kv8_raw`'s; `probe_pf_attn_long --kv8` measures 0.59 to 0.60 of its time at 64k
and 128k keys. A whole chunk of more than 2048 rows launches the pair form 2048 rows at a time (rows r.. as their own
chunk at `pos + r`, bitwise): deep in the cache one 4096-row launch ran 4 to 12 % slower than two 2048-row ones
(`probe_pf_attn_long --sub`; Qwen3.8 at 64k keys 0.733 to 0.668 of the 8-row kernel),
which is what the engine's 4096-row chunks saw: the probe at C = 4096 summed over a 128k prompt predicts 61.3 s of
attention, the engine's profile measured 64.0 s. Served on one card with 4096-row chunks (one run each against
the one-launch build): Qwen3.8 64k with the int8 cache 49.5 to
47.7 s, its bf16 cache 64k and 128k under 1 % (48.0 to 47.8 s, 125.7 to 124.7 s); 2048-row chunks are unchanged. The
kernel itself is bound by its operand loads, not its softmax:
without the S product it takes 0.44 of its time, without P·V 0.52, and with the K and V reads kept in a few cached
tiles still 0.82. Bitwise changes that did not pay: skipping the O rescale when no row maximum moved and the mask on
tiles wholly inside the causal bound (1.05x, the branch costs the schedule), one shuffle tree for all eight row maxima
(1.07x), the hardware bf16 convert for P (1.00x), prefetching the K and V tiles one to four tiles ahead (1.7-2.6x),
other work-group orders in one launch (bands of 32-128 row blocks, no better than the split launches) and other
heads a work-group (HPW 3 0.68-0.73, no better than HPW 2 in 2048-row launches). The split form for short chunks, the paged KV of sequence slots and the TP card's 12 / 2 heads keep
the 8-row kernel.

A short chunk deep in the cache - an agentic turn of a few to a few hundred new tokens - gives a whole-chunk launch
only a handful of work-groups for the whole card, each walking every key. The
split form (`pf_flash_attn_split`, `SPLIT=1`, the 8-row kernel's tile loop) cuts the key range into spans, one
work-group per span, 8 rows and kv head, each writing its unnormalised O and its running max and sum; `pf_flash_merge`
folds the spans (the largest max, each span weighted by `exp2` of its distance to it). On Qwen3.8 and the TP card
every flash form is its span-fold build (`FOLD=1`, `prefill/pf_flash_fold.h`): a row's keys fall in fixed absolute
spans of 2,048 keys, each span's softmax starts from fresh accumulators, and the spans fold in ascending order - in
the whole-chunk walks, which fold at every span boundary they cross, and in the split, whose spans the merge folds.
A row's output is then the same bits in any chunk (`flash_split_test --fold`), so the split needs no judging and a
prefix cache hit's short chunks round as a cold run's. The rule in `runtime/prefill/attn.cc` takes chunks to 128
rows from 1024 keys at any depth: the spans' partials have their own scratch, planned for every span of the deepest
128-row chunk the context holds (Qwen3.8 one card 101 MB at 65,536 positions, 406 MB at 262,144; a tp card half).

The composed attention (`pf_gemm_T1` for `S = QKᵀ` per 256-row block, `pf_softmax_causal`, `pf_gemm_T0` for `P V`,
batched over a group's six q-heads, then `pf_attn_gate`) is kept only as the correctness reference the tests grade
flash against; only a test can select it. Its `pf_softmax_causal` makes three passes over `S` (row max, sum of
exponentials, normalised store), with one bf16 rounding at the store and an exact `+0.0` past the causal bound so
the P·V padding adds nothing. The composed path's bf16 attention weights perturb a cancelling sum, so the largest
single-word relative difference reaches 2.97e-02 even though the relative L2 error is 2.7e-03; the mechanism is
arithmetic, not a defect.

### `gdn_chunk` - the chunked gated delta rule

Each GDN layer runs ten launches (`src/runtime/prefill/gdn.cc`): the chunked gated delta rule at an intra-chunk
width of 64, in the "WY" representation (which turns a run of rank-1 state updates into a few matrix products). It
reads and writes the same `gdn_state` and `conv_ring` buffers `gdn_step` uses, in place and in decode's layouts, so
decode continues from position `pos + C` with no translation. The chain is:

1. `pf_gdn_seed`: lift the ring's three older slots into a flat seed;
2. `pf_gdn_conv`;
3. `pf_gdn_l2norm`;
4. `pf_gdn_gate`;
5. `pf_gdn_A`;
6. `pf_gdn_solve`: the triangular solve `T = (I + A)⁻¹`, in place;
7. `pf_gdn_wu`;
8. `pf_gdn_A2_hilo`;
9. `pf_gdn_scan_dpas_split`: the sequential chunk-to-chunk state scan, the only writer of `gdn_state`;
10. `pf_gated_head`, so `y` leaves the call post-gate.

The bf16 roundings happen inside `gdn_chunk`, at the same points `gdn_step.cl` rounds, which is what the
self-consistency bar between the two paths rests on.

The scan is the one approximation in the default prefill path. It keeps fp32 register state and an fp32 global
master state, and at each 64-position sub-chunk forms two bf16 limbs:

```
S_hi = rne(S)
S_lo = rne(S - bf16(S_hi))
```

Both `W·S` and `Q·S` run independent fp32-accumulating DPAS chains over the two terms and combine once, at the end.
Each product is exact (a bf16 × bf16 multiply into fp32 loses nothing), so the only rounding is the conversion into
limbs, and two limbs carry about 16 bits of mantissa instead of 8. It was worth 2.33× on its own profile row (about
297.6 to 127.7 ms, ABBA order, 96 launches each; the row has fallen further since, below). It is gated on tokens and
state cosines rather than on `memcmp`: 93 of 93 determined golden rows, and state cosines of 0.99991, 0.99971 and
0.99990 against a bar of 0.999. One limit: `vn` inside the A2 term is still a single bf16 operand, measured harmless
on three prompts of one checkpoint and not proven in general.

Two pitfalls from this family:

- A green gate is not evidence unless the run says which kernel it dispatched. An earlier attempt at this scan
  passed every gate while the engine was still launching the old vector kernel. Every gate run now prints the entry
  it launched (`gdn_scan_launched_entry()`, read back from the pointer the launcher handed the kernel cache) next to
  what the walk resolves to (`gdn_scan_entry_name()`), and the tests outside the band check assert that they agree.
  Run with its dispatch proven, that same first kernel failed 92 of 93 rows.
- Barriers were not what the triangular solve spent. The design assumed synchronisation dominated `pf_gdn_solve`.
  Deleting 64 of 128 barriers bought 1.7 ms of a 73.5 ms row, so the premise was wrong by about 18×. Both
  barrier-free variants were bit-identical and both were slower. The row is the serialised recurrence itself.

#### The MoE models' form

Qwen3.8-Flash-Next runs `pf_gdn_front` in place of `pf_gdn_conv` + `pf_gdn_l2norm`. It is bitwise: each
(position, head)'s 128-lane l2norm tree is evaluated by one sub-group, with the same pairs and the same adds. On
`l0`, it also runs `pf_gdn_intra` in place of `pf_gdn_A`, `pf_gdn_solve`, `pf_gdn_wu` and `pf_gdn_A2_hilo`, with
one work-group per (head, 64-position sub-chunk). Inside it:

- A and A2 are bf16 DPAS dots, whose operands are exact;
- T is a blocked 16 × 16 fp32 solve. The diagonal blocks use `pf_gdn_solve`'s own column chain, and each
  off-diagonal block is T_ij = −T_ii Σ A_ik T_kj;
- W and U are DPAS with T as hi / lo bf16 limbs.

That takes 80.6 ms to about 24 ms at a 4k prompt. It is judged rather than bitwise: each stage is within 1.15× of
the four kernels' fp64 error. On `l0-int8` it misses one determined row of the f32-judged gate, so `l0-int8` keeps
the four launches. Carrying the four intermediate products in fp32 (u and w as limb planes) brought the state error
from 1e-3 to 5e-6, but missed more token rows, and was removed.

The rest of a MoE model's layer is also bitwise:

- `pf_res_norm` (`pf_norm_fused.cl`) is the residual fold and RMSNorm in one work-group per row (Qwen3.8's walk
  takes it too, one launch a norm);
- `pf_gemv_rows` (`pf_route.cl`) is the router and a‖b GEMVs at 16 rows × 2 column tiles a work-group.

### The MoE prompt pass

A mixture-of-experts layer has a routed expert block (each token routed to a few experts plus a shared one) in place
of Qwen3.8's dense MLP. Every kernel below is bitwise against the one it replaced unless it says otherwise.

The MoE block of a chunk (`src/runtime/prefill/moe.cc`):

1. Route. The router and the shared expert's gate run as one bf16 GEMM over the chunk (`pf_gemm_T0`, with their
   weights laid out as zero-padded slabs by `pf_route.cl`'s helpers). The top-k then runs as one sub-group a token
   (`moe.cl` built with `ROUTE_SG`): no SLM, no barrier, slots taken in rank order. At a 4k prompt that took the
   top-k from 6.28 to 0.71 ms.
2. Sort. `pf_moe_sort_mw` groups the routed rows by expert as a multi-work-group histogram, scan and scatter. It
   writes a tile table padded with -1, so the host never reads per-expert counts.
3. Gather and GEMM. `pf_moe_q4gemm` is the grouped expert GEMM: one launch covers every expert's tiles, and it reads
   the int4 expert blocks directly, converting them to bf16 in registers as the k loop reaches them. There is no
   separate dequant pass over the layer's experts. The gate‖up form applies SiLU in its epilogue, and reads the
   shared expert's rows straight from the chunk's activations (`SH_X`), so the gather writes only the routed rows.
4. Combine. The weighted sum of each token's expert outputs and the next RMSNorm read 16-byte pieces a lane.

The expert GEMM's register plan matters more than its arithmetic. With a register double buffer it spilled 38-41
registers at every shape. The production build (`NODB=1 PF_W=2 PF_A=1 AK16=1`) drops the double buffer, prefetches
the weights two groups and the activations one step ahead into L1, and reads the activations per k16 half. It builds
without a spill and takes 0.75x the time of the double-buffered kernel at 2048- and 4096-row chunks, bitwise. A
128-register form measured 0.985x of the spill-free kernel and was not taken.

The GDN chain of a MoE model differs from Qwen3.8's in five places:

- `pf_gdn_front` replaces `pf_gdn_conv` + `pf_gdn_l2norm` (above), and reads its 32 partials a lane before using the
  first (`FRONT_PRELOAD`).
- `pf_gdn_intra` replaces the four intra-chunk launches (above); its W / U stage puts channels on lanes and uses
  VNNI block loads and block writes (`INTRA_WU2`).
- The scan computes `q·S` beside `w·S` and folds `A2·vn` into the state update's loop, so a step needs two barriers
  instead of three (`SCAN_QS1=2 SCAN_FOLD=1`, 0.90x the scan's time). It stores `o` as the bf16 word the gated head
  rounds it to (`SCAN_OBF16`).
- `pf_gated_head` runs one sub-group per (position, head) on that bf16 `o` (`HEAD_SG`).
- On a chunk wider than 1024 rows the `qkv‖z` GEMM writes its partials as bf16 (`pf_gemm`'s `C_BF16` form, two
  rounded atoms packed into one 32-bit block write), the words the front and the head round them to anyway.
  Qwen3.8-Flash-Next's walk does the same at its own heads, one card's and a tensor-parallel card's (the `_PB` front
  and sigmoid head).

The mixer's dense linears (`qkv‖z`, `out_proj`, `q‖k‖v`, `o_proj`) are kept unpacked in bf16 for the one-card prompt
pass when they fit beside the context (2.56 GB); otherwise every chunk unpacks them as before. A 4096-row chunk uses
the N-fastest slab order and the block-store unpack, as Qwen3.8's does.

### How the prefill kernels got here

These are the kernel-level conclusions of the investigations that shaped the prefill path. The strategy-level ones are in
[08-decode-vs-prefill.md](08-decode-vs-prefill.md), "How prefill got here".

#### The split-bf16 scan: the design, the failed gate, the fix

A first single-bf16 DPAS scan was fast (3.4 to 0.85 ms a layer and chunk) and failed a real golden token gate, 92
of 93 rows; the code prompt's layer-60 state cosine was 0.9985 against 0.9998 for the vector kernel. The second
attempt keeps the DPAS rate and buys the precision back with two bf16 limbs. The state update
`D = vn * exp(gl - gc)` is split the same way: the high chain starts from the fp32-decayed master state, the low
chain from zero, and they are combined once.

The first version of that left the intra-chunk term `A2*vn` at a single bf16, on the reasoning that the state path
was where precision had been lost, and that was the whole failure. A throwaway scalar-fp32 2×2 experiment (each of
`A2` and `vn` independently fp32 or bf16, nothing else changed, one full golden gate per cell) located it: with `A2`
in bf16 the gate is 92 of 93 whatever `vn` is, and with `A2` in fp32 it is 93 of 93. It is `A2`'s rounding, not
`vn`'s. The mechanism is not established; the suspect is the decay `exp(gc_i - gc_j)` spanning decades inside one
row. The fix splits `A2` only, and `vn` stays one bf16. A fixture aimed at the `A2` chain (`A2 = 22.65625`, one bf16
ulp of the high limb) was confirmed to fail when the low chain was deleted.

`pf_gdn_A2_hilo` writes those `A2` hi/lo words itself and the scan reads them from global memory.
That took SLM from 40,448 to 30,208 B a work-group, four work-groups a core instead of three, and the scan row from
64.1 to 44.7 ms for a 2048 chunk, bitwise.

This is the only default in the prefill path that is not bit-identical to what it replaced; its claim is
"approximate with measured error, gated on tokens and state cosines". The old vector scan and the other entries stay
compiled but unbound (the environment selector that once picked between them was removed when the engine dropped
its tuning switches), and promoting any of them means re-running every gate with the dispatch proven inside each
run.

#### The triangular solve: the premise was wrong by 18×

`pf_gdn_solve` costs about 0.77 ms a layer and chunk (73.5 ms over 96 launches). Three alternative entries were
built, all `memcmp`-equal to the default: `register` (T in its own SLM array with zero row barriers), `private`
(zero barriers, with a per-lane array lowered to scratch memory) and `1bar` (in place, with one barrier a row). Per
layer and chunk they measured: default 0.7656 ms, `register` 1.2073 (+57.7%, its 32 KiB of SLM halves occupancy),
`private` 0.8708 (+13.7%), `1bar` 0.7479 (−2.3%). All 128 barriers together are worth about 3.4 ms (computed), 4.6%
of the row; the row is the serialised recurrence and its SLM traffic. Any future attempt has to change the
algorithm (a block-recursive inversion, a different numerical approach), not the synchronisation.

Details worth keeping: the dead tail of T carries `-0.0f`, which is invisible to `CHECK_EQ(., 0.0f)`, so new entries
seed their output from the staging expression; the solve's dispatch is proven by kernel-cache counts, not by its
output; and the matrix is `(I + A)^-1`, not `(I - A)^-1`

#### Flash prefill research, and what shipped

The question was how to make `pf_flash_attn` faster. It took 116.3 ms for the attention of a
4096-token prompt, 28 TFLOP/s or 15% of the 183.45 TFLOP/s peak, against vLLM's 63.1 ms. The findings:

- The kernel spilled registers, and `exp` was the cause. The main loop was 1639 instructions per 128 `dpas.8x8`,
  with 9 of 16 O accumulator vectors going to scratch on every KV tile. IGC lowers each `exp` to two `math.exp` plus
  a range-split sequence; `exp2` with the scale and `log2(e)` folded in removes the spill and cuts the loop to 1137
  instructions. `exp2` and `native_exp2` compile identically, so there is no precision trade on this compiler.
  Streaming Q changes nothing: an earlier finding that one Q form beat the other was really a spill finding.
- Two one-line changes give 1.42× at every depth with the fp64 cosine unchanged (paired ratios): `exp2` alone 1.17×
  to 1.23×, and 8 query rows per work-group instead of 16 (6 sub-groups, so an Xe-core holds 30 of 32 thread slots
  instead of 24) 1.14× to 1.27× alone.
- The softmax-side levers are neutral once the spill is gone (causal mask on diagonal tiles only, FlashAttention-4's
  conditional rescale, hardware bf16 convert, deferred row sums, reversed row order: −3% to +1%). The kernel is
  latency and memory bound with too few threads to hide it, not issue bound.
- The structural ceiling is operand bandwidth. With 8 rows per sub-group every K and V B-operand serves one
  `dpas.8x8`: 576 B of operands per DPAS, against the production GEMM's 192 B. Going past vLLM needs 16 or 32 rows
  per sub-group, which at head_dim 256 forces O to be split on the dimension across sub-groups with P exchanged
  through SLM (what oneDNN does); whether that is needed was left to a probe. Remaining levers, by projection:
  cooperative 2D prefetch of the next K and current V plus a split barrier per tile (1.1× to 1.3×), the split
  dimension (1.3× to 1.8× beyond that), and larger K messages (1.0× to 1.1×).
- What shipped: 8 rows per work-group first (attention 101 ms, from 117), then `exp2` as well (81 ms). The `exp2`
  form moves the rounding point and failed the narrow flash-against-composed check on `l0` (0.999951245 against
  0.999959889), so it was held back for review and then accepted; it ships as `EXP2=1`. The
  experimental variants live in `tools/probe/pfa_levers_research.cl`

---

## Vision tower kernels

`src/kernels/vision/`, run by `runtime::vision::VisionTower` (`src/runtime/vision/`): the Qwen family's image encoder
(Qwen3.8-27B, Qwen3.8-Flash-Next and Qwen4-35B-A3B ship one design), 27 transformer blocks of width 1152 (16 heads of
72) and a patch merger that turns every four patches into one feature for the text model, as wide as the config's
`vision_config.out_hidden_size`: 2,048 on Qwen4-35B-A3B, 2,560 on Qwen3.8-Flash-Next, 5,120 on Qwen3.8-27B. It runs
once per image, before the prompt's prefill, on card 0 beside the text engine: the server encodes an image on its
request's HTTP thread while other requests keep decoding on the same card. The tower has its own allocations (weights
and scratch) and its own immediate command lists, one for its launches and one for the copies to and from host memory,
with a host wait between them; images are encoded one at a time (the mutex of `cli::VisionSide`,
`src/cli/vision_side.h`). Its linears are `pf_gemm` (the prefill GEMM above) on weights laid out for it
([13-loader.md](13-loader.md), "The vision tower's weights"); the kernels below are everything between the GEMMs. They
are OpenCL C, written for torch's bf16 rounding points, and every one of them also builds and runs on the CPU (PoCL;
`vis_flash_attn` through an emulation of the Intel extensions it uses), which is how they were checked without a card.

### One block

| step | launches | rounds to bf16 |
|---|---|---|
| `vis_ln` (norm1) | one work-group a patch | the LayerNorm output |
| qkv: `pf_gemm`, then `vis_qkv` | GEMM per 2,048-row chunk, one `vis_qkv` | the Linear output (fp32 sum + bias, once); then q and k after the rotation |
| `vis_flash_attn` | one launch a frame | the softmax weights, then the attention output |
| proj: `pf_gemm`, then `vis_epi` residual | per chunk | the Linear output; then the sum with the residual |
| `vis_ln` (norm2) | as above | the LayerNorm output |
| fc1: `pf_gemm`, then `vis_epi` GELU (tanh) | per chunk | the Linear output; then the activation |
| fc2: `pf_gemm`, then `vis_epi` residual | per chunk | the Linear output; then the sum with the residual |

Before block 0 the patches go through the embedding (`pf_gemm`, then `vis_embed_pos`); after block 26 the merger runs
`vis_ln` on every patch, a GEMM on rows of four patches (4,608 wide), `vis_epi` with the exact GELU, a second GEMM
(4,608 to the output width) and `vis_epi` with the bias only. The GEMMs run in chunks of 2,048 rows, so one 1,440 x
900 screenshot (a 56 x 90 patch grid, 5,040 patches, 3 chunks) is 27 launches a block, 740 in all.

The reference is transformers' `Qwen4MoeVisionModel` run in bf16 (what the served model does). In it a Linear's
accumulate is fp32, its bias is added in fp32 and the result is rounded to bf16 once (checked against torch's CPU bf16
`F.linear`: a single rounding matches 99.99% of the outputs, rounding the product first matches 72%), so every `vis_epi`
form starts `h = bf16(C + bias)` from the fp32 sums `pf_gemm` leaves in C. LayerNorm and GELU compute in fp32 from bf16
inputs and round once.

### `vis_ln`

LayerNorm over 1,152 values, bf16 in, bf16 out, affine with bias, eps 1e-6: mean and variance of the fp32 row in two
passes (the variance of x - mean), `rstd = 1 / sqrt(var + eps)` with the build's correctly rounded divide and square
root, `y = (x - mean) * rstd * w + b`, one rounding. One work-group of 128 work-items a row, 9 values each at stride
128, the sums a pairwise tree. It is torch's arithmetic in another summation order, so a result moves by one fp32 ulp at
most, which changes the bf16 word only at a rounding tie.

### `vis_embed_pos`

The patch embedding is a Conv3d with kernel = stride = (2, 16, 16): a Linear of each patch's 1,536 values, run by
`pf_gemm`. The kernel adds the bias and the learned position embedding, a 48 x 48 table resampled bilinearly
(`align_corners=True`) to the image's h x w grid. For a patch it decodes the grid position from its index (the image
processor's order: 2 x 2 merge blocks, the four patches of a block adjacent, the blocks in raster order, the whole frame
repeated for each of t frames), forms each axis's two taps and hat weights in fp32 as transformers'
`get_vision_interpolation_indices_and_weights` does (`src = i * 47 / max(size - 1, 1)`, the product first, then a
correctly rounded divide), multiplies the two axes' weights, sums the four bf16 table rows times their fp32 weights in
fp32 in tap order, rounds that to bf16, and adds it to the conv's bf16 output with a last rounding. No tap or weight
table is built on the host. Grid: one work-group of 128 a patch.

### `vis_qkv`

The qkv Linear's bias (`u = bf16(C + bias)`), then the axial 2D RoPE on q and k, then the store in the order the
attention reads: bf16 `[q, k, v][head][patch][72]`. The RoPE covers the whole head: `inv_freq[j] = 1 / 10000^(2j / 36)`
for j < 18; patch (row, column) gives the 36 angles `row * inv_freq[j]` for the first 18 and `column * inv_freq[j]` for
the next 18, repeated for the second half of the head; `q' = q cos + rotate_half(q) sin` in fp32 (each product rounded
to fp32, then the sum), rounded to bf16. v is only biased and re-laid. Grid: one work-group of 144 a patch (36 rotation
pairs x 4 head phases: each work-item computes the cosine and sine of its pair once and rotates its 4 heads' q and k
with them, so a pair's angle is computed 4 times a patch, once a phase, for the 32 vectors it rotates).

### `vis_epi`

One source, six builds (`EPI`): the epilogues in the table above, Inkling's and d1-Omni-2B's audio downsampler's,
from C `[rows][ldc]` fp32 and a bf16 bias to a bf16 output. `EPI=0` is the bias only (`vis_epi_bias`); `EPI=1` adds into the output in place
(`y = bf16(y + h)`); `EPI=2` is `gelu_pytorch_tanh`, `0.5 h (1 + tanh(0.7978845608 (h + 0.044715 h^3)))`; `EPI=3` is
the exact GELU, `0.5 h (1 + erf(h / sqrt(2)))`, both in fp32 from the bf16 `h`; `EPI=4` is Inkling's layer-scaled
residual, `y = bf16(y + bf16(gamma * h))` (`vis_epi_resid_scaled`, [below](#inklings-vision-tower)); `EPI=5` is the
bias then SiLU, `y = bf16(silu(h))` in fp32 from the bf16 `h` (`vis_epi_bias_silu`: the downsampler's 1x1
convolutions, [below](#d1-omni-2bs-audio-encoder)). GELU(0) = 0 is
used: the MLP's 4,304 columns are padded to 4,320 (a multiple of 32, which `pf_gemm` needs as fc2's K) with zero
weights and a zero bias, so the pad columns come out exact zeros and fc2's zero weight rows see zeros. Grid: one
work-group of 256 a row.

### `vis_attn`

Attention over the patches of one frame, no mask: `softmax(q k^T / sqrt(72)) v` per head, with the running maximum and
sum of an online softmax and fp32 everywhere but the output. Every frame of an image attends to itself only
(transformers' `cu_seqlens` has one segment per frame; an image has t = 1). It uses no sub-group, DPAS or other Intel
feature, so the CPU runs the same source.

- **Work split.** A work-group owns one head and 64 consecutive query patches, one query a work-item, with its q and its
  72-float accumulator in registers (the binary asks for 256 registers a thread and gets them with no spill: `ocloc`
  reports 256 GRF, SIMD16, 18,432 bytes of SLM). The keys and values of the head are read 32 patches at a time: the
  work-group widens the tile (bf16 to fp32) into SLM, then every work-item reads the same K row and V row at the same
  time (a broadcast, one 16-byte load for 4 FMAs). Per tile and query it forms the 32 scores, the tile's maximum, one
  rescale of the accumulator and sum, then 32 `exp2` and 72 FMAs. The scores are scaled by `scale * log2(e)` once, so
  every exponential is `exp2` (the prefill attention's finding above: IGC's `exp` is two `math.exp` and a range split).
- **Rounding.** Scores, weights, sum and accumulator are fp32; the weights are not rounded to bf16 before `P V`
  (torch's flash kernels do round them), and the output `acc / sum` is rounded once. On the same bf16 q, k, v this is
  within 1 bf16 ulp of an fp32 attention on 99.98% bit-equal words; torch's bf16 attention is itself 80-85% bit-equal to
  that fp32 result and up to 4 ulp away from it, which is the noise this kernel does not have.
- **Cost, worked out.** Per (query, key, head): 144 FMAs and one `exp2`. A 5,040-patch image is 16 heads x 5,040^2 x 27
  layers = 11 x 10^9 pairs, 3.2 TFLOP counting an FMA as 2. At the fp32 vector peak of the card (256 EUs x 16 lanes x 2
  x 2.8 GHz = 22.9 TFLOP/s, computed) and 30-50% of it, as a broadcast-operand FMA loop with this much register use
  runs, that is 0.28-0.46 s a screenshot; the cost grows as the square of the patches (8,160 patches: x 2.6; 65,536: x
  169). Measured on the card ([below](#vis_flash_attn)): 11.90 ms a layer at 5,040 patches, 0.32 s an image. It was the
  part of the tower that costs most (about 75-85% of the encode time by the same arithmetic). The tower now launches
  `vis_flash_attn` below; this kernel is still built and is the reference that one is checked against, on the CPU and on
  the card (`tests/runtime/vis_flash_attn_test.cc`).

### `vis_flash_attn`

The same attention on the matrix engine, in the form of `pf_flash_attn`: the same arguments, layout and output as
`vis_attn`, and the kernel `VisionTower` launches (grid `(ceil(frame / 64), 16)` of 64 lanes, one launch a frame;
`kernels::vision::kFlashQueries` is the 64).

- **Work split.** A sub-group (SIMD16) owns 16 query rows of one head (`RB` = 2 blocks of 8); a work-group is 4
  sub-groups on consecutive row blocks of the same head, so they read the same K and V tiles at about the same time and
  those reads hit the L1. Q (2 x 5 DPAS operands) and O (2 x 5 `float8`) stay in registers through the walk of the
  head's keys, 64 a tile. `ocloc` reports 256 GRF, SIMD16 and **no spill** (no `spill_size` entry in the binary).
  Measured with the same source: `KT` = 32 is spill-free too, `RB` = 3 spills 121 registers and `RB` = 4 spills 212, and
  `-DHD=64` is spill-free. A sub-group past the frame's end walks the same keys on zero rows and stores nothing (at most
  3 of them, in a head's last work-group), so none leaves early. One thing the compiler needs telling:
  `__builtin_assume(seg_len > 0)` before the tile loop; without it `ocloc` spills 53 registers for a loop that might run
  zero times.
- **Head size 72 is 4.5 DPAS atoms of 16.** Q, K and V are 2D block surfaces of one head's plane, 144 bytes wide and
  `seg0 + seg_len` rows high, and the hardware reads zero outside a surface: dims 72..79 read zero in all three, and so
  do the keys and queries past the frame's end. That is what keeps garbage out: `vis_qkv` writes only the frame's rows,
  the rows up to `rows_total` are uninitialised memory that can hold NaN, and a NaN must not reach a DPAS even against a
  weight of 0. The fifth atom is a one-block read (`16b_8r16x1c` for Q, `transform_16b_32r16x1c` for V). `S = Q K^T` is
  five DPAS per 16 keys (K read transposed, lane = key); its accumulator (row in the component, key in the lane) is the
  A-operand layout, so P goes into `P V` (one DPAS per key atom and dim atom, V read VNNI-transformed) with no data
  movement. The matrix engine does 80 dims of work for 72 (10% padding).
- **Rounding.** Scores are fp32 sums times `log2(e) / sqrt(72)` (every exponential is `exp2`), keys past the frame are
  -inf; the running maximum and the rescale are fp32; P is rounded to bf16 as the operand of `P V` (as torch's bf16
  attention does; `vis_attn` keeps it fp32), the row sum adds the fp32 P, is kept per lane and reduced once at the end;
  the output is `O / l`, rounded once.
- **Head size.** `HD` is a define (default 72, a multiple of 8): another model's tower with 64-wide heads is one more
  `ocloc` variant of this source (`-DHD=64`), not a copy. Inkling's tower builds it as `vis_flash_attn_hd64`
  ([below](#vis_flash_attn_hd64)).
- **Cost, worked out.** Per (query, key, head): 160 multiply-adds on the matrix engine (80 dims, twice), one `exp2` and
  about ten fp32 vector operations (scale, mask, maximum, subtract, round, sum). A 5,040-patch image is 1.1 x 10^10 of
  them over 16 heads and 27 layers: 3.5 TFLOP on the matrix engine, 19 ms at the 183 TFLOP/s peak; the vector operations
  at the fp32 peak (256 EUs x 16 lanes x 2.8 GHz = 11.5 x 10^12 a second) 10 ms, the `exp2` at a quarter rate 4 ms. Not
  overlapped that is 33 ms, at half the peak 70 ms: 0.03-0.07 s a screenshot against `vis_attn`'s 0.28-0.46 s (4-10
  times less), 0.08-0.18 s at 8,160 patches. Measured on the card (`tests/runtime/vis_flash_attn_test.cc`, one layer's
  attention over 16 heads, host-timed launch to wait, best of 5): 5,040 patches 2.66 ms against `vis_attn`'s 11.90 ms
  (4.5x), so 0.072 s an image over 27 layers against 0.32 s; 8,160 patches 7.56 ms against 30.74 ms (4.1x), 0.20 s
  against 0.83 s.
- On the card it is the algorithm's own rounding: on the test's seeded inputs (q, k of sigma 1.5, scores of sigma
  2.25, a peaked softmax) it is 5-9 bf16 ulps from fp32 attention at the worst element and 0.16-0.28 on average
  (67-84% bit-equal), where the same walk computed in double with the weights rounded to bf16 is 5-11 and 0.22-0.27
  (numpy, the same input distribution): rounding the weights costs that much on peaked softmaxes, and the real
  activations below are milder. The test judges the kernel against that walk.

### How these were checked

- `tools/oracle/qwen4_vision_ref.py` builds each checkpoint's own vision model as the model's code builds its
  `visual` (`AutoModel.from_config(config.vision_config)`: `Qwen3_5VisionModel` for Qwen3.8-27B, `Qwen4ExpVisionModel`
  for Qwen3.8-Flash-Next, `Qwen4MoeVisionModel` for Qwen4-35B-A3B; the same code under three names) and runs it in
  bf16, as `from_pretrained` builds it, and in fp32 on synthetic pictures (a 1,440 x 900 screenshot of 56 x 90 = 5,040
  patches; grids 8 x 12, 12 x 60, 44 x 10) and image files through the checkpoint's image processor. It writes the
  patches, the block-0 input, blocks 0 and 26 and the merged features. The bf16 run's merged features against the fp32
  run's, mean row cosine on 8 x 12 / the screenshot / a 68 x 120 page of digits: Qwen4-35B-A3B 0.997798 / 0.997326 /
  0.996639, Qwen3.8-27B 0.999962 / 0.999753 / 0.999435, Qwen3.8-Flash-Next 0.999841 / 0.997764 / 0.995820 - the
  reference's own rounding noise, and the yardstick for the card's.
- `tools/probe/vision_pocl.py` (a throwaway container with PoCL; the file says how) builds each source with the
  `-D` defines of `src/kernels/vision/CMakeLists.txt` and runs it on the oracle's real activations (block 0's and the
  merger's weights) against transformers' own step. Elements that are not bit-equal are one bf16 ulp apart, almost
  always at a rounding tie:

| kernel | bit-equal (3 grids) | worst, bf16 ulps where \|ref\| >= 1% of max | max abs error / max \|ref\| |
|---|---|---|---|
| `vis_embed_pos` | 99.987-99.993% | 2 | 6.6e-4 |
| `vis_ln` (norm1, merger) | 99.90-99.99% | 1 | 5.9e-4 |
| `vis_qkv` (q, k, v) | 99.999-100% | 1 | 5.1e-4 |
| `vis_attn` against fp32 attention | 99.979-99.987% | 1 | 2.7e-3 |
| `vis_attn` against torch's bf16 attention | 80.1-85.4% | 4 | 5.5e-3 |
| `vis_flash_attn` against fp32 attention | 79.4-81.7% (mean 0.08-0.12 ulp) | 4 | 3.0e-3-6.9e-3 |
| `vis_flash_attn` against torch's bf16 attention | 88.9-94.6% (mean 0.03-0.04 ulp) | 3 | 3.0e-3-3.8e-3 |
| `vis_flash_attn` against `vis_attn` | 79.4-81.7% (mean 0.08-0.12 ulp) | 4 | 3.0e-3-6.9e-3 |
| `vis_epi` bias, residual | 100% | 0 | 0 |
| `vis_epi` GELU tanh | 96.3-97.3% (the rest below 5e-7) | 0 | 4.6e-8 |
| `vis_epi` GELU erf | 99.96-99.99% (the rest below 1.6e-5) | 0 | 2.0e-5 |

- The `vis_flash_attn` rows come from `vision_pocl.py run` with `tools/probe/intel_matrix_emu.h` in front of the source:
  the 2D block reads (zero outside the surface) and the bf16 multiply-add written in plain OpenCL C over PoCL's
  sub-groups, each 2D block call checked against the hardware's rules (64-byte base, width of 64 bytes or more and a
  multiple of 4, pitch a multiple of 16; a call that breaks one prints and poisons its result: none did). Every row of
  q, k, v outside the frame being run holds NaN or infinity, the output starts as a sentinel and nothing outside the
  frame's rows and heads changed. Cases: 8 x 12 (96 patches, all 16 heads), 44 x 10 and 12 x 60 (440 and 720 patches,
  heads 0 and 1: PoCL runs one head of 5,040 patches for hours, so the 56 x 90 grid is left to the card test), and
  those two grids cut into frames of 108, 252, n - 364 and 4 patches (lengths that are no multiple of a tile or a row
  block, frames that start mid-buffer; the reference there is numpy in float64). The ulp columns count the elements at
  least 1% of the largest value of all 16 heads. Bars: 6 ulp against fp32 attention and against `vis_attn`, 4 against
  torch's bf16 attention, 0.25 ulp on average (torch's bf16 attention is itself 2-6 ulp from fp32 on this data).
  This proves the layout, the masking and the logic. It is not the card's bits: the emulation sums in its own order,
  and `ocloc`'s register allocation, the 2D block hardware and the DPAS's summation order are not in it.
- `vision_pocl.py tower` runs the tower's walk end to end on the CPU - the weights as `VisionTower` lays them out, the
  GEMMs in row chunks over padded buffers, the attention output in the norm's buffer - with these kernels and numpy
  sums standing in for `pf_gemm`. Mean row cosine of the merged features from the fp32 run: 0.99958 on the 8 x 12 grid
  (the bf16 oracle: 0.99367) and 0.99868 on 44 x 10 in 256-row chunks (0.99782): the tower matches the reference as
  well as the reference's own bf16 run does. With `vis_flash_attn` in the walk (q, k, v pad rows NaN, as uninitialised
  memory may be): 0.99842 on 8 x 12 (`vis_attn` in the same walk: 0.99958) and 0.99904 on 44 x 10, minimum row cosines
  0.972 and 0.963 (the bf16 oracle's: 0.934 and 0.948): as close to the fp32 run as the bf16 oracle's own run or closer.
- `tests/runtime/qwen4_vision_plan_test.cc` (host only) pins the allocation sizes; `tests/runtime/qwen4_vision_test.cc`
  runs the tower on the card against the oracle's cases with the bars in its header. On a B70, Qwen4-35B-A3B's
  features' mean cosine against the fp32 run is 0.99961 on 8 x 12, 0.99736 on a 56 x 90 screenshot and 0.99673 and
  0.99754 on two 68 x 120 pages of large digits; a second encode is bitwise the first and takes 6.4 ms at 96 patches,
  140 ms at 5,040 and 309 ms at 8,160. Those card runs were held to an earlier form of the reference, which built the
  model in fp32 and cast it to bf16 (rounding the rotary table's inverse frequencies to bf16; its bf16 run's cosines
  were 0.99367, 0.98747, 0.99622 and 0.99717 on the same cases); they have not been repeated against the reference
  above.

---

## Inkling's vision tower

`runtime::vision::InklingTower` (`src/runtime/vision/inkling_tower.{h,cc}`): Inkling 2 Mini's own image encoder
(`inkling2_vision`), 23 pre-norm blocks of width 1,024 (16 heads of 64) with a layer scale after each branch, a class
token, and a projector of two Linears (4,096 to 4,096 to 2,304, the model's text width). It runs on the same five kernel
sources as the Qwen tower above: each is the Qwen source with defines (`src/kernels/vision/CMakeLists.txt`), so the Qwen
binaries are the sources' defaults and unchanged. The plain attention, `vis_attn_hd.cl`, is built only as the reference
the matrix-engine one is checked against. Its linears are `pf_gemm` on the same kind of weight layout
([13-loader.md](13-loader.md), "Inkling's vision tower weights"). The image side, the host's tiling into image tokens
and the number of tokens an image becomes, is `src/vision/inkling_image.h`: a picture is padded to whole 40 x 40 pixel
tiles (no resize), each tile is one image token, so 1,920 x 1,080 is 27 x 48 = 1,296 tokens, 5,184 patches of 20 x 20
pixels (four a tile) and the class token.

What differs from the Qwen tower, and where it lives:

| | Qwen tower | Inkling's | kernel |
|---|---|---|---|
| width, heads, norm | 1,152, 16 x 72, LayerNorm 1e-6 | 1,024, 16 x 64, LayerNorm 1e-5 | `vis_ln_1024`: `vis_ln.cl` with `HIDDEN=1024 EPS=1e-5f` |
| rows | the patches | the class token (row 0), then the patches; the image attends as one segment | host writes row 0; `CLS=1` shifts the patch rows by one |
| position table | 48 x 48, `align_corners=True` | 32 x 32, `align_corners=False` (half-pixel) | `vis_embed_pos_halfpix`: `vis_embed.cl` with `SIDE=32 HALF_PIXEL=1 CLS=1` |
| patch embed | Conv3d (2, 16, 16), bias | a Linear of 20 x 20 x 3 = 1,200 values, no bias | the zero bias vector; K padded to 1,216 |
| RoPE | `rotate_half`, row angles first | interleaved pairs `(-x[2j+1], x[2j])`, column angles first, positions 1-based (the class token is at 0, 0) | `vis_qkv_pairs`: `vis_qkv.cl` with `PAIRWISE=1 CLS=1 HD=64` |
| attention | `vis_flash_attn`, head size 72 | head size 64, one segment of 1 + patches rows | `vis_flash_attn_hd64`: `vis_flash_attn.cl` with `HD=64` (`vis_attn_hd64`, `vis_attn_hd.cl` with `HD=64`, is its reference) |
| residual | `y + h` | layer-scaled: `y + bf16(gamma * h)` | `vis_epi_resid_scaled`: `vis_epi.cl` with `EPI=4` (one more argument, `gamma`) |
| MLP activation | `gelu_pytorch_tanh`, 4,304 wide | exact GELU, 4,096 wide | `vis_epi_gelu_erf` (the Qwen merger's) |
| after the blocks | LayerNorm, then the merger | nothing: the patch rows go to the projector as they are | the projector's GEMM reads rows 1 .. n of the residual stream, four patches a row |
| output | merger Linear + bias | two Linears, no bias | `vis_epi_gelu_erf`, `vis_epi_bias` on a zero bias |

One block is the Qwen block's table with those substitutions: `vis_ln_1024` (ln_1), the qkv GEMM and `vis_qkv_pairs`,
one `vis_flash_attn_hd64` launch for the whole image, the out_proj GEMM and `vis_epi_resid_scaled`, `vis_ln_1024`
(ln_2), the c_fc GEMM and `vis_epi_gelu_erf`, the c_proj GEMM and `vis_epi_resid_scaled`. Before block 0 the patch embed
GEMM (its input staged with each 1,200-value row padded to 1,216) and `vis_embed_pos_halfpix` fill rows 1 .. n, the host
puts `bf16(class_embedding + cls_position_embedding)` in row 0 (all of this in the norm output's buffer), and
`vis_ln_1024` (`ln_pre`) normalises the n + 1 rows into the residual stream. Rounding is the Qwen tower's: a Linear's
output is `bf16(C + bias)` from the fp32 sums, a layer-scaled branch is rounded once more (`bf16(gamma * h)`, torch's
bf16 product) before it is added to the residual, and the LayerNorm and GELU round once. A 1,920 x 1,080 image is 5,185
rows, 3 GEMM chunks, 27 launches a block.

### `vis_attn_hd64`

The attention of `vis_attn` for a head of 64: the same algorithm line for line (one work-group a head and 64 queries, K
and V tiles of 32 rows through SLM, online softmax with `exp2`, fp32 everywhere but the output), with the head size and
head count as defines (`vis_attn_hd.cl`, `HD=64`; 16 heads). `vis_attn.cl` keeps its own constants (72, 16) and its own
binary; neither is launched by a tower: `vis_attn` and `vis_attn_hd64` are the references the tests and the CPU probes
compare `vis_flash_attn` and `vis_flash_attn_hd64` with. With 64 the work-item holds 64 + 64 floats and the 256-register
build leaves headroom. The segment is the whole image and its class token: `seg0 = 0`, `seg_len = 1 + patches`.

Worked-out cost (measured below: 8.75 ms a layer at 5,185 rows, 0.20 s an image): per (query, key, head) 128 FMAs and one
`exp2`; a 5,185-row image is 16 heads x 5,185^2 x 23 layers = 9.9 x 10^9 pairs, 2.5 TFLOP counting an FMA as 2, which at
30-50% of the fp32 vector peak (22.9 TFLOP/s) is 0.22-0.37 s; it grows with the square of the rows (10,485 rows, the
default limit's largest image: x 4.1).

### `vis_flash_attn_hd64`

`vis_flash_attn` ([above](#vis_flash_attn)) built with `-DHD=64`: one more `ocloc` variant of the same source, not a
copy, and the kernel `InklingTower` launches in place of `vis_attn_hd64`, with the same arguments and layout (`qkv` bf16
`[3][16][rows_cap][64]`, `out` bf16 `[rows_cap][1,024]`, `seg0 = 0`, `seg_len = 1 + patches`, `scale_log2`) and the same
grid, `(ceil(seq / 64), 16)` work-groups of 64 (`kernels::vision::kFlashQueries`): the whole image and its class token
are one segment, so a layer is one launch.

What the surfaces need, checked against `InklingTower`'s buffers:

- **Width and pitch.** A head's row is 64 bf16 = 128 bytes, the surface's width and its pitch: four whole dim atoms of
  16 and no half atom (the 72 build's single-block tail read is an empty loop here). Q is two 32-column reads, K four
  8-dword transposed reads, V four 16-column VNNI reads, all inside the 128 bytes and above the hardware's 64-byte
  minimum width.
- **Base alignment.** Head `h`'s Q plane starts `h x rows_cap x 128` bytes into the `qkv` buffer, K's at plane `16 + h`
  and V's at `32 + h`. `rows_cap` is `pad256(max_patches + 1)`, so every plane offset is a multiple of 32,768 bytes, and
  the buffer itself starts at a multiple of 256 bytes in the scratch: 64-byte aligned.
- **Height.** `seg0 + seg_len = seq`: the surface ends with the last patch row, the hardware reads zero past it, and the
  rows from `seq` to `rows_cap` (never written by `vis_qkv_pairs`: uninitialised memory that may hold NaN) are never
  read. A sub-group wholly past `seq` walks the same keys on zero rows and stores nothing (at most 3 of them, in a
  head's last work-group). `seq` is `4k + 1` (the class token and a multiple of four patches), so the last 64-row group
  is never full.
- **Heads.** 16, as the Qwen tower: the kernel's `HEADS` is `InklingDesc`'s `heads`, and the tower refuses any other
  description.
- **Spills.** `ocloc` (`bmg-g31`, 256 registers, SIMD16) reports no spill for the build: no `spill_size` in the binary
  and no recompile warning. Control, the same source with `-DRB=3`: a warning "spilled around 104" and `spill_size:
  6656`, so the check does see a spill. HD = 64 needs 4 dim atoms of Q and O where HD = 72 needs 5, so it has room.

Worked-out cost: the 9.9 x 10^9 pairs of a 5,185-row image, 256 matrix-engine FLOP a pair (four dim atoms, twice, an
FMA as 2): 2.5 TFLOP, 14 ms at the 183 TFLOP/s peak; about ten fp32 vector operations a pair at 11.5 x 10^12 a second,
9 ms; the `exp2` at a quarter rate, 3 ms. Not overlapped 26 ms, at half the peak about 50 ms. Measured on the card
(`tests/runtime/vis_flash_attn_test.cc`, one layer, best of 5): 2.02 ms against `vis_attn_hd64`'s 8.75 ms at 5,185 rows
(4.3x), 46 ms an image over 23 layers against 0.20 s.

### How this was checked

- `tools/oracle/inkling2_vision_ref.py` runs transformers' `Inkling2VisionModel` on five cases (synthetic pictures of
  130 x 70, 400 x 80, 80 x 360, 400 x 320 and 1,920 x 1,080 pixels through the checkpoint's image processor: 8, 20, 18,
  80 and 1,296 tokens) in bf16 (the rotary table stays fp32, as in a model loaded in bf16) and in fp32, and writes the
  patches, the block-0 input, blocks 0 and 22 and the projected features. The bf16 run's mean row cosine to the fp32
  run: 0.99985, 0.99911, 0.99972, 0.99934 and 0.99781 (1,920 x 1,080; minimum row 0.928): the yardstick for the card's.
- `tools/probe/inkling_vision_pocl.py run` builds each source with the `-D` defines of
  `src/kernels/vision/CMakeLists.txt` on PoCL and runs it on the oracle's real activations (block 0's and the
  projector's weights) against transformers' own step, as `vision_pocl.py` does for the Qwen tower. Elements that are
  not bit-equal are one bf16 ulp apart (attention: up to 3 against torch's bf16 attention), almost always at a rounding
  tie. Three grids (8, 20, 18 tokens; `vis_attn_hd64` is the attention row, `vis_flash_attn_hd64` has its own rows
  below):

| kernel | bit-equal | worst, bf16 ulps where \|ref\| >= 1% of max | max abs error / max \|ref\| |
|---|---|---|---|
| `vis_embed_pos_halfpix` (two chunks, the second mid-image) | 99.994-99.997% | 1 | 1.4e-4 |
| `vis_ln_1024` (ln_pre, ln_1) | 99.988-99.997% | 1 | 9.6e-5 |
| `vis_qkv_pairs` (q, k, v; two chunks, class row first) | 99.998-100% | 1 | 1.6e-4 |
| `vis_attn_hd64` against fp32 attention | 99.987-99.991% | 1 | 3.7e-4 |
| `vis_attn_hd64` against torch's bf16 attention | 94.4-94.6% | 3 | 6.0e-3 |
| `vis_epi_resid_scaled` (out_proj, c_proj) | 100% | 0 | 0 |
| `vis_epi_gelu_erf` (c_fc; proj_in) | 99.85%; 100% | 0 | 1.5e-6 |
| `vis_epi_bias` (proj_out) | 100% | 0 | 0 |

  The Qwen tower's kernels were re-run after the sources took defines (`vision_pocl.py run`, two grids): the same
  figures as before.
- `vis_flash_attn_hd64` runs in the same probe with `tools/probe/intel_matrix_emu.h` in front of its source (the 2D
  block reads and the bf16 multiply-add on PoCL's sub-groups, every 2D block call checked against the hardware's rules:
  none was broken), beside `vis_attn_hd64` on the same q, k, v. The rows of q, k, v from `seq` to `rows_cap` hold NaN or
  infinity, as the tower's unwritten rows may, and the output's rows from `seq` on start as a sentinel that must stay
  untouched (it did). Four grids: 8, 18, 20 and 80 tokens, so 33, 73, 81 and 321 rows (`seq = 4k + 1`, none a multiple
  of 64; 73 and 81 leave a second work-group of 9 and 17 rows). Bars as for the Qwen tower's: 6 ulp against the fp32
  attention and against `vis_attn_hd64`, 4 against torch's bf16 attention, 0.25 ulp on average:

| kernel | bit-equal (4 grids) | worst, bf16 ulps where \|ref\| >= 1% of max | mean ulp | max abs error / max \|ref\| |
|---|---|---|---|---|
| `vis_flash_attn_hd64` against fp32 attention | 94.6-95.1% | 3 | 0.028-0.032 | 5.9e-3-6.1e-3 |
| `vis_flash_attn_hd64` against torch's bf16 attention | 98.5-99.1% | 4 | 0.007-0.009 | 5.9e-3-6.1e-3 |
| `vis_flash_attn_hd64` against `vis_attn_hd64` | 94.6-95.1% | 3 | 0.028-0.032 | 5.9e-3-6.1e-3 |

  The elements that differ are the bf16 rounding of the softmax weights, as in the Qwen tower. This proves the layout,
  the masking and the logic, not the card's bits: the emulation sums in its own order, and `ocloc`'s register
  allocation, the 2D block hardware and the DPAS's summation order are not in it.
- `inkling_vision_pocl.py tower` runs `InklingTower`'s walk end to end on the CPU - the weights as the tower lays them
  out (q, k, v stacked, K padded to 1,216), the class row, the GEMMs in row chunks, the projector reading from row 1 -
  with these kernels and numpy sums standing in for `pf_gemm`. Mean row cosine of the projected features from the fp32
  run, ours (the bf16 oracle's): 0.99980 (0.99985) on the 8-token grid, 0.99965 (0.99911) on 20 tokens, 0.99982
  (0.99972) on 18, 0.99892 (0.99934) on 80 tokens (321 rows, two 256-row chunks: bit-identical to one chunk). The error
  of a row is heavy-tailed: in the final hidden rows of that last grid one row is 0.885 from the fp32 run in ours and
  0.983 in the oracle's, a third of the gap of the mean over the rows (1.0e-3 in ours, 7.9e-4 in the oracle's); without
  it ours is 6.4e-4 and the oracle's 7.4e-4. So the card test's bar on the mean is twice the oracle's own gap (plus
  1e-4), and the minimum row is printed, not gated.
- The same walk with `vis_flash_attn_hd64` launched (the tower's default now; `tower --attn vis_attn_hd64` walks the
  plain one, and the figures above are its), through the emulation, the q, k, v rows from `seq` to `rows_cap` NaN as in
  the tower. Mean row cosine of the projected features from the fp32 run, ours with `vis_flash_attn_hd64` (with
  `vis_attn_hd64`; the bf16 oracle's): 0.99974 (0.99980; 0.99985) on the 8-token grid, 0.99967 (0.99982; 0.99972) on 18
  tokens, 0.99907 (0.99892; 0.99934) on 80 tokens, minimum row 0.9993, 0.9992 and 0.976 (0.9996, 0.9996 and 0.957; the
  oracle's 0.9998, 0.9989 and 0.989). The mean is within 1.5e-4 of the plain attention's on every grid (below it on two,
  above it on 80 tokens) and inside the card test's bar (twice the oracle's own gap plus 1e-4) on each: the
  matrix-engine attention rounds the softmax weights to bf16 as the oracle's torch attention does.
- `tests/runtime/inkling_vision_plan_test.cc` (host only) pins the allocation sizes and
  `cli::InklingVisionSide::planned_bytes`; `tests/runtime/inkling_vision_test.cc` runs the tower on the card against the
  oracle's cases with the bars in its header. On a B70 the features' mean cosine against the fp32 run is 0.99982 on the
  8-token grid (the bf16 oracle's: 0.99985) and 0.99938-0.99976 on three 78-token pages of digits (0.99929-0.99976); a
  second encode is bitwise the first and takes 4.0 ms at 8 tokens and 5.0-8.4 ms at 78.

---

## Kernels of the other models

The Qwen3.8 decode and prefill kernels above are shared wherever another model has the same layer type: other models
reuse `prep`, `gemv_bf16`, `argmax` and the attention structure with different widths, named by suffix
(`_D<hidden>`, `_GK<k>V<v>` for GDN head counts, `_Q<q>KV<kv>` for attention heads). Each model's own kernels live
in a directory or file of `src/kernels/` and are described in their source headers:

| where | what |
|---|---|
| `moe.cl`, `prefill/pf_moe*.cl` | the mixture-of-experts block for one decode step (route, gate‖up, down) and its prefill GEMMs |
| `kolibri/` | Kolibri-1: sliding-window and full attention, experts |
| `qwen4exp/` | Qwen3.8-Flash-Next and Qwen4-35B-A3B: the block-selection attention, experts, hyper-connections, per-layer embeddings, multi-token head (below) |
| `inkling2/` | Inkling 2 Mini: the FP32 residual and depth mix, the rows into the attention cache, the int8 prompt linears, the drafter's inputs |
| `dflash/` | the DFlash 2 and DSpine drafters: their attention over the context ring, the candidate lists and the selector walk; DSpine's code bridge (`ds_bridge.cl`) and serial refinement walk (`df_select.cl`'s `DSPINE` build), and its 16-row draft attention, which on one card runs both 8-row blocks of a KV head in one work-group (`RB2`); `df_candidate.cl` also gives every model's sampled rows their top 64 (or 128) candidates |
| `lfm3/`, `kolibri/`'s LFM3 forms | d1-Omni-2B's one pass: the short convolution (`lfm3_conv.cl`), the attention prep and flash attention under d1's question mask and the 256-key window, and with W8A8 the norm that writes the next linear's rows rotated and quantised (`pf_norm_fused.cl`'s `KOL_NORM`, with the block's closing norm in one launch: `pf_sandwich_norm_quant`); its audio encoder's builds ([below](#d1-omni-2bs-audio-encoder)) |
| `tp.cl`, `prefill/pf_tp.cl`, `tp_mail.h` | tensor parallel: the all-reduce after each row-parallel linear by P2P writes, and one card's half of the argmax. `tp_mail.h` is the mailbox form, a flag in every word: Inkling's all-reduce in one launch (`tp_mail`) and the MoE crossing inside `q4_moe_finish_mail` |
| `noop.cl`, `ctrl_read.cl`, `bw_sum.cl` | measurement helpers: per-launch fixed cost, a control-block read, a read-only bandwidth probe |

### d1-Omni-2B's audio encoder

`runtime::lfm3::AudioEncoder` (`src/runtime/lfm3/audio_encoder.h`) encodes one clip's log-mel features into the rows the
prompt pass writes over the clip's `<|audio|>` run, bf16 under both prompt backends. Its linears are `pf_gemm` (the
prompt pass's GEMM, `pf_gemm_small` up to 2^20 outputs, as the pass's linears); the rest are new builds of shared sources and one new source, each
bitwise its host twin in `lfm3_kernels_test` (timed by its `--bench-audio`):

| step | kernel and build | launches |
|---|---|---|
| downsampler: conv_in, conv_mid, conv_end (3x3, stride 2, over mel and time) | `lfm3/lfm3_audio_conv.cl` (new): `lfm3_audio_conv_in_C256` (one input channel to 256, bias, SiLU) and `lfm3_audio_conv_dw_C256` (depthwise, bias); products in fp32 with the mel tap outer and the time tap inner, no fused multiply-add, one bf16 rounding | 3 a chunk of 256 output rows |
| downsampler: lin_mid, lin_end (1x1), lin_out (4096 -> 768) | `pf_gemm`, then `vis_epi_bias_silu` (lin_mid, lin_end) or `vis_epi_bias` (lin_out) | 6 a chunk |
| residual and norm before each mixer and MLP | `pf_res_fold_K768_SP0_G3` / `_SP1_G3` and `lfm3_audio_norm_M7680_K768_G3_W3` (`kol_norm_finish` at 768) | 4 a layer |
| conv layer: in_proj, short conv, out_proj | `pf_gemm`, `lfm3_short_conv_D768_T3` (`lfm3_conv.cl` with `TAPS` 3: the define is new, its default 7 the text model's), `pf_gemm` | 3 |
| attention layer: q‖k‖v, prep, attention, o_proj | `pf_gemm`, `lfm3_audio_attn_prep_M7680_N1536_Q8KV4` (`kol_prep.cl`'s `LFM2` form: head 96, the per-head norms, RoPE over the whole head with torch's three bf16 roundings, no gate), `lfm3_audio_flash_attn_Q8KV4_W32_QL` (`kol_pf_attn.cl`'s `LFM2` form: head 96, a causal window of 32 keys, no gate), `pf_gemm` | 4 |
| MLP | gate‖up `pf_gemm` with its SiLU epilogue, down `pf_gemm` | 2 |
| projector | `lfm3_audio_ln_D768` (`vis_ln` at 768, eps 1e-5), `pf_gemm` + `vis_epi_gelu_erf`, `pf_gemm` + `vis_epi_bias` | 5 |

The downsampler runs in chunks of 256 output rows (2,048 frames); a chunk's input carries the 7 frames of halo its
first row reads, and the convolution pads only at the clip's ends, so a chunk's bytes are the whole clip's. A 10 s clip
is 176 launches, a 600 s clip 437. The convolution, short-convolution and window builds round with the hardware bf16
convert, as the text model's builds do; the SiLU epilogue and the attention prep round with `bf16.h`. The time of each
group against its floor is in the budget tables, made with `tools/probe/step_budget.py --prompt --model d1-omni-2b
--audio`

### Flash-Next and Qwen4-35B-A3B (`qwen4exp/`)

Qwen3.8-Flash-Next and Qwen4-35B-A3B share one kernel family: a residual of 4 hyper-connection streams, GatedDeltaNet
layers beside sparse-attention (QSA) layers, an expert MLP with a shared expert, per-layer n-gram embeddings and an
MTP head. The sources are named `q4_*`; every shape that differs between the two models (hidden width, heads, expert
count and width, the K splits of the expert kernels) is a define in the binary's name, so Flash-Next's names are
unchanged. Qwen4-35B-A3B has 256 experts of width 512 and 16 query heads on 2 key-value heads; Flash-Next has 512
experts of width 640 and 24 on 2. The GatedDeltaNet layers run the Qwen3.8 kernels (`gdn_step`, `pf_gdn_*`).

| source | what it does |
|---|---|
| `q4_hc.cl` | the hyper-connections: a gated residual is a combine + grouped norm, a down GEMV and an up-mix. The mixers run in int8. The down (`q4_hc_down_i8`) sums each group of 32 terms on the bf16 matrix engine at every row count (`DN_DPAS`), so a row comes out the same whichever list computes it; the up-mix stays a scalar chain in decode, and the prompt pass does it on the matrix engine |
| `q4_qsa.cl` | the sparse-attention indexer (int4 x int4 on DPAS after a 128-point Hadamard): the query prep and compressed keys, the block scores, and the select of the top 512 blocks plus the open block |
| `q4_qsa_attn.cl` | decode attention over the selected position list: waves of 16 positions, a fixed-order online softmax, slices merged ascending. Over the int8 cache, Qwen4-35B-A3B's lists put the two dots on the bf16 matrix engine (`_KV8_DP`) at every row count; a `tp` card with one KV head (Flash-Next) holds each wave's cache rows and scales in registers at 2 to 8 rows (`QSA_KV8_REG`), bitwise the per-wave form |
| `q4_pf_attn.cl` | the prompt pass's attention for rows past the dense range, each row over its own selection |
| `q4_moe.cl`, `q4_moe_union.cl` | the softmax route (exact ties to the lower id) and the shared-expert block; the union form reads each distinct expert once for every verify row that chose it, bitwise the per-row form. Under `tp`, `q4_moe_finish_mail` combines the card's experts and crosses the row to the other card through the mailbox in one launch |
| `q4_pf_moe.cl` | the routed experts over a prompt chunk: sort, gather, dequantise, combine around the grouped GEMMs of `prefill/pf_moe_gemm.cl` |
| `q4_ple.cl`, `q4_pf_ple.cl` | the n-gram embedding: the gather from the int8 table in host memory by a device-computed index, and the block with its conv ring |
| `q4_mtp.cl` | the MTP head's fusion of the embedding and the hidden state |
| `q4_expert_check.cl` | the load check of the expert blocks on the cards and in pinned host memory |

The select has two forms. Rows with few blocks use one work-group's radix select. Deep in the cache the select runs in
two launches (`q4_qsa_cand`, `q4_qsa_select_cand`): each of 16 slices keeps its top 513 blocks, and the second launch
selects over the candidates. Decode and verify rows take it, and so do prompt-pass chunks of at most 64 rows. A 16-row
chunk's score and select a layer went from 832 to 193 us at 512k positions; a 256-row chunk keeps the plain select
(691 against 878 us at 128k). The prompt pass's plain select uses 256 lanes a row, 0.31-0.40x the decode form's time
for an 8192-row chunk 8-32k deep.

The verify lists (2 to 8 rows, and the 16-row list that several requests share under DFlash 2) bind the union MoE and the
row-list attention; the 5..8-row forms of both were rebuilt without private arrays, which removed their register
spills. Tensor-parallel cards bind the same kernels at the half widths (12 query heads on 1 key-value head, the
experts at half width); each card keeps its experts' partials and `q4_moe_finish_mail` crosses only the combined row.

The hyper-connection down moved to the matrix engine's bf16 form at every row count, not only at 8 rows. The int8
weights and the bf16 activations convert exactly, so only the order of the fp32 sums inside each group of 32 changes.
At 8 rows the Qwen4-35B-A3B down went from 11.2 to 7.2 µs and the 8-row verify got 2 % cheaper; at one row 6.0 to
5.7 µs. A first form on the matrix engine at 8 rows only was taken back: the tests require a verify row to be the same
bits in every list (the plain step, the 2- to 4-, 5- to 8- and 16-row lists, the lists across requests), and rows
from the two forms differed in the last bits.
