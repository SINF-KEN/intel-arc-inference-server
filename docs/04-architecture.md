# Architecture

This document describes how the engine is put together: the toolchain, how the two cards are used, how
speculative decoding fits in, and the two execution paths, decode (writing the answer, one token per step) and
prefill (reading the prompt). It is for anyone who wants to read or change the engine's code.

In one sentence: every decode token replays a Level Zero command list that was captured once, and the prompt runs as
a Level Zero walk over our own OpenCL C kernels.

## Language and toolchain

Everything is C++26, built with GCC 16 (`g++-16.2`) and CMake. C++26's static reflection (`-freflection`) does
three jobs: it maps Kolibri's and Flash-Next's `config.json` onto their descriptors (`src/common/json_reflect.h`),
maps the server's OpenAI requests, responses and stream chunks onto structs (`src/server/json_struct.h`), and turns
each binary's flags into one struct that generates its parser and `--help` (`src/cli/flags.h`). The engine build
uses no SYCL and no `icpx`

Level Zero, Intel's low-level GPU runtime, is the only runtime. Device kernels are OpenCL C, compiled offline with
`ocloc` to device binaries and loaded with `zeModuleCreate`

Python appears in one place, `tools/`, for offline weight conversion, the CPU oracle (a reference forward pass on
the CPU) and benchmark glue. It is never on the serving path: Python is part of the overhead this engine exists to
remove.

The engine runs on Linux only, with no Windows or macOS runtime and no portability shims.

The server never downloads models. `hf download <repo>` puts a model in the standard Hugging Face cache; the
loader resolves a repo id against that cache (`refs/main` to a snapshot) or takes an absolute snapshot path. A
missing snapshot is an error naming the path, not a fetch.

## Why the decode step is the whole design

At batch 1 this card is host-bound before it is kernel-bound: the GPU waits for the CPU to hand it work. The vLLM
work that preceded this project gave three independent signs of that:

- Two entirely different kernel paths, MXFP4 and GPTQ-int4, landed within 1% of each other, 72.65 against
  73.31 t/s. If the kernels were the limit they would not agree that closely.
- Turning XPU graphs off cost about 3x: the same 27B model measured 10.55 t/s without graphs and 31.5 with them.
- Measured MBU (memory bandwidth utilisation, the share of the card's bandwidth actually used) sat at 50-63% on
  those models. The card was idle, waiting for work.

So the first goal was not a faster GEMM. It was a decode step that does no host work per token. 99.7% of a
decode step runs inside the GPU fence, and the host spends 97 us per token. What remains is kernel
efficiency, which is a different problem ([05-perf-model.md](05-perf-model.md)).

## More than one model

The layout in this document is Qwen3.8's. Qwen3.8 is the focus model, used for agentic coding. Every other family
has its own engine and descriptor built on the same foundations: Level Zero command lists, our own OpenCL C
kernels, the loader and the server. The engine picks the model from the checkpoint's `config.json`

| model | what is different about it |
|---|---|
| Qwen3.8-Flash-Next | a mixture of experts (MoE: a router picks a few expert networks for each token), served whole on two cards, with part of its routed experts kept in host memory (the expert tier) |
| Qwen4-35B-A3B | the Flash-Next design (`qwen4_exp` engine) at a smaller width: 30 gated delta-net layers and 10 sparse-attention layers (QSA, whose indexer picks the blocks of the KV cache each query reads), a 256-expert MoE (8 a token, width 512), a residual of 4 hyper-connection streams with int8 mixers, a per-layer embedding table (PLE), an MTP head and a DFlash 2 drafter. Its experts and dense weights fit one card (its n-gram table is read from the model's drive); the context is 262,144 tokens in bf16 and 524,288 with the int8 KV cache on one card, up to 1,048,576 on two |
| Inkling 2 Mini | a looped MoE with its own engine: 24 layers run as 48 visits (layers 6-17 three times), 20 sliding-window layers and 4 full-attention layers, 128 experts (8 a token) read in the release's own NVFP4 / MXFP8 codes; its trained context is 1,048,576 tokens |
| Kolibri-1 | MoE with sliding-window attention layers; supported by the code but not tuned |
| d1-Omni-2B | LiquidAI's LFM3 text model (24 layers: short convolutions, full attention and sliding-window attention of 256 keys): no decode, one prompt pass a request on one card, read at the rows the client asks for (`POST /v1/d1/slots`); bf16, or W8A8 with `--prefill-backend l0-int8` |

Per-model status and commands are in [17-running-models.md](17-running-models.md).

### Run modes

`b70-serve --parallel` picks how the cards are used. The default, `auto`, chooses by model and load:

- Qwen3.8 on two cards runs `tp` for one request at a time, as long as the context is left at `auto` and nothing
  in the request selects DFlash or the `l0-int8` prefill backend. It runs `replica`
  when `--max-num-seqs` is above 1.
- Any other model, or Qwen3.8 outside those conditions, runs on one card when the model and the asked context fit
  it, and otherwise as `tp`. Qwen3.8-Flash-Next and Qwen4-35B-A3B run `tp` on two cards, and `replica-tp` on four
  cards with several requests; Qwen3.8-Flash-Next runs on two cards only, and one visible card refuses it.

The modes:

- One card (`--parallel 1`): the whole engine on one card.
- `tp`, tensor parallel (Qwen3.8, Qwen3.8-Flash-Next, Qwen4-35B-A3B, Inkling 2 Mini): every layer is split over both
  cards, with half the attention heads and half the MLP (or half of every expert) on each. After each split layer the
  cards add their halves by writing straight into each other's memory over PCIe (peer-to-peer, P2P). This is the
  fastest way to serve one request, at the full context. With `--max-num-seqs` above 1 one model copy serves up to 8
  requests (4 beside a DFlash drafter) on one KV cache split over both cards.
- `replica` (Qwen3.8, Qwen4-35B-A3B, Inkling 2 Mini): a complete copy of the model on each card, one engine per card,
  with requests spread over the cards. This is the choice for 2 to 8 requests at once.

Speed numbers per mode are in the [README](../README.md#performance) and [17-running-models.md](17-running-models.md).

### Several requests at once: `--max-num-seqs`

`--max-num-seqs N` (vLLM's name for it) sets how many requests run at once, and the context length follows from
it. The default, 1, is one request at the largest context that fits. With N above 1 (Qwen3.8) a card holds N
sequences - each its own delta-net state, conv ring, control blocks and captured lists - and one pool of KV pages
of 2,048 positions that they share (`src/runtime/kv_pool.h`; the `qwen4_exp` and Inkling engines keep their own pool
code). On Qwen3.8 a sequence holds that one delta-net state with either proposer, on one card and `tp`: a verify list
keeps its rows' delta-net inputs pending, and the next list replays the accepted ones into the state before its own
rows, so no speculative copies of the state are kept. The planner gives the pool what the N sequences' fixed
state leaves on the card; any one request may grow to all of it, up to the trained context or `--max-len`. Each
sequence reads its KV through a page table; the attention kernels look a page up once per 2,048 keys, the same
kernels as one request's (within 1 % of the contiguous layout to 32k, 1.06 % at 131k). The host hands a sequence its
pages before a step writes them and takes them back, zeroing only the rows that were written, when it ends or is
evicted. One card takes up to 4 sequences; two cards run `replica`, a pool per card, up to 8. `tp` takes up to 8 (Qwen3.8,
one model copy and one pool split by heads over both cards, about twice `replica`'s KV room, while `replica` stays
the default for N above 1). For
Qwen4-35B-A3B up to 8 requests run on one card and 16 on `tp` (Qwen3.8-Flash-Next 2 to 16, on `tp` only), each with its own
state for the whole context and its own thread (a prompt holds the other requests back while it is read); `replica` runs up to
16 of Qwen4-35B-A3B. Inkling 2 Mini runs up to 4 on one card, 8 under `replica`, and 8 under `tp` (4 beside its DFlash 2
drafter).
`--parallel replica` on its own means N = 2, one request a card.

The scheduler admits a request when a sequence is free and the pool covers its prompt plus a page; it does not
reserve `max_tokens` (agent clients ask for the whole context). Idle sessions are the swap space: a conversation
that has finished keeps its pages until a new request needs them, then the one idle longest leaves the card, its
prefix cache entries held until its next turn restores them. A running request that finds no page left finishes
with `length`. Requests that start the same way share the pages of that start, read-only; the first write into a
shared page gives the writer a private copy. Nothing running is ever preempted. The same holds beside the DFlash
drafter, whose sessions are a fixed size whatever a request's length.

On the `qwen4_exp` engine (Qwen3.8-Flash-Next, Qwen4-35B-A3B) the pool grows into the expert cache before a
running request pauses or ends for want of a page. Its K / V, scales and indexer keys are address ranges reserved at
the pool's ceiling (Level Zero virtual memory, `src/l0/virtual_memory.h`); the first pages are mapped from the start,
and the rest come in segments of 16 pages, each one physical object per tensor slice (`src/runtime/kv_elastic.h`).
At rest a segment is mapped into an arena where the expert tier copies the next-ranked host experts into it, so
decode and the prompt pass read them as residents. Borrowing points those experts' table rows back at their host
copies, unmaps the segment from the arena and maps the same memory onto the pool's next pages, zeroed. Giving it back
reverses that once no request holds its pages, and copies the experts in again on the copy engine while decode runs;
their table rows move to the copies only once the copy has landed. Nothing moves in the attention kernels: a page keeps its address. The
planner takes the segments out of the expert cache before it places the residents and the read-ahead buffers, keeps
the cache's floor (the read ahead's two buffers of one layer's experts, or every expert where all of them fit), and
stops at every request's KV at the cap. Inkling 2 Mini keeps every expert resident and Qwen3.8 is dense: neither has
an expert cache to grow into.

### How the two cards stay in step under tensor parallel

Tensor parallel has no host in the loop. Each card runs its half of a layer and needs the other card's half before
it can go on. The cards hand these partial results to each other through a landing buffer that lives in the
reader's memory and that the other card writes into over P2P. The protocol (`src/runtime/tp_protocol.h`, device
side `src/kernels/tp.cl`) has three parts for each piece of data:

1. The data. The sender writes its partial result into the landing buffer.
2. The stamp. The sender then writes the number of this call into a trailer. The stamp fills a whole 64-byte line
   (the unit in which the card's memory is written) with 16 identical words.
3. The flag. Last, after a release fence, the sender writes the same call number into a flag on a separate page.

The reader spins on the flag until it shows the call number it expects, then reads the stamp. Only the lane that
polled the flag issues the acquire fence; the other lanes read the landing with system-scope loads after the
work-group's barrier. A fence in every lane cost a 16-row crossing 15 of its 29 µs. If the stamp does not
match, the flag arrived before its data, and the reader reports a stale read instead of using old data. If the flag
never arrives within a bound, it reports a timeout. The first failure is recorded once and later waits skip their
spin, so a lost peer costs one bound and not one per layer.

The stamp fills a whole line because every 64-byte line of the landing buffer must have exactly one writer, and the
data is written as whole lines too. When sixteen 4-byte stamps shared one line, each written by a separate store, a
stamp could reach the reader after its flag: the reader saw the flag of call n with the stamp of call n - 2, and one
to three requests in a few dozen failed. With one stamp per line the failures went to zero.

A row normally has its own stamp and flag for each of the 20 chunks of the hidden size. The 16- and 32-row lists'
crossings (the bf16 wire, and the drafter's fp32 sums) send one stamp line and one flag a chunk for all the rows
instead (`TP_CHUNK_FLAG`): the same words in the same order, so the same bits, and a 16-row crossing's 320 small
writes and 320 fences become 20 each.

The MoE models and Inkling 2 Mini use a second, lighter form: the mailbox (`src/kernels/tp_mail.h`). Every word
carries its own flag. The sender stores each fp32 value with its bits inverted, so a zero word means "empty", straight
into the other card's box with plain stores. The reader polls its own box word by word, takes each value as it
arrives and writes zero back. There is no trailer, flag page, call number or fence. With nothing to wait on but the
words themselves, the crossing fits inside the kernel that needs it:

- On Qwen4-35B-A3B and Qwen3.8-Flash-Next under `tp`, one launch (`q4_moe_finish_mail`) combines the card's experts,
  stores the row into the other card's box, reads the other card's row out of its own, adds the two (card 0's first)
  and rounds the result. Before, this took four launches at 5 to 16 rows. Qwen4-35B-A3B's plain decode on `tp` went
  from 163 to 175 tokens a second, and its 8-row verify got 7 % cheaper, with the same output.
- On Inkling 2 Mini under `tp`, each of a token's 96 all-reduces is one launch (`tp_mail`) instead of two, with the same
  sums. Its 8-row step got 3.5 % cheaper.

The store form was measured: plain stores cross a layer's 8 rows in 17 µs, plain stores with a fence after them in 27,
and an atomic store a word in 62. Qwen3.8-27B keeps the stamped form, its sends already folded into its linears.

## Speculative decoding

A plain decode step produces one token. Speculative decoding guesses several next tokens cheaply and checks all of
them in one batched step, the verify. Guesses that the model itself would have produced are kept, so greedy output
is unchanged; the gain is that a verify of several rows costs much less than that many plain steps. The guesses come
from a proposer, chosen with `--spec`:

| `--spec` | proposer | notes |
|---|---|---|
| `auto` (default) | the MTP head on Qwen3.8 and Qwen3.8-Flash-Next; none on Kolibri-1 | no extra VRAM |
| `off` | none | |
| `mtp` | the checkpoint's MTP head (multi-token prediction: a small extra head that predicts up to 3 tokens ahead) | how many guesses to make is decided per step from the head's own acceptance; `--spec-max` caps it (1 to 3) |
| `dflash` | DFlash 2, a separate small draft model that proposes a block of up to 7 tokens (Qwen3.8, Qwen3.8-Flash-Next, Qwen4-35B-A3B, Inkling 2 Mini); for Qwen3.8 also DSpine, which proposes up to 15 | `--draft-model` names it (or the engine takes the model's own from the Hugging Face cache); its weights take VRAM from the context |

`auto` takes the DFlash 2 drafter instead of the head where it is downloaded and serves faster; the startup line
says which. That is Qwen3.8 (up to 4 requests a card), Qwen3.8-Flash-Next on `tp`, Qwen4-35B-A3B on one card and `replica` with any number of
requests and on `tp` with one, and Inkling 2 Mini (its DSpark drafter when DFlash 2 is not downloaded). Without
the drafter the head serves.

Prompt lookup is a third source of guesses, not a mode of its own. When the answer repeats text that is already in
the context (an edit that copies a file, a tool call that quotes its input), the text that followed last time is a
very good guess. Lookup runs inside both proposers on one card with one request at a time, inside `mtp` under
`replica` with one request a card, and inside `dflash` under `tp`. When it finds a long enough match, its copied
tokens are verified for that step and the proposer's own draft is skipped; otherwise the step is an ordinary MTP or
DFlash one. It is always on.

Inside MTP on one card with one request (bf16 KV, the int8 output head), a long copied run is checked in a wide
verify: one batched step of 16, 32 or 64 rows, that is up to 15, 31 or 63 copied tokens at once instead of the
head's 3. A run earns the wider lists:

- its first wide check is 16 rows;
- a check that keeps every token lets the next one take up to 63, in the narrowest list that holds what the copied
  text still has;
- a check that keeps at least half drops one width, and one that keeps less drops back to 16;
- a request whose last two wide checks both missed (a rename, whose copied runs break every few dozen tokens) stays
  at 16 rows.

The 64-row list is used up to about 90,000 tokens of context; past that it does not pay against 32. Every row of
the 32- and 64-row lists is bitwise the 16-row list's row at the same position, because the GEMM, the attention and
the delta-net step are built so that a row's arithmetic does not depend on how many rows run beside it. The wider
lists change speed, never output. Sampled requests and `replica` keep the 16-row list.

Where each proposer runs:

| | one card | `replica` | `tp` | several requests on a card |
|---|---|---|---|---|
| `mtp` | yes | yes | yes | yes |
| `dflash` | yes, with prompt lookup | yes, a drafter on each card | yes, see below | yes (Qwen3.8 up to 4 a card; see below) |

DFlash under `tp` splits the drafter over both cards; one session runs faster than on one card (both rows in
[benchmarks.md](benchmarks.md)). Each card's half of the draft's candidates stays in device memory and is copied to
the host after the draft list's last launch, so the host's merge of the two halves touches no shared page. On
Qwen4-35B-A3B `tp` verifies up to 7 drafts a round in 8-row lists, as one card does.

DSpine (Tencent's drafter for Qwen3.8-27B, opt-in with `--draft-model`) drafts a block of 16 with a code bridge after
every layer and a serial refinement walk over each row's 16 candidates. It verifies up to 7 drafts in the 8-row lists
and 8 to 15 in one 16-row list (one request, bf16 KV cache). On one card that 16-row list can verify a draft tree instead of a
chain: a best-first tree of 15 nodes built from the walk's own probabilities, taken in a round where its expected kept
ids per millisecond beat the chain's, greedy or sampled. Under `tp` with one request DSpine splits over both cards
and verifies chains. It pays on structured output (JSON, file edits) and loses on prose, so DFlash 2 stays the
default.

On one card, Qwen3.8's, Qwen4-35B-A3B's and Inkling 2 Mini's plain step binds the same kernel forms as the verify
lists' rows, so every verify row is bitwise the plain step's row at the same position and greedy speculative text is
the plain greedy text (`verify_rows_bitwise_*_test`, `qwen4exp_verify_rows_bitwise_test`,
`inkling2_verify_rows_bitwise_test`).

With several requests, Qwen4-35B-A3B's step drafts every request's block in one batched draft and verifies them
together. The batched draft drafts only the rows a request verifies (its anchor and its drafts), packed into 8-row
blocks, so four requests at three drafts each draft in 16 rows, not 32; the kept rows of every request go into the
drafter's context in one pass a layer, not a pass a request. The step has one budget of rows, and the scheduler
spends it where drafts are most likely to be kept:

- Two requests verify 4 rows each in an 8-row list of their own. That list costs about two thirds of a 16-row step
  (a bit over half on `tp`). They move to the 16-row list only when their drafts are good enough to pay for it.
- Three requests share the 16-row list: 8 rows go to the request likeliest to keep its drafts, 4 to each of the
  others.
- Four requests take 4 rows each in the 16-row list.

Each request's output is still exactly what it would be alone. `--spec auto` takes the drafter with several requests
in every mode: one card, `replica` and `tp`. Before the shared budget, two requests got 8 rows each, and two
requests together wrote fewer tokens a second than one alone on `tp`; the budget removed that dip
([benchmarks.md](benchmarks.md#qwen4-35b-a3b)).

Where speculative output differs from the plain run, it is checked against a float32 CPU reference, the f32 judge
([14-golden-gate.md](14-golden-gate.md)). Commands and measured speeds are in
[17-running-models.md](17-running-models.md).

## The prompt pass backends

The prompt pass runs in bf16 by default. `--prefill-backend l0-int8` is an opt-in alternative that runs
every prompt linear with int8 activations ([16-int8-prefill.md](16-int8-prefill.md)).

## Component layout

```
src/
  loader/      safetensors mmap, dedup by name, per-layer width metadata,
               repack into the canonical on-device layout, upload once
  model/       the graph descriptions: layer types, shapes, weight bindings (Qwen3.8 and the other families)
  kernels/     OpenCL C: GEMV, GDN step, conv1d, attention, RMSNorm, RoPE,
               SiLU, sampling - plus kernels/prefill/ for the pf_* family
  l0/          the Level Zero wrappers: context, memory, modules, lists, events
  runtime/     allocations, the captured decode command list, KV cache,
               sequence state; runtime/prefill/ for the prefill walk; the tensor-parallel engine
  server/      HTTP, OpenAI schema, SSE streaming, the scheduler, the prefix cache
  cli/         b70-serve and b70-decode: arguments, the hardware check, the memory plan,
               the engine adapters (one card, slots, replica, tp)
  tokenizer/   leaf: HF `tokenizers` BPE encode/decode, chat template,
               streaming detokeniser (11-tokenizer-and-chat-template.md). Host code, request path only
third_party/   pinned header-only minja and nlohmann/json
tools/         weight conversion, the CPU oracle, probes, benchmark drivers
```

Each directory should be understandable without reading the others. The loader knows about checkpoint formats and
nothing about kernels; the kernels know about memory layouts and nothing about files.

## Execution model

Decode and prefill are two separate paths, deliberately not unified.

### Decode: one captured list, replayed

A decode step processes one token with fixed shapes. It is built once into a Level Zero command list (a recorded
sequence of kernel launches that the GPU can run again without the host re-issuing them) and replayed. Between
replays the host changes nothing in the list.

The three values that change per token, the KV write offset and position, the sequence length and the current
token id, live in a small device-resident control block that every kernel reads and the sampler writes. The sampler
stores its argmax into `control.cur_token`, the embedding gather at the top of the next replay reads it, and the
last kernel in the list increments `control.pos`. The host's per-token work is one
`zeCommandQueueExecuteCommandLists`, a fence wait and one read of `cur_token` for the stream.

Every buffer address, kernel argument and dispatch dimension is fixed at capture time, and the list is
byte-identical on every replay. That is what makes the capture-safety rule below testable: replay the same list
twice from the same state and diff the outputs.

The captured step is 774 kernels' work across 19 modules: 48 GDN layers (Gated DeltaNet, a linear-attention layer
with a fixed-size recurrent state) of 12 kernels each, 16 full-attention layers of 12 each, and 6 at the token
boundary (`embed_gather`, the final norm's two launches, `lm_head`, two argmax stages), so 576 + 192 + 6. 758 of them
are launched: the 16 full-attention layers' input-norm finish runs inside their q‖k‖v GEMM. `runtime::build`
(`src/runtime/capture.cc`) is the one walk that binds them. `tests/runtime/replay_determinism_test` runs the diff
described above: the same list from the same state twice, bitwise on the token ids, on a per-layer residual tap and
on every persistent buffer, then once more from a re-zeroed state.

Level Zero's mutable-command-list extension exists, and it is the fallback for a kernel that genuinely cannot read
its state from memory, not the design. Changing arguments per token is host work, and host work is what this loop
exists to remove. A test proves that arguments are resolved at append time, which is what makes the control block
sufficient.

One side effect is worth keeping in view: once the host touches nothing between tokens, submitting `N` tokens per
`zeCommandQueueExecuteCommandLists` is a loop unroll rather than a redesign. Streaming wants per-token granularity,
so nothing does it, but nothing rules it out either.

### Prefill: one in-order Level Zero list, no host waits

Prefill has dynamic shapes, so nothing is captured and every argument is set per launch. A prefill chunk runs on
one in-order asynchronous Level Zero immediate command list (`ZE_COMMAND_QUEUE_FLAG_IN_ORDER`,
`MODE_ASYNCHRONOUS`) and makes no SYCL call and no host wait at all. The int4 weights are dequantised into
1024-column bf16 slabs and multiplied by our own DPAS GEMM, interleaved on that one list. (DPAS is the card's matrix
multiply-accumulate instruction, the one that runs on its XMX systolic arrays.) A short chunk, up to 384 rows, uses
small tiles that read the int4 words directly (`pf_gemm_small` / `pf_gemm_q4`). Attention and the delta-net scan
are ours too.

This is the second design of the path, and the reason the first was replaced is not the obvious one. The original
prefill called sycl-tla's GEMM from a SYCL queue built by interop from the same `ze_context` and `ze_device`. The two
queues cannot be ordered against each other on this device, and that is a measurement, not a preference:
`zeDeviceGetCommandQueueGroupProperties` on the B70 reports exactly two groups, ordinal 0 COMPUTE+COPY+COOPERATIVE
with `numQueues = 1` and ordinal 1 COPY-only with `numQueues = 1`, and `(0,1)` and `(1,1)` are both refused with
`ZE_RESULT_ERROR_INVALID_ARGUMENT`. There is one compute queue, the two software queues share it, and no device-side
primitive exists for a dependency between the two runtimes. So every hand-over between Level Zero and SYCL was a
host wait: 656 per chunk, at a measured 22.35 us each.

Moving the GEMM onto the Level Zero list removed all of them. The Level Zero walk, with seven times as many launches
(8,689 against 1,201 a chunk), was faster on an idle card (1502.83 against 1407.63 t/s) and used a tenth of the
scratch memory. The worry that thousands of launches would cost host time did not materialise at all. The sycl-tla
path was removed after `prefill_backend_equivalence_test` had shown the two bitwise equal.

Two host-side rules follow from the list being asynchronous; they are stated here once rather than at each site:

- A host write to `Control` is always preceded by a drain. A write racing a launch that reads `pos` would be a bug
  no test could reproduce. `Engine::prefill` drains before every chunk's `memcpy` of the ids and before both
  `Control` writes.
- `Engine::prefill` lives in its own translation unit, not in the runtime library that every decode binary and
  test links, so a binary that never calls `prefill()` contains no reference to any prefill symbol.

### Attention under replay

A captured kernel cannot change its grid as the context grows, yet the 16 full-attention layers read `seq_len` KV
entries. There are two honest options:

1. A fixed grid over `max_model_len` with a device-side early-out: every work-group reads `control.seq_len` and
   returns if its KV block lies beyond it. One list, simple.
2. Context-bucketed lists: capture one list per bucket and choose by `seq_len`. Fewer idle work-groups, but several
   lists to keep correct.

The engine uses option 1, and the choice was measured rather than assumed. A grid sized for `max_len` 16384
against one sized for 4096, at the same depth and the same live work, costs 0.046 ms per token, 0.11% of a step,
for 3072 extra work-groups: about 15 ns per work-group that exits early. When the attention block size was retiled,
quadrupling the grid again made the launch 39% faster, so the fixed grid is cheaper than that bound, not more
expensive. Bucketed lists would buy 0.11% and cost a captured list per bucket, its memory, and a host-side branch
on context length in the one loop that currently has no branches at all. GDN layers have no such problem: their
state is fixed-size.

### Device selection

There is no device flag: the CLIs run on the cards the driver shows. One card is device 0; two are devices 0 and 1
(`tp`, `replica`). `ZE_AFFINITY_MASK`, a filter at the Level Zero driver level, decides which cards are
enumerated at all. The engine respects it and never sets it, and under a mask every index refers to the masked view
(`ZE_AFFINITY_MASK=1` runs on the second card as device 0).

Before any weight is read, the hardware gate (`cli/hardware_check.h`) checks what the driver shows: one or two Intel
Arc Pro B70s (vendor 0x8086, device id 0xE223; a B65 runs with a note that it is untested, a B60 only under
ALLOW_B60_EXPERIMENT=1 with the experimental disclaimer), the Xe-core count the
kernels are built for (32), and peer access both ways when there are two cards. The fit checks that run before a
device opens use the memory sizes the gate read from the cards.

### What makes this hard

Kernels must be capture-safe: no allocation, no host synchronisation, and no state that persists across replays.
This is not hypothetical. The `vllm-xpu-kernels` grouped GEMM had a global atomic tile counter that was reset inside
the kernel with no device-wide barrier. Under eager launch the timing happened to work; under graph capture the
counter carried the previous replay's value and raced into out-of-bounds tile coordinates, producing
`UR_RESULT_ERROR_DEVICE_LOST` at batch > 1.

The rule: any kernel that cannot be replayed byte-identically from the same command list is a bug, not a
limitation. Design for replay from the first kernel.

## The kernel families

There are two kernel families, chosen by `M` (the number of rows, that is tokens, processed at once), and
deliberately not one kernel pretending to serve both ([08-decode-vs-prefill.md](08-decode-vs-prefill.md) explains
why).

The decode family (`src/kernels/`) is bound by `capture.cc` at a fixed `M`: 1 for a plain step, 2 to 8 for a
speculative verify list (`M` is the number of rows checked at once), 16 for the drafter's blocks. Every list at
`M >= 2` binds the small-batch GEMMs `gemm_sm` / `gemm_sm_i8w` ([12-kernels.md](12-kernels.md)), which run on DPAS and
read each weight once for all rows, and the one-row lists bind them too wherever a shape is built at one row (every
Qwen3.8 linear and its int8 head); `gemv` / `gemv_i8w` take the rest.

| Kernel | Notes |
|--------|-------|
| `gemv` | the int4 mixers and MLPs, with per-shape split-K |
| `gemv_bf16` | the `a‖b` projections and the bf16 `lm_head` |
| `gdn_step` | the recurrent gated delta rule, fused with conv1d, q/k l2norm and the gated RMSNorm |
| `attn_decode_v2`, `attn_reduce_v2` | decode attention: partial results per block of the KV cache, then a merge |
| `attn_verify_dpas` | the same partials on DPAS: every list on one card (the plain step too), and the verify lists at depth under `tp` |
| `prep` | residual fold, RMSNorm finish, SiLU-mul, the gated head |
| `embed_gather`, `argmax` | the token boundary |

The prefill family (`src/kernels/prefill/`) is a separate `ocloc` build per kernel. None is bound by `capture.cc`,
and `M` is a runtime argument in all of them:

| Kernel | What it is |
|---|---|
| `pf_embed`, `pf_prep`, `pf_gated_head` | the decode `prep`/`embed` family at runtime `M` and without split-K |
| `pf_gemv_bf16` | the `a‖b` bf16 projection |
| `pf_dequant_slab` | one int4 linear into a bf16 column slab |
| `pf_gemm` | our own DPAS GEMM |
| `pf_gemm_small`, `pf_gemm_q4` | the same on small tiles for short chunks; `pf_gemm_q4` converts the int4 words itself, with no slab |
| `pf_attn_prep`, `pf_attn`, `pf_flash_attn` | q/k norm, RoPE, the KV write, then attention (the fused flash form is the default; the composed form remains) |
| `pf_norm_fused` | the residual fold and RMSNorm of a row in one launch |
| `pf_gdn_conv`, `pf_gdn_front`, `pf_gdn_wy`, `pf_gdn_intra`, `pf_gdn_scan` | the chunked delta net: conv1d and l2norm (`pf_gdn_front` does both in one launch), the intra-chunk WY stages (`pf_gdn_intra` in one launch), then the scan across chunks |
| `pf_route` | the bf16 GEMVs of a chunk with many rows: the MoE router and shared gate, the delta net's `a‖b` |
| `pf_moe`, `pf_moe_sort_mw` | an MoE block's routing glue: top-k, sort by expert, gather and combine |
| `pf_moe_q4gemm`, `pf_moe_gemm` | the grouped expert GEMM, one launch for every expert's tiles; `pf_moe_q4gemm` reads the int4 expert blocks directly |
| `pf_int8`, `pf_moe_w4a8` | the opt-in `l0-int8` prompt pass's linears ([16-int8-prefill.md](16-int8-prefill.md)) |
| `pf_tp` | tensor-parallel prefill's residual fold |
| `lfm3_*`, `pf_sandwich_norm_quant` | d1-Omni-2B's pass: the short convolution, the norms around each block and, with W8A8, the norm that writes the next linear's rows rotated and quantised |

The decode kernels' split-K (splitting the reduction dimension K over several work-groups and summing their partial
results) exists to buy hardware threads at `M = 1`. At `M = 2048` a `[S][M][N]` rectangle of partials at gate‖up's
`N = 34816` would be multi-terabyte, so prefill is a second family compiled without split-K rather than a
re-parameterisation of the first. The decode binaries are unchanged, byte for byte, by every prefill change, which is
why no prefill improvement moves the decode speed.

## Server

The server is OpenAI-compatible. `src/server/` provides `/v1/models`, `/v1/chat/completions` and
`/v1/completions` (beside `/health`, `/ready`, `/version`, `/v1/status`, `/tokenize` and `/detokenize`; `server::LoadingListener` answers
them with 503 while the model loads), including OpenAI-shaped errors and SSE streaming, against the interfaces `TokIface`,
`TemplateIface` and `EngineIface`. `/v1/messages` and `/v1/messages/count_tokens` translate Anthropic's Messages API
onto the same chat path (`server/anthropic.h`), its thinking blocks signed by the server (`server/thinking_sign.h`) so
that one sent back is restored from the token ids the model wrote. `b70-serve` wires those interfaces to the checkpoint's real tokenizer and template
and to the engine its run mode needs. d1-Omni-2B takes none of these routes: its server answers `POST /v1/d1/slots`
(one sequence's ids, the questions after its state, and the rows it wants back) with the hidden rows and the head's
logits, one pass a request, and leaves d1's own prompt packing and readouts to the client. The one intentional parsing deviation is that an absent `temperature` means
greedy sampling. The parser also accepts the extension fields `min_tokens`, `ignore_eos`, `return_token_ids`, `seed`,
`stream_options.include_usage` and, for the thinking budget, `reasoning_budget_tokens` (alias `thinking_budget_tokens`; vLLM's
`thinking_token_budget` too). A `thinking` object as other OpenAI-shaped APIs take it (`{"type": "disabled"}` or
`{"type": "enabled", "budget_tokens": N}`) turns thinking off or on and sets the budget, where
`chat_template_kwargs.enable_thinking` and the budget fields do not say.

The sampling fields are `temperature`, `top_k`, `top_p`, `seed` and the penalties and filters below, all applied on the
host to the logits row in vLLM's order: `repetition_penalty` (Hugging Face's, over the prompt and the output, 1.0 is
none; finite, above 0), then `presence_penalty` and `frequency_penalty` (OpenAI's, each in [-2, 2], 0 is none; over the
ids generated so far in the request only, never the prompt: `logit[t] -= presence_penalty * (count[t] > 0) +
frequency_penalty * count[t]`), then temperature, then `min_p` (in [0, 1], 0 is off: drop the candidates whose
probability is below `min_p` times the top candidate's), then top-k and top-p on what is left. Out-of-range values
get a 400; null is the same as absent. A greedy request with a penalty is decoded as top-k 1 on the host, since the
device argmax knows nothing of the penalty; `min_p` never drops the top candidate, so it leaves a greedy request
alone. The request keeps one count per generated id (`SeenIds::add_output`), updated as each id is consumed; in a
speculative iteration row i is filtered with the counts of the ids consumed before it, exactly as a plain step at that
position, so every acceptance path stays exact. The DFlash drafter's walk samples at the request's temperature
without the penalties or `min_p`: the accept rule corrects it to the filtered target row.

The server's penalties are layered field by field: the model's `generation_config.json`, then the built-in loop
default (a presence penalty from the model cards, by whether the prompt opens the reasoning:
`default_presence_penalty`; sampled requests only), then `--override-generation-config`, then the request
(`with_loop_default`). A presence or frequency penalty the request does not name is the server's, and under it the
ids inside a tool-call block, its two markers included, are neither counted nor penalised: a row whose history ends
inside a block gets no server penalty. The block is tracked by the markers' ids (`SeenIds::exempt_calls`) over the
counted ids and then the row's tail, so the acceptance rows stay exact. A penalty the request sends counts every
generated id. A greedy request never gets the loop default, so its ids stay the device argmax's.

With one request at a time (`--max-num-seqs 1`, the default; one card or `tp`), requests share one engine
through a bounded FIFO queue, and requests beyond its waiting depth of 4 receive 503 (`--max-queued-requests N`: a
depth of N, then 429). A request whose `--request-timeout` runs out while it waits leaves the queue, and its ticket is
skipped when its turn comes. `Engine::prefill` runs every
prompt. `golden_server_test` proves the server reproduces the exact ids of `b70-decode --ids --prefill` on the three
golden prompts, both sides on the same engine path.

With several at once (`--max-num-seqs` above 1, or `replica`), the scheduler (`src/server/scheduler.{h,cc}`) owns a
batch engine and serves up to that many requests. A request waits in a queue (again 4 deep beyond the free slots,
then 503), takes a free slot, prefills, and then decodes in one step shared with every other decoding slot. At most
one prefill chunk runs at a time per card, alternating with the decode steps, so a long prompt does not stall the
others for its whole length. On one card the batch engine is `cli::SlotsEngine`, the per-slot engine adapter; a step
over several slots is one batched replay of small-batch kernels. Under `replica` it is `cli::ReplicaEngine` over one
such engine per card, each on its own thread: a prompt goes to the slot that holds its prefix (else to the card with
the most free slots), and both cards can prefill at once. Speculative decoding (MTP, the DFlash 2 drafter, prompt
lookup) runs per slot inside the shared step, in one verify list across the slots (see "Speculative decoding" above
for how the rows are dealt). A lone request is bitwise what the one-request server
computes. Several at once are judged against their lone runs by the f32 judge
([14-golden-gate.md](14-golden-gate.md)), because the many-row kernels round differently.

HTTP costs nothing measurable. On the first server build, decode over HTTP measured 102.0% of the same session's CLI
control: the per-token host cost of detokenising and writing an SSE frame overlaps the next replay. Prefill over
HTTP measured 2915.83 ms for 4096 tokens against the CLI's 2919.6, indistinguishable from zero against the
run-to-run spread.

Host sampling (temperature, top-k, top-p) lives in the CLI's engine adapter. A sampled row does not come back
whole. Two kernels on the card (`df_candidate_stage1` and `df_candidate_values` in `src/kernels/dflash/df_candidate.cl`,
driven by `src/runtime/top_logits.h`) find the row's best C ids and their logits, and only those come back: 512 bytes
a row instead of about 1 MB. C is 64, or 128 on a model whose default top-k is above 64. When the request's top-k is
at most C and it sets no penalty, filtering those C candidates gives the same ids, probabilities and mass as
filtering the whole row, bit for bit (`server::filter_top`), so the token drawn and the random numbers used do not
change. This covers every sampled row: the plain step, the first id after the prompt, the verify rows and the MTP
draft rows, on every model and mode. Under `tp` each card sends its own vocabulary half's best C and the host merges
them. The whole row is still read for a top-k above C, a top-k of 0 (off), or a repetition, presence or frequency
penalty, which can move ids into the top k. The sampled id is written into `cur_token[0]`, the same path `Control`
already supports for prompt ingest. Greedy decoding without a penalty never reads a row back.

### Prefix caching

An agentic session sends the same long prefix again and again: the system prompt, the tools, the conversation so
far. The prefix cache lets a request skip the part of its prompt the engine has already read.

There are two levels. One resident session stays on the card. Behind it is a store in pinned host RAM to which every
finished chunk is also written (`--prefix-cache-gb`, default `auto`: at most 32 GiB, sized from the machine's RAM;
`0` turns it off). An optional disk tier sits behind it (`--prefix-cache-disk`, below).

The attention layers' KV cache can be cut at any position, but the delta-net layers keep a running state that cannot
be rewound, so reuse needs snapshots of that state. The store (`src/server/prefix_cache.{h,cc}`) keeps KV blocks of
2048 positions and state snapshots (at the end of every block, of every prompt and of every request, and at the last multiple of 64 at least 8 ids before every prompt's end, so a
chat follow-up that drops the generation prompt still shares it; Qwen3.8 stores it on `l0` always and on `l0-int8`
under `--deterministic`) in a tree keyed by exact token ids, and evicts the leaves unused for longest.

If a request's token ids extend the resident session, it simply continues it. Otherwise it gets a prefix cache hit
from the deepest snapshot that is a prefix of its prompt: the state and the KV the card does not already hold are
copied back, and only the tail of the prompt is read. A snapshot the prompt pass wrote is restored for a longer
prompt only at a multiple of 64, where the delta-net layers' 64-position sub-chunks of the tail fall as in a cold run,
so such a hit answers as a cold run does (Qwen3.8's attention adds a row's keys in fixed absolute spans in every chunk,
so a short chunk deep in the cache rounds as a longer one; on `l0-int8` a short chunk's linears run in bf16, so there
its prompt pass keeps the block ends only, unless `--deterministic` keeps the int8 linears at every chunk size); a
prompt's own end serves the same prompt
again whole. A request's end, written by decode, is restored wherever it sits - except under `--deterministic`, where
the request end is not stored and a session decode wrote into is not continued: a follow-up turn restores the prompt
pass's snapshot before the earlier answer and the prompt pass computes the answer again. `usage.prompt_tokens_details.cached_tokens` reports where it
restarted. An agent's side requests (titles, subagents) replace the session on the card, not the store.

With several slots, each slot is its own resident session over the one shared store. Under `replica` a snapshot
saved by one card gives a prefix cache hit on the other.

Qwen4-35B-A3B's cache covers its whole 1,048,576-token context. Under `tp` a hit restores each card's K / V rows as
one plain copy (the driver's 2D copies are wrong 4 GiB or more into an allocation), and a reset zeroes the KV cache,
its int8 scales and the indexer's keys only at the positions that were written, so a follow-up turn after 912k tokens
answers as a cold run does.

The store is made of 2 GiB pieces for a two-card reason. On two cards the second card maps the first card's host
allocation. A mapping larger than 4 GiB can fail in the kernel, which answers "busy", and the GPU driver retries a
busy answer forever: a hang, not an error. So any host allocation that both cards use stays at or below 4 GiB.

With `--prefix-cache-disk DIR` the store has a second tier on disk (`src/server/prefix_disk.{h,cc}`). RAM stays the
gateway: every entry reaches the disk from RAM, and an entry read from the disk goes back through RAM, so a restore
never reads straight into the card. When a store commits an entry, a writer thread copies it to `DIR/<namespace>/`
from the pinned memory (the entry is not evicted until the copy is done); the request that stored it does not wait. The
queue is bounded: with the writer behind, or the disk full, the entry stays in RAM only, the log says so once, and a
later store that passes over it offers it again. Each entry is one file, `b-<end>-<id>.kv` for a KV block and
`s-<end>-<id>.kv` for a snapshot. The file is written under a temporary name, synced and renamed, so a crash leaves a
whole file or none (and the start removes the temporaries). Its header carries a magic and version, the namespace, the
entry's kind, begin and end, its id and its parent's (a second hash chain, with its own constants, over every id from
the root), the exact ids as full 32-bit values, the sizes, and a checksum of the payload and of the header; the
payload is the state (with the head image) and the KV in the layout `save_kv` writes.

The namespace is a hash of everything that makes the bytes valid: the model as the server resolved it (a Hugging Face
repo id becomes the snapshot path, which names the revision) and the name, size and modification time of each of its
files (a local directory keeps its path when weights are exported into it again, but not its files' sizes and times),
with `--prefill-backend` and `--layers` when given and `tp` when the server runs `--parallel tp` or `replica-tp` (as
resolved: `auto` may pick either), the build (a checksum of the executable and every compiled kernel, byte for byte),
the KV form and drafter that root the hash chain, the state, KV-block and head sizes, the block length and the file
format's version. Another model, another `--kv-cache`, another drafter or another build reads and writes another
directory; nothing of it is ever read as this server's, so an upgrade needs no cleanup. `tp` splits every layer's sums
over a pair of cards and computes other numbers than one card, while `replica` runs each layer whole on one card, bit
for bit one card's, and shares its files; `--host-experts` changes no number (the CPU route is bit
for bit the card's) and is not part of it.

At start the tier reads the headers of its namespace (not the payloads) and rebuilds the tree: every file becomes an
entry with no RAM behind it, hung under its parent by id; a file with no parent, a header that fails its checks or a
size that is not the file's is deleted. An entry the RAM evicts, because its file is complete, stays in the tree the
same way. `plan()` takes the deepest snapshot whose ids are a prefix of the prompt as before; if the entries its restore
needs are not in RAM it reads them in, in order, through the same allocator a store uses (so into the locked pieces,
evicting the entries used least), checks each file's ids, sizes and payload checksum, and holds each until the restore
has read it. A file that is gone or fails a check is deleted, the entries that hung under it go with it, and the plan
takes the next best snapshot; a restore needing more than the RAM tier can hold falls back the same way, to a shorter
one or to a cold prompt. The reads are on the request path; the log line `prefix: read N entries (X MB) back from disk
in Y ms` follows the `prefix:` line of such a request. With several requests they run on the scheduler's thread as the
request is admitted (`PrefixSlots::begin`), so the requests already running pause for the read.

A second thread keeps the whole `DIR` under the cap (`--prefix-cache-disk-gb`; `auto` is half of what the filesystem can
give it, at most 64 GiB): when it is over, it deletes the files with the oldest modification time, from every namespace
(so an older model's files age out), down to 90 % of the cap. A file's modification time is the last use of its entry: a
writer touches it when the entry is stored again, matched by a plan or restored. A pruned entry is dropped from the tree
when the cache next looks. At shutdown the writer finishes what is queued, then the memory goes back. Every queued entry
is one the RAM tier holds, so that is at most the RAM tier: the stores' steady flow queues at most 64 entries and 2 GiB,
but the entries a prefill held back until its copies landed are queued past those limits (several GB after a long
prompt). `POST /v1/control/reset` deletes the namespace's files, so the next run is cold, and a reconfigure rescans
them.

The server also owns the tokenizer and chat template. Both are host code on the request path: encode once per
request, detokenise once per token, off the card's critical path and overlapping the next replay. Details are in
[11-tokenizer-and-chat-template.md](11-tokenizer-and-chat-template.md).
