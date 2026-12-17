# The oracle

The engine has to be *right* before it is fast, and "right" needs a reference
that is not the engine. That reference is `transformers` 5.24 on CPU: the same
checkpoint, dequantised by the same rule the C++ loader is bit-compared against,
run through the pure-torch gated-delta-rule that ships in
`transformers/models/qwen3_5/modeling_qwen3_5.py`. It produces, per prompt, one
safetensors file of layer-by-layer activations, the GDN states after the prompt,
every logits row, and the greedy continuation. The golden test compares the
engine against that file.

The reference image is ours: `b70-oracle` (`b70-oracle:2`, also tagged `:latest`), built from
`tools/oracle/Dockerfile` - Ubuntu 26.04, Python 3.14, torch 2.15.0+cpu and the pins of
`tools/oracle/requirements.txt` (transformers 5.24.1, tokenizers 0.23.3, huggingface_hub 2.5.0, safetensors 0.8.0), no
CUDA, XPU or vLLM: `docker build -f tools/oracle/Dockerfile -t b70-oracle:2 -t b70-oracle:latest tools/oracle`. Flash-Next's
`qwen4_exp` reference runs on the image's transformers too (`qwen4exp_ref.py` restates 5.24's indexer, which returns the
selection mask alone; see "The Qwen3.8-Flash-Next reference"). Before it the
reference ran in vLLM XPU images (`vllm-xpu-env-next-p314-t216-vxkp0` from 2026-10-29, `…-t215-…` from
2026-09-09, `…-t214-…` before that), and the sets dumped under those keep their label. It deliberately has **no
`fla`**: the fallback path *is* the contract (doc 03).

## Files

| File | What it is |
|---|---|
| `dequant.py` | The one meaning of the int4 GPTQ bits: `(q - 8) * scale`, product in fp32, one RNE cast to bf16. Also writes `tests/golden/dequant_fixture.safetensors`, which the C++ loader test matches bit-exactly. |
| `tokenize.py` | `encode` a prompt file to ids / `decode` ids back. Raw text, no chat template, no special tokens - except `encode --bos` for a tokenizer that prepends its BOS, which checks that BOS is the only token added. |
| `dump.py` | Builds `Qwen3_5ForCausalLM` from the config, loads a `dequant.py`-produced bf16 state dict `strict=True`, forwards the prompt with hooks, greedy-decodes, writes one safetensors file. |
| `Dockerfile`, `requirements.txt` | The reference image `b70-oracle` (above). |
| `run_in_container.sh` | Wraps `docker run` for the GPU machine: read-only HF cache at `/hf`, repo at `/ws`, `$SNAP` resolved to the snapshot directory, **`-u $(id -u):$(id -g)`** so outputs are not root-owned, no memory limit. |
| `golden.sh` | The production run: the three prompts, serially, `--gen 32`. This is the script that made the files the golden tests compare against - committed rather than retyped. `PROMPTS` names which sets to build; `--max-prompt 4096` for the long prompt. |
| `make_long_prompt.sh` | Builds `tests/golden/prompts/long.ids` (2820 ids) and `long.txt` from the three committed prompts, on the Mac, with no model and no tokenizer. The ≥ 2048-id prompt. |
| `check.sh` | Re-reads the three written files in a separate process and prints the block quoted under "Sanity checks" below. |
| `stream.py` | Layer-streamed weights for `dump.py --stream` / `mtp_ref.py --dump --stream` (the Mac path below): the model on `meta`, embed/norm/lm_head resident, each decoder layer materialised by a forward pre-hook and dropped after its forward; plus a bit-exact C++ `dequant_t`, the single-thread grouped conv1d, and a hold mode (a layer stays materialised until every sequence of a layer-major batch has run it). |
| `qwen4_vision_ref.py` | The Qwen vision tower of Qwen3.8-27B, Qwen3.8-Flash-Next or Qwen4-35B-A3B, the class the checkpoint's own code builds (`Qwen3_5VisionModel`, `Qwen4ExpVisionModel`, `Qwen4MoeVisionModel`; it prints which), on the CPU, bf16 as served and fp32, on a synthetic screenshot and three other grids (or image files) through the checkpoint's image processor: patches, block 0 / block 26 / merged features, to `$B70_DATA/oracle-out/qwen4-vision/<case>/` (raw arrays + `case.json`). `tests/runtime/qwen4_vision_test.cc` and `tools/probe/vision_pocl.py` read them. The docstring has the command. |
| `inkling2_vision_ref.py` | Inkling 2 Mini's vision tower (`Inkling2VisionModel`) on the CPU, bf16 as served and fp32, on a synthetic screenshot and four other synthetic pictures (five cases) through the checkpoint's image processor (`Inkling2ImageProcessor`): patches, the class-token sequence at block 0 / block 22 / the projected features, to `$B70_DATA/oracle-out/inkling2-vision/<case>/` (raw arrays + `case.json`). `tests/runtime/inkling_vision_test.cc` and `tools/probe/inkling_vision_pocl.py` read them. The docstring has the command. |
| `dflash_ref.py` | The CPU reference of the DFlash / DFlash 2 drafters (config reader, drafter + target embed/head loader incl. the W4A16 drafter, `context_kv`, `draft_block`); `test_dflash_ref.py` checks it on tiny random weights. "The DFlash reference" below. |
| `dump_taps.py` | The Qwen3.8 bf16 target (layer-streamed, as `kv_int8_probe.py run` builds it) over [prompt + recorded greedy continuation]; per source the residual after the drafter's tap layers (5, 19, 33, 47, 61), the greedy next ids and the top-64 logits. `test_dump_taps.py`: the check that tap i = layer i's OUTPUT, on a tiny checkpoint. "The DFlash P0" below. |
| `dflash_accept.py` | Teacher-forced acceptance of the DFlash 2 drafter on those dumps, K = 1..7, arms bf16 / int8 RTN / int8 + int8 head / W4A16; batched over anchors. `test_dflash_accept.py`: the batch against `dflash_ref.draft_block`. |
| `dflash_p0.sh` | The two above on the Mac in a 28 GB container, resumable, refusing to start beside the int8 KV repeat; `DRY_RUN=1` plans only. |
| `kolibri_ref.py` | The Kolibri-1 reference - layer at a time, bf16 or int4 GPTQ by name (sandwich norms, RoPE sliding / NoPE full layers, window 513 incl. the query, fp32 router on logit + expert_bias with sigmoid weights, ungated shared expert, fp32 head); `run`, `ppl`, `hfcheck`, `facts`, layer-major `run_batch` (the quantisation script's coverage and eval). Also Bienenelfe 1.1 (`kolibri1_1`): dense MLPs on `mlp_only_layers`, the sparse layers through `third_party/kolibri1_1/indexed_attention.py`, K/V read from the `kv_source_layers` owner. `test_kolibri_ref.py` (KL0, 30 tests): the transformers ports == it bitwise; 1.1's key selection == a row-by-row transcription of the plugin's own reference tests, its NVFP4 rounding == the plugin's `rounded_nvfp4` (with `AA_PLUGIN=<checkout>`), and transformers' own `kolibri1_1` (5.27 and later) == the port. |
| `qwen4exp_ref.py` | The Qwen4 family's CPU reference - Qwen3.8-Flash-Next (`qwen4_exp`), Qwen4-MoE (`qwen4_moe`) and the dense Qwen4 (`qwen4`: no PLE, a SwiGLU MLP) - the family's own `...ForCausalLM` from transformers **5.26** (the first release with Qwen4; refused on another release line - it runs on the quantize scripts' venv, the oracle image carries 5.24), layer-streamed, the QSA indexer's block keys cached (bitwise transformers' per-query recomputation), the PLE table by mmap (bf16 shards or the int8 PLE file), routed experts lazy in every form (fused bf16, int4 g64, per-expert); `run` (golden layout), `ppl`, `hfcheck`, `image` (a chat request with images: the vision tower's features in the pad rows, transformers' 3-axis positions, each answer token's top 5 logits; bitwise transformers' own conditional model on the tiny model), `trace` (the offload routing traces), `facts`; `expected_names`, `PleTable`, the restated ops the engine-side tools import. `test_qwen4exp_ref.py` (F1, bitwise on the tiny model). "The Qwen3.8-Flash-Next reference" below. |
| `device.py` | The fp32 references on a GPU (`--device xpu` of `qwen4exp_ref.py forced`, `inkling_ref.py forced`, `qwen_forced.py run`): fp32 matmul precision "highest" and oneDNN's fp32 mode "ieee" (no TF32 / bf16), checked by one K = 4096 product against float64 (B70: 9e-7 to 3e-6 relative; refused above 3e-5); 4 host threads, no CPU lock. The forced commands run every context of a set layer-major (each layer's int4 / NVFP4 weights cross PCIe once and are dequantised on the card, only routed experts read) with the continuation teacher-forced in the pass. Measured 2026-12-04 on one B70: Flash-Next 48 layers, 6 contexts (13,174 ids) in 373 s against 27,376 s on 16-22 CPU threads; Inkling 13 contexts in 163 s against ~22.7 h. |
| `ref_compare.py` | Two reference directories of the same forced contexts against each other: the largest logit difference (absolute and in bf16 ulps of the top), argmax rows, KL, and the rows where the judge's one-ulp verdict on the forced id differs. |
| `qwen4exp_mtp.py` | The MTP head from vLLM's semantics on transformers' modules (`MtpHead.step`, `chain`, `accept`, `trace_routes`); `test_qwen4exp_mtp.py` holds it to an independent build. |
| `qwen4exp_requirements.txt` | The transformers 5.19.0 pin the quantize scripts (`tools/quantize/quantize_*.sh`) install `--no-deps` beside the AutoRound venv; the reference itself no longer uses it. |
| `qwen4exp_tiny_check.py` | The tiny model end to end in 5.24 (the layer-type remap, the experts implementation, cached vs uncached, the selection past 2051). |
| `qwen4exp_facts.py` | The checkpoint facts from small files and headers (local or `hf:REPO` by range requests, no torch): config, the PLE head table and I64 constants against the formula, tensor groups, the quantization_config and qzeros, tokenizer / template, derived bytes. |
| `qwen4exp_make_tiny.py` | Tiny `qwen4_exp` variants for the tests (hidden 128, any layer pattern, the three checkpoint forms, tied router rows, `mtp.*`, a dequantised twin) and the int8 PLE file writer. |
| `qwen4_image_fixtures.py` | The Qwen4 image preprocessing fixtures for `tests/vision/image_test.cc` from transformers 5.26's `Qwen2VLImageProcessor` (torchvision backend) on `load_image`'s picture: smart_resize on a sweep of sizes, and per image (PNG in every colour type and bit depth, interlaced, tRNS, EXIF; JPEG variants and orientations; GIF; BMP) the grid, the float32 and bf16 patches' hashes, the patches and the decoded RGB. Needs a venv with transformers 5.26, torch, torchvision and pillow; written to `tests/vision/fixtures/`. |
| `inkling2_image_fixtures.py` | Inkling 2 Mini's image preprocessing fixtures for `tests/vision/inkling_image_test.cc` from transformers 5.26's `Inkling2ImageProcessor` on `load_image`'s picture (no resize, 40 x 40 pixel tiles, a transparency key as the 204 / 153 checkerboard): the inputs of `tests/vision/fixtures` plus Inkling's own pictures, and per image the grid, the float32 and bf16 patches' hashes and the digest. Needs the Qwen fixtures' venv; written to `tests/vision/inkling_fixtures/`. |
| `offload_curve.py` | From the Flash-Next reference's routing traces - `counts`, `curve` (h(f) for the uniform and per-layer fills, held out by sha256 halves with the A4 scenarios balanced, and in sample), `swap` (adaptive swaps simulated), `mtp` (verify unions over K + 1 rows), `prefill` (streamed bytes a chunk), `profile` (the routing profile the offload tier loads, `spec22-profile-1`); `project` (decode / MTP / prefill t/s from the byte budget, probe_offload's `po` lines and the curves; the last line `STOP` or `GO-CANDIDATE`). numpy + safetensors only. `test_offload_curve.py`. |
| `qwen4exp_prompts.py` | `tests/golden/prompts/q4exp_*.ids` from the original's tokenizer (re-checks Qwen3.8's ids; renders `q4exp_agentic.json` through the checkpoint's template). |
| `third_party/kolibri1/` | Our transformers 5.x port `Kolibri1ForCausalLM` (from Aleph Alpha's vLLM plugin `aleph-alpha-inference` @ `049a6a7b`, Apache-2.0) - what AutoRound loads (`tools/quantize_kolibri1.sh`) - with the checkpoint's `config.json`, `generation_config.json`, `tokenizer_config.json` and the chat template, unmodified. |
| `third_party/kolibri1_1/` | Our port of Bienenelfe 1.1 `Kolibri1_1ForCausalLM` (from the same plugin at 3.0.0), built on the `kolibri1` files it imports: the dense first layers, the sparse (`indexed_attention`) layers in plain torch (`indexed_attention.py`: NVFP4 K/V, the block-summary pool, the per-row top-k with sink and local tokens), K/V sharing, one `nn.Linear` per expert projection - what AutoRound loads (`tools/quantize_bienenelfe11.sh`) - with the release's `config.json` (less its FP8 `quantization_config`) and `generation_config.json`. Needs transformers 5.27 or later (its `cache` argument). |
| `kolibri_fixture.py` | `kolibri_ref.py`'s own functions (rms_norm, q/k norm + RoPE, route, the combine, eager attention) on hash inputs at the real widths, written as `tests/kernels/kolibri_fixture.h` for `kolibri_ref_test` / `kolibri1_rope_test`; no checkpoint, seconds - the docker line is in its docstring. |
| `kolibri_chat_ids.py` | A chat-formatted golden prompt's ids through the checkpoint's own template (`apply_chat_template(messages, tools, add_generation_prompt, reasoning_effort)`) - `de_chat`'s, for the real checkpoint's golden set. |
| `../quantize/kolibri/make_synth.py` | A synthetic Kolibri-1 checkpoint at the REAL widths, N layers, int4 or bf16 attention, RTN-packed into AutoRound's `auto_round:auto_gptq` export form (accepted by `check.py`) - what KL2 / KL3 run on before the real int4 checkpoint exists. The maintainer's validation builds both arms and their golden sets (prose, de_prose) on the CPU, and the real checkpoint's (prose, code, de_prose, de_chat). |
| `kv_int8_probe.py` | Int8 KV schemes (per token, KIVI, Hadamard-rotated K, and `rotkv`); `run` = one layer-streamed forward whose batch carries the variants through a patched eager attention (per-position logits metrics, q/K/V capture); `replay` = fp64 attention from a capture at real and tiled depths. |
| `kv_int8_probe.py` | Int8 KV schemes (per token, KIVI, Hadamard-rotated K, and `rotkv`); `run` = one layer-streamed forward whose batch carries the variants through a patched eager attention (per-position logits metrics, q/K/V capture); `replay` = fp64 attention from a capture at real and tiled depths. Takes the bf16 base checkpoint too (no `quantization_config`) and `--cont-ids` (teacher-forced ids from a file). |
| `d1_ref.py` | The LiquidAI d1-Omni-2B reference, text model only: d1's own host code at the pinned revision (prompts, `set` packing, batches, readouts, pointer, calibration, imported from the Hugging Face cache) over our restated LFM3 forward (fused q‖k‖v‖gate and w1‖w3 as d1 serves them, the `set` mask on full layers, window 256 on sliding ones, `F.conv1d` short conv as d1 runs it off a GPU); `facts`, `run` (slot logits at the asked ids + fp32 logsumexp, state hiddens, calibrated answers), `hfcheck` (d1's own `system_one` on the checkpoint's class, bitwise). Needs transformers 5.19.0 (`d1_requirements.txt`). "d1-Omni-2B text reference" below. |
| `d1_decide_fixture.py` | The fixture of `d1_decide_test` (the engine's decision routes on the host): d1's own `system_one` at the pinned revision over a synthetic backbone (no weights, no torch forward), every text question type, packed past the set size, null / string / JSON / special-token states and the `read_kwargs`, each sequence's ids, slots, rows and answers, and d1's number / date / unit readings on their own inputs. `python -m tools.oracle.d1_decide_fixture SNAPSHOT OUT.json` (the snapshot's small files and d1 code; transformers without torch works). |
| `d1_make_tiny.py`, `test_d1_ref.py` | A tiny d1 checkpoint (the 24 real layer kinds, window 256, hidden 64, the real vocabulary) and the bitwise check of `d1_ref.py` against d1's runner over the vendored LFM3 classes, fp32 and bf16, 1 and 4 packed questions, past the window, padded and alone. |
| `kv8_qwen38_repeat.sh` | On the Mac: the int8-KV probe on `Qwen/Qwen3.8-27B` (bf16) in a 28 GB container, golden rows, A4, long32k[:4096] + replay, resumable; how to run and what decides the tolerances. |

Prompts live in `tests/golden/prompts/`: `prose.txt` (plain English, **42 ids**),
`code.txt` (a Python function, **61 ids** - 3 under the ceiling, so do not edit
it without re-tokenizing), `cjk.txt` (Chinese plus two emoji - multi-byte tokens
and the tail of `lm_head` - **38 ids**). Each must tokenize to **24-64 ids**;
`dump.py --max-prompt` enforces the ceiling. The counts are the ones the
recorded run used and are what `n_prompt` in each golden file's metadata says.

## Running it

Everything runs on the machine that holds the checkpoint, from the repo root. Run the
container commands in a shell there - wrapping them in an ssh command line adds a
third layer of quoting around `"$SNAP"` and is easy to get wrong.

```bash
mkdir -p $B70_DATA/oracle-out/qwen38/golden

# ids: seconds, tokenizer only
tools/oracle/run_in_container.sh 'python3 tools/oracle/tokenize.py "$SNAP" \
  encode tests/golden/prompts/prose.txt > $B70_DATA/oracle-out/qwen38/golden/prose.ids'

# the dump: ~5.5 min, ONE PROMPT AT A TIME (61 GiB peak, 121 GB machine)
tools/oracle/run_in_container.sh 'python3 tools/oracle/dump.py "$SNAP" \
  --prompt $B70_DATA/oracle-out/qwen38/golden/prose.ids \
  --out $B70_DATA/oracle-out/qwen38/golden/prose.golden.safetensors --gen 32'
```

`dump.py` takes **one** `--prompt`/`--out` pair, so three prompts are three
container invocations and the 118 s load+dequant is paid three times. The full
run and its re-read are the two committed scripts - no retyping, and the recipe
is under version control:

```bash
# from the repo root, detached so the 17-min run outlives the ssh
setsid nohup tools/oracle/golden.sh > golden.log 2>&1 </dev/null &
tail -f golden.log
tools/oracle/check.sh          # re-read what was written, in a fresh process
```

`cmake --build build --target golden` prints exactly this sequence; it does not
run it (the oracle needs the container and 61 GiB, and never runs from a laptop
- see the target's comment in `CMakeLists.txt`). Making `dump.py` accept
repeated `--prompt`/`--out` pairs would save ~4 minutes per full re-run; it was
not worth touching the numerics path for.

**Outputs live outside the tree**, one directory a set: `$B70_DATA/oracle-out/<model>/<set>/` (`qwen38/golden`,
`qwen38/f32-i8head-forced`, `flash-next/a4-ours`, ...) - hundreds of MB per prompt.
`$B70_DATA/oracle-out/README.md` on the machine lists every set: what it is, the script and mode that made it, the
tests that read it, its date and size. A job's work in progress sits beside its set as `<set>.partial/` and is moved
into place when complete. `run_in_container.sh` mounts `$B70_DATA/oracle-out` at its own path, so container commands
name sets by their host paths. The tests read the same root (`B70_ORACLE`, from `B70_DATA` at configure time) and
skip (77) without it. `.gitignore` still has `oracle-out/` and `oracle-out-*/`, so a set made inside a tree by hand
is never committed.

### One golden set per checkpoint - 2026-08-26

A golden set is the oracle's answer **for one set of weights**, so it belongs to
exactly one checkpoint and overwriting one with another's output silently
changes what the gate means. There are two:

| directory | checkpoint | `lm_head` |
|---|---|---|
| `qwen38/golden-vishva007/` (was `oracle-out/`) | `Vishva007/Qwen3.8-27B-W4A16-AutoRound-GPTQ` (HF cache) | bf16 |
| `qwen38/golden-rtn/` | `~/models/qwen38-27b-w4g64-rtn/Qwen3.8-27B-w4g64` | **int4 g64** |

`golden.sh` takes `OUT_DIR` and neither default clobbers the other. It reads the
**committed** `tests/golden/prompts/*.ids` rather than re-tokenizing: the two
checkpoints ship the identical tokenizer, so re-running `tokenize.py` could only
be a chance to change the ids by accident. Verified byte-identical to the
`oracle-out/*.ids` the 2026-08-24 run used.

`run_in_container.sh` grew two knobs for this. **`ORACLE_SNAP`** is an absolute
host path to a snapshot, mounted read-only at `/snap` - the way to reach a
self-quantised checkpoint that never went through `hf download`; it takes
precedence over `ORACLE_MODEL`. **`ORACLE_THREADS`** caps `OMP_NUM_THREADS` and
`MKL_NUM_THREADS`, because the machine is shared and torch's default is every
thread on it. `dump.py` prints `torch.get_num_threads()` so the cap that was
actually applied is in the log rather than assumed - note that the reference
image capped a requested 28 at **22**.

```bash
# from the repo root
OUT_DIR=$B70_DATA/oracle-out/qwen38/golden-rtn \
ORACLE_SNAP=$HOME/models/qwen38-27b-w4g64-rtn/Qwen3.8-27B-w4g64 \
ORACLE_THREADS=28 tools/oracle/golden.sh

OUT_DIR=$B70_DATA/oracle-out/qwen38/golden-rtn \
ORACLE_SNAP=$HOME/models/qwen38-27b-w4g64-rtn/Qwen3.8-27B-w4g64 \
tools/oracle/check.sh
```

**Measured 2026-08-26**, three prompts serially, the machine under a 12-core vLLM XPU
kernel compile: **25 min 14 s** (prose 7:28, code 9:49, cjk 7:57) against
16 min 48 s on an idle machine. The output files are within ~100 bytes of the
`oracle-out/` ones - same 290-tensor manifest, same shapes.

### Two config vocabularies, and an int4 head

`dump.py` reads what `src/loader/quant.cc` reads, deliberately in the same
shape, because the golden gate is the only thing grading the two against each
other:

- `quant_method` `"gptq"` **or** `"auto-round"`; `packing_format`, when present,
  must be `"auto_round:auto_gptq"`.
- **A missing `desc_act` is auto-round's spelling of `false`, and it is proven,
  not assumed**: `dump.py` counts the `.g_idx` tensors in the snapshot and dies
  if there are any. A permutation needs a `g_idx` to carry it.
- **`lm_head` is dequantised like any other `.qweight`** - `map_name` already
  left it top level and `Qwen3_5ForCausalLM` already wanted `lm_head.weight`,
  so this needed no new branch. What it did need is memory:
  `dequant_gptq` gained an `n_chunk` column split (bit-identical - columns are
  independent, and the fixture writer asserts it at two widths, one of them
  ragged), used above 65536 columns. That is exactly one tensor, `[5120,
  248320]`, whose unchunked intermediates are ~25 GB on top of a ~47 GB state
  dict. `build_state_dict` prints which kind of head it found.
- **`model_extra_tensors.safetensors` is skipped cleanly on both checkpoints**:
  its tensors are all `mtp.*`, the duplicate-name check still runs over them
  first (that check is the 9B lesson), and nothing in the shard is materialised.
  The RTN checkpoint has 29 `mtp` tensors against the published one's 15, and 8
  of them are int4; the skip is by name and does not care.

### Exact commands and measured numbers

Run 2026-08-24 21:42-21:58 on the test machine (121 GB of RAM),
image `vllm-xpu-env-next-p314-t214-vxkp0:latest`, serially, `--gen 32` for all
three. The three commands were exactly the two-line `run_in_container.sh` form
above with `prose` replaced by `code` / `cjk`. Every number below is from the
per-prompt logs in `oracle-out/{prose,code,cjk}.log`.

| Prompt | ids | wall | load+dequant | prefill | 32 greedy | peak RSS | output | manifest |
|---|---|---|---|---|---|---|---|---|
| prose | 42 | 314.5 s | 117.9 s | 14.8 s | 181.7 s | 61.4 GiB | 296.6 MiB (311,030,384 B) | 290 tensors |
| code  | 61 | 324.9 s | 118.1 s | 19.0 s | 187.7 s | 61.5 GiB | 350.2 MiB (367,258,272 B) | 290 tensors |
| cjk   | 38 | 316.1 s | 117.7 s | 13.9 s | 184.4 s | 61.4 GiB | 285.3 MiB (299,192,968 B) | 290 tensors |

### The long prompt (`$B70_DATA/oracle-out/qwen38/golden/long.*`)

`tools/oracle/make_long_prompt.sh` builds **`tests/golden/prompts/long.ids`,
2820 ids** (20 repetitions of prose+code+cjk = 20 × 141), committed. It builds
the ID stream, not the text: `dump.py --prompt` takes an ids file, and the
tokenizer exists only inside the reference container. The readable
`long.txt` beside it is for review and nothing consumes it. **The consequence,
stated rather than glossed: `long.ids` is the concatenation of three id
streams, which is not the tokenization of the concatenated text** - a real
tokenizer would merge differently across each seam. That is irrelevant to the
gate, which compares the engine against the oracle on the same ids.

It is part of the primary checkpoint's golden set (the RTN checkpoint it was first staged for was retired; first
run 2026-11-12). From the repo root, detached, behind the machine's CPU job lock when it has one (`B70_CPU_LOCK`):

```bash
# the primary checkpoint is run_in_container.sh's default (ORACLE_MODEL, through the HF cache mount); ORACLE_SNAP
# would mount only the snapshot folder, whose files are links into blobs/ outside that mount
mkdir -p $B70_DATA/logs/oracle-long
OUT_DIR=$B70_DATA/oracle-out/qwen38/golden PROMPTS=long ORACLE_THREADS=22 \
  nohup setsid ${B70_CPU_LOCK:+flock "$B70_CPU_LOCK"} tools/oracle/golden.sh > $B70_DATA/logs/oracle-long/golden.log 2>&1 </dev/null &
OUT_DIR=$B70_DATA/oracle-out/qwen38/golden PROMPTS=long tools/oracle/check.sh
```

**Pre-registered cost, so the run has something to be scored against**
(every line labelled):

| term | figure | grade |
|---|---:|---|
| load + dequant | 118 s | **measured** (the table above; the three prompts are within 0.2 s of each other and it does not depend on `T`) |
| prefill forward | ~900 s | **estimated** - 14.8 s at 42 ids scaled linearly in `T` (the MLP is 70% of the FLOPs and is linear) plus 10% for the quadratic attention term: 14.8 × (2820/42) × 1.1 ≈ 1093 s, and the fixed part of the 14.8 s is unknown, so this is an upper-ish bound |
| 32 greedy | ~250 s | **estimated**, from ~5.8 s/token at 42 ids plus the deeper KV walk |
| **total, one prompt** | **20-40 min** | **estimated**, plus ~18 s of container start (**measured**) |
| peak RSS | ~70 GiB of the machine's 121 GB | **estimated** - 61.4 GiB **measured** at 42 ids, plus the 192 hook activations (192 × 2820 × 5120 × 2 B = 5.54 GB, **derived**), `logits` ((2820+32) × 248320 × 4 B = 2.83 GB, **derived**) and the eager attention scores (24 × 2820² × 4 B = 763 MB, **derived**, transient) |
| output file | ~8.5 GB | **estimated**, the three terms above plus 151 MB of GDN states and 4 MB of conv states |

**Reconciliation with the original estimate**, which said "hours-class - estimated from the
18-minute 32-id runs": that estimate scaled the whole 16 m 48 s three-prompt run
by prompt length; scaling the three terms separately (fixed load, linear
prefill, 32 decodes) gives the 20-40 min above. Both are estimates and neither
is measured yet; **the run's own `/usr/bin/time -v` is the number that goes in
the record**, and whichever it lands on, this sentence stays. Check
`df -h .` first and give the container **no** memory limit.

`ctest -R prefill_gate_long` SKIPs (77) until `$B70_DATA/oracle-out/qwen38/golden/long.golden.safetensors` exists,
then gates the prefill path at **C = 1024** over 2820 ids - two chunk
boundaries crossed in attention-over-cache and in the GDN state carry.

Wall is `dump.py`'s own (`time.time()`); the `docker run` wrapper adds ~17.5 s of
container start (5:32.0 / 5:42.4 / 5:33.7 measured by `/usr/bin/time`). Peak RSS
is `dump.py`'s own `getrusage(RUSAGE_SELF)` inside the container - do **not**
read the wrapper's 28 MB, which is the docker *client*. Serial total including
the reloads: 16 min 48 s. Each state dict is the same 851 tensors, 400
dequantised from int4, 50.10 GiB; each manifest is the same 290 tensors -
64 `resid` + 64 `mixer` + 64 `mlp` + 48 `gdn_state` + 48 `conv_state` +
`logits` + `tokens` - with only `T` (42/61/38) and the `logits` row count
(`T + 32` = 74/93/70) differing. Decode is ~5.8 s/token on CPU, memory-bound on
50 GB of bf16 weights.

The file sizes reconcile exactly against that manifest, which is a cheap check
that a golden file holds what it claims: prose = 70.1 MiB `logits` + 78.8 MiB
activations + 144.0 MiB GDN states + 3.8 MiB conv = 296.6 MiB; code =
88.1 + 114.4 + 144.0 + 3.8 = 350.2; cjk = 66.3 + 71.2 + 144.0 + 3.8 = 285.3.
Note that the 48 fp32 `[48,128,128]` recurrent states are ~half of every file
and do not depend on prompt length.

#### Sanity checks on the written files

Re-read by a separate process (`tools/oracle/check.sh`), not the writer's own
claim: `tokens` length, distinctness, `resid.L63` finiteness, and the
continuation decoded back through `tokenize.py decode`.

```
=== prose  (311030384 bytes)
  tokens: len=32 distinct=24 degenerate=False
  ids: [3113, 7810, 279, 1118, 479, 654, 8980, 1000, 381, 1142, 440, 279, 1834, 725, 2213, 13,
        3113, 11292, 279, 4220, 6092, 1000, 381, 6992, 11, 321, 539, 5600, 279, 72103, 1000, 381]
  resid.L63: shape=(42, 5120) finite=True min=-175.0000 max=352.0000
  logits: shape=(74, 248320) finite=True min=-15.3750 max=25.5000
  metadata: n_prompt=42 gen=32 attn=eager group_size=64
  decoded:
  |  By eight the first trawlers would be back with the day’s catch. By nine the whole town would be moving, and by ten the harbour would be
  repr: ' By eight the first trawlers would be back with the day’s catch. By nine the whole town would be moving, and by ten the harbour would be\n'
=== code  (367258272 bytes)
  tokens: len=32 distinct=24 degenerate=False
  ids: [271, 727, 40523, 17, 19490, 11, 750, 11, 15131, 1590, 198, 262, 460, 498, 1030, 8474,
        3620, 11, 750, 681, 15131, 8, 364, 343, 303, 2663, 60, 271, 727, 40523, 18, 19490]
  resid.L63: shape=(61, 5120) finite=True min=-182.0000 max=592.0000
  logits: shape=(93, 248320) finite=True min=-16.3750 max=30.0000
  metadata: n_prompt=61 gen=32 attn=eager group_size=64
  decoded:
  |
  |
  | def clamp2(values, lo, hi):
  |     return [min(max(v, lo), hi) for v in values]
  |
  | def clamp3(values
  repr: '\n\ndef clamp2(values, lo, hi):\n    return [min(max(v, lo), hi) for v in values]\n\ndef clamp3(values\n'
=== cjk  (299192968 bytes)
  tokens: len=32 distinct=28 degenerate=False
  ids: [29545, 271, 95815, 108553, 97663, 108447, 96494, 3709, 98844, 95895, 97771, 95726,
        114183, 101650, 100700, 1710, 271, 550, 220, 99737, 96863, 271, 99737, 96863, 95761,
        105064, 97463, 95793, 100830, 98252, 96019, 115534]
  resid.L63: shape=(38, 5120) finite=True min=-214.0000 max=632.0000
  logits: shape=(70, 248320) finite=True min=-18.3750 max=23.3750
  metadata: n_prompt=38 gen=32 attn=eager group_size=64
  decoded:
  | ️
  |
  | 我站在船舷边，看着对岸的轮廓慢慢清晰。
  |
  | ## 渡轮
  |
  | 渡轮是这座岛和大陆之间最古老的
  repr: '️\n\n我站在船舷边，看着对岸的轮廓慢慢清晰。\n\n## 渡轮\n\n渡轮是这座岛和大陆之间最古老的\n'
```

The three continuations as text:

- **prose** - ` By eight the first trawlers would be back with the day’s catch. By nine the whole town would be moving, and by ten the harbour would be`
- **code** - a blank line, then `def clamp2(values, lo, hi):` / `    return [min(max(v, lo), hi) for v in values]`, then a blank line and `def clamp3(values` - the model continued the file with the next function, which is what a code prompt should do.
- **cjk** - `我站在船舷边，看着对岸的轮廓慢慢清晰。` then a `## 渡轮` heading and `渡轮是这座岛和大陆之间最古老的` - grammatical Chinese, and it opens by completing the trailing emoji's variation selector (`️`), which is exactly the multi-byte behaviour this prompt exists to pin.

24 / 24 / 28 distinct ids out of 32: none degenerate. `resid.L63` and `logits`
finite in all three. `dump.py`'s own aborts (strict load, no surviving meta
tensor, `tokens` length, every GDN layer's state present, `resid.L63` finite)
also passed inside each run, or nothing would have been written.

### The Mac path: the oracle in a Linux container, layer-streamed (2026-10-04)

A 27B-class checkpoint dequantised to bf16 is 54-62 GB, and the x86_64 Mac's own Python
stops at torch 2.2 (no transformers 5). So the oracle runs on the Mac in a plain Linux
container, with the weights **streamed one decoder layer at a time** (`stream.py`). The
container was first built for Agnes 3.0 Flash (dropped 2026-11-07) - hence its
name; committed as the image `agnes-ref-img`, it is the Mac oracle image every later model's
tooling uses. The container (kept between sessions; `docker start agnes-ref` after a Docker restart):

```bash
# from the repo (or worktree) root on the Mac
docker run -d --name agnes-ref -v ~/.cache/huggingface:/hf:ro -v "$PWD":/ws -e HF_HOME=/hf \
  -w /ws python:3.12-slim sleep infinity
docker update --memory 28g --memory-swap 28g agnes-ref      # see "memory" below
docker exec agnes-ref pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1
docker exec agnes-ref pip install transformers==5.15.0 safetensors accelerate ninja py-spy
docker exec agnes-ref sh -c 'apt-get update && apt-get install -y g++ procps'   # stream.py's C++ dequant
```

Install torch from the CPU index **first** and never let a later `pip install` pull it
from PyPI (a bare `pip install accelerate` resolves torch to the 2.14.1+cu130 build);
`transformers==5.15.0` is the reference image's version. Then, e.g. one golden prompt
(`<snapshot>` the checkpoint's directory under `/hf/hub`):

```bash
docker exec -d -e HF_HUB_OFFLINE=1 -e PYTHONUNBUFFERED=1 -e TORCH_EXTENSIONS_DIR=/root/torch_ext \
  agnes-ref sh -c 'python3 tools/oracle/dump.py <snapshot> --stream --prompt /ws/tests/golden/prompts/prose.ids \
    --out /ws/<out dir>/prose.golden.safetensors --gen 32 --max-prompt 4096 > /ws/<out dir>/prose.log 2>&1'
```

(`HF_HOME=/tmp/hf` for anything that loads remote code: `/hf` is read-only and
transformers copies the checkpoint's modeling file into `$HF_HOME/modules`.)

What streaming changes, and what it does not:

- **The computation is the resident one.** The model is built on `meta` exactly as
  before; `dump.convert` (the same `dequant_gptq` rule, the same names) makes each
  layer's tensors when a forward pre-hook asks, the layer runs, a forward hook returns
  it to `meta`. The model's own forward, masks, rotary, cache and greedy loop are
  untouched. A worker thread dequantises the next layer during the current one.
- **`dequant_t`** (C++, built on first use by `torch.utils.cpp_extension`) is
  `dequant_gptq(...).t().contiguous()` bit for bit (one fp32 product, one RNE cast; a
  16-entry table per group and column); ~15x faster, and every tensor's first dequant
  re-does 64 columns with `dequant.py` and must be equal.
- **Grouped bf16 `conv1d` runs on one thread.** On the Mac's CPU (i9-9980HK, AVX2,
  16 vCPUs) torch 2.14's depthwise bf16 conv is 50-4000x slower multi-threaded (a
  10240-channel causal conv did not finish in 10 min); outputs are bitwise equal across
  thread counts. A wrapper on `torch.nn.functional.conv1d` (the modeling file calls it).
- **Memory.** Cap the container at 28 GB. Uncapped (Docker Desktop at 64 GB), the guest
  page cache over the 18 GB checkpoint plus kept layers grew the VM to 60 GB, macOS
  swapped 38 GB, and a decode step took 360 s instead of 43 s; Docker Desktop had to be
  restarted to give the memory back. Streamed, peak RSS is 22 GiB (embed + lm_head
  4.7 GiB resident, two layers, the mmapped shards). `--stream-keep N` keeps layers
  0..N-1 once loaded; on this Mac it does not pay.

Measured on Agnes 3.0 Flash, 2026-10-04 (prose, 42 ids, `--gen 32`): prompt forward 263 s, 32 greedy steps
2100 s (~66 s each), wall 2379 s; code 3118 s, cjk 1069 s (the Mac's load varies).

### The DFlash reference (2026-10-05)

`dflash_ref.py` is the drafter's definition in plain torch: float32 compute, bf16 weights upcast (the drafter's
linears once at load; the target's embedding / `lm_head` and the selector codebooks per use, in row
chunks), deterministic. Semantics ported from vLLM's Apache-2.0 `qwen3_dflash.py`,
`qwen3_dflash2.py` and the DFlash / DFlash 2 speculators (file header).

```python
d = load_drafter(drafter_snapshot, target_snapshot)        # Qwen/Qwen3.8-27B for embed + lm_head
ctx = d.context_kv(taps_from_resid(golden, d.cfg.target_layer_ids), positions)
out = d.draft_block(anchor_id, p, K, ctx, temperature=0.0)  # out.ids, cand_ids, unary, scores, q
```

- **Taps** are a dict keyed by exactly `target_layer_ids`; `taps[i]` is the residual AFTER target
  layer i (`resid.L{i}` in our dumps, `hidden_states[i + 1]` in transformers; vLLM's i + 1).
- **Block**: row 0 = the anchor (the token at p, no hidden state yet) at position p, rows 1..K =
  the mask token at p + 1 .. p + K; mask row j drafts the token at p + j. Only context positions
  < p are read. `1 <= K <= block_size - 1`.
- **Sampling** (temperature > 0 needs a seed): Gumbel-max keyed like vLLM by (seed, P - 1 + 2^30,
  token id); `q` is softmax(scores / T) on the row's 16 candidates (DFlash 2) or over the head (v1).
- **A DFlash v1 config** with `layer_types` and no `is_causal` resolves to *causal* sliding layers and
  non-causal full layers: vLLM's rule (`_dflash_layer_causal`).

The tests take ~10 s; the last one loads `z-lab/Qwen3.8-27B-DFlash2` (+ `syvai/...-W4A16`) and the
`Qwen/Qwen3.8-27B` embedding / head from the HF cache (~16 GB RSS, estimated: not yet run) and prints SKIP when they are not
there. On the Mac, in `agnes-ref-img` (the Mac path's container, committed; torch 2.14.1+cpu,
safetensors), capped at 28 GB:

```bash
# from the repo (or worktree) root on the Mac
docker run --rm --memory 28g --memory-swap 28g -v "$PWD":/ws -w /ws \
  -v ~/.cache/huggingface:/hf:ro -e HF_HOME=/hf -e HF_HUB_OFFLINE=1 \
  agnes-ref-img:latest python3 tools/oracle/test_dflash_ref.py
```

On the GPU machine: `tools/oracle/run_in_container.sh 'HF_HUB_CACHE=/hf/hub python3 tools/oracle/test_dflash_ref.py'`
(the script points `HF_HOME` at a scratch dir; `HF_HUB_CACHE` sends `find_snapshot` to the
read-only cache mount). Not yet run there.

### The DFlash P0 (2026-10-06)

Two scripts and a driver, on the Mac:

```bash
# from the repo (or worktree) root; detached, resumable, log in $B70_DATA/oracle-out/qwen38/dflash-p0/p0.log
DRY_RUN=1 tools/oracle/dflash_p0.sh                       # the plan, ~1 min, 6 GB container
nohup tools/oracle/dflash_p0.sh > /dev/null 2>&1 &        # the run (28 GB container)
```

- **`dump_taps.py`** runs `Qwen/Qwen3.8-27B` (bf16, layer-streamed, fp32 matmuls as the int8 KV
  repeat) over each source's [prompt + recorded continuation] and writes
  `$B70_DATA/oracle-out/qwen38/dflash-p0/dumps/<corpus>__<label>.taps.safetensors`: the residual after layers 5, 19,
  33, 47, 61 (`resid.L{i}`, the drafter's `taps[i]`) from `n_prompt - 2048` on (the drafter's
  window never reads older context from an anchor in the continuation), the bf16 greedy next id
  per position (ids < 248077, ties to the lower id), the top-64 logits and the logsumexp (a
  later sampled pass needs no re-dump). Sources are batched, right-padded, up to
  `--batch-tokens` (8192): the padding is causal-safe (bitwise, tested), but a batch is not
  bitwise a one-sequence forward - the GDN core's fp32 batched matmuls block differently with
  the batch shape (a few bf16 ulps per layer; `test_dump_taps.py` says how much).
- **`dflash_accept.py`** drafts at every anchor of the continuation (n_prompt <= p <= N - 7),
  one block per K = 1..7, and keeps the longest prefix equal to the bf16 greedy ids. A row is
  censored at the depth where the recorded text leaves the bf16 greedy path (the recorded
  continuations come from the int4 engine / oracle, so they mostly - not always - agree).
  Reports alpha per depth, `E_K = 1 + sum_i prod_{j<=i} alpha_j` tokens per verify, the
  length histogram, per corpus (the source name's prefix) and arm.
- **Sources:** the golden prompts with the 32 greedy ids of the 2026-08-24 oracle
  (`GOLDEN_CONT_DIR` takes longer recorded continuations), the A4 set (34 scenarios, 2613
  output ids: the reference text of `tests/server/toolcall_expected.json` re-encoded, bf16
  backend first, via `tools/spec/lookup_accept.py`'s `load_a4`), and `EXTRA_SOURCES`.
- **Cost (estimated by `DRY_RUN`, assumed rates):** dumps ~5 h on an idle Mac (12 streamed
  forwards at ~6.5 min each + ~4 PFLOP), peak ~12.5 GiB; acceptance ~0.4 h per drafter arm
  (2487 anchors x 35 drafter rows + 28 head rows), ~16-20 GiB.

Tests (tiny models, a minute; `dflash_p0.sh`'s `check` step runs both):

```bash
docker run --rm --memory 6g -v "$PWD":/ws -w /ws agnes-ref-img:latest python3 tools/oracle/test_dump_taps.py
docker run --rm --memory 6g -v "$PWD":/ws -w /ws agnes-ref-img:latest python3 tools/oracle/test_dflash_accept.py
```

### The Qwen3.8-Flash-Next reference (2026-10-09)

`qwen4exp_ref.py` runs **transformers 5.24**'s own `Qwen4ExpForCausalLM` (it refuses any
other release line; 5.24.1 in the image) - eager attention, the `grouped_mm` experts implementation (5.24's default), bf16 -
layer-streamed (`stream.attach`) on any of the forms: the original's fused bf16 experts (sliced per
expert), our per-expert int4 g64 (`stream.dequant_t`: `bf16(float(q - 8) x float(scale))`,
qzeros checked to be 0x77777777), the tiny model's per-expert fp32. Both name forms are read
(`model.language_model.*` and the tiny's `model.layers.*`); `mtp.*` and `model.visual.*` are not part of it.
Three pieces a plain layer-streamed reference does not need:

- **the PLE table is never materialised** (102.4 GB): `ngram_embedding` is replaced by `PleLookup`, 16 rows
  a token by numpy memmap from the shards, or from the int8 PLE file (`--ple int8:<dir>`: per head
  `ple.h<h>.q` I8 / `ple.h<h>.s`, a row is `bf16(float(q) x float(s))` - the engine-format reference).
  transformers' own hash makes the ids from the checkpoint's I64 buffers; a gather has no rounding.
- **the QSA indexer caches each complete block's key** (fp32 mean of 4 raw keys -> bf16 -> `k_layernorm`
  -> RoPE at the block start) beside the cache instead of recomputing every block for every query; the
  per-query scores are the same matmul at the same shapes, so the selection and the attention are
  transformers' bit for bit (`test_indexer_cache_bitwise`; on real weights `hfcheck`).
- **the MTP head** (`qwen4exp_mtp.py`), which transformers drops: vLLM's wiring on transformers' own
  `Qwen4ExpTextDecoderLayer` - `fc_embedding(norm(embed))` added at unit weight to every stream of
  `fc_hidden` applied per stream to the ONE-RMS-over-10240 normed main pre-mixer hidden
  (`MtpHead(norm="per_stream")`: the alternative norm), the head's own QSA layer and 512 experts, its own final mixer ->
  the shared `lm_head`; it returns the logits and its pre-mixer hidden (the next draft step's R). Steps
  >= 2 reuse step 1's token list when `share_sel` (decided) - **vLLM's default is a fresh
  selection per step** (its reuse is the opt-in `index_share_for_mtp_iteration`, absent from the
  checkpoint's config): see the facts sheet. `chain` drafts k steps from every row; `accept` is
  mtp_accept.py's teacher-forced acceptance; `trace_routes` the head's step-1 routes.

It runs on the image's own transformers (no site beside it). 5.24's indexer returns the boolean selection mask alone
and `Qwen4ExpTextAttention.forward` combines it with the causal mask, so `cached_indexer_forward` returns that mask too
(the combine is the model's own); the model takes and returns `cache` where 5.19 said `past_key_values`.
Facts: `qwen4exp_facts.py` (torch-free, reads a snapshot or
`hf:REPO` by range requests).

Subcommands: `run <snapshot> --prompt <ids> --out <p>.golden.safetensors [--gen 32] [--layers N] [--ple
bf16|bf16:<snap>|int8:<dir>] [--chunk C] [--logits-tail L] [--act-tail A]` (the golden layout is in the
module docstring: `H.L*` / `mixer.L*` / `moe.L*` for the last A prompt rows and every generated row,
`route.{ids,w,gap}.L*` for every row - ids in the router's topk order, which is the `grouped_mm`
combine's slot order -, `qsa.sel.L*` for rows >= 2051 and `qsa.gap.L*` for every row, `ple.ids`, the
last L rows' logits, `tokens`, `nll`; long prompts are prefilled in chunks of 2048 through the cache,
which is transformers' own chunked forward - `test_chunked_prefill_equals_hf`); `ppl`; `hfcheck <snapshot>
--layers N` (transformers' own per-query indexer against the cache, bitwise or exit 1); `trace` (
below); `facts`. `--layers N` truncates the reference identically to the engine's development mode; a
cached run needs N >= 4 (transformers' `DynamicCache` takes the length from an attention layer) and N >= 2
for the PLE layer.

Tests (the oracle image capped at 8 GB / 4 CPUs, the tiny model in `$B70_DATA/oracle-out/flash-next/tiny` or the HF
cache; measured 2026-10-09 on the Mac shared with another 16-core container: the reference suite about
an hour - the 2100-row bf16 eager forwards dominate -, the MTP suite ~10 min, all pass):

```bash
# from the repo (or worktree) root (TORCH_EXTENSIONS_DIR keeps dequant_t's compiled extension between runs)
docker run --rm --memory 8g --memory-swap 8g --cpus 4 -e OMP_NUM_THREADS=3 -e HF_HUB_OFFLINE=1 \
  -v "$B70_DATA/oracle-out:$B70_DATA/oracle-out" -e TORCH_EXTENSIONS_DIR=$B70_DATA/oracle-out/flash-next/torch-ext \
  -v "$PWD":/ws -w /ws b70-oracle:latest sh -c \
  'python3 tools/oracle/test_qwen4exp_ref.py && python3 tools/oracle/test_qwen4exp_mtp.py'
```

`test_qwen4exp_ref.py` (F1): the streamed port = transformers un-streamed **bitwise** on the tiny model in
bf16 and fp32 (40 and 2100 ids + 8 cached decode steps: logits and every layer's 4-stream residual), in
chunks of 512, at rows 2047..2060 of the indexer (prefill and decode); one test per trap - the HC rounding
chain (restated ops = the module, a whole GDN layer recomposed), PLE ids (EOS at 0 / 1 / 5 / twice, left
padding, a decode boundary, the I64 constants = the formula), the sigmoid gate, the v-head map `h // 3`,
router ties (16 experts top-4 with two identical router rows: `route.gap == 0` exactly where the pair
straddles the cut - and torch did NOT always pick the lower id), `--layers N`, int4 g64 (the
dequant rule; the forward = transformers on the dequantised twin), the original's fused experts, the int8
PLE file, the original's names = `expected_names` (from `$B70_DATA/oracle-out/flash-next/meta/orig` - its
config + index - when present), the trace = the run's routes, the CLI (`run`'s layout, `hfcheck`, `facts`).
`test_qwen4exp_mtp.py`: the head = an independent build from transformers' modules (with transformers' own
per-query indexer) wired as `V/nvidia/mtp.py` reads, bitwise for step 1 over every row and step 2 from three
rows, both norm forms; unit injection, fc_hidden per stream, skip_topk, the pre-mixer hand-off, the norm
forms differ, acceptance and the head's trace routes. `qwen4exp_make_tiny.py` writes the variants (hidden
128, any layer pattern, experts / top-k, forms tiny / bf16 / ours, tied router rows, `mtp.*`, a
smaller indexer budget, a dequantised twin, the int8 PLE file).

**Regenerate before trusting the 5.24 port.** The reference was ported from 5.19.0 to 5.24.1 by reading both
releases' sources only; nothing below has been run on 5.24 yet. Everything made under 5.19.0 is stale until
it is rebuilt and the tests pass on the box CPU (`tools/box_validate/qwen4exp_oracle.sh`, or `run_in_container.sh`):

1. The tests, in this order (a failure here means the port is not bitwise 5.24's own forward - stop there):
   `Q4EXP_TINY=<the HF-cache snapshot of qikp/tiny-random-Qwen4-Exp_Qwen3.8-Flash-Next> python3 tools/oracle/qwen4exp_tiny_check.py $Q4EXP_TINY`,
   `python3 tools/oracle/test_qwen4exp_ref.py` (with `Q4EXP_TINY` set; an hour on 3 threads),
   `python3 tools/oracle/test_qwen4exp_mtp.py` (it writes its own tiny with a head), `python3 tools/oracle/test_qwen4exp_routes.py`
   (no model: it does not depend on the port, run it anyway), `python3 tools/toolcall/test_oracle_batched.py test_qwen4exp`
   (the A4 reference's batched path against its sequential one, on a tiny `qwen4exp_make_tiny.py` writes) and
   `python3 tools/toolcall/test_oracle_generate.py` (its `test_qwen4exp_tiny_one_scenario`, with `Q4EXP_TINY_SNAP` naming the
   tiny beside the original's tokenizer.json).
   `python3 tools/oracle/test_offload_curve.py test_tiny_model_traces` runs the same reference through `trace`.
2. The committed fixtures made under 5.19.0, each rebuilt with its command and then checked with the C++ test that reads it
   (a diff in the `.h` is expected to be the header comment only: 5.24's modules are numerically the same ops, and any
   other change needs explaining before it is committed):
   - `tests/kernels/qwen4exp_fixture.h` - `tools/oracle/qwen4exp_fixture.py > tests/kernels/qwen4exp_fixture.h` (the
     command in its docstring), read by `tests/kernels/qwen4exp_ref_test.cc`;
   - `tests/loader/qwen4exp_ple_fixture.h` - `python3 tools/oracle/qwen4exp_ple_fixture.py <the original's config.json>
     tests/loader/qwen4exp_ple_fixture.h`, read by `tests/loader/qwen4exp_ple_test.cc`;
   - `tests/tokenizer/qwen4exp_tokenizer.json` - `tools/tokenizer/dump_qwen4exp.py` (its header names transformers), read by
     `tests/tokenizer/qwen4exp_tokenizer_test.cc`.
3. The reference sets made under 5.19.0 (under `$B70_DATA/oracle-out/flash-next/`: the golden `*.golden.safetensors` of
   `qwen4exp_ref.py run`, the traces of `trace`, the A4 tool-call set of `tools/toolcall/a4_ref.sh qwen4exp`, the MTP head
   references of `qwen4exp_mtp_fixture.py`, the judge references) carry `transformers: 5.19.0` in their metadata. A set is
   valid as it is when a rerun of one prompt (`qwen4exp_ref.py run ...` on `q4exp_short`) reproduces it bitwise; otherwise
   rerun it. `tests/golden/prompts/q4exp_*.ids` come from the tokenizer (`qwen4exp_prompts.py --check`), not the model.

**The real runs (CPU, queue row 30)**: the maintainer's validation runs them in the stages `tests | tiny |
ours | layers N | ppl | hfcheck | trace` (per prompt resumable,
`MemAvailable` floor 64 GB for real weights, exit 77 without the snapshot; `DRY_RUN=1` prints every command
and the ESTIMATED times). Golden prompts: `tests/golden/prompts/q4exp_{short,4k,8k,32k,agentic}.ids`
(`qwen4exp_prompts.py`, from the original's tokenizer; `q4exp_agentic.json` is an original coding session on
this repo through the checkpoint's template). RAM / time per prompt are ESTIMATED until row 30 measures them
(the table is in the script's DRY_RUN output: ~10 min for `q4exp_short` to ~1.5-2 h for `q4exp_32k`).

#### The routing traces (the input of the offload curves)

`qwen4exp_ref.py trace <snapshot> --source NAME:IDS ... [--opencode DIR] --out <dir> [--batch 8] [--chunk
2048]`: one teacher-forced forward per source (no generation), layer-major across the batch (one pass reads
each layer's weights once for all sources; chunks through each source's own cache), written as
`<dir>/<name>.routes.safetensors` (sources already written are skipped):

| tensor | dtype / shape | what |
|---|---|---|
| `ids` | i32 [T][L][k] | each row's top-k per layer, **ascending expert id** |
| `p` | f32 [T][L][k] | the router's renormalised probabilities in fp32 (before the bf16 cast), aligned with `ids` |
| `onorm` | f32 [T][L][k] | the L2 norm of each routed expert's output (bf16, before the routing weight) - REAP's `\|\|f_e(x)\|\|`, read from `grouped_mm`'s own down projection |
| `mtp_ids`, `mtp_p`, `mtp_onorm` | [T][k] | the MTP head's step-1 routes on (R_t, t+1) when the checkpoint has `mtp.*`; row T-1 has no next token (-1 / 0) |

Metadata: model, checkpoint path and revision, transformers, source, T, layers, top-k, experts, chunk, and
the format line. REAP's score for (layer, expert) is the mean over the rows that route to it of `p x onorm`
(the swap simulation); the hit-rate curves need only `ids`. `test_trace_equals_run`: the trace's routes are
the sequential run's, and three sources batched equal each alone.

#### The PLE hash fixture

`qwen4exp_ple_fixture.py <the original's config.json> tests/loader/qwen4exp_ple_fixture.h` writes the C++
fixture `qwen4exp_ple_test` holds `loader/qwen4exp_ple_hash.h` to: for bases 20,000,000 and 1000,
transformers 5.24's own multipliers (`_build_layer_multipliers`), head sizes and offsets (the
`Qwen4ExpTextNGramEmbedding` constructor's prime walk), and for 64 token sequences (EOS at every slot of the
short ones, a missing predecessor, the ids 0 and 248319) the 16 row ids of the last token as the module's
own `forward` computes them (built on `meta`, its embedding swapped for a recorder), each cross-checked
against `qwen4exp_ref.ple_hash_ids`. Seconds; the output is committed:

```bash
docker run --rm --memory 8g --cpus 4 -v "$B70_DATA/oracle-out:$B70_DATA/oracle-out" -v "$PWD":/ws -w /ws \
  b70-oracle:latest python3 tools/oracle/qwen4exp_ple_fixture.py $B70_DATA/oracle-out/flash-next/orig-small/config.json \
  tests/loader/qwen4exp_ple_fixture.h
```

### The A4 reference, batched (2026-10-08)

`tools/toolcall/oracle_generate.py --batch N|auto --resident none|auto` (what
`tools/toolcall/a4_ref.sh` runs by default since branch `a4-ref-batched`: `BATCH=auto
RESIDENT=auto`; `BATCH=1 RESIDENT=none` is the old run, byte for byte the old code path) for the
MoE references, Kolibri (`KolibriRef.forward_many`) and Flash-Next (`qwen4exp_ref.layer_major`):

- **Layer-major, each sequence alone.** Up to N scenarios are in flight; a pass takes every one
  through decoder layer 0, then every one through layer 1, ... - each layer's weights read (and
  dequantised) once for the pass: stream.py's hold mode keeps a layer materialised until
  every sequence has run it, `LazyExperts` fills each routed expert once per layer pass,
  Kolibri's `LayerWeights` (dense part and expert cache) are shared by the pass. Nothing else is
  shared: each sequence runs the sequential path's own calls on its own `[1, T]` tensors and its
  own cache (Kolibri: `forward()` split at its layer loop, one `decoder_layer` body for both). No op ever sees two
  sequences - no padding, no concatenated rows, no batch-shaped GEMM - so a row's bits cannot
  depend on what else is in the batch, ragged prompts and positions are free, and the head runs
  over every row exactly as `forward()` runs it (the last row is kept). A sequence that ends
  (EOS kept, or its cap) is written at once and its slot refilled: a new prompt's forward shares
  a pass with the others' decode steps.
- **Resident weights.** `--resident auto` keeps dequantised weights once read in what the
  memory plan leaves: every layer's dense part (stream.py's `keep`), then
  whole layers of experts (`LazyExperts(keep=)`: per-layer buffers filled on demand and never
  overwritten). The values are the dequant's, read from RAM instead of
  recomputed. Kolibri: batching only.
- **The memory plan** (`batch_plan`, printed first in `ref.log`, ESTIMATES from config.json): the
  cap (the cgroup's, i.e. MEM), the base (embed + head, the streamed layer and its prefetch, the
  expert buffers), the largest single forward (the longest prompt: `[T, V]` logits, eager
  attention's scores - sequences run one at a time, so one is live), per sequence (KV / GDN
  state at the longest prompt + N new ids), in 85% of the cap less 2 GiB; auto batch at most 4.
- **Each greedy step's top-1 minus top-2 logit** goes to `<name>.bf16.gap` (both modes), and
  `tools/toolcall/compare_ref.py A B` compares two runs id for id - the first differing position
  and both gaps there - and gap for gap where both wrote them.
- **Tests** (`tools/toolcall/test_oracle_batched.py`, agnes-ref-img, 4 CPUs, ~4 min; run
  2026-12-05: Kolibri and the CLI pass, Flash-Next SKIPs there as it needs transformers 5.24): tiny random Kolibri (bf16, sliding + full) and Flash-Next (int4 g64, streamed,
  lazy experts; transformers 5.24) checkpoints through `moe_runner` as the A4 run loads them; five
  ragged prompts (1-17 ids), a cap per prompt, an EOS set making two sequences stop early at
  different lengths and others at their caps; batch 2 (refills), 3 (reverse order) and 5 - **ids
  and every logits row the greedy loop read, `torch.equal` against the sequential path**, and the
  same with dense + half the expert layers resident (sequential and batch 3); the CLI end to end
  (`--batch 1` and `--batch 3` file for file, one scenario resumed untouched, `--only`,
  `--resident auto`). `test_oracle_generate.py` (no torch): the
  scheduler feeds every sequence exactly greedy()'s (ids, pos) at batch 1 / 2 / 4 / 6;
  compare_ref. The existing test_kolibri_ref passes unchanged.
## The gate: what these files are compared against, and what it proved

`tests/golden/golden_gate_test.cc` is the consumer of everything above. The full
story - the divergence classes, the magnitudes, the `code` prompt's anomalous
position - is `docs/14-golden-gate.md`; this section is how to run it and the
one-line result.

```bash
ctest --test-dir build --output-on-failure -R golden_gate_test
# the full diagnostic log (per-layer tables, attribution traces, every step):
./build/tests/golden_gate_test "$B70_DATA/oracle-out/qwen38/golden" "$PWD/tests/golden/prompts"
```

The three prompt id files are **committed** as
`tests/golden/prompts/{prose,code,cjk}.ids` - the same 42 / 61 / 38 ids the
`prompt_ids` metadata above records, pulled from `oracle-out/` and small enough
to version. The `.safetensors` are not committed and never leave the machine that made them; when
they are absent the test exits **77**, which ctest reports as SKIP.

Per prompt the test ingests the ids one per replay (reading the per-layer
residual tap after each), then generates 32 ids as 32 × `generate(1)`, reading
`buffers().logits` before each step so a mismatch can be reported with both
top-5 sets. What it asserts:

| | Bar | Measured 2026-08-25 |
|---|---|---|
| 32 generated ids == `tokens` | **exact - the gate** | 32/32 on all three prompts |
| `gdn_state` vs `gdn_state.L{i}`, per GDN layer | cosine ≥ 0.999 | min 0.999537, 0 of 144 below |
| per-layer residual tap | diagnostic, `**LOW**` under 0.999 | 36 of 9024 (layer, position) pairs low, all on 3 positions of the `code` prompt |
| logits at each decision row | diagnostic | 0.999844 … 0.999989 over 96 rows |

Two things about the tap comparison are easy to get wrong and are worth
repeating here, because they are properties of *these files*:

- the engine's `tap[i]` is **not** `resid.L{i}`. It is the residual with layer
  *i*'s mixer folded in and its MLP not yet folded, so the test builds
  `bf16(resid.L{i-1}[t] + mixer.L{i}[t])` in fp32 and rounds RNE. Layer 0 has no
  `resid.L-1` - these files contain no embedding tensor - so the embedding rows
  are gathered from the loaded model instead;
- layer 63's post-MLP residual has no tap. `resid.L63` is compared against the
  engine's `b.resid` after the fence, which is that same vector.

The engine reproduced all three continuations recorded above id for id,
including the CJK prompt's completion of the trailing emoji's variation
selector.

## What is in a golden file

Batch is always 1 and the batch dimension is squeezed out.

| Name | dtype | shape | Meaning |
|---|---|---|---|
| `resid.L{0..63}` | bf16 | `[T, 5120]` | decoder layer output (the residual stream after the MLP add) |
| `mixer.L{0..63}` | bf16 | `[T, 5120]` | `linear_attn` / `self_attn` submodule output, before the residual add |
| `mlp.L{0..63}` | bf16 | `[T, 5120]` | `mlp` submodule output, before the residual add |
| `gdn_state.L{i}` | f32 | `[48, 128, 128]` | recurrent state after the prompt, the 48 GDN layers only |
| `conv_state.L{i}` | bf16 | `[10240, 4]` | conv window after the prompt, the 48 GDN layers only |
| `logits` | f32 | `[T + gen, 248320]` | every prompt position, then one row per generated step |
| `tokens` | i32 | `[gen]` | the greedy continuation |

`logits[t]` for `t < T` is prompt position `t`, and `tokens[0] =
argmax(logits[T-1])`. `logits[T+j]` is the forward that consumed `tokens[j]`, so
`tokens[j+1] = argmax(logits[T+j])`; the final row's argmax is deliberately not
in `tokens` - it is a free extra check for the engine.

File metadata carries the snapshot path, the prompt ids, `gen`, the attention
implementation and the group size.

`dump.py` aborts rather than writing a doubtful file if: the state dict does not
load `strict=True` (it prints the full missing/unexpected lists), a meta tensor
survives the load, `tokens` is not `--gen` long, a GDN layer contributed no
state, or `resid.L63` contains a NaN/Inf.

## The trust chain

Nothing here is trusted absolutely. Each link is trusted only against the next
one, and it is worth being explicit about where the chain currently ends.

1. **The bits - the *convention*, not the values.** `dequant.py` fixes the one
   meaning of the int4 nibbles: nibble order within the `[K/8, N]` u32 word,
   zero point 8 (`q - 8`, no `qzeros` stream), the group axis (64 along `K`),
   and the packing. `tests/golden/dequant_fixture.safetensors` pins **that
   convention** bit-exactly against the C++ side, and that is all it pins.

   It is **not** a claim that the engine and the oracle hold equal weight
   values, because the engine never materialises a weight: `gemv.cl` computes
   `scale · Σ(q − 8)·x` with the products and the sum in fp32 and the scale
   applied once per group of 64, while `dequant.py` materialises
   `bf16(scale · (q − 8))` and torch then multiplies bf16 weights by the
   activations. Two different accumulation orders and two different rounding
   points on the same bits. That divergence is **expected, and it is the
   engine that is the more accurate of the two** - measured at roughly
   **0.2% RMS per weight** (the bf16 mantissa is 8 bits; a per-weight RNE cast
   costs ~2⁻⁹ relative). Read a disagreement of that order as this, not as a
   bug; the golden test's gate is token equality for exactly this reason.

   The decision of **2026-08-25** removed one member of this family
   deliberately: RMSNorm weights are now stored fp32 `1 + w`, so the norm
   multiplier no longer carries a bf16 rounding the reference never had (docs
   13, "What the loader bakes in"). What is left is the GEMV accumulation
   difference above, which is inherent to not materialising weights.
2. **The math.** The oracle runs those weights through `transformers` 5.15's
   pure-torch `modeling_qwen3_5.py` on CPU, `attn_implementation="eager"` (fp32
   softmax), deliberately without `fla`. That reference implementation - not
   our kernels - decides what the correct activations are.
3. **The engine.** **The golden test compares the engine against THESE
   files** - and as of **2026-08-25 it passes, 96/96 token ids exact** (re-read
   under the 2026-08-26 decision as 94 determined-exact + 2 tie-agreements)
   (`docs/14-golden-gate.md`): `oracle-out/{prose,code,cjk}.golden.safetensors`
   the ones produced by the run recorded above. Per-layer `resid`/`mixer`/`mlp`,
   the GDN and conv states after the prompt, the logits rows and the 32 greedy
   token ids. Their metadata pins the snapshot path, the prompt ids, `gen`, the
   attention implementation and the group size, so a golden file always says
   what it is a golden file *of*. Regenerate and the comparison target changes;
   that is the point of recording the exact numbers above.

What links 1-3 on their own do **not** prove is that the checkpoint was unpacked
the way its author packed it. Link 1 is exactly what makes link 3 meaningful and
also what limits it: the C++ loader and the oracle are pinned to the *same*
`dequant.py` convention (bit-exactly, by test), so a convention that is wrong
moves the engine and the oracle **together** and the golden test still passes.

4. **The third implementation.** A one-off vLLM run (its script has since been removed) did vLLM's own greedy
   generation on the same checkpoint and the same three prompt id files -
   vLLM's GPTQ unpack (`XPUwNa16LinearKernel`), its Triton GDN kernels, its
   FlashAttention, on the XPU: nothing shared with either of the paths above
   except the checkpoint's bytes. **Run 2026-08-25: 96/96 token ids
   element-exact against the golden `tokens`, on both the compiled and the
   `enforce_eager` path.** The chain is closed for these three prompts, and
   `dequant.py` is cross-checked rather than merely self-consistent. Full
   record - command, ids, caveats - in docs/14-golden-gate.md, "The third implementation".

> **The chain has a resolution limit, found 2026-08-26 and recorded in
> docs/14 ("Undetermined rows: the rule, and why it is not a weakening").** `dump.py` records
> `out.logits[0].to(torch.float32)`, and `out.logits` from a bf16 model *is*
> bf16 - so every value in a golden `logits` tensor lands exactly on the bf16
> grid (verified: zero low 16 bits, all six files). The reference therefore
> carries ~8 mantissa bits at a decision, and **two candidates inside one ulp of
> each other are indistinguishable to it**. Measured: `$B70_DATA/oracle-out/qwen38/golden-rtn/prose` has
> **3 decision rows where the top two logits are bit-identical**, and
> `oracle-out/cjk` has **2** - the latter has been there since the sets were
> made, and the engine happened to agree with `torch.argmax`'s lowest-index
> tie-break on both. On the RTN set it does not, at the first one, and the gate
> reads 79/96. This is the point where "the engine is the more accurate of the
> two" stops being a footnote and starts deciding a token.
>
> **Resolved 2026-08-26**: such a row is UNDETERMINED, and the gate
> asserts membership of the golden argmax set there instead of torch's
> lowest-index tie-break, at unchanged strictness everywhere else. Both gates
> are green under it - 187 of 187 determined rows element-exact across the two
> checkpoints. The reference's resolution limit is now a property the gate
> *knows about* rather than one it trips over. docs/14 has the decision.

Read a future three-way disagreement like this:

- **engine ≠ oracle** → an engine bug (kernel, layout, fusion, fp32 accumulation
  boundary). The oracle is the reference; the engine is wrong.
- **engine == oracle, both ≠ vLLM's greedy output** → **the dequant convention
  is the common suspect**, because it is the one thing the engine and the oracle
  share and vLLM does not. Check `dequant.py` first - zero-point handling
  (`q - 8` vs. an explicit `qzeros`), the group axis, the `[K/8, N]` packing
  order and nibble ordering, `desc_act`/`g_idx` - before touching a kernel.
- **all three agree** → the chain is closed. *(This is the 2026-08-25 result.)*

## Decisions worth knowing

- **Model built from the config, not `from_pretrained`.** The checkpoint is
  GPTQ; `from_pretrained` would hand it to a quantisation backend and we would be
  testing that backend, not our own dequantisation. `dump.py` instead builds the
  module tree on the `meta` device and loads our state dict with
  `assign=True` - which also means the ~55 GB of bf16 weights exist once, not
  twice. The meta build leaves the non-persistent RoPE `inv_freq` buffer empty,
  so `dump.py` rebuilds `model.model.rotary_emb` on CPU and then asserts that no
  meta tensor survived.
- **`attn_implementation="eager"`**, because that path takes the softmax in fp32,
  which is the contract doc 03 records and the kernels implement.
- **GPTQ `qweight` is `[K/8, N]` = `[in/8, out]`**, so `dequant_gptq` returns
  `[in, out]` and `dump.py` transposes it into `nn.Linear`'s `[out, in]`.
- **GDN states are read straight after the prompt forward and cloned**: the
  decode loop mutates `cache.layers[i].recurrent_states[0]` in place.
- **`tokenize.py` shadows the stdlib `tokenize` module** that `inspect` (and so
  torch and transformers) import. Both scripts drop their own directory from
  `sys.path` before importing anything third-party; do the same in any new script
  in this directory, or run it with `python -P`.
- **Never give the container a memory limit** and run one prompt at a time; the
  test machine has 121 GB and the dequantised model wants a large fraction of it.

### Inkling 2 Mini text oracle

Run from the repository root in a CPU Python environment. Install the
dependencies in `tools/oracle/inkling2_requirements.txt` using a CPU Torch
wheel. The self-test loads the tiny checkpoint through the pinned
Transformers model and checks every visit and logits in FP32 and BF16.
The upstream loader dequantizes the parity fixture in FP32 before its
forward weights are cast. This retains the release's FP32 NVFP4 outer scale.

```sh
python -m pytest -q tools/oracle/test_inkling_ref.py
python -m tools.oracle.inkling_make_tiny $B70_DATA/oracle-out/inkling/tiny/checkpoint
printf '%s\n' '3 7 11 19 31 3 7 11 19 31 3 7 11 19 31 3 7 11 19 31' > $B70_DATA/oracle-out/inkling/tiny/prompt.ids
python -m tools.oracle.inkling_ref run $B70_DATA/oracle-out/inkling/tiny/checkpoint \
  --prompt $B70_DATA/oracle-out/inkling/tiny/prompt.ids --out $B70_DATA/oracle-out/inkling/tiny/prose.golden.safetensors \
  --dtype fp32 --gen 8 --chunk 8
python -m tools.oracle.inkling_ref acceptance $B70_DATA/oracle-out/inkling/tiny/checkpoint \
  --prompt $B70_DATA/oracle-out/inkling/tiny/prompt.ids --rounds 8
```

The golden file contains `logits`, `tokens`, `nll`, and the visit traces
`H.L*`, `route.ids.L*`, `route.w.L*`, and `route.gap.L*`. The iteration
suffix is the visit index. `K.L*` and `V.L*` hold each visit's remaining KV
after generation, and `tap.*` contains the configured DSpark inputs.
The acceptance command uses synthetic post-dense draft rows and the recurrent
head against greedy target tokens. Dense draft inference is outside this check.

### d1-Omni-2B text reference

On the box in `~/b70/venvs/d1` (`tools/oracle/d1_requirements.txt`), from the repository root, 8 threads beside GPU
work. The pinned revision's code is read from the Hugging Face cache; the weights in place.

```sh
python -m pytest -q tools/oracle/test_d1_ref.py
S=~/.cache/huggingface/hub/models--LiquidAI--d1-Omni-2B/snapshots/a0b7ef8eb06a45718a171cf08ac774a5d34432b8
python -m tools.oracle.d1_ref facts $S
python -m tools.oracle.d1_ref run $S --request REQ.json --out OUT/NAME.d1.safetensors --dtype bf16
python -m tools.oracle.d1_ref hfcheck $S --request REQ.json --dtype bf16
```

The engine's own answers against d1's runner over the same server (b70-serve running the model; `run --asked` first
writes OUT/<name>.d1.json):

```sh
python -m tools.oracle.d1_serve_check run http://localhost:8000 $S GOLDEN OUT --asked
python -m tools.oracle.d1_serve_check decide http://localhost:8000 GOLDEN OUT
```
