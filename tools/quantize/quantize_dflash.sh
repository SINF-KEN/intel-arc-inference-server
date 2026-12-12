#!/usr/bin/env bash
# One command: z-lab/Qwen3.8-27B-DFlash2 (bf16) -> our AutoRound W4A16 g64 symmetric drafter, tuned on the
# QUANTISED target's taps over the training opencode recordings.
# MODEL=inkling does the same for incoai/Inkling-2-Mini-DFlash2 on thinkingmachines/Inkling-2-Mini, MODEL=flash-next for
# incoai/Qwen3.8-Flash-Next-DFlash2 on urakozz/Qwen3.8-Flash-Next-W4A16-g64-AutoRound-GPTQ (see below).
#
#   tools/quantize/quantize_dflash.sh start              start (or resume) the run, detached; on the GPU machine
#   tools/quantize/quantize_dflash.sh status             stages done, taps dumped, AutoRound's block, the result
#   tools/quantize/quantize_dflash.sh stop               stop the run; start resumes
#   tools/quantize/quantize_dflash.sh dry-run            resolve the cached inputs and check resources
#   tools/quantize/quantize_dflash.sh selftest           quant/export/check on a tiny random drafter (~2 min)
#   tools/quantize/quantize_dflash.sh run [--only S | --from S]   the stages in the foreground (what start runs)
#
# Stages of `run` (a finished stage leaves $WORK/.done-<stage>; a rerun skips it):
#   sources  tools/quantize/dflash/sources.py: the requests of RECORDINGS (default opencode-session-int8 and
#            opencode-session; opencode-session-2 is held out and refused, A4 / golden never enter) with >= 8
#            continuation ids, cut at 256 ids and the first EOS, minus those already dumped
#   taps     tools/probe/probe_dflash_iter --engine-taps on card CARD (under the card's lock): the quantised
#            target TARGET teacher-forced over each request, its taps at the drafter's layers 5/19/33/47/61
#            over the last 2048 prompt positions and the continuation, one dump per request in $WORK/taps
#            (~8 GB); resumable per request (a rerun dumps only what is missing). The tree is built if the
#            probe is missing.
#   quant    AutoRound (tools/quantize/dflash/autoround_run.py) on the real non-causal DFlash2DraftModel
#            forward (tools/quantize/dflash/model.py = tools/oracle/dflash_ref.py's, batched): W4A16, group 64,
#            symmetric, auto_round:auto_gptq, ITERS (200) sign-SGD iterations, NSAMPLES (128) samples of
#            ANCHORS (32) blocks of 8 at the recordings' continuation positions, BATCH (8), seed 42, no
#            quant_lm_head; on card CARD. Restarts from
#            the beginning after a stop (the raw export moved to $B70_DATA/trash/<date>).
#   export   tools/quantize/dflash/finalize.py: checkpoint names, unpacked tensors bitwise the source's, the
#            source's config.json + quantization_config, dflash_recipe.json, README.md with the provenance
#   check    tools/quantize/check_gptq_export.py --dflash --source: packed = every drafter linear (fc and the
#            selector projection included), norms / conv bases / codebooks the source's bytes, commit and
#            recipe recorded; the last line is "DFLASH QUANT: OK <export>" or "DFLASH QUANT: FAIL ..."
#
# MODEL=inkling (Inkling 2 Mini's DFlash 2 drafter; everything else as above):
#   sources  tools/quantize/dflash/inkling_sources.py: each training request's messages and tools rendered by
#            Inkling's own chat template (the recordings' prompt_ids are Qwen3.8 tokens), one ids file a request in
#            $WORK/ids; the same held-out rule
#   taps     b70-decode --dump-taps on card CARD, one GPU command a request: the prompt by the prompt pass (its
#            last 2048 positions' taps kept), then MAX_CONT greedy ids, the taps after visits 5 / 23 / 41 / 48.
#            The continuation is the engine's own greedy text, the text the drafter predicts when serving
#   quant / export / check  unchanged (calib.py feeds the block rows through Inkling's embed_norm)
#   Output: QUANT_ROOT/Inkling-2-Mini-DFlash2-W4A16-g64-<date>/, QUANT_ROOT/dflash-inkling-current points at it.
#   On the box, from the engine tree, under the card's lock:
#     MODEL=inkling CARD=1 B70_CARD_RUN="tools/gpu_lock.sh card" tools/quantize/quantize_dflash.sh start
#
# MODEL=flash-next (Qwen3.8-Flash-Next's DFlash 2 drafter; everything else as MODEL=inkling):
#   sources  tools/quantize/dflash/flash_next_sources.py: the training requests rendered by Flash-Next's chat template
#            (its tokenizer is not Qwen3.8-27B's), transformers from SITE
#   taps     ONE b70-decode --parallel pp --dump-taps over every request (one load of the model, both cards, through
#            B70_BOX_RUN when set: <wrapper> -- <cmd>): each tap the mean of H's four streams after layers 5 / 15 /
#            25 / 35 / 45, MAX_CONT greedy ids; ~65 GB pinned host memory while it runs
#   quant / export / check  unchanged (the target's plain embedding rows)
#   Output: QUANT_ROOT/Qwen3.8-Flash-Next-DFlash2-W4A16-g64-<date>/, QUANT_ROOT/dflash-flash-next-current points at it.
#   From the engine tree, use the same OUT for sources, taps on both cards, then quant on CARD:
#     export MODEL=flash-next OUT=$B70_DATA/quant/Qwen3.8-Flash-Next-DFlash2-W4A16-g64-<date>
#     tools/quantize/quantize_dflash.sh run --only sources
#     B70_BOX_RUN="tools/gpu_lock.sh box" tools/quantize/quantize_dflash.sh run --only taps
#     CARD=1 B70_CARD_RUN="tools/gpu_lock.sh card" tools/quantize/quantize_dflash.sh run
#
# MODEL=dspine (tencent/Qwen3.8-27B-DSpine-b16, the 16-row-block drafter with the code bridge; as MODEL=qwen except):
#   taps     probe_dflash_iter with our Qwen3.8 DFlash 2 drafter (TAP_DRAFTER; the engine loads no DSpine drafter)
#            and --tap-layers 1,16,31,46,61, DSpine's: the same teacher-forced taps at DSpine's layers
#   quant    model.py's DSpineCalib (tools/oracle/dspine_ref.py's forward, batched): blocks of 16, the layers with
#            their bridge writes; the bridge stays bf16 (buffers, not tuned), fc and the five layers' linears int4
#   export   the bridge shipped as the source's bytes; the codebook (508 MB: the engine keeps TSV), the zero `out`
#            and the version scalars (checked 1) not shipped
#   Output: QUANT_ROOT/Qwen3.8-27B-DSpine-b16-W4A16-g64-<date>/, QUANT_ROOT/dflash-dspine-current points at it.
#
# MODEL=qwen4 (Qwen4-35B-A3B's DFlash 2 drafter: incoai/Qwen4-35B-A3B-DFlash2, RadixArk/Qwen4-35B-A3B-Dflash2 fine-tuned on
# long context, the same shape; DRAFTER=RadixArk/Qwen4-35B-A3B-Dflash2 with its own OUT makes the earlier export):
#   sources  render the recordings with Qwen4's tokenizer and chat template.
#   taps     one b70-decode --dump-taps on CARD, layers 19 / 23 / 27 / 31 / 35, each read at the next layer's
#            attention input.
#   quant / export / check  W4A16 g64 symmetric, on CARD; norms and codebooks kept at source precision.
#   Output: QUANT_ROOT/Qwen4-35B-A3B-DFlash2-W4A16-g64-<date>/; use OUT to resume a run on a later date.
#   Taps and the resolved snapshots are kept with the run in OUT.work.
#
# Output: OUT = QUANT_ROOT/Qwen3.8-27B-DFlash2-W4A16-g64-<date>/ (the checkpoint only: config.json,
# model.safetensors, dflash_recipe.json, README.md); the work beside it in $OUT.work/ (sources.json, taps/, raw/,
# .done-*, RESULT, run.pid, run.log -> LOGDIR/run-<time>.log); QUANT_ROOT/dflash-current points at OUT.
#
# AutoRound: the LATEST of our fork ~/auto-round (AR_REPO), not a fixed pin: the
# hash branch AR_REF (local-patches-v2 = upstream main + the cached-OpenCodeInstruct commit) has when `start` or
# `run` begins, resolved by tools/quantize/ar_latest.sh and recorded (hash + upstream base) in the recipe and the
# README. No patch file (AR_PATCH=0: auto-round-local.patch's BOS/EOS fix is upstream, #2591, and the calibration
# rows here are our own tensors). A run keeps the hash it started with ($OUT.work/ar_commit): `start` on a run
# whose branch has moved refuses (AR_COMMIT=<recorded hash> resumes it on the old build). The clone keeps no old
# pins (it only moves forward). Installed by tools/quantize/ar_pin.sh beside VENVPY, transformers 5.19.0 in SITE.
#
# Overridables (environment): DRAFTER (z-lab/Qwen3.8-27B-DFlash2 or a snapshot dir), TARGET
# (urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ or a dir), RECORDINGS (space-separated dirs), QUANT_ROOT
# ($B70_DATA/quant), OUT (default: the run `dflash-current` points at, else a new dated one), TAPS ($WORK/taps;
# another run's taps dir to reuse it), TAP_DRAFTER (MODEL=dspine), CARD (1), ITERS, NSAMPLES, ANCHORS, BATCH,
# CONTEXT (2304 context rows), RAM_CAP_GB (64), RAM_MIN_GB (40), DISK_MIN_GB (20), PROBE, VENVPY, SITE, AR_REPO, AR_REF,
# LOGDIR ($B70_DATA/logs/dflash-quant).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"         # tools/
REPO="$(cd "$HERE/.." && pwd)"
Q="$HERE/quantize/dflash"
SELF="$HERE/quantize/quantize_dflash.sh"
MODEL="${MODEL:-qwen}"
case "$MODEL" in
  qwen) DRAFTER="${DRAFTER:-z-lab/Qwen3.8-27B-DFlash2}"; TARGET="${TARGET:-urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ}"
        NAME=Qwen3.8-27B-DFlash2; CURRENT_LINK=dflash-current ;;
  inkling) DRAFTER="${DRAFTER:-incoai/Inkling-2-Mini-DFlash2}"; TARGET="${TARGET:-thinkingmachines/Inkling-2-Mini}"
        NAME=Inkling-2-Mini-DFlash2; CURRENT_LINK=dflash-inkling-current ;;
  flash-next) DRAFTER="${DRAFTER:-incoai/Qwen3.8-Flash-Next-DFlash2}"
        TARGET="${TARGET:-urakozz/Qwen3.8-Flash-Next-W4A16-g64-AutoRound-GPTQ}"
        NAME=Qwen3.8-Flash-Next-DFlash2; CURRENT_LINK=dflash-flash-next-current ;;
  dspine) DRAFTER="${DRAFTER:-tencent/Qwen3.8-27B-DSpine-b16}"; TARGET="${TARGET:-urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ}"
        TAP_DRAFTER="${TAP_DRAFTER:-urakozz/Qwen3.8-27B-DFlash2-W4A16-g64-AutoRound}"
        NAME=Qwen3.8-27B-DSpine-b16; CURRENT_LINK=dflash-dspine-current ;;
  qwen4) DRAFTER="${DRAFTER:-incoai/Qwen4-35B-A3B-DFlash2}"
        TARGET="${TARGET:-urakozz/Qwen4-35B-A3B-W4A16-g64-AutoRound-GPTQ}"
        NAME=Qwen4-35B-A3B-DFlash2; CURRENT_LINK=""
        RAM_CAP_GB="${RAM_CAP_GB:-20}"; RAM_MIN_GB="${RAM_MIN_GB:-20}"; DISK_MIN_GB="${DISK_MIN_GB:-8}" ;;
  *) echo "quantize_dflash: MODEL=$MODEL - qwen, dspine, inkling, flash-next or qwen4" >&2; exit 2 ;;
esac
MAX_CONT="${MAX_CONT:-256}"
DECODE="${DECODE:-$REPO/build/src/cli/b70-decode}"
INK_SRC="${INK_SRC:-${B70_DATA:-$HOME/b70}/venvs/inkling2-src}"   # a transformers that reads Inkling's tokenizer
RECORDINGS="${RECORDINGS:-${B70_DATA:?set B70_DATA, the data root}/logs/opencode-session-int8 ${B70_DATA:?set B70_DATA, the data root}/logs/opencode-session}"
QUANT_ROOT="${QUANT_ROOT:-${B70_DATA:?set B70_DATA, the data root}/quant}"
if [ "$MODEL" = qwen4 ]; then
  LOGDIR="${LOGDIR:-${B70_DATA:?set B70_DATA, the data root}/logs/q4-dflash-quant}"
else
  LOGDIR="${LOGDIR:-${B70_DATA:?set B70_DATA, the data root}/logs/dflash-quant}"
fi
CARD="${CARD:-1}"
ITERS="${ITERS:-200}"
NSAMPLES="${NSAMPLES:-128}"
ANCHORS="${ANCHORS:-32}"
BATCH="${BATCH:-8}"
CONTEXT="${CONTEXT:-2304}"
SEED=42
RAM_CAP_GB="${RAM_CAP_GB:-64}"
RAM_MIN_GB="${RAM_MIN_GB:-40}"
DISK_MIN_GB="${DISK_MIN_GB:-20}"
PROBE="${PROBE:-$REPO/build/tools/probe/probe_dflash_iter}"
VENVPY="${VENVPY:-$HOME/auto-round/.venv/bin/python}"
SITE="${SITE:-$HOME/.cache/q4exp-site-py312}"
. "$HERE/quantize/ar_latest.sh"     # AR_COMMIT = the latest AutoRound (branch AR_REF of AR_REPO), see there
CURRENT="${CURRENT_LINK:+$QUANT_ROOT/$CURRENT_LINK}"
STAGES=(sources taps quant export check)

die() { echo "quantize_dflash: $*" >&2; exit 2; }

snapshot() {   # $1 = repo id or dir -> its snapshot directory (refs/main of the HF cache entry, or the dir)
  if [ -f "$1/config.json" ]; then echo "$1"; return; fi
  local e="$HOME/.cache/huggingface/hub/models--${1//\//--}"
  [ -f "$e/refs/main" ] || die "$1 is not in the HF cache ($e)"
  echo "$e/snapshots/$(cat "$e/refs/main")"
}

env_py() {     # the latest AutoRound beside VENVPY, transformers 5.19.0 in SITE; sets PKG
  ar_resolve || exit 2
  [ -x "$VENVPY" ] || die "VENVPY=$VENVPY is not an executable python"
  if [ ! -d "$SITE/transformers-5.19.0.dist-info" ]; then
    local uv; uv=$(command -v uv || echo "$HOME/.local/bin/uv")
    "$uv" pip install -q --python "$VENVPY" --no-deps --target "$SITE" -r "$HERE/oracle/qwen4exp_requirements.txt"
  fi
  local here_save="$PWD"
  . "$HERE/quantize/ar_pin.sh"      # cd /tmp (ar_pin's rule: no auto-round checkout as cwd)
  cd "$here_save"
  export PYTHONPATH="$PKG:$SITE" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TORCHINDUCTOR_COMPILE_THREADS=4
}

mem_avail_gb() { awk '/MemAvailable/ {printf "%d", $2 / 1048576}' /proc/meminfo; }
disk_free_gb() { df -BG --output=avail "$1" | tail -1 | tr -dc 0-9; }

# card_run <cmd...>: on card CARD - through the machine's card wrapper when B70_CARD_RUN names one
# (<wrapper> <card> -- <cmd>), else by device affinity alone
card_run() {
  if [ -n "${B70_CARD_RUN:-}" ]; then $B70_CARD_RUN "$CARD" -- "$@" 8>&-
  elif [ "$MODEL" = qwen4 ]; then die 'set B70_CARD_RUN="tools/gpu_lock.sh card"'
  else ZE_AFFINITY_MASK="$CARD" "$@"; fi
}

# locked <cmd...>: the device's lock, then a memory-capped scope
locked() {
  local cap=(systemd-run --user --scope -q -p "MemoryMax=${RAM_CAP_GB}G" -p MemorySwapMax=0)
  card_run "${cap[@]}" "$@"
}

to_trash() {   # move a leftover aside to $B70_DATA/trash (nothing is deleted)
  local t; t="${B70_DATA:?set B70_DATA, the data root}/trash/$(date +%F)"; mkdir -p "$t"
  mv "$1" "$t/$(basename "$1")-$(date +%H%M%S)"
}

stage_sources() {
  if [ "$MODEL" = inkling ]; then
    # shellcheck disable=SC2086
    PYTHONPATH="$INK_SRC" HF_HUB_OFFLINE=1 "$VENVPY" "$Q/inkling_sources.py" $RECORDINGS --target "$TSNAP" \
      --ids-dir "$WORK/ids" --out "$WORK/sources.json" --done "$TAPS"
    return
  fi
  if [ "$MODEL" = qwen4 ]; then
    # shellcheck disable=SC2086
    PYTHONPATH="$SITE" HF_HUB_OFFLINE=1 "$VENVPY" "$Q/inkling_sources.py" --qwen4 $RECORDINGS --target "$TSNAP" \
      --ids-dir "$WORK/ids" --out "$WORK/sources.json" --done "$TAPS"
    return
  fi
  if [ "$MODEL" = flash-next ]; then
    # shellcheck disable=SC2086
    PYTHONPATH="$SITE" HF_HUB_OFFLINE=1 "$VENVPY" "$Q/flash_next_sources.py" $RECORDINGS --target "$TSNAP" \
      --ids-dir "$WORK/ids" --out "$WORK/sources.json" --done "$TAPS"
    return
  fi
  # shellcheck disable=SC2086
  python3 "$Q/sources.py" $RECORDINGS --generation-config "$TSNAP/generation_config.json" \
    --out "$WORK/sources.json" --done "$TAPS"
}

build_tree() {   # $1 = binary, $2... = build targets
  [ -x "$1" ] && return
  echo "building ${*:2} in $REPO/build"
  [ -f "$REPO/build/CMakeCache.txt" ] || cmake -S "$REPO" -B "$REPO/build" -DCMAKE_BUILD_TYPE=Release > /dev/null
  cmake --build "$REPO/build" --target "${@:2}" -j44 > "$WORK/probe-build.log" 2>&1 ||
    die "building $REPO/build failed: $WORK/probe-build.log"
}

stage_taps_inkling() {   # one b70-decode --dump-taps a request (one GPU command each, the card's lock between them)
  build_tree "$DECODE" b70-decode
  python3 -c 'import json, sys; [print(s["ids"], s["dump"]) for s in json.load(open(sys.argv[1]))]' "$WORK/sources.json" |
  while read -r ids dump; do
    (cd "$REPO" && card_run "$DECODE" "$TSNAP" --ids "$ids" --n "$MAX_CONT" --dump-taps "$TAPS/$dump") < /dev/null ||
      die "taps: b70-decode failed on $ids"
  done
}

stage_taps_batched() {   # one b70-decode over every request: comma-separated --ids / --dump-taps, one load
  local batch ids dumps len
  batch=$(PYTHONPATH="$Q" python3 - "$WORK/sources.json" "$TAPS" "$MAX_CONT" <<'PYBATCH'
import json
import os
import sys
from sources import dump_complete

with open(sys.argv[1]) as f:
    requests = json.load(f)
taps, continuation = sys.argv[2], int(sys.argv[3])
requests = [r for r in requests if not dump_complete(os.path.join(taps, r["dump"]))]
if requests:
    print(",".join(r["ids"] for r in requests))
    print(",".join(os.path.join(taps, r["dump"]) for r in requests))
    # The longest prompt plus its continuation, rounded up to 4096.
    print(-(-(max(r["n_prompt"] for r in requests) + continuation) // 4096) * 4096)
PYBATCH
)
  [ -n "$batch" ] || return 0
  { IFS= read -r ids; IFS= read -r dumps; IFS= read -r len; } <<< "$batch"
  build_tree "$DECODE" b70-decode
  if [ "$MODEL" = qwen4 ]; then
    (cd "$REPO" && card_run "$DECODE" "$TSNAP" --parallel 1 --max-len "$len" --ids "$ids" \
      --n "$MAX_CONT" --dump-taps "$dumps") < /dev/null || die "taps: b70-decode failed (the lines above)"
    return
  fi
  # shellcheck disable=SC2086
  (cd "$REPO" && ${B70_BOX_RUN:+$B70_BOX_RUN --} "$DECODE" "$TSNAP" --parallel pp --max-len "$len" --ids "$ids" \
    --n "$MAX_CONT" --dump-taps "$dumps") < /dev/null 8>&- || die "taps: b70-decode failed (the lines above)"
}

stage_taps() {
  mkdir -p "$TAPS"
  if [ "$MODEL" != qwen ] && [ "$MODEL" != dspine ]; then
    if [ "$MODEL" = inkling ]; then stage_taps_inkling; else stage_taps_batched; fi
    stage_sources
    python3 -c 'import json, sys; sys.exit(len(json.load(open(sys.argv[1]))) != 0)' "$WORK/sources.json" ||
      die "taps: requests still without a complete dump (the lines above)"
    return
  fi
  if [ "$(python3 -c 'import json, sys; print(len(json.load(open(sys.argv[1]))))' "$WORK/sources.json")" != 0 ]; then
    build_tree "$PROBE" probe_dflash_iter b70-decode   # b70-decode brings every kernel binary the engine loads
    if [ "$MODEL" = dspine ]; then
      (cd "$REPO" && card_run "$PROBE" "$TSNAP" "$(snapshot "$TAP_DRAFTER")" --format int4 \
        --engine-taps "$WORK/sources.json" "$TAPS" --anchors 1 --tap-layers 1,16,31,46,61)
    else
      (cd "$REPO" && card_run "$PROBE" "$TSNAP" "$DSNAP" --format int8 \
        --engine-taps "$WORK/sources.json" "$TAPS" --anchors 1)
    fi
  fi
  stage_sources
  python3 -c 'import json, sys; sys.exit(len(json.load(open(sys.argv[1]))) != 0)' "$WORK/sources.json" ||
    die "taps: requests still without a complete dump (the lines above)"
}

stage_quant() {
  [ -e "$WORK/raw" ] && to_trash "$WORK/raw"
  env_py
  AR_WORK_SPACE="$WORK/ar-work" locked "$VENVPY" "$Q/autoround_run.py" --drafter "$DSNAP" --target "$TSNAP" \
    --taps "$TAPS" --out "$WORK/raw" --iters "$ITERS" --nsamples "$NSAMPLES" \
    --anchors "$ANCHORS" --batch-size "$BATCH" --seed "$SEED" --context "$CONTEXT"
}

stage_export() {
  [ -e "$OUT/model.safetensors" ] && to_trash "$OUT/model.safetensors"
  env_py
  local head=()   # DSpine's serial tables: the original Qwen3.8 bf16 head (the one the drafter was trained against)
  [ "$MODEL" = dspine ] && head=(--target-head "$(snapshot Qwen/Qwen3.8-27B)")
  "$VENVPY" "$Q/finalize.py" "$WORK/raw" "$DSNAP" "$OUT" --drafter-repo "$DRAFTER" "${head[@]}"
}

stage_check() {
  env_py
  if "$VENVPY" "$HERE/quantize/check_gptq_export.py" "$OUT" --dflash --source "$DSNAP"; then
    cat >> "$OUT/README.md" <<EOF
- checked by \`tools/quantize/check_gptq_export.py --dflash --source\` (VERIFIED $(date -u +%Y-%m-%dT%H:%MZ));
  source \`$DRAFTER\` at \`$(basename "$DSNAP")\`, taps of \`$TARGET\` at \`$(basename "$TSNAP")\`
EOF
    echo "DFLASH QUANT: OK $OUT" | tee "$WORK/RESULT"
  else
    echo "DFLASH QUANT: FAIL - the check refused $OUT (the lines above say what)" | tee "$WORK/RESULT"
    return 1
  fi
}

run_stages() {
  local only="" from="" hit=0
  while [ $# -gt 0 ]; do
    case "$1" in
      --only) only=$2; shift 2 ;; --from) from=$2; shift 2 ;;
      *) die "run: unknown argument $1" ;;
    esac
  done
  lock_run
  TAPS="${TAPS:-$WORK/taps}"
  if [ "$MODEL" = qwen4 ] && [ "$TAPS" != "$WORK/taps" ]; then
    die "MODEL=qwen4 keeps its calibration taps in $WORK/taps"
  fi
  ar_resolve || exit 2; ar_run_guard "$WORK" || exit 2
  resolve_inputs
  if [ "$MODEL" = qwen4 ] && [ ! -f "$WORK/qwen4-inputs" ]; then
    printf '%s\n' "$DRAFTER" "$TARGET" "$RECORDINGS" "$MAX_CONT" "$DSNAP" "$TSNAP" > "$WORK/qwen4-inputs.tmp"
    mv "$WORK/qwen4-inputs.tmp" "$WORK/qwen4-inputs"
  fi
  echo "quantize_dflash: $(date -u +%FT%TZ) MODEL=$MODEL DRAFTER=$DRAFTER ($DSNAP) TARGET=$TARGET ($TSNAP) OUT=$OUT" \
       "TAPS=$TAPS CARD=$CARD ITERS=$ITERS NSAMPLES=$NSAMPLES ANCHORS=$ANCHORS BATCH=$BATCH" \
       "auto-round $AR_COMMIT (base ${AR_BASE:0:8}, $AR_REF)"
  for s in "${STAGES[@]}"; do
    [ "$s" = "$from" ] && hit=1
    if [ -n "$only" ] && [ "$s" != "$only" ]; then continue; fi
    if [ -z "$only" ] && [ -n "$from" ] && [ $hit = 0 ]; then continue; fi
    if [ -z "$only$from" ] && [ -f "$WORK/.done-$s" ]; then echo "== $s: done $(cat "$WORK/.done-$s")"; continue; fi
    echo "== $s $(date -u +%FT%TZ)"
    "stage_$s"
    date -u +%FT%TZ > "$WORK/.done-$s"
  done
}

resolve_out() {
  [ -z "${OUT:-}" ] || return 0
  if [ "$MODEL" = qwen4 ]; then
    OUT="$QUANT_ROOT/$NAME-W4A16-g64-$(date +%F)"
  else
    OUT=$( [ -L "$CURRENT" ] && readlink -f "$CURRENT" || true)
  fi
}

lock_run() {
  [ -n "$OUT" ] || die "no run selected - use start or set OUT"
  WORK="$OUT.work"
  mkdir -p "$WORK"
  # A detached run inherits the open lock from start; a foreground run opens it itself.
  if [ ! "/proc/$$/fd/8" -ef "$WORK/run.lock" ]; then exec 8> "$WORK/run.lock"; fi
  flock -n 8 || die "another process is running $OUT"
}

resolve_inputs() {
  local saved
  if [ "$MODEL" = qwen4 ] && [ -f "$OUT.work/qwen4-inputs" ]; then
    mapfile -t saved < "$OUT.work/qwen4-inputs"
    [ "${saved[0]}" = "$DRAFTER" ] && [ "${saved[1]}" = "$TARGET" ] && [ "${saved[2]}" = "$RECORDINGS" ] &&
      [ "${saved[3]}" = "$MAX_CONT" ] || die "calibration inputs changed for $OUT - use a new OUT"
    DSNAP="${saved[4]}"; TSNAP="${saved[5]}"
    [ -f "$DSNAP/config.json" ] && [ -f "$TSNAP/config.json" ] ||
      die "a pinned snapshot for $OUT is missing: $DSNAP or $TSNAP"
  else
    DSNAP=$(snapshot "$DRAFTER"); TSNAP=$(snapshot "$TARGET")
  fi
}

preflight() {
  [ -x "$VENVPY" ] || die "VENVPY=$VENVPY is not an executable python"
  resolve_inputs
  ar_resolve || exit 2
  for r in $RECORDINGS; do [ -d "$r" ] || die "recording $r does not exist"; done
  local m d
  m=$(mem_avail_gb); [ "$m" -ge "$RAM_MIN_GB" ] || die "MemAvailable ${m} GB < RAM_MIN_GB $RAM_MIN_GB - something else is using the RAM"
  d=$(disk_free_gb "$QUANT_ROOT"); [ "$d" -ge "$DISK_MIN_GB" ] || die "$QUANT_ROOT has ${d} GB free < DISK_MIN_GB $DISK_MIN_GB"
}

case "${1:-}" in
  start)
    mkdir -p "$QUANT_ROOT" "$LOGDIR"
    resolve_out
    new_link=""
    if [ -z "$OUT" ]; then
      OUT="$QUANT_ROOT/$NAME-W4A16-g64-$(date +%F)"
      new_link="$CURRENT"
    fi
    if [ "$MODEL" = qwen4 ] && [ -z "${B70_CARD_RUN:-}" ]; then die 'set B70_CARD_RUN="tools/gpu_lock.sh card"'; fi
    preflight
    lock_run
    if [ "$MODEL" = qwen4 ] && [ "${TAPS:-$WORK/taps}" != "$WORK/taps" ]; then
      die "MODEL=qwen4 keeps its calibration taps in $WORK/taps"
    fi
    if [ -f "$WORK/run.pid" ] && kill -0 "$(cat "$WORK/run.pid")" 2>/dev/null; then
      die "already running (pid $(cat "$WORK/run.pid"), $OUT) - see: $SELF status"
    fi
    if [ -f "$WORK/.done-check" ]; then
      die "the run in $OUT is finished ($(cat "$WORK/RESULT")); for a new one: OUT=<new dir> $SELF start"
    fi
    if [ -f "$OUT.work/ar_commit" ]; then
      echo "resuming: $OUT"
    else
      echo "new run: $OUT"
    fi
    ar_run_guard "$OUT.work" || exit 2
    if [ -n "$new_link" ]; then ln -sfn "$OUT" "$new_link"; fi
    log="$LOGDIR/run-$(date +%Y%m%d-%H%M%S).log"
    ln -sfn "$log" "$OUT.work/run.log"
    OUT="$OUT" setsid nohup "$SELF" run > "$log" 2>&1 < /dev/null &
    echo $! > "$OUT.work/run.pid"
    echo "started (pid $!), log $log"
    echo "progress: MODEL=$MODEL OUT=$OUT $SELF status" ;;
  status)
    resolve_out
    [ -n "$OUT" ] && [ -d "$OUT.work" ] || die "no run found - use start or set OUT to an earlier run"
    WORK="$OUT.work"; TAPS="${TAPS:-$WORK/taps}"
    echo "run: $OUT"
    for s in "${STAGES[@]}"; do printf '  %-7s %s\n' "$s" "$(cat "$WORK/.done-$s" 2>/dev/null || echo -)"; done
    if [ -f "$WORK/RESULT" ]; then cat "$WORK/RESULT"; exit 0; fi
    if [ -f "$WORK/run.pid" ] && kill -0 "$(cat "$WORK/run.pid")" 2>/dev/null; then
      echo "RUNNING (pid $(cat "$WORK/run.pid")), MemAvailable $(mem_avail_gb) GB, $(disk_free_gb "$QUANT_ROOT") GB free"
    else
      echo "NOT RUNNING and not finished - resume with: $SELF start"
    fi
    if [ -f "$WORK/sources.json" ]; then
      echo "-- taps: $(ls "$TAPS"/*.taps.safetensors 2>/dev/null | wc -l) request dumps in $TAPS," \
           "$(python3 -c 'import json, sys; print(len(json.load(open(sys.argv[1]))))' "$WORK/sources.json") still to dump at the last sources pass"
    fi
    if [ -e "$WORK/run.log" ]; then
      echo "-- AutoRound (the block being tuned, of encoder / layers.0-4 / candidate_selector):"
      tr '\r' '\n' < "$WORK/run.log" | awk '/^Quantizing (encoder|layers\.[0-9]+|candidate_selector)/ { line=$0 } END { if (line) print line }'
      echo "-- last log lines:"
      tr '\r' '\n' < "$WORK/run.log" | awk 'NF && !/^(Quantizing|packing|Writing)/' | tail -5
    fi ;;
  stop)   # TERM to the selected run's process group
    resolve_out
    [ -n "$OUT" ] || die "no run selected"
    p=$(cat "$OUT.work/run.pid" 2>/dev/null || true)
    [ -n "$p" ] && kill -0 "$p" 2>/dev/null || die "no run is running"
    kill -TERM -- "-$p"
    echo "stopped the run in $OUT (pid $p and its children); resume with: $SELF start" ;;
  dry-run)
    resolve_out
    if [ -z "$OUT" ]; then OUT="$QUANT_ROOT/$NAME-W4A16-g64-$(date +%F)"; fi
    preflight
    printf '%s\n' "MODEL=$MODEL CARD=$CARD" "DRAFTER=$DSNAP" "TARGET=$TSNAP" "RECORDINGS=$RECORDINGS" \
      "OUT=$OUT" "RAM_CAP_GB=$RAM_CAP_GB RAM_MIN_GB=$RAM_MIN_GB DISK_MIN_GB=$DISK_MIN_GB" "AutoRound $AR_COMMIT" ;;
  selftest)
    W="$QUANT_ROOT/selftest-dflash-$(date +%Y%m%d-%H%M%S)"; mkdir -p "$W"
    env_py
    "$VENVPY" "$Q/test_dflash_quant.py" --make-tiny "$W/tiny"
    DRAFTER="$W/tiny/drafter" TARGET="$W/tiny/target" TAPS="$W/tiny/taps" OUT="$W/out" ITERS=2 NSAMPLES=4 \
      ANCHORS=3 BATCH=2 CONTEXT=64 "$SELF" run --from quant ;;
  run)
    shift
    resolve_out
    run_stages "$@" ;;
  *) sed -n '2,11p' "$0"; exit 2 ;;
esac
