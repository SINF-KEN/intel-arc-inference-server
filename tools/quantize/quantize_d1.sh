#!/usr/bin/env bash
# One command: LiquidAI/d1-Omni-2B or LiquidAI/d1-2B (bf16, text model) -> our W8A8 file: AutoRound INT8_W8A8 over
# the model rotated by the l0-int8 pass's R_K, written in the engine's own layout. The engine loads this file for the
# W8A8 pass; the bf16 checkpoint stays the reference the judge compares it against. Which of the two is the
# snapshot's config.json model_type (lfm3_omni: d1-Omni-2B, lfm3_vl: d1-2B); the file's header names it and its
# revision, d1_w8a8.py refuses a snapshot at another revision than d1_ref's pin, and each model has its own runs
# (OUT and `current` below).
#
#   tools/quantize/quantize_d1.sh start [FLAGS]      start the run, detached
#   tools/quantize/quantize_d1.sh status             stages done, AutoRound's block, the result
#   tools/quantize/quantize_d1.sh stop               stop the run (TERM to its process group); start reruns it
#   tools/quantize/quantize_d1.sh run [FLAGS] [--only S | --from S]   the stages in the foreground (what start runs)
#   tools/quantize/quantize_d1.sh calib [FLAGS]      the calibration set's summary (lengths, domains, hash); no AutoRound
#   tools/quantize/quantize_d1.sh selftest           the whole pipeline on a tiny d1 (d1_make_tiny.py), 4 iterations
#   tools/quantize/quantize_d1.sh test               tools/quantize/d1/test_d1_w8a8.py (pytest, the tiny d1, CPU)
# FLAGS (each also an environment variable): --iters N (ITERS, 200; 0 = AutoRound's RTN, a smoke test of the
# pipeline, not a product), --nsamples N (NSAMPLES, 128), --seqlen N (SEQLEN, 2048), --batch N (BATCH, 8),
# --device cpu|xpu (DEVICE, cpu).
#
# Stages of `run` (a finished stage leaves $OUT/.done-<stage>; a rerun skips it):
#   quant  tools/quantize/d1/d1_w8a8.py quant: model.py's D1Calib (d1_ref's forward as modules) in fp32, every layer
#          linear's input side rotated by R_K (an AutoRound BaseRotation: W R_K, x R_K in a pre-hook), AutoRound
#          INT8_W8A8 (int8 weights per output channel, int8 rows dynamic, the engine's own row rounding) with
#          sign-SGD ITERS iterations on NSAMPLES x SEQLEN tokens of calib.py's synthetic d1 requests (JSON and text
#          states, 1-16 questions of every type, packed by d1's prompt and `set` packing; seed 42), batch BATCH;
#          writes $OUT/d1-w8a8.safetensors (int8 W R_K in VNNI-4 slab order, K padded to 1024 multiples - 8192 for
#          w2 -, fp32 column scales, a JSON header: repository and revision, R_K, AutoRound and its call, the
#          calibration's hash)
#   check  d1_w8a8.py check: names, shapes and padding against the checkpoint, every int8 within 1 of a direct
#          rounding of W R_K at the file's scales; the last line is "D1 W8A8: OK <file>" or "D1 W8A8: FAIL ..."
#          (also in $OUT/RESULT)
#
# Device and time: fp32 throughout - the box CPU (AVX2, no bf16) runs bf16 matmuls ~1000x slower, and bf16 on a card
# would round W R_K before its int8 rounding. A 2B pass of 128 x 2048 tokens at 200 iterations is ~29 PFLOP of
# fp32 (24 blocks x 200 iterations x 8 x 2048 tokens x ~3 x 2 x 61 M weights), derived: DEVICE=cpu (22 threads at
# an effective ~0.5 TFLOP/s) ~16 h; DEVICE=xpu (one card, fp32 on its vector engines at an effective ~7 TFLOP/s)
# ~1-1.5 h. The real rate is `status`'s seconds per block after the first block. DEVICE=xpu needs a VENVPY whose
# torch sees the card (the d1 venv's torch is the CPU build) with d1_ref's packages, and runs under the card's lock
# (B70_CARD_RUN, as quantize_qwen4exp.sh).
#
# AutoRound: the latest of our clone AR_REPO (~/auto-round), branch AR_REF (local-patches-v2: upstream
# intel/auto-round main + our local commits), resolved to a hash by tools/quantize/ar_latest.sh when the run begins
# and kept for it ($OUT/ar_commit; a run never switches AutoRound - AR_COMMIT=<hash> resumes it), installed by
# tools/quantize/ar_pin.sh beside VENVPY without a patch (AR_PATCH=0). Recorded in the file's header.
# VENVPY (default $B70_DATA/venvs/d1: d1_ref's venv, tools/oracle/d1_requirements.txt) also needs AutoRound's own
# packages once: uv pip install --python $VENVPY accelerate datasets py-cpuinfo pydantic (ar_pin.sh names what is
# missing).
#
# Overridables (environment): MODEL (LiquidAI/d1-Omni-2B, LiquidAI/d1-2B or a snapshot dir), QUANT_ROOT
# ($B70_DATA/quant), OUT (default: the run the model's `current` link points at - QUANT_ROOT/d1-current for
# d1-Omni-2B, QUANT_ROOT/d1-2B-current for d1-2B -, else QUANT_ROOT/<model>-W8A8-<date>), THREADS (22), SEED (42),
# CARD (1), RAM_CAP_GB (64), VENVPY, AR_REPO, AR_REF, AR_COMMIT, LOGDIR ($B70_DATA/logs/d1-quant).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"         # tools/
TREE="$(cd "$HERE/.." && pwd)"
Q="$HERE/quantize/d1"
SELF="$HERE/quantize/quantize_d1.sh"
MODEL="${MODEL:-LiquidAI/d1-Omni-2B}"
QUANT_ROOT="${QUANT_ROOT:-${B70_DATA:?set B70_DATA, the data root}/quant}"
LOGDIR="${LOGDIR:-${B70_DATA:?set B70_DATA, the data root}/logs/d1-quant}"
VENVPY="${VENVPY:-$B70_DATA/venvs/d1/bin/python}"
ITERS="${ITERS:-200}"
NSAMPLES="${NSAMPLES:-128}"
SEQLEN="${SEQLEN:-2048}"
BATCH="${BATCH:-8}"
DEVICE="${DEVICE:-cpu}"
THREADS="${THREADS:-22}"
SEED="${SEED:-42}"
CARD="${CARD:-1}"
RAM_CAP_GB="${RAM_CAP_GB:-64}"
. "$HERE/quantize/ar_latest.sh"     # AR_COMMIT = the latest AutoRound (branch AR_REF of AR_REPO), see there
STAGES=(quant check)

die() { echo "quantize_d1: $*" >&2; exit 2; }

flags() {      # the FLAGS above; whatever else is left in REST
  REST=()
  while [ $# -gt 0 ]; do
    case "$1" in
      --iters) ITERS=$2; shift 2 ;; --nsamples) NSAMPLES=$2; shift 2 ;; --seqlen) SEQLEN=$2; shift 2 ;;
      --batch) BATCH=$2; shift 2 ;; --device) DEVICE=$2; shift 2 ;;
      *) REST+=("$1"); shift ;;
    esac
  done
  case "$DEVICE" in cpu|xpu) ;; *) die "--device is cpu or xpu, not $DEVICE" ;; esac
  export ITERS NSAMPLES SEQLEN BATCH DEVICE
}

snapshot() {   # MODEL -> its snapshot directory (refs/main of the HF cache entry, or MODEL itself)
  if [ -f "$MODEL/config.json" ]; then echo "$MODEL"; return; fi
  local e="$HOME/.cache/huggingface/hub/models--${MODEL//\//--}"
  [ -f "$e/refs/main" ] || die "$MODEL is not in the HF cache ($e)"
  echo "$e/snapshots/$(cat "$e/refs/main")"
}

pick_model() { # the snapshot's model (config.json model_type) -> NAME, and CURRENT, the link to its latest run
  local s t
  s=$(snapshot)
  t=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1])).get("model_type"))' "$s/config.json")
  case "$t" in
    lfm3_omni) NAME=d1-Omni-2B; CURRENT="$QUANT_ROOT/d1-current" ;;
    lfm3_vl) NAME=d1-2B; CURRENT="$QUANT_ROOT/d1-2B-current" ;;
    *) die "$MODEL: model_type $t is not d1-Omni-2B's (lfm3_omni) or d1-2B's (lfm3_vl)" ;;
  esac
}

env_py() {     # AutoRound at AR_COMMIT beside VENVPY; sets PKG, PYTHONPATH (the tree for tools.oracle)
  [ -x "$VENVPY" ] || die "VENVPY=$VENVPY is not an executable python"
  ar_resolve || exit 2
  local here_save="$PWD"
  . "$HERE/quantize/ar_pin.sh"      # cd /tmp (ar_pin's rule: no auto-round checkout as cwd)
  cd "$here_save"
  export PYTHONPATH="$TREE:$PKG" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
}

mem_avail_gb() { awk '/MemAvailable/ {printf "%d", $2 / 1048576}' /proc/meminfo; }

# locked <cmd...>: a memory-capped scope; on a card, the card's lock first
locked() {
  local cap=(systemd-run --user --scope -q -p "MemoryMax=${RAM_CAP_GB}G" -p MemorySwapMax=0)
  if [ "$DEVICE" = cpu ]; then "${cap[@]}" "$@"
  elif [ -n "${B70_CARD_RUN:-}" ]; then $B70_CARD_RUN "$CARD" -- "${cap[@]}" "$@"
  else ZE_AFFINITY_MASK="$CARD" "${cap[@]}" "$@"; fi
}

stage_quant() {
  locked "$VENVPY" "$Q/d1_w8a8.py" quant "$SNAP" --out "$OUT" --iters "$ITERS" --nsamples "$NSAMPLES" \
    --seqlen "$SEQLEN" --batch-size "$BATCH" --seed "$SEED" --device "$DEVICE" --threads "$THREADS"
}

stage_check() {
  if "$VENVPY" "$Q/d1_w8a8.py" check "$SNAP" "$OUT/d1-w8a8.safetensors" | tee "$OUT/check.log"; then
    tail -1 "$OUT/check.log" > "$OUT/RESULT"
  else
    tail -1 "$OUT/check.log" > "$OUT/RESULT"
    return 1
  fi
}

run_stages() {
  local only="" from="" hit=0
  flags "$@"
  set -- ${REST[@]+"${REST[@]}"}
  while [ $# -gt 0 ]; do
    case "$1" in
      --only) only=$2; shift 2 ;; --from) from=$2; shift 2 ;;
      *) die "run: unknown argument $1" ;;
    esac
  done
  [ -n "$OUT" ] || die "OUT is not set and $CURRENT does not exist - use start"
  SNAP=$(snapshot)
  env_py
  mkdir -p "$OUT"
  ar_run_guard "$OUT" || exit 2
  echo "quantize_d1: $(date -u +%FT%TZ) MODEL=$MODEL ($SNAP) OUT=$OUT ITERS=$ITERS NSAMPLES=$NSAMPLES" \
       "SEQLEN=$SEQLEN BATCH=$BATCH DEVICE=$DEVICE THREADS=$THREADS SEED=$SEED auto-round $AR_COMMIT (base ${AR_BASE:0:8}, $AR_REF)"
  for s in "${STAGES[@]}"; do
    [ "$s" = "$from" ] && hit=1
    if [ -n "$only" ] && [ "$s" != "$only" ]; then continue; fi
    if [ -z "$only" ] && [ -n "$from" ] && [ $hit = 0 ]; then continue; fi
    if [ -z "$only$from" ] && [ -f "$OUT/.done-$s" ]; then echo "== $s: done $(cat "$OUT/.done-$s")"; continue; fi
    echo "== $s $(date -u +%FT%TZ)"
    "stage_$s"
    date -u +%FT%TZ > "$OUT/.done-$s"
  done
}

resolve_out() { pick_model; [ -n "${OUT:-}" ] || OUT=$( [ -L "$CURRENT" ] && readlink -f "$CURRENT" || true); }

case "${1:-}" in
  start)
    shift
    flags "$@"
    [ ${#REST[@]} = 0 ] || die "start: unknown argument ${REST[0]}"
    mkdir -p "$QUANT_ROOT" "$LOGDIR"
    resolve_out
    if [ -n "$OUT" ] && [ -f "$OUT/run.pid" ] && kill -0 "$(cat "$OUT/run.pid")" 2>/dev/null; then
      die "already running (pid $(cat "$OUT/run.pid"), $OUT) - see: $SELF status"
    fi
    if [ -n "$OUT" ] && [ -f "$OUT/.done-check" ]; then
      die "the run in $OUT is finished ($(cat "$OUT/RESULT")); for a new one: OUT=<new dir> $SELF start"
    fi
    snapshot > /dev/null
    m=$(mem_avail_gb); [ "$m" -ge "$RAM_CAP_GB" ] || die "MemAvailable ${m} GB < RAM_CAP_GB $RAM_CAP_GB"
    if [ -z "$OUT" ]; then
      OUT="$QUANT_ROOT/$NAME-W8A8-$(date +%F)"
      mkdir -p "$OUT"; ln -sfn "$OUT" "$CURRENT"
      echo "new run: $OUT"
    else
      echo "rerunning the unfinished stages of: $OUT"
    fi
    log="$LOGDIR/run-$(date +%Y%m%d-%H%M%S).log"
    ln -sfn "$log" "$OUT/run.log"
    OUT="$OUT" setsid nohup "$SELF" run > "$log" 2>&1 < /dev/null &
    echo $! > "$OUT/run.pid"
    echo "started (pid $!), log $log"
    echo "progress: $SELF status" ;;
  status)
    resolve_out
    [ -n "$OUT" ] || die "no run yet ($CURRENT does not exist)"
    echo "run: $OUT"
    for s in "${STAGES[@]}"; do printf '  %-6s %s\n' "$s" "$(cat "$OUT/.done-$s" 2>/dev/null || echo -)"; done
    if [ -f "$OUT/RESULT" ]; then cat "$OUT/RESULT"; exit 0; fi
    if [ -f "$OUT/run.pid" ] && kill -0 "$(cat "$OUT/run.pid")" 2>/dev/null; then
      echo "RUNNING (pid $(cat "$OUT/run.pid")), MemAvailable $(mem_avail_gb) GB"
    else
      echo "NOT RUNNING and not finished - rerun with: $SELF start"
    fi
    if [ -e "$OUT/run.log" ]; then
      echo "-- blocks (AutoRound's bar: block, done/24 [elapsed<remaining, s per block]):"
      tr '\r' '\n' < "$OUT/run.log" | grep -E "^Quantizing layers\.[0-9]+" | tail -1 || true
      echo "-- last log lines:"
      tr '\r' '\n' < "$OUT/run.log" | grep -v -E "^(Quantizing|Map|Filter)" | grep -v '^\s*$' | tail -5
    fi ;;
  stop)
    resolve_out
    [ -n "$OUT" ] && [ -f "$OUT/run.pid" ] && kill -0 "$(cat "$OUT/run.pid")" 2>/dev/null || die "no run is running"
    kill -TERM -- "-$(cat "$OUT/run.pid")"
    echo "stopped the run in $OUT (pid $(cat "$OUT/run.pid") and its children); start reruns its unfinished stages" ;;
  run)
    shift
    resolve_out
    run_stages "$@" ;;
  calib)
    shift
    flags "$@"
    [ ${#REST[@]} = 0 ] || die "calib: unknown argument ${REST[0]}"
    SNAP=$(snapshot)
    env_py
    "$VENVPY" "$Q/d1_w8a8.py" calib "$SNAP" --nsamples "$NSAMPLES" --seqlen "$SEQLEN" --seed "$SEED" ;;
  selftest)
    W="$QUANT_ROOT/selftest-d1-$(date +%Y%m%d-%H%M%S)"; mkdir -p "$W"
    env_py
    (cd "$TREE" && "$VENVPY" -m tools.oracle.d1_make_tiny "$W/tiny")
    MODEL="$W/tiny" OUT="$W/out" ITERS=4 NSAMPLES=8 SEQLEN=512 BATCH=4 THREADS=8 "$SELF" run ;;
  test)
    env_py
    cd "$TREE"
    "$VENVPY" -m pytest -q "$Q/test_d1_w8a8.py" ;;
  *) sed -n '2,15p' "$0"; exit 2 ;;
esac
