#!/usr/bin/env bash
# One command: mistralai/NemoChonk-Nano-95B-A7B-Preview (Mistral 5 Nano) -> the int4 sidecar of its gated-delta
# projections: AutoRound W4A16 g64 symmetric over the 32 gated-delta sublayers' wq, wk, wv, wo_gate, w_decay,
# w_beta, wo, pre-rotated by a block Hadamard of 128 on the input, calibrated on the model's own answers.
# Runs on a CUDA machine with ~200 GB RAM and one 80 GB GPU (an H100 was used), not on the B70 box.
#
#   tools/quantize/quantize_nemochonk.sh dry-run       resolve the snapshot, AutoRound, the fork; check resources
#   tools/quantize/quantize_nemochonk.sh selftest      unit tests + AutoRound on a tiny random model (~1 min)
#   tools/quantize/quantize_nemochonk.sh start         run the stages detached (a finished stage is skipped)
#   tools/quantize/quantize_nemochonk.sh status        stages done, AutoRound's last block line, the result
#   tools/quantize/quantize_nemochonk.sh stop          stop the run (start reruns the stage it was in)
#   tools/quantize/quantize_nemochonk.sh run [--only S | --from S]   the stages in the foreground
#
# NEMOCHONK_HOST=<ssh alias>: every command above runs there instead (this tree's tools/quantize synced to
# $ROOT/engine first); the address is never printed.
#
# Stages (each leaves $WORK/.done-<stage>):
#   setup     python3.12-dev (Triton builds a C helper), a uv venv (python 3.12) in $ROOT/venv, the makers' vLLM
#             fork at FORK_REF in $ROOT/fork (requirements/build/cuda.txt, then an editable install on the
#             precompiled wheel of VLLM_WHEEL_COMMIT), runai-model-streamer (the fork's mistral loader needs it),
#             AutoRound editable in $ROOT/auto-round: upstream main + AR_PATCHES (git am; the two local commits
#             of our AutoRound fork's local-patches-v2: `git format-patch -2`)
#   generate  tools/quantize/nemochonk/calib_sources.py + gen_calib.py build / generate / finalize: the release
#             served by the fork (serve_release below), 1,024 own answers (temperature 1.0, top-p 1.0, min-p
#             0.005, at most 2048 tokens, loops dropped) -> $CALIB/calib_960.jsonl, heldout_64.jsonl,
#             manifest.json (datasets, revisions, licences); CODE_ROOT names the code files the build reads
#   quant     tools/quantize/nemochonk/autoround_run.py: ITERS (400) iterations, 960 samples, batch 8, seed 42,
#             low_gpu_mem_usage, torch.compile off -> $WORK/raw (+ nemochonk_gdn_recipe.json); KEEP_GATES=1
#             leaves w_decay / w_beta bf16 (5 x 32 linears)
#   export    tools/quantize/nemochonk/finalize.py -> $OUT: sidecar.safetensors (release names), config.json with
#             the quantization_config and the rotation, nemochonk_gdn_recipe.json, README.md, LICENSE.md
#   eval      (not in the default list: run --only eval) the release and the dequantised sidecar (W' R^T in bf16, eval_served.py dequant) served in turn;
#             on the 64 held-out samples: top-100 prompt logprobs and the greedy answers with tools; mean / p99
#             KL, top-1 agreement (all, by position, prompt / answer tokens), tool-call validity on both sides,
#             and the release served twice for the noise floor -> $WORK/eval/{release,release2,sidecar}, stage4.json
#   check     tools/quantize/check_gptq_export.py --nemochonk-gdn --source <snapshot>: last line
#             "NEMOCHONK GDN QUANT: OK <dir>" or "NEMOCHONK GDN QUANT: FAIL <reason>"
#
# Upload (by hand, after the check): the release and the sidecar joined into one checkpoint first
#   tools/quantize/nemochonk/package_full.py <release snapshot> $OUT <full dir>
#   hf upload urakozz/NemoChonk-Nano-95B-A7B-Preview-W4A16-g64-AutoRound <full dir> .
#
# Overridables: ROOT ($HOME/nemochonk), OUT ($ROOT/export/<name>), CALIB ($ROOT/calib), ITERS (400),
# KEEP_GATES (0), FORK_REPO, FORK_REF, VLLM_WHEEL_COMMIT, AR_PATCHES (a dir of .patch files), CODE_ROOT,
# RAM_MIN_GB (150), DISK_MIN_GB (200).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"          # tools/
Q="$HERE/quantize/nemochonk"
SELF="$HERE/quantize/quantize_nemochonk.sh"
RELEASE=mistralai/NemoChonk-Nano-95B-A7B-Preview
REPO_OUT=urakozz/NemoChonk-Nano-95B-A7B-Preview-W4A16-g64-AutoRound

if [ -n "${NEMOCHONK_HOST:-}" ]; then
  # the same command on the GPU machine, from its copy of tools/quantize
  rsync -a -e 'ssh -o LogLevel=ERROR' --relative "$HERE/./quantize/nemochonk" "$HERE/./quantize/qwen4exp/gptq_experts.py" \
    "$HERE/./quantize/check_gptq_export.py" "$HERE/./quantize/quantize_nemochonk.sh" \
    "$NEMOCHONK_HOST:${ROOT_REMOTE:-nemochonk}/engine/tools/" 2>&1 | sed -E 's/[0-9]{1,3}(\.[0-9]{1,3}){3}/<ip>/g'
  vars=$(env | grep -E '^(OUT|CALIB|ITERS|KEEP_GATES|FORK_REF|CODE_ROOT|AR_PATCHES)=' | sed 's/^/export /; s/$/;/' | tr '\n' ' ')
  exec ssh -o LogLevel=ERROR "$NEMOCHONK_HOST" "$vars ${ROOT_REMOTE:-nemochonk}/engine/tools/quantize/quantize_nemochonk.sh $(printf '%q ' "$@")" \
    2>&1 | sed -E 's/[0-9]{1,3}(\.[0-9]{1,3}){3}/<ip>/g'
fi

ROOT="${ROOT:-$HOME/nemochonk}"
CALIB="${CALIB:-$ROOT/calib}"
ITERS="${ITERS:-400}"
KEEP_GATES="${KEEP_GATES:-0}"
NAME="NemoChonk-Nano-95B-A7B-Preview-GDN-W4A16-g64$([ "$KEEP_GATES" = 1 ] && echo -gates-bf16)"
OUT="${OUT:-$ROOT/export/$NAME}"
WORK="$OUT.work"
FORK_REPO="${FORK_REPO:-https://github.com/mistral/Mistral5-NemoChonk-Preview}"
FORK_REF="${FORK_REF:-16916ca8d880553d3fa46e40715654c1b6d2f2c3}"
VLLM_WHEEL_COMMIT="${VLLM_WHEEL_COMMIT:-5443de9e975463966b139b7d0432f074b3f0cfc2}"
AR_PATCHES="${AR_PATCHES:-$ROOT/ar-patches}"
RAM_MIN_GB="${RAM_MIN_GB:-150}"
DISK_MIN_GB="${DISK_MIN_GB:-200}"
PY="$ROOT/venv/bin/python"
PORT=8000
STAGES=(setup generate quant export check)   # eval: run --only eval
export PATH="$HOME/.local/bin:$PATH"

die() { echo "quantize_nemochonk: $*" >&2; exit 2; }

snapshot() {
  local e="$HOME/.cache/huggingface/hub/models--${RELEASE//\//--}"
  [ -f "$e/refs/main" ] || die "$RELEASE is not in the HF cache: hf download $RELEASE"
  echo "$e/snapshots/$(cat "$e/refs/main")"
}

mem_avail_gb() { awk '/MemAvailable/ {printf "%d", $2 / 1048576}' /proc/meminfo; }
disk_free_gb() { mkdir -p "$1"; df -BG --output=avail "$1" | tail -1 | tr -dc 0-9; }

ar_env() {   # what the recipe records of AutoRound and the fork
  export AR_COMMIT AR_BASE AR_PATCH AR_REPO=intel/auto-round FORK_COMMIT
  AR_COMMIT=$(git -C "$ROOT/auto-round" rev-parse HEAD)
  AR_BASE=$(git -C "$ROOT/auto-round" rev-parse origin/main)
  AR_PATCH="$(git -C "$ROOT/auto-round" rev-list --count origin/main..HEAD) local commits: $(git -C "$ROOT/auto-round" log --format=%s origin/main..HEAD | cut -c1-60 | paste -sd ';')"
  FORK_COMMIT=$(git -C "$ROOT/fork" rev-parse HEAD)
}

# serve <snapshot dir> <log>: the fork's server on 127.0.0.1:$PORT (the release's own settings: mistral tokenizer,
# config and loader, MTP 3, the mistral reasoning and tool parsers), up to 100 logprobs; waits until it answers
serve() {
  ( . "$ROOT/venv/bin/activate"
    exec vllm serve "$1" --served-model-name nano \
      --tokenizer-mode mistral --config-format mistral --load-format mistral \
      --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \
      --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice \
      --max-model-len 8192 --max-logprobs 100 --host 127.0.0.1 --port $PORT ) > "$2" 2>&1 &
  SERVER=$!
  for _ in $(seq 120); do
    curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null && return 0
    kill -0 $SERVER 2>/dev/null || die "the server died: tail $2"
    sleep 10
  done
  die "the server did not answer in 20 min: tail $2"
}
unserve() { kill "$SERVER" 2>/dev/null || true; wait "$SERVER" 2>/dev/null || true; }

stage_setup() {
  dpkg -s python3.12-dev > /dev/null 2>&1 || sudo apt-get install -y python3.12-dev
  command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
  [ -x "$PY" ] || uv venv -p 3.12 "$ROOT/venv"
  [ -d "$ROOT/fork/.git" ] || git clone "$FORK_REPO" "$ROOT/fork"
  git -C "$ROOT/fork" fetch -q origin && git -C "$ROOT/fork" -c advice.detachedHead=false checkout -q "$FORK_REF"
  ( . "$ROOT/venv/bin/activate"; cd "$ROOT/fork"
    uv pip install -r requirements/build/cuda.txt
    VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_COMMIT="$VLLM_WHEEL_COMMIT" uv pip install -e . --no-build-isolation
    uv pip install runai-model-streamer jsonschema )
  if [ ! -d "$ROOT/auto-round/.git" ]; then
    git clone https://github.com/intel/auto-round "$ROOT/auto-round"
    ls "$AR_PATCHES"/*.patch > /dev/null 2>&1 || die "no AutoRound patches in $AR_PATCHES (git format-patch -2 of local-patches-v2)"
    git -C "$ROOT/auto-round" am -q "$AR_PATCHES"/*.patch
  fi
  ( . "$ROOT/venv/bin/activate"; uv pip install -e "$ROOT/auto-round" --no-deps )
  "$PY" -c "import torch, vllm, auto_round; print('torch', torch.__version__, '| vllm', vllm.__version__, '| auto_round', auto_round.__version__)"
}

stage_generate() {
  [ -f "$CALIB/manifest.json" ] && { echo "calibration already in $CALIB"; return 0; }
  [ -n "${CODE_ROOT:-}" ] || die "set CODE_ROOT (the code files gen_calib.py build reads)"
  local S; S=$(snapshot)
  "$PY" "$Q/calib_sources.py" --out "$CALIB/src"
  "$PY" "$Q/gen_calib.py" build --src "$CALIB/src" --snapshot "$S" --code-root "$CODE_ROOT" --out "$CALIB"
  serve "$S" "$WORK/serve-generate.log"
  "$PY" "$Q/gen_calib.py" generate --out "$CALIB" --url "http://127.0.0.1:$PORT" || { unserve; return 1; }
  unserve
  "$PY" "$Q/gen_calib.py" finalize --src "$CALIB/src" --out "$CALIB" --snapshot "$S"
}

stage_quant() {
  [ -e "$WORK/raw" ] && mv "$WORK/raw" "$WORK/raw-$(date +%H%M%S)-stopped"
  ar_env
  local g=(); [ "$KEEP_GATES" = 1 ] && g=(--keep-gates-bf16)
  (cd "$Q" && "$PY" autoround_run.py --snapshot "$(snapshot)" --calib "$CALIB" --out "$WORK/raw" --iters "$ITERS" "${g[@]}")
}

stage_export() {
  "$PY" "$Q/finalize.py" "$WORK/raw" "$(snapshot)" "$OUT" --repo "$REPO_OUT"
}

stage_eval() {
  local S; S=$(snapshot)
  mkdir -p "$WORK/eval"
  if [ ! -f "$WORK/eval/release/tools.jsonl" ]; then
    serve "$S" "$WORK/eval/serve-release.log"
    "$PY" "$Q/eval_served.py" collect "http://127.0.0.1:$PORT" "$CALIB/heldout_64.jsonl" "$WORK/eval/release" || { unserve; return 1; }
    unserve
  fi
  [ -f "$WORK/eval/ckpt/.done" ] || { "$PY" "$Q/eval_served.py" dequant "$OUT" "$S" "$WORK/eval/ckpt" && touch "$WORK/eval/ckpt/.done"; }
  serve "$WORK/eval/ckpt" "$WORK/eval/serve-sidecar.log"
  "$PY" "$Q/eval_served.py" collect "http://127.0.0.1:$PORT" "$CALIB/heldout_64.jsonl" "$WORK/eval/sidecar" || { unserve; return 1; }
  unserve
  if [ ! -f "$WORK/eval/release2/logprobs.jsonl" ]; then      # the noise floor: the release served a second time
    serve "$S" "$WORK/eval/serve-release2.log"
    "$PY" "$Q/eval_served.py" collect "http://127.0.0.1:$PORT" "$CALIB/heldout_64.jsonl" "$WORK/eval/release2" --logprobs-only || { unserve; return 1; }
    unserve
  fi
  "$PY" "$Q/eval_served.py" compare "$WORK/eval/release" "$WORK/eval/release2" "$CALIB/heldout_64.jsonl" | tee "$WORK/eval/noise.txt"
  "$PY" "$Q/eval_served.py" compare "$WORK/eval/release" "$WORK/eval/sidecar" "$CALIB/heldout_64.jsonl" | tee "$WORK/eval/stage4.txt"
  cp "$WORK/eval/sidecar/stage4.json" "$WORK/stage4.json"
}

stage_check() {
  "$PY" "$HERE/quantize/check_gptq_export.py" "$OUT" --nemochonk-gdn --source "$(snapshot)" | tee "$WORK/check.txt"
  tail -1 "$WORK/check.txt" > "$WORK/RESULT"
  grep -q "^NEMOCHONK GDN QUANT: OK" "$WORK/RESULT"
}

run_stages() {
  local only="" from="" hit=0
  while [ $# -gt 0 ]; do
    case "$1" in --only) only=$2; shift 2 ;; --from) from=$2; shift 2 ;; *) die "run: unknown argument $1" ;; esac
  done
  mkdir -p "$WORK"
  exec 8> "$WORK/run.lock"; flock -n 8 || die "another process is running $OUT"
  echo "quantize_nemochonk: $(date -u +%FT%TZ) OUT=$OUT ITERS=$ITERS KEEP_GATES=$KEEP_GATES CALIB=$CALIB"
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

case "${1:-}" in
  start)
    mkdir -p "$WORK" "$ROOT/logs"
    if [ -f "$WORK/run.pid" ] && kill -0 "$(cat "$WORK/run.pid")" 2>/dev/null; then die "already running (pid $(cat "$WORK/run.pid"))"; fi
    log="$ROOT/logs/quantize-$(date +%Y%m%d-%H%M%S).log"
    ln -sfn "$log" "$WORK/run.log"
    setsid nohup "$SELF" run > "$log" 2>&1 < /dev/null &
    echo $! > "$WORK/run.pid"
    echo "started (pid $!), log $log" ;;
  status)
    echo "run: $OUT"
    for s in "${STAGES[@]}"; do printf '  %-8s %s\n' "$s" "$(cat "$WORK/.done-$s" 2>/dev/null || echo -)"; done
    [ -f "$WORK/RESULT" ] && cat "$WORK/RESULT"
    [ -f "$WORK/eval/stage4.txt" ] && cat "$WORK/eval/stage4.txt"
    if [ -f "$WORK/run.pid" ] && kill -0 "$(cat "$WORK/run.pid")" 2>/dev/null; then
      echo "RUNNING (pid $(cat "$WORK/run.pid")), MemAvailable $(mem_avail_gb) GB"
      sed 's/\x1b\[[0-9;]*m//g' "$WORK/run.log" | tr '\r' '\n' | grep -a 'layers in the block, loss iter' | tail -1
      sed 's/\x1b\[[0-9;]*m//g' "$WORK/run.log" | tr '\r' '\n' | grep -ao 'Quantizing layers\.[0-9]*: *[0-9]*%[^]]*\]' | tail -1
    fi ;;
  stop)
    p=$(cat "$WORK/run.pid" 2>/dev/null || true)
    [ -n "$p" ] && kill -0 "$p" 2>/dev/null || die "no run is running"
    kill -TERM -- "-$p"
    echo "stopped the run in $OUT (pid $p and its children)" ;;
  dry-run)
    S=$(snapshot); m=$(mem_avail_gb); d=$(disk_free_gb "$(dirname "$OUT")")
    echo "snapshot $S"
    echo "OUT $OUT  CALIB $CALIB  ITERS $ITERS  KEEP_GATES $KEEP_GATES"
    [ -d "$ROOT/auto-round/.git" ] && { ar_env; echo "AutoRound $AR_COMMIT on $AR_BASE ($AR_PATCH)"; echo "fork $FORK_COMMIT"; }
    [ -f "$CALIB/manifest.json" ] && echo "calibration $(wc -l < "$CALIB/calib_960.jsonl") + $(wc -l < "$CALIB/heldout_64.jsonl") samples"
    command -v nvidia-smi > /dev/null && nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader
    [ "$m" -ge "$RAM_MIN_GB" ] || die "MemAvailable $m GB < RAM_MIN_GB $RAM_MIN_GB (AutoRound's activation cache takes ~110 GB)"
    [ "$d" -ge "$DISK_MIN_GB" ] || die "$d GB free < DISK_MIN_GB $DISK_MIN_GB (the eval checkpoint rewrites the shards with the GDN linears)"
    echo "MemAvailable $m GB, $d GB free: OK" ;;
  selftest)
    W="$ROOT/scratch/selftest-$(date +%Y%m%d-%H%M%S)"; mkdir -p "$W/calib"
    (cd "$Q" && CUDA_VISIBLE_DEVICES= "$PY" test_nemochonk_quant.py)
    "$PY" "$Q/tiny.py" "$W/tiny"
    "$PY" - "$W/calib" <<'EOF'
import json, random, sys
random.seed(0)
with open(f"{sys.argv[1]}/calib_960.jsonl", "w") as f:
    for i in range(8):
        f.write(json.dumps({"id": i, "share": "x", "ids": [random.randrange(512) for _ in range(random.randint(100, 2048))]}) + "\n")
json.dump({"datasets": {}}, open(f"{sys.argv[1]}/manifest.json", "w"))
EOF
    (cd "$Q" && "$PY" autoround_run.py --snapshot "$W/tiny" --calib "$W/calib" --out "$W/raw" --iters 5 --nsamples 4 --batch-size 2)
    (cd "$Q" && "$PY" autoround_run.py --snapshot "$W/tiny" --calib "$W/calib" --out "$W/raw-gates" --iters 2 --nsamples 2 --batch-size 2 --keep-gates-bf16)
    ls "$W"/raw/*/model.safetensors "$W"/raw-gates/*/model.safetensors && echo "SELFTEST OK $W" ;;
  run) shift; run_stages "$@" ;;
  *) sed -n '2,13p' "$0"; exit 2 ;;
esac
