# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""The golden slot set of d1-Omni-2B or d1-2B (the snapshot's, d1_ref.model_of): requests in d1's own format and
their reference outputs (d1_ref.py).

    python -m tools.oracle.d1_golden make SNAPSHOT OUT [--seed 52]
    python -m tools.oracle.d1_golden run SNAPSHOT OUT --dtype bf16|fp32 [--device cpu|xpu] [--threads N] [--only P]

`make` writes OUT/requests/<name>.json (`{"state": ..., "questions": {name: question}}`) and OUT/requests.json (the
list, each request's packed length and question count). The requests: JSON and text states of the calibration's
domains (tools/quantize/d1/calib.py, other draws) at four packed lengths - 200 tokens (inside the sliding window),
1k, 4k and 16k - with 1, 4 and 16 questions a state (16: one `set` pass of the checkpoint's `d1_set_size`), the
questions of every type d1 reads (noul, choice with up to 26 and with more than 26 options, multiple, score, text /
number / date reads, a number estimate on a grid), and at each length a needle read: one line holding an access code
at 10, 50 and 90 % of a service log, read back by a text question (the long-context recall check).

`run` answers every request alone with d1_ref's runner (`system_one`, one pass a request) at `--dtype` on
`--device`, writing OUT/<dtype>/<name>.d1.safetensors and .d1.json (d1_ref.write_run: each slot's logits at the ids
its readout asks, the vocabulary's logsumexp, the slot hiddens, the state rows' final hidden, the answers). A request
whose output exists is skipped, so a run resumes; `--only` runs the requests whose name starts with P (one queue line a
set: a 16k bf16 request takes ~7 min on the box CPU). The fp32 run on a card (`--device xpu`) pins IEEE fp32
(oracle/device.py).
"""

import argparse
import copy
import json
from pathlib import Path
import random
import time

import torch

from tools.oracle import device as oracle_device
from tools.oracle.d1_ref import DTYPES, d1_package, load_request, model_of, reader, write_run
from tools.quantize.d1 import calib

LENGTHS = (200, 1024, 4096, 16384)
COUNTS = {1: 5, 4: 4, 16: 3}   # questions a state: requests of that count at each length
DEPTHS = (10, 50, 90)          # the needle's place in its state, percent


def packed_len(ref, state, questions):
    seqs = ref._sequences([(state, [ref.ask(q) for q in questions.values()], [])])
    return sum(len(s[2]) for s in seqs)


def grown(ref, rng, make, grow, questions, target):
    """A state of `make`'s domain grown item by item until the packed request reaches `target` tokens."""
    state = make(rng)
    while packed_len(ref, state, questions) < target:
        state = grow(rng, copy.deepcopy(state))
    return state


def needle(ref, rng, target, depth):
    """A service log of about `target` packed tokens with an access code on the line at `depth` % of it."""
    code = f"{rng.choice('BCDFGHKMPRTVX')}{rng.choice('BCDFGHKMPRTVX')}-{rng.randint(1000, 9999)}"
    q = {"code": {"type": "text", "instructions": "What is the access code given in the log?"}}
    head = calib._log(rng)
    lines = []
    while packed_len(ref, head + "".join(lines), q) < target:
        lines.append(calib._log_grow(rng, ""))
    at = round(len(lines) * depth / 100)
    lines.insert(at, f"2026-03-14T09:{rng.randint(10, 59)}:00Z INFO auth-api[{rng.randint(100, 9999)}]: "
                     f"temporary access code for the maintenance window is {code}\n")
    return head + "".join(lines), q, code


def make(ref, out, seed):
    rng = random.Random(seed)
    (out / "requests").mkdir(parents=True, exist_ok=True)
    index = []
    pool = len(calib._questions(rng))
    turn = 0
    for target in LENGTHS:
        for count, draws in COUNTS.items():
            for d in range(draws):
                mk, grow = calib.DOMAINS[(turn + d) % len(calib.DOMAINS)]
                qs = calib._questions(rng)
                if count == 1:
                    picked = [qs[(turn * 3 + d) % pool]]   # every type at some length
                else:
                    picked = rng.sample(qs, count)
                questions = {f"q{k}": q for k, q in enumerate(picked)}
                state = grown(ref, rng, mk, grow, questions, target)
                name = f"len{target}-n{count}-{d}"
                index.append({"name": name, "domain": mk.__name__.strip("_"), "questions": count,
                              "tokens": packed_len(ref, state, questions)})
                (out / "requests" / f"{name}.json").write_text(json.dumps({"state": state, "questions": questions},
                                                                          indent=1) + "\n")
            turn += 1
        for depth in DEPTHS:
            state, questions, code = needle(ref, rng, target, depth)
            name = f"len{target}-needle{depth}"
            index.append({"name": name, "domain": "log", "questions": 1, "needle": code,
                          "tokens": packed_len(ref, state, questions)})
            (out / "requests" / f"{name}.json").write_text(json.dumps({"state": state, "questions": questions},
                                                                      indent=1) + "\n")
    (out / "requests.json").write_text(json.dumps({"seed": seed, "requests": index}, indent=1) + "\n")
    print(f"{len(index)} requests, {sum(r['tokens'] for r in index):,} tokens -> {out}")


def run(ref, out, dtype, only=""):
    index = [r for r in json.loads((out / "requests.json").read_text())["requests"] if r["name"].startswith(only)]
    done = 0
    for r in index:
        dst = out / dtype / f"{r['name']}.d1.safetensors"
        if dst.exists() and dst.with_suffix(".json").exists():
            continue
        request = load_request(out / "requests" / f"{r['name']}.json")
        ref.records = []
        t0 = time.time()
        answer = ref.system_one(*request)
        write_run(ref, request, answer, dst)
        done += 1
        extra = ""
        if "needle" in r:
            extra = f"  needle {r['needle']} read {answer['answers']['code']}"
        print(f"[{index.index(r) + 1}/{len(index)}] {r['name']} {r['tokens']} tokens {time.time() - t0:.1f} s"
              f"{extra}", flush=True)
    print(f"{done} requests run, {dtype}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("make", "run"):
        q = sub.add_parser(name)
        q.add_argument("snapshot", type=Path)
        q.add_argument("out", type=Path)
        q.add_argument("--threads", type=int, default=8)
        if name == "make":
            q.add_argument("--seed", type=int, default=52)
        else:
            q.add_argument("--dtype", choices=tuple(DTYPES), required=True)
            q.add_argument("--device", default="cpu")
            q.add_argument("--only", default="", help="the requests whose name starts with this (a queue line a set)")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    package = d1_package(model_of(args.snapshot))
    if args.command == "make":
        make(reader(package)(args.snapshot, torch.bfloat16), args.out, args.seed)
        return
    dev = oracle_device.setup(args.device)
    with torch.inference_mode():
        run(reader(package)(args.snapshot, DTYPES[args.dtype], dev), args.out, args.dtype, args.only)


if __name__ == "__main__":
    main()
