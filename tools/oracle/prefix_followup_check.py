# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""The prefix cache across speculative steps, served: long greedy replies, then follow-up turns that restore inside
or at the end of them, each against a cold run of the same prompt.

    python3 -m tools.oracle.prefix_followup_check gen URL DIR [--n N] [--max-tokens T]
    python3 -m tools.oracle.prefix_followup_check follow URL DIR TAG [--n N]
    python3 -m tools.oracle.prefix_followup_check compare DIR HIT COLD [--log SERVER_LOG ...]
    python3 -m tools.oracle.prefix_followup_check same DIR_A DIR_B [TAG ...]

`gen` sends N long-reply prompts at once (b70-serve's several requests; greedy, /v1/completions on the chat
template's own text, so the follow-ups extend the reply's exact ids) and writes DIR/gen.json: each prompt's text and
ids, the reply's text and ids, its finish reason, and whether its ids end in a loop (the last P ids repeating the P
before them LOOP_REPEATS times, P 1..LOOP_MAX_PERIOD, at least LOOP_MIN_IDS ids in the cycle).

`follow` sends four requests a reply, N at a time, greedy, FOLLOW_TOKENS ids each, into DIR/<TAG>.json, in this
order:
  again the prompt alone again: its ids are the reply's first ids; it leaves each slot's resident session at the
        prompt and FOLLOW_TOKENS ids the speculative steps wrote
  mid1  the prompt, the reply's first 40 % (at a line end), the next user turn: it continues that resident session
        (the state the speculative steps committed) and prefills the rest, storing block snapshots inside the reply
  mid2  the same at 70 %: a restore of one of mid1's block snapshots
  full  the prompt, the whole reply, the next user turn: where the text re-reads the reply's ids (a reply that
        stopped; one cut at max_tokens can end inside a token) the request-end snapshot, the state after the reply's
        last speculative step; else a block snapshot of mid2's
The same command against a server with the prefix cache off (--prefix-cache-gb 0) gives the cold runs.

`compare` reads HIT's follow-ups against COLD's: each one's ids equal, else the first id where they part (reported, not
failed: see below); `again` the reply's first ids in both runs; every reply and follow-up loop-free; with --log, the
server log's `prefix:` restarts and `loop guard:` lines. Exit 0 when `again` holds and nothing loops.

A hit restores state the decode's kernels wrote (the verify rows of the speculative steps, or a resident session
continued), which a cold run prefills with the prompt pass's kernels instead: the two can part at a near-tie with no
wrong state. `same` is the bitwise check of the state across speculative steps: DIR_A and DIR_B two runs of the same
model and mode, one with the drafter (--spec auto) and one without (--spec off) - the replies' ids and each TAG's
follow-ups (default hit) equal, since a verify row is bitwise the plain decode's row (the lists' row invariance), so the
speculative steps must leave the plain decode's state, and the prefix cache must restore it. Exit 0 when all are equal.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import sys
import urllib.request

LOOP_REPEATS, LOOP_MAX_PERIOD, LOOP_MIN_IDS = 4, 2048, 64
FOLLOW_TOKENS = 256
KINDS = ("again", "mid1", "mid2", "full")
QUESTION = "Now list, in five short bullet points, the most important things you wrote above."

PROMPTS = [
    "Write a complete operating-systems textbook chapter on processes, threads, scheduling, virtual memory, file "
    "systems and I/O. For every concept give a full worked example in C with explanations. Be exhaustive and long.",
    "Implement a small SQL database engine in Python in one file: a tokenizer, a recursive-descent parser, a query "
    "planner, a B-tree storage layer, transactions with a write-ahead log, and a full test suite. Write all the code "
    "and explain every part.",
    "Write a long fantasy novella in twelve chapters about a cartographer who maps a city that rearranges itself "
    "every night. Give every chapter rich dialogue and detail.",
    "Derive, step by step and with full proofs, the main results of linear algebra used in machine learning: "
    "eigendecomposition, SVD, least squares, PCA, and the conditioning of linear systems, with worked numeric examples.",
    "Write a complete tutorial on building a compiler for a small typed language in Rust: lexer, parser, type checker, "
    "an intermediate representation, optimisation passes and x86-64 code generation, with all the code.",
    "Write a detailed history of computing from the abacus to modern GPUs, decade by decade, with the key people, "
    "machines, ideas and their consequences.",
    "Design and fully implement a distributed key-value store in Go with Raft consensus: leader election, log "
    "replication, snapshots, membership changes and a client library, with tests and commentary.",
    "Write an exhaustive guide to numerical methods for differential equations: Euler, Runge-Kutta, multistep, "
    "implicit and stiff solvers, finite differences and finite elements, with Python code and error analysis.",
]


def post(url, path, body, timeout=7200):
    req = urllib.request.Request(url.rstrip("/") + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def chat_text(url, messages):
    """The chat template's text of `messages` with the assistant turn's start (the ids a chat request prefills)."""
    ids = post(url, "/tokenize", {"messages": messages})["tokens"]
    return post(url, "/detokenize", {"tokens": ids})["prompt"], ids


def turn_parts(url):
    """The template's text between an assistant reply and the next user message, and after a user message (up to the
    assistant turn's start): from a one-turn and a two-turn rendering."""
    one, _ = chat_text(url, [{"role": "user", "content": "QQQ"}])
    two, _ = chat_text(url, [{"role": "user", "content": "QQQ"}, {"role": "assistant", "content": "RRR"},
                             {"role": "user", "content": "SSS"}])
    gen = one[one.index("QQQ") + 3:]
    sep = two[two.index("RRR") + 3:two.index("SSS")]
    return sep, gen


def loop_at(ids):
    """(period, repeats) of a cycle the ids end in, or None."""
    n = len(ids)
    for p in range(1, min(LOOP_MAX_PERIOD, n // LOOP_REPEATS) + 1):
        if p * LOOP_REPEATS < LOOP_MIN_IDS:
            continue
        tail = ids[n - p * LOOP_REPEATS:]
        if all(tail[i] == tail[i + p] for i in range(len(tail) - p)):
            return p, LOOP_REPEATS
    return None


def complete(url, prompt, max_tokens):
    r = post(url, "/v1/completions", {"prompt": prompt, "max_tokens": max_tokens, "temperature": 0,
                                      "return_token_ids": True})
    c = r["choices"][0]
    return {"text": c["text"], "ids": c["token_ids"], "finish": c["finish_reason"],
            "prompt_ids": r.get("prompt_token_ids", [])}


def gen(a):
    out = Path(a.dir)
    out.mkdir(parents=True, exist_ok=True)
    prompts = []
    for p in PROMPTS[:a.n]:
        text, ids = chat_text(a.url, [{"role": "user", "content": p}])
        prompts.append({"user": p, "text": text, "ids": ids})
    with ThreadPoolExecutor(a.n) as ex:
        replies = list(ex.map(lambda p: complete(a.url, p["text"], a.max_tokens), prompts))
    rows = []
    for p, r in zip(prompts, replies):
        if r["prompt_ids"] != p["ids"]:
            sys.exit("gen: the completion's prompt ids are not the chat template's: the follow-ups would not extend them")
        lp = loop_at(r["ids"])
        rows.append({**p, "reply": r["text"], "reply_ids": r["ids"], "finish": r["finish"], "loop": lp})
        print(f"gen: prompt {len(p['ids'])} ids, reply {len(r['ids'])} ids ({r['finish']})"
              + (f", ENDS IN A LOOP: period {lp[0]}" if lp else ""))
    (out / "gen.json").write_text(json.dumps({"url": a.url, "rows": rows}))


def cut_at(text, frac):
    """The text's first `frac`, ended at a line end (or a space) so the follow-up's ids re-read the reply's."""
    k = int(len(text) * frac)
    nl = text.rfind("\n", 0, k)
    if nl < len(text) * frac / 2:
        nl = text.rfind(" ", 0, k)
    return text[:nl + 1] if nl > 0 else text[:k]


def follow(a):
    d = Path(a.dir)
    rows = json.loads((d / "gen.json").read_text())["rows"]
    sep, gen_start = turn_parts(a.url)
    asks = []
    for i, r in enumerate(rows):
        asks.append({"row": i, "kind": "again", "prompt": r["text"]})
    for kind, frac in (("mid1", 0.4), ("mid2", 0.7), ("full", 1.0)):
        for i, r in enumerate(rows):
            body = r["reply"] if frac >= 1.0 else cut_at(r["reply"], frac)
            asks.append({"row": i, "kind": kind, "prompt": r["text"] + body + sep + QUESTION + gen_start})
    out = []
    for kind in KINDS:   # the kinds in order: each one's restores see the ones before
        group = [x for x in asks if x["kind"] == kind]
        with ThreadPoolExecutor(a.n) as ex:
            done = list(ex.map(lambda x: complete(a.url, x["prompt"], FOLLOW_TOKENS), group))
        for x, r in zip(group, done):
            g = rows[x["row"]]
            if kind == "full" and r["prompt_ids"][:len(g["ids"]) + len(g["reply_ids"])] != g["ids"] + g["reply_ids"]:
                print(f"follow {a.tag}: reply {x['row']} full: the text does not re-read the reply's ids, so the "
                      "request-end snapshot cannot be reached")
            out.append({"row": x["row"], "kind": kind, "prompt_ids": r["prompt_ids"], "ids": r["ids"],
                        "text": r["text"], "finish": r["finish"]})
            print(f"follow {a.tag}: reply {x['row']} {kind}: prompt {len(r['prompt_ids'])} ids, {len(r['ids'])} ids")
    (d / f"{a.tag}.json").write_text(json.dumps(out))


def compare(a):
    d = Path(a.dir)
    rows = json.loads((d / "gen.json").read_text())["rows"]
    hit = json.loads((d / f"{a.hit}.json").read_text())
    cold = {(x["row"], x["kind"]): x for x in json.loads((d / f"{a.cold}.json").read_text())}
    bad = 0
    for i, r in enumerate(rows):
        if r["loop"]:
            bad += 1
            print(f"FAIL reply {i}: ends in a loop (period {r['loop'][0]})")
    for run, xs in (("hit", hit), ("cold", cold.values())):
        for x in xs:
            if x["kind"] == "again":
                want = rows[x["row"]]["reply_ids"][:len(x["ids"])]
                if x["ids"] != want:
                    bad += 1
                    j = next((k for k, (p, q) in enumerate(zip(x["ids"], want)) if p != q), len(want))
                    print(f"FAIL reply {x['row']} again ({run}): parts from the reply at id {j}")
    for h in hit:
        c = cold[(h["row"], h["kind"])]
        what = f"reply {h['row']} {h['kind']} ({len(h['prompt_ids'])} prompt ids)"
        if h["prompt_ids"] != c["prompt_ids"]:
            bad += 1
            print(f"FAIL {what}: the prompts' ids differ between the runs")
            continue
        if loop_at(h["ids"]):
            bad += 1
            print(f"FAIL {what}: the follow-up ends in a loop")
        if h["ids"] == c["ids"]:
            print(f"ok   {what}: {len(h['ids'])} ids the cold run's")
        else:
            j = parting(h["ids"], c["ids"])
            print(f"part {what}: parts from the cold run at id {j} of {len(h['ids'])}")
    for log in a.log or []:
        for line in Path(log).read_text(errors="replace").splitlines():
            if re.search(r"^(prefix: (slot \d+ )?kind|loop guard:)", line):
                print(f"log  {line}")
    print(f"prefix_followup_check: {'OK' if bad == 0 else f'{bad} FAILED'}")
    return 0 if bad == 0 else 1


def parting(x, y):
    """The first index where two id lists differ (the shorter one's length when one is the other's start), or None."""
    if x == y:
        return None
    return next((k for k, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))


def same(a):
    bad = 0
    ga, gb = (json.loads((Path(d) / "gen.json").read_text())["rows"] for d in (a.dir_a, a.dir_b))
    for i, (x, y) in enumerate(zip(ga, gb)):
        j = parting(x["reply_ids"], y["reply_ids"])
        bad += j is not None
        print(f"{'ok  ' if j is None else 'FAIL'} reply {i}: {len(x['reply_ids'])} / {len(y['reply_ids'])} ids"
              + ("" if j is None else f", parting at id {j}"))
    for tag in a.tag or ["hit"]:
        fa, fb = ({(x["row"], x["kind"]): x for x in json.loads((Path(d) / f"{tag}.json").read_text())}
                  for d in (a.dir_a, a.dir_b))
        for key in sorted(fa, key=lambda k: (KINDS.index(k[1]), k[0])):
            x, y = fa[key], fb[key]
            if x["prompt_ids"] != y["prompt_ids"]:
                why = " (other prompt ids)"
            else:
                j = parting(x["ids"], y["ids"])
                why = "" if j is None else f", parting at id {j}"
            bad += why != ""
            print(f"{'ok  ' if why == '' else 'FAIL'} {tag} reply {key[0]} {key[1]}{why}")
    print(f"prefix_followup_check same: {'OK' if bad == 0 else f'{bad} FAILED'}")
    return 0 if bad == 0 else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("url")
    g.add_argument("dir")
    g.add_argument("--n", type=int, default=4)
    g.add_argument("--max-tokens", type=int, default=48000)
    f = sub.add_parser("follow")
    f.add_argument("url")
    f.add_argument("dir")
    f.add_argument("tag")
    f.add_argument("--n", type=int, default=4)
    c = sub.add_parser("compare")
    c.add_argument("dir")
    c.add_argument("hit")
    c.add_argument("cold")
    c.add_argument("--log", action="append")
    m = sub.add_parser("same")
    m.add_argument("dir_a")
    m.add_argument("dir_b")
    m.add_argument("tag", nargs="*")
    a = ap.parse_args()
    if a.cmd == "gen":
        gen(a)
    elif a.cmd == "follow":
        follow(a)
    elif a.cmd == "same":
        sys.exit(same(a))
    else:
        sys.exit(compare(a))


if __name__ == "__main__":
    main()
