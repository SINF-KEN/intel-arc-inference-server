# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""d1-Omni-2B or d1-2B through b70-serve: d1's own runner over the engine's POST /v1/d1/slots, the golden slot gate,
and the engine's own answers (POST /v1/decisions) against d1's runner over the same engine.

    python -m tools.oracle.d1_serve_check run URL SNAPSHOT GOLDEN OUT [--asked]
    python -m tools.oracle.d1_serve_check gate GOLDEN OUT
    python -m tools.oracle.d1_serve_check decide URL GOLDEN OUT

`run` answers every request of the golden set (GOLDEN/requests.json, d1_golden.py) with d1's runner (`system_one`:
prompts, `set` packing, readouts, pointer reads, calibration - d1_ref's runner) whose backbone and head are the
engine's: each sequence of a batch one POST, its slot rows' hidden, its code slots' logits and its state rows'
hidden back as bf16. It writes OUT/<name>.d1.safetensors and .d1.json in d1_ref.write_run's format. `--asked` sends
each code slot's readout ids (`head_ids`) and gets their logits alone, the rest of the vocabulary -inf: the same
logits at those ids and the same option softmax up to rounding, but `slot.lse` is then over the asked ids only, so
`gate` needs a run without it.

`gate` holds OUT to the golden references: every decision (`decided`: the pick, not its probability) equal to the
bf16 reference's (d1_ref's runner on the CPU, bitwise transformers' d1) or, where bf16 and fp32 decide apart, to
fp32's; the engine's log-probabilities at the asked ids (logit - logsumexp) and slot hiddens no
further from the fp32 reference than the bf16 reference's are, over the set (mean |dlogp| and the slot hiddens' mean
cosine). Exit 0 when both hold.

`decide` posts every golden request to the engine's POST /v1/decisions (the engine's own prompts, packing, readouts
and value reading) and holds its answers (OUT/<name>.decide.json) to `run --asked`'s against the same server
(OUT/<name>.d1.json: d1's runner over the same passes): every decision, text, span and path equal, every
probability within 1e-4 (d1 reads its softmax and pointer in fp32, the engine in double) and the same input tokens. Exit 0 when all hold.
"""

import argparse
import base64
import json
from pathlib import Path
import sys
import time
import urllib.request

import torch
from safetensors import safe_open

from tools.oracle.d1_ref import d1_package, load_request, model_of, reader, write_run


def bf16(text, *shape):
    raw = base64.b64decode(text)
    if not raw:
        return torch.zeros(*shape, dtype=torch.bfloat16)
    return torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).view(*shape)


def engine_reader(package, url, asked=False):
    """d1_ref's runner with `_pass` over the engine (`asked`: the head at each code slot's readout ids only)."""

    class EngineRef(reader(package)):
        def _pass(self, seqs, batch, slots, pointer):
            d, vocab = self.text.c.hidden_size, self.text.c.vocab_size
            code_slots = pointer["code_slots"].tolist() if pointer is not None else list(range(len(slots)))
            p_rows = pointer["rows"].tolist() if pointer is not None else []
            width = pointer["width"] if pointer is not None else 0
            at = torch.zeros(len(slots), d, dtype=torch.bfloat16)
            codes = torch.zeros(len(code_slots), vocab, dtype=torch.bfloat16)
            states = torch.zeros(len(p_rows), width, d, dtype=torch.bfloat16) if pointer is not None else None
            state_rows = []
            for r, b in enumerate(batch):
                sids, state_len, question = list(seqs[b][2]), seqs[b][3], list(seqs[b][4])
                mine = [j for j, s in enumerate(slots) if s[0] == r]
                heads = [j for j in code_slots if slots[j][0] == r]
                want = min(len(sids), max(state_len, width if r in p_rows else 0))
                ask = [list(package.prompt.readout_table(self.tokenizer, slots[j][2])[0]) for j in heads]
                body = json.dumps({"ids": sids, "state_len": state_len, "question": question[: len(sids)],
                                   "slot_rows": [slots[j][3] for j in mine], "head_rows": [slots[j][3] for j in heads],
                                   "state_rows": want} | ({"head_ids": ask} if asked and heads else {})).encode()
                req = urllib.request.Request(url + "/v1/d1/slots", body, {"Content-Type": "application/json"})
                with urllib.request.urlopen(req) as resp:
                    out = json.loads(resp.read())
                if mine:
                    at[mine] = bf16(out["slot_hidden"], len(mine), d)
                if heads and asked:
                    got = bf16(out["logits"], sum(map(len, ask)))
                    for j, ids in zip(heads, ask):
                        codes[code_slots.index(j)] = float("-inf")
                        codes[code_slots.index(j), ids], got = got[: len(ids)], got[len(ids):]
                elif heads:
                    codes[[code_slots.index(j) for j in heads]] = bf16(out["logits"], len(heads), vocab)
                st = bf16(out["state_hidden"], want, d)
                state_rows.append(st[:state_len])
                for i, pr in enumerate(p_rows):
                    if pr == r:
                        states[i, : min(width, want)] = st[:width]
            positions = package.pointer.read_logits(at, states, pointer) if pointer is not None else None
            return state_rows, at, package.slots.SlotLogits(codes, positions)

    return EngineRef


def run(ref, golden, out):
    index = json.loads((golden / "requests.json").read_text())["requests"]
    for n, r in enumerate(index):
        request = load_request(golden / "requests" / f"{r['name']}.json")
        ref.records = []
        t0 = time.time()
        answer = ref.system_one(*request)
        write_run(ref, request, answer, out / f"{r['name']}.d1.safetensors")
        print(f"[{n + 1}/{len(index)}] {r['name']} {r['tokens']} tokens {time.time() - t0:.2f} s", flush=True)


CONTINUOUS = ("confidence", "probabilities", "found", "noul")


def decided(answers):
    """Each question's decision: its type's pick (choice, choices, score, number and interval, unit, date, text and
    span, path) and whether `noul` reached 0.5; the probabilities behind them left out."""
    return {q: {k: v for k, v in a.items() if k not in CONTINUOUS} | ({"noul": a["noul"] >= 0.5} if "noul" in a else {})
            for q, a in answers.items()}


def outputs(path):
    with safe_open(path, framework="pt") as f:
        t = {k: f.get_tensor(k) for k in f.keys()}
    offs = t["slot.ids_offsets"].tolist()
    lp = [t["slot.logits"][offs[i]:offs[i + 1]].float() - t["slot.lse"][i].float() for i in range(len(offs) - 1)]
    answers = decided(json.loads(path.with_suffix(".json").read_text())["answers"])
    return (torch.cat(lp) if lp else torch.zeros(0)), t["slot.hidden"].float(), answers


def gate(golden, out):
    index = json.loads((golden / "requests.json").read_text())["requests"]
    sums = {"engine": [0.0, 0.0], "bf16": [0.0, 0.0]}
    count, slots, differ = 0, 0, []
    for r in index:
        name = f"{r['name']}.d1.safetensors"
        f_lp, f_h, f_ans = outputs(golden / "fp32" / name)
        b_lp, b_h, b_ans = outputs(golden / "bf16" / name)
        e_lp, e_h, e_ans = outputs(out / name)
        for key, lp, h in (("engine", e_lp, e_h), ("bf16", b_lp, b_h)):
            sums[key][0] += (lp - f_lp).abs().sum().item()
            sums[key][1] += torch.nn.functional.cosine_similarity(h, f_h, dim=-1).sum().item()
        count += f_lp.numel()
        slots += f_h.shape[0]
        for q in e_ans:
            if e_ans[q] != b_ans[q]:
                differ.append((f"{r['name']} {q}", e_ans[q] != f_ans[q], b_ans[q] != f_ans[q]))
    print(f"{len(index)} requests, {slots} slots, {count} asked log-probabilities")
    for key in ("engine", "bf16"):
        print(f"  {key:6s} vs fp32: mean |dlogp| {sums[key][0] / max(count, 1):.6f}  slot hidden mean cosine "
              f"{sums[key][1] / max(slots, 1):.7f}")
    for name, e_off, b_off in differ:
        print(f"  decision differs from bf16: {name} (engine {'differs from' if e_off else 'equals'} fp32, bf16 "
              f"{'differs from' if b_off else 'equals'} fp32)")
    wrong = [d for d in differ if d[1]]   # a decision apart from bf16 and from fp32
    closer = sums["engine"][0] <= sums["bf16"][0] and sums["engine"][1] >= sums["bf16"][1]
    print(f"decisions apart from bf16: {len(differ)}, of them apart from fp32 too: {len(wrong)}; engine no further "
          f"from fp32 than bf16: {'yes' if closer else 'no'}")
    return 0 if not wrong and closer else 1


def close(a, b, at, out):
    """`a` against `b` (one answer): floats within 1e-4, the rest equal; each value apart is appended to `out`."""
    if isinstance(b, dict) and isinstance(a, dict) and a.keys() == b.keys():
        for k in b:
            close(a[k], b[k], f"{at}.{k}", out)
    elif isinstance(b, float) and isinstance(a, (int, float)):
        if abs(a - b) > 1e-4:
            out.append(f"{at}: engine {a}, d1 {b}")
    elif a != b:
        out.append(f"{at}: engine {a!r}, d1 {b!r}")


def decide(url, golden, out):
    index = json.loads((golden / "requests.json").read_text())["requests"]
    apart = []
    for n, r in enumerate(index):
        body = (golden / "requests" / f"{r['name']}.json").read_bytes()
        req = urllib.request.Request(url + "/v1/decisions", body, {"Content-Type": "application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req) as resp:
            got = json.loads(resp.read())
        (out / f"{r['name']}.decide.json").write_text(json.dumps(got, indent=1, ensure_ascii=False) + "\n")
        want = json.loads((out / f"{r['name']}.d1.json").read_text())
        mine = []
        for q, a in want["answers"].items():
            close(got["answers"].get(q, {}), a, q, mine)
        if "usage" in want and got["usage"]["input_tokens"] != want["usage"]["input_tokens"]:
            mine.append(f"input tokens: engine {got['usage']['input_tokens']}, d1 {want['usage']['input_tokens']}")
        apart += [f"{r['name']} {m}" for m in mine]
        print(f"[{n + 1}/{len(index)}] {r['name']} {got['usage']['input_tokens']} tokens {time.time() - t0:.2f} s"
              f"{'' if not mine else f'  {len(mine)} apart'}", flush=True)
    for m in apart:
        print(f"  {m}")
    print(f"{len(index)} requests: {'every answer equal to d1' if not apart else f'{len(apart)} values apart'}")
    return 0 if not apart else 1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("run")
    q.add_argument("url")
    q.add_argument("snapshot", type=Path)
    q.add_argument("golden", type=Path)
    q.add_argument("out", type=Path)
    q.add_argument("--asked", action="store_true", help="the head at each code slot's readout ids only")
    q = sub.add_parser("gate")
    q.add_argument("golden", type=Path)
    q.add_argument("out", type=Path)
    q = sub.add_parser("decide")
    q.add_argument("url")
    q.add_argument("golden", type=Path)
    q.add_argument("out", type=Path)
    args = p.parse_args()
    if args.command == "gate":
        sys.exit(gate(args.golden, args.out))
    if args.command == "decide":
        sys.exit(decide(args.url.rstrip("/"), args.golden, args.out))
    torch.set_num_threads(8)
    with torch.inference_mode():
        run(engine_reader(d1_package(model_of(args.snapshot)), args.url.rstrip("/"), args.asked)(args.snapshot,
                                                                                              torch.bfloat16),
            args.golden, args.out)


if __name__ == "__main__":
    main()
