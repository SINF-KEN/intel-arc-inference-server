#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""Stage `eval` of tools/quantize/quantize_nemochonk.sh: the sidecar against the release, both served by the fork.

    eval_served.py dequant <sidecar dir> <release snapshot> <out snapshot>
        A release-format checkpoint for the fork with every packed linear replaced by its dequantised weight rotated
        back, W = ((q - 8) * scale) R^T in bf16 (R = R^T: blocks of the symmetric H_128); every other tensor, file
        name and index entry the release's (the shards that hold no packed linear are linked, not copied).
    eval_served.py collect <server url> <heldout_64.jsonl> <out dir> [--top 100]
        From a running server (tools/quantize/quantize_nemochonk.sh serves with --max-logprobs 100): each held-out
        sample's prompt logprobs, the top `--top` at every position (logprobs.jsonl), and for each sample with tools
        the greedy answer to its prompt (ids[:prompt_len], up to 2048 in all) with its tool calls parsed
        (tools.jsonl: the text with special tokens, each call's name and arguments, parseable and schema-valid).
    eval_served.py compare <baseline dir> <quantised dir> [<heldout_64.jsonl>]
        KL(release || sidecar) of the next-token distribution at every position of the 64 samples, from the top-100
        lists: sum over the release's top 100 of p (log p - log q), q of a token outside the sidecar's top 100 taken
        as its 100th probability (an upper bound: the KL is a lower estimate), plus the two tails' mass term. Mean and
        99th percentile, top-1 agreement, the tool calls (parseable and schema-valid, of all greedy answers with
        tools) on both sides; with the held-out file, the same split by position and into prompt and answer tokens.
        Writes stage4.json beside the quantised dir and prints one line each. The noise floor is the release
        collected twice (`collect --logprobs-only` into a second dir, compared like a sidecar); a diagnostic
        checkpoint leaves linears as released with `dequant --skip w_decay,w_beta`.
"""
import argparse
import json
import math
import os
import re
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def unpack(qweight, scales):
    """auto_gptq int4 sym: qweight int32 [K/8, N], scales fp16 [K/64, N] -> W' [N, K] fp32."""
    import torch
    K8, N = qweight.shape
    shifts = torch.arange(0, 32, 4, dtype=torch.int32, device=qweight.device)
    codes = (qweight.unsqueeze(1) >> shifts.view(1, 8, 1)) & 0xF          # [K/8, 8, N]
    codes = codes.reshape(K8 * 8, N).float() - 8.0
    s = scales.float().repeat_interleave(codes.shape[0] // scales.shape[0], 0)
    return (codes * s).t().contiguous()


def dequant(sidecar: str, snapshot: str, out: str, skip: tuple = ()) -> None:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    import model as M
    with safe_open(os.path.join(sidecar, "sidecar.safetensors"), "pt") as f:
        sc = {n: f.get_tensor(n) for n in f.keys()}
    linears = sorted({n.rsplit(".", 1)[0] for n in sc if n.rsplit(".", 2)[1] not in skip})
    os.makedirs(out, exist_ok=True)
    src = M.Source(snapshot)
    by_file = {}
    for ln in linears:
        by_file.setdefault(src.map[ln + ".weight"], []).append(ln)
    for fn in os.listdir(snapshot):
        p = os.path.join(out, fn)
        if fn in by_file or os.path.lexists(p):
            continue
        os.symlink(os.path.realpath(os.path.join(snapshot, fn)), p)
    for fn, lns in by_file.items():
        h = src.handles[fn]
        t = {n: h.get_tensor(n) for n in h.keys()}
        for ln in lns:
            Wr = unpack(sc[ln + ".qweight"].cuda(), sc[ln + ".scales"].cuda())
            W = M.rot_last(Wr, M.rotation(Wr.shape[1]).cuda()).to(torch.bfloat16).cpu()
            assert W.shape == t[ln + ".weight"].shape, ln
            t[ln + ".weight"] = W
        save_file(t, os.path.join(out, fn + ".tmp"), metadata=h.metadata())
        os.replace(os.path.join(out, fn + ".tmp"), os.path.join(out, fn))
        print(f"dequant: {fn}: {len(lns)} linears replaced", flush=True)
        del t


def post(url: str, body: dict) -> dict:
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=3600))


CALL = re.compile(r"\[TOOL_CALLS\]\s*([^\[\s]+)\s*(?:\[CALL_ID\]\s*[^\[]*?)?\[ARGS\]")


def parse_calls(text: str, tools: list) -> list[dict]:
    """Mistral tool calls: `[TOOL_CALLS]name[CALL_ID]id[ARGS]{json}`, repeated; each checked against its tool."""
    import jsonschema
    specs = {t["function"]["name"]: t["function"].get("parameters", {}) for t in tools}
    out = []
    for m in CALL.finditer(text):
        rest = text[m.end():]
        rec = {"name": m[1], "parseable": False, "schema_valid": False}
        try:
            args, _ = json.JSONDecoder().raw_decode(rest.lstrip())
            rec["parseable"] = isinstance(args, dict)
            rec["arguments"] = args
        except ValueError:
            rec["raw"] = rest[:200]
        if rec["parseable"] and m[1] in specs:
            try:
                jsonschema.validate(rec["arguments"], specs[m[1]])
                rec["schema_valid"] = True
            except jsonschema.ValidationError as e:
                rec["error"] = e.message[:200]
        out.append(rec)
    return out


def collect(url: str, heldout: str, out: str, top: int, tools: bool = True) -> None:
    os.makedirs(out, exist_ok=True)
    rows = [json.loads(ln) for ln in open(heldout)]
    with open(os.path.join(out, "logprobs.jsonl"), "w") as f:
        for r in rows:
            j = post(url + "/v1/completions", {"model": "nano", "prompt": r["ids"], "max_tokens": 1, "temperature": 0,
                                               "prompt_logprobs": top})
            pl = j["choices"][0]["prompt_logprobs"]
            lp = [None if e is None else {k: v["logprob"] for k, v in e.items()} for e in pl]
            f.write(json.dumps({"id": r["id"], "n": len(r["ids"]), "logprobs": lp}) + "\n")
            f.flush()
    print(f"collect: prompt logprobs of {len(rows)} samples -> {out}", flush=True)
    if not tools:
        return
    with open(os.path.join(out, "tools.jsonl"), "w") as f:
        n = 0
        for r in rows:
            if not r.get("tools"):
                continue
            ids = r["ids"][: r["prompt_len"]]
            j = post(url + "/v1/completions", {"model": "nano", "prompt": ids, "temperature": 0,
                                               "max_tokens": 2048 - len(ids), "skip_special_tokens": False})
            text = j["choices"][0]["text"]
            f.write(json.dumps({"id": r["id"], "text": text, "finish": j["choices"][0]["finish_reason"],
                                "calls": parse_calls(text, r["tools"])}, ensure_ascii=False) + "\n")
            n += 1
    print(f"collect: {n} greedy answers with tools -> {out}", flush=True)


def kl_pos(p: dict, q: dict) -> float:
    q_floor = min(q.values())
    pb = {k: math.exp(v) for k, v in p.items()}
    kl = sum(pb[k] * (p[k] - q.get(k, q_floor)) for k in p)
    tp = max(0.0, 1.0 - sum(pb.values()))
    tq = max(1e-12, 1.0 - sum(math.exp(q.get(k, q_floor)) for k in p))
    if tp > 0:
        kl += tp * math.log(tp / tq)
    return max(kl, 0.0)


def tool_stats(path: str) -> dict:
    rows = [json.loads(ln) for ln in open(path)]
    calls = [c for r in rows for c in r["calls"]]
    return {"answers": len(rows), "answers_with_calls": sum(1 for r in rows if r["calls"]), "calls": len(calls),
            "parseable": sum(c["parseable"] for c in calls), "schema_valid": sum(c["schema_valid"] for c in calls),
            "answers_all_valid": sum(1 for r in rows if r["calls"] and all(c["schema_valid"] for c in r["calls"]))}


EDGES = (1, 256, 512, 1024, 1536, 2049)


def summary(v: list) -> dict:
    ks = sorted(k for k, _ in v)
    return {"positions": len(v), "kl_mean": sum(ks) / len(ks), "kl_p99": ks[int(0.99 * (len(ks) - 1))],
            "kl_max": ks[-1], "top1_agreement": sum(t for _, t in v) / len(v)}


def compare(base: str, quant: str, heldout: str | None = None) -> dict:
    """KL / top-1 over every position, and split by position and (with heldout_64.jsonl's prompt_len) into the
    prompt's tokens and the answer's: on text the model did not write its distribution is flat, top-1 flips between
    near-equal candidates and the top-100 estimate inflates KL, so the answer's tokens are the served measure."""
    load = lambda d: {r["id"]: r for r in map(json.loads, open(os.path.join(d, "logprobs.jsonl")))}
    B, Q = load(base), load(quant)
    plen = {r["id"]: r["prompt_len"] for r in map(json.loads, open(heldout))} if heldout else {}
    groups = {}
    for i, rb in B.items():
        for t, (p, q) in enumerate(zip(rb["logprobs"], Q[i]["logprobs"])):
            if not p or not q:
                continue
            v = (kl_pos(p, q), int(max(p, key=p.get) == max(q, key=q.get)))
            keys = ["all", next(f"pos {EDGES[j]}-{EDGES[j + 1] - 1}" for j in range(5) if t < EDGES[j + 1])]
            if i in plen:
                keys.append("prompt" if t < plen[i] else "answer")
            for k in keys:
                groups.setdefault(k, []).append(v)
    tools = lambda d: tool_stats(os.path.join(d, "tools.jsonl")) if os.path.isfile(os.path.join(d, "tools.jsonl")) else None
    res = {**summary(groups["all"]), "samples": len(B),
           "split": {k: summary(v) for k, v in groups.items() if k != "all"},
           "tools_release": tools(base), "tools_sidecar": tools(quant),
           "kl_note": "from the top-100 lists; a token outside the sidecar's top 100 gets its 100th probability"}
    with open(os.path.join(quant, "stage4.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(f"KL mean {res['kl_mean']:.5f}  p99 {res['kl_p99']:.4f}  max {res['kl_max']:.3f}  top-1 "
          f"{100 * res['top1_agreement']:.2f} % over {res['positions']} positions of {len(B)} samples")
    order = [f"pos {EDGES[j]}-{EDGES[j + 1] - 1}" for j in range(5)] + ["prompt", "answer"]
    for k, v in ((k, res["split"][k]) for k in order if k in res["split"]):
        print(f"  {k:>14}: {v['positions']:>7} positions, KL mean {v['kl_mean']:.4f}, p99 {v['kl_p99']:.3f}, "
              f"top-1 {100 * v['top1_agreement']:.2f} %")
    for side in ("release", "sidecar"):
        t = res["tools_" + side]
        if t is None:
            continue
        print(f"tool calls, {side}: {t['schema_valid']}/{t['calls']} schema-valid, {t['parseable']} parseable, in "
              f"{t['answers_with_calls']}/{t['answers']} answers with calls ({t['answers_all_valid']} all valid)")
    if res["tools_release"] and res["tools_sidecar"]:
        with open(os.path.join(quant, "README-evaluation.md"), "w") as f:
            f.write(readme_section(res))
    return res


def readme_section(r: dict) -> str:
    tr, ts = r["tools_release"], r["tools_sidecar"]
    row = lambda t: (f"{t['schema_valid']} / {t['calls']} schema-valid ({t['parseable']} parseable), "
                     f"{t['answers_with_calls']} of {t['answers']} answers call a tool")
    return f"""## Evaluation

The release served by the makers' vLLM fork, against the same server with the gated-delta linears replaced by this
sidecar dequantised and rotated back (W' R^T, bf16), on 64 held-out samples of the calibration mix (the model's own
answers, never seen by AutoRound), {r['positions']} next-token positions:

| metric | value |
|---|---|
| KL(release \\|\\| sidecar), mean | {r['kl_mean']:.4f} |
| KL, 99th percentile | {r['kl_p99']:.3f} |
| top-1 agreement | {100 * r['top1_agreement']:.2f} % |
| tool calls, release (greedy, {tr['answers']} prompts with tools) | {row(tr)} |
| tool calls, with the sidecar | {row(ts)} |

KL from the top-100 log-probabilities at every position (a token outside the sidecar's top 100 gets its 100th
probability). Tool calls parsed from `[TOOL_CALLS]name[ARGS]{{json}}` and validated against each tool's JSON schema.
Both sides run the same server and differ only in these linears, so this measures their int4 rounding alone (on
the H100 used, the fork runs the release's other FP8 / MXFP4 linears with unquantised activations).
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("dequant", "collect", "compare"))
    ap.add_argument("args", nargs="+")
    ap.add_argument("--top", type=int, default=100)
    ap.add_argument("--logprobs-only", action="store_true", help="collect: no greedy tool answers")
    ap.add_argument("--skip", help="dequant: linears left as released (e.g. w_decay,w_beta)")
    a = ap.parse_args()
    if a.mode == "dequant":
        dequant(*a.args[:3], skip=tuple(a.skip.split(",")) if a.skip else ())
    elif a.mode == "collect":
        collect(a.args[0], a.args[1], a.args[2], a.top, not a.logprobs_only)
    else:
        compare(*a.args[:3])


if __name__ == "__main__":
    main()
