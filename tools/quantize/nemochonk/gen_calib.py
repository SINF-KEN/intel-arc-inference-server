#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""The calibration data of the gated-delta int4 sidecar: Mistral 5 Nano's own answers in its own chat format.

    gen_calib.py build    --src ~/nemochonk/calib/src --snapshot <checkpoint> --code-root <dir> --out <dir>
    gen_calib.py generate --out <dir> [--url http://127.0.0.1:8000] [--inflight 256]
    gen_calib.py finalize --src ~/nemochonk/calib/src --out <dir> --snapshot <checkpoint>

build: 1,024 prompts by share (plus spares for refills), each rendered through mistral-common's tekken tokenizer
from the checkpoint (tekken.json), with the tool list where the source row has one. A multi-turn row is cut before
one of its assistant turns; the oldest turns, then the longest contents, then the tool descriptions are shortened
until the prompt is at most PROMPT_MAX tokens. The reasoning share alternates reasoning_effort low / high; the
other shares leave it unset (the model's default, high), as a client that does not set it gets.

generate: each prompt's token ids go to the server's /v1/completions (the ids are the prompt, so the server applies
no template of its own) at temperature 1.0, top_p 1.0, min_p 0.005, max_tokens = SAMPLE_MAX - prompt length, with
return_token_ids. The sample is prompt ids + the answer's ids as the server returned them (with </s> appended when
the answer stopped on it and the server left it out). An empty answer or a loop (loops.drop_looping) is dropped.

finalize: per share the first valid samples up to its quota, spares refill drops; 64 held out across the shares
(at least 16 with tool use); writes calib_960.jsonl, heldout_64.jsonl and manifest.json.
"""

import argparse
import asyncio
import glob
import json
import os
import random
import string
import time

PROMPT_MAX = 1500
SAMPLE_MAX = 2048
N_TOTAL = 1024
N_HELDOUT = 64
SHARES = {"agentic_coding": 461, "reasoning": 205, "chat": 154, "multilingual": 102, "long_input": 102}
SPARE = 1.2
GEN = {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}


def load_tokenizer(snapshot):
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    return MistralTokenizer.from_file(os.path.join(snapshot, "tekken.json"))


def rows(src, name):
    with open(os.path.join(src, name + ".jsonl")) as fh:
        return [json.loads(ln) for ln in fh]


def flatten(content):
    """A message content as plain text: text parts joined, tool-result objects as their output."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        out = content.get("output", content)
        if isinstance(out, dict):
            out = out.get("value", out.get("text", out))
        return out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)
    if isinstance(content, list):
        return "\n".join(flatten(c.get("text", c) if isinstance(c, dict) and c.get("type") == "text" else c)
                         for c in content)
    return str(content)


def compact_schema(s, n):
    if isinstance(s, dict):
        out = {}
        for k, v in s.items():
            if k in ("$schema", "additionalProperties"):
                continue
            if k == "description" and isinstance(v, str):
                out[k] = v[:n]
            else:
                out[k] = compact_schema(v, n)
        return out
    if isinstance(s, list):
        return [compact_schema(x, n) for x in s]
    return s


def norm_tools(tools, desc_chars, param_chars):
    """OpenAI function tools; opencode's {id, description, inputSchema.jsonSchema} rows are converted."""
    out = []
    for t in tools or []:
        if "function" in t:
            f = t["function"]
            name, desc, params = f["name"], f.get("description") or "", f.get("parameters") or {}
        else:
            name, desc = t["id"], t.get("description") or ""
            params = (t.get("inputSchema") or {}).get("jsonSchema") or {}
        if name == "invalid":
            continue
        out.append({"type": "function", "function": {"name": name, "description": desc[:desc_chars],
                                                      "parameters": compact_schema(params, param_chars)}})
    return out


def norm_messages(msgs, rng):
    """OpenAI messages: flat text, mistral's 9-character tool-call ids, reasoning dropped."""
    ids = {}
    out = []

    def new_id(old):
        if old not in ids:
            ids[old] = "".join(rng.choice(string.ascii_letters + string.digits) for _ in range(9))
        return ids[old]
    for m in msgs:
        role = m["role"]
        if role == "system":
            text = flatten(m.get("content"))
            if text.strip():
                out.append({"role": "system", "content": text})
        elif role == "user":
            out.append({"role": "user", "content": flatten(m.get("content"))})
        elif role == "assistant":
            calls = []
            for c in m.get("tool_calls") or []:
                f = c["function"]
                args = f["arguments"] if isinstance(f["arguments"], str) else json.dumps(f["arguments"])
                calls.append({"id": new_id(c.get("id") or str(len(ids))), "type": "function",
                              "function": {"name": f["name"], "arguments": args}})
            a = {"role": "assistant", "content": flatten(m.get("content")) or None}
            if calls:
                a["tool_calls"] = calls
            out.append(a)
        elif role == "tool":
            c = m.get("content")
            old = m.get("tool_call_id")
            if old is None and isinstance(c, list) and c and isinstance(c[0], dict):
                old = c[0].get("toolCallId")
            if old not in ids:  # a result whose call we do not have
                return None
            out.append({"role": "tool", "tool_call_id": ids[old], "content": flatten(c)})
    return out


def render(tok, messages, tools, effort):
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    kw = {"reasoning_effort": effort} if effort else {}
    if tools:
        kw["tools"] = tools
    return tok.encode_chat_completion(ChatCompletionRequest.from_openai(messages=messages, **kw)).tokens


def fit(tok, messages, raw_tools, effort):
    """Shorten until the rendered prompt is at most PROMPT_MAX tokens: oldest turns, longest content, tools."""
    msgs = [dict(m) for m in messages]
    for m in msgs:
        if isinstance(m.get("content"), str):
            m["content"] = m["content"][:6000]
    desc, param = 600, 160
    for _ in range(60):
        tools = norm_tools(raw_tools, desc, param) if raw_tools else None
        ids = render(tok, msgs, tools, effort)
        if len(ids) <= PROMPT_MAX:
            return msgs, tools, ids
        sys_n = 1 if msgs[0]["role"] == "system" else 0
        users = [i for i, m in enumerate(msgs) if m["role"] == "user" and i > sys_n]
        tool_len = len(json.dumps(tools)) if tools else 0
        longest = max(range(len(msgs)), key=lambda i: len(msgs[i].get("content") or ""))
        long_len = len(msgs[longest].get("content") or "")
        if users and len(msgs) - sys_n > 6:
            msgs = msgs[:sys_n] + msgs[users[0]:]
        elif tool_len > 2 * long_len and desc > 60:
            desc, param = desc // 2, param // 2
        elif long_len > 200:
            c = msgs[longest]["content"]
            msgs[longest]["content"] = c[:len(c) // 2] + ("\n[...]" if msgs[longest]["role"] != "system" else "")
        elif desc > 20:
            desc, param = desc // 2, param // 2
        else:
            return None
    return None


def cut_points(msgs, rng, multi):
    """Assistant positions to cut before; a multi-turn row gives one at random, a single-turn row its last."""
    pos = [i for i, m in enumerate(msgs) if m["role"] == "assistant" and i > 0
           and msgs[i - 1]["role"] in ("user", "tool")]
    if not pos:
        return []
    return [rng.choice(pos)] if multi else [pos[-1]]


def cut_text(tok, text, n):
    t = tok.instruct_tokenizer.tokenizer
    ids = t.encode(text, bos=False, eos=False)
    return t.decode(ids[:n]), len(ids)


def build(args):
    rng = random.Random(1)
    tok = load_tokenizer(args.snapshot)
    prompts = []

    def add(share, source, messages, raw_tools, effort, multi=True):
        msgs = norm_messages(messages, rng)
        if not msgs:
            return False
        for k in cut_points(msgs, rng, multi):
            head = msgs[:k]
            if not any(m["role"] == "user" for m in head):
                return False
            try:
                got = fit(tok, head, raw_tools, effort)
            except Exception:
                return False
            if got is None:
                return False
            m, tools, ids = got
            prompts.append({"share": share, "source": source, "messages": m, "tools": tools,
                            "reasoning_effort": effort, "prompt_ids": ids, "has_tools": bool(tools)})
            return True
        return False

    def fill(share, n, pool, source_of, effort_of=lambda i: None):
        rng.shuffle(pool)
        got = 0
        for r in pool:
            if got >= n:
                break
            if add(share, source_of(r), r["messages"], r.get("tools") or None, effort_of(got)):
                got += 1
        return got

    # agentic coding: multi-turn opencode and tool-calling rows (tool lists kept), competitive programming
    quota = {s: int(round(q * SPARE)) for s, q in SHARES.items()}
    q = quota["agentic_coding"]
    n_cp = fill("agentic_coding", q // 10, rows(args.src, "comp_prog"), lambda r: "comp_prog:" + r["_file"])
    n_ag = fill("agentic_coding", (q - n_cp) * 2 // 5, rows(args.src, "agentic"), lambda r: "agentic:" + r["_file"])
    fill("agentic_coding", q - n_cp - n_ag, rows(args.src, "opencode"), lambda r: "opencode:" + r["_file"])
    # reasoning: math and science, effort low / high alternating
    q = quota["reasoning"]
    eff = lambda i: "low" if i % 2 == 0 else "high"  # noqa: E731
    n_m = fill("reasoning", q // 2, rows(args.src, "math"), lambda r: "math:" + r["_file"], eff)
    fill("reasoning", q - n_m, rows(args.src, "science"), lambda r: "science:" + r["_file"], eff)
    # chat and instruction following
    q = quota["chat"]
    ch = rows(args.src, "chat")
    n_c = fill("chat", q * 2 // 3, [r for r in ch if "chat" in r["_file"]], lambda r: "chat:" + r["_file"])
    fill("chat", q - n_c, [r for r in ch if "instruction" in r["_file"]], lambda r: "chat:" + r["_file"])
    # multilingual: zh / ja / ko first (the cjk ground), then the rest
    q = quota["multilingual"]
    ml = [dict(r, _lang=r.get("language") or (r.get("metadata") or {}).get("language"), _set="multi_v1")
          for r in rows(args.src, "multi_v1")]
    ml += [dict(r, _lang=(r.get("metadata") or {}).get("language"), _set="multi_v2") for r in rows(args.src, "multi_v2")]
    left = q
    for lang, n in (("zh", q * 3 // 10), ("ja", q * 2 // 10), ("ko", q * 2 // 10)):
        got = fill("multilingual", n, [r for r in ml if r["_lang"] == lang], lambda r: f"{r['_set']}:{r['_file']}")
        left -= got
    fill("multilingual", left, [r for r in ml if r["_lang"] not in ("zh", "ja", "ko")],
         lambda r: f"{r['_set']}:{r['_file']}")
    # long inputs: regulation text and source files, cut to fill the prompt
    q = quota["long_input"]
    body = PROMPT_MAX - 80
    asks = ["Summarize the obligations this regulation text sets out, section by section.",
            "List every defined term in this text and explain each in one sentence.",
            "What does this text require of a regulated party? Answer as a checklist."]
    legal = [r for r in rows(args.src, "legal") if len(r["text"]) > 12000]
    rng.shuffle(legal)
    n_l = 0
    for r in legal[: q // 2]:
        text, _ = cut_text(tok, r["text"], body)
        msgs = [{"role": "user", "content": rng.choice(asks) + "\n\n" + text}]
        ids = render(tok, msgs, None, None)
        if len(ids) <= PROMPT_MAX:
            prompts.append({"share": "long_input", "source": "legal:" + r["_file"], "messages": msgs, "tools": None,
                            "reasoning_effort": None, "prompt_ids": ids, "has_tools": False})
            n_l += 1
    files = [f for f in glob.glob(os.path.join(args.code_root, "**", "*.py"), recursive=True)
             if os.path.getsize(f) > 16000]
    rng.shuffle(files)
    code_asks = ["Explain what this file does, then point out any bugs or risky spots.",
                 "Review this code as a senior engineer: what would you change and why?",
                 "Write unit tests for the main functions in this file."]
    for f in files[: q - n_l]:
        text, _ = cut_text(tok, open(f, errors="replace").read(), body)
        rel = os.path.relpath(f, args.code_root)
        msgs = [{"role": "user", "content": f"{rng.choice(code_asks)}\n\n`{rel}`:\n```python\n{text}\n```"}]
        ids = render(tok, msgs, None, None)
        if len(ids) <= PROMPT_MAX:
            prompts.append({"share": "long_input", "source": "code:vllm-fork/" + rel, "messages": msgs,
                            "tools": None, "reasoning_effort": None, "prompt_ids": ids, "has_tools": False})
    for i, p in enumerate(prompts):
        p["id"] = i
        assert len(p["prompt_ids"]) <= PROMPT_MAX
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "prompts.jsonl"), "w") as fh:
        for p in prompts:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    from collections import Counter
    print("prompts", len(prompts), dict(Counter(p["share"] for p in prompts)),
          "with tools", sum(p["has_tools"] for p in prompts),
          "mean prompt", sum(len(p["prompt_ids"]) for p in prompts) // len(prompts))


async def generate_async(args):
    import aiohttp
    prompts = [json.loads(ln) for ln in open(os.path.join(args.out, "prompts.jsonl"))]
    path = os.path.join(args.out, "answers.jsonl")
    done = set()
    if os.path.exists(path):
        done = {json.loads(ln)["id"] for ln in open(path)}
    todo = [p for p in prompts if p["id"] not in done]
    sem = asyncio.Semaphore(args.inflight)
    out = open(path, "a")
    t0 = time.time()
    n = [0, 0]  # answers, answer tokens

    async def one(session, p):
        body = {"model": "nano", "prompt": p["prompt_ids"], "max_tokens": SAMPLE_MAX - len(p["prompt_ids"]),
                "return_token_ids": True, **GEN}
        async with sem:
            for attempt in range(3):
                try:
                    async with session.post(args.url + "/v1/completions", json=body) as r:
                        j = await r.json()
                    ch = j["choices"][0]
                    break
                except Exception as e:
                    if attempt == 2:
                        print("failed", p["id"], e, flush=True)
                        return
                    await asyncio.sleep(5)
        rec = {"id": p["id"], "token_ids": ch.get("token_ids"), "finish_reason": ch.get("finish_reason"),
               "text": ch.get("text"), "prompt_token_ids": ch.get("prompt_token_ids")}
        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        out.flush()
        n[0] += 1
        n[1] += len(rec["token_ids"] or [])
        if n[0] % 50 == 0:
            dt = time.time() - t0
            print(f"{n[0]}/{len(todo)} answers, {n[1]} tokens, {dt:.0f} s, {n[1] / dt:.0f} tok/s", flush=True)

    timeout = aiohttp.ClientTimeout(total=3600)
    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=0)) as session:
        await asyncio.gather(*(one(session, p) for p in todo))
    out.close()
    print(f"done {n[0]} answers in {time.time() - t0:.0f} s", flush=True)


def finalize(args):
    import importlib.metadata
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from loops import drop_looping
    tok = load_tokenizer(args.snapshot)
    eos = tok.instruct_tokenizer.tokenizer.eos_id
    prompts = {p["id"]: p for p in (json.loads(ln) for ln in open(os.path.join(args.out, "prompts.jsonl")))}
    answers = {a["id"]: a for a in (json.loads(ln) for ln in open(os.path.join(args.out, "answers.jsonl")))}
    dropped = {"empty": 0, "looping": 0, "missing": 0, "prompt_mismatch": 0}
    valid = {s: [] for s in SHARES}
    for i in sorted(prompts):
        p = prompts[i]
        a = answers.get(i)
        if a is None or a["token_ids"] is None:
            dropped["missing"] += 1
            continue
        if a.get("prompt_token_ids") is not None and a["prompt_token_ids"] != p["prompt_ids"]:
            dropped["prompt_mismatch"] += 1
            continue
        out = list(a["token_ids"])
        if a["finish_reason"] == "stop" and (not out or out[-1] != eos):
            out.append(eos)
        body = [t for t in out if t != eos]
        if not body:
            dropped["empty"] += 1
            continue
        if drop_looping(out):
            dropped["looping"] += 1
            continue
        ids = p["prompt_ids"] + out
        assert len(ids) <= SAMPLE_MAX, (i, len(ids))
        valid[p["share"]].append({"id": i, "share": p["share"], "source": p["source"], "ids": ids,
                                  "prompt_len": len(p["prompt_ids"]), "finish_reason": a["finish_reason"],
                                  "answer_has_tool_call": tok.instruct_tokenizer.tokenizer.get_special_token(
                                      "[TOOL_CALLS]") in out})
    rng = random.Random(2)
    chosen = {}
    for s, q in SHARES.items():
        assert len(valid[s]) >= q, f"share {s}: {len(valid[s])} valid of {q} needed"
        chosen[s] = valid[s][:q]
    # held out: per share in proportion, tool-using prompts first in the coding share (at least 16)
    held = []
    per = {s: round(N_HELDOUT * q / N_TOTAL) for s, q in SHARES.items()}
    per["agentic_coding"] += N_HELDOUT - sum(per.values())
    for s, k in per.items():
        pool = list(chosen[s])
        rng.shuffle(pool)
        if s == "agentic_coding":
            pool.sort(key=lambda x: not prompts[x["id"]]["has_tools"])
        held += pool[:k]
    held_ids = {h["id"] for h in held}
    assert len(held) == N_HELDOUT and sum(prompts[h["id"]]["has_tools"] for h in held) >= 16
    calib = [x for s in SHARES for x in chosen[s] if x["id"] not in held_ids]
    assert len(calib) == N_TOTAL - N_HELDOUT
    with open(os.path.join(args.out, "calib_960.jsonl"), "w") as fh:
        for x in calib:
            fh.write(json.dumps(x) + "\n")
    with open(os.path.join(args.out, "heldout_64.jsonl"), "w") as fh:
        for x in held:
            p = prompts[x["id"]]
            fh.write(json.dumps(dict(x, messages=p["messages"], tools=p["tools"],
                                     reasoning_effort=p["reasoning_effort"]), ensure_ascii=False) + "\n")
    lens = [len(x["ids"]) for s in SHARES for x in chosen[s]]
    src = json.load(open(os.path.join(args.src, "sources.json")))
    from collections import Counter
    manifest = {
        "model": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        "snapshot": os.path.basename(args.snapshot.rstrip("/")),
        "mistral_common": importlib.metadata.version("mistral_common"),
        "tokenizer": "tekken.json of the snapshot, InstructTokenizerV15",
        "datasets": src,
        "code_files": "source files (> 16 kB) of the serving fork's vllm tree, Apache-2.0, cut to the prompt budget",
        "left_out": {"opencode-session, opencode-session-int8": "too few requests (5-10 distinct)",
                     "opencode-session-2, A4, golden sets": "held out, never used"},
        "generation": dict(GEN, max_tokens="2048 - prompt length", endpoint="/v1/completions on the prompt ids",
                           server="vllm fork, served name nano, MTP 3, FP8 KV cache default",
                           ids="prompt ids + the answer's token_ids as the server returned them; </s> appended "
                               "when the answer stopped on it and token_ids left it out",
                           reasoning_effort="reasoning share alternates low / high; other shares unset "
                                            "(model default high)"),
        "prompt_max": PROMPT_MAX, "sample_max": SAMPLE_MAX,
        "loop_filter": "loops.drop_looping(span=64, repeats=3)",
        "shares": SHARES,
        "sources_per_share": {s: dict(Counter(x["source"].split(":")[0] for x in chosen[s])) for s in SHARES},
        "prompts_built": len(prompts), "answers": len(answers),
        "valid_per_share": {s: len(v) for s, v in valid.items()},
        "dropped": dropped,
        "calib": len(calib), "heldout": len(held),
        "heldout_per_share": dict(Counter(h["share"] for h in held)),
        "heldout_with_tools": sum(prompts[h["id"]]["has_tools"] for h in held),
        "sample_len": {"mean": sum(lens) / len(lens), "max": max(lens), "min": min(lens)},
        "answers_with_tool_call": sum(x["answer_has_tool_call"] for s in SHARES for x in chosen[s]),
        "finish_length": sum(x["finish_reason"] == "length" for s in SHARES for x in chosen[s]),
    }
    if os.path.exists(os.path.join(args.out, "gen_time.json")):
        manifest["generation"]["wall"] = json.load(open(os.path.join(args.out, "gen_time.json")))
    with open(os.path.join(args.out, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1, ensure_ascii=False)
    print(json.dumps({k: manifest[k] for k in ("valid_per_share", "dropped", "heldout_per_share",
                                                "heldout_with_tools", "sample_len", "answers_with_tool_call",
                                                "finish_length")}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "generate", "finalize"])
    ap.add_argument("--src")
    ap.add_argument("--snapshot")
    ap.add_argument("--code-root")
    ap.add_argument("--out", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--inflight", type=int, default=256)
    args = ap.parse_args()
    if args.cmd == "build":
        build(args)
    elif args.cmd == "generate":
        t0 = time.time()
        asyncio.run(generate_async(args))
        with open(os.path.join(args.out, "gen_time.json"), "w") as fh:
            json.dump({"seconds": round(time.time() - t0), "inflight": args.inflight}, fh)
    else:
        finalize(args)


if __name__ == "__main__":
    main()
