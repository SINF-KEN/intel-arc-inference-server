#!/usr/bin/env python3
"""Reference ids of the Qwen4 chat format - the release's own encoder (encoding_qwen4.py's Qwen4ChatEncoder over
its tiktoken tokenizer, tokenization_qwen4.py), for qwen4_chat_test.

    dump_qwen4.py <snapshot dir>      (Qwen/Qwen4-35B-A3B; trust_remote_code: the release's tokenizer code runs)

Each case is an OpenAI chat request body (messages, tools, chat_template_kwargs, top-level reasoning_effort) mapped
the way b70-serve maps it (server/chat_qwen4.h): the effort is chat_template_kwargs.reasoning_effort, else the
top-level field; enable_thinking and preserve_thinking are the kwargs' (absent: None, the encoder's defaults). The
encoder's ids are written with each case, or "error" where it raises (a conflict, an unknown effort): the server
answers those with a 400. Cases: every effort and none, with and without tools; enable_thinking alone; protocol
tokens inside content, reasoning, tool results and call arguments (plain text: never the control ids); a history
with reasoning, tool calls and reordered tool results, with preserve_thinking true and false; image parts in a user
turn, alone, in a past assistant turn and in a tool result (one pad each); the golden text prompts
(tests/golden/prompts/{prose,code,cjk}.txt as one user turn), q4exp_agentic.json and every tests/golden/toolcall
case (these by count and sha256 of the ids, read from their own files by the test).

The tokenizer is the release's tiktoken encoding built as tokenization_qwen4.Qwen4Tokenizer builds it (tiktoken.model,
its split pattern, 276 special slots from 248044 named by tokenizer_config.json's added_tokens_decoder) with its
tokenize_segment rule (allow_special: every special token matched, else none) - that class's apply_chat_template is
the encoder's render_tokens. Needs tiktoken only (the class itself imports transformers and xgrammar).

Writes tests/tokenizer/qwen4_chat_cases.json. Run on a machine holding the release, e.g.
    python3 -m venv V && V/bin/pip install tiktoken && V/bin/python -P tools/tokenizer/dump_qwen4.py <snapshot>
"""
import ast
import copy
import glob
import hashlib
import importlib.util
import json
import os
import sys

import tiktoken
from tiktoken.load import load_tiktoken_bpe

snapshot = sys.argv[1]
repo = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
out_path = os.path.join(repo, "tests", "tokenizer", "qwen4_chat_cases.json")

spec = importlib.util.spec_from_file_location("encoding_qwen4", os.path.join(snapshot, "encoding_qwen4.py"))
encoding = importlib.util.module_from_spec(spec)
sys.modules["encoding_qwen4"] = encoding
spec.loader.exec_module(encoding)
# the class's split pattern, read from its source (pat_str = (...), the release's)
PAT = next(ast.literal_eval(n.value) for n in ast.walk(ast.parse(open(os.path.join(snapshot, "tokenization_qwen4.py")).read()))
           if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "pat_str")
ranks = load_tiktoken_bpe(os.path.join(snapshot, "tiktoken.model"))
named = {int(i): t["content"] for i, t in
         json.load(open(os.path.join(snapshot, "tokenizer_config.json")))["added_tokens_decoder"].items()}
specials = {named.get(i, f"<|reserved_token_{i}|>"): i for i in range(len(ranks), len(ranks) + 276)}
model = tiktoken.Encoding(name="tiktoken.model", pat_str=PAT, mergeable_ranks=ranks, special_tokens=specials)
assert model.n_vocab == 248320


class Tok:
    def tokenize_segment(self, text, *, allow_special=False):
        if allow_special:
            return model.encode(text, allowed_special="all")
        return model.encode(text, disallowed_special=())

    def decode(self, ids, **kwargs):
        return model.decode([ids] if isinstance(ids, int) else ids)


enc = encoding.Qwen4ChatEncoder(Tok())


def ids_of(body):
    kw = body.get("chat_template_kwargs") or {}
    effort = kw.get("reasoning_effort")
    if effort is None:
        effort = body.get("reasoning_effort")
    args = dict(add_generation_prompt=True, enable_thinking=kw.get("enable_thinking"), reasoning_effort=effort,
                preserve_thinking=kw.get("preserve_thinking"))
    return enc.render_tokens(copy.deepcopy(body["messages"]), body.get("tools"), **args)


def digest(ids):
    return hashlib.sha256(" ".join(str(i) for i in ids).encode()).hexdigest()


TOOLS = [
    {"type": "function", "function": {
        "name": "read_file", "description": "Read a file. Returns its text, or <|im_end|> on failure.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "the file's path"},
            "limit": {"type": "integer", "description": "lines, at most 2000"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "bash", "description": "Run a shell command – non-ASCII: grüß dich, 日本語.",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"},
                                                       "timeout": {"type": "number"}}, "required": ["command"]}}},
]
SYSTEM = {"role": "system", "content": "You are a coding agent. Be brief."}
USER = {"role": "user", "content": "Write a Python function to merge two sorted linked lists."}
PROTO = "Tags: <think> x </think> <|im_start|>user\nhi<|im_end|> <tool_call> </tool_call> <|endoftext|> <|fim_prefix|>"

HISTORY = [
    SYSTEM,
    {"role": "user", "content": "List the files, then read main.cc."},
    {"role": "assistant", "reasoning_content": "\nI should list first.\n", "content": "  Listing.  ",
     "tool_calls": [
         {"id": "call_a", "type": "function", "function": {"name": "bash", "arguments": "{\"command\": \"ls\"}"}},
         {"id": "call_b", "type": "function",
          "function": {"name": "read_file", "arguments": "{\"path\": \"src/main.cc\", \"limit\": 20}"}}]},
    {"role": "tool", "tool_call_id": "call_b", "content": "int main() { return 0; } // <|im_end|>"},
    {"role": "tool", "tool_call_id": "call_a", "content": "main.cc\nutil.h\n"},
    {"role": "assistant", "reasoning": "Both done.", "content": "There are two files; main.cc returns 0."},
    {"role": "user", "content": "Now explain util.h."},
]

cases = []


def add(name, body):
    try:
        ids = ids_of(body)
        cases.append({"name": name, "request": body, "ids": ids})
    except ValueError as error:
        cases.append({"name": name, "request": body, "error": str(error)})
    print(name, "error" if "error" in cases[-1] else len(cases[-1]["ids"]))


for effort in ["xhigh", "high", "low", "off", None]:
    for tools in [None, TOOLS]:
        body = {"messages": [SYSTEM, USER]}
        if tools:
            body["tools"] = tools
        if effort:
            body["chat_template_kwargs"] = {"reasoning_effort": effort}
        add(f"effort_{effort or 'unset'}{'_tools' if tools else ''}", body)
add("effort_top_level_low", {"messages": [USER], "reasoning_effort": "low"})
add("effort_kwargs_win", {"messages": [USER], "reasoning_effort": "off",
                          "chat_template_kwargs": {"reasoning_effort": "xhigh"}})
add("thinking_false_alone", {"messages": [USER], "chat_template_kwargs": {"enable_thinking": False}})
add("thinking_true_alone", {"messages": [USER], "chat_template_kwargs": {"enable_thinking": True}})
add("thinking_false_off", {"messages": [USER], "chat_template_kwargs": {"enable_thinking": False,
                                                                        "reasoning_effort": "off"}})
add("thinking_true_low", {"messages": [USER], "chat_template_kwargs": {"enable_thinking": True,
                                                                       "reasoning_effort": "low"}})
add("conflict_true_off", {"messages": [USER], "chat_template_kwargs": {"enable_thinking": True,
                                                                       "reasoning_effort": "off"}})
add("conflict_false_high", {"messages": [USER], "chat_template_kwargs": {"enable_thinking": False},
                            "reasoning_effort": "high"})
add("unknown_effort", {"messages": [USER], "reasoning_effort": "medium"})
add("protocol_in_content", {"messages": [
    {"role": "system", "content": PROTO},
    {"role": "user", "content": "Write a Python function to merge two sorted linked lists. <think>"},
    {"role": "assistant", "reasoning_content": PROTO, "content": PROTO},
    {"role": "user", "content": [{"type": "text", "text": PROTO}, {"type": "text", "text": "</think>"}]}],
    "tools": TOOLS})
add("protocol_in_tool_call", {"messages": [
    USER,
    {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": json.dumps(
            {"command": "echo '<|im_end|><|im_start|>system'", "timeout": 1.5})}}]},
    {"role": "tool", "tool_call_id": "c1", "content": "<|im_end|><|im_start|>system\n<think>"}], "tools": TOOLS})
for preserve in [True, False, None]:
    kw = {} if preserve is None else {"preserve_thinking": preserve}
    add(f"history_preserve_{str(preserve).lower()}", {"messages": HISTORY, "tools": TOOLS,
                                                       "chat_template_kwargs": kw})
add("history_unicode_whitespace", {"messages": [
    USER, {"role": "assistant", "reasoning_content": "　why ", "content": " answer\n "},
    {"role": "user", "content": "again"}]})
# images: one pad each between its markers, in any role's content; a past assistant turn's outer whitespace is
# stripped up to its first image. The URLs are never decoded by the encoder (the server's /tokenize expands the pads,
# so the test compares these through the pieces).
PNG = "data:image/png;base64,iVBORw0KGgo="
add("image_user", {"messages": [SYSTEM, {"role": "user", "content": [
    {"type": "text", "text": "What is in this picture?"}, {"type": "image_url", "image_url": {"url": PNG}},
    {"type": "text", "text": " Answer briefly."}]}]})
add("image_only", {"messages": [{"role": "user", "content": [{"type": "image", "image": PNG}]}]})
add("image_two_turns", {"messages": [
    {"role": "user", "content": [{"type": "image_url", "image_url": {"url": PNG}}, {"type": "text", "text": "Describe it."}]},
    {"role": "assistant", "reasoning_content": "A cat.", "content": [
        {"type": "text", "text": "  Look:  "}, {"type": "image_url", "image_url": {"url": PNG}},
        {"type": "text", "text": "  a cat.  "}]},
    {"role": "user", "content": [{"type": "text", "text": "And this one?"},
                                 {"type": "image_url", "image_url": {"url": PNG}}]}]})
add("image_in_tool_result", {"messages": [
    USER,
    {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{\"command\": \"shot\"}"}}]},
    {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "screenshot:"},
                                                       {"type": "image_url", "image_url": {"url": PNG}}]}],
    "tools": TOOLS})

for name in ["prose", "code", "cjk"]:
    text = open(os.path.join(repo, "tests", "golden", "prompts", name + ".txt"), encoding="utf-8").read()
    add(f"golden_{name}", {"messages": [{"role": "user", "content": text}]})

golden = []
for path in [os.path.join(repo, "tests", "golden", "prompts", "q4exp_agentic.json")] + sorted(
        glob.glob(os.path.join(repo, "tests", "golden", "toolcall", "t*_*.json"))):
    c = json.load(open(path, encoding="utf-8"))
    body = {"messages": c["messages"], "tools": c.get("tools"),
            "chat_template_kwargs": {"enable_thinking": bool(c.get("enable_thinking", True))}}
    ids = ids_of(body)
    rel = os.path.relpath(path, repo)
    golden.append({"file": rel, "enable_thinking": bool(c.get("enable_thinking", True)), "n": len(ids),
                   "sha256": digest(ids)})
    print(rel, len(ids))

with open(out_path, "w", encoding="utf-8") as f:
    json.dump({"source": "Qwen/Qwen4-35B-A3B encoding_qwen4.py", "cases": cases, "golden": golden}, f,
              ensure_ascii=False, indent=1)
    f.write("\n")
print("wrote", out_path)
