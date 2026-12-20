#!/usr/bin/env python3
"""Writes the Messages API golden requests of tests/golden/messages (anthropic_test reads them).

The bodies are shaped as Claude Code and opencode send them, from the public Messages API docs: a tool loop with
parallel tool_use blocks, tool_result blocks (one an error), thinking blocks echoed back with their signatures, an
image, display "omitted". The signatures are real: HMAC-SHA256 under the fixed test key below, in the format of
src/server/thinking_sign.h, so the test also checks that the server signs the same bytes.

  python3 tools/serve/messages_golden.py tests/golden/messages
"""
import base64, hashlib, hmac, json, struct, sys, os
out = sys.argv[1]
KEY = bytes(range(32))
FP = "golden-model"

def sign(ids, text):
    ids_b = b"".join(struct.pack("<I", i) for i in ids)
    ids_h = hashlib.sha256(ids_b).digest()
    text_h = hashlib.sha256(text.encode()).digest()[:16]
    fp = FP.encode()
    m = struct.pack("<I", len(fp)) + fp + b"\x01" + ids_h + text_h
    mac = hmac.new(KEY, m, hashlib.sha256).digest()
    return base64.b64encode(b"\x01" + ids_h + text_h + mac).decode()

PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="

read_tool = {"name": "Read", "description": "Reads a file from the local filesystem. The file_path parameter must be an absolute path.",
  "input_schema": {"type": "object", "properties": {"file_path": {"type": "string", "description": "The absolute path to the file to read"},
    "offset": {"type": "number", "description": "The line number to start reading from"},
    "limit": {"type": "number", "description": "The number of lines to read"}},
    "required": ["file_path"], "additionalProperties": False, "$schema": "http://json-schema.org/draft-07/schema#"}}
bash_tool = {"name": "Bash", "description": "Executes a given bash command and returns its output.",
  "input_schema": {"type": "object", "properties": {"command": {"type": "string", "description": "The command to execute"},
    "timeout": {"type": "number", "description": "Optional timeout in milliseconds (max 600000)"},
    "description": {"type": "string", "description": "Clear, concise description of what this command does in 5-10 words"}},
    "required": ["command"], "additionalProperties": False, "$schema": "http://json-schema.org/draft-07/schema#"},
  "cache_control": {"type": "ephemeral"}}
edit_tool = {"name": "Edit", "description": "Performs exact string replacements in files.",
  "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}, "old_string": {"type": "string"},
    "new_string": {"type": "string"}, "replace_all": {"type": "boolean", "default": False}},
    "required": ["file_path", "old_string", "new_string"], "additionalProperties": False,
    "$schema": "http://json-schema.org/draft-07/schema#"}}

A_IDS, A_TEXT = [9001, 9002, 9003, 9004, 198], "I should read both files at once."
B_IDS, B_TEXT = [9101, 9102, 9103, 9104, 9105, 198], "f is not declared, and the CMake file is missing. Let me look for it."
C_IDS, C_TEXT = [9201, 9202, 9203, 198], "The rename touches two call sites."

cases = []

claude_code = {
  "model": "claude-sonnet-4-5-20250929",
  "max_tokens": 32000,
  "messages": [
    {"role": "user", "content": [
      {"type": "text", "text": "<system-reminder>\nAs you answer the user's questions, you can use the following context:\n# claudeMd\nUse two-space indents.\n</system-reminder>"},
      {"type": "text", "text": "Why does the build fail? Check main.cc and the CMake file."}]},
    {"role": "assistant", "content": [
      {"type": "thinking", "thinking": A_TEXT, "signature": sign(A_IDS, A_TEXT)},
      {"type": "text", "text": "I'll read both files."},
      {"type": "tool_use", "id": "toolu_01AaaaaaaaaaaaaaaaaaaaaA", "name": "Read", "input": {"file_path": "/workspace/project/main.cc"}},
      {"type": "tool_use", "id": "toolu_01BbbbbbbbbbbbbbbbbbbbbB", "name": "Read", "input": {"file_path": "/workspace/project/CMakeLists.txt"}}]},
    {"role": "user", "content": [
      {"type": "tool_result", "tool_use_id": "toolu_01AaaaaaaaaaaaaaaaaaaaaA", "content": "     1\tint main() { return f(); }\n"},
      {"type": "tool_result", "tool_use_id": "toolu_01BbbbbbbbbbbbbbbbbbbbbB",
       "content": [{"type": "text", "text": "<tool_use_error>File does not exist.</tool_use_error>"}], "is_error": True}]},
    {"role": "assistant", "content": [
      {"type": "thinking", "thinking": B_TEXT, "signature": sign(B_IDS, B_TEXT)},
      {"type": "tool_use", "id": "toolu_01CcccccccccccccccccccccC", "name": "Bash", "input": {"command": "ls", "description": "List files in the project"}}]},
    {"role": "user", "content": [
      {"type": "tool_result", "tool_use_id": "toolu_01CcccccccccccccccccccccC", "content": "build.sh\nmain.cc\n",
       "cache_control": {"type": "ephemeral"}}]}],
  "temperature": 1,
  "system": [
    {"type": "text", "text": "You are Claude Code, Anthropic's official CLI for Claude.", "cache_control": {"type": "ephemeral"}},
    {"type": "text", "text": "You are an interactive CLI tool that helps users with software engineering tasks.\n\n<env>\nWorking directory: /workspace/project\nPlatform: linux\n</env>",
     "cache_control": {"type": "ephemeral"}}],
  "tools": [read_tool, bash_tool],
  "tool_choice": {"type": "auto"},
  "metadata": {"user_id": "user_2f1c_account__session_8d0e"},
  "thinking": {"type": "enabled", "budget_tokens": 31999},
  "stream": True,
}
cases.append({
  "name": "claude_code_tool_loop",
  "store": [{"ids": A_IDS, "text": A_TEXT, "signature": sign(A_IDS, A_TEXT)}],
  "output": {
    "deltas": [
      {"kind": "reasoning", "text": "build.sh exists, so the project builds with a script. "},
      {"kind": "reasoning", "text": "I'll read it and look for f."},
      {"kind": "content", "text": "Let me read build.sh and search for f.", "reasoning_ids": [7001, 7002, 7003, 7004]},
      {"kind": "call", "id": "call_00000000000000000000a001", "name": "Read", "arguments": {"file_path": "/workspace/project/build.sh"}},
      {"kind": "call", "id": "call_00000000000000000000a002", "name": "Bash", "arguments": {"command": "grep -rn 'int f' .", "description": "Search for the definition of f"}}],
    "finish_reason": "tool_calls", "stop_sequence": "",
    "out_ids": [7001, 7002, 7003, 7004, 151668, 271, 7005],
    "usage": {"prompt_tokens": 1204, "cached_tokens": 1024, "completion_tokens": 61}},
})
with open(os.path.join(out, "claude_code_tool_loop.request.json"), "w") as f:
    json.dump(claude_code, f, indent=2); f.write("\n")

FOREIGN = base64.b64encode(b"\x12" + hashlib.sha256(b"another service").digest() * 3).decode()
opencode = {
  "model": "claude-sonnet-4-5",
  "max_tokens": 32000,
  "temperature": 0,
  "system": [{"type": "text", "text": "You are opencode, an interactive CLI tool that helps users with software engineering tasks.",
              "cache_control": {"type": "ephemeral"}}],
  "messages": [
    {"role": "user", "content": [
      {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": PNG}},
      {"type": "text", "text": "What does this screenshot show?"}]},
    {"role": "assistant", "content": [
      {"type": "thinking", "thinking": "A login form with two fields.", "signature": FOREIGN},
      {"type": "text", "text": "It shows a login form."}]},
    {"role": "user", "content": [{"type": "text", "text": "Which field is empty?", "cache_control": {"type": "ephemeral"}}]}],
  "tools": [{"name": "read", "description": "Read a file from the local filesystem.",
             "input_schema": {"type": "object", "properties": {"filePath": {"type": "string", "description": "The path to the file to read"},
               "offset": {"type": "number", "description": "The line number to start reading from (0-based)"}},
               "required": ["filePath"], "additionalProperties": False, "$schema": "http://json-schema.org/draft-07/schema#"}}],
  "tool_choice": {"type": "auto"},
  "stream": True,
}
cases.append({
  "name": "opencode_image",
  "store": [],
  "output": {
    "deltas": [{"kind": "content", "text": "The password field is empty."}],
    "finish_reason": "stop", "stop_sequence": "",
    "out_ids": [8001, 8002, 8003],
    "usage": {"prompt_tokens": 412, "cached_tokens": 0, "completion_tokens": 7}},
})
with open(os.path.join(out, "opencode_image.request.json"), "w") as f:
    json.dump(opencode, f, indent=2); f.write("\n")

omitted = {
  "model": "claude-opus-4-6",
  "max_tokens": 16000,
  "stop_sequences": ["</done>"],
  "thinking": {"type": "adaptive", "display": "omitted"},
  "system": "You are a careful coding assistant.",
  "messages": [
    {"role": "user", "content": "Rename foo to bar in util.py."},
    {"role": "assistant", "content": [
      {"type": "thinking", "thinking": "", "signature": sign(C_IDS, C_TEXT)},
      {"type": "tool_use", "id": "toolu_01DdddddddddddddddddddddD", "name": "Edit",
       "input": {"file_path": "/srv/app/util.py", "old_string": "foo", "new_string": "bar", "replace_all": True}}]},
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_01DdddddddddddddddddddddD",
                                  "content": [{"type": "text", "text": "The file /srv/app/util.py has been updated."}]}]}],
  "tools": [edit_tool],
  "tool_choice": {"type": "any"},
  "top_k": 20,
  "stream": False,
}
cases.append({
  "name": "thinking_omitted",
  "store": [{"ids": C_IDS, "text": C_TEXT, "signature": sign(C_IDS, C_TEXT)}],
  "output": {
    "deltas": [
      {"kind": "reasoning", "text": "Both call sites are renamed."},
      {"kind": "content", "text": "Renamed foo to bar in util.py.", "reasoning_ids": [7101, 7102]}],
    "finish_reason": "stop", "stop_sequence": "</done>",
    "out_ids": [7101, 7102, 151668, 7103],
    "usage": {"prompt_tokens": 380, "cached_tokens": 352, "completion_tokens": 12}},
})
with open(os.path.join(out, "thinking_omitted.request.json"), "w") as f:
    json.dump(omitted, f, indent=2); f.write("\n")

with open(os.path.join(out, "cases.json"), "w") as f:
    json.dump({"fingerprint": FP, "key_hex": KEY.hex(), "cases": cases}, f, indent=2); f.write("\n")
