#!/usr/bin/env python3
"""Fails on a loop whose whole body is one contract_assert, in the C++ of src/, tests/ and tools/.

GCC 16.2 drops such a check without a word (index for, while and do loops, braced or not, at -O0 too;
tests/common/contract_loop_test.cc pins it), so every for / range-for / template for / while / do loop is held to
the rule: fold the condition into a flag (or std::all_of) and assert once after the loop. A line holding
"contract-loop-lint: kept" (the death test's own example) is exempt.
TODO(gcc17): GCC 16.2 drops a lone contract_assert in a loop body; recheck and drop this lint with the folds.

usage: contract_loop_lint.py <repo root>
"""
import re
import sys
from pathlib import Path

EXEMPT = "contract-loop-lint: kept"


def blank(text):
    """Comments and string / char literals replaced by spaces, newlines kept (so offsets and lines stay)."""
    out = list(text)
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if text.startswith("//", i):
            j = text.find("\n", i)
            j = n if j < 0 else j
        elif text.startswith("/*", i):
            j = text.find("*/", i + 2)
            j = n if j < 0 else j + 2
        elif text.startswith('R"', i) and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
            m = re.match(r'R"([^(\s]*)\(', text[i:])
            if not m:
                i += 1
                continue
            end = ")" + m.group(1) + '"'
            j = text.find(end, i + m.end())
            j = n if j < 0 else j + len(end)
        elif c in "\"'":
            if c == "'" and i > 0 and text[i - 1].isalnum():   # a digit separator (1'000)
                i += 1
                continue
            j = i + 1
            while j < n and text[j] != c and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
            j += 1
        else:
            i += 1
            continue
        for k in range(i, min(j, n)):
            if out[k] != "\n":
                out[k] = " "
        i = j
    return "".join(out)


def close(s, i, o, c):
    """The index of the bracket closing s[i] (an `o`), or -1."""
    d = 0
    for j in range(i, len(s)):
        if s[j] == o:
            d += 1
        elif s[j] == c:
            d -= 1
            if d == 0:
                return j
    return -1


def statement(s, i):
    """The statement starting at s[i] (after whitespace): a braced block's inside, else up to its ';'."""
    while i < len(s) and s[i].isspace():
        i += 1
    if i < len(s) and s[i] == "{":
        j = close(s, i, "{", "}")
        return s[i + 1:j] if j > 0 else ""
    d, j = 0, i
    while j < len(s):
        if s[j] in "([{":
            d += 1
        elif s[j] in ")]}":
            d -= 1
        elif s[j] == ";" and d == 0:
            return s[i:j + 1]
        j += 1
    return s[i:]


def lone_assert(body):
    b = body.strip()
    if not b.startswith("contract_assert"):
        return False
    j = close(b, b.find("("), "(", ")")
    return j > 0 and b[j + 1:].strip() == ";"


def scan(path):
    raw = path.read_text(errors="replace")
    s = blank(raw)
    lines = raw.split("\n")
    found = []
    for m in re.finditer(r"\b(for|while|do)\b", s):
        if m.group(1) == "do":
            body = statement(s, m.end())
        else:
            p = s.find("(", m.end())
            if p < 0 or s[m.end():p].strip():
                continue
            q = close(s, p, "(", ")")
            if q < 0:
                continue
            if m.group(1) == "while" and s[q + 1:].lstrip().startswith(";"):   # a do-while's tail
                continue
            body = statement(s, q + 1)
        if lone_assert(body):
            line = s.count("\n", 0, m.start()) + 1
            if EXEMPT not in "\n".join(lines[line - 1:line + 3]):
                found.append(line)
    return found


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    bad = []
    for top in ("src", "tests", "tools"):
        for path in sorted((root / top).rglob("*")):
            if path.suffix in (".h", ".hpp", ".cc", ".cpp") and path.is_file():
                bad += [f"{path.relative_to(root)}:{line}" for line in scan(path)]
    for b in bad:
        print(f"{b}: a loop whose body is one contract_assert - fold it into a flag and assert after the loop: "
              "GCC 16.2 drops a lone contract_assert in a loop body")
    if bad:
        return 1
    print("contract_loop_lint: no loop with a lone contract_assert body")
    return 0


if __name__ == "__main__":
    sys.exit(main())
