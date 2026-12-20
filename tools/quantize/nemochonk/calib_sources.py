#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""Fetch the rows the calibration prompts are drawn from: NVIDIA's Nemotron post-training sets at their newest
revision, read in part.

    calib_sources.py --out ~/nemochonk/calib/src

The jsonl files are several GB each, so each is read as a few byte ranges at seeded random offsets (the partial
first and last line of a range dropped); a parquet file is downloaded whole (one shard). Each source writes
<out>/<name>.jsonl (the rows as stored) and <out>/sources.json records repo, revision, licence tags and files.
"""

import argparse
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor

import requests
from huggingface_hub import HfApi, hf_hub_download, hf_hub_url
from huggingface_hub.utils import build_hf_headers

MB = 1 << 20
# name -> (repo, [(file, ranges, bytes per range)])
JSONL = {
    "opencode": ("nvidia/Nemotron-SFT-OpenCode-v1",
                 [(f"{d}/data.jsonl", 3, 4 * MB) for d in
                  ("general", "agent_skills", "bash_only_tool", "question_tool")]),
    "agentic": ("nvidia/Nemotron-SFT-Agentic-v2",
                [("data/tool_calling.jsonl", 4, 4 * MB), ("data/interactive_agent.jsonl", 3, 4 * MB)]),
    "comp_prog": ("nvidia/Nemotron-SFT-Competitive-Programming-v2",
                  [("data/competitive_programming_python_00.jsonl", 3, 2 * MB),
                   ("data/competitive_programming_cpp_00.jsonl", 3, 2 * MB)]),
    "science": ("nvidia/Nemotron-SFT-Science-v2",
                [("rqa.jsonl", 3, 2 * MB), ("syn_mcq.jsonl", 3, 2 * MB), ("so.jsonl", 2, 2 * MB)]),
    "chat": ("nvidia/Nemotron-SFT-Instruction-Following-Chat-v3",
             [("data/chat.jsonl", 4, 2 * MB), ("data/instruction_following.jsonl", 3, 2 * MB)]),
    "multi_v1": ("nvidia/Nemotron-SFT-Multilingual-v1",
                 [(f"data/super-v3_{k}_{lang}_translated{'_postedit' if k == 'stem' else ''}_final.jsonl", 1, 2 * MB)
                  for lang in ("zh", "ja", "de", "es", "fr", "it") for k in ("code", "math", "stem")]),
    "multi_v2": ("nvidia/Nemotron-SFT-Multilingual-v2",
                 [(f"ultra-v3_{k}_{lang}_translated{'_postedit' if k == 'stem' else ''}_final.jsonl", 1, 2 * MB)
                  for lang in ("ko", "ja", "hi", "pt") for k in ("code", "math", "stem")]),
}
PARQUET = {
    "math": ("nvidia/Nemotron-SFT-Math-v4", ["data/train-00000-of-00012.parquet"]),
    "legal": ("nvidia/Nemotron-Pretraining-Legal-v1", ["Nemotron-Pretraining-Legal-eCFR/part_000000.parquet"]),
}


def read_range(url, size, start, nbytes, headers):
    h = dict(headers, Range=f"bytes={start}-{min(size, start + nbytes) - 1}")
    r = requests.get(url, headers=h, timeout=300)
    r.raise_for_status()
    lines = r.content.split(b"\n")
    lines = lines[1:-1] if start > 0 else lines[:-1]  # partial first / last line
    rows = []
    for ln in lines:
        try:
            rows.append(json.loads(ln))
        except ValueError:
            pass
    return rows


def fetch(name, repo, files, rng, headers, api):
    info = api.dataset_info(repo, files_metadata=True)
    sizes = {s.rfilename: s.size for s in info.siblings}
    rows = []
    if name in JSONL:
        jobs = []
        for f, n, nb in files:
            url = hf_hub_url(repo, f, repo_type="dataset", revision=info.sha)
            for _ in range(n):
                jobs.append((f, url, sizes[f], rng.randrange(0, max(1, sizes[f] - nb)), nb))
        with ThreadPoolExecutor(16) as ex:
            for (f, *_), got in zip(jobs, ex.map(lambda j: read_range(j[1], j[2], j[3], j[4], headers), jobs)):
                rows += [dict(r, _file=f) for r in got]
    else:
        import pyarrow.parquet as pq
        for f in files:
            p = hf_hub_download(repo, f, repo_type="dataset", revision=info.sha)
            rows += [dict(r, _file=f) for r in pq.read_table(p).slice(0, 20000).to_pylist()]
    return info, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    api = HfApi()
    headers = build_hf_headers()
    rng = random.Random(args.seed)
    record = {}
    for name, (repo, files) in list(JSONL.items()) + list(PARQUET.items()):
        info, rows = fetch(name, repo, files, rng, headers, api)
        with open(os.path.join(args.out, f"{name}.jsonl"), "w") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
        record[name] = {"repo": repo, "revision": info.sha,
                        "license": [t[8:] for t in info.tags if t.startswith("license:")],
                        "files": [f if isinstance(f, str) else f[0] for f in files], "rows_read": len(rows)}
        print(name, repo, info.sha[:12], len(rows), "rows", flush=True)
    with open(os.path.join(args.out, "sources.json"), "w") as fh:
        json.dump(record, fh, indent=1)


if __name__ == "__main__":
    main()
