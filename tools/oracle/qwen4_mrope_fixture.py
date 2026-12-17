#!/usr/bin/env python3
"""qwen4_mrope_fixture.py - the M-RoPE layout of a few image prompts, from transformers' own code.

Writes tests/server/qwen4_mrope_cases.json for tests/server/images_test.cc: for each case a prompt (ids with the
image pads expanded) and its images' patch grids, the three position ids transformers' Qwen4MoeModel.get_rope_index
gives every token, the rope delta, and the rotary axis Qwen4MoeTextRotaryEmbedding.recomposition_frequencies takes
for each of the 32 frequencies (0 = T, 1 = H, 2 = W). Runs on the CPU in a second:

    python tools/oracle/qwen4_mrope_fixture.py SNAP [out.json]

SNAP: a Qwen4-35B-A3B snapshot directory (its config.json is read; no weights - the model is built on the meta
device). Needs transformers >= 5.26 (the qwen4_moe model) and torch.
"""
import json
import os
import sys

# `tokenize.py` next to this script shadows the stdlib `tokenize` that `inspect` imports (dump.py says more): drop
# this directory from sys.path before importing torch / transformers.
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != _HERE]

import torch  # noqa: E402
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig  # noqa: E402
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeModel, Qwen4MoeTextRotaryEmbedding  # noqa: E402

IMAGE_PAD, VSTART, VEND = 248056, 248053, 248054
MERGE = 2


def prompt(parts):
    """parts: ints (text runs of that many ids) and (t, h, w) patch grids (an image with its vision markers)."""
    ids, grids, kinds = [], [], []
    for p in parts:
        if isinstance(p, int):
            ids += [1000 + (i % 97) for i in range(p)]
            kinds += [0] * p
        else:
            t, h, w = p
            n = t * h * w // (MERGE * MERGE)
            ids += [VSTART] + [IMAGE_PAD] * n + [VEND]
            kinds += [0] + [1] * n + [0]
            grids.append([t, h, w])
    return ids, grids, kinds


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: qwen4_mrope_fixture.py SNAP [out.json]")
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(_HERE, "..", "..", "tests", "server",
                                                             "qwen4_mrope_cases.json")
    config = Qwen4MoeConfig.from_pretrained(sys.argv[1])
    with torch.device("meta"):
        model = Qwen4MoeModel(config)
    cases = {
        "text_only": [7],
        "one_image": [5, (1, 8, 12), 9],
        "tall_image": [3, (1, 30, 4), 4],
        "two_images": [4, (1, 6, 6), 2, (1, 10, 16), 6],
        "image_first": [(1, 4, 4), 3],
        "screenshot": [12, (1, 56, 90), 11],
    }
    rows = []
    for name, parts in cases.items():
        ids, grids, kinds = prompt(parts)
        input_ids = torch.tensor([ids])
        if grids:
            pos, delta = model.get_rope_index(input_ids, torch.tensor([kinds]),
                                              image_grid_thw=torch.tensor(grids))
            pos, delta = pos[:, 0].tolist(), int(delta[0, 0])
        else:
            pos, delta = [list(range(len(ids)))] * 3, 0
        rows.append({"name": name, "ids": ids, "grids": grids, "pos": pos, "delta": delta})
    # recomposition_frequencies' axis per frequency: fill frequency i of axis a with value a, recompose, read back
    rot = Qwen4MoeTextRotaryEmbedding(config.text_config)
    half = rot.inv_freq.shape[0]
    probe = torch.arange(3, dtype=torch.float32).view(3, 1, 1, 1).expand(3, 1, 1, half).clone()
    axes = rot.recomposition_frequencies(probe)[0, 0, :half].to(torch.int64).tolist()
    with open(out, "w") as f:
        json.dump({"merge": MERGE, "half": half, "mrope_section": config.text_config.rope_parameters["mrope_section"],
                   "axes": axes, "cases": rows}, f, separators=(",", ":"))
        f.write("\n")
    print(f"wrote {out}: {len(rows)} cases, {half} frequencies, axes {axes}")


if __name__ == "__main__":
    main()
