#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""drop_looping: loops of every period are caught at exactly three spans, text and near-loops are kept."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loops import drop_looping  # noqa: E402

rng = np.random.default_rng(0)


def text(n):
    return list(rng.integers(1000, 100000, size=n))


def loop(p, n_tokens):
    block = text(p)
    return (block * (n_tokens // p + 1))[:n_tokens]


def test_random_text_kept():
    assert not drop_looping(text(2048))


def test_period_64_three_times():
    head = text(100)
    assert drop_looping(head + loop(64, 192) + text(50))
    assert not drop_looping(head + loop(64, 191) + text(50))


def test_short_period():
    # a 10-token loop: three 64-token spans back to back = 192 periodic tokens
    assert drop_looping(text(30) + loop(10, 192))
    assert not drop_looping(text(30) + loop(10, 191))


def test_long_period():
    # a 300-token paragraph repeated: the span comes back at +300 and +600, so 2 * 300 + 64 tokens
    assert drop_looping(text(20) + loop(300, 664))
    assert not drop_looping(text(20) + loop(300, 663))


def test_empty_and_short():
    assert not drop_looping([])
    assert not drop_looping(text(100))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
