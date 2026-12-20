#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""The loop filter of the calibration answers: an answer that repeats one span of `span` tokens `repeats` times in
a row is dropped.

A loop of period p repeats its p-token block. For p >= span the 64-token span at i comes back at i + p and i + 2p
with the whole block between equal, so the test is ids[j] == ids[j + p] over (repeats - 1) * p + span - p
positions. For p < span the same span is three back-to-back 64-token copies of a p-periodic run, so the run of
ids[j] == ids[j + p] must cover repeats * span - p positions. One rule covers both: the window is
(repeats - 1) * max(p, span) + span tokens long and p-periodic.
"""

import numpy as np


def drop_looping(ids, span=64, repeats=3):
    """True when `ids` holds a window of (repeats - 1) * max(p, span) + span tokens that is p-periodic, for any
    period p: the same `span`-token span `repeats` times in a row."""
    a = np.asarray(ids, dtype=np.int64)
    n = a.size
    for p in range(1, n):
        need = (repeats - 1) * max(p, span) + span - p  # equal pairs ids[j] == ids[j + p] in a row
        if need > n - p:
            break
        eq = np.concatenate(([0], (a[:-p] == a[p:]).astype(np.int8), [0]))
        edges = np.flatnonzero(np.diff(eq))  # run starts and ends of equal pairs
        if edges.size and int((edges[1::2] - edges[0::2]).max()) >= need:
            return True
    return False
