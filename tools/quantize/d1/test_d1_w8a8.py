#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""The d1 W8A8 quant script on a tiny d1 (tools/oracle/d1_make_tiny.py), CPU:

- the calibration set: d1's packing, every row seqlen long, deterministic in the seed;
- model.py's D1Calib = d1_ref's D1Text.forward, bitwise (fp32 and bf16), on right-padded packed rows;
- R_K: model.rotate is int8_sim's rotation (the engine's signs, blocks and order) bit for bit, and the folded
  model (W R_K, x R_K) gives the original outputs up to rounding (fp32 tight; bf16 no further from fp32 than a
  small multiple of the original's own bf16 error);
- AutoRound with a few iterations: the file round-trips, its int8 x scale is the tuned layers' fake-quantised
  weight, its header carries the calibration hash, and every int8 lies within 1 of a direct rounding of W R_K at
  the file's scales (`check`).

    tools/quantize/quantize_d1.sh test      (the d1 venv, AutoRound pinned beside it, from the engine tree)
"""
import os
import sys

import pytest
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import d1_w8a8 as Q  # noqa: E402
import model as M  # noqa: E402
from calib import CalibData  # noqa: E402

from tools.oracle import int8_sim as S  # noqa: E402
from tools.oracle.d1_make_tiny import make_tiny  # noqa: E402

ref = M.ref


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    torch.set_num_threads(8)
    path = tmp_path_factory.mktemp("d1")
    make_tiny(path)
    try:
        package = ref.d1_package(ref.model_of(path))
    except (SystemExit, OSError) as e:
        pytest.skip(f"the pinned d1 package is not available: {e}")
    return path, package


def batch(data, rows):
    """Rows of the calibration set as one right-padded batch."""
    s = list(data)
    return {k: torch.cat([s[r][k] for r in rows]) for k in s[0]}


def test_calibration_set(tiny):
    path, package = tiny
    r = ref.reader(package)(path, torch.float32)
    data = CalibData(r, nsamples=6, seqlen=512, seed=7)
    for (ids, question, state_len), sample in zip(data.samples, data):
        n = len(ids)
        assert n <= 512 and sample["input_ids"].shape == (1, 512)
        assert int(sample["attention_mask"].sum()) == n and not sample["attention_mask"][0, n:].any()
        assert question.count(-1) == state_len and question[:state_len] == [-1] * state_len
        assert 1 <= max(question) <= r.set_size
        assert (sample["question"][0, n:] == -1).all() and int(sample["state"]) == state_len
    assert data.sha256() == CalibData(r, nsamples=6, seqlen=512, seed=7).sha256()
    assert data.sha256() != CalibData(r, nsamples=6, seqlen=512, seed=8).sha256()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_model_is_d1_ref(tiny, dtype):
    path, package = tiny
    r = ref.reader(package)(path, dtype)
    data = CalibData(r, nsamples=3, seqlen=400, seed=3)
    b = batch(data, [0, 1, 2])
    want = r.text.forward(b["input_ids"], b["attention_mask"], b["state"], b["question"])
    m = M.build(r.text)
    got = m(**b)
    assert got.dtype == want.dtype and torch.equal(got, want), (got.float() - want.float()).abs().max()


def test_rotation_is_the_engines():
    for K in (64, 96, 1024, 2048, 7680):
        x = torch.randn(3, K)
        Kq = M.padded_k(K)
        want = S._rot(F.pad(x, (0, Kq - K)), S.int8_signs(Kq))
        assert torch.equal(M.rotate(x, K), want), K
    w = torch.randn(5, 7680, dtype=torch.float64)
    wr = M.rotate(w, 7680)
    assert wr.shape == (5, 8192)
    back = S.fwht_blocks(wr) * (1.0 / 32.0) * S.int8_signs(8192).double()   # R^T = blockdiag(H) D / 32
    assert torch.allclose(back[:, :7680], w, atol=1e-12) and back[:, 7680:].abs().max() < 1e-12


def test_rotation_preserves_outputs(tiny):
    path, package = tiny
    out = {}
    for dtype in (torch.float32, torch.bfloat16):
        r = ref.reader(package)(path, dtype)
        b = batch(CalibData(r, nsamples=2, seqlen=600, seed=5), [0, 1])
        m = M.build(r.text)
        plain = m(**b).float()
        M.fold(m)
        assert all(lin.in_features % 1024 == 0 for lin in m.linears().values())
        out[dtype] = plain, m(**b).float()
    exact, folded = out[torch.float32]
    mask = b["attention_mask"].bool()
    scale = exact[mask].abs().max()
    assert (folded - exact)[mask].abs().max() <= 1e-4 * scale
    plain16, folded16 = out[torch.bfloat16]
    own = (plain16 - exact)[mask].abs().max()
    assert (folded16 - exact)[mask].abs().max() <= 4 * own, ((folded16 - exact)[mask].abs().max(), own)


def test_autoround_file(tiny, tmp_path):
    pytest.importorskip("auto_round")
    path, _ = tiny
    out = tmp_path / "out"
    file, model, lins, data = Q.run(path, out, iters=4, nsamples=4, seqlen=512, batch_size=2, seed=1,
                                    device="cpu", threads=8)
    header, tensors = Q.read_file(file)
    assert header["format"] == Q.FORMAT and header["version"] == Q.VERSION
    assert header["rotation"]["block"] == 1024 and header["calibration"]["sha256"] == data.sha256()
    assert header["autoround"]["version"] and not header["autoround"]["smoke_test_only"]
    assert set(tensors) == set(lins)
    for name, (q, ws) in tensors.items():
        meta = header["tensors"][name]
        lin = lins[name]
        n = meta["N"]
        assert q.dtype == torch.int8 and q.shape == (meta["Np"], meta["Kq"]) and meta["Np"] % 1024 == 0
        assert not q[n:].any() and torch.equal(ws[n:], torch.ones(meta["Np"] - n))
        w = lin.weight.detach().float()
        if meta["fuse"] == "interleave16":
            w = Q.interleave16(w)
        assert torch.allclose(q[:n].float() * ws[:n, None], w, rtol=1e-6, atol=0), name
    again = tmp_path / "again.safetensors"
    Q.write_file(again, tensors, header)
    assert again.read_bytes() == file.read_bytes()
    assert Q.check(path, file)
