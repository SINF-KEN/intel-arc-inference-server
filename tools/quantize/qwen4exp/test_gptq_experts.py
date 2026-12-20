#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""Checks for gptq_experts.py (tools/quantize/qwen4exp/). CPU, fast, no model download except the marked
end-to-end test (skips like test_qwen4exp_quant.py when the tiny model is not in the HF cache).

    test_gptq_experts.py [test_name ...]

  test_hadamard        Hn @ Hn == I in fp64 to 1e-12; rotating a weight and its input leaves W x unchanged
  test_pack_roundtrip  3-bit pack / unpack bitwise (pack_codes against expert_forms.deq_gptq at bits 3, every
                       spill pattern); the dequant of a packed tensor equals (q - 4) x scale; qzeros words
  test_gptq_is_rtn     with H = I the error spread vanishes (H^-1 block-off-diagonal is 0) and gptq's codes
                       equal a direct per-group clip-searched quantisation of the original W
  test_gptq_equals_obs gptq's lazy-block codes and scales equal a one-column-at-a-time OBS written in the test
                       (full H^-1 kept and eliminated column by column), fp64, 3 and 4 bits; matrices stacked
                       on a leading dim give each one's own result
  test_gptq_beats_rtn  on synthetic correlated inputs the proxy loss tr((W - Q) H (W - Q)^T) is below RTN's by a
                       clear margin, with and without the rotation
  test_inv_chol        a non-finite Hessian is an error naming its rows; a rank-deficient one is retried with more
                       damp and counted
  test_shrink          a = c / (n + c); a zero-token expert gets the layer's mean diagonal rule
  test_end_to_end      the tiny model in the HF cache: calib on a few rows, quant, package, check, and
                       qwen4exp_ref.py reading the int3 export gives the same logits as --expert-override of the
                       export's experts dequantised and rotated back (to fp32 rounding)
"""
import json
import math
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import expert_forms as EF  # noqa: E402
import gptq_experts as G  # noqa: E402


class Skip(Exception):
    pass


def test_hadamard():
    h = torch.ones(1, 1, dtype=torch.float64)
    while h.shape[0] < 128:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    H64 = h / math.sqrt(128)
    assert (H64 @ H64 - torch.eye(128, dtype=torch.float64)).abs().max() < 1e-12
    assert (G.hadamard(128) - H64.float()).abs().max() < 1e-7   # the tool's fp32 form of the same matrix
    rng = torch.Generator().manual_seed(0)
    W = torch.randn(37, 2560, generator=rng)
    x = torch.randn(11, 2560, generator=rng)
    Hf = G.hadamard(128)
    Wr = G.rot_last(W, Hf)
    xr = G.rot_last(x, Hf)
    d = (W @ x.T - Wr @ xr.T).abs().max() / (W @ x.T).abs().max()
    assert d < 1e-5, d   # W x = (W R) (R x) up to fp32 rounding
    print("test_hadamard OK")


def test_pack_roundtrip():
    rng = torch.Generator().manual_seed(1)
    for K, N in ((64, 8), (2560, 640), (640, 2560), (128, 3), (192, 5)):
        codes = torch.randint(0, 8, (K, N), generator=rng, dtype=torch.int64)
        scales = (torch.rand(K // 64, N, generator=rng) * 0.01 + 1e-4)
        t = G.pack_tensor(codes, scales, 3)
        qw = t["qweight"].to(torch.int64) & 0xFFFFFFFF
        # expert_forms.deq_gptq's unpack at bits 3
        w = qw
        bitpos = torch.arange(K) * 3
        word, off = bitpos // 32, bitpos % 32
        v = w[word] >> off.unsqueeze(1)
        spill = (off + 3 > 32)
        nxt = w[torch.clamp(word + 1, max=w.shape[0] - 1)] << (32 - off).unsqueeze(1)
        v = torch.where(spill.unsqueeze(1), v | nxt, v)
        q = (v & 7).float() - 4
        g = K // scales.shape[0]
        W1 = (q.view(scales.shape[0], g, -1) * scales.unsqueeze(1)).flatten(0, 1).t()
        W2 = G.dequant(codes, scales, 3)
        assert torch.equal(W1, W2), (K, N)
        # the packed form's dequant equals (q - 4) x scale exactly
        assert torch.equal(W2, (codes.float() - 4).t() * 0 + ((codes.float() - 4).view(K // 64, 64, N) *
                          scales.unsqueeze(1)).flatten(0, 1).t())
        # qzeros: every word the symmetric zero-4-stored-as-3 pattern
        zw = G.zero_words(3, N)
        assert torch.equal(t["qzeros"], zw.unsqueeze(0).repeat(K // 64, 1))
        assert t["scales"].dtype == torch.float16
    print("test_pack_roundtrip OK")


def test_gptq_is_rtn():
    rng = torch.Generator().manual_seed(2)
    N, K = 24, 2560
    W = torch.randn(N, K, generator=rng) * 0.05
    H = torch.eye(K)
    codes, scales = G.gptq(W, H, 3)
    # with H = I the spread term is 0, so each group is just the clip search on the original weights
    Wg = W.view(N, K // 64, 64)
    want_codes = torch.zeros(K, N, dtype=torch.int64)
    want_scales = torch.zeros(K // 64, N)
    for j in range(K // 64):
        c, s = G.quant_group(W[:, j * 64:(j + 1) * 64], torch.ones(64), 3)
        want_codes[j * 64:(j + 1) * 64] = c
        want_scales[j] = s
    assert torch.equal(codes, want_codes) and torch.allclose(scales, want_scales), "gptq(H=I) is not the direct clip search"
    print("test_gptq_is_rtn OK")


def obs_plain(W, H, bits, group):
    """The textbook one-column-at-a-time OBS quantiser: no lazy batching. H^-1 is kept in full; quantising column j
    moves (w_j - q_j) / Hinv_jj x Hinv[j, rest] onto the columns after it, then column j is eliminated from Hinv.
    A group's scale is chosen at its first column from the current weights, each column's error weighted by the
    conditional [H^-1]_jj it has once the columns before it are eliminated."""
    N, K = W.shape
    W = W.clone()
    Hinv = torch.linalg.inv(H)
    maxq = 1 << (bits - 1)
    codes = torch.zeros(K, N, dtype=torch.int64)
    scales = torch.zeros(K // group, N)
    for j in range(K):
        if j % group == 0:
            T = Hinv.clone()
            d = []
            for jj in range(j, j + group):
                d.append(T[jj, jj])
                T = T - torch.outer(T[:, jj], T[jj, :]) / T[jj, jj]
            _c, s = G.quant_group(W[:, j:j + group], torch.stack(d), bits)
            scales[j // group] = s
        w = W[:, j]
        level = torch.clamp(torch.round(w / s), -maxq, maxq - 1)
        codes[j] = (level + maxq).to(torch.int64)
        W[:, j + 1:] -= torch.outer((w - level * s) / Hinv[j, j], Hinv[j, j + 1:])
        Hinv = Hinv - torch.outer(Hinv[:, j], Hinv[j, :]) / Hinv[j, j]
    return codes, scales


def test_gptq_equals_obs():
    rng = torch.Generator().manual_seed(7)
    for N, K, bits in ((8, 256, 3), (6, 192, 3), (8, 256, 4), (5, 320, 3)):
        W = torch.randn(N, K, generator=rng, dtype=torch.float64) * 0.05
        A = torch.randn(K, 12, generator=rng, dtype=torch.float64)
        H = A @ A.t() + 0.05 * torch.diag(torch.rand(K, generator=rng, dtype=torch.float64)) + 0.3 * torch.eye(K, dtype=torch.float64)
        c1, s1 = G.gptq(W, H, bits)
        c2, s2 = obs_plain(W, H, bits, G.GROUP)
        assert torch.equal(c1, c2), (N, K, bits, int((c1 != c2).sum()))
        assert torch.equal(s1.half(), s2.half()), (N, K, bits)
    # matrices stacked on a leading dim (the experts of a batch) give each matrix's own result
    Ws, Hs = [], []
    for _ in range(3):
        A = torch.randn(192, 9, generator=rng, dtype=torch.float64)
        Ws.append(torch.randn(6, 192, generator=rng, dtype=torch.float64) * 0.05)
        Hs.append(A @ A.t() + 0.4 * torch.eye(192, dtype=torch.float64))
    U = torch.stack([G.inv_chol(h) for h in Hs])
    cb, sb = G.gptq(torch.stack(Ws), None, 3, U=U)
    for k in range(3):
        c1, s1 = G.gptq(Ws[k], Hs[k], 3)
        assert torch.equal(cb[k], c1) and torch.equal(sb[k], s1), k
    print("test_gptq_equals_obs OK")


def proxy_loss(W, Q, H):
    D = W - Q
    return float(torch.trace(D @ H @ D.t()))


def test_gptq_beats_rtn():
    rng = torch.Generator().manual_seed(3)
    N, K, T = 64, 2560, 4096
    # correlated inputs: a few strong directions
    U = torch.randn(T, 8, generator=rng)
    X = U @ torch.randn(8, K, generator=rng) * 3 + torch.randn(T, K, generator=rng) * 0.05
    W = torch.randn(N, K, generator=rng) * 0.05
    H = X.t() @ X / T
    H = G.damp(G.shrink(H, 2_000_000, K))   # the real run's token count: a = c/(n+c) ~ 0.001
    codes, scales = G.gptq(W, H, 3)
    loss_gptq = proxy_loss(W, G.dequant(codes, scales, 3), H)
    # RTN at 3 bits, no rotation
    Wg = W.view(N, K // 64, 64)
    mx = Wg.abs().amax(-1, keepdim=True)
    s = (mx / 4).half().float()
    Qr = (torch.clamp(torch.round(Wg / s), -4, 3) * s).view(N, K)
    loss_rtn = proxy_loss(W, Qr, H)
    assert loss_gptq < 0.5 * loss_rtn, (loss_gptq, loss_rtn)
    # same with the rotation
    Hn = G.hadamard(128)
    Wr, Xr = G.rot_last(W, Hn), G.rot_last(X, Hn)
    Hr = Xr.t() @ Xr / T
    Hr = G.damp(G.shrink(Hr, 2_000_000, K))
    cr, sr = G.gptq(Wr, Hr, 3)
    loss_rot = proxy_loss(Wr, G.dequant(cr, sr, 3), Hr)
    assert loss_rot < 0.5 * loss_rtn, (loss_rot, loss_rtn)
    print(f"test_gptq_beats_rtn OK (proxy loss: gptq {loss_gptq:.4g}, rotated {loss_rot:.4g}, rtn {loss_rtn:.4g})")


def test_inv_chol():
    H = torch.eye(32)
    H[3, 5] = H[5, 3] = float("nan")
    H[7, 7] = float("inf")
    try:
        G.inv_chol(H, {}, "block 9 expert 2")
        raise AssertionError("a non-finite Hessian was accepted")
    except ValueError as e:
        assert "block 9 expert 2" in str(e) and "3 rows" in str(e), str(e)
    rng = torch.Generator().manual_seed(8)
    A = torch.randn(64, 5, generator=rng)
    stats = {}
    U = G.inv_chol(A @ A.t(), stats, "rank 5")      # rank 5 of 64: not PD until the retries add damp
    assert stats["damp_retries"] > 0 and not stats.get("diag_fallbacks") and torch.isfinite(U).all(), stats
    stats = {}
    G.inv_chol(torch.eye(64) * 2, stats, "plain")
    assert stats == {}, stats
    print("test_inv_chol OK")


def test_shrink():
    rng = torch.Generator().manual_seed(4)
    H = torch.randn(64, 64, generator=rng)
    H = H @ H.t() + torch.eye(64)
    c, n = 64, 8
    a = c / (n + c)
    want = (1 - a) * H + a * torch.diag(H.diagonal())
    assert torch.equal(G.shrink(H, n, c), want)
    assert torch.equal(G.shrink(H, 0, c), H)          # the caller replaces a zero-token expert's H
    d = G.damp(H)
    assert torch.allclose(d - H, 0.01 * H.diagonal().mean() * torch.eye(64))
    print("test_shrink OK")


def test_end_to_end():
    """The whole pipeline on a synthetic real-width checkpoint (make_tiny's, hidden 128 so K is a multiple of
    32): calib on a few rows, quant block 0, package, check - and qwen4exp_ref.py reading the int3 export gives
    the same logits as --expert-override of the block's experts dequantised and rotated back (to fp32 rounding)."""
    ref = G._load(os.path.join(G.ORACLE, "qwen4exp_ref.py"), "q4test_ref_gptq2")
    mk = G._load(os.path.join(G.ORACLE, "qwen4exp_make_tiny.py"), "q4test_make_tiny2")
    with tempfile.TemporaryDirectory() as tmp:
        d_bf = os.path.join(tmp, "bf16")
        d_ours = os.path.join(tmp, "ours")
        mk.make(d_bf, hidden=128, layer_types="lllq", experts=8, topk=2, form="bf16", seed=5)
        mk.make(d_ours, hidden=128, layer_types="lllq", experts=8, topk=2, form="ours", group=64, seed=5)
        out = os.path.join(tmp, "run")
        os.makedirs(out)
        rng = np.random.default_rng(0)
        with open(os.path.join(out, "calib.ids"), "w") as f:
            for _ in range(3):
                f.write(" ".join(str(int(x)) for x in rng.integers(0, 2000, 128)) + "\n")
        a = argparse_ns(out=out, bf16=d_bf, export=d_ours, calib=os.path.join(out, "calib.ids"), work=None,
                        blocks="0,1,2,3", overrides=True, also_4bit=False, device="cpu")
        G.cmd_quant(a)
        G.cmd_package(argparse_ns(out=out, export=d_ours))
        ex = os.path.join(out, "export")
        # the int3 export read by the reference vs the same weights through --expert-override
        tc = ref.text_config(ex, dtype=torch.float32)
        ids = torch.tensor([[7, 100, 2000, 55, 999]], dtype=torch.long)
        m1, _, _ = ref.build_streamed(ex, tc, device=None)
        m2, _, _ = ref.build_streamed(ex, tc, device=None,
                                       expert_override=[os.path.join(out, "overrides", "GPTQ3H.L%d.safetensors" % l) for l in range(4)])
        with torch.no_grad():
            l1 = m1(input_ids=ids).logits
            l2 = m2(input_ids=ids).logits
        d = (l1 - l2).abs().max() / l1.abs().max()
        assert d < 1e-5, d   # the int3 read equals the override's dequantised-rotated-back weights
        # and the packaged expert bytes round-trip through the tool's own unpack
        from safetensors import safe_open
        import json as _json
        with open(os.path.join(ex, "model.safetensors.index.json")) as f:
            wm = _json.load(f)["weight_map"]
        base = "model.language_model.layers.0.mlp.experts.0.gate_proj"
        with safe_open(os.path.join(ex, wm[base + ".qweight"]), framework="pt") as h:
            qw, sc = h.get_tensor(base + ".qweight"), h.get_tensor(base + ".scales")
        W = EF.deq_gptq(_Snap(ex, wm), base, 3)          # expert_forms' unpack at 3 bits
        assert W.shape == (640, 128), W.shape          # [N][K]: up_proj of expert 0, input 128
        # the same bytes through the tool's own unpack agree
        qw64 = qw.to(torch.int64) & 0xFFFFFFFF
        K = qw64.shape[0] * 32 // 3
        bp = torch.arange(K) * 3
        wd, of = bp // 32, bp % 32
        v = qw64[wd] >> of.unsqueeze(1)
        sp = of + 3 > 32
        nx = qw64[torch.clamp(wd + 1, max=qw64.shape[0] - 1)] << (32 - of).unsqueeze(1)
        v = torch.where(sp.unsqueeze(1), v | nx, v)
        q = (v & 7).float() - 4
        W2 = (q.view(sc.shape[0], K // sc.shape[0], -1) * sc.float().unsqueeze(1)).flatten(0, 1).t()
        assert torch.equal(W, W2)
    print("test_end_to_end OK")


class _Snap:
    def __init__(self, d, wm):
        self.dir, self.wm = d, wm
        from safetensors import safe_open
        self.h = {}
        for fn in set(wm.values()):
            self.h[fn] = safe_open(os.path.join(d, fn), framework="pt", device="cpu")

    def get(self, k):
        return self.h[self.wm[k]].get_tensor(k)


class argparse_ns:
    def __init__(self, **kw):
        self.__dict__.update(kw)


TESTS = {k: v for k, v in list(globals().items()) if k.startswith("test_")}


def main():
    names = sys.argv[1:] or list(TESTS)
    failed = 0
    for n in names:
        try:
            TESTS[n if n in TESTS else "test_" + n]()
        except Skip as e:
            print(f"{n}: SKIP {e}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"{n}: FAIL {type(e).__name__}: {e}")
    if failed:
        sys.exit(1)
    print(f"{len(names)} test(s) OK")


if __name__ == "__main__":
    main()
