#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""Mistral 5 Nano gated-delta sidecar: the rotation and int4 packing round trip, the gate pair's split, the tiny
model's forward against the fork's functions, the 2048-token limit, the loop filter.

    python3 tools/quantize/nemochonk/test_nemochonk_quant.py

Needs torch (and the fork's vllm for the forward test, skipped without it).
"""
import os
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M  # noqa: E402
import tiny  # noqa: E402
from eval_served import parse_calls, unpack  # noqa: E402
from finalize import public_recipe, split_cols  # noqa: E402
from loops import drop_looping  # noqa: E402


def pack(codes: torch.Tensor) -> torch.Tensor:
    """codes int [K, N] in 0..15 -> auto_gptq qweight int32 [K/8, N], the lowest code in the lowest nibble."""
    c = codes.to(torch.int64).view(-1, 8, codes.shape[1])
    w = sum(c[:, i] << (4 * i) for i in range(8))
    return (w - ((w >> 31) & 1) * (1 << 32)).to(torch.int32)


class Rotation(unittest.TestCase):
    def test_orthonormal_symmetric(self):
        for K in (128, 1536, 3072):
            H = M.rotation(K).double()                               # the 128 block R repeats along K
            self.assertEqual(tuple(H.shape), (128, 128))
            self.assertTrue(torch.allclose(H @ H.T, torch.eye(128, dtype=torch.float64), atol=1e-6))
            self.assertTrue(torch.equal(H, H.T))
            x = torch.randn(3, K, dtype=torch.float64)
            self.assertTrue(torch.allclose(M.rot_last(M.rot_last(x, H), H), x, atol=1e-10))

    def test_round_trip_through_int4(self):
        g = torch.Generator().manual_seed(0)
        N, K = 48, 256
        W = torch.randn(N, K, generator=g)
        R = M.rotation(K)
        Wr = M.rot_last(W, R)                                        # W' = W R, [N, K]
        s = Wr.abs().view(N, K // 64, 64).amax(-1) / 7               # per group of 64 along K
        step = s.half().float().repeat_interleave(64, 1)
        codes = (Wr / step).round().clamp(-8, 7) + 8
        back = unpack(pack(codes.T.contiguous()), s.T.contiguous().half())
        self.assertTrue(torch.equal(back, (codes - 8) * step))       # unpack inverts pack exactly
        self.assertLessEqual(((back - Wr).abs() / step).max().item(), 0.5 + 1e-3)
        W_back = M.rot_last(back, R)                                 # W' R^T (R symmetric)
        self.assertLess(((W_back - W).norm() / W.norm()).item(), 0.12)


class GatePair(unittest.TestCase):
    def test_split_columns(self):
        K, hv, nb = 128, 24, 72
        q = torch.randint(-2**31, 2**31 - 1, (K // 8, hv + nb), dtype=torch.int32)
        s = torch.rand(K // 64, hv + nb).half()
        z = torch.full((K // 64, (hv + nb) // 8), 0x77777777, dtype=torch.int32)
        self.assertTrue(torch.equal(split_cols(q, ".qweight", slice(0, hv)), q[:, :hv]))
        self.assertTrue(torch.equal(split_cols(s, ".scales", slice(hv, None)), s[:, hv:]))
        self.assertEqual(tuple(split_cols(z, ".qzeros", slice(0, hv)).shape), (K // 64, hv // 8))
        self.assertEqual(tuple(split_cols(z, ".qzeros", slice(hv, None)).shape), (K // 64, nb // 8))

    def test_pair_forward_equals_separate(self):
        with tempfile.TemporaryDirectory() as d:
            tiny.make(d)
            cfg, src = M.Cfg.read(d), M.Source(d)
            t = M.block_tensors(src, cfg, M.gdp_blocks(cfg)[0])
            x = torch.randn(1, 40, cfg.dim, generator=torch.Generator().manual_seed(1)).bfloat16()
            quant = M.GDP(cfg, t, torch.bfloat16, keep_gates_bf16=False, rotate=False)
            kept = M.GDP(cfg, t, torch.bfloat16, keep_gates_bf16=True, rotate=False)
            with torch.no_grad():
                self.assertTrue(torch.equal(quant(x), kept(x)))
            lin = lambda m: sorted(n for n, x in m.named_modules() if isinstance(x, torch.nn.Linear))
            self.assertEqual(lin(quant), sorted(["wq", "wk", "wv", "wo_gate", M.GATE_PAIR, "wo"]))
            self.assertEqual(lin(kept), sorted(["wq", "wk", "wv", "wo_gate", "wo"]))


class TinyForward(unittest.TestCase):
    def test_blocks_equal_the_fork(self):
        try:
            import check_forward as C
            fk = C.fork()
        except ImportError as e:
            self.skipTest(f"the fork is not importable: {e}")
        with tempfile.TemporaryDirectory() as d:
            tiny.make(d)
            cfg, src = M.Cfg.read(d), M.Source(d)
            tok = torch.randint(0, cfg.vocab, (120,), generator=torch.Generator().manual_seed(2))
            s = src["tok_embeddings.weight"][tok].bfloat16().repeat(1, cfg.streams)[None]
            for b in range(len(cfg.blocks)):
                t = M.block_tensors(src, cfg, b)
                blk = M.Block(cfg, b, t, torch.bfloat16, rotate=False, act_fp8=True)
                with torch.no_grad():
                    ref, mine = C.fork_block(fk, blk, t, s), blk(s)
                    keep = torch.ones(ref.shape[1], dtype=torch.bool)
                    if isinstance(blk.ffn, M.MoE):
                        # a key tie at the k-th place (tiny.py plants one between experts 3 and 11): the kernel and
                        # this model take the lower id, the fork's CPU torch form may take the other; such a token
                        # is left out, any other token that differs is a failure
                        xs = M.wide_read(s, t["shortcut_moe_reader.read_logit"].float(),
                                         t["shortcut_moe_pre_norm.weight"], cfg.eps)[0]
                        keys = torch.sigmoid(xs.float() @ t["gate.weight"].float().t()) + t["router_biases"].float()
                        top = keys.sort(-1, descending=True).values
                        tie = top[:, cfg.topk - 1] == top[:, cfg.topk]
                        moved = (ref - mine).abs().amax(-1)[0] > 0.5
                        self.assertFalse((moved & ~tie).any(), f"block {b}: a token without a tie routes apart")
                        keep = ~tie
                    ref, mine = ref[:, keep], mine[:, keep]
                    # the delta rule sums in another order than the fork's loop: a few bf16 units, amplified by
                    # the MXFP8 rounding of the MoE input in an ME block
                    rel = ((mine.float() - ref.float()).norm() / ref.float().norm()).item()
                    self.assertLess(rel, 5e-3, f"block {b} ({blk.kind})")
                    s = blk(s)


class RoutedCache(unittest.TestCase):
    def test_cached_routed_half_is_bitwise(self):
        with tempfile.TemporaryDirectory() as d:
            tiny.make(d)
            cfg, src = M.Cfg.read(d), M.Source(d)
            b = next(i for i, x in enumerate(cfg.blocks) if x[1] == "E")
            t = M.block_tensors(src, cfg, b)
            blk = M.Block(cfg, b, t, torch.bfloat16, rotate=False)
            s = torch.randn(3, 50, cfg.streams * cfg.dim, generator=torch.Generator().manual_seed(4)).bfloat16()
            with torch.no_grad():
                xs = M.wide_read(s, blk.shortcut_moe_read, blk.shortcut_norm, cfg.eps)
                plain = blk.ffn.routed(xs.flatten(0, -2), blk.act_fp8).view_as(xs)
                first = blk.routed_cached(xs[:2])                     # two misses
                mixed = blk.routed_cached(xs[[2, 0]])                 # one miss, one hit
            self.assertTrue(torch.equal(first, plain[:2]))
            self.assertTrue(torch.equal(mixed, plain[[2, 0]]))
            self.assertEqual(len(M.Block._cache), 3)


class Limits(unittest.TestCase):
    def test_more_than_2048_tokens_refused(self):
        with tempfile.TemporaryDirectory() as d:
            tiny.make(d)
            m = M.load(d)
            with self.assertRaises(AssertionError):
                m(input_ids=torch.zeros(1, M.MAX_LEN + 1, dtype=torch.long))

    def test_calib_sample_too_long_refused(self):
        from autoround_run import CalibData
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "c.jsonl")
            with open(p, "w") as f:
                f.write('{"id": 0, "share": "x", "ids": [' + ", ".join(["5"] * (M.MAX_LEN + 1)) + "]}\n")
            with self.assertRaises(ValueError):
                CalibData(p, 1)

    def test_calib_padding_and_mask(self):
        from autoround_run import CalibData, PAD_ID
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "c.jsonl")
            with open(p, "w") as f:
                f.write('{"id": 0, "share": "x", "ids": [1, 2, 3]}\n')
            (row,) = list(CalibData(p, 1))
        self.assertEqual(tuple(row["input_ids"].shape), (1, M.MAX_LEN))
        self.assertEqual(row["input_ids"][0, :4].tolist(), [1, 2, 3, PAD_ID])
        self.assertEqual(int(row["attention_mask"].sum()), 3)


class LoopsAndCalls(unittest.TestCase):
    def test_loop_filter(self):
        text = list(range(1000, 1600))
        self.assertTrue(drop_looping(text + list(range(7, 71)) * 4))
        self.assertFalse(drop_looping(text))

    def test_tool_call_parse(self):
        tools = [{"type": "function", "function": {"name": "f", "parameters": {
            "type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}}}]
        ok = parse_calls('[TOOL_CALLS]f[ARGS]{"a": 1}</s>', tools)
        self.assertEqual([(c["parseable"], c["schema_valid"]) for c in ok], [(True, True)])
        bad = parse_calls('[TOOL_CALLS]f[ARGS]{"a": "x"}[TOOL_CALLS]f[ARGS]{"a": ', tools)
        self.assertEqual([(c["parseable"], c["schema_valid"]) for c in bad], [(True, False), (False, False)])

    def test_public_recipe_has_no_local_path(self):
        r = public_recipe({"snapshot": "/home/u/.cache/huggingface/hub/models--org--name/snapshots/"
                                       "0123456789abcdef0123/", "autoround": {"path": "/home/u/ar"},
                           "call": "load('/home/u/x/calib_960.jsonl')"})
        self.assertEqual(r["snapshot"], "org/name@0123456789ab")
        self.assertNotIn("path", r["autoround"])
        self.assertNotIn("/home/", r["call"])


if __name__ == "__main__":
    unittest.main()
