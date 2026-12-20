#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""Qwen3.8-Flash-Next routed experts at int3 g64, GPTQ with a block-diagonal Hadamard-128 on each expert
matrix's input dimension. The stages of `quantize_qwen4exp.sh int3 run`:

    gptq_experts.py calib    --bf16 <original snapshot> --out <run dir> [--tokens 2000000] [--seqlen 2048]
                             [--seed 42]
        The calibration rows, written once as ids: <out>/calib.ids (one row a line, seqlen ids) and
        <out>/calib.meta.json (the sources and token counts). ~3/4 of the tokens from nvidia/OpenCodeInstruct
        through the checkpoint's chat template (different rows from the int4 run's 128), ~1/4 from
        NousResearch/hermes-function-calling-v1 (the tool schemas passed to the template call), both read from
        the HF cache only (HF_DATASETS_OFFLINE=1). Never any oracle / golden / served text.

    gptq_experts.py quant    --bf16 <original snapshot> --export <our int4 export snapshot> --out <run dir>
                             [--blocks 2,23,45|all] [--work <dir>] [--overrides] [--also-4bit] [--device xpu]
        Per decoder block L, resumable: a finished block leaves <out>/blocks/L<l>/{experts.safetensors,
        meta.json} (the packed int3 experts; meta.json also counts the Hessian damp retries and diagonal
        fallbacks), so a restart continues at the first block without meta.json. One layer a block: <work>
        (the NVMe) holds h.L<l>.bf16, the hyper-connection residual (hc_count x hidden a token, bf16, every
        calibration token in calib.ids order sorted by length, h.index.json the row offsets) entering layer l,
        one file at a time besides the next. Block L: layer L alone over h.L<L> records the MoE input X and the
        routes (stopping at the router), the experts are quantised and installed in the layer's buffers, layer
        L runs again over h.L<L> and writes h.L<L+1>. The layers between the blocks of a sample run once in their
        int4 form to carry h forward. Quantising, on --device: H_gu = X'^T X' / n_e per expert over its routed
        tokens (X' the rotated MoE input, shared by gate and up) and H_d = Z'^T Z' / n_e with Z' the rotated
        SwiGLU outputs computed with the gate / up already quantised; cold experts shrunk towards the diagonal
        (a = c / (n + c), c the input width) then GPTQ's 1 % damp of the mean diagonal; an expert with no tokens
        gets the layer's mean diagonal (RTN with the rotation). GPTQ (fasterquant): columns in natural order,
        128-column lazy blocks, each column's error spread over the rest of its block and each block's error over
        the columns after it through the upper Cholesky factor U of H^-1; a group's scale (64 along the input) is
        chosen at the group's first column from the current compensated weights, by the 11-ratio clip search
        (1.0 .. 0.5) minimising sum_j (w_j - q_j)^2 / U_jj^2 over the group. The stored weight quantises
        W' = W R (R block-diagonal orthonormal Hadamard-128 over the input - gate/up 2560, down 640; the card
        computes x' = R x). Packing: GPTQ's bit stream along K (qweight I32 [K*3/32][N]), qzeros the symmetric
        zero-4-stored-as-3 words, scales F16 [K/64][N], stored code q = level + 4 in 0..7, levels -4..3,
        symmetric full range. --overrides also writes <out>/overrides/GPTQ3H.L<l>.safetensors (dequantised,
        rotated back, f32, 10 GB a block; --also-4bit the GPTQ4H ones) for the judge.

    gptq_experts.py equal    --bf16 .. --export .. --calib <calib.ids> --work <dir> [--blocks 2,23] [--rows 4]
        The carried one-layer pass against the batched pass over layers 0..L on a few rows of one length: block
        L's MoE input and routes, next to the batched pass's own noise floor (the card's results move with where
        its buffers sit).

    gptq_experts.py package --export <our int4 export snapshot> --out <run dir>
        <out>/export: the int3 routed experts plus every other tensor of the int4 export byte for byte (real
        files, not the cache's symlinks; only the expert-bearing shards are rewritten), ple-int8/ and expert-profile.safetensors
        copied, config / tokenizer / chat template from the int4 export, quantization_config with the routed
        experts at bits 3 g64 sym (an extra_config entry) and the expert_rotation field, a README.md with the
        calib provenance. Nothing is uploaded.

    gptq_experts.py check    --export <out>/export --int4 <our int4 export snapshot> --out <run dir>
        check_gptq_export.py --bits 3 plus check.py, every non-expert tensor compared bitwise with the int4
        export, the experts' dequant sampled against <out>/blocks' record. Last line "FLASH-NEXT INT3: OK
        <export>" or "FAIL ..." (also <out>/RESULT).

The rotation, rounding, clip search and the GPTQ dequant reuse expert_forms.py; the streamed model and the
reference's pieces come from tools/oracle/qwen4exp_ref.py. Run under the auto-round venv (torch + XPU, its own
transformers 5.26) on the box; the quant stage under the card lock.
"""
import argparse
import glob
import importlib.util
import json
import os
import re
import shutil
import sys
import tempfile
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
ORACLE = os.path.join(REPO, "tools", "oracle")


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


forms = _load(os.path.join(HERE, "expert_forms.py"), "q4exp_expert_forms")   # hadamard / rot / RATIOS / deq_gptq

H128 = 128
GROUP = 64
BLOCK = 128          # GPTQ's lazy column block
RATIOS = forms.RATIOS
EXPERT_RE = re.compile(r"\.mlp\.experts\.\d+\.(gate|up|down)_proj\.(qweight|qzeros|scales)$")


# ------------------------------------------------------------------------------------------------
# the form: rotation, packing, quantisation

def hadamard(n: int = H128) -> torch.Tensor:
    return forms.hadamard(n)


def group_for(K: int) -> int:
    """The quant group for an input width K: 64 when it divides K (the real model: 2560, 640), else the largest
    power of two <= 64 dividing it (the tiny test model's 16)."""
    g = GROUP
    while K % g:
        g //= 2
    return g


def rot_block(K: int) -> int:
    """The Hadamard block for an input width K: 128 when it divides K (the real model: 2560, 640), else the largest
    power of two dividing it (the tiny test model's 16)."""
    b = H128
    while K % b:
        b //= 2
    return b


def rot_last(x: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    """x [..., K] -> x @ blockdiag(H) over contiguous H-wide blocks (H symmetric and orthonormal)."""
    sh = x.shape
    b = H.shape[0]
    return (x.reshape(*sh[:-1], sh[-1] // b, b) @ H).reshape(sh)


def pack_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """codes [K, N] (stored codes 0 .. 2^bits - 1, low bits first along K, crossing words) -> qweight I32
    [K*bits/32][N]. Inverse of expert_forms.deq_gptq's unpack (the tests cross-check them)."""
    codes = codes.cpu()
    K, N = codes.shape
    W = K * bits // 32
    acc = torch.zeros(W, N, dtype=torch.int64)
    bitpos = torch.arange(K, dtype=torch.int64) * bits
    word, off = bitpos // 32, bitpos % 32
    c = codes.to(torch.int64)
    acc.index_add_(0, word, c << off.unsqueeze(1))
    spill = off + bits > 32
    if spill.any():
        acc.index_add_(0, torch.clamp(word[spill] + 1, max=W - 1), c[spill] >> (32 - off[spill]).unsqueeze(1))
    return torch.from_numpy(acc.numpy().astype(np.uint32).view(np.int32))   # the low 32 bits as I32


def zero_words(bits: int, n: int) -> torch.Tensor:
    """The qzeros word pattern of one group row of n values: every code 2^(bits-1) - 1 (the symmetric zero
    stored minus one)."""
    v = (1 << (bits - 1)) - 1
    acc, used, words = 0, 0, []
    for _ in range(n):
        acc |= v << used
        used += bits
        while used >= 32:
            words.append(acc & 0xFFFFFFFF)
            acc >>= 32
            used -= 32
    if used:
        words.append(acc)
    return torch.from_numpy(np.array(words, dtype=np.uint64).astype(np.uint32).view(np.int32))


def pack_tensor(codes: torch.Tensor, scales: torch.Tensor, bits: int, group: int = GROUP) -> dict:
    """codes [K, N] stored, scales [K/g][N] f32 -> the GPTQ tensors (qweight I32, qzeros I32, scales F16)."""
    K, N = codes.shape
    return {"qweight": pack_codes(codes, bits).contiguous(),
            "qzeros": zero_words(bits, N).unsqueeze(0).repeat(K // group, 1).contiguous(),
            "scales": scales.half().contiguous()}


def dequant(codes: torch.Tensor, scales: torch.Tensor, bits: int) -> torch.Tensor:
    """The stored form -> W [N, K] fp32 = (stored - 2^(bits-1)) x scale. Inverse of pack_tensor."""
    K, N = codes.shape
    q = codes.to(torch.float32) - (1 << (bits - 1))
    g = K // scales.shape[0]
    return (q.view(scales.shape[0], g, N) * scales.unsqueeze(1)).flatten(0, 1).t().contiguous()


def quant_group(Wg: torch.Tensor, hinv_diag: torch.Tensor, bits: int):
    """One group's columns of the CURRENT weights Wg [..., N, g]: the clip search over RATIOS picks the scale per
    output row, minimising sum_j (w_j - q_j)^2 / hinv_diag_j over the group's columns (hinv_diag [..., g]).
    Returns (stored codes [..., g, N], scales [..., N] f32, f16-exact)."""
    maxq = 1 << (bits - 1)
    mx = Wg.abs().amax(-1)                                   # [..., N]
    inv = hinv_diag.unsqueeze(-2)                             # [..., 1, g]
    best_e = best_q = best_s = None
    for r in RATIOS:
        s = (mx * r / maxq).clamp(min=1e-8).half().float().unsqueeze(-1)   # [..., N, 1]; the stored scale is f16
        q = torch.clamp(torch.round(Wg / s), -maxq, maxq - 1)
        e = ((Wg - q * s) ** 2 / inv).sum(-1)                 # [..., N]
        if best_e is None:
            best_e, best_q, best_s = e, q, s
        else:
            take = e < best_e
            best_e = torch.where(take, e, best_e)
            best_q = torch.where(take.unsqueeze(-1), q, best_q)
            best_s = torch.where(take.unsqueeze(-1), s, best_s)
    return (best_q + maxq).transpose(-1, -2).contiguous().to(torch.int64), best_s.squeeze(-1).contiguous()


def inv_chol(H: torch.Tensor, stats: dict | None = None, tag: str = "") -> torch.Tensor:
    """The upper Cholesky factor U of H^-1 (H^-1 = U^T U), GPTQ's `cholesky(cholesky_inverse(cholesky(H)), upper)`.
    H arrives shrunk and damped; a factorisation that fails is retried with 1 %, 10 %, ... of the mean diagonal added
    (counted in stats["damp_retries"]), and after 10 retries the columns go independent (U = diag(1 / sqrt(H_jj +
    damp)), counted in stats["diag_fallbacks"]). A non-finite H is an error: it names its non-finite rows."""
    bad = ~torch.isfinite(H)
    if bad.any():
        raise ValueError(f"{tag}: Hessian has {int(bad.any(-1).sum())} rows with non-finite entries")
    stats = stats if stats is not None else {}
    diag = H.diagonal()
    base = max(0.01 * diag.mean().item(), 1e-8)
    eye = torch.eye(H.shape[0], dtype=H.dtype, device=H.device)
    extra = 0.0
    for k in range(11):
        L, info = torch.linalg.cholesky_ex(H if extra == 0.0 else H + extra * eye)
        if int(info) == 0:
            U, info = torch.linalg.cholesky_ex(torch.cholesky_inverse(L), upper=True)
            if int(info) == 0:
                return U
        if k == 10:
            break
        extra = base if extra == 0.0 else extra * 10
        stats["damp_retries"] = stats.get("damp_retries", 0) + 1
        print(f"  gptq: {tag} Hessian not PD, retry {k + 1} with +{extra:.3g} on the diagonal", flush=True)
    stats["diag_fallbacks"] = stats.get("diag_fallbacks", 0) + 1
    print(f"  gptq: {tag} Hessian not PD even with +{extra:.3g}; columns quantised independently", flush=True)
    return torch.diag(1.0 / torch.sqrt(diag + extra))


def gptq(W: torch.Tensor, H: torch.Tensor | None, bits: int, group: int = GROUP, block: int = BLOCK,
         U: torch.Tensor | None = None, stats: dict | None = None):
    """GPTQ (fasterquant) of rotated matrices W [..., N, K] against their Hessians H [..., K, K] (shrunk and damped;
    or U, their inv_chol, when the caller shares or stacks it; leading dims are independent matrices run together).
    Columns in natural order, `block`-column lazy batches: inside a batch each column's error (w - q) / U_ii goes
    onto the batch's remaining columns through U's row, the batch's errors then onto the columns after it through
    U[batch, rest]. A group's scale is chosen at its first column from the then-current (compensated) weights of
    its `group` columns, the clip search weighting each column's error by 1 / U_jj^2.
    Returns (stored codes [..., K, N], scales [..., K/g, N] f32)."""
    *lead, N, K = W.shape
    assert block % group == 0 and K % group == 0
    if U is None:
        U = inv_chol(H, stats, "gptq")
    W = W.clone()
    codes = torch.zeros(*lead, K, N, dtype=torch.int64, device=W.device)
    scales = torch.zeros(*lead, K // group, N, dtype=torch.float32, device=W.device)
    d2 = U.diagonal(dim1=-2, dim2=-1) ** 2
    maxq = 1 << (bits - 1)
    for i1 in range(0, K, block):
        i2 = min(K, i1 + block)
        W1 = W[..., i1:i2].clone()
        Err1 = torch.zeros_like(W1)
        U1 = U[..., i1:i2, i1:i2]
        for i in range(i2 - i1):
            j = i1 + i
            if j % group == 0:
                _c, s = quant_group(W1[..., i:i + group], d2[..., j:j + group], bits)
                scales[..., j // group, :] = s
            w = W1[..., i]
            level = torch.clamp(torch.round(w / s), -maxq, maxq - 1)
            codes[..., j, :] = (level + maxq).to(torch.int64)
            err = (w - level * s) / U1[..., i, i].unsqueeze(-1)
            W1[..., i:] -= err.unsqueeze(-1) * U1[..., i, i:].unsqueeze(-2)
            Err1[..., i] = err
        W[..., i2:] -= Err1 @ U[..., i1:i2, i2:]
    return codes, scales


def shrink(H: torch.Tensor, n: int, c: int) -> torch.Tensor:
    """Cold experts towards the diagonal: H <- (1 - a) H + a diag(H), a = c / (n + c)."""
    if n <= 0:
        return H
    a = c / (n + c)
    return (1 - a) * H + a * torch.diag(H.diagonal())


def damp(H: torch.Tensor) -> torch.Tensor:
    """GPTQ's damp: 1 % of the mean diagonal."""
    return H + 0.01 * H.diagonal().mean() * torch.eye(H.shape[0], dtype=H.dtype, device=H.device)


# ------------------------------------------------------------------------------------------------
# calibration rows

def _chat_ids(tok, messages, tools, seqlen: int):
    try:
        out = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=False,
                                      **({"tools": tools} if tools else {}))
    except Exception:   # a tools schema the template rejects: same row without them
        out = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
    ids = out["input_ids"] if hasattr(out, "input_ids") else out   # transformers 5.x returns a BatchEncoding (a UserDict)
    ids = list(ids)[:seqlen]
    return ids if len(ids) >= 64 else None


def cmd_calib(a) -> None:
    os.makedirs(a.out, exist_ok=True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.bf16)
    rng = np.random.default_rng(a.seed)
    rows: list[list[int]] = []
    src = {"nvidia/OpenCodeInstruct": 0, "NousResearch/hermes-function-calling-v1": 0}
    tokens = 0

    import datasets
    # HF_DATASETS_OFFLINE=1: the repo name would ask the Hub; the packaged parquet loader reads the cached shards
    # instead, and refuses unless all 50 are there (no silent fallback). They are loaded a few at a time - the
    # 3/4 share of the token budget is a few thousand rows, a small fraction of the corpus.
    snap = glob.glob(os.path.join(os.path.expanduser("~/.cache/huggingface/hub"),
                                   "datasets--nvidia--OpenCodeInstruct", "snapshots", "*"))[0]
    shards = sorted(glob.glob(os.path.join(snap, "data", "train-*.parquet")))
    if len(shards) != 50:
        raise SystemExit(f"calib: {snap} has {len(shards)} of 50 nvidia/OpenCodeInstruct train parquet shards "
                         "in the HF cache - the owner downloads them first (hf download --repo-type dataset)")
    oc_target = int(a.tokens * 0.75)
    seen = 0
    for b0 in range(0, len(shards), 4):
        if tokens >= oc_target:
            break
        ds = datasets.load_dataset("parquet", data_files=shards[b0:b0 + 4], split="train")
        for i in rng.permutation(len(ds)):
            if tokens >= oc_target:
                break
            seen += 1
            if seen % 2000 == 0:
                print(f"calib: opencode {seen} rows scanned, {tokens} tokens", flush=True)
            row = ds[int(i)]
            msgs = row.get("messages")
            if msgs is None and "input" in row and "output" in row:      # OpenCodeInstruct's columns
                msgs = [{"role": "user", "content": row["input"]}, {"role": "assistant", "content": row["output"]}]
            if msgs is None and "prompt" in row and "response" in row:
                msgs = [{"role": "user", "content": row["prompt"]}, {"role": "assistant", "content": row["response"]}]
            if not msgs:
                continue
            ids = _chat_ids(tok, msgs, row.get("tools"), a.seqlen)
            if ids is None:
                continue
            rows.append(ids)
            tokens += len(ids)
            src["nvidia/OpenCodeInstruct"] += len(ids)
        del ds

    hsnap = glob.glob(os.path.join(os.path.expanduser("~/.cache/huggingface/hub"),
                                   "datasets--NousResearch--hermes-function-calling-v1", "snapshots", "*"))
    if not hsnap:
        raise SystemExit("calib: NousResearch/hermes-function-calling-v1 is not in the HF cache - "
                         "the owner downloads it first (hf download --repo-type dataset)")
    files = sorted(glob.glob(os.path.join(hsnap[0], "*.json")))
    if not files:
        raise SystemExit(f"calib: no json in {hsnap[0]}")
    for f in files:
        if tokens >= a.tokens:
            break
        for rec in json.load(open(f)):
            msgs = ([{"role": "system", "content": rec["system"]}] if rec.get("system") else []) + [
                {"role": {"human": "user", "gpt": "assistant"}.get(m.get("from"), m.get("from")),
                 "content": m.get("value")} for m in rec["conversations"]]   # hermes is ShareGPT from/value
            tools = rec.get("tools")
            if isinstance(tools, str):
                tools = json.loads(tools)
            ids = _chat_ids(tok, msgs, tools, a.seqlen)
            if ids is None:
                continue
            rows.append(ids)
            tokens += len(ids)
            src["NousResearch/hermes-function-calling-v1"] += len(ids)
            if tokens >= a.tokens:
                break

    out_rows = []
    for r in rows:
        for i in range(0, len(r), a.seqlen):
            out_rows.append(r[i:i + a.seqlen])
    with open(os.path.join(a.out, "calib.ids"), "w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(" ".join(map(str, r)) + "\n")
    meta = {"rows": len(out_rows), "tokens": tokens, "seqlen": a.seqlen, "seed": a.seed, "sources": src}
    with open(os.path.join(a.out, "calib.meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print(f"calib: {len(out_rows)} rows, {tokens} tokens -> {a.out}/calib.ids "
          f"({json.dumps(src, separators=(',', ':'))})")


# ------------------------------------------------------------------------------------------------
# the quant stage

def read_rows(path: str) -> list[list[int]]:
    return [[int(x) for x in ln.split()] for ln in open(path, encoding="utf-8") if ln.strip()]


class Stop(Exception):
    """Raised by the router hook once block L's MoE input and routes are captured: pass A of a block needs
    nothing past the router."""


def host_copy(t: torch.Tensor) -> torch.Tensor:
    """An ordinary host allocation holding t: a safetensors / np.memmap view is file-backed, and its pages are
    not what a copy to the card should read."""
    return t.clone()


class Env:
    """The streamed model on the card plus the calibration rows (sorted by length, chunked) of one run."""


def make_env(a, rows_path: str, rows: list | None = None) -> Env:
    ref = _load(os.path.join(ORACLE, "qwen4exp_ref.py"), "q4exp_ref_gptq")
    tc = ref.text_config(a.bf16, dtype=torch.bfloat16)   # sets ref.FAMILY
    env = Env()
    env.ref, env.tc, env.mq = ref, tc, ref.mq()
    env.dev = torch.device(a.device) if a.device else torch.device("cpu")
    ple = None
    if ref.ple_layer_ids(tc):
        ple_dir = os.path.join(a.export, "ple-int8")
        if os.path.isdir(ple_dir):
            ple = ref.ple_table(f"int8:{ple_dir}", tc)
        elif not any(".ngram_embedding.shard_" in k and os.path.exists(
                os.path.join(a.export, ref.Ckpt(a.export).wm[k])) for k in ref.Ckpt(a.export).keys()):
            raise SystemExit(f"quant: no ple-int8 dir in {a.export} and no bf16 shards either")
    # own_indexer: transformers' own per-query indexer - the cached one is batch 1, the pass runs row chunks
    env.model, env.pf, env.lazy = ref.build_streamed(a.export, tc, ple=ple, device=env.dev, own_indexer=True)
    env.pf.hold = True            # a layer stays materialised until the next layer loads: one pass, one dequant
    env.pf._next = lambda i: -1   # no worker thread copying the next layer's weights to the card beside the kernels
    env.eos = tc.eos_token_id[0] if isinstance(tc.eos_token_id, list) else tc.eos_token_id
    env.hc, env.H = tc.hc_count, tc.hidden_size
    env.rows = rows if rows is not None else sorted(read_rows(rows_path), key=len)   # similar lengths: less padding
    env.lengths = [len(r) for r in env.rows]
    env.offs = np.concatenate([[0], np.cumsum(env.lengths)]).astype(np.int64)
    return env


EXPERT_BATCH = 16     # experts GPTQ runs together (its column loop is launch-bound: a batch costs one matrix)
CH_TOK = 16384        # tokens a chunk of a linear-attention layer
CH_TOK_ATTN = 8192    # and of an attention layer: its eager score matrices are 1 GB f32 a row (64 heads x 2048^2)


def plan_chunks(env, li: int) -> list:
    """Row chunks [r0, r1) of layer li: consecutive rows up to the layer type's token cap."""
    cap = CH_TOK if env.tc.layer_types[li] == "linear_attention" else CH_TOK_ATTN
    chunks, r0 = [], 0
    while r0 < len(env.rows):
        r1, tot = r0, 0
        while r1 < len(env.rows) and (r1 == r0 or tot + env.lengths[r1] <= cap):
            tot += env.lengths[r1]
            r1 += 1
        chunks.append((r0, r1))
        r0 = r1
    return chunks


def chunk_inputs(env, r0: int, r1: int):
    """Row chunk [r0, r1): padded ids, the token mask, the embeddings and what every layer call takes."""
    tc, ref, dev = env.tc, env.ref, env.dev
    chunk = env.rows[r0:r1]
    B, T = len(chunk), max(len(r) for r in chunk)
    xh = torch.full((B, T), env.eos, dtype=torch.long)
    am = torch.zeros(B, T, dtype=torch.long)
    for j, r in enumerate(chunk):
        xh[j, :len(r)] = torch.tensor(r)
        am[j, :len(r)] = 1
    x, am = xh.to(dev), am.to(dev)
    h = env.model.model.embed_tokens(x)
    cache = env.mq.DynamicCache(config=tc)
    pos = torch.arange(T, device=dev).view(1, 1, -1).expand(4, B, -1)[1:]
    pe = env.model.model.rotary_emb(h, pos)
    mk = {"config": tc, "inputs_embeds": h, "attention_mask": am, "cache": cache}
    masks = {"indexed_attention": env.mq.create_compression_mask(**mk),
             "linear_attention": env.mq.create_recurrent_attention_mask(**mk)}
    conv = masks.get("linear_attention")
    ple_ids = torch.where(conv.bool(), x, env.eos) if (ref.ple_layer_ids(tc) and conv is not None) else x
    kw = {} if ref.FAMILY == "qwen4" else {"ple_input_ids": ple_ids}
    return {"B": B, "T": T, "am": am.bool(), "h": h, "cache": cache, "pe": pe, "mask": masks["indexed_attention"],
            "conv": conv, "kw": kw}


def call_layer(env, c, li: int, h4: torch.Tensor) -> torch.Tensor:
    return env.model.model.layers[li](h4, position_embeddings=c["pe"], attention_mask=c["mask"], conv_mask=c["conv"],
                                      cache=c["cache"], **c["kw"])


def require_finite(t: torch.Tensor, what: str, env, r0: int, c: dict) -> None:
    """t [n_real, ...] over the chunk's real tokens in row order: a non-finite value stops the run, naming its row."""
    bad = ~torch.isfinite(t).reshape(t.shape[0], -1).all(-1)
    if bad.any():
        tok = int(bad.nonzero()[0])
        lens = np.cumsum(env.lengths[r0:r0 + c["B"]])
        j = int(np.searchsorted(lens, tok, side="right"))
        raise RuntimeError(f"{what}: {int(bad.sum())} non-finite tokens in the chunk; the first is row {r0 + j} "
                           f"(sorted index) token {tok - (int(lens[j - 1]) if j else 0)}")


def layer_pass(env, li: int, src: str | None, dst: str | None, rec: tuple | None):
    """Layer li alone over every row. src: the file of the residual entering it (None: layer 0, from the embeddings);
    dst: the file written with the residual leaving it (None: not written); rec: (x_path, route_path) records the
    MoE input and the router's expert ids of every token and stops at the router (the experts and the rest of the
    layer do not run). Returns the token count."""
    hcH = env.hc * env.H
    n_tok = int(env.offs[-1])
    mm = np.memmap(src, dtype=np.uint16, mode="r").reshape(n_tok, hcH) if src else None
    fo = open(dst + ".partial", "wb") if dst else None
    fx = fr = None
    cap: dict = {}
    hooks = []
    layer = env.model.model.layers[li]
    if rec:
        fx, fr = open(rec[0], "wb"), open(rec[1], "wb")
        hooks.append(layer.mlp.register_forward_pre_hook(lambda _m, args: cap.__setitem__("x", args[0].detach())))

        def on_gate(_m, _a, out):
            cap["r"] = out[2].detach()    # the router's ids [B*T, k]; the weights are not needed
            raise Stop
        hooks.append(layer.mlp.gate.register_forward_hook(on_gate))
    t0, nxt = time.time(), 0
    if env.dev.type == "xpu":
        torch.xpu.empty_cache()
        torch.xpu.reset_peak_memory_stats()
    with torch.no_grad():
        for r0, r1 in plan_chunks(env, li):
            c = chunk_inputs(env, r0, r1)
            t_a, t_b = int(env.offs[r0]), int(env.offs[r1])
            if mm is None:
                h4 = c["h"].repeat(1, 1, env.hc)
            else:
                flat = torch.from_numpy(np.array(mm[t_a:t_b])).view(torch.bfloat16).to(env.dev)
                h4 = torch.zeros(c["B"], c["T"], hcH, dtype=torch.bfloat16, device=env.dev)
                h4[c["am"]] = flat
            try:
                out = call_layer(env, c, li, h4)
            except Stop:
                out = None
            if rec:
                xr = cap["x"][c["am"]]
                require_finite(xr, f"layer {li} MoE input", env, r0, c)
                fx.write(xr.to(torch.bfloat16).cpu().view(torch.uint16).numpy().tobytes())
                fr.write(cap["r"].reshape(c["B"], c["T"], -1)[c["am"]].to(torch.int32).cpu().numpy().tobytes())
            if dst:
                assert out.dtype == torch.bfloat16, out.dtype
                o = out[c["am"]]
                require_finite(o, f"layer {li} output", env, r0, c)
                fo.write(o.cpu().view(torch.uint16).numpy().tobytes())
            del c, h4, out
            if env.dev.type == "xpu":
                torch.xpu.empty_cache()    # chunk shapes change every chunk: cached blocks of the old shapes fragment the card
            if t_b // 262144 > nxt:
                nxt = t_b // 262144
                mem = f", card memory peak {torch.xpu.max_memory_allocated() / 1e9:.1f} GB" if env.dev.type == "xpu" else ""
                print(f"  layer {li}: {t_b} of {n_tok} tokens ({time.time() - t0:.0f}s{mem})", flush=True)
    for h in hooks:
        h.remove()
    for f in (fo, fx, fr):
        if f:
            f.close()
    if dst:
        os.replace(dst + ".partial", dst)
    if env.dev.type == "xpu":
        torch.xpu.empty_cache()
    return n_tok


def nvme_check(env, path: str, files: int, extra: int = 0) -> None:
    """Print the residual file size against the work disk's free space before a pass writes one; stop if short."""
    need = env.offs[-1] * env.hc * env.H * 2
    free = shutil.disk_usage(os.path.dirname(path)).free
    print(f"  residual file {need / 1e9:.1f} GB ({files} on disk at a time), {free / 1e9:.0f} GB free on the work disk",
          flush=True)
    if free < need + extra + 20e9:
        raise SystemExit(f"quant: the work disk has {free / 1e9:.0f} GB free, the next residual file needs "
                         f"{need / 1e9:.1f} GB (+ {extra / 1e9:.0f} GB of records)")


def cmd_quant(a) -> None:
    env = make_env(a, a.calib)
    ref, tc, dev = env.ref, env.tc, env.dev
    n_layers, E, I, Hd, K_top = tc.num_hidden_layers, tc.num_experts, tc.moe_intermediate_size, \
        tc.hidden_size, tc.num_experts_per_tok
    blocks = sorted(int(b) for b in a.blocks.split(",")) if a.blocks else list(range(n_layers))
    work = a.work or os.path.join(a.out, "work")
    for d in (work, os.path.join(a.out, "blocks")) + ((os.path.join(a.out, "overrides"),) if a.overrides else ()):
        os.makedirs(d, exist_ok=True)
    Hn_gu = hadamard(rot_block(Hd)).to(dev)     # gate / up: the input is the hidden width
    Hn_d = hadamard(rot_block(I)).to(dev)      # down: the input is the expert's intermediate width
    g_gu, g_d = group_for(Hd), group_for(I)
    ck_bf = ref.Ckpt(a.bf16)
    pre = ref.lm_prefix(ck_bf.keys())
    print(f"quant: streamed model on {dev}, work {work}, {len(env.rows)} calibration rows, {int(env.offs[-1])} tokens, "
          f"blocks {blocks}", flush=True)
    idx_path = os.path.join(work, "h.index.json")
    index = {"lengths": env.lengths, "offsets": env.offs.tolist(), "hc": env.hc, "hidden": env.H}
    if os.path.exists(idx_path):
        if json.load(open(idx_path)) != index:
            raise SystemExit(f"quant: {idx_path} is another calibration set's index")
    else:
        json.dump(index, open(idx_path, "w"))

    def h_path(l: int) -> str:
        return os.path.join(work, f"h.L{l}.bf16")

    def meta_path(l: int) -> str:
        return os.path.join(a.out, "blocks", f"L{l}", "meta.json")

    todo = [L for L in blocks if not os.path.exists(meta_path(L))]
    for L in blocks:
        if L not in todo:
            print(f"block {L}: done ({json.load(open(meta_path(L)))['seconds']} s), skipping", flush=True)
            if os.path.exists(h_path(L)):
                os.unlink(h_path(L))    # the residual file of a finished block: scratch, rebuilt by the pass
    if not todo:
        return
    have_h = sorted(int(m.group(1)) for f in os.listdir(work) if (m := re.fullmatch(r"h\.L(\d+)\.bf16", f)))
    cur = max([k for k in have_h if k <= todo[0]], default=0)
    if cur > 0:
        print(f"quant: resuming from {h_path(cur)}", flush=True)
    if any(cur <= L < todo[0] for L in blocks if L not in todo):
        raise SystemExit(f"quant: a finished block lies between layer {cur} and block {todo[0]}: its residual file is gone")

    def advance(upto: int) -> None:
        """Layers cur .. upto-1 once each in their int4 form (the blocks between the quantised ones), a residual
        file per layer, the previous one removed once the next is complete."""
        nonlocal cur
        while cur < upto:
            t0 = time.time()
            nvme_check(env, h_path(cur + 1), 2)
            layer_pass(env, cur, h_path(cur) if cur else None, h_path(cur + 1), None)
            if cur:
                os.unlink(h_path(cur))
            cur += 1
            print(f"layer {cur - 1} carried forward in {time.time() - t0:.0f}s", flush=True)

    for L in todo:
        advance(L)
        t0 = time.time()
        stats = {"damp_retries": 0, "diag_fallbacks": 0}
        x_path = os.path.join(work, f"X.L{L}.bf16")
        r_path = os.path.join(work, f"route.L{L}.bin")   # int32 [n_tok, K_top]

        # ---- pass A: layer L alone over h.L<L>, recording its MoE input X and the routes (stops at the router)
        nvme_check(env, h_path(L + 1), 2, extra=int(env.offs[-1]) * Hd * 2)
        n_tok = layer_pass(env, L, h_path(L) if L else None, None, (x_path, r_path))
        t_pass = time.time() - t0
        X = np.memmap(x_path, dtype=np.uint16, mode="r").reshape(n_tok, Hd)
        routes = np.memmap(r_path, dtype=np.int32, mode="r").reshape(n_tok, K_top)
        counts = np.bincount(routes.reshape(-1), minlength=E)
        CH = 65536

        def x_chunk(c0: int, c1: int):
            """Tokens [c0, c1) rotated for gate / up (fp32 on the card), and their routes: copied off the file maps."""
            Xc = torch.from_numpy(np.array(X[c0:c1])).view(torch.bfloat16).to(dev).float()
            return rot_last(Xc, Hn_gu), torch.from_numpy(np.array(routes[c0:c1])).to(dev)

        t_h0 = time.time()
        Hgu = torch.zeros(E, Hd, Hd, dtype=torch.float32, device=dev)     # 512 x 2560^2 x 4 B = 13.4 GB
        for c0 in range(0, n_tok, CH):
            Xr, rc = x_chunk(c0, min(n_tok, c0 + CH))
            for e in range(E):
                sel = (rc == e).any(-1)
                if sel.any():
                    Xe = Xr[sel]
                    Hgu[e] += Xe.t() @ Xe
        for e in range(E):
            Hgu[e] /= max(int(counts[e]), 1)
        print(f"  block {L}: H_gu in {time.time() - t_h0:.0f}s", flush=True)

        b = f"{pre}layers.{L}.mlp.experts."
        fused = b + "gate_up_proj" in ck_bf      # the original: fused [E, 2I, H] / [E, H, I], gate rows first

        def w_gu(e: int) -> torch.Tensor:
            if fused:
                w = ck_bf.get_rows(b + "gate_up_proj", e, e + 1)[0]
            else:                                 # per-expert .weight (the tiny test model)
                w = torch.cat([ck_bf.get(f"{b}{e}.gate_proj.weight"), ck_bf.get(f"{b}{e}.up_proj.weight")])
            return host_copy(w).to(dev).float()

        def w_dn(e: int) -> torch.Tensor:
            w = ck_bf.get_rows(b + "down_proj", e, e + 1)[0] if fused else ck_bf.get(f"{b}{e}.down_proj.weight")
            return host_copy(w).to(dev).float()

        layer_diag = Hgu.diagonal(dim1=1, dim2=2).mean(-1)                     # [E]
        mean_diag = layer_diag[counts > 0].mean() if (counts > 0).any() else torch.tensor(1.0, device=dev)
        # what every later layer sees of this block: the int3 experts, rotated back, written straight into the
        # layer's expert buffers (bf16, the dtype the model reads)
        gu_buf, dn_buf, have = env.lazy.buffers(L)
        gu_q = torch.zeros(E, 2 * I, Hd, dtype=torch.bfloat16, device=dev)     # rotated domain, for H_d
        tensors: dict = {}
        ovr = {}
        if a.overrides:
            ovr["3"] = (torch.zeros(E, 2 * I, Hd), torch.zeros(E, Hd, I))
            if a.also_4bit:
                ovr["4"] = (torch.zeros(E, 2 * I, Hd), torch.zeros(E, Hd, I))

        def keep(e: int, name: str, codes, scales, bits: int, Hn, g: int, dest_f32):
            """Pack (3 bits) or dequantise one quantised matrix: the rotated-domain dequant is returned; the packed
            tensors go to `tensors`, the rotated-back f32 weights to the override arrays."""
            dq = dequant(codes, scales, bits)                  # [N, K] rotated domain, f32
            if bits == 3:
                for suf, v in pack_tensor(codes.cpu(), scales.cpu(), 3, group=g).items():
                    tensors[f"layers.{L}.mlp.experts.{e}.{name}_proj.{suf}"] = v
            if dest_f32 is not None:
                dest_f32.copy_(rot_last(dq, Hn).cpu())
            return dq

        t_q0 = time.time()
        for e0 in range(0, E, EXPERT_BATCH):
            es = list(range(e0, min(E, e0 + EXPERT_BATCH)))
            Us, Ws = [], []
            for e in es:
                n = int(counts[e])
                H = damp(mean_diag * torch.eye(Hd, dtype=torch.float32, device=dev)) if n == 0 else \
                    damp(shrink(Hgu[e], n, Hd))
                Us.append(inv_chol(H, stats, f"block {L} expert {e} H_gu"))
                Ws.append(rot_last(w_gu(e), Hn_gu))       # gate rows then up rows: [2I, Hd]
            U, W = torch.stack(Us), torch.stack(Ws)
            del Us, Ws
            codes, scales = gptq(W, None, 3, group=g_gu, U=U, stats=stats)
            if a.also_4bit:
                c4, s4 = gptq(W, None, 4, group=g_gu, U=U, stats=stats)
            for k, e in enumerate(es):
                for half, name in ((0, "gate"), (1, "up")):
                    rows_ = slice(half * I, (half + 1) * I)
                    dq = keep(e, name, codes[k][:, rows_].contiguous(), scales[k][:, rows_].contiguous(), 3, Hn_gu,
                              g_gu, ovr["3"][0][e, rows_] if a.overrides else None)
                    gu_q[e, rows_] = dq.to(torch.bfloat16)
                    gu_buf[e, rows_] = rot_last(dq, Hn_gu).to(gu_buf.dtype)
                    if a.also_4bit:
                        keep(e, name, c4[k][:, rows_].contiguous(), s4[k][:, rows_].contiguous(), 4, Hn_gu, g_gu,
                             ovr["4"][0][e, rows_])
            del U, W, codes, scales
            print(f"  block {L}: gu experts {es[-1] + 1}/{E} ({time.time() - t_q0:.0f}s)", flush=True)
        del Hgu
        if dev.type == "xpu":
            torch.xpu.empty_cache()

        # ---- H_d from the SwiGLU outputs with the just-quantised gate / up
        Hdn = torch.zeros(E, I, I, dtype=torch.float32, device=dev)
        for c0 in range(0, n_tok, CH):
            Xr, rc = x_chunk(c0, min(n_tok, c0 + CH))
            for e in range(E):
                sel = (rc == e).any(-1)
                if not sel.any():
                    continue
                Xe = Xr[sel]
                gq = gu_q[e].float()
                z = F.silu(Xe @ gq[:I].t()) * (Xe @ gq[I:].t())
                zr = rot_last(z, Hn_d)
                Hdn[e] += zr.t() @ zr
            del Xr, rc
        for e0 in range(0, E, EXPERT_BATCH):
            es = list(range(e0, min(E, e0 + EXPERT_BATCH)))
            Us, Ws = [], []
            for e in es:
                n = int(counts[e])
                Hdn[e] /= max(n, 1)
                H = damp(shrink(Hdn[e], n, I)) if n > 0 else \
                    damp(mean_diag * torch.eye(I, dtype=torch.float32, device=dev))
                Us.append(inv_chol(H, stats, f"block {L} expert {e} H_d"))
                Ws.append(rot_last(w_dn(e), Hn_d))
            U, W = torch.stack(Us), torch.stack(Ws)
            del Us, Ws
            codes, scales = gptq(W, None, 3, group=g_d, U=U, stats=stats)
            if a.also_4bit:
                c4, s4 = gptq(W, None, 4, group=g_d, U=U, stats=stats)
            for k, e in enumerate(es):
                dq = keep(e, "down", codes[k], scales[k], 3, Hn_d, g_d, ovr["3"][1][e] if a.overrides else None)
                dn_buf[e] = rot_last(dq, Hn_d).to(dn_buf.dtype)
                if a.also_4bit:
                    keep(e, "down", c4[k], s4[k], 4, Hn_d, g_d, ovr["4"][1][e])
            del U, W, codes, scales
            print(f"  block {L}: down experts {es[-1] + 1}/{E} ({time.time() - t_q0:.0f}s)", flush=True)
        have.update(range(E))      # the layer's experts are all in the buffers: no lazy fill from the int4 export
        del Hdn, gu_q
        t_quant = time.time() - t_q0

        # ---- write the block: packed int3, and with --overrides the dequantised rotated-back f32 files
        from safetensors.torch import save_file
        blk = os.path.join(a.out, "blocks", f"L{L}")
        os.makedirs(blk, exist_ok=True)
        save_file(tensors, os.path.join(blk, "experts.safetensors.partial"))
        os.replace(os.path.join(blk, "experts.safetensors.partial"), os.path.join(blk, "experts.safetensors"))
        for bits, form in (("3", "GPTQ3H"), ("4", "GPTQ4H")):
            if bits in ovr:
                p = os.path.join(a.out, "overrides", f"{form}.L{L}.safetensors")
                save_file({f"layers.{L}.gate_up_proj": ovr[bits][0], f"layers.{L}.down_proj": ovr[bits][1]},
                          p + ".partial")
                os.replace(p + ".partial", p)
        del tensors, ovr

        # ---- pass B: layer L again with its int3 experts installed, writing the residual entering layer L + 1
        if L != blocks[-1]:
            layer_pass(env, L, h_path(L) if L else None, h_path(L + 1), None)
        secs = round(time.time() - t0)
        with open(meta_path(L), "w", encoding="utf-8") as f:
            json.dump({"layer": L, "seconds": secs, "pass_seconds": round(t_pass), "quant_seconds": round(t_quant),
                       "tokens": n_tok, "tokens_per_expert_min": int(counts.min()),
                       "tokens_per_expert_median": float(np.median(counts)),
                       "damp_retries": stats["damp_retries"], "diag_fallbacks": stats["diag_fallbacks"]}, f, indent=1)
        del X, routes
        for p in (x_path, r_path) + ((h_path(L),) if L else ()):
            os.unlink(p)               # scratch rows: rebuilt by the pass, the next block starts from h.L<L+1>
        cur = L + 1
        print(f"block {L}: done in {secs}s (pass A {t_pass:.0f}s, quant {t_quant:.0f}s), tokens/expert min "
              f"{int(counts.min())} median {float(np.median(counts)):.0f}, damp retries {stats['damp_retries']}, "
              f"diagonal fallbacks {stats['diag_fallbacks']}", flush=True)


def old_pass(env, L: int):
    """The batched pass the first version ran: layers 0 .. L one cache, MoE input and routes at layer L, the layer's
    own experts included. Used by `equal` only. Returns (X [n, H] bf16 cpu, routes [n, k] int32)."""
    cap: dict = {}
    layer = env.model.model.layers[L]
    h_x = layer.mlp.register_forward_pre_hook(lambda _m, args: cap.__setitem__("x", args[0].detach()))
    h_r = layer.mlp.gate.register_forward_hook(lambda _m, _a, out: cap.__setitem__("r", out[2].detach()))
    with torch.no_grad():
        c = chunk_inputs(env, 0, len(env.rows))
        h4 = c["h"].repeat(1, 1, env.hc)
        for li in range(L + 1):
            h4 = call_layer(env, c, li, h4)
    h_x.remove()
    h_r.remove()
    return (cap["x"][c["am"]].to(torch.bfloat16).cpu(),
            cap["r"].reshape(c["B"], c["T"], -1)[c["am"]].to(torch.int32).cpu())


def cmd_equal(a) -> None:
    """The one-layer-per-block pass against the first version's batched pass on a few calibration rows: block L's
    MoE input and routes, from layers 0 .. L-1 carried through residual files, against layers 0 .. L in one go.
    The card's results move with where its buffers sit (one token in 8192 differs by an ulp after the allocator
    is emptied, and a recurrent layer carries it through its row), so the batched pass is also run twice, the
    second time with the allocator moved: that pair is the noise floor the carried pass is held to."""
    all_rows = read_rows(a.calib)
    # rows of one length: no padding in either pass, so both run the same shapes
    top = max(set(map(len, all_rows)), key=lambda n: sum(len(r) == n for r in all_rows))
    same = [r for r in all_rows if len(r) == top]
    pick = [same[i * (len(same) // a.rows)] for i in range(a.rows)]
    env = make_env(a, None, rows=pick)

    def compare(x, rx, y, ry):
        d = (x.float() - y.float()).abs()
        return {"max": float(d.max()), "rel": float(d.norm() / y.float().norm()),
                "bitwise": float((x == y).float().mean()) * 100,
                "routes": float((rx.sort(-1).values == ry.sort(-1).values).all(-1).float().mean()) * 100,
                "slots": float((rx.unsqueeze(-1) == ry.unsqueeze(-2)).any(-1).float().mean()) * 100}

    def line(name, c):
        return (f"  {name}: X max|diff| {c['max']:.4g}, relative L2 {c['rel']:.3e}, bitwise-equal elements "
                f"{c['bitwise']:.2f} %, routes equal on {c['routes']:.2f} % of tokens ({c['slots']:.2f} % of expert slots)")

    ok = True
    for L in sorted(int(b) for b in a.blocks.split(",")):
        with tempfile.TemporaryDirectory(dir=a.work) as tmp:
            for li in range(L):
                layer_pass(env, li, os.path.join(tmp, f"h{li}") if li else None, os.path.join(tmp, f"h{li + 1}"), None)
            layer_pass(env, L, os.path.join(tmp, f"h{L}") if L else None, None,
                       (os.path.join(tmp, "x"), os.path.join(tmp, "r")))
            n = int(env.offs[-1])
            Xn = torch.from_numpy(np.fromfile(os.path.join(tmp, "x"), dtype=np.uint16).reshape(n, env.H)).view(torch.bfloat16)
            Rn = torch.from_numpy(np.fromfile(os.path.join(tmp, "r"), dtype=np.int32).reshape(n, -1))
        Xo, Ro = old_pass(env, L)
        if env.dev.type == "xpu":
            torch.xpu.empty_cache()
        shift = torch.empty(12345, dtype=torch.uint8, device=env.dev)   # moves what the allocator hands out next
        Xo2, Ro2 = old_pass(env, L)
        del shift
        floor, new = compare(Xo2, Ro2, Xo, Ro), compare(Xn, Rn, Xo, Ro)
        print(f"equal block {L}: {n} tokens in {len(pick)} rows of {top}", flush=True)
        print(line("batched pass twice (allocator moved)", floor), flush=True)
        print(line("carried pass against batched      ", new), flush=True)
        ok &= new["rel"] <= 2 * floor["rel"] + 1e-4 and 100 - new["routes"] <= 1.5 * (100 - floor["routes"]) + 0.5
    print("equal: " + ("OK" if ok else "FAIL"))
    raise SystemExit(0 if ok else 1)


# ------------------------------------------------------------------------------------------------
# package / check

def cmd_package(a) -> None:
    from safetensors import safe_open
    from safetensors.torch import save_file
    src, dst = a.export, os.path.join(a.out, "export")
    if os.path.exists(dst):
        raise SystemExit(f"package: {dst} exists")
    idx_path = os.path.join(src, "model.safetensors.index.json")
    if os.path.exists(idx_path):
        with open(idx_path, encoding="utf-8") as f:
            wm = json.load(f)["weight_map"]
    else:   # a single-file checkpoint (the tiny test model)
        from safetensors import safe_open
        with safe_open(os.path.join(src, "model.safetensors"), framework="pt", device="cpu") as h:
            wm = {k: "model.safetensors" for k in h.keys()}
    prefix = "model.language_model." if any(k.startswith("model.language_model.") for k in wm) else "model."
    blocks = sorted(int(os.path.basename(os.path.dirname(p))[1:])
                    for p in glob.glob(os.path.join(a.out, "blocks", "L*", "meta.json")))
    if not blocks:
        raise SystemExit("package: no finished blocks under " + os.path.join(a.out, "blocks"))
    expert_keys_by_file = {}
    for k, fn in wm.items():
        m = re.match(re.escape(prefix) + r"layers\.(\d+)\.mlp\.experts\.", k)    # not the MTP head's experts
        if m and int(m.group(1)) in blocks and \
                (EXPERT_RE.search(k) or (k.endswith(".weight") and ".mlp.experts." in k)):
            expert_keys_by_file.setdefault(fn, set()).add(k)   # only the finished blocks' experts are replaced
    shutil.copytree(src, dst, symlinks=False, ignore=lambda _d, names: [n for n in names if n in expert_keys_by_file])
    if any(os.path.islink(os.path.join(r, n)) for r, ds, fs in os.walk(dst) for n in ds + fs):
        raise SystemExit(f"package: {dst} holds a symlink")
    for fn, keys in expert_keys_by_file.items():
        path = os.path.join(dst, fn)
        with safe_open(os.path.join(src, fn), framework="pt", device="cpu") as h:
            keep = {k: h.get_tensor(k) for k in h.keys() if k not in keys}
        add = {}
        for L in blocks:
            with safe_open(os.path.join(a.out, "blocks", f"L{L}", "experts.safetensors"), framework="pt",
                           device="cpu") as h:
                for k in h.keys():
                    name = f"{prefix}layers.{L}.mlp.experts.{k[len(f'layers.{L}.mlp.experts.'):]}"
                    if name in keys:           # the shard that held this expert tensor in the int4 export
                        add[name] = h.get_tensor(k)
        save_file({**keep, **add}, path + ".partial")
        os.replace(path + ".partial", path)
    with open(os.path.join(dst, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    qc = cfg.get("quantization_config")
    if qc is None:   # the tiny test model has none: start the export's
        qc = cfg["quantization_config"] = {"bits": 4, "group_size": GROUP, "sym": True,
                                            "quant_method": "gptq", "packing_format": "auto_round:auto_gptq",
                                            "extra_config": {}}
    qc.setdefault("extra_config", {})[prefix + "layers.*.mlp.experts.*"] = {
        "bits": 3, "group_size": GROUP, "sym": True, "data_type": "int"}
    qc["expert_rotation"] = {"type": "hadamard", "block": H128, "dims": "input", "norm": "orthonormal"}
    with open(os.path.join(dst, "config.json.partial"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=1)
    os.replace(os.path.join(dst, "config.json.partial"), os.path.join(dst, "config.json"))
    if os.path.exists(idx_path):
        with open(os.path.join(dst, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
            json.dump({"metadata": {}, "weight_map": wm}, f)
    mp = os.path.join(a.out, "calib.meta.json")
    calib = json.load(open(mp, encoding="utf-8")) if os.path.exists(mp) else {
        "rows": "?", "seqlen": "?", "tokens": "?", "sources": {"(the calib stage wrote no meta)": 0}}
    tool_commit = os.environ.get("GIT_COMMIT") or os.popen(f"git -C '{REPO}' rev-parse HEAD").read().strip()
    with open(os.path.join(dst, "README.md"), "w", encoding="utf-8") as f:
        f.write(f"""# Qwen3.8-Flash-Next, routed experts int3 g64 (GPTQ + Hadamard-128)

Every tensor except the routed experts is `urakozz/Qwen3.8-Flash-Next-W4A16-g64-AutoRound-GPTQ`'s, byte for byte
(the same int4 g64 dense linears, shared experts and QSA / GDN rows, the bf16 routers / hyper-connections / norms /
embedding / vision / MTP head, `ple-int8/`, `expert-profile.safetensors`).

The routed experts are int3, group 64 along the input, symmetric (levels -4..3, the group's largest magnitude at
-4, f16 scales, stored code q = level + 4, the symmetric zero 4 stored as 3), GPTQ per expert matrix with error
compensation, and each matrix's input rotated by a block-diagonal orthonormal Hadamard-128 (gate/up input 2560,
down input 640): the stored weight quantises W' = W R and the card computes x' = R x. `quantization_config` says so
(`expert_rotation`: hadamard, block 128, input, orthonormal; the experts' `extra_config` entry at bits 3 g64 sym).

Calibration: {calib['rows']} rows x {calib['seqlen']} ids = {calib['tokens']} tokens - """ +
                "; ".join(f"{k} ({v} tokens)" for k, v in calib["sources"].items()) +
                f""". Tool: tools/quantize/qwen4exp/gptq_experts.py at `{tool_commit}`.

The engine's `--experts` support for this form is in progress.
""")
    print(f"package: {dst} (blocks {blocks})")


def cmd_check(a) -> None:
    import subprocess
    ex = a.export
    links = [os.path.join(r, n) for r, ds, fs in os.walk(ex) for n in ds + fs if os.path.islink(os.path.join(r, n))]
    for p in links[:10]:
        print(f"check: {p} is a symlink")
    py = sys.executable
    rc = subprocess.run([py, os.path.join(HERE, "..", "check_gptq_export.py"), ex, "--bits", "3",
                       "--expert-group", str(GROUP), "--lm-head", "keep"]).returncode
    rc |= subprocess.run([py, os.path.join(HERE, "check.py"), ex]).returncode
    # every non-expert tensor bitwise the int4 export's
    from safetensors import safe_open
    with open(os.path.join(a.int4, "model.safetensors.index.json"), encoding="utf-8") as f:
        wm4 = json.load(f)["weight_map"]
    with open(os.path.join(ex, "model.safetensors.index.json"), encoding="utf-8") as f:
        wmx = json.load(f)["weight_map"]
    bad = checked = len(links)
    checked = 0
    for k, fn in wm4.items():
        if (EXPERT_RE.search(k) and not k.startswith("mtp.")) or ".ngram_embedding.shard_" in k:
            continue
        if wmx.get(k) != fn:
            print(f"check: {k} is in shard {wmx.get(k)}, the int4 export's {fn}")
            bad += 1
            continue
        with safe_open(os.path.join(a.int4, fn), framework="pt", device="cpu") as h4, \
                safe_open(os.path.join(ex, fn), framework="pt", device="cpu") as hx:
            if k not in h4.keys() or k not in hx.keys():
                print(f"check: {k} missing")
                bad += 1
                continue
            a4, ax = h4.get_tensor(k), hx.get_tensor(k)
            if a4.dtype != ax.dtype or a4.shape != ax.shape or \
                    not torch.equal(a4.contiguous().view(torch.uint8), ax.contiguous().view(torch.uint8)):
                print(f"check: {k} differs from the int4 export")
                bad += 1
        checked += 1
    # the experts' dequant sampled against the tool's record
    for L in sorted(int(os.path.basename(os.path.dirname(p))[1:])
                    for p in glob.glob(os.path.join(a.out, "blocks", "L*", "meta.json"))):
        with safe_open(os.path.join(a.out, "blocks", f"L{L}", "experts.safetensors"), framework="np",
                       device="cpu") as h:
            ks = sorted(k for k in h.keys() if k.endswith(".qweight"))
            for k in ks[:4]:
                base = k[: -len(".qweight")]
                qw = torch.from_numpy(h.get_tensor(k).astype(np.int64) & 0xFFFFFFFF)
                sc = torch.from_numpy(h.get_tensor(base + ".scales")).float()
                # unpack through the same rule as expert_forms.deq_gptq at 3 bits
                K = qw.shape[0] * 32 // 3
                bitpos = torch.arange(K) * 3
                word, off = bitpos // 32, bitpos % 32
                v = qw[word] >> off.unsqueeze(1)
                spill = (off + 3 > 32)
                if spill.any():
                    nxt = qw[torch.clamp(word + 1, max=qw.shape[0] - 1)] << (32 - off).unsqueeze(1)
                    v = torch.where(spill.unsqueeze(1), v | nxt, v)
                q = (v & 7).float() - 4
                g = K // sc.shape[0]
                W = (q.view(sc.shape[0], g, -1) * sc.unsqueeze(1)).flatten(0, 1).t()
                if not torch.isfinite(W).all():
                    print(f"check: {base} dequant non-finite")
                    bad += 1
    line = (f"FLASH-NEXT INT3: {'OK' if rc == 0 and bad == 0 else 'FAIL'} {ex} "
            f"({checked} non-expert tensors bitwise the int4 export's, rc={rc}, bad={bad})")
    print(line)
    with open(os.path.join(a.out, "RESULT"), "w", encoding="utf-8") as f:
        f.write(line + "\n")
    raise SystemExit(0 if rc == 0 and bad == 0 else 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calib")
    c.add_argument("--bf16", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--tokens", type=int, default=2000000)
    c.add_argument("--seqlen", type=int, default=2048)
    c.add_argument("--seed", type=int, default=42)
    c.set_defaults(fn=cmd_calib)
    q = sub.add_parser("quant")
    q.add_argument("--bf16", required=True)
    q.add_argument("--export", required=True, help="our int4 export snapshot")
    q.add_argument("--out", required=True)
    q.add_argument("--calib", default=None, help="default <out>/calib.ids")
    q.add_argument("--blocks", default="", help="comma list (default: all 48)")
    q.add_argument("--work", default=None, help="the residual files and records (NVMe); default <out>/work")
    q.add_argument("--overrides", action="store_true",
                   help="also write GPTQ3H.L<l>.safetensors (dequantised, rotated back, f32; 10 GB a block)")
    q.add_argument("--also-4bit", action="store_true", help="also write the GPTQ4H override (needs --overrides)")
    q.add_argument("--device", default="xpu")
    q.set_defaults(fn=cmd_quant)
    e = sub.add_parser("equal", help="the one-layer-per-block pass against the batched pass on a few rows")
    e.add_argument("--bf16", required=True)
    e.add_argument("--export", required=True)
    e.add_argument("--calib", required=True)
    e.add_argument("--work", required=True, help="a folder for the temporary residual files")
    e.add_argument("--blocks", default="2,23")
    e.add_argument("--rows", type=int, default=4)
    e.add_argument("--device", default="xpu")
    e.set_defaults(fn=cmd_equal)
    p = sub.add_parser("package")
    p.add_argument("--export", required=True, help="our int4 export snapshot")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_package)
    k = sub.add_parser("check")
    k.add_argument("--export", required=True, help="the new export (<out>/export)")
    k.add_argument("--int4", required=True, help="our int4 export snapshot")
    k.add_argument("--out", required=True)
    k.set_defaults(fn=cmd_check)
    a = ap.parse_args()
    if a.cmd == "quant":
        if a.calib is None:
            a.calib = os.path.join(a.out, "calib.ids")
        if a.also_4bit and not a.overrides:
            raise SystemExit("quant: --also-4bit writes the GPTQ4H override: it needs --overrides")
    try:
        a.fn(a)
    except BaseException as e:
        if isinstance(e, SystemExit) and e.code in (None, 0):
            raise
        # a failed card call leaves the process spinning in the XPU runtime's teardown for days, holding the GPU lock:
        # print the error and leave without the interpreter's shutdown
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)


if __name__ == "__main__":
    main()
