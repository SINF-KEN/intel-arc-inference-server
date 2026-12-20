#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""Stage `quant` of tools/quantize/quantize_nemochonk.sh: AutoRound on Mistral 5 Nano's gated-delta projections.

    autoround_run.py --snapshot <release snapshot> --calib <calib dir> --out <dir> [--keep-gates-bf16]
                     [--iters 400] [--nsamples 960] [--batch-size 8] [--seed 42] [--print-only]

Settings: W4A16, group 64, symmetric, export `auto_round:auto_gptq`, 400 iterations, 960 samples, batch 8,
seed 42, low_gpu_mem_usage (the activation cache on the host), torch.compile off unless --compile. The model is model.py's NemoChonkCalib (every block of the release; the tuned linears are the 32
gated-delta mixers' wq, wk, wv, wo_gate, w_decay_beta (w_decay | w_beta) and wo, stored W R with R the block
Hadamard of 128 on the input), the blocks tuned in order, each block's quantised output feeding the next. A sample is
one of calib_960.jsonl's token sequences (the model's own continuations, at most 2048 ids), right-padded to 2048
with attention_mask 0 on the pads: the blocks are causal, so a pad never reaches a real token, and AutoRound leaves
the pads out of the loss. The activation MXFP8 rounding the engine applies (model.py `act_fp8`) is on.

`<out>/nemochonk_gdn_recipe.json`: AutoRound (commit from AR_COMMIT, version, its upstream base, patch state), the
call, the calibration (calib manifest, samples, tokens), R's definition, fork commit, snapshot, torch, time.
"""
import argparse
import json
import os
import resource
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M  # noqa: E402

PAD_ID = 11


class NoTokenizer:
    """AutoRound wants a tokenizer for a model object; the samples are token-id tensors."""
    pad_token = eos_token = None
    pad_token_id = PAD_ID
    eos_token_id = None


class CalibData:
    """AutoRound's `dataset`: an iterable (not a list) of batch-1 dicts, every sample right-padded to `seqlen`."""

    def __init__(self, path: str, nsamples: int, seqlen: int = M.MAX_LEN):
        self.rows = [json.loads(ln) for ln in open(path)][:nsamples]
        self.seqlen = seqlen
        for r in self.rows:
            if len(r["ids"]) > seqlen:
                raise ValueError(f"sample {r['id']}: {len(r['ids'])} ids, more than {seqlen}")

    def __len__(self):
        return len(self.rows)

    def __iter__(self):
        for r in self.rows:
            n = len(r["ids"])
            ids = torch.full((1, self.seqlen), PAD_ID, dtype=torch.long)
            ids[0, :n] = torch.tensor(r["ids"])
            mask = torch.zeros(1, self.seqlen, dtype=torch.long)
            mask[0, :n] = 1
            yield {"input_ids": ids, "attention_mask": mask}

    def summary(self) -> dict:
        lens = [len(r["ids"]) for r in self.rows]
        per = {}
        for r in self.rows:
            per[r["share"]] = per.get(r["share"], 0) + 1
        return {"samples": len(lens), "tokens": sum(lens), "mean_len": round(sum(lens) / len(lens), 1),
                "max_len": max(lens), "padded_to": self.seqlen, "per_share": per}


def settings(a, n_blocks: int) -> dict:
    return {"scheme": "W4A16", "group_size": 64, "sym": True, "iters": a.iters, "nsamples": a.nsamples,
            "seqlen": M.MAX_LEN, "batch_size": a.batch_size, "low_gpu_mem_usage": True, "device_map": "cuda",
            "seed": a.seed, "disable_model_free": True, "enable_torch_compile": a.compile,
            "to_quant_block_names": [[f"layers.{i}" for i in range(n_blocks)]]}


def autoround_info() -> dict:
    import auto_round
    return {"version": auto_round.__version__, "path": os.path.dirname(auto_round.__file__),
            "commit": os.environ.get("AR_COMMIT", "?"), "base": os.environ.get("AR_BASE", "?"),
            "patched": os.environ.get("AR_PATCH", "?"), "repo": os.environ.get("AR_REPO", "?")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--calib", required=True, help="the calibration dir (calib_960.jsonl, manifest.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep-gates-bf16", action="store_true", help="leave w_decay / w_beta out (bf16 as released)")
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--nsamples", type=int, default=960)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--compile", action="store_true", help="AutoRound's torch.compile of the block (off: eager)")
    ap.add_argument("--blocks", type=lambda v: [int(x) for x in v.split(",")],
                    help="only these blocks (a timing test; the export is not a sidecar)")
    ap.add_argument("--print-only", action="store_true")
    a = ap.parse_args()
    cfg = M.Cfg.read(a.snapshot)
    data = CalibData(os.path.join(a.calib, "calib_960.jsonl"), a.nsamples)
    kw = settings(a, len(a.blocks) if a.blocks else len(cfg.blocks))
    call = (f"AutoRound(NemoChonkCalib({a.snapshot!r}, keep_gates_bf16={a.keep_gates_bf16}, act_fp8=True), "
            "tokenizer=NoTokenizer(), dataset=CalibData(calib_960.jsonl), "
            + ", ".join(f"{k}={v!r}" for k, v in kw.items() if k != "to_quant_block_names")
            + f", to_quant_block_names=[['layers.0' .. 'layers.{len(cfg.blocks) - 1}']])"
            ".quantize_and_save(out, format='auto_round:auto_gptq')")
    summary = data.summary()
    print(call, flush=True)
    print("calibration: " + json.dumps(summary), flush=True)
    if a.print_only:
        return
    from auto_round import AutoRound
    import auto_round.export.formats.autoround.integer  # noqa: F401  (the export modules, loaded before the patch)
    import auto_round.utils.model as ar_model
    meta = ar_model.unsupported_meta_device
    # every tuned linear is packed by the time the export asks; a model with no parameter left (all its other
    # tensors are buffers) crashes AutoRound's meta-device check on None: no parameter is no meta device
    patched = lambda mod: next(mod.parameters(), None) is not None and meta(mod)
    for name, mod in list(sys.modules.items()):
        if name.startswith("auto_round") and getattr(mod, "unsupported_meta_device", None) is meta:
            mod.unsupported_meta_device = patched
    t0 = time.time()
    m = M.load(a.snapshot, keep_gates_bf16=a.keep_gates_bf16, act_fp8=True, blocks=a.blocks)
    print(f"model loaded in {time.time() - t0:.0f} s", flush=True)
    ar = AutoRound(m, tokenizer=NoTokenizer(), dataset=data, **kw)
    ar.quantize_and_save(a.out, format="auto_round:auto_gptq")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    with open(os.path.join(a.calib, "manifest.json")) as f:
        manifest = json.load(f)
    linears = ["wq", "wk", "wv", "wo_gate", "wo"] + ([] if a.keep_gates_bf16 else ["w_decay", "w_beta"])
    recipe = {
        "autoround": autoround_info(), "call": call,
        "settings": {**{k: v for k, v in kw.items() if k != "to_quant_block_names"},
                     "format": "auto_round:auto_gptq", "blocks_tuned_in_order": len(cfg.blocks)},
        "quantised": {"sublayers": [b[2] for b in cfg.blocks if b[0] == "M"], "linears": linears,
                      "tuned_as": "w_decay and w_beta as one linear (w_decay rows first), split at export"
                      if not a.keep_gates_bf16 else "w_decay and w_beta kept bf16 as released"},
        "rotation": {"stored": "W' = W R; the card computes x' = x R before the int4 GEMM, W ~ W' R^T",
                     "R": "block-diagonal, blocks of 128 along the input dimension (3072 = 24 blocks, 1536 = 12), "
                          "each block H_128 / sqrt(128) with H_1 = [1], H_2n = [[H_n, H_n], [H_n, -H_n]] "
                          "(Sylvester order; symmetric and orthonormal)",
                     "shared": "wq, wk, wv, wo_gate, w_decay, w_beta share the rotation of the normed input; wo "
                               "reads the rotated o_norm output"},
        "forward": {"model": "tools/quantize/nemochonk/model.py NemoChonkCalib", "act_fp8": True,
                    "delta_rule": "chunked WY form, fp32 (held to the recurrent loop)"},
        "calibration": {**summary, "manifest": manifest, "padding": f"right, id {PAD_ID}, masked out of the loss"},
        "snapshot": os.path.abspath(a.snapshot), "fork_commit": os.environ.get("FORK_COMMIT", "?"),
        "torch": torch.__version__, "seconds": round(time.time() - t0), "peak_rss_gib": round(peak, 1),
        "made": time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime())}
    with open(os.path.join(a.out, "nemochonk_gdn_recipe.json"), "w", encoding="utf-8") as f:
        json.dump(recipe, f, indent=1)
    print(f"exported to {a.out} in {recipe['seconds']} s, peak RSS {peak:.1f} GiB", flush=True)


if __name__ == "__main__":
    main()
