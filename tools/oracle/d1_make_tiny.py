# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""Write a deterministic tiny d1 checkpoint: d1-Omni-2B's and d1-2B's text model (its 24 layer kinds, window 256,
zero-tail RoPE, sandwich norms, the real vocabulary so d1's tokenizer serves it) at small widths, random bf16 weights
under `model.language_model.*`, and the d1 keys of its config; `model_type` picks whose d1 code serves it
(d1_ref.MODELS: lfm3_omni d1-Omni-2B, lfm3_vl d1-2B)."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from .d1_ref import MODELS, ROOT

KINDS = ["conv", "conv", "full_attention", "conv"] + ["sliding_attention", "conv", "full_attention", "conv"] * 5


def make_tiny(out, seed=52, model_type="lfm3_omni"):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = torch.Generator().manual_seed(seed)
    hidden, heads, kv, dim, ff, vocab, taps = 64, 4, 2, 32, 96, 128000, 7
    text = {
        "model_type": "lfm3", "hidden_size": hidden, "num_hidden_layers": len(KINDS), "layer_types": KINDS,
        "num_attention_heads": heads, "num_key_value_heads": kv, "head_dim": dim, "intermediate_size": ff,
        "vocab_size": vocab, "conv_L_cache": taps, "conv_bias": False, "norm_eps": 1e-5, "sliding_window": 256,
        "use_sandwich_norm": True, "tie_word_embeddings": True, "max_position_embeddings": 128000,
        "bos_token_id": 124894, "eos_token_id": 124900, "pad_token_id": 124893, "dtype": "bfloat16",
        "rope_parameters": {
            "full_attention": {"partial_rotary_factor": 0.5, "rope_theta": 1000000.0, "rope_type": "default"},
            "sliding_attention": {"rope_theta": 10000, "rope_type": "default"},
        },
    }
    config = {"model_type": model_type, "text_config": text, "tie_word_embeddings": True,
              "d1_codes": 2, "d1_attention": "set", "d1_numbers": True, "d1_set_size": 16}
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    weights = {}

    def rnd(key, shape, gain, bias=0.):
        weights[ROOT + key] = (torch.randn(shape, generator=rng) * gain + bias).to(torch.bfloat16)

    rnd("embed_tokens.weight", (vocab, hidden), .5)
    rnd("embedding_norm.weight", (hidden,), .1, 1)
    for i, kind in enumerate(KINDS):
        p = f"layers.{i}."
        for norm in ("operator_norm", "ffn_norm", "post_operator_norm", "post_ffn_norm"):
            rnd(p + norm + ".weight", (hidden,), .1, 1)
        if kind == "conv":
            rnd(p + "conv.in_proj.weight", (3 * hidden, hidden), .2)
            rnd(p + "conv.conv.weight", (hidden, 1, taps), .3)
            rnd(p + "conv.out_proj.weight", (hidden, hidden), .15)
        else:
            a = p + "self_attn."
            for key, shape in (("q_proj", (heads * dim, hidden)), ("k_proj", (kv * dim, hidden)),
                               ("v_proj", (kv * dim, hidden)), ("gate_proj", (heads, hidden)),
                               ("o_proj", (hidden, heads * dim))):
                rnd(a + key + ".weight", shape, .15)
            rnd(a + "q_norm.weight", (dim,), .1, 1)
            rnd(a + "k_norm.weight", (dim,), .1, 1)
        for key, shape in (("w1", (ff, hidden)), ("w3", (ff, hidden)), ("w2", (hidden, ff))):
            rnd(p + "feed_forward." + key + ".weight", shape, .12)
    save_file(weights, out / "model.safetensors", metadata={"format": "pt"})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=52)
    p.add_argument("--model-type", choices=tuple(MODELS), default="lfm3_omni")
    args = p.parse_args()
    make_tiny(args.out, args.seed, args.model_type)
