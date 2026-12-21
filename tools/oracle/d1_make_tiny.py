# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""Write a deterministic tiny d1 checkpoint: d1-Omni-2B's and d1-2B's text model (its 24 layer kinds, window 256,
zero-tail RoPE, sandwich norms, the real vocabulary so d1's tokenizer serves it) at small widths, random bf16 weights
under `model.language_model.*`, and the d1 keys of its config; `model_type` picks whose d1 code serves it
(d1_ref.MODELS: lfm3_omni d1-Omni-2B, lfm3_vl d1-2B).

An lfm3_omni checkpoint also carries a tiny audio encoder and projector (`model.audio_encoder.*`,
`model.audio_projector.*`: the downsampler at 16 channels over the real 128 mel bins, an LFM2 of 2 conv layers and 1
attention layer at hidden 64 with 4 heads of 16 and window 32, the projector to the text model's 64) and the rest of
an LFM3-Omni config at tiny sizes (vision tower, depth decoder, codebooks: built at random by the checkpoint's own
class, never read), so the vendored `Lfm3OmniForConditionalGeneration` loads it."""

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
    if model_type == "lfm3_omni":
        config.update(OMNI)
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    weights = {}

    def rnd(key, shape, gain, bias=0., root=ROOT):
        weights[root + key] = (torch.randn(shape, generator=rng) * gain + bias).to(torch.bfloat16)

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
    if model_type == "lfm3_omni":
        audio_weights(rnd, hidden)
    save_file(weights, out / "model.safetensors", metadata={"format": "pt"})


AUDIO_KINDS = ["conv", "conv", "full_attention"]
AUDIO = {"hidden": 64, "channels": 16, "heads": 4, "kv": 2, "dim": 16, "ff": 96, "taps": 3}
OMNI = {  # the rest of an LFM3-Omni config, tiny; the ids are d1-Omni-2B's
    "audio_token_id": 125031, "audio_out_token_id": 125032, "audio_start_token_id": 125012,
    "text_end_token_id": 125014, "mixed_start_token_id": 125015, "image_token_id": 125030, "video_token_id": 125029,
    "audio_encoder_config": {
        "model_type": "lfm3_omni_encoder", "num_mel_bins": 128, "conv_channels": AUDIO["channels"],
        "hidden_size": AUDIO["hidden"], "sliding_window": 32,
        "text_config": {
            "model_type": "lfm2", "vocab_size": 2, "hidden_size": AUDIO["hidden"], "intermediate_size": AUDIO["ff"],
            "block_auto_adjust_ff_dim": False, "num_hidden_layers": len(AUDIO_KINDS), "layer_types": AUDIO_KINDS,
            "num_attention_heads": AUDIO["heads"], "num_key_value_heads": AUDIO["kv"], "conv_L_cache": AUDIO["taps"],
            "conv_bias": False, "norm_eps": 1e-5, "max_position_embeddings": 128000, "pad_token_id": 0,
            "bos_token_id": 1, "eos_token_id": None, "rope_parameters": {"rope_theta": 1000000.0, "rope_type": "default"},
        },
    },
    "vision_config": {
        "model_type": "lfm3_vl_vision", "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
        "layer_types": ["conv", "full_attention"], "num_attention_heads": 2, "num_key_value_heads": 1,
        "in_channels": 3, "patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 2,
        "conv_kernel_size": 3, "norm_eps": 1e-5, "rope_parameters": {"rope_theta": 1000000.0, "rope_type": "axial"},
    },
    "downsample_factor": 2, "projector_hidden_size": 64,
    "depth_config": {
        "model_type": "lfm3", "vocab_size": 1, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1,
        "layer_types": ["full_attention"], "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16,
        "conv_L_cache": 7, "conv_bias": False, "max_position_embeddings": 2, "norm_eps": 1e-5,
        "rope_parameters": {"full_attention": {"partial_rotary_factor": 1.0, "rope_theta": 1000000.0,
                                               "rope_type": "default"}},
        "sliding_window": 256, "use_sandwich_norm": False, "use_cache": False, "tie_word_embeddings": True,
    },
    "num_codebooks": 2, "codebook_size": 9, "audio_eos_code": 8, "maskgit_schedule": [1, 1],
}


def audio_weights(rnd, text_hidden):
    """The tiny audio encoder's and projector's weights, named and shaped as the vendored classes hold them."""
    h, ch, heads, kv, dim, ff, taps = (AUDIO[k] for k in ("hidden", "channels", "heads", "kv", "dim", "ff", "taps"))
    d = "model.audio_encoder.downsample."
    rnd("conv_in.weight", (ch, 1, 3, 3), .3, root=d)
    rnd("conv_in.bias", (ch,), .1, root=d)
    for conv in ("conv_mid", "conv_end"):
        rnd(conv + ".weight", (ch, 1, 3, 3), .3, root=d)
        rnd(conv + ".bias", (ch,), .1, root=d)
    for lin in ("lin_mid", "lin_end"):
        rnd(lin + ".weight", (ch, ch, 1, 1), .25, root=d)
        rnd(lin + ".bias", (ch,), .1, root=d)
    rnd("lin_out.weight", (h, 128 * ch // 8, 1), .06, root=d)
    rnd("lin_out.bias", (h,), .1, root=d)
    lfm = "model.audio_encoder.lfm."
    for i, kind in enumerate(AUDIO_KINDS):
        p = f"layers.{i}."
        rnd(p + "operator_norm.weight", (h,), .1, 1, root=lfm)
        rnd(p + "ffn_norm.weight", (h,), .1, 1, root=lfm)
        if kind == "conv":
            rnd(p + "conv.in_proj.weight", (3 * h, h), .2, root=lfm)
            rnd(p + "conv.conv.weight", (h, 1, taps), .3, root=lfm)
            rnd(p + "conv.out_proj.weight", (h, h), .15, root=lfm)
        else:
            a = p + "self_attn."
            for key, shape in (("q_proj", (heads * dim, h)), ("k_proj", (kv * dim, h)), ("v_proj", (kv * dim, h)),
                               ("out_proj", (h, heads * dim))):
                rnd(a + key + ".weight", shape, .15, root=lfm)
            rnd(a + "q_layernorm.weight", (dim,), .1, 1, root=lfm)
            rnd(a + "k_layernorm.weight", (dim,), .1, 1, root=lfm)
        for key, shape in (("w1", (ff, h)), ("w3", (ff, h)), ("w2", (h, ff))):
            rnd(p + "feed_forward." + key + ".weight", shape, .12, root=lfm)
    rnd("embedding_norm.weight", (h,), .1, 1, root=lfm)
    pr = "model.audio_projector."
    rnd("layer_norm.weight", (h,), .1, 1, root=pr)
    rnd("layer_norm.bias", (h,), .1, root=pr)
    rnd("linear_1.weight", (text_hidden, h), .12, root=pr)
    rnd("linear_1.bias", (text_hidden,), .1, root=pr)
    rnd("linear_2.weight", (text_hidden, text_hidden), .12, root=pr)
    rnd("linear_2.bias", (text_hidden,), .1, root=pr)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=52)
    p.add_argument("--model-type", choices=tuple(MODELS), default="lfm3_omni")
    args = p.parse_args()
    make_tiny(args.out, args.seed, args.model_type)
