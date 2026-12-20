#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-Commercial
"""A tiny Mistral 5 Nano in the release's format with random weights: params.json + consolidated.safetensors.

    tiny.py <out dir> [--seed 0]

The release's tensor names, dtypes and formats (bf16 projections and connections, bf16 + fp32 power-of-two
`qscale_weight` FP8 linears, uint8 MXFP4 experts with E8M0 scale bytes), the same layer-pattern logic at small
widths: `M-M*EME` = a gated delta with a dense FFN, a gated delta alone, a sparse attention with an MoE, a gated
delta with an MoE (one block of each kind). Hidden 256 (two Hadamard blocks of 128), gated delta 2 heads of 32 / 16
with 3 updates a token, attention 2 heads on 1 KV head of 128, 16 experts top 4 over a latent of 64. Experts 3 and
11 of every MoE share a router row and a bias, so their keys tie (the lower id must win).
"""
import argparse
import json
import os

import torch

PATTERN = "M-M*EME"


def params() -> dict:
    return {
        "dim": 256, "n_layers": len(PATTERN), "head_dim": 128, "hidden_dim": 256, "n_heads": 2, "n_kv_heads": 1,
        "norm_eps": 1e-5, "vocab_size": 512, "tied_embeddings": False, "nope": "nope",
        "dsa": {"topk": 2048, "n_heads": 2, "head_dim": 32, "rope_head_dim": 0, "match_nope": True, "norm_eps": 1e-6,
                "sharing": ",".join("full" if s == "*" else "off" for s in PATTERN), "fp8_indexer": True,
                "fp8_kv_cache": True},
        "moe": {"num_experts": 16, "num_experts_per_tok": 4, "routed_scale": 3.16, "expert_hidden_dim": 128,
                "num_shared_experts": 1, "expert_latent_dim": 64, "expert_latent_rms_norm": True,
                "shortcut_moe_pos1": True, "experts_fake_quant": "mxfp4", "renorm_strategy": "NORMALIZED_SIGMOID",
                "use_load_balancing_bias": True, "router_bias_space": "score"},
        "hybrid_layer_pattern": PATTERN, "ffn_type": "squared_relu", "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": True,
        "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 32, "v_head_dim": 16, "conv_kernel_size": 4,
                "output_gate": "mamba2", "decay": {"activation": "softplus", "lower_bound": None},
                "num_householder": 3},
        "residual": {"residual_discount": None, "wide_residual": {
            "num_residuals": 3, "wide_embedding": False, "write_init_scale": 0.01,
            "retention": {"init": 0.999, "max_forget": 0.1}}},
        "converted": {"PackMxfp4RoutedExperts": True},
    }


def make(out: str, seed: int = 0) -> str:
    from safetensors.torch import save_file
    g = torch.Generator().manual_seed(seed)
    p = params()
    D, gd, m = p["dim"], p["gdp"], p["moe"]
    H, dk, dv, N = gd["n_qk_heads"], gd["qk_head_dim"], gd["v_head_dim"], gd["num_householder"]
    bf = torch.bfloat16
    t = {}

    def rn(*shape, std=1.0, mean=0.0):
        return (torch.randn(*shape, generator=g) * std + mean)

    def lin(name, o, i):
        t[name] = rn(o, i, std=i ** -0.5).to(bf)

    def fp8(name, o, i):
        w = rn(o, i, std=i ** -0.5).to(bf)
        amax = w.float().view(o, i // 32, 32).abs().amax(-1)
        t[name + ".weight"] = w
        t[name + ".qscale_weight"] = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))

    def norm(name, n):
        t[name] = (1.0 + 0.1 * rn(n)).to(bf)

    def conn(prefix, writer=True):
        if writer:
            t[prefix + "_connection.reader.read_logit"] = rn(3).to(bf)
            t[prefix + "_connection.writer.write_logit"] = rn(3, mean=-1.0).to(bf)
            t[prefix + "_connection.writer.discount.retention_logit"] = rn(3, mean=5.0).to(bf)
        else:
            t[prefix + "_reader.read_logit"] = rn(3).to(bf)

    def gdp(s):
        a = f"layers.{s}.attention."
        for n, o in (("wq", H * dk), ("wk", H * N * dk), ("wv", H * N * dv), ("wo_gate", H * dv),
                     ("w_beta", H * N), ("w_decay", H)):
            lin(a + n + ".weight", o, D)
        lin(a + "wo.weight", D, H * dv)
        for n, c in (("q", H * dk), ("k", H * N * dk), ("v", H * N * dv)):
            t[a + f"{n}_conv1d.weight"] = rn(c, gd["conv_kernel_size"], std=0.5).to(bf)
        t[a + "decay.A_log"] = torch.log(torch.rand(H, generator=g) * 7 + 1).to(bf)
        t[a + "decay.dt_bias"] = rn(H, mean=-2.0).to(bf)
        norm(a + "o_norm.weight", H * dv)

    def attn(s):
        a = f"layers.{s}.attention."
        hd = p["head_dim"]
        fp8(a + "wq", p["n_heads"] * hd, D)
        fp8(a + "wk", p["n_kv_heads"] * hd, D)
        fp8(a + "wv", p["n_kv_heads"] * hd, D)
        fp8(a + "wo", D, p["n_heads"] * hd)
        x = a + "indexer."
        fp8(x + "wq_b", p["dsa"]["n_heads"] * p["dsa"]["head_dim"], D)
        lin(x + "wk.weight", p["dsa"]["head_dim"], D)
        lin(x + "weights_proj.weight", p["dsa"]["n_heads"], D)
        norm(x + "q_input_norm.weight", D)
        t[x + "q_input_norm.bias"] = rn(D, std=0.1).to(bf)
        norm(x + "k_norm.weight", p["dsa"]["head_dim"])
        t[x + "k_norm.bias"] = rn(p["dsa"]["head_dim"], std=0.1).to(bf)

    def moe(s):
        a = f"layers.{s}."
        E, L, I = m["num_experts"], m["expert_latent_dim"], m["expert_hidden_dim"]
        gate = rn(E, D, std=D ** -0.5)
        gate[11] = gate[3]
        t[a + "gate.weight"] = gate.to(bf)
        bias = rn(E, std=0.01)
        bias[11] = bias[3]
        t[a + "router_biases"] = bias
        lin(a + "routed_expert_down_proj.weight", L, D)
        lin(a + "routed_expert_up_proj.weight", D, L)
        norm(a + "routed_expert_norm.weight", L)
        for e in range(E):
            for n, o, i in (("w1", I, L), ("w2", L, I)):
                t[a + f"experts.{e}.{n}.weight"] = torch.randint(0, 256, (o, i // 2), generator=g, dtype=torch.uint8)
                t[a + f"experts.{e}.{n}.weight_scale"] = torch.randint(122, 126, (o, i // 32), generator=g,
                                                                       dtype=torch.uint8)
        fp8(a + "shared_experts.w1", I, D)
        fp8(a + "shared_experts.w2", D, I)
        norm(a + "shortcut_moe_pre_norm.weight", D)
        conn(a + "shortcut_moe", writer=False)

    for s, c in enumerate(PATTERN):
        if c in "M*":
            mixer = s
            (gdp if c == "M" else attn)(s)
            conn(f"layers.{s}.attention")
            norm(f"layers.{s}.attention_norm.weight", D)
        elif c == "-":
            fp8(f"layers.{s}.ffn.ffn.w1", p["hidden_dim"], D)
            fp8(f"layers.{s}.ffn.ffn.w2", D, p["hidden_dim"])
            conn(f"layers.{s}.ffn")
            norm(f"layers.{s}.ffn_norm.weight", D)
        else:
            moe(mixer)
            conn(f"layers.{mixer}.ffn")
            norm(f"layers.{mixer}.ffn_norm.weight", D)
    t["tok_embeddings.weight"] = rn(p["vocab_size"], D, std=0.5).to(bf)
    t["output.weight"] = rn(p["vocab_size"], D, std=D ** -0.5).to(bf)
    norm("norm.weight", D)
    t["wide_residual_readout.read_logit"] = rn(3).to(bf)
    os.makedirs(out, exist_ok=True)
    save_file({k: v.contiguous() for k, v in t.items()}, os.path.join(out, "consolidated.safetensors"))
    with open(os.path.join(out, "params.json"), "w") as f:
        json.dump(p, f, indent=1)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    print(make(a.out, a.seed))
