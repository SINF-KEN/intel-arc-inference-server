#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "common/json.h"

// LFM3's text model as data - the backbone of LiquidAI's d1-2B (config.json model_type `lfm3_vl`) and d1-Omni-2B
// (`lfm3_omni`), the same text model in both, its `text_config` model_type `lfm3`; the vision tower, audio encoder,
// projectors, codebooks and depth decoder are not read. Host only.
//
// A layer is one of three kinds: a short convolution (in_proj 3 x hidden -> B, C, x; 7 causal taps over B·x; C·conv;
// out_proj), full attention (q||k||v||gate, the per-head q / k norm, zero-tail partial RoPE, d1's `set` mask) or
// sliding attention (RoPE over the whole head, a causal window of 256 keys); each mixer and each SwiGLU MLP sits in
// the sandwich x += post_norm(block(pre_norm(x))), every norm an RMSNorm with plain w at eps 1e-5. The embedding is
// tied to the head.
namespace model {

enum class Lfm3Layer : uint8_t { Conv, Full, Sliding };

struct Lfm3Desc {
  std::string name = "d1-Omni-2B";   // d1-2B for `lfm3_vl`
  uint32_t layers = 24, hidden = 2048, q_heads = 16, kv_heads = 4, head_dim = 128, inter = 7680, vocab = 128000;
  uint32_t window = 256, conv_taps = 7;
  float eps = 1e-5f;
  double full_theta = 1e6, full_partial = 0.5, sliding_theta = 1e4;
  uint32_t bos = 124894, pad = 124893;
  std::vector<Lfm3Layer> kinds;   // config.json's layer_types

  uint32_t q_n() const { return q_heads * head_dim; }
  uint32_t kv_n() const { return kv_heads * head_dim; }
  uint32_t qkvg_n() const { return q_n() + 2 * kv_n() + q_heads; }   // q||k||v||gate
  uint32_t count(Lfm3Layer k) const;
  std::string prefix(uint32_t l) const { return "model.language_model.layers." + std::to_string(l) + "."; }
};

// The descriptor of a checkpoint's config.json (the whole file: `lfm3_vl` or `lfm3_omni` with its `text_config`, or
// a bare `lfm3`). Every structural key the engine is not written for refuses with its name.
Lfm3Desc lfm3_desc(const common::json::Value& config);
// config.json's model_type is LFM3's (`lfm3_vl`, `lfm3_omni` or `lfm3`).
bool is_lfm3_model_type(const std::string& model_type);

// The RoPE table of a layer kind, [rows][2][64] fp32 (cos then sin, each rounded to bf16): inv_freq of the full head's
// progression (theta^(-2i / 128), fp32), zero past the partial factor's rotated pairs (the full layers' zero-tail:
// cos 1, sin 0), the angle position x inv_freq in fp32.
std::vector<float> lfm3_rope_table(const Lfm3Desc& d, bool sliding, uint32_t rows);

}  // namespace model
