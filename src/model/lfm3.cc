#include "model/lfm3.h"

#include <cmath>
#include <stdexcept>

#include "common/bf16.h"

namespace model {
namespace {

[[noreturn]] void bad(const std::string& what) {
  throw std::runtime_error("config.json: " + what + " - the LFM3 engine (model/lfm3.h) is written for the text model "
                           "of d1-2B and d1-Omni-2B");
}

double num(const common::json::Value& c, const char* key) {
  const common::json::Value* v = c.find(key);
  if (!v || !v->is_number()) bad(std::string("'") + key + "' is missing or not a number");
  return v->num();
}

void want(const common::json::Value& c, const char* key, double value) {
  if (num(c, key) != value) bad(std::string("'") + key + "' is " + std::to_string(num(c, key)) + ", not " +
                                std::to_string(value));
}

}  // namespace

uint32_t Lfm3Desc::count(Lfm3Layer k) const {
  uint32_t n = 0;
  for (Lfm3Layer x : kinds) n += x == k;
  return n;
}

bool is_lfm3_model_type(const std::string& t) { return t == "lfm3_vl" || t == "lfm3_omni" || t == "lfm3"; }

Lfm3Desc lfm3_desc(const common::json::Value& config) {
  if (!config.is_object()) bad("not a JSON object");
  const common::json::Value* mt = config.find("model_type");
  if (!mt || !mt->is_string() || !is_lfm3_model_type(mt->str())) bad("'model_type' is not 'lfm3_vl', 'lfm3_omni' or 'lfm3'");
  const bool media = mt->str() != "lfm3";
  const common::json::Value* tc = media ? config.find("text_config") : &config;
  if (!tc || !tc->is_object()) bad("'text_config' is not an object");
  const common::json::Value& c = *tc;
  Lfm3Desc d;
  if (mt->str() == "lfm3_vl") d.name = "d1-2B";
  want(c, "hidden_size", d.hidden);
  want(c, "num_attention_heads", d.q_heads);
  want(c, "num_key_value_heads", d.kv_heads);
  want(c, "head_dim", d.head_dim);
  want(c, "intermediate_size", d.inter);
  want(c, "vocab_size", d.vocab);
  want(c, "sliding_window", d.window);
  want(c, "conv_L_cache", d.conv_taps);
  if (float(num(c, "norm_eps")) != d.eps) bad("'norm_eps' is not 1e-5");
  for (const char* k : {"use_sandwich_norm", "tie_word_embeddings"})
    if (const common::json::Value* v = c.find(k); !v || !v->is_bool() || !v->boolean())
      bad(std::string("'") + k + "' is not true");
  if (const common::json::Value* v = c.find("conv_bias"); v && (!v->is_bool() || v->boolean()))
    bad("'conv_bias' is not false");
  const uint32_t n = uint32_t(num(c, "num_hidden_layers"));
  const common::json::Value* lt = c.find("layer_types");
  if (!lt || !lt->is_array() || lt->arr().size() != n) bad("'layer_types' is not a list of num_hidden_layers entries");
  d.layers = n;
  for (const common::json::Value& v : lt->arr()) {
    const std::string s = v.is_string() ? v.str() : "";
    if (s == "conv") d.kinds.push_back(Lfm3Layer::Conv);
    else if (s == "full_attention") d.kinds.push_back(Lfm3Layer::Full);
    else if (s == "sliding_attention") d.kinds.push_back(Lfm3Layer::Sliding);
    else bad("'layer_types' holds '" + s + "'");
  }
  const common::json::Value* rp = c.find("rope_parameters");
  if (!rp || !rp->is_object()) bad("'rope_parameters' is missing");
  for (const char* kind : {"full_attention", "sliding_attention"}) {
    const common::json::Value* p = rp->find(kind);
    if (!p || !p->is_object()) bad(std::string("'rope_parameters.") + kind + "' is missing");
    if (const common::json::Value* t = p->find("rope_type"); t && (!t->is_string() || t->str() != "default"))
      bad(std::string("'rope_parameters.") + kind + ".rope_type' is not 'default'");
    const bool full = std::string(kind) == "full_attention";
    want(*p, "rope_theta", full ? d.full_theta : d.sliding_theta);
    const common::json::Value* pf = p->find("partial_rotary_factor");
    if ((pf ? pf->num() : 1.0) != (full ? d.full_partial : 1.0))
      bad(std::string("'rope_parameters.") + kind + ".partial_rotary_factor' is not the engine's");
  }
  if (const common::json::Value* b = c.find("bos_token_id"); b && b->is_number()) d.bos = uint32_t(b->num());
  if (const common::json::Value* p = c.find("pad_token_id"); p && p->is_number()) d.pad = uint32_t(p->num());
  return d;
}

std::vector<float> lfm3_rope_table(const Lfm3Desc& d, bool sliding, uint32_t rows) {
  const uint32_t half = d.head_dim / 2;
  const double theta = sliding ? d.sliding_theta : d.full_theta, partial = sliding ? 1.0 : d.full_partial;
  const uint32_t rotated = uint32_t(partial * d.head_dim) / 2;
  std::vector<float> inv(half, 0.0f);
  for (uint32_t i = 0; i < rotated; ++i)
    inv[i] = 1.0f / std::pow(float(theta), float(2 * i) / float(d.head_dim));
  std::vector<float> t(size_t(rows) * 2 * half);
  for (uint32_t p = 0; p < rows; ++p)
    for (uint32_t i = 0; i < half; ++i) {
      const float a = float(p) * inv[i];
      t[(size_t(p) * 2) * half + i] = common::bf16_to_f32(common::f32_to_bf16(float(std::cos(double(a)))));
      t[(size_t(p) * 2 + 1) * half + i] = common::bf16_to_f32(common::f32_to_bf16(float(std::sin(double(a)))));
    }
  return t;
}

}  // namespace model
