// lfm3_plan_test - d1-Omni-2B's one pass on the host (no device): the descriptor of its config.json and its refusals,
// the weights' host layouts against the checkpoint's [N][K], a sequence's question spans, and the device bytes of a
// pass, bf16 and W8A8, at one row, the 4096 of the bench and the largest (65536 rows) inside one 32 GB card.
#include <cstdio>
#include <stdexcept>
#include <string>

#include "check.h"
#include "cli/d1.h"
#include "common/json.h"
#include "loader/lfm3_loader.h"
#include "model/lfm3.h"
#include "runtime/lfm3/lfm3_pass.h"

namespace {

const char* kConfig = R"({"model_type": "lfm3_omni", "text_config": {"bos_token_id": 124894, "conv_L_cache": 7,
 "conv_bias": false, "head_dim": 128, "hidden_size": 2048, "intermediate_size": 7680, "layer_types": ["conv", "conv",
 "full_attention", "conv", "sliding_attention", "conv", "full_attention", "conv", "sliding_attention", "conv",
 "full_attention", "conv", "sliding_attention", "conv", "full_attention", "conv", "sliding_attention", "conv",
 "full_attention", "conv", "sliding_attention", "conv", "full_attention", "conv"], "model_type": "lfm3",
 "norm_eps": 1e-05, "num_attention_heads": 16, "num_hidden_layers": 24, "num_key_value_heads": 4,
 "pad_token_id": 124893, "rope_parameters": {"full_attention": {"partial_rotary_factor": 0.5, "rope_theta": 1000000.0,
 "rope_type": "default"}, "sliding_attention": {"rope_theta": 10000, "rope_type": "default"}}, "sliding_window": 256,
 "tie_word_embeddings": true, "use_sandwich_norm": true, "vocab_size": 128000}})";

bool refuses(std::string text, const std::string& from, const std::string& to, const std::string& names) {
  text.replace(text.find(from), from.size(), to);
  try {
    (void)model::lfm3_desc(common::json::parse(text));
  } catch (const std::runtime_error& e) {
    return std::string(e.what()).find(names) != std::string::npos;
  }
  return false;
}

}  // namespace

int main() {
  const model::Lfm3Desc d = model::lfm3_desc(common::json::parse(kConfig));
  CHECK_EQ(d.layers, 24u);
  CHECK_EQ(d.count(model::Lfm3Layer::Conv), 13u);
  CHECK_EQ(d.count(model::Lfm3Layer::Full), 6u);
  CHECK_EQ(d.count(model::Lfm3Layer::Sliding), 5u);
  CHECK(d.kinds[2] == model::Lfm3Layer::Full && d.kinds[4] == model::Lfm3Layer::Sliding);
  CHECK_EQ(d.qkvg_n(), 3088u);
  CHECK(refuses(kConfig, "\"hidden_size\": 2048", "\"hidden_size\": 2560", "hidden_size"));
  CHECK(refuses(kConfig, "\"sliding_window\": 256", "\"sliding_window\": 512", "sliding_window"));
  CHECK(refuses(kConfig, "\"partial_rotary_factor\": 0.5", "\"partial_rotary_factor\": 0.25", "partial_rotary_factor"));
  CHECK(refuses(kConfig, "\"use_sandwich_norm\": true", "\"use_sandwich_norm\": false", "use_sandwich_norm"));
  CHECK(refuses(kConfig, "\"conv\", \"conv\",", "\"conv\", \"mamba\",", "layer_types"));
  std::printf("1. the descriptor of d1-Omni-2B's config.json: 13 conv, 6 full, 5 sliding layers; 5 refusals name "
              "their key\n");

  // the RoPE tables: zero-tail partial on the full layers (pairs 32..63 cos 1, sin 0), the whole head on the sliding
  const std::vector<float> rf = model::lfm3_rope_table(d, false, 300), rs = model::lfm3_rope_table(d, true, 300);
  CHECK(rf[size_t(299) * 128 + 40] == 1.0f && rf[size_t(299) * 128 + 64 + 40] == 0.0f);
  CHECK(rs[size_t(299) * 128 + 40] != 1.0f && rf[size_t(299) * 128 + 5] != 1.0f);
  CHECK(rf[0] == 1.0f && rf[64] == 0.0f);

  // the layouts: [N][K] -> [K][pad256(N)] (zero columns past N); gate / up -> 16-column blocks
  {
    const uint32_t N = 300, K = 128, I = 48;
    std::vector<uint16_t> w(size_t(N) * K), g(size_t(I) * K), u(size_t(I) * K);
    for (size_t i = 0; i < w.size(); ++i) w[i] = uint16_t(i * 7 + 1);
    for (size_t i = 0; i < g.size(); ++i) {
      g[i] = uint16_t(i * 3 + 1);
      u[i] = uint16_t(i * 5 + 2);
    }
    const std::vector<uint16_t> t = loader::lfm3_transpose(w.data(), N, K);
    CHECK_EQ(t.size(), size_t(K) * 512);
    for (uint32_t k = 0; k < K; ++k)
      for (uint32_t n = 0; n < 512; ++n) CHECK_EQ(t[size_t(k) * 512 + n], n < N ? w[size_t(n) * K + k] : uint16_t(0));
    const std::vector<uint16_t> x = loader::lfm3_interleave16(g.data(), u.data(), I, K);
    for (uint32_t k = 0; k < K; ++k)
      for (uint32_t n = 0; n < 2 * I; ++n) {
        const uint32_t c = n / 32 * 16 + n % 16;
        CHECK_EQ(x[size_t(k) * 2 * I + n], (n % 32 < 16 ? g : u)[size_t(c) * K + k]);
      }
  }
  std::printf("2. RoPE tables and the weights' host layouts (transpose with zero columns, gate||up in 16-column "
              "blocks) element for element\n");

  // the question spans
  {
    runtime::lfm3::Sequence s;
    s.ids.assign(10, 1);
    s.state_len = 4;
    s.question = {-1, -1, -1, -1, 0, 0, 1, 1, 1, 2};
    const std::vector<uint32_t> sp = runtime::lfm3::question_spans(s);
    CHECK(sp[2 * 0 + 1] == 10 && sp[2 * 4] == 4 && sp[2 * 5 + 1] == 6 && sp[2 * 6] == 6 && sp[2 * 8 + 1] == 9 &&
          sp[2 * 9] == 9 && sp[2 * 9 + 1] == 10);
    s.question = {-1, -1, -1, -1, 0, 0, 1, 1, 0, 2};
    bool threw = false;
    try {
      (void)runtime::lfm3::question_spans(s);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK(threw);
    const runtime::lfm3::Sequence b = cli::d1::synthetic(200, 16, d.vocab);
    CHECK_EQ(b.state_len, 104u);
    CHECK_EQ(b.head_rows.size(), size_t(16));
    CHECK_EQ(b.head_rows.back(), 199u);
    CHECK(b.head_ids.size() == 16 && b.head_ids[0].size() == cli::d1::kAsked && b.head_ids[0][51] < d.vocab);
    (void)runtime::lfm3::question_spans(b);
  }
  std::printf("3. question spans (state rows see all, a question its own run; a split question refused) and the "
              "bench's layouts\n");

  const double card = 32e9 * 0.95;
  for (bool w8a8 : {false, true}) {
    const double weights = double(runtime::lfm3::Pass::weights_bytes(d, w8a8));
    for (uint32_t rows : {1u, 4096u, runtime::lfm3::Pass::kMaxRows}) {
      const double scratch = double(runtime::lfm3::Pass::scratch_bytes(d, rows, 64, w8a8));
      std::printf("   %s %5u rows: weights %.2f GB + pass %.2f GB\n", w8a8 ? "W8A8" : "bf16", rows, weights / 1e9,
                  scratch / 1e9);
      CHECK(weights + scratch < card);
    }
  }
  std::printf("4. the device bytes, bf16 and W8A8, at 1, 4096 and 65536 rows (64 head rows) inside one card\n");
  std::printf("lfm3_plan_test OK\n");
  return 0;
}
