// inkling_vision_plan_test - Inkling 2 Mini's vision tower's sizes and its description, host only (no card, no
// checkpoint):
//
//   1. inkling_vision_desc takes config.json's vision_config as Inkling 2 Mini ships it and refuses, naming the field,
//      each value the Inkling vision kernels are not built for
//   2. weight_bytes is the sum of the layout in docs/13-loader.md ("Inkling's vision tower weights"), computed here
//      from the shapes: the linears transposed with N padded to 256 columns (the patch embed's K from 1,200 to 1,216),
//      everything 256-byte aligned
//   3. cli::InklingVisionSide::planned_bytes (what b70-serve keeps off card 0) is those two sums at the patches of
//      --vision-max-pixels worth of image tokens, and refuses a limit under one token
//   4. scratch_bytes is the residual stream (and the projector's padded read of it), the norm output and q, k, v plus a
//      fixed part for the GEMM chunk (2,048 rows), at a one-token image, 1,920 x 1,080 (5,184 patches), the largest
//      image the default --vision-max-pixels takes (2,621 tokens) and 65,536 patches
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>

#include "check.h"
#include "cli/inkling_vision_side.h"
#include "runtime/vision/inkling_tower.h"

namespace {
namespace rv = runtime::vision;

std::string write_config(const std::string& vision_config) {
  const auto dir = std::filesystem::temp_directory_path() / ("inkling_vision_plan_" + std::to_string(::getpid()));
  std::filesystem::create_directories(dir);
  std::ofstream(dir / "config.json") << "{\"model_type\": \"inkling2_loop\", \"vision_config\": " << vision_config
                                     << "}";
  return dir.string() + "/";
}

std::string refusal(const std::string& vision_config) {
  try {
    rv::inkling_vision_desc(write_config(vision_config));
  } catch (const std::exception& e) {
    return e.what();
  }
  return "";
}

size_t up256(size_t v) { return (v + 255) / 256 * 256; }
size_t pad256(size_t v) { return up256(v); }
}  // namespace

int main() {
  const std::string shipped =
      "{\"model_type\": \"inkling2_vision\", \"text_hidden_size\": 2304, \"temporal_patch_size\": 2,"
      " \"native_patch_size\": 20, \"adapter_merge_size\": 2, \"projection_hidden_dim\": 4096,"
      " \"projector_bias\": false,"
      " \"hidden_size\": 1024, \"num_hidden_layers\": 23, \"num_attention_heads\": 16, \"mlp_ratio\": 4.0,"
      " \"posemb_grid_size\": 32, \"layer_norm_eps\": 1e-05}";
  const rv::InklingDesc built{.text_hidden = 2304};
  CHECK(rv::inkling_vision_desc(write_config(shipped)) == built);
  CHECK(built.patch_dim() == 1200 && built.tile() == 40);
  // the keys transformers' defaults stand in for
  CHECK(rv::inkling_vision_desc(write_config("{\"text_hidden_size\": 2304}")) == built);
  // the text width is the model's: Inkling-2-Small's is 4608, which is also transformers' default
  const rv::InklingDesc small = rv::inkling_vision_desc(write_config("{\"model_type\": \"inkling2_vision\"}"));
  CHECK_EQ(small.text_hidden, 4608u);
  CHECK(rv::weight_bytes(small) > rv::weight_bytes(built));

  auto with = [&](const std::string& key, const std::string& value) {
    std::string s = shipped;
    const size_t at = s.find("\"" + key + "\":");
    CHECK(at != std::string::npos);
    const size_t from = s.find(':', at) + 1, to = s.find_first_of(",}", from);
    return s.replace(from, to - from, " " + value);
  };
  for (const auto& [key, value] : {std::pair<const char*, const char*>{"num_hidden_layers", "24"},
                                   {"hidden_size", "1280"}, {"num_attention_heads", "8"}, {"mlp_ratio", "2.0"},
                                   {"native_patch_size", "14"}, {"adapter_merge_size", "3"},
                                   {"posemb_grid_size", "16"}, {"projection_hidden_dim", "2048"},
                                   {"layer_norm_eps", "1e-06"}, {"projector_bias", "true"},
                                   {"text_hidden_size", "0"}, {"model_type", "\"qwen\""}}) {
    const std::string what = refusal(with(key, value));
    std::printf("  %-22s -> %s\n", key, what.c_str());
    CHECK(what.find(std::string("vision_config.") + key) != std::string::npos);
  }
  CHECK(refusal("{\"hidden_act\": \"gelu_pytorch_tanh\"}").find("vision_config.hidden_act") != std::string::npos);
  CHECK(refusal("{\"intermediate_size\": 2048}").find("vision_config.intermediate_size") != std::string::npos);
  CHECK(refusal("{\"num_channels\": 1}").find("vision_config.num_channels") != std::string::npos);
  CHECK(refusal("{\"rope_parameters\": {\"rope_type\": \"default\"}}").find("rope_type") != std::string::npos);
  CHECK(refusal("{\"rope_parameters\": {\"rope_type\": \"axial\", \"rope_theta\": 1000000.0}}").find("rope_theta") !=
        std::string::npos);
  CHECK(rv::inkling_vision_desc(write_config("{\"rope_parameters\": {\"rope_type\": \"axial\", \"rope_theta\": 1e4}}"))
            .depth == 23);
  {   // no vision_config at all
    const auto dir =
        std::filesystem::temp_directory_path() / ("inkling_vision_plan_none_" + std::to_string(::getpid()));
    std::filesystem::create_directories(dir);
    std::ofstream(dir / "config.json") << "{\"model_type\": \"inkling2_loop\"}";
    std::string what;
    try {
      rv::inkling_vision_desc(dir.string());
    } catch (const std::exception& e) {
      what = e.what();
    }
    CHECK(what.find("no vision_config") != std::string::npos);
    CHECK(!rv::has_inkling_vision(dir.string()));
    std::filesystem::remove_all(dir);
  }

  const rv::InklingDesc& d = built;
  const size_t H = 1024, mlp = 4096, mw = 4096, proj = 4096, out = 2304, pdk = 1216;
  size_t w = 0;
  auto take = [&](size_t bytes) { w += up256(bytes); };
  take(pdk * pad256(H) * 2);         // patch embed (K 1,200 padded to 1,216, no bias)
  take(1024 * H * 2);                // position table
  take(16 * 4);                      // inv_freq
  take(std::max({H, proj, out}) * 2);   // the zero bias of the Linears that have none
  take(H * 2), take(H * 2);          // ln_pre
  size_t block = 0;
  for (int l = 0; l < 23; ++l) {
    const size_t before = w;
    take(H * 2), take(H * 2);                          // ln_1
    take(H * pad256(3 * H) * 2), take(3 * H * 2);      // q || k || v
    take(H * pad256(H) * 2), take(H * 2);              // out_proj
    take(H * 2);                                       // ls_1
    take(H * 2), take(H * 2);                          // ln_2
    take(H * pad256(mlp) * 2), take(mlp * 2);          // c_fc
    take(mlp * pad256(H) * 2), take(H * 2);            // c_proj
    take(H * 2);                                       // ls_2
    block = w - before;
  }
  CHECK_EQ(block, size_t(25'196'544));
  take(mw * pad256(proj) * 2);       // proj_in
  take(proj * pad256(out) * 2);      // proj_out
  CHECK_EQ(rv::weight_bytes(d), w);
  std::printf("weight_bytes %zu (%.1f MiB)\n", rv::weight_bytes(d), double(w) / (1 << 20));

  for (uint32_t n : {4u, 5184u, 10484u, 65536u}) {
    const size_t rows = pad256(n + 1), chunk = rows < 2048 ? rows : 2048;
    size_t s = 0;
    auto add = [&](size_t bytes) { s += up256(bytes); };
    add(std::max(rows * H, H + pad256(n / 4) * mw) * 2);   // x (the projector reads rows from 1 as [n / 4][4096])
    add(rows * H * 2);                                    // xn
    add(size_t(3) * 16 * rows * 64 * 2);                  // q, k, v head-major
    add(chunk * 4096 * 4);                                // the GEMM's fp32 sums (N up to 4,096)
    add(chunk * 4096 * 2);                                // the MLP / projector activation
    add(chunk * out * 2);                                 // the features' staging
    add(chunk * pdk * 2);                                 // the patches' staging (K padded to 1,216)
    CHECK_EQ(rv::scratch_bytes(d, n), s);
    std::printf("scratch_bytes(%u) %zu (%.1f MiB)\n", n, rv::scratch_bytes(d, n), double(s) / (1 << 20));
  }
  // past the first GEMM chunk each 256 rows add exactly their residual, norm output and q, k, v (10,240 B a row)
  CHECK_EQ(rv::scratch_bytes(d, 16383) - rv::scratch_bytes(d, 8191), size_t(8192) * 10240);
  // the whole tower for 1,920 x 1,080 (27 x 48 = 1,296 tokens) and the largest image --vision-max-pixels 4194304 takes
  CHECK_EQ(rv::weight_bytes(d) + rv::scratch_bytes(d, 4 * 1296), size_t(636'549'376 + 121'374'720));
  CHECK_EQ(rv::weight_bytes(d) + rv::scratch_bytes(d, 4 * 2621), size_t(636'549'376 + 173'803'520));
  {   // planned_bytes: a snapshot's config.json and processor_config.json
    const std::string dir = write_config(shipped);
    std::ofstream(dir + "processor_config.json")
        << R"({"image_processor": {"image_processor_type": "Inkling2ImageProcessor", "image_mean": [0.5, 0.5, 0.5],)"
        << R"( "image_std": [0.5, 0.5, 0.5], "rescale_factor": 0.00392156862745098,)"
        << R"( "size": {"height": 40, "width": 40}},)"
        << R"( "image_token": "<|unused_200054|>", "processor_class": "Inkling2Processor"})";
    using Side = cli::InklingVisionSide;
    CHECK_EQ(Side::planned_bytes(dir, 4194304), size_t(636'549'376 + 173'803'520));   // 2,621 tokens: the default limit
    CHECK_EQ(Side::planned_bytes(dir, 1296 * 1600), size_t(636'549'376 + 121'374'720));   // 1,920 x 1,080
    CHECK_EQ(Side::planned_bytes(dir, 1600), rv::weight_bytes(d) + rv::scratch_bytes(d, 4));
    CHECK(Side::config(dir).tile == 40 && Side::config(dir).image_token == "<|unused_200054|>");
    CHECK_EQ(Side::max_tokens(Side::config(dir), 4194304), 2621u);
    std::string what;
    try {
      Side::planned_bytes(dir, 1599);
    } catch (const std::exception& e) {
      what = e.what();
    }
    CHECK(what.find("--vision-max-pixels 1599 is below one image token's 40 x 40 pixels; give at least that") !=
          std::string::npos);
    std::printf("planned_bytes: 4,194,304 pixels %zu B, 1,920 x 1,080 %zu B\n", Side::planned_bytes(dir, 4194304),
                Side::planned_bytes(dir, 1296 * 1600));
  }
  std::filesystem::remove_all(std::filesystem::temp_directory_path() /
                              ("inkling_vision_plan_" + std::to_string(::getpid())));
  std::printf("PASS\n");
  return 0;
}
