// host: Qwen3.8-27B's DSpine drafter - model::DFlashDesc read from the published config
// (tests/model/qwen38_dspine/config.json, tencent/Qwen3.8-27B-DSpine-b16; SOURCE beside it has the checkpoint's tensor
// shapes), held to its kernels (model::check_qwen38_dspine) and to Qwen3.8-27B (model::check_dflash_target: hidden 5120,
// 64 layers, 248320 rows). No device.
//
//   1. The published config -> DSpine: 5 layers at 5120, 32 / 8 x 128, FF 17408, every layer sliding at 8192 and causal,
//      RoPE 1e7, block 16 (15 drafts), mask 248070, taps 1 / 16 / 31 / 46 / 61 (fc K 25600), no convolutions, the bridge's
//      code 1024 and rank 512, the head's top 16.
//   2. Refused by the config's own rules: a terminal write, a decode mode other than serial, feature layers short of every
//      layer, a second pass that redoes another layer, refinement widths that disagree.
//   3. Refused by check_qwen38_dspine: block 8, window 2048, a non-causal layer, other taps, another rank; and the
//      Qwen3.8 DFlash 2 drafter's config is not DSpine.
#include <cstdio>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <vector>

#include "check.h"
#include "common/json.h"
#include "model/dflash.h"

namespace {

bool throws_with(const std::function<void()>& f, const std::string& needle) {
  try {
    f();
  } catch (const std::exception& e) {
    if (std::string(e.what()).find(needle) != std::string::npos) {
      std::printf("  refused: %s\n", e.what());
      return true;
    }
    std::fprintf(stderr, "  threw, but without '%s': %s\n", needle.c_str(), e.what());
    return false;
  }
  std::fprintf(stderr, "  did not throw (wanted '%s')\n", needle.c_str());
  return false;
}

std::string slurp(const std::string& p) {
  std::ifstream f(p);
  CHECK(f.good());
  std::stringstream s;
  s << f.rdbuf();
  return s.str();
}
std::string with(std::string s, const std::string& from, const std::string& to) {
  const size_t at = s.find(from);
  CHECK(at != std::string::npos);
  return s.replace(at, from.size(), to);
}
model::DFlashDesc parse(const std::string& text) { return model::dflash_desc_from_config(common::json::parse(text)); }

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: qwen38_dspine_desc_test <DSpine config.json> <Qwen3.8 DFlash 2 config.json>\n");
    return 2;
  }
  const std::string real = slurp(argv[1]);
  const model::DFlashTargetShape q38{"qwen3.8-27b", 64, 5120, 248320};

  // --- 1. the published config ------------------------------------------------------------------------------------------
  const model::DFlashDesc d = parse(real);
  CHECK(d.dspine() && !d.dspark() && !d.v2() && d.architecture == "DSpineDraftModel");
  CHECK(d.layers == 5 && d.hidden == 5120 && d.q_heads == 32 && d.kv_heads == 8 && d.head_dim == 128);
  CHECK(d.inter == 17408 && d.vocab == 248320 && d.block == 16 && d.max_k() == 15 && d.mask_id == 248070);
  CHECK(d.taps == model::kQwen38DSpineTaps);
  CHECK(d.window == std::vector<uint32_t>(5, 8192) && d.causal == std::vector<bool>(5, true));
  CHECK(d.conv_group == 0 && d.conv_taps == 0 && d.code_size == 1024 && d.sel_rank == 512 && d.sel_top_k == 16);
  CHECK(d.eps == 1e-6f && d.theta == 1e7 && d.neox && d.softcap == 0.0f && d.out_mult == 1.0f);
  CHECK(d.fc_k(5120) == 25600 && d.qkv_n() == 4096 + 2048 && d.gate_up_n() == 34816);
  model::check_qwen38_dspine(d);
  model::check_dflash_target(d, q38);
  std::printf("1. the published config: DSpine, 5 layers at 5120, 32 / 8 x 128, FF 17408, block 16, taps 1..61 (fc K "
              "25600), mask 248070, window 8192 causal, RoPE 1e7, bridge code 1024 rank 512, top 16 - held to its "
              "kernels and to Qwen3.8-27B\n");

  // --- 2. refused by the config's own rules -----------------------------------------------------------------------------
  const auto refused_parse = [&](const std::string& text, const std::string& needle) {
    CHECK(throws_with([&] { parse(text); }, needle));
  };
  refused_parse(with(real, "\"selected_prefix_terminal\": false", "\"selected_prefix_terminal\": true"),
                "selected_prefix_terminal");
  refused_parse(with(real, "\"selected_prefix_decode_mode\": \"serial\"", "\"selected_prefix_decode_mode\": \"parallel\""),
                "selected_prefix_decode_mode");
  refused_parse(with(real, "\"selected_prefix_feature_layers\": [\n      1,", "\"selected_prefix_feature_layers\": [\n"),
                "selected_prefix_feature_layers");
  refused_parse(with(real, "\"first_exact\": 4", "\"first_exact\": 3"), "first_exact");
  refused_parse(with(real, "\"head_topk\": 16,\n    \"mode\"", "\"head_topk\": 32,\n    \"mode\""), "disagree");
  std::puts("2. the config's own rules refuse a terminal write, another decode mode, missing feature layers, another "
            "second pass and disagreeing widths");

  // --- 3. refused by the kernels' shapes --------------------------------------------------------------------------------
  const auto refused = [&](const std::string& text, const std::string& needle) {
    CHECK(throws_with([&] { model::check_qwen38_dspine(parse(text)); }, needle));
  };
  refused(with(real, "\"block_size\": 16", "\"block_size\": 8"), "block_size 8");
  refused(with(real, "\"sliding_window\": 8192", "\"sliding_window\": 2048"), "sliding_window 2048");
  refused(with(real, "\"is_causal\": true", "\"is_causal\": false"), "is not causal");
  refused(with(real, "\"target_layer_ids\": [\n      1,", "\"target_layer_ids\": [\n      5,"), "target_layer_ids");
  refused(with(real, "\"rank\": 512", "\"rank\": 256"), "rank 512");
  CHECK(throws_with([&] { model::check_qwen38_dspine(parse(slurp(argv[2]))); }, "not DSpineDraftModel"));
  std::puts("qwen38_dspine_desc_test OK");
  return 0;
}
