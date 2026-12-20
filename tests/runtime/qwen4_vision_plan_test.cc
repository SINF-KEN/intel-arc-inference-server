// qwen4_vision_plan_test - the vision tower's sizes and its description, host only (no card, no checkpoint):
//
//   1. vision_desc takes config.json's vision_config as Qwen4-35B-A3B ships it and refuses, naming the field, each
//      value the vision kernels are not built for
//   2. weight_bytes is the sum of the layout in docs/13-loader.md ("The vision tower's weights"), computed here from
//      the shapes: the linears transposed with N padded to 256 columns (fc2's K to 4,320), everything 256-byte aligned
//   3. scratch_bytes is the residual stream, the norm output and q, k, v (11,520 bytes a patch, rows padded to 256) plus
//      a fixed part for the GEMM chunk (2,048 rows), at 5,040, 8,160 and 65,536 patches, at out widths 2,048 and 5,120
//      (the GEMM's fp32 sums hold a chunk of the merger's last Linear, 5,120 columns wider than the merger's 4,608)
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>

#include "check.h"
#include "runtime/vision/vision_tower.h"

namespace {
namespace rv = runtime::vision;

std::string write_config(const std::string& vision_config) {
  const auto dir = std::filesystem::temp_directory_path() / ("qwen4_vision_plan_" + std::to_string(::getpid()));
  std::filesystem::create_directories(dir);
  std::ofstream(dir / "config.json") << "{\"model_type\": \"qwen4_moe\", \"vision_config\": " << vision_config << "}";
  return dir.string() + "/";
}

std::string refusal(const std::string& vision_config) {
  try {
    rv::vision_desc(write_config(vision_config));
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
      "{\"deepstack_visual_indexes\": [], \"depth\": 27, \"hidden_act\": \"gelu_pytorch_tanh\", \"hidden_size\": 1152,"
      " \"in_channels\": 3, \"intermediate_size\": 4304, \"model_type\": \"qwen4_moe_vision\", \"num_heads\": 16,"
      " \"num_position_embeddings\": 2304, \"out_hidden_size\": 2048, \"patch_size\": 16, \"spatial_merge_size\": 2,"
      " \"temporal_patch_size\": 2}";
  CHECK(rv::vision_desc(write_config(shipped)) == rv::VisionDesc{});

  auto with = [&](const std::string& key, const std::string& value) {
    std::string s = shipped;
    const size_t at = s.find("\"" + key + "\":");
    CHECK(at != std::string::npos);
    const size_t from = s.find(':', at) + 1, to = s.find_first_of(",}", from);
    return s.replace(from, to - from, " " + value);
  };
  // the merger's width is the model's text hidden size: Qwen3.8-27B 5120, Qwen3.8-Flash-Next 2560
  for (const uint32_t w : {5120u, 2560u}) {
    const rv::VisionDesc dw = rv::vision_desc(write_config(with("out_hidden_size", std::to_string(w))));
    CHECK_EQ(dw.out_hidden, w);
    CHECK(rv::weight_bytes(dw) > rv::weight_bytes(rv::VisionDesc{}));
  }
  for (const auto& [key, value] : {std::pair<const char*, const char*>{"depth", "24"}, {"hidden_size", "1024"}, {"num_heads", "8"},
                                   {"intermediate_size", "4096"}, {"patch_size", "14"}, {"temporal_patch_size", "1"},
                                   {"spatial_merge_size", "3"}, {"out_hidden_size", "0"}, {"num_position_embeddings", "1024"},
                                   {"hidden_act", "\"gelu\""}, {"deepstack_visual_indexes", "[7, 15]"}}) {
    const std::string what = refusal(with(key, value));
    std::printf("  %-26s -> %s\n", key, what.c_str());
    CHECK(what.find(std::string("vision_config.") + key) != std::string::npos);
  }

  const rv::VisionDesc d;
  const size_t H = 1152, mlp = 4304, mlpk = 4320, mw = 4608, out = 2048, pd = 1536;
  size_t w = 0;
  auto take = [&](size_t bytes) { w += up256(bytes); };
  take(pd * pad256(H) * 2);          // patch embed
  take(H * 2);
  take(2304 * H * 2);                // position table
  take(18 * 4);                      // inv_freq
  for (int l = 0; l < 27; ++l) {
    take(H * 2), take(H * 2);                    // norm1
    take(H * pad256(3 * H) * 2), take(3 * H * 2);   // qkv
    take(H * pad256(H) * 2), take(H * 2);        // proj
    take(H * 2), take(H * 2);                    // norm2
    take(H * pad256(mlp) * 2), take(mlpk * 2);   // fc1
    take(mlpk * pad256(H) * 2), take(H * 2);     // fc2
  }
  take(H * 2), take(H * 2);                      // merger norm
  take(mw * pad256(mw) * 2), take(mw * 2);       // merger fc1
  take(mw * pad256(out) * 2), take(out * 2);     // merger fc2
  CHECK_EQ(rv::weight_bytes(d), w);
  std::printf("weight_bytes %zu (%.1f MiB)\n", rv::weight_bytes(d), double(w) / (1 << 20));

  for (const size_t o : {out, size_t(5120)}) {   // the merger's last Linear writes the sums at 5,120 > 4,608 columns
    rv::VisionDesc dn;
    dn.out_hidden = uint32_t(o);
    for (uint32_t n : {5040u, 8160u, 65536u}) {
      const size_t rows = pad256(n), chunk = rows < 2048 ? rows : 2048;
      size_t s = 0;
      auto add = [&](size_t bytes) { s += up256(bytes); };
      add(rows * H * 2);                                        // x
      add(std::max(rows * H, pad256(n / 4) * mw) * 2);          // xn (merger rows read it as [n / 4][4608])
      add(size_t(3) * 16 * rows * 72 * 2);                      // q, k, v head-major
      add(chunk * std::max(mw, pad256(o)) * 4);                 // the GEMM's fp32 sums (the widest N: merger or out)
      add(chunk * 4608 * 2);                                    // the MLP / merger activation
      add(chunk * o * 2);                                       // the features' staging
      add(chunk * pd * 2);                                      // the patches' staging
      CHECK_EQ(rv::scratch_bytes(dn, n), s);
      std::printf("scratch_bytes(%u) out %zu %zu (%.1f MiB)\n", n, o, rv::scratch_bytes(dn, n), double(s) / (1 << 20));
    }
  }
  // past the first GEMM chunk each 256 patches add exactly their residual, norm output and q, k, v
  CHECK_EQ(rv::scratch_bytes(d, 8192) - rv::scratch_bytes(d, 4096), size_t(4096) * 11520);
  std::filesystem::remove_all(std::filesystem::temp_directory_path() / ("qwen4_vision_plan_" + std::to_string(::getpid())));
  std::printf("PASS\n");
  return 0;
}
