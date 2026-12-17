// The shapes the vision towers' kernels and the Qwen family's M-RoPE builds bake in, against the host's mirror of them
// (kernels::vision::kHeads, kMerge, kMropeSection): the sources are read as text - the HEADS define of the attention
// kernels, the 2 x 2 merge walk of vis_embed.cl and vis_qkv.cl, MROPE_H_END / MROPE_W_END in src/kernels/CMakeLists.txt
// - so a kernel edit that moves one fails here, and vision_desc refuses a checkpoint whose config differs from them,
// naming the field and both values. Host only.
//   vision_kernel_shapes_test <src/kernels>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <regex>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "kernels/vision/vision_kernels.h"
#include "runtime/vision/vision_tower.h"

namespace {

namespace kv = kernels::vision;
std::string g_dir;

std::string read_text(const std::string& name) {
  std::ifstream in(g_dir + "/" + name, std::ios::binary);
  CHECK(in.good());
  return std::string(std::istreambuf_iterator<char>(in), {});
}

// The numbers `re`'s groups capture at each of its matches in `text` (at least one match).
std::vector<std::vector<unsigned>> captures(const std::string& text, const std::string& re) {
  std::vector<std::vector<unsigned>> all;
  const std::regex pattern(re);
  for (auto it = std::sregex_iterator(text.begin(), text.end(), pattern); it != std::sregex_iterator(); ++it) {
    std::vector<unsigned> one;
    for (size_t g = 1; g < it->size(); ++g) one.push_back(unsigned(std::stoul((*it)[g].str())));
    all.push_back(one);
  }
  if (all.empty()) {
    std::fprintf(stderr, "no match of /%s/: the source no longer has the line this test reads\n", re.c_str());
    std::exit(1);
  }
  return all;
}

void expect_values(const std::string& file, const std::string& re, const std::vector<unsigned>& want) {
  for (const std::vector<unsigned>& got : captures(read_text(file), re))
    if (got != want) {
      std::fprintf(stderr, "%s: /%s/ captures", file.c_str(), re.c_str());
      for (unsigned v : got) std::fprintf(stderr, " %u", v);
      std::fprintf(stderr, ", kernels::vision says otherwise\n");
      std::exit(1);
    }
}

void source_cases() {
  const unsigned m = kv::kMerge;
  for (const char* file : {"vision/vis_flash_attn.cl", "vision/vis_attn.cl", "vision/vis_attn_hd.cl"})
    expect_values(file, R"(#define HEADS (\d+))", {kv::kHeads});
  // no tower binary is built with heads of its own (vis_attn_hd.cl's default stands)
  CHECK(read_text("vision/CMakeLists.txt").find("HEADS=") == std::string::npos);
  for (const char* file : {"vision/vis_embed.cl", "vision/vis_qkv.cl"}) {
    expect_values(file, R"(bw = grid_w / (\d+);)", {m});
    expect_values(file, R"(within / \((\d+) \* bw\)\) \* (\d+) \+ \(within / (\d+)\) % (\d+))", {m * m, m, m, m});
    expect_values(file, R"(\(\(within / (\d+)\) % bw\) \* (\d+) \+ within % (\d+))", {m * m, m, m});
  }
  const std::string cmake = read_text("CMakeLists.txt");
  CHECK(captures(cmake, R"(set\(MROPE_(?:DECODE|ROWS)_DEFINES )").size() == 2);
  expect_values("CMakeLists.txt", R"(set\(MROPE_\w+_DEFINES .*MROPE_H_END=(\d+) MROPE_W_END=(\d+))",
                {kv::kMropeHEnd, kv::kMropeWEnd});
  std::printf("sources: %u heads, the %u x %u merge walk and MROPE_H_END %u / MROPE_W_END %u as kernels::vision says\n",
              kv::kHeads, m, m, kv::kMropeHEnd, kv::kMropeWEnd);
}

// vision_desc of a snapshot whose config.json is `text`: "" when it is accepted, else its message.
std::string desc_refusal(const std::string& text) {
  const auto dir = std::filesystem::temp_directory_path() / "b70_vision_kernel_shapes_test";
  std::filesystem::create_directories(dir);
  std::ofstream(dir / "config.json", std::ios::binary) << text;
  try {
    runtime::vision::vision_desc(dir.string());
  } catch (const std::runtime_error& e) {
    return e.what();
  }
  return "";
}

void config_cases() {
  // Qwen3.8-27B's, Qwen3.8-Flash-Next's and Qwen4-35B-A3B's configs: the same rope_parameters
  const auto config = [](const std::string& vision, const std::string& rope) {
    return "{\"vision_config\": {" + vision + "}, \"text_config\": {\"rope_parameters\": {" + rope + "}}}";
  };
  const std::string shipped = "\"mrope_interleaved\": true, \"mrope_section\": [11, 11, 10], \"rope_theta\": 10000000";
  CHECK(desc_refusal(config("\"num_heads\": 16, \"spatial_merge_size\": 2", shipped)).empty());
  CHECK(desc_refusal("{\"vision_config\": {}}").empty());   // a config that names neither: transformers' defaults
  const auto expect = [](const std::string& what, const std::vector<std::string>& mentions) {
    for (const std::string& m : mentions)
      if (what.find(m) == std::string::npos) {
        std::fprintf(stderr, "expected a refusal mentioning \"%s\", got \"%s\"\n", m.c_str(), what.c_str());
        std::exit(1);
      }
    std::printf("  %s\n", what.substr(what.find(": ") + 2).c_str());
  };
  expect(desc_refusal(config("", "\"mrope_interleaved\": true, \"mrope_section\": [16, 24, 24]")),
         {"text_config.rope_parameters.mrope_section is [16, 24, 24]", "built for [11, 11, 10]", "MROPE_H_END 33"});
  expect(desc_refusal("{\"vision_config\": {}, \"rope_scaling\": {\"mrope_section\": [11, 10, 11]}}"),
         {"rope_scaling.mrope_section is [11, 10, 11]", "built for [11, 11, 10]"});
  expect(desc_refusal(config("", "\"mrope_interleaved\": false, \"mrope_section\": [11, 11, 10]")),
         {"text_config.rope_parameters.mrope_interleaved is false", "built for true"});
  expect(desc_refusal(config("\"num_heads\": 12", shipped)), {"vision_config.num_heads is 12", "built for 16"});
  expect(desc_refusal(config("\"spatial_merge_size\": 3", shipped)),
         {"vision_config.spatial_merge_size is 3", "built for 2"});
  std::printf("configs: the shipped rope_parameters accepted, other sections, heads and merges refused\n");
}

}  // namespace

int main(int argc, char** argv) {
  CHECK(argc == 2);
  g_dir = argv[1];
  source_cases();
  config_cases();
  std::printf("vision_kernel_shapes_test: ok\n");
  return 0;
}
