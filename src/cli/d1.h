#pragma once
// d1-Omni-2B (LFM3's text model, one pass a request, no decode) in b70-decode and b70-serve: the checkpoint test, the
// bench of b70-decode --bench (the route of b70-serve: cli/d1_serve.h).
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <print>
#include <stdexcept>
#include <string>
#include <vector>

#include "l0/context.h"
#include "loader/snapshot.h"
#include "model/lfm3.h"
#include "runtime/lfm3/lfm3_pass.h"

namespace cli::d1 {

inline bool is_d1(const std::string& path) {
  try {
    const auto dir = loader::resolve_snapshot(path);
    return model::is_lfm3_model_type(loader::model_type_of(loader::read_json(dir + "config.json")));
  } catch (const std::exception&) {
    return false;
  }
}

// A sequence of `len` tokens: `questions` questions of q tokens each after the state (q = len / (2 x questions), at
// most 32), every question's last row through the head at kAsked ids (a choice of 26 options in two forms, d1's
// readout: A and " A"); ids drawn below the vocabulary.
inline constexpr uint32_t kAsked = 52;
inline runtime::lfm3::Sequence synthetic(uint32_t len, uint32_t questions, uint32_t vocab) {
  runtime::lfm3::Sequence s;
  const uint32_t q = std::max(1u, std::min(32u, len / (2 * questions)));
  s.state_len = len - q * questions;
  uint64_t r = 0x9E3779B97F4A7C15ull;
  for (uint32_t t = 0; t < len; ++t) {
    r ^= r << 13;
    r ^= r >> 7;
    r ^= r << 17;
    s.ids.push_back(uint32_t(r % vocab));
    s.question.push_back(t < s.state_len ? -1 : int32_t((t - s.state_len) / q));
  }
  for (uint32_t j = 0; j < questions; ++j) s.head_rows.push_back(s.state_len + (j + 1) * q - 1);
  s.slot_rows = s.head_rows;
  std::vector<uint32_t> asked;
  for (uint32_t i = 0; i < kAsked; ++i) asked.push_back(uint32_t((0x9E3779B9ull * (i + 1)) % vocab));
  s.head_ids.assign(questions, asked);
  return s;
}

// --prefill-backend l0-int8 on d1: the model's W8A8 export (loader::lfm3_w8a8_source) in place of the bf16 linears.
inline bool w8a8(bool given, const std::string& backend) {
  if (given && backend != "l0" && backend != "l0-int8")
    throw std::runtime_error("--prefill-backend expects l0 or l0-int8, got '" + backend + "'");
  return given && backend == "l0-int8";
}

// b70-decode d1 --bench --prefill-length a,b,...: each length with 1 and 16 questions, a warm-up pass and the median of
// five, the head included; ms and tokens/s a row. With B70_PREFILL_PROFILE=2 one more pass a length (1 question) prints
// its launches by stage and entry and a "pp:" line (tools/probe/step_budget.py --prompt --model d1-omni-2b).
inline int bench(const std::string& path, const std::vector<uint32_t>& lens, bool w8a8) {
  l0::Context ctx(0);
  runtime::lfm3::Pass pass(ctx, path, w8a8);
  std::print("{} on {}: {:.2f} GB of weights, {}\n", pass.desc().name, ctx.name(), pass.weight_bytes() / 1e9,
             w8a8 ? "W8A8" : "bf16");
  std::print("| tokens | questions | ms | tokens/s |\n|---|---|---|---|\n");
  for (uint32_t len : lens.empty() ? std::vector<uint32_t>{200, 1024, 4096} : lens)
    for (uint32_t questions : {1u, 16u}) {
      const runtime::lfm3::Sequence s = synthetic(len, questions, pass.desc().vocab);
      (void)pass.run(s);
      std::vector<double> ms;
      for (int i = 0; i < 5; ++i) ms.push_back(pass.run(s).ms);
      std::sort(ms.begin(), ms.end());
      std::print("| {} | {} | {:.2f} | {:.0f} |\n", len, questions, ms[2], len / ms[2] * 1e3);
    }
  const char* prof = std::getenv("B70_PREFILL_PROFILE");
  if (prof == nullptr || std::string(prof) != "2") return 0;
  for (uint32_t len : lens.empty() ? std::vector<uint32_t>{200, 1024, 4096} : lens) {
    const runtime::lfm3::Answer a = pass.run(synthetic(len, 1, pass.desc().vocab));
    std::print("  per-launch trace (B70_PREFILL_PROFILE=2): stage, entry, launches, L0_gpu_ms\n");
    size_t n = 0;
    for (const auto& [key, e] : a.profile) {
      std::print("    {:<13} {:<36} {:8d} {:10.3f}\n", key.first, key.second, e.first, e.second);
      n += e.first;
    }
    std::print("pp: {} ids in {:.2f} ms (chunk {}, PROFILED), {} L0 launches\n", len, a.ms, len, n);
  }
  return 0;
}

}  // namespace cli::d1
