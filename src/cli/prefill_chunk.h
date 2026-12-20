#pragma once
// --prefill-chunk's value (b70-decode, b70-serve): the prompt pass's chunk width, "auto" (the planner's choice, 0 here),
// a number of rows, or a count of 1024 rows with a k (4k, 8k, 16k).
#include <cstdint>
#include <stdexcept>
#include <string>

#include "cli/flags.h"

namespace cli {

inline uint32_t parse_prefill_chunk(const std::string& v) {
  const std::string bad = "--prefill-chunk expects auto, 4k, 8k, 16k or a number of rows, got '" + v + "'";
  if (v == "auto") return 0;
  const bool k = !v.empty() && (v.back() == 'k' || v.back() == 'K');
  const std::string digits = k ? v.substr(0, v.size() - 1) : v;
  if (digits.empty() || digits.find_first_not_of("0123456789") != std::string::npos || digits.size() > 7)
    throw std::runtime_error(bad);
  const uint64_t rows = std::stoull(digits) * (k ? 1024 : 1);
  if (rows == 0 || rows > 0xFFFFFFFFull) throw std::runtime_error("--prefill-chunk " + v + " is not a chunk width");
  return uint32_t(rows);
}

// The width asked: 0 when the flag is absent or auto.
inline uint32_t prefill_chunk_asked(const flags::Arg<std::string>& a) { return a.given ? parse_prefill_chunk(a.value) : 0; }

}  // namespace cli
