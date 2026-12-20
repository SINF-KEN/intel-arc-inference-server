#pragma once
#include <charconv>
#include <string>

namespace kernels {

// A number in a compile-time table check's message (std::to_string is not constexpr).
constexpr std::string decimal(unsigned long long v) {
  char b[20];
  return std::string(b, std::to_chars(b, b + sizeof b, v).ptr);
}

}  // namespace kernels
