#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace runtime {
// A request's images, for its prompt pass and its decode: the Qwen family's (Qwen3.8-27B, Qwen3.8-Flash-Next,
// Qwen4-35B-A3B) positions and rows, Inkling 2 Mini's rows alone (pos empty, shift 0:
// runtime/inkling2/inkling2_media.h).
struct PromptMedia {
  // the rotary positions (t, h, w) of the request's tokens [0, pos.size()); a token p past them: p + shift on every axis.
  // Empty with shift 0: positions are the index (a text request, every request's state until set).
  std::vector<std::array<uint32_t, 3>> pos;
  int32_t shift = 0;
  // the embedding rows replaced: tokens [at, at + bf16.size() / hidden) take these bf16 rows instead of the table's -
  // the image's features themselves, shared with the server's kept features and every request that sends the image
  // (not copied: a request of 64 screenshots would otherwise hold another 540 MB).
  struct Rows {
    Rows() = default;
    Rows(uint32_t at, std::shared_ptr<const std::vector<uint16_t>> rows) : at(at), bf16(*rows), held(std::move(rows)) {}
    uint32_t at = 0;
    std::span<const uint16_t> bf16;   // *held
    std::shared_ptr<const std::vector<uint16_t>> held;
  };
  std::vector<Rows> rows;
};
}  // namespace runtime
