#pragma once
#include <span>
#include <vector>

#include "runtime/inkling2/inkling2_sizes.h"

namespace runtime::inkling2 {

struct PrefillChunk {
  uint32_t position, rows;
  std::span<const model::Inkling2Visit> visits;
};

// The caller records all visits of each chunk in order before the next chunk.
// The descriptor must outlive the returned walk. `room`: the rows the scratch holds (0: cap). Where it is wider than
// cap (tp below 8,192 ids cuts 2,048-row chunks on the 4,096-row scratch), up to kPrefillTailRows
// rows past the last whole chunk run inside the last one instead of as a chunk of their own. Measured: one card, a
// tail past 2,048 ids 64 rows 520.8 -> 479.4 ms, 128 548.9 -> 508.9, 256 551.5 -> 507.8, 1 row level (471.3 ->
// 472.6); tp 4,352 ids 733.3 -> 683.0 ms, 4,097 level (664.0 -> 662.8). A hooked
// prompt pass (the prefix cache) cuts at its snapshot points instead (runtime::prefill_chunk_rows).
inline constexpr uint32_t kPrefillTailRows = 256;
std::vector<PrefillChunk> prefill_chunks(const model::Inkling2Desc& desc, uint32_t position,
                                        uint32_t rows, uint32_t cap, uint32_t room = 0)
    pre(cap > 0 && cap <= kPrefillRowsMax && room <= kPrefillRowsMax)
    pre(rows > 0 && position < model::Inkling2Desc::trained_max_len &&
        rows <= model::Inkling2Desc::trained_max_len - position)
    pre(desc.visits.size() == model::Inkling2Desc::visit_count);

// a full visit's prompt attention over `rows` rows at `pos`, in this many key spans (split-K; 1: one walk).
// The PAIR grid is ceil(rows / 16) x 8 kv heads work-groups; under half of kSplitGroups the keys split towards
// kSplitGroups work-groups, a span at least kSplitKeys keys.
inline constexpr uint32_t kSplitGroups = 256, kSplitKeys = 4096;
constexpr uint32_t attention_spans(uint32_t rows, uint32_t pos) {
  const uint32_t groups = (rows + 15) / 16 * model::Inkling2Desc::kv_heads;
  if (groups >= kSplitGroups / 2) return 1;
  const uint32_t want = (kSplitGroups + groups - 1) / groups, most = pos / kSplitKeys;
  return want < most ? want : most > 1 ? most : 1;
}

// tp: a `--parallel tp` card's (its heads' and experts' widths, the all-reduce's part and landing).
PrefillSizes prefill_sizes(uint32_t max_len, uint32_t rows, bool draft, const Tp& tp = {}, bool dflash = false)
    pre(max_len > 0 && max_len <= model::Inkling2Desc::trained_max_len)
    pre(rows > 0 && rows <= kPrefillRowsMax);

}  // namespace runtime::inkling2
