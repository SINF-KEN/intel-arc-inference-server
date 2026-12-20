// flash_split_rule_test - the prompt pass's split rule on the host (runtime/prefill/attn.h): the span count, the span
// the rule takes at Qwen3.8's heads and a tp card's, the int8 forms it picks, and where the passes cut at the grid.
//
// A split chunk of C rows at `pos` runs one work-group a span of kFoldSpan keys over [0, pos + C), its partials in
// their own scratch (PrefillScratch::pf_split_buffer), planned for every span of the deepest chunk of kSplitMaxRows
// rows: PrefillScratchDims::sizes' pf_split holds them at the default and the trained context, one card and a tp card.
// The rule splits every chunk of at most kSplitMaxRows rows from kSplitMinPos at those heads, and never at any other.
#include <cstdint>
#include <cstdio>

#include "check.h"
#include "model/model_desc.h"
#include "runtime/buffer_sizes.h"
#include "runtime/prefill/attn.h"
#include "runtime/prefill/step.h"

using runtime::PrefillBackend;
using runtime::prefill::FlashSplit;
using runtime::prefill::kFoldSpan;

int main() {
  static_assert(kFoldSpan > 0 && kFoldSpan % 64 == 0);
  namespace pf = runtime::prefill;
  CHECK_EQ(pf::flash_split_count(0, 1, kFoldSpan), 1u);
  CHECK_EQ(pf::flash_split_count(kFoldSpan - 16, 16, kFoldSpan), 1u);   // the last key is span 0's last
  CHECK_EQ(pf::flash_split_count(kFoldSpan - 16, 17, kFoldSpan), 2u);
  CHECK_EQ(pf::flash_split_count(32768, 16, 2048), 17u);
  CHECK_EQ(pf::flash_split_count(32768, 16, 0), 1u);

  const model::ModelDesc& one = model::qwen38();
  const model::ModelDesc& tp = model::tp_card_desc(one, model::TpCrossing::Folded);
  model::ModelDesc other = one;   // heads no span-fold build is made for
  other.fa_q_heads = 16;
  other.fa_kv_heads = 2;
  CHECK(pf::flash_fold_heads(one) && pf::flash_fold_heads(tp) && !pf::flash_fold_heads(other));

  // {pos, C, the span the rule takes}: every chunk of at most kSplitMaxRows rows from 1024 keys, at any depth.
  struct Case {
    uint32_t pos, C, span;
  };
  const Case cases[] = {{4096, 16, kFoldSpan},   {4096, 64, kFoldSpan},   {4096, 128, kFoldSpan},
                        {32768, 16, kFoldSpan},  {32768, 64, kFoldSpan},  {32768, 128, kFoldSpan},
                        {131072, 16, kFoldSpan}, {131072, 64, kFoldSpan}, {131072, 128, kFoldSpan},
                        {262016, 128, kFoldSpan},
                        {1023, 16, 0},           {1024, 16, kFoldSpan},   {32768, 129, 0}};
  pf::set_flash_split_for_test(FlashSplit::Auto);
  for (const model::ModelDesc* d : {&one, &tp})
    for (const Case& c : cases) {
      const uint32_t span = pf::flash_split_span(*d, c.pos, c.C);
      std::printf("%u / %u heads, pos %6u, %3u rows: span %u (%u spans)\n", d->fa_q_heads, d->fa_kv_heads, c.pos, c.C,
                  span, pf::flash_split_count(c.pos, c.C, span));
      CHECK_EQ(span, c.span);
      // int8 KV: up to 64 rows the split reads the int8 rows in place; l0-int8 scores by int8 split or whole
      CHECK_EQ(pf::kv8_split_in_place(*d, c.pos, c.C), span != 0 && c.C <= 64);
      CHECK(pf::kv8_int8_scores(*d, PrefillBackend::L0Int8, c.pos, c.C));
      CHECK(!pf::kv8_int8_scores(*d, PrefillBackend::L0, c.pos, c.C));
      CHECK_EQ(pf::flash_split_span(other, c.pos, c.C), 0u);
      CHECK(!pf::kv8_int8_scores(other, PrefillBackend::L0Int8, c.pos, c.C));
    }
  // The planned partials hold the deepest split chunk's spans: the unnormalised O, m and l of every span of
  // [0, len) at kSplitMaxRows rows (attn.cc split_area), at 2048 and 4096-row caps, the default and trained context.
  for (const model::ModelDesc* d : {&one, &tp})
    for (const uint32_t len : {32768u, 65536u, 262144u})
      for (const uint32_t cap : {runtime::PrefillScratchDims::kCDefault, runtime::PrefillScratchDims::kCMax}) {
        const uint32_t C = pf::kSplitMaxRows, pos = len - C;
        const size_t n = pf::flash_split_count(pos, C, pf::flash_split_span(*d, pos, C));
        CHECK_EQ(n, size_t(len / kFoldSpan));
        CHECK(runtime::PrefillScratchDims::sizes(len, *d, cap).pf_split >= n * d->fa_q_heads * C * (256 + 2) * 4);
      }
  CHECK_EQ(runtime::PrefillScratchDims::sizes(65536, other, 2048).pf_split, size_t(0));
  // On: from pos 0 (one span), at most kSplitMaxRows rows; Off: never.
  pf::set_flash_split_for_test(FlashSplit::On);
  CHECK_EQ(pf::flash_split_span(one, 0, 16), kFoldSpan);
  CHECK_EQ(pf::flash_split_span(one, 32768, 128), kFoldSpan);
  CHECK_EQ(pf::flash_split_span(one, 32768, 129), 0u);
  pf::set_flash_split_for_test(FlashSplit::Off);
  CHECK_EQ(pf::flash_split_span(one, 32768, 16), 0u);
  pf::set_flash_split_for_test(FlashSplit::Auto);

  // The grid: l0 always, l0-int8 under --deterministic only; the flag leaves the split rule as it is.
  CHECK(pf::prefill_grid(PrefillBackend::L0) && !pf::prefill_grid(PrefillBackend::L0Int8));
  // The stall budget's floor: l0-int8's passes stay past the bf16 switch (704 rows, on the grid), none elsewhere.
  CHECK_EQ(pf::dense_pass_floor(PrefillBackend::L0Int8), 704u);
  CHECK_EQ(pf::dense_pass_floor(PrefillBackend::L0), 0u);
  CHECK(pf::dense_mlp_backend(PrefillBackend::L0Int8, 704) == PrefillBackend::L0Int8);
  pf::set_prefill_row_invariant(true);
  CHECK(pf::prefill_grid(PrefillBackend::L0) && pf::prefill_grid(PrefillBackend::L0Int8));
  CHECK_EQ(pf::flash_split_span(one, 32768, 16), kFoldSpan);
  CHECK_EQ(pf::dense_pass_floor(PrefillBackend::L0Int8), 0u);
  pf::set_prefill_row_invariant(false);
  std::puts("flash_split_rule_test OK");
  return 0;
}
