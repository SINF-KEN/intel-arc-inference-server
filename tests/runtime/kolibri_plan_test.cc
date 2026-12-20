// Kolibri-1's planner and launch counts as device-free arithmetic (runtime/kolibri/kolibri_sizes.h), on one card at
// the default and the trained context. Host only. Every number below is DERIVED from the descriptor (docs).
#include <cstdio>
#include <string>

#include "check.h"
#include "model/kolibri1.h"
#include "runtime/kolibri/kolibri_sizes.h"
#include "runtime/memory_plan.h"

int main() {
  namespace rk = runtime::kolibri;
  const model::Kolibri1Desc& d = model::kolibri1();

  // --- launches: 15 a layer, + embed + fold, + 4 at the head ------------------------------------------
  CHECK_EQ(rk::decode_launches(d), size_t(756));

  // --- the plan at the default and the trained context, int4 attention, int8 head --------------------------
  const uint32_t L = 262144;
  CHECK_EQ(d.trained_max_len, L);
  for (const uint32_t len : {runtime::kMinAutoMaxLen, L}) {
    for (const bool prefill : {false, true}) {
      const rk::DevicePlan p = rk::plan(d, len, /*int8_head=*/true, false, prefill);
      CHECK_EQ(p.weights, size_t(42234531840ull));
      CHECK_EQ(p.full_kv, size_t(10) * len * 512 * 2 * 2);   // 10 full layers x len x 512 x 2 B x (K, V)
      CHECK_EQ(p.rings, size_t(335544320ull));               // 40 sliding layers x 4096 x 512 x 2 B x (K, V)
      CHECK_EQ(p.rope, d.rope_table_bytes(len));
      CHECK_EQ(p.model, p.weights + p.rope);
      CHECK_EQ(p.kv, p.full_kv + p.rings);
      CHECK_EQ(p.prefill_scratch, prefill ? rk::prefill_sizes(d).total() : size_t(0));
    }
  }
  CHECK_EQ(rk::plan(d, L, true).rope, size_t(134217728ull));
  CHECK_EQ(rk::full_kv_bytes_per_pos(d), size_t(20480));
  CHECK_EQ(rk::ring_bytes_per_layer(d), size_t(8388608));
  CHECK_EQ(size_t(40) * rk::ring_bytes_per_layer(d), size_t(335544320ull));   // 335.5 MB

  // --- max_len and the fit on one card ------------------------------------------------------------------
  const size_t card = size_t(32530000000ull), reserve = size_t(runtime::kDefaultReserveGb * 1e9);
  // the whole model is 42.2 GB of weights: it fits no card at any context
  CHECK(!rk::fits_one_card(d, true, card, reserve));
  CHECK(!rk::fits_one_card(d, false, card, reserve));
  CHECK_EQ(rk::max_len_that_fits(d, true, card, reserve), 0u);
  CHECK_EQ(rk::max_len_that_fits(d, true, card, reserve, 0, true), 0u);
  model::Kolibri1Desc s5 = d;
  s5.layers = 5;
  CHECK(rk::fits_one_card(s5, false, card, reserve));
  CHECK(rk::fits_one_card(s5, false, card, reserve, true));
  model::Kolibri1Desc l30 = d;
  l30.layers = 30;
  CHECK(rk::fits_one_card(l30, false, card, reserve));
  CHECK(rk::fits_one_card(l30, true, card, reserve));
  CHECK(rk::fits_one_card(l30, true, card, reserve, true));
  // the 30-layer prefix (kolibri_partial_test) at the default and at the largest context that fits
  for (const bool prefill : {false, true}) {
    CHECK_EQ(rk::max_len_that_fits(l30, true, card, reserve, runtime::kMinAutoMaxLen, prefill), runtime::kMinAutoMaxLen);
    const uint32_t len = rk::max_len_that_fits(l30, true, card, reserve, 0, prefill);
    CHECK(len >= runtime::kMinAutoMaxLen && len <= L);
    CHECK(rk::plan(l30, len, true, false, prefill).total() + reserve <= card);
    if (len < L) CHECK(rk::plan(l30, len + runtime::kMaxLenQuantum, true, false, prefill).total() + reserve > card);
    std::printf("30 layers, int8 head%s: max_len %u on one card (derived)\n", prefill ? ", prefill" : "", len);
  }
  // the synthetic model's whole context fits; device bytes the planner reports
  for (const bool prefill : {false, true}) {
    const uint32_t len = rk::max_len_that_fits(s5, false, card, reserve, 0, prefill);
    CHECK_EQ(len, L);
    const std::string line = rk::describe(rk::plan(s5, len, false, false, prefill), s5, len, card, reserve);
    CHECK(line.find("one card") != std::string::npos);
    std::printf("%s\n", line.c_str());
  }
  // an empty group still allocates a line (a 3-layer prefix has no full layer)
  model::Kolibri1Desc s3 = d;
  s3.layers = 3;
  CHECK_EQ(rk::persistent_sizes(s3, 4096).full_k, size_t(64));

  // --- the prefill chunk -------------------------------------------------------------------
  // launches: 45 a layer + embed + fold
  CHECK_EQ(rk::prefill_chunk_launches(d), size_t(2252));
  CHECK_EQ(rk::prefill_chunk_launches(s5), size_t(2 + 5 * 45));
  CHECK_EQ(rk::kPrefillHeadLaunches, size_t(5));
  // the weight batches: 385 blocks (384 + the shared expert) in 512 MiB
  CHECK_EQ(rk::pf_block_gu_bytes(d), size_t(5242880));
  CHECK_EQ(rk::pf_block_dn_bytes(d), size_t(2621440));
  CHECK_EQ(rk::pf_batch_blocks_gu(d), 102u);
  CHECK_EQ(rk::pf_batch_blocks_dn(d), 204u);
  CHECK_EQ(rk::pf_batches_gu(d), 4u);
  CHECK_EQ(rk::pf_batches_dn(d), 2u);
  CHECK_EQ(rk::pf_tiles(d, 2048), 820u);
  CHECK_EQ(rk::pf_slabs(7168), 7u);
  CHECK_EQ(rk::pf_slabs(2560), 3u);
  CHECK_EQ(rk::pf_slab_width(2560, 2048), 512u);
  CHECK_EQ(rk::pf_ld(7168), 7168u);
  // the scratch (derived: the formula, term by term)
  {
    const rk::PrefillSizes ps = rk::prefill_sizes(d);
    const size_t C = 2048, R = size_t(820) * 32;
    CHECK_EQ(ps.resid, C * 2560 * 2);
    CHECK_EQ(ps.partials, C * 7168 * 4);
    CHECK_EQ(ps.slab, size_t(6144) * 1024 * 2);
    CHECK_EQ(ps.sumsq_r, size_t(20) * C * 4);
    CHECK_EQ(ps.attn_q, C * 6144 * 4);
    CHECK_EQ(ps.attn_out, C * 6144 * 2);
    CHECK_EQ(ps.logits, C * 512 * 4);
    CHECK_EQ(ps.routes, size_t(50) * C * 32 * 4);
    CHECK_EQ(ps.hdr, size_t(400) * 4);
    CHECK_EQ(ps.tiles, size_t(820) * 8);
    CHECK_EQ(ps.row_tok, R * 4);
    CHECK_EQ(ps.pair_row, C * 6 * 4);
    CHECK_EQ(ps.xg, R * 2560 * 2);
    CHECK_EQ(ps.h, R * 512 * 2);
    CHECK_EQ(ps.w, size_t(512) << 20);
    CHECK_EQ(ps.total(), size_t(904632800ull));
    std::printf("prefill scratch: %.3f GB (the 512 MiB weight batch its largest term; derived)\n",
                ps.total() / 1e9);
    // planned only when a run prefills
    CHECK_EQ(rk::plan(d, L, true).prefill_scratch, size_t(0));
    CHECK_EQ(rk::plan(s5, 4096, false, false, true).prefill_scratch,
             ps.total() - size_t(45) * C * 32 * 4);   // 5 layers' route rows, not 50
  }
  std::puts("kolibri_plan_test OK");
  return 0;
}
