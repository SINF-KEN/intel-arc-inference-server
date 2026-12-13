// host: the binaries Qwen3.8-Flash-Next's MTP lists bind - kernels::qwen4exp's
// block (verify_variants at M = 1..4, draft_variants, mtp_prefill_variants: the names runtime/qwen4exp/
// qwen4exp_capture.cc and qwen4exp_prefill.cc form) for both attention forms, both PLE scale forms, both head forms
// and both pre_fc_norm_hidden forms - against what the build
// makes: tests/CMakeLists.txt's B70_Q4EXP_MTP_KERNELS (src/kernels/CMakeLists.txt's block, `kernel_<name>`)
// then, after `--reused`, the names other blocks build that the lists bind by name (decode list, prefill
// binaries, Qwen3.8's argmax_stage1_M<2..4>). Every bound name is built; every binary of that block is bound (nothing
// dead). Then the launch counts the capture asserts (runtime::qwen4exp::verify_device_launches / draft_launches /
// mtp_prefill_launches) at 48 layers and the synthetic's 4, one card:
//   verify at M: the decode list at M (791 at 48 layers) + 2 on the PLE layer at M > 1 (q4_pf_ple's three for
//     q4_ple_block) + the head's KV pass 10 + M on the last device;
//   a draft step: 27, + 2 when it selects (step 0);
//   the prefill's head pass a chunk: 1 + 26 (just the _Y_NN when the chunk has no head row: pos 0, one id).
#include <cstdio>
#include <set>
#include <string>
#include <vector>

#include "check.h"
#include "kernels/qwen4exp_kernels.h"
#include "model/qwen4exp.h"
#include "runtime/qwen4exp/qwen4exp_sizes.h"

int main(int argc, char** argv) {
  namespace kq = kernels::qwen4exp;
  namespace rq = runtime::qwen4exp;
  std::set<std::string> block, reused;
  bool after = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--reused") {
      after = true;
      continue;
    }
    CHECK(a.rfind("kernel_", 0) == 0);
    (after ? reused : block).insert(a.substr(7));
  }
  CHECK(!block.empty() && !reused.empty());
  CHECK_EQ(kq::kMtpVerifyRows, rq::kVerifyRows);
  CHECK_EQ(rq::kVerifyRows, rq::kMaxDraft + 1);
  CHECK_EQ(kq::mtp_variant(1), std::string("q4_mtp_M1_SINGLE"));
  CHECK_EQ(kq::mtp_variant(2048, true), std::string("q4_mtp_M2048_SINGLE_PF"));
  // the verify lists' DEFERRED GDN step, one layer's pending rows a parity (one card 16 / 48 heads, tp 8 / 24)
  CHECK_EQ(kq::gdn_defer_variant(3), std::string("gdn_step_defer_M3_G1"));
  CHECK_EQ(kq::tp_gdn_defer_variant(4), std::string("gdn_step_defer_M4_GK8V24_G1"));
  {
    const model::Qwen4ExpDesc& f = model::qwen4exp();
    const model::Qwen4ExpDesc c = model::q4_tp_card(f, 0);
    CHECK_EQ(rq::gdn_pend_layer_bytes(f), kernels::gdn_pend_layer_bytes(16, 48));
    CHECK_EQ(rq::gdn_pend_layer_bytes(c), kernels::gdn_pend_layer_bytes(8, 24));
    CHECK_EQ(rq::gdn_pend_bytes(f, model::Q4Placement::one(f)), size_t(36) * 2 * 1073152);   // 77.3 MB
    CHECK_EQ(rq::gdn_pend_bytes(c, model::Q4Placement::one(c)), size_t(36) * 2 * 536576);
  }
  CHECK_EQ(kq::fc_variant(4), std::string("gemv_bf16_M4_K2560_N2560"));
  CHECK_EQ(kq::pf_ple_verify_variant(), std::string("q4_pf_ple_C4"));
  CHECK_EQ(kq::qkvg_m_variant(3, true), std::string("gemv_M3_K2560_N13312_S2_L0"));
  CHECK_EQ(kq::lm_head_m_variant(2, true), std::string("gemv_i8w_M2_K2560_N248320"));
  // the lists' rule (gemv_kind) - gemm_sm at M >= 2, gemv at M = 1
  CHECK_EQ(kq::qkvg_m_variant(3, true, kernels::gemv_kind(3)), std::string("gemm_sm_M3_K2560_N13312_S2_L0_mg"));
  CHECK_EQ(kq::qkvz_m_variant(2, kernels::gemv_kind(2)), std::string("gemm_sm_M2_K2560_N16384_S1_L0_mg_g256"));
  CHECK_EQ(kq::out_m_variant(4, kernels::gemv_kind(4)), std::string("gemm_sm_M4_K6144_N2560_S8_L0_mg"));
  CHECK_EQ(kq::lm_head_m_variant(2, true, kernels::gemv_kind(2)), std::string("gemm_sm_i8w_M2_K2560_N248320_wg"));
  CHECK_EQ(kq::qkvz_m_variant(1, kernels::gemv_kind(1)), std::string("gemv_M1_K2560_N16384_S1_L0"));
  CHECK_EQ(kq::qkvg_m_variant(2, false), std::string("gemv_bf16_M2_K2560_N13312"));   // the head's KV pass

  std::set<std::string> bound;
  const model::Qwen4ExpDesc& d = model::qwen4exp();
  for (bool ple_bf16 : {false, true})
    for (bool int8 : {false, true}) {
      for (unsigned M = 1; M <= kq::kMtpVerifyRows; ++M) {
        for (const std::string& v : kq::verify_variants(d, M, int8, ple_bf16)) bound.insert(v);
        // the tests' override binds gemv / gemv_i8w at M >= 2 (CaptureOptions::force_linear)
        for (const std::string& v : kq::verify_variants(d, M, int8, ple_bf16, kernels::LinearKind::Gemv))
          bound.insert(v);
      }
      for (const std::string& v : kq::draft_variants(int8)) bound.insert(v);
      bound.insert(kq::gdn_defer_runs_variant(kq::kMtpVerifyRows, 4));   // the list over several requests' verifies
      for (unsigned M = 2; M <= kq::kMtpVerifyRows; ++M)   // a draft step over several requests
        for (const std::string& v : kq::draft_rows_variants(M, int8, kernels::gemv_kind(M))) bound.insert(v);
      for (unsigned C : {kq::kPfC, kq::kPfCWide})   // both chunk sizes' head pass
        for (const std::string& v : kq::mtp_prefill_variants(C)) bound.insert(v);
    }
  for (const std::string& v : bound)
    if (!block.count(v) && !reused.count(v)) {
      std::fprintf(stderr, "the Qwen3.8-Flash-Next MTP lists bind %s, which no CMake block builds (B70_Q4EXP_MTP_KERNELS)\n",
                   v.c_str());
      return 1;
    }
  for (const std::string& b : block)
    if (!bound.count(b)) {
      std::fprintf(stderr, "%s is built by the MTP block but no MTP list binds it\n", b.c_str());
      return 1;
    }
  std::printf("names: %zu bound, %zu built by the MTP block, %zu reused by name\n", bound.size(), block.size(),
              reused.size());

  // The launch counts (derived).
  const model::Qwen4ExpDesc& full = model::qwen4exp();
  const model::Q4Placement one = model::Q4Placement::one(full);
  CHECK_EQ(rq::decode_launches(full, one), size_t(791));
  for (uint32_t M = 1; M <= rq::kVerifyRows; ++M) {
    const size_t want = 791 + (M > 1 ? 2 : 0) + 10 + M;
    CHECK_EQ(rq::verify_launches(full, one, M), want);
    std::printf("verify at M = %u: %zu launches at 48 layers on one card\n", M, rq::verify_launches(full, one, M));
  }
  const model::Qwen4ExpDesc d4 = rq::truncated(full, 4);
  CHECK_EQ(rq::decode_launches(d4, model::Q4Placement::one(d4)), size_t(76));
  CHECK_EQ(rq::verify_launches(d4, model::Q4Placement::one(d4), 1), size_t(76 + 11));
  CHECK_EQ(rq::verify_launches(d4, model::Q4Placement::one(d4), 4), size_t(76 + 2 + 14));
  CHECK_EQ(rq::draft_launches(true), size_t(32));
  CHECK_EQ(rq::draft_launches(false), size_t(29));
  CHECK_EQ(rq::draft_launches(true, true), size_t(31));   // a dense head: its MLP's 3 for the MoE's 4
  CHECK_EQ(rq::mtp_prefill_launches(d4, 0, 1), size_t(1));
  CHECK_EQ(rq::mtp_prefill_launches(d4, 0, 2048), size_t(26));
  CHECK_EQ(rq::mtp_prefill_launches(d4, 2048, 2048), size_t(26));
  CHECK_EQ(rq::mtp_prefill_rows(0, 2048), 2047u);
  CHECK_EQ(rq::mtp_prefill_rows(2048, 7), 7u);
  CHECK_EQ(rq::prefill_chunk_launches(d4, model::Q4Placement::one(d4), 0, 2048, false, true),
           rq::prefill_chunk_launches(d4, model::Q4Placement::one(d4), 0, 2048) + 26);
  std::printf("--layers 4: decode 76, verify at M = 1 / 4: %zu / %zu; a draft step 32 / 29 (step 0 / later); "
              "the prefill's head pass 26 a chunk\n", rq::verify_launches(d4, model::Q4Placement::one(d4), 1),
              rq::verify_launches(d4, model::Q4Placement::one(d4), 4));
  // an iteration at K drafts: K draft steps + the verify at M = K + 1 (K = 3 at 48 layers, one card, flash)
  const size_t it3 = rq::draft_launches(true) + 2 * rq::draft_launches(false) + rq::verify_launches(full, one, 4);
  std::printf("an iteration at K = 3 (48 layers, one card): %zu launches for up to 4 tokens (plain: 791 a token)\n", it3);
  std::puts("qwen4exp_mtp_names_test OK");
  return 0;
}
