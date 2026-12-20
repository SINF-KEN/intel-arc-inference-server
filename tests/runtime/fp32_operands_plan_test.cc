// The int8 prompt pass's operands from fp32 (runtime/prefill/fp32_operands.h): host arithmetic only.
//
//   1. Qwen3.8-27B one card: --prefill-backend l0-int8 x --kv-cache bf16 / int8 x MTP on / off x the chunk caps 2048 /
//      4096, at the default 65536 and at --max-len auto (the largest that fits): the fp32 form's plan adds exactly
//      down's fp32 SwiGLU rows (chunk cap x 17408 x 4 B) to the int8 term, nothing else, the default plans them (the
//      down on, q38_down), and auto still starts - the positions it costs are printed;
//   2. Qwen3.8-27B tp card (folded crossing): the same combinations on tp_card_plan, the rows at the card's
//      max_k 9216 (down's 8704 zero-extended);
//   3. l0 plans are unchanged by the fp32 form (it is the int8 pass's only);
//   4. rotq_ref (the CPU reference every fp32-form kernel is byte-checked against): on bf16-valued rows the
//      per-row H_1024 form is pf_quant_had's arithmetic (pf_int8_test's mirror, written out again here), every
//      dequantised value within half a step of its rotated value, and H applied twice is block x the row;
//      on fp32 rows the words differ from the bf16-rounded row's (the change the fp32 forms make) and the
//      rows' quantisation error against the unrounded rotated row is not larger.
// Qwen4-35B-A3B, Flash-Next and Inkling plan in their own tests' *_fp32_operands twins (every mode, KV form and
// context those tests cover).
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "check.h"
#include "common/bf16.h"
#include "kernels/rotq_ref.h"
#include "model/model_desc.h"
#include "runtime/buffer_sizes.h"
#include "runtime/memory_plan.h"
#include "runtime/prefill/fp32_operands.h"
#include "runtime/prefill/int8_signs.h"
#include "runtime/prefill_backend.h"
#include "runtime/tp_plan.h"

namespace {
using runtime::KvCache;
using runtime::PrefillBackend;
namespace pf = runtime::prefill;

// memory_plan_test.cc's derived Qwen3.8 weights (the int8 head) and the MTP head; a card's half for tp.
constexpr size_t kQwenInt8Weights = 16812371968ull;
constexpr size_t kMtpWeights = 849451008ull;
constexpr size_t kTpCardWeights = 10560000000ull;
constexpr size_t kDevice = 32530000000ull;
constexpr size_t kReserve = size_t(runtime::kDefaultReserveGb * 1e9);
constexpr uint32_t kTrained = 262144;

// `fp32`: every operand from fp32 (B70_FP32_OPERANDS), else every one from bf16 rows (B70_FP32_OPS=none); after it the
// defaults again (the down on)
template <class F>
runtime::MemoryPlan with(bool fp32, F&& f) {
  pf::testing::set_fp32_operands(fp32);
  pf::testing::set_fp32_ops(fp32 ? pf::kFp32OpsAll : 0);
  runtime::MemoryPlan p = f();
  pf::testing::set_fp32_operands(false);
  pf::testing::set_fp32_ops(pf::kFp32OpsDefaults);
  return p;
}

void one_card() {
  const model::ModelDesc& q = model::qwen38();
  const uint32_t max_k = runtime::prefill_int8_max_k(q);
  CHECK_EQ(max_k, 17408u);
  for (const KvCache kv : {KvCache::Bf16, KvCache::Int8})
    for (const bool mtp : {false, true})
      for (const uint32_t cap : {runtime::PrefillScratchDims::kCDefault, runtime::PrefillScratchDims::kCMax}) {
        const runtime::PrefillPath path{true, PrefillBackend::L0Int8, cap};
        const size_t w = kQwenInt8Weights + (mtp ? kMtpWeights : 0);
        const runtime::MemoryPlan off = with(false, [&] { return runtime::plan(q, 65536, mtp, w, path, kv); });
        const runtime::MemoryPlan on = with(true, [&] { return runtime::plan(q, 65536, mtp, w, path, kv); });
        CHECK_EQ(on.int8 - off.int8, size_t(cap) * max_k * 4);
        CHECK_EQ(on.total() - off.total(), size_t(cap) * max_k * 4);
        // the default plans the down's fp32 rows (q38_down on), the only fp32 term of a Qwen3.8 plan
        CHECK_EQ(runtime::plan(q, 65536, mtp, w, path, kv).total(), on.total());
        const uint32_t L0 = with(false, [&] {
          runtime::MemoryPlan p;
          p.max_len = runtime::max_len_that_fits(q, mtp, w, kDevice, kReserve, kTrained, path, kv);
          return p;
        }).max_len;
        const uint32_t L1 = with(true, [&] {
          runtime::MemoryPlan p;
          p.max_len = runtime::max_len_that_fits(q, mtp, w, kDevice, kReserve, kTrained, path, kv);
          return p;
        }).max_len;
        CHECK(L1 >= runtime::kMinAutoMaxLen && L1 <= L0);
        const runtime::MemoryPlan at = with(true, [&] { return runtime::plan(q, L1, mtp, w, path, kv); });
        CHECK(at.total() + kReserve <= kDevice);
        std::printf("one card, kv %s, %s, chunk cap %u: +%.3f GB, --max-len auto %u -> %u\n",
                    kv == KvCache::Int8 ? "int8" : "bf16", mtp ? "MTP" : "no MTP", cap,
                    double(on.int8 - off.int8) / 1e9, L0, L1);
        // the l0 pass plans no int8 scratch in either form
        const runtime::PrefillPath l0{true, PrefillBackend::L0, cap};
        CHECK_EQ(with(true, [&] { return runtime::plan(q, 65536, mtp, w, l0, kv); }).total(),
                 with(false, [&] { return runtime::plan(q, 65536, mtp, w, l0, kv); }).total());
      }
}

void tp_card() {
  const model::TpCrossing c = model::TpCrossing::Folded;
  const model::ModelDesc& card = model::tp_card_desc(model::qwen38(), c);
  const uint32_t max_k = runtime::prefill_int8_max_k(card);
  CHECK_EQ(max_k, 9216u);
  for (const KvCache kv : {KvCache::Bf16, KvCache::Int8})
    for (const bool mtp : {false, true})
      for (const uint32_t len : {65536u, kTrained})
        for (const uint32_t cap : {runtime::PrefillScratchDims::kCDefault, runtime::PrefillScratchDims::kCMax}) {
          const runtime::PrefillPath path{true, PrefillBackend::L0Int8, cap};
          const auto card_plan = [&] { return runtime::tp_card_plan(card, c, len, kTpCardWeights, kv, path, mtp); };
          const runtime::MemoryPlan off = with(false, card_plan), on = with(true, card_plan);
          CHECK_EQ(on.total() - off.total(), size_t(cap) * max_k * 4);
          CHECK_EQ(card_plan().total(), on.total());   // the default: the down on
          CHECK(on.total() + kReserve <= kDevice);
          std::printf("tp card, kv %s, %s, %u positions, chunk cap %u: %.3f GB (+%.3f)\n",
                      kv == KvCache::Int8 ? "int8" : "bf16", mtp ? "MTP" : "no MTP", len, cap, on.total() / 1e9,
                      double(on.total() - off.total()) / 1e9);
        }
}

// pf_quant_had's arithmetic on bf16 rows, as pf_int8_test.cc's quant_case mirrors it (its own loop, not rotq_ref's)
float bf16_row_form(const std::vector<float>& x, const std::vector<float>& sgn, std::vector<int8_t>& q) {
  std::vector<float> r(x.size());
  for (size_t k = 0; k < x.size(); ++k) r[k] = x[k] * sgn[k];
  for (size_t b = 0; b < r.size(); b += 1024)
    for (uint32_t h = 1; h < 1024; h <<= 1)
      for (uint32_t i = 0; i < 1024; i += 2 * h)
        for (uint32_t j = i; j < i + h; ++j) {
          const float a = r[b + j], c = r[b + j + h];
          r[b + j] = a + c;
          r[b + j + h] = a - c;
        }
  float amax = 0.0f;
  for (float& v : r) {
    v *= (1.0f / 32.0f);
    amax = std::fmax(amax, std::fabs(v));
  }
  const float scale = amax / 127.0f, iv = scale == 0.0f ? 0.0f : 1.0f / scale;
  for (size_t k = 0; k < r.size(); ++k) q[k] = rotq_ref::sat_rte(r[k] * iv);
  return scale;
}

void reference() {
  constexpr uint32_t K = 5120;
  const std::vector<float> sgn = pf::int8_signs(K);
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  double err_f32 = 0, err_b16 = 0;
  size_t differ = 0;
  for (int row = 0; row < 16; ++row) {
    std::vector<float> f(K), b(K);
    for (uint32_t k = 0; k < K; ++k) {
      f[k] = nd(rng) * (k % 997 == 0 ? 40.0f : 1.0f);   // a few outlier channels
      b[k] = common::bf16_to_f32(common::f32_to_bf16(f[k]));
    }
    // bf16-valued rows: the reference is pf_quant_had's bytes
    std::vector<int8_t> q0(K), q1(K);
    const float s0 = bf16_row_form(b, sgn, q0);
    const float s1 = rotq_ref::dense_row(b.data(), K, K, 1024, 1.0f / 32.0f, sgn.data(), q1.data());
    CHECK_EQ(s0, s1);
    CHECK(q0 == q1);
    // the fp32 row: within half a step of its rotated value, and the words the change makes
    std::vector<float> r(f);
    rotq_ref::rotate(r, 1024, 1.0f / 32.0f, sgn.data());
    std::vector<int8_t> qf(K);
    const float sf = rotq_ref::quant_row(r, qf.data());
    for (uint32_t k = 0; k < K; ++k) {
      CHECK(std::fabs(qf[k] * sf - r[k]) <= 0.5f * sf * (1.0f + 1e-5f));
      err_f32 += double(qf[k] * sf - r[k]) * (qf[k] * sf - r[k]);
      err_b16 += double(q1[k] * s1 - r[k]) * (q1[k] * s1 - r[k]);
      differ += qf[k] != q1[k];
    }
  }
  std::printf("rotq_ref: H_1024 rows, fp32 against bf16-rounded input: %zu of %u words differ, squared error %.4g "
              "against %.4g\n", differ, 16 * K, err_f32, err_b16);
  CHECK(differ > 0);
  CHECK(err_f32 <= err_b16);
  // H applied twice: block x the row (exact on small integers)
  for (const uint32_t block : {128u, 256u, 1024u}) {
    std::vector<float> v(2 * block), w;
    for (size_t k = 0; k < v.size(); ++k) v[k] = float(int(k % 7) - 3);
    w = v;
    rotq_ref::rotate(w, block, 1.0f, nullptr);
    rotq_ref::rotate(w, block, 1.0f, nullptr);
    for (size_t k = 0; k < v.size(); ++k) CHECK_EQ(w[k], v[k] * float(block));
  }
  // the 64-value groups: each group's own scale, its largest value at +-127
  std::vector<float> g(256);
  for (size_t k = 0; k < g.size(); ++k) g[k] = nd(rng);
  std::vector<int8_t> gq(256);
  float gs[4];
  rotq_ref::quant_g64(g, gq.data(), gs);
  for (int t = 0; t < 4; ++t) {
    int top = 0;
    for (int i = 0; i < 64; ++i) top = std::max(top, std::abs(int(gq[64 * t + i])));
    CHECK_EQ(top, 127);
  }
}
}  // namespace

int main() {
  one_card();
  tp_card();
  reference();
  std::printf("fp32_operands_plan_test: OK\n");
  return 0;
}
