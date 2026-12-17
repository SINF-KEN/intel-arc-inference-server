#pragma once
// a Qwen3.8-Flash-Next engine on one card for the card tests (qwen4exp_decode_test, qwen4exp_golden_test,
// qwen4exp_partial_test) - the CLI's flow (cli/qwen4exp_decode.h) without its argument parsing: the descriptor from
// the checkpoint, the placement, the load straight onto the card (the PLE table pinned in host USM), the engine.
// kolibri_rig.h's arrangement; the two-card tests open the second card here too (open(r, 2)).
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "l0/context.h"
#include "loader/qwen4exp_loader.h"
#include "loader/qwen4exp_ple.h"
#include "loader/snapshot.h"
#include "runtime/qwen4exp/qwen4exp_engine.h"
#include "runtime/qwen4exp/qwen4exp_sizes.h"

namespace qwen4exp_rig {

struct Options {
  uint32_t max_len = 16384;
  bool int8_head = false;
  uint32_t layers = 0;  // development mode (0: the checkpoint's)
  bool debug_tap = false;
  uint32_t timeout_ms = 60000;
  uint32_t prefill_timeout_ms = 120000;   // a prefill chunk's bound (PipelineOptions::prefill_timeout_ms)
  bool mtp = false;     // load the MTP head (its bf16 experts RTN int4 g64 at load) - the verify / draft lists
  // the verify lists' linear override (Auto: gemm_sm at M >= 2; Gemv: the earlier gemv / gemv_i8w)
  runtime::LinearForce force_linear = runtime::LinearForce::Auto;
  bool per_row_moe = false;   // CaptureOptions::force_per_row_moe
  bool eight_rows = false;    // CaptureOptions::eight_rows: the head's engine also captures the 8-row lists
  uint32_t pf_rows = runtime::qwen4exp::kPfC;   // the prefill scratch's chunk rows (Q4LoadedModel::pf_rows)
  bool kv8 = false;     // the int8 KV cache (--kv-cache int8, Qwen4ExpDesc::kv8)
  uint32_t seqs = 1;    // the requests' state the engine holds (Qwen4ExpDesc::seqs)
  uint32_t pool_pages = 0;   // with seqs > 1, the KV page pool's pages (Qwen4ExpDesc::pool_pages; 0: the default)
  const runtime::qwen4exp::ExpertTier* tier = nullptr;   // the expert tier (null: every expert resident)
  bool pf_int8 = false; // the l0-int8 prompt pass (--prefill-backend l0-int8, Qwen4ExpDesc::pf_int8)
  bool hc_slabs = false;   // the hyper-connection slabs made at load (Q4LoadedModel::hc_slab_bytes at hc_slab_plan)
  bool ple_ssd = false;    // --n-gram-location ssd: the PLE table's q rows read from the drive (Q4LoadedModel::ple_reader)
};

struct Rig {
  std::unique_ptr<l0::Context> c0, c1;
  std::vector<l0::Context*> ctx;
  std::unique_ptr<runtime::qwen4exp::Qwen4ExpEngine> eng;
};

// The snapshot `arg` resolves to when it is a qwen4_exp checkpoint WITH its PLE int8 file (a model with PLE layers),
// else "" (the caller SKIPs, 77) - `why` says what was missing.
inline std::string qwen4exp_snapshot(const std::string& arg, std::string* why = nullptr) {
  try {
    const std::string s = loader::resolve_snapshot(arg);
    if (!loader::is_qwen4exp_checkpoint(s)) {
      if (why) *why = s + " is not model_type qwen4_exp";
      return "";
    }
    if (loader::qwen4exp_checkpoint_desc(s).has_ple())
      loader::q4_ple_dir(s);   // throws naming the converter's command when the PLE file is absent
    return s;
  } catch (const std::exception& e) {
    if (why) *why = e.what();
    return "";
  }
}

// Contexts are opened once per process and reused (the caller keeps the Rig alive across engines).
inline void open(Rig& r, uint32_t devices) {
  if (!r.c0) r.c0 = std::make_unique<l0::Context>(0u);
  if (devices == 2 && !r.c1) r.c1 = std::make_unique<l0::Context>(*r.c0, 1u);
  r.ctx = {r.c0.get()};
  if (devices == 2) r.ctx.push_back(r.c1.get());
}

inline void build(Rig& r, const std::string& snap, const Options& o) {
  r.eng.reset();
  open(r, 1);
  const model::Qwen4ExpDesc d = loader::qwen4exp_checkpoint_desc(snap, o.layers, o.kv8, o.pf_int8);
  const model::Q4Placement p = model::Q4Placement::one(d);
  loader::Q4LoadedModel m = loader::load_qwen4exp(r.ctx, snap, o.max_len, p,
                                                  o.int8_head ? loader::LmHeadForm::Int8 : loader::LmHeadForm::Checkpoint,
                                                  o.layers, o.mtp, o.tier, nullptr, o.pf_rows, o.kv8, o.ple_ssd, o.pf_int8);
  runtime::PipelineOptions po;
  po.timeout_ms = o.timeout_ms;
  po.prefill_timeout_ms = o.prefill_timeout_ms;
  runtime::CaptureOptions cap;
  cap.force_linear = o.force_linear;
  cap.force_per_row_moe = o.per_row_moe;
  cap.eight_rows = o.eight_rows;
  m.desc.seqs = o.seqs;
  m.desc.pool_pages = o.pool_pages;
  if (o.hc_slabs)
    for (const loader::Q4DevicePart& part : m.parts)
      m.hc_slab_bytes[part.device] = runtime::qwen4exp::hc_slab_plan(m.desc, part.first, part.end).bytes;
  r.eng = std::make_unique<runtime::qwen4exp::Qwen4ExpEngine>(*r.c0, std::move(m), o.max_len, o.debug_tap, po, cap);
}

// The ids of a whitespace-separated file, each < vocab.
inline std::vector<uint32_t> read_ids(const std::string& p, uint32_t vocab) {
  std::vector<uint32_t> ids;
  FILE* f = std::fopen(p.c_str(), "r");
  if (!f) return ids;
  long long v;
  while (std::fscanf(f, "%lld", &v) == 1)
    if (v >= 0 && v < (long long)vocab) ids.push_back(uint32_t(v));
  std::fclose(f);
  return ids;
}

// Every state a replay leaves that the next one reads or a gate compares - per layer, in layer order: the route rows, the selections and their diagnostics, every layer's persistent bytes (KV, the
// compressed keys and tail rings, the GDN state and conv rings, the PLE rings), the PLE ids.
struct State {
  std::vector<float> logits;
  std::vector<uint32_t> routes;
  std::vector<std::vector<uint32_t>> selections;   // per QSA layer
  std::vector<float> diag;
  std::vector<std::vector<uint8_t>> layers;
  std::vector<uint64_t> ple_ids;
  bool operator==(const State& o) const {
    return logits == o.logits && routes == o.routes && selections == o.selections && diag == o.diag &&
           layers == o.layers && ple_ids == o.ple_ids;
  }
};
inline State read_state(runtime::qwen4exp::Qwen4ExpEngine& e) {
  const model::Qwen4ExpDesc& d = e.model().desc;
  State s;
  s.logits = e.read_logits();
  s.routes = e.read_routes();
  for (uint32_t l = 0; l < d.layers; ++l)
    if (d.is_qsa(l)) s.selections.push_back(e.read_selection(l));
  s.diag = e.read_selection_diag();
  for (uint32_t l = 0; l < d.layers; ++l) s.layers.push_back(e.read_layer_state(l));
  s.ple_ids = e.read_ple_ids();
  return s;
}
// The first part of two States that differs, or "" when none does.
inline std::string first_difference(const State& a, const State& b) {
  if (a.logits != b.logits) return "logits";
  if (a.routes != b.routes) return "route rows";
  for (size_t i = 0; i < a.selections.size() && i < b.selections.size(); ++i)
    if (a.selections[i] != b.selections[i]) return "the selection of QSA layer #" + std::to_string(i);
  if (a.diag != b.diag) return "the selection diagnostics";
  for (size_t l = 0; l < a.layers.size() && l < b.layers.size(); ++l)
    if (a.layers[l] != b.layers[l]) return "layer " + std::to_string(l) + "'s persistent state";
  if (a.ple_ids != b.ple_ids) return "the PLE ids";
  return a == b ? "" : "the shapes";
}

}  // namespace qwen4exp_rig
