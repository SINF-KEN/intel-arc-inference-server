#pragma once
// --parallel auto's decisions before the load, from the checkpoint's config.json: whether a Qwen3.8 model and
// the asked context fit one card, whether b70-serve takes tensor parallel, and whether l0-int8 runs on the
// int8 context.
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>

#include "common/json.h"

#include "cli/max_len.h"
#include "loader/loader.h"
#include "loader/mtp_layout.h"
#include "model/model_desc.h"
#include "runtime/memory_plan.h"
#include "runtime/pipeline_plan.h"

namespace cli {

// whether l0-int8 on the checkpoint at `path` runs on the int8 context (cli::int8_pass_kv) - a dense model.
// Read before any device from config.json's architectures[0]; a path or config that does not read counts as dense
// (the load reports it by name), an architecture the Qwen family does not know (Flash-Next, Kolibri: their own flows
// decide l0-int8) as not.
inline bool int8_context_model(const std::string& path) {
  std::string snap;
  try {
    snap = loader::resolve_snapshot(path);
  } catch (const std::exception&) {
    return true;
  }
  std::ifstream f(snap + "config.json");
  if (!f) return true;
  std::stringstream ss;
  ss << f.rdbuf();
  const common::json::Value config = common::json::parse(ss.str());
  const common::json::Value* archs = config.find("architectures");
  if (!archs || !archs->is_array() || archs->arr().empty() || !archs->arr()[0].is_string()) return true;
  try {
    (void)model::desc_for_architecture(archs->arr()[0].str());
    return true;
  } catch (const std::exception&) {
    return false;
  }
}

// The zero-config cleanup's `--parallel auto` for the Qwen family (Qwen3.8): one card
// when the model and the asked context fit it, else tensor parallel. Decided before the load, from the
// checkpoint's descriptor (config.json architectures[0]) and the planner's weight model
// (runtime::pp_weights at the int8 head, plus the MTP head when it loads); `--max-len auto` asks for
// runtime::kMinAutoMaxLen, the smallest context auto plans (it then gives the card's largest). The
// load-time plan (cli::settle) holds an explicit length to the real bytes and refuses with its
// breakdown, so an estimate a little off costs a clear message, never a wrong run. `vision_bytes`: b70-serve's
// --vision tower, which one card holds beside the model (cli::VisionSide::planned_bytes; 0 without it).
inline bool fits_one_card(const std::string& snapshot_dir, const MaxLenArg& max_len, bool mtp, runtime::KvCache kv,
                          const runtime::PrefillPath& pf, size_t card_bytes, size_t reserve, size_t vision_bytes) {
  std::ifstream f(snapshot_dir + "config.json");
  if (!f) return true;   // the load reports the checkpoint's problem by name
  std::stringstream ss;
  ss << f.rdbuf();
  const common::json::Value config = common::json::parse(ss.str());
  const common::json::Value* archs = config.find("architectures");
  if (!archs || !archs->is_array() || archs->arr().empty() || !archs->arr()[0].is_string()) return true;
  const model::ModelDesc& d = model::desc_for_architecture(archs->arr()[0].str());
  const size_t weights =
      runtime::pp_weights(d, model::WeightKind::Int8).total() + (mtp ? loader::mtp_head_bytes(d) : 0);
  const uint32_t len = max_len.is_auto ? runtime::kMinAutoMaxLen : max_len.value;
  const runtime::MemoryPlan p = runtime::plan(d, len, mtp, weights, pf, kv);
  return p.total() + reserve + vision_bytes <= card_bytes;
}

// applied after the tensor-parallel bars: --parallel auto's tensor-parallel choice for b70-serve -
// Qwen3.8 (config.json's architectures[0]) on two or four visible B70s (the hardware gate holds each pair to peer access both
// ways), when the context is auto and nothing asked is something TP does not run (`blocked`: the l0-int8 prefill;
// --spec dflash serves tp beside its drafter). An asked --max-len keeps auto's one-card / tp rule; --max-num-seqs
// above 1 never comes here (replica or one card's slots: cli::resolve_max_num_seqs).
// ON since 2026-11-10: the speed bar holds (1.46x / 1.47x) and the f32-judged
// twin count finds TP no worse than one card's own paths per divergence
// (0.30 against 0.55 rejected) and on every path; the remaining divergences are roundings one card shows too.
inline constexpr bool kTpAuto = true;
inline bool tp_auto(const std::string& snapshot_dir, const MaxLenArg& max_len, uint32_t cards, bool blocked) {
  if (!kTpAuto || (cards != 2 && cards != 4) || !max_len.is_auto || blocked) return false;
  std::ifstream f(snapshot_dir + "config.json");
  if (!f) return false;
  std::stringstream ss;
  ss << f.rdbuf();
  const common::json::Value config = common::json::parse(ss.str());
  const common::json::Value* archs = config.find("architectures");
  return archs && archs->is_array() && !archs->arr().empty() && archs->arr()[0].is_string() &&
         archs->arr()[0].str() == "Qwen3_5ForConditionalGeneration";
}

}  // namespace cli
