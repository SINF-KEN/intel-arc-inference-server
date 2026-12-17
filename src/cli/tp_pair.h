#pragma once
// One tensor-parallel pair of cards serving Qwen3.8: both cards' slices loaded, the context and KV pool planned on
// both, runtime::TpEngine over them (with the split DFlash drafter when asked) and the slots engine over its requests.
// b70-serve --parallel tp builds one; --parallel replica-tp builds two behind cli::ReplicaEngine.
#include <array>
#include <memory>
#include <print>
#include <stdexcept>
#include <string>
#include <vector>

#include "cli/dflash_args.h"
#include "cli/max_len.h"
#include "cli/pipeline_serve_adapter.h"
#include "cli/slots_engine.h"
#include "cli/stdout_to_stderr.h"
#include "cli/tp_dflash.h"
#include "l0/context.h"
#include "loader/loader.h"
#include "model/qwen35.h"
#include "runtime/dflash/tp_dflash_drafter.h"
#include "runtime/memory_plan.h"   // runtime::less_vision
#include "runtime/tp_engine.h"
#include "runtime/tp_plan.h"
#include "runtime/vram_bars.h"

namespace cli {

// --vision on the Qwen3.8 serve path: the checkpoint whose tower and image processor run (empty: no images),
// the largest and the smallest image, and the tower's bytes on card 0 (cli::VisionSide::planned_bytes) - kept off
// card 0 by every plan.
struct QwenVision {
  std::string dir;
  uint32_t max_pixels = 0, min_pixels = 0;   // 0: the checkpoint's own smallest image
  size_t bytes = 0;
};

struct TpServe {
  QwenVision vision;   // the tower on the pair's first card (bytes 0: none there)
  runtime::PrefillBackend backend = runtime::PrefillBackend::L0;
  std::string snapshot_dir;
  cli::MaxLenArg max_len_arg;
  size_t mem_reserve = 0;
  runtime::KvCache kv_cache = runtime::KvCache::Bf16;
  loader::LmHeadForm lm_head = loader::LmHeadForm::Int8;
  uint32_t mtp_k = 0;
  bool mtp_auto = false;
  bool prefix_auto = true;
  uint32_t prefix_cache_gb = 0;
  uint32_t trained = 0;
  std::vector<uint32_t> eos;
  std::string auto_why;   // set when --parallel auto chose tp: the reason, printed
  cli::dflash::Args dflash;   // --spec dflash, the drafter split over both cards
  bool dflash_lookup = false;   // lookup inside DFlash (policy under TP)
  uint32_t max_num_seqs = 1;    // above 1: the requests on one KV page pool over both cards
  uint32_t pp_asked = 0;        // --prefill-chunk's rows, 0 for auto
};

struct TpPair {
  uint32_t len = 0;
  runtime::PoolShape pool;
  std::string layout;
  const model::ModelDesc* card = nullptr;
  std::unique_ptr<runtime::dflash::TpDFlashDrafter> drafter;   // outlives the engine
  std::unique_ptr<runtime::TpEngine> engine;
  std::unique_ptr<cli::pp::PipelineEngineAdapterT<runtime::TpEngine>> adapter;
  std::unique_ptr<cli::TpSlotsEngine> slots_engine;   // several requests; null with one

  // `d0` and `d1`: the pair's cards (peer access both ways, checked here). `vocab_used`: the tokenizer's; `hooked`: the
  // prefix cache is on; `tag`: said before the pair's own lines ("" for the only pair).
  TpPair(l0::Context& d0, l0::Context& d1, const TpServe& a, uint32_t vocab_used, bool hooked,
         const std::string& tag) {
    if (!d0.can_access_peer(d1) || !d1.can_access_peer(d0))
      throw std::runtime_error(
          "--parallel tp: the cards cannot access each other's memory (zeDeviceCanAccessPeer 0 -> 1 and 1 -> 0), and "
          "every crossing writes the other card's VRAM. Peer access needs the P2P-capable kernel and both cards under "
          "one root complex (docs/01-hardware.md)");
    const bool head = a.mtp_k > 0;
    const model::TpCrossing crossing = runtime::kTpDefaultCrossing;
    runtime::PrefillPath path;
    path.prefill = true;   // every request prefills, with flash attention
    path.backend = a.backend;
    std::array<loader::LoadedModel, 2> cards = [&] {
      StdoutToStderr redirect;
      const uint32_t load_len = cli::load_len(a.max_len_arg, a.trained);
      return std::array<loader::LoadedModel, 2>{
          loader::load_tp(d0, a.snapshot_dir, loader::TpSlice{0, crossing}, load_len, a.lm_head, head),
          loader::load_tp(d1, a.snapshot_dir, loader::TpSlice{1, crossing}, load_len, a.lm_head, head)};
    }();
    for (loader::LoadedModel& c : cards) c.mrope = !a.vision.dir.empty();   // --vision: the M-RoPE writers
    card = cards[0].desc;
    const std::array<size_t, 2> weights{cards[0].report.total() - cards[0].report.rope_bytes,
                                        cards[1].report.total() - cards[1].report.rope_bytes};
    // d0 may also run the vision tower: the plans below fit what it leaves
    const std::array<size_t, 2> card_bytes{d0.memory_bytes(), d1.memory_bytes()};
    const std::array<size_t, 2> dev = runtime::less_vision(card_bytes, a.vision.bytes);
    // the drafter's halves beside the cards' slices, planned with them.
    std::unique_ptr<cli::dflash::TpLoaded> halves;
    if (a.dflash.on) {
      StdoutToStderr redirect;
      halves = std::make_unique<cli::dflash::TpLoaded>(cli::dflash::load_tp({&d0, &d1}, a.dflash, cards));
    }
    const runtime::DrafterPlan drafter_plan = halves ? halves->plan : runtime::DrafterPlan{};
    len = a.max_len_arg.value;
    // the prefill chunk a card: one request at 4096 rows - --max-len auto sizes the context for them, an explicit
    // --max-len takes them when both cards hold them beside it (b70-decode tp l0-int8 32k 3,286 -> 3,630 t/s); several
    // requests keep 2048, since a pair stalls every decoding request and a 4096-row pair stalls them twice as long.
    if (a.pp_asked != 0)
      path.chunk_cap = runtime::prefill_chunk_cap_for(a.pp_asked, *card);
    else if (a.max_num_seqs == 1)
      path.chunk_cap = a.max_len_arg.is_auto ? runtime::PrefillScratchDims::kCMax
                                             : runtime::tp_chunk_cap_that_fits(*card, crossing, len, weights, dev,
                                                                               a.mem_reserve, a.kv_cache, path, head,
                                                                               drafter_plan);
    // --max-num-seqs N > 1: N requests on one KV page pool split over both cards (runtime::tp_pool_that_fits: the most
    // pages both cards hold beside N requests' state; a request up to the trained context or --max-len).
    if (a.max_num_seqs > 1) {
      const uint32_t limit = a.max_len_arg.is_auto ? cards[0].trained_max_len : a.max_len_arg.value;
      const std::string beside = " with --parallel tp --max-num-seqs " + std::to_string(a.max_num_seqs);
      pool = runtime::tp_pool_that_fits(*card, crossing, a.max_num_seqs, weights, dev, a.mem_reserve, limit,
                                        a.kv_cache, path, head, drafter_plan);
      if (pool.pages == 0)
        throw std::runtime_error("not even " + std::to_string(std::min(runtime::kMinAutoMaxLen, limit)) +
                                 " positions of KV fit both cards" + beside + " - a smaller --max-num-seqs");
      if (!a.max_len_arg.is_auto && pool.cap < a.max_len_arg.value)
        throw std::runtime_error("--max-len " + std::to_string(a.max_len_arg.value) + " does not fit" + beside +
                                 ": the KV both cards leave beside the requests' state holds " +
                                 std::to_string(pool.positions()) + " positions. --max-len auto, at most " +
                                 std::to_string(pool.cap) + ", or a smaller --max-num-seqs");
      len = uint32_t(pool.positions());
      std::print(stderr, "{}kv pool: {:d} pages of {:d} ({:d} tokens, half the kv heads on each card) shared by {:d} "
                         "requests; one request up to {:d}{}\n",
                 tag, pool.pages, runtime::kKvPage, pool.positions(), a.max_num_seqs, pool.cap,
                 a.max_len_arg.is_auto ? "" : " (--max-len)");
      for (uint32_t r = 0; r < 2; ++r) loader::set_max_len(r == 0 ? d0 : d1, cards[r], len, pool.cap);
    } else if (a.max_len_arg.is_auto) {
      len = runtime::tp_max_len_that_fits(*card, crossing, weights, dev, a.mem_reserve, cards[0].trained_max_len,
                                          a.kv_cache, path, head, drafter_plan);
      if (len == 0)
        throw std::runtime_error("--parallel tp --max-len auto: not even " + std::to_string(runtime::kMinAutoMaxLen) +
                                 " positions fit both cards beside the weights");
      std::print(stderr,
                 "max_len: auto -> {:d} (the largest multiple of {:d} that fits BOTH cards, {:.3f} and {:.3f} GB, with "
                 "a {:.3f} GB reserve each; trained context {:d})\n",
                 len, runtime::kMaxLenQuantum, card_bytes[0] / 1e9, card_bytes[1] / 1e9, a.mem_reserve / 1e9,
                 cards[0].trained_max_len);
      if (a.vision.bytes != 0)
        std::print(stderr, "max_len: card 0 keeps {:.3f} GB more for the vision tower\n", a.vision.bytes / 1e9);
      for (uint32_t r = 0; r < 2; ++r) loader::set_max_len(r == 0 ? d0 : d1, cards[r], len);
    } else {
      for (uint32_t r = 0; r < 2; ++r) {
        const runtime::MemoryPlan p =
            runtime::tp_card_plan(*card, crossing, len, weights[r], a.kv_cache, path, head, drafter_plan);
        if (p.total() + a.mem_reserve > dev[r])
          throw std::runtime_error("--parallel tp --max-len " + std::to_string(len) + " does not fit card " +
                                   std::to_string(r) + ": " + runtime::describe(p, dev[r], a.mem_reserve) +
                                   " - --max-len auto gives the largest that fits");
      }
    }
    std::array<size_t, 2> spare{};   // what the plan leaves free: the prompt pass's resident slabs
    for (uint32_t r = 0; r < 2; ++r) {
      const runtime::MemoryPlan p =
          pool.pages != 0
              ? runtime::tp_plan_pool(*card, crossing, pool, weights[r], a.kv_cache, path, head, drafter_plan)
              : runtime::tp_card_plan(*card, crossing, len, weights[r], a.kv_cache, path, head, drafter_plan);
      std::print(stderr, "{}", runtime::vram_block({runtime::vram_parts(p, runtime::vram_state_name(p), "DFlash drafter"),
                                                    a.mem_reserve + (r == 0 ? a.vision.bytes : 0), card_bytes[r]},
                                                   r, 2, runtime::vram_utf8()));
      spare[r] = p.total() + a.mem_reserve < dev[r] ? dev[r] - p.total() - a.mem_reserve : 0;
    }
    if (halves)
      drafter = std::make_unique<runtime::dflash::TpDFlashDrafter>(
          std::array<l0::Context*, 2>{&d0, &d1}, std::move(halves->halves), len, a.dflash.max_k,
          runtime::CaptureOptions{}, pool.pages != 0 ? a.max_num_seqs : 1);
    engine = std::make_unique<runtime::TpEngine>(
        d0, d1, std::move(cards), len, runtime::TpOptions{}, a.kv_cache, drafter.get(),
        pool.pages != 0 ? std::vector<uint32_t>(a.max_num_seqs, pool.cap) : std::vector<uint32_t>{}, pool.pages);
    if (drafter) drafter->attach(*engine);
    layout = pool.pages != 0 ? std::to_string(pool.seqs) + " sharing " + std::to_string(pool.pages) +
                                   " KV pages, one up to " + std::to_string(pool.cap)
                             : std::to_string(len);
    if (pool.pages != 0)
      std::print(stderr, "{}slots: {:d} ({}) - several requests at once over both cards; the lists captured in {:.0f} ms\n",
                 tag, engine->slots(), layout.c_str(), engine->capture_ms());
    engine->set_prefill_backend(a.backend);
    engine->set_prefill_chunk_cap(path.chunk_cap);
    engine->set_prefill_resident_budget(spare);
    engine->prepare_prefill();   // the two cards' prefill scratch, crossings and head rows at load, not in a request
    for (uint32_t r = 0; r < 2; ++r) std::print(stderr, "{}\n", engine->memory_line(r).c_str());
    adapter = std::make_unique<cli::pp::PipelineEngineAdapterT<runtime::TpEngine>>(
        *engine, vocab_used, model::Qwen35::kVocab, a.dflash.on ? a.dflash.max_k : a.mtp_k, false, a.dflash.on,
        a.dflash_lookup);
    // several slots - the scheduler over cli::TpSlotsEngine (a tp adapter per slot, the row lists for a step of
    // several requests), as one card's slots.
    if (engine->slots() > 1)
      slots_engine = std::make_unique<cli::TpSlotsEngine>(*engine, vocab_used, a.dflash.on ? a.dflash.max_k : a.mtp_k,
                                                          /*lookup=*/false, hooked, runtime::TpEngine::kMaxRows,
                                                          a.dflash.on);
  }
};

}  // namespace cli
