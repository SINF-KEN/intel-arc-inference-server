#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/fence.h"
#include "l0/memory.h"
#include "l0/queue.h"
#include "loader/kolibri1_loader.h"
#include "runtime/capture.h"
#include "runtime/control.h"
#include "runtime/kolibri/kolibri_buffers.h"
#include "runtime/memory_plan.h"
#include "runtime/pipeline_link.h"   // PipelineOptions
#include "runtime/tap_drafter.h"      // Kolibri DSpark: TapSink (an interface: no link dependency)
#include "kernels/kolibri_kernels.h"   // kCandidates
#include "runtime/top_logits.h"

// Kolibri-1's decode loop - runtime::Engine's contract on one card: it owns the weights (loader::load_kolibri1's
// part), one KolibriBuffers and one captured list, and a token is a replay of the list.
// A prompt is fed one id per replay (`ingest`) or, in chunks (`prefill`, below). No MTP
// (Kolibri has no head). prefix-cache snapshots (the rings' last 512 positions as the
// state, the full layers' KV as the blocks - runtime/kolibri/kolibri_sizes.h's layouts) and the server's
// calls (pending, read_logits_into, vocab). A prefill chunk that does not finish within
// PipelineOptions::prefill_timeout_ms throws and marks the engine until reset().
namespace runtime::kolibri {

// prefill() and its accessors are DEFINED in b70_kolibri_prefill
// (runtime/kolibri/kolibri_prefill_engine.cc), not in b70_kolibri_runtime, so
// a target that never prefills links what it always linked; one that does links
// b70_kolibri_prefill. The prefill state is lazy (allocated by the first prefill or prepare_prefill), so a
// decode-only engine holds exactly what it did.
struct KolibriPrefillState;   // runtime/kolibri/kolibri_prefill_engine.cc

class KolibriEngine {
 public:
  // `model` was loaded onto `ctx` at `max_len`. debug_tap: the per-layer resid copy the partial-forward gate reads
  // (off for speed).
  KolibriEngine(l0::Context& ctx, loader::KolLoadedModel model, uint32_t max_len, bool debug_tap = false,
                const PipelineOptions& opt = {});
  // The debug tap's full form (a test's: on, and its point - kolibri_sizes.h DebugTap).
  KolibriEngine(l0::Context& ctx, loader::KolLoadedModel model, uint32_t max_len, DebugTap tap,
                const PipelineOptions& opt = {});
  ~KolibriEngine();
  KolibriEngine(const KolibriEngine&) = delete("an engine owns card memory and lists; pass it by reference");
  KolibriEngine& operator=(const KolibriEngine&) = delete("an engine owns card memory and lists; pass it by reference");

  // Zeroes the persistent group (control, full KV, rings); clears a failed prefill.
  void reset();
  // One replay per id; ids must be < vocab. pos advances by ids.size().
  void ingest(const std::vector<uint32_t>& ids);
  // Greedy-generates n ids (Engine::generate's contract: id i is the previous fence's, the (n+1)-th is
  // left pending in cur_token).
  std::vector<uint32_t> generate(uint32_t n, std::optional<std::function_ref<void(uint32_t)>> on_token = {});
  // The pending id.
  void set_token(uint32_t id);
  // the pending id (cur_token[0]: the argmax of the last replay or prefill, or what set_token wrote) and the
  // head's rows.
  uint32_t pending() const;
  uint32_t vocab() const { return model_.desc.vocab; }

  // --- prefix-cache snapshots ---------------------------------------------------
  // Kolibri's "state" is the sliding rings' last state_positions (512) positions - what the next query's
  // window reads - and its blocks are the full layers' KV: runtime/kolibri/kolibri_sizes.h's state_runs /
  // kv_runs give both host layouts (layers in layer order). state_bytes() is 41,943,040 B and kv_bytes(n) n x 20,480 B
  // at the real shapes (derived). save_state copies the rings' rows of [pos - 512, pos) (zeros for
  // positions before 0); load_state writes them back into their slots (p & 4095, the zeros into the slots
  // of positions before 0) and sets pos (n_active 0; the cur_token is the prefill's that
  // follows every restore). save_kv / load_kv copy positions [begin, end) of every full
  // layer; begin == end copies nothing; throws unless begin <= end <= max_len. Every call runs on the
  // immediate list with no step in flight (a prefill that failed is reset by load_state, which
  // overwrites everything a session reads).
  size_t state_bytes() const;
  size_t kv_bytes(uint32_t n_pos) const;
  void save_state(void* host);
  void load_state(const void* host, uint32_t pos);
  void save_kv(uint32_t begin, uint32_t end, void* host);
  void load_kv(uint32_t begin, uint32_t end, const void* host);

  double last_tok_per_s() const { return last_tok_per_s_; }
  double last_gen_ms() const { return last_gen_ms_; }
  double last_fence_ms() const { return last_fence_ms_; }

  // bf16 [layers][hidden] of the last replay (debug_tap).
  std::vector<uint16_t> read_debug_resid();
  // u32 [layers][32]: every layer's route row of the last replay (kernels::kolibri::route).
  std::vector<uint32_t> read_routes();
  // fp32 [vocab]: the last replay's logits - or the last prefill's head row.
  std::vector<float> read_logits();
  void read_logits_into(float* host);   // the same row into `host` (vocab floats), no allocation
  // bf16 [count][kv_heads][128] of layer `layer`'s K (or V) for absolute positions [first, first +
  // count): a full layer's rows, a sliding layer's through the ring (row p & (kRing - 1)) - the caller
  // asks only for positions the ring still holds.
  std::vector<uint16_t> read_kv(uint32_t layer, uint32_t first, uint32_t count, bool v);
  // The whole Control block, for the tests.
  Control control() const;

  MemoryComponents memory_use() const;
  std::string memory_line() const;

  uint32_t pos() const;
  uint32_t max_len() const { return max_len_; }
  size_t launches() const;           // the decode list's
  const loader::KolLoadedModel& model() const { return model_; }
  const CapturedStep& step() const;

  // --- prefill (defined in b70_kolibri_prefill) ---------------------------------------------
  // Runs `ids` from the current pos in chunks of `chunk` (0 = kPfC 2048) through runtime/kolibri/
  // kolibri_prefill.h's walk, then the head on the last row: leaves pos += ids.size() and the first generated id
  // pending in cur_token (Engine::prefill's contract). The KV and ring rows it writes are decode's to a cosine bar
  // (the GEMMs' sum order), not bitwise. A prompt may be continued by another prefill.
  void prefill(const std::vector<uint32_t>& ids, uint32_t chunk = 0);
  // Allocates the prefill scratch and Context, and checks every binary the walk binds exists; prefill() calls it.
  // A CLI calls it before timing the first prefill.
  void prepare_prefill();
  // Launches the prefill Context has appended since it was made (0 before the first prefill).
  size_t prefill_launches() const;
  // u32 [layers][kPfC][32]: every layer's route rows of the last chunk (rows [0, C) written; pf_route_at).
  // Throws before the first prefill.
  std::vector<uint32_t> read_prefill_routes();
  // debug_tap: the last chunk's per-layer output rows, [layers][kPfC][hidden] bf16 (row t of the chunk at t).
  std::vector<uint16_t> read_prefill_tap();
  bool prefill_ready() const { return pf_bytes_ != 0; }
  // block (runtime::Engine::kBlock); prefix cache hooks into the chunk walk: with a hook
  // set every chunk ends at a block end or at the prompt end (runtime::prefill_chunk_rows), and the hook is
  // called on the host after each chunk whose end is a multiple of kBlock (the card idle, pos == end_pos,
  // n_active 0) and once at the prompt end (the first generated id in cur_token).
  static constexpr uint32_t kBlock = 2048;
  using BlockHook = std::function<void(uint32_t end_pos, bool is_block_end)>;
  void set_block_hook(BlockHook hook) { block_hook_ = std::move(hook); }

  // --- Kolibri DSpark: speculative decoding (--spec dflash with the DSpark drafter) -----------
  // enable_spec allocates the KolibriVerifyBuffers (the verify scratch at 8 rows, control_hi); the verify lists are
  // captured on first use per M (runtime/kolibri/kolibri_capture.h build_verify). Before it nothing of this exists: a
  // plain run allocates, captures and replays exactly Kolibri's. At pos = n with x_n pending:
  //   verify(drafts, k)  rows [x_n, d_1 .. d_k] at n .. n + k (Control::cur_token[1..k] = the drafts, n_active
  //                      k + 1; control_hi = {n + 4, k - 3} when k + 1 > 4); row r's argmax in
  //                      verify_ids()[r], its raw fp32 logits row in the verify scratch
  //                      (read_verify_logits); every row's full-layer KV and ring slot written; with a drafter, every row's
  //                      five taps in its taps(). pos is NOT advanced (the Control is put back).
  //   commit(j, t)       j accepted drafts (0 <= j <= k): pos = n + j + 1, pending t, n_active 1; with a
  //                      drafter, its projection of rows 0..j (positions n .. n + j) into the ring, replayed
  //                      now (a rejected row's taps never reach the ring). The rejected rows' KV rows and ring slots
  //                      sit past pos: no key bound reads them before a later step rewrites them (the ring's slot of a
  //                      position p is rewritten by p itself; 4096 slots against the 513 window).
  // verify(nullptr, 0) + commit(0, verify_ids()[0]) is one plain token; with the verify lists on, ingest() and generate()
  // run exactly that (a drafter's ring stays filled). Positions: verify(k) needs pos + k + 1 <= max_len (max_verify_k()).
  // attach_drafter: the drafter (runtime::dflash::DSparkDrafter behind TapSink) on the card, borrowed - it must
  // outlive the engine; after enable_spec, before the first verify; its max_k() <= 7, its tap layers < the target's. It
  // captures every verify list (M = 1..8) with the taps, so a missing binary fails there, at startup.
  // reset() resets it; state_bytes / save_state / load_state carry its ring after the target's state (DFlash's rule);
  // drafter_key() names it; prefill() stages each chunk's tap rows inside its window (drafter_prefill_r0) and projects them
  // 8 a replay.
  void enable_spec();
  bool spec_on() const { return vb_ != nullptr; }
  void attach_drafter(TapSink& d);
  uint64_t drafter_key() const { return drafter_ ? drafter_->key() : 0; }
  uint32_t max_verify_k() const;
  void verify(const uint32_t* drafts, uint32_t k);
  const uint32_t* verify_ids() const { return verify_ids_; }
  void read_verify_logits(float* host, uint32_t rows);   // rows <= the last verify's k + 1
  // A sampled row's candidates (runtime::TopLogits): with a verify pending its rows [0, rows) (read_verify_logits'),
  // else the one row read_logits_into reads; each row's kTopLogits best ids below the tokenizer's id count
  // (kernels::kolibri::kCandidateUsed) with their logits, at ids / logits [rows][kTopLogits]. kTopLogits is 128, the
  // default top-k of Kolibri's generation_config.json (the Qwens' 64 would send every default request the whole rows).
  // top_logits_width(vocab_used): kTopLogits where the binary is built and the sampler masks at that count, else 0
  // (the caller reads the whole rows).
  static constexpr uint32_t kTopLogits = kernels::kolibri::kCandidates;
  uint32_t top_logits_width(uint32_t vocab_used) const;
  void read_top_logits_into(uint32_t* ids, float* logits, uint32_t rows);
  void commit(uint32_t j, uint32_t next_token);
  size_t verify_launches(uint32_t M) const;   // a captured verify list's (0 before its first use)
  // Runs a list that is not the engine's own (the drafter's draft / projection lists) on the queue and waits.
  void replay_aux(l0::CmdList& list);
  // What the drafter binds: the context and Control block, the target's lm_head and its embedding (the CLI copies it
  // into the drafter's replica).
  l0::Context& context() const { return stage_ctx(); }
  const l0::Mem& control_mem() const;
  const loader::DeviceWeight& lm_head() const;
  const l0::Mem& embedding() const;

 private:
  struct Stage;
  // the pieces for the prefill half (b70_kolibri_prefill), which cannot see Stage.
  l0::Context& stage_ctx() const;
  KolibriBuffers& stage_buffers() const;
  Control* stage_control() const;
  l0::CmdList& stage_imm() const;
  void step_once();
  [[noreturn]] void fail(const std::string& what);
  l0::Mem& snap_mem(SnapTensor t) const;                 // a snapshot run's allocation
  void run_verify(uint32_t M);                           // Kolibri DSpark: one verify replay
  void capture_verify(uint32_t M);                       // Kolibri DSpark: the list at M if not captured yet
  void drafter_project_staged(uint32_t pos, uint32_t n);   // Kolibri DSpark: the prefill tail's staged rows, 8 a replay

  loader::KolLoadedModel model_;
  uint32_t max_len_;
  PipelineOptions opt_;
  std::unique_ptr<Stage> st_;
  [[=gs::Outside("the debug tap: memory_use and the plan's debug_tap term count it")]]
  std::unique_ptr<l0::Mem> tap_;
  TapAt tap_at_ = TapAt::LayerOut;
  bool broken_ = false;
  double last_tok_per_s_ = 0.0, last_gen_ms_ = 0.0, last_fence_ms_ = 0.0;
  BlockHook block_hook_;   // empty = no hook (uniform chunks)
  // Kolibri DSpark: the verify buffers, the verify lists [M - 1] (captured on first use; declared after the buffers they
  // bind, so destroyed first), the borrowed drafter and its prefill staging (lazy), the last verify's (k, pos) a commit
  // must match and its ids, read_logits' row.
  std::unique_ptr<KolibriVerifyBuffers> vb_;
  std::vector<std::optional<CapturedStep>> vsteps_;
  TapSink* drafter_ = nullptr;
  [[=gs::Outside("a drafter's prefill tap staging: memory_use counts it in prefill scratch")]]
  std::unique_ptr<l0::Mem> pf_taps_;
  static constexpr uint32_t kNoVerify = 0xFFFFFFFFu;
  uint32_t verify_k_ = kNoVerify, verify_pos_ = 0;
  uint32_t verify_ids_[kVerifyRows] = {};
  int logits_row_ = -1;   // -1 the decode scratch's row, j the verify scratch's row j (the last commit's)
  std::unique_ptr<TopLogits> top_;   // read_top_logits_into's kernels (made and warmed at load)
  // set by prepare_prefill (b70_kolibri_prefill) - waits (bounded) for the prefill list to go idle; reset() calls it.
  std::function<bool()> pf_settle_;
  // the prefill state, lazy; declared LAST so it (its Context, kernels and recordings) is
  // destroyed before the buffers it points into. The deleter is set where the state is made
  // (b70_kolibri_prefill), so this header names no prefill symbol. pf_bytes_: the prefill scratch, for memory_use()
  // (0 = none).
  size_t pf_bytes_ = 0;
  std::unique_ptr<KolibriPrefillState, void (*)(KolibriPrefillState*)> pf_{nullptr, nullptr};
};

}  // namespace runtime::kolibri
