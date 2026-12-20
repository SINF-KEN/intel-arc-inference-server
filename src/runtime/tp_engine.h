#pragma once
#include <array>
#include <cstdint>
#include <functional>
#include <inplace_vector>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/fence.h"
#include "l0/memory.h"
#include "l0/queue.h"
#include "loader/loader.h"
#include "model/model_desc.h"
#include "runtime/batch_rows.h"
#include "runtime/buffers.h"
#include "runtime/capture.h"
#include "runtime/control.h"
#include "runtime/kv_pool.h"
#include "runtime/memory_plan.h"
#include "runtime/tp_names.h"
#include "runtime/tp_protocol.h"
#include "runtime/prefill_backend.h"
#include "runtime/prompt_media.h"
#include "runtime/side_thread.h"
#include "runtime/tap_drafter.h"
#include "runtime/top_logits.h"

// Qwen3.8 decode with tensor parallelism over two B70s (`b70-decode --parallel tp`).
//
//   card r   its slice of every layer (loader::load_tp: half the GDN and FA heads, half the MLP, its K half of
//            out_proj / o_proj / down, its vocabulary half of the int8 head), the whole embedding and norms, its
//            heads' GDN state / conv ring / KV, one decode list (runtime::build_tp), its own Control.
//
// One token is one replay of each card's list, submitted back to back; the lists order themselves - after each
// row-parallel linear a card pushes its part into the other card's landing buffer and its next residual fold waits for
// the other card's part in its own (src/kernels/tp.cl, runtime/tp_protocol.h). Both cards then hold the same residual,
// bitwise (T1), and with model::TpCrossing::Slices one card's residual, bitwise (T2).
//
// **The head's exchange (a host merge).** Each card's argmax writes the best id of its half and
// that logit (Control::out_token / out_value) and advances pos. After both fences the host takes the larger value, ties
// to the lower id (card 0's ids are the lower half), and writes the winner into BOTH Controls' out_token and
// cur_token - argmax.cl's comparator, so the id is one card's argmax. That is the one host action per token beside
// the two fence waits.
//
// **Bounded (T4).** Every fence wait is bounded (TpOptions::timeout_ms) and every in-list wait by spin_limit loads,
// a failure recorded in each card's state words and every later wait skipping its spin. A failed step throws naming
// what did not arrive and marks the engine: every later step throws until reset().
//
// **Prefill.** prefill() runs the prompt through both cards' prefill walks (runtime/prefill/tp_prefill.cc,
// compiled into b70_prefill_host as Engine::prefill is: a decode-only binary links no prefill code). The prompt is cut
// into chunks of at most the chunk cap and the chunks go in PAIRS: each card walks the pair's two chunks layer by
// layer, half-layer by half-layer (runtime::prefill::step_tp_unit), alternating - chunk A's mixer of layer l, chunk
// B's, A's MLP, B's - and after each row-parallel linear the card's half crosses to the other card on its COPY ENGINE
// while its compute engine runs the other chunk's unit (the wavefront). Each unit then folds both halves (pf_tp_res_fold, card 0's first): the cards stay bitwise each other (T1); one
// card's prefill sums the K halves in one chain, so the result is judged against it, not bitwise.
//
// **MTP.** With the MTP head loaded (loader::load_tp's `mtp`) the head is WHOLE on each card at one card's
// shapes: both cards hold the same residual, so both run the same head on the same input - no crossing - and keep the
// same head KV (MtpBuffers' TP form). Engine's MTP contract, per card:
//   draft(k)      each card's draft list i (runtime::build_tp_draft: the head, its lm_head the card's vocabulary
//                 half, tp.cl's argmax) and the host's merge of the two winners (argmax.cl's rule) into both head Controls
//                 before list i + 1 - a fence per draft list, as one card's draft() has;
//   verify(k)     each card's verify list at M = k + 1 (runtime::build_tp_verify: the TP walk at M rows with the
//                 crossings, the per-row GDN slots, the head's KV fill), the per-row merge as a decode step's;
//   commit(j, t)  both cards: row j's GDN slot live, row j's hidden into hh row 0, pos, the pending id.
// ingest() / generate() run verify(0) + commit(0) then (pos 0: the plain list and the hidden copy), as Engine's. The
// verify lists bind DPAS attention by depth (second list), as Engine's. Built for the folded crossing
// (kTpDefaultCrossing); the slices form runs plain decode.
//
// **The server's calls.** PipelineEngineAdapterT's interface (cli/pipeline_serve_adapter.h), so b70-serve
// --parallel tp is that adapter over this engine: pending / set_draft_input / host_rows, read_logits_into gathering
// both cards' halves of each row into one full row (the gather; the sampler then filters the
// whole row on the host exactly as one card's), read_draft_logits_into likewise, and snapshots in the
// one-card host layouts both ways (runtime/tp_gather.h: save gathers, load scatters; with MTP the head's hidden row
// and KV layer, card 0's - the cards' are the same bytes), and prefill's block hook (runtime/prefill/tp_prefill.cc).
//
// **DFlash.** With a TpTapDrafter (runtime/tap_drafter.h; runtime::dflash::TpDFlashDrafter) the drafter
// is split over both cards like the target, and Engine's tap-drafter contract runs on both:
//   verify(k)        each card's tap verify list at M = k + 1 (runtime::build_tp_verify_taps: the TP walk on the
//                    pending delta-net rows, the taps copied from the card's own residual into its drafter half), after
//                    any deferred projection and the drafter's pending tails, as one submit a card; the per-row merge;
//                    a block of 16 (TapSink::wide_block, one sequence, bf16 KV): k 8..15 on the 16-row tap list (ids
//                    Control::wide_cur, crossings on the 32-row landing, verify_ids() then Control::wide_out);
//   commit(j, t)     both cards: the pending rows 0..j, pos, the pending id; each card's projection of rows 0..j into
//                    its half of the ring (deferred with `defer_projection`: it rides at the front of the next submit);
//   draft_tap(k, T, seed)  the drafter's first phase on both cards (one submit a card, the deferred projection first),
//                    the host's merge of the two candidate halves; the tails ride with the next verify(k), after which
//                    the returned readback is valid (call verify(k) next, then read it).
// ingest() / generate() run verify(0) + commit(0) at every pos (Engine's rule with a drafter). save_state / load_state
// carry the drafter's ring in one card's layout after the target's state. Not with the MTP head (one proposer).
//
// **Sequence slots.** With `slot_lens` and `pool_pages` (runtime::Engine's KV page pool) several requests share
// the engine: one model copy split over both cards, every request's KV in pages of one pool split by heads over the
// cards (one host KvPool; a page holds the same positions on both cards, each card its own kv heads), and Engine's
// slot API on both cards - every single-sequence call above acts on the SELECTED slot, whose own lists (plain, MTP
// verify and draft) are bound to its state on each card; verify_rows runs ONE row list a card over several slots'
// rows (runtime::build_tp_rows: the crossings at the step's rows) and draft_rows one row draft list a card a draft
// index (runtime::build_tp_draft_rows), each row's two winners merged as a step's. With a proposer a slot's own verify
// lists and every row list keep the delta-net rows pending, as one card's verify lists do (gdn_step's DEFERRED build:
// the state read at its state 0 and the committed rows replayed first, commit records the rows in the slot's
// Control::gdn_pend): one state read and write a sequence a step, and no state slot a row - so a slot alone runs
// exactly the one-sequence engine's arithmetic over its own state. With the MTP head the row lists exist at 16 and 32
// rows too (a step of 9..16 or 17..32 rows runs the wider list, the rows past its n_active the table's padding; their
// crossings on their own landing laid out for 32 rows). A slot's plain list, a snapshot and a prompt pass read a
// flushed state (its flush list replays the pending rows into state 0 on both cards first).
//
// Not here: prompt lookup's own proposer (lookup verifies through the MTP verify lists, so it needs the head loaded),
// profiling.
namespace runtime {

struct TpPrefill;   // runtime/prefill/tp_prefill.cc

// review: the crossing a `--parallel tp` engine runs. One constant. The rule
// recorded with the decision - slices (bitwise one card) unless they cost more than ~5 % against folded - chose folded
// on row 79's first measurement (2026-11-10, depth 4096, interleaved, median of 3: one card 33.5 t/s, slices 50.0
// (1.49x), folded 53.9 (1.61x): slices 7.3 % slower). Folded is bitwise between the cards and judged against one card
// (tp_decode_test: identical ids on the gate prompts); Slices stays built and tested, one word to switch back.
constexpr model::TpCrossing kTpDefaultCrossing = model::TpCrossing::Folded;

struct TpOptions {
  uint32_t timeout_ms = 30000;                  // one step's fence wait (a step is ~18 ms)
  uint32_t spin_limit = tp::kDefaultSpinLimit;  // flag loads one wait spins before it gives up
  bool debug_resid = false;                     // the per-layer residual tap on both cards (T1 / T2 tests)
  // timing seam (tp_prefill_test `time`): the prefill appends no crossing and no wait for one - each fold
  // adds whatever its landing slot holds - so the wall is the cards' compute alone. The numbers are WRONG; never set
  // outside that measurement.
  bool prefill_timing_no_crossing = false;
  // `--deterministic` (TpLink::deterministic): every decode, verify and row list in one form at every row count, so a
  // request's ids do not depend on the lists that compute its rows (the other requests in a step, the drafts)
  bool deterministic = false;
};

class TpEngine {
 public:
  // `cards` are loader::load_tp's rank 0 (on d0) and rank 1 (on d1), one crossing, loaded at `max_len`. `d1` is a
  // view of d0's context. Throws when either card cannot access the other's memory (each card writes the other's
  // landing buffer).
  // `drafter` (`--spec dflash`): borrowed, it must outlive the engine; its halves' tap buffers are bound
  // into the verify lists here, then drafter->attach(engine) captures its draft lists (TpDFlashDrafter).
  // `slot_lens` and `pool_pages` (the header's **Sequence slots**): empty and 0 - one sequence of max_len, today's
  // engine. Several sequences (2..SlotDims::kMaxTpSeqs, every cap equal) share `pool_pages` pages of kKvPage positions
  // on both cards (max_len = pool_pages x kKvPage, the cards loaded at it); several without a pool throw.
  TpEngine(l0::Context& d0, l0::Context& d1, std::array<loader::LoadedModel, 2> cards, uint32_t max_len,
           const TpOptions& opt = {}, KvCache kv = default_kv_cache(), TpTapDrafter* drafter = nullptr,
           std::vector<uint32_t> slot_lens = {}, uint32_t pool_pages = 0);
  ~TpEngine();
  TpEngine(const TpEngine&) = delete("an engine owns card memory and lists; pass it by reference");
  TpEngine& operator=(const TpEngine&) = delete("an engine owns card memory and lists; pass it by reference");

  // Engine's contract on both cards: zeroes both persistent groups (both Controls), the landing buffers, the counters
  // and the state words; clears a failure. With several slots, the SELECTED slot's state only (its Controls, GDN states,
  // ring, hh rows and its pages given back, their written rows zeroed) and the crossing's buffers.
  void reset();
  // With MTP each id runs verify(0) + commit(0) (pos 0: the plain list and the hidden copy) - Engine's rule.
  void ingest(const std::vector<uint32_t>& ids);
  // Engine::set_media's contract on both cards, for the selected slot: with the tower loaded (both cards'
  // loader::LoadedModel::mrope) both cards' attention preps are the M-RoPE builds (Control::rope_shift of both
  // Controls, the row table's shift in the row lists, each card's staging of a prompt chunk's rotary positions and
  // image rows); the MTP head keeps index positions.
  void set_media(std::shared_ptr<const PromptMedia> m);
  const PromptMedia* media() const { return seq().media.get(); }
  // the prompt by prefill on both cards (the header's **Prefill**), from pos(): afterwards pos() is
  // pos + ids.size() and the first generated id is in both Controls' cur_token, as after ingest(). `chunk` (0 = the
  // cap) bounds a chunk's rows. prepare_prefill() allocates the scratch, the crossing's buffers and events (prefill()
  // calls it; the CLI calls it before its timed window); set_prefill_chunk_cap (2048 or 4096) before it.
  void prefill(const std::vector<uint32_t>& ids, uint32_t chunk = 0);
  // Several slots' prompt rows in one call of two passes in flight (runtime::Engine::prefill_runs' contract at the
  // card's shapes): a run is slot `slot`'s next `n` ids, `last` when they end its prompt. One run is cut into a pair as
  // prefill() cuts it (tp_prefill_chunks), so one run and its prefill_head are prefill() of the same ids, bitwise.
  // Several runs fill the first pass in order (the run that does not fit splits on the 64-grid, its rest first in the
  // second pass), then the second; together at most two chunk caps, each pass at most one. Per run the MTP head's KV
  // and the drafter's taps on its slot; an ending run's head row kept for prefill_head(slot). `pass_cap` (a call the
  // stall budget cut, BatchEngineIface::set_pass_cap): the first pass holds at most that many rows (one run is a pair
  // already).
  struct PrefillRunIn {
    uint32_t slot = 0;
    const uint32_t* ids = nullptr;
    uint32_t n = 0;
    bool last = false;
  };
  void prefill_runs(std::span<const PrefillRunIn> runs, uint32_t pass_cap = 0);
  // The head of slot `slot`'s ending run of the last prefill_runs: both cards' vocabulary halves, the argmax merged into
  // its Controls (pos = the prompt's end, the first id pending), its logits row where read_logits_into reads it.
  void prefill_head(uint32_t slot);
  void prepare_prefill();
  PrefillBackend prefill_backend() const { return pf_backend_; }
  void set_prefill_backend(PrefillBackend backend);
  uint32_t prefill_chunk_cap() const { return pf_cap_; }
  void set_prefill_chunk_cap(uint32_t cap);
  // The device memory each card's plan leaves free (set before prepare_prefill): prepare_prefill holds linears' prompt
  // slabs there for the session, layer by layer while they fit - l0-int8 every linear's int8 slabs (no requant a
  // chunk), l0 the mixer linears' bf16 slabs (no dequant a chunk). Bitwise either way. prefill_resident_bytes: a
  // card's after prepare_prefill.
  void set_prefill_resident_budget(const std::array<size_t, model::kTpSize>& bytes) { pf_resident_budget_ = bytes; }
  size_t prefill_resident_bytes(uint32_t card) const { return pf_resident_bytes_[card]; }
  size_t prefill_launches() const;   // the prefill lists' launches so far, both cards'
  // Whether the crossings ran on the copy engines (the wavefront) or, on a device without a copy-only queue group,
  // in order on the compute lists. Valid after prepare_prefill().
  bool prefill_overlaps() const;
  std::vector<uint32_t> generate(uint32_t n, std::optional<std::function_ref<void(uint32_t)>> on_token = {});
  void set_token(uint32_t id);   // the pending id, into both Controls
  uint32_t pending() const;      // the pending id (both Controls hold it)
  double last_tok_per_s() const { return last_tok_per_s_; }
  double last_gen_ms() const { return last_gen_ms_; }
  double last_fence_ms() const { return last_fence_ms_; }

  uint32_t pos() const;
  uint32_t max_len() const;   // the selected slot's positions (the engine's max_len with one slot)
  model::TpCrossing crossing() const { return crossing_; }
  KvCache kv_cache() const { return kv_; }
  const CapturedStep& step(uint32_t card) const;
  DecodeBuffers& buffers(uint32_t card);
  const Control& control(uint32_t card) const;
  const loader::LoadedModel& model(uint32_t card) const;
  l0::Context& context(uint32_t card) const;

  // host layouts of ONE card (runtime/tp_gather.h): the same bytes Engine::save_state / save_kv write at the
  // same position on one card - bitwise equal under the slices crossing.
  // with MTP the state ends with the head's hidden row h_{pos-1} and the KV carries the head's layer after
  // the last FA layer (Engine's MTP layouts); load_* are the scatters - state into slot 0 of each card (gdn_live 0),
  // pos set, n_active 0, cur_token NOT restored (prefill at least one id after a restore).
  static constexpr uint32_t kBlock = 2048;   // Engine::kBlock
  size_t state_bytes() const;
  size_t kv_bytes(uint32_t n_pos) const;
  void save_state(void* host) const;
  void save_kv(uint32_t begin, uint32_t end, void* host) const;
  void load_state(const void* host, uint32_t pos);
  void load_kv(uint32_t begin, uint32_t end, const void* host);
  // under TP (runtime/prefill/tp_prefill.cc): called after a pair of chunks that ends on a block end of
  // the hook's stride (both cards finished it), at the prompt's last block end below its end, and after the prompt's
  // end - Engine's contract. The stride is a pair's rows rounded up to whole blocks (2 x the chunk cap: 4096 at cap
  // 2048 - rule (A) for a chunk wider than a block); a pair never straddles one.
  using BlockHook = std::function<void(uint32_t end_pos, bool is_block_end)>;
  void set_block_hook(BlockHook hook) { block_hook_ = std::move(hook); }

  // --- MTP (the header's **MTP**) ------------------------------------------------------------------------
  static constexpr uint32_t kMaxDraft = MtpBuffers::kMaxK;   // 3
  bool mtp() const { return mtp_; }
  // The deepest k verify() takes: kMaxDraft with the MTP head, the drafter's max_k() with a drafter.
  uint32_t max_draft() const;
  uint32_t max_verify_k() const;
  // `more`: Engine::draft's - the head's probability for the merged draft from both cards' halves.
  void draft(uint32_t k, std::optional<std::function_ref<uint32_t(uint32_t)>> pick = {},
             std::optional<std::function_ref<bool(uint32_t, float)>> more = {});
  bool draft_probs() const;
  const std::vector<uint32_t>& draft_ids() const { return seq().draft_ids; }
  void verify(uint32_t k);
  const uint32_t* verify_ids() const;   // the merged argmax of each verify row (both Controls hold it)
  // `defer_projection` (a drafter only): the projection of the committed rows rides at the front of the
  // next submit; snapshots, prefill and reset materialise or drop it as Engine's.
  void commit(uint32_t j, uint32_t next_token, bool defer_projection = false);
  void set_draft_input(uint32_t i, uint32_t id);   // cur_token[1 + i] of both Controls (prompt lookup's drafts)
  // --- DFlash (the header's **DFlash**) ------------------------------------------------------------
  bool has_drafter() const { return drafter_ != nullptr; }
  TpTapDrafter* tap_drafter() const { return drafter_; }
  const dflash::DFlashDraftOut& draft_tap(uint32_t k, float temperature, uint64_t seed);
  bool tap_samples() const { return drafter_ && drafter_->samples(); }
  bool tap_wide() const { return drafter_ && drafter_->card(0).wide_block(); }   // a block of 16 (DSpine)
  uint64_t drafter_key() const { return drafter_ ? drafter_->key() : 0; }
  uint32_t drafter_window() const { return drafter_ ? drafter_->card(0).window() : 0; }   // lookup policy
  void flush_projection();
  // The crossing a card's lists use (TpDFlashDrafter's draft lists cross through the same landing buffers and
  // counters).
  // `wide`: the 16- and 32-row lists' (their own landing; TpDFlashDrafter's batched draft crosses on it).
  const TpLink& link(uint32_t card, bool wide = false) const;
  // Runs one list a card (both submitted back to back, each after its card's deferred projection), bounded as a
  // step, the crossings' state words checked - no head merge (TpDFlashDrafter's draft lists; tests).
  void run_aux(const std::array<l0::CmdList*, model::kTpSize>& lists, const char* what);
  // Tests and probes: the tap verify lists captured again under each card's `opt` (CaptureOptions::force_attn, ::profile
  // at ::profile_m - one ProfileEvents a card, on its context). Session state is untouched.
  void recapture_verify(const std::array<CaptureOptions, model::kTpSize>& opt);

  // The last step's logits, `rows` full rows of kVocab: each row card 0's half then card 1's (the gather).
  void read_logits_into(float* host, uint32_t rows = 1) const;
  void read_draft_logits_into(float* host, uint32_t i) const;   // draft i's full row, the same gather
  float* host_rows(size_t floats);   // pinned host rows of the one context (either card's copies reach them)
  // A sampled acceptance's candidate rows a card at a time (runtime::TopLogits): the selected slot's rows [0, rows) of
  // its last verify (or, before its commit, its run's rows of the last verify_rows; read_logits_into's rows after a
  // plain step or a prompt), row r's kTopLogits best of card 0's half, then card 1's, at ids / logits
  // [rows][top_logits_width()] (2 kTopLogits: the row's kTopLogits best are among them).
  // top_logits_width(vocab_used): 2 kTopLogits where both halves' binaries are built and the sampler masks at the
  // model's vocab_used, else 0 (the caller reads the whole rows).
  static constexpr uint32_t kTopLogits = runtime::kTopLogits;
  uint32_t top_logits_width(uint32_t vocab_used) const;
  void read_top_logits_into(uint32_t* ids, float* logits, uint32_t rows);
  // The candidate rows of the last verify_rows' rows [r0, r0 + n) (read_rows_logits_into's), one read a card, both
  // started before either is waited on; false (nothing read) where they do not fit the scratch - the caller reads each
  // request's own.
  bool read_rows_top_logits_into(uint32_t* ids, float* logits, uint32_t r0, uint32_t n);
  // the selected slot's draft i's head row (read_draft_logits_into's halves) as candidates, the same layout at one row.
  void read_draft_top_logits_into(uint32_t* ids, float* logits, uint32_t i);
  // run m's draft row of the last draft_rows step (read_draft_rows_logits_into's) as candidates, the same layout.
  void read_draft_rows_top_logits_into(uint32_t* ids, float* logits, uint32_t m);
  const CapturedStep& verify_step(uint32_t card, uint32_t M) const;
  const CapturedStep& draft_step(uint32_t card, uint32_t i) const;
  uint32_t verify_deep_lists() const;   // the per-M lists captured twice (by depth), one card's count
  const MtpBuffers* mtp_buffers(uint32_t card) const;   // tests: a card's head buffers (null without the head)

  // The last step's full logits row, card 0's half then card 1's (fp32 [kVocab]) - T2's comparison.
  std::vector<float> read_logits() const;
  // The residual tap (debug_resid) of a card's last step, Engine::read_debug_resid's layout.
  std::vector<uint16_t> read_debug_resid(uint32_t card) const;

  MemoryComponents memory_use(uint32_t card) const;
  std::string memory_line(uint32_t card) const;

  // --- sequence slots (the header's **Sequence slots**; runtime::Engine's slot API) -----------------------------
  struct Run {
    uint32_t slot = 0;
    uint32_t k = 0;   // drafts in the slot's cur_token[1..k]
  };
  // A run's rows at most and the narrow row lists' (M = 2..8); max_rows() is a step's ceiling - kMaxWideRows where the
  // 16- and 32-row lists are built (the MTP head beside several sequences), kMaxRows elsewhere.
  static constexpr uint32_t kMaxRows = DecodeScratchDims::kM;
  static constexpr uint32_t kMaxWideRows = DecodeScratchDims::kWideRowsM;
  static constexpr uint32_t kMaxDraftRows = kTpDraftRows;       // the row draft lists' sequences
  uint32_t max_rows() const { return wide_ ? kMaxWideRows : kMaxRows; }
  uint32_t slots() const { return static_cast<uint32_t>(seqs_.size()); }
  void select(uint32_t slot);
  uint32_t selected() const { return cur_; }
  uint32_t slot_len(uint32_t slot) const { return seqs_.at(slot).len; }
  uint32_t kv_pool_pages() const { return pool_ ? pool_->pages_total() : 0; }
  uint32_t pages_free() const { return pool_ ? pool_->pages_free() : 0; }
  uint32_t pages_held(uint32_t slot) const { return pool_ ? uint32_t(pool_->pages_of(slot).size()) : 0; }
  std::vector<uint32_t> pool_pages_of(uint32_t slot) const {
    return pool_ ? pool_->pages_of(slot) : std::vector<uint32_t>{};
  }
  // Engine::take_pages / share_page: the table's change written to both cards' tables before the call returns.
  bool take_pages(uint32_t upto);
  bool share_page(uint32_t slot, uint32_t index, uint32_t from_slot);
  // the host's page table and card `card`'s device copy of it (the tests hold the two cards' copies equal).
  const std::vector<uint32_t>& kv_page_table() const { return pages_; }
  std::vector<uint32_t> device_page_table(uint32_t card) const;
  // Engine::verify_rows / draft_rows: ONE list a card over the runs' rows, each row's two winners merged.
  // rows_ids() every row's merged argmax in run order (Control::out_token, wide_out or deep_out of the list's width);
  // read_rows_logits_into the rows' full logits (each card's half, the gather). draft_rows' `pick(r, i, argmax)`: run r's draft logits for index i are read_draft_rows_logits_into's
  // row r.
  void verify_rows(const std::vector<Run>& runs);
  void draft_rows(const std::vector<Run>& runs,
                  std::optional<std::function_ref<uint32_t(size_t r, uint32_t i, uint32_t argmax)>> pick = {});
  const uint32_t* rows_ids() const;
  void read_rows_logits_into(float* host, uint32_t row0, uint32_t rows) const;
  // Probes (probe_tp_rows_step): the row list of `rows` rows (2..8, 16 or 32) built again on both cards with per-launch
  // events over the table the last verify_rows of that width staged, replayed `reps` times after 4 more: per card each
  // launch's label and mean device time in us. The replays rewrite the rows' state as the step did (a probe's end).
  std::array<std::vector<std::pair<std::string, double>>, model::kTpSize> profile_rows(uint32_t rows, uint32_t reps);
  void read_draft_rows_logits_into(float* host, uint32_t r) const;
  // the selected slot's Control on card `card` (the host's copy: the pending id, the drafts), and slot `slot`'s
  // Control as the device reads it (slot 0's: the card's own; a drafter's lists bind it).
  Control* slot_control(uint32_t card) const;
  const void* slot_device_control(uint32_t slot, uint32_t card) const;
  // The drafter's drafts for several slots (each run its slot's block at its own k, temperature and seed): with the
  // drafter's batched draft (TpTapDrafter::batched) every block in one draft list a card, the merge of every row and
  // one tail a card; else one slot after another - its draft lists on both cards, the merge, its tails. Either way
  // each slot's drafts are in its Controls' cur_token[1..k] and its session's readback (tap_readback) on return.
  struct DraftRun {
    uint32_t slot = 0, k = 0;
    float temperature = 0.0f;
    uint64_t seed = 0;
  };
  void draft_tap_rows(const std::vector<DraftRun>& runs);
  const dflash::DFlashDraftOut& tap_readback(uint32_t slot);
  // The lists' capture at construction: wall time and the bytes of every captured list's commands (both cards).
  double capture_ms() const { return capture_ms_; }

  // T4's test hook: the next step submits only the other card's list - card `card`'s parts never arrive. The step
  // must throw within the bounds, never hang; reset() recovers. a verify (or draft) step too.
  void drop_next(uint32_t card) { drop_ = int(card); }
  // tp_prefill_test's timing seam (TpOptions::prefill_timing_no_crossing) switched between calls.
  void set_options_for_test(const TpOptions& o) { opt_ = o; }

 private:
  // rows [row0, row0 + rows) of the cards' logits halves as candidates (read_top_logits_into's layout)
  void top_rows_at(uint32_t row0, uint32_t rows, uint32_t* ids, float* logits);
  struct Card;
  // One sequence slot (Engine::Seq's, on both cards): its region of the page table, its GDN states, the session
  // state the single-sequence calls act on, and per card its Controls, state addresses and lists. Slot 0 of one
  // sequence is today's engine: its bind all null, its Control the card's host copy, its lists today's.
  static constexpr uint32_t kNoVerify = 0xFFFFFFFFu;
  struct SlotCard {
    SlotBind bind;                    // what its lists were captured with
    Control* ctl = nullptr;           // its Control as the host reads and writes it (slot 0: the card's host copy)
    Control* hctl = nullptr;          // its head Control (MTP)
    uint8_t* state0 = nullptr;        // GDN state 0, one whole-model state of the card
    uint8_t* spec = nullptr;          // its states 1..states - 1: none (every list keeps its rows pending)
    uint8_t* ring = nullptr;          // its conv ring
    uint8_t* hh = nullptr;            // MTP: its hidden rows, row 0 = h_{pos-1}
    TapVerify tv;                     // what its tap verify lists bind beside a drafter
    std::optional<CapturedStep> plain;
    std::vector<CapturedStep> drafts;                          // [kMaxDraft]
    std::vector<CapturedStep> draft_probs;                     // [kMaxDraft]: drafts ending in draft_prob
    std::vector<CapturedStep> verifies;                        // [M - 1] by the rule at row 0's key 1
    std::vector<std::unique_ptr<CapturedStep>> verify_deep;    // [M - 1]: DPAS bound where the rule switches by depth
    std::vector<uint32_t> verify_deep_from;
    std::optional<CapturedStep> wide;                          // a block of 16's tap list at 16 rows, where built
    // with the deferred row lists: its slice of the card's pending delta-net rows and the list that replays them
    // into its state 0 (the DEFERRED build at n_active 0).
    uint8_t* pend = nullptr;
    std::optional<CapturedStep> flush;
  };
  struct Seq {
    std::shared_ptr<const PromptMedia> media;   // its images (set_media), or null
    uint32_t base = 0, len = 0;
    uint32_t states = 1;              // its GDN states (gdn_live's modulus): one, with a proposer too
    uint32_t first = 0;               // the GDN index of its state 0 (the row lists' pool numbering)
    uint32_t verify_k = kNoVerify, verify_pos = 0;
    uint32_t verify_m = 0;            // the last verify list's rows (16: its ids in Control::wide_out)
    std::vector<uint32_t> draft_ids;
    bool from_rows = false;           // its last verify was a verify_rows run at rows rows_row0 ..
    uint32_t rows_row0 = 0;
    uint32_t kv_end = 0;              // its written bound (what reset() zeroes)
    std::array<SlotCard, model::kTpSize> card;
  };
  Seq& seq() { return seqs_[cur_]; }
  const Seq& seq() const { return seqs_[cur_]; }
  SlotCard& sc(uint32_t card) { return seqs_[cur_].card[card]; }
  const SlotCard& sc(uint32_t card) const { return seqs_[cur_].card[card]; }
  // the live GDN state of the selected slot on a card (state 0, or a speculative one after a commit).
  uint8_t* live_gdn(uint32_t card) const;
  void setup_slots(const std::vector<uint32_t>& lens, uint32_t pool_pages);
  void capture_slot(uint32_t q);
  void capture_rows();
  void zero_slot();
  uint32_t gdn_index(uint32_t slot, uint32_t k) const { return seqs_[slot].first + k; }
  uint32_t kv_write_from(uint32_t slot) const;
  using Rows = std::vector<std::pair<uint32_t, uint32_t>>;
  Rows kv_rows(uint32_t begin, uint32_t end) const;   // the selected slot's positions as cache-row runs
  bool take_pages_of(uint32_t slot, uint32_t upto, uint32_t from);
  void need_pages(uint32_t slot, uint32_t from, uint32_t upto, const char* what);
  void write_table(uint32_t slot, uint32_t index, uint32_t n);   // both cards' entries [index, index + n)
  void copy_kv_rows(uint32_t src_row, uint32_t dst_row, uint32_t n);   // every FA layer's rows on both cards
  void merge(Control& a, Control& b, uint32_t n);
  // a row step's merge at its list's width W: the ids and values where the width's argmax wrote them.
  void merge_rows(Control& a, Control& b, uint32_t n, uint32_t W);
  // slot `slot`'s pending delta-net rows replayed into its state 0 on both cards (nothing to do without them).
  void flush_gdn(uint32_t slot);
  void step_once();
  // one step of the given lists (each card's), bounded as step_once; with `crossings` (a decode or verify
  // list) the cards' state words are read after the fences, and with `heads` the head's rows merged (merge) in those
  // two Controls (each card's, at their n_active) - none: a draft list merges itself;
  // `front` - lists submitted before each card's own in the same execute (a deferred projection, the drafter's tails).
  // a card's projections (one a slot committed since the last submit), its tail
  using Front = std::array<std::inplace_vector<l0::CmdList*, SlotDims::kMaxTpSeqs + 1>, model::kTpSize>;
  void run_lists(const std::array<l0::CmdList*, model::kTpSize>& lists, bool crossings, const char* what,
                 const std::array<Control*, model::kTpSize>& heads = {}, const Front& front = {});
  void mtp_step1();
  void mtp_normalise_live();
  void require_mtp(const char* what) const;
  void capture_mtp_lists(uint32_t card, Seq& s);
  void capture_tap_lists(uint32_t card, Seq& s, const CaptureOptions& opt);
  void drafter_project_staged(uint32_t from, uint32_t pos, uint32_t n);   // tp_prefill.cc
  // prefill_runs' ending runs: where each slot's head reads (tp_prefill.cc), a pass and a row of it.
  struct PassHead {
    bool on = false;
    uint32_t end = 0, pass = 0, row = 0, k = 0;   // k: the run's index (its head row with the MTP head)
  };
  std::vector<PassHead> pass_heads_;
  void require_spec(const char* what) const;                          // MTP or a drafter
  Front take_front(bool tails);
  bool settle(uint32_t card);
  [[noreturn]] void fail(const std::string& what);
  Card& cd(uint32_t card) const;

  uint32_t max_len_;   // the cards' positions (a pool's pages x kKvPage)
  TpOptions opt_;
  KvCache kv_;
  model::TpCrossing crossing_;
  tp::Layout layout_;
  std::array<std::unique_ptr<Card>, model::kTpSize> cards_;
  // each card's copy-engine list: save_state / save_kv's 2D copies into the one-card host layouts (lazy)
  mutable std::vector<l0::CmdList> snap_copy_;
  l0::CmdList& snap_copy(uint32_t card) const;
  bool broken_ = false;
  int drop_ = -1;
  std::array<bool, model::kTpSize> pending_{};
  SideThread side_;   // card 1's submits
  double last_tok_per_s_ = 0.0, last_gen_ms_ = 0.0, last_fence_ms_ = 0.0;
  // the hook, the pinned rows; the slots, the pool and its table, the row lists (each card's) and their bindings.
  bool mtp_ = false;
  std::vector<Seq> seqs_;
  uint32_t cur_ = 0;
  std::unique_ptr<KvPool> pool_;
  std::vector<uint32_t> pages_;
  BatchLayout slots_layout_;   // the slots' regions of the page table
  std::array<BatchRowsBind, model::kTpSize> rows_bind_;
  std::array<DraftRowsBind, model::kTpSize> draft_bind_;
  std::array<std::vector<CapturedStep>, model::kTpSize> rows_steps_;        // M = 2..kMaxRows (index M - 2)
  std::array<std::vector<CapturedStep>, model::kTpSize> draft_rows_steps_;  // M = 2..min(slots, kMaxDraftRows)
  // the 16- and 32-row lists (each card's [0] 16, [1] 32) and what they bind; the last row step's width.
  bool wide_ = false;
  bool wide_taps_ = false;   // a drafter's block of 16 on one sequence: its 16-row tap list on the 32-row landing
  std::array<BatchRowsBind, model::kTpSize> rows_wide_bind_;
  std::array<std::array<std::optional<CapturedStep>, 2>, model::kTpSize> rows_wide_;
  uint32_t rows_w_ = 0;
  double capture_ms_ = 0;
  // the borrowed drafter, its deferred projections (each card's lists: one a committed slot, all in the next
  // submit) and its pending tails.
  TpTapDrafter* drafter_ = nullptr;
  std::array<std::inplace_vector<l0::CmdList*, SlotDims::kMaxTpSeqs>, model::kTpSize> pending_projection_{};
  uint32_t projection_slots_ = 0;   // the slots whose projection is pending (bit q: slot q)
  // the slots' commits of a row step projected from the row lists' taps (the drafter's rows projection), one list a
  // card for all of them: into pending_projection_ (stage_rows) before the next submit, the next row step's included
  std::vector<TapDrafter::RowsCommit> rows_commits_;
  void stage_rows();
  std::array<l0::CmdList*, model::kTpSize> pending_tail_{};
  BlockHook block_hook_;
  [[=gs::Outside("pinned host memory: outside the device plan")]] std::unique_ptr<l0::Mem> host_rows_;
  std::array<std::string, model::kTpSize> top_variant_;   // read_top_logits_into's binaries, a card's half each
  // the prefill half (allocated by prepare_prefill; deleted through the pointer prefill code set, so this
  // archive needs none of it), its chunk cap and each card's device bytes (memory_use). Declared after cards_: it
  // goes first.
  uint32_t pf_cap_;
  PrefillBackend pf_backend_ = PrefillBackend::L0;
  std::array<size_t, model::kTpSize> pf_bytes_{}, pf_int8_bytes_{};
  std::array<size_t, model::kTpSize> pf_resident_budget_{}, pf_resident_bytes_{};
  std::unique_ptr<TpPrefill, void (*)(TpPrefill*)> pf_{nullptr, nullptr};
};

}  // namespace runtime
