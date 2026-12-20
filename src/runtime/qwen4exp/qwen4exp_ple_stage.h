#pragma once
#include <array>
#include <cstdint>
#include <vector>

#include "l0/context.h"
#include "l0/memory.h"
#include "loader/qwen4exp_ple_reader.h"
#include "model/qwen4exp.h"

// --n-gram-location ssd: one request's PLE q rows read from the drive (loader::Q4PleReader) into the staging rows the staged
// gather reads (q4_ple.cl -DPLE_STAGED; Qwen4ExpBuffers::ple_stage), and the host's copy of the id history that names
// them. The card still computes every id itself (its ring, ids_out); the host computes the same ids by the kernel's
// rule (loader::q4_ple_ids; t1 = id(p - 1), EOS before position 0; t2 = id(p - 2) unless t1 is EOS) from the tokens it
// submits and this history - the gather's ring writes mirrored: every row a list carries at pos + m writes slot
// (pos + m) % 16 here as the decode gather does there. A rejected verify row leaves a stale slot on both sides; the
// next list rewrites it before any row reads it. Qwen4ExpEngine and Qwen4ExpTpEngine use it alike.
namespace runtime::qwen4exp {

class Q4PleStage {
 public:
  static constexpr uint32_t kHeads = 16, kRing = 16;
  // The staging rows [rows][16][dim] in host memory on `ctx` (every card of the context reads them); dim the
  // descriptor's PLE head width (160 on Flash-Next).
  static size_t row_bytes(const model::Qwen4ExpDesc& d) { return size_t(kHeads) * d.ple_dim; }
  Q4PleStage(l0::Context& ctx, loader::Q4PleReader& rd, const model::Qwen4ExpDesc& d, uint32_t rows);
  ~Q4PleStage();
  Q4PleStage(const Q4PleStage&) = delete("owns card memory and Level Zero objects; pass it by reference");
  Q4PleStage& operator=(const Q4PleStage&) = delete("owns card memory and Level Zero objects; pass it by reference");
  void* rows() const { return mem_.ptr(); }

  // Rows m .. m + n - 1 of the next list (position pos + r) will carry toks[r]; toks[0 .. m + n - 1] are known: their
  // reads start now, as one ticket, so the draft steps (or whatever runs before that list) hide them.
  void ahead(uint32_t pos, const uint32_t* toks, uint32_t m, uint32_t n = 1);
  // Right before a list of n rows at pos (row m: toks[m]): every row's 16 q rows in the staging (an ahead() read whose
  // ids still match is waited for, the rest read now); the history takes the rows. Throws the reader's I/O error.
  void stage(uint32_t pos, const uint32_t* toks, uint32_t n) {
    begin(pos, toks, n);
    finish();
  }
  // stage() in two halves around the list's submit: begin computes the ids and starts the reads still missing (it waits
  // only for a read ahead whose ids no longer match), finish waits for every read of the step - the list waits on an
  // event the caller signals after it (Qwen4ExpBuffers::ple_ready).
  void begin(uint32_t pos, const uint32_t* toks, uint32_t n);
  void finish();
  // A prompt chunk: positions [pos, pos + C) of the prompt `ids` (ids[0] at position `base`) into `dst`
  // ([C][16][160]); returns the reader's ticket (collect() it before the chunk's list runs).
  uint64_t chunk(uint32_t base, const uint32_t* ids, uint32_t pos, uint32_t C, uint8_t* dst);
  void collect(uint64_t ticket) { rd_.collect(ticket); }
  // After a prompt of n ids from `base`: the history takes them. load_state / reset: the device's ring as it now holds
  // it (u32 [16]).
  void note(uint32_t base, const uint32_t* ids, uint32_t n);
  void set_ring(const uint32_t* ring);
  // The last stage()'s ids of row m (u64 [16]) - the check against the card's ids_out.
  const uint64_t* staged_ids(uint32_t m) const { return &last_[size_t(m) * kHeads]; }
  loader::Q4PleReader& reader() const { return rd_; }

 private:
  struct Ahead {
    bool live = false;
    std::array<uint64_t, kHeads> ids{};
    uint64_t ticket = 0;
  };
  // the 16 ids of position p with token t0, its predecessors read by `at` (the kernel's EOS rule)
  template <class At>
  std::array<uint64_t, kHeads> ids_at(uint32_t p, uint32_t t0, At at) const;
  void drain();   // every ahead() read collected (its rows written or abandoned)
  void retire(uint64_t ticket);   // an ahead() ticket collected, once: none of its rows live, finish() no longer waits

  l0::Mem mem_;
  loader::Q4PleReader& rd_;
  uint32_t rows_, eos_, dim_;
  std::array<uint64_t, 3> mult_;
  std::vector<uint64_t> sizes_, offsets_;
  std::array<uint32_t, kRing> ring_{};
  std::vector<Ahead> ahead_;
  std::vector<uint64_t> last_;
  // begin's reads finish() waits for: the matching reads ahead, the rest's ticket (into tmp_ when not contiguous)
  std::vector<uint64_t> wait_;
  std::vector<uint32_t> miss_rows_;
  std::vector<uint8_t> tmp_;
  uint64_t miss_ticket_ = 0;
};

}  // namespace runtime::qwen4exp
