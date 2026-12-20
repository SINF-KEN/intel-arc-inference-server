#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "kernels/dflash_dims.h"

// The batched draft's rows and the rows projection's table as host arithmetic: where each request's block goes in a
// pass of several requests, which of the drafter's batched lists takes the pass, and the row tables the SEQS kernels
// read (df_prep.cl, df_attn_dpas.cl, df_attn_rows.cl, df_select.cl; df_ctx_store's SEQS form for the projection).
// runtime::dflash::DFlashDrafter and TpDFlashDrafter write their tables through these; host only
// (tests/runtime/dflash_rows_test.cc).
//
// A request's block is its anchor and its k drafts: k + 1 rows, the rows a round verifies. The blocks go into the
// list's 8-row DPAS row blocks, each into the first with room: a block never crosses an 8-row edge, because the DPAS
// attention part reads a block's rows from the 8-row block that holds its first row. Four requests at K 3 then take
// 16 rows (two DPAS blocks), not four 8-row blocks of 32; every kernel of the list is row-wise apart from the
// block-aware ones, which read a block's rows from its first row, so a block's rows are the same bits wherever it
// sits (property R).
namespace runtime::dflash {

// A batched list a drafter has: its rows (8, 16, 32, 64) and the blocks it binds (its requests' rings, Controls and
// readbacks: 4, or 8 for the lists over a tp card's eight requests).
struct SeqsList {
  uint32_t rows = 0, slots = 0;
};

// A pass: the rows of the list that takes it (0: none of the lists given) and each block's first row, in run order.
struct RowsPack {
  uint32_t rows = 0;
  std::vector<uint32_t> row0;
  uint32_t used = 0;   // the rows the 8-row blocks in use span (a multiple of 8, or the rows used when one block)
};

// Packs blocks of `need[i]` rows (each 1..8) into 8-row blocks first fit, in run order, and picks the first list of
// `lists` (ascending by rows) whose rows hold the blocks used and whose slots hold the runs.
RowsPack pack_rows(std::span<const uint32_t> need, std::span<const SeqsList> lists);

// One block of a batched draft's row table: the list's block z (its request among the list's), its first row, its
// rows (k + 1), its anchor's position, K, the anchor, and the walk's temperature and seed (set_draft_params' rules
// and encoding).
struct SeqsBlock {
  uint32_t z = 0, row0 = 0, rows = 0, pos = 0, k = 0, anchor = 0;
  float temperature = 0.0f;
  uint32_t seed_lo = 0, seed_hi = 0;
};
// the table's words at a list of M rows and `slots` blocks: per row its block, then 8 words a block
inline constexpr size_t seqs_table_words(uint32_t M, uint32_t slots) { return size_t(M) + 8 * size_t(slots); }
// Writes the table at `t` (seqs_table_words(M, slots) words): per row its block z or 0xFFFFFFFF, then per block row0,
// rows, pos, K, anchor, the temperature's bits, seed lo, seed hi (a block with no run: zeros, which the kernels read as
// "no rows this pass"). Throws std::invalid_argument on a block outside the list, a block twice, two blocks on one
// row, or a block across an 8-row edge.
void fill_seqs_table(uint32_t* t, uint32_t M, uint32_t slots, std::span<const SeqsBlock> blocks);

// One request's committed rows in the rows projection (DFlashBuffers::proj_seqs, df_ctx_store's SEQS form): block z
// (its request among the list's), its first row in the row lists' taps, the rows committed and their first position.
struct ProjBlock {
  uint32_t z = 0, row0 = 0, n = 0, pos = 0;
};
// The rows projection's table at `t` (seqs_table_words(M, slots) words): per row its block or 0xFFFFFFFF, then per
// block row0, n, pos and five zeros. The same checks as fill_seqs_table.
void fill_proj_table(uint32_t* t, uint32_t M, uint32_t slots, std::span<const ProjBlock> blocks);

// the rows projection's blocks over `slots` sessions: four, or past kSeqs eight (df_ctx_store's eight-ring build)
inline constexpr uint32_t proj_blocks(uint32_t slots) {
  return slots > kernels::dflash::kSeqs ? kernels::dflash::kSeqsWide : kernels::dflash::kSeqs;
}

}  // namespace runtime::dflash
