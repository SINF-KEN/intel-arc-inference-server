#pragma once
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "l0/context.h"
#include "l0/memory.h"
#include "l0/virtual_memory.h"
#include "model/qwen4exp.h"
#include "runtime/kv_elastic.h"
#include "runtime/qwen4exp/qwen4exp_sizes.h"

namespace l0 {
class CmdList;
}

// one device's Qwen3.8-Flash-Next decode allocations (runtime/qwen4exp/qwen4exp_sizes.h sizes every
// one; the constructor allocates exactly those): the persistent group of the device's layers - the QSA layers'
// KV, compressed indexer keys and tail rings, the GDN layers' state and conv rings, the PLE layer's rings - and
// the whole decode scratch. Kolibri's KolibriBuffers arrangement.
//
// `mtp`: the scratch holds kVerifyRows rows (the verify lists run at M = k + 1 <= 4; the per-layer rows
// - routes, selections, diagnostics - are strided by `rows`), gdn_pend holds the verify's pending GDN rows of every
// GDN layer of the device (LAYER-major: layer i's parity p at gdn_pend + (2 i + p) x gdn_pend_layer_bytes -
// gdn_step_defer_M<M>_G1 bakes one layer's rows as its parity stride), and the PLE layer's device holds the verify's
// PLE rows (q4_pf_ple at C = 4). The head's own buffers are Qwen4ExpMtpBuffers (the last device).
//
// every buffer here is named as a member of PersistentSizes, ScratchSizes or VerifySizes (Qwen4ExpMtpBuffers':
// MtpSizes), whose annotations say how it is planned, reset and snapshotted - a static_assert below refuses a buffer
// without one, and bytes(), zero() and snap_mem() walk them by reflection.
//
// `scratch`, a tensor-parallel card that holds the MTP head: the decode scratch sized for that
// descriptor (one card's widths: the head's layer runs whole), the persistent groups for `d` (the card's halves).
namespace runtime::qwen4exp {

struct Qwen4ExpPool;

struct Qwen4ExpBuffers {
  Qwen4ExpBuffers(l0::Context& ctx, const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t device,
                  uint32_t max_len, bool mtp = false, const model::Qwen4ExpDesc* scratch = nullptr,
                  uint32_t mtp_rows = kVerifyRows, l0::MemKind control_kind = l0::MemKind::Shared);

  // --- persistent: zeroed by zero() (Qwen4ExpEngine::reset) -------------------------------------------------
  l0::Mem control;      // runtime::Control: shared memory (tp; one card: device memory with a host mirror)
  // one card: the host's copy of `control` (host memory, Qwen4ExpEngine's stage): every list captured over these
  // buffers copies it in first and back last, so no Shared page migrates between the host and a step
  void* control_host = nullptr;
  l0::Mem kv;           // bf16 [its QSA layers][K | V][max_len][2][256] (int8 codes with desc.kv8)
  l0::Mem kv_scale;     // desc.kv8: fp16 [its QSA layers][K | V][max_len][2] (one line without)
  l0::Mem idx_keys;     // packed int4 [its QSA layers][max_len / 4][idx_key_slot_bytes]
  l0::Mem idx_tail;     // bf16 [its QSA layers][8][128]
  l0::Mem gdn_state;    // fp32 [its GDN layers][48][128][128]
  l0::Mem conv_ring;    // bf16 [its GDN layers][16][10240]
  l0::Mem ple;          // the PLE layer's device: u32 [16] id ring at 0, bf16 [16][10240] conv ring at kPleConvOff
  // --- decode scratch: never zeroed (no step reads scratch it has not written first; the hash constants are
  //     written once at construction) -------------------------------------------------------------------------
  l0::Mem H, xn, x, partials, down_f32, inj, ab, gdn_o, idx_f32, idx_q, scores, list, diag, attn_q, attn_gate,
      attn_part, attn_out, logits_r, routes, moe_h, y, ple_e, ple_kv, ple_ids, ple_consts, logits, argmax_part;
  // --- with the MTP head (null without): the verify's pending GDN rows (never zeroed: rows
  //     are read only after a verify wrote them - Control::gdn_pend is 0 after reset / load_state) and the PLE rows -
  std::unique_ptr<l0::Mem> gdn_pend;        // [its GDN layers][2][gdn_pend_layer_bytes]
  std::unique_ptr<l0::Mem> ple_gated, ple_gn;   // bf16 [rows][10240] each (the PLE layer's device)
  std::unique_ptr<l0::Mem> wide_idx;   // the 16-row list's indexer rows, fp32 [its QSA layers][16][640] (null without)

  const model::Qwen4ExpDesc& desc;
  model::Q4Placement placement;
  uint32_t device, max_len;
  uint32_t rows;        // kM, or `mtp_rows` with the MTP head (kWideRows with the 16-row list)
  // --n-gram-location ssd, the PLE layer's device: the request's staged q rows, int8 [rows][16][160] in host memory (the
  // engine's; it reads them from the drive before each submit) - null: the rows are in the pinned table.
  void* ple_stage = nullptr;
  // and the event its lists wait on right before the gather (the host signals it once the step's rows have landed, so
  // the embedding and layer 0 run while the last reads finish); null: no wait.
  ze_event_handle_t ple_ready = nullptr;
  // Several requests (pooled(desc)): the device's KV page pool, which holds this request's K / V, scales and keys (its
  // own kv, kv_scale and idx_keys are one line each), and this request's page table in it (device memory: u32
  // [kv_pages(max_len)], the entry of positions [i kKvPage, (i + 1) kKvPage) at i). Null with one request.
  const Qwen4ExpPool* pool = nullptr;
  const uint32_t* pages = nullptr;

  bool holds(uint32_t layer) const { return layer < placement.layers; }
  bool holds_ple() const { return holds(desc.ple_layer); }
  // Layer `layer`'s rows on this device (it must live here and be of the kind asked) - with a pool, the layer's whole
  // pool rows (the lists read a request's positions through `pages`).
  void* k_layer(uint32_t layer) const;        // [max_len][2][256]
  void* v_layer(uint32_t layer) const;
  void* k_scale_layer(uint32_t layer) const;  // desc.kv8: [max_len][2]
  void* v_scale_layer(uint32_t layer) const;
  void* idx_keys_layer(uint32_t layer) const;  // [max_len / 4][idx_key_slot_bytes]
  void* tail_layer(uint32_t layer) const;      // [8][128]
  void* gdn_state_layer(uint32_t layer) const;
  void* conv_ring_layer(uint32_t layer) const;
  // GDN layer `layer`'s pending rows (parity 0; gdn_step_defer_M<M>_G1 adds the parity stride).
  void* gdn_pend_layer(uint32_t layer) const;
  // QSA layer `layer`'s rows of wide_idx (fp32 [16][640]).
  void* wide_idx_layer(uint32_t layer) const;
  void* ple_ids_ring() const { return ple.ptr(); }
  void* ple_conv_ring() const { return static_cast<uint8_t*>(ple.ptr()) + kPleConvOff; }
  // The per-layer scratch rows at this buffer's stride.
  size_t route_off(uint32_t layer) const { return route_at_r(layer, rows); }
  size_t list_off(uint32_t qsa_index) const { return list_at_r(qsa_index, rows); }
  size_t diag_off(uint32_t qsa_index) const { return diag_at_r(qsa_index, rows); }
  // The allocated bytes of the buffers in gpu_state group g (memory_line's kv, decode state's state / scratch).
  size_t bytes(gs::Group g) const;
  // Every zero_on_reset buffer (control, then n_active = 1 is the caller's; the KV, keys, tails, GDN state, rings);
  // the KV, its scales and the indexer keys at the positions [0, kv_end) only (above them still zero), whole from
  // max_len on.
  void zero(l0::CmdList& imm, uint32_t kv_end);
  // Several requests: what an idle request's buffers lend to the expert tier (Q4LendState::add_request), largest first -
  // its GDN state and conv rings, the verify's pending GDN rows and the decode scratch's working rows; not its Control,
  // routes, logits, selection rows, PLE ids or hash constants (read after a step, or written once at construction).
  // A request zeroes them before it uses them again.
  std::vector<std::pair<void*, size_t>> lend_regions() const;
};

// the MTP head's buffers on the last device (runtime/qwen4exp/qwen4exp_sizes.h MtpSizes).
struct Qwen4ExpMtpBuffers {
  Qwen4ExpMtpBuffers(l0::Context& ctx, const model::Qwen4ExpDesc& d, uint32_t max_len, uint32_t rows = kVerifyRows);
  // persistent (zeroed by zero()): the head's Control, its KV, compressed keys, tail ring, the R rows
  l0::Mem hctl;       // runtime::Control, shared memory: the head runs one position behind the main model
  l0::Mem kv;         // bf16 [K | V][max_len][2][256] (int8 codes with desc.kv8)
  l0::Mem kv_scale;   // desc.kv8: fp16 [K | V][max_len][2] (one line without)
  l0::Mem idx_keys;   // bf16 [max_len / 4][128]
  l0::Mem idx_tail;   // bf16 [8][128]
  l0::Mem hh;         // bf16 [1 + rows][10240]: row 0 R_{pos-1}, rows 1..M the last verify's pre-mixer H
  // scratch
  l0::Mem list, diag;   // draft step 0's selection row (u32 [kListRow]) and its 512th / 513th scores
  l0::Mem xe, xh, fe, fh;   // the fusion's rows: bf16 [rows][2560], bf16 [rows][10240], fp32 [rows][2560], fp32 [4 rows][2560]
  l0::Mem logits;     // fp32 [kMaxDraft][vocab]: draft step i's head row (q_i, the sampled path)
  l0::Mem routes;     // u32 [kMaxDraft][32]: draft step i's route row (the head's MoE)
  const model::Qwen4ExpDesc& desc;
  uint32_t max_len;
  // Several requests: the device's pool, which holds the head's K / V, scales and keys (the request's page table is
  // its last device's Qwen4ExpBuffers::pages); null with one request.
  const Qwen4ExpPool* pool = nullptr;
  void* k() const;
  void* v() const;
  void* k_scale() const;
  void* v_scale() const;
  void* keys() const;   // [max_len / 4][idx_key_slot_bytes] (with a pool, its whole rows)
  void* hh_row(uint32_t r) const { return static_cast<uint8_t*>(hh.ptr()) + size_t(r) * desc.hc_n() * 2; }
  size_t bytes(gs::Group g) const;
  void zero(l0::CmdList& imm, uint32_t kv_end);   // every zero_on_reset buffer (Control, KV, keys, tail, R rows), the
                                                  // KV and keys at [0, kv_end) only, as Qwen4ExpBuffers::zero
};

static_assert(gs::buffers_problem<l0::Mem, Qwen4ExpBuffers, PersistentSizes, ScratchSizes, VerifySizes>().empty(),
              gs::buffers_problem<l0::Mem, Qwen4ExpBuffers, PersistentSizes, ScratchSizes, VerifySizes>());
static_assert(gs::buffers_problem<l0::Mem, Qwen4ExpMtpBuffers, MtpSizes>().empty(),
              gs::buffers_problem<l0::Mem, Qwen4ExpMtpBuffers, MtpSizes>());

// Several requests: one device's KV page pool (runtime/qwen4exp/qwen4exp_sizes.h's pool_sizes allocates exactly these)
// - its QSA layers' K / V, scales and compressed keys at `rows` rows (pool_rows: pool_pages x kKvPage; keys a quarter),
// laid out as Qwen4ExpBuffers lays one request's at max_len, the MTP head's (the device holding it; `head` its
// descriptor: one card's widths on a tp card too) and the page table, u32 [seqs][cap_pages]. Zeroed whole at
// construction; after that each request's reset zeroes the rows it wrote on the pages it gives back (the engine's).
// With d.pool_borrow the pool grows into the expert cache: its K / V, scales and keys are address ranges reserved at
// the ceiling (rows: pool_ceiling pages), the pages past pool_pages backed only while borrowed (`elastic`; the
// segments sit in its arena, where the expert tier lends experts into them, until then).
struct Qwen4ExpPool {
  Qwen4ExpPool(l0::Context& ctx, const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t device,
               uint32_t max_len, const model::Qwen4ExpDesc* head);
  l0::Mem kv, kv_scale, idx_keys, mtp_kv, mtp_kv_scale, mtp_idx_keys, page_table;
  std::unique_ptr<l0::ZeVm> vm;              // with d.pool_borrow (else null)
  std::unique_ptr<ElasticKv> elastic;
  const model::Qwen4ExpDesc& desc;
  const model::Qwen4ExpDesc* head;
  model::Q4Placement placement;
  uint32_t device, rows, cap_pages;
  // QSA layer `layer`'s whole rows (it must live on this device), and the head's.
  void* k_layer(uint32_t layer) const;
  void* v_layer(uint32_t layer) const;
  void* k_scale_layer(uint32_t layer) const;
  void* v_scale_layer(uint32_t layer) const;
  void* idx_keys_layer(uint32_t layer) const;
  void* mtp_k() const { return mtp_kv.ptr(); }
  void* mtp_v() const { return static_cast<uint8_t*>(mtp_kv.ptr()) + size_t(rows) * kv_row_bytes(*head); }
  void* mtp_k_scale() const { return mtp_kv_scale.ptr(); }
  void* mtp_v_scale() const {
    return static_cast<uint8_t*>(mtp_kv_scale.ptr()) + size_t(rows) * kv_scale_row_bytes(*head);
  }
  // request `seq`'s page table (device memory)
  uint32_t* table(uint32_t seq) const { return page_table.as<uint32_t>() + size_t(seq) * cap_pages; }
  // the bytes of group g's buffers - with `elastic` the pool's physical memory: its pages and every segment's
  size_t bytes(gs::Group g) const;
  // `elastic`: one segment more borrowed (its pages zeroed on `imm`, as a fresh pool's) / the last one given back;
  // the segment's index either way. The caller has moved the expert tier out of it / copies experts back in.
  uint32_t borrow(l0::CmdList& imm);
  uint32_t give_back();
  // Rows [0, n) of page `page` of every K / V, scale and key allocation here (the head's too) zeroed on `imm` - a key
  // block is zeroed when any of its four positions is.
  void zero_rows(l0::CmdList& imm, uint32_t page, uint32_t n) const;
  // the pool's allocation a snapshot run of tensor t addresses (Kv, KvScale, IdxKeys, MtpKv, MtpKvScale, MtpIdxKeys)
  const l0::Mem* snap_mem(SnapTensor t) const;
};
static_assert(gs::buffers_problem<l0::Mem, Qwen4ExpPool, PoolSizes>().empty(),
              gs::buffers_problem<l0::Mem, Qwen4ExpPool, PoolSizes>());

// The allocation a snapshot run of tensor t addresses - the buffer whose sizes member claims t: b's, else
// the head's (mtp: null without it, or off its device); null when neither holds it.
const l0::Mem* snap_mem(const Qwen4ExpBuffers& b, const Qwen4ExpMtpBuffers* mtp, SnapTensor t);

}  // namespace runtime::qwen4exp
