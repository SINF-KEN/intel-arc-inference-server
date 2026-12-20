#include "runtime/qwen4exp/qwen4exp_buffers.h"

#include <algorithm>
#include <functional>
#include <memory>
#include <meta>
#include <stdexcept>
#include <string>
#include <string_view>

#include "kernels/qwen4exp_kernels.h"
#include "l0/cmdlist.h"

namespace runtime::qwen4exp {
namespace {
// Layer `layer`'s index among this device's QSA (or GDN) layers.
uint32_t kind_index(const model::Qwen4ExpDesc& d, uint32_t first, uint32_t layer) {
  const bool qsa = d.is_qsa(layer);
  uint32_t n = 0;
  for (uint32_t l = first; l < layer; ++l) n += d.is_qsa(l) == qsa ? 1 : 0;
  return n;
}
size_t kv_rows_bytes(const model::Qwen4ExpDesc& d, uint32_t max_len) { return size_t(max_len) * kv_row_bytes(d); }

// Allocates every l0::Mem member of `b` that a member of `s` sizes (named alike), `kind(name)` its memory, in b's
// member order. gs::buffers_problem (qwen4exp_buffers.h) pairs the two one to one, so a sizes member without its
// buffer does not compile.
template <class B, class S, class Kind>
void allocate(l0::Context& ctx, B& b, const S& s, const Kind& kind) {
  template for (constexpr auto member : gs::fields<B>()) {
    constexpr auto src = gs::field_named<S>(std::meta::identifier_of(member));
    if constexpr (src != std::meta::info{} && std::meta::dealias(std::meta::type_of(member)) == ^^l0::Mem) {
      l0::Mem m(ctx, kind(std::meta::identifier_of(member)), s.[:src:]);
      b.[:member:].swap(m);
    }
  }
}
l0::MemKind device_memory(std::string_view) { return l0::MemKind::Device; }
}  // namespace

Qwen4ExpBuffers::Qwen4ExpBuffers(l0::Context& ctx, const model::Qwen4ExpDesc& d, const model::Q4Placement& p,
                                 uint32_t dev, uint32_t len, bool mtp, const model::Qwen4ExpDesc* scratch,
                                 uint32_t mtp_rows, l0::MemKind control_kind)
    : desc(d), placement(p), device(dev), max_len(len), rows(mtp ? mtp_rows : kM) {
  allocate(ctx, *this, persistent_sizes(d, p, len),
           [&](std::string_view name) { return name == "control" ? control_kind : l0::MemKind::Device; });
  allocate(ctx, *this, scratch_sizes(scratch ? *scratch : d, len, rows), device_memory);
  model::validate(p, d);
  if (len % d.idx_compress != 0)
    throw std::invalid_argument("Qwen4ExpBuffers: max_len " + std::to_string(len) + " is not whole indexer blocks");
  if (mtp) {   // the verify's pending GDN rows and (the PLE layer's device) its PLE rows
    const VerifySizes vs = verify_sizes(d, p, mtp_rows);
    gdn_pend = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, vs.gdn_pend);
    if (holds_ple()) {
      ple_gated = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, vs.ple_gated);
      ple_gn = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, vs.ple_gn);
    }
    if (vs.wide_idx) wide_idx = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, vs.wide_idx);
  }
}

static void require_kind(const Qwen4ExpBuffers& b, uint32_t layer, bool qsa, const char* what) {
  if (!b.holds(layer))
    throw std::logic_error(std::string("Qwen4ExpBuffers::") + what + ": layer " + std::to_string(layer) +
                           " is not on device " + std::to_string(b.device));
  if (b.desc.is_qsa(layer) != qsa)
    throw std::logic_error(std::string("Qwen4ExpBuffers::") + what + ": layer " + std::to_string(layer) + " is a " +
                           (qsa ? "GDN" : "QSA") + " layer");
}

void* Qwen4ExpBuffers::k_layer(uint32_t layer) const {
  require_kind(*this, layer, true, "k_layer");
  if (pool) return pool->k_layer(layer);
  const uint32_t i = kind_index(desc, 0, layer);
  return static_cast<uint8_t*>(kv.ptr()) + size_t(i) * 2 * kv_rows_bytes(desc, max_len);
}
void* Qwen4ExpBuffers::v_layer(uint32_t layer) const {
  if (pool) return pool->v_layer(layer);
  return static_cast<uint8_t*>(k_layer(layer)) + kv_rows_bytes(desc, max_len);
}
void* Qwen4ExpBuffers::k_scale_layer(uint32_t layer) const {
  require_kind(*this, layer, true, "k_scale_layer");
  if (pool) return pool->k_scale_layer(layer);
  const uint32_t i = kind_index(desc, 0, layer);
  return static_cast<uint8_t*>(kv_scale.ptr()) + size_t(i) * 2 * max_len * kv_scale_row_bytes(desc);
}
void* Qwen4ExpBuffers::v_scale_layer(uint32_t layer) const {
  if (pool) return pool->v_scale_layer(layer);
  return static_cast<uint8_t*>(k_scale_layer(layer)) + size_t(max_len) * kv_scale_row_bytes(desc);
}
void* Qwen4ExpBuffers::idx_keys_layer(uint32_t layer) const {
  require_kind(*this, layer, true, "idx_keys_layer");
  if (pool) return pool->idx_keys_layer(layer);
  const uint32_t i = kind_index(desc, 0, layer);
  return static_cast<uint8_t*>(idx_keys.ptr()) + size_t(i) * (max_len / desc.idx_compress) * idx_key_slot_bytes(desc);
}
void* Qwen4ExpBuffers::tail_layer(uint32_t layer) const {
  require_kind(*this, layer, true, "tail_layer");
  const uint32_t i = kind_index(desc, 0, layer);
  return static_cast<uint8_t*>(idx_tail.ptr()) + size_t(i) * kIdxTail * desc.idx_dim * 2;
}
void* Qwen4ExpBuffers::gdn_state_layer(uint32_t layer) const {
  require_kind(*this, layer, false, "gdn_state_layer");
  const uint32_t i = kind_index(desc, 0, layer);
  return static_cast<uint8_t*>(gdn_state.ptr()) + size_t(i) * gdn_state_bytes_per_layer(desc);
}
void* Qwen4ExpBuffers::conv_ring_layer(uint32_t layer) const {
  require_kind(*this, layer, false, "conv_ring_layer");
  const uint32_t i = kind_index(desc, 0, layer);
  return static_cast<uint8_t*>(conv_ring.ptr()) + size_t(i) * conv_ring_bytes_per_layer(desc);
}

void* Qwen4ExpBuffers::gdn_pend_layer(uint32_t layer) const {
  require_kind(*this, layer, false, "gdn_pend_layer");
  if (!gdn_pend)
    throw std::logic_error("Qwen4ExpBuffers::gdn_pend_layer: no pending rows (the MTP head is not loaded)");
  const uint32_t i = kind_index(desc, 0, layer);
  return static_cast<uint8_t*>(gdn_pend->ptr()) + size_t(i) * 2 * gdn_pend_layer_bytes(desc);
}
void* Qwen4ExpBuffers::wide_idx_layer(uint32_t layer) const {
  require_kind(*this, layer, true, "wide_idx_layer");
  if (!wide_idx) throw std::logic_error("Qwen4ExpBuffers::wide_idx_layer: no 16-row list rows");
  const uint32_t i = kind_index(desc, 0, layer);
  return static_cast<uint8_t*>(wide_idx->ptr()) + size_t(i) * rows * desc.idx_n() * 4;
}

size_t Qwen4ExpBuffers::bytes(gs::Group g) const {
  return gs::buffer_bytes<l0::Mem, PersistentSizes, ScratchSizes, VerifySizes>(*this, g);
}

namespace {
// rows [0, end) of a K half and its V half (`all` rows a half, `row` bytes a row), whole words (as zero_rows)
void zero_kv_rows(l0::CmdList& imm, void* k, size_t row, size_t all, uint32_t end) {
  if (row == 0 || end == 0) return;
  const size_t bytes = (end * row + 3) / 4 * 4;
  imm.fill(k, 0u, bytes);
  imm.fill(static_cast<uint8_t*>(k) + all * row, 0u, bytes);
}
}  // namespace

void Qwen4ExpBuffers::zero(l0::CmdList& imm, uint32_t kv_end) {
  // a reset after a short request: the KV is max_len rows (5.3 GB at 262,144 with the bf16 cache), its written rows
  // a few thousand
  const bool rows = !pool && kv_end < max_len;
  gs::zero<l0::Mem, PersistentSizes, ScratchSizes, VerifySizes>(*this, [&](l0::Mem& m) {
    if (!rows || (&m != &kv && &m != &kv_scale && &m != &idx_keys)) imm.fill(m.ptr(), 0u, m.size());
  });
  if (!rows) return;
  const uint32_t nb = (kv_end + desc.idx_compress - 1) / desc.idx_compress;
  for (uint32_t l = 0; l < placement.layers; ++l) {
    if (!desc.is_qsa(l)) continue;
    zero_kv_rows(imm, k_layer(l), kv_row_bytes(desc), max_len, kv_end);
    zero_kv_rows(imm, k_scale_layer(l), kv_scale_row_bytes(desc), max_len, kv_end);
    imm.fill(idx_keys_layer(l), 0u, size_t(nb) * idx_key_slot_bytes(desc));
  }
}

const l0::Mem* snap_mem(const Qwen4ExpBuffers& b, const Qwen4ExpMtpBuffers* mtp, SnapTensor t) {
  if (const l0::Mem* m = gs::snapshot_buffer<l0::Mem, SnapTensor, PersistentSizes, ScratchSizes, VerifySizes>(b, t))
    return m;
  return mtp ? gs::snapshot_buffer<l0::Mem, SnapTensor, MtpSizes>(*mtp, t) : nullptr;
}

// --- the MTP head's buffers ------------------------------------------------------------------------------
Qwen4ExpMtpBuffers::Qwen4ExpMtpBuffers(l0::Context& ctx, const model::Qwen4ExpDesc& d, uint32_t len, uint32_t rows)
    : desc(d), max_len(len) {
  allocate(ctx, *this, mtp_sizes(d, len, rows),
           [](std::string_view name) { return name == "hctl" ? l0::MemKind::Shared : l0::MemKind::Device; });
  if (len % d.idx_compress != 0)
    throw std::invalid_argument("Qwen4ExpMtpBuffers: max_len " + std::to_string(len) + " is not whole indexer blocks");
}

void* Qwen4ExpMtpBuffers::k() const { return pool ? pool->mtp_k() : kv.ptr(); }
void* Qwen4ExpMtpBuffers::v() const {
  return pool ? pool->mtp_v() : static_cast<uint8_t*>(kv.ptr()) + size_t(max_len) * kv_row_bytes(desc);
}
void* Qwen4ExpMtpBuffers::k_scale() const { return pool ? pool->mtp_k_scale() : kv_scale.ptr(); }
void* Qwen4ExpMtpBuffers::v_scale() const {
  return pool ? pool->mtp_v_scale()
              : static_cast<uint8_t*>(kv_scale.ptr()) + size_t(max_len) * kv_scale_row_bytes(desc);
}
void* Qwen4ExpMtpBuffers::keys() const { return pool ? pool->mtp_idx_keys.ptr() : idx_keys.ptr(); }

size_t Qwen4ExpMtpBuffers::bytes(gs::Group g) const { return gs::buffer_bytes<l0::Mem, MtpSizes>(*this, g); }

void Qwen4ExpMtpBuffers::zero(l0::CmdList& imm, uint32_t kv_end) {
  const bool rows = !pool && kv_end < max_len;
  gs::zero<l0::Mem, MtpSizes>(*this, [&](l0::Mem& m) {
    if (!rows || (&m != &kv && &m != &kv_scale && &m != &idx_keys)) imm.fill(m.ptr(), 0u, m.size());
  });
  if (!rows) return;
  zero_kv_rows(imm, kv.ptr(), kv_row_bytes(desc), max_len, kv_end);
  zero_kv_rows(imm, kv_scale.ptr(), kv_scale_row_bytes(desc), max_len, kv_end);
  imm.fill(idx_keys.ptr(), 0u, size_t((kv_end + desc.idx_compress - 1) / desc.idx_compress) * idx_key_slot_bytes(desc));
}

// --- the KV page pool (several requests) ---------------------------------------------------------------------
Qwen4ExpPool::Qwen4ExpPool(l0::Context& ctx, const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t dev,
                           uint32_t len, const model::Qwen4ExpDesc* hd)
    : desc(d), head(hd), placement(p), device(dev), rows(pool_rows(d, len)), cap_pages(kv_pages(len)) {
  const bool grows = d.pool_borrow != 0;
  // growing: the K / V, scales and keys reserved at the ceiling (a tensor no page fills - the scales of bf16 rows, the
  // head's off its device - stays its one line of device memory)
  allocate(ctx, *this, pool_sizes(d, p, len, hd, pool_ceiling(d, len)), [&](std::string_view name) {
    if (!grows || name == "page_table") return l0::MemKind::Device;
    const bool scale = name == "kv_scale" || name == "mtp_kv_scale", mtp = name.starts_with("mtp_");
    return (scale && kv_scale_row_bytes(d) == 0) || (mtp && !hd) ? l0::MemKind::Device : l0::MemKind::Reserved;
  });
  model::validate(p, d);
  if (len % d.idx_compress != 0)
    throw std::invalid_argument("Qwen4ExpPool: max_len " + std::to_string(len) + " is not whole indexer blocks");
  // every page as zero as a fresh request's contiguous KV; an entry no page backs reads page 0 (never read or written)
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  if (grows) {
    // the slices in pool_page_bytes' order, each from its tensor's accessor
    std::vector<KvSlice> slices;
    const std::vector<size_t> pb = pool_page_bytes(d, p, hd);
    const auto add = [&](void* va) { slices.push_back({static_cast<uint8_t*>(va), pb.at(slices.size())}); };
    const auto kv_of = [&](void* k, void* v, void* ks, void* vs, void* keys, const model::Qwen4ExpDesc& x) {
      add(k);
      add(v);
      if (kv_scale_row_bytes(x) != 0) {
        add(ks);
        add(vs);
      }
      add(keys);
    };
    for (uint32_t l = 0; l < p.layers; ++l)
      if (d.is_qsa(l)) kv_of(k_layer(l), v_layer(l), k_scale_layer(l), v_scale_layer(l), idx_keys_layer(l), d);
    if (hd) kv_of(mtp_k(), mtp_v(), mtp_k_scale(), mtp_v_scale(), mtp_idx_keys.ptr(), *hd);
    vm = std::make_unique<l0::ZeVm>(ctx);
    elastic = std::make_unique<ElasticKv>(*vm, std::move(slices), pool_pages(d, len), d.pool_seg, d.pool_borrow);
    for (const auto& [ptr, bytes] : elastic->runs(0, elastic->base())) imm.fill(ptr, 0u, bytes);
    for (const l0::Mem* m : {&kv, &kv_scale, &idx_keys, &mtp_kv, &mtp_kv_scale, &mtp_idx_keys, &page_table})
      if (m->kind() == l0::MemKind::Device) imm.fill(m->ptr(), 0u, m->size());
    return;
  }
  for (const l0::Mem* m : {&kv, &kv_scale, &idx_keys, &mtp_kv, &mtp_kv_scale, &mtp_idx_keys, &page_table})
    imm.fill(m->ptr(), 0u, m->size());
}

uint32_t Qwen4ExpPool::borrow(l0::CmdList& imm) {
  const uint32_t first = elastic->pages(), j = elastic->borrow();
  for (const auto& [ptr, bytes] : elastic->runs(first, elastic->seg_pages())) imm.fill(ptr, 0u, bytes);
  return j;
}
uint32_t Qwen4ExpPool::give_back() { return elastic->give_back(); }

static uint32_t pool_index(const Qwen4ExpPool& p, uint32_t layer, const char* what) {
  if (layer >= p.placement.layers || !p.desc.is_qsa(layer))
    throw std::logic_error(std::string("Qwen4ExpPool::") + what + ": layer " + std::to_string(layer) +
                           " is not a QSA layer of device " + std::to_string(p.device));
  return kind_index(p.desc, 0, layer);
}
void* Qwen4ExpPool::k_layer(uint32_t layer) const {
  return static_cast<uint8_t*>(kv.ptr()) + size_t(pool_index(*this, layer, "k_layer")) * 2 * kv_rows_bytes(desc, rows);
}
void* Qwen4ExpPool::v_layer(uint32_t layer) const {
  return static_cast<uint8_t*>(k_layer(layer)) + kv_rows_bytes(desc, rows);
}
void* Qwen4ExpPool::k_scale_layer(uint32_t layer) const {
  return static_cast<uint8_t*>(kv_scale.ptr()) +
         size_t(pool_index(*this, layer, "k_scale_layer")) * 2 * rows * kv_scale_row_bytes(desc);
}
void* Qwen4ExpPool::v_scale_layer(uint32_t layer) const {
  return static_cast<uint8_t*>(k_scale_layer(layer)) + size_t(rows) * kv_scale_row_bytes(desc);
}
void* Qwen4ExpPool::idx_keys_layer(uint32_t layer) const {
  return static_cast<uint8_t*>(idx_keys.ptr()) +
         size_t(pool_index(*this, layer, "idx_keys_layer")) * (rows / desc.idx_compress) * idx_key_slot_bytes(desc);
}
size_t Qwen4ExpPool::bytes(gs::Group g) const {
  size_t n = gs::buffer_bytes<l0::Mem, PoolSizes>(*this, g);
  if (!elastic || g != gs::Group::Kv) return n;
  for (const l0::Mem* m : {&kv, &kv_scale, &idx_keys, &mtp_kv, &mtp_kv_scale, &mtp_idx_keys})
    if (m->kind() == l0::MemKind::Reserved) n -= m->size();
  return n + elastic->kv_bytes() / elastic->pages() * elastic->ceiling();
}

void Qwen4ExpPool::zero_rows(l0::CmdList& imm, uint32_t page, uint32_t n) const {
  if (n == 0) return;
  const size_t r0 = size_t(page) * kKvPage;
  const uint32_t blk = desc.idx_compress, b0 = page * (kKvPage / blk), nb = (n + blk - 1) / blk;
  // one layer's K / V (rows of `row` bytes over `all` rows a half), its scales likewise, its keys; a fill is whole
  // words (a tp card's scale row is 2 B: an odd count zeroes the next row's scale too, unwritten and zero already)
  const auto zero_kv = [&](void* k, size_t row, size_t all) {
    if (row == 0) return;
    const size_t bytes = (n * row + 3) / 4 * 4;
    imm.fill(static_cast<uint8_t*>(k) + r0 * row, 0u, bytes);              // K
    imm.fill(static_cast<uint8_t*>(k) + (all + r0) * row, 0u, bytes);      // V
  };
  for (uint32_t l = 0; l < placement.layers; ++l) {
    if (!desc.is_qsa(l)) continue;
    zero_kv(k_layer(l), kv_row_bytes(desc), rows);
    zero_kv(k_scale_layer(l), kv_scale_row_bytes(desc), rows);
    imm.fill(static_cast<uint8_t*>(idx_keys_layer(l)) + size_t(b0) * idx_key_slot_bytes(desc), 0u,
             size_t(nb) * idx_key_slot_bytes(desc));
  }
  if (head) {
    zero_kv(mtp_k(), kv_row_bytes(*head), rows);
    zero_kv(mtp_k_scale(), kv_scale_row_bytes(*head), rows);
    imm.fill(static_cast<uint8_t*>(mtp_idx_keys.ptr()) + size_t(b0) * idx_key_slot_bytes(*head), 0u,
             size_t(nb) * idx_key_slot_bytes(*head));
  }
}

const l0::Mem* Qwen4ExpPool::snap_mem(SnapTensor t) const {
  switch (t) {
    case SnapTensor::Kv: return &kv;
    case SnapTensor::KvScale: return &kv_scale;
    case SnapTensor::IdxKeys: return &idx_keys;
    case SnapTensor::MtpKv: return head ? &mtp_kv : nullptr;
    case SnapTensor::MtpKvScale: return head ? &mtp_kv_scale : nullptr;
    case SnapTensor::MtpIdxKeys: return head ? &mtp_idx_keys : nullptr;
    default: return nullptr;
  }
}

std::vector<std::pair<void*, size_t>> Qwen4ExpBuffers::lend_regions() const {
  std::vector<std::pair<void*, size_t>> r;
  for (const l0::Mem* m : {&gdn_state, &conv_ring, &H, &xn, &x, &partials, &down_f32, &inj, &ab, &gdn_o, &idx_f32, &idx_q,
                           &scores, &attn_q, &attn_gate, &attn_part, &attn_out, &moe_h, &y, &ple_e, &ple_kv})
    r.push_back({m->ptr(), m->size()});
  for (const std::unique_ptr<l0::Mem>& m : {std::cref(gdn_pend), std::cref(wide_idx), std::cref(ple_gated), std::cref(ple_gn)})
    if (m) r.push_back({m->ptr(), m->size()});
  std::sort(r.begin(), r.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
  return r;
}

}  // namespace runtime::qwen4exp
