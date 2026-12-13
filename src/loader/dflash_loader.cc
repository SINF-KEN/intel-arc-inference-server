#include "loader/dflash_loader.h"

#include <chrono>
#include <cstdio>
#include <format>
#include <print>
#include <stdexcept>
#include <string>

#include "common/bf16.h"
#include "l0/cmdlist.h"
#include "loader/dflash_repack.h"
#include "loader/dflash_tp_split.h"
#include "model/qwen35.h"

// dflash_loader.cc - the upload half of the DFlash drafter loader (dflash_loader.h). Each piece is built on the host
// by DFlashCheckpoint and uploaded at once on a synchronous immediate list, so the host holds one linear at a time.
namespace loader {
namespace {
DeviceWeight upload_linear(l0::Context& ctx, l0::CmdList& imm, const DFlashHostLinear& h, size_t& bytes) {
  bytes += h.bytes();
  if (h.kind == model::WeightKind::Int4)
    return DeviceWeight{upload(ctx, imm, h.int4.data(), h.int4.size() * 4), nullptr, h.shape(), model::WeightKind::Int4};
  if (h.kind == model::WeightKind::Int8) {
    DeviceWeight w{upload(ctx, imm, h.i8.data(), h.i8.size()), upload_u(ctx, imm, h.scales.data(), h.scales.size() * 4),
                   h.shape(), model::WeightKind::Int8};
    return w;
  }
  return DeviceWeight{upload(ctx, imm, h.bf16.data(), h.bf16.size() * 2), nullptr, h.shape(), model::WeightKind::Bf16};
}
std::unique_ptr<DeviceWeight> upload_linear_u(l0::Context& ctx, l0::CmdList& imm, const DFlashHostLinear& h,
                                              size_t& bytes) {
  return std::make_unique<DeviceWeight>(upload_linear(ctx, imm, h, bytes));
}
l0::Mem upload_f32(l0::Context& ctx, l0::CmdList& imm, const std::vector<float>& v, size_t& bytes) {
  bytes += v.size() * 4;
  return upload(ctx, imm, v.data(), v.size() * 4);
}

}  // namespace

DFlashWeights load_drafter(l0::Context& ctx, const std::string& snapshot_or_repo, const LoadedModel& target,
                           DraftFormat format, unsigned threads, bool candidate_head, unsigned candidate_bits,
                           unsigned candidates, int tp_rank) {
  if (!target.desc) throw std::runtime_error("load_drafter: the target model is not loaded");
  const auto& head = target.linears.at({kTopLevel, model::LinearId::LmHead});
  if (candidate_head && head.kind != model::WeightKind::Int8)
    throw std::runtime_error("DFlash candidate head needs the target's int8 head for exact rerank");
  // a TP card's head is its vocabulary half; the drafter is held to the whole vocabulary.
  auto w = load_drafter(ctx, snapshot_or_repo, *target.desc, head.shape.N * (tp_rank >= 0 ? 2u : 1u), target.embed,
                        format, threads, tp_rank);
  if (candidate_head && candidate_bits == 2 && tp_rank < 0 && target.cand_head) {
    w.candidate_bits = 2;   // the target's own 2-bit copy (loaded beside its MTP head), counted there
    if (candidates != 64 && candidates != 80) throw std::runtime_error("DFlash candidate head: 64 or 80 candidates");
    w.candidates = candidates;
    w.candidate_head = target.cand_head;
  } else if (candidate_head) {
    const auto start = std::chrono::steady_clock::now();
    l0::CmdList imm = l0::CmdList::immediate(ctx);
    l0::Mem rows(ctx, l0::MemKind::Host, head.mem.size());
    std::vector<float> scales(head.shape.N);
    imm.copy(rows.ptr(), head.mem.ptr(), rows.size());
    imm.copy(scales.data(), head.scales->ptr(), scales.size() * 4);
    const auto quant_start = std::chrono::steady_clock::now();
    if (candidate_bits != 4 && candidate_bits != 2) throw std::runtime_error("DFlash candidate head: 4 or 2 bits");
    const auto h = candidate_bits == 2 ? dflash_candidate_head2(rows.as<int8_t>(), scales.data(), head.shape.K, head.shape.N)
                                       : dflash_candidate_head(rows.as<int8_t>(), scales.data(), head.shape.K, head.shape.N);
    w.candidate_bits = candidate_bits;
    if (candidates != 64 && candidates != 80) throw std::runtime_error("DFlash candidate head: 64 or 80 candidates");
    w.candidates = candidates;
    w.quant_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - quant_start).count();
    w.candidate_head = upload_linear_u(ctx, imm, h, w.bytes);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    w.seconds += seconds;
    std::string line;
    line = std::format("DFlash candidate head: int{:d} g64, top{:d} with exact int8 rerank, {:d} B, {:.1f} s",
      candidate_bits, candidates, h.bytes(), seconds);
    w.line += "; ";
    w.line += line;
    std::print("{}\n", line);
  }
  return w;
}

std::shared_ptr<const DeviceWeight> candidate_head2(l0::Context& ctx, const DeviceWeight& int8_head, size_t& bytes) {
  if (int8_head.kind != model::WeightKind::Int8) throw std::runtime_error("candidate_head2: the head is not int8");
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  l0::Mem rows(ctx, l0::MemKind::Host, int8_head.mem.size());
  std::vector<float> scales(int8_head.shape.N);
  imm.copy(rows.ptr(), int8_head.mem.ptr(), rows.size());
  imm.copy(scales.data(), int8_head.scales->ptr(), scales.size() * 4);
  return upload_linear_u(
      ctx, imm, dflash_candidate_head2(rows.as<int8_t>(), scales.data(), int8_head.shape.K, int8_head.shape.N), bytes);
}

namespace {
// The upload once the checkpoint is held to its target (both overloads below).
DFlashWeights load_checked(l0::Context& ctx, const DFlashCheckpoint& ck, uint32_t target_hidden, uint32_t vocab_rows,
                           const l0::Mem& target_embed, DraftFormat format, unsigned threads, int tp_rank,
                           std::chrono::steady_clock::time_point t0) {
  if (target_embed.size() < size_t(vocab_rows) * target_hidden * 2)
    throw std::runtime_error("load_drafter: the target embedding is smaller than [vocab rows][hidden] bf16");
  // a TP card's half - its descriptor, its piece of every layer linear (loader/dflash_tp_split.h).
  if (tp_rank > 1) throw std::runtime_error("load_drafter: tp_rank " + std::to_string(tp_rank));
  const model::DFlashDesc d = tp_rank < 0 ? ck.desc() : model::dflash_tp_card_desc(ck.desc());

  DFlashWeights w;
  w.desc = d;
  w.format = format;
  w.packed = ck.packed();
  w.target_hidden = ck.target_hidden();
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  size_t bytes = 0;
  double quant = 0;
  auto timed = [&](auto&& build) {
    const auto q0 = std::chrono::steady_clock::now();
    auto h = build();
    quant += std::chrono::duration<double>(std::chrono::steady_clock::now() - q0).count();
    return h;
  };

  w.fc = upload_linear_u(ctx, imm, timed([&] { return ck.fc(format, threads); }), bytes);
  w.hidden_norm = std::make_unique<l0::Mem>(upload_f32(ctx, imm, ck.hidden_norm(), bytes));
  w.final_norm = std::make_unique<l0::Mem>(upload_f32(ctx, imm, ck.final_norm(), bytes));
  for (uint32_t l = 0; l < d.layers; ++l) {
    using L = DFlashLinear;
    auto lin = [&](L which) {
      DFlashHostLinear h = timed([&] { return ck.layer_linear(l, which, format, threads); });
      return tp_rank < 0 ? h : dflash_tp_layer_linear(ck.desc(), which, uint32_t(tp_rank), h);
    };
    DeviceWeight qkv = upload_linear(ctx, imm, lin(L::Qkv), bytes);
    DeviceWeight o = upload_linear(ctx, imm, lin(L::O), bytes);
    DeviceWeight gu = upload_linear(ctx, imm, lin(L::GateUp), bytes);
    DeviceWeight dn = upload_linear(ctx, imm, lin(L::Down), bytes);
    l0::Mem norms = upload_f32(ctx, imm, ck.layer_norms(l), bytes);
    w.layers.push_back(DFlashLayerWeights{std::move(qkv), std::move(o), std::move(gu), std::move(dn), nullptr,
                                          nullptr, std::move(norms)});
    if (d.v2()) {
      w.layers.back().attn_kproj = upload_linear_u(ctx, imm, lin(L::AttnKproj), bytes);
      w.layers.back().mlp_kproj = upload_linear_u(ctx, imm, lin(L::MlpKproj), bytes);
    }
  }
  w.qk_norm = std::make_unique<l0::Mem>(upload_f32(ctx, imm, ck.qk_norms(), bytes));
  if (d.v2()) {
    w.conv_base = std::make_unique<l0::Mem>(upload_f32(ctx, imm, ck.conv_bases(), bytes));
    w.sel_proj = upload_linear_u(ctx, imm, timed([&] { return ck.selector_projection(format, threads); }), bytes);
  }
  if (d.v2() || d.dspark()) {   // Kolibri DSpark: the Markov head's w1 / w2 as the selector's codebooks (df_select V2)
    const size_t cb = size_t(d.vocab) * d.sel_rank * 2;
    w.pred = upload_u(ctx, imm, ck.codebook(false), cb);
    w.succ = upload_u(ctx, imm, ck.codebook(true), cb);
    bytes += 2 * cb;
  }
  if (d.dspine()) {   // the bridge whole on every card (a TP card's too: both run it on the same rows)
    auto br = std::make_unique<DSpineBridgeWeights>();
    for (uint32_t l = 0; l < d.layers; ++l) {
      br->read.push_back(upload_linear(ctx, imm, ck.bridge_linear(BridgeLinear::Read, l), bytes));
      br->write.push_back(upload_linear(ctx, imm, ck.bridge_linear(BridgeLinear::Write, l), bytes));
    }
    br->packed = upload_linear_u(ctx, imm, ck.bridge_linear(BridgeLinear::Packed, 0), bytes);
    br->bias = std::make_unique<l0::Mem>(upload_f32(ctx, imm, ck.bridge_bias(), bytes));
    const DSpineTables t = ck.serial_tables();
    const size_t tg = size_t(d.vocab) * d.sel_rank * 2;
    br->tg = upload_u(ctx, imm, t.tg, tg);
    br->tsv = upload_u(ctx, imm, t.tsv, 2 * tg);
    bytes += 3 * tg;
    w.bridge = std::move(br);
  }
  // The mask row: the checkpoint's, else the target's embedding row (bf16 -> fp32, exact).
  std::vector<float> mask = ck.mask_embedding();
  w.mask_from_checkpoint = !mask.empty();
  if (mask.empty()) {
    l0::Mem stage(ctx, l0::MemKind::Host, size_t(d.hidden) * 2);
    imm.copy(stage.ptr(), static_cast<const uint8_t*>(target_embed.ptr()) + size_t(d.mask_id) * d.hidden * 2,
             size_t(d.hidden) * 2);
    const uint16_t* row = stage.as<uint16_t>();
    mask.resize(d.hidden);
    for (uint32_t i = 0; i < d.hidden; ++i) mask[i] = common::bf16_to_f32(row[i]);
  }
  w.mask_row = std::make_unique<l0::Mem>(upload_f32(ctx, imm, mask, bytes));

  const size_t want = dflash_weight_bytes(d, w.target_hidden, format).total();
  if (bytes != want)
    throw std::runtime_error("load_drafter: allocated " + std::to_string(bytes) + " B, the layout formula says " +
                             std::to_string(want) + " B (loader/dflash_layout.h)");
  w.bytes = bytes;
  w.quant_seconds = quant;
  w.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::string taps;
  for (uint32_t t : d.taps) taps += (taps.empty() ? "" : "/") + std::to_string(t);
  std::string buf;
  buf = std::format(
    "DFlash drafter: {}, {:d} layers, taps {}, block {:d}, {} ({} {:.1f} s), mask row from the {}, {:d} B, {:.1f} s",
    d.architecture.c_str(), d.layers, taps.c_str(), d.block, draft_format_name(format),
    format == DraftFormat::Bf16 ? "tiled at load"
    : ck.packed()               ? "AutoRound, repacked at load"
                                : "quantised at load",
    quant,
    w.mask_from_checkpoint ? "checkpoint" : "target's embedding", bytes, w.seconds);
  w.line = buf;
  std::print("{}\n", buf);
  return w;
}
}  // namespace

DFlashWeights load_drafter(l0::Context& ctx, const std::string& snapshot_or_repo, const model::ModelDesc& target,
                           uint32_t vocab_rows, const l0::Mem& target_embed, DraftFormat format, unsigned threads,
                           int tp_rank) {
  const auto t0 = std::chrono::steady_clock::now();
  const DFlashCheckpoint ck(snapshot_or_repo);
  ck.check_target(target, vocab_rows);
  return load_checked(ctx, ck, target.hidden, vocab_rows, target_embed, format, threads, tp_rank, t0);
}

DFlashWeights load_drafter(l0::Context& ctx, const std::string& snapshot_or_repo, const model::DFlashTargetShape& target,
                           const l0::Mem& target_embed, DraftFormat format, unsigned threads) {
  const auto t0 = std::chrono::steady_clock::now();
  const DFlashCheckpoint ck(snapshot_or_repo);
  ck.check_target(target);
  return load_checked(ctx, ck, target.hidden, target.vocab_rows, target_embed, format, threads, -1, t0);
}

}  // namespace loader
