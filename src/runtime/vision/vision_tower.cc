#include "runtime/vision/vision_tower.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/json.h"
#include "kernels/vision/vision_kernels.h"
#include "l0/cmdlist.h"
#include "l0/memory.h"
#include "loader/safetensors.h"
#include "loader/snapshot.h"
#include "runtime/prefill/context.h"
#include "runtime/prefill/gemm_l0.h"
#include "runtime/prefill/kernels.h"

namespace runtime::vision {
namespace {

namespace kv = kernels::vision;
using prefill::arg_val;
using prefill::PtrArg;

// Rows of one GEMM chunk: the fp32 sums (C), the MLP / merger activations and the features' staging are this many
// rows wide however large the image, so the scratch grows by the residual, the norm output and q, k, v only.
constexpr uint32_t kChunk = 2048;
constexpr size_t kAlign = 256;   // every tensor's offset (pf_gemm wants 64)

size_t up(size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }
uint32_t pad32(uint32_t v) { return (v + 31) / 32 * 32; }

std::string with_slash(const std::string& dir) { return !dir.empty() && dir.back() != '/' ? dir + "/" : dir; }
bool is_visual(const std::string& name) { return name.rfind("model.visual.", 0) == 0; }

// The linears' widths as pf_gemm takes them: N padded to 256 columns inside the weight (the padding is zero), K a
// multiple of 32 (fc2's 4,304 becomes 4,320: its extra weight rows are zero, and fc1's padded output columns are
// zero weights and zero bias, so GELU leaves exact zeros there).
struct Dims {
  uint32_t H, qkv, mlp, mlpk, mw, out, pd;
  uint32_t n_h, n_qkv, n_fc1, n_mw, n_out;   // padded N of the linears with N = H, 3H, mlp, merger width, out_hidden
  explicit Dims(const VisionDesc& d)
      : H(d.hidden), qkv(3 * d.hidden), mlp(d.mlp), mlpk(pad32(d.mlp)), mw(d.hidden * d.merge * d.merge),
        out(d.out_hidden), pd(d.patch_dim()), n_h(prefill::pad256(H)), n_qkv(prefill::pad256(qkv)),
        n_fc1(prefill::pad256(mlp)), n_mw(prefill::pad256(mw)), n_out(prefill::pad256(out)) {}
};

struct Cut {
  size_t off = 0;
  size_t take(size_t bytes) {
    const size_t o = off;
    off += up(bytes);
    return o;
  }
};

struct BlockOff {
  size_t ln1w, ln1b, qkvw, qkvb, projw, projb, ln2w, ln2b, fc1w, fc1b, fc2w, fc2b;
};
struct WeightLayout {
  size_t embed_w, embed_b, pos, inv_freq, mln_w, mln_b, m1_w, m1_b, m2_w, m2_b, total;
  std::vector<BlockOff> blocks;
};

// bf16 linears transposed to [K][N padded]; vectors as they are (fc1's bias padded with zeros to mlpk).
WeightLayout weight_layout(const VisionDesc& d) {
  const Dims s(d);
  Cut c;
  WeightLayout w;
  w.embed_w = c.take(size_t(s.pd) * s.n_h * 2);
  w.embed_b = c.take(size_t(s.H) * 2);
  w.pos = c.take(size_t(d.pos_side) * d.pos_side * s.H * 2);
  w.inv_freq = c.take(size_t(d.head_dim / 4) * 4);
  for (uint32_t l = 0; l < d.depth; ++l) {
    BlockOff b;
    b.ln1w = c.take(size_t(s.H) * 2);
    b.ln1b = c.take(size_t(s.H) * 2);
    b.qkvw = c.take(size_t(s.H) * s.n_qkv * 2);
    b.qkvb = c.take(size_t(s.qkv) * 2);
    b.projw = c.take(size_t(s.H) * s.n_h * 2);
    b.projb = c.take(size_t(s.H) * 2);
    b.ln2w = c.take(size_t(s.H) * 2);
    b.ln2b = c.take(size_t(s.H) * 2);
    b.fc1w = c.take(size_t(s.H) * s.n_fc1 * 2);
    b.fc1b = c.take(size_t(s.mlpk) * 2);
    b.fc2w = c.take(size_t(s.mlpk) * s.n_h * 2);
    b.fc2b = c.take(size_t(s.H) * 2);
    w.blocks.push_back(b);
  }
  w.mln_w = c.take(size_t(s.H) * 2);
  w.mln_b = c.take(size_t(s.H) * 2);
  w.m1_w = c.take(size_t(s.mw) * s.n_mw * 2);
  w.m1_b = c.take(size_t(s.mw) * 2);
  w.m2_w = c.take(size_t(s.mw) * s.n_out * 2);
  w.m2_b = c.take(size_t(s.out) * 2);
  w.total = c.off;
  return w;
}

struct ScratchLayout {
  size_t x, xn, qkv, c, act, out, pin, total;
  uint32_t rows_cap, chunk;   // the patch rows the buffers hold (a multiple of 256), the GEMM chunk's rows
};

ScratchLayout scratch_layout(const VisionDesc& d, uint32_t max_patches) {
  const Dims s(d);
  ScratchLayout l;
  l.rows_cap = prefill::pad256(max_patches);
  l.chunk = std::min(l.rows_cap, kChunk);
  // the merger's GEMM reads the norm output as [patches / 4][mw] rows, up to the 256-row tile past the last
  const size_t merged_rows = prefill::pad256(max_patches / (d.merge * d.merge));
  Cut c;
  l.x = c.take(size_t(l.rows_cap) * s.H * 2);
  l.xn = c.take(std::max(size_t(l.rows_cap) * s.H, merged_rows * s.mw) * 2);
  l.qkv = c.take(size_t(3) * d.heads * l.rows_cap * d.head_dim * 2);
  l.c = c.take(size_t(l.chunk) * std::max({s.n_qkv, s.n_fc1, s.n_mw, s.n_out}) * 4);
  l.act = c.take(size_t(l.chunk) * std::max(s.mlpk, s.mw) * 2);
  l.out = c.take(size_t(l.chunk) * s.out * 2);
  l.pin = c.take(size_t(l.chunk) * s.pd * 2);
  l.total = c.off;
  return l;
}

}  // namespace

VisionDesc vision_desc(const std::string& snapshot_dir) {
  const std::string path = with_slash(snapshot_dir) + "config.json";
  const common::json::Value cfg = loader::read_json(path);
  const common::json::Value* vc = cfg.is_object() ? cfg.find("vision_config") : nullptr;
  if (vc == nullptr || !vc->is_object()) throw std::runtime_error(path + " has no vision_config: this checkpoint has no vision tower");
  const VisionDesc built;
  auto num = [&](const char* key, double want) {
    const common::json::Value* v = vc->find(key);
    if (v == nullptr) return;   // transformers' default, the one the kernels are built for
    if (!v->is_number() || v->num() != want)
      throw std::runtime_error(path + ": vision_config." + key + " is " + (v->is_number() ? std::to_string(v->num()) : "not a number") +
                               ", the vision kernels are built for " + std::to_string(want));
  };
  num("depth", built.depth);
  num("hidden_size", built.hidden);
  num("num_heads", built.heads);
  num("intermediate_size", built.mlp);
  num("patch_size", built.patch);
  num("temporal_patch_size", built.temporal);
  num("spatial_merge_size", built.merge);
  num("in_channels", built.in_channels);
  num("num_position_embeddings", double(built.pos_side) * built.pos_side);
  if (const common::json::Value* a = vc->find("hidden_act"); a != nullptr && (!a->is_string() || a->str() != "gelu_pytorch_tanh"))
    throw std::runtime_error(path + ": vision_config.hidden_act is not gelu_pytorch_tanh, the activation the vision kernels are built for");
  if (const common::json::Value* a = vc->find("deepstack_visual_indexes"); a != nullptr && (!a->is_array() || !a->arr().empty()))
    throw std::runtime_error(path + ": vision_config.deepstack_visual_indexes is not empty; the vision tower does not feed intermediate layers to the text model");
  VisionDesc d = built;
  if (const common::json::Value* o = vc->find("out_hidden_size"); o != nullptr) {
    if (!o->is_number() || o->num() < 1 || o->num() != double(uint32_t(o->num())))
      throw std::runtime_error(path + ": vision_config.out_hidden_size is not a width");
    d.out_hidden = uint32_t(o->num());
  }
  if (const common::json::Value* rp = vc->find("rope_parameters"); rp != nullptr && rp->is_object()) {
    if (const common::json::Value* t = rp->find("rope_theta"); t != nullptr && t->is_number()) d.rope_theta = float(t->num());
    if (const common::json::Value* t = rp->find("rope_type"); t != nullptr && (!t->is_string() || t->str() != "axial"))
      throw std::runtime_error(path + ": vision_config.rope_parameters.rope_type is not axial, the rope the vision kernels are built for");
  }
  if (d.rope_theta != built.rope_theta)
    throw std::runtime_error(path + ": vision_config rope_theta is " + std::to_string(d.rope_theta) + ", the vision kernels are built for " +
                             std::to_string(built.rope_theta));
  // The text model's M-RoPE: the _MR kernels bake its sections (an image's h and w positions reach the frequencies the
  // config names only if they agree), so a checkpoint that names others is refused here, where the tower is loaded.
  const common::json::Value* text = cfg.find("text_config");
  const common::json::Value& tc = text != nullptr && text->is_object() ? *text : cfg;
  for (const char* key : {"rope_parameters", "rope_scaling"}) {
    const common::json::Value* rp = tc.find(key);
    if (rp == nullptr || !rp->is_object()) continue;
    const std::string field = std::string(text != nullptr ? "text_config." : "") + key + ".";
    if (const common::json::Value* s = rp->find("mrope_section"); s != nullptr) {
      std::string got = "not three numbers";
      if (s->is_array() && s->arr().size() == 3 && std::ranges::all_of(s->arr(), &common::json::Value::is_number)) {
        got.clear();
        for (const common::json::Value& v : s->arr()) got += (got.empty() ? "[" : ", ") + std::format("{}", v.num());
        got += "]";
      }
      const auto& want = kernels::vision::kMropeSection;
      const std::string built_for = std::format("[{}, {}, {}]", want[0], want[1], want[2]);
      if (got != built_for)
        throw std::runtime_error(std::format("{}: {}mrope_section is {}, the M-RoPE kernels are built for {} "
                                             "(MROPE_H_END {}, MROPE_W_END {})", path, field, got, built_for,
                                             kernels::vision::kMropeHEnd, kernels::vision::kMropeWEnd));
    }
    if (const common::json::Value* i = rp->find("mrope_interleaved"); i != nullptr && !(i->is_bool() && i->boolean()))
      throw std::runtime_error(path + ": " + field + "mrope_interleaved is " + (i->is_bool() ? "false" : "not a bool") +
                               ", the M-RoPE kernels are built for true (h and w on every third frequency)");
  }
  return d;
}

bool has_vision(const std::string& snapshot_dir) {
  const std::string dir = with_slash(snapshot_dir);
  const common::json::Value cfg = loader::read_json(dir + "config.json");
  if (!cfg.is_object() || cfg.find("vision_config") == nullptr) return false;
  if (std::ifstream(dir + "model.safetensors.index.json").good()) {
    const common::json::Value index = loader::read_json(dir + "model.safetensors.index.json");
    const common::json::Value* wm = index.is_object() ? index.find("weight_map") : nullptr;
    if (wm == nullptr || !wm->is_object()) return false;
    return std::any_of(wm->obj().begin(), wm->obj().end(), [](const auto& e) { return is_visual(e.first); });
  }
  const loader::SafetensorsSet set(dir, true);
  return set.tensors().count("model.visual.patch_embed.proj.weight") != 0;
}

size_t weight_bytes(const VisionDesc& d) { return weight_layout(d).total; }
size_t scratch_bytes(const VisionDesc& d, uint32_t max_patches) { return scratch_layout(d, max_patches).total; }

struct VisionTower::Device {
  Device(l0::Context& ctx_, const VisionDesc& d_, uint32_t max_patches)
      : ctx(ctx_), d(d_), s(d_), wl(weight_layout(d_)), sl(scratch_layout(d_, max_patches)), cx(ctx_), kc(ctx_),
        w(ctx_, l0::MemKind::Device, wl.total), sc(ctx_, l0::MemKind::Device, sl.total), io(l0::CmdList::immediate(ctx_)) {}

  l0::Context& ctx;
  VisionDesc d;
  Dims s;
  WeightLayout wl;
  ScratchLayout sl;
  prefill::Context cx;
  prefill::KernelCache kc;
  l0::Mem w, sc;
  l0::CmdList io;   // the synchronous list the caller's (pageable) memory crosses on, with the compute list idle
  uint32_t last_rows = 0;

  uint16_t* wt(size_t off) const { return reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(w.ptr()) + off); }
  uint16_t* sp(size_t off) const { return reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(sc.ptr()) + off); }
  float* cbuf() const { return reinterpret_cast<float*>(static_cast<uint8_t*>(sc.ptr()) + sl.c); }

  void load(const std::string& dir) {
    const std::string snap = with_slash(dir);
    const std::function<bool(const std::string&)> skip = [](const std::string& n) { return !is_visual(n); };
    const loader::SafetensorsSet set(snap, skip);
    l0::CmdList& imm = io;
    auto tensor = [&](const std::string& name, std::vector<uint64_t> shape) -> const uint16_t* {
      const auto it = set.tensors().find("model.visual." + name);
      if (it == set.tensors().end())
        throw std::runtime_error("vision tower: " + snap + " has no model.visual." + name + "; it is not a checkpoint with the vision tower");
      if (it->second.dtype != "BF16" || it->second.shape != shape)
        throw std::runtime_error("vision tower: model.visual." + name + " is not the bf16 tensor of the expected shape");
      return reinterpret_cast<const uint16_t*>(set.data(it->second));
    };
    std::vector<uint16_t> stage;
    // a Linear's weight [N][K] to [Kp][Np] (K-major rows of N, zero past N and K), 64 x 64 blocks
    auto linear = [&](const std::string& name, uint32_t N, uint32_t K, uint32_t Kp, uint32_t Np, size_t off) {
      const uint16_t* src = tensor(name, {N, K});
      stage.assign(size_t(Kp) * Np, 0);
      for (uint32_t n0 = 0; n0 < N; n0 += 64)
        for (uint32_t k0 = 0; k0 < K; k0 += 64)
          for (uint32_t n = n0; n < std::min(n0 + 64, N); ++n)
            for (uint32_t k = k0; k < std::min(k0 + 64, K); ++k) stage[size_t(k) * Np + n] = src[size_t(n) * K + k];
      imm.copy(wt(off), stage.data(), stage.size() * 2);
    };
    auto vec = [&](const std::string& name, uint32_t n, uint32_t padded, size_t off) {
      const uint16_t* src = tensor(name, {n});
      stage.assign(padded, 0);
      std::memcpy(stage.data(), src, size_t(n) * 2);
      imm.copy(wt(off), stage.data(), size_t(padded) * 2);
    };
    // the Conv3d's [H][C][T][P][P] is a Linear of the patch's C T P P values
    {
      const uint16_t* src = tensor("patch_embed.proj.weight", {s.H, d.in_channels, d.temporal, d.patch, d.patch});
      stage.assign(size_t(s.pd) * s.n_h, 0);
      for (uint32_t n = 0; n < s.H; ++n)
        for (uint32_t k = 0; k < s.pd; ++k) stage[size_t(k) * s.n_h + n] = src[size_t(n) * s.pd + k];
      imm.copy(wt(wl.embed_w), stage.data(), stage.size() * 2);
    }
    vec("patch_embed.proj.bias", s.H, s.H, wl.embed_b);
    {
      const uint16_t* pos = tensor("pos_embed.weight", {uint64_t(d.pos_side) * d.pos_side, s.H});
      imm.copy(wt(wl.pos), pos, size_t(d.pos_side) * d.pos_side * s.H * 2);
    }
    std::vector<float> inv(d.head_dim / 4);
    for (uint32_t i = 0; i < inv.size(); ++i) inv[i] = 1.0f / std::pow(d.rope_theta, float(2 * i) / float(d.head_dim / 2));
    imm.copy(wt(wl.inv_freq), inv.data(), inv.size() * 4);
    for (uint32_t l = 0; l < d.depth; ++l) {
      const std::string p = "blocks." + std::to_string(l) + ".";
      const BlockOff& b = wl.blocks[l];
      vec(p + "norm1.weight", s.H, s.H, b.ln1w);
      vec(p + "norm1.bias", s.H, s.H, b.ln1b);
      linear(p + "attn.qkv.weight", s.qkv, s.H, s.H, s.n_qkv, b.qkvw);
      vec(p + "attn.qkv.bias", s.qkv, s.qkv, b.qkvb);
      linear(p + "attn.proj.weight", s.H, s.H, s.H, s.n_h, b.projw);
      vec(p + "attn.proj.bias", s.H, s.H, b.projb);
      vec(p + "norm2.weight", s.H, s.H, b.ln2w);
      vec(p + "norm2.bias", s.H, s.H, b.ln2b);
      linear(p + "mlp.linear_fc1.weight", s.mlp, s.H, s.H, s.n_fc1, b.fc1w);
      vec(p + "mlp.linear_fc1.bias", s.mlp, s.mlpk, b.fc1b);
      linear(p + "mlp.linear_fc2.weight", s.H, s.mlp, s.mlpk, s.n_h, b.fc2w);
      vec(p + "mlp.linear_fc2.bias", s.H, s.H, b.fc2b);
    }
    vec("merger.norm.weight", s.H, s.H, wl.mln_w);
    vec("merger.norm.bias", s.H, s.H, wl.mln_b);
    linear("merger.linear_fc1.weight", s.mw, s.mw, s.mw, s.n_mw, wl.m1_w);
    vec("merger.linear_fc1.bias", s.mw, s.mw, wl.m1_b);
    linear("merger.linear_fc2.weight", s.out, s.mw, s.mw, s.n_out, wl.m2_w);
    vec("merger.linear_fc2.bias", s.out, s.out, wl.m2_b);
  }

  // C [rows][Np] fp32 = A [rows][K] x W [K][Np] (pf_gemm; the rows past `rows` up to the 256-row tile are computed and
  // never read: the buffers hold them)
  void gemm(const uint16_t* A, uint32_t lda, uint32_t rows, uint32_t K, const uint16_t* W, uint32_t Np) {
    prefill::gemm_l0(cx, kc, prefill::GemmBatch{rows, K, Np, 1, lda, Np, Np, 0, 0, 0}, A, W, cbuf(), /*transB=*/false);
  }
  void epi(kv::Epi e, uint32_t rows, uint32_t ldc, const uint16_t* bias, uint16_t* y, uint32_t ldy, uint32_t ncols) {
    cx.launch(kc(kv::epi_variant(e), "vis_epi"), rows, 1, 1,
              {PtrArg(cbuf()), arg_val(ldc), PtrArg(bias), PtrArg(y), arg_val(ldy), arg_val(ncols)});
  }
  void norm(const uint16_t* x, uint16_t* y, size_t w_off, size_t b_off, uint32_t rows) {
    cx.launch(kc("vis_ln", "vis_ln"), rows, 1, 1, {PtrArg(x), PtrArg(wt(w_off)), PtrArg(wt(b_off)), PtrArg(y)});
  }

  void run(const uint16_t* patches, uint32_t t, uint32_t h, uint32_t w_, uint16_t* out) {
    const uint32_t n = t * h * w_, H = s.H, ch = sl.chunk;
    uint16_t* x = sp(sl.x);
    uint16_t* xn = sp(sl.xn);
    uint16_t* qkv = sp(sl.qkv);
    uint16_t* act = sp(sl.act);
    uint16_t* feat = sp(sl.out);
    uint16_t* pin = sp(sl.pin);

    // patch embed + position embed -> the residual stream
    for (uint32_t r0 = 0; r0 < n; r0 += ch) {
      const uint32_t r = std::min(ch, n - r0);
      cx.wait();
      io.copy(pin, patches + size_t(r0) * s.pd, size_t(r) * s.pd * 2);
      gemm(pin, s.pd, r, s.pd, wt(wl.embed_w), s.n_h);
      cx.launch(kc("vis_embed_pos", "vis_embed_pos"), r, 1, 1,
                {PtrArg(cbuf()), arg_val(s.n_h), PtrArg(wt(wl.embed_b)), PtrArg(wt(wl.pos)), PtrArg(x), arg_val(r0),
                 arg_val(h), arg_val(w_)});
    }

    const float scale_log2 = float(1.0 / std::sqrt(double(d.head_dim)) * 1.4426950408889634);
    const uint32_t frame = h * w_, rows_total = sl.rows_cap;
    for (uint32_t l = 0; l < d.depth; ++l) {
      const BlockOff& b = wl.blocks[l];
      norm(x, xn, b.ln1w, b.ln1b, n);
      for (uint32_t r0 = 0; r0 < n; r0 += ch) {
        const uint32_t r = std::min(ch, n - r0);
        gemm(xn + size_t(r0) * H, H, r, H, wt(b.qkvw), s.n_qkv);
        cx.launch(kc("vis_qkv", "vis_qkv"), r, 1, 1,
                  {PtrArg(cbuf()), arg_val(s.n_qkv), PtrArg(wt(b.qkvb)), PtrArg(wt(wl.inv_freq)), PtrArg(qkv),
                   arg_val(r0), arg_val(rows_total), arg_val(h), arg_val(w_)});
      }
      // the attention's output goes to xn: the norm output was consumed by the qkv GEMMs above
      for (uint32_t f = 0; f < t; ++f) {
        const uint32_t seg0 = f * frame;
        cx.launch(kc("vis_flash_attn", "vis_flash_attn"), (frame + kv::kFlashQueries - 1) / kv::kFlashQueries,
                  d.heads, 1,
                  {PtrArg(qkv), PtrArg(xn), arg_val(seg0), arg_val(frame), arg_val(rows_total), arg_val(scale_log2)});
      }
      for (uint32_t r0 = 0; r0 < n; r0 += ch) {
        const uint32_t r = std::min(ch, n - r0);
        gemm(xn + size_t(r0) * H, H, r, H, wt(b.projw), s.n_h);
        epi(kv::Epi::Resid, r, s.n_h, wt(b.projb), x + size_t(r0) * H, H, H);
      }
      norm(x, xn, b.ln2w, b.ln2b, n);
      for (uint32_t r0 = 0; r0 < n; r0 += ch) {
        const uint32_t r = std::min(ch, n - r0);
        gemm(xn + size_t(r0) * H, H, r, H, wt(b.fc1w), s.n_fc1);
        epi(kv::Epi::GeluTanh, r, s.n_fc1, wt(b.fc1b), act, s.mlpk, s.mlpk);
        gemm(act, s.mlpk, r, s.mlpk, wt(b.fc2w), s.n_h);
        epi(kv::Epi::Resid, r, s.n_h, wt(b.fc2b), x + size_t(r0) * H, H, H);
      }
    }

    // the merger: the norm of each patch, four consecutive patches as one 4,608-wide row
    norm(x, xn, wl.mln_w, wl.mln_b, n);
    const uint32_t merged = n / (d.merge * d.merge);
    for (uint32_t m0 = 0; m0 < merged; m0 += ch) {
      const uint32_t r = std::min(ch, merged - m0);
      gemm(xn + size_t(m0) * s.mw, s.mw, r, s.mw, wt(wl.m1_w), s.n_mw);
      epi(kv::Epi::GeluErf, r, s.n_mw, wt(wl.m1_b), act, s.mw, s.mw);
      gemm(act, s.mw, r, s.mw, wt(wl.m2_w), s.n_out);
      epi(kv::Epi::Bias, r, s.n_out, wt(wl.m2_b), feat, s.out, s.out);
      cx.wait();
      io.copy(out + size_t(m0) * s.out, feat, size_t(r) * s.out * 2);
    }
  }
};

VisionTower::VisionTower(l0::Context& ctx, const std::string& snapshot_dir, const VisionDesc& d, uint32_t max_patches)
    : max_patches_(max_patches) {
  if (!(d == VisionDesc{.out_hidden = d.out_hidden}))
    throw std::runtime_error("vision tower: the description differs from the one the vision kernels are built for (use vision_desc())");
  if (max_patches == 0) throw std::runtime_error("vision tower: max_patches is 0");
  dev_ = std::make_unique<Device>(ctx, d, max_patches);
  dev_->load(snapshot_dir);
}

VisionTower::~VisionTower() = default;

void VisionTower::encode(const uint16_t* patches, uint32_t grid_t, uint32_t grid_h, uint32_t grid_w, uint16_t* out) {
  const uint32_t m = dev_->d.merge;
  if (grid_t == 0 || grid_h == 0 || grid_w == 0 || grid_h % m != 0 || grid_w % m != 0)
    throw std::runtime_error("vision tower: the patch grid " + std::to_string(grid_t) + " x " + std::to_string(grid_h) + " x " +
                             std::to_string(grid_w) + " needs a height and width that are multiples of " + std::to_string(m) +
                             "; resize the image to a multiple of " + std::to_string(m * dev_->d.patch) + " pixels");
  const uint64_t n = uint64_t(grid_t) * grid_h * grid_w;
  if (n > max_patches_)
    throw std::runtime_error("vision tower: the image has " + std::to_string(n) + " patches, the tower was built for at most " +
                             std::to_string(max_patches_) + "; use a smaller image or a larger limit");
  const auto t0 = std::chrono::steady_clock::now();
  dev_->run(patches, grid_t, grid_h, grid_w, out);
  dev_->last_rows = uint32_t(n);
  last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void VisionTower::read_hidden(uint16_t* out, uint32_t rows) {
  if (rows > dev_->last_rows) throw std::runtime_error("vision tower: read_hidden asks for more rows than the last encode made");
  dev_->cx.wait();
  dev_->io.copy(out, dev_->sp(dev_->sl.x), size_t(rows) * dev_->s.H * 2);
}

size_t VisionTower::device_bytes() const { return dev_->w.size() + dev_->sc.size(); }

}  // namespace runtime::vision
