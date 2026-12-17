#include "runtime/vision/inkling_tower.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/bf16.h"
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

// Rows of one GEMM chunk: the fp32 sums (C), the MLP / projector activations and the features' staging are this many
// rows wide however large the image, so the scratch grows by the residual, the norm output and q, k, v only.
constexpr uint32_t kChunk = 2048;
constexpr size_t kAlign = 256;   // every tensor's offset (pf_gemm wants 64)

size_t up(size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }
uint32_t pad32(uint32_t v) { return (v + 31) / 32 * 32; }

std::string with_slash(const std::string& dir) { return !dir.empty() && dir.back() != '/' ? dir + "/" : dir; }
bool is_visual(const std::string& name) { return name.rfind("model.visual.", 0) == 0; }

// The linears' widths as pf_gemm takes them: N padded to 256 columns inside the weight, K a multiple of 32 (the patch
// embed's 1,200 becomes 1,216: its extra weight rows are zero, and so are the extra columns of its staged input).
// A sequence is the class token and the image's patches.
struct Dims {
  uint32_t H, qkv, mlp, mw, proj, out, pd, pdk;
  uint32_t n_h, n_qkv, n_mlp, n_proj, n_out;   // padded N of the linears with N = H, 3H, mlp, proj_hidden, text_hidden
  explicit Dims(const InklingDesc& d)
      : H(d.hidden), qkv(3 * d.hidden), mlp(d.mlp), mw(d.hidden * d.merge * d.merge), proj(d.proj_hidden),
        out(d.text_hidden), pd(d.patch_dim()), pdk(pad32(d.patch_dim())), n_h(prefill::pad256(H)),
        n_qkv(prefill::pad256(qkv)), n_mlp(prefill::pad256(mlp)), n_proj(prefill::pad256(proj)),
        n_out(prefill::pad256(out)) {}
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
  size_t ln1w, ln1b, qkvw, qkvb, projw, projb, g1, ln2w, ln2b, fc1w, fc1b, fc2w, fc2b, g2;
};
struct WeightLayout {
  size_t embed_w, pos, inv_freq, zero, lnp_w, lnp_b, m1_w, m2_w, total;
  std::vector<BlockOff> blocks;
};

// bf16 linears transposed to [K][N padded]; vectors as they are; a zero vector for the Linears that have no bias.
WeightLayout weight_layout(const InklingDesc& d) {
  const Dims s(d);
  Cut c;
  WeightLayout w;
  w.embed_w = c.take(size_t(s.pdk) * s.n_h * 2);
  w.pos = c.take(size_t(d.pos_side) * d.pos_side * s.H * 2);
  w.inv_freq = c.take(size_t(d.head_dim / 4) * 4);
  w.zero = c.take(size_t(std::max({s.H, s.proj, s.out})) * 2);
  w.lnp_w = c.take(size_t(s.H) * 2);
  w.lnp_b = c.take(size_t(s.H) * 2);
  for (uint32_t l = 0; l < d.depth; ++l) {
    BlockOff b;
    b.ln1w = c.take(size_t(s.H) * 2);
    b.ln1b = c.take(size_t(s.H) * 2);
    b.qkvw = c.take(size_t(s.H) * s.n_qkv * 2);
    b.qkvb = c.take(size_t(s.qkv) * 2);
    b.projw = c.take(size_t(s.H) * s.n_h * 2);
    b.projb = c.take(size_t(s.H) * 2);
    b.g1 = c.take(size_t(s.H) * 2);
    b.ln2w = c.take(size_t(s.H) * 2);
    b.ln2b = c.take(size_t(s.H) * 2);
    b.fc1w = c.take(size_t(s.H) * s.n_mlp * 2);
    b.fc1b = c.take(size_t(s.mlp) * 2);
    b.fc2w = c.take(size_t(s.mlp) * s.n_h * 2);
    b.fc2b = c.take(size_t(s.H) * 2);
    b.g2 = c.take(size_t(s.H) * 2);
    w.blocks.push_back(b);
  }
  w.m1_w = c.take(size_t(s.mw) * s.n_proj * 2);
  w.m2_w = c.take(size_t(s.proj) * s.n_out * 2);
  w.total = c.off;
  return w;
}

struct ScratchLayout {
  size_t x, xn, qkv, c, act, out, pin, total;
  uint32_t rows_cap, chunk;   // the sequence rows the buffers hold (a multiple of 256), the GEMM chunk's rows
};

ScratchLayout scratch_layout(const InklingDesc& d, uint32_t max_patches) {
  const Dims s(d);
  ScratchLayout l;
  l.rows_cap = prefill::pad256(max_patches + 1);
  l.chunk = std::min(l.rows_cap, kChunk);
  // the projector's GEMM reads the residual stream's patch rows (from row 1) as [patches / 4][mw] rows, up to the
  // 256-row tile past the last
  const size_t merged_rows = prefill::pad256(max_patches / (d.merge * d.merge));
  Cut c;
  l.x = c.take(std::max(size_t(l.rows_cap) * s.H, s.H + merged_rows * s.mw) * 2);
  l.xn = c.take(size_t(l.rows_cap) * s.H * 2);
  l.qkv = c.take(size_t(3) * d.heads * l.rows_cap * d.head_dim * 2);
  l.c = c.take(size_t(l.chunk) * std::max({s.n_qkv, s.n_mlp, s.n_proj, s.n_out}) * 4);
  l.act = c.take(size_t(l.chunk) * std::max(s.mlp, s.proj) * 2);
  l.out = c.take(size_t(l.chunk) * s.out * 2);
  l.pin = c.take(size_t(l.chunk) * s.pdk * 2);
  l.total = c.off;
  return l;
}

}  // namespace

InklingDesc inkling_vision_desc(const std::string& snapshot_dir) {
  const std::string path = with_slash(snapshot_dir) + "config.json";
  const common::json::Value cfg = loader::read_json(path);
  const common::json::Value* vc = cfg.is_object() ? cfg.find("vision_config") : nullptr;
  if (vc == nullptr || !vc->is_object())
    throw std::runtime_error(path + " has no vision_config: this checkpoint has no vision tower");
  const InklingDesc built;
  auto num = [&](std::initializer_list<const char*> keys, double want) {
    for (const char* key : keys) {   // the key or its alias (native_patch_size / patch_size)
      const common::json::Value* v = vc->find(key);
      if (v == nullptr) continue;
      if (!v->is_number() || v->num() != want)
        throw std::runtime_error(path + ": vision_config." + key + " is " +
                                 (v->is_number() ? std::to_string(v->num()) : "not a number") +
                                 ", the Inkling vision kernels are built for " + std::to_string(want));
      return;
    }
    // absent: transformers' default, the one the kernels are built for
  };
  if (const common::json::Value* t = vc->find("model_type");
      t != nullptr && (!t->is_string() || t->str() != "inkling2_vision"))
    throw std::runtime_error(path + ": vision_config.model_type is not inkling2_vision, the tower the Inkling vision "
                                    "kernels are built for");
  num({"num_hidden_layers"}, built.depth);
  num({"hidden_size"}, built.hidden);
  num({"num_attention_heads"}, built.heads);
  num({"mlp_ratio"}, 4.0);
  num({"intermediate_size"}, built.mlp);
  num({"native_patch_size", "patch_size"}, built.patch);
  num({"adapter_merge_size", "spatial_merge_size"}, built.merge);
  num({"num_channels"}, built.in_channels);
  num({"posemb_grid_size"}, built.pos_side);
  num({"projection_hidden_dim"}, built.proj_hidden);
  if (const common::json::Value* e = vc->find("layer_norm_eps");
      e != nullptr && (!e->is_number() || std::fabs(e->num() - built.eps) > 1e-12))
    throw std::runtime_error(path + ": vision_config.layer_norm_eps is not 1e-05, the epsilon the Inkling vision "
                                    "kernels are built for");
  if (const common::json::Value* a = vc->find("hidden_act"); a != nullptr && (!a->is_string() || a->str() != "gelu"))
    throw std::runtime_error(path + ": vision_config.hidden_act is not gelu, the activation the Inkling vision kernels "
                                    "are built for");
  if (const common::json::Value* b = vc->find("projector_bias"); b != nullptr && !(b->is_bool() && !b->boolean()))
    throw std::runtime_error(path + ": vision_config.projector_bias is not false: the Inkling vision kernels run the "
                                    "projector without a bias");
  InklingDesc d = built;
  if (const common::json::Value* o = vc->find("text_hidden_size"); o != nullptr) {
    if (!o->is_number() || o->num() < 1 || o->num() != double(uint32_t(o->num())))
      throw std::runtime_error(path + ": vision_config.text_hidden_size is not a width");
    d.text_hidden = uint32_t(o->num());
  }
  if (const common::json::Value* rp = vc->find("rope_parameters"); rp != nullptr && rp->is_object()) {
    if (const common::json::Value* t = rp->find("rope_type"); t != nullptr && (!t->is_string() || t->str() != "axial"))
      throw std::runtime_error(path + ": vision_config.rope_parameters.rope_type is not axial, the rope the Inkling "
                                      "vision kernels are built for");
    if (const common::json::Value* t = rp->find("rope_theta");
        t != nullptr && (!t->is_number() || float(t->num()) != built.rope_theta))
      throw std::runtime_error(path + ": vision_config.rope_parameters.rope_theta is not " +
                               std::to_string(built.rope_theta) + ", the one the Inkling vision kernels are built for");
  }
  return d;
}

bool has_inkling_vision(const std::string& snapshot_dir) {
  const std::string dir = with_slash(snapshot_dir);
  const common::json::Value cfg = loader::read_json(dir + "config.json");
  const common::json::Value* vc = cfg.is_object() ? cfg.find("vision_config") : nullptr;
  const common::json::Value* type = vc != nullptr && vc->is_object() ? vc->find("model_type") : nullptr;
  if (type == nullptr || !type->is_string() || type->str() != "inkling2_vision") return false;
  if (std::ifstream(dir + "model.safetensors.index.json").good()) {
    const common::json::Value index = loader::read_json(dir + "model.safetensors.index.json");
    const common::json::Value* wm = index.is_object() ? index.find("weight_map") : nullptr;
    if (wm == nullptr || !wm->is_object()) return false;
    return std::any_of(wm->obj().begin(), wm->obj().end(), [](const auto& e) { return is_visual(e.first); });
  }
  const loader::SafetensorsSet set(dir, true);
  return set.tensors().count("model.visual.backbone.embeddings.patch_embedding.weight") != 0;
}

size_t weight_bytes(const InklingDesc& d) { return weight_layout(d).total; }
size_t scratch_bytes(const InklingDesc& d, uint32_t max_patches) { return scratch_layout(d, max_patches).total; }

struct InklingTower::Device {
  Device(l0::Context& ctx_, const InklingDesc& d_, uint32_t max_patches)
      : ctx(ctx_), d(d_), s(d_), wl(weight_layout(d_)), sl(scratch_layout(d_, max_patches)), cx(ctx_), kc(ctx_),
        w(ctx_, l0::MemKind::Device, wl.total), sc(ctx_, l0::MemKind::Device, sl.total),
        io(l0::CmdList::immediate(ctx_)) {}

  l0::Context& ctx;
  InklingDesc d;
  Dims s;
  WeightLayout wl;
  ScratchLayout sl;
  prefill::Context cx;
  prefill::KernelCache kc;
  l0::Mem w, sc;
  l0::CmdList io;   // the synchronous list the caller's (pageable) memory crosses on, with the compute list idle
  std::vector<uint16_t> cls;     // the class token's row: class_embedding + cls_position_embedding, rounded to bf16
  std::vector<uint16_t> stage;   // host staging for the patch rows (padded to the GEMM's K)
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
        throw std::runtime_error("vision tower: " + snap + " has no model.visual." + name +
                                 "; it is not a checkpoint with Inkling's vision tower");
      if (it->second.dtype != "BF16" || it->second.shape != shape)
        throw std::runtime_error("vision tower: model.visual." + name +
                                 " is not the bf16 tensor of the expected shape");
      return reinterpret_cast<const uint16_t*>(set.data(it->second));
    };
    std::vector<uint16_t> buf;
    // Linears' weights [N][K] (one per name, stacked along N: q, k and v make the qkv Linear) to [Kp][Np] (K-major
    // rows of N, zero past N and K), 64 x 64 blocks
    auto linear = [&](const std::vector<std::string>& names, uint32_t N, uint32_t K, uint32_t Kp, uint32_t Np,
                      size_t off) {
      buf.assign(size_t(Kp) * Np, 0);
      for (size_t i = 0; i < names.size(); ++i) {
        const uint16_t* src = tensor(names[i], {N, K});
        const uint32_t col = uint32_t(i) * N;
        for (uint32_t n0 = 0; n0 < N; n0 += 64)
          for (uint32_t k0 = 0; k0 < K; k0 += 64)
            for (uint32_t n = n0; n < std::min(n0 + 64, N); ++n)
              for (uint32_t k = k0; k < std::min(k0 + 64, K); ++k)
                buf[size_t(k) * Np + col + n] = src[size_t(n) * K + k];
      }
      imm.copy(wt(off), buf.data(), buf.size() * 2);
    };
    auto vec = [&](const std::vector<std::string>& names, uint32_t n, size_t off) {
      buf.assign(size_t(n) * names.size(), 0);
      for (size_t i = 0; i < names.size(); ++i) std::memcpy(&buf[i * n], tensor(names[i], {n}), size_t(n) * 2);
      imm.copy(wt(off), buf.data(), buf.size() * 2);
    };
    const std::string e = "backbone.embeddings.";
    linear({e + "patch_embedding.weight"}, s.H, s.pd, s.pdk, s.n_h, wl.embed_w);
    imm.copy(wt(wl.pos), tensor(e + "position_embedding", {uint64_t(d.pos_side) * d.pos_side, s.H}),
             size_t(d.pos_side) * d.pos_side * s.H * 2);
    {
      const uint16_t* a = tensor(e + "class_embedding", {s.H});
      const uint16_t* b = tensor(e + "cls_position_embedding", {s.H});
      cls.resize(s.H);
      for (uint32_t i = 0; i < s.H; ++i)
        cls[i] = common::f32_to_bf16(common::bf16_to_f32(a[i]) + common::bf16_to_f32(b[i]));
    }
    std::vector<float> inv(d.head_dim / 4);
    for (uint32_t i = 0; i < inv.size(); ++i)
      inv[i] = 1.0f / std::pow(d.rope_theta, float(2 * i) / float(d.head_dim / 2));
    imm.copy(wt(wl.inv_freq), inv.data(), inv.size() * 4);
    buf.assign(std::max({s.H, s.proj, s.out}), 0);
    imm.copy(wt(wl.zero), buf.data(), buf.size() * 2);
    vec({"backbone.ln_pre.weight"}, s.H, wl.lnp_w);
    vec({"backbone.ln_pre.bias"}, s.H, wl.lnp_b);
    for (uint32_t l = 0; l < d.depth; ++l) {
      const std::string p = "backbone.layers." + std::to_string(l) + ".";
      const std::string a = p + "self_attn.";
      const BlockOff& b = wl.blocks[l];
      vec({p + "ln_1.weight"}, s.H, b.ln1w);
      vec({p + "ln_1.bias"}, s.H, b.ln1b);
      linear({a + "q_proj.weight", a + "k_proj.weight", a + "v_proj.weight"}, s.H, s.H, s.H, s.n_qkv, b.qkvw);
      vec({a + "q_proj.bias", a + "k_proj.bias", a + "v_proj.bias"}, s.H, b.qkvb);
      linear({a + "out_proj.weight"}, s.H, s.H, s.H, s.n_h, b.projw);
      vec({a + "out_proj.bias"}, s.H, b.projb);
      vec({p + "ls_1.gamma"}, s.H, b.g1);
      vec({p + "ln_2.weight"}, s.H, b.ln2w);
      vec({p + "ln_2.bias"}, s.H, b.ln2b);
      linear({p + "mlp.c_fc.weight"}, s.mlp, s.H, s.H, s.n_mlp, b.fc1w);
      vec({p + "mlp.c_fc.bias"}, s.mlp, b.fc1b);
      linear({p + "mlp.c_proj.weight"}, s.H, s.mlp, s.mlp, s.n_h, b.fc2w);
      vec({p + "mlp.c_proj.bias"}, s.H, b.fc2b);
      vec({p + "ls_2.gamma"}, s.H, b.g2);
    }
    linear({"proj_in.weight"}, s.proj, s.mw, s.mw, s.n_proj, wl.m1_w);
    linear({"proj_out.weight"}, s.out, s.proj, s.proj, s.n_out, wl.m2_w);
  }

  // C [rows][Np] fp32 = A [rows][K] x W [K][Np] (pf_gemm; the rows past `rows` up to the 256-row tile are computed and
  // never read: the buffers hold them)
  void gemm(const uint16_t* A, uint32_t lda, uint32_t rows, uint32_t K, const uint16_t* W, uint32_t Np) {
    prefill::gemm_l0(cx, kc, prefill::GemmBatch{rows, K, Np, 1, lda, Np, Np, 0, 0, 0}, A, W, cbuf(), /*transB=*/false);
  }
  void epi(kv::Epi e, uint32_t rows, uint32_t ldc, const uint16_t* bias, uint16_t* y, uint32_t ldy, uint32_t ncols,
           const uint16_t* gamma = nullptr) {
    l0::Kernel& k = kc(kv::epi_variant(e), "vis_epi");
    if (gamma != nullptr)
      cx.launch(k, rows, 1, 1,
                {PtrArg(cbuf()), arg_val(ldc), PtrArg(bias), PtrArg(y), arg_val(ldy), arg_val(ncols), PtrArg(gamma)});
    else
      cx.launch(k, rows, 1, 1, {PtrArg(cbuf()), arg_val(ldc), PtrArg(bias), PtrArg(y), arg_val(ldy), arg_val(ncols)});
  }
  void norm(const uint16_t* x, uint16_t* y, size_t w_off, size_t b_off, uint32_t rows) {
    cx.launch(kc("vis_ln_1024", "vis_ln"), rows, 1, 1, {PtrArg(x), PtrArg(wt(w_off)), PtrArg(wt(b_off)), PtrArg(y)});
  }

  // `patches` [4 * rows_tok * cols_tok][pd] -> out [rows_tok * cols_tok][text_hidden]
  void run(const uint16_t* patches, uint32_t rows_tok, uint32_t cols_tok, uint16_t* out) {
    const uint32_t h = rows_tok * d.merge, w_ = cols_tok * d.merge;   // the patch grid
    const uint32_t n = h * w_, seq = n + 1, H = s.H, ch = sl.chunk;
    uint16_t* x = sp(sl.x);
    uint16_t* xn = sp(sl.xn);
    uint16_t* qkv = sp(sl.qkv);
    uint16_t* act = sp(sl.act);
    uint16_t* feat = sp(sl.out);
    uint16_t* pin = sp(sl.pin);

    // the class token's row, then patch embed + position embed -> rows 1 .. n of xn; ln_pre normalises them into the
    // residual stream x (the norm kernel reads and writes through restrict pointers, so it never runs in place)
    io.copy(xn, cls.data(), size_t(H) * 2);
    stage.resize(size_t(std::min(ch, n)) * s.pdk);
    for (uint32_t r0 = 0; r0 < n; r0 += ch) {
      const uint32_t r = std::min(ch, n - r0);
      for (uint32_t i = 0; i < r; ++i) {
        uint16_t* row = &stage[size_t(i) * s.pdk];
        std::memcpy(row, patches + size_t(r0 + i) * s.pd, size_t(s.pd) * 2);
        std::memset(row + s.pd, 0, size_t(s.pdk - s.pd) * 2);
      }
      cx.wait();
      io.copy(pin, stage.data(), size_t(r) * s.pdk * 2);
      gemm(pin, s.pdk, r, s.pdk, wt(wl.embed_w), s.n_h);
      cx.launch(kc("vis_embed_pos_halfpix", "vis_embed_pos"), r, 1, 1,
                {PtrArg(cbuf()), arg_val(s.n_h), PtrArg(wt(wl.zero)), PtrArg(wt(wl.pos)), PtrArg(xn), arg_val(r0),
                 arg_val(h), arg_val(w_)});
    }
    norm(xn, x, wl.lnp_w, wl.lnp_b, seq);

    const float scale_log2 = float(1.0 / std::sqrt(double(d.head_dim)) * 1.4426950408889634);
    for (uint32_t l = 0; l < d.depth; ++l) {
      const BlockOff& b = wl.blocks[l];
      norm(x, xn, b.ln1w, b.ln1b, seq);
      for (uint32_t r0 = 0; r0 < seq; r0 += ch) {
        const uint32_t r = std::min(ch, seq - r0);
        gemm(xn + size_t(r0) * H, H, r, H, wt(b.qkvw), s.n_qkv);
        cx.launch(kc("vis_qkv_pairs", "vis_qkv"), r, 1, 1,
                  {PtrArg(cbuf()), arg_val(s.n_qkv), PtrArg(wt(b.qkvb)), PtrArg(wt(wl.inv_freq)), PtrArg(qkv),
                   arg_val(r0), arg_val(sl.rows_cap), arg_val(h), arg_val(w_)});
      }
      // the whole image is one segment, the class token first; the attention's output goes to xn: the norm output was
      // consumed by the qkv GEMMs above
      cx.launch(kc("vis_flash_attn_hd64", "vis_flash_attn"), (seq + kv::kFlashQueries - 1) / kv::kFlashQueries,
                d.heads, 1,
                {PtrArg(qkv), PtrArg(xn), arg_val(0u), arg_val(seq), arg_val(sl.rows_cap), arg_val(scale_log2)});
      for (uint32_t r0 = 0; r0 < seq; r0 += ch) {
        const uint32_t r = std::min(ch, seq - r0);
        gemm(xn + size_t(r0) * H, H, r, H, wt(b.projw), s.n_h);
        epi(kv::Epi::ResidScaled, r, s.n_h, wt(b.projb), x + size_t(r0) * H, H, H, wt(b.g1));
      }
      norm(x, xn, b.ln2w, b.ln2b, seq);
      for (uint32_t r0 = 0; r0 < seq; r0 += ch) {
        const uint32_t r = std::min(ch, seq - r0);
        gemm(xn + size_t(r0) * H, H, r, H, wt(b.fc1w), s.n_mlp);
        epi(kv::Epi::GeluErf, r, s.n_mlp, wt(b.fc1b), act, s.mlp, s.mlp);
        gemm(act, s.mlp, r, s.mlp, wt(b.fc2w), s.n_h);
        epi(kv::Epi::ResidScaled, r, s.n_h, wt(b.fc2b), x + size_t(r0) * H, H, H, wt(b.g2));
      }
    }

    // the projector: the patch rows of the residual stream (no final norm), four consecutive patches as one 4,096-wide
    // row; its Linears have no bias
    const uint32_t merged = n / (d.merge * d.merge);
    for (uint32_t m0 = 0; m0 < merged; m0 += ch) {
      const uint32_t r = std::min(ch, merged - m0);
      gemm(x + H + size_t(m0) * s.mw, s.mw, r, s.mw, wt(wl.m1_w), s.n_proj);
      epi(kv::Epi::GeluErf, r, s.n_proj, wt(wl.zero), act, s.proj, s.proj);
      gemm(act, s.proj, r, s.proj, wt(wl.m2_w), s.n_out);
      epi(kv::Epi::Bias, r, s.n_out, wt(wl.zero), feat, s.out, s.out);
      cx.wait();
      io.copy(out + size_t(m0) * s.out, feat, size_t(r) * s.out * 2);
    }
  }
};

InklingTower::InklingTower(l0::Context& ctx, const std::string& snapshot_dir, const InklingDesc& d,
                           uint32_t max_patches)
    : max_patches_(max_patches) {
  if (!(d == InklingDesc{.text_hidden = d.text_hidden}))
    throw std::runtime_error("vision tower: the description differs from the one the Inkling vision kernels are built "
                             "for (use inkling_vision_desc())");
  if (max_patches == 0) throw std::runtime_error("vision tower: max_patches is 0");
  dev_ = std::make_unique<Device>(ctx, d, max_patches);
  dev_->load(snapshot_dir);
}

InklingTower::~InklingTower() = default;

void InklingTower::encode(const uint16_t* patches, uint32_t grid_t, uint32_t grid_h, uint32_t grid_w, uint16_t* out) {
  if (grid_t != 1) throw std::runtime_error("vision tower: an image is one frame, got " + std::to_string(grid_t));
  if (grid_h == 0 || grid_w == 0) throw std::runtime_error("vision tower: the image has no tokens");
  const uint64_t n = uint64_t(grid_h) * grid_w * dev_->d.merge * dev_->d.merge;
  if (n > max_patches_)
    throw std::runtime_error("vision tower: the image has " + std::to_string(uint64_t(grid_h) * grid_w) + " tokens (" +
                             std::to_string(n) + " patches), the tower was built for at most " +
                             std::to_string(max_patches_) + " patches; use a smaller image or a larger limit");
  const auto t0 = std::chrono::steady_clock::now();
  dev_->run(patches, grid_h, grid_w, out);
  dev_->last_rows = uint32_t(n) + 1;
  last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void InklingTower::read_hidden(uint16_t* out, uint32_t rows) {
  if (rows > dev_->last_rows)
    throw std::runtime_error("vision tower: read_hidden asks for more rows than the last encode made");
  dev_->cx.wait();
  dev_->io.copy(out, dev_->sp(dev_->sl.x), size_t(rows) * dev_->s.H * 2);
}

size_t InklingTower::device_bytes() const { return dev_->w.size() + dev_->sc.size(); }

}  // namespace runtime::vision
