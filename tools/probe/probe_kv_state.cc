// The prompt's state after prefill, saved and swapped between KV forms, to tell where l0-int8 prefill
// x int8 KV leaves the other configurations. Decision rows of a forced context (probe_row_taps' numbering).
//   probe_kv_state <snapshot> <prompt ids> <force ids> <rows> <stem> [--prefill-backend l0|l0-int8] [--lm-head bf16|int8]
//                  [--max-len N] [--restore STEM2 [--from bf16|int8]] [--parallel tp]
// Without --restore: prefill the prompt (P ids), write <stem>.kv (Engine::save_kv(0, P), the engine's own form) and
// <stem>.state (save_state), then ingest the forced ids up to each row of <rows> (one row, or several comma-separated
// in increasing order) and write the logits row deciding force[row]: <stem>.logits.f32 for one row,
// <stem>.r<row>.logits.f32 for several.
// With --restore: load STEM2.kv / STEM2.state in place of the prefill, then the same ingests (from row 1: a restore
// computes no logits row of its own). --from names STEM2's KV
// form when it is not the engine's (B70_KV_CACHE): bf16 -> int8 is the writer's chain on the host
// (common::kv8::encode of each bf16 row), int8 -> bf16 dequantises, un-rotates and rounds to bf16 (the value an
// int8 reader sees, in the bf16 cache); the converted KV is also written to <stem>.kv.
// --parallel tp: Qwen3.8 on both cards (TpEngine, the default crossing, no MTP). Its .kv is the one-card layout
// (each position's kv heads card 0's then card 1's, TpEngine::save_kv), its .state each GDN layer card 0's half then
// card 1's (TpEngine::save_state), so the files compare with one card's and either card's part reads apart.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "common/kv8.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "loader/lm_head_int8.h"
#include "loader/loader.h"
#include "loader/snapshot.h"
#include "model/qwen35.h"
#include "runtime/engine.h"
#include "runtime/prefill_backend.h"
#include "runtime/tp_engine.h"

namespace {
using Ids = std::vector<uint32_t>;
Ids read_ids(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("probe_kv_state: cannot read " + path);
  Ids v;
  uint32_t x = 0;
  while (in >> x) v.push_back(x);
  return v;
}
std::vector<uint8_t> read_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("probe_kv_state: cannot read " + path);
  return std::vector<uint8_t>(std::istreambuf_iterator<char>(in), {});
}
void write(const std::string& path, const void* p, size_t n) {
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f || std::fwrite(p, 1, n, f) != n) throw std::runtime_error("probe_kv_state: cannot write " + path);
  std::fclose(f);
}
float bf16f(uint16_t b) {
  const uint32_t u = uint32_t(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
uint16_t rne_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
constexpr uint32_t kHeads = 4, kDim = 256;

// bf16 [L][n][4][256] K then V  ->  int8 rows [L][n][4][256] then fp16 scales [L][n][4], K then V.
std::vector<uint8_t> to_int8(const std::vector<uint8_t>& src, uint32_t L, uint32_t n) {
  const size_t rows = size_t(L) * n * kHeads;
  if (src.size() != 2 * rows * kDim * 2) throw std::runtime_error("probe_kv_state: the bf16 KV file's size");
  std::vector<uint8_t> out(2 * rows * (kDim + 2));
  for (int kv = 0; kv < 2; ++kv) {
    const auto* s = reinterpret_cast<const uint16_t*>(src.data()) + kv * rows * kDim;
    auto* q = reinterpret_cast<int8_t*>(out.data() + kv * rows * (kDim + 2));
    auto* sc = reinterpret_cast<uint16_t*>(out.data() + kv * rows * (kDim + 2) + rows * kDim);
    float x[kDim];
    for (size_t r = 0; r < rows; ++r) {
      for (uint32_t i = 0; i < kDim; ++i) x[i] = bf16f(s[r * kDim + i]);
      sc[r] = common::kv8::encode(x, q + r * kDim);
    }
  }
  return out;
}
std::vector<uint8_t> to_bf16(const std::vector<uint8_t>& src, uint32_t L, uint32_t n) {
  const size_t rows = size_t(L) * n * kHeads;
  if (src.size() != 2 * rows * (kDim + 2)) throw std::runtime_error("probe_kv_state: the int8 KV file's size");
  std::vector<uint8_t> out(2 * rows * kDim * 2);
  for (int kv = 0; kv < 2; ++kv) {
    const auto* q = reinterpret_cast<const int8_t*>(src.data() + kv * rows * (kDim + 2));
    const auto* sc = reinterpret_cast<const uint16_t*>(src.data() + kv * rows * (kDim + 2) + rows * kDim);
    auto* d = reinterpret_cast<uint16_t*>(out.data()) + kv * rows * kDim;
    float y[kDim], x[kDim];
    for (size_t r = 0; r < rows; ++r) {
      for (uint32_t i = 0; i < kDim; ++i) y[i] = common::kv8::dequant(q[r * kDim + i], sc[r]);
      common::kv8::unrotate(y, x);
      for (uint32_t i = 0; i < kDim; ++i) d[r * kDim + i] = rne_bf16(x[i]);
    }
  }
  return out;
}
std::vector<size_t> parse_rows(const std::string& s) {
  std::vector<size_t> rows;
  for (size_t at = 0; at <= s.size();) {
    const size_t c = std::min(s.find(',', at), s.size());
    rows.push_back(std::stoul(s.substr(at, c - at)));
    if (rows.size() > 1 && rows.back() <= rows[rows.size() - 2])
      throw std::runtime_error("probe_kv_state: rows must increase");
    at = c + 1;
  }
  return rows;
}
void read_logits(runtime::Engine& eng, l0::Context& ctx, std::vector<float>& lg) {
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  imm.copy(lg.data(), eng.buffers().logits.ptr(), lg.size() * 4);
}
void read_logits(runtime::TpEngine& eng, l0::Context&, std::vector<float>& lg) { eng.read_logits_into(lg.data(), 1); }

struct Args {
  Ids prompt, force;
  std::vector<size_t> rows;
  std::string stem, restore, from;
  uint32_t fa_layers = 0;
};

template <class E>
void run(E& eng, l0::Context& ctx, const Args& a) {
  using model::Qwen35;
  eng.prepare_prefill();
  const bool int8 = eng.kv_cache() == runtime::KvCache::Int8;
  const uint32_t P = uint32_t(a.prompt.size()), L = a.fa_layers;
  eng.reset();
  if (a.restore.empty()) {
    eng.prefill(a.prompt);
    std::vector<uint8_t> kv(eng.kv_bytes(P)), st(eng.state_bytes());
    eng.save_kv(0, P, kv.data());
    eng.save_state(st.data());
    write(a.stem + ".kv", kv.data(), kv.size());
    write(a.stem + ".state", st.data(), st.size());
  } else {
    std::vector<uint8_t> kv = read_file(a.restore + ".kv");
    const std::vector<uint8_t> st = read_file(a.restore + ".state");
    if (a.from == "bf16" && int8) kv = to_int8(kv, L, P);
    else if (a.from == "int8" && !int8) kv = to_bf16(kv, L, P);
    else if (!a.from.empty()) throw std::runtime_error("probe_kv_state: --from " + a.from + " is the engine's own form");
    if (kv.size() != eng.kv_bytes(P) || st.size() != eng.state_bytes())
      throw std::runtime_error("probe_kv_state: " + a.restore + " does not fit this engine's KV / state");
    if (!a.from.empty()) write(a.stem + ".kv", kv.data(), kv.size());
    eng.load_kv(0, P, kv.data());
    eng.load_state(st.data(), P);
  }
  std::vector<float> lg(Qwen35::kVocab);
  size_t done = 0;
  for (const size_t row : a.rows) {
    if (row > done) eng.ingest(Ids(a.force.begin() + done, a.force.begin() + row));
    done = row;
    read_logits(eng, ctx, lg);
    const std::string out = a.rows.size() == 1 ? a.stem : a.stem + ".r" + std::to_string(row);
    write(out + ".logits.f32", lg.data(), lg.size() * 4);
    const uint32_t want = row < a.force.size() ? a.force[row] : 0u;
    uint32_t t1 = want == 0 ? 1 : 0;   // the best id other than the forced one
    for (uint32_t i = 0; i < Qwen35::kVocabUsed; ++i)
      if (i != want && lg[i] > lg[t1]) t1 = i;
    const std::string how =
        a.restore.empty() ? "prefilled" : "restored " + a.restore + (a.from.empty() ? "" : " from " + a.from);
    std::printf("%s: kv %s, %s, row %zu: forced %u (%.5f), best other %u (%.5f), forced - other %+.5f\n", out.c_str(),
                int8 ? "int8" : "bf16", how.c_str(), row, want, lg[want], t1, lg[t1], lg[want] - lg[t1]);
    std::fflush(stdout);
  }
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 6) {
    std::fprintf(stderr, "usage: probe_kv_state <snapshot> <prompt ids> <force ids> <rows> <stem> [--prefill-backend B] "
                 "[--lm-head F] [--max-len N] [--restore STEM2 [--from bf16|int8]] [--parallel tp]\n");
    return 2;
  }
  uint32_t max_len = 16384;
  loader::LmHeadForm head = loader::LmHeadForm::Checkpoint;
  runtime::PrefillBackend backend = runtime::PrefillBackend::L0;
  bool tp = false;
  Args a;
  for (int i = 6; i + 1 < argc; i += 2) {
    const std::string s = argv[i];
    if (s == "--max-len") max_len = uint32_t(std::stoul(argv[i + 1]));
    else if (s == "--lm-head") {
      if (!loader::parse_lm_head_form(argv[i + 1], head)) return 2;
    } else if (s == "--prefill-backend") {
      if (!runtime::parse_prefill_backend(argv[i + 1], backend)) return 2;
    } else if (s == "--restore") a.restore = argv[i + 1];
    else if (s == "--from") a.from = argv[i + 1];
    else if (s == "--parallel" && std::string(argv[i + 1]) == "tp") tp = true;
    else return 2;
  }
  a.prompt = read_ids(argv[2]);
  a.force = read_ids(argv[3]);
  a.rows = parse_rows(argv[4]);
  a.stem = argv[5];
  if (a.rows.back() > a.force.size()) throw std::runtime_error("probe_kv_state: row past the forced ids");
  if (!a.restore.empty() && a.rows.front() == 0) throw std::runtime_error("probe_kv_state: a restore has no row 0");
  const std::string snap = loader::resolve_snapshot(argv[1]);
  l0::Context ctx(0);
  if (tp) {
    l0::Context d1(ctx, 1u);
    const model::TpCrossing c = runtime::kTpDefaultCrossing;
    std::array<loader::LoadedModel, 2> cards{loader::load_tp(ctx, snap, {0, c}, max_len, head),
                                             loader::load_tp(d1, snap, {1, c}, max_len, head)};
    a.fa_layers = cards[0].desc->fa_layers;
    runtime::TpEngine eng(ctx, d1, std::move(cards), max_len);
    eng.set_prefill_backend(backend);
    run(eng, ctx, a);
  } else {
    runtime::Engine eng(ctx, loader::load(ctx, snap, max_len, false, head), max_len);
    a.fa_layers = eng.model().desc->fa_layers;
    eng.set_prefill_backend(backend);
    run(eng, ctx, a);
  }
  return 0;
}
