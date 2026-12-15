// Qwen4-35B-A3B's and Qwen3.8-Flash-Next's images in the engine: a request's M-RoPE positions and injected embedding
// rows (runtime::PromptMedia) through the prompt pass and the decode list, on one card and tp.
//   qwen4exp_media_test <checkpoint> <prompt.ids> [one|tp ...] [kv8] [l0-int8] [--cache <weights-cache-dir>]
//                       [--layers N]
// The real checkpoint, planned and loaded as b70-serve does (cli::qwen4exp::settle, max_len 16384); each mode named
// (default: one, then tp when a second card is present) gets its own engine in turn; `kv8` runs the int8 KV
// cache (the _KV8 twins), `l0-int8` the int8 prompt pass (the _I8S writers). Flash-Next's whole model does not fit one
// card: its default mode is tp, and `one` needs --layers N. SKIP 77 without the checkpoint or a card. What it
// checks, per mode (a text prompt, then the prompt with 64 image pad ids at 200):
//   1. text: set_media(null), and media with every position equal to the index, give the same logits row and ids bit for
//      bit (the _MR kernels at identity positions are the plain kernels' bits)
//   2. image: the media's rows over the pads and 3D positions (an 8 x 8 merged grid at 200, the text after it at 208 + i):
//      the prompt cut at a block end inside the image (232), before it (200) and after it (264), through two prefill
//      calls (the second starts at the cut: a prefix-cache restore leaves base anywhere), against the one-call prefill:
//      the logits' cosine distance and the first ids; bitwise where the chunks fall in the same GEMM classes (printed)
//   3. decode: the first ids after the prompt (decode lists at p + shift) against the prompt + those ids prefilled in
//      one call (positions p + shift from the media's shift): the next id and the logits' distance
//      Both distances are held to kTol, or to kNoise x the same check on the same ids read as text (no media) where
//      that is larger: the bar is what chunking and decode cost this model without images.
//   4. the media is used: the same rows with identity positions, and the 3D positions without the rows, give a
//      logits row further from the image run's than the cuts are (kUse x the largest cut distance)
//   5. a request after set_media(null) and reset() gives step 1's text row bit for bit (nothing is held over)
// Across modes the one-card image run's row is the bar for tp (kTol). kTol was set before any card run; Qwen4-35B-A3B's
// 40 layers on one card measured image cuts of 0.0018 to 0.0022, hence the text bar beside it.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "cli/qwen4exp_decode.h"
#include "runtime/prompt_media.h"
#include "runtime/qwen4exp/qwen4exp_engine.h"
#include "runtime/qwen4exp/qwen4exp_tp_engine.h"
#include "runtime/qwen4exp_rig.h"

namespace {
namespace rq = runtime::qwen4exp;
using Ids = std::vector<uint32_t>;
constexpr uint32_t kPad = 248056;        // <|image_pad|>
constexpr uint32_t kImageAt = 200, kGrid = 8, kPads = kGrid * kGrid;   // an 8 x 8 merged grid
constexpr uint32_t kGen = 8;
constexpr double kTol = 2e-3;            // cosine distance between two chunkings of one prompt (and of two modes)
constexpr double kNoise = 2.0;           // or this many times the same check on the same ids read as text
constexpr double kUse = 10.0;            // the controls must sit this far past the largest cut distance

double distance(const std::vector<float>& a, const std::vector<float>& b, uint32_t used) {
  double dot = 0, na = 0, nb = 0;
  for (uint32_t v = 0; v < used; ++v) {
    dot += double(a[v]) * b[v];
    na += double(a[v]) * a[v];
    nb += double(b[v]) * b[v];
  }
  return 1 - dot / std::sqrt(na * nb);
}
bool same_bits(const std::vector<float>& a, const std::vector<float>& b, uint32_t used) {
  return std::memcmp(a.data(), b.data(), size_t(used) * 4) == 0;
}
std::string g3(double d) {
  char s[32];
  std::snprintf(s, sizeof s, "%.3g", d);
  return s;
}

// the image prompt: text ids around kPads pad ids, and its media
struct ImagePrompt {
  Ids ids;
  std::shared_ptr<const runtime::PromptMedia> media;       // rows + 3D positions
  std::shared_ptr<const runtime::PromptMedia> only_rows;   // rows at identity positions
  std::shared_ptr<const runtime::PromptMedia> only_pos;    // 3D positions without the rows
};
ImagePrompt image_prompt(const Ids& text, uint32_t hidden) {
  ImagePrompt p;
  p.ids.assign(text.begin(), text.begin() + kImageAt);
  p.ids.insert(p.ids.end(), kPads, kPad);
  p.ids.insert(p.ids.end(), text.begin() + kImageAt, text.begin() + 400);
  const uint32_t end = kImageAt + kPads;   // the first token after the image
  auto m = std::make_shared<runtime::PromptMedia>();
  for (uint32_t t = 0; t < end; ++t) {
    if (t < kImageAt) {
      m->pos.push_back({t, t, t});
    } else {
      const uint32_t r = (t - kImageAt) / kGrid, c = (t - kImageAt) % kGrid;
      m->pos.push_back({kImageAt, kImageAt + r, kImageAt + c});
    }
  }
  m->shift = int32_t(kImageAt + kGrid) - int32_t(end);   // the text after the image continues at s + max(rows, cols)
  runtime::PromptMedia::Rows rows;
  rows.at = kImageAt;
  uint32_t lcg = 12345;
  for (uint32_t i = 0; i < kPads * hidden; ++i) {   // bf16 words of uniform [-0.1, 0.1)
    lcg = lcg * 1664525u + 1013904223u;
    const float f = (float(lcg >> 8) / float(1u << 24) - 0.5f) * 0.2f;
    uint32_t u;
    std::memcpy(&u, &f, 4);
    rows.bf16.push_back(uint16_t((u + 0x7FFF + ((u >> 16) & 1)) >> 16));
  }
  m->rows.push_back(rows);
  p.media = m;
  auto r = std::make_shared<runtime::PromptMedia>();   // rows at identity positions
  for (uint32_t t = 0; t < end; ++t) r->pos.push_back({t, t, t});   // given: set_media keeps rows inside the positions
  r->rows = m->rows;
  p.only_rows = r;
  auto q = std::make_shared<runtime::PromptMedia>(*m);   // positions without the rows
  q->rows.clear();
  p.only_pos = q;
  return p;
}

struct Row {
  std::vector<float> logits;   // the prompt's last row
  Ids ids;                     // the first kGen ids
};

template <class E>
Row run(E& e, const std::shared_ptr<const runtime::PromptMedia>& media, const Ids& ids, const std::vector<uint32_t>& cuts,
        uint32_t used) {
  e.set_media(media);
  e.reset();
  uint32_t from = 0;
  for (const uint32_t cut : cuts) {
    e.prefill(Ids(ids.begin() + from, ids.begin() + cut));
    from = cut;
  }
  e.prefill(Ids(ids.begin() + from, ids.end()));
  Row r;
  r.logits = e.read_logits();
  r.logits.resize(used);
  r.ids = e.generate(kGen);
  return r;
}

template <class E>
bool check_mode(const char* mode, E& e, const Ids& text, uint32_t hidden, uint32_t used, Row* one_card) {
  bool ok = true;
  const auto say = [&](bool good, const char* what, double d, bool bits) {
    std::printf("  %-4s %-58s %s distance %.3g%s\n", mode, what, good ? "ok  " : "FAIL", d, bits ? "  (bit-equal)" : "");
    ok = ok && good;
  };
  // 1. text
  const Ids tp(text.begin(), text.begin() + 400);
  const Row plain = run(e, nullptr, tp, {}, used);
  auto identity = std::make_shared<runtime::PromptMedia>();
  for (uint32_t t = 0; t < tp.size(); ++t) identity->pos.push_back({t, t, t});
  const Row ident = run(e, identity, tp, {}, used);
  say(same_bits(plain.logits, ident.logits, used) && plain.ids == ident.ids, "text: identity media == no media", 0, true);
  // 2. image; `flat`: the same ids read as text, the bar's run
  const ImagePrompt ip = image_prompt(text, hidden);
  const Row img = run(e, ip.media, ip.ids, {}, used);
  const Row flat = run(e, nullptr, ip.ids, {}, used);
  double worst_cut = 0;
  for (const uint32_t cut : {232u, 200u, 264u}) {
    const Row c = run(e, ip.media, ip.ids, {cut}, used);
    const double d = distance(c.logits, img.logits, used);
    const double dt = distance(run(e, nullptr, ip.ids, {cut}, used).logits, flat.logits, used);
    worst_cut = std::max(worst_cut, d);
    const std::string what = "image: cut at " + std::to_string(cut) + " vs one call (as text " + g3(dt) + ")";
    const bool same = same_bits(c.logits, img.logits, used);
    say(d <= std::max(kTol, kNoise * dt) && std::equal(c.ids.begin(), c.ids.begin() + 4, img.ids.begin()), what.c_str(),
        d, same);
  }
  // 3. decode lists at p + shift against the prompt prefilled with those ids
  {
    // the row after three decode steps (the one that decided ids[3]) against the prompt + ids[0..2] prefilled: the
    // prompt alone first, since run() also steps kGen ids and two generate() calls are one stream
    const auto decode3 = [&](const std::shared_ptr<const runtime::PromptMedia>& media, const Ids& ids) {
      e.set_media(media);
      e.reset();
      e.prefill(ip.ids);
      e.generate(3);
      std::vector<float> after3 = e.read_logits();
      after3.resize(used);
      Ids longer = ip.ids;
      longer.insert(longer.end(), ids.begin(), ids.begin() + 3);
      const Row l = run(e, media, longer, {}, used);
      return std::pair{distance(l.logits, after3, used), l.ids[0] == ids[3]};
    };
    const auto [d, next] = decode3(ip.media, img.ids);
    const double dt = decode3(nullptr, flat.ids).first;
    say(d <= std::max(kTol, kNoise * dt) && next,
        ("decode: 3 steps at p + shift vs the prompt + 3 ids prefilled (as text " + g3(dt) + ")").c_str(), d, false);
  }
  // 4. the media is used
  {
    const double dr = distance(run(e, ip.only_rows, ip.ids, {}, used).logits, img.logits, used);
    const double dp = distance(run(e, ip.only_pos, ip.ids, {}, used).logits, img.logits, used);
    const double bar = std::max(worst_cut, 1e-6) * kUse;
    say(dr > bar, "controls: the rows at identity positions differ", dr, false);
    say(dp > bar, "controls: the positions without the rows differ", dp, false);
  }
  // 5. nothing held over
  {
    const Row again = run(e, nullptr, tp, {}, used);
    say(same_bits(again.logits, plain.logits, used) && again.ids == plain.ids, "text after set_media(null) == the first text run", 0, true);
  }
  if (one_card) {
    if (one_card->logits.empty()) {
      *one_card = img;
    } else {
      const double d = distance(img.logits, one_card->logits, used);
      say(d <= kTol && img.ids == one_card->ids, "image run vs the one-card run", d, same_bits(img.logits, one_card->logits, used));
    }
  }
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <checkpoint> <prompt.ids> [one|tp ...] [--cache DIR] [--layers N]\n", argv[0]);
    return 2;
  }
  namespace cq = cli::qwen4exp;
  std::string why;
  const std::string snap = qwen4exp_rig::qwen4exp_snapshot(argv[1], &why);
  if (snap.empty()) {
    std::printf("SKIP: %s\n", why.c_str());
    return 77;
  }
  const std::string name = cq::model_name(snap);
  if (name != "Qwen4-35B-A3B" && name != "Qwen3.8-Flash-Next") {
    std::printf("SKIP: %s is not Qwen4-35B-A3B or Qwen3.8-Flash-Next\n", snap.c_str());
    return 77;
  }
  std::vector<std::string> modes;
  std::string cache;
  uint32_t layers = 0;
  bool kv8 = false, pf_int8 = false;
  for (int i = 3; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "one" || a == "tp") modes.push_back(a);
    else if (a == "kv8") kv8 = true;
    else if (a == "l0-int8") pf_int8 = true;
    else if (a == "--cache" && i + 1 < argc) cache = argv[++i];
    else if (a == "--layers" && i + 1 < argc) layers = uint32_t(std::atoi(argv[++i]));
    else {
      std::fprintf(stderr, "unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  if (l0::Context::gpu_count() < 1) {
    std::printf("SKIP: no GPU\n");
    return 77;
  }
  const bool whole_flash_next = name == "Qwen3.8-Flash-Next" && layers == 0;   // routed experts partly in host memory
  if (modes.empty()) {
    if (l0::Context::gpu_count() >= 2) modes = {"one", "tp"};
    else modes = {"one"};
    if (whole_flash_next) modes.erase(modes.begin());
  }
  const model::Qwen4ExpDesc full = cq::checkpoint_desc(snap, false, false);
  const Ids src = qwen4exp_rig::read_ids(argv[2], full.vocab);
  CHECK(src.size() >= 400);
  const loader::Q4PleHost ple(loader::q4_ple_dir(snap));
  bool ok = true;
  Row one_card;
  for (const std::string& mode : modes) {
    if (mode != "one" && l0::Context::gpu_count() < 2) {
      std::printf("SKIP %s: one GPU\n", mode.c_str());
      continue;
    }
    if (mode == "one" && whole_flash_next) {
      std::printf("SKIP one: the whole model does not fit one card; give --layers N\n");
      continue;
    }
    cq::DecodeArgs a;
    a.path = snap;
    a.lm_head = loader::LmHeadForm::Int8;
    a.prefill = true;
    a.layers = layers;
    a.kv8 = kv8;
    a.pp_backend = pf_int8 ? runtime::PrefillBackend::L0Int8 : runtime::PrefillBackend::L0;
    a.max_len = cli::MaxLenArg{false, 16384};
    if (!cache.empty()) a.weights_cache = cache;
    a.pipe.mode = mode == "one" ? cli::Parallel::One : cli::Parallel::Tp;
    a.cards = mode == "one" ? 1 : 2;
    auto c0 = std::make_unique<l0::Context>(0u);
    std::unique_ptr<l0::Context> c1 = a.cards == 2 ? std::make_unique<l0::Context>(*c0, 1u) : nullptr;
    std::vector<l0::Context*> ctx = {c0.get()};
    if (c1) ctx.push_back(c1.get());
    const std::array<size_t, model::kQ4TpCards> dev{c0->memory_bytes(), c1 ? c1->memory_bytes() : c0->memory_bytes()};
    const cq::Settled s = cq::settle(full, a, dev, snap, &ple);
    loader::Q4LoadedModel model = loader::load_qwen4exp(
        ctx, snap, s.max_len, s.placement, a.lm_head, s.desc.layers == full.layers ? 0 : s.desc.layers, false,
        s.tier ? &*s.tier : nullptr, s.tier1 ? &*s.tier1 : nullptr, s.pf_rows, a.kv8, s.ple_ssd, a.pf_int8(), a.weights_cache);
    model.desc.seqs = s.desc.seqs;
    const uint32_t hidden = model.desc.hidden, used = model.desc.vocab_used;
    std::printf("qwen4exp media: %s %s, max_len %u, %u layers%s%s\n", name.c_str(), mode.c_str(), s.max_len,
                s.desc.layers, kv8 ? ", kv int8" : "", pf_int8 ? ", l0-int8" : "");
    if (mode == "tp") {
      rq::Qwen4ExpTpEngine e(*c0, *c1, std::move(model), s.max_len);
      e.prepare_prefill();
      ok = check_mode(mode.c_str(), e, src, hidden, used, &one_card) && ok;
    } else {
      rq::Qwen4ExpEngine e(*c0, std::move(model), s.max_len);
      e.prepare_prefill();
      ok = check_mode(mode.c_str(), e, src, hidden, used, &one_card) && ok;
    }
  }
  std::printf("qwen4exp_media_test %s\n", ok ? "OK" : "FAILED");
  return ok ? 0 : 1;
}
