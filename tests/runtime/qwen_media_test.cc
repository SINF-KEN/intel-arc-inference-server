// Qwen3.8-27B's images in runtime::Engine: a request's M-RoPE positions and injected embedding rows
// (runtime::PromptMedia) through the prompt pass and the decode lists, on one card and tp.
//   qwen_media_test <checkpoint> [one|tp ...] [--mtp]
// The real checkpoint (any model runtime::Engine serves: Qwen3.8-27B), loaded as
// b70-serve loads it (int8 head, max_len 16384); each mode named (default: one, then tp when two cards with peer
// access are present; tp is Qwen3.8's) gets its engine in turn. `--mtp` loads the MTP head, so the decode lists are the
// verify and commit lists. SKIP 77 without a card (or without two for tp). What it checks, per mode (a text
// prompt, then the prompt with 64 image pad ids at 200):
//   1. text: set_media(null), and media with every position equal to the index, give the same logits row and ids bit
//      for bit (the _MR kernels at identity positions are the plain kernels' bits)
//   2. image: the media's rows over the pads and 3D positions (an 8 x 8 merged grid at 200, the text after it at
//      208 + i): the prompt cut at a block end inside the image (232), before it (200) and after it (264), through two
//      prefill calls (the second starts at the cut: a prefix-cache restore leaves base anywhere), against the one-call
//      prefill: the logits' cosine distance and the first ids; bitwise where the chunks fall in the same GEMM classes
//      (printed)
//   3. decode: the first ids after the prompt (decode lists at p + shift) against the prompt + those ids prefilled in
//      one call (positions p + shift from the media's shift): the next id and the logits' distance
//      Both distances are held to kTol, or to kNoise x the same check on the same ids read as text (no media) where
//      that is larger: the bar is what chunking and decode cost this model without images.
//   4. the media is used: the same rows with identity positions, and the 3D positions without the rows, give a logits
//      row further from the image run's than the cuts are (kUse x the largest cut distance)
//   5. a request after set_media(null) and reset() gives step 1's text row bit for bit (nothing is held over)
// Across modes the one-card image run's row is the bar for tp (kTol). kTol was set before any card run (Qwen4-35B-A3B's
// image cuts measured 0.0018 to 0.0022 in its own test), hence the text bar beside it.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "golden_common.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "loader/loader.h"
#include "model/qwen35.h"
#include "runtime/engine.h"
#include "runtime/prompt_media.h"
#include "runtime/tp_engine.h"

namespace {
using Ids = std::vector<uint32_t>;
constexpr uint32_t kPad = 248056;   // <|image_pad|>
constexpr uint32_t kImageAt = 200, kGrid = 8, kPads = kGrid * kGrid;   // an 8 x 8 merged grid
constexpr uint32_t kGen = 8, kMaxLen = 16384;
constexpr double kTol = 2e-3;   // cosine distance between two chunkings of one prompt (and of two modes)
constexpr double kNoise = 2.0;  // or this many times the same check on the same ids read as text
constexpr double kUse = 10.0;   // the controls must sit this far past the largest cut distance
constexpr loader::LmHeadForm kHead = loader::LmHeadForm::Int8;

double distance(const std::vector<float>& a, const std::vector<float>& b) {
  double dot = 0, na = 0, nb = 0;
  for (size_t v = 0; v < a.size(); ++v) {
    dot += double(a[v]) * b[v];
    na += double(a[v]) * a[v];
    nb += double(b[v]) * b[v];
  }
  return 1 - dot / std::sqrt(na * nb);
}
bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
  return std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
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

// the engines' logits rows: Engine's by its buffer, the two-card engine's by its own read
std::vector<float> read_logits(runtime::Engine& e, l0::CmdList& imm) {
  std::vector<float> row(model::Qwen35::kVocab);
  imm.copy(row.data(), e.buffers().logits.ptr(), row.size() * sizeof(float));
  return row;
}
std::vector<float> read_logits(runtime::TpEngine& e, l0::CmdList&) { return e.read_logits(); }

template <class E>
Row run(E& e, l0::CmdList& imm, const std::shared_ptr<const runtime::PromptMedia>& media, const Ids& ids,
        const std::vector<uint32_t>& cuts, uint32_t used) {
  e.set_media(media);
  e.reset();
  uint32_t from = 0;
  for (const uint32_t cut : cuts) {
    e.prefill(Ids(ids.begin() + from, ids.begin() + cut));
    from = cut;
  }
  e.prefill(Ids(ids.begin() + from, ids.end()));
  Row r;
  r.logits = read_logits(e, imm);
  r.logits.resize(used);
  r.ids = e.generate(kGen);
  return r;
}

template <class E>
bool check_mode(const char* mode, E& e, l0::CmdList& imm, const Ids& text, uint32_t hidden, uint32_t used,
                Row* one_card) {
  bool ok = true;
  const auto say = [&](bool good, const std::string& what, double d, bool bits) {
    std::printf("  %-4s %-58s %s distance %.3g%s\n", mode, what.c_str(), good ? "ok  " : "FAIL", d,
                bits ? "  (bit-equal)" : "");
    ok = ok && good;
  };
  // 1. text
  const Ids tp(text.begin(), text.begin() + 400);
  const Row plain = run(e, imm, nullptr, tp, {}, used);
  auto identity = std::make_shared<runtime::PromptMedia>();
  for (uint32_t t = 0; t < tp.size(); ++t) identity->pos.push_back({t, t, t});
  const Row ident = run(e, imm, identity, tp, {}, used);
  say(same_bits(plain.logits, ident.logits) && plain.ids == ident.ids, "text: identity media == no media", 0, true);
  // 2. image; `flat`: the same ids read as text, the bar's run
  const ImagePrompt ip = image_prompt(text, hidden);
  const Row img = run(e, imm, ip.media, ip.ids, {}, used);
  const Row flat = run(e, imm, nullptr, ip.ids, {}, used);
  double worst_cut = 0;
  for (const uint32_t cut : {232u, 200u, 264u}) {
    const Row c = run(e, imm, ip.media, ip.ids, {cut}, used);
    const double d = distance(c.logits, img.logits);
    const double dt = distance(run(e, imm, nullptr, ip.ids, {cut}, used).logits, flat.logits);
    worst_cut = std::max(worst_cut, d);
    say(d <= std::max(kTol, kNoise * dt) && std::equal(c.ids.begin(), c.ids.begin() + 4, img.ids.begin()),
        "image: cut at " + std::to_string(cut) + " vs one call (as text " + g3(dt) + ")", d,
        same_bits(c.logits, img.logits));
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
      std::vector<float> after3 = read_logits(e, imm);
      after3.resize(used);
      Ids longer = ip.ids;
      longer.insert(longer.end(), ids.begin(), ids.begin() + 3);
      const Row l = run(e, imm, media, longer, {}, used);
      return std::pair{distance(l.logits, after3), l.ids[0] == ids[3]};
    };
    const auto [d, next] = decode3(ip.media, img.ids);
    const double dt = decode3(nullptr, flat.ids).first;
    say(d <= std::max(kTol, kNoise * dt) && next,
        "decode: 3 steps at p + shift vs the prompt + 3 ids prefilled (as text " + g3(dt) + ")", d, false);
  }
  // 4. the media is used
  {
    const double dr = distance(run(e, imm, ip.only_rows, ip.ids, {}, used).logits, img.logits);
    const double dp = distance(run(e, imm, ip.only_pos, ip.ids, {}, used).logits, img.logits);
    const double bar = std::max(worst_cut, 1e-6) * kUse;
    say(dr > bar, "controls: the rows at identity positions differ", dr, false);
    say(dp > bar, "controls: the positions without the rows differ", dp, false);
  }
  // 5. nothing held over
  {
    const Row again = run(e, imm, nullptr, tp, {}, used);
    say(same_bits(again.logits, plain.logits) && again.ids == plain.ids,
        "text after set_media(null) == the first text run", 0, true);
  }
  if (one_card) {
    if (one_card->logits.empty()) {
      *one_card = img;
    } else {
      const double d = distance(img.logits, one_card->logits);
      say(d <= kTol && img.ids == one_card->ids, "image run vs the one-card run", d,
          same_bits(img.logits, one_card->logits));
    }
  }
  return ok;
}
}  // namespace

int main(int argc, char** argv) {
  const std::string ckpt = argc > 1 ? argv[1] : "urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ";
  std::vector<std::string> modes;
  bool mtp = false;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "one" || a == "tp")
      modes.push_back(a);
    else if (a == "--mtp")
      mtp = true;
    else {
      std::fprintf(stderr, "unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  const uint32_t gpus = l0::Context::gpu_count();
  if (gpus < 1) {
    std::printf("SKIP: no GPU\n");
    return 77;
  }
  l0::Context d0(0u);
  std::unique_ptr<l0::Context> d1;
  if (gpus >= 2) d1 = std::make_unique<l0::Context>(d0, 1u);
  const bool peers = d1 && d0.can_access_peer(*d1) && d1->can_access_peer(d0);
  if (modes.empty()) modes = peers ? std::vector<std::string>{"one", "tp"} : std::vector<std::string>{"one"};
  const Ids src = golden::read_ids("tests/golden/prompts/long.ids");   // 2,820 ids; the image prompt takes 400
  CHECK(src.size() >= 400);
  bool ok = true;
  Row one_card;
  for (const std::string& mode : modes) {
    if (mode != "one" && !peers) {
      std::printf("SKIP %s: two cards with peer access needed\n", mode.c_str());
      continue;
    }
    l0::CmdList imm = l0::CmdList::immediate(d0);
    if (mode == "tp") {
      if (mtp) std::printf("note: tp loads the head per card\n");
      std::array<loader::LoadedModel, 2> cards{
          loader::load_tp(d0, ckpt, {0, runtime::kTpDefaultCrossing}, kMaxLen, kHead, mtp),
          loader::load_tp(*d1, ckpt, {1, runtime::kTpDefaultCrossing}, kMaxLen, kHead, mtp)};
      const uint32_t hidden = cards[0].desc->hidden, used = cards[0].desc->vocab_used;
      std::printf("qwen media: tp, %s, max_len %u\n", cards[0].desc->name.c_str(), kMaxLen);
      runtime::TpEngine e(d0, *d1, std::move(cards), kMaxLen, {}, runtime::default_kv_cache());
      e.prepare_prefill();
      ok = check_mode("tp", e, imm, src, hidden, used, &one_card) && ok;
    } else {
      loader::LoadedModel full = loader::load(d0, ckpt, kMaxLen, mtp, kHead);
      const uint32_t hidden = full.desc->hidden, used = full.desc->vocab_used;
      std::printf("qwen media: one card, %s, max_len %u\n", full.desc->name.c_str(), kMaxLen);
      runtime::Engine e(d0, std::move(full), kMaxLen, /*debug_resid=*/false, runtime::default_kv_cache());
      e.prepare_prefill();
      ok = check_mode("one", e, imm, src, hidden, used, &one_card) && ok;
    }
  }
  std::printf("qwen_media_test %s\n", ok ? "OK" : "FAILED");
  return ok ? 0 : 1;
}
