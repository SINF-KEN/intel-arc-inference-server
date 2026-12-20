// Inkling 2 Mini's images in the engine: a request's embedding rows (runtime::PromptMedia) over the image tokens of a
// prompt pass, on one card and tp.
//   inkling2_media_test <snapshot> [one|tp ...] [kv8|int8] [dflash=<DFlash 2 drafter folder>]
// The real checkpoint with a 5,200-id prompt and a 16 x 16 image at 1,900 (its tokens straddle the 2,048 block end);
// each mode named (default: one, then tp when a second card is present) gets its own engine in turn. SKIP 77
// without the checkpoint or a card. What it checks, per mode:
//   1. refusals: a media with positions or a shift, and rows that are not whole, are refused by set_media
//   2. identity: the image tokens' rows set to the bf16 embed_norm(table row) of the text the plain prompt has there
//      give the plain run's logits to bf16 rounding (the engine keeps the normed embedding in fp32, the rows are bf16:
//      not bit for bit) - closer than random rows by kUse x
//   3. the image run (random rows) cut through its tokens: two prefill calls cut at 2,000 (inside the image), 1,900
//      (before it) and 2,156 (after it), the prefix cache's hook (a chunk end at the 2,048 block end inside the image),
//      the 2,048-row chunk width, against the one-call run: the logits' cosine distance (kTol) and the first ids;
//      bitwise where the chunks fall in the same GEMM classes (printed)
//   4. the rows are used: the same prompt without media (the pad id's own embedding) is further from the image run than
//      the cuts are (kUse x the largest cut distance)
//   5. the drafter: the first ids of a drafted run after the image prompt are the plain steps' (greedy is lossless)
//   6. text after set_media(null) and reset() gives the first plain run's logits bit for bit (nothing is held over)
// Across modes the one-card image run is the bar: tp's logits and ids within kTol.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "check.h"
#include "common/bf16.h"
#include "loader/safetensors.h"
#include "runtime/inkling2/inkling2_engine.h"
#include "runtime/inkling2/inkling2_tp_engine.h"

namespace {
namespace ink = runtime::inkling2;
using D = model::Inkling2Desc;
using Ids = std::vector<uint32_t>;
constexpr uint32_t kPad = 200054;   // <|unused_200054|>
constexpr uint32_t kLen = 5200, kAt = 1900, kGrid = 16, kPads = kGrid * kGrid, kMaxLen = 8192;
constexpr uint32_t kGen = 8, kDrafted = 8;
constexpr double kTol = 2e-3;   // cosine distance between two chunkings of one prompt (and of two modes)
constexpr double kUse = 10.0;   // a control must sit this far past what it is held against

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

// the prompt as text (ids everywhere), the same with the image's pad ids over [kAt, kAt + kPads)
struct Prompts {
  Ids text, image;
};
Prompts prompts() {
  Prompts p;
  for (uint32_t i = 0; i < kLen; ++i) p.text.push_back(20 + (i * 131) % 509);
  p.image = p.text;
  std::fill(p.image.begin() + kAt, p.image.begin() + kAt + kPads, kPad);
  return p;
}

std::shared_ptr<const runtime::PromptMedia> rows_media(std::vector<uint16_t> bf16) {
  auto m = std::make_shared<runtime::PromptMedia>();
  m->rows.emplace_back(kAt, std::make_shared<const std::vector<uint16_t>>(std::move(bf16)));
  return m;
}
// random rows of rms about 1 (the scale of a normed embedding)
std::shared_ptr<const runtime::PromptMedia> random_rows() {
  std::vector<uint16_t> rows;
  uint32_t lcg = 12345;
  for (uint32_t i = 0; i < kPads * D::hidden; ++i) {
    lcg = lcg * 1664525u + 1013904223u;
    rows.push_back(common::f32_to_bf16((float(lcg >> 8) / float(1u << 24) - 0.5f) * 3.4f));
  }
  return rows_media(std::move(rows));
}
// the text prompt's embeddings there, as the model makes them: bf16 of the table's row through embed_norm
std::shared_ptr<const runtime::PromptMedia> identity_rows(const loader::SafetensorsSet& set, const Ids& text,
                                                          float eps) {
  const std::string root(model::kInkling2Prefix);
  const auto* table = reinterpret_cast<const uint16_t*>(set.data(set.tensors().at(root + "embed.weight")));
  const auto* gamma = reinterpret_cast<const uint16_t*>(set.data(set.tensors().at(root + "embed_norm.weight")));
  std::vector<uint16_t> rows;
  for (uint32_t t = kAt; t < kAt + kPads; ++t) {
    const uint16_t* row = table + size_t(text[t]) * D::hidden;
    float ss = 0.f;
    for (uint32_t i = 0; i < D::hidden; ++i) ss += common::bf16_to_f32(row[i]) * common::bf16_to_f32(row[i]);
    const float inv = 1.f / std::sqrt(ss / D::hidden + eps);
    for (uint32_t i = 0; i < D::hidden; ++i)
      rows.push_back(common::f32_to_bf16(common::bf16_to_f32(row[i]) * inv * common::bf16_to_f32(gamma[i])));
  }
  return rows_media(std::move(rows));
}

struct Row {
  std::vector<float> logits;   // the prompt's last row
  Ids ids;                     // the first kGen ids
};

// `cuts`: the prompt prefilled in calls ending there; `hook`: the prefix cache's block hook set (chunks end at block
// ends)
template <class E>
Row run(E& e, const std::shared_ptr<const runtime::PromptMedia>& media, const Ids& ids, std::vector<uint32_t> cuts = {},
        uint32_t cap = ink::kPrefillRows, bool hook = false) {
  e.reset();
  e.set_media(media);
  if (hook) e.set_block_hook([](uint32_t, bool) {});
  cuts.push_back(uint32_t(ids.size()));
  uint32_t from = 0, next = 0;
  for (const uint32_t cut : cuts) {
    next = e.prefill(std::span<const uint32_t>(ids.data() + from, cut - from), cap);
    from = cut;
  }
  if (hook) e.set_block_hook({});
  Row r;
  r.logits.resize(D::vocab_used);
  e.read_prefill_logits(r.logits);
  for (uint32_t i = 0; i < kGen; ++i) {
    r.ids.push_back(next);
    next = e.append(next);
  }
  return r;
}

template <class E>
Ids drafted(E& e, const std::shared_ptr<const runtime::PromptMedia>& media, const Ids& ids) {
  e.reset();
  e.set_media(media);
  uint32_t next = e.prefill(ids, ink::kPrefillRows);
  Ids out;
  while (out.size() < kDrafted) next = e.step_drafted(next, std::min(7u, kDrafted - uint32_t(out.size()) - 1), out);
  out.resize(kDrafted);
  return out;
}

template <class E>
bool check_mode(const char* mode, E& e, const Prompts& p, const loader::SafetensorsSet& set, float eps, Row* one_card) {
  bool ok = true;
  const auto say = [&](bool good, const std::string& what, double d, bool bits) {
    std::printf("  %-4s %-62s %s distance %.3g%s\n", mode, what.c_str(), good ? "ok  " : "FAIL", d,
                bits ? "  (bit-equal)" : "");
    ok = ok && good;
  };
  // 1. refusals
  {
    auto positions = std::make_shared<runtime::PromptMedia>(*random_rows());
    positions->pos.push_back({0, 0, 0});
    auto shifted = std::make_shared<runtime::PromptMedia>(*random_rows());
    shifted->shift = 3;
    auto ragged = std::make_shared<runtime::PromptMedia>();
    ragged->rows.emplace_back(kAt, std::make_shared<const std::vector<uint16_t>>(D::hidden + 1));
    bool refused = true;
    for (const auto& m : {positions, shifted, ragged}) {
      try {
        e.set_media(m);
        refused = false;
      } catch (const std::invalid_argument&) {
      }
    }
    say(refused, "set_media refuses positions, a shift and ragged rows", 0, false);
  }
  const auto media = random_rows();
  const Row plain = run(e, nullptr, p.text);
  // 2. identity
  const Row ident = run(e, identity_rows(set, p.text, eps), p.image);
  const Row rand = run(e, media, p.image);
  {
    const double di = distance(ident.logits, plain.logits), dr = distance(rand.logits, plain.logits);
    std::printf("       identity rows: first ids %s the plain run's\n",
                ident.ids == plain.ids ? "equal" : "differ from");
    say(di * kUse < dr, "identity rows land on the plain run, random rows do not", di, false);
  }
  // 3. cuts
  double worst = 0;
  const auto cut = [&](const std::string& what, const Row& c) {
    const double d = distance(c.logits, rand.logits);
    worst = std::max(worst, d);
    say(d <= kTol && std::equal(c.ids.begin(), c.ids.begin() + 4, rand.ids.begin()), what, d,
        same_bits(c.logits, rand.logits));
  };
  for (const uint32_t at : {2000u, 1900u, 2156u})
    cut("image: two prefill calls cut at " + std::to_string(at), run(e, media, p.image, {at}));
  cut("image: the prefix cache's hook (chunk end at 2048, inside)",
      run(e, media, p.image, {}, ink::kPrefillRows, true));
  cut("image: 2048-row chunks", run(e, media, p.image, {}, ink::kPrefillAttentionRows));
  // 4. the rows are used
  {
    const double d = distance(run(e, nullptr, p.image).logits, rand.logits);
    say(d > std::max(worst, 1e-6) * kUse, "controls: the pad ids' own embeddings differ from the rows", d, false);
  }
  // 5. the drafter on the injected rows
  if (e.drafter()) {
    const Ids d = drafted(e, media, p.image);
    say(std::equal(d.begin(), d.begin() + 4, rand.ids.begin()), "drafted run: the first ids are the plain steps'", 0,
        false);
  }
  // 6. nothing held over
  {
    const Row again = run(e, nullptr, p.text);
    const bool bits = same_bits(again.logits, plain.logits), ids = again.ids == plain.ids;
    say(bits && ids, std::string("text after set_media(null) == the first text run") + (ids ? "" : " (the ids differ)"),
        distance(again.logits, plain.logits), bits);
  }
  if (one_card) {
    if (one_card->logits.empty()) {
      *one_card = rand;
    } else {
      const double d = distance(rand.logits, one_card->logits);
      const bool bits = same_bits(rand.logits, one_card->logits);
      say(d <= kTol && rand.ids == one_card->ids, "image run vs the one-card run", d, bits);
    }
  }
  return ok;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <snapshot> [one|tp ...] [kv8|int8] [dflash=DIR]\n", argv[0]);
    return 2;
  }
  std::vector<std::string> modes;
  std::string dflash;
  bool kv8 = false, int8_pass = false;
  for (int i = 2; i < argc; ++i) {
    const std::string_view a = argv[i];
    if (a == "one" || a == "tp") modes.emplace_back(a);
    else if (a == "kv8") kv8 = true;
    else if (a == "int8") kv8 = int8_pass = true;
    else if (a.starts_with("dflash=")) dflash = std::string(a.substr(7));
    else {
      std::fprintf(stderr, "unknown argument %s\n", argv[i]);
      return 2;
    }
  }
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  // the checkpoint's files (and the drafter's) are read before any card is asked for: a box without them skips
  std::unique_ptr<const loader::Inkling2Checkpoint> loaded;
  try {
    loaded = std::make_unique<const loader::Inkling2Checkpoint>(argv[1], dflash);
  } catch (const std::exception& e) {
    std::printf("SKIP: %s\n", e.what());
    return 77;
  }
  const loader::Inkling2Checkpoint& checkpoint = *loaded;
  uint32_t gpus = 0;
  try {
    gpus = l0::Context::gpu_count();
  } catch (const std::exception&) {   // no Level Zero driver at all
  }
  if (gpus < 1) {
    std::printf("SKIP: no GPU\n");
    return 77;
  }
  if (modes.empty())
    modes = gpus >= 2 ? std::vector<std::string>{"one", "tp"} : std::vector<std::string>{"one"};
  const loader::SafetensorsSet set(checkpoint.directory());
  const Prompts p = prompts();
  bool ok = true;
  Row one_card;
  l0::Context card0(0);
  for (const std::string& mode : modes) {
    if (mode != "one" && gpus < 2) {
      std::printf("SKIP %s: one GPU\n", mode.c_str());
      continue;
    }
    std::printf("inkling2 media: %s, kv cache %s, prompt pass %s\n", mode.c_str(), kv8 ? "int8" : "bf16",
                int8_pass ? "l0-int8" : "l0");
    if (mode == "one") {
      ink::Engine e(card0, checkpoint, kMaxLen, true, ink::kPrefillRows, kv8, int8_pass);
      ok = check_mode("one", e, p, set, checkpoint.desc().eps, &one_card) && ok;
    } else {
      l0::Context card1(card0, 1);
      ink::TpEngine e(card0, card1, checkpoint, kMaxLen, true, ink::kPrefillRows, kv8, int8_pass);
      ok = check_mode("tp", e, p, set, checkpoint.desc().eps, &one_card) && ok;
    }
  }
  std::printf("inkling2_media_test %s\n", ok ? "OK" : "FAILED");
  return ok ? 0 : 1;
}
