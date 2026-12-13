// inkling2_verify_rows_bitwise_test - Inkling on one card: a verified row's bits do not depend on the list that computes
// it, so greedy speculative decoding is lossless (its text is the plain greedy text).
//
// Per golden prompt (code, chat, agentic: 12k ids, past the deep verify's position), one engine:
//   the plain run - the prompt prefilled, then `--steps` one-row verifies (the full head) each committed: every step's
//     logits row and argmax; and the plain step itself (Engine::append, the candidate head) for the same steps;
//   for every list width M = 1..kRows the plain run's ids walked M at a time from the prompt - verify of the next M
//     ids, commit(M) - every row's logits and argmax equal to the plain run's at that position, bit for bit; and the
//     plain step's ids walked the same way on the candidate head (the drafted round's), its ids the plain step's.
//     (The candidate head's pick is the full head's whenever the full head's winner is among its candidates, so the
//     two references may part at a near-tie; each list is held to its own head's plain step.)
//
// usage: inkling2_verify_rows_bitwise_test <snapshot> <golden dir> [kv8] [--steps N (256)]
// SKIP (77) when the snapshot or the golden prompts are missing.
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <vector>

#include "check.h"
#include "l0/context.h"
#include "runtime/inkling2/inkling2_engine.h"

namespace {
namespace ri = runtime::inkling2;
using D = model::Inkling2Desc;
using Ids = std::vector<uint32_t>;

Ids read_ids(const std::string& path) {
  std::ifstream file(path);
  Ids ids;
  for (uint32_t id; file >> id;) ids.push_back(id);
  return ids;
}

uint64_t row_hash(std::span<const float> row) {   // FNV-1a over the row's bytes
  const auto* p = reinterpret_cast<const uint8_t*>(row.data());
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < row.size_bytes(); ++i) h = (h ^ p[i]) * 1099511628211ull;
  return h;
}

struct Ref {
  Ids g;                    // g[0] = the id after the prompt, g[i + 1] = step i's argmax
  std::vector<uint64_t> h;  // step i's logits row
};

Ref plain(ri::Engine& e, const Ids& prompt, uint32_t steps, uint32_t chunk) {
  Ref r;
  std::vector<float> row(D::vocab_used);
  e.reset();
  r.g.push_back(e.prefill(prompt, chunk));
  for (uint32_t s = 0; s < steps; ++s) {
    const uint32_t id = r.g.back();
    const uint32_t next = e.verify({&id, 1})[0];
    e.read_logits(0, row);
    r.h.push_back(row_hash(row));
    e.commit(1);
    r.g.push_back(next);
  }
  return r;
}

// The plain step (append, the candidate head): its ids, g[0] the id after the prompt.
Ref plain_step(ri::Engine& e, const Ids& prompt, uint32_t steps, uint32_t chunk) {
  Ref r;
  e.reset();
  r.g.push_back(e.prefill(prompt, chunk));
  for (uint32_t s = 0; s < steps; ++s) r.g.push_back(e.append(r.g.back()));
  r.h.resize(steps);
  return r;
}

struct Walk {
  uint32_t rows = 0, logits_bad = 0, ids_bad = 0, first = ~0u;
};

Walk walk(ri::Engine& e, const Ids& prompt, const Ref& ref, uint32_t M, bool candidates, uint32_t chunk) {
  Walk w;
  std::vector<float> row(D::vocab_used);
  e.reset();
  CHECK(e.prefill(prompt, chunk) == ref.g[0]);
  const auto steps = uint32_t(ref.h.size());
  for (uint32_t i = 0; i + M <= steps; i += M) {
    const auto out = e.verify({ref.g.data() + i, M}, candidates);
    for (uint32_t r = 0; r < M; ++r) {
      bool bad = out[r] != ref.g[i + r + 1];
      w.ids_bad += bad;
      if (!candidates) {
        e.read_logits(r, row);
        const bool lb = row_hash(row) != ref.h[i + r];
        w.logits_bad += lb;
        bad = bad || lb;
      }
      if (bad && w.first == ~0u) w.first = i + r;
      ++w.rows;
    }
    e.commit(M);
  }
  return w;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: inkling2_verify_rows_bitwise_test <snapshot> <golden dir> [kv8] [--steps N]\n");
    return 2;
  }
  const std::string snapshot = argv[1], golden = argv[2];
  bool kv8 = false;
  uint32_t steps = 256;
  for (int i = 3; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "kv8") kv8 = true;
    else if (a == "--steps" && i + 1 < argc) steps = uint32_t(std::stoul(argv[++i]));
  }
  if (!std::filesystem::exists(snapshot) || !std::filesystem::exists(golden + "/code.ids")) {
    std::puts("SKIP: no Inkling snapshot or golden prompts");
    return 77;
  }
  const loader::Inkling2Checkpoint checkpoint(snapshot);
  l0::Context ctx(0);
  constexpr uint32_t chunk = ri::kPrefillRows;
  ri::Engine e(ctx, checkpoint, 16384, false, chunk, kv8);
  std::printf("Inkling one card, %s cache, %u steps a prompt, list widths 1..%u\n", kv8 ? "int8" : "bf16", steps,
              ri::kRows);
  bool ok = true;
  for (const char* name : {"code", "chat", "agentic"}) {
    const Ids prompt = read_ids(golden + "/" + name + ".ids");
    CHECK(!prompt.empty());
    const Ref ref = plain(e, prompt, steps, chunk), cref = plain_step(e, prompt, steps, chunk);
    uint32_t part = 0;
    while (part < steps && cref.g[part + 1] == ref.g[part + 1]) ++part;
    std::printf("  %-8s (%zu ids) the plain step's ids (candidate head) %s\n", name, prompt.size(),
                part == steps ? "equal the full head's" : ("part from the full head's at step " + std::to_string(part)).c_str());
    for (const bool cand : {false, true})
      for (uint32_t M = 1; M <= ri::kRows; ++M) {
        const Walk w = walk(e, prompt, cand ? cref : ref, M, cand, chunk);
        if (w.logits_bad == 0 && w.ids_bad == 0) {
          std::printf("  %-8s %s M %u %3u rows: bitwise the plain steps\n", name, cand ? "candidates" : "full head ",
                      M, w.rows);
          continue;
        }
        ok = false;
        std::printf("  %-8s %s M %u %3u rows: %u logits rows and %u ids differ, the first at step %u\n", name,
                    cand ? "candidates" : "full head ", M, w.rows, w.logits_bad, w.ids_bad, w.first);
      }
  }
  std::puts(ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
