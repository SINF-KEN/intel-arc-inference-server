// Qwen4-35B-A3B's decision rows on a forced continuation, one card, for the f32 judge of a KV cache form at depth: the
// model planned and loaded as b70-serve does (cli::qwen4exp::settle, the int8 head, the n-gram table on the drive, no
// drafter), the prompt by the prompt pass, then each forced id fed by one decode step. The logits after the prompt and
// after each forced id ([1 + forced][vocab] fp32) go to <rows.f32>: the layout of the f32 reference's `logits`
// (qwen4exp_ref.py forced on the same prompt and forced ids), so a script compares them row by row.
//   qwen4_kv_rows <checkpoint> <prompt.ids> <force.ids> <rows.f32> [--kv-cache bf16|int8] [--max-len N]
#include <chrono>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "cli/qwen4exp_decode.h"
#include "cli/stdout_to_stderr.h"

namespace cq = cli::qwen4exp;
namespace rq = runtime::qwen4exp;

int main(int argc_in, char** argv_in) {
  bool kv8 = false;
  uint32_t max_len = 131072;
  std::vector<char*> args;
  for (int i = 0; i < argc_in; ++i) {
    const std::string w = argv_in[i];
    if ((w == "--kv-cache" || w == "--max-len") && i + 1 < argc_in) {
      const std::string v = argv_in[++i];
      if (w == "--max-len") max_len = uint32_t(std::stoul(v));
      else if (v == "int8" || v == "bf16") kv8 = v == "int8";
      else return 2;
    } else {
      args.push_back(argv_in[i]);
    }
  }
  if (args.size() != 5) {
    std::fprintf(stderr, "usage: qwen4_kv_rows <checkpoint> <prompt.ids> <force.ids> <rows.f32> [--kv-cache bf16|int8] "
                         "[--max-len N]\n");
    return 2;
  }
  cq::DecodeArgs a;
  a.path = loader::resolve_snapshot(args[1]);
  a.pipe.mode = cli::Parallel::One;
  a.lm_head = loader::LmHeadForm::Int8;
  a.prefill = true;
  a.max_len = cli::MaxLenArg{false, max_len};
  a.kv8 = kv8;
  const model::Qwen4ExpDesc full = cq::checkpoint_desc(a.path, a.kv8, a.pf_int8());
  const std::vector<uint32_t> prompt = cq::read_ids(args[2], full.vocab, model::q4_model_name(full));
  const std::vector<uint32_t> forced = cq::read_ids(args[3], full.vocab, model::q4_model_name(full));
  const loader::Q4PleHost ple(loader::q4_ple_dir(a.path));
  a.cards = 1;
  auto c0 = std::make_unique<l0::Context>(0u);
  const std::vector<l0::Context*> ctx = {c0.get()};
  const std::array<size_t, model::kQ4TpCards> dev{c0->memory_bytes(), c0->memory_bytes()};
  const cq::Settled s = cq::settle(full, a, dev, a.path, &ple);
  if (prompt.size() + forced.size() + 1 > s.max_len) {
    std::fprintf(stderr, "qwen4_kv_rows: %zu + %zu ids do not fit max_len %u\n", prompt.size(), forced.size(), s.max_len);
    return 2;
  }
  loader::Q4LoadedModel model = [&] {
    cli::StdoutToStderr redirect;
    return loader::load_qwen4exp(ctx, a.path, s.max_len, s.placement, a.lm_head, 0, false, s.tier ? &*s.tier : nullptr,
                                 nullptr, s.pf_rows, a.kv8, s.ple_ssd, a.pf_int8(), a.weights_cache);
  }();
  rq::Qwen4ExpEngine e(*c0, std::move(model), s.max_len, false, runtime::PipelineOptions{}, {}, a.host_experts);
  e.prepare_prefill();
  const size_t V = full.vocab;
  std::vector<float> rows((forced.size() + 1) * V);
  const auto t0 = std::chrono::steady_clock::now();
  e.prefill(prompt, e.prefill_chunk(uint32_t(prompt.size())));
  for (size_t j = 0; j <= forced.size(); ++j) {
    e.read_logits_into(rows.data() + j * V);
    if (j < forced.size()) e.ingest({forced[j]});
  }
  FILE* f = std::fopen(args[4], "wb");
  if (!f || std::fwrite(rows.data(), 4, rows.size(), f) != rows.size()) return 1;
  std::fclose(f);
  std::printf("qwen4_kv_rows: kv %s, max_len %u, %zu prompt ids + %zu forced -> %zu rows of %zu in %s (%.1f s)\n",
              kv8 ? "int8" : "bf16", s.max_len, prompt.size(), forced.size(), forced.size() + 1, V, args[4],
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  return 0;
}
