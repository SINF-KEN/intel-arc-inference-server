#pragma once
// b70-serve --metrics: GET /metrics in the Prometheus text format (version 0.0.4), under vLLM's metric names, labels
// and histogram buckets (vllm/v1/metrics/loggers.py, buckets.py, spec_decode/metrics.py), so vLLM's Grafana dashboard
// and scrapers read it unchanged; b70:* only for what vLLM has no name for. Recording is relaxed atomics: a decode
// step or the scheduler's tick never waits for a scrape. Tested by tests/server/metrics_test.cc.
#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace server {

// Where to get vLLM's dashboard (its Prometheus config, prometheus.yaml, is in the same folder).
inline constexpr const char* kVllmDashboard =
    "https://github.com/vllm-project/vllm/blob/main/examples/observability/prometheus_grafana/grafana.json";

// The text format's pieces. `labels` is a rendered list (`a="x",b="y"`, possibly empty).
std::string escape_label(std::string_view value);   // \ " and newline escaped
std::string label(std::string_view key, std::string_view value);   // key="value", the value escaped
std::string number(double v);   // Python's float repr, as prometheus_client writes it: 1.0, 0.25, +Inf
void write_head(std::string& out, std::string_view name, std::string_view help, std::string_view type);
void write_sample(std::string& out, std::string_view name, std::string_view labels, double value);
// b70:info: the mode (the lead of `parallel`, Options::parallel_desc) and the engine's version.
void write_info(std::string& out, std::string_view labels, std::string_view parallel);

// A counter of whole numbers.
struct Counter {
  std::atomic<uint64_t> n{0};
  void add(uint64_t v) { n.fetch_add(v, std::memory_order_relaxed); }
  uint64_t get() const { return n.load(std::memory_order_relaxed); }
};

// A histogram over fixed upper bounds; written cumulative with +Inf, _sum and _count.
class Histogram {
 public:
  explicit Histogram(std::vector<double> bounds);
  void observe(double v);
  void write(std::string& out, std::string_view name, std::string_view labels) const;
  uint64_t count() const;
  double sum() const { return sum_.load(std::memory_order_relaxed); }

 private:
  std::vector<double> bounds_;
  std::unique_ptr<std::atomic<uint64_t>[]> counts_;   // per bound, then the +Inf bucket (not cumulative)
  std::atomic<double> sum_{0};
};

// vLLM's bucket families.
std::vector<double> request_latency_buckets();
std::vector<double> time_to_first_token_buckets();
std::vector<double> inter_token_latency_buckets();
std::vector<double> request_tokens_buckets(uint32_t max_model_len);   // 1, 2, 5, 10, ... up to max_model_len

// The chat server's metrics (server::Server with Options::metrics), every series labelled model_name (the name
// /v1/models lists) and engine="0".
class Metrics {
 public:
  // `parallel`: Options::parallel_desc.
  Metrics(std::string model_name, uint32_t max_model_len, std::string parallel);

  // What the scheduler state reads at a scrape.
  struct State {
    double running = 0, waiting = 0;
    double kv_usage = 0;   // 0..1
  };

  // One finished request (the times are steady seconds). `reason`: stop, length, abort, error or repetition.
  struct Request {
    const char* reason = "stop";
    uint32_t prompt_tokens = 0, cached_tokens = 0, generation_tokens = 0;
    std::optional<uint32_t> max_tokens;   // the request's max_tokens as sent
    double arrived = 0, scheduled = 0;    // the HTTP handler took it; it left the queue
    double first_token = 0;               // 0: none came
    double finished = 0;
    bool prefix_cache = false;   // the prefix cache was on: its query and hit counters move only then, as vLLM's
  };
  void finished(const Request& r);
  // A request that failed before it had an outcome (an engine error, a cancel before its prefill): its reason alone.
  void failed(const char* reason);
  // A speculative iteration: the drafts verified and the ones kept.
  void spec_step(uint32_t drafted, uint32_t kept);
  void inter_token(double seconds);
  // The serial server's KV in use: the request's positions over its context (0 between requests).
  void set_kv_usage(double share) { kv_usage_.store(share, std::memory_order_relaxed); }
  double kv_usage() const { return kv_usage_.load(std::memory_order_relaxed); }

  std::string text(const State& s) const;

  static constexpr uint32_t kSpecPositions = 64;   // per-position acceptance counted up to here

 private:
  std::string labels_;   // model_name="...",engine="0"
  std::string parallel_;
  std::atomic<double> kv_usage_{0};
  Counter prompt_tokens_, generation_tokens_, prefix_queries_, prefix_hits_;
  Counter success_[5];   // by reason: stop, length, abort, error, repetition
  Counter drafts_, draft_tokens_, accepted_;
  Counter accepted_at_[kSpecPositions];
  std::atomic<uint32_t> positions_{0};   // the most drafts one iteration verified
  Histogram ttft_, itl_, tpot_, e2e_, queue_, prefill_, decode_, inference_;
  Histogram prompt_len_, generation_len_, max_generation_, max_tokens_param_, n_param_;
};

}  // namespace server
