#include "server/metrics.h"

#include <algorithm>
#include <cmath>
#include <format>

namespace server {

std::string escape_label(std::string_view value) {
  std::string out;
  out.reserve(value.size());
  for (char c : value) {
    if (c == '\\') out += "\\\\";
    else if (c == '"') out += "\\\"";
    else if (c == '\n') out += "\\n";
    else out += c;
  }
  return out;
}

std::string label(std::string_view key, std::string_view value) {
  return std::string(key) + "=\"" + escape_label(value) + "\"";
}

std::string number(double v) {
  if (std::isnan(v)) return "NaN";
  if (std::isinf(v)) return v > 0 ? "+Inf" : "-Inf";
  std::string s = std::format("{}", v);
  if (s.find_first_of(".en") == std::string::npos) s += ".0";
  return s;
}

void write_head(std::string& out, std::string_view name, std::string_view help, std::string_view type) {
  out += std::format("# HELP {} {}\n# TYPE {} {}\n", name, help, name, type);
}

void write_sample(std::string& out, std::string_view name, std::string_view labels, double value) {
  out += name;
  if (!labels.empty()) out += std::format("{{{}}}", labels);
  out += ' ';
  out += number(value);
  out += '\n';
}

Histogram::Histogram(std::vector<double> bounds)
    : bounds_(std::move(bounds)), counts_(std::make_unique<std::atomic<uint64_t>[]>(bounds_.size() + 1)) {}

void Histogram::observe(double v) {
  // the first bound at or above v (Prometheus buckets are `le`), else +Inf
  const size_t i = static_cast<size_t>(std::lower_bound(bounds_.begin(), bounds_.end(), v) - bounds_.begin());
  counts_[i].fetch_add(1, std::memory_order_relaxed);
  sum_.fetch_add(v, std::memory_order_relaxed);
}

uint64_t Histogram::count() const {
  uint64_t n = 0;
  for (size_t i = 0; i <= bounds_.size(); ++i) n += counts_[i].load(std::memory_order_relaxed);
  return n;
}

void Histogram::write(std::string& out, std::string_view name, std::string_view labels) const {
  const std::string sep = labels.empty() ? "" : ",";
  // _count is the +Inf bucket's: both from the same reads, so a scrape during an observe stays consistent
  uint64_t cumulative = 0;
  for (size_t i = 0; i <= bounds_.size(); ++i) {
    cumulative += counts_[i].load(std::memory_order_relaxed);
    const std::string le = label("le", i < bounds_.size() ? number(bounds_[i]) : "+Inf");
    write_sample(out, std::string(name) + "_bucket", std::string(labels) + sep + le, double(cumulative));
  }
  write_sample(out, std::string(name) + "_count", labels, double(cumulative));
  write_sample(out, std::string(name) + "_sum", labels, sum());
}

std::vector<double> request_latency_buckets() {
  return {0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0, 120.0, 240.0, 480.0,
          960.0, 1920.0, 7680.0};
}

std::vector<double> time_to_first_token_buckets() {
  return {0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75, 1.0,
          2.5,   5.0,   7.5,  10.0, 20.0, 40.0, 80.0, 160.0, 640.0, 2560.0};
}

std::vector<double> inter_token_latency_buckets() {
  return {0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0, 20.0, 40.0, 80.0};
}

std::vector<double> request_tokens_buckets(uint32_t max_model_len) {
  std::vector<double> out;
  for (double scale = 1;; scale *= 10) {
    for (double m : {1.0, 2.0, 5.0}) {
      if (m * scale > max_model_len) return out;
      out.push_back(m * scale);
    }
  }
}

void write_info(std::string& out, std::string_view labels, std::string_view parallel) {
  // the mode: the lead of the description ("tp - ...", "replica - ...", "1 card, ...")
  std::string mode(parallel.substr(0, std::min(parallel.find(" - "), parallel.find(','))));
  if (mode == "1") mode = "1 card";
  write_head(out, "b70:info", "The serving mode (b70-serve --parallel as resolved) and the engine's version.", "gauge");
  write_sample(out, "b70:info",
               std::string(labels) + "," + label("mode", mode) + "," + label("parallel", parallel) + "," +
                   label("version", B70_VERSION),
               1);
}

namespace {

constexpr const char* kReasons[] = {"stop", "length", "abort", "error", "repetition"};

size_t reason_index(std::string_view reason) {
  for (size_t i = 0; i < std::size(kReasons); ++i)
    if (reason == kReasons[i]) return i;
  return 3;   // an unknown reason counts as an error
}

}  // namespace

Metrics::Metrics(std::string model_name, uint32_t max_model_len, std::string parallel)
    : labels_(label("model_name", model_name) + "," + label("engine", "0")),
      parallel_(std::move(parallel)),
      ttft_(time_to_first_token_buckets()),
      itl_(inter_token_latency_buckets()),
      tpot_(inter_token_latency_buckets()),
      e2e_(request_latency_buckets()),
      queue_(request_latency_buckets()),
      prefill_(request_latency_buckets()),
      decode_(request_latency_buckets()),
      inference_(request_latency_buckets()),
      prompt_len_(request_tokens_buckets(max_model_len)),
      generation_len_(request_tokens_buckets(max_model_len)),
      max_generation_(request_tokens_buckets(max_model_len)),
      max_tokens_param_(request_tokens_buckets(max_model_len)),
      n_param_({1, 2, 5, 10, 20}) {}

void Metrics::finished(const Request& r) {
  success_[reason_index(r.reason)].add(1);
  prompt_tokens_.add(r.prompt_tokens);
  generation_tokens_.add(r.generation_tokens);
  if (r.prefix_cache) {
    prefix_queries_.add(r.prompt_tokens);
    prefix_hits_.add(std::min(r.cached_tokens, r.prompt_tokens));
  }
  // vLLM's intervals: queued to scheduled, scheduled to the first token (prefill), the first token to the last
  // (decode), scheduled to the last (inference); a request with no token ends its prefill at its end.
  const double first = r.first_token != 0 ? r.first_token : r.finished;
  if (r.first_token != 0) ttft_.observe(r.first_token - r.arrived);
  e2e_.observe(r.finished - r.arrived);
  queue_.observe(r.scheduled - r.arrived);
  prefill_.observe(first - r.scheduled);
  decode_.observe(r.finished - first);
  inference_.observe(r.finished - r.scheduled);
  tpot_.observe(r.generation_tokens > 1 ? (r.finished - first) / (r.generation_tokens - 1) : 0.0);
  prompt_len_.observe(r.prompt_tokens);
  generation_len_.observe(r.generation_tokens);
  max_generation_.observe(r.generation_tokens);   // vLLM's: the most of a request's n choices (n is always 1 here)
  if (r.max_tokens) max_tokens_param_.observe(*r.max_tokens);
  n_param_.observe(1);
}

void Metrics::failed(const char* reason) {
  success_[reason_index(reason)].add(1);
}

void Metrics::spec_step(uint32_t drafted, uint32_t kept) {
  if (drafted == 0) return;   // vLLM counts a draft only where tokens were proposed
  const uint32_t accepted = std::min(kept, drafted);
  drafts_.add(1);
  draft_tokens_.add(drafted);
  accepted_.add(accepted);
  for (uint32_t i = 0; i < std::min(accepted, kSpecPositions); ++i) accepted_at_[i].add(1);
  const uint32_t positions = std::min(drafted, kSpecPositions);
  uint32_t seen = positions_.load(std::memory_order_relaxed);
  while (seen < positions && !positions_.compare_exchange_weak(seen, positions, std::memory_order_relaxed)) {
  }
}

void Metrics::inter_token(double seconds) { itl_.observe(seconds); }

std::string Metrics::text(const State& s) const {
  std::string out;
  const auto gauge = [&](const char* name, const char* help, double v) {
    write_head(out, name, help, "gauge");
    write_sample(out, name, labels_, v);
  };
  const auto counter = [&](const char* name, const char* help, const Counter& c) {
    write_head(out, std::string(name) + "_total", help, "counter");
    write_sample(out, std::string(name) + "_total", labels_, double(c.get()));
  };
  const auto histogram = [&](const char* name, const char* help, const Histogram& h) {
    write_head(out, name, help, "histogram");
    h.write(out, name, labels_);
  };
  gauge("vllm:num_requests_running", "Number of requests in model execution batches.", s.running);
  gauge("vllm:num_requests_waiting", "Number of requests waiting to be processed.", s.waiting);
  gauge("vllm:kv_cache_usage_perc", "KV-cache usage. 1 means 100 percent usage.", s.kv_usage);
  counter("vllm:prefix_cache_queries", "Prefix cache queries, in terms of number of queried tokens.", prefix_queries_);
  counter("vllm:prefix_cache_hits", "Prefix cache hits, in terms of number of cached tokens.", prefix_hits_);
  counter("vllm:prompt_tokens", "Number of prefill tokens processed.", prompt_tokens_);
  counter("vllm:generation_tokens", "Number of generation tokens processed.", generation_tokens_);
  write_head(out, "vllm:request_success_total", "Count of successfully processed requests.", "counter");
  for (size_t i = 0; i < std::size(kReasons); ++i)
    write_sample(out, "vllm:request_success_total", labels_ + "," + label("finished_reason", kReasons[i]),
                 double(success_[i].get()));
  histogram("vllm:request_prompt_tokens", "Number of prefill tokens processed.", prompt_len_);
  histogram("vllm:request_generation_tokens", "Number of generation tokens processed.", generation_len_);
  histogram("vllm:request_max_num_generation_tokens", "Histogram of maximum number of requested generation tokens.",
            max_generation_);
  histogram("vllm:request_params_n", "Histogram of the n request parameter.", n_param_);
  histogram("vllm:request_params_max_tokens", "Histogram of the max_tokens request parameter.", max_tokens_param_);
  histogram("vllm:time_to_first_token_seconds", "Histogram of time to first token in seconds.", ttft_);
  histogram("vllm:inter_token_latency_seconds", "Histogram of inter-token latency in seconds.", itl_);
  histogram("vllm:request_time_per_output_token_seconds", "Histogram of time_per_output_token_seconds per request.",
            tpot_);
  histogram("vllm:e2e_request_latency_seconds", "Histogram of e2e request latency in seconds.", e2e_);
  histogram("vllm:request_queue_time_seconds", "Histogram of time spent in WAITING phase for request.", queue_);
  histogram("vllm:request_inference_time_seconds", "Histogram of time spent in RUNNING phase for request.", inference_);
  histogram("vllm:request_prefill_time_seconds", "Histogram of time spent in PREFILL phase for request.", prefill_);
  histogram("vllm:request_decode_time_seconds", "Histogram of time spent in DECODE phase for request.", decode_);
  counter("vllm:spec_decode_num_drafts", "Number of spec decoding drafts.", drafts_);
  counter("vllm:spec_decode_num_draft_tokens", "Number of draft tokens.", draft_tokens_);
  counter("vllm:spec_decode_num_accepted_tokens", "Number of accepted tokens.", accepted_);
  write_head(out, "vllm:spec_decode_num_accepted_tokens_per_pos_total", "Accepted tokens per draft position.",
             "counter");
  for (uint32_t i = 0; i < positions_.load(std::memory_order_relaxed); ++i)
    write_sample(out, "vllm:spec_decode_num_accepted_tokens_per_pos_total",
                 labels_ + "," + label("position", std::to_string(i)), double(accepted_at_[i].get()));
  write_info(out, labels_, parallel_);
  return out;
}

}  // namespace server
