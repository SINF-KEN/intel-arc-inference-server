#pragma once
// b70-serve --metrics --otlp-traces-endpoint URL: one OpenTelemetry trace a request, exported as OTLP/HTTP with the
// JSON encoding (POST <URL>, its path /v1/traces when it names none) from one background thread. A request's spans go
// into a bounded queue on its own HTTP thread after it finished; a full queue drops them and counts them
// (b70:trace_spans_dropped_total in /metrics). No decode step or scheduler tick touches the queue or the network.
// Tested by tests/server/trace_test.cc.
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

namespace server {

// The W3C trace context's traceparent header (version-trace_id-parent_id-flags, lowercase hex). nullopt: absent or
// not valid (the version ff, ids of zeros, a wrong length): the request starts a new trace.
struct TraceParent {
  std::string trace_id;   // 32 hex digits
  std::string span_id;    // 16
};
std::optional<TraceParent> parse_traceparent(std::string_view header);

// Why --otlp-traces-endpoint `endpoint` cannot start with --metrics `metrics`: traces need --metrics, and the endpoint
// is an http:// or https:// URL. Empty: it can (or no endpoint was given).
std::string otlp_refusal(bool metrics, const std::string& endpoint);

// `bytes` random bytes in lowercase hex, never all zeros: a trace id (16) or a span id (8).
std::string random_hex(size_t bytes);

// OTLP's AnyValue attributes (KeyValue in its JSON form); an int64 is a decimal string, as the encoding asks.
nlohmann::json str_attr(std::string_view key, std::string_view value);
nlohmann::json int_attr(std::string_view key, int64_t value);
nlohmann::json bool_attr(std::string_view key, bool value);
nlohmann::json double_attr(std::string_view key, double value);
nlohmann::json strs_attr(std::string_view key, const std::vector<std::string>& values);

// One span in OTLP's JSON form. `parent` empty: a root. kind: 1 internal, 2 server. status: 0 unset, 2 error.
nlohmann::json otlp_span(const std::string& trace_id, const std::string& span_id, const std::string& parent,
                         const std::string& name, int kind, uint64_t start_ns, uint64_t end_ns,
                         nlohmann::json attributes, int status = 0, const std::string& message = "");

class Tracer {
 public:
  // `endpoint`: as otlp_refusal accepts it. `queue_spans`: the most spans queued for the exporter.
  Tracer(const std::string& endpoint, size_t queue_spans);
  // The spans still queued are sent (one try each batch; a failure drops the rest), then the thread ends.
  ~Tracer();
  Tracer(const Tracer&) = delete("runs its own threads; pass it by reference");
  Tracer& operator=(const Tracer&) = delete("runs its own threads; pass it by reference");

  // One request's spans: all queued, or (no room for all) all dropped and counted. Waits only for the queue's mutex,
  // which the exporter holds to take a batch, never across its send.
  void push(std::vector<nlohmann::json> spans);
  uint64_t dropped() const { return dropped_.load(std::memory_order_relaxed); }
  const std::string& url() const { return url_; }
  // Exporter threads running in this process (a test checks that none starts without --metrics).
  static int threads();

 private:
  void run();
  bool send(std::vector<nlohmann::json>& batch);

  std::string url_, origin_, path_;
  size_t capacity_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<nlohmann::json> queue_;   // mu_
  bool stop_ = false;                  // mu_
  bool failing_ = false;               // the exporter thread's: the last send failed (said once on the log)
  std::atomic<uint64_t> dropped_{0};
  std::thread thread_;
};

}  // namespace server
