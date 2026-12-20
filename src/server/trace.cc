#include "server/trace.h"

#include <algorithm>
#include <cstdio>
#include <functional>
#include <print>
#include <random>
#include <utility>

#include <httplib.h>

namespace server {
namespace {

constexpr size_t kBatchSpans = 512;   // the most spans one export carries
std::atomic<int> g_threads{0};

bool lower_hex(std::string_view s) {
  for (char c : s)
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
  return true;
}

bool zeros(std::string_view s) { return s.find_first_not_of('0') == std::string_view::npos; }

// The endpoint's origin (scheme://host[:port]) and path; false when it is no http:// or https:// URL with a host.
bool split_url(const std::string& url, std::string& origin, std::string& path) {
  const size_t scheme = url.find("://");
  if (scheme == std::string::npos) return false;
  const std::string s = url.substr(0, scheme);
  if (s != "http" && s != "https") return false;
  const size_t slash = url.find('/', scheme + 3);
  origin = url.substr(0, slash);
  if (origin.size() == scheme + 3) return false;   // no host
  path = slash == std::string::npos ? std::string() : url.substr(slash);
  if (path.empty() || path == "/") path = "/v1/traces";
  return true;
}

}  // namespace

std::optional<TraceParent> parse_traceparent(std::string_view h) {
  // 2 version, 32 trace id, 16 parent id, 2 flags, dash-separated; a later version may append fields after a dash
  if (h.size() < 55 || h[2] != '-' || h[35] != '-' || h[52] != '-') return std::nullopt;
  const std::string_view version = h.substr(0, 2), trace = h.substr(3, 32), span = h.substr(36, 16);
  if (!lower_hex(version) || version == "ff" || (version == "00" && h.size() != 55)) return std::nullopt;
  if (h.size() > 55 && h[55] != '-') return std::nullopt;
  if (!lower_hex(trace) || !lower_hex(span) || !lower_hex(h.substr(53, 2)) || zeros(trace) || zeros(span))
    return std::nullopt;
  return TraceParent{std::string(trace), std::string(span)};
}

std::string otlp_refusal(bool metrics, const std::string& endpoint) {
  if (endpoint.empty()) return {};
  if (!metrics)
    return "--otlp-traces-endpoint exports request traces, which run only with --metrics; give --metrics with it, or "
           "drop it";
  std::string origin, path;
  if (!split_url(endpoint, origin, path))
    return "--otlp-traces-endpoint expects an http:// or https:// URL (OTLP/HTTP, e.g. http://localhost:4318/v1/traces), "
           "got '" + endpoint + "'";
  return {};
}

std::string random_hex(size_t bytes) {
  thread_local std::mt19937_64 rng{(uint64_t(std::random_device{}()) << 32) ^ std::random_device{}() ^
                                   std::hash<std::thread::id>{}(std::this_thread::get_id())};
  static constexpr char kDigits[] = "0123456789abcdef";
  std::string out;
  do {
    out.clear();
    for (size_t i = 0; i < bytes; i += 8) {
      uint64_t v = rng();
      for (size_t b = 0; b < 8 && i + b < bytes; ++b, v >>= 8) {
        out += kDigits[(v >> 4) & 15];
        out += kDigits[v & 15];
      }
    }
  } while (zeros(out));
  return out;
}

nlohmann::json str_attr(std::string_view key, std::string_view value) {
  return {{"key", key}, {"value", {{"stringValue", value}}}};
}
nlohmann::json int_attr(std::string_view key, int64_t value) {
  return {{"key", key}, {"value", {{"intValue", std::to_string(value)}}}};
}
nlohmann::json bool_attr(std::string_view key, bool value) {
  return {{"key", key}, {"value", {{"boolValue", value}}}};
}
nlohmann::json double_attr(std::string_view key, double value) {
  return {{"key", key}, {"value", {{"doubleValue", value}}}};
}
nlohmann::json strs_attr(std::string_view key, const std::vector<std::string>& values) {
  nlohmann::json list = nlohmann::json::array();
  for (const std::string& v : values) list.push_back({{"stringValue", v}});
  return {{"key", key}, {"value", {{"arrayValue", {{"values", list}}}}}};
}

nlohmann::json otlp_span(const std::string& trace_id, const std::string& span_id, const std::string& parent,
                         const std::string& name, int kind, uint64_t start_ns, uint64_t end_ns,
                         nlohmann::json attributes, int status, const std::string& message) {
  nlohmann::json s = {{"traceId", trace_id},
                      {"spanId", span_id},
                      {"name", name},
                      {"kind", kind},
                      {"startTimeUnixNano", std::to_string(start_ns)},
                      {"endTimeUnixNano", std::to_string(std::max(start_ns, end_ns))},
                      {"attributes", std::move(attributes)}};
  if (!parent.empty()) s["parentSpanId"] = parent;
  if (status != 0) s["status"] = {{"code", status}, {"message", message}};
  return s;
}

Tracer::Tracer(const std::string& endpoint, size_t queue_spans) : url_(endpoint), capacity_(queue_spans) {
  (void)split_url(endpoint, origin_, path_);   // otlp_refusal checked it
  ++g_threads;
  thread_ = std::thread([this] { run(); });
}

Tracer::~Tracer() {
  {
    std::lock_guard<std::mutex> lock(mu_);
    stop_ = true;
  }
  cv_.notify_all();
  thread_.join();
  --g_threads;
}

int Tracer::threads() { return g_threads.load(); }

void Tracer::push(std::vector<nlohmann::json> spans) {
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (queue_.size() + spans.size() > capacity_) {
      dropped_.fetch_add(spans.size(), std::memory_order_relaxed);
      return;
    }
    for (nlohmann::json& s : spans) queue_.push_back(std::move(s));
  }
  cv_.notify_one();
}

bool Tracer::send(std::vector<nlohmann::json>& batch) {
  nlohmann::json scope = {{"scope", {{"name", "b70-serve"}, {"version", B70_VERSION}}}};
  scope["spans"] = std::move(batch);
  nlohmann::json resource = {{"resource", {{"attributes", nlohmann::json::array({str_attr("service.name", "b70-serve"),
                                                                                  str_attr("service.version", B70_VERSION)})}}}};
  resource["scopeSpans"] = nlohmann::json::array({std::move(scope)});
  nlohmann::json body;
  body["resourceSpans"] = nlohmann::json::array({std::move(resource)});
  httplib::Client client(origin_);
  client.set_connection_timeout(2, 0);
  client.set_read_timeout(5, 0);
  client.set_write_timeout(5, 0);
  const auto r = client.Post(path_, body.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace),
                             "application/json");
  const bool ok = r && r->status / 100 == 2;
  if (!ok && !failing_)
    std::print(stderr, "traces: export to {} failed ({}); spans are lost until it answers\n", url_,
               r ? "HTTP " + std::to_string(r->status) : httplib::to_string(r.error()));
  else if (ok && failing_)
    std::print(stderr, "traces: export to {} answers again\n", url_);
  if (ok != !failing_) std::fflush(stderr);
  failing_ = !ok;
  return ok;
}

void Tracer::run() {
  std::unique_lock<std::mutex> lock(mu_);
  for (;;) {
    cv_.wait(lock, [this] { return stop_ || !queue_.empty(); });
    if (queue_.empty()) break;   // stopping, nothing left
    std::vector<nlohmann::json> batch;
    while (!queue_.empty() && batch.size() < kBatchSpans) {
      batch.push_back(std::move(queue_.front()));
      queue_.pop_front();
    }
    const bool stopping = stop_;
    lock.unlock();
    const bool ok = send(batch);
    lock.lock();
    if (stopping && !ok) break;   // the collector does not answer: the server's stop does not wait for each batch
  }
}

}  // namespace server
