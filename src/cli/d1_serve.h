#pragma once
// b70-serve's routes for d1-Omni-2B and d1-2B (cli/d1.h): the decision routes (the questions in, the answers out) and
// the raw slots route (one pass a sequence).
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <print>
#include <stdexcept>
#include <string>
#include <vector>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "cli/d1.h"
#include "loader/snapshot.h"
#include "runtime/lfm3/decide.h"
#include "server/api_key.h"
#include "server/metrics.h"

namespace cli::d1 {

inline std::string base64(const void* data, size_t n) {
  static constexpr char kA[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  const auto* p = static_cast<const uint8_t*>(data);
  std::string out;
  out.reserve((n + 2) / 3 * 4);
  for (size_t i = 0; i < n; i += 3) {
    const uint32_t v = uint32_t(p[i]) << 16 | (i + 1 < n ? uint32_t(p[i + 1]) << 8 : 0) | (i + 2 < n ? p[i + 2] : 0);
    out += kA[v >> 18];
    out += kA[(v >> 12) & 63];
    out += i + 1 < n ? kA[(v >> 6) & 63] : '=';
    out += i + 2 < n ? kA[v & 63] : '=';
  }
  return out;
}

// b70-serve d1 --metrics: GET /metrics (server/metrics.h) - each route's requests by status (b70:d1_requests_total),
// and of the decision requests answered their latency (vllm:e2e_request_latency_seconds), the tokens read
// (vllm:prompt_tokens_total), the questions answered (b70:d1_questions_total) and how they ended
// (vllm:request_success_total: stop when answered, error when the card failed; a refused one, a 400, counts in
// b70:d1_requests_total only).
class Meter {
 public:
  explicit Meter(const std::string& model)
      : labels_(server::label("model_name", model) + "," + server::label("engine", "0")) {}
  void request(const char* route, int status) {
    const std::lock_guard<std::mutex> g(mu_);
    ++requests_[{route, status}];
  }
  void answered(double seconds, uint64_t tokens, uint64_t questions) {
    latency_.observe(seconds);
    tokens_.add(tokens);
    questions_.add(questions);
    answered_.add(1);
  }
  void failed() { failed_.add(1); }
  std::string text() const {
    std::string out;
    server::write_head(out, "vllm:e2e_request_latency_seconds", "Histogram of e2e request latency in seconds.",
                       "histogram");
    latency_.write(out, "vllm:e2e_request_latency_seconds", labels_);
    server::write_head(out, "vllm:prompt_tokens_total", "Number of prefill tokens processed.", "counter");
    server::write_sample(out, "vllm:prompt_tokens_total", labels_, double(tokens_.get()));
    server::write_head(out, "vllm:request_success_total", "Count of successfully processed requests.", "counter");
    server::write_sample(out, "vllm:request_success_total", labels_ + "," + server::label("finished_reason", "stop"),
                         double(answered_.get()));
    server::write_sample(out, "vllm:request_success_total", labels_ + "," + server::label("finished_reason", "error"),
                         double(failed_.get()));
    server::write_head(out, "b70:d1_questions_total", "Questions answered by the decision routes.", "counter");
    server::write_sample(out, "b70:d1_questions_total", labels_, double(questions_.get()));
    server::write_head(out, "b70:d1_requests_total", "Requests by route and HTTP status.", "counter");
    {
      const std::lock_guard<std::mutex> g(mu_);
      for (const auto& [key, n] : requests_)
        server::write_sample(out, "b70:d1_requests_total",
                             labels_ + "," + server::label("route", key.first) + "," +
                                 server::label("status", std::to_string(key.second)),
                             double(n));
    }
    server::write_info(out, labels_, "1 card");
    return out;
  }

 private:
  std::string labels_;
  mutable std::mutex mu_;
  std::map<std::pair<std::string, int>, uint64_t> requests_;
  server::Histogram latency_{server::request_latency_buckets()};
  server::Counter tokens_, questions_, answered_, failed_;
};

// b70-serve d1: POST /v1/d1/slots runs one sequence -
//   {"ids": [...], "state_len": S, "question": [...] (-1 on the state), "slot_rows": [...], "head_rows": [...],
//    "head_ids": [[...], ...] (optional, one list a head row), "state_rows": R}
// and answers {"slot_hidden", "logits", "state_hidden": base64 of little-endian bf16 ([rows][2048], [head rows]
// [vocab] or each head row's head_ids in order, [R][2048]), "ms"}; d1's own host code (prompts, packing, pointer
// reads, calibration) stays the client's.
//
// POST /v1/decisions (and /v1/systemone, the same handler) answers d1's own requests -
//   {"model", "state" (a string, any JSON value, or null), "questions": {name: {"type", "instructions", "criteria",
//    ...}}, "read_kwargs": {"set_size", "score_readout", "abstain_below"}}
// with {"model", "answers": {name: answer}, "usage": {"input_tokens", "output_tokens": 0}}; a JSON array of requests
// is answered by an array in the same order. Prompts, packing, readouts and reading the values are the engine's
// (runtime/lfm3/decide.h); a request it cannot answer (pictures, audio, past the limits) is refused with a 400 naming
// why. `model` names the responses' model field.
// GET /health answers 200 once the model is loaded; GET /ready too, and 503 {"status":"full"} while `max_queued`
// requests already wait for the one pass running (--max-queued-requests): one more is refused with 429 and Retry-After.
// A non-empty `api_key` (--api-key) refuses a request to the routes but /health, /ready and /metrics that sends another
// key with 401 (server/api_key.h). `listening` runs once the model is loaded, before the port is taken; `server` is
// set while it listens.
inline int serve(const std::string& path, bool w8a8, const std::string& model, const std::string& host, int port,
                 bool metrics, std::optional<uint32_t> max_queued, const std::string& api_key,
                 std::function_ref<void()> listening,
                 std::atomic<httplib::Server*>& server) {
  l0::Context ctx(0);
  runtime::lfm3::Pass pass(ctx, path, w8a8);
  const runtime::lfm3::Decider decider(loader::resolve_snapshot(path));
  std::mutex one_pass;
  httplib::Server svr;
  server::require_api_key(svr, api_key);
  const auto error = [](httplib::Response& r, int status, const std::string& message) {
    r.status = status;
    r.set_content(nlohmann::json{{"error", {{"message", message}, {"type", "invalid_request_error"}}}}.dump(),
                  "application/json");
  };
  svr.Get("/health", [](const httplib::Request&, httplib::Response& r) {
    r.set_content(R"({"status":"ok"})", "application/json");
  });
  // the decision and slots requests received and not yet answered: one runs, the rest wait for its pass
  std::atomic<uint32_t> in_flight{0};
  const auto full = [&] { return max_queued && in_flight.load() > *max_queued; };
  svr.Get("/ready", [&](const httplib::Request&, httplib::Response& r) {
    if (full()) r.status = 503;
    r.set_content(nlohmann::json{{"status", full() ? "full" : "ready"}}.dump(), "application/json");
  });
  // A route's handler counted in in_flight, refused with 429 when the queue is full.
  const auto queued = [&](auto handler) {
    return [&, handler](const httplib::Request& req, httplib::Response& r) {
      if (++in_flight > (max_queued ? *max_queued + 1 : UINT32_MAX)) {
        --in_flight;
        r.set_header("Retry-After", "1");
        r.status = 429;
        r.set_content(nlohmann::json{{"error", {{"message", "server busy: " + std::to_string(*max_queued) +
                                                                " requests queued"},
                                                {"type", "rate_limit_exceeded"}}}}.dump(),
                      "application/json");
        return;
      }
      handler(req, r);
      --in_flight;
    };
  };
  std::optional<Meter> meter;
  if (metrics) {
    meter.emplace(model);
    svr.Get("/metrics", [&](const httplib::Request&, httplib::Response& r) {
      r.set_content(meter->text(), "text/plain; version=0.0.4; charset=utf-8");
    });
    // each of the model's routes by the status it answered (just before the response is written)
    svr.set_post_routing_handler([&](const httplib::Request& req, httplib::Response& r) {
      for (const char* route : {"/v1/decisions", "/v1/systemone", "/v1/d1/slots"})
        if (req.path == route) meter->request(route, r.status);
    });
  }
  const auto decisions = [&](const httplib::Request& req, httplib::Response& r) {
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<runtime::lfm3::Plan> plans;
    nlohmann::ordered_json body;
    try {   // every request of a batch is checked before the card runs any
      body = nlohmann::ordered_json::parse(req.body);
      if (body.is_array()) {
        for (size_t i = 0; i < body.size(); ++i) {
          try {
            plans.push_back(decider.plan(body[i]));
          } catch (const runtime::lfm3::Refused& e) {
            throw runtime::lfm3::Refused("request " + std::to_string(i) + ": " + e.what());
          }
        }
      } else {
        plans.push_back(decider.plan(body));
      }
    } catch (const nlohmann::json::exception& e) {
      return error(r, 400, std::string("the body is no JSON request: ") + e.what());
    } catch (const runtime::lfm3::Refused& e) {
      return error(r, 400, e.what());
    }
    uint64_t tokens = 0, questions = 0;
    try {
      nlohmann::ordered_json out = nlohmann::ordered_json::array();
      for (const runtime::lfm3::Plan& plan : plans) {
        std::vector<runtime::lfm3::Answer> passes;
        for (const runtime::lfm3::Sequence& s : plan.sequences) {
          const std::lock_guard<std::mutex> g(one_pass);
          passes.push_back(pass.run(s));
        }
        nlohmann::ordered_json a = decider.answer(plan, passes, pass.desc().hidden);
        tokens += a["usage"].value("input_tokens", uint64_t(0));
        questions += a["answers"].size();
        out.push_back({{"model", model}, {"answers", std::move(a["answers"])}, {"usage", std::move(a["usage"])}});
      }
      r.set_content((body.is_array() ? out : out[0]).dump(), "application/json");
      if (meter) meter->answered(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), tokens,
                                 questions);
    } catch (const std::exception& e) {
      if (meter) meter->failed();
      error(r, 500, e.what());
    }
  };
  svr.Post("/v1/decisions", queued(decisions));
  svr.Post("/v1/systemone", queued(decisions));
  svr.Post("/v1/d1/slots", queued([&](const httplib::Request& req, httplib::Response& r) {
    try {
      const nlohmann::json j = nlohmann::json::parse(req.body);
      runtime::lfm3::Sequence s;
      s.ids = j.at("ids").get<std::vector<uint32_t>>();
      s.state_len = j.at("state_len").get<uint32_t>();
      s.question = j.at("question").get<std::vector<int32_t>>();
      s.slot_rows = j.value("slot_rows", std::vector<uint32_t>{});
      s.head_rows = j.value("head_rows", std::vector<uint32_t>{});
      s.head_ids = j.value("head_ids", std::vector<std::vector<uint32_t>>{});
      s.state_rows = j.value("state_rows", 0u);
      const std::lock_guard<std::mutex> g(one_pass);
      const runtime::lfm3::Answer a = pass.run(s);
      r.set_content(nlohmann::json{{"slot_hidden", base64(a.slot_hidden.data(), a.slot_hidden.size() * 2)},
                                   {"logits", base64(a.logits.data(), a.logits.size() * 2)},
                                   {"state_hidden", base64(a.state_hidden.data(), a.state_hidden.size() * 2)},
                                   {"ms", a.ms}}.dump(),
                    "application/json");
    } catch (const std::exception& e) {
      error(r, 400, e.what());
    }
  }));
  listening();
  std::print(stderr, "{} on {}: http://{}:{}/v1/decisions (also /v1/systemone; one pass a sequence of up to {} "
             "questions), /v1/d1/slots ({}, {:.2f} GB of weights)\n", pass.desc().name, ctx.name(), host, port,
             decider.set_size(), w8a8 ? "W8A8" : "bf16", pass.weight_bytes() / 1e9);
  if (meter)
    std::print(stderr, "metrics: http://{}:{}/metrics (vLLM metric names where one fits, b70:d1_* for the rest; vLLM's "
               "Grafana dashboard reads its latency, token and finish-reason panels as is: {})\n", host, port,
               server::kVllmDashboard);
  server = &svr;
  const bool ok = svr.listen(host, port);
  server = nullptr;
  if (!ok) throw std::runtime_error("failed to bind http://" + host + ":" + std::to_string(port));
  return 0;
}

}  // namespace cli::d1
