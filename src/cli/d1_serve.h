#pragma once
// b70-serve's route for d1-Omni-2B (cli/d1.h): one pass a request.
#include <cstdint>
#include <functional>
#include <mutex>
#include <print>
#include <stdexcept>
#include <string>
#include <vector>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "cli/d1.h"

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

// b70-serve d1: POST /v1/d1/slots runs one sequence -
//   {"ids": [...], "state_len": S, "question": [...] (-1 on the state), "slot_rows": [...], "head_rows": [...],
//    "head_ids": [[...], ...] (optional, one list a head row), "state_rows": R}
// and answers {"slot_hidden", "logits", "state_hidden": base64 of little-endian bf16 ([rows][2048], [head rows]
// [vocab] or each head row's head_ids in order, [R][2048]), "ms"}; d1's own host code (prompts, packing, pointer
// reads, calibration) stays the client's.
// `listening` runs once the model is loaded, before the port is taken; `server` is set while it listens.
inline int serve(const std::string& path, bool w8a8, const std::string& host, int port,
                 const std::function<void()>& listening, httplib::Server*& server) {
  l0::Context ctx(0);
  runtime::lfm3::Pass pass(ctx, path, w8a8);
  std::mutex one_pass;
  httplib::Server svr;
  svr.Get("/health", [](const httplib::Request&, httplib::Response& r) {
    r.set_content(R"({"status":"ok"})", "application/json");
  });
  svr.Post("/v1/d1/slots", [&](const httplib::Request& req, httplib::Response& r) {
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
      r.status = 400;
      r.set_content(nlohmann::json{{"error", {{"message", e.what()}, {"type", "invalid_request_error"}}}}.dump(),
                    "application/json");
    }
  });
  listening();
  std::print(stderr, "{} on {}: http://{}:{}/v1/d1/slots (one pass a request, {}, {:.2f} GB of weights)\n",
             pass.desc().name, ctx.name(), host, port, w8a8 ? "W8A8" : "bf16", pass.weight_bytes() / 1e9);
  server = &svr;
  const bool ok = svr.listen(host, port);
  server = nullptr;
  if (!ok) throw std::runtime_error("failed to bind http://" + host + ":" + std::to_string(port));
  return 0;
}

}  // namespace cli::d1
