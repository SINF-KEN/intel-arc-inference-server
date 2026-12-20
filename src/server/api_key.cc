#include "server/api_key.h"

#include <array>
#include <cctype>
#include <cstdint>
#include <optional>
#include <stdexcept>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "server/anthropic.h"
#include "server/sha256.h"

namespace server {

namespace {

using Digest = std::array<uint8_t, 32>;

Digest digest(const std::string& s) { return sha256(s.data(), s.size()); }

// Every byte compared whatever the first difference, over digests of one length: the time says nothing of the key.
bool same(const Digest& a, const Digest& b) {
  uint8_t diff = 0;
  for (size_t i = 0; i < a.size(); ++i) diff |= a[i] ^ b[i];
  return diff == 0;
}

// The token of "Bearer <token>" (the scheme in any case, as RFC 9110 has it); nullopt for any other value.
std::optional<std::string> bearer(const std::string& value) {
  if (value.size() < 7 || value[6] != ' ') return std::nullopt;
  for (size_t i = 0; i < 6; ++i)
    if (std::tolower(static_cast<unsigned char>(value[i])) != "bearer"[i]) return std::nullopt;
  return value.substr(7);
}

}  // namespace

std::string api_key_setting(const std::optional<std::string>& flag, const char* env) {
  if (flag) {
    if (flag->empty()) throw std::runtime_error("--api-key needs a key: give --api-key KEY, or drop the flag");
    return *flag;
  }
  return env != nullptr ? env : "";
}

void require_api_key(httplib::Server& svr, const std::string& key) {
  if (key.empty()) return;
  svr.set_pre_routing_handler([want = digest(key)](const httplib::Request& request, httplib::Response& response) {
    using Result = httplib::Server::HandlerResponse;
    if (request.path == "/health" || request.path == "/ready" || request.path == "/metrics") return Result::Unhandled;
    const bool messages = request.path == "/v1/messages" || request.path == "/v1/messages/count_tokens";
    bool sent = false, matched = false;
    if (request.has_header("Authorization")) {
      sent = true;
      const std::optional<std::string> token = bearer(request.get_header_value("Authorization"));
      matched = token && same(digest(*token), want);
    }
    if (messages && request.has_header("x-api-key")) {
      sent = true;
      matched = same(digest(request.get_header_value("x-api-key")), want) || matched;
    }
    if (!sent || matched) return Result::Unhandled;
    response.status = 401;
    response.set_header("WWW-Authenticate", "Bearer");
    if (messages) {
      response.set_content(messages_error_body(401, "invalid x-api-key"), "application/json");
    } else {
      const nlohmann::ordered_json body{{"error", {{"message", "Incorrect API key provided."},
                                                   {"type", "invalid_request_error"},
                                                   {"param", nullptr},
                                                   {"code", "invalid_api_key"}}}};
      response.set_content(body.dump(), "application/json");
    }
    return Result::Handled;
  });
}

}  // namespace server
