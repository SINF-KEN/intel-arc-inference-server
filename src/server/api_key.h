#pragma once
// b70-serve's --api-key (or B70_API_KEY): a request that sends a key must send this one. A request to any route but
// GET /health, /ready and /metrics (the probes and scrapers) that carries `Authorization` with another value than
// "Bearer <key>" gets 401: OpenAI's error with code invalid_api_key, or on /v1/messages and its count_tokens the
// Messages API's authentication_error. Those two routes also take the key as `x-api-key: <key>`, as Anthropic clients
// send it; there either header holding the key is enough. A request that sends neither header is served. Keys are
// compared through their sha256, in time that does not depend on where they differ; nothing here prints a key.
#include <optional>
#include <string>

namespace httplib {
class Server;
}

namespace server {

// The key the server checks: the flag's value when given (an empty one is refused), else B70_API_KEY's (`env`) when
// set and not empty, else "" (no check).
std::string api_key_setting(const std::optional<std::string>& flag, const char* env);

// Puts the check in front of every route of `svr` (its pre-routing handler); an empty `key` leaves `svr` as it was.
void require_api_key(httplib::Server& svr, const std::string& key);

}  // namespace server
