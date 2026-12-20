// b70-serve's --api-key (server/api_key.h), over HTTP on a mock engine:
//   - with a key, a request that sends another one gets 401 on every API route (OpenAI's invalid_api_key, the Messages
//     API's authentication_error on /v1/messages and count_tokens), one that sends the key (Bearer; x-api-key on the
//     Messages routes) or none is served, and /health, /ready and /metrics answer whatever the request sends;
//   - the same on the LoadingListener and on a listener with d1's routes (d1_serve.h installs the same check);
//   - without a key, a request with any Authorization is served;
//   - the key's setting: the flag, else B70_API_KEY, the flag winning; an empty flag refused.
// Host only.
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "check.h"
#include "server/api_key.h"
#include "server/mock.h"
#include "server/server.h"

namespace {

using json = nlohmann::json;

constexpr const char* kKey = "sk-b70-test-key";

const json kMessages = json::array({{{"role", "user"}, {"content", "What is the capital of France?"}}});

struct Fixture {
  explicit Fixture(const std::string& key) {
    engine.script = tok.encode("Paris is <|im_end|>");
    options.host = "127.0.0.1";
    options.port = 0;
    options.served_model = "mock-model";
    options.eos_ids = {248046};
    options.metrics = true;
    options.api_key = key;
    server = std::make_unique<server::Server>(server::Deps{tok, tmpl, engine}, options);
    CHECK(server->start());
  }
  ~Fixture() { server->stop(); }

  MockTok tok;
  MockTemplate tmpl;
  MockEngine engine;
  server::Options options;
  std::unique_ptr<server::Server> server;
};

struct Route {
  std::string method, path;
  json body;   // POST only
  bool messages = false;
};

std::vector<Route> api_routes() {
  const json chat = {{"model", "mock-model"}, {"messages", kMessages}, {"max_tokens", 4}};
  return {{"POST", "/v1/chat/completions", chat},
          {"POST", "/v1/completions", {{"model", "mock-model"}, {"prompt", "Paris is"}, {"max_tokens", 4}}},
          {"POST", "/v1/messages", chat, true},
          {"POST", "/v1/messages/count_tokens", {{"model", "mock-model"}, {"messages", kMessages}}, true},
          {"GET", "/v1/models", nullptr},
          {"GET", "/v1/models/mock-model", nullptr},
          {"POST", "/tokenize", {{"prompt", "Paris"}}},
          {"POST", "/detokenize", {{"tokens", json::array()}}},
          {"GET", "/v1/status", nullptr}};
}

httplib::Result send(int port, const Route& r, const httplib::Headers& headers) {
  httplib::Client c("127.0.0.1", port);
  c.set_read_timeout(30, 0);
  return r.method == "GET" ? c.Get(r.path, headers) : c.Post(r.path, headers, r.body.dump(), "application/json");
}

// A 401 in the route's error shape.
void check_refused(const httplib::Result& res, bool messages) {
  CHECK(res);
  CHECK_EQ(res->status, 401);
  const json body = json::parse(res->body);
  if (messages) {
    CHECK_EQ(body.at("type"), json("error"));
    CHECK_EQ(body.at("error").at("type"), json("authentication_error"));
  } else {
    CHECK_EQ(body.at("error").at("code"), json("invalid_api_key"));
    CHECK_EQ(body.at("error").at("type"), json("invalid_request_error"));
  }
  CHECK(res->body.find(kKey) == std::string::npos);
}

void check_served(const httplib::Result& res, int status = 200) {
  CHECK(res);
  CHECK_EQ(res->status, status);
}

const httplib::Headers kNone;
const httplib::Headers kRight = {{"Authorization", std::string("Bearer ") + kKey}};
const httplib::Headers kRightLower = {{"Authorization", std::string("bearer ") + kKey}};
const httplib::Headers kWrong = {{"Authorization", "Bearer sk-wrong"}};
const httplib::Headers kWrongPrefix = {{"Authorization", std::string("Bearer ") + kKey + "x"}};
const httplib::Headers kWrongScheme = {{"Authorization", std::string("Basic ") + kKey}};
const httplib::Headers kXRight = {{"x-api-key", kKey}};
const httplib::Headers kXWrong = {{"x-api-key", "sk-wrong"}};
const httplib::Headers kXRightBearerWrong = {{"x-api-key", kKey}, {"Authorization", "Bearer sk-wrong"}};

void case_server_with_key() {
  Fixture f(kKey);
  const int port = f.server->bound_port();
  for (const Route& r : api_routes()) {
    for (const httplib::Headers* h : {&kWrong, &kWrongPrefix, &kWrongScheme}) check_refused(send(port, r, *h), r.messages);
    for (const httplib::Headers* h : {&kNone, &kRight, &kRightLower}) check_served(send(port, r, *h));
    if (r.messages) {
      check_refused(send(port, r, kXWrong), true);
      check_served(send(port, r, kXRight));
      check_served(send(port, r, kXRightBearerWrong));
    } else {   // x-api-key is the Messages API's header: elsewhere it is not read
      check_served(send(port, r, kXWrong));
    }
  }
  for (const char* path : {"/health", "/ready", "/metrics"})
    for (const httplib::Headers* h : {&kWrong, &kNone, &kRight}) check_served(send(port, {"GET", path, nullptr}, *h));
}

void case_server_without_key() {
  Fixture f("");
  const int port = f.server->bound_port();
  for (const Route& r : api_routes())
    for (const httplib::Headers* h : {&kWrong, &kWrongScheme, &kXWrong, &kNone}) check_served(send(port, r, *h));
}

void case_loading_listener() {
  server::Options o;
  o.host = "127.0.0.1";
  o.api_key = kKey;
  {   // a free port: one a Server bound and let go
    Fixture other("");
    o.port = other.server->bound_port();
  }
  server::LoadingListener loading(o);
  CHECK(loading.start());
  check_refused(send(o.port, {"POST", "/v1/chat/completions", json::object()}, kWrong), false);
  check_refused(send(o.port, {"POST", "/v1/messages", json::object()}, kXWrong), true);
  check_served(send(o.port, {"POST", "/v1/chat/completions", json::object()}, kNone), 503);
  check_served(send(o.port, {"POST", "/v1/chat/completions", json::object()}, kRight), 503);
  for (const char* path : {"/health", "/ready"}) check_served(send(o.port, {"GET", path, nullptr}, kWrong), 503);
  loading.stop();
}

// d1_serve.h's listener: its routes behind the same check (the model itself needs a card).
void case_d1_routes() {
  httplib::Server svr;
  server::require_api_key(svr, kKey);
  for (const char* path : {"/v1/decisions", "/v1/systemone", "/v1/d1/slots"})
    svr.Post(path, [](const httplib::Request&, httplib::Response& r) { r.set_content("{}", "application/json"); });
  for (const char* path : {"/health", "/ready", "/metrics"})
    svr.Get(path, [](const httplib::Request&, httplib::Response& r) { r.set_content("{}", "application/json"); });
  const int port = svr.bind_to_any_port("127.0.0.1");
  CHECK(port > 0);
  std::thread t([&] { svr.listen_after_bind(); });
  svr.wait_until_ready();
  for (const char* path : {"/v1/decisions", "/v1/systemone", "/v1/d1/slots"}) {
    const Route r{"POST", path, json::object()};
    check_refused(send(port, r, kWrong), false);
    check_served(send(port, r, kRight));
    check_served(send(port, r, kNone));
  }
  for (const char* path : {"/health", "/ready", "/metrics"}) check_served(send(port, {"GET", path, nullptr}, kWrong));
  svr.stop();
  t.join();
}

void case_setting() {
  CHECK_EQ(server::api_key_setting(std::nullopt, nullptr), std::string());
  CHECK_EQ(server::api_key_setting(std::nullopt, ""), std::string());
  CHECK_EQ(server::api_key_setting(std::nullopt, "from-env"), std::string("from-env"));
  CHECK_EQ(server::api_key_setting(std::string("from-flag"), "from-env"), std::string("from-flag"));
  CHECK_EQ(server::api_key_setting(std::string("from-flag"), nullptr), std::string("from-flag"));
  // as b70-serve reads it
  setenv("B70_API_KEY", "env-key", 1);
  CHECK_EQ(server::api_key_setting(std::nullopt, std::getenv("B70_API_KEY")), std::string("env-key"));
  CHECK_EQ(server::api_key_setting(std::string("flag-key"), std::getenv("B70_API_KEY")), std::string("flag-key"));
  unsetenv("B70_API_KEY");
  bool refused = false;
  try {
    (void)server::api_key_setting(std::string(), "from-env");
  } catch (const std::runtime_error& e) {
    refused = std::string(e.what()).find("--api-key needs a key") != std::string::npos;
  }
  CHECK(refused);
}

}  // namespace

int main() {
  case_setting();
  case_server_with_key();
  case_server_without_key();
  case_loading_listener();
  case_d1_routes();
  std::printf("api_key_server_test OK: 5 cases\n");
  return 0;
}
