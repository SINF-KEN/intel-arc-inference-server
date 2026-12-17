// host only: chat requests with images through the server (server/images.h), over HTTP on mock engines that write
// what an image's rows and the positions make them write (tests/server/mock.h media_value) and a fake vision side.
// Pinned:
//
//   1. the serial server: a conversation with an image answers alike with the prefix cache on and off; the next turn
//      restores past the unchanged image, a turn with another image in its place restores no further than the
//      image's start and answers otherwise, two images in one turn; a text request after them answers as a server
//      that never saw an image (the engine's media cleared);
//   2. the same on a server of several requests (server::Scheduler over MockBatchEngine), the cache on and off;
//   3. /tokenize gives the prompt with each image's pad expanded, from the images' headers (nothing decoded, no tower);
//   4. refusals: image parts on a server with no vision side, and an image the vision side refuses (named, 400) at its
//      header, before any image of the request is decoded;
//   5. Inkling 2 Mini's format (its chat template writes `<|content_image|><|unused_200054|><|end_message|>` an image
//      part, one pad the server expands, positions the token index): 1 and 2 again over a template that writes it,
//      the engine's media holding rows and no positions, /tokenize's expansion, an image part whose text holds the
//      image token itself refused;
//   6. a request whose images' tokens (from their headers) take it past the context is refused (400) with none of them
//      decoded: the serial server, the scheduler and /tokenize;
//   7. the Qwen family's format (a chat template that writes the pad): an image part whose text holds the image token
//      itself refused (400), as on Inkling's;
//   8. a refusal whose text is not valid UTF-8 is a 400 with a JSON body, and the serial server serves the next
//      request (its turn was given back);
//   9. a server of several requests: an image request on a slot, then POST /v1/control/reset or reconfigure, then a
//      text request on that slot - the engine's images cleared (set_media(null)) and the answer a fresh server's;
//  10. two one-token images whose digests differ only in the last byte: neither restores the other's KV, from RAM or
//      from the disk tier after a restart, while each restores past itself;
//  11. --limit-mm-per-prompt: a request of more images is refused (400) before any header is read;
//  12. a server of several requests (queue depth 0): one image request's tower run holds the tower while a second
//      one's image is decoded; with both holding their places in the queue a third image request is refused (503)
//      before its image is decoded; both then answer;
//  13. a client that hangs up while its first image is in the tower: its second image is not decoded, and the serial
//      server serves the next request;
//  14. the image's own faults (refused by its decode, a decode that cannot allocate) are 400s and a tower failure is a
//      500 with an error body, on the serial server and the scheduler, each serving the next request.
//
// usage: images_server_test
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "check.h"
#include "server/mock.h"
#include "server/prefix_cache.h"
#include "server/server.h"
#include "server/sha256.h"

namespace {

using json = nlohmann::json;

constexpr uint32_t kPad = 248056, kStart = 248053, kEnd = 248054;
// <|unused_200054|>, <|content_image|>, <|end_message|>
constexpr uint32_t kInkPad = 200054, kInkImage = 200005, kInkEnd = 200010;

struct MallocAlloc : server::HostAlloc {
  void* alloc(size_t n) override { return std::malloc(n); }
  void free(void* p, size_t) override { std::free(p); }
};

// the Qwen4 format's pieces on the mock tokenizer: an image's markers and pad as their ids
struct PiecesTok : MockTok {
  std::vector<uint32_t> encode_pieces(const std::vector<server::PromptPiece>& pieces, bool) override {
    std::vector<uint32_t> out;
    for (const server::PromptPiece& p : pieces) {
      if (p.special && p.text == "<|vision_start|><|image_pad|><|vision_end|>") {
        out.insert(out.end(), {kStart, kPad, kEnd});
        continue;
      }
      const std::vector<uint32_t> ids = encode(p.text);
      out.insert(out.end(), ids.begin(), ids.end());
    }
    return out;
  }
};

// "data:image/png;base64,<name>": a 4 x 4 patch grid (4 tokens), 4 x 6 for names starting "wide" (6 tokens), 32 x 32
// for names starting "huge" (256 tokens), 2 x 2 for names "dot<c>" (one token, the digest sha256("dot") with its last
// byte c); otherwise the digest from the name, and every feature value from the whole digest. A URL that is no data URL
// is refused at its header with its first 24 bytes quoted (which may end inside a character), and so is a name
// starting "bad"; one starting "late bad" is refused by its decode, "oom" by a decode that cannot allocate, and "fault"
// fails in the tower (a device fault). Each step is counted; while `hold` is set a tower run of a name starting "hold"
// waits (`holding` counts the runs waiting).
struct FakeVision : server::VisionIface {
  explicit FakeVision(uint32_t pad = kPad) : pad(pad) {}
  const uint32_t pad;
  std::atomic<int> headers{0}, decodes{0}, runs{0};
  std::mutex mu;
  std::condition_variable cv;
  bool hold = false;   // mu
  int holding = 0;     // mu
  uint32_t pad_id() const override { return pad; }
  uint32_t merge() const override { return 2; }
  // `done`, under mu, once it holds (false after 10 s)
  bool until(const std::function<bool()>& done) {
    std::unique_lock<std::mutex> lock(mu);
    return cv.wait_for(lock, std::chrono::seconds(10), done);
  }
  void open() {
    {
      const std::lock_guard<std::mutex> lock(mu);
      hold = false;
    }
    cv.notify_all();
  }

 protected:
  static std::string name_of(const std::string& url) {
    const std::string prefix = "data:image/png;base64,";
    if (!url.starts_with(prefix)) throw std::invalid_argument("not a data URL: " + url.substr(0, 24));
    return url.substr(prefix.size());
  }
  static Image grid(const std::string& name) {
    Image im;
    const bool dot = name.size() == 4 && name.starts_with("dot");
    im.grid_t = 1;
    im.grid_h = name.starts_with("huge") ? 32 : dot ? 2 : 4;
    im.grid_w = name.starts_with("huge") ? 32 : name.starts_with("wide") ? 6 : dot ? 2 : 4;
    im.digest = dot ? server::sha256("dot", 3) : server::sha256(name.data(), name.size());
    if (dot) im.digest[31] = uint8_t(name[3]);
    return im;
  }
  Header header(const std::string& url) override {
    ++headers;
    const std::string name = name_of(url);
    if (name.starts_with("bad")) throw std::invalid_argument("cannot decode '" + name + "'");
    const Image im = grid(name);
    return {im.grid_h * im.grid_w / 4, uint64_t(im.grid_h) * im.grid_w * 256};
  }
  Decoded decode(const std::string& url) override {
    const std::string name = name_of(url);
    {
      const std::lock_guard<std::mutex> lock(mu);
      ++decodes;
    }
    cv.notify_all();
    if (name.starts_with("late bad")) throw std::invalid_argument("cannot decode '" + name + "'");
    if (name.starts_with("oom")) throw std::bad_alloc();
    return {grid(name), std::vector<uint16_t>(name.begin(), name.end())};   // the run reads the name back
  }
  std::vector<uint16_t> run(const Decoded& d) override {
    const std::string name(d.patches.begin(), d.patches.end());
    ++runs;
    if (name.starts_with("hold")) {
      std::unique_lock<std::mutex> lock(mu);
      ++holding;
      cv.notify_all();
      cv.wait(lock, [&] { return !hold; });
      --holding;
    }
    if (name.starts_with("fault")) throw std::runtime_error("vision tower: the device was lost");
    uint16_t seed = 0;
    for (const uint8_t b : d.image.digest) seed = uint16_t(seed * 31 + b);
    std::vector<uint16_t> f(size_t(d.image.grid_h) * d.image.grid_w / 4 * kMockHidden);
    for (size_t i = 0; i < f.size(); ++i) f[i] = uint16_t(seed + d.image.digest[i % 32] * 131 + i);
    return f;
  }
};

// Inkling's chat template as the server meets it (render_with_kwargs): every content part its own message under the
// role's token, an image part `<|content_image|><|unused_200054|><|end_message|>`; and the Qwen family's (render): the
// parts in order after the role, an image part `<|vision_start|><|image_pad|><|vision_end|>` (spaced, for the mock
// tokenizer)
struct ChatTemplates : MockTemplate {
  std::string render(const nlohmann::ordered_json& messages, const nlohmann::ordered_json&, bool) override {
    std::string out;
    for (const auto& m : messages) {
      out += m.at("role").get<std::string>() + ":";
      const auto& c = m.at("content");
      if (c.is_string()) out += " " + c.get<std::string>();
      else
        for (const auto& p : c)
          out += p.at("type") == "image_url" ? " <|vision_start|> <|image_pad|> <|vision_end|>"
                                             : " " + p.at("text").get<std::string>();
      out += "\n";
    }
    return out + "assistant: ";
  }
  std::string render_with_kwargs(const nlohmann::ordered_json& messages, const nlohmann::ordered_json&, bool,
                                 const nlohmann::json&) override {
    std::string out = "<|message_system|> <|content_text|> effort <|end_message|>\n";
    for (const auto& m : messages) {
      const std::string who = m.at("role").get<std::string>();
      const std::string role = "<|message_" + (who == "assistant" ? std::string("model") : who) + "|>";
      const auto& c = m.at("content");
      if (c.is_string()) out += role + " <|content_text|> " + c.get<std::string>() + " <|end_message|>\n";
      else
        for (const auto& p : c)
          out += p.at("type") == "image_url"
                     ? role + " <|content_image|> <|unused_200054|> <|end_message|>\n"
                     : role + " <|content_text|> " + p.at("text").get<std::string>() + " <|end_message|>\n";
    }
    return out;
  }
};

struct Reply {
  int status = 0;
  std::string error;
  uint32_t cached = 0, prompt_tokens = 0;
  std::vector<uint32_t> prompt_ids, out_ids;
};

struct Fixture {
  // cache_bytes 0: the cache off. `batch`: a server of several requests over it.
  // `format`: Qwen4's, Inkling's over its template and image token, or the Qwen family's over its template.
  // `tweak`: what a test sets on the options besides.
  explicit Fixture(size_t cache_bytes, bool vision = true, server::BatchEngineIface* batch = nullptr,
                   server::ChatFormat format = server::ChatFormat::qwen4(),
                   const std::function<void(server::Options&)>& tweak = {}) {
    const bool inkling = format.kind == server::ChatFormat::Kind::Inkling;
    tok.index["<|unused_200054|>"] = kInkPad;
    tok.index["<|content_image|>"] = kInkImage;
    tok.index["<|end_message|>"] = kInkEnd;
    for (int i = 0; i < 24; ++i) engine.words.push_back(tok.id_of("w" + std::to_string(i)));
    options.host = "127.0.0.1";
    options.port = 0;
    options.served_model = "mock-model";
    options.eos_ids = {248046};
    options.chat_format = format;
    options.prefix_cache_bytes = cache_bytes;
    options.prefix_alloc = &alloc;
    options.prefix_split_last = true;
    // the control routes switch only the server's own settings (spec-fixed-k on a server of several requests)
    options.reconfigure = [](const nlohmann::json&, server::Options&) { return server::Reconfigured{}; };
    if (vision) options.vision = fake = std::make_shared<FakeVision>(inkling ? kInkPad : kPad);
    if (tweak) tweak(options);
    server = std::make_unique<server::Server>(server::Deps{tok, tmpl, engine}, options, batch);
    CHECK(server->start());
  }
  ~Fixture() { server->stop(); }

  Reply post(const std::string& route, const json& body) {
    httplib::Client client("127.0.0.1", server->bound_port());
    client.set_read_timeout(30);   // a server that stops answering fails the test instead of hanging it
    const auto response = client.Post(route, body.dump(), "application/json");
    CHECK(response);
    Reply r;
    r.status = response->status;
    const json j = json::parse(response->body);
    if (r.status != 200) {
      r.error = j.at("error").at("message").get<std::string>();
    } else if (route.starts_with("/v1/control/")) {
    } else if (route == "/tokenize") {
      r.prompt_ids = j.at("tokens").get<std::vector<uint32_t>>();
    } else {
      r.cached = j.at("usage").at("prompt_tokens_details").at("cached_tokens").get<uint32_t>();
      r.prompt_tokens = j.at("usage").at("prompt_tokens").get<uint32_t>();
      r.prompt_ids = j.at("prompt_token_ids").get<std::vector<uint32_t>>();
      r.out_ids = j.at("choices").at(0).at("token_ids").get<std::vector<uint32_t>>();
    }
    return r;
  }
  Reply tokenize(const json& messages) {   // rendered as chat() renders them
    return post("/tokenize", {{"messages", messages}, {"chat_template_kwargs", {{"enable_thinking", false}}}});
  }
  Reply chat(const json& messages, uint32_t max_tokens = 8) {
    return post("/v1/chat/completions", {{"model", "mock-model"}, {"messages", messages}, {"max_tokens", max_tokens},
                                         {"return_token_ids", true},
                                         {"chat_template_kwargs", {{"enable_thinking", false}}}});
  }

  PiecesTok tok;
  ChatTemplates tmpl;
  StateMockEngine engine;
  MallocAlloc alloc;
  server::Options options;
  std::shared_ptr<FakeVision> fake;
  std::unique_ptr<server::Server> server;
};

json image(const std::string& name) {
  return {{"type", "image_url"}, {"image_url", {{"url", "data:image/png;base64," + name}}}};
}
json text(const std::string& t) { return {{"type", "text"}, {"text", t}}; }
json turn(const std::string& role, const json& content) { return {{"role", role}, {"content", content}}; }

// the index of the first pad and one past the last
std::array<size_t, 2> pads(const std::vector<uint32_t>& ids, uint32_t pad = kPad) {
  size_t first = ids.size(), last = 0;
  for (size_t i = 0; i < ids.size(); ++i)
    if (ids[i] == pad) {
      first = std::min(first, i);
      last = i + 1;
    }
  return {first, last};
}

// The same conversation on servers with the cache on and off (and a fresh server for the text request after the
// images); each pair must answer alike.
void conversation(Fixture& on, Fixture& off, Fixture& fresh, const char* what, uint32_t pad = kPad) {
  const auto both = [&](const json& messages) {
    const Reply a = on.chat(messages), b = off.chat(messages);
    CHECK_EQ(a.status, 200);
    CHECK_EQ(b.status, 200);
    CHECK(a.prompt_ids == b.prompt_ids);
    CHECK(a.out_ids == b.out_ids);
    CHECK_EQ(b.cached, 0u);
    return a;
  };
  const json system = turn("system", "you look at pictures and say what is in them in a few words please");
  json conv = json::array({system, turn("user", json::array({text("look at this"), image("cat"), text("what is it")}))});
  const Reply r1 = both(conv);
  const auto [b1, e1] = pads(r1.prompt_ids, pad);
  CHECK_EQ(e1 - b1, size_t(4));
  if (pad == kInkPad && on.engine.media) {   // serial: Inkling's media is rows at the pads, no positions
    const runtime::PromptMedia& m = *on.engine.media;
    CHECK(m.pos.empty() && m.shift == 0 && m.rows.size() == 1 && m.rows[0].at == b1);
    CHECK_EQ(m.rows[0].bf16.size(), size_t(4) * kMockHidden);
  }
  CHECK_EQ(r1.prompt_tokens, uint32_t(r1.prompt_ids.size()));

  // the next turn restores past the unchanged image
  json conv2 = conv;
  conv2.push_back(turn("assistant", on.tok.decode(r1.out_ids)));
  conv2.push_back(turn("user", "and its colour"));
  const Reply r2 = both(conv2);
  CHECK(r2.cached >= e1);

  // another image in its place: no restore past the image's start, another answer
  json conv3 = json::array({system, turn("user", json::array({text("look at this"), image("dog"), text("what is it")}))});
  const Reply r3 = both(conv3);
  CHECK(r3.cached <= b1);
  CHECK(r3.out_ids != r1.out_ids);

  // two images, one wide
  json conv4 = json::array(
      {system, turn("user", json::array({image("cat"), text("and"), image("wide sunset"), text("which is older")}))});
  const Reply r4 = both(conv4);
  size_t n = 0;
  for (uint32_t id : r4.prompt_ids) n += id == pad;
  CHECK_EQ(n, size_t(4 + 6));

  // a text request after them answers as a server that never saw an image
  const json conv5 = json::array({system, turn("user", "look at this and what is it")});
  const Reply r5 = both(conv5), f5 = fresh.chat(conv5);
  CHECK(r5.out_ids == f5.out_ids);
  std::printf("%s: image turns alike with the cache on and off (restores %u past the image, %u before another), a "
              "text turn after them as on a fresh server\n",
              what, r2.cached, r3.cached);
}

}  // namespace

int main() {
  {   // 1: the serial server
    Fixture on(size_t(1) << 20), off(0), fresh(0);
    conversation(on, off, fresh, "serial");
    CHECK(on.engine.media_sets > 0);
    CHECK(on.engine.media == nullptr);   // the text request's set_media(null)
  }
  {   // 5: Inkling's format, serial and several requests
    const server::ChatFormat ink = server::ChatFormat::inkling();
    Fixture on(size_t(1) << 20, true, nullptr, ink), off(0, true, nullptr, ink), fresh(0, true, nullptr, ink);
    conversation(on, off, fresh, "inkling serial", kInkPad);
    CHECK(on.engine.media_sets > 0);
    CHECK(on.engine.media == nullptr);
    MockBatchEngine b_on(2), b_off(2), b_fresh(2);
    Fixture bon(size_t(1) << 20, true, &b_on, ink), boff(0, true, &b_off, ink), bfresh(0, true, &b_fresh, ink);
    for (MockBatchEngine* b : {&b_on, &b_off, &b_fresh}) b->words = bon.engine.words;
    conversation(bon, boff, bfresh, "inkling scheduler", kInkPad);
    const json conv = json::array({turn("user", json::array({text("see"), image("wide view")}))});
    const Reply t = on.post("/tokenize", {{"messages", conv}});
    CHECK_EQ(t.status, 200);
    const auto [b, e] = pads(t.prompt_ids, kInkPad);
    CHECK_EQ(e - b, size_t(6));
    CHECK_EQ(t.prompt_ids[b - 1], kInkImage);
    CHECK_EQ(t.prompt_ids[e], kInkEnd);
    // the image token typed into a text part is no image: refused, not expanded
    const Reply typed = on.chat(
        json::array({turn("user", json::array({text("hello <|unused_200054|> there"), image("cat")}))}));
    CHECK_EQ(typed.status, 400);
    CHECK(typed.error.find("image pads for 1 images") != std::string::npos);
    std::printf("inkling: tokenize expands an image's pad (%zu), a typed image token is refused: %s\n", e - b,
                typed.error.c_str());
  }
  {   // 2: a server of several requests
    MockBatchEngine b_on(2), b_off(2), b_fresh(2);
    Fixture on(size_t(1) << 20, true, &b_on), off(0, true, &b_off), fresh(0, true, &b_fresh);
    for (MockBatchEngine* b : {&b_on, &b_off, &b_fresh}) b->words = on.engine.words;
    conversation(on, off, fresh, "scheduler");
  }
  {   // 3, 4
    Fixture f(0), blind(0, /*vision=*/false);
    const json conv = json::array({turn("user", json::array({text("see"), image("wide view")}))});
    const Reply t = f.post("/tokenize", {{"messages", conv}});
    CHECK_EQ(t.status, 200);
    const auto [b, e] = pads(t.prompt_ids);
    CHECK_EQ(e - b, size_t(6));
    CHECK_EQ(t.prompt_ids[b - 1], kStart);
    CHECK_EQ(t.prompt_ids[e], kEnd);
    CHECK(f.fake->headers == 1 && f.fake->decodes == 0 && f.fake->runs == 0);   // from the header alone

    const Reply no = blind.chat(conv);
    CHECK_EQ(no.status, 400);
    CHECK(no.error.find("image parts are refused") != std::string::npos);
    const int decodes = f.fake->decodes;
    const Reply bad = f.chat(json::array({turn("user", json::array({image("cat"), image("bad one")}))}));
    CHECK_EQ(bad.status, 400);
    CHECK(bad.error.find("image 2 of 2: cannot decode 'bad one'") != std::string::npos);
    CHECK_EQ(f.fake->decodes.load(), decodes);   // refused at its header: the image before it was not decoded either
    std::printf("tokenize expands an image's pad; refused without a vision side and for an image it refuses: %s\n",
                bad.error.c_str());
  }
  {   // 6: more images than the context (1024) holds: six of 256 tokens refused from their headers, none decoded
    MockBatchEngine b(2);
    Fixture serial(0), batched(0, true, &b);
    b.words = serial.engine.words;
    json parts = json::array({text("see")});
    for (int i = 0; i < 6; ++i) parts.push_back(image("huge " + std::to_string(i)));
    const json conv = json::array({turn("user", parts)});
    const auto over = [&](Fixture& f, const std::string& route, const char* what) {
      const int headers = f.fake->headers, decodes = f.fake->decodes;
      const Reply r = route == "/tokenize" ? f.post(route, {{"messages", conv}}) : f.chat(conv);
      CHECK_EQ(r.status, 400);
      CHECK(r.error.find(" tokens with its 6 images; max_model_len is 1024") != std::string::npos);
      CHECK_EQ(f.fake->headers - headers, 6);
      CHECK_EQ(f.fake->decodes.load(), decodes);
      std::printf("%s: %s (%d headers read, none decoded)\n", what, r.error.c_str(), f.fake->headers - headers);
    };
    over(serial, "/v1/chat/completions", "serial");
    over(batched, "/v1/chat/completions", "scheduler");
    over(serial, "/tokenize", "tokenize");
  }
  {   // 7: the Qwen family's format: the image pad typed into a text part beside an image part is refused (400)
    Fixture q(0, true, nullptr, server::ChatFormat{server::ChatFormat::Kind::Qwen});
    q.tok.index["<|image_pad|>"] = kPad;
    const Reply typed =
        q.chat(json::array({turn("user", json::array({text("hello <|image_pad|> there"), image("cat")}))}));
    CHECK_EQ(typed.status, 400);
    CHECK(typed.error.find("image pads for 1 images: the image token is written by image parts only") !=
          std::string::npos);
    std::printf("qwen: a typed image token is refused: %s\n", typed.error.c_str());
  }
  {   // 8: a refusal whose text is not valid UTF-8 answers 400 with a JSON body, and the serial server serves on
    Fixture f(0);
    std::string url = "data:";
    for (int i = 0; i < 10; ++i) url += "\xc3\xa9";   // the 24-byte quote ends inside the tenth character
    const json part = {{"type", "image_url"}, {"image_url", {{"url", url}}}};
    const Reply r = f.chat(json::array({turn("user", json::array({part}))}));
    CHECK_EQ(r.status, 400);
    CHECK(r.error.find("not a data URL: data:") != std::string::npos);
    const Reply next = f.chat(json::array({turn("user", "look at this and what is it")}));
    CHECK_EQ(next.status, 200);
    std::printf("a refusal that is not valid UTF-8: 400 (%s), the next request served\n", r.error.c_str());
  }
  {   // 9: a slot's images do not outlive POST /v1/control/reset or /v1/control/reconfigure (the engine keeps them
      // across its reset_to_load): the next text request on the slot answers as on a fresh server
    MockBatchEngine b(2), b_fresh(2);
    Fixture f(0, true, &b), fresh(0, true, &b_fresh);
    b.words = b_fresh.words = f.engine.words;
    const json pic = json::array({turn("user", json::array({text("look at this"), image("cat"), text("what is it")}))});
    const json words = json::array({turn("user", "look at this and what is it")});
    const Reply want = fresh.chat(words);
    CHECK_EQ(want.status, 200);
    CHECK(f.chat(words).out_ids == want.out_ids);   // (the mock tokenizer numbers words as it first sees them)
    for (const auto& [route, body] : {std::pair<std::string, json>{"/v1/control/reset", json::object()},
                                      {"/v1/control/reconfigure", {{"spec-fixed-k", true}}}}) {
      CHECK_EQ(f.chat(pic).status, 200);
      CHECK(b.slot[0].media != nullptr);   // the image request ran on slot 0
      CHECK_EQ(f.post(route, body).status, 200);
      const Reply r = f.chat(words);
      CHECK_EQ(r.status, 200);
      CHECK(b.slot[0].media == nullptr);   // set_media(null) before the text request
      CHECK(r.out_ids == want.out_ids);
      std::printf("%s: the next text request on the image's slot answers as on a fresh server\n", route.c_str());
    }
  }
  {   // 10: one-token images whose digests differ only in the last byte never restore each other's KV: in RAM, and
      // from the disk tier after a restart (each server numbers the words first in the same order: the mock tokenizer
      // numbers words as it first sees them)
    const json system = turn("system", "you look at pictures and say what is in them in a few words please");
    const auto conv = [&](const char* name) {
      return json::array({system, turn("user", json::array({text("look at this"), image(name), text("what is it")}))});
    };
    Fixture off(0);
    CHECK_EQ(off.chat(conv("dot1")).status, 200);
    const Reply want = off.chat(conv("dot2"));
    CHECK_EQ(want.status, 200);
    const size_t at = pads(want.prompt_ids)[0];
    CHECK_EQ(pads(want.prompt_ids)[1] - at, size_t(1));
    const auto apart = [&](const Reply& r, const char* where) {
      CHECK_EQ(r.status, 200);
      CHECK(r.cached <= at);
      CHECK(r.out_ids == want.out_ids);
      std::printf("%s: the other one-token image restores %u ids, its first token at %zu\n", where, r.cached, at);
    };
    {
      Fixture ram(size_t(1) << 20);
      CHECK_EQ(ram.chat(conv("dot1")).status, 200);
      apart(ram.chat(conv("dot2")), "RAM");
      CHECK(ram.chat(conv("dot1")).cached > at);   // the same image restores past itself
    }
    const std::string dir = (std::filesystem::temp_directory_path() /
                             ("images_server_test." + std::to_string(::getpid()))).string();
    std::filesystem::create_directories(dir);
    const auto disk = [&](server::Options& o) {
      o.prefix_disk.dir = dir;
      o.prefix_disk.cap_bytes = size_t(1) << 30;
      o.prefix_disk.model = "mock";
    };
    {
      Fixture first(size_t(1) << 20, true, nullptr, server::ChatFormat::qwen4(), disk);
      CHECK_EQ(first.chat(conv("dot1")).status, 200);
    }   // its entries written out as it stops
    {
      Fixture second(size_t(1) << 20, true, nullptr, server::ChatFormat::qwen4(), disk);
      CHECK_EQ(second.tokenize(conv("dot1")).status, 200);
      apart(second.chat(conv("dot2")), "disk");
    }
    {
      Fixture third(size_t(1) << 20, true, nullptr, server::ChatFormat::qwen4(), disk);
      CHECK_EQ(third.tokenize(conv("dot1")).status, 200);
      CHECK(third.chat(conv("dot1")).cached > at);   // the disk tier restores the same image past itself
    }
    std::filesystem::remove_all(dir);
  }
  {   // 11: --limit-mm-per-prompt
    Fixture f(0, true, nullptr, server::ChatFormat::qwen4(), [](server::Options& o) { o.image_limit = 2; });
    const Reply over =
        f.chat(json::array({turn("user", json::array({image("cat"), image("dog"), image("wide sunset")}))}));
    CHECK_EQ(over.status, 400);
    CHECK_EQ(over.error, "3 images in one request; this server takes at most 2 (--limit-mm-per-prompt)");
    CHECK(f.fake->headers == 0 && f.fake->decodes == 0);
    CHECK_EQ(f.chat(json::array({turn("user", json::array({image("cat"), image("dog")}))})).status, 200);
    std::printf("over the image limit: %s (nothing read)\n", over.error.c_str());
  }
  {   // 12: decodes beside a tower run, and the queue's places taken before any decode
    MockBatchEngine b(2);
    Fixture f(0, true, &b, server::ChatFormat::qwen4(), [](server::Options& o) { o.queue_depth = 0; });
    b.words = f.engine.words;
    FakeVision& v = *f.fake;
    const auto pic = [](const char* name) {
      return json::array({turn("user", json::array({text("see"), image(name)}))});
    };
    v.hold = true;
    Reply first, second;
    std::thread a([&] { first = f.chat(pic("hold one")); });
    CHECK(v.until([&] { return v.holding == 1; }));
    std::thread c([&] { second = f.chat(pic("free two")); });
    // the second image decoded while the first one's tower run holds the tower
    CHECK(v.until([&] { return v.decodes == 2 && v.holding == 1; }));
    const Reply busy = f.chat(pic("third"));
    CHECK_EQ(busy.status, 503);
    CHECK_EQ(v.decodes.load(), 2);   // refused before its image was decoded
    CHECK_EQ(v.headers.load(), 3);
    v.open();
    a.join();
    c.join();
    CHECK(first.status == 200 && second.status == 200);
    CHECK_EQ(f.chat(pic("third")).status, 200);   // the places were given back
    std::printf("an image decoded beside another's tower run; a full queue refused the third before decoding it: %s\n",
                busy.error.c_str());
  }
  {   // 13: a client that hangs up in its first image's tower run: the second image is not decoded
    Fixture f(0);
    FakeVision& v = *f.fake;
    v.hold = true;
    std::thread client([&] {   // gives up after 1 s and closes its connection
      const json two = json::array({turn("user", json::array({image("hold on"), image("next")}))});
      httplib::Client c("127.0.0.1", f.server->bound_port());
      c.set_read_timeout(1);
      CHECK(!c.Post("/v1/chat/completions", json{{"model", "mock-model"}, {"messages", two}}.dump(),
                    "application/json"));
    });
    CHECK(v.until([&] { return v.holding == 1; }));
    client.join();
    v.open();
    const Reply next = f.chat(json::array({turn("user", "look at this and what is it")}));
    CHECK_EQ(next.status, 200);
    CHECK(v.headers == 2 && v.decodes == 1 && v.runs == 1);
    std::printf("a client gone in its first image: the second was not decoded, the next request served\n");
  }
  {   // 14: the image's faults are 400s, the tower's a 500 with a body; the server serves on
    MockBatchEngine b(2);
    Fixture serial(0), batched(0, true, &b);
    b.words = serial.engine.words;
    for (Fixture* f : {&serial, &batched}) {
      const auto one = [&](const char* name) {
        return f->chat(json::array({turn("user", json::array({image(name)}))}));
      };
      const Reply late = one("late bad"), oom = one("oom"), fault = one("fault");
      CHECK_EQ(late.status, 400);
      CHECK_EQ(late.error, "image 1 of 1: cannot decode 'late bad'");
      CHECK_EQ(oom.status, 400);
      CHECK_EQ(oom.error, "image 1 of 1: the host memory it needs cannot be allocated");
      CHECK_EQ(fault.status, 500);
      CHECK_EQ(fault.error, "vision tower: the device was lost");
      CHECK_EQ(one("cat").status, 200);
      std::printf("%s: refused by its decode %d, out of memory %d, a tower fault %d (%s)\n",
                  f == &serial ? "serial" : "scheduler", late.status, oom.status, fault.status, fault.error.c_str());
    }
  }
  return 0;
}
