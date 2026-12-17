#include "server/server.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <format>
#include <mutex>
#include <optional>
#include <print>
#include <set>
#include <stdexcept>
#include <thread>
#include <utility>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "server/batch_engine.h"
#include "server/chat_qwen4.h"
#include "server/json_struct.h"
#include "server/loop_guard.h"
#include "server/lookup_in_dflash.h"
#include "server/metrics.h"
#include "server/prompt_lookup.h"
#include "server/scheduler.h"
#include "server/step_k.h"

namespace server {
namespace {

uint64_t unix_time() {
  return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::seconds>(
                                    std::chrono::system_clock::now().time_since_epoch())
                                    .count());
}

double steady_seconds() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// The disk tier's settings while the prefix cache is on and a directory was named; null otherwise.
const DiskConfig* disk_of(const Options& o) {
  return o.prefix_disk.dir.empty() || o.prefix_cache_bytes == 0 ? nullptr : &o.prefix_disk;
}

// The prefix cache `make` builds over `disk`. After a reset or reconfigure (`fall_back`) a disk tier that cannot start
// again (its directory removed or made unwritable meanwhile) leaves the cache in RAM alone rather than the server with
// none; `off` gets why, for the log and the route's answer. At startup the error stands, as b70-serve's refusal.
template <class Make>
auto over_disk(const DiskConfig* disk, bool fall_back, std::string& off, const Make& make) {
  off.clear();
  if (!fall_back || disk == nullptr) return make(disk);
  try {
    return make(disk);
  } catch (const std::exception& error) {
    off = std::format("the disk tier did not start again ({}); the prefix cache keeps to RAM until the next reset or "
                      "reconfigure", error.what());
  }
  std::print(stderr, "b70-serve: {}\n", off);
  return make(nullptr);
}

std::string request_id(bool chat, uint64_t sequence) {
  return std::string(chat ? "chatcmpl-" : "cmpl-") + std::to_string(sequence);
}

// the scheduler's queue is full (the serial server's 503).
struct Busy : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// The request was cancelled (its client hung up, or the server is stopping) before its prefill (the serial server's
// queue): nothing ran, nobody reads the reply.
struct ClientGone : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// The 400 of a request's image `k` (from 0) of `n` that the vision side refused: what is wrong with it - a property of
// the image (VisionIface's std::invalid_argument), or the host memory its size asks for (std::bad_alloc).
BadRequest image_refusal(size_t k, size_t n, const std::string& why) {
  return BadRequest("image " + std::to_string(k + 1) + " of " + std::to_string(n) + ": " + why);
}
constexpr const char* kNoImageMemory = "the host memory it needs cannot be allocated";

// A request the engine failed: the reply's error body, and the same reason on the server's log (the client may not
// print the body; the log would otherwise show nothing for it).
std::string server_error(const std::exception& error) {
  std::print(stderr, "request: failed: {}\n", error.what());
  std::fflush(stderr);
  return error_body(error.what(), "server_error");
}

// How often a request waiting for its deltas under the scheduler asks whether its client is still there (a hang-up
// during a long prefill writes nothing that could fail).
constexpr auto kClientPoll = std::chrono::milliseconds(200);

// Every route b70-serve answers - the Server's and, while the model loads, the LoadingListener's.
constexpr const char* kChatRoute = "/v1/chat/completions";
constexpr const char* kCompletionsRoute = "/v1/completions";
constexpr const char* kModelsRoute = "/v1/models";
constexpr const char* kModelRoute = R"(/v1/models/(.+))";   // one model by id (ids may hold a slash)
constexpr const char* kTokenizeRoute = "/tokenize";
constexpr const char* kDetokenizeRoute = "/detokenize";
constexpr const char* kHealthRoute = "/health";
constexpr const char* kVersionRoute = "/version";
constexpr const char* kReconfigureRoute = "/v1/control/reconfigure";
constexpr const char* kResetRoute = "/v1/control/reset";
constexpr const char* kMetricsRoute = "/metrics";   // --metrics only

// GET /version: the project's version (CMake's project(VERSION)), the same before and after the load.
void version_route(httplib::Server& svr) {
  svr.Get(kVersionRoute, [](const httplib::Request&, httplib::Response& response) {
    response.set_content(nlohmann::json{{"version", B70_VERSION}}.dump(), "application/json");
  });
}

// --prefill-chunk `rows` on a server of several requests over `b`: why it is refused, empty when it is not. The engine's
// planned width is its pass (pass_rows) or else the cut of a long prompt's first chunk (every engine's chunk cap); the
// width is a multiple of the pass's share (kPassRowAlign) up to it.
std::string prefill_chunk_refusal(uint32_t rows, BatchEngineIface& b) {
  uint32_t planned = b.pass_rows();
  if (planned == 0)
    for (uint32_t s = 0; s < b.slots(); ++s) planned = std::max(planned, b.prefill_cut(s, 0, 1u << 30));
  if (rows % kPassRowAlign != 0 || (planned != 0 && rows > planned))
    return "--prefill-chunk " + std::to_string(rows) + ": a multiple of " + std::to_string(kPassRowAlign) +
           (planned != 0 ? " up to the " + std::to_string(planned) + " rows the engine planned" : std::string());
  return {};
}

}  // namespace

struct LoadingListener::Impl {
  httplib::Server svr;
  std::thread thread;
  std::string host;
  int port = 0;
};

LoadingListener::LoadingListener(const Options& opts) : impl_(std::make_unique<Impl>()) {
  impl_->host = opts.host;
  impl_->port = opts.port;
  const auto loading = [](const httplib::Request&, httplib::Response& response) {
    response.status = 503;
    response.set_content(error_body("the model is still loading; GET /health answers 200 once it is ready",
                                    "server_error"),
                         "application/json");
  };
  impl_->svr.Post(kChatRoute, loading);
  impl_->svr.Post(kCompletionsRoute, loading);
  impl_->svr.Post(kTokenizeRoute, loading);
  impl_->svr.Post(kDetokenizeRoute, loading);
  impl_->svr.Post(kReconfigureRoute, loading);
  impl_->svr.Post(kResetRoute, loading);
  impl_->svr.Get(kModelsRoute, loading);
  impl_->svr.Get(kModelRoute, loading);
  impl_->svr.Get(kHealthRoute, [](const httplib::Request&, httplib::Response& response) {
    response.status = 503;
    response.set_content(R"({"status":"loading"})", "application/json");
  });
  version_route(impl_->svr);
}

LoadingListener::~LoadingListener() { stop(); }

bool LoadingListener::start() {
  if (!impl_->svr.bind_to_port(impl_->host, impl_->port)) return false;
  impl_->thread = std::thread([this] { (void)impl_->svr.listen_after_bind(); });
  return true;
}

void LoadingListener::stop() {
  impl_->svr.stop();
  if (impl_->thread.joinable()) impl_->thread.join();
}

struct Server::Impl {
  httplib::Server svr;
  std::set<uint32_t> eos;
  mutable std::mutex state_mutex;
  std::condition_variable queue_changed;
  std::mutex store_mutex;   // held by a streamed request's request-end store, after its release()
  uint64_t next_ticket = 0;
  uint64_t serving = 0;
  size_t waiting = 0;
  int port = 0;
  std::thread thread;
  std::atomic<uint64_t> next_id{0};
  std::atomic<uint64_t> next_log{0};
  uint64_t created = unix_time();
  std::unique_ptr<PrefixSession> prefix;
  bool media = false;   // the serial engine holds the last request's images (EngineIface::set_media)
  // the request's ids (and, with lookup_history, earlier requests' generated ids).
  PromptLookup lookup;
  std::deque<std::vector<uint32_t>> lookup_history;
  // prompt lookup inside DFlash's policy (its state is per request, its counters the server's).
  std::optional<LookupInDFlash> lookup_in_dflash;
  // the scheduler path (an engine of more than one slot).
  BatchEngineIface* batch = nullptr;
  std::mutex prompt_mutex;   // render + encode, one request at a time (as the serial server's queue made them)
  std::unique_ptr<PrefixSlots> slot_cache;
  std::unique_ptr<Scheduler> sched;
  // The control routes' turn on a server of several requests (state_mutex, queue_changed): the requests submitted and
  // not yet gone (each BatchedRun's), and a turn held - a request arriving then waits before its submit.
  size_t runs = 0;
  bool turn = false;
  // The prefix cache's size at startup: what its pinned host memory holds, the most a reconfigure may ask.
  size_t prefix_bytes_started = 0;
  size_t disk_cap_started = 0;   // the disk tier's cap at startup (0: started without one)
  std::string disk_off;          // why the last reset or reconfigure left the disk tier off ("": it was not)
  // `--mtp auto` chooses each iteration's drafts (server::StepK) for greedy requests on an engine that
  // reports the head's probabilities - one calibration for the server (the head's, not a request's).
  bool step_k = false;
  DraftCalib draft_calib;
  // GuardTags::close_text tokenised (under prompt_mutex, on first use).
  std::string guard_close_text;
  std::vector<uint32_t> guard_close;
  // The tool-call block's open and close marker ids (GuardSection::Call), tokenised once (under prompt_mutex) on the
  // first request with an exempt server-side penalty; nullopt: either marker is not one id.
  bool call_marks_read = false;
  std::optional<std::pair<uint32_t, uint32_t>> call_marks;
  // stop() sets it first: every request's cancel signal (beside its own client's hang-up) from then on.
  std::atomic<bool> stopping{false};
  std::unique_ptr<Metrics> metrics;   // --metrics (null: off)
};

Server::Server(Deps deps, Options opts, BatchEngineIface* batch)
    : deps_(deps), opts_(std::move(opts)), impl_(std::make_unique<Impl>()) {
  impl_->eos.insert(opts_.eos_ids.begin(), opts_.eos_ids.end());
  if (batch != nullptr && batch->slots() > 1) {
    impl_->batch = batch;
    if (opts_.spec_dflash_lookup && batch->dflash_window() == 0)   // replica's one request a card has it
      throw std::invalid_argument("prompt lookup inside the drafter needs the drafter on every card's engine");
    if (opts_.spec_mtp_lookup && !batch->mtp_lookup())   // replica's one request a card has it
      throw std::invalid_argument("prompt lookup inside MTP needs the MTP head on every card's engine");
  }
  configure_spec();
  if (opts_.sampling_defaults)
    std::print(stderr, "{}\n",
               loop_default_line(opts_.chat_format, opts_.override_presence, opts_.sampling_defaults->presence_penalty));
  if (opts_.session_lookup) {
    const auto& lookup = *opts_.session_lookup;
    const auto& recorder = opts_.session_recorder;
    const std::string target = recorder
        ? std::format("recording to {} ({:d} sessions, {:.1f} MB)", recorder->dir(), recorder->sessions(),
                      recorder->recording_bytes() / 1e6)
        : lookup.dir();
    std::print(stderr, "session lookup: {}; {}{}\n", target, lookup.description(),
               opts_.spec_mtp_lookup || opts_.spec_dflash_lookup ? "" :
               "; the current configuration has no lookup drafter");
    opts_.session_lookup->start();
  }
  // under the scheduler the cache is per slot (PrefixSlots) and deps_.engine is never hooked or driven.
  impl_->prefix = std::make_unique<PrefixSession>(deps_.engine, impl_->batch ? 0 : opts_.prefix_cache_bytes,
                                                  opts_.prefix_alloc, disk_of(opts_));
  impl_->prefix_bytes_started = opts_.prefix_cache_bytes;
  if (disk_of(opts_)) impl_->disk_cap_started = opts_.prefix_disk.cap_bytes;
  if (opts_.prefill_chunk != 0 && impl_->batch) {   // one request at a time: the engine's plan took the width
    const std::string why = prefill_chunk_refusal(opts_.prefill_chunk, *impl_->batch);
    if (!why.empty()) throw std::invalid_argument(why);
  }
  if (impl_->batch) start_scheduler(false);
  impl_->svr.set_tcp_nodelay(opts_.tcp_nodelay);
  impl_->svr.Post(kChatRoute,
                  [this](const httplib::Request& request, httplib::Response& response) {
                    handle(request, response, true);
                  });
  impl_->svr.Post(kCompletionsRoute,
                  [this](const httplib::Request& request, httplib::Response& response) {
                    handle(request, response, false);
                  });
  impl_->svr.Get(kModelsRoute, [this](const httplib::Request&, httplib::Response& response) {
    const uint32_t max_len = impl_->batch ? impl_->batch->max_len() : deps_.engine.max_len();
    response.set_content(models_body(opts_.served_model, impl_->created, max_len), "application/json");
  });
  impl_->svr.Get(kModelRoute, [this](const httplib::Request& request, httplib::Response& response) {
    if (request.matches[1] != opts_.served_model) {
      response.status = 404;
      response.set_content(error_body("The model '" + std::string(request.matches[1]) + "' does not exist",
                                      "invalid_request_error"),
                           "application/json");
      return;
    }
    const uint32_t max_len = impl_->batch ? impl_->batch->max_len() : deps_.engine.max_len();
    response.set_content(model_body(opts_.served_model, impl_->created, max_len), "application/json");
  });
  impl_->svr.Post(kTokenizeRoute, [this](const httplib::Request& request, httplib::Response& response) {
    you_make_me_wanna_meow(request, response);   // /tokenize
  });
  impl_->svr.Post(kDetokenizeRoute, [this](const httplib::Request& request, httplib::Response& response) {
    you_make_me_wanna_hiss(request, response);   // /detokenize
  });
  // The Server exists only once the model is loaded: it is ready (the LoadingListener answers 503 before it).
  impl_->svr.Get(kHealthRoute, [this](const httplib::Request&, httplib::Response& response) {
    response.set_content(nlohmann::json{{"status", "ok"}, {"model", opts_.served_model}}.dump(), "application/json");
  });
  impl_->svr.Post(kReconfigureRoute, [this](const httplib::Request& request, httplib::Response& response) {
    reconfigure(request, response);
  });
  impl_->svr.Post(kResetRoute, [this](const httplib::Request& request, httplib::Response& response) {
    reset_to_load(request, response);
  });
  version_route(impl_->svr);
  if (opts_.metrics) {
    impl_->metrics = std::make_unique<Metrics>(opts_.served_model,
                                               impl_->batch ? impl_->batch->max_len() : deps_.engine.max_len(),
                                               opts_.parallel_desc);
    impl_->svr.Get(kMetricsRoute, [this](const httplib::Request&, httplib::Response& response) {
      Metrics::State state;
      {
        std::lock_guard<std::mutex> lock(impl_->state_mutex);
        if (impl_->batch) {
          // a control route's turn may be swapping the scheduler: no request runs then
          if (!impl_->turn) {
            state.running = double(impl_->sched->active());
            state.waiting = double(impl_->sched->waiting());
            state.kv_usage = impl_->sched->kv_usage();
          }
        } else {   // the serial server: the ticket being served, the ones queued behind it
          state.running = impl_->next_ticket != impl_->serving ? 1 : 0;
          state.waiting = double(impl_->waiting);
          state.kv_usage = impl_->metrics->kv_usage();
        }
      }
      response.set_content(impl_->metrics->text(state), "text/plain; version=0.0.4; charset=utf-8");
    });
  }
}

void Server::configure_spec() {
  if (opts_.spec_lookup) {
    if (deps_.engine.verify_k() == 0)
      throw std::invalid_argument("external prompt-lookup drafts: this engine cannot verify them");
    if (deps_.engine.mtp_k() != 0)
      throw std::invalid_argument("external prompt-lookup drafts and the MTP head are one proposer each; pick one");
    if (opts_.lookup_min_match < PromptLookup::kMinMatch ||
        opts_.lookup_min_match > impl_->lookup.options().max_match)
      throw std::invalid_argument("the lookup minimum match must be in [2, 64]");
  }
  if (opts_.spec_dflash_lookup) {
    if (opts_.spec_lookup)
      throw std::invalid_argument("prompt lookup inside DFlash and external prompt-lookup drafts are one proposer each; pick one");
    if (deps_.engine.mtp_k() == 0 || deps_.engine.dflash_window() == 0)
      throw std::invalid_argument("prompt lookup inside DFlash: this engine has no DFlash drafter to fall back to");
    LookupInDFlashOptions o;
    o.window = deps_.engine.dflash_window();
    o.max_k = deps_.engine.mtp_k();
    impl_->lookup_in_dflash.emplace(o);
  }
  if (!opts_.spec_dflash_lookup && !opts_.spec_mtp_lookup) impl_->lookup_in_dflash.reset();
  if (opts_.spec_mtp_lookup) {   // the same policy, no window
    if (opts_.spec_lookup || opts_.spec_dflash_lookup)
      throw std::invalid_argument("prompt lookup inside MTP and the other prompt-lookup modes are one proposer each");
    if (!deps_.engine.mtp_lookup())
      throw std::invalid_argument("prompt lookup inside MTP: this engine has no MTP head to fall back to");
    LookupInDFlashOptions o;
    o.window = 0;
    o.max_k = deps_.engine.mtp_k();
    o.wide_k = deps_.engine.lookup_wide_k();   // long runs in the engine's wide verify list
    o.deep_k = deps_.engine.lookup_deep_k();   // and in its 32- and 64-row lists
    deps_.engine.lookup_policy(o);
    impl_->lookup_in_dflash.emplace(o);
  }
  {
    // under replica: the scheduler's greedy rows choose their drafts per step beside lookup inside MTP,
    // as the serial server's do.
    const bool chooses = impl_->batch ? impl_->batch->chooses_drafts() : deps_.engine.chooses_drafts();
    impl_->step_k = opts_.mtp_auto && chooses;
  }
}

void Server::start_scheduler(bool restart) {
  BatchEngineIface& b = *impl_->batch;
  SchedulerOptions so;
  so.queue_depth = opts_.queue_depth;
  so.eos_ids = opts_.eos_ids;
  so.prefill_rows = opts_.prefill_chunk;
  if (b.spec_k() > 0) {   // --spec mtp (or DFlash): the serial loop's K rule, per request
    so.spec = opts_.mtp_adaptive;
    so.spec_fixed_k = opts_.mtp_auto ? 0 : b.spec_k();
  }
  so.lookup = opts_.spec_lookup;
  so.lookup_min_match = opts_.lookup_min_match;
  so.lookup_history = opts_.lookup_history;
  so.lookup_adaptive = opts_.lookup_adaptive;
  so.mtp_lookup = opts_.spec_mtp_lookup;   // per request on its card
  so.dflash_lookup_window = opts_.spec_dflash_lookup ? b.dflash_window() : 0;   // the same in a drafter
  so.step_k = impl_->step_k;
  so.kv_usage = opts_.metrics;
  so.media_held = restart && opts_.vision != nullptr;
  if (opts_.prefix_cache_bytes != 0) {
    if (opts_.prefix_alloc == nullptr) throw std::invalid_argument("Server: a prefix cache budget needs an allocator");
    impl_->slot_cache = over_disk(disk_of(opts_), restart, impl_->disk_off, [&](const DiskConfig* disk) {
      return std::make_unique<PrefixSlots>(b, opts_.prefix_cache_bytes, *opts_.prefix_alloc, disk);
    });
  }
  impl_->sched = std::make_unique<Scheduler>(b, so, impl_->slot_cache.get());
  impl_->sched->start();
}

// After a control route, the turn held: the engine as loaded, the speculative state and the scheduler over opts_.
void Server::restart_scheduler() {
  impl_->sched->stop();
  impl_->sched.reset();
  impl_->slot_cache.reset();   // its entries back to the pinned host memory
  impl_->batch->set_hooked(opts_.prefix_cache_bytes != 0);
  impl_->batch->reset_to_load();
  configure_spec();   // over the engine's settings as they now are
  start_scheduler(true);
}

bool Server::batch_turn(bool if_idle) {
  std::unique_lock<std::mutex> lock(impl_->state_mutex);
  if (if_idle && (impl_->turn || impl_->runs != 0)) return false;
  impl_->queue_changed.wait(lock, [this] { return !impl_->turn; });
  impl_->turn = true;
  impl_->queue_changed.wait(lock, [this] { return impl_->runs == 0; });
  return true;
}

void Server::end_turn() {
  {
    std::lock_guard<std::mutex> lock(impl_->state_mutex);
    impl_->turn = false;
  }
  impl_->queue_changed.notify_all();
}

Server::~Server() {
  stop();
  if (impl_ && impl_->sched) impl_->sched->stop();
}

bool Server::bind() {
  int bound = 0;
  if (opts_.port == 0) {
    bound = impl_->svr.bind_to_any_port(opts_.host);
    if (bound <= 0) return false;
  } else {
    if (!impl_->svr.bind_to_port(opts_.host, opts_.port)) return false;
    bound = opts_.port;
  }
  std::lock_guard<std::mutex> lock(impl_->state_mutex);
  impl_->port = bound;
  return true;
}

bool Server::listen() {
  if (!bind()) return false;
  if (stopping()) return true;   // stop() came before the port was bound: it had nothing to close
  // One line when the server is up: where, which model, how it uses the cards, the speculative decoding the engine
  // resolved (not the flags asked), the context each card holds, the prefix cache.
  {
    EngineIface& e = deps_.engine;
    std::string spec = "off";
    if (opts_.spec_lookup) {
      spec = "prompt lookup, K <= " + std::to_string(e.verify_k()) + " adaptive per request";
    } else if (e.mtp_k() > 0) {
      spec = std::string(e.drafter_key() != 0 ? "dflash" : "mtp") + ", K <= " + std::to_string(e.mtp_k()) +
             (opts_.mtp_auto ? (impl_->step_k ? " adaptive per step" : " adaptive per request") : " fixed") +
             (opts_.spec_dflash_lookup ? ", lookup inside dflash" : "") +
             (opts_.spec_mtp_lookup ? ", lookup inside mtp" : "");
    }
    std::string ctx;
    if (impl_->batch) {
      for (uint32_t s = 0; s < impl_->batch->slots(); ++s)
        ctx += (s ? " / " : "") + std::to_string(impl_->batch->slot_max_len(s));
      // One slot per card names the cards; several slots on a card (replica x slots) per slot.
      ctx += impl_->batch->overlaps_prefill() && impl_->batch->slots() == 2 ? " ids (card 0 / card 1)" : " ids per slot";
    } else {
      ctx = std::to_string(e.max_len()) + " ids";
    }
    std::string prefix = opts_.prefix_cache_bytes
                             ? std::to_string(opts_.prefix_cache_bytes >> 30) + " GiB of system RAM"
                             : std::string(impl_->batch ? "per card, one host store" : "off");
    if (disk_of(opts_))
      prefix += std::format(" + {:.0f} GB on disk ({})", opts_.prefix_disk.cap_bytes / 1e9, opts_.prefix_disk.dir);
    std::print(stderr, "b70-serve: ready on http://{}:{:d} - model {}{}{}; speculative decoding {}; context {};"
                       " prefix cache {}\n",
               opts_.host.c_str(), impl_->port, opts_.served_model.c_str(),
               opts_.parallel_desc.empty() ? "" : "; parallel ", opts_.parallel_desc.c_str(), spec.c_str(),
               ctx.c_str(), prefix.c_str());
    if (impl_->metrics)
      std::print(stderr, "metrics: http://{}:{:d}{} (vLLM metric names; vLLM's Grafana dashboard works as is: {})\n",
                 opts_.host, impl_->port, kMetricsRoute, kVllmDashboard);
    std::fflush(stderr);
  }
  return impl_->svr.listen_after_bind();
}

bool Server::start() {
  {
    std::lock_guard<std::mutex> lock(impl_->state_mutex);
    if (impl_->thread.joinable() || impl_->port != 0) return false;
  }
  if (!bind()) return false;
  impl_->thread = std::thread([this] { (void)impl_->svr.listen_after_bind(); });
  return true;
}

void Server::stop() {
  if (!impl_) return;
  // Every request stops at its next decode step or prompt chunk (stopping() is part of each one's cancel signal), so
  // the listener's join below waits for that, not for the requests' last ids.
  impl_->stopping = true;
  {
    // a control route's turn may be swapping the scheduler (with no request running): its requests are then cancelled
    // by their own HTTP threads, which poll stopping()
    std::lock_guard<std::mutex> lock(impl_->state_mutex);
    if (impl_->sched && !impl_->turn) impl_->sched->cancel_all();
  }
  impl_->svr.stop();
  if (impl_->thread.joinable()) impl_->thread.join();
}

bool Server::stopping() const { return impl_->stopping.load(std::memory_order_relaxed); }

int Server::bound_port() const {
  std::lock_guard<std::mutex> lock(impl_->state_mutex);
  return impl_->port;
}

bool Server::acquire(uint64_t& ticket, bool queue) {
  std::unique_lock<std::mutex> lock(impl_->state_mutex);
  const bool busy = impl_->next_ticket != impl_->serving;
  if (queue && busy && impl_->waiting >= opts_.queue_depth) {
    ticket = static_cast<uint64_t>(impl_->waiting);
    return false;
  }
  ticket = impl_->next_ticket++;
  if (ticket == impl_->serving) return true;
  ++impl_->waiting;
  impl_->queue_changed.wait(lock, [this, ticket] { return ticket == impl_->serving; });
  --impl_->waiting;
  return true;
}

void Server::wait_stored() { std::lock_guard<std::mutex> stored(impl_->store_mutex); }

void Server::release() {
  {
    std::lock_guard<std::mutex> lock(impl_->state_mutex);
    ++impl_->serving;
  }
  impl_->queue_changed.notify_all();
}

std::string Server::render_prompt(const Request& r, std::vector<PromptPiece>& pieces, std::vector<std::string>& images) {
  std::string prompt;
  pieces.clear();
  images.clear();
  // parse_request brought every image part to this form; only the Qwen4 format writes its pads
  const bool has_images = r.chat && std::ranges::any_of(r.messages, [](const nlohmann::ordered_json& m) {
    const nlohmann::ordered_json& c = m.at("content");
    return c.is_array() && std::ranges::any_of(c, [](const nlohmann::ordered_json& p) {
      return p.is_object() && p.contains("type") && p.at("type") == "image_url";
    });
  });
  if (has_images && !opts_.vision)
    throw BadRequest("image parts are refused: this server loads no vision tower (start b70-serve with --vision on)");
  try {
    if (!r.chat) {
      prompt = r.prompt;
    } else if (opts_.chat_format.kind == ChatFormat::Kind::Qwen4) {
      // the release's encoder, in pieces: message data stays plain text (server/chat_qwen4.h)
      pieces = qwen4_prompt(r.messages, r.tools, qwen4_controls(r.template_kwargs, r.reasoning_effort), &images);
      for (const PromptPiece& p : pieces) prompt += p.text;
    } else if (opts_.chat_format.template_kwargs()) {   // (Kolibri-1)
      // The top-level reasoning_effort becomes a template kwarg where the format reads one.
      const nlohmann::json kwargs =
          request_template_kwargs(opts_.chat_format, r.template_kwargs, r.reasoning_effort, r.enable_thinking);
      check_template_kwargs(opts_.chat_format, kwargs);
      // the kwargs after the reasoning_effort mapping may carry the enable_thinking the request did not; the
      // template variable is that one (otherwise the kwargs' value IS r.enable_thinking).
      const bool thinking = kwargs.is_object() && kwargs.contains("enable_thinking") && kwargs.at("enable_thinking").is_boolean()
                                ? kwargs.at("enable_thinking").get<bool>()
                                : r.enable_thinking;
      prompt = deps_.tmpl.render_with_kwargs(template_messages(opts_.chat_format, r.messages), r.tools, thinking, kwargs);
      prompt += inkling_prompt_end(opts_.chat_format, kwargs, thinking);
    } else {
      prompt = deps_.tmpl.render(r.messages, r.tools, r.enable_thinking);
    }
    // a chat template writes one pad an image part, every message's parts in order (the Qwen family's templates;
    // Qwen4's encoder returned its own above)
    if (has_images && images.empty())
      for (const nlohmann::ordered_json& m : r.messages)
        if (const nlohmann::ordered_json& c = m.at("content"); c.is_array())
          for (const nlohmann::ordered_json& p : c)
            if (p.is_object() && p.contains("type") && p.at("type") == "image_url")
              images.push_back(p.at("image_url").at("url").get<std::string>());
  } catch (const std::exception& error) {
    throw BadRequest(error.what());
  }
  return prompt;
}

std::vector<uint32_t> Server::probe_images(const std::vector<uint32_t>& ids, const std::vector<std::string>& images,
                                           uint32_t max_len, std::vector<VisionIface::Probe>& probes) {
  probes.clear();
  if (images.empty()) return ids;
  if (images.size() > opts_.image_limit)
    throw BadRequest(std::to_string(images.size()) + " images in one request; this server takes at most " +
                     std::to_string(opts_.image_limit) + " (--limit-mm-per-prompt)");
  std::vector<uint32_t> tokens;
  uint64_t len = ids.size();   // the prompt with every image's pad expanded
  for (size_t k = 0; k < images.size(); ++k) {
    try {
      probes.push_back(opts_.vision->probe(images[k]));
    } catch (const std::invalid_argument& error) {
      throw image_refusal(k, images.size(), error.what());
    } catch (const std::bad_alloc&) {
      throw image_refusal(k, images.size(), kNoImageMemory);
    }
    tokens.push_back(probes.back().tokens);
    len += uint64_t(tokens.back()) - 1;
  }
  if (len + 1 > max_len)
    throw BadRequest("prompt is " + std::to_string(len) + " tokens with its " + std::to_string(images.size()) +
                     " images; max_model_len is " + std::to_string(max_len));
  try {
    return expand_pads(ids, tokens, opts_.vision->pad_id());
  } catch (const std::invalid_argument& error) {   // the text holds the image token itself
    throw BadRequest(std::string(error.what()) + ": the image token is written by image parts only");
  }
}

ImagePrompt Server::with_images(std::vector<uint32_t> ids, const std::vector<std::string>& images,
                                const std::vector<VisionIface::Probe>& probes, const std::function<bool()>& gone) {
  if (images.empty()) return {std::move(ids), {}, nullptr};
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<VisionIface::Image> encoded;
  for (size_t k = 0; k < images.size(); ++k) {
    if (gone())
      throw ClientGone("the request was cancelled (the client hung up or the server is stopping) before its image " +
                       std::to_string(k + 1) + " of " + std::to_string(images.size()));
    try {
      encoded.push_back(opts_.vision->encode(images[k], probes[k], gone));
    } catch (const VisionIface::Cancelled&) {
      throw ClientGone("the request was cancelled (the client hung up or the server is stopping) in its image " +
                       std::to_string(k + 1) + " of " + std::to_string(images.size()));
    } catch (const std::invalid_argument& error) {
      throw image_refusal(k, images.size(), error.what());
    } catch (const std::bad_alloc&) {
      throw image_refusal(k, images.size(), kNoImageMemory);
    }
  }
  // the pads were checked against the images with their headers (probe_images)
  ImagePrompt p = opts_.chat_format.kind == ChatFormat::Kind::Inkling   // image tokens in the ordinary 1D positions
                      ? expand_inkling_images(ids, encoded, opts_.vision->pad_id(), opts_.vision->merge())
                      : expand_images(ids, encoded, opts_.vision->pad_id(), opts_.vision->merge());
  std::print(stderr, "images: {:d} ({:d} tokens) in {:.1f} ms\n", images.size(), p.ids.size() - ids.size() + images.size(),
             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  return p;
}

Server::Outcome Server::generate(const Request& r, const std::shared_ptr<SessionStore>& store,
                                 const std::function<void(const Delta&)>& emit,
                                 const std::function<bool()>& gone) {
  Outcome outcome;
  outcome.t_generate = steady_seconds();
  std::vector<PromptPiece> pieces;
  std::vector<std::string> images;
  const std::string prompt = render_prompt(r, pieces, images);
  outcome.t_rendered = steady_seconds();
  const uint32_t max_len = deps_.engine.max_len();
  std::vector<uint32_t> ids =
      pieces.empty() ? deps_.tok.encode_prompt(prompt) : deps_.tok.encode_pieces(pieces, /*reuse=*/true);
  std::vector<VisionIface::Probe> probes;
  (void)probe_images(ids, images, max_len, probes);
  ImagePrompt ip = with_images(std::move(ids), images, probes, gone);
  outcome.prompt_ids = std::move(ip.ids);
  outcome.t_encoded = steady_seconds();
  if (outcome.prompt_ids.empty()) throw BadRequest("prompt encodes to zero tokens");
  if (outcome.prompt_ids.size() + 1 > max_len) {
    throw BadRequest("prompt is " + std::to_string(outcome.prompt_ids.size()) +
                     " tokens; max_model_len is " + std::to_string(max_len));
  }
  const uint32_t budget = static_cast<uint32_t>(max_len - outcome.prompt_ids.size());
  const uint32_t max_tokens = std::min(r.max_tokens.value_or(budget), budget);
  outcome.usage.prompt_tokens = static_cast<uint32_t>(outcome.prompt_ids.size());
  if (gone())
    throw ClientGone("the request was cancelled (the client hung up or the server is stopping) before it started");

  // restart from the resident session or the deepest host snapshot, prefill
  // the tail (the block hook writes it through); with the cache off, reset() + prefill.
  PrefixSession& session = *impl_->prefix;
  wait_stored();
  outcome.t_stored = steady_seconds();
  // the engine's positions and image rows for this request - and plain positions again after a request with images
  if (ip.media || impl_->media) deps_.engine.set_media(ip.media);
  impl_->media = ip.media != nullptr;
  // The prompt-end snapshot's state and KV are stored after the first id is out (generate_tail). A cancel stops the
  // prompt pass at its next snapshot point (with the prefix cache on): the ids before it stay stored, the request ends
  // as one cancelled in decode does.
  try {
    outcome.prefix = session.begin(outcome.prompt_ids, r.chat && opts_.prefix_split_last, /*defer_prompt_end=*/true,
                                   gone, ip.media ? &ip.keys : nullptr);
  } catch (const PrefixSession::Cancelled& c) {
    outcome.cancelled = true;
    outcome.finish_reason = "length";
    outcome.usage.cached_tokens = c.restart;
    outcome.t_begun = steady_seconds();
    std::print(stderr, "request: cancelled (the client hung up or the server is stopping) in its prompt at {:d} of {:d}"
                       " ids\n", c.at, outcome.prompt_ids.size());
    std::fflush(stderr);
    return outcome;
  }
  outcome.usage.cached_tokens = outcome.prefix.restart;
  outcome.t_begun = steady_seconds();
  if (impl_->metrics) impl_->metrics->set_kv_usage(double(outcome.prompt_ids.size()) / max_len);
  try {
    generate_tail(r, prompt, max_tokens, store, outcome, emit, gone);
  } catch (...) {
    session.fail();
    throw;
  }
  if (session.enabled()) {
    std::print(stderr,
               "prefix: kind {} restart {:d} of {:d} kv_bytes {:d} restore_ms {:.1f} prefill_ms {:.1f}"
               " store_ms {:.1f} (after the first id {:.1f})\n",
               plan_kind_name(outcome.prefix.kind), outcome.prefix.restart,
               outcome.prompt_ids.size(), outcome.prefix.kv_bytes, outcome.prefix.restore_ms,
               outcome.prefix.prefill_ms, outcome.prefix.store_ms, outcome.prefix.deferred_store_ms);
    if (outcome.prefix.disk_entries != 0)
      std::print(stderr, "prefix: read {:d} entries ({:.1f} MB) back from disk in {:.1f} ms\n",
                 outcome.prefix.disk_entries, outcome.prefix.disk_bytes / 1e6, outcome.prefix.disk_ms);
    std::fflush(stderr);
  }
  // --max-num-seqs: a request cut by the slot's end, not its max_tokens, is said.
  if (!outcome.cancelled && outcome.finish_reason == "length" && max_tokens == budget)
    std::print(stderr, "request: reached the end of slot 0 ({:d} positions): finished with length\n", max_len);
  return outcome;
}

std::unique_ptr<LoopGuard> Server::make_guard(const Request& r, const std::string& prompt) const {
  if (!r.chat) return nullptr;
  const int64_t budget = r.reasoning_budget.value_or(opts_.reasoning_budget);
  // A request with ignore_eos is a fixed-length run (the repo's benches): the model may legitimately write new turns, so
  // no loop check - its explicit budget still holds.
  const bool detect = opts_.loop_guard && !r.ignore_eos;
  if (!detect && budget < 0) return nullptr;
  return std::make_unique<LoopGuard>(guard_tags(opts_.chat_format, prompt), detect, budget);
}

const std::vector<uint32_t>& Server::guard_close_ids(const std::string& close_text) {
  std::lock_guard<std::mutex> lock(impl_->prompt_mutex);   // the tokenizer is one thread's at a time
  if (impl_->guard_close_text != close_text || impl_->guard_close.empty()) {
    impl_->guard_close = deps_.tok.encode(close_text);
    impl_->guard_close_text = close_text;
  }
  return impl_->guard_close;
}

Sampling Server::request_sampling(const Request& r, const std::string& prompt, SeenIds& seen) {
  const GuardTags tags = guard_tags(opts_.chat_format, prompt);
  Sampling s = with_loop_default(r, default_presence_penalty(opts_.chat_format, tags.starts_thinking),
                                 opts_.override_presence);
  if (s.presence_exempt || s.frequency_exempt) {
    std::lock_guard<std::mutex> lock(impl_->prompt_mutex);   // the tokenizer is one thread's at a time
    if (!impl_->call_marks_read) {
      impl_->call_marks_read = true;
      for (const GuardSection& section : tags.sections) {
        if (section.kind != GuardSection::Call) continue;
        const std::vector<uint32_t> open = deps_.tok.encode(section.open), close = deps_.tok.encode(section.close);
        if (open.size() == 1 && close.size() == 1) impl_->call_marks.emplace(open[0], close[0]);
      }
    }
    if (!impl_->call_marks) {   // either marker is not one id: the server's penalties apply everywhere
      s.presence_exempt = s.frequency_exempt = false;
      return s;
    }
    seen.exempt_calls(impl_->call_marks->first, impl_->call_marks->second);
  }
  return s;
}

void Server::log_guard(const std::string& id, const Outcome& outcome) {
  for (const GuardVerdict& v : outcome.guard_notes) {
    if (v.kind == GuardVerdict::StopLoop)
      std::print(stderr, "loop guard: request {} stopped a {:d}-id cycle repeated {:d} times at {:d} of its output\n", id,
                 v.period, v.repeats, v.at);
    else if (v.budget)
      std::print(stderr, "thinking budget: request {} ended its thinking at {:d} of its output\n", id, v.at);
    else if (v.sentences)
      std::print(stderr, "loop guard: request {} ended its thinking: {:d} sentences each repeated {:d} or more times within {:d} ids"
                 "{} at {:d} of its output\n", id, v.sentences, v.repeats, kSentenceWindow,
                 v.accepted ? ", its drafts accepted almost whole" : "", v.at);
    else
      std::print(stderr, "loop guard: request {} ended its thinking: a {:d}-id cycle repeated {:d} times at {:d} of its output\n",
                 id, v.period, v.repeats, v.at);
  }
  if (!outcome.guard_notes.empty()) std::fflush(stderr);
}

// One request's text rules, the serial loop's and the scheduler's alike: each id's text through the streamer and the
// chat format's tool-call parser, content held back by the longest stop string less one byte, the stop
// strings, and the end-of-text rules. Every delta goes to `emit` in order.
struct Server::TextRouter {
  Outcome& out;
  std::unique_ptr<StreamerIface> streamer;
  std::unique_ptr<OutputParser> parser;
  std::vector<std::string> stops;
  std::function<void(const Delta&)> emit;
  std::string pending;   // content not yet emitted
  size_t hold = 0;
  // The loop guard / thinking budget of a chat request (null: none) and its verdict on the last id pushed.
  std::unique_ptr<LoopGuard> guard;
  GuardVerdict verdict;

  TextRouter(Outcome& o, std::unique_ptr<StreamerIface> s, std::unique_ptr<OutputParser> p,
             std::vector<std::string> stop, std::function<void(const Delta&)> e)
      : out(o), streamer(std::move(s)), parser(std::move(p)), stops(std::move(stop)), emit(std::move(e)) {
    if (!streamer) throw BadRequest("tokenizer did not provide a streamer");
    for (const std::string& st : stops) hold = std::max(hold, st.empty() ? 0U : st.size() - 1);
  }
  void flush_pending(bool final) {
    const size_t keep = final ? 0 : std::min(hold, pending.size());
    if (pending.size() <= keep) return;
    Delta d;
    d.kind = Delta::Content;
    d.text = pending.substr(0, pending.size() - keep);
    out.text += d.text;
    out.parsed.content += d.text;
    pending.erase(0, d.text.size());
    emit(d);
  }
  void route(const std::vector<Delta>& deltas) {
    for (const Delta& d : deltas) {
      if (d.kind == Delta::Content) {
        pending += d.text;
        continue;
      }
      flush_pending(true);
      if (d.kind == Delta::Reasoning) {
        out.parsed.reasoning += d.text;
        out.usage.reasoning_tokens = static_cast<uint32_t>(out.out_ids.size());
        out.t_reasoning_end = steady_seconds();
      } else {
        out.parsed.tool_calls.push_back(d.call);
      }
      emit(d);
    }
  }
  void add_text(const std::string& text) {
    out.raw_text += text;
    if (parser) route(parser->push(text));
    else pending += text;
  }
  // One generated id (already in out.out_ids): its text, then the stop strings. True when one ended the request.
  // `forced`: an id the server wrote (the close of the reasoning), which the guard reads for its markers only.
  bool push_id(uint32_t id, bool is_eos, bool forced = false) {
    verdict = GuardVerdict{};
    if (!is_eos) {
      const std::string piece = streamer->push(id);
      add_text(piece);
      if (guard) {
        if (forced) guard->push_forced(id, piece);
        else verdict = guard->push(id, piece);
      }
    }
    for (const std::string& stop : stops) {
      const size_t at = pending.find(stop);
      if (at != std::string::npos) {
        pending.erase(at);
        out.finish_reason = "stop";
        flush_pending(true);
        return true;
      }
    }
    flush_pending(false);
    return false;
  }
  // The end of a request that stopped on EOS (`eos_stop`), a stop string or the length.
  void finish(bool eos_stop) {
    if (out.finish_reason == "length") add_text(streamer->flush());
    if (parser && (eos_stop || out.finish_reason == "length")) route(parser->finish());
    flush_pending(true);
    if (eos_stop && !out.parsed.tool_calls.empty()) out.finish_reason = "tool_calls";
  }
};

void Server::generate_tail(const Request& r, const std::string& prompt, uint32_t max_tokens,
                           const std::shared_ptr<SessionStore>& store, Outcome& outcome, const std::function<void(const Delta&)>& emit,
                           const std::function<bool()>& gone) {
  PrefixSession& session = *impl_->prefix;
  // A request with a repetition, presence or frequency penalty carries the distinct ids of its prompt and of every id
  // consumed so far (and the counts of the generated ones), for the host sampler (before temperature / top-k / top-p).
  SeenIds seen;
  Sampling sampling = request_sampling(r, prompt, seen);
  const bool penalised = sampling.penalised();
  if (penalised) {
    for (uint32_t id : outcome.prompt_ids) seen.add(id);
    sampling.penalise(seen);
  }
  // Chat: the text goes through the tool-call parser of the model's format (server/chat_format.h). Qwen: with
  // thinking on, the prompt ends in "<think>\n" and the output opens with reasoning.
  TextRouter text(outcome, deps_.tok.streamer(),
                  r.chat ? make_output_parser(opts_.chat_format, prompt, r.template_kwargs, r.tools) : nullptr, r.stop,
                  emit);
  text.guard = make_guard(r, prompt);
  // A speculative step's drafts verified and kept, for the loop guard (looping text is accepted almost whole) and
  // --metrics.
  Metrics* const metrics = impl_->metrics.get();
  const auto guard_step = [&](uint32_t drafted, uint32_t kept) {
    if (metrics) metrics->spec_step(drafted, kept);
    if (text.guard) text.guard->step(drafted, kept);
  };

  outcome.finish_reason = "length";
  bool eos_stop = false;
  std::optional<AdaptiveK> policy;   // --spec mtp or external lookup
  // with MTP a step yields a burst of ids; the loop below still sees them one
  // at a time, and ids past a stop are handed back with truncate_to() after it.
  const bool speculative = deps_.engine.mtp_k() > 0;
  // with external lookup the burst comes from step_drafts(), its drafts from the
  // matcher, which holds exactly the prompt and every id consumed so far (the pending id x
  // is indexed when the engine hands it to the proposer: it is consumed next, always).
  const bool lookup = opts_.spec_lookup;
  if (lookup) {
    lookup_begin(impl_->lookup, impl_->lookup_history, opts_.lookup_history, outcome.prompt_ids);
    AdaptiveKOptions o = opts_.lookup_adaptive;
    o.max_k = std::min(o.max_k, deps_.engine.verify_k());
    policy.emplace(o);
  }
  // prompt lookup inside DFlash indexes the matcher as external lookup does; the DFlash iterations' K comes from the
  // --spec mtp policy below.
  const bool dflash_lookup = opts_.spec_dflash_lookup;
  // lookup inside MTP - the same matcher and policy; its MTP iterations keep the per-step choice below.
  const bool mtp_lookup = opts_.spec_mtp_lookup;
  if (dflash_lookup || mtp_lookup) {
    lookup_begin(impl_->lookup, impl_->lookup_history, opts_.lookup_history, outcome.prompt_ids);
    impl_->lookup_in_dflash->reset(store ? store->client() : SessionStore::Client{},
                                   mtp_lookup);
  }
  bool burst_head_indexed = false;   // burst[0] went into the matcher in the proposer
  // --spec mtp keeps one policy per request, fed only by this request's own
  // acceptance, so the K sequence (and a seeded request's output) is reproducible.
  // a greedy request's drafts chosen every iteration (server::StepK) where the engine can.
  std::optional<StepK> step_k;
  if (speculative && opts_.mtp_auto && impl_->step_k && sampling.greedy && !lookup && !dflash_lookup) {
    StepKOptions o;
    o.max_k = std::min(opts_.mtp_adaptive.max_k, deps_.engine.mtp_k());
    o.cost = opts_.mtp_adaptive.cost;
    o.live = opts_.mtp_adaptive.live;
    step_k.emplace(o, impl_->draft_calib);
  } else if (speculative && opts_.mtp_auto) {
    AdaptiveKOptions o = opts_.mtp_adaptive;
    o.max_k = std::min(o.max_k, deps_.engine.mtp_k());
    policy.emplace(o);
  }
  std::vector<uint32_t> burst;
  size_t burst_at = 0;
  double t_decode = 0;   // when the first engine call returned
  PromptLookup& matcher = impl_->lookup;
  const auto next_lookup = [&]() -> uint32_t {
    if (burst_at == burst.size()) {
      const uint32_t k = policy->next();
      uint32_t proposed = 0;
      burst_head_indexed = false;
      burst = deps_.engine.step_drafts(sampling, [&](uint32_t pending) {
        if (burst_head_indexed) throw std::logic_error("EngineIface::step_drafts: propose twice");
        matcher.append(pending);
        burst_head_indexed = true;
        std::vector<uint32_t> d =
            k > 0 ? matcher.propose(k, opts_.lookup_min_match) : std::vector<uint32_t>{};
        proposed = static_cast<uint32_t>(d.size());
        return d;
      });
      burst_at = 0;
      if (burst.empty()) throw std::runtime_error("EngineIface::step_drafts returned no ids");
      if (burst.size() > size_t(proposed) + 1)
        throw std::runtime_error("EngineIface::step_drafts returned more ids than drafts + 1");
      policy->observe(proposed, uint32_t(burst.size() - 1));
      guard_step(proposed, uint32_t(burst.size() - 1));
    }
    const uint32_t id = burst[burst_at];
    if (burst_at > 0 || !burst_head_indexed) matcher.append(id);
    ++burst_at;
    return id;
  };
  // one iteration asks the policy first (the pending id indexed in the proposer, as next_lookup's); lookup
  // drafts feed the policy's STAY / EXIT, a DFlash iteration feeds AdaptiveK - each proposer learns from its own.
  // inside MTP the same, through step_drafts_or_chosen - an MTP iteration is the per-step choice (StepK,
  // begun before the engine call: begin() only resets the iteration, so a lookup iteration leaves StepK as it was)
  // or AdaptiveK's K.
  const char* const lookup_call =
      mtp_lookup ? "EngineIface::step_drafts_or_chosen" : "EngineIface::step_drafts_or_many";
  const auto next_lookup_inside = [&]() -> uint32_t {
    if (burst_at == burst.size()) {
      LookupInDFlash& lid = *impl_->lookup_in_dflash;
      const uint32_t pos = deps_.engine.pos();
      const uint32_t k = step_k ? step_k->begin(pos) : policy ? policy->next(pos) : deps_.engine.mtp_k();
      uint32_t proposed = 0;
      burst_head_indexed = false;
      // inside MTP, the head's round this iteration at the round costs: a lookup verify must beat it
      HeadRound head;
      if (mtp_lookup) {
        head.k = k;
        head.cost = deps_.engine.round_cost(pos, k);
        head.verify = [&, pos](uint32_t rows) { return deps_.engine.verify_cost(pos, rows); };
      }
      const EngineIface::Proposer propose = [&](uint32_t pending) {
        if (burst_head_indexed) throw std::logic_error(std::string(lookup_call) + ": propose twice");
        matcher.append(pending);
        burst_head_indexed = true;
        std::vector<uint32_t> d = lid.propose(matcher, 0, mtp_lookup ? &head : nullptr);
        if (d.size() > deps_.engine.lookup_cap(sampling)) d.resize(deps_.engine.lookup_cap(sampling));
        proposed = static_cast<uint32_t>(d.size());
        return d;
      };
      if (mtp_lookup) {
        EngineIface::DraftChoice choose;
        if (step_k) choose = [&](uint32_t j, float p) { return step_k->choose(j, p); };
        // a short match the head confirms enters lookup (LookupInDFlash::candidate / confirmed).
        std::vector<uint32_t> cand;
        EngineIface::LookupConfirm confirm;
        confirm.candidate = [&]() {
          cand = lid.candidate(matcher);
          return cand;
        };
        if (store) {
          confirm.store_candidate = [&](uint32_t cap) {
            cand = lid.store_candidate(std::min(cap, deps_.engine.lookup_cap(sampling)));
            return cand;
          };
        }
        confirm.confirmed = [&]() {
          lid.confirmed();
          proposed = static_cast<uint32_t>(cand.size());
        };
        burst = deps_.engine.step_drafts_or_confirmed(sampling, k, propose, choose, confirm);
      } else {
        burst = deps_.engine.step_drafts_or_many(sampling, k, propose);
      }
      burst_at = 0;
      if (burst.empty()) throw std::runtime_error(std::string(lookup_call) + " returned no ids");
      const uint32_t kept = static_cast<uint32_t>(burst.size() - 1);
      if (proposed > 0) {
        if (kept > proposed) throw std::runtime_error(std::string(lookup_call) + " returned more ids than drafts + 1");
        lid.observe(proposed, kept);
        guard_step(proposed, kept);
      } else if (step_k) {
        step_k->observe(kept);
        if (mtp_lookup) lid.observe_head(step_k->verified(), kept);
        guard_step(step_k->verified(), kept);
      } else if (policy) {
        const uint32_t made = deps_.engine.drafted(k);
        policy->observe(made, std::min(made, kept));
        if (mtp_lookup) lid.observe_head(made, kept);
        guard_step(made, kept);
      } else if (metrics) {   // a fixed K: no policy learns, the drafts are still counted
        metrics->spec_step(deps_.engine.drafted(k), kept);
      }
    }
    const uint32_t id = burst[burst_at];
    if (burst_at > 0 || !burst_head_indexed) matcher.append(id);
    ++burst_at;
    return id;
  };
  const auto next_id = [&]() -> uint32_t {
    if (lookup) return next_lookup();
    if (dflash_lookup || mtp_lookup) return next_lookup_inside();
    if (!speculative) return deps_.engine.step(sampling);
    if (burst_at == burst.size() && step_k) {
      burst = deps_.engine.step_chosen(sampling, step_k->begin(deps_.engine.pos()),
                                       [&](uint32_t j, float p) { return step_k->choose(j, p); });
      burst_at = 0;
      if (burst.empty()) throw std::runtime_error("EngineIface::step_chosen returned no ids");
      step_k->observe(uint32_t(burst.size() - 1));
      guard_step(step_k->verified(), uint32_t(burst.size() - 1));
    } else if (burst_at == burst.size()) {
      const uint32_t k = policy ? policy->next(deps_.engine.pos()) : deps_.engine.mtp_k();
      burst = deps_.engine.step_many(sampling, k);
      burst_at = 0;
      if (burst.empty()) throw std::runtime_error("EngineIface::step_many returned no ids");
      const uint32_t made = deps_.engine.drafted(k);
      if (policy) policy->observe(made, std::min<uint32_t>(made, uint32_t(burst.size() - 1)));
      guard_step(made, uint32_t(burst.size() - 1));
    }
    return burst[burst_at++];
  };
  // One generated id's end-of-text rules (EOS, then its text and the stop strings): true when it ends the request.
  const auto take = [&](uint32_t id) {
    const bool is_eos = impl_->eos.contains(id);
    if (is_eos && !r.ignore_eos && outcome.out_ids.size() >= r.min_tokens) {
      outcome.finish_reason = "stop";
      eos_stop = true;
      return true;
    }
    outcome.out_ids.push_back(id);
    if (text.push_id(id, is_eos)) return true;
    if (text.verdict.kind == GuardVerdict::StopLoop) {   // the answer cycles: stop as truncated (finish_reason stays "length")
      outcome.guard_notes.push_back(text.verdict);
      return true;
    }
    return false;
  };
  // The reasoning ends here (a loop, or the thinking budget): the speculative run's ids the loop has not consumed go
  // back, the close text the model writes there goes through the decode replay - the path the prefix cache's last-id
  // replay takes, which every engine, drafter and card layout has - and its ids pass the text rules as the model's own.
  // The engine's pending id (sampled before the close) is dropped: the replay leaves the next one. The ids count against
  // max_tokens; a close that does not fit is left out. True when a stop string ended the request on the close.
  uint32_t forced_total = 0;
  const auto force_close = [&]() -> bool {
    const GuardVerdict why = text.verdict;
    text.verdict = GuardVerdict{};
    const std::vector<uint32_t>& ids = guard_close_ids(text.guard->tags().close_text);
    if (ids.empty() || outcome.out_ids.size() + ids.size() > max_tokens) {
      text.guard->give_up();
      return false;
    }
    if (burst_at < burst.size())
      deps_.engine.truncate_to(deps_.engine.pos() - static_cast<uint32_t>(burst.size() - burst_at));
    burst.clear();
    burst_at = 0;
    burst_head_indexed = false;
    deps_.engine.ingest(ids);
    (void)deps_.engine.pending_id(sampling);   // a sampled request draws its next id from the replay's row now
    outcome.guard_notes.push_back(why);
    forced_total += static_cast<uint32_t>(ids.size());
    bool ended = false;
    for (uint32_t id : ids) {
      session.fed(id);
      if (penalised) seen.add_output(id);
      if (lookup || dflash_lookup || mtp_lookup) matcher.append(id);
      outcome.out_ids.push_back(id);
      if (text.push_id(id, false, /*forced=*/true)) {
        ended = true;
        break;
      }
    }
    text.guard->end_forced();
    return ended;
  };
  // Thinking budget 0 on a model whose output opens in its reasoning: the close comes before the first id.
  bool done = false;
  if (text.guard && text.guard->close_due_at_start() && max_tokens > 0 && !gone()) {
    // the deferred prompt-end snapshot is the state at the prompt's end: stored before the close moves the engine on
    // (stored after it, a later prompt restored there would read the close's ids twice)
    outcome.prefix.deferred_store_ms = session.store_deferred();
    text.verdict.kind = GuardVerdict::EndThinking;
    text.verdict.budget = true;
    done = force_close();
    if (outcome.t_first_token == 0) outcome.t_first_token = steady_seconds();
  }
  // the prefill left the first id pending. It goes through the text rules - and out to a streaming client -
  // before the first decode step or proposer iteration runs; that call returns it first and the loop consumes it as
  // before, so the engine, the prefix session and the penalty's seen ids get the same calls in the same order. An id
  // that ends the request still runs that one call, as before: the session holds it.
  std::optional<uint32_t> first;
  bool first_ends = false;
  if (max_tokens > 0 && !done && !gone()) {
    first = deps_.engine.pending_id(sampling);
    if (first) {
      outcome.t_first_token = steady_seconds();
      emit(Delta{});   // the first id is out, whatever text it shows
      first_ends = take(*first);
    }
  }
  // --metrics: the inter-token latency is per engine call that returns new ids (a speculative run's ids share one),
  // as vLLM's per engine step; t_step is the last such call's return (or the first id's).
  const bool bursts = speculative || lookup || dflash_lookup || mtp_lookup;
  double t_step = outcome.t_first_token;
  outcome.prefix.deferred_store_ms += session.store_deferred();
  outcome.prefix.store_ms += outcome.prefix.deferred_store_ms;
  uint32_t generated = 0;
  for (; !done && generated + forced_total < max_tokens; ++generated) {
    if (gone()) {   // the client hung up: stop here, the engine's state is every id fed so far
      outcome.cancelled = true;
      break;
    }
    const uint32_t id = next_id();
    // a new call, unless it only returned the peeked first id again
    if (metrics && (!bursts || burst_at == 1) && !(generated == 0 && first && burst.size() <= 1)) {
      const double now = steady_seconds();
      if (t_step != 0) metrics->inter_token(now - t_step);
      t_step = now;
      metrics->set_kv_usage(double(deps_.engine.pos()) / deps_.engine.max_len());
    }
    session.fed(id);
    if (penalised) seen.add_output(id);
    bool taken = false;   // the peeked first id went through the text rules before the loop
    if (generated == 0) {
      t_decode = steady_seconds();
      if (first) {
        if (id != *first) throw std::logic_error("EngineIface::pending_id: the first decode call returned another id");
        if (first_ends) break;
        taken = true;
      } else {
        outcome.t_first_token = t_decode;
      }
    }
    if (!taken && take(id)) break;
    if (text.verdict.kind == GuardVerdict::EndThinking && force_close()) break;
  }
  if (dflash_lookup || mtp_lookup) outcome.session_lookup = impl_->lookup_in_dflash->session_counts;
  if (burst_at < burst.size())
    deps_.engine.truncate_to(deps_.engine.pos() - static_cast<uint32_t>(burst.size() - burst_at));
  if (outcome.cancelled) {   // as the scheduler's cancel: no end-of-text rules, no lookup history
    outcome.usage.completion_tokens = static_cast<uint32_t>(outcome.out_ids.size());
    std::print(stderr, "request: cancelled (the client hung up or the server is stopping) after {:d} generated ids\n",
               outcome.out_ids.size());
    std::fflush(stderr);
    return;
  }
  text.finish(eos_stop);
  outcome.usage.completion_tokens = static_cast<uint32_t>(outcome.out_ids.size());
  if (lookup) lookup_end(impl_->lookup_history, opts_.lookup_history, outcome.out_ids);
}

void Server::record_session(const Outcome& outcome) {
  const auto rec = opts_.session_recorder;
  if (!rec) return;
  std::thread([rec, prompt = outcome.prompt_ids, out = outcome.out_ids]() mutable {
    try {
      rec->record(prompt, out);
    } catch (const std::exception& error) {
      std::print(stderr, "b70-serve: session record failed: {}\n", error.what());
      std::fflush(stderr);
    }
  }).detach();
}

void Server::finish_request() {
  if (!impl_->prefix->enabled()) return;
  try {
    const double ms = impl_->prefix->end();
    std::print(stderr, "prefix: request end, pos {:d}, store_ms {:.1f}\n", deps_.engine.pos(), ms);
    std::fflush(stderr);
  } catch (const std::exception& error) {
    std::print(stderr, "b70-serve: request-end snapshot failed: {}\n", error.what());
  }
}

namespace {

// llama.cpp server's per-request `timings` (llama-swap and similar front ends read their per-request rates from it):
// the prompt ids this request read (the prompt minus what the prefix cache restored) over arrival to the first token,
// queue wait and restore included, and the generated ids after the first over the time after it.
nlohmann::json timings_of(double t_start, double t_first_token, size_t prompt, size_t cached, size_t out) {
  const double t_end = steady_seconds();
  const double t_first = t_first_token == 0 ? t_start : t_first_token;
  const size_t read = prompt - std::min(cached, prompt);
  const double prompt_ms = 1e3 * (t_first - t_start), predicted_ms = 1e3 * (t_end - t_first);
  const size_t decoded = out > 1 ? out - 1 : 0;
  return {{"cache_n", prompt - read},
          {"prompt_n", read},
          {"prompt_ms", prompt_ms},
          {"prompt_per_second", prompt_ms > 0 ? 1e3 * double(read) / prompt_ms : 0.0},
          {"predicted_n", out},
          {"predicted_ms", predicted_ms},
          {"predicted_per_second", predicted_ms > 0 ? 1e3 * double(decoded) / predicted_ms : 0.0}};
}

// `body` (a JSON body, or one "data: {...}\n\n" stream frame) with `timings` added at its top level.
std::string with_timings(const std::string& body, const nlohmann::json& timings) {
  const bool frame = body.starts_with("data: ");
  const std::string json = frame ? body.substr(6, body.size() - 6 - 2) : body;
  nlohmann::json j = nlohmann::json::parse(json);
  j["timings"] = timings;
  return frame ? "data: " + j.dump() + "\n\n" : j.dump();
}

}  // namespace

void Server::log_request(bool chat, const std::string& body, double t_start,
                         const Outcome& outcome) {
  const double t_end = steady_seconds();
  const double t_first = outcome.t_first_token == 0 ? t_start : outcome.t_first_token;
  // Every request's speeds on one line (always, with or without --log-requests): the prompt ids this request
  // read (the prompt minus what the prefix cache restored), timed from arrival to the first token - queue wait
  // and restore included - and the decode rate over the ids after the first one.
  {
    const size_t prompt = outcome.prompt_ids.size(), out = outcome.out_ids.size();
    const size_t cached = std::min<size_t>(outcome.usage.cached_tokens, prompt);
    const double first_s = t_first - t_start, decode_s = t_end - t_first;
    const double read_tps = first_s > 0 ? double(prompt - cached) / first_s : 0;
    const double gen_tps = (out > 1 && decode_s > 0) ? double(out - 1) / decode_s : 0;
    // The context the conversation now fills (prompt + generated ids) of what its card holds (max_len; with
    // --parallel replica the serving card's own).
    const size_t used = prompt + out;
    const size_t capacity = impl_->batch ? impl_->batch->slot_max_len(static_cast<uint32_t>(std::max(outcome.slot, 0)))
                                         : deps_.engine.max_len();
    std::string lookup_stats;
    if (opts_.session_lookup) {
      const auto& c = outcome.session_lookup;
      lookup_stats = std::format("; session lookup: {:d} entries, {:d} drafts, {:d} accepted",
                                 c.entries, c.drafted, c.accepted);
    }
    std::print(stderr,
               "request: prompt {:d} ids ({:d} cached, {:d} read), first token after {:.2f} s = {:.0f} t/s read;"
               " {:d} ids generated in {:.2f} s = {:.1f} t/s; context {:d} of {:d} ({:.0f} %){}{}\n",
               prompt, cached, prompt - cached, first_s, read_tps, out, decode_s, gen_tps, used, capacity,
               capacity ? 100.0 * double(used) / double(capacity) : 0.0,
               outcome.slot >= 0 ? (std::string(", slot ") + std::to_string(outcome.slot)).c_str() : "",
               lookup_stats);
    // The serial path's host stages to the first id, in ms from arrival. The prompt pass is its wall time with the
    // snapshot hooks inside it: an engine that stores mid-prompt block ends while the next chunks run (pp, tp) keeps
    // the cards busy through them, so their host time is not the first id's cost - shown as a figure within the pass.
    if (outcome.t_begun > 0 && outcome.t_first_token > 0) {
      const auto ms = [](double a, double b) { return 1e3 * (b - a); };
      const PrefixSession::Report& p = outcome.prefix;
      const double hooks = p.store_ms - p.deferred_store_ms;
      std::print(stderr,
                 "request: to the first id {:.1f} ms - parse and queue {:.1f}, template {:.1f}, tokenize {:.1f},"
                 " the previous request's store {:.1f}, prefix lookup {:.1f}, restore {:.1f}, prefill {:.1f} (snapshot store {:.1f} within it), prefix other {:.1f},"
                 " first id {:.1f}\n",
                 ms(t_start, t_first), ms(t_start, outcome.t_generate), ms(outcome.t_generate, outcome.t_rendered),
                 ms(outcome.t_rendered, outcome.t_encoded), ms(outcome.t_encoded, outcome.t_stored), p.plan_ms,
                 p.restore_ms, p.prefill_ms + hooks, hooks,
                 ms(outcome.t_stored, outcome.t_begun) - p.plan_ms - p.restore_ms - p.prefill_ms - hooks,
                 ms(outcome.t_begun, t_first));
    }
    std::fflush(stderr);
  }
  if (opts_.log_requests_dir.empty()) return;
  nlohmann::json record = {
      {"t_start", t_start},
      {"t_first_token", t_first},
      {"t_end", t_end},
      {"endpoint", chat ? "/v1/chat/completions" : "/v1/completions"},
      {"request", nlohmann::json::parse(body, nullptr, false)},
      {"prompt_ids", outcome.prompt_ids},
      {"out_ids", outcome.out_ids},
      {"response_text", outcome.raw_text},
  };
  if (outcome.usage.reasoning_tokens > 0) {   // the answer is the ids after them, from this time on
    record["reasoning_ids"] = outcome.usage.reasoning_tokens;
    record["t_reasoning_end"] = outcome.t_reasoning_end;
  }
  if (outcome.slot >= 0) record["slot"] = outcome.slot;   // which card (the serial record is unchanged)
  if (outcome.slot >= 0 && impl_->batch != nullptr && impl_->batch->overlaps_prefill())   // replica x slots: the card
    record["card"] = impl_->batch->card_of(static_cast<uint32_t>(outcome.slot));
  std::string name;
  name = std::format("/{:06d}.json",
   static_cast<unsigned long long>(++impl_->next_log));
  const std::string path = opts_.log_requests_dir + name;
  std::FILE* f = std::fopen(path.c_str(), "wb");
  if (f == nullptr) {
    std::print(stderr, "b70-serve: cannot write request log {}\n", path.c_str());
    return;
  }
  const std::string text = record.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
  std::fwrite(text.data(), 1, text.size(), f);
  std::fclose(f);
}

void Server::meter(const Request& r, double t_start, const Outcome& outcome) {
  Metrics* const m = impl_->metrics.get();
  if (m == nullptr) return;
  Metrics::Request q;
  // vLLM's reasons: a cancel is an abort, the loop guard's stop in the answer a repetition, tool calls a stop
  const bool loop = std::any_of(outcome.guard_notes.begin(), outcome.guard_notes.end(),
                                [](const GuardVerdict& v) { return v.kind == GuardVerdict::StopLoop; });
  q.reason = outcome.cancelled ? "abort" : loop ? "repetition" : outcome.finish_reason == "length" ? "length" : "stop";
  q.prompt_tokens = outcome.usage.prompt_tokens;
  q.cached_tokens = outcome.usage.cached_tokens;
  q.generation_tokens = outcome.usage.completion_tokens;
  q.max_tokens = r.max_tokens;
  q.arrived = t_start;
  q.first_token = outcome.t_first_token;
  q.finished = steady_seconds();
  // it left the queue: the serial server's turn, the scheduler's grant (never granted: it waited to its end)
  q.scheduled = outcome.t_generate != 0 ? outcome.t_generate : outcome.t_granted != 0 ? outcome.t_granted : q.finished;
  q.prefix_cache = opts_.prefix_cache_bytes != 0;
  m->finished(q);
  if (!impl_->batch) m->set_kv_usage(0);
}

void Server::meter_failed(bool gone) {
  if (!impl_->metrics) return;
  impl_->metrics->failed(gone ? "abort" : "error");
  if (!impl_->batch) impl_->metrics->set_kv_usage(0);
}

// vLLM's /tokenize: {"prompt": text} as /v1/completions reads it, or {"messages": [...]} rendered as
// /v1/chat/completions renders them (the same parse, roles, template and kwargs) - the ids a request would prefill.
// The prompt always ends with the assistant turn's start: add_generation_prompt false and continue_final_message are
// refused.
void Server::you_make_me_wanna_meow(const httplib::Request& request, httplib::Response& response) {
  try {
    const nlohmann::json body = nlohmann::json::parse(request.body, nullptr, /*allow_exceptions=*/false);
    if (!body.is_object()) throw BadRequest("request body must be a JSON object");
    if (body.contains("add_generation_prompt") && body.at("add_generation_prompt") == false)
      throw BadRequest("add_generation_prompt false is not supported: the prompt always ends with the assistant "
                       "turn's start, as a chat request's does");
    if (body.contains("continue_final_message") && body.at("continue_final_message") == true)
      throw BadRequest("continue_final_message is not supported: the prompt always ends with the assistant turn's "
                       "start, as a chat request's does");
    const Request parsed = parse_request(request.body, body.contains("messages"));
    const uint32_t max_len = impl_->batch ? impl_->batch->max_len() : deps_.engine.max_len();
    std::vector<uint32_t> ids;
    std::vector<std::string> images;
    {
      std::lock_guard<std::mutex> lock(impl_->prompt_mutex);
      std::vector<PromptPiece> pieces;
      const std::string prompt = render_prompt(parsed, pieces, images);
      ids = pieces.empty() ? deps_.tok.encode(prompt) : deps_.tok.encode_pieces(pieces, /*reuse=*/false);
    }
    // each image's tokens from its header: nothing is decoded, no tower runs
    std::vector<VisionIface::Probe> probes;
    ids = probe_images(ids, images, max_len, probes);
    response.set_content(nlohmann::json{{"count", ids.size()}, {"max_model_len", max_len}, {"tokens", ids}}.dump(),
                         "application/json");
  } catch (const BadRequest& error) {
    response.status = 400;
    response.set_content(error_body(error.what(), "invalid_request_error"), "application/json");
  } catch (const std::exception& error) {
    response.status = 500;
    response.set_content(server_error(error), "application/json");
  }
}

// vLLM's /detokenize: {"tokens": [ids]} -> {"prompt": text}, special tokens kept (the text the ids are).
void Server::you_make_me_wanna_hiss(const httplib::Request& request, httplib::Response& response) {
  try {
    const nlohmann::json body = nlohmann::json::parse(request.body, nullptr, /*allow_exceptions=*/false);
    if (!body.is_object()) throw BadRequest("request body must be a JSON object");
    if (!body.contains("tokens") || !body.at("tokens").is_array()) throw BadRequest("tokens must be an array of ids");
    const uint32_t vocab = deps_.tok.vocab_used();
    std::vector<uint32_t> ids;
    for (const nlohmann::json& id : body.at("tokens")) {
      if (!id.is_number_integer() || id.get<int64_t>() < 0 || id.get<int64_t>() >= vocab)
        throw BadRequest("tokens must be ids in [0, " + std::to_string(vocab) + "), got " + id.dump());
      ids.push_back(id.get<uint32_t>());
    }
    response.set_content(nlohmann::json{{"prompt", deps_.tok.decode(ids)}}.dump(), "application/json");
  } catch (const BadRequest& error) {
    response.status = 400;
    response.set_content(error_body(error.what(), "invalid_request_error"), "application/json");
  } catch (const std::exception& error) {
    response.status = 500;
    response.set_content(server_error(error), "application/json");
  }
}

bool is_loopback(const std::string& address) {
  const std::string v4 = address.starts_with("::ffff:") ? address.substr(7) : address;
  return address == "::1" || v4.starts_with("127.");
}

// The settings of the server's own options (Reconfigure's comment): applied to opts_ or refused into `done`, and taken
// out of `settings`. Values as on the command line: a string or a non-negative integer, spec-fixed-k also true / false.
void Server::own_settings(nlohmann::json& settings, Reconfigured& done) {
  const bool several = impl_->batch != nullptr;
  const auto take = [&settings](const char* key) {
    std::optional<nlohmann::json> v;
    if (settings.contains(key)) {
      v = settings.at(key);
      settings.erase(key);
    }
    return v;
  };
  // "auto" (std::nullopt), a whole number, or no value (`ok` false)
  const auto number = [](const nlohmann::json& v, bool& ok) -> std::optional<uint64_t> {
    ok = true;
    if (v.is_number_unsigned() || (v.is_number_integer() && v.get<int64_t>() >= 0)) return v.get<uint64_t>();
    const std::string s = v.is_string() ? v.get<std::string>() : std::string();
    if (s == "auto") return std::nullopt;
    if (s.empty() || s.size() > 9 || s.find_first_not_of("0123456789") != std::string::npos) ok = false;
    return ok ? std::optional<uint64_t>(std::stoull(s)) : std::nullopt;
  };
  const auto gib = [](size_t bytes) { return std::to_string(bytes >> 30); };
  if (const auto v = take("prefix-cache-gb")) {
    bool ok = false;
    const std::optional<uint64_t> gb = number(*v, ok);
    const size_t bytes = gb ? size_t(*gb) << 30 : impl_->prefix_bytes_started;
    if (!ok || (gb && *gb > (size_t(1) << 20))) {
      done.refused.push_back({"prefix-cache-gb", "expects auto or a whole number of GiB, as on the command line"});
    } else if (bytes > impl_->prefix_bytes_started) {
      done.refused.push_back(
          {"prefix-cache-gb", impl_->prefix_bytes_started == 0
                                  ? std::string("this server started with the prefix cache off and set aside no pinned "
                                                "host memory for it; a cache needs a restart")
                                  : "this server set aside " + gib(impl_->prefix_bytes_started) +
                                        " GiB of pinned host memory at startup; a larger cache needs a restart"});
    } else {
      if (bytes != opts_.prefix_cache_bytes) done.applied.push_back({"prefix-cache-gb", gib(opts_.prefix_cache_bytes), gib(bytes)});
      opts_.prefix_cache_bytes = bytes;
    }
  }
  if (const auto v = take("prefix-cache-disk-gb")) {
    bool ok = false;
    const std::optional<uint64_t> gb = number(*v, ok);
    const size_t bytes = gb ? size_t(*gb) << 30 : impl_->disk_cap_started;
    if (impl_->disk_cap_started == 0) {
      done.refused.push_back({"prefix-cache-disk-gb", "this server started without --prefix-cache-disk; the disk tier needs a "
                                                       "restart"});
    } else if (!ok || (gb && (*gb == 0 || *gb > (size_t(1) << 20)))) {
      done.refused.push_back({"prefix-cache-disk-gb", "expects auto or a whole number of GiB above 0, as on the command line"});
    } else {
      if (bytes != opts_.prefix_disk.cap_bytes)
        done.applied.push_back({"prefix-cache-disk-gb", gib(opts_.prefix_disk.cap_bytes), gib(bytes)});
      opts_.prefix_disk.cap_bytes = bytes;
      opts_.prefix_disk.cap_why = "reconfigured";
    }
  }
  const std::string one_at_a_time = "switches in place on a server of several requests only; this one serves one at a "
                                    "time";
  if (const auto v = take("prefill-chunk")) {
    bool ok = false;
    const std::optional<uint64_t> rows = number(*v, ok);
    std::string why = !several ? one_at_a_time
                      : !ok || (rows && *rows == 0) ? "expects auto or a number of prompt rows"
                      : rows ? prefill_chunk_refusal(uint32_t(*rows), *impl_->batch) : std::string();
    if (!why.empty()) {
      done.refused.push_back({"prefill-chunk", why});
    } else {
      const uint32_t to = rows ? uint32_t(*rows) : 0;
      const auto name = [](uint32_t r) { return r != 0 ? std::to_string(r) : std::string("auto"); };
      if (to != opts_.prefill_chunk) done.applied.push_back({"prefill-chunk", name(opts_.prefill_chunk), name(to)});
      opts_.prefill_chunk = to;
    }
  }
  if (const auto v = take("spec-fixed-k")) {
    const std::string s = v->is_string() ? v->get<std::string>() : std::string();
    const bool on = (v->is_boolean() && v->get<bool>()) || s == "true" || s == "on";
    const bool off = (v->is_boolean() && !v->get<bool>()) || s == "false" || s == "off";
    if (!several) {
      done.refused.push_back({"spec-fixed-k", one_at_a_time});
    } else if (!on && !off) {
      done.refused.push_back({"spec-fixed-k", "expects true or false (on / off)"});
    } else {
      const auto name = [](bool b) { return std::string(b ? "on" : "off"); };
      if (on != opts_.mtp_adaptive.fixed) done.applied.push_back({"spec-fixed-k", name(opts_.mtp_adaptive.fixed), name(on)});
      opts_.mtp_adaptive.fixed = on;
    }
  }
}

// POST /v1/control/reconfigure: the request takes its turn in the queue (the requests before it finish, those after it
// wait), the settings are applied, the server's speculative state is derived again and the prefix cache emptied - as
// a server started with the new settings would begin - and one line on the log says what changed. On a server of
// several requests every slot also goes back to the state the load left (the engine's reset_to_load) and the scheduler
// starts again over the new settings.
void Server::reconfigure(const httplib::Request& request, httplib::Response& response) {
  const auto refuse = [&response](int status, const std::string& message, const char* type) {
    response.status = status;
    response.set_content(error_body(message, type), "application/json");
  };
  if (!is_loopback(request.remote_addr))
    return refuse(403, "reconfigure answers clients on this machine only (a loopback address)", "permission_error");
  nlohmann::json body = nlohmann::json::parse(request.body, nullptr, /*allow_exceptions=*/false);
  if (!body.is_object())
    return refuse(400, "request body must be a JSON object of settings named as the flags, e.g. {\"spec\": \"off\"}",
                  "invalid_request_error");
  if (!opts_.reconfigure)
    return refuse(409, "this server switches no setting in place; restart it with the new flags", "invalid_request_error");
  uint64_t ticket = 0;
  if (impl_->batch) {
    (void)batch_turn(/*if_idle=*/false);
  } else {
    (void)acquire(ticket, /*queue=*/false);
    wait_stored();
  }
  try {
    Reconfigured own;
    own_settings(body, own);
    const bool fixed = opts_.mtp_adaptive.fixed;   // the callback's speculative options leave --spec-fixed-k as set
    Reconfigured done = opts_.reconfigure(body, opts_);
    opts_.mtp_adaptive.fixed = fixed;
    done.applied.insert(done.applied.end(), own.applied.begin(), own.applied.end());
    done.refused.insert(done.refused.end(), own.refused.begin(), own.refused.end());
    if (!done.applied.empty()) {
      impl_->lookup.clear();
      impl_->lookup_history.clear();
      impl_->draft_calib = DraftCalib{};
      if (impl_->batch) {
        restart_scheduler();
      } else {
        configure_spec();
        impl_->prefix.reset();
        impl_->prefix = over_disk(disk_of(opts_), true, impl_->disk_off, [&](const DiskConfig* disk) {
          return std::make_unique<PrefixSession>(deps_.engine, opts_.prefix_cache_bytes, opts_.prefix_alloc, disk);
        });
      }
      std::string what;
      for (const Change& c : done.applied)
        what += (what.empty() ? "" : ", ") + std::format("--{} {} -> {}", c.setting, c.from, c.to);
      const char* after = impl_->batch ? (opts_.prefix_cache_bytes ? " (every slot as loaded, the prefix cache empty)"
                                                                   : " (every slot as loaded)")
                                       : (opts_.prefix_cache_bytes ? " (the prefix cache starts empty)" : "");
      std::print(stderr, "b70-serve: reconfigured in place: {}{}\n", what, after);
      std::fflush(stderr);
    }
    nlohmann::json answer = json_struct::write(done);
    if (!done.applied.empty() && !impl_->disk_off.empty()) answer["warning"] = impl_->disk_off;
    response.set_content(answer.dump(), "application/json");
  } catch (const std::exception& error) {
    refuse(500, error.what(), "server_error");
  }
  if (impl_->batch) end_turn();
  else release();
}

// POST /v1/control/reset: the server as just loaded - the engine's reset_to_load (its sequence, its load plan; with
// several requests every slot's), the prefix cache emptied, prompt lookup's history and the drafter's calibration
// cleared - so a timed run starts cold without a reload. Refused while a request runs or waits (it would lose its
// state).
void Server::reset_to_load(const httplib::Request& request, httplib::Response& response) {
  const auto refuse = [&response](int status, const std::string& message, const char* type) {
    response.status = status;
    response.set_content(error_body(message, type), "application/json");
  };
  if (!is_loopback(request.remote_addr))
    return refuse(403, "reset answers clients on this machine only (a loopback address)", "permission_error");
  const char* running = "a request is running; reset once it has finished";
  if (impl_->batch) {
    if (!batch_turn(/*if_idle=*/true)) return refuse(409, running, "invalid_request_error");
  } else {
    std::lock_guard<std::mutex> lock(impl_->state_mutex);
    if (impl_->next_ticket != impl_->serving) return refuse(409, running, "invalid_request_error");
    ++impl_->next_ticket;   // this call's turn: a request arriving now waits for it
  }
  if (!impl_->batch) wait_stored();
  try {
    const bool disk = disk_of(opts_) != nullptr;
    if (impl_->batch) {
      if (disk && impl_->slot_cache) impl_->slot_cache->cache().forget_disk();
      restart_scheduler();
    } else {
      deps_.engine.reset_to_load();
      configure_spec();
      impl_->lookup.clear();
      impl_->lookup_history.clear();
      impl_->draft_calib = DraftCalib{};
      if (disk && impl_->prefix->cache()) impl_->prefix->cache()->forget_disk();
      impl_->prefix.reset();
      impl_->prefix = over_disk(disk_of(opts_), true, impl_->disk_off, [&](const DiskConfig* disk) {
        return std::make_unique<PrefixSession>(deps_.engine, opts_.prefix_cache_bytes, opts_.prefix_alloc, disk);
      });
    }
    std::print(stderr, "b70-serve: reset to the loaded state (the prefix cache starts empty{})\n",
               disk ? ", its disk copies deleted" : "");
    std::fflush(stderr);
    nlohmann::json answer = {{"status", "reset"}};
    if (!impl_->disk_off.empty()) answer["warning"] = impl_->disk_off;
    response.set_content(answer.dump(), "application/json");
  } catch (const std::exception& error) {
    refuse(500, error.what(), "server_error");
  }
  if (impl_->batch) end_turn();
  else release();
}

void Server::handle(const httplib::Request& request, httplib::Response& response, bool chat) {
  const double t_start = steady_seconds();
  Request parsed;
  try {
    parsed = parse_request(request.body, chat, opts_.sampling_defaults.value_or(Sampling{}));
    // generation_config.json's stop_strings beside the request's own stop.
    for (const std::string& s : opts_.stop_strings)
      if (!s.empty() && std::find(parsed.stop.begin(), parsed.stop.end(), s) == parsed.stop.end()) parsed.stop.push_back(s);
  } catch (const BadRequest& error) {
    response.status = 400;
    response.set_content(error_body(error.what(), "invalid_request_error"), "application/json");
    return;
  }
  if (impl_->batch) {   // up to slots() requests at once
    handle_batched(request, response, parsed, t_start);
    return;
  }

  uint64_t ticket = 0;
  if (!acquire(ticket)) {
    response.status = 503;
    response.set_content(error_body("server busy: " + std::to_string(ticket) + " requests queued",
                                    "server_overloaded"),
                         "application/json");
    return;
  }

  if (!parsed.stream) {
    try {
      SessionLookup::Request store_request(opts_.session_lookup.get());
      const Outcome outcome = generate(parsed, store_request.store(), [](const Delta&) {},
                                       [&] { return stopping() || request.is_connection_closed(); });
      meter(parsed, t_start, outcome);
      log_request(parsed.chat, request.body, t_start, outcome);
      record_session(outcome);
      const auto* prompt_ids = parsed.return_token_ids ? &outcome.prompt_ids : nullptr;
      const auto* out_ids = parsed.return_token_ids ? &outcome.out_ids : nullptr;
      const std::string id = request_id(parsed.chat, ++impl_->next_id);
      log_guard(id, outcome);
      response.set_content(with_timings(completion_body(parsed, id, unix_time(), outcome.text,
                                                        outcome.finish_reason, outcome.usage, prompt_ids, out_ids,
                                                        parsed.chat ? &outcome.parsed : nullptr),
                                        timings_of(t_start, outcome.t_first_token, outcome.prompt_ids.size(), outcome.usage.cached_tokens, outcome.out_ids.size())),
                           "application/json");
      finish_request();
    } catch (const BadRequest& error) {
      response.status = 400;
      response.set_content(error_body(error.what(), "invalid_request_error"), "application/json");
    } catch (const std::exception& error) {
      meter_failed(dynamic_cast<const ClientGone*>(&error) != nullptr);
      response.status = 500;
      response.set_content(server_error(error), "application/json");
    }
    release();
    return;
  }

  response.set_header("Cache-Control", "no-cache");
  response.set_header("X-Accel-Buffering", "no");
  response.set_chunked_content_provider(
      "text/event-stream",
      [this, parsed, body = request.body, t_start, closed = request.is_connection_closed](
          size_t, httplib::DataSink& sink) mutable {
        const std::string id = request_id(parsed.chat, ++impl_->next_id);
        const uint64_t created = unix_time();
        bool alive = true;   // every frame written so far went out
        const auto write = [&sink, &alive](const std::string& frame) {
          alive = sink.write(frame.data(), frame.size()) && alive;
          return alive;
        };
        // The role frame goes out with the first delta, after prefill, as vLLM
        // sends it: clients time prefill to the first chunk with `choices`
        // (llama-benchy's est_ppt), so a frame before prefill reads as ~0 ms.
        // The first id's delta may be empty (its text held back or a tag): the
        // role frame still goes out with it.
        bool role_sent = !parsed.chat;
        bool ok = false;
        const auto send_role = [&] {
          if (role_sent) return;
          role_sent = true;
          (void)write(stream_frame_role(parsed, id, created));
        };
        SessionLookup::Request store_request(opts_.session_lookup.get());
        try {
          const Outcome outcome = generate(parsed, store_request.store(), [&](const Delta& d) {
            send_role();
            if (d.kind == Delta::Call) {
              (void)write(stream_frame_tool_call(parsed, id, created, d.call, d.index));
            } else if (d.text.empty()) {
            } else if (d.kind == Delta::Reasoning) {
              (void)write(stream_frame_reasoning(parsed, id, created, d.text));
            } else {
              (void)write(stream_frame_text(parsed, id, created, d.text));
            }
          }, [&] { return !alive || stopping() || closed(); });
          meter(parsed, t_start, outcome);
          send_role();
          (void)write(with_timings(stream_frame_finish(parsed, id, created, outcome.finish_reason), timings_of(t_start, outcome.t_first_token, outcome.prompt_ids.size(), outcome.usage.cached_tokens, outcome.out_ids.size())));
          if (parsed.include_usage) (void)write(stream_frame_usage(parsed, id, created, outcome.usage));
          log_guard(id, outcome);
          log_request(parsed.chat, body, t_start, outcome);
          record_session(outcome);
          ok = true;
        } catch (const BadRequest& error) {
          (void)write(std::string("data: ") +
                      error_body(error.what(), "invalid_request_error") + "\n\n");
        } catch (const std::exception& error) {
          meter_failed(dynamic_cast<const ClientGone*>(&error) != nullptr);
          (void)write(std::string("data: ") + server_error(error) + "\n\n");
        }
        (void)write(kDone);
        sink.done();
        // The next request renders and tokenizes its prompt while this one stores its request-end snapshot; it waits
        // for the store before it touches the engine (wait_stored).
        std::unique_lock<std::mutex> storing(impl_->store_mutex);
        release();
        if (ok) finish_request();
        return true;
      });
}


// ---- the scheduler path -------------------------------------------------------------------------------
//
// One request under server::Scheduler. The scheduler's tick thread runs generate_tail's per-id rules for it in
// on_token / on_done (the streamer, the stop strings, the tool-call parser, the repetition penalty's seen ids) -
// the same steps in the same order as the serial loop - and queues the deltas; the request's own HTTP thread waits
// for them and writes them out. A write that fails (the client is gone) cancels the request: its slot is free at
// the next tick. So does a closed connection seen while it waits (queued, prefilling, or not
// streamed - nothing written to fail).
struct Server::BatchedRun {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<Delta> deltas;   // mu
    bool done = false;          // mu
    // The tick thread's until done; the HTTP thread's after.
    Outcome out;
    Finish fin;
    SeenIds seen;
    std::unique_ptr<TextRouter> text;
    bool stopped = false;   // a stop string (or the loop guard) ended it
    uint32_t forced_left = 0;   // the close of the reasoning the scheduler is feeding: its ids still to come back
    std::string error;      // the end-of-request text rules threw (on_done): the request fails with it
    const char* kind = "none";   // the slot's prefix plan, read on the tick thread (PrefixSlots::last_kind)
    // --metrics: the last step that returned its ids (the inter-token latency); a speculative engine's steps come through
    // on_step, a plain one's are its ids
    double t_step = 0;
    bool stepped = false;
    // The scheduler's Job holds the callbacks, which hold this run: a weak reference back, no cycle.
    std::weak_ptr<Job> job;
    // One of Impl::runs from the submit until the run is gone (the scheduler and the HTTP thread both done with it).
    std::shared_ptr<void> counted;
};

std::shared_ptr<Server::BatchedRun> Server::submit_batched(const Request& r, const std::function<bool()>& gone) {
  using Run = BatchedRun;
  std::shared_ptr<SessionLookup::Request> store_request;
  if (opts_.session_lookup)
    store_request = std::make_shared<SessionLookup::Request>(opts_.session_lookup.get());
  auto run = std::make_shared<Run>();
  Outcome& outcome = run->out;
  std::string prompt;
  std::vector<std::string> images;
  std::vector<uint32_t> ids;
  {
    std::lock_guard<std::mutex> lock(impl_->prompt_mutex);
    std::vector<PromptPiece> pieces;
    prompt = render_prompt(r, pieces, images);
    ids = pieces.empty() ? deps_.tok.encode(prompt) : deps_.tok.encode_pieces(pieces, /*reuse=*/false);
  }
  // the images' headers are read outside the prompt lock: another request's prompt is not held behind them
  const uint32_t max_len = impl_->batch->max_len();
  std::vector<VisionIface::Probe> probes;
  (void)probe_images(ids, images, max_len, probes);
  {   // a control route's turn: wait for it before the images and the submit
    std::unique_lock<std::mutex> lock(impl_->state_mutex);
    impl_->queue_changed.wait(lock, [this] { return !impl_->turn; });
    ++impl_->runs;
  }
  run->counted = std::shared_ptr<void>(nullptr, [impl = impl_.get()](void*) {
    {
      std::lock_guard<std::mutex> lock(impl->state_mutex);
      --impl->runs;
    }
    impl->queue_changed.notify_all();
  });
  // An image request takes its place in the queue before its images are decoded, so a full queue refuses it (Busy)
  // before any image work, as it refuses a text request; the place is the submit's, or given back on the way out.
  Scheduler& sched = *impl_->sched;
  struct Place {
    Scheduler& s;
    bool held = false;
    ~Place() {
      if (held) s.give_place();
    }
  } place{sched};
  if (!images.empty() && !(place.held = sched.take_place()))
    throw Busy("server busy: " + std::to_string(sched.waiting()) + " requests queued");
  ImagePrompt ip = with_images(std::move(ids), images, probes, gone);
  outcome.prompt_ids = std::move(ip.ids);
  if (outcome.prompt_ids.empty()) throw BadRequest("prompt encodes to zero tokens");
  if (outcome.prompt_ids.size() + 1 > max_len) {
    throw BadRequest("prompt is " + std::to_string(outcome.prompt_ids.size()) +
                     " tokens; max_model_len is " + std::to_string(max_len));
  }
  outcome.usage.prompt_tokens = static_cast<uint32_t>(outcome.prompt_ids.size());
  outcome.finish_reason = "length";
  // The deltas queue for the request's HTTP thread (the run owns its router: a raw pointer back, no cycle).
  run->text = std::make_unique<TextRouter>(
      outcome, deps_.tok.streamer(),
      r.chat ? make_output_parser(opts_.chat_format, prompt, r.template_kwargs, r.tools) : nullptr, r.stop,
      [rp = run.get()](const Delta& d) {
        std::lock_guard<std::mutex> lock(rp->mu);
        rp->deltas.push_back(d);
        rp->cv.notify_all();
      });
  run->text->guard = make_guard(r, prompt);

  SchedRequest sr;
  sr.prompt = outcome.prompt_ids;
  sr.keys = std::move(ip.keys);
  sr.media = std::move(ip.media);
  sr.max_tokens = r.max_tokens.value_or(UINT32_MAX);
  sr.min_tokens = r.min_tokens;
  sr.ignore_eos = r.ignore_eos;
  sr.split_last = r.chat && opts_.prefix_split_last;
  sr.sampling = request_sampling(r, prompt, run->seen);
  if (store_request) sr.session_store = store_request->store();
  const bool penalised = sr.sampling.penalised();
  if (penalised) {
    for (uint32_t id : outcome.prompt_ids) run->seen.add(id);
    sr.sampling.penalise(run->seen);
  }
  const std::shared_ptr<Run> rp = run;   // the callbacks keep the run alive until the scheduler drops them
  const std::set<uint32_t>* eos = &impl_->eos;
  Metrics* const metrics = impl_->metrics.get();
  sr.on_token = [rp, eos, penalised, metrics](uint32_t id) {
    Outcome& o = rp->out;
    if (penalised) rp->seen.add_output(id);
    if (o.out_ids.empty() && o.t_first_token == 0) o.t_first_token = steady_seconds();
    if (metrics && rp->forced_left == 0 && (!rp->stepped || rp->t_step == 0)) {   // not the close's replayed ids
      const double now = steady_seconds();
      if (rp->t_step != 0) metrics->inter_token(now - rp->t_step);
      rp->t_step = now;
    }
    const bool is_eos = eos->count(id) != 0;
    o.out_ids.push_back(id);
    const bool forced = rp->forced_left > 0;
    rp->stopped = rp->text->push_id(id, is_eos, forced);
    if (forced && --rp->forced_left == 0 && rp->text->guard) rp->text->guard->end_forced();
    if (!rp->stopped && rp->text->verdict.kind == GuardVerdict::StopLoop) {   // the answer cycles: stop as truncated
      o.guard_notes.push_back(rp->text->verdict);
      rp->stopped = true;
    }
    return !rp->stopped;
  };
  // A speculative iteration's drafts verified and kept, for the loop guard (looping text is accepted almost whole) and
  // --metrics.
  sr.on_step = [rp, metrics](uint32_t drafted, uint32_t kept) {
    if (metrics) {
      metrics->spec_step(drafted, kept);
      rp->stepped = true;
      const double now = steady_seconds();
      if (rp->t_step != 0) metrics->inter_token(now - rp->t_step);
      rp->t_step = now;
    }
    if (rp->text->guard) rp->text->guard->step(drafted, kept);
  };
  // The reasoning is to end (a loop, or the thinking budget; before the first id with budget 0): the scheduler asks
  // for the close's ids, feeds them through the slot's decode replay and passes each to on_token above.
  sr.force_due = [rp] {
    const TextRouter& t = *rp->text;
    return t.guard && (t.verdict.kind == GuardVerdict::EndThinking || t.guard->close_due_at_start());
  };
  sr.take_forced = [this, rp](uint32_t room) -> std::vector<uint32_t> {
    TextRouter& t = *rp->text;
    GuardVerdict why = t.verdict;
    t.verdict = GuardVerdict{};
    if (why.kind != GuardVerdict::EndThinking) {
      why.kind = GuardVerdict::EndThinking;
      why.budget = true;
    }
    const std::vector<uint32_t>& ids = guard_close_ids(t.guard->tags().close_text);
    if (ids.empty() || ids.size() > room) {
      t.guard->give_up();
      return {};
    }
    rp->out.guard_notes.push_back(why);
    rp->forced_left = static_cast<uint32_t>(ids.size());
    return ids;
  };
  PrefixSlots* const slot_cache = impl_->slot_cache.get();
  sr.on_done = [rp, slot_cache, store_request = std::move(store_request)](const Finish& fin) mutable {
    Outcome& o = rp->out;
    rp->fin = fin;
    o.cancelled = fin.reason == Finish::Cancelled;
    o.t_granted = fin.granted;
    // done is set whatever the text rules below throw - the HTTP thread waits for it.
    try {
      if (slot_cache && fin.slot >= 0) rp->kind = plan_kind_name(slot_cache->last_kind(uint32_t(fin.slot)));
      if (fin.reason == Finish::Stop || fin.reason == Finish::Length) {
        const bool eos_stop = fin.reason == Finish::Stop && !rp->stopped;
        if (eos_stop) {
          o.finish_reason = "stop";
          if (o.t_first_token == 0) o.t_first_token = steady_seconds();   // the EOS was the first id
        }
        rp->text->finish(eos_stop);
      }
      o.usage.completion_tokens = static_cast<uint32_t>(o.out_ids.size());
      o.usage.cached_tokens = fin.cached_tokens;
      o.session_lookup = fin.session_lookup;
    } catch (const std::exception& e) {
      rp->error = e.what();
    } catch (...) {
      rp->error = "the request's end failed";
    }
    store_request.reset();
    std::lock_guard<std::mutex> lock(rp->mu);
    rp->done = true;
    rp->cv.notify_all();
  };

  std::shared_ptr<Job> job;   // the scheduler holds the run's callbacks until on_done
  try {
    job = sched.submit(std::move(sr), place.held);
  } catch (const std::invalid_argument& error) {
    throw BadRequest(error.what());
  }
  place.held = false;   // a placed request's submit took its place
  if (!job) throw Busy("server busy: " + std::to_string(sched.waiting()) + " requests queued");
  run->job = job;
  return run;
}

void Server::cancel_batched(BatchedRun& run) {
  if (std::shared_ptr<Job> job = run.job.lock()) impl_->sched->cancel(job);
}

Server::Outcome Server::wait_batched(BatchedRun& r, const std::function<bool(const Delta&)>& emit,
                                     const std::function<bool()>& gone) {
  BatchedRun* const run = &r;
  const Outcome& outcome = run->out;
  bool alive = true;
  for (;;) {
    std::deque<Delta> deltas;
    bool done = false;
    {
      std::unique_lock<std::mutex> lock(run->mu);
      run->cv.wait_for(lock, kClientPoll, [&] { return !run->deltas.empty() || run->done; });
      deltas.swap(run->deltas);
      done = run->done;
    }
    for (const Delta& d : deltas) {
      if (alive && !emit(d)) {
        alive = false;
        cancel_batched(*run);
      }
    }
    if (done) break;
    if (alive && gone()) {
      alive = false;
      cancel_batched(*run);
    }
  }
  const Finish& fin = run->fin;
  if (impl_->slot_cache) {
    std::print(stderr, "prefix: slot {:d} kind {} restart {:d} of {:d}\n", fin.slot, run->kind, fin.cached_tokens,
               outcome.prompt_ids.size());
    std::fflush(stderr);
  }
  if (fin.reason == Finish::Error) throw std::runtime_error(fin.error);
  if (!run->error.empty()) throw std::runtime_error(run->error);
  run->out.slot = fin.slot;
  return std::move(run->out);
}

void Server::handle_batched(const httplib::Request& request, httplib::Response& response, const Request& parsed,
                            double t_start) {
  // The submit comes first, as the serial server's acquire(): a full queue is a 503 before any stream starts. A
  // prompt the template or the length check refuses is a 400 - inside the stream for a streaming request, as the
  // serial server reports it.
  std::shared_ptr<BatchedRun> run;
  std::string refused;
  // received, not yet submitted: an idle pass engine holds a request submitted meanwhile for this one (prompts are
  // rendered and tokenized one at a time)
  const auto submit = [&] {
    Scheduler* const sched = impl_->sched.get();
    sched->incoming(1);
    const struct Submitted {
      Scheduler* s;
      ~Submitted() { s->incoming(-1); }
    } submitted{sched};
    return submit_batched(parsed, [&] { return stopping() || request.is_connection_closed(); });
  };
  try {
    run = submit();
  } catch (const Busy& error) {
    response.status = 503;
    response.set_content(error_body(error.what(), "server_overloaded"), "application/json");
    return;
  } catch (const BadRequest& error) {
    if (!parsed.stream) {
      response.status = 400;
      response.set_content(error_body(error.what(), "invalid_request_error"), "application/json");
      return;
    }
    refused = error.what();
  } catch (const std::exception& error) {   // gone while its images were encoded, or the tower failed (a device fault)
    meter_failed(dynamic_cast<const ClientGone*>(&error) != nullptr);
    response.status = 500;
    response.set_content(server_error(error), "application/json");
    return;
  }
  if (!parsed.stream) {
    try {
      const Outcome outcome = wait_batched(*run, [](const Delta&) { return true; },
                                           [&] { return stopping() || request.is_connection_closed(); });
      meter(parsed, t_start, outcome);
      log_request(parsed.chat, request.body, t_start, outcome);
      record_session(outcome);
      const auto* prompt_ids = parsed.return_token_ids ? &outcome.prompt_ids : nullptr;
      const auto* out_ids = parsed.return_token_ids ? &outcome.out_ids : nullptr;
      const std::string id = request_id(parsed.chat, ++impl_->next_id);
      log_guard(id, outcome);
      response.set_content(with_timings(completion_body(parsed, id, unix_time(), outcome.text, outcome.finish_reason,
                                                        outcome.usage, prompt_ids, out_ids,
                                                        parsed.chat ? &outcome.parsed : nullptr),
                                        timings_of(t_start, outcome.t_first_token, outcome.prompt_ids.size(),
                                                   outcome.usage.cached_tokens, outcome.out_ids.size())),
                           "application/json");
    } catch (const std::exception& error) {
      meter_failed(false);
      response.status = 500;
      response.set_content(server_error(error), "application/json");
    }
    return;
  }
  response.set_header("Cache-Control", "no-cache");
  response.set_header("X-Accel-Buffering", "no");
  response.set_chunked_content_provider(
      "text/event-stream",
      [this, parsed, run, refused, body = request.body, t_start, closed = request.is_connection_closed](
          size_t, httplib::DataSink& sink) mutable {
        const std::string id = request_id(parsed.chat, ++impl_->next_id);
        const uint64_t created = unix_time();
        const auto write = [&sink](const std::string& frame) { return sink.write(frame.data(), frame.size()); };
        bool role_sent = !parsed.chat;
        const auto send_role = [&] {
          if (role_sent) return true;
          role_sent = true;
          return write(stream_frame_role(parsed, id, created));
        };
        if (!run) {
          (void)write(std::string("data: ") + error_body(refused, "invalid_request_error") + "\n\n");
        } else {
          try {
            const Outcome outcome = wait_batched(*run, [&](const Delta& d) {
              bool ok = true;
              if (!d.text.empty() || d.kind == Delta::Call) ok = send_role();
              if (d.kind == Delta::Call) {
                ok = write(stream_frame_tool_call(parsed, id, created, d.call, d.index)) && ok;
              } else if (d.text.empty()) {
              } else if (d.kind == Delta::Reasoning) {
                ok = write(stream_frame_reasoning(parsed, id, created, d.text)) && ok;
              } else {
                ok = write(stream_frame_text(parsed, id, created, d.text)) && ok;
              }
              return ok;
            }, [&] { return stopping() || closed(); });
            meter(parsed, t_start, outcome);
            (void)send_role();
            (void)write(with_timings(stream_frame_finish(parsed, id, created, outcome.finish_reason), timings_of(t_start, outcome.t_first_token, outcome.prompt_ids.size(), outcome.usage.cached_tokens, outcome.out_ids.size())));
            if (parsed.include_usage) (void)write(stream_frame_usage(parsed, id, created, outcome.usage));
            log_guard(id, outcome);
            log_request(parsed.chat, body, t_start, outcome);
            record_session(outcome);
          } catch (const std::exception& error) {
            meter_failed(false);
            (void)write(std::string("data: ") + server_error(error) + "\n\n");
          }
        }
        (void)write(kDone);
        sink.done();
        return true;
      },
      // A client that left before the stream began never reaches the provider: its request is cancelled here
      // (a no-op once it finished).
      [this, run](bool) {
        if (run) cancel_batched(*run);
      });
}

}  // namespace server
