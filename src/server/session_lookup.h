#pragma once

#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <thread>

#include "server/session_record.h"
#include "server/session_store.h"

namespace server {

// Holds the shared directory lock for the server's lifetime and refreshes one reader between requests.
class SessionLookup {
 public:
  SessionLookup(std::string vocab, SessionEncode encode);
  ~SessionLookup();

  class Request {
   public:
    explicit Request(SessionLookup* owner);
    ~Request();
    Request(const Request&) = delete("counts itself in its SessionLookup until it ends; pass it by reference");
    Request& operator=(const Request&) = delete("counts itself in its SessionLookup until it ends; pass it by reference");
    const std::shared_ptr<SessionStore>& store() const { return store_; }

   private:
    SessionLookup* owner_;
    std::shared_ptr<SessionStore> store_;
  };

  void start();
  const std::string& dir() const { return directory_.dir(); }
  std::string description() const;

 private:
  void run();
  void checkpoint();
  bool reopen();
  using Clock = std::chrono::steady_clock;

  std::string vocab_;
  SessionDirectory directory_;
  SessionEncode encode_;
  mutable std::mutex mutex_;
  std::condition_variable wake_;
  size_t active_ = 0;
  bool working_ = false, stop_ = false;
  Clock::time_point idle_since_ = Clock::now();
  std::shared_ptr<SessionStore> store_;
  std::thread worker_;
};

}  // namespace server
