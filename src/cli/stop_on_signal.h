#pragma once
// b70-serve's SIGINT / SIGTERM. The handler only writes the signal's number to a pipe (async-signal-safe); a thread
// reads it and runs the stop (cancel every request, stop listening), which locks and joins and so never runs inside a
// handler. A second signal ends the process at once (_exit), whatever the first one's stop is still waiting for.
#include <atomic>
#include <csignal>
#include <functional>
#include <stdexcept>
#include <thread>
#include <utility>

#include <unistd.h>

namespace cli {

class StopOnSignal {
 public:
  // `stop(signal)` runs on the thread, once, at the first SIGINT or SIGTERM while this object lives (one at a time).
  explicit StopOnSignal(std::function<void(int)> stop) : stop_(std::move(stop)) {
    int fds[2];
    if (::pipe(fds) != 0) throw std::runtime_error("StopOnSignal: pipe() failed");
    read_fd_ = fds[0];
    write_fd_ = fds[1];
    signals_ = 0;
    thread_ = std::thread([this] {
      unsigned char sig = 0;
      while (::read(read_fd_, &sig, 1) < 0) {
      }
      if (sig != 0) stop_(sig);
    });
    struct sigaction sa = {};
    sa.sa_handler = on_signal;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, &old_int_);
    sigaction(SIGTERM, &sa, &old_term_);
  }
  ~StopOnSignal() {
    sigaction(SIGINT, &old_int_, nullptr);
    sigaction(SIGTERM, &old_term_, nullptr);
    const unsigned char wake = 0;   // the thread's end when no signal came (a byte after a signal is never read)
    (void)!::write(write_fd_, &wake, 1);
    thread_.join();
    ::close(write_fd_);
    ::close(read_fd_);
  }
  StopOnSignal(const StopOnSignal&) = delete("restores what it changed when it ends; one per scope");
  StopOnSignal& operator=(const StopOnSignal&) = delete("restores what it changed when it ends; one per scope");

 private:
  static_assert(std::atomic<int>::is_always_lock_free, "the handler's counter must be lock-free");
  static void on_signal(int sig) {
    if (signals_.fetch_add(1) != 0) _exit(128 + sig);
    const unsigned char b = static_cast<unsigned char>(sig);
    (void)!::write(write_fd_, &b, 1);
  }
  static inline int write_fd_ = -1;
  static inline std::atomic<int> signals_{0};

  std::function<void(int)> stop_;
  int read_fd_ = -1;
  std::thread thread_;
  struct sigaction old_int_ = {}, old_term_ = {};
};

}  // namespace cli
