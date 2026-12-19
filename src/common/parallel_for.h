#pragma once
// f(i) for every i in [0, n), each index once, on up to `threads` threads (0: half the hardware threads, one a core
// on a machine with two a core). The calls write disjoint outputs, so the result does not depend on the thread count.
// The first exception is rethrown once every thread has stopped. A thread the system cannot start now (std::
// system_error) is done without: the calling thread and those started share the work. With a ThreadBudget the call
// starts no more helper threads than the budget has free, the calling thread always working besides.
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <mutex>
#include <system_error>
#include <thread>
#include <vector>

namespace common {

// The helper threads the parallel_for calls given it may run between them at once - several requests' image work, so
// it leaves the host's other cores to the engine: a call takes what is free (up to its own count) and gives it back
// when it returns; with none free it runs on its calling thread alone.
class ThreadBudget {
 public:
  explicit ThreadBudget(unsigned helpers) : free_(helpers) {}
  unsigned take(unsigned want) {
    const std::lock_guard<std::mutex> lock(mu_);
    const unsigned got = std::min(want, free_);
    free_ -= got;
    return got;
  }
  void give(unsigned n) {
    const std::lock_guard<std::mutex> lock(mu_);
    free_ += n;
  }

 private:
  std::mutex mu_;
  unsigned free_;
};

template <class F>
void parallel_for(size_t n, unsigned threads, F&& f, ThreadBudget* budget = nullptr) {
  if (threads == 0) threads = std::max(1u, std::thread::hardware_concurrency() / 2);
  threads = unsigned(std::min<size_t>(threads, n));
  const unsigned helpers = threads > 1 ? (budget ? budget->take(threads - 1) : threads - 1) : 0;
  std::atomic<size_t> next{0};
  std::exception_ptr err;
  std::mutex err_mu;
  const auto run = [&] {
    for (size_t i; (i = next++) < n;) {
      try {
        f(i);
      } catch (...) {
        const std::lock_guard<std::mutex> g(err_mu);
        if (!err) err = std::current_exception();
        next = n;
      }
    }
  };
  std::vector<std::thread> pool;
  pool.reserve(helpers);
  for (unsigned t = 0; t < helpers; ++t) {
    try {
      pool.emplace_back(run);
    } catch (const std::system_error&) {   // no thread now: the ones started do the work
      break;
    }
  }
  run();
  for (std::thread& t : pool) t.join();
  if (budget) budget->give(helpers);
  if (err) std::rethrow_exception(err);
}

}  // namespace common
