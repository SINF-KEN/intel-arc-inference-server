#pragma once
// A request's DFlash rounds timed by part on the host, for the request's summary line: the draft pass (and the
// stop's count), the verify by its rows, the check (the accept: greedy, or the sampled rows read and the
// acceptance), and the host time between one round's end and the next round's start (the server's per-id work,
// the scheduler, a commit's flush). Each part is the host's wait for it, as the round sees it.
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <print>

namespace cli {

struct RoundTimes {
  using Clock = std::chrono::steady_clock;
  static constexpr uint32_t kRows = 16;
  uint64_t rounds = 0;
  double draft_ms = 0, check_ms = 0, host_ms = 0;
  uint64_t host_n = 0;
  std::array<double, kRows + 1> verify_ms{};
  std::array<uint64_t, kRows + 1> verify_n{};
  Clock::time_point t{}, end{};
  uint32_t rows = 0;

  static double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
  }
  void begin() {
    t = Clock::now();
    if (end != Clock::time_point{}) {
      host_ms += ms(end, t);
      ++host_n;
    }
  }
  void drafted() {
    const Clock::time_point n = Clock::now();
    draft_ms += ms(t, n);
    t = n;
  }
  void verified(uint32_t m) {
    const Clock::time_point n = Clock::now();
    rows = m < kRows ? m : kRows;
    verify_ms[rows] += ms(t, n);
    ++verify_n[rows];
    t = n;
  }
  void checked() {
    end = Clock::now();
    check_ms += ms(t, end);
    ++rounds;
  }
  void print() const {
    if (rounds == 0) return;
    std::print(stderr, "; round ms: draft {:.3f}, check {:.3f}, host between rounds {:.3f} ({:d}), verify by rows",
               draft_ms / double(rounds), check_ms / double(rounds), host_n ? host_ms / double(host_n) : 0.0,
               (unsigned long long)host_n);
    for (uint32_t m = 1; m <= kRows; ++m)
      if (verify_n[m] > 0)
        std::print(stderr, " {:d}: {:.3f} ({:d})", m, verify_ms[m] / double(verify_n[m]),
                   (unsigned long long)verify_n[m]);
  }
};

}  // namespace cli
