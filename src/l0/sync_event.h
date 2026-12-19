#pragma once
#include <cstdint>
#include <vector>
#include "l0/context.h"

namespace l0 {
// pipeline parallel, the hand-off: one event that a list on one
// device signals and a list on another device waits on. Its own pool of one slot, created
// for every device in `devices` (all views of one context - l0::Context's view
// constructor), HOST_VISIBLE so the host can reset it before a step, query it, and signal
// it to release a waiting list after a timeout. Signal and wait scopes are HOST: the event
// crosses devices, so its signal must be visible beyond the signalling device. The pool is
// also flagged IPC, only to keep the driver from turning the event counter-based (the .cc).
//
// Unlike l0::Event (a kernel-timestamp observer nothing waits on), this event IS waited
// on: it orders device 1's list after device 0's hand-off. The host resets it before each
// step; nothing on either list resets it, so a replayed pair of lists needs no device-side
// reset and no counter.
class SyncEvent {
 public:
  SyncEvent(Context& ctx, const std::vector<const Context*>& devices);
  ~SyncEvent();
  SyncEvent(const SyncEvent&) = delete("owns a Level Zero handle it destroys; pass it by reference");
  SyncEvent& operator=(const SyncEvent&) = delete("owns a Level Zero handle it destroys; pass it by reference");

  void host_reset();         // zeEventHostReset
  void host_signal();        // zeEventHostSignal: releases a list waiting on it
  // zeEventHostSynchronize with a bound - true once signalled, false when
  // `timeout_ns` passed first (the event is left as it is). The prefill pipeline's host
  // waits on a device's per-chunk done event this way, never without a bound.
  bool host_wait(uint64_t timeout_ns) const;
  ze_event_handle_t handle() const { return e_; }

 private:
  ze_event_pool_handle_t pool_ = nullptr;
  ze_event_handle_t e_ = nullptr;
};

// tensor parallel prefill: `count` events of SyncEvent's kind in ONE pool - a chunk pair's crossings need
// ~1000 (each unit's ready and sent, per card and chunk), too many for a pool each. The same flags (host-visible,
// IPC so the driver keeps them plain events), the same scopes; created for every device in `devices`.
class SyncEventPool {
 public:
  SyncEventPool(Context& ctx, const std::vector<const Context*>& devices, uint32_t count);
  ~SyncEventPool();
  SyncEventPool(const SyncEventPool&) = delete("owns a Level Zero handle it destroys; pass it by reference");
  SyncEventPool& operator=(const SyncEventPool&) = delete("owns a Level Zero handle it destroys; pass it by reference");

  uint32_t size() const { return uint32_t(e_.size()); }
  ze_event_handle_t handle(uint32_t i) const { return e_.at(i); }
  void host_reset(uint32_t i);
  void host_signal(uint32_t i);
  bool signalled(uint32_t i) const;
  bool host_wait(uint32_t i, uint64_t timeout_ns) const;   // SyncEvent::host_wait's, for event i

 private:
  ze_event_pool_handle_t pool_ = nullptr;
  std::vector<ze_event_handle_t> e_;
};
}  // namespace l0
