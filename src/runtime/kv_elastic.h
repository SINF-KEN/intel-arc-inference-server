#pragma once
// the KV page pool's growth into the expert cache, device-free and header-only. The pool's
// tensors (each QSA layer's K and V, their scales, its compressed keys, the MTP head's) are address ranges reserved
// for the pool at its ceiling; each is a slice that a page of the pool fills page_bytes of, page p at va + p x
// page_bytes. The pages come in units of seg_pages() pages, and each unit of each slice is one physical object of the
// card's memory, mapped whole. The first base() pages are mapped there from the start. The rest are the segments: at
// the start every segment sits in the expert arena (one more reserved range, segment j at segment(j), its objects
// back to back) where the expert tier copies experts into it; borrow() moves the next segment's objects out of the
// arena onto the pool's next unit, give_back() moves the last borrowed one back. The same physical memory either way
// and nothing copied: the pool's pages keep their addresses, the kernels read them through the same tensors.
//
// Which segment goes: the last one not borrowed (the tier places experts in segment order, so the last holds the
// least routed); which comes back: the last borrowed one (the pool's highest pages, which it hands out last). The
// caller points every table row out of a segment before borrow() unmaps it, and copies experts in again after
// give_back() maps it back (runtime/qwen4exp/qwen4exp_prefill.h, Q4LendState's segments): give_back_segment takes
// the pages out of the pool first, and SegmentReturns copies the experts in beside decode.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "l0/virtual_memory.h"

namespace runtime {

// The fewest pages (a power of two, at most `max`) of a unit in which every slice's share - page_bytes[i] a page - is
// a whole number of the virtual memory's pages (`vm_page(bytes)`: the alignment an object of `bytes` needs). 0 when
// none up to `max` is.
inline uint32_t seg_pages(const std::vector<size_t>& page_bytes, const std::function<size_t(size_t)>& vm_page,
                          uint32_t max = 64) {
  for (uint32_t s = 1; s <= max; s *= 2) {
    bool whole = true;
    for (const size_t b : page_bytes) whole = whole && (b * s) % vm_page(b * s) == 0;
    if (whole) return s;
  }
  return 0;
}

// A run of the pool that each page fills: page p at va + p x page_bytes.
struct KvSlice {
  uint8_t* va = nullptr;
  size_t page_bytes = 0;
};

class ElasticKv {
 public:
  // `slices` reserved for ceiling() pages each; `base` a multiple of `seg`. Maps the base pages, makes every
  // segment's objects and maps them into the arena. Throws when a unit of a slice is not whole pages of the virtual
  // memory or a slice starts off them (naming the slice and the driver's page).
  ElasticKv(l0::VmOps& vm, std::vector<KvSlice> slices, uint32_t base, uint32_t seg, uint32_t segments)
      : vm_(vm), slices_(std::move(slices)), base_(base), seg_(seg), segments_(segments) {
    if (seg_ == 0 || base_ % seg_ != 0 || slices_.empty())
      throw std::invalid_argument("ElasticKv: the base pages are not whole segments of " + std::to_string(seg_) +
                                  " pages, or no slice");
    for (size_t i = 0; i < slices_.size(); ++i) {
      const size_t bytes = unit_bytes(i), page = vm_.page_size(bytes);
      page_.push_back(page);
      if (bytes % page != 0 || reinterpret_cast<uintptr_t>(slices_[i].va) % page != 0)
        throw std::runtime_error("ElasticKv: slice " + std::to_string(i) + "'s " + std::to_string(seg_) + "-page unit (" +
                                 std::to_string(bytes) + " B) or its start is not whole pages of the driver's " +
                                 std::to_string(page) + "-byte virtual memory page");
    }
    // the arena's objects by alignment, largest first, so they lie back to back
    order_.resize(slices_.size());
    std::iota(order_.begin(), order_.end(), size_t(0));
    std::stable_sort(order_.begin(), order_.end(), [&](size_t a, size_t b) { return page_[a] > page_[b]; });
    off_.assign(slices_.size(), 0);
    size_t at = 0, top = 0;
    for (const size_t i : order_) {
      at = (at + page_[i] - 1) / page_[i] * page_[i];
      off_[i] = at;
      at += unit_bytes(i);
      top = std::max(top, page_[i]);
    }
    used_ = at;
    stride_ = (at + top - 1) / top * top;
    try {
      for (uint32_t u = 0; u < base_ / seg_; ++u) {
        base_objs_.push_back(make_unit());
        map_kv(u, base_objs_.back());
      }
      if (segments_ != 0) {
        arena_bytes_ = size_t(segments_) * stride_;
        arena_ = static_cast<uint8_t*>(vm_.reserve(arena_bytes_));
      }
      for (uint32_t j = 0; j < segments_; ++j) {
        seg_objs_.push_back(make_unit());
        map_arena(j);
      }
    } catch (...) {
      teardown();
      throw;
    }
  }
  ~ElasticKv() { teardown(); }
  ElasticKv(const ElasticKv&) = delete("owns physical memory and its mappings");
  ElasticKv& operator=(const ElasticKv&) = delete("owns physical memory and its mappings");

  uint32_t seg_pages() const { return seg_; }
  uint32_t segments() const { return segments_; }
  uint32_t borrowed() const { return borrowed_; }
  uint32_t base() const { return base_; }
  uint32_t pages() const { return base_ + borrowed_ * seg_; }
  uint32_t ceiling() const { return base_ + segments_ * seg_; }
  // Segment j's runs in the arena while it is there (its objects mapped back to back: one run, or one a gap apart).
  std::vector<std::pair<void*, size_t>> segment_runs(uint32_t j) const {
    std::vector<std::pair<void*, size_t>> r;
    for (const size_t i : order_) {
      uint8_t* p = arena_ + size_t(j) * stride_ + off_[i];
      if (!r.empty() && static_cast<uint8_t*>(r.back().first) + r.back().second == p) r.back().second += unit_bytes(i);
      else r.push_back({p, unit_bytes(i)});
    }
    return r;
  }
  size_t segment_bytes() const { return used_; }   // a segment's memory (its objects)
  // The segment the next borrow takes.
  uint32_t next() const { return segments_ - 1 - borrowed_; }
  // The next segment leaves the arena and backs the pages [pages(), pages() + seg_pages()); returns its index. The
  // caller has moved every reader out of it.
  uint32_t borrow() pre(borrowed() < segments()) {
    const uint32_t j = next();
    unmap_arena(j);
    map_kv(pages() / seg_, seg_objs_[j]);
    ++borrowed_;
    return j;
  }
  // The last borrowed segment leaves the pages [pages() - seg_pages(), pages()) (none in use: the caller's) and goes
  // back to the arena, holding nothing until the caller copies experts in; returns its index.
  uint32_t give_back() pre(borrowed() > 0) {
    --borrowed_;
    const uint32_t j = next();
    unmap_kv(pages() / seg_);
    map_arena(j);
    return j;
  }
  // The pool's bytes backed now (every slice at pages()).
  size_t kv_bytes() const {
    size_t n = 0;
    for (const KvSlice& s : slices_) n += s.page_bytes * pages();
    return n;
  }
  // Pages [first, first + n) of every slice, as (address, bytes) runs.
  std::vector<std::pair<void*, size_t>> runs(uint32_t first, uint32_t n) const {
    std::vector<std::pair<void*, size_t>> r;
    for (const KvSlice& s : slices_) r.push_back({s.va + size_t(first) * s.page_bytes, size_t(n) * s.page_bytes});
    return r;
  }

 private:
  size_t unit_bytes(size_t i) const { return size_t(seg_) * slices_[i].page_bytes; }
  std::vector<void*> make_unit() {
    std::vector<void*> objs;
    try {
      for (size_t i = 0; i < slices_.size(); ++i) objs.push_back(vm_.create(unit_bytes(i)));
    } catch (...) {
      for (void* o : objs) vm_.destroy(o);
      throw;
    }
    return objs;
  }
  // Each maps a unit's objects whole; a failure part way unmaps those it mapped and rethrows.
  void map_all(const std::function<void*(size_t)>& va, const std::vector<void*>& objs) {
    size_t i = 0;
    try {
      for (; i < slices_.size(); ++i) vm_.map(va(i), unit_bytes(i), objs[i]);
    } catch (...) {
      while (i-- > 0) vm_.unmap(va(i), unit_bytes(i));
      throw;
    }
  }
  void map_kv(uint32_t unit, const std::vector<void*>& objs) {
    map_all([&](size_t i) -> void* { return slices_[i].va + size_t(unit) * unit_bytes(i); }, objs);
    mapped_kv_ = std::max(mapped_kv_, unit + 1);
  }
  void unmap_kv(uint32_t unit) {
    for (size_t i = 0; i < slices_.size(); ++i) vm_.unmap(slices_[i].va + size_t(unit) * unit_bytes(i), unit_bytes(i));
    mapped_kv_ = unit;
  }
  void map_arena(uint32_t j) {
    map_all([&](size_t i) -> void* { return arena_ + size_t(j) * stride_ + off_[i]; }, seg_objs_[j]);
  }
  void unmap_arena(uint32_t j) {
    for (size_t i = 0; i < slices_.size(); ++i) vm_.unmap(arena_ + size_t(j) * stride_ + off_[i], unit_bytes(i));
  }
  // Everything unmapped, destroyed and released, each call on its own: a driver error here is swallowed (the
  // destructor's path, and a constructor's that failed part way).
  void teardown() noexcept {
    const auto quiet = [](auto&& f) {
      try {
        f();
      } catch (...) {
      }
    };
    for (uint32_t u = mapped_kv_; u-- > 0;)
      for (size_t i = 0; i < slices_.size(); ++i)
        quiet([&] { vm_.unmap(slices_[i].va + size_t(u) * unit_bytes(i), unit_bytes(i)); });
    for (uint32_t j = 0; j < seg_objs_.size() && j + borrowed_ < segments_; ++j)
      for (size_t i = 0; i < slices_.size(); ++i)
        quiet([&] { vm_.unmap(arena_ + size_t(j) * stride_ + off_[i], unit_bytes(i)); });
    for (auto* objs : {&base_objs_, &seg_objs_})
      for (const std::vector<void*>& unit : *objs)
        for (void* o : unit) quiet([&] { vm_.destroy(o); });
    if (arena_) quiet([&] { vm_.release(arena_, arena_bytes_); });
    base_objs_.clear();
    seg_objs_.clear();
    arena_ = nullptr;
    mapped_kv_ = 0;
  }

  l0::VmOps& vm_;
  std::vector<KvSlice> slices_;
  uint32_t base_, seg_, segments_;
  uint32_t borrowed_ = 0;
  uint32_t mapped_kv_ = 0;                     // the units mapped into the slices: [0, mapped_kv_)
  std::vector<size_t> page_;                   // per slice: its unit's virtual memory page
  std::vector<size_t> order_, off_;            // the arena's objects by alignment; each slice's offset in a segment
  size_t used_ = 0, stride_ = 0, arena_bytes_ = 0;
  uint8_t* arena_ = nullptr;
  std::vector<std::vector<void*>> base_objs_;  // [unit][slice]
  std::vector<std::vector<void*>> seg_objs_;   // [segment][slice]
};

// A borrowed segment's way back to the expert cache, on every card of the pool at once (one card, or a tp pair):
// `release()` takes the pool's last seg_pages() pages out of it (KvPool::shrink: false while a request holds one -
// nothing changes and the pages stay mapped); only then is each card's segment unmapped from the pool's pages and
// mapped back into its arena (ElasticKv::give_back), and `copy_in(card, segment)` starts its experts' copy
// (SegmentReturns: the table rows move to them once it has landed). False when the pages stay.
template <class Release, class CopyIn>
bool give_back_segment(std::span<ElasticKv* const> cards, Release&& release, CopyIn&& copy_in) {
  if (cards.empty() || cards[0]->borrowed() == 0 || !release()) return false;
  for (uint32_t c = 0; c < cards.size(); ++c) copy_in(c, cards[c]->give_back());
  return true;
}

// The copy engine a segment's experts come back over: copies appended in order, and two fence slots, each signalled
// once every copy appended before it has landed.
struct CopyOps {
  virtual ~CopyOps() = default;
  virtual void copy(void* dst, const void* src, size_t bytes) = 0;
  virtual void fence(uint32_t slot) = 0;   // `slot` reset, then signalled after the copies appended so far
  virtual bool landed(uint32_t slot) = 0;
  virtual void wait(uint32_t slot) = 0;
};

// The experts of the segments given back, copied in again beside decode. A segment's copies go on the copy engine in
// batches of about `batch` bytes, two batches in flight at most (as the scratch's fill), so the read ahead of a prompt
// on the same list waits for two batches at most and no step waits for the copy. poll(), before a step, retires the
// landed batches and appends the next; it returns a segment once its last batch has landed, and only then does the
// caller point the table rows at its experts: no step reads a half-copied one. A segment the pool borrows again first
// is cancel()led: the batches in flight are waited for, the rest dropped (its rows never moved).
class SegmentReturns {
 public:
  struct Copy {
    void* dst;
    const void* src;
    size_t bytes;
  };
  SegmentReturns(CopyOps& ops, size_t batch) : ops_(ops), batch_(batch) {}
  void begin(uint32_t j, std::vector<Copy> copies) pre(!copying(j) && !copies.empty()) {
    queue_.push_back({j, std::move(copies), 0});
    fill();
  }
  bool copying(uint32_t j) const {
    return std::any_of(queue_.begin(), queue_.end(), [&](const Seg& s) { return s.j == j; });
  }
  bool busy() const { return !queue_.empty(); }
  // the oldest batch in flight has landed: poll() has work
  bool due() const { return !flight_.empty() && ops_.landed(flight_.front().slot); }
  // The landed batches retired and the next appended; the segments whose every copy has landed, in order.
  std::vector<uint32_t> poll() {
    std::vector<uint32_t> done;
    while (!flight_.empty() && ops_.landed(flight_.front().slot)) retire(done);
    fill();
    return done;
  }
  // Every copy waited for; the segments it landed.
  std::vector<uint32_t> finish() {
    std::vector<uint32_t> done;
    while (!flight_.empty()) {
      ops_.wait(flight_.front().slot);
      retire(done);
      fill();
    }
    return done;
  }
  // Segment j leaves before its copy finished: the batches in flight waited for (returned: the segments they landed,
  // j among them when its last batch was one), j's copies not yet appended dropped.
  std::vector<uint32_t> cancel(uint32_t j) {
    std::vector<uint32_t> done;
    while (!flight_.empty()) {
      ops_.wait(flight_.front().slot);
      retire(done);
    }
    std::erase_if(queue_, [&](const Seg& s) { return s.j == j; });
    fill();
    return done;
  }

 private:
  struct Seg {
    uint32_t j;
    std::vector<Copy> copies;
    size_t next;   // its copies [0, next) appended
  };
  struct Batch {
    uint32_t slot, j;
    bool last;   // its segment's last copies
  };
  void fill() {
    while (flight_.size() < 2) {
      const auto s = std::find_if(queue_.begin(), queue_.end(), [](const Seg& q) { return q.next < q.copies.size(); });
      if (s == queue_.end()) return;
      size_t bytes = 0;
      do {
        const Copy& c = s->copies[s->next++];
        ops_.copy(c.dst, c.src, c.bytes);
        bytes += c.bytes;
      } while (s->next < s->copies.size() && bytes < batch_);
      slot_ ^= 1u;
      ops_.fence(slot_);
      flight_.push_back({slot_, s->j, s->next == s->copies.size()});
    }
  }
  void retire(std::vector<uint32_t>& done) {
    const Batch b = flight_.front();
    flight_.pop_front();
    if (!b.last) return;
    std::erase_if(queue_, [&](const Seg& s) { return s.j == b.j; });
    done.push_back(b.j);
  }

  CopyOps& ops_;
  size_t batch_;
  std::deque<Seg> queue_;      // the segments being copied in, in the order they came back
  std::deque<Batch> flight_;   // the batches on the copy engine, oldest first
  uint32_t slot_ = 1;          // the last fence slot used (the two alternate: at most two batches in flight)
};

}  // namespace runtime
