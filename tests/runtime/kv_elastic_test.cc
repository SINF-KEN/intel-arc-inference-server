// runtime::ElasticKv over a mock of Level Zero's virtual memory - the KV page pool's growth into the expert cache,
// its map / unmap bookkeeping. No device.
//
// Pinned: seg_pages finds the fewest pages whose every slice share is whole driver pages (16 at Flash-Next's widths on a
// tp card, bf16 and int8, with the 64 KiB / 2 MiB pages the driver gives below / from 2 MiB); the constructor maps the
// base pages and puts every segment in the arena, each object mapped whole at an address aligned to its page and in a
// reserved range, never two at one address, never one object twice; borrow moves the last segment in the arena onto
// the pool's next pages (the same physical objects: nothing copied), give_back moves the last borrowed one back; the
// pool's pages keep their addresses; a slice whose share is not whole pages, or a failure part way through the
// constructor, throws with nothing left mapped, made or reserved; the destructor leaves nothing.
// give_back_segment unmaps a segment from the pool's pages only after the pages are released (a held page: nothing
// unmapped, nothing copied), on every card, and starts each card's copy in only once the segment is back in its
// arena. SegmentReturns copies a segment's experts in batches, at most two in flight, and returns the segment (the
// caller's cue to move its rows) only once its last batch has landed - never while a copy is in flight; finish waits
// for every batch; a borrow during the copy (cancel) waits for the batches in flight and drops the rest.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <map>
#include <set>
#include <stdexcept>
#include <vector>

#include "check.h"
#include "runtime/kv_elastic.h"

namespace {
using runtime::ElasticKv;
using runtime::KvSlice;

constexpr size_t kKiB = 1024, kMiB = 1024 * kKiB;
size_t driver_page(size_t bytes) { return bytes >= 2 * kMiB ? 2 * kMiB : 64 * kKiB; }

struct MockVm final : l0::VmOps {
  struct Map {
    size_t bytes;
    void* phys;
  };
  std::map<uintptr_t, size_t> reserved;   // start -> bytes
  std::map<uintptr_t, Map> maps;          // va -> its object
  std::map<void*, size_t> objs;           // object -> bytes
  std::set<void*> mapped;                 // objects mapped somewhere
  uintptr_t next_va = uintptr_t(1) << 40, next_obj = 1;
  size_t creates = 0, fail_at = SIZE_MAX;  // create number fail_at throws

  size_t page_size(size_t bytes) override { return driver_page(bytes); }
  void* reserve(size_t bytes) override {
    CHECK(bytes % (64 * kKiB) == 0);
    const uintptr_t va = next_va;
    next_va += (bytes + 2 * kMiB - 1) / (2 * kMiB) * (2 * kMiB) + 2 * kMiB;
    reserved[va] = bytes;
    return reinterpret_cast<void*>(va);
  }
  void release(void* va, size_t bytes) override {
    const auto it = reserved.find(reinterpret_cast<uintptr_t>(va));
    CHECK(it != reserved.end() && it->second == bytes);
    for (const auto& [m, map] : maps) CHECK(m < it->first || m >= it->first + bytes);   // nothing mapped there
    reserved.erase(it);
  }
  void* create(size_t bytes) override {
    if (creates++ == fail_at) throw std::runtime_error("mock: out of device memory");
    CHECK(bytes % driver_page(bytes) == 0);
    void* o = reinterpret_cast<void*>(next_obj++);
    objs[o] = bytes;
    return o;
  }
  void destroy(void* phys) override {
    CHECK(objs.contains(phys));
    CHECK(!mapped.contains(phys));
    objs.erase(phys);
  }
  void map(void* va, size_t bytes, void* phys) override {
    const uintptr_t a = reinterpret_cast<uintptr_t>(va);
    CHECK(objs.contains(phys) && objs[phys] == bytes);   // the object whole
    CHECK(!mapped.contains(phys));
    CHECK(a % driver_page(bytes) == 0);
    bool inside = false;
    for (const auto& [r, n] : reserved) inside = inside || (a >= r && a + bytes <= r + n);
    CHECK(inside);
    for (const auto& [m, map] : maps) CHECK(a + bytes <= m || m + map.bytes <= a);   // no overlap
    maps[a] = {bytes, phys};
    mapped.insert(phys);
  }
  void unmap(void* va, size_t bytes) override {
    const auto it = maps.find(reinterpret_cast<uintptr_t>(va));
    CHECK(it != maps.end() && it->second.bytes == bytes);
    mapped.erase(it->second.phys);
    maps.erase(it);
  }
  void* at(const void* va) const {   // the object mapped at va (null: none)
    const auto it = maps.find(reinterpret_cast<uintptr_t>(va));
    return it == maps.end() ? nullptr : it->second.phys;
  }
  bool empty() const { return reserved.empty() && maps.empty() && objs.empty(); }
};

// A tp card's pool at Flash-Next's widths: per QSA layer K and V (a page 2048 rows of one 256-wide kv head: 1 MiB
// bf16, 512 KiB int8), with int8 their fp16 scales (4 KiB a page), and the indexer keys (512 blocks of 72 B).
std::vector<size_t> card_page_bytes(bool kv8, uint32_t layers) {
  std::vector<size_t> b;
  for (uint32_t l = 0; l < layers; ++l) {
    b.push_back(kv8 ? 512 * kKiB : kMiB);
    b.push_back(kv8 ? 512 * kKiB : kMiB);
    if (kv8) {
      b.push_back(4 * kKiB);
      b.push_back(4 * kKiB);
    }
    b.push_back(512 * 72);
  }
  return b;
}

// The slices reserved in the mock, each for `pages` pages.
std::vector<KvSlice> reserve_slices(MockVm& vm, const std::vector<size_t>& page_bytes, uint32_t pages) {
  std::vector<KvSlice> s;
  for (const size_t b : page_bytes) {
    const size_t bytes = (b * pages + 2 * kMiB - 1) / (2 * kMiB) * (2 * kMiB);
    s.push_back({static_cast<uint8_t*>(vm.reserve(bytes)), b});
  }
  return s;
}
void release_slices(MockVm& vm, const std::vector<KvSlice>& s, uint32_t pages) {
  for (const KvSlice& k : s) vm.release(k.va, (k.page_bytes * pages + 2 * kMiB - 1) / (2 * kMiB) * (2 * kMiB));
}

void check_seg_pages() {
  for (const bool kv8 : {false, true}) CHECK_EQ(runtime::seg_pages(card_page_bytes(kv8, 3), driver_page), 16u);
  CHECK_EQ(runtime::seg_pages({kMiB}, driver_page), 1u);       // under 2 MiB: 64 KiB pages
  CHECK_EQ(runtime::seg_pages({3 * kMiB}, driver_page), 2u);   // 6 MiB, whole 2 MiB pages
  CHECK_EQ(runtime::seg_pages({64 * kKiB}, driver_page), 1u);
  CHECK_EQ(runtime::seg_pages({1000}, driver_page), 0u);       // no power of two up to 64 pages
}

void check_borrow_give_back() {
  for (const bool kv8 : {false, true}) {
    MockVm vm;
    const std::vector<size_t> pb = card_page_bytes(kv8, 3);
    const uint32_t seg = runtime::seg_pages(pb, driver_page), base = 2 * seg, segments = 3;
    const uint32_t ceiling = base + segments * seg;
    const std::vector<KvSlice> slices = reserve_slices(vm, pb, ceiling);
    {
      ElasticKv e(vm, slices, base, seg, segments);
      CHECK_EQ(e.pages(), base);
      CHECK_EQ(e.ceiling(), ceiling);
      CHECK_EQ(vm.maps.size(), pb.size() * (2 + segments));   // two base units and three segments, a slice each
      size_t seg_bytes = 0;
      for (const size_t b : pb) seg_bytes += b * seg;
      CHECK_EQ(e.segment_bytes(), seg_bytes);
      // segment j's objects, where they sit in the arena (empty runs: not there)
      const auto in_arena = [&](uint32_t j) {
        std::set<void*> objs;
        for (const auto& [p, n] : e.segment_runs(j))
          for (size_t off = 0; off < n;) {
            const auto it = vm.maps.find(reinterpret_cast<uintptr_t>(p) + off);
            if (it == vm.maps.end()) return std::set<void*>{};
            objs.insert(it->second.phys);
            off += it->second.bytes;
          }
        return objs;
      };
      const std::set<void*> objs = in_arena(2);
      CHECK_EQ(objs.size(), pb.size());
      CHECK_EQ(e.borrow(), 2u);   // the last segment first
      CHECK_EQ(e.pages(), base + seg);
      std::set<void*> now;   // the pool's next pages are segment 2's objects, a slice each
      for (size_t i = 0; i < slices.size(); ++i) {
        now.insert(vm.at(slices[i].va + size_t(base) * slices[i].page_bytes));
        CHECK(vm.at(slices[i].va) != nullptr);        // the base pages where they were
      }
      CHECK(now == objs);
      for (const auto& [p, n] : e.segment_runs(2)) CHECK(vm.at(p) == nullptr);   // gone from the arena
      CHECK_EQ(e.borrow(), 1u);
      CHECK_EQ(e.borrow(), 0u);
      CHECK_EQ(e.pages(), ceiling);
      CHECK_EQ(e.kv_bytes(), seg_bytes / seg * ceiling);
      CHECK_EQ(vm.maps.size(), pb.size() * (2 + segments));   // the same objects, all mapped
      CHECK_EQ(e.give_back(), 0u);   // the last borrowed first
      CHECK_EQ(e.give_back(), 1u);
      CHECK_EQ(e.pages(), base + seg);
      for (size_t i = 0; i < slices.size(); ++i)
        CHECK(vm.at(slices[i].va + size_t(base + seg) * slices[i].page_bytes) == nullptr);
      CHECK_EQ(e.give_back(), 2u);
      CHECK(in_arena(2) == objs);   // segment 2 is back in the arena, its own objects
      CHECK_EQ(e.borrow(), 2u);   // a borrowed segment at the destructor
    }
    release_slices(vm, slices, ceiling);
    CHECK(vm.empty());
  }
}

void check_refusals() {
  {   // a slice share off the driver's pages: 36 KiB a page, one page a unit
    MockVm vm;
    const std::vector<KvSlice> slices = reserve_slices(vm, {512 * 72}, 4);
    bool threw = false;
    try {
      ElasticKv e(vm, slices, 2, 1, 2);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    CHECK(threw);
    release_slices(vm, slices, 4);
    CHECK(vm.empty());
  }
  for (const size_t at : {size_t(0), size_t(7), size_t(14)}) {   // out of memory part way: nothing left behind
    MockVm vm;
    const std::vector<size_t> pb = card_page_bytes(true, 1);
    const std::vector<KvSlice> slices = reserve_slices(vm, pb, 64);
    vm.fail_at = at;
    bool threw = false;
    try {
      ElasticKv e(vm, slices, 16, 16, 3);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    CHECK(threw);
    release_slices(vm, slices, 64);
    CHECK(vm.empty());
  }
}
// Two cards' pools; a page of the last borrowed segment held by a request: nothing moves until it is released.
void check_give_back_after_release() {
  MockVm vm;
  const std::vector<size_t> pb = card_page_bytes(false, 2);
  const uint32_t seg = runtime::seg_pages(pb, driver_page), base = seg, segments = 2, ceiling = base + segments * seg;
  std::vector<std::vector<KvSlice>> slices;
  for (int c = 0; c < 2; ++c) slices.push_back(reserve_slices(vm, pb, ceiling));
  {
    ElasticKv e0(vm, slices[0], base, seg, segments), e1(vm, slices[1], base, seg, segments);
    CHECK_EQ(e0.borrow(), 1u);
    CHECK_EQ(e1.borrow(), 1u);
    ElasticKv* const cards[2] = {&e0, &e1};
    bool held = true;   // a running request's page in the segment
    uint32_t releases = 0;
    std::vector<std::pair<uint32_t, uint32_t>> copies;   // (card, segment) as copy_in saw them
    const auto release = [&] {
      ++releases;
      return !held;
    };
    const auto copy_in = [&](uint32_t c, uint32_t j) {
      // the pool's pages there unmapped, the segment back in the arena, before its copy starts
      for (const KvSlice& k : slices[c]) CHECK(vm.at(k.va + size_t(base) * k.page_bytes) == nullptr);
      for (const auto& [p, n] : cards[c]->segment_runs(j)) CHECK(vm.at(p) != nullptr);
      copies.push_back({c, j});
    };
    const size_t maps = vm.maps.size();
    CHECK(!runtime::give_back_segment(cards, release, copy_in));
    CHECK_EQ(releases, 1u);
    CHECK(copies.empty());
    CHECK_EQ(vm.maps.size(), maps);
    for (const auto& s : slices)   // still mapped where the request reads them
      for (const KvSlice& k : s) CHECK(vm.at(k.va + size_t(base) * k.page_bytes) != nullptr);
    CHECK_EQ(e0.borrowed(), 1u);
    held = false;   // the request ended
    CHECK(runtime::give_back_segment(cards, release, copy_in));
    CHECK_EQ((copies), (std::vector<std::pair<uint32_t, uint32_t>>{{0, 1}, {1, 1}}));
    CHECK_EQ(e0.borrowed(), 0u);
    CHECK_EQ(e1.borrowed(), 0u);
    CHECK(!runtime::give_back_segment(cards, release, copy_in));   // nothing borrowed: release not asked
    CHECK_EQ(releases, 2u);
  }
  for (const auto& s : slices) release_slices(vm, s, ceiling);
  CHECK(vm.empty());
}

// The copy engine: copies in order, each fence slot landing only when the test says (in order, as a list does).
struct MockCopy final : runtime::CopyOps {
  struct Op {
    bool fence;
    uint32_t slot;
    const void* src;
  };
  std::vector<Op> ops;
  std::vector<bool> landed_ops;   // per op: landed
  size_t landed_upto = 0;          // ops [0, landed_upto) landed
  std::map<const void*, bool> done;   // src -> its copy landed
  void copy(void*, const void* src, size_t) override { ops.push_back({false, 0, src}); }
  void fence(uint32_t slot) override {
    for (const Op& o : std::vector<Op>(ops.begin() + std::ptrdiff_t(landed_upto), ops.end()))   // never reused in flight
      CHECK(!o.fence || o.slot != slot);
    ops.push_back({true, slot, nullptr});
  }
  // the fence of slot `slot` still in flight (the oldest such)
  size_t fence_at(uint32_t slot) const {
    for (size_t i = landed_upto; i < ops.size(); ++i)
      if (ops[i].fence && ops[i].slot == slot) return i;
    return SIZE_MAX;
  }
  bool landed(uint32_t slot) override { return fence_at(slot) == SIZE_MAX; }
  void wait(uint32_t slot) override {
    const size_t at = fence_at(slot);
    if (at != SIZE_MAX) land_to(at + 1);
  }
  void land_to(size_t n) {   // ops [0, n) land
    for (; landed_upto < n; ++landed_upto)
      if (!ops[landed_upto].fence) done[ops[landed_upto].src] = true;
  }
  void land_next_fence() {   // the copy engine reaches its next fence
    for (size_t i = landed_upto; i < ops.size(); ++i)
      if (ops[i].fence) {
        land_to(i + 1);
        return;
      }
  }
  size_t in_flight_fences() const {
    size_t n = 0;
    for (size_t i = landed_upto; i < ops.size(); ++i) n += ops[i].fence;
    return n;
  }
};

void check_segment_returns() {
  uint8_t src[64] = {}, dst[64] = {};
  const auto copies = [&](uint32_t first, uint32_t n) {   // n copies of 10 bytes, sources src[first..]
    std::vector<runtime::SegmentReturns::Copy> c;
    for (uint32_t i = 0; i < n; ++i) c.push_back({dst + first + i, src + first + i, 10});
    return c;
  };
  {   // one segment of 5 copies in batches of 20 bytes (2 copies): 3 batches, two in flight
    MockCopy m;
    runtime::SegmentReturns r(m, 20);
    r.begin(7, copies(0, 5));
    CHECK(r.copying(7));
    CHECK(r.busy());
    CHECK_EQ(m.in_flight_fences(), 2u);
    CHECK_EQ(m.ops.size(), 6u);   // 2 copies + fence, twice
    CHECK(!r.due());
    CHECK(r.poll().empty());      // nothing landed: no batch more, no rows
    CHECK_EQ(m.ops.size(), 6u);
    m.land_next_fence();
    CHECK(r.due());
    CHECK(r.poll().empty());      // the first batch landed, the segment not yet
    CHECK_EQ(m.in_flight_fences(), 2u);   // the third batch appended
    m.land_next_fence();
    CHECK(r.poll().empty());
    for (uint32_t i = 0; i < 4; ++i) CHECK(m.done[src + i]);
    CHECK(!m.done[src + 4]);      // its last copy still in flight
    m.land_next_fence();
    CHECK_EQ((r.poll()), (std::vector<uint32_t>{7}));   // only now: every copy landed
    for (uint32_t i = 0; i < 5; ++i) CHECK(m.done[src + i]);
    CHECK(!r.busy());
    CHECK(r.poll().empty());
  }
  {   // two segments back to back, then finish waits for both
    MockCopy m;
    runtime::SegmentReturns r(m, 1000);   // a segment a batch
    r.begin(2, copies(0, 3));
    r.begin(1, copies(10, 3));
    CHECK_EQ(m.in_flight_fences(), 2u);
    m.land_next_fence();
    CHECK_EQ((r.poll()), (std::vector<uint32_t>{2}));
    CHECK(r.copying(1));
    CHECK_EQ((r.finish()), (std::vector<uint32_t>{1}));
    for (uint32_t i = 0; i < 3; ++i) CHECK(m.done[src + 10 + i]);
    CHECK(!r.busy());
  }
  {   // the pool borrows the segment again mid-copy: the batches in flight waited for, the rest never appended
    MockCopy m;
    runtime::SegmentReturns r(m, 10);   // a copy a batch
    r.begin(3, copies(0, 5));
    CHECK_EQ(m.ops.size(), 4u);
    CHECK(r.cancel(3).empty());       // its last copy never landed: not returned
    CHECK_EQ(m.in_flight_fences(), 0u);
    CHECK(m.done[src + 0] && m.done[src + 1]);
    CHECK_EQ(m.ops.size(), 4u);       // copies 2-4 dropped
    CHECK(!r.copying(3));
    CHECK(!r.busy());
  }
  {   // a cancel that finds the other segment's last batch in flight returns it
    MockCopy m;
    runtime::SegmentReturns r(m, 1000);
    r.begin(2, copies(0, 2));
    r.begin(1, copies(10, 2));
    CHECK_EQ((r.cancel(1)), (std::vector<uint32_t>{2, 1}));   // both whole batches were in flight and landed
    CHECK(!r.busy());
  }
}
}  // namespace

int main() {
  check_seg_pages();
  check_borrow_give_back();
  check_refusals();
  check_give_back_after_release();
  check_segment_returns();
  std::printf("kv_elastic_test: ok\n");
  return 0;
}
