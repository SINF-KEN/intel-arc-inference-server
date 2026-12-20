// probe_queues: can two kernels run at once on one B70? Read-only probe, no engine change.
//
// 1. Prints the card's command-queue group table (zeDeviceGetCommandQueueGroupProperties) and
//    names the group the engine's lists and queues use (src/l0: ordinal 0, in-order lists,
//    regular or immediate).
// 2. Times, at 4, 16, 64, 256 and 1024 work-groups of 256 (median of 20 after 20 warm-ups):
//      (a) one launch alone, in-order regular list on the engine's queue;
//      (b) two launches in one in-order list;
//      (d) two immediate lists (the engine's prompt-pass kind), created once outside the
//          timing and reused - per rep only the two appends and the two host_synchronize calls;
//      (f) one regular list created WITHOUT ZE_COMMAND_LIST_FLAG_IN_ORDER (flags 0), two
//          launches, no barrier, no events;
//      (g) the same flags-0 list with an explicit zeCommandListAppendBarrier between the two
//          launches (should read like (b));
//      (h) one regular list with ZE_COMMAND_LIST_FLAG_RELAXED_ORDERING, two launches;
//      (i) two immediate lists as (d), the second's launch waiting on an event the first
//          signals.
//    Every launch gets its own output buffer (its own l0::Kernel with its own `out` arg);
//    after each case one more execution is read back and compared byte-equal to a single
//    launch's reference, so concurrent walkers corrupting each other would show.
// 3. A mixed-length pair at 16 work-groups: the sized ~1 ms kernel beside one at a quarter
//    of its iterations, as two immediate lists (does the short one hide in the long one?) and
//    in one in-order list.
// 4. The host cost of submitting one list against two in one execute.
//
// Run under the card lock, e.g. tools/gpu_lock.sh card 1 -- timeout 300 ./build/tools/probe/probe_queues
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include "kernels/kernels.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/error.h"
#include "l0/event.h"
#include "l0/fence.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/queue.h"
#include "timer.h"

namespace {

// A raw command list at (ordinal, flags): l0::CmdList::regular always sets IN_ORDER, the
// flags-0 / RELAXED_ORDERING forms of (f) / (h) are made here.
struct RawList {
  ze_command_list_handle_t l = nullptr;
  RawList(l0::Context& ctx, uint32_t ordinal, uint32_t flags) {
    ze_command_list_desc_t d{};
    d.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
    d.commandQueueGroupOrdinal = ordinal;
    d.flags = flags;
    ZE_CHECK(zeCommandListCreate(ctx.handle(), ctx.device(), &d, &l));
  }
  ~RawList() { if (l) zeCommandListDestroy(l); }
  void launch(l0::Kernel& k, uint32_t wg) {
    ze_group_count_t gc{wg, 1, 1};
    ZE_CHECK(zeCommandListAppendLaunchKernel(l, k.handle(), &gc, nullptr, 0, nullptr));
  }
  void barrier() { ZE_CHECK(zeCommandListAppendBarrier(l, nullptr, 0, nullptr)); }
  void close() { ZE_CHECK(zeCommandListClose(l)); }
};

template <typename F> double median_us(int reps, F&& fn) {
  std::vector<double> us;
  for (int i = 0; i < reps + 20; ++i) {
    Timer t;
    t.start();
    fn();
    if (i >= 20) us.push_back(t.ms() * 1e3);
  }
  std::sort(us.begin(), us.end());
  return us[us.size() / 2];
}

}  // namespace

int main() {
  l0::Context ctx(0);
  ze_device_handle_t dev = ctx.device();

  // ---- 1. the card's queue groups -------------------------------------------------
  ze_device_properties_t dp{};
  dp.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
  ZE_CHECK(zeDeviceGetProperties(dev, &dp));
  uint32_t ng = 0;
  ZE_CHECK(zeDeviceGetCommandQueueGroupProperties(dev, &ng, nullptr));
  std::vector<ze_command_queue_group_properties_t> gp(ng);
  for (auto& g : gp) g.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
  ZE_CHECK(zeDeviceGetCommandQueueGroupProperties(dev, &ng, gp.data()));
  std::printf("device: %s (0x%X), %u queue groups\n", dp.name, dp.deviceId, ng);
  std::printf("| ordinal | flags | numQueues | maxMemoryFillPatternSize |\n|---|---|---|---|\n");
  uint32_t comp0 = ~0u;
  for (uint32_t i = 0; i < ng; ++i) {
    std::string fl;
    if (gp[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) { fl += "COMPUTE|"; if (comp0 == ~0u) comp0 = i; }
    if (gp[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY) fl += "COPY|";
    if (!fl.empty()) fl.pop_back();
    std::printf("| %u | %s | %u | %zu |\n", i, fl.c_str(), gp[i].numQueues, gp[i].maxMemoryFillPatternSize);
  }
  std::printf("the engine's lists and queues use group ordinal 0 (l0::Queue / l0::CmdList default it; "
              "in-order regular lists for decode, in-order immediate lists for the prompt pass)\n\n");
  if (comp0 == ~0u) { std::printf("no compute group?!\n"); return 1; }
  const uint32_t cq = comp0;

  // ---- the busy kernel, sized to about 1 ms at 16 work-groups ------------------------
  l0::Mem in(ctx, l0::MemKind::Shared, 4096);
  l0::Module mod(ctx, kernels::path("pq_busy"));
  auto mk = [&](l0::Mem& out, uint32_t iters) {
    l0::Kernel k = mod.kernel("pq_busy");
    k.arg_ptr(0, in.ptr());
    k.arg_ptr(1, out.ptr());
    k.arg(2, iters);
    k.group_size(256);
    return k;
  };
  l0::Queue q(ctx, cq);
  l0::Fence f0(q);
  const uint32_t WGS[] = {4u, 16u, 64u, 256u, 1024u};
  l0::Mem probe_out(ctx, l0::MemKind::Shared, 16u * 256 * 4);
  uint32_t iters = 20000;
  {
    l0::Kernel k = mk(probe_out, iters);
    l0::CmdList list = l0::CmdList::regular(ctx, cq);
    list.launch(k, 16);
    list.close();
    double us = median_us(10, [&] { q.execute(list, &f0); f0.wait(); });
    iters = uint32_t(double(iters) * 1000.0 / us);
    if (iters < 1000) iters = 1000;
    if (iters > 20000000u) iters = 20000000u;
    l0::Kernel k2 = mk(probe_out, iters);
    l0::CmdList list2 = l0::CmdList::regular(ctx, cq);
    list2.launch(k2, 16);
    list2.close();
    double us2 = median_us(10, [&] { q.execute(list2, &f0); f0.wait(); });
    std::printf("sizing: pq_busy iters %u -> %.1f us at 16 work-groups of 256\n\n", iters, us2);
  }

  // ---- 2. the overlap cases ----------------------------------------------------------
  l0::EventPool pool(ctx, 8);
  l0::Event ev(pool, 0);
  std::printf("| case | wg | median us | x (a) | outs ok |\n|---|---|---|---|---|\n");
  for (uint32_t wg : WGS) {
    const size_t floats = size_t(wg) * 256;
    l0::Mem ref_mem(ctx, l0::MemKind::Shared, floats * 4);
    {
      l0::Kernel k = mk(ref_mem, iters);
      l0::CmdList list = l0::CmdList::regular(ctx, cq);
      list.launch(k, wg);
      list.close();
      q.execute(list, &f0);
      f0.wait();
    }
    const std::vector<float> ref(ref_mem.as<float>(), ref_mem.as<float>() + floats);
    auto out_ok = [&](l0::Mem& m) {
      return std::memcmp(m.as<float>(), ref.data(), floats * 4) == 0;
    };

    l0::Mem oa(ctx, l0::MemKind::Shared, floats * 4), ob1(ctx, l0::MemKind::Shared, floats * 4),
        ob2(ctx, l0::MemKind::Shared, floats * 4), od1(ctx, l0::MemKind::Shared, floats * 4),
        od2(ctx, l0::MemKind::Shared, floats * 4), of1(ctx, l0::MemKind::Shared, floats * 4),
        of2(ctx, l0::MemKind::Shared, floats * 4), og1(ctx, l0::MemKind::Shared, floats * 4),
        og2(ctx, l0::MemKind::Shared, floats * 4), oh1(ctx, l0::MemKind::Shared, floats * 4),
        oh2(ctx, l0::MemKind::Shared, floats * 4), oi1(ctx, l0::MemKind::Shared, floats * 4),
        oi2(ctx, l0::MemKind::Shared, floats * 4);
    l0::Kernel ka = mk(oa, iters), kb1 = mk(ob1, iters), kb2 = mk(ob2, iters), kd1 = mk(od1, iters),
        kd2 = mk(od2, iters), kf1 = mk(of1, iters), kf2 = mk(of2, iters), kg1 = mk(og1, iters),
        kg2 = mk(og2, iters), kh1 = mk(oh1, iters), kh2 = mk(oh2, iters), ki1 = mk(oi1, iters),
        ki2 = mk(oi2, iters);

    l0::CmdList listA = l0::CmdList::regular(ctx, cq);
    listA.launch(ka, wg);
    listA.close();
    l0::CmdList listB = l0::CmdList::regular(ctx, cq);
    listB.launch(kb1, wg);
    listB.launch(kb2, wg);
    listB.close();
    RawList listF(ctx, cq, 0u);
    listF.launch(kf1, wg);
    listF.launch(kf2, wg);
    listF.close();
    RawList listG(ctx, cq, 0u);
    listG.launch(kg1, wg);
    listG.barrier();
    listG.launch(kg2, wg);
    listG.close();
    RawList listH(ctx, cq, ZE_COMMAND_LIST_FLAG_RELAXED_ORDERING);
    listH.launch(kh1, wg);
    listH.launch(kh2, wg);
    listH.close();
    // (d) and (i): the immediate lists are created once, outside the timing, and reused
    l0::CmdList immD1 = l0::CmdList::immediate_async(ctx, cq), immD2 = l0::CmdList::immediate_async(ctx, cq);
    l0::CmdList immI1 = l0::CmdList::immediate_async(ctx, cq), immI2 = l0::CmdList::immediate_async(ctx, cq);

    const double a = median_us(20, [&] { q.execute(listA, &f0); f0.wait(); });
    const double b = median_us(20, [&] { q.execute(listB, &f0); f0.wait(); });
    const double d = median_us(20, [&] {
      immD1.launch(kd1, wg);
      immD2.launch(kd2, wg);
      immD1.host_synchronize();
      immD2.host_synchronize();
    });
    const double ff = median_us(20, [&] {
      ze_command_list_handle_t l = listF.l;
      ZE_CHECK(zeCommandQueueExecuteCommandLists(q.handle(), 1, &l, f0.handle()));
      f0.wait();
    });
    const double g = median_us(20, [&] {
      ze_command_list_handle_t l = listG.l;
      ZE_CHECK(zeCommandQueueExecuteCommandLists(q.handle(), 1, &l, f0.handle()));
      f0.wait();
    });
    const double h = median_us(20, [&] {
      ze_command_list_handle_t l = listH.l;
      ZE_CHECK(zeCommandQueueExecuteCommandLists(q.handle(), 1, &l, f0.handle()));
      f0.wait();
    });
    const double i = median_us(20, [&] {
      ev.reset();
      immI1.launch(ki1, wg, 1, 1, &ev);
      immI2.wait_event(ev.handle());
      immI2.launch(ki2, wg);
      immI1.host_synchronize();
      immI2.host_synchronize();
    });

    // one more execution of each case, then read every launch's own out back
    q.execute(listA, &f0); f0.wait();
    q.execute(listB, &f0); f0.wait();
    immD1.launch(kd1, wg);
    immD2.launch(kd2, wg);
    immD1.host_synchronize();
    immD2.host_synchronize();
    ze_command_list_handle_t lf = listF.l, lg = listG.l, lh = listH.l;
    ZE_CHECK(zeCommandQueueExecuteCommandLists(q.handle(), 1, &lf, f0.handle()));
    f0.wait();
    ZE_CHECK(zeCommandQueueExecuteCommandLists(q.handle(), 1, &lg, f0.handle()));
    f0.wait();
    ZE_CHECK(zeCommandQueueExecuteCommandLists(q.handle(), 1, &lh, f0.handle()));
    f0.wait();
    ev.reset();
    immI1.launch(ki1, wg, 1, 1, &ev);
    immI2.wait_event(ev.handle());
    immI2.launch(ki2, wg);
    immI1.host_synchronize();
    immI2.host_synchronize();

    const bool ok = out_ok(oa) && out_ok(ob1) && out_ok(ob2) && out_ok(od1) && out_ok(od2) &&
                    out_ok(of1) && out_ok(of2) && out_ok(og1) && out_ok(og2) && out_ok(oh1) &&
                    out_ok(oh2) && out_ok(oi1) && out_ok(oi2);
    std::printf("| (a) one launch, in-order list | %u | %.1f | 1.000 | %s |\n", wg, a, out_ok(oa) ? "ok" : "BAD");
    std::printf("| (b) two launches, one in-order list | %u | %.1f | %.3f | %s |\n", wg, b, b / a,
                (out_ok(ob1) && out_ok(ob2)) ? "ok" : "BAD");
    std::printf("| (d) two immediate lists, made once | %u | %.1f | %.3f | %s |\n", wg, d, d / a,
                (out_ok(od1) && out_ok(od2)) ? "ok" : "BAD");
    std::printf("| (f) one list, flags 0, two launches | %u | %.1f | %.3f | %s |\n", wg, ff, ff / a,
                (out_ok(of1) && out_ok(of2)) ? "ok" : "BAD");
    std::printf("| (g) flags-0 list + barrier between | %u | %.1f | %.3f | %s |\n", wg, g, g / a,
                (out_ok(og1) && out_ok(og2)) ? "ok" : "BAD");
    std::printf("| (h) RELAXED_ORDERING list, two launches | %u | %.1f | %.3f | %s |\n", wg, h, h / a,
                (out_ok(oh1) && out_ok(oh2)) ? "ok" : "BAD");
    std::printf("| (i) two immediate lists, second waits first's event | %u | %.1f | %.3f | %s |\n", wg, i, i / a,
                (out_ok(oi1) && out_ok(oi2)) ? "ok" : "BAD");
    std::printf("|---|---|---|---|---|\n");
    (void)ok;
  }
  std::printf("\n");

  // ---- 3. mixed lengths at 16 work-groups: does the short kernel hide in the long one? ---
  {
    const uint32_t wg = 16, fast = iters / 4;
    const size_t floats = size_t(wg) * 256;
    l0::Mem rs(ctx, l0::MemKind::Shared, floats * 4), rf(ctx, l0::MemKind::Shared, floats * 4),
        os1(ctx, l0::MemKind::Shared, floats * 4), os2(ctx, l0::MemKind::Shared, floats * 4),
        om1(ctx, l0::MemKind::Shared, floats * 4), om2(ctx, l0::MemKind::Shared, floats * 4);
    l0::Kernel krs = mk(rs, iters), krf = mk(rf, fast), ks1 = mk(os1, iters), ks2 = mk(os2, fast),
        km1 = mk(om1, iters), km2 = mk(om2, fast);
    l0::CmdList lone_s = l0::CmdList::regular(ctx, cq);
    lone_s.launch(krs, wg);
    lone_s.close();
    l0::CmdList lone_f = l0::CmdList::regular(ctx, cq);
    lone_f.launch(krf, wg);
    lone_f.close();
    q.execute(lone_s, &f0); f0.wait();
    q.execute(lone_f, &f0); f0.wait();
    const std::vector<float> refs(rs.as<float>(), rs.as<float>() + floats);
    const std::vector<float> reff(rf.as<float>(), rf.as<float>() + floats);
    const double slow = median_us(20, [&] { q.execute(lone_s, &f0); f0.wait(); });
    const double fast_alone = median_us(20, [&] { q.execute(lone_f, &f0); f0.wait(); });
    l0::CmdList both = l0::CmdList::regular(ctx, cq);
    both.launch(ks1, wg);
    both.launch(ks2, wg);
    both.close();
    const double one_list = median_us(20, [&] { q.execute(both, &f0); f0.wait(); });
    l0::CmdList im1 = l0::CmdList::immediate_async(ctx, cq), im2 = l0::CmdList::immediate_async(ctx, cq);
    const double two_imm = median_us(20, [&] {
      im1.launch(km1, wg);
      im2.launch(km2, wg);
      im1.host_synchronize();
      im2.host_synchronize();
    });
    q.execute(both, &f0); f0.wait();
    im1.launch(km1, wg);
    im2.launch(km2, wg);
    im1.host_synchronize();
    im2.host_synchronize();
    const bool ok = std::memcmp(os1.as<float>(), refs.data(), floats * 4) == 0 &&
                    std::memcmp(os2.as<float>(), reff.data(), floats * 4) == 0 &&
                    std::memcmp(om1.as<float>(), refs.data(), floats * 4) == 0 &&
                    std::memcmp(om2.as<float>(), reff.data(), floats * 4) == 0;
    std::printf("mixed lengths at wg 16 (slow %u iters, fast %u): slow alone %.1f us, fast alone %.1f us, "
                "one in-order list %.1f us (%.2fx slow), two immediate lists %.1f us (%.2fx slow) | outs %s |\n",
                iters, fast, slow, fast_alone, one_list, one_list / slow, two_imm, two_imm / slow,
                ok ? "ok" : "BAD");
    std::printf("\n");
  }

  // ---- 4. host submit cost ------------------------------------------------------------
  {
    l0::Mem o1(ctx, l0::MemKind::Shared, 4u * 256 * 4), o2(ctx, l0::MemKind::Shared, 4u * 256 * 4);
    l0::Kernel k1 = mk(o1, iters), k2 = mk(o2, iters);
    l0::CmdList l1 = l0::CmdList::regular(ctx, cq);
    l1.launch(k1, 4);
    l1.close();
    l0::CmdList l2 = l0::CmdList::regular(ctx, cq);
    l2.launch(k2, 4);
    l2.close();
    ze_command_list_handle_t two[2] = {l1.handle(), l2.handle()};
    std::vector<double> one_v, two_v;
    for (int i = 0; i < 40; ++i) {
      Timer t;
      t.start();
      for (int j = 0; j < 50; ++j) q.execute(l1, &f0);
      one_v.push_back(t.ms() * 1e3 / 50.0);
      f0.wait();
      t.start();
      for (int j = 0; j < 50; ++j) ZE_CHECK(zeCommandQueueExecuteCommandLists(q.handle(), 2, two, f0.handle()));
      two_v.push_back(t.ms() * 1e3 / 50.0);
      f0.wait();
    }
    std::sort(one_v.begin(), one_v.end());
    std::sort(two_v.begin(), two_v.end());
    std::printf("host submit cost: one list per execute %.2f us, two lists in one execute %.2f us (%.2f us a list)\n",
                one_v[one_v.size() / 2], two_v[two_v.size() / 2], two_v[two_v.size() / 2] / 2.0);
  }
  return 0;
}
