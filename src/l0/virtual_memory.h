#pragma once
#include <cstddef>

// Level Zero virtual memory as the KV page pool's growth into the expert cache uses it (runtime/kv_elastic.h): an
// address range reserved once, physical objects made on the card and mapped into it or out of it whole. VmOps is the
// interface, so a host test drives the bookkeeping over a mock; ZeVm is the card's.
namespace l0 {
class Context;

struct VmOps {
  virtual ~VmOps() = default;
  // The alignment an object of `bytes` needs - its size and the address it is mapped at (zeVirtualMemQueryPageSize).
  virtual size_t page_size(size_t bytes) = 0;
  // `bytes` (a multiple of page_size(bytes)) of address range, aligned to page_size(bytes), nothing mapped.
  virtual void* reserve(size_t bytes) = 0;
  virtual void release(void* va, size_t bytes) = 0;
  // A physical object of `bytes` (a multiple of page_size(bytes)) on the card.
  virtual void* create(size_t bytes) = 0;
  virtual void destroy(void* phys) = 0;
  // The whole object at `va` (aligned to its page size, inside a reserved range), read-write; unmap takes it out.
  virtual void map(void* va, size_t bytes, void* phys) = 0;
  virtual void unmap(void* va, size_t bytes) = 0;
};

// ctx's device's memory, mapped in ctx's context (both cards' views share it under tp: each maps its own objects).
class ZeVm final : public VmOps {
 public:
  explicit ZeVm(Context& ctx) : ctx_(ctx) {}
  size_t page_size(size_t bytes) override;
  void* reserve(size_t bytes) override;
  void release(void* va, size_t bytes) override;
  void* create(size_t bytes) override;
  void destroy(void* phys) override;
  void map(void* va, size_t bytes, void* phys) override;
  void unmap(void* va, size_t bytes) override;

 private:
  Context& ctx_;
};
}  // namespace l0
