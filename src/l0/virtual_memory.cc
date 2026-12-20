#include "l0/virtual_memory.h"

#include <cstdint>
#include <stdexcept>
#include <string>

#include "l0/context.h"
#include "l0/error.h"

namespace l0 {

size_t ZeVm::page_size(size_t bytes) {
  size_t page = 0;
  ZE_CHECK(zeVirtualMemQueryPageSize(ctx_.handle(), ctx_.device(), bytes, &page));
  return page;
}

void* ZeVm::reserve(size_t bytes) {
  void* va = nullptr;
  ZE_CHECK(zeVirtualMemReserve(ctx_.handle(), nullptr, bytes, &va));
  const size_t page = page_size(bytes);
  if (reinterpret_cast<uintptr_t>(va) % page != 0) {
    zeVirtualMemFree(ctx_.handle(), va, bytes);
    throw std::runtime_error("l0::ZeVm: zeVirtualMemReserve gave a range off its " + std::to_string(page) +
                             "-byte page alignment");
  }
  return va;
}

void ZeVm::release(void* va, size_t bytes) { ZE_CHECK(zeVirtualMemFree(ctx_.handle(), va, bytes)); }

void* ZeVm::create(size_t bytes) {
  ze_physical_mem_desc_t d{};
  d.stype = ZE_STRUCTURE_TYPE_PHYSICAL_MEM_DESC;
  d.flags = ZE_PHYSICAL_MEM_FLAG_ALLOCATE_ON_DEVICE;
  d.size = bytes;
  ze_physical_mem_handle_t h = nullptr;
  ZE_CHECK(zePhysicalMemCreate(ctx_.handle(), ctx_.device(), &d, &h));
  return h;
}

void ZeVm::destroy(void* phys) {
  ZE_CHECK(zePhysicalMemDestroy(ctx_.handle(), static_cast<ze_physical_mem_handle_t>(phys)));
}

void ZeVm::map(void* va, size_t bytes, void* phys) {
  ZE_CHECK(zeVirtualMemMap(ctx_.handle(), va, bytes, static_cast<ze_physical_mem_handle_t>(phys), 0,
                           ZE_MEMORY_ACCESS_ATTRIBUTE_READWRITE));
}

void ZeVm::unmap(void* va, size_t bytes) { ZE_CHECK(zeVirtualMemUnmap(ctx_.handle(), va, bytes)); }

}  // namespace l0
