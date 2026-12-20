#include "l0/kernel.h"
#include "l0/module.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace l0 {
Kernel::Kernel(Module& m, const char* name) {
  ze_kernel_desc_t d{};
  d.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
  d.pKernelName = name;
  ZE_CHECK(zeKernelCreate(m.handle(), &d, &k_));
  static const char* spill_mode = std::getenv("B70_CHECK_SPILL");
  if (spill_mode && *spill_mode) {
    ze_kernel_properties_t kp{};
    kp.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
    if (zeKernelGetProperties(k_, &kp) == ZE_RESULT_SUCCESS && kp.spillMemSize > 0) {
      if (std::strcmp(spill_mode, "error") == 0)
        throw std::runtime_error("l0::Kernel: '" + std::string(name) + "' spills " +
                                 std::to_string(kp.spillMemSize) + " B");
      std::fprintf(stderr, "l0: kernel '%s' spills %u B (private=%u B, max_sg=%u)\n",
                   name, kp.spillMemSize, kp.privateMemSize, kp.maxSubgroupSize);
    }
  }
}
Kernel::~Kernel() {
  if (k_) zeKernelDestroy(k_);
}
}  // namespace l0
