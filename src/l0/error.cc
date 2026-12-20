#include "l0/error.h"

#include "common/enum_reflect.h"

namespace l0 {
const char* result_name(ze_result_t r) {
  if (const char* name = common::enum_name(r)) return name;
  static thread_local char buf[32];
  std::snprintf(buf, sizeof buf, "ze_result_t(0x%x)", static_cast<unsigned>(r));
  return buf;
}
}  // namespace l0
