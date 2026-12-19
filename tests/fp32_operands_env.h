#pragma once
// The host plan tests run twice: as built, and as their *_fp32_operands twins (tests/CMakeLists.txt), whose
// environment holds B70_TEST_FP32_OPERANDS=1 - then the planner's terms are the int8 prompt pass's fp32-operand
// forms (runtime/prefill/fp32_operands.h; every operand of fp32_operands() and fp32_op()), so every combination a test plans is planned in both forms in one build.
#include <cstdlib>
#include <cstring>

#include "runtime/prefill/fp32_operands.h"

inline void fp32_operands_from_env() {
  const char* e = std::getenv("B70_TEST_FP32_OPERANDS");
  if (e && std::strcmp(e, "1") == 0) {
    runtime::prefill::testing::set_fp32_operands(true);
    runtime::prefill::testing::set_fp32_ops(runtime::prefill::kFp32OpsAll);
  }
}
