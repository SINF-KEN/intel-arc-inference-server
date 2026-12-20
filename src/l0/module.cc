#include "l0/module.h"
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <string_view>
#include <vector>
#include "l0/error.h"
#include "l0/kernel.h"

namespace l0 {
Module::Module(Context& ctx, const std::string& bin_path) {
  std::ifstream f(bin_path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open kernel binary: " + bin_path);
  std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());

  ze_module_desc_t d{};
  d.stype = ZE_STRUCTURE_TYPE_MODULE_DESC;
  d.format = ZE_MODULE_FORMAT_NATIVE;
  d.inputSize = bytes.size();
  d.pInputModule = bytes.data();
  ze_module_build_log_handle_t log = nullptr;
  ze_result_t r = zeModuleCreate(ctx.handle(), ctx.device(), &d, &m_, &log);
  if (r != ZE_RESULT_SUCCESS) {
    std::string text;
    if (log) {
      size_t n = 0;
      zeModuleBuildLogGetString(log, &n, nullptr);
      text.resize(n);
      zeModuleBuildLogGetString(log, &n, text.data());
      zeModuleBuildLogDestroy(log);
    }
    if (r == ZE_RESULT_ERROR_INVALID_NATIVE_BINARY) {
      std::ifstream stamp(std::filesystem::path(bin_path).parent_path() / ".ocloc-toolchain");
      constexpr std::string_view key = "B70_OCLOC_DEVICE=";
      std::string target = "unknown";
      for (std::string line; std::getline(stamp, line);)
        if (line.starts_with(key)) target = line.substr(key.size());
      const uint32_t ip = ctx.ip_version();
      throw std::runtime_error(std::format("zeModuleCreate({}) -> {}: {} (device ID 0x{:04X}, IP version {}), "
                                           "kernel build target {}: the kernels are built for another GPU die; "
                                           "rebuild with -DB70_OCLOC_DEVICE=<ocloc device of this card>\n{}",
                                           bin_path, result_name(r), ctx.name(), ctx.props().deviceId,
                                           ip ? std::format("0x{:08X}", ip) : "unavailable", target, text));
    }
    throw std::runtime_error("zeModuleCreate(" + bin_path + ") -> " + result_name(r) + "\n" + text);
  }
  if (log) zeModuleBuildLogDestroy(log);
}
Module::~Module() {
  if (m_) zeModuleDestroy(m_);
}
Kernel Module::kernel(const char* name) { return Kernel(*this, name); }
}  // namespace l0
