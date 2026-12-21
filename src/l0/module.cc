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
      const uint32_t id = ctx.props().deviceId;
      // The released builds: the default one for the B70 and B65 (bmg-g31), the -bmg-g21 image and tarball for the B60.
      const std::string fix =
          id == 0xE211 ? "an Arc Pro B60 runs the bmg-g21 build: the -bmg-g21 image or tarball, or rebuild with "
                         "-DB70_OCLOC_DEVICE=bmg-g21"
          : id == 0xE223 || id == 0xE222
              ? "an Arc Pro B70 or B65 runs the default build (bmg-g31): the image or tarball without -bmg-g21, or "
                "rebuild with -DB70_OCLOC_DEVICE=bmg-g31"
              : "rebuild with -DB70_OCLOC_DEVICE=<ocloc device of this card>";
      throw std::runtime_error(std::format("zeModuleCreate({}) -> {}: {} (device ID 0x{:04X}, IP version {}), "
                                           "kernel build target {}: the kernels are built for another GPU die; {}\n{}",
                                           bin_path, result_name(r), ctx.name(), id,
                                           ip ? std::format("0x{:08X}", ip) : "unavailable", target, fix, text));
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
