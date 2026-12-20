#pragma once
// The hardware gate on the devices the driver shows (cli/hardware_check.h holds the rule and its reasons).
#include <cstdio>
#include <print>
#include <string>
#include <vector>

#include "cli/hardware_check.h"
#include "l0/context.h"

namespace cli {

// The gate on the devices the driver shows. Opens no context and reads no model file with 1 or 2 GPUs; with 3 or 4 it
// times a peer copy between the cards that could be paired.
inline Hardware hardware_gate() {
  const std::vector<l0::GpuInfo> gpus = l0::Context::gpu_infos();
  validate_visible_gpus(gpus);
  const uint32_t n = static_cast<uint32_t>(gpus.size());
  std::vector<std::vector<bool>> peer(n, std::vector<bool>(n, false));
  std::vector<std::vector<double>> bw(n, std::vector<double>(n, 0.0));
  if (n >= 2) {
    for (uint32_t i = 0; i < n; ++i)
      for (uint32_t j = 0; j < n; ++j)
        if (i != j) peer[i][j] = l0::Context::peer_access(i, j);
  }
  if (n >= 3) {
    const std::vector<std::pair<uint32_t, uint32_t>> probe_pairs = candidate_probe_pairs(n, peer);
    const std::vector<double> measured = l0::Context::peer_bandwidth_gbps(n, probe_pairs);
    for (size_t k = 0; k < probe_pairs.size(); ++k) {
      const auto [a, b] = probe_pairs[k];
      bw[a][b] = bw[b][a] = measured[k];
    }
  }
  Hardware hw = check_hardware(gpus, peer, bw);
  hw.driver_build = l0::Context::driver_build();
  if (!hw.pairs.empty()) active_pair = hw.pairs[0];
  for (uint32_t i = 0; i < hw.visible; ++i) std::println(stderr, "{}", card_line(hw.gpus[i], i));
  if (hw.visible == 3 && !hw.pairs.empty())
    std::println(stderr, "sorry only 2 out of 3 GPUs could be used at the moment, we support 1, 2, 4; "
                         "using pair {{{}, {}}} ({:.1f} GB/s)",
                 hw.pairs[0][0], hw.pairs[0][1], hw.pair_bw_gbps[0]);
  else if (hw.visible == 4 && hw.pairs.size() == 2)
    std::println(stderr, "hardware: paired {{{}, {}}} ({:.1f} GB/s) and {{{}, {}}} ({:.1f} GB/s)",
                 hw.pairs[0][0], hw.pairs[0][1], hw.pair_bw_gbps[0],
                 hw.pairs[1][0], hw.pairs[1][1], hw.pair_bw_gbps[1]);
  for (const std::string& line : guc_warnings(hw)) std::println(stderr, "{}", line);
  if (const std::string line = driver_warning(hw.driver_build); !line.empty()) std::println(stderr, "{}", line);
  if (hw.experimental)
    std::println(stderr, "warning: Intel Arc Pro B60 support is experimental (ALLOW_B60_EXPERIMENT=1): not yet properly "
                         "tested; it runs the same kernels as the B65. No guarantees - at your own risk");
  if (hw.untested) {
    const CardModel* m = hw.gpus.empty() ? nullptr : card_model(hw.gpus[0].device_id);
    const char* name = m ? m->name : "this card";
    std::println(stderr, "note: this engine is tuned and tested on the Intel Arc Pro B70; the {} runs the same "
                         "kernels but has not been tested", name);
  }
  return hw;
}

}  // namespace cli
