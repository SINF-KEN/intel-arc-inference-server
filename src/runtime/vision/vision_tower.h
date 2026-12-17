#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "kernels/vision/vision_kernels.h"
#include "l0/context.h"

// The Qwen family's vision tower on one card: the 27-block ViT and its patch merger (model.visual.*), the image
// features the prompt's <|image_pad|> positions are filled with. Qwen3.8-27B, Qwen3.8-Flash-Next
// and Qwen4-35B-A3B ship the same tower; only the merger's output width differs (their text hidden size: 5120,
// 2560, 2048). Layouts and rounding: docs/12-kernels.md ("Vision
// tower kernels") and docs/13-loader.md ("The vision tower's weights"); the reference is the transformers class each
// checkpoint builds (Qwen3_5VisionModel, Qwen4ExpVisionModel, Qwen4MoeVisionModel: tools/oracle/qwen4_vision_ref.py).
namespace runtime::vision {

// config.json's vision_config, held to what the kernels are built for (out_hidden: the model's own; heads and merge:
// kernels::vision's).
struct VisionDesc {
  uint32_t depth = 27, hidden = 1152, heads = kernels::vision::kHeads, head_dim = 72, mlp = 4304, patch = 16,
           temporal = 2, merge = kernels::vision::kMerge, in_channels = 3, out_hidden = 2048, pos_side = 48;
  float rope_theta = 10000.f, eps = 1e-6f;
  uint32_t patch_dim() const { return in_channels * temporal * patch * patch; }
  bool operator==(const VisionDesc&) const = default;
};

// `snapshot_dir`'s vision_config; throws naming the field (and the value it holds) that is not the one the
// kernels are built for, or when the config has no vision_config. Its text_config.rope_parameters (or the top level's)
// mrope_section and mrope_interleaved, when given, must be the M-RoPE builds' (kernels::vision::kMropeSection).
VisionDesc vision_desc(const std::string& snapshot_dir);
// vision_config is present and the checkpoint's index (or its one file) holds model.visual.* tensors.
bool has_vision(const std::string& snapshot_dir);
// What the tower allocates on its device for weights, and for scratch for one image of up to `max_patches` patches
// (t * h * w): the sums of the two Level Zero allocations the constructor makes, byte for byte.
size_t weight_bytes(const VisionDesc& d);
size_t scratch_bytes(const VisionDesc& d, uint32_t max_patches);

class VisionTower {
 public:
  // model.visual.* from `snapshot_dir` onto `ctx`'s device (the linears transposed and padded for pf_gemm at load),
  // scratch for images of up to `max_patches` patches. Throws on a missing or mis-shaped tensor, naming it.
  VisionTower(l0::Context& ctx, const std::string& snapshot_dir, const VisionDesc& d, uint32_t max_patches);
  ~VisionTower();
  VisionTower(const VisionTower&) = delete;
  VisionTower& operator=(const VisionTower&) = delete;

  // One image: `patches` bf16 [t*h*w][patch_dim] in the image processor's order (host memory); `out` bf16
  // [t*h*w / merge^2][out_hidden] (host memory). Blocks until the device is done. The tower's work goes on its own
  // immediate lists (the compute list, which the host waits for before each copy on its synchronous copy list) over
  // its own allocations, so other lists may run on the card meanwhile: b70-serve encodes on the request's thread
  // beside other requests' decode, one encode at a time (server::VisionIface's tower lock). Throws when h or w is not a
  // multiple of merge, a grid side is 0, or t*h*w > max_patches. Each of the t frames is attended on its own.
  void encode(const uint16_t* patches, uint32_t grid_t, uint32_t grid_h, uint32_t grid_w, uint16_t* out);
  uint32_t max_patches() const { return max_patches_; }
  // the last encode's wall time (the host-to-device and device-to-host copies included)
  double last_ms() const { return last_ms_; }

  // The last encode's final block output, bf16 [rows][hidden] (before the merger): for the test to tell a tower
  // fault from a merger fault. `rows` <= the last encode's patches.
  void read_hidden(uint16_t* out, uint32_t rows);
  // weight_bytes + scratch_bytes as allocated
  size_t device_bytes() const;

 private:
  struct Device;
  std::unique_ptr<Device> dev_;
  uint32_t max_patches_;
  double last_ms_ = 0;
};

}  // namespace runtime::vision
