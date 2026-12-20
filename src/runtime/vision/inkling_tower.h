#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "kernels/vision/vision_kernels.h"
#include "l0/context.h"

// Inkling 2 Mini's vision tower on one card: the 23-block ViT (width 1024, 16 heads of 64, layer-scaled, LayerNorm
// 1e-5, exact GELU, axial 2D RoPE, a class token in front of the patches) and its two-Linear projector
// (model.visual.*), the image features the prompt's image pads are replaced with. Layouts and rounding:
// docs/12-kernels.md ("Inkling's vision tower") and docs/13-loader.md ("Inkling's vision tower weights"); the
// reference is transformers' Inkling2VisionModel (tools/oracle/inkling2_vision_ref.py). Pixels come from
// vision::preprocess_inkling (src/vision/inkling_image.h), which also says how many tokens an image becomes.
namespace runtime::vision {

// config.json's vision_config, held to what the kernels are built for (heads and merge: kernels::vision's). text_hidden
// (the projector's output, the text model's width) is not built in: transformers' default is 4,608 (Inkling-2-Small's),
// and Inkling 2 Mini's config gives 2,304.
struct InklingDesc {
  uint32_t depth = 23, hidden = 1024, heads = kernels::vision::kHeads, head_dim = 64, mlp = 4096, patch = 20,
           merge = kernels::vision::kMerge, in_channels = 3, proj_hidden = 4096, text_hidden = 4608, pos_side = 32;
  float rope_theta = 10000.f, eps = 1e-5f;
  uint32_t patch_dim() const { return in_channels * patch * patch; }   // 1,200
  uint32_t tile() const { return patch * merge; }                      // 40: the pixels along an image token
  bool operator==(const InklingDesc&) const = default;
};

// `snapshot_dir`'s vision_config; throws naming the field (and the value it holds) that is not the one the kernels
// are built for, or when the config has no vision_config.
InklingDesc inkling_vision_desc(const std::string& snapshot_dir);
// vision_config is an inkling2_vision one and the checkpoint's index (or its one file) holds model.visual.* tensors.
bool has_inkling_vision(const std::string& snapshot_dir);
// What the tower allocates on its device for weights, and for scratch for one image of up to `max_patches` patches
// (4 per image token; the class token's row is counted in): the sums of the two Level Zero allocations the
// constructor makes, byte for byte.
size_t weight_bytes(const InklingDesc& d);
size_t scratch_bytes(const InklingDesc& d, uint32_t max_patches);

class InklingTower {
 public:
  // model.visual.* from `snapshot_dir` onto `ctx`'s device (the linears transposed and padded for pf_gemm at load),
  // scratch for images of up to `max_patches` patches. Throws on a missing or mis-shaped tensor, naming it.
  InklingTower(l0::Context& ctx, const std::string& snapshot_dir, const InklingDesc& d, uint32_t max_patches);
  ~InklingTower();
  InklingTower(const InklingTower&) = delete;
  InklingTower& operator=(const InklingTower&) = delete;

  // One image: `patches` bf16 [rows * cols][4 * patch_dim] as preprocess_inkling makes them (host memory); `out` bf16
  // [rows * cols][text_hidden] (host memory), one row per image token in raster order. The grid is in IMAGE TOKENS
  // (preprocess_inkling's grid_t = 1, grid_h = rows, grid_w = cols; the tower's own patch grid is merge times that).
  // Blocks until the device is done. The tower's work goes on its own immediate lists (the compute list, which the
  // host waits for before each copy on its synchronous copy list) over its own allocations, so other lists may run on
  // the card meanwhile: b70-serve encodes on the request's thread beside other requests' decode, one encode at a time
  // (server::VisionIface's tower lock). Throws when grid_t is not 1, a grid side is 0, or the image has more than
  // max_patches / merge^2 tokens.
  void encode(const uint16_t* patches, uint32_t grid_t, uint32_t grid_h, uint32_t grid_w, uint16_t* out);
  uint32_t max_patches() const { return max_patches_; }
  // the last encode's wall time (the host-to-device and device-to-host copies included)
  double last_ms() const { return last_ms_; }

  // The last encode's final block output, bf16 [1 + 4 * tokens][hidden] (the class token's row first, before the
  // projector): for the test to tell a tower fault from a projector fault. `rows` <= 1 + the last encode's patches.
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
