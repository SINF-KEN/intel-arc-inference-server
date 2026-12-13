#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include <map>

#include "loader/safetensors.h"
#include "model/lfm3.h"

// LFM3's text weights out of d1-Omni-2B's checkpoint (`model.language_model.*`; the media parts are skipped), as the
// prompt pass holds them: every linear bf16 untransposed [K][N] (N padded to 256 with zero columns, the shape-free
// pf_gemm's B), gate||up in 16-column blocks (pf_gemm's SiLU epilogue), the norms' w and the conv taps fp32. Host
// only: lfm3_plan_test holds the layouts to the checkpoint's [N][K] element for element.
namespace loader {

inline constexpr const char* kLfm3Root = "model.language_model.";

// [N][K] bf16 rows -> [K][pad256(N)]
std::vector<uint16_t> lfm3_transpose(const uint16_t* w, uint32_t N, uint32_t K);
// gate [I][K], up [I][K] -> [K][2I] in 16-column blocks: gate cols 16b..16b+15, then up's
std::vector<uint16_t> lfm3_interleave16(const uint16_t* gate, const uint16_t* up, uint32_t I, uint32_t K);

// The checkpoint's text tensors by their names under kLfm3Root; each read checks its dtype (BF16) and shape.
class Lfm3Checkpoint {
 public:
  explicit Lfm3Checkpoint(const std::string& snapshot);
  const uint16_t* bf16(const std::string& name, std::vector<uint64_t> shape) const;
  std::vector<float> f32(const std::string& name, uint64_t n) const;   // a norm's w / the conv taps, widened

 private:
  SafetensorsSet set_;
};

// Our W8A8 export of d1-Omni-2B (urakozz/d1-Omni-2B-W8A8-AutoRound, d1-w8a8.safetensors, format `b70-d1-w8a8` v1):
// `layers.<i>.<linear>.w8` int8 [Kq / 4][Np][4] (VNNI-4 words of W R_K's int8, one slab over all Np columns) and
// `.ws` fp32 [Np] (the column scales), Kq / Np = K / N rounded up to 1024. The file's format, version, checkpoint
// revision and layer types are checked against `d` and the bf16 checkpoint's revision.
class Lfm3W8a8 {
 public:
  static constexpr const char* kRevision = "a0b7ef8eb06a45718a171cf08ac774a5d34432b8";   // d1-Omni-2B's, quantised
  Lfm3W8a8(const std::string& path, const model::Lfm3Desc& d);
  struct Linear {
    const void* w8;
    const float* ws;
    uint32_t Kq, Np;
  };
  // `name`: layer-relative, e.g. "layers.3.feed_forward.w13" (N, K: the linear's unpadded shape)
  Linear linear(const std::string& name, uint32_t N, uint32_t K) const;

 private:
  std::string path_;
  MappedFile file_;
  size_t data_start_ = 0;
  std::map<std::string, TensorInfo> tensors_;
};

}  // namespace loader
