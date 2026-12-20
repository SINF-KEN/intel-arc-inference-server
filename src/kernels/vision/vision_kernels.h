#pragma once
#include <string>

// The vision tower's binaries by name (src/kernels/vision/CMakeLists.txt) and the shapes they are built for. Every
// kernel's `__kernel` entry is the file's name (vis_epi's six forms share the entry `vis_epi`).
namespace kernels::vision {

// Shapes the towers' kernels bake in, which the host otherwise takes from the checkpoint (VisionDesc / InklingDesc
// heads and merge): 16 heads (`#define HEADS 16` in vis_flash_attn.cl and vis_attn.cl, vis_attn_hd.cl's default) and
// the 2 x 2 merge blocks vis_embed.cl's vis_embed_pos and vis_qkv.cl walk the patches in (`bw = grid_w / 2`,
// `within / (4 * bw)`). vision_desc and inkling_vision_desc refuse a config that differs; vision_kernel_shapes_test
// reads the sources for these values.
inline constexpr unsigned kHeads = 16, kMerge = 2;

// The Qwen family's M-RoPE builds of the text model's attention and indexer preps (src/kernels/mrope.h, the _MR
// kernels) bake text_config.rope_parameters.mrope_section [11, 11, 10], interleaved: frequency i is h's when
// i % 3 == 1 and i < MROPE_H_END = 3 * 11, w's when i % 3 == 2 and i < MROPE_W_END = 3 * 10
// (src/kernels/CMakeLists.txt's MROPE_DECODE_DEFINES and MROPE_ROWS_DEFINES). vision_desc refuses a checkpoint whose
// config says otherwise; vision_kernel_shapes_test reads both defines.
inline constexpr unsigned kMropeSection[3] = {11, 11, 10};
inline constexpr unsigned kMropeHEnd = 3 * kMropeSection[1], kMropeWEnd = 3 * kMropeSection[2];

// vis_epi's epilogue after the GEMM's fp32 sums; ResidScaled (Inkling's layer scale) takes the scale vector as one more
// argument; BiasSilu is the 1x1 convolutions of d1-Omni-2B's audio downsampler
enum class Epi { Bias, Resid, GeluTanh, GeluErf, ResidScaled, BiasSilu };
inline std::string epi_variant(Epi e) {
  switch (e) {
    case Epi::Bias: return "vis_epi_bias";
    case Epi::Resid: return "vis_epi_resid";
    case Epi::GeluTanh: return "vis_epi_gelu_tanh";
    case Epi::GeluErf: return "vis_epi_gelu_erf";
    case Epi::ResidScaled: return "vis_epi_resid_scaled";
    case Epi::BiasSilu: return "vis_epi_bias_silu";
  }
  return "";
}

// work-group sizes: the grid is one group a patch row (vis_ln, vis_epi, vis_embed_pos, vis_qkv) or 64 queries a head
// (vis_attn, vis_attn_hd64; vis_flash_attn, vis_flash_attn_hd64: 8 rows x RB x NSG of its source)
inline constexpr unsigned kAttnQueries = 64;
inline constexpr unsigned kFlashQueries = 64;

}  // namespace kernels::vision
