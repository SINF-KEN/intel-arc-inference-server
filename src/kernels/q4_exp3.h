// q4_exp3.h - the int3 routed-expert tile (loader/qwen4exp_layout.h kQ4Tile3U32, common/repack.h
// repack_int3_layout1_cols): per (16 columns, 64 k) 104 u32 - a 2-bit plane of 4 words and a 1-bit plane of 2 words,
// each [word][lane], then layout 1's 8 words of 16 f16 scales. load_tile3 reads the 6 code words of a lane with two
// sub-group block reads and makes layout 1's 8 nibble words from them: nibble = code + 4 (code = level + 4, levels
// -4 .. 3), so every int4 decode that takes q - 8 a nibble (dot8's signext4(q ^ 8), the int8 DPAS's s4 operand
// q ^ 8) reads the int3 level code - 4 with no other change. The includer has cl_intel_subgroups.
#define TILE3_U32 104
#define TILE3_SCALES 96   /* the scales' first word in a tile */

inline void load_tile3(const __global uint* restrict tile, uint* wv) {
  const uint4 p = intel_sub_group_block_read4(tile);        // the 2-bit plane: words 0..3 of the lane
  const uint2 q = intel_sub_group_block_read2(tile + 64);   // the 1-bit plane: words 4..5
  wv[0] = (p.s0 & 0x33333333u) + 0x44444444u + ((q.s0 & 0x11111111u) << 2);
  wv[1] = ((p.s0 >> 2) & 0x33333333u) + 0x44444444u + (((q.s0 >> 1) & 0x11111111u) << 2);
  wv[2] = (p.s1 & 0x33333333u) + 0x44444444u + (((q.s0 >> 2) & 0x11111111u) << 2);
  wv[3] = ((p.s1 >> 2) & 0x33333333u) + 0x44444444u + (((q.s0 >> 3) & 0x11111111u) << 2);
  wv[4] = (p.s2 & 0x33333333u) + 0x44444444u + ((q.s1 & 0x11111111u) << 2);
  wv[5] = ((p.s2 >> 2) & 0x33333333u) + 0x44444444u + (((q.s1 >> 1) & 0x11111111u) << 2);
  wv[6] = (p.s3 & 0x33333333u) + 0x44444444u + (((q.s1 >> 2) & 0x11111111u) << 2);
  wv[7] = ((p.s3 >> 2) & 0x33333333u) + 0x44444444u + (((q.s1 >> 3) & 0x11111111u) << 2);
}
