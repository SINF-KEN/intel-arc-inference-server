// intel_matrix_emu.h - the Intel sub-group extensions the vision tower's DPAS attention uses, written in plain OpenCL C
// over PoCL's sub-groups (cl_khr_subgroups, cl_khr_subgroup_shuffle, a SIMD16 split by intel_reqd_sub_group_size), so
// tools/probe/vision_pocl.py can run src/kernels/vision/vis_flash_attn.cl on the CPU. The probe prepends this text to
// the kernel source; the kernel does not include it.
//
// What is emulated, per lane of a 16-wide sub-group (the arguments are the same in every lane, as on the hardware):
//   2D block reads from global memory, zero for every element outside [0, width) x [0, height):
//     16b_8r16x2c / 16b_8r16x1c        dst[c * 8 + r]  = element (y + r, x + 16 c + lane)
//     transpose_32b_16r8x1c            dst[i]          = dword (y + lane, x + i)
//     transform_16b_32r16x2c / x1c     dst[c * 16 + i] = element (y + 2 i, x + 16 c + lane) |
//                                                       element (y + 2 i + 1, x + 16 c + lane) << 16
//   intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, acc): lane n, component r = acc.r + sum over k of A[r][k] B[k][n],
//   A[r][k] = lane k's a.r, B[k][n] = half (k & 1) of lane n's b dword k / 2; bf16 x bf16 is exact in fp32, summed in
//   k order with fma. The card's DPAS sums in another order, so a result here proves the layout and the logic, not the
//   card's bits.
//
// The hardware's rules for a 2D block message are checked on every call, and a call that breaks one prints a line
// (from lane 0) and fills its destination with NaN, so the probe's comparison fails loudly:
//   the base is 64-byte aligned; the width is at least 64 bytes and a multiple of 4; the pitch is at least the width
//   and a multiple of 16; width, height and pitch are at most 2^24; the coordinates are the same in every lane.

// A hint to the card's compiler, not an operation: without the kernel's `__builtin_assume(seg_len > 0)` before its tile
// loop ocloc spills 53 registers, and PoCL's splitting of a loop at its sub-group collectives gives wrong results once
// the loop is known to run at least once. Here it does nothing.
#define __builtin_assume(x) ((void)0)

inline bool emu_block_ok(__global void* base, int width, int height, int pitch, int2 c, __constant const char* what) {
  const uint l = get_sub_group_local_id();
  const int x0 = sub_group_broadcast(c.x, 0), y0 = sub_group_broadcast(c.y, 0);   // before any branch: a barrier
  __constant const char* why = 0;
  if (((ulong)base & 63) != 0) why = "base not 64-byte aligned";
  else if (width < 64 || (width & 3) != 0) why = "width under 64 bytes or not a multiple of 4";
  else if (pitch < width || (pitch & 15) != 0) why = "pitch under the width or not a multiple of 16";
  else if (width > (1 << 24) || height > (1 << 24) || pitch > (1 << 24)) why = "surface dimension over 2^24";
  else if (x0 != c.x || y0 != c.y) why = "coordinates differ across lanes";
  if (why && l == 0)
    printf("EMU 2D BLOCK VIOLATION %s: %s (width %d height %d pitch %d x %d y %d)\n", what, why, width, height, pitch,
           c.x, c.y);
  return why == 0;
}

inline ushort emu_ld16(__global void* base, int width, int height, int pitch, int x, int y) {
  if (x < 0 || y < 0 || 2 * x + 2 > width || y >= height) return 0;
  return *(__global const ushort*)((__global const uchar*)base + (long)y * pitch + 2 * x);
}

inline uint emu_ld32(__global void* base, int width, int height, int pitch, int x, int y) {
  if (x < 0 || y < 0 || 4 * x + 4 > width || y >= height) return 0;
  return *(__global const uint*)((__global const uchar*)base + (long)y * pitch + 4 * x);
}

inline void emu_read_16b_8r(__global void* base, int width, int height, int pitch, int2 c, __private ushort* dst,
                            int cols, __constant const char* what) {
  const bool ok = emu_block_ok(base, width, height, pitch, c, what);
  const int lane = (int)get_sub_group_local_id();
  for (int b = 0; b < cols; ++b)
    for (int r = 0; r < 8; ++r)
      dst[b * 8 + r] = ok ? emu_ld16(base, width, height, pitch, c.x + 16 * b + lane, c.y + r) : 0xFFFF;
}

inline void intel_sub_group_2d_block_read_16b_8r16x2c(__global void* base, int width, int height, int pitch, int2 c,
                                                      __private ushort* dst) {
  emu_read_16b_8r(base, width, height, pitch, c, dst, 2, "16b_8r16x2c");
}

inline void intel_sub_group_2d_block_read_16b_8r16x1c(__global void* base, int width, int height, int pitch, int2 c,
                                                      __private ushort* dst) {
  emu_read_16b_8r(base, width, height, pitch, c, dst, 1, "16b_8r16x1c");
}

inline void intel_sub_group_2d_block_read_transpose_32b_16r8x1c(__global void* base, int width, int height, int pitch,
                                                                int2 c, __private uint* dst) {
  const bool ok = emu_block_ok(base, width, height, pitch, c, "transpose_32b_16r8x1c");
  const int lane = (int)get_sub_group_local_id();
  for (int i = 0; i < 8; ++i) dst[i] = ok ? emu_ld32(base, width, height, pitch, c.x + i, c.y + lane) : 0xFFFFFFFFu;
}

inline void emu_read_transform(__global void* base, int width, int height, int pitch, int2 c, __private uint* dst,
                               int cols, __constant const char* what) {
  const bool ok = emu_block_ok(base, width, height, pitch, c, what);
  const int lane = (int)get_sub_group_local_id();
  for (int b = 0; b < cols; ++b)
    for (int i = 0; i < 16; ++i) {
      const int x = c.x + 16 * b + lane;
      dst[b * 16 + i] = ok ? ((uint)emu_ld16(base, width, height, pitch, x, c.y + 2 * i) |
                              ((uint)emu_ld16(base, width, height, pitch, x, c.y + 2 * i + 1) << 16))
                           : 0xFFFFFFFFu;
    }
}

inline void intel_sub_group_2d_block_read_transform_16b_32r16x2c(__global void* base, int width, int height, int pitch,
                                                                 int2 c, __private uint* dst) {
  emu_read_transform(base, width, height, pitch, c, dst, 2, "transform_16b_32r16x2c");
}

inline void intel_sub_group_2d_block_read_transform_16b_32r16x1c(__global void* base, int width, int height, int pitch,
                                                                 int2 c, __private uint* dst) {
  emu_read_transform(base, width, height, pitch, c, dst, 1, "transform_16b_32r16x1c");
}

inline float emu_bf16(uint v) { return as_float(v << 16); }

inline float8 intel_sub_group_bf16_bf16_matrix_mad_k16(short8 a, int8 b, float8 acc) {
  float av[8] = {emu_bf16((ushort)a.s0), emu_bf16((ushort)a.s1), emu_bf16((ushort)a.s2), emu_bf16((ushort)a.s3),
                 emu_bf16((ushort)a.s4), emu_bf16((ushort)a.s5), emu_bf16((ushort)a.s6), emu_bf16((ushort)a.s7)};
  const uint bw[8] = {as_uint(b.s0), as_uint(b.s1), as_uint(b.s2), as_uint(b.s3),
                      as_uint(b.s4), as_uint(b.s5), as_uint(b.s6), as_uint(b.s7)};
  float r[8] = {acc.s0, acc.s1, acc.s2, acc.s3, acc.s4, acc.s5, acc.s6, acc.s7};
  for (int k = 0; k < 16; ++k) {
    const float bk = emu_bf16((bw[k >> 1] >> (16 * (k & 1))) & 0xFFFFu);
    for (int i = 0; i < 8; ++i) r[i] = fma(sub_group_shuffle(av[i], (uint)k), bk, r[i]);
  }
  return (float8)(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
}
