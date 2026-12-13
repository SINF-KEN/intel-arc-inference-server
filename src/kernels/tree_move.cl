// tree_move.cl - after a draft tree's verify, the committed path's rows moved to the chain's places.
//
//   tree_move(ctrl, buf, par_stride, layer_stride, row_stride, width, pos_mode, ring)
//                                                          grid (ceil(width / 256), layers), WG 256
//
// A tree list (tree_desc.h) writes row r's KV, pending GDN rows, conv input and taps at list index r; the committed path
// (TREE_PATH, TREE_PATH_N = j + 1 rows, path[0] = 0) is rows path[0..j] at depths 0..j. Copying row path[d] to row d
// for every d makes every buffer what the chain list of the same ids leaves, so the commit, the next step's replay, the
// ring and the drafter's projection read rows 0..j as after a chain. A path row is at or past its depth (a row's
// ancestors come before it), so walking d upward reads every source before any copy can land on it, and writes no
// row a later copy still reads; a work-item owns its words in every row. Run after Engine::commit set pos (the verify's
// position is ctrl pos - TREE_PATH_N).
//
// The buffer: `layers` slices `layer_stride` ushorts apart, rows `row_stride` apart, `width` ushorts moved a row (bf16
// words or fp32 halves alike, bit for bit). Row r sits at index r (pos_mode 0: the list's rows - pending rows, taps)
// or at position vpos + r (pos_mode 1: KV rows), modulo `ring` where it is not 0 (the conv ring). `par_stride` != 0:
// the buffer is two parities that far apart and the moved one is ctrl[CTRL_PEND]'s (the pending rows the verify
// wrote, which the commit made the replayed parity).
#include "tree_desc.h"
#ifndef CTRL_POS
#error "tree_move: CTRL_POS, CTRL_PEND and CTRL_TREE must be defined"
#endif

__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void tree_move(__global const uint* restrict ctrl, __global ushort* restrict buf, ulong par_stride,
                        ulong layer_stride, ulong row_stride, uint width, uint pos_mode, uint ring) {
  __global const uchar* t = (__global const uchar*)(ctrl + CTRL_TREE);
  const uint n = *(__global const uint*)(t + TREE_PATH_N);
  const uint w = get_group_id(0) * 256u + get_local_id(0);
  if (n < 2u || w >= width) return;
  const uint vpos = pos_mode ? ctrl[CTRL_POS] - n : 0u;
  __global ushort* b = buf + (size_t)get_group_id(1) * layer_stride +
                       (par_stride ? (size_t)((ctrl[CTRL_PEND] >> 8) & 1u) * par_stride : 0);
  for (uint d = 1; d < n; ++d) {
    const uint s = t[TREE_PATH + d];
    if (s == d) continue;
    uint rs = vpos + s, rd = vpos + d;
    if (ring) {
      rs %= ring;
      rd %= ring;
    }
    b[(size_t)rd * row_stride + w] = b[(size_t)rs * row_stride + w];
  }
}
