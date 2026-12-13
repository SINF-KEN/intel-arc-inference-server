// tree_desc.h - a draft tree verified in the 16-row tap list (the TREE builds), as the kernels and the host see it.
// Shared by OpenCL C and C++ (runtime::TreeDesc in src/runtime/control.h static_asserts the same offsets).
//
// The description sits in Control's words from CTRL_TREE (Control::tree, over deep_cur: a drafter's engine builds no
// 32- or 64-row list). Byte offsets inside it:
//   TREE_PARENT  uchar [16]  row r's parent row (row 0 is the anchor, the pending id; its parent byte is unused)
//   TREE_DEPTH   uchar [16]  row r's depth (the anchor 0): its RoPE position and conv window are pos + depth
//   TREE_ANC     ushort[16]  row r's ancestors and itself, bit j for list row j: the list keys row r sees
//   TREE_SCHED   uchar [16][4] the GDN visiting order (runtime::tree_schedule): {row, restore slot, save slot, 0},
//                            0xFF = none; TREE_ROWS steps, the anchor's first
//   TREE_PATH    uchar [16]  the committed path: path[d] the list row at depth d (path[0] = 0), TREE_PATH_N entries
//   TREE_ROWS    uint        rows the tree holds (1 + its nodes, <= 16); rows past it run but are never committed
//   TREE_PATH_N  uint        the committed rows (j + 1); 0 moves nothing
// A chain (parent r - 1, depth r, anc (2 << r) - 1, steps 0..15 with no save or restore) is the chain list exactly.
#ifndef B70_TREE_DESC_H
#define B70_TREE_DESC_H
#define TREE_PARENT 0
#define TREE_DEPTH 16
#define TREE_ANC 32
#define TREE_SCHED 64
#define TREE_PATH 128
#define TREE_ROWS 144
#define TREE_PATH_N 148
#define TREE_BYTES 152
#define TREE_NONE 0xFF
#define TREE_SLOTS 3   /* saved GDN states at once (runtime::kTreeSlots) */
#endif
