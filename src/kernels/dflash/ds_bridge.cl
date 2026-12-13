// ds_bridge.cl - the DSpine drafter's code bridge between its layers (tencent/Qwen3.8-27B-DSpine-b16): the kernels
// around the bridge's three bf16 linears. Every op chain has a host twin in tests/kernels/dflash_ref.h (bridge_in,
// bridge_codes, bridge_message, bridge_out; same order, FP_CONTRACT off); the semantics are dspine_mlx's
// DSpineCodeBridge (tools/oracle/dspine_ref.py's _bridge) in the drafter's fp32 residual numerics.
//
// After layer i's MLP the residual rows `resid` (fp32 [M][H], row 0 the anchor) are the bridge's raw rows:
//
//   ds_bridge_in    grid (1, M), WG 256: rms = sqrt(max(Σx² / H, FLT_MIN)) (Σx² as df_norm's), xn = bf16(x / (rms +
//                   BEPS)) - the read projection's input - and rms kept for ds_bridge_out
//   (linear)        projected = xn · read_i^T (5120 -> CODE)
//   ds_codes        grid (1, M), WG 256: codes = bf16(sqrt(CODE) · p / (||p|| + BEPS)), ||p||² as Σx² above over CODE
//   (linear)        packed = codes · [gate; predecessor_gate; prev]^T (CODE -> 3 RANK: q | s | v)
//   ds_message      grid (ceil(RANK / 256), M): row 0 zero; row t >= 1 message = bf16(sigmoid(q[t] + s[t - 1] + bias)
//                   · v[t - 1]) with q, s, v the bf16 roundings of packed, and row 0's s | v the serial table's TSV
//                   row of the anchor (its code is the anchor's codebook row, which the engine does not keep: TSV is
//                   bf16((sqrt(CODE) · codebook) · [predecessor_gate; prev]^T), the same code times the same weights)
//   (linear)        delta = message · feature_write_i^T (RANK -> H)
//   ds_bridge_out   grid (1, M), WG 256: rows t >= 1 resid += rms · delta (row 0 unchanged), then the next layer's
//                   input norm (or the final norm) as df_norm: fp32 h and its bf16 copy x
//   ds_base         grid (ceil(H / 256), M), after the last layer's ds_bridge_in: xb = bf16(raw · norm_w), the raw rows
//                   (resid before the last write) times the final norm's weight - the serial walk's base logits are
//                   df_rerank's dots of these rows with the picked candidates' head rows
//
// sigmoid is 1 / (1 + exp(-x)): within a bf16 ulp of the twin (exp is not correctly rounded), every other op bitwise.
#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_subgroups : enable

#ifndef H
#error "H (the drafter's hidden size) must be defined"
#endif
#ifndef M
#define M 16
#endif
#ifndef WG
#define WG 256
#endif
#ifndef EPS
#define EPS 1e-06f
#endif
#ifndef BEPS
#define BEPS 1e-06f
#endif
#if !defined(CODE) || !defined(RANK) || !defined(VROWS)
#error "CODE (the code width), RANK (the message width) and VROWS (TSV's rows) must be defined"
#endif

inline ushort f2bf(float f) {
  const uint u = as_uint(f);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (ushort)0x7FC0;   // NaN
  return (ushort)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
inline float bf16f(ushort h) { return as_float(((uint)h) << 16); }
inline float rbf(float f) { return bf16f(f2bf(f)); }

// df_prep.cl's tree_sum: the WG lanes' partials through SLM, sub-group slices pairwise, then the sub-group shuffles.
#define TSG 16
inline float tree_sum(float v, __local float* red) {
  const uint lane = get_sub_group_local_id();
  red[get_local_id(0)] = v;
  barrier(CLK_LOCAL_MEM_FENCE);
  float a[WG / TSG];
  for (uint g = 0; g < WG / TSG; ++g) a[g] = red[g * TSG + lane];
  for (uint s = WG / TSG / 2; s > 0; s >>= 1)
    for (uint g = 0; g < s; ++g) a[g] = a[g] + a[g + s];
  float t = a[0];
  for (uint s = TSG / 2; s > 0; s >>= 1) t = t + intel_sub_group_shuffle_xor(t, s);
  return t;
}
#define NPER ((H + WG - 1) / WG)
#define CPER ((CODE + WG - 1) / WG)

__attribute__((intel_reqd_sub_group_size(TSG)))
__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void ds_bridge_in(__global const float* restrict resid, __global ushort* restrict xn,
                           __global float* restrict rms_out) {
  __local float red[WG];
  const uint r = get_group_id(1), lid = get_local_id(0);
  __global const float* s = resid + (size_t)r * H;
  float sv[NPER];
  float a = 0.0f;
  for (uint k = 0; k < NPER; ++k) {
    const uint i = lid + k * WG;
    sv[k] = i < H ? s[i] : 0.0f;
    if (i < H) a = a + sv[k] * sv[k];
  }
  const float rms = sqrt(fmax(tree_sum(a, red) / (float)H, FLT_MIN));
  const float d = rms + BEPS;
  for (uint k = 0; k < NPER; ++k) {
    const uint i = lid + k * WG;
    if (i < H) xn[(size_t)r * H + i] = f2bf(sv[k] / d);
  }
  if (lid == 0) rms_out[r] = rms;
}

__attribute__((intel_reqd_sub_group_size(TSG)))
__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void ds_codes(__global const float* restrict proj, __global ushort* restrict codes) {
  __local float red[WG];
  const uint r = get_group_id(1), lid = get_local_id(0);
  __global const float* s = proj + (size_t)r * CODE;
  float sv[CPER];
  float a = 0.0f;
  for (uint k = 0; k < CPER; ++k) {
    const uint i = lid + k * WG;
    sv[k] = i < CODE ? s[i] : 0.0f;
    if (i < CODE) a = a + sv[k] * sv[k];
  }
  const float d = sqrt(tree_sum(a, red)) + BEPS;
  const float scale = sqrt((float)CODE);
  for (uint k = 0; k < CPER; ++k) {
    const uint i = lid + k * WG;
    if (i < CODE) codes[(size_t)r * CODE + i] = f2bf(scale * sv[k] / d);
  }
}

// packed: fp32 [M][3 RANK] (q | s | v); tsv: bf16 [VROWS][2 RANK] (s | v); bias fp32 [RANK]; msg: bf16 [M][RANK].
__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void ds_message(__global const uint* restrict ctrl, __global const float* restrict packed,
                         __global const ushort* restrict tsv, __global const float* restrict bias,
                         __global ushort* restrict msg) {
  const uint t = get_group_id(1), j = get_group_id(0) * WG + get_local_id(0);
  if (j >= RANK) return;
  if (t == 0) {
    msg[j] = 0;
    return;
  }
  float s, v;
  if (t == 1) {
    uint id = ctrl[CTRL_CUR];
    if (id >= (uint)VROWS) id = 0;   // an engine bug, not a token: never read past the table
    s = bf16f(tsv[(size_t)id * 2 * RANK + j]);
    v = bf16f(tsv[(size_t)id * 2 * RANK + RANK + j]);
  } else {
    s = rbf(packed[(size_t)(t - 1) * 3 * RANK + RANK + j]);
    v = rbf(packed[(size_t)(t - 1) * 3 * RANK + 2 * RANK + j]);
  }
  const float q = rbf(packed[(size_t)t * 3 * RANK + j]);
  const float g = 1.0f / (1.0f + exp(-((q + s) + bias[j])));
  msg[(size_t)t * RANK + j] = f2bf(g * v);
}

__attribute__((intel_reqd_sub_group_size(TSG)))
__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void ds_bridge_out(__global float* restrict resid, __global const float* restrict delta,
                            __global const float* restrict rms, __global const float* restrict w,
                            __global float* restrict h, __global ushort* restrict x) {
  __local float red[WG];
  const uint r = get_group_id(1), lid = get_local_id(0);
  __global float* s = resid + (size_t)r * H;
  const float rr = rms[r];
  float sv[NPER];
  float a = 0.0f;
  for (uint k = 0; k < NPER; ++k) {
    const uint i = lid + k * WG;
    sv[k] = 0.0f;
    if (i < H) {
      sv[k] = r == 0 ? s[i] : s[i] + rr * delta[(size_t)r * H + i];
      if (r != 0) s[i] = sv[k];
      a = a + sv[k] * sv[k];
    }
  }
  const float rstd = 1.0f / sqrt(tree_sum(a, red) / (float)H + EPS);
  for (uint k = 0; k < NPER; ++k) {
    const uint i = lid + k * WG;
    if (i >= H) break;
    const float v = (sv[k] * rstd) * w[i];
    h[(size_t)r * H + i] = v;
    x[(size_t)r * H + i] = f2bf(v);
  }
}

__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void ds_base(__global const float* restrict resid, __global const float* restrict w,
                      __global ushort* restrict xb) {
  const uint r = get_group_id(1), i = get_group_id(0) * WG + get_local_id(0);
  if (i < H) xb[(size_t)r * H + i] = f2bf(resid[(size_t)r * H + i] * w[i]);
}
