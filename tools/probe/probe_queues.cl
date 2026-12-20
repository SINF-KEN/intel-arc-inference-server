// probe_queues.cl - the busy kernel for probe_queues (can two compute queues run
// at once on one card?). PROBE kernel: no runtime path binds `pq_busy`, no
// production file is touched.
//
// Each work-item runs `iters` fma across 8 independent accumulator chains (so the
// loop is issue-bound, not latency-bound), seeded from `in`, and writes one
// float per work-item - the write keeps the loop alive, the seed keeps the
// compiler from folding it.
__kernel void pq_busy(__global const float* in, __global float* out, uint iters) {
  const uint g = get_global_id(0);
  float a0 = in[g & 1023] + 1.0f, a1 = a0 + 0.1f, a2 = a0 + 0.2f, a3 = a0 + 0.3f;
  float a4 = a0 + 0.4f, a5 = a0 + 0.5f, a6 = a0 + 0.6f, a7 = a0 + 0.7f;
  for (uint i = 0; i < iters; ++i) {
    a0 = fma(a0, a1, 0.9999f); a1 = fma(a1, a2, 0.9998f);
    a2 = fma(a2, a3, 0.9997f); a3 = fma(a3, a4, 0.9996f);
    a4 = fma(a4, a5, 0.9995f); a5 = fma(a5, a6, 0.9994f);
    a6 = fma(a6, a7, 0.9993f); a7 = fma(a7, a0, 0.9992f);
  }
  out[g] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}
