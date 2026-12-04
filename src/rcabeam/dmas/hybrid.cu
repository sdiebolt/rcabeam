// Delay tables for the two independent marginals of DMAS-CCF-ACF.
#include <cuda_runtime.h>

__device__ float2 add(float2 a, float2 b) {
  return make_float2(a.x + b.x, a.y + b.y);
}
__device__ float2 scale(float2 a, float b) {
  return make_float2(a.x * b, a.y * b);
}

// Uniform-grid not-a-knot cubic spline: solve for dz^2 * second derivative.
// The endpoint condition reduces the first/last interior rows to diagonal 6.
extern "C" __global__ void spline(
    const float2 *p, float2 *second, const float *upper, const float *inverse,
    int nl, int nz, int na, int chunk, int count) {
  size_t line = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (line >= (size_t)nl * na * chunk || line % chunk >= count) return;
  size_t stride = (size_t)na * chunk;
  size_t base = (line / stride) * nz * stride + line % stride;
  float2 previous = make_float2(0, 0);
  for (int i = 1; i < nz - 1; ++i) {
    float2 rhs = scale(add(add(p[base + (i - 1) * stride],
                              p[base + (i + 1) * stride]),
                          scale(p[base + i * stride], -2)), 6);
    if (i != 1 && i != nz - 2) rhs = add(rhs, scale(previous, -1));
    previous = scale(rhs, inverse[i]);
    second[base + i * stride] = previous;
  }
  for (int i = nz - 3; i >= 1; --i) {
    previous = add(second[base + i * stride], scale(previous, -upper[i]));
    second[base + i * stride] = previous;
  }
  second[base] = add(scale(second[base + stride], 2), scale(second[base + 2 * stride], -1));
  second[base + (nz - 1) * stride] = add(scale(second[base + (nz - 2) * stride], 2),
                                       scale(second[base + (nz - 3) * stride], -1));
}

// Cubic spline value of an angle table at a fractional position; zero outside.
__device__ float2 lookup(const float2 *p, const float2 *second, size_t lateral,
                         int angle, int frame, int na, int nz, int chunk, float position) {
  int i = (int)floorf(position);
  if (i < 0 || i >= nz - 1) return make_float2(0, 0);
  float w = position - i, a = 1 - w;
  size_t offset = (((size_t)lateral * nz + i) * na + angle) * chunk + frame;
  size_t stride = (size_t)na * chunk;
  float2 value = add(scale(p[offset], a), scale(p[offset + stride], w));
  return add(value, add(scale(second[offset], (a * a * a - a) / 6),
                        scale(second[offset + stride], (w * w * w - w) / 6)));
}

__device__ float2 rotate(float2 x, float4 g) {
  return {x.x * g.y - x.y * g.z, x.x * g.z + x.y * g.y};
}
__device__ float sq(float2 x) { return x.x * x.x + x.y * x.y; }
__device__ float2 lerp2(float2 x, float2 y, float w) {
  return {fmaf(w, y.x - x.x, x.x), fmaf(w, y.y - x.y, x.y)};
}
__device__ float2 sample(const float2 *raw, float pos, int ns, int nt, int t) {
  if (pos < 0 || pos > ns - 1)
    return {};
  int i = (int)pos;
  return lerp2(raw[i * nt + t], raw[min(i + 1, ns - 1) * nt + t], pos - i);
}

// Channel table C(q): sums over steering angles, sampled along the receive
// excess delay. Each table applies the carrier phase of the delay it sums over;
// finish_hybrid applies the other delay's phase exactly.
extern "C" __global__ void channel_table(const float2 *raw, const float4 *tx,
                                         float2 *out, int ns, int nc, int na,
                                         int nt, int nl, int zfirst, int nk,
                                         float step) {
  int entry = blockIdx.x, k = entry % nk, ch = entry / nk % nc,
      line = entry / nk / nc % nl;
  int z = zfirst + entry / nk / nc / nl,
      t = blockIdx.y * blockDim.x + threadIdx.x;
  if (t >= nt)
    return;
  float2 sum = {};
  for (int a = 0; a < na; ++a) {
    float4 b = tx[(z * nl + line) * na + a];
    const float2 *trace = raw + ((size_t)ch * na + a) * ns * nt;
    sum = add(sum, rotate(sample(trace, b.x + k * step, ns, nt, t), b));
  }
  out[(size_t)entry * nt + t] = sum;
}

__device__ float2 table_value(const float2 *p, int row, int nk, int nt, int t,
                              float position) {
  int i = min((int)position, nk - 2);
  p += ((size_t)row * nk + i) * nt + t;
  return lerp2(p[0], p[nt], position - i);
}

// Catmull-Rom interpolation from four samples; linear at the table edges.
__device__ float2 cubic_table(const float2 *p, int row, int nk, int nt, int t,
                              float position) {
  int i = (int)position;
  if (i == 0 || i + 2 >= nk)
    return table_value(p, row, nk, nt, t, position);
  p += ((size_t)row * nk + i) * nt + t;
  float w = position - i, v = 1 - w;
  float2 value = lerp2(p[0], p[nt], w);
  float2 left = add(add(p[-nt], p[nt]), scale(p[0], -2));
  float2 right = add(add(p[0], p[2 * nt]), scale(p[nt], -2));
  return add(value, scale(lerp2(left, right, w), -0.5f * w * v));
}

struct Stats {
  float2 roots, coherent[2];
  float magnitude, energy[2];
  int active;
};
__device__ void channel_stat(Stats &s, float2 v) {
  float m = hypotf(v.x, v.y);
  float w = m > 0 ? rsqrtf(m) : 0;
  s.roots = add(s.roots, {w * v.x, w * v.y});
  s.magnitude += m;
  ++s.active;
}
__device__ void angle_stat(Stats &s, int config, float2 v) {
  s.coherent[config] = add(s.coherent[config], v);
  s.energy[config] += sq(v);
}
__device__ float power(const Stats &s, int na) {
  float dm = sq(s.roots) - s.magnitude;
  if (dm <= 0 || s.magnitude <= 0 || s.active == 0)
    return 0;
  float inv = 1.f / na;
  float r = sq(s.coherent[0]) * inv * inv, q = sq(s.coherent[1]) * inv * inv;
  float var = fmaxf(0, s.energy[0] * inv - r) + fmaxf(0, s.energy[1] * inv - q);
  float num = sqrtf(r) * sqrtf(q), den = r + q + 0.5f * var - num;
  return den > 0 ? dm * (dm / s.active / s.magnitude) * (num / den) : 0;
}
// Each warp covers contiguous slow-time samples of the same output voxel.
__device__ void store_power(float *out, int voxel, float p, int nt) {
  for (int d = 16; d; d /= 2)
    p += __shfl_down_sync(0xffffffff, p, d);
  if ((threadIdx.x & 31) == 0)
    atomicAdd(out + voxel, p / nt);
}

// Angle table A(s): sums over the active aperture, sampled along the steering
// offset.
extern "C" __global__ void angle_plane(const float2 *raw, const float4 *rx,
                                       const float *tx, float2 *out, int nk,
                                       int nc, int na, int ns, int nt) {
  int point = blockIdx.x, a = point % na, k = point / na % nk,
      v = point / na / nk;
  int t = blockIdx.y * blockDim.x + threadIdx.x;
  if (t >= nt)
    return;
  float2 sum = {};
  for (int ch = 0; ch < nc; ++ch) {
    float4 r = rx[(v * nc + ch) * nk + k];
    if (r.w == 0)
      continue;
    const float2 *trace = raw + ((size_t)ch * na + a) * ns * nt;
    sum = add(sum, rotate(sample(trace, r.x + tx[k * na + a], ns, nt, t), r));
  }
  out[(size_t)point * nt + t] = sum;
}

// DMAS-CCF-ACF power per voxel and frame from the channel tables (c0, c1) and
// the angle tables (a0, a1, with spline second derivatives), averaged over
// frames into out (nx, nz, ny). cubic picks Catmull-Rom over linear lookup in
// the channel tables.
extern "C" __global__ void
finish_hybrid(const float2 *c0, const float2 *c1, const float2 *a0,
              const float2 *a1, const float2 *second0, const float2 *second1,
              const float4 *rx0, const float4 *tx0, const float4 *rx1,
              const float4 *tx1, float *out, int nx, int nz, int ny, int nc,
              int na, int nt, int first, int nq, int nk, float istep,
              int cubic) {
  int iy = blockIdx.x % ny, ix = blockIdx.x / ny % nx,
      z = first + blockIdx.x / ny / nx;
  int t = blockIdx.y * blockDim.x + threadIdx.x;
  Stats s = {};
  if (t < nt) {
    for (int conf = 0; conf < 2; ++conf) {
      int v = conf ? iy : ix, u = conf ? ix : iy, nv = conf ? ny : nx,
          nu = conf ? nx : ny;
      const float4 *rx = (conf ? rx1 : rx0) + (z * nv + v) * nc;
      const float4 *tx = (conf ? tx1 : tx0) + (z * nu + u) * na;
      for (int ch = 0; ch < nc; ++ch) {
        float4 r = rx[ch];
        if (r.x < 0)
          continue;
        const float2 *table = conf ? c1 : c0;
        float2 val =
            cubic ? cubic_table(table, u * nc + ch, nq, nt, t, r.x * istep)
                  : table_value(table, u * nc + ch, nq, nt, t, r.x * istep);
        channel_stat(s, rotate(val, r));
      }
      for (int a = 0; a < na; ++a) {
        float4 b = tx[a];
        float2 val = lookup(conf ? a1 : a0, conf ? second1 : second0, v, a, t,
                            na, nk, nt, b.x);
        angle_stat(s, conf, rotate(val, b));
      }
    }
  }
  store_power(out, (ix * nz + z) * ny + iy, power(s, na), nt);
}
