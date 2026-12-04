#include "rcabeam.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <cstdint>

namespace {
__device__ float2 add(float2 a, float2 b) {
  return make_float2(a.x + b.x, a.y + b.y);
}
__device__ float2 mul(float2 a, float2 b) {
  return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
__device__ float norm2(float2 a) { return a.x * a.x + a.y * a.y; }
__device__ float2 root(float2 a) {
  float m = hypotf(a.x, a.y);
  float w = m > 0 ? rsqrtf(m) : 0;
  return make_float2(a.x * w, a.y * w);
}

constexpr int FRAME_LANES = 32;
// Each warp owns one voxel and thirty-two consecutive frames.
// Geometry is shared within each group; nearby voxels share cached samples.
__global__ void geometry(const float *scan, const float *xe, const float *ye,
                         const float *angles, float4 *rx, float4 *tx, size_t nv,
                         size_t nc, size_t na, float c, float fd, float fn) {
  size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i >= nv * 2 * (nc + na))
    return;
  bool receive = i < nv * 2 * nc;
  size_t j = receive ? i : i - nv * 2 * nc;
  size_t count = receive ? nc : na;
  size_t voxel = j / count / 2, config = (j / count) % 2, element = j % count;
  float x = scan[3 * voxel], z = scan[3 * voxel + 1], y = scan[3 * voxel + 2];
  float tau, active = 1;
  if (receive) {
    float dv =
        (config == 0 ? x : y) - (config == 0 ? xe[element] : ye[element]);
    tau = sqrtf(z * z + dv * dv) / c;
    active = fn <= 0 || fabsf(dv) <= z / (2 * fn);
  } else {
    float sn, cs;
    sincosf(angles[element], &sn, &cs);
    tau = (z * cs + (config == 0 ? y : x) * sn) / c;
  }
  float sn, cs;
  sincosf(2 * CUDART_PI_F * fd * tau, &sn, &cs);
  float4 value = make_float4(tau, cs, sn, active);
  if (receive)
    rx[j] = value;
  else
    tx[j] = value;
}

__device__ float4 parameters(const float4 *rx, const float4 *tx,
                             const float *starts, size_t nc, size_t na,
                             size_t voxel, size_t ch, size_t angle, int config,
                             float fs, bool broadcast = true) {
  int i0 = -1;
  float w = 0, co = 0, s = 0;
  if (!broadcast || (threadIdx.x % FRAME_LANES) == 0) {
    float4 r = rx[(voxel * 2 + config) * nc + ch],
           t = tx[(voxel * 2 + config) * na + angle];
    // OPW forms coefficients eagerly to avoid serializing loads behind the
    // aperture test; a negative index still rejects every inactive channel.
    if (r.w || !broadcast) {
      float index = (r.x + t.x - starts[angle]) * fs;
      int first = static_cast<int>(floorf(index));
      i0 = r.w ? first : -1;
      w = index - first;
      co = r.y * t.y - r.z * t.z;
      s = r.y * t.z + r.z * t.y;
    }
  }
  // Padded frame lanes still participate; voxel bounds remove entire warps.
  constexpr unsigned mask = 0xffffffff;
  if (broadcast) {
    i0 = __shfl_sync(mask, i0, 0, FRAME_LANES);
    w = __shfl_sync(mask, w, 0, FRAME_LANES);
    co = __shfl_sync(mask, co, 0, FRAME_LANES);
    s = __shfl_sync(mask, s, 0, FRAME_LANES);
  }
  return make_float4(static_cast<float>(i0), w, co, s);
}

// Fast-time interpolation of the packed baseband IQ. All modes accept the same
// samples as linear interpolation (0 <= index <= ns - 1); taps beyond either end
// repeat the nearest valid sample.
constexpr int INTERPOLATION_NEAREST = 0;
constexpr int INTERPOLATION_LINEAR = 1;
constexpr int INTERPOLATION_CUBIC = 2;

template <int INTERP>
__host__ __device__ constexpr int interpolation_taps() {
  return INTERP == INTERPOLATION_NEAREST  ? 1
         : INTERP == INTERPOLATION_LINEAR ? 2
                                          : 4;
}

// Sample row read by tap `tap` for an index whose integer part is i0 and
// fractional part is w.
template <int INTERP>
__device__ int tap_row(int tap, int i0, float w, int ns) {
  if constexpr (INTERP == INTERPOLATION_NEAREST) {
    return min(i0 + (w >= 0.5f ? 1 : 0), ns - 1);
  } else if constexpr (INTERP == INTERPOLATION_LINEAR) {
    return tap == 0 ? i0 : min(i0 + 1, ns - 1);
  } else {
    return tap == 0   ? max(i0 - 1, 0)
           : tap == 1 ? i0
           : tap == 2 ? min(i0 + 1, ns - 1)
                      : min(i0 + 2, ns - 1);
  }
}

// Catmull-Rom spline (cubic Hermite with tangents (p2 - p0) / 2) through p1
// and p2, as used by other open-source RCA beamformers:
// https://cubic.org/docs/hermite.htm
__device__ float2 catmull_rom(float2 p0, float2 p1, float2 p2, float2 p3,
                              float t) {
  float ax = 0.5f * (3.f * (p1.x - p2.x) - p0.x + p3.x);
  float ay = 0.5f * (3.f * (p1.y - p2.y) - p0.y + p3.y);
  float bx = p0.x - 2.5f * p1.x + 2.f * p2.x - 0.5f * p3.x;
  float by = p0.y - 2.5f * p1.y + 2.f * p2.y - 0.5f * p3.y;
  float cx = 0.5f * (p2.x - p0.x), cy = 0.5f * (p2.y - p0.y);
  return make_float2(fmaf(fmaf(fmaf(ax, t, bx), t, cx), t, p1.x),
                     fmaf(fmaf(fmaf(ay, t, by), t, cy), t, p1.y));
}

// The same spline as a weighted sum of its four samples. The weights depend only
// on the fractional position, so a frame batch computes them once per channel.
struct SplineWeights {
  float w0, w1, w2, w3;
};

__device__ SplineWeights catmull_rom_weights(float t) {
  float t2 = t * t, t3 = t2 * t;
  return {0.5f * (2.f * t2 - t - t3), 0.5f * (2.f - 5.f * t2 + 3.f * t3),
          0.5f * (t + 4.f * t2 - 3.f * t3), 0.5f * (t3 - t2)};
}

// Two interleaved complex frames (re0, im0, re1, im1) at once.
__device__ float4 weighted_sum4(SplineWeights w, float4 p0, float4 p1,
                                float4 p2, float4 p3) {
  return make_float4(
      fmaf(w.w3, p3.x, fmaf(w.w2, p2.x, fmaf(w.w1, p1.x, w.w0 * p0.x))),
      fmaf(w.w3, p3.y, fmaf(w.w2, p2.y, fmaf(w.w1, p1.y, w.w0 * p0.y))),
      fmaf(w.w3, p3.z, fmaf(w.w2, p2.z, fmaf(w.w1, p1.z, w.w0 * p0.z))),
      fmaf(w.w3, p3.w, fmaf(w.w2, p2.w, fmaf(w.w1, p1.w, w.w0 * p0.w))));
}

template <bool HALF = false, int INTERP = INTERPOLATION_LINEAR>
__device__ float2 interpolate(const float2 *iq, float4 params, size_t ns,
                              size_t nc, size_t na, size_t nt, size_t ch,
                              size_t angle, size_t frame) {
  int i0 = static_cast<int>(params.x);
  if (frame >= nt || i0 < 0 || (i0 >= ns || (i0 == ns - 1 && params.y != 0)))
    return make_float2(0, 0);
  float w = params.y, co = params.z, s = params.w;
  size_t first_row = ((ch * na + angle) * ns) * nt + frame;
  auto load = [&](int tap) {
    size_t index =
        first_row + static_cast<size_t>(tap_row<INTERP>(tap, i0, w, ns)) * nt;
    if constexpr (HALF)
      return __half22float2(reinterpret_cast<const __half2 *>(iq)[index]);
    else
      return iq[index];
  };
  float2 value;
  if constexpr (INTERP == INTERPOLATION_NEAREST) {
    value = load(0);
  } else if constexpr (INTERP == INTERPOLATION_LINEAR) {
    float2 a = load(0), b = load(1);
    value = make_float2(fmaf(w, b.x - a.x, a.x), fmaf(w, b.y - a.y, a.y));
  } else {
    value = catmull_rom(load(0), load(1), load(2), load(3), w);
  }
  return mul(value, make_float2(co, s));
}

template <int INTERP = INTERPOLATION_LINEAR>
__device__ float2 sample(const float2 *iq, const float4 *rx, const float4 *tx,
                         const float *starts, size_t ns, size_t nc, size_t na,
                         size_t nt, size_t voxel, size_t ch, size_t angle,
                         size_t frame, int config, float fs) {
  float4 params =
      parameters(rx, tx, starts, nc, na, voxel, ch, angle, config, fs);
  return interpolate<false, INTERP>(iq, params, ns, nc, na, nt, ch, angle, frame);
}

__global__ void pack(const float2 *source, float2 *target, size_t ns, size_t nc,
                     size_t na, size_t nt) {
  size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i >= ns * nc * na * nt)
    return;
  size_t t = i % nt, s = (i / nt) % ns, a = (i / nt / ns) % na,
         ch = i / nt / ns / na;
  target[i] = source[((s * nc + ch) * na + a) * nt + t];
}

// Interleaved int16 (I, Q) to complex64 I - jQ, the Verasonics convention, in
// the packed layout. I and Q are taken as simultaneous.
__global__ void pack_int16(const int16_t *source, float2 *target, size_t ns,
                           size_t nc, size_t na, size_t nt) {
  size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i >= ns * nc * na * nt)
    return;
  size_t t = i % nt, s = (i / nt) % ns, a = (i / nt / ns) % na,
         ch = i / nt / ns / na;
  size_t stride = nc * na * nt, rest = (ch * na + a) * nt + t;
  size_t pair = 2 * (s * stride + rest);
  target[i] = make_float2(static_cast<float>(source[pair]),
                          -static_cast<float>(source[pair + 1]));
}

__global__ void pack_half(const float2 *source, __half2 *target, int *range_error,
                          size_t ns, size_t nc, size_t na, size_t nt) {
  size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i >= ns * nc * na * nt)
    return;
  size_t t = i % nt, s = (i / nt) % ns, a = (i / nt / ns) % na,
         ch = i / nt / ns / na;
  float2 value = source[((s * nc + ch) * na + a) * nt + t];
  if (!isfinite(value.x) || !isfinite(value.y) || fabsf(value.x) > 65504.f ||
      fabsf(value.y) > 65504.f)
    atomicExch(range_error, 1);
  target[i] = __floats2half2_rn(value.x, value.y);
}

template <int INTERP = INTERPOLATION_LINEAR>
__global__ void dmas_batched(const float2 *rc, const float2 *cr,
                             const float4 *rx, const float4 *tx,
                             const float *starts, float *pd, float2 *signal,
                             size_t ns, size_t nc, size_t na, size_t nt,
                             size_t nv, float fs) {
  size_t voxel =
      blockIdx.x * (blockDim.x / FRAME_LANES) + threadIdx.x / FRAME_LANES;
  if (voxel >= nv)
    return;
  size_t frame = blockIdx.y * FRAME_LANES + threadIdx.x % FRAME_LANES;
  float2 r = make_float2(0, 0), q = r;
  float er = 0, eq = 0;
  float2 sqrt_sum = make_float2(0, 0);
  float abs_sum = 0, active = 0;
  bool single_pass = na <= 16;
  {
    // Register tiles cover the target 16-angle acquisition; larger angle sets
    // retain the two-pass path rather than spilling an unbounded local array.
    float2 angle_rc[16] = {}, angle_cr[16] = {};
    for (size_t ch = 0; ch < nc; ++ch) {
      float2 sr = make_float2(0, 0), sq = sr;
      if (single_pass) {
#pragma unroll
        for (int a = 0; a < 16; ++a)
          if (a < na) {
            float2 ar = sample<INTERP>(rc, rx, tx, starts, ns, nc, na, nt, voxel, ch, a,
                               frame, 0, fs);
            float2 aq = sample<INTERP>(cr, rx, tx, starts, ns, nc, na, nt, voxel, ch, a,
                               frame, 1, fs);
            sr = add(sr, ar);
            sq = add(sq, aq);
            angle_rc[a] = add(angle_rc[a], ar);
            angle_cr[a] = add(angle_cr[a], aq);
          }
      } else {
        for (size_t a = 0; a < na; ++a) {
          sr = add(sr, sample<INTERP>(rc, rx, tx, starts, ns, nc, na, nt, voxel, ch, a,
                              frame, 0, fs));
          sq = add(sq, sample<INTERP>(cr, rx, tx, starts, ns, nc, na, nt, voxel, ch, a,
                              frame, 1, fs));
        }
      }
      sqrt_sum = add(sqrt_sum, add(root(sr), root(sq)));
      abs_sum += hypotf(sr.x, sr.y) + hypotf(sq.x, sq.y);
      active += rx[(voxel * 2) * nc + ch].w + rx[(voxel * 2 + 1) * nc + ch].w;
    }
    if (single_pass) {
#pragma unroll
      for (int a = 0; a < 16; ++a)
        if (a < na) {
          r = add(r, angle_rc[a]);
          q = add(q, angle_cr[a]);
          er += norm2(angle_rc[a]);
          eq += norm2(angle_cr[a]);
        }
    }
  }
  for (size_t a = 0; a < na && !single_pass; ++a) {
    float2 ar = make_float2(0, 0), aq = ar;
    for (size_t ch = 0; ch < nc; ++ch) {
      ar = add(ar, sample<INTERP>(rc, rx, tx, starts, ns, nc, na, nt, voxel, ch, a,
                          frame, 0, fs));
      aq = add(aq, sample<INTERP>(cr, rx, tx, starts, ns, nc, na, nt, voxel, ch, a,
                          frame, 1, fs));
    }
    r = add(r, ar);
    q = add(q, aq);
    er += norm2(ar);
    eq += norm2(aq);
  }
  float dm = norm2(sqrt_sum) - abs_sum;
  float wc = (active > 0 && abs_sum > 0) ? fmaxf(dm, 0) / active / abs_sum : 0;
  float inv = 1.0f / na;
  float nr = norm2(r) * inv * inv, nq = norm2(q) * inv * inv;
  float v = fmaxf(er * inv - nr, 0) + fmaxf(eq * inv - nq, 0);
  float num = sqrtf(nr) * sqrtf(nq), den = nr + nq + v / 2 - num;
  float power = den > 0 ? dm * wc * (num / den) : 0;
  if (!isfinite(power))
    power = 0;
  if (frame < nt && signal)
    signal[voxel * nt + frame] = make_float2(power, 0);
  // One atomic per warp instead of one per frame; padded lanes contribute zero.
  float pr = frame < nt ? power : 0;
  constexpr unsigned mask = 0xffffffff;
  for (int offset = FRAME_LANES / 2; offset > 0; offset >>= 1) {
    pr += __shfl_down_sync(mask, pr, offset, FRAME_LANES);
  }
  if ((threadIdx.x % FRAME_LANES) == 0)
    atomicAdd(pd + 2 * voxel, pr / nt);
}

// Method 6 compresses each angle's channel sum like RC-FMAS but, like method 5,
// returns the RC and CR sums separately.
__host__ __device__ constexpr bool compresses_angles(int method) {
  return method == 2 || method == 6;
}
__host__ __device__ constexpr bool returns_apertures(int method) {
  return method == 5 || method == 6;
}

constexpr int REGISTER_FRAMES = 8;

template <int METHOD, bool HALF = false, int INTERP = INTERPOLATION_LINEAR>
__global__ void beamform_tiled(const float2 *rc, const float2 *cr,
                               const float4 *rx, const float4 *tx,
                               const float *starts, float *pd, float2 *signal,
                               size_t ns, size_t nc, size_t na, size_t nt,
                               size_t nv, float fs) {
  size_t voxel =
      blockIdx.x * (blockDim.x / FRAME_LANES) + threadIdx.x / FRAME_LANES;
  if (voxel >= nv)
    return;
  size_t frame0 =
      blockIdx.y * FRAME_LANES * REGISTER_FRAMES + threadIdx.x % FRAME_LANES;
  float2 r[REGISTER_FRAMES] = {}, q[REGISTER_FRAMES] = {};
  for (size_t a = 0; a < na; ++a) {
    float2 ar[REGISTER_FRAMES] = {}, aq[REGISTER_FRAMES] = {};
    for (size_t ch = 0; ch < nc; ++ch) {
      // OPW repeats cheap, warp-uniform arithmetic instead of serializing
      // lane zero and broadcasting four values per receive configuration.
      float4 pr = parameters(rx, tx, starts, nc, na, voxel, ch, a, 0, fs, METHOD != 0);
      float4 pq = parameters(rx, tx, starts, nc, na, voxel, ch, a, 1, fs, METHOD != 0);
#pragma unroll
      for (int t = 0; t < REGISTER_FRAMES; ++t) {
        size_t frame = frame0 + t * FRAME_LANES;
        float2 vr = interpolate<HALF, INTERP>(rc, pr, ns, nc, na, nt, ch, a, frame);
        float2 vq = interpolate<HALF, INTERP>(cr, pq, ns, nc, na, nt, ch, a, frame);
        if (compresses_angles(METHOD)) {
          ar[t] = add(ar[t], vr);
          aq[t] = add(aq[t], vq);
        } else {
          r[t] = add(r[t], vr);
          q[t] = add(q[t], vq);
        }
      }
    }
    if (compresses_angles(METHOD)) {
#pragma unroll
      for (int t = 0; t < REGISTER_FRAMES; ++t) {
        r[t] = add(r[t], root(ar[t]));
        q[t] = add(q[t], root(aq[t]));
      }
    }
  }
  if constexpr (returns_apertures(METHOD)) {
    for (int t = 0; t < REGISTER_FRAMES; ++t) {
      size_t frame = frame0 + t * FRAME_LANES;
      if (frame < nt) {
        signal[(2 * voxel) * nt + frame] = r[t];
        signal[(2 * voxel + 1) * nt + frame] = q[t];
      }
    }
    return;
  }
  float pr = 0, pi = 0;
#pragma unroll
  for (int t = 0; t < REGISTER_FRAMES; ++t) {
    size_t frame = frame0 + t * FRAME_LANES;
    float2 value =
        METHOD == 0
            ? add(r[t], q[t])
            : mul(r[t], METHOD == 1 ? make_float2(q[t].x, -q[t].y) : q[t]);
    if (frame < nt) {
      if (signal)
        signal[voxel * nt + frame] = value;
      pr += METHOD == 1 ? value.x : norm2(value);
      if (METHOD == 1)
        pi += value.y;
    }
  }
  constexpr unsigned mask = 0xffffffff;
  for (int offset = FRAME_LANES / 2; offset > 0; offset >>= 1) {
    pr += __shfl_down_sync(mask, pr, offset, FRAME_LANES);
    if (METHOD == 1)
      pi += __shfl_down_sync(mask, pi, offset, FRAME_LANES);
  }
  if (threadIdx.x % FRAME_LANES == 0) {
    atomicAdd(pd + 2 * voxel, pr / nt);
    if (METHOD == 1)
      atomicAdd(pd + 2 * voxel + 1, pi / nt);
  }
}

__device__ float2 complex_mac(float2 phase, float2 value, float2 acc) {
  // Keep rotation and accumulation fused, rather than materializing a product.
  return make_float2(fmaf(-phase.y, value.y, fmaf(phase.x, value.x, acc.x)),
                    fmaf(phase.y, value.x, fmaf(phase.x, value.y, acc.y)));
}

constexpr int OPW_VOXELS_PER_WARP = 2;
constexpr int OPW_VECTOR_FRAMES = 2;
constexpr int OPW_BATCH_FRAMES = 64;

template <bool HALF>
__device__ float4 load_iq_pair(const float2 *iq, unsigned offset) {
  if constexpr (HALF) {
    ushort4 packed = *reinterpret_cast<const ushort4 *>(
        reinterpret_cast<const __half2 *>(iq) + offset);
    return make_float4(__half2float(__ushort_as_half(packed.x)),
                       __half2float(__ushort_as_half(packed.y)),
                       __half2float(__ushort_as_half(packed.z)),
                       __half2float(__ushort_as_half(packed.w)));
  } else {
    return *reinterpret_cast<const float4 *>(iq + offset);
  }
}

// METHOD follows rcabeam_ensemble_device: 0 OPW, 1 XDoppler, 2 RC-FMAS, 5
// separate apertures and 6 separate apertures after the per-angle square root.
// All five share the same per-configuration channel sums; they differ only in
// the per-angle compression (methods 2 and 6) and in the epilogue that combines
// the RC and CR accumulators.
template <int BATCH_FRAMES, int VOXELS_PER_WARP, bool HALF = false,
          int METHOD = 0, int INTERP = INTERPOLATION_LINEAR>
__global__ void
opw_cooperative(const float2 *rc, const float2 *cr, const float4 *rx,
                const float4 *tx, const float *starts, float *pd,
                float2 *signal, unsigned ns, unsigned nc, unsigned na,
                unsigned nt, unsigned nv, float fs, unsigned first_frame) {
  constexpr int OPW_FRAME_COLUMNS = FRAME_LANES / VOXELS_PER_WARP;
  static_assert(VOXELS_PER_WARP > 0 && FRAME_LANES % VOXELS_PER_WARP == 0);
  static_assert(BATCH_FRAMES % (OPW_FRAME_COLUMNS * OPW_VECTOR_FRAMES) == 0);
  static_assert(METHOD == 0 || METHOD == 1 || METHOD == 2 || METHOD == 5 || METHOD == 6);
  static_assert(!HALF || METHOD == 0, "FP16 storage is OPW-only");
  constexpr int THREAD_FRAMES = BATCH_FRAMES / OPW_FRAME_COLUMNS;
  constexpr unsigned mask = 0xffffffff;
  int lane = threadIdx.x % FRAME_LANES;
  // Four warps per 128-thread block; each warp owns its coefficient table.
  __shared__ float2 phase_weights[4][FRAME_LANES];
  int row = lane / OPW_FRAME_COLUMNS;
  int column = lane % OPW_FRAME_COLUMNS;
  unsigned first_voxel =
      (blockIdx.x * (blockDim.x / FRAME_LANES) + threadIdx.x / FRAME_LANES) *
      VOXELS_PER_WARP;
  if (first_voxel >= nv)
    return;
  unsigned voxel = first_voxel + row;
  unsigned geometry_voxel = first_voxel + lane % VOXELS_PER_WARP;
  // Clamp unused geometry rows so every lane can participate in shuffles.
  if (geometry_voxel >= nv)
    geometry_voxel = nv - 1;
  unsigned frame0 =
      first_frame + blockIdx.y * BATCH_FRAMES + column * OPW_VECTOR_FRAMES;
  float2 r[THREAD_FRAMES] = {}, q[THREAD_FRAMES] = {};
#pragma unroll
  for (int config = 0; config < 2; ++config) {
    const float2 *iq = config == 0 ? rc : cr;
    for (unsigned angle = 0; angle < na; ++angle) {
      // RC-FMAS compresses each angle's channel sum before compounding; the
      // other methods accumulate directly and the compiler drops this array.
      float2 angle_sum[THREAD_FRAMES] = {};
      for (unsigned base = 0; base < nc; base += OPW_FRAME_COLUMNS) {
        // Each lane prepares one channel/voxel pair. This coalesces descriptor
        // loads and amortizes parameter arithmetic across the frame tile.
        unsigned geometry_channel = base + lane / VOXELS_PER_WARP;
        float4 own =
            geometry_channel < nc
                ? parameters(rx, tx, starts, nc, na, geometry_voxel,
                             geometry_channel, angle, config, fs, false)
                : make_float4(-1, 0, 0, 0);
        // The original float sample index encodes both integer and fractional
        // parts losslessly, avoiding one shuffle without FP16 quantization.
        float own_index = own.x < 0 ? -1 : own.x + own.y;
        phase_weights[threadIdx.x / FRAME_LANES][lane] = make_float2(own.z, own.w);
        __syncwarp(mask);
        for (int channel = 0;
             channel < OPW_FRAME_COLUMNS && base + channel < nc; ++channel) {
          int source = channel * VOXELS_PER_WARP + row;
          float index = __shfl_sync(mask, own_index, source);
          int i0 = static_cast<int>(floorf(index));
          float2 phase_weight = phase_weights[threadIdx.x / FRAME_LANES][source];
          float4 p = make_float4(index, index - i0, phase_weight.x, phase_weight.y);
          if (voxel < nv && index >= 0 && index <= ns - 1) {
            constexpr int VECTORS = THREAD_FRAMES / OPW_VECTOR_FRAMES;
            constexpr int TAPS = interpolation_taps<INTERP>();
            float4 taps[TAPS][VECTORS];
            SplineWeights spline = {0, 0, 0, 0};
            if constexpr (INTERP == INTERPOLATION_CUBIC)
              spline = catmull_rom_weights(p.y);
            unsigned first_row = (((base + channel) * na + angle) * ns) * nt;
            // Issue independent sample loads before waiting on interpolation.
#pragma unroll
            for (int tile = 0; tile < VECTORS; ++tile) {
              unsigned frame =
                  frame0 + tile * OPW_FRAME_COLUMNS * OPW_VECTOR_FRAMES;
              if (frame + 1 < nt) {
#pragma unroll
                for (int tap = 0; tap < TAPS; ++tap) {
                  unsigned row = static_cast<unsigned>(
                      tap_row<INTERP>(tap, i0, p.y, static_cast<int>(ns)));
                  taps[tap][tile] =
                      load_iq_pair<HALF>(iq, first_row + row * nt + frame);
                }
              }
            }
#pragma unroll
            for (int tile = 0; tile < VECTORS; ++tile) {
              unsigned frame =
                  frame0 + tile * OPW_FRAME_COLUMNS * OPW_VECTOR_FRAMES;
              if (frame + 1 < nt) {
                float2 phase = make_float2(p.z, p.w);
                float4 a = taps[0][tile], value;
                if constexpr (INTERP == INTERPOLATION_NEAREST) {
                  value = a;
                } else if constexpr (INTERP == INTERPOLATION_LINEAR) {
                  float4 b = taps[1][tile];
                  value = make_float4(fmaf(p.y, b.x - a.x, a.x),
                                      fmaf(p.y, b.y - a.y, a.y),
                                      fmaf(p.y, b.z - a.z, a.z),
                                      fmaf(p.y, b.w - a.w, a.w));
                } else {
                  value = weighted_sum4(spline, a, taps[1][tile], taps[2][tile],
                                        taps[3][tile]);
                }
                float2 v0 = make_float2(value.x, value.y);
                float2 v1 = make_float2(value.z, value.w);
                if constexpr (compresses_angles(METHOD)) {
                  angle_sum[tile * 2] =
                      complex_mac(phase, v0, angle_sum[tile * 2]);
                  angle_sum[tile * 2 + 1] =
                      complex_mac(phase, v1, angle_sum[tile * 2 + 1]);
                } else if (config == 0) {
                  r[tile * 2] = complex_mac(phase, v0, r[tile * 2]);
                  r[tile * 2 + 1] = complex_mac(phase, v1, r[tile * 2 + 1]);
                } else {
                  q[tile * 2] = complex_mac(phase, v0, q[tile * 2]);
                  q[tile * 2 + 1] = complex_mac(phase, v1, q[tile * 2 + 1]);
                }
              }
            }
          }
        }
        // Finish every shared read before any lane overwrites the next group.
        __syncwarp(mask);
      }
      if constexpr (compresses_angles(METHOD)) {
#pragma unroll
        for (int item = 0; item < THREAD_FRAMES; ++item) {
          if (config == 0)
            r[item] = add(r[item], root(angle_sum[item]));
          else
            q[item] = add(q[item], root(angle_sum[item]));
        }
      }
    }
  }
  float power = 0, imag = 0;
#pragma unroll
  for (int item = 0; item < THREAD_FRAMES; ++item) {
    unsigned frame = frame0 + (item / 2) * OPW_FRAME_COLUMNS * 2 + item % 2;
    if (voxel < nv && frame < nt) {
      if constexpr (returns_apertures(METHOD)) {
        // Separate apertures, ordered RC then CR; PD stays zero.
        signal[2 * static_cast<size_t>(voxel) * nt + frame] = r[item];
        signal[(2 * static_cast<size_t>(voxel) + 1) * nt + frame] = q[item];
      } else {
        float2 value =
            METHOD == 0
                ? add(r[item], q[item])
                : mul(r[item], METHOD == 1 ? make_float2(q[item].x, -q[item].y)
                                           : q[item]);
        if (signal)
          signal[static_cast<size_t>(voxel) * nt + frame] = value;
        power += METHOD == 1 ? value.x : norm2(value);
        if (METHOD == 1)
          imag += value.y;
      }
    }
  }
  if constexpr (!returns_apertures(METHOD)) {
    for (int offset = OPW_FRAME_COLUMNS / 2; offset > 0; offset >>= 1) {
      power += __shfl_down_sync(mask, power, offset, OPW_FRAME_COLUMNS);
      if (METHOD == 1)
        imag += __shfl_down_sync(mask, imag, offset, OPW_FRAME_COLUMNS);
    }
    if (column == 0 && voxel < nv) {
      atomicAdd(pd + 2 * static_cast<size_t>(voxel), power / nt);
      // XDoppler keeps the complex mean; finish() takes its magnitude.
      if (METHOD == 1)
        atomicAdd(pd + 2 * static_cast<size_t>(voxel) + 1, imag / nt);
    }
  }
}

constexpr int STSW_FRAMES = 2;

template <int K, int INTERP = INTERPOLATION_LINEAR>
__global__ void stsw_tiled(const float2 *rc, const float2 *cr, const float4 *rx,
                           const float4 *tx, const float *starts, float *pd,
                           float2 *ccf, size_t ns, size_t nc, size_t na,
                           size_t nt, size_t nv, float fs) {
  size_t voxel =
      blockIdx.x * (blockDim.x / FRAME_LANES) + threadIdx.x / FRAME_LANES;
  if (voxel >= nv)
    return;
  size_t frame0 =
      blockIdx.y * FRAME_LANES * STSW_FRAMES + threadIdx.x % FRAME_LANES;
  float2 r[STSW_FRAMES] = {}, q[STSW_FRAMES] = {};
  float2 mr[K][STSW_FRAMES] = {}, mq[K][STSW_FRAMES] = {};
  float vr[K][STSW_FRAMES] = {}, vq[K][STSW_FRAMES] = {};
  for (size_t a = 0; a < na; ++a) {
    float2 ar[STSW_FRAMES] = {}, aq[STSW_FRAMES] = {};
    for (size_t ch = 0; ch < nc; ++ch) {
      float4 pr = parameters(rx, tx, starts, nc, na, voxel, ch, a, 0, fs);
      float4 pq = parameters(rx, tx, starts, nc, na, voxel, ch, a, 1, fs);
#pragma unroll
      for (int t = 0; t < STSW_FRAMES; ++t) {
        ar[t] = add(ar[t], interpolate<false, INTERP>(rc, pr, ns, nc, na, nt, ch, a,
                                       frame0 + t * FRAME_LANES));
        aq[t] = add(aq[t], interpolate<false, INTERP>(cr, pq, ns, nc, na, nt, ch, a,
                                       frame0 + t * FRAME_LANES));
      }
    }
#pragma unroll
    for (int t = 0; t < STSW_FRAMES; ++t) {
      r[t] = add(r[t], ar[t]);
      q[t] = add(q[t], aq[t]);
#pragma unroll
      for (int subset = 0; subset < K; ++subset)
        if (a % K == subset) {
          mr[subset][t] = add(mr[subset][t], ar[t]);
          mq[subset][t] = add(mq[subset][t], aq[t]);
          vr[subset][t] += norm2(ar[t]);
          vq[subset][t] += norm2(aq[t]);
        }
    }
  }
  float pr = 0, pi = 0;
#pragma unroll
  for (int t = 0; t < STSW_FRAMES; ++t) {
    size_t frame = frame0 + t * FRAME_LANES;
    float2 cross = mul(r[t], make_float2(q[t].x, -q[t].y));
    if (frame < nt) {
      pr += cross.x;
      pi += cross.y;
    }
#pragma unroll
    for (int subset = 0; subset < K; ++subset) {
      float count = (na - 1 - subset) / K + 1;
      mr[subset][t].x /= count;
      mr[subset][t].y /= count;
      mq[subset][t].x /= count;
      mq[subset][t].y /= count;
      vr[subset][t] = fmaxf(vr[subset][t] / count - norm2(mr[subset][t]), 0);
      vq[subset][t] = fmaxf(vq[subset][t] / count - norm2(mq[subset][t]), 0);
    }
#pragma unroll
    for (int i = 0; i < K; ++i) {
#pragma unroll
      for (int j = 0; j < K; ++j) {
        float2 num = mul(mr[i][t], make_float2(mq[j][t].x, -mq[j][t].y));
        float den = norm2(mr[i][t]) + norm2(mq[j][t]) +
                    (vr[i][t] + vq[j][t]) / 2 - hypotf(num.x, num.y);
        float2 value =
            den > 0 ? make_float2(num.x / den, num.y / den) : make_float2(0, 0);
        if (!isfinite(value.x) || !isfinite(value.y))
          value = make_float2(0, 0);
        if (frame < nt)
          ccf[(voxel * K * K + i * K + j) * nt + frame] = value;
      }
    }
  }
  constexpr unsigned mask = 0xffffffff;
  for (int offset = FRAME_LANES / 2; offset > 0; offset >>= 1) {
    pr += __shfl_down_sync(mask, pr, offset, FRAME_LANES);
    pi += __shfl_down_sync(mask, pi, offset, FRAME_LANES);
  }
  if (threadIdx.x % FRAME_LANES == 0) {
    atomicAdd(pd + 2 * voxel, pr / nt);
    atomicAdd(pd + 2 * voxel + 1, pi / nt);
  }
}

__device__ float warp_sum(float x) {
  for (int offset = FRAME_LANES / 2; offset; offset /= 2)
    x += __shfl_down_sync(0xffffffff, x, offset);
  return x;  // Sum in lane zero.
}

// For normalized series c[i,j], pair c[i,j] with all earlier rows except
// their column j. This visits each allowed pair once with the original conjugation.
template <int K>
__global__ void finish_stsw(float *pd, float *weights, const float2 *ccf,
                            size_t nv, size_t nt) {
  size_t voxel = blockIdx.x * (blockDim.x / FRAME_LANES) + threadIdx.x / FRAME_LANES;
  if (voxel >= nv)
    return;
  int lane = threadIdx.x % FRAME_LANES;
  ccf += voxel * K * K * nt;
  float inv_norm[K * K];
#pragma unroll
  for (int series = 0; series < K * K; ++series) {
    float energy = 0;
    for (size_t t = lane; t < nt; t += FRAME_LANES)
      energy += norm2(ccf[series * nt + t]);
    energy = __shfl_sync(0xffffffff, warp_sum(energy), 0);
    inv_norm[series] = energy > 0 ? rsqrtf(energy) : 0;
  }
  float2 acc = make_float2(0, 0);
  for (size_t t = lane; t < nt; t += FRAME_LANES) {
    float2 total = make_float2(0, 0), column[K] = {};
#pragma unroll
    for (int i = 0; i < K; ++i) {
      float2 row = make_float2(0, 0);
#pragma unroll
      for (int j = 0; j < K; ++j) {
        int series = i * K + j;
        float2 raw = ccf[series * nt + t];
        float2 value = make_float2(raw.x * inv_norm[series], raw.y * inv_norm[series]);
        float2 previous = make_float2(total.x - column[j].x, total.y - column[j].y);
        acc = add(acc, mul(previous, make_float2(value.x, -value.y)));
        column[j] = add(column[j], value);
        row = add(row, value);
      }
      total = add(total, row);
    }
  }
  float real = warp_sum(acc.x), imag = warp_sum(acc.y);
  if (lane == 0) {
    pd[2 * voxel] = hypotf(pd[2 * voxel], pd[2 * voxel + 1]);
    weights[voxel] = hypotf(real, imag);
  }
}

__global__ void finish(float *pd, float *weights, const float2 *ccf, size_t nv,
                       size_t nt, int method, int k) {
  size_t voxel = blockIdx.x * blockDim.x + threadIdx.x;
  if (voxel >= nv)
    return;
  float2 total = make_float2(pd[2 * voxel], pd[2 * voxel + 1]);
  pd[2 * voxel] =
      (method == 1 || method == 4) ? hypotf(total.x, total.y) : total.x;
  if (method != 4)
    return;
  float2 acc = make_float2(0, 0);
  for (int ir = 0; ir < k; ++ir)
    for (int ic = 0; ic < k; ++ic)
      for (int jr = ir + 1; jr < k; ++jr)
        for (int jc = 0; jc < k; ++jc) {
          if (jc == ic)
            continue;
          float2 sum = make_float2(0, 0);
          float e1 = 0, e2 = 0;
          for (size_t t = 0; t < nt; ++t) {
            float2 a = ccf[(voxel * k * k + ir * k + ic) * nt + t];
            float2 b = ccf[(voxel * k * k + jr * k + jc) * nt + t];
            sum = add(sum, mul(a, make_float2(b.x, -b.y)));
            e1 += norm2(a);
            e2 += norm2(b);
          }
          float den = sqrtf(e1 * e2);
          if (den > 0)
            acc = add(acc, make_float2(sum.x / den, sum.y / den));
        }
  weights[voxel] = hypotf(acc.x, acc.y);
}
} // namespace

rcabeam_status rcabeam_pack_ensemble_device(const void *source, void *target,
                                            size_t ns, size_t nc, size_t na,
                                            size_t nt) {
  if (!source || !target || !ns || !nc || !na || !nt)
    return RCABEAM_ERROR_ARGUMENT;
  pack<<<(ns * nc * na * nt + 255) / 256, 256>>>(
      static_cast<const float2 *>(source), static_cast<float2 *>(target), ns,
      nc, na, nt);
  return cudaGetLastError() == cudaSuccess ? RCABEAM_SUCCESS
                                           : RCABEAM_ERROR_CUDA;
}

rcabeam_status rcabeam_pack_ensemble_fp16_device(
    const void *source, void *target, int *range_error,
    size_t ns, size_t nc, size_t na, size_t nt) {
  if (!source || !target || !range_error || !ns || !nc || !na || !nt ||
      ns > SIZE_MAX / nc / na / nt ||
      reinterpret_cast<std::uintptr_t>(source) % alignof(float2) != 0 ||
      reinterpret_cast<std::uintptr_t>(target) % alignof(__half2) != 0 ||
      reinterpret_cast<std::uintptr_t>(range_error) % alignof(int) != 0)
    return RCABEAM_ERROR_ARGUMENT;
  pack_half<<<(ns * nc * na * nt + 255) / 256, 256>>>(
      static_cast<const float2 *>(source), static_cast<__half2 *>(target),
      range_error, ns, nc, na, nt);
  return cudaGetLastError() == cudaSuccess ? RCABEAM_SUCCESS : RCABEAM_ERROR_CUDA;
}

rcabeam_status rcabeam_pack_ensemble_int16_device(
    const void *source, void *target, size_t ns, size_t nc, size_t na,
    size_t nt) {
  if (!source || !target || !ns || !nc || !na || !nt ||
      ns > SIZE_MAX / nc / na / nt / 2 ||
      reinterpret_cast<std::uintptr_t>(source) % alignof(int16_t) != 0 ||
      reinterpret_cast<std::uintptr_t>(target) % alignof(float2) != 0)
    return RCABEAM_ERROR_ARGUMENT;
  pack_int16<<<(ns * nc * na * nt + 255) / 256, 256>>>(
      static_cast<const int16_t *>(source), static_cast<float2 *>(target), ns,
      nc, na, nt);
  return cudaGetLastError() == cudaSuccess ? RCABEAM_SUCCESS : RCABEAM_ERROR_CUDA;
}

// Vector loads and 32-bit addressing need even frame counts, aligned packed
// inputs, and indices that fit uint32. Other layouts use beamform_tiled.
template <bool HALF>
static bool cooperative_layout(const void *rc, const void *cr, size_t ns,
                               size_t nc, size_t na, size_t nt, size_t nv) {
  constexpr size_t input_alignment = HALF ? alignof(ushort4) : alignof(float4);
  // Narrow address arithmetic only when the complete packed input fits.
  return nt % OPW_VECTOR_FRAMES == 0 && nv <= UINT32_MAX &&
         ns <= UINT32_MAX / nc / na / nt &&
         reinterpret_cast<std::uintptr_t>(rc) % input_alignment == 0 &&
         reinterpret_cast<std::uintptr_t>(cr) % input_alignment == 0;
}

template <bool HALF, int METHOD, int INTERP>
static rcabeam_status
launch_cooperative(const void *rc, const void *cr, const float4 *rx,
                   const float4 *tx, const float *starts, float *pd,
                   void *signal, size_t ns, size_t nc, size_t na, size_t nt,
                   size_t nv, float fs) {
  unsigned blocks = (nv + 128 / FRAME_LANES * OPW_VOXELS_PER_WARP - 1) /
                    (128 / FRAME_LANES * OPW_VOXELS_PER_WARP);
  size_t remainder = nt % OPW_BATCH_FRAMES;
#define COOPERATIVE(B, V, GRID, FIRST)                                         \
  opw_cooperative<B, V, HALF, METHOD, INTERP><<<GRID, 128>>>(                  \
      static_cast<const float2 *>(rc), static_cast<const float2 *>(cr), rx,    \
      tx, starts, pd, static_cast<float2 *>(signal), ns, nc, na, nt, nv, fs,   \
      FIRST)
  if (nt >= OPW_BATCH_FRAMES) {
    dim3 prefix(blocks, nt / OPW_BATCH_FRAMES);
    COOPERATIVE(64, OPW_VOXELS_PER_WARP, prefix, 0);
    if (cudaGetLastError() != cudaSuccess)
      return RCABEAM_ERROR_CUDA;
  }
  if (remainder) {
    dim3 tail(blocks, 1);
    size_t first = nt - remainder;
    if (remainder <= 8) {
      // Eight voxels per warp give every lane useful work for an 8-frame
      // tail.
      constexpr unsigned voxels_per_block = 128 / FRAME_LANES * 8;
      dim3 short_tail((nv + voxels_per_block - 1) / voxels_per_block, 1);
      COOPERATIVE(8, 8, short_tail, first);
    } else if (remainder <= 32) {
      COOPERATIVE(32, OPW_VOXELS_PER_WARP, tail, first);
    } else {
      COOPERATIVE(64, OPW_VOXELS_PER_WARP, tail, first);
    }
  }
#undef COOPERATIVE
  return RCABEAM_SUCCESS;
}

template <bool HALF, int INTERP>
static rcabeam_status ensemble_impl(
    const void *rc, const void *cr, const float *scan, const float *xe,
    const float *ye, const float *angles, const float *starts, float *pd,
    void *signal, float *weights, void *workspace, void *geometry_workspace,
    size_t ns, size_t nc, size_t na, size_t nt, size_t nv, float c, float fs,
    float fd, float fn, int method, int k) {
  if (!rc || !cr || !scan || !xe || !ye || !angles || !starts || !pd ||
      ns < 2 || !nc || !na || !nt || !nv || c <= 0 || fs <= 0 || method < 0 ||
      method > 6 || (returns_apertures(method) && !signal) || !isfinite(c) || !isfinite(fs) || !isfinite(fd) ||
      !isfinite(fn))
    return RCABEAM_ERROR_ARGUMENT;
  if (HALF && method != 0)
    return RCABEAM_ERROR_ARGUMENT;
  if (method == 4 && (!weights || !workspace || signal || k < 2 || k > 4 ||
                      na < static_cast<size_t>(k)))
    return RCABEAM_ERROR_ARGUMENT;
  if (!geometry_workspace)
    return RCABEAM_ERROR_ARGUMENT;
  float4 *rx = static_cast<float4 *>(geometry_workspace);
  float4 *tx = rx + 2 * nv * nc;
  geometry<<<(nv * 2 * (nc + na) + 127) / 128, 128>>>(
      scan, xe, ye, angles, rx, tx, nv, nc, na, c, fd, fn);
  if (cudaGetLastError() != cudaSuccess)
    return RCABEAM_ERROR_CUDA;
  if (cudaMemset(pd, 0, 2 * nv * sizeof(float)) != cudaSuccess)
    return RCABEAM_ERROR_CUDA;
  dim3 grid((nv + 128 / FRAME_LANES - 1) / (128 / FRAME_LANES),
            (nt + FRAME_LANES - 1) / FRAME_LANES);
  dim3 tiled_grid(grid.x, (nt + FRAME_LANES * REGISTER_FRAMES - 1) /
                              (FRAME_LANES * REGISTER_FRAMES));
#define TILED(M)                                                               \
  beamform_tiled<M, HALF && (M == 0), INTERP><<<tiled_grid, 128>>>(            \
      static_cast<const float2 *>(rc), static_cast<const float2 *>(cr), rx,    \
      tx, starts, pd, static_cast<float2 *>(signal), ns, nc, na, nt, nv, fs)
  // OPW, XDoppler, RC-FMAS and separate apertures share the cooperative
  // kernel when the layout allows it. FP16 storage is OPW-only (checked above),
  // so the other methods always instantiate the FP32 variant.
#define COOPERATIVE_OR_TILED(M, H)                                             \
  if (cooperative_layout<H>(rc, cr, ns, nc, na, nt, nv)) {                     \
    rcabeam_status status = launch_cooperative<H, M, INTERP>(                  \
        rc, cr, rx, tx, starts, pd, signal, ns, nc, na, nt, nv, fs);           \
    if (status != RCABEAM_SUCCESS)                                             \
      return status;                                                           \
  } else {                                                                     \
    TILED(M);                                                                  \
  }
  switch (method) {
  case 0:
    COOPERATIVE_OR_TILED(0, HALF);
    break;
  case 5:
    COOPERATIVE_OR_TILED(5, false);
    break;
  case 6:
    COOPERATIVE_OR_TILED(6, false);
    break;
  case 1:
    COOPERATIVE_OR_TILED(1, false);
    break;
  case 2:
    COOPERATIVE_OR_TILED(2, false);
    break;
  case 3:
    dmas_batched<INTERP><<<grid, 128>>>(
        static_cast<const float2 *>(rc), static_cast<const float2 *>(cr), rx,
        tx, starts, pd, static_cast<float2 *>(signal), ns, nc, na, nt, nv, fs);
    break;
  case 4: {
    dim3 stsw_grid(grid.x, (nt + FRAME_LANES * STSW_FRAMES - 1) /
                               (FRAME_LANES * STSW_FRAMES));
#define STSW(K)                                                                \
  stsw_tiled<K, INTERP><<<stsw_grid, 128>>>(                                   \
      static_cast<const float2 *>(rc), static_cast<const float2 *>(cr), rx,    \
      tx, starts, pd, static_cast<float2 *>(workspace), ns, nc, na, nt, nv,    \
      fs)
    if (k == 2) {
      STSW(2);
    } else if (k == 3) {
      STSW(3);
    } else {
      STSW(4);
    }
#undef STSW
    break;
  }
  }
#undef COOPERATIVE_OR_TILED
#undef TILED
  if (cudaGetLastError() != cudaSuccess)
    return RCABEAM_ERROR_CUDA;
  if (method == 4 && k > 2) {
    const float2 *ccf = static_cast<const float2 *>(workspace);
    if (k == 3)
      finish_stsw<3><<<grid.x, 128>>>(pd, weights, ccf, nv, nt);
    else
      finish_stsw<4><<<grid.x, 128>>>(pd, weights, ccf, nv, nt);
    if (cudaGetLastError() != cudaSuccess)
      return RCABEAM_ERROR_CUDA;
  } else if (method == 1 || method == 4) {
    finish<<<(nv + 127) / 128, 128>>>(
        pd, weights, static_cast<const float2 *>(workspace), nv, nt, method, k);
    if (cudaGetLastError() != cudaSuccess)
      return RCABEAM_ERROR_CUDA;
  }
  return RCABEAM_SUCCESS;
}

template <bool HALF>
static rcabeam_status ensemble_dispatch(
    const void *rc, const void *cr, const float *scan, const float *xe,
    const float *ye, const float *angles, const float *starts, float *pd,
    void *signal, float *weights, void *workspace, void *geometry_workspace,
    size_t ns, size_t nc, size_t na, size_t nt, size_t nv, float c, float fs,
    float fd, float fn, int method, int k, int interpolation) {
#define ENSEMBLE_IMPL(MODE)                                                    \
  ensemble_impl<HALF, MODE>(rc, cr, scan, xe, ye, angles, starts, pd, signal,  \
                            weights, workspace, geometry_workspace, ns, nc,    \
                            na, nt, nv, c, fs, fd, fn, method, k)
  switch (interpolation) {
  case INTERPOLATION_NEAREST:
    return ENSEMBLE_IMPL(INTERPOLATION_NEAREST);
  case INTERPOLATION_LINEAR:
    return ENSEMBLE_IMPL(INTERPOLATION_LINEAR);
  case INTERPOLATION_CUBIC:
    return ENSEMBLE_IMPL(INTERPOLATION_CUBIC);
  default:
    return RCABEAM_ERROR_ARGUMENT;
  }
#undef ENSEMBLE_IMPL
}

rcabeam_status rcabeam_ensemble_device(
    const void *rc, const void *cr, const float *scan, const float *xe,
    const float *ye, const float *angles, const float *starts, float *pd,
    void *signal, float *weights, void *workspace, void *geometry_workspace,
    size_t ns, size_t nc, size_t na, size_t nt, size_t nv, float c, float fs,
    float fd, float fn, int method, int k, int interpolation) {
  return ensemble_dispatch<false>(rc, cr, scan, xe, ye, angles, starts, pd,
                                  signal, weights, workspace,
                                  geometry_workspace, ns, nc, na, nt, nv, c, fs,
                                  fd, fn, method, k, interpolation);
}

rcabeam_status rcabeam_opw_fp16_device(
    const void *rc, const void *cr, const float *scan, const float *xe,
    const float *ye, const float *angles, const float *starts, float *pd,
    void *signal, void *geometry_workspace, size_t ns, size_t nc, size_t na,
    size_t nt, size_t nv, float c, float fs, float fd, float fn,
    int interpolation) {
  if (reinterpret_cast<std::uintptr_t>(rc) % alignof(__half2) != 0 ||
      reinterpret_cast<std::uintptr_t>(cr) % alignof(__half2) != 0)
    return RCABEAM_ERROR_ARGUMENT;
  return ensemble_dispatch<true>(rc, cr, scan, xe, ye, angles, starts, pd,
                                 signal, nullptr, nullptr, geometry_workspace,
                                 ns, nc, na, nt, nv, c, fs, fd, fn, 0, 2,
                                 interpolation);
}
