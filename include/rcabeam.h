#pragma once

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* All pointers are device pointers. Launches use the default CUDA stream. */

typedef enum rcabeam_status {
    RCABEAM_SUCCESS = 0,
    RCABEAM_ERROR_CUDA = 1,
    RCABEAM_ERROR_ARGUMENT = 2,
} rcabeam_status;

/* Short description of a status code. */
const char* rcabeam_status_string(rcabeam_status status);

/* Sum complex64 iq (n_voxels, n_angles, n_frames) over angles into out (n_voxels, n_frames). */
rcabeam_status rcabeam_opw_device(
    const void* iq,
    void* out,
    size_t n_voxels,
    size_t n_angles,
    size_t n_frames
);

/* XDoppler power of complex64 iq (n_voxels, n_angles, n_frames) into out (n_voxels,).
 * RC and CR use angles [rc_start, rc_start + rc_count) and [cr_start, cr_start + cr_count). */
rcabeam_status rcabeam_xdoppler_pd_device(
    const void* iq,
    float* out,
    size_t n_voxels,
    size_t n_angles,
    size_t n_frames,
    size_t rc_start,
    size_t rc_count,
    size_t cr_start,
    size_t cr_count
);

/* RC-FMAS power, with the same arguments as rcabeam_xdoppler_pd_device. */
rcabeam_status rcabeam_rc_fmas_pd_device(
    const void* iq,
    float* out,
    size_t n_voxels,
    size_t n_angles,
    size_t n_frames,
    size_t rc_start,
    size_t rc_count,
    size_t cr_start,
    size_t cr_count
);

/* Delay-and-sum complex64 channels (n_samples, n_channels, n_angles) of one aperture
 * into out (n_voxels, n_angles). scan_coords_m is (n_voxels, 3) as (x, z, y).
 * config: 0 RC (receive on x elements), 1 CR (receive on y elements). */
rcabeam_status rcabeam_delay_rca_channels_device(
    const void* iq_ch,
    const float* scan_coords_m,
    const float* elements_m,
    const float* angles_rad,
    const float* t_start_s,
    void* out,
    size_t n_samples,
    size_t n_channels,
    size_t n_angles,
    size_t n_voxels,
    int config,
    float sound_speed_m_s,
    float sampling_freq_hz,
    float demod_freq_hz,
    float f_number
);

/* Like rcabeam_delay_rca_channels_device, also writing the sum over angles
 * channel_sum (n_voxels, n_channels) and the active channel count n_active (n_voxels,).
 * angle_sum (n_voxels, n_angles) is the output of rcabeam_delay_rca_channels_device. */
rcabeam_status rcabeam_delay_rca_channel_data_device(
    const void* iq_ch,
    const float* scan_coords_m,
    const float* elements_m,
    const float* angles_rad,
    const float* t_start_s,
    void* channel_sum,
    void* angle_sum,
    float* n_active,
    size_t n_samples,
    size_t n_channels,
    size_t n_angles,
    size_t n_voxels,
    int config,
    float sound_speed_m_s,
    float sampling_freq_hz,
    float demod_freq_hz,
    float f_number
);

/* Reorder complex64 (samples, channels, angles, frames) to (channels, angles, samples, frames). */
rcabeam_status rcabeam_pack_ensemble_device(const void* source, void* target, size_t ns, size_t nc, size_t na, size_t nt);

/* Like rcabeam_pack_ensemble_device, from int16 (samples, channels, angles, frames, 2)
 * holding (I, Q) as Verasonics BS modes deliver them. Writes I - jQ (see the int16 note
 * in the README). */
rcabeam_status rcabeam_pack_ensemble_int16_device(const void* source, void* target, size_t ns, size_t nc, size_t na,
                                                  size_t nt);

/* Beamform packed complex64 RC and CR channels (channels, angles, samples, frames).
 *
 * method: 0 OPW, 1 XDoppler, 2 RC-FMAS, 3 DMAS-CCF-ACF, 4 St-SW, 5 separate apertures,
 *   6 separate apertures after RC-FMAS's per-angle signed square root.
 * pd: n_voxels * 2 floats used as scratch; the power is in the even entries.
 *   Methods 5 and 6 leave it at zero.
 * signal: optional complex64 output.
 *   Methods 0-2: (n_voxels, n_frames). Method 3: same shape, holding the real DMAS response.
 *   Method 4: must be null.
 *   Methods 5 and 6: required, (n_voxels, 2, n_frames), the RC row then the CR row per voxel.
 * weights, workspace: St-SW only. weights is (n_voxels,); workspace is complex64
 *   (n_voxels, k, k, n_frames). Divide weights by their maximum over the full volume
 *   before multiplying pd.
 * geometry_workspace: 2 * n_voxels * (n_channels + n_angles) float4 values.
 * interpolation: 0 nearest, 1 linear, 2 cubic (Catmull-Rom). Every mode reads samples
 *   with 0 <= index <= n_samples - 1; cubic taps past either end repeat the edge sample.
 *
 * Methods 0, 1, 2, 5 and 6 use vector loads when n_frames is even, RC and CR are
 * 16-byte aligned and indices fit in 32 bits; otherwise scalar loads, with the same result.
 */
rcabeam_status rcabeam_ensemble_device(
    const void* rc, const void* cr, const float* scan, const float* xe, const float* ye,
    const float* angles, const float* starts, float* pd, void* signal, float* weights,
    void* workspace, void* geometry_workspace, size_t ns, size_t nc, size_t na, size_t nt, size_t nv,
    float c, float fs, float fd, float fn, int method, int k, int interpolation
);

/* Like rcabeam_pack_ensemble_device, writing complex FP16 (two IEEE halves).
 * range_error points to one int set to zero by the caller; it becomes one if any
 * component is not finite or exceeds 65504 in magnitude. Check it before
 * beamforming. Underflow and rounding are not errors. Source and target must not
 * overlap. Source must be 8-byte aligned; target and range_error 4-byte aligned. */
rcabeam_status rcabeam_pack_ensemble_fp16_device(
    const void* source, void* target, int* range_error,
    size_t ns, size_t nc, size_t na, size_t nt
);

/* OPW (method 0 of rcabeam_ensemble_device) from FP16-packed RC and CR, computed in FP32.
 * pd, signal (complex64) and geometry_workspace are as in rcabeam_ensemble_device.
 * Inputs must be 4-byte aligned and checked with the FP16 packer's range_error. */
rcabeam_status rcabeam_opw_fp16_device(
    const void* rc, const void* cr, const float* scan, const float* xe, const float* ye,
    const float* angles, const float* starts, float* pd, void* signal,
    void* geometry_workspace, size_t ns, size_t nc, size_t na, size_t nt, size_t nv,
    float c, float fs, float fd, float fn, int interpolation
);

#ifdef __cplusplus
}
#endif
