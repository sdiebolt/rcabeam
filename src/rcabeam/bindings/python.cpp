#include "rcabeam.h"

#include <cuda_runtime.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <chrono>
#include <complex>
#include <stdexcept>
#include <string>

namespace nb = nanobind;
using namespace nb::literals;

using complex64 = std::complex<float>;
using ComplexIn3 = nb::ndarray<const complex64, nb::ndim<3>, nb::c_contig>;
using ComplexOut2 = nb::ndarray<complex64, nb::ndim<2>, nb::c_contig>;
using Coords = nb::ndarray<const float, nb::shape<-1, 3>, nb::c_contig>;
using FloatIn1 = nb::ndarray<const float, nb::ndim<1>, nb::c_contig>;
using FloatOut1 = nb::ndarray<float, nb::ndim<1>, nb::c_contig>;

static void check_cuda(cudaError_t err) {
    if (err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(err));
    }
}

static void check_status(rcabeam_status status) {
    if (status != RCABEAM_SUCCESS) {
        throw std::runtime_error(rcabeam_status_string(status));
    }
}

// GPU memory freed on scope exit. Zero bytes allocates nothing and leaves ptr null.
template <typename T>
struct DeviceBuffer {
    T* ptr = nullptr;
    explicit DeviceBuffer(size_t bytes) {
        if (bytes > 0) check_cuda(cudaMalloc(&ptr, bytes));
    }
    ~DeviceBuffer() {
        if (ptr != nullptr) cudaFree(ptr);
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

template <typename Array>
static bool on_host(const Array& array) {
    return array.device_type() == nb::device::cpu::value;
}

// Bytes of GPU memory needed to stage an array: none if it is already on the GPU.
template <typename Array>
static size_t staging_bytes(const Array& array) {
    return on_host(array) ? array.nbytes() : 0;
}

// GPU pointer to an input, copying host arrays into `owned` first.
template <typename Array, typename T>
static const T* device_input(const Array& input, DeviceBuffer<T>& owned) {
    if (!on_host(input)) return input.data();
    check_cuda(cudaMemcpy(owned.ptr, input.data(), input.nbytes(), cudaMemcpyHostToDevice));
    return owned.ptr;
}

// GPU pointer to write an output to: `owned` for host arrays, the array itself otherwise.
template <typename Array, typename T>
static T* device_output(const Array& output, DeviceBuffer<T>& owned) {
    return on_host(output) ? owned.ptr : output.data();
}

// Copy a computed output back if it lives on the host.
template <typename Array>
static void copy_to_host(const Array& output, const void* device) {
    if (on_host(output) && output.nbytes() > 0)
        check_cuda(cudaMemcpy(output.data(), device, output.nbytes(), cudaMemcpyDeviceToHost));
}

template <typename Array>
static void require_same_shape(const Array& rc, const Array& cr, const char* message) {
    for (size_t axis = 0; axis < rc.ndim(); ++axis)
        if (rc.shape(axis) != cr.shape(axis)) throw std::invalid_argument(message);
}

static void require_interpolation(int interpolation) {
    if (interpolation < 0 || interpolation > 2)
        throw std::invalid_argument("interpolation must be 0 (nearest), 1 (linear) or 2 (cubic)");
}

// True if ns * nc * na * nt values of `value_bytes` bytes each overflow size_t.
static bool overflows(size_t ns, size_t nc, size_t na, size_t nt, size_t value_bytes) {
    return ns > SIZE_MAX / nc / na / nt / value_bytes;
}

// Pack RC and CR to the kernel layout, as complex FP16 if half_storage is set.
// range_error is a device int used to report FP16 range errors.
static void pack_pair(
    const void* rc, const void* cr, void* packed_rc, void* packed_cr, int* range_error,
    bool half_storage, size_t ns, size_t nc, size_t na, size_t nt
) {
    if (!half_storage) {
        check_status(rcabeam_pack_ensemble_device(rc, packed_rc, ns, nc, na, nt));
        check_status(rcabeam_pack_ensemble_device(cr, packed_cr, ns, nc, na, nt));
        return;
    }
    check_cuda(cudaMemset(range_error, 0, sizeof(int)));
    check_status(rcabeam_pack_ensemble_fp16_device(rc, packed_rc, range_error, ns, nc, na, nt));
    check_status(rcabeam_pack_ensemble_fp16_device(cr, packed_cr, range_error, ns, nc, na, nt));
    int invalid = 0;
    check_cuda(cudaMemcpy(&invalid, range_error, sizeof(int), cudaMemcpyDeviceToHost));
    if (invalid) throw std::invalid_argument("FP16 IQ requires finite components within +/-65504; rescale inputs explicitly");
}

void opw(ComplexIn3 iq, ComplexOut2 out) {
    size_t n_voxels = iq.shape(0);
    size_t n_angles = iq.shape(1);
    size_t n_frames = iq.shape(2);
    if (out.shape(0) != n_voxels || out.shape(1) != n_frames) {
        throw std::invalid_argument("out must have shape (n_voxels, n_frames)");
    }

    DeviceBuffer<complex64> owned_iq(staging_bytes(iq));
    DeviceBuffer<complex64> owned_out(staging_bytes(out));
    const void* d_iq = device_input(iq, owned_iq);
    complex64* d_out = device_output(out, owned_out);

    check_status(rcabeam_opw_device(d_iq, d_out, n_voxels, n_angles, n_frames));
    check_cuda(cudaDeviceSynchronize());
    copy_to_host(out, d_out);
}

using AperturePowerFn = rcabeam_status (*)(const void*, float*, size_t, size_t, size_t, size_t, size_t, size_t, size_t);

// Shared body of the XDoppler and RC-FMAS power bindings.
static void aperture_power(
    AperturePowerFn kernel, ComplexIn3 iq, FloatOut1 out,
    size_t rc_start, size_t rc_count, size_t cr_start, size_t cr_count
) {
    size_t n_voxels = iq.shape(0);
    size_t n_angles = iq.shape(1);
    size_t n_frames = iq.shape(2);
    if (out.shape(0) != n_voxels) {
        throw std::invalid_argument("out must have shape (n_voxels,)");
    }

    DeviceBuffer<complex64> owned_iq(staging_bytes(iq));
    DeviceBuffer<float> owned_out(staging_bytes(out));
    const void* d_iq = device_input(iq, owned_iq);
    float* d_out = device_output(out, owned_out);

    check_status(kernel(d_iq, d_out, n_voxels, n_angles, n_frames, rc_start, rc_count, cr_start, cr_count));
    check_cuda(cudaDeviceSynchronize());
    copy_to_host(out, d_out);
}

void xdoppler_pd(ComplexIn3 iq, FloatOut1 out, size_t rc_start, size_t rc_count, size_t cr_start, size_t cr_count) {
    aperture_power(rcabeam_xdoppler_pd_device, iq, out, rc_start, rc_count, cr_start, cr_count);
}

void rc_fmas_pd(ComplexIn3 iq, FloatOut1 out, size_t rc_start, size_t rc_count, size_t cr_start, size_t cr_count) {
    aperture_power(rcabeam_rc_fmas_pd_device, iq, out, rc_start, rc_count, cr_start, cr_count);
}

// Inputs shared by the delay bindings. The constructor checks shapes and
// allocates staging memory; upload() copies host inputs to the GPU.
struct DelayInputs {
    ComplexIn3 iq_ch;
    Coords scan_coords_m;
    FloatIn1 elements_m, angles_rad, t_start_s;
    DeviceBuffer<complex64> owned_iq;
    DeviceBuffer<float> owned_scan, owned_elements, owned_angles, owned_tstart;
    const void* iq = nullptr;
    const float *scan = nullptr, *elements = nullptr, *angles = nullptr, *tstart = nullptr;

    static ComplexIn3 checked(ComplexIn3 iq_ch, FloatIn1 elements_m, FloatIn1 angles_rad, FloatIn1 t_start_s) {
        if (elements_m.shape(0) != iq_ch.shape(1) || angles_rad.shape(0) != iq_ch.shape(2) || t_start_s.shape(0) != iq_ch.shape(2)) {
            throw std::invalid_argument("elements, angles, and t_start shapes must match channel data");
        }
        return iq_ch;
    }

    DelayInputs(ComplexIn3 iq_ch_, Coords scan_coords_m_, FloatIn1 elements_m_, FloatIn1 angles_rad_, FloatIn1 t_start_s_)
        : iq_ch(checked(iq_ch_, elements_m_, angles_rad_, t_start_s_)), scan_coords_m(scan_coords_m_),
          elements_m(elements_m_), angles_rad(angles_rad_), t_start_s(t_start_s_),
          owned_iq(staging_bytes(iq_ch_)), owned_scan(staging_bytes(scan_coords_m_)),
          owned_elements(staging_bytes(elements_m_)), owned_angles(staging_bytes(angles_rad_)),
          owned_tstart(staging_bytes(t_start_s_)) {}

    void upload() {
        iq = device_input(iq_ch, owned_iq);
        scan = device_input(scan_coords_m, owned_scan);
        elements = device_input(elements_m, owned_elements);
        angles = device_input(angles_rad, owned_angles);
        tstart = device_input(t_start_s, owned_tstart);
    }

    size_t n_samples() const { return iq_ch.shape(0); }
    size_t n_channels() const { return iq_ch.shape(1); }
    size_t n_angles() const { return iq_ch.shape(2); }
    size_t n_voxels() const { return scan_coords_m.shape(0); }
};

void delay_rca_channels(
    ComplexIn3 iq_ch, Coords scan_coords_m, FloatIn1 elements_m, FloatIn1 angles_rad, FloatIn1 t_start_s,
    ComplexOut2 out, int config, float sound_speed_m_s, float sampling_freq_hz, float demod_freq_hz, float f_number
) {
    DelayInputs in(iq_ch, scan_coords_m, elements_m, angles_rad, t_start_s);
    if (out.shape(0) != in.n_voxels() || out.shape(1) != in.n_angles()) {
        throw std::invalid_argument("out must have shape (n_voxels, n_angles)");
    }
    DeviceBuffer<complex64> owned_out(staging_bytes(out));
    in.upload();
    complex64* d_out = device_output(out, owned_out);

    check_status(rcabeam_delay_rca_channels_device(
        in.iq, in.scan, in.elements, in.angles, in.tstart, d_out,
        in.n_samples(), in.n_channels(), in.n_angles(), in.n_voxels(),
        config, sound_speed_m_s, sampling_freq_hz, demod_freq_hz, f_number
    ));
    check_cuda(cudaDeviceSynchronize());
    copy_to_host(out, d_out);
}

void delay_rca_channel_data(
    ComplexIn3 iq_ch, Coords scan_coords_m, FloatIn1 elements_m, FloatIn1 angles_rad, FloatIn1 t_start_s,
    ComplexOut2 channel_sum, ComplexOut2 angle_sum, FloatOut1 n_active,
    int config, float sound_speed_m_s, float sampling_freq_hz, float demod_freq_hz, float f_number
) {
    DelayInputs in(iq_ch, scan_coords_m, elements_m, angles_rad, t_start_s);
    size_t n_voxels = in.n_voxels();
    if (channel_sum.shape(0) != n_voxels || channel_sum.shape(1) != in.n_channels()) throw std::invalid_argument("channel_sum must have shape (n_voxels, n_channels)");
    if (angle_sum.shape(0) != n_voxels || angle_sum.shape(1) != in.n_angles()) throw std::invalid_argument("angle_sum must have shape (n_voxels, n_angles)");
    if (n_active.shape(0) != n_voxels) throw std::invalid_argument("n_active must have shape (n_voxels,)");

    DeviceBuffer<complex64> owned_channel(staging_bytes(channel_sum));
    DeviceBuffer<complex64> owned_angle(staging_bytes(angle_sum));
    DeviceBuffer<float> owned_active(staging_bytes(n_active));
    in.upload();
    complex64* d_channel = device_output(channel_sum, owned_channel);
    complex64* d_angle = device_output(angle_sum, owned_angle);
    float* d_active = device_output(n_active, owned_active);

    check_status(rcabeam_delay_rca_channel_data_device(
        in.iq, in.scan, in.elements, in.angles, in.tstart, d_channel, d_angle, d_active,
        in.n_samples(), in.n_channels(), in.n_angles(), n_voxels,
        config, sound_speed_m_s, sampling_freq_hz, demod_freq_hz, f_number
    ));
    check_cuda(cudaDeviceSynchronize());
    copy_to_host(channel_sum, d_channel);
    copy_to_host(angle_sum, d_angle);
    copy_to_host(n_active, d_active);
}

double ensemble_from_channels(
    nb::ndarray<const complex64, nb::ndim<4>, nb::c_contig> rc,
    nb::ndarray<const complex64, nb::ndim<4>, nb::c_contig> cr,
    Coords scan, FloatIn1 xe, FloatIn1 ye, FloatIn1 angles, FloatIn1 starts,
    nb::ndarray<float, nb::shape<-1, 2>, nb::c_contig> pd,
    ComplexOut2 signal,
    FloatOut1 weights,
    float c, float fs, float fd, float fn, int method, int k, bool half_storage, int interpolation
) {
    size_t ns=rc.shape(0), nc=rc.shape(1), na=rc.shape(2), nt=rc.shape(3), nv=scan.shape(0);
    require_same_shape(rc, cr, "RC/CR ensemble shapes must match");
    if (ns<2 || !nc || !na || !nt || !nv || method<0 || method>6) throw std::invalid_argument("invalid ensemble dimensions or method");
    require_interpolation(interpolation);
    if (xe.shape(0)!=nc || ye.shape(0)!=nc || angles.shape(0)!=na || starts.shape(0)!=na) throw std::invalid_argument("geometry must match channel data");
    bool apertures = method == 5 || method == 6;
    size_t signal_planes = apertures ? 2 : 1;
    if (apertures && signal.shape(0) == 0) throw std::invalid_argument("separate apertures require signal output");
    if (pd.shape(0)!=nv || (method==4 && weights.shape(0)!=nv) || signal.shape(1)!=nt || (signal.shape(0)!=0 && signal.shape(0)!=nv*signal_planes)) throw std::invalid_argument("invalid ensemble output shapes");
    if (method==4 && (k<2 || k>4 || na<static_cast<size_t>(k))) throw std::invalid_argument("St-SW needs 2<=k<=4 and at least k angles");
    if (half_storage && method != 0) throw std::invalid_argument("FP16 IQ storage is supported only for OPW");
    DeviceBuffer<complex64> owned_rc(staging_bytes(rc)), owned_cr(staging_bytes(cr));
    DeviceBuffer<float> owned_scan(staging_bytes(scan)), owned_x(staging_bytes(xe)), owned_y(staging_bytes(ye));
    DeviceBuffer<float> owned_angles(staging_bytes(angles)), owned_starts(staging_bytes(starts));
    DeviceBuffer<float> owned_pd(staging_bytes(pd));
    DeviceBuffer<float> owned_weights(method==4 ? staging_bytes(weights) : 0);
    DeviceBuffer<complex64> owned_signal(staging_bytes(signal));
    auto upload_start = std::chrono::steady_clock::now();
    const void* dr=device_input(rc,owned_rc); const void* dq=device_input(cr,owned_cr);
    bool uploaded = on_host(rc) || on_host(cr);
    // Include pageable staging and completion of the raw uploads, not allocation.
    if (uploaded) check_cuda(cudaStreamSynchronize(nullptr));
    double raw_upload_seconds = uploaded
        ? std::chrono::duration<double>(std::chrono::steady_clock::now() - upload_start).count() : 0.0;
    const float* ds=device_input(scan,owned_scan); const float* dx=device_input(xe,owned_x); const float* dy=device_input(ye,owned_y);
    const float* da=device_input(angles,owned_angles); const float* dt=device_input(starts,owned_starts);
    float* dp=device_output(pd,owned_pd);
    float* dw=method==4 ? device_output(weights,owned_weights) : nullptr;
    complex64* di=signal.shape(0)==0 ? nullptr : device_output(signal,owned_signal);
    size_t packed_bytes = rc.nbytes() / (half_storage ? 2 : 1);
    DeviceBuffer<complex64> packed_rc(packed_bytes), packed_cr(packed_bytes);
    DeviceBuffer<int> range_error(half_storage ? sizeof(int) : 0);
    pack_pair(dr,dq,packed_rc.ptr,packed_cr.ptr,range_error.ptr,half_storage,ns,nc,na,nt);
    // Cooperative-kernel methods (OPW, XDoppler, RC-FMAS, apertures) get longer
    // launches to reduce wave tails; keep St-SW scratch bounded and DMAS as tuned.
    size_t limit=(method==3 || method==4) ? 4096:16384;
    size_t tile=nv<limit ? nv:limit;
    DeviceBuffer<complex64> workspace(method==4 ? tile*k*k*nt*sizeof(complex64):0);
    DeviceBuffer<float4> geometry_workspace(2*tile*(nc+na)*sizeof(float4));
    for (size_t start=0; start<nv; start+=tile) {
        size_t count=nv-start<tile ? nv-start:tile;
        if (half_storage) {
            check_status(rcabeam_opw_fp16_device(packed_rc.ptr,packed_cr.ptr,ds+3*start,dx,dy,da,dt,dp+2*start,di ? di+start*nt:nullptr,geometry_workspace.ptr,ns,nc,na,nt,count,c,fs,fd,fn,interpolation));
        } else {
            check_status(rcabeam_ensemble_device(packed_rc.ptr,packed_cr.ptr,ds+3*start,dx,dy,da,dt,dp+2*start,di ? di+start*nt*signal_planes:nullptr,dw ? dw+start:nullptr,workspace.ptr,geometry_workspace.ptr,ns,nc,na,nt,count,c,fs,fd,fn,method,k,interpolation));
        }
    }
    check_cuda(cudaDeviceSynchronize());
    copy_to_host(pd,dp);
    copy_to_host(signal,di);
    if (method==4) copy_to_host(weights,dw);
    return raw_upload_seconds;
}

template <typename Array>
static void require_current_device(const Array& array, int device) {
    if (array.device_type() != nb::device::cuda::value)
        throw std::invalid_argument("resident buffers must be CUDA arrays");
    cudaPointerAttributes attributes{};
    check_cuda(cudaPointerGetAttributes(&attributes, array.data()));
    if (attributes.type != cudaMemoryTypeDevice || attributes.device != device)
        throw std::invalid_argument("resident buffers must belong to the current CUDA device");
}

void pack_opw_channels(
    nb::ndarray<const complex64, nb::ndim<4>, nb::c_contig> rc,
    nb::ndarray<const complex64, nb::ndim<4>, nb::c_contig> cr,
    nb::ndarray<unsigned char, nb::ndim<1>, nb::c_contig> packed_rc,
    nb::ndarray<unsigned char, nb::ndim<1>, nb::c_contig> packed_cr,
    nb::ndarray<int, nb::ndim<1>, nb::c_contig> range_error, bool half_storage
) {
    size_t ns=rc.shape(0), nc=rc.shape(1), na=rc.shape(2), nt=rc.shape(3);
    if (ns<2 || !nc || !na || !nt || overflows(ns,nc,na,nt,sizeof(complex64)))
        throw std::invalid_argument("invalid channel dimensions");
    require_same_shape(rc, cr, "RC/CR shapes must match");
    size_t bytes=rc.nbytes()/(half_storage ? 2:1);
    if (packed_rc.nbytes()!=bytes || packed_cr.nbytes()!=bytes || range_error.size()!=1)
        throw std::invalid_argument("invalid packed buffer sizes");
    int device; check_cuda(cudaGetDevice(&device));
    require_current_device(rc,device); require_current_device(cr,device);
    require_current_device(packed_rc,device); require_current_device(packed_cr,device);
    require_current_device(range_error,device);
    pack_pair(rc.data(),cr.data(),packed_rc.data(),packed_cr.data(),range_error.data(),half_storage,ns,nc,na,nt);
    check_cuda(cudaStreamSynchronize(nullptr));
}

void pack_opw_channels_int16(
    nb::ndarray<const int16_t, nb::ndim<5>, nb::c_contig> rc,
    nb::ndarray<const int16_t, nb::ndim<5>, nb::c_contig> cr,
    nb::ndarray<unsigned char, nb::ndim<1>, nb::c_contig> packed_rc,
    nb::ndarray<unsigned char, nb::ndim<1>, nb::c_contig> packed_cr
) {
    size_t ns=rc.shape(0), nc=rc.shape(1), na=rc.shape(2), nt=rc.shape(3);
    if (!ns || !nc || !na || !nt || rc.shape(4)!=2 || overflows(ns,nc,na,nt,2*sizeof(complex64)))
        throw std::invalid_argument("invalid channel dimensions");
    require_same_shape(rc, cr, "RC/CR shapes must match");
    size_t bytes=ns*nc*na*nt*sizeof(complex64);
    if (packed_rc.nbytes()!=bytes || packed_cr.nbytes()!=bytes)
        throw std::invalid_argument("invalid packed buffer sizes");
    int device; check_cuda(cudaGetDevice(&device));
    require_current_device(rc,device); require_current_device(cr,device);
    require_current_device(packed_rc,device); require_current_device(packed_cr,device);
    check_status(rcabeam_pack_ensemble_int16_device(rc.data(),packed_rc.data(),ns,nc,na,nt));
    check_status(rcabeam_pack_ensemble_int16_device(cr.data(),packed_cr.data(),ns,nc,na,nt));
    check_cuda(cudaStreamSynchronize(nullptr));
}

void opw_from_packed(
    nb::ndarray<const unsigned char, nb::ndim<1>, nb::c_contig> rc,
    nb::ndarray<const unsigned char, nb::ndim<1>, nb::c_contig> cr,
    Coords scan, FloatIn1 xe, FloatIn1 ye, FloatIn1 angles, FloatIn1 starts,
    nb::ndarray<float, nb::shape<-1,2>, nb::c_contig> pd,
    ComplexOut2 signal,
    nb::ndarray<unsigned char, nb::ndim<1>, nb::c_contig> geometry_workspace,
    size_t ns, size_t nc, size_t na, size_t nt,
    float c, float fs, float fd, float fn, bool half_storage, int interpolation
) {
    require_interpolation(interpolation);
    size_t nv=scan.shape(0), tile=nv<16384 ? nv:16384;
    if (ns<2 || !nc || !na || !nt || !nv || overflows(ns,nc,na,nt,sizeof(complex64)))
        throw std::invalid_argument("invalid packed dimensions");
    size_t bytes=ns*nc*na*nt*(half_storage ? 4:8);
    if (rc.nbytes()!=bytes || cr.nbytes()!=bytes || xe.size()!=nc || ye.size()!=nc ||
        angles.size()!=na || starts.size()!=na || pd.shape(0)!=nv ||
        signal.shape(0)!=nv || signal.shape(1)!=nt || geometry_workspace.nbytes()!=2*tile*(nc+na)*sizeof(float4))
        throw std::invalid_argument("invalid resident buffer shapes");
    int device; check_cuda(cudaGetDevice(&device));
    require_current_device(rc,device); require_current_device(cr,device);
    require_current_device(scan,device); require_current_device(xe,device); require_current_device(ye,device);
    require_current_device(angles,device); require_current_device(starts,device);
    require_current_device(pd,device); require_current_device(signal,device); require_current_device(geometry_workspace,device);
    for (size_t start=0; start<nv; start+=tile) {
        size_t count=nv-start<tile ? nv-start:tile;
        if (half_storage) {
            check_status(rcabeam_opw_fp16_device(rc.data(),cr.data(),scan.data()+3*start,xe.data(),ye.data(),angles.data(),starts.data(),pd.data()+2*start,signal.data()+start*nt,geometry_workspace.data(),ns,nc,na,nt,count,c,fs,fd,fn,interpolation));
        } else {
            check_status(rcabeam_ensemble_device(rc.data(),cr.data(),scan.data()+3*start,xe.data(),ye.data(),angles.data(),starts.data(),pd.data()+2*start,signal.data()+start*nt,nullptr,nullptr,geometry_workspace.data(),ns,nc,na,nt,count,c,fs,fd,fn,0,2,interpolation));
        }
    }
    check_cuda(cudaStreamSynchronize(nullptr));
}

NB_MODULE(_cuda_impl, m) {
    m.doc() = "Python bindings for the rcabeam CUDA core";
    m.def("pack_opw_channels", &pack_opw_channels, nb::call_guard<nb::gil_scoped_release>(),
        "rc"_a.noconvert(), "cr"_a.noconvert(), "packed_rc"_a.noconvert(), "packed_cr"_a.noconvert(),
        "range_error"_a.noconvert(), "half_storage"_a);
    m.def("pack_opw_channels_int16", &pack_opw_channels_int16, nb::call_guard<nb::gil_scoped_release>(),
        "rc"_a.noconvert(), "cr"_a.noconvert(), "packed_rc"_a.noconvert(), "packed_cr"_a.noconvert());
    m.def("opw_from_packed", &opw_from_packed, nb::call_guard<nb::gil_scoped_release>(),
        "rc"_a.noconvert(), "cr"_a.noconvert(), "scan"_a.noconvert(), "xe"_a.noconvert(), "ye"_a.noconvert(),
        "angles"_a.noconvert(), "starts"_a.noconvert(), "pd"_a.noconvert(), "signal"_a.noconvert(),
        "geometry_workspace"_a.noconvert(), "ns"_a, "nc"_a, "na"_a, "nt"_a,
        "c"_a, "fs"_a, "fd"_a, "fn"_a, "half_storage"_a, "interpolation"_a);
    m.def("ensemble_from_channels", &ensemble_from_channels, nb::call_guard<nb::gil_scoped_release>(),
        "rc"_a.noconvert(), "cr"_a.noconvert(), "scan"_a.noconvert(), "xe"_a.noconvert(), "ye"_a.noconvert(),
        "angles"_a.noconvert(), "starts"_a.noconvert(), "pd"_a.noconvert(), "signal"_a.noconvert(), "weights"_a.noconvert(),
        "c"_a, "fs"_a, "fd"_a, "fn"_a, "method"_a, "k"_a, "half_storage"_a = false, "interpolation"_a = 1);
    m.def("opw", &opw, nb::call_guard<nb::gil_scoped_release>(), "iq"_a.noconvert(), "out"_a.noconvert());
    m.def("xdoppler_pd", &xdoppler_pd, nb::call_guard<nb::gil_scoped_release>(), "iq"_a.noconvert(), "out"_a.noconvert(), "rc_start"_a, "rc_count"_a, "cr_start"_a, "cr_count"_a);
    m.def("rc_fmas_pd", &rc_fmas_pd, nb::call_guard<nb::gil_scoped_release>(), "iq"_a.noconvert(), "out"_a.noconvert(), "rc_start"_a, "rc_count"_a, "cr_start"_a, "cr_count"_a);
    m.def("delay_rca_channels", &delay_rca_channels, nb::call_guard<nb::gil_scoped_release>(),
        "iq_ch"_a.noconvert(), "scan_coords_m"_a.noconvert(), "elements_m"_a.noconvert(), "angles_rad"_a.noconvert(),
        "t_start_s"_a.noconvert(), "out"_a.noconvert(), "config"_a,
        "sound_speed_m_s"_a, "sampling_freq_hz"_a, "demod_freq_hz"_a, "f_number"_a);
    m.def("delay_rca_channel_data", &delay_rca_channel_data, nb::call_guard<nb::gil_scoped_release>(),
        "iq_ch"_a.noconvert(), "scan_coords_m"_a.noconvert(), "elements_m"_a.noconvert(), "angles_rad"_a.noconvert(),
        "t_start_s"_a.noconvert(), "channel_sum"_a.noconvert(), "angle_sum"_a.noconvert(), "n_active"_a.noconvert(),
        "config"_a, "sound_speed_m_s"_a, "sampling_freq_hz"_a, "demod_freq_hz"_a, "f_number"_a);
}
