// SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
// Copyright (c) 2026 Ligandal, Inc. (@nanogenomic).
// Native SM120 (Blackwell RTX PRO 6000 / 188 SMs) serving ops.
// Zero-spill, L1-I-cache-compact (< 128 KiB CUBIN), vectorized 128-bit memory paths,
// CUDA 13.3 L2 access policy window persistence & Green Context SM-split probe.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float clamped_relu2_exact_f32(float x, float limit, float inv_limit) {
    if (isnan(x)) {
        return x;
    }
    float clamped = limit * tanhf(x * inv_limit);
    if (isnan(clamped)) {
        return clamped;
    }
    float pos = clamped > 0.0f ? clamped : 0.0f;
    return pos * pos;
}

__global__ void __launch_bounds__(256, 4)
k_clamped_relu2_bf16_vec8(
    const __nv_bfloat16* __restrict__ in_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int64_t n_vec,
    int64_t num_elems,
    float limit,
    float inv_limit
) {
    const uint4* __restrict__ in_v = reinterpret_cast<const uint4*>(in_ptr);
    uint4* __restrict__ out_v = reinterpret_cast<uint4*>(out_ptr);

    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    for (int64_t i = idx; i < n_vec; i += stride) {
        uint4 v = __ldg(in_v + i);
        __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&v.x);
        __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(&v.y);
        __nv_bfloat162 p2 = *reinterpret_cast<const __nv_bfloat162*>(&v.z);
        __nv_bfloat162 p3 = *reinterpret_cast<const __nv_bfloat162*>(&v.w);

        float2 f0 = __bfloat1622float2(p0);
        float2 f1 = __bfloat1622float2(p1);
        float2 f2 = __bfloat1622float2(p2);
        float2 f3 = __bfloat1622float2(p3);

        f0.x = clamped_relu2_exact_f32(f0.x, limit, inv_limit);
        f0.y = clamped_relu2_exact_f32(f0.y, limit, inv_limit);
        f1.x = clamped_relu2_exact_f32(f1.x, limit, inv_limit);
        f1.y = clamped_relu2_exact_f32(f1.y, limit, inv_limit);
        f2.x = clamped_relu2_exact_f32(f2.x, limit, inv_limit);
        f2.y = clamped_relu2_exact_f32(f2.y, limit, inv_limit);
        f3.x = clamped_relu2_exact_f32(f3.x, limit, inv_limit);
        f3.y = clamped_relu2_exact_f32(f3.y, limit, inv_limit);

        uint4 ov;
        *reinterpret_cast<__nv_bfloat162*>(&ov.x) = __float22bfloat162_rn(f0);
        *reinterpret_cast<__nv_bfloat162*>(&ov.y) = __float22bfloat162_rn(f1);
        *reinterpret_cast<__nv_bfloat162*>(&ov.z) = __float22bfloat162_rn(f2);
        *reinterpret_cast<__nv_bfloat162*>(&ov.w) = __float22bfloat162_rn(f3);
        out_v[i] = ov;
    }

    int64_t tail_start = n_vec * 8;
    for (int64_t t = tail_start + idx; t < num_elems; t += stride) {
        float x = __bfloat162float(__ldg(in_ptr + t));
        out_ptr[t] = __float2bfloat16_rn(clamped_relu2_exact_f32(x, limit, inv_limit));
    }
}

__global__ void __launch_bounds__(256, 4)
k_clamped_relu2_bf16_scalar(
    const __nv_bfloat16* __restrict__ in_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int64_t num_elems,
    float limit,
    float inv_limit
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = idx; i < num_elems; i += stride) {
        float x = __bfloat162float(__ldg(in_ptr + i));
        out_ptr[i] = __float2bfloat16_rn(clamped_relu2_exact_f32(x, limit, inv_limit));
    }
}

__global__ void __launch_bounds__(256, 4)
k_clamped_relu2_fp16_vec8(
    const __half* __restrict__ in_ptr,
    __half* __restrict__ out_ptr,
    int64_t n_vec,
    int64_t num_elems,
    float limit,
    float inv_limit
) {
    const uint4* __restrict__ in_v = reinterpret_cast<const uint4*>(in_ptr);
    uint4* __restrict__ out_v = reinterpret_cast<uint4*>(out_ptr);

    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    for (int64_t i = idx; i < n_vec; i += stride) {
        uint4 v = __ldg(in_v + i);
        __half2 p0 = *reinterpret_cast<const __half2*>(&v.x);
        __half2 p1 = *reinterpret_cast<const __half2*>(&v.y);
        __half2 p2 = *reinterpret_cast<const __half2*>(&v.z);
        __half2 p3 = *reinterpret_cast<const __half2*>(&v.w);

        float2 f0 = __half22float2(p0);
        float2 f1 = __half22float2(p1);
        float2 f2 = __half22float2(p2);
        float2 f3 = __half22float2(p3);

        f0.x = clamped_relu2_exact_f32(f0.x, limit, inv_limit);
        f0.y = clamped_relu2_exact_f32(f0.y, limit, inv_limit);
        f1.x = clamped_relu2_exact_f32(f1.x, limit, inv_limit);
        f1.y = clamped_relu2_exact_f32(f1.y, limit, inv_limit);
        f2.x = clamped_relu2_exact_f32(f2.x, limit, inv_limit);
        f2.y = clamped_relu2_exact_f32(f2.y, limit, inv_limit);
        f3.x = clamped_relu2_exact_f32(f3.x, limit, inv_limit);
        f3.y = clamped_relu2_exact_f32(f3.y, limit, inv_limit);

        uint4 ov;
        *reinterpret_cast<__half2*>(&ov.x) = __float22half2_rn(f0);
        *reinterpret_cast<__half2*>(&ov.y) = __float22half2_rn(f1);
        *reinterpret_cast<__half2*>(&ov.z) = __float22half2_rn(f2);
        *reinterpret_cast<__half2*>(&ov.w) = __float22half2_rn(f3);
        out_v[i] = ov;
    }

    int64_t tail_start = n_vec * 8;
    for (int64_t t = tail_start + idx; t < num_elems; t += stride) {
        float x = __half2float(__ldg(in_ptr + t));
        out_ptr[t] = __float2half_rn(clamped_relu2_exact_f32(x, limit, inv_limit));
    }
}

__global__ void __launch_bounds__(256, 4)
k_clamped_relu2_fp32_vec4(
    const float* __restrict__ in_ptr,
    float* __restrict__ out_ptr,
    int64_t n_vec,
    int64_t num_elems,
    float limit,
    float inv_limit
) {
    const float4* __restrict__ in_v = reinterpret_cast<const float4*>(in_ptr);
    float4* __restrict__ out_v = reinterpret_cast<float4*>(out_ptr);

    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    for (int64_t i = idx; i < n_vec; i += stride) {
        float4 v = __ldg(in_v + i);
        v.x = clamped_relu2_exact_f32(v.x, limit, inv_limit);
        v.y = clamped_relu2_exact_f32(v.y, limit, inv_limit);
        v.z = clamped_relu2_exact_f32(v.z, limit, inv_limit);
        v.w = clamped_relu2_exact_f32(v.w, limit, inv_limit);
        out_v[i] = v;
    }

    int64_t tail_start = n_vec * 4;
    for (int64_t t = tail_start + idx; t < num_elems; t += stride) {
        out_ptr[t] = clamped_relu2_exact_f32(__ldg(in_ptr + t), limit, inv_limit);
    }
}

__global__ void __launch_bounds__(256, 4)
k_clamped_relu2_fp32_scalar(
    const float* __restrict__ in_ptr,
    float* __restrict__ out_ptr,
    int64_t num_elems,
    float limit,
    float inv_limit
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = idx; i < num_elems; i += stride) {
        out_ptr[i] = clamped_relu2_exact_f32(__ldg(in_ptr + i), limit, inv_limit);
    }
}

static inline int pick_wave_grid(int64_t work_items, int threads, int sm_count_hint) {
    if (work_items <= 0) return 0;
    int64_t raw = (work_items + threads - 1) / threads;
    // Cap to 4 waves per SM (SM120 = 188 SMs * 4 CTAs/SM = 752 CTAs, grid-stride loop handles larger).
    int64_t cap = static_cast<int64_t>(sm_count_hint > 0 ? sm_count_hint : 188) * 4;
    int64_t g = raw < cap ? raw : cap;
    return static_cast<int>(g < 1 ? 1 : g);
}

static inline int get_cached_sm_count() {
    static int cached = 0;
    if (cached <= 0) {
        int dev = 0;
        int sms = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
            sms > 0) {
            cached = sms;
        } else {
            cached = 188;
        }
    }
    return cached;
}

}  // namespace

extern "C" {

int sm120_clamped_relu2_bf16_sm120(
    const void* in_ptr,
    void* out_ptr,
    int64_t num_elems,
    float limit,
    void* cuda_stream
) {
    if (num_elems <= 0) return 0;
    if (!in_ptr || !out_ptr || !(limit > 0.0f) || !isfinite(limit)) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
    const float inv_limit = 1.0f / limit;
    const int threads = 256;
    const int sms = get_cached_sm_count();
    const uintptr_t in_addr = reinterpret_cast<uintptr_t>(in_ptr);
    const uintptr_t out_addr = reinterpret_cast<uintptr_t>(out_ptr);

    if (((in_addr | out_addr) & 15u) == 0 && num_elems >= 8) {
        int64_t n_vec = num_elems / 8;
        int grid = pick_wave_grid(n_vec, threads, sms);
        k_clamped_relu2_bf16_vec8<<<grid, threads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(in_ptr),
            reinterpret_cast<__nv_bfloat16*>(out_ptr),
            n_vec,
            num_elems,
            limit,
            inv_limit
        );
    } else {
        int grid = pick_wave_grid(num_elems, threads, sms);
        k_clamped_relu2_bf16_scalar<<<grid, threads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(in_ptr),
            reinterpret_cast<__nv_bfloat16*>(out_ptr),
            num_elems,
            limit,
            inv_limit
        );
    }
    return static_cast<int>(cudaGetLastError());
}

int sm120_clamped_relu2_fp16_sm120(
    const void* in_ptr,
    void* out_ptr,
    int64_t num_elems,
    float limit,
    void* cuda_stream
) {
    if (num_elems <= 0) return 0;
    if (!in_ptr || !out_ptr || !(limit > 0.0f) || !isfinite(limit)) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
    const float inv_limit = 1.0f / limit;
    const int threads = 256;
    const int sms = get_cached_sm_count();
    const uintptr_t in_addr = reinterpret_cast<uintptr_t>(in_ptr);
    const uintptr_t out_addr = reinterpret_cast<uintptr_t>(out_ptr);

    if (((in_addr | out_addr) & 15u) == 0 && num_elems >= 8) {
        int64_t n_vec = num_elems / 8;
        int grid = pick_wave_grid(n_vec, threads, sms);
        k_clamped_relu2_fp16_vec8<<<grid, threads, 0, stream>>>(
            reinterpret_cast<const __half*>(in_ptr),
            reinterpret_cast<__half*>(out_ptr),
            n_vec,
            num_elems,
            limit,
            inv_limit
        );
    } else {
        int grid = pick_wave_grid(num_elems, threads, sms);
        int64_t n_vec = 0;
        k_clamped_relu2_fp16_vec8<<<grid, threads, 0, stream>>>(
            reinterpret_cast<const __half*>(in_ptr),
            reinterpret_cast<__half*>(out_ptr),
            n_vec,
            num_elems,
            limit,
            inv_limit
        );
    }
    return static_cast<int>(cudaGetLastError());
}

int sm120_clamped_relu2_fp32_sm120(
    const void* in_ptr,
    void* out_ptr,
    int64_t num_elems,
    float limit,
    void* cuda_stream
) {
    if (num_elems <= 0) return 0;
    if (!in_ptr || !out_ptr || !(limit > 0.0f) || !isfinite(limit)) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
    const float inv_limit = 1.0f / limit;
    const int threads = 256;
    const int sms = get_cached_sm_count();
    const uintptr_t in_addr = reinterpret_cast<uintptr_t>(in_ptr);
    const uintptr_t out_addr = reinterpret_cast<uintptr_t>(out_ptr);

    if (((in_addr | out_addr) & 15u) == 0 && num_elems >= 4) {
        int64_t n_vec = num_elems / 4;
        int grid = pick_wave_grid(n_vec, threads, sms);
        k_clamped_relu2_fp32_vec4<<<grid, threads, 0, stream>>>(
            reinterpret_cast<const float*>(in_ptr),
            reinterpret_cast<float*>(out_ptr),
            n_vec,
            num_elems,
            limit,
            inv_limit
        );
    } else {
        int grid = pick_wave_grid(num_elems, threads, sms);
        k_clamped_relu2_fp32_scalar<<<grid, threads, 0, stream>>>(
            reinterpret_cast<const float*>(in_ptr),
            reinterpret_cast<float*>(out_ptr),
            num_elems,
            limit,
            inv_limit
        );
    }
    return static_cast<int>(cudaGetLastError());
}

int sm120_pin_l2_hot_window(
    const void* ptr,
    uint64_t bytes,
    float hit_ratio,
    uint64_t persist_limit_bytes,
    void* cuda_stream
) {
    if (!ptr || bytes == 0) return -1;
    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) return static_cast<int>(err);

    int max_persist = 0;
    int max_window = 0;
    cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, dev);
    cudaDeviceGetAttribute(&max_window, cudaDevAttrMaxAccessPolicyWindowSize, dev);

    uint64_t clamped_persist = persist_limit_bytes;
    if (max_persist > 0 && clamped_persist > static_cast<uint64_t>(max_persist)) {
        clamped_persist = static_cast<uint64_t>(max_persist);
    }
    if (clamped_persist > 0) {
        err = cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, static_cast<size_t>(clamped_persist));
        if (err != cudaSuccess) return static_cast<int>(err);
    }

    uint64_t clamped_bytes = bytes;
    if (max_window > 0 && clamped_bytes > static_cast<uint64_t>(max_window)) {
        clamped_bytes = static_cast<uint64_t>(max_window);
    }
    float hr = hit_ratio < 0.0f ? 0.0f : (hit_ratio > 1.0f ? 1.0f : hit_ratio);

    cudaStreamAttrValue attr = {};
    attr.accessPolicyWindow.base_ptr = const_cast<void*>(ptr);
    attr.accessPolicyWindow.num_bytes = static_cast<size_t>(clamped_bytes);
    attr.accessPolicyWindow.hitRatio = hr;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
    err = cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
    return static_cast<int>(err);
}

int sm120_reset_l2_window(void* cuda_stream) {
    cudaStreamAttrValue attr = {};
    attr.accessPolicyWindow.num_bytes = 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
    return static_cast<int>(cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr));
}

int sm120_probe_caps(
    int dev_ordinal,
    int* out_sm_count,
    uint64_t* out_l2_bytes,
    uint64_t* out_max_persist_l2,
    int* out_green_ctx_ok
) {
    int sm = 0, l2 = 0, persist = 0, green_ok = 0;
    cudaError_t err = cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev_ordinal);
    if (err != cudaSuccess) return static_cast<int>(err);
    cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev_ordinal);
    cudaDeviceGetAttribute(&persist, cudaDevAttrMaxPersistingL2CacheSize, dev_ordinal);

    void* libcuda = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (libcuda) {
        void* fn_get = dlsym(libcuda, "cuDeviceGetDevResource");
        void* fn_split = dlsym(libcuda, "cuDevSmResourceSplitByCount");
        if (fn_get && fn_split) {
            green_ok = 1;
        }
        dlclose(libcuda);
    }

    if (out_sm_count) *out_sm_count = sm;
    if (out_l2_bytes) *out_l2_bytes = l2 > 0 ? static_cast<uint64_t>(l2) : 0ULL;
    if (out_max_persist_l2) *out_max_persist_l2 = persist > 0 ? static_cast<uint64_t>(persist) : 0ULL;
    if (out_green_ctx_ok) *out_green_ctx_ok = green_ok;
    return 0;
}

}  // extern "C"
