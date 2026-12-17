// src/models/qwen4exp/kernels/kv_cal.cu - optional per-head Q/K channel scaling (KVC1).
#include "aether/models/qwen4exp/kernels/kv_cal.hpp"
#include "aether/log.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstring>

namespace aether::kernels {
namespace {

constexpr uint32_t kKvCalMagic = 0x3143564Bu;  // "KVC1"

struct DevKvCal {
    float* k_inv = nullptr;
    float* k_scale = nullptr;
    int n_qsa = 0;
    int stride = 0;  // n_head_kv * head_dim
};

DevKvCal g_dev[64];

int cur_dev() {
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= 64) {
        (void) cudaGetLastError();
        return 0;
    }
    return d;
}

__global__ void scale_k_f32_kernel(float* __restrict__ K, const float* __restrict__ k_inv, int64_t total, int stride) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) K[i] *= k_inv[i % stride];
}

__global__ void scale_k_bf16_kernel(uint16_t* __restrict__ K, const float* __restrict__ k_inv, int64_t total, int stride) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        const __nv_bfloat16 b = __ushort_as_bfloat16(K[i]);
        K[i] = __bfloat16_as_ushort(__float2bfloat16_rn(__bfloat162float(b) * k_inv[i % stride]));
    }
}

__global__ void scale_q_f32_kernel(float* __restrict__ Q, const float* __restrict__ k_scale, int64_t total,
                                   int n_head, int gqa, int head_dim) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        const int d = (int) (i % head_dim);
        const int h_q = (int) ((i / head_dim) % n_head);
        const int h_kv = h_q / gqa;
        Q[i] *= k_scale[h_kv * head_dim + d];
    }
}

__global__ void scale_q_bf16_kernel(uint16_t* __restrict__ Q, const float* __restrict__ k_scale, int64_t total,
                                    int n_head, int gqa, int head_dim) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        const int d = (int) (i % head_dim);
        const int h_q = (int) ((i / head_dim) % n_head);
        const int h_kv = h_q / gqa;
        const __nv_bfloat16 b = __ushort_as_bfloat16(Q[i]);
        Q[i] = __bfloat16_as_ushort(__float2bfloat16_rn(__bfloat162float(b) * k_scale[h_kv * head_dim + d]));
    }
}

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        aether::log::error("aether", "kv_cal %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace

bool kv_cal_load(const uint8_t* data, size_t bytes, int expected_qsa, int expected_kv_heads, int expected_head_dim,
                 std::string& err) {
    if (data == nullptr || bytes < 16) {
        err = "kv_scales section is truncated";
        return false;
    }
    uint32_t hdr[4];
    std::memcpy(hdr, data, 16);
    if (hdr[0] != kKvCalMagic) {
        err = "kv_scales section has invalid magic";
        return false;
    }
    const int n_qsa = (int) hdr[1], n_kv = (int) hdr[2], hd = (int) hdr[3];
    if (n_qsa != expected_qsa || n_kv != expected_kv_heads || hd != expected_head_dim) {
        err = "kv_scales shape mismatch (" + std::to_string(n_qsa) + "x" + std::to_string(n_kv) + "x" +
              std::to_string(hd) + " vs expected " + std::to_string(expected_qsa) + "x" +
              std::to_string(expected_kv_heads) + "x" + std::to_string(expected_head_dim) + ")";
        return false;
    }
    const size_t half_floats = (size_t) n_qsa * (size_t) n_kv * (size_t) hd;
    const size_t need = 16 + 2 * half_floats * sizeof(float);
    if (bytes < need) {
        err = "kv_scales section too small (" + std::to_string(bytes) + " < " + std::to_string(need) + ")";
        return false;
    }
    const int dev = cur_dev();
    DevKvCal& slot = g_dev[dev];
    if (slot.k_inv != nullptr) { cudaFree(slot.k_inv); slot.k_inv = nullptr; }
    if (slot.k_scale != nullptr) { cudaFree(slot.k_scale); slot.k_scale = nullptr; }
    if (cudaMalloc((void**) &slot.k_inv, half_floats * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**) &slot.k_scale, half_floats * sizeof(float)) != cudaSuccess ||
        cudaMemcpy(slot.k_inv, data + 16, half_floats * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(slot.k_scale, data + 16 + half_floats * sizeof(float), half_floats * sizeof(float),
                   cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "kv_scales CUDA upload failed";
        if (slot.k_inv) { cudaFree(slot.k_inv); slot.k_inv = nullptr; }
        if (slot.k_scale) { cudaFree(slot.k_scale); slot.k_scale = nullptr; }
        return false;
    }
    slot.n_qsa = n_qsa;
    slot.stride = n_kv * hd;
    return true;
}

const float* kv_cal_k_inv(int qsa_idx) {
    const DevKvCal& s = g_dev[cur_dev()];
    if (s.k_inv == nullptr || qsa_idx < 0 || qsa_idx >= s.n_qsa) return nullptr;
    return s.k_inv + (size_t) qsa_idx * (size_t) s.stride;
}

const float* kv_cal_k_scale(int qsa_idx) {
    const DevKvCal& s = g_dev[cur_dev()];
    if (s.k_scale == nullptr || qsa_idx < 0 || qsa_idx >= s.n_qsa) return nullptr;
    return s.k_scale + (size_t) qsa_idx * (size_t) s.stride;
}

bool kv_cal_loaded() { return g_dev[cur_dev()].k_inv != nullptr; }

void kv_cal_scale_k(float* K, const float* k_inv, int64_t T, int n_head_kv, int head_dim, void* stream) {
    if (T <= 0 || k_inv == nullptr) return;
    const int stride = n_head_kv * head_dim;
    const int64_t total = T * (int64_t) stride;
    scale_k_f32_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, (cudaStream_t) stream>>>(K, k_inv, total, stride);
    ck("scale_k_f32");
}

void kv_cal_scale_k_bf16(uint16_t* K, const float* k_inv, int64_t T, int n_head_kv, int head_dim, void* stream) {
    if (T <= 0 || k_inv == nullptr) return;
    const int stride = n_head_kv * head_dim;
    const int64_t total = T * (int64_t) stride;
    scale_k_bf16_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, (cudaStream_t) stream>>>(K, k_inv, total, stride);
    ck("scale_k_bf16");
}

void kv_cal_scale_q(float* Q, const float* k_scale, int64_t T, int n_head, int n_head_kv, int head_dim, void* stream) {
    if (T <= 0 || k_scale == nullptr || n_head_kv <= 0) return;
    const int gqa = n_head / n_head_kv;
    const int64_t total = T * (int64_t) n_head * (int64_t) head_dim;
    scale_q_f32_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        Q, k_scale, total, n_head, gqa, head_dim);
    ck("scale_q_f32");
}

void kv_cal_scale_q_bf16(uint16_t* Q, const float* k_scale, int64_t T, int n_head, int n_head_kv, int head_dim,
                         void* stream) {
    if (T <= 0 || k_scale == nullptr || n_head_kv <= 0) return;
    const int gqa = n_head / n_head_kv;
    const int64_t total = T * (int64_t) n_head * (int64_t) head_dim;
    scale_q_bf16_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        Q, k_scale, total, n_head, gqa, head_dim);
    ck("scale_q_bf16");
}

}  // namespace aether::kernels
