// include/aether/models/qwen4exp/kernels/kv_cal.hpp - optional per-head Q/K channel scaling (KVC1).
// Optional pack section `kv_scales` stores per-QSA-layer per-KV-head channel scaling vectors:
//   Header (16 B): magic "KVC1" (0x3143564B), uint32 n_qsa, uint32 n_head_kv, uint32 head_dim.
//   Payload: float k_inv[n_qsa * n_head_kv * head_dim], float k_scale[n_qsa * n_head_kv * head_dim].
// Applied post-RoPE to K (K *= k_inv before KV storage) and Q (Q *= k_scale before attention).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace aether::kernels {

/// Load per-head Q/K channel scales from a pack's `kv_scales` section onto the current CUDA device.
bool kv_cal_load(const uint8_t* data, size_t bytes, int expected_qsa, int expected_kv_heads, int expected_head_dim,
                 std::string& err);

/// Device pointer to k_inv[n_head_kv * head_dim] for QSA layer ordinal `qsa_idx`, or nullptr when absent.
const float* kv_cal_k_inv(int qsa_idx);
/// Device pointer to k_scale[n_head_kv * head_dim] for QSA layer ordinal `qsa_idx`, or nullptr when absent.
const float* kv_cal_k_scale(int qsa_idx);
/// Whether per-head Q/K channel scales are loaded on the current device.
bool kv_cal_loaded();

/// Scale K in-place: K[t, h_kv, d] *= k_inv[h_kv, d].
void kv_cal_scale_k(float* K, const float* k_inv, int64_t T, int n_head_kv, int head_dim, void* stream);
void kv_cal_scale_k_bf16(uint16_t* K, const float* k_inv, int64_t T, int n_head_kv, int head_dim, void* stream);

/// Scale Q in-place: Q[t, h_q, d] *= k_scale[h_q / (n_head / n_head_kv), d].
void kv_cal_scale_q(float* Q, const float* k_scale, int64_t T, int n_head, int n_head_kv, int head_dim, void* stream);
void kv_cal_scale_q_bf16(uint16_t* Q, const float* k_scale, int64_t T, int n_head, int n_head_kv, int head_dim, void* stream);

}  // namespace aether::kernels
