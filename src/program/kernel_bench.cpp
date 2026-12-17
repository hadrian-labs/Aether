// src/program/kernel_bench.cpp - standalone Blackwell sm_120/sm_121 MoE kernel microbenchmark.
// Exercises Aether's production NVFP4, register-fused Block-16 Walsh-Hadamard, MXFP8, and mixed v8
// per-expert sub-plan kernels directly on GPU (zero model file required) with L2 cache flushing.
#include "aether/kernels/moe_ffn.hpp"
#include "aether/kernels/pdl.hpp"
#include "aether/prefill/moe_fp4.hpp"
#include "aether/prefill/moe_mxfp8.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kHidden = 2048;
constexpr int kFf = 512;
constexpr int kExperts = 256;
constexpr int kTopK = 8;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

struct BenchBufs {
    // Weights: 256 experts in NVFP4 and 256 experts in MXFP8
    size_t fp4_blob_bytes = 0;
    size_t fp4_down_off = 0;
    size_t fp4_tail_off = 0;
    size_t mx8_blob_bytes = 0;
    size_t mx8_down_off = 0;

    uint8_t* d_fp4_blobs = nullptr;
    uint8_t* d_mx8_blobs = nullptr;
    uint8_t* d_l2_flush = nullptr;
    size_t l2_flush_bytes = 64ull << 20;  // 64 MiB (> 32 MiB RTX 5060 Ti L2)

    void alloc() {
        fp4_blob_bytes = aether::kernels::moe::blob_bytes(kHidden, kFf);
        fp4_tail_off = aether::kernels::moe::tail_offset(kHidden, kFf);
        fp4_down_off = (size_t) (2 * kFf) * (size_t) (kHidden / 64) * 36;
        mx8_down_off = (size_t) (2 * kFf) * (size_t) (kHidden / 128) * 132;
        mx8_blob_bytes = (size_t) (3 * kFf) * (size_t) (kHidden / 128) * 132;

        ck(cudaMalloc(&d_fp4_blobs, fp4_blob_bytes * kExperts), "malloc fp4_blobs");
        ck(cudaMalloc(&d_mx8_blobs, mx8_blob_bytes * kExperts), "malloc mx8_blobs");
        ck(cudaMalloc(&d_l2_flush, l2_flush_bytes), "malloc l2_flush");

        // Fill with valid finite non-zero FP4 / MXFP8 values (avoiding NaN/Inf/denormals)
        std::vector<uint8_t> one_fp4(fp4_blob_bytes, 0x22);
        // Set UE4M3 scales (first 4 bytes of every 36-byte block) to 0x38 (~1.0)
        for (size_t off = 0; off + 36 <= fp4_tail_off; off += 36) {
            one_fp4[off + 0] = 0x38;
            one_fp4[off + 1] = 0x38;
            one_fp4[off + 2] = 0x38;
            one_fp4[off + 3] = 0x38;
        }
        const float tail[4] = {0.125f, 0.125f, 0.125f, 0.0f};
        std::memcpy(one_fp4.data() + fp4_tail_off, tail, sizeof(tail));
        for (int e = 0; e < kExperts; ++e) {
            ck(cudaMemcpy(d_fp4_blobs + (size_t) e * fp4_blob_bytes, one_fp4.data(), fp4_blob_bytes, cudaMemcpyHostToDevice),
               "memcpy fp4_blob");
        }

        std::vector<uint8_t> one_mx8(mx8_blob_bytes, 0x38);  // 0x38 = 1.0 in E4M3
        for (size_t off = 0; off + 132 <= mx8_blob_bytes; off += 132) {
            // UE8M0 scale = 127 (2^0 = 1.0)
            one_mx8[off + 0] = 125;
            one_mx8[off + 1] = 125;
            one_mx8[off + 2] = 125;
            one_mx8[off + 3] = 125;
        }
        for (int e = 0; e < kExperts; ++e) {
            ck(cudaMemcpy(d_mx8_blobs + (size_t) e * mx8_blob_bytes, one_mx8.data(), mx8_blob_bytes, cudaMemcpyHostToDevice),
               "memcpy mx8_blob");
        }
        ck(cudaMemset(d_l2_flush, 0x5A, l2_flush_bytes), "init l2_flush");
        ck(cudaDeviceSynchronize(), "sync init");
    }

    void flush_l2(cudaStream_t s) const {
        ck(cudaMemsetAsync(d_l2_flush, 0xA5, l2_flush_bytes, s), "l2_flush");
    }

    void free_all() {
        cudaFree(d_fp4_blobs);
        cudaFree(d_mx8_blobs);
        cudaFree(d_l2_flush);
    }
};

struct DecodeSetup {
    int T = 0;
    int pairs = 0;
    int unique_experts = 0;
    int unique_mx8 = 0;
    int unique_fp4 = 0;

    float* d_x = nullptr;
    uint16_t* d_xh = nullptr;
    uint16_t* d_h = nullptr;
    float* d_y = nullptr;

    // Unified plan (for NVFP4, MXFP8, or Mixed v8 input)
    unsigned long long* d_ptr_fp4 = nullptr;
    unsigned long long* d_ptr_mx8 = nullptr;
    unsigned long long* d_ptr_mix = nullptr;
    int32_t* d_start = nullptr;
    int32_t* d_ng = nullptr;
    int32_t* d_dst = nullptr;
    int32_t* d_tok = nullptr;
    int32_t* d_ids = nullptr;
    uint8_t* d_is_mx8 = nullptr;

    // Split sub-plan outputs
    unsigned long long *d_sf_ptr = nullptr, *d_sm_ptr = nullptr;
    int32_t *d_sf_start = nullptr, *d_sm_start = nullptr;
    int32_t *d_sf_cnt = nullptr, *d_sm_cnt = nullptr;
    int32_t *d_sf_dst = nullptr, *d_sm_dst = nullptr;
    int32_t *d_sf_tok = nullptr, *d_sm_tok = nullptr;

    void init(int tokens, const BenchBufs& B, float mx8_frac) {
        T = tokens;
        pairs = T * kTopK;
        std::mt19937 rng(42 + T);

        // Mark top ~mx8_frac experts as MXFP8 (deterministic)
        std::vector<uint8_t> is_mx8(kExperts, 0);
        const int n_mx8_total = (int) std::round(kExperts * mx8_frac);
        for (int e = 0; e < n_mx8_total; ++e) is_mx8[e] = 1;

        // Assign kTopK distinct experts per token
        std::vector<std::vector<int>> exp_pairs(kExperts);
        std::vector<int32_t> h_ids(pairs, 0);
        for (int t = 0; t < T; ++t) {
            std::vector<int> perm(kExperts);
            for (int e = 0; e < kExperts; ++e) perm[e] = e;
            std::shuffle(perm.begin(), perm.end(), rng);
            for (int k = 0; k < kTopK; ++k) {
                const int e = perm[k];
                const int p = t * kTopK + k;
                h_ids[p] = e;
                exp_pairs[e].push_back(p);
            }
        }

        std::vector<unsigned long long> h_ptr_fp4, h_ptr_mx8, h_ptr_mix;
        std::vector<int32_t> h_start, h_dst, h_tok;
        unique_experts = unique_mx8 = unique_fp4 = 0;
        for (int e = 0; e < kExperts; ++e) {
            if (exp_pairs[e].empty()) continue;
            h_start.push_back((int32_t) h_dst.size());
            const unsigned long long pf = (unsigned long long) (B.d_fp4_blobs + (size_t) e * B.fp4_blob_bytes);
            const unsigned long long pm = (unsigned long long) (B.d_mx8_blobs + (size_t) e * B.mx8_blob_bytes);
            h_ptr_fp4.push_back(pf);
            h_ptr_mx8.push_back(pm);
            h_ptr_mix.push_back(is_mx8[e] ? pm : pf);
            ++unique_experts;
            if (is_mx8[e]) ++unique_mx8;
            else ++unique_fp4;
            for (int p : exp_pairs[e]) {
                h_dst.push_back(p);
                h_tok.push_back(p / kTopK);
            }
        }
        h_start.push_back((int32_t) h_dst.size());

        std::vector<float> h_x((size_t) T * kHidden);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        for (float& v : h_x) v = dist(rng);

        ck(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "d_x");
        ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "cp d_x");
        ck(cudaMalloc(&d_xh, (size_t) T * kHidden * sizeof(uint16_t)), "d_xh");
        ck(cudaMalloc(&d_h, (size_t) pairs * kFf * sizeof(uint16_t)), "d_h");
        ck(cudaMalloc(&d_y, (size_t) pairs * kHidden * sizeof(float)), "d_y");

        auto alloc_cp = [](auto** dst, const auto& vec) {
            const size_t nbytes = std::max<size_t>(1, vec.size()) * sizeof(vec[0]);
            ck(cudaMalloc(dst, nbytes), "alloc_cp");
            if (!vec.empty()) ck(cudaMemcpy(*dst, vec.data(), nbytes, cudaMemcpyHostToDevice), "cp");
        };
        alloc_cp(&d_ptr_fp4, h_ptr_fp4);
        alloc_cp(&d_ptr_mx8, h_ptr_mx8);
        alloc_cp(&d_ptr_mix, h_ptr_mix);
        alloc_cp(&d_start, h_start);
        alloc_cp(&d_dst, h_dst);
        alloc_cp(&d_tok, h_tok);
        alloc_cp(&d_ids, h_ids);
        alloc_cp(&d_is_mx8, is_mx8);
        ck(cudaMalloc(&d_ng, sizeof(int32_t)), "d_ng");
        ck(cudaMemcpy(d_ng, &unique_experts, sizeof(int32_t), cudaMemcpyHostToDevice), "cp d_ng");

        ck(cudaMalloc(&d_sf_ptr, (size_t) kExperts * sizeof(unsigned long long)), "sf_ptr");
        ck(cudaMalloc(&d_sm_ptr, (size_t) kExperts * sizeof(unsigned long long)), "sm_ptr");
        ck(cudaMalloc(&d_sf_start, (size_t) (kExperts + 1) * sizeof(int32_t)), "sf_start");
        ck(cudaMalloc(&d_sm_start, (size_t) (kExperts + 1) * sizeof(int32_t)), "sm_start");
        ck(cudaMalloc(&d_sf_cnt, sizeof(int32_t)), "sf_cnt");
        ck(cudaMalloc(&d_sm_cnt, sizeof(int32_t)), "sm_cnt");
        ck(cudaMalloc(&d_sf_dst, (size_t) pairs * sizeof(int32_t)), "sf_dst");
        ck(cudaMalloc(&d_sm_dst, (size_t) pairs * sizeof(int32_t)), "sm_dst");
        ck(cudaMalloc(&d_sf_tok, (size_t) pairs * sizeof(int32_t)), "sf_tok");
        ck(cudaMalloc(&d_sm_tok, (size_t) pairs * sizeof(int32_t)), "sm_tok");
    }

    void free_all() {
        cudaFree(d_x); cudaFree(d_xh); cudaFree(d_h); cudaFree(d_y);
        cudaFree(d_ptr_fp4); cudaFree(d_ptr_mx8); cudaFree(d_ptr_mix);
        cudaFree(d_start); cudaFree(d_ng); cudaFree(d_dst); cudaFree(d_tok);
        cudaFree(d_ids); cudaFree(d_is_mx8);
        cudaFree(d_sf_ptr); cudaFree(d_sm_ptr); cudaFree(d_sf_start); cudaFree(d_sm_start);
        cudaFree(d_sf_cnt); cudaFree(d_sm_cnt); cudaFree(d_sf_dst); cudaFree(d_sm_dst);
        cudaFree(d_sf_tok); cudaFree(d_sm_tok);
    }
};

struct PrefillSetup {
    int T = 0;
    int pairs = 0;
    int n_mx8 = 0;
    int n_fp4 = 0;

    float* d_x = nullptr;
    void* d_a4x = nullptr;
    float* d_gsx = nullptr;
    uint16_t* d_h_bf16 = nullptr;
    void* d_a4h = nullptr;
    float* d_gsh = nullptr;
    float* d_dm = nullptr;
    uint16_t* d_dm16 = nullptr;

    void* d_mx8_act_x = nullptr;
    float* d_mx8_h = nullptr;
    void* d_mx8_act_h = nullptr;

    int32_t* d_bounds = nullptr;
    int32_t* d_ids = nullptr;
    int32_t* d_tile_off = nullptr;
    int32_t* d_blk_off = nullptr;
    int32_t* d_blk_gate = nullptr;
    int32_t* d_mx8_blk_off = nullptr;

    // Mixed v8 split bounds (first n_fp4 experts NVFP4, remaining n_mx8 experts MXFP8)
    int32_t* d_mx8_sub_bounds = nullptr;
    int32_t* d_mx8_sub_blk_off = nullptr;
    int32_t mx8_sub_pairs = 0;

    void init(int tokens, const BenchBufs& B, float mx8_frac, cudaStream_t s) {
        T = tokens;
        pairs = T * kTopK;
        n_mx8 = (int) std::round(kExperts * mx8_frac);
        n_fp4 = kExperts - n_mx8;

        std::mt19937 rng(1000 + T);
        std::vector<std::vector<int32_t>> by_exp(kExperts);
        for (int t = 0; t < T; ++t) {
            std::vector<int> perm(kExperts);
            for (int e = 0; e < kExperts; ++e) perm[e] = e;
            std::shuffle(perm.begin(), perm.end(), rng);
            for (int k = 0; k < kTopK; ++k) by_exp[perm[k]].push_back(t);
        }

        std::vector<int32_t> h_bounds(kExperts + 1, 0);
        std::vector<int32_t> h_ids;
        h_ids.reserve(pairs);
        for (int e = 0; e < kExperts; ++e) {
            h_bounds[e] = (int32_t) h_ids.size();
            for (int32_t t : by_exp[e]) h_ids.push_back(t);
        }
        h_bounds[kExperts] = (int32_t) h_ids.size();

        std::vector<int32_t> h_mx8_sub_bounds(n_mx8 + 1, 0);
        const int32_t base_off = h_bounds[n_fp4];
        for (int j = 0; j <= n_mx8; ++j) h_mx8_sub_bounds[j] = h_bounds[n_fp4 + j] - base_off;
        mx8_sub_pairs = h_mx8_sub_bounds[n_mx8];

        std::vector<float> h_x((size_t) T * kHidden);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        for (float& v : h_x) v = dist(rng);

        ck(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "pf d_x");
        ck(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "cp pf d_x");

        const size_t tok_b = aether::prefill::fp4::token_bytes(T, kHidden);
        const size_t h_a4_b = aether::prefill::fp4::a4_bytes(pairs, kFf, kExperts);
        const size_t h_gs_n = aether::prefill::fp4::scale_count(pairs, kExperts);
        ck(cudaMalloc(&d_a4x, tok_b), "d_a4x");
        ck(cudaMalloc(&d_gsx, (size_t) T * sizeof(float)), "d_gsx");
        ck(cudaMalloc(&d_h_bf16, (size_t) pairs * kFf * sizeof(uint16_t)), "d_h_bf16");
        ck(cudaMalloc(&d_a4h, h_a4_b), "d_a4h");
        ck(cudaMalloc(&d_gsh, h_gs_n * sizeof(float)), "d_gsh");
        ck(cudaMalloc(&d_dm, (size_t) pairs * kHidden * sizeof(float)), "d_dm");
        ck(cudaMalloc(&d_dm16, (size_t) pairs * kHidden * sizeof(uint16_t)), "d_dm16");

        ck(cudaMalloc(&d_mx8_act_x, aether::prefill::mxfp8::act_bytes(T, kHidden)), "mx8_act_x");
        ck(cudaMalloc(&d_mx8_h, (size_t) pairs * kFf * sizeof(float)), "mx8_h");
        ck(cudaMalloc(&d_mx8_act_h, aether::prefill::mxfp8::act_bytes(pairs, kFf)), "mx8_act_h");

        ck(cudaMalloc(&d_bounds, h_bounds.size() * sizeof(int32_t)), "d_bounds");
        ck(cudaMemcpy(d_bounds, h_bounds.data(), h_bounds.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "cp bounds");
        ck(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)), "d_ids");
        ck(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "cp ids");
        ck(cudaMalloc(&d_tile_off, (kExperts + 1) * sizeof(int32_t)), "tile_off");
        ck(cudaMalloc(&d_blk_off, (kExperts + 1) * sizeof(int32_t)), "blk_off");
        ck(cudaMalloc(&d_blk_gate, (kExperts + 1) * sizeof(int32_t)), "blk_gate");
        ck(cudaMalloc(&d_mx8_blk_off, (kExperts + 1) * sizeof(int32_t)), "mx8_blk_off");

        ck(cudaMalloc(&d_mx8_sub_bounds, h_mx8_sub_bounds.size() * sizeof(int32_t)), "sub_bounds");
        ck(cudaMemcpy(d_mx8_sub_bounds, h_mx8_sub_bounds.data(), h_mx8_sub_bounds.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "cp sub_bounds");
        ck(cudaMalloc(&d_mx8_sub_blk_off, (n_mx8 + 1) * sizeof(int32_t)), "sub_blk_off");

        aether::prefill::fp4::plan_blocks(d_bounds, kExperts, d_tile_off, d_blk_off, s, d_blk_gate);
        aether::prefill::mxfp8::plan_blocks(d_bounds, kExperts, d_mx8_blk_off, s);
        aether::prefill::mxfp8::plan_blocks(d_mx8_sub_bounds, n_mx8, d_mx8_sub_blk_off, s);
        ck(cudaStreamSynchronize(s), "sync prefill plan");
    }

    void run_fp4_range(const BenchBufs& B, int e0, int count, bool had16, cudaStream_t s) const {
        for (int off = 0; off < count; off += aether::prefill::fp4::kMaxBatch) {
            const int n = std::min(aether::prefill::fp4::kMaxBatch, count - off);
            aether::prefill::fp4::Batch b{};
            b.n = n;
            for (int j = 0; j < n; ++j) b.blob[j] = B.d_fp4_blobs + (size_t) (e0 + off + j) * B.fp4_blob_bytes;
            b.bounds = d_bounds + (e0 + off);
            b.tile_off = d_tile_off + (e0 + off);
            b.blk_off = d_blk_off + (e0 + off);
            b.blk_gate = d_blk_gate + (e0 + off);
            b.ids = d_ids;
            b.a4x = d_a4x;
            b.gsx = d_gsx;
            b.tokens = T;
            b.total_rows = pairs;
            b.down_off = B.fp4_down_off;
            b.tail_off = B.fp4_tail_off;
            b.h_bf16 = d_h_bf16;
            b.a4h = d_a4h;
            b.gsh = d_gsh;
            b.dm = d_dm;
            b.dm16 = d_dm16;
            b.n_embd = kHidden;
            b.ff = kFf;
            b.had16 = had16;
            aether::prefill::fp4::run_batch(b, s);
        }
    }

    void run_mx8_all(const BenchBufs& B, cudaStream_t s) const {
        aether::prefill::mxfp8::quantize_tokens(d_x, T, kHidden, kHidden, d_mx8_act_x, s);
        aether::prefill::mxfp8::Product gu{};
        gu.base = B.d_mx8_blobs;
        gu.stride = B.mx8_blob_bytes;
        gu.w_off = 0;
        gu.w_rows = 2 * kFf;
        gu.w_cols = kHidden;
        gu.n = kExperts;
        gu.act = d_mx8_act_x;
        gu.act_rows = T;
        gu.bounds = d_bounds;
        gu.blk_off = d_mx8_blk_off;
        gu.blocks = aether::prefill::mxfp8::max_blocks(pairs, kExperts);
        gu.ids = d_ids;
        gu.dst = d_mx8_h;
        gu.ld_dst = kFf;
        gu.swiglu = true;
        aether::prefill::mxfp8::run(gu, s);

        aether::prefill::mxfp8::quantize_tokens(d_mx8_h, pairs, kFf, kFf, d_mx8_act_h, s);
        aether::prefill::mxfp8::Product dn{};
        dn.base = B.d_mx8_blobs;
        dn.stride = B.mx8_blob_bytes;
        dn.w_off = B.mx8_down_off;
        dn.w_rows = kHidden;
        dn.w_cols = kFf;
        dn.n = kExperts;
        dn.act = d_mx8_act_h;
        dn.act_rows = pairs;
        dn.bounds = d_bounds;
        dn.blk_off = d_mx8_blk_off;
        dn.blocks = aether::prefill::mxfp8::max_blocks(pairs, kExperts);
        dn.dst = d_dm;
        dn.ld_dst = kHidden;
        aether::prefill::mxfp8::run(dn, s);
    }

    void run_v8_mixed(const BenchBufs& B, cudaStream_t s) const {
        // NVFP4 + Hadamard-16 for [0, n_fp4), MXFP8 for [n_fp4, kExperts)
        aether::prefill::fp4::quantize_tokens(d_x, T, kHidden, kHidden, d_a4x, d_gsx, s, false, true);
        run_fp4_range(B, 0, n_fp4, true, s);

        aether::prefill::mxfp8::quantize_tokens(d_x, T, kHidden, kHidden, d_mx8_act_x, s);
        aether::prefill::mxfp8::Product gu{};
        gu.base = B.d_mx8_blobs + (size_t) n_fp4 * B.mx8_blob_bytes;
        gu.stride = B.mx8_blob_bytes;
        gu.w_off = 0;
        gu.w_rows = 2 * kFf;
        gu.w_cols = kHidden;
        gu.n = n_mx8;
        gu.act = d_mx8_act_x;
        gu.act_rows = T;
        gu.bounds = d_mx8_sub_bounds;
        gu.blk_off = d_mx8_sub_blk_off;
        gu.blocks = aether::prefill::mxfp8::max_blocks(mx8_sub_pairs, n_mx8);
        gu.ids = d_ids + (pairs - mx8_sub_pairs);
        gu.dst = d_mx8_h;
        gu.ld_dst = kFf;
        gu.swiglu = true;
        aether::prefill::mxfp8::run(gu, s);

        aether::prefill::mxfp8::quantize_tokens(d_mx8_h, mx8_sub_pairs, kFf, kFf, d_mx8_act_h, s);
        aether::prefill::mxfp8::Product dn{};
        dn.base = B.d_mx8_blobs + (size_t) n_fp4 * B.mx8_blob_bytes;
        dn.stride = B.mx8_blob_bytes;
        dn.w_off = B.mx8_down_off;
        dn.w_rows = kHidden;
        dn.w_cols = kFf;
        dn.n = n_mx8;
        dn.act = d_mx8_act_h;
        dn.act_rows = mx8_sub_pairs;
        dn.bounds = d_mx8_sub_bounds;
        dn.blk_off = d_mx8_sub_blk_off;
        dn.blocks = aether::prefill::mxfp8::max_blocks(mx8_sub_pairs, n_mx8);
        dn.dst = d_dm + (size_t) (pairs - mx8_sub_pairs) * kHidden;
        dn.ld_dst = kHidden;
        aether::prefill::mxfp8::run(dn, s);
    }

    void free_all() {
        cudaFree(d_x); cudaFree(d_a4x); cudaFree(d_gsx); cudaFree(d_h_bf16);
        cudaFree(d_a4h); cudaFree(d_gsh); cudaFree(d_dm); cudaFree(d_dm16);
        cudaFree(d_mx8_act_x); cudaFree(d_mx8_h); cudaFree(d_mx8_act_h);
        cudaFree(d_bounds); cudaFree(d_ids); cudaFree(d_tile_off); cudaFree(d_blk_off);
        cudaFree(d_blk_gate); cudaFree(d_mx8_blk_off);
        cudaFree(d_mx8_sub_bounds); cudaFree(d_mx8_sub_blk_off);
    }
};

template <class Fn>
double time_us(cudaStream_t s, const BenchBufs& B, bool flush_l2, int warmup, int iters, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) {
        if (flush_l2) B.flush_l2(s);
        fn();
    }
    ck(cudaStreamSynchronize(s), "warmup sync");
    cudaEvent_t t0, t1;
    ck(cudaEventCreate(&t0), "ev0");
    ck(cudaEventCreate(&t1), "ev1");
    std::vector<double> samples;
    samples.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        if (flush_l2) B.flush_l2(s);
        ck(cudaEventRecord(t0, s), "rec0");
        fn();
        ck(cudaEventRecord(t1, s), "rec1");
        ck(cudaEventSynchronize(t1), "sync1");
        float ms = 0.0f;
        ck(cudaEventElapsedTime(&ms, t0, t1), "elapsed");
        samples.push_back((double) ms * 1000.0);
    }
    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    return median(samples);
}

// Exact IEEE-754 binary16 <-> float32 conversion (round-to-nearest-even) for CPU verification.
float f16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1fu;
    uint32_t m = h & 0x03ffu;
    uint32_t out = 0;
    if (e == 0) {
        if (m == 0) {
            out = s;
        } else {
            e = 1;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03ffu;
            out = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        out = s | 0x7f800000u | (m << 13);
    } else {
        out = s | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

uint16_t f32_to_f16_rn(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint16_t s = (uint16_t) ((u >> 16) & 0x8000u);
    const uint32_t exp = (u >> 23) & 0xffu;
    uint32_t mant = u & 0x007fffffu;
    if (exp == 255u) return (uint16_t) (s | 0x7c00u | (mant ? 0x0200u : 0u));
    const int e = (int) exp - 127 + 15;
    if (e >= 31) return (uint16_t) (s | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return s;
        mant |= 0x00800000u;
        const int shift = 14 - e;
        const uint32_t half_bit = 1u << (shift - 1);
        const uint32_t mask = (1u << shift) - 1u;
        uint32_t r = mant >> shift;
        const uint32_t rem = mant & mask;
        if (rem > half_bit || (rem == half_bit && (r & 1u))) ++r;
        return (uint16_t) (s | r);
    }
    const uint32_t rem = mant & 0x1fffu;
    uint32_t r = mant >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) {
        ++r;
        if (r == 0x0400u) return (uint16_t) (s | ((uint16_t) (e + 1) << 10));
    }
    return (uint16_t) (s | ((uint16_t) e << 10) | (uint16_t) r);
}

void fwht16_cpu(float (&v)[16]) {
    for (int step = 1; step < 16; step <<= 1) {
        for (int i = 0; i < 16; i += 2 * step) {
            for (int j = 0; j < step; ++j) {
                const float a = v[i + j], b = v[i + j + step];
                v[i + j] = a + b;
                v[i + j + step] = a - b;
            }
        }
    }
    for (int i = 0; i < 16; ++i) v[i] *= 0.25f;
}

bool run_verify(const BenchBufs& B, float mx8_frac, cudaStream_t stream) {
    bool all_ok = true;
    // 1. Verify warp-parallel split_tile_plan against CPU reference across T=1,4,8,12,64
    const int test_ts[] = {1, 4, 8, 12, 64};
    for (int T : test_ts) {
        DecodeSetup D;
        D.init(T, B, mx8_frac);
        aether::kernels::moe::TilePlan pmix{D.d_ptr_mix, D.d_start, D.d_ng, D.d_dst, D.d_tok, D.pairs};
        aether::kernels::moe::SplitPlanOut sf{D.d_sf_ptr, D.d_sf_start, D.d_sf_cnt, D.d_sf_dst, D.d_sf_tok};
        aether::kernels::moe::SplitPlanOut sm{D.d_sm_ptr, D.d_sm_start, D.d_sm_cnt, D.d_sm_dst, D.d_sm_tok};
        aether::kernels::moe::split_tile_plan(pmix, D.d_ids, D.d_is_mx8, kExperts, sf, sm, stream);
        ck(cudaStreamSynchronize(stream), "verify split sync");

        // Pull inputs to CPU & compute exact serial reference
        std::vector<unsigned long long> in_ptr(D.unique_experts);
        std::vector<int32_t> in_start(D.unique_experts + 1), in_dst(D.pairs), in_tok(D.pairs), ids(D.pairs);
        std::vector<uint8_t> is_mx8(kExperts);
        ck(cudaMemcpy(in_ptr.data(), D.d_ptr_mix, in_ptr.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost), "cp ptr");
        ck(cudaMemcpy(in_start.data(), D.d_start, in_start.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "cp start");
        ck(cudaMemcpy(in_dst.data(), D.d_dst, in_dst.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "cp dst");
        ck(cudaMemcpy(in_tok.data(), D.d_tok, in_tok.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "cp tok");
        ck(cudaMemcpy(ids.data(), D.d_ids, ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "cp ids");
        ck(cudaMemcpy(is_mx8.data(), D.d_is_mx8, is_mx8.size(), cudaMemcpyDeviceToHost), "cp mx8");

        std::vector<unsigned long long> ref_fp4_ptr, ref_mx8_ptr;
        std::vector<int32_t> ref_fp4_start, ref_mx8_start, ref_fp4_dst, ref_mx8_dst, ref_fp4_tok, ref_mx8_tok;
        for (int g = 0; g < D.unique_experts; ++g) {
            const int i0 = in_start[g], i1 = in_start[g + 1];
            if (i1 <= i0) continue;
            const int eid = ids[in_dst[i0]];
            const bool is_m = (eid >= 0 && eid < kExperts && is_mx8[eid] != 0);
            if (is_m) {
                ref_mx8_ptr.push_back(in_ptr[g]);
                ref_mx8_start.push_back((int32_t) ref_mx8_dst.size());
                for (int i = i0; i < i1; ++i) { ref_mx8_dst.push_back(in_dst[i]); ref_mx8_tok.push_back(in_tok[i]); }
            } else {
                ref_fp4_ptr.push_back(in_ptr[g]);
                ref_fp4_start.push_back((int32_t) ref_fp4_dst.size());
                for (int i = i0; i < i1; ++i) { ref_fp4_dst.push_back(in_dst[i]); ref_fp4_tok.push_back(in_tok[i]); }
            }
        }
        ref_fp4_start.push_back((int32_t) ref_fp4_dst.size());
        ref_mx8_start.push_back((int32_t) ref_mx8_dst.size());

        auto check_side = [&](const char* tag, const aether::kernels::moe::SplitPlanOut& out,
                              const std::vector<unsigned long long>& rptr, const std::vector<int32_t>& rstart,
                              const std::vector<int32_t>& rdst, const std::vector<int32_t>& rtok) {
            int32_t cnt = -1;
            ck(cudaMemcpy(&cnt, out.counts, sizeof(int32_t), cudaMemcpyDeviceToHost), "cp cnt");
            if (cnt != (int32_t) rptr.size()) {
                std::printf("FAIL split T=%d %s count: got %d expected %zu\n", T, tag, cnt, rptr.size());
                all_ok = false;
                return;
            }
            std::vector<unsigned long long> gptr(cnt);
            std::vector<int32_t> gstart(cnt + 1), gdst(rdst.size()), gtok(rtok.size());
            if (cnt > 0) ck(cudaMemcpy(gptr.data(), out.ptr, cnt * sizeof(unsigned long long), cudaMemcpyDeviceToHost), "gptr");
            ck(cudaMemcpy(gstart.data(), out.start, (cnt + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost), "gstart");
            if (!rdst.empty()) {
                ck(cudaMemcpy(gdst.data(), out.dst, rdst.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "gdst");
                ck(cudaMemcpy(gtok.data(), out.tok, rtok.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "gtok");
            }
            if (gptr != rptr || gstart != rstart || gdst != rdst || gtok != rtok) {
                std::printf("FAIL split T=%d %s payload mismatch!\n", T, tag);
                all_ok = false;
            }
        };
        check_side("fp4", sf, ref_fp4_ptr, ref_fp4_start, ref_fp4_dst, ref_fp4_tok);
        check_side("mx8", sm, ref_mx8_ptr, ref_mx8_start, ref_mx8_dst, ref_mx8_tok);
        D.free_all();
    }

    // 2. Verify fused down_tma<Down, HAD=true> bit-exactness against CPU H_16/4 + down_tma<Down, HAD=false>
    for (int T : {1, 4, 8, 12}) {
        DecodeSetup D;
        D.init(T, B, mx8_frac);
        aether::kernels::moe::Experts e_fp4{B.d_fp4_blobs, B.fp4_blob_bytes, kExperts, kHidden, kFf, 40, 0};
        aether::kernels::moe::Experts e_had{B.d_fp4_blobs, B.fp4_blob_bytes, kExperts, kHidden, kFf, 40, 16};
        aether::kernels::moe::TilePlan pf{D.d_ptr_fp4, D.d_start, D.d_ng, D.d_dst, D.d_tok, D.pairs};

        aether::kernels::moe::gate_up_tile(e_had, pf, D.d_x, D.T, D.d_xh, D.d_h, stream);
        aether::kernels::moe::down_tile(e_had, pf, D.d_h, D.d_y, stream);
        ck(cudaStreamSynchronize(stream), "verify fused down sync");

        const size_t n_y = (size_t) D.pairs * kHidden;
        std::vector<uint32_t> y_fused(n_y), y_ref(n_y);
        ck(cudaMemcpy(y_fused.data(), D.d_y, n_y * sizeof(uint32_t), cudaMemcpyDeviceToHost), "cp y_fused");

        // Transform H on CPU identically to h_pair_had16_kernel, upload, run down_tile(HAD=false)
        std::vector<uint16_t> h_buf((size_t) D.pairs * kFf);
        ck(cudaMemcpy(h_buf.data(), D.d_h, h_buf.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "cp h");
        const size_t n_groups = (size_t) D.pairs * (kFf / 16);
        for (size_t g = 0; g < n_groups; ++g) {
            uint16_t* p = h_buf.data() + g * 16;
            float v[16];
            for (int j = 0; j < 8; ++j) {
                v[j] = f16_to_f32(p[2 * j]);
                v[j + 8] = f16_to_f32(p[2 * j + 1]);
            }
            fwht16_cpu(v);
            for (int j = 0; j < 8; ++j) {
                p[2 * j] = f32_to_f16_rn(v[j]);
                p[2 * j + 1] = f32_to_f16_rn(v[j + 8]);
            }
        }
        ck(cudaMemcpy(D.d_h, h_buf.data(), h_buf.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "cp h_ref");
        ck(cudaMemset(D.d_y, 0, n_y * sizeof(uint32_t)), "zero y");
        aether::kernels::moe::down_tile(e_fp4, pf, D.d_h, D.d_y, stream);
        ck(cudaStreamSynchronize(stream), "verify ref down sync");
        ck(cudaMemcpy(y_ref.data(), D.d_y, n_y * sizeof(uint32_t), cudaMemcpyDeviceToHost), "cp y_ref");

        size_t bit_mismatches = 0;
        float max_diff = 0.0f;
        for (size_t i = 0; i < n_y; ++i) {
            if (y_fused[i] != y_ref[i]) {
                ++bit_mismatches;
                float a = 0.0f, b = 0.0f;
                std::memcpy(&a, &y_fused[i], 4);
                std::memcpy(&b, &y_ref[i], 4);
                max_diff = std::max(max_diff, std::fabs(a - b));
            }
        }
        if (bit_mismatches > 0) {
            std::printf("FAIL fused down_tma T=%d: %zu / %zu bit mismatches (max_diff=%.3e)\n",
                        T, bit_mismatches, n_y, max_diff);
            all_ok = false;
        }
        D.free_all();
    }
    if (all_ok) {
        std::printf("VERIFY PASS: split_tile_plan (T=1,4,8,12,64) and fused down_tma<HAD=true> (T=1,4,8,12) are 100%% bit-exact!\n");
    }
    return all_ok;
}

}  // namespace

int main(int argc, char** argv) {
    int gpu = 0;
    int iters = 30;
    int ncu_t = 0;
    float mx8_frac = 0.20f;
    std::string ncu_case;
    bool json_out = false;
    bool verify_only = false;
    bool use_pdl = false;
    bool breakdown = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--gpu") == 0 && i + 1 < argc) gpu = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--T") == 0 && i + 1 < argc) ncu_t = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--mx8-frac") == 0 && i + 1 < argc) mx8_frac = std::strtof(argv[++i], nullptr);
        else if (std::strcmp(argv[i], "--ncu") == 0 && i + 1 < argc) ncu_case = argv[++i];
        else if (std::strcmp(argv[i], "--json") == 0) json_out = true;
        else if (std::strcmp(argv[i], "--verify") == 0) verify_only = true;
        else if (std::strcmp(argv[i], "--pdl") == 0) use_pdl = true;
        else if (std::strcmp(argv[i], "--breakdown") == 0) breakdown = true;
    }

    ck(cudaSetDevice(gpu), "cudaSetDevice");
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, gpu), "cudaGetDeviceProperties");
    int mem_khz = 0;
    ck(cudaDeviceGetAttribute(&mem_khz, cudaDevAttrMemoryClockRate, gpu), "memClock");
    const double peak_bw_gbs = 2.0 * (double) mem_khz * 1e3 * ((double) prop.memoryBusWidth / 8.0) / 1e9;

    cudaStream_t stream = nullptr;
    ck(cudaStreamCreate(&stream), "streamCreate");

    BenchBufs B;
    B.alloc();
    aether::prefill::fp4::warm();

    if (verify_only) {
        const bool ok = run_verify(B, mx8_frac, stream);
        B.free_all();
        cudaStreamDestroy(stream);
        return ok ? 0 : 1;
    }

    if (breakdown) {
        auto time_graph = [&](bool flush_l2, auto fn) -> double {
            cudaGraph_t g = nullptr;
            cudaGraphExec_t ge = nullptr;
            ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "begin cap");
            fn();
            ck(cudaStreamEndCapture(stream, &g), "end cap");
            ck(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0), "inst");
            const double us = time_us(stream, B, flush_l2, 5, iters, [&]() {
                ck(cudaGraphLaunch(ge, stream), "glaunch");
            });
            cudaGraphExecDestroy(ge);
            cudaGraphDestroy(g);
            return us;
        };
        std::printf("=== Mixed v8 Decode Breakdown (Plain vs CUDA Graph + PDL, Cold DRAM) ===\n");
        for (int T : {1, 4, 8, 12}) {
            DecodeSetup D;
            D.init(T, B, mx8_frac);
            aether::kernels::moe::Experts e_had{B.d_fp4_blobs, B.fp4_blob_bytes, kExperts, kHidden, kFf, 40, 16};
            aether::kernels::moe::Experts e_mx8{B.d_mx8_blobs, B.mx8_blob_bytes, kExperts, kHidden, kFf, 46, 0};
            aether::kernels::moe::TilePlan pmix{D.d_ptr_mix, D.d_start, D.d_ng, D.d_dst, D.d_tok, D.pairs};
            aether::kernels::moe::SplitPlanOut sf{D.d_sf_ptr, D.d_sf_start, D.d_sf_cnt, D.d_sf_dst, D.d_sf_tok};
            aether::kernels::moe::SplitPlanOut sm{D.d_sm_ptr, D.d_sm_start, D.d_sm_cnt, D.d_sm_dst, D.d_sm_tok};
            aether::kernels::moe::TilePlan p_sf{D.d_sf_ptr, D.d_sf_start, D.d_sf_cnt, D.d_sf_dst, D.d_sf_tok, D.pairs};
            aether::kernels::moe::TilePlan p_sm{D.d_sm_ptr, D.d_sm_start, D.d_sm_cnt, D.d_sm_dst, D.d_sm_tok, D.pairs};
            aether::kernels::moe::split_tile_plan(pmix, D.d_ids, D.d_is_mx8, kExperts, sf, sm, stream);
            ck(cudaStreamSynchronize(stream), "prep");

            const double us_split_g = time_graph(false, [&]() {
                for (int r = 0; r < 20; ++r)
                    aether::kernels::moe::split_tile_plan(pmix, D.d_ids, D.d_is_mx8, kExperts, sf, sm, stream);
            }) / 20.0;
            const double us_fp4_sub = time_graph(true, [&]() {
                aether::kernels::PdlScope ps(true, true);
                aether::kernels::moe::gate_up_tile(e_had, p_sf, D.d_x, D.T, D.d_xh, D.d_h, stream);
                aether::kernels::moe::down_tile(e_had, p_sf, D.d_h, D.d_y, stream);
            });
            const double us_mx8_sub = time_graph(true, [&]() {
                aether::kernels::PdlScope ps(true, true);
                aether::kernels::moe::gate_up_tile(e_mx8, p_sm, D.d_x, D.T, D.d_xh, D.d_h, stream);
                aether::kernels::moe::down_tile(e_mx8, p_sm, D.d_h, D.d_y, stream);
            });
            const double us_mix_g = time_graph(true, [&]() {
                aether::kernels::PdlScope ps(true, true);
                aether::kernels::moe::split_tile_plan(pmix, D.d_ids, D.d_is_mx8, kExperts, sf, sm, stream);
                aether::kernels::moe::gate_up_tile(e_had, p_sf, D.d_x, D.T, D.d_xh, D.d_h, stream);
                aether::kernels::moe::down_tile(e_had, p_sf, D.d_h, D.d_y, stream);
                aether::kernels::moe::gate_up_tile(e_mx8, p_sm, D.d_x, D.T, D.d_xh, D.d_h, stream);
                aether::kernels::moe::down_tile(e_mx8, p_sm, D.d_h, D.d_y, stream);
            });
            const double act_bytes = (double) T * kHidden * 4.0 + (double) D.pairs * kHidden * 4.0;
            const double b_mix = (double) D.unique_fp4 * (double) B.fp4_blob_bytes +
                                 (double) D.unique_mx8 * (double) B.mx8_blob_bytes + act_bytes;
            const double bw_g = (b_mix / 1e9) / (us_mix_g / 1e6);
            std::printf("T=%-2d (fp4=%2d, mx8=%2d): split_graph=%.2f us | fp4_sub=%.1f us | mx8_sub=%.1f us | full_mix_graph=%.1f us (%.1f GB/s, %.1f%% peak)\n",
                        T, D.unique_fp4, D.unique_mx8, us_split_g, us_fp4_sub, us_mx8_sub, us_mix_g, bw_g, 100.0 * bw_g / peak_bw_gbs);
            D.free_all();
        }
        B.free_all();
        cudaStreamDestroy(stream);
        return 0;
    }

    // Optional single-shot mode for Nsight Compute (ncu)
    if (!ncu_case.empty()) {
        aether::kernels::PdlScope ps(use_pdl);
        if (ncu_case.rfind("decode_", 0) == 0) {
            DecodeSetup D;
            D.init(ncu_t > 0 ? ncu_t : 12, B, mx8_frac);
            aether::kernels::moe::Experts e_fp4{B.d_fp4_blobs, B.fp4_blob_bytes, kExperts, kHidden, kFf, 40, 0};
            aether::kernels::moe::Experts e_had{B.d_fp4_blobs, B.fp4_blob_bytes, kExperts, kHidden, kFf, 40, 16};
            aether::kernels::moe::Experts e_mx8{B.d_mx8_blobs, B.mx8_blob_bytes, kExperts, kHidden, kFf, 46, 0};
            aether::kernels::moe::TilePlan pf{D.d_ptr_fp4, D.d_start, D.d_ng, D.d_dst, D.d_tok, D.pairs};
            aether::kernels::moe::TilePlan pm{D.d_ptr_mx8, D.d_start, D.d_ng, D.d_dst, D.d_tok, D.pairs};
            aether::kernels::moe::TilePlan pmix{D.d_ptr_mix, D.d_start, D.d_ng, D.d_dst, D.d_tok, D.pairs};
            aether::kernels::moe::SplitPlanOut sf{D.d_sf_ptr, D.d_sf_start, D.d_sf_cnt, D.d_sf_dst, D.d_sf_tok};
            aether::kernels::moe::SplitPlanOut sm{D.d_sm_ptr, D.d_sm_start, D.d_sm_cnt, D.d_sm_dst, D.d_sm_tok};
            aether::kernels::moe::TilePlan p_sf{D.d_sf_ptr, D.d_sf_start, D.d_sf_cnt, D.d_sf_dst, D.d_sf_tok, D.pairs};
            aether::kernels::moe::TilePlan p_sm{D.d_sm_ptr, D.d_sm_start, D.d_sm_cnt, D.d_sm_dst, D.d_sm_tok, D.pairs};

            B.flush_l2(stream);
            if (ncu_case == "decode_nvfp4") {
                aether::kernels::moe::gate_up_tile(e_fp4, pf, D.d_x, D.T, D.d_xh, D.d_h, stream);
                aether::kernels::moe::down_tile(e_fp4, pf, D.d_h, D.d_y, stream);
            } else if (ncu_case == "decode_nvfp4_had16") {
                aether::kernels::moe::gate_up_tile(e_had, pf, D.d_x, D.T, D.d_xh, D.d_h, stream);
                aether::kernels::moe::down_tile(e_had, pf, D.d_h, D.d_y, stream);
            } else if (ncu_case == "decode_mxfp8") {
                aether::kernels::moe::gate_up_tile(e_mx8, pm, D.d_x, D.T, D.d_xh, D.d_h, stream);
                aether::kernels::moe::down_tile(e_mx8, pm, D.d_h, D.d_y, stream);
            } else if (ncu_case == "decode_v8_mixed") {
                aether::kernels::moe::split_tile_plan(pmix, D.d_ids, D.d_is_mx8, kExperts, sf, sm, stream);
                aether::kernels::moe::gate_up_tile(e_had, p_sf, D.d_x, D.T, D.d_xh, D.d_h, stream);
                aether::kernels::moe::down_tile(e_had, p_sf, D.d_h, D.d_y, stream);
                aether::kernels::moe::gate_up_tile(e_mx8, p_sm, D.d_x, D.T, D.d_xh, D.d_h, stream);
                aether::kernels::moe::down_tile(e_mx8, p_sm, D.d_h, D.d_y, stream);
            }
            ck(cudaStreamSynchronize(stream), "ncu sync");
            D.free_all();
        } else {
            PrefillSetup P;
            P.init(ncu_t > 0 ? ncu_t : 4096, B, mx8_frac, stream);
            B.flush_l2(stream);
            if (ncu_case == "prefill_quant_base") {
                aether::prefill::fp4::quantize_tokens(P.d_x, P.T, kHidden, kHidden, P.d_a4x, P.d_gsx, stream, false, false);
            } else if (ncu_case == "prefill_quant_had16") {
                aether::prefill::fp4::quantize_tokens(P.d_x, P.T, kHidden, kHidden, P.d_a4x, P.d_gsx, stream, false, true);
            } else if (ncu_case == "prefill_nvfp4") {
                aether::prefill::fp4::quantize_tokens(P.d_x, P.T, kHidden, kHidden, P.d_a4x, P.d_gsx, stream, false, false);
                P.run_fp4_range(B, 0, kExperts, false, stream);
            } else if (ncu_case == "prefill_nvfp4_had16") {
                aether::prefill::fp4::quantize_tokens(P.d_x, P.T, kHidden, kHidden, P.d_a4x, P.d_gsx, stream, false, true);
                P.run_fp4_range(B, 0, kExperts, true, stream);
            } else if (ncu_case == "prefill_mxfp8") {
                P.run_mx8_all(B, stream);
            } else if (ncu_case == "prefill_v8_mixed") {
                P.run_v8_mixed(B, stream);
            }
            ck(cudaStreamSynchronize(stream), "ncu pf sync");
            P.free_all();
        }
        B.free_all();
        cudaStreamDestroy(stream);
        return 0;
    }

    if (!json_out) {
        std::printf("Aether Blackwell MoE Kernel Microbenchmark (Qwen4-35B-A3B geometry: H=%d, F=%d, E=%d, K=%d)\n",
                    kHidden, kFf, kExperts, kTopK);
        std::printf("GPU %d: %s (sm_%d%d, %d SMs, %.1f GB/s theoretical DRAM peak, L2=%d MiB, flush=64 MiB)\n\n",
                    gpu, prop.name, prop.major, prop.minor, prop.multiProcessorCount, peak_bw_gbs,
                    prop.l2CacheSize / (1024 * 1024));
    } else {
        std::printf("{\n  \"gpu\": {\"index\": %d, \"name\": \"%s\", \"sm\": \"sm_%d%d\", \"sms\": %d, \"peak_dram_gbs\": %.2f, \"l2_mib\": %d},\n",
                    gpu, prop.name, prop.major, prop.minor, prop.multiProcessorCount, peak_bw_gbs,
                    prop.l2CacheSize / (1024 * 1024));
        std::printf("  \"geometry\": {\"hidden\": %d, \"ff\": %d, \"experts\": %d, \"top_k\": %d, \"mx8_frac\": %.2f, \"fp4_blob_bytes\": %zu, \"mx8_blob_bytes\": %zu},\n",
                    kHidden, kFf, kExperts, kTopK, mx8_frac, B.fp4_blob_bytes, B.mx8_blob_bytes);
        std::printf("  \"decode\": [\n");
    }

    // ---- Suite A: Decode MoE TMA Tiles (L2 flushed before every timed iteration!) ----
    const int decode_ts[] = {1, 4, 8, 12};
    if (!json_out) {
        std::printf("=== DECODE MoE TMA Tiles (Cold DRAM Weights, L2 Flushed 64 MiB) ===\n");
        std::printf("%-4s %-6s %-22s %9s %9s %9s %8s %9s\n",
                    "T", "Exps", "Kernel", "Time(us)", "Bytes(MB)", "BW(GB/s)", "%Peak", "TFLOP/s");
    }
    for (int di = 0; di < 4; ++di) {
        const int T = decode_ts[di];
        DecodeSetup D;
        D.init(T, B, mx8_frac);
        aether::kernels::moe::Experts e_fp4{B.d_fp4_blobs, B.fp4_blob_bytes, kExperts, kHidden, kFf, 40, 0};
        aether::kernels::moe::Experts e_had{B.d_fp4_blobs, B.fp4_blob_bytes, kExperts, kHidden, kFf, 40, 16};
        aether::kernels::moe::Experts e_mx8{B.d_mx8_blobs, B.mx8_blob_bytes, kExperts, kHidden, kFf, 46, 0};
        aether::kernels::moe::TilePlan pf{D.d_ptr_fp4, D.d_start, D.d_ng, D.d_dst, D.d_tok, D.pairs};
        aether::kernels::moe::TilePlan pm{D.d_ptr_mx8, D.d_start, D.d_ng, D.d_dst, D.d_tok, D.pairs};
        aether::kernels::moe::TilePlan pmix{D.d_ptr_mix, D.d_start, D.d_ng, D.d_dst, D.d_tok, D.pairs};
        aether::kernels::moe::SplitPlanOut sf{D.d_sf_ptr, D.d_sf_start, D.d_sf_cnt, D.d_sf_dst, D.d_sf_tok};
        aether::kernels::moe::SplitPlanOut sm{D.d_sm_ptr, D.d_sm_start, D.d_sm_cnt, D.d_sm_dst, D.d_sm_tok};
        aether::kernels::moe::TilePlan p_sf{D.d_sf_ptr, D.d_sf_start, D.d_sf_cnt, D.d_sf_dst, D.d_sf_tok, D.pairs};
        aether::kernels::moe::TilePlan p_sm{D.d_sm_ptr, D.d_sm_start, D.d_sm_cnt, D.d_sm_dst, D.d_sm_tok, D.pairs};

        const double flops = 6.0 * (double) D.pairs * (double) kHidden * (double) kFf;
        const double act_bytes = (double) T * kHidden * 4.0 + (double) D.pairs * kHidden * 4.0;
        const double b_fp4 = (double) D.unique_experts * (double) B.fp4_blob_bytes + act_bytes;
        const double b_mx8 = (double) D.unique_experts * (double) B.mx8_blob_bytes + act_bytes;
        const double b_mix = (double) D.unique_fp4 * (double) B.fp4_blob_bytes +
                             (double) D.unique_mx8 * (double) B.mx8_blob_bytes + act_bytes;

        const double us_fp4 = time_us(stream, B, true, 5, iters, [&]() {
            aether::kernels::PdlScope ps(use_pdl, true);
            aether::kernels::moe::gate_up_tile(e_fp4, pf, D.d_x, D.T, D.d_xh, D.d_h, stream);
            aether::kernels::moe::down_tile(e_fp4, pf, D.d_h, D.d_y, stream);
        });
        const double us_had = time_us(stream, B, true, 5, iters, [&]() {
            aether::kernels::PdlScope ps(use_pdl, true);
            aether::kernels::moe::gate_up_tile(e_had, pf, D.d_x, D.T, D.d_xh, D.d_h, stream);
            aether::kernels::moe::down_tile(e_had, pf, D.d_h, D.d_y, stream);
        });
        const double us_mx8 = time_us(stream, B, true, 5, iters, [&]() {
            aether::kernels::PdlScope ps(use_pdl, true);
            aether::kernels::moe::gate_up_tile(e_mx8, pm, D.d_x, D.T, D.d_xh, D.d_h, stream);
            aether::kernels::moe::down_tile(e_mx8, pm, D.d_h, D.d_y, stream);
        });
        const double us_split = time_us(stream, B, false, 10, iters, [&]() {
            aether::kernels::moe::split_tile_plan(pmix, D.d_ids, D.d_is_mx8, kExperts, sf, sm, stream);
        });
        const double us_mix = time_us(stream, B, true, 5, iters, [&]() {
            aether::kernels::PdlScope ps(use_pdl, true);
            aether::kernels::moe::split_tile_plan(pmix, D.d_ids, D.d_is_mx8, kExperts, sf, sm, stream);
            aether::kernels::moe::gate_up_tile(e_had, p_sf, D.d_x, D.T, D.d_xh, D.d_h, stream);
            aether::kernels::moe::down_tile(e_had, p_sf, D.d_h, D.d_y, stream);
            aether::kernels::moe::gate_up_tile(e_mx8, p_sm, D.d_x, D.T, D.d_xh, D.d_h, stream);
            aether::kernels::moe::down_tile(e_mx8, p_sm, D.d_h, D.d_y, stream);
        });

        auto show_row = [&](const char* name, double us, double bytes) {
            const double bw = (bytes / 1e9) / (us / 1e6);
            const double pct = 100.0 * bw / peak_bw_gbs;
            const double tf = (flops / 1e12) / (us / 1e6);
            std::printf("%-4d %-6d %-22s %9.1f %9.2f %9.1f %7.1f%% %9.2f\n",
                        T, D.unique_experts, name, us, bytes / 1e6, bw, pct, tf);
        };
        if (!json_out) {
            show_row("NVFP4 (baseline)", us_fp4, b_fp4);
            show_row("NVFP4 + Hadamard-16", us_had, b_fp4);
            show_row("MXFP8", us_mx8, b_mx8);
            show_row("Mixed v8 (80/20)", us_mix, b_mix);
            std::printf("     -> split_tile_plan overhead: %.2f us | Hadamard-16 delta: %+.1f us (%+.2f%%)\n",
                        us_split, us_had - us_fp4, 100.0 * (us_had - us_fp4) / us_fp4);
        } else {
            auto jrow = [&](const char* k, double us, double bytes, bool comma) {
                const double bw = (bytes / 1e9) / (us / 1e6);
                const double pct = 100.0 * bw / peak_bw_gbs;
                const double tf = (flops / 1e12) / (us / 1e6);
                std::printf("      \"%s\": {\"us\": %.2f, \"bytes_mb\": %.3f, \"bw_gbs\": %.2f, \"pct_peak\": %.2f, \"tflops\": %.3f}%s\n",
                            k, us, bytes / 1e6, bw, pct, tf, comma ? "," : "");
            };
            std::printf("    {\"T\": %d, \"pairs\": %d, \"unique_experts\": %d, \"unique_fp4\": %d, \"unique_mx8\": %d, \"split_plan_us\": %.2f,\n",
                        T, D.pairs, D.unique_experts, D.unique_fp4, D.unique_mx8, us_split);
            jrow("nvfp4", us_fp4, b_fp4, true);
            jrow("nvfp4_had16", us_had, b_fp4, true);
            jrow("mxfp8", us_mx8, b_mx8, true);
            jrow("v8_mixed", us_mix, b_mix, false);
            std::printf("    }%s\n", di + 1 < 4 ? "," : "");
        }
        D.free_all();
    }

    // ---- Suite B: Prefill MoE Tensor-Core Pipeline ----
    const int prefill_ts[] = {512, 2048, 4096};
    if (!json_out) {
        std::printf("\n=== PREFILL MoE Tensor Cores (Full Gate/Up + SwiGLU + Down, 256 Experts) ===\n");
        std::printf("%-6s %-26s %10s %10s %10s\n", "T", "Kernel", "Time(us)", "TFLOP/s", "Tok/s(1L)");
    } else {
        std::printf("  ],\n  \"prefill\": [\n");
    }

    for (int pi = 0; pi < 3; ++pi) {
        const int T = prefill_ts[pi];
        PrefillSetup P;
        P.init(T, B, mx8_frac, stream);
        const double flops = 6.0 * (double) P.pairs * (double) kHidden * (double) kFf;
        const double q_bytes = (double) T * kHidden * 4.0 + (double) aether::prefill::fp4::token_bytes(T, kHidden) + (double) T * 4.0;

        const double us_q_base = time_us(stream, B, true, 5, iters, [&]() {
            aether::prefill::fp4::quantize_tokens(P.d_x, P.T, kHidden, kHidden, P.d_a4x, P.d_gsx, stream, false, false);
        });
        const double us_q_had = time_us(stream, B, true, 5, iters, [&]() {
            aether::prefill::fp4::quantize_tokens(P.d_x, P.T, kHidden, kHidden, P.d_a4x, P.d_gsx, stream, false, true);
        });
        const double us_fp4 = time_us(stream, B, true, 3, std::max(10, iters / 2), [&]() {
            aether::prefill::fp4::quantize_tokens(P.d_x, P.T, kHidden, kHidden, P.d_a4x, P.d_gsx, stream, false, false);
            P.run_fp4_range(B, 0, kExperts, false, stream);
        });
        const double us_had = time_us(stream, B, true, 3, std::max(10, iters / 2), [&]() {
            aether::prefill::fp4::quantize_tokens(P.d_x, P.T, kHidden, kHidden, P.d_a4x, P.d_gsx, stream, false, true);
            P.run_fp4_range(B, 0, kExperts, true, stream);
        });
        const double us_mx8 = time_us(stream, B, true, 3, std::max(10, iters / 2), [&]() {
            P.run_mx8_all(B, stream);
        });
        const double us_mix = time_us(stream, B, true, 3, std::max(10, iters / 2), [&]() {
            P.run_v8_mixed(B, stream);
        });

        if (!json_out) {
            auto prow = [&](const char* name, double us) {
                const double tf = (flops / 1e12) / (us / 1e6);
                const double tps = (double) T / (us / 1e6);
                std::printf("%-6d %-26s %10.1f %10.2f %10.0f\n", T, name, us, tf, tps);
            };
            prow("NVFP4 (baseline)", us_fp4);
            prow("NVFP4 + Fused Hadamard-16", us_had);
            prow("MXFP8", us_mx8);
            prow("Mixed v8 (80/20)", us_mix);
            std::printf("       -> quantize_tokens: base=%.1f us (%.1f GB/s) vs had16=%.1f us (%.1f GB/s, %+.1f us) | full MoE had16 delta=%+.2f%%\n",
                        us_q_base, (q_bytes / 1e9) / (us_q_base / 1e6),
                        us_q_had, (q_bytes / 1e9) / (us_q_had / 1e6),
                        us_q_had - us_q_base,
                        100.0 * (us_had - us_fp4) / us_fp4);
        } else {
            auto pj = [&](const char* k, double us, bool comma) {
                const double tf = (flops / 1e12) / (us / 1e6);
                std::printf("      \"%s\": {\"us\": %.2f, \"tflops\": %.2f}%s\n", k, us, tf, comma ? "," : "");
            };
            std::printf("    {\"T\": %d, \"pairs\": %d, \"quant_base_us\": %.2f, \"quant_had16_us\": %.2f, \"quant_base_gbs\": %.2f, \"quant_had16_gbs\": %.2f,\n",
                        T, P.pairs, us_q_base, us_q_had, (q_bytes / 1e9) / (us_q_base / 1e6), (q_bytes / 1e9) / (us_q_had / 1e6));
            pj("nvfp4", us_fp4, true);
            pj("nvfp4_had16", us_had, true);
            pj("mxfp8", us_mx8, true);
            pj("v8_mixed", us_mix, false);
            std::printf("    }%s\n", pi + 1 < 3 ? "," : "");
        }
        P.free_all();
    }

    if (json_out) std::printf("  ]\n}\n");

    B.free_all();
    cudaStreamDestroy(stream);
    return 0;
}
