#include "aether/core/device_copy.hpp"
#include "cpu_warm.hpp"
#include "aether/models/qwen4exp/decode/verify.hpp"
#include "aether/models/qwen4exp/decode/native_head.hpp"
#include "aether/models/qwen4exp/decode/gdn_head_split.hpp"
#include "aether/platform/compiler.hpp"
#include "aether/kernels/cpu/neon.hpp"
#include "aether/kernels/pdl.hpp"
#include "aether/core/progress.hpp"
#include "aether/models/qwen4exp/kernels/verify_kernels.hpp"
#include "aether/models/qwen4exp/kernels/dec_moe.hpp"
#include "aether/log.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <vector>

namespace aether::core::verify_detail {

#if defined(AETHER_ARCH_X86)
// layer `c.layer`'s router rows [e0, e1) on the job's tokens (q8_1 or ptile packed f16 pairs)
AETHER_TARGET_AVX2_FMA_F16C void warm_logits(CpuWarm& c, int e0, int e1, const std::atomic<bool>& stop) {
    const int NB = c.n_embd / 32, pt = c.n_tok;
    const uint8_t* R = c.rq.data() + (size_t) c.layer * c.n_expert * (c.n_embd / 2);
    const float* S = c.rs.data() + (size_t) c.layer * c.n_expert * NB;
    const __m128i lo4 = _mm_set1_epi8(0x0f), off = _mm_set1_epi8(8);
    constexpr int kTile = 8;
    if (c.xh != nullptr) {
        const __m256i perm = _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7);
        for (int e = e0; e < e1; ++e) {
            if (stop.load(std::memory_order_relaxed)) return;
            const uint8_t* row = R + (size_t) e * (c.n_embd / 2);
            for (int t0 = 0; t0 < pt; t0 += kTile) {
                const int nt = std::min(kTile, pt - t0);
                __m256 acc[kTile];
                for (int t = 0; t < nt; ++t) acc[t] = _mm256_setzero_ps();
                for (int b = 0; b < NB; ++b) {
                    const __m128i q = _mm_loadu_si128((const __m128i*) (row + b * 16));
                    const __m128i ql = _mm_sub_epi8(_mm_and_si128(q, lo4), off);
                    const __m128i qh = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), lo4), off);
                    const __m256 swv = _mm256_set1_ps(S[(size_t) e * NB + b]);
                    const __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(ql)), swv);
                    const __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(ql, 8))), swv);
                    const __m256 w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(qh)), swv);
                    const __m256 w3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(qh, 8))), swv);
                    for (int t = 0; t < nt; ++t) {
                        const uint16_t* xp = (const uint16_t*) c.xh + ((size_t) (t0 + t) * c.n_embd + (size_t) b * 32);
                        const __m256 a0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (xp + 0)));
                        const __m256 b0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (xp + 8)));
                        const __m256 x0 = _mm256_permutevar8x32_ps(_mm256_shuffle_ps(a0, b0, 0x88), perm);
                        const __m256 x1 = _mm256_permutevar8x32_ps(_mm256_shuffle_ps(a0, b0, 0xDD), perm);
                        const __m256 a1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (xp + 16)));
                        const __m256 b1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (xp + 24)));
                        const __m256 x2 = _mm256_permutevar8x32_ps(_mm256_shuffle_ps(a1, b1, 0x88), perm);
                        const __m256 x3 = _mm256_permutevar8x32_ps(_mm256_shuffle_ps(a1, b1, 0xDD), perm);
                        acc[t] = _mm256_fmadd_ps(w0, x0, acc[t]);
                        acc[t] = _mm256_fmadd_ps(w1, x1, acc[t]);
                        acc[t] = _mm256_fmadd_ps(w2, x2, acc[t]);
                        acc[t] = _mm256_fmadd_ps(w3, x3, acc[t]);
                    }
                }
                for (int t = 0; t < nt; ++t) {
                    __m128 v = _mm_add_ps(_mm256_castps256_ps128(acc[t]), _mm256_extractf128_ps(acc[t], 1));
                    v = _mm_add_ps(v, _mm_movehl_ps(v, v));
                    v = _mm_add_ss(v, _mm_shuffle_ps(v, v, 1));
                    c.logits[(size_t) (t0 + t) * c.n_expert + e] = _mm_cvtss_f32(v);
                }
            }
        }
        return;
    }
    for (int e = e0; e < e1; ++e) {
        if (stop.load(std::memory_order_relaxed)) return;
        const uint8_t* row = R + (size_t) e * (c.n_embd / 2);
        for (int t0 = 0; t0 < pt; t0 += kTile) {
            const int nt = std::min(kTile, pt - t0);
            __m256 acc[kTile];
            for (int t = 0; t < nt; ++t) acc[t] = _mm256_setzero_ps();
            for (int b = 0; b < NB; ++b) {
                const __m128i q = _mm_loadu_si128((const __m128i*) (row + b * 16));
                const __m128i ql = _mm_sub_epi8(_mm_and_si128(q, lo4), off);
                const __m128i qh = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), lo4), off);
                const __m256i wl = _mm256_cvtepi8_epi16(ql);
                const __m256i wh = _mm256_cvtepi8_epi16(qh);
                const float sw = S[(size_t) e * NB + b];
                for (int t = 0; t < nt; ++t) {
                    const uint8_t* blk = c.xq + ((size_t) (t0 + t) * NB + b) * 36;   // block_q8_1: half d, half s, 32 x int8
                    uint16_t dh;
                    std::memcpy(&dh, blk, 2);
                    const __m256i x = _mm256_loadu_si256((const __m256i*) (blk + 4));
                    const __m256i p = _mm256_add_epi32(_mm256_madd_epi16(wl, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(x))),
                                                       _mm256_madd_epi16(wh, _mm256_cvtepi8_epi16(_mm256_extracti128_si256(x, 1))));
                    acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(sw * _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(dh)))), acc[t]);
                }
            }
            for (int t = 0; t < nt; ++t) {
                __m128 v = _mm_add_ps(_mm256_castps256_ps128(acc[t]), _mm256_extractf128_ps(acc[t], 1));
                v = _mm_add_ps(v, _mm_movehl_ps(v, v));
                v = _mm_add_ss(v, _mm_shuffle_ps(v, v, 1));
                c.logits[(size_t) (t0 + t) * c.n_expert + e] = _mm_cvtss_f32(v);
            }
        }
    }
}
#else
// layer `c.layer`'s router rows [e0, e1) on the job's tokens
void warm_logits(CpuWarm& c, int e0, int e1, const std::atomic<bool>& stop) {
    const int NB = c.n_embd / 32, pt = c.n_tok;
    const uint8_t* R = c.rq.data() + (size_t) c.layer * c.n_expert * (c.n_embd / 2);
    const float* S = c.rs.data() + (size_t) c.layer * c.n_expert * NB;
    float out[aether::kernels::kVerifyDmMaxRows];
    for (int e = e0; e < e1; ++e) {
        if (stop.load(std::memory_order_relaxed)) return;
        for (int t0 = 0; t0 < pt; t0 += aether::kernels::cpu::MAXT)   // (the dot takes MAXT tokens)
            aether::kernels::cpu::router_q4_dot_neon(R + (size_t) e * (c.n_embd / 2), S + (size_t) e * NB, NB,
                                                     c.xq + (size_t) t0 * NB * 36, std::min(pt - t0, aether::kernels::cpu::MAXT), out + t0);
        for (int t = 0; t < pt; ++t) c.logits[(size_t) t * c.n_expert + e] = out[t];
    }
}
#endif

// every token's top k (softmax weights over them), summed per predicted expert only the CPU holds; the likeliest
void warm_select(CpuWarm& c) {
    const int NE = c.n_expert, K = std::min(c.k, 16);
    float score[512] = {};
    for (int t = 0; t < c.n_tok; ++t) {
        const float* lg = c.logits.data() + (size_t) t * NE;
        int top[16];
        float val[16];
        int m = 0;
        for (int e = 0; e < NE; ++e) {
            const float v = lg[e];
            if (m == K && v <= val[K - 1]) continue;
            int j = m < K ? m++ : K - 1;
            while (j > 0 && val[j - 1] < v) { val[j] = val[j - 1]; top[j] = top[j - 1]; --j; }
            val[j] = v;
            top[j] = e;
        }
        float w[16], sum = 0.0f;
        for (int j = 0; j < m; ++j) sum += (w[j] = std::exp(val[j] - val[0]));
        for (int j = 0; j < m; ++j) {
            const int e = top[j];
            if (c.res0[e] >= 0 || (c.res1 != nullptr && c.res1[e] >= 0)) continue;   // a GPU holds it
            score[e] += w[j] / sum;
        }
    }
    int best[CpuWarm::kMaxBlobs];
    float bval[CpuWarm::kMaxBlobs];
    int nb = 0;
    for (int e = 0; e < NE; ++e) {
        const float sc = score[e];
        if (sc <= 0.0f) continue;
        if (nb == CpuWarm::kMaxBlobs && sc <= bval[nb - 1]) continue;
        int j = nb < CpuWarm::kMaxBlobs ? nb++ : CpuWarm::kMaxBlobs - 1;
        while (j > 0 && bval[j - 1] < sc) { bval[j] = bval[j - 1]; best[j] = best[j - 1]; --j; }
        bval[j] = sc;
        best[j] = e;
    }
    int out = 0;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* p = c.src->resident_blob(c.layer, best[i]);
        if (p != nullptr) c.blobs[out++] = p;
    }
    c.n_blobs = out;
}

void warm_job(void* ctx, int w, int W, const std::atomic<bool>& stop) {
    CpuWarm& c = *(CpuWarm*) ctx;
    warm_logits(c, c.n_expert * w / W, c.n_expert * (w + 1) / W, stop);
    if (c.arrive.fetch_add(1, std::memory_order_acq_rel) + 1 == W) {
        if (!stop.load(std::memory_order_relaxed)) warm_select(c);
        c.ready.store(1, std::memory_order_release);
    } else {
        while (c.ready.load(std::memory_order_acquire) == 0) {
            if (stop.load(std::memory_order_relaxed)) return;
            aether::platform::cpu_relax();
        }
    }
    // Warm up to kMaxBlobs predicted CPU experts into each worker's local L3 (CCD-aligned when split_by_groups is active).
    if (c.n_blobs <= 0) return;
    const int G = c.pool != nullptr && c.pool->groups() > 1 ? c.pool->groups() : 1;
    const int g = G > 1 ? c.pool->group_here() : 0;
    const int gw = G > 1 ? (w / G) : w;
    const int gW = G > 1 ? std::max(1, (W - g + G - 1) / G) : W;
    uint64_t x = 0;
    auto touch_span = [&](const uint8_t* base, size_t r0, size_t r1) -> bool {
        if (r1 <= r0) return true;
        const size_t per = ((r1 - r0 + (size_t) gW - 1) / (size_t) gW + 63) & ~(size_t) 63;
        const size_t b0 = std::min(r1, r0 + per * (size_t) gw), b1 = std::min(r1, b0 + per);
        for (size_t o = b0; o < b1; o += 4096) {
            if (stop.load(std::memory_order_relaxed)) return false;
            const uint8_t* p = base + o;
            const size_t n = std::min<size_t>(4096, b1 - o);
            for (size_t q = 0; q + 8 <= n; q += 64) x += *(const volatile uint64_t*) (p + q);
        }
        return true;
    };
    int flo = 0, fhi = c.n_ff, dlo = 0, dhi = c.n_embd;
    if (G > 1 && c.gu_row > 0 && c.d_row > 0) {
        aether::kernels::cpu::ExpertPool::group_rows(g, G, c.n_ff, flo, fhi);
        aether::kernels::cpu::ExpertPool::group_rows(g, G, c.n_embd, dlo, dhi);
    }
    for (int bi = 0; bi < c.n_blobs; ++bi) {
        const uint8_t* blob = c.blobs[bi];
        if (G > 1 && c.gu_row > 0 && c.d_row > 0) {
            if (!touch_span(blob, (size_t) flo * c.gu_row, (size_t) fhi * c.gu_row)) break;
            if (!touch_span(blob, c.up_off + (size_t) flo * c.gu_row, c.up_off + (size_t) fhi * c.gu_row)) break;
            if (!touch_span(blob, c.down_off + (size_t) dlo * c.d_row, c.down_off + (size_t) dhi * c.d_row)) break;
        } else {
            if (!touch_span(blob, 0, c.down_off)) break;
            if (!touch_span(blob, c.down_off, c.bytes)) break;
        }
    }
    if (x == 0x9e3779b97f4a7c15ull) c.sink.fetch_add(x, std::memory_order_relaxed);   // keeps the loads
}

// Every layer's BF16 router [n_expert x n_embd] with one scale per 32 values, read once: as int8 codes for the peer's
// warm-up (`q8`, `s8`) and as 4-bit codes in CpuWarm's layout for the CPU pool's (`q4`, `s4`); either may be null.  A
// prediction only.  False when a layer's router is not such a table.
bool router_codes(const WeightTable& wt, const ModelGeometry& g, std::vector<int8_t>* q8, std::vector<float>* s8,
                  std::vector<uint8_t>* q4, std::vector<float>* s4) {
    const int64_t N = g.n_embd, NE = g.n_expert, L = g.n_layers, NB = N / 32;
    if (NE > aether::kernels::kDmPredExperts || N % 32 != 0) return false;
    std::vector<uint16_t> src((size_t) (NE * N));
    if (q8 != nullptr) {
        q8->assign((size_t) (L * NE * N), 0);
        s8->assign((size_t) (L * NE * NB), 0.0f);
    }
    if (q4 != nullptr) {
        q4->assign((size_t) (L * NE * N / 2), 0);
        s4->assign((size_t) (L * NE * NB), 0.0f);
    }
    for (int64_t l = 0; l < L; ++l) {
        const WeightRef* w = LayerView(wt, l).get("ffn_gate_inp.weight");
        if (w == nullptr || w->bytes != (uint64_t) (NE * N * 2)) return false;
        if (aether::core::device_copy(src.data(), w->data, (size_t) w->bytes, cudaMemcpyDefault) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        for (int64_t r = 0; r < NE; ++r)
            for (int64_t b = 0; b < NB; ++b) {
                float v[32], amax = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    const uint32_t u = (uint32_t) src[(size_t) (r * N + b * 32 + i)] << 16;
                    std::memcpy(&v[i], &u, 4);
                    amax = std::max(amax, std::fabs(v[i]));
                }
                const size_t blk = (size_t) ((l * NE + r) * NB + b);
                if (q8 != nullptr) {
                    const float d = amax / 127.0f;
                    (*s8)[blk] = d;
                    for (int i = 0; i < 32; ++i)
                        (*q8)[blk * 32 + (size_t) i] = (int8_t) (d > 0.0f ? std::lrintf(v[i] / d) : 0);
                }
                if (q4 != nullptr) {   // value i in the low nibble of byte i, value i + 16 in its high nibble, code + 8
                    const float d = amax / 7.0f;
                    (*s4)[blk] = d;
                    uint8_t* out = q4->data() + blk * 16;
                    for (int i = 0; i < 16; ++i) {
                        const long c0 = d > 0.0f ? std::lrintf(v[i] / d) : 0, c1 = d > 0.0f ? std::lrintf(v[i + 16] / d) : 0;
                        out[i] = (uint8_t) ((std::clamp<long>(c0, -7, 7) + 8) | ((std::clamp<long>(c1, -7, 7) + 8) << 4));
                    }
                }
            }
    }
    return true;
}

// The peer warm-up's predictor rows (router_codes' int8 ones) on the current device.
bool warm_router(const std::vector<int8_t>& q, const std::vector<float>& sc, int8_t** rq, float** rs) {
    if (cudaMalloc((void**) rq, q.size()) != cudaSuccess || cudaMalloc((void**) rs, sc.size() * 4) != cudaSuccess ||
        aether::core::device_copy(*rq, q.data(), q.size(), cudaMemcpyHostToDevice) != cudaSuccess ||
        aether::core::device_copy(*rs, sc.data(), sc.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        if (*rq) cudaFree(*rq);
        if (*rs) cudaFree(*rs);
        *rq = nullptr;
        *rs = nullptr;
        return false;
    }
    return true;
}

}  // namespace aether::core::verify_detail
