// src/kernels/cpu/nvfp4_avx512.cpp - NVFP4 expert rows against Q8_0 activations, several tokens at once.
//
// The ggml dot (ggml_vec_dot_nvfp4_q8_0, AVX-512 branch) is single-token: every token re-decodes the codes and
// rebuilds the scales.  Here a block's codes, sign mask and UE4M3 scales are decoded once and every token applies
// them with a masked subtract and one VNNI dot.  Per token and row the arithmetic is the ggml dot's: the same
// int32 sums per 4 bytes (dpbusd equals maddubs + madd at these magnitudes), the same per-lane fp32 products
// d_y * scale, the same fused accumulation across blocks and the same final reduction, so results are bitwise equal.
#include "aether/kernels/cpu/nvfp4_avx512.hpp"
#include "aether/kernels/cpu/swiglu.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "aether/ggml/ggml_common.h"

#include <immintrin.h>

#include <cmath>
#include <bit>
#include <cstring>

namespace aether::kernels::cpu {
namespace {

// UE4M3 scale as ggml's dot decodes it (nvfp4_scale in ggml_cpu_dots.c), one entry per 7-bit code.  Built at compile
// time: this file is compiled for AVX-512, and a static constructor here would run before the CPU is checked.
struct ScaleLut {
    float v[128];
    constexpr ScaleLut() : v{} {
        for (uint32_t x = 0; x < 128; ++x) {
            const uint32_t e = x >> 3, m = x & 7;
            if (x == 0 || x == 0x7F) v[x] = 0.0f;
            else if (e == 0) v[x] = (float) m * (1.0f / 1024.0f);
            else v[x] = std::bit_cast<float>((uint32_t) (((e + 119) << 23) | (m << 20)));
        }
    }
};
constexpr ScaleLut kLut{};

// Largest row the per-token scale buffer covers (values), and the tokens one pass takes.
constexpr int kMaxN = 16384;
constexpr int kMaxT = 8;

// Per-thread aligned scratch: pre-packed activation bytes and scales in [0, 2, 1, 3] 128-bit lane order (matching
// c02_13 directly so weight decode skips _mm512_shuffle_i64x2 in the inner loop).
struct ActScratch {
    alignas(64) uint8_t qs[kMaxT * (kMaxN / QK_NVFP4) * 64];
    alignas(64) float dv[kMaxT * (kMaxN / QK_NVFP4) * 16];
};

ActScratch& act_scratch() {
    static thread_local ActScratch s;
    return s;
}

inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }

// Unsigned magnitudes of kvalues_fp4: codes 0..7 are {0,1,2,3,4,6,8,12}, codes 8..15 are {0,1,2,3,4,6,8,12}.
// Sign mask is `code > 8` (codes 9..15), bitwise identical to _mm512_movepi8_mask(sw) without computing sw or abs_epi8.
alignas(16) constexpr int8_t kAbsFp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, 1, 2, 3, 4, 6, 8, 12};

// One decoded weight block in c02_13 lane order [sb0, sb2, sb1, sb3]: |w| bytes, sign mask, and 16-lane fp32 scales.
inline void decode_0213(const block_nvfp4* x, __m512i& aw, __mmask64& sm, __m512& ws) {
    const __m512i abs_lut = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i*) kAbsFp4));
    const __m256i m4b = _mm256_set1_epi8(0x0f);
    const __m512i eight = _mm512_set1_epi8(8);
    const __m512i lane_0213 = _mm512_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2, 1, 1, 1, 1, 3, 3, 3, 3);
    const __m256i q = _mm256_loadu_si256((const __m256i*) x->qs);
    const __m256i lo = _mm256_and_si256(q, m4b);
    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), m4b);
    const __m512i c02_13 = _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_unpacklo_epi64(lo, hi)),
                                              _mm256_unpackhi_epi64(lo, hi), 1);
    aw = _mm512_shuffle_epi8(abs_lut, c02_13);
    sm = _mm512_cmpgt_epi8_mask(c02_13, eight);
    const __m128 s = _mm_setr_ps(kLut.v[x->d[0] & 0x7F], kLut.v[x->d[1] & 0x7F], kLut.v[x->d[2] & 0x7F],
                                 kLut.v[x->d[3] & 0x7F]);
    ws = _mm512_permutexvar_ps(lane_0213, _mm512_castps128_ps512(s));
}

// Per token: pack Q8_0 qs and scales once into aligned [0, 2, 1, 3] lane order for L1D-resident inner loads.
template <int NT>
inline void pack_acts(const block_q8_0* const* y, int nb, ActScratch& sc) {
    for (int t = 0; t < NT; ++t) {
        for (int ib = 0; ib < nb; ++ib) {
            const size_t idx = (size_t) t * nb + ib;
            const __m512i a = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*) y[t][2 * ib].qs)),
                _mm256_loadu_si256((const __m256i*) y[t][2 * ib + 1].qs), 1);
            const __m512i a_0213 = _mm512_shuffle_i64x2(a, a, _MM_SHUFFLE(3, 1, 2, 0));
            _mm512_store_si512((__m512i*) (sc.qs + 64 * idx), a_0213);

            const __m256 d0 = _mm256_set1_ps(h2f(y[t][2 * ib].d));
            const __m256 d1 = _mm256_set1_ps(h2f(y[t][2 * ib + 1].d));
            const __m512 d = _mm512_insertf32x8(_mm512_castps256_ps512(d0), d1, 1);
            const __m512 d_0213 = _mm512_castsi512_ps(
                _mm512_shuffle_i64x2(_mm512_castps_si512(d), _mm512_castps_si512(d), _MM_SHUFFLE(3, 1, 2, 0)));
            _mm512_store_ps(sc.dv + 16 * idx, d_0213);
        }
    }
}

// R rows (each its own block pointer) against NT tokens: res[k][t], bitwise equal to ggml_vec_dot_nvfp4_q8_0.
template <int R, int NT>
inline void rows_dot(const block_nvfp4* const* w, int nb, const ActScratch& sc, float (*res)[kMaxT]) {
    __m512 acc[R][NT];
    for (int k = 0; k < R; ++k)
        for (int t = 0; t < NT; ++t) acc[k][t] = _mm512_setzero_ps();
    const __m512i zero = _mm512_setzero_si512();
    for (int ib = 0; ib < nb; ++ib) {
        __m512i aw[R];
        __mmask64 sm[R];
        __m512 ws[R];
        if (ib + 4 < nb) {
            for (int k = 0; k < R; ++k) _mm_prefetch((const char*) (w[k] + ib + 4), _MM_HINT_T0);
        }
        for (int k = 0; k < R; ++k) decode_0213(w[k] + ib, aw[k], sm[k], ws[k]);
        for (int t = 0; t < NT; ++t) {
            const size_t idx = (size_t) t * nb + ib;
            const __m512i a = _mm512_load_si512((const __m512i*) (sc.qs + 64 * idx));
            const __m512 d = _mm512_load_ps(sc.dv + 16 * idx);
            for (int k = 0; k < R; ++k) {
                const __m512i sa = _mm512_mask_sub_epi8(a, sm[k], zero, a);
                const __m512i p = _mm512_dpbusd_epi32(zero, aw[k], sa);
                acc[k][t] = _mm512_fmadd_ps(_mm512_mul_ps(d, ws[k]), _mm512_cvtepi32_ps(p), acc[k][t]);
            }
        }
    }
    // Restore [0, 1, 2, 3] lane order once outside the K loop so _mm512_reduce_add_ps sums lanes in bitwise-identical order.
    for (int k = 0; k < R; ++k)
        for (int t = 0; t < NT; ++t) {
            const __m512 a_orig = _mm512_castsi512_ps(_mm512_shuffle_i64x2(
                _mm512_castps_si512(acc[k][t]), _mm512_castps_si512(acc[k][t]), _MM_SHUFFLE(3, 1, 2, 0)));
            res[k][t] = _mm512_reduce_add_ps(a_orig);
        }
}

template <int NT>
void gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su, const SwiGlu& glu,
             const void* const* act, float* const* ff, int r0, int r1) {
    const block_q8_0* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
    const int nb = n / QK_NVFP4;
    ActScratch& sc = act_scratch();
    pack_acts<NT>(y, nb, sc);
    int r = r0;
    if constexpr (NT <= 4) {
        float res4[4][kMaxT];
        for (; r + 2 <= r1; r += 2) {
            const block_nvfp4* w[4] = {(const block_nvfp4*) (blob + (size_t) r * gu_row),
                                       (const block_nvfp4*) (blob + up_off + (size_t) r * gu_row),
                                       (const block_nvfp4*) (blob + (size_t) (r + 1) * gu_row),
                                       (const block_nvfp4*) (blob + up_off + (size_t) (r + 1) * gu_row)};
            rows_dot<4, NT>(w, nb, sc, res4);
            for (int t = 0; t < NT; ++t) {
                ff[t][r] = swiglu(glu, res4[0][t] * sg, res4[1][t] * su);
                ff[t][r + 1] = swiglu(glu, res4[2][t] * sg, res4[3][t] * su);
            }
        }
    }
    float res[2][kMaxT];
    for (; r < r1; ++r) {
        const block_nvfp4* w[2] = {(const block_nvfp4*) (blob + (size_t) r * gu_row),
                                   (const block_nvfp4*) (blob + up_off + (size_t) r * gu_row)};
        rows_dot<2, NT>(w, nb, sc, res);
        for (int t = 0; t < NT; ++t) {
            ff[t][r] = swiglu(glu, res[0][t] * sg, res[1][t] * su);
        }
    }
}

template <int NT>
void down_rows(const uint8_t* w0, size_t row_bytes, int n, float sd, const void* const* act, float* const* out, int r0,
               int r1) {
    const block_q8_0* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
    const int nb = n / QK_NVFP4;
    ActScratch& sc = act_scratch();
    pack_acts<NT>(y, nb, sc);
    int r = r0;
    if constexpr (NT <= 4) {
        float res4[4][kMaxT];
        for (; r + 4 <= r1; r += 4) {
            const block_nvfp4* w[4] = {(const block_nvfp4*) (w0 + (size_t) r * row_bytes),
                                       (const block_nvfp4*) (w0 + (size_t) (r + 1) * row_bytes),
                                       (const block_nvfp4*) (w0 + (size_t) (r + 2) * row_bytes),
                                       (const block_nvfp4*) (w0 + (size_t) (r + 3) * row_bytes)};
            rows_dot<4, NT>(w, nb, sc, res4);
            for (int t = 0; t < NT; ++t) {
                out[t][r] = res4[0][t] * sd;
                out[t][r + 1] = res4[1][t] * sd;
                out[t][r + 2] = res4[2][t] * sd;
                out[t][r + 3] = res4[3][t] * sd;
            }
        }
    }
    float res[2][kMaxT];
    for (; r + 2 <= r1; r += 2) {
        const block_nvfp4* w[2] = {(const block_nvfp4*) (w0 + (size_t) r * row_bytes),
                                   (const block_nvfp4*) (w0 + (size_t) (r + 1) * row_bytes)};
        rows_dot<2, NT>(w, nb, sc, res);
        for (int t = 0; t < NT; ++t) {
            out[t][r] = res[0][t] * sd;
            out[t][r + 1] = res[1][t] * sd;
        }
    }
    if (r < r1) {
        const block_nvfp4* w[1] = {(const block_nvfp4*) (w0 + (size_t) r * row_bytes)};
        rows_dot<1, NT>(w, nb, sc, res);
        for (int t = 0; t < NT; ++t) out[t][r] = res[0][t] * sd;
    }
}

}  // namespace

bool nvfp4_512_fits(int n_embd, int n_ff) noexcept {
    return n_embd % QK_NVFP4 == 0 && n_ff % QK_NVFP4 == 0 && n_embd <= kMaxN && n_ff <= kMaxN;
}

void nvfp4_512_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su, const SwiGlu& glu,
                       const void* const* act, int nt, float* const* ff, int r0, int r1) {
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        const int k = nt - t0 < kMaxT ? nt - t0 : kMaxT;
        const void* const* a = act + t0;
        float* const* o = ff + t0;
        switch (k) {
            case 1: gu_rows<1>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            case 2: gu_rows<2>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            case 3: gu_rows<3>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            case 4: gu_rows<4>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            case 5: gu_rows<5>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            case 6: gu_rows<6>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            case 7: gu_rows<7>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            default: gu_rows<8>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
        }
    }
}

void nvfp4_512_down_rows(const uint8_t* w, size_t row_bytes, int n, float sd, const void* const* act, int nt,
                         float* const* out, int r0, int r1) {
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        const int k = nt - t0 < kMaxT ? nt - t0 : kMaxT;
        const void* const* a = act + t0;
        float* const* o = out + t0;
        switch (k) {
            case 1: down_rows<1>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 2: down_rows<2>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 3: down_rows<3>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 4: down_rows<4>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 5: down_rows<5>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 6: down_rows<6>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 7: down_rows<7>(w, row_bytes, n, sd, a, o, r0, r1); break;
            default: down_rows<8>(w, row_bytes, n, sd, a, o, r0, r1); break;
        }
    }
}

}  // namespace aether::kernels::cpu
