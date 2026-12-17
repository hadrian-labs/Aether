// src/kernels/cuda/moe_tile.cu - a decode window's routed experts on tensor cores (moe_ffn.hpp): expert_tile.cuh's
// products over moe_plan's groups, FP32 accumulation. NVFP4 runs on the pipelined kernels of kernels/cuda/expert_tma.cuh
// with f16 activation rows at xh_pos; MXFP8 on expert_tile.cuh's own kernels with bf16 rows at xh_pos. An entry's bits
// do not depend on the tile shape or the pairs beside it (expert_tile.cuh), so the shapes below serve every window.
#include "aether/kernels/moe_ffn.hpp"

#include "aether/kernels/expert_plan.hpp"
#include "aether/kernels/expert_rows.hpp"
#include "aether/kernels/pdl.hpp"
#include "aether/log.hpp"
#include "kernels/cuda/expert_tma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdlib>

namespace aether::kernels::moe {
namespace {

namespace xt = aether::kernels::xt;

constexpr int kHidden = 2048, kFf = 512;   // the widths the kernels are built for (Qwen3.6-35B-A3B)

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        aether::log::error("aether", "%s: %s", what, cudaGetErrorString(e));
        std::abort();
    }
}

// a thread a pair of one 16-value group: values j and j + 8 as one f16 word at the group's word j
__global__ void rows_kernel(const float* __restrict__ x, int words, uint32_t* __restrict__ xh) {
    pdl_wait();
    pdl_launch_dependents();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= words) return;
    const int g = i >> 3, j = i & 7;
    const __half2 h = __floats2half2_rn(x[(size_t) g * 16 + j], x[(size_t) g * 16 + j + 8]);
    xh[i] = *reinterpret_cast<const uint32_t*>(&h);
}

// 1 thread per 16-element group, applies H_16 / 4 and packs pairs (v[j], v[j+8]) into f16 xh.
__global__ void rows_had16_kernel(const float* __restrict__ x, int groups, uint32_t* __restrict__ xh) {
    pdl_wait();
    pdl_launch_dependents();
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groups) return;
    const float* p = x + (size_t) g * 16;
    float v[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) v[j] = p[j];
    xt::tma::fwht16_regs(v);
    uint32_t* dst = xh + (size_t) g * 8;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const __half2 h = __floats2half2_rn(v[j], v[j + 8]);
        dst[j] = *reinterpret_cast<const uint32_t*>(&h);
    }
}

// in-place Block-16 Hadamard on f16 pair-layout H [entry][ff] before NVFP4 down_tma.
__global__ void h_pair_had16_kernel(uint32_t* __restrict__ h_pairs, int groups) {
    pdl_wait();
    pdl_launch_dependents();
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groups) return;
    uint32_t* p = h_pairs + (size_t) g * 8;
    float v[16];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t w = p[j];
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&w));
        v[j] = f.x;
        v[j + 8] = f.y;
    }
    xt::tma::fwht16_regs(v);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const __half2 h = __floats2half2_rn(v[j], v[j + 8]);
        p[j] = *reinterpret_cast<const uint32_t*>(&h);
    }
}

// split a per-layer TilePlan into NVFP4 and MXFP8 sub-plans (1 block, < 2 us).
__global__ void split_tile_plan_kernel(const unsigned long long* __restrict__ in_ptr,
                                       const int32_t* __restrict__ in_start,
                                       const int32_t* __restrict__ in_ng,
                                       const int32_t* __restrict__ in_dst,
                                       const int32_t* __restrict__ in_tok,
                                       const int32_t* __restrict__ ids,
                                       const uint8_t* __restrict__ is_mx8, int n_expert,
                                       SplitPlanOut fp4, SplitPlanOut mx8) {
    pdl_wait();
    pdl_launch_dependents();
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const int ng = *in_ng;
    int g0 = 0, e0 = 0, g1 = 0, e1 = 0;
    for (int g = 0; g < ng; ++g) {
        const int i0 = in_start[g], i1 = in_start[g + 1];
        if (i1 <= i0) continue;
        const int d0 = in_dst[i0];
        const int eid = ids[d0];
        const bool is_m = (eid >= 0 && eid < n_expert && is_mx8[eid] != 0);
        if (is_m) {
            mx8.ptr[g1] = in_ptr[g];
            mx8.start[g1] = e1;
            for (int i = i0; i < i1; ++i) {
                mx8.dst[e1] = in_dst[i];
                mx8.tok[e1] = in_tok[i];
                ++e1;
            }
            ++g1;
        } else {
            fp4.ptr[g0] = in_ptr[g];
            fp4.start[g0] = e0;
            for (int i = i0; i < i1; ++i) {
                fp4.dst[e0] = in_dst[i];
                fp4.tok[e0] = in_tok[i];
                ++e0;
            }
            ++g0;
        }
    }
    fp4.start[g0] = e0;
    fp4.counts[0] = g0;
    mx8.start[g1] = e1;
    mx8.counts[0] = g1;
}

// the same pairs as one bf16 word (the MXFP8 products' activations)
__global__ void rows_bf16_kernel(const float* __restrict__ x, int words, uint32_t* __restrict__ xh) {
    pdl_wait();
    pdl_launch_dependents();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= words) return;
    const int g = i >> 3, j = i & 7;
    const __nv_bfloat162 h = __floats2bfloat162_rn(x[(size_t) g * 16 + j], x[(size_t) g * 16 + j + 8]);
    xh[i] = *reinterpret_cast<const uint32_t*>(&h);
}

// Gate/up: below kWideGateUp pairs 32 gate and 32 up rows an item by 8 entries over four stages (twice the items: a
// small window's few experts still fill a card of many SMs) on the FP32 rows themselves, from there 64 + 64 rows by 16
// entries over three (a wide window reads an expert's rows once) on the rows kernel's f16 rows. Down (its K is two stages): 64 rows by 8 entries, or 128 rows by 16 from
// kWideDown pairs, where most experts have more than 8 entries.
using GateUpSmall = xt::TmaCfg<kHidden, 4, 8, 4, true, 256, 4>;
using GateUp = xt::TmaCfg<kHidden, 8, 16, 3>;
constexpr int kWideGateUp = 256;
// From kWideGateUp to kMidGateUp pairs the stages carry 512 values of k (288-byte row pieces stream faster than 144-byte
// ones; 32 + 32 rows by 16 entries over two stages fit the shared memory), past it the wide shape.
using GateUpMid = xt::TmaCfg<kHidden, 4, 16, 2, false, 512>;
constexpr int kMidGateUp = 1024;
using Down = xt::TmaCfg<kFf, 4, 8, 2, false, 256, 4>;
using DownWide = xt::TmaCfg<kFf, 8, 16, 2>;
constexpr int kWideDown = 1024;

// MXFP8 (expert_tile.cuh's kernels; rows twice NVFP4's bytes): below kMxNarrow pairs 64 weight rows an item by 8 entries
// over three stages (more items: a few experts' rows still fill the card), then 128 rows by 8, 128 rows by 16 over two
// stages from kMxMid, and 64 rows by 32 from kMxWide, where most experts have more than 16 entries.
constexpr int kMxNarrow = 24, kMxMid = 128, kMxWide = 1024;
template<int K> using MxNarrow = xt::Cfg<xt::kMxfp8, K, 8, 64, 3>;
template<int K> using MxSmall = xt::Cfg<xt::kMxfp8, K, 8, 128, 3>;
template<int K> using MxMid = xt::Cfg<xt::kMxfp8, K, 16, 128, 2>;
template<int K> using MxWide = xt::Cfg<xt::kMxfp8, K, 32, 64, 2>;

// down_kernel's finish, never run here (fin is false): the pairs' rows are the call's output
struct NoFinish {
    int* tickets = nullptr;
    __device__ int seg(int) const { return 0; }
    __device__ int target(int) const { return 0; }
    __device__ void finish(int, int, int, int) const {}
};

xt::Plan plan_of(const TilePlan& p) {
    xt::Plan x;
    x.ptr = p.ptr;
    x.start = p.start;
    x.n_groups = p.n_groups;
    x.dst = p.dst;
    x.tok = p.tok;
    return x;
}

NativeExpertLayout layout_of(const Experts& e) {
    NativeExpertLayout L;
    const bool mx = e.type == xt::kMxfp8;
    L.gu_type = L.d_type = L.up_type = mx ? xt::kMxfp8 : xt::kNvfp4;
    L.n_embd = e.hidden;
    L.n_ff = e.ff;
    L.gu_row = L.up_row = mx ? (size_t) e.hidden / 128 * 132 : (size_t) e.hidden / 64 * 36;
    L.d_row = mx ? (size_t) e.ff / 128 * 132 : (size_t) e.ff / 64 * 36;
    L.up_off = (size_t) e.ff * L.gu_row;
    L.down_off = 2 * L.up_off;
    // NVFP4: expert_scale reads the FP32 tail (moe_ffn.hpp's tail_offset) at bytes - 16; MXFP8 has none
    L.bytes = L.down_off + (size_t) e.hidden * L.d_row + (mx ? 0 : 16);
    return L;
}

// the kernel's shared memory set, once per device (grids of the call's work items: blocks past its tiles return)
template<class C>
void set_smem(const void* kern) {
    static thread_local int set_dev = -1;
    int dev = 0;
    cudaGetDevice(&dev);
    if (set_dev != dev) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
        set_dev = dev;
    }
}

template<class C>
void mx_gate_up_one(const Experts& e, const TilePlan& p, const uint16_t* xh, uint16_t* h, cudaStream_t s) {
    auto* kern = xt::gate_up_kernel<xt::kMxfp8, kHidden, C>;
    set_smem<C>((const void*) kern);
    const int items = xt::max_tiles(p.pairs, e.n_expert, C::TT) * (2 * kFf / C::ROWS);
    launch_pdl(kern, dim3((unsigned) items), dim3(C::NT), (size_t) C::SMEM, s, plan_of(p), layout_of(e), xh, h);
}

template<class C>
void mx_down_one(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, cudaStream_t s) {
    auto* kern = xt::down_kernel<xt::kMxfp8, kFf, C, NoFinish>;
    set_smem<C>((const void*) kern);
    const int items = xt::max_tiles(p.pairs, e.n_expert, C::TT) * (kHidden / C::ROWS);
    launch_pdl(kern, dim3((unsigned) items), dim3(C::NT), (size_t) C::SMEM, s, plan_of(p), layout_of(e), h, y, NoFinish{},
               false);
}

// the kernel's shared memory set and its persistent grid (resident blocks on every SM), once per device
template<class C, bool HAD = false>
int grid_of(const void* kern, int items) {
    static thread_local int set_dev = -1, resident = 0;
    int dev = 0;
    cudaGetDevice(&dev);
    if (set_dev != dev) {
        int sms = 0, per = 0;
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, kern, C::NT, C::SMEM);
        resident = sms * (per > 0 ? per : 1);
        set_dev = dev;
    }
    return items < resident ? items : resident;
}

template<class C>
int gate_up_items(const Experts& e, const TilePlan& p) { return xt::max_tiles(p.pairs, e.n_expert, C::TT) * (2 * kFf / C::ROWS); }

template<class C, bool HAD = false>
void gate_up_one(const Experts& e, const TilePlan& p, const void* xh, uint16_t* h, cudaStream_t s) {
    auto* kern = xt::gate_up_tma<kHidden, C, HAD>;
    launch_pdl(kern, dim3((unsigned) grid_of<C, HAD>((const void*) kern, gate_up_items<C>(e, p))), dim3(C::NT), (size_t) C::SMEM, s,
               plan_of(p), layout_of(e), xh, h);
}

void check_shape(const Experts& e, const TilePlan& p, const char* what) {
    if (e.hidden != kHidden || e.ff != kFf || e.n_expert > xt::kMaxGroups || p.pairs > kPlanMaxPairs ||
        (e.type != xt::kNvfp4 && e.type != xt::kMxfp8)) {
        aether::log::error("aether", "%s: type %d, hidden %d, width %d, %d experts, %d pairs (built for NVFP4 / MXFP8 %d x %d, "
                           "%d experts)", what, e.type, e.hidden, e.ff, e.n_expert, p.pairs, kHidden, kFf, xt::kMaxGroups);
        std::abort();
    }
}

}  // namespace

void gate_up_tile(const Experts& e, const TilePlan& p, const float* x, int rows, uint16_t* xh, uint16_t* h, void* stream) {
    if (p.pairs <= 0) return;
    check_shape(e, p, "moe gate_up_tile");
    const cudaStream_t s = (cudaStream_t) stream;
    if (e.type == xt::kMxfp8) {
        const int words = rows * kHidden / 2;
        launch_pdl(rows_bf16_kernel, dim3((unsigned) ((words + 255) / 256)), dim3(256), 0, s, x, words,
                   reinterpret_cast<uint32_t*>(xh));
        if (p.pairs < kMxNarrow) mx_gate_up_one<MxNarrow<kHidden>>(e, p, xh, h, s);
        else if (p.pairs < kMxMid) mx_gate_up_one<MxSmall<kHidden>>(e, p, xh, h, s);
        else if (p.pairs < kMxWide) mx_gate_up_one<MxMid<kHidden>>(e, p, xh, h, s);
        else mx_gate_up_one<MxWide<kHidden>>(e, p, xh, h, s);
        check("moe gate_up_tile");
        return;
    }
    const bool had16 = (e.hadamard == 16);
    if (p.pairs < kWideGateUp) {
        if (had16) gate_up_one<GateUpSmall, true>(e, p, x, h, s);
        else gate_up_one<GateUpSmall, false>(e, p, x, h, s);
    } else {
        if (had16) {
            const int groups = rows * (kHidden / 16);
            launch_pdl(rows_had16_kernel, dim3((unsigned) ((groups + 255) / 256)), dim3(256), 0, s, x, groups,
                       reinterpret_cast<uint32_t*>(xh));
        } else {
            const int words = rows * kHidden / 2;
            launch_pdl(rows_kernel, dim3((unsigned) ((words + 255) / 256)), dim3(256), 0, s, x, words,
                       reinterpret_cast<uint32_t*>(xh));
        }
        if (p.pairs <= kMidGateUp) gate_up_one<GateUpMid, false>(e, p, xh, h, s);
        else gate_up_one<GateUp, false>(e, p, xh, h, s);
    }
    check("moe gate_up_tile");
}

namespace {
template<class C>
void down_one(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, cudaStream_t s) {
    auto* kern = xt::down_tma<kFf, C>;
    const int items = xt::max_tiles(p.pairs, e.n_expert, C::TT) * (kHidden / C::ROWS);
    launch_pdl(kern, dim3((unsigned) grid_of<C>((const void*) kern, items)), dim3(C::NT), (size_t) C::SMEM, s, plan_of(p),
               layout_of(e), h, y);
}
}  // namespace

void down_tile(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, void* stream) {
    if (p.pairs <= 0) return;
    check_shape(e, p, "moe down_tile");
    if (e.type == xt::kMxfp8) {
        const cudaStream_t s = (cudaStream_t) stream;
        if (p.pairs < kMxNarrow) mx_down_one<MxNarrow<kFf>>(e, p, h, y, s);
        else if (p.pairs < kMxMid) mx_down_one<MxSmall<kFf>>(e, p, h, y, s);
        else if (p.pairs < kMxWide) mx_down_one<MxMid<kFf>>(e, p, h, y, s);
        else mx_down_one<MxWide<kFf>>(e, p, h, y, s);
        check("moe down_tile");
        return;
    }
    if (e.hadamard == 16) {
        const int groups = p.pairs * (kFf / 16);
        launch_pdl(h_pair_had16_kernel, dim3((unsigned) ((groups + 255) / 256)), dim3(256), 0, (cudaStream_t) stream,
                   reinterpret_cast<uint32_t*>(const_cast<uint16_t*>(h)), groups);
    }
    if (p.pairs < kWideDown) down_one<Down>(e, p, h, y, (cudaStream_t) stream);
    else down_one<DownWide>(e, p, h, y, (cudaStream_t) stream);
    check("moe down_tile");
}

void split_tile_plan(const TilePlan& in, const int32_t* ids, const uint8_t* is_mx8, int n_expert,
                     const SplitPlanOut& fp4_out, const SplitPlanOut& mx8_out, void* stream) {
    if (in.pairs <= 0) return;
    launch_pdl(split_tile_plan_kernel, dim3(1), dim3(1), 0, (cudaStream_t) stream, in.ptr, in.start, in.n_groups, in.dst,
               in.tok, ids, is_mx8, n_expert, fp4_out, mx8_out);
    check("moe split_tile_plan");
}

// ---- the peer tier's launches: any layout tile_layout_ok accepts, the cp.async kernels of expert_tile.cuh ----------------
namespace {

// the widths the launches are built for: {hidden, expert width}
constexpr int kInkWidth = 2304, kInkFf = 1152;

// The tile shapes by the call's pairs: the fewest take shallow 8-entry tiles, a few more deeper pipelines (NVFP4 gate/up) or
// wider items (MXFP8), more 16-entry tiles, a wide batch 32-entry tiles. Every shape gives an entry the same bits.
constexpr int kLNarrow = 24, kLSmall = 128, kLWide = 1024;
template<int TY, int K> using LNarrow = xt::Cfg<TY, K, 8, 64, 3>;
template<int TY, int K> using LSmall = xt::Cfg<TY, K, 8, TY == xt::kNvfp4 ? 64 : 128, 3>;
template<int TY, int K> using LSmallGu = xt::Cfg<TY, K, 8, TY == xt::kNvfp4 ? 64 : 128, TY == xt::kNvfp4 ? 8 : 3>;
template<int TY, int K> using LMid = xt::Cfg<TY, K, 16, 128, 2>;
template<int TY, int K> using LWide = xt::Cfg<TY, K, 32, TY == xt::kNvfp4 ? 128 : 64, 2>;

template<int TY, int KH, int KF, class C>
void layout_gate_up_one(const NativeExpertLayout& L, int n_expert, const TilePlan& p, const uint16_t* xh, uint16_t* h,
                        cudaStream_t s) {
    auto* kern = xt::gate_up_kernel<TY, KH, C>;
    set_smem<C>((const void*) kern);
    const int items = xt::max_tiles(p.pairs, n_expert, C::TT) * (2 * KF / C::ROWS);
    launch_pdl(kern, dim3((unsigned) items), dim3(C::NT), (size_t) C::SMEM, s, plan_of(p), L, xh, h);
}

template<int TY, int KH, int KF, class C>
void layout_down_one(const NativeExpertLayout& L, int n_expert, const TilePlan& p, const uint16_t* h, float* y, cudaStream_t s) {
    auto* kern = xt::down_kernel<TY, KF, C, NoFinish>;
    set_smem<C>((const void*) kern);
    const int items = xt::max_tiles(p.pairs, n_expert, C::TT) * (KH / C::ROWS);
    launch_pdl(kern, dim3((unsigned) items), dim3(C::NT), (size_t) C::SMEM, s, plan_of(p), L, h, y, NoFinish{}, false);
}

template<int TY, int KH, int KF>
void layout_gate_up_by_pairs(const NativeExpertLayout& L, int n_expert, const TilePlan& p, const uint16_t* xh, uint16_t* h,
                             cudaStream_t s) {
    if (p.pairs < kLNarrow) layout_gate_up_one<TY, KH, KF, LNarrow<TY, KH>>(L, n_expert, p, xh, h, s);
    else if (p.pairs < kLSmall) layout_gate_up_one<TY, KH, KF, LSmallGu<TY, KH>>(L, n_expert, p, xh, h, s);
    else if (p.pairs < kLWide) layout_gate_up_one<TY, KH, KF, LMid<TY, KH>>(L, n_expert, p, xh, h, s);
    else layout_gate_up_one<TY, KH, KF, LWide<TY, KH>>(L, n_expert, p, xh, h, s);
}

template<int TY, int KH, int KF>
void layout_down_by_pairs(const NativeExpertLayout& L, int n_expert, const TilePlan& p, const uint16_t* h, float* y,
                          cudaStream_t s) {
    if (p.pairs < kLNarrow) {   // the NVFP4 down's small shape is the narrow one
        if (TY == xt::kNvfp4) layout_down_one<TY, KH, KF, LSmall<TY, KF>>(L, n_expert, p, h, y, s);
        else layout_down_one<TY, KH, KF, LNarrow<TY, KF>>(L, n_expert, p, h, y, s);
    } else if (p.pairs < kLSmall) {
        layout_down_one<TY, KH, KF, LSmall<TY, KF>>(L, n_expert, p, h, y, s);
    } else if (p.pairs < kLWide) {
        layout_down_one<TY, KH, KF, LMid<TY, KF>>(L, n_expert, p, h, y, s);
    } else {
        layout_down_one<TY, KH, KF, LWide<TY, KF>>(L, n_expert, p, h, y, s);
    }
}

// rows_kernel / rows_bf16_kernel whose blocks past `rblocks` copy `n_words` words from src to dst instead
template<bool BF>
__global__ void rows_xh_copy_kernel(const float* __restrict__ x, int words, unsigned rblocks, const uint32_t* __restrict__ src,
                                    uint32_t* __restrict__ dst, int n_words, uint32_t* __restrict__ xh) {
    if (blockIdx.x >= rblocks) {
        const int w = (int) (blockIdx.x - rblocks) * blockDim.x + threadIdx.x;
        if (w < n_words) dst[w] = src[w];
        return;
    }
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= words) return;
    const int g = i >> 3, j = i & 7;
    uint32_t v;
    if constexpr (BF) {
        const __nv_bfloat162 h = __floats2bfloat162_rn(x[(size_t) g * 16 + j], x[(size_t) g * 16 + j + 8]);
        v = *reinterpret_cast<const uint32_t*>(&h);
    } else {
        const __half2 h = __floats2half2_rn(x[(size_t) g * 16 + j], x[(size_t) g * 16 + j + 8]);
        v = *reinterpret_cast<const uint32_t*>(&h);
    }
    xh[i] = v;
}

bool layout_dims_ok(const NativeExpertLayout& L) {
    return (L.n_embd == kHidden && L.n_ff == kFf) || (L.n_embd == kInkWidth && L.n_ff == kInkFf);
}

}  // namespace

bool tile_layout_ok(const NativeExpertLayout& L) {
    if ((L.gu_type != xt::kNvfp4 && L.gu_type != xt::kMxfp8) || L.up_type != L.gu_type || L.d_type != L.gu_type) return false;
    if (!layout_dims_ok(L) || L.gelu) return false;
    const bool mx = L.gu_type == xt::kMxfp8;
    const size_t gu = mx ? (size_t) L.n_embd / 128 * 132 : (size_t) L.n_embd / 64 * 36;
    const size_t d = mx ? (size_t) L.n_ff / 128 * 132 : (size_t) L.n_ff / 64 * 36;
    return L.gu_row == gu && L.up_row == gu && L.d_row == d && L.up_off == (size_t) L.n_ff * gu && L.down_off == 2 * L.up_off;
}

size_t tile_row_bytes(int64_t n_embd) { return (size_t) n_embd * 2; }

void rows_xh(const NativeExpertLayout& L, const float* x, int rows, uint16_t* xh, const void* src, void* dst, int n_words,
             void* stream) {
    const int words = rows * (int) L.n_embd / 2;
    const unsigned rblocks = (unsigned) ((words + 255) / 256), cblocks = (unsigned) ((n_words + 255) / 256);
    if (rblocks + cblocks == 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
    if (L.gu_type == xt::kMxfp8)
        rows_xh_copy_kernel<true><<<rblocks + cblocks, 256, 0, s>>>(x, words, rblocks, (const uint32_t*) src, (uint32_t*) dst,
                                                                    n_words, reinterpret_cast<uint32_t*>(xh));
    else
        rows_xh_copy_kernel<false><<<rblocks + cblocks, 256, 0, s>>>(x, words, rblocks, (const uint32_t*) src, (uint32_t*) dst,
                                                                     n_words, reinterpret_cast<uint32_t*>(xh));
    check("moe rows_xh");
}

void gate_up_layout(const NativeExpertLayout& L, int n_expert, const TilePlan& p, const uint16_t* xh, uint16_t* h, void* stream) {
    if (p.pairs <= 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
    const bool mx = L.gu_type == xt::kMxfp8, ink = L.n_embd == kInkWidth;
    if (mx) {
        if (ink) layout_gate_up_by_pairs<xt::kMxfp8, kInkWidth, kInkFf>(L, n_expert, p, xh, h, s);
        else layout_gate_up_by_pairs<xt::kMxfp8, kHidden, kFf>(L, n_expert, p, xh, h, s);
    } else {
        if (ink) layout_gate_up_by_pairs<xt::kNvfp4, kInkWidth, kInkFf>(L, n_expert, p, xh, h, s);
        else layout_gate_up_by_pairs<xt::kNvfp4, kHidden, kFf>(L, n_expert, p, xh, h, s);
    }
    check("moe gate_up_layout");
}

void down_layout(const NativeExpertLayout& L, int n_expert, const TilePlan& p, const uint16_t* h, float* y, void* stream) {
    if (p.pairs <= 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
    const bool mx = L.gu_type == xt::kMxfp8, ink = L.n_embd == kInkWidth;
    if (mx) {
        if (ink) layout_down_by_pairs<xt::kMxfp8, kInkWidth, kInkFf>(L, n_expert, p, h, y, s);
        else layout_down_by_pairs<xt::kMxfp8, kHidden, kFf>(L, n_expert, p, h, y, s);
    } else {
        if (ink) layout_down_by_pairs<xt::kNvfp4, kInkWidth, kInkFf>(L, n_expert, p, h, y, s);
        else layout_down_by_pairs<xt::kNvfp4, kHidden, kFf>(L, n_expert, p, h, y, s);
    }
    check("moe down_layout");
}

void warm_layout(const NativeExpertLayout& L, int n_expert, const TilePlan& p, uint16_t* xh, uint16_t* h, float* y, void* stream) {
    TilePlan w = p;
    for (const int pairs : {1, kLNarrow, kLSmall, kLWide}) {
        w.pairs = pairs;
        gate_up_layout(L, n_expert, w, xh, h, stream);
        down_layout(L, n_expert, w, h, y, stream);
    }
}

}  // namespace aether::kernels::moe
