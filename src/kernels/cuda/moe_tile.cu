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

// split a per-layer TilePlan into NVFP4 and MXFP8 sub-plans (256-thread block, warp-parallel prefix sum + scatter).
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
    if (blockIdx.x != 0) return;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int ng = *in_ng;

    __shared__ int ws_g0[8], ws_e0[8], ws_g1[8], ws_e1[8];
    __shared__ int ws_tot[4];

    int base_g0 = 0, base_e0 = 0, base_g1 = 0, base_e1 = 0;

    for (int gbase = 0; gbase < ng; gbase += 256) {
        const int g = gbase + tid;
        int i0 = 0, len = 0;
        bool is_m = false;
        unsigned long long ptr_val = 0ull;
        if (g < ng) {
            i0 = in_start[g];
            const int i1 = in_start[g + 1];
            if (i1 > i0) {
                len = i1 - i0;
                const int d0 = in_dst[i0];
                const int eid = ids[d0];
                is_m = (eid >= 0 && eid < n_expert && is_mx8[eid] != 0);
                ptr_val = in_ptr[g];
            }
        }

        const int dg0 = (!is_m && len > 0) ? 1 : 0;
        const int de0 = (!is_m) ? len : 0;
        const int dg1 = (is_m && len > 0) ? 1 : 0;
        const int de1 = (is_m) ? len : 0;

        int sg0 = dg0, se0 = de0, sg1 = dg1, se1 = de1;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int ng0 = __shfl_up_sync(0xffffffffu, sg0, off);
            const int ne0 = __shfl_up_sync(0xffffffffu, se0, off);
            const int ng1 = __shfl_up_sync(0xffffffffu, sg1, off);
            const int ne1 = __shfl_up_sync(0xffffffffu, se1, off);
            if (lane >= off) {
                sg0 += ng0;
                se0 += ne0;
                sg1 += ng1;
                se1 += ne1;
            }
        }

        if (lane == 31) {
            ws_g0[warp] = sg0;
            ws_e0[warp] = se0;
            ws_g1[warp] = sg1;
            ws_e1[warp] = se1;
        }
        __syncthreads();

        if (warp == 0) {
            int wg0 = (lane < 8) ? ws_g0[lane] : 0;
            int we0 = (lane < 8) ? ws_e0[lane] : 0;
            int wg1 = (lane < 8) ? ws_g1[lane] : 0;
            int we1 = (lane < 8) ? ws_e1[lane] : 0;
            const int orig_g0 = wg0, orig_e0 = we0, orig_g1 = wg1, orig_e1 = we1;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const int pg0 = __shfl_up_sync(0xffffffffu, wg0, off);
                const int pe0 = __shfl_up_sync(0xffffffffu, we0, off);
                const int pg1 = __shfl_up_sync(0xffffffffu, wg1, off);
                const int pe1 = __shfl_up_sync(0xffffffffu, we1, off);
                if (lane >= off) {
                    wg0 += pg0;
                    we0 += pe0;
                    wg1 += pg1;
                    we1 += pe1;
                }
            }
            if (lane < 8) {
                ws_g0[lane] = wg0 - orig_g0;
                ws_e0[lane] = we0 - orig_e0;
                ws_g1[lane] = wg1 - orig_g1;
                ws_e1[lane] = we1 - orig_e1;
            }
            if (lane == 7) {
                ws_tot[0] = wg0;
                ws_tot[1] = we0;
                ws_tot[2] = wg1;
                ws_tot[3] = we1;
            }
        }
        __syncthreads();

        if (len > 0) {
            if (is_m) {
                const int og1 = base_g1 + ws_g1[warp] + (sg1 - dg1);
                const int oe1 = base_e1 + ws_e1[warp] + (se1 - de1);
                mx8.ptr[og1] = ptr_val;
                mx8.start[og1] = oe1;
                for (int k = 0; k < len; ++k) {
                    mx8.dst[oe1 + k] = in_dst[i0 + k];
                    mx8.tok[oe1 + k] = in_tok[i0 + k];
                }
            } else {
                const int og0 = base_g0 + ws_g0[warp] + (sg0 - dg0);
                const int oe0 = base_e0 + ws_e0[warp] + (se0 - de0);
                fp4.ptr[og0] = ptr_val;
                fp4.start[og0] = oe0;
                for (int k = 0; k < len; ++k) {
                    fp4.dst[oe0 + k] = in_dst[i0 + k];
                    fp4.tok[oe0 + k] = in_tok[i0 + k];
                }
            }
        }

        base_g0 += ws_tot[0];
        base_e0 += ws_tot[1];
        base_g1 += ws_tot[2];
        base_e1 += ws_tot[3];
        if (gbase + 256 < ng) __syncthreads();
    }

    if (tid == 0) {
        fp4.start[base_g0] = base_e0;
        fp4.counts[0] = base_g0;
        mx8.start[base_g1] = base_e1;
        mx8.counts[0] = base_g1;
    }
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
template<class C, bool HAD = false>
void down_one(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, cudaStream_t s) {
    auto* kern = xt::down_tma<kFf, C, HAD>;
    const int items = xt::max_tiles(p.pairs, e.n_expert, C::TT) * (kHidden / C::ROWS);
    launch_pdl(kern, dim3((unsigned) grid_of<C, HAD>((const void*) kern, items)), dim3(C::NT), (size_t) C::SMEM, s, plan_of(p),
               layout_of(e), h, y);
}
}  // namespace

void down_tile(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, void* stream) {
    if (p.pairs <= 0) return;
    check_shape(e, p, "moe down_tile");
    const cudaStream_t s = (cudaStream_t) stream;
    if (e.type == xt::kMxfp8) {
        if (p.pairs < kMxNarrow) mx_down_one<MxNarrow<kFf>>(e, p, h, y, s);
        else if (p.pairs < kMxMid) mx_down_one<MxSmall<kFf>>(e, p, h, y, s);
        else if (p.pairs < kMxWide) mx_down_one<MxMid<kFf>>(e, p, h, y, s);
        else mx_down_one<MxWide<kFf>>(e, p, h, y, s);
        check("moe down_tile");
        return;
    }
    const bool had16 = (e.hadamard == 16);
    if (p.pairs < kWideDown) {
        if (had16) down_one<Down, true>(e, p, h, y, s);
        else down_one<Down, false>(e, p, h, y, s);
    } else {
        if (had16) {
            const int groups = p.pairs * (kFf / 16);
            launch_pdl(h_pair_had16_kernel, dim3((unsigned) ((groups + 255) / 256)), dim3(256), 0, s,
                       reinterpret_cast<uint32_t*>(const_cast<uint16_t*>(h)), groups);
        }
        down_one<DownWide, false>(e, p, h, y, s);
    }
    check("moe down_tile");
}

void split_tile_plan(const TilePlan& in, const int32_t* ids, const uint8_t* is_mx8, int n_expert,
                     const SplitPlanOut& fp4_out, const SplitPlanOut& mx8_out, void* stream) {
    if (in.pairs <= 0) return;
    launch_pdl(split_tile_plan_kernel, dim3(1), dim3(256), 0, (cudaStream_t) stream, in.ptr, in.start, in.n_groups, in.dst,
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
