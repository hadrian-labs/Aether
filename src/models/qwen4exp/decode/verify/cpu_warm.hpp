#pragma once

#include "common.hpp"
#include "aether/models/qwen4exp/decode/verify.hpp"
#include "aether/models/qwen4exp/decode/native_head.hpp"
#include "aether/kernels/cpu/expert.hpp"
#include "aether/models/qwen4exp/geometry.hpp"
#include "aether/kernels/cpu/pool.hpp"
#include <atomic>
#include <vector>

namespace aether::core {

// The CPU tier's cache warm-up.  After layer l's doorbell the parked pool workers score layer l + 1's router on layer
// l's FFN input (the ring's q8_1 rows; the router in 4-bit with one scale per 32 values, a prediction only: half the
// bytes of an 8-bit copy, so the scoring leaves more of the gap to the read), take every token's top k, rank the
// predicted experts only the CPU holds by their summed weight, and read the likeliest one into their caches.  The next
// batch stops the work; the experts are computed as before.
struct CpuWarm {
    std::vector<uint8_t> rq;  ///< [n_layers][n_expert][n_embd / 2]: per 32 values, value i in the low nibble of byte i
                              ///< and value i + 16 in its high nibble, each the code plus 8
    std::vector<float> rs;    ///< [n_layers][n_expert][n_embd / 32]
    static constexpr int kMaxBlobs = 4;
    int n_expert = 0, n_embd = 0, k = 0;
    size_t bytes = 0, down_off = 0, up_off = 0, gu_row = 0, d_row = 0;
    int n_ff = 0;
    ExpertSource* src = nullptr;
    aether::kernels::cpu::ExpertPool* pool = nullptr;
    // the job in flight
    int layer = 0, n_tok = 0;
    const uint8_t* xq = nullptr;                      ///< the ring's q8_1 rows, tokens back to back
    const uint8_t* xh = nullptr;                      ///< the ring's packed f16 rows (ptile mode), or null
    const int32_t* res0 = nullptr, *res1 = nullptr;   ///< the layer's CUDA0 / peer residency (res1 may be null)
    std::vector<float> logits;                        ///< [kVerifyDmMaxRows][n_expert]
    alignas(64) std::atomic<int> arrive{0};
    alignas(64) std::atomic<int> ready{0};
    const uint8_t* blobs[kMaxBlobs] = {};             ///< top predicted CPU experts to warm (up to 4)
    int n_blobs = 0;
    std::atomic<uint64_t> sink{0};
};

namespace verify_detail {
void warm_job(void* ctx, int w, int W, const std::atomic<bool>& stop);
bool router_codes(const WeightTable& wt, const ModelGeometry& g, std::vector<int8_t>* q8, std::vector<float>* s8,
                  std::vector<uint8_t>* q4, std::vector<float>* s4);
bool warm_router(const std::vector<int8_t>& q, const std::vector<float>& sc, int8_t** rq, float** rs);
}

}  // namespace aether::core
