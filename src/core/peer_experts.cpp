// src/core/peer_experts.cpp - see include/aether/core/peer_experts.hpp.
#include "aether/core/gpu_mem_info.hpp"
#include "aether/core/load_progress.hpp"
#include "aether/core/peer_experts.hpp"
#include "aether/core/window_clock.hpp"

#include "aether/kernels/cpu/exl3_cpu.hpp"
#include "aether/kernels/cpu/expert_layout.hpp"
#include "aether/kernels/elementwise.hpp"
#include "aether/kernels/iq_kernels.hpp"
#include "aether/kernels/moe_ffn.hpp"
#include "aether/kernels/native_mmvq.hpp"
#include "aether/kernels/quantize_act.hpp"
#include "aether/kernels/wait_abort.hpp"
#include "aether/platform/compiler.hpp"

#include <algorithm>
#include <atomic>
#include <limits>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <stdexcept>
#include "aether/log.hpp"

namespace aether::core {

static bool g_peer_portable = false;
void set_peer_portable(bool on) { g_peer_portable = on; }
bool peer_portable() { return g_peer_portable; }

namespace {

constexpr int64_t kMetaMax = 1024;      // the most entries a tier can be asked to take (set_capacity)
int64_t g_cap = aether::kernels::cpu::MAXT * 16;   // entries per layer: MAXT tokens x up to 16 routed experts, unless the model asks for more

struct Meta {                           // one block, uploaded with one copy per layer
    unsigned long long ptr[kMetaMax];
    int32_t start[kMetaMax + 1];
    int32_t dst[kMetaMax];
    int32_t tok[kMetaMax];
    int32_t count[4];                   // [0] groups, [1] entries
    int32_t out_row[kMetaMax];          // multi-GPU: compact row -> entry row in the host `out`
};

// Compact packed Meta view inside h_meta_ / d_meta_ / h_fplan_ / d_fplan_ sized to `cap = n_tok * k`:
// [count[4] (0..3) | ptr[cap] (4..4+2*cap-1) | start[cap+1] | dst[cap] | tok[cap] | out_row[cap]]
// Cuts PCIe plan upload from 24,596 B -> 164..884 B (28x-150x smaller!) and puts count[0..3] at word 0.
struct CompactMeta {
    int32_t cap = 0;
    int32_t ptr_off = 4;
    int32_t start_off = 4;
    int32_t dst_off = 4;
    int32_t tok_off = 4;
    int32_t out_row_off = 4;
    int32_t total_words = 5;

    static CompactMeta make(int64_t cap_in) {
        CompactMeta cm;
        cm.cap = (int32_t) std::max<int64_t>(1, cap_in);
        cm.ptr_off = 4;
        cm.start_off = cm.ptr_off + 2 * cm.cap;
        cm.dst_off = cm.start_off + cm.cap + 1;
        cm.tok_off = cm.dst_off + cm.cap;
        cm.out_row_off = cm.tok_off + cm.cap;
        cm.total_words = cm.out_row_off + cm.cap;
        return cm;
    }
    int32_t* count(void* base) const { return (int32_t*) base; }
    unsigned long long* ptr(void* base) const { return (unsigned long long*) ((uint32_t*) base + ptr_off); }
    int32_t* start(void* base) const { return (int32_t*) ((uint32_t*) base + start_off); }
    int32_t* dst(void* base) const { return (int32_t*) ((uint32_t*) base + dst_off); }
    int32_t* tok(void* base) const { return (int32_t*) ((uint32_t*) base + tok_off); }
    int32_t* out_row(void* base) const { return (int32_t*) ((uint32_t*) base + out_row_off); }
};
static_assert((4 + 6 * kMetaMax + 1) * 4 <= sizeof(Meta), "CompactMeta fits inside Meta");

/// Switches the calling thread to `dev` and back.  The engine's own thread lives on device 0.
struct On {
    int prev = 0;
    explicit On(int dev) { cudaGetDevice(&prev); if (prev != dev) cudaSetDevice(dev); }
    ~On() { int cur = 0; cudaGetDevice(&cur); if (cur != prev) cudaSetDevice(prev); }
};

/// Bytes of one token's activation row on the card: the q8_1 blocks, or the tile products' f16 / bf16 values (the wider).
size_t act_row_bytes(int64_t n_embd) {
    return std::max<size_t>((size_t) (n_embd / 32) * 36, aether::kernels::moe::tile_row_bytes(n_embd));
}

/// Whether the current device runs the tile products for L: the tiles are built for Blackwell (an Ada peer keeps q8_1).
bool tile_layer(const aether::kernels::NativeExpertLayout& L) {
    if (!aether::kernels::moe::tile_layout_ok(L)) return false;
    int dev = 0, major = 0;
    return cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
           major >= 12;
}

/// A layer's experts for the plan block `dm` (device): the tile products on rows in `xh`, h in `scratch`, rows into `out`.
void tile_experts(const aether::kernels::NativeExpertLayout& L, int n_expert, const Meta* dm, int pairs, const void* xh,
                  void* scratch, float* out, cudaStream_t s) {
    namespace moe = aether::kernels::moe;
    const moe::TilePlan p{dm->ptr, dm->start, dm->count, dm->dst, dm->tok, pairs};
    moe::gate_up_layout(L, n_expert, p, static_cast<const uint16_t*>(xh), static_cast<uint16_t*>(scratch), s);
    moe::down_layout(L, n_expert, p, static_cast<const uint16_t*>(scratch), out, s);
}

bool ck(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("peer experts: ") + what + ": " + cudaGetErrorString(e);
    return false;
}

}  // namespace

PeerExperts::~PeerExperts() { close(); }

void PeerExperts::close() {
    if (wake_thread_.joinable()) wake_thread_.join();
    if (device_ < 0) return;
    {
        std::string e;
        raise(0, nullptr, nullptr, e);   // an armed share's wait ends
        On on(device_);
        if (stream_) cudaStreamSynchronize(stream_);
        if (refill_) cudaStreamSynchronize(refill_);
        cache_.close();
        if (d_x_) cudaFree(d_x_);
        if (d_out_) cudaFree(d_out_);
        if (d_meta_) cudaFree(d_meta_);
        if (d_q8_) cudaFree(d_q8_);
        if (d_scratch_) cudaFree(d_scratch_);
        if (h_x_) cudaFreeHost(h_x_);
        if (h_out_) cudaFreeHost(h_out_);
        if (h_meta_) cudaFreeHost(h_meta_);
        if (go_) cudaFreeHost(go_);
        if (refill_ev_) cudaEventDestroy(refill_ev_);
        if (evict_ev_) cudaEventDestroy(evict_ev_);
        if (stream_) cudaStreamDestroy(stream_);
        if (refill_) cudaStreamDestroy(refill_);
        for (cudaEvent_t e : marks_) cudaEventDestroy(e);
        if (fetch_) cudaStreamSynchronize(fetch_);
        if (scratch_base_) cudaFree(scratch_base_);
        if (d_fplan_) cudaFree(d_fplan_);
        if (h_fplan_) cudaFreeHost(h_fplan_);
        if (fetch_ev_) cudaEventDestroy(fetch_ev_);
        if (fetch_) cudaStreamDestroy(fetch_);
    }
    scratch_base_ = nullptr;
    scratch_.clear();
    scratch_used_ = 0;
    fetch_ = nullptr;
    fetch_ev_ = nullptr;
    h_fplan_ = fplan_map_ = d_fplan_ = nullptr;
    fetched_groups_ = fetched_rows_ = 0;
    marks_.clear();
    marks_made_ = 0;
    d_x_ = d_out_ = h_x_ = h_out_ = nullptr;
    d_meta_ = h_meta_ = d_scratch_ = nullptr;
    d_q8_ = nullptr;
    stream_ = refill_ = nullptr;
    refill_ev_ = evict_ev_ = nullptr;
    fsrc_ = nullptr;
    rows_map_ = nullptr;
    meta_map_ = nullptr;
    x_host_ = nullptr;
    x_map_ = nullptr;
    xq_host_ = nullptr;
    xq_map_ = nullptr;
    armed_cap_ = 0;
    go_ = go_map_ = nullptr;
    go_seq_ = 0;
    queued_ = false;
    loaded_.clear();
    evicting_.clear();
    pending_.clear();
    loaned_ = 0;
    refill_skips_ = {};
    device_ = -1;
}

namespace {

size_t g_min_scratch = 0;

size_t scratch_bytes(int64_t n_ff) {
    return std::max<size_t>(g_min_scratch, aether::kernels::native_expert_scratch_bytes(g_cap, n_ff));
}

}  // namespace

void PeerExperts::set_min_scratch(size_t bytes) { g_min_scratch = bytes; }
void PeerExperts::set_capacity(int64_t entries) { g_cap = std::min<int64_t>(std::max<int64_t>(g_cap, entries), kMetaMax); }
int64_t PeerExperts::capacity() { return g_cap; }

uint64_t PeerExperts::device_overhead_bytes(int64_t n_embd, int64_t n_ff) {
    return (uint64_t) scratch_bytes(n_ff) + (uint64_t) g_cap * n_embd * sizeof(float) * 2 + sizeof(Meta) +
           (uint64_t) g_cap * act_row_bytes(n_embd);
}

bool PeerExperts::open(int device, const std::vector<std::pair<int32_t, int32_t>>& ranked, const ExpertCache& primary,
                       ExpertSource& src, int64_t n_layers, int64_t n_expert, int64_t n_embd, int64_t n_ff, int reserve_mib,
                       int64_t max_slots, LoadPlan& reads, std::string& err) {
    if (!prepare(device, src, n_layers, n_expert, n_embd, n_ff, err)) return false;
    // the pairs the primary does not hold, in rank order, as many as fit
    On on(device);
    size_t free_b = 0, total_b = 0;
    if (!ck(aether::core::gpu_mem_info(&free_b, &total_b), "cudaMemGetInfo", err)) { close(); return false; }
    const uint64_t reserve = (uint64_t) std::max(reserve_mib, 128) << 20;
    const uint64_t budget = free_b > reserve ? free_b - reserve : 0;
    std::vector<std::pair<int32_t, int32_t>> pick;
    uint64_t used = 0;
    const auto& lay = aether::kernels::cpu::expert_layout();
    for (const auto& pr : ranked) {
        if (primary.slot_of(pr.first, pr.second) >= 0) continue;
        // Mixed v8 FP4+MX8 peer tiles run high-occupancy NVFP4; keep MXFP8 experts on primary/CPU.
        if (lay.is_per_expert_fp4_mx8(pr.first) && lay.gu_type(pr.first, pr.second) == 46) continue;
        const uint64_t b256 = slot_bytes(pr.first, pr.second);
        if (used + b256 > budget) break;
        if (max_slots > 0 && (int64_t) pick.size() >= max_slots) break;
        used += b256;
        pick.push_back(pr);
    }
    return fill(pick, reads, err);
}

uint64_t PeerExperts::slot_bytes(int64_t layer) {
    const auto& lay = aether::kernels::cpu::expert_layout();
    const uint64_t b = lay.blob_bytes(layer);
    return lay.native ? (b + 255) / 256 * 256 : lay.max_blob;
}

uint64_t PeerExperts::slot_bytes(int64_t layer, int64_t expert) {
    const auto& lay = aether::kernels::cpu::expert_layout();
    const uint64_t b = lay.blob_size(layer, expert);
    return lay.native ? (b + 255) / 256 * 256 : lay.max_blob;
}

bool PeerExperts::prepare(int device, ExpertSource& src, int64_t n_layers, int64_t n_expert, int64_t n_embd, int64_t n_ff,
                          std::string& err) {
    close();
    // the peer path feeds q8_1 activations and has no EXL3 kernels (the load refuses these packs earlier)
    for (const auto& f : aether::kernels::cpu::expert_layout().fmt)
        if (aether::kernels::cpu::exl3_supported(f.gu_type) || aether::kernels::cpu::exl3_supported(f.d_type) ||
            aether::kernels::cpu::stq_pair_supported(f.gu_type) || aether::kernels::cpu::stq_pair_supported(f.d_type)) {
            err = "peer experts: EXL3/STQ experts are not supported (use single GPU or --gpu-mode split)";
            return false;
        }
    int count = 0;
    if (!ck(cudaGetDeviceCount(&count), "cudaGetDeviceCount", err)) return false;
    if (device < 1 || device >= count) {
        err = "peer experts: CUDA device " + std::to_string(device) + " is not visible (" + std::to_string(count) +
              " devices; set CUDA_VISIBLE_DEVICES)";
        return false;
    }
    n_layers_ = n_layers;
    n_expert_ = n_expert;
    n_embd_ = n_embd;
    src_ = &src;
    res_.assign((size_t) (n_layers * n_expert), kNotResident);
    hold_.assign((size_t) (n_layers * n_expert), 0);
    On on(device);
    device_ = device;
    // scratch first, so the slots take what is really left
    const size_t scratch = scratch_bytes(n_ff);
    const bool alloc_ok =
        ck(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "stream", err) &&
        ck(cudaStreamCreateWithFlags(&refill_, cudaStreamNonBlocking), "refill stream", err) &&
        ck(cudaEventCreateWithFlags(&refill_ev_, cudaEventDisableTiming), "event", err) &&
        ck(cudaEventCreateWithFlags(&evict_ev_, cudaEventDisableTiming), "event", err) &&
        ck(cudaHostAlloc((void**) &h_x_, (size_t) g_cap * n_embd * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped), "input staging", err) &&
        ck(cudaHostAlloc((void**) &h_out_, (size_t) g_cap * n_embd * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped), "result staging", err) &&
        ck(cudaHostAlloc(&h_meta_, sizeof(Meta), cudaHostAllocPortable | cudaHostAllocMapped), "plan staging", err) &&
        ck(cudaMalloc((void**) &d_x_, (size_t) g_cap * n_embd * sizeof(float)), "input", err) &&
        ck(cudaMalloc((void**) &d_out_, (size_t) g_cap * n_embd * sizeof(float)), "result", err) &&
        ck(cudaMalloc(&d_meta_, sizeof(Meta)), "plan", err) &&
        ck(cudaMalloc((void**) &d_q8_, (size_t) g_cap * act_row_bytes(n_embd)), "activations", err) &&
        ck(cudaMalloc(&d_scratch_, scratch), "scratch", err);
    if (!alloc_ok) { close(); return false; }
    return true;
}

bool PeerExperts::open_plain(int device, int64_t n_layers, int64_t n_expert, int64_t n_embd, int64_t n_ff, float* rows,
                             std::string& err) {
    close();
    n_layers_ = n_layers;
    n_expert_ = n_expert;
    n_embd_ = n_embd;
    res_.assign((size_t) (n_layers * n_expert), kNotResident);
    hold_.assign((size_t) (n_layers * n_expert), 0);
    On on(device);
    device_ = device;
    aether::kernels::wait_abort_init();
    const size_t row_bytes = (size_t) n_embd * sizeof(float);
    constexpr int kMarks = 256;   // marks outstanding at once: a few exchanges per layer of two windows
    marks_.assign(kMarks, nullptr);
    bool made = true;
    for (cudaEvent_t& e : marks_) made = made && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess;
    const bool ok =
        ck(made ? cudaSuccess : cudaErrorMemoryAllocation, "exchange marks", err) &&
        ck(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "stream", err) &&
        ck(cudaStreamCreateWithFlags(&refill_, cudaStreamNonBlocking), "read stream", err) &&
        ck(rows ? cudaHostGetDevicePointer((void**) &rows_map_, rows, 0) : cudaSuccess, "mapped rows", err) &&
        ck(cudaHostAlloc(&h_meta_, sizeof(Meta), cudaHostAllocPortable | cudaHostAllocMapped), "plan staging", err) &&
        ck(cudaHostGetDevicePointer(&meta_map_, h_meta_, 0), "mapped plan", err) &&
        ck(cudaHostAlloc((void**) &go_, 64, cudaHostAllocPortable | cudaHostAllocMapped), "plan word", err) &&
        ck(cudaHostGetDevicePointer((void**) &go_map_, go_, 0), "mapped plan word", err) &&
        ck(cudaMalloc(&d_meta_, sizeof(Meta)), "plan", err) &&
        ck(cudaMalloc((void**) &d_x_, row_bytes * g_cap), "input", err) &&
        ck(cudaMalloc((void**) &d_out_, row_bytes * g_cap), "rows", err) &&
        ck(cudaMalloc((void**) &d_q8_, (size_t) g_cap * act_row_bytes(n_embd)), "activation rows", err) &&
        ck(cudaMalloc(&d_scratch_, aether::kernels::native_expert_scratch_bytes((int) g_cap, n_ff)), "scratch", err);
    if (!ok) {
        close();
        return false;
    }
    std::memset(go_, 0, 64);   // the word, and the empty plan a layout's first run reads
    return true;
}

uint64_t PeerExperts::room() const {
    On on(device_);
    size_t free_b = 0, total_b = 0;
    return aether::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess ? (uint64_t) free_b : 0;
}

bool PeerExperts::open_slots(const std::vector<int64_t>& slot_bytes, std::string& err) {
    On on(device_);
    if (!cache_.open_sized(slot_bytes, n_layers_, n_expert_, err)) return false;
    return ck(cudaDeviceSynchronize(), "slots", err);
}

void PeerExperts::exchange_slot(int32_t slot, uint8_t* out, const uint8_t* in, uint64_t bytes) {
    slot_out(slot, out, 0, bytes);
    slot_in(slot, in, 0, bytes);
}

void PeerExperts::slot_out(int32_t slot, uint8_t* out, uint64_t off, uint64_t n) {
    On on(device_);
    cudaMemcpyAsync(out + off, cache_.device_slot(slot) + off, n, cudaMemcpyDeviceToHost, refill_);
}

void PeerExperts::slot_in(int32_t slot, const uint8_t* in, uint64_t off, uint64_t n) {
    On on(device_);
    cudaMemcpyAsync(const_cast<uint8_t*>(cache_.device_slot(slot)) + off, in + off, n, cudaMemcpyHostToDevice, refill_);
}

int64_t PeerExperts::mark_in() {
    if (marks_.empty()) return -1;
    On on(device_);
    cudaEventRecord(marks_[(size_t) (marks_made_ % (int64_t) marks_.size())], refill_);
    return marks_made_++;
}

void PeerExperts::copies_after(cudaEvent_t ev) {
    On on(device_);
    cudaStreamWaitEvent(refill_, ev, 0);
}

bool PeerExperts::read_wait(std::string& err) {
    On on(device_);
    window_clock::Timer t(window_clock::Part::gpu_wait);
    return ck(cudaStreamSynchronize(refill_), "reading experts", err);
}

bool PeerExperts::read_until(int64_t m, std::string& err) {
    if (m < 0 || m + (int64_t) marks_.size() <= marks_made_) return read_wait(err);   // no mark, or its event was taken again
    On on(device_);
    window_clock::Timer t(window_clock::Part::gpu_wait);
    return ck(cudaEventSynchronize(marks_[(size_t) (m % (int64_t) marks_.size())]), "reading experts", err);
}

bool PeerExperts::prepare_for_copy_pump(std::string& err) {
    if (armed_) { err = "peer experts: previous share is still armed before copy pump"; return false; }
    return !queued_ || idle(err);
}

bool PeerExperts::fill(const std::vector<std::pair<int32_t, int32_t>>& pick, LoadPlan& reads, std::string& err) {
    const auto& lay = aether::kernels::cpu::expert_layout();
    const int device = device_;
    const int64_t n_layers = n_layers_, n_expert = n_expert_;
    ExpertSource& src = *src_;
    On on(device);
    if (pick.empty()) { err = "peer experts: no room or no expert left for the peer"; close(); return false; }
    std::vector<int64_t> sizes;
    for (const auto& pr : pick) sizes.push_back((int64_t) lay.blob_size(pr.first, pr.second));
    // in segments, so a sleep can give the slots' VRAM back and take it again at the same addresses
    cache_.set_segment_bytes(512ll << 20);
    const bool opened = lay.native ? cache_.open_sized(sizes, n_layers, n_expert, err)
                                   : cache_.open((int64_t) pick.size(), n_layers, n_expert, (int64_t) lay.max_blob, err);
    if (!opened) { err = "peer experts: " + err; close(); return false; }
    // open() zeroes the arena with cudaMemset on the legacy stream, which is not ordered against the non-blocking
    // refill stream: wait for it, or the zeroing can land on top of the fills
    if (!ck(cudaDeviceSynchronize(), "arena zeroing", err)) { close(); return false; }
    std::vector<int32_t> pick_slots(pick.size());
    for (size_t i = 0; i < pick.size(); ++i) {
        const auto& pr = pick[i];
        const int32_t slot = cache_.admit(pr.first, pr.second);
        if (slot < 0) {
            err = "peer experts: fill failed: no slot";
            close();
            return false;
        }
        pick_slots[i] = slot;
        res_[(size_t) (pr.first * n_expert + pr.second)] = slot;
    }
    if (!plan_cache_slots(reads, src, cache_, device, pick.data(), pick_slots.data(), (int64_t) pick.size(), err)) {
        err = "peer experts: fill failed: " + err;
        close();
        return false;
    }
    first_ = pick.front();
    resident_ = (int64_t) pick.size();
    return true;
}

bool PeerExperts::verify_fill(std::string& err) {
    const auto& lay = aether::kernels::cpu::expert_layout();
    On on(device_);
    if (!cache_.verify_slot(res_[(size_t) (first_.first * n_expert_ + first_.second)], src_->blob(first_.first, first_.second), err,
                            (int64_t) lay.blob_size(first_.first, first_.second))) {
        err = "peer experts: " + err;
        return false;
    }
    return true;
}

bool PeerExperts::launch(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok, int64_t k,
                         const int32_t* kind, std::string& err, float* out) {
    const auto& lay = aether::kernels::cpu::expert_layout();
    if (!lay.native) {
        err = "peer experts: only native packs are supported";
        return false;
    }
    const auto& f = lay.fmt[(size_t) layer];
    auto L = aether::kernels::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff, f.swiglu_limit, f.up_type);
    L.gate_softcap = f.gate_softcap;
    L.up_softcap = f.up_softcap;
    L.gelu = f.gelu;
    return launch_layout(layer, L, x, ids, n_tok, k, kind, err, out);
}

bool PeerExperts::plan(int64_t layer, const int32_t* ids, int64_t n_tok, int64_t k, const int32_t* kind, int& groups,
                       int& rows, std::string& err, int64_t compact_cap) {
    row_of_.clear();
    groups = rows = 0;
    const int64_t n = n_tok * k;
    bool ok = n <= g_cap;
    if (!ok) err = "peer experts: window too large";
    unsigned long long* m_ptr = nullptr;
    int32_t *m_start = nullptr, *m_dst = nullptr, *m_tok = nullptr, *m_count = nullptr, *m_out_row = nullptr;
    if (compact_cap > 0) {
        const CompactMeta cm = CompactMeta::make(compact_cap);
        m_ptr = cm.ptr(h_meta_);
        m_start = cm.start(h_meta_);
        m_dst = cm.dst(h_meta_);
        m_tok = cm.tok(h_meta_);
        m_count = cm.count(h_meta_);
        m_out_row = cm.out_row(h_meta_);
    } else {
        Meta& m = *(Meta*) h_meta_;
        m_ptr = m.ptr;
        m_start = m.start;
        m_dst = m.dst;
        m_tok = m.tok;
        m_count = m.count;
        m_out_row = m.out_row;
    }
    // distinct experts in routing order; each one's entries become compact rows
    for (int64_t i = 0; ok && kind && i < n; ++i) {
        if (kind[i] != 2) continue;
        bool seen = false;
        for (int64_t j = 0; j < i; ++j)
            if (kind[j] == 2 && ids[j] == ids[i]) { seen = true; break; }
        if (seen) continue;
        const int32_t slot = res_[(size_t) (layer * n_expert_ + ids[i])];
        if (slot < 0) {
            err = "peer experts: an entry was planned for the peer but is not resident";
            ok = false;
            groups = rows = 0;
            row_of_.clear();
            break;
        }
        m_ptr[groups] = (unsigned long long) cache_.device_slot(slot);
        m_start[groups] = rows;
        for (int64_t j = i; j < n; ++j)
            if (kind[j] == 2 && ids[j] == ids[i]) {
                m_dst[rows] = rows;
                m_tok[rows] = (int32_t) (j / k);
                m_out_row[rows] = (int32_t) j;
                row_of_.push_back((int32_t) j);
                ++rows;
            }
        ++groups;
    }
    m_start[groups] = rows;
    m_count[0] = groups;
    m_count[1] = rows;
    m_count[2] = 0;
    m_count[3] = groups;
    experts_ += groups;
    entries_ += rows;
    return ok;
}

namespace {

/// Whether two layouts run the same grouped kernels.
bool same_kernels(const aether::kernels::NativeExpertLayout& a, const aether::kernels::NativeExpertLayout& b) {
    return a.gu_type == b.gu_type && a.up_type == b.up_type && a.d_type == b.d_type && a.n_embd == b.n_embd &&
           a.n_ff == b.n_ff && (a.swiglu_limit > 0.0f) == (b.swiglu_limit > 0.0f) &&
           (a.gate_softcap > 0.0f) == (b.gate_softcap > 0.0f) && a.gelu == b.gelu;
}

}  // namespace

bool PeerExperts::arm(const kernels::NativeExpertLayout& L, const float* x, int64_t n_tok, int64_t k, int64_t grid_groups,
                      std::string& err, const void* xq) {
    if (armed_ && !raise(0, nullptr, nullptr, err)) return false;
    if (queued_ && !idle(err)) return false;   // the last share has read its plan and its scratch slots
    scratch_used_ = 0;
    fetched_groups_ = fetched_rows_ = 0;
    const int64_t cap = n_tok * k;
    if (cap <= 0 || cap > g_cap) { err = "peer experts: window too large"; return false; }
    On on(device_);
    const cudaStream_t s = stream_;
    if (x != x_host_) {
        if (!ck(cudaHostGetDevicePointer((void**) &x_map_, const_cast<float*>(x), 0), "mapped activations", err)) return false;
        x_host_ = x;
    }
    const bool use_tile = tile_layer(L);
    const bool use_q8 = !use_tile && xq != nullptr && (n_embd_ % 32 == 0);
    if (use_q8 && xq != xq_host_) {
        if (!ck(cudaHostGetDevicePointer((void**) &xq_map_, const_cast<void*>(xq), 0), "mapped q8 activations", err)) return false;
        xq_host_ = xq;
    }
    const CompactMeta cm = CompactMeta::make(cap);
    // a lazy module load of a kernel queued behind the word would wait for the card, and the card for the word: a
    // layout's kernels first run once over an empty plan (mapped words left 0)
    if (std::none_of(loaded_.begin(), loaded_.end(), [&](const kernels::NativeExpertLayout& o) { return same_kernels(o, L); })) {
        const int32_t* none = (const int32_t*) (go_map_ + 8);
        if (use_tile) {
            aether::kernels::moe::rows_xh(L, x_map_, 1, (uint16_t*) d_q8_, nullptr, nullptr, 0, s);
            const aether::kernels::moe::TilePlan w{cm.ptr(d_meta_), none, none, cm.dst(d_meta_), cm.tok(d_meta_), 1};
            aether::kernels::moe::warm_layout(L, (int) n_expert_, w, (uint16_t*) d_q8_, (uint16_t*) d_scratch_, d_out_, s);
        } else {
            if (use_q8)
                aether::kernels::copy_q8_1_and_meta_if_active(xq_map_, d_q8_, 1, meta_map_, d_meta_, 4, none, cm.count(d_meta_), s);
            else
                aether::kernels::quantize_q8_1_rows_copy(x_map_, 1, n_embd_, d_q8_, nullptr, nullptr, 0, s);
            aether::kernels::native_expert_grouped(L, cm.ptr(d_meta_), none, none, cm.dst(d_meta_), cm.tok(d_meta_), 1, 1,
                                                   d_q8_, d_scratch_, d_out_, s, 1);
        }
        aether::kernels::scatter_rows_f32(d_out_, rows_map_, cm.out_row(d_meta_), 1, n_embd_, s, none);
        loaded_.push_back(L);
    }
    // x / xq (pinned, portable, mapped) and the compact plan are read where they are, so the share never waits behind
    // a slot copy on the card's copy engines; when groups + fetched_groups == 0, copy_q8_1_and_meta_if_active skips
    // reading both arrays over PCIe completely.
    aether::kernels::wait_word(go_map_, ++go_seq_, s);
    if (use_tile) {
        aether::kernels::moe::rows_xh(L, x_map_, (int) n_tok, (uint16_t*) d_q8_, meta_map_, d_meta_, cm.total_words, s);
        const aether::kernels::moe::TilePlan p{cm.ptr(d_meta_), cm.start(d_meta_), cm.count(d_meta_),
                                               cm.dst(d_meta_), cm.tok(d_meta_), (int) cap};
        aether::kernels::moe::gate_up_layout(L, (int) n_expert_, p, (const uint16_t*) d_q8_, (uint16_t*) d_scratch_, s);
        aether::kernels::moe::down_layout(L, (int) n_expert_, p, (const uint16_t*) d_scratch_, d_out_, s);
    } else {
        if (use_q8) {
            const int q8_words = (int) ((size_t) n_tok * (size_t) (n_embd_ / 32) * 36 / 4);
            aether::kernels::copy_q8_1_and_meta_if_active(xq_map_, d_q8_, q8_words, meta_map_, d_meta_, cm.total_words,
                                                          cm.count(meta_map_), cm.count(d_meta_), s);
        } else {
            aether::kernels::quantize_q8_1_rows_copy(x_map_, n_tok, n_embd_, d_q8_, meta_map_, d_meta_, cm.total_words, s);
        }
        aether::kernels::native_expert_grouped(L, cm.ptr(d_meta_), cm.start(d_meta_), cm.count(d_meta_), cm.dst(d_meta_),
                                               cm.tok(d_meta_), cap, cap, d_q8_, d_scratch_, d_out_, s,
                                               std::min(cap, std::max<int64_t>(1, grid_groups)));
    }
    aether::kernels::scatter_rows_f32(d_out_, rows_map_, cm.out_row(d_meta_), cap, n_embd_, s, cm.count(d_meta_) + 1);
    armed_ = queued_ = true;
    armed_tok_ = n_tok;
    armed_k_ = k;
    armed_cap_ = cap;
    armed_L_ = L;
    return true;
}

bool PeerExperts::raise(int64_t layer, const int32_t* ids, const int32_t* kind, std::string& err) {
    if (!armed_) return true;
    int groups = 0, rows = 0;
    bool ok = plan(layer, ids, armed_tok_, armed_k_, kind, groups, rows, err, armed_cap_);
    if (ok && scratch_used_ > 0) ok = plan_fetched(ids, armed_tok_ * armed_k_, kind, err);
    // count[3] > 0 tells copy_q8_1_and_meta_if_active that either resident OR fetched peer work needs activations.
    CompactMeta::make(armed_cap_).count(h_meta_)[3] = groups + fetched_groups_;
    std::atomic_thread_fence(std::memory_order_release);   // the plan before the word
    *(volatile uint32_t*) go_ = go_seq_;
    armed_ = false;
    launched_rows_ = rows;
    launched_direct_ = true;
    return ok;
}

bool PeerExperts::open_scratch(int n, uint64_t bytes, std::string& err) {
    On on(device_);
    const uint64_t stride = (bytes + 255) / 256 * 256;
    const bool ok = ck(cudaMalloc((void**) &scratch_base_, stride * (uint64_t) n), "scratch slots", err) &&
                    ck(cudaStreamCreateWithFlags(&fetch_, cudaStreamNonBlocking), "fetch stream", err) &&
                    ck(cudaEventCreateWithFlags(&fetch_ev_, cudaEventDisableTiming), "fetch event", err) &&
                    ck(cudaHostAlloc(&h_fplan_, sizeof(Meta), cudaHostAllocPortable | cudaHostAllocMapped), "fetched plan staging", err) &&
                    ck(cudaHostGetDevicePointer(&fplan_map_, h_fplan_, 0), "mapped fetched plan", err) &&
                    ck(cudaMalloc(&d_fplan_, sizeof(Meta)), "fetched plan", err);
    if (!ok) return false;   // no slot to fetch into; close() frees what was taken
    scratch_bytes_ = stride;
    scratch_.assign((size_t) n, -1);
    return true;
}

const uint8_t* PeerExperts::fetch(int64_t expert, const uint8_t* src, uint64_t bytes) {
    if (scratch_used_ >= (int) scratch_.size() || bytes > scratch_bytes_) return nullptr;
    const int s = scratch_used_++;
    scratch_[(size_t) s] = expert;
    uint8_t* dst = scratch_base_ + (uint64_t) s * scratch_bytes_;
    On on(device_);
    cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, fetch_);
    cudaEventRecord(fetch_ev_, fetch_);
    return dst;
}

bool PeerExperts::fetched(int64_t expert) const {
    for (int s = 0; s < scratch_used_; ++s)
        if (scratch_[(size_t) s] == expert) return true;
    return false;
}

bool PeerExperts::fetch_busy() const {
    return scratch_used_ > 0 && fetch_ev_ != nullptr && cudaEventQuery(fetch_ev_) == cudaErrorNotReady;
}

bool PeerExperts::plan_fetched(const int32_t* ids, int64_t n, const int32_t* kind, std::string& err) {
    const CompactMeta cm = CompactMeta::make(armed_cap_ > 0 ? armed_cap_ : n);
    unsigned long long* m_ptr = cm.ptr(h_fplan_);
    int32_t* m_start = cm.start(h_fplan_);
    int32_t* m_dst = cm.dst(h_fplan_);
    int32_t* m_tok = cm.tok(h_fplan_);
    int32_t* m_count = cm.count(h_fplan_);
    int32_t* m_out_row = cm.out_row(h_fplan_);
    int groups = 0, rows = 0;
    for (int64_t i = 0; kind && i < n; ++i) {
        if (kind[i] != 3) continue;
        bool seen = false;
        for (int64_t j = 0; j < i && !seen; ++j) seen = kind[j] == 3 && ids[j] == ids[i];
        if (seen) continue;
        int s = 0;
        while (s < scratch_used_ && scratch_[(size_t) s] != ids[i]) ++s;
        if (s == scratch_used_) {
            err = "peer experts: an entry was planned in a scratch slot that holds no such expert";
            return false;
        }
        m_ptr[groups] = (unsigned long long) (scratch_base_ + (uint64_t) s * scratch_bytes_);
        m_start[groups] = rows;
        for (int64_t j = i; j < n; ++j)
            if (kind[j] == 3 && ids[j] == ids[i]) {
                m_dst[rows] = rows;
                m_tok[rows] = (int32_t) (j / armed_k_);
                m_out_row[rows] = (int32_t) j;
                ++rows;
            }
        ++groups;
    }
    m_start[groups] = rows;
    m_count[0] = groups;
    m_count[1] = rows;
    m_count[2] = 0;
    m_count[3] = groups;
    experts_ += groups;
    entries_ += rows;
    fetched_groups_ = groups;
    fetched_rows_ = rows;
    return true;
}

bool PeerExperts::run_fetched(std::string& err) {
    if (fetched_rows_ == 0) return true;
    On on(device_);
    const cudaStream_t s = stream_;
    const CompactMeta cm = CompactMeta::make(armed_cap_);
    if (!ck(cudaStreamWaitEvent(s, fetch_ev_, 0), "fetched experts", err)) return false;
    // the compact plan alone (no rows to quantize: the share left its activations on the card), read where it is
    if (tile_layer(armed_L_)) {
        aether::kernels::moe::rows_xh(armed_L_, nullptr, 0, nullptr, fplan_map_, d_fplan_, cm.total_words, s);
        const aether::kernels::moe::TilePlan p{cm.ptr(d_fplan_), cm.start(d_fplan_), cm.count(d_fplan_),
                                               cm.dst(d_fplan_), cm.tok(d_fplan_), fetched_rows_};
        aether::kernels::moe::gate_up_layout(armed_L_, (int) n_expert_, p, (const uint16_t*) d_q8_, (uint16_t*) d_scratch_, s);
        aether::kernels::moe::down_layout(armed_L_, (int) n_expert_, p, (const uint16_t*) d_scratch_, d_out_, s);
    } else {
        aether::kernels::quantize_q8_1_rows_copy(nullptr, 0, n_embd_, nullptr, fplan_map_, d_fplan_, cm.total_words, s);
        aether::kernels::native_expert_grouped(armed_L_, cm.ptr(d_fplan_), cm.start(d_fplan_), cm.count(d_fplan_),
                                               cm.dst(d_fplan_), cm.tok(d_fplan_), fetched_groups_, fetched_rows_,
                                               d_q8_, d_scratch_, d_out_, s, fetched_groups_);
    }
    aether::kernels::scatter_rows_f32(d_out_, rows_map_, cm.out_row(d_fplan_), fetched_rows_, n_embd_, s, cm.count(d_fplan_) + 1);
    launched_rows_ += fetched_rows_;
    queued_ = true;
    fetched_groups_ = fetched_rows_ = 0;
    return true;
}

bool PeerExperts::launch_layout(int64_t layer, const kernels::NativeExpertLayout& L, const float* x, const int32_t* ids,
                                int64_t n_tok, int64_t k, const int32_t* kind, std::string& err, float* out) {
    const bool direct = out != nullptr;
    launched_direct_ = false;
    launched_rows_ = 0;
    int groups = 0, rows = 0;
    if (!plan(layer, ids, n_tok, k, kind, groups, rows, err)) return false;
    if (groups == 0) return true;
    launched_rows_ = rows;
    On on(device_);
    const cudaStream_t s = stream_;
    // direct: x is the verifier's pinned (portable) doorbell row block - copied from where it is
    if (!direct) std::memcpy(h_x_, x, (size_t) (n_tok * n_embd_) * sizeof(float));
    if (!ck(cudaMemcpyAsync(d_x_, direct ? x : h_x_, (size_t) (n_tok * n_embd_) * sizeof(float), cudaMemcpyHostToDevice, s), "input", err) ||
        !ck(cudaMemcpyAsync(d_meta_, h_meta_, sizeof(Meta), cudaMemcpyHostToDevice, s), "plan", err))
        return false;
    Meta* dm = (Meta*) d_meta_;
    if (tile_layer(L)) {
        aether::kernels::moe::rows_xh(L, d_x_, (int) n_tok, (uint16_t*) d_q8_, nullptr, nullptr, 0, s);
        tile_experts(L, (int) n_expert_, dm, rows, d_q8_, d_scratch_, d_out_, s);
    } else {
        aether::kernels::quantize_q8_1_rows(d_x_, n_tok, n_embd_, d_q8_, s);
        aether::kernels::native_grouped_set_mma_hint(rows >= 2 * groups);   // several entries per expert
        aether::kernels::native_expert_grouped(L, dm->ptr, dm->start, dm->count, dm->dst, dm->tok, groups, rows, d_q8_,
                                               d_scratch_, d_out_, s);
        aether::kernels::native_grouped_set_mma_hint(false);
    }
    if (direct) {   // the rows straight into the host `out` (zero-copy, coalesced float4 writes)
        try {
            aether::kernels::scatter_rows_f32(d_out_, out, dm->out_row, rows, n_embd_, s);
        } catch (const std::exception& e) { err = std::string("peer experts: scatter: ") + e.what(); return false; }
        launched_direct_ = true;
        return true;
    }
    return ck(cudaMemcpyAsync(h_out_, d_out_, (size_t) rows * n_embd_ * sizeof(float), cudaMemcpyDeviceToHost, s),
              "results", err);
}

bool PeerExperts::idle(std::string& err) {
    const auto t0 = std::chrono::steady_clock::now();
    {
        On on(device_);
        // spin on the stream (a blocking sync would sleep the pool thread and wake it late)
        cudaError_t e;
        while ((e = cudaStreamQuery(stream_)) == cudaErrorNotReady) {
            aether::platform::cpu_relax();
        }
        if (!ck(e, "finish", err)) return false;
    }
    ms_wait += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    queued_ = false;
    return true;
}

bool PeerExperts::finish(float* out, std::string& err) {
    if (armed_ && !raise(0, nullptr, nullptr, err)) return false;
    if (launched_rows_ == 0) return true;
    if (!idle(err)) return false;
    if (launched_direct_) { launched_rows_ = 0; return true; }
    for (size_t r = 0; r < row_of_.size(); ++r)
        std::memcpy(out + (size_t) row_of_[r] * n_embd_, h_out_ + r * n_embd_, (size_t) n_embd_ * sizeof(float));
    launched_rows_ = 0;
    return true;
}

bool PeerExperts::adapt(const float* usage, const int32_t* res0, int max_swaps, std::string& err) {
    if (!evicting_.empty() || max_swaps <= 0) return true;
    // experts whose refill is still landing are not resident yet: they must not be picked again as candidates
    // (their slots belong to no resident expert, so no victim can collide with them)
    std::vector<uint8_t> inflight;
    if (!pending_.empty()) {
        inflight.assign((size_t) (n_layers_ * n_expert_), 0);
        for (const auto& p : pending_) inflight[(size_t) p.first] = 1;
    }
    const auto& lay = aether::kernels::cpu::expert_layout();
    struct Swap { float gain; int32_t layer, in, out; };
    std::vector<Swap> swaps;
    std::vector<std::pair<float, int32_t>> cand, vict;
    for (int64_t l = 0; l < n_layers_; ++l) {
        cand.clear();
        vict.clear();
        const float* u = usage + l * n_expert_;
        const int32_t* r0 = res0 + l * n_expert_;
        const int32_t* r1 = res_.data() + l * n_expert_;
        const bool mix_fp4_mx8 = lay.is_per_expert_fp4_mx8(l);
        for (int32_t e = 0; e < (int32_t) n_expert_; ++e) {
            if (r1[e] >= 0) {
                // A second copy serves no extra routes while another tier covers this expert.
                if (!hold_[(size_t) (l * n_expert_ + e)]) vict.emplace_back(r0[e] >= 0 ? -1.0f : u[e], e);
            }
            else if (r0[e] < 0 && u[e] >= 2.0f && (inflight.empty() || !inflight[(size_t) (l * n_expert_ + e)])) {
                if (mix_fp4_mx8 && lay.gu_type(l, e) == 46) continue;
                cand.emplace_back(u[e], e);
            }
        }
        if (cand.empty() || vict.empty()) continue;
        std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
        const size_t nc = std::min(cand.size(), vict.size());
        std::partial_sort(vict.begin(), vict.begin() + (ptrdiff_t) nc, vict.end(),
                          [](auto& a, auto& b) { return a.first < b.first; });
        for (size_t i = 0; i < nc; ++i) {
            if (cand[i].first < vict[i].first + 1.5f) break;
            if (lay.blob_size(l, cand[i].second) != lay.blob_size(l, vict[i].second)) continue;
            swaps.push_back({cand[i].first - vict[i].first, (int32_t) l, cand[i].second, vict[i].second});
        }
    }
    if (swaps.empty()) return true;
    std::sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
    if ((int) swaps.size() > max_swaps) swaps.resize((size_t) max_swaps);
    On on(device_);
    if (fsrc_ != nullptr) {
        // exclusive: a victim without a RAM place is copied into a free one first (it stays resident and computing
        // meanwhile); one that has a place already (a slot reassigned from the primary) needs no copy.  Either way
        // the slot is refilled at apply_pending, once the copy has landed
        for (const Swap& s : swaps) {
            const int32_t slot = res_[(size_t) (s.layer * n_expert_ + s.out)];
            if (slot < 0 || !fsrc_->has_resident(s.layer, s.in)) continue;
            uint64_t off = kHasPlace;
            if (!fsrc_->has_resident(s.layer, s.out)) {
                uint8_t* dst = fsrc_->spare_take(s.layer, off, s.out);
                if (dst == nullptr) continue;
                if (!ck(cudaMemcpyAsync(dst, cache_.device_slot(slot), (size_t) lay.blob_size(s.layer, s.out),
                                        cudaMemcpyDeviceToHost, refill_), "evict", err)) {
                    fsrc_->spare_return(s.layer, off);
                    return false;
                }
            }
            evicting_.push_back({s.layer, s.in, s.out, slot, off});
        }
        return evicting_.empty() || ck(cudaEventRecord(evict_ev_, refill_), "evict event", err);
    }
    for (const Swap& s : swaps) {
        const size_t in = (size_t) (s.layer * n_expert_ + s.in), out = (size_t) (s.layer * n_expert_ + s.out);
        const int32_t slot = res_[out];
        const uint8_t* b = src_->blob(s.layer, s.in);
        if (slot < 0 || slot >= cache_.slots() || b == nullptr) continue;
        const int64_t sz = (int64_t) lay.blob_size(s.layer, s.in);
        if (sz > cache_.bytes_of((int64_t) slot + 1) - cache_.bytes_of((int64_t) slot)) continue;
        if (!ck(cudaMemcpyAsync(cache_.device_slot(slot), b, (size_t) sz, cudaMemcpyHostToDevice,
                                refill_), "refill", err))
            return false;
        res_[out] = kNotResident;              // evicted now: the CPU computes it meanwhile
        pending_.emplace_back((int32_t) in, slot);
        ++swaps_;
    }
    return ck(cudaEventRecord(refill_ev_, refill_), "refill event", err);
}

std::vector<size_t> PeerExperts::incoming() const {
    std::vector<size_t> v;
    v.reserve(pending_.size() + evicting_.size());
    for (const auto& p : pending_) v.push_back((size_t) p.first);
    for (const Evict& x : evicting_) v.push_back((size_t) (x.layer * n_expert_ + x.in));
    return v;
}

PeerExperts::SlotStats PeerExperts::slot_stats() const {
    const size_t allocated = cache_.slots();
    std::vector<bool> owned(allocated);
    const auto claim = [&](int32_t slot) {
        if (slot >= 0 && (size_t) slot < allocated) owned[(size_t) slot] = true;
    };
    for (const int32_t slot : res_) claim(slot);
    const size_t mapped = (size_t) std::count(owned.begin(), owned.end(), true);
    for (const auto& p : pending_) claim(p.second);
    for (const Evict& x : evicting_) claim(x.slot);
    // Borrowing clears each slot's mapping and requires an empty transfer queue.
    const int64_t unaccounted = std::count(owned.begin(), owned.end(), false) - (int64_t) loaned_;
    return {allocated, mapped, pending_.size() + evicting_.size(), loaned_, unaccounted, refill_skips_};
}

bool PeerExperts::reassign(int64_t layer, int32_t in, int64_t lout, int32_t out, const uint8_t* blob, std::string& err) {
    const size_t i_in = (size_t) (layer * n_expert_ + in), i_out = (size_t) (lout * n_expert_ + out);
    const int32_t slot = res_[i_in];
    hold_[i_in] = 0;
    if (slot < 0) { ++refill_skips_.no_source_mapping; return true; }
    for (const auto& p : pending_)
        if (p.second == slot) {
            ++refill_skips_.source_in_flight;
            res_[i_in] = kNotResident;   // a refill already owns the bytes
            return true;
        }
    // Keep the old bytes mapped until a refill actually takes the slot. If the primary also
    // holds them, adapt can reuse that copy for a different expert on its next round.
    if (res_[i_out] >= 0) { ++refill_skips_.destination_mapped; return true; }
    if (blob == nullptr) { ++refill_skips_.missing_host_copy; return true; }
    for (const auto& p : pending_)
        if ((size_t) p.first == i_out) { ++refill_skips_.destination_in_flight; return true; }
    for (const Evict& x : evicting_) {
        if (x.slot == slot) { ++refill_skips_.source_in_flight; return true; }  // issue_pending retires its victim
        if (x.layer == lout && x.in == out) { ++refill_skips_.destination_in_flight; return true; }
    }
    const auto& lay = aether::kernels::cpu::expert_layout();
    if (lay.blob_size(layer, in) != lay.blob_size(lout, out)) return true;
    if (lay.is_per_expert_fp4_mx8(lout) && lay.gu_type(lout, out) == 46) return true;
    if (slot >= cache_.slots() ||
        (int64_t) lay.blob_size(lout, out) > cache_.bytes_of((int64_t) slot + 1) - cache_.bytes_of((int64_t) slot))
        return true;
    On on(device_);
    if (!ck(cudaMemcpyAsync(cache_.device_slot(slot), blob, (size_t) lay.blob_size(lout, out), cudaMemcpyHostToDevice,
                            refill_), "reassign", err))
        return false;
    res_[i_in] = kNotResident;
    pending_.emplace_back((int32_t) i_out, slot);
    ++swaps_;
    return ck(cudaEventRecord(refill_ev_, refill_), "reassign event", err);
}

bool PeerExperts::copy_to(int64_t layer, int64_t expert, uint8_t* dst, cudaStream_t stream, std::string& err) {
    const uint8_t* p = slot_ptr(layer, expert);
    if (p == nullptr) { err = "peer experts: an expert to copy out is not resident"; return false; }
    return ck(cudaMemcpyPeerAsync(dst, 0, p, device_, (size_t) aether::kernels::cpu::expert_layout().blob_size(layer, expert),
                                  stream), "copy to the primary", err);
}

bool PeerExperts::lend(int32_t first, std::vector<std::pair<int32_t, int32_t>>& lent, std::string& err) {
    lent.clear();
    if (!pending_.empty() || !evicting_.empty()) { err = "peer experts: swaps are in flight"; return false; }
    if (first < 0 || first > cache_.slots()) { err = "peer experts: no such slot to lend from"; return false; }
    for (size_t i = 0; i < res_.size(); ++i)
        if (res_[i] >= first) {
            lent.emplace_back((int32_t) i, res_[i]);
            res_[i] = kNotResident;
        }
    loaned_ += lent.size();
    return true;
}

bool PeerExperts::give_back(const std::vector<std::pair<int32_t, int32_t>>& lent, std::string& err) {
    if (lent.empty()) return true;
    const auto& lay = aether::kernels::cpu::expert_layout();
    On on(device_);
    for (const auto& [i, slot] : lent) {
        const int64_t l = (int64_t) i / n_expert_, e = (int64_t) i % n_expert_;
        if (slot < 0 || slot >= cache_.slots()) {
            err = "peer experts: give back slot out of range";
            return false;
        }
        if (lay.is_per_expert_fp4_mx8(l) && lay.gu_type(l, e) == 46) {
            err = "peer experts: cannot place MXFP8 expert into NVFP4 peer slot";
            return false;
        }
        const int64_t cap = cache_.bytes_of((int64_t) slot + 1) - cache_.bytes_of((int64_t) slot);
        const int64_t sz = (int64_t) lay.blob_size(l, e);
        if (sz > cap) {
            err = "peer experts: expert blob exceeds peer slot capacity";
            return false;
        }
        const uint8_t* b = src_->blob(l, e);
        if (b == nullptr) { err = "peer experts: a lent expert has no host copy"; return false; }
        if (!ck(cudaMemcpyAsync(cache_.device_slot(slot), b, (size_t) sz, cudaMemcpyHostToDevice, refill_),
                "give back", err))
            return false;
    }
    return ck(cudaEventRecord(refill_ev_, refill_), "give back event", err);
}

bool PeerExperts::give_back_wait(std::vector<std::pair<int32_t, int32_t>>& lent, std::string& err) {
    if (lent.empty()) return true;
    {
        On on(device_);
        if (!ck(cudaEventSynchronize(refill_ev_), "give back", err)) return false;
    }
    for (const auto& [i, slot] : lent) res_[(size_t) i] = slot;
    loaned_ -= lent.size();
    lent.clear();
    return true;
}

bool PeerExperts::place(const std::vector<std::pair<int32_t, int32_t>>& want, int64_t& moved, std::string& err) {
    moved = 0;
    if (fsrc_ != nullptr) { err = "peer experts: an exclusive tier has no RAM copy to place from"; return false; }
    if (!asleep_.empty()) { err = "peer experts: the tier is asleep"; return false; }
    apply_pending(true);
    const auto& lay = aether::kernels::cpu::expert_layout();
    std::vector<int32_t> holder((size_t) cache_.slots(), -1);   // slot -> residency index
    for (size_t i = 0; i < res_.size(); ++i)
        if (res_[i] >= 0 && res_[i] < (int32_t) holder.size()) holder[(size_t) res_[i]] = (int32_t) i;
    std::vector<uint8_t> used_slot(holder.size(), 0);
    std::vector<uint8_t> used_exp(res_.size(), 0);
    std::vector<std::pair<int32_t, int32_t>> change;
    for (const auto& [slot, i] : want) {
        if (slot < 0 || slot >= (int32_t) holder.size() || i < 0 || (size_t) i >= res_.size()) continue;
        if (holder[(size_t) slot] == i || used_slot[(size_t) slot] || used_exp[(size_t) i]) continue;
        const int64_t l = (int64_t) i / n_expert_, e = (int64_t) i % n_expert_;
        // Mixed v8 peer tiles run high-occupancy NVFP4; never place MXFP8 or oversized blobs into a peer slot.
        if (lay.is_per_expert_fp4_mx8(l) && lay.gu_type(l, e) == 46) continue;
        const int64_t cap = cache_.bytes_of((int64_t) slot + 1) - cache_.bytes_of((int64_t) slot);
        if ((int64_t) lay.blob_size(l, e) > cap) continue;
        if (src_->blob(l, e) == nullptr) continue;
        used_slot[(size_t) slot] = 1;
        used_exp[(size_t) i] = 1;
        change.emplace_back(slot, i);
    }
    for (const auto& [slot, i] : change) {   // every expert leaving or changing slot stops being resident first
        if (holder[(size_t) slot] >= 0) res_[(size_t) holder[(size_t) slot]] = kNotResident;
        if (res_[(size_t) i] >= 0) res_[(size_t) i] = kNotResident;
    }
    if (change.empty()) return true;
    On on(device_);
    std::vector<std::pair<int32_t, int32_t>> done;
    for (const auto& [slot, i] : change) {
        const int64_t l = (int64_t) i / n_expert_, e = (int64_t) i % n_expert_;
        const uint8_t* b = src_->blob(l, e);
        if (!ck(cudaMemcpyAsync(cache_.device_slot(slot), b, (size_t) lay.blob_size(l, e), cudaMemcpyHostToDevice, refill_),
                "place", err))
            return false;
        done.emplace_back(slot, i);
    }
    if (!ck(cudaStreamSynchronize(refill_), "place", err)) return false;
    for (const auto& [slot, i] : done) res_[(size_t) i] = slot;
    std::fill(hold_.begin(), hold_.end(), 0);
    moved = (int64_t) done.size();
    return true;
}

bool PeerExperts::sleep(std::string& err) {
    if (!asleep_.empty()) return true;
    if (fsrc_ != nullptr) { err = "peer experts: an exclusive tier has no RAM copy to come back from"; return false; }
    if (!cache_.segmented()) { err = "peer experts: the tier is one allocation"; return false; }
    apply_pending(true);
    if (!lend(0, asleep_, err)) return false;
    On on(device_);
    if (cache_.shrink(0, err)) return true;
    std::string e2;   // the slots kept their bytes: they are the tier again
    give_back_wait(asleep_, e2);
    return false;
}

bool PeerExperts::wake(std::string& err, std::function<bool(const void*, uint64_t)> ready) {
    if (asleep_.empty()) return true;
    {
        On on(device_);
        if (!cache_.grow(std::numeric_limits<int64_t>::max(), err)) return false;   // every segment, the last one too
    }
    if (!ready) return give_back(asleep_, err);
    // every source and destination looked up here: the thread only copies
    struct Copy { const uint8_t* src; uint8_t* dst; uint64_t bytes; };
    std::vector<Copy> copies;
    const auto& lay = aether::kernels::cpu::expert_layout();
    for (const auto& [i, slot] : asleep_) {
        const int64_t l = i / n_expert_, e = i % n_expert_;
        const uint8_t* b = src_->blob(l, e);
        if (b == nullptr) { err = "peer experts: a lent expert has no host copy"; return false; }
        copies.push_back({b, (uint8_t*) cache_.device_slot(slot), (uint64_t) lay.blob_size(l, e)});
    }
    std::sort(copies.begin(), copies.end(),
              [](const Copy& x, const Copy& y) { return std::less<const uint8_t*>()(x.src, y.src); });
    wake_failed_ = false;
    wake_thread_ = std::thread([this, ready, copies = std::move(copies)] {
        On on(device_);
        for (const Copy& c : copies)
            if (!ready(c.src, c.bytes) ||
                cudaMemcpyAsync(c.dst, c.src, (size_t) c.bytes, cudaMemcpyHostToDevice, refill_) != cudaSuccess) {
                (void) cudaGetLastError();
                wake_failed_ = true;
                return;
            }
        if (cudaEventRecord(refill_ev_, refill_) != cudaSuccess) {
            (void) cudaGetLastError();
            wake_failed_ = true;
        }
    });
    return true;
}

bool PeerExperts::wake_wait(std::string& err) {
    if (wake_thread_.joinable()) {
        wake_thread_.join();
        if (wake_failed_) {
            err = "peer experts: copying the experts back failed";
            return false;
        }
    }
    return give_back_wait(asleep_, err);
}

bool PeerExperts::issue_pending(bool wait) {
    if (evicting_.empty()) return true;
    On on(device_);
    if (wait) cudaEventSynchronize(evict_ev_);
    else if (cudaEventQuery(evict_ev_) != cudaSuccess) return false;
    // the victims are in RAM now: they are computed from there while their slots take the incoming experts
    const auto& lay = aether::kernels::cpu::expert_layout();
    for (const Evict& x : evicting_) {
        const bool placed = x.off == kHasPlace;
        // the slot may have been reassigned or its victim promoted since the round was planned
        if (res_[(size_t) (x.layer * n_expert_ + x.out)] != x.slot || (placed && !fsrc_->has_resident(x.layer, x.out))) {
            if (!placed) fsrc_->spare_return(x.layer, x.off);
            continue;
        }
        const uint8_t* b = src_->blob(x.layer, x.in);
        if (!placed && !fsrc_->spare_land(x.layer, x.out, x.off)) {
            fsrc_->spare_return(x.layer, x.off);   // the victim got a place meanwhile: try again next round
            continue;
        }
        if (b == nullptr ||
            cudaMemcpyAsync(cache_.device_slot(x.slot), b, (size_t) lay.blob_size(x.layer, x.in), cudaMemcpyHostToDevice,
                            refill_) != cudaSuccess) {
            aether::log::warn("aether", "peer experts: an exclusive swap failed (layer %d, expert %d)", (int) x.layer,
                         (int) x.in);
            continue;
        }
        res_[(size_t) (x.layer * n_expert_ + x.out)] = kNotResident;
        pending_.emplace_back((int32_t) (x.layer * n_expert_ + x.in), x.slot);
        ++swaps_;
    }
    evicting_.clear();
    return pending_.empty() || cudaEventRecord(refill_ev_, refill_) == cudaSuccess;
}

void PeerExperts::apply_pending(bool wait) {
    if (!issue_pending(wait)) return;
    if (pending_.empty()) return;
    {
        On on(device_);
        if (wait) cudaEventSynchronize(refill_ev_);
        else if (cudaEventQuery(refill_ev_) != cudaSuccess) return;
    }
    for (const auto& [i, slot] : pending_) {
        res_[(size_t) i] = slot;
        if (fsrc_ != nullptr) fsrc_->spare_release((int64_t) i / n_expert_, (int64_t) i % n_expert_);   // peer-only now
    }
    pending_.clear();
}

}  // namespace aether::core
