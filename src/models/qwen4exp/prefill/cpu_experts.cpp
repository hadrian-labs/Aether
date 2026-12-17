#include "experts.hpp"
#include "aether/core/progress.hpp"
#include "aether/models/qwen4exp/prefill/prefill.hpp"
#include "aether/models/qwen4exp/decode/mtp.hpp"
#include "aether/core/progress.hpp"
#include "aether/core/on_device.hpp"
#include "aether/kernels/cpu/expert_layout.hpp"
#include "aether/models/qwen4exp/geometry.hpp"
#include "aether/kernels/cpu/pool.hpp"
#include "aether/prefill/moe_fp4.hpp"
#include "aether/core/peer_experts.hpp"
#include "aether/log.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <utility>
#include <vector>
#include <future>

namespace aether::prefill {
using namespace detail;

bool Prefill::Run::Chunk::Experts::Group::cpu_download() {
    if (cpu_maybe) {
        const size_t want = (size_t) T * N;
        if (m.cpu_x_n < want) {
            // a page-locked buffer of this size under host memory pressure: the watchdog names it here, not the layer
            core::progress_at("reading the prompt (batched): the CPU share's activations, page-locked at layer", l, p0);
            if (m.cpu_s != nullptr) cudaStreamSynchronize(m.cpu_s);
            if (m.cpu_x) cudaFreeHost(m.cpu_x);
            m.cpu_x = nullptr;
            m.cpu_x_n = 0;
            if (cudaHostAlloc((void**) &m.cpu_x, want * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
                err = "prefill: cannot allocate the CPU experts' activations";
                return false;
            }
            m.cpu_x_n = want;
        }
        if (m.cpu_s == nullptr) {
            if (cudaStreamCreateWithFlags(&m.cpu_s, cudaStreamNonBlocking) != cudaSuccess ||
                cudaEventCreateWithFlags(&m.cpu_ev_in, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&m.cpu_ev_x, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreate(&m.cpu_gev[0]) != cudaSuccess ||
                cudaEventCreate(&m.cpu_gev[1]) != cudaSuccess) {
                err = "prefill: cannot create the CPU experts' stream or events";
                return false;
            }
        }
        m.mixed32(T, m.cs);
        cudaEventRecord(m.cpu_ev_in, m.cs);
        cudaStreamWaitEvent(m.cpu_s, m.cpu_ev_in, 0);
        cudaMemcpyAsync(m.cpu_x, m.mixed, want * sizeof(float), cudaMemcpyDeviceToHost, m.cpu_s);
        cudaEventRecord(m.cpu_ev_x, m.cpu_s);
        core::progress_at("reading the prompt (batched): layer", l, p0);
    }
    return true;
}

void Prefill::Run::Chunk::Experts::Group::cpu_select() {
    if (cpu_maybe) {
        // Experts outside the VRAM cache with a host copy and few rows go to the CPU, fewest rows first, up to the
        // share at which the CPU and the GPU's streaming end together.  "Outside" is the cache's own table, not
        // the residency of this read: the slots a read lends, and which lent experts keep a RAM copy, follow its
        // loan (its chunk, the K/V mode's staging), and the CPU rounds an expert differently from the GPU.
        std::vector<std::pair<int32_t, int32_t>> cand;   // (rows, expert)
        for (int32_t e = 0; e < m.g->n_expert; ++e) {
            const int32_t c = m.cnt[(size_t) e];
            if (c == 0 || (m.cache && m.cache->slot_of(l, e) >= 0) || (!on_peer.empty() && on_peer[(size_t) e]) ||
                (m.ring_peer && m.ring_peer->exclusive() && m.ring_peer->has(l, e)))
                continue;
            ++n_stream;
            int fd = -1;
            uint64_t fo = 0;
            if (c <= aether::kernels::cpu::MAXT && (m.src->pinned(l, e) || !m.src->file_extent(l, e, fd, fo)))
                cand.emplace_back(c, e);
        }
        std::sort(cand.begin(), cand.end());
        const size_t take = std::min(cand.size(), (size_t) std::llround(m.cpu_share_now * (double) n_stream));
        if (take > 0) {
            on_cpu.assign((size_t) m.g->n_expert, 0);
            for (size_t i = 0; i < take; ++i) {
                on_cpu[(size_t) cand[i].second] = 1;
                rows_cpu += cand[i].first;
            }
            n_cpu = (int64_t) take;
            rows_local -= rows_cpu;
        }
    }
}

bool Prefill::Run::Chunk::Experts::Group::cpu_start() {
    // unweighted rows land in Dm's row order, so the combine weights them like any other row
    if (rows_cpu > 0) {
        const size_t want = (size_t) rows_cpu * N;
        if (m.cpu_rows_n < want) {
            // same as the activations above: the name goes on the page-locked allocation, not on the layer
            core::progress_at("reading the prompt (batched): the CPU share's rows, page-locked at layer", l, p0);
            if (m.cs != nullptr) cudaStreamSynchronize(m.cs);
            if (m.cpu_rows) cudaFreeHost(m.cpu_rows);
            m.cpu_rows = nullptr;
            m.cpu_rows_n = 0;
            const size_t cap = want * 2;   // headroom: few reallocations
            if (cudaHostAlloc((void**) &m.cpu_rows, cap * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
                err = "prefill: cannot allocate the CPU experts' rows";
                return false;
            }
            m.cpu_rows_n = cap;
            core::progress_at("reading the prompt (batched): layer", l, p0);
        }
        const int64_t r0c = T * K - rows_cpu;
        const aether::kernels::cpu::NativeFmt& cf = lay.fmt[(size_t) l];
        namespace kc = aether::kernels::cpu;
        const bool q2 = kc::q2_native_kernels(cf.gu_type);
        if (q2 && m.cpu_actq.size() < (size_t) T) m.cpu_actq.resize((size_t) T);
        const size_t act_stride = kc::native_act_stride();   // an EXL3 layer's activation is its floats
        if (!q2 && m.cpu_nact.size() < (size_t) T * act_stride) m.cpu_nact.resize((size_t) T * act_stride);
        // the jobs are built here: the source's blob() is not for two threads at once
        m.cpu_need.assign((size_t) T, 0);   // the tokens the CPU's experts read
        m.cpu_jobs.clear();
        const bool per_exp = lay.has_per_expert(l);
        const bool per_exp_had = per_exp && lay.nvfp4_hadamard == 16 && lay.is_per_expert_fp4_mx8(l);
        auto per_fmts = std::make_shared<std::vector<kc::NativeFmt>>();
        auto nact_had = std::make_shared<std::vector<uint8_t>>();
        kc::NativeFmt fp4_had_fmt{};
        if (per_exp) per_fmts->reserve((size_t) m.g->n_expert);
        if (per_exp_had) {
            std::string ferr;
            if (!kc::native_fmt(GGML_TYPE_NVFP4, GGML_TYPE_NVFP4, cf.n_embd, cf.n_ff, fp4_had_fmt, ferr,
                                cf.swiglu_limit, GGML_TYPE_NVFP4)) {
                err = "prefill: " + ferr;
                return false;
            }
            nact_had->resize((size_t) T * act_stride);
        }
        for (int32_t e = 0; e < m.g->n_expert; ++e) {
            if (!on_cpu[(size_t) e]) continue;
            kc::ExpertJobMulti j;
            j.blob = m.src->blob(l, e);
            if (j.blob == nullptr) { err = "prefill: expert source has no blob"; return false; }
            if (per_exp) {
                kc::NativeFmt ef;
                std::string ferr;
                if (!kc::native_fmt(lay.gu_type(l, e), lay.d_type(l, e), cf.n_embd, cf.n_ff, ef, ferr,
                                    cf.swiglu_limit, lay.up_type(l, e))) {
                    err = "prefill: " + ferr;
                    return false;
                }
                per_fmts->push_back(ef);
                j.fmt = &per_fmts->back();
            }
            const bool use_had = per_exp_had && lay.gu_type(l, e) == GGML_TYPE_NVFP4;
            j.nt = m.cnt[(size_t) e];
            for (int r = 0; r < j.nt; ++r) {
                const int64_t pr = (int64_t) m.off[(size_t) e] + r;
                const int32_t tk = src_h[(size_t) pr];
                m.cpu_need[(size_t) tk] = 1;
                if (q2) j.act[r] = &m.cpu_actq[(size_t) tk];
                else j.nact[r] = (use_had ? nact_had->data() : m.cpu_nact.data()) + (size_t) tk * act_stride;
                j.out[r] = m.cpu_rows + (size_t) (pr - r0c) * N;
            }
            m.cpu_jobs.push_back(j);
        }
        cpu_fut = std::async(std::launch::async, [&m = m, &cf, &cpu_ms = cpu_ms, q2, T = T, &owner = owner, act_stride, per_fmts, nact_had, per_exp_had, fp4_had_fmt]() -> bool {
            const core::OnDevice od(m.device);
            const auto t0 = Clock::now();
            cudaEventSynchronize(m.cpu_ev_x);   // the activations are on the host
            for (int64_t t = 0; t < T; ++t) {
                if (!m.cpu_need[(size_t) t]) continue;
                if (q2) kc::act_quant_any(m.cpu_x + (size_t) t * N, (int) N, m.cpu_actq[(size_t) t]);
                else {
                    kc::native_quant_act(cf, m.cpu_x + (size_t) t * N, m.cpu_nact.data() + (size_t) t * act_stride);
                    if (per_exp_had)
                        kc::native_quant_act(fp4_had_fmt, m.cpu_x + (size_t) t * N, nact_had->data() + (size_t) t * act_stride);
                }
            }
            owner.cpu_pool_->run_split_multi_native(cf, m.cpu_jobs.data(), (int) m.cpu_jobs.size());
            cpu_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            return true;
        });
    }
    return true;
}

}  // namespace aether::prefill
