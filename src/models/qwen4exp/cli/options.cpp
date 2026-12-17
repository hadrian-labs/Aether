#include "aether/models/qwen4exp/shared_names.hpp"
#include "options.hpp"
#include "../../../program/cli/help.hpp"

#include "aether/core/diag.hpp"
#include "aether/core/model_file.hpp"
#include "aether/model/rope_flags.hpp"
#include "aether/kernels/sampler.hpp"
#include "aether/log.hpp"
#include "aether/models/qwen4exp/options.hpp"

#include <algorithm>
#include <cmath>

namespace aether::models::qwen4exp::cli {

std::string profile_key(const aether::core::Json& meta) {
    using T = aether::core::Json::Type;
    const aether::core::Json* kv = meta.get("gguf_kv");
    const aether::core::Json* arch = kv ? kv->get("general.architecture") : nullptr;
    if (arch == nullptr || !arch->is_string() || arch->s.empty()) return {};
    const aether::core::Json* nl = kv->get(arch->s + ".block_count");
    const aether::core::Json* ne = kv->get(arch->s + ".expert_count");
    if (nl == nullptr || ne == nullptr || nl->type != T::Int || ne->type != T::Int || nl->neg || ne->neg) return {};
    return arch->s + "-" + std::to_string(nl->u64()) + "x" + std::to_string(ne->u64());
}

std::vector<std::string> shipped_profiles(const std::string& key) {
    if (key != "qwen4exp-48x512") return {};
    return {key + ".prof"};
}

std::optional<int> resolve_model_options(Options& o, bool multi_gpu) {
    // Built-in defaults for what is given nowhere: the fastest settings that need no knowledge of the machine.
    // Speculation needs the pack's drafter; prompt chunks are sized from what the expert cache can lend; the experts
    // the GPU does not hold go to page-locked RAM when they fit (a plain file mapping when not); the adaptive tier
    // of a server on one card runs a round every window.  An explicit flag always wins.
    if (!o.spec_given && !o.dflash2.empty())
        o.spec = aether::core::exp_flag("aether_df2_chain", 0) != 0 ? 16 : 8;
    else if (!o.spec_given && !o.mtp.empty()) o.spec = 8;
    if (!o.prefill_given) {
        o.prefill_auto = o.prefill_auto_fit = true;
        o.prefill_auto_max = 65536;
        o.prefill_chunk = o.prefill_auto_max;
    }
    if (!o.mmap_experts && !o.resident_cpu_experts && o.shared_expert_arena.empty() && !o.expert_profile.empty()) {
        o.mmap_experts = o.resident_cpu_experts = o.resident_pin = o.resident_soft = true;
        o.resident_headroom = 0;
    }
    if (!o.adapt_every_given && o.serve && !multi_gpu) o.adapt_every = 1;
    if (o.mmap_experts && !o.shared_expert_arena.empty()) {
        aether::log::error("aether generate", "--shared-expert-arena backs the resident arena and cannot be used with --mmap-experts");
        return 2;
    }
    if (o.resident_cpu_experts && !o.mmap_experts) {
        aether::log::error("aether generate", "--resident-cpu-experts requires --mmap-experts");
        return 2;
    }
    return std::nullopt;
}

std::optional<int> prepare_input_options(Options& o) {
    bool have_tokens = !o.tokens.empty();
    if (o.prefill_auto && o.expert_profile.empty()) {
        o.prefill_auto = false;       // nothing to lend from: the buffers are reserved for the session, so keep them small
        o.prefill_chunk = 2048;
    }
    if (!have_tokens && o.serve) {   // requests bring their own tokens
        o.tokens = {o.turn_token};
        o.max_new = 1;
        have_tokens = true;
        o.stop_eos = true;
    }
    if (!have_tokens) {
        aether::log::error("aether generate", "--tokens is required (this build has no tokenizer; see the "
                             "header of src/program/generate.cpp)");
        usage();
        return 2;
    }

    if ((o.ple_io != "direct" && o.ple_io != "ram") || o.ple_row_cache < 0 || o.ple_inflight < 1 ||
        o.ple_inflight > 1024 || !(o.ple_delay_us >= 0)) {
        aether::log::error("aether generate", "invalid --ple-io/--ple-row-cache/--ple-inflight/--ple-delay-us");
        return 2;
    }
    if (o.kv.empty()) o.kv = "fp16";
    if (o.kv == "q4") o.kv = "q4_0";
    if (o.kv != "fp16" && o.kv != "int8" && o.kv != "q4_0" && o.kv != "nvfp4" && o.kv != "k8v4" && o.kv != "k8v5") {
        aether::log::error("aether generate", "--kv must be fp16, int8, q4_0, nvfp4, k8v4 or k8v5");
        return 2;
    }
    return std::nullopt;
}

std::optional<int> validate_generation_options(const Options& o, bool multi_gpu) {
    // positions, cells and pooled-block indices are cast to int32 on the device path.
    if (o.max_context > 2147483647LL - 8) {
        aether::log::error("aether generate", "--max-context must be below 2^31");
        return 2;
    }
    if (o.max_new <= 0 || o.max_context <= 0 || o.max_new > o.max_context ||
        o.tokens.size() > (size_t) (o.max_context - o.max_new)) {
        aether::log::error("aether generate", "positive --max-new and --max-context must fit the prompt and generation");
        return 2;
    }
    if (const auto code = aether::model::check_rope_flags(o.rope, "aether generate")) return code;
    if (!std::isfinite(o.temperature) || o.temperature < 0 || !std::isfinite(o.top_p) ||
        o.top_p <= 0 || o.top_p > 1 || o.top_k < 0 || o.expert_cache < -1 ||
        o.pool_workers < 0) {
        aether::log::error("aether generate", "invalid sampling or resource parameter");
        return 2;
    }
    if (!(o.prefill_cpu_share >= 0.0 && o.prefill_cpu_share <= 1.0)) {
        aether::log::error("aether generate", "--prefill-cpu-share must be a number from 0 to 1");
        return 2;
    }
    if (o.peer_exclusive && (o.peer_device < 1 || !o.resident_cpu_experts || !o.serve)) {
        aether::log::error("aether generate", "--peer-exclusive needs a second GPU (--gpu 0,1 --gpu-mode peer), --resident-experts and --serve");
        return 2;
    }
    if (o.peer_exclusive && o.peer_devices.size() > 1) {
        aether::log::error("aether generate", "--peer-exclusive runs with one peer card (--gpu 0,1 --gpu-mode peer)");
        return 2;
    }

    // The whole-model graph measurements replay every layer through CUDA0's session, which a layer split carves to
    // CUDA0's own range - the answer would read another stage's state.  Refused here rather than at the call, so
    // the reason is visible before the model is loaded.
    if (multi_gpu && (o.gpu_only_full || o.gpu_stages)) {
        aether::log::error("aether generate", "--gpu-only-full and --gpu-stages replay the whole model through one "
                             "session, which a layer split does not have; run them on one GPU (--gpu 0)");
        return 2;
    }

    return std::nullopt;
}

std::optional<int> validate_kv_streaming(const Options& o) {
    if (o.kv_resident < 0) {
        aether::log::error("aether generate", "--kv-resident must be >= 0");
        return 2;
    }
    if (o.kv == "k8v4" && o.kv_resident > 0) {
        aether::log::error("aether generate", "--kv %s does not support --kv-resident streaming (yet)", o.kv.c_str());
        return 2;
    }
    return std::nullopt;
}

bool normalize_speculation_options(Options& o) {
    // --serve with --spec 0 or 1: no speculation.  The drafter is not loaded, prompt lookup is off, and every step
    // is a one-token window through the verify path.
    const bool no_spec = o.serve && o.spec < 2;
    if (no_spec) {
        o.spec = 1;   // one-token windows; the verifier is still sized for 2 or more tokens
        o.suffix_draft = 0;
        o.mtp.clear();
        o.dflash2.clear();
    }
    // Prompt lookup (the suffix drafter, on by default): the MTP keeps its --spec windows and a lookup window may be
    // up to 2 tokens longer (at most the verifier width); the draft policy (aether/spec/draft_policy.hpp) takes one only where it pays.
    // --suffix-draft 0 turns it off.
    if (o.suffix_draft > 0 && o.spec >= 2 && o.mtp_max_t == 0) {
        o.mtp_max_t = o.spec;
        // Keep default DFlash 2 windows <= 8 (matching mid_chain_a3b's kMidChainMaxT=8) unless explicitly widened.
        const int suffix_cap = (!o.dflash2.empty() && o.spec <= 8 && aether::core::exp_flag("aether_suffix_widen", 0) == 0)
                                   ? 8 : 16;
        o.spec = std::min(o.spec + 2, suffix_cap);
    }
    return no_spec;
}

aether::kernels::SamplerParams sampling_options(const Options& o) {
    aether::kernels::SamplerParams sp;
    sp.greedy = o.greedy;
    sp.seed = o.seed;
    sp.top_k = o.top_k;
    sp.top_p = o.top_p;
    sp.temperature = o.temperature;
    // what this run actually samples with (the speculative loop below gets the same parameters); serve samples
    // per request instead
    if (!o.serve) {
        if (sp.greedy || sp.temperature <= 0.0f)
            aether::log::info("aether generate", "sampling greedy");
        else
            aether::log::info("aether generate", "sampling temperature=%g top_k=%d top_p=%g seed=%llu",
                         (double) sp.temperature, sp.top_k > 0 && sp.top_k < 64 ? sp.top_k : 64, (double) sp.top_p,
                         (unsigned long long) sp.seed);
    }


    return sp;
}

}  // namespace aether::models::qwen4exp::cli
