// src/models/qwen4exp/load/peers.cpp - see peers.hpp.
#include "peers.hpp"

#include "aether/kernels/cpu/expert_layout.hpp"
#include "aether/log.hpp"

#include <algorithm>
#include <cstdio>

namespace aether::models::qwen4exp::engine_local {

void TierPeers::set_open(const Open& in) {
    in_ = in;
    // the experts the main card lacks, then the copies, dealt only from the room those leave: the main card's
    // experts, coldest first, which are the slots the elastic KV takes first.  Beside a main card that holds every
    // expert the peer holds copies alone
    const auto& lay = aether::kernels::cpu::expert_layout();
    std::vector<std::pair<int32_t, int32_t>> eligible;
    eligible.reserve(in.profile->size());
    for (const auto& pr : *in.profile) {
        if (lay.is_per_expert_fp4_mx8(pr.first) && lay.gu_type(pr.first, pr.second) == 46) continue;
        eligible.push_back(pr);
    }
    deal_ = peer_deal_list(eligible, [&](int32_t l, int32_t e) { return in.main->slot_of(l, e) >= 0; }, in.copies);
}

bool TierPeers::peer_card(size_t card, int device, std::string& err) {
    while (more_.size() + 2 <= card) more_.push_back(std::make_unique<aether::core::PeerExperts>());
    return tier(card).prepare(device, *in_.src, in_.n_layers, in_.n_expert, in_.n_embd, in_.n_ff, err);
}

uint64_t TierPeers::peer_room(size_t card) const {
    const uint64_t free = tier(card).room(), keep = in_.keep ? in_.keep(card) : 0;
    return free > keep ? free - keep : 0;
}

aether::model::PeerSpec TierPeers::peer_spec() const {
    aether::model::PeerSpec s;
    s.deal = aether::model::PeerDeal::Experts;
    for (const auto& pr : deal_.experts) s.unit.push_back(aether::core::PeerExperts::slot_bytes(pr.first, pr.second));
    s.reserve = in_.reserve;
    if (in_.stages) {
        s.stage_layers = (int) in_.n_layers;
        s.stage_lo = 2;   // the first two layers stay on the main card
    }
    return s;
}

bool TierPeers::peer_place(const aether::model::PeerPlacement& p, std::string& err) {
    int64_t held = in_.main->slots();
    const size_t n = p.held.size();
    for (size_t card = 1; card < n; ++card) {
        const PeerPick pick = peer_pick(deal_, p.owner, (int) card);
        const int64_t copies = pick.copies;
        aether::core::PeerExperts& t = tier(card);
        if (!t.fill(pick.experts, *in_.reads, err)) return false;
        in_.after->push_back([&t](std::string& e) { return t.verify_fill(e); });
        held += t.resident() - copies;
        if (copies > 0)
            aether::log::info("aether generate", "peer GPU %d: %lld experts, %.2f GiB (read in the start's pass), %lld of them "
                              "copies of the main card's coldest for the elastic KV to leave on a GPU", t.device(),
                              (long long) t.resident(), t.gib(), (long long) copies);
        else
            aether::log::info("aether generate", "peer GPU %d: %lld experts, %.2f GiB (read in the start's pass)", t.device(),
                              (long long) t.resident(), t.gib());
    }
    aether::log::info("aether generate", "with the main card's %lld experts that is %lld of %lld on the GPUs",
                      (long long) in_.main->slots(), (long long) held, (long long) (in_.n_layers * in_.n_expert));
    return true;
}

std::string TierPeers::peer_main() const {
    char b[96];
    std::snprintf(b, sizeof b, "dense, KV, %lld experts (%.1f GiB)", (long long) in_.main->slots(), in_.main->gib());
    return b;
}

}  // namespace aether::models::qwen4exp::engine_local
