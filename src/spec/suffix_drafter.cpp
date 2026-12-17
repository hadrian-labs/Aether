// src/spec/suffix_drafter.cpp - see include/aether/spec/suffix_drafter.hpp.
#include "aether/spec/suffix_drafter.hpp"

#include <algorithm>
#include <cstring>

namespace aether::spec {

namespace {
uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}
}  // namespace

SuffixDrafter::SuffixDrafter(int min_match, int max_match, size_t capacity_tokens)
    : min_match_(std::max(3, min_match)), max_match_(std::max(min_match_, max_match)) {
    while (max_cap_ < capacity_tokens * 2) max_cap_ <<= 1;   // load factor <= 0.5 at the nominal capacity
    size_t cap = std::min(max_cap_, kFirstCap);
    for (int t = 0; t < 3; ++t) table_[t].assign(cap, Slot{});
    mask_ = cap - 1;
}

void SuffixDrafter::reset() {
    hist_.clear();
    for (int t = 0; t < 3; ++t) prev_[t].clear();
    for (const uint64_t d : dirty_) table_[d >> 32][d & 0xffffffffu] = Slot{};
    dirty_.clear();
    used_[0] = used_[1] = used_[2] = 0;
    last_match_ = 0;
}

void SuffixDrafter::grow() {
    const size_t cap = std::min(max_cap_, (mask_ + 1) * 2);
    if (cap == mask_ + 1) return;
    std::vector<Slot> old[3] = {std::move(table_[0]), std::move(table_[1]), std::move(table_[2])};
    for (int t = 0; t < 3; ++t) table_[t].assign(cap, Slot{});
    mask_ = cap - 1;
    std::vector<uint64_t> was = std::move(dirty_);
    dirty_.clear();
    used_[0] = used_[1] = used_[2] = 0;
    for (const uint64_t d : was) {
        const int t = (int) (d >> 32);
        const Slot& s = old[t][d & 0xffffffffu];
        *find_slot(t, s.key, true) = s;
    }
}

bool SuffixDrafter::is_prefix_of(const int32_t* tokens, size_t n) const {
    const size_t h = hist_.size();
    return h <= n && (h == 0 || std::memcmp(hist_.data(), tokens, h * sizeof(int32_t)) == 0);
}

void SuffixDrafter::sync_prefix(const int32_t* tokens, size_t n, bool extend) {
    if (!extend) reset();
    last_match_ = 0;
    const size_t h = hist_.size();
    if (n > h) append(tokens + h, n - h);
}

void SuffixDrafter::sync(const int32_t* tokens, size_t n) {
    sync_prefix(tokens, n, is_prefix_of(tokens, n));
}

bool SuffixDrafter::sync_and_append(const int32_t* tokens, size_t n, int32_t pick, const SuffixDrafter* prepared) {
    const bool extend = is_prefix_of(tokens, n);
    if ((!extend || hist_.empty()) && prepared != nullptr && n < max_cap_ / 2 &&
        min_match_ == prepared->min_match_ && max_match_ == prepared->max_match_ && max_cap_ == prepared->max_cap_ &&
        !prepared->hist_.empty() && prepared->hist_.size() - 1 == n && prepared->hist_.back() == pick &&
        (n == 0 || std::memcmp(prepared->hist_.data(), tokens, n * sizeof(int32_t)) == 0)) {
        *this = *prepared;
        last_match_ = 0;
        return true;
    }
    sync_prefix(tokens, n, extend);
    append(pick);
    return false;
}

uint64_t SuffixDrafter::key_at(size_t end) const {
    const uint64_t a = (uint32_t) hist_[end - 2], b = (uint32_t) hist_[end - 1], c = (uint32_t) hist_[end];
    return mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull;
}

uint64_t SuffixDrafter::mid_key_at(size_t end) const {
    uint64_t h = 0x517CC1B727220A95ull;
    for (int i = 0; i < MID_ORDER; ++i) h = mix(h ^ (uint32_t) hist_[end - (size_t) i]) + (uint64_t) i;
    return h | 1ull;
}

uint64_t SuffixDrafter::long_key_at(size_t end) const {
    uint64_t h = 0x9E3779B97F4A7C15ull;
    for (int i = 0; i < LONG_ORDER; ++i) h = mix(h ^ (uint32_t) hist_[end - (size_t) i]) + (uint64_t) i;
    return h | 1ull;
}

SuffixDrafter::Slot* SuffixDrafter::find_slot(int tbl, uint64_t key, bool insert) {
    auto& table = table_[tbl];
    for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        Slot& s = table[i];
        if (s.key == key) return &s;
        if (s.key == 0) {
            if (!insert) return nullptr;
            s.key = key;
            s.head = kNil;
            dirty_.push_back(((uint64_t) (uint32_t) tbl << 32) | (uint32_t) i);
            ++used_[tbl];
            return &s;
        }
    }
    return nullptr;
}

void SuffixDrafter::append(const int32_t* tokens, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        hist_.push_back(tokens[i]);
        const size_t end = hist_.size() - 1;
        prev_[0].push_back(kNil);
        prev_[1].push_back(kNil);
        prev_[2].push_back(kNil);
        if (end < 2) continue;
        if (std::max({used_[0], used_[1], used_[2]}) * 2 >= mask_ + 1) grow();
        auto link = [&](int tbl, uint64_t key) {
            if (Slot* s = find_slot(tbl, key, true)) {
                prev_[tbl][end] = s->head;
                s->head = (uint32_t) end;
            }
        };
        link(0, key_at(end));
        if (end >= (size_t) MID_ORDER - 1) link(1, mid_key_at(end));
        if (end >= (size_t) LONG_ORDER - 1) link(2, long_key_at(end));
    }
}

namespace {
struct MatchCand {
    size_t end;
    int len;
    int32_t next_tok;
};

// Choose the longest match; on equal best_len with >= 3 distinct occurrences, prefer the empirical continuation majority
// (most recent occurrence among the consensus winners), otherwise most recent.
size_t pick_consensus(const MatchCand* cands, int nc, int best_len) {
    size_t best_end = 0;
    int n_best = 0;
    for (int i = 0; i < nc; ++i) {
        if (cands[i].len == best_len) {
            if (n_best == 0 || cands[i].end > best_end) best_end = cands[i].end;
            ++n_best;
        }
    }
    if (n_best < 3) return best_end;
    int best_votes = 0;
    size_t vote_end = best_end;
    for (int i = 0; i < nc; ++i) {
        if (cands[i].len != best_len) continue;
        int votes = 0;
        size_t newest = cands[i].end;
        for (int j = 0; j < nc; ++j) {
            if (cands[j].len == best_len && cands[j].next_tok == cands[i].next_tok) {
                ++votes;
                if (cands[j].end > newest) newest = cands[j].end;
            }
        }
        if (votes > best_votes || (votes == best_votes && newest > vote_end)) {
            best_votes = votes;
            vote_end = newest;
        }
    }
    return best_votes >= 2 ? vote_end : best_end;
}
}  // namespace

int SuffixDrafter::propose(int max_k, int32_t* out) {
    last_match_ = 0;
    const size_t n = hist_.size();
    if (n < 4 || max_k <= 0) return 0;
    const size_t cur = n - 1;
    const Slot* slots[3] = {n >= (size_t) LONG_ORDER ? find_slot_ro(2, long_key_at(cur)) : nullptr,
                            n >= (size_t) MID_ORDER ? find_slot_ro(1, mid_key_at(cur)) : nullptr,
                            find_slot_ro(0, key_at(cur))};
    const int tbls[3] = {2, 1, 0};
    MatchCand cands[3 * kMaxChain];
    int nc = 0;
    int best_len = 0;
    for (int si = 0; si < 3; ++si) {
        const Slot* s = slots[si];
        if (s == nullptr) continue;
        const auto& chain = prev_[tbls[si]];
        uint32_t p = s->head;
        for (int steps = 0; p != kNil && steps < kMaxChain; ++steps, p = chain[p]) {
            if (p >= cur) continue;
            bool dup = false;
            for (int j = 0; j < nc; ++j)
                if (cands[j].end == p) { dup = true; break; }
            if (dup) continue;
            int len = 0;
            while (len < max_match_ && len <= (int) p && hist_[p - (size_t) len] == hist_[cur - (size_t) len]) ++len;
            if (len >= min_match_) {
                if (len > best_len) best_len = len;
                cands[nc++] = {p, len, hist_[p + 1]};
            }
        }
    }
    if (best_len < min_match_) return 0;
    const size_t best_end = pick_consensus(cands, nc, best_len);
    last_match_ = best_len;
    int k = 0;
    for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) out[k++] = hist_[q];
    return k;
}

const SuffixDrafter::Slot* SuffixDrafter::find_slot_ro(int tbl, uint64_t key) const {
    const auto& table = table_[tbl];
    for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        const Slot& s = table[i];
        if (s.key == key) return &s;
        if (s.key == 0) return nullptr;
    }
    return nullptr;
}

int SuffixDrafter::propose_after(const int32_t* extra, size_t extra_n, int max_k, int32_t* out, int* match_out) const {
    if (match_out) *match_out = 0;
    const size_t base_n = hist_.size(), tot = base_n + extra_n;
    if (tot < 4 || max_k <= 0) return 0;
    const size_t cur = tot - 1;
    const auto at = [&](size_t idx) -> int32_t {
        return idx < base_n ? hist_[idx] : extra[idx - base_n];
    };
    const uint64_t tri_key = [&] {
        const uint64_t a = (uint32_t) at(cur - 2), b = (uint32_t) at(cur - 1), c = (uint32_t) at(cur);
        return mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull;
    }();
    uint64_t mkey = 0;
    if (tot >= (size_t) MID_ORDER) {
        uint64_t h = 0x517CC1B727220A95ull;
        for (int i = 0; i < MID_ORDER; ++i) h = mix(h ^ (uint32_t) at(cur - (size_t) i)) + (uint64_t) i;
        mkey = h | 1ull;
    }
    uint64_t lkey = 0;
    if (tot >= (size_t) LONG_ORDER) {
        uint64_t h = 0x9E3779B97F4A7C15ull;
        for (int i = 0; i < LONG_ORDER; ++i) h = mix(h ^ (uint32_t) at(cur - (size_t) i)) + (uint64_t) i;
        lkey = h | 1ull;
    }
    const Slot* slots[3] = {tot >= (size_t) LONG_ORDER ? find_slot_ro(2, lkey) : nullptr,
                            tot >= (size_t) MID_ORDER ? find_slot_ro(1, mkey) : nullptr,
                            find_slot_ro(0, tri_key)};
    const int tbls[3] = {2, 1, 0};
    MatchCand cands[3 * kMaxChain + 32];
    int nc = 0;
    int best_len = 0;
    for (size_t p = cur > 0 ? cur - 1 : 0; p >= base_n && p < cur; --p) {
        int len = 0;
        while (len < max_match_ && len <= (int) p && at(p - (size_t) len) == at(cur - (size_t) len)) ++len;
        if (len >= min_match_ && nc < (int) std::size(cands)) {
            if (len > best_len) best_len = len;
            cands[nc++] = {p, len, at(p + 1)};
        }
        if (p == 0) break;
    }
    for (int si = 0; si < 3; ++si) {
        const Slot* s = slots[si];
        if (s == nullptr) continue;
        const auto& chain = prev_[tbls[si]];
        uint32_t p = s->head;
        for (int steps = 0; p != kNil && steps < kMaxChain; ++steps, p = chain[p]) {
            if (p >= cur) continue;
            bool dup = false;
            for (int j = 0; j < nc; ++j)
                if (cands[j].end == p) { dup = true; break; }
            if (dup) continue;
            int len = 0;
            while (len < max_match_ && len <= (int) p && at(p - (size_t) len) == at(cur - (size_t) len)) ++len;
            if (len >= min_match_ && nc < (int) std::size(cands)) {
                if (len > best_len) best_len = len;
                cands[nc++] = {p, len, at(p + 1)};
            }
        }
    }
    if (best_len < min_match_) return 0;
    const size_t best_end = pick_consensus(cands, nc, best_len);
    if (match_out) *match_out = best_len;
    int k = 0;
    for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) out[k++] = at(q);
    return k;
}

}  // namespace aether::spec
