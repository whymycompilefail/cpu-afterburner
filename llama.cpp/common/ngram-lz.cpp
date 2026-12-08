#include "ngram-lz.h"

#include <algorithm>

namespace {
constexpr uint16_t k_sizes[] = { 12, 9, 6, 4 };

uint64_t make_index_key(uint16_t size, uint64_t hash) {
    return (uint64_t(size) << 56) | (hash & 0x00FFFFFFFFFFFFFFULL);
}
} // namespace

common_ngram_lz::common_ngram_lz(const common_ngram_lz_config & config)
    : config(config) {
}

uint64_t common_ngram_lz::hash_key(size_t start, uint16_t size) const {
    uint64_t h = 1469598103934665603ULL;
    for (uint16_t i = 0; i < size; ++i) {
        h ^= (uint64_t) (uint32_t) history[start + i];
        h *= 1099511628211ULL;
    }
    return h;
}

void common_ngram_lz::add_key(size_t start, uint16_t size) {
    const uint64_t key = make_index_key(size, hash_key(start, size));
    auto & positions = index[key];
    positions.push_back((uint32_t) start);
    if (positions.size() > config.max_candidates) {
        positions.erase(positions.begin());
    }
}

void common_ngram_lz::append_token(llama_token token) {
    history.push_back(token);
    const size_t end = history.size();
    for (uint16_t size : k_sizes) {
        if (end >= size) {
            add_key(end - size, size);
        }
    }
}

void common_ngram_lz::reset(const llama_tokens & prompt) {
    history.clear();
    index.clear();
    history.reserve(prompt.size() + 64);
    for (llama_token token : prompt) {
        append_token(token);
    }
}

void common_ngram_lz::begin(const llama_tokens & prompt) {
    reset(prompt);
}

llama_tokens common_ngram_lz::draft(const llama_tokens & prompt, llama_token sampled) {
    if (prompt.size() < history.size() ||
            !std::equal(history.begin(), history.end(), prompt.begin())) {
        reset(prompt);
    } else if (prompt.size() > history.size()) {
        for (size_t i = history.size(); i < prompt.size(); ++i) {
            append_token(prompt[i]);
        }
    }

    const size_t n = history.size();
    if (n < 8) {
        return {};
    }

    struct best_t {
        int64_t  score = -1;
        size_t   pos   = 0;
        uint16_t key   = 0;
        size_t   len   = 0;
    } best;

    for (uint16_t key : k_sizes) {
        if (n < (size_t) key + 1) {
            continue;
        }

        // query = last (key - 1) history tokens + sampled
        uint64_t h = 1469598103934665603ULL;
        for (size_t i = n - key + 1; i < n; ++i) {
            h ^= (uint64_t) (uint32_t) history[i];
            h *= 1099511628211ULL;
        }
        h ^= (uint64_t) (uint32_t) sampled;
        h *= 1099511628211ULL;

        const auto it = index.find(make_index_key(key, h));
        if (it == index.end()) {
            continue;
        }

        for (uint32_t pos32 : it->second) {
            const size_t pos = pos32;
            if (pos + key > n - 1) {
                continue;
            }

            bool match = true;
            for (uint16_t i = 0; i < key; ++i) {
                const llama_token q = (i + 1 == key) ? sampled : history[n - key + 1 + i];
                if (history[pos + i] != q) {
                    match = false;
                    break;
                }
            }
            if (!match) {
                continue;
            }

            size_t back = 0;
            while (pos > back && n - key > back && history[pos - 1 - back] == history[n - key - back]) {
                ++back;
            }

            const int64_t total = (int64_t) key + (int64_t) back;
            if (total < config.min_match) {
                continue;
            }

            const size_t draft_start = pos + key;
            const size_t avail = n - draft_start;
            if (avail < 2) {
                continue;
            }

            // short matches are less reliable: cap the draft by the match length
            // never exceed size_m, the framework sizes draft buffers with n_max = size_m
            size_t cap = config.size_m;
            if (total < 5) {
                cap = std::min<size_t>(cap, 4);
            } else if (total < 7) {
                cap = std::min<size_t>(cap, 8);
            } else if (total < 10) {
                cap = std::min<size_t>(cap, 12);
            }

            const size_t len = std::min<size_t>(cap, avail);
            if (len < 2) {
                continue;
            }

            const int64_t score = total * 1000000 + (int64_t) pos;
            if (score > best.score) {
                best = { score, pos, key, len };
            }
        }
    }

    if (best.score < 0) {
        return {};
    }

    llama_tokens out;
    out.reserve(best.len);
    for (size_t i = 0; i < best.len; ++i) {
        out.push_back(history[best.pos + best.key + i]);
    }
    return out;
}
