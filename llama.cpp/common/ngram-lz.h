#pragma once

#include "llama.h"
#include "common.h"

#include <cstdint>
#include <unordered_map>
#include <vector>

struct common_ngram_lz_config {
    uint16_t size_m         = 48; // maximum draft length
    uint16_t min_match      = 4;  // minimum total match length
    uint16_t max_candidates = 16; // recent positions kept per key
};

// LZ-style self-speculation: index several key lengths, find the longest suffix match.
class common_ngram_lz {
public:
    explicit common_ngram_lz(const common_ngram_lz_config & config = {});

    void begin(const llama_tokens & prompt);

    llama_tokens draft(const llama_tokens & prompt, llama_token sampled);

private:
    void reset(const llama_tokens & prompt);
    void append_token(llama_token token);
    void add_key(size_t start, uint16_t size);
    uint64_t hash_key(size_t start, uint16_t size) const;

    common_ngram_lz_config config;
    llama_tokens history;

    // key -> recent start positions in history
    std::unordered_map<uint64_t, std::vector<uint32_t>> index;
};
