#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace tiger {

class GGUFModel;

struct ModelConfig {
    std::size_t embedding;
    std::size_t layers;
    std::size_t intermediate;
    std::size_t attention_heads;
    std::size_t kv_heads;
    std::size_t head_dimension;
    std::size_t vocabulary;
    std::size_t context;
    std::size_t rope_dimension;
    double rope_base;
    double rms_epsilon;
    bool tied_embeddings;
    std::string_view tokenizer_model;
    std::string_view tokenizer_pre;
    std::int64_t bos;
    std::int64_t eos;
    std::int64_t padding;
    bool add_bos;
    bool add_eos;
    std::size_t kv_bytes_per_token() const;
};

ModelConfig validate_qwen2(const GGUFModel& model);

}
