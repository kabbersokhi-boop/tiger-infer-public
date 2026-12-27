#include "gguf.hpp"
#include "gguf_reader.hpp"

#include <algorithm>
#include <cmath>
#include <string>

namespace tiger {
namespace {

std::uint64_t unsigned_value(const GGUFModel& model, std::string_view key) {
    const auto value = model.metadata(key).scalar();
    if (const auto* result = std::get_if<std::uint64_t>(&value)) {
        return *result;
    }
    throw std::invalid_argument("invalid GGUF integer: " + std::string(key));
}

std::string_view string_value(const GGUFModel& model, std::string_view key) {
    const auto value = model.metadata(key).scalar();
    if (const auto* result = std::get_if<std::string_view>(&value)) {
        return *result;
    }
    throw std::invalid_argument("invalid GGUF text: " + std::string(key));
}

std::size_t positive(const GGUFModel& model, std::string_view key, std::size_t limit) {
    const auto result = unsigned_value(model, key);
    if (result == 0 || result > limit) {
        throw std::invalid_argument("unsupported Qwen dimension: " + std::string(key));
    }
    return result;
}

double positive_real(const GGUFModel& model, std::string_view key) {
    const auto value = model.metadata(key).scalar();
    if (const auto* result = std::get_if<double>(&value); result && std::isfinite(*result) && *result > 0) {
        return *result;
    }
    throw std::invalid_argument("invalid Qwen floating configuration: " + std::string(key));
}

bool flag(const GGUFModel& model, std::string_view key) {
    if (!model.metadata().contains(key)) {
        return false;
    }
    const auto value = model.metadata(key).scalar();
    if (const auto* result = std::get_if<bool>(&value)) {
        return *result;
    }
    throw std::invalid_argument("invalid Qwen boolean: " + std::string(key));
}

std::int64_t token(const GGUFModel& model, std::string_view key, std::size_t vocabulary, bool required) {
    if (!required && !model.metadata().contains(key)) {
        return -1;
    }
    const auto value = unsigned_value(model, key);
    if (value >= vocabulary) {
        throw std::invalid_argument("Qwen special token outside vocabulary");
    }
    return static_cast<std::int64_t>(value);
}

std::size_t array_size(const GGUFModel& model, std::string_view key, MetadataType element) {
    const auto& value = model.metadata(key);
    if (value.type() != MetadataType::array || value.element_type() != element || value.count() == 0) {
        throw std::invalid_argument("invalid Qwen tokenizer metadata: " + std::string(key));
    }
    return value.count();
}

void shape(const GGUFModel& model, std::string_view name, std::initializer_list<std::size_t> dims,
           bool output_head = false) {
    const auto view = model.tensor(name);
    const auto& info = view.info();
    const bool type_ok = dims.size() == 1 ? info.type == TensorType::f32
        : info.type == TensorType::f32 || info.type == TensorType::q4_0 ||
          (output_head && (info.type == TensorType::q8_0 || info.type == TensorType::q6_k));
    if (!type_ok || info.rank != dims.size() ||
        !std::equal(dims.begin(), dims.end(), info.dimensions.begin())) {
        throw std::invalid_argument("invalid Qwen tensor shape or type: " + std::string(name));
    }
}

}

std::size_t ModelConfig::kv_bytes_per_token() const {
    return gguf_detail::multiply(gguf_detail::multiply(layers, kv_heads),
                                 gguf_detail::multiply(head_dimension, 4));
}

ModelConfig validate_qwen2(const GGUFModel& model) {
    if (string_value(model, "general.architecture") != "qwen2" ||
        (model.metadata().contains("general.type") && string_value(model, "general.type") != "model")) {
        throw std::invalid_argument("only single-file Qwen2 GGUF models are supported");
    }
    for (const auto& [key, value] : model.metadata()) {
        if (key.starts_with("qwen2.rope.scaling.") || key == "qwen2.attention.sliding_window") {
            throw std::invalid_argument("unsupported Qwen attention configuration: " + std::string(key));
        }
    }
    const bool quantized = std::any_of(model.tensors().begin(), model.tensors().end(),
        [](const auto& entry) { return entry.second.type != TensorType::f32; });
    if (quantized && unsigned_value(model, "general.quantization_version") != 2) {
        throw std::invalid_argument("unsupported GGUF quantization version");
    }
    ModelConfig config{};
    config.embedding = positive(model, "qwen2.embedding_length", 65536);
    config.layers = positive(model, "qwen2.block_count", 256);
    config.intermediate = positive(model, "qwen2.feed_forward_length", 262144);
    config.attention_heads = positive(model, "qwen2.attention.head_count", 1024);
    config.kv_heads = positive(model, "qwen2.attention.head_count_kv", 1024);
    config.context = positive(model, "qwen2.context_length", 1'000'000);
    if (config.embedding % config.attention_heads || config.attention_heads % config.kv_heads) {
        throw std::invalid_argument("invalid Qwen grouped-query head mapping");
    }
    config.head_dimension = config.embedding / config.attention_heads;
    config.rope_dimension = config.head_dimension;
    for (const auto key : {"qwen2.rope.dimension_count", "qwen2.attention.key_length",
                           "qwen2.attention.value_length"}) {
        if (model.metadata().contains(key) && unsigned_value(model, key) != config.head_dimension) {
            throw std::invalid_argument("unsupported Qwen head or RoPE dimension");
        }
    }
    if (config.rope_dimension % 2) {
        throw std::invalid_argument("Qwen RoPE dimension must be even");
    }
    config.rope_base = positive_real(model, "qwen2.rope.freq_base");
    config.rms_epsilon = positive_real(model, "qwen2.attention.layer_norm_rms_epsilon");
    config.tokenizer_model = string_value(model, "tokenizer.ggml.model");
    config.tokenizer_pre = string_value(model, "tokenizer.ggml.pre");
    config.vocabulary = array_size(model, "tokenizer.ggml.tokens", MetadataType::string);
    if (config.tokenizer_model != "gpt2" || config.tokenizer_pre != "qwen2" ||
        array_size(model, "tokenizer.ggml.token_type", MetadataType::i32) != config.vocabulary ||
        string_value(model, "tokenizer.chat_template").empty()) {
        throw std::invalid_argument("unsupported Qwen tokenizer metadata");
    }
    array_size(model, "tokenizer.ggml.merges", MetadataType::string);
    config.bos = token(model, "tokenizer.ggml.bos_token_id", config.vocabulary, false);
    config.eos = token(model, "tokenizer.ggml.eos_token_id", config.vocabulary, true);
    config.padding = token(model, "tokenizer.ggml.padding_token_id", config.vocabulary, false);
    config.add_bos = flag(model, "tokenizer.ggml.add_bos_token");
    config.add_eos = flag(model, "tokenizer.ggml.add_eos_token");
    if (config.add_bos && config.bos < 0) {
        throw std::invalid_argument("Qwen tokenizer requires a configured BOS token");
    }
    config.tied_embeddings = !model.tensors().contains("output.weight");
    const auto h = config.embedding;
    const auto kv = config.kv_heads * config.head_dimension;
    const auto ff = config.intermediate;
    shape(model, "token_embd.weight", {h, config.vocabulary});
    shape(model, "output_norm.weight", {h});
    if (!config.tied_embeddings) {
        shape(model, "output.weight", {h, config.vocabulary}, true);
    }
    for (std::size_t layer = 0; layer < config.layers; ++layer) {
        const auto prefix = "blk." + std::to_string(layer) + ".";
        for (const auto& [projection, width] : {std::pair{"attn_q", h}, {"attn_k", kv}, {"attn_v", kv}}) {
            shape(model, prefix + projection + ".weight", {h, width});
            shape(model, prefix + projection + ".bias", {width});
        }
        shape(model, prefix + "attn_output.weight", {h, h});
        shape(model, prefix + "attn_norm.weight", {h});
        shape(model, prefix + "ffn_norm.weight", {h});
        shape(model, prefix + "ffn_gate.weight", {h, ff});
        shape(model, prefix + "ffn_up.weight", {h, ff});
        shape(model, prefix + "ffn_down.weight", {ff, h});
    }
    if (model.tensors().size() != 12 * config.layers + (config.tied_embeddings ? 2 : 3)) {
        throw std::invalid_argument("unexpected Qwen tensors");
    }
    return config;
}

}
