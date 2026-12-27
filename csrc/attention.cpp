#include "attention.hpp"
#include "gguf_reader.hpp"
#include "model.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <limits>

namespace tiger {
namespace {
using gguf_detail::multiply;

std::size_t rope_dimension(const ModelConfig& config, std::size_t capacity) {
    const auto dim = config.rope_dimension;
    if (!dim || dim % 2 || dim != config.head_dimension || !capacity ||
        !std::isfinite(config.rope_base) || config.rope_base <= 0) {
        throw std::invalid_argument("invalid RoPE geometry");
    }
    return dim;
}

std::size_t cache_layers(const ModelConfig& config, std::size_t capacity, const std::shared_ptr<CacheRuntime>& runtime) {
    if (!capacity || !config.layers || !config.attention_heads || !config.kv_heads ||
        !config.head_dimension || config.attention_heads % config.kv_heads) {
        throw std::invalid_argument("invalid KV cache geometry");
    }
    if (capacity > kv_context_limit || (runtime && capacity > runtime->context_capacity())) {
        throw std::invalid_argument("KV capacity exceeds the runtime or engine limit");
    }
    multiply(config.attention_heads, config.head_dimension);
    return config.layers;
}

std::uint16_t to_half(float value) {
    if (!std::isfinite(value) || std::abs(value) > 65504.0f) {
        throw std::invalid_argument("KV value exceeds finite binary16 range");
    }
    return std::bit_cast<std::uint16_t>(static_cast<_Float16>(value));
}

float from_half(std::uint16_t value) noexcept {
    return static_cast<float>(std::bit_cast<_Float16>(value));
}

}

Rope::Rope(const ModelConfig& config, std::size_t capacity)
    : dim_(rope_dimension(config, capacity)), capacity_(capacity), table_(multiply(dim_, capacity_)) {
    for (std::size_t i = 0; i < dim_ / 2; ++i) {
        const double frequency = std::pow(config.rope_base, -2.0 * i / dim_);
        for (std::size_t position = 0; position < capacity_; ++position) {
            table_[position * dim_ + i] = static_cast<float>(std::cos(position * frequency));
            table_[position * dim_ + i + dim_ / 2] = static_cast<float>(std::sin(position * frequency));
        }
    }
}

void Rope::rotate(std::size_t position, Output heads) const {
    if (position >= capacity_ || heads.empty() || heads.size() % dim_) {
        throw std::invalid_argument("invalid RoPE position or head extent");
    }
    const auto* angles = table_.data() + position * dim_;
    for (std::size_t head = 0; head < heads.size(); head += dim_) {
        for (std::size_t i = 0; i < dim_ / 2; ++i) {
            const auto paired = i + dim_ / 2;
            const float a = heads[head + i], b = heads[head + paired];
            heads[head + i] = a * angles[i] - b * angles[paired];
            heads[head + paired] = b * angles[i] + a * angles[paired];
        }
    }
}

KVCache::KVCache(const ModelConfig& c, std::size_t capacity, std::shared_ptr<CacheRuntime> runtime)
    : layers_(cache_layers(c, capacity, runtime)), capacity_(capacity), query_heads_(c.attention_heads), kv_heads_(c.kv_heads),
      dimension_(c.head_dimension), row_(multiply(kv_heads_, dimension_)),
      values_offset_(multiply(multiply(layers_, capacity_), row_)),
      logical_bytes_(multiply(2 * sizeof(std::uint16_t), values_offset_)),
      data_(runtime ? 0 : logical_bytes_ / sizeof(std::uint16_t)), ready_(layers_),
      runtime_(std::move(runtime)), page_size_(runtime_ ? runtime_->page_size() : capacity),
      pages_(runtime_ ? blocks_for(capacity) : 0) {
    if (runtime_) {
        const auto& model = runtime_->model().config();
        if (c.layers != model.layers || c.kv_heads != model.kv_heads ||
            c.attention_heads != model.attention_heads || c.head_dimension != model.head_dimension) {
            throw std::invalid_argument("KV arena and sequence geometry disagree");
        }
    }
}

KVCache::~KVCache() {
    discard(0);
}

std::size_t KVCache::blocks_for(std::size_t length) const noexcept {
    return kv_blocks_for(length, page_size_);
}

std::pair<std::size_t, std::size_t> KVCache::layer_layout(std::size_t layer) const noexcept {
    if (runtime_) {
        return {layer * 2 * page_size_ * row_, page_size_ * row_};
    }
    return {layer * capacity_ * row_, values_offset_};
}

std::pair<const std::uint16_t*, const std::uint16_t*> KVCache::layer_rows(std::size_t layer,
                                                                        std::size_t block) const {
    const auto [layer_base, value_offset] = layer_layout(layer);
    const auto* keys = (runtime_ ? pages_[block].words : data_.data()) + layer_base;
    return {keys, keys + value_offset};
}

void KVCache::prepare(std::size_t end) {
    if (end > capacity_ || end < length_) {
        throw std::invalid_argument("KV allocation exceeds logical capacity");
    }
    if (!runtime_ || end <= prepared_end_ || end == length_) {
        return;
    }
    prepared_end_ = end;
    try {
        const auto tail = length_ % page_size_;
        if (tail && !cow_origin_ && runtime_->arena_.shared(pages_[length_ / page_size_].handle)) {
            cow_block_ = length_ / page_size_;
            const auto clone = runtime_->allocate();
            cow_origin_ = pages_[cow_block_];
            pages_[cow_block_] = clone;
            const auto stride = page_size_ * row_;
            for (std::size_t i = 0; i < 2 * layers_; ++i) {
                std::copy_n(cow_origin_->words + i * stride, tail * row_, clone.words + i * stride);
            }
            runtime_->record_cow(tail * (runtime_->arena_.page_bytes() / page_size_));
        }
        const auto needed = blocks_for(end);
        while (blocks_ < needed) {
            pages_[blocks_] = runtime_->allocate();
            ++blocks_;
        }
    } catch (...) {
        discard(length_);
        throw;
    }
}

std::size_t KVCache::attach(const PrefixKey& key, std::span<const std::uint32_t> prompt) {
    if (!runtime_ || length_ || blocks_ || prompt.size() > capacity_) {
        throw std::logic_error("prefix attachment requires an empty paged cache");
    }
    const auto used = runtime_->attach(key, prompt, pages_);
    blocks_ = blocks_for(used);
    std::ranges::fill(ready_, used);
    length_ = used;
    return used;
}

void KVCache::publish(const PrefixKey& key, std::span<const std::uint32_t> prompt) {
    if (!runtime_ || prompt.size() != length_ || prepared_end_) {
        throw std::logic_error("only committed prompt pages may be published");
    }
    runtime_->publish(key, prompt, std::span(pages_).first(blocks_));
}

void KVCache::record_prefill(std::size_t reused, std::size_t computed) {
    if (runtime_) {
        runtime_->record_prefill(reused, computed);
    }
}

void KVCache::append(std::size_t layer, std::size_t position, Input keys, Input values) {
    if (layer >= layers_ || position != ready_[layer] || position >= capacity_ ||
        keys.size() != row_ || values.size() != row_) {
        throw std::invalid_argument("invalid KV write extent");
    }
    if (runtime_ && position >= prepared_end_) {
        prepare(position + 1);
    }
    const auto [layer_base, value_offset] = layer_layout(layer);
    auto* key_row = (runtime_ ? pages_[position / page_size_].words : data_.data()) +
                    layer_base + (position % page_size_) * row_;
    for (std::size_t i = 0; i < row_; ++i) {
        key_row[i] = to_half(keys[i]);
        key_row[value_offset + i] = to_half(values[i]);
    }
    ++ready_[layer];
}

void KVCache::settle(std::size_t length, bool rollback) noexcept {
    const auto tick = std::chrono::steady_clock::now();
    if (runtime_) {
        std::size_t reclaimed = 0;
        if (cow_origin_) {
            if (length <= length_) {
                reclaimed += runtime_->arena_.release(pages_[cow_block_].handle, PageOwner::session);
                pages_[cow_block_] = *cow_origin_;
            } else {
                runtime_->arena_.release(cow_origin_->handle, PageOwner::session);
            }
            cow_origin_.reset();
        }
        while (blocks_ > blocks_for(length)) {
            auto& page = pages_[--blocks_];
            reclaimed += runtime_->arena_.release(page.handle, PageOwner::session);
            page = {};
        }
        runtime_->logical_change(accounted_, length);
        accounted_ = length;
        if (rollback) {
            const auto elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tick);
            runtime_->record_rollback(reclaimed, elapsed.count());
        }
    }
    prepared_end_ = 0;
    length_ = length;
    std::ranges::fill(ready_, length_);
}

void KVCache::commit(std::size_t length) {
    if (length > capacity_ || length < length_ || !std::all_of(ready_.begin(), ready_.end(),
                                          [length](auto bound) { return bound == length; })) {
        throw std::invalid_argument("KV commit requires every layer to be staged");
    }
    settle(length, false);
}

void KVCache::commit_prefix(std::size_t length) {
    if (length > capacity_ || length < length_ ||
        !std::all_of(ready_.begin(), ready_.end(), [length](auto bound) { return bound >= length; })) {
        throw std::invalid_argument("KV prefix goes beyond staged positions");
    }
    settle(length, prepared_end_ > length);
}

void KVCache::discard(std::size_t length) noexcept {
    settle(std::min(length_, length), prepared_end_ != 0);
}

void KVCache::copy_committed_position(std::size_t position, std::span<std::uint16_t> out) const {
    if (position >= length_ || out.size() != 2 * layers_ * row_) {
        throw std::invalid_argument("invalid committed KV position or output extent");
    }
    for (std::size_t layer = 0; layer < layers_; ++layer) {
        const auto [keys, values] = layer_rows(layer, position / page_size_);
        const auto offset = (position % page_size_) * row_;
        std::copy_n(keys + offset, row_, out.data() + layer * 2 * row_);
        std::copy_n(values + offset, row_, out.data() + (layer * 2 + 1) * row_);
    }
}

void KVCache::attend(std::size_t layer, std::size_t visible, Input query, Output output, Output scores) const {
    if (layer >= layers_ || visible == 0 || visible > ready_[layer] || scores.size() < visible ||
        query.size() != query_heads_ * dimension_ || output.size() != query.size()) {
        throw std::invalid_argument("invalid attention extent");
    }
    struct Block {
        const std::uint16_t* keys;
        const std::uint16_t* values;
        std::size_t begin, end;
    };
    std::array<Block, max_kv_blocks> blocks;
    const auto count = blocks_for(visible);
    for (std::size_t i = 0; i < count; ++i) {
        const auto [keys, values] = layer_rows(layer, i);
        blocks[i] = {keys, values, i * page_size_, std::min(visible, (i + 1) * page_size_)};
    }
    const auto visible_blocks = std::span(blocks).first(count);
    const auto group = query_heads_ / kv_heads_;
    const double factor = 1.0 / std::sqrt(static_cast<double>(dimension_));
    for (std::size_t h = 0; h < query_heads_; ++h) {
        const auto kv = (h / group) * dimension_;
        const auto q = query.subspan(h * dimension_, dimension_);
        float maximum = -std::numeric_limits<float>::infinity();
        for (const auto& block : visible_blocks) {
            for (auto pos = block.begin; pos < block.end; ++pos) {
                const auto* k = block.keys + (pos - block.begin) * row_ + kv;
                double dot = 0;
                for (std::size_t d = 0; d < dimension_; ++d) {
                    dot += static_cast<double>(q[d]) * from_half(k[d]);
                }
                scores[pos] = static_cast<float>(dot * factor);
                maximum = std::max(maximum, scores[pos]);
            }
        }
        double sum = 0;
        for (std::size_t pos = 0; pos < visible; ++pos) {
            scores[pos] = static_cast<float>(std::exp(static_cast<double>(scores[pos]) - maximum));
            sum += scores[pos];
        }
        if (!(sum > 0) || !std::isfinite(sum)) {
            throw std::runtime_error("nonfinite attention softmax");
        }
        auto result = output.subspan(h * dimension_, dimension_);
        for (std::size_t d = 0; d < dimension_; ++d) {
            double weighted = 0;
            for (const auto& block : visible_blocks) {
                for (auto pos = block.begin; pos < block.end; ++pos) {
                    const auto index = (pos - block.begin) * row_ + kv + d;
                    weighted += static_cast<double>(scores[pos]) * from_half(block.values[index]);
                }
            }
            result[d] = static_cast<float>(weighted / sum);
        }
    }
}

}
