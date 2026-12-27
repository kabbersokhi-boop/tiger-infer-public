#pragma once

#include "model_config.hpp"
#include "kernels.hpp"
#include "prefix_cache.hpp"

#include <vector>

namespace tiger {

class Rope {
public:
    Rope(const ModelConfig& config, std::size_t capacity);
    void rotate(std::size_t position, Output heads) const;
    std::size_t bytes() const noexcept { return table_.size() * sizeof(float); }

private:
    std::size_t dim_;
    std::size_t capacity_;
    std::vector<float> table_;
};

class KVCache {
public:
    KVCache(const ModelConfig& config, std::size_t capacity, std::shared_ptr<CacheRuntime> runtime = {});
    ~KVCache();
    KVCache(const KVCache&) = delete;
    KVCache& operator=(const KVCache&) = delete;
    void prepare(std::size_t end);
    std::size_t blocks() const noexcept { return blocks_; }
    std::size_t page_size() const noexcept { return page_size_; }
    void append(std::size_t layer, std::size_t position, Input keys, Input values);
    void attend(std::size_t layer, std::size_t visible, Input query, Output output, Output scores) const;
    void commit(std::size_t length);
    void commit_prefix(std::size_t length);
    void discard(std::size_t length) noexcept;
    void copy_committed_position(std::size_t position, std::span<std::uint16_t> out) const;
    std::size_t length() const noexcept { return length_; }
    std::size_t capacity() const noexcept { return capacity_; }
    std::size_t bytes() const noexcept { return logical_bytes_; }
    bool paged() const noexcept { return static_cast<bool>(runtime_); }

private:
    friend class Session;
    std::size_t attach(const PrefixKey& key, std::span<const std::uint32_t> prompt);
    void publish(const PrefixKey& key, std::span<const std::uint32_t> prompt);
    void record_prefill(std::size_t reused, std::size_t computed);
    std::pair<const std::uint16_t*, const std::uint16_t*> layer_rows(std::size_t layer, std::size_t block) const;
    std::pair<std::size_t, std::size_t> layer_layout(std::size_t layer) const noexcept;
    void settle(std::size_t length, bool rollback) noexcept;
    std::size_t blocks_for(std::size_t length) const noexcept;

    std::size_t layers_;
    std::size_t capacity_;
    std::size_t query_heads_;
    std::size_t kv_heads_;
    std::size_t dimension_;
    std::size_t row_;
    std::size_t values_offset_, logical_bytes_;
    std::size_t length_{};
    std::vector<std::uint16_t> data_;
    std::vector<std::size_t> ready_;
    std::shared_ptr<CacheRuntime> runtime_;
    std::size_t page_size_;
    std::vector<Page> pages_;
    std::size_t blocks_{}, accounted_{};
    std::size_t prepared_end_{};
    std::optional<Page> cow_origin_;
    std::size_t cow_block_{};

};

}
