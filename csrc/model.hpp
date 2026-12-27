#pragma once

#include "attention.hpp"
#include "batch.hpp"
#include "gguf.hpp"
#include "work_guard.hpp"

#include <atomic>
#include <mutex>
#include <optional>

namespace tiger {

class Model {
public:
    explicit Model(const std::filesystem::path& path, bool guarded = true, int guard_pause = 86000);
    const ModelConfig& config() const noexcept { return file_.config(); }
    const GuardMetrics& load_guard() const noexcept { return load_guard_; }
    const GGUFModel& file() const noexcept { return file_; }
    Bytes token_mask() const noexcept { return valid_; }
    bool accepts(std::uint32_t token) const noexcept { return token < valid_.size() && valid_[token]; }
    std::size_t reserved_bytes() const noexcept { return reservation_.bytes(); }

private:
    friend class Session;
    struct Layer {
        TensorView norm_attn;
        TensorView query, key, value;
        TensorView bias_q, bias_k, bias_v;
        TensorView attention_out;
        TensorView norm_ffn;
        TensorView gate, up, down;
    };
    static GGUFModel load(const std::filesystem::path& path, bool guarded, GuardMetrics& metrics, int guard_pause);
    GuardMetrics load_guard_;
    GGUFModel file_;
    MemoryReservation reservation_;
    TensorView embedding_;
    TensorView output_;
    TensorView norm_;
    std::vector<Layer> layers_;
    std::vector<std::uint8_t> valid_;
};

enum class PrefillPolicy { serial, batched };

struct CacheOptions {
    std::shared_ptr<CacheRuntime> runtime;
    PrefillPolicy prefill = PrefillPolicy::serial;
    bool reuse_prefix = false;
    PrefixKey prefix = prefix_key(Kernel::avx2, Kernel::avx2, "local");
    ActivationPolicy activation = ActivationPolicy::fp32;
};

struct SessionMetrics {
    std::size_t length{};
    std::size_t capacity{};
    std::size_t kv_bytes{};
    std::size_t kv_backing_bytes{}, kv_blocks{}, kv_page_size{};
    std::size_t reused_prompt_tokens{}, computed_prompt_tokens{}, prefix_publish_failures{};
    std::size_t history_tokens{};
    double prefill_ms{}, history_prefill_ms{};
    std::size_t rope_bytes{};
    std::size_t workspace_bytes{};
    std::size_t activation_workspace_bytes{}, vnni_projections{};
    std::size_t reserved_bytes{};
    std::size_t evaluated_tokens{};
    std::size_t staged_tokens{};
    std::size_t computed_stage_tokens{};
    std::size_t committed_tokens{};
    std::size_t rejected_tokens{};
    std::size_t failed_stages{};
    std::size_t batch_workspace_bytes{};
    std::size_t staged_logit_bytes{};
    std::size_t diagnostic_bytes{};
    std::size_t staged_kv_bytes{};
    std::size_t output_calls{};
    double attention_ms{};
    double ffn_ms{};
    double output_ms{};
    double guarded_wall_ms{};
    GuardMetrics guard;
};

class Session {
public:
    static constexpr std::size_t max_context = kv_context_limit;
    Session(std::shared_ptr<const Model> model, std::size_t capacity,
            Kernel body, Kernel head, bool guarded = true, CacheOptions cache = {},
            int guard_pause = 86'000);
    void prefill(std::span<const std::uint32_t> tokens, Output logits);
    void forward(std::uint32_t token, Output logits);
    void trace(std::uint32_t token, Output logits, std::span<const std::uint32_t> layers, Output states);
    std::size_t trace_width() const noexcept;
    Kernel body_kernel() const noexcept { return body_; }
    Kernel head_kernel() const noexcept { return head_; }
    ActivationPolicy activation_policy() const noexcept { return cache_options_.activation; }
    std::uint32_t next_token() const;
    std::size_t vocabulary() const noexcept { return model_->config().vocabulary; }
    std::size_t batch_trace_rows() const noexcept { return trace_layer_count_ + 1; }
    void get_committed_logits(Output out) const;
    std::uint64_t stage_batch(std::span<const std::uint32_t> ids, Output logits,
                              bool optimized = true, bool trace = false);
    void get_staged_trace(std::uint64_t handle, Output out) const;
    void commit_prefix(std::uint64_t handle, std::size_t accepted);
    void rollback(std::uint64_t handle);
    void reset();
    void truncate(std::size_t length);
    void cancel() noexcept { cancelled_.store(true, std::memory_order_relaxed); }
    SessionMetrics metrics() const;
    void copy_committed_kv(std::size_t position, std::span<std::uint16_t> out) const;

private:
    friend class Decoder;
    Session(std::shared_ptr<const Model> model, std::size_t capacity, Kernel body, Kernel head,
            bool guarded, WorkGuard* shared_guard, const std::atomic<bool>* request_cancel,
            CacheOptions cache, int guard_pause);
    void prefill_history(std::span<const std::uint32_t> tokens, Output logits);
    struct Buffers {
        Output state, norm, query, key, value, attention, projection, weight;
        Output gate, up, glu, scores, next, last;
    };

    struct BatchBuffers {
        Output state, norm, query, key, value, attention, projection, gate, up, glu, logits, trace;
    };

    std::unique_lock<std::mutex> try_lock() const;
    void require_idle() const;
    void require_stage(std::uint64_t handle) const;
    void finish_stage(std::size_t accepted);
    enum class BatchHead { all, last, none };
    void batch_step(std::span<const std::uint32_t> tokens, std::size_t position, bool trace,
                    BatchHead head = BatchHead::all);
    void finish_head(Input hidden, Output trace = {});
    static std::mutex& compute_slot();
    void evaluate(std::span<const std::uint32_t> tokens, Output logits,
                  std::span<const std::uint32_t> layers, Output states,
                  bool prefill = false, bool cache_prompt = false);
    void step(std::uint32_t token, std::size_t position, bool head,
              std::span<const std::uint32_t> layers, Output trace);
    WorkGuard& guard() noexcept { return shared_guard_ ? *shared_guard_ : guard_; }
    const WorkGuard& guard() const noexcept { return shared_guard_ ? *shared_guard_ : guard_; }
    bool cancelled() const noexcept;
    void boundary(bool force = false);

    std::shared_ptr<const Model> model_;
    Kernel body_;
    Kernel head_;
    const CacheOptions cache_options_;
    MemoryReservation reservation_;
    Rope rope_;
    KVCache cache_;
    std::vector<float> workspace_;
    Buffers b_;
    std::vector<float> batch_workspace_;
    BatchBuffers batch_;
    std::optional<Q4ActivationWorkspace> activation_workspace_;
    std::array<std::uint32_t, 3> trace_layers_{};
    std::size_t trace_layer_count_{};
    std::size_t staged_{};
    std::uint64_t stage_handle_{};
    bool staged_trace_{};
    WorkGuard guard_;
    WorkGuard* shared_guard_;
    const std::atomic<bool>* request_cancel_;
    mutable std::mutex writer_;
    std::atomic<bool> cancelled_{false};
    bool have_logits_{};
    SessionMetrics metrics_{};
};

}
