#pragma once

#include "decoding_policy.hpp"
#include "model.hpp"
#include "sampler.hpp"

#include <optional>

namespace tiger {

enum class DecodeMode { serial, speculative, adaptive, lookup };
enum class Schedule { eager, delayed };
enum class Verify { serial, batched };
enum class StopReason { running, eog, limit, context, aborted };
enum class RoundStage { draft, verification, target_commit, draft_reconcile, publish };

struct DecodeOptions {
    std::size_t capacity = default_context_capacity;
    std::size_t limit = 32;
    std::size_t candidates = 4;
    Kernel kernel = Kernel::avx2;
    DecodeMode mode = DecodeMode::serial;
    Schedule schedule = Schedule::eager;
    Verify verify = Verify::batched;
    double temperature = 0;
    std::uint64_t seed = 0;
    bool guarded = true;
    int guard_pause = 86'000;
    CacheOptions target_cache, draft_cache;
};

struct RoundRecord {
    std::size_t id{}, selected_k{}, proposed{}, accepted{}, emitted_count{}, output_length{};
    std::size_t target_frontier{}, draft_frontier{}, target_forwards{}, draft_forwards{}, verification_rows{};
    std::array<std::uint32_t, max_batch> candidates{};
    std::array<std::uint32_t, max_batch + 1> emitted{};
    std::optional<std::uint32_t> pending, correction, bonus;
    std::string_view source = "target";
    std::string_view reason;
    StopReason stop = StopReason::running;
    Verify verify = Verify::serial;
    double draft_sync_ms{}, proposal_ms{}, verification_ms{}, reconciliation_ms{}, target_only_ms{}, wall_ms{}, cooldown_ms{};
    std::array<char, 256> error{};
    std::string_view failure_code;
    ProcessMemory memory;
};

struct DecodeMetrics {
    std::size_t rounds{}, emitted{}, proposed{}, accepted{}, target_forwards{}, draft_forwards{};
    std::size_t target_reused{}, target_prompt{}, draft_reused{}, draft_prompt{};
    std::size_t corrections{}, bonuses{}, reserved_bytes{}, target_session_bytes{}, draft_session_bytes{};
    std::size_t activation_workspace_bytes{}, vnni_projections{};
    std::array<std::size_t, max_batch + 1> verification_batches{};
    double prefill_ms{}, draft_prefill_ms{}, prefill_cooldown_ms{}, wall_ms{}, cooldown_ms{}, first_round_ms{};
    StopReason stop = StopReason::running;
    GuardMetrics guard;
};

// A null result from test_candidate accepts the candidate. On rejection it
// returns the correction from the distribution immediately before that input.
template <class Test, class Bonus, class Stop>
void resolve_candidates(RoundRecord& record, std::size_t budget, Test test_candidate, Bonus bonus, Stop eog) {
    for (std::size_t i = 0; i < record.proposed; ++i) {
        if (auto correction = test_candidate(i)) {
            record.correction = correction;
            record.emitted[record.emitted_count++] = *correction;
            return;
        }
        const auto id = record.candidates[i];
        ++record.accepted;
        record.emitted[record.emitted_count++] = id;
        if (eog(id) || record.emitted_count == budget) {
            return;
        }
    }
    if (record.emitted_count < budget) {
        record.bonus = bonus();
        record.emitted[record.emitted_count++] = *record.bonus;
    }
}

class Decoder {
public:
    using Hook = void (*)(void*, RoundStage); // Synchronous native test hook.
    Decoder(std::shared_ptr<const Model> target, std::shared_ptr<const Model> draft,
            std::span<const std::uint32_t> eog, DecodeOptions options = {},
            Hook hook = nullptr, void* hook_context = nullptr);
    void begin(std::span<const std::uint32_t> prompt);
    RoundRecord advance();
    void cancel() noexcept { cancelled_.store(true, std::memory_order_relaxed); }
    DecodeMetrics metrics() const;
    ActivationPolicy activation_policy() const noexcept { return options_.target_cache.activation; }
    std::array<int, 3> guard_limits() const noexcept {
        return {guard_.pause_millicelsius(), guard_.resume_millicelsius(), guard_.abort_millicelsius()};
    }
    void get_committed_logits(Output out) const;

private:
    using IDs = std::span<const std::uint32_t>;
    static std::size_t validate(const std::shared_ptr<const Model>& target,
                                const std::shared_ptr<const Model>& draft, IDs eog, const DecodeOptions& o);
    std::unique_lock<std::mutex> lock() const;
    void abort() noexcept;
    void checkpoint(RoundStage stage);
    bool eog(std::uint32_t token) const;
    std::size_t budget() const;
    void sync_draft(RoundRecord& r, std::size_t position);
    void consume_extra(RoundRecord& r, std::uint32_t token);
    void serial_round(RoundRecord& r);
    bool speculative_round(RoundRecord& r, std::size_t k);
    void publish(RoundRecord& r);
    std::uint32_t select(Input logits, Bytes mask, ProbabilityBuffer out);
    Output rows(std::size_t count);
    ProbabilityBuffer probabilities(std::size_t row);

    const DecodeOptions options_;
    MemoryReservation reservation_;
    std::atomic<bool> cancelled_{};
    WorkGuard guard_;
    std::shared_ptr<const Model> target_model_, draft_model_;
    std::unique_ptr<Session> target_, draft_;
    std::vector<std::uint32_t> stop_, history_;
    std::size_t prompt_size_{}, vocab_{};
    std::vector<float> logits_;
    std::vector<double> probability_;
    std::optional<std::uint32_t> pending_;
    Sampler sampler_;
    AdaptivePolicy policy_;
    DecodeMetrics metrics_;
    Hook hook_;
    void* hook_context_;
    mutable std::mutex writer_;
};

std::string_view stop_name(StopReason reason) noexcept;

}
