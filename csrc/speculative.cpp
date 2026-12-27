#include "speculative.hpp"
#include "inference_error.hpp"
#include "gguf_reader.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace tiger {
namespace {

using Clock = std::chrono::steady_clock;
using gguf_detail::add;
using gguf_detail::multiply;

double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct Charge {
    double& value;
    Clock::time_point start = Clock::now();
    ~Charge() { value += ms(start); }
};

std::size_t logits_rows(const DecodeOptions& o) {
    return o.mode == DecodeMode::serial ? 1 : max_batch + 2;
}

std::size_t probability_rows(const DecodeOptions& o) {
    if (o.temperature == 0) {
        return 0;
    }
    return o.mode == DecodeMode::serial ? 1 : o.candidates + 1;
}

}

std::string_view stop_name(StopReason stop) noexcept {
    switch (stop) {
        case StopReason::running: return "running";
        case StopReason::eog: return "official_eog";
        case StopReason::limit: return "limit";
        case StopReason::context: return "context";
        case StopReason::aborted: return "aborted";
    }
    return "aborted";
}

std::size_t Decoder::validate(const std::shared_ptr<const Model>& target,
                              const std::shared_ptr<const Model>& draft, IDs eog, const DecodeOptions& o) {
    const bool dual = o.mode == DecodeMode::speculative || o.mode == DecodeMode::adaptive;
    if (o.draft_cache.activation != ActivationPolicy::fp32 ||
        (o.target_cache.activation != ActivationPolicy::fp32 && o.mode != DecodeMode::serial)) {
        throw std::invalid_argument("experimental INT8 requires target-only decoding");
    }
    if (!target || dual != static_cast<bool>(draft) || o.capacity == 0 ||
        (o.draft_cache.runtime && (!draft || o.draft_cache.runtime == o.target_cache.runtime)) ||
        o.capacity > Session::max_context || o.capacity > target->config().context ||
        (o.mode != DecodeMode::serial && o.capacity > default_context_capacity) ||
        (draft && o.capacity > draft->config().context) || o.limit == 0 || o.limit > default_context_capacity ||
        o.candidates == 0 || o.candidates > max_batch || !std::isfinite(o.temperature) || o.temperature < 0 ||
        (o.temperature != 0 && o.mode == DecodeMode::lookup) ||
        (o.schedule == Schedule::delayed && !dual)) {
        throw std::invalid_argument("invalid decoder options, model pairing or context");
    }
    if (eog.empty() || eog.size() > 32 ||
        !std::ranges::all_of(eog, [&](auto id) { return target->accepts(id); }) ||
        std::ranges::find(eog, target->config().eos) == eog.end()) {
        throw std::invalid_argument("EOG policy must contain the GGUF EOS and only assigned IDs");
    }
    for (std::size_t i = 0; i < eog.size(); ++i) {
        if (std::ranges::find(eog.first(i), eog[i]) != eog.first(i).end()) {
            throw std::invalid_argument("duplicate EOG ID");
        }
    }
    if (draft) {
        const auto& t = target->config();
        const auto& d = draft->config();
        if (!std::ranges::equal(draft->token_mask(), target->token_mask()) ||
            t.tokenizer_model != d.tokenizer_model || t.tokenizer_pre != d.tokenizer_pre ||
            t.bos != d.bos || t.eos != d.eos || t.padding != d.padding ||
            t.add_bos != d.add_bos || t.add_eos != d.add_eos) {
            throw std::invalid_argument("incompatible draft and target token masks or special tokens");
        }
        for (const auto key : {"tokenizer.ggml.tokens", "tokenizer.ggml.token_type", "tokenizer.ggml.merges",
                               "tokenizer.chat_template", "tokenizer.ggml.eot_token_id",
                               "tokenizer.ggml.eom_token_id", "tokenizer.ggml.unknown_token_id"}) {
            const auto& metadata = target->file().metadata();
            const auto& other = draft->file().metadata();
            const auto a = metadata.find(key), b = other.find(key);
            if ((a == metadata.end()) != (b == other.end()) ||
                (a != metadata.end() && !a->second.same_encoding(b->second))) {
                throw std::invalid_argument(std::string("incompatible draft and target tokenizer field: ") + key);
            }
        }
    }
    const auto v = target->config().vocabulary;
    const auto scratch = add(multiply(logits_rows(o), sizeof(float)),
                             multiply(probability_rows(o), sizeof(double)));
    return add(multiply(v, scratch), add(multiply(o.capacity, sizeof(std::uint32_t)), 128 * 1024));
}

Decoder::Decoder(std::shared_ptr<const Model> target, std::shared_ptr<const Model> draft, IDs eog,
                 DecodeOptions options, Hook hook, void* hook_context)
    : options_(options), reservation_(validate(target, draft, eog, options)), guard_(options.guarded, options.guard_pause),
      target_model_(std::move(target)), draft_model_(std::move(draft)),
      target_(new Session(target_model_, options.capacity, options.kernel, options.kernel,
                          options.guarded, &guard_, &cancelled_, options.target_cache, options.guard_pause)),
      stop_(eog.begin(), eog.end()), vocab_(target_model_->config().vocabulary),
      logits_(multiply(vocab_, logits_rows(options))),
      probability_(multiply(vocab_, probability_rows(options))),
      sampler_(options.seed), hook_(hook), hook_context_(hook_context) {
    history_.reserve(options.capacity);
    if (draft_model_) {
        draft_.reset(new Session(draft_model_, options.capacity, options.kernel, options.kernel,
                                 options.guarded, &guard_, &cancelled_, options.draft_cache, options.guard_pause));
        metrics_.draft_session_bytes = draft_->metrics().reserved_bytes;
    }
    const auto workspace = target_->metrics();
    metrics_.target_session_bytes = workspace.reserved_bytes;
    metrics_.activation_workspace_bytes = workspace.activation_workspace_bytes;
    metrics_.reserved_bytes = reservation_.bytes();
}

std::unique_lock<std::mutex> Decoder::lock() const {
    std::unique_lock lock(writer_, std::try_to_lock);
    if (!lock.owns_lock()) {
        throw std::runtime_error("decoder request already executing");
    }
    return lock;
}

void Decoder::abort() noexcept {
    metrics_.stop = StopReason::aborted;
    pending_.reset();
    target_.reset();
    draft_.reset();
}

void Decoder::checkpoint(RoundStage stage) {
    if (hook_) {
        hook_(hook_context_, stage);
    }
    if (cancelled_.load(std::memory_order_relaxed)) {
        throw Cancelled("inference cancelled");
    }
}

Output Decoder::rows(std::size_t count) {
    return Output(logits_).first(count * vocab_);
}

ProbabilityBuffer Decoder::probabilities(std::size_t row) {
    return options_.temperature == 0 ? ProbabilityBuffer{} :
        ProbabilityBuffer(probability_).subspan(row * vocab_, vocab_);
}

void Decoder::begin(IDs prompt) {
    const auto active = lock();
    if (prompt_size_ || metrics_.stop != StopReason::running) {
        throw std::logic_error("decoder request has already started or terminated");
    }
    if (prompt.empty() || prompt.size() >= options_.capacity ||
        !std::ranges::all_of(prompt, [&](auto id) { return target_model_->accepts(id); })) {
        throw std::invalid_argument("prompt requires assigned IDs and at least one remaining context slot");
    }
    Charge prefill{metrics_.prefill_ms};
    try {
        target_->prefill(prompt, rows(1));
        const auto target = target_->metrics();
        metrics_.vnni_projections = target.vnni_projections;
        metrics_.target_reused = target.reused_prompt_tokens;
        metrics_.target_prompt = target.computed_prompt_tokens;
        if (options_.mode == DecodeMode::speculative) {
            Charge draft{metrics_.draft_prefill_ms};
            draft_->prefill(prompt, rows(1));
            const auto draft_stats = draft_->metrics();
            metrics_.draft_reused = draft_stats.reused_prompt_tokens;
            metrics_.draft_prompt = draft_stats.computed_prompt_tokens;
        }
        history_.assign(prompt.begin(), prompt.end());
        prompt_size_ = history_.size();
    } catch (...) {
        metrics_.prefill_cooldown_ms = guard_.metrics().cooldown_ms;
        abort();
        throw;
    }
    metrics_.prefill_cooldown_ms = guard_.metrics().cooldown_ms;
}

std::size_t Decoder::budget() const {
    return std::min(options_.limit - metrics_.emitted, options_.capacity - history_.size());
}

bool Decoder::eog(std::uint32_t token) const {
    return std::ranges::find(stop_, token) != stop_.end();
}

std::uint32_t Decoder::select(Input logits, Bytes mask, ProbabilityBuffer out) {
    if (options_.temperature == 0) {
        return greedy_token(logits, mask);
    }
    temperature_distribution(logits, mask, options_.temperature, out);
    return sampler_.draw(out);
}

void Decoder::sync_draft(RoundRecord& r, std::size_t position) {
    const auto frontier = draft_->metrics().length;
    if (frontier > position) {
        draft_->truncate(position);
    } else if (frontier < position) {
        Charge timer{r.draft_sync_ms};
        ++r.draft_forwards;
        draft_->prefill_history(IDs(history_).subspan(frontier, position - frontier), rows(1));
    }
}

void Decoder::consume_extra(RoundRecord& r, std::uint32_t token) {
    ++r.target_forwards;
    target_->forward(token, rows(1));
    checkpoint(RoundStage::draft_reconcile);
    if (r.source == "draft") {
        ++r.draft_forwards;
        draft_->forward(token, rows(1));
    }
}

void Decoder::serial_round(RoundRecord& r) {
    Charge timer{r.target_only_ms};
    if (pending_) {
        ++r.target_forwards;
        target_->forward(*pending_, rows(1));
        pending_.reset();
    } else {
        target_->get_committed_logits(rows(1));
    }
    const auto token = select(rows(1), target_model_->token_mask(), probabilities(0));
    ++r.target_forwards;
    target_->forward(token, rows(1));
    r.emitted[0] = token;
    r.emitted_count = 1;
}

bool Decoder::speculative_round(RoundRecord& r, std::size_t k) {
    const auto offset = static_cast<std::size_t>(pending_.has_value());
    const auto old = history_.size();
    const auto available = budget();
    const bool lookup = options_.mode == DecodeMode::lookup;
    if (lookup) {
        Charge timer{r.proposal_ms};
        r.proposed = lookup_candidates(history_, std::span(r.candidates).first(k));
        if (!r.proposed) {
            r.reason = "no matching history suffix";
            return false;
        }
        r.source = "lookup";
        for (std::size_t i = 0; i < r.proposed; ++i) {
            if (eog(r.candidates[i])) {
                r.proposed = i + 1;
                break;
            }
        }
    } else {
        r.source = "draft";
        Charge timer{r.proposal_ms};
        sync_draft(r, old); // Also consumes a pending token or catches up after target-only rounds.
        draft_->get_committed_logits(rows(1));
        for (; r.proposed < k;) {
            const auto i = r.proposed;
            const auto token = select(rows(1), draft_model_->token_mask(), probabilities(i + 1));
            r.candidates[r.proposed++] = token;
            ++r.draft_forwards;
            draft_->forward(token, rows(1));
            if (eog(token)) {
                break;
            }
        }
    }
    checkpoint(RoundStage::draft);
    std::array<std::uint32_t, max_batch> inputs{};
    if (pending_) {
        inputs[0] = *pending_;
    }
    std::copy_n(r.candidates.begin(), r.proposed, inputs.begin() + offset);
    const auto n = r.proposed + offset;
    const auto staged_logits = Output(logits_).subspan(2 * vocab_, n * vocab_);
    const auto prefix_logits = Output(logits_).subspan(vocab_, vocab_);
    std::uint64_t handle;
    {
        Charge timer{r.verification_ms};
        if (!offset) {
            target_->get_committed_logits(prefix_logits);
        }
        r.verify = options_.verify;
        r.verification_rows = n;
        ++r.target_forwards;
        handle = target_->stage_batch(IDs(inputs).first(n), staged_logits, options_.verify == Verify::batched);
        checkpoint(RoundStage::verification);

        const auto mask = target_model_->token_mask();
        const auto before = [&](std::size_t i) -> Input {
            return i + offset == 0 ? prefix_logits : staged_logits.subspan((i + offset - 1) * vocab_, vocab_);
        };
        resolve_candidates(r, available, [&](std::size_t i) -> std::optional<std::uint32_t> {
            if (options_.temperature == 0) {
                const auto best = greedy_token(before(i), mask);
                return best == r.candidates[i] ? std::nullopt : std::optional(best);
            }
            auto p = probabilities(0);
            const auto q = probabilities(i + 1);
            temperature_distribution(before(i), mask, options_.temperature, p);
            if (sampler_.accept(r.candidates[i], p, q)) {
                return std::nullopt;
            }
            return sampler_.correction(p, q);
        }, [&] { return select(staged_logits.last(vocab_), mask, probabilities(0)); },
           [&](auto token) { return eog(token); });
    }
    {
        Charge timer{r.reconciliation_ms};
        target_->commit_prefix(handle, offset + r.accepted);
        checkpoint(RoundStage::target_commit);
        pending_.reset();
        if (!lookup) {
            sync_draft(r, old + r.accepted);
        }
        checkpoint(RoundStage::draft_reconcile);
        if (r.emitted_count != r.accepted) {
            const auto token = r.emitted[r.emitted_count - 1];
            if (options_.schedule == Schedule::delayed && !eog(token) && r.emitted_count < available) {
                pending_ = token;
            } else {
                consume_extra(r, token); // Terminal cleanup is charged here as well.
            }
        }
    }
    return true;
}

void Decoder::publish(RoundRecord& r) {
    checkpoint(RoundStage::publish);
    const auto target = target_->metrics();
    r.target_frontier = target.length;
    r.draft_frontier = draft_ ? draft_->metrics().length : 0;
    const auto expected = history_.size() + r.emitted_count - pending_.has_value();
    if (!r.emitted_count || r.target_frontier != expected ||
        (r.source == "draft" && r.draft_frontier != expected) || r.draft_frontier > expected) {
        throw std::logic_error("decoder cache frontier invariant failed");
    }
    r.output_length = metrics_.emitted + r.emitted_count;
    r.pending = pending_;
    r.memory = process_memory();
    const auto last = r.emitted[r.emitted_count - 1];
    r.stop = eog(last) ? StopReason::eog :
        history_.size() + r.emitted_count == options_.capacity ? StopReason::context :
        r.output_length == options_.limit ? StopReason::limit : StopReason::running;
    history_.insert(history_.end(), r.emitted.begin(), r.emitted.begin() + r.emitted_count);
    metrics_.emitted = r.output_length;
    metrics_.vnni_projections = target.vnni_projections;
    metrics_.corrections += r.correction.has_value();
    metrics_.bonuses += r.bonus.has_value();
    metrics_.stop = r.stop;
}

RoundRecord Decoder::advance() {
    const auto active = lock();
    if (!prompt_size_ || metrics_.stop != StopReason::running) {
        throw std::logic_error("decoder requires an active request");
    }
    RoundRecord r;
    r.id = ++metrics_.rounds;
    const auto start = Clock::now();
    const auto cooldown = guard_.metrics().cooldown_ms;
    try {
        const auto cap = std::min({options_.candidates, max_batch - pending_.has_value(), budget()});
        const auto choice = options_.mode == DecodeMode::adaptive ? policy_.choose(cap, budget()) :
            options_.mode == DecodeMode::serial ? PolicyChoice{0, "target-only requested"} :
                                                PolicyChoice{cap, {}};
        r.selected_k = choice.k;
        r.reason = choice.reason;
        if (!choice.k || !speculative_round(r, choice.k)) {
            serial_round(r);
        }
        publish(r);
    } catch (const std::exception& error) {
        abort();
        r.emitted_count = 0;
        r.output_length = metrics_.emitted;
        r.stop = StopReason::aborted;
        r.failure_code = error_code(error);
        std::strncpy(r.error.data(), error.what(), r.error.size() - 1);
        r.memory = process_memory();
    } catch (...) {
        abort();
        throw;
    }
    r.wall_ms = ms(start);
    r.cooldown_ms = guard_.metrics().cooldown_ms - cooldown;
    metrics_.wall_ms += r.wall_ms;
    metrics_.cooldown_ms += r.cooldown_ms;
    metrics_.proposed += r.proposed;
    metrics_.accepted += r.stop == StopReason::aborted ? 0 : r.accepted;
    metrics_.target_forwards += r.target_forwards;
    metrics_.draft_forwards += r.draft_forwards;
    if (r.verification_rows) {
        ++metrics_.verification_batches[r.verification_rows];
    }
    if (r.emitted_count && !metrics_.first_round_ms) {
        metrics_.first_round_ms = metrics_.wall_ms;
    }
    if (r.stop != StopReason::aborted && options_.mode == DecodeMode::adaptive) {
        if (r.source == "draft") {
            policy_.observe_round(r.selected_k, r.proposed, r.accepted, r.emitted_count,
                                  r.wall_ms, std::max(0., r.wall_ms - r.cooldown_ms));
        } else {
            policy_.observe_serial(r.wall_ms);
        }
    }
    return r;
}

DecodeMetrics Decoder::metrics() const {
    const auto active = lock();
    auto result = metrics_;
    result.guard = guard_.metrics();
    return result;
}

void Decoder::get_committed_logits(Output out) const {
    const auto active = lock();
    if (!target_ || !prompt_size_ || pending_) {
        throw std::logic_error("target logits unavailable at the logical output frontier");
    }
    target_->get_committed_logits(out);
}

}
