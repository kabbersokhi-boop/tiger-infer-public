#include "model.hpp"
#include "inference_error.hpp"
#include "internal.hpp"

#include <algorithm>
#include <chrono>
#include <limits>

namespace tiger {
namespace {

using Clock = std::chrono::steady_clock;

double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

Output row(Output buffer, std::size_t width, std::size_t t) {
    return buffer.subspan(width * t, width);
}

void residual(Output state, Input projected) {
    for (std::size_t i = 0; i < state.size(); ++i) {
        state[i] += projected[i];
    }
}

}

void Session::require_idle() const {
    if (staged_) {
        throw std::logic_error("resolve the pending batch before mutating the session");
    }
}

void Session::require_stage(std::uint64_t handle) const {
    if (!staged_ || handle != stage_handle_) {
        throw std::invalid_argument("stale or foreign batch handle");
    }
}

void Session::get_committed_logits(Output out) const {
    const auto lock = try_lock();
    if (!have_logits_) {
        throw std::logic_error("no committed next-token logits");
    }
    if (out.size() != vocabulary()) {
        throw std::invalid_argument("incorrect committed logit extent");
    }
    std::copy(b_.last.begin(), b_.last.end(), out.begin());
}

std::uint64_t Session::stage_batch(std::span<const std::uint32_t> ids, Output out, bool optimized, bool trace) {
    const auto lock = try_lock();
    if (activation_policy() != ActivationPolicy::fp32) {
        throw std::invalid_argument("staged verification is unavailable with experimental INT8 activations");
    }
    require_idle();
    const auto start = cache_.length();
    const auto count = ids.size();
    const auto vocab = vocabulary();
    if (!count || count > max_batch || count > cache_.capacity() - start || out.size() != count * vocab) {
        throw std::invalid_argument("incorrect batch logit extent, batch length or context overflow");
    }
    detail::disallow_overlap(ids.data(), ids.size_bytes(), out.data(), out.size_bytes());
    if (!std::all_of(ids.begin(), ids.end(), [&](auto token) { return model_->accepts(token); })) {
        throw std::invalid_argument("candidate token is outside the verified vocabulary");
    }
    const std::lock_guard physical(compute_slot());
    // Issued under the process-wide slot. Zero is reserved and exhaustion
    // must fail before touching KV.
    static std::uint64_t next_handle = 0;
    if (next_handle == std::numeric_limits<std::uint64_t>::max()) {
        throw std::overflow_error("batch handle space exhausted");
    }
    const auto begin = Clock::now();
    const auto previously_evaluated = metrics_.evaluated_tokens;
    try {
        boundary(true);
        cache_.prepare(start + count);
        if (optimized && count != 1) {
            batch_step(ids, start, trace);
        } else {
            const auto selected = std::span(trace_layers_).first(trace_layer_count_);
            for (std::size_t t = 0; t < count; ++t) {
                const auto width = batch_trace_rows() * trace_width();
                const auto states = trace ? row(batch_.trace, width, t) : Output{};
                step(ids[t], start + t, true, trace ? selected : std::span<const std::uint32_t>{}, states);
                std::copy(b_.next.begin(), b_.next.end(), row(batch_.logits, vocab, t).begin());
                boundary();
            }
        }
        boundary(true);
    } catch (...) {
        cache_.discard(start);
        ++metrics_.failed_stages;
        metrics_.computed_stage_tokens += metrics_.evaluated_tokens - previously_evaluated;
        metrics_.guarded_wall_ms += ms(begin);
        throw;
    }
    metrics_.computed_stage_tokens += count;
    std::copy_n(batch_.logits.begin(), count * vocab, out.begin());
    stage_handle_ = ++next_handle;
    staged_trace_ = trace;
    staged_ = count;
    metrics_.guarded_wall_ms += ms(begin);
    return stage_handle_;
}

void Session::get_staged_trace(std::uint64_t handle, Output out) const {
    const auto lock = try_lock();
    require_stage(handle);
    if (!staged_trace_ || out.size() != staged_ * batch_trace_rows() * trace_width()) {
        throw std::invalid_argument("no staged diagnostic trace or incorrect extent");
    }
    std::copy_n(batch_.trace.begin(), out.size(), out.begin());
}

void Session::finish_stage(std::size_t accepted) {
    cache_.commit_prefix(cache_.length() + accepted);
    if (accepted) {
        const auto logits = row(batch_.logits, vocabulary(), accepted - 1);
        std::copy(logits.begin(), logits.end(), b_.last.begin());
        have_logits_ = true;
    }
    metrics_.committed_tokens += accepted;
    metrics_.rejected_tokens += staged_ - accepted;
    staged_ = 0;
    staged_trace_ = false;
}

void Session::commit_prefix(std::uint64_t handle, std::size_t accepted) {
    const auto lock = try_lock();
    require_stage(handle);
    if (accepted > staged_) {
        throw std::invalid_argument("accepted prefix exceeds the staged batch");
    }
    if (cancelled()) {
        finish_stage(0);
        throw Cancelled("inference cancelled");
    }
    finish_stage(accepted);
}

void Session::rollback(std::uint64_t handle) {
    const auto lock = try_lock();
    require_stage(handle);
    finish_stage(0);
}

void Session::batch_step(std::span<const std::uint32_t> ids, std::size_t start, bool trace, BatchHead head) {
    const auto& c = model_->config();
    const auto h = c.embedding, kv = c.kv_heads * c.head_dimension, ff = c.intermediate;
    const auto n = ids.size(), width = trace_width(), trace_stride = batch_trace_rows() * width;
    auto& b = batch_;
    const auto project = [&](const TensorView& matrix, Output inputs, Output outputs, Kernel kernel, bool head = false) {
        const auto cols = matrix.info().dimensions[0], rows = matrix.info().rows;
        // Cap each guarded tile by rows and approximately sixteen million
        // token/weight products. Scalar uses smaller tiles.
        const std::size_t budget = kernel == Kernel::scalar ? 2 * 1024 * 1024 : 16 * 1024 * 1024;
        const auto tile = std::clamp(budget / (n * cols), std::size_t{64}, std::size_t{16384});
        double compute = 0;
        for (std::size_t first = 0; first < rows; first += tile) {
            const auto tick = Clock::now();
            matrix.batch_rows(first, std::min(tile, rows - first), n, inputs.first(n * cols),
                              outputs.subspan(first), rows, kernel);
            const auto elapsed = ms(tick);
            compute += elapsed;
            if (head) {
                metrics_.output_ms += elapsed;
            }
            boundary();
        }
        return compute;
    };

    for (std::size_t t = 0; t < n; ++t) {
        model_->embedding_.read_row(ids[t], row(b.state, h, t));
    }
    std::size_t selected = 0;
    for (std::size_t i = 0; i < c.layers; ++i) {
        const auto& layer = model_->layers_[i];
        const bool tap_layer = trace && selected < trace_layer_count_ && trace_layers_[selected] == i;
        std::size_t trace_offset = 0;
        const auto tap = [&](Output buffer, std::size_t size) {
            if (tap_layer) {
                for (std::size_t t = 0; t < n; ++t) {
                    std::copy_n(buffer.data() + t * size, size,
                                b.trace.data() + t * trace_stride + selected * width + trace_offset);
                }
                trace_offset += size;
            }
        };
        const auto normalize = [&](const TensorView& weights, Output out) {
            weights.read_row(0, b_.weight);
            for (std::size_t t = 0; t < n; ++t) {
                rmsnorm_avx2(row(b.state, h, t), b_.weight, c.rms_epsilon, row(out, h, t));
            }
        };
        const auto biased = [&](const TensorView& matrix, const TensorView& bias, Output dest, std::size_t size) {
            const double elapsed = project(matrix, b.norm, dest, body_);
            const auto vec = b_.weight.first(size);
            bias.read_row(0, vec);
            for (std::size_t t = 0; t < n; ++t) {
                residual(row(dest, size, t), vec);
            }
            return elapsed;
        };

        const double cooldown = guard().metrics().cooldown_ms;
        auto tick = Clock::now();
        normalize(layer.norm_attn, b.norm);
        tap(b.norm, h);
        biased(layer.query, layer.bias_q, b.query, h);
        biased(layer.key, layer.bias_k, b.key, kv);
        biased(layer.value, layer.bias_v, b.value, kv);
        for (std::size_t t = 0; t < n; ++t) {
            rope_.rotate(start + t, row(b.query, h, t));
            rope_.rotate(start + t, row(b.key, kv, t));
            cache_.append(i, start + t, row(b.key, kv, t), row(b.value, kv, t));
            // Only the current position and the prior prefix are visible.
            cache_.attend(i, start + t + 1, row(b.query, h, t), row(b.attention, h, t), b_.scores);
            boundary();
        }
        tap(b.query, h);
        tap(b.key, kv);
        tap(b.value, kv);
        tap(b.attention, h);
        project(layer.attention_out, b.attention, b.projection, body_);
        residual(b.state.first(n*h), b.projection.first(n*h));
        tap(b.state, h);
        const double before_ffn = guard().metrics().cooldown_ms;
        metrics_.attention_ms += std::max(0.0, ms(tick) - (before_ffn - cooldown));
        boundary();

        tick = Clock::now();
        const double ffn_cooldown = guard().metrics().cooldown_ms;
        normalize(layer.norm_ffn, b.norm);
        tap(b.norm, h);
        project(layer.gate, b.norm, b.gate, body_);
        project(layer.up, b.norm, b.up, body_);
        swiglu(b.gate.first(n*ff), b.up.first(n*ff), b.glu.first(n*ff));
        tap(b.glu, ff);
        project(layer.down, b.glu, b.projection, body_);
        residual(b.state.first(n*h), b.projection.first(n*h));
        tap(b.state, h);
        selected += tap_layer;
        metrics_.ffn_ms += std::max(0.0, ms(tick) - (guard().metrics().cooldown_ms - ffn_cooldown));
        boundary();
    }
    metrics_.evaluated_tokens += n;
    if (head == BatchHead::none) {
        return;
    }
    if (head == BatchHead::last) {
        finish_head(row(b.state, h, n - 1));
        return;
    }
    model_->norm_.read_row(0, b_.weight);
    for (std::size_t t = 0; t < n; ++t) {
        rmsnorm_avx2(row(b.state, h, t), b_.weight, c.rms_epsilon, row(b.norm, h, t));
        if (trace) {
            auto final = b.trace.subspan(t * trace_stride + selected * width, width);
            std::fill(final.begin(), final.end(), 0);
            std::copy_n(b.state.data() + t*h, h, final.begin());
            std::copy_n(b.norm.data() + t*h, h, final.begin() + h);
        }
    }
    project(model_->output_, b.norm, b.logits, head_, true);
    for (std::size_t t = 0; t < n; ++t) {
        auto out = row(b.logits, c.vocabulary, t);
        for (std::size_t i = 0; i < c.vocabulary; ++i) {
            if (!model_->valid_[i]) {
                out[i] = -std::numeric_limits<float>::infinity();
            } else if (!std::isfinite(out[i])) {
                throw std::runtime_error("nonfinite valid-token staged logit");
            }
        }
    }
    metrics_.output_calls += n;
}

}
