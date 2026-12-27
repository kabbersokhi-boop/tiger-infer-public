#include "model.hpp"
#include "inference_error.hpp"
#include "gguf_reader.hpp"
#include "internal.hpp"

#include <algorithm>
#include <chrono>
#include <string>

namespace tiger {
namespace {

using gguf_detail::add;
using gguf_detail::multiply;
using Clock = std::chrono::steady_clock;

double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

const ModelConfig& checked_model(const std::shared_ptr<const Model>& model, std::size_t capacity) {
    if (!model || capacity == 0 || capacity > Session::max_context || capacity > model->config().context) {
        throw std::invalid_argument("session capacity exceeds the supported engine or model context");
    }
    return model->config();
}

std::size_t workspace_count(const ModelConfig& c, std::size_t capacity) {
    const auto core = add(multiply(6, c.embedding), multiply(2, multiply(c.kv_heads, c.head_dimension)));
    return add(add(add(core, multiply(3, c.intermediate)), capacity), multiply(2, c.vocabulary));
}

std::size_t trace_width(const ModelConfig& c) {
    return add(add(multiply(6, c.embedding), multiply(2, multiply(c.kv_heads, c.head_dimension))),
               c.intermediate);
}

std::size_t per_batch_token(const ModelConfig& c) {
    const auto states = add(trace_width(c) - c.embedding, multiply(2, c.intermediate));
    const auto trace = multiply(std::min(c.layers, std::size_t{3}) + 1, trace_width(c));
    return add(add(states, c.vocabulary), trace);
}

std::size_t batch_count(const ModelConfig& c, std::size_t capacity) {
    return multiply(per_batch_token(c), std::min(capacity, max_batch));
}

CacheOptions checked_cache(const std::shared_ptr<const Model>& model, CacheOptions cache,
                           Kernel body, Kernel head) {
#ifdef TIGER_PORTABLE
    for (const auto kernel : {body, head}) {
        if (kernel == Kernel::avx2) detail::require_avx2();
        if (kernel == Kernel::avx512) detail::require_avx512();
    }
#endif
    if (cache.reuse_prefix && !cache.runtime) {
        throw std::invalid_argument("prefix reuse requires a paged runtime");
    }
    if (cache.runtime && &cache.runtime->model() != model.get()) {
        throw std::invalid_argument("cache runtime belongs to a different model");
    }
    if (cache.activation == ActivationPolicy::int8_vnni) {
        if (cache.prefill != PrefillPolicy::serial) {
            throw std::invalid_argument("experimental INT8 requires serial prefill");
        }
        detail::require_vnni();
    }
    cache.prefix.body = body;
    cache.prefix.head = head;
    cache.prefix.activation = cache.activation;
    return cache;
}

void require_prefix_arithmetic(Kernel body, Kernel head) {
    if (!detail::canonical_fp_environment()) {
        throw std::invalid_argument("prefix reuse requires round-to-nearest with gradual underflow");
    }
    if (body != Kernel::scalar || head != Kernel::scalar) {
        std::array<bool, 4> valid{};
        detail::parallel_rows(4, [&](std::size_t row) {
            valid[row] = detail::canonical_fp_environment();
            return true;
        });
        if (!std::ranges::all_of(valid, [](bool ready) { return ready; })) {
            throw std::invalid_argument("prefix reuse requires canonical OpenMP arithmetic");
        }
    }
}

std::size_t session_bytes(const ModelConfig& c, std::size_t capacity, const CacheRuntime* runtime) {
    const auto rope = multiply(multiply(c.rope_dimension, capacity), sizeof(float));
    if (runtime && capacity > runtime->context_capacity()) {
        throw std::invalid_argument("session capacity exceeds the cache runtime capacity");
    }
    const auto kv = runtime ? multiply(kv_blocks_for(capacity, runtime->page_size()), sizeof(Page))
                            : multiply(c.kv_bytes_per_token(), capacity);
    const auto work = multiply(add(workspace_count(c, capacity), batch_count(c, capacity)), sizeof(float));
    // Per-vector allocator rounding, cache frontiers, guard state and object storage.
    return add(add(add(rope, kv), work), 128 * 1024);
}

void add_in_place(Output dest, Input source) {
    for (std::size_t i = 0; i < dest.size(); ++i) {
        dest[i] += source[i];
    }
}

}

std::mutex& Session::compute_slot() {
    static std::mutex slot;
    return slot;
}

GGUFModel Model::load(const std::filesystem::path& path, bool guarded, GuardMetrics& metrics, int guard_pause) {
    WorkGuard guard(guarded, guard_pause);
    GGUFModel result(path, guarded ? &guard : nullptr);
    metrics = guard.metrics();
    return result;
}

Model::Model(const std::filesystem::path& path, bool guarded, int guard_pause)
    : file_(load(path, guarded, load_guard_, guard_pause)),
      reservation_(add(add(multiply(config().layers, sizeof(Layer)), config().vocabulary), 64 * 1024)),
      embedding_(file_.tensor("token_embd.weight")),
      output_(file_.tensor(config().tied_embeddings ? "token_embd.weight" : "output.weight")),
      norm_(file_.tensor("output_norm.weight")) {
    valid_.reserve(config().vocabulary);
    file_.metadata("tokenizer.ggml.token_type").visit_array([](void* context, MetadataScalar value) {
        const auto type = std::get<std::int64_t>(value);
        if (type < 1 || type > 6) {
            throw std::invalid_argument("unsupported GGUF tokenizer token type");
        }
        static_cast<std::vector<std::uint8_t>*>(context)->push_back(type != 5);
    }, &valid_);
    if (!accepts(static_cast<std::uint32_t>(config().eos))) {
        throw std::invalid_argument("Qwen EOS token is masked");
    }
    layers_.reserve(config().layers);
    for (std::size_t i = 0; i < config().layers; ++i) {
        const auto prefix = "blk." + std::to_string(i) + ".";
        const auto get = [&](const char* suffix) { return file_.tensor(prefix + suffix); };
        layers_.push_back({
            get("attn_norm.weight"), get("attn_q.weight"), get("attn_k.weight"), get("attn_v.weight"),
            get("attn_q.bias"), get("attn_k.bias"), get("attn_v.bias"), get("attn_output.weight"),
            get("ffn_norm.weight"), get("ffn_gate.weight"), get("ffn_up.weight"), get("ffn_down.weight")
        });
    }
}

Session::Session(std::shared_ptr<const Model> model, std::size_t capacity,
                 Kernel body, Kernel head, bool guarded, CacheOptions cache, int guard_pause)
    : Session(std::move(model), capacity, body, head, guarded, nullptr, nullptr, std::move(cache), guard_pause) {}

Session::Session(std::shared_ptr<const Model> model, std::size_t capacity, Kernel body, Kernel head, bool guarded,
                 WorkGuard* shared_guard, const std::atomic<bool>* request_cancel, CacheOptions cache, int guard_pause)
    : model_(std::move(model)), body_(body), head_(head),
      cache_options_(checked_cache(model_, std::move(cache), body, head)),
      reservation_(session_bytes(checked_model(model_, capacity), capacity, cache_options_.runtime.get())),
      rope_(model_->config(), capacity), cache_(model_->config(), capacity, cache_options_.runtime),
      workspace_(workspace_count(model_->config(), capacity)),
      batch_workspace_(batch_count(model_->config(), capacity)), guard_(guarded && !shared_guard, guard_pause),
      shared_guard_(shared_guard), request_cancel_(request_cancel) {
    const auto& c = model_->config();
    const auto h = c.embedding;
    const auto kv = c.kv_heads * c.head_dimension;
    const auto ff = c.intermediate;
    if (cache_options_.activation == ActivationPolicy::int8_vnni) {
        activation_workspace_.emplace(std::max(h, ff));
    }
    Output free(workspace_);
    const auto take = [&](std::size_t length) {
        const auto part = free.first(length);
        free = free.subspan(length);
        return part;
    };
    b_ = {take(h), take(h), take(h), take(kv), take(kv), take(h), take(h), take(h),
          take(ff), take(ff), take(ff), take(capacity), take(c.vocabulary), take(c.vocabulary)};
    free = batch_workspace_;
    const auto count = std::min(capacity, max_batch);
    batch_ = {take(h * count), take(h * count), take(h * count), take(kv * count),
              take(kv * count), take(h * count), take(h * count), take(ff * count),
              take(ff * count), take(ff * count), take(c.vocabulary * count), free};
    for (const auto layer : {std::size_t{0}, c.layers / 2, c.layers - 1}) {
        if (!trace_layer_count_ || trace_layers_[trace_layer_count_ - 1] != layer) {
            trace_layers_[trace_layer_count_++] = static_cast<std::uint32_t>(layer);
        }
    }
}

std::unique_lock<std::mutex> Session::try_lock() const {
    std::unique_lock lock(writer_, std::try_to_lock);
    if (!lock.owns_lock()) {
        throw std::runtime_error("inference session is already active");
    }
    return lock;
}

bool Session::cancelled() const noexcept {
    return cancelled_.load(std::memory_order_relaxed) ||
        (request_cancel_ && request_cancel_->load(std::memory_order_relaxed));
}

void Session::boundary(bool force) {
    if (cancelled()) {
        throw Cancelled("inference cancelled");
    }
    guard().check(request_cancel_ ? request_cancel_ : &cancelled_, force);
}

void Session::copy_committed_kv(std::size_t position, std::span<std::uint16_t> out) const {
    const auto lock = try_lock();
    cache_.copy_committed_position(position, out);
}

void Session::prefill(std::span<const std::uint32_t> ids, Output out) {
    evaluate(ids, out, {}, {}, true, true);
}

void Session::prefill_history(std::span<const std::uint32_t> ids, Output out) {
    evaluate(ids, out, {}, {}, true);
}

void Session::forward(std::uint32_t id, Output out) {
    evaluate({&id, 1}, out, {}, {});
}

void Session::trace(std::uint32_t id, Output out, std::span<const std::uint32_t> layers, Output states) {
    evaluate({&id, 1}, out, layers, states);
}

std::size_t Session::trace_width() const noexcept {
    return tiger::trace_width(model_->config());
}

void Session::evaluate(std::span<const std::uint32_t> ids, Output out,
                       std::span<const std::uint32_t> layers, Output states,
                       bool prefill, bool cache_prompt) {
    const auto lock = try_lock();
    require_idle();
    const auto start = cache_.length();
    const auto& c = model_->config();
    const auto width = trace_width();
    if (ids.empty() || ids.size() > cache_.capacity() - start || out.size() != c.vocabulary) {
        throw std::invalid_argument("empty input, context overflow, or incorrect logit buffer");
    }
    detail::disallow_overlap(ids.data(), ids.size_bytes(), out.data(), out.size_bytes());
    if (!std::all_of(ids.begin(), ids.end(), [&](auto id) { return model_->accepts(id); })) {
        throw std::invalid_argument("input token is outside the verified vocabulary");
    }
    if (!states.empty() || !layers.empty()) {
        if (ids.size() != 1 || layers.size() > c.layers || states.size() != (layers.size() + 1) * width ||
            !std::is_sorted(layers.begin(), layers.end()) ||
            std::adjacent_find(layers.begin(), layers.end()) != layers.end() ||
            (!layers.empty() && layers.back() >= c.layers)) {
            throw std::invalid_argument("incorrect trace shape or layer selection");
        }
    }
    if (!states.empty()) {
        detail::disallow_overlap(layers.data(), layers.size_bytes(), states.data(), states.size_bytes());
        detail::disallow_overlap(layers.data(), layers.size_bytes(), out.data(), out.size_bytes());
        detail::disallow_overlap(out.data(), out.size_bytes(), states.data(), states.size_bytes());
    }
    const std::lock_guard physical(compute_slot());
    const auto begin = Clock::now();
    const bool share = cache_prompt && cache_options_.reuse_prefix && start == 0;
    std::size_t reused = 0;
    try {
        boundary(true);
        if (share) {
            require_prefix_arithmetic(body_, head_);
            reused = cache_.attach(cache_options_.prefix, ids);
        }
        cache_.prepare(start + ids.size());
        const bool batched = prefill && cache_options_.prefill == PrefillPolicy::batched;
        for (std::size_t i = reused; i < ids.size();) {
            const auto count = batched ? std::min(max_batch, ids.size() - i) : 1;
            const bool last = i + count == ids.size();
            if (count == 1) {
                step(ids[i], start + i, last, layers, states);
            } else {
                batch_step(ids.subspan(i, count), start + i, false, last ? BatchHead::last : BatchHead::none);
            }
            i += count;
            if (batched) {
                boundary();
            }
        }
        boundary(true);
        cache_.commit(start + ids.size());
    } catch (...) {
        cache_.discard(start);
        const double elapsed = ms(begin);
        metrics_.guarded_wall_ms += elapsed;
        if (cache_prompt) {
            metrics_.prefill_ms += elapsed;
        } else if (prefill) {
            metrics_.history_prefill_ms += elapsed;
        }
        throw;
    }
    metrics_.committed_tokens += ids.size();
    std::copy(b_.next.begin(), b_.next.end(), b_.last.begin());
    std::copy(b_.last.begin(), b_.last.end(), out.begin());
    have_logits_ = true;
    if (share) {
        try {
            cache_.publish(cache_options_.prefix, ids);
        } catch (const std::exception&) {
            // Prompt execution has committed; registry population is optional.
            ++metrics_.prefix_publish_failures;
        }
    }
    if (cache_prompt) {
        cache_.record_prefill(reused, ids.size() - reused);
        metrics_.reused_prompt_tokens += reused;
        metrics_.computed_prompt_tokens += ids.size() - reused;
        metrics_.prefill_ms += ms(begin);
    } else if (prefill) {
        metrics_.history_tokens += ids.size();
        metrics_.history_prefill_ms += ms(begin);
    }
    metrics_.guarded_wall_ms += ms(begin);
}

void Session::step(std::uint32_t token, std::size_t position, bool head,
                   std::span<const std::uint32_t> selected_layers, Output states) {
    const auto& c = model_->config();
    auto& b = b_;
    model_->embedding_.read_row(token, b.state);
    std::size_t selected = 0;
    const auto prepare = [&](Input x) {
        if (activation_workspace_) {
            activation_workspace_->prepare(x);
        }
    };
    const auto project = [&](const TensorView& matrix, Input x, Output y) {
        if (!activation_workspace_ || matrix.info().type != TensorType::q4_0) {
            matrix.gemv(x, y, matrix.info().type == TensorType::f32 ? Kernel::scalar : body_);
            return;
        }
        const auto stride = packed_size(1, x.size());
        const auto tile = std::max(std::size_t{64}, (16 * 1024 * 1024) / x.size());
        const auto packed = matrix.bytes();
        for (std::size_t first = 0; first < y.size(); first += tile) {
            const auto rows = std::min(tile, y.size() - first);
            activation_workspace_->gemv(packed.subspan(first * stride, rows * stride), y.subspan(first, rows), Int8Dot::vnni);
            if (first + rows < y.size()) {
                boundary();
            }
        }
        ++metrics_.vnni_projections;
    };
    const auto biased = [&](const TensorView& matrix, const TensorView& bias, Output out) {
        project(matrix, b.norm, out);
        const auto temp = b.weight.first(out.size());
        bias.read_row(0, temp);
        add_in_place(out, temp);
    };
    for (std::size_t i = 0; i < c.layers; ++i) {
        const auto& layer = model_->layers_[i];
        Output trace;
        if (selected < selected_layers.size() && selected_layers[selected] == i) {
            trace = states.subspan(selected++ * trace_width(), trace_width());
        }
        const auto tap = [&](Input from) {
            if (!trace.empty()) {
                std::copy(from.begin(), from.end(), trace.begin());
                trace = trace.subspan(from.size());
            }
        };

        auto tick = Clock::now();
        layer.norm_attn.read_row(0, b.weight);
        rmsnorm_avx2(b.state, b.weight, c.rms_epsilon, b.norm);
        tap(b.norm);
        prepare(b.norm);
        biased(layer.query, layer.bias_q, b.query);
        biased(layer.key, layer.bias_k, b.key);
        biased(layer.value, layer.bias_v, b.value);
        rope_.rotate(position, b.query);
        rope_.rotate(position, b.key);
        tap(b.query);
        tap(b.key);
        tap(b.value);
        cache_.append(i, position, b.key, b.value);
        cache_.attend(i, position + 1, b.query, b.attention, b.scores);
        tap(b.attention);
        prepare(b.attention);
        project(layer.attention_out, b.attention, b.projection);
        add_in_place(b.state, b.projection);
        tap(b.state);
        metrics_.attention_ms += ms(tick);
        boundary();

        tick = Clock::now();
        layer.norm_ffn.read_row(0, b.weight);
        rmsnorm_avx2(b.state, b.weight, c.rms_epsilon, b.norm);
        tap(b.norm);
        prepare(b.norm);
        project(layer.gate, b.norm, b.gate);
        project(layer.up, b.norm, b.up);
        swiglu(b.gate, b.up, b.glu);
        tap(b.glu);
        prepare(b.glu);
        project(layer.down, b.glu, b.projection);
        add_in_place(b.state, b.projection);
        tap(b.state);
        metrics_.ffn_ms += ms(tick);
        boundary();
    }
    ++metrics_.evaluated_tokens;
    if (!head) {
        return;
    }
    const auto final = states.empty() ? Output{} :
        states.subspan(selected_layers.size() * trace_width(), trace_width());
    finish_head(b.state, final);
}

void Session::finish_head(Input hidden, Output trace) {
    const auto& c = model_->config();
    auto& b = b_;
    model_->norm_.read_row(0, b.weight);
    rmsnorm_avx2(hidden, b.weight, c.rms_epsilon, b.norm);
    if (!trace.empty()) {
        std::ranges::fill(trace, 0);
        std::ranges::copy(hidden, trace.begin());
        std::ranges::copy(b.norm, trace.begin() + c.embedding);
    }
    // Scalar pages are bounded so full reference-head work can observe cancellation.
    const std::size_t tile = head_ == Kernel::scalar ? 2048 : 16384;
    for (std::size_t first = 0; first < b.next.size(); first += tile) {
        const auto tick = Clock::now();
        model_->output_.gemv_rows(first, b.norm, b.next.subspan(first, std::min(tile, b.next.size() - first)),
                                 model_->output_.info().type == TensorType::f32 ? Kernel::scalar : head_);
        metrics_.output_ms += ms(tick);
        boundary();
    }
    for (std::size_t i = 0; i < c.vocabulary; ++i) {
        if (!model_->valid_[i]) {
            b.next[i] = -std::numeric_limits<float>::infinity();
        } else if (!std::isfinite(b.next[i])) {
            throw std::runtime_error("nonfinite valid-token logit");
        }
    }
    ++metrics_.output_calls;
}

std::uint32_t Session::next_token() const {
    const auto lock = try_lock();
    if (!have_logits_) {
        throw std::logic_error("no committed next-token logits");
    }
    return static_cast<std::uint32_t>(std::max_element(b_.last.begin(), b_.last.end()) - b_.last.begin());
}

void Session::reset() {
    const auto lock = try_lock();
    require_idle();
    cache_.discard(0);
    have_logits_ = false;
    cancelled_.store(false, std::memory_order_relaxed);
}

void Session::truncate(std::size_t length) {
    const auto lock = try_lock();
    require_idle();
    if (length > cache_.length()) {
        throw std::invalid_argument("cannot truncate beyond committed context");
    }
    if (length != cache_.length()) {
        cache_.discard(length);
        have_logits_ = false;
    }
}

SessionMetrics Session::metrics() const {
    const auto lock = try_lock();
    SessionMetrics result = metrics_;
    result.length = cache_.length();
    result.capacity = cache_.capacity();
    result.kv_bytes = cache_.bytes();
    result.kv_backing_bytes = cache_.paged() ? 0 : cache_.bytes();
    result.kv_blocks = cache_.blocks();
    result.kv_page_size = cache_.paged() ? cache_.page_size() : 0;
    result.rope_bytes = rope_.bytes();
    result.workspace_bytes = workspace_.size() * sizeof(float);
    result.activation_workspace_bytes = activation_workspace_ ? activation_workspace_->reserved_bytes() : 0;
    result.reserved_bytes = reservation_.bytes() + result.activation_workspace_bytes;
    result.staged_tokens = staged_;
    result.batch_workspace_bytes = batch_workspace_.size() * sizeof(float);
    result.staged_logit_bytes = batch_.logits.size_bytes();
    result.diagnostic_bytes = batch_.trace.size_bytes();
    result.staged_kv_bytes = staged_ * model_->config().kv_bytes_per_token();
    result.guard = guard().metrics();
    return result;
}

}
