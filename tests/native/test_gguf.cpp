#include "gguf.hpp"
#include "model.hpp"
#include "speculative.hpp"
#include <cmath>
#include <cfenv>
#include <sys/mman.h>

#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstring>
#include <limits>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

using Buffer = std::vector<std::uint8_t>;

void require(bool valid, const char* error) {
    if (!valid) {
        throw std::runtime_error(error);
    }
}

void number(Buffer& out, std::uint64_t value, unsigned width = 4) {
    for (unsigned i = 0; i < width; ++i) {
        out.push_back(static_cast<std::uint8_t>(value >> (8 * i)));
    }
}

void text(Buffer& out, std::string_view value) {
    number(out, value.size(), 8);
    out.insert(out.end(), value.begin(), value.end());
}

void key(Buffer& out, std::string_view name, unsigned type) {
    text(out, name);
    number(out, type);
}

void pad(Buffer& out) {
    out.resize((out.size() + 31) / 32 * 32);
}

struct Fixture {
    Buffer bytes;
    std::size_t tensor_start;
};

Fixture fixture(unsigned layers = 1) {
    struct Spec {
        std::string name;
        unsigned width;
        unsigned rows;
        bool packed;
    };
    const std::array layer_zero{
        Spec{"token_embd.weight", 32, 4, true}, Spec{"output_norm.weight", 32, 0, false},
        Spec{"blk.0.attn_q.weight", 32, 32, true}, Spec{"blk.0.attn_q.bias", 32, 0, false},
        Spec{"blk.0.attn_k.weight", 32, 16, true}, Spec{"blk.0.attn_k.bias", 16, 0, false},
        Spec{"blk.0.attn_v.weight", 32, 16, true}, Spec{"blk.0.attn_v.bias", 16, 0, false},
        Spec{"blk.0.attn_output.weight", 32, 32, true}, Spec{"blk.0.attn_norm.weight", 32, 0, false},
        Spec{"blk.0.ffn_norm.weight", 32, 0, false}, Spec{"blk.0.ffn_gate.weight", 32, 32, true},
        Spec{"blk.0.ffn_up.weight", 32, 32, true}, Spec{"blk.0.ffn_down.weight", 32, 32, true},
    };
    std::vector<Spec> specs(layer_zero.begin(), layer_zero.end());
    for (unsigned layer = 1; layer < layers; ++layer) {
        for (auto spec : layer_zero) {
            if (spec.name.starts_with("blk.0.")) {
                spec.name.replace(4, 1, std::to_string(layer));
                specs.push_back(std::move(spec));
            }
        }
    }
    Buffer header{'G', 'G', 'U', 'F'};
    number(header, 3);
    number(header, specs.size(), 8);
    number(header, 17, 8);
    const auto string_metadata = [&](std::string_view name, std::string_view value) {
        key(header, name, 8);
        text(header, value);
    };
    const auto uint_metadata = [&](std::string_view name, unsigned value) {
        key(header, name, 4);
        number(header, value);
    };
    string_metadata("general.architecture", "qwen2");
    uint_metadata("general.quantization_version", 2);
    uint_metadata("qwen2.embedding_length", 32);
    uint_metadata("qwen2.block_count", layers);
    uint_metadata("qwen2.feed_forward_length", 32);
    uint_metadata("qwen2.attention.head_count", 4);
    uint_metadata("qwen2.attention.head_count_kv", 2);
    uint_metadata("qwen2.context_length", 2048);
    key(header, "qwen2.rope.freq_base", 6);
    number(header, std::bit_cast<std::uint32_t>(1000000.0f));
    key(header, "qwen2.attention.layer_norm_rms_epsilon", 6);
    number(header, std::bit_cast<std::uint32_t>(1e-6f));
    string_metadata("tokenizer.ggml.model", "gpt2");
    string_metadata("tokenizer.ggml.pre", "qwen2");
    key(header, "tokenizer.ggml.tokens", 9);
    number(header, 8);
    number(header, 4, 8);
    for (auto token : {"a", "b", "ab", "<eos>"}) {
        text(header, token);
    }
    key(header, "tokenizer.ggml.token_type", 9);
    number(header, 5);
    number(header, 4, 8);
    for (int type : {1, 1, 1, 3}) {
        number(header, type);
    }
    key(header, "tokenizer.ggml.merges", 9);
    number(header, 8);
    number(header, 1, 8);
    text(header, "a b");
    uint_metadata("tokenizer.ggml.eos_token_id", 3);
    string_metadata("tokenizer.chat_template", "{{ messages[0].content }}");

    Buffer tensors;
    for (const auto& spec : specs) {
        text(header, spec.name);
        number(header, spec.rows ? 2 : 1);
        number(header, spec.width, 8);
        if (spec.rows) {
            number(header, spec.rows, 8);
        }
        number(header, spec.packed ? 2 : 0);
        pad(tensors);
        number(header, tensors.size(), 8);
        if (spec.packed) {
            for (unsigned i = 0; i < spec.rows; ++i) {
                number(tensors, 0x3800, 2);
                tensors.insert(tensors.end(), 16, 0x99);
            }
        } else {
            for (unsigned i = 0; i < spec.width; ++i) {
                number(tensors, std::bit_cast<std::uint32_t>(0.5f));
            }
        }
    }
    pad(header);
    const auto tensor_start = header.size();
    header.insert(header.end(), tensors.begin(), tensors.end());
    return {std::move(header), tensor_start};
}

class TempFile {
public:
    TempFile() {
        auto directory = std::filesystem::temp_directory_path() / "tiger-gguf-XXXXXX";
        auto candidate = directory.string();
        if (!mkdtemp(candidate.data())) {
            throw std::runtime_error("mkdtemp failed");
        }
        folder_ = candidate;
        path = folder_ / "fixture.gguf";
    }

    ~TempFile() {
        std::error_code error;
        std::filesystem::remove_all(folder_, error);
    }

    void write(const Buffer& data) const {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(data.data()), data.size());
        if (!out) {
            throw std::runtime_error("fixture write failed");
        }
    }

    std::filesystem::path path;

private:
    std::filesystem::path folder_;
};

bool rejected(const TempFile& file, const Buffer& bytes) {
    file.write(bytes);
    try {
        tiger::GGUFModel model(file.path);
        const auto info = model.tensor("token_embd.weight");
        require(info.bytes().size() == info.info().bytes, "validated span extent");
    } catch (const std::invalid_argument&) {
        return true;
    } catch (const std::overflow_error&) {
        return true;
    }
    return false;
}

void valid(const TempFile& file, const Fixture& f) {
    file.write(f.bytes);
    const auto view = [&] {
        tiger::GGUFModel original(file.path);
        auto model = std::move(original);
        require(model.tensors().size() == 14, "tensor count");
        require(model.config().tied_embeddings, "implicit tied output");
        const auto& tokens = model.metadata("tokenizer.ggml.tokens");
        require(tokens.count() == 4, "metadata array count");
        require(model.tensor("token_embd.weight").info().relative_offset == 0, "relative offset");
        require(model.resident_bytes() > 0, "mapped residency");
        return model.tensor("token_embd.weight");
    }();
    std::array<float, 32> row{};
    view.read_row(2, row);
    require(std::all_of(row.begin(), row.end(), [](float x) { return x == 0.5f; }), "row data");
    require(view.info().absolute_offset == f.tensor_start, "absolute offset");
    std::array<float, 4> out{};
    view.gemv(row, out, tiger::Kernel::scalar);
    require(std::all_of(out.begin(), out.end(), [](float x) { return x == 8; }), "mapped GEMV");
}

void malformed(const TempFile& file, const Fixture& f) {
    for (std::size_t cut : std::array<std::size_t, 5>{1, 24, 100, f.tensor_start - 1, f.bytes.size() - 1}) {
        require(rejected(file, Buffer(f.bytes.begin(), f.bytes.begin() + cut)), "truncated file");
    }
    auto data = f.bytes;
    data[8] = 0xff;
    data[9] = 0xff;
    require(rejected(file, data), "oversized table");
    data = f.bytes;
    data[f.tensor_start + 1] = 0x7c;
    require(rejected(file, data), "nonfinite Q4 scale");
}

void mutation(const TempFile& file, const Fixture& f) {
    std::mt19937 rng(5289);
    std::uniform_int_distribution<std::size_t> offset(0, f.bytes.size() - 1);
    std::size_t failures = 0;
    for (std::size_t i = 0; i < 240; ++i) {
        auto bytes = f.bytes;
        if (i % 4 == 0) {
            bytes.resize(offset(rng));
        } else {
            for (std::size_t j = 0; j <= i % 7; ++j) {
                const auto location = j % 2 ? offset(rng) : offset(rng) % f.tensor_start;
                bytes[location] ^= 1u << (rng() % 8);
            }
        }
        failures += rejected(file, bytes);
    }
    require(failures >= 60, "expected malformed mutations");
    std::cout << "240 mutations, " << failures << " controlled rejections\n";
}

template <typename F>
void invalid(F run) {
    try {
        run();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("expected invalid_argument");
}

void inference(const TempFile& file, const Fixture& f) {
    file.write(f.bytes);
    auto model = std::make_shared<tiger::Model>(file.path, false);
    tiger::Session session(model, 3, tiger::Kernel::scalar, tiger::Kernel::scalar, false);
    tiger::Session copy(model, 3, tiger::Kernel::avx2, tiger::Kernel::avx512, false);
    std::array<float, 4> logits{}, expected{};
    const std::array<std::uint32_t, 3> tokens{0, 2, 3};
    session.prefill(tokens, logits);
    for (auto id : tokens) {
        copy.forward(id, expected);
    }
    require(logits == expected, "prefill matches independent execution");
    require(copy.metrics().kv_bytes == 3 * model->config().kv_bytes_per_token(), "KV byte count");
    model.reset();
    session.truncate(1);
    session.prefill(std::span(tokens).subspan(1), logits);
    require(logits == expected, "rollback and replay");
    invalid([&] { session.forward(0, logits); });
    require(session.metrics().length == 3, "failed forward did not advance");
    auto ceiling_rejected = false;
    try {
        tiger::MemoryReservation too_large(tiger::engine_ceiling);
    } catch (const std::runtime_error&) {
        ceiling_rejected = true;
    }
    require(ceiling_rejected, "strict admission equality");
    using tiger::ThermalAction;
    require(tiger::thermal_action(100000, 90000, 100000) == ThermalAction::abort, "thermal abort");
    require(tiger::thermal_action(-1, 90000, 100000) == ThermalAction::abort, "telemetry unavailable");
    require(tiger::thermal_action(90000, 90000, 100000) == ThermalAction::pause, "thermal pause");
}

void attention() {
    tiger::ModelConfig c{};
    invalid([&] { tiger::KVCache invalid_cache(c, 2); });
    invalid([&] { tiger::Rope invalid_rope(c, 2); });
    c.layers = 1;
    c.attention_heads = 4;
    c.kv_heads = 2;
    c.head_dimension = c.rope_dimension = 4;
    c.rope_base = 10000;
    tiger::Rope rope(c, 2);
    std::array<float, 4> row{1, 2, 3, 4};
    rope.rotate(0, row);
    require(row == std::array<float, 4>{1, 2, 3, 4}, "RoPE identity");
    rope.rotate(1, row);
    const auto expected = std::cos(1.0) - 3 * std::sin(1.0);
    require(std::abs(row[0] - expected) < 1e-6, "split-half RoPE");
    tiger::KVCache cache(c, 2);
    std::array<float, 8> keys{}, v{1, 2, 3, 4, 8, 7, 6, 5}, w{3, 4, 5, 6, 6, 5, 4, 3};
    std::array<float, 16> q{}, out{};
    q.fill(10000);
    keys.fill(10000);
    std::array<float, 2> scores{};
    cache.append(0, 0, keys, v);
    invalid([&] { cache.attend(0, 2, q, out, scores); });
    cache.attend(0, 1, q, out, scores);
    require(out[0] == 1 && out[4] == 1 && out[8] == 8 && out[12] == 8, "causal GQA");
    cache.commit(1);
    cache.append(0, 1, keys, w);
    cache.attend(0, 2, q, out, scores);
    require(out[0] == 2 && out[8] == 7, "softmax stable on large equal scores");
    cache.discard(1);
    invalid([&] { cache.attend(0, 2, q, out, scores); });
}

void extended_attention() {
    tiger::ModelConfig c{};
    c.layers = c.attention_heads = c.kv_heads = 1;
    c.head_dimension = c.rope_dimension = 4;
    c.rope_base = 10000;
    tiger::Rope rope(c, 2048);
    tiger::KVCache cache(c, 2048);
    const std::array<float, 4> q{};
    std::array<float, 4> out{};
    std::vector<float> scores(2048);
    for (std::size_t pos = 0; pos < 2048; ++pos) {
        const float a = (pos % 2 == 0) ? 0.0f : 2.0f;
        const std::array<float, 4> v{a, 2 * a, 3 * a, 4 * a};
        std::array<float, 4> key{1, 2, 3, 4};
        rope.rotate(pos, key);
        if (pos == 1023 || pos == 1024 || pos == 1025 || pos == 2047) {
            for (std::size_t i = 0; i < 2; ++i) {
                const auto theta = static_cast<double>(pos) * (i == 0 ? 1.0 : 0.01);
                const double low = i + 1, high = i + 3;
                require(std::abs(key[i] - (low * std::cos(theta) - high * std::sin(theta))) < 1e-6,
                        "extended split-half RoPE cosine");
                require(std::abs(key[i + 2] - (high * std::cos(theta) + low * std::sin(theta))) < 1e-6,
                        "extended split-half RoPE sine");
            }
            invalid([&] { cache.attend(0, pos + 1, q, out, scores); });
            cache.append(0, pos, key, v);
            cache.attend(0, pos + 1, q, out, scores);
            const double uniform = 2.0 * ((pos + 1) / 2) / (pos + 1);
            require(std::abs(out[0] - uniform) < 1e-7 && std::abs(out[3] - 4 * uniform) < 4e-7,
                    "extended causal uniform attention reference");
        } else {
            cache.append(0, pos, key, v);
        }
    }
    cache.commit(2048);
    invalid([&] { rope.rotate(2048, out); });
    invalid([&] { cache.append(0, 2048, q, q); });
}

void head_boundaries() {
    const auto page = static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
    void* mapping = mmap(nullptr, 2 * page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    require(mapping != MAP_FAILED, "head guard-page map");
    struct Cleanup {
        void* data;
        std::size_t size;
        ~Cleanup() { munmap(data, size); }
    } cleanup{mapping, 2 * page};
    auto* end = static_cast<std::uint8_t*>(mapping) + page;
    require(mprotect(end, page, PROT_NONE) == 0, "head guard-page protect");
    for (auto type : {tiger::TensorType::q8_0, tiger::TensorType::q6_k}) {
        const auto layout = tiger::tensor_layout(type);
        const auto width = layout.block_elements * 2;
        const auto bytes = layout.block_bytes * 6;
        auto* xpacked = end - bytes;
        std::fill_n(xpacked, bytes, 0);
        const auto scale_offset = type == tiger::TensorType::q8_0 ? 0 : 208;
        std::vector<float> x(width, 1);
        for (std::size_t b = 0; b < 6; ++b) {
            auto* p = xpacked + b * layout.block_bytes;
            p[scale_offset] = 0xff;
            p[scale_offset + 1] = 0xfb;
            if (type == tiger::TensorType::q8_0) {
                std::fill_n(p + 2, 32, 128);
            } else {
                std::fill_n(p + 192, 16, 128);
            }
        }
        const auto ref = type == tiger::TensorType::q8_0 ? 65504.0f * 128 * width
                                                       : -65504.0f * 128 * 32 * width;
        for (auto kernel : {tiger::Kernel::scalar, tiger::Kernel::avx2, tiger::Kernel::avx512}) {
            std::array<float, 3> result{};
            tiger::head_gemv(type, {xpacked, bytes}, x, result, kernel);
            require(std::all_of(result.begin(), result.end(), [&](auto v) { return v == ref; }),
                    "extreme negative scale at guard-page boundary");
            invalid([&] { tiger::head_gemv(type, {xpacked, bytes - 1}, x, result, kernel); });
            xpacked[scale_offset + 1] = 0x7e;
            invalid([&] { tiger::head_gemv(type, {xpacked, bytes}, x, result, kernel); });
            xpacked[scale_offset + 1] = 0xfb;
        }
        std::memmove(xpacked - 1, xpacked, bytes);
        --xpacked;
        for (auto kernel : {tiger::Kernel::scalar, tiger::Kernel::avx2, tiger::Kernel::avx512}) {
            std::array<float, 3> result{};
            tiger::head_gemv(type, {xpacked, bytes}, x, result, kernel);
            require(result.front() == ref, "odd packed base address");
            x.front() = std::numeric_limits<float>::infinity();
            invalid([&] { tiger::head_gemv(type, {xpacked, bytes}, x, result, kernel); });
            x.front() = std::numeric_limits<float>::max();
            tiger::head_gemv(type, {xpacked, bytes}, x, result, kernel);
            require(std::isinf(result.front()) && std::signbit(result.front()) == std::signbit(ref),
                    "wide accumulation avoids intermediate nonfinite arithmetic");
            x.front() = 1;
        }
    }
}

void native_batches(const TempFile& file, const Fixture& f) {
    file.write(f.bytes);
    auto model = std::make_shared<tiger::Model>(file.path, false);
    tiger::Session s(model, 9, tiger::Kernel::avx2, tiger::Kernel::avx512, false);
    std::array<float, 4> prior{}, now{};
    std::array<float, 32> out{};
    const std::array<std::uint32_t, 8> ids{3, 2, 1, 0, 3, 2, 1, 0};
    s.forward(0, prior);
    const auto first = s.stage_batch(ids, out);
    s.get_committed_logits(now);
    require(prior == now && s.metrics().length == 1, "unpublished stage");
    s.commit_prefix(first, 0);
    s.get_committed_logits(now);
    require(prior == now, "zero prefix keeps logits");
    const auto second = s.stage_batch(ids, out);
    invalid([&] { s.commit_prefix(first, 8); });
    const std::array<float, 4> accepted{out[24], out[25], out[26], out[27]};
    s.commit_prefix(second, 7);
    s.get_committed_logits(now);
    require(now == accepted && s.metrics().length == 8, "partial commit logit alignment");
    s.forward(0, now);
    invalid([&] { s.stage_batch(std::span(ids).first(1), std::span(out).first(4)); });
}

void speculative_faults(const TempFile& file, const Fixture& f, bool paged = false) {
    file.write(f.bytes);
    auto model = std::make_shared<tiger::Model>(file.path, false);
    const std::array<std::uint32_t, 7> prompt{};
    const std::array<std::uint32_t, 1> eog{3};
    auto target = paged ? std::make_shared<tiger::CacheRuntime>(model, 8, 4) : nullptr;
    auto draft = paged ? std::make_shared<tiger::CacheRuntime>(model, 8, 4) : nullptr;
    using tiger::RoundStage;
    struct Fault {
        RoundStage stage;
        bool armed{};
        bool cancel{};
        tiger::Decoder* decoder{};
    };
    for (auto stage : {RoundStage::draft, RoundStage::verification, RoundStage::target_commit,
                       RoundStage::draft_reconcile, RoundStage::publish}) {
        for (const bool cancel : {false, true}) {
            Fault fault{stage, false, cancel};
            tiger::DecodeOptions o;
            o.mode = tiger::DecodeMode::speculative;
            o.schedule = tiger::Schedule::delayed;
            o.guarded = false;
            o.limit = 9;
            o.candidates = 1;
            o.target_cache.runtime = target;
            o.draft_cache.runtime = draft;
            tiger::Decoder engine(model, model, eog, o, [](void* p, RoundStage stage) {
                const auto& f = *static_cast<Fault*>(p);
                if (f.armed && f.stage == stage) {
                    if (f.cancel) f.decoder->cancel();
                    else throw std::runtime_error("injected round failure");
                }
            }, &fault);
            fault.decoder = &engine;
            engine.begin(prompt);
            auto first = engine.advance();
            require(first.stop == tiger::StopReason::running && first.emitted_count == 2 && first.pending,
                    "expected a published round before fault injection");
            fault.armed = true;
            const auto failed = engine.advance();
            require(failed.stop == tiger::StopReason::aborted && failed.emitted_count == 0 &&
                    failed.output_length == 2 && !failed.pending, "failed round leaked unpublished output");
            require(engine.metrics().emitted == 2, "failed round modified output metrics");
            if (paged) {
                require(target->metrics().arena.active_references == 0 &&
                        draft->metrics().arena.active_references == 0, "aborted decoder leaked pages");
            }
            try {
                (void)engine.advance();
            } catch (const std::logic_error&) {
                continue;
            }
            throw std::runtime_error("failed request incorrectly resumed");
        }
    }
}

void arena_lifecycle() {
    using tiger::PageOwner;
    tiger::KVArena arena(16, 12288, 2);
    const auto empty = arena.metrics();
    require(empty.free_pages == 2 && empty.resident_bytes == 0, "empty arena");
    auto first = *arena.acquire();
    auto second = *arena.acquire();
    require(!arena.acquire() && arena.metrics().occupied == 2, "arena exhaustion");
    first.words[0] = 0x3555;
    auto retained = arena.retain(first.handle, PageOwner::registry);
    require(retained.words[0] == 0x3555 && arena.shared(first.handle), "retained page");
    require(!arena.release(first.handle, PageOwner::session), "registry pins page");
    invalid([&] { arena.release(first.handle, PageOwner::session); });
    require(arena.release(first.handle, PageOwner::registry), "last reference released");
    auto recycled = *arena.acquire();
    require(recycled.handle.slot == first.handle.slot && recycled.handle.generation != first.handle.generation,
            "freelist reuse with new generation");
    invalid([&] { arena.retain(first.handle, PageOwner::registry); });
    invalid([&] { arena.shared({123, 0}); });
    tiger::KVArena foreign(8, 32, 1);
    auto other = *foreign.acquire();
    invalid([&] { foreign.retain(recycled.handle, PageOwner::session); });
    foreign.release(other.handle, PageOwner::session);
    arena.release(recycled.handle, PageOwner::session);
    arena.release(second.handle, PageOwner::session);
    const auto drained = arena.metrics();
    require(drained.occupied == 0 && drained.free_pages == drained.capacity &&
            drained.failed_allocations == 1 && drained.active_references == 0 &&
            drained.cached_references == 0, "arena conservation and leak check");
}

void prefix_environment(const TempFile& file, const Fixture& f) {
    file.write(f.bytes);
    auto model = std::make_shared<tiger::Model>(file.path, false);
    auto runtime = std::make_shared<tiger::CacheRuntime>(model, 8, 4);
    tiger::CacheOptions cache;
    cache.runtime = runtime;
    cache.reuse_prefix = true;
    tiger::Session session(model, 16, tiger::Kernel::avx2, tiger::Kernel::avx2, false, cache);
    const std::array<std::uint32_t, 9> ids{};
    std::array<float, 4> out{-5, -5, -5, -5};
    struct Restore {
        int rounding;
        ~Restore() { std::fesetround(rounding); }
    } restore{std::fegetround()};
    require(std::fesetround(FE_DOWNWARD) == 0, "cannot set test rounding");
    invalid([&] { session.prefill(ids, out); });
    require(session.metrics().length == 0 && out[0] == -5 &&
            runtime->metrics().arena.occupied == 0, "noncanonical prefix call mutated cache");
    require(std::fesetround(FE_TONEAREST) == 0, "cannot restore canonical rounding");
    session.prefill(ids, out);
    require(runtime->metrics().prefix_entries == 1, "canonical prefix did not publish");
}

void random_paged_cache(const TempFile& file, const Fixture& f) {
    file.write(f.bytes);
    const auto m = std::make_shared<tiger::Model>(file.path, false);
    const auto& c = m->config();
    std::mt19937 rng(18361);
    for (const auto page : {8, 16, 32}) {
        auto runtime = std::make_shared<tiger::CacheRuntime>(m, page, 10, 0);
        {
            tiger::KVCache serial(c, 53);
            tiger::KVCache paged(c, 53, runtime);
            std::vector<float> key(c.kv_heads * c.head_dimension), val(key), q(c.embedding), a(q), b(q), scores(53);
            std::vector<std::uint16_t> x(c.kv_bytes_per_token() / 2), y(x);
            for (auto& lane : q) lane = (static_cast<int>(rng() % 63) - 31) * .03125f;
            for (int trial = 0; trial < 400; ++trial) {
                const auto start = serial.length();
                if (start == serial.capacity() || rng() % 4 == 0) {
                    const auto keep = rng() % (start + 1);
                    serial.discard(keep);
                    paged.discard(keep);
                } else {
                    const auto count = std::min<std::size_t>(1 + rng() % 12, serial.capacity() - start);
                    paged.prepare(start + count);
                    for (std::size_t layer = 0; layer < c.layers; ++layer) {
                        invalid([&] { paged.attend(layer, start + 1, q, b, scores); });
                        for (std::size_t pos = start; pos < start + count; ++pos) {
                            for (auto& lane : key) lane = (static_cast<int>(rng() % 63) - 31) * .03125f;
                            for (auto& lane : val) lane = (static_cast<int>(rng() % 511) - 255) * .015625f;
                            serial.append(layer, pos, key, val);
                            paged.append(layer, pos, key, val);
                            serial.attend(layer, pos + 1, q, a, scores);
                            paged.attend(layer, pos + 1, q, b, scores);
                            require(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0,
                                    "randomized paged attention differences");
                        }
                    }
                    invalid([&] { paged.copy_committed_position(start, y); });
                    const auto accepted = rng() % (count + 1);
                    serial.commit_prefix(start + accepted);
                    paged.commit_prefix(start + accepted);
                }
                require(paged.length() == serial.length(), "randomized frontier differs");
                for (std::size_t pos = 0; pos < serial.length(); ++pos) {
                    serial.copy_committed_position(pos, x);
                    paged.copy_committed_position(pos, y);
                    require(x == y, "randomized committed FP16 differs");
                }
                const auto accounting = runtime->metrics();
                const auto& a = accounting.arena;
                require(a.occupied + a.free_pages == a.capacity && a.occupied == paged.blocks() &&
                        a.active_references == a.occupied && a.cached_references == 0 &&
                        accounting.active_logical_bytes == paged.length() * c.kv_bytes_per_token(),
                        "randomized cache accounting");
            }
        }
        require(runtime->metrics().arena.occupied == 0, "paged cache destructor leaked references");
    }
}

void matrix_batches() {
    const auto page = static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
    void* mapping = mmap(nullptr, 2 * page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    require(mapping != MAP_FAILED, "batch guard-page map");
    struct Cleanup {
        void* data;
        std::size_t size;
        ~Cleanup() { munmap(data, size); }
    } cleanup{mapping, 2 * page};
    auto* end = static_cast<std::uint8_t*>(mapping) + page;
    require(mprotect(end, page, PROT_NONE) == 0, "batch guard page");
    for (const auto kind : {tiger::TensorType::q4_0, tiger::TensorType::q8_0, tiger::TensorType::q6_k}) {
        const auto layout = tiger::tensor_layout(kind);
        const auto n = layout.block_elements;
        const auto bytes = layout.block_bytes * 3;
        auto* packed = end - bytes;
        auto* scales = packed + (kind == tiger::TensorType::q6_k ? 208 : 0);
        std::fill_n(packed, bytes, 0);
        for (std::size_t row = 0; row < 3; ++row) {
            scales[row * layout.block_bytes + 1] = 0xbc;
            if (kind == tiger::TensorType::q8_0) {
                std::fill_n(packed + row * layout.block_bytes + 2, 32, 255);
            } else if (kind == tiger::TensorType::q6_k) {
                std::fill_n(packed + row * layout.block_bytes + 192, 16, 255);
            }
        }
        const float weight = kind == tiger::TensorType::q4_0 ? 8 : kind == tiger::TensorType::q8_0 ? 1 : -32;
        std::vector<float> x(n * 8);
        std::array<float, 3 * 8> ys{};
        for (std::size_t t=0; t < 8; ++t) {
            std::fill_n(x.data()+t*n, n, static_cast<float>(t+1));
        }
        for (auto kernel : {tiger::Kernel::scalar, tiger::Kernel::avx2, tiger::Kernel::avx512}) {
            for (std::size_t b=1; b <= 8; ++b) {
                tiger::batch_product(kind, {packed, bytes}, n, 3, b, {x.data(), b*n}, ys, 3, kernel);
                for (std::size_t t=0; t < b; ++t) {
                    for (std::size_t r=0; r < 3; ++r) {
                        require(ys[t*3+r] == (t+1)*n*weight, "packed row dot at guard page");
                    }
                }
            }
            scales[1] = 0x7e;
            invalid([&] { tiger::batch_product(kind, {packed, bytes}, n, 3, 8, x, ys, 3, kernel); });
            scales[1] = 0xbc;
            x.front() = std::numeric_limits<float>::max();
            tiger::batch_product(kind, {packed, bytes}, n, 3, 8, x, ys, 3, kernel);
            require(ys[0] == (weight == 1 ? std::numeric_limits<float>::max() :
                    std::copysign(std::numeric_limits<float>::infinity(), weight)), "wide scalar fallback");
            x.front() = std::numeric_limits<float>::quiet_NaN();
            invalid([&] { tiger::batch_product(kind, {packed, bytes}, n, 3, 8, x, ys, 3, kernel); });
            x.front() = 1;
        }
    }
    try {
        tiger::batch_product(tiger::TensorType::q8_0, {}, std::numeric_limits<std::size_t>::max()-31,
                             3, 8, {}, {}, 3, tiger::Kernel::avx512);
    } catch (const std::overflow_error&) {
        return;
    }
    throw std::runtime_error("expected overflow rejection");
}

}

int main(int argc, char** argv) {
    try {
        const std::string_view name = argc > 1 ? argv[1] : "";
        const TempFile file;
        const auto f = fixture();
        if (name == "valid") {
            valid(file, f);
        } else if (name == "malformed") {
            malformed(file, f);
        } else if (name == "mutations") {
            mutation(file, f);
        } else if (name == "inference") {
            inference(file, f);
        } else if (name == "attention") {
            attention();
        } else if (name == "extended_attention") {
            extended_attention();
        } else if (name == "transactions") {
            native_batches(file, f);
        } else if (name == "matrix_batches") {
            matrix_batches();
        } else if (name == "speculative_faults") {
            speculative_faults(file, f);
        } else if (name == "paged_faults") {
            speculative_faults(file, f, true);
        } else if (name == "prefix_environment") {
            prefix_environment(file, f);
        } else if (name == "arena") {
            arena_lifecycle();
        } else if (name == "paged_random") {
            random_paged_cache(file, fixture(3));
        } else if (name == "heads") {
            head_boundaries();
        } else {
            throw std::invalid_argument("unknown test case");
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
