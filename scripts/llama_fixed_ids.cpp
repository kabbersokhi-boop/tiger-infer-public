// Development-only executable linked against a separately built upstream llama.cpp.
#include "ggml-cpu.h"
#include "llama.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace {
using Clock = std::chrono::steady_clock;

double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

constexpr int context = 1024;
constexpr int valid_ids = 151665;
constexpr int decode_steps = 3;
constexpr std::array<llama_token, 2> eog{151643, 151645};

llama_token next(llama_context* ctx) {
    const auto* logits = llama_get_logits_ith(ctx, -1);
    if (!logits) throw std::runtime_error("missing last-token logits");
    return std::max_element(logits, logits + valid_ids) - logits;
}

bool ended(llama_token token) {
    return token == eog[0] || token == eog[1];
}
}

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--system-info") {
            llama_backend_init();
            std::cout << llama_print_system_info() << '\n';
            return 0;
        }
        if (argc != 3) throw std::invalid_argument("expected model path and comma-separated CPU IDs");
        std::array<llama_token, 8> prompt{9707, 11, 220, 15, 198, 9707, 11, 220};
        auto team = ggml_threadpool_params_default(4);
        std::istringstream cpus(argv[2]);
        std::string cpu_text;
        int count = 0;
        while (std::getline(cpus, cpu_text, ',')) {
            const auto cpu = std::stoi(cpu_text);
            if (cpu < 0 || cpu >= GGML_MAX_N_THREADS || team.cpumask[cpu]) {
                throw std::invalid_argument("invalid CPU mask");
            }
            team.cpumask[cpu] = true;
            ++count;
        }
        if (count != 4) throw std::invalid_argument("expected four CPUs");
        team.strict_cpu = true;
        llama_backend_init();
        const auto load = Clock::now();
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(argv[1], mp), llama_model_free);
        const double model_ms = ms(load);
        if (!model || llama_vocab_n_tokens(llama_model_get_vocab(model.get())) != 151936) {
            throw std::runtime_error("unexpected model or vocabulary");
        }
        const auto setup = Clock::now();
        std::unique_ptr<ggml_threadpool, decltype(&ggml_threadpool_free)> pool(
            ggml_threadpool_new(&team), ggml_threadpool_free);
        auto cp = llama_context_default_params();
        cp.n_ctx = context;
        cp.n_batch = prompt.size();
        cp.n_ubatch = prompt.size();
        cp.n_threads = cp.n_threads_batch = 4;
        cp.type_k = cp.type_v = GGML_TYPE_F16;
        std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
            llama_init_from_model(model.get(), cp), llama_free);
        if (!ctx || !pool) throw std::runtime_error("CPU context initialization failed");
        llama_attach_threadpool(ctx.get(), pool.get(), pool.get());
        const double setup_ms = ms(setup);
        std::cerr << llama_print_system_info() << '\n';

        const auto prefill = Clock::now();
        if (llama_decode(ctx.get(), llama_batch_get_one(prompt.data(), prompt.size()))) {
            throw std::runtime_error("prefill failed");
        }
        llama_synchronize(ctx.get());
        const double prefill_ms = ms(prefill);
        auto token = next(ctx.get());
        const double first_token_ms = ms(prefill);
        std::array<llama_token, decode_steps + 1> output{token};
        std::array<double, decode_steps> durations{};
        int steps = 0;
        for (; steps < decode_steps && !ended(token); ++steps) {
            const auto begin = Clock::now();
            if (llama_decode(ctx.get(), llama_batch_get_one(&token, 1))) throw std::runtime_error("decode failed");
            token = next(ctx.get());
            durations[steps] = ms(begin);
            output[steps + 1] = token;
        }
        const double request_ms = ms(prefill);
        std::cout << "{\"model_load_ms\":" << model_ms << ",\"setup_ms\":" << setup_ms
                  << ",\"prefill_ms\":" << prefill_ms << ",\"first_token_ms\":" << first_token_ms
                  << ",\"request_ms\":" << request_ms << ",\"context\":" << llama_n_ctx(ctx.get())
                  << ",\"batch\":" << llama_n_batch(ctx.get()) << ",\"ubatch\":" << llama_n_ubatch(ctx.get())
                  << ",\"decode_steps_ms\":[";
        for (int i = 0; i < steps; ++i) std::cout << (i ? "," : "") << durations[i];
        std::cout << "],\"emitted_ids\":[";
        for (int i = 0; i <= steps; ++i) std::cout << (i ? "," : "") << output[i];
        std::cout << "]}\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
