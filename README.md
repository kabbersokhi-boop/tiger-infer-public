# TigerInfer

**A CPU-native LLM inference engine built from scratch in C++20 for resource-constrained hardware.**

[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C)](docs/ARCHITECTURE.md)
[![Linux x86-64](https://img.shields.io/badge/Linux-x86__64-333333)](docs/HARDWARE_SUPPORT.md)
[![Model-free Linux CI passed](https://img.shields.io/badge/Model--free%20Linux%20CI-tested%20revision%20passed-brightgreen)](reports/RELEASE_VALIDATION.md)

TigerInfer runs supported quantized Qwen2.5 models locally without an external
ML inference framework. Its C++20 engine includes a GGUF loader with
memory-mapped weights, quantized SIMD kernels, Transformer execution,
speculative decoding, and paged KV caching. The loopback workbench streams
committed tokens and shows live execution, cache, and resource telemetry.

[v0.1.0-alpha release](https://github.com/kabbersokhi-boop/tiger-infer-public/releases/tag/v0.1.0-alpha) ·
[Architecture](docs/ARCHITECTURE.md) · [Quickstart](docs/QUICKSTART.md) ·
[Benchmark methodology](docs/BENCHMARK_METHODOLOGY.md) ·
[Results](#benchmarks) · [Numerical validation](docs/NUMERICAL_VALIDATION.md)

![TigerInfer workbench showing a recorded screenshot of a completed Qwen2.5 0.5B inference request](reports/screenshots/streaming-http/live-inference.png)

## Capabilities

- Checked GGUF loading with Q4_0 SIMD projections and support for mixed Q8_0, Q6_K, and FP32 tensors.
- Native Qwen2 grouped-query attention, RMSNorm, RoPE, sampling, and FP16 KV storage.
- Transactional speculative verification, paged KV allocation, exact batched prefill, and scoped prefix reuse.
- Local HTTP streaming and telemetry with bounded worker, memory, and thermal admission.

## Quick start

On Linux x86-64, install Git, Python 3.14 with development headers, GCC with
OpenMP, CMake 3.24 or newer, and Ninja. For the Tiger Lake reference build:

~~~bash
git clone https://github.com/kabbersokhi-boop/tiger-infer-public.git
cd tiger-infer-public
scripts/bootstrap.sh
~~~

The bootstrap checks thermal and memory admission, installs checkout-local
dependencies, and runs a model-free smoke test. Use `scripts/bootstrap.sh portable`
for the experimental x86-64 build. The [quickstart](docs/QUICKSTART.md) covers
separate acquisition of pinned model and tokenizer assets, then offline
generation and dashboard launch.

## System architecture

~~~mermaid
flowchart LR
    A[Loopback workbench] --> B[FastAPI and SSE]
    B --> C[Single pinned worker]
    C --> D[Local tokenizer]
    D --> E[Native decoder]
    F[Verified GGUF] --> G[Read-only mapped tensors]
    G --> E
    E --> H[Quantized projections and Qwen2 attention]
    E <--> I[Transactional FP16 KV and scoped prefixes]
    E --> J[Committed token IDs]
    J --> B
~~~

## Supported models and hardware

| Configuration | Status |
| --- | --- |
| Qwen2.5 0.5B and 1.5B Instruct Q4_0 | Real-model numerical and generation evidence |
| Qwen2.5-Coder 1.5B Instruct Q4_0 | Format and synthetic compatibility. Real generation unverified. |
| Linux x86-64 on Intel Tiger Lake | Reference build with four allowed physical cores and verified SIMD/OS vector state |
| Portable Linux x86-64 | Experimental scalar baseline with capability-checked SIMD dispatch |

[Hardware matrix](docs/HARDWARE_SUPPORT.md) · [Model format validation](reports/MODEL_FORMAT_VALIDATION.md) · [Coder study](reports/CODER_AND_CONTEXT.md)

## Benchmarks

| Fixed-ID draft pilot | Prefill wall time | Wall time to four token IDs | Subsequent decode | Sampled peak process RSS |
| --- | ---: | ---: | ---: | ---: |
| llama.cpp b8350 | 36.19 ms | 109.16 ms | 41.22 tokens/s | 693,358,592 bytes |
| TigerInfer AVX2 | 368.58 ms | 725.91 ms | 8.40 tokens/s | 473,059,328 bytes |
| TigerInfer AVX-512 | 226.23 ms | 526.74 ms | 9.99 tokens/s | 473,247,744 bytes |

The pilot used the same official Qwen2.5 0.5B Instruct Q4_0 checkpoint,
eight fixed prompt IDs, four pinned physical cores, FP16 KV, and a
1024-position context. All engines emitted the same four token IDs. Decode
throughput covers the three steps after the first token. TigerInfer wall
times included native pacing, and thermal conditions varied across runs.
[Comparison study and raw records](reports/CPU_COMPARISON.md)

TigerInfer used about **32% less sampled peak process RSS** with either SIMD
configuration in this pilot. llama.cpp decoded substantially faster. These
short, single-trial measurements do not establish sustained performance or
statistical significance. Process RSS is distinct from total system memory
consumption.

### Measured cache and resource results

| Result | Observation | Measurement scope |
| --- | --- | --- |
| Prefix reuse | Prefill fell from **1.51 s to 0.39 s**, about **74.2% lower latency** or **3.87× speedup** using the rounded times. | One cold/warm target pair, excluding guard waits. Reused 16 of 19 prompt tokens and emitted identical token IDs. [HTTP study](reports/HTTP_WORKBENCH.md) |
| Paired-model footprint | **1,709,367,296 bytes** peak process RSS (about 1.71 GB), below the 2,000,000,000-byte engine ceiling, with zero recorded process swap. | Completed paired-model workload. [Cache and prefill study](reports/CACHE_AND_PREFILL.md) |
| Speculative decoding | Delayed speculation achieved **0.77×** serial guarded throughput. | Median of three matched pairs. [Speculative decoding study](reports/SPECULATIVE_DECODING.md) |

For the same prefix pair, server time to first token was 21.21 s cold and
2.39 s warm, including thermal waits.

## Correctness and limitations

[Validation](docs/NUMERICAL_VALIDATION.md) covers independent quantized
references, adversarial GGUF inputs, and bitwise comparisons on tested
equivalent prefill and cache paths. Model-free CI builds Release and
ASan/UBSan and rejects unavailable SIMD policies on an emulated baseline CPU.

TigerInfer is an alpha release. Target-only FP32 is the default. Portable
CPU support and INT8 activation quantization with VNNI are experimental.
The [VNNI study](reports/INT8_ACTIVATIONS.md) records synthetic results and
deferred real-model validation. Reference-laptop thermals, swap, and memory
pressure can interrupt workloads. The HTTP service binds to loopback and
has no internet-facing authentication. [Known limitations](docs/KNOWN_LIMITATIONS.md) ·
[Security](SECURITY.md)

## Documentation

[Architecture](docs/ARCHITECTURE.md) · [API](docs/API.md) ·
[Benchmark methodology](docs/BENCHMARK_METHODOLOGY.md) ·
[Troubleshooting](docs/TROUBLESHOOTING.md) · [Contributing](CONTRIBUTING.md) ·
[Changelog](CHANGELOG.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)

## Maintenance and licensing

TigerInfer is maintained by [kabbersokhi-boop](https://github.com/kabbersokhi-boop).
The upstream repository does not accept external contributions.
No project license has been granted. Third-party terms are recorded in
[Third-party notices](THIRD_PARTY_NOTICES.md).
