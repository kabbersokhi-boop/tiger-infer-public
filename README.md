# TigerInfer

**A CPU-native LLM inference engine built from scratch in C++20 for resource-constrained hardware.**

[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C)](docs/ARCHITECTURE.md)
[![Linux x86-64](https://img.shields.io/badge/Linux-x86__64-333333)](docs/HARDWARE_SUPPORT.md)
[![Model-free Linux CI passed](https://img.shields.io/badge/Model--free%20Linux%20CI-tested%20revision%20passed-brightgreen)](reports/RELEASE_VALIDATION.md)

TigerInfer loads verified Qwen2.5 GGUF checkpoints and runs inference locally
using checked quantized kernels and a native Transformer. A loopback workbench
streams committed tokens and exposes cache, timing, and resource telemetry.

![TigerInfer workbench showing a recorded screenshot of a completed Qwen2.5 0.5B inference request](reports/screenshots/streaming-http/live-inference.png)

## Capabilities

- Checked GGUF loading and Q4_0, Q8_0, and Q6_K scalar and SIMD projections.
- Native Qwen2 attention, RoPE, sampling, and FP16 KV storage.
- Transactional paged KV, exact batched prefill, scoped prefix reuse, and optional speculative verification.
- Local HTTP streaming and telemetry with bounded worker, memory, and thermal admission.

## Quick start

On Linux x86-64 with Python 3.14 and headers, GCC with OpenMP, CMake, and Ninja:

~~~bash
scripts/bootstrap.sh
~~~

The bootstrap checks local resources, installs checkout-local dependencies,
builds the reference profile, and runs a model-free smoke test. Get the pinned
model assets separately and follow the [quickstart](docs/QUICKSTART.md) to
generate offline or launch the dashboard.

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

| Fixed-ID draft pilot | Prefill wall time | Subsequent decode |
| --- | ---: | ---: |
| llama.cpp CPU native | 36.19 ms | 41.22 tokens/s |
| TigerInfer AVX2 | 368.58 ms | 8.40 tokens/s |
| TigerInfer AVX-512 | 226.23 ms | 9.99 tokens/s |

One run per engine used the same 0.5B GGUF, eight prompt IDs, FP16 KV,
and four pinned physical cores. All four emitted IDs matched. Decode
rates cover the three subsequent steps. Thermal behavior differed and
TigerInfer wall time includes guard waits. [Comparison study](reports/CPU_COMPARISON.md)

Delayed speculation achieved **0.77×** serial guarded throughput on the
median of three matched pairs. In one target HTTP pair, warm prefix reuse
reused 16 of 19 tokens with identical emitted IDs. Guard-excluded prefill
fell from 1.51 s to 0.39 s and server time to first token fell from
21.21 s to 2.39 s. Thermal waits contributed to the server-clock difference.
[Speculative decoding study](reports/SPECULATIVE_DECODING.md) · [HTTP study](reports/HTTP_WORKBENCH.md)

## Correctness and limitations

[Validation](docs/NUMERICAL_VALIDATION.md) covers independent quantized
references, adversarial GGUF inputs, and bitwise comparisons on tested
equivalent prefill and cache paths. Model-free CI builds Release and
ASan/UBSan and rejects unavailable SIMD policies on an emulated baseline CPU.

Target-only FP32 is the default. The guarded process RSS ceiling is strictly
below 2,000,000,000 bytes. Cooling, swap and memory pressure can interrupt
workloads. The HTTP service binds to loopback and has no internet-facing
authentication. [Known limitations](docs/KNOWN_LIMITATIONS.md) · [Security](SECURITY.md)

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
