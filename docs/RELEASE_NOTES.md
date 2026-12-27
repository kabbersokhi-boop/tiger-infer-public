# TigerInfer v0.1.0-alpha

TigerInfer is a CPU-native C++20 inference engine for Qwen2.5 Instruct GGUF
models on resource-constrained hardware. The reference target is Linux
x86-64 on Intel Tiger Lake with four available physical cores.

## Capabilities

- Checked GGUF parsing, read-only mapped weights and native Qwen2 execution.
- Scalar, AVX2 and AVX-512 Q4_0, Q8_0 and Q6_K computation.
- Transactional batched verification, adaptive speculation and target-only fallback.
- Paged FP16 KV, exact batched prefill and scoped prefix reuse.
- nanobind, loopback streaming and workbench telemetry.

## Installation and verification

Run `scripts/bootstrap.sh` on the reference configuration. It checks resources,
uses local dependencies and runs a model-free smoke test. Acquire pinned
model assets separately using the [quickstart](QUICKSTART.md). Inference
can then run offline.

Hosted Release and ASan/UBSan each passed 10 native and 78 Python tests.
Release also verified unsupported SIMD rejection with an emulated baseline
CPU. See the [validation record](../reports/RELEASE_VALIDATION.md) for the
tested revision, skips and coverage.

## Performance and scope

In one matched fixed-ID draft pilot, llama.cpp recorded 41.22 subsequent
tokens/s versus TigerInfer's 8.40 on AVX2 and 9.99 on AVX-512. Delayed
speculation reached 0.77× serial guarded throughput on the median of
three matched pairs. One target HTTP pair reused 16 of 19 prompt tokens and
reduced guard-excluded prefill from 1.51 s to 0.39 s. It retained identical
emitted IDs. See the [benchmark methodology](BENCHMARK_METHODOLOGY.md) for
thermal conditions and comparison limits.

Target-only FP32 remains the default. Portable Linux and INT8/VNNI remain
experimental. Real Coder generation is unverified. The service targets
trusted loopback use. See [known limitations](KNOWN_LIMITATIONS.md) and the
[hardware matrix](HARDWARE_SUPPORT.md).

[Third-party notices](../THIRD_PARTY_NOTICES.md) · [Licensing status](../README.md#maintenance-and-licensing)
