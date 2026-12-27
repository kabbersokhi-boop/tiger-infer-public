# TigerInfer v0.1.0-alpha

TigerInfer is a CPU-native C++20 inference engine and local workbench for
Qwen2.5 Instruct GGUF models. The reference target is Linux on Intel Tiger
Lake with four available physical cores.

- Checked GGUF loading, scalar and SIMD quantized kernels, and a native Qwen2 forward pass.
- Transactional FP16 paged KV, exact batched prefill and scoped prefix reuse.
- Local streaming workbench with execution, cache, and resource telemetry.
- Checkout-local bootstrap with resource admission, pinned model assets, and model-free CI.
- Experimental portable x86-64 and INT8/VNNI paths.

Target-only FP32 remains the default. In the documented fixed-ID pilot,
llama.cpp decoded faster than both tested TigerInfer SIMD configurations.
Delayed speculation was slower on the median of three matched pairs.
One matched HTTP trial recorded lower warm-prefix work and latency.
Real Qwen2.5-Coder generation remains unverified.

[Quickstart](QUICKSTART.md) · [Hardware](HARDWARE_SUPPORT.md) ·
[Benchmark methodology](BENCHMARK_METHODOLOGY.md) · [Third-party notices](../THIRD_PARTY_NOTICES.md)
