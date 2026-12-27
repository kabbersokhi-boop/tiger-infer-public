# Changelog

## v0.1.0-alpha (draft)

- CPU-only C++20 Qwen2 execution with checked GGUF parsing and quantized scalar/SIMD kernels.
- Transactional paged FP16 KV, scoped prefix reuse, exact batched prefill, and opt-in speculative policies.
- Local inference workbench and evidence for completed, blocked, and slower workloads.
- Explicit model acquisition, checkout-local bootstrap, and model-free CI for Linux.
- Experimental portable x86-64 build. Tiger Lake remains the reference platform.
- Coder format and synthetic context validation. Real Coder generation remains unverified.
