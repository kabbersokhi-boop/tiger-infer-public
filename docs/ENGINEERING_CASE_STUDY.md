# TigerInfer engineering case study

A four-core Tiger Lake laptop had to run two official Qwen2.5 Instruct GGUF checkpoints with a strict process RSS ceiling of 2,000,000,000 bytes. TigerInfer builds the inference path in C++20 and exposes it through nanobind. Development used AI assistance and iterative architectural review. The tests, independent numerical references and raw measurements provide the basis for the claims below.

## From packed bytes to generation

Q4_0 stores 32 weights in 18 bytes. The scalar decoder established the non-interleaved nibble ordering and binary16 scaling contract. Separate AVX2 and AVX-512 kernels apply packed weights in registers, with dedicated Q8_0 and Q6_K output projections. The checked GGUF v3 reader validates tensor boundaries, types, dimensions and numeric weights before publishing a registry. Tensor views retain the read-only mapping.

Each Qwen2 layer normalizes before its projections, adds biases before split-half RoPE and maps query heads to shared KV heads. The feed-forward path uses SwiGLU. The two residuals preserve Transformer ordering. Final RMSNorm and full-vocabulary projection supply logits, with 271 unassigned output slots masked. Bounded NumPy references validate the same quantized weights.

## Safe reuse of work

Small-batch SIMD shares decoded weight blocks while preserving the serial accumulator order. Layer-major staging exposes only the prefix visible at each candidate position. A transaction commits a prefix of FP16 KV and the corresponding next-token logits. Dual-model speculation verifies each candidate using its preceding target logits and can carry a pending correction to the next batch. Temperature sampling accepts by the target-to-draft probability ratio and samples the positive residual after rejection.

The contiguous cache provides a reference. A paged arena uses generation-checked handles, reference counts and copy-on-write. Trusted namespaces reuse complete committed prompt pages for the same model and execution policy. The final prompt token still runs to reconstruct logits. Tested paths are compared at the full-logit, FP16 KV and continuation levels.

## Serving and measurement

Nanobind retains synchronous array owners across GIL release. FastAPI admits one request on a dedicated worker and streams committed results over versioned SSE. The worker snapshots completed native operations. An independent sampler can request cancellation during native compute. The workbench presents page occupancy, guarded performance and recorded native evidence with separate provenance.

One isolated target HTTP trial reused 16 of 19 prompt tokens. Prefill excluding guard waits fell from 1.51 s to 0.39 s with identical emitted IDs. Server TTFT fell from 21.21 s to 2.39 s in the same trial, with cooling contributing substantially to the cold time. Repeated delayed-speculation pairs from speculative decoding recorded a median guarded speed ratio of 0.77× against target-only on the tested workload. Draft generation and reconciliation matter once the full loop is charged. Target-only remains the default. Additional matched repetition and cache-counter profiling on a cooler host would improve confidence. [Speculative decoding](../reports/SPECULATIVE_DECODING.md) · [HTTP workbench](../reports/HTTP_WORKBENCH.md) · [External comparison](../reports/CPU_COMPARISON.md)
