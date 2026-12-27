# Numerical validation

TigerInfer checks quantized dot products against independent scalar references.
Tests separate packed layout, FP16 scales, finite-value handling and accumulation
error. Quantized model output is compared against references that decode the
same pinned GGUF, with the relevant shapes, seeds and tolerances in the studies.

| Boundary | Evidence |
| --- | --- |
| Packed Q4_0 and FP64 dot-product reference | [Kernel validation](../reports/KERNEL_VALIDATION.md) |
| GGUF parser, quantized tensors and tokenizer assets | [Model format validation](../reports/MODEL_FORMAT_VALIDATION.md) |
| Hidden states, RoPE layout and assigned-vocabulary logits | [Forward-pass validation](../reports/INFERENCE_VALIDATION.md) |
| Layer-major verification, segmented overlap and transactional rollback | [Batched verification](../reports/BATCHED_VERIFICATION.md) |
| Bitwise KV, prefill and cached-prefix comparisons | [Cache and prefill](../reports/CACHE_AND_PREFILL.md) |
| Approximate INT8 and signed integer reference | [INT8 activation study](../reports/INT8_ACTIVATIONS.md) |

Prefix-cache reuse requires canonical arithmetic and exact token IDs. The
[speculation contract](SPECULATIVE_DECODING.md) explains which execution
paths are compared bitwise and which checks apply to sampling. Equality on
a fixed fixture does not imply identical outputs for arbitrary approximation
policies. FP32 remains the default.

Run the [model-free test workflow](../scripts/ci_portable.sh) in a configured
build. It selects tests using verified ISA and physical-core placement.
Hosted results have a smaller applicable scope when four physical cores
are unavailable. Real-model tests require the pinned assets and separate
resource admission.
