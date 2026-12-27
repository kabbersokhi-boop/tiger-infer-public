# Technical references

- The Q4_0 block declaration and reference decoder establish the byte layout
  and nibble ordering. TigerInfer implements its own scalar and SIMD code.
  [GGML layout declarations, MIT](https://github.com/ggml-org/ggml/blob/master/src/ggml-common.h)
  and [GGML reference decoder, MIT](https://github.com/ggml-org/ggml/blob/master/src/ggml-quants.c).
- IEEE binary16 has a sign bit, five exponent bits with bias 15, and ten
  stored fraction bits. [IEEE 754-2019](https://standards.ieee.org/ieee/754/6210/).
- Intrinsics and ISA requirements are documented by Intel.
  [Intel Intrinsics Guide](https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html).
- Team sizing, places and binding follow the OpenMP affinity contract.
  [OpenMP 5.2](https://www.openmp.org/spec-html/5.2/openmp.html).
- The bridge uses typed array views and ownership semantics documented by
  [nanobind ndarray](https://nanobind.readthedocs.io/en/latest/ndarray.html).
- [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)
  and [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)
  describe the implemented elementwise operations.

## Candidate models

Qwen's file metadata lists about 429 MB for the 0.5B Q4_0 artifact and 1.07 GB
for the 1.5B Q4_0 artifact. GGUF validation downloaded the exact revisions, checked the SHA256s, and recorded
the independent tensor inventories and resident memory.
[GGUF validation manifest](../reports/model_manifest.json) · [GGUF validation](../reports/MODEL_FORMAT_VALIDATION.md)

- [Qwen2.5-0.5B-Instruct Q4_0 file metadata](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/blob/6dd44a1fb35d11b5d1b28902876ce3cc9e882d0e/qwen2.5-0.5b-instruct-q4_0.gguf)
- [Qwen2.5-1.5B-Instruct Q4_0 file metadata](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/blob/dd26da440ef0330c47919d1ecae0966d24022222/qwen2.5-1.5b-instruct-q4_0.gguf)

## Qwen2.5 forward and channel layout

- The pinned Qwen2 implementation gives the RMSNorm, split-half rotation,
  grouped-query attention and gated MLP operation order.
  [Transformers v4.48.3 Qwen2](https://github.com/huggingface/transformers/blob/v4.48.3/src/transformers/models/qwen2/modeling_qwen2.py).
- single-token baseline checks upstream and GGUF layer-zero Q/K channel identity on
  bounded official safetensor byte ranges, with an explicit alternative
  interleaved ordering. The reference forward uses the identical quantized
  GGUFs. [single-token baseline format evidence](../reports/INFERENCE_VALIDATION.md)
