# GGUF v3 and mapped tensor API

TigerInfer targets single-file little-endian GGUF v3 with the Qwen2 schema.
The parser follows the specification at revision
`cd6d2b75f5d3e4b2f3fe8e8fbc6c8b84ac80e74a`.
[GGUF format specification](https://github.com/ggml-org/ggml/blob/cd6d2b75f5d3e4b2f3fe8e8fbc6c8b84ac80e74a/docs/gguf.md)

## Checked representation

- A cursor checks each read before decoding little-endian scalars. GGUF
  headers and float tensors are decoded from bytes using integer operations
  and bit casts. Supported metadata covers all scalar codes and homogeneous
  arrays of scalar values, including UTF-8 strings. Nested arrays fail
  explicitly. The encoded header and index are limited to 32 MiB, keys and
  tensors to 4096 each, each string value to 1 MiB, each array to one million
  elements, keys to 65,535 bytes, tensor names to 64 bytes and rank to four.
  Array data stays in the mapping. Node-owned metadata uses a conservative
  bound of 256 bytes per entry plus a small fixed allowance. Python exports
  of array metadata are materialized only when requested and budgeted.
- Tensor offsets are relative to the aligned tensor data start. Alignment
  defaults to 32 bytes and the implementation accepts multiples of eight
  up to 4096. Tensor starts, sizes, row strides, overlap, file boundaries,
  names and block divisibility are checked. The implementation accepts
  contiguous aligned tensor extents with zero padding and an exact end of
  file or final alignment padding. Dimension zero is contiguous.
- Required Qwen2 metadata, Q/K/V projection shapes and biases, the GQA
  grouping, feed-forward shapes, layer normalization vectors and any
  explicit output head are validated before load succeeds. Absent output
  weights resolve to the existing token embedding tensor by Qwen2 tying
  semantics. Both published GGUF files actually have an explicit head,
  despite the official upstream configurations declaring tied embeddings.
- For loaded models the validation pass checks all F32 values and all
  quantization block scales for finiteness. Any failure destroys the
  incomplete model. Kernel calls keep their existing per-block checks and
  allocate no full tensor copy. The output buffer belongs to the caller and
  must be discarded on exceptions. The model has no mutable execution state.

## Tensor encoding

| Format | Code | Block | Layout |
| --- | ---: | --- | --- |
| F32 | 0 | 1 value, 4 bytes | Little-endian IEEE binary32 |
| Q4_0 | 2 | 32 values, 18 bytes | FP16 scale followed by 16 packed bytes. Low half and high half use separate groups of 16 values with zero point 8. |
| Q8_0 | 8 | 32 values, 34 bytes | FP16 scale followed by 32 signed int8 values, each multiplied by the scale. |
| Q6_K | 14 | 256 values, 210 bytes | 128 bytes of low nibbles, 64 bytes of high two-bit groups, 16 signed int8 group scales, then one FP16 superblock scale. |

For Q6_K, index `j` selects half `j/128`, 32-value group `(j%128)/32`
and lane `j%32`. In that half the low four bits come from the byte
`32*(group%2)+lane`, shifted by `4*(group/2)`. The high two bits come
from byte `lane` in that half's 32-byte high section, shifted by
`2*group`. Subtract 32 from the combined integer and multiply by signed
group scale `j/16` and the FP16 superblock scale.
[GGML quantized block declarations](https://github.com/ggml-org/ggml/blob/cd6d2b75f5d3e4b2f3fe8e8fbc6c8b84ac80e74a/src/ggml-common.h)

Native F32, Q8_0 and Q6_K paths are scalar and accumulate GEMV in FP64.
Q4_0 dispatches to the existing scalar, AVX2 and AVX-512 kernels. Row
retrieval decodes directly into caller storage. The development reference
uses the independently packaged `gguf==0.19.0` decoder with at most 32
matrix rows expanded per reference calculation.

## Python API

```python
model = tiger.GGUFModel(str(path))
shape = model.tensor_info("blk.0.attn_q.weight")
packed = model.tensor_bytes("blk.0.attn_q.weight")
model.gemv("blk.0.attn_q.weight", activations, output, kernel="avx512")
model.read_row("token_embd.weight", 4242, embedding)
```

- `metadata()` returns scalars and array descriptors. `metadata_array(key)`
  returns the selected array as a Python list. `config()` reports derived
  geometry, special IDs and the resolved `output_tensor` name.
- `tensor_names()`, `tensor_info(name)` and `tensor_bytes(name)` expose
  index and original storage. The byte ndarray is contiguous, read-only,
  and owns a capsule retaining its native TensorView. Slices retain the
  array base, including after deletion of the model.
- `read_row(name, row, out)` decodes one row. `gemv(name, x, out, kernel)`
  processes the full matrix, and `gemv_rows(name, first, x, out, kernel)`
  processes the consecutive range indicated by output length. Arrays must
  be exact, native-endian, properly aligned, contiguous NumPy FP32 arrays.
  Outputs must be writable and disjoint from the input. Use `scalar`
  for non-Q4 matrix types. Use `memory()` and `tiger.process_memory()`
  to measure mapping and process resources.
- Native TensorViews share the mapping across moves and destruction of
  the model. Borrowed inspection references from `metadata()`,
  `tensors()` and `config()` on the C++ model require a live owner.

Mappings use `open` with read-only and close-on-exec flags, `fstat`,
`PROT_READ` and `MAP_PRIVATE`, and close the descriptor once mapped.
No prepopulation hint is issued. Keep the mapped inode immutable for
the full lifetime of the model and its views. An external truncate or
write can invalidate assumptions or cause Linux to signal the process.
The downloader uses atomic replacement of a separate verified inode.
Keep the Python owners alive for the operation and avoid resizing or
concurrent modification of inputs and outputs. Native parsing, scans
and math release the GIL. Array owners are released with the GIL held.

Single-token baseline extends Q8_0 and Q6_K TensorView GEMV to accept explicit AVX2 and
AVX-512 policies. Their scalar variants retain the GGUF validation decoding and
FP64 accumulation described above. The SIMD implementation validates
shape, extent, aliasing and finite inputs before selecting a register-only
FP32 kernel, with a checked FP64 path when magnitudes approach FP32
overflow.
