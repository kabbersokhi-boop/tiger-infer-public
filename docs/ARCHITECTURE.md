# TigerInfer architecture

The static `tiger_core` library owns format handling, validation, hardware
checks, and compute. C++ consumers use the declarations in `csrc/kernels.hpp`
and `csrc/q4_0.hpp`. The Python bridge depends on this library through spans.
The Release configuration uses Tiger Lake tuning throughout the core and
per-file architecture overrides for the baseline and AVX2 units. Scalar
arithmetic uses baseline SSE2 scalar instructions and disabled tree
vectorization. The AVX2 unit enables AVX2, FMA and F16C over x86-64.
The AVX-512 translation unit uses the full Tiger Lake target. The ISA check,
public wrappers, and topology code are compiled as baseline x86-64.

## Format and arithmetic

An 18-byte Q4_0 block stores a little-endian IEEE binary16 scale followed by
16 packed bytes. For byte `j`, the low nibble is weight `j` and the high
nibble weight `j+16`. Each nibble is centered by subtracting eight, then
multiplied by the scale. Single blocks can be decoded in C++ with
`decode_q4_0`. This operation preserves the product's IEEE signed zero.
Accumulated GEMV zero follows floating-point summation.

GEMV requires positive dimensions, columns divisible by 32, an exact packed
byte count, and FP32 activations and outputs. Each SIMD row loads exactly
16 packed bytes per block, extracts both nibbles in registers, widens them
to integer lanes, applies the scale in FP32, and updates separate FMA
accumulators before horizontal reduction. The scalar oracle decodes the scale
with integer fields and sums FP64 products in column order. When a
conservative bound on the absolute dot product could approach FP32
overflow, each SIMD entry point uses the FP64 row kernel on its four-worker
team. Under the default round-to-nearest FP environment, a result beyond the
FP32 overflow threshold returns signed infinity.

RMSNorm uses `x[i] * weight[i] / sqrt(mean(x²) + epsilon)`. Both versions
accumulate squares and apply normalization in FP64, which keeps the sum
stable across the finite FP32 input range. AVX2 handles four lanes at a time
and uses scalar tails. Epsilon is a finite positive double, including values
below the FP32 normal range. Zero input produces zero output.

SwiGLU uses `gate * sigmoid(gate) * up`. The FP64 sigmoid denominator uses
`exp(-abs(gate))` and applies that factor in the numerator for negative
gate values. This bounds the exponential and preserves small negative
results where representable.

All numeric input values must be finite. NaN and infinity FP16 scales are
rejected during row evaluation. The output buffer's contents must be
discarded if a call raises, since another row may already have completed.
The API assumes the platform's default round-to-nearest, gradual-underflow
floating-point environment.

## Python API and buffer ownership

Every array must be an exact CPU `numpy.ndarray` of the indicated rank
and dtype, C-contiguous, and naturally aligned for its dtype. Packed byte
buffers can begin at any byte address. FP32 requires native byte order.
Outputs must be writable and disjoint from every input. Two read-only
views of inputs may overlap. Input arrays can have either writable or
read-only flags.

| Function | Arguments in order | Array shapes |
| --- | --- | --- |
| `gemv_scalar`, `gemv_avx2`, `gemv_avx512` | `packed, x, out` | `uint8[rows, columns/32*18]`, `float32[columns]`, `float32[rows]` |
| `rmsnorm_scalar`, `rmsnorm` | `x, weight, epsilon, out` | Three equal nonempty `float32[n]` arrays and a positive scalar epsilon |
| `swiglu` | `gate, up, out` | Three equal nonempty `float32[n]` arrays |
| `hardware` | None | CPU/OS capability dictionary |
| `runtime_info` | None | Live OpenMP CPU IDs, physical core count, and dynamic team state |

Math functions mutate `out` and return `None`. The binding holds the
`nb::ndarray` owners for the synchronous call, releases the GIL for
validation and compute in the native core, and reacquires it before
converting exceptions or releasing Python references. The caller keeps
buffers valid and ensures other threads do not write inputs, concurrently
access outputs, resize buffers, or reconfigure affinity during the call.
The implementation requests exact views with conversions disabled.

## OpenMP

Set four singleton places with `OMP_PLACES`, set `OMP_PROC_BIND=close`, and
disable dynamic sizing before launching the process. The supplied launcher
also limits process affinity to the selected four CPUs. The implementation
checks package/core IDs and verifies each worker's actual CPU at region
entry. It requires all four places to be occupied before returning a
successful call. SIMD rows use static partitioning, including when there
are fewer rows than workers. The scalar oracle and elementwise ops run on
the calling thread.

## Model mapping and lifetime

The [GGUF reader](GGUF_FORMAT.md) maps verified tensor spans and
connects them to these kernels without a model-sized allocation. The loader
validates model configuration and numeric integrity before publication.
The following sections describe the native Qwen model and generation
components that build on those mapped tensor spans. KV storage remains
contiguous and session-owned.

## Single-token execution

```mermaid
flowchart TD
    A[Verified GGUF mapping and vocabulary] --> B[Shared immutable Model]
    B --> C[Session with fixed FP32 workspace]
    T[Token at absolute position] --> E[Embedding row]
    C --> E
    E --> Q[Attention RMSNorm and Q K V plus biases]
    Q --> R[Split-half RoPE for Q and K]
    R --> K[Stage rotated K and unrotated V in FP16 KV]
    K --> G[Causal grouped-query attention]
    G --> O[Output projection and residual]
    O --> F[FFN RMSNorm, gate and up, SwiGLU, down and residual]
    F -->|Next layer| Q
    F -->|Last layer| H[Final RMSNorm and complete vocabulary head]
    H --> M[Mask unused IDs and commit KV length]
    M --> S[FP32 caller logits and native greedy ID]
```

The matrix row convention is unchanged. Qwen's Q and K lanes use split-half
rotations within each head. The angle of pair `i` at absolute position `p`
is `p * base^(-2*i/head_dimension)`. The first and second half receive the
usual cosine/sine rotation. Query head `h` reads KV head
`h / (query_heads / kv_heads)`. A query visits only positions through its
own position. Attention uses FP64 dot products and weighted sums with
FP32 scores, max-shifted exponentials and FP16 cache conversion to FP32.
The C++ RMSNorm and SwiGLU contracts remain as above. F32 remains a
scalar matrix path, and Q8_0 and Q6_K use independently audited FP32
SIMD/FMA accumulation for ordinary inputs and the established scalar
decoder for FP64 reference or wide accumulation.

`Model(path)` retains read-only tensors and the token validity mask.
`Session(model, capacity, kernel, head_kernel="")` owns all writable
state and retains the model. `forward(token, logits)` consumes one token
and returns next-token logits into a contiguous writable FP32 array.
`prefill(ids, logits)` accepts native-endian contiguous uint32 IDs,
appends the full sequence atomically and computes the head only for its
last token. The existing limit is 1024 positions. `next_token()` chooses
the lowest assigned ID tied for the maximum. `truncate(n)` restores
the prefix and invalidates logits on shrink. `reset()` clears the
sequence and any requested cancellation. Invalid input or cancellation
leaves the committed prefix and previous greedy result usable. Arrays
must remain valid and unmodified throughout native operations. The
diagnostic `trace` also fills a caller-owned two-dimensional FP32
buffer. Discard the trace output on exceptions.

KV is laid out as separate K and V sections with axes layer, position,
KV head and head dimension. The session writes above the committed
frontier. Each layer maintains its staged length, so a failed append
cannot become visible. The model, session and arrays may have separate
Python lifetimes. Same-session operations reject concurrent writers and
a process-wide compute lock serializes sessions on the same four cores.
Guarded mode is the default for model loading and inference. Opting out
exists for small unit fixtures and should not be used for sustained work.
The guard samples temperatures at stage boundaries and during load
integrity scans, delays work at its pause threshold, terminates at the
critical threshold, and records cooldown separately from kernel timing.

The Python tokenizer renders ordinary instruction chats and operates the
native session. Its UTF-8 decoder buffers token bytes across steps.
See [Paged KV and prefill](#paged-kv-and-prefill) for the paged backend and [Loopback workbench](#loopback-workbench) for serving.

The automatic policy uses AVX2 on the tested Tiger Lake system. Explicit
`avx2` and `avx512` select the same requested policy for the body and head,
and `head_kernel` can override the latter for direct session experiments.
`metrics()` reports both selected policies.

## Layer-major verification

The [batched inference contract](BATCHED_INFERENCE.md) describes the
SIMD token tiles, full per-position logits and process-unique transaction
handles. The session retains its single-token baseline token-major path alongside
the layer-major verifier. Both paths share the same immutable weights,
absolute positions, physical compute lock and contiguous FP16 cache.
A pending batch writes into the unused suffix and publishes the
committed frontier only after explicit prefix selection.

## Speculative decoding

The [speculative decoder](SPECULATIVE_DECODING.md) owns independent
native draft and target sessions. It coordinates prefix verification,
greedy and [temperature sampling](SAMPLING_CORRECTNESS.md), eager or
delayed cache reconciliation, bounded adaptive probes and optional
prompt lookup. Both sessions use the same request guard and the
existing serialized four-core compute slot. The terminal client
renders the pinned local tokenizer and streams only tokens that the
native round has published.

## Paged KV and prefill

A [model-bound arena](PAGED_KV_CACHE.md) stores FP16 pages behind
per-session block tables. The attention path preserves token-order
reductions and the native transactions retain their original logit
frontiers. [Prefix reuse](PREFIX_REUSE.md) attaches complete immutable
prompt pages within an explicit local namespace. The layer-major
prefill path batches the unreused positions and calculates the output
head only for the final position. The contiguous cache and serial
prefill remain independent selectable references.

## Loopback workbench

The [serving runtime](SERVING_ARCHITECTURE.md) owns the models,
tokenizer and arenas across requests. One verified inference thread
uses fresh decoders and publishes bounded snapshots after native
boundaries. The workbench uses the [SSE contract](STREAMING_API.md)
for committed output, verification and resource metrics.

## Alpha execution profiles

The [hardware matrix](HARDWARE_SUPPORT.md) separates the Tiger Lake build from
the experimental baseline build. Only specialized translation units receive
AVX2, AVX-512, or VNNI flags in the portable configuration. Baseline code
checks CPU features and OS vector state before calling those units. Worker
placement and cache ownership are identical across configurations. The
model-free bootstrap and regression workflow are in the [quickstart](QUICKSTART.md).
