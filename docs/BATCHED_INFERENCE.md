# Batched inference and staging

Batched verification provides a native layer-major Qwen2 pass for one through eight
tokens and a transactional cache frontier. The default verification
length for a future scheduler is four. Callers supply an explicit
length by passing the candidate array.

## Quantized products

A row worker holds a decoded packed weight vector and updates each
live token accumulator using its own activation stream. Q4_0 uses
the separated low and high groups of 16 lanes, Q8_0 widens signed
bytes, and Q6_K combines packed low/high bits with signed local
scales and the global binary16 scale. SIMD accumulates FP32 FMAs
and horizontally reduces one accumulator per token. The scalar
path decodes one value at a time and accumulates in FP64. F32 uses
the same scalar batch traversal. Extreme activation bounds use
FP64 to avoid FP32 intermediate overflow. Byte loads have no
alignment prerequisite.

Batched verification measurements used AVX2 tiles of up to four tokens and
AVX-512 tiles of up to eight. speculative decoding uses AVX2 tiles of up to three
and preserves both serial SIMD reduction trees. A K=8 AVX2 row
traverses packed weights three times in speculative decoding. The K=1 dispatch
continues to use the original GEMV kernels.

Workers partition output rows statically on four pinned physical
cores. There is no dense expanded weight buffer. The benchmark
estimates logical packed loads as the sum of bytes in the used
rank-two projection tensors times the number of token tiles.
Repeated GEMV counts one traversal per token. These estimates
exclude cache residency, memory-controller traffic, elementwise
weights, activation loads and output stores.

## Layer order and causality

Each layer first forms all normalized activations, obtains batched
Q, K and V and adds the respective biases. Then each token is
rotated at its absolute position and appended to that layer's FP16
frontier. Attention reads only the prefix through that token.
The output and FFN use batched projections and token-local
residuals. The final head evaluates every position and applies the
same token mask as serial inference.

```mermaid
flowchart TD
    A[Committed prefix and K candidate IDs] --> B[K embeddings]
    B --> C[Layer-major grouped projections and causal FP16 KV staging]
    C --> D[Full vocabulary logits for every position]
    D --> E[Pending transaction with original committed prefix]
    E --> F[Commit first n and preserve row n minus 1]
    E --> G[Rollback and preserve original committed logits]
```

## C++ and Python transactions

```python
p0 = np.empty(vocabulary, dtype=np.float32)
session.get_committed_logits(p0)
ids = np.array([c0, c1, c2, c3], dtype=np.uint32)
rows = np.empty((len(ids), vocabulary), dtype=np.float32)
handle = session.stage_batch(ids, rows)
session.commit_prefix(handle, 2)
session.get_committed_logits(p0)  # equals rows[1] as staged
```

The original `p0` predicts candidate c0. Row 0 predicts the token
after c0. Row n−1 is the next-token logit vector after n accepted
tokens. Committing zero or calling `rollback(handle)` keeps the
previous prefix and logits. An empty session can stage a batch,
and it has committed logits only after a successful positive commit.

The opaque integer handle is unique within the process and valid
only for its own session's pending batch. Reusing it, passing it to
a second session, or passing it after rollback raises. Rejecting an
oversized accepted count leaves the live transaction available to
resolve. Reset, truncate, ordinary forward, prefill and a second
stage reject pending state. Readers may copy committed logits after
staging returns. Cancellation during staging discards tentative
frontiers. Cancellation after staging discards on attempted commit,
and an explicit rollback remains available. Reset clears cancellation
after the pending state is resolved. Destroying a session destroys
its pending state along with its cache.

Inputs and outputs must be aligned, contiguous native-endian NumPy
arrays with exact dtype, shape and output writability. The binding
views caller storage and releases the GIL for computation. Native
staging computes into a preallocated logit arena, then makes one
FP32 copy into the caller's output only on success. This preserves
unchanged caller output on failure and keeps partial commit independent
of later caller edits. Caller arrays must remain valid and unchanged
by other threads during each call. The arrays can outlive the session.
Diagnostic staging optionally records early, middle and final-layer
intermediates and final hidden state into separate bounded storage.
`get_staged_trace` copies them while the same handle is pending.

`metrics()` reports visible committed length, currently staged
positions, cumulative evaluated tokens, computed tokens in stage calls,
cumulative committed tokens, rejected tentative tokens on successful
stage resolution and failed stages. Staged KV bytes are a logical
subset of the existing cache capacity. Logit and diagnostic allocations
are recorded separately. The process compute slot and same-session
writer lock preserve four-core execution.

## Speculative verification

Speculative decoding use of batched verification requires the same per-token
accumulation order as serial execution. The earlier numerical
differences provide no universal error bound for near ties. See the
[speculative decoding numerical contract and state machine](SPECULATIVE_DECODING.md).
