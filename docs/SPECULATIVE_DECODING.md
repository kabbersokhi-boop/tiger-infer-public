# Native generation and speculative verification

`Decoder` is a one-request C++20 engine with independent draft and target
sessions. It retains read-only mapped weights and owns all generation state.
`begin(prompt)` accepts a nonempty native-endian, contiguous uint32 array.
`advance()` completes one native round and returns an owned telemetry record.
`cancel()` can run from another thread. Concurrent state operations on the
same decoder are rejected. The binding releases the GIL for loading, prompt
processing, rounds and logit copies. Caller arrays must stay valid and
unchanged for each call.

The two files must agree byte-for-byte on encoded GGUF token IDs, token
types, ordered merges, applicable tokenizer metadata, the embedded chat
template, and their special-token settings and mask. One explicit EOG set
applies to both models and includes the mapped EOS. The offline CLI takes
that set from the previously verified official generation config, checks
the complete native assignment mask, and uses the pinned official chat
template. Native model APIs can also use a caller-defined EOG policy with
the same validation. No draft model is opened in normal target-only mode.

## Serial-equivalent verification

Batched verification SIMD used one accumulator per token, merging FP32 streams that
serial kernels accumulated separately. speculative decoding reuses the unpacked weight
vector across the token tile and preserves four accumulator streams per
token on AVX2 and two on AVX-512. The final per-token reduction tree, scale
conversion and type-specific wide-input thresholds match the serial path.
If any token needs wide arithmetic, that tile uses each token's independent
single-token dispatch. F32 and the scalar policy keep FP64 column order.
AVX2 has three live tokens per tile to limit register pressure. AVX-512 has
up to eight. A four-token AVX2 stage traverses the packed weights twice.
The original batch-verification benchmarks describe the original grouping.

`--verify serial` stages token-major arithmetic for the correctness
reference. `--verify batched` uses the audited grouping under the same
kernel policy and default FP environment. The exactness fixtures compare
full logits, intermediate states, committed FP16 words and continuation.
There is no approximate-cache near-tie rule. Any future approximate
verifier needs its own numerical contract and a serial prefix rebuild
before exact fallback if its cache might differ.

## Round state

For committed prefix P, `p0` is the next-token distribution after P.
Without a pending input, candidate 0 uses `p0` and candidate i > 0 uses
verification row i−1. On complete acceptance, the last verification row
predicts the bonus token. Greedy acceptance stops at the first mismatch
and emits the canonical target correction. Each accepted candidate is
the greedy prediction under a prefix already proved identical to the
serial prefix. This induction applies across rounds when the underlying
math and committed cache are identical.

An eager round commits the accepted target prefix, truncates the draft
suffix, and consumes the correction or bonus on both sessions before
publication. The draft's next-token logits are never sourced from the
target. When truncation invalidates draft logits, the next valid
distribution comes from processing the correction on the draft itself.

A delayed round may publish a verified extra token while leaving both
physical frontiers one behind. The first target input of the next
verification is the pending token. Its row predicts candidate 0.
The draft separately processes the pending token before proposing again.
A pending input caps the candidate count at seven. On EOG, context limit
or output limit, the final extra token is consumed before publication.
A transition to target-only decoding first consumes any pending input
on the target. The draft stays idle and may lag until a later probe
catches it up using the stored verified history.

```mermaid
stateDiagram-v2
    [*] --> Synchronized: prefill
    Synchronized --> Verify: propose and stage
    Pending --> Verify: draft catch-up and fused target input
    Verify --> Synchronized: commit and eager reconciliation
    Verify --> Pending: publish after committing accepted prefix
    Verify --> Aborted: cancellation or exception
    Pending --> Synchronized: consume pending on target-only transition
    Synchronized --> Done: stop
```

In the diagram, a target-only transition synchronizes the target with the
logical history. Its idle draft may remain behind. Any round exception
discards both sessions and their pending handles, even when the target
has already committed. Earlier published output remains valid. An
aborted request cannot resume. Committed-logit inspection is available
when the target represents the complete logical prefix.

## Adaptive policy and metrics

Adaptive decoding starts with two target-only baseline rounds. With at
least six tokens of remaining budget, it permits up to two probes, first
K=2 and then K=4, clipped to the configured and available capacity.
It keeps per-K decaying counts of positions reached and accepted, an
EWMA of the extra emitted token, and guarded and cooldown-excluded round
time. Expected accepted length sums the products of observed
position-conditional acceptance probabilities. It selects using guarded
wall throughput, a 15% entry margin and 5% incumbent margin. Two
consecutive probe/selected losses retire speculation for the request.
There is no transfer of timing or acceptance estimates between requests.
Draft catch-up is charged in the round that uses it. The default remains
target-only.

Lookup mode searches verified prompt and output history for a recent
matching suffix of two through eight IDs and proposes the actual
following IDs. It uses the same target transaction and falls back when
no match is available. Lookup is greedy only.

Each successful round reports candidates, the accepted prefix, rejected
suffix, correction or bonus, emitted IDs, physical frontiers, pending
token, source, verifier, stage durations and process memory. Aborted
rounds can report attempted work but emit no tokens and have no live
frontiers. A target forward count refers to native calls, with staging
row counts reported separately. Draft catch-up uses one prefill call
even when it processes several history IDs. Prefill and its pacing are
separate from decode timing. Cooldown-excluded time subtracts all guard
sleeps and still includes native scheduling, memory checks and sampling.
This remains elapsed time. Time to first
token includes prefill and the first successful round. Amortized round
latency is distributed across the tokens released together. The
benchmarks retain raw round timing and include final reconciliation.
