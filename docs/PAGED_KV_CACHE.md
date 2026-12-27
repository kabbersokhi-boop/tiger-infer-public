# Paged FP16 KV cache

A model-bound `CacheRuntime` owns one bounded arena and one optional prefix
registry. Each session uses either that arena or its own contiguous
reference backend. Paged sessions reserve their block table, layer
frontiers, RoPE tables and inference workspace. The runtime charges
the full anonymous mapping plus metadata through the existing admission
ledger before allocating. Logical acquisition consumes a free slot and
faults backing pages only when they are touched. Paged sessions keep no
contiguous FP16 cache.

## Layout and attention

A physical slot contains `[layer][key_or_value][token][kv_head][head_dim]`
in binary16 bit representation. The OS mapping is page-aligned. The
default block holds 16 tokens and the runtime accepts 8 or 32 for
comparison. A 16-token draft slot has 196,608 bytes and a target
slot has 458,752 bytes. Slots have separate session and registry
reference counts. A process-wide allocation generation binds each
handle to its live slot. A free slot can be recycled as soon as
its final reference is released.

The logical block table retains a checked handle and a stable pointer
for each live page. Attention resolves visible blocks once per layer
and query position, then walks their rows in the original token order.
The dimension loop, grouped-query mapping, absolute RoPE position,
FP16 conversion, softmax and value accumulator retain speculative decoding
arithmetic. Contiguous attention uses one span over the same sequence.
The logits and FP16 words are compared bit-for-bit.

## Transactions and ownership

```mermaid
flowchart TD
    A[Committed frontier] --> B[Acquire pages and clone shared tail if needed]
    B --> C[Write tentative KV per layer]
    C --> D[Commit accepted prefix and release rejected pages]
    C --> E[Discard staged suffix and restore original tail]
    B --> E[Allocation failure]
    D --> F[Publish accepted logits]
```

A forward or stage reserves all required blocks before writing. Each
layer has its own tentative cursor and committed reads are bounded by the
common committed frontier. Partial commit and discard return whole
rejected suffix pages. Bytes above the retained frontier are
inaccessible and overwritten on reuse. Truncation can leave a shared
page partially visible. The next writer clones only that block and
copies only the retained positions for all layers. The source
reference stays pinned through the transaction, and rollback restores
the original source handle. An interrupted dual-model round still
discards both failed sessions.

Lock order is session writer, process compute slot, registry, then
arena. Arena release completes before any subsequent registry lock.
Registry-only metrics and clear acquire registry and then arena. A
page pointer is used only while its session or registry holds a checked
reference. The owning runtime outlives every attached session. Clearing
or evicting entries releases only registry references, and runtime
destruction drops all remaining registry ownership. Python receives
owned telemetry and diagnostic copies of committed FP16 words.

## Accounting

Pool bytes are page payload capacity, and mapped bytes include final
OS alignment. `resident_bytes` uses Linux `mincore` on the actual
anonymous arena. `occupied_bytes` counts unique slots with one or more
owners, including cache-only and tentative slots. `logical_kv_bytes`
counts the committed logical tokens held by sessions.
`active_committed_tail_bytes` sums slack in committed session tails,
so distinct references to the same physical page can contribute
separately. `shared_reference_bytes` is the payload that equivalent
unshared references would occupy beyond the unique slots. Returned
free slots can remain resident for reuse. RSS is measured independently.

The default pool has enough slots for a full 1024-token session plus
eight additional slots per model. Across draft and target at 16 tokens
per page this reserves 47,185,920 payload bytes. The shared arena
ceiling is 256,000,000 mapped bytes across the process and admission
still checks both full model mappings and all remaining allocations.

Guarded runs retain the 86 °C default pause and the critical abort.
The optional per-workload pause can only lower the default, and the
resume threshold follows it by at least 10 °C. Hardware trips can
reduce those thresholds further.
