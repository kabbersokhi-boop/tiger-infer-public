# Model memory budget

Gguf validation measures Linux resident bytes. File size and virtual mapping extent
are separate from residency. `GGUFModel.memory()` combines mapped size,
logical tensor bytes, mapping RSS from `/proc/self/smaps`, and a parser
index upper bound. The benchmark records process RSS, peak RSS, RssAnon,
RssFile, PSS, process swap, system swap, available memory and page faults.
The pre-load process snapshot includes Python, NumPy, the extension and the
development reference tool. Its anonymous bytes are an overhead proxy and
cannot attribute individual allocations to the interpreter. Native GEMV
uses registers and stack scalars without heap scratch. Caller-owned
vectors and streamed independent reference arrays contribute to process RSS.

Admission considers current RSS, new allocations and worst-case unfaulted
bytes of all live mappings, including mappings retained solely by views.
It also requires zero observed process swap and reserves 512 MiB of host
available memory. Shared model files are charged for each mapping. The
benchmark checks resources before significant operations and loads the
models separately before attempting the paired run. No cache eviction or
residency pinning is used. Integrity scanning touches all tensor pages.
A short page-strided read with both mappings alive verifies simultaneous
access. File-backed residency remains subject to Linux reclaim.

## Future planning

The FP16 KV cache requires `2 × layers × KV heads × head dimension × 2`
bytes per token. This yields 12,288 for the draft and 28,672 for the target.
The table charges both full model files (1,494,957,440 bytes), both caches
with 16 extra lookahead slots per model, 64 MiB scratch, 128 MiB
tokenizer/Python and 192 MiB safety headroom.

| Context per model | Draft KV bytes | Target KV bytes | Planned bytes | Fits 2,000,000,000 |
| ---: | ---: | ---: | ---: | --- |
| 1024 | 12,779,520 | 29,818,880 | 1,940,209,024 | Yes |
| 2048 | 25,362,432 | 59,179,008 | 1,982,152,064 | Yes |
| 4096 | 50,528,256 | 117,899,264 | 2,066,038,144 | No |

Start future paired inference at 1024 tokens and consider 2048 only after
measuring workspace, tokenizer memory, fragmentation and page rounding
with the implemented model runtime. The GGUF validation residency measurements
cover mapped weights and tensor math. The future memory line items
are estimates.

## Single-token baseline allocation contract

Sessions admit and allocate at most 1024 tokens. The logical draft KV
allocation is 12,582,912 bytes and the target allocation is 29,360,128 bytes.
At that capacity, the RoPE tables are 262,144 and 524,288 bytes. The FP32
arenas hold two vocabulary vectors (1,215,488 bytes), activations,
and attention score storage. The arenas and cache are initialized once.
Metrics give both the payload sizes and the larger reservation including
allocator rounding, guard and ownership state.

Mapped model reservations are charged for pages that are still unfaulted.
A mutex serializes the shared admission ledger. Model and session ownership
also hold conservative reservations for their native allocations, charged
in full in addition to RSS. This deliberately double-counts touched native
reservation pages as headroom. Admission rejects an estimated equality
with 2,000,000,000 bytes. Linux process statistics are observational and
other components must still honor the workload guard. The single-token baseline exposes
no 2048-token mode. See the paired-residency gate in the single-token baseline report
for actual model, tokenizer and session measurements.

## Batched verification session storage

At 1024 positions, batched verification reserves an additional 6,823,936 bytes
for the draft and 8,376,320 bytes for the target. Each includes
4,861,952 bytes for eight full vocabulary logit rows, a private
activation arena and bounded diagnostic traces. A session with
capacity under eight scales these allocations down accordingly.
Tentative cache entries occupy positions in the existing FP16
capacity. At K=8, logical staged K/V occupies 98,304 bytes on the
draft and 229,376 bytes on the target. The logit and cache frontier
are published together by prefix commit. A caller requesting eight
logits also owns its separate output array. Live tokenizer,
Python buffers, mappings and session reservations are included in
the paired residency measurement.

## Speculative decoding decoder reservations

Both sessions retain the existing 1024-position limits. Delayed
verification uses at most the existing eight staged positions including
any pending token. The decoder owns a bounded history of 1,024 uint32
IDs, one pending ID, one request RNG and the adaptive counters. Binding
round records are copied after compute and Python retains at most 1,024
records in a request. The caller's existing tokenizer allocation remains
part of process RSS.

Target-only greedy reserves one FP32 vocabulary row. Speculative and
lookup greedy reserve ten rows, two for current/prefix logits and eight
for verification, or 6,077,440 bytes of FP32 payload. Temperature mode
adds one FP64 target distribution and one FP64 distribution for each
potential draft proposal. At K=8 this adds 10,939,392 bytes. All
workspace is charged through the shared admission ledger before
allocation, plus bounded history and 128 KiB accounting for object
state, allocator overhead and page rounding. There is no duplicate KV
cache and no third model. Both native sessions share one request-level
thermal and resource guard, including a common cooldown budget.

## Paged KV and prefill paged arenas

At the 16-token default, each model's pool has 72 slots. The draft
arena reserves 14,155,776 payload bytes and the target arena
33,030,144, for 47,185,920 combined. This covers one full cache per
model plus eight slots each for retained prefixes, live partial pages,
and COW. It is 5,242,880 bytes above the two contiguous maximum
payloads. The paged sessions charge block tables and retain all
existing activation, logit and RoPE reservations. They no longer
reserve the contiguous KV allocations. The pool reservation covers
full rounded mapping size plus the free list, slot generations,
references and bounded residency sampling. The prefix registry
has its own admission charge. There are no final-logit snapshots.

Active KV, occupied shared or private payload, mapped and resident
pool bytes, and process RSS are separately observed. Returning a
slot to the allocator makes its storage reusable while Linux can
keep its pages resident. Reused logical KV lowers duplicate page
ownership and skips prompt work. Actual process memory includes
all model mappings, workspaces, tokenizer and Python storage.

## HTTP workbench service residency

The service retains the loaded profile's native arenas and one official
tokenizer. It adds a 16 MiB native admission reservation for Python
serving allocations, bounded request validation and event delivery, and
uses independent Linux observations while native execution owns the worker.
Measured process RSS includes the interpreter, mapped model weights and
host-populated arena pages. The target-only HTTP sample peaked at
1,235,353,600 bytes with zero observed process swap. See HTTP workbench for
measurement scope, thermal observations and separate arena totals.
