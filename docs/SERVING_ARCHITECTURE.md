# Local serving architecture

TigerInfer runs inference inside the existing C++20 engine. FastAPI handles
HTTP, input validation and delivery. The official tokenizer is loaded once
on the dedicated inference thread. Each selected GGUF is checked against the
pinned byte count and streamed SHA-256 on startup, then opened and validated
by the guarded native loader. Models and runtime arenas persist until
shutdown. Each request creates a fresh native decoder. The target profile
loads only the 1.5B checkpoint. The draft profile is a smaller demonstration
profile. The experimental dual profile loads both official checkpoints
with one tokenizer and independently owned arenas.

~~~mermaid
flowchart LR
    UI[Loopback browser] --> API[FastAPI admission and SSE]
    API --> Worker[One dedicated inference thread]
    Worker --> T[One pinned tokenizer]
    Worker --> D[Fresh native Decoder per request]
    D --> M[Immutable mapped model weights]
    D --> K[Bounded paged arenas and prefix registry]
    D --> O[Four verified physical OpenMP workers]
    Worker --> Q[Bounded event buffer]
    Q --> API
    Linux[Linux procfs and thermal sensors] --> API
    API -. Atomic cancellation .-> D
~~~

The worker proves OpenMP placement from its own thread before loading.
The Python runtime holds one active admission slot across both comparison
trials. Model and decoder allocations use the native memory ledger.
The Python process additionally charges a 16 MiB serving reservation
above observed RSS. Limits are 1,024 context positions, 64 output tokens,
eight messages and 4,096 UTF-8 message bytes, with a 16 KiB HTTP body
ceiling. The existing 256,000,000-byte pool limit and exclusive
2,000,000,000-byte process RSS limit remain active. Comparison requests
allow eight output tokens.

## Lifecycle and telemetry

FastAPI's lifespan owns the single-thread executor. On shutdown the
service signals the active decoder and waits for the worker to release
native ownership before closing the runtime. Cancellation is an atomic
native flag when a decoder exists. A separate request flag covers
validation, tokenization and the gap before native construction.
Disconnects and stalled delivery signal the same cleanup path. Queue
capacity is sixteen events plus dedicated final UTF-8 and terminal
slots. A full buffer times out after two seconds. Each transport write is
bounded independently. The event stream provides one terminal event when
delivery remains possible.

The request snapshot is replaced only after a completed native boundary.
API threads read the published snapshot. A separate sampler runs every
750 ms for RSS and temperature, with age and availability attached.
It can signal atomic cancellation on observed critical temperature, lost
telemetry, process swap or unsafe memory. The native guard retains the
authoritative stage checks, bounded pauses and hardware trips. The default
serving pause is 84 °C with a resume below 74 °C, subject to stricter
hardware limits. The operator may lower the pause. Sampled temperature
during native work and the native guard peak are separate observations.

## Scope and access

Only loopback is bound. The server validates a literal loopback Host,
same-origin browser requests and the explicit workbench mutation header.
A strict HttpOnly session cookie identifies a server-generated namespace
within a bounded registry of 32 scopes. Scope eviction leaves the active
owner's scope intact. Retired scope entries can remain in the bounded
native LRU until eviction. Current request snapshots and cancellation are
scoped to the owner. Whole-pool telemetry exposes counts grouped by native
page class. The cache clear only removes this cookie's prefix references.
Prefix comparisons use an ephemeral private namespace cleared after the
pair. This is a trusted local-user boundary. Host resource totals and
request contention are visible to local clients.

[FastAPI lifespan](https://fastapi.tiangolo.com/advanced/events/)
