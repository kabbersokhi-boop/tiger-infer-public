# Independent CPU comparison

TigerInfer and [upstream llama.cpp](https://github.com/ggml-org/llama.cpp) run in separate processes, sequentially, on the same Tiger Lake laptop. The upstream tool is pinned to b8350 (b4768955c47f8052710dbbe0cbf816f9e7aca93d) and has no role in TigerInfer installation or execution. Hash the official GGUF files from the [model manifest](../reports/model_manifest.json) before running the probes.

## Matched inputs and boundaries

Both native probes process eight fixed IDs [9707, 11, 220, 15, 198, 9707, 11, 220] in a fresh 1024-position context with FP16 K and V, a batch ceiling of eight, four distinct physical cores, greedy selection over assigned IDs 0–151664, and official end IDs 151643 and 151645. They compute one final prompt logits row, select an ID, then run up to three single-token steps. TigerInfer uses paged KV with 16-token pages and exact batched prefill. The external probe keeps upstream CPU optimizations and automatic attention selection. Neither probe warms the graph or controls disk cache state.

The process timer includes loader startup. The model timer starts at construction, which includes guard-controlled integrity scanning for TigerInfer. Setup is separate. Prefill includes native execution and synchronization. First-ID latency additionally includes greedy selection. Decode timing includes subsequent one-token forward and selection steps. Request latency starts at prefill and ends after selecting the last ID. It excludes startup, model loading, tokenization and HTTP. Decode throughput uses completed autoregressive steps. Compare emitted arrays before treating the decode trajectory as matched. Native waits recorded by TigerInfer have no equivalent subtraction for llama.cpp.

The upstream llama-bench synthetic workload generates its own inputs and reports separate prompt and generation measurements. These numbers are directional observations and cannot substitute for fixed-ID timings or HTTP TTFT. The workbench presents historical and fresh evidence separately.

## Resource controls

The supervisor records selected CPUs, sampled thread-affinity masks, current package temperature, RSS, process-lifetime high water, anonymous and file-backed RSS, process swap, MemAvailable and host swap counters. It requires package temperature below 76 °C and available memory of at least the greater of 1.5 GiB or model bytes plus 768 MiB at admission. It samples every 50 ms and stops the child process group at 94 °C, missing temperature, 2,000,000,000 resident bytes, nonzero process swap or defined unsafe host pressure. It bounds trials to 45 seconds. These are sampled observations. TigerInfer retains its own stricter native pause, pacing and trip-derived limits. All guard waits are included in comparable wall timing.

Begin with one short pilot. Preserve deferred and aborted records. Reassess the host before additional work. Report completed count and individual samples, with median and range when multiple comparable trials exist. [Implementation and commands](../reports/CPU_COMPARISON.md) · [Raw records](../reports/benchmarks/cpu-comparison/)

## Alpha evidence boundary

Release preparation did not generate new throughput results. The alpha table
uses the one matched fixed-ID draft pilot per engine and preserves the
thermal and resource context. The speculative decoding delayed speculative result is the
median of three paired guarded throughput ratios. The HTTP prefix
experiment is one pair and its guard-excluded prefill metric is separate
from server TTFT. The workbench recorded view replays archived events.

The [evidence manifest](../reports/EVIDENCE_MANIFEST.json) records the
reviewed and distributed SHA-256 values. Path and command labels were
normalized for distribution. The measurements, generated IDs, and
originating revision identifiers are preserved. The local workbench
serves the distributed artifacts without requiring access to older Git objects.
