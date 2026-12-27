# Trusted local prefix reuse and batched prefill

Prefix reuse is opt-in within a model-bound runtime. Sessions sharing a
runtime can use named namespaces of up to 64 non-NUL bytes. A key also
includes the body and head policies. Immutable model object identity,
FP16 geometry, page layout, absolute position origin and the compiled
arithmetic contract are fixed by the runtime. CPU and OpenMP worker
floating-point state must use round-to-nearest and gradual underflow.
The registry finds the longest common prefix by comparing actual
token IDs page by page. Only complete committed pages from successful
prompt calls are published. Draft catch-up and speculative rounds do
not populate the prefix registry.

A hit is restricted to complete pages strictly before the final prompt
token. A fresh session attaches those pages, reconstructs the remaining
KV rows at their original absolute positions and calculates its own
last-token logits. There is no logit snapshot. A request starts with
an empty registry when launched in a new CLI process. To reuse entries,
retain the runtime across sequential native requests in the same trust
boundary.

The registry has bounded LRU capacity. When allocation has no free
slots, it removes the oldest remaining entries and retries a bounded
number of times. Pages held by live sessions stay pinned. If the live
working set still consumes the arena, the operation fails and retains
the original session state. `clear_prefix_cache()` drops registry
references while retaining live sessions and model weights.

## Exact prompt processing

Batched prefill uses the speculative decoding projection kernels in layer-major
chunks of at most eight positions. Each query can attend through
its own position. Chunks share a single transaction across the whole
prompt suffix, and its last position alone runs final RMSNorm and the
vocabulary head. Serial prefill remains separately selectable.
Cancellation, numeric failure and arena exhaustion roll back any
attached or newly allocated state and leave prior caller output
unchanged. Prompt and cache metrics report the numbers reused and
evaluated separately.

```python
runtime = tiger.CacheRuntime(model, page_size=16, prefix_entries=8)
for prompt in (first_prompt, related_prompt):
    session = tiger.Session(model, 1024, runtime=runtime,
                            prefill_policy="batched", prefix_cache=True,
                            cache_namespace="local-demo")
    session.prefill(prompt, logits)
    print(session.metrics()["reused_prompt_tokens"], session.next_token())
    del session
print(runtime.cache_metrics())
```

The equivalent decoder options are `target_runtime`,
`draft_runtime`, `prefill_policy`, `prefix_cache` and
`cache_namespace`. A dual-model decoder uses separate runtimes for
draft and target. All processing stays native and the synchronous
nanobind call releases the GIL. Callers retain valid contiguous buffers
and avoid mutating them while a call is active.

Run `py/benchmark_cache.py --mode prefix` for a persistent-process
demonstration with matched uncached prompts, population, warm hits,
a changed suffix, mismatch and eviction. Prefix lookup and compute
time are reported alongside guard waits, RSS and occupied storage.
