# Paged KV, exact prefill, and prefix reuse

Paged kv and prefill adds bounded FP16 KV arenas, generation-checked page handles,
transactional suffix reclamation, model-scoped prefix reuse, and exact
batched prefill. The accepted input commit was
`0f4f1c69a826644b3cf83f181bd0b1c17731613a`. The contiguous cache,
serial prefill and target-only decoder remain the defaults.

## Functional and numerical validation

The release and native ASan/UBSan suites each passed 22 native tests.
Python passed 263 fast tests in both configurations. The native-only
build also passed 22 tests. The original speculative decoding baseline passed
18 native and 227 Python cases per configuration and all eight
real-model checks in separate guarded processes. The final Release
binary reran those eight and the new paired paged test, for nine
distinct real-model tests passed. Native ASan leak
detection remained enabled. The Python ASan run excluded host
interpreter leak attribution and retained ASan/UBSan error checking.

Native arena, randomized cache and speculative fault-injection tests
cover stale generations, invalid handles, reuse, reference conservation,
mixed layer frontiers, partial commit, cancellation and failure
after one model has committed. Python tests cover all partial
acceptance lengths, COW rollback, LRU eviction with live owners,
pool exhaustion, clear while another session is evaluating, precise
model, namespace and kernel scope, and cache lifetime after caller
deletion. A 1024-token test filled all 128 eight-token pages and
recomputed the final page on a hit, reclaiming the expired registry
reference under pressure. Prefix comparison uses exact arrays with
no hash equivalence shortcut.

Both pinned checkpoints passed a nine-token AVX2 test crossing an
eight-token page boundary. Each model compared contiguous serial,
paged serial, paged batched, and a warm hit reusing eight tokens. Every
full 151,936-slot logit vector compared bit-for-bit, including masked
positions. The sample also compared early, middle and final layer
traces, every FP16 KV word, two subsequent full logit vectors, and
three greedy token IDs. All four paths gave IDs `[198, 9707, 11]`
on this fixed diagnostic prefix.

| Model | Committed FP16 words | Layer trace FP32 words | Maximum finite logit error |
| --- | ---: | ---: | ---: |
| Draft 0.5B | 55,296 | 41,984 | 0 |
| Target 1.5B | 129,024 | 74,752 | 0 |

The paired delayed decoder emitted IDs `[358, 2776, 4460]` with both
backends and matched the complete final continuation logits. It hit
a partially accepted round, a pending input and a final reconciliation,
with both 1024-position session capacities admitted. Synthetic
tests also compared seeded temperature sampling with contiguous,
cold paged and warm paged caches and exercised cross-model fault
injection on the paged backend.

[Draft exact comparison](benchmarks/paged-cache/draft-equivalence-short-avx2.json) ·
[Target exact comparison](benchmarks/paged-cache/target-equivalence-paced-avx2.json) ·
[Paired delayed verification](benchmarks/paged-cache/paired-speculation.json) ·
[Final paired rerun](benchmarks/paged-cache/paired-speculation-final.json) ·
[Verification log](benchmarks/paged-cache/verification.txt)

## Ownership, defects and budget

The paged backend holds validated physical references in each logical
sequence table and allocates all pages for a transaction before
computing. The original reference remains pinned during a shared-tail
COW. A zero commit restores that reference while positive commit
discards it. A rejected suffix at the end of a retained block is
logically inaccessible. Prefix population is restricted to public
prompt processing and the runtime checks the canonical x86 FP state
on the caller and SIMD worker team before allowing reuse. The last
prompt token is always computed afresh.

Failed allocation attempts restore the original logical cache and
output buffer. The COW and suffix pages can be reclaimed without
recreating any accepted cache state. Draft catch-up now reports that
work separately from public prompt counters. An attached prefix is
invisible in aggregate committed-state telemetry until the complete
prompt transaction commits. These two accounting boundaries were
checked independently of the attention arithmetic.

Combined default 16-token pools reserve **47,185,920 bytes** of payload.
The paired run occupied one block per model (655,360 total payload
bytes) and reported **2,293,760 bytes** of actual resident arena
pages. Live process RSS in that paired process was **1,709,367,296
bytes** for the contiguous sample and **1,682,296,832 bytes** for the
paged sample. These successive RSS observations include model
mappings, heap reuse and workspaces. They show a measured
27,070,464-byte difference at these request boundaries. No process
swap was recorded in either sample.

[Cache design and lock order](../docs/PAGED_KV_CACHE.md) ·
[Reuse contract](../docs/PREFIX_REUSE.md) ·
[Memory budget](../docs/MODEL_MEMORY_BUDGET.md)

## Thermal and profiling methodology

All inference ran sequentially under the physical-core launcher.
The i5-1135G7 supplied four pinned workers. The initial 19-token
draft attempt reached **100 °C** during cooldown with host-wide
swap-out activity and aborted. After temperature recovered, the
shortened draft comparison passed. The first shortened target
comparison reached **100 °C** during cooldown after its initial
contiguous prefill. The retry used a lower 84 °C workload pause
and retained the 100 °C critical abort, the inherited bounded waits,
and the stricter resume threshold. It completed the full comparison
with a peak of 96 °C. The abort records are retained.

Timing starts after model load, output-buffer preparation and session
construction. TTFT ends when native greedy selection returns the
first ID. Each measured prefill produces exactly one output-head
vector, and diagnostic continuations run outside the prefill interval.
Wall time and wall time excluding native guard sleeps are separately
recorded. Warm pool residency and external host activity vary between
samples. Full-model throughput and speculative decode speed remain
outside the claims made from these prompt measurements.

[Initial draft abort](benchmarks/paged-cache/draft-equivalence-avx2.json) ·
[Initial target abort](benchmarks/paged-cache/target-equivalence-short-avx2.json)

## Allocator and memory utilization

The native allocator test used the draft and target KV geometries with
requests of 9, 17, 33, 129, 513 and 1,024 tokens, three samples each.
Paged allocations acquired actual arena slots, followed by a bounded
physical touch of one word per backing OS page. Separate clocks
measure free-list acquisition, page touching, half-length suffix
release and final teardown. The contiguous comparison constructed and
destroyed a real pre-zeroed 1024-position KV cache each time. These
allocator workloads performed no Transformer math.

| Model | Page tokens | Reserved payload | Tail at 33 tokens | Median allocation | Median half-release |
| --- | ---: | ---: | ---: | ---: | ---: |
| Draft | Contiguous | 12,582,912 B | 12,177,408 B unused | 796 µs | — |
| Draft | 8 | 13,369,344 B | 86,016 B | 1.02 µs | 0.38 µs |
| Draft | 16 | 14,155,776 B | 184,320 B | 0.50 µs | 0.20 µs |
| Draft | 32 | 15,728,640 B | 380,928 B | 0.51 µs | 0.18 µs |
| Target | Contiguous | 29,360,128 B | 28,413,952 B unused | 1,975 µs | — |
| Target | 8 | 31,195,136 B | 200,704 B | 3.08 µs | 0.44 µs |
| Target | 16 | 33,030,144 B | 430,080 B | 0.91 µs | 0.31 µs |
| Target | 32 | 36,700,160 B | 888,832 B | 0.39 µs | 0.26 µs |

The paged allocation column excludes first-page touch and one-time
pool creation. The contiguous column includes initializing its storage.
After a full native touch and release, the paged target pools still
reported 29,360,128 resident bytes within the free arena. The
allocator peak process RSS for the 16-token target configuration
was 34,480,128 bytes, close to the contiguous control's 34,406,400.
The 16-token default balances fewer slot operations than eight-token
pages against the extra tails and reservation of 32-token pages.
Eight-token pages remain useful for finer-grained short prefixes.

[Draft allocator samples](benchmarks/paged-cache/draft-allocator.json) ·
[Target allocator samples](benchmarks/paged-cache/target-allocator.json)

## Persistent target prefix reuse

These requests used one target model and one runtime with 8-token
pages and a single LRU entry. Each input contained 11 tokens and
each prefill projected the entire vocabulary once. Comparison
pairs had identical IDs and bitwise output. Changed suffix and
mismatch cases used their own matched controls.

| Workload | Reused / evaluated tokens | TTFT ms | Prefill ms excluding guard waits |
| --- | ---: | ---: | ---: |
| First uncached | 0 / 11 | 3,378 | 845 |
| First population | 0 / 11 | 3,179 | 635 |
| Identical warm prefix | 8 / 3 | 789 | 268 |
| Same prompt uncached after hit | 0 / 11 | 4,963 | 659 |
| Changed suffix with warm prefix | 8 / 3 | 942 | 198 |
| Same changed suffix uncached | 0 / 11 | 3,163 | 634 |
| Different prefix uncached | 0 / 11 | 5,228 | 667 |
| Different prefix and LRU eviction | 0 / 11 | 6,643 | 706 |
| Original prefix after eviction | 0 / 11 | 5,364 | 730 |

Warm identical TTFT fell from 4,963 to 789 ms (6.29×) in the
adjacent comparison. Its cooldown-excluded prefill ratio was 2.45×.
A changed suffix saved eight evaluations and lowered TTFT from
3,163 to 942 ms (3.36×). Actual prefix lookup took about one to two
microseconds per lookup in this trial. The runtime retained a
229,376-byte inactive prefix page. Sharing the live session and
registry reference saved one duplicate payload page. Clearing
released the retained slot and left the anonymous arena mapped.
The cold and mismatch timings include variable pacing so these
samples cannot isolate registry population overhead from host effects.
The record preserves the entire request order.

[Persistent target measurements](benchmarks/paged-cache/target-prefix.json)

## Serial and batched prefill

For the draft, these are AVX2 median TTFTs per path from order-alternated
short samples, with one guarded sample per longer length. Each sample
compared the same complete vocabulary output. The parenthesized columns
show prefill time with guard sleeps removed. The temperature of the
individual runs is recorded with the raw times.

| Prompt tokens | Contiguous serial TTFT (prefill) ms | Paged serial TTFT (prefill) ms | Paged batched TTFT (prefill) ms |
| ---: | ---: | ---: | ---: |
| 7 | 1,076 (235) | 3,459 (268) | 1,135 (193) |
| 17 | 6,670 (576) | 2,984 (559) | 2,164 (489) |
| 33 | 8,991 (1,473) | 8,848 (1,405) | 4,783 (881) |

On the same paged backend, the 33-token draft run improved from
23.49 to 37.45 prompt tokens/s excluding cooldown. In the nine-token
AVX2 target comparison, paged serial took 1,003 ms excluding waits
and paged batched 672 ms. AVX-512 was also tested bit-for-bit on
both models. The 17-token draft crossed the default 16-token page
boundary and shared one full page on the warmed control. Its
committed KV comparison covered 104,448 words. The AVX-512 target
case used the nine-token fixture and compared 129,024 words.
All tested modes computed the same final logits and both
continuations. Guarded TTFT varied with cooling, especially in the
serial AVX-512 target sample. The isolated cache and prefill
results support optional paging and batching.

The offline CLI with draft weights, 16-token pages and batched
prefill ran inside a fresh network namespace and printed `4`,
with IDs `[19, 151645]`. It stopped at the verified EOG.
Its measured peak process RSS was 577,810,432 bytes, process
swap was zero, and the package peak was 86 °C.

[Order-alternated short runs](benchmarks/paged-cache/draft-prefill-short.json) ·
[17- and 33-token runs](benchmarks/paged-cache/draft-prefill-extended.json) ·
[Draft AVX-512](benchmarks/paged-cache/draft-equivalence-avx512.json) ·
[Target AVX-512](benchmarks/paged-cache/target-equivalence-avx512.json) ·
[Offline generation](benchmarks/paged-cache/offline-generation.json)

## Resource limits and environment

The observed process peak across the measured inference paths was
**1,709,367,296 bytes**. All recorded inference snapshots, including
aborted runs, had zero process swap. Host activity is machine-wide:
the first draft abort recorded 7,885 pages in and 48,780 pages out.
The paced target equivalence recorded 256 pages in and 103 out.
The completed persistent target benchmark observed 367 pages in and
103 out. The highest sampled temperature in a completed benchmark
was **97 °C**. The final paired test sampled 99 °C in its
contiguous control and 90 °C in its paged rerun, with zero
host swap-out pages in both. Each initial abort reached **100 °C**. The operating system, governors and thermal protection
were unchanged.

## Reproduction

Run from the repository root with the existing native and reference
environments. Choose new result filenames when rerunning evidence.

```bash
export PYTHONPATH=$PWD/py:$PWD/build/release
run() { .venv-reference/bin/python py/hardware_probe.py run -- .venv-reference/bin/python "$@"; }

TIGER_HARDWARE_REPORTS="$PWD/build/paged-cache/hardware" bash scripts/verify.sh
cmake -S . -B build/native -G Ninja -DCMAKE_BUILD_TYPE=Release -DTIGER_PYTHON=OFF
cmake --build build/native --parallel 2
.venv/bin/python py/hardware_probe.py run --check build/native/tiger_isa_check -- \
  ctest --test-dir build/native --output-on-failure
.venv/bin/python py/hardware_probe.py run -- .venv/bin/python -m pytest -q tests/python

run -m pytest -q tests/real/test_batch_real.py
run -m pytest -q 'tests/real/test_inference_real.py::test_real_inference_replay[draft]'
run -m pytest -q 'tests/real/test_inference_real.py::test_real_inference_replay[target]'
run -m pytest -q tests/real/test_inference_real.py::test_official_incremental_utf8_and_chat_boundaries
run -m pytest -q tests/real/test_model_weights.py
run -m pytest -q tests/real/test_speculative_real.py
run -m pytest -q -s tests/real/test_paged_real.py

run py/benchmark_prefill.py --model draft --kernel avx2 --length 19 --validate \
  --output reports/benchmarks/paged-cache/draft-equivalence-avx2.json
run py/benchmark_prefill.py --model draft --kernel avx2 --page-size 8 --length 9 --validate \
  --output reports/benchmarks/paged-cache/draft-equivalence-short-avx2.json
run py/benchmark_prefill.py --model target --kernel avx2 --page-size 8 --length 9 --validate \
  --output reports/benchmarks/paged-cache/target-equivalence-short-avx2.json
run py/benchmark_prefill.py --model target --kernel avx2 --page-size 8 --length 9 --validate \
  --guard-pause 84000 --output reports/benchmarks/paged-cache/target-equivalence-paced-avx2.json

run py/benchmark_cache.py --mode allocator --model draft --output reports/benchmarks/paged-cache/draft-allocator.json
run py/benchmark_cache.py --mode allocator --model target --output reports/benchmarks/paged-cache/target-allocator.json
run py/benchmark_cache.py --mode prefix --model target --page-size 8 --guard-pause 84000 \
  --output reports/benchmarks/paged-cache/target-prefix.json

unshare -Urn .venv-reference/bin/python py/hardware_probe.py run -- \
  .venv-reference/bin/python py/generate.py --model draft --kernel avx2 --kv-backend paged \
  --page-size 16 --prefill-policy batched --prefix-cache on --guard-pause 84000 \
  --prompt 'What is 2 + 2? Answer with only the number.' --max-new-tokens 4 \
  --metrics-json reports/benchmarks/paged-cache/offline-generation.json
run py/benchmark_prefill.py --model draft --kernel avx512 --page-size 16 --length 17 --validate \
  --guard-pause 84000 --output reports/benchmarks/paged-cache/draft-equivalence-avx512.json
run py/benchmark_prefill.py --model target --kernel avx512 --page-size 8 --length 9 --validate \
  --guard-pause 84000 --output reports/benchmarks/paged-cache/target-equivalence-avx512.json
run py/benchmark_prefill.py --model draft --kernel avx2 --page-size 16 --length 7 --repeats 2 \
  --guard-pause 84000 --output reports/benchmarks/paged-cache/draft-prefill-short.json
run py/benchmark_prefill.py --model draft --kernel avx2 --page-size 16 --length 17 33 \
  --guard-pause 84000 --output reports/benchmarks/paged-cache/draft-prefill-extended.json

.venv/bin/python py/hardware_probe.py run -- \
  gdb -nx -q -batch -x scripts/trace_batch.gdb build/release/tiger_gguf_tests
# Repeat the native suites after adding the explicit three-layer fixture.
cmake --build build/release --parallel 1
.venv/bin/python py/hardware_probe.py run -- ctest --preset release
cmake --build build/sanitize --parallel 1
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
  .venv/bin/python py/hardware_probe.py run --check build/sanitize/tiger_isa_check -- ctest --preset sanitize
cmake --build build/native --parallel 1
.venv/bin/python py/hardware_probe.py run --check build/native/tiger_isa_check -- \
  ctest --test-dir build/native --output-on-failure
```

## Acceptance and HTTP workbench integration

- [x] Bounded paged allocation, stale-handle rejection, required release accounting and COW isolation.
- [x] Prefix identity, explicit namespace, full-token equality, LRU eviction and clear.
- [x] Failure-atomic prefill and partial speculative commit with exact page reads.
- [x] Real-model bitwise logits, FP16 cache, trace and greedy continuation on both ISAs.
- [x] Paired paging with real speculative decoding and synthetic stochastic regression.
- [x] Release, ASan/UBSan, native-only and offline verification.
- [x] Real prefix and prefill measurements under the memory budget with abort evidence retained.

A HTTP workbench API can retain a runtime per model, bind the cache namespace
to its trusted request boundary, and surface controlled resource
exhaustion and cancellation. A local UI can expose reused and
computed prompt tokens, actual TTFT, cooldown, occupied and resident
pool bytes, and host RSS as distinct metrics. Use bounded scopes
and separate prompt and decode timings in service-level tests.
