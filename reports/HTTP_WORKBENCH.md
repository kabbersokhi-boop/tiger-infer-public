# Local HTTP serving and workbench validation

Http workbench builds a loopback inference service and engineering workbench
on the accepted C++20 engine at
`cb472a108df80b4ffd30abbb84809c8066f883c2`. The production entry point
binds 127.0.0.1, starts one Uvicorn process, and uses one inference
thread. The default target profile uses paged KV, batched prefill and
target-only generation. The scalar, serial-prefill and contiguous
paths remain selectable. Speculative, adaptive and lookup options call
the existing native decoder.

[Serving ownership](../docs/SERVING_ARCHITECTURE.md) ·
[HTTP and SSE v1](../docs/STREAMING_API.md) ·
[Demo guide](../docs/DEMO_GUIDE.md)

## Correctness and service boundaries

Startup streams the pinned hashes, uses the guarded native model
loader, loads one tokenizer, verifies assigned IDs and stop tokens,
and checks OpenMP placement on the inference thread itself. Real
startup verified CPUs 0–3 on four distinct cores. Requests get a fresh
decoder and one worker admission slot. A comparison reserves that same
slot for both variants. Admission, tokenization and request state are
bounded. The HTTP event pump holds a bounded queue and reserved
terminal delivery. The worker owns native sessions until a native
boundary. A disconnect, slow client, cancellation and shutdown all
reach that owner without destroying live native buffers.

The local test suite covers pre-construction and native cancellation
boundaries, blocked output, abandoned speculative rounds, duplicate
requests, malformed and oversized input, scope isolation, cleanup and
safe exception responses. The native synthetic HTTP fixture confirms
complete-page prefix reuse, changed suffix hits, different prefix and
scope misses, eviction, scoped clear and release of every active
reference. The local scope registry retains no prompt or output text.
The UI displays anonymous whole-pool cache state and uses DOM
text nodes for model output.

Typed resource signals now distinguish cancellation, arena exhaustion,
memory pressure and thermal aborts while keeping native exception
details out of HTTP. The worker publishes immutable boundary
snapshots. The independent Linux sampler can signal the same atomic
cancellation if it observes a critical temperature, lost telemetry,
unsafe memory, or process swap. The hardware ceiling is latched if
the sampler observes a process high-water at or above 2 GB.

## Real target HTTP evidence

The first target service startup stopped with a typed thermal guard
error and exposed HTTP 503. A later bounded attempt started one target
model with the configured pause reduced to 83 °C and eight-token
pages, within a fresh user and network namespace. Loopback was the
only configured network interface. All three runs used the pinned
target GGUF, AVX2, paged KV, batched prefill, greedy sampling and a
two-token output cap. The official template encoded 19 positions.
The short continuation was `2 +` with IDs `[17, 488]`. The request
ended at its requested token cap.

| Real target trial | Reused / computed | Server first ID | Native TTFT | Guarded decode | Decode excluding waits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standalone | 0 / 19 | 27.44 s | 27.41 s | 1.07 tok/s | 4.81 tok/s |
| Cold population | 0 / 19 | 21.21 s | 21.19 s | 0.50 tok/s | 5.69 tok/s |
| Warm prefix | 16 / 3 | 2.39 s | 2.37 s | 1.38 tok/s | 5.21 tok/s |

Pair server times are relative to each trial. The HTTP client first
received a token ID after **27.46 s** on the standalone request and
21.24 s from the start of the comparison. Within the pair, the first
token arrived 21.21 s after the cold prefill-start event and 2.37 s
after the warm prefill-start event. The cold and warm trials emitted
identical IDs. Native prefill fell from 20.62 s to 1.40 s with
cooling included, and from 1.51 s to 0.39 s excluding cooling.
The direction agrees with the observed reduction from 19 computed
positions to three. This was a single pair during variable host
paging and cooling. It measures prefix reuse and first-token latency.
The decode rates do not establish a decode optimization.

[Typed startup abort](benchmarks/streaming-http/startup-abort.txt) ·
[Real target HTTP events and resource samples](benchmarks/streaming-http/http-target-retry.json)

## Resource envelope

| Target-only HTTP observation | Bytes |
| --- | ---: |
| Idle process before models and tokenizer | 73,732,096 |
| Loaded models, tokenizer and server | 1,204,219,904 |
| Highest process RSS during measured requests | 1,235,353,600 |
| Post-comparison process RSS sample | 1,228,267,520 |
| Eight-token target pool reservation | 31,195,136 |
| Process swap across archived inference snapshots | 0 |

The HTTP run stayed below the 2 GB exclusive process ceiling. It is
one process measurement with three bounded requests. Native tests and
scope-clear and reset checks supply ownership evidence independently of
RSS. At one measured boundary the target pool had cached inactive
pages and no active references. Pool reservation, occupied bytes and
OS-resident pool bytes are recorded separately.

Completed native request peak samples were 96 °C, 99 °C and 84 °C.
The independent service sampler reached 100 °C at some point in the
process lifetime and sampled the package at 74 °C after comparison.
This exposed a gap between independent samples and native guard
boundaries. The final service now treats a critical independent sample
as an atomic stop signal. The original HTTP evidence predates this
extra stop path and remains intact. Host swap-out rose by 13,267
pages during standalone generation and 6,401 pages during the pair.
Those are machine-wide counters. Native process swap stayed zero
in the completed requests.

[Native budget](../docs/MODEL_MEMORY_BUDGET.md) ·
[Real Chromium run blocked at startup](benchmarks/streaming-http/browser-real-startup-abort.txt)

## Defects found during verification

- The first smoke harness treated readiness 503 as a reason to keep
  polling and attempted generation without a scope. It now reads the
  readiness response once HTTP binds, records a typed failure, and
  shuts down without repeatedly starting the model.
- Native guard errors previously reached serving as generic exceptions
  or strings. They have typed exceptions and native aborted-round
  failure codes, with stable public messages.
- Requests could have been visible to metrics during native calls.
  Only completed-boundary snapshots cross from the worker, while
  independent Linux observations carry a separate age.
- The independent temperature sampler observed a higher process-lifetime
  peak than native boundary checks. Its critical sample now cancels the
  active decoder with a thermal classification. A deterministic test
  verifies the signal and terminal wording.
- The browser initially lacked a per-workbench system-message control.
  The optional field allows a shorter pinned chat-template demonstration
  and exposes the system message used for matched comparisons.

## Browser evidence

Chromium and Playwright were already installed. The browser checks
exercised configuration, streaming, prefix comparison, cache clearing,
layout at 390 px, response-to-metric consistency and console errors.
A separate deterministic lifecycle fixture verified cancellation, a
thermal error and literal HTML-looking output as text. The images below
come from the real official draft runtime in a fresh network namespace.
It answered `4`. The independent view recorded 608.3 MB peak process
RSS, zero process swap and a 99 °C native peak on that request.
The real browser comparison reused 24 of the 27 prompt tokens, matched
greedy IDs and reduced server first-token time from 4.70 s to 2.39 s.
The four images deliberately do not show a completed real speculative
round. See the dual-profile admission result below.

- [Live inference with actual draft output](screenshots/streaming-http/live-inference.png)
- [Physical pool occupancy and retention](screenshots/streaming-http/kv-cache.png)
- [Real cold versus warm comparison](screenshots/streaming-http/prefix-comparison.png)
- [RSS, swap, package temperature and verified workers](screenshots/streaming-http/hardware-telemetry.png)

## Verification and reproduction

Use the existing local environments and the repository root. Service
tests use httpx 0.28.1. No browser binary was downloaded.

~~~bash
TIGER_HARDWARE_REPORTS="$PWD/build/streaming-http/hardware" bash scripts/verify.sh
cmake -S . -B build/native -G Ninja -DCMAKE_BUILD_TYPE=Release -DTIGER_PYTHON=OFF
cmake --build build/native --parallel 1
.venv/bin/python py/hardware_probe.py run --check build/native/tiger_isa_check -- \
  ctest --test-dir build/native --output-on-failure

export PYTHONPATH="$PWD/py:$PWD/build/release:$PWD/tests/python"
.venv-reference/bin/python py/hardware_probe.py run -- \
  .venv-reference/bin/python -m pytest -q tests/service
asan_lib="$(c++ -print-file-name=libasan.so)"
stdlib_lib="$(c++ -print-file-name=libstdc++.so)"
PYTHONPATH="$PWD/py:$PWD/build/sanitize:$PWD/tests/python" \
  .venv-reference/bin/python py/hardware_probe.py run --check build/sanitize/tiger_isa_check -- \
  env LD_PRELOAD="$asan_lib:$stdlib_lib" ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 \
  UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 .venv-reference/bin/python -m pytest -q tests/service

export PYTHONPATH="$PWD/py:$PWD/build/release"
run() { .venv-reference/bin/python py/hardware_probe.py run -- .venv-reference/bin/python "$@"; }
run -m pytest -q tests/real/test_batch_real.py
run -m pytest -q 'tests/real/test_inference_real.py::test_real_inference_replay[draft]'
run -m pytest -q 'tests/real/test_inference_real.py::test_real_inference_replay[target]'
run -m pytest -q tests/real/test_inference_real.py::test_official_incremental_utf8_and_chat_boundaries
run -m pytest -q tests/real/test_model_weights.py
run -m pytest -q tests/real/test_speculative_real.py
run -m pytest -q tests/real/test_paged_real.py

unshare -Urn bash scripts/verify_offline_http.sh target reports/benchmarks/streaming-http/http-target-repro.json 83000 8077
# Set TIGER_PLAYWRIGHT to the locally installed Playwright module.
# Set TIGER_CHROME to the locally installed Chromium executable.
unshare -Urn bash scripts/capture_workbench.sh draft 8078 build/streaming-http/browser-repro
~~~

The local lifecycle browser fixture used the same workbench and browser
automation command, with deterministic lifecycle faults confined to the
test server.

~~~bash
export PYTHONPATH="$PWD/py:$PWD/build/release:$PWD/tests/python:$PWD/tests/service"
run tests/service/browser_fixture.py
# In another terminal with the same browser variables
node scripts/streaming_browser.mjs 8081 fixture
~~~

## Dual-profile limit and acceptance

The real dual profile loaded both verified mappings and started one
browser HTTP request with the default 16-token page size and a configured
83 °C pause. Prefill returned `memory_guard` after the process observed
**5,857,280 bytes of swap**. Peak RSS in that attempt was
**1,675,993,088 bytes**. The trace contains one terminal error and zero
token events. The service shut down cleanly. The independent service
temperature sampler peaked at 94 °C and the last native snapshot for
that aborted request recorded 84 °C. The workload was left stopped.
A lightweight native synthetic browser trace attempt also stopped at
startup under the thermal guard. There is no speculative screenshot
from those attempts. Actual synthetic dual HTTP tests exercised native
proposals, rejection and correction and verified exact ID agreement
with target-only decoding. The accepted real-model speculative and
paged regressions passed separately.

~~~bash
export TIGER_PAGE_SIZE=16
export TIGER_BROWSER_EVIDENCE=build/streaming-http/dual-repro.json
unshare -Urn bash scripts/capture_workbench.sh dual 8079 build/streaming-http/dual-browser-repro
~~~

[Real dual HTTP abort and zero-token trace](benchmarks/streaming-http/dual-http-browser.json)

| Gate | Observed result |
| --- | --- |
| paged KV and prefill baseline | 22 native and 263 Python tests per Release and ASan/UBSan configuration |
| Final native Release and ASan/UBSan | 22 passed in each configuration |
| Final accepted Python and new service tests | 263 engine and 36 service passed in each configuration |
| Final native-only | 22 passed |
| Final real model regressions | Nine passed in bounded fresh processes |
| Browser lifecycle fixture | Cancellation, resource error, escaping, cache clear, comparison and responsive layout passed |
| Official draft browser | Network-isolated generation, cache display, clear, comparison and responsive layout passed |
| Official target HTTP | Network-isolated generation and cold/warm pair completed within the RSS limit |
| Experimental real dual HTTP | Memory guard abort with process swap during prefill |

Native ASan leak detection remained enabled. Python ASan/UBSan runs
excluded interpreter leak attribution and kept sanitizer fault checks.
Resource outcomes, numerical equivalence and frontend behavior were
verified separately from throughput. Functional acceptance applies to
the local target and draft serving profiles and native integration.
Sustained laptop thermals and zero-swap real dual serving remain
unresolved. The measured single-trial latency gains apply to reusable
prompts. Target-only remains the default.

[Verification commands and outcomes](benchmarks/streaming-http/verification.txt)
