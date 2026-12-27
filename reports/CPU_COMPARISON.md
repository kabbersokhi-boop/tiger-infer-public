# Independent CPU inference comparison

This study compares the local service and native TigerInfer engine with llama.cpp. The implementation baseline was `a6b9ea392fa39569c5403c3d0ad281f091d59b31`. Functional regression checks passed. Resource findings cover the completed workloads. Laptop thermals blocked sustained runs and real dual-profile serving. Target-only remains the default.

## Serving audit

- **Expired browser scope during upload.** Generation and comparison validate the opaque cookie again after the asynchronous body read, before synchronous admission. Both endpoints have tests that evict the scope while the body is suspended.
- **Resource readiness after abort.** Health, metrics and request admission share a synchronized resource hold. A process-lifetime peak at the ceiling latches failure. A transient hold can clear when the worker is idle, process swap is zero, host availability has recovered and the package cools below the conservative resume threshold. Guard limits and memory ceilings remain in place.
- **Abandoned rounds and cancellation.** Candidate IDs can remain diagnostics. The stream suppresses accepted counts, emitted IDs, corrections, bonuses and unusable frontier values for abandoned rounds. Guard-reason arbitration retains diagnostics. Backpressure and disconnect still use atomic cancellation and one worker, which owns the decoder until native work returns.
- **TTFT and partial text.** Trial and request clocks use the same worker-observed first-ID instant with distinct origins. Native TTFT, per-trial server TTFT, request elapsed time, browser first-ID delivery and first visible text are separate metrics. The workbench discards old or out-of-order snapshots, and displays process-lifetime RSS high water. On failed streams the terminal partial cannot contradict emitted UTF-8. No new output is emitted from a failed round.
- **Scope and registry ownership.** The bounded cookie registry and scoped clearing stay in place. Runtime eviction remains bounded. The diagnostics routes serve named, checked-in evidence with no access to browser namespaces, prompt state or arbitrary paths.
- **Install without changing accepted reports.** The asset bootstrap reuses or fetches the official tokenizer and chat template using the checked-in pins and leaves historical evidence untouched. It passed in a fresh network namespace with verified local assets. Regression fixtures cover local reuse and rejecting invalid downloads before publication.

## Verification

| Gate | Actual result |
| --- | --- |
| Release native CTest | 22 passed |
| Release engine Python | 263 passed |
| Release service Python | 41 passed |
| ASan/UBSan native CTest, leak detection enabled | 22 passed |
| ASan/UBSan engine Python | 263 passed |
| ASan/UBSan service Python | 41 passed |
| Native-only Release CTest | 22 passed |
| Chromium workflows | Two passed. Synthetic service interaction, cancellation, typed thermal error, comparisons, text safety and mobile layout. Separately, authentic recorded-event rendering, evidence hashes, matched pilot table and layout. |
| Official tokenizer UTF-8 and chat boundaries | One passed |
| Real 0.5B fixed-ID native executions | Two passed, AVX2 and AVX-512. Independent comparison produced identical IDs. |
| Remaining fresh heavy real-model regressions | Deferred after the dual startup reached 99 °C and the independent target hash run reached 97 °C. HTTP workbench ran nine real-model tests. |

Python sanitizer tests preload ASan and libstdc++, and disable host interpreter leak reporting. The native sanitizer runs retain leak detection. The regression logs are summarized in [verification.txt](benchmarks/cpu-comparison/verification.txt).

## Dual-profile service diagnosis

The HTTP workbench browser run stopped in prefill at 5,857,280 B of process swap, with a 1,675,993,088 B process-lifetime RSS high water and approximately 2.50 GB host available at the observation. At cleanup the process held 1,521,278,976 B file-backed and 148,291,584 B anonymous resident memory. The official files together are 1,494,957,440 B. Thus model-backed residency is comparable to the full packed weights. The observed process RSS stayed below the ceiling.

The HTTP workbench cache pools reserved 33,030,144 B target and 14,155,776 B draft at 16-token pages. Post-abort occupancy and resident cache payload were zero. A successful startup uses one tokenizer on the dedicated worker, one model mapping per checkpoint, a 16 MiB serving ledger reservation and 1 MiB streamed hash reads. The native ledger charges mapped pages that are not yet resident, plus reservations and current RSS conservatively. Decoder workspace and logits have separate reservations. Greedy mode allocates no FP64 probability scratch. The browser and competing host activity could contribute to pressure, but there is no simultaneous per-browser attribution for the original event. The recorded swap proves the guard had a reason to abort. There is no evidence to assign it chiefly to Chromium, a duplicate mapping, a broken ledger, or one Python allocation. [HTTP workbench aborted measurement](benchmarks/streaming-http/dual-http-browser.json)

One headless retry used a fresh network namespace, six stable admission samples below 76 °C, a 2,300,263,808 B available-memory floor and an 83 °C serving pause. The startup check passed at 66.05 °C and approximately 2.97 GB available. The server aborted during guarded startup before admitting a generation request. Its independent sampler reached 99 °C, high water was 969,953,280 B, post-abort RSS 71,925,760 B and observed process swap zero. At the health sample, 3.79 GB host memory was available. Host-wide swap-out rose by 248,256 pages between the last admission and health samples, across all processes. The raw sampled state has no model-level split at the failed stage. This establishes thermal blockage in a headless attempt and does not resolve the original swap attribution. No second headless recovery, dual browser attempt or post-startup target equivalence claim was made. The planned workload was exact batched prefill, paged KV, delayed K=2, greedy AVX2, two new IDs and prefix reuse off. [Admission](benchmarks/cpu-comparison/dual-admission.json) · [HTTP result](benchmarks/cpu-comparison/dual-http.json)

## External inference comparison

Upstream llama.cpp b8350 at `b4768955c47f8052710dbbe0cbf816f9e7aca93d` was built outside the project with GCC 16.2.1, CPU native ISA enabled and GPU and BLAS backends disabled. The fixed-ID development adapter calls upstream's public C API, enables upstream native optimizations and uses a four-worker strict CPU mask. All completed processes sampled masks 0, 1, 2, 3 or the enclosing 0–3 mask. TigerInfer independently verified four physical cores. Commands, options and runtime device/ISA information are recorded. The probes share the official 428,730,208-byte 0.5B GGUF, hash `7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed`, fixed eight input IDs, 1024 context positions, FP16 KV, an eight-token batch ceiling, no warmup, and greedy decoding over the same valid IDs. The emitted sequence was exactly `[15, 198, 40, 2776]` across the three runs. [Upstream setup](benchmarks/cpu-comparison/upstream-build.txt) · [Methodology](../docs/BENCHMARK_METHODOLOGY.md)

| Engine | Trials | Model construction ms | Setup ms | Prefill wall ms | First ID wall ms | Subsequent decode tok/s | Four IDs wall ms | Sampled RSS high water B | Start / peak / end °C |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [llama.cpp CPU native](benchmarks/cpu-comparison/llama-draft.json) | 1 | 949.99 | 7.91 | 36.19 | 36.37 | 41.22 | 109.16 | 693,358,592 | 73 / 93 / 85 |
| [TigerInfer AVX2](benchmarks/cpu-comparison/tiger-avx2-draft.json) | 1 | 108.25 | 15.04 | 368.58 | 368.90 | 8.40 | 725.91 | 473,059,328 | 69.05 / 78 / 72 |
| [TigerInfer AVX-512](benchmarks/cpu-comparison/tiger-avx512-draft.json) | 1 | 1,102.94 | 14.95 | 226.23 | 226.39 | 9.99 | 526.74 | 473,247,744 | 74.05 / 78 / 68 |

Three subsequent decode steps averaged 24.26 ms, 119.00 ms and 100.11 ms in table order. TigerInfer recorded 377.11 ms AVX2 and 239.93 ms AVX-512 native waits, both attributed to pacing across prompt and decode. Its internal package maxima were 82 °C and 80 °C. The supervisor records a separate sampled peak, with different cadence. All three measured zero process swap. The llama.cpp run coincided with 29,529 host swap-out pages and a smaller memory-availability minimum of 2.89 GB. The TigerInfer runs recorded zero host swap-out in their intervals. With the native march setting, upstream runtime reported AVX2, FMA, AVX-512, VBMI, VNNI, OpenMP and repacking enabled. The explicit per-ISA CMake toggles are superseded by native compiler selection in this build. Disk-cache state is unknown, and construction also includes TigerInfer integrity checking. The construction differences cannot be assigned to engine speed.

The matched pilot measured lower upstream request and decode latency, with higher sampled RSS. It establishes a comparison point under these conditions. It cannot establish sustained ratios or isolate the benefit of a specific kernel. Native TigerInfer accounting records AVX2 46.36 ms attention, 172.05 ms FFN and 35.80 ms output projection, and AVX-512 47.04 ms attention, 121.85 ms FFN and 35.66 ms output projection. Guard-aware wall time also includes waits and work outside these three timers. Q4_0 activation quantization and upstream optimized CPU matrix paths are plausible contributors to the performance difference. This trial did not profile those separately or measure DRAM counters. SIMD width, prefill weight reuse and KV layout also affect the result.

The upstream synthetic `llama-bench` workload stopped at 94 °C before returning a usable sample. The 1.5B file is the accepted official target, with expected SHA256 `dcd819ff094852c38faba6873d8ff0c9d51eadb2844539e52042ae5d647bbfdb`. The fresh target verification attempt stopped at 97 °C. No matched target measurements followed. Reassessment sampled 1.42 GB host available, below even the 1.5 GiB baseline comparison floor. Startup-temperature deferrals and both interruptions remain in the [raw directory](benchmarks/cpu-comparison/). No HTTP-equivalent llama.cpp result was measured. One completed sample per engine precludes a median or run-to-run range.

## Workbench evidence

Recorded execution intentionally lives on its own tab. It uses [the native paged trace](benchmarks/paged-cache/paired-speculation-final.json) exactly as committed at `cb472a108df80b4ffd30abbb84809c8066f883c2`. The exporter verifies the distributed SHA-256 digest against the [evidence manifest](EVIDENCE_MANIFEST.json). On AVX2 with delayed K=2, the first round proposed `[358,1079]`, accepted 358 and corrected to 2776. The second proposed 264 and corrected to 4460. Committed IDs were `[358,2776,4460]`. The recorded before/after frontiers, pending token, per-stage times, zero process swap and 90 °C native peak come from the same run. The table also retains the delayed-to-serial medians of 0.77× guarded and 0.67× excluding waits. Draft forwards, verification and reconciliation explained why batched verification alone did not yield consistent complete-loop gains.

The earlier target-only lookup fixture accepted five of five history proposals for its repetitive prompt at 2.17 tok/s guarded versus 2.15 tok/s serial. This evaluates the existing optional route on a favorable one-trial fixture. It is history lookup, with no neural draft. No fresh live lookup or broader speed claim is made. [speculative decoding lookup evidence](benchmarks/speculative-decoding/avx2-repeat-adaptive.json)

The prefix bars show a single measured target pair with identical token IDs. Reusing 16 out of 19 prompt positions reduced guard-excluded prefill from 1.51 s to 0.39 s. Server TTFT was 21.21 s cold and 2.39 s warm, including waits. The reduction in computed tokens explains the prefill benefit; cooling explains part of the large server-clock difference. [Raw HTTP comparison](benchmarks/streaming-http/http-target-retry.json)

- [Recorded native speculative trace](benchmarks/paged-cache/paired-speculation-final.json)
- [External comparison screenshot](screenshots/cpu-comparison/external-comparison.png)
- [Draft browser generation](screenshots/streaming-http/live-inference.png)
- [Prefix comparison screenshot](screenshots/streaming-http/prefix-comparison.png) and [cache explorer](screenshots/streaming-http/kv-cache.png)

These captures show recorded evidence or a completed local run. Synthetic UI fixtures cover regression cases. No successful live dual-model capture was recorded.

## Executed verification and reproduction

The commands use the pinned local environments from this study. Fresh execution should use new artifact filenames. No full clean-checkout build or portable baseline build was attempted, to avoid needless compilation while the laptop was stopping sustained jobs.

~~~bash
TIGER_HARDWARE_REPORTS="$PWD/build/cpu-comparison/hardware" bash scripts/verify.sh
cmake -S . -B build/native -G Ninja -DCMAKE_BUILD_TYPE=Release -DTIGER_PYTHON=OFF
cmake --build build/native --parallel 2
.venv-reference/bin/python py/hardware_probe.py run --check build/native/tiger_isa_check -- \
  ctest --test-dir build/native --output-on-failure

python_bin=.venv-reference/bin/python
export PYTHONPATH=py:build/release:tests/python
"$python_bin" py/hardware_probe.py run -- "$python_bin" -m pytest -q tests/service
PYTHONPATH=py:build/sanitize:tests/python "$python_bin" py/hardware_probe.py run \
  --check build/sanitize/tiger_isa_check -- env \
  LD_PRELOAD="$(c++ -print-file-name=libasan.so):$(c++ -print-file-name=libstdc++.so)" \
  ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
  "$python_bin" -m pytest -q tests/service
"$python_bin" py/hardware_probe.py run -- "$python_bin" -m pytest -q \
  tests/real/test_inference_real.py::test_official_incremental_utf8_and_chat_boundaries
unshare -Urn "$python_bin" py/fetch_generation_config.py --with-tokenizer
"$python_bin" py/hardware_probe.py run -- "$python_bin" py/server.py --help

llama_src="$HOME/tigerinfer-external/llama-b8350"
git ls-remote --tags https://github.com/ggml-org/llama.cpp refs/tags/b8350
git clone --depth 1 --branch b8350 https://github.com/ggml-org/llama.cpp "$llama_src"
git -C "$llama_src" rev-parse HEAD
cmake -S "$llama_src" -B "$llama_src/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=ON -DGGML_BLAS=OFF -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_METAL=OFF \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF
nice -n 8 cmake --build "$llama_src/build" --parallel 2 --target llama-bench
c++ -std=c++20 -O3 scripts/llama_fixed_ids.cpp -I"$llama_src/include" -I"$llama_src/ggml/include" \
  -L"$llama_src/build/bin" -Wl,-rpath,"$llama_src/build/bin" "-l:libllama.so.0" -lggml-cpu -lggml-base -lggml \
  -o "$llama_src/build/llama_fixed_ids"
"$llama_src/build/bin/llama-bench" --help
"$llama_src/build/bin/llama-bench" --list-devices
"$llama_src/build/llama_fixed_ids" --system-info
export PYTHONPATH=py:scripts
pilot() {
  .venv/bin/python scripts/compare_cpu_engines.py "$1" "$2" --wait-for-start 40 \
    --probe "$llama_src/build/llama_fixed_ids" --llama-build "$llama_src/build" \
    --output "reports/benchmarks/cpu-comparison/$3.json"
}
pilot hash draft sha256-draft
pilot llama draft llama-draft
pilot tiger-avx2 draft tiger-avx2-draft
pilot tiger-avx512 draft tiger-avx512-draft
pilot llama-bench draft llama-bench-draft
pilot hash target sha256-target
.venv/bin/python scripts/check_dual_admission.py \
  --admission reports/benchmarks/cpu-comparison/dual-admission.json \
  --output reports/benchmarks/cpu-comparison/dual-http.json

python scripts/export_recorded_evidence.py
node --check py/workbench/workbench.js
node --check scripts/recorded_evidence_browser.mjs
export PYTHONPATH=py:build/release:tests/python:tests/service
.venv-reference/bin/python py/hardware_probe.py run -- \
  .venv-reference/bin/python tests/service/browser_fixture.py
# In a separate terminal, point TIGER_PLAYWRIGHT and TIGER_CHROME at local installations.
node scripts/recorded_evidence_browser.mjs 8081 build/recorded-speculation.png
node scripts/streaming_browser.mjs 8081 fixture
git diff --check
~~~

Also inspected the upstream CMake cache, git object and tracked file inventories, ignored asset paths, model metadata and repository ownership. Upstream b8350's `llama-bench --version` returned unsupported option. The source tag and SHA identify the built release.

## Results and coverage

| Area | Status |
| --- | --- |
| Functional hardening | Passed the native, engine, service, sanitizer and browser regression gates above. |
| Resources | Completed probes stayed below 2 GB with zero observed process swap. Real dual HTTP startup remained blocked. Sustained thermal stability remains open. |
| Performance evidence | One matched fixed-ID draft pilot per engine. Synthetic upstream and target work aborted under guard. No sustained or universal acceleration claim. |
