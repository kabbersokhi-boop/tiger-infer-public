# INT8 activation quantization experiment

The implementation baseline was `840875a3b0df34d4d082eed67bb62eae07c6c208`. This phase added independent scalar and AVX-512 VNNI Q4_0 projection paths with blockwise INT8 activations, an explicit single-model policy, and workbench telemetry. The default is still FP32 activation. Synthetic numerical validation passed. Fresh real-model validation stopped at the resource gates. There is no measured end-to-end result for INT8 inference.

## Implementation and numerical contract

For each 32-element block, the workspace stores signed codes in [-127,127], a binary64 scale and the signed correction `8*sum(q)`. The rounded code is ties-away-from-zero. Zero inputs use zero codes with a positive unit scale. The scalar reference explicitly multiplies signed code pairs. The AVX-512 path unpacks the low and high nibble vectors in registers, executes unsigned-by-signed non-saturating VPDPBUSD, and subtracts the correction after reducing each block. Two blocks fit in one ZMM operation. An odd block uses EVEX YMM. Both paths scale and accumulate blocks in binary64 in original order and round to FP32. Maximum unsigned dot magnitude is 60,960 and maximum corrected magnitude is 32,512. [Numerical contract and API](../docs/ACTIVATION_QUANTIZATION.md) · [Intel VPDPBUSD reference](https://intel.github.io/SDM/instruction/VPDPBUSD.html)

The independently decoded real-arithmetic error budget is `sum(|w|*s/2)` plus binary64 scale and ratio rounding and the separately budgeted accumulation and FP32 output rounding. This bound applies to a projection, not to final logits across a whole model. Tests isolate ZMM halves and the tail, compare with a direct integer reference, and check bitwise scalar/VNNI output agreement with an independent FP64 calculation for the original activations. The Python and native cases also cover all nibble values, opposite and zero scales, extreme and subnormal inputs, halfway/adjacent rounding, alignment and guard pages, finite-value rejection, shape/alias errors, and exact replay within one activation policy.

The completed 4,864 × 896 synthetic projection had identical scalar INT8 and VNNI bits. Measured max absolute error versus independently quantized FP64 was **1.887 × 10⁻⁶** including FP32 output rounding. Measured max absolute approximation error versus the original activations was **0.251842**, relative L2 **0.005292**, and worst fraction of the analytic error bound **0.09187**. [Raw synthetic evidence](benchmarks/int8-activations/synthetic-draft.json)

## Integration and ISA evidence

The explicit `activation_policy="int8_vnni"` applies to Q4_0 body projections in a single-model target-only session with serial prefill. Q/K/V share one quantized activation, gate/up share another. The attention output and feed-forward down each prepare their own input. The output head follows the configured FP32 ISA. Runtime guards remain active at the established attention and feed-forward boundaries, plus boundaries between tiles of a large experimental projection. The native session retains one workspace under the existing admission ledger. Allocated payload is 48 bytes per block. A session reserves 7,296 bytes for the 4,864-column extent or 13,440 bytes for the 8,960-column extent. The 896-column microbenchmark reserved 1,344 bytes.

Prefix identity includes the arithmetic policy. Synthetic tests populated both policies in one namespace, verified independent misses and hits, compared same-policy logits bitwise, and released the pages. Staged verification and dual-model and lookup decoding reject INT8. The workbench and native metrics distinguish the selected policy and actual projection count. The FP32 arithmetic and native output kernels were retained.

The preflight found Intel Core i5-1135G7, AVX2, AVX-512 and VNNI, with XCR0 743. The instrumented OpenMP team occupied CPUs 0, 1, 2 and 3 on distinct physical cores. GDB broke on both EVEX forms in the actual Release worker, single-stepped each instruction, checked the resulting instruction pointer and let the guarded-page correctness fixture exit normally. [Disassembly and GDB evidence](benchmarks/int8-activations/vnni-isa.txt)

## Bounded kernel pilots

The synthetic generators used the real first-layer feed-forward gate shapes from the accepted [draft inventory](inventories/draft.json) and [target inventory](inventories/target.json). The timed 4,864 × 896 matrix contains 2,451,456 packed bytes. Each path received one warmup and three sequential samples in forward/reversed/forward order. The scalar paths ran with one thread. The SIMD paths used the same verified four cores. Kernel totals include validation, quantization where applicable, product and the synchronous binding call. Resource checks between samples are outside the measured operation. Packed throughput divides these packed bytes by the complete latency.

| Path | Total median ms | Total range ms | Quantization median ms | INT8 product median ms | Packed GB/s median |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP64 scalar reference | 8.444 | 7.510–8.910 | — | — | 0.290 |
| AVX2 FP32 | 0.318 | 0.278–0.398 | — | — | 7.711 |
| AVX-512 FP32 | 0.547 | 0.234–0.732 | — | — | 4.482 |
| Scalar INT8 | 2.831 | 2.767–3.228 | 0.00351 | 2.817 | 0.866 |
| VNNI INT8 | 0.310 | 0.310–0.398 | 0.00358 | 0.295 | 7.904 |

The median complete VNNI operation was 1.76× as fast as the AVX-512 FP32 median and 1.03× as fast as the AVX2 median in this pilot. The ranges overlap, and the fastest observed FP32 AVX-512 call beat the fastest VNNI call. The timing split puts typical quantization at about 1% of the measured VNNI call. Product time includes packed loads, nibble unpacking, signed correction, two lane reductions per pair, and binary64 scaling and accumulation. This run cannot isolate the cost of those components or establish the cause of CPU comparison's independent engine gap. The native loop still uses FP32 head projections and serial orchestration. No sustained acceleration claim follows from three samples.

## Resource and real-model gates

The watchdog reuses the CPU comparison policy. It admits trials below 76 °C and stops a child process group on a sampled 94 °C or higher, missing temperature, process swap, the 2 GB exclusive ceiling, unsafe host pressure or a time bound. Native checks use an 83 °C pause for these trials and retain lower applicable hardware limits. The smaller real-row assessment added an admission window of five observations below 72 °C with sufficient memory and no intervening swap-out. Sysfs temperature can rise between independent samples.

| Trial | Outcome | Start / peak sampled / final °C | RSS high water | Observed process swap |
| --- | --- | --- | ---: | ---: |
| [4,864 × 896 synthetic](benchmarks/int8-activations/synthetic-draft.json) | Completed | 75 / 85 / 86 | 66,097,152 B | 0 |
| [8,960 × 1,536 synthetic](benchmarks/int8-activations/synthetic-target.json) | Watchdog stop before result | 75 / 94 / 92 | 44,544,000 B | 0 |
| [0.5B single-model generation comparison](benchmarks/int8-activations/generation-draft.json) | Watchdog stop before model verification or logits | 75.05 / 94 / 92 | 39,731,200 B | 0 |
| [0.5B bounded real-row assessment](benchmarks/int8-activations/projection-draft.json) | Admission deferred | 72.05–94 during admission | — | — |
| [1.5B bounded real-row assessment](benchmarks/int8-activations/projection-target.json) | Watchdog stop before verified weights or projection | 71 / 96 / 94 | 41,107,456 B | 0 |

The completed synthetic child recorded a native sampled peak of 80 °C, 96.78 ms pacing outside timed kernel calls, and zero host swap-out pages. The aborted child intervals also recorded no host swap-out increment. During the deferred draft row assessment the host's system-wide swap-out counter rose by 49,984 pages, with available memory ranging from 1.45 to 2.42 GB. Neither official file completed fresh row comparisons here. The previous official model verification and all accepted kernel baseline–8 artifacts remain available. There are no fresh real-model complete logits, ranking metrics, generated IDs, prefill or decode timings. Those gates remain open, and the blocked workloads were not repeated after their guard decisions.

## Verification and reproduction

| Gate | Result |
| --- | --- |
| Release native CTest | 25 passed |
| Release engine Python | 271 passed |
| ASan/UBSan native CTest with leak detection | 25 passed |
| ASan/UBSan engine Python | 271 passed |
| Native-only Release CTest | 25 passed |
| Service Release and ASan/UBSan | 42 passed in each build |
| Chromium workbench | One synthetic-model workflow passed with real native VNNI execution |

Python sanitizer suites use the established ASan preload and suppress interpreter-host leak reporting. The native suite retains leak detection. [Executed checks](benchmarks/int8-activations/verification.txt)

The browser fixture needed readiness polling before Chrome connected. The smoke test also initially selected two matching labels and now addresses the serial prefill control directly. The final run verified default FP32, experimental-policy validation, a successful synthetic-model stream and VNNI telemetry based on completed projections.

~~~bash
.venv/bin/python py/hardware_probe.py run -- build/release/tiger_isa_check
TIGER_HARDWARE_REPORTS="$PWD/build/int8-activations/hardware" bash scripts/verify.sh
cmake -S . -B build/native -G Ninja -DCMAKE_BUILD_TYPE=Release -DTIGER_PYTHON=OFF
cmake --build build/native --parallel 2
.venv/bin/python py/hardware_probe.py run --check build/native/tiger_isa_check -- \
  ctest --test-dir build/native --output-on-failure
.venv/bin/python py/hardware_probe.py run -- \
  gdb -q -batch -x scripts/trace_vnni.gdb --args build/release/tiger_activation_tests

python_bin=.venv-reference/bin/python
PYTHONPATH=py:build/release:tests/python "$python_bin" py/hardware_probe.py run -- \
  "$python_bin" -m pytest -q tests/service
PYTHONPATH=py:build/sanitize:tests/python "$python_bin" py/hardware_probe.py run \
  --check build/sanitize/tiger_isa_check -- env \
  LD_PRELOAD="$(c++ -print-file-name=libasan.so):$(c++ -print-file-name=libstdc++.so)" \
  ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
  "$python_bin" -m pytest -q tests/service

PYTHONPATH=py:build/release:tests/python:tests/service "$python_bin" py/hardware_probe.py run -- \
  "$python_bin" tests/service/browser_native.py
# In a second terminal, after /health is ready, use local TIGER_PLAYWRIGHT and TIGER_CHROME paths.
node scripts/int8_browser.mjs

export PYTHONPATH=py:scripts
.venv/bin/python scripts/benchmark_int8.py synthetic draft reports/benchmarks/int8-activations/synthetic-draft.json --wait-for-start 30
.venv/bin/python scripts/benchmark_int8.py synthetic target reports/benchmarks/int8-activations/synthetic-target.json --wait-for-start 40
.venv/bin/python scripts/benchmark_int8.py generation draft reports/benchmarks/int8-activations/generation-draft.json --wait-for-start 50
.venv/bin/python scripts/benchmark_int8.py projection draft reports/benchmarks/int8-activations/projection-draft.json --settle 42
.venv/bin/python scripts/benchmark_int8.py projection target reports/benchmarks/int8-activations/projection-target.json --settle 42
~~~

Use fresh artifact filenames for any later replay on a cool, admitted host. Keep the baseline and experiment on the same hardware settings and measure complete logits before considering production or speculative use.
