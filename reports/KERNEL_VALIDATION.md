# Quantized kernel correctness and throughput

Kernel baseline delivered a framework-free C++20 core and an exact-buffer nanobind
module. All 7 native and 63 Python tests passed in Release and under
combined ASan/UBSan instrumentation. The native SIMD runs used four
verified physical cores. Measurements include a workload larger than L3,
a Qwen-like workload, independent FP64 checks, and an order-reversed SIMD
follow-up.

## Hardware and build

The Intel Core i5-1135G7 had 4 cores, 8 logical CPUs, 8 MiB L3, 7.50 GiB
usable RAM and an Intel 670p NVMe SSD. The benchmark launcher selected CPUs
0–3 on distinct physical cores. The native probe verified the Tiger Lake
target, AVX2, AVX-512, VNNI and OS vector state with XCR0 `0x2e7`. The
operating environment was EndeavourOS, Linux 7.2.4-arch1-2, XFCE/X11,
GCC 16.2.1, libgomp/OpenMP 5.2, CMake 4.4.3, Ninja 1.13.2, Python 3.14.7,
nanobind 2.13.0, NumPy 2.5.3 and pytest 9.1.1.
[Hardware inventory](HARDWARE.md) · [Raw hardware data](hardware.json)

The core Release target uses
`-O3 -march=tigerlake -mtune=tigerlake -fopenmp -fno-math-errno`.
Recorded compile commands include the effective per-unit overrides for the
scalar and AVX2 code. The benchmark used singleton `OMP_PLACES={0},{1},{2},{3}`,
`OMP_PROC_BIND=close`, dynamic teams disabled, and `OMP_WAIT_POLICY=PASSIVE`.
OpenMP regions checked actual worker CPUs and place coverage.

## Implementation and numerical validation

The native library provides FP64 scalar Q4_0 GEMV, independent AVX2 and
AVX-512 row kernels with register-local decoding, scalar and AVX2 RMSNorm,
and stable SwiGLU. For finite input whose conservative FP32 dot-product
bound approaches overflow, the SIMD entry points use the FP64 row kernel
on the verified four-core team. Bindings validate exact NumPy arrays and
pin their ownership across synchronous GIL-free native calls.
[Architecture and API contracts](../docs/ARCHITECTURE.md)

The independent Python decoder expands packed bits in two groups and
reads the scale as little-endian FP16. It forms FP64 products and sums
each row. For bounded inputs the test rejects any absolute error above
`1e-6 + 1e-5 * sum(abs(weight * activation))`. Normalized error is the
absolute error divided by that bound. Both columns below give independent
maxima across the Release tests and principal benchmark. A normalized
error of 1 is the acceptance boundary.

| Path | Max absolute error | Max normalized error |
| --- | ---: | ---: |
| Scalar | 3.777e-6 | 0.0008474 |
| AVX2 | 2.288e-5 | 0.002308 |
| AVX-512 | 1.945e-5 | 0.002305 |
| NumPy dense FP32 | 1.957e-4 | 0.02092 |

The native tests exercised the binary16 and nibble contract, hand-computed
GEMV, checked overflow and truncated buffers, a guard-page block, RMSNorm,
SwiGLU, and four-worker placement. The Python suite covered fixed and
random packed matrices, FP16 signed zeros, subnormals and extremes,
unaligned bytes, wide activations, invalid array dtypes/strides/aliases,
ownership, GIL release, and a deliberate two-thread OpenMP limit.

| Verification | Result |
| --- | --- |
| Release CTest | 7/7 passed |
| Release pytest | 63 passed |
| ASan + UBSan CTest | 7/7 passed, leak checks enabled |
| ASan + UBSan pytest | 63 passed, leak checks disabled for the host interpreter |
| Release ISA audit | Scalar row had no VEX, EVEX or packed arithmetic. AVX2 row had YMM FMA and widening, with no EVEX. AVX-512 row had ZMM FMA and widening. |
| Release instruction execution | GDB single-stepped the YMM and ZMM FMA in the same library objects linked into the measured extension. The native GEMV test exited normally. |

[Verification output](verification.txt) ·
[Row disassembly](benchmarks/row-disassembly.txt) ·
[GDB execution evidence](benchmarks/simd-execution.txt)

## Performance

Each case used three warmups and 25 measured calls. Times include Python
dispatch, native validation, and OpenMP region overhead where applicable.
Packed-weight bandwidth is packed bytes divided by elapsed seconds and
`1e9`. The dense NumPy column applies the same calculation to the larger
FP32 representation using single-thread Netlib BLAS (Arch packages
`blas` and `cblas` 3.12.1-2). Both columns describe effective throughput.
The harness separately timed allocation, fixture preparation, dequantization,
FP64 reference construction, and repeated calls.

| Shape | Method | Median ms | p95 ms | Min ms | Max ms | Packed GB/s | Dense GB/s | vs scalar |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024×1024 | Scalar | 1.859 | 2.131 | 1.679 | 2.149 | 0.32 | — | 1.00× |
| | AVX2 | 0.040 | 0.193 | 0.034 | 0.453 | 14.64 | — | 46.13× |
| | AVX-512 | 0.033 | 0.162 | 0.030 | 0.274 | 17.90 | — | 56.40× |
| | NumPy FP32 | 1.054 | 1.961 | 0.967 | 3.165 | — | 3.98 | 1.76× |
| 4096×4096 | Scalar | 31.974 | 36.655 | 29.323 | 38.015 | 0.30 | — | 1.00× |
| | AVX2 | 0.833 | 2.675 | 0.587 | 5.274 | 11.33 | — | 38.39× |
| | AVX-512 | 0.731 | 1.239 | 0.438 | 1.716 | 12.91 | — | 43.72× |
| | NumPy FP32 | 19.619 | 22.442 | 16.982 | 24.052 | — | 3.42 | 1.63× |
| 8192×4096 | Scalar | 62.005 | 65.571 | 57.297 | 66.076 | 0.30 | — | 1.00× |
| | AVX2 | 1.118 | 2.995 | 0.943 | 3.611 | 16.89 | — | 55.47× |
| | AVX-512 | 1.100 | 3.244 | 0.853 | 3.624 | 17.16 | — | 56.39× |
| | NumPy FP32 | 44.427 | 53.015 | 36.670 | 55.528 | — | 3.02 | 1.40× |
| 4864×896 | Scalar | 8.213 | 9.545 | 7.488 | 10.268 | 0.30 | — | 1.00× |
| | AVX2 | 0.195 | 0.423 | 0.168 | 0.557 | 12.57 | — | 42.12× |
| | AVX-512 | 0.185 | 0.975 | 0.126 | 2.429 | 13.28 | — | 44.50× |
| | NumPy FP32 | 4.526 | 6.369 | 4.273 | 7.660 | — | 3.85 | 1.81× |

The 64 MiB single-thread sequential uint64 read-and-sum baseline measured
14.09 effective scan GB/s. Median was 4.762 ms, p95 7.272 ms, minimum
3.948 ms and maximum 9.822 ms. Its checksum was verified. The GEMV
throughput metric and scan rate are derived from logical bytes processed.
No direct DRAM counter reading was collected.

### AVX2 versus AVX-512

The first run favored AVX2 on three shapes. Both the first normal-order
run and the subsequent reversed-order run showed an AVX2 win at
4096×4096, while the principal run favored AVX-512 there. The 8192×4096
principal medians were within 2%, and its AVX2 p95 was lower. The table
keeps the pilot and follow-up observations.

| Shape | Pilot AVX2 / AVX-512 median ms | Reversed AVX2 / AVX-512 median ms |
| --- | ---: | ---: |
| 1024×1024 | 0.041 / 0.039 | 0.064 / 0.060 |
| 4096×4096 | 0.512 / 0.555 | 0.575 / 0.648 |
| 8192×4096 | 1.559 / 1.779 | 1.771 / 1.453 |
| 4864×896 | 0.148 / 0.165 | 0.167 / 0.150 |

The disassembly shows half as many vector FMAs per block in AVX-512,
with identical packed bytes loaded per row. The two largest packed
matrices are 9 and 18 MiB, both above the 8 MiB L3. Snapshot frequencies
in the principal run ranged from roughly 0.40 to 4.20 GHz and the package
thermal sensor read 87–100 °C during samples. The broad p95 spread and
order sensitivity are consistent with differences in cache residency,
OpenMP wake-up and scheduling, and frequency or thermal behavior.
Sysfs snapshots are read between timed calls and cannot isolate
in-kernel frequency or establish a throttling cause. Neither `perf`
nor `turbostat` was installed on this host. The measurements do not
support a single universally faster SIMD choice.

### Artifacts and memory

- [Principal raw JSON](benchmarks/quantized-kernels.json) has all samples, errors, setup timings, compile flags, sensor readings, RSS and swap.
- [Reversed-order raw JSON](benchmarks/simd-reversed.json) holds the equivalent SIMD-only follow-up, with identical seeds.
- [Pilot raw JSON](benchmarks/pilot.json) and [pilot reversed-order raw JSON](benchmarks/pilot-simd-reversed.json) preserve the initial measurements. Their RSS field used the inherited `getrusage` high-water mark.
- The largest synthetic working-set estimate was 159,776,768 bytes under the 512 MiB budget. Peak benchmark RSS was 204,402,688 bytes (194.9 MiB), the highest sampled `VmHWM` from the benchmark process. The system had about 3.08 GiB available at the start of the principal run.
- The process had zero swap usage at every check. Principal system swap changes were 0 pages in and 0 pages out. The reversed-order repeat observed 1 system page in and 0 pages out. The recorded page size was 4096 bytes.

## Defects found and resolved

- GCC could not deduce a native test table type from mixed brace
  initializers. Giving the table an explicit pair type fixed the build.
- The first Python run passed 59 of 63 cases. Failed ndarray casts
  surfaced as `std::bad_cast`, so the bridge now raises a Python
  `TypeError` with conversions still disabled. A subprocess testing a
  reduced OpenMP team inherited libgomp's single-CPU calling-thread mask
  and failed before team creation. The test now restores the intended
  four-CPU mask before launching that subprocess.
- The first benchmark had an approximately 457 MiB `ru_maxrss` high-water
  mark before workload allocation, despite a much lower resident
  footprint. The benchmark now takes its process peak from Linux's
  `VmHWM` and saves `ru_maxrss` separately. Both runs were repeated and the
  initial sample sets were retained.

## Reproduction and executed verification

The following commands ran from the repository root. The isolated
environment reused the host NumPy and pytest packages. Both builds used
the two-job presets. The sanitizer script enables fail-fast ASan and
UBSan. The Python sanitizer run preloads the GCC runtimes into CPython
and disables interpreter-wide leak attribution.

```bash
python -m venv --system-site-packages .venv
.venv/bin/python -m pip --require-virtualenv install 'nanobind==2.13.0'
scripts/verify.sh
PYTHONPATH=build/release .venv/bin/python py/hardware_probe.py run -- \
  .venv/bin/python py/benchmark.py
PYTHONPATH=build/release .venv/bin/python py/hardware_probe.py run -- \
  .venv/bin/python py/benchmark.py --simd-reversed --output reports/benchmarks/simd-reversed.json
cmake -S . -B build/native -G Ninja -DCMAKE_BUILD_TYPE=Release -DTIGER_PYTHON=OFF
cmake --build build/native --parallel 2
.venv/bin/python py/hardware_probe.py run --check build/native/tiger_isa_check -- \
  ctest --test-dir build/native --output-on-failure
python scripts/isa_evidence.py
.venv/bin/python py/hardware_probe.py run -- \
  gdb -nx -q -batch -x scripts/trace_simd.gdb build/release/tiger_native_tests
```

The virtual environment and local dependency installation succeeded.
`scripts/verify.sh` ran the Release and sanitizer builds, hardware capture,
CTest, and pytest with the outcomes above. Both benchmark invocations
verified outputs and wrote the raw JSON. The native-only build configured without Python and passed 7/7 CTest cases. The disassembly audit and GDB instruction steps succeeded.

## Known limitations

This build requires the verified Tiger Lake target and OS state. The
scalar oracle is single-threaded. The performance table combines
algorithm, precision and thread-count differences, and represents a
synthetic per-call benchmark on a shared laptop. Thermal and rate
observations are snapshots. Dense NumPy is a distinct single-thread
development reference. SwiGLU uses a scalar standard-library exponential.
The wide-activation GEMV path is correct and tested, with the FP64 cost
excluded from the bounded synthetic benchmark. The future 2,000,000,000-byte
engine budget still requires model-era measurement.

## Acceptance checklist

- [x] Sanitized hardware inventory, baseline ISA/OS gate and verified four-core OpenMP execution.
- [x] Offline C++20 Release and separate ASan/UBSan builds using Ninja and two jobs.
- [x] Exact Q4_0 format, independent scalar/F16C SIMD math, and ISA audit with execution evidence.
- [x] Scalar and AVX2 RMSNorm, stable SwiGLU, and exact-buffer nanobind API.
- [x] Deterministic native and Python tests, FP64 numerical oracle, and sanitizer evidence.
- [x] Sequential 25-sample benchmarks with raw timings, error data, memory/swap, thermal data and follow-up runs.
- [x] Model planning based on source file metadata and kernel baseline scope preserved.

[Model metadata and references](../docs/REFERENCES.md)
