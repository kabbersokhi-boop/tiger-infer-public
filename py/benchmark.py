"""Sequential, verified synthetic kernel benchmarks on pinned Tiger Lake cores."""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import resource
import shlex
import statistics
import sys
from time import perf_counter_ns

import numpy as np

import _tiger_core as tiger
from hardware_probe import MIB, ROOT, memory, sensors, swap, THREAD_ENV
from reference import dense_rows, errors, oracle


SHAPES = [(1024, 1024), (4096, 4096), (8192, 4096), (4864, 896)]
METHODS = ("scalar", "avx2", "avx512", "numpy_fp32")
WARMUPS = 3
SEED = 42041


def process_memory():
    with Path("/proc/self/status").open() as status:
        return {key.rstrip(":"): int(value.split()[0]) * 1024
                for key, value in (row.split(":", 1) for row in status)
                if key in {"VmRSS", "VmHWM", "VmSwap"}}


def monitor(working_bytes):
    state = memory()
    usage = process_memory()
    available = state["MemAvailable"]
    if available < 512 * MIB + working_bytes or usage["VmSwap"] != 0:
        raise RuntimeError(f"memory pressure: available={available} process_swap={usage['VmSwap']}")
    if usage["VmHWM"] >= 2_000_000_000:
        raise RuntimeError("benchmark reached the resident memory ceiling")
    return {"memory_bytes": state, "process_bytes": usage, "swap_pages": swap(),
            "peak_rss_bytes": usage["VmHWM"],
            "rusage_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}


def timed_case(call, size, samples, cpus, metric):
    before = monitor(0)
    idle = sensors(cpus)
    for _ in range(WARMUPS):
        call()
    elapsed = []
    frequency_thermal = []
    for i in range(samples):
        start = perf_counter_ns()
        result = call()
        elapsed.append(perf_counter_ns() - start)
        if i in {0, samples // 2, samples - 1}:
            frequency_thermal.append({"sample": i, **sensors(cpus)})
        if i % 5 == 0:
            monitor(0)
    after = monitor(0)
    median = statistics.median(elapsed)
    return {
        "samples_ns": elapsed, "warmups": WARMUPS, "median_ns": median,
        "p95_ns": float(np.percentile(elapsed, 95)), "min_ns": min(elapsed), "max_ns": max(elapsed),
        metric: size / median, "representation_bytes": size, "before": before,
        "after": after, "before_warmup_sensors": idle, "sample_sensors": frequency_thermal,
        "system_swap_delta_pages": {key: after["swap_pages"][key] - value
                                    for key, value in before["swap_pages"].items()},
    }, result


def baseline(samples, cpus, budget):
    size = min(64 * MIB, budget)
    size -= size % 8
    if size < 16 * MIB:
        raise RuntimeError("memory baseline needs at least 16 MiB to exceed L3")
    monitor(size)
    start = perf_counter_ns()
    data = np.empty(size // 8, dtype=np.uint64)
    allocation = perf_counter_ns() - start
    start = perf_counter_ns()
    data.fill(17)
    preparation = perf_counter_ns() - start
    result, checksum = timed_case(lambda: np.sum(data, dtype=np.uint64), data.nbytes,
                                  samples, cpus, "effective_scan_gbps")
    assert int(checksum) == data.size * 17
    return result | {"implementation": "single-thread NumPy uint64 sum", "checksum": int(checksum),
                     "allocation_ns": allocation, "preparation_ns": preparation}


def matrix(shape, methods, samples, cpus, budget, seed):
    rows, cols = shape
    packed_bytes = rows * cols // 32 * 18
    dense_bytes = rows * cols * 4 if "numpy_fp32" in methods else 0
    # Dense preparation and oracle operate on groups of 64 rows. Reserve room
    # for their temporary arrays and the vectors in addition to matrix storage.
    working_bytes = packed_bytes + dense_bytes + 64 * cols * 24 + (rows + cols) * 32
    if working_bytes > budget:
        raise RuntimeError(f"{rows}x{cols} needs a conservative {working_bytes} bytes, budget={budget}")
    before = monitor(working_bytes)
    rng = np.random.default_rng(seed)
    start = perf_counter_ns()
    packed = np.empty((rows, cols // 32 * 18), np.uint8)
    out = np.empty(rows, np.float32)
    x = np.empty(cols, np.float32)
    packed_allocation = perf_counter_ns() - start
    start = perf_counter_ns()
    for offset in range(0, rows, 64):
        group = packed[offset:offset + 64].reshape(-1, cols // 32, 18)
        group[:] = rng.integers(0, 256, size=group.shape, dtype=np.uint8)
        scale = rng.uniform(-0.25, 0.25, group.shape[:2]).astype("<f2")
        group[..., :2] = scale.view(np.uint8).reshape(*scale.shape, 2)
    x[:] = rng.uniform(-1, 1, cols)
    weight_preparation = perf_counter_ns() - start
    dense = None
    dense_allocation = 0
    dequantization = 0
    if dense_bytes:
        start = perf_counter_ns()
        dense = np.empty((rows, cols), np.float32)
        dense_allocation = perf_counter_ns() - start
        start = perf_counter_ns()
        for offset in range(0, rows, 64):
            group = slice(offset, offset + 64)
            dense[group] = dense_rows(packed[group], cols)
        dequantization = perf_counter_ns() - start
    start = perf_counter_ns()
    expected, bounds = oracle(packed, x, dense)
    reference = perf_counter_ns() - start
    results = {}
    for method in methods:
        if method == "numpy_fp32":
            stats, _ = timed_case(lambda: np.matmul(dense, x, out=out), dense_bytes,
                                  samples, cpus, "effective_dense_gbps")
        else:
            kernel = getattr(tiger, f"gemv_{method}")
            stats, _ = timed_case(lambda: kernel(packed, x, out), packed_bytes,
                                  samples, cpus, "effective_packed_gbps")
        results[method] = stats | errors(out, expected, bounds) | {
            "checksum_fp64": float(np.sum(out, dtype=np.float64)),
            "requested_threads": 4 if method in {"avx2", "avx512"} else 1,
        }
    if "scalar" in results:
        for result in results.values():
            result["speedup_vs_scalar"] = results["scalar"]["median_ns"] / result["median_ns"]
    return {
        "shape": shape, "seed": seed, "packed_bytes": packed_bytes, "dense_bytes": dense_bytes,
        "working_set_estimate_bytes": working_bytes, "before": before, "after": monitor(0),
        "setup_ns": {"packed_vectors_allocation": packed_allocation, "preparation": weight_preparation,
                     "dense_allocation": dense_allocation, "dense_dequantization": dequantization,
                     "fp64_reference": reference},
        "method_order": methods, "methods": results,
    }


def release_compile_flags():
    # Retain options and repository-relative units, excluding machine-local paths.
    path = Path(_build_directory()) / "compile_commands.json"
    entries = json.loads(path.read_text())
    return {Path(entry["file"]).name: [token for token in shlex.split(entry["command"])
                                      if token.startswith(("-O", "-m", "-f", "-D", "-std="))]
            for entry in entries if Path(entry["file"]).parent.name == "csrc"}


def _build_directory():
    return Path(tiger.__file__).parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=25)
    parser.add_argument("--budget-mib", type=int, default=512)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/benchmarks/quantized-kernels.json")
    parser.add_argument("--simd-reversed", action="store_true", help="measure AVX-512 before AVX2")
    args = parser.parse_args()
    if args.samples < 20 or not 16 <= args.budget_mib <= 512:
        parser.error("use at least 20 samples and a budget between 16 and 512 MiB")
    if any(os.environ.get(name) != value for name, value in THREAD_ENV.items()):
        parser.error("launch through hardware_probe.py run")
    budget = args.budget_mib * MIB
    runtime = tiger.runtime_info()
    cpus = runtime["worker_cpus"]
    data = {
        "schema": 1, "before": monitor(0), "working_set_budget_bytes": budget,
        "page_bytes": os.sysconf("SC_PAGE_SIZE"), "samples_per_case": args.samples,
        "hardware": tiger.hardware(), "runtime": runtime, "omp_places": os.environ["OMP_PLACES"],
        "thread_environment": THREAD_ENV, "compile_flags": release_compile_flags(),
        "software": {"python": sys.version.split()[0], **{
            key: importlib.metadata.version(key) for key in ("numpy", "nanobind")
        }},
        "numpy_build_blas": np.show_config(mode="dicts")["Build Dependencies"]["blas"],
        "workloads": [],
    }
    # The BLAS config includes installation directories that are irrelevant to evidence.
    data["numpy_build_blas"] = {k: v for k, v in data["numpy_build_blas"].items() if k in {"name", "version"}}
    methods = ("avx512", "avx2") if args.simd_reversed else METHODS
    if not args.simd_reversed:
        data["memory_baseline"] = baseline(args.samples, cpus, budget)
    for index, shape in enumerate(SHAPES):
        print(f"{shape[0]}x{shape[1]} {', '.join(methods)}", flush=True)
        data["workloads"].append(matrix(shape, methods, args.samples, cpus, budget, SEED + index))
    data["after"] = monitor(0)
    data["system_swap_delta_pages"] = {k: data["after"]["swap_pages"][k] - v
                                       for k, v in data["before"]["swap_pages"].items()}
    data["loaded_blas"] = sorted({Path(line.split()[-1]).name
                                 for line in Path("/proc/self/maps").read_text().splitlines()
                                 if "blas.so" in line})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
