"""Verify short, real Qwen weight operations without whole-matrix expansion."""

import argparse
import gc
import json
from pathlib import Path
import resource
import statistics
from time import perf_counter_ns

from gguf import GGMLQuantizationType, dequantize
import numpy as np

import _tiger_core as tiger
from download_models import MODELS, ROOT, check_file
from hardware_probe import MIB, memory, proc_fields, swap
from reference import errors
from thermal_guard import ThermalGuard, ThermalLimit

CEILING = 2_000_000_000
SEED = 35217


def snapshot():
    usage = resource.getrusage(resource.RUSAGE_SELF)
    rollup = proc_fields("/proc/self/smaps_rollup", {"Rss", "Pss", "Pss_Anon", "Pss_File", "Swap", "Anonymous"})
    return {
        "process": tiger.process_memory(), "host_memory_bytes": memory(), "system_swap_pages": swap(),
        "smaps_rollup_bytes": {key: 1024 * int(value.split()[0]) for key, value in rollup.items()},
        "minor_faults": usage.ru_minflt, "major_faults": usage.ru_majflt,
    }


def check_memory(bytes_needed):
    process = tiger.process_memory()
    available = memory()["MemAvailable"]
    if process["swap_bytes"] or process["rss_bytes"] + bytes_needed > CEILING or available < 512 * MIB + bytes_needed:
        raise MemoryError(f"Model-weight benchmark admission failed with RSS={process['rss_bytes']}, "
                          f"swap={process['swap_bytes']}, available={available}, needed={bytes_needed}")


def dense_rows(buffer, info, first, count):
    end = first + count
    width = info["row_bytes"]
    raw = buffer[first * width:end * width].reshape(count, width)
    return dequantize(raw, GGMLQuantizationType(info["type_code"]))


def measure(function, guard, label, samples):
    guard.check(label + "/first")
    before = snapshot()
    start = perf_counter_ns()
    function()
    first = perf_counter_ns() - start
    after_first = snapshot()
    elapsed = []
    for i in range(samples):
        guard.check(label + f"/warm_{i}")
        start = perf_counter_ns()
        function()
        elapsed.append(perf_counter_ns() - start)
    after = snapshot()
    return {
        "first_call_after_integrity_ns": first, "warm_samples_ns": elapsed,
        "warm_median_ns": statistics.median(elapsed),
        "warm_p95_ns": float(np.percentile(elapsed, 95)),
        "first_minor_faults": after_first["minor_faults"] - before["minor_faults"],
        "first_major_faults": after_first["major_faults"] - before["major_faults"],
        "total_minor_faults": after["minor_faults"] - before["minor_faults"],
        "total_major_faults": after["major_faults"] - before["major_faults"],
    }


def row_case(model, name, row, guard, samples):
    info = model.tensor_info(name)
    out = np.empty(info["dimensions"][0], np.float32)
    timing = measure(lambda: model.read_row(name, row, out), guard, name + "/row", samples)
    reference = dense_rows(model.tensor_bytes(name), info, row, 1)[0]
    np.testing.assert_array_equal(out, reference)
    return {"tensor": name, "type": info["type"], "dimensions": info["dimensions"],
            "row": row, "kernel": "scalar_row_decode", "max_absolute_error": 0.0,
            "max_normalized_error": 0.0, "checksum_fp64": float(np.sum(out, dtype=np.float64)), **timing}


def gemv_cases(model, name, first, count, kernels, guard, samples):
    info = model.tensor_info(name)
    rng = np.random.default_rng(SEED)
    x = rng.uniform(-1, 1, info["dimensions"][0]).astype(np.float32)
    out = np.empty(count, dtype=np.float32)
    packed = model.tensor_bytes(name)
    shape = info["dimensions"]
    reference = np.empty(count, np.float64)
    bound = np.empty(count, np.float64)
    for start in range(0, count, 32):
        stop = min(count, start + 32)
        weights = dense_rows(packed, info, first + start, stop - start)
        products = weights.astype(np.float64) * x
        reference[start:stop] = np.sum(products, axis=1, dtype=np.float64)
        bound[start:stop] = 1e-6 + 1e-5 * np.sum(np.abs(products), axis=1)
    results = []
    for kernel in kernels:
        timing = measure(lambda: model.gemv_rows(name, first, x, out, kernel), guard,
                         name + "/" + kernel, samples)
        results.append({"tensor": name, "type": info["type"], "dimensions": shape,
                        "first_row": first, "rows": count, "activation_seed": SEED, "kernel": kernel,
                        **errors(out, reference, bound), **timing,
                        "checksum_fp64": float(np.sum(out, dtype=np.float64))})
    return results


def mapping_count(path):
    with Path("/proc/self/maps").open() as stream:
        return sum(line.rstrip().endswith(" " + str(path.resolve())) for line in stream)


def paths_verified(guard=None):
    result = {}
    for name, entry in MODELS.items():
        path = ROOT / "models" / entry["filename"]
        if guard is not None:
            guard.check(name + "/hash_verification")
        if check_file(path, entry) != entry["sha256"]:
            raise RuntimeError(f"model hash verification failed for {name}")
        result[name] = path
    return result


def individual(name, path, guard, samples, record):
    guard.check(name + "/load")
    check_memory(path.stat().st_size + 16 * MIB)
    record["before"] = snapshot()
    start = perf_counter_ns()
    model = tiger.GGUFModel(str(path))
    try:
        record["constructor_ns"] = perf_counter_ns() - start
        record["load"] = model.memory()
        record["after_integrity"] = snapshot()
        record["config"] = model.config()
        record["cases"] = cases = []
        for tensor, row in (("token_embd.weight", 4242), ("output_norm.weight", 0),
                            ("blk.0.attn_k.bias", 0), ("output.weight", 4242)):
            cases.append(row_case(model, tensor, row, guard, samples))
        for tensor in ("blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.ffn_gate.weight"):
            count = model.tensor_info(tensor)["rows"]
            cases.extend(gemv_cases(model, tensor, 0, count, ("scalar", "avx2", "avx512"), guard, samples))
        cases.extend(gemv_cases(model, "output.weight", 4242, 64, ("scalar",), guard, samples))
        record["after_execution"] = snapshot()
    finally:
        del model
        gc.collect()
        record["after_release"] = snapshot()
        record["remaining_mapping_count"] = mapping_count(path)
    assert record["remaining_mapping_count"] == 0


def future_budget(files, models):
    overhead = {"scratch_bytes": 64 * MIB, "tokenizer_and_python_bytes": 128 * MIB,
                "safety_headroom_bytes": 192 * MIB}
    lookahead = 16
    files_bytes = sum(path.stat().st_size for path in files.values())
    per_model = {name: record["config"]["kv_bytes_per_token_fp16"] for name, record in models.items()}
    budgets = []
    for context in (1024, 2048, 4096):
        kv = {name: (context + lookahead) * value for name, value in per_model.items()}
        total = files_bytes + sum(kv.values()) + sum(overhead.values())
        budgets.append({"context_tokens": context, "kv_cache_bytes": kv,
                        "estimated_resident_bytes": total, "fits": total <= CEILING})
    return {"ceiling": CEILING, "fully_resident_model_bytes": files_bytes,
            "lookahead_tokens_per_model": lookahead, "kv_bytes_per_token_fp16": per_model,
            "allowances": overhead, "scenarios": budgets}


def simultaneous(files, guard):
    guard.check("simultaneous/admission")
    check_memory(sum(path.stat().st_size for path in files.values()) + 16 * MIB)
    result = {"before": snapshot(), "models": {}}
    models = {}
    for name, path in files.items():
        guard.check("simultaneous/load_" + name)
        models[name] = tiger.GGUFModel(str(path))
    # Integrity already reads every block. A brief bounded sample confirms
    # simultaneous access while both live, without issuing residency hints.
    checksum = {}
    for name, model in models.items():
        data = model.tensor_bytes("token_embd.weight")
        sample = data[:8 * MIB:4096]
        checksum[name] = int(np.sum(sample, dtype=np.uint64))
        del sample, data
        result["models"][name] = model.memory()
    del model
    result["bounded_page_sample"] = {"step_bytes": 4096, "range_bytes_per_model": 8 * MIB,
                                     "checksums": checksum}
    result["during"] = snapshot()
    models.clear()
    gc.collect()
    result["after_release"] = snapshot()
    result["remaining_mappings"] = {name: mapping_count(path) for name, path in files.items()}
    assert not any(result["remaining_mappings"].values())
    guard.check("simultaneous/after_release")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/benchmarks/gguf-model-loading/weights.json")
    args = parser.parse_args()
    if not 3 <= args.samples <= 15:
        parser.error("choose 3–15 warm samples per case")
    guard = ThermalGuard()
    report = {"before": snapshot(), "runtime": tiger.runtime_info(), "models": {}}
    try:
        files = paths_verified(guard)
        for name, path in files.items():
            print("Real weights:", name, flush=True)
            record = report["models"][name] = {"sha256": MODELS[name]["sha256"]}
            individual(name, path, guard, args.samples, record)
        report["future_budget"] = future_budget(files, report["models"])
        try:
            report["simultaneous"] = simultaneous(files, guard)
        except (MemoryError, ThermalLimit) as error:
            report["simultaneous"] = {"skipped": str(error)}
    except Exception as error:
        report["aborted"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        report["after"] = snapshot()
        report["thermal"] = guard.samples
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
