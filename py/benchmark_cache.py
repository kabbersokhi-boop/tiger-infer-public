"""Measure real persistent-prefix reuse and bounded native allocator workloads."""
import argparse
import json
from pathlib import Path
import subprocess

import _tiger_core as tiger

from benchmark_prefill import check_run, prompt_ids, run_prefill
from benchmark_speculative import environment
from download_models import MODELS, ROOT, check_file
from generate import load_model


def allocator(data, settings, save):
    native = ROOT / "build/release/tiger_kv_allocator_bench"
    for size in (0, 8, 16, 32):
        proc = subprocess.run([str(native), settings.model, str(size)], capture_output=True, text=True)
        if proc.returncode:
            data["runs"].append({"page_size": size, "status": "aborted", "partial_stdout": proc.stdout,
                                 "error": proc.stderr.strip()})
            raise RuntimeError(proc.stderr.strip())
        data["runs"].append(json.loads(proc.stdout) | {"page_size": size, "status": "completed"})
        save()


def persistent(data, settings, save):
    spec = MODELS[settings.model]
    actual = check_file(ROOT / "models" / spec["filename"], spec)
    if actual != spec["sha256"]:
        raise ValueError("model hash mismatch")
    data["sha256"] = actual
    model, elapsed, guard = load_model(settings.model)
    data.update(load_seconds=elapsed, load_guard=guard)
    page = settings.page_size
    runtime = tiger.CacheRuntime(model, page, prefix_entries=1)
    length = page + 3
    prompt = prompt_ids(length)
    variant = prompt.copy()
    variant[-1] = prompt_ids(1, 2)[0]
    if variant[-1] == prompt[-1]:
        variant[-1] = prompt_ids(1, 3)[0]
    other = prompt_ids(length, 5)

    def call(label, tokens, enabled, expected, reference=None):
        result, checks = run_prefill(model, tokens, settings.kernel, runtime=runtime, policy="batched",
                                     reuse=enabled, guard_pause=settings.guard_pause)
        result["label"] = label
        data["runs"].append(result)
        save()
        check_run(result, checks, [] if reference is None else reference)
        if expected != result["prefill"]["reused_prompt_tokens"]:
            raise AssertionError(f"{label}: expected {expected} reused prompt tokens")
        return result, checks

    # Reserve the same pool and perform the same last head on every request.
    # Additional uncached calls after hits limit systematic prefill order bias.
    uncached, original = call("uncached", prompt, False, 0)
    cold, _ = call("populate", prompt, True, 0, original)
    warm, _ = call("identical_prompt", prompt, True, page, original)
    post, again = call("uncached_after_hit", prompt, False, 0, original)
    suffix, changed = call("different_suffix", variant, True, page)
    suffix_base, _ = call("different_suffix_uncached", variant, False, 0, changed)
    mismatch_base, mismatch = call("mismatch_uncached", other, False, 0)
    miss, _ = call("mismatch_and_evict", other, True, 0, mismatch)
    evicted, _ = call("evicted_prompt", prompt, True, 0, again)
    if miss["cache_released"]["evicted_entries"] < 1:
        raise AssertionError("expected LRU eviction")
    data["pairs"] = []
    for a, b in ((uncached, cold), (post, warm), (suffix_base, suffix), (mismatch_base, miss), (uncached, evicted)):
        if a["logits_sha256"] != b["logits_sha256"]:
            raise AssertionError("paired logits digest mismatch")
        data["pairs"].append({"baseline": a["label"], "trial": b["label"], "exact": True,
                              "prefill_speedup": a["wall_prefill_ms"] / b["wall_prefill_ms"],
                              "ttft_speedup": a["ttft_ms"] / b["ttft_ms"]})
    runtime.clear_prefix_cache()
    data["after_clear"] = runtime.cache_metrics()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("allocator", "prefix"), required=True)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--kernel", choices=("avx2", "avx512"), default="avx2")
    p.add_argument("--page-size", type=int, choices=(8, 16, 32), default=16)
    p.add_argument("--guard-pause", type=int, default=86000)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    if a.output.exists():
        p.error("choose a fresh artifact path")
    data = {"mode": a.mode, "model": a.model, "kernel": a.kernel, "worker_placement": tiger.runtime_info(),
            "status": "started", "host_before": environment(), "runs": [], "guard_pause_millicelsius": a.guard_pause}

    def save():
        a.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")

    try:
        (allocator if a.mode == "allocator" else persistent)(data, a, save)
        data["status"] = "completed"
    except (AssertionError, RuntimeError, ValueError, KeyboardInterrupt) as error:
        data.update(status="aborted", error=str(error) or type(error).__name__)
    finally:
        data["host_after"] = environment()
        save()
    print(data["status"], a.output)
    return data["status"] != "completed"


if __name__ == "__main__":
    raise SystemExit(main())
