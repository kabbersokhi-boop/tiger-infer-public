"""Guarded exact prefill comparisons on a pinned Qwen2.5 GGUF."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import _tiger_core as tiger

from benchmark_speculative import environment
from download_models import MODELS, ROOT, check_file
from generate import load_model


def prompt_ids(length, offset=0):
    vocabulary = [9707, 11, 220, 99489, 16, 13, 198, 902, 1041, 1378, 825]
    return np.array([vocabulary[(i + offset) % len(vocabulary)] for i in range(length)], np.uint32)


def bitwise(actual, expected, description):
    a, b = actual.view(f"u{actual.itemsize}"), expected.view(f"u{expected.itemsize}")
    count = np.count_nonzero(a != b)
    if count:
        raise AssertionError(f"{description}: {count} different words")


def digest(array):
    return hashlib.sha256(memoryview(array).cast("B")).hexdigest()


def run_prefill(model, prompt, kernel, *, runtime=None, policy="serial", reuse=False, diagnose=False, guard_pause=86000):
    before = environment()
    s = tiger.Session(model, 1024, kernel, runtime=runtime, prefill_policy=policy, prefix_cache=reuse, guard_pause_millicelsius=guard_pause)
    vocab = model.config()["vocabulary"]
    out = np.empty(vocab, np.float32)
    result = {"policy": policy, "prefix_cache": reuse, "prompt_ids": prompt.tolist(),
              "backend": "paged" if runtime else "contiguous", "host_before": before}
    checks = []
    try:
        start = perf_counter()
        s.prefill(prompt, out)
        result["wall_prefill_ms"] = (perf_counter() - start) * 1000
        first = s.next_token()
        result["ttft_ms"] = (perf_counter() - start) * 1000
        result["prefill"] = s.metrics()
        result["prompt_tokens_s"] = 1000 * len(prompt) / result["wall_prefill_ms"]
        compute = result["wall_prefill_ms"] - result["prefill"]["cooldown_ms"]
        result["excluding_cooldown_ms"] = max(0, compute)
        result["excluding_cooldown_tokens_s"] = 1000 * len(prompt) / compute if compute > 0 else None
        result["first"] = first
        result["logits_sha256"] = digest(out)
        checks.append(out)
        if diagnose:
            words = model.config()["kv_bytes_per_token_fp16"] // 2
            cache = np.empty((len(prompt), words), np.uint16)
            for pos in range(len(prompt)):
                s.copy_committed_kv(pos, cache[pos])
            checks.append(cache)
            layers = model.config()["layers"]
            selected = np.array([0, layers // 2, layers - 1], np.uint32)
            states = np.empty((len(selected) + 1, s.trace_width), np.float32)
            following = np.empty(vocab, np.float32)
            s.trace(first, following, selected, states)
            second = s.next_token()
            continued = np.empty(vocab, np.float32)
            s.forward(second, continued)
            checks += [states, following, continued]
            result.update(greedy_ids=[first, second, s.next_token()], kv_words=cache.size,
                          trace_words=states.size, kv_sha256=digest(cache), trace_sha256=digest(states),
                          continuation_sha256=[digest(following), digest(continued)])
        result["status"] = "completed"
    except RuntimeError as error:
        result.update(status="aborted", error=str(error))
    finally:
        result["session"] = s.metrics()
        result["host_after"] = environment()
        if runtime:
            result["cache_live"] = runtime.cache_metrics()
        del s
        if runtime:
            result["cache_released"] = runtime.cache_metrics()
    return result, checks


def check_run(result, checks, reference):
    if result["status"] != "completed":
        raise RuntimeError(result["error"])
    if reference:
        for actual, expected, name in zip(checks, reference, (
                "full logits", "every committed FP16 word", "layer traces", "first continuation", "second continuation")):
            bitwise(actual, expected, name)
        result["exact"] = True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--kernel", choices=("avx2", "avx512"), required=True)
    p.add_argument("--page-size", type=int, choices=(8, 16, 32), default=16)
    p.add_argument("--length", type=int, nargs="+", required=True, choices=range(1, 100))
    p.add_argument("--repeats", type=int, choices=(1, 2, 3), default=1)
    p.add_argument("--validate", action="store_true")
    p.add_argument("--guard-pause", type=int, default=86000)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        p.error("choose a fresh artifact path")
    artifact = {"model": args.model, "kernel": args.kernel, "page_size": args.page_size,
                "worker_placement": tiger.runtime_info(), "host_before": environment(),
                "status": "started", "workloads": [], "guard_pause_millicelsius": args.guard_pause}

    def save():
        args.output.write_text(json.dumps(artifact, allow_nan=False, indent=2) + "\n")

    try:
        entry = MODELS[args.model]
        path = ROOT / "models" / entry["filename"]
        actual = check_file(path, entry)
        if actual != entry["sha256"]:
            raise ValueError("model hash mismatch")
        artifact["sha256"] = actual
        model, elapsed, load = load_model(args.model)
        artifact.update(load_seconds=elapsed, load_guard=load)
        runtime = tiger.CacheRuntime(model, args.page_size)
        for length in args.length:
            prompt = prompt_ids(length)
            workload = {"length": length, "greedy_ids": None, "runs": []}
            artifact["workloads"].append(workload)
            reference = []
            for repeat in range(args.repeats):
                strategies = [("contiguous_serial", None, "serial", False), ("paged_serial", runtime, "serial", False),
                              ("paged_batched", runtime, "batched", args.validate)]
                if args.validate:
                    strategies.append(("warm_prefix", runtime, "batched", True))
                    runtime.clear_prefix_cache()
                for label, cache, policy, reuse in strategies if repeat % 2 == 0 or args.validate else reversed(strategies):
                    record, checks = run_prefill(model, prompt, args.kernel, runtime=cache, policy=policy,
                                                 reuse=reuse, diagnose=args.validate, guard_pause=args.guard_pause)
                    record.update(label=label, repeat=repeat)
                    workload["runs"].append(record)
                    save()
                    check_run(record, checks, reference)
                    if not reference:
                        reference = checks
                    if args.validate:
                        if workload["greedy_ids"] is None:
                            workload["greedy_ids"] = record["greedy_ids"]
                        if workload["greedy_ids"] != record["greedy_ids"]:
                            raise AssertionError("greedy continuation diverged")
                    if label == "warm_prefix":
                        expected = ((length - 1) // args.page_size) * args.page_size
                        if record["prefill"]["reused_prompt_tokens"] != expected:
                            raise AssertionError("expected populated complete-page prefix was not reused")
                    if record["prefill"]["output_calls"] != 1:
                        raise AssertionError("prefill must evaluate exactly one vocabulary head")
        artifact["status"] = "completed"
    except (AssertionError, RuntimeError, ValueError, KeyboardInterrupt) as error:
        artifact.update(status="aborted", error=str(error) or type(error).__name__)
    finally:
        artifact["host_after"] = environment()
        save()
    print(artifact["status"], args.output)
    return artifact["status"] != "completed"


if __name__ == "__main__":
    raise SystemExit(main())
