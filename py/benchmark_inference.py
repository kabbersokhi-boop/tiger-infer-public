"""Guarded complete-head, generation, and paired-residency measurements."""
import argparse
import json
import statistics
from time import perf_counter

from gguf import dequantize
from independent_weights import Weights
import numpy as np

import _tiger_core as tiger
from benchmark_model_weights import snapshot
from download_models import MODELS, ROOT, check_file
from generate import ChatTokenizer, greedy, load_model


PROMPTS = {
    "factual": ("Explain gravity in simple terms. Use one sentence.", 35),
    "python": ("Write a Python function that returns whether a number is prime. Code only.", 58),
    "json": ('Return JSON only with the fields "city" set to "Paris" and "country" set to "France".', 32),
    "arithmetic": ("What is 17 + 28? Give only the number.", 12),
    "multilingual": ("日本語で春を一文で説明してください。", 34),
    "multi_turn": ([
        {"role": "user", "content": "Remember that my dog is named Luna."},
        {"role": "assistant", "content": "Your dog is named Luna."},
        {"role": "user", "content": "What is my dog's name? Give just the name."},
    ], 14),
}

BRIEF_PROMPTS = {
    "factual": ("Why do apples fall? One sentence.", 26),
    "python": ("Python expression only: is n even?", 12),
    "json": ('Return only JSON with "x" set to 1.', 18),
    "arithmetic": ("9 + 8? Number only.", 8),
    "multilingual": ("日本語で挨拶してください。", 20),
    "multi_turn": ([
        {"role": "user", "content": "My dog is Luna."},
        {"role": "assistant", "content": "OK."},
        {"role": "user", "content": "Dog's name?"},
    ], 8),
}


def messages(prompt):
    return prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]


def verified_model_path(name, guard):
    info = MODELS[name]
    path = ROOT / "models" / info["filename"]
    guard.check()
    if check_file(path, info) != info["sha256"]:
        raise ValueError("official model hash mismatch")
    guard.check()
    return path


def head_cases(name, evidence, guard):
    path = verified_model_path(name, guard)
    reader = Weights(path)
    head, kind = reader.tensor("output.weight")
    rows = head.shape[0]
    block_elements, block_bytes = {"Q8_0": (32, 34), "Q6_K": (256, 210)}[kind.name]
    n = head.shape[1] // block_bytes * block_elements
    seed = 3173
    x = np.random.default_rng(seed).uniform(-1, 1, n).astype(np.float32)
    expected, bound, out = np.empty(rows), np.empty(rows), np.empty(rows, np.float32)
    for start in range(0, rows, 128):
        guard.check(False)
        stop = min(start + 128, rows)
        weights = dequantize(head[start:stop], kind)
        products = weights.astype(np.float64) * x
        expected[start:stop] = products.sum(axis=1)
        bound[start:stop] = 1e-6 + 1e-5 * np.abs(products).sum(axis=1)
    del head, reader
    guard.check()
    live = tiger.GGUFModel(str(path))
    native = live.tensor_info("output.weight")
    assert native["rows"] == rows and native["dimensions"][0] == n
    evidence["head"] = {"type": native["type"], "rows": rows, "columns": n, "seed": seed,
                        "weight_bytes": native["bytes"], "kernels": {}}
    for kernel in ("scalar", "avx2", "avx512", "avx512", "avx2", "avx2", "avx512"):
        guard.check()
        tile = 2048 if kernel == "scalar" else 16384
        elapsed = 0.0
        start_wall = perf_counter()
        for start in range(0, rows, tile):
            start_time = perf_counter()
            live.gemv_rows("output.weight", start, x, out[start:start+tile], kernel)
            elapsed += perf_counter() - start_time
            guard.check(False)
        guard.check()
        error = np.abs(expected - out)
        maximum = float(np.max(error / bound))
        assert maximum <= 1, (kernel, maximum)
        record = evidence["head"]["kernels"].setdefault(kernel, [])
        record.append({"compute_ms": elapsed * 1000, "wall_ms": (perf_counter()-start_wall)*1000,
                       "max_absolute_error": float(error.max()), "bound_fraction": maximum,
                       "checksum": float(out.sum(dtype=np.float64))})
    del live


def summarize(run):
    step = run["decode_steps"]
    ttft = run["time_to_first_token_seconds"]
    p = run["prefill"]
    total = sum(r["wall_seconds"] for r in step)
    cool = sum(r["cooldown_seconds"] for r in step)
    return {"ttft_wall_seconds": ttft, "prefill_wall_tps": len(run["prompt_ids"]) / ttft,
            "prefill_excluding_cooldown_tps": len(run["prompt_ids"]) / max(1e-9, ttft-p["cooldown_ms"]/1000),
            "decode_wall_tps": len(step)/total if total else None,
            "decode_excluding_cooldown_tps": len(step)/max(1e-9, total-cool) if total else None,
            "decode_median_ms": statistics.median(s["wall_seconds"]*1000 for s in step) if step else None,
            "decode_p95_ms": float(np.percentile([s["wall_seconds"]*1000 for s in step], 95)) if step else None,
            "head_median_ms": statistics.median(s["output_head_ms"] for s in step) if step else None}


def benchmark(name, evidence, guard, short=False):
    tokenizer = ChatTokenizer(name)
    prompt = (np.array([151644, 872, 198, 9707, 151645, 198, 151644, 77091, 198], np.uint32)
              if short else tokenizer.encode(messages("Explain gravity in simple terms.")))
    model, seconds, loading = load_model(name)
    evidence.update(load_seconds=seconds, mapping=model.mapped_stats(), loading_guard=loading, runs=[])
    tokenizer.verify_mask(model)
    expected = None
    for kernel in ("avx2", "avx512", "avx512", "avx2", "avx2", "avx512"):
        guard.check()
        result = greedy(model, tokenizer, prompt, 6, 1024, kernel)
        evidence["runs"].append(result)
        if result["stop"] == "aborted":
            raise RuntimeError(result["error"])
        result["summary"] = summarize(result)
        if expected is None:
            expected = result["generated_ids"]
        assert result["generated_ids"] == expected


def suite(name, evidence, guard, short=False, only=None):
    guard.check()
    model, seconds, loading = load_model(name)
    tokenizer = ChatTokenizer(name)
    guard.check()
    evidence.update(load_seconds=seconds, loading_guard=loading, mapping=model.mapped_stats(), examples={})
    tokenizer.verify_mask(model)
    for label, (example, limit) in (BRIEF_PROMPTS if short else PROMPTS).items():
        if only is not None and label != only:
            continue
        guard.check()
        chat = messages(example)
        if short:
            chat = [{"role": "system", "content": "Brief replies."}] + chat
        run = greedy(model, tokenizer, tokenizer.encode(chat), limit, 1024, "auto")
        evidence["examples"][label] = run | {"messages": chat}
        print(label, run["stop"], repr(run["text"]), flush=True)
        if run["stop"] == "aborted":
            raise RuntimeError(run["error"])


def paired(evidence, guard):
    evidence["before_load"] = snapshot()
    tokenizer = ChatTokenizer("draft")
    models = [load_model(name)[0] for name in MODELS]
    sessions = [tiger.Session(model, 1024) for model in models]
    prompt = tokenizer.encode(messages("What is 2 + 2?"))
    evidence["active"] = []
    for model, session in zip(models, sessions):
        guard.check()
        tokenizer.verify_mask(model)
        out = np.empty(model.config()["vocabulary"], np.float32)
        session.forward(int(prompt[0]), out)
        evidence["active"].append({"winner": session.next_token(), "model": model.mapped_stats(),
                                   "session": session.metrics(), "process": snapshot()})
    del session, model, sessions, models
    evidence["after_release"] = snapshot()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--example", choices=PROMPTS, help="run one prompt from the generation suite")
    parser.add_argument("--short", action="store_true", help="use a shorter workload for thermal recovery")
    parser.add_argument("--mode", required=True, choices=("head", "benchmark", "suite", "paired"))
    args = parser.parse_args()
    if args.mode != "paired" and args.model is None:
        parser.error("--model is required")
    if args.short and args.mode not in {"benchmark", "suite"}:
        parser.error("--short requires benchmark or suite mode")
    if args.example and args.mode != "suite":
        parser.error("--example requires suite mode")
    name = args.model or "paired"
    folder = "generation" if args.mode == "suite" else "benchmarks"
    suffix = ("-short" if args.short else "") + (f"-{args.example}" if args.example else "")
    stem = "paired-residency" if args.mode == "paired" else f"{name}-{args.mode}{suffix}"
    dest = ROOT / f"reports/{folder}/transformer-inference/{stem}.json"
    evidence = {"model": name, "mode": args.mode, "before": snapshot(), "workers": tiger.runtime_info(),
                "hardware": tiger.hardware(), "page_cache": "unknown, already used model files"}
    guard = tiger.WorkGuard()
    try:
        if args.mode == "paired":
            paired(evidence, guard)
        else:
            if args.mode == "benchmark":
                benchmark(name, evidence, guard, args.short)
            elif args.mode == "suite":
                suite(name, evidence, guard, args.short, args.example)
            else:
                head_cases(name, evidence, guard)
    except Exception as error:
        evidence["aborted"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        evidence["after"] = snapshot()
        evidence["guard"] = guard.metrics()
        dest.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n")
        print(dest.relative_to(ROOT), flush=True)


if __name__ == "__main__":
    main()
