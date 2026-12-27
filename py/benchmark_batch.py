"""Guarded timing of equivalent serial and layer-major full-logit workloads."""
import argparse
import json
from time import perf_counter

import numpy as np
import _tiger_core as tiger

from benchmark_model_weights import snapshot
from download_models import MODELS, ROOT, check_file
from generate import load_model
from hardware_probe import sensors
from validate_inference import metrics


IDS = (151644, 872, 198, 9707, 151645, 198, 151644, 77091, 198, 220, 99489)
POLICIES = ("avx2", "avx512")
SIZES = (1, 2, 4, 8)


def memory_delta(before, after):
    return {k: after["system_swap_pages"][k] - v for k, v in before["system_swap_pages"].items()}


def delta(before, after):
    return {name: after[name] - before.get(name, 0) for name in
            ("cooldown_ms", "attention_ms", "ffn_ms", "output_ms", "evaluated_tokens",
             "output_calls", "thermal_pauses", "paced_waits") if name in after}


def timed(session, perform, cpus, sample):
    before = session.metrics()
    sample["starting_sensors"] = sensors(cpus)
    start = perf_counter()
    try:
        return perform()
    finally:
        elapsed = (perf_counter() - start) * 1000
        after = session.metrics()
        change = delta(before, after)
        sample.update(wall_ms=elapsed, excluding_cooldown_ms=elapsed-change["cooldown_ms"],
                      native_delta=change, session=after, ending_sensors=sensors(cpus))


def tokens(count, offset=0):
    return np.asarray([IDS[(i + offset) % len(IDS)] for i in range(count)], np.uint32)


def run_model(args, result, guard):
    entry = MODELS[args.model]
    path = ROOT / "models" / entry["filename"]
    guard.check()
    if check_file(path, entry) != entry["sha256"]:
        raise ValueError("official GGUF hash mismatch")
    model, seconds, loading = load_model(args.model)
    # Counts come from the previously matched native/independent inventories.
    inventory = json.loads((ROOT / f"reports/inventories/{args.model}.json").read_text())["tensors"]
    tensors = {name: t["bytes"] for name, t in inventory.items()
               if len(t["dimensions"]) == 2 and name != "token_embd.weight"}
    result.update(model_sha256=entry["sha256"], load_seconds=seconds, load_guard=loading,
                  mapping=model.mapped_stats(), workloads=[])
    v = model.config()["vocabulary"]
    mask = np.frombuffer(model.token_mask(), np.uint8).astype(bool)
    cpus = result["workers"]["worker_cpus"]
    widths = args.prefix if args.prefix else ([4] if args.mode == "baseline" else [4, 24])
    for kernel in args.policy:
        for length in widths:
            for count in ((1,) if args.mode == "baseline" else args.batch):
                row = {"policy": kernel, "prefix": tokens(length).tolist(),
                       "ids": tokens(count, length).tolist(), "batch": count, "pairs": []}
                result["workloads"].append(row)
                row["logical_matrix_bytes_per_token"] = sum(tensors.values())
                row["logical_serial_packed_matrix_traffic"] = count * sum(tensors.values())
                row["logical_batch_packed_matrix_traffic"] = ((count + 2) // 3 if kernel == "avx2" else 1) * sum(tensors.values())
                session = tiger.Session(model, 1024, kernel)
                prefix, candidates = tokens(length), tokens(count, length)
                context = np.empty(v, np.float32)
                serial, batch = np.empty((count, v), np.float32), np.empty((count, v), np.float32)
                session.prefill(prefix, context)
                for repeat in range(args.repeats):
                    pair = {}
                    row["pairs"].append(pair)
                    sequence = ("serial",) if args.mode == "baseline" else (
                        ("serial", "batch") if repeat % 2 == 0 else ("batch", "serial"))
                    for method in sequence:
                        guard.check()
                        if session.metrics()["length"] != length:
                            session.truncate(length - 1)
                            session.forward(int(prefix[-1]), context)
                        sample = pair[method] = {}
                        try:
                            if method == "serial":
                                def forward():
                                    for token, out in zip(candidates, serial):
                                        session.forward(int(token), out)
                                timed(session, forward, cpus, sample)
                            else:
                                handle = timed(session, lambda: session.stage_batch(candidates, batch), cpus, sample)
                                session.rollback(handle)
                        except Exception as error:
                            sample["error"] = str(error)
                            raise
                    if args.mode == "compare":
                        pair["logit_errors"] = metrics(batch[:, mask].ravel(), serial[:, mask].ravel())
                        pair["wall_speedup"] = pair["serial"]["wall_ms"] / pair["batch"]["wall_ms"]
                        pair["excluding_cooldown_speedup"] = (
                            pair["serial"]["excluding_cooldown_ms"] / pair["batch"]["excluding_cooldown_ms"])
                    result["current_peak_rss"] = tiger.process_memory()["peak_rss_bytes"]
                del session


def kernels(args, result, guard):
    entry = MODELS[args.model]
    path = ROOT / "models" / entry["filename"]
    guard.check()
    if check_file(path, entry) != entry["sha256"]:
        raise ValueError("official GGUF hash mismatch")
    model = tiger.GGUFModel(str(path))
    result.update(model_sha256=entry["sha256"], mapping=model.memory(), workloads=[])
    cpus = result["workers"]["worker_cpus"]
    rng = np.random.default_rng(4337)
    for name in ("blk.0.ffn_gate.weight", "output.weight"):
        info = model.tensor_info(name)
        rows = min(4096, info["rows"])
        cols = info["dimensions"][0]
        inputs = rng.uniform(-1, 1, (8, cols)).astype(np.float32)
        y = np.empty((8, rows), np.float32)
        z = np.empty_like(y)
        for k in args.batch:
            for policy in args.policy:
                workload = {"tensor": name, "type": info["type"], "rows": rows,
                            "columns": cols, "batch": k, "policy": policy,
                            "packed_bytes_once": rows * info["row_bytes"], "pairs": []}
                result["workloads"].append(workload)
                for repeat in range(args.repeats):
                    pair = {}
                    workload["pairs"].append(pair)
                    for method in (("serial", "batch") if repeat % 2 == 0 else ("batch", "serial")):
                        guard.check()
                        t0 = guard.metrics()["cooldown_ms"]
                        before = sensors(cpus)
                        begin = perf_counter()
                        if method == "serial":
                            for i in range(k):
                                model.gemv_rows(name, 0, inputs[i], y[i], policy)
                        else:
                            model.batch_rows(name, 0, inputs[:k], z[:k], policy)
                        elapsed = 1000*(perf_counter()-begin)
                        pair[method] = {"wall_ms": elapsed,
                                        "excluding_cooldown_ms": elapsed-(guard.metrics()["cooldown_ms"]-t0),
                                        "start_sensors": before, "end_sensors": sensors(cpus)}
                        guard.check(False)
                    pair["speedup"] = pair["serial"]["wall_ms"] / pair["batch"]["wall_ms"]
                    pair["error"] = metrics(z[:k].ravel(), y[:k].ravel())


def paired(result, guard):
    result["active"] = []
    from generate import ChatTokenizer
    tok = ChatTokenizer("draft")
    models, sessions, outs, handles = [], [], [], []
    for name in MODELS:
        guard.check()
        model, _, _ = load_model(name)
        tok.verify_mask(model)
        models.append(model)
        sessions.append(tiger.Session(model, 1024))
        outs.append(np.empty((8, model.config()["vocabulary"]), np.float32))
    for model, s, out in zip(models, sessions, outs):
        handles.append(s.stage_batch(tokens(8), out))
        result["active"].append({"mapping": model.mapped_stats(), "session": s.metrics(),
                                 "memory": snapshot()})
    result["both_staged"] = snapshot()
    for s, handle in zip(sessions, handles):
        assert s.metrics()["length"] == 0 and s.metrics()["staged_tokens"] == 8
        s.rollback(handle)
    del s, model, models, sessions, outs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("baseline", "compare", "kernels", "paired"), required=True)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--prefix", type=int, nargs="+")
    parser.add_argument("--batch", type=int, nargs="+", default=SIZES)
    parser.add_argument("--policy", choices=POLICIES, nargs="+", default=POLICIES)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    if (not args.model and args.mode != "paired") or not 1 <= args.repeats <= 5:
        parser.error("select a model and 1–5 repetitions")
    if any(not 1 <= k <= 8 for k in args.batch) or any(not 1 <= p <= 1016 for p in args.prefix or []):
        parser.error("invalid batch or prefix length")
    if args.tag and not args.tag.replace("-", "").isalnum():
        parser.error("tag must contain only letters, digits or hyphens")
    name = "-".join(x for x in (args.model, args.mode, args.tag) if x)
    path = ROOT / f"reports/benchmarks/batched-verification/{name}.json"
    result = {"mode": args.mode, "model": args.model, "workers": tiger.runtime_info(),
              "hardware": tiger.hardware(), "before": snapshot(), "page_cache": "unknown, reused files"}
    guard = tiger.WorkGuard()
    try:
        if args.mode == "kernels":
            kernels(args, result, guard)
        elif args.mode == "paired":
            paired(result, guard)
        else:
            run_model(args, result, guard)
    except Exception as error:
        result["aborted"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        result["guard"] = guard.metrics()
        result["after"] = snapshot()
        result["system_swap_delta_pages"] = memory_delta(result["before"], result["after"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(path.relative_to(ROOT), flush=True)


if __name__ == "__main__":
    main()
