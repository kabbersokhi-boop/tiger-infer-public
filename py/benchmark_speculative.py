"""Measure complete native decoding loops with guarded, matched workloads."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import _tiger_core as tiger

from download_models import MODELS, ROOT
from generate import ChatTokenizer, decode, load_model
from hardware_probe import swap


def user(text):
    return [{"role": "user", "content": text}]


CORPUS = {
    "factual": user("Why is the sky blue? Answer in one short sentence."),
    "code": user("Write Python code that adds two numbers."),
    "json": user('Return a JSON object with keys "name" and "age" for Ada, age 12.'),
    "chat": [{"role": "user", "content": "My name is Ada."},
             {"role": "assistant", "content": "Hello, Ada."},
             {"role": "user", "content": "Say my name."}],
    "repeat": user("Continue the sequence exactly: one two one two one two"),
    "unpredictable": user("Invent a short title containing a beetle, an elevator, and a thunderstorm."),
}

HELD_OUT = {
    "arithmetic": user("What is 2 + 2? Answer with only the number."),
    "unicode": user("Réponds en français : nomme deux couleurs."),
}

MODES = {
    "serial": ("serial", "eager", "serial"),
    "strict": ("speculative", "eager", "serial"),
    "eager": ("speculative", "eager", "batched"),
    "delayed": ("speculative", "delayed", "batched"),
    "adaptive": ("adaptive", "delayed", "batched"),
    "lookup": ("lookup", "eager", "batched"),
}


def environment():
    with Path("/proc/meminfo").open() as f:
        available = next(int(s.split()[1]) * 1024 for s in f if s.startswith("MemAvailable:"))
    sensors = []
    for path in Path("/sys/class/thermal").glob("thermal_zone*"):
        if (path / "type").read_text().strip() in {"x86_pkg_temp", "TCPU"}:
            sensors.append(int((path / "temp").read_text()))
    return {"package_millicelsius": max(sensors, default=None), "available_bytes": available,
            "memory": tiger.process_memory(), "swap": swap()}


def emit_metrics(record):
    metrics = record["metrics"]
    if not metrics or not record["generated_ids"]:
        return
    amortized = [r["wall_ms"] / len(r["emitted_ids"]) for r in record["rounds"] if r["emitted_ids"]]
    per_token = [time for r, time in zip((r for r in record["rounds"] if r["emitted_ids"]), amortized)
                 for _ in r["emitted_ids"]]
    group_counts = len(amortized)
    record["latency"] = {
        "mean_emitted_per_completed_round": len(per_token) / group_counts,
        "median_amortized_wall_ms_per_token": median(per_token),
        "p95_amortized_wall_ms_per_token": float(np.quantile(per_token, .95)) if group_counts >= 20 else None,
    }
    record["stage_totals_ms"] = {
        key: sum(r.get(key, 0.) for r in record["rounds"])
        for key in ("proposal_ms", "draft_sync_ms", "verification_ms", "reconciliation_ms", "target_only_ms", "cooldown_ms")
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prompt", choices=tuple(CORPUS | HELD_OUT), required=True)
    p.add_argument("--raw", action="store_true", help="encode the last user message without the chat template")
    p.add_argument("--modes", nargs="+", choices=MODES, default=["serial", "eager", "delayed", "adaptive"])
    p.add_argument("--kernel", choices=("avx2", "avx512"), default="avx2")
    p.add_argument("--repeats", type=int, choices=range(1, 4), default=1)
    p.add_argument("--limit", type=int, choices=range(1, 33), default=4)
    p.add_argument("--k", type=int, choices=range(1, 9), default=2)
    p.add_argument("--temperature", type=float, default=0.)
    p.add_argument("--seed", type=int, default=78343)
    p.add_argument("--context", type=int, default=1024)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    if a.output.exists():
        p.error("choose a fresh output path to preserve prior results")
    messages = (CORPUS | HELD_OUT)[a.prompt]
    artifact = {"prompt": a.prompt, "held_out": a.prompt in HELD_OUT, "messages": messages,
                "settings": vars(a) | {"output": str(a.output)}, "hardware": tiger.hardware(),
                "workers": tiger.runtime_info(), "host_before": environment(),
                "model_hashes": {name: entry["sha256"] for name, entry in MODELS.items()},
                "loads": {}, "runs": [], "verdict": "started"}

    def save():
        a.output.write_text(json.dumps(artifact, indent=2, ensure_ascii=False, allow_nan=False) + "\n")

    try:
        tok = ChatTokenizer("target")
        prompt = (np.asarray(tok.tokenizer.encode(messages[-1]["content"], add_special_tokens=False).ids, np.uint32)
                  if a.raw else tok.encode(messages))
        artifact["prompt_ids"] = prompt.tolist()
        target, elapsed, guard = load_model("target")
        tok.verify_mask(target)
        artifact["loads"]["target"] = {"seconds": elapsed, "guard": guard, "mapping": target.mapped_stats()}
        draft = None
        if any(MODES[mode][0] in {"speculative", "adaptive"} for mode in a.modes):
            draft, elapsed, guard = load_model("draft")
            tok.verify_mask(draft)
            artifact["loads"]["draft"] = {"seconds": elapsed, "guard": guard, "mapping": draft.mapped_stats()}
        save()
        for rep in range(a.repeats):
            group = {}
            for name in a.modes if rep % 2 == 0 else reversed(a.modes):
                mode, schedule, verify = MODES[name]
                tick = perf_counter()
                before = environment()
                record = decode(target, tok, prompt, limit=a.limit, capacity=a.context, kernel=a.kernel,
                                mode=mode, schedule=schedule, verify=verify, k=a.k,
                                draft=draft if mode in {"speculative", "adaptive"} else None,
                                temperature=a.temperature, seed=a.seed)
                record.update(label=name, repetition=rep, host_before=before, host_after=environment(),
                              entire_request_seconds=perf_counter() - tick)
                emit_metrics(record)
                group[name] = record
                artifact["runs"].append(record)
                save()
                if record["stop"] == "aborted":
                    raise RuntimeError(record["error"])
            if "serial" in group and not a.temperature:
                base = group["serial"]
                for name, run in group.items():
                    if run["generated_ids"] != base["generated_ids"]:
                        x, y = run["generated_ids"], base["generated_ids"]
                        divergence = next((i for i, (c, d) in enumerate(zip(x, y)) if c != d), min(len(x), len(y)))
                        run["first_divergent_position"] = divergence
                        raise RuntimeError(f"{name} diverged at generated position {divergence}")
                    run["exact_greedy_match"] = True
                    m = run["metrics"]
                    run["serial_speedup"] = {
                        field: m[field] / base["metrics"][field] for field in
                        ("wall_tokens_s", "excluding_cooldown_tokens_s") if base["metrics"][field] > 0
                    }
        artifact["verdict"] = "completed"
    except (RuntimeError, ValueError, KeyboardInterrupt) as error:
        artifact.update(verdict="aborted", error=str(error) or type(error).__name__)
    finally:
        artifact["host_after"] = environment()
        save()
    print(f'{artifact["verdict"]}: {a.output}')
    return artifact["verdict"] != "completed"


if __name__ == "__main__":
    raise SystemExit(main())
