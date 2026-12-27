"""Fit a hypothetical speculation cost model to completed batch-verification measurements."""
import json
import math
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[1] / "reports/benchmarks/batched-verification"
FIELDS = ("excluding_cooldown_ms", "wall_ms")
RATES = (0.25, 0.5, 0.75, 0.9, 0.95, 1.0)


def baseline(model, policy, field, source):
    data = json.loads((ROOT / f"{model}-{source}.json").read_text())
    observations = [pair["serial"][field] for row in data["workloads"] if row["policy"] == policy and row["batch"] == 1
                    for pair in row["pairs"] if "serial" in pair and "error" not in pair["serial"]]
    return median(observations)


def estimate(target, field, source):
    results = []
    for case in target["workloads"]:
        k, policy = case["batch"], case["policy"]
        outcomes = [pair["batch"][field] for pair in case["pairs"] if "error" not in pair.get("batch", {})
                    and field in pair.get("batch", {}) and "wall_speedup" in pair]
        if not outcomes:
            continue
        d = baseline("draft", policy, field, source)
        t = baseline("target", policy, field, source)
        v = median(outcomes)
        for label, reconciliation in (("cost_already_amortized", 0.0), ("one_target_and_one_draft_step", t+d)):
            cost = k * d + v + reconciliation
            ratio = cost / t
            results.append({"policy": policy, "batch": k, "target_batch_ms": v,
                            "target_single_ms": t, "draft_single_ms": d, "pairs": len(outcomes),
                            "reconciliation_model": label, "round_ms": cost,
                            "break_even_mean_tokens_strictly_above": ratio,
                            "smallest_profitable_integer": math.floor(ratio)+1,
                            "max_emitted_tokens": k+1,
                            "hypothetical": [{"conditional_acceptance": p,
                                              "mean_emitted": sum(p**i for i in range(k+1)),
                                              "target_time_over_round_cost": t*sum(p**i for i in range(k+1)) / cost}
                                             for p in RATES]})
    return results


if __name__ == "__main__":
    target = json.loads((ROOT / "target-compare-short.json").read_text())
    data = {"model": "hypothetical independent equal conditional acceptance; one emitted correction or bonus",
            "inputs": ["draft-baseline.json", "target-baseline.json",
                       "draft-compare-short.json", "target-compare-short.json"],
            "scenarios": {field: estimate(target, field, "baseline") for field in FIELDS},
            "contemporaneous_k1_sensitivity": {
                field: estimate(target, field, "compare-short") for field in FIELDS
            }}
    (ROOT / "speculation-estimate.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
