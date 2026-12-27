"""Build the recorded workbench view from immutable accepted artifacts."""
import hashlib
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
SPEC = ("cb472a108df80b4ffd30abbb84809c8066f883c2", "reports/benchmarks/paged-cache/paired-speculation-final.json")
HISTORICAL = ("a6b9ea392fa39569c5403c3d0ad281f091d59b31", "reports/benchmarks/streaming-http/http-target-retry.json")
MANIFEST = json.loads((ROOT / "reports/EVIDENCE_MANIFEST.json").read_text())["artifacts"]
NEGATIVE = ("0f4f1c69a826644b3cf83f181bd0b1c17731613a", "reports/benchmarks/speculative-decoding/avx2-code-k2-pairs.json")


def external_evidence():
    trials = []
    for engine in ("llama", "tiger-avx2", "tiger-avx512"):
        path = ROOT / "reports/benchmarks/cpu-comparison" / f"{engine}-draft.json"
        if not path.exists():
            return None
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != MANIFEST[str(path.relative_to(ROOT))]["sha256"]:
            raise ValueError(f"checksum mismatch for {path.name}")
        record = json.loads(raw)
        if record["status"] != "completed" or record["model"] != "draft":
            return None
        m = record["metrics"]
        assert m["context"] == 1024 and len(m["decode_steps_ms"]) == 3
        trials.append({"engine":engine, "prefill_ms":m["prefill_ms"], "request_ms":m["request_ms"],
                       "decode_tokens_s":3000 / sum(m["decode_steps_ms"]), "emitted_ids":m["emitted_ids"],
                       "sampled_peak_millicelsius":max(s["package_millicelsius"] for s in record["samples"]),
                       "source":{"sha256":hashlib.sha256(raw).hexdigest(), "command":record["command"]}})
    baseline = json.loads((ROOT / "reports/benchmarks/cpu-comparison/llama-draft.json").read_bytes())
    return {"llama_commit":baseline["llama_commit"], "model_sha256":baseline["expected_sha256"],
            "identical_ids":all(t["emitted_ids"] == trials[0]["emitted_ids"] for t in trials), "trials":trials}


def accepted(ref):
    commit, path = ref
    raw = (ROOT / path).read_bytes()
    entry = MANIFEST[path]
    if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
        raise ValueError(f"checksum mismatch for {path}")
    return {"commit": commit, "path": path, **entry}, json.loads(raw)


def evidence():
    source, spec = accepted(SPEC)
    paired = spec["paged"]
    if [token for row in paired["records"] for token in row["emitted_ids"]] != spec["ids"]:
        raise ValueError("recorded output differs from emitted IDs")
    historical, http_record = accepted(HISTORICAL)
    trials = http_record["jobs"][1]["events"][-1]["data"]["trials"]
    negative, timings = accepted(NEGATIVE)
    ratios = [r["serial_speedup"] for r in timings["runs"] if r["label"] == "delayed"]
    return {
        "speculation": {"source": source, "isa": "AVX2", "prompt_ids": [9707, 11], "k": 2,
                        "draft_model": "Qwen2.5-0.5B-Instruct Q4_0",
                        "target_model": "Qwen2.5-1.5B-Instruct Q4_0",
                        "rounds": paired["records"], "metrics": paired["metrics"], "process": paired["process"]},
        "prefix": {"source": historical, "trials": [
            {"label": t["label"], "token_ids": t["token_ids"], "metrics": {
                key: t["metrics"][key] for key in ("native", "prompt_tokens", "trial_first_token_ms")}} for t in trials]},
        "negative": {"source": negative, "pairs": len(ratios),
                     "median_wall_ratio": median(r["wall_tokens_s"] for r in ratios),
                     "median_excluding_waits_ratio": median(r["excluding_cooldown_tokens_s"] for r in ratios)},
        "external":external_evidence(),
    }


if __name__ == "__main__":
    output = ROOT / "py/workbench/recorded-evidence.json"
    output.write_text(json.dumps(evidence(), indent=2, allow_nan=False) + "\n")
