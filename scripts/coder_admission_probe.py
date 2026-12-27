"""Guarded Coder admission and one optional real checkpoint probe."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter

from download_models import MODEL_REGISTRY, ROOT
from compare_cpu_engines import guarded, physical_cpus, snapshot
from benchmark_int8 import settle

HOST_FLOOR = MODEL_REGISTRY["coder"]["size"] + 768 * 1024**2


def trial(artifact, wait, acquire):
    python = ROOT / ".venv-reference/bin/python"
    exe = ROOT / "scripts/coder_admission_probe.py"
    entry = MODEL_REGISTRY["coder"]
    samples, ready = settle(HOST_FLOOR, wait)
    report = {"status":"deferred", "minimum_host_bytes":HOST_FLOOR, "admission_samples":samples,
              "start":samples[-1], "policy":"five half-second observations below 72 C without new swap-out"}
    if not ready:
        report["reason"] = "host did not meet thermal, memory and swap admission"
    elif not (ROOT / "models" / entry["filename"]).is_file():
        if acquire:
            script = ROOT / "py/hardware_probe.py"
            loader = ROOT / "py/download_models.py"
            # Keep the single acquisition bounded and guarded by the downloader.
            env = os.environ | {"PYTHONPATH":f"{ROOT / 'py'}:{ROOT / 'build/release'}"}
            rc = subprocess.run([python, script, "run", "--", python, loader, "--model", "coder"], env=env).returncode
            report["acquisition_returncode"] = rc
            report["post_acquisition"] = snapshot()
            partial = (ROOT / "models" / entry["filename"]).with_suffix(".gguf.part")
            report["partial_bytes"] = partial.stat().st_size if partial.exists() else 0
            if rc:
                report.update(status="acquisition_stopped", reason="guarded acquisition exited before publication")
            else:
                report["reason"] = "stop after acquisition and reassess before a real model load"
        else:
            report["reason"] = "verified Coder weight file is not installed"
    else:
        run = guarded([str(python), str(exe), "--child"], physical_cpus(), HOST_FLOOR, tiger_engine=True)
        report["status"] = run["status"]
        report["trial"] = run
    with artifact.open("x") as file:
        json.dump(report, file, indent=2)
        file.write("\n")
    print(report["status"], artifact)
    return 0 if report["status"] == "completed" else 1


def child():
    import numpy as np
    import _tiger_core as tiger
    from benchmark_model_weights import dense_rows
    from download_models import verify_weights
    from generate import ChatTokenizer, decode
    from evaluate_coding_cases import CASES, evaluate

    entry = MODEL_REGISTRY["coder"]
    path = ROOT / "models" / entry["filename"]
    guard = tiger.WorkGuard(pause_millicelsius=83000)
    guard.check()
    verify_weights(path, entry, guard)
    start = perf_counter()
    model = tiger.Model(str(path), guard_pause_millicelsius=83000)
    load_ms = (perf_counter() - start) * 1000
    config = model.config()
    tokenizer = ChatTokenizer("coder")
    tokenizer.verify_mask(model)

    inventory = json.loads((ROOT / "reports/benchmarks/coder-validation/coder-inventory.json").read_bytes())
    info = inventory["tensors"]["blk.0.attn_q.weight"]
    cols, rows = info["dimensions"]
    assert rows >= 16 and cols == config["embedding"]
    stride = cols // 32 * 18
    with path.open("rb") as file:
        file.seek(info["offset"])
        packed = np.frombuffer(file.read(16 * stride), np.uint8).reshape(16, stride)
    x = np.linspace(-1, 1, cols, dtype=np.float32)
    expected = dense_rows(packed.ravel(), {"row_bytes":stride, "type_code":2}, 0, 16).astype(np.float64)
    actual = np.empty(16, np.float32)
    guard.check()
    tiger.gemv_avx2(packed, x, actual)
    products = expected * x
    error = np.abs(actual - np.sum(products, axis=1))
    assert (error <= 1e-6 + 1e-5*np.sum(np.abs(products), axis=1)).all()
    print(json.dumps({"stage":"projection", "load_ms":load_ms, "max_abs":float(error.max()),
                      "placement":tiger.runtime_info(), "process":tiger.process_memory()}), flush=True)

    case = json.loads(CASES.read_bytes())[0]
    prompt = tokenizer.encode([{"role":"user", "content":case["prompt"]}])
    guard.check()
    pool = tiger.CacheRuntime(model)
    start = perf_counter()
    result = decode(model, tokenizer, prompt, limit=24, capacity=1024, kernel="avx2", target_runtime=pool,
                    prefill_policy="batched", guard_pause=83000)
    output = {"stage":"coding_task", "task":case["id"], "prompt_tokens":len(prompt),
              "output_tokens":len(result["generated_ids"]), "elapsed_ms":(perf_counter()-start)*1000,
              "text":result["text"], "generation":result}
    if result.get("stop") not in {"aborted", None}:
        guard.check()
        output["evaluation"] = evaluate(case, result["text"])
    print(json.dumps(output), flush=True)
    return int(result.get("stop") == "aborted")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    p.add_argument("--wait", type=int, choices=range(1, 61), default=45, metavar="SECONDS")
    p.add_argument("--acquire", action="store_true")
    p.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.child:
        return child()
    if a.output is None or a.output.exists():
        p.error("specify a new output artifact")
    return trial(a.output, a.wait, a.acquire)


if __name__ == "__main__":
    raise SystemExit(main())
