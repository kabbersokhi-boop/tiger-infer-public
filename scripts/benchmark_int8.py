"""Launch one native probe using the benchmark resource watchdog."""
import argparse
import json
from pathlib import Path
from time import monotonic, sleep

from compare_cpu_engines import MODELS, ROOT, guarded, physical_cpus, snapshot


def settle(minimum, seconds):
    deadline = monotonic() + seconds
    start_samples = []
    streak = 0
    while monotonic() < deadline:
        s = snapshot()
        t = s["package_millicelsius"]
        stable_swap = not start_samples or (s["host_swap_pages"]["pswpout"] ==
                                            start_samples[-1]["host_swap_pages"]["pswpout"])
        start_samples.append(s)
        if t is not None and t < 72000 and s["host_available_bytes"] >= minimum and stable_swap:
            streak += 1
            if streak == 5:
                return start_samples, True
        else:
            streak = 0
        sleep(.5)
    return start_samples, False


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("synthetic", "projection", "generation"))
    p.add_argument("checkpoint", choices=MODELS)
    p.add_argument("output", type=Path)
    p.add_argument("--wait-for-start", type=int, choices=range(0, 61), default=0, metavar="SECONDS")
    p.add_argument("--settle", type=int, choices=range(1, 61), metavar="SECONDS",
                   help="require five safe half-second observations below 72 C before starting")
    a = p.parse_args()
    if a.output.exists():
        p.error("choose a new artifact")
    executable = ROOT / ".venv-reference/bin/python"
    command = [str(executable), str(ROOT / "scripts/probe_int8.py"), a.kind, a.checkpoint]
    minimum = (1024 * 1024**2 if a.kind == "synthetic"
               else max(1536 * 1024**2, MODELS[a.checkpoint]["size"] + 768 * 1024**2))
    baseline, ready = settle(minimum, a.settle) if a.settle else ([], True)
    if ready:
        trial = guarded(command, physical_cpus(), minimum, tiger_engine=True, wait_seconds=a.wait_for_start)
    else:
        trial = {"status":"deferred", "reason":"temperature, host memory or swap-out did not settle",
                 "start":baseline[-1], "samples":[]}
    if baseline:
        trial["admission_samples"] = baseline
    output = trial.pop("output", "") or trial.pop("partial_output", "")
    trial["records"] = []
    for line in output.splitlines():
        try:
            trial["records"].append(json.loads(line))
        except ValueError:
            trial["partial_record"] = line
            if trial["status"] == "completed":
                trial.update(status="aborted", reason="invalid child record")
    trial.update(kind=a.kind, checkpoint=a.checkpoint, minimum_host_start_bytes=minimum,
                 command=[".venv-reference/bin/python", "scripts/probe_int8.py", a.kind, a.checkpoint])
    a.output.write_text(json.dumps(trial, indent=2, allow_nan=False) + "\n")
    print(trial["status"], a.output)
    return 0 if trial["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
