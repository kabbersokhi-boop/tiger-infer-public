"""Bounded headless admission for one optional dual-model HTTP attempt."""
import argparse
import json
from pathlib import Path
import subprocess
from time import monotonic, sleep

from compare_cpu_engines import MODELS, snapshot

HOST_FLOOR = sum(entry["size"] for entry in MODELS.values()) + 768 * 1024**2


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--admission", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    args.admission.touch(exist_ok=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        cli.error("choose a fresh HTTP artifact path")
    start = monotonic()
    samples = []
    streak = 0
    while monotonic() - start < 45:
        sample = snapshot()
        sample["elapsed_ms"] = (monotonic() - start) * 1000
        samples.append(sample)
        t = sample["package_millicelsius"]
        stable_swap = len(samples) == 1 or (
            sample["host_swap_pages"]["pswpout"] == samples[-2]["host_swap_pages"]["pswpout"]
        )
        if t is not None and t < 76000 and sample["host_available_bytes"] >= HOST_FLOOR and stable_swap:
            streak += 1
            if streak == 6:
                break
        else:
            streak = 0
        sleep(.5)
    admitted = streak == 6
    args.admission.write_text(json.dumps({"status":"admitted" if admitted else "deferred",
        "minimum_host_available_bytes":HOST_FLOOR, "start_below_millicelsius":76000,
        "consecutive_samples_required":6, "sample_interval_ms":500, "samples":samples},
        indent=2) + "\n")
    if not admitted:
        print("Dual HTTP startup deferred under the cooldown and host-memory policy")
        return 1
    return subprocess.run(["unshare","-Urn","bash","scripts/verify_offline_dual_http.sh",str(args.output)]).returncode


if __name__ == "__main__":
    raise SystemExit(main())
