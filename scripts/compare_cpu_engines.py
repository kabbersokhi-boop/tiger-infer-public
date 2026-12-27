"""Run one pinned CPU comparison variant at a time, with a shared outside watchdog."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
from time import monotonic, sleep

from download_models import MODELS, ROOT
from hardware_probe import memory, parameters, physical_cpus, proc_fields, swap

LIMIT = 2_000_000_000
START_C = 76000
STOP_C = 94000
WATCHDOG_TIMEOUT = 45
PIN = "b4768955c47f8052710dbbe0cbf816f9e7aca93d"


def read(path):
    return path.read_text().strip()


def temperature():
    candidates = []
    try:
        for zone in Path("/sys/class/thermal").glob("thermal_zone*"):
            if read(zone / "type") in {"TCPU", "x86_pkg_temp"}:
                candidates.append(int(read(zone / "temp")))
        for label in Path("/sys/class/hwmon").glob("hwmon*/temp*_label"):
            if read(label).startswith("Package id "):
                candidates.append(int(read(label.with_name(label.name.replace("_label", "_input")))))
    except (OSError, ValueError):
        return None
    return max((t for t in candidates if 0 < t < 150000), default=None)


def snapshot(pid=None):
    data = {"package_millicelsius":temperature(), "host_available_bytes":memory().get("MemAvailable"),
            "host_swap_pages":swap()}
    if pid:
        try:
            fields = proc_fields(f"/proc/{pid}/status", {"VmRSS","VmHWM","VmSwap","RssFile","RssAnon"})
            data["process_bytes"] = {k:int(v.split()[0])*1024 for k,v in fields.items()}
        except FileNotFoundError:
            pass
    return data


def sample_affinity(pid):
    results = set()
    for task in Path(f"/proc/{pid}/task").glob("*/status"):
        try:
            mask = proc_fields(task, {"Cpus_allowed_list"}).get("Cpus_allowed_list")
            if mask:
                results.add(mask)
        except FileNotFoundError:
            continue
    return sorted(results)


def terminate(proc, sig):
    try:
        os.killpg(proc.pid, sig)
    except ProcessLookupError:
        pass


def guarded(command, cpus, minimum_host_start, tiger_engine=False, wait_seconds=0):
    deadline = monotonic() + wait_seconds
    while True:
        start = snapshot()
        t = start["package_millicelsius"]
        admitted = t is not None and t < START_C and start["host_available_bytes"] >= minimum_host_start
        if admitted or monotonic() >= deadline:
            break
        sleep(.25)
    result = {"start":start, "cpu_ids":cpus, "samples":[], "affinity_masks":[]}
    if not admitted:
        return result | {"status":"deferred", "reason":"start admission (temperature <76 C and sufficient host memory)"}
    env = {k:v for k,v in os.environ.items() if not k.startswith(("OMP_", "GOMP_"))}
    env.update(parameters(cpus))
    if tiger_engine:
        env["PYTHONPATH"] = f"{ROOT / 'py'}:{ROOT / 'build/release'}"
    with tempfile.TemporaryFile("w+") as stdout, tempfile.TemporaryFile("w+") as stderr:
        boot = monotonic()
        proc = subprocess.Popen(["taskset", "-c", ",".join(map(str, cpus)), *command], env=env,
                                stdout=stdout, stderr=stderr, start_new_session=True)
        reason, masks = None, set()
        try:
            while proc.poll() is None:
                s = snapshot(proc.pid)
                s["wall_ms"] = (monotonic()-boot)*1000
                result["samples"].append(s)
                masks.update(sample_affinity(proc.pid))
                proc_mem = s.get("process_bytes", {})
                t = s["package_millicelsius"]
                if t is None or t >= STOP_C:
                    reason = "external watchdog temperature or telemetry threshold"
                elif (proc_mem.get("VmSwap",0) or proc_mem.get("VmHWM",0) >= LIMIT or
                      s["host_available_bytes"] < 1024 * 1024**2 or
                      (s["host_swap_pages"]["pswpout"] - start["host_swap_pages"]["pswpout"] > 1024 and
                       s["host_available_bytes"] < 1536 * 1024**2)):
                    reason = "external watchdog memory or swap"
                elif monotonic()-boot > WATCHDOG_TIMEOUT:
                    reason = "external watchdog time limit"
                if reason:
                    break
                sleep(.05)
        finally:
            if proc.poll() is None:
                terminate(proc, signal.SIGTERM)
                try:
                    proc.wait(1)
                except subprocess.TimeoutExpired:
                    terminate(proc, signal.SIGKILL)
                    proc.wait()
        stdout.seek(0)
        stderr.seek(0)
        output = stdout.read()
        diagnostic = stderr.read(16000)
        for arg in command:
            if "/" in arg:
                diagnostic = diagnostic.replace(arg, Path(arg).name)
                output = output.replace(arg, Path(arg).name)
        result.update(status="completed" if not reason and proc.returncode == 0 else "aborted",
                      reason=reason, returncode=proc.returncode, affinity_masks=sorted(masks),
                      wall_process_ms=(monotonic()-boot)*1000, end=snapshot(), diagnostic=diagnostic)
        if result["status"]=="completed":
            result["output"] = output.strip()
        else:
            result["partial_output"] = output.strip()
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine", choices=("tiger-avx2", "tiger-avx512", "llama", "llama-bench", "hash"))
    p.add_argument("model", choices=MODELS)
    p.add_argument("--llama-build", type=Path)
    p.add_argument("--probe", type=Path)
    p.add_argument("--wait-for-start", type=int, choices=range(0,61), default=0, metavar="SECONDS")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error("choose a fresh artifact filename")
    if a.engine in ("llama", "llama-bench"):
        if not a.llama_build or (a.engine == "llama" and not a.probe):
            p.error("the external engines require a pinned --llama-build and the native probe requires --probe")
        source = a.llama_build.resolve().parent
        upstream = subprocess.run(["git", "-C", source, "rev-parse", "HEAD"],
                                  capture_output=True, text=True)
        if upstream.returncode or upstream.stdout.strip() != PIN:
            p.error("external source checkout does not match the pinned upstream commit")
    cpus = physical_cpus()
    entry = MODELS[a.model]
    path = ROOT / "models" / entry["filename"]
    tiger_engine = a.engine.startswith("tiger-")
    sha = entry["sha256"]
    if tiger_engine:
        subprocess.run([ROOT / "build/release/tiger_isa_check"], check=True, stdout=subprocess.DEVNULL)
        command = [str(ROOT/".venv/bin/python"),str(ROOT/"scripts/tiger_fixed_ids.py"),str(path),a.engine[6:]]
    elif a.engine == "llama":
        command = [str(a.probe.resolve()), str(path), ",".join(map(str,cpus))]
    elif a.engine == "llama-bench":
        # Synthetic upstream workload, separately labelled.
        command = [str(a.llama_build.resolve()/"bin/llama-bench"), "-m", str(path),
                   "-t","4","-ngl","0","-p","8","-n","4","-r","1","-b","8","-ub","8",
                   "-ctk","f16","-ctv","f16","--no-warmup","-o","json","--cpu-mask",
                   format(sum(1<<cpu for cpu in cpus),"x"),"--cpu-strict","1"]
    else:
        command = ["sha256sum", str(path)]
    result = guarded(command, cpus, max(1536 * 1024**2, entry["size"] + 768 * 1024**2), tiger_engine,
                     a.wait_for_start)
    result["command"] = [Path(x).name if x.startswith("/") else x for x in command]
    result.update(engine=a.engine, model=a.model, expected_sha256=sha,
                  llama_commit=PIN if a.engine.startswith("llama") else None,
                  start_limit_millicelsius=START_C, watchdog_limit_millicelsius=STOP_C)
    if result["status"] == "completed":
        output = result.pop("output")
        if a.engine == "hash":
            result["observed_sha256"] = output.split()[0]
            if result["observed_sha256"] != sha:
                result["status"], result["reason"] = "aborted", "model hash mismatch"
        else:
            try:
                result["metrics"] = json.loads(output)
            except ValueError:
                result.update(status="aborted", reason="child returned invalid JSON", partial_output=output)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(result["status"], a.output)
    return result["status"] != "completed"


if __name__ == "__main__":
    raise SystemExit(main())
