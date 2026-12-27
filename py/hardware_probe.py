"""Sanitized Tiger Lake inventory and four-physical-core command launcher."""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
CPU_SYS = Path("/sys/devices/system/cpu")
MIB = 1024**2
THREAD_ENV = {
    "OMP_NUM_THREADS": "4",
    "OMP_DYNAMIC": "FALSE",
    "OMP_MAX_ACTIVE_LEVELS": "1",
    "OMP_PROC_BIND": "close",
    "OMP_WAIT_POLICY": "PASSIVE",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "4",
    "NUMEXPR_NUM_THREADS": "1",
    "MKL_DYNAMIC": "FALSE",
}


def read_optional(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def proc_fields(file, names):
    data = {}
    for line in Path(file).read_text().splitlines():
        if not line:
            continue
        key, value = line.split(":", 1) if ":" in line else line.split(maxsplit=1)
        if key in names:
            data[key] = value.strip()
    return data


def topology(cpu):
    base = CPU_SYS / f"cpu{cpu}" / "topology"
    return tuple(int((base / name).read_text()) for name in ("physical_package_id", "core_id"))


def physical_cpus():
    selected = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        selected.setdefault(topology(cpu), cpu)
    if len(selected) < 4:
        raise RuntimeError(f"four allowed physical cores are required, found {len(selected)}")
    return list(selected.values())[:4]


def check_isa(path):
    return json.loads(subprocess.check_output([path], text=True))


def parameters(cpus):
    return THREAD_ENV | {"OMP_PLACES": ",".join(f"{{{cpu}}}" for cpu in cpus)}


def memory():
    fields = proc_fields("/proc/meminfo", {"MemTotal", "MemAvailable", "SwapTotal", "SwapFree"})
    return {key: int(value.split()[0]) * 1024 for key, value in fields.items()}


def swap():
    return {key: int(value) for key, value in
            proc_fields("/proc/vmstat", {"pswpin", "pswpout"}).items()}


def sensors(cpus):
    thermal_zones = {}
    for zone in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
        kind, temp = read_optional(zone / "type"), read_optional(zone / "temp")
        if kind and temp:
            thermal_zones[f"{zone.name}/{kind}"] = int(temp)
    return {
        "frequency_khz": {
            str(cpu): read_optional(CPU_SYS / f"cpu{cpu}/cpufreq/scaling_cur_freq") for cpu in cpus
        },
        "thermal_millicelsius": thermal_zones,
    }


def inventory(check, out):
    cpus = physical_cpus()
    arch = json.loads(subprocess.check_output(["lscpu", "-J"], text=True))["lscpu"]
    keys = {"Architecture", "CPU(s)", "Vendor ID", "Model name", "CPU family", "Model",
            "Stepping", "Thread(s) per core", "Core(s) per socket", "Socket(s)", "L1d cache",
            "L1i cache", "L2 cache", "L3 cache", "CPU max MHz", "CPU min MHz"}
    summary = {item["field"].rstrip(":"): item["data"] for item in arch
               if item["field"].rstrip(":") in keys}
    records = Path("/proc/cpuinfo").read_text().strip().split("\n\n")
    flags_per_cpu = []
    for record in records:
        fields = dict(line.split(":", 1) for line in record.splitlines() if ":" in line)
        flags = next(value.split() for key, value in fields.items() if key.strip() == "flags")
        flags_per_cpu.append(set(flags))
    software = {name: subprocess.check_output([name, "--version"], text=True).splitlines()[0]
                for name in ("c++", "cmake", "ninja")}
    software["python"] = platform.python_version()
    for name in ("nanobind", "numpy", "pytest"):
        software[name] = importlib.metadata.version(name)
    hw = {
        "lscpu": summary,
        "lscpu_e": json.loads(subprocess.check_output(
            ["lscpu", "-J", "-e=CPU,CORE,SOCKET,ONLINE,MAXMHZ,MINMHZ"], text=True
        ))["cpus"],
        "proc_cpuinfo_common_flags": sorted(set.intersection(*flags_per_cpu)),
        "proc_status": proc_fields("/proc/self/status", {"Cpus_allowed_list", "Mems_allowed_list"}),
        "proc_meminfo_bytes": memory(),
        "proc_vmstat_pages": swap(),
        "allowed_logical_cpus": sorted(os.sched_getaffinity(0)),
        "selected_cpus": cpus,
        "openmp_and_blas_env": parameters(cpus),
        "isa_preflight": check_isa(check),
        "os": platform.freedesktop_os_release()["PRETTY_NAME"],
        "kernel": platform.release(),
        "desktop": os.environ.get("XDG_CURRENT_DESKTOP"),
        "session_type": os.environ.get("XDG_SESSION_TYPE"),
        "frequency_policy": {
            name: read_optional(CPU_SYS / f"cpu{cpus[0]}/cpufreq/{name}")
            for name in ("scaling_driver", "scaling_governor")
        },
        "nvme_models": [read_optional(p) for p in sorted(Path("/sys/block").glob("nvme*n1/device/model"))],
        "sensors": sensors(cpus),
        "software": software,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "hardware.json").write_text(json.dumps(hw, indent=2) + "\n")
    mem = hw["proc_meminfo_bytes"]
    software_rows = "\n".join(f"| {name} | {value} |" for name, value in software.items())
    (out / "HARDWARE.md").write_text(f"""# Tiger Lake hardware

- CPU {summary["Model name"]}, {summary["Core(s) per socket"]} cores per socket,
  {summary["Thread(s) per core"]} threads per core, {summary["L3 cache"]} L3.
- Allowed logical CPUs {hw["allowed_logical_cpus"]}. Selected one CPU per physical core, {cpus}.
- Baseline CPUID/OSXSAVE/XGETBV preflight {hw["isa_preflight"]}. XCR0 is
  `{hw["isa_preflight"]["xcr0"]:#x}`. VNNI is a capability observation.
- Linux reports {mem["MemTotal"] / 1024**3:.2f} GiB usable RAM,
  {mem["MemAvailable"] / 1024**3:.2f} GiB available at capture and
  {mem["SwapTotal"] / 1024**3:.2f} GiB configured swap.
- Storage {", ".join(filter(None, hw["nvme_models"]))}.
- {hw["os"]}, Linux {hw["kernel"]}, {hw["desktop"] or "desktop unavailable"}
  on {hw["session_type"] or "session type unavailable"}.
- Frequency policy as found {hw["frequency_policy"]}.
- Frequency and thermal snapshots, topology, common CPU flags, affinity and
  swap counters are in [hardware.json](hardware.json).

| Tool | Version |
| --- | --- |
{software_rows}
""")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    record = sub.add_parser("record")
    record.add_argument("--check", type=Path, default=ROOT / "build/release/tiger_isa_check")
    record.add_argument("--output", type=Path, default=ROOT / "reports")
    run = sub.add_parser("run")
    run.add_argument("--check", type=Path, default=ROOT / "build/release/tiger_isa_check")
    run.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.action == "record":
        inventory(args.check, args.output)
        return
    command = args.command[1:] if args.command and args.command[0] == "--" else args.command
    if not command:
        parser.error("run requires a command after --")
    check_isa(args.check)
    cpus = physical_cpus()
    os.sched_setaffinity(0, cpus)
    env = {key: value for key, value in os.environ.items() if not key.startswith(("OMP_", "GOMP_"))}
    os.execvpe(command[0], command, env | parameters(cpus))


if __name__ == "__main__":
    sys.exit(main())
