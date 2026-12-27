"""Model-free, checkout-local installer with fail-closed resource admission."""

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import sysconfig
from time import sleep

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "py"))
from hardware_probe import memory, physical_cpus, swap
from thermal_guard import package_sensor

HOST_FLOOR = 1_871_533_632


class BootstrapError(RuntimeError):
    pass


@dataclass(frozen=True)
class Reading:
    temperature: float
    limit: float
    available: int
    swap_out: int


def cgroup_headroom():
    """Read finite limits on this process's cgroup v2 hierarchy, when visible."""
    root = Path("/sys/fs/cgroup")
    membership = Path("/proc/self/cgroup").read_text().splitlines()
    group = next((line[3:] for line in membership if line.startswith("0::")), None)
    if group is None or not (root / "cgroup.controllers").exists():
        return None
    current = (root / group.lstrip("/")).resolve()
    # A cgroup namespace can hide ancestors. The visible mount root is the
    # first available fallback when membership is outside that mount view.
    if not current.is_relative_to(root) or not current.is_dir():
        current = root
    remaining = []
    for directory in (current, *current.parents):
        limit_file = directory / "memory.max"
        if limit_file.exists():
            limit = limit_file.read_text().strip()
            if limit != "max":
                remaining.append(max(0, int(limit) - int((directory / "memory.current").read_text())))
        if directory == root:
            break
    return min(remaining, default=None)


def read_resources():
    readings, trips = package_sensor()
    if not readings:
        raise BootstrapError("CPU package temperature unavailable. See docs/TROUBLESHOOTING.md.")
    available = memory()["MemAvailable"]
    scoped = cgroup_headroom()
    return Reading(max(readings.values()), min(83.0, min(trips.values(), default=100.0) - 5.0),
                   available if scoped is None else min(available, scoped), swap()["pswpout"])


class Monitor:
    def __init__(self, read=read_resources, wait=sleep):
        self.read, self.wait = read, wait
        self.initial_swap_out = None

    def check(self, *, starting=False):
        try:
            reading = self.read()
        except (OSError, ValueError, KeyError) as error:
            raise BootstrapError(f"Required resource telemetry is unavailable ({type(error).__name__}).") from error
        if reading.available < HOST_FLOOR:
            raise BootstrapError(f"Insufficient available memory: {reading.available:,} B; need {HOST_FLOOR:,} B.")
        if self.initial_swap_out is None:
            self.initial_swap_out = reading.swap_out
        if reading.swap_out != self.initial_swap_out:
            raise BootstrapError("Host swap-out counter changed during bootstrap.")
        limit = min(72.0, reading.limit - 10.0) if starting else reading.limit
        if reading.temperature >= limit:
            raise BootstrapError(f"CPU package {reading.temperature:g} °C; requires below {limit:g} °C.")

    def admit(self):
        for index in range(5):
            self.check(starting=True)
            if index < 4:
                self.wait(0.5)

    def run(self, argv, *, env=None):
        self.check()
        with subprocess.Popen(argv, cwd=ROOT, env=env, start_new_session=True) as child:
            try:
                while True:
                    try:
                        status = child.wait(timeout=0.25)
                        break
                    except subprocess.TimeoutExpired:
                        self.check()
            except (BootstrapError, KeyboardInterrupt):
                if child.poll() is None:
                    try:
                        os.killpg(child.pid, signal.SIGTERM)
                        child.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                raise
        self.check()
        if status:
            raise BootstrapError(f"{Path(argv[0]).name} exited with status {status}. Review its diagnostics above.")


def dependencies(mode):
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise BootstrapError("TigerInfer requires Linux x86-64.")
    if sys.version_info[:2] != (3, 14):
        raise BootstrapError("Select Python 3.14 via TIGER_PYTHON_BIN.")
    for command in ("g++", "cmake", "ninja"):
        if not shutil.which(command):
            raise BootstrapError(f"Missing dependency: {command}.")
    include = Path(sysconfig.get_path("include"))
    if not (include / "Python.h").is_file():
        raise BootstrapError("Python development headers are missing.")
    if mode == "tigerlake":
        flags = [line.split(":", 1)[1].split() for line in Path("/proc/cpuinfo").read_text().splitlines()
                 if line.startswith("flags") and ":" in line]
        needed = {"avx2", "avx512f", "avx512_vnni"}
        if not flags or not any(needed.issubset(cpu) for cpu in flags):
            raise BootstrapError("Required Tiger Lake CPU features are unavailable. See docs/HARDWARE_SUPPORT.md.")
        physical_cpus()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=("tigerlake", "portable"), default="tigerlake")
    args = parser.parse_args()
    try:
        dependencies(args.mode)
        monitor = Monitor()
        monitor.admit()
        venv = ROOT / ".venv" / "bin" / "python"
        if not venv.exists():
            monitor.run([sys.executable, "-m", "venv", ".venv"])
        monitor.run([str(venv), "-c", 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 14) else "The existing .venv needs Python 3.14.")'])
        monitor.run([str(venv), "-m", "pip", "install", "--only-binary=:all:", "-r", "py/requirements-release.txt"])
        preset = "release" if args.mode == "tigerlake" else "portable"
        monitor.run(["cmake", "--preset", preset])
        monitor.run(["cmake", "--build", "--preset", preset])
        try:
            monitor.run([f"build/{preset}/tiger_isa_check"])
        except BootstrapError as error:
            raise BootstrapError(f"ISA preflight or resource admission failed. {error}") from error
        monitor.run([str(venv), "scripts/release_smoke.py"],
                    env=os.environ | {"PYTHONPATH": f"py:build/{preset}"})
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        print(f"Bootstrap stopped: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
