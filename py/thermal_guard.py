"""Thermal checks for short, sequential sustained-work batches."""

from pathlib import Path
import time


def millidegrees(path):
    try:
        value = int(path.read_text())
    except (OSError, ValueError):
        return None
    return value / 1000 if 0 < value < 150000 else None


def package_sensor():
    readings, trips = {}, {}
    for zone in Path("/sys/class/thermal").glob("thermal_zone*"):
        try:
            name = (zone / "type").read_text().strip()
        except OSError:
            continue
        if name not in {"x86_pkg_temp", "TCPU"}:
            continue
        temp = millidegrees(zone / "temp")
        if temp is not None:
            readings[name] = temp
        for kind_path in zone.glob("trip_point_*_type"):
            try:
                kind = kind_path.read_text().strip()
            except OSError:
                continue
            if kind not in {"passive", "hot", "critical"}:
                continue
            temp_path = kind_path.with_name(kind_path.name.removesuffix("_type") + "_temp")
            trip = millidegrees(temp_path)
            if trip is not None:
                trips[f"{name}/{kind}/{kind_path.name}"] = trip
    for label in Path("/sys/class/hwmon").glob("hwmon*/temp*_label"):
        try:
            name = label.read_text().strip()
        except OSError:
            continue
        if not name.startswith("Package id "):
            continue
        base = label.name.removesuffix("_label")
        temp = millidegrees(label.with_name(base + "_input"))
        if temp is not None:
            readings[name] = temp
        trip = millidegrees(label.with_name(base + "_crit"))
        if trip is not None:
            trips[f"{name}/critical"] = trip
    return readings, trips


class ThermalLimit(RuntimeError):
    pass


class ThermalGuard:
    def __init__(self, sensor=package_sensor, sleep=time.sleep, clock=time.monotonic,
                 max_wait=45.0, interval=2.0):
        self.sensor, self.sleep, self.clock = sensor, sleep, clock
        self.max_wait, self.interval = max_wait, interval
        self.samples = []

    def record(self, stage):
        readings, trips = self.sensor()
        max_temp = max(readings.values(), default=None)
        stop = min(95.0, min(trips.values(), default=100.0) - 5.0)
        resume = min(85.0, stop - 10.0)
        self.samples.append({"stage": stage, "readings_c": readings, "trips_c": trips,
                             "max_c": max_temp, "stop_c": stop, "resume_below_c": resume})
        return max_temp, stop, resume

    def check(self, stage):
        temperature, stop, resume = self.record(stage)
        if temperature is None or temperature < stop:
            return
        deadline = self.clock() + self.max_wait
        while True:
            remaining = deadline - self.clock()
            if remaining <= 0:
                raise ThermalLimit(f"{stage}: package did not cool below {resume:g} C")
            self.sleep(min(self.interval, remaining))
            temperature, _, threshold = self.record(stage + "/cooldown")
            resume = min(resume, threshold)
            if temperature is not None and temperature < resume:
                return
