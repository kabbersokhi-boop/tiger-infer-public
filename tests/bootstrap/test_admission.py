import importlib.util
from pathlib import Path
import subprocess

import pytest

spec = importlib.util.spec_from_file_location(
    "bootstrap_guard", Path(__file__).parents[2] / "scripts/bootstrap.py")
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


def good():
    return guard.Reading(64, 83, guard.HOST_FLOOR, 10)


def test_admission_samples_five_times():
    readings, waits = [], []

    def read():
        readings.append(None)
        return good()

    guard.Monitor(read, waits.append).admit()
    assert len(readings) == 5
    assert waits == [0.5] * 4


@pytest.mark.parametrize(("reading", "message"), [
    (guard.Reading(72, 83, guard.HOST_FLOOR, 10), "CPU package"),
    (guard.Reading(68, 78, guard.HOST_FLOOR, 10), "CPU package"),
    (guard.Reading(64, 83, guard.HOST_FLOOR - 1, 10), "Insufficient available memory"),
])
def test_admission_rejects(reading, message):
    with pytest.raises(guard.BootstrapError, match=message):
        guard.Monitor(lambda: reading).admit()


def test_missing_telemetry_is_an_error():
    def read():
        raise FileNotFoundError

    with pytest.raises(guard.BootstrapError, match="telemetry is unavailable"):
        guard.Monitor(read).check()


def test_running_command_stops_its_owned_group(monkeypatch):
    observations = iter((good(), guard.Reading(64, 83, guard.HOST_FLOOR, 11)))
    signals = []

    class Child:
        pid = 47

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def poll(self):
            return None

        def wait(self, timeout):
            if timeout == .25:
                raise subprocess.TimeoutExpired("fixture", timeout)

    def spawn(_argv, **kwargs):
        assert kwargs["start_new_session"]
        return Child()

    monkeypatch.setattr(guard.subprocess, "Popen", spawn)
    monkeypatch.setattr(guard.os, "killpg", lambda pid, signum: signals.append((pid, signum)))
    with pytest.raises(guard.BootstrapError, match="swap-out"):
        guard.Monitor(lambda: next(observations)).run(["fixture"])
    assert signals == [(47, guard.signal.SIGTERM)]
