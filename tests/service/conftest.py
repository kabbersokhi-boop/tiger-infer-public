import pytest


@pytest.fixture(autouse=True)
def synthetic_background_observation(monkeypatch):
    # These tests use fake decoders or synthetic weights. Safety tests inject
    # their own readings, so the host's real pressure must not race them.
    monkeypatch.setattr("server.observe", lambda _paths: {
        "package_millicelsius": 65000,
        "host_available_bytes": 2 * 1024**3,
        "host_swap_pages": {"pswpin": 0, "pswpout": 0},
        "process": {"rss_bytes": 1, "swap_bytes": 0},
    })
