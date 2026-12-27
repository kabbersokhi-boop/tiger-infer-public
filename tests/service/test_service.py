"""HTTP lifecycle tests with deterministic faults and separate native fixtures."""
import asyncio
import hashlib
import io
import json
from threading import Event, Thread
from time import monotonic, sleep

import _tiger_core as tiger
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient as ASGITestClient

from server import create_app, EventStream
from service_contract import Generation
from serving import Config, Job, NativeBackend, Runtime, verify_weights
from test_inference import model_file

HEADERS = {"X-Tiger-Client": "workbench"}
BASE = "http://127.0.0.1"
PROMPT = {"messages": [{"role":"user", "content":"abcdefghijklmnop"}], "max_new_tokens":2}


def TestClient(app, **options):
    return ASGITestClient(app, client=("127.0.0.1", 50000), **options)


def read_events(response):
    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    items = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
    assert [item["seq"] for item in items] == list(range(1,len(items)+1))
    assert all(item["version"] == 1 and item["request_id"] == items[0]["request_id"] for item in items)
    assert items[0]["event"] == "request_started"
    assert sum(item["event"] in {"completed","cancelled","error"} for item in items) == 1
    assert items[-1]["event"] in {"completed","cancelled","error"}
    return items


class FakeDecoder:
    def __init__(self, backend):
        self.b, self.cancelled, self.in_native = backend, Event(), False
        self.done = False
        self.b.created += 1

    def __del__(self):
        self.b.destroyed += 1

    def hold(self, stage):
        self.in_native = True
        try:
            if self.b.block == stage:
                self.b.entered.set()
                assert self.cancelled.wait(5)
            if self.cancelled.is_set():
                raise tiger.Cancelled("private detail")
        finally:
            self.in_native = False

    def begin(self, _p):
        self.hold("prefill")
        if self.b.failure:
            raise self.b.failure("the server must redact /secret/thing")

    def advance(self):
        self.hold("verification")
        self.done = True
        from serving import ROUND_FIELDS
        data = dict.fromkeys(ROUND_FIELDS, 0)
        return data | {"emitted_ids": [1,2], "candidate_ids": [], "source":"target", "fallback_reason":"",
                       "stop":"limit", "correction":None, "bonus":None, "pending":None,
                       "first_rejected":None, "target_frontier":18, "draft_frontier":0}

    def metrics(self):
        assert not self.in_native
        return {"proposed": 0, "emitted": 2 if self.done else 0, "peak_millicelsius": 61000}

    def cancel(self):
        self.cancelled.set()


class FakeBackend:
    def __init__(self, _config):
        self.created = self.destroyed = 0
        self.block, self.failure, self.closed = None, None, False
        self.entered = Event()

    def catalog(self):
        return {"models":{"target":{"label":"Synthetic"}}, "kernels":["auto","avx2"],
                "hardware":{}, "placement":{"worker_cpus":[0,1,2,3], "physical_cores":4}}

    def encode(self, _r):
        if self.block == "tokenize":
            self.entered.set()
            sleep(.25)
        return [1] * 16

    def make_decoder(self, _r, _scope):
        return FakeDecoder(self)

    def stream_text(self):
        return lambda token: "" if token == 1 else "🧪"

    def decode_text(self, _tokens):
        return "🧪"

    def caches(self):
        return {}

    def clear(self, _scope):
        return 0

    def close(self):
        self.closed = True


@pytest.fixture
def service():
    app = create_app(Config(page_size=8), FakeBackend)
    with TestClient(app, base_url=BASE) as client:
        assert client.get("/api/models").is_success
        yield app, client


def post(client, payload=PROMPT):
    return client.post("/api/generate", json=payload, headers=HEADERS)


def test_lifecycle_utf8_and_repeated_cleanup(service):
    app, client = service
    backend = app.state.runtime.backend
    assert client.get("/health").json()["ready"]
    for _ in range(5):
        items = read_events(post(client))
        assert [r["event"] for r in items] == ["request_started","prefill_started","prefill_completed",
                                              "round","token","token","telemetry","completed"]
        assert "".join(r["data"]["text"] for r in items if r["event"]=="token") == "🧪"
        assert items[-1]["data"]["text"] == "🧪"
        clocks = items[-1]["data"]["metrics"]
        assert 0 <= clocks["trial_first_token_ms"] <= clocks["first_token_ms"] <= clocks["first_text_ms"]
        assert items[-2]["data"]["native"]["acceptance_rate"] is None
        assert client.post(f'/api/generate/{items[0]["request_id"]}/cancel', headers=HEADERS).status_code == 404
        assert not client.get("/api/metrics").json()["worker_busy"]
    assert backend.created == backend.destroyed == 5


@pytest.mark.parametrize("endpoint", ["/api/generate", "/api/benchmark/compare"])
def test_scope_expired_while_reading_body(endpoint):
    app = create_app(Config(scope_limit=2), FakeBackend)

    async def verify():
        transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50001))
        old, next_scope, newest = (httpx.AsyncClient(transport=transport, base_url=BASE) for _ in range(3))
        async with old, next_scope, newest:
            assert (await old.get("/api/models")).is_success
            body_started = asyncio.Event()
            release_body = asyncio.Event()

            async def chunks():
                body_started.set()
                await release_body.wait()
                payload = PROMPT if endpoint.endswith("generate") else {"request":PROMPT,"comparison":"prefix"}
                yield json.dumps(payload).encode()

            post_task = asyncio.create_task(old.post(endpoint, content=chunks(),
                headers=HEADERS | {"Content-Type":"application/json"}))
            try:
                await asyncio.wait_for(body_started.wait(), 2)
                assert (await next_scope.get("/api/models")).is_success
                assert (await newest.get("/api/models")).is_success
            finally:
                release_body.set()
            response = await asyncio.wait_for(post_task, 2)
            assert response.status_code == 403
            assert response.json()["error"]["code"] == "scope_required"
            assert app.state.runtime.backend.created == 0

    with TestClient(app, base_url=BASE):
        asyncio.run(verify())


def test_shutdown():
    app = create_app(backend_factory=FakeBackend)
    with TestClient(app, base_url=BASE):
        backend = app.state.runtime.backend
    assert backend.closed
    assert app.state.runtime.backend is None


@pytest.mark.parametrize("kind", [FileNotFoundError, ValueError, tiger.ThermalAbort])
def test_startup_failure_is_redacted(kind):
    def fail(_config):
        raise kind("/sensitive/checkpoint")
    with TestClient(create_app(backend_factory=fail), base_url=BASE) as client:
        r = client.get("/health")
        assert r.status_code == 503 and "/sensitive" not in r.text
        assert r.json()["error"]["code"] == ("thermal_guard" if kind is tiger.ThermalAbort else "service_not_ready")


@pytest.mark.parametrize("payload,status", [
    ({"messages":[]},422), (PROMPT | {"mode":"speculative"},422), (PROMPT | {"mode":"lookup","temperature":.9},422),
    (PROMPT | {"context":1025},422), (PROMPT | {"max_new_tokens":65},422), (PROMPT | {"k":9},422),
    (PROMPT | {"kernel":"invalid"},422), (PROMPT | {"seed":-1},422),
    (PROMPT | {"cache_namespace":"other"},422), (PROMPT | {"kv_backend":"contiguous","prefix_cache":True},422),
    (PROMPT | {"temperature":True},422), (PROMPT | {"messages":[{"role":"user","content":"a"*2049}]},422),
])
def test_rejects_invalid_configuration(service,payload,status):
    app, client = service
    assert post(client,payload).status_code == status
    assert app.state.runtime.backend.created == 0


def test_malformed_bounds_and_context(service):
    _, client = service
    content = HEADERS | {"Content-Type":"application/json"}
    for text in ("", "{}", '{"messages":[{"role":"user","content":"\\ud800"}]}', '{"messages": ['*400):
        assert client.post("/api/generate", content=text, headers=content).status_code == 422
    assert client.post("/api/generate", content=b" " * 16385, headers=content).status_code == 413
    assert client.post("/api/generate", content=iter([b" " * 8193] * 2), headers=content).status_code == 413
    items = read_events(post(client,PROMPT | {"context":16}))
    assert items[-1]["data"]["error"]["code"] == "context_limit"


def test_loopback_scope_and_clear(service):
    app, client = service
    assert client.post("/api/cache/clear").status_code == 403
    assert client.post("/api/cache/clear",headers=HEADERS | {"Origin":"http://example.test"}).status_code == 403
    assert client.get("/api/metrics",headers={"Host":"external.test"}).status_code == 403
    visitor = TestClient(app, base_url=BASE)
    assert visitor.post("/api/cache/clear",headers=HEADERS).status_code == 403
    nonlocal_client = ASGITestClient(app,base_url=BASE,client=("192.0.2.1",50000))
    assert nonlocal_client.get("/health").status_code == 403
    assert client.post("/api/cache/clear",headers=HEADERS).json()["scope"] == "this_browser_session"


@pytest.mark.parametrize("stage",["tokenize","prefill","verification"])
def test_cancel_race_and_scoped_snapshots(service,stage):
    app, client = service
    backend = app.state.runtime.backend
    backend.block = stage
    response = []
    thread = Thread(target=lambda: response.append(post(client)))
    thread.start()
    assert backend.entered.wait(3)
    try:
        active = app.state.runtime.active
        assert active is not None
        assert post(client).status_code == 409
        assert client.post("/api/cache/clear",headers=HEADERS).status_code == 409
        observer = TestClient(app,base_url=BASE)
        observer.get("/api/models")
        assert observer.get("/api/metrics").json()["request"] is None
        assert observer.post(f"/api/generate/{active.id}/cancel",headers=HEADERS).status_code == 404
        assert client.get("/api/metrics").is_success
        assert client.post(f"/api/generate/{active.id}/cancel",headers=HEADERS).status_code == 202
    finally:
        thread.join(6)
    items = read_events(response[0])
    assert items[-1]["event"] == "cancelled"
    assert backend.created == backend.destroyed
    assert not client.get("/api/metrics").json()["worker_busy"]


@pytest.mark.parametrize("error,code",[(tiger.MemoryAbort,"memory_guard"),(tiger.ThermalAbort,"thermal_guard"),
                                      (tiger.CacheExhausted,"cache_exhaustion"),(RuntimeError,"internal_inference")])
def test_typed_terminal_catches_native_errors(service,error,code):
    app, client = service
    app.state.runtime.backend.failure = error
    items = read_events(post(client))
    assert items[-1]["data"]["error"]["code"] == code
    assert "secret" not in str(items)
    assert items[-1]["event"] == "error"


def test_small_buffer_cancels_slow_stream():
    config = Config(delivery_limit=2,delivery_seconds=.04)
    rt = Runtime(config, FakeBackend)
    rt.executor.submit(rt.load).result(3)
    try:
        j = rt.submit("test",Generation.model_validate(PROMPT))
        deadline = monotonic() + 3
        while not j.finished and monotonic() < deadline:
            sleep(.01)
        assert j.finished
        assert len(j.events) <= 2 and j.terminal[0] == "cancelled"
        assert j.terminal[1]["error"]["code"] == "slow_consumer"
        rt.release(j)
        assert rt.active is None
    finally:
        rt.shutdown().result(3)
        rt.executor.shutdown()


def test_asgi_disconnect_cancels_live_work():
    rt = Runtime(Config(delivery_seconds=.2), FakeBackend)
    rt.executor.submit(rt.load).result(3)
    rt.backend.block = "prefill"
    j = rt.submit("test",Generation.model_validate(PROMPT))
    assert rt.backend.entered.wait(3)

    async def drive():
        async def receive():
            return {"type":"http.disconnect"}
        async def send(_msg):
            await asyncio.sleep(1)
        await EventStream(rt,j)({"type":"http"},receive,send)

    try:
        asyncio.run(drive())
        assert j.detached
        deadline = monotonic() + 3
        while rt.active and monotonic() < deadline:
            sleep(.01)
        assert rt.active is None and rt.backend.destroyed == 1
    finally:
        rt.shutdown().result(3)
        rt.executor.shutdown()


def test_native_http_prefix_match_clear_eviction_and_namespace(tmp_path):
    model = model_file(tmp_path,head=None)

    class SyntheticBackend(NativeBackend):
        def __init__(self,_config):
            self.models = {"target":model}
            self.runtimes = {"target":tiger.CacheRuntime(model,8,20,2)}
            self.stop = np.array([3],np.uint32)
            self.pause = 84000

        catalog = FakeBackend.catalog

        def encode(self,request):
            return np.array([ord(c)%3 for c in request.messages[-1].content],np.uint32)

        def stream_text(self):
            return lambda _token: "x"

        def decode_text(self,tokens):
            return "x"*len(tokens)

        def close(self):
            self.runtimes.clear()
            self.models.clear()

    app = create_app(Config(page_size=8),SyntheticBackend)
    with TestClient(app, base_url=BASE) as a:
        b = TestClient(app, base_url=BASE)
        for client in (a, b):
            assert client.get("/api/models").is_success
        ids = {"messages":[{"role":"user","content":"a"*17}], "max_new_tokens":1,"prefix_cache":True}
        def go(client, payload=ids):
            result = read_events(post(client,payload))
            assert result[-1]["event"] == "completed", result[-1]
            state = result[-1]["data"]["metrics"]["native"]
            assert state["target_reused_prompt_tokens"] + state["target_computed_prompt_tokens"] == 17
            return state["target_reused_prompt_tokens"]

        assert go(a) == 0
        assert go(a) == 16
        variant = ids | {"messages":[{"role":"user","content":"a"*16+"b"}]}
        assert go(a, variant) == 16
        assert go(b) == 0
        assert b.post("/api/cache/clear",headers=HEADERS).json()["cleared_entries"] == 1
        assert go(a) == 16
        assert go(b) == 0
        assert go(a,ids | {"messages":[{"role":"user","content":"b"*17}]}) == 0
        assert go(a) == 0
        compare = a.post("/api/benchmark/compare",json={"request":ids,"comparison":"prefix"},headers=HEADERS)
        t = read_events(compare)[-1]["data"]
        assert t["token_ids_equal"] and t["trials"][1]["metrics"]["native"]["target_reused_prompt_tokens"] == 16
        for variant in ("kv", "prefill"):
            response = a.post("/api/benchmark/compare", json={"request": ids, "comparison": variant}, headers=HEADERS)
            exact_pair = read_events(response)[-1]["data"]
            assert exact_pair["token_ids_equal"], exact_pair
        cache = a.get("/api/metrics").json()["cache"]["models"]["target"]
        assert cache["active_references"] == 0 and cache["evicted_entries"] >= 1


def test_startup_hash_rejects_same_size_corruption(tmp_path):
    path = tmp_path / "weights"
    path.write_bytes(b"not the pinned model")
    with pytest.raises(ValueError,match="digest"):
        verify_weights(path, {"size":path.stat().st_size,"sha256":"0"*64}, tiger.WorkGuard(enabled=False))


@pytest.mark.parametrize("observation,code", [
    ({"package_millicelsius": 100000, "process": {"rss_bytes": 1, "swap_bytes": 0},
      "host_available_bytes": 1024**3}, "thermal_guard"),
    ({"package_millicelsius": 70000, "process": {"rss_bytes": 1, "swap_bytes": 4096},
      "host_available_bytes": 1024**3}, "memory_guard"),
])
def test_independent_observation_stops_native_at_boundary(service, observation, code):
    app, client = service
    runtime = app.state.runtime
    runtime.backend.block = "prefill"
    result = []
    thread = Thread(target=lambda: result.append(post(client)))
    thread.start()
    assert runtime.backend.entered.wait(3)
    try:
        runtime.safety_stop(observation)
    finally:
        thread.join(6)
    last = read_events(result[0])[-1]
    assert last["event"] == "error" and last["data"]["error"]["code"] == code


def test_abandoned_round_publishes_no_tokens_or_acceptance():
    class Aborting(FakeDecoder):
        def advance(self):
            row = super().advance()
            return row | {"accepted":2, "proposed":3, "candidate_ids":[0,1,2],
                          "correction":1, "bonus":2, "first_rejected":2,
                          "stop":"aborted", "failure_code":"cache_exhaustion"}

    class Backend(FakeBackend):
        def make_decoder(self,_request,_scope):
            return Aborting(self)

    with TestClient(create_app(backend_factory=Backend),base_url=BASE) as client:
        client.get("/api/models")
        events = read_events(post(client))
        assert not any(e["event"]=="token" for e in events)
        info = next(e["data"] for e in events if e["event"]=="round")
        assert info["abandoned"] and info["accepted"] == 0 and info["emitted_ids"] == []
        assert info["correction"] is None and info["bonus"] is None
        assert all(info[name] is None for name in ("first_rejected", "target_frontier", "draft_frontier", "pending"))
        assert events[-1]["data"]["error"]["code"] == "cache_exhaustion"


def test_pinned_tokenizer_asset_reuses_verified_file(monkeypatch, tmp_path):
    import fetch_generation_config as assets

    expected = b'{"eos_token_id":[151643,151645]}'
    def no_transfer(*_args, **_kwargs):
        pytest.fail("a verified local asset must not be fetched")

    (tmp_path / "generation_config.json").write_bytes(expected)
    monkeypatch.setattr(assets, "urlopen", no_transfer)
    assert assets.fetch({}, tmp_path, "generation_config.json", hashlib.sha256(expected).hexdigest(), 100) == "verified existing"


def test_pinned_tokenizer_asset_does_not_publish_invalid_download(monkeypatch, tmp_path):
    import fetch_generation_config as assets

    path = tmp_path / "tokenizer.json"
    path.write_bytes(b"old bad asset")
    monkeypatch.setattr(assets, "urlopen", lambda *_args, **_kwargs: io.BytesIO(b"bad download"))
    entry = {"source_repo":"Qwen/test", "source_revision":"pinned"}
    data = b"expected"
    digest = hashlib.sha256(data).hexdigest()
    with pytest.raises(RuntimeError, match="pinned asset mismatch"):
        assets.fetch(entry, tmp_path, path.name, digest, 100)
    assert path.read_bytes() == b"old bad asset"
    monkeypatch.setattr(assets, "urlopen", lambda *_args, **_kwargs: io.BytesIO(data))
    assert assets.fetch(entry, tmp_path, path.name, digest, 100) == "verified download"
    assert path.read_bytes() == data


def test_native_typed_memory_error():
    with pytest.raises(tiger.MemoryAbort, match="ceiling"):
        tiger.MemoryReservation(2_000_000_000)


def test_resident_ceiling_observation_latches_admission(service):
    app, client = service
    app.state.runtime.safety_stop({"package_millicelsius": 70000, "host_available_bytes": 1024**3,
        "process": {"rss_bytes": 1, "peak_rss_bytes": 2_000_000_000, "swap_bytes": 0}})
    assert client.get("/health").json()["error"]["code"] == "memory_guard"
    assert post(client).json()["error"]["code"] == "memory_guard"


def test_idle_guard_readiness_waits_for_recovery():
    runtime = Runtime(Config(), FakeBackend)
    runtime.load()
    safe = {"package_millicelsius":70000, "host_available_bytes":2*1024**3,
            "process":{"rss_bytes":1,"swap_bytes":0}}
    try:
        runtime.safety_stop(safe | {"package_millicelsius":100000})
        assert runtime.readiness_error() == "thermal_guard"
        runtime.safety_stop(safe | {"package_millicelsius":74000})
        assert runtime.readiness_error() == "thermal_guard"
        runtime.safety_stop(safe)
        assert runtime.readiness_error() is None
        runtime.safety_stop(safe | {"process":{"rss_bytes":1,"swap_bytes":4096}})
        assert runtime.readiness_error() == "memory_guard"
        runtime.safety_stop(safe | {"host_available_bytes":768*1024**2})
        assert runtime.readiness_error() == "memory_guard"
        runtime.safety_stop(safe)
        assert runtime.readiness_error() is None
    finally:
        runtime.shutdown().result(timeout=2)
        runtime.executor.shutdown()


def test_actual_native_dual_http_speculation_and_equivalence():
    from browser_native import SyntheticBrowserBackend

    app = create_app(Config(profile="dual", page_size=8), SyntheticBrowserBackend)
    with TestClient(app, base_url=BASE) as client:
        assert client.get("/api/models").is_success
        request = {"messages":[{"role":"user","content":"abcdefghijklmnop"}], "max_new_tokens":3,
                   "mode":"speculative", "k":2,"schedule":"delayed"}
        result = read_events(client.post("/api/benchmark/compare",
            json={"request":request,"comparison":"decode"},headers=HEADERS))
        assert result[-1]["event"] == "completed", result[-1]
        assert result[-1]["data"]["token_ids_equal"]
        native = [e["data"] for e in result if e["event"] == "round" and e["data"]["trial"] == "speculative"]
        assert any(r["candidate_ids"] for r in native)
        assert any(r["first_rejected"] is not None for r in native)


def test_experimental_int8_http_policy_and_actual_projection_telemetry():
    from browser_native import SyntheticBrowserBackend

    app = create_app(Config(profile="target", page_size=8), SyntheticBrowserBackend)
    with TestClient(app, base_url=BASE) as client:
        assert client.get("/api/models").is_success
        payload = PROMPT | {"activation_policy":"int8_vnni"}
        assert post(client, payload).json()["error"]["code"] == "unsupported_configuration"
        serial = payload | {"prefill_policy":"serial"}
        assert post(client, serial | {"mode":"lookup"}).status_code == 422
        events = read_events(post(client, serial))
        assert events[-1]["event"] == "completed"
        native = events[-1]["data"]["metrics"]["native"]
        assert native["activation_policy"] == "int8_vnni"
        assert native["activation_workspace_bytes"] > 0 and native["vnni_projections"] > 0


def test_recorded_study_links_serve_reviewed_artifacts(service):
    _, client = service
    evidence = client.get("/api/evidence").json()
    for key, url in {
        "speculation": "/api/evidence/source",
        "prefix": "/api/evidence/study/prefix",
        "negative": "/api/evidence/study/speculation-cost",
    }.items():
        response = client.get(url)
        assert response.status_code == 200
        assert hashlib.sha256(response.content).hexdigest() == evidence[key]["source"]["sha256"]
    assert client.get("/api/evidence/study/unknown").status_code == 404
