"""Loopback-only FastAPI serving for the native TigerInfer workbench."""

import argparse
import asyncio
from collections import OrderedDict
from contextlib import asynccontextmanager, suppress
import json
import re
from secrets import token_hex
from time import monotonic

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import ValidationError
from starlette.datastructures import MutableHeaders
from starlette.requests import ClientDisconnect

from download_models import ROOT
from service_contract import BODY_LIMIT, EVENT_VERSION, TERMINAL, Comparison, Generation, ServiceError
from serving import Config, NativeBackend, Runtime, elapsed, observe, temperature_paths

COOKIE = "tiger_scope"
LOOPBACK_HOST = re.compile(r"(?:127\.0\.0\.1|localhost)(?::[0-9]{1,5})?")
ASSETS = ROOT / "py" / "workbench"


class Scopes:
    def __init__(self, limit):
        self.limit = limit
        self.scopes = OrderedDict()

    def get(self, request, create=False):
        scope = request.cookies.get(COOKIE)
        if scope in self.scopes:
            self.scopes.move_to_end(scope)
            return scope, False
        if not create:
            raise ServiceError("scope_required")
        scope = token_hex(16)
        self.scopes[scope] = True
        if len(self.scopes) > self.limit:
            active = request.app.state.runtime.active
            expired = next(key for key in self.scopes if not active or key != active.scope)
            del self.scopes[expired]
        return scope, True


async def body(request, model):
    length = request.headers.get("content-length")
    if length is not None:
        if not length.isascii() or not length.isdecimal() or len(length) > 10:
            raise ServiceError("invalid_request")
        if int(length) > BODY_LIMIT:
            raise ServiceError("request_too_large")
    if request.headers.get("content-type", "").split(";", 1)[0].lower() != "application/json":
        raise ServiceError("invalid_request")
    data = bytearray()
    try:
        async with asyncio.timeout(5):
            async for chunk in request.stream():
                if len(chunk) > BODY_LIMIT - len(data):
                    raise ServiceError("request_too_large")
                data.extend(chunk)
        return model.model_validate_json(data)
    except (ValidationError, ValueError, TimeoutError, RecursionError, ClientDisconnect):
        raise ServiceError("invalid_request") from None


class EventStream(Response):
    media_type = "text/event-stream"

    def __init__(self, runtime, job):
        self.runtime, self.job = runtime, job
        super().__init__(content=None, headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
        self.raw_headers = [(key, value) for key, value in self.raw_headers if key != b"content-length"]

    async def __call__(self, scope, receive, send):
        # Watch ASGI disconnect independently of token arrival and blocked writes.
        async def listen():
            while (await receive())["type"] != "http.disconnect":
                pass

        watcher = asyncio.create_task(listen())
        sender = asyncio.create_task(self.send_events(send))
        try:
            done, _ = await asyncio.wait((watcher, sender), return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        except (OSError, TimeoutError):
            pass
        finally:
            self.runtime.release(self.job)
            for task in (watcher, sender):
                task.cancel()
            await asyncio.gather(watcher, sender, return_exceptions=True)

    async def send_events(self, send):
        async def transmit(message):
            async with asyncio.timeout(self.runtime.config.delivery_seconds):
                await send(message)

        await transmit({"type": "http.response.start", "status": 200, "headers": self.raw_headers})
        seq = 0
        heartbeat = monotonic()
        while True:
            item = self.job.pop()
            if item is None:
                if monotonic() - heartbeat >= 3:
                    await transmit({"type": "http.response.body", "body": b": waiting for native boundary\n\n",
                                    "more_body": True})
                    heartbeat = monotonic()
                await asyncio.sleep(.025)
                continue
            kind, data = item
            seq += 1
            envelope = {"version": EVENT_VERSION, "request_id": self.job.id, "seq": seq,
                        "event": kind, "data": data}
            wire = f"id: {seq}\nevent: {kind}\ndata: {json.dumps(envelope, ensure_ascii=True, allow_nan=False)}\n\n"
            terminal = kind in TERMINAL
            await transmit({"type": "http.response.body", "body": wire.encode(), "more_body": not terminal})
            if terminal:
                return


class LocalOnly:
    security = {
        "Cache-Control": "no-store",
        "Content-Security-Policy": "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'",
        "X-Content-Type-Options": "nosniff",
        "Referrer-Policy": "no-referrer",
    }

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request = Request(scope, receive=receive)
        host = request.headers.get("host", "")
        origin = request.headers.get("origin")
        forbidden = (not request.client or request.client.host not in {"127.0.0.1", "::1"} or
                     not LOOPBACK_HOST.fullmatch(host) or bool(origin and origin != f"http://{host}"))
        if request.method == "POST":
            forbidden = (forbidden or request.headers.get("x-tiger-client") != "workbench" or
                         request.headers.get("sec-fetch-site") in {"cross-site", "same-site"})
        if forbidden:
            response = JSONResponse({"error": ServiceError("forbidden").public()}, 403)
            await response(scope, receive, send)
            return

        async def secured_send(message):
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message).update(self.security)
            await send(message)

        await self.app(scope, receive, secured_send)


def create_app(config=Config(), backend_factory=NativeBackend):
    scopes = Scopes(config.scope_limit)

    async def scoped_body(request, model):
        scopes.get(request)
        spec = await body(request, model)
        # Body reads yield to other clients, including scope-creating GETs.
        return scopes.get(request)[0], spec

    @asynccontextmanager
    async def lifespan(app):
        runtime = Runtime(config, backend_factory)
        app.state.runtime = runtime
        paths = tuple(temperature_paths())

        async def sample():
            peak = None
            while True:
                reading = observe(paths)
                current = reading["package_millicelsius"]
                if current is not None:
                    peak = current if peak is None else max(peak, current)
                app.state.observation = monotonic(), reading | {"service_sampled_peak_millicelsius": peak}
                runtime.safety_stop(reading)
                await asyncio.sleep(.75)

        monitor = asyncio.create_task(sample())
        try:
            await asyncio.wrap_future(runtime.executor.submit(runtime.load))
            yield
        finally:
            monitor.cancel()
            with suppress(asyncio.CancelledError):
                await monitor
            await asyncio.shield(asyncio.wrap_future(runtime.shutdown()))
            runtime.executor.shutdown(wait=True)

    app = FastAPI(title="TigerInfer", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.exception_handler(ServiceError)
    async def public_error(_request, error):
        return JSONResponse({"error": error.public()}, error.status)

    @app.exception_handler(Exception)
    async def unexpected_error(_request, _error):
        return JSONResponse({"error": ServiceError("internal_inference").public()}, 500)

    app.add_middleware(LocalOnly)

    @app.get("/")
    async def workbench():
        return FileResponse(ASSETS / "index.html", media_type="text/html")

    @app.get("/favicon.ico")
    async def favicon():
        return Response(status_code=204)

    @app.get("/workbench.css")
    async def stylesheet():
        return FileResponse(ASSETS / "workbench.css", media_type="text/css")

    @app.get("/workbench.js")
    async def script():
        return FileResponse(ASSETS / "workbench.js", media_type="text/javascript")

    @app.get("/api/evidence")
    async def evidence():
        return FileResponse(ASSETS / "recorded-evidence.json", media_type="application/json")

    @app.get("/api/evidence/source")
    async def evidence_source():
        return FileResponse(ROOT / "reports/benchmarks/paged-cache/paired-speculation-final.json",
                            media_type="application/json")

    @app.get("/api/evidence/study/{study}")
    async def evidence_study(study: str):
        files = {
            "prefix": "streaming-http/http-target-retry.json",
            "speculation-cost": "speculative-decoding/avx2-code-k2-pairs.json",
        }
        if study not in files:
            raise ServiceError("not_found")
        return FileResponse(ROOT / "reports/benchmarks" / files[study], media_type="application/json")

    @app.get("/api/evidence/benchmark/{engine}")
    async def evidence_benchmark(engine: str):
        if engine not in ("llama", "tiger-avx2", "tiger-avx512"):
            raise ServiceError("not_found")
        path = ROOT / "reports/benchmarks/cpu-comparison" / f"{engine}-draft.json"
        if not path.is_file():
            raise ServiceError("not_found")
        return FileResponse(path, media_type="application/json")

    @app.get("/health")
    async def health(request: Request):
        rt = request.app.state.runtime
        if error := rt.readiness_error():
            return JSONResponse({"ready": False, "api_version": EVENT_VERSION,
                                 "error": ServiceError(error).public()}, 503)
        return {"ready": True, "api_version": EVENT_VERSION, "profile": config.profile}

    @app.get("/api/models")
    async def models(request: Request):
        rt = request.app.state.runtime
        if rt.catalog is None:
            raise ServiceError("service_not_ready")
        scope, created = scopes.get(request, create=True)
        response = JSONResponse(rt.catalog | {"api_version": EVENT_VERSION, "profile": config.profile,
                                               "page_size": config.page_size})
        if created:
            response.set_cookie(COOKIE, scope, httponly=True, samesite="strict")
        return response

    @app.get("/api/metrics")
    async def metrics(request: Request):
        rt = request.app.state.runtime
        age, observation = request.app.state.observation
        # Read each published tuple once. A writer replaces the whole snapshot.
        cache = rt.cache_snapshot
        job = rt.active
        scope = request.cookies.get(COOKIE)
        own = job if job and job.scope == scope and scope in scopes.scopes else None
        published = own.snapshot if own else None
        return {"api_version": EVENT_VERSION, "ready": rt.readiness_error() is None,
                "worker_busy": job is not None or rt.admin,
                "system": observation | {"age_ms": elapsed(age), "source": "Linux procfs and thermal sysfs"},
                "cache": {"scope": "whole_pool_aggregate", "age_ms": elapsed(cache[0]), "models": cache[1]} if cache else None,
                "request": ({"request_id": own.id, "snapshot": published[1], "age_ms": elapsed(published[0])}
                            if published else None)}

    @app.post("/api/generate")
    async def generate(request: Request):
        start = monotonic()
        scope, spec = await scoped_body(request, Generation)
        rt = request.app.state.runtime
        return EventStream(rt, rt.submit(scope, spec, start=start))

    @app.post("/api/generate/{request_id}/cancel")
    async def cancel(request: Request, request_id: str):
        if not re.fullmatch("[0-9a-f]{32}", request_id):
            raise ServiceError("not_found")
        request.app.state.runtime.cancel(scopes.get(request)[0], request_id)
        return JSONResponse({"status": "cancelling"}, 202)

    @app.post("/api/cache/clear")
    async def clear(request: Request):
        entries = await asyncio.shield(asyncio.wrap_future(request.app.state.runtime.clear(scopes.get(request)[0])))
        return {"cleared_entries": entries, "scope": "this_browser_session"}

    @app.post("/api/benchmark/compare")
    async def compare(request: Request):
        start = monotonic()
        scope, spec = await scoped_body(request, Comparison)
        rt = request.app.state.runtime
        return EventStream(rt, rt.submit(scope, spec.request, spec, start=start))

    return app


def main():
    import uvicorn
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000, choices=range(1024, 65536), metavar="1024..65535")
    parser.add_argument("--profile", choices=("target", "draft", "dual", "coder"), default="target")
    parser.add_argument("--page-size", type=int, choices=(8, 16, 32), default=16)
    parser.add_argument("--pause", type=int, choices=range(76000, 84001), default=84000, metavar="76000..84000")
    parser.add_argument("--context-capacity", type=int, choices=(1024, 2048), default=1024)
    args = parser.parse_args()
    parser_context = args.context_capacity
    if args.profile == "dual" and parser_context != 1024:
        parser.error("the dual profile supports only 1024 positions")
    uvicorn.run(create_app(Config(profile=args.profile, page_size=args.page_size, pause=args.pause,
                                  context_capacity=parser_context)),
                host="127.0.0.1", port=args.port, workers=1, reload=False, http="h11",
                h11_max_incomplete_event_size=16384, limit_concurrency=16, proxy_headers=False,
                timeout_keep_alive=3, timeout_graceful_shutdown=5, access_log=False, ws="none")


if __name__ == "__main__":
    main()
