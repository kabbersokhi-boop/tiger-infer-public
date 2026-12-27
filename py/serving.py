"""Single-owner inference runtime. All native work except atomic cancel is worker-owned."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import logging
from pathlib import Path
from secrets import token_hex
from threading import Condition, Lock
from time import monotonic

import numpy as np
from tokenizers.decoders import DecodeStream

import _tiger_core as tiger
from download_models import MODEL_REGISTRY, ROOT, verify_weights
from generate import ChatTokenizer
from hardware_probe import memory, read_optional, swap
from service_contract import RSS_LIMIT, ServiceError

LOG = logging.getLogger("tigerinfer")
CACHE_FIELDS = (
    "page_size", "capacity_pages", "allocated_pages", "free_pages", "active_private_pages",
    "shared_pages", "cached_inactive_pages", "active_references", "cached_references", "pool_bytes",
    "occupied_bytes", "resident_bytes", "logical_kv_bytes", "prefix_hits", "prefix_misses",
    "evicted_entries", "suffix_pages_reclaimed", "cow_pages", "prefix_entries",
    "reused_tokens", "recomputed_tokens",
    "active_committed_tail_bytes", "prefix_lookup_ms", "allocations", "releases",
)
TIMING_FIELDS = ("draft_sync_ms", "proposal_ms", "verification_ms", "reconciliation_ms", "target_only_ms")
ROUND_FIELDS = (
    "round", "source", "fallback_reason", "selected_k", "proposed", "accepted", "candidate_ids",
    "first_rejected", "emitted_ids", "target_frontier", "draft_frontier", "pending", "correction",
    "bonus", "target_forwards", "draft_forwards", "verification_rows", "verification_policy",
    "wall_ms", "cooldown_ms", *TIMING_FIELDS,
)
NATIVE_ERRORS = {
    tiger.Cancelled: "request_cancelled",
    tiger.ThermalAbort: "thermal_guard",
    tiger.MemoryAbort: "memory_guard",
    tiger.CacheExhausted: "cache_exhaustion",
    MemoryError: "memory_guard",
}


def elapsed(start):
    return (monotonic() - start) * 1000


def temperature_paths():
    for zone in Path("/sys/class/thermal").glob("thermal_zone*"):
        if read_optional(zone / "type") in {"x86_pkg_temp", "TCPU"}:
            yield zone / "temp"
    for label in Path("/sys/class/hwmon").glob("hwmon*/temp*_label"):
        if (read_optional(label) or "").startswith("Package id "):
            yield label.with_name(label.name.replace("_label", "_input"))


def observe(paths):
    readings = []
    for path in paths:
        raw = read_optional(path)
        if raw and raw.isdecimal() and 0 < int(raw) < 150_000:
            readings.append(int(raw))
    try:
        proc = tiger.process_memory()
    except RuntimeError:
        proc = None
    try:
        available, counters = memory().get("MemAvailable"), swap()
    except (OSError, ValueError):
        available, counters = None, None
    return {"process": proc, "host_available_bytes": available, "host_swap_pages": counters,
            "package_millicelsius": max(readings, default=None), "rss_limit_bytes": RSS_LIMIT}


@dataclass(frozen=True)
class Config:
    profile: str = "target"
    page_size: int = 16
    prefix_entries: int = 8
    pause: int = 84000
    scope_limit: int = 32
    delivery_limit: int = 16
    delivery_seconds: float = 2.0
    context_capacity: int = 1024

    def __post_init__(self):
        if (self.profile not in {"target", "draft", "dual", "coder"} or self.page_size not in {8, 16, 32} or
                not 1 <= self.prefix_entries <= 32 or not 76000 <= self.pause <= 84000 or
                not 2 <= self.scope_limit <= 64 or not 1 <= self.delivery_limit <= 32 or
                not 0 < self.delivery_seconds <= 5 or self.context_capacity not in (1024, 2048) or
                (self.profile == "dual" and self.context_capacity != 1024)):
            raise ValueError("invalid bounded serving configuration")


class NativeBackend:
    def __init__(self, config):
        self.placement = tiger.runtime_info()
        self.hardware = tiger.hardware()
        self.models, self.runtimes = {}, {}
        self.startup = {}
        self.context_capacity = config.context_capacity
        self.profile = config.profile
        paths = list(temperature_paths())
        self.startup["before_models"] = observe(paths)
        reserve = tiger.MemoryReservation(16 * 1024**2)
        self.serving_reservation = reserve
        for key in ("target", "draft") if config.profile == "dual" else (config.profile,):
            start = monotonic()
            guard = tiger.WorkGuard(pause_millicelsius=config.pause)
            guard.check()
            path = ROOT / "models" / MODEL_REGISTRY[key]["filename"]
            verify_weights(path, MODEL_REGISTRY[key], guard)
            self.models[key] = tiger.Model(str(path), guard_pause_millicelsius=config.pause)
            self.runtimes[key] = tiger.CacheRuntime(self.models[key], config.page_size,
                                                   prefix_entries=config.prefix_entries,
                                                   context_capacity=config.context_capacity)
            self.startup[key] = {"load_and_verify_ms": elapsed(start), "guard": self.models[key].load_guard()}
        self.tokenizer = ChatTokenizer("target" if config.profile == "dual" else config.profile)
        for model in self.models.values():
            self.tokenizer.verify_mask(model)
        self.stop = np.array(sorted(self.tokenizer.stop), np.uint32)
        self.pause = config.pause
        self.startup["loaded"] = observe(paths)

    def catalog(self):
        return {"models": {key: dict(label=MODEL_REGISTRY[key]["label"],
                                     quantization="Q4_0", context=self.context_capacity) for key in self.models},
                "kernels": ["auto", "scalar"] + [isa for isa in ("avx2", "avx512") if self.hardware[isa]],
                "hardware": self.hardware,
                "activation_policies": ["fp32", "int8_vnni"] if self.hardware["vnni"] and self.profile != "coder" else ["fp32"],
                "placement": self.placement, "startup": self.startup,
                "serving_pause_millicelsius": self.pause}

    def encode(self, request):
        return self.tokenizer.encode([m.model_dump() for m in request.messages])

    def make_decoder(self, request, scope):
        dual = request.mode in ("speculative", "adaptive")
        paged = request.kv_backend == "paged"
        return tiger.Decoder(self.models[request.model], self.models["draft"] if dual else None, self.stop,
                             context_capacity=request.context, limit=request.max_new_tokens, kernel=request.kernel,
                             mode=request.mode, k=request.k, schedule=request.schedule, verify=request.verify,
                             temperature=request.temperature, seed=request.seed, prefix_cache=request.prefix_cache,
                             target_runtime=self.runtimes[request.model] if paged else None,
                             draft_runtime=self.runtimes["draft"] if paged and dual else None,
                             prefill_policy=request.prefill_policy, cache_namespace=scope,
                             guard_pause_millicelsius=self.pause, activation_policy=request.activation_policy)

    def stream_text(self):
        stream = DecodeStream(skip_special_tokens=True)
        return lambda token: stream.step(self.tokenizer.tokenizer, token) or ""

    def decode_text(self, tokens):
        return self.tokenizer.tokenizer.decode(tokens, skip_special_tokens=True)

    def caches(self):
        result = {}
        for key, runtime in self.runtimes.items():
            native = runtime.cache_metrics()
            # Only whole-pool aggregate occupancy is published. Never expose
            # physical slot identities, scope membership or token keys.
            result[key] = {field: native[field] for field in CACHE_FIELDS}
        return result

    def clear(self, scope):
        return sum(runtime.clear_namespace(scope) for runtime in self.runtimes.values())

    def close(self):
        self.runtimes.clear()
        self.models.clear()
        self.tokenizer = None
        self.serving_reservation = None


class Job:
    def __init__(self, scope, limits, start=None):
        self.id = token_hex(16)
        self.scope = scope
        self.start = monotonic() if start is None else start
        self.cv = Condition()
        self.events = deque()
        self.capacity = limits.delivery_limit
        self.timeout = limits.delivery_seconds
        self.terminal = None
        self.final_text_event = None
        self.partial = None
        self.finished = False
        self.detached = False
        self.reason = None
        self.decoder = None
        self.snapshot = None

    def cancel(self, reason="request_cancelled", disconnect=False):
        with self.cv:
            if disconnect:
                self.detached = True
                self.events.clear()
            accepted = not self.finished and self.reason is None
            if accepted:
                self.reason = reason
                if self.decoder is not None:
                    self.decoder.cancel()
            self.cv.notify_all()
            return accepted

    def check(self):
        with self.cv:
            if self.reason:
                raise ServiceError(self.reason)

    def install(self, decoder):
        with self.cv:
            if self.reason:
                raise ServiceError(self.reason)
            self.decoder = decoder

    def uninstall(self):
        with self.cv:
            self.decoder = None

    def push(self, kind, **data):
        with self.cv:
            if kind == "request_started" and not self.detached:
                self.events.append((kind, data))
                return
            deadline = monotonic() + self.timeout
            while len(self.events) >= self.capacity and not self.reason:
                remaining = deadline - monotonic()
                if remaining <= 0:
                    self.reason = "slow_consumer"
                    break
                self.cv.wait(remaining)
            if self.reason:
                raise ServiceError(self.reason)
            self.events.append((kind, data))

    def pop(self):
        with self.cv:
            if self.events:
                value = self.events.popleft()
                self.cv.notify_all()
                return value
            if self.final_text_event:
                value, self.final_text_event = self.final_text_event, None
                return value
            if self.terminal:
                value, self.terminal = self.terminal, None
                return value

    def flush_after_failure(self, label, prefix, final):
        with self.cv:
            if not self.detached and final.startswith(prefix) and final != prefix:
                self.final_text_event = "token", {"trial": label, "token_id": None, "text": final[len(prefix):]}

    def finalize(self, kind, **data):
        with self.cv:
            if self.reason and (kind == "completed" or data.get("error", {}).get("code") in
                                {"request_cancelled", "slow_consumer"}):
                kind = "cancelled" if self.reason in {"request_cancelled", "slow_consumer"} else "error"
                previous = data.get("error", {})
                data["error"] = previous | ServiceError(self.reason).public()
            self.finished = True
            if not self.detached:
                self.terminal = kind, data
            self.cv.notify_all()


class Runtime:
    """One bounded executor submission, including administrative cache operations."""

    def __init__(self, config, backend_factory=NativeBackend):
        self.config, self.factory = config, backend_factory
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tiger-inference")
        self.lock = Lock()
        self.active = None
        self.closing = False
        self.admin = False
        self.backend = None
        self.catalog = None
        self.cache_snapshot = None
        self.failure = None
        self.ceiling_observed = False
        self.resource_block = None
        self.resume_millicelsius = min(config.pause - 10000, 76000)

    def load(self):
        try:
            self.backend = self.factory(self.config)
            self.catalog = self.backend.catalog()
            self.refresh()
        except Exception as error:
            self.failure = NATIVE_ERRORS.get(type(error), "service_not_ready")
            LOG.error("startup failed (%s)", self.failure)
            self.close_backend()

    def refresh(self):
        self.cache_snapshot = monotonic(), self.backend.caches()

    def close_backend(self):
        self.catalog = None
        if self.backend:
            self.backend.close()
            self.backend = None
        self.cache_snapshot = None

    def _readiness_error_locked(self):
        if self.ceiling_observed:
            return "memory_guard"
        if self.closing or self.catalog is None:
            return self.failure or "service_not_ready"
        return self.resource_block

    def readiness_error(self):
        with self.lock:
            return self._readiness_error_locked()

    def submit(self, scope, request, comparison=None, start=None):
        with self.lock:
            if error := self._readiness_error_locked():
                raise ServiceError(error)
            if self.active or self.admin:
                raise ServiceError("active_request")
            trials = comparison.trials() if comparison else [(None, request)]
            for _, r in trials:
                r.check_policies(self.catalog)
            job = Job(scope, self.config, start)
            self.active = job
            self.executor.submit(self.work, job, trials, comparison.comparison if comparison else None)
            return job

    def release(self, job):
        job.cancel(disconnect=True)
        with self.lock:
            if job.finished and self.active is job:
                self.active = None

    def cancel(self, scope, request_id):
        with self.lock:
            job = self.active
            if not job or job.scope != scope or job.id != request_id:
                raise ServiceError("not_found")
            if not job.cancel():
                raise ServiceError("not_found")

    def clear(self, scope):
        with self.lock:
            if not self.catalog or self.closing:
                raise ServiceError("service_not_ready")
            if self.active or self.admin:
                raise ServiceError("active_request")
            self.admin = True
            return self.executor.submit(self.clear_on_worker, scope)

    def clear_on_worker(self, scope):
        try:
            total = self.backend.clear(scope)
            self.refresh()
            return total
        finally:
            with self.lock:
                self.admin = False

    def safety_stop(self, observation):
        # Sampled independently of native work. This path only signals
        # cancellation, and native guard checks retain their own thresholds.
        process = observation["process"]
        current = observation["package_millicelsius"]
        available = observation["host_available_bytes"]
        with self.lock:
            if process is not None and max(process["rss_bytes"], process.get("peak_rss_bytes", 0)) >= RSS_LIMIT:
                self.ceiling_observed = True
            job = self.active
            snapshot = job.snapshot if job else None
            native = snapshot[1].get("native", {}) if snapshot else {}
            self.resume_millicelsius = min(self.resume_millicelsius,
                                           native.get("guard_resume_millicelsius", self.resume_millicelsius))
            if (process is None or available is None or self.ceiling_observed or
                    process["swap_bytes"] or available < 512 * 1024**2):
                self.resource_block = "memory_guard"
                if job:
                    job.cancel("memory_guard")
            elif current is None or current >= native.get("guard_abort_millicelsius", 100000):
                self.resource_block = "thermal_guard"
                if job:
                    job.cancel("thermal_guard")
            elif (not job and available >= 1024 * 1024**2 and
                  current < self.resume_millicelsius):
                self.resource_block = None

    def shutdown(self):
        with self.lock:
            self.closing = True
            if self.active:
                self.active.cancel("request_cancelled", disconnect=True)
            return self.executor.submit(self.close_backend)

    def work(self, job, trials, comparison):
        isolated = token_hex(16) if comparison == "prefix" else job.scope
        data = {}
        terminal = "completed"
        results = []
        try:
            job.push("request_started", comparison=comparison, trial_labels=[label for label, _ in trials])
            job.check()
            tick = monotonic()
            prompt = self.backend.encode(trials[0][1])
            tokenize_ms = elapsed(tick)
            for label, request in trials:
                if len(prompt) + request.max_new_tokens > request.context or len(prompt) == 0:
                    raise ServiceError("context_limit", prompt_tokens=len(prompt), context=request.context,
                                       output_budget=request.max_new_tokens)
                if comparison == "prefix" and len(prompt) <= self.config.page_size:
                    raise ServiceError("unsupported_configuration", prompt_tokens=len(prompt),
                                       minimum_prompt_tokens=self.config.page_size + 1)
                result = self.trial(job, isolated, label, request, prompt, tokenize_ms)
                results.append(result)
            if comparison:
                data["comparison"] = comparison
                data["single_trial_per_variant"] = True
                data["token_ids_equal"] = results[0]["token_ids"] == results[1]["token_ids"]
                data["trials"] = results
            else:
                data.update(results[0])
        except ServiceError as error:
            terminal = "cancelled" if error.code in {"request_cancelled", "slow_consumer"} else "error"
            data = {"error": error.public(), "trials": results}
        except Exception as error:
            code = NATIVE_ERRORS.get(type(error), "internal_inference")
            terminal = "cancelled" if code == "request_cancelled" else "error"
            data = {"error": ServiceError(code).public(), "trials": results}
        finally:
            try:
                if comparison == "prefix":
                    self.backend.clear(isolated)
                self.refresh()
            except Exception:
                LOG.error("post-request cache observation failed")
            if terminal != "completed" and job.snapshot is not None:
                data["metrics"] = job.snapshot[1]
            if terminal != "completed" and job.partial is not None:
                data["partial"] = job.partial
            with self.lock:
                code = data.get("error", {}).get("code")
                if code in {"thermal_guard", "memory_guard"}:
                    self.resource_block = code
                job.finalize(terminal, **data, elapsed_ms=elapsed(job.start))
                if job.detached and self.active is job:
                    self.active = None

    def publish(self, job, label, request, decoder, tokenize_ms, **fields):
        native = decoder.metrics()  # Only the inference worker, at a completed native boundary.
        if native["proposed"] == 0:
            native["acceptance_rate"] = None
        if not native["emitted"]:
            native["time_to_first_token_ms"] = None
        if native["peak_millicelsius"] < 0:
            native["peak_millicelsius"] = None
        self.refresh()
        kernel = request.kernel
        if kernel == "auto":
            kernel = "avx2" if "avx2" in self.catalog["kernels"] else "scalar"
        snapshot = {"trial": label, "requested_mode": request.mode,
                    "isa": kernel, "tokenization_ms": tokenize_ms,
                    "elapsed_ms": elapsed(job.start), "native": native, **fields}
        job.snapshot = monotonic(), snapshot
        return snapshot

    def trial(self, job, scope, label, request, prompt, tokenize_ms):
        job.check()
        start = monotonic()
        decoder = self.backend.make_decoder(request, scope)
        tokens, chunks = [], []
        first_token, trial_first_token, first_text = None, None, None
        stages = dict.fromkeys(TIMING_FIELDS, 0.0)
        stream_text = self.backend.stream_text()
        try:
            job.install(decoder)
            job.push("prefill_started", trial=label, prompt_tokens=len(prompt), tokenization_ms=tokenize_ms,
                     model=request.model, context=request.context, output_budget=request.max_new_tokens,
                     remaining_context=request.context - len(prompt) - request.max_new_tokens)
            decoder.begin(prompt)
            snap = self.publish(job, label, request, decoder, tokenize_ms, prompt_tokens=len(prompt))
            job.push("prefill_completed", **snap)
            while True:
                job.check()
                row = decoder.advance()
                abandoned = row["stop"] == "aborted"
                ids = [] if abandoned else row["emitted_ids"]
                if ids and first_token is None:
                    arrival = monotonic()
                    first_token = (arrival - job.start) * 1000
                    trial_first_token = (arrival - start) * 1000
                round_data = {field: row[field] for field in ROUND_FIELDS}
                first_rejected = None if abandoned else row["first_rejected"]
                if abandoned:
                    round_data.update(first_rejected=None, target_frontier=None, draft_frontier=None, pending=None)
                round_data.update(abandoned=abandoned, accepted=0 if abandoned else row["accepted"],
                                  discarded_suffix_ids=[] if first_rejected is None else row["candidate_ids"][first_rejected + 1:],
                                  emitted_ids=ids, correction=None if abandoned else row["correction"],
                                  bonus=None if abandoned else row["bonus"])
                for field in TIMING_FIELDS:
                    stages[field] += row[field]
                if abandoned:
                    # Give the active client diagnostics even when cancellation
                    # prevented ordinary queue publication.
                    job.snapshot = monotonic(), {"trial": label, "abandoned_round": round_data}
                    try:
                        job.push("round", trial=label, **round_data)
                    except ServiceError:
                        pass
                    error = ServiceError(row.get("failure_code") or "internal_inference",
                                         abandoned_round=round_data)
                    raise error
                job.push("round", trial=label, **round_data)
                for token in ids:
                    chunk = stream_text(token)
                    job.push("token", trial=label, token_id=token, text=chunk)
                    tokens.append(token)
                    chunks.append(chunk)
                    if chunk and first_text is None:
                        first_text = elapsed(job.start)
                effective = {"draft": request.mode, "lookup": "lookup", "target": "serial"}[row["source"]]
                snap = self.publish(job, label, request, decoder, tokenize_ms, prompt_tokens=len(prompt),
                                    effective_mode=effective, effective_k=row["proposed"], selected_k=row["selected_k"],
                                    fallback_reason=row["fallback_reason"], first_token_ms=first_token,
                                    first_text_ms=first_text, stages_ms=stages.copy())
                job.push("telemetry", **snap)
                if row["stop"] != "running":
                    break
            text = self.backend.decode_text(tokens)
            streamed = "".join(chunks)
            if not text.startswith(streamed):
                raise ServiceError("internal_inference")
            if text != streamed:
                job.push("token", trial=label, token_id=None, text=text[len(streamed):])
                if first_text is None:
                    first_text = elapsed(job.start)
            return {"label": label, "token_ids": tokens, "text": text, "metrics": snap | {
                "first_text_ms": first_text, "trial_wall_ms": elapsed(start),
                "trial_first_token_ms": trial_first_token,
                "cache": self.cache_snapshot[1],
                "process": tiger.process_memory()}}
        except Exception:
            if tokens:
                partial = self.backend.decode_text(tokens)
                streamed = "".join(chunks)
                job.flush_after_failure(label, streamed, partial)
                if not partial.startswith(streamed):
                    partial = streamed
                job.partial = {"trial": label, "text": partial, "token_ids": tokens}
            last = job.snapshot[1] if job.snapshot else {}
            try:
                self.publish(job, label, request, decoder, tokenize_ms, prompt_tokens=len(prompt),
                             first_token_ms=first_token, first_text_ms=first_text,
                             stages_ms=stages.copy(), abandoned_round=last.get("abandoned_round"))
            except Exception:
                LOG.error("terminal native snapshot unavailable")
            raise
        finally:
            job.uninstall()
            del decoder
