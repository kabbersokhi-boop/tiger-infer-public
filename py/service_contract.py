"""Version 1 request bounds and public error vocabulary."""

from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

BODY_LIMIT = 16_384
RSS_LIMIT = 2_000_000_000
EVENT_VERSION = 1
TERMINAL = frozenset({"completed", "cancelled", "error"})

ERRORS = {
    "invalid_request": (422, "The request does not match the workbench input schema."),
    "request_too_large": (413, "The request body exceeds 16 KiB."),
    "context_limit": (422, "The encoded prompt and requested output exceed the context capacity."),
    "unsupported_configuration": (422, "This execution configuration is unavailable."),
    "service_not_ready": (503, "The local inference runtime is unavailable."),
    "active_request": (409, "The inference worker is occupied."),
    "request_cancelled": (409, "The request was cancelled."),
    "slow_consumer": (409, "The output consumer exceeded the bounded delivery window."),
    "cache_exhaustion": (503, "The paged cache could not acquire the requested slots."),
    "memory_guard": (503, "Inference stopped at the memory or swap guard."),
    "thermal_guard": (503, "Inference stopped at the thermal guard or lost sensor telemetry."),
    "internal_inference": (500, "The inference operation failed."),
    "scope_required": (403, "Open the workbench or request the model catalog to establish a browser scope."),
    "not_found": (404, "The request is no longer active for this browser scope."),
    "forbidden": (403, "This operation requires a local same-origin workbench client."),
}


class ServiceError(RuntimeError):
    def __init__(self, code, **details):
        self.code = code
        self.status, self.message = ERRORS[code]
        self.details = details
        super().__init__(self.message)

    def public(self):
        return {"code": self.code, "message": self.message, **self.details}


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    role: Literal["system", "user", "assistant"]
    content: Annotated[str, Field(min_length=1, max_length=2048)]


class Generation(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    messages: Annotated[list[Message], Field(min_length=1, max_length=8)]
    model: Literal["target", "draft", "coder"] = "target"
    mode: Literal["serial", "speculative", "adaptive", "lookup"] = "serial"
    kernel: Literal["auto", "scalar", "avx2", "avx512"] = "auto"
    activation_policy: Literal["fp32", "int8_vnni"] = "fp32"
    k: Annotated[int, Field(ge=1, le=8)] = 4
    kv_backend: Literal["paged", "contiguous"] = "paged"
    prefill_policy: Literal["batched", "serial"] = "batched"
    prefix_cache: bool = False
    temperature: Annotated[float, Field(ge=0, le=2, allow_inf_nan=False)] = 0.0
    seed: Annotated[int, Field(ge=0, le=2**53 - 1)] = 0
    max_new_tokens: Annotated[int, Field(ge=1, le=64)] = 16
    context: Annotated[int, Field(ge=2, le=2048)] = 1024
    schedule: Literal["eager", "delayed"] = "eager"
    verify: Literal["serial", "batched"] = "batched"

    @model_validator(mode="after")
    def check_messages(self):
        if self.messages[-1].role != "user" or any(not m.content.strip() for m in self.messages):
            raise ValueError("expected nonempty messages ending in a user message")
        if sum(len(m.content.encode("utf-8")) for m in self.messages) > 4096:
            raise ValueError("total message content exceeds 4096 UTF-8 bytes")
        return self

    def check_policies(self, catalog):
        dual = self.mode in ("speculative", "adaptive")
        if self.context > catalog["models"].get(self.model, {}).get("context", 1024):
            raise ServiceError("unsupported_configuration", requirement="request context exceeds the model profile capacity")
        if ((self.model == "coder" or self.context > 1024) and self.mode != "serial") or (
                self.model == "coder" and self.activation_policy != "fp32"):
            raise ServiceError("unsupported_configuration", requirement="Coder requires FP32 and expanded context requires single-model serial decoding")
        if (self.model not in catalog["models"] or self.kernel not in catalog["kernels"] or
                (dual and (self.model != "target" or "draft" not in catalog["models"])) or
                (self.schedule == "delayed" and not dual) or
                (self.mode == "lookup" and self.temperature > 0) or
                (self.prefix_cache and self.kv_backend != "paged")):
            raise ServiceError("unsupported_configuration")
        if (self.activation_policy != "fp32" and
                (self.mode != "serial" or self.prefill_policy != "serial" or
                 self.activation_policy not in catalog.get("activation_policies", ()))):
            raise ServiceError("unsupported_configuration", requirement="INT8 requires VNNI, target-only decoding and serial prefill")


class Comparison(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    comparison: Literal["prefix", "prefill", "kv", "decode"]
    request: Generation

    def trials(self):
        r = self.request
        if r.temperature > 0 or r.max_new_tokens > 8:
            raise ServiceError("unsupported_configuration")
        if self.comparison == "prefix":
            if r.kv_backend != "paged":
                raise ServiceError("unsupported_configuration")
            return [("cold", r.model_copy(update={"prefix_cache": True})),
                    ("warm", r.model_copy(update={"prefix_cache": True}))]
        # Every other comparison isolates the named execution difference.
        r = r.model_copy(update={"prefix_cache": False})
        if self.comparison == "prefill":
            return [(label, r.model_copy(update={"prefill_policy": label})) for label in ("serial", "batched")]
        if self.comparison == "kv":
            return [(label, r.model_copy(update={"kv_backend": label})) for label in ("contiguous", "paged")]
        return [("target_only", r.model_copy(update={"mode": "serial", "schedule": "eager"})),
                ("speculative", r.model_copy(update={"mode": "speculative"}))]
