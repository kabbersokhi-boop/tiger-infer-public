"""Offline Qwen2.5 greedy generation with TigerInfer's native model."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream
from jinja2.sandbox import ImmutableSandboxedEnvironment

import _tiger_core as tiger
from download_models import MODEL_REGISTRY, ROOT, verify_weights
from fetch_generation_config import GENERATION_HASHES, tokenizer_pins
from hardware_probe import swap


POLICIES = ("auto", "scalar", "avx2", "avx512")


class ChatTokenizer:
    def __init__(self, name):
        admission = tiger.MemoryReservation(128 * 1024**2)
        entry = MODEL_REGISTRY[name]
        assets = tokenizer_pins(name)
        folder = ROOT / "models/tokenizers" / entry["source_revision"]

        def read(filename, digest):
            data = (folder / filename).read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"pinned asset mismatch: {filename}")
            return data.decode()

        self.tokenizer = Tokenizer.from_str(read("tokenizer.json", assets["tokenizer.json"]["sha256"]))
        cfg = json.loads(read("tokenizer_config.json", assets["tokenizer_config.json"]["sha256"]))
        gen = json.loads(read("generation_config.json", GENERATION_HASHES[name]))
        self.stop = frozenset(gen["eos_token_id"])
        self.template = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(
            cfg["chat_template"])
        self.ids = frozenset(self.tokenizer.get_vocab(with_added_tokens=True).values())
        del admission

    def verify_mask(self, model):
        actual = frozenset(i for i, present in enumerate(model.token_mask()) if present)
        if self.ids != actual or not self.stop <= actual:
            raise ValueError("native vocabulary mask disagrees with the official tokenizer")

    def encode(self, messages):
        if not messages or messages[-1]["role"] != "user" or any(
            m["role"] not in {"system", "user", "assistant"} or not m["content"].strip() for m in messages
        ):
            raise ValueError("ordinary chats require nonempty messages ending in a user prompt")
        prompt = self.template.render(messages=messages, tools=None, add_generation_prompt=True)
        return np.asarray(self.tokenizer.encode(prompt, add_special_tokens=False).ids, np.uint32)


def load_model(name):
    guard = tiger.WorkGuard()
    guard.check()
    start = perf_counter()
    entry = MODEL_REGISTRY[name]
    path = ROOT / "models" / entry["filename"]
    if name == "coder":
        verify_weights(path, entry, guard)
    model = tiger.Model(str(path))
    seconds = perf_counter() - start
    guard.check()
    return model, seconds, {"boundary": guard.metrics(), "native_integrity": model.load_guard()}


def greedy(model, tokenizer, prompt, limit, capacity, kernel, emit=None):
    if not 0 < limit <= 1024 or not len(prompt) or len(prompt) >= capacity:
        raise ValueError("generation requires a nonempty prompt, a free context slot and a positive limit")
    session = tiger.Session(model, capacity, kernel)
    logits = np.empty(model.config()["vocabulary"], np.float32)
    stream = DecodeStream(skip_special_tokens=True)
    result = {"prompt_ids": prompt.tolist(), "generated_ids": [], "decode_steps": [],
              "kernel": kernel, "process_before": tiger.process_memory(), "system_swap_before": swap()}
    pieces = []
    try:
        tick = perf_counter()
        session.prefill(prompt, logits)
        first = session.next_token()
        result["time_to_first_token_seconds"] = perf_counter() - tick
        result["prefill"] = session.metrics()
        selected = first
        for i in range(min(limit, capacity - len(prompt))):
            if i:
                tick = perf_counter()
                previous = session.metrics()
                session.forward(result["generated_ids"][-1], logits)
                selected = session.next_token()
                elapsed = perf_counter() - tick
                now = session.metrics()
                result["decode_steps"].append({
                    "wall_seconds": elapsed, "cooldown_seconds": (now["cooldown_ms"] - previous["cooldown_ms"]) / 1000,
                    "output_head_ms": now["output_ms"] - previous["output_ms"],
                    "attention_ms": now["attention_ms"] - previous["attention_ms"],
                    "ffn_ms": now["ffn_ms"] - previous["ffn_ms"],
                })
            result["generated_ids"].append(selected)
            if selected in tokenizer.stop:
                result["stop"] = "official_eog"
                break
            if selected not in tokenizer.ids:
                raise RuntimeError("native decoder selected an unassigned ID")
            chunk = stream.step(tokenizer.tokenizer, selected)
            if chunk:
                pieces.append(chunk)
                if emit:
                    emit(chunk)
        else:
            result["stop"] = "context" if len(prompt) + len(result["generated_ids"]) >= capacity else "limit"
    except (RuntimeError, KeyboardInterrupt) as error:
        session.cancel()
        result["stop"] = "aborted"
        result["error"] = str(error) or type(error).__name__
    finally:
        result["text"] = tokenizer.tokenizer.decode(result["generated_ids"], skip_special_tokens=True)
        if emit and result["text"].startswith("".join(pieces)):
            remainder = result["text"][len("".join(pieces)):]
            if remainder:
                emit(remainder)
        result["session"] = session.metrics()
        result["process_after"] = tiger.process_memory()
        result["system_swap_after"] = swap()
    return result


def decode(model, tokenizer, prompt, *, limit, capacity, kernel, mode="serial", draft=None,
           k=4, schedule="eager", verify="batched", temperature=0., seed=0, emit=None,
           target_runtime=None, draft_runtime=None, prefill_policy="serial", prefix_cache=False,
           cache_namespace="local", guard_pause=86000):
    """Render tokens from native rounds and retain returned telemetry."""
    stream = DecodeStream(skip_special_tokens=True)
    result = {"prompt_ids": prompt.tolist(), "generated_ids": [], "rounds": [],
              "kernel": kernel, "mode": mode, "schedule": schedule, "verification": verify,
              "k": k, "temperature": temperature, "seed": seed, "capacity": capacity,
              "limit": limit, "process_before": tiger.process_memory(), "system_swap_before": swap()}
    pieces = []
    decoder = None
    try:
        decoder = tiger.Decoder(model, draft, np.array(sorted(tokenizer.stop), dtype=np.uint32),
                                capacity, limit, kernel, mode, k, schedule, verify, temperature, seed,
                                target_runtime=target_runtime, draft_runtime=draft_runtime,
                                prefill_policy=prefill_policy, prefix_cache=prefix_cache,
                                cache_namespace=cache_namespace, guard_pause_millicelsius=guard_pause)
        decoder.begin(prompt)
        while True:
            record = decoder.advance()
            result["rounds"].append(record)
            for token in record["emitted_ids"]:
                result["generated_ids"].append(token)
                chunk = stream.step(tokenizer.tokenizer, token)
                if chunk:
                    pieces.append(chunk)
                    if emit:
                        emit(chunk)
            if record["stop"] != "running":
                result["stop"] = record["stop"]
                if record["error"]:
                    result["error"] = record["error"]
                break
    except (RuntimeError, KeyboardInterrupt) as error:
        if decoder is not None:
            decoder.cancel()
        result["stop"] = "aborted"
        result["error"] = str(error) or type(error).__name__
    finally:
        result["text"] = tokenizer.tokenizer.decode(result["generated_ids"], skip_special_tokens=True)
        if emit and result["text"].startswith("".join(pieces)):
            remainder = result["text"][len("".join(pieces)):]
            if remainder:
                emit(remainder)
        result["metrics"] = decoder.metrics() if decoder is not None else None
        result["process_after"] = tiger.process_memory()
        result["system_swap_after"] = swap()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODEL_REGISTRY)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--context", type=int, default=1024, choices=range(1, 2049), metavar="1..2048")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--kernel", choices=POLICIES, default="auto")
    parser.add_argument("--metrics-json", type=Path)
    parser.add_argument("--decode-mode", choices=("serial", "speculative", "adaptive", "lookup"), default="serial")
    parser.add_argument("--draft-model", choices=("draft",))
    parser.add_argument("--spec-k", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--schedule", choices=("eager", "delayed"), default="eager")
    parser.add_argument("--verify", choices=("serial", "batched"), default="batched")
    parser.add_argument("--sampling", choices=("greedy", "temperature"), default="greedy")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--kv-backend", choices=("contiguous", "paged"), default="contiguous")
    parser.add_argument("--page-size", type=int, choices=(8, 16, 32), default=16)
    parser.add_argument("--prefill-policy", choices=("serial", "batched"), default="serial")
    parser.add_argument("--prefix-cache", choices=("on", "off"), default="off")
    parser.add_argument("--cache-namespace", default="local")
    parser.add_argument("--guard-pause", type=int, choices=range(76000, 86001), default=86000, metavar="76000..86000")
    args = parser.parse_args()
    if not args.prompt.strip() or not 0 < args.max_new_tokens <= 1024:
        parser.error("provide a nonempty prompt and 1–1024 new tokens")
    import math
    dual = args.decode_mode in {"speculative", "adaptive"}
    if (dual and args.model != "target") or (args.draft_model and not dual):
        parser.error("dual-model modes require --model target and support --draft-model draft")
    if (args.model == "coder" or args.context > 1024) and args.decode_mode != "serial":
        parser.error("Coder and extended contexts require single-model serial decoding")
    if args.schedule == "delayed" and not dual:
        parser.error("delayed scheduling requires a dual-model mode")
    if args.sampling == "temperature":
        if (args.temperature is None or not math.isfinite(args.temperature) or args.temperature <= 0
                or args.decode_mode == "lookup"):
            parser.error("temperature sampling requires a finite positive --temperature and a neural draft or serial mode")
    elif args.temperature not in (None, 0.):
        parser.error("select --sampling temperature for a positive temperature")
    if not 0 <= args.seed < 2**64:
        parser.error("seed must be an unsigned 64-bit integer")
    if args.prefix_cache == "on" and args.kv_backend != "paged":
        parser.error("prefix reuse requires the paged backend")
    tokenizer = ChatTokenizer(args.model)
    prompt = tokenizer.encode([{"role": "user", "content": args.prompt}])
    if not len(prompt) or len(prompt) >= args.context or (
            args.model == "coder" and len(prompt) + args.max_new_tokens > args.context):
        parser.error("encoded prompt and requested output exceed the context capacity")
    model, load_seconds, guard = load_model(args.model)
    tokenizer.verify_mask(model)
    draft = draft_load = None
    if dual:
        draft, elapsed, draft_guard = load_model(args.draft_model or "draft")
        tokenizer.verify_mask(draft)
        draft_load = {"load_seconds": elapsed, "load_guard": draft_guard, "mapping": draft.mapped_stats()}
    target_runtime = tiger.CacheRuntime(model, args.page_size, context_capacity=args.context) if args.kv_backend == "paged" else None
    draft_runtime = tiger.CacheRuntime(draft, args.page_size) if target_runtime is not None and draft else None
    result = decode(model, tokenizer, prompt, limit=args.max_new_tokens, capacity=args.context, kernel=args.kernel,
                    mode=args.decode_mode, draft=draft, k=args.spec_k, schedule=args.schedule, verify=args.verify,
                    temperature=args.temperature or 0., seed=args.seed, emit=lambda chunk: print(chunk, end="", flush=True),
                    target_runtime=target_runtime, draft_runtime=draft_runtime, prefill_policy=args.prefill_policy,
                    prefix_cache=args.prefix_cache == "on", cache_namespace=args.cache_namespace, guard_pause=args.guard_pause)
    print()
    result.update(model=args.model, load_seconds=load_seconds, load_guard=guard, mapping=model.mapped_stats(),
                  draft_load=draft_load, worker_placement=tiger.runtime_info(), kv_backend=args.kv_backend,
                  prefill_policy=args.prefill_policy, prefix_cache=args.prefix_cache, guard_pause=args.guard_pause,
                  target_cache=target_runtime.cache_metrics() if target_runtime is not None else None,
                  draft_cache=draft_runtime.cache_metrics() if draft_runtime is not None else None)
    if args.metrics_json:
        args.metrics_json.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    if result["stop"] == "aborted":
        parser.exit(1, result["error"] + "\n")


if __name__ == "__main__":
    main()
