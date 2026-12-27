"""Compare canonical serial and batched logits, traces and FP16 KV on a pinned GGUF."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import _tiger_core as tiger

from download_models import MODELS, ROOT, check_file
from generate import load_model
from hardware_probe import swap


def exact(a, b, label):
    different = np.flatnonzero(a.view(np.uint32).ravel() != b.view(np.uint32).ravel())
    if different.size:
        raise AssertionError(f"{label}: {different.size} differing words; first at {different[0]}")


def compare(model, policy, candidates, out):
    vocab = model.config()["vocabulary"]
    ids = np.array([220, 99489, 16, 13, 198, 220, 99489, 11][:candidates], np.uint32)
    prefix = np.array([9707, 11], np.uint32)
    serial = tiger.Session(model, 1024, policy)
    batch = tiger.Session(model, 1024, policy)
    a = np.empty((len(ids), vocab), np.float32)
    b = np.empty_like(a)
    traces = (len(ids), batch.batch_trace_rows, batch.trace_width)
    ta, tb = np.empty(traces, np.float32), np.empty(traces, np.float32)
    out.update(policy=policy, prefix=prefix.tolist(), candidates=ids.tolist(), compare="serial-or-batched staged")
    try:
        serial.prefill(prefix, a[0])
        batch.prefill(prefix, b[0])
        exact(a[0], b[0], "prefix logits")
        h1 = serial.stage_batch(ids, a, optimized=False, trace=True)
        h2 = batch.stage_batch(ids, b, trace=True)
        exact(a, b, "full vocabulary logits")
        serial.get_staged_trace(h1, ta)
        batch.get_staged_trace(h2, tb)
        exact(ta, tb, "layer diagnostics")
        accepted = len(ids) - 1
        serial.commit_prefix(h1, accepted)
        batch.commit_prefix(h2, accepted)
        kv_size = model.config()["kv_bytes_per_token_fp16"] // 2
        ka, kb = np.empty(kv_size, np.uint16), np.empty(kv_size, np.uint16)
        for i in range(len(prefix) + accepted):
            serial.copy_committed_kv(i, ka)
            batch.copy_committed_kv(i, kb)
            np.testing.assert_array_equal(ka, kb)
        serial.forward(9707, a[0])
        batch.forward(9707, b[0])
        exact(a[0], b[0], "continuation logits")
        serial.copy_committed_kv(len(prefix) + accepted, ka)
        batch.copy_committed_kv(len(prefix) + accepted, kb)
        np.testing.assert_array_equal(ka, kb)
        out.update(verdict="bitwise equal", checked_logits=len(ids) * vocab + 2 * vocab,
                   checked_trace_words=ta.size, checked_fp16_words=(len(prefix) + accepted + 1) * kv_size)
    finally:
        out.update(serial=serial.metrics(), batch=batch.metrics(), process=tiger.process_memory())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--kernel", choices=("avx2", "avx512"), required=True)
    p.add_argument("--k", choices=range(2, 9), type=int, default=3)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        p.error("choose a fresh output path")
    out = {"model": args.model, "verdict": "started", "swap_before": swap()}
    start = perf_counter()
    try:
        entry = MODELS[args.model]
        path = ROOT / "models" / entry["filename"]
        out.update(size_bytes=path.stat().st_size, sha256=check_file(path, entry))
        model, elapsed, guard = load_model(args.model)
        out.update(load_seconds=elapsed, load_guard=guard)
        compare(model, args.kernel, args.k, out)
    except (RuntimeError, AssertionError) as error:
        out.update(verdict="aborted", error=str(error))
    finally:
        out.update(swap_after=swap(), elapsed_seconds=perf_counter() - start)
        args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(f'{out["verdict"]}: {args.output}')
    return out["verdict"] != "bitwise equal"


if __name__ == "__main__":
    raise SystemExit(main())
