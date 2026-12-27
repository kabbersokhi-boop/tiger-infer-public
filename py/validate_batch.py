"""Compare every staged Qwen logit with serial and independent quantized execution."""
import argparse
import json
from time import perf_counter

import numpy as np
import _tiger_core as tiger

from benchmark_model_weights import snapshot
from download_models import MODELS, ROOT, check_file
from validate_inference import Reference, metrics


PREFIX = [9707, 220, 99489]
CANDIDATES = [11, 17, 3837, 6313, 151645, 198, 108386, 0]


def compare(a, b, valid):
    a, b = a[valid], b[valid]
    result = metrics(a, b)
    left, right = np.argsort(-a, kind="stable")[:10], np.argsort(-b, kind="stable")[:10]
    margin = float(b[right[0]] - b[right[1]])
    overlap = len(set(left) & set(right))
    assert overlap >= 8 and (left[0] == right[0] or margin <= 2 * result["max_absolute"]), (
        overlap, result, margin)
    ids = np.flatnonzero(valid)
    return result | {"top_10_overlap": overlap, "actual_top1": int(ids[left[0]]),
                     "reference_top1": int(ids[right[0]]), "reference_margin": margin}


def native(model, cfg, mask, result):
    n, v = len(CANDIDATES), cfg["vocabulary"]
    ids, prefix = np.asarray(CANDIDATES, np.uint32), np.asarray(PREFIX, np.uint32)
    first = np.empty(v, np.float32)
    all_batched = {}
    nheads = np.empty((n, v), np.float32)
    result["native"] = {}
    for policy in ("avx2", "avx512"):
        session = tiger.Session(model, 1024, policy)
        session.prefill(prefix, first)
        record = result["native"][policy] = {}
        before = session.metrics()
        for i, token in enumerate(ids):
            session.forward(int(token), nheads[i])
        serial = nheads.copy()
        session.truncate(len(prefix) - 1)
        session.forward(int(prefix[-1]), first)
        initial = first.copy()
        outputs = np.empty_like(serial)
        all_trace = np.empty((n, session.batch_trace_rows, session.trace_width), np.float32)
        sizes = record["sizes"] = {}
        for k in (1, 2, 4, 8):
            handle = session.stage_batch(ids[:k], outputs[:k], trace=(k == n))
            session.get_committed_logits(first)
            np.testing.assert_array_equal(first, initial)
            assert session.metrics()["length"] == len(prefix)
            assert np.all(np.isneginf(outputs[:k, ~mask]))
            sizes[k] = [compare(outputs[i], serial[i], mask) for i in range(k)]
            if k == 1:
                np.testing.assert_array_equal(outputs[0], serial[0])
            if k == n:
                session.get_staged_trace(handle, all_trace)
            session.rollback(handle)
        all_batched[policy] = (serial, outputs.copy(), all_trace)

        # A changed last candidate cannot affect any earlier row.
        changed = ids.copy()
        changed[-1] = 1
        temp = np.empty_like(outputs)
        handle = session.stage_batch(changed, temp)
        np.testing.assert_array_equal(outputs[:-1], temp[:-1])
        session.rollback(handle)
        lengths = (0, 1, n-1, n) if policy == "avx2" else (2, n)
        replay = []
        handle = session.stage_batch(ids, temp)
        np.testing.assert_array_equal(temp, outputs)
        for index, keep in enumerate(lengths):
            if index:
                session.truncate(len(prefix)-1)
                session.forward(int(prefix[-1]), first)
                handle = session.stage_batch(ids, temp)
            session.commit_prefix(handle, keep)
            session.get_committed_logits(first)
            np.testing.assert_array_equal(first, initial if not keep else outputs[keep-1])
            native_after = np.empty(v, np.float32)
            session.forward(9707, native_after)
            session.reset()
            session.prefill(np.concatenate([prefix, ids[:keep]]), first)
            session.forward(9707, first)
            replay.append({"accepted": keep, **compare(native_after, first, mask)})
        record["post_commit_continuations"] = replay
        record["metrics"] = session.metrics()
        record["before_metrics"] = before
        del session
    return all_batched


def collect(name, result):
    entry = MODELS[name]
    path = ROOT / "models" / entry["filename"]
    guard = tiger.WorkGuard()
    guard.check()
    assert check_file(path, entry) == entry["sha256"]
    model = tiger.Model(str(path))
    cfg = model.config()
    mask = np.frombuffer(model.token_mask(), np.uint8).astype(bool)
    result.update(model_sha256=entry["sha256"], prefix_ids=PREFIX, candidate_ids=CANDIDATES,
                  workers=tiger.runtime_info(), initial_mapping=model.mapped_stats())
    batches = native(model, cfg, mask, result)
    del model
    selected = [0, cfg["layers"] // 2, cfg["layers"] - 1]
    ref = Reference(path, cfg, guard)
    traces, residual, hidden, logits = ref.forward(PREFIX + CANDIDATES, selected)
    offsets = len(PREFIX)
    result["reference"] = {}
    for policy, (serial, outputs, tap) in batches.items():
        slots = result["reference"][policy] = []
        for j, expected in enumerate(logits[offsets:]):
            layers = {}
            for i, layer in enumerate(selected):
                start = 0
                layers[layer] = layer_errors = {}
                for key, values in traces[layer].items():
                    width = values.shape[-1]
                    layer_errors[key] = metrics(tap[j, i, start:start+width], values[offsets+j])
                    start += width
            h = cfg["embedding"]
            slots.append({"position": j + offsets, "candidate": CANDIDATES[j], "layers": layers,
                          "residual": metrics(tap[j, -1, :h], residual[offsets+j]),
                          "hidden": metrics(tap[j, -1, h:2*h], hidden[offsets+j]),
                          "batch_vs_reference": compare(outputs[j], expected, mask),
                          "serial_vs_reference": compare(serial[j], expected, mask)})
    result["reference_guard"] = guard.metrics()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    args = parser.parse_args()
    dest = ROOT / f"reports/benchmarks/batched-verification/{args.model}-numeric.json"
    result = {"model": args.model, "before": snapshot()}
    start = perf_counter()
    try:
        collect(args.model, result)
    except Exception as error:
        result["aborted"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        result["wall_seconds"] = perf_counter() - start
        result["after"] = snapshot()
        dest.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(dest.relative_to(ROOT), flush=True)


if __name__ == "__main__":
    main()
