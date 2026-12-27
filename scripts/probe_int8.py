"""Bounded INT8 projection probes. The parent records independent resource observations."""
import argparse
import json
from time import perf_counter

import _tiger_core as tiger
import numpy as np

from download_models import MODELS, ROOT, verify_weights

SHAPES = {"draft": (4864, 896), "target": (8960, 1536)}
MODES = ("scalar_fp64", "avx2", "avx512", "int8_scalar", "int8_vnni")
EOG = np.array([151643, 151645], np.uint32)
PROMPT = np.array([9707, 11], np.uint32)


def record(kind, **fields):
    print(json.dumps({"kind":kind, **fields}, allow_nan=False), flush=True)


def oracle(packed, x):
    """Chunked independent decoder and two error budgets, with no native kernel calls."""
    rows = len(packed)
    raw = packed.reshape(rows, -1, 18)
    source = x.astype(np.float64).reshape(-1, 32)
    peak = np.max(np.abs(source), axis=1, keepdims=True)
    scale = np.where(peak == 0, 1., peak/127.)
    divisor = np.where(peak == 0, 1., peak)
    codes = np.copysign(np.floor(np.abs(source)*127.0/divisor + .5), source).astype(np.int32)
    out = [np.empty(rows, np.float64) for _ in range(4)]
    for first in range(0, rows, 64):
        group = raw[first:first+64]
        packed_nibbles = group[..., 2:]
        integers = np.concatenate([packed_nibbles & 15, packed_nibbles >> 4], axis=-1).astype(np.int32) - 8
        scales = group[..., :2].copy().view("<f2")[..., 0].astype(np.float64)
        weights = scales[..., None] * integers
        exact = np.sum(weights * source, axis=(1, 2))
        quantized = np.sum(np.sum(integers * codes, axis=-1, dtype=np.int64) * scales * scale.T, axis=-1)
        approx = np.sum(np.abs(weights) * (scale / 2 + 16*np.finfo(np.float64).eps*peak), axis=(1, 2))
        rounding = ((x.size + 4)*np.finfo(np.float64).eps*np.sum(
            np.abs(weights) * (np.abs(source) + np.abs(codes*scale)), axis=(1, 2)) +
            np.spacing(np.abs(quantized).astype(np.float32)).astype(np.float64)/2)
        for storage, value in zip(out, (exact, quantized, approx, rounding)):
            storage[first:first+len(group)] = value
    return out


def accuracy(packed, x, scratch, results=None):
    fp64, quantized, approx, rounding = oracle(packed, x)
    if results is None:
        row = np.empty(len(packed), np.float32)
        scratch.gemv(packed, x, row, "scalar")
        simd = np.empty_like(row)
        scratch.gemv(packed, x, simd, "vnni")
    else:
        row, simd = (results[key] for key in ("int8_scalar", "int8_vnni"))
    int_max = float(np.max(np.abs(simd - quantized)))
    diff = np.abs(simd - fp64)
    np.testing.assert_array_equal(row.view(np.uint32), simd.view(np.uint32))
    assert np.all(np.abs(simd - quantized) <= rounding)
    assert np.all(diff <= approx + rounding)
    return {"bitwise_scalar_vnni":True, "scaling_max_abs":int_max,
            "fp64_max_abs":float(np.max(diff)), "fp64_rel_l2":float(np.linalg.norm(diff)/np.linalg.norm(fp64)),
            "max_fraction_of_error_bound":float(np.max(diff/(approx+rounding)))}


def matrices(name, guard):
    rows, cols = SHAPES[name]
    random = np.random.default_rng(907 + cols)
    packed = random.integers(0, 256, (rows, cols//32, 18), dtype=np.uint8)
    scales = random.uniform(-.15, .15, (rows, cols//32)).astype("<f2")
    packed[..., :2] = scales.view(np.uint8).reshape(rows, cols//32, 2)
    del scales
    packed = packed.reshape(rows, -1)
    x = random.standard_normal(cols, dtype=np.float32)
    scratch = tiger.Int8Workspace(cols)
    results = {key:np.empty(rows, np.float32) for key in MODES}
    fp32 = {"scalar_fp64":tiger.gemv_scalar, "avx2":tiger.gemv_avx2, "avx512":tiger.gemv_avx512}

    def trial(mode):
        guard.check()
        start = perf_counter()
        if mode in fp32:
            fp32[mode](packed, x, results[mode])
            split = {}
        else:
            split = scratch.gemv(packed, x, results[mode], mode.removeprefix("int8_"))
        elapsed = (perf_counter() - start)*1000
        return dict(mode=mode, total_ms=elapsed, threads=1 if "scalar" in mode else 4,
                    packed_gb_s=packed.nbytes/elapsed/1e6, **split)

    for mode in MODES:
        trial(mode)
    for sample in range(3):
        order = MODES if sample % 2 == 0 else MODES[::-1]
        for mode in order:
            result = trial(mode)
            record("synthetic_sample", shape=[rows, cols], sample=sample, **result)
    guard.check()
    result = accuracy(packed, x, scratch, results)
    record("synthetic_numerics", shape=[rows, cols], activation_workspace_bytes=scratch.reserved_bytes,
           packed_bytes=packed.nbytes, **result)


def real(name, guard):
    entry = MODELS[name]
    path = ROOT / "models" / entry["filename"]
    verify_weights(path, entry, guard)
    record("weights_verified", checkpoint=name, sha256=entry["sha256"], bytes=entry["size"])
    projection_rows(name, path, guard)
    tick = perf_counter()
    model = tiger.Model(str(path), guard_pause_millicelsius=83000)
    record("model_loaded", elapsed_ms=(perf_counter() - tick)*1000, mapping=model.mapped_stats(),
           load_guard=model.load_guard())
    vocab = model.config()["vocabulary"]
    mask = np.frombuffer(model.token_mask(), dtype=np.uint8).astype(bool)
    if name == "draft":
        logit_by_policy = {}
        for policy in ("fp32", "int8_vnni"):
            guard.check()
            decoder = tiger.Decoder(model, None, EOG, 1024, 3, "avx512", activation_policy=policy,
                                    guard_pause_millicelsius=83000)
            decoder.begin(PROMPT)
            logits = np.empty(vocab, np.float32)
            decoder.get_committed_logits(logits)
            logit_by_policy[policy] = logits
            record("real_prefill", activation_policy=policy, prompt_ids=PROMPT.tolist(), metrics=decoder.metrics())
            if policy == "int8_vnni":
                logit_error(mask, logit_by_policy["fp32"], logits)
            while True:
                result = decoder.advance()
                record("real_decode", activation_policy=policy, round=result, metrics=decoder.metrics())
                if result["stop"] == "aborted":
                    raise RuntimeError(result["failure_code"])
                if result["stop"] != "running":
                    break
            del decoder


def logit_error(mask, a, b):
    assert np.array_equal(np.isneginf(a), ~mask) and np.array_equal(np.isneginf(b), ~mask)
    slots = np.flatnonzero(mask)
    ua, ub = a[mask].astype(np.float64), b[mask].astype(np.float64)
    assert np.isfinite(ua).all() and np.isfinite(ub).all()
    top_a, top_b = slots[np.argsort(ua)[-10:][::-1]].tolist(), slots[np.argsort(ub)[-10:][::-1]].tolist()
    record("real_logits", assigned_slots=len(slots), masked_slots=int((~mask).sum()),
           max_abs=float(np.max(np.abs(ua-ub))), rel_l2=float(np.linalg.norm(ua-ub)/np.linalg.norm(ua)),
           cosine=float(np.dot(ua, ub)/(np.linalg.norm(ua)*np.linalg.norm(ub))),
           top10_overlap=len(set(top_a) & set(top_b)), top1_match=top_a[0]==top_b[0], top10_fp32=top_a, top10_int8=top_b)


def projection(name, guard):
    entry = MODELS[name]
    path = ROOT / "models" / entry["filename"]
    verify_weights(path, entry, guard)
    record("weights_verified", checkpoint=name, sha256=entry["sha256"], bytes=entry["size"])
    projection_rows(name, path, guard)


def projection_rows(name, path, guard):
    # The independent GGUF inventory is keyed to the verified model file.
    inventory = json.loads((ROOT / f"reports/inventories/{name}.json").read_bytes())["tensors"]
    with path.open("rb") as f:
        for tensor in ("blk.0.attn_q.weight", "blk.0.ffn_gate.weight"):
            guard.check()
            info = inventory[tensor]
            cols, rows = info["dimensions"]
            stride = cols // 32 * 18
            assert cols % 32 == 0 and rows >= 128 and info["type"] == "Q4_0" and info["bytes"] == rows * stride
            f.seek(info["absolute_offset"])
            packed = np.frombuffer(f.read(128 * stride), np.uint8).reshape(128, stride)
            x = np.random.default_rng(cols).standard_normal(cols, dtype=np.float32)
            scratch = tiger.Int8Workspace(cols)
            result = accuracy(packed, x, scratch)
            record("real_projection", tensor=tensor, shape=[128, cols], **result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("synthetic", "projection", "generation"))
    p.add_argument("checkpoint", choices=MODELS)
    args = p.parse_args()
    if args.kind == "generation" and args.checkpoint != "draft":
        p.error("generation is deliberately restricted to the 0.5B checkpoint")
    record("environment", placement=tiger.runtime_info(), checkpoint=args.checkpoint, process=tiger.process_memory())
    guard = tiger.WorkGuard(pause_millicelsius=83000)
    try:
        guard.check()
        if args.kind == "synthetic":
            matrices(args.checkpoint, guard)
        elif args.kind == "projection":
            projection(args.checkpoint, guard)
        else:
            real(args.checkpoint, guard)
    finally:
        record("end", guard=guard.metrics(), process=tiger.process_memory())


if __name__ == "__main__":
    main()
