import threading
from time import monotonic

import _tiger_core as tiger
import numpy as np
import pytest

from test_batch import diverse
from test_inference import model_file
from test_speculative import transition_model


def session(model, runtime=None, *, kernel="avx2", policy="batched", reuse=False, scope="local", capacity=80):
    return tiger.Session(model, capacity, kernel, guarded=False, runtime=runtime,
                         prefill_policy=policy, prefix_cache=reuse, cache_namespace=scope)


def ids(values):
    return np.asarray(values, np.uint32)


def full_prefill(s, prompt):
    out = np.empty(4, np.float32)
    s.prefill(ids(prompt), out)
    return out


def kv(s, model, positions):
    bits = model.config()["kv_bytes_per_token_fp16"] // 2
    result = np.empty((positions, bits), np.uint16)
    for pos, row in enumerate(result):
        s.copy_committed_kv(pos, row)
    return result


def exact(a, b):
    np.testing.assert_array_equal(a.view(np.uint32), b.view(np.uint32))


@pytest.mark.parametrize("kernel", ["scalar", "avx2", "avx512"])
@pytest.mark.parametrize("page, length", [(8, 1), (8, 7), (8, 8), (8, 17), (16, 33), (32, 41)])
def test_prefill_cache_and_trace_match(tmp_path, kernel, page, length):
    model = diverse(tmp_path, 14)
    runtime = tiger.CacheRuntime(model, page, 20)
    serial = session(model, kernel=kernel, policy="serial")
    paged = session(model, runtime, kernel=kernel, policy="serial")
    batch = session(model, runtime, kernel=kernel)
    prompt = np.arange(length, dtype=np.uint32) % 4
    expected = full_prefill(serial, prompt)
    for current in (paged, batch):
        exact(full_prefill(current, prompt), expected)
        np.testing.assert_array_equal(kv(current, model, length), kv(serial, model, length))
        state = current.metrics()
        assert state["output_calls"] == 1 and state["computed_prompt_tokens"] == length
        assert state["kv_backing_bytes"] == 0 and state["kv_blocks"] == (length + page - 1) // page
    shape = (2, serial.trace_width)
    ys = [np.empty(4, np.float32) for _ in range(3)]
    traces = [np.empty(shape, np.float32) for _ in range(3)]
    for current, y, trace in zip((serial, paged, batch), ys, traces):
        current.trace(2, y, ids([0]), trace)
    for i in [1, 2]:
        exact(ys[i], ys[0])
        exact(traces[i], traces[0])
    del current, paged, batch
    assert runtime.cache_metrics()["allocated_pages"] == 0


def test_longest_exact_scope_and_model_identity(tmp_path):
    model = diverse(tmp_path)
    runtime = tiger.CacheRuntime(model, 8, 20, 8)
    prompt = [0] * 8 + [1] * 8 + [2] * 3
    owner = session(model, runtime, reuse=True)
    full_prefill(owner, prompt)
    del owner
    assert runtime.cache_metrics()["cached_inactive_pages"] == 2

    def probe(tokens, expected_reuse, **options):
        s = session(model, runtime, reuse=True, **options)
        ref = session(model, kernel=options.get("kernel", "avx2"), policy="serial")
        exact(full_prefill(s, tokens), full_prefill(ref, tokens))
        assert s.metrics()["reused_prompt_tokens"] == expected_reuse
        np.testing.assert_array_equal(kv(s, model, len(tokens)), kv(ref, model, len(tokens)))

    probe(prompt, 16)
    probe(prompt[:16], 8)  # Last token must still run.
    probe(prompt[:11] + [2] + prompt[12:], 8)
    probe([0] * 3 + [1] + [0] * 4 + prompt[8:], 0)  # Same boundaries, different interior.
    probe(prompt, 0, kernel="avx512")
    probe(prompt, 0, scope="another")
    other_folder = tmp_path / "other"
    other_folder.mkdir()
    other = model_file(other_folder, head=None)
    with pytest.raises(ValueError, match="different model"):
        session(other, runtime, reuse=True)
    with pytest.raises(ValueError, match="paged"):
        session(model, reuse=True)
    with pytest.raises(ValueError, match="thermal pause"):
        tiger.Session(model, guard_pause_millicelsius=87000)


@pytest.mark.parametrize("accepted", range(9))
def test_partial_commit_and_reclamation(tmp_path, accepted):
    model = diverse(tmp_path, 14)
    runtime = tiger.CacheRuntime(model, 8, 5)
    a, ref = session(model, runtime), session(model, policy="serial")
    prompt = [0, 1, 2, 0, 1, 2, 0]
    full_prefill(a, prompt)
    full_prefill(ref, prompt)
    candidates = ids([2, 1, 1, 0, 2, 3, 1, 2])
    out = np.empty((8, 4), np.float32)
    handle = a.stage_batch(candidates, out)
    assert a.metrics()["length"] == len(prompt)
    assert runtime.cache_metrics()["allocated_pages"] == 2
    with pytest.raises(ValueError):
        a.copy_committed_kv(len(prompt), np.empty(128, np.uint16))
    a.commit_prefix(handle, accepted)
    with pytest.raises(ValueError, match="stale"):
        a.rollback(handle)
    exact(full_prefill(ref, [*candidates[:accepted], 1]), full_prefill(a, [1]))
    np.testing.assert_array_equal(kv(a, model, len(prompt) + accepted + 1),
                                  kv(ref, model, len(prompt) + accepted + 1))
    assert runtime.cache_metrics()["suffix_pages_reclaimed"] == (accepted <= 1)


def test_eviction_clear_and_copy_on_write(tmp_path):
    model = diverse(tmp_path, 14)
    runtime = tiger.CacheRuntime(model, 8, 8, 1)
    a = session(model, runtime, reuse=True)
    prompt = [0, 1, 2, 0, 1, 2, 0, 1] * 2 + [2]
    full_prefill(a, prompt)
    original = kv(a, model, len(prompt))
    b = session(model, runtime, reuse=True)
    full_prefill(b, prompt)
    assert b.metrics()["reused_prompt_tokens"] == 16
    b.truncate(13)
    with pytest.raises(RuntimeError, match="no committed"):
        b.next_token()
    out = np.empty((5, 4), np.float32)
    h = b.stage_batch(ids([0, 1, 0, 1, 0]), out)
    b.rollback(h)
    np.testing.assert_array_equal(kv(a, model, len(prompt)), original)
    np.testing.assert_array_equal(kv(b, model, 13), original[:13])
    full_prefill(b, [0, 1, 2, 3, 0])
    ref = session(model, policy="serial")
    full_prefill(ref, [*prompt[:13], 0, 1, 2, 3, 0])
    np.testing.assert_array_equal(kv(b, model, 18), kv(ref, model, 18))
    np.testing.assert_array_equal(kv(a, model, len(prompt)), original)
    c = session(model, runtime, reuse=True)
    full_prefill(c, [2] * 9)
    assert runtime.cache_metrics()["evicted_entries"] == 1  # First entry still has active owners.
    runtime.clear_prefix_cache()
    assert runtime.cache_metrics()["cached_references"] == 0
    np.testing.assert_array_equal(kv(a, model, len(prompt)), original)
    a.reset()
    b.reset()
    c.reset()
    stats = runtime.cache_metrics()
    assert stats["cow_pages"] == 2 and stats["active_references"] == 0
    assert stats["allocated_pages"] == 0 and stats["free_pages"] == stats["capacity_pages"]


def test_exhaustion_preserves_committed_output(tmp_path):
    model = diverse(tmp_path)
    runtime = tiger.CacheRuntime(model, 8, 2, 1)
    a = session(model, runtime, reuse=True)
    logits = full_prefill(a, [0] * 9)
    out = np.full(4, -45, np.float32)
    with pytest.raises(RuntimeError, match="arena exhausted"):
        a.prefill(ids([1] * 16), out)
    assert np.all(out == -45)
    a.get_committed_logits(out)
    exact(out, logits)
    assert a.metrics()["length"] == 9
    assert runtime.cache_metrics()["allocated_pages"] == 2
    assert runtime.cache_metrics()["evicted_entries"] == 1
    a.reset()
    assert runtime.cache_metrics()["allocated_pages"] == 0
    b = session(model, runtime, reuse=True)
    with pytest.raises(RuntimeError, match="arena exhausted"):
        b.prefill(ids([0] * 17), out)
    assert b.metrics()["length"] == 0 and runtime.cache_metrics()["allocated_pages"] == 0


def test_prefill_numerical_failure_is_atomic(tmp_path):
    from gguf_fixture import fixture, pack
    path = tmp_path / "layout.gguf"
    path.write_bytes(fixture(head=0)[0])
    gguf = tiger.GGUFModel(str(path))
    edits = {name: bytes(gguf.tensor_info(name)["bytes"]) for name in gguf.tensor_names()
             if name.startswith("blk.") and gguf.tensor_info(name)["type"] == "Q4_0"}
    edits["token_embd.weight"] = bytes(18) + (pack("e", 1.) + b"\x99" * 16) * 3
    edits["output.weight"] = pack("f", float(np.finfo(np.float32).max)) * 128
    model = model_file(tmp_path, head=0, edits=edits)
    runtime = tiger.CacheRuntime(model, 8, 8, 2)
    owner = session(model, runtime, reuse=True)
    full_prefill(owner, [0] * 9)
    del owner
    s = session(model, runtime, reuse=True)
    out = np.full(4, -123, np.float32)
    # Attach eight positions, process a complete chunk, then fail on the final head.
    with pytest.raises(RuntimeError, match="nonfinite"):
        s.prefill(ids([0] * 17 + [1]), out)
    assert np.all(out == -123)
    assert s.metrics()["evaluated_tokens"] == 10 and s.metrics()["length"] == 0
    stats = runtime.cache_metrics()
    assert stats["active_references"] == 0 and stats["cached_inactive_pages"] == 1
    assert stats["suffix_pages_reclaimed"] == 2 and stats["prefix_entries"] == 1
    full_prefill(s, [0] * 18)
    assert s.metrics()["reused_prompt_tokens"] == 8


def test_metadata_concurrency_cancellation_and_lifetime(tmp_path):
    model = diverse(tmp_path, 14)
    runtime = tiger.CacheRuntime(model, 8, 84, 2)
    a = session(model, runtime, reuse=True, capacity=700, kernel="scalar")
    full_prefill(a, [0] * 9)
    b = session(model, runtime, capacity=700, kernel="scalar")
    del model
    out = np.full(4, -77, np.float32)
    errors = []

    def run():
        try:
            b.prefill(np.zeros(620, np.uint32), out)
        except RuntimeError as e:
            errors.append(str(e))

    worker = threading.Thread(target=run)
    worker.start()
    try:
        deadline = monotonic() + 5
        while monotonic() < deadline:
            try:
                b.metrics()
            except RuntimeError:
                break
        else:
            pytest.fail("cache prefill did not release GIL")
        state = runtime.cache_metrics()
        assert state["free_pages"] + state["allocated_pages"] == state["capacity_pages"]
        assert state["logical_kv_bytes"] == a.metrics()["kv_bytes"] // 700 * 9
        runtime.clear_prefix_cache()
    finally:
        b.cancel()
        worker.join(5)
    assert errors == ["inference cancelled"] and b.metrics()["length"] == 0 and np.all(out == -77)
    del b, runtime
    assert a.next_token() in range(4)  # Session retains model and arena.


@pytest.mark.parametrize("temperature", [0., .9])
def test_paged_delayed_decoder_matches_contiguous(tmp_path, temperature):
    target = transition_model(tmp_path / "target", [1, 0, 0, 0])
    draft = transition_model(tmp_path / "draft", [0, 0, 0, 0])
    rt, rd = tiger.CacheRuntime(target, 8, 8), tiger.CacheRuntime(draft, 8, 8)

    def run(paged):
        d = tiger.Decoder(target, draft, ids([3]), 40, 11, "avx2", "speculative", 3, "delayed",
                          temperature=temperature, seed=13, guarded=False, target_runtime=rt if paged else None,
                          draft_runtime=rd if paged else None, prefix_cache=paged,
                          prefill_policy="batched" if paged else "serial")
        d.begin(ids([2] * 15))
        out = []
        while True:
            row = d.advance()
            assert row["stop"] != "aborted", row
            out.extend(row["emitted_ids"])
            if row["stop"] != "running":
                break
        logits = np.empty(4, np.float32)
        d.get_committed_logits(logits)
        return out, logits, d.metrics()

    x, a, _ = run(False)
    y, b, cold = run(True)
    z, c, warm = run(True)
    assert x == y == z and cold["target_reused_prompt_tokens"] == 0
    assert warm["target_reused_prompt_tokens"] == warm["draft_reused_prompt_tokens"] == 8
    exact(a, b)
    exact(a, c)
    for runtime in (rt, rd):
        runtime.clear_prefix_cache()
        assert runtime.cache_metrics()["allocated_pages"] == 0


def test_exhaustion_evicts_inactive_prefix_and_retries(tmp_path):
    model = diverse(tmp_path)
    runtime = tiger.CacheRuntime(model, 8, 2, 2)
    a = session(model, runtime, reuse=True)
    full_prefill(a, [0] * 16)
    del a
    assert runtime.cache_metrics()["cached_inactive_pages"] == 2
    b = session(model, runtime)
    full_prefill(b, [1] * 16)
    m = runtime.cache_metrics()
    assert m["evicted_entries"] == 1 and m["allocation_attempts_failed"] == 1
    assert m["active_private_pages"] == 2 and m["prefix_entries"] == 0
    b.reset()
    m = runtime.cache_metrics()
    assert not m["allocated_pages"] and m["resident_bytes"] > 0


def test_complete_expand_to_context_capacity(tmp_path):
    model = model_file(tmp_path, head=None)
    runtime = tiger.CacheRuntime(model, 8, 128, 1)
    prompt = np.tile(ids([0, 1, 2, 0]), 256)
    a = session(model, runtime, reuse=True, kernel="scalar", capacity=1024)
    original = full_prefill(a, prompt)
    assert a.metrics()["length"] == 1024
    assert a.metrics()["kv_blocks"] == 128
    assert runtime.cache_metrics()["free_pages"] == 0
    with pytest.raises(ValueError, match="context overflow"):
        a.forward(1, np.empty(4, np.float32))
    del a
    b = session(model, runtime, reuse=True, kernel="scalar", capacity=1024)
    exact(full_prefill(b, prompt), original)
    assert b.metrics()["reused_prompt_tokens"] == 1016
    assert b.metrics()["output_calls"] == 1
    assert runtime.cache_metrics()["evicted_entries"] == 1
    del b
    runtime.clear_prefix_cache()
    stats = runtime.cache_metrics()
    assert stats["free_pages"] == 128 and stats["active_references"] == stats["cached_references"] == 0
