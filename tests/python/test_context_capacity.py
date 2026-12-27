"""Extended context fixtures running the actual C++ attention and page managers."""
import numpy as np
import pytest

import _tiger_core as tiger
from test_batch import diverse
from test_paged_cache import exact, full_prefill, ids, kv, session


def test_admitted_runtime_and_sized_sessions(tmp_path):
    model = diverse(tmp_path, 8)
    base = tiger.CacheRuntime(model, page_size=16)
    large = tiger.CacheRuntime(model, page_size=16, context_capacity=2048)
    assert base.cache_metrics()["capacity_pages"] == 72
    assert large.cache_metrics()["capacity_pages"] == 136
    assert large.cache_metrics()["context_capacity"] == 2048
    with pytest.raises(ValueError, match="capacity"):
        session(model, base, capacity=1025)
    with pytest.raises(ValueError, match="capacity"):
        tiger.CacheRuntime(model, context_capacity=4096)
    small = session(model, large, capacity=1024).metrics()
    normal = session(model, base, capacity=1024).metrics()
    assert small["reserved_bytes"] == normal["reserved_bytes"]
    extended = session(model, large, capacity=2048).metrics()
    assert extended["rope_bytes"] == 2 * small["rope_bytes"]


def test_full_extended_bitwise_prefix_and_rollback(tmp_path):
    model = diverse(tmp_path, 8)
    capacity = 2048
    pool = tiger.CacheRuntime(model, page_size=8, context_capacity=capacity)
    prompt = np.arange(capacity, dtype=np.uint32) % 4
    serial = session(model, policy="serial", capacity=capacity)
    expected = full_prefill(serial, prompt)
    canonical = kv(serial, model, len(prompt))
    with pytest.raises(ValueError, match="overflow"):
        serial.forward(0, expected.copy())
    del serial

    batch = session(model, pool, reuse=True, capacity=capacity)
    exact(full_prefill(batch, prompt), expected)
    np.testing.assert_array_equal(kv(batch, model, len(prompt)), canonical)
    del batch

    warm = session(model, pool, reuse=True, capacity=capacity)
    exact(full_prefill(warm, prompt), expected)
    assert warm.metrics()["reused_prompt_tokens"] == 2040
    warm.truncate(2047)
    staged = np.empty((1, 4), np.float32)
    handle = warm.stage_batch(prompt[-1:], staged)
    warm.rollback(handle)
    assert warm.metrics()["length"] == 2047
    warm.forward(int(prompt[-1]), staged[0])
    exact(staged[0], expected)
    warm.truncate(2039)
    crossing = np.empty((8, 4), np.float32)
    handle = warm.stage_batch(prompt[2039:2047], crossing)
    warm.rollback(handle)
    assert warm.metrics()["length"] == 2039
    assert pool.cache_metrics()["cow_pages"] >= 1
    exact(full_prefill(warm, prompt[2039:]), expected)
    observed = kv(warm, model, len(prompt))
    np.testing.assert_array_equal(observed[[1023, 1024, 1025, 2047]], canonical[[1023, 1024, 1025, 2047]])
    del warm
    pool.clear_prefix_cache()
    assert pool.cache_metrics()["allocated_pages"] == 0


def test_extended_exhaustion_and_cancel_preserve_commit(tmp_path):
    model = diverse(tmp_path, 8)
    pool = tiger.CacheRuntime(model, page_size=8, pool_pages=128, context_capacity=2048)
    owned = session(model, pool, capacity=2048)
    expected = full_prefill(owned, np.arange(1024, dtype=np.uint32) % 4)
    output = np.full(4, -512, np.float32)
    with pytest.raises(tiger.CacheExhausted):
        owned.forward(0, output)
    assert owned.metrics()["length"] == 1024
    assert np.all(output == -512)
    owned.get_committed_logits(output)
    exact(output, expected)
    owned.truncate(1023)
    owned.cancel()
    with pytest.raises(tiger.Cancelled):
        owned.prefill(ids([1, 2, 3]), output)
    assert owned.metrics()["length"] == 1023
