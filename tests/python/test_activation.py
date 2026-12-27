import _tiger_core as tiger
import numpy as np
import pytest

from test_inference import model_file


@pytest.mark.parametrize("blocks", [1, 2, 3, 28, 48])
def test_projection_matches_two_independent_references(blocks):
    rng = np.random.default_rng(9127 + blocks)
    rows = 11
    nibbles = rng.integers(0, 16, (rows, blocks, 32), dtype=np.uint8)
    scales = rng.uniform(-.25, .25, (rows, blocks)).astype("<f2")
    scales[0, :] = 0
    scales[1, :] = np.float16(np.finfo(np.float16).smallest_subnormal)
    scales[2, :] = -64
    raw = np.empty((rows, blocks, 18), np.uint8)
    raw[:, :, :2] = scales.view(np.uint8).reshape(rows, blocks, 2)
    raw[:, :, 2:] = nibbles[:, :, :16] | (nibbles[:, :, 16:] << 4)
    unaligned = np.empty(raw.size + 1, np.uint8)
    packed = unaligned[1:].reshape(rows, -1)
    packed[:] = raw.reshape(rows, -1)
    x = rng.standard_normal((blocks, 32), dtype=np.float32)
    if blocks > 1:
        x[-1, :] = 0
    source = x.astype(np.float64)
    peak = np.max(np.abs(source), axis=1, keepdims=True)
    divisor = np.where(peak == 0, 1., peak)
    scale = np.where(peak == 0, 1., peak / 127)
    signed = nibbles.astype(np.int32) - 8
    codes = np.copysign(np.floor(np.abs(source) * 127 / divisor + .5), source).astype(np.int32)
    expected_dots = np.sum(signed * codes, axis=-1, dtype=np.int64)
    expected = np.sum(scales.astype(np.float64) * scale.T * expected_dots, axis=-1)
    weights = scales.astype(np.float64)[..., None] * signed
    fp64 = np.sum(weights * source, axis=(1, 2))
    reconstruction = np.sum(np.abs(weights) * (scale / 2), axis=(1, 2))
    scale_rounding = 16 * np.finfo(np.float64).eps * np.sum(np.abs(weights) * peak, axis=(1, 2))
    summation = (32 * blocks + 4) * np.finfo(np.float64).eps * np.sum(
        np.abs(weights) * (np.abs(source) + np.abs(scale * codes)), axis=(1, 2))
    numerics = summation + np.spacing(np.abs(expected).astype(np.float32)).astype(np.float64) / 2
    a, b = (np.empty(rows, np.float32) for _ in range(2))
    workspace = tiger.Int8Workspace(x.size)
    workspace.gemv(packed, x.ravel(), a, "scalar")
    workspace.gemv(packed, x.ravel(), b, "vnni")
    np.testing.assert_array_equal(a.view(np.uint32), b.view(np.uint32))
    assert np.all(np.abs(b - expected) <= numerics)
    assert np.all(np.abs(b - fp64) <= numerics + reconstruction + scale_rounding)


def test_invalid_array_and_aliasing():
    workspace = tiger.Int8Workspace(32)
    packed = np.zeros((1, 18), np.uint8)
    x, y = np.zeros(32, np.float32), np.empty(1, np.float32)
    for invalid in (x.astype(">f4"), x.astype(np.float64), np.zeros(64, np.float32)[::2],
                    np.ndarray((32,), dtype=np.float32, buffer=bytearray(129), offset=1)):
        with pytest.raises((TypeError, ValueError)):
            workspace.gemv(packed, invalid, y)
    with pytest.raises(ValueError, match="overlap"):
        workspace.gemv(packed, x, x[:1])
    with pytest.raises(ValueError, match="overlap"):
        workspace.gemv(packed, x, packed[0, :4].view(np.float32))
    with pytest.raises(ValueError, match="shape"):
        workspace.gemv(packed[:, :17].copy(), x, y)
    y.flags.writeable = False
    with pytest.raises(TypeError):
        workspace.gemv(packed, x, y)


def test_cache_policy_isolation_and_same_policy_replay(tmp_path):
    model = model_file(tmp_path, head=8)
    pool = tiger.CacheRuntime(model, page_size=8)
    ids = np.array([0, 1, 2] * 3, np.uint32)
    outputs = {}
    for activation, expected_reuse in [("fp32", 0), ("int8_vnni", 0), ("fp32", 8), ("int8_vnni", 8)]:
        session = tiger.Session(model, 24, "avx512", runtime=pool, guarded=False, prefix_cache=True,
                                activation_policy=activation)
        out = np.empty(4, np.float32)
        session.prefill(ids, out)
        state = session.metrics()
        assert state["reused_prompt_tokens"] == expected_reuse
        assert state["vnni_projections"] == (7 * (len(ids) - expected_reuse) if activation == "int8_vnni" else 0)
        assert (state["activation_workspace_bytes"] > 0) == (activation == "int8_vnni")
        assert state["activation_policy"] == activation
        if activation in outputs:
            np.testing.assert_array_equal(outputs[activation], out)
        outputs[activation] = out.copy()
        del session
    assert pool.cache_metrics()["active_references"] == 0
    pool.clear_prefix_cache()
    assert pool.cache_metrics()["allocated_pages"] == 0


def test_experimental_mode_limits_and_transaction(tmp_path):
    model = model_file(tmp_path)
    exp = {"activation_policy":"int8_vnni", "guarded":False}
    with pytest.raises(ValueError, match="serial prefill"):
        tiger.Session(model, prefill_policy="batched", **exp)
    with pytest.raises(ValueError, match="target-only"):
        tiger.Decoder(model, None, np.array([3], np.uint32), mode="lookup", **exp)
    session = tiger.Session(model, 16, **exp)
    out = np.empty(4, np.float32)
    session.forward(0, out)
    expected = out.copy()
    with pytest.raises(ValueError, match="staged verification"):
        session.stage_batch(np.array([1], np.uint32), out.reshape(1, -1))
    session.cancel()
    with pytest.raises(tiger.Cancelled):
        session.forward(1, out)
    np.testing.assert_array_equal(out, expected)
    assert session.metrics()["length"] == 1
    decoder = tiger.Decoder(model, None, np.array([3], np.uint32), limit=1, **exp)
    decoder.begin(np.array([0], np.uint32))
    assert decoder.metrics()["activation_policy"] == "int8_vnni"
    assert decoder.metrics()["vnni_projections"] == 7
    assert decoder.advance()["emitted_ids"]
