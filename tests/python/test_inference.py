import threading
from time import monotonic

import _tiger_core as tiger
import numpy as np
import pytest

from gguf_fixture import fixture, pack


def model_file(tmp_path, *, head=14, edits=None, mask=False):
    def metadata(entries):
        if mask:
            i = next(i for i, field in enumerate(entries) if field[0] == "tokenizer.ggml.token_type")
            entries[i] = ("tokenizer.ggml.token_type", 9, (5, [1, 5, 1, 3]))

    data, _ = fixture(head=head, metadata_change=metadata)
    path = tmp_path / "session.gguf"
    if edits:
        ref = tmp_path / "ref.gguf"
        ref.write_bytes(data)
        m = tiger.GGUFModel(str(ref))
        data = bytearray(data)
        for name, content in edits.items():
            info = m.tensor_info(name)
            first = info["absolute_offset"]
            assert len(content) == info["bytes"]
            data[first:first + len(content)] = content
    path.write_bytes(data)
    return tiger.Model(str(path), guarded=False)


@pytest.mark.parametrize("kernel", ["scalar", "avx2", "avx512"])
@pytest.mark.parametrize("head", [None, 8, 14])
def test_session_lifetime_replay(tmp_path, kernel, head):
    model = model_file(tmp_path, head=head)
    s = tiger.Session(model, 8, kernel, guarded=False)
    config = model.config()
    y = np.empty(4, np.float32)
    prompt = np.array([0, 2, 1, 0], np.uint32)
    with pytest.raises(RuntimeError):
        s.next_token()
    s.prefill(prompt, y)
    initial = y.copy()
    assert s.metrics()["output_calls"] == 1
    assert s.metrics()["kv_bytes"] == 8 * config["kv_bytes_per_token_fp16"]
    independent = tiger.Session(model, 8, kernel, guarded=False)
    for token in prompt:
        independent.forward(int(token), y)
    np.testing.assert_array_equal(initial, y)
    assert independent.next_token() == s.next_token()
    s.truncate(1)
    with pytest.raises(RuntimeError):
        s.next_token()
    del independent, model
    s.prefill(prompt[1:], y)
    np.testing.assert_array_equal(initial, y)
    s.reset()
    s.prefill(prompt, y)
    np.testing.assert_array_equal(initial, y)


def test_vocabulary_and_buffers(tmp_path):
    model = model_file(tmp_path, head=8, mask=True)
    assert model.token_mask() == b"\x01\x00\x01\x01"
    s = tiger.Session(model, 2, guarded=False)
    y = np.empty(4, np.float32)
    with pytest.raises(ValueError, match="capacity"):
        tiger.Session(model, 2049, guarded=False)
    with pytest.raises(ValueError, match="vocabulary"):
        s.forward(1, y)
    for ids in (np.zeros(2, np.int32), np.zeros(2, ">u4"), np.zeros(4, np.uint32)[::2]):
        with pytest.raises((TypeError, ValueError)):
            s.prefill(ids, y)
    with pytest.raises(ValueError, match="overlap"):
        s.prefill(y.view(np.uint32)[:1], y)
    with pytest.raises(ValueError):
        s.prefill(np.array([], np.uint32), y)
    y.flags.writeable = False
    with pytest.raises(TypeError):
        s.forward(0, y)
    y.flags.writeable = True
    s.prefill(np.array([0, 2], np.uint32), y)
    assert np.isneginf(y[1]) and s.next_token() in {0, 2, 3}
    with pytest.raises(ValueError, match="overflow"):
        s.forward(0, y)
    assert s.metrics()["length"] == 2
    with pytest.raises(ValueError):
        s.truncate(3)


def test_cancel_in_progress_releases_gil_and_rolls_back(tmp_path):
    model = model_file(tmp_path)
    s = tiger.Session(model, 1024, "scalar", guarded=False)
    y = np.empty(4, np.float32)
    s.forward(0, y)
    winner = s.next_token()
    errors = []

    def work():
        try:
            s.prefill(np.zeros(1023, np.uint32), y)
        except RuntimeError as exc:
            errors.append(str(exc))

    worker = threading.Thread(target=work)
    worker.start()
    deadline = monotonic() + 5
    try:
        while monotonic() < deadline:
            try:
                s.metrics()
            except RuntimeError as exc:
                assert "already active" in str(exc)
                break
        else:
            pytest.fail("worker did not enter its native computation")
        with pytest.raises(RuntimeError, match="already active"):
            s.reset()
    finally:
        s.cancel()
        worker.join(timeout=5)
    assert not worker.is_alive() and errors == ["inference cancelled"]
    assert s.metrics()["length"] == 1 and s.next_token() == winner
    s.reset()
    s.forward(0, y)
    assert s.next_token() == winner


def test_forward_failure_preserves_commit(tmp_path):
    # Finite GGUF data can still produce a KV value that fails FP16 admission.
    bias = pack("f", 70000.0) * 16
    model = model_file(tmp_path, head=8, edits={"blk.0.attn_v.bias": bias})
    session = tiger.Session(model, 4, "scalar", guarded=False)
    out = np.full(4, 13, np.float32)
    for _ in range(2):
        with pytest.raises(ValueError, match="binary16"):
            session.forward(0, out)
        assert session.metrics()["length"] == 0
        np.testing.assert_array_equal(out, 13)


def test_trace_masks_future_and_keeps_shapes(tmp_path):
    model = model_file(tmp_path, head=None)
    s = tiger.Session(model, 4, guarded=False)
    cfg = model.config()
    out = np.empty(4, np.float32)
    selected = np.array([0], np.uint32)
    trace = np.empty((2, s.trace_width), np.float32)
    with pytest.raises(ValueError, match="trace"):
        s.trace(0, out, selected, trace[:, :-1].copy())
    s.trace(0, out, selected, trace)
    h = cfg["embedding"]
    kv = cfg["head_dimension"] * cfg["kv_heads"]
    values = trace[0, 2 * h + kv:2 * h + 2 * kv]
    attention = trace[0, 2 * h + 2 * kv:3 * h + 2 * kv]
    expected = np.repeat(values.reshape(2, -1).astype(np.float16), 2, axis=0).ravel()
    np.testing.assert_array_equal(attention, expected)
