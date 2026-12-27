import struct
import threading
from time import monotonic

import _tiger_core as tiger
import numpy as np
import pytest

from gguf_fixture import fixture, pack
from test_inference import model_file


def diverse(tmp_path, head=None):
    width = 256 if head == 14 else 32
    blocks = []
    for token in range(4):
        block = pack("e", 0.0625) + bytes((j * (token + 3) + token * 19) % 256 for j in range(16))
        blocks.append(block * (width // 32))
    return model_file(tmp_path, head=head, edits={"token_embd.weight": b"".join(blocks)})


@pytest.mark.parametrize("kernel", ("scalar", "avx2", "avx512"))
@pytest.mark.parametrize("count", range(1, 9))
def test_batch_causality_and_k1(tmp_path, kernel, count):
    model = diverse(tmp_path, None)
    session = tiger.Session(model, 16, kernel, guarded=False)
    expected = np.empty((count, 4), np.float32)
    actual = np.empty_like(expected)
    first = np.empty(4, np.float32)
    session.forward(0, first)
    ids = np.arange(count, dtype=np.uint32) % 4
    handle = session.stage_batch(ids, actual, trace=True)
    trace = np.empty((count, session.batch_trace_rows, session.trace_width), np.float32)
    session.get_staged_trace(handle, trace)
    assert session.metrics()["length"] == 1
    assert session.metrics()["staged_tokens"] == count
    session.rollback(handle)
    alternate = ids.copy()
    alternate[-1] = (int(alternate[-1]) + 1) % 4
    second = np.empty_like(actual)
    h = session.stage_batch(alternate, second)
    np.testing.assert_array_equal(second[:-1], actual[:-1])
    session.rollback(h)
    for t, token in enumerate(ids):
        session.forward(int(token), expected[t])
    if count == 1:
        np.testing.assert_array_equal(actual, expected)
    else:
        np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=1e-6)
    del session, model
    assert np.isfinite(actual).all() and np.isfinite(trace).all()


@pytest.mark.parametrize("accepted", range(9))
def test_exact_logit_index_and_replay(tmp_path, accepted):
    model = diverse(tmp_path, 14)
    s = tiger.Session(model, 10, "avx512", guarded=False)
    prefix = np.array([2, 0], np.uint32)
    ids = np.array([1, 1, 0, 3, 2, 1, 2, 3], np.uint32)
    last, check = np.empty(4, np.float32), np.empty(4, np.float32)
    output = np.empty((8, 4), np.float32)
    s.prefill(prefix, last)
    handle = s.stage_batch(ids, output)
    s.get_committed_logits(check)
    np.testing.assert_array_equal(check, last)
    # Caller owns output. Changing it after return cannot change a commit.
    original = output.copy()
    output.fill(-7)
    s.commit_prefix(handle, accepted)
    s.get_committed_logits(check)
    np.testing.assert_array_equal(check, original[accepted - 1] if accepted else last)
    summary = s.metrics()
    assert summary["length"] == 2 + accepted and summary["staged_tokens"] == 0
    assert summary["committed_tokens"] == 2 + accepted and summary["rejected_tokens"] == 8 - accepted
    with pytest.raises(ValueError, match="stale"):
        s.rollback(handle)
    if accepted == len(ids):
        with pytest.raises(ValueError, match="overflow"):
            s.stage_batch(ids[:1], output[:1])
        return
    fresh = tiger.Session(model, 10, "avx512", guarded=False)
    fresh.prefill(np.concatenate([prefix, ids[:accepted]]), last)
    s.forward(2, check)
    fresh.forward(2, last)
    np.testing.assert_allclose(check, last, rtol=3e-5, atol=1e-6)


def test_transaction_conflicts_and_buffers(tmp_path):
    model = model_file(tmp_path, mask=True)
    s = tiger.Session(model, 4, guarded=False)
    foreign = tiger.Session(model, 4, guarded=False)
    ids = np.array([0, 2], np.uint32)
    out = np.empty((2, 4), np.float32)
    prefix = np.empty(4, np.float32)
    s.forward(0, prefix)
    ghost = foreign.stage_batch(ids, out)
    handle = s.stage_batch(ids, out)
    for conflict in (s.reset, lambda: s.truncate(0), lambda: s.forward(0, prefix),
                     lambda: s.stage_batch(ids, out)):
        with pytest.raises(RuntimeError, match="pending"):
            conflict()
    with pytest.raises(ValueError, match="foreign"):
        s.commit_prefix(ghost, 1)
    with pytest.raises(ValueError, match="exceeds"):
        s.commit_prefix(handle, 3)
    s.rollback(handle)
    foreign.rollback(ghost)
    pristine = out.copy()
    with pytest.raises(ValueError, match="vocabulary"):
        s.stage_batch(np.array([0, 1], np.uint32), out)
    np.testing.assert_array_equal(out, pristine)
    for invalid in (ids.astype(">u4"), ids.astype(np.int32), np.repeat(ids, 2)[::2],
                    np.ndarray(2, np.uint32, buffer=bytearray(9), offset=1)):
        with pytest.raises((TypeError, ValueError)):
            s.stage_batch(invalid, out)
    for bad in (np.zeros((2, 8), np.float32)[:, ::2], out.astype(np.float64), out.ravel(),
                np.zeros((2, 3), np.float32), np.asfortranarray(out)):
        with pytest.raises((ValueError, TypeError)):
            s.stage_batch(ids, bad)
    out.flags.writeable = False
    with pytest.raises(TypeError):
        s.stage_batch(ids, out)
    out.flags.writeable = True
    with pytest.raises(ValueError, match="overlap"):
        s.stage_batch(out.ravel().view(np.uint32)[:2], out)
    new = s.stage_batch(ids, out, optimized=False)
    assert new != handle
    s.cancel()
    with pytest.raises(RuntimeError, match="cancelled"):
        s.commit_prefix(new, 2)
    s.get_committed_logits(prefix)
    assert s.metrics()["length"] == 1


def test_failure_after_all_kv_staged(tmp_path):
    data, _ = fixture(head=0)
    path = tmp_path / "original.gguf"
    path.write_bytes(data)
    file = tiger.GGUFModel(str(path))
    edits = {name: b"\0" * file.tensor_info(name)["bytes"]
             for name in file.tensor_names()
             if name.startswith("blk.") and file.tensor_info(name)["type"] == "Q4_0"}
    edits.update({"token_embd.weight": b"\0" * 18 + (pack("e", 1.0) + b"\x99" * 16) * 3,
                  "output.weight": pack("f", float(np.finfo(np.float32).max)) * 128})
    model = model_file(tmp_path, head=0, edits=edits)
    s = tiger.Session(model, 4, "avx2", guarded=False)
    committed = np.empty(4, np.float32)
    s.forward(0, committed)
    out = np.full((2, 4), 337, np.float32)
    with pytest.raises(RuntimeError, match="nonfinite"):
        s.stage_batch(np.array([0, 1], np.uint32), out)
    np.testing.assert_array_equal(out, 337)
    after = np.empty_like(committed)
    s.get_committed_logits(after)
    np.testing.assert_array_equal(after, committed)
    assert s.metrics()["computed_stage_tokens"] == 2
    handle = s.stage_batch(np.array([0, 0], np.uint32), out)
    s.commit_prefix(handle, 2)
    assert s.metrics()["length"] == 3


def test_cancel_during_stage(tmp_path):
    model = diverse(tmp_path, 14)
    s = tiger.Session(model, 1024, "scalar", guarded=False)
    current = np.empty(4, np.float32)
    s.forward(0, current)
    # Build a nontrivial cache, so the stage is long enough to inject a cancel.
    s.prefill(np.zeros(32, np.uint32), current)
    out = np.full((8, 4), 199, np.float32)
    errors = []
    ids = np.zeros(8, np.uint32)

    def run():
        try:
            s.stage_batch(ids, out)
        except RuntimeError as e:
            errors.append(str(e))

    worker = threading.Thread(target=run)
    worker.start()
    try:
        until = monotonic() + 3
        while monotonic() < until:
            try:
                s.metrics()
            except RuntimeError:
                break
        else:
            pytest.fail("stage never acquired its native lock")
        with pytest.raises(RuntimeError, match="already active"):
            s.reset()
    finally:
        s.cancel()
        worker.join(3)
    assert errors == ["inference cancelled"]
    assert s.metrics()["length"] == 33 and s.metrics()["staged_tokens"] == 0
    np.testing.assert_array_equal(out, 199)
    after = np.empty_like(current)
    s.get_committed_logits(after)
    np.testing.assert_array_equal(after, current)


def py_decode(row, kind):
    if kind == 0:
        return np.frombuffer(row, "<f4").astype(np.float64)
    if kind == 8:
        return struct.unpack("<e", row[:2])[0] * np.frombuffer(row[2:], "i1").astype(np.float64)
    if kind == 2:
        x = list(row[2:])
        return struct.unpack("<e", row[:2])[0] * (np.asarray([a % 16 for a in x] + [a // 16 for a in x]) - 8)
    global_scale = struct.unpack("<e", row[-2:])[0]
    scales = struct.unpack("16b", row[192:208])
    values = []
    for slab in range(2):
        for group in range(4):
            for lane in range(32):
                low = (row[slab*64 + (group % 2)*32 + lane] // (16 if group >= 2 else 1)) % 16
                high = (row[128 + slab*32 + lane] // (4 ** group)) % 4
                values.append((low + 16*high - 32) * scales[len(values)//16] * global_scale)
    return np.array(values)


@pytest.mark.parametrize("kind", [0, 2, 8, 14])
def test_independent_matrix_all_batch_lengths(tmp_path, kind):
    head = None if kind == 2 else kind
    name = "token_embd.weight" if kind == 2 else "output.weight"
    width, size = {0: (32, 128), 2: (32, 18), 8: (32, 34), 14: (256, 210)}[kind]
    rng = np.random.default_rng(2689)
    encoded = []
    for i, scale in enumerate((-0.5, 0, 65504.0, 2**-24)):
        raw = bytearray(rng.integers(0, 256, size, np.uint8).tobytes())
        if kind == 0:
            raw[:] = rng.normal(size=width).astype("<f4").tobytes()
        else:
            pos = 208 if kind == 14 else 0
            raw[pos:pos+2] = pack("e", scale)
        encoded.append(bytes(raw))

    original, _ = fixture(head=head)
    good = tmp_path / "original.gguf"
    good.write_bytes(original)
    info = tiger.GGUFModel(str(good)).tensor_info(name)
    pos = info["absolute_offset"]
    bad = tmp_path / "weights.gguf"
    bad.write_bytes(original[:pos] + b"".join(encoded) + original[pos+info["bytes"]:])
    file = tiger.GGUFModel(str(bad))
    weights = np.array([py_decode(raw, kind) for raw in encoded])
    x = rng.uniform(-1, 1, size=(8, width)).astype(np.float32)
    expected = x.astype(np.float64) @ weights.T
    bound = 1e-6 + 1e-5 * (np.abs(x).astype(np.float64) @ np.abs(weights).T)
    for n in range(1, 9):
        for kernel in ("scalar", "avx2", "avx512"):
            out = np.empty((n, 4), np.float32)
            serial = np.empty_like(out)
            for t in range(n):
                file.batch_rows(name, 0, x[t:t + 1], serial[t:t + 1], kernel)
            file.batch_rows(name, 0, x[:n], out, kernel)
            np.testing.assert_array_equal(serial.view(np.uint32), out.view(np.uint32))
            assert np.max(np.abs(out - expected[:n]) / bound[:n]) <= 1
