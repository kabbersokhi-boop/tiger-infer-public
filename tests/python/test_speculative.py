import threading
from time import monotonic

import _tiger_core as tiger
import numpy as np
import pytest

from gguf_fixture import fixture, pack
from test_inference import model_file


def decoder(target, draft=None, **options):
    eog = np.asarray(options.pop("eog", [3]), dtype=np.uint32)
    return tiger.Decoder(target, draft, eog, guarded=False, **options)


def complete(engine, prefix):
    engine.begin(np.asarray(prefix, np.uint32))
    emitted, rounds = [], []
    while True:
        record = engine.advance()
        rounds.append(record)
        emitted.extend(record["emitted_ids"])
        assert record["logical_output_length"] == len(emitted), record
        assert record["stop"] != "aborted", record
        if record["stop"] != "running":
            return emitted, rounds


def favorite(path, token):
    path.mkdir()
    weights = np.zeros((4, 32), "<f4")
    weights[token] = 1
    return model_file(path, head=0, edits={"output.weight": weights.tobytes()})


@pytest.mark.parametrize("k", range(1, 9))
@pytest.mark.parametrize("schedule", ["eager", "delayed"])
@pytest.mark.parametrize("agree", [True, False])
def test_frontiers_and_exact_output(tmp_path, k, schedule, agree):
    target = favorite(tmp_path / "target", 0)
    draft = target if agree else favorite(tmp_path / "draft", 1)
    prefix = [2, 1]
    strict, _ = complete(decoder(target, limit=13), prefix)
    engine = decoder(target, draft, mode="speculative", schedule=schedule, k=k, limit=13)
    del target, draft
    emitted, rounds = complete(engine, prefix)
    assert emitted == strict and len(emitted) == 13
    assert rounds[0]["accepted"] == (k if agree else 0)
    assert rounds[0]["correction"] == (None if agree else 0)
    assert rounds[0]["bonus"] == (0 if agree else None)
    assert rounds[-1]["pending"] is None
    for i, r in enumerate(rounds):
        assert r["target_frontier"] == r["draft_frontier"] == 2 + r["logical_output_length"] - (r["pending"] is not None)
        assert r["verification_rows"] == r["proposed"] + (i != 0 and rounds[i-1]["pending"] is not None)
        assert r["verification_rows"] <= 8
    assert engine.metrics()["emitted"] == 13


@pytest.mark.parametrize("accepted, capacity, limit, stop", [(True, 8, 7, "official_eog"),
                                                            (False, 8, 7, "official_eog"),
                                                            (True, 3, 7, "context"),
                                                            (True, 8, 1, "limit")])
def test_eog_and_budgets(tmp_path, accepted, capacity, limit, stop):
    target = favorite(tmp_path / "target", 3 if stop == "official_eog" else 0)
    draft = target if accepted else favorite(tmp_path / "draft", 1)
    generated, rounds = complete(decoder(target, draft, context_capacity=capacity,
                                         limit=limit, mode="speculative"), [2])
    assert rounds[-1]["stop"] == stop and rounds[-1]["pending"] is None
    if stop == "official_eog":
        assert generated == [3]
        assert rounds[0]["accepted"] == int(accepted)
        assert rounds[0]["correction"] == (None if accepted else 3)
    else:
        assert len(generated) == min(capacity - 1, limit)


@pytest.mark.parametrize("isa", ["scalar", "avx2", "avx512"])
@pytest.mark.parametrize("head", [None, 0, 8, 14])
def test_canonical_trace_cache_and_continuation(tmp_path, isa, head):
    width = 256 if head == 14 else 32
    rng = np.random.default_rng(78)
    packed = (pack("e", .125) + rng.integers(0, 256, 16, np.uint8).tobytes())
    packed += pack("e", -.0625) + rng.integers(0, 256, 16, np.uint8).tobytes()
    embedding = packed * (width * 4 // 64)
    model = model_file(tmp_path, head=head, edits={"token_embd.weight": embedding})
    a = tiger.Session(model, 16, isa, guarded=False)
    b = tiger.Session(model, 16, isa, guarded=False)
    prefix = np.array([1, 0], np.uint32)
    ids = np.array([0, 1, 3, 2, 1, 0, 2, 3], np.uint32)
    x = np.empty((8, 4), np.float32)
    y = np.empty_like(x)
    shape = (8, a.batch_trace_rows, a.trace_width)
    u, v = np.empty(shape, np.float32), np.empty(shape, np.float32)
    a.prefill(prefix, x[0])
    b.prefill(prefix, y[0])
    ha = a.stage_batch(ids, x, trace=True)
    hb = b.stage_batch(ids, y, optimized=False, trace=True)
    a.get_staged_trace(ha, u)
    b.get_staged_trace(hb, v)
    np.testing.assert_array_equal(x.view(np.uint32), y.view(np.uint32))
    np.testing.assert_array_equal(u.view(np.uint32), v.view(np.uint32))
    a.commit_prefix(ha, 5)
    b.commit_prefix(hb, 5)
    kv = model.config()["kv_bytes_per_token_fp16"] // 2
    one, two = np.empty(kv, np.uint16), np.empty(kv, np.uint16)
    for pos in range(7):
        a.copy_committed_kv(pos, one)
        b.copy_committed_kv(pos, two)
        np.testing.assert_array_equal(one, two)
    with pytest.raises(ValueError, match="committed"):
        a.copy_committed_kv(7, one)
    a.forward(2, x[0])
    b.forward(2, y[0])
    np.testing.assert_array_equal(x[0].view(np.uint32), y[0].view(np.uint32))


def test_mapping_validation_and_input_buffers(tmp_path):
    model = model_file(tmp_path, mask=True)

    def edit(entries):
        i = next(i for i, item in enumerate(entries) if item[0] == "tokenizer.ggml.tokens")
        entries[i] = ("tokenizer.ggml.tokens", 9, (8, ["A", "b", "ab", "<eos>"]))
        j = next(i for i, item in enumerate(entries) if item[0] == "tokenizer.ggml.token_type")
        entries[j] = ("tokenizer.ggml.token_type", 9, (5, [1, 5, 1, 3]))

    path = tmp_path / "changed.gguf"
    path.write_bytes(fixture(metadata_change=edit)[0])
    mismatch = tiger.Model(str(path), guarded=False)
    with pytest.raises(ValueError, match="tokenizer.ggml.tokens"):
        decoder(model, mismatch, mode="speculative")
    with pytest.raises(ValueError, match="EOG"):
        decoder(model, eog=[0, 1])
    with pytest.raises(ValueError, match="options"):
        decoder(model, mode="lookup", temperature=.8)
    d = decoder(model, limit=1)
    for bad in (np.array([1], np.uint32), np.array([], np.uint32)):
        with pytest.raises(ValueError, match="prompt"):
            d.begin(bad)
    for bad in (np.array([0], ">u4"), np.array([0, 0, 0, 0], np.uint32)[::2]):
        with pytest.raises(TypeError):
            d.begin(bad)
    complete(d, [0])
    out = np.empty(4, np.float32)
    out.flags.writeable = False
    with pytest.raises(TypeError):
        d.get_committed_logits(out)


def test_lookup_sampling_and_adaptive(tmp_path):
    model = favorite(tmp_path / "target", 0)
    target = decoder(model, limit=10)
    expected, _ = complete(target, [1, 2, 0, 0, 1, 2])
    for mode in ("lookup", "adaptive"):
        draft = model if mode == "adaptive" else None
        d = decoder(model, draft, mode=mode, k=2, limit=10)
        ids, rounds = complete(d, [1, 2, 0, 0, 1, 2])
        assert ids == expected
        sources = {r["source"] for r in rounds}
        assert ("lookup" if mode == "lookup" else "draft") in sources
    results = [
        complete(decoder(model, model, mode="speculative", schedule="delayed",
                         k=2, limit=8, temperature=.95, seed=2876), [0])[0]
        for _ in range(2)
    ]
    assert results[0] == results[1]


def test_gil_and_cancel(tmp_path):
    model = model_file(tmp_path)
    d = decoder(model, model, mode="speculative", k=8, kernel="scalar", limit=8)
    d.begin(np.zeros(100, dtype=np.uint32))
    r = []
    thread = threading.Thread(target=lambda: r.append(d.advance()))
    thread.start()
    try:
        timeout = monotonic() + 3
        while monotonic() < timeout:
            try:
                d.metrics()
            except RuntimeError:
                break
        else:
            pytest.fail("native decoder did not expose an active interval with the GIL released")
        with pytest.raises(RuntimeError, match="already executing"):
            d.advance()
    finally:
        d.cancel()
        thread.join(3)
    assert len(r) == 1 and r[0]["stop"] == "aborted" and not r[0]["emitted_ids"]
    assert d.metrics()["emitted"] == 0


def transition_model(path, mapping):
    path.mkdir()
    raw, _ = fixture(head=0)
    path.joinpath("layout.gguf").write_bytes(raw)
    file = tiger.GGUFModel(str(path / "layout.gguf"))
    edits = {name: bytes(file.tensor_info(name)["bytes"]) for name in file.tensor_names()
             if name.startswith("blk.") and file.tensor_info(name)["type"] == "Q4_0"}
    embeddings = []
    weights = np.zeros((4, 32), "<f4")
    for current, predicted in enumerate(mapping):
        nibbles = bytearray(b"\x88" * 16)
        nibbles[current] = 0x89
        embeddings.append(pack("e", 1.) + nibbles)
        weights[predicted, current] = 1
    edits["token_embd.weight"] = b"".join(embeddings)
    edits["output.weight"] = weights.tobytes()
    return model_file(path, head=0, edits=edits)


@pytest.mark.parametrize("schedule", ["eager", "delayed"])
def test_partial_commit_correction_then_eog_bonus(tmp_path, schedule):
    target = transition_model(tmp_path / "target", [1, 0, 0, 0])
    draft = transition_model(tmp_path / "draft", [0, 0, 0, 0])
    d = decoder(target, draft, mode="speculative", schedule=schedule, k=2, limit=5)
    emitted, rounds = complete(d, [2])
    assert emitted == [0, 1, 0, 1, 0]
    assert rounds[0]["candidate_ids"] == [0, 0]
    assert rounds[0]["accepted"] == 1 and rounds[0]["first_rejected"] == 1
    assert rounds[0]["correction"] == 1
    expected = decoder(target, limit=5)
    complete(expected, [2])
    a, b = np.empty(4, np.float32), np.empty(4, np.float32)
    d.get_committed_logits(a)
    expected.get_committed_logits(b)
    np.testing.assert_array_equal(a.view(np.uint32), b.view(np.uint32))

    stop_target = transition_model(tmp_path / "stop_target", [3, 1, 0, 0])
    stop = decoder(stop_target, draft, mode="speculative", schedule=schedule, k=1, limit=5)
    emitted, rounds = complete(stop, [2])
    assert emitted == [0, 3] and rounds[0]["bonus"] == 3
    assert rounds[0]["stop"] == "official_eog" and rounds[0]["pending"] is None


def test_native_failure_inside_target_verifier(tmp_path):
    target_path = tmp_path / "target"
    target_path.mkdir()
    raw, _ = fixture(head=0)
    layout = target_path / "layout.gguf"
    layout.write_bytes(raw)
    file = tiger.GGUFModel(str(layout))
    edits = {name: bytes(file.tensor_info(name)["bytes"]) for name in file.tensor_names()
             if name.startswith("blk.") and file.tensor_info(name)["type"] == "Q4_0"}
    edits["token_embd.weight"] = bytes(18) + (pack("e", 1.0) + b"\x99" * 16) * 3
    edits["output.weight"] = pack("f", float(np.finfo(np.float32).max)) * 128
    target = model_file(target_path, head=0, edits=edits)
    draft = favorite(tmp_path / "draft", 1)
    d = decoder(target, draft, mode="speculative", k=2, limit=3)
    d.begin(np.array([0], dtype=np.uint32))
    r = d.advance()
    assert r["stop"] == "aborted" and "nonfinite" in r["error"]
    assert r["candidate_ids"] == [1, 1] and r["verification_rows"] == 2
    assert r["emitted_ids"] == [] and r["target_frontier"] is None and r["draft_frontier"] is None
    with pytest.raises(RuntimeError, match="unavailable"):
        d.get_committed_logits(np.empty(4, np.float32))


def test_strict_memory_and_context_admission(tmp_path):
    with pytest.raises(RuntimeError, match="ceiling"):
        tiger.MemoryReservation(2_000_000_000)
    model = model_file(tmp_path)
    with pytest.raises(ValueError, match="context"):
        decoder(model, context_capacity=2049)
    with pytest.raises(ValueError, match="context"):
        decoder(model, model, mode="speculative", context_capacity=1025)
