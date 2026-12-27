import gc
import os
from pathlib import Path

import _tiger_core as tiger
import numpy as np
import pytest

from gguf_fixture import fixture, pack
from thermal_guard import ThermalGuard, ThermalLimit


def model_file(tmp_path, data):
    path = tmp_path / "test.gguf"
    path.write_bytes(data)
    return path


def mutate(data, offset, replacement):
    return data[:offset] + replacement + data[offset + len(replacement):]


@pytest.mark.parametrize("alignment", [None, 8, 24, 64])
@pytest.mark.parametrize("head", [None, 8, 14])
def test_parse(tmp_path, alignment, head):
    data, _ = fixture(head=head, alignment=alignment)
    path = model_file(tmp_path, data)
    model = tiger.GGUFModel(str(path))
    config = model.config()
    assert config["tied_embeddings"] == (head is None)
    assert model.metadata_array("tokenizer.ggml.tokens") == ["a", "b", "ab", "<eos>"]
    assert model.metadata()["tokenizer.ggml.token_type"]["element_type_code"] == 5
    intervals = sorted((model.tensor_info(name) for name in model.tensor_names()),
                       key=lambda x: x["absolute_offset"])
    for info in intervals:
        assert info["absolute_offset"] % (alignment or 32) == 0
        assert info["row_bytes"] * info["rows"] == info["bytes"]
    assert intervals[-1]["absolute_offset"] + intervals[-1]["bytes"] == len(data)
    width = config["embedding"]
    out = np.empty(width, np.float32)
    model.read_row("token_embd.weight", 2, out)
    np.testing.assert_array_equal(out, 0.5)
    model.read_row("output_norm.weight", 0, out)
    np.testing.assert_array_equal(out, 0.5)
    if head is not None:
        model.read_row("output.weight", 2, out)
        expected = (np.tile([1.5, -1.5], 16) if head == 8
                    else np.tile(np.repeat([15, -1, -17, 31], 32), 2))
        np.testing.assert_array_equal(out, expected)
        result = np.empty(2, np.float32)
        x = np.arange(width, dtype=np.float32) / width
        model.gemv_rows("output.weight", 2, x, result, "scalar")
        np.testing.assert_array_equal(result, np.sum(expected * x, dtype=np.float64))
        for kernel in ("avx2", "avx512"):
            model.gemv_rows("output.weight", 2, x, result, kernel)
            np.testing.assert_array_equal(result, np.sum(expected * x, dtype=np.float64))


@pytest.mark.parametrize(("label", "fmt", "item"), [
    ("magic", "I", 0), ("version", "I", 2), ("endian", "I", 0x03000000),
    ("tensor count", "Q", 1 << 63), ("metadata count", "Q", 4097),
    ("string", "Q", 2**64 - 1), ("array", "Q", 1_000_001),
    ("rank zero", "I", 0), ("rank high", "I", 5), ("type", "I", 99),
    ("zero dimension", "Q", 0), ("nonwhole quant", "Q", 16),
    ("overflow", "Q", 2**64 - 32), ("wrong shape", "Q", 64),
    ("misaligned", "Q", 1), ("outside", "Q", 2**64 - 32), ("overlap", "Q", 0),
    ("unsupported alignment", "I", 12), ("invalid bool", "B", 2), ("quant version", "I", 1),
])
def test_bad_field(tmp_path, label, fmt, item):
    data, offsets = fixture(alignment=32)
    dispatch = {
        "magic": 0, "version": 4, "endian": 4, "tensor count": 8, "metadata count": 16,
        "string": offsets["general.architecture"], "array": offsets["tokenizer.ggml.tokens"] + 4,
        "rank zero": offsets["token_embd.weight/rank"], "rank high": offsets["token_embd.weight/rank"],
        "type": offsets["token_embd.weight/type"], "zero dimension": offsets["token_embd.weight/dimensions"],
        "nonwhole quant": offsets["token_embd.weight/dimensions"],
        "overflow": offsets["token_embd.weight/dimensions"] + 8,
        "wrong shape": offsets["qwen2.embedding_length"],
        "misaligned": offsets["token_embd.weight/offset"], "outside": offsets["token_embd.weight/offset"],
        "overlap": offsets["output_norm.weight/offset"], "unsupported alignment": offsets["general.alignment"],
        "invalid bool": offsets["tokenizer.ggml.add_bos_token"],
        "quant version": offsets["general.quantization_version"],
    }
    path = model_file(tmp_path, mutate(data, dispatch[label], pack(fmt, item)))
    with pytest.raises((ValueError, OverflowError)):
        tiger.GGUFModel(str(path))


@pytest.mark.parametrize("cut", [8, 23, "string", "array", -1])
def test_truncation(tmp_path, cut):
    data, offsets = fixture()
    if cut == "string":
        cut = offsets["general.architecture"] + 9
    if cut == "array":
        cut = offsets["tokenizer.ggml.tokens"] + 18
    with pytest.raises(ValueError):
        tiger.GGUFModel(str(model_file(tmp_path, data[:cut])))


@pytest.mark.parametrize("kind", ["duplicate metadata", "duplicate tensor", "unsupported arch",
                                  "missing tensor", "shard", "nested array"])
def test_bad_schema(tmp_path, kind):
    def metadata(entries):
        if kind == "duplicate metadata":
            entries.append(entries[0])
        if kind == "unsupported arch":
            entries[0] = ("general.architecture", 8, "llama")
        if kind == "shard":
            entries.append(("split.count", 4, 1))

    def tensors(entries):
        if kind == "duplicate tensor":
            entries.append(entries[0])
        if kind == "missing tensor":
            entries.pop()

    data, p = fixture(metadata_change=metadata, tensor_change=tensors)
    if kind == "nested array":
        data = mutate(data, p["tokenizer.ggml.tokens"], pack("I", 9))
    with pytest.raises(ValueError):
        tiger.GGUFModel(str(model_file(tmp_path, data)))


@pytest.mark.parametrize(("head", "tensor"), [
    (None, "output_norm.weight"), (None, "blk.0.ffn_down.weight"),
    (8, "output.weight"), (14, "output.weight"),
])
def test_invalid_numeric_cleanup(tmp_path, head, tensor):
    data, _ = fixture(head=head, bad_numeric=tensor)
    path = model_file(tmp_path, data)
    descriptor_count = len(list(Path("/proc/self/fd").iterdir()))
    for _ in range(3):
        with pytest.raises(ValueError, match="nonfinite"):
            tiger.GGUFModel(str(path))
        assert str(path) not in Path("/proc/self/maps").read_text()
    assert len(list(Path("/proc/self/fd").iterdir())) == descriptor_count


def test_non_regular(tmp_path):
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    for path in (tmp_path, fifo):
        with pytest.raises(ValueError, match="regular"):
            tiger.GGUFModel(str(path))


def test_metadata_scalar_types(tmp_path):
    from gguf_fixture import FORMATS

    def metadata(entries):
        for code in FORMATS:
            entries.append((f"test.scalar_{code}", code, 1))
        entries.append(("test.array", 9, (11, [-4, 31])))

    data, _ = fixture(metadata_change=metadata)
    model = tiger.GGUFModel(str(model_file(tmp_path, data)))
    for code in FORMATS:
        assert model.metadata()[f"test.scalar_{code}"] == 1
    assert model.metadata_array("test.array") == [-4, 31]


def test_view_lifetime_and_readonly(tmp_path):
    data, _ = fixture()
    path = model_file(tmp_path, data)
    count = len(list(Path("/proc/self/fd").iterdir()))
    for _ in range(5):
        model = tiger.GGUFModel(str(path))
        view = model.tensor_bytes("token_embd.weight")
        again = model.tensor_bytes("token_embd.weight")
        assert np.shares_memory(view, again) and not view.flags.owndata
        assert not view.flags.writeable and view.dtype == np.uint8
        with pytest.raises(ValueError):
            view[0] = 0
        with pytest.raises(ValueError):
            view.setflags(write=True)
        assert len(list(Path("/proc/self/fd").iterdir())) == count
        segment = view[:18]
        del model, view, again
        gc.collect()
        assert str(path) in Path("/proc/self/maps").read_text()
        assert bytes(segment) == pack("e", 0.5) + b"\x99" * 16
        del segment
        assert str(path) not in Path("/proc/self/maps").read_text()


@pytest.mark.parametrize("kernel", ["scalar", "avx2", "avx512"])
def test_failed_gemv_does_not_damage_model(tmp_path, kernel):
    data, _ = fixture()
    model = tiger.GGUFModel(str(model_file(tmp_path, data)))
    x = np.ones(32, np.float32)
    out = np.empty(4, np.float32)
    x[-1] = np.inf
    with pytest.raises(ValueError, match="finite"):
        model.gemv("token_embd.weight", x, out, kernel)
    x[-1] = 1
    model.gemv("token_embd.weight", x, out, kernel)
    np.testing.assert_array_equal(out, 16)
    with pytest.raises(ValueError):
        model.gemv_rows("token_embd.weight", 1, x, out, kernel)
    with pytest.raises(ValueError, match="overlap"):
        model.gemv("token_embd.weight", x, x[:4], kernel)


def thermal(readings, trips=None, **settings):
    ticks = [0]
    samples = iter(readings)

    def sleep(secs):
        ticks[0] += secs

    def sensor():
        value = next(samples)
        return {"package": value} if value is not None else {}, trips or {}

    return ThermalGuard(sensor=sensor, sleep=sleep, clock=lambda: ticks[0], **settings), ticks


def test_thermal_cooldown():
    guard, ticks = thermal([95, 89, 85, 84])
    guard.check("test")
    assert ticks[0] == 6 and len(guard.samples) == 4


def test_thermal_trip_and_timeout():
    guard, ticks = thermal([90, 87, 90, 90], {"critical": 95}, max_wait=5)
    with pytest.raises(ThermalLimit):
        guard.check("test")
    assert ticks[0] == 5
    assert guard.samples[0]["stop_c"] == 90 and guard.samples[0]["resume_below_c"] == 80


def test_thermal_unavailable():
    guard, ticks = thermal([None])
    guard.check("test")
    assert ticks[0] == 0 and guard.samples[0]["max_c"] is None
