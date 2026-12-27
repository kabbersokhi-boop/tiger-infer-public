import os
import struct
import subprocess
import sys
import threading
import weakref

import _tiger_core as tiger
import numpy as np
import pytest

from reference import errors, fixture, oracle


GEMV = [tiger.gemv_scalar, tiger.gemv_avx2, tiger.gemv_avx512]
RMS = [tiger.rmsnorm_scalar, tiger.rmsnorm]


@pytest.mark.parametrize("kernel", GEMV)
@pytest.mark.parametrize("half", [0x3C00, 0xBC00, 0, 0x8000, 1, 0x83FF, 0x7BFF, 0xFBFF])
def test_hand_block(kernel, half):
    # Selecting each lane independently detects ordering even when sums agree.
    payload = struct.pack("<H", half) + bytes(i | ((15 - i) << 4) for i in range(16))
    packed = np.frombuffer(b"\x00" + payload, dtype=np.uint8, offset=1).reshape(1, 18)
    scale = struct.unpack("<e", payload[:2])[0]
    out = np.empty(1, dtype=np.float32)
    for lane, x in enumerate(np.eye(32, dtype=np.float32)):
        kernel(packed, x, out)
        quant = lane - 8 if lane < 16 else 23 - lane
        assert out[0] == scale * quant


@pytest.mark.parametrize("kernel", GEMV)
@pytest.mark.parametrize("shape", [(1, 32), (3, 96), (9, 448), (4864, 896), (1024, 1536)])
def test_random_gemv(kernel, shape):
    packed, x = fixture(*shape, seed=671)
    out = np.empty(shape[0], dtype=np.float32)
    kernel(packed, x, out)
    print(kernel.__name__, shape, errors(out, *oracle(packed, x)))


@pytest.mark.parametrize("kernel", GEMV)
def test_wide_activations(kernel):
    packed = np.empty((1, 18), np.uint8)
    packed[0, :2] = [0xff, 0x7b]
    packed[0, 2:] = 0x97
    x = np.full(32, np.finfo(np.float32).max, np.float32)
    out = np.empty(1, np.float32)
    kernel(packed, x, out)
    assert out[0] == 0  # FP32 individual products would overflow before cancellation.
    x[0] = 0
    kernel(packed, x, out)
    assert np.isposinf(out[0])


@pytest.mark.parametrize("kernel", GEMV)
def test_invalid_gemv(kernel):
    packed, x = fixture(3, 32, seed=3)
    out = np.empty(3, np.float32)
    for invalid_q in (packed[:, :-1], packed[:, ::-1], packed[:, ::2],
                      packed.reshape(-1), packed.astype(np.int8),
                      np.asfortranarray(packed), packed.tolist()):
        with pytest.raises((TypeError, ValueError)):
            kernel(invalid_q, x, out)
    for invalid_x in (x[:-1], x[::-1], x.astype(np.float64), x.astype(">f4"),
                      np.ndarray(32, dtype=np.float32, buffer=bytearray(129), offset=1)):
        with pytest.raises((TypeError, ValueError)):
            kernel(packed, invalid_x, out)
    for invalid_y in (out[:2], np.empty(6, np.float32)[::2], x[:3],
                      packed.ravel()[:12].view(np.float32)):
        with pytest.raises((TypeError, ValueError)):
            kernel(packed, x, invalid_y)
    out.flags.writeable = False
    with pytest.raises(TypeError):
        kernel(packed, x, out)
    out.flags.writeable = True
    for bits in (0x7C00, 0xFC00, 0x7E01):
        packed[0, :2] = [bits & 255, bits >> 8]
        with pytest.raises(ValueError, match="scale"):
            kernel(packed, x, out)
    x[0] = np.nan
    with pytest.raises(ValueError, match="activations"):
        kernel(packed, x, out)


@pytest.mark.parametrize("kernel", RMS)
@pytest.mark.parametrize("length", [1, 3, 4, 7, 32, 1536])
def test_rmsnorm(kernel, length):
    rng = np.random.default_rng(38)
    x = rng.standard_normal(length).astype(np.float32)
    weights = rng.standard_normal(length).astype(np.float32)
    out = np.empty_like(x)
    for input_scale, epsilon in ((1, 1e-5), (0, 1e-5), (1e30, 1e-30), (1e-40, 5e-324)):
        scaled = (x.astype(np.float64) * input_scale).astype(np.float32)
        fp64 = scaled.astype(np.float64)
        kernel(scaled, weights, epsilon, out)
        expected = (fp64 * weights / np.sqrt(np.mean(fp64**2) + epsilon)).astype(np.float32)
        np.testing.assert_allclose(out, expected, rtol=3e-7, atol=0)


@pytest.mark.parametrize("kernel", RMS)
def test_invalid_rmsnorm(kernel):
    x = np.zeros(5, np.float32)
    out = np.empty_like(x)
    for epsilon in (0, -1, np.nan, np.inf):
        with pytest.raises(ValueError, match="epsilon"):
            kernel(x, x, epsilon, out)
    with pytest.raises(ValueError):
        kernel(x, x[:-1], 1e-5, out)
    with pytest.raises(ValueError):
        kernel(x, x, 1e-5, x)
    with pytest.raises(ValueError):
        kernel(x[:0], x[:0], 1e-5, out[:0])


def test_swiglu():
    gate = np.array([-1000, -100, -20, -1, -0.0, 0, 1, 20, 100, 1000], np.float32)
    up = np.full_like(gate, 0.25)
    out = np.empty_like(gate)
    e = np.exp(-np.abs(gate.astype(np.float64)))
    expected = (gate.astype(np.float64) * np.where(gate < 0, e, 1) / (1 + e) * up).astype(np.float32)
    tiger.swiglu(gate, up, out)
    np.testing.assert_array_equal(out, expected)
    assert np.signbit(out[0]) and np.signbit(out[4])
    gate[-1] = np.inf
    with pytest.raises(ValueError, match="finite"):
        tiger.swiglu(gate, up, out)
    with pytest.raises(ValueError, match="overlap"):
        tiger.swiglu(gate, up, up)


def test_lifetime():
    storage = np.zeros(19, dtype=np.uint8)
    ref = weakref.ref(storage)
    storage[2] = 0x3C
    packed = storage[1:].reshape(1, 18)
    packed.flags.writeable = False
    del storage
    assert ref() is not None
    out = np.empty(1, np.float32)
    tiger.gemv_avx512(packed, np.ones(32, dtype=np.float32), out)
    assert out[0] == -256
    del packed
    assert ref() is None


def test_gil_release():
    rows = columns = 4096
    packed = np.zeros((rows, columns // 32 * 18), dtype=np.uint8)
    packed[:, 1::18] = 0x3C
    x = np.ones(columns, dtype=np.float32)
    out = np.empty(rows, np.float32)
    # A peer blocked on the event can run before the call returns only if the
    # native call releases the GIL during this deliberately long switch interval.
    start, ran = threading.Event(), threading.Event()
    worker = threading.Thread(target=lambda: (start.wait(), ran.set()))
    worker.start()
    original = sys.getswitchinterval()
    try:
        sys.setswitchinterval(2.0)
        start.set()
        tiger.gemv_scalar(packed, x, out)
        assert ran.is_set()
        np.testing.assert_array_equal(out, -8 * columns)
    finally:
        sys.setswitchinterval(original)
        worker.join()


def test_runtime():
    assert tiger.hardware()["tigerlake_isa"]
    info = tiger.runtime_info()
    assert info["physical_cores"] == 4 and not info["dynamic"]
    expected = [int(place.strip("{}")) for place in os.environ["OMP_PLACES"].split(",")]
    assert sorted(info["worker_cpus"]) == sorted(expected)
    env = dict(os.environ, OMP_THREAD_LIMIT="2")
    code = "import _tiger_core; _tiger_core.runtime_info()"
    # libgomp binds the calling thread to its first place; restore the
    # launcher's four-CPU mask in the child before libgomp initializes there.
    child = ["taskset", "-c", ",".join(map(str, expected)), sys.executable, "-c", code]
    failure = subprocess.run(child, env=env, capture_output=True, text=True)
    assert failure.returncode != 0 and "did not occupy all four" in failure.stderr
