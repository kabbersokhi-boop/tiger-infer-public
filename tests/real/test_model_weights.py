"""Opt-in integration tests for the two hash-verified official model files."""

from pathlib import Path

import _tiger_core as tiger
import numpy as np
import pytest

from benchmark_model_weights import dense_rows, paths_verified
from download_models import MODELS
from thermal_guard import ThermalGuard


@pytest.fixture(scope="session")
def files():
    return paths_verified(ThermalGuard())


@pytest.mark.parametrize("name", tuple(MODELS))
def test_real_weights(name, files):
    path = files[name]
    ThermalGuard().check(name + "/integration_load")
    model = tiger.GGUFModel(str(path))
    config = model.config()
    assert not config["tied_embeddings"]
    assert model.tensor_info(config["output_tensor"])["type"] == {"draft": "Q8_0", "target": "Q6_K"}[name]

    weight = "blk.0.attn_q.weight"
    info = model.tensor_info(weight)
    rows = 16
    width = info["dimensions"][0]
    packed = model.tensor_bytes(weight)
    assert not packed.flags.writeable
    x = np.random.default_rng(339).uniform(-1, 1, width).astype(np.float32)
    products = dense_rows(packed, info, 3, rows).astype(np.float64) * x
    expected = products.sum(axis=1)
    bound = 1e-6 + 1e-5 * np.abs(products).sum(axis=1)
    y = np.empty(rows, np.float32)
    for kernel in ("scalar", "avx2", "avx512"):
        model.gemv_rows(weight, 3, x, y, kernel)
        assert np.max(np.abs(y - expected) / bound) <= 1
    output = np.empty(config["embedding"], np.float32)
    model.read_row(config["output_tensor"], 12345, output)
    exact = dense_rows(model.tensor_bytes(config["output_tensor"]),
                       model.tensor_info(config["output_tensor"]), 12345, 1)[0]
    np.testing.assert_array_equal(output, exact)
    first = bytes(packed[:18])
    del model
    assert bytes(packed[:18]) == first
    del packed
    assert str(path.resolve()) not in Path("/proc/self/maps").read_text()
