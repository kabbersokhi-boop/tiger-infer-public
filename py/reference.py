"""Independent little-endian Q4_0 oracle, streamed in row groups."""

import numpy as np


def fixture(rows, columns, seed):
    rng = np.random.default_rng(seed)
    packed = rng.integers(0, 256, (rows, columns // 32, 18), dtype=np.uint8)
    scales = rng.uniform(-0.25, 0.25, packed.shape[:2]).astype("<f2")
    packed[..., :2] = scales.view(np.uint8).reshape(*scales.shape, 2)
    x = rng.uniform(-1, 1, columns).astype(np.float32)
    return packed.reshape(rows, -1), x


def dense_rows(packed, columns):
    blocks = packed.reshape(-1, columns // 32, 18)
    scale = np.ascontiguousarray(blocks[..., :2]).view("<f2").astype(np.float32)
    codes = np.unpackbits(blocks[..., 2:, None], axis=-1, bitorder="little")
    powers = np.array([1, 2, 4, 8], dtype=np.int16)
    first = (codes[..., :4] * powers).sum(axis=-1, dtype=np.int16)
    second = (codes[..., 4:] * powers).sum(axis=-1, dtype=np.int16)
    return ((np.concatenate((first, second), axis=-1) - 8) * scale).reshape(len(packed), columns)


def oracle(packed, x, dense=None):
    reference, bound = np.empty(len(packed)), np.empty(len(packed))
    for start in range(0, len(packed), 64):
        group = slice(start, start + 64)
        weights = dense_rows(packed[group], len(x)) if dense is None else dense[group]
        products = weights.astype(np.float64) * x
        reference[group] = np.sum(products, axis=1)
        bound[group] = 1e-6 + 1e-5 * np.sum(np.abs(products), axis=1)
    return reference, bound


def errors(actual, reference, bound):
    error = np.abs(actual - reference)
    absolute = float(np.max(error))
    normalized = float(np.max(error / bound))
    assert normalized <= 1, (absolute, normalized)
    return {"max_absolute_error": absolute, "max_normalized_error": normalized}
