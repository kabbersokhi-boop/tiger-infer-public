"""Bounded real-model staged logits, lifetime and post-commit checks."""
import numpy as np
import pytest

import _tiger_core as tiger
from download_models import MODELS, ROOT, check_file
from validate_batch import compare


@pytest.mark.parametrize("name", tuple(MODELS))
def test_real_batch(name):
    path = ROOT / "models" / MODELS[name]["filename"]
    guard = tiger.WorkGuard()
    guard.check()
    assert check_file(path, MODELS[name]) == MODELS[name]["sha256"]
    model = tiger.Model(str(path))
    valid = np.frombuffer(model.token_mask(), np.uint8).astype(bool)
    s = tiger.Session(model, 1024)
    del model
    out = np.empty((2, len(valid)), np.float32)
    current = np.empty(len(valid), np.float32)
    s.forward(9707, current)
    ids = np.array([220, 99489], np.uint32)
    handle = s.stage_batch(ids, out)
    assert s.metrics()["staged_tokens"] == 2
    s.commit_prefix(handle, 1)
    s.get_committed_logits(current)
    np.testing.assert_array_equal(current, out[0])
    s.forward(99489, current)
    compare(current, out[1], valid)
