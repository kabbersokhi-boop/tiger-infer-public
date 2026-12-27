"""Bounded canonical verification with the two pinned real models."""
import _tiger_core as tiger
import numpy as np

from generate import ChatTokenizer, load_model


def test_guarded_dual_round():
    tok = ChatTokenizer("target")
    target, _, _ = load_model("target")
    draft, _, _ = load_model("draft")
    tok.verify_mask(target)
    tok.verify_mask(draft)
    prefix = np.array([9707, 11], dtype=np.uint32)
    eog = np.array(sorted(tok.stop), dtype=np.uint32)

    def run(mode, verify, draft):
        engine = tiger.Decoder(target, draft, eog, 1024, 3, "avx2", mode, 2, "eager", verify)
        engine.begin(prefix)
        ids = []
        while True:
            row = engine.advance()
            assert row["stop"] != "aborted", row
            ids.extend(row["emitted_ids"])
            if row["stop"] != "running":
                break
        logits = np.empty(target.config()["vocabulary"], np.float32)
        engine.get_committed_logits(logits)
        return ids, logits

    expected, canonical = run("serial", "serial", None)
    for verify in ("serial", "batched"):
        actual, end = run("speculative", verify, draft)
        assert actual == expected
        np.testing.assert_array_equal(end.view(np.uint32), canonical.view(np.uint32))
