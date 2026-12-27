"""Bounded real draft and target paging regression with delayed verification."""
import json

import _tiger_core as tiger
import numpy as np

from generate import ChatTokenizer, load_model


def test_paired_paged_speculation():
    tokenizer = ChatTokenizer("target")
    target, _, _ = load_model("target")
    draft, _, _ = load_model("draft")
    tokenizer.verify_mask(target)
    tokenizer.verify_mask(draft)
    rt, rd = tiger.CacheRuntime(target), tiger.CacheRuntime(draft)
    prompt = np.array([9707, 11], np.uint32)
    eog = np.array(sorted(tokenizer.stop), np.uint32)

    def generate(paged):
        d = tiger.Decoder(target, draft, eog, 1024, 3, "avx2", "speculative", 2, "delayed",
                          target_runtime=rt if paged else None, draft_runtime=rd if paged else None,
                          prefill_policy="batched" if paged else "serial", guard_pause_millicelsius=84000)
        d.begin(prompt)
        ids = []
        records = []
        while True:
            r = d.advance()
            assert r["stop"] != "aborted", r
            records.append(r)
            ids.extend(r["emitted_ids"])
            if r["stop"] != "running":
                break
        y = np.empty(target.config()["vocabulary"], np.float32)
        d.get_committed_logits(y)
        evidence = {"records": records, "metrics": d.metrics(), "process": tiger.process_memory()}
        if paged:
            evidence["target"] = rt.cache_metrics()
            evidence["draft"] = rd.cache_metrics()
        return (ids, y, evidence)

    a, x, reference = generate(False)
    b, y, paged = generate(True)
    assert a == b and len(a) == 3
    np.testing.assert_array_equal(x.view(np.uint32), y.view(np.uint32))
    assert rt.cache_metrics()["allocated_pages"] == rd.cache_metrics()["allocated_pages"] == 0
    print(json.dumps({"ids": b, "contiguous": reference, "paged": paged}))
