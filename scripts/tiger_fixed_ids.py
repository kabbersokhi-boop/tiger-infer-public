"""Matched native Session workload. The supervisor records process-level evidence."""
import argparse
import json
from time import perf_counter

import numpy as np
import _tiger_core as tiger

PROMPT = [9707, 11, 220, 15, 198, 9707, 11, 220]
EOG = {151643, 151645}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights")
    p.add_argument("kernel", choices=("avx2", "avx512"))
    a = p.parse_args()
    placement = tiger.runtime_info()
    start = perf_counter()
    model = tiger.Model(a.weights, guard_pause_millicelsius=83000)
    model_load_ms = (perf_counter() - start) * 1000
    start = perf_counter()
    mask = np.frombuffer(model.token_mask(), np.uint8)
    if len(mask) != 151936 or not np.all(mask[:151665] == 1) or np.any(mask[151665:]):
        raise ValueError("unexpected assigned vocabulary")
    runtime = tiger.CacheRuntime(model, page_size=16)
    session = tiger.Session(model, 1024, a.kernel, runtime=runtime, prefill_policy="batched",
                            guard_pause_millicelsius=83000)
    logits = np.empty(len(mask), dtype=np.float32)
    prompt = np.array(PROMPT, np.uint32)
    setup_ms = (perf_counter() - start) * 1000
    start = perf_counter()
    session.prefill(prompt, logits)
    prefill_ms = (perf_counter() - start) * 1000
    ids = [session.next_token()]
    first_token_ms = (perf_counter() - start) * 1000
    steps = []
    for _ in range(3):
        if ids[-1] in EOG:
            break
        tick = perf_counter()
        session.forward(ids[-1], logits)
        ids.append(session.next_token())
        steps.append((perf_counter() - tick) * 1000)
    request_ms = (perf_counter() - start) * 1000
    print(json.dumps({"model_load_ms":model_load_ms, "setup_ms":setup_ms, "prefill_ms":prefill_ms,
                      "first_token_ms":first_token_ms, "request_ms":request_ms, "context":1024,
                      "logical_chunk_max":8, "emitted_ids":ids, "decode_steps_ms":steps,
                      "placement":placement, "native":session.metrics(), "load_guard":model.load_guard()}))


if __name__ == "__main__":
    main()
