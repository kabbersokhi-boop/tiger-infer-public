"""Development-only check of pinned GGUF projection order against upstream rows."""
import argparse
import hashlib
import json
import struct
from urllib.request import Request, urlopen

import numpy as np
from gguf import GGUFReader, dequantize

from download_models import HF, MODELS, ROOT


def range_bytes(url, start, length):
    if not 0 < length <= 1 << 20:
        raise ValueError("upstream reads must be bounded")
    end = start + length - 1
    request = Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urlopen(request, timeout=30) as response:
        if response.status != 206 or not response.headers["Content-Range"].startswith(f"bytes {start}-{end}/"):
            raise RuntimeError("upstream did not honor the requested byte range")
        data = response.read(length + 1)
    if len(data) != length:
        raise RuntimeError("incomplete upstream tensor slice")
    return data


def values(data, dtype):
    if dtype == "BF16":
        return (np.frombuffer(data, "<u2").astype(np.uint32) << 16).view(np.float32)
    if dtype == "F16":
        return np.frombuffer(data, "<f2").astype(np.float32)
    if dtype == "F32":
        return np.frombuffer(data, "<f4")
    raise ValueError(dtype)


def check(name):
    model = MODELS[name]
    base = f"{HF}/{model['source_repo']}/resolve/{model['source_revision']}"
    gguf = GGUFReader(ROOT / "models" / model["filename"], mode="r")
    tensors = {t.name: t for t in gguf.tensors}
    url = base + "/model.safetensors"
    size, = struct.unpack("<Q", range_bytes(url, 0, 8))
    index = json.loads(range_bytes(url, 8, size))
    start = size + 8
    c = lambda field: gguf.fields["qwen2." + field].contents()
    h = c("embedding_length")
    d = h // c("attention.head_count")
    order = np.arange(d).reshape(2, d // 2).T.ravel()

    def compare(tag):
        location = f"model.layers.0.self_attn.{tag}_proj."
        matrix = index[location + "weight"]
        bias = index[location + "bias"]
        width = {"BF16": 2, "F16": 2, "F32": 4}
        raw = range_bytes(url, start + matrix["data_offsets"][0], d * h * width[matrix["dtype"]])
        source = values(raw, matrix["dtype"]).reshape(d, h).astype(np.float64)
        stored = tensors[f"blk.0.attn_{tag}.weight"]
        packed = dequantize(stored.data[:d], stored.tensor_type).astype(np.float64)
        raw_bias = range_bytes(url, start + bias["data_offsets"][0], d * width[bias["dtype"]])
        source_bias = values(raw_bias, bias["dtype"])
        stored_bias = tensors[f"blk.0.attn_{tag}.bias"].data[:d]
        assert np.array_equal(source_bias, stored_bias)
        cosine = lambda x: float(np.vdot(x, packed) / (np.linalg.norm(x) * np.linalg.norm(packed)))
        original, interleaved = cosine(source), cosine(source[order])
        # Channel identity is the layout question. Compare each stored
        # channel to every source channel in its head using cosine.
        source_unit = source / np.linalg.norm(source, axis=1, keepdims=True)
        packed_unit = packed / np.linalg.norm(packed, axis=1, keepdims=True)
        correlations = packed_unit @ source_unit.T
        row_order = np.argmax(correlations, axis=1)
        row_matches = int(np.count_nonzero(row_order == np.arange(d)))
        assert row_matches == d and original - interleaved > .1, (tag, row_matches, d, original, interleaved)
        return {"rows": d, "columns": h, "source_dtype": matrix["dtype"],
                "original_cosine": original, "interleaved_cosine": interleaved,
                "nearest_upstream_channel_matches": row_matches,
                "minimum_matching_channel_cosine": float(np.diag(correlations).min()),
                "first_head_bias_exact": True, "matrix_slice_sha256": hashlib.sha256(raw).hexdigest(),
                "bias_slice_sha256": hashlib.sha256(raw_bias).hexdigest(),
                "upstream_payload_bytes": len(raw) + len(raw_bias)}

    return {"official_repo": model["source_repo"], "official_revision": model["source_revision"],
            "gguf_sha256": model["sha256"], "query": compare("q"), "key": compare("k")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    args = parser.parse_args()
    result = check(args.model)
    path = ROOT / f"reports/benchmarks/transformer-inference/{args.model}-layout.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(result)
