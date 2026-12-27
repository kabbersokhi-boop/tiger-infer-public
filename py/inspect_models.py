"""Generate independent tensor inventories and optionally compare native results."""

import argparse
from collections import Counter
import importlib.metadata
import json
from pathlib import Path

from gguf import GGUFReader

from download_models import HF, MODELS, ROOT, fetch_json
from thermal_guard import ThermalGuard


def independent(path):
    reader = GGUFReader(path, mode="r")
    tensors = {}
    byte_totals = Counter()
    for value in reader.tensors:
        kind = value.tensor_type.name
        tensors[value.name] = {
            "type": kind, "type_code": int(value.tensor_type),
            "dimensions": [int(x) for x in value.shape], "bytes": int(value.n_bytes),
            "relative_offset": int(value.data_offset - reader.data_offset),
            "absolute_offset": int(value.data_offset),
        }
        byte_totals[kind] += int(value.n_bytes)
    return {"reader": f"gguf {importlib.metadata.version('gguf')}", "dimension_order": "GGUF, dim0 contiguous",
            "data_start": reader.data_offset, "tensor_count": len(tensors),
            "bytes_by_type": dict(byte_totals), "tensor_bytes": sum(byte_totals.values()),
            "tensors": tensors}


def compare(path, inventory, entry, name, output):
    import _tiger_core as tiger

    model = tiger.GGUFModel(str(path))
    assert set(model.tensor_names()) == set(inventory["tensors"])
    for tensor, expected in inventory["tensors"].items():
        actual = model.tensor_info(tensor)
        assert {key: actual[key] for key in expected} == expected, (tensor, actual, expected)
    config = model.config()
    url = f"{HF}/{entry['source_repo']}/resolve/{entry['source_revision']}/config.json"
    official = fetch_json(url)
    fields = {
        "embedding": "hidden_size", "layers": "num_hidden_layers", "intermediate": "intermediate_size",
        "attention_heads": "num_attention_heads", "kv_heads": "num_key_value_heads",
        "vocabulary": "vocab_size", "context": "max_position_embeddings",
        "rope_base": "rope_theta", "rms_epsilon": "rms_norm_eps",
    }
    for n, h in fields.items():
        assert abs(config[n] - official[h]) <= 1e-12, (n, config[n], official[h])
    assert official["model_type"] == config["architecture"]
    assert config["head_dimension"] == official["hidden_size"] // official["num_attention_heads"]
    assert config["rope_dimension"] == config["head_dimension"]
    assert official["use_sliding_window"] is False
    record = {"native": config, "official": official, "official_revision": entry["source_revision"],
              "tensor_inventory_agrees": True,
              "output": "GGUF uses its explicit head when present; official source tie is recorded separately"}
    (output / f"{name}-config.json").write_text(json.dumps(record, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-native", action="store_true")
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/inventories")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    guard = ThermalGuard()
    for name, entry in MODELS.items():
        guard.check(name + "/inventory")
        path = args.models / entry["filename"]
        inventory = independent(path)
        if args.compare_native:
            guard.check(name + "/compare_native")
            compare(path, inventory, entry, name, args.output)
        (args.output / f"{name}.json").write_text(json.dumps(inventory, indent=2) + "\n")
        print(name, inventory["tensor_count"], inventory["bytes_by_type"], flush=True)
    (args.output / "thermal.json").write_text(json.dumps(guard.samples, indent=2) + "\n")


if __name__ == "__main__":
    main()
