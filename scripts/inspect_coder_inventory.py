"""Inspect a bounded official GGUF header without faulting model payload pages."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile
from urllib.request import Request, urlopen

from gguf import GGUFReader
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

from download_models import HF, MODEL_REGISTRY, ROOT, published
from fetch_generation_config import CODER_ASSETS, GENERATION_HASHES

HEADER_BYTES = 8 * 1024**2
CASES = [
    "Write a Python function that deduplicates strings in input order.",
    "Write SQL returning each department and its employee count.",
    "Explain: TypeError: unsupported operand type(s) for +: 'int' and 'str'.",
]


def asset(root, filename, sha):
    data = (root / filename).read_bytes()
    assert hashlib.sha256(data).hexdigest() == sha, filename
    return json.loads(data)


def inspect(entry, header, assets):
    # The reader is only used for metadata and tensor descriptors. The sparse
    # tail stands in for the virtual span of payloads and is never read.
    with tempfile.NamedTemporaryFile() as sparse:
        sparse.write(header)
        sparse.truncate(entry["size"])
        sparse.flush()
        r = GGUFReader(sparse.name)
        assert r.data_offset <= len(header)
        get = lambda key: r.fields[key].contents()
        fields = ("block_count", "context_length", "embedding_length", "feed_forward_length",
                  "attention.head_count", "attention.head_count_kv", "rope.freq_base",
                  "attention.layer_norm_rms_epsilon")
        geometry = {field: get("qwen2." + field) for field in fields}
        assert get("general.architecture") == "qwen2"
        assert get("general.quantization_version") == 2
        assert not any(key.startswith("qwen2.rope.scaling.") or key == "qwen2.attention.sliding_window"
                       for key in r.fields)
        config = asset(assets, "config.json", CODER_ASSETS["config.json"]["sha256"])
        for dst, src in zip(fields, ("num_hidden_layers", "max_position_embeddings", "hidden_size",
                                     "intermediate_size", "num_attention_heads", "num_key_value_heads",
                                     "rope_theta", "rms_norm_eps"), strict=True):
            assert abs(geometry[dst] - config[src]) <= 1e-12
        geometry["head_dimension"] = geometry["embedding_length"] // geometry["attention.head_count"]
        assert not config["use_sliding_window"]
        kinds, sizes = Counter(), Counter()
        tensors = {}
        for t in r.tensors:
            assert t.name not in tensors and t.data_offset + t.n_bytes <= entry["size"]
            kind = t.tensor_type.name
            tensors[t.name] = {"type": kind, "dimensions": [int(n) for n in t.shape],
                               "offset": int(t.data_offset), "bytes": int(t.n_bytes)}
            kinds[kind] += 1
            sizes[kind] += int(t.n_bytes)
        assert set(kinds) <= {"F32", "F16", "Q4_0", "Q8_0", "Q6_K"}
        reference = json.loads((ROOT / "reports/inventories/target.json").read_bytes())["tensors"]
        assert tensors.keys() == reference.keys()
        assert all(all(t[k] == reference[name][k] for k in ("type", "dimensions", "bytes"))
                   for name, t in tensors.items())
        cfg = asset(assets, "tokenizer_config.json", CODER_ASSETS["tokenizer_config.json"]["sha256"])
        official = asset(assets, "tokenizer.json", CODER_ASSETS["tokenizer.json"]["sha256"])
        gen = asset(assets, "generation_config.json", GENERATION_HASHES["coder"])
        tok = Tokenizer.from_str(json.dumps(official))
        vocabulary = tok.get_vocab()
        qtokens = get("tokenizer.ggml.tokens")
        types = get("tokenizer.ggml.token_type")
        assert len(qtokens) == len(types) == config["vocab_size"]
        valid = {i for i, token_type in enumerate(types) if token_type != 5}
        assert valid == set(vocabulary.values())
        assert all(qtokens[i] == token for token, i in vocabulary.items())
        assert get("tokenizer.ggml.merges") == [" ".join(m) if isinstance(m, list) else m for m in official["model"]["merges"]]
        assert get("tokenizer.ggml.eos_token_id") == config["eos_token_id"] == tok.token_to_id(cfg["eos_token"])
        assert get("tokenizer.ggml.padding_token_id") == gen["pad_token_id"] == tok.token_to_id(cfg["pad_token"])
        assert get("tokenizer.ggml.bos_token_id") == gen["bos_token_id"] == config["bos_token_id"]
        assert set(gen["eos_token_id"]) <= valid
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        upstream = env.from_string(cfg["chat_template"])
        mapped = env.from_string(get("tokenizer.chat_template"))
        cases = []
        for prompt in CASES:
            messages = [{"role":"user", "content":prompt}]
            if len(cases) == 2:
                messages.insert(0, {"role":"system", "content":"Explain errors concisely."})
            args = {"messages":messages, "tools":None, "add_generation_prompt":True}
            rendered = upstream.render(**args)
            assert rendered == mapped.render(**args)
            ids = tok.encode(rendered, add_special_tokens=False).ids
            assert ids[-3:] == [151644, 77091, 198] and set(ids) <= valid
            cases.append({"messages":messages, "prompt_tokens":len(ids), "ids":ids})
        return {"reader":"gguf 0.19.0", "scope":"official ranged header only", "data_offset":r.data_offset,
                "header_sha256":hashlib.sha256(header).hexdigest(), "model":entry, "license":"apache-2.0",
                "source_config_sha256":CODER_ASSETS["config.json"]["sha256"], "tokenizer_pins":CODER_ASSETS,
                "generation_sha256":GENERATION_HASHES["coder"], "geometry":geometry, "tensor_count":len(tensors),
                "types":dict(kinds), "packed_bytes":dict(sizes), "matches_supported_target_layout":True,
                "embedding":tensors["token_embd.weight"], "head":tensors["output.weight"],
                "vocab_slots":len(qtokens), "vocab_assigned":len(valid), "stop_ids":gen["eos_token_id"],
                "chat_cases":cases, "tensors":tensors}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    entry = MODEL_REGISTRY["coder"]
    assert published(entry) == "apache-2.0"
    request = Request(f"{HF}/{entry['repo']}/resolve/{entry['revision']}/{entry['filename']}",
                      headers={"Range":f"bytes=0-{HEADER_BYTES-1}"})
    with urlopen(request, timeout=30) as response:
        assert response.status == 206
        assert response.headers["Content-Range"] == f"bytes 0-{HEADER_BYTES-1}/{entry['size']}"
        header = response.read(HEADER_BYTES + 1)
    assert len(header) == HEADER_BYTES
    with args.output.open("x") as file:
        json.dump(inspect(entry, header, args.assets), file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
