"""Compare pinned official Qwen tokenizers and the mapped GGUF token metadata."""

import hashlib
import importlib.metadata
import json
from pathlib import Path
from urllib.request import urlopen

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

import _tiger_core as tiger
from download_models import HF, MODELS, ROOT
from thermal_guard import ThermalGuard

PROMPTS = {
    "english": "The CPU executes vector instructions. What does it read?",
    "code": "def square(x: int) -> int:\n    return x * x",
    "json": '{"city":"Pune","ok":true,"score":1.25,"ids":[1,2]}',
    "multilingual": "こんにちは世界。 नमस्ते दुनिया! مرحبا بالعالم 🌍 café e\u0301",
    "whitespace": "   start\t\t\r\n\nend  \u00a0",
    "special": "<|endoftext|><|im_start|>user\nhello<|im_end|>",
    "added_special": "<|object_ref_start|>hi<|object_ref_end|><|vision_pad|>",
}
CHAT = [
    {"role": "system", "content": "You explain systems."},
    {"role": "user", "content": "What is a page fault?"},
    {"role": "assistant", "content": "An access needs the kernel's help."},
    {"role": "user", "content": "Give an example in 日本語."},
]
ASSETS = ("tokenizer.json", "tokenizer_config.json", "config.json")


def asset(entry, filename):
    folder = ROOT / "models" / "tokenizers" / entry["source_revision"]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / filename
    url = f"{HF}/{entry['source_repo']}/resolve/{entry['source_revision']}/{filename}"
    # Metadata artifacts are small. Fetch the immutable revision each time to
    # keep the report independent of an unchecked user-local cache.
    with urlopen(url, timeout=30) as response:
        data = response.read(16 * 1024 * 1024 + 1)
    if len(data) > 16 * 1024 * 1024:
        raise RuntimeError(f"oversized tokenizer asset {filename}")
    partial = path.with_suffix(".part")
    partial.write_bytes(data)
    partial.replace(path)
    return json.loads(data), {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def template(text, generation):
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    return env.from_string(text).render(messages=CHAT, tools=None, add_generation_prompt=generation)


def analyze(name, entry, guard):
    assets, hashes = {}, {}
    for filename in ASSETS:
        assets[filename], hashes[filename] = asset(entry, filename)
    spec = assets["tokenizer.json"]
    tokenizer_config = assets["tokenizer_config.json"]
    official_config = assets["config.json"]
    original = Tokenizer.from_str(json.dumps(spec))
    official_by_id = {idx: token for token, idx in original.get_vocab(with_added_tokens=True).items()}
    assert all(original.id_to_token(idx) == text and original.token_to_id(text) == idx
               for idx, text in official_by_id.items())

    guard.check(name + "/tokenizer_model_load")
    model = tiger.GGUFModel(str(ROOT / "models" / entry["filename"]))
    metadata = model.metadata()
    config = model.config()
    tokens = model.metadata_array("tokenizer.ggml.tokens")
    types = model.metadata_array("tokenizer.ggml.token_type")
    merges = model.metadata_array("tokenizer.ggml.merges")
    del model
    guard.check(name + "/tokenizer_comparison")
    assert len(tokens) == config["vocabulary"] == official_config["vocab_size"]
    vocabulary_differences = [
        {"id": idx, "official": word, "gguf": tokens[idx]} for idx, word in sorted(official_by_id.items())
        if idx >= len(tokens) or tokens[idx] != word
    ]
    assert not vocabulary_differences, vocabulary_differences[:20]
    padding = [{"id": idx, "token": word, "type": types[idx]}
               for idx, word in enumerate(tokens) if idx not in official_by_id]
    merge_rules = [" ".join(rule) if isinstance(rule, list) else rule for rule in spec["model"]["merges"]]
    assert merges == merge_rules
    assert config["tokenizer_pre"] == "qwen2" and spec["model"]["type"] == "BPE"

    # Keep the official tokenizer implementation of the Qwen2 pre-tokenizer
    # and added-token semantics. Replace its BPE dictionary and ordered rules
    # with data extracted by the native GGUF parser. Unassigned padding is excluded.
    rebuilt = spec.copy()
    rebuilt["model"] = spec["model"] | {
        "vocab": {tokens[idx]: idx for idx in spec["model"]["vocab"].values()},
        "merges": [rule.split(" ", 1) for rule in merges],
    }
    gguf_tokenizer = Tokenizer.from_str(json.dumps(rebuilt))
    chat_template = tokenizer_config["chat_template"]
    gguf_template = metadata["tokenizer.chat_template"]
    chats = {}
    for generation in (False, True):
        official_chat = template(chat_template, generation)
        mapped_chat = template(gguf_template, generation)
        assert mapped_chat == official_chat
        chats[f"chat_generation_{str(generation).lower()}"] = mapped_chat
    eos_text = tokenizer_config["eos_token"]
    assert eos_text == "<|im_end|>" and original.token_to_id(eos_text) == config["eos"]
    assert not config["add_bos"] and not config["add_eos"]
    assert original.token_to_id(tokenizer_config["pad_token"]) == config["padding"]
    assert config["bos"] == original.token_to_id("<|endoftext|>")
    fixtures = {}
    for key, prompt in (PROMPTS | chats).items():
        expected = original.encode(prompt, add_special_tokens=False).ids
        actual = gguf_tokenizer.encode(prompt, add_special_tokens=False).ids
        assert expected == actual
        assert original.encode(prompt, add_special_tokens=True).ids == expected
        fixtures[key] = {"text": prompt, "ids": expected}
    assert fixtures["chat_generation_false"]["ids"].count(config["eos"]) == len(CHAT)
    rows = sorted(official_by_id.items())
    added = spec["added_tokens"]
    for special in added:
        idx = special["id"]
        assert special["content"] == tokens[idx]
    return {
        "official_repo": entry["source_repo"], "official_revision": entry["source_revision"],
        "assets": hashes, "official_mapping_size": len(rows), "gguf_size": len(tokens),
        "ids_to_tokens_sha256": digest(rows), "gguf_tokens_sha256": digest(tokens),
        "gguf_token_types_sha256": digest(types),
        "merge_count": len(merges), "merge_sha256": digest(merges), "padding": padding,
        "pre_tokenizer": spec["pre_tokenizer"], "post_processor": spec["post_processor"],
        "decoder": spec["decoder"], "added_tokens": added, "special_ids": {
            "gguf_bos_metadata": config["bos"], "eos": config["eos"], "pad": config["padding"],
            "add_bos": config["add_bos"], "add_eos": config["add_eos"],
            "official_bos_text": tokenizer_config.get("bos_token"),
        },
        "official_chat_template_sha256": digest(chat_template), "gguf_chat_template_sha256": digest(gguf_template),
        "fixtures": fixtures,
    }


def main():
    guard = ThermalGuard()
    output = ROOT / "reports/tokenizer"
    output.mkdir(parents=True, exist_ok=True)
    models = {name: analyze(name, entry, guard) for name, entry in MODELS.items()}
    shared = ("ids_to_tokens_sha256", "gguf_tokens_sha256", "gguf_token_types_sha256", "merge_sha256",
              "pre_tokenizer", "post_processor", "decoder", "padding", "added_tokens", "special_ids", "fixtures",
              "official_chat_template_sha256", "gguf_chat_template_sha256")
    differing = [key for key in shared if models["draft"][key] != models["target"][key]]
    record = {"tokenizers_version": importlib.metadata.version("tokenizers"),
              "jinja2_version": importlib.metadata.version("Jinja2"),
              "compatible": not differing, "differing_fields": differing, "models": models,
              "thermal": guard.samples}
    (output / "compatibility.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    print("Tokenizer comparison:", "compatible" if not differing else differing, flush=True)


if __name__ == "__main__":
    main()
