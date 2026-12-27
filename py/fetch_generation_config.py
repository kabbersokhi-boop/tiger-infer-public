"""Fetch hash-pinned official text assets for offline inference."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from urllib.request import urlopen

from download_models import HF, MODELS, MODEL_REGISTRY, ROOT

GENERATION_HASH = "e558847a8b4402616f1273797b015104dc266fe4b520056fca88823ba8f8ebe6"
GENERATION_HASHES = {name: GENERATION_HASH for name in MODELS} | {
    "coder": "1a628a5775bc69cde01c6749a531150ca4d3189652c618a174f7077923acf3b1",
}
CODER_ASSETS = {
    "tokenizer.json": {"sha256": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539", "bytes": 7031645},
    "tokenizer_config.json": {"sha256": "959e7f1d9a1b7641a6d6ce05ca97b75c7894fcb66cbe5a040406458fb1128ee4", "bytes": 7305},
    "config.json": {"sha256": "88f9a17863c05fb313515d2ff74b1098e0c35579f99068e32beda00618508ae0", "bytes": 660},
}
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json")


def fetch(entry, folder, filename, digest, limit):
    dest = folder / filename
    if dest.is_file() and dest.stat().st_size <= limit and hashlib.sha256(dest.read_bytes()).hexdigest() == digest:
        return "verified existing"
    url = f"{HF}/{entry['source_repo']}/resolve/{entry['source_revision']}/{filename}"
    with urlopen(url, timeout=30) as response:
        data = response.read(limit + 1)
    if len(data) > limit or hashlib.sha256(data).hexdigest() != digest:
        raise RuntimeError(f"pinned asset mismatch: {filename}")
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as stream:
        stream.write(data)
        partial = Path(stream.name)
    partial.replace(dest)
    return "verified download"


def tokenizer_pins(name):
    if name == "coder":
        return CODER_ASSETS
    entry = MODEL_REGISTRY[name]
    pins = json.loads((ROOT / "reports/tokenizer/compatibility.json").read_bytes())["models"][name]
    if pins["official_revision"] != entry["source_revision"]:
        raise ValueError("tokenizer evidence does not match the pinned model revision")
    return pins["assets"]


def prepare(with_tokenizer=False, selected=None):
    for name in dict.fromkeys(selected or MODELS):
        entry = MODEL_REGISTRY[name]
        folder = ROOT / "models/tokenizers" / entry["source_revision"]
        folder.mkdir(parents=True, exist_ok=True)
        assets = {"generation_config.json": (GENERATION_HASHES[name], 65536)}
        if with_tokenizer:
            pins = tokenizer_pins(name)
            for filename in TOKENIZER_FILES:
                asset = pins[filename]
                assets[filename] = asset["sha256"], asset["bytes"]
        for filename, (digest, limit) in assets.items():
            print(name, filename, fetch(entry, folder, filename, digest, limit))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--with-tokenizer", action="store_true", help="also prepare the pinned tokenizer and chat template")
    cli.add_argument("--model", action="append", choices=MODEL_REGISTRY)
    args = cli.parse_args()
    prepare(args.with_tokenizer, args.model)
