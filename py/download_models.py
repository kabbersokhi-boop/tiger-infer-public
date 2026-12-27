"""Verify and stream official, revision-pinned Qwen model files."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from time import sleep
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
HF = "https://huggingface.co"
MODELS = {
    "draft": {
        "label": "Qwen2.5 0.5B Instruct",
        "source_repo": "Qwen/Qwen2.5-0.5B-Instruct",
        "repo": "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        "filename": "qwen2.5-0.5b-instruct-q4_0.gguf", "revision": "6dd44a1fb35d11b5d1b28902876ce3cc9e882d0e",
        "source_revision": "7ae557604adf67be50417f59c2c2f167def9a775",
        "size": 428730208, "sha256": "7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed",
    },
    "target": {
        "label": "Qwen2.5 1.5B Instruct",
        "source_repo": "Qwen/Qwen2.5-1.5B-Instruct",
        "repo": "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        "filename": "qwen2.5-1.5b-instruct-q4_0.gguf", "revision": "dd26da440ef0330c47919d1ecae0966d24022222",
        "source_revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        "size": 1066227232, "sha256": "dcd819ff094852c38faba6873d8ff0c9d51eadb2844539e52042ae5d647bbfdb",
    },
}
MODEL_REGISTRY = MODELS | {
    "coder": {
        "label": "Qwen2.5-Coder 1.5B Instruct",
        "source_repo": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
        "repo": "Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF",
        "filename": "qwen2.5-coder-1.5b-instruct-q4_0.gguf",
        "revision": "f86cb2c1fa58255f8052cc32aeede1b7482d4361",
        "source_revision": "2e1fd397ee46e1388853d2af2c993145b0f1098a",
        "size": 1066227264,
        "sha256": "aa8353e0d0fca3a0041828701e90db7635197400f040676d11d7798665fa316e",
    },
}


def verify_weights(path, entry, guard):
    with path.open("rb") as source:
        if path.stat().st_size != entry["size"]:
            raise ValueError("unexpected model size")
        digest = hashlib.sha256()
        while block := source.read(1024**2):
            guard.check(False)
            digest.update(block)
        if digest.hexdigest() != entry["sha256"]:
            raise ValueError("unexpected model digest")


def fetch_json(url):
    with urlopen(url, timeout=30) as response:
        return json.load(response)


def published(entry):
    repo, rev = entry["repo"], entry["revision"]
    metadata = fetch_json(f"{HF}/api/models/{repo}/revision/{rev}?blobs=true")
    file = next(item for item in metadata["siblings"] if item["rfilename"] == entry["filename"])
    if (metadata["sha"] != rev or file["size"] != entry["size"] or
            file["lfs"]["size"] != entry["size"] or file["lfs"]["sha256"] != entry["sha256"]):
        raise RuntimeError(f"published metadata mismatch for {repo}")
    source = fetch_json(f"{HF}/api/models/{entry['source_repo']}/revision/{entry['source_revision']}")
    if source["sha"] != entry["source_revision"] or source["cardData"]["license"] != "apache-2.0":
        raise RuntimeError("unexpected official source revision or license")
    return source["cardData"]["license"]


def check_file(path, entry, guard=None):
    if not path.is_file() or path.stat().st_size != entry["size"]:
        return None
    if guard is not None:
        guard.check()
        with path.open("rb") as stream:
            digest = hashlib.sha256()
            while chunk := stream.read(1024**2):
                guard.check(False)
                digest.update(chunk)
            return digest.hexdigest()
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(entry, directory, guard=None):
    license_name = published(entry)
    path = directory / entry["filename"]
    partial = path.with_suffix(".gguf.part")
    observed = check_file(path, entry, guard)
    if observed == entry["sha256"]:
        print(f"Reusing verified {path.name}", flush=True)
    else:
        partial_size = partial.stat().st_size if partial.exists() else 0
        if partial_size > entry["size"]:
            raise RuntimeError(f"Oversized partial file {partial.name}")
        if shutil.disk_usage(directory).free < entry["size"] - partial_size + 128 * 1024**2:
            raise RuntimeError(f"Insufficient disk space for {path.name}")
        if partial_size < entry["size"]:
            url = f"{HF}/{entry['repo']}/resolve/{entry['revision']}/{path.name}?download=true"
            print(f"Downloading {path.name} ({entry['size']} bytes)", flush=True)
            command = ["curl", "--fail", "--location", "--retry", "3", "--connect-timeout", "20",
                       "--speed-time", "60", "--speed-limit", "1024", "--max-time", "1200",
                       "--max-filesize", str(entry["size"]), "--continue-at", "-",
                       "--output", str(partial), url]
            if guard is None:
                subprocess.run(command, check=True)
            else:
                guard.check()
                with subprocess.Popen(command + ["--limit-rate", "8M"]) as transfer:
                    try:
                        while (status := transfer.poll()) is None:
                            guard.check(False)
                            sleep(.25)
                        if status:
                            raise subprocess.CalledProcessError(status, command)
                    finally:
                        if transfer.poll() is None:
                            transfer.terminate()
                            try:
                                transfer.wait(timeout=2)
                            except subprocess.TimeoutExpired:
                                transfer.kill()

        observed = check_file(partial, entry, guard)
        if observed != entry["sha256"]:
            raise RuntimeError(f"Size or SHA256 mismatch for {partial.name}; partial preserved")
        with partial.open("rb") as stream:
            import os
            os.fsync(stream.fileno())
        partial.replace(path)
    return {"repo": entry["repo"], "revision": entry["revision"], "filename": path.name,
            "expected_size": entry["size"], "observed_size": path.stat().st_size,
            "expected_sha256": entry["sha256"], "observed_sha256": observed,
            "license": license_name, "license_source_repo": entry["source_repo"],
            "license_source_revision": entry["source_revision"], "quantization": "Q4_0"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--model", action="append", choices=MODEL_REGISTRY,
                        help="select a checkpoint; defaults to the two general-purpose models")
    args = parser.parse_args()
    selected = dict.fromkeys(args.model or MODELS)
    args.manifest = args.manifest or args.models / "local-manifest.json"
    guard = None
    if "coder" in selected:
        import _tiger_core as tiger

        guard = tiger.WorkGuard(pause_millicelsius=83000)
    args.models.mkdir(parents=True, exist_ok=True)
    with (args.models / ".download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = json.loads(args.manifest.read_text()) if args.manifest.exists() else {}
        for name in selected:
            manifest[name] = download(MODEL_REGISTRY[name], args.models, guard)
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", dir=args.manifest.parent, delete=False) as output:
            temp = Path(output.name)
            json.dump(manifest, output, indent=2)
            output.write("\n")
        temp.replace(args.manifest)


if __name__ == "__main__":
    main()
