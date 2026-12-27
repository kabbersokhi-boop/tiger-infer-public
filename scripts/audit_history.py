"""Summarize Git exposure without emitting paths, identities, or matched values."""

from collections import Counter
import json
import re
import subprocess

PATTERNS = {
    "vendor_token_signature": rb"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|hf_[A-Za-z0-9]{25,}|sk-(?:proj-)?[A-Za-z0-9_-]{25,}|AKIA[A-Z0-9]{16}|xox[baprs]-[A-Za-z0-9-]{15,})\b",
    "private_key_signature": rb"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----",
    "embedded_url_credentials": rb"https?://[^\s/@:\"']+:[^\s/@\"']+@",
    "absolute_home_path": rb"(?<![A-Za-z0-9_./-])/(?:home|Users)/[A-Za-z0-9_.-]+/",
    "nonplaceholder_email": rb"\b[A-Za-z0-9._%+-]+@(?!(?:users\.noreply\.github\.com|example\.com)\b)[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
    "machine_identifier_field": rb"""(?im)["']?(?:machine[_ -]?id|serial[_ -]?(?:number|no)|service[_ -]?tag|hostname)["']?\s*[:=]\s*["'][A-Za-z0-9_.-]{5,}["']""",
}

ARTIFACT = re.compile(rb"(?:^|/)(?:models/|\.venv[^/]*/|__pycache__/|\.env(?:\.[^/]*)?$|build/)|\.(?:gguf(?:\.part)?|safetensors|o|a|so|pyc|whl|pem|p12|key|part)$", re.I)


def git(*args):
    return subprocess.check_output(["git", *args])


def main():
    entries = git("rev-list", "--all", "--objects").splitlines()
    commits = git("rev-list", "--all").splitlines()
    unique_paths = {path for line in entries if (path := line.partition(b" ")[2])}
    for sha in commits:  # An object may appear at multiple paths across history.
        unique_paths.update(git("ls-tree", "-r", "--name-only", "-z", sha.decode()).split(b"\0"))
    reachable = {line.split(b" ", 1)[0] for line in entries}
    objects = git("cat-file", "--batch-all-objects",
                  "--batch-check=%(objectname) %(objecttype) %(objectsize)").splitlines()
    signatures = {name: re.compile(regex) for name, regex in PATTERNS.items()}
    totals, results = Counter(), {"reachable": Counter(), "local_only": Counter()}
    with subprocess.Popen(["git", "cat-file", "--batch"],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as batch:
        for line in objects:
            sha, kind, size = line.split()
            group = "reachable" if sha in reachable else "local_only"
            totals[group + "_" + kind.decode()] += 1
            if kind not in {b"blob", b"commit", b"tag"}:
                continue
            if int(size) > 10_000_000:
                results[group]["objects_over_10_MB"] += 1
            batch.stdin.write(sha + b"\n")
            batch.stdin.flush()
            header = batch.stdout.readline()
            length = int(header.split()[-1])
            data = batch.stdout.read(length)
            if len(data) != length or batch.stdout.read(1) != b"\n":
                raise RuntimeError("incomplete object")
            if kind == b"blob" and data.startswith(b"version https://git-lfs.github.com/spec/v1\n"):
                results[group]["lfs_pointers"] += 1
            if kind == b"blob" and (data.startswith((b"GGUF", b"\x7fELF", b"!<arch>\n"))):
                results[group]["weights_or_native_magic"] += 1
            if b"\0" not in data:
                for name, regex in signatures.items():
                    if regex.search(data):
                        results[group][name] += 1
        batch.stdin.close()
        if batch.wait():
            raise RuntimeError("git cat-file failed")
    print(json.dumps({"objects": totals, "matches_by_object": results,
                      "artifact_path_candidates": sum(bool(ARTIFACT.search(path)) for path in unique_paths),
                      "historical_paths": len(unique_paths - {b""})}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
