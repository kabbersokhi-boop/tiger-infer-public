"""Check tracked Markdown local targets and anchors without accessing the network."""

from collections import Counter
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote, urlsplit

LINK = re.compile(r"\[[^\]\n]*\]\((?:<([^>]+)>|([^\s)]+))(?:\s+\"[^\"]*\")?\)")
HEADING = re.compile(r"^ {0,3}#{1,6}\s+(.+?)\s*#*\s*$")
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")


def prose(path):
    fence = None
    for number, line in enumerate(path.read_text().splitlines(), 1):
        marker = FENCE.match(line)
        if marker:
            opening = marker[1]
            if fence is None:
                fence = opening
                continue
            if opening[0] == fence[0] and len(opening) >= len(fence) and not line[marker.end():].strip():
                fence = None
                continue
        if fence is None:
            yield number, line


def anchors(path):
    counts = Counter()
    ids = set()
    for _, line in prose(path):
        if match := HEADING.match(line):
            name = re.sub(r"[^\w -]", "", match[1].lower()).replace(" ", "-")
            count = counts[name]
            ids.add(f"{name}-{count}" if count else name)
            counts[name] += 1
        ids.update(re.findall(r'<a\s+(?:id|name)="([^"]+)"', line))
    return ids


def main():
    root = Path(__file__).resolve().parents[1]
    tracked = subprocess.check_output(["git", "-C", root, "ls-files", "--cached",
                                       "--others", "--exclude-standard", "-z"]).split(b"\0")
    sources = {root / name.decode() for name in tracked if name.endswith(b".md")}
    errors = []
    for path in sorted(sources):
        if not path.is_file():
            continue
        for number, line in prose(path):
            for match in LINK.finditer(line):
                link = urlsplit(match[1] or match[2])
                if link.scheme or link.netloc:
                    continue
                target = (path.parent / unquote(link.path)).resolve() if link.path else path
                if not target.is_relative_to(root) or not target.exists():
                    errors.append((path.relative_to(root), number, "missing local target", match[0]))
                elif link.fragment and target.suffix == ".md" and unquote(link.fragment) not in anchors(target):
                    errors.append((path.relative_to(root), number, "missing Markdown anchor", match[0]))
    for path, number, reason, value in errors:
        print(f"{path}:{number}: {reason}: {value}")
    if not errors:
        print(f"Checked local links in {len(sources)} Markdown files")
    return bool(errors)


if __name__ == "__main__":
    raise SystemExit(main())
