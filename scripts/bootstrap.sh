#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin=${TIGER_PYTHON_BIN:-python3}
command -v "$python_bin" >/dev/null || { echo "Missing dependency: $python_bin" >&2; exit 1; }
exec "$python_bin" scripts/bootstrap.py "$@"
