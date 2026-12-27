#!/usr/bin/env bash
# Invoke inside unshare -Urn. The service uses native resource guards.
set -euo pipefail
cd "$(dirname "$0")/.."
profile=${1:-target}
artifact=${2:-reports/benchmarks/streaming-http/http-target.json}
pause=${3:-84000}
port=${4:-8077}
ip link set lo up
export PYTHONPATH="$PWD/py:$PWD/build/release"
python_bin=.venv-reference/bin/python
"$python_bin" py/hardware_probe.py run -- "$python_bin" py/server.py --profile "$profile" --page-size 8 --pause "$pause" --port "$port" &
worker=$!
trap 'kill -TERM "$worker" 2>/dev/null || true; wait "$worker" 2>/dev/null || true' EXIT
"$python_bin" - "$port" <<'PY'
import sys
import time
import httpx

with httpx.Client(trust_env=False) as client:
    deadline = time.monotonic() + 110
    while True:
        try:
            client.get(f"http://127.0.0.1:{sys.argv[1]}/health", timeout=1)
            break
        except (httpx.ConnectError, httpx.TimeoutException):
            if time.monotonic() >= deadline:
                raise
            time.sleep(.25)
PY
"$python_bin" scripts/benchmark_http.py --profile "$profile" --port "$port" --output "$artifact" --isolated-network
