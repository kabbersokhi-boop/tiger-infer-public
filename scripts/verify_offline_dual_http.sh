#!/usr/bin/env bash
# Run only in a fresh user/network namespace following headless admission.
set -euo pipefail
cd "$(dirname "$0")/.."
artifact=${1:?provide output artifact path}
port=${2:-8077}
ip link set lo up
export PYTHONPATH="$PWD/py:$PWD/build/release"
python_bin=.venv-reference/bin/python
"$python_bin" py/hardware_probe.py run -- "$python_bin" py/server.py --profile dual --pause 83000 --port "$port" &
worker=$!
trap 'kill -TERM "$worker" 2>/dev/null || true; wait "$worker" 2>/dev/null || true' EXIT
"$python_bin" - "$port" <<'PY'
import sys
from time import monotonic, sleep
import httpx

deadline = monotonic() + 100
with httpx.Client(trust_env=False) as client:
    while True:
        try:
            client.get(f"http://127.0.0.1:{sys.argv[1]}/health", timeout=.5)
            break
        except (httpx.ConnectError, httpx.TimeoutException):
            if monotonic() >= deadline:
                raise
            sleep(.25)
PY
"$python_bin" scripts/probe_dual_http.py --port "$port" --output "$artifact"
