#!/usr/bin/env bash
# Use cached Playwright and an existing Chromium installation.
set -euo pipefail
cd "$(dirname "$0")/.."
profile=${1:-draft}
port=${2:-8078}
output=${3:-reports/screenshots/streaming-http}
ip link set lo up
export PYTHONPATH="$PWD/py:$PWD/build/release"
python_bin=.venv-reference/bin/python
"$python_bin" py/hardware_probe.py run -- "$python_bin" py/server.py --profile "$profile" --page-size "${TIGER_PAGE_SIZE:-8}" --pause 83000 --port "$port" &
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
            client.get(f"http://127.0.0.1:{sys.argv[1]}/health", timeout=1).raise_for_status()
            break
        except (httpx.ConnectError, httpx.TimeoutException):
            if time.monotonic() >= deadline:
                raise
            time.sleep(.25)
PY
if [[ "$profile" == dual ]] && ! awk '/^MemAvailable:/ {ready = ($2 >= 1835008)} END {exit !ready}' /proc/meminfo; then
  echo "Running the bounded HTTP smoke without Chromium because host memory headroom is low."
  "$python_bin" scripts/benchmark_http.py --profile dual --port "$port" --isolated-network \
    --output "${TIGER_BROWSER_EVIDENCE:-reports/benchmarks/streaming-http/dual-http.json}"
else
  node scripts/streaming_browser.mjs "$port" "$profile" "$output"
fi
