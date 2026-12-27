#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin=.venv/bin/python
export PYTHONPATH="$PWD/py:$PWD/build/release"

cmake --preset release
cmake --build --preset release
"$python_bin" py/hardware_probe.py record --output "${TIGER_HARDWARE_REPORTS:-reports}"
"$python_bin" py/hardware_probe.py run -- ctest --preset release
"$python_bin" py/hardware_probe.py run -- "$python_bin" -m pytest -q -rP tests/python

cmake --preset sanitize
cmake --build --preset sanitize
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
    "$python_bin" py/hardware_probe.py run --check build/sanitize/tiger_isa_check -- ctest --preset sanitize

asan_lib="$(c++ -print-file-name=libasan.so)"
stdlib_lib="$(c++ -print-file-name=libstdc++.so)"
PYTHONPATH="$PWD/py:$PWD/build/sanitize" \
    "$python_bin" py/hardware_probe.py run --check build/sanitize/tiger_isa_check -- \
    env LD_PRELOAD="$asan_lib:$stdlib_lib" ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 \
    UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 "$python_bin" -m pytest -q tests/python
