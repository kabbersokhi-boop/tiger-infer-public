#!/usr/bin/env bash
# Keep generic runners useful when AVX-512 or four physical cores are absent.
set -euo pipefail
build=${1:?build directory required}
mode=${2:-release}
py=$PWD/.venv/bin/python
export PYTHONPATH="$PWD/py:$PWD/$build:$PWD/tests/python"
export PYTHONDONTWRITEBYTECODE=1
if [[ "$mode" == sanitize ]]; then
    export ASAN_OPTIONS=detect_leaks=1:halt_on_error=1
    export UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1
fi
if "$build/tiger_isa_check" | "$py" -c 'import json,sys; sys.exit(not json.load(sys.stdin)["vnni"])' &&
   "$py" -c 'from hardware_probe import physical_cpus; physical_cpus()'; then
    run=("$py" py/hardware_probe.py run --check "$build/tiger_isa_check" --)
    "${run[@]}" ctest --test-dir "$build" --output-on-failure
    suites=(tests/python tests/service)
else
    echo "Full SIMD/affinity suite unavailable. Running standalone native and scalar/API fixtures."
    ctest --test-dir "$build" --output-on-failure -R '^(portable\.|native\.(format|swiglu)$|gguf\.(malformed|mutations|attention|extended_attention|arena)$|speculative\.)'
    run=()
    suites=(tests/python/test_core.py::test_swiglu
            tests/python/test_gguf.py::test_bad_field tests/python/test_gguf.py::test_truncation
            tests/python/test_gguf.py::test_invalid_numeric_cleanup
            tests/python/test_gguf.py::test_view_lifetime_and_readonly
            tests/service -k 'not test_native_http_prefix and not test_actual_native_dual and not test_experimental_int8_http')
fi
if [[ "$mode" == sanitize ]]; then
    export LD_PRELOAD="$(g++ -print-file-name=libasan.so):$(g++ -print-file-name=libstdc++.so)"
    export ASAN_OPTIONS=detect_leaks=0:halt_on_error=1
fi
"${run[@]}" "$py" scripts/release_smoke.py
"${run[@]}" "$py" -m pytest -q -p no:cacheprovider tests/bootstrap "${suites[@]}"
