# Coder format compatibility and context validation

**Implementation and synthetic acceptance passed. Real Coder inference remains unverified.** The official Q4_0 file header and three official tokenizer fixtures matched the supported Qwen2 layout. A guarded transfer stopped before full-file publication, so there are no real Coder generation outputs, behavioral scores, latency figures or long-context measurements. The implementation baseline was `d32c17eca65784f142320f86218454f2bc639b49`.

## Official compatibility

- The official artifact is `qwen2.5-coder-1.5b-instruct-q4_0.gguf`, 1,066,227,264 bytes, with LFS SHA256 `aa8353e0d0fca3a0041828701e90db7635197400f040676d11d7798665fa316e`. The GGUF revision is `f86cb2c1fa58255f8052cc32aeede1b7482d4361` and the source revision is `2e1fd397ee46e1388853d2af2c993145b0f1098a`. Both upstream repositories identify Apache 2.0. [Official GGUF](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF/tree/f86cb2c1fa58255f8052cc32aeede1b7482d4361) · [Official source](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct/tree/2e1fd397ee46e1388853d2af2c993145b0f1098a)
- The independent `gguf 0.19.0` reader inspected an exactly bounded HTTP 206 header. The metadata and tensor table end at byte 5,950,528. The script used a sparse scratch file to give the reader the logical file extent. It read only metadata and descriptors. All 339 tensors match the accepted target layout by name, type, dimensions and size. The inventory contains 197 Q4_0, 141 F32 and one Q6_K tensor. Embedding is Q4_0 and the explicit output projection is Q6_K. No new tensor format or model arithmetic was required. [Independent inventory](benchmarks/coder-validation/coder-inventory.json)
- Header metadata matched official source geometry, including 28 layers, 1,536 hidden values, 8,960 intermediate values, 12 query heads, 2 KV heads, RoPE 1,000,000 and RMS epsilon about 1e-6. The verified official tokenizer matched all 151,665 assigned IDs out of 151,936 slots, the native mask declaration and BPE merge ordering. Three template cases matched the embedded rendering and produced 41, 39 and 40 prompt tokens. Stop IDs are 151645 and 151643. All official text assets used per-model SHA256 pins, independently of the draft and target artifacts. [All asset hashes](../docs/CODER_MODEL.md)

## Implementation and synthetic verification

- The Coder profile opens a single model and cache arena, selects the Coder tokenizer, exposes only FP32, and validates model and decoding identity before execution. The workbench has source and task inputs, system instructions, five compact presets, real tokenizer accounting from the request's prefill event, copy, cancel and the existing telemetry stream. It leaves generated text inert and rejects oversized source or context without truncation.
- The native default is 1024. A 2048 runtime is explicit, checked against model metadata, and backed by sufficient automatically sized pages. A 1024 session in a 2048 runtime has the same session reservation as a 1024 session in a 1024 runtime. Paged, contiguous and batched paths agree bitwise in synthetic fixtures. One fixture compared all 2048 positions of KV plus final logits; it also reused 2040 prefix positions, rolled back a late stage, tested copy-on-write across a page boundary and restored exact output. Exhaustion and cancellation preserved committed data. The native RoPE and causal attention oracle covered positions 1023, 1024, 1025 and 2047, then rejected position 2048. 4096 is unsupported.
- Release and ASan/UBSan each passed **26 native, 274 engine Python and 47 service tests**. Native-only passed **26**. Chromium passed the coding workspace workflow with a synthetic model and synthetic tokenizer, native serving, bounds rejection, literal rendering, context accounting, clipboard verification and a mobile layout test. [Verification summary](benchmarks/coder-validation/verification.txt) · [Synthetic browser screenshot](screenshots/coder-validation/coder-synthetic.png)

## Resource and coding results

| Gate | Result |
| --- | --- |
| Official model header and tokenizer | Supported structure and exact pinned text assets |
| Local full-file verification | Acquisition interrupted before the file completed |
| Real native startup, reference projection and HTTP generation | Deferred following the thermal abort |
| Real coding acceptance | 0 evaluated. No real output, token count or throughput |
| Sandbox scoring | 12/12 hand-authored reference cases accepted, two deliberately wrong outputs rejected, and a SQL mutation blocked |
| Real 2048-token execution | Unverified. The complete-capacity evidence uses synthetic weights |

The independent start gate admitted one rate-limited download at 67 °C and 1,887,985,664 B available on the host. Native thermal protection stopped the transfer during cooldown. The immediate package sample was 100 °C, host availability 1,243,152,384 B, and host swap-out increased by 94 pages across the attempt. The retained, ignored partial was 91,676,672 B. No model was mapped and no serving process RSS or swap measurement applies to that attempt. There was no retry. [Resource observations](benchmarks/coder-validation/coder-admission.json)

The Coder page-16 arena reserves 33,030,144 B at 1024 or 62,390,272 B at 2048. The complete 2048-position planning estimate is 1,576,449,088 B under the 2,000,000,000 B ceiling, including a conservative 256 MiB Python and library allowance and 128 MiB tokenizer construction allowance. The measured real-model RSS remains unavailable. Native allocation and host checks remain authoritative. [Memory breakdown](../docs/CONTEXT_CAPACITY.md)

The 12-task harness covers Python, JSON, strings, algorithms, SQLite, isolated fixes and generated tests against behavioral cases. It runs only through bubblewrap with isolated user, network and process namespaces, dropped capabilities, a read-only library mount, a temporary filesystem and CPU, memory, process, output and wall bounds. SQL is confined to a temporary in-memory database with a read-only authorizer for the candidate query. A static-only fallback does not record a behavioral pass. In the synthetic harness setup, the SQL fixture initially needed an explicit commit before enabling the authorizer. The extended cache fixture also moved its copy-on-write check to a shared page, since the final page computed on a warm request was private. [Task definitions](../scripts/coding_cases.json) · [Synthetic evaluator results](benchmarks/coder-validation/coding-harness.json)

## Executed verification and reproduction

~~~bash
export PYTHONPATH=py:build/release
TIGER_HARDWARE_REPORTS="$PWD/build/coder-validation/hardware" bash scripts/verify.sh
cmake -S . -B build/native -G Ninja -DCMAKE_BUILD_TYPE=Release -DTIGER_PYTHON=OFF
cmake --build build/native --parallel 2
.venv-reference/bin/python py/hardware_probe.py run --check build/native/tiger_isa_check -- \
  ctest --test-dir build/native --output-on-failure

python_bin=.venv-reference/bin/python
PYTHONPATH=py:build/release:tests/python "$python_bin" py/hardware_probe.py run -- \
  "$python_bin" -m pytest -q tests/service
PYTHONPATH=py:build/sanitize:tests/python "$python_bin" py/hardware_probe.py run \
  --check build/sanitize/tiger_isa_check -- env \
  LD_PRELOAD="$(c++ -print-file-name=libasan.so):$(c++ -print-file-name=libstdc++.so)" \
  ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
  "$python_bin" -m pytest -q tests/service

"$python_bin" py/fetch_generation_config.py --with-tokenizer --model coder
# Build/coder-validation contains the four pinned source JSON files.
PYTHONPATH=py "$python_bin" scripts/inspect_coder_inventory.py --assets build/coder-validation \
  --output reports/benchmarks/coder-validation/coder-inventory.json
python scripts/verify_coding_fixtures.py
PYTHONPATH=py:build/release:tests/python:tests/service "$python_bin" py/hardware_probe.py run -- \
  "$python_bin" tests/service/browser_coder.py
# Separately, after /health is ready, use local TIGER_PLAYWRIGHT and TIGER_CHROME paths.
node scripts/coder_browser.mjs reports/screenshots/coder-validation/coder-synthetic.png
PYTHONPATH=py:scripts .venv/bin/python scripts/coder_admission_probe.py --acquire --wait 50 \
  --output reports/benchmarks/coder-validation/coder-admission.json
~~~

Use fresh output filenames for repeated evidence collection. Native ASan keeps leak detection enabled. The Python host process retains the prior ASan preload and leak-report exclusions. There was no fresh real inference attempt after the download abort. The [launch documentation](../docs/CODER_MODEL.md) covers the path once a complete verified local asset is available.
