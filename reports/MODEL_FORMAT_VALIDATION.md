# GGUF loading and model-format validation

Gguf validation loaded and verified both official Qwen2.5-Instruct GGUF files on the
i5-1135G7. The native parser agreed with an independent reader for all 630
tensors. Real mapped-weight operations passed their independent numerical
checks. Paired read-only residency peaked at 1,548,853,248 bytes with zero
process swap. The full token and merge mappings agree across the two
models. The experimental boundary is tensor math, with architecture and
tokenizer validation for future inference.

## Baseline and implementation

The accepted baseline was `7fbe09290188ef01a76ea8f91753acef789ff281`.
Before substantive edits, `scripts/verify.sh` passed 7 native and 63
Python tests in both Release and ASan/UBSan. The reference kernels,
disassembly, benchmark records and report are byte-for-byte unchanged.
Gguf validation used the same C++20 Release flags, per-unit ISA overrides and
four-physical-core OpenMP placement on CPUs 0–3. The native library and
nanobind extension build offline after dependencies are installed.

The parser reads little-endian fields with checked extents and bounded
indices. It validates the full tensor directory, Qwen2 schema and
numerical integrity before construction succeeds. Mapping descriptors
close after mmap. The model, C++ TensorViews and exported read-only byte
ndarrays use shared backing ownership. Byte-to-float conversion is
explicit, including F32 tensors. A failed calculation has no execution
state to commit, and application-owned output is invalid on an exception.
Finite weight checks occur at model load. The existing row kernels
retain their checks inside the computation. [Format and API](../docs/GGUF_FORMAT.md)

### Kernel baseline review findings

- Load-time validation rejects non-finite weights and block scales
  before publishing a registry. Tests cover failed-construction cleanup,
  aliasing, repeat use after a rejected operation, and views surviving
  deletion of the parent model.
- The historic 56.4× compares a single-thread FP64 scalar reference with
  four-thread FP32 AVX-512 on a small synthetic matrix. The historic dense
  NumPy/Netlib BLAS reference used one thread. These measurements compare
  different execution and accumulation contracts. This study spent its
  timing budget on real model weights.
- The thermal guard samples Linux package sensors and applicable trip
  points, pauses at 95 °C or a lower trip-derived value, resumes below
  85 °C or the lower corresponding threshold, and bounds each pause at
  45 seconds. The test suite injects readings for cooldown, expiry,
  absent sensors and a lower trip point.

## Official model identities and inventories

| Model | Exact source revision | File bytes | Verified SHA256 |
| --- | --- | ---: | --- |
| Draft 0.5B | `6dd44a1fb35d11b5d1b28902876ce3cc9e882d0e` | 428,730,208 | `7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed` |
| Target 1.5B | `dd26da440ef0330c47919d1ecae0966d24022222` | 1,066,227,232 | `dcd819ff094852c38faba6873d8ff0c9d51eadb2844539e52042ae5d647bbfdb` |

Official pinned LFS metadata matched the expected size and SHA256 before
download, and both streamed file hashes matched after download. Both
were reused on a later verification run. The manifest records the
official source license metadata, Apache-2.0, and the quantization label.
[Model manifest](model_manifest.json)

| Model | Tensors | F32 bytes | Q4_0 bytes | Q8_0 bytes | Q6_K bytes | Logical tensor bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Draft | 291 | 286,208 | 277,853,184 | 144,643,072 | 0 | 422,782,464 |
| Target | 339 | 579,584 | 868,257,792 | 0 | 191,439,360 | 1,060,276,736 |

The Q8_0 and Q6_K tensors are the explicit draft and target output
heads, respectively. F32 includes norm weights and attention biases.
Embeddings and the tested projections are Q4_0. Inventories were generated
using `gguf==0.19.0` before implementing new numeric paths. Then the
native tensor names, type codes, shapes, byte lengths and both offsets
were compared for every entry. Q4_0 reuses all three reference kernels.
F32, Q8_0 and Q6_K have byte-safe scalar row and matrix access.
[Draft inventory](inventories/draft.json) · [Target inventory](inventories/target.json)

## Qwen model configuration

| Model | Embedding | Layers | FFN | Q heads | KV heads | Head and RoPE dimensions | Vocabulary slots | Context metadata |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Draft | 896 | 24 | 4,864 | 14 | 2 | 64 | 151,936 | 32,768 |
| Target | 1,536 | 28 | 8,960 | 12 | 2 | 128 | 151,936 | 32,768 |

Both use RoPE base 1,000,000 and RMSNorm epsilon approximately 1e-6.
Dimensions, GQA geometry and metadata agree with the official pinned
configs. The upstream configs declare tied embeddings. The GGUF
artifacts ship separately quantized explicit output heads, which take
precedence for tensor access. The loader uses the existing embedding
matrix if an otherwise valid Qwen2 file omits the head.
[Draft config comparison](inventories/draft-config.json) ·
[Target config comparison](inventories/target-config.json)

## Tokenizer compatibility

The official and GGUF mappings agree for every assigned ID in both
directions. Draft and target share 151,665 assigned tokens, 151,387
ordered merges, 22 added-token records and 271 unused vocabulary
positions. The Qwen2 pre-tokenizer and special-token semantics agree for
all fixtures. Both models produced identical English, code, JSON,
Unicode, multilingual, whitespace, special-token and multi-turn chat
IDs. Official and GGUF chat template texts differ, while their tested
ordinary instruction chats render identically with and without the
generation prompt. Tool-specific template equivalence remains unverified.
[Tokenizer evidence](tokenizer/compatibility.json) · [Tokenizer contract](../docs/TOKENIZER_CONTRACT.md)

## Verification

| Gate | Result |
| --- | --- |
| Kernel baseline | 7 native and 63 Python passed in Release and ASan/UBSan |
| GGUF validation Release | 10 native and 119 Python passed |
| GGUF validation ASan/UBSan | 10 native and 119 Python passed |
| Native-only Release configuration | 10 native passed |
| Real-model pytest group | 2 passed |
| Deterministic sanitizer mutation run | 240 mutations, 237 controlled rejections and 3 valid mutations |
| kernel baseline ISA verification | Release row audit passed and GDB stepped a YMM and a ZMM FMA |

Native ASan leak detection was enabled. Python sanitizer execution
preloaded ASan and the C++ runtime, and disabled leak attribution for
the host interpreter. Tests exercised truncation, malformed headers and
encodings, arithmetic overflow, malformed layouts, Qwen shape/type
mismatches, non-finite data, descriptor and VMA cleanup, mapping ownership
across moves, and read-only NumPy arrays.
[Verification output](benchmarks/gguf-model-loading/verification.txt) ·
[Release disassembly](benchmarks/gguf-model-loading/row-disassembly.txt) ·
[Runtime ISA trace](benchmarks/gguf-model-loading/simd-execution.txt)

## Real-weight numerical results

Each model exercised token embedding row 4242, attention K bias,
output norm and an output-head row. Every row read matched the
independent decoder exactly. GEMV used activations generated with seed
35217 and an independent FP64 reference that decoded at most 32 rows
per batch using the pinned `gguf` library. The kernel baseline absolute
tolerance `1e-6 + 1e-5 * sum(abs(weight * activation))` was retained.
Q, K and feed-forward gate used complete matrices, and output-head
GEMV used 64 consecutive rows beginning at 4242.

| Model | Matrix | Scalar median ms | AVX2 median ms | AVX-512 median ms | Max absolute error |
| --- | --- | ---: | ---: | ---: | ---: |
| Draft | Q 896 × 896 | 1.424 | 0.183 | 0.156 | 1.251e-6 |
| Draft | K 128 × 896 | 0.195 | 0.171 | 0.138 | 6.791e-7 |
| Draft | Gate 4864 × 896 | 7.187 | 0.241 | 0.277 | 1.166e-7 |
| Draft | Q8_0 output slice 64 × 896 | 0.058 | — | — | 2.322e-8 |
| Target | Q 1536 × 1536 | 3.858 | 0.213 | 0.271 | 8.087e-7 |
| Target | K 256 × 1536 | 0.731 | 0.170 | 0.158 | 4.907e-7 |
| Target | Gate 8960 × 1536 | 23.183 | 0.627 | 0.476 | 2.743e-7 |
| Target | Q6_K output slice 64 × 1536 | 0.299 | — | — | 3.818e-8 |

The worst normalized error was 0.002521 of the bound. Timing covers a
first call and seven warm calls per operation through nanobind.
First-call data follows integrity scanning and, for GEMV, independent
reference construction. Files were already in the page cache to an
unknown extent. The report makes no cold-cache or token-throughput
claim. The raw records include hashes, shapes, seeds, timings, fault
deltas, selected kernels and output checksums.
[Final benchmarks](benchmarks/gguf-model-loading/weights.json) ·
[Initial guarded run](benchmarks/gguf-model-loading/weights-pilot.json)

## Loading, memory and temperature

| Model | mmap ms | Open and admission ms | Parse and config ms | Integrity ms | Constructor ms | Minor / major load faults | Process RSS after integrity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Draft | 0.008 | 0.030 | 6.885 | 46.836 | 56.110 | 4,023 / 0 | 475,643,904 B |
| Target | 0.011 | 0.021 | 7.033 | 101.005 | 116.662 | 11,307 / 0 | 1,119,555,584 B |

The constructor includes post-scan admission checks and resource
observations. mmap creation does not imply that weights have been read.
The smaller load completed and unmapped before target loading.
The paired run then passed admission and held both mappings concurrently.
It recorded 1,494,957,440 virtual mapped file bytes and 1,494,962,176
resident model mapping bytes, including page rounding. Peak sampled
process RSS was 1,548,853,248 B (1.442 GiB), with 29,970,432 B anonymous
and 1,518,882,816 B file-backed at that sample. Both mappings were
released at the end and RSS returned to 53,899,264 B.

Process swap remained zero. The final benchmark saw system-wide swap
changes of 1,168 pages in and zero pages out. The pilot saw 4,881 in
and 1,291 out. These are host counters. Bootstrapping with a single
model and its zero-copy scan did not require permanent page residency.
The full-residency plan estimates 1,940,209,024 B at 1024 tokens and
1,982,152,064 B at 2048, including 16 extra slots per model. At 4096
tokens, it projects 2,066,038,144 B, over the 2,000,000,000 B limit.
[Memory accounting and cache sizing](../docs/MODEL_MEMORY_BUDGET.md)

The highest sampled package reading across recorded workloads was
100.0 °C in the pilot. The final real-weight run peaked at 98.05 °C on
the monitored sensors and recorded five cooldown samples across four
pauses. The inventory check also paused. No final sustained run was
aborted for temperature. These are between-call readings and cannot
establish the highest in-kernel temperature. No thermal policy or CPU
governor was changed.

## Defects found, limitations and single-token baseline decisions

- The baseline verification script regenerated the kernel baseline hardware
  snapshot. Those files were restored to the baseline versions, and
  the script now accepts a separate evidence directory for later runs.
- An exploratory combined shell attempted a target load after probing
  the draft and hit the memory admission gate. The target succeeded
  when independently admitted. Subsequent runs exercised ordered
  unloads and verified paired residency under the ceiling. Admission
  now reports its observed memory fields and charges unfaulted bytes
  for every mapping retained by either a model or a view.
- mmap requires an immutable backing inode. The downloader atomically
  replaces a separate inode and cannot guard against external mutations
  or truncation of an active mapping. The loader supports only the
  documented single-file Qwen2 schema and observed quantization types.
- single-token baseline needs an explicit output-logit padding mask, a canonical chat
  template choice for tools, and a measured workspace/KV allocation
  budget. Start paired integration at 1024 tokens. Confirm the remaining
  margin before 2048 tokens. The benchmark measures selected tensor
  operations and a bounded output-head range.

## Executed reproduction commands

The local reference environment contained `gguf==0.19.0`,
`tokenizers==0.23.1` and `Jinja2==3.1.6`. Release and sanitizer builds used
two-job CMake presets. Exact gate output appears in the linked
verification logs.

```bash
python -m venv --system-site-packages .venv-reference
.venv-reference/bin/python -m pip --require-virtualenv install \
  'gguf==0.19.0' 'tokenizers==0.23.1' 'Jinja2==3.1.6'
.venv/bin/python py/download_models.py
.venv-reference/bin/python py/inspect_models.py
TIGER_HARDWARE_REPORTS=build/gguf-model-loading/hardware scripts/verify.sh
cmake -S . -B build/native -G Ninja -DCMAKE_BUILD_TYPE=Release -DTIGER_PYTHON=OFF
cmake --build build/native --parallel 2
.venv/bin/python py/hardware_probe.py run --check build/native/tiger_isa_check -- \
  ctest --test-dir build/native --output-on-failure
python scripts/isa_evidence.py --output reports/benchmarks/gguf-model-loading/row-disassembly.txt
.venv/bin/python py/hardware_probe.py run -- \
  gdb -nx -q -batch -x scripts/trace_simd.gdb build/release/tiger_native_tests
export PYTHONPATH="$PWD/py:$PWD/build/release"
.venv-reference/bin/python py/hardware_probe.py run -- \
  .venv-reference/bin/python py/benchmark_model_weights.py
.venv-reference/bin/python py/hardware_probe.py run -- \
  .venv-reference/bin/python py/inspect_models.py --compare-native
.venv-reference/bin/python py/hardware_probe.py run -- \
  .venv-reference/bin/python py/tokenizer_validation.py
.venv-reference/bin/python py/hardware_probe.py run -- \
  .venv-reference/bin/python -m pytest -q tests/real
```

## Acceptance

- [x] kernel baseline regressions passed and historical results were preserved.
- [x] Both official pinned files downloaded and hash verified.
- [x] Both files safely parsed and all independent tensor inventory entries match.
- [x] Observed tensor formats and every required Qwen layer shape have validated access paths.
- [x] Read-only tensor views retain ownership through moves and Python deletion.
- [x] Real weights match independent row and FP64 dot product references.
- [x] Complete token mappings and representative chat behavior establish tokenizer compatibility.
- [x] Malformed, overflow, native-only, Release and sanitizer gates passed.
- [x] Mapping, peak RSS, swap, thermal and workload observations recorded.
- [x] Model weights and credentials excluded from Git.
- [x] Reproduction commands and raw evidence recorded.

There are no open GGUF validation blockers.
