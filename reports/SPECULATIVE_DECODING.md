# Speculative decoding correctness and cost

Speculative decoding adds a native CPU-only decoder with transactional greedy and
temperature speculation, eager and delayed reconciliation, and adaptive
target-only fallback. The accepted starting point was batched verification
`e0dfdb958eee54152f1648334d6590463b6732e2`. The validated models are the
official Qwen2.5 Instruct 0.5B and 1.5B Q4_0 files recorded in the
[model manifest](model_manifest.json). Paged KV and serving remain
outside this phase.

## Implementation and numerical evidence

Batched verification shared decoded vectors by also merging FP32 accumulator streams.
That changed the reduction tree and could affect later proposals through
FP16 cache rounding. The speculative decoding kernels preserve the serial per-token
groups and the same final reductions. AVX2 uses three-token tiles and
four accumulators per token. AVX-512 uses up to eight tokens and two
accumulators per token. A mixed wide-input batch dispatches each token
independently. F32 and scalar paths retain column order. The serial
verifier remains selectable. Both scheduling variants use the same
transactional staging interface.

Committed logits predict the first candidate. Verification row i
predicts the token following candidate i, with the preceding pending
input shifted into row 0 in delayed mode. After the first mismatch,
the target chooses the correction and the remaining suffix is rejected.
A bonus, if allowed, uses the final staged row. The eager schedule brings
both sessions to the published frontier in each dual-model round. The
delayed schedule may leave one verified token pending on both sessions
and bills its physical processing in the following round or at
termination. During a target-only interval the draft may lag and can
only catch up by reading the committed token history.

If any stage raises or is cancelled, the decoder discards both sessions.
This includes a failure after target commit or during draft
reconciliation. The caller receives zero new tokens from that round.
The request becomes terminal and previously published tokens remain
valid. Native fault injection exercised all five round boundaries.
Python also caused a genuine nonfinite output inside target batch
verification after the tentative slots had been written. The request
reported an abort and exposed neither cache frontier.

All batch widths from one to eight and all four tensor formats matched
the corresponding serial SIMD or scalar bits on synthetic projections,
including signed and subnormal scale cases. Synthetic Transformer tests
compared full logits, selected intermediates, committed FP16 bit
patterns, and continuation. The real comparisons use complete
151,936-slot rows, including the unused-slot mask, and compare layer
intermediates, one rejected suffix position, all retained FP16 words,
and a serial continuation. The numeric criterion is bitwise equality.
Independent single-token baseline and batched verification quantized NumPy comparisons remain
the architectural reference for the accepted serial kernels.

[Decoder and state machine](../docs/SPECULATIVE_DECODING.md) ·
[Sampling contract](../docs/SAMPLING_CORRECTNESS.md) ·
[batched verification numerical evidence](BATCHED_VERIFICATION.md)

## Sampling and policy

The full-vocabulary sampler normalizes assigned-token logits in FP64.
Each request retains the draft probabilities actually used for the
proposals. It accepts with min(1,p(x)/q(x)) and samples the positive
p−q residual on rejection. The native statistical tests each ran
100,000 proposals against analytic categorical targets. All cases met
the declared six-sigma bound.

| Case | Expected first through fourth counts | Observed |
| --- | --- | --- |
| Unequal distributions | 10,000 / 20,000 / 40,000 / 30,000 | 10,018 / 19,818 / 40,287 / 29,877 |
| Identical distributions | 10,000 / 20,000 / 40,000 / 30,000 | 10,109 / 20,122 / 39,697 / 30,072 |
| Disjoint support | 20,000 / 80,000 / 0 / 0 | 19,946 / 80,054 / 0 / 0 |
| Partial overlap | 25,000 / 0 / 75,000 / 0 | 24,969 / 0 / 75,031 / 0 |

Adaptive mode starts with two ordinary target rounds. With enough
budget it makes at most two exploratory probes, up to K=2 and K=4.
It compares guarded throughput using position-conditional acceptance and
round-cost EWMAs, with a 15% entry margin, a 5% incumbent margin, and
retirement after two consecutive measured losses. Serial periods can
skip draft computation entirely. Lookup mode uses repeated suffixes in
the request history and shares the verifier. Temperature sampling
requires a neural draft or target-only mode.

[Seeded native outcome log](benchmarks/speculative-decoding/sampling.txt)

## Canonical real-model matrix

Each row compares 911,616 FP32 logit words (four staged rows, prefix
and continuation). Every comparison returned identical bits. The KV
comparison includes the retained three-token prefix commit and
the subsequent serial position.

| Model | ISA | FP32 trace words | FP16 cache words | Maximum finite logit error |
| --- | --- | ---: | ---: | ---: |
| Draft 0.5B | AVX2 | 167,936 | 36,864 | 0 |
| Draft 0.5B | AVX-512 | 167,936 | 36,864 | 0 |
| Target 1.5B | AVX2 | 299,008 | 86,016 | 0 |
| Target 1.5B | AVX-512 | 299,008 | 86,016 | 0 |

The draft file measured 428,730,208 bytes with SHA-256
`7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed`.
The target file measured 1,066,227,232 bytes with SHA-256
`dcd819ff094852c38faba6873d8ff0c9d51eadb2844539e52042ae5d647bbfdb`.
The hashes were streamed before the canonical comparisons. Six debugger
stops single-stepped YMM or ZMM FMAs in the three quantized kernel
formats. The disassembly audit also verifies that AVX2 has no EVEX
encodings in the tested tile.

[Draft AVX2](benchmarks/speculative-decoding/draft-canonical-avx2.json) ·
[Draft AVX-512](benchmarks/speculative-decoding/draft-canonical-avx512.json) ·
[Target AVX2](benchmarks/speculative-decoding/target-canonical-avx2.json) ·
[Target AVX-512](benchmarks/speculative-decoding/target-canonical-avx512.json) ·
[Disassembly](benchmarks/speculative-decoding/disassembly.txt) ·
[Executed instructions](benchmarks/speculative-decoding/isa-execution.txt)

## End-to-end methodology

Each run uses a fixed prompt, seed, kernel policy and generation cap.
Chat and raw completion prompts are labeled in the raw artifacts.
Serial, eager, delayed, adaptive and lookup use the same target model
and count the work of consuming the final emitted token. Timed work
includes all draft proposals, target verification, corrections,
bonuses and terminal cleanup. Model load and prompt prefill are
separate. The comparison reports both wall throughput and wall time
excluding native cooling and pacing. The latter still includes
scheduling and sampling. The artifact records guard start/end samples,
host memory and swap, every proposed and emitted ID, and every round
latency. No system caches were cleared. Initial cache residency and
background host load varied.

Batched verification's target batch ratios were isolated verification results. The
results below include the native draft and the complete target loop.
The first AVX2 arithmetic run used the full instruction template, and
later code/lookup runs used the raw prompt for thermally bounded trials.

| Workload | Mode | Accepted / proposed | Guarded tokens/s | Tokens/s excluding cooldown |
| --- | --- | ---: | ---: | ---: |
| Held-out arithmetic, AVX2 K=2 | Serial | 0 / 0 | 2.73 | 6.24 |
| Held-out arithmetic, AVX2 K=2 | Eager | 2 / 2 | 2.31 | 5.42 |
| Coding prefix, AVX2 K=2 | Serial | 0 / 0 | 1.28 | 5.52 |
| Coding prefix, AVX2 K=2 | Eager batched | 2 / 4 | 1.85 | 4.04 |
| Coding prefix, AVX2 K=2 | Delayed batched | 2 / 4 | 2.73 | 5.45 |
| Coding prefix, AVX2 K=2 | Eager serial verifier | 2 / 4 | 1.65 | 3.16 |
| Coding prefix, AVX-512 K=4 | Serial | 0 / 0 | 4.70 | 7.75 |
| Coding prefix, AVX-512 K=4 | Eager batched | 3 / 8 | 1.88 | 4.38 |
| Coding prefix, AVX-512 K=4 | Delayed batched | 3 / 8 | 1.58 | 4.39 |
| Repeated text, AVX2 | Serial | 0 / 0 | 2.15 | 6.40 |
| Repeated text, AVX2 | Adaptive up to K=4 | 1 / 6 | 1.11 | 3.50 |
| Repeated text, AVX2 | Lookup up to K=4 | 5 / 5 | 2.17 | 6.32 |
| Stochastic coding, AVX2 K=2 | Serial | 0 / 0 | 2.77 | 6.29 |
| Stochastic coding, AVX2 K=2 | Delayed batched | 2 / 4 | 0.91 | 3.74 |

All completed matched greedy runs emitted the same token IDs. In the
three subsequent, order-alternated AVX2 coding pairs, delayed/serial
throughput was 1.27×, 0.47× and 0.77× guarded, and 0.67×, 0.67×
and 0.59× excluding cooldown. The median paired ratios were **0.77×
guarded and 0.67× excluding cooldown**. The reversed-order AVX-512
K=2 pair returned 1.47× guarded and 0.71× excluding cooldown. The
guarded gains in individual pairs coincided with slower, more heavily
paced serial runs. Per-run median amortized latency is in the raw
records. The sample sizes were below the declared p95 reporting floor.

In the matched AVX2 coding trial, eager reconciliation consumed
1,151 ms and delayed reconciliation consumed 322 ms, both including
any guard waits during those stages. Delayed draft catch-up took a
further 87 ms within the 440 ms proposal stage. The target made three
calls with delayed scheduling and four with eager scheduling, while
both made six draft forward/prefill calls. AVX-512 K=4 took 673 ms
of eager reconciliation and 335 ms delayed. Its delayed run had
fewer target calls and slower guarded end-to-end throughput. The
raw records retain actual correction, bonus, verification and
cooldown costs.

Adaptive decoding made two probes on the repetitive request, then
retired speculation and issued four more target-only rounds. The
coding workload with a four-token output budget remained target-only
for the entire adaptive run. The repetitive lookup found five valid
proposals with all accepted. Its effective throughput was close to
serial in this run. The factual, JSON, multi-turn and low-predictability
corpus entries and the held-out Unicode entry are available for
future bounded measurements. This report draws performance conclusions
from the measured workloads.

**Performance verdict.** speculative decoding demonstrates transactional speculation
and real weight reuse. The end-to-end evidence supports retaining
ordinary target-only decoding as the default.

[All raw trials](benchmarks/speculative-decoding/) ·
[AVX2 repeated pairs](benchmarks/speculative-decoding/avx2-code-k2-pairs.json) ·
[AVX-512 reversed K=2 pair](benchmarks/speculative-decoding/avx512-code-k2-pair.json) ·
[Adaptive and lookup rounds](benchmarks/speculative-decoding/avx2-repeat-adaptive.json)

## Generated output and resources

The offline CLI ran both models inside an isolated network namespace
and printed `4` with IDs `[19, 151645]`. The AVX2 coding run emitted
`" def add_two_numbers"` with IDs `[707, 912, 23241, 32964]`. The
repetition run emitted `" one two one two one two one two one"`
with IDs `[825, 1378, 825, 1378, 825, 1378, 825, 1378, 825]`.
The real temperature smoke at 0.8 produced
`" def sum_two_numbers"` in serial mode and
`" def add_two_numbers"` in delayed mode with the same seed.
The seeded categorical gate establishes distributional validation.
Identical seeded sequences across target-only and speculative policy
are outside that contract.

The highest measured paired-process RSS was **1,689,542,656 bytes**
at 1024 positions per model, leaving 310,457,344 bytes below the
exclusive 2,000,000,000-byte ceiling. Recorded process swap was zero
in the completed generation workloads. Minimum sampled host
MemAvailable at timed workload boundaries was 3,202,609,152 bytes.
The initial arithmetic process observed host activity totaling 1,351 swap-in and 6,225 swap-out pages over loading and
execution. Later benchmark processes observed zero to three host
swap-out pages per process. These host counters cover the machine
and cannot attribute the pages to TigerInfer. The highest sampled
CPU package temperature was **99 °C**, in the first eager arithmetic
run. The guard paced and paused as configured. The same prompt on the
offline delayed run peaked at 90 °C, spent 17.46 s in guard waits
including prefill, and observed three host swap-out pages.

The two session reservations were 21,100,544 and 39,757,824 bytes
including 12,582,912 and 29,360,128 bytes of FP16 KV. The decoder
reserved another 6,212,608 bytes for greedy dual-model work or
9,859,072 bytes for temperature mode at K=2. The mappings and
Python/tokenizer residency were present in the observed RSS.

[Offline generation trace](generation/speculative-decoding/offline-arithmetic.json) ·
[Outputs, proposals and accept/reject transcripts](generation/speculative-decoding/transcripts.json) ·
[Memory budget](../docs/MODEL_MEMORY_BUDGET.md)

## Evidence and reproduction

The first accepted-baseline Release and ASan/UBSan runs passed 15
native and 172 Python tests each. In the initial real-model process
two cases passed before the process-swap guard stopped the run. The
first failure observed 26,816,512 bytes of process swap and 12,353 host
swap-out pages. Five cases failed under that invocation. Fresh
processes passed all seven accepted real-model cases plus the new
strict and batched dual-model integration case. System settings and
guard thresholds were unchanged. Final Release and ASan/UBSan runs
each passed 18 native and 227 Python tests. The native-only build
passed 18 tests. The results are retained in the [gate log](benchmarks/speculative-decoding/verification.txt).
ASan leak detection ran for the native suite. Python ran under ASan
and UBSan with host interpreter leak attribution excluded.

Run from the repository root with the accepted local environments and
pinned model files. Select unused result filenames for benchmark reruns.

```bash
export PYTHONPATH=$PWD/py:$PWD/build/release
run() { .venv-reference/bin/python py/hardware_probe.py run -- .venv-reference/bin/python "$@"; }

TIGER_HARDWARE_REPORTS="$PWD/build/speculative-decoding/hardware" bash scripts/verify.sh
cmake -S . -B build/native -G Ninja -DCMAKE_BUILD_TYPE=Release -DTIGER_PYTHON=OFF
cmake --build build/native --parallel 2
.venv/bin/python py/hardware_probe.py run --check build/native/tiger_isa_check -- \
  ctest --test-dir build/native --output-on-failure
.venv/bin/python py/hardware_probe.py run -- build/release/tiger_sampling_tests sampling
python scripts/batch_isa_evidence.py --output reports/benchmarks/speculative-decoding/disassembly.txt
.venv/bin/python py/hardware_probe.py run -- \
  gdb -nx -q -batch -x scripts/trace_batch.gdb build/release/tiger_gguf_tests

run -m pytest -q tests/real/test_batch_real.py
run -m pytest -q 'tests/real/test_inference_real.py::test_real_inference_replay[draft]'
run -m pytest -q 'tests/real/test_inference_real.py::test_real_inference_replay[target]'
run -m pytest -q tests/real/test_inference_real.py::test_official_incremental_utf8_and_chat_boundaries
run -m pytest -q tests/real/test_model_weights.py
run -m pytest -q tests/real/test_speculative_real.py

# The four comparisons were executed sequentially in separate processes.
for pair in 'draft avx2' 'target avx512' 'draft avx512' 'target avx2'; do
  read -r model kernel <<< "$pair"
  run py/validate_speculative.py --model "$model" --kernel "$kernel" --k 4 \
    --output "reports/benchmarks/speculative-decoding/${model}-canonical-${kernel}.json"
done

run py/benchmark_speculative.py --prompt arithmetic --limit 4 --k 2 --modes serial eager \
  --output reports/benchmarks/speculative-decoding/avx2-arithmetic-eager.json
run py/benchmark_speculative.py --prompt code --raw --limit 4 --k 2 \
  --modes serial eager delayed adaptive lookup strict --output reports/benchmarks/speculative-decoding/avx2-code-k2.json
run py/benchmark_speculative.py --prompt code --raw --limit 5 --k 4 --kernel avx512 \
  --modes serial eager delayed --output reports/benchmarks/speculative-decoding/avx512-code-k4.json
run py/benchmark_speculative.py --prompt repeat --raw --limit 9 --k 4 \
  --modes serial adaptive lookup --output reports/benchmarks/speculative-decoding/avx2-repeat-adaptive.json
run py/benchmark_speculative.py --prompt code --raw --limit 4 --k 2 --temperature 0.8 \
  --modes serial delayed --output reports/benchmarks/speculative-decoding/avx2-code-temperature.json
unshare -Urn .venv-reference/bin/python py/hardware_probe.py run -- \
  .venv-reference/bin/python py/generate.py --model target --draft-model draft --decode-mode speculative \
  --schedule delayed --verify batched --spec-k 2 --kernel avx2 \
  --prompt 'What is 2 + 2? Answer with only the number.' --max-new-tokens 3 \
  --metrics-json reports/generation/speculative-decoding/offline-arithmetic.json
```

The order-alternated AVX2 pair and the reversed AVX-512 pair used these
commands and separate processes.

```bash
run py/benchmark_speculative.py --prompt code --raw --limit 4 --k 2 \
  --modes serial delayed --repeats 3 --output reports/benchmarks/speculative-decoding/avx2-code-k2-pairs.json
run py/benchmark_speculative.py --prompt code --raw --limit 4 --k 2 --kernel avx512 \
  --modes delayed serial --output reports/benchmarks/speculative-decoding/avx512-code-k2-pair.json
```

## Acceptance and next phase

- [x] Both pinned models ran in the native greedy and stochastic speculative engine.
- [x] Serial and batched projections, traces, full logits, FP16 cache and continuation matched in the tested scope.
- [x] All completed matched greedy runs agreed exactly, including strict verification and partial rejection cases.
- [x] Correction, bonus, EOG, budget, cancellation and terminal cleanup passed.
- [x] Native categorical and sampling edge cases passed.
- [x] The adaptive policy probed and fell back safely. Lookup used verified history.
- [x] Paired residency remained below the strict ceiling with thermal safeguards active.
- [x] Accepted regressions, Release, sanitizer, native-only and real integration passed.
- [x] Offline dual-model generation and SIMD instruction execution were verified.
- [x] Benchmarks and limitations are recorded. General end-to-end acceleration remains unestablished.

Paged kv and prefill should retain target-only as the default and use the same
frontier and bitwise tests during KV representation work. Measure
the cache-allocation and rollback costs separately from decoder
latency. Use longer, matched runs only when host load and sustained
temperature leave enough margin to estimate an end-to-end speedup.
