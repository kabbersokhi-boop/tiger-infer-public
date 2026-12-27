# Batched verification and transactional cache

The native batched verifier passed on both official Qwen2.5 files.
K=4 reduced short-prefix evaluation time with both SIMD policies,
and two 1024-token sessions held pending batches below the strict
resident ceiling. The full speculation cost model remains hypothetical.

Single-token baseline `479c6ac30896ff6c83d72bdfee0c2f68087db648`.

## Implementation and contract

The native verifier runs Qwen2 layer by layer over one to eight candidate
inputs. Each projection reads quantized row blocks and shares decoded
vectors across token accumulators. AVX2 uses up to four accumulators
per row tile and AVX-512 up to eight. An eight-token AVX2 product has
two packed traversals. The one-token route uses the accepted GEMV
reduction. Scalar FP64 is independently selectable, and F32 matrices
use scalar traversal. OpenMP partitions rows across four verified
physical cores. Production execution uses the existing C++ runtime
and nanobind without an inference framework.

The verifier stages FP16 K/V inside the existing context, applies
absolute-position RoPE and scores only the visible prefix. Each row's
logits predict the position following its candidate input. An opaque
stage handle supports exact prefix commits. Commit zero and rollback
retain the previous logits. Pending transactions block competing
writes. Validation failures, exceptions and cancellation discard
tentative cache state. Staging publishes the caller's logits only
after successful computation and keeps private copies for commit.
The tested serial and batched routes never run simultaneously.

[Batched verification](../docs/BATCHED_INFERENCE.md) ·
[Design and API](../docs/BATCHED_INFERENCE.md)

## Methodology

The fresh single-token baseline evaluated every output head on the accepted
commit using the finalized thermal guard. batched verification serial and batched
runs use the same model hash, input IDs, precision, workers, ISA policy,
context capacity and prefix contents. The harness prepares the prefix
outside the timed interval and alternates serial/batch order between
repetitions. Short and medium context cases use four and 24 prefix
tokens. Isolated kernel cases use the leading 4,096 rows, or fewer
where the matrix is smaller, of a real feed-forward projection and
the real output head. Full Transformer cases evaluate every output row
for every token.

Wall latency includes guard delays. The second latency metric excludes
measured cooldown and pacing, while retaining dispatch, scheduling
and other noncooldown overhead. Pure attention, FFN and output time
are in the raw metrics. Logical estimated packed traffic counts one
weight traversal per token tile. It is separate from hardware
bandwidth and cache behavior. The model files were reused with unknown
page-cache residency. The single-token baseline pause, resume and abort thresholds
and pacing are unchanged. The harness waits for cooldown before
starting the next sustained workload and retains aborted records.

The independent quantized reference uses pinned GGUF decoding and
bounded FP64 NumPy dots with FP16 KV rounding. Tests measure every
assigned logit at each of eight staged positions for both SIMD policies,
compare native serial independently, and inspect the first, middle
and final layer traces. Near ties are handled with the documented
margin rule. The original kernel baseline matrix bound and single-token baseline forward
bounds apply.

## Build and regression gates

| Gate | Result |
| --- | --- |
| The native batched verifier passed on both official Qwen2.5 files.
K=4 reduced short-prefix evaluation time with both SIMD policies,
and two 1024-token sessions held pending batches below the strict
resident ceiling. The full speculation cost model remains hypothetical.

Single-token baseline | 13 native and 132 Python tests in Release and ASan/UBSan, plus 5 real tests |
| batched verification Release | 15 native and 172 Python tests |
| batched verification ASan/UBSan | 15 native and 172 Python tests |
| batched verification native-only | 15 native tests |
| Real-model integration | 7 tests on the two pinned files |

The test suite covers all K from one through eight, three packed
formats and F32, independent signed/negative/zero/extreme decoding,
guard pages, overflow fallback, invalid shapes and aliasing. It also
checks every accepted count, all logit index cases, committed output
ownership, future-token isolation, context exhaustion, stale handles,
cancellation, mutually exclusive writers and a numerical failure
after all batch KV positions were staged. Native ASan leak detection
was enabled. Python leak attribution was disabled for the host
interpreter.

## Reproduction commands

```bash
TIGER_HARDWARE_REPORTS=build/batched-verification/hardware scripts/verify.sh
cmake -S . -B build/native -G Ninja -DCMAKE_BUILD_TYPE=Release -DTIGER_PYTHON=OFF
cmake --build build/native --parallel 2
.venv/bin/python py/hardware_probe.py run --check build/native/tiger_isa_check -- \
  ctest --test-dir build/native --output-on-failure
export PYTHONPATH=py:build/release
run() { .venv-reference/bin/python py/hardware_probe.py run -- .venv-reference/bin/python "$@"; }
run -m pytest -q tests/real
# The baseline commands used the accepted single-token baseline binary.
run py/benchmark_batch.py --mode baseline --model draft
run py/benchmark_batch.py --mode baseline --model target
for model in draft target; do
  run py/validate_batch.py --model "$model"
done
run py/benchmark_batch.py --mode paired
for model in draft target; do
  run py/benchmark_batch.py --mode compare --model "$model" --prefix 4 --tag short
  run py/benchmark_batch.py --mode kernels --model "$model"
  run py/benchmark_batch.py --mode compare --model "$model" --prefix 24 --batch 4 --tag medium
done
unshare -Urn .venv-reference/bin/python py/hardware_probe.py run -- \
  .venv-reference/bin/python py/generate.py --model draft \
  --prompt "What is 2 + 2? Answer with only the number." --max-new-tokens 6 \
  --metrics-json reports/benchmarks/batched-verification/offline-cli.json
python scripts/batch_isa_evidence.py
.venv/bin/python py/hardware_probe.py run -- \
  gdb -nx -q -batch -x scripts/trace_batch.gdb build/release/tiger_gguf_tests
.venv/bin/python py/hardware_probe.py run -- \
  gdb -nx -q -batch -x scripts/trace_simd.gdb build/release/tiger_native_tests
python py/batch_feasibility.py
run py/benchmark_batch.py --mode compare --model draft --prefix 64 --batch 4 \
  --policy avx2 --repeats 1 --tag long
```

## Real-model correctness

The four-prefix-token benchmark is separate from the independent
three-prefix-token numerical fixture. The numerical prefix was
`[9707, 220, 99489]` and the staged candidate IDs were
`[11, 17, 3837, 6313, 151645, 198, 108386, 0]`.

| Model and policy | Max batch vs serial logit error | Max batch vs reference logit error | Worst batch vs reference relative L2 | Minimum top-10 overlap | Top-1 agreement vs reference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Draft AVX2 | 0.01130 | 0.01113 | 0.000695 | 10/10 | 8/8 |
| Draft AVX-512 | 0.01295 | 0.004972 | 0.000353 | 10/10 | 8/8 |
| Target AVX2 | 0.004090 | 0.002983 | 0.000226 | 10/10 | 8/8 |
| Target AVX-512 | 0.004725 | 0.004143 | 0.000274 | 10/10 | 8/8 |

Draft and target minimum independent reference margins were 0.24993
and 0.37700. Worst batch cosine against reference was 0.999999777
for the draft and 0.999999967 for the target. Worst traced layer
relative L2 was 0.000962 draft and 0.001037 target. Native K=1
matched serial logits bit-for-bit for both models and policies.
Changing the eighth input left the previous seven rows bit-for-bit
unchanged. Same-policy replay of a staged batch was exact. Committed
logits were exact copies of the selected row. Subsequent one-token
continuations after partial acceptance matched fresh serial sessions
within the declared numerical bounds. The measured worst continuation
absolute errors were 0.009135 draft and 0.005556 target.

[Draft numeric evidence](benchmarks/batched-verification/draft-numeric.json) ·
[Target numeric evidence](benchmarks/batched-verification/target-numeric.json)

## Paired memory and cache admission

Both pinned models, the official tokenizer, and two independent
1024-position sessions were live while each model staged eight tokens
sequentially. Both held their pending transactions at the same sampled
instant. Peak process RSS was **1,695,784,960 bytes**, strictly below
2,000,000,000. Anonymous RSS was 176,119,808 bytes and file-backed
RSS was 1,519,665,152 bytes. Model mappings accounted for 428,732,416
draft and 1,065,836,544 target resident bytes at their observations.
VmSwap was zero. Host swap counters moved by two pages in and zero
pages out.

| Allocation | Draft bytes | Target bytes |
| --- | ---: | ---: |
| Existing KV cache | 12,582,912 | 29,360,128 |
| Existing RoPE tables | 262,144 | 524,288 |
| Existing single-token arena | 1,300,480 | 1,366,016 |
| New batch activation arena | 618,496 | 1,122,304 |
| New staged logit arena | 4,861,952 | 4,861,952 |
| New optional diagnostic trace arena | 1,343,488 | 2,392,064 |
| New batch arena total | 6,823,936 | 8,376,320 |
| Staged K/V subset at K=8 | 98,304 | 229,376 |
| Separate caller logits | 4,861,952 | 4,861,952 |

The paired sample reached 84 °C in the draft session and 83 °C in the
target session. Page faults, host available memory, tokenizer overhead,
session reservations and process high-water samples are in the raw
record. [Paired residency](benchmarks/batched-verification/paired.json)

## End-to-end performance

Times below are milliseconds. Each row contains three paired samples.
Speedup is the median of individual serial/batch ratios, so it need not
equal the quotient of the separately reported medians. K=1 uses the
established math plus staging and publication. The four-token batches
improved cooldown-excluded performance on all measured model/ISA pairs.

| Model | ISA | K | Serial wall | Batch wall | Serial ex. cooldown | Batch ex. cooldown | Batch ex. cooldown / token | Wall speedup | Ex. cooldown speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Draft | AVX2 | 1 | 87.20 | 88.35 | 48.23 | 50.01 | 50.01 | 1.16× | 1.00× |
| Draft | AVX2 | 2 | 165.71 | 106.40 | 101.35 | 59.97 | 29.99 | 1.54× | 1.79× |
| Draft | AVX2 | 4 | 341.26 | 155.82 | 201.92 | 93.31 | 23.33 | 2.33× | 2.37× |
| Draft | AVX2 | 8 | 2199.67 | 359.26 | 480.56 | 177.23 | 22.15 | 6.81× | 2.64× |
| Draft | AVX512 | 1 | 116.71 | 94.15 | 64.07 | 57.84 | 57.84 | 1.32× | 1.11× |
| Draft | AVX512 | 2 | 172.75 | 103.86 | 112.67 | 72.57 | 36.29 | 1.60× | 1.61× |
| Draft | AVX512 | 4 | 381.91 | 192.89 | 229.24 | 100.12 | 25.03 | 2.00× | 2.39× |
| Draft | AVX512 | 8 | 706.34 | 319.99 | 468.06 | 184.78 | 23.10 | 2.76× | 2.71× |
| Target | AVX2 | 1 | 232.80 | 238.22 | 162.69 | 160.76 | 160.76 | 1.01× | 1.01× |
| Target | AVX2 | 2 | 494.86 | 666.82 | 299.21 | 214.72 | 107.36 | 1.26× | 1.39× |
| Target | AVX2 | 4 | 929.11 | 495.40 | 688.37 | 319.23 | 79.81 | 1.90× | 2.10× |
| Target | AVX2 | 8 | 4292.18 | 1543.11 | 1341.73 | 636.52 | 79.56 | 3.33× | 2.11× |
| Target | AVX512 | 1 | 244.14 | 223.96 | 161.31 | 165.56 | 165.56 | 1.13× | 0.86× |
| Target | AVX512 | 2 | 390.94 | 1310.32 | 296.11 | 234.66 | 117.33 | 0.38× | 1.30× |
| Target | AVX512 | 4 | 881.23 | 874.45 | 609.29 | 299.43 | 74.86 | 1.25× | 2.04× |
| Target | AVX512 | 8 | 1836.71 | 3210.11 | 1230.23 | 544.15 | 68.02 | 0.79× | 2.26× |

[Draft short prefix](benchmarks/batched-verification/draft-compare-short.json) ·
[Target short prefix](benchmarks/batched-verification/target-compare-short.json)

At K=4 the FFN remains the largest measured stage on the target.
AVX2's median target output-head time fell from 66.48 ms to 22.90
ms, and FFN time from 282.29 ms to 227.68 ms. On AVX-512 the
target head fell from 69.29 ms to 22.97 ms. Target AVX-512 K=2
and K=8 lost in guarded wall time, despite gains without cooldown.
Cooldown and pacing are part of the measured laptop result.

The fresh single-token baseline K=1 cooldown-excluded medians were 58.37/48.50 ms
(draft AVX2/AVX-512) and 109.24/117.08 ms (target AVX2/AVX-512).
Batched verification K=1 stage medians were 50.02/57.84 and 160.76/165.56 ms.
Batched verification's serial controls in the same runs were 48.23/64.07 and
162.70/161.31 ms. The paired K=1 cooldown-excluded ratios were
1.00× and 1.11× draft, 1.01× and 0.86× target. The slower target
AVX-512 K=1 result is retained. The old-versus-new measurements
also vary for the unchanged serial route, so the cross-run delta
cannot be isolated to the staging copy or cache state.
[Draft baseline](benchmarks/batched-verification/draft-baseline.json) ·
[Target baseline](benchmarks/batched-verification/target-baseline.json)

At the 24-token prefix, K=4 paired speedups were:

| Model | ISA | Wall speedup | Ex. cooldown speedup |
| --- | --- | ---: | ---: |
| Draft | AVX2 | 7.22× | 1.91× |
| Draft | AVX512 | 1.86× | 1.91× |
| Target | AVX2 | 0.86× | 1.88× |
| Target | AVX512 | 2.66× | 2.25× |

[Draft medium prefix](benchmarks/batched-verification/draft-compare-medium.json) ·
[Target medium prefix](benchmarks/batched-verification/target-compare-medium.json)

## Isolated kernels and assembly

At K=4 the isolated row-block measurements were:

| Model | Matrix type | AVX2 serial / batch ms | AVX-512 serial / batch ms |
| --- | --- | ---: | ---: |
| Draft | Q4_0 | 0.696 / 0.456 | 1.017 / 0.550 |
| Draft | Q8_0 | 0.931 / 0.480 | 0.648 / 0.684 |
| Target | Q4_0 | 1.171 / 0.456 | 1.277 / 0.404 |
| Target | Q6_K | 1.604 / 0.575 | 1.423 / 0.734 |

[Draft kernels](benchmarks/batched-verification/draft-kernels.json) ·
[Target kernels](benchmarks/batched-verification/target-kernels.json) ·
[Release disassembly](benchmarks/batched-verification/disassembly.txt)

The emitted AVX2 Q4_0 K=4 loop uses one decoded YMM weight in four
FMAs addressed at different token strides. The emitted AVX-512
K=8 loop uses the same decoded ZMM register for eight FMAs.
Inspection found compiler-generated vector stack traffic, including
Q6_K mask reloads in the narrow path and accumulator initialization
and extraction. There is no dense decoded row or matrix storage.
The four-token AVX2 tile limits register pressure and reduces logical
packed traversals from four to one. AVX-512 retains single-traversal
reuse across eight tokens. K=8 AVX2 uses two passes that can benefit
from private-cache residency. These counts are logical and are
reported separately from elapsed time.

### Longer prefix, temperature and acceptance

The 64-token draft prefix used a single AVX2 K=4 pair as a bounded
extension. It measured 1.75× wall speedup and 1.75× after excluding
cooldown. The 64-token target attempt was skipped before execution.
The preceding target short benchmark recorded a package peak of 99 °C,
and the longer-prefix gate requires margin below 98 °C in both prior
target workloads. The mandatory short and medium runs completed with
three pairs per case. K=4 passed the short wall and cooldown-excluded
performance objectives on both models and policies. The target
medium AVX2 median wall ratio was 0.86× despite its noncooldown gain.

The native benchmark guard recorded up to 99 °C in the short target
run. The independent target reference recorded up to 99.05 °C.
A separate sysfs observation during reference setup showed 100 °C.
The workload samples are bounded observations. They do not establish
an upper bound between checks. The single-token baseline thresholds and pacing
remain in effect. The draft and target short runs saw host swap
deltas of 87/0 and 222/0 pages in/out. The target medium run saw 34/1.
The successfully completed runs observed zero process swap.
[Draft long prefix](benchmarks/batched-verification/draft-compare-long.json) ·
[Gate log](benchmarks/batched-verification/verification.txt)

## Hypothetical speculative break-even

For conditional acceptance probability `p` at each candidate,
expected emitted tokens are `1 + p + … + p^K`, including one
correction or bonus token. Break-even requires more than
`(K*D + V(K) + reconciliation) / T` emitted tokens per round.
The lower bound assumes the extra token processing is amortized.
The charged scenario pays one additional target step and one draft
step to process that token. The hypothetical ratios below are target
time saved divided by modeled round cost. A value above one is
required. The reference and benchmark did not execute an accept/reject
or reconciliation loop.

| Fresh baseline, K=4 | D / T / V milliseconds | Break-even emitted, amortized / charged | Charged at p=0.50 / 0.75 / 0.90 / 0.95 |
| --- | ---: | ---: | ---: |
| AVX2, ex. cooldown | 58.37 / 109.24 / 319.23 | 5.06 / 6.59 | 0.29 / 0.46 / 0.62 / 0.69 |
| AVX-512, ex. cooldown | 48.50 / 117.08 / 299.43 | 4.21 / 5.63 | 0.34 / 0.54 / 0.73 / 0.80 |
| AVX2, guarded wall | 58.37 / 117.32 / 495.40 | 6.21 / 7.71 | 0.25 / 0.40 / 0.53 / 0.59 |
| AVX-512, guarded wall | 48.50 / 124.47 / 874.45 | 8.58 / 9.97 | 0.19 / 0.31 / 0.41 / 0.45 |

A K=4 round can emit at most five tokens. With the fresh single-token
baselines and the fully charged correction, neither policy breaks
even if every candidate is accepted. Using the K=1 controls
from the later paired measurements changes the charged noncooldown
threshold to 4.44 AVX2 and 4.84 AVX-512, while the guarded thresholds
remain 5.00 and 6.97, respectively. This sensitivity shows why future
decisions should measure the complete loop at a matched thermal
operating point.
[Hypothetical calculations and K=1/2/4/8 scenarios](benchmarks/batched-verification/speculation-estimate.json)

## Evidence and remaining limits

GDB single-stepped YMM and ZMM FMAs for all three batch-four
quantization formats. The single-token baseline Q4_0 trace remains valid.
The offline CLI returned `4` under `unshare -Urn`.
[Execution trace](benchmarks/batched-verification/isa-execution.txt) ·
[Offline record](benchmarks/batched-verification/offline-cli.json)

The failure fixtures exposed the risk of mixing pending and
committed frontiers. A valid model with an overflowing F32 head
forces an exception after KV staging, which verifies that
rollback restores the original frontier and output buffer.
The layout audit also distinguishes actual accumulator stack
traffic from dense dequantization. Timing investigation isolated
remaining FFN costs and demonstrated a target wall regression at
some higher batch sizes when cooldown dominated. Neither outcome
was removed from the reported results.

Speculative decoding should use K=4 as a bounded starting policy. Validate
margin-sensitive paths serially, measure the real correction or
bonus-token cost, and repeat the joined draft/target benchmark
with matched thermal conditions before choosing a production
policy. Batched verification provides the transaction primitive and the
batched forward evidence.

## Acceptance and publication

- [x] Native decoded-weight reuse across activations for Q4_0, Q8_0 and Q6_K on both ISAs.
- [x] Complete layer-major causal forward and full logits, checked against serial and independent references on both official models.
- [x] Prefix commits, rollback, correct committed-logit indexing, failure and cancellation isolation, dtype checks and stale-handle rejection.
- [x] Release, ASan/UBSan with native leaks enabled, native-only, both real-model suites and offline CLI.
- [x] Existing historical evidence retained and two concurrent 1024-token session allocations kept below the RSS ceiling.
- [x] K=4 short-prefix acceleration measured against equal full-output serial operations. Wall regressions and the optional long-target skip are disclosed separately.
- [x] Hypothetical performance model and reproducible raw evidence saved.
