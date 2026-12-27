# Independent Qwen2 forward-pass validation

Both official Qwen2.5 models now generate through TigerInfer's native
C++20 forward pass. Independent validation passed for complete valid
logits and selected intermediates. The paired 1024-token session
measurement peaked at 1.682 GB RSS, with zero process swap. The thermal
guard stopped several long attempts, and shorter guarded runs supplied
the required evidence.

Baseline `4ee9329468391556a9041d728b073be38c5caffe`.

## Implementation

The static C++20 core now runs Qwen2.5 autoregressive forward and native
greedy selection from the two GGUF validation official GGUF artifacts. The model
holds validated tensor views. A session holds fixed FP32 workspaces,
precomputed RoPE and contiguous FP16 keys and values. Calls may prefill
with repeated single-token work, scoring only the last token. The full
vocabulary projection uses the explicit Q8_0 or Q6_K head already in each
GGUF. SIMD paths unpack weights in registers and reduce FP32 accumulators.
Caller-owned logit arrays are filled only after native commit.

Q/K projections include distinct biases and rotate split halves inside
each head. GQA uses a quotient to index the original KV heads. The softmax
subtracts the maximum causal score. Residuals flank attention and the
SwiGLU FFN. The runtime masks unused vocabulary slots. The CLI verifies
the mask against the pinned official tokenizer and uses both pinned
end-of-generation IDs, 151645 and 151643. It performs no network calls
during generation.

The ownership and operation diagram is in [ARCHITECTURE.md](../docs/ARCHITECTURE.md).
The [Forward-pass validation](../docs/ARCHITECTURE.md) fixes the numerical
criteria and scope. [Model budget](../docs/MODEL_MEMORY_BUDGET.md) ·
[Tokenizer contract](../docs/TOKENIZER_CONTRACT.md)

## Method

The independent `gguf==0.19.0` and NumPy reference uses bounded row
chunks and FP64 matrix products against the identical quantized files.
It independently recomputes a causal prefix, comparing full valid
vocabulary logits and intermediate tensors at multiple positions.
The FP16 cache comparison rounds rotated keys and unrotated values
before attention. The draft pilot compared FP16 with FP32 in a full
shorter forward. The bounded reference path also measures the attention
difference for representative layers directly from their real Q/K/V. Native replay and truncation require exact equality.
Standalone head validation uses seeded activations and the kernel baseline
componentwise error bound. single-token baseline compares topline latency with native
temperature and cooldown checks active.

The thermal monitor samples at attention, FFN, output and bounded integrity
scan boundaries. The initial policy paused at 90 °C and resumed below
78 °C. After two target workloads hit the critical limit, the shipped
threshold was lowered to 86 °C with resume below 76 °C. Trip-derived
thresholds can lower both further. The guard aborts on 100 °C or a
lower applicable critical limit. After the colder threshold repeatedly
triggered cooldowns on the target, a bounded pacing delay was added in
the six degrees below the pause point and charged to cooldown. Missing telemetry and unsafe
memory pressure abort sustained work. Linux temperatures are sampled and
do not resolve unobserved in-kernel peaks. Native timing fields report
measured stage time. Excluding cooldown from wall time retains guard,
Python dispatch and scheduling overhead.

## Reproduction

Install the GGUF validation pinned development environment and prepare the pinned
model and tokenizer files. The following commands run from the repository root.

```bash
TIGER_HARDWARE_REPORTS=build/transformer-inference/hardware scripts/verify.sh
cmake -S . -B build/native -G Ninja -DCMAKE_BUILD_TYPE=Release -DTIGER_PYTHON=OFF
cmake --build build/native --parallel 2
.venv/bin/python py/hardware_probe.py run --check build/native/tiger_isa_check -- \
    ctest --test-dir build/native --output-on-failure
python scripts/isa_evidence.py --heads --output reports/benchmarks/transformer-inference/row-disassembly.txt
TIGER_TRACE_HEADS=1 .venv/bin/python py/hardware_probe.py run -- \
    gdb -nx -q -batch -x scripts/trace_simd.gdb build/release/tiger_gguf_tests
export PYTHONPATH=build/release:py
run() { .venv-reference/bin/python py/hardware_probe.py run -- .venv-reference/bin/python "$@"; }
run -m pytest -q tests/real
.venv-reference/bin/python py/fetch_generation_config.py
for model in draft target; do
  run py/check_qwen_layout.py --model "$model"
  run py/validate_inference.py --model "$model"
  run py/benchmark_inference.py --model "$model" --mode head
  run py/benchmark_inference.py --model "$model" --mode benchmark
  run py/benchmark_inference.py --model "$model" --mode suite
done
run py/benchmark_inference.py --model target --mode suite --short
for example in python json arithmetic multilingual multi_turn; do
  run py/benchmark_inference.py --model target --mode suite --short --example "$example"
done
run py/benchmark_inference.py --model draft --mode benchmark --short
run py/benchmark_inference.py --model target --mode benchmark --short
run py/benchmark_inference.py --mode paired
unshare -Urn .venv-reference/bin/python py/hardware_probe.py run -- \
    .venv-reference/bin/python py/generate.py --model draft \
    --prompt "What is 2 + 2? Answer with only the number." --max-new-tokens 6 \
    --metrics-json reports/generation/transformer-inference/offline-cli-final.json
```

The F32 and quantized baseline paths remain covered by the kernel baseline and
Gguf validation tests. Python sanitizer runs exclude interpreter-wide leak
attribution. The native sanitizer suite enables leak detection.

## Build and regression evidence

| Gate | Result |
| --- | --- |
| GGUF validation baseline | 10 native and 119 Python in both Release and ASan/UBSan, plus 2 real-model tests |
| single-token baseline Release | 13 native and 132 Python |
| single-token baseline ASan/UBSan | 13 native and 132 Python |
| Native-only Release | 13 native |
| Separate real-model integration | 5 tests, including reset, decode replay and incremental UTF-8 |
| ISA evidence | YMM and ZMM FMA single-stepped for Q4_0, Q8_0 and Q6_K |
| Offline CLI | Fresh network namespace, actual output `4` |

[Verification output](benchmarks/transformer-inference/verification.txt) ·
[Disassembly](benchmarks/transformer-inference/row-disassembly.txt) ·
[GDB execution evidence](benchmarks/transformer-inference/isa-execution.txt) ·
[Offline sample and IDs](generation/transformer-inference/offline-cli-final.json)

## Full output-head SIMD

Every head ran all 151,936 rows against independent FP64 dots with
the same seed, activations and dimensions for its three paths. Both SIMD
paths used four pinned cores and equivalent 16,384-row guard tiles.
Scalar uses the one-thread FP64 oracle in smaller guard tiles.
Reported times sum kernel time and exclude cooldown. SIMD medians use
three samples per policy from interleaved runs.

| Head | Scalar ms | AVX2 median ms | AVX-512 median ms | Max absolute error | Max fraction of allowed GEMV error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Draft Q8_0, 151,936 × 896 | 198.65 | 14.73 | 20.10 | 1.96e-7 | 0.002933 |
| Target Q6_K, 151,936 × 1536 | 907.18 | 15.28 | 18.69 | 4.58e-7 | 0.002606 |

Both full-head comparisons favored AVX2. The automatic policy uses AVX2
for the body and output head. Explicit policies remain available. These
per-head medians reflect shared-host conditions and should be read with
the samples and cooldown observations. [Draft head](benchmarks/transformer-inference/draft-head.json) ·
[Target head](benchmarks/transformer-inference/target-head.json)

## Failure and recovery evidence

- The aliasing test originally read uninitialized input before rejecting
  shared buffers. Session validation now rejects the overlap before
  inspecting IDs. Shape, capacity and read-only checks remain active.
- A pilot reference process failed memory admission. The target retry
  recorded 19,423,232 bytes of process swap and stopped. The reference
  now obtains structural descriptors from the pinned GGUF reader in a
  short-lived process, then independently maps only the tensor storage
  needed for bounded decoded rows. Native and reference full mappings
  are released between stages. A redundant second target prefix pass
  reached its cooldown budget, so the bounded retry uses the independent
  complete causal reference for all three positions in one pass.
- The longer target throughput run and the initial target response suite
  stopped when the native guard observed 100 °C. Their raw artifacts
  retain completed work, earlier cooldowns and aborted stages. Later
  attempts use shorter workloads and tighter pause thresholds. System swap
  counters are host-wide and do not attribute page-outs to TigerInfer.
  The process guard stops on any observed process swap or unsafe host
  pressure.
- The incremental Python UTF-8 test initially compared decoded text with
  a decomposed input literal. Qwen's pinned tokenizer normalizes it to NFC.
  The corrected test checks the official normalization and exact equality
  between incremental and batch decode, including split emoji bytes.
- The baseline and final build runs leave the accepted historical
  evidence intact. single-token baseline test and benchmark artifacts are separate.

[Target swap abort](benchmarks/transformer-inference/target-numeric-swap-abort.json) ·
[Target cooldown abort](benchmarks/transformer-inference/target-numeric-cooldown-abort.json) ·
[Long throughput attempt](benchmarks/transformer-inference/target-benchmark.json) ·
[Long generation attempt](generation/transformer-inference/target-suite.json)

## Independent forward validation

The fixed input token IDs were `[9707, 220, 99489]` for both models.
The reference compared all 151,665 assigned logits at positions 0, 1 and 2
and inspected normalization, rotated Q and K, V, attention, both residuals,
SwiGLU and the final hidden state. Representative layer indices were
0/12/23 for the draft and 0/14/27 for the target. All compared intermediate
vectors and logits met the fixed bounds. The native incremental sequence,
prefill with intermediate heads skipped, and native truncation/replay
agreed exactly for the compared final prefix.

| Validation | Draft | Target |
| --- | ---: | ---: |
| Largest absolute logit error | 0.002759 | 0.0007157 |
| Largest relative L2 logit error | 0.0001769 | 0.00006031 |
| Lowest cosine similarity for logits | 0.9999999846 | 0.9999999983 |
| Top-10 intersection at each position | 10/10 | 10/10 |
| Top-1 agreement | 3/3 | 3/3 |
| Smallest reference top-1 margin | 0.06126 | 0.15668 |
| Worst intermediate relative L2 | 0.0002870 | 0.0002015 |

The draft FP16-versus-FP32 reference on the shorter prefix had relative L2
logit error 0.003657 and maximum logit error 0.05577. The target's isolated
attention comparison across the three traced layers gave at most 0.002596
relative L2 and 0.01620 absolute error. These are cache precision
comparisons rather than native-versus-reference errors.
[Draft numerical evidence](benchmarks/transformer-inference/draft-numeric.json) ·
[Target numerical evidence](benchmarks/transformer-inference/target-numeric.json)

### Q/K channel order

Bounded HTTP range reads obtained the first Q and K head from each
official pinned BF16 checkpoint. In the mapped GGUF, all 64 draft and
128 target channels per tested head matched their original source channel
as the nearest cosine match. Their biases matched exactly. Original
versus adjacent-interleaved cosine was 0.904 versus -0.039 for draft Q,
0.925 versus -0.015 for draft K, 0.987 versus 0.009 for target Q, and
0.989 versus 0.010 for target K. The ordering evidence concerns channel
identity across representations. The strict forward validation above
compares identical quantized weights.
[Draft layout](benchmarks/transformer-inference/draft-layout.json) ·
[Target layout](benchmarks/transformer-inference/target-layout.json)

## End-to-end timings

The completed short recovery benchmark used nine fixed prompt IDs and
six selected output tokens per run. AVX2 and AVX-512 produced identical
IDs within each model. Each cell is the median of three independent
runs per policy. First-token latency starts after model construction and
includes prefill. Decode counts only subsequent forward steps. Longer
36-token measurements remain available separately. The target long run
aborted on temperature after completing two runs per policy.

| Model and policy | Prefill wall / ex. cooldown, tok/s | TTFT wall, s | Decode wall / ex. cooldown, tok/s | Decode median / p95, ms | Head median, ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Draft AVX2 | 3.49 / 29.97 | 2.58 | 4.96 / 20.33 | 303 / 315 | 9.66 |
| Draft AVX-512 | 3.16 / 28.09 | 2.85 | 8.98 / 16.93 | 56 / 268 | 12.13 |
| Target AVX2 | 0.60 / 5.99 | 14.90 | 0.62 / 6.03 | 1453 / 2649 | 19.29 |
| Target AVX-512 | 1.59 / 6.70 | 5.66 | 0.63 / 6.15 | 1338 / 2387 | 18.84 |

The completed short runs recorded model construction of 7.38 s for the
draft and 1.80 s for the target, with unknown page-cache state. The draft
load time includes native integrity-scan cooldown. Raw runs contain each
attention, FFN and output timing, cooldown interval sums, allocation
sizes, model loading guard samples, host swap deltas and worker placement.
The target's two SIMD decode rates are close after excluding cooldown.
The default policy is supported by the isolated full-head comparison,
with substantial wall-time variability under laptop cooling and host load.
[Draft short runs](benchmarks/transformer-inference/draft-benchmark-short.json) ·
[Target short runs](benchmarks/transformer-inference/target-benchmark-short.json) ·
[Draft long runs](benchmarks/transformer-inference/draft-benchmark.json) ·
[Target long attempt](benchmarks/transformer-inference/target-benchmark.json)

## Resource measurements

Both mapped models and both admitted 1024-token sessions were live while
one token was run through each sequentially. Linux sampled peak process
RSS at 1,681,555,456 bytes (1.566 GiB). At that snapshot anonymous RSS was
160,460,800 bytes and file-backed RSS was 1,521,094,656 bytes. Both file
mappings together accounted for 1,494,962,176 resident bytes including page
rounding. Baseline process RSS was 52,142,080 bytes. RSS after leaving
the paired allocation scope was 156,200,960 bytes, which includes Python
and allocator-retained memory. single-token baseline reserves no lookahead slots.
The page faults and process stats are recorded for each step.

| Session payload | Draft bytes | Target bytes |
| --- | ---: | ---: |
| FP16 KV for 1024 positions | 12,582,912 | 29,360,128 |
| FP32 RoPE | 262,144 | 524,288 |
| FP32 work arena | 1,300,480 | 1,366,016 |
| Included in arena, two logit vectors | 1,215,488 | 1,215,488 |
| Session reservation including overhead | 14,276,608 | 31,381,504 |
| Parser-owned upper bound | 85,248 | 97,536 |
| Model auxiliary reservation | 252,032 | 257,792 |

The paired process observed zero swap and host deltas of 7 pages in and
0 pages out. Each successful short throughput benchmark also observed
zero process swap at guard checks. The draft and target host swap-out
deltas in those short runs were 222,225 and 3,285 pages respectively.
Host available memory and per-process swap guard checks remained within
policy. These system counters include other processes and should be
considered when interpreting throughput and thermal differences. The
reference retry that did observe process swap was aborted.

The maximum observed package temperature was 100 °C in the aborted
target measurements. The max in the completed short benchmarks was
94 °C draft and 99 °C target. The paired run observed 90 °C in each
session. The final shipped pause threshold is 86 °C, added after these
initial pilots, with bounded pacing and the original 100 °C abort still in place.
Thermal peaks are sampled observations, and measurements of a future
paired runtime cannot assume residency or margin above 1024 tokens.
[Paired residency](benchmarks/transformer-inference/paired-residency.json) ·
[Paired pilot](benchmarks/transformer-inference/paired-pilot.json)

## Generated responses

Both models produced outputs for factual explanation, Python coding,
structured JSON, arithmetic, multilingual and multi-turn prompts.
The index preserves actual responses and generated token IDs and links
each response to its full run with prompt IDs. The draft answered the
gravity prompt with “Gravity is a natural force that attracts objects
with mass towards each other.” The target answered “Apples fall due to
gravity.” and returned “Luna.” in the short multi-turn chat. The target
JSON response contained `{"x": 1}` in a code fence.

The draft gave `35` for `17 + 28`, and the Japanese draft response
became repetitive. Both Python samples reached their token limits.
The target's longer Python pilot produced the beginning of
`def is_even(n):` before its cooldown budget stopped the run. The final
short coding prompt returned an incomplete explanation. The numerical
validation covers the fixed reference fixtures above. These samples
document decoding and the limits of greedy generation for these models.
[Generated responses and IDs](generation/transformer-inference/examples.json)

## Single-token baseline acceptance

- [x] Both pinned GGUF models execute full native Qwen2.5 forward and emit text.
- [x] Independent quantized references validate hidden states and every assigned logit at three positions for both models.
- [x] Complete Q8_0 and Q6_K heads pass scalar, AVX2 and AVX-512 checks, with real timing and ISA execution evidence.
- [x] Cache capacity, reset, skip-head prefill, truncation/replay, lifetime, concurrent mutation rejection and cancellation pass.
- [x] Input, output and sampling reject unassigned vocabulary positions.
- [x] Accepted baseline regressions, final Release and ASan/UBSan, native-only and separately selectable real integrations pass.
- [x] Offline terminal generation succeeds with networking unshared.
- [x] Both 1024-token capacities coexist under the strict resident ceiling, with sequential execution and resource evidence.
- [x] Thermal/resource aborts were retained. Safe reduced workloads supplied the required measurements and samples.
- [x] Reproduction commands, raw data and remaining limitations are recorded. kernel baseline and GGUF validation artifacts match the baseline.

## Known limits and batched verification decisions

The implemented context capacity is 1024 tokens and the validated serving
pattern is one native compute stream at a time. Current attention and KV
work scale with the visible prefix. The benchmark ran on an active laptop
and observed pronounced temperature, cache and background swap effects.
The measurements do not establish sustained decoding throughput.
