# Experimental Q4_0 activation quantization

TigerInfer's default keeps FP32 activations. The separate `int8_vnni`
policy approximates the activations only within eligible Q4_0 body
projections. Q8_0 and Q6_K output heads retain the selected FP32 ISA.
RMSNorm, RoPE, attention, residual arithmetic, KV precision, sampling
and model loading retain their existing contracts.

## Block arithmetic

For one block of 32 activations, let M be the maximum magnitude. If M is
nonzero, store s = M / 127 as binary64. Compute each code from
`abs(x) * 127 / M` in binary64, round ties away from zero, restore its
sign and clip to [-127, 127]. The product by 127 is exact in binary64
for finite binary32 input, including subnormals. A zero block gets unit
scale and zero codes. Both the initiating thread and the VNNI workers
require round-to-nearest with gradual underflow.

Let n[j] be the unsigned weight nibble, q[j] the signed activation
code and d the signed binary16 scale. The integer identity is

~~~text
sum((n[j] - 8) * q[j]) = sum(n[j] * q[j]) - 8 * sum(q[j]).
~~~

Low nibbles index 0–15. High nibbles index 16–31. The workspace
precomputes the right-side correction. The absolute limits are
60,960 for a 32-term unsigned-by-signed dot, 32,512 for the
correction and 32,512 for the corrected dot. Each VNNI lane
accumulates four products bounded by 7,620, and the dot is reduced
in 32-bit lanes. The two halves of a ZMM register carry independent
blocks, so the scales and correction never cross. The odd tail uses
a single YMM dot. Every weight load reads exactly 16 nibble bytes.
Each block contributes `(double(d) * s) * dot` in order. A
binary64 row sum is rounded once to binary32. Finite inputs may
produce signed infinity at the existing FP32 overflow boundary.

The dedicated translation unit uses non-saturating EVEX VPDPBUSD
with unsigned weights and signed activations. Dispatch checks
CPUID VNNI and OS AVX-512 state before entry. The independently
written scalar path multiplies signed weight integers directly.
[Intel instruction reference](https://intel.github.io/SDM/instruction/VPDPBUSD.html)

## Error criterion

For decoded weight w = d(n - 8) and reconstructed activation s q,
the real-arithmetic error is bounded per row by
`sum_b sum_j |w[b,j]| * s[b]/2`. Implemented scale and ratio
rounding add a conservative allowance of
`16 * epsilon64 * sum_b sum_j (|w[b,j]| * M[b])`. A zero block
has exact reconstruction; using unit scale in the test's bound
overestimates its contribution harmlessly. The scalar-input
FP64 oracle uses a separate summation allowance. For the
quantized reference, products and reductions can differ by a
binary64 rounding bound proportional to the sum of absolute
terms. Tests use `(columns + 4) * epsilon64` times original and
reconstructed absolute-product sums, plus half an FP32 spacing
at the rounded quantized comparison value. Exact integer fixtures
isolate ZMM halves and the YMM tail and require the scalar and VNNI
results to match. Random full matrix inputs require equal scalar
and VNNI binary32 bits independently of approximation error.

Across layers there is no fixed logit error guarantee. For a
captured prompt the acceptance invariants are finite assigned
logits and an unchanged vocabulary mask. Absolute error,
relative L2, cosine and top-ten overlap are diagnostic measurements.
A fixture's equal IDs cannot establish equal future token sequences.

## Workspace, scope and interface

A session owns a checked workspace sized to the larger of embedding
and intermediate widths. One block occupies 48 bytes on the verified
build. Q/K/V share the prepared attention-normalized input, and
gate/up share the prepared feed-forward input. Attention output and
feed-forward down prepare their own inputs. The mapped weights stay
packed. Work remains bounded by the existing shared compute slot
and attention/feed-forward boundaries, with guard checks between
tiles of a large experimental projection.

Use `Session(..., activation_policy="int8_vnni", prefill_policy="serial")`
or the equivalent target-only `Decoder`. The head ISA remains independently
selected by the existing options. Experimental sessions reject staged
verification and dual or lookup decoding. The prefix key includes
the activation policy alongside the model, ISA, namespace and canonical
arithmetic. Old FP32 prefixes retain their isolation.

`Int8Workspace(max_columns).gemv(packed, x, out, kernel="scalar" | "vnni")`
is a diagnostic API with separate native timing counters. Buffers are
native dtype, C-contiguous NumPy arrays, without silent conversion.
The output may not alias either input. Reuse the workspace sequentially.
Like the existing GEMV APIs, a failing row kernel can leave diagnostic
output partially written. Native sessions still publish only committed
logits and cache state. The workbench exposes the experimental option
only when hardware supports the path and displays actual VNNI projection
counts through native telemetry.

See the [INT8 activation study](../reports/INT8_ACTIVATIONS.md) for guarded timings,
real-model coverage and limitations.
