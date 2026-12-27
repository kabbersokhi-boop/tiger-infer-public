# v0.1.0-alpha validation

Successful hosted checks on Ubuntu 24.04 used checkout
`2b5a6d699ceccc60f3503b389407f5423ae6d0ba` and Python 3.14.
The subsequent change adds this evidence summary and documents its provenance.
This table records the reference verification of the reviewed code.

| Check | Release | ASan/UBSan |
| --- | --- | --- |
| C++20 compile and Python extension | Passed | Passed |
| Model-free native subset | 10 passed | 10 passed |
| Python subset, including six bootstrap tests | 77 passed | 77 passed |
| Isolated evaluator tests | 4 skipped because sandbox namespaces were unavailable | 4 skipped for the same reason |
| Service cases requiring four physical cores | 3 deselected | 3 deselected |
| Scalar Q4_0 smoke | Passed | Passed |
| Baseline CPU emulation and unavailable SIMD rejection | Passed | Covered by Release |

The generic runners lacked the required four-core placement. The
full Tiger Lake suite, fresh real-model workloads, and a fresh browser run
were outside this verification. The archived screenshot is from the
[HTTP workbench study](HTTP_WORKBENCH.md). No new latency or throughput
measurements were collected.

Hosted link checks and shell syntax checks passed. Python and JSON parsing
and README rendering were checked separately. Direct dependencies were
resolved and installed in each hosted job.
