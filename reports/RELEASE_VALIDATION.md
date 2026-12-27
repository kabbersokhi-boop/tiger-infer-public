# v0.1.0-alpha validation

Hosted Ubuntu 24.04 Release and ASan/UBSan ran on source revision
`c012c6018a18664cc8bfb1f82b3d58adae2e05d0` with Python 3.14.
The verification record is a documentation-only follow-up. [CI run](https://github.com/kabbersokhi-boop/tiger-infer-public/actions/runs/52126728190)

| Check | Release | ASan/UBSan |
| --- | --- | --- |
| C++20 compile and Python extension | Passed | Passed |
| Model-free native subset | 10 passed | 10 passed |
| Python subset, including six bootstrap checks and recorded-evidence API integrity | 78 passed | 78 passed |
| Coding evaluator tests needing Bubblewrap namespaces | 4 skipped | 4 skipped |
| Service cases requiring four physical cores | 3 deselected | 3 deselected |
| Scalar Q4_0 smoke | Passed | Passed |
| Baseline CPU emulation and unavailable SIMD rejection | Passed | Covered by Release |
| README Mermaid syntax | Parsed | Covered by Release |

Hosted link and shell syntax checks passed. A local Markdown rendering check
confirmed the title, screenshot reference, evidence table and diagram
container. The full four-core Tiger Lake suite, new real-model workloads,
and a new browser session were outside this run. The screenshot is archived
evidence from the [HTTP study](HTTP_WORKBENCH.md). No new timings were measured.
