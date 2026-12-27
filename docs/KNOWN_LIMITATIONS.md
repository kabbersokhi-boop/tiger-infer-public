# Known limitations

- Tiger Lake Linux is the reference target. Portable Linux x86-64 is experimental, with narrower generic-runner coverage than the accepted Tiger Lake regression suite.
- On the matched draft pilot, llama.cpp was faster than both TigerInfer SIMD policies. The sample set is too small for sustained comparisons, and thermal and memory conditions differed. Delayed speculation was slower on the median repeated matched comparison.
- Thermal throttling and swap can prevent real-model validation. The runtime uses native thermal and memory guards.
- Official Coder completion and real coding quality remain pending. Synthetic 2048-position fixtures do not establish long-context behavior with a real model.
- INT8/VNNI changes arithmetic and is experimental. An end-to-end speedup has not been established.
- The single-worker loopback workbench has bounded admission and browser-scoped cache namespaces. There is no production multi-user or internet-facing authentication.
- Models are acquired and hash-verified separately. No weights, wheels, or third-party inference executables are shipped.
