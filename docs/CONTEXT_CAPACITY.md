# Admitted context capacity

TigerInfer defaults to 1024 positions. Single-model serial decoding can request an explicitly admitted context up to 2048. The server profile must be started with `--context-capacity 2048` to admit a larger request. All context limits include prompt and generated tokens. Dual, adaptive and lookup decoding remain capped at 1024. Coder serves FP32, single-model requests only. The native runtime enforces the lower of the engine cap and GGUF model context. The Coder model advertises 32,768 positions in metadata. TigerInfer caps it at 2048. Position 2047 is the last valid index and 4096 is unsupported.

The runtime defaults to enough fixed slots for one full-capacity sequence plus eight spares, subject to checked arena and process admission. An explicitly smaller diagnostic pool can raise `CacheExhausted` when live pages occupy it. Session page tables, RoPE and attention scores scale with the requested session even when its pool is larger. Registry slots size their ID and handle arrays to the runtime capacity before use. Prefix identity still includes cache namespace, model and arithmetic policy. Prefix eviction, shared-page write protection and transactional rollback retain their prior behavior.

## Coder estimate, bytes

The model header and 16-token arena geometry give the values below. Weight RSS can be lower than the mapped footprint, but planning charges all weight pages. Estimates are not measurements of a real Coder process.

| Component | 1024 positions | 2048 positions |
| --- | ---: | ---: |
| Packed GGUF file | 1,066,227,264 | 1,066,227,264 |
| Logical FP16 KV at full context | 29,360,128 | 58,720,256 |
| Admitted paged payload, including eight spare pages | 33,030,144 | 62,390,272 |
| Eight prefix entries, ID and handle payload | 40,960 | 81,920 |
| RoPE table | 524,288 | 1,048,576 |
| Session FP32 workspace including scores | 1,366,016 | 1,370,112 |
| Existing eight-position batch workspace and diagnostics | 8,376,320 | 8,376,320 |
| Serial greedy decoder logits, history and allowance | 742,912 | 747,008 |
| Serving reservation | 16,777,216 | 16,777,216 |
| Tokenizer construction allowance | 134,217,728 | 134,217,728 |
| Additional planning allowance for interpreter, libraries and retained tokenizer | 268,435,456 | 268,435,456 |
| Native registry and arena metadata, parser and allocator planning allowance | 16,777,216 | 16,777,216 |
| Planning total | 1,546,515,520 | 1,576,449,088 |
| Difference from strict 2,000,000,000-byte ceiling | 453,484,480 | 423,550,912 |

Logical KV is included in the admitted paged payload, so it is not added a second time. Resident arena bytes depend on touched pages, cached ownership and reclaim behavior. Score scratch is 4 bytes per requested position. RoPE uses 128 binary32 values per Coder position. The contiguous backend reserves logical KV in the session. The model-bound service still reserves its paged pool even when a request selects contiguous, so add the logical KV amount to the process estimate for that case. Temperature sampling can additionally allocate one vocabulary-wide FP64 probability row. The memory ledger makes the actual decision immediately before allocations, and the guards can still refuse on safe-host-memory, swap or thermal grounds. No planning number overrides actual admission.

## Verified boundary conditions

Synthetic native and Python fixtures cover zero-based positions 1023 through 1025 and position 2047, then reject position 2048. They check analytical RoPE and uniform causal attention, paged and contiguous bitwise agreement, full 2048-token FP32 serial versus batched prefill, copy-on-write and a rejected stage crossing a page boundary, scoped reuse, clearing, exhaustion and cancellation. These checks establish synthetic correctness independently of real-model latency and quality.
