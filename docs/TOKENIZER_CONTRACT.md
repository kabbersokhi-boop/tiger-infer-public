# Qwen tokenizer compatibility

The comparison downloads the tokenizer JSON, tokenizer config and model
config from the official revision-pinned non-GGUF Qwen repositories.
Hugging Face Tokenizers 0.23.1 reads the official tokenizer and independently
encodes prompts. A second tokenizer uses the ordered merges and token IDs
extracted through the native GGUF parser and the pinned official Qwen2
pre-tokenizer, decoder and added-token definitions. Jinja2 3.1.6 renders
the official and embedded templates in a sandbox.

Draft and target agree on all 151,665 assigned token IDs in both
directions, all 151,387 ordered merge rules, their official pre-tokenizer,
decoder, and all 22 added-token entries. The 151,936 model-logit positions
include 271 GGUF-only padding placeholders with type 5. They are outside
the official tokenizer mapping and should be masked when a future decoder
selects token IDs.

Both GGUF files record EOS as 151645 (`<|im_end|>`) and use 151643
(`<|endoftext|>`) for padding and the stored BOS ID. The official
tokenizer has no configured BOS text or automatic BOS insertion. The
verified encoding also performs no automatic EOS insertion. End-of-turn
IDs appear in rendered chat messages and the generation prompt adds the
assistant prefix.

The two official templates have identical hashes to each other, and
the two GGUF templates likewise match each other. The official and GGUF
template texts have different hashes. The tested multi-turn instruction
chat renders identically in both forms, with and without the generation
prompt. English, code, JSON, Unicode, multilingual text, whitespace and
special token fixtures produced identical IDs. Future integration should
use the pinned official template for tool/schema inputs. The compatibility
verdict covers the complete token and merge mappings and the tested
ordinary chat behavior. Template equivalence across all tool inputs
remains unverified.

[Asset hashes, complete mapping digests and token ID fixtures](../reports/tokenizer/compatibility.json)

## Single-token baseline terminal generation

The offline CLI checks pinned local tokenizer assets before use and
uses the official ordinary-instruction chat template. The Model builds
its native mask from GGUF token types. The CLI cross-checks the complete
set of assigned IDs against the pinned tokenizer. Padded logits are
negative infinity. Input padding placeholders fail validation. Pinned
generation configs for both models list EOG IDs 151645 and 151643.
This fixture uses greedy selection. It does not apply sampling settings from the upstream config. There is no implicit BOS or
EOS insertion. The CLI stops at either EOG, the requested length, or
context exhaustion. `DecodeStream` retains incomplete UTF-8 across token
boundaries. The official tokenizer applies NFC normalization, so batch and
incremental output compare after that normalization. Tool prompts remain outside the CLI contract.
