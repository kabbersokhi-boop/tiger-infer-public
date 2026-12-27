# Official Qwen2.5-Coder profile

The opt-in `coder` profile loads only Qwen2.5-Coder-1.5B-Instruct Q4_0, a hash-pinned tokenizer and one model-bound cache runtime. It runs locally on CPU with FP32 activation arithmetic and the existing native kernels. The dual profile keeps its original two model identities and 1024-position limit.

| Published asset | Pin |
| --- | --- |
| Official GGUF repository | `Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF` |
| GGUF revision | `f86cb2c1fa58255f8052cc32aeede1b7482d4361` |
| Filename | `qwen2.5-coder-1.5b-instruct-q4_0.gguf` |
| Exact file bytes | 1,066,227,264 |
| LFS SHA256 | `aa8353e0d0fca3a0041828701e90db7635197400f040676d11d7798665fa316e` |
| Official source revision | `2e1fd397ee46e1388853d2af2c993145b0f1098a` |
| License | Apache 2.0 |
| `config.json` SHA256 | `88f9a17863c05fb313515d2ff74b1098e0c35579f99068e32beda00618508ae0` |
| `tokenizer.json` SHA256 | `c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539` |
| `tokenizer_config.json` SHA256 | `959e7f1d9a1b7641a6d6ce05ca97b75c7894fcb66cbe5a040406458fb1128ee4` |
| `generation_config.json` SHA256 | `1a628a5775bc69cde01c6749a531150ca4d3189652c618a174f7077923acf3b1` |

[Official pinned GGUF](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF/tree/f86cb2c1fa58255f8052cc32aeede1b7482d4361) · [Official pinned source](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct/tree/2e1fd397ee46e1388853d2af2c993145b0f1098a)

The independent GGUF reader inspected the first 8 MiB returned with an exact HTTP 206 range. That range contains all metadata and tensor descriptors. All 339 tensor names, types, dimensions and declared lengths agree with the supported general-purpose target layout. The header specifies Qwen2, 28 blocks, width 1,536, feed-forward width 8,960, 12 query heads, 2 KV heads, head dimension 128, RoPE base 1,000,000 and RMS epsilon approximately 1e-6. Although the source configuration declares tied embeddings, the GGUF explicitly contains a Q4_0 embedding and Q6_K output head, both stored as GGUF dimensions `[1536,151936]`. The inventory contains 197 Q4_0, 141 F32 and one Q6_K tensor. No new native tensor format was needed.

The official tokenizer and GGUF agree across all 151,665 assigned IDs and the merge list. The vocabulary has 151,936 slots. The stop IDs are 151645 and 151643, as pinned in this model's generation configuration. Three rendered source/GGUF chat fixtures for Python, SQL and a traceback matched and encoded to 41, 39 and 40 tokens respectively. The pinned generation configuration supplies stop IDs. TigerInfer retains its own established sampling defaults. [Independent inventory and fixtures](../reports/benchmarks/coder-validation/coder-inventory.json)

## Local acquisition and startup

Prepare the existing Release and reference environments as in the README. The separate Coder selection leaves draft and target artifacts untouched. Weights stay under ignored `models/` and are published only after size and SHA256 checks. No inference call needs a network connection once the local files are installed.

~~~bash
export PYTHONPATH="$PWD/py:$PWD/build/release"
.venv/bin/python py/hardware_probe.py run -- .venv/bin/python py/download_models.py --model coder
.venv-reference/bin/python py/fetch_generation_config.py --model coder --with-tokenizer
.venv-reference/bin/python py/hardware_probe.py run -- \
  .venv-reference/bin/python py/server.py --profile coder --context-capacity 2048 --pause 83000
~~~

Open <http://127.0.0.1:8000>. Omit `--context-capacity 2048` for the default 1024. The widget reports the official tokenizer's prompt length after submitting a request. It preserves source text, rejects requests over the admitted context, and copies literal output. It has no execution or repository write path.

Header and tokenizer compatibility are separate from full-file local verification, real logits and generation. See the [Coder and context study](../reports/CODER_AND_CONTEXT.md) for the actual gates reached.
