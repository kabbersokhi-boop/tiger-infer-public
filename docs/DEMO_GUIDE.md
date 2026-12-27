# Run the workbench

Use the repository's installed reference environment and verified model
and tokenizer assets. The runtime loads local files and can operate in
an isolated network namespace.

~~~bash
.venv-reference/bin/python -m pip install -r py/requirements-serving.txt
.venv-reference/bin/python py/fetch_generation_config.py --with-tokenizer
cmake --preset release
cmake --build --preset release
export PYTHONPATH="$PWD/py:$PWD/build/release"
.venv-reference/bin/python py/hardware_probe.py run -- \
  .venv-reference/bin/python py/server.py
~~~

Open `http://127.0.0.1:8000`. Startup verifies the files and opens the
read-only mappings. Use `--profile draft` for the smaller checkpoint
or `--profile dual` to demonstrate speculative verification when the
host is cool and memory admission permits it. The default page size
is 16 and `--page-size 8` permits short page-boundary demonstrations.
The launcher binds only loopback and runs a single process.

| Scenario | Procedure |
| --- | --- |
| Offline generation | Ask “What is 2 + 2? Answer with only the number.” Set the output limit to 3–4. The output pane shows decoded text and the inspector shows native rounds. |
| Prefix reuse | Use 8-token pages, paged KV, greedy mode and two output tokens. Set system message to a period and prompt to `2 + 2 =`. In Performance lab select Cold vs warm prefix. The official template encoded 19 tokens on the measured run, with 16 reusable. |
| Speculative verification | In the dual profile use speculative decoding with K=2. Set system message to a period and prompt to `Continue: one two one two one two`. Inspect the actual proposals, both frontiers and any pending token. |
| Cancellation | Start a prompt, cancel once Prefilling or Decoding appears, then start a second request after cleanup. The hardware panel keeps sampling independently. |
| Cache lifecycle | Generate with prefix reuse enabled, open KV cache, and clear this browser's prefixes. Compare cached, occupied, and resident values. A released slot can stay resident. |

For a reproducible network-isolated HTTP run with loopback as the only
interface:

~~~bash
unshare -Urn bash scripts/verify_offline_http.sh target reports/benchmarks/streaming-http/local-repro.json 83000 8077
~~~

The [HTTP workbench](../reports/HTTP_WORKBENCH.md) links the measured
results and successful captures. Allow recovery after a thermal or
memory guard abort before starting another bounded trial.

Use the **Recorded evidence** tab to show the accepted native dual-model
rounds without initiating a dual request. This tab includes the original
commit and raw trace, the single-trial target prefix comparison and the
independent draft CPU comparison.
