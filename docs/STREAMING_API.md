# Workbench HTTP and SSE v1

The frontend and API share a loopback origin. The model catalog
establishes a server-owned browser scope in an HttpOnly, SameSite=Strict
cookie. Clients send `X-Tiger-Client: workbench` on POST requests and
use `application/json` for generation and comparison.

| Method and path | Contract |
| --- | --- |
| `GET /health` | Readiness and API version, or a structured 503 |
| `GET /api/models` | Loaded models, supported ISAs, worker placement, startup observations and browser cookie |
| `GET /api/metrics` | Linux observations, anonymous pool counts and this browser's active completed-boundary snapshot |
| `POST /api/generate` | One bounded generation stream |
| `POST /api/generate/{request_id}/cancel` | 202 for cancellation, or 404 for a missing, finished or foreign request |
| `POST /api/cache/clear` | Clear this browser's retained prefix entries while idle |
| `POST /api/benchmark/compare` | Two sequential matched inference runs on one stream |

~~~json
{
  "messages": [{"role": "system", "content": "."}, {"role": "user", "content": "2 + 2 ="}],
  "model": "target",
  "mode": "serial",
  "kernel": "auto",
  "k": 4,
  "kv_backend": "paged",
  "prefill_policy": "batched",
  "prefix_cache": true,
  "temperature": 0,
  "seed": 0,
  "max_new_tokens": 2,
  "context": 1024,
  "schedule": "eager",
  "verify": "batched"
}
~~~

Modes are `serial` (target-only), `speculative`, `adaptive` and
`lookup`. Dual modes require the target model and dual startup profile.
Lookup uses greedy decoding. Temperature is 0 through 2 and the seed is
an exact JSON-safe integer from 0 to 9,007,199,254,740,991. `auto`
resolves to AVX2. Other ISA options are `scalar`, `avx2` and `avx512`.
The model catalog lists available activation policies. `activation_policy`
defaults to `fp32`. Experimental `int8_vnni` requires VNNI, target-only
decoding and serial prefill. It does not change the selected output head
ISA. Native snapshots report the policy, allocated workspace bytes and
actual VNNI projection counts. Cache prefixes remain policy-scoped.
The prompt plus requested output must fit the selected context. A request
can use up to eight `system`, `user` and `assistant` messages, with an
ending user message, 2,048 characters per message and 4,096 UTF-8 bytes
combined.

A comparison body contains `comparison` and the usual `request`.
`prefix` runs cold population and warm reuse in an ephemeral namespace.
It requires enough encoded tokens to share at least one page while
recomputing the last token. `prefill` switches serial and batched prefill,
`kv` switches contiguous and paged KV, and `decode` switches target-only
and speculative decoding. The last three comparisons turn off prefix
reuse in both trials. All trials are greedy with identical prompt IDs
and a limit of eight output tokens. They report exact ID equality and
per-trial timing.

## SSE framing

Each event has `id: N`, `event: NAME`, and one `data:` JSON line
followed by an empty line. The envelope contains `version`, `request_id`,
`seq`, `event`, and `data`. Sequence numbers are consecutive from 1.
SSE comment heartbeats do not describe inference progress. Reconnect
starts a new request.

| Event | Data |
| --- | --- |
| `request_started` | Assigned ID in the envelope, optional comparison and trial labels |
| `prefill_started` | Trial, model, encoded prompt length and tokenization milliseconds |
| `prefill_completed` | Native prompt reuse, computation and guard-aware prefill observations |
| `round` | Candidate IDs, accepted prefix length, first rejection, discarded suffix, correction, bonus, committed IDs, frontiers and stage durations |
| `token` | Committed token ID and incremental text. A UTF-8 flush has a null ID |
| `telemetry` | Snapshot at a native boundary |
| `completed` | Final text, committed IDs, stop information and metrics, or two named results and ID equality |
| `cancelled` / `error` | Typed error, last available metrics, and optional partial committed output |

A comparison uses trial labels on per-trial events and one terminal
event for the entire comparison. Abandoned rounds can include diagnostic
proposals, with zero accepted and emitted IDs. A lost transport cannot
receive a terminal event. Its worker is cancelled and cleaned up.

Native times are milliseconds. Decode rates use committed tokens per
second. `native.time_to_first_token_ms` includes native prompt and first
native round. `first_token_ms` measures handler entry through the worker
observing the first committed ID at a completed native round, before SSE
delivery. `trial_first_token_ms` starts at that trial, excluding prior
trials and shared tokenization. `first_text_ms` is observed when a
visible chunk is enqueued. Browser or HTTP arrival is measured separately.
Rates excluding waits subtract native cooling and pacing intervals.
Draft prompt counters describe initial prefill. Later draft catch-up
is timed separately. Acceptance rate is null when no proposals were
made. Linux observations give bytes, host swap in OS pages, and
temperatures in millidegrees Celsius. Cache values are anonymous
model-pool totals with snapshot age.

## Errors

Validation and unsupported policies return 422, oversized bodies 413,
missing scopes and cross-origin mutations 403, contention 409, missing
or foreign request IDs 404, and unavailable startup 503. Prompt context
overflow is checked after tokenizer encoding and becomes an SSE error.
Cache exhaustion, memory or thermal abort, cancellation, and internal
failure after streaming use a terminal event with a stable code.
Service responses redact internal exception details.

~~~bash
base=http://127.0.0.1:8000
cookies=$(mktemp)
curl -sS -c "$cookies" "$base/api/models"
curl -NsS -b "$cookies" -H 'X-Tiger-Client: workbench' -H 'Content-Type: application/json' \
  --data '{"messages":[{"role":"user","content":"What is 2 + 2? Answer with only the number."}],"max_new_tokens":3}' \
  "$base/api/generate"
~~~

A browser scope is checked again after asynchronous body reads. If the scope
expired during upload, the server returns 403 before handing work to the
inference worker. Refresh the model catalog to obtain a new scope.

The readiness endpoint and submission path share the resource hold.
A sampled process ceiling violation latches readiness until restart.
After a transient abort, readiness can resume once the worker is idle,
memory pressure has recovered, and the package is below the observed resume
threshold. Process high water is always process-lifetime `VmHWM`.

`GET /api/evidence` serves a bounded historical summary, with the original
accepted native trace at `GET /api/evidence/source` and the fixed-ID draft
pilots at `GET /api/evidence/benchmark/{engine}`. Engine names are allowlisted.
These endpoints contain checked-in evidence outside browser request state.
