# The Rust port

The gateway that serves `api.shamwari.ai` is being rebuilt in Rust
(owner, 2026-11-28: "anything backend is Rust"). The TypeScript Worker in
[`shamwari-ai/shamwari/gateway`](https://github.com/shamwari-ai/shamwari/tree/main/gateway)
keeps serving traffic until every route here passes parity, then the
cutover moves the route, the cron and the queue consumer to this Worker
in one change.

The original route set is ported, and so are plugin calls (`/v1/mcp`), saved
chats, `/ready` and answers sent as they are written (`stream: true`). The TypeScript gateway has gained more since, and that has
to reach parity before the cutover too: see [what is left](#what-is-left).

## How it is built

- `workers-rs`, compiled to `wasm32-unknown-unknown` and bundled by
  `worker-build` (`scripts/build-worker.sh`), as in
  [`shamwari-ai/github-app`](https://github.com/shamwari-ai/github-app).
- Every rule is plain Rust over [`Platform`](../src/platform.rs) (HTTP,
  Workers AI, KV, the queue, the Secrets Store, the clock), so it runs under
  `cargo test` on the host. Only `src/worker_entry.rs` touches the runtime.
- Tests use the one fake, [`src/testing.rs`](../src/testing.rs). The tests
  that go through the Worker's fetch handler live in
  [`src/tests/`](../src/tests), over one shared world
  ([`src/tests/world.rs`](../src/tests/world.rs)).
- Each module names the TypeScript file it ports.

## Until the cutover

This Worker deploys as `shamwari-gateway-rs` on workers.dev only:

|                           | TypeScript `shamwari-gateway` | Rust `shamwari-gateway-rs`     |
| ------------------------- | ----------------------------- | ------------------------------ |
| `api.shamwari.ai`         | yes                           | no                             |
| Weekly probe cron         | yes                           | no (handler built, no trigger) |
| `shamwari-sink` consumer  | yes                           | no (handler built, not bound)  |
| Writes to `shamwari-sink` | yes                           | no (`SINK_ENABLED=false`)      |

## Routes

| Route                       | Handler                                        | TypeScript                       | State |
| --------------------------- | ---------------------------------------------- | -------------------------------- | ----- |
| `GET /health` (any method)  | `router.rs`                                    | `index.ts`                       | done  |
| `GET /ready`                | `ready::handle_ready`                          | `ready.ts`                       | done  |
| `GET`, `POST /v1/mcp`       | `mcp::handle_list`, `mcp::handle_call`         | `mcp.ts`                         | done  |
| `/v1/conversations…` (any)  | `saved_chats::handle`                          | `saved-chats.ts`                 | done  |
| `GET /v1/usage`             | `allowance::handle_usage`                      | `allowance.ts`, `plan.ts`        | done  |
| `GET /v1/models`            | `gateway::handle_models`                       | `index.ts`, `models.ts`          | done  |
| `POST /v1/ground/context`   | `gateway::handle_ground_context`               | `groundContext` in `index.ts`    | done  |
| `POST /v1/chat/completions` | `gateway::handle_chat`                         | `worker.fetch` in `index.ts`     | done  |
| `POST /v1/responses`        | `gateway::handle_open_responses`               | `responses.ts`                   | done  |
| `POST /v1/channels/sms`     | `gateway::handle_sms`                          | `channels/channel.ts`, `sms.ts`  | done  |
| `POST /v1/channels/ussd`    | `gateway::handle_ussd`                         | `channels/channel.ts`, `ussd.ts` | done  |
| queue `shamwari-sink`       | `worker_entry::queue` → `sink::drain`          | `worker.queue`, `sink.ts`        | done  |
| cron (weekly probe)         | `worker_entry::scheduled` → `probe::scheduled` | `worker.scheduled`, `probe.ts`   | done  |

`router::dispatch_to` is the TypeScript `worker.fetch` (no CORS); `/v1/responses`
and both channels call it again in-process for the chat path, as TypeScript
does. The two routes that can stream write their events to an `Out`
([`sse.rs`](../src/sse.rs)); `/v1/responses` gives the chat path one that turns
chat chunks into Open Responses events. `router::route` answers an error that escaped a handler with
`500 internal_error` and the cleaned reason; `router::handle_to` answers a CORS
preflight and wraps every other response in CORS from outside, the 500
included.

## Modules

| Rust                                                            | TypeScript                                                                          | Port |
| --------------------------------------------------------------- | ----------------------------------------------------------------------------------- | ---- |
| `router.rs`                                                     | `index.ts` (dispatch, the top-level `catch`), `GET /health`                         | done |
| `gateway.rs`                                                    | `index.ts` (`admit`, the chat and ground handlers, `citationsOf`, `ownInformation`) | done |
| `auth.rs`, `keys.rs`, `workos.rs`                               | `auth.ts`, `keys.ts`, `workos.ts`                                                   | done |
| `cors.rs`, `idempotency.rs`, `pricing.rs`                       | `cors.ts`, `idempotency.ts`, `pricing.ts`                                           | done |
| `scope.rs`, `personal.rs`, `lang.rs`                            | `scope.ts`, `personal.ts`, `lang.ts`                                                | done |
| `ground.rs`, `ground_store.rs`, `own_sites.rs`, `extractive.rs` | `ground.ts`, `ground-store.ts`, `own-sites.ts`, `extractive.ts`                     | done |
| `models.rs`, `model_router.rs`, `ai_gateway.rs`                 | `models.ts`, `router.ts`, `gateway.ts`                                              | done |
| `sse.rs`                                                        | `sse.ts`                                                                            | done |
| `envelope.rs`, `failure.rs`, `provenance.rs`, `skills.rs`       | `envelope.ts`, `failure.ts`, `provenance.ts`, `skills.ts`                           | done |
| `core.rs`, `sink.rs`, `probe.rs`                                | `core.ts`, `sink.ts`, `probe.ts`                                                    | done |
| `responses.rs`, `channels/`                                     | `responses.ts`, `channels/`                                                         | done |
| `mcp.rs`, `modules.rs`, `ready.rs`, `saved_chats.rs`            | `mcp.ts`, `modules.ts`, `ready.ts`, `saved-chats.ts`                                | done |
| `worker_entry.rs`                                               | `export default` (`fetch`, `queue`, `scheduled`)                                    | done |

## What is left

Read from the TypeScript gateway at `08ad34b` (2026-12-29). It keeps growing, so
read it again before the cutover.

| What                                                                                      | TypeScript                  | State here                                                |
| ----------------------------------------------------------------------------------------- | --------------------------- | --------------------------------------------------------- |
| The whole of a long chat for a plan that includes it, and its summary (`summarise: true`) | `memory.ts`                 | not started; everyone gets the short window (`limits.rs`) |
| GitHub repositories (`/v1/projects/repositories`, `…/github/*`)                           | `repositories.ts`           | not started; its CORS paths are here                      |
| Weather, events and places in an answer                                                   | `live.ts`                   | not started                                               |
| Request metrics and plan-limit counts                                                     | `metrics.ts`                | not started                                               |
| Public docs search (off in production)                                                    | `ai-search.ts`              | not started                                               |
| The sink over the `SERVERS_API` binding, with no key                                      | `servers-api.ts`, `sink.ts` | still writes to Core                                      |
| The exact models a caller may name                                                        | `models.ts`                 | draft, #31                                                |
| The commit in `/health`                                                                   | `index.ts`                  | not started                                               |
| Changes since November to modules marked done above                                       | all of them                 | not compared line by line                                 |

## The two rules

The TypeScript tests that guard them port with the code and pass unchanged
in meaning, stated as counts of provider calls where TypeScript states them
that way (`src/tests/chat.rs`, `ground_context.rs`, `responses.rs`,
`channels.rs`):

1. Personal content never reaches third-party inference (`scope.rs`,
   `personal.rs`, `gateway.rs`). An explicit personal scope is a 409 before
   Ground, an embedding or a model is reached; a question the gateway's own
   rules (or Core) say needs the person's own information gets only the cited
   Ground passage.
2. Only open-weight output with explicit consent may train Shamwari Mind
   (`provenance.rs`, `sink.rs`). An extractive answer writes no conversation
   row; channel traffic, a WorkOS sign-in and a personal-looking question are
   never trainable.

The person's WorkOS token is read for the one request and goes only to the
Nyuchi API (`ground_store.rs`). It is never logged, cached or stored.

## JSON

`Resp::json` writes `JSON.stringify(body, null, 2)` byte for byte (two-space
indentation, the same key order), as TypeScript's `json()` does. The places
whose TypeScript writes unindented JSON use `Resp::json_compact`: the compact
envelope, `/v1/responses` and the channel replies. Two tests compare whole
response bodies with the bytes TypeScript writes.

## Known differences from TypeScript

Intended, or forced by the runtime. Parity lists the ones a request can see
in `EXPECTED`.

From the wiring (this change):

- **`/health`** reports `runtime: "rust"` and the crate version (0.1.5);
  TypeScript reports `version: "1.0.0"` and no runtime.
- **The whole handler runs in `ctx.waitUntil`.** An ordinary answer still waits
  for the usage meter, the sink enqueue and the idempotency store, so their
  latency (a few ms to the queue; up to the 2 s Servers API timeout when that
  meter is on) is added to it. A streamed one does not: they run after its last
  event. What is written, and what a failure does, is unchanged.
- **Malformed `messages`.** A `messages` value that is not a list of
  `{role: system|user|assistant, content: string}` is a
  `400 {"error":"invalid_messages"}`. TypeScript trusts the shape: it answers
  500, or passes an unknown role on to the provider. An empty or missing list
  is still `400 messages_required`, and a body of JSON `null` is still the
  500 `internal_error`.
- **The queue consumer** acknowledges a message whose body cannot be read as a
  sink message and logs `sink parked a document: status=400
error=unreadable_message` (no identifiers). TypeScript would send it to
  Core, which refuses it as a 400, and park it the same way.
- **String handling.** The trim in `auth.rs` (the bearer token, the price
  keys) and in the channels' input now uses JavaScript's whitespace set, so
  U+0085 is no longer trimmed and U+FEFF is, as in TypeScript.

From streaming:

- **A caller who leaves part way.** The model is stopped, and what it wrote is
  metered and kept like any other answer. TypeScript stops too, but in the local
  runtime it wrote no usage event for such an answer.
- **Usage events for the cited passage and for `/v1/ground/context`** carry
  `_schemaVersion`, `endpoint`, `requestCount` and `responseStatus`. The live
  collection refuses a record without them, and TypeScript sends them only for an
  answer a model wrote.
- **Tool calls in a stream are not passed on** until tools in a chat are here.

From plugin calls and saved chats:

- **A body that is not UTF-8.** TypeScript refuses it on `POST /v1/mcp`
  (`400 invalid_json`). Here the bytes that are not UTF-8 become U+FFFD before a
  route sees them, so such a call goes on if it is still JSON.
- **A key check that fails on KV** stays as below; it applies to these routes too.

From agent A (#24, auth):

- **A KV read error in `authenticate`** answers `503 auth_unavailable`.
  TypeScript throws there and the Worker answers `500 internal_error`.
- **The key path now shares Core's breaker** (this change switched `keys.rs`
  to `crate::core`), as TypeScript's `keys.ts` does: while Core is down a key
  check fails at once as `Unavailable`.

From agent B (#23, ground):

- **Own-sites cache in KV.** The hour-long edge cache lives in `AUTH_CACHE`
  under `own-sites:v1:<sha256>`; a KV error is a miss.
- **The own-sites deadline is a clock.** A slow site's request is aborted at
  the deadline instead of finishing in the background, so its answer is not
  cached for the next question.
- **No logging in `ground.rs` and `own_sites.rs`**: their `console.warn` /
  `console.error` lines are not ported.
- **Stricter chunk parsing.** A Core chunk missing a required field makes the
  answer ungrounded where TypeScript would use it as it came.

From agent C (#25, inference):

- **The sink enqueue sends one message at a time** (`queue_send`) rather than
  one `sendBatch`; a failure part-way leaves the earlier messages sent. It is
  logged and swallowed as before.
- **`lang::js::slice` and `lang::js::prefix`.** A cut through a surrogate
  pair leaves U+FFFD (`slice`) or stops before the pair (`prefix`, the failure
  reasons and the channels' input); JavaScript leaves a lone surrogate.

## Parity

[`scripts/parity.mjs`](../scripts/parity.mjs) sends the same requests to the
TypeScript Worker (baseline) and this Worker (candidate) and compares the
status, the content type, the CORS headers (and `Retry-After`,
`Idempotent-Replayed`) and the body as parsed JSON, with volatile fields
(ids, timestamps, `latency_ms`) normalised. Differences made on purpose are
in its `EXPECTED` map with the reason; anything else fails the run (exit 1).
Node 22, no dependencies.

```bash
# No key: health, 404s, method errors, CORS preflights, the 401s.
node scripts/parity.mjs \
  --baseline https://shamwari-gateway.<sub>.workers.dev \
  --candidate https://shamwari-gateway-rs.<sub>.workers.dev

# With a test key, from an environment variable (never on the command line):
export PARITY_API_KEY=...   # a test key, not a customer's
node scripts/parity.mjs --baseline ... --candidate ... --key PARITY_API_KEY
```

With a key it also sends `GET /v1/models`, `POST /v1/ground/context`, and
chat completions that cost no inference: `mode: "extractive"` at `reach: r0`,
as a stream and in the compact envelope, and the 400s and the personal-scope 409. The
TypeScript Worker meters the extractive ones (zero-token usage events) as it
would any request with that key; the Rust Worker writes nothing while
`SINK_ENABLED` is `"false"`.

`--key` names the variable; a value that is not a variable name is refused.
The script refuses to send a key to `api.shamwari.ai`. Run it against the two
workers.dev URLs, never against production with a credential.

## The cutover

When parity is clean on the two workers.dev Workers, in one pull request per
repository, merged together:

1. **Move the route.** Add `routes = [{ pattern = "api.shamwari.ai",
custom_domain = true }]` to `wrangler.toml` here, and remove the `routes`
   entry from `shamwari/gateway/wrangler.jsonc`.
2. **Move the cron.** Add `[triggers] crons = ["0 6 * * 1"]` here and remove
   `triggers` from `wrangler.jsonc`, so the probe runs once a week, not twice.
3. **Move the queue consumer.** Add the `[[queues.consumers]]` block here
   (`shamwari-sink`, `max_batch_size = 100`, `max_batch_timeout = 10`,
   `max_retries = 5`, `dead_letter_queue = "shamwari-sink-dlq"`) and remove
   `queues.consumers` from `wrangler.jsonc`. A queue has one consumer.
4. **Keep each person's usage.** The totals live in the TypeScript Worker's
   `PersonUsage` objects. Bind to those, so that nobody starts from zero and
   going back is still only moving the route: `[[durable_objects.bindings]]`
   with `name = "PERSON_USAGE"`, `class_name = "PersonUsage"` and
   `script_name = "shamwari-gateway"`. Until then this Worker has no binding
   and a signed-in person has the monthly cap. Add the `LIMITS` dataset
   (`shamwari_limits`) with it.
5. **Turn the sink on** once it has a home (step 6): set `SINK_ENABLED =
"true"` (or remove it) here.
6. **Set the secrets** on `shamwari-gateway-rs`: `CHANNEL_WEBHOOK_SECRET`,
   `CHANNEL_API_KEY`, and the Servers API credential, `SERVERS_API_TOKEN` and
   `SERVERS_API_INTERNAL_KEY` (a token and an internal key that both carry the
   `shamwari` scope). Then set `SERVERS_API_ENABLED = "true"`. The Worker
   reaches the Servers API by the `SERVERS_API` service binding to
   `nyuchi-servers-api-edge` (`wrangler.toml`), so no request leaves
   Cloudflare and no hostname is configured; `SERVERS_API_URL` is only for a
   Worker without the binding. Python Core is retired (its Fly host no longer
   resolves): with the Servers API on, API keys, quotas **and Ground** all go
   over the binding, and nothing waits on Core. Ground then serves every
   caller, a signed-in person and an API key alike, with the gateway's service
   credential and the owner named in `x-shamwari-person` (shamwari#266). The
   sink still writes to Core's `/sink/bulk` until the Servers API serves it
   (nyuchi-servers-api#46), so keep `SINK_ENABLED = "false"` until then.
7. **Soak.** Watch Workers Logs, the `shamwari-sink` backlog and DLQ, and
   `platform.serviceHealth` for at least a week, with the TypeScript Worker
   still deployed (no route) so a rollback is moving the route back.
8. **Take over the usage objects, then delete the TypeScript gateway**
   (`shamwari/gateway`) and its Worker, once the soak is clean. Take
   `script_name` off the binding and add a migration with
   `transferred_classes = [{ from = "PersonUsage", from_script =
"shamwari-gateway", to = "PersonUsage" }]`. The class here has the same name
   and stores the same shape: in the local runtime each gateway reads and adds
   to what the other one stored.
