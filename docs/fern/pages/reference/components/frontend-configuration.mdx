---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Frontend Configuration Reference
subtitle: Field reference for the Dynamo Frontend CLI arguments, environment variables, and HTTP endpoints.
---

This page documents the configuration options for the Dynamo Frontend (`python -m dynamo.frontend`).

Every CLI argument has a corresponding environment variable. The CLI argument takes precedence; the environment variable is the fallback.

<Note>
  These are the frontend-specific flags. The frontend also parses the shared Dynamo runtime flags (namespace, discovery, planes, parsing); see [Runtime Configuration](runtime-configuration.mdx). For the router cost model and tuning guidance behind the router flags below, see [Configuration and Tuning](../../developer-guide/knowledge-base/modular-components/router/configuration-and-tuning.md).
</Note>

## Decision APIs

**Experimental.** `--enable-systemone-api` (environment variable `DYN_ENABLE_SYSTEMONE_API`, default `false`) enables both OpenAI `POST /v1/decisions` and Jev `POST /v1/systemone`. Supported causal backends are aggregated, single-rank SGLang and vLLM workers using their qualified serialized scoring profiles. See [Decision Models with SGLang](../../use-cases/decision-model/sglang.md) for SGLang launch commands and [Decision API Reference](../api/decision-apis.md) for wire contracts, usage accounting, and errors.

For a vLLM causal worker, enable `--systemone-serial` or set `DYN_VLLM_SYSTEMONE_SERIAL=true`, together with `--max-num-seqs=1` and `--logprobs-mode=raw_logprobs`. The worker opt-in defaults to `false`; `--no-systemone-serial` overrides an enabled environment setting. It does not change engine scheduling settings, and incompatible profiles fail worker startup. Without the opt-in, ordinary vLLM workers do not advertise decision capability or change model-discovery checksums for decision support. The frontend flag remains independently required to expose the APIs.

The vLLM profile rejects forward-pass instrumentation enabled by `DYN_FORWARDPASS_METRIC_PORT`, `--fpm-trace`, or `DYN_FPM_TRACE`, including operator-injected settings. Each question generates one internal engine token, so `usage.output_tokens` equals the question count in either public contract. SGLang's non-generating profile reports zero output tokens.

The Dynamo Kubernetes operator sets `DYN_FORWARDPASS_METRIC_PORT` on every worker, and a DynamoGraphDeployment (DGD) cannot unset it. Operator-managed vLLM workers therefore cannot use this decision profile yet. Run the qualified profile outside operator management; operator support requires a separate change to forward-pass instrumentation.

| Environment variable | Default | Maximum | Meaning |
| --- | --- | --- | --- |
| `DYN_SYSTEMONE_MAX_INFLIGHT_BRANCHES` | 256 | 4,096 | Concurrent admitted question branches across requests |
| `DYN_SYSTEMONE_MAX_INPUT_TOKENS` | 65,536 | 1,048,576 | Cumulative rendered input tokens across all questions in one request |
| `DYN_SYSTEMONE_REQUEST_TIMEOUT_SECS` | 300 | 3,600 | End-to-end request deadline in seconds |

Positive values above a default log a warning. Values above the maximum are clamped with a warning; invalid values fall back to the default. Admission rejects excess work immediately rather than placing it in a frontend queue. Capacity responses use `DYN_HTTP_OVERLOAD_STATUS_CODE`.

Decision capacity rejections carry `Retry-After: 1` and the `rate_limit_exceeded` error code regardless of the configured HTTP status. OpenAI responses expose this code at `error.code`; Jev responses expose it at `code`. An unavailable worker returns `server_error`, not a capacity rejection. A native worker-abort HTTP 503 can also carry `Retry-After`, so the status and header alone do not identify capacity exhaustion.

For causal scoring in the frontend, raising the input-token limit keeps the other execution limits in place. Model context capacity, input bytes, tokenization work, and the fixed **16 MiB cumulative encoded-text budget** remain independent. Each question charges its rendered prompt bytes once for initial encoding, once for round-trip validation, and once per candidate label. For 26 labels, this budget permits approximately `16 MiB / 28` rendered bytes summed across questions, regardless of the configured token limit. Higher-byte-per-token text reaches this budget sooner. Rejections identify the encoded-text budget; they use HTTP 422 for Jev and HTTP 400 for OpenAI.

The protocol ceiling of 255 candidates is not a guarantee that every backend or tokenizer supports that many choices. The vLLM causal profile is limited to 26 candidates using single-letter A–Z labels. Scoring requires distinct single-token labels at the answer position; the effective limit also depends on the tokenizer and rendered prompt. Reduce the candidate count or select another model if label validation fails. Request shape and context checks run before scoring inference.

Question branches in one request share a cache namespace and are pinned to the first branch's worker. Separate API calls receive different random cache namespaces, so repeated inputs do not reuse another request's cached prefixes. Trusted tenant-scoped cross-request reuse is not supported by this profile.

### Canonical decision workers

After initializing its executor, an aggregated worker without required peers can advertise canonical decision support by setting the `worker_canonical_decision_v1` entry in its model runtime configuration. In a Python adapter, import `DECISION_WORKER_V1` and `DecisionWorkerCapabilities` from `dynamo.common.decision`, then call `runtime_config.set_engine_specific(DECISION_WORKER_V1, json.dumps(capabilities))` before registering the model. The capabilities object requires positive integers for `max_questions` and `max_candidates`, a nonempty list of supported `question_types` (`Predicate`, `Choice`, or `Score`) without duplicates, a boolean `measured_cache_reads`, and `prompt_format_version` set to `1`. A worker that supports `Predicate` must allow at least two candidates. When decision APIs are enabled, the frontend rejects a model card with an invalid capability entry.

Dynamo sends the complete validated request with the resolved model name and the input-token budget. The adapter must enforce that limit and the model context limit before starting inference, bound its own preparation work, and cancel and settle engine requests before releasing worker capacity. Use a fresh worker-controlled cache scope per request or disable caching. Caller metadata cannot establish a cache scope. Report measured usage for the complete request.

Canonical decision routing uses round robin when the worker set is configured for KV routing, because the worker, not the frontend, tokenizes the prompt. Other router modes keep their configured policy. In Direct mode, canonical decisions are unavailable, but the model's other serving surfaces still work.

The advertised decision profile participates in the discovery checksum for the entire worker set, including other serving surfaces. To introduce canonical decisions or change a profile while serving traffic, register the new replicas under a different endpoint or namespace, verify readiness, then drain the old replicas. Replicas that advertise different profiles on the same endpoint and serving group cannot join the incumbent group, even with the decision API disabled.

## HTTP and networking

To reduce upload size for large inference requests, compress the JSON body with
Zstandard and send it with `Content-Type: application/json` and `Content-Encoding: zstd`.

```bash
zstd -q -c request.json | curl http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'Content-Encoding: zstd' \
  --data-binary @-
```

The frontend applies `DYN_HTTP_BODY_LIMIT_MB` to both the compressed upload
and the decompressed JSON. Requests that exceed the limit receive HTTP 413.

<ParamField path="--http-host" type="string" default="0.0.0.0">
  HTTP listen address: an IPv4 or IPv6 address, with optional brackets around IPv6. `0.0.0.0`
  accepts IPv4 connections only; on IPv6-only hosts, set `::`.

  Environment variable: `DYN_HTTP_HOST`
</ParamField>

<ParamField path="--http-port" type="integer" default="8000">
  HTTP listen port.

  Environment variable: `DYN_HTTP_PORT`
</ParamField>

<ParamField path="--tls-cert-path" type="string" default="null">
  TLS certificate path (PEM). Must be paired with `--tls-key-path`.

  Environment variable: `DYN_TLS_CERT_PATH`
</ParamField>

<ParamField path="--tls-key-path" type="string" default="null">
  TLS private key path (PEM). Must be paired with `--tls-cert-path`.

  Environment variable: `DYN_TLS_KEY_PATH`
</ParamField>

<ParamField path="--tls-client-ca-cert-path" type="string" default="null">
  Trusted client CA certificates in PEM format. Enables mutual TLS (mTLS) for the
  HTTP server: clients must present a certificate signed by a trusted CA.
  Requires both `--tls-cert-path` and `--tls-key-path`.

  Environment variable: `DYN_TLS_CLIENT_CA_CERT_PATH`
</ParamField>

HTTP client authentication is configured independently of internal TCP and NATS
mTLS. These HTTP options do not configure either internal transport.

For certificate rotation behavior and the HTTP TLS configuration overview,
see the [TLS reference](tls-configuration.mdx#http-tls-and-mtls).

The Rust HTTP server also reads these environment variables, which are not exposed as CLI arguments:

<ParamField path="DYN_HTTP_BODY_LIMIT_MB" type="integer" default="64">
  Maximum HTTP request body size in MiB. Overrides `DYN_MAX_REQUEST_SIZE_MB` for
  HTTP ingress only. The frontend returns HTTP 413 for oversized bodies.
  After preprocessing, a serialized frame can still exceed the TCP limit and
  return HTTP 413. See [Runtime Configuration](runtime-configuration.mdx#communication-planes)
  for the shared setting and transport overrides.
</ParamField>

<ParamField path="DYN_HTTP_LISTEN_BACKLOG" type="integer" default="4096">
  Listen backlog of the frontend socket, for both plain HTTP and TLS, capped by
  the kernel at `net.core.somaxconn`. Raise it when many clients open connections
  within a few seconds (for example a load client with one connection per
  session): connections that arrive while the accept queue is full are delayed
  or, depending on the host's TCP settings, fail.
</ParamField>

<ParamField path="DYN_HTTP_GRACEFUL_SHUTDOWN_TIMEOUT_SECS" type="integer" default="5">
  Maximum time the Frontend waits for admitted HTTP response bodies, `/v1/realtime` WebSocket
  tasks, and KServe gRPC RPCs to finish after shutdown begins. New inference requests are rejected
  while draining. A KServe gRPC RPC still running when the time is up is cancelled.
</ParamField>

<ParamField path="DYN_HTTP_OVERLOAD_STATUS_CODE" type="integer" default="529">
  HTTP status returned for overload and admission-control rejection. Use `503` only for clients that
  cannot handle 529. Values from 200 through 999 are accepted. Informational values from 100 through
  199, invalid values, and out-of-range values fall back to 529. The value is read and cached on
  first use.
</ParamField>

<ParamField path="DYN_HTTP_SSE_KEEP_ALIVE_INTERVAL_MS" type="integer" default="0">
  Interval in milliseconds between SSE comment frames while a streaming response has no data.
  Unset, `0`, invalid, or unrepresentable values disable keep-alive comments.
</ParamField>

<ParamField path="DYN_HTTP_PRE_COMMIT_ERROR_PEEK_MS" type="integer" default="0">
  Maximum pre-commit wait in milliseconds for streaming chat completions, completions, Responses,
  and Anthropic messages. Unset or `0` disables the wait; an invalid value also disables it and logs
  `ignoring invalid pre-commit error peek window`. Set a positive value, for example `500`, to let
  early backend errors return an HTTP error status before HTTP 200 is committed. The wait can delay
  the first streamed byte by up to this many milliseconds. The value is read once when the HTTP
  service is created; set it before startup and restart the frontend to change it.

  The wait ends when the first non-annotation backend event arrives or the window expires.
  Annotation frames, such as the request ID, do not end the wait. The frontend buffers at most 16 of
  them; a 17th ends the wait early. For chat completions, Responses, and Anthropic messages, a
  chunk without output does not end the wait either: one with no content, reasoning, refusal, tool
  call, or finish reason, such as a role-only chunk. The frontend buffers at most 16 of those too,
  and a 17th ends the wait. For how clients see errors after the wait, see
  [Streaming errors](#streaming-errors).
</ParamField>

### Streaming errors

By default, the frontend commits a streaming response's HTTP 200 status immediately,
without waiting for a backend event. Enable a [bounded pre-commit wait](#http-and-networking)
to let early failures return an HTTP error status. Once headers are committed, later
failures arrive as error events in the stream, even when the HTTP status is 200.
Clients must check these events rather than treating HTTP 200 as successful completion.
An error ends the current stream; any retry is a new request.

Image-fetch failures caused by an origin HTTP 403 or 404 return API HTTP 400
before headers are committed. In OpenAI chat-completion and completion streams,
late failures carry error code 400 under HTTP 200; other streaming APIs use their
own error-event formats. The fixed public message identifies the origin status
and gives recovery advice without exposing the origin response or URL credentials:

| Message the client receives | When | What to do |
| --- | --- | --- |
| `Image download returned HTTP 403. Refresh the URL or access permissions, or resend the image data before retrying.` | The image origin returned 403. | Refresh the URL or access permissions, or send the image inline. |
| `Image download returned HTTP 404. Verify the image URL or resend the image data before retrying.` | The image origin returned 404. | Fix the URL, or send the image inline. |
| `Cached image is unavailable on this worker. Resend the request with the image URL or inline image data and the same UUID; UUID-only reuse requires the image to be cached on every worker that processes the image.` | vLLM only: a UUID-only image is missing from a worker's processor cache. | Resend with the URL or inline data and the same UUID. Resending only the UUID does not restore a missing entry. |

An ordinary URL-based image-cache miss is handled internally; the worker fetches
the image if needed. In vLLM, UUID-only reuse requires an existing entry on every worker
that processes the image. See [vLLM multimodal cache reuse](../../developer-guide/knowledge-base/modular-components/backends/multimodal.mdx#reuse-vllm-multimodal-processor-cache-entries).

## Router

This section is the canonical CLI and environment-variable reference for the frontend's embedded
router. See [Router Guide](../../developer-guide/knowledge-base/modular-components/router/router-guide.md) for deployment modes and
[Configuration and Tuning](../../developer-guide/knowledge-base/modular-components/router/configuration-and-tuning.md) for behavior and tuning guidance.

### Routing and readiness

<ParamField path="--router-mode" type="string" default="round-robin">
  Routing strategy. In disaggregated prefill mode, `least-loaded` uses the synchronous prefill
  fallback path.

  When neither this flag nor `--router-policy-config` is set, the mode is `round-robin`. When only
  a policy file is set, the mode is `kv` and the file selects each role's policy. A policy file
  with any mode other than `kv` is an error.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>round-robin</Badge> <Badge intent="note" minimal>random</Badge> <Badge intent="note" minimal>kv</Badge> <Badge intent="note" minimal>direct</Badge> <Badge intent="note" minimal>least-loaded</Badge> <Badge intent="note" minimal>device-aware-weighted</Badge></span>

  Environment variable: `DYN_ROUTER_MODE`
</ParamField>

<ParamField path="--router-min-initial-workers" type="integer" default="0">
  Minimum number of workers required before router startup continues. `0` disables the startup wait.

  Environment variable: `DYN_ROUTER_MIN_INITIAL_WORKERS`
</ParamField>

<ParamField path="DYN_ENCODER_CUDA_TO_CPU_RATIO" type="integer" default="8">
  Environment only. For `--router-mode device-aware-weighted`, the throughput of one non-CPU worker
  relative to one CPU worker, as a positive integer. An unset, non-integer, or zero value uses the
  default. The router reads it at startup.
</ParamField>

<ParamField path="DYN_ROUTER_WORKER_SELECTION_POLICY" type="string" default="null">
  Environment only. Overrides the worker-selection policy for every role with a policy type, run
  with its default parameters, or `default`. See [Worker selection](#worker-selection).
</ParamField>

<ParamField path="--router-session-affinity-ttl-secs" type="integer" default="null">
  Enable session affinity with this router-local idle TTL in seconds. Bindings synchronize across
  router replicas on a best-effort basis. Valid values are `1` through `31536000`; omit the option
  to disable session affinity. Independent of `--router-ttl-secs` and `--router-predicted-ttl-secs`.
  See [Session affinity](../../developer-guide/knowledge-base/modular-components/router/configuration-and-tuning.md#session-affinity).

  Environment variable: `DYN_ROUTER_SESSION_AFFINITY_TTL_SECS`
</ParamField>

<ParamField path="--router-session-affinity-max-entries" type="integer" default="131072">
  Maximum number of sessions each affinity table holds at once; must be at least `1`. A frontend
  keeps one table per worker set it routes to. A request that would start a new session past the
  limit fails as resource exhausted (HTTP 529 by default) until an idle session expires. Replica
  sync copies bindings to every frontend, so size the limit for the sessions live across all
  frontends; sync is best effort, so it is not a hard fleet-wide cap. Has no effect unless
  `--router-session-affinity-ttl-secs` is set. Available since v1.8.

  Environment variable: `DYN_ROUTER_SESSION_AFFINITY_MAX_ENTRIES`
</ParamField>

<ParamField path="--router-session-affinity-mode" type="string" default="hard">
  How a session binding takes part in worker selection. `hard` sends the request to the bound worker
  and rank; if they are gone, the binding is dropped and normal selection runs once. When the class
  queues and the target is full, a hard-bound request waits in its target's lane. `soft` passes the
  binding to the policy as a preference; a changed binding commits once dispatch returns a response
  stream, a failure before that keeps the old binding, and a later stream error or cancellation does
  not roll it back. Explicit worker targets stay exact in both modes; direct mode still needs the
  explicit worker ID on every request.

  Soft-mode hits log `Selected worker` with `router_mode="kv"` and `selection="session_affinity"`
  (this replaced `Selected pinned worker`). Hard-mode hits and explicit targets log `Selected worker`
  without a `selection` field; other KV selections log `selection="kv"`, or `selection="pinned"`
  when the selector is given one pinned worker.

  With `DYN_LORA_ENABLED`, affinity works in KV mode; random and round-robin with affinity fail
  startup. Affinity keeps no backend session and has no explicit unbind.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>hard</Badge> <Badge intent="note" minimal>soft</Badge></span>

  Environment variable: `DYN_ROUTER_SESSION_AFFINITY_MODE`
</ParamField>

<ParamField path="--decode-fallback / --no-decode-fallback" type="boolean" default="false">
  Fall back to aggregated mode when prefill workers are unavailable.

  Environment variable: `DYN_DECODE_FALLBACK`
</ParamField>

### KV scoring and cache locality

Configure scoring through [default policy parameters](../../developer-guide/knowledge-base/modular-components/router/configuration-and-tuning.md#configure-the-default-policy) in `--router-policy-config`. Deprecated flags and their environment variables are still accepted with a warning.

<ParamField path="--load-aware / --no-load-aware" type="boolean" default="false">
  **Deprecated.** Use [policy parameters and explicit tracking settings](../../developer-guide/knowledge-base/modular-components/router/configuration-and-tuning.md#replace-the-load-aware-preset).

  Preset for KV load-aware routing; implies `--router-mode kv`. Disables device-cache credit, KV event consumption, and remote/shared cache indexers. The worker-selection policy's `CACHE` declaration still controls local approximate indexing.

  Environment variable: `DYN_ROUTER_LOAD_AWARE`
</ParamField>

<ParamField path="--router-kv-overlap-score-credit" type="float" default="1.0">
  **Deprecated.** Set `overlap_score_credit` in the default policy parameters.

  Credit multiplier for device-local prefix overlap; the main cache-reuse knob. Lower values spread
  load and reduce ITL. The value must be finite and nonnegative. Cache setup follows the policy’s input requirements; the default policy skips cache inputs at zero overlap credit.
  Values greater than `1.0` give device overlap extra credit, but adjusted prefill cost is
  clamped at zero. See [Configuration and Tuning](../../developer-guide/knowledge-base/modular-components/router/configuration-and-tuning.md#tuning-guidelines).

  Environment variable: `DYN_ROUTER_KV_OVERLAP_SCORE_CREDIT`
</ParamField>

<ParamField path="--router-kv-overlap-score-credit-decay" type="float" default="0.0">
  **Deprecated.** Set `overlap_score_credit_decay` in the default policy parameters.

  Decay rate for device-local overlap credit as active prefill load rises above the least-loaded
  eligible worker. Device credit is multiplied by `1 / (1 + decay * normalized_excess)`, where the
  excess is per request size. `0` disables decay; `1` halves the credit at one request-equivalent of
  excess active prefill load. Host, disk and shared-cache credit are unchanged. Needs prefill-token
  tracking.

  Environment variable: `DYN_ROUTER_KV_OVERLAP_SCORE_CREDIT_DECAY`
</ParamField>

<ParamField path="--router-prefill-load-scale" type="float" default="1.0">
  **Deprecated.** Set `prefill_load_scale` in the default policy parameters.

  Scale applied to adjusted prompt-side prefill load after overlap and lower-tier cache-hit credits
  are subtracted. The minimum is `0.0`; there is no hard maximum. The older
  `--router-kv-overlap-score-weight` and `--kv-overlap-score-weight` aliases (`DYN_ROUTER_KV_OVERLAP_SCORE_WEIGHT`
  or `DYN_OVERLAP_SCORE_WEIGHT`) also map to `prefill_load_scale`; a legacy value of `0` also needs
  `overlap_score_credit: 0`.

  Environment variable: `DYN_ROUTER_PREFILL_LOAD_SCALE`
</ParamField>

<ParamField path="--router-host-cache-hit-weight" type="float" default="0.75">
  Credit multiplier from `0.0` through `1.0` for host-pinned, CPU-tier prefix-cache hits, for
  backends with a lower tier through a KV connector, such as vLLM's `OffloadingConnector`. A full
  prefix in CPU memory earns `host_cache_hit_weight * matched_blocks`. This weight and the disk weight
  also feed the cached-token estimates used for prefill load and queue order, even with a custom
  selector.

  Environment variable: `DYN_ROUTER_HOST_CACHE_HIT_WEIGHT`
</ParamField>

<ParamField path="--router-disk-cache-hit-weight" type="float" default="0.25">
  Credit multiplier from `0.0` through `1.0` for disk or other lower-tier prefix-cache hits.

  Environment variable: `DYN_ROUTER_DISK_CACHE_HIT_WEIGHT`
</ParamField>

<ParamField path="--shared-cache-multiplier" type="float">
  **Deprecated.** Set `shared_cache_multiplier` in the default policy parameters. The policy defaults to `0.5` when shared cache is enabled.

  **Experimental.** Credit multiplier from `0.0` through `1.0` for external shared-cache hits. An explicit `0` turns
  shared-cache credit off. The default policy does not credit blocks a worker could fetch from a
  peer; select `kvcr` for that.

  Environment variable: `DYN_SHARED_CACHE_MULTIPLIER`
</ParamField>

<ParamField path="--shared-cache-type" type="string" default="none">
  **Experimental.** External shared KV-cache implementation.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>none</Badge> <Badge intent="note" minimal>hicache</Badge></span>

  Environment variable: `DYN_SHARED_CACHE_TYPE`
</ParamField>

<ParamField path="--router-temperature" type="float" default="0.0">
  **Deprecated.** Set `router_temperature` in the default policy parameters.

  Softmax temperature for normalized worker sampling. `0` selects the lowest-cost worker
  deterministically; higher values add randomness.

  Environment variable: `DYN_ROUTER_TEMPERATURE`
</ParamField>

### KV state and indexers

<ParamField path="--router-kv-events / --no-router-kv-events" type="boolean" default="true">
  Consume KV cache state events from workers. Disable this option to predict cache state from routing
  decisions instead (approximate routing), for development or backends whose events are not reliable
  yet. This only controls whether the router consumes events; workers publish according to their own
  flags.

  Environment variable: `DYN_ROUTER_USE_KV_EVENTS`
</ParamField>

<ParamField path="--router-ttl-secs" type="float" default="120.0">
  Block TTL in seconds for prediction-based routing. Used only with `--no-router-kv-events`.

  Environment variable: `DYN_ROUTER_TTL_SECS`
</ParamField>

<ParamField path="--router-approximate-cache-policy" type="string" default="ttl">
  **Experimental.** Retention policy for the local primary approximate indexer used with
  `--no-router-kv-events`. `ttl` expires predictions after `--router-ttl-secs`. `lru` bounds each
  worker rank's predicted cache by its advertised `total_kv_blocks`, tracks request references and
  complete output blocks, and evicts the least recently used unreferenced blocks under pressure.
  `lru` is local to one replica and does not sync releases; a missing or zero `total_kv_blocks` for a
  rank clears its LRU state and pins it to TTL until the rank re-registers. Remote and served
  approximate indexers fall back to TTL, and the predict-on-route side index is always TTL. LRU uses
  unbounded queues for now; bounded backpressure waits until it leaves experimental status.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>ttl</Badge> <Badge intent="note" minimal>lru</Badge></span>

  Environment variable: `DYN_ROUTER_APPROXIMATE_CACHE_POLICY`
</ParamField>

<ParamField path="--router-predicted-ttl-secs" type="float" default="null">
  Enable a local predict-on-route side indexer with this TTL in seconds. This option requires KV
  events and is independent of `--router-ttl-secs`, which configures pure approximate mode. The router
  scores each worker with the larger overlap from the main and side indexes, so a burst of requests
  that share a prefix follows the first one. Keep it short, such as `5`, so unconfirmed decisions age
  out. With `--use-remote-indexer`, the side index stays local to each router.

  Environment variable: `DYN_ROUTER_PREDICTED_TTL_SECS`
</ParamField>

<ParamField path="--router-event-threads" type="integer" default="4">
  KV indexer worker threads. Values greater than `1` use the concurrent radix tree, including with
  `--no-router-kv-events`.

  Environment variable: `DYN_ROUTER_EVENT_THREADS`
</ParamField>

<ParamField path="--use-remote-indexer / --no-use-remote-indexer" type="boolean" default="false">
  **Experimental.** Query a remote KV indexer served by a worker component instead of maintaining a
  local primary indexer.

  Environment variable: `DYN_USE_REMOTE_INDEXER`
</ParamField>

<ParamField path="--serve-indexer / --no-serve-indexer" type="boolean" default="false">
  Serve this frontend's local KV indexers over the request plane. Requires `--router-mode kv` and is
  mutually exclusive with `--use-remote-indexer`.

  Environment variable: `DYN_SERVE_INDEXER`
</ParamField>

<ParamField path="--router-replica-sync / --no-router-replica-sync" type="boolean" default="false">
  Enable best-effort active-sequence synchronization through the Runtime event plane.
  Session-affinity sync is separate and starts with `--router-session-affinity-ttl-secs`. See
  [Router Operations](../../developer-guide/knowledge-base/modular-components/router/router-operations.md#active-block-replica-synchronization).

  Environment variable: `DYN_ROUTER_REPLICA_SYNC`
</ParamField>

<ParamField path="--router-tracking-hash" type="string" default="public-xxh3-v1">
  Hash function for router-derived active-sequence identities. `public-xxh3-v1` keeps the public XXH3
  identities. `keyed-xxh3-v1` is experimental, makes identities depend on a private key, and requires
  both a tracking key file and key ID; a bad or unreadable key stops startup. Every producer must use
  the same algorithm, key and key ID; mixed epochs are not detected. To rotate, change the key and key
  ID together, restart all producers, and flush or recreate tracker state before resuming traffic. See
  [Tracking Hash Derivation](../../developer-guide/knowledge-base/modular-components/router/router-design.md#tracking-hash-derivation).

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>public-xxh3-v1</Badge> <Badge intent="note" minimal>keyed-xxh3-v1</Badge></span>

  Environment variable: `DYN_ROUTER_TRACKING_HASH`
</ParamField>

<ParamField path="--router-tracking-key-file" type="string" default="null">
  File containing the provider tracking key. Keyed tracking requires exactly 32 raw bytes.

  Environment variable: `DYN_ROUTER_TRACKING_KEY_FILE`
</ParamField>

<ParamField path="--router-tracking-key-id" type="string" default="null">
  Nonempty provider-managed key epoch identifier required for keyed tracking.

  Environment variable: `DYN_ROUTER_TRACKING_KEY_ID`
</ParamField>

### Active load and queueing

<ParamField path="--router-track-active-blocks / --no-router-track-active-blocks" type="boolean" default="true">
  Track blocks used by in-progress requests for load balancing. Turn it off for prefill-only workers;
  the decode busy threshold then never fires. The prefill KV router always runs this way.

  Environment variable: `DYN_ROUTER_TRACK_ACTIVE_BLOCKS`
</ParamField>

<ParamField path="--router-assume-kv-reuse / --no-router-assume-kv-reuse" type="boolean" default="true">
  Assume KV cache reuse when tracking active blocks. Turn it off in disaggregated setups where decode
  does not deduplicate transferred blocks; otherwise the router undercounts decode blocks.

  Environment variable: `DYN_ROUTER_ASSUME_KV_REUSE`
</ParamField>

<ParamField path="--router-track-output-blocks / --no-router-track-output-blocks" type="boolean" default="false">
  **Experimental.** Track output blocks during generation; useful for output-heavy traffic and for a
  decode busy threshold aimed at long decodes. With `nvext.agent_hints.osl`, fractional decay applies
  to output blocks and the structurally exclusive prompt suffix as the request nears its end; shared
  prompt blocks retain full weight.

  Environment variable: `DYN_ROUTER_TRACK_OUTPUT_BLOCKS`
</ParamField>

<ParamField path="--router-decode-active-request-weight" type="float" default="0.0">
  **Deprecated.** Set `decode_active_request_weight` in the default policy parameters.

  **Experimental.** Finite, nonnegative block-equivalent decode cost added for each active request on
  a candidate worker; `32` makes four requests cost as much as 128 decode blocks. Tune this value only
  when decode step latency depends materially on active batch size, such as near a compute-bound
  roofline in some MLA or MTP setups; it can hurt when decode is memory-bound. Start small.

  Environment variable: `DYN_ROUTER_DECODE_ACTIVE_REQUEST_WEIGHT`
</ParamField>

<ParamField path="--router-track-prefill-tokens / --no-router-track-prefill-tokens" type="boolean" default="true">
  Track prompt-side prefill tokens in worker load accounting. Keep it on for queue thresholds,
  `active_prefill_tokens` and AIS prefill decay. Turn it off for decode-only routing, where prefill
  already happened, so prompt tokens are not charged to the decode worker after handoff.

  Environment variable: `DYN_ROUTER_TRACK_PREFILL_TOKENS`
</ParamField>

<ParamField path="--router-prefill-load-model" type="string" default="none">
  Prompt-side load model. `none` keeps static prompt load; `ais` decays the oldest active prefill
  request using an AIS prediction. See [AIS prefill load model](#ais-prefill-load-model).

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>none</Badge> <Badge intent="note" minimal>ais</Badge></span>

  Environment variable: `DYN_ROUTER_PREFILL_LOAD_MODEL`
</ParamField>

<ParamField path="--router-queue-threshold" type="float" default="null">
  **Deprecated; still accepted with a warning.** Set `policy_classes[].prefill_busy_threshold_frac` in `--router-policy-config`.

  Queue threshold fraction of prefill capacity. Setting a nonnegative numeric value enables queueing:
  the router holds the whole routing decision while every eligible worker exceeds
  `threshold * max_num_batched_tokens`, then routes on fresh load. Lower values queue sooner; `0.0`
  queues once every worker has any active prefill. Priority hints affect only requests waiting in
  this queue. This delays dispatch; it does not remove workers.

  Since v1.1.0, an SGLang worker reports `--max-prefill-tokens` as `max_num_batched_tokens` when that
  flag is set. Without it, the worker reports `max_total_num_tokens` from SGLang's `scheduler_info`,
  the whole KV pool in tokens, so a threshold such as `1.0` may never queue. Set
  `--max-prefill-tokens` on the worker, or use a much smaller threshold such as `0.1`.

  Environment variable: `DYN_ROUTER_QUEUE_THRESHOLD`
</ParamField>

<ParamField path="--router-queue-policy" type="string" default="fcfs">
  **Deprecated; still accepted with a warning.** Set `policy_classes[].queue_policy` in `--router-policy-config`.

  Queue scheduling policy. `fcfs` optimizes tail Time To First Token (TTFT); `wspt` optimizes average
  TTFT. The CLI accepts only these two; a policy class also accepts `edf`.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>fcfs</Badge> <Badge intent="note" minimal>wspt</Badge></span>

  Environment variable: `DYN_ROUTER_QUEUE_POLICY`
</ParamField>

<ParamField path="--router-policy-config" type="string" default="null">
  Startup-only YAML for shared `router` settings, policy-class queues, and per-role worker-selection policies.
  The file selects each role's policy, so pass it without `--router-mode`; any `--router-mode` other
  than `kv` alongside it is an error. When omitted,
  `--router-queue-threshold` and `--router-queue-policy` define one synthetic policy class.
  Queueing remains disabled until a threshold is configured. See [Shared Router Settings](../../developer-guide/knowledge-base/modular-components/router/configuration-and-tuning.md#shared-router-settings), [Policy-class queues](../../developer-guide/knowledge-base/modular-components/router/configuration-and-tuning.md#policy-class-queues) and [Write Custom Routing Strategies](../../developer-guide/knowledge-base/modular-components/router/custom-worker-selection.mdx).

  Environment variable: `DYN_ROUTER_POLICY_CONFIG`
</ParamField>

<ParamField path="--router-prefill-policy" type="string" default="null">
  **Deprecated; still accepted with a warning.** Set `worker_selection.prefill` in `--router-policy-config`.

  Worker-selection policy type for disaggregated prefill workers in the current router process,
  run with its default parameters. This option overrides `worker_selection.prefill` from
  `--router-policy-config`. It is not included in worker model cards. Set it to `default` to use
  Dynamo's built-in worker selector.

  Environment variable: `DYN_ROUTER_PREFILL_POLICY`
</ParamField>

<ParamField path="--router-decode-policy" type="string" default="null">
  **Deprecated; still accepted with a warning.** Set `worker_selection.decode` in `--router-policy-config`.

  Worker-selection policy type for decode workers in the current router process, run with its
  default parameters. This option overrides `worker_selection.decode` from `--router-policy-config`.
  It is not included in worker model cards. Set it to `default` to use Dynamo's built-in worker
  selector. Configure an aggregated pool with `worker_selection.aggregated` or
  `DYN_ROUTER_WORKER_SELECTION_POLICY`.

  Environment variable: `DYN_ROUTER_DECODE_POLICY`
</ParamField>

<ParamField path="--router-conditional-disagg / --no-router-conditional-disagg" type="boolean" default="false">
  **Experimental.** Conditional disaggregation for frontend-embedded disaggregated serving: the router
  may skip remote prefill and send a request straight to a decode worker when the configured policy
  prefers local prefill. Needs `--router-mode kv`, `--router-kv-events`, separate prefill and decode
  pools, and decode workers that publish KV events. Not supported by `dynamo.router`. See
  [Conditional Disaggregation](../../developer-guide/advanced-customizations/conditional-disaggregation.md).

  Environment variable: `DYN_ROUTER_CONDITIONAL_DISAGG`
</ParamField>

<ParamField path="--router-conditional-disagg-config" type="JSON object" default="null">
  **Experimental.** Policy settings for conditional disaggregation, as a JSON object with any of
  `policy`, `eff_isl_threshold` (integer, `0` or more), `eff_isl_ratio_threshold` (`0.0` to `1.0`),
  `prefill_busy_threshold` and `decode_busy_threshold` (`0` or more). Unknown fields are rejected.
  Requires `--router-conditional-disagg`.

  Environment variable: `DYN_ROUTER_CONDITIONAL_DISAGG_CONFIG`
</ParamField>

<ParamField path="DYN_ROUTER_ACTIVE_REQUEST_EXPIRY_SECS" type="integer" default="300">
  Environment only. How long an in-flight request with no progress stays in load tracking. The
  embedded router uses it as its scan interval, so idle cleanup runs about five to ten minutes after
  the last progress. Set the same value on every router replica. See
  [Active Request Expiry](../../developer-guide/knowledge-base/modular-components/router/router-design.md#active-request-expiry).
</ParamField>

<ParamField path="DYN_ROUTER_OVERLAP_REFRESH_AFTER_SECS" type="float" default="10">
  Environment only. A queued request that has waited longer than this refreshes its overlap scores
  before dispatch. `0` turns it off; an invalid value falls back to the default. The request stays
  queued meanwhile: arrivals, capacity changes and deadlines are handled, but no other queued request
  dispatches until the refresh ends. A refresh over 250 ms is abandoned and the old scores are kept.
  If a suitable worker still has room, the request dispatches; if not, it waits and refreshes again
  once the scores age past the threshold. If its due time passes first it is rejected; if its client
  disconnects it is dropped.
</ParamField>

## Router policy file

`--router-policy-config` names a YAML file that the frontend reads once at startup. Each top-level key is optional, but the file must set at least one, and unknown keys are rejected. For task guidance, see [Configuration and Tuning](../../developer-guide/knowledge-base/modular-components/router/configuration-and-tuning.md).

| Key | What it holds |
|---|---|
| `worker_selection` | One worker-selection policy per role. |
| `router` | Cache and tracking settings shared by every policy in the process. |
| `policy_classes` | The root profile's named queues. |
| `default_policy_class` | The class for requests that name none. Needs `policy_classes`. |
| `models` | Per-model profiles, each with its own `policy_classes` and `default_policy_class`. |
| `request_classifier` | A registered classifier's `type` and `parameters`. |

Workers that advertise `--router-policy-config` publish only the path, and each frontend reads its own copy. Keep the file compatible with the oldest frontend that reads it: earlier releases read an omitted `queue_policy` as `fcfs` and reject `edf`, and older frontends reject `controlled_delay` even when it is `false`.

### Worker selection

The roles are `aggregated`, `prefill`, `decode` and `encode`. A role's value is a policy type, which runs with default parameters, or a `type` with `parameters`.

- An omitted role uses the built-in selector. Roles never inherit from each other, and there is no file-wide default role.
- `encode` applies only to an encode worker set that builds the standard KV chooser. The multimodal encoder hop, where `EncoderRouter` picks workers round-robin, ignores it.
- With a policy file, pass no `--router-mode`, or `--router-mode kv`. Any other mode is an error.
- The policies come from the catalog linked into the Python bindings by default. A build without default features, and the standalone EPP, link no catalog and reject a configured policy at startup.
- A configured policy that is not linked into the build fails startup with a list of the policies that are. The router never falls back silently.
- A policy validates its own `parameters` at startup. An unknown key or an out-of-range value stops the process and names the key.
- The older `worker_selection.instances` form, named instances that roles reference, still loads with a deprecation warning and is scheduled for removal in v1.8. Move each instance's `type` and `parameters` under its role.
- Role selections are startup settings. They can also be set with the flags below or the Python `KvRouterConfig` constructor, but they are not part of serialized `KvRouterConfig` JSON, and `KvRouterConfig.from_json` rejects those keys.

For each role, the first match wins:

1. `--router-prefill-policy` or `--router-decode-policy` (deprecated).
2. `DYN_ROUTER_PREFILL_POLICY` or `DYN_ROUTER_DECODE_POLICY` (deprecated).
3. `DYN_ROUTER_WORKER_SELECTION_POLICY`, for every role.
4. The role's entry in `worker_selection`.
5. The built-in selector.

Steps 1 and 2 exist only for prefill and decode. An override value is a policy type, run with default parameters, or `default`.

#### Built-in policies

| Type | Behavior |
|---|---|
| `default` | Dynamo's built-in selector and cost model. Always available. |
| `round-robin` | One shared rotation over the eligible workers. |
| `random` | A uniformly random eligible worker. |
| `least-loaded` | The eligible worker with the fewest active requests; ties break at random. |
| `device-aware-weighted` | The least-loaded CPU worker while the CPU workers' total load stays under their weighted share, otherwise the least-loaded non-CPU worker. Select it with `--router-mode device-aware-weighted`; naming it under `worker_selection` fails at startup, because the KV path supplies no worker devices. See [Device-Aware Weighted Routing](../../developer-guide/knowledge-base/modular-components/router/routing-concepts.md#device-aware-weighted-routing). |
| `dynamo-default-cost-fn` | The default cost model with tunable parameters. |
| `kvcr` | The default cost model plus credit, at `shared_cache_multiplier`, for blocks a worker could copy from a peer through a KV fetch hint. |
| `thunderagent` | Follows the paired ThunderAgent classifier's worker and rank choice, else the least-loaded worker. |
| `dynamo-two-tier-cost-fn` | Picks the least-loaded worker when active requests are badly imbalanced; otherwise the least-loaded worker with the most weighted prefix overlap, on the device and in host-pinned (CPU offload) memory, if that overlap passes `cache_threshold`; otherwise the least-loaded worker. Host-pinned blocks count at the router-wide `--router-host-cache-hit-weight` (default `0.75`; set `0.0` for device-only ranking); the policy rejects `host_cache_hit_weight` in its own `parameters`. Ported from the experimental SGLang router's `cache_aware_zmq` policy; the defaults reproduce its thresholds. |
| `dynamo-sticky-min-load` | Binds a session's first request to the least-loaded worker and keeps later requests with the same `X-Dynamo-Session-ID` there, ignoring cache and load, until the worker leaves the candidate set or the session has been idle for longer than `max_idle_secs`. After such a timeout, the session's next request selects a worker as a new session would. "Least loaded" means the fewest active requests, or with `balance_by: bound_sessions` the fewest live sessions bound to the worker. Requests without a session ID go to the worker with the fewest active requests. Inspired by SMG's `manual` policy with `assignment_mode: min_load`. |

#### Default policy parameters

`dynamo-default-cost-fn` and `kvcr` take these parameters. Values must be finite and non-negative. Explicit parameters win over flags and environment variables.

| Parameter | Default | Replaces |
|---|---|---|
| `overlap_score_credit` | `1.0` | `--router-kv-overlap-score-credit` |
| `overlap_score_credit_decay` | `0.0` | `--router-kv-overlap-score-credit-decay` |
| `prefill_load_scale` | `1.0` | `--router-prefill-load-scale` |
| `decode_active_request_weight` | `0.0` | `--router-decode-active-request-weight` |
| `shared_cache_multiplier` | `0.5` with shared cache, else `0` | `--shared-cache-multiplier` |
| `router_temperature` | `0.0` | `--router-temperature` |
| `host_cache_hit_weight` | `0.75` | Changes only this policy's scoring |
| `disk_cache_hit_weight` | `0.25` | Changes only this policy's scoring |

- An omitted parameter inherits the router configuration. When the resolved `overlap_score_credit` is zero, omitted host, disk and shared-cache weights resolve to zero.
- Any nonzero cache-scoring weight needs cache inputs. An explicit nonzero host, disk or shared-cache weight therefore turns cache inputs on even with `overlap_score_credit: 0`, which changed startup for older YAML that used zero device credit to suppress them. Set all four weights to zero to keep a policy load-only.
- Plain disaggregated decode resolves all four cache weights to zero and skips cache inputs.
- Per-request score and temperature overrides do not apply to this policy.

#### Two-tier and sticky parameters

| Policy | Parameter | Default | Meaning |
|---|---|---|---|
| `dynamo-two-tier-cost-fn` | `cache_threshold` | `0.5` | Fraction, `[0.0, 1.0]`, of the request's blocks that must be cached, as weighted overlap, on the best worker before the cache tier applies. Compared strictly. |
| `dynamo-two-tier-cost-fn` | `balance_abs_threshold` | `32` | The load tier applies only when the spread in active requests is greater than this. |
| `dynamo-two-tier-cost-fn` | `balance_rel_threshold` | `1.1` | The load tier also needs the largest active-request count to be greater than this ratio, at least `1.0`, times the smallest. |
| `dynamo-sticky-min-load` | `max_idle_secs` | `14400` | Seconds, greater than `0`, a binding can go unused before it is dropped. |
| `dynamo-sticky-min-load` | `eviction_interval_secs` | `60` | Minimum seconds between sweeps for idle bindings under `balance_by: active_requests`. |
| `dynamo-sticky-min-load` | `balance_by` | `active_requests` | What the policy counts to place a new session. `active_requests` counts the requests in flight on each worker. `bound_sessions` counts the live sessions bound to each worker, including sessions that are idle between requests, and breaks ties by active requests. |

Both two-tier load gates must hold before load wins over cache. The sticky policy keeps separate bindings per worker pool, so prefill and decode bind sessions separately. Its table holds at most 131,072 bindings and ignores session IDs longer than 256 bytes; requests it cannot bind go to the worker with the fewest active requests.

Under `bound_sessions`, a binding leaves the counts as soon as it has been idle for `max_idle_secs`, so a worker whose sessions timed out takes new sessions at once. The idle time runs from the session's last routed request, not from the end of its response, so a request that runs longer than `max_idle_secs` outlives its binding. The counts cover only the sessions that this router bound; they are not shared between router replicas and are separate from the `--router-session-affinity-ttl-secs` table.

A selection that only previews a worker, such as the prefill-load probe of conditional disaggregation, creates, moves, and refreshes no binding. A query-only selection does bind the session to the worker it returns: a request annotated `query_instance_id`, or a `POST /select` to the standalone selection service without `"advisory": true`. A later `POST /reservations` books that worker without running the policy again, so the query is the only selection the policy sees for that request. If the client never sends the request, the binding still counts toward the worker under `bound_sessions` until it has been idle for `max_idle_secs`.

### Shared router settings

The `router` section's values override the matching flags and environment variables; omitted keys keep their settings. Values and defaults match the flags above.

| Settings | Keys |
|---|---|
| Cache indexing | `use_kv_events`, `router_ttl_secs`, `router_approximate_cache_policy`, `router_event_threads`, `router_predicted_ttl_secs` |
| External and session caches | `use_remote_indexer`, `serve_indexer`, `enable_session_prefix_index`, `shared_cache_type` |
| Load tracking | `router_track_active_blocks`, `router_track_output_blocks`, `router_assume_kv_reuse`, `router_track_prefill_tokens`, `router_prefill_load_model` |
| Replica sync and identity | `router_replica_sync`, `router_tracking_hash`, `router_tracking_key_file`, `router_tracking_key_id` |
| Cache-tier accounting | `host_cache_hit_weight`, `disk_cache_hit_weight` |

### Policy classes

| Key | Required | Meaning |
|---|---|---|
| `name` | yes | Unique, metric-safe name (`[A-Za-z0-9_.-]+`). |
| `quantum` | yes | Positive integer DRR share, in uncached input tokens. |
| `queue_policy` | no | `edf` (default), `fcfs` or `wspt`. |
| `slo_ttft_ms` | no | TTFT budget in whole milliseconds, `1` to `4294967295`; `0` is rejected. |
| `controlled_delay` | no | `edf` only, default `false`. Rejects a waiting request when its due time passes; `true` with another policy fails startup. |
| `prefill_busy_threshold_frac` | no | A worker is busy when its active prefill tokens exceed this fraction of `max_num_batched_tokens`. |
| `decode_busy_threshold_frac` | no | A worker is busy when its active requests' KV blocks exceed this fraction of `total_kv_blocks`. Not enforced in disaggregated serving, where the frontend logs a warning when a policy sets it. |
| `prefill_busy_threshold` | no | Absolute token threshold. Deprecated; still accepted with a warning. |
| `request_queue_limit_per_worker`, `raw_isl_token_queue_limit_per_worker`, `cached_token_queue_limit_per_worker` | no | Per-worker queue limits, multiplied by the discovered endpoints. Past a limit, new requests get HTTP 529; `0` means the class never queues. |

| Queue policy | Orders by | Optimizes |
|---|---|---|
| `edf` | The classifier's explicit deadline, else router ingress plus `slo_ttft_ms`; requests with neither go last, in arrival order. | Per-class TTFT budgets |
| `fcfs` | `priority_jump - arrival_offset` | Tail TTFT |
| `wspt` | `(1 + priority_jump) / scheduling_cost_tokens`, where `scheduling_cost_tokens = max(1, raw_isl_tokens - cached_tokens)` | Average TTFT |

- Clients pick a class with its exact name in `x-dynamo-meta-policy-class`; without it, a request uses `default_policy_class`. An unknown name fails the request with HTTP 400. A request classifier can set the class with `set_policy_class` before that check.
- `default_policy_class` is required with more than one class and optional with one.
- Profiles resolve as the model's profile, then the root profile, then a synthetic `default` class. A model profile replaces the root profile completely. Without a file, the `default` class queues only when `--router-queue-threshold` is set.
- A class queues only when it has a busy threshold and every eligible worker is busy, or when a dispatch gate holds the request. Absolute and fractional thresholds combine with OR.
- The queue key is `(strict_priority, due_at, policy_key)`, where `due_at` is only a classifier's explicit deadline, so a higher strict tier always wins. For `fcfs` and `wspt`, `nvext.agent_hints.strict_priority` selects the tier and `nvext.agent_hints.priority` adjusts order within the policy. `edf` ignores both. The soft `priority` can still affect a backend engine with priority scheduling on.
- The TTFT budget counts from router ingress and bounds only the wait for admission. It does not limit an admitted request or predict its TTFT.
- Expired requests count in `dynamo_frontend_router_admission_rejected_total` with `reason="due_time_passed"`. In every class, a classifier's explicit deadline expires a waiting request.
- `default_policy_family`, `uncached_isl_buckets`, `policy_family` and `cache_bucket` are removed. A profile that sets any of them, even to `null` or an empty value, fails to load and names the field.

## AIS prefill load model

These options apply only when `--router-mode kv` is combined with `--router-prefill-load-model ais`.

When enabled, the frontend's embedded KV router predicts one expected prefill duration per admitted request, using the selected worker's overlap-derived cached prefix, then decays only the oldest active prefill request on each worker for prompt-side load accounting.

<ParamField path="--ais-perf-model" type="JSON/YAML file or inline JSON" default="null">
  AIS perf model that the router predicts prefill durations with. Available since v1.8. The value
  is one perf model config, or a list of configs with one `worker_type` each. Write it as a path
  to a YAML or JSON file, or as inline JSON (text that starts with `{` or `[`):

  ```bash
  --ais-perf-model perf-model.yaml
  --ais-perf-model '{"model": "Qwen/Qwen3-32B", "system": "h200_sxm", "backend": "vllm", "worker_type": "aggregated"}'
  ```

  The router takes the `prefill` config or the `aggregated` config of the value. A relative file
  path starts at the working directory. Relative paths inside a file start at the folder of that
  file. Set `worker_type` to the modeled role. A config holds AISimulate `ForwardPassPerfModelConfig`
  keys, including `worker_type`, ordered `systems_paths`, `estimation_mode`, `fallback_policy` and
  nested `estimator_config`, or `from` to load them from a template, a dataset or a state snapshot.
  See [Unified perf-model input](https://github.com/ai-dynamo/aisimulate/blob/main/docs/perf-model/configuration.md#unified-perf-model-input)
  in the AISimulate documentation. The default is `estimation_mode: auto` with `fallback_policy: deny`:
  try op-level data, then FPM interpolation, then FPM regression. The router needs a ready model and
  rejects cold regression. The Python SDK accepts one config without `from` as
  `dynamo.llm.AisPerfConfig(config=payload)`.

  The flag without `--router-prefill-load-model ais` is an error:
  `--ais-perf-model requires --router-prefill-load-model=ais`. The environment variable alone is
  ignored when the load model is not `ais`. `--router-prefill-load-model ais` without an AIS input
  is an error:
  `--router-prefill-load-model=ais requires an AIS perf model: set --ais-perf-model or DYN_AIS_PERF_MODEL`.

  Environment variable: `DYN_AIS_PERF_MODEL`
</ParamField>

<ParamField path="--router-prefill-load-worker-type" type="string" default="null">
  Worker type whose config the router takes from `--ais-perf-model`. Available since v1.8. Set it
  when the value is one config without `worker_type`, or a list with both a `prefill` and an
  `aggregated` config. Like `--ais-perf-model`, the flag is an error without
  `--router-prefill-load-model ais`, and the environment variable alone is ignored then.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>prefill</Badge> <Badge intent="note" minimal>aggregated</Badge></span>

  Environment variable: `DYN_ROUTER_PREFILL_LOAD_WORKER_TYPE`
</ParamField>

The inputs below are deprecated. They still work and print one warning that names the inputs in
use, for example
`--ais-backend, --ais-system and --ais-model-path are deprecated and will be removed in v1.9; use --ais-perf-model.`
A flat flag is named with the spelling that was typed, `--ais-` or `--aic-`, and a value from
the environment is named by its variable. Giving both spellings of one flat flag is an error.
A deprecated input together with `--ais-perf-model` or `DYN_AIS_PERF_MODEL` is an error, for
example `--ais-perf-model cannot be combined with --ais-backend`.

The `--aic-*` spellings of the flat flags are deprecated with them. `--ais-nextn` is deprecated in
the same way: write `nextn` in the config. `--ais-nextn-accept-rates` and `--ais-mtp-seed` are not
deprecated and can be combined with `--ais-perf-model`.

<ParamField path="--ais-perf-config" type="JSON object or JSON/YAML file" default="null" deprecated={true}>
  **Deprecated.** Use `--ais-perf-model`. Removed in v1.9.

  Complete AISimulate `ForwardPassPerfModelConfig`, including immutable worker role,
  data roots, selection policy and nested estimator controls. Defaults to
  `estimation_mode: auto` and `fallback_policy: deny`. Do not combine this input
  with flat AIS identity flags. Cold regression is rejected by Router and Mocker.

  Environment variable: `DYN_AIS_PERF_CONFIG`
</ParamField>

<ParamField path="--ais-backend" type="string" default="null" deprecated={true}>
  **Deprecated.** Use `--ais-perf-model`. Removed in v1.9.

  Backend family to model in AIS, for example `vllm` or `sglang`.

  Environment variable: `DYN_AIS_BACKEND`
</ParamField>

<ParamField path="--ais-system" type="string" default="null" deprecated={true}>
  **Deprecated.** Use `--ais-perf-model`. Removed in v1.9.

  AIS hardware/system identifier, for example `h200_sxm`.

  Environment variable: `DYN_AIS_SYSTEM`
</ParamField>

<ParamField path="--ais-model-path" type="string" default="null" deprecated={true}>
  **Deprecated.** Use `--ais-perf-model`. Removed in v1.9.

  Model path or model identifier used for AIS perf lookup.

  Environment variable: `DYN_AIS_MODEL_PATH`
</ParamField>

<ParamField path="--ais-backend-version" type="string" default="backend-specific" deprecated={true}>
  **Deprecated.** Use `--ais-perf-model`. Removed in v1.9.

  Pinned AIS database version. If omitted, Dynamo uses the backend default.

  Environment variable: `DYN_AIS_BACKEND_VERSION`
</ParamField>

<ParamField path="--ais-tp-size" type="integer" default="1" deprecated={true}>
  **Deprecated.** Use `--ais-perf-model`. Removed in v1.9.

  Tensor-parallel size to model in AIS.

  Environment variable: `DYN_AIS_TP_SIZE`
</ParamField>

<ParamField path="--ais-moe-tp-size" type="integer" default="null" deprecated={true}>
  **Deprecated.** Use `--ais-perf-model`. Removed in v1.9.

  MoE tensor-parallel size for models that require AIS MoE parallelism.

  Environment variable: `DYN_AIS_MOE_TP_SIZE`
</ParamField>

<ParamField path="--ais-moe-ep-size" type="integer" default="null" deprecated={true}>
  **Deprecated.** Use `--ais-perf-model`. Removed in v1.9.

  MoE expert-parallel size for models that require AIS MoE parallelism.

  Environment variable: `DYN_AIS_MOE_EP_SIZE`
</ParamField>

<ParamField path="--ais-attention-dp-size" type="integer" default="null" deprecated={true}>
  **Deprecated.** Use `--ais-perf-model`. Removed in v1.9.

  Attention data-parallel size for models that require AIS MoE parallelism.

  Environment variable: `DYN_AIS_ATTENTION_DP_SIZE`
</ParamField>

With the flat flags, MoE models require `ais_tp_size * ais_attention_dp_size == ais_moe_tp_size * ais_moe_ep_size`. For Kimi-style TP-only MoE runs, set `--ais-moe-tp-size` to the same value as `--ais-tp-size`, with `--ais-moe-ep-size 1` and `--ais-attention-dp-size 1`.

## Fault tolerance

<ParamField path="--migration-limit" type="integer" default="0">
  Maximum replacement worker attempts per request. `0` disables migration.

  For `/v1/realtime`, this is a lifetime budget for one client WebSocket. Recovery is
  experimental and supports acknowledged transcription sessions with PCM input,
  `audio.input.turn_detection: null`, and explicit client commits. The frontend replays
  unfinished audio to a compatible warm replica in the original worker group while keeping
  the client connection open. Completed turns are not replayed. Other realtime modes,
  server-side voice activity detection, and frontend failure are outside this scope.

  Each recovery has a five-second deadline covering connection, session acknowledgement,
  and replay submission. Normal transcription completion has no recovery deadline.
  A subsequent session update, unsupported event, application error, or retention limit
  disables further recovery for that socket. Retention is bounded to 16 MiB of accounted
  session, event, and transcript data and 4,096 events per eligible socket. Exceeding a
  limit leaves a healthy stream working. Replayed deltas that differ from text already
  delivered terminate the session with an error; final transcripts may still revise
  interim text. Recovery requires another warm worker and adds inference work and an
  output gap.

  Environment variable: `DYN_MIGRATION_LIMIT`
</ParamField>

<ParamField path="--migration-max-seq-len" type="integer" default="null">
  Maximum prompt-plus-output sequence length that remains eligible for migration. When a request
  strictly exceeds the limit, migration and token tracking stop for that request. Must be from `1`
  through `4294967295`. Unset means no sequence-length limit.

  This token limit does not control realtime audio retention.

  Environment variable: `DYN_MIGRATION_MAX_SEQ_LEN`
</ParamField>

<ParamField path="--active-decode-blocks-threshold" type="float" default="null">
  KV cache utilization fraction from `0.0` through `1.0`. A numeric value independently enables
  decode-block busy rejection. Decode-block telemetry requires `--router-mode kv`; use
  `--router-track-output-blocks` when generated tokens should contribute to the observed load.

  Environment variable: `DYN_ACTIVE_DECODE_BLOCKS_THRESHOLD`
</ParamField>

<ParamField path="--active-prefill-tokens-threshold" type="integer" default="null">
  **Deprecated; still accepted with a warning.** Use `--active-prefill-tokens-threshold-frac`.

  Absolute active-prefill-token threshold. A numeric value greater than or equal to `0` independently
  enables this check. Uses OR logic with the fractional prefill threshold.

  Environment variable: `DYN_ACTIVE_PREFILL_TOKENS_THRESHOLD`
</ParamField>

<ParamField path="--active-prefill-tokens-threshold-frac" type="float" default="null">
  Non-negative fraction of `max_num_batched_tokens` used as the active-prefill-token threshold. A
  numeric value independently enables this check. Uses OR logic with the absolute prefill threshold.

  Environment variable: `DYN_ACTIVE_PREFILL_TOKENS_THRESHOLD_FRAC`
</ParamField>

For guidance on choosing thresholds, see [Request Rejection](../../kubernetes/fault-tolerance/request-rejection.md) and [Request Migration](../../kubernetes/fault-tolerance/request-migration.md).

## Model discovery

<ParamField path="--namespace" type="string" default="null">
  Exact namespace for model discovery scoping.

  Environment variable: `DYN_NAMESPACE`
</ParamField>

<ParamField path="--namespace-prefix" type="string" default="null">
  Namespace prefix for discovery (for example, `ns` matches `ns`, `ns-abc123`). Takes precedence over `--namespace`.

  Environment variable: `DYN_NAMESPACE_PREFIX`
</ParamField>

<ParamField path="--model-name" type="string" default="null">
  Override model name string.

  Environment variable: `DYN_MODEL_NAME`
</ParamField>

<ParamField path="--model-path" type="string" default="null">
  Path to a local model directory (for private/custom models).

  Environment variable: `DYN_MODEL_PATH`
</ParamField>

<ParamField path="--kv-cache-block-size" type="integer" default="null">
  KV cache block size override.

  Environment variable: `DYN_KV_CACHE_BLOCK_SIZE`
</ParamField>

## Infrastructure

<ParamField path="--discovery-backend" type="string" default="etcd">
  Service discovery backend.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>kubernetes</Badge> <Badge intent="note" minimal>etcd</Badge> <Badge intent="note" minimal>file</Badge> <Badge intent="note" minimal>mem</Badge></span>

  Environment variable: `DYN_DISCOVERY_BACKEND`
</ParamField>

<ParamField path="--request-plane" type="string" default="tcp">
  Request distribution transport. `tcp` is the fastest.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>tcp</Badge> <Badge intent="note" minimal>nats</Badge></span>

  Environment variable: `DYN_REQUEST_PLANE`
</ParamField>

<ParamField path="--event-plane" type="string" default="zmq">
  Event publishing transport. ZMQ is the default for every discovery backend, including `etcd`
  and `kubernetes`, when neither `--event-plane` nor `DYN_EVENT_PLANE` is set. Set
  `--event-plane nats` or `DYN_EVENT_PLANE=nats` to use NATS instead.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>nats</Badge> <Badge intent="note" minimal>zmq</Badge></span>

  Environment variable: `DYN_EVENT_PLANE`
</ParamField>

## KServe gRPC

<ParamField path="--kserve-grpc-server / --no-kserve-grpc-server" type="boolean" default="false">
  Start the KServe gRPC v2 server.

  Environment variable: `DYN_KSERVE_GRPC_SERVER`
</ParamField>

<ParamField path="--grpc-metrics-port" type="integer" default="8788">
  HTTP port for the gRPC service's system routes (`/health`, `/live`, `/metrics`). Only used with `--kserve-grpc-server`.

  Environment variable: `DYN_GRPC_METRICS_PORT`
</ParamField>

The gRPC server also supports optional HTTP/2 flow-control tuning via environment variables:

<ParamField path="DYN_GRPC_INITIAL_CONNECTION_WINDOW_SIZE" type="integer" default="65536">
  HTTP/2 connection-level flow control window size in bytes. Default is the tonic default (64 KB).
</ParamField>

<ParamField path="DYN_GRPC_INITIAL_STREAM_WINDOW_SIZE" type="integer" default="65536">
  HTTP/2 per-stream flow control window size in bytes. Default is the tonic default (64 KB).
</ParamField>

See the [KServe gRPC Frontend](../../developer-guide/knowledge-base/modular-components/frontend/frontend-guide.md) page for KServe message formats, backend registration, and gRPC tuning examples.

## Monitoring

<ParamField path="--metrics-prefix" type="string" default="dynamo_frontend">
  Prefix for frontend Prometheus metrics.

  Environment variable: `DYN_METRICS_PREFIX`
</ParamField>

<ParamField path="--dump-config-to" type="string" default="null">
  Dump the resolved config to a file path.

  Environment variable: `DYN_DUMP_CONFIG_TO`
</ParamField>

### Histogram buckets

Most frontend latency and size histograms use log-spaced buckets, rounded to two significant figures, always starting with a `0` edge. Each histogram is tuned by three environment variables that share a prefix: `_MIN` and `_MAX` bound the range, and `_COUNT` is the total number of bucket edges **including** that leading `0`, so `COUNT - 1` edges are spread across the range. Every edge, including the top one, is rounded to two significant figures, so the highest exported edge is `MAX` rounded rather than `MAX` itself. These variables have no CLI equivalent, and the frontend reads them once while building its metrics, so changing one requires a restart.

| Histogram | Variable prefix | Min | Max | Count | Top `le` |
|---|---|---|---|---|---|
| `dynamo_frontend_request_duration_seconds` | `DYN_METRICS_REQUEST_DURATION` | `1.0` | `512.0` | `10` | `510` |
| `dynamo_frontend_input_sequence_tokens` | `DYN_METRICS_INPUT_SEQUENCE` | `50.0` | `128000.0` | `12` | `130000` |
| `dynamo_frontend_output_sequence_tokens` | `DYN_METRICS_OUTPUT_SEQUENCE` | `50.0` | `32000.0` | `10` | `32000` |
| `dynamo_frontend_time_to_first_token_seconds` | `DYN_METRICS_TTFT` | `0.001` | `480.0` | `18` | `480` |
| `dynamo_frontend_inter_token_latency_seconds` | `DYN_METRICS_ITL` | `0.001` | `80.0` | `20` | `80` |
| `dynamo_frontend_embedding_latency_seconds` | `DYN_METRICS_EMBEDDING_LATENCY` | `0.001` | `10.0` | `14` | `10` |

For example, to raise the output sequence ceiling from 32k tokens to 128k:

```bash
export DYN_METRICS_OUTPUT_SEQUENCE_MAX=131072
export DYN_METRICS_OUTPUT_SEQUENCE_COUNT=12
```

Rounding can move the top edge either way, so pick a `MAX` that is already two significant figures if you need an exact ceiling. Prometheus buckets are inclusive, so `MAX=123` exports `le=120` and only observations *greater than* 120 and up to 123 fall into `+Inf`; a value of exactly 120 still lands in the `le=120` bucket. `MAX=131072` exports `le=130000`. Two of the defaults above are affected: request duration is set to `512` but exports `510`, and input sequence is set to `128000` but exports `130000`.

`dynamo_frontend_cached_tokens` shares the input sequence buckets, so `DYN_METRICS_INPUT_SEQUENCE_*` changes both histograms.

Set `DYN_METRICS_ITL_BUCKETS` to an explicit, comma-separated list of ITL boundaries in seconds. The list must contain 1 to 512 finite, non-negative, strictly increasing values and be at most 16,384 bytes long. Boundaries are used as supplied, without logarithmic spacing or rounding.

For example, to use explicit boundaries for an SGLang deployment:

```bash
export DYN_METRICS_ITL_BUCKETS=0.002,0.004,0.006,0.008,0.010,0.015,0.020,0.025,0.030,0.035,0.040,0.060,0.080,0.100,0.200,0.400,0.600,0.800,1.000,2.000,4.000,6.000,8.000
```

The explicit list takes precedence over `DYN_METRICS_ITL_MIN`, `DYN_METRICS_ITL_MAX`, and `DYN_METRICS_ITL_COUNT`, including their deprecated names. If the list is invalid, the frontend warns and uses the default log-spaced ITL boundaries, ignoring the older settings. When `DYN_METRICS_ITL_BUCKETS` is unset, the existing log-spaced configuration and defaults remain unchanged, including the 80-second upper boundary.

Matching frontend and backend bucket boundaries reduces differences in quantile interpolation. It does not make their ITL measurement boundaries or observed samples identical.

A histogram's configuration is validated as a set: `MIN` must be above zero, below `MAX`, and `COUNT` must be between 1 and 512. If any part fails, the frontend warns and reverts **all three** values for that histogram together: setting `DYN_METRICS_ITL_MIN=100` against the default `MAX` of `80.0` also discards a perfectly valid `DYN_METRICS_ITL_COUNT=20`.

A value that cannot be parsed at all is handled per variable, not as a set: it warns, that one variable falls back to its default, and the others still apply.

Use `COUNT` of at least 2. `COUNT=1` passes validation but produces the leading `0` edge and nothing else, which ignores `MIN` and `MAX` and puts every *positive* observation in `+Inf`; only a zero-valued observation is counted, in the `le=0` bucket. Because rounding to two significant figures can collapse neighboring edges, a high `COUNT` over a narrow range also yields fewer buckets than requested; the frontend warns when that removes more than a tenth of them.

Bucket edges appear directly in the `le` label, which is the only reliable way to confirm a setting took effect. These histograms are labeled by `model`, so a series exists only after a request has populated it, so on a freshly restarted frontend the command below prints nothing, which means "no data yet", not "the setting was ignored". Send a request first:

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"<model>","messages":[{"role":"user","content":"hi"}],"max_tokens":8}' > /dev/null

curl -s localhost:8000/metrics | grep dynamo_frontend_inter_token_latency_seconds_bucket
```

<Warning>
  Changing any of these values makes new data non-comparable with data already scraped. `histogram_quantile` still returns a number when a query spans two different `le` layouts, but aggregating incompatible bucket layouts yields misleading quantiles rather than an error, so dashboards show a discontinuity at the restart that is easy to misread as a real latency change. Bucket count also drives cardinality: each edge is a separate series per value of the `model` label.
</Warning>

<Note>
  From v0.8.0 until this release these variables were read under a doubled prefix, as in `DYN_HISTOGRAM_DYN_METRICS_ITL_MAX`, so the names in the table above had no effect on those versions. The doubled names still work but now log a deprecation warning, and support for them will be removed in a future release. Rename them to the forms above. Configurations written against v0.7.1 or earlier work again without change.
</Note>

## Tokenizer

<ParamField path="--tokenizer" type="string" default="default">
  Tokenizer implementation. `default` uses HuggingFace; `fastokens` uses the high-performance hybrid encoder; and `basetenkenizer` uses Baseten Tokenizer for native encoding and decoding. With `--dyn-chat-processor sglang`, `fastokens` also applies to the SGLang chat processor (needs the `fastokens` Python package) and `basetenkenizer` uses HuggingFace there. See [Tokenizer](../../developer-guide/knowledge-base/modular-components/frontend/tokenizer.md).

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>default</Badge> <Badge intent="note" minimal>fastokens</Badge> <Badge intent="note" minimal>basetenkenizer</Badge></span>

  Environment variable: `DYN_TOKENIZER`
</ParamField>

<ParamField path="--tokenizer-fallback / --no-tokenizer-fallback" type="boolean" default="true">
  Fall back to HuggingFace when `fastokens` or `basetenkenizer` cannot load the model tokenizer. Use
  `--no-tokenizer-fallback` to fail model initialization instead. In dynamic mode, discovery retries
  the load while the frontend continues running.

  <Warning>
    Automatic tokenizer fallback is deprecated and will be disabled by default in a future release.
    Set `--no-tokenizer-fallback` to adopt the future behavior now.
  </Warning>

  Environment variable: `DYN_TOKENIZER_FALLBACK`
</ParamField>

## Experimental

### Python route extensions

<ParamField path="--frontend-route-extension" type="string" default="[]">
  Load a trusted HTTP route provider by a name registered in the `dynamo.frontend.routes` entry-point
  group or by an importable `module:function` path. Repeat the option to load multiple providers.
  Providers can add static-path routes but cannot override built-in routes; invalid or duplicate
  routes fail startup. Extensions apply only to the HTTP frontend. See
  [Python Route Extensions](../../developer-guide/knowledge-base/modular-components/frontend/python-route-extensions.md) for a packaged and direct-load example.

  Environment variable: `DYN_FRONTEND_ROUTE_EXTENSIONS` accepts whitespace-separated values.
</ParamField>

#### Handler contract

- **Provider resolution:** A registered `dynamo.frontend.routes` entry-point name takes precedence.
  If no registered name matches, a value containing `:` is resolved as `module:function`. Unknown
  names fail startup and report the available registered extensions.
- **Provider return:** The provider callable returns one `FrontendRoute` or an iterable of routes.
- **Route shape:** `FrontendRoute(method, path, handler, timeout_s=30.0, max_body_bytes=65536)`.
  The method is `GET`, `POST`, `PUT`, `PATCH`, or `DELETE`, and the path is static. Path
  parameters, wildcards, other methods, and duplicates of a built-in method and path are rejected.
- **Handler signature:** `handler(ctx: FrontendExtensionContext)` returns a JSON-serializable body
  for HTTP 200, or `FrontendResponse(status_code, body)` to override the status code. The handler can
  be an `async def`, which runs on the Frontend's event loop.
- **Request data:** `FrontendExtensionContext` exposes the request `body` (`bytes`), the request
  `headers` (a `dict` with lower-case names), and the Frontend's `DistributedRuntime` as `runtime`.
- **Live state:** `FrontendExtensionContext` exposes `is_ready()`, `is_cancelled()`,
  `has_any_ready_model()`, `is_model_ready_to_serve(name)`, `model_display_names()`, and
  `serving_ready_display_names()`.
- **Execution limits:** A handler that exceeds its route's `timeout_s` returns 503. A request body
  over the route's `max_body_bytes` returns 413. A route with 64 calls in flight, or a full handler
  pool, rejects new requests with the configured overload status code, 529 by default. See
  [Handler limits](../../developer-guide/knowledge-base/modular-components/frontend/python-route-extensions.md#handler-limits)
  for the full rules.
- **Multiple providers:** Repeating the CLI option or listing whitespace-separated environment
  values loads multiple providers. Duplicate provider names are de-duplicated.

### Direct engine mode

In direct mode the frontend dials inference engines over their native gRPC API. The engines run with
no Dynamo sidecar beside them, and the frontend needs no discovery service. For SGLang engines,
routing, disaggregated prefill and decode serving, and request migration work as they do with
sidecars. For the limits, see
the [sidecar support notes](https://github.com/ai-dynamo/dynamo/blob/main/lib/sidecar/SUPPORT_NOTES.md).

<ParamField path="--direct" type="boolean" default="false">
  Serve the engines listed with `--engine-url` instead of discovering Dynamo workers. Requires at
  least one `--engine-url`. Direct mode applies only to the HTTP frontend, so it can't be combined
  with `--interactive` or `--kserve-grpc-server`. The frontend uses in-process discovery, so
  `--discovery-backend` is ignored.

  Environment variable: `DYN_DIRECT`
</ParamField>

<ParamField path="--direct-backend" type="string" default="sglang">
  Engine type behind `--engine-url`: `sglang` or the experimental `policy-scheduler` described
  below, which Dynamo ships, or an engine type that a custom image adds through the engine
  catalog. The default `sglang` connects to SGLang's Rust server (`SGLANG_RUST_SERVER=1`, v0.5.23
  or later) started with `--grpc-port` and `--incremental-streaming-output`. SGLang defaults to
  cumulative output, and the frontend does not serve an engine that reports it. Direct mode does
  not accept the other engines that have a sidecar (LPX, Triton, TensorRT-LLM, and vLLM). An
  unknown type fails startup with the list of accepted ones.

  ```bash
  SGLANG_RUST_SERVER=1 python -m sglang.launch_server --model-path Qwen/Qwen3-0.6B \
    --grpc-port 30001 --incremental-streaming-output
  python -m dynamo.frontend --direct --engine-url grpc://127.0.0.1:30001
  ```

  The experimental `policy-scheduler` plugin serves OpenPI clients at
  `/v1/realtime/robot/openpi?model=<name>`. Each `--engine-url` is one replica implementing
  `robotics.scheduler.v1.PolicyScheduler` over plaintext gRPC and registers under the model name
  it returns from its `Describe` RPC. Replicas that report the same name serve one policy.
  Replicas that report different names are separate policies, and a client must then name one
  with `?model=<name>`. `--model-name` (or `DYN_MODEL_NAME`) does not apply to this backend and
  fails at startup. Keep a stateful episode on one connection. Each connection allows four
  outstanding scheduler calls and limits incoming WebSocket messages to 16 MiB. This backend
  supports `--router-mode round-robin` (the default), `random`, or `least-loaded`; any other
  router mode fails at startup.

  ```bash
  python -m dynamo.frontend --direct --direct-backend policy-scheduler \
    --engine-url grpc://127.0.0.1:50051 --router-mode least-loaded
  ```

  The server sends MessagePack metadata first. A stock client can send an observation map
  and receive the policy's packed action. To supply scheduling fields, send a MessagePack
  array containing
  `["predict/1", request_id, robot, episode, tick, remaining_ms, observation, client_rtt_ms, replan_interval_ms]`.
  Use strings for the IDs, an increasing unsigned integer for the tick, a remaining handoff
  budget in milliseconds (or nil for the scheduler default), and a binary MessagePack
  observation. The last two elements are optional: the round-trip latency the client measured
  and the robot's replan period, each an unsigned integer of milliseconds or nil. Omit both, or
  only the last. The frontend forwards them to the scheduler as it received them. A request
  with no budget, which includes every stock request, fails with `deadline_exceeded` when the
  scheduler has not replied within 30 seconds.
  The reply is `["result/1", request_id, status, action]`. Status is `ok`,
  `busy`, `deadline_exceeded`, `superseded`, `invalid_argument`, or `unavailable`, and an
  error reply has an empty action. A stock client instead receives a text frame naming the
  status, which the OpenPI client raises as a server error. The connection stays open after
  either error. The robot decides
  whether the episode and ticks are still current when it applies a chunk.

  The frontend forwards the `robot`, `episode`, and `tick` of a tagged request to the
  scheduler as the client sent them, and it does not authenticate clients. One client can
  therefore use another robot's IDs, so serve this route only to clients you trust.

  The frontend checks each replica about once a second; a check waits up to 2 seconds for a
  replica that does not answer. A replica that fails a check refuses new sessions until it passes
  one. A connection routed to it is closed with WebSocket code 1011, and the client should open
  a new one. After a refusal the router sends that replica no new session for up to
  `DYN_RUNTIME_INHIBITED_DURATION_SECS` (5 seconds by default; see
  [Runtime Configuration](runtime-configuration.mdx)). When a replica fails three checks in a
  row (3 to 9 seconds), the frontend withdraws that replica and closes its open sessions with
  WebSocket code 1012. It then probes that replica again after a delay of 1 to 30 seconds and
  serves it again once it answers.

  Environment variable: `DYN_DIRECT_BACKEND`
</ParamField>

<ParamField path="--engine-url" type="string" default="[]">
  gRPC endpoint of one engine, as `host:port`, `http://host:port`, or `grpc://host:port`. Repeat the
  option to list several engines. For `sglang`, list one URL per SGLang node: each of a data-parallel node's
  gRPC listeners reports the whole node, so listing two of them serves the node twice. Each SGLang engine reports its own role (aggregated, prefill, or decode), model, and
  parsers, so aggregated and disaggregated deployments are listed the same way. For
  `policy-scheduler`, list one URL per scheduler replica; each replica registers its own endpoint
  under the model name it reports from `Describe`.
  Requires `--direct`.

  Environment variable: `DYN_ENGINE_URLS` accepts whitespace-separated values. `--engine-url` on the
  command line replaces them.
</ParamField>

### Other experimental options

The `dynamo` chat processor runs Rust parsing in the frontend; workers publish parser choices through `--dyn-tool-call-parser` and `--dyn-reasoning-parser`. See [Parser Generation Routing](../../use-cases/tool-calling-and-reasoning/troubleshooting-tool-calls.md#parser-generation-routing) for `DYN_PARSER_VERSION`, aliases, fallback, and migration settings.

<ParamField path="--dyn-chat-processor" type="string" default="dynamo">
  Chat processor. See [Chat Processors](../../use-cases/tool-calling-and-reasoning/chat-processors.mdx) for how this combines with the parser flags.
  Any value other than `dynamo`, `vllm` or `sglang` loads a [custom chat processor](../../developer-guide/knowledge-base/modular-components/frontend/custom-chat-processors.md):
  a name registered in the `dynamo.frontend.chat_processors` entry-point group, or a `module:function` path.

  The `sglang` processor can use SGLang's native recipe output parser for DeepSeek V4 and V4.1.
  This requires the [DeepSeek recipe prompt encoder](../../developer-guide/knowledge-base/modular-components/backends/sglang/chat-processor.md#deepseek-prompt-encoding) and an SGLang build that provides `sglang.srt.parser.deepseek_recipe_output`.
  If the request uses a different prompt encoder or the output parser module is absent, the processor uses its generic output parsers.
  For V4, set `--reasoning-parser deepseek-v4` or `--tool-call-parser deepseekv4`.
  For V4.1, set `--reasoning-parser deepseek-v41` or `--tool-call-parser deepseekv41`.
  Set at least one of these flags. Each configured parser must match the checkpoint.

  Recipe parsing preserves whitespace and numeric literals in tool arguments.
  [Structural tags](../../use-cases/tool-calling-and-reasoning/structural-tag.md) are enabled by default.
  On the native recipe path, `tool_choice: "required"` and named tool choices use the recipe parser
  when Dynamo applies a structural tag to the request.
  These tool choices use the JSON tool-call fallback when a tag is unavailable or when you set
  `--dyn-structural-tag false` on the worker.

  When JSON guided decoding does not require a reasoning phase first, the processor returns
  the JSON in `content`, even when thinking is enabled.
  Tool-call arguments stream incrementally. If the request is cancelled mid-call, fragments already
  sent remain visible, and the response ends without completing the pending call or reporting
  `tool_calls` as the finish reason.

  Environment variable: `DYN_CHAT_PROCESSOR`
</ParamField>

<ParamField path="--isolate-tool-call-markers" type="boolean" default="false">
  Tokenize message content that contains the tool-call parser's delimiters (for example a literal `<tool_call>` inside a tool result) as plain sub-words, so the model cannot copy a delimiter token out of untrusted input and have it parsed as a real tool call. Requires `--dyn-chat-processor=sglang`. Requests the option cannot encode safely are rejected, and the native DeepSeek-V4 and Kimi K3 encoders do not support it; see [Echoed delimiters](../../developer-guide/knowledge-base/modular-components/backends/sglang/chat-processor.md#echoed-delimiters) for the cases.

  Environment variable: `DYN_ISOLATE_TOOL_CALL_MARKERS`
</ParamField>

These overrides apply to every token-input chat model the native Dynamo frontend discovers,
including its LoRA views. The `vllm` chat processor uses its own parser options.

| CLI option | Environment variable | Default when both are unset |
| --- | --- | --- |
| `--tool-call-parser` | `DYN_TOOL_CALL_PARSER` | Parser from the worker's model card |
| `--reasoning-parser` | `DYN_REASONING_PARSER` | Parser from the worker's model card |

Explicit CLI values take precedence over environment variables. The resolved frontend overrides
appear in the `config` section of `--dump-config-to` output. Workers read the same
environment variables for `--dyn-tool-call-parser` and `--dyn-reasoning-parser`, so
a shared environment sets defaults for both the frontend and worker.

<ParamField path="--dyn-chat-processor-config" type="string (JSON object)">
  Settings passed to a custom chat processor. Rejected with the built-in processors.

  Environment variable: `DYN_CHAT_PROCESSOR_CONFIG`
</ParamField>

<ParamField path="--dyn-debug-perf" type="boolean" default="false">
  Log in-flight request count and preprocessing/post-processing timing (sglang processor only).

  Environment variable: `DYN_DEBUG_PERF`
</ParamField>

<ParamField path="--dyn-preprocess-workers" type="integer" default="auto for SGLang; 0 otherwise">
  Experimental. For the SGLang processor, the default is `min(2, max(0, available CPUs - 1))`,
  where available CPUs account for process affinity and visible cgroup CPU quotas. The automatic
  count applies to each model's preprocessing pool, just like an explicit value. With multiple
  models, the total number of workers grows with the model count and can exceed the available CPU
  count. Set `0` to run preprocessing on the main event loop. Nonzero values are supported only
  with the SGLang processor.

  Environment variable: `DYN_PREPROCESS_WORKERS`
</ParamField>

<ParamField path="-i / --interactive" type="boolean" default="false">
  Interactive text chat mode.

  Environment variable: `DYN_INTERACTIVE`
</ParamField>

## Host memory allocator

The Dynamo Python extension (`dynamo._core`) uses a built-in jemalloc for every Rust allocation, in
the frontend and in every other process that imports it. CPython and C libraries keep the system
allocator. `DYN_FRONTEND_JEMALLOC` is no longer read.

jemalloc cannot be turned off at runtime. To use the system allocator, for example to heap-profile
Rust allocations with a preloaded jemalloc, build without the default `jemalloc` feature and
re-enable the other defaults (currently `custom-policy` and `custom-engine`):
`maturin build --no-default-features --features custom-policy,custom-engine`. musl and Windows
(MSVC) builds always use the system allocator.

| Option | Value | Effect |
|---|---|---|
| `background_thread` | `true` | Returns unused pages to the operating system on a schedule, even while idle. A process runs one such thread (`jemalloc_bg_thd`), up to four under load. Not set on macOS. |
| `dirty_decay_ms` | `10000` | Unused pages are returned over about 10 seconds. |
| `muzzy_decay_ms` | `0` | Pages are released outright, not through `MADV_FREE`, which would keep them counted as resident. |
| `narenas` | `16` | Caps arenas. The default is four per CPU in the affinity mask, which a Kubernetes CPU limit alone does not shrink. |

<ParamField path="_RJEM_MALLOC_CONF" type="string" default="the built-in options above">
  Overrides individual built-in options, for example to return pages sooner:

  ```bash
  export _RJEM_MALLOC_CONF="dirty_decay_ms:1000"
  ```

  See [Bound frontend host memory growth](../../kubernetes/operations/performance-tuning.md#bound-frontend-host-memory-growth)
  to measure the effect.
</ParamField>

<ParamField path="LD_PRELOAD" type="string" default="unset">
  Optional. Preloads a separate jemalloc, configured by `MALLOC_CONF`, for CPython and C
  allocations; the built-in allocator is unaffected. The vLLM, SGLang, TensorRT-LLM, and frontend
  images ship `libjemalloc2` from v1.6.0, and `--framework dynamo` images from v1.3.0.

  ```bash
  export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2    # x86_64
  export LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libjemalloc.so.2   # arm64
  ```

  The TensorRT-LLM image already sets `LD_PRELOAD` (`/opt/dynamo/libstdc++.so.6` and its bundled
  `libnixl.so`): prepend jemalloc to that list instead of replacing it, writing the full list out in
  a Kubernetes manifest.
</ParamField>

## HTTP endpoints

The frontend exposes the following HTTP endpoints.

### OpenAI-compatible

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/v1/chat/completions` | Chat completions (streaming and non-streaming) |
| `POST` | `/v1/completions` | Text completions |
| `POST` | `/v1/embeddings` | Embeddings (text, token IDs, or multimodal `messages` on vLLM workers) |
| `POST` | `/v1/responses` | Responses API |
| `POST` | `/v1/responses/input_tokens` | Estimated input token count for the Responses API |
| `POST` | `/v1/images/generations` | Image generation; the response carries [image accounting](../../developer-guide/additional-resources/nvidia-request-extensions-nvext.md#image-accounting) |
| `POST` | `/v1/images/edits` | Image editing; see [Image API Compatibility](#image-api-compatibility) |
| `POST` | `/v1/videos` | Alias for `/v1/videos/sync` |
| `POST` | `/v1/videos/sync` | Synchronous video generation with a single JSON response by default |
| `POST` | `/v1/videos/stream` | Experimental Motion JPEG (MJPEG) streaming for workers that emit JPEG frames |
| `GET` | `/v1/models` | List available models |

Set `"stream": true` in a request to `/v1/videos` or `/v1/videos/sync` to receive
worker responses as Server-Sent Events (SSE).

`POST /v1/responses` rejects duplicate JSON object fields in the request body
with HTTP 400 before dispatching generation. Send each field once, including
fields inside nested objects.

For text-only conversations served by the Rust chat processor, set
`truncation: "auto"` to allow Dynamo to drop older turns when the rendered
prompt and the requested `max_output_tokens` exceed the model's token budget.
Dynamo retains the leading instructions, the last user message, and any plain
assistant text that follows it. If you omit `max_output_tokens`, Dynamo leaves
room for at least one output token.

The model must publish a token budget with frontend prompt overflow checks
enabled (`reject_prompt_overflow=true`). SGLang's `allow_auto_truncate`
setting delegates prompt overflow to SGLang.

Tool history, multimodal input, system or developer messages after the first
user message, and assistant history with phase tags follow the model's existing
overflow behavior.

### Request watermarking

On `/v1/chat/completions` and `/v1/completions`, set the top-level field
`"watermarking": true` to request watermarking or `"watermarking": false` to opt out
when the engine permits it. Omit the field or send `null` to use the engine default.
The engine controls the algorithm, keys, and enforcement.

**Rolling upgrades.** Omit `watermarking` or send `null` until all Dynamo workers
serving the model have been upgraded. Older workers may ignore an explicit
`true` or `false` value or raise a `TypeError`.

| Updated Dynamo worker | Handling of explicit overrides |
| --- | --- |
| vLLM Python worker (excluding vLLM-Omni) | `SamplingParams.watermarking` |
| vLLM gRPC sidecar | `GenerateRequest.watermarking` |
| SGLang Python worker | `SamplingParams.watermark.enabled` |
| TensorRT-LLM Python worker | Sets `SamplingParams.watermarking` or returns `InvalidArgument` if the installed TensorRT-LLM version lacks that field. |
| SGLang gRPC, TensorRT-LLM gRPC, LPX, and TileRT sidecars | Return `InvalidArgument` for either explicit value. |
| TokenSpeed Python worker | Returns `InvalidArgument` for either explicit value. |

SGLang 1.0.0 rejects `--enable-watermark` when combined with its Rust server
(which the gRPC sidecar requires) or with disaggregated prefill and decode.

### Log-probability limits

`top_logprobs` on `/v1/chat/completions` and `/v1/responses`, and `logprobs` on
`/v1/completions`, accept counts from 0 to 20 by default. A worker can publish
its engine's own limit as `max_logprobs` in the model's runtime data, and the
frontend then uses that limit for the model, whether it is above or below 20:

- `/v1/chat/completions` and `/v1/completions` return `400` for a larger count.
- `/v1/responses` lowers a larger count to the limit and reports the lowered
  value in the response.

The frontend uses the smallest limit among the model's workers, and a worker
that publishes none counts as 20. The request fields are 8-bit, so the frontend
rejects a count above 255 when it parses the request, whatever the workers
publish.

The vLLM worker (`dynamo.vllm`) publishes the engine's `--max-logprobs`. With
`--max-logprobs -1` (no cap) the frontend accepts up to 255 entries per token,
and response size grows with the count. Other workers publish no limit. To
publish one from a custom backend, see
[Writing unified backends](../../developer-guide/advanced-customizations/writing-custom-backends/writing-unified-backends.md).

### Image API Compatibility

**Experimental.** Image editing requires a backend and model that support
reference-image conditioning.

| Endpoint | Request contract | Support |
|---|---|---|
| `POST /v1/images/generations` | JSON with a text `prompt`; optional `input_reference` | Supported |
| `POST /v1/images/edits` | Multipart files or JSON references, with a required `prompt` | Supported |
| `POST /v1/images/variations` | Legacy image-variation API | Unsupported |

Reference-capable models can also perform edits through the generations JSON
endpoint. The variations endpoint returns HTTP 404; OpenAI has
[deprecated it](https://developers.openai.com/api/reference/resources/images/methods/create_variation).
Use `/v1/images/edits` for prompt-guided variations.

- Multipart: upload PNG, JPEG, or WebP using `image`, or repeat `image` or
  `image[]` for multiple files. Choose one name per request; preserve part order.
- JSON: `input_reference` accepts an HTTP(S) URL, a base64 data URL, or an ordered
  array of those strings.

See the [Image Edits API](../api/image-edits.mdx) for build requirements,
accepted fields, limits, errors, and rolling upgrades, and
[Create a Variation with Image Edits](../../use-cases/diffusion/workflows/text-to-image.md#create-a-variation-with-image-edits)
for a reference-image-plus-prompt example.

### Anthropic

The Anthropic Messages API is available by default for chat models.

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/v1/messages` | Anthropic Messages API |
| `POST` | `/v1/messages/count_tokens` | Token counting for the Anthropic API |

With a V2 unified parser that provides per-call completion evidence, streaming responses release
completed tool blocks in call order once the identity is available and the arguments form a valid
JSON object. This lets clients receive a completed call while later calls are still generating.
V1 parsers, including those selected with `DYN_PARSER_VERSION=1`, retain the finish-reason or
end-of-stream fallback. Calls whose argument string remains empty wait until end of stream,
even if the parser reports completion.

Responses from the Messages handlers, including request parsing and validation errors, return
the assigned request ID in the `request-id` response header. HTTP errors from these handlers
use the [Anthropic error envelope](https://platform.claude.com/docs/en/api/errors), including
the same ID in `request_id`. Malformed JSON, invalid request shapes, and missing or incorrect
JSON content types return HTTP 400. Requests exceeding `DYN_HTTP_BODY_LIMIT_MB` return HTTP
413 with `request_too_large`; the default is 64 MiB.

Before conversion, the frontend validates these
[Messages request fields](https://platform.claude.com/docs/en/api/http/messages/create):

- `tool_choice.type` selects `auto`, `any`, `none`, or `tool`. Only `tool` accepts and requires
  a nonempty `name`. `disable_parallel_tool_use` must be a boolean and is unavailable with `none`.
- `system` accepts a string or text blocks, each with `type: "text"` and nonempty string `text`.
- `metadata` accepts an object; `user_id`, when supplied, accepts a string of at most 512
  characters or `null`.
- `thinking.type: "enabled"` requires an integer `budget_tokens` of at least 1,024 and less
  than `max_tokens`, except when `anthropic-beta` includes
  `interleaved-thinking-2025-05-14`. Budgets are invalid with `disabled`, `adaptive`,
  or `between_tools`. `between_tools` is accepted without enabling thinking before the first tool.
- `top_k` must fit the backend's signed 32-bit field (at most 2,147,483,647).
- `thread` ([message threads](https://platform.claude.com/docs/en/build-with-claude/message-threads))
  is refused with `error.details.error_code: "thread_unsupported_request"`: the frontend keeps no
  conversation between requests, so send the full conversation without `thread`. The Anthropic
  SDK tool runner does so on that code, as does the thread helper with
  `unsupported_request_behavior: "continue_unthreaded"`.

For `system`, `metadata`, `tool_choice`, `thinking`, and `thread`, `null` is treated as omission.

### Infrastructure

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Health check |
| `GET` | `/live` | Liveness check |
| `GET` | `/metrics` | Prometheus metrics |
| `GET` | `/openapi.json` | OpenAPI specification |
| `GET` | `/docs` | Swagger UI |

### Admin

Admin routes are off by default and are served on a separate listener (`127.0.0.1:8002` by
default), never on the inference port. They have no authentication; see
[Secure Deployment Guidelines](../../developer-guide/security/secure-deployment-guidelines.md#frontend-extensions-and-admin-api).
When frontend TLS is configured, the admin listener uses the same certificate and client CA
settings, so call it with `https://`. The inference port's `/openapi.json` does not list these
routes; `generate-frontend-openapi` does.

| Method | Path | Description |
|--------|------|-------------|
| `GET`, `PATCH` | `/router_policy` | Get or update worker-selection parameters of a router instance |
| `GET`, `POST` | `/router_policy/busy_threshold` | Get or set busy thresholds for a discovered model |
| `POST` | `/busy_threshold` | Set independently enabled busy thresholds for a discovered model |
| `GET` | `/busy_threshold` | Get stored busy thresholds |

<ParamField path="DYN_ENABLE_FRONTEND_ADMIN_API" type="boolean" default="false">
  When truthy (`1`, `true`, `yes`, or `on`), the frontend starts the admin listener and serves the
  routes above.
</ParamField>

<ParamField path="DYN_FRONTEND_ADMIN_HOST" type="string" default="127.0.0.1">
  Address the admin listener binds to. If you widen it, restrict the admin port at the network
  boundary.
</ParamField>

<ParamField path="DYN_FRONTEND_ADMIN_PORT" type="integer" default="8002">
  Port of the admin listener. When the admin API is enabled and the port cannot be bound, the
  frontend fails to start. A value that is not a valid port number falls back to `8002`.
</ParamField>

`POST /busy_threshold` accepts `model` plus any of `active_decode_blocks_threshold`,
`active_prefill_tokens_threshold`, and `active_prefill_tokens_threshold_frac`. A numeric field enables
only that check. The router reevaluates workers on the next worker-load or runtime-configuration
update, or with `--router-mode kv` at the next worker selection; the call does not synchronously
recompute the busy set and does not change startup-only router options such as `--router-mode kv` or
`--router-track-output-blocks`.

#### Router policy updates

**Experimental.** `/router_policy` changes one router instance's worker-selection parameters without a restart; `/router_policy/busy_threshold` changes the busy thresholds of every worker set for a model in this frontend.

`GET /router_policy?model=<name>` lists router instances. Each entry has `router_id`, `model`, `namespace`, `component`, `endpoint`, `worker_type` and `configuration`, which holds a `revision` and the resolved `parameters`. A null `configuration` means the policy does not support runtime updates. Non-KV routers are not listed, and routers that have stopped or do not answer within five seconds are left out.

`PATCH /router_policy` takes `router_id`, `expected_revision`, and either `parameters` or `reset: true`. The default policy accepts finite, non-negative `overlap_score_credit`, `overlap_score_credit_decay`, `prefill_load_scale`, `decode_active_request_weight`, `host_cache_hit_weight`, `disk_cache_hit_weight`, `shared_cache_multiplier` and `router_temperature`.

- Omitted parameters keep their values, `null` restores a parameter's startup value, and `reset: true` restores all of them. Each success advances the revision and returns the target and its applied configuration.
- The new scorer applies between routing decisions. Requests that already have a worker keep it; later selections, including queued requests, use the new values. The queue, KV index, active bookings, host-owned load accounting and queue settings do not change.
- An update cannot add worker signals the router was not started with. Any nonzero device, host, disk or shared-cache weight needs cache inputs, so a cache-free router rejects it without advancing its revision. Under `kvcr`, a nonzero `shared_cache_multiplier` also needs KV copy inputs. A router with cache inputs can set device credit to zero and keep another tier, and can later restore a weight it set to zero.
- Load-only configurations start with zero effective cache weights unless policy parameters enable a tier, and plain disaggregated decode resolves all four cache weights to zero. Snapshots and resets use these effective values.

| Status | Meaning |
|---|---|
| `200` | The query succeeded, or the whole update was applied. |
| `400` | Invalid JSON or query, an empty patch, or both `reset` and `parameters`. |
| `404` | Unknown or expired router ID. |
| `409` | `expected_revision` does not match. Query again before retrying. |
| `413` | Body over 16 KiB. |
| `415` | Body not sent as `application/json`. |
| `422` | Unknown field, missing revision, unsupported policy, unknown parameter, invalid value, or a change that needs unavailable signals. Nothing changes. |
| `503` | The router stopped or did not answer within five seconds. Query before retrying. |

`/router_policy/busy_threshold` takes `model` and any of `active_decode_blocks_threshold` (KV block utilization, 0 to 1), `active_prefill_tokens_threshold` (a non-negative integer) and `active_prefill_tokens_threshold_frac` (a finite, non-negative fraction of `max_num_batched_tokens`). `GET` lists the values. A `POST` with only `model` queries that model; omitted or null fields keep their values, and the response returns all three. An undiscovered model returns 404, an invalid range 400 and a wrong type 422, without changes. In `--router-mode direct` the frontend ignores busy thresholds, so a write returns 409. The older `/busy_threshold` routes share the same state, keep their model scope, and have no revision or reset. Updating thresholds and selection parameters together is not atomic.

Updates are per process and not saved. A rebuilt router gets a new ID and its startup values, so a controller must call each frontend replica directly and reapply its settings; a load-balanced request updates only one replica. With the default loopback bind, the port is reachable only inside the pod or through `kubectl port-forward`; an out-of-pod controller needs `DYN_FRONTEND_ADMIN_HOST` set to a reachable address, such as the pod IP, and a network policy that limits the port to that controller. The standalone Python router has no HTTP API; Rust hosts can use `KvRouter::policy_control()` or `LocalScheduler::policy_control()` for the same control handle.

### Frontend feature switches

Environment variables controlling frontend extensions and protocol admission. The variables below
are disabled by default unless their entry says otherwise. Truthy values are `1`, `true`, `yes`,
or `on`, case-insensitive.

<ParamField path="DYN_IGNORE_OPENAI_FE_UNSUPPORTED_FIELDS" type="boolean" default="false">
  When truthy, `/v1/chat/completions` and `/v1/completions` ignore and drop unknown top-level
  request fields instead of rejecting the request. This does not forward arbitrary fields to a
  backend. Named passthrough fields remain subject to their normal validation and handling.
</ParamField>

<ParamField path="DYN_DISABLE_OPENAI_STRICT_SCHEMA_VALIDATION" type="boolean" default="false">
  When truthy, the frontend skips Dynamo's preflight validation of function parameter schemas
  with explicit `strict: true`. This applies to `/v1/chat/completions`, `/v1/responses` (including
  namespace tools), and strict tools converted from `/v1/messages`. The setting affects all
  models served by the frontend process. The value is captured during HTTP frontend startup;
  restart the process after changing it. Use this compatibility mode for legacy requests
  accepted before strict-schema preflight was introduced, including schemas with optional
  properties, open objects, or `oneOf`. Submitted schemas and `strict` declarations remain
  unchanged. The preflight's schema structure, reference, depth, and size checks are skipped;
  basic tool validation and HTTP body limits remain active. This does not disable
  structured-output guidance or downstream
  processor and backend checks, so a schema can still fail later in the request pipeline.
</ParamField>

<ParamField path="DYN_DISABLE_FRONTEND_NVEXT" type="boolean" default="false">
  When truthy, the frontend drops all request NvExt fields except `cache_salt` on
  `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, and `/v1/messages`; ignores the
  `x-dynamo-worker-instance-id`, `x-dynamo-prefill-instance-id`, `x-dynamo-dp-rank`,
  `x-dynamo-prefill-dp-rank`, `x-dynamo-request-priority`,
  `x-dynamo-request-strict-priority`, and `x-dynamo-elapsed-since-arrival-ms` routing headers and their compatibility aliases; and ignores
  the response-side `nvext.extra_fields` opt-in. Cache isolation remains active. The frontend
  continues to use non-empty `nvext.cache_salt` and `x-tenant-id` values on these four endpoint
  groups. Top-level cache salts remain active on chat completions, completions, classify, and
  pooling. On embeddings, classify, and pooling, the switch only drops legacy NvExt annotations;
  these endpoints do not use `x-tenant-id` or `x-dynamo-*` routing headers in either mode.
</ParamField>

<ParamField path="DYN_REQUEST_CONTROL_TOKENS_AS_TEXT" type="boolean" default="true">
  Enabled by default with `--dyn-chat-processor dynamo`. In Jinja chat templates, Dynamo treats
  recognized control-token spellings in messages, tool definitions, and `response_format` values
  as ordinary text. A template can still interpret markers it reads from assistant history.
  A trailing marker prefix can cause the renderer to split a prompt into segments even
  without a complete marker spelling. A template that transforms protected text can cause
  the request to fail.

  Set the variable to `0`, `false`, `off`, or `no` to opt out for non-Harmony templates. Harmony
  templates, such as the gpt-oss template, always apply their control-token protection. An unset
  or blank value leaves protection enabled. Dynamo reads the value when the frontend process
  builds its first prompt formatter. Restart the process after changing the setting.
</ParamField>

<ParamField path="DYN_KIMI_K3_TOOL_CALL_STREAMING" type="boolean" default="false">
  Streams native Kimi K3 tool-call fragments as they arrive, before the parser confirms the call is complete. This can expose a partial call that is later abandoned. Because emitted fragments cannot be retracted, a retry may appear beside the abandoned call and the final `finish_reason` can vary with chunk boundaries. With `parallel_tool_calls: false`, the retry can be dropped; requests using `allowed_tools` can reject the provisional call. Leave unset for the default behavior: with parser v2, each call is buffered until it's complete and abandoned calls are dropped. While this option is off, Kimi K3 streams get a 15-second SSE heartbeat even when `DYN_HTTP_SSE_KEEP_ALIVE_INTERVAL_MS` is unset, so a long buffered call doesn't hit a proxy idle timeout. Accepts `1`, `true`, `on`, or `yes` to enable; values are trimmed and case-insensitive.
</ParamField>

### NUL characters in tool output

If rendering a tool result would leave a NUL in the chat prompt, the Rust chat preprocessor
shows that character to the model as the six printable characters `\u0000`. It doubles existing backslashes in
the affected text string. Other text and image blocks retain their original contents.
This behavior applies with either control-token setting. The frontend rejects a NUL
that remains in the rendered chat prompt before tokenization.


### Media refusal for text-only models

A frontend that serves text-only models can refuse media before routing. A refused request never reaches a worker, and a streaming client receives the HTTP status instead of a `200` followed by an error event. Readiness checks on the OpenAI endpoints still take precedence.

When `--reject-media` is off, the frontend replaces each image with the text
`[image omitted]` if the deployment handling the request doesn't accept images.
A deployment doesn't accept images when its workers, and its prefill and encoder
workers if it has them, all publish a `supported_input_modalities` list that is
non-empty and contains only `text`, `audio`, or `video`. If any of them accepts
images, or doesn't publish a valid list, the image is sent unchanged. Today, only
TensorRT-LLM workers served through the Dynamo sidecar publish this list; built-in
vLLM and SGLang workers always receive images.

The decision is made per request, for the deployment the request is routed to.
If the same model name is served by a text-only deployment and an image-capable
one, requests routed to the text-only deployment have their images replaced and
the others don't. Identical requests can therefore be answered with or without
their images.

<Warning>
The frontend doesn't tell the client that an image was replaced: the response
succeeds normally, with no header or response field indicating replacement.
If clients need to know, enable `--reject-media` so image requests fail with an
explicit status.
</Warning>

At debug log level, the frontend records the model name and number of replaced
images. Image replacement doesn't emit a dedicated metric.

Replacement applies to:

- `/v1/chat/completions`: image URL parts in user and tool messages, including UUID-only references.
- `/v1/responses`: `input_image` parts in user messages and function-call outputs, including `file_id` references.
- `/v1/messages`: image blocks, including images inside `tool_result` content.

Surrounding text and message order are unchanged. Replaced images are not downloaded
or decoded, so an unreachable image URL doesn't cause an error.
`/v1/messages/count_tokens` counts the original images, so it can report more tokens
than a text-only deployment uses. Audio and video inputs are not replaced.
Image-generation endpoints are unchanged.
To reject images instead of replacing them, enable `--reject-media` below.

<ParamField path="--reject-media" type="boolean" default="false">
  Refuse media in the original request, including earlier turns, before conversion or
  deployment selection. Rejection takes precedence over image replacement:

  - `/v1/chat/completions`: image, video, and audio URL parts, plus inline `input_audio`.
  - `/v1/responses`: `input_image` parts, including `file_id` references, system/developer messages, assistant history, and function-call outputs. Audio and video input parts are not accepted by the Responses request schema.
  - `/v1/messages`: image blocks with base64 or URL sources, including images inside `tool_result` content.

  Refusals are counted with `error_type="unsupported_modality"` on `dynamo_frontend_requests_total`, apart from validation and overload errors.

  Environment variable: `DYN_REJECT_MEDIA`
</ParamField>

<ParamField path="--reject-media-status-code" type="integer" default="415">
  HTTP status for a request refused by `--reject-media`. Only 4xx and 5xx values are accepted. Set it to a status an upstream gateway fails over on, for example `429`, to have that gateway send media requests to a multimodal model.

  Environment variable: `DYN_REJECT_MEDIA_STATUS_CODE`
</ParamField>

### Endpoint path customization

All endpoint paths can be overridden via environment variables:

| Env Var | Default Path |
|---------|-------------|
| `DYN_HTTP_SVC_CHAT_PATH_ENV` | `/v1/chat/completions` |
| `DYN_HTTP_SVC_CMP_PATH_ENV` | `/v1/completions` |
| `DYN_HTTP_SVC_EMB_PATH_ENV` | `/v1/embeddings` |
| `DYN_HTTP_SVC_RESPONSES_PATH_ENV` | `/v1/responses` |
| `DYN_HTTP_SVC_MODELS_PATH_ENV` | `/v1/models` |
| `DYN_HTTP_SVC_ANTHROPIC_PATH_ENV` | `/v1/messages` |
| `DYN_HTTP_SVC_HEALTH_PATH_ENV` | `/health` |
| `DYN_HTTP_SVC_LIVE_PATH_ENV` | `/live` |
| `DYN_HTTP_SVC_METRICS_PATH_ENV` | `/metrics` |

## Deprecated

<ParamField path="--admission-control" type="string" default="null" deprecated={true}>
  **Deprecated and ignored.** Configure the three busy thresholds directly. The compatibility flag
  and `DYN_ADMISSION_CONTROL` are accepted only so older launch commands continue to start.

  Environment variable: `DYN_ADMISSION_CONTROL`
</ParamField>

<ParamField path="--enable-anthropic-api" type="boolean" default="null" deprecated={true}>
  **Deprecated and ignored.** The Anthropic Messages API is on by default for chat models.
  Both flag forms and the environment variable have no effect and will be removed in v1.9.

  Environment variable: `DYN_ENABLE_ANTHROPIC_API`
</ParamField>

## Related pages

<CardGroup cols={2}>
  <Card title="Runtime Configuration" href="runtime-configuration.mdx" icon="gear">
    Shared Dynamo runtime flags parsed by the frontend and every backend.
  </Card>
  <Card title="Configuration and Tuning" href="../../developer-guide/knowledge-base/modular-components/router/configuration-and-tuning.md" icon="sliders">
    Router cost model and tuning guidance behind the router flags on this page.
  </Card>
  <Card title="KServe gRPC Frontend" href="../../developer-guide/knowledge-base/modular-components/frontend/frontend-guide.md" icon="book">
    KServe gRPC configuration and integration details.
  </Card>
  <Card title="NVIDIA Request Extensions (nvext)" href="../../developer-guide/additional-resources/nvidia-request-extensions-nvext.md" icon="code">
    Custom per-request fields for routing, preprocessing, and response metadata.
  </Card>
</CardGroup>
