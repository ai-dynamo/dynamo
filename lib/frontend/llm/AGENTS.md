# lib/frontend/llm

`dynamo-llm` is the Dynamo frontend crate: it owns the OpenAI, Anthropic, System One, and `/generate` HTTP routes (`http`), the KServe gRPC service (`grpc`), the frontend host that owns the model catalog, the system routes, and the shutdown drain for the HTTP, KServe gRPC, and text inputs (`frontend_input`), the engine/input entrypoints (`entrypoint`), and the frontend serving-load publisher (`frontend_input::frontend_load`).

# Protocol Field Handling

Before changing request or response fields, validation, preprocessing, backend translation, or
response projection, read the
[protocol field handling contract](../../../docs/fern/pages/developer-guide/knowledge-base/modular-components/frontend/protocol-field-handling.md).
Identify every semantic owner and preserve the field's documented end-to-end behavior.

# N-2 Worker / Frontend Compatibility

Assume N-2 mixed-version operation between workers and frontends during rolling
updates. Frontends and workers from the current release and the two immediately
previous releases may coexist in any combination and must interoperate across
the worker/frontend boundary. This includes a single frontend concurrently
discovering worker cards from multiple supported releases for the same logical
deployment or worker set. Differences caused only by supported wire evolution
must remain decodable through the supported boundary normalization and
compatibility shims. Within one WorkerSet, admission requires equal MDC
checksums after that normalization and tokenizer overrides. The first accepted
configuration retains the set while any of its workers remain; a mismatched
newcomer receives no traffic and must not remove healthy serving state.
Equivalent serving behavior or supported wire representations do not grant a
separate exemption from checksum equality. See
[`lib/frontend/discovery/src/AGENTS.md`](../discovery/src/AGENTS.md) for the admission and
succession contract. N-3 and older combinations are unsupported unless a
narrower temporary exception is explicitly documented.

Treat model deployment cards (`dynamo-model-card`), discovery metadata, and
worker/frontend wire formats as cross-process compatibility surfaces, whether
this crate or a crate split out of it owns them. Consider
both age directions: an older worker with a newer frontend and a newer worker
with an older frontend, anywhere within the supported window.

- Normal, default deployment paths should remain operable across the N-2
  compatibility window. Unconditional parsing or discovery failures on those
  paths are generally compatibility bugs.
- Prefer tolerant readers and conservative writers. Accept known legacy fields
  when they are safe to interpret, and continue emitting required legacy fields
  for the supported compatibility window.
- Silent degradation may be acceptable when it is safe and bounded. It must not
  erase an essential capability, violate an invariant, or produce misleading
  state that makes an otherwise valid deployment unusable.
- Conditional failures may be acceptable for explicitly enabled features whose
  semantics cannot be represented safely by the other version. Prefer a
  targeted unsupported-feature error over a generic deserialization failure.

This expectation applies to cross-process worker/frontend wiring, including the
frontend's aggregation of mixed-version worker metadata. It does not establish
a compatibility window for direct worker-to-worker protocols or a general
stability promise for in-process Rust APIs; those are internal unless explicitly
documented otherwise.

Experimental APIs are outside the N-2 window. A type under
`dynamo_frontend_protocols::experimental`, and what a worker of an experimental
model type (`ModelType::Actions`) serves, can change in any release, so a
frontend and a worker must run the same version to use one. A peer older than
the API rejects a model card or a message that carries it. A deployment that
does not use the API must not be affected.

## Compatibility Shims

Keep version-specific compatibility code narrow, close to the wire boundary,
and temporary. Translate legacy input into canonical state immediately, and
derive legacy output from canonical state. Do not plumb legacy fields through
internal APIs, make core logic branch on them, or rely on their presence after
deserialization. When both representations are present, the current
representation is authoritative unless a specific compatibility rule says
otherwise.

Every shim must name its compatibility window and removal condition, for
example:

```rust
// Compatibility with v1.2 workers and frontends during v1.4 rolling upgrades.
// TODO(v1.5): Remove when v1.2 falls outside the N-2 compatibility window.
```

Remove the shim when the corresponding version leaves the supported window;
do not carry compatibility branches forward indefinitely.

# Frontend Serving-Load Metrics

The frontend's request metrics live in `dynamo-metrics`; their rules are in [`../../metrics/AGENTS.md`](../../metrics/AGENTS.md). This crate adapts model cards and discovery into those metrics (`frontend_input/metrics_reg.rs`) and publishes the frame they build for the Pool Relay's `SubscribeServingLoad` (`frontend_input/frontend_load.rs`).

## Decision Cleanup Diagnostics

Report decision cleanup overruns through the request-correlated warning, not a separate metric until a continuous consumer is identified. Preserve the current tracing span when spawning cleanup, and retain admission until local work finishes. Use the warning to investigate overdue cleanup; it does not prove physical GPU settlement. This diagnostic adds no Prometheus series.

## Console Log Drops

`dynamo_frontend_console_log_dropped_lines_total` (counter, experimental) counts console log lines the frontend dropped because stderr was not read fast enough. Console lines reach stderr through a bounded queue (`lib/runtime/src/logging/console_writer.rs`, sized by `DYN_LOGGING_CONSOLE_QUEUE_LINES`), so a slow log reader loses lines instead of blocking requests. `http/service/service_v2.rs` registers the counter with the other async-runtime health metrics, and their sampling loop (`lib/runtime/src/metrics/tokio_perf.rs`) copies the writer's drop count into it. Alert on a nonzero `increase()`: the frontend's logs for that window are incomplete, so give the log reader more throughput or the queue more room. `dynamo_frontend_console_log_queue_depth` (gauge, experimental) is the number of lines queued and not yet written, set by the same sampling loop from the writer's sent and written counts; a depth that stays high warns before drops start, and bounds the lines a kill or crash would lose.
