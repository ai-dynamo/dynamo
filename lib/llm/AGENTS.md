# lib/llm

`dynamo-llm` is the frontend. It owns the OpenAI, Anthropic and System One HTTP service (`http`), the KServe gRPC service (`grpc`), the entrypoint that prepares an engine and runs an input (`entrypoint`), and the frontend serving-load publisher (`frontend_load`). `utils::lora_name_to_id` backs the Python binding of the same name.

Everything else that used to live here is its own workspace crate, and `dynamo-llm` does not re-export any of them:

| Crate | Path | Owns |
|---|---|---|
| `dynamo-discovery` | `lib/discovery` | model catalog (`ModelManager`, `ModelWatcher`, `WorkerSet`, `pipeline`), HiCache shared-cache client, scheduler-load publisher, LoRA gauges |
| `dynamo-router-host` | `lib/router-host` | router request path (`KvRouter`, `RoutingHost`, prefill/encode hops, `role_routing`, `session_affinity`, `migration`, LoRA routing) |
| `dynamo-state-sync` | `lib/state-sync` | router state sync: KV index ingest and recovery, active-sequence replica sync, worker load, KV event-source membership, `runtime_configs` |
| `dynamo-preprocessor` | `lib/preprocessor` | preprocessor (`OpenAIPreprocessor`) and detokenizer (`backend`) |
| `dynamo-telemetry` | `lib/telemetry` | request trace, sinks, replay, and agent context |
| `dynamo-generate-format` | `lib/generate-format` | engine-native `/generate` format contract (`GenerateFormat`) and process-wide registry |
| `dynamo-frontend-protocols` | `lib/frontend-protocols` | OpenAI, Anthropic, tensor, `nvext`, and worker wire types |
| `dynamo-model-card` | `lib/model-card` | model deployment card, runtime config, local model, readiness, and model types |

- The chain is frontend -> discovery -> router-host -> state-sync -> frontend-protocols -> model-card. `dynamo-preprocessor`, `dynamo-telemetry`, and `dynamo-generate-format` sit beside `dynamo-state-sync` above the protocols/metrics/model-card crates. No crate in the table depends on one above it.
- Worker-side code lives in `dynamo-backend-common` (`lib/backend-common`: `admission_gate`, `first_token`, `kv_publisher` including `worker_query_endpoint`) and `dynamo-kv-state-agent` (`lib/kv-state-agent`, linked only by `lib/bindings/python`). `dynamo-llm` depends on `dynamo-backend-common` for the worker entrypoint only; neither depends on `dynamo-llm`.
- Forward-pass metrics publishing lives in `dynamo-fpm` (`lib/fpm`, linked only by `dynamo-mocker-engine` and `lib/bindings/python`, keeping `dynamo-mocker` and `dynamo-telemetry` out of `dynamo-backend-common` and Rust sidecars).
- The mocker runtime engine adapter lives in `dynamo-mocker-engine` (`lib/mocker/engine`), above `dynamo-backend-common`; `dynamo-llm` does not depend on it.
- The Pool Relay lives in `dynamo-pool-relay` (`lib/pool-relay`), above `dynamo-state-sync`; `dynamo-llm` does not depend on it.
- Under all of them: `dynamo-http-server`, `dynamo-metrics`, and `dynamo-error` (`http` feature).
- Check: `cargo tree -e normal -p <crate> | grep 'dynamo-llm '` must print nothing for every crate above, `dynamo-sglang`, `dynamo-vllm`, `dynamo-generate-format-catalog`, the SGLang/vLLM/TRT-LLM/LPX sidecars and mocker servers, and `libdynamo_llm`.

# Protocol Field Handling

Before changing request or response fields, validation, preprocessing, backend translation, or
response projection, read the
[protocol field handling contract](../../docs/fern/pages/developer-guide/knowledge-base/modular-components/frontend/protocol-field-handling.md).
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
[`lib/discovery/src/AGENTS.md`](../discovery/src/AGENTS.md) for the admission and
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

The frontend's request metrics live in `dynamo-metrics`; their rules are in [`../metrics/AGENTS.md`](../metrics/AGENTS.md). This crate adapts model cards and discovery into those metrics (`http/service/metrics.rs`) and publishes the frame they build for the Pool Relay's `SubscribeServingLoad` (`frontend_load.rs`).

## Decision Cleanup Diagnostics

Report decision cleanup overruns through the request-correlated warning, not a separate metric until a continuous consumer is identified. Preserve the current tracing span when spawning cleanup, and retain admission until local work finishes. Use the warning to investigate overdue cleanup; it does not prove physical GPU settlement. This diagnostic adds no Prometheus series.
