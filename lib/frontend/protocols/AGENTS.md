# lib/frontend/protocols

`dynamo-frontend-protocols` owns the messages the Dynamo frontend exchanges with clients and with workers. It defines, validates, converts and aggregates messages; it serves no requests.

## Compatibility

Two rules apply, and a type can be under both.

- **Anything a worker or router sends or receives follows N-2** in both directions (see `lib/frontend/llm/AGENTS.md`). That is everything under `worker`, and also the client request types: a text-input worker and the Triton sidecar deserialize `openai` and `tensor` requests as they are, with `nvext` inside them.
- **Anything a client sends or receives follows the public API**: additive only. Read the [protocol field handling contract](../../../docs/fern/pages/developer-guide/knowledge-base/modular-components/frontend/protocol-field-handling.md) before changing a field.

**`experimental` is exempt from both rules.** A type there has no compatibility guarantee: Dynamo can change or remove it in any release, including its wire format between a frontend and a worker, so a frontend and a worker must run the same version to use it. The N-2 rules in `lib/frontend/llm/AGENTS.md` name this exception. Each experimental API has its own submodule, and `types::experimental` re-exports it, so that code depending on it names it.

| Module | Holds | Other party |
|--------|-------|-------------|
| `openai`, `anthropic`, `tensor`, `nvext`, `codec` | Client requests and responses with their validation, strict schema, tool handling, stream parsing and aggregation; `nvext` is Dynamo's extension field and the header policy that fills it | Clients, and the workers that receive the request types |
| `worker` | The frontend-to-worker contract: `PreprocessedRequest`, `LLMEngineOutput`, `BackendOutput`, sampling, stop and output options, routing hints, `AgentContext`, `RoutingData`, `TimingInfo`, metadata upload, decoded media; and what builds or checks it (the option provider traits, guided-decoding validation) | Dynamo workers and standalone routers at other versions |
| `experimental` | APIs with no compatibility guarantee. `frames`: opaque messages for bidirectional sessions | Engines and workers at the frontend's own version |
| `request_state` | `RequestTracker`, `RequestPhase`, `MigrationState` | None. Messages carry these in `#[serde(skip)]` fields |
| `annotations` | `LLMMetricAnnotation`, exchanged between the frontend's own stages on the response stream | None |
| `agents`, `types`, `unified`, `systemone`, `response_merge` | Agent header capture and input-trigger classification, each API's request and response types (their engine aliases are in `dynamo_discovery::types`), the unified request view, SystemOne messages | As the messages they describe |

## Parser Fallback Telemetry

- When unified stream or batch response parsing fails and falls back to passing unparsed output through, log the full error chain (`format!("{error:#}")`) and increment `dynamo_frontend_parser_failures_total{family}` via `dynamo_metrics::request::record_parser_failure` with a canonical `dynamo-parsers-v2` family name (or `"unknown"`).

## Changing a type a worker reads or writes

A frontend and its workers run at different versions during a rolling upgrade, there is no public spec, and the Python workers read these messages as dicts (`request["token_ids"]`). A break shows up as failed or degraded requests mid-rollout, not as a compile error.

- **Adding a field.** Give it `#[serde(default)]`, and `skip_serializing_if` when it is optional, so an older peer's message still deserializes. `skip_serializing_if` only omits an empty value: once the field is populated, an older peer receives it. Check the older reader with a populated value. If that reader rejects unknown fields, do not emit the field until every supported peer accepts it.
- **Types with `deny_unknown_fields`.** `RouterParams`, the metadata upload types, `tensor` and `nvext` reject a field they do not know, so adding one to them is a breaking change for an older reader. Relax the attribute first and add the field one N-2 window later, or gate emission as above.
- **Adding an enum variant.** An older peer rejects a variant it does not know (`FinishReason`, `MultimodalData`). Add the variant to readers first and emit it one N-2 window later.
- **Renaming, removing, retyping, or making a field required.** Not inside the N-2 window. A planned change waits until every version that needs the old shape is out of the window, with a `TODO(vX.Y)` naming the release, as `worker/preprocessor.rs` does for `input_trigger`.
- **Tests.** Add a cross-version test next to the type for every change: the old shape deserializes into the new type, and the new type's output deserializes into the old shape.
- **Where a type lives.** A type the worker contract carries is defined under `worker`, also when the client extension uses it too (`RouterParams`, `WorkerIdInfo`, `TimingInfo`); `nvext` imports it. State that stays in the frontend process goes in `request_state`, behind a `#[serde(skip)]` field. A type of an experimental API goes under `experimental`, not `worker`, also when a worker reads or writes it.

## Test

- Tests read fixtures under `lib/frontend/llm/tests/data` (with the `testing`-feature template under `tests/data`). JSON schemas in `src/openai/media_schemas` are generated by tests here and feed `scripts/generate_media_protocols.py`.

```bash
cargo test -p dynamo-frontend-protocols
```
