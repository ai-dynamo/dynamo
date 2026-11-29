# lib/frontend-protocols

`dynamo-frontend-protocols` owns the messages the Dynamo frontend exchanges with clients and with workers. It defines, validates, converts and aggregates messages; it serves no requests.

## Compatibility

Two rules apply, and a type can be under both.

- **Anything a worker or router sends or receives follows N-2** in both directions (see `lib/llm/AGENTS.md`). That is everything under `worker`, and also the client request types: a text-input worker and the Triton sidecar deserialize `openai` and `tensor` requests as they are, with `nvext` inside them.
- **Anything a client sends or receives follows the public API**: additive only. Read the [protocol field handling contract](../../docs/fern/pages/developer-guide/knowledge-base/modular-components/frontend/protocol-field-handling.md) before changing a field.

| Module | Holds | Other party |
|--------|-------|-------------|
| `openai`, `anthropic`, `tensor`, `nvext`, `codec` | Client requests and responses with their validation, strict schema, tool handling, stream parsing and aggregation; `nvext` is Dynamo's extension field and the header policy that fills it | Clients, and the workers that receive the request types |
| `worker` | The frontend-to-worker contract: `PreprocessedRequest`, `LLMEngineOutput`, `BackendOutput`, sampling, stop and output options, routing hints, `AgentContext`, `RoutingData`, `TimingInfo`, metadata upload, decoded media; and what builds or checks it (the option provider traits, guided-decoding validation) | Dynamo workers and standalone routers at other versions |
| `request_state` | `RequestTracker`, `RequestPhase`, `MigrationState` | None. Messages carry these in `#[serde(skip)]` fields |
| `annotations` | `LLMMetricAnnotation`, exchanged between the frontend's own stages on the response stream | None |
| `agents`, `types`, `unified`, `systemone`, `response_merge` | Agent header capture and input-trigger classification, engine type aliases, the unified request view, SystemOne messages | As the messages they describe |

## Changing a type a worker reads or writes

A frontend and its workers run at different versions during a rolling upgrade, there is no public spec, and the Python workers read these messages as dicts (`request["token_ids"]`). A break shows up as failed or degraded requests mid-rollout, not as a compile error.

- **Adding a field.** Give it `#[serde(default)]`, and `skip_serializing_if` when it is optional, so an older peer's message still deserializes. `skip_serializing_if` only omits an empty value: once the field is populated, an older peer receives it. Check the older reader with a populated value. If that reader rejects unknown fields, do not emit the field until every supported peer accepts it.
- **Types with `deny_unknown_fields`.** `RouterParams`, the metadata upload types, `tensor` and `nvext` reject a field they do not know, so adding one to them is a breaking change for an older reader. Relax the attribute first and add the field one N-2 window later, or gate emission as above.
- **Adding an enum variant.** An older peer rejects a variant it does not know (`FinishReason`, `MultimodalData`). Add the variant to readers first and emit it one N-2 window later.
- **Renaming, removing, retyping, or making a field required.** Not inside the N-2 window. A planned change waits until every version that needs the old shape is out of the window, with a `TODO(vX.Y)` naming the release, as `worker/preprocessor.rs` does for `input_trigger`.
- **Tests.** Add a cross-version test next to the type for every change: the old shape deserializes into the new type, and the new type's output deserializes into the old shape.
- **Where a type lives.** A type the worker contract carries is defined under `worker`, also when the client extension uses it too (`RouterParams`, `WorkerIdInfo`, `TimingInfo`); `nvext` imports it. State that stays in the frontend process goes in `request_state`, behind a `#[serde(skip)]` field.

## Crate rules

- Depends on (Dynamo crates): `dynamo-runtime`, `dynamo-model-card`, `dynamo-admission`, `dynamo-scheduler`, `dynamo-router-protocol`, `dynamo-kv-hashing`, `dynamo-kv-hints`, `dynamo-lora`, and the published `dynamo-protocols`, `dynamo-parsers`, `dynamo-parsers-v2`, `dynamo-renderer`, `dynamo-tokenizers`.
- Must not depend on: `dynamo-llm` or any crate above it, nor on `dynamo-memory`, NIXL or CUDA. Decoded media crosses as the plain `worker::decoded_media` wire types; the media loader in `dynamo-llm` converts its own descriptor into them and tests that both serialize to the same bytes.
- Hosts import this crate directly; `dynamo-llm` does not re-export it. Behaviour that needs the preprocessor, the router, or an HTTP or gRPC service belongs in `dynamo-llm` as a free function or an extension trait, not as an impl here.
- Features: `testing` exports the `test_fixtures` modules and three test-only entry points of the unified parser that `dynamo-llm`'s tests call.
- Tests read fixtures under `lib/llm/tests/data`; the one template the `testing` feature compiles in is in this crate's `tests/data`, so the packaged crate builds with that feature. The JSON schemas in `src/openai/media_schemas` are generated by the tests there and feed `scripts/generate_media_protocols.py`.
- Check: `cargo test -p dynamo-frontend-protocols`, and `cargo tree -p dynamo-frontend-protocols | grep -E "dynamo-llm|dynamo-memory|nixl-sys|cudarc"` must print nothing.
