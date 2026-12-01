# lib/model-card

`dynamo-model-card` owns the model vocabulary every Dynamo component shares: the model deployment card, the runtime config, the local model, the configuration a card carries, and the serving-readiness evaluator (`readiness`, shared by the model catalog and the Pool Relay). It is data, defaults, validation, and loading; it serves no requests.

- Must not depend on: `dynamo-llm` or any crate above it (bindings, sidecars, backend-common, mocker servers). Request and response types, preprocessing, decoding, HTTP and gRPC services live above this crate; a function that needs them belongs there and takes the configuration as an argument.
- A card field changes the wire every frontend and worker reads from discovery, so the mixed-version rules in [`lib/llm/AGENTS.md`](../llm/AGENTS.md#n-2-worker--frontend-compatibility) apply to this crate: N-2 in both directions, and a compatibility shim stays until its window closes. Keep serde compatibility tests next to the type, and read `src/local_model/AGENTS.md` before adding to `ModelRuntimeConfig`.
- Hosts import this crate directly; `dynamo-llm` does not re-export it.
- Tests read the sample models under `lib/llm/tests/data/sample-models`.
- Check: `cargo test -p dynamo-model-card`, and `cargo tree -p dynamo-model-card | grep dynamo-llm` must print nothing.
