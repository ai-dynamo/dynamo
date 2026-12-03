# lib/model-card

`dynamo-model-card` owns Dynamo's model vocabulary: `ModelDeploymentCard`, `ModelRuntimeConfig`, `LocalModel`, media/router configuration, and the shared serving-readiness evaluator (`readiness`). It holds data, defaults, validation, and loading without serving requests.

## Rules

- Card fields cross the discovery wire between frontends and workers, so the N-2 rules in [`lib/frontend/llm/AGENTS.md`](../frontend/llm/AGENTS.md#n-2-worker--frontend-compatibility) apply in both directions. Keep serde compatibility tests next to the type and read `src/local_model/AGENTS.md` before changing `ModelRuntimeConfig`.
- Tests read fixtures under `lib/frontend/llm/tests/data/sample-models`.

## Test

```bash
cargo test -p dynamo-model-card
```
