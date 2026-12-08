# lib/model-card

`dynamo-model-card` owns Dynamo's model vocabulary: `ModelDeploymentCard`, `ModelRuntimeConfig`, `LocalModel`, media/router configuration, and the shared serving-readiness evaluator (`readiness`). It holds data, defaults, validation, and loading without serving requests.

## Rules

- Card fields cross the discovery wire between frontends and workers, so the N-2 rules in [`lib/frontend/llm/AGENTS.md`](../frontend/llm/AGENTS.md#n-2-worker--frontend-compatibility) apply in both directions. Keep serde compatibility tests next to the type and read `src/local_model/AGENTS.md` before changing `ModelRuntimeConfig`.
- `ModelType::Actions` is experimental, which those rules exempt: a frontend older than the flag rejects a card that carries it, also one that combines it with another type. Its name and bit do not change once published.
- Tests read fixtures under `lib/frontend/llm/tests/data/sample-models`.
- The parser families, the structural-tag policy and the tensor metadata live in `dynamo-model-card-types` (`lib/model-card-types`), which does not link `dynamo-runtime`, so `dynamo-frontend-protocols` reads them without it. This crate re-exports them at their old paths. Put another card type the protocols read there too, with no dependency on the runtime.

## Test

```bash
cargo test -p dynamo-model-card
```
