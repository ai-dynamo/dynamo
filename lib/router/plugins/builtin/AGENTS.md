# lib/router/plugins/builtin

`dynamo-router-policies` holds the router plugins Dynamo ships: the default two-tier worker-selection policy (`default_factory`, `default_factory_with_rng`, `startup_policy_parameters`), the sticky min-load, linear cost-function, and ThunderAgent policies, the output-length prediction request classifier, and `register`. A plugin crate depends on `dynamo-kv-router` alone: it imports the plugin API through `dynamo_kv_router::plugins::worker_selection` or `dynamo_kv_router::plugins::request_classifier`, names each experimental API it uses through `dynamo_kv_router::plugins::experimental`, and runs a plugin in its tests and benches through `dynamo_kv_router::plugins::testing`. A type a policy needs and the plugin API lacks is added to its kind's module by name, under the rules in `lib/router/worker-selection/AGENTS.md`. Two host traits are the only paths outside the plugin API that non-test code here names: `default_registry` and `with_defaults` in `src/lib.rs` set the host's default policy through `plugins::host::RouterPluginRegistryHostExt`, and every linear-policy build in `src/linear.rs` makes its picker through `plugins::host::SoftmaxPickerHostExt::with_rng`, so that `linear_policy_with_rng` can hand it a shared seeded RNG. The integration tests and benches under `tests/` and `benches/` compare the shipped policies with the kernel's reference selector, so they also name `dynamo_scheduler::host`.

- Hosts link this crate directly (`default_registry`, `register`). A seeded replay also resolves a named cost-function policy (two-tier, linear, `kvcr`) from `seeded_registry`.
- Design: `lib/router/README.md`; `docs/fern/pages/developer-guide/knowledge-base/modular-components/router/custom-worker-selection.mdx`.

## Rules

- **Adding a shipped policy or classifier.** Give it a module with a `register` function and call that from `register` in `src/lib.rs`. The type name `default` is reserved (`ReservedDefault`), and a name that is already registered fails (`Duplicate`). Add a row to `README.md` and to `docs/fern/pages/developer-guide/knowledge-base/modular-components/router/configuration-and-tuning.md`.
- **Importing a router type.** Import it from `dynamo_kv_router::plugins::worker_selection` in a policy or `dynamo_kv_router::plugins::request_classifier` in a classifier, or by name from `dynamo_kv_router::plugins::experimental` for an experimental API; apart from the two host traits named above, code outside tests and benches names no other Dynamo path, so it does not import `dynamo_kv_router::plugins::testing`. The other router crates appear only under `[dev-dependencies]`, for tests and benches.
- **Making a shipped policy reproducible in a seeded replay.** `seeded_registry` holds the cost-function policies only; every other named policy, `dynamo-sticky-min-load` included, draws from entropy there. To add one, take the random stream in its `register`, pass `None` from `register` in `src/lib.rs`, and register it in `seeded_registry` (`seeded_registry_gives_a_named_two_tier_role_the_defaults_ties`).
- **Adding parameters.** Deserialize them into a struct with `#[serde(deny_unknown_fields)]`, so a mistyped key fails at startup (`rejects_an_unknown_parameter_key`). A routing mode takes none (`routing_modes_reject_parameters`).
- **Crediting shared-cache blocks in a scorer.** Credit only what the engine will load: `SharedCacheHits::loadable_beyond`, not every hit (#18176).
- **Writing a request classifier.** `classify` is synchronous and its worker view is valid only for that call, so copy out what you keep. To hold a queued request, return a `DispatchGate`; that contract is experimental, and `tests/thunderagent_gate.rs` shows it in use (#18443, #18940).
- **Testing.** Registration cases go in `tests/plugin_registry.rs`; a policy's own behavior goes in its own file under `tests/`.

## Test and bench

```bash
cargo test -p dynamo-router-policies --lib
cargo test -p dynamo-router-policies --test two_tier_policy   # or another file under tests/
cargo bench -p dynamo-router-policies --bench default_selection
cargo bench -p dynamo-router-policies --bench default_lifecycle
cargo bench -p dynamo-router-policies --bench thunderagent_ledger
```

## Performance

PR numbers point to worked examples; open one only when you need to see how a rule was applied.

- **Adding or changing a shipped policy.** `required_worker_inputs` decides how much the scheduler computes for every admission, so declare the narrowest set. Gate an optional group on the setting that reads it, as the default picker does for `CACHE`, so a config that leaves it off doesn't pay. For the default policy, run `cargo bench -p dynamo-router-policies --bench default_selection` and `--bench default_lifecycle`. Those benches build only the default and the linear policy, so for any other shipped policy add a case for it or measure it another way, and say how in the PR. The row and input rules are in `lib/router/worker-selection/AGENTS.md` (#18528).
