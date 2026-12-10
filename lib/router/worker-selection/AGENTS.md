# lib/router/worker-selection

`dynamo-worker-selection` is the worker selection stage and the public plugin API for custom policies (`WorkerFilter`, `WorkerScorer`, `WorkerPicker`). Hosts outside `lib/router` import through `host` and plugins through `dynamo_kv_router::plugins::worker_selection`.

## Working rules: the public plugin API

`WorkerFilter`, `WorkerScorer`, `WorkerPicker`, `WorkerSelectionRequest`, `WorkerSelectionPolicyContext`, the candidate views, and `WorkerInputs` are the public Rust contract for custom worker selection (reached by plugins as `dynamo_kv_router::plugins::worker_selection`; the candidate rows and `WorkerInputs` are also what a request classifier reads). Treat each public item as a versioned external API.

- Do not add a public field, accessor, input group, type, or re-export unless the task explicitly requires a new external policy capability. An internal need in the default scorer, logging, tests, or the selection service does not justify a public API addition.
- Trace a proposed value to its source before you expose it; record whether it is raw state, a derived estimate, or an intermediate in Dynamo's default formula. Expose raw facts or complete user-facing abstractions, never partial credit, weighted overlap, legacy arithmetic, or another intermediate whose meaning depends on the default policy.
- Keep struct fields private; add the narrowest accessor that supports the approved use case. Return `Option` for absent data; do not replace absence with a sentinel.
- Mark an enum a plugin can match `#[non_exhaustive]`, so a variant can be added without breaking a plugin's `match`. `WorkerType` and `SharedCacheType` are the exceptions: Dynamo's own hosts and its default policy match them in other crates, and a new role or cache type must fail to compile at each of those places.
- A method only the kernel or a host calls on a contract type (a constructor, a `with_*` builder, running a policy) goes on a sealed extension trait or is a function in `host` (`WorkerSelectionRequestHostExt`, `WorkerSelectionPolicyHostExt`, `SelectionConfigHostExt`, `worker_load_input`, `worker_copy_input`), not an inherent method. A plugin does not name `host`, so it cannot call them; do not re-export them from a plugin module. `WorkerSelectionPolicyContext::new` stays inherent and public: a policy's own tests and benches build the context its factory receives, so a plugin calls it too.
- When a protocol context is projected into a worker-selection type, destructure the source without `..` and handle every field explicitly; map only approved policy fields, bind each field that stays internal by name and say why, so a new source field is a compile error until its policy meaning, cost, documentation, and contract test are reviewed.
- Document the source, units, lifetime, staleness, missing-data behavior, weighting, and clamping for each public value.
- A request fact both plugin kinds can read goes on `RequestInfo`, built only by `host::request_info`, not on one request type; a value that exists only at one stage stays on that stage's request type.
- Require callers to name each `WorkerInputs` group they use; do not add a public `ALL` shortcut. Before adding a value to an existing group, account for its calculation and retained-column cost for every policy that requests that group.
- Do not pass the full `SchedulingRequest`, worker maps, router configuration internals, default-score weights, or host-owned eligibility and reservation state to custom policies. Eligibility, picker-row validation, accounting, and reservation stay in the host path.
- The builtin default policy lives in `lib/router/plugins/builtin` and uses only this public API; the kernel's reference selector is test- and benchmark-only. Plugins own their score calculation and worker choice.
- Before each public API addition: search all accessors, re-exports, documentation, examples, and external-looking call sites; add one focused contract test that uses the new value through `WorkerFilter`, `WorkerScorer`, or `WorkerPicker`; update `docs/fern/pages/developer-guide/knowledge-base/modular-components/router/custom-worker-selection.mdx` and one canonical example; if the signal adds work, storage, allocation, or another scan to the selection path, run the worker-selection benchmark.

## Performance

PR numbers point to worked examples; open one only when you need to see how a rule was applied.

On the KV path, filters, scorers, and pickers run at selection on the scheduler's queue actor, over every candidate row of every admission. `lib/router/scheduler/AGENTS.md` covers the actor; these cover rows and policies.

- **Writing or changing a filter, scorer, or picker.** Compute per-request values once, before the row loop. Inside the loop, don't allocate, lock, look a worker up by id, or emit a log event.
- **Writing a policy that owns a background task** (a control loop that rewrites cost weights from pool-level load, for example). Create the task and its state in the factory. Keep the per-request reads cheap and the per-request writes bounded, and keep selecting with baseline values when the task is not running. `examples/router/custom-policy-example/adaptive-imbalance` shows the pattern.
- **Adding a field to `CandidateData` or `WorkerLoadInput`.** Every rank carries it for every request, and a request classifier reads the same rows through `WorkerCandidates`, so the value is public to both plugin kinds. Keep the row at its documented size (`src/inputs.rs` holds the row at 128 bytes and asserts `WorkerLoadInput` at 40). If only some policies read the field, fill it only under the `WorkerInputs` group they declare, so the others don't pay; a new group needs the rules above.
- **Declaring a component's inputs.** Declare only what it reads. `LOAD` adds a walk of the prompt trie to every admission; a picker that needs only request counts declares `ACTIVE_REQUESTS`. `KV_COPY` adds the copy-offer pass (#18528, #16701).
- **Adding an input group** (under the rules above). Skip its computation when no component declares it, then run `cargo bench -p dynamo-kv-router --bench worker_selection --features bench` and compare the largest worker counts.
