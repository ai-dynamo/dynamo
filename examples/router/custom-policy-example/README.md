<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Custom Worker Selection Policies

Use this example as the build guide for a custom Rust worker-selection policy. It covers the full path from `WorkerFilter`, `WorkerScorer`, and `WorkerPicker` implementations to a linked Python frontend or standalone Endpoint Picker Provider (EPP).

## What You Are Building

```text
policy crate -> catalog crate -> router-policy YAML -> frontend or EPP binary
```

- The policy crate owns the filtering, scoring, and picking algorithm.
- The catalog gives each policy type a stable name.
- The YAML file selects a policy type for each worker role and supplies its parameters.
- The frontend or EPP links the catalog at compile time.

Dynamo owns discovery, eligibility, queueing, validation, reservations, accounting, and metrics. A policy sees only eligible workers and returns one candidate row.

Declare `WorkerInputs::CACHE` to read cache data through `candidate.cache()` (filter/scorer) or `input.cache()` (picker); otherwise these return `None`. Each cache row includes worker overlaps, `has_tier_matches()`, and `shared_hits()`.

Preferred routing taints are optional candidate metadata. A filter, scorer, or picker must request `WorkerInputs::PREFERRED_TAINT` before reading `preferred_taint_multiplier()` from a candidate; otherwise, that component receives `None`, even if another component requested it. Exact hard-pinned requests also do not materialize it. Required routing taints remain Dynamo eligibility rules.

Declare `plugins::experimental::resident_blocks::RESIDENT_BLOCKS` together with `WorkerInputs::CACHE`, and import that module's `ResidentBlocks` trait to read `resident_blocks()` from a candidate, or `ResidentBlocksByRow` to read `input.resident_blocks(row)` in a picker. It returns how many blocks the router's indexer holds for that worker rank, including cached blocks no running request uses, as of the last event the indexer applied. Without the declaration, with a remote indexer, or for a rank the indexer has held no blocks for or has removed, it returns `None`; a cleared rank returns `0`. The `experimental` module has no compatibility guarantee.

### Read Experimental Decode Progress

A picker declaring `DECODE_PROGRESS` can query a candidate only when it needs that
signal. The declaration enables collection. Import the extension alongside the
plugin API:

```rust
use dynamo_kv_router::plugins::experimental::decode_progress::{
    DECODE_PROGRESS, DecodeProgressByRow,
};
use dynamo_kv_router::plugins::worker_selection::WorkerInputView;
use std::time::Duration;

// Return DECODE_PROGRESS from the picker's required_worker_inputs().
fn remaining_budget(input: WorkerInputView<'_>, row: usize, max_age: Duration) -> Option<usize> {
    let progress = input.decode_progress(row)?;
    (progress.observed_age() <= max_age).then_some(progress.remaining_token_budget())
}
```

`None` requires a fallback. This frontend-local signal covers supported aggregated,
single-choice requests with a positive effective output limit. That can come
from the request or from the frontend's remaining-context default.
`decode_progress(row)` requires completed prefill and valid observations for every
active request. Use `partial_decode_progress(row)` to read the observed subset
and its unknown request count when a rank also has unobserved requests. The raw
token budget then bounds the observed requests. Apply a freshness limit and
account for the unknown requests in your policy. See the [API guide](https://github.com/ai-dynamo/dynamo/blob/main/docs/fern/pages/developer-guide/knowledge-base/modular-components/router/custom-routing-api-reference.md#experimental-decode-progress)
for field semantics.

## Pick a Starting Point

| Crate | Use it for |
|---|---|
| [`soft-pin-repin`](soft-pin-repin/README.md) | Retain a soft session-affinity target until its active-request load exceeds a threshold, then repin |
| `simple-filter-score-pick` | One filter, one scorer, and one picker show the complete policy flow |
| `disagg-filter-score-pick` | Prefill and decode workers each need the complete policy flow |
| `simple-stacked-score-pick` | Multiple scorer costs compose before one picker runs |
| [`adaptive-imbalance`](adaptive-imbalance/README.md) | Adaptive routing policy that uses a control loop on pool-level load imbalance to adjust the cost-function weights at runtime |

The `simple-filter-score-pick` policy filters on minimum device overlap and scores active requests above the least-loaded worker. Its picker normally selects the lowest cost. Tool-result turns select the worker with the most device overlap through `info().session_context().input_trigger()`.

Custom filters, scorers, and pickers can also read opaque agent headers through `info().session_context().agent_headers()`, without an additional `WorkerInputs` group. Header values are untrusted observations for the current request. A missing key means no observation was captured. The map preserves unknown names within supported header families and repeated values; plugins own any parsing and cross-agent normalization. See [Captured Agent Headers](../../../docs/fern/pages/use-cases/agents/session-ids.mdx#agent-headers) for capture rules and limits.

The [`soft-pin-repin` policy](soft-pin-repin/README.md) documents its load threshold, soft-binding behavior, and two-Mocker `A -> B -> B` walkthrough.

The `disagg-filter-score-pick` policy applies the overlap filter to both worker types. Its factory matches the routing stage and calls separate prefill and decode policy builders. Each builder shows the complete filter, scorer, and picker composition for that stage.

The embedded frontend supplies `WorkerType::Prefill` or `WorkerType::Decode` after discovery scopes the worker pool. This disaggregated policy rejects the standalone EPP's `WorkerType::Aggregated` pool because it cannot apply separate prefill and decode behavior. Other unsupported roles also stop instead of silently using the prefill policy.

The `simple-stacked-score-pick` policy has no custom filter. It adds active-request and uncached-request costs before its picker selects the lowest total.

## 1. Create the Policy Crate

Create a Rust library crate outside the Dynamo checkout:

```bash
# Create the policy crate.
cargo new --lib my-worker-policy
cd my-worker-policy

# Use the router crate from the same Dynamo checkout as the host process.
cargo add dynamo-kv-router \
  --path /work/dynamo/lib/router/kv-router \
  --features http,ingest-zmq,replica-sync-zmq,peer-recovery

# Add YAML parameter deserialization.
cargo add serde --features derive
```

A policy that lives in the Dynamo workspace can use the workspace dependencies shown in [`simple-filter-score-pick/Cargo.toml`](simple-filter-score-pick/Cargo.toml).

## 2. Implement the Filter, Scorers, and Picker

Each policy stage has one job:

| Stage | Role |
|---|---|
| Filter (`filter.rs`) | Removes workers that do not meet a hard requirement |
| Scorer (`scorer.rs`) | Assigns a finite, lower-is-better cost to each remaining worker. Dynamo adds costs from stacked scorers |
| Picker (`picker.rs`) | Selects one row from the scored candidates |

Each example keeps its implemented stages in these matching files. `lib.rs` parses parameters, composes the stages, and registers the policy. The stacked example keeps each scorer implementation in a separate file under [`scorer/`](simple-stacked-score-pick/src/scorer/).

A policy that wants Dynamo's standard pick has no `picker.rs`: it passes `SoftmaxPicker` from `dynamo_kv_router::plugins::worker_selection`, the picker the built-in `default` policy uses. It takes the lowest cost with random tie-breaks at temperature `0.0` and samples a softmax at a positive temperature. [`adaptive-imbalance`](adaptive-imbalance/README.md) does this.

Read the [custom worker-selection guide](https://github.com/ai-dynamo/dynamo/blob/main/docs/fern/pages/developer-guide/knowledge-base/modular-components/router/custom-worker-selection.mdx) for input groups, method contracts, and error handling.

## 3. Parse Parameters and Build the Factory

The registry calls the provider once at startup for each role's selected policy. The provider parses and validates the YAML parameters. It then returns a factory that captures the validated values:

```rust
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Parameters {
    min_device_overlap_blocks: f64,
}

fn provider(
    parameters: &WorkerSelectionPolicyParameters,
) -> Result<WorkerSelectionPolicyFactory, WorkerSelectionPolicyProviderError> {
    let parameters: Parameters = parameters.deserialize()?;
    if !parameters.min_device_overlap_blocks.is_finite()
        || parameters.min_device_overlap_blocks < 0.0
    {
        return Err(WorkerSelectionPolicyProviderError::new(
            "min_device_overlap_blocks must be a finite non-negative number",
        ));
    }
    let min_device_overlap_blocks = parameters.min_device_overlap_blocks;

    Ok(Arc::new(move |context| {
        let filters: Vec<Box<dyn WorkerFilter>> = vec![
            Box::new(MinimumDeviceOverlapFilter {
                min_device_overlap_blocks,
            }),
        ];

        WorkerSelectionPolicy::new_with_filters(
            context.worker_type().as_str(),
            filters,
            vec![Box::new(ActiveRequestsScorer)],
            Box::new(RequestAwarePicker),
        )
    }))
}
```

`context.worker_type()` is a typed `WorkerType`. `WorkerSelectionPolicy` accepts a static worker label for its routing logs, so `as_str()` converts only at the constructor boundary. Match on the enum before this conversion when each role needs different behavior.

The provider and factory have different lifetimes:

1. The registry matches the YAML `type` to a provider.
2. The provider parses that role's parameters and returns one shared factory; roles with the same type and parameters share it.
3. Dynamo calls the factory once for each model and routing-group partition.
4. Each factory call creates a new filter, scorer, and picker set for that partition.

The factory receives one `WorkerSelectionPolicyContext`. `context.worker_type()` is the typed `WorkerType` role: hosts pass `Aggregated`, `Prefill`, or `Decode` when they construct that worker pool. Use `context.partition()` when models or routing groups need separate policy state. `context.selection_config()` holds the scoring and sampling settings of the model that partition serves. Read a setting with the accessor of its name, as in `context.selection_config().router_temperature()`.

## 4. Register the Policy Type

Expose one registration function from the policy crate:

```rust
pub fn register(
    registry: &mut RouterPluginRegistry,
) -> Result<(), WorkerSelectionPolicyRegistryError> {
    registry.register_worker_selection("simple-filter-score-pick", Arc::new(provider))
}
```

Choose a stable, unique type name. The name becomes part of the YAML contract.

Add the policy dependency and registration call to the catalog that ships with the host process. See [`catalog/src/lib.rs`](catalog/src/lib.rs).

## 5. Configure Each Role

Create a YAML file outside the source tree:

```yaml
worker_selection:
  aggregated:
    type: simple-filter-score-pick
    parameters:
      min_device_overlap_blocks: 0
  prefill:
    type: disagg-filter-score-pick
    parameters:
      min_device_overlap_blocks: 0
  decode:
    type: disagg-filter-score-pick
    parameters:
      min_device_overlap_blocks: 0
  encode: least-loaded
```

Each role names a policy type and the parameters that type validates. Raise
`min_device_overlap_blocks` on a filter-score-pick role to require cache affinity for that pool only. A role may be
a bare type name when the type accepts an empty `parameters` mapping, as `simple-stacked-score-pick`
does.

- `type` selects a registered provider; `parameters` is the mapping it validates.
- `worker_selection.aggregated`, `worker_selection.prefill`, `worker_selection.decode`, and `worker_selection.encode` select separate policies for their matching worker pools.
- The Rust frontend sends all media in one request to a single dedicated encoder. Use a picker without KV state, filters, scorers or nonempty hints. Omit `encode` or use `default` to keep round-robin.
- Encode workers with a public model endpoint use the standard KV chooser in KV mode.
- `--router-prefill-policy` and `--router-decode-policy` override the matching YAML selections with a policy type run on default parameters.
- `DYN_ROUTER_PREFILL_POLICY` and `DYN_ROUTER_DECODE_POLICY` provide stage-specific environment overrides.
- `DYN_ROUTER_WORKER_SELECTION_POLICY` overrides YAML selections for KV choosers. The dedicated encoder reads its own `worker_selection.encode` entry.
- The override value `default` selects Dynamo's built-in policy.

Duplicate registrations stop startup. The frontend validates the selected KV policy types and
parameters at startup. Discovery checks dedicated encoder compatibility before activating the
worker set, including any entry masked by a global KV override.

The `min_device_overlap_blocks` parameter is a hard filter. A value of `0` keeps cold workers for a smoke test. If every worker is below a positive threshold, Dynamo returns HTTP 503.

### Read Media in a Dedicated Encoder Picker

**Experimental.** A linked picker can read incoming media and the media already assigned to
each candidate. This example chooses the row with the fewest clips of the incoming kind.
For mixed requests, it checks video first, then audio, then images.

```rust
use dynamo_kv_router::plugins::{
    experimental::encoder_work::{ENCODER_WORK, EncoderWorkByRow, EncoderWorkRequest},
    worker_selection::*,
};

struct FewestItems;

impl WorkerPicker for FewestItems {
    fn required_worker_inputs(&self) -> WorkerInputs {
        ENCODER_WORK
    }

    fn pick(
        &self,
        request: &WorkerSelectionRequest<'_>,
        input: WorkerInputView<'_>,
    ) -> Result<usize, WorkerSelectionPolicyError> {
        let incoming = request.encoder_work()
            .ok_or_else(|| WorkerSelectionPolicyError::failed("missing encoder work"))?;
        (0..input.len()).min_by_key(|&row| {
            let Some(active) = input.active_encoder_work(row) else { return usize::MAX };
            if incoming.videos() > 0 {
                active.videos()
            } else if incoming.audio_clips() > 0 {
                active.audio_clips()
            } else {
                active.images()
            }
        }).ok_or_else(|| WorkerSelectionPolicyError::failed("empty encoder pool"))
    }
}
```

Register the picker in a policy without scorers or filters. Select that policy under
`worker_selection.encode` for a dedicated encoder. Built-in policies keep their existing behavior.

## 6. Build and Test

Run these commands from the Dynamo repository root:

```bash
cargo test \
  -p dynamo-custom-policy-example-soft-pin-repin \
  -p dynamo-custom-policy-example-simple-filter-score-pick \
  -p dynamo-custom-policy-example-disagg-filter-score-pick \
  -p dynamo-custom-policy-example-simple-stacked-score-pick \
  -p dynamo-custom-policy-example-adaptive-imbalance \
  -p dynamo-custom-policy-example-catalog
cargo build -p dynamo-custom-policy-example-epp
```

Add one focused test for the policy decision and one registration test for each new type. If a new input adds calculation, allocation, storage, or scans, add a worker-selection benchmark.

## Run With the Python Frontend

The Python extension uses the dependency alias `dynamo-worker-selection-policy-catalog`. Point that alias at the catalog in the checkout that you build:

```bash
export DYNAMO_DIR="$(pwd)"

cargo add \
  --manifest-path "$DYNAMO_DIR/lib/bindings/python/Cargo.toml" \
  --optional \
  --rename dynamo-worker-selection-policy-catalog \
  --path "$DYNAMO_DIR/examples/router/custom-policy-example/catalog" \
  dynamo-custom-policy-example-catalog
```

Build the extension with the linked catalog:

```bash
cd "$DYNAMO_DIR/lib/bindings/python"
CARGO_TARGET_DIR="$DYNAMO_DIR/target" maturin develop --uv --features custom-policy

cd "$DYNAMO_DIR"
uv pip install -e .
python3 -m dynamo.frontend \
  --router-mode kv \
  --router-policy-config /path/to/worker-selection.yaml
```

For a private catalog, keep the dependency alias and change the package name and path. Linked policies apply to the embedded frontend selection service and to `python3 -m dynamo.router`. The standalone Python router waits for a worker model card so it can dispatch built-in or linked policy behavior by the typed role. `DYN_ROUTER_MODEL_CARD_WAIT_SECS` bounds this wait and defaults to 600 seconds.

## Run With EPP

The example EPP links the example catalog and registers it before the standard runner starts:

```rust
let mut registry = RouterPluginRegistry::default();
dynamo_custom_policy_example_catalog::register(&mut registry)?;
run(Some(registry)).await
```

Run the binary in standalone mode:

```bash
DYN_EPP_MODE=standalone \
DYN_ROUTER_POLICY_CONFIG=/path/to/worker-selection.yaml \
DYN_ROUTER_WORKER_SELECTION_POLICY=simple-filter-score-pick \
  cargo run --release -p dynamo-custom-policy-example-epp
```

Standalone EPP supplies `WorkerType::Aggregated` because it selects from one full-request worker pool. `disagg-filter-score-pick` intentionally rejects that role and is only usable with disaggregated frontend pools. The Rust EPP's Dynamo-runtime mode has native prefill/decode routing, but linked custom policy catalogs are not supported in that mode.

Follow the [standalone EPP guide](../../../docs/fern/pages/kubernetes/kv-aware-routing/vanilla-vllm-onramp.mdx) for discovery, KV events, tokenization, and Kubernetes resources.

## Before You Ship

- Build the policy against the same Dynamo revision as the frontend or EPP.
- Make sure that each component declares every input group that it reads.
- Check every parameter before the factory is created.
- Exercise each `worker_type` branch.
- Prove that filter failures, all-filtered candidate sets, scorer failures, and invalid picker rows do not reserve a worker.
- Benchmark stateful or input-heavy policies at the expected worker count.

The [custom routing API reference](https://github.com/ai-dynamo/dynamo/blob/main/docs/fern/pages/developer-guide/knowledge-base/modular-components/router/custom-worker-selection.mdx) lists the available request and worker signals.

## Try the Policies End to End With Mocker

Use the embedded Python frontend for this local test. The standalone EPP uses Kubernetes `InferencePool` discovery. Complete [Run With the Python Frontend](#run-with-the-python-frontend) first so that the extension links this example catalog.

Create `/tmp/worker-selection.yaml` with the role selections from [Configure Each Role](#5-configure-each-role).

Use `min_device_overlap_blocks: 0` for this test. A positive threshold can reject every worker on a cold request or a replay path without raw tier data.

For overload-aware soft affinity, follow the [`soft-pin-repin` two-Mocker walkthrough](soft-pin-repin/README.md#run-with-two-mockers).

### Aggregated Policy

In the first terminal, start the frontend. The YAML selects `simple-filter-score-pick` for the aggregated pool:

```bash
python -m dynamo.frontend \
  --router-mode kv \
  --router-policy-config /tmp/worker-selection.yaml \
  --discovery-backend file \
  --http-port 8000
```

In the second terminal, start two aggregated Mocker workers:

```bash
python3 -m dynamo.mocker \
  --model-path Qwen/Qwen3-0.6B \
  --discovery-backend file \
  --num-workers 2
```

In the third terminal, send a request:

```bash
curl localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen/Qwen3-0.6B",
    "messages": [{"role": "user", "content": "Hello!"}],
    "max_tokens": 32
  }'
```

A response confirms that the linked provider created the policy and selected a Mocker worker. The frontend log records the selected worker and its policy cost as `logit`.

Keep the Mocker process active to try `simple-stacked-score-pick`. It takes no parameters, so the environment override can name the type directly. Stop the frontend and restart it with:

```bash
DYN_ROUTER_WORKER_SELECTION_POLICY=simple-stacked-score-pick \
python -m dynamo.frontend \
  --router-mode kv \
  --router-policy-config /tmp/worker-selection.yaml \
  --discovery-backend file \
  --http-port 8000
```

Send the same request. This time, `logit` is the sum of the active-request and uncached-request costs.

### Disaggregated Policy

Stop the frontend and Mocker processes. Start the frontend again; the YAML's `prefill` and `decode` roles select `disagg-filter-score-pick` for each pool:

```bash
python -m dynamo.frontend \
  --router-mode kv \
  --router-policy-config /tmp/worker-selection.yaml \
  --discovery-backend file \
  --http-port 8000
```

In the second terminal, start two prefill Mocker workers:

```bash
python3 -m dynamo.mocker \
  --model-path Qwen/Qwen3-0.6B \
  --discovery-backend file \
  --disaggregation-mode prefill \
  --bootstrap-ports 50100,50101 \
  --num-workers 2
```

`--bootstrap-ports` takes a comma-separated port for each prefill worker.

In the third terminal, start two decode Mocker workers:

```bash
python3 -m dynamo.mocker \
  --model-path Qwen/Qwen3-0.6B \
  --discovery-backend file \
  --disaggregation-mode decode \
  --num-workers 2
```

Send the same `curl` request from a fourth terminal. The frontend log records separate prefill and decode selections. Each worker set runs its own filter, scorer, and picker.

## Runtime Parameters

The `simple-filter-score-pick` provider supports runtime updates to
`min_device_overlap_blocks`; the other examples remain startup-only. See the
[runtime policy API](https://github.com/ai-dynamo/dynamo/blob/main/docs/fern/pages/developer-guide/knowledge-base/modular-components/router/configuration-and-tuning.md#runtime-policy-updates).
A positive threshold requires usable device-overlap data. Cold or replay requests without
that data, including in the Mocker walkthrough, can have no eligible workers.
