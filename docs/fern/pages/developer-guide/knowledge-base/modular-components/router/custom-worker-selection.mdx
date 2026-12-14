---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Write Custom Routing Strategies
subtitle: Build Rust filters, scorers, and pickers for the Dynamo frontend or EPP
---

<Warning>
**Experimental.** A custom worker-selection policy controls how Dynamo filters and scores eligible workers, then selects one. Dynamo still owns discovery, eligibility, queueing, reservations, accounting, and metrics.
</Warning>

## How It Works

A custom policy replaces the worker-ranking step of Dynamo's routing pipeline. It has three kinds of component:

| Component | What it does |
|---|---|
| `WorkerFilter` | Removes a worker that must not get the request. |
| `WorkerScorer` | Gives every surviving worker a cost; Dynamo adds the costs from all scorers. |
| `WorkerPicker` | Chooses one worker from the scored candidates. |

![An incoming request passes Dynamo's eligibility filters, then your WorkerFilter plugins, which keep or reject each worker, then your WorkerScorer plugins, which give each worker one cost. Dynamo sums the scorer costs. Your WorkerPicker chooses one candidate row. Dynamo validates the row, then handles accounting and reservation.](../../../../../assets/img/router-worker-selection-pipeline.svg)

Every type, accessor and rule is in the [Custom Routing API Reference](custom-routing-api-reference.md). More compile-checked policies are in the [custom policy examples](https://github.com/ai-dynamo/dynamo/tree/main/examples/router/custom-policy-example), with in-tree package names and build-check commands in its [README](https://github.com/ai-dynamo/dynamo/blob/main/examples/router/custom-policy-example/README.md). For an overload-aware soft pin, see [`soft-pin-repin`](https://github.com/ai-dynamo/dynamo/blob/main/examples/router/custom-policy-example/soft-pin-repin/README.md), which keeps a session's target until its load passes a threshold and walks through an `A -> B -> B` test. Repository contributors who use a coding agent must also provide the [worker-selection API rules](https://github.com/ai-dynamo/dynamo/blob/main/lib/router/worker-selection/AGENTS.md).

## Use a Built-In Policy First

The frontend ships built-in policies in [`lib/router/plugins`](https://github.com/ai-dynamo/dynamo/tree/main/lib/router/plugins). Selecting one needs router-policy YAML only: no policy crate, no rebuild and no private image. See [Worker-Selection Policies](configuration-and-tuning.md#worker-selection-policies).

Write your own policy when no shipped policy expresses your rule. It is added alongside the shipped ones, so you keep both. To classify, hold or reject requests before they reach worker selection, write a [request classifier](custom-admission-control.md) instead; the two can be combined.

## Build the Policy

### Create the Policy and Catalog Crates

Create one crate for the policy and one for registration, then add `dynamo-kv-router` from the same checkout that builds the frontend or EPP:

```bash
# Set the source and destination paths used by the remaining commands.
export DYNAMO_DIR=/work/dynamo
export POLICY_DIR=/work/acme-routing

# Create one crate for the policy and one crate for policy registration.
mkdir -p "$POLICY_DIR"
cargo init --lib --name acme-routing-policy "$POLICY_DIR/policy"
cargo init --lib --name acme-routing-catalog "$POLICY_DIR/catalog"
```

```bash
# Add the worker-selection API to the policy crate.
cargo add \
  --manifest-path "$POLICY_DIR/policy/Cargo.toml" \
  --path "$DYNAMO_DIR/lib/router/kv-router" \
  dynamo-kv-router

# Add parameter deserialization to the policy crate.
cargo add \
  --manifest-path "$POLICY_DIR/policy/Cargo.toml" \
  --features derive serde

# Add the policy crate to the catalog.
cargo add \
  --manifest-path "$POLICY_DIR/catalog/Cargo.toml" \
  --path "$POLICY_DIR/policy" \
  acme-routing-policy

# Add the registry API to the catalog.
cargo add \
  --manifest-path "$POLICY_DIR/catalog/Cargo.toml" \
  --path "$DYNAMO_DIR/lib/router/kv-router" \
  dynamo-kv-router
```

### Filter Workers

A filter answers a hard yes-or-no question about one worker that already passed Dynamo's eligibility checks. Use a scorer for preferences. This filter keeps workers with enough device-resident overlap:

```rust
use dynamo_kv_router::plugins::worker_selection::{
    WorkerCandidate, WorkerFilter, WorkerInputs, WorkerSelectionPolicyError, WorkerSelectionRequest,
};

struct MinimumDeviceOverlapFilter {
    minimum_blocks: f64,
}

impl WorkerFilter for MinimumDeviceOverlapFilter {
    fn required_worker_inputs(&self) -> WorkerInputs {
        WorkerInputs::CACHE
    }

    fn keep(
        &self,
        _request: &WorkerSelectionRequest<'_>,
        candidate: WorkerCandidate<'_>,
    ) -> Result<bool, WorkerSelectionPolicyError> {
        let cache = candidate
            .cache()
            .ok_or_else(|| WorkerSelectionPolicyError::failed("cache input unavailable"))?;
        Ok(cache.device_overlap_blocks() >= self.minimum_blocks)
    }
}
```

### Score Workers

A scorer writes one finite cost per worker into an output slice in candidate order; lower is better by convention. This scorer ranks workers by active requests above the minimum:

```rust
use dynamo_kv_router::plugins::worker_selection::{
    WorkerCandidates, WorkerInputs, WorkerScorer, WorkerSelectionPolicyError,
    WorkerSelectionRequest,
};

struct ActiveRequestsScorer;

impl WorkerScorer for ActiveRequestsScorer {
    fn required_worker_inputs(&self) -> WorkerInputs {
        WorkerInputs::LOAD
    }

    fn score(
        &self,
        _request: &WorkerSelectionRequest<'_>,
        candidates: WorkerCandidates<'_>,
        costs: &mut [f64],
    ) -> Result<(), WorkerSelectionPolicyError> {
        let mut minimum = usize::MAX;
        for candidate in candidates.iter() {
            let load = candidate
                .load()
                .ok_or_else(|| WorkerSelectionPolicyError::failed("load input unavailable"))?;
            minimum = minimum.min(load.active_requests());
        }
        for (candidate, cost) in candidates.iter().zip(costs) {
            let load = candidate
                .load()
                .ok_or_else(|| WorkerSelectionPolicyError::failed("load input unavailable"))?;
            *cost = (load.active_requests() - minimum) as f64;
        }
        Ok(())
    }
}
```

### Pick a Worker

A picker sees every remaining worker and its total cost and returns one row index. Most pick the lowest cost; a picker can also sample, break ties or keep its own state:

```rust
use dynamo_kv_router::plugins::worker_selection::{
    WorkerInputView, WorkerPicker, WorkerSelectionPolicyError, WorkerSelectionRequest,
};

struct LowestCostPicker;

impl WorkerPicker for LowestCostPicker {
    fn pick(
        &self,
        _request: &WorkerSelectionRequest<'_>,
        input: WorkerInputView<'_>,
    ) -> Result<usize, WorkerSelectionPolicyError> {
        input
            .candidates()
            .iter()
            .enumerate()
            .min_by(|(_, left), (_, right)| left.cost().total_cmp(&right.cost()))
            .map(|(row, _)| row)
            .ok_or_else(|| WorkerSelectionPolicyError::failed("no eligible worker"))
    }
}
```

If your policy needs Dynamo's standard picking behavior, reuse `SoftmaxPicker` from `dynamo_kv_router::plugins::worker_selection` instead of implementing softmax yourself. At temperature `0.0` it picks a lowest-cost row, breaking ties uniformly at random; at a positive temperature it samples a range-normalized softmax:

```rust
use dynamo_kv_router::plugins::worker_selection::SoftmaxPicker;

let picker = Box::new(SoftmaxPicker::new(
    context.selection_config().router_temperature(),
));
```

`SoftmaxPicker` is the picker Dynamo's built-in `default` policy uses. A picker from `SoftmaxPicker::new` is lock-free; one from `SoftmaxPicker::with_seed` locks its RNG on each pick. Call `.with_request_temperature_override(true)` when a policy wants to honor `WorkerSelectionRequest::router_temperature_override()`, use `SoftmaxPicker::with_seed(temperature, seed)` for reproducible tests, or call `SoftmaxPicker::pick_index(input.candidates(), temperature)` from inside a custom picker that adds its own affinity logic or per-request temperature calculation.

`pick_index` always draws from the thread-local random number generator, so its picks do not replay. A custom picker that must replay in its tests holds a `SoftmaxPicker::with_seed` picker and delegates to its `pick`. That `pick` samples at the seeded picker's own temperature, or at the request's override when the picker honors one, so a picker that computes its own temperature has no seeded route.

A seeded sequence replays within one Dynamo version, not across versions: the picks follow Dynamo's built-in routing algorithm (see [Policy Stages](custom-routing-api-reference.md#policy-stages)).

### Parse Parameters and Create the Factory

The provider runs once at startup. Validate every parameter there, then capture the values in the factory, which Dynamo calls once per routing partition:

```rust
use std::sync::Arc;

use dynamo_kv_router::plugins::worker_selection::{
    WorkerSelectionPolicyFactory, WorkerSelectionPolicyParameters,
    WorkerSelectionPolicyProviderError,
};
use dynamo_kv_router::plugins::worker_selection::{
    WorkerFilter, WorkerScorer, WorkerSelectionPolicy,
};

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
    let minimum_blocks = parameters.min_device_overlap_blocks;

    Ok(Arc::new(move |context| {
        let filters: Vec<Box<dyn WorkerFilter>> = vec![
            Box::new(MinimumDeviceOverlapFilter { minimum_blocks }),
        ];
        let scorers: Vec<Box<dyn WorkerScorer>> = vec![Box::new(ActiveRequestsScorer)];
        WorkerSelectionPolicy::new_with_filters(
            context.worker_type().as_str(),
            filters,
            scorers,
            Box::new(LowestCostPicker),
        )
    }))
}
```

Branch on `context.worker_type()` when prefill, decode or other pools need different components.

### Register the Policy

Expose a registration function from the policy crate, and call it from the catalog. Choose a stable, unique type name; unknown types, duplicate registrations and invalid parameters stop startup.

```rust
use dynamo_kv_router::plugins::worker_selection::{
    RouterPluginRegistry, WorkerSelectionPolicyRegistryError,
};

pub fn register(
    registry: &mut RouterPluginRegistry,
) -> Result<(), WorkerSelectionPolicyRegistryError> {
    registry.register_worker_selection("least-busy", Arc::new(provider))
}
```

```rust
pub fn register(
    registry: &mut RouterPluginRegistry,
) -> Result<(), WorkerSelectionPolicyRegistryError> {
    acme_routing_policy::register(registry)
}
```

### Configure Each Role

Create `$POLICY_DIR/worker-selection.yaml`:

```yaml
worker_selection:
  aggregated:
    type: least-busy
    parameters:
      min_device_overlap_blocks: 0
  prefill:
    type: least-busy
    parameters:
      min_device_overlap_blocks: 1
  decode:
    type: least-busy
    parameters:
      min_device_overlap_blocks: 0
```

`type` names a registered provider and `parameters` is the mapping it validates; a bare type name works when the provider accepts empty parameters. An omitted role uses the built-in policy. Role rules and override order are in [Worker Selection](../../../../reference/components/frontend-configuration.mdx#worker-selection).

### Test the Policy

```bash
cargo check --manifest-path "$POLICY_DIR/catalog/Cargo.toml"
```

Add one test for each policy decision and one registration test for each type name. `SelectionCase` runs the policy through the router's own selection path. Put tests in a `#[cfg(test)]` module:

```rust
#[cfg(test)]
mod tests {
    use dynamo_kv_router::plugins::testing::{CaseWorker, SelectionCase};
    use dynamo_kv_router::plugins::worker_selection::WorkerWithDpRank;

    use super::*;

    #[test]
    fn prefers_the_worker_with_fewer_requests() {
        let policy = WorkerSelectionPolicy::new(
            "test",
            vec![Box::new(ActiveRequestsScorer)],
            Box::new(LowestCostPicker),
        );
        let selected = SelectionCase::new(160, 16)
            .worker(29, CaseWorker::new().active_requests(4))
            .worker(41, CaseWorker::new().active_requests(1))
            .select(&policy)
            .unwrap();
        assert_eq!(selected, WorkerWithDpRank::from_worker_id(41));
    }
}
```

The test helpers are listed in [Testing Helpers](custom-routing-api-reference.md#testing-helpers).

## Link the Policy Into Dynamo

Both paths use the same policy crate, catalog and YAML file. Choose the process that owns worker selection.

<Tabs>
<Tab title="Python Frontend">

Add the catalog to the Python binding manifest. Keep the dependency alias `dynamo-worker-selection-policy-catalog`:

<Note>
Your catalog is registered alongside the [policies Dynamo ships](#use-a-built-in-policy-first), not instead of them, so both remain selectable. Your catalog cannot reuse a shipped policy's type name; the registry rejects the duplicate at startup rather than overriding it.
</Note>

```bash
# Link the policy catalog into the Python extension.
cargo add \
  --manifest-path "$DYNAMO_DIR/lib/bindings/python/Cargo.toml" \
  --optional \
  --rename dynamo-worker-selection-policy-catalog \
  --path "$POLICY_DIR/catalog" \
  acme-routing-catalog
```

Build the extension with the linked catalog:

```bash
# Build the extension with the custom-policy feature.
cd "$DYNAMO_DIR/lib/bindings/python"
CARGO_TARGET_DIR="$DYNAMO_DIR/target" maturin develop --uv --features custom-policy

# Install the Python package from this checkout.
cd "$DYNAMO_DIR"
uv pip install -e .

# Start the frontend with the policy configuration.
python3 -m dynamo.frontend \
  --router-mode kv \
  --router-policy-config "$POLICY_DIR/worker-selection.yaml"
```

The linked extension also applies custom policies in `python3 -m dynamo.router`. That process waits for a worker model card so it can choose built-in or custom policy behavior from the card's typed role. `DYN_ROUTER_MODEL_CARD_WAIT_SECS` bounds the startup wait and defaults to 600 seconds.

</Tab>
<Tab title="EPP">

Create an EPP crate and add the catalog and runner dependencies:

```bash
# Create the custom EPP binary crate.
cargo init --bin --name acme-epp "$POLICY_DIR/epp"

# Add error handling and the asynchronous runtime.
cargo add --manifest-path "$POLICY_DIR/epp/Cargo.toml" anyhow
cargo add --manifest-path "$POLICY_DIR/epp/Cargo.toml" tokio@=1.48.0 --features macros,rt-multi-thread

# Add the policy catalog and worker-selection API.
cargo add --manifest-path "$POLICY_DIR/epp/Cargo.toml" --path "$POLICY_DIR/catalog" acme-routing-catalog
cargo add --manifest-path "$POLICY_DIR/epp/Cargo.toml" --path "$DYNAMO_DIR/lib/router/kv-router" --features http,ingest-zmq,replica-sync-zmq,peer-recovery dynamo-kv-router

# Add the standard EPP runner.
cargo add --manifest-path "$POLICY_DIR/epp/Cargo.toml" --path "$DYNAMO_DIR/deploy/inference-gateway/ext-proc" dynamo-ext-proc
```

Register the catalog before the standard runner starts:

```rust
use dynamo_ext_proc::run;
use dynamo_kv_router::plugins::RouterPluginRegistry;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let mut registry = RouterPluginRegistry::default();
    acme_routing_catalog::register(&mut registry)?;
    run(Some(registry)).await
}
```

Run the custom binary in standalone mode:

```bash
# Run the linked EPP from its crate directory.
cd "$POLICY_DIR/epp"
DYN_EPP_MODE=standalone DYN_ROUTER_POLICY_CONFIG="$POLICY_DIR/worker-selection.yaml" cargo run --release
```

Standalone EPP supplies `WorkerType::Aggregated` because it selects from one full-request worker pool. It resolves only `worker_selection.aggregated` and logs a startup warning when it ignores a prefill, decode, or encode selection. Its catalog does not need policy types referenced only by those ignored selections.

</Tab>
</Tabs>

### Embed the Router in Rust

The catalog registers providers once. The host calls `resolve_plugins`, on the `plugins::host::RouterPluginRegistryHostExt` trait, which validates the configuration and returns a `RouterPlugins` bundle. The HTTP frontend and the Python router pass the bundle to shared router construction, which builds fresh plugin instances per routing partition; an empty bundle keeps the default selector. Rust embedders start from the host registry, which includes the default policy:

```rust
use dynamo_kv_router::plugins::host::RouterPluginRegistryHostExt;
use dynamo_llm::entrypoint::input::http::HttpFrontend;
use dynamo_router_host::plugins::router_plugin_registry;

let mut registry = router_plugin_registry();
acme_routing_catalog::register(&mut registry)?;
let plugins = registry.resolve_plugins(&kv_router_config)?;
HttpFrontend::default()
    .plugins(plugins)
    .run(distributed_runtime, engine_config)
    .await?;
```

![Your policy crate registers its plugins with catalog::register, and the router policy YAML names them. Both feed the RouterPluginRegistry, which resolve_plugins turns into a RouterPlugins bundle. The HTTP frontend and the Python KvRouter both pass the bundle to shared router construction, which builds one worker selector per router.](../../../../../assets/img/router-plugin-registration.svg)

## API Reference

<a id="public-plugin-api-and-compatibility"></a>
<a id="request"></a>
<a id="session-context"></a>
<a id="optional-worker-inputs"></a>
<a id="experimental-resident-block-counts"></a>
<a id="kvcr-occupancy"></a>
<a id="experimental-decode-progress"></a>

The [Custom Routing API Reference](custom-routing-api-reference.md) covers [modules and compatibility](custom-routing-api-reference.md#public-plugin-api-and-compatibility), [request](custom-routing-api-reference.md#request) and [session](custom-routing-api-reference.md#session-context) accessors, [worker inputs](custom-routing-api-reference.md#optional-worker-inputs), the experimental [resident block counts](custom-routing-api-reference.md#experimental-resident-block-counts), [KVCR occupancy](custom-routing-api-reference.md#kvcr-occupancy) and [decode progress](custom-routing-api-reference.md#experimental-decode-progress), [runtime configuration](custom-routing-api-reference.md#runtime-configuration) and the [policy contract](custom-routing-api-reference.md#policy-contract). For the built-in cost model, see [Routing Concepts](routing-concepts.md); for the standalone selection lifecycle, see [Standalone Selection Service](standalone-selection.md).
