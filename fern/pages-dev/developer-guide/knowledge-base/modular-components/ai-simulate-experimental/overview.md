---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: AISimulate
subtitle: Backend-neutral simulation and configuration-search tools
---

<Warning>
**Experimental.** AISimulate is intended for evaluation and feedback, not production capacity
planning. Its Python APIs, configuration schemas, search results, and deployment output may
change without a standard deprecation period.
</Warning>

AISimulate is a standalone Python distribution. It provides inference-engine forward-pass
simulation, deployment simulation, and search without depending on `ai-dynamo`.

Use `aisimulate predict --stack engine` for an engine-only prediction. Use `aisimulate predict
--stack dynamo` to add Dynamo Router and Planner adapters. Both commands read the same YAML schema;
the `ai-dynamo` package owns and validates the optional `router` and `planner` sections. Use
`aisimulate recommend` with the same stack selection to search configuration domains.

<Warning>
The former Dynamo online replay adapter has no replacement in the unified CLI yet. `aisimulate
predict` and `aisimulate recommend` are offline-only. Online replay will return in a future
release.
</Warning>

## Sweeper

Sweeper searches backend deployment settings against an injected replay runner.
Its core owns backend search, candidate orchestration, scoring, and the versioned `ReplaySpec`
contract.

Optional adapters extend the search without adding a Dynamo dependency to AISimulate. The
`ai-dynamo` wheel registers the `dynamo.planner` and `dynamo.router` adapters. Selecting either
adapter imports its Dynamo implementation and adds a versioned runtime hook to the replay
specification.

KVBM search settings are deprecated and are not supported by the AISimulate engine and replay
path. They have no adapter migration.

Sweeper searches deployment configurations with a black-box optimizer. It turns every suggestion
into a versioned `ReplaySpec`, sends that specification to an injected `RunnerFactory`, and returns
ranked candidates or a Pareto front.

The `aisim` package owns only backend-neutral simulation behavior. Optional feature packages
can register a `SweepConfigProvider` that contributes search dimensions and materializes its part
of a replay. Sweeper imports a provider only when its adapter name appears in the configuration.

### Start Here

- [Run Your First Sweep](sweeper-experimental/quickstart.md) runs a small backend-neutral sweep.
- [Sweep walkthrough](sweeper-experimental/quickstart.md#walk-through-a-sweep-configuration) explains a complete sweep configuration.
- [Architecture](#sweeper-architecture) shows the provider, replay, and worker boundaries.
- [Configure a Sweep](sweeper-experimental/configuration.md) describes core and adapter-owned search spaces.
- [Traffic](sweeper-experimental/traffic.md) defines trace, request-rate, concurrency, and KV-load workloads.
- [Optimization Goals](sweeper-experimental/optimization-goals.md) defines scalar and Pareto objectives.
- [Results](sweeper-experimental/quickstart.md#read-the-results) describes `ReplaySpec` and `Candidate` output.
- [Sweep Configuration Providers](sweeper-experimental/configuration.md#sweep-configuration-providers) documents the extension ABI.

### Python Entry Point

`Sweeper` is the only public execution interface. Supply a replay runtime explicitly:

```python
from aisim.sweeper import SmartSearchConfig, Sweeper

config = SmartSearchConfig.from_yaml("sweep.yaml")
candidates = Sweeper(runner_factory=my_runner_factory).run(config)
```

For the public YAML contract and stack discovery, use `aisimulate recommend --config
recommendation.yaml`. The `Sweeper` class remains available for callers that need the legacy Python
SDK configuration and an explicitly injected runtime.

### Compatibility

- A provider is imported only when its adapter name appears under `adapters`.
- The runner advertises supported `ReplaySpec` versions, backend/topology pairs, and runtime hooks
  before a study starts.
- Every `Sweeper.run` call owns fresh optimizer studies, result caches, runners, and worker pools.
- KVBM search fields are rejected. The AISimulate engine and replay path do not support those
  fields and provide no adapter migration for the old host or disk offload settings.

## Sweeper Architecture

A `SmartSearchConfig` combines backend knobs, optional adapter search spaces, a workload, an
optimization goal, and sweep run control. A `Sweeper` composes that configuration with an injected
replay runtime.

### Ownership

| Layer | Owns | Does not own |
|---|---|---|
| Sweeper core | backend search, parallel enumeration, optimizer orchestration, scoring, cache, worker lifecycle | feature-specific policy semantics or a concrete replay runtime |
| `SweepConfigProvider` | feature-specific search-space generation and per-candidate replay materialization | optimizer execution, scoring, or process pools |
| Replay runner | execution of a complete `ReplaySpec` and declaration of supported backends and hooks | optimizer suggestions or provider search-space generation |

### Sweep Flow

![Setup, in the main process: validate the SmartSearchConfig, preflight the runner's capabilities, enumerate backend branches, resolve the configured SweepConfigProvider adapters, and generate namespaced search dimensions. The search loop then asks the sampler for a suggestion, materializes backend and adapter configuration, and builds a serializable ReplaySpec. A worker process runs the replay with its reused runner. The main process scores the result and tells the sampler, then asks for the next trial. When the search finishes, it ranks candidates or computes the Pareto front.](../../../../../assets/img/simulation-sweeper-flow.svg)

Provider code runs in the main process. Worker tasks receive only a serializable `ReplaySpec`; they
do not import or pickle provider objects. Each worker creates one runner and reuses it for candidate
replays.

### Provider Preparation

A provider implements two operations:

1. `generate_search_space(search_spec, context)` validates the complete adapter-owned search space
   and returns branch-specific parameters plus reusable prepared state.
2. `materialize_replay(plan, selection, context)` turns one namespaced selection into an
   `AdapterReplaySpec` with concrete configuration and optional runtime hooks.

Sweeper namespaces provider parameters as `adapter::<adapter name>::<local parameter>`. This avoids
collisions without adding feature-specific fields to the core schema.

### Replay and Failure Semantics

Before execution, `RunnerCapabilities` verifies the replay-spec version, backend/topology pair, and
every runtime hook. Unsupported combinations fail before the optimizer spends trials on them.

Optimizer ask/tell stays in the main process. Exact repeated suggestions use a run-local result
cache. Candidate build failures, replay failures, GPU-budget violations, and timeouts become
infeasible trials. Parallel evaluation uses spawned worker processes and worker-sized waves; a
timed-out pool is terminated and replaced.

## Install

Released `dynamo-planner` images bundle matching Dynamo and AISimulate artifacts. The AISimulate
Python wheel and Rust crate must come from the same source revision.

For Dynamo source development, follow [Dynamo Sweeper Integration](sweeper-experimental/dynamo-integration.md#install)
to install the dependency declared by your checkout and rebuild the matching Dynamo bindings.

## Examples

- [Example: GLM-5-FP8 Pareto Sweep](sweeper-experimental/glm-5-fp8-pareto-sweep.md)
- [Example: Router End-to-End Latency Sweep](sweeper-experimental/router-end-to-end-latency-sweep.md)
- [Example: Planner Goodput-per-GPU Sweep](sweeper-experimental/planner-goodput-per-gpu-sweep.md)
