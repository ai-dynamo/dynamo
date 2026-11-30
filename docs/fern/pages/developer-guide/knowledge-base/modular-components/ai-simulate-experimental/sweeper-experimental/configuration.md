---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Configure a Sweep
subtitle: Core fields, optional adapter-owned search spaces, and the provider interface that adds them
---

`SmartSearchConfig.search_space` contains backend and deployment fields. Optional feature-specific
search spaces are mappings under `SmartSearchConfig.adapters`.

## Top-Level Shape

```yaml
search_space:
  model_name: example/model
  hardware_sku: h200_sxm
  gpu_budget: 32
  deployment_mode: [disagg, agg]
  backend: [vllm, sglang]

adapters:
  example.policy:
    search_space:
      mode: [balanced, latency]

workload:
  isl: 1024
  osl: 128
  request_rate: 4
  num_request_ratio: 10

goal:
  target: throughput_per_gpu

sweep:
  max_rounds: 10
  candidates_per_round: 8
  parallel_evals: 4
```

The adapter value is a search space, not one concrete runtime configuration. Its provider validates
the whole mapping, contributes optimizer dimensions, and later materializes one concrete adapter
configuration for each candidate.

## Backend Fields

| Field | Default | Purpose |
|---|---|---|
| `model_name` | required | model identifier |
| `hardware_sku` | required | AI Configurator system identifier |
| `deployment_mode` | `[disagg, agg]` | deployment branches to search |
| `backend` | `[vllm]` | engine backends to search |
| `gpu_budget` | `32` | maximum GPUs per candidate |
| `min_gpu_budget` | `None` | optional lower bound during enumeration |
| `context_length` | `None` | optional KV-feasibility sequence length |
| `parallel_configs` | `[]` | optional pinned parallel configurations |
| `startup_time` | `None` | optional simulated worker startup time |
| `aic_nextn` | `None` | optional speculative-decoding depth |

Each engine role also has lists for `max_num_batched_tokens` and `max_num_seqs`, plus pinned block
size, GPU-memory-utilization, and prefix-caching fields. A one-item list pins a searched field.

## Pinned Parallel Configurations

Pinning `parallel_configs` requires exactly one deployment mode. An aggregated entry is one shape:

```yaml
search_space:
  deployment_mode: [agg]
  parallel_configs:
    - tp: 4
      attention_dp: 2
      replicas: 2
```

A disaggregated entry contains `prefill` and `decode` shapes. Every pinned shape must be legal,
KV-feasible, and supported by at least one selected backend.

## Provider Selection

Adapter names are provider entry-point names. A provider can be installed through the
`aisim.sweep_config_providers` entry-point group or injected into the `Sweeper` constructor:

```python
sweeper = Sweeper(
    runner_factory=my_runner_factory,
    providers={"example.policy": my_provider},
)
```

Sweeper loads only names present under `adapters`. See [Sweep Configuration
Providers](#sweep-configuration-providers) below for the complete ABI.

## Sampler Algorithm Override

The experimental `AISIMULATE_SWEEPER_VIZIER_ALGO` environment variable overrides the Vizier
algorithm. For example, set it to `RANDOM_SEARCH` to bypass the default GP-bandit designer.
`SPICA_VIZIER_ALGO` remains a deprecated fallback during migration; when both are set, the
AISimulate variable takes precedence.

## Removed KVBM Fields

Sweeper rejects the old KVBM block-count, transfer-bandwidth, offload-batch-size, and cache-hit
fields. The AISimulate engine and replay path do not support them, and they have no adapter
migration.

## Sweep Configuration Providers

A `SweepConfigProvider` lets an optional feature package contribute search dimensions without
making `aisim` depend on that package.

### Contract

```python
class ExampleProvider:
    name = "example.policy"
    api_version = 1

    def generate_search_space(self, search_spec, context):
        return AdapterSearchPlan(
            fragment=SearchSpaceFragment(
                choices_by_branch={
                    "agg": {"mode": list(search_spec["mode"])}
                }
            )
        )

    def materialize_replay(self, plan, selection, context):
        return AdapterReplaySpec(config={"mode": selection["mode"]})
```

`generate_search_space` receives the complete adapter-owned search-space mapping plus an isolated
`SweepContext`. It may validate composite settings, derive dimensions, and store JSON-compatible
state in `AdapterSearchPlan`.

`materialize_replay` receives that plan, one concrete local selection, and an isolated
`CandidateContext`. It returns the concrete adapter config and any versioned `RuntimeHookSpec`
objects needed by replay.

### Registration

Expose a zero-argument factory from the `aisim.sweep_config_providers` entry-point group:

```toml
[project.entry-points."aisim.sweep_config_providers"]
"example.policy" = "example_package.simulation:create_provider"
```

The factory and provider implementation are imported only when configuration selects
`adapters.example.policy`. Direct constructor injection takes precedence over installed entry
points.

### ABI Rules

- `name` must equal the configured adapter key.
- `api_version` must match the core provider API version.
- Plans, concrete config, diagnostics, state, and runtime-hook config must be strict JSON values.
- A provider must not mutate `SweepContext`, `CandidateContext`, or previously returned values.
- Runtime hooks must be declared during search preparation so runner compatibility can be checked
  before runner creation.
- Providers run in the main process. Spawned replay workers receive `ReplaySpec` values only.
