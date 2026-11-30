---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Run Your First Sweep
subtitle: Install Sweeper, configure a replay-backed search, run it, and read the ranked candidates
---

## Install and Run

From the Dynamo checkout root, install the AISimulate dependency declared by that checkout:

```bash
python3 -m pip install -r container/deps/requirements.aisimulate.txt
```

If you use the Dynamo replay runner, complete [Dynamo Sweeper Integration](dynamo-integration.md#install)
to build bindings against the matching AISimulate Rust crate.

Sweeper requires a `RunnerFactory` supplied by the application that owns replay execution:

```python
from aisim.sweeper import SmartSearchConfig, Sweeper

config = SmartSearchConfig.from_yaml("sweep.yaml")
sweeper = Sweeper(runner_factory=my_runner_factory, show_progress=False)
candidates = sweeper.run(config)
```

Set `sweep.parallel_evals` above one to use spawned worker processes. Scripts using that mode must
guard their entrypoint with `if __name__ == "__main__":`.

The walkthrough below builds a complete configuration. To add feature-specific search dimensions, see
[Sweep Configuration Providers](configuration.md#sweep-configuration-providers).

## Walk Through a Sweep Configuration

### 1. Define the Backend Search

Choose a model, hardware system, deployment modes, backends, and GPU budget:

```yaml
search_space:
  model_name: meta-llama/Meta-Llama-3.1-8B
  hardware_sku: gb200
  deployment_mode: [agg]
  backend: [trtllm]
  gpu_budget: 8
```

Sweeper enumerates legal parallel configurations, removes unsupported runner topologies, and adds
the active engine-role knobs to the optimizer study.

### 2. Define One Workload and Goal

```yaml
workload:
  isl: 1024
  osl: 128
  request_rate: 4
  num_request_ratio: 10

goal:
  target: throughput
```

Every candidate is evaluated against this workload. See [Traffic](traffic.md) for trace and
closed-loop alternatives, and [Optimization Goals](optimization-goals.md) for SLA and Pareto modes.

### 3. Control the Sweep

```yaml
sweep:
  max_rounds: 2
  candidates_per_round: 4
  parallel_evals: 2
  max_eval_seconds: 300
```

Each round is a barrier: the sampler asks for unique candidates, replay evaluates them, and then
the scores are reported back together. `parallel_evals` controls replay worker fan-out.

### 4. Add Optional Feature Search

An installed or injected provider owns the schema below its adapter name:

```yaml
adapters:
  example.policy:
    search_space:
      mode: [balanced, latency]
```

The provider receives the complete `search_space` mapping. It does not receive a preselected
concrete feature configuration.

### 5. Run and Inspect

```python
sweeper = Sweeper(
    runner_factory=my_runner_factory,
    providers={"example.policy": my_provider},
)
candidates = sweeper.run(config)

for candidate in candidates[:5]:
    print(candidate.score, candidate.used_gpus, candidate.config)
```

The same `Sweeper` instance can run multiple configurations. Studies, caches, and process pools are
new for every call.

## Read the Results

Sweeper materializes every optimizer suggestion in the main process. It unrolls the backend
selection, asks each configured provider for its concrete adapter configuration and runtime hooks,
then constructs a `ReplaySpec`.

### Replay Specification

`ReplaySpec` version 1 contains:

- a `BackendDeploymentSpec` with topology, backend version, engine arguments, and worker counts;
- the validated workload and optimization goal;
- concrete concurrency when KV-load search derives it;
- concrete adapter configurations and their runtime hooks.

`RunnerCapabilities.require_compatible` checks the version, backend/topology pair, and hooks before
execution. `canonical_json` creates deterministic strict JSON and rejects non-finite values.

### Candidate Output

For a scalar goal, `Sweeper.run` returns feasible `Candidate` objects sorted best-first. Each
candidate contains:

| Field | Meaning |
|---|---|
| `config` | unrolled backend sample plus nested concrete adapter configuration |
| `used_gpus` | total GPUs assigned to the deployment |
| `metrics` | normalized values returned by replay |
| `score` | objective normalized so larger is better |
| `objectives` | raw per-objective values for Pareto searches; otherwise `None` |

For `goal.target: pareto`, the result contains only non-dominated candidates and preserves each
objective's natural direction.

```python
candidates = sweeper.run(config)
best = candidates[0]
print(best.config)
print(best.metrics)
```

Exact repeated suggestions reuse a result from the current `run` call. The cache does not persist
between calls, even when the same `Sweeper` instance is reused.
