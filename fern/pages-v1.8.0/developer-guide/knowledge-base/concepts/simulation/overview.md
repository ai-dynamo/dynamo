---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Simulation
subtitle: Find a deployment configuration before you spend GPU hours on it
---

Picking parallelism, the split between prefill and decode workers, router settings, and Planner targets by trial on real GPUs is slow and expensive. Dynamo's simulation tools predict how a configuration will perform for your model, GPUs, and traffic, so you test only the few that look best. You then confirm the choice on real hardware by replaying a trace with AIPerf.

## AIConfigurator Is Now AISim

AIConfigurator was renamed AISimulate (AISim) in Dynamo v1.5.0. It now ships as its own Python package, `aisim`, from the [AISimulate repository](https://github.com/ai-dynamo/aisimulate), and Dynamo pins the version it uses. What changed for existing users:

- The `aisimulate` command is the main entry point. The `aiconfigurator` command still works as a legacy name for configuration sizing.
- Performance-model options across the Planner, Mocker, and replay tools moved from `--aic-*` to `--ais-*`, and `DYN_AIC_*` environment variables now fail at startup. See [Deprecations](../../../../../pages-dev/reference/general/releases/deprecations.mdx).
- DynoSim is unchanged. It is Dynamo's own simulator, built into Dynamo, and uses AISim as its engine timing model.

## Use It With Dynamo or On Its Own

| | With Dynamo | On its own |
| --- | --- | --- |
| **What you get** | Simulated runs of a whole Dynamo deployment, including the router and Planner, and a DGD for the configuration you pick | Configuration search and engine timing models for any serving stack |
| **Interface** | DynoSim runs, sweeps, and the mocker engine; output as worker flags or a `DynamoGraphDeployment` | The `aisim` Python package: the `aisimulate` command, and `aiconfigurator` for sizing |
| **What else you need** | A Dynamo install; no GPUs for simulation | Python |
| **Start here** | [DynoSim Overview](../../../../cli/operations/simulation-with-dynosim/overview.md) | [AISim](../../modular-components/ai-simulate-experimental/overview.md) |

For how simulation fits with the other components, see [How Components Connect](../system-architecture/how-components-connect.md).

## Choose a Tool

| Tool | Answers | Status |
| --- | --- | --- |
| **AISim sizing** (the `aiconfigurator` command) | Which parallelism and how many prefill and decode workers fit my model, GPUs, and latency targets? | Shipped |
| **DynoSim** | How does a whole Dynamo deployment, including routing and Planner decisions, behave under my traffic? | Shipped |
| **Mocker** | Can I run Dynamo's real frontend, router, and Planner against simulated engines, without GPUs? | Shipped |
| **AISim search and Sweeper** (`aisimulate predict`, `aisimulate recommend`) | Which configuration is best across a large search space, for any serving stack? | **Experimental.** |

## In This Section

- [DynoSim Overview](../../../../cli/operations/simulation-with-dynosim/overview.md): simulate Dynamo deployment choices before spending GPU time.
- [Run a DynoSim Simulation](../../../../cli/operations/simulation-with-dynosim/dynosim-replay.mdx): replay a trace against a simulated deployment.
- [DynoSim Architecture](dynosim-architecture.md): how the replay harness composes simulated engines, routing, and Planner behavior.
- [Simulation Model](../../../../cli/operations/simulation-with-dynosim/simulation-model.md): what DynoSim models and how.
- [Sweep DynoSim Configurations](../../../../cli/operations/simulation-with-dynosim/dynosim-sweeps.mdx): compare many configurations in one run.
- [Simulate a Local Deployment](../../../../cli/operations/simulation-with-dynosim/mocker-live-simulation.mdx) and [Simulate a Kubernetes Deployment](../../../../kubernetes/operations/simulation-with-dynosim/mocker-live-simulation.mdx): run Dynamo's real components against Mocker engines.
- [AISim](../../modular-components/ai-simulate-experimental/overview.md): backend-neutral simulation and configuration search.

## Related Topics

- [Sizing with AIConfigurator](../../../../kubernetes/disaggregated-serving/sizing-with-aiconfigurator.mdx)
- [Simulate Planner Decisions with AISim](../../modular-components/planner/aisimulate-planner-replay.mdx)
