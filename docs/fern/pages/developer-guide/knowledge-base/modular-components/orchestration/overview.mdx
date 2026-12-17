---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Orchestration Overview
subtitle: How the Dynamo Operator, Grove and KAI Scheduler turn a deployment into running, well-placed pods
---

Orchestration turns the `DynamoGraphDeployment` (DGD) you apply into pods on your GPU nodes, and keeps them in that shape while the Planner scales them and you change them. It handles three things a plain Kubernetes Deployment does not: a worker that spans several nodes starts all of its pods or none of them, those pods start in the order the engine needs, and they land close together on the network.

These pages describe Dynamo 1.8 with Grove v0.2.0-beta1, the version the Dynamo platform chart has bundled since Dynamo 1.7.0. To install the platform and its orchestrators, see [Install Dynamo](../../../../kubernetes/installation/install-dynamo.md) and [Multinode Orchestration](../../../../kubernetes/installation/multinode-orchestration.md).

## What It Does in a Deployment

- **Turns the DGD into workloads.** The Dynamo Operator watches your DGD and renders one workload for the whole graph: by default a Grove `PodCliqueSet`, with one group of pods per component. It also sets the engine's launch flags for multinode workers, such as each pod's rank and its leader's address.
- **Starts multinode workers as a unit.** A worker with `multinode.nodeCount: 2` is two pods that are useless apart. Grove groups them into a gang, and KAI Scheduler binds the gang to nodes only when all of it fits. Without this, half a worker can hold GPUs while it waits for capacity that never comes.
- **Orders startup.** Some engines need one pod up before another starts. For TensorRT-LLM, the leader pod starts after its workers; for vLLM, workers wait for the leader's port.
- **Places pods by topology.** With `topologyConstraint.packDomain`, Grove keeps a worker's pods inside one rack, zone or other domain you define, so tensor-parallel traffic stays on the fast links.
- **Applies scaling and updates.** The Planner, an autoscaler or you change a component's replica count; the operator passes it to Grove, which adds or removes complete workers. Pod template changes roll out with the update strategy you choose.

## The Parts

| Part | What it does | Where it runs |
| --- | --- | --- |
| **Dynamo Operator** | Reconciles DGDs into Grove, LeaderWorkerSet or Deployment workloads; applies replica changes; reports status on the DGD | Installed by the `dynamo-platform` Helm chart |
| **Grove** | Turns a `PodCliqueSet` into pods, gangs (`PodGang`), startup order and topology constraints. Default multinode orchestrator. **Beta.** | Bundled with `global.grove.install=true`, or installed separately |
| **KAI Scheduler** | Gang-aware Kubernetes scheduler: binds each `PodGang` all or nothing, and places it by topology | Bundled with `global.kai-scheduler.install=true`, or installed separately |
| **LeaderWorkerSet (LWS)** | Alternative multinode workload for clusters that do not run Grove; gang scheduling through Volcano | Installed separately |

Each part is optional for single-node graphs: without Grove, the operator runs each component as a Kubernetes Deployment. A component with `multinode` needs Grove or LWS. To compare them, see [Choose Grove or LWS](choose-grove-or-lws.mdx).

## What It Needs and Produces

- **Consumes:** `DynamoGraphDeployment` resources, and replica targets through each component's `DynamoGraphDeploymentScalingAdapter` (DGDSA) or the DGD itself.
- **Produces:** pods with Dynamo's launch configuration, Services, and status on the DGD: `status.components` and the `Ready`, `TopologyLevelsAvailable` and `ScalingDeferred` conditions.
- **Requires:** Kubernetes 1.30 or later and the Dynamo platform chart. For multinode workers, Grove and KAI Scheduler, or LWS and Volcano. For topology placement, Grove with topology-aware scheduling enabled and a `ClusterTopologyBinding`.
- **Talks to:** the [Planner](../planner/overview.md), which writes replica targets. The router and frontend do not depend on which orchestrator placed the workers.

For how orchestration fits with the other components, see [How Components Connect](../../concepts/system-architecture/how-components-connect.md) and [Control Loops](../../concepts/system-architecture/control-loops.md).

## In This Section

<CardGroup cols={2}>
  <Card title="Deploy a Multinode Worker" href="deploy-a-multinode-worker.mdx">
    Run a worker across several nodes and confirm its pods, ranks and gang.
  </Card>
  <Card title="How a DGD Becomes Pods" href="how-a-dgd-becomes-pods.mdx">
    The workload the operator picks, the Grove resources it renders, and the names to look for.
  </Card>
  <Card title="Gang Scheduling and Startup Ordering" href="gang-scheduling-and-startup-ordering.mdx">
    Which pods are scheduled together, what happens when one fails, and who starts first.
  </Card>
  <Card title="Choose Grove or LWS" href="choose-grove-or-lws.mdx">
    What each multinode orchestrator supports, and how to check or change the one a DGD uses.
  </Card>
  <Card title="Pack Workers into a Topology Domain" href="pack-workers-into-a-topology-domain.mdx">
    Keep each worker's pods in one rack, zone or other topology domain.
  </Card>
  <Card title="Scale Worker Replicas" href="scale-worker-replicas.mdx">
    Change replicas by hand, with an autoscaler, or with the Planner, and see where the change goes.
  </Card>
  <Card title="Roll Out a Change" href="roll-out-a-change.mdx">
    Pick an update strategy and watch a pod template change roll through the workers.
  </Card>
  <Card title="Orchestration Settings" href="orchestration-settings.mdx">
    Every Helm value, DGD annotation and field that controls orchestration.
  </Card>
  <Card title="Troubleshoot Orchestration" href="troubleshoot-orchestration.mdx">
    Pods stuck Pending, half-scheduled workers, rejected manifests and stalled updates.
  </Card>
</CardGroup>

## Advanced: Use It Without the Rest of Dynamo

Grove is a standalone Kubernetes project. You can run any multi-pod workload with it, without the Dynamo Operator: you write the `PodCliqueSet` yourself, and get the same gang scheduling, startup ordering and topology placement. Start with the [Grove quickstart](https://github.com/ai-dynamo/grove/blob/v0.2.0-beta1/docs/quickstart.md) and its [core concepts guide](https://github.com/ai-dynamo/grove/blob/v0.2.0-beta1/docs/user-guide/01_core-concepts/01_overview.md). You need Kubernetes, Grove, and a gang-aware scheduler backend such as KAI Scheduler; Grove's default `default-scheduler` backend schedules pods one at a time.

The Dynamo Operator itself deploys only Dynamo components; it is not useful without them.
