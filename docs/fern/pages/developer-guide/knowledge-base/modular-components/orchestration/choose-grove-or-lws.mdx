---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Choose Grove or LWS
subtitle: What each multinode orchestrator supports, and how to check or change the one a DGD uses
---

Single-node graphs do not need either. With Grove integration on (set `global.grove.enabled: true` when Grove is installed separately, or `global.grove.install: true` to install it with the platform chart; both default to `false`), they still run on Grove, as PodCliques; with Grove off, or a DGD that opts out with `nvidia.com/enable-grove: "false"`, each component becomes a Kubernetes Deployment. A component with `multinode` needs Grove or LeaderWorkerSet (LWS). Use Grove with KAI Scheduler unless your cluster already standardizes on LWS and Volcano and cannot run Grove: it is the recommended path, and the only one with topology placement, startup ordering and the Grove update strategies. This page compares the two for Dynamo 1.8 and shows how to check or change which one a DGD uses. To install either, see [Multinode Orchestration](../../../../kubernetes/installation/multinode-orchestration.md).

## Compare the Orchestrators

| | Grove | LWS (`component` path) | LWS `DisaggregatedSet` |
| --- | --- | --- | --- |
| **Selected** | By default when Grove integration is on | When the DGD does not use Grove | Opt in per DGD with `nvidia.com/enable-disaggregatedset: "true"` |
| **What the operator creates** | One `PodCliqueSet` for the whole graph | One DCD per component; a `LeaderWorkerSet` per multinode component | One `DisaggregatedSet` for the graph |
| **Gang scheduling** | KAI Scheduler (experimental: Volcano), configured by Dynamo | Volcano, configured in the LWS chart; not set up by Dynamo | Volcano, configured in the LWS chart |
| **Topology placement** (`topologyConstraint`) | Yes | No | No |
| **Startup ordering** | Grove `startsAfter` for TensorRT-LLM leaders; vLLM wait-for-leader init container | vLLM wait-for-leader init container; TensorRT-LLM DNS wait in the leader command | As LWS |
| **Rolling updates** | `RollingRecreate` (default), `Coherent`, `OnDelete`, per-component budget | Operator-managed rollout for single-node components only | DisaggregatedSet rollout |
| **Recovery from a lost pod** | Kubernetes restarts the pod; Grove replaces the unit after the termination delay | LWS recreates the whole group at the first container restart | As LWS |
| **Crash loops reported on the DGD** | Yes, `state: failed` | Not for LeaderWorkerSet components | No |
| **Scaling** | DGD or DGDSA replicas, applied to the PodClique or scaling group | DGD or DGDSA replicas, applied to the DCD | DGD or DGDSA replicas |
| **Version needed** | Grove v0.2.0-beta1 or later and its CRDs for Dynamo 1.7 and later | LWS v0.7.0 or later | An LWS release that serves `disaggregatedset.x-k8s.io/v1`; Dynamo builds against LWS v0.10.0 |

The provider is fixed when the DGD is created. A cluster can run both: some DGDs on Grove, others on LWS.

## Check Which Orchestrator a DGD Uses

<Steps>
<Step title="Read the provider annotation">

```bash
kubectl get dgd <dgd-name> -n "$NAMESPACE" -o jsonpath='{.metadata.annotations.nvidia\.com/workload-provider}{"\n"}'
```

The value is `grove`, `component` or `disaggregatedset`. The operator writes it on the first reconcile.

</Step>
<Step title="Read the backing workload for each component">

```bash
kubectl get dgd <dgd-name> -n "$NAMESPACE" -o jsonpath='{range .status.components.*}{.componentKind}{" "}{.componentNames}{"\n"}{end}'
```

Grove components report `PodClique` or `PodCliqueScalingGroup`; LWS components report `LeaderWorkerSet`; single-node components on the `component` path report `Deployment`.

</Step>
</Steps>

## Run a New DGD on LWS When Grove Is Installed

Set the opt-out annotation before you create the DGD. Adding it to an existing DGD does nothing.

```yaml
apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeployment
metadata:
  name: my-graph
  annotations:
    nvidia.com/enable-grove: "false"
    # Optional: use a DisaggregatedSet instead of one LeaderWorkerSet per component.
    # nvidia.com/enable-disaggregatedset: "true"
```

To move an existing DGD to another orchestrator, delete it and create it again with the annotations you want. Before you create the replacement under the same name, wait until all pods of the old DGD are gone; see [Use the variables in a DGD created before 1.6.0](../../../../kubernetes/installation/multinode-orchestration.md#use-the-variables-in-a-dgd-created-before-160) for why.

## Related Topics

- [How a DGD Becomes Pods](how-a-dgd-becomes-pods.mdx)
- [Gang Scheduling and Startup Ordering](gang-scheduling-and-startup-ordering.mdx)
- [Install Dynamo: Multinode](../../../../kubernetes/installation/install-dynamo.md#multinode)
