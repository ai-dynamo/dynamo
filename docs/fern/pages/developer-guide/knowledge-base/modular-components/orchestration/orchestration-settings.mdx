---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Orchestration Settings
subtitle: Helm values, DGD annotations and fields, generated names, injected variables and status for orchestration
---

Every setting that changes how Dynamo places, gangs, scales or updates pods, in one place. Values are for Dynamo 1.8 (platform chart 1.8.0) with the bundled Grove v0.2.0-beta1 and KAI Scheduler v0.17.0. For the complete DGD schema, see the [DynamoGraphDeployment reference](../../../../reference/kubernetes-api/dynamo-graph-deployment.mdx) and the [shared component fields](../../../../reference/kubernetes-api/dynamo-component-deployment.mdx#shared-component-spec).

## Platform Chart Values

Set these on the `dynamo-platform` chart. The operator reads the orchestrator settings when it starts.

| Value | Default | Effect |
| --- | --- | --- |
| `global.grove.install` | `false` | Install the bundled Grove (v0.2.0-beta1) cluster-wide and turn on Grove integration |
| `global.grove.enabled` | `false` | Turn on Grove integration for a Grove you installed separately. The operator fails to start if the Grove API is missing |
| `global.kai-scheduler.install` | `false` | Install the bundled KAI Scheduler (v0.17.0) and turn on KAI integration. With Grove integration also on, the chart refuses to install with a `CONFIGURATION ERROR` unless `kai-scheduler.scheduler.args.default-staleness-grace-period` is `-1s` (pass it with `--set-string`) |
| `global.kai-scheduler.enabled` | `false` | Turn on KAI integration for a KAI Scheduler you installed separately. The chart creates the `dynamo-default` and `dynamo` queues in both cases |
| `global.kai-scheduler.schedulerName` | `kai-scheduler` | Scheduler name set on Grove pods. A custom name requires `install=false` and a Grove that maps the name to its KAI backend |
| `global.volcano-scheduler.enabled` | `false` | **Experimental.** Use Volcano as Grove's gang scheduler. Cannot be combined with KAI integration |
| `grove.crdInstaller.upgradeCRDs` | `true` | Upgrade the bundled Grove's CRDs before its operator starts |
| `grove.config.topologyAwareScheduling.enabled` | `false` | Grove subchart value. Required for `topologyConstraint` |
| `dynamo-operator.dynamo.groveTerminationDelay` | `4h` | How long a Grove PodClique or scaling group may stay below its minimum before Grove replaces it. The operator's built-in default without this value is `15m` |
| `dynamo-operator.grovePreflight.enabled` | `true` | Before install or upgrade, check that a separately installed Grove is at least the pinned version |
| `dynamo-operator.grovePreflight.namespace`, `.deploymentName` | empty | Locate the external Grove controller when discovery is ambiguous |
| `kaiQueueWait.enabled` | `true` | Hold the queue creation hooks until the bundled KAI queue webhook is serving |

LeaderWorkerSet has no chart value: the operator uses it whenever the `leaderworkerset.x-k8s.io` API is installed, and the DisaggregatedSet path whenever LWS also serves `disaggregatedset.x-k8s.io/v1`.

## DGD Annotations

Set these in the DGD's `metadata.annotations`.

| Annotation | Values | Effect |
| --- | --- | --- |
| `nvidia.com/enable-grove` | `"false"` | At creation, do not use Grove for this DGD. Ignored after the provider is chosen |
| `nvidia.com/enable-disaggregatedset` | `"true"` | At creation, use an LWS DisaggregatedSet when the Grove path is not selected |
| `nvidia.com/workload-provider` | `grove`, `component`, `disaggregatedset` | Written by the operator on first reconcile; records the provider. Do not set it |
| `nvidia.com/kai-scheduler-queue` | Queue name | KAI queue for the DGD's pods. Default `dynamo`. The queue must exist |
| `nvidia.com/volcano-queue` | Queue name | **Experimental.** Volcano queue when Volcano integration is on |
| `nvidia.com/grove-update-strategy` | `RollingRecreate`, `Coherent`, `OnDelete` | Grove update strategy. Default `RollingRecreate`. See [Roll Out a Change](roll-out-a-change.mdx) |
| `nvidia.com/vllm-distributed-executor-backend` | `mp`, `ray` | Launch backend for multinode vLLM tensor or pipeline parallelism. Default `mp` for DGDs created by operator 1.0.0 or later |

## DGD Fields

Fields marked **fixed** cannot change after the DGD is created; delete and recreate the DGD to change them.

| Field | Effect |
| --- | --- |
| `spec.topologyConstraint.clusterTopologyName` | Grove `ClusterTopologyBinding` that defines the domains. Required when any topology constraint is set. **Fixed** |
| `spec.topologyConstraint.packDomain` | Domain that each gang of the graph must fit in (Grove `pack.required`). Required unless a component sets its own. **Fixed** |
| `spec.components[].topologyConstraint.packDomain` | Domain for the component's pods, or for each replica of a multinode component. Same as or narrower than the deployment's. **Fixed** |
| `spec.components[].multinode.nodeCount` | Pods per worker. More than 1 makes the component a scaling group with `-ldr` and `-wkr` PodCliques. Switching a component between single-node and multinode is rejected |
| `spec.components[].replicas` | Pods for a single-node component, complete workers for a multinode one. Owned by the DGDSA when `scalingAdapter` is set |
| `spec.components[].scalingAdapter` | `{}` creates a DGDSA with a scale subresource |
| `spec.components[].providerOverride` | Grove fragment for the component: `topologyConstraint`, native `minAvailable`, `rollingUpdate.maxUnavailable`. The minimum is **fixed**; the budget can change. See [ProviderOverride](../../../../reference/kubernetes-api/dynamo-graph-deployment.mdx#provideroverride) |
| `spec.components[].roles[].podTemplate` | Separate leader and worker pod templates for a multinode component. See [Role-Specific Pod Templates](../../../../kubernetes/installation/multinode-orchestration.md#role-specific-pod-templates) |
| `spec.components[].experimental.grove.forceScalingGroup` | **Experimental.** Render a single-node component as a scaling group with one single-pod PodClique per replica, so replicas above `minAvailable` get their own gangs. **Fixed** |
| `spec.components[].minAvailable` | **Deprecated.** Use the native minimum in `providerOverride`. **Fixed** |
| `spec.providerOverride` | Grove fragment for the PodCliqueSet; only `spec.template.topologyConstraint`. Cannot be combined with typed `topologyConstraint` |
| `spec.priorityClassName` | Priority class of the PodCliqueSet. Rejected unless the DGD is on the Grove path |
| `spec.restart` | A new `id` restarts components, `Sequential` (default) or `Parallel` |

## Generated Grove Objects

For a DGD named `<dgd>` whose name fits the budget (PCS name plus the longest component name at most 45 characters, where a multinode component counts its name plus its longest role clique name; longer names are cut and given a 4-character hash):

| Object | Name |
| --- | --- |
| PodCliqueSet | `<dgd>` |
| PodClique of a single-node component | `<dgd>-0-<component>` |
| PodCliqueScalingGroup of a multinode component | `<dgd>-0-<component>` |
| PodClique of replica `i` of a multinode component | `<dgd>-0-<component>-<i>-<component>-ldr`, `<dgd>-0-<component>-<i>-<component>-wkr` |
| DGDSA | `<dgd>-<component>` |
| vLLM wait-for-leader ConfigMap | `<dgd>-wait-leader-script`, one per DGD with a multinode component |

Short names for `kubectl`: `dgd`, `dgdsa`, `pcs`, `pcsg`, `pclq`, `pg` (PodGang), `ctb` (ClusterTopologyBinding).

## Pod Labels and Variables

| Name | Kind | Set by | Value |
| --- | --- | --- | --- |
| `app.kubernetes.io/part-of` | Label | Grove | PodCliqueSet name |
| `grove.io/podclique`, `grove.io/podcliquescalinggroup`, `grove.io/podgang` | Label | Grove | Owning PodClique, scaling group and PodGang |
| `nvidia.com/dynamo-component`, `nvidia.com/dynamo-component-type` | Label | Operator | Component name and type |
| `kai.scheduler/queue` | Label | Operator | KAI queue, when KAI integration is on |
| `DYNAMO_RANK` | Env | Operator | Node rank in a multinode worker: 0 for the leader. DGDs created by operator 1.6.0 or later |
| `DYNAMO_LEADER_ADDRESS` | Env | Operator | Leader DNS name. DGDs created by operator 1.6.0 or later |
| `GROVE_PCSG_NAME`, `GROVE_PCSG_INDEX`, `GROVE_PCSG_POD_INDEX`, `GROVE_HEADLESS_SERVICE` | Env | Grove | Grove's own discovery variables. See [Grove environment variables](https://github.com/ai-dynamo/grove/blob/v0.2.0-beta1/docs/user-guide/03_environment-variables-for-pod-discovery/02_env_var_reference.md) |
| `grove.io/podgang-pending-creation` | Scheduling gate | Grove | Holds a pod until its PodGang exists |

## DGD Status

| Field or condition | Meaning |
| --- | --- |
| `status.state` | `initializing`, `pending`, `successful` or `failed` |
| `status.components.<name>.componentKind` | `PodClique`, `PodCliqueScalingGroup`, `Deployment` or `LeaderWorkerSet` |
| `status.components.<name>.replicas`, `.updatedReplicas`, `.readyReplicas` | Desired, on the current template, and ready replicas |
| `Ready` condition | The graph is serving. Failure reasons include `no_multinode_orchestrator_available`, `selected_workload_provider_unavailable`, `failed_to_reconcile_the_resources` and `component_crash_looping` |
| `TopologyLevelsAvailable` condition | Set when a topology constraint is configured. `True` / `AllTopologyLevelsAvailable`; `False` / `TopologyLevelsUnavailable` or `TopologyDefinitionNotFound`; `Unknown` / `TopologyConditionPending` |
| `ScalingDeferred` condition | `True` / `GroveUpdatePending` while a replica change waits for Grove to observe the PodCliqueSet or for a `Coherent` rollout to finish |

## Version Compatibility

| Dynamo | Bundled Grove | Minimum external Grove | Bundled KAI Scheduler |
| --- | --- | --- | --- |
| 1.6.x | v0.1.0-alpha.14 | v0.1.0-alpha.14 | v0.17.0 |
| 1.7.x and 1.8.x | v0.2.0-beta1 | v0.2.0-beta1, with matching CRDs | v0.17.0 |

Grove v0.2.0-beta1 stores its resources as `grove.io/v1beta1`; Dynamo still reads and writes `grove.io/v1alpha1` through Grove's conversion webhook, so that webhook must be reachable. For older Dynamo releases, see the compatibility matrix in [Install Dynamo](../../../../kubernetes/installation/install-dynamo.md#multinode).
