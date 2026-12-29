---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: How a DGD Becomes Pods
subtitle: The workload provider the operator picks, the Grove resources it renders, and what it adds to each pod
---

When you apply a `DynamoGraphDeployment` (DGD), the Dynamo Operator does not create pods itself. It picks one workload provider for the whole graph, renders that provider's resources, and lets the provider create the pods. This page explains that translation, so you can read what `kubectl get` shows and predict what a manifest change does. It describes Dynamo 1.8 with Grove v0.2.0-beta1.

## Pick a Workload Provider

The first time the operator reconciles a new DGD, it chooses one of three providers and records the choice in the `nvidia.com/workload-provider` annotation on the DGD:

| Provider | Selected when | Renders |
| --- | --- | --- |
| `grove` | Grove integration is enabled in the operator and the DGD does not set `nvidia.com/enable-grove: "false"` | One Grove `PodCliqueSet` for the graph |
| `disaggregatedset` | The DGD sets `nvidia.com/enable-disaggregatedset: "true"` and the Grove path is not selected | One LWS `DisaggregatedSet` |
| `component` | Neither of the above | One `DynamoComponentDeployment` per component, each backed by a Deployment, or by a `LeaderWorkerSet` for a multinode component |

The choice is fixed for the life of the DGD. Installing Grove later, or changing the enable annotations, does not move an existing DGD to another provider. If the chosen provider becomes unavailable, for example because Grove integration was turned off, the DGD reports `Ready=False` with reason `selected_workload_provider_unavailable` instead of switching. To change provider, delete the DGD and create it again.

The operator detects the Grove, LWS and KAI Scheduler APIs when it starts. With the platform chart, Grove and KAI integration are on only when you set `global.grove.install` or `global.grove.enabled`, and `global.kai-scheduler.install` or `global.kai-scheduler.enabled`; LWS is used whenever its API is installed. See [Choose Grove or LWS](choose-grove-or-lws.mdx).

## The Grove Mapping

On the Grove path, one DGD becomes one `PodCliqueSet` (PCS) with a single replica. Each component becomes either a `PodClique` (a set of identical pods) or a `PodCliqueScalingGroup` (a set of PodCliques that scale together):

![Your DGD lists a frontend with 1 replica, a decode worker with 2 replicas and a prefill worker that spans 2 nodes. The Dynamo Operator reads it and creates one PodCliqueSet. Inside it, the frontend and decode components each become a PodClique, with 1 and 2 pods. The multinode prefill component becomes a PodCliqueScalingGroup with a leader PodClique, prefill-ldr, and a worker PodClique, prefill-wkr, of 1 pod each. Grove reads the PodCliqueSet, creates the pods and groups them into PodGangs. KAI Scheduler receives each PodGang and binds its pods to GPU nodes only when the whole gang fits.](../../../../../assets/img/orchestration-dgd-to-pods.svg)

| In the DGD | In Grove |
| --- | --- |
| The DGD | `PodCliqueSet` named after the DGD, `spec.replicas: 1` |
| A single-node component | A `PodClique`; `replicas` is the number of pods |
| A component with `multinode.nodeCount: N` | A `PodCliqueScalingGroup` with two PodCliques: `<component>-ldr` (1 pod) and `<component>-wkr` (N - 1 pods). `replicas` is the number of complete workers |
| `spec.topologyConstraint` | The PCS `topologyConstraint`, with `packDomain` as Grove's `pack.required` |
| `components[].topologyConstraint` | The component's PodClique or scaling group `topologyConstraint` |
| `spec.priorityClassName` | The PCS priority class |
| `components[].providerOverride` | A sparse Grove fragment merged into that component's PodClique or scaling group |

A single-node component also becomes a scaling group, with one single-pod PodClique per replica, when it uses inter-pod GPU Memory Service or sets `experimental.grove.forceScalingGroup: true`.

The PCS keeps the DGD's name while it fits Grove's name budget: the PCS name plus the longest component name must stay within 45 characters. For a multinode component, the length that counts is its name plus its longest role clique name. A longer DGD name is cut and given a 4-character hash suffix. The objects and pods then follow Grove's naming:

| Object | Name pattern | Example for DGD `vllm-disagg` |
| --- | --- | --- |
| PodClique of a single-node component | `<pcs>-0-<component>` | `vllm-disagg-0-frontend` |
| Scaling group of a multinode component | `<pcs>-0-<component>` | `vllm-disagg-0-decode` |
| Leader pod of worker replica `i` | `<pcs>-0-<component>-<i>-<component>-ldr-<suffix>` | `vllm-disagg-0-decode-0-decode-ldr-x7k2p` |
| Worker pod of worker replica `i` | `<pcs>-0-<component>-<i>-<component>-wkr-<suffix>` | `vllm-disagg-0-decode-0-decode-wkr-q4m9z` |

Every pod carries `app.kubernetes.io/part-of=<pcs>`, so `kubectl get pods -l app.kubernetes.io/part-of=vllm-disagg` lists the whole graph. Component names are lowercased in Grove resource names.

Grove then turns the PCS into pods and `PodGang` resources, which tell the scheduler which pods to place together. How it groups them, and what happens when a pod fails, is in [Gang Scheduling and Startup Ordering](gang-scheduling-and-startup-ordering.mdx).

## What the Operator Adds to Each Pod

The operator renders each pod from the component's `podTemplate` and adds what the orchestrator and engine need:

- **Scheduler and queue.** When KAI integration is on, every PodClique gets `schedulerName: kai-scheduler` and the label `kai.scheduler/queue`. The queue is `dynamo` unless the DGD sets `nvidia.com/kai-scheduler-queue`; the operator checks that the queue exists before it renders the PCS. A pod template that names a different scheduler keeps it.
- **Rank and leader address.** Multinode pods in a DGD created by operator 1.6.0 or later get `DYNAMO_RANK` (0 for the leader, 1 to N - 1 for workers) and `DYNAMO_LEADER_ADDRESS` (the leader's DNS name). See [Portable Topology Environment Variables](../../../../kubernetes/installation/multinode-orchestration.md#portable-topology-environment-variables).
- **Engine launch flags.** For a multinode worker the operator adds the backend's distributed flags. vLLM uses its multiprocessing backend (`--distributed-executor-backend mp`, `--nnodes`, `--node-rank`, `--master-addr`, `--master-port 29500`, and `--headless` on workers), or Ray when the DGD sets `nvidia.com/vllm-distributed-executor-backend: ray`. For vLLM the operator adds them only when the worker's parallel size is larger than the GPUs one pod requests, so the pod template must request `nvidia.com/gpu`; without a GPU request the command is left as written. SGLang gets `--dist-init-addr` and `--node-rank`. TensorRT-LLM runs `mpirun` from the leader over SSH to an `sshd` on port 2222 in each worker. To write these commands yourself, use [role-specific pod templates](../../../../kubernetes/installation/multinode-orchestration.md#role-specific-pod-templates).
- **Startup waits.** vLLM multiprocessing workers get a `wait-for-leader-mp` init container; TensorRT-LLM leaders start after their workers. See [Startup Ordering](gang-scheduling-and-startup-ordering.mdx#startup-ordering).
- **Platform settings.** Discovery, NATS and etcd addresses, health probes and the labels `nvidia.com/dynamo-component` and `nvidia.com/dynamo-component-type` that the frontend and Planner use to find workers.

The PCS also gets a headless Service per replica that publishes addresses of pods that are not yet ready, so a worker can resolve its leader before the leader passes its readiness probe.

## The Component and DisaggregatedSet Paths

On the `component` path, the operator creates one `DynamoComponentDeployment` (DCD) per component. A single-node DCD becomes a Kubernetes Deployment; a multinode DCD becomes a `LeaderWorkerSet` with one group per replica. If a DGD has a multinode component and LWS is not installed, the DGD fails with reason `no_multinode_orchestrator_available`.

On the `disaggregatedset` path, the operator creates one LWS `DisaggregatedSet`, whose controller creates the LeaderWorkerSets. It needs an LWS release that serves `disaggregatedset.x-k8s.io/v1`. See [Install Dynamo](../../../../kubernetes/installation/install-dynamo.md#multinode) for the versions.

Grove-only features, such as topology constraints, `providerOverride`, `priorityClassName` and the Grove update strategies, do nothing or are rejected on these paths.

## Read the Result on the DGD

The DGD reports what the provider built:

```bash
kubectl get dgd vllm-disagg -n "$NAMESPACE" -o jsonpath='{.metadata.annotations.nvidia\.com/workload-provider}{"\n"}'
kubectl get dgd vllm-disagg -n "$NAMESPACE" -o jsonpath='{range .status.components.*}{.componentKind}{" "}{.componentNames}{" ready="}{.readyReplicas}{"/"}{.replicas}{"\n"}{end}'
```

`status.components.<name>.componentKind` is `PodClique`, `PodCliqueScalingGroup`, `Deployment` or `LeaderWorkerSet`, and `componentNames` lists the backing resources. `status.state` is `initializing`, `pending`, `successful` or `failed`, and the conditions explain why: `Ready`, `TopologyLevelsAvailable` when a topology constraint is set, and `ScalingDeferred` while a replica change waits for Grove.

## Related Topics

- [Gang Scheduling and Startup Ordering](gang-scheduling-and-startup-ordering.mdx)
- [Orchestration Settings](orchestration-settings.mdx)
- [DynamoGraphDeployment reference](../../../../reference/kubernetes-api/dynamo-graph-deployment.mdx)
- [Grove naming conventions](https://github.com/ai-dynamo/grove/blob/v0.2.0-beta1/docs/user-guide/02_pod-and-resource-naming-conventions/02_naming-conventions.md)
