---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Troubleshoot Orchestration
subtitle: Start from the symptom - stuck or half-scheduled workers, rejected manifests, evictions, and stalled scaling or rollouts
---

Find the symptom in the table, then open its entry. Most entries start from three views: the DGD's status, the Grove resources, and the scheduler's events. This page describes Dynamo 1.8 with Grove v0.2.0-beta1 and KAI Scheduler v0.17.0.

```bash
kubectl get dgd <dgd> -n "$NAMESPACE" -o jsonpath='{.status.state}{"\n"}{range .status.conditions[*]}{.type}={.status} {.reason}: {.message}{"\n"}{end}'
kubectl get pcs,pcsg,pclq,pg -n "$NAMESPACE"
kubectl get events -n "$NAMESPACE" --sort-by=.lastTimestamp | tail -30
```

| Symptom | Entry |
| --- | --- |
| Pods stay `Pending` or `SchedulingGated` | [Pods stay Pending or SchedulingGated](#pods-stay-pending-or-schedulinggated) |
| Some workers run, the rest stay `Pending` | [Only some workers start](#only-some-workers-start) |
| The DGD fails before any pod exists | [The DGD fails with no pods](#the-dgd-fails-with-no-pods) |
| Admission rejects a topology constraint, or `TopologyLevelsAvailable` is not `True` | [Topology constraint errors](#topology-constraint-errors) |
| A worker pod stays in `Init` | [A worker stays in Init](#a-worker-stays-in-init) |
| All pods of a worker are evicted about a minute after one fails | [A whole worker is evicted after one pod fails](#a-whole-worker-is-evicted-after-one-pod-fails) |
| Every component is recreated after a long outage | [The whole deployment is recreated](#the-whole-deployment-is-recreated) |
| A replica change does not take effect | [Scaling does not take effect](#scaling-does-not-take-effect) |
| A rollout never finishes | [A rollout does not finish](#a-rollout-does-not-finish) |
| The operator does not start, or Grove status is stale after an upgrade | [The operator fails after a Grove upgrade](#the-operator-fails-after-a-grove-upgrade) |

## Pods Stay Pending or SchedulingGated

`SchedulingGated` means Grove has not yet created the pod's PodGang; `Pending` means the scheduler has the gang but cannot place it.

<AccordionGroup>
<Accordion title="Check the gang and the scheduler's reason">

```bash
kubectl get pg -n "$NAMESPACE"
kubectl describe pg <podgang> -n "$NAMESPACE"
kubectl get podgroups.scheduling.run.ai -n "$NAMESPACE"
kubectl describe pod <pending-pod> -n "$NAMESPACE"
```

The pod's events and the KAI `PodGroup` say why the gang does not fit: not enough GPUs, a queue over quota, a node selector or taint, or a topology domain without room.

Read the PodGang's conditions, not the `PHASE` column of `kubectl get pg`. With Grove v0.2.0-beta1 the phase can stay `Pending` after every pod is running; the `Scheduled` and `Ready` conditions in `kubectl describe pg` are the ones that change. `kubectl` also warns that `pg` could mean `podgroups.scheduling.run.ai`; it resolves to the PodGang.

</Accordion>
<Accordion title="The whole first gang must fit at once">

A new DGD starts only when one pod of every single-node component and one complete replica of every multinode component fit together; see [Anchor and Tail Gangs](gang-scheduling-and-startup-ordering.mdx#anchor-and-tail-gangs). Free capacity, reduce the first replica's size, or check the sum of GPUs that gang needs.

</Accordion>
<Accordion title="The pods are not using KAI Scheduler">

```bash
kubectl get pods -n "$NAMESPACE" -l app.kubernetes.io/part-of=<pcs> -o custom-columns=POD:.metadata.name,SCHEDULER:.spec.schedulerName
```

Pods should show `kai-scheduler`. If they show `default-scheduler`, KAI integration is off in the operator (set `global.kai-scheduler.enabled` or `global.kai-scheduler.install`), or the pod template sets another `schedulerName`. Without a gang-aware scheduler, pods are placed one at a time and a worker can be half-scheduled.

</Accordion>
<Accordion title="Pods stay SchedulingGated">

The Grove operator creates the PodGang after it creates the pods. If pods stay gated, check that the Grove operator is running and read its logs for the PodCliqueSet.

</Accordion>
</AccordionGroup>

## Only Some Workers Start

This is expected when the cluster has room for some workers but not all. Each multinode replica above the component's `minAvailable` is its own gang and starts when it fits. Check `kubectl get pg -n "$NAMESPACE"`: the gangs still waiting belong to the workers that are not running. Add capacity or lower `replicas`.

## The DGD Fails with No Pods

Read the `Ready` condition's reason and message.

<AccordionGroup>
<Accordion title="no_multinode_orchestrator_available">

The DGD is on the `component` path, has a multinode component, and LWS is not installed. Either install LWS, or install Grove, enable its integration, and recreate the DGD. The provider of an existing DGD does not change. See [Choose Grove or LWS](choose-grove-or-lws.mdx).

</Accordion>
<Accordion title="selected_workload_provider_unavailable">

The DGD was created on Grove or DisaggregatedSet, and that integration is now off or its API is gone. The operator does not fall back to another provider. Restore the integration, or delete and recreate the DGD.

</Accordion>
<Accordion title="kai-scheduler queue validation failed">

The KAI queue named by `nvidia.com/kai-scheduler-queue`, or the default `dynamo` queue, does not exist. Check `kubectl get queues.scheduling.run.ai`. The platform chart creates `dynamo-default` and `dynamo` when KAI integration is on; create any other queue yourself.

</Accordion>
<Accordion title="A Grove webhook rejects the PodCliqueSet">

The message names the field. Known cases:

- **`must be no more than 63 bytes`** on `nvidia.com/dynamo-namespace`. The default Dynamo namespace is `<kubernetes-namespace>-<dgd-name>`, and it is written to a label. Shorten the Kubernetes namespace or the DGD name so the two together, with the hyphen, fit in 63 characters. Tracked in [#16362](https://github.com/ai-dynamo/dynamo/issues/16362).
- **`replicas: Invalid value: 0`** with `minAvailable must not be greater than replicas` on a scaling group. A multinode Grove component cannot be created with `replicas: 0`. Create it with `replicas: 1` and scale it down. Tracked in [#16547](https://github.com/ai-dynamo/dynamo/issues/16547).
- A topology constraint while Grove's topology-aware scheduling is off. See [Topology constraint errors](#topology-constraint-errors).

</Accordion>
</AccordionGroup>

## Topology Constraint Errors

<AccordionGroup>
<Accordion title="Admission rejects the DGD">

| Message | Fix |
| --- | --- |
| `references a ClusterTopologyBinding resource that was not found` | Create the binding first, or fix `clusterTopologyName` |
| `does not exist in ClusterTopologyBinding "<name>"; available domains: [...]` | Use a domain the binding defines |
| `must be equal to or narrower than the deployment-level domain` | Make the component's domain the same as or narrower than `spec.topologyConstraint.packDomain` |
| `is required when any component topology constraint is set` | Add `spec.topologyConstraint.clusterTopologyName` |
| `is immutable and cannot be added, removed, or changed after creation` | Delete and recreate the DGD |

Grove checks the constraint later, when the operator creates the PodCliqueSet. If Grove's topology-aware scheduling is off, the DGD is admitted but goes to `failed` with `Ready=False` and the message `topology constraints are not allowed when Topology Aware Scheduling is disabled`. Turn it on (see [Pack Workers into a Topology Domain](pack-workers-into-a-topology-domain.mdx)), then delete and recreate the DGD.

</Accordion>
<Accordion title="TopologyLevelsAvailable is False or Unknown">

| Reason | Meaning |
| --- | --- |
| `TopologyDefinitionNotFound` | The `ClusterTopologyBinding` was deleted after the DGD was created |
| `TopologyLevelsUnavailable` | A domain the DGD uses was removed from the binding. The DGD also emits a `Topology constraints no longer enforced` warning event |
| `TopologyConditionPending` | Grove has not reported yet. If it persists, check that Grove's topology-aware scheduling is on: `grove.config.topologyAwareScheduling.enabled=true` for the bundled Grove |

Restore the binding or its levels; Grove re-evaluates on the next reconcile.

</Accordion>
<Accordion title="Pods stay Pending with a constraint">

`packDomain` is a hard requirement. If no single domain has room for the gang, its pods wait. Check free GPUs per domain with `kubectl get nodes -L <domain-label>`, and compare with the gang's size.

</Accordion>
</AccordionGroup>

## A Worker Stays in Init

- **vLLM worker pod, init container `wait-for-leader-mp`.** It waits for the leader's port 29500. Read the leader pod's logs: the leader may still be loading the model or may have failed.
- **TensorRT-LLM leader pod, init container `grove-initc`.** Grove holds the leader until its worker pods are ready. Read the worker pods' status and logs.

```bash
kubectl logs <pod> -n "$NAMESPACE" -c <init-container>
```

## A Whole Worker Is Evicted After One Pod Fails

KAI Scheduler evicts the rest of a gang that has stayed short of its minimum for longer than its staleness grace period, 60 seconds by default. Grove v0.2.0-beta1 does not set a per-gang period, so a multinode worker that loses one pod for a minute loses all of them. To leave recovery to Grove's termination delay, set KAI's cluster-wide `default-staleness-grace-period` to `-1s`, as the managed install in [Multinode Orchestration](../../../../kubernetes/installation/multinode-orchestration.md) does. See [When a Pod Fails](gang-scheduling-and-startup-ordering.mdx#when-a-pod-fails).

## The Whole Deployment Is Recreated

When a single-node component, or a multinode component as a whole, stays below its `minAvailable` for longer than Grove's termination delay (4 hours with the platform chart), Grove deletes and recreates the whole PodCliqueSet replica: every Grove-managed component of the DGD. Find the component that was short in the PodClique and scaling group conditions (`MinAvailableBreached`) and fix why its pods did not come back. To change the delay, set `dynamo-operator.dynamo.groveTerminationDelay`.

## Scaling Does Not Take Effect

If the Planner owns the component and never writes a new count, start with [Troubleshoot the Planner](../planner/troubleshoot-the-planner.mdx).

<AccordionGroup>
<Accordion title="ScalingDeferred is True">

Reason `GroveUpdatePending`: the operator waits until Grove has observed the latest PodCliqueSet and any `Coherent` rollout has finished, then applies the change. Wait for the rollout; see [Roll Out a Change](roll-out-a-change.mdx).

</Accordion>
<Accordion title="Editing replicas on the DGD is rejected">

`cannot be modified directly when scaling adapter is enabled`: the component has `scalingAdapter`, so its DGDSA owns `replicas`. Scale the DGDSA instead: `kubectl scale dgdsa <dgd>-<component> --replicas=<n>`.

</Accordion>
<Accordion title="Scaling a PodClique or PodCliqueScalingGroup is undone">

The operator sets Grove replicas from the DGD on every reconcile. Scale through the DGD or its DGDSA; see [Scale Worker Replicas](scale-worker-replicas.mdx).

</Accordion>
</AccordionGroup>

## A Rollout Does Not Finish

- **`Coherent` on Grove older than v0.1.0-alpha.15** can stall when old replicas are already unavailable. Upgrade Grove and its CRDs, or follow [Recover from a stalled Coherent update](../../../../kubernetes/model-deployment/deploy-with-dgd.md#recover-from-a-stalled-coherent-update). Changing the strategy annotation does not unblock it.
- **No room for the new pods.** Grove removes old pods before new ones are ready, but a new gang still needs its full size free. Check the new pods' events as in [Pods stay Pending or SchedulingGated](#pods-stay-pending-or-schedulinggated).
- **`OnDelete`** waits for you to delete the old pods.

Check progress with `kubectl get pcs <pcs> -n "$NAMESPACE" -o jsonpath='{.status.updateProgress}'`.

## The Operator Fails After a Grove Upgrade

Dynamo 1.7 and later read Grove resources as `grove.io/v1alpha1`, while Grove v0.2.0-beta1 stores them as `grove.io/v1beta1`. The API server converts between them through Grove's conversion webhook. If that webhook is unreachable when the operator starts, the operator's cache cannot sync and the operator fails to start, which also stops non-Grove workloads it manages; later, Grove status on DGDs can go stale. Tracked in [#17949](https://github.com/ai-dynamo/dynamo/issues/17949).

Check that the Grove operator pod is ready and its webhook Service has endpoints, then restart the Dynamo operator:

```bash
kubectl logs -n <platform-namespace> deploy/dynamo-platform-dynamo-operator-controller-manager
```

The Deployment name assumes the Helm release is named `dynamo-platform`. If the install or upgrade itself fails in the `grove-preflight` hook, the external Grove is older than the pinned v0.2.0-beta1 or not fully rolled out; upgrade Grove and its CRDs first. See [Install Dynamo](../../../../kubernetes/installation/install-dynamo.md).

## Related Topics

- [Gang Scheduling and Startup Ordering](gang-scheduling-and-startup-ordering.mdx)
- [Orchestration Settings](orchestration-settings.mdx)
- [Grove issues](https://github.com/ai-dynamo/grove/issues)
