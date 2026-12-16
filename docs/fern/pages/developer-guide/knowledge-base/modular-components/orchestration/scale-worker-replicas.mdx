---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Scale Worker Replicas
subtitle: Change a component's replica count by hand, with an autoscaler or with the Planner, and follow it to the pods
---

Every scaling decision for a Dynamo deployment, whether it comes from the Planner, a Kubernetes autoscaler or you, ends as a replica count on one DGD component. The operator passes that count to the workload that runs the component, and Grove adds or removes complete workers. This page shows the path, then scales a component by hand. It describes Dynamo 1.8 on the Grove path.

## How a Replica Change Travels

![The Planner, or an HPA, KEDA or kubectl, sets replicas through the scale subresource of the component's DynamoGraphDeploymentScalingAdapter. The adapter writes the replica count into the DynamoGraphDeployment component. The Dynamo Operator reconciles the change and scales the component's Grove PodClique, or its PodCliqueScalingGroup for a multinode component, through that resource's scale subresource. Grove creates or deletes pods. Without a scaling adapter, the Planner patches the DGD directly.](../../../../../assets/img/orchestration-scale-path.svg)

1. A component that sets `scalingAdapter: {}` gets a `DynamoGraphDeploymentScalingAdapter` (DGDSA) named `<dgd>-<component>`, in lowercase. The DGDSA has a Kubernetes scale subresource, so `kubectl scale`, the Horizontal Pod Autoscaler (HPA) and KEDA can drive it.
2. The DGDSA owns the component's `replicas`. Admission rejects a direct edit of `replicas` on the DGD while the adapter exists.
3. The operator applies `replicas` to the component's PodClique or PodCliqueScalingGroup through Grove's scale subresource. It sets them on every reconcile, so scaling a Grove resource directly is undone.
4. Grove creates or deletes pods. For a multinode component, one replica is one complete worker: `nodeCount` pods and its own gang. Grove removes whole workers, never single ranks.

The Planner writes through the DGDSA when the component has one, and patches `replicas` on the DGD when it does not. See [Control Loops](../../concepts/system-architecture/control-loops.md#planning-loop) and [Planner](../planner/overview.md).

## Scale a Component by Hand

<Steps>
<Step title="Opt the component into a scaling adapter">

Add `scalingAdapter: {}` to the component and apply the DGD.

```yaml
spec:
  components:
    - name: decode
      type: decode
      replicas: 1
      scalingAdapter: {}
```

</Step>
<Step title="Find the adapter">

```bash
kubectl get dgdsa -n "$NAMESPACE"
```

The `DGD`, `COMPONENT` and `REPLICAS` columns show which component each adapter scales and its current count.

</Step>
<Step title="Set the replica count">

```bash
kubectl scale dgdsa vllm-disagg-decode -n "$NAMESPACE" --replicas=2
```

</Step>
<Step title="Follow the change">

```bash
kubectl get dgd vllm-disagg -n "$NAMESPACE" -o jsonpath='{.spec.components[?(@.name=="decode")].replicas}{"\n"}'
kubectl get pclq -n "$NAMESPACE"   # single-node component
kubectl get pcsg -n "$NAMESPACE"   # multinode component
kubectl get dgd vllm-disagg -n "$NAMESPACE" -o jsonpath='{.status.components.decode.readyReplicas}/{.status.components.decode.replicas}{"\n"}'
```

The DGD's `replicas` changes first, then the Grove resource's (the PodClique for a single-node component such as this decode worker, the PodCliqueScalingGroup for a multinode one), then the ready count as the new worker passes its readiness probe. If the DGD shows `ScalingDeferred=True`, the change is waiting; see the note below.

</Step>
</Steps>

To scale without an adapter, edit `replicas` on the DGD component. Use one owner per component: either the adapter (for the Planner or an autoscaler) or the DGD.

## Drive the Adapter with an Autoscaler

An HPA or KEDA `ScaledObject` targets the DGDSA like any resource with a scale subresource:

```yaml
scaleTargetRef:
  apiVersion: nvidia.com/v1beta1
  kind: DynamoGraphDeploymentScalingAdapter
  name: vllm-disagg-decode
```

Do not point an autoscaler and the Planner at the same component.

## Limits

- **Coherent rollouts block scaling.** While a `Coherent` update is in progress, Grove rejects replica changes. The operator holds the change and reports `ScalingDeferred=True` with reason `GroveUpdatePending` and DGD state `pending`, then applies it when the update finishes. `RollingRecreate` does not block scaling. See [Roll Out a Change](roll-out-a-change.mdx).
- **Scaling to zero.** An existing Grove component can scale to `0` and back. Creating a multinode Grove component with `replicas: 0` fails, because Grove requires a scaling group's `minAvailable` (1) to be no more than its replicas. Create it with `replicas: 1`, then scale it down. Tracked in [#16547](https://github.com/ai-dynamo/dynamo/issues/16547).
- **The minimum bounds positive counts.** A positive replica count must be at least the component's `minAvailable` (1 unless you raised it). `0` is allowed, and the minimum is kept for the next scale-up.
- **Single-node and multinode cannot swap.** Adding or removing `multinode` on an existing component is rejected. Create a new DGD instead.

## Related Topics

- [Dynamo Planner on Kubernetes](../../../../kubernetes/auto-deployment/dynamo-planner.mdx)
- [`scalingAdapter` field reference](../../../../reference/kubernetes-api/dynamo-component-deployment.mdx)
- [DynamoGraphDeploymentScalingAdapter API](../../../../reference/kubernetes-api/full-api-reference.mdx#dynamographdeploymentscalingadapter)
