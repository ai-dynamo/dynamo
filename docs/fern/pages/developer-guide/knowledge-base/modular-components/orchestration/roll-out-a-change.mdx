---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Roll Out a Change
subtitle: Choose a Grove update strategy, bound the disruption, and watch a pod template change reach every worker
---

Changing a worker's image, engine flags or resources replaces its pods. On the Grove path, Grove does the replacement, using the update strategy you pick on the DGD. This page explains what triggers a rollout, how to choose a strategy, and how to watch one. The full rules for each strategy, including the Coherent capacity math, are in the [DGD reference](../../../../reference/kubernetes-api/dynamo-graph-deployment.mdx#grove-update-strategy).

## What Starts a Rollout

A rollout starts when the rendered pod template of a component changes. Two consequences:

- **One worker's change rolls every worker.** The operator puts a shared worker-generation hash on every worker template (`worker`, `prefill` and `decode` components), so changing one worker's template rolls all of them. The frontend and other non-worker components roll only when their own template changes. This keeps prefill and decode workers on the same generation.
- **Some edits do not roll anything.** Changing `replicas`, the update strategy annotation, a rollout budget, or moving `minAvailable` into `providerOverride` leaves pods in place.

## Choose an Update Strategy

Set the strategy with the `nvidia.com/grove-update-strategy` annotation in the DGD's `metadata.annotations`, not in `spec.annotations`.

| Strategy | What Grove does | Use when |
| --- | --- | --- |
| `RollingRecreate` (default) | Replaces old pods, at most `maxUnavailable` (default 1) of each component at a time. A multinode worker is replaced as a whole | Most deployments |
| `Coherent` | Replaces a minimum viable unit of each changed component together, as one new gang, so new prefill and decode workers start as a compatible set. Blocks replica changes until it finishes | Prefill and decode must not run mixed generations |
| `OnDelete` | Changes nothing until you delete pods; each deleted pod comes back with the new template | You schedule the replacement yourself |

Grove has no surge: every strategy removes old capacity before the new pods are ready. Size spare capacity before the rollout, and do not rely on the Planner or an autoscaler to add replicas during a `Coherent` rollout.

## Roll Out a Change

<Steps>
<Step title="Pick the strategy">

Skip this step for `RollingRecreate`. Otherwise add the annotation; this alone does not roll pods.

```yaml
metadata:
  name: vllm-disagg
  annotations:
    nvidia.com/grove-update-strategy: Coherent
```

A strategy change waits until any rollout in progress has finished.

</Step>
<Step title="Set a disruption budget (optional)">

To let a large component replace more than one replica at a time, set `rollingUpdate.maxUnavailable` on that component. For a multinode component the unit is a whole worker.

```yaml
spec:
  components:
    - name: decode
      providerOverride:
        apiVersion: grove.io/v1alpha1
        value:
          rollingUpdate:
            maxUnavailable: 2
```

Under `Coherent` the budget must be at least the component's `minAvailable`. Remove `rollingUpdate` before you switch to `OnDelete`. When a component's budget is at least its replica count, as with a single replica, the operator accepts the DGD with a warning that the update may make the whole component unavailable; add replicas first if it must keep serving. See [Grove rollout budget overrides](../../../../reference/kubernetes-api/dynamo-graph-deployment.mdx#grove-rollout-budget-overrides).

</Step>
<Step title="Apply the change">

Edit the component, for example the `image` of the `main` container, and apply the DGD.

</Step>
<Step title="Watch the rollout">

```bash
kubectl get pcs vllm-disagg -n "$NAMESPACE" -o jsonpath='{.status.updateProgress}{"\n"}'
kubectl get dgd vllm-disagg -n "$NAMESPACE" -o jsonpath='{range .status.components.*}{.componentNames}{" updated="}{.updatedReplicas}{"/"}{.replicas}{" ready="}{.readyReplicas}{"\n"}{end}'
kubectl get pods -n "$NAMESPACE" -l app.kubernetes.io/part-of=vllm-disagg -w
```

The rollout is done when `status.updateProgress.updateEndedAt` is set on the PodCliqueSet and every component shows `updatedReplicas` equal to `replicas`. Under `OnDelete`, delete each old pod, or each worker's pods together, when you are ready for it to be replaced.

</Step>
</Steps>

## Restart Without Changing the Spec

To restart pods with the same spec, for example to reload a model from storage, set a new `spec.restart.id`:

```yaml
spec:
  restart:
    id: restart-2026-11-28
    strategy:
      type: Sequential   # or Parallel
```

`Sequential`, the default, restarts components one at a time, in the order you list in `strategy.order` or the operator's default order. `Parallel` restarts them all at once.

## If a Rollout Stalls

A `Coherent` rollout on Grove older than v0.1.0-alpha.15 can stall when old replicas are already unavailable, and changing the strategy annotation cannot unblock it. Upgrade Grove and its CRDs; the bundled v0.2.0-beta1 includes the fix. For an older installation, follow [Recover from a stalled Coherent update](../../../../kubernetes/model-deployment/deploy-with-dgd.md#recover-from-a-stalled-coherent-update). For other cases, see [Troubleshoot Orchestration](troubleshoot-orchestration.mdx#a-rollout-does-not-finish).

## On the Component Path

Without Grove, single-node components use the operator's own rolling update: it creates the new generation of each worker next to the old one and reports progress in `status.rollingUpdate`. See the [DGD reference](../../../../reference/kubernetes-api/dynamo-graph-deployment.mdx).

## Related Topics

- [Before updating a Grove deployment](../../../../kubernetes/model-deployment/deploy-with-dgd.md#before-updating-a-grove-deployment)
- [Scale Worker Replicas](scale-worker-replicas.mdx)
- [Grove coherent update design](https://github.com/ai-dynamo/grove/blob/v0.2.0-beta1/docs/proposals/393-coherent-rolling-updates/README.md)
