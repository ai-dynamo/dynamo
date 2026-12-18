---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Restart a DGD
subtitle: Trigger a graph-level restart of an existing DynamoGraphDeployment and monitor it to completion
---

In NVIDIA Dynamo, a DGD restart replaces the pods of every component in an existing `DynamoGraphDeployment` (DGD) without changing the component configuration. Set a new `spec.restart.id` and the operator coordinates the component restarts and reports progress in `status.restart`. Use a restart to reload files or model state that a running process reads only at startup, or to recover a backend after a transient failure. A restart changes only `spec.restart`; it does not change replicas, images, or other workload settings. For those changes, use the DGD update workflow in [Deploy with DGD](../model-deployment/deploy-with-dgd.md) and [Roll Out a Change](../../developer-guide/knowledge-base/modular-components/orchestration/roll-out-a-change.mdx).

## Before You Restart

Start from an existing DGD that is already serving traffic. The DGD must have been created without `spec.restart`; admission rejects `spec.restart` on creation. Every later restart needs a new, nonempty `restart.id`.

Check that the operator has observed the current generation, the `Ready` condition is `True`, and no previous restart or spec-change rolling update is active.

Replace `default` and `my-dgd` with the namespace and DGD name to inspect, then run:

```bash
export NAMESPACE=default
export DGD_NAME=my-dgd

kubectl get dgd "$DGD_NAME" -n "$NAMESPACE" \
  -o jsonpath='generation={.metadata.generation} observed={.status.observedGeneration}{"\n"}'
kubectl get dgd "$DGD_NAME" -n "$NAMESPACE" \
  -o jsonpath='{range .status.conditions[?(@.type=="Ready")]}{.status}{" "}{.reason}{"\n"}{end}'
kubectl get dgd "$DGD_NAME" -n "$NAMESPACE" \
  -o jsonpath='restart={.status.restart.phase} rollingUpdate={.status.rollingUpdate.phase}{"\n"}'
kubectl get dgd "$DGD_NAME" -n "$NAMESPACE" \
  -o jsonpath='{.status.restart.inProgress}{"\n"}'
```

Wait until:

- `.status.observedGeneration` equals `.metadata.generation`.
- The `Ready` condition is `True`.
- `.status.restart.phase` is empty, `Completed`, or `Superseded`. If it is `Restarting`, wait for the current restart to finish or be superseded.
- `.status.rollingUpdate.phase` is not `Pending` or `InProgress`. This field reports a spec-change rolling update, not the restart.

`status.restart.inProgress` is a list of component names. A non-empty list means a restart is still in progress.

On the Grove path, check Grove rollout progress separately. The `status.rollingUpdate` check applies to the operator's spec-change rolling update on the single-node, non-Grove component path.

## Restart Strategies

`spec.restart.strategy` controls the order in which the operator coordinates component restarts. If you omit the strategy, the operator uses `Sequential` and sorts component names alphabetically.

| Strategy | Behavior | Order |
| --- | --- | --- |
| `Sequential` (default) | Restarts one component at a time. | Uses `strategy.order` if set; otherwise component names in alphabetical order. |
| `Parallel` | Starts every component rollout together. | `strategy.order` must not be set. |

`strategy.order` must list every component name exactly once, with no duplicates. A partial or misspelled list is rejected. Component names are case-sensitive.

> [!IMPORTANT]
> A DGD that contains LPX components (experimental) requires `restart.strategy.type: Parallel`. Admission rejects `Sequential` and an omitted strategy for those DGDs.

### Component and Pod Rollout

The restart strategy coordinates components, not individual pods. After the operator starts a component restart, the component's workload provider controls pod replacement.

- On the single-node component path without Grove, the component is Deployment-backed. The restart changes the component pod template, so the Deployment performs the pod rollout. Watch `status.restart` for the restart phase and the Deployment and DynamoComponentDeployment (DCD) readiness for pod-level progress. A pure restart does not update `status.rollingUpdate`; that field can remain absent or show an earlier spec-change rollout.
- On the Grove path, Grove uses the DGD's Grove update strategy. For those strategies and their availability caveats, see [Roll Out a Change](../../developer-guide/knowledge-base/modular-components/orchestration/roll-out-a-change.mdx).

Other workload providers use their own pod rollout behavior.

> [!WARNING]
> With the Grove `OnDelete` update strategy, Grove updates pod templates but does not delete running pods. The restart stays in `Restarting` until you delete the old pods for the components being restarted. To avoid manual deletion, switch to an automatic Grove update strategy before the restart. For a sequential restart, the next component receives its restart annotation only after the current component completes; delete the current component's old pods before the restart advances. See [Roll Out a Change](../../developer-guide/knowledge-base/modular-components/orchestration/roll-out-a-change.mdx) for the Grove update strategies.

`Sequential` serializes components; it does not limit a component to one pod at a time. A multinode component is replaced as a worker group. `Parallel` starts all components but does not guarantee that every pod terminates at the same time, and it does not ensure that enough capacity remains available. On the single-node component path, the Deployment's rollout strategy controls pod replacement. For the automatic Grove strategies, Grove has no surge and removes old capacity before new pods are ready. With `OnDelete`, old pods remain until you delete them. Availability depends on replica count, available node capacity, startup time, and graceful shutdown behavior.

The default order is alphabetical, not a dependency order. It may restart `Frontend` before or after workers. If the order matters for your service, list the exact names in `strategy.order`. A single-replica frontend is unavailable while its pod is replaced. Add replicas or use a maintenance window if traffic cannot be interrupted.

Before relying on graceful shutdown or request migration to protect in-flight requests, check that those features are enabled for the components. See [Graceful Shutdown](../fault-tolerance/graceful-shutdown.md) and [Request Migration](../fault-tolerance/request-migration.md).

## Restart the DGD

Use a new ID for each restart. The ID is an arbitrary nonempty string; a UTC timestamp or UUID is fine. An ID that the status already records does not start another restart.

> [!NOTE]
> If the DGD uses the Grove `OnDelete` update strategy, delete the old pods for the components being restarted as the restart advances. See [Component and Pod Rollout](#component-and-pod-rollout) for the full caveat.

Generate an ID and inspect the component names:

```bash
RESTART_ID="restart-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$RESTART_ID"

kubectl get dgd "$DGD_NAME" -n "$NAMESPACE" \
  -o jsonpath='{range .spec.components[*]}{.name}{"\n"}{end}' | sort
```

A merge patch keeps fields that it does not mention. The examples below set `strategy.order` to `null` when the strategy does not use an order, which removes a previous order. Without that, switching from a custom `Sequential` order to `Parallel` is rejected. Use `--dry-run=server` to validate each patch before applying it.

### Default Sequential Restart

This patch selects `Sequential` and clears any previous order. The operator uses the component names in alphabetical order. For example, components named `Frontend`, `Prefill`, and `Decode` restart in the order `Decode`, `Frontend`, `Prefill`.

```bash
PATCH_JSON="{\"spec\":{\"restart\":{\"id\":\"${RESTART_ID}\",\"strategy\":{\"type\":\"Sequential\",\"order\":null}}}}"
kubectl patch dgd "$DGD_NAME" -n "$NAMESPACE" --type=merge -p "$PATCH_JSON" --dry-run=server
kubectl patch dgd "$DGD_NAME" -n "$NAMESPACE" --type=merge -p "$PATCH_JSON"
```

### Sequential Restart with an Explicit Order

Replace the names in `ORDER_JSON` with the exact component names. The list must include every component exactly once. The dry-run checks the list and the patch before it changes the DGD.

```bash
ORDER_JSON='["Frontend","Prefill","Decode"]'
PATCH_JSON="{\"spec\":{\"restart\":{\"id\":\"${RESTART_ID}\",\"strategy\":{\"type\":\"Sequential\",\"order\":${ORDER_JSON}}}}}"
kubectl patch dgd "$DGD_NAME" -n "$NAMESPACE" --type=merge -p "$PATCH_JSON" --dry-run=server
kubectl patch dgd "$DGD_NAME" -n "$NAMESPACE" --type=merge -p "$PATCH_JSON"
```

### Parallel Restart

This patch starts every component rollout together and clears any previous sequential order.

```bash
PATCH_JSON="{\"spec\":{\"restart\":{\"id\":\"${RESTART_ID}\",\"strategy\":{\"type\":\"Parallel\",\"order\":null}}}}"
kubectl patch dgd "$DGD_NAME" -n "$NAMESPACE" --type=merge -p "$PATCH_JSON" --dry-run=server
kubectl patch dgd "$DGD_NAME" -n "$NAMESPACE" --type=merge -p "$PATCH_JSON"
```

> [!WARNING]
> A restart rolls existing components. If you change a component template in the same request, the operator starts a spec-change managed rolling update. If that update becomes active before the restart finishes, the restart becomes `Superseded`. Apply spec changes and restarts separately if you need both.

## Monitor the Restart

Watch the restart fields:

```bash
kubectl get dgd "$DGD_NAME" -n "$NAMESPACE" --watch \
  -o jsonpath='{.status.restart.observedID}{" "}{.status.restart.phase}{" "}{.status.restart.inProgress}{"\n"}'
```

When `status.restart.observedID` matches `spec.restart.id`, the operator has observed the request. It is not proof that the restart finished. `status.restart.inProgress` lists the components currently being restarted. The `Ready` condition reports whether the graph is serving and is separate from the restart phase.

### Restart Phases

| Phase | Meaning | Action |
| --- | --- | --- |
| `Restarting` | The restart is in progress. | Wait. With Grove `OnDelete`, delete the old pods for the components listed in `status.restart.inProgress`. If a component stays in progress, inspect its pods, Deployment or DCD status, and logs. |
| `Completed` | All components finished the restart. | Verify the DGD and traffic as described in [Verify the Deployment](#verify-the-deployment). |
| `Superseded` | A spec-change managed rolling update became active while the restart was in flight. The rolling update takes precedence. | Wait for the rolling update. For another restart later, use a new ID. |
| `Pending` | Declared by the API; current reconciliation does not produce it. | Do not wait for this phase. |
| `Failed` | Declared by the API; current reconciliation does not produce it. | Do not wait for this phase. |

There is no restart timeout, no durable failure reason, and no automatic transition to `Failed`. A component that never becomes ready, or a Grove `OnDelete` restart whose old pods are not deleted, can leave the restart in `Restarting` indefinitely. The API declares `Pending` and `Failed`, but the controller currently writes only `Restarting`, `Completed`, and `Superseded`.

### Admission and Rolling Updates

The API server rejects a new `restart.id` while a spec-change operator-managed rolling update is `Pending` or `InProgress` in `status.rollingUpdate`. The error is reported on `spec.restart.id`. This field reports the operator's rolling update for spec changes on the single-node, non-Grove component path; a pure restart does not update it. On the Grove path, a spec-change rollout is not reflected in `.status.rollingUpdate`.

If a spec-change managed rolling update becomes active while a restart is in flight, the controller sets `status.restart.phase` to `Superseded` and emits a `Warning` event with reason `RestartSuperseded`. The rolling update takes precedence. A new ID is admissible only after `.status.rollingUpdate.phase` leaves `Pending` and `InProgress`. For predictable behavior, wait for the current restart to reach `Completed` or `Superseded` before requesting another restart.

Inspect the DGD, events, and component logs when the status does not move as expected:

```bash
kubectl describe dgd "$DGD_NAME" -n "$NAMESPACE"
kubectl get events -n "$NAMESPACE" \
  --field-selector involvedObject.name="$DGD_NAME" --sort-by=.lastTimestamp
kubectl logs -n "$NAMESPACE" \
  -l nvidia.com/dynamo-graph-deployment-name="$DGD_NAME" \
  --all-containers=true --prefix=true --timestamps --tail=200
```

The update and rollback workflow is tracked in [#14085](https://github.com/ai-dynamo/dynamo/issues/14085).

## Verify the Deployment

After the status reaches `Completed`, confirm that the current generation is observed and the graph is Ready:

```bash
kubectl get dgd "$DGD_NAME" -n "$NAMESPACE" \
  -o jsonpath='generation={.metadata.generation} observed={.status.observedGeneration} restart={.status.restart.phase}{"\n"}'
kubectl get dgd "$DGD_NAME" -n "$NAMESPACE" \
  -o jsonpath='{range .status.conditions[?(@.type=="Ready")]}{.status}{" "}{.reason}{"\n"}{end}'
kubectl get pods -n "$NAMESPACE" -l nvidia.com/dynamo-graph-deployment-name="$DGD_NAME"
```

Then forward the frontend service:

```bash
kubectl port-forward -n "$NAMESPACE" "svc/${DGD_NAME}-frontend" 8000:8000
```

In another terminal, check the model endpoint and send an inference request:

```bash
MODEL_NAME=my-model
curl -s http://127.0.0.1:8000/v1/models
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"${MODEL_NAME}\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with OK.\"}],\"max_tokens\":8}"
```

Replace `my-model` with a model name returned by `/v1/models`. A responding `/v1/models` and a successful completion show that the graph is serving. If the deployment uses a different frontend service, see [Expose the Frontend](../model-deployment/expose-the-frontend.md).

## If a restart does not complete

If `status.restart.phase` stays `Restarting`, inspect the components listed in `status.restart.inProgress`:

```bash
kubectl get dgd "$DGD_NAME" -n "$NAMESPACE" \
  -o jsonpath='{.status.restart.phase}{" "}{.status.restart.inProgress}{"\n"}'
kubectl get pods -n "$NAMESPACE" -l nvidia.com/dynamo-graph-deployment-name="$DGD_NAME"
kubectl describe pods -n "$NAMESPACE" -l nvidia.com/dynamo-graph-deployment-name="$DGD_NAME"
kubectl logs -n "$NAMESPACE" \
  -l nvidia.com/dynamo-graph-deployment-name="$DGD_NAME" \
  --all-containers=true --tail=200
```

A component that never becomes ready keeps the restart in `Restarting`: the controller has no restart timeout and does not produce `Failed`. On the single-node component path, inspect the Deployment and DCD status. On the Grove path, inspect the Grove resource. If the DGD uses Grove `OnDelete`, delete the old pods for the components in `status.restart.inProgress` so the restart can advance. Fix the underlying component, such as an image pull, scheduling, resource, or backend startup failure. The restart can complete when the component becomes ready. If the spec itself must change, use the update and rollback workflow; a spec-change rolling update can supersede the in-flight restart.

## Related Topics

- [Deploy with DGD](../model-deployment/deploy-with-dgd.md)
- [DynamoGraphDeployment reference](../../reference/kubernetes-api/dynamo-graph-deployment.mdx)
- [Roll Out a Change](../../developer-guide/knowledge-base/modular-components/orchestration/roll-out-a-change.mdx)
- [Graceful Shutdown](../fault-tolerance/graceful-shutdown.md)
- [Request Migration](../fault-tolerance/request-migration.md)
- [Update and rollback tracker](https://github.com/ai-dynamo/dynamo/issues/14085)
