---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: DynamoGraphDeployment (DGD) Reference
subtitle: Field reference for the DynamoGraphDeployment custom resource — the canonical, live description of a Dynamo inference graph.
---

A `DynamoGraphDeployment` (DGD) is the canonical description of a running Dynamo inference graph. You list the components that make up the graph — frontend, workers, prefill and decode workers, planner, EPP — and the [operator](../../kubernetes/installation/install-dynamo.md) reconciles them into [`DynamoComponentDeployment`](dynamo-component-deployment.mdx) resources, pods, and Services.

A DGD is the resource that persists and serves traffic. Author one directly when you have a known-good configuration or a tuned [recipe](https://github.com/ai-dynamo/dynamo/tree/main/recipes); generate one from intent with a [`DynamoGraphDeploymentRequest`](dynamo-graph-deployment-request.mdx) (DGDR).

This page documents the `nvidia.com/v1beta1` API — the served, current version.

LPX components are experimental and require the operator's `lpx.enabled` setting. When disabled,
admission rejects new or changed LPX components but permits otherwise valid updates that leave them
unchanged, and deletion. Existing LPX DGDs report a disabled status without further workload
reconciliation; installed CRDs and workloads are preserved.

<Info>
  Each entry in `spec.components` is a `DynamoComponentDeploymentSharedSpec` — the same fields documented on the [DCD Reference](dynamo-component-deployment.mdx#shared-component-spec). This page covers the **graph-level** fields; per-component fields live there.
</Info>

## Minimal example

```yaml
apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeployment
metadata:
  name: my-graph
spec:
  backendFramework: vllm
  components:
    - name: frontend
      type: frontend
      replicas: 1
      podTemplate:
        spec:
          containers:
            - name: main
              image: nvcr.io/nvidia/ai-dynamo/dynamo-frontend:1.4.0
    - name: worker
      type: worker
      replicas: 1
      podTemplate:
        spec:
          containers:
            - name: main
              image: nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.4.0
```

## Grove multinode restart cascade (opt-in)

Set `metadata.annotations["nvidia.com/grove-recreate-group-on-pod-restart"]: "true"` on a Grove-backed DGD to delete all Pods of an eligible multi-node replica when any of its containers restarts, instead of restarting the container in place; Grove then creates replacement Pods that must be scheduled again. Use it for multi-node backends, such as vLLM, whose peers do not exit when the leader or a worker restarts. The operator waits until the triggering Pod is at least 60 seconds old before cascading, and an operator restart can lose an in-flight update or pending delay. Inter-pod GMS, failover (intra-pod and inter-pod), and LPX components are rejected at admission and excluded. Each recreation records a `Warning` event with reason `MultinodeRestartCascade` on the DGD (with the restarted Pod as the related object), so you can confirm it with `kubectl describe dgd` or `kubectl get events --field-selector reason=MultinodeRestartCascade`.

```yaml
metadata:
  annotations:
    nvidia.com/grove-recreate-group-on-pod-restart: "true"
```

## Grove update strategy

Set `metadata.annotations["nvidia.com/grove-update-strategy"]` on the DGD to select the generated Grove `PodCliqueSet` update strategy. Accepted values are `Coherent`, `RollingRecreate`, and `OnDelete`. DGDs with LPX components accept only `Coherent` and `RollingRecreate`. Under `OnDelete`, running LPX Pods keep their old templates after an update; the LPX scheduler treats that drift as a lost dependency and releases the pipeline, which cannot recover until Grove replaces the Pods. Admission rejects other updates to an existing LPX DGD that still uses `OnDelete`, so remove the annotation first. Removing it changes only the strategy and does not replace Pods that already run an old template; then set a new `spec.restart.id` with `restart.strategy.type: Parallel`, or delete those Pods. This annotation belongs to the DGD's metadata; `spec.annotations` propagates annotations to child resources instead.

Grove uses `RollingRecreate` unless this annotation explicitly selects another strategy. This applies to aggregated, disaggregated, and LPX deployments, regardless of operator origin version. Neither the deprecated component `minAvailable` nor a native minimum in `providerOverride` enables Coherent.

To opt into Coherent, add:

```yaml
metadata:
  annotations:
    nvidia.com/grove-update-strategy: Coherent
```

Starting with Dynamo 1.6.0, new Grove-backed DGDs that omit all deprecated component minima default provider-native `minAvailable` to `1`. Existing DGDs retain their persisted legacy fields. This availability defaulting is independent of the rollout strategy: both forms use RollingRecreate without an annotation. Mixing the old and native minimum forms anywhere in the DGD is rejected; migrate all components in one update. An explicit strategy annotation applies to both PodCliqueSets in a hybrid graph.

Use Grove v0.1.0-alpha.15 or later and its matching CRDs for Coherent updates. Upgrade externally managed Grove controllers and CRDs together. The operator writes the requested strategy and reports API validation or admission rejections through its normal failure condition and reconciliation retry path; it does not substitute a different strategy.

Grove v0.1.0-alpha.15 fixes [corrective Coherent updates that stall when old replicas are unavailable (#873)](https://github.com/ai-dynamo/grove/issues/873). For older Grove installations, review the recovery limitation before opting in. Changing or removing the strategy annotation cannot unblock a stalled active update. See [Recover from a stalled Coherent update](../../kubernetes/model-deployment/deploy-with-dgd.md#recover-from-a-stalled-coherent-update) for the DGD recreation procedure and the limitations of pod deletion workarounds.

Coherent coordinates compatible replacement capacity within one PodCliqueSet (PCS). Grove selects components whose rendered pod templates change and gang-schedules a minimum viable unit of their replacements. Separate PCSes, including the ordinary and LPX PCSes in a hybrid graph, roll independently.

Dynamo includes a shared worker-generation hash in rendered worker templates. A pod-template edit to one worker can therefore roll every worker component, including workers whose authored pod template did not change. Non-worker components such as the frontend participate when their own rendered template changes. Coherent does not enforce traffic isolation between versions; Dynamo's discovery and routing must keep requests within compatible worker generations.

### Coherent capacity and disruption

| Setting | Meaning under Coherent |
|---|---|
| `minAvailable` | Size of this component's minimum viable unit (MVU): the number of pods or complete scaling-group replicas replaced together in the coordinated unit. It also retains its gang scheduling and availability role. |
| `rollingUpdate.maxUnavailable` | Per-component ceiling on unavailable pods or scaling-group replicas during the rollout. It must be at least `minAvailable` and defaults to that value. Unavailable replacements limit further disruption; already-unavailable old replicas can be replaced by a corrective update. |

Grove has no surge support for preserving available replicas during a rollout. Terminating pods can still overlap with their replacements; see [GPU capacity during worker replacement](#gpu-capacity-during-worker-replacement). A larger `minAvailable` therefore requires a larger disruption budget; it is not a promise that this many replicas will remain serving throughout the update. Increasing `maxUnavailable` permits more unavailable capacity without reducing the MVU size. The budget gates further rollout deletions; unrelated failures can independently reduce availability.

For a component with eight replicas:

| `minAvailable` | `maxUnavailable` | Capacity implication |
|---|---|---|
| `1` | `1` (default) | The minimum replacement unit contains one replica, with a one-replica disruption budget. |
| `4` | `4` (default) | A coordinated unit can remove four replicas before replacements become available, temporarily losing half the component's capacity. |
| `4` | `6` | The minimum unit still contains four replicas; the larger budget permits up to six unavailable replicas. |

Grove can roll replicas beyond the minimum unit through additional tail steps. Progress depends on scheduling and remaining availability budget; it does not always wait for every replica in the previous batch to become Ready. Coherent does not guarantee an exact P/D ratio at every instant or zero downtime. For the detailed step plan, see [Grove's coherent update design](https://github.com/ai-dynamo/grove/blob/v0.1.0-alpha.15/docs/proposals/393-coherent-rolling-updates/README.md).

<Warning>
  If `minAvailable == replicas`, the minimum unit can take the entire component offline. This also applies to a single-replica worker or frontend whose template changes. Unchanged frontends are not co-rolled solely because workers change. Replica counts alone do not establish whether the remaining workers can meet your latency and throughput service-level objectives (SLOs).
</Warning>

For new DGDs, use the provider-native `minAvailable: 1` default unless the application requires a larger viable unit. Keep the disruption budget at its default until the remaining capacity has been validated under representative traffic. Size spare serving capacity before a rollout; adding a larger budget does not add surge capacity. `minAvailable` is immutable after DGD creation, so review it before creating a deployment or opting an existing deployment into Coherent.

Grove rejects replica changes throughout an active Coherent rollout. Before changing replicas, the Dynamo operator synchronizes the desired PodCliqueSet configuration and, after a write, waits for its cache to observe that configuration. For Coherent, it also waits until Grove acknowledges the current configuration (`status.observedGeneration` matches `metadata.generation`) and any active rollout completes. Missing progress or completed progress from an older generation does not acknowledge a new configuration. Initial configuration acknowledgement does not require pods to be Ready or LPX scheduler requests to exist. During this wait the operator continues observing workload readiness and component status and reports `ScalingDeferred` when a replica change is pending. PodCliqueSet watch events resume scaling. RollingRecreate rollouts do not block replica changes once the configuration is observed, even if Grove's observed generation lags. Unexpected API or admission failures use the normal reconciliation retry path and report `Failed` with `Ready=False` while the failure persists. A rejected scale write caused by lag between the Grove and Dynamo caches can therefore briefly report a failure until a retry succeeds. External scalers writing directly to Grove's scale subresources still receive the admission rejection; do not rely on autoscaling to supply capacity during an active Coherent rollout.

For LPX workloads with explicit replica counts, scheduling deadline cleanup also waits until capacity can be reduced before deleting expired pipeline requests. Workloads with omitted replica counts retain external capacity ownership, and their expired requests can still be cleaned up during a rollout.

For RollingRecreate, `maxUnavailable` defaults to `1`; rolling update configuration is rejected with OnDelete. See [Grove's defaulting implementation](https://github.com/ai-dynamo/grove/blob/v0.1.0-alpha.15/operator/internal/webhook/admission/pcs/defaulting/podcliqueset.go).

Set `maxUnavailable` through a component-level provider override; see [Grove rollout budget overrides](#grove-rollout-budget-overrides). Without an override, Dynamo leaves it unset and Grove supplies the defaults above.

<Note>
  An operator upgrade does not opt any DGD into Coherent. To opt an existing DGD into Coherent, set `metadata.annotations["nvidia.com/grove-update-strategy"]: Coherent`. A strategy-only change leaves pod templates and worker hashes unchanged and does not itself trigger a workload rollout. All strategy transitions, including annotation changes or removal, wait until an active Grove update finishes (`status.updateProgress.updateEndedAt` is set). For LPX deployments, editing the annotation also changes the LPX input revision and causes child reconciliation. See the [platform upgrade notes](https://github.com/ai-dynamo/dynamo/blob/main/deploy/helm/charts/platform/README.md#v160).
</Note>

<Note>
  Adding, removing, or migrating a minimum availability field does not select Coherent. Removing the Coherent annotation returns to RollingRecreate after any active Grove update finishes.
</Note>

### GPU capacity during worker replacement

With Grove and KAI, a worker pod can remain running during graceful termination while Grove
creates its replacement. Two desired workers that each request one GPU can therefore temporarily
appear as three GPU-requesting pods: one surviving worker, one terminating worker, and one
replacement. This overlap does not require increasing the desired replica count or enabling
rollout surge.

If permitted spare GPU capacity is available, the replacement can start before the terminating
worker exits. Without spare capacity, the replacement waits for schedulable resources, which can
reduce serving capacity during replacement. Pod counts and declared GPU requests alone do not
establish how many GPUs are allocated or actively computing; check pod scheduling, container state,
and GPU telemetry separately.

The desired replica count and `rollingUpdate.maxUnavailable` do not cap GPU requests across all
pods, including terminating pods. To cap the namespace's requested whole GPUs, set a
[ResourceQuota](https://kubernetes.io/docs/concepts/policy/resource-quotas/#quota-for-extended-resources)
on `requests.nvidia.com/gpu`. While a terminating worker is still charged to quota, a replacement
that exceeds the quota is rejected with `403 Forbidden`, even if the cluster has an idle GPU.
Look for a failed pod creation; the replacement cannot be created until quota is available.

To cap allocations, use a scheduler policy that enforces the allocation limit. An admitted
replacement pod can exist and remain Pending until the scheduler can allocate resources, while
all three pods still declare GPU requests. In either case, validate that the remaining workers
meet your serving SLOs while replacement is delayed.

### Configure native minimum availability

Set an explicit minimum at component scope. Dynamo resolves the target when omitted, so generated PCS names are not required. An omitted minimum resolves to `1` during rendering; admission leaves an absent `providerOverride` absent and does not add availability fields to a topology-only override.

| Component shape | Provider target | Native minimum path inside `value` |
|---|---|---|
| Standalone single-node component | `PodCliqueTemplateSpec` | `spec.minAvailable` |
| Multinode, inter-pod GPU memory service, or forced scaling group | `PodCliqueScalingGroupConfig` | `minAvailable` |
| LPX component, other than the draft of a speculative pair | `PodCliqueScalingGroupConfig` | `minAvailable` |

A standalone prefill component can specify:

```yaml
providerOverride:
  apiVersion: grove.io/v1alpha1
  value:
    spec:
      minAvailable: 1
```

For a scaling-group component, use `value.minAvailable: 1` instead. A shared LPX draft has no independent availability override; configure its target component. Root and multinode role overrides remain topology-only. LPX topology overrides remain unsupported.

The effective minimum must be a positive integer and fit a positive replica count; ordinary Grove components may scale to zero without clearing their minimum. With omitted LPX replicas, the minimum seeds the initial scaling-group capacity.

Admission returns a deprecation warning when a component introduces or changes the old `minAvailable` field, independently of the rollout strategy. Updates that leave the legacy value unchanged, including replica-only and metadata edits, do not repeat the warning. To migrate an existing DGD, remove every deprecated component `minAvailable` and put the same values in the corresponding component provider overrides in one update, including defaulted values on frontends and other components. Admission enforces effective-value immutability across both forms. Migration leaves the rollout strategy unchanged; select Coherent separately with the annotation. Moving the same values leaves worker hashes and rendered pod templates unchanged; subsequent workload updates use the selected strategy. Review the disruption implications before opting in.

A shared LPX draft has a legacy minimum of `1` but no independent scaling group. Remove that legacy field without adding a draft override; its effective default remains `1`, and the target component owns the native workload minimum.

Both fields retain their native hub/spoke conversion mapping. Converting between `v1alpha1` and `v1beta1` preserves the chosen form and does not migrate a deployment or select a strategy.

## Runtime GPU power limits

Set `spec.components[].experimental.power.limitWattsPerGPU` on a `worker`, `prefill`, or `decode` component in a DGD without Planner. The value must be a positive integer in watts. This feature is validated for Grove and single-node components on the component workload provider. Admission rejects it for multinode components on the component provider and for the `disaggregatedset` provider as limits of the validated scope.

```yaml
components:
  - name: decode
    type: decode
    experimental:
      power:
        limitWattsPerGPU: 350
```

A runtime cap conflicts with `dynamo.nvidia.com/gpu-power-limit` on that component's Pod template, in graph-level `spec.annotations`, or in the same service's preserved `v1alpha1` annotations.
Recreate the DGD to switch between a component's legacy Pod-template cap and a runtime cap.

Adding or changing the runtime limit patches eligible running Pods without triggering a rollout. New Pods start without the annotation and receive it after creation. If you change the image at the same time, the normal image rollout applies. Removing the runtime limit stops updates for that component. Its existing Pods retain the last annotation until replacement.

Use `v1beta1` to view, set, or remove the runtime limit. Updates through `v1alpha1` preserve an existing limit.

`PowerCapPropagationReady` reports annotation convergence on observed Pods for the condition's generation. Hardware enforcement is handled separately by Power Agent. The condition is removed when the graph has no remaining runtime power limits.

## Change the backend framework

**Experimental.** Available since v1.8.0.

`spec.backendFramework` is immutable by default. Setting a field that was omitted, or removing it, also counts as a change. To change it on an existing DGD, set the opt-in annotation and change the field:

```yaml
metadata:
  annotations:
    nvidia.com/enable-backend-framework-change: "true"
spec:
  backendFramework: sglang
```

Changing `spec.backendFramework` can trigger a worker rollout. When the change selects a different backend framework for the workers, they roll out as a new worker generation, like any other worker change. Setting the field to the backend framework the worker launcher already selects does not roll the workers. On Grove, the configured update strategy applies; under `OnDelete`, Pods keep the old backend framework until you delete them.

When the workers start through a Dynamo launcher (`python -m dynamo.<backend>`), change the launcher command in the same update. Admission rejects a `spec.backendFramework` that disagrees with the detected launcher.

Admission rejects the change, even with the annotation, when the old or the new DGD has one of the following:

- A Planner component. Changing the backend framework under a running Planner is not supported.
- A multinode component. The backend framework selects the Pod startup order and the launch method.
- A worker with `experimental.checkpoint` enabled. Snapshots are specific to a backend framework.
- A worker with `experimental.failover` or `experimental.gpuMemoryService`. Several of these modes support only vLLM.
- A worker hash that the operator has not migrated yet: the DGD has the annotation `nvidia.com/current-worker-hash` without `nvidia.com/current-worker-hash-v2`. Only a DGD last reconciled by an operator older than 1.2.0 is in this state. Retry after the operator reconciles the DGD.

For these graphs, create a second DGD with the new backend framework and move traffic to it.

The annotation and these checks apply only to a change of `spec.backendFramework`. A DGD that omits the field resolves the backend framework from the worker launcher, and a launcher change on such a DGD is not checked.

## Spec reference

<ParamField path="components" type="[]DynamoComponentDeploymentSharedSpec">
  Components deployed as part of this graph. Each entry carries its own stable logical `name` (unique within the list, case-insensitively). Component types are repeatable except `type: epp`, which may appear at most once. Maximum 25 components. For the full per-component field set, see [DCD Reference — Shared component spec](dynamo-component-deployment.mdx#shared-component-spec).
</ParamField>

<Note>
  Each new non-LPX component must supply a shared `podTemplate` or complete `roles[].podTemplate` definitions. Each supplied template must include `spec.containers[name=main]` with a non-empty `image`. Existing components without a `podTemplate` may retain that omission on update.

  For components with `type: frontend`, `worker`, `prefill`, `decode`, `planner`, or `epp`, admission requires `spec.components[*].runtimeVersionOverride` when any runtime image tag lacks a parseable semantic version. The override must also be set when the parsed tag differs from the Dynamo runtime version. In sidecar mode, this applies to runtime init container images. Main container images are not used to infer Dynamo versions, including for roles without a runtime init container. Components without a `type` do not require an override. Custom helper types are also exempt in `v1alpha1` only; `v1beta1` does not allow custom types. Setting a previously unset type to one of the six types above revalidates its runtime version; an already set type is immutable. See [Runtime Version Compatibility](dynamo-component-deployment.mdx#runtime-version-compatibility). DGD has no graph-level `runtimeVersionOverride`. The DGDR-level field supplies a default when generating components.

  LPX components use `roles[].podTemplate` instead and do not require `runtimeVersionOverride`. See [Shared component spec](dynamo-component-deployment.mdx#shared-component-spec).
</Note>

<ParamField path="providerOverride" type="ProviderOverride">
  Customizes the root resource generated by the selected workload provider. Currently supported only for Grove, with `apiVersion: grove.io/v1alpha1` and target `PodCliqueSet`. The `value` may set only `spec.template.topologyConstraint`. This field cannot select or change the provider. See [ProviderOverride](#provideroverride).
</ParamField>

<ParamField path="backendFramework" type="string">
  GPU backend framework for worker components. When omitted, the operator infers the framework from the Dynamo launcher (`python -m dynamo.<backend>`) in each worker engine's `containers[name=main]`. When set, it must match the detected launcher. A graph has one backend framework. Admission resolves it the same way rendering does and rejects the request when the field disagrees with a detected launcher, when the Pod templates of one component detect different frameworks, or when the field is omitted and either one command contains more than one launcher or worker components detect different frameworks. The field is immutable unless the DGD opts in; see [Change the backend framework](#change-the-backend-framework). The operator does not infer a backend from a native engine command such as `vllm-rs`, a shell wrapper, or an image entrypoint, because the resolved backend is part of the worker-generation hash; native sidecar components set this field explicitly, as the examples do, to receive backend and compilation-cache defaults. See [Dynamo Sidecar Mode](dynamo-component-deployment.mdx#dynamo-sidecar-mode). Runtime sidecar launch wrappers do not affect inference. LPX components omit this field. Backend-specific defaults apply to `main`.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>sglang</Badge> <Badge intent="note" minimal>vllm</Badge> <Badge intent="note" minimal>trtllm</Badge></span>
</ParamField>

<ParamField path="env" type="[]core/v1.EnvVar">
  General environment defaults for each component's regular `main` container and declared `runtime`
  init container. Container-specific definitions take precedence. For operator origins 1.8.0 and
  later, list order is preserved within each source and references between sources are
  topologically ordered; cycles fail rendering. Generated DCDs preserve this list separately in
  their own `spec.env`. Older or missing origins retain legacy sorted composition.
  Admission requires unique names within this root list, regardless of origin. An existing
  duplicate list can remain unchanged on update only for earlier or missing origins. Origins
  1.8.0 and later reject duplicates even when the list is unchanged; repair a stored list before
  making unrelated updates. Changing any value, source, position, or member requires unique names
  throughout. Names in different layers may still override one another.
  New or changed entries must not combine a non-empty `value` with `valueFrom`. Alpha component
  `spec.services.<name>.envs` lists follow the same uniqueness and value/source rules, with
  unchanged-list duplicate ratcheting only for earlier or missing origins.
  The alpha root field is `spec.envs`. This webhook rule leaves the root list's OpenAPI merge
  semantics unchanged so legacy-origin duplicate lists can be ratcheted.
  See [Environment Variable Order](../../kubernetes/model-deployment/deploy-with-dgd.md#environment-variable-order).

  <a href="https://pkg.go.dev/k8s.io/api/core/v1#EnvVar" target="_blank">core/v1.EnvVar</a>
</ParamField>

<ParamField path="annotations" type="map[string]string">
  Annotations propagated to all child resources (scaling adapters, DCDs, Deployments, and pod templates). Values on the selected component or role `podTemplate` take precedence on conflict.
</ParamField>

<ParamField path="labels" type="map[string]string">
  Labels propagated to all child resources. Same precedence rules as `annotations`.

  For LPX, metadata synchronization keeps the PCS labels and clique templates consistent after queue edits. Moving an existing KAI PodGroup to another queue depends on the Grove backend; metadata synchronization does not recreate existing PodGroups.
</ParamField>

<ParamField path="priorityClassName" type="string">
  Name of the `PriorityClass` to use for Grove `PodCliqueSet`s. Requires the Grove pathway. See [Multinode Orchestration](../../kubernetes/installation/multinode-orchestration.md).
</ParamField>

<ParamField path="restart" type="Restart">
  Restart policy for the graph. Must be unset on creation; set or change `restart.id` on an existing DGD to trigger a restart.
  Graphs containing LPX components require explicit `restart.strategy.type: Parallel`; Sequential and omitted strategies are rejected.
</ParamField>

<Indent>
  <ParamField path="id" type="string" required={true}>
    Arbitrary string; any change to it initiates a restart of the graph according to the configured strategy.
  </ParamField>
  <ParamField path="strategy" type="RestartStrategy">
    How components are restarted.
  </ParamField>
  <Indent>
    <ParamField path="type" type="RestartStrategyType" default="Sequential">
      Whether components restart one at a time or all at once.

      <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>Sequential</Badge> <Badge intent="note" minimal>Parallel</Badge></span>
    </ParamField>
    <ParamField path="order" type="[]string">
      Complete ordered set of component names for a sequential restart. Omit to use the controller's default order. Must not be set for parallel restarts.
    </ParamField>
  </Indent>
</Indent>

<ParamField path="topologyConstraint" type="SpecTopologyConstraint">
  Deployment-level topology constraint. Components without their own `topologyConstraint` inherit this value. See the [SpecTopologyConstraint API](full-api-reference.mdx#spectopologyconstraint).
</ParamField>

<Indent>
  <ParamField path="clusterTopologyName" type="string" required={true}>
    Name of the `ClusterTopology` resource defining the topology hierarchy for this deployment.
  </ParamField>
  <ParamField path="packDomain" type="string">
    Default topology domain to pack pods within. Optional at this level; omit when only components carry constraints.
  </ParamField>
</Indent>

<ParamField path="experimental" type="DynamoGraphDeploymentExperimentalSpec">
  Graph-level opt-in preview features whose API shape may change in breaking ways between `v1beta1` releases. Component-level experimental features live under `spec.components[*].experimental` instead — see [DCD Reference — ExperimentalSpec](dynamo-component-deployment.mdx#experimentalspec).
</ParamField>

<Indent>
  <ParamField path="kvTransferPolicy" type="KvTransferPolicy">
    Topology-aware routing for KV-cache transfers between prefill and decode workers. Set exactly one of `labelKey` or `clusterTopologyName`. See the [KvTransferPolicy API](full-api-reference.mdx#kvtransferpolicy).
  </ParamField>
  <Indent>
    <ParamField path="clusterTopologyName" type="string">
      References a Grove `ClusterTopology` CR. The operator reads the CR's topology levels and projects them through Dynamo-owned pod labels for worker topology metadata. Mutually exclusive with `labelKey`.
    </ParamField>
    <ParamField path="labelKey" type="string">
      A Kubernetes node label key (for example `topology.kubernetes.io/zone`) whose value identifies the topology domain for each worker. The operator copies the node label onto worker pods so the runtime can publish it as worker metadata. Should correspond to the topology level named in `domain`. Mutually exclusive with `clusterTopologyName`.
    </ParamField>
    <ParamField path="domain" type="TopologyDomain">
      Logical name for the topology level to enforce (for example `zone`, `rack`). The router uses this to match workers that share the same value for the label identified by `labelKey`. Free-form string matching `^[a-z0-9]([a-z0-9-]*[a-z0-9])?$`.
    </ParamField>
    <ParamField path="enforcement" type="KvTransferEnforcement" default="required">
      How the selected prefill worker's topology is applied to decode routing. `required` allows only decode workers in the same topology domain as the selected prefill worker; `preferred` keeps all decode workers eligible but biases selection toward the same domain.

      <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>required</Badge> <Badge intent="note" minimal>preferred</Badge></span>
    </ParamField>
    <ParamField path="preferredWeight" type="float">
      Required and used only when `enforcement` is `preferred`. Higher values create a stronger same-domain routing preference but do not guarantee same-domain selection; the value is not a probability. `0` disables the topology preference; `1` is the strongest supported preference. Minimum `0`, maximum `1`.
    </ParamField>
  </Indent>
</Indent>

## Status

The operator maintains observed state under `status`.

<ParamField path="status.state" type="string" default="initializing">
  High-level textual status of the graph deployment lifecycle. It is `failed`, even during a rolling update, while a Deployment-backed or Grove-managed component has a crash-looping container. A Deployment-backed component reports it through the DCD `Available` condition. DisaggregatedSet workers and LeaderWorkerSet-backed components are not covered: LeaderWorkerSet recreates the whole group at the first container restart.
</ParamField>

<ParamField path="status.conditions" type="[]metav1.Condition">
  Latest observed conditions, merged by type. Includes `Available` and `DynamoComponentReady`. For Grove deployments, `TopologyLevelsAvailable` reflects the applied PodCliqueSet topology. Dynamo clears the condition when the DGD requests no topology and its observed PodCliqueSet has no topology constraints.

  <a href="https://pkg.go.dev/k8s.io/apimachinery/pkg/apis/meta/v1#Condition" target="_blank">metav1.Condition</a>
</ParamField>

<ParamField path="status.components" type="map[string]ComponentReplicaStatus">
  Per-component replica status, keyed by component name.

  See: [ComponentReplicaStatus](#componentreplicastatus)
</ParamField>

<ParamField path="status.observedGeneration" type="integer">
  Most recent `metadata.generation` observed by the controller.
</ParamField>

<ParamField path="status.restart" type="RestartStatus">
  Status of a graph-level restart in progress.
</ParamField>

<Indent>
  <ParamField path="observedID" type="string">
    The restart ID currently being processed. Matches `spec.restart.id`; this acknowledges the request, not its completion.
  </ParamField>
  <ParamField path="phase" type="RestartPhase">
    Phase of the restart.

    <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>Pending</Badge> <Badge intent="note" minimal>Restarting</Badge> <Badge intent="note" minimal>Completed</Badge> <Badge intent="note" minimal>Failed</Badge> <Badge intent="note" minimal>Superseded</Badge></span>
  </ParamField>
  <ParamField path="inProgress" type="[]string">
    Names of the components currently being restarted.
    For component and Grove workloads, a component remains in progress until its rendered workload carries the requested restart ID and passes the provider's generation and readiness checks.
  </ParamField>
</Indent>

<ParamField path="status.checkpoints" type="map[string]ComponentCheckpointStatus">
  Per-component checkpoint status, keyed by component name. See the [ComponentCheckpointStatus API](full-api-reference.mdx#componentcheckpointstatus).

  See: [ComponentCheckpointStatus](#componentcheckpointstatus)
</ParamField>

<ParamField path="status.rollingUpdate" type="RollingUpdateStatus">
  Progress of operator-managed rolling updates. Currently supported only for single-node, non-Grove deployments. See the [RollingUpdateStatus API](full-api-reference.mdx#rollingupdatestatus).
</ParamField>

<Indent>
  <ParamField path="phase" type="RollingUpdatePhase">
    Current phase of the rolling update.

    <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>Pending</Badge> <Badge intent="note" minimal>InProgress</Badge> <Badge intent="note" minimal>Completed</Badge> <Badge intent="note" minimal>Failed</Badge></span>
  </ParamField>
  <ParamField path="startTime" type="metav1.Time">
    When the rolling update began.

    <a href="https://pkg.go.dev/k8s.io/apimachinery/pkg/apis/meta/v1#Time" target="_blank">metav1.Time</a>
  </ParamField>
  <ParamField path="endTime" type="metav1.Time">
    When the rolling update completed, successfully or failed.

    <a href="https://pkg.go.dev/k8s.io/apimachinery/pkg/apis/meta/v1#Time" target="_blank">metav1.Time</a>
  </ParamField>
  <ParamField path="updatedComponents" type="[]string">
    Components that have completed the rolling update.
  </ParamField>
</Indent>

<ParamField path="status.placement" type="PlacementStatus">
  Scheduler placement score and reporting state. The schema is available, but the controller does not yet populate this field.
</ParamField>

<Indent>
  <ParamField path="score" type="number">
    Worst placement score across relevant scheduler placement units. Minimum `0`, maximum `1`; higher is better. Scores are comparable only between DGDs using the same scheduler scoring contract and version.
  </ParamField>
  <ParamField path="state" type="PlacementScoreState">
    `Reported` means every scored placement unit has a score; `Partial` means only some do. `Unsupported` means the backend exposes no score. `Unknown` means scoring is supported but the current value is indeterminate, and `score` must be absent.

    <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>Reported</Badge> <Badge intent="note" minimal>Partial</Badge> <Badge intent="note" minimal>Unsupported</Badge> <Badge intent="note" minimal>Unknown</Badge></span>
  </ParamField>
</Indent>

## Additional Types

Nested struct types referenced by the fields above, broken out here to keep the field lists shallow. Types prefixed `core/v1.` or `metav1.` are standard Kubernetes types and link to their Go package documentation instead of being expanded.

### ProviderOverride

A sparse provider-native fragment, supported only for Grove-backed DGD resources. The same shape is used at graph, component, and role scope; the location determines the allowed target. Standalone DCDs do not support provider overrides.

<ParamField path="apiVersion" type="string" required={true}>
  Provider schema version. Must be `grove.io/v1alpha1`.
</ParamField>

<ParamField path="target" type="string">
  Provider resource or embedded schema. Admission resolves and persists this value when omitted. Graph scope uses `PodCliqueSet`; component scope uses `PodCliqueTemplateSpec` or `PodCliqueScalingGroupConfig` according to the component shape; multinode leader and worker roles use `PodCliqueTemplateSpec`. Other targets are rejected.
</ParamField>

<ParamField path="value" type="object" required={true}>
  Sparse fragment of the target schema. `PodCliqueSet` accepts only `spec.template.topologyConstraint`; embedded targets accept `topologyConstraint`. At component scope, `PodCliqueTemplateSpec` also accepts `spec.minAvailable`, and `PodCliqueScalingGroupConfig` accepts `minAvailable`. Component contexts also accept `rollingUpdate.maxUnavailable`, alone or alongside the other fields. Root and role availability overrides and other fields are rejected. See [Configure native minimum availability](#configure-native-minimum-availability).
</ParamField>

Set native Grove topology constraints when you create the DGD. Grove enforces topology immutability on the existing PodCliqueSet. If Grove rejects a topology edit, the DGD reports the reconciliation error in its `Ready` condition and continues to report topology availability for the applied constraints. Restore the last applied topology in the DGD to recover. To apply a different topology, recreate the DGD. You can update `rollingUpdate.maxUnavailable` independently of topology.

### Grove rollout budget overrides

Requires Grove v0.1.0-alpha.15 or later, which fixes [corrective Coherent update recovery (#873)](https://github.com/ai-dynamo/grove/issues/873) and [budgets constrained by stale template replicas (#876)](https://github.com/ai-dynamo/grove/issues/876). Upgrade the Grove controller and matching CRDs together, including installations managed separately from the Dynamo platform chart. Set `spec.components[*].providerOverride.value.rollingUpdate.maxUnavailable` to bound unavailable instances during a Grove rollout. Omit `target`; admission resolves it from the component shape, and Dynamo applies the fragment to the generated standalone clique or owning scaling group. You do not specify generated PCS names, list indices, or member clique names.

The budget counts pods for standalone cliques and complete scaling-group replicas for PCSGs. One multinode scaling-group replica includes all ranks of a distributed worker. Set the budget on the component, never on its member roles or the graph root. A budget-only override can coexist with typed topology constraints; an override that also writes `topologyConstraint` retains the existing restriction against mixing native and typed topology.

`maxUnavailable` must be a positive integer. It may exceed the component's desired replicas or the immutable PCS template seed, including for LPX. The budget remains valid when a component scales below it or to zero; Grove limits disruption to the replicas that remain. Explicit LPX DGD replicas remain positive; omit them to let an external scaler manage live capacity, including zero. With omitted LPX replicas, admission cannot infer live serving capacity and does not emit the complete-outage warning. Under `Coherent`, it must also be at least the component's effective `minAvailable`. A native minimum or budget does not enable Coherent; only the explicit strategy annotation does. Grove rejects rolling update configuration under `OnDelete`. Admission warns on creation and relevant rollout edits when an explicit budget could make every replica of a component unavailable under either `RollingRecreate` or `Coherent`. Coherent also warns when its default budget introduces this risk, including for singleton frontends. RollingRecreate retains its established warning behavior when no budget is configured. Replica-only edits warn when they introduce this risk; unrelated metadata updates and replica-only edits that leave existing risk unchanged do not repeat the warning. Pod-template edits still warn before a rollout that could take the component offline. The warning does not reject the configuration or guarantee a serving SLO. Only `maxUnavailable` is enabled in this subtree; other rollout knobs are rejected.

Start with `minAvailable: 1` and `maxUnavailable: 1` for new components unless they require a larger viable unit. Increase the budget only after measuring whether the remaining replicas meet your serving SLOs. A budget of `2` permits two unavailable instances of that component; it does not mean two instances are always removed in every step. Grove replaces unhealthy old replicas first so a corrective update can recover them; unavailable replacements limit further disruption. Grove can use additional tail steps. See [Coherent capacity and disruption](#coherent-capacity-and-disruption).

When omitted, Grove defaults the budget to `minAvailable` for `Coherent` and to `1` for `RollingRecreate`. Existing workloads acquire no explicit override on upgrade. Adding, changing, or removing only the budget preserves worker hashes and pod templates and does not initiate a workload rollout. Removing it restores Grove's default for the selected strategy; Grove may persist a defaulted `rollingUpdate` field on the PCS. For LPX, budget edits advance the input revision and trigger child reconciliation to synchronize the policy. The PCS identity and existing pipeline requests remain unchanged.

<Warning>
  Remove `rollingUpdate` before switching the graph to `OnDelete`; keep the native `minAvailable` and any topology fragment when removing the budget. Scaling below the budget or to zero does not require changing it. Grove still blocks scaling while a coherent rollout is active.
</Warning>

The following single-node vLLM example uses a one-replica budget for both four prefill and eight decode replicas. Each minimum viable unit contains one prefill and one decode replica; additional tail steps account for the unequal totals. This is not a guarantee of an exact 1:2 P/D ratio at every instant. Replace the images with your compatible runtime image and create `hf-token-secret` if your model requires authentication. The override structure remains the same for multinode components; Dynamo routes it to the PCSG rather than a standalone clique.

```yaml
apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeployment
metadata:
  name: vllm-disagg
  annotations:
    nvidia.com/grove-update-strategy: Coherent
spec:
  backendFramework: vllm
  components:
  - name: Frontend
    podTemplate:
      spec:
        containers:
        - image: nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.4.0
          name: main
    replicas: 2
    type: frontend
  - name: decode
    podTemplate:
      spec:
        containers:
        - args:
          - --model
          - Qwen/Qwen3-0.6B
          - --disaggregation-mode
          - decode
          - --kv-transfer-config
          - '{"kv_connector":"NixlConnector","kv_role":"kv_both"}'
          command:
          - python3
          - -m
          - dynamo.vllm
          envFrom:
          - secretRef:
              name: hf-token-secret
              optional: true
          image: nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.4.0
          name: main
          resources:
            limits:
              nvidia.com/gpu: "1"
            requests:
              # Increase this value for larger models.
              ephemeral-storage: 2Gi
          workingDir: /workspace/examples/backends/vllm
    replicas: 8
    type: decode
    providerOverride:
      apiVersion: grove.io/v1alpha1
      value:
        spec:
          minAvailable: 1
        rollingUpdate:
          maxUnavailable: 1
  - name: prefill
    podTemplate:
      spec:
        containers:
        - args:
          - --model
          - Qwen/Qwen3-0.6B
          - --disaggregation-mode
          - prefill
          - --kv-transfer-config
          - '{"kv_connector":"NixlConnector","kv_role":"kv_both"}'
          command:
          - python3
          - -m
          - dynamo.vllm
          envFrom:
          - secretRef:
              name: hf-token-secret
              optional: true
          image: nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.4.0
          name: main
          resources:
            limits:
              nvidia.com/gpu: "1"
            requests:
              # Increase this value for larger models.
              ephemeral-storage: 2Gi
          workingDir: /workspace/examples/backends/vllm
    replicas: 4
    type: prefill
    providerOverride:
      apiVersion: grove.io/v1alpha1
      value:
        spec:
          minAvailable: 1
        rollingUpdate:
          maxUnavailable: 1
```

### ComponentReplicaStatus

Replica information for a single component, keyed by component name in `status.components`.

<ParamField path="componentKind" type="ComponentKind">
  Underlying Kubernetes resource kind backing the component.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>PodClique</Badge> <Badge intent="note" minimal>PodCliqueScalingGroup</Badge> <Badge intent="note" minimal>Deployment</Badge> <Badge intent="note" minimal>LeaderWorkerSet</Badge></span>
</ParamField>

<ParamField path="componentNames" type="[]string">
  Underlying Kubernetes resource names for this Dynamo component. During normal operation this contains a single name; during rolling updates it contains both the old and new resource names.
</ParamField>

<ParamField path="runtimeNamespace" type="string">
  Effective Dynamo runtime namespace for the component. Workers may include a generation suffix; non-workers use the base namespace. During a rolling update, worker status retains the old active revision's namespace until cutover completes.
</ParamField>

<ParamField path="servedModelName" type="string">
  Effective primary model identity resolved from model flags on the fully rendered serving Pod in combined mode. Absent in native sidecar mode, where Kubernetes Planner uses the model published in runtime registration. During a rolling update, worker status retains the old active revision's value until cutover completes.
</ParamField>

<ParamField path="runtimeComponentName" type="string">
  Dynamo runtime component identity resolved from a qualified `--endpoint` in combined mode. Absent in native sidecar mode: Kubernetes Planner associates registrations with the active component's serving Pods by owner UID and uses the registered component name. During a rolling update, worker status retains the old active revision's value until cutover completes.
</ParamField>

<ParamField path="gpuPowerLimitWatts" type="integer">
  Per-GPU power limit from workload template annotations, when present. Minimum `1`. Runtime limits are available in the component spec and their delivery is reported by `PowerCapPropagationReady`.
</ParamField>

<ParamField path="gpusPerEngine" type="integer">
  GPUs assigned to one inference engine across all nodes of a component replica, excluding independent auxiliary GPU allocations. A reported `0` means the engine has no GPUs; consult `gpusPerReplica` for auxiliary allocations. Minimum `0`.
</ParamField>

<ParamField path="gpusPerReplica" type="integer">
  Unique GPU allocation added by scaling the component up by one replica, across all nodes, application and initialization phases, and provider-owned pods. Scalar GPUs use the effective Kubernetes pod scheduling footprint; shared DRA claims count once. A reported `0` means a resolved non-GPU allocation; omission means no current shape is available. Minimum `0`.
</ParamField>

<ParamField path="replicas" type="integer">
  Total number of non-terminated replicas. Minimum `0`.
</ParamField>

<ParamField path="updatedReplicas" type="integer">
  Number of replicas at the current/desired revision. Minimum `0`.
</ParamField>

<ParamField path="readyReplicas" type="integer">
  Number of ready replicas. Populated for `PodClique`, `Deployment`, and `LeaderWorkerSet`; not available for `PodCliqueScalingGroup`. Minimum `0`.
</ParamField>

<ParamField path="availableReplicas" type="integer">
  Number of available replicas. Populated for `Deployment` and `PodCliqueScalingGroup`; not available for `PodClique` or `LeaderWorkerSet`. Minimum `0`.
</ParamField>

<ParamField path="scheduledReplicas" type="integer">
  Replicas scheduled by the backend, in complete Dynamo component-replica units rather than raw pod counts. Helps distinguish scheduling shortfalls from runtime readiness. Omitted when the backend cannot report a reliable count; absence means not reported, not zero scheduled. Minimum `0`.
</ParamField>

<ParamField path="retune" type="RetuneStatus">
  Operator-owned live Retune target acknowledgment for an enabled Planner component. See [RetuneStatus](#retunestatus). Omitted while required targets have not acknowledged lowering or when the feature is disabled. It describes the applied lowering at global `status.observedGeneration`, not runtime readiness. Generic role status is not required.

  The Planner compares this hash with its immutable `DYN_PLANNER_RETUNE_CAPABILITY` launch contract. This is a target-lowering acknowledgment, not a frontend runtime compatibility check. New target status does not change an existing process's storage mount.
</ParamField>

### RetuneStatus

The operator injects the semantic configuration into the frontend and Planner at launch. Status
only acknowledges its opaque binding hash. Consumers require current global
`status.observedGeneration` and a matching hash, not role Pod templates.

```yaml
status:
  observedGeneration: 7
  components:
    optimizer:
      retune:
        configHash: "<operator-generated>"
```

<ParamField path="configHash" type="string" required={true}>
  Acknowledged semantic launch binding. The operator hashes the versioned configuration and
  selected graph/component identities, excluding replica counts, readiness, global generation,
  and incidental operator-version changes. Consumers treat it as opaque. A semantic edit rolls
  affected workloads normally; an old Planner stops new windows on a hash mismatch and uses its
  checkpointed historical binding for cleanup.
</ParamField>

### ComponentCheckpointStatus

Checkpoint information for a single component, keyed by component name in `status.checkpoints`.

<ParamField path="checkpointName" type="string">
  Name of the active `PodSnapshot`.
</ParamField>

<ParamField path="checkpointID" type="string" deprecated={true}>
  Deprecated legacy Dynamo artifact ID. Standalone snapshots leave this field empty.
</ParamField>

<ParamField path="identityHash" type="string" deprecated={true}>
  Deprecated legacy checkpoint identity hash. Standalone snapshots leave this field empty.
</ParamField>

<ParamField path="ready" type="boolean">
  Whether the checkpoint artifact is ready for future pods to restore.
</ParamField>

## Inspect a DGD

```bash
# List graph deployments (short name: dgd)
kubectl get dgd -n $NAMESPACE

# Detailed status, conditions, and events
kubectl describe dgd my-graph -n $NAMESPACE

# Per-component readiness
kubectl get dgd my-graph -n $NAMESPACE -o jsonpath='{.status.components}'
```

## Related pages

<CardGroup cols={2}>
  <Card title="DCD Reference" icon="cube" href="dynamo-component-deployment.mdx">
    Per-component fields embedded in `spec.components`.
  </Card>
  <Card title="DGDR Reference" icon="wand-magic-sparkles" href="dynamo-graph-deployment-request.mdx">
    Generate a DGD by intent instead of authoring it by hand.
  </Card>
  <Card title="Deploy with DGD" icon="rocket" href="../../kubernetes/model-deployment/deploy-with-dgd.md">
    Task-oriented walkthrough of authoring a graph deployment.
  </Card>
  <Card title="Install Dynamo" icon="gears" href="../../kubernetes/installation/install-dynamo.md">
    Install and configure the Dynamo platform and operator.
  </Card>
</CardGroup>
