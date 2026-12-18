---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: DynamoComponentDeployment (DCD) Reference
subtitle: Field reference for the DynamoComponentDeployment custom resource — the single Dynamo component that a DynamoGraphDeployment reconciles into pods.
---

A `DynamoComponentDeployment` (DCD) describes one component of a Dynamo inference graph — a frontend, a worker, a prefill or decode worker, a planner, or an EPP. The [operator](../../kubernetes/installation/install-dynamo.md) reconciles each DCD into a Kubernetes Deployment (or Grove workload) plus its Services, ConfigMaps, and pods.

A DCD is rarely authored on its own. Each entry in a [`DynamoGraphDeployment`](dynamo-graph-deployment.mdx) `spec.components` list is a `DynamoComponentDeploymentSharedSpec`, the same shape documented here under [Shared component spec](#shared-component-spec). The operator creates one child DCD per component. Author a standalone DCD only when you want to manage a single component's lifecycle independently; otherwise define components inside a DGD.

The operator records `nvidia.com/dynamo-operator-origin-version` when creating a standalone DCD. The annotation is immutable, including its absence on legacy DCDs. Existing DCDs with a non-semver origin remain updatable when that annotation is unchanged.

This page documents the `nvidia.com/v1beta1` API — the served, current version.

<Info>
  This reference covers user-configurable spec fields. For platform installation and operator configuration, see [Install Dynamo](../../kubernetes/installation/install-dynamo.md).
</Info>

## Minimal example

```yaml
apiVersion: nvidia.com/v1beta1
kind: DynamoComponentDeployment
metadata:
  name: my-worker
spec:
  backendFramework: vllm
  type: worker
  replicas: 1
  podTemplate:
    spec:
      containers:
        - name: main
          image: nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.4.0
```

## Spec reference

The DCD spec contains `backendFramework`, general environment defaults in `env`, and the [shared component spec](#shared-component-spec) inlined at the same level.

<ParamField path="backendFramework" type="string">
  Inference backend framework for this component. Drives backend-specific defaults the operator injects into the `spec.podTemplate.spec.containers[name=main]` container. When omitted, the operator infers the framework from the Dynamo launcher (`python -m dynamo.<backend>`) in the `main` container. When set, it must match the detected launcher. Admission resolves the framework the same way rendering does and rejects a mismatch, Pod templates that detect different frameworks, and, when the field is omitted, a command that contains more than one launcher. The field is immutable after creation; the DGD opt-in for changing the backend framework does not apply to a DCD.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>sglang</Badge> <Badge intent="note" minimal>vllm</Badge> <Badge intent="note" minimal>trtllm</Badge></span>

</ParamField>

<ParamField path="env" type="[]core/v1.EnvVar">
  General environment defaults for the regular `main` container and any declared `runtime`
  init container. Optional, with no default. Container-specific `env` replaces same-named
  entries, including the complete `valueFrom` definition. Graph-generated DCDs preserve the
  DGD's `spec.env` here rather than flattening it into PodTemplates.

  For operator origins 1.8.0 and later, list order is preserved within each source and references
  between sources are topologically ordered; cycles fail rendering. Operator-owned bindings retain
  their generated values. Older or missing origins retain legacy sorted composition.
  The field maps natively between `v1alpha1` and `v1beta1`, separately from alpha `envs`.
  For origins 1.8.0 and later, admission requires unique names within this root list. An existing
  duplicate list is rejected even when it is unchanged on update. Repair stored duplicates before
  making unrelated updates; the operator does not silently de-duplicate them.
  New or changed entries must not combine a non-empty `value` with `valueFrom`.
  Names in different layers may still override one another. Standalone DCDs use their
  immutable object origin; graph-owned DCDs use inherited PodTemplate origins, including role
  templates. If any role uses semantic ordering, this root-list check applies. Older origins
  retain their previous validation behavior. The root list's OpenAPI merge semantics are unchanged.

  See [Environment Variable Order](../../kubernetes/model-deployment/deploy-with-dgd.md#environment-variable-order).

  For workloads created by operator 1.9.0 or later, configure [NIXL telemetry](../../kubernetes/operations/observability.mdx#enable-nixl-telemetry) and scrape ports on the engine container. Earlier or unknown origins retain `NIXL_TELEMETRY_ENABLE=n`, the Prometheus exporter and port `19090` where the engine and runtime share a container.

  <a href="https://pkg.go.dev/k8s.io/api/core/v1#EnvVar" target="_blank">core/v1.EnvVar</a>
</ParamField>

```yaml
apiVersion: nvidia.com/v1beta1
kind: DynamoComponentDeployment
metadata:
  name: worker
spec:
  backendFramework: vllm
  env:
    - name: BASE
      value: /models
    - name: MODEL
      value: "$(BASE)/qwen"
  type: worker
  podTemplate:
    spec:
      containers:
        - name: main
          image: nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.7.0
          env:
            - name: BASE
              value: /fast/models
```

For a semantic-origin DCD, the effective `BASE` precedes `MODEL`, which expands to
`/fast/models/qwen`. `env` is a DCD root field, not an additional field on DGD components.

### Shared component spec

These fields are shared between a standalone DCD and each entry of a DGD `spec.components` list, except where a field is marked DGD-only. In a DGD, prefix them with `spec.components[*]`. Container paths below use the standalone DCD layout; replace the leading `spec.podTemplate` with `spec.components[*].podTemplate` for DGD components.

<ParamField path="providerOverride" type="ProviderOverride">
  Customizes the primary Grove unit for a component embedded in a DGD. Standalone DCD OpenAPI omits this field. Use `apiVersion: grove.io/v1alpha1`; the target is `PodCliqueTemplateSpec` for a component backed by a PodClique or `PodCliqueScalingGroupConfig` for one backed by a scaling group. The `value` accepts `topologyConstraint`, the native component minimum (`spec.minAvailable` for standalone cliques or `minAvailable` for scaling groups), and `rollingUpdate.maxUnavailable`, separately or together. LPX components support availability settings but not topology overrides. The draft of a speculative pair is an exception: its availability belongs to the target. Omit `target` to let admission resolve it from the component shape. See [Grove rollout budget overrides](dynamo-graph-deployment.mdx#grove-rollout-budget-overrides) and [ProviderOverride](dynamo-graph-deployment.mdx#provideroverride).
</ParamField>

<ParamField path="name" type="string" required={true}>
  Stable logical identifier for the component, unique within its parent DGD's `spec.components` list. Must match `^[A-Za-z0-9]([-A-Za-z0-9]*[A-Za-z0-9])?$`, 1–63 characters. For a standalone DCD the defaulting webhook populates `name` from `metadata.name`, so you rarely set it explicitly. The name is decoupled from the underlying workload name so the operator can rename child workloads (for example, hash-suffixing worker DCDs during a rolling update) without losing the identity that labels, status maps, scaling adapters, planner RBAC, and EPP filters depend on.
</ParamField>

<ParamField path="type" type="string">
  Role of the component within the graph. Drives port mapping, frontend detection, planner RBAC, and the pod label `nvidia.com/dynamo-component-type`. `prefill` and `decode` are first-class values for disaggregated serving and can be set directly. At most one component per graph may be `epp`. Immutable after it is set. Standalone DCDs cannot use `lpx`.

  The `lpx` type is experimental, requires the operator's `lpx.enabled` setting, and may change incompatibly.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>frontend</Badge> <Badge intent="note" minimal>worker</Badge> <Badge intent="note" minimal>prefill</Badge> <Badge intent="note" minimal>decode</Badge> <Badge intent="note" minimal>planner</Badge> <Badge intent="note" minimal>epp</Badge> <Badge intent="note" minimal>lpx</Badge></span>
</ParamField>

<ParamField path="retune" type="RetuneSpec">
  Requests operator-owned live Retune wiring for a `planner` component in a DGD. This is a normal component field, not an `experimental` setting. Omission or `enabled: false` leaves existing workload rendering unchanged. An enabled standalone DCD cannot resolve graph-wide wiring and is rejected.

  Enabling requires exactly one frontend selected by `type: frontend`, exactly one Planner component in the graph, and an existing writable ReadWriteMany trace PVC. Additional Planner components are not allowed while Retune is enabled, even if they do not enable Retune. Component names do not select the frontend. The operator configures tracing and the frontend admin listener, mounts the trace claim in both components, and injects the same versioned semantic launch contract into both processes. Only its acknowledged hash is published in [component status](dynamo-graph-deployment.mdx#retunestatus); role status is not required. Search domains, scoring, advisory mode, and replica scaling remain Planner configuration. Ordinary autoscaling does not require this field.

  See [Planner Live Retune](../../kubernetes/auto-deployment/planner-live-retune.md).
</ParamField>

<Indent>
  <ParamField path="enabled" type="boolean" default="false">
    Enables the operator-owned wiring. Enabling, disabling, or changing semantic configuration changes the affected frontend and Planner Pod templates and follows their normal rollout behavior. Replica-only edits do not change the binding or roll the Planner. This setting does not start an optimization loop without the corresponding Planner configuration.
  </ParamField>
  <ParamField path="traceStorage" type="RetuneTraceStorageSpec">
    Required when enabled. References the trace PVC; the operator does not provision storage or fetch the claim during admission.
  </ParamField>
  <Indent>
    <ParamField path="claimName" type="string" required={true}>
      Name of an existing writable ReadWriteMany PVC in the DGD namespace. Must be a valid Kubernetes PVC name. The operator mounts it at `/trace`; conflicting mounts, read-only mounts, and subpaths are not supported by this contract.
    </ParamField>
  </Indent>
  <ParamField path="router" type="RetuneRouterSpec">
    Optional startup values for the three router parameters, not Planner search domains. All fields must be finite and non-negative. The operator sets existing frontend environment variables and passes the same values to the Planner, which uses ordinary SDK defaults for other router settings. Conflicting command-line or policy-file overrides are not validated by this wiring.
  </ParamField>
  <Indent>
    <ParamField path="overlapScoreCredit" type="number" default="1.0">
      Initial KV overlap credit.
    </ParamField>
    <ParamField path="prefillLoadScale" type="number" default="1.0">
      Initial prefill-load weight.
    </ParamField>
    <ParamField path="temperature" type="number" default="0.0">
      Initial router sampling temperature.
    </ParamField>
  </Indent>
</Indent>

<ParamField path="lpx" type="LPXConfig">
  Experimental DGD-only compiled-model and scheduling configuration; requires the operator's `lpx.enabled` setting and may change incompatibly. Set `buildId`; placement comes from the build's `lpuUnits` (deployment contract revision 1). Builds without `lpuUnits` must be recompiled. Runtime options belong in role pod templates. See [LPXConfig](full-api-reference.mdx#lpxconfig).

  When the operator's `lpx.modelRegistryURL` is configured, `buildId` must be relative to that registry; absolute paths and URLs require an empty registry URL.
</ParamField>

<Indent>
  <ParamField path="scheduling" type="SchedulingSpec">
    Configures this LPX component's scheduling attempts. Components may use different deadlines, including when they share a workload.
  </ParamField>

  <Indent>
    <ParamField path="attemptDeadlineSeconds" type="int64">
      Best-effort deadline for each of this component's LPU pipeline requests to leave Pending, including waiting for the scheduler to start. The timer uses a nonzero `status.schedulingStartedAt` when available; otherwise it uses `metadata.creationTimestamp`. A scheduler-provided timestamp for a later scheduling cycle takes precedence over the request's original creation time. Valid values are `1` through `9,223,372,036`; omission means unlimited. This field is not a solver budget or an overall deployment readiness timeout.

      Current-generation `Bound`, `NoFit`, and `Unsupported` receipts are exempt. `Degraded`, `Releasing`, and `Released` receipts are also exempt when their committed execution was accepted for the current request generation. `NoFit` can therefore leave the deployment Pending indefinitely, and a `Bound` request can still wait indefinitely for runtime readiness.

      Deadline handling runs after download checks, compiler-registry resolution, and desired-state validation. An outage or invalid desired configuration can delay failure reporting and cleanup indefinitely, even after the deadline has elapsed. The timer does not bound asynchronous cleanup or finalization.

      Expiry records `LPXSchedulingDeadlineExceeded` before cleanup. Cleanup removes complete engine replicas only from a trailing suffix: an expired interior replica blocks deadline cleanup to preserve healthy higher ordinals. Explicit `replicas` authorizes lowering the Grove replica count to the surviving prefix; externally managed capacity remains unchanged. Grove scaling and owner garbage collection handle pod cleanup; the LPX graph controller does not delete pods directly. A later LPX input revision authorizes republication after cleanup. An existing failure remains cleanup authority for cycles that started before it, so retiring those cycles does not consume the retry edit.
    </ParamField>
  </Indent>

  <ParamField path="experimental" type="LPXExperimentalSpec">
    Groups opt-in LPX options whose shape may change incompatibly between v1beta1 releases. These fields are not covered by the v1beta1 deprecation policy.
  </ParamField>

  <Indent>
    <ParamField path="localPartitions" type="LPXLocalPartitions">
      Selects partitions of a hybrid build that the Cyborg conductor runs on its own GPU. Set `mode: All` to run every partition on the GPU, or `mode: IDs` with `ids` to run the listed partitions. `ids` is required with `IDs` and forbidden with `All`. Omitting `localPartitions` runs every partition on LPUs. LPU-only and speculative builds do not support this field.

      The LPX compiler groups partitions into units (`lpuUnits` in the build). A unit runs as a whole, on LPUs or on the GPU. `ids` selects a unit by its first compiler partition ID, including every partition in that unit. Unknown IDs and other members of a unit are rejected during reconciliation. Connectors within the remaining units retain their authored order. Changing the selection changes the workload digest and rolls the workload.

      The operator schedules Agent Pods and LPU pipeline requests only for the remaining units. When every unit is local, it renders no Agent PodClique and creates no LPU pipeline request. It sets `LPX_LOCAL_PARTITION_IDS` in the `main` container of the Cyborg and Agent Pods: a comma-separated list of the first partition ID of each local unit, or empty when none are configured.
    </ParamField>
  </Indent>
</Indent>

<ParamField path="runtimeVersionOverride" type="string">
  Overrides the Dynamo runtime compatibility version inferred from `spec.podTemplate.spec.containers[name=main].image`. In sidecar mode, it instead overrides the version inferred from `spec.podTemplate.spec.initContainers[name=runtime].image`. The same rules apply to `spec.roles[].podTemplate`.

  For non-LPX components in sidecar mode, main container images are not used to infer Dynamo versions, including for roles without a runtime init container. The override must match the Dynamo version in every affected runtime container. It does not change container images.

  The value uses canonical `MAJOR.MINOR.PATCH` format, for example `"1.4.0"`, with each part between `0` and `9999` and no leading zeros, `v` prefix, prerelease suffix, or build metadata. See [Runtime Version Compatibility](#runtime-version-compatibility) for admission requirements and rollout behavior.
</ParamField>

<ParamField path="replicas" type="integer">
  Desired number of complete component instances. For a single-node component, each instance is one pod. For a multinode component, each instance contains all of its roles. Minimum `0`. When `scalingAdapter` is set, this field is owned by the [DynamoGraphDeploymentScalingAdapter](full-api-reference.mdx#dynamographdeploymentscalingadapter) and should not be modified directly.

  For a single `type: lpx` component in a DGD, this counts complete engine replicas, not individual role Pods. Hybrid and LPU-only engines allow up to `2496` replicas. Generated Pod hostnames must fit within 63 characters at that maximum, independent of the current replica count. In a speculative pair, draft replicas count model instances (`1–8`), and target replicas must be `1`. LPX does not support scaling adapters or scale-to-zero.
</ParamField>

<ParamField path="minAvailable" type="integer" deprecated={true}>
  Minimum complete component replicas guaranteed to be gang-scheduled before a shortfall triggers gang termination. Deprecated: use the native minimum through the component `providerOverride`. Supported only for Grove-backed DGD components; rejected for non-Grove deployments. Existing legacy deployments retain this field and its default of `1`. New Grove DGDs without any legacy minimum resolve an omitted native minimum to `1` during rendering, without creating a provider override. Minimum `1`; the effective value is immutable after creation, including when migrating to the native form. Positive `replicas` must be at least this value. Scaling to `0` is allowed and retains `minAvailable` for the next scale-up.

  Under Coherent updates, this value also defines the component's minimum viable replacement unit. With no surge capacity, replacing that unit can make this many replicas unavailable together. Both minimum forms use RollingRecreate unless the DGD strategy annotation explicitly selects Coherent. Migrating component minima to provider overrides leaves the update strategy unchanged. See [Configure native minimum availability](dynamo-graph-deployment.mdx#configure-native-minimum-availability) and [Coherent capacity and disruption](dynamo-graph-deployment.mdx#coherent-capacity-and-disruption).

  Under Coherent updates, this value also defines the component's minimum viable replacement unit. With no surge capacity, replacing that unit can make this many replicas unavailable together. Start with `1` for new deployments unless a larger viable unit is required. See [Coherent capacity and disruption](dynamo-graph-deployment.mdx#coherent-capacity-and-disruption).

  For LPX components with omitted `replicas`, `minAvailable` sets the initial Grove scaling-group size; subsequent capacity is externally managed.
</ParamField>

<ParamField path="podTemplate" type="core/v1.PodTemplateSpec">
  Complete Pod template shared by all roles of the component. It is mutually exclusive with `roles[].podTemplate`. New components using this template must include `spec.podTemplate.spec.containers[name=main]` with a non-empty `image`. Existing components without a `podTemplate` may retain that omission on update. Existing standard-mode components without a main container image may retain that omission on unrelated updates.

  By default, the operator merges Dynamo command, environment, port, probe, resource, and volume-mount defaults into `spec.podTemplate.spec.containers[name=main]`. Declaring `spec.podTemplate.spec.initContainers[name=runtime]` enables [Dynamo Sidecar Mode](#dynamo-sidecar-mode). The main container runs the inference engine, and the runtime init container receives Dynamo environment, identity, system port, and probe defaults. The operator does not create the runtime init container. Its declaration must include a non-empty `image` and `restartPolicy: Always`.

  Other containers require their own configuration, including an `image`. The `frontendSidecar` field can select a regular container to receive frontend defaults. See [Runtime Version Compatibility](#runtime-version-compatibility) for runtime image version requirements. This field replaces the separate per-component fields (`resources`, `envs`, `livenessProbe`, and others) from `v1alpha1`.

  For `type: frontend`, a non-empty `main.command` replaces the default frontend invocation. Only the supplied `main.args` are passed to that command; omitted or empty `args` produce no arguments. The same rule applies to the container selected by `frontendSidecar`. Other component types retain their generated arguments when an authored command omits `args` or sets `args: []`, including legacy Go EPP components with `eppConfig`.

  For `type: lpx`, omit this field and use `roles[].podTemplate`. Every LPX role requires its own template with an explicit `main` container image.

  For runtime 1.6.0 and later, frontend containers receive a startup probe that allows five minutes for NATS and etcd connections and initialization. The same default applies to a designated frontend sidecar, using its own image version independently of the parent component's runtime version and `runtimeVersionOverride`. Older or unknown runtime versions do not receive this default.

  Each supplied `startupProbe`, `livenessProbe`, or `readinessProbe` is a complete value that replaces the applicable default. For the container selected by `frontendSidecar`, this replacement applies to workloads created by operator 1.7.0 or later; workloads created by earlier operators keep merging an authored sidecar probe with the frontend defaults, so an operator upgrade does not change their rendered probes. It must include exactly one handler (`exec`, `httpGet`, `tcpSocket`, or `grpc`). In both `v1alpha1` and `v1beta1`, the DGD and DCD APIs reject probes that only change timing or define multiple handlers, including probes in role templates and sidecars. To change timing, include the handler and the desired timing settings. Omit a probe to retain the applicable operator default. See [Health Probes](../../kubernetes/operations/observability.mdx#check-and-customize-health-probes) for probe settings and timeout adjustments.

  <a href="https://pkg.go.dev/k8s.io/api/core/v1#PodTemplateSpec" target="_blank">core/v1.PodTemplateSpec</a>
</ParamField>

<ParamField path="multinode" type="MultinodeSpec">
  Configures a `worker`, `prefill`, or `decode` component that spans multiple pods. Other component types reject this field. A pre-existing unsupported combination can remain unchanged during unrelated updates or remove `multinode`, but cannot change or reintroduce it. See [Multinode Orchestration](../../kubernetes/installation/multinode-orchestration.md).

  With LeaderWorkerSet orchestration, new resource names are limited to 45 characters so StatefulSet revision labels fit at every supported group index. Longer names use a deterministic hash. Existing `<component deployment name>-0` resources of 50 characters or fewer keep their names across operator upgrades and scaling. Longer legacy resources also keep their names while they have ready groups; a non-serving oversized resource is removed only after its replacement syncs and only when this component controls it. If legacy groups become ready during migration, reconciliation keeps managing the legacy resource and removes the unused replacement only when this component controls it.

  Preserved legacy names of 46 to 50 characters can still exceed the revision label limit at higher group indexes. A 50-character name can exceed the limit from the 11th replica. Legacy `worker` pod labels and `DYN_COMPONENT` values are preserved when the component API uses `prefill` or `decode`.
</ParamField>

<Indent>
  <ParamField path="nodeCount" type="integer" default="2">
    Number of nodes to deploy. Minimum `2` and immutable after creation. Total GPUs used is `nodeCount × container GPU request`.
  </ParamField>
</Indent>

  <ParamField path="roles" type="[]ComponentRoleSpec">
  Named Pod-producing parts of a compound component, keyed by `name`. Multinode components must contain exactly one `leader` and one `worker`; their cardinality is fixed by `multinode.nodeCount`, and omitted role counts default to `1` and `multinode.nodeCount - 1`, respectively. Omit the field to retain the implicit leader/worker layout. If either multinode role sets `podTemplate`, both roles must set one and the component-level `podTemplate` must be absent.

  LPX components use `agent` for Agent Pods and `conductor` for the GPU runtime of a hybrid build. A component with a hybrid build declares a conductor role with an explicit template. A component with an LPU-only build declares no conductor role and serves through a `runtime` init container in its agent template. In a speculative pair, both builds are LPU-only, the draft has only an agent role, and the target serves through its agent `runtime` init container. Reconciliation rejects a conductor role on an LPU-only build, and the DGD reports `status.state: failed`. A component with no conductor role and no `runtime` init container serves no Dynamo endpoint. When the DGD has no serving LPX component, the operator runs each such component as an independent engine with its own scaling group, and it gets no discovery Service. Keep its `replicas` at `1`: a change of that count changes the worker hash of the DGD, and all workers of the DGD start again. When some LPX components of a DGD serve and some do not, the DGD must have exactly two LPX components, which form one speculative pair. Reconciliation rejects a different mix, and the DGD reports `status.state: failed`.

  Standalone DCD roles cannot use LPX templates or DGD-only provider overrides. See [ComponentRoleSpec](full-api-reference.mdx#componentrolespec).
</ParamField>

<Indent>
  <ParamField path="name" type="string" required={true}>
    Semantic role name: `leader` or `worker` for ordinary multinode components, `conductor` or `agent` for LPX components. Names must be unique within the component.
  </ParamField>
  <ParamField path="replicas" type="integer">
    Logical cardinality of this role in one complete component instance; minimum `1`. For ordinary multinode components, admission defaults and persists an omitted value as `leader: 1` or `worker: multinode.nodeCount - 1`; an explicit value must match that fixed shape. For LPX, omitted conductor replicas use the smallest count that the hybrid build supports. Agent replicas are derived from the model build and `lpx.experimental.localPartitions`; an explicit count must match that derived count.
  </ParamField>
  <ParamField path="podTemplate" type="core/v1.PodTemplateSpec">
    Complete Pod template for this role. It must include a container named `main` with a non-empty `image`. Role templates do not inherit from each other or from the component-level template.

    In multinode sidecar mode, the leader must declare `spec.initContainers[name=runtime]`. The worker may omit it when its engine ranks do not publish KV events or serve requests. Each declared runtime init container receives Dynamo defaults. Main container images are not used to infer Dynamo versions, including for workers without a runtime init container. Set `backendFramework` explicitly, as the examples do; the operator does not infer a backend from a native engine command.

    LPX components may declare it only in the role template whose Pods host the engine: `conductor` for a hybrid build, which requires it, or `agent` for an LPU-only build, alone or as a speculative target. Admission rejects it on other roles. Admission cannot read the build, so reconciliation rejects a build that does not match: a conductor role on an LPU-only build, alone or in a speculative pair, a hybrid build whose conductor omits it, or an agent `runtime` sidecar on a hybrid build. The DGD then reports `status.state: failed`.

    For multinode components, supplying complete role templates transfers ownership of backend-specific leader and worker commands and topology arguments to the user; Dynamo skips its vLLM, SGLang, and TensorRT-LLM role-dependent launch rewrites. Common Pod and workload wiring remains operator-owned. When the engine and Dynamo run together in `main`, Dynamo still injects the shared vLLM multiprocessing coordination port `29500`. In sidecar mode the role templates own every launch flag, including `--master-port`. Multinode role templates cannot currently be combined with GMS or failover. The component remains the lifecycle, rollout, scaling, service, and status boundary.

    For LPX components, every declared role requires its own template. Agent and conductor templates are independent.

    <a href="https://pkg.go.dev/k8s.io/api/core/v1#PodTemplateSpec" target="_blank">core/v1.PodTemplateSpec</a>
  </ParamField>
  <ParamField path="providerOverride" type="ProviderOverride">
    Provider configuration for the workload unit generated for this role. Available only on ordinary multinode components embedded in a DGD. LPX roles do not support it; standalone DCD OpenAPI omits this field. For Grove multinode leader and worker roles, use target `PodCliqueTemplateSpec`; only `topologyConstraint` is allowed in `value`. Role overrides are not supported for inter-pod GMS components. See [ProviderOverride](dynamo-graph-deployment.mdx#provideroverride).
  </ParamField>
</Indent>

<ParamField path="sharedMemorySize" type="resource.Quantity">
  Size of the tmpfs mounted at `/dev/shm`. Omit to use the operator default (`8Gi`); set a positive quantity for a custom size; set `"0"` to disable the shared-memory volume entirely.

  <a href="https://pkg.go.dev/k8s.io/apimachinery/pkg/api/resource#Quantity" target="_blank">resource.Quantity</a>
</ParamField>

<ParamField path="globalDynamoNamespace" type="boolean" default="false">
  Places the component in the global Dynamo namespace (`dynamo`) rather than the per-deployment namespace. By default, the operator combines the Kubernetes namespace and DGD name with a hyphen and replaces dots in the DGD name with hyphens. If the result exceeds 63 characters, the operator shortens it and appends a 16-character hash derived from the original namespace/name pair. Values of 63 characters or fewer remain unchanged.
</ParamField>

<ParamField path="modelRef" type="ModelReference">
  References a model served by this component. When set, a headless service is created for endpoint discovery.
</ParamField>

<Indent>
  <ParamField path="name" type="string" required={true}>
    Base model identifier, for example `llama-3-70b-instruct-v1`.
  </ParamField>
  <ParamField path="revision" type="string">
    Model revision or version.
  </ParamField>
</Indent>

<ParamField path="scalingAdapter" type="ScalingAdapter">
  Opts the component into a [DynamoGraphDeploymentScalingAdapter](full-api-reference.mdx#dynamographdeploymentscalingadapter) (DGDSA). Set it — even as an empty object, `scalingAdapter: {}` — to create a DGDSA that owns `replicas` so external autoscalers (HPA, KEDA, Planner) can drive scaling through the Scale subresource. Omit the field to opt out.
</ParamField>

<ParamField path="frontendSidecar" type="string">
  Designates a container in each selected complete Pod template as the frontend sidecar. The value must match a container `name` in the component template or every role template; the operator merges its frontend-sidecar defaults (Dynamo env vars, ports, health probes) into that container the same way it merges into `main`.

  Strict namespace-prefix matching uses the sidecar's own image version, independently of the component's runtime container and `runtimeVersionOverride`. If the sidecar image tag does not identify the runtime version, set `DYN_NAMESPACE_PREFIX_STRICT=true` in that container's `env` when its image contains the strict-prefix implementation.
</ParamField>

<ParamField path="compilationCache" type="CompilationCacheConfig">
  Configures a PVC-backed compilation cache. Only vLLM has a default mount path and operator-managed cache environment variables. Other engines require an explicit `mountPath`, and the operator only mounts the PVC for them; admission rejects a `compilationCache` without `mountPath` when the resolved engine has no default.
</ParamField>

<Indent>
  <ParamField path="pvcName" type="string" required={true}>
    Name of a user-created PVC, which must exist in the same namespace as the deployment.
  </ParamField>
  <ParamField path="mountPath" type="string">
    Overrides the backend-specific default mount path. Only vLLM has a default; for other engines `mountPath` is required.
  </ParamField>
</Indent>

<Warning>
  Cached artifacts (for example vLLM's `torch.compile`/CUDA graph cache) are specific to the
  backend, torch, and CUDA versions that produced them. After upgrading to a new Dynamo release —
  or any change to the underlying backend image — clear the PVC's contents before redeploying.
  Stale entries from an older build have caused worker crashes at startup (for example an NVML
  assertion failure during CUDA graph capture) that disappear once the cache is emptied.
</Warning>

<ParamField path="eppConfig" type="EPPConfig" deprecated={true}>
  Deprecated: omit `eppConfig` and use the native Rust EPP, which is configured through environment variables and takes no config file. Presence of this field selects the legacy Go EPP pod contract, so existing deployments keep running across an operator upgrade until you clear it.

  Only valid when `type` is `epp`, and its use is decided by the component's resolved runtime version: required below 1.5.0 (legacy Go EPP image), forbidden at 1.5.0 and later (native Rust EPP image). Migrate by clearing `eppConfig` and moving to a 1.5.0+ image in the same update. Exactly one of `configMapRef` or `config` must be set. See the [Gateway API Routing Reference](../components/gateway-api-routing.mdx).
</ParamField>

<Indent>
  <ParamField path="configMapRef" type="core/v1.ConfigMapKeySelector">
    References a user-provided ConfigMap key containing EPP configuration. Mutually exclusive with `config`.

    <a href="https://pkg.go.dev/k8s.io/api/core/v1#ConfigMapKeySelector" target="_blank">core/v1.ConfigMapKeySelector</a>
  </ParamField>
  <ParamField path="config" type="EndpointPickerConfig">
    EPP `EndpointPickerConfig` supplied inline. The operator marshals it to YAML and creates the ConfigMap for you. Mutually exclusive with `configMapRef`.
  </ParamField>
</Indent>

<ParamField path="topologyConstraint" type="TopologyConstraint">
  Component-level topology placement. See the [SpecTopologyConstraint API](full-api-reference.mdx#spectopologyconstraint).
</ParamField>

<Indent>
  <ParamField path="packDomain" type="string" required={true}>
    Topology domain to pack pods within. Must match a domain defined in the referenced `ClusterTopology`. When the parent DGD also sets `spec.topologyConstraint.packDomain`, this value must be narrower than or equal to it.
  </ParamField>
</Indent>

<ParamField path="experimental" type="ExperimentalSpec">
  Opt-in preview features whose API shape may change in breaking ways between `v1beta1` releases. Fields here are **not** covered by the normal `v1beta1` deprecation policy — do not rely on them for production workloads.

  See: [ExperimentalSpec](#experimentalspec)
</ParamField>

## Dynamo Sidecar Mode

Declaring `spec.podTemplate.spec.initContainers[name=runtime]` activates Dynamo sidecar mode. You must declare this init container yourself; the operator merges defaults into it and does not create it. It must specify a non-empty `image` and `restartPolicy: Always`. The name alone selects the mode; a missing restart policy is rejected. `spec.podTemplate.spec.containers[name=runtime]` or an init container with another name does not activate it.

The operator injects Dynamo environment variables, identity, transport TLS, system port, and startup, liveness, and readiness probes into `spec.podTemplate.spec.initContainers[name=runtime]`. The `spec.podTemplate.spec.containers[name=main]` container runs the engine with user-provided launch configuration and probes. Graph-level environment variables apply to both containers; compilation cache and shared-memory configuration remain on `spec.podTemplate.spec.containers[name=main]`. A separate `frontendSidecar` is supported.

Both containers use the [environment composition contract](../../kubernetes/model-deployment/deploy-with-dgd.md#environment-variable-order). For operator origins 1.8.0 and later, each source list retains its relative order, container-level definitions override general defaults, and cross-layer references are topologically ordered. Older or missing origins retain legacy sorting and de-duplication, including the existing placement of backend additions. `VLLM_CACHE_ROOT` applies only to the engine container.

Backend inference inspects the engine in `main` for a Dynamo launcher (`python -m dynamo.<backend>`). It does not infer a backend from a native engine command such as `vllm-rs`, a shell wrapper, or an image entrypoint, because the resolved backend is part of the worker-generation hash and a new inference rule would roll existing workloads. Set `backendFramework` explicitly for native engines to receive backend and compilation-cache defaults. vLLM prefill LoRA fallback classification applies the same launcher detection to the running Pod, so native engine prefill Pods do not receive it; an explicit `backendFramework` does not enable it. Changing the runtime sidecar's launch does not change engine backend inference.

In Kubernetes discovery mode, Planner associates `DynamoWorkerMetadata` registrations with ready, non-terminating Pods by their Pod owner UID and DGD component labels. It reads the registered component, endpoint, model, and worker role instead of reconstructing native sidecar flags or environment variables. Only the active worker revision and runtime namespace are selected during rollout; stale Pod UIDs and LoRA adapter records are excluded. Conflicting registered identities within one active component are reported as an error. Registration-based identity requires permission to list Pods as well as worker metadata. If an older service account cannot list Pods, Planner warns and retains its status/default fallback; grant `list` on `pods` to discover native custom names, registered models, and runtime capabilities. Other API errors still propagate.

The operator leaves native sidecar `servedModelName` and `runtimeComponentName` status absent. Kubernetes Planner obtains those identities from registration, including positional engine models and custom aggregated component names. Without Kubernetes registrations, Planner retains its existing defaults and model-status fallback; discovery of custom native identity through etcd is not implemented by this change.

This mode supports `worker`, `prefill`, and `decode` components. Multinode sidecars support SGLang, vLLM, and TensorRT-LLM. Checkpoint, GPU memory service, and failover cannot be enabled in sidecar mode. Other component types cannot declare `spec.podTemplate.spec.initContainers[name=runtime]`.

LPX components may declare it in a role template instead, as described under `roles[].podTemplate`.

The same convention applies to `v1alpha1` through `spec.extraPodSpec.initContainers[name=runtime]`. Conversion preserves the live init-container list. Adding, renaming, or removing `spec.podTemplate.spec.initContainers[name=runtime]` changes the mode and can trigger a worker rollout. Reserve this name for the Dynamo runtime; rename unrelated init containers before upgrading the operator.

```yaml
podTemplate:
  spec:
    containers:
      - name: main
        image: <engine-image>
    initContainers:
      - name: runtime
        image: <dynamo-sidecar-image>
        restartPolicy: Always
```

Multinode sidecar deployments require complete `leader` and `worker` `roles[].podTemplate` definitions instead of a shared `podTemplate`. Set `backendFramework` explicitly, as the examples do; without it the operator applies no backend defaults and no provider startup ordering. The leader must declare a runtime init container. The worker may omit it when its engine ranks do not publish KV events or serve requests. Each role's template supplies the engine command and topology arguments. The operator does not inject executor or coordination flags in sidecar mode, and it does not apply the TensorRT-LLM SSH key mount, `mpirun` wrapper, or worker probe rewrite.

For DGDs created with operator version 1.6.0 or later, `main` and each declared `runtime` receive `DYNAMO_RANK` and `DYNAMO_LEADER_ADDRESS`. The operator preserves the authored engine configuration in `main` and merges Dynamo defaults into each declared runtime init container. In sidecar mode, main container images are not used to infer Dynamo versions, including for workers without a runtime init container. Deployments that run the engine and Dynamo together in `main` retain shared-template support and generated multinode arguments.

Shared memory, compilation cache, provider startup ordering, and group management retain their existing behavior. See [Sidecar Engines](../../developer-guide/knowledge-base/concepts/system-architecture/sidecar-backends.mdx) for each engine's topology requirements and examples.

Set the engine launch configuration and sidecar command for your backend. See the [vLLM](https://github.com/ai-dynamo/dynamo/tree/main/lib/sidecar/vllm/deploy) and [TensorRT-LLM](https://github.com/ai-dynamo/dynamo/tree/main/lib/sidecar/trtllm/deploy) sidecar manifests for complete examples, including `multinode_tp.yaml` and `multinode_dp.yaml`.

## Runtime Version Compatibility

DGD admission requires `runtimeVersionOverride` for components with `type: frontend`, `worker`, `prefill`, `decode`, `planner`, or `epp` when any runtime image tag lacks a parseable semantic version. Controller-generated DCDs may omit it. An override is also needed when the parsed tag differs from the Dynamo runtime version. The `runtimeVersionOverride` image selection rules apply to both the shared `podTemplate` and `roles[].podTemplate`. The override must match the Dynamo version in every affected runtime container.

Components without a `type` do not require `runtimeVersionOverride`. Custom helper types are also exempt in `v1alpha1` only; `v1beta1` does not allow custom types. LPX retains its exemption. No Dynamo runtime version is defaulted for these helpers; an image is still required, and an explicitly supplied override must satisfy its format constraints. For example, this DGD helper is valid without an override:

```yaml
apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeployment
metadata:
  name: helper-example
spec:
  components:
    - name: helper
      podTemplate:
        spec:
          containers:
            - name: main
              image: busybox:latest
              command: ["sh", "-c"]
              args: ["while true; do sleep 30; done"]
```

Setting a previously unset component type to `frontend`, `worker`, `prefill`, `decode`, `planner`, or `epp` revalidates its runtime version even when the image and override are unchanged. Once set, the component type is immutable in both `v1alpha1` and `v1beta1`. With the image above, adding `type: worker` without a valid `runtimeVersionOverride` is rejected.

Standalone DCDs may omit `runtimeVersionOverride` even when the runtime image tag is not parseable, except for `type: epp`, which requires a resolvable version to validate its EPP configuration contract.

When updating an image to a different Dynamo runtime version, update any configured `runtimeVersionOverride` in the same change, or remove it if the new image tag correctly identifies the runtime version. The operator uses the resolved runtime version to select feature gates that control how it renders the component's PodSpec, including flags, environment variables, and probes. For Dynamo 1.5.0 and later, changing the override alone may change the rendered PodSpec or worker revision and trigger a rollout, even when the image reference is unchanged. Keep the override aligned with the Dynamo runtime actually contained in the image.

For components generated by a DGDR, an explicit component override takes precedence over the DGDR-level default. See [Profiler image version compatibility](dynamo-graph-deployment-request.mdx#profiler-image-version-compatibility).

## Status

The operator maintains observed state under `status`.

<ParamField path="status.conditions" type="[]metav1.Condition">
  Standard Kubernetes conditions. `Available` reports whether the component is serving traffic; `DynamoComponentReady` reports whether the underlying Dynamo component is ready.

  For a Deployment-backed component, `Available` is `False` with reason `ContainerCrashLooping` while a not-Ready Pod that the Deployment selects, other than one being deleted, has a container that restarted at least twice and is down after a non-zero exit. During a rollout this includes Pods of the previous template. LeaderWorkerSet-backed components do not report it.

  When the workload cannot render, for example because its `checkpointRef` PodSnapshot was deleted, the operator can lower an owned Deployment or LeaderWorkerSet to an explicit `replicas` target, including an intermediate rolling-update target. The fallback never raises replicas or changes the Pod template. Scale-up requires successful rendering and normal sync. API writes and dependency read failures remain retryable.

  Before changing a workload, the operator reads the live DCD and checks its UID, generation, explicit replica target, and deletion state. A mismatch skips the patches. The DCD can still change between that read and a child patch; each child's `resourceVersion` protects only that child's write.

  If both legacy and bounded LeaderWorkerSet names are owned, a zero target drains both independently. A foreign LeaderWorkerSet at the unused name is left untouched and does not block the drain. With a positive target and both names owned, neither set changes while rendering fails; this overlap can still stall a rolling update. After the zero target is applied or confirmed, `Available` is `False` with reason `ScaledDownWithoutRender`, and its message includes the render error. The existing top-level `status.observedGeneration` advances on success. Replica status copies the native child's observed counts; Deployment `status.replicas` excludes terminating Pods. The DGD checks old workload Pod termination separately before completing the drain. Positive targets keep returning the render error.

  <a href="https://pkg.go.dev/k8s.io/apimachinery/pkg/apis/meta/v1#Condition" target="_blank">metav1.Condition</a>
</ParamField>

<ParamField path="status.observedGeneration" type="integer">
  Most recent `metadata.generation` the controller has reconciled. A component is up to date when this equals `metadata.generation`.
</ParamField>

<ParamField path="status.component" type="ComponentReplicaStatus">
  Replica status for this component: desired, ready, and available counts. Shares the shape documented on the [DGD Reference](dynamo-graph-deployment.mdx#componentreplicastatus).
</ParamField>

## Additional Types

Nested struct types referenced by the fields above, broken out here to keep the field lists shallow. Types prefixed `core/v1.`, `metav1.`, `resource.`, or `runtime.` are standard Kubernetes types and link to their Go package documentation instead of being expanded.

### ExperimentalSpec

Groups opt-in preview features for a component. Referenced by `experimental`. Nested types (`GMSClientPodSpec`, `ComponentCheckpointJobConfig`, `DynamoCheckpointIdentity`) are expanded inline under the field that references them.

<ParamField path="power" type="PowerSpec">
  Configures a runtime GPU power limit for a worker embedded in a DGD. Standalone DCDs reject this field. See [Runtime GPU power limits](dynamo-graph-deployment.mdx#runtime-gpu-power-limits) for examples, supported deployment paths, and annotation conflicts.

  <ParamField path="limitWattsPerGPU" type="integer">
    Requested power limit in watts per GPU. Required when `power` is set. Minimum `1`.
  </ParamField>
</ParamField>

<Warning>
  These preview features can change or disappear between `v1beta1` releases without a name-preserving graduation path. They are excluded from the `v1beta1` deprecation policy — do not rely on them for production workloads.
</Warning>

<ParamField path="gpuMemoryService" type="GPUMemoryServiceSpec">
  Configures the GPU Memory Service (GMS). When set, GPU access for GMS clients is managed through Dynamic Resource Allocation (DRA), and the operator replaces the `spec.podTemplate.spec.containers[name=main]` container's GPU resources with a DRA `ResourceClaim`.
</ParamField>

<Indent>
  <ParamField path="mode" type="GPUMemoryServiceMode" default="IntraPod">
    Selects the GMS deployment topology.

    <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>IntraPod</Badge> <Badge intent="note" minimal>InterPod</Badge></span>
  </ParamField>
  <ParamField path="deviceClassName" type="string" default="gpu.nvidia.com">
    The DRA `DeviceClass` to request GPUs from.
  </ParamField>
  <ParamField path="extraClientContainers" type="[]string">
    Additional user-declared containers that should be wired as GMS clients in service pods. `SnapshotJob` capture Pod clients are declared under `checkpoint.job.gmsClientContainers` instead. In each rendered pod, only matching container names are wired; absent names are ignored. Each name must match `^[a-z0-9]([-a-z0-9]*[a-z0-9])?$`, 1–63 characters.
  </ParamField>
  <ParamField path="extraClientPods" type="[]GMSClientPodSpec">
    Additional GMS client pods for inter-pod GMS. Reserved for future use and rejected until inter-pod client orchestration is wired.
  </ParamField>
  <Indent>
    <ParamField path="name" type="string" required={true}>
      Identifies this client pod. Must match `^[a-z0-9]([-a-z0-9]*[a-z0-9])?$`, 1–63 characters.
    </ParamField>
    <ParamField path="podTemplate" type="core/v1.PodTemplateSpec" required={true}>
      Configures the pod to run as a GMS client.

      <a href="https://pkg.go.dev/k8s.io/api/core/v1#PodTemplateSpec" target="_blank">core/v1.PodTemplateSpec</a>
    </ParamField>
  </Indent>
</Indent>

<ParamField path="failover" type="FailoverSpec">
  Configures active-passive GPU failover for a worker component. The `spec.podTemplate.spec.containers[name=main]` container is cloned into two engine containers (active + standby) sharing GPUs via DRA, and the standby acquires the flock when the active engine fails. Requires `gpuMemoryService` to be set, `failover.mode` to match `gpuMemoryService.mode`, and the `nvidia.com/dynamo-kube-discovery-mode: container` annotation on the DGD.
</ParamField>

<Indent>
  <ParamField path="mode" type="GPUMemoryServiceMode" default="IntraPod">
    Failover deployment topology. Must match the GMS `mode` on the same component.

    <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>IntraPod</Badge> <Badge intent="note" minimal>InterPod</Badge></span>
  </ParamField>
  <ParamField path="numShadows" type="integer" default="1">
    Number of shadow (standby) engine containers per rank. Reserved for future use; the operator currently creates exactly one shadow. Minimum `1`, maximum `1`.
  </ParamField>
</Indent>

<ParamField path="grove" type="GroveSpec">
  Configures experimental Grove workload rendering for a component in a DGD. Requires the Grove pathway.
</ParamField>

<Indent>
  <ParamField path="forceScalingGroup" type="boolean">
    When `true`, renders a single-node component as a `PodCliqueScalingGroup` with one single-pod PodClique per replica. The first `minAvailable` replicas join the deployment's base PodGang; each additional replica gets a separate PodGang. `false` or omission retains automatic selection: multinode and inter-pod GMS components use scaling groups, while other single-node components use a PodClique. Immutable after creation.
  </ParamField>
</Indent>

<ParamField path="checkpoint" type="ComponentCheckpointConfig">
  Experimental process checkpoint/restore through standalone Snapshot. The API retains the name `checkpoint`; configure it under `spec.components[*].experimental` in a DGD. Enable checkpoint support in the Dynamo operator and install Snapshot before using this field.

  Set `enabled: true` without `checkpointRef` for DGD-managed capture through a `SnapshotJob`. Set `checkpointRef` to restore an existing compatible `PodSnapshot` in the same namespace. Omit the deprecated `mode` and `identity` fields.

  Restore admission accepts a worker container only if it directly runs `python -m <module>`. Enabling checkpointing makes the module responsible for calling `maybe_run_restore_standby_mode()` before importing runtime or backend code; no additional annotation is needed. Shell wrappers and non-Python launchers are rejected. See [Use a Custom Worker Entrypoint](../../kubernetes/model-deployment/model-loading/snapshot.mdx#use-a-custom-worker-entrypoint).
</ParamField>

<Warning>
Dynamo v1.5.0 is a hard compatibility boundary for checkpoint resources. Dynamo creates automatic captures through the standalone Snapshot operator's `SnapshotJob` API, and `checkpointRef` names a standalone `PodSnapshot`. Legacy `DynamoCheckpoint` objects and their artifacts cannot be restored.

The upgrade does not delete the legacy `DynamoCheckpoint` CRD, instances, `PodSnapshot` objects, `PodSnapshotContent` objects, PVC data, or stored artifacts. Before upgrading, list retained `DynamoCheckpoint` objects and legacy `PodSnapshot` objects labeled `nvidia.com/snapshot-owner`, recreate any required snapshots through the standalone Snapshot APIs, and delete unneeded legacy checkpoints while the old controller can still run their finalizers. After upgrading, review and remove unsupported resources manually. Do not delete the shared `PodSnapshot` or `PodSnapshotContent` CRDs because the standalone Snapshot operator uses them.
</Warning>

<Indent>
  <ParamField path="enabled" type="boolean" required={true}>
    Whether checkpointing is enabled for this component. When `true`, omit `checkpointRef` for a DGD-managed automatic checkpoint, or set `checkpointRef` to restore a `PodSnapshot` in the same namespace. Omit the `checkpoint` block, or set `enabled: false`, to disable checkpointing.
  </ParamField>
  <ParamField path="startupPolicy" type="CheckpointStartupPolicy" default="Immediate">
    When serving workers start relative to automatic capture. `Immediate` starts them cold while the `SnapshotJob` runs; only Pods created after capture completes restore. Snapshot readiness does not restart existing workers. `WaitForCheckpoint` keeps serving replicas at zero until capture completes and the `PodSnapshot` is Ready, then starts them from it. Capture completion includes any helper containers that persist state.

    <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>Immediate</Badge> <Badge intent="note" minimal>WaitForCheckpoint</Badge></span>
  </ParamField>
  <ParamField path="deletionPolicy" type="CheckpointDeletionPolicy" default="Delete">
    Whether DGD-managed capture resources and snapshot artifacts are deleted or retained when the owning DGD is deleted. Explicit `checkpointRef` PodSnapshots are never owned or deleted by the DGD, and retained automatic checkpoints are not valid `checkpointRef` targets.

    <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>Delete</Badge> <Badge intent="note" minimal>Retain</Badge></span>
  </ParamField>
  <ParamField path="checkpointRef" type="string">
    Names an existing `PodSnapshot` in the same namespace. Before workers can restore, the snapshot must be Ready and carry matching Dynamo compatibility metadata for the target worker configuration. If the named snapshot does not exist, its capture has failed, or its compatibility metadata does not match, the operator reports an error and does not restore workers from it. Both startup policies perform these checks.

    Standalone worker-class (`worker`, `prefill`, or `decode`) `DynamoComponentDeployment` resources cannot set this field; configure it on the component in the owning DGD. Do not set `job` with `checkpointRef`.
  </ParamField>
  <ParamField path="targetContainerName" type="string" default="main">
    The workload container to snapshot and restore. Must match `^[a-z0-9]([-a-z0-9]*[a-z0-9])?$`, 1–63 characters.

    Automatic captures run this container under Snapshot's cuInterpose launcher, so it must set `command`. The `main` container always has one, because the operator defaults it to `/bin/sh -c`. To opt out, set the pod template annotation `nvidia.com/cuda-shared-memory-support: disabled`. Multi-GPU captures can then fail when NCCL uses cuMem or NVLS memory.
  </ParamField>
  <ParamField path="job" type="ComponentCheckpointJobConfig">
    Customizes the DGD-managed `SnapshotJob` capture Pod.
  </ParamField>
  <Indent>
    <ParamField path="gmsClientContainers" type="[]string">
      `SnapshotJob` capture Pod containers that should receive GMS client wiring. Requires `gpuMemoryService` on the component. Each name must match `^[a-z0-9]([-a-z0-9]*[a-z0-9])?$`, 1–63 characters.
    </ParamField>
    <ParamField path="podTemplate" type="core/v1.PodTemplateSpec">
      Customizes the `SnapshotJob` capture Pod. The operator starts from the selected workload container and merges this template, so you can add helper containers such as `gms-saver`.

      <a href="https://pkg.go.dev/k8s.io/api/core/v1#PodTemplateSpec" target="_blank">core/v1.PodTemplateSpec</a>
    </ParamField>
  </Indent>
  <ParamField path="mode" type="CheckpointMode" deprecated={true}>
    Deprecated: omit `mode`. Use `enabled: true` without `checkpointRef` for a DGD-managed automatic checkpoint, or use `checkpointRef` to restore a named PodSnapshot.

    <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>Auto</Badge> <Badge intent="note" minimal>Manual</Badge></span>
  </ParamField>
  <ParamField path="identity" type="DynamoCheckpointIdentity" deprecated={true}>
    Deprecated: omit for DGD-managed checkpoints; the operator ignores this field. Use `checkpointRef` to restore an existing `PodSnapshot`.
  </ParamField>
  <Indent>
    <ParamField path="model" type="string" required={true} deprecated={true}>
      Model identifier, for example `meta-llama/Llama-3-70B`.
    </ParamField>
    <ParamField path="backendFramework" type="string" required={true} deprecated={true}>
      Runtime framework.

      <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>vllm</Badge> <Badge intent="note" minimal>sglang</Badge> <Badge intent="note" minimal>trtllm</Badge></span>
    </ParamField>
    <ParamField path="dynamoVersion" type="string" deprecated={true}>
      Dynamo platform version.
    </ParamField>
    <ParamField path="tensorParallelSize" type="integer" default="1" deprecated={true}>
      Tensor parallel configuration. Deprecated: checkpoint launch uses the pod template instead. Minimum `1`.
    </ParamField>
    <ParamField path="pipelineParallelSize" type="integer" default="1" deprecated={true}>
      Pipeline parallel configuration. Deprecated: checkpoint launch uses the pod template instead. Minimum `1`.
    </ParamField>
    <ParamField path="dtype" type="string" deprecated={true}>
      Data type, for example `fp16`, `bf16`, or `fp8`.
    </ParamField>
    <ParamField path="maxModelLen" type="integer" deprecated={true}>
      Maximum sequence length. Minimum `1`.
    </ParamField>
    <ParamField path="extraParameters" type="map[string]string" deprecated={true}>
      Legacy identity parameters. Ignored for DGD-managed automatic capture.
    </ParamField>
  </Indent>
</Indent>

## Inspect a DCD

```bash
# List component deployments (short name: dcd)
kubectl get dcd -n $NAMESPACE

# Detailed status and conditions
kubectl describe dcd my-worker -n $NAMESPACE

# Readiness at a glance
kubectl get dcd my-worker -n $NAMESPACE \
  -o jsonpath='{.status.conditions[?(@.type=="Available")].status}'
```

## Related pages

<CardGroup cols={2}>
  <Card title="DGD Reference" icon="diagram-project" href="dynamo-graph-deployment.mdx">
    The graph resource whose `components` embed this spec.
  </Card>
  <Card title="DGDR Reference" icon="wand-magic-sparkles" href="dynamo-graph-deployment-request.mdx">
    Generate a DGD by intent instead of authoring components.
  </Card>
  <Card title="Deploy with DGD" icon="rocket" href="../../kubernetes/model-deployment/deploy-with-dgd.md">
    Task-oriented walkthrough of authoring a graph deployment.
  </Card>
  <Card title="Install Dynamo" icon="gears" href="../../kubernetes/installation/install-dynamo.md">
    Install and configure the Dynamo platform and operator.
  </Card>
</CardGroup>
