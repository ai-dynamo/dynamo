---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: DynamoGraphDeploymentRequest (DGDR) Reference
subtitle: Field reference and lifecycle for the DynamoGraphDeploymentRequest custom resource — Dynamo's deploy-by-intent generator.
---

A `DynamoGraphDeploymentRequest` (DGDR) is Dynamo's deploy-by-intent generator for [`DynamoGraphDeployment`](dynamo-graph-deployment.mdx) (DGD) resources. You describe what you want to run and your performance targets; the profiler determines a configuration and produces the DGD that serves traffic.

For the task-oriented walkthrough — authoring a request step by step — see [Auto Deploy with DGDR](../../kubernetes/auto-deployment/auto-deploy-with-dgdr.md). For ready-to-copy manifests, see [DGDR Templates](../../recipes/kubernetes-templates/dgdr.mdx).

This page documents the `nvidia.com/v1beta1` API — the storage version.

## v1beta2 availability

The `nvidia.com/v1beta2` Request, Run, and Candidate APIs are available without a feature gate.
They are not feature complete.
The operator installs their CRDs and reconciles native v1beta2 Requests by default;
`v1beta1` remains the Request storage version. Installations with `dynamo-operator.upgradeCRD=false`, including namespace-restricted
installations, require an administrator to install the matching CRDs before upgrading the operator.

Custom operator invocations may omit `--operator-image` at startup. Before preparing a new Run
execution, set it to the image matching the running operator build; Helm supplies it automatically.
Without it, reconciliation retries without freezing the execution input or creating a Job.
Existing executions continue using their frozen publisher image.

On a cluster with discoverable GPUs, a native Request can use admission defaults:

```yaml
apiVersion: nvidia.com/v1beta2
kind: DynamoGraphDeploymentRequest
metadata:
  name: qwen3-search
spec:
  model:
    name: Qwen/Qwen3-0.6B
```

Planner live retune remains a separate, disabled-by-default feature with its existing opt-ins.
See the [installation guide](../../kubernetes/installation/install-dynamo.md)
for upgrade instructions and [Planner Live Retune](../../kubernetes/auto-deployment/planner-live-retune.md)
for the additional configuration and permissions.

## Conversion views

When the `nvidia.com/v1beta2` API is served, the API server represents a native
`v1beta2` request through `v1alpha1` or `v1beta1` by populating `spec.v1beta2`.
Conversely, it represents a native `v1beta1` request through `v1beta2` by
populating `spec.v1beta1`. These fields are read-only conversion views. Create
and modify a request through the API version that owns its native fields; do not
set or edit the conversion field directly. An unchanged conversion view can be
written back without changing the stored request.

### v1beta2 hardware SKU

`spec.hardware.gpu.sku` in `nvidia.com/v1beta2` is an open string containing an
AISimulate system-catalog identifier. The AISimulate release bundled with this
Dynamo release includes `a100_pcie`, `a100_sxm`, `a30`, `b200_sxm`, `b300_sxm`,
`b60`, `gb200`, `gb300`, `h100_pcie`, `h100_sxm`, `h200_sxm`, `l4`, `l40s`, and
`rtx_pro_6000_server`.

Admission passes an explicit SKU through unchanged. It warns when the bundled
catalog does not contain that identifier, but does not reject it: an external
AISimulate systems catalog may provide additional identifiers.

Omit `hardware` to let admission discover and persist `sku`, `budget`, and
`numGpusPerNode`. An exactly empty `hardware: {}` object opts out of all operator
cluster and DCGM discovery and typed hardware defaults. Any nonempty object,
including `hardware: {gpu: {}}`, is partial hardware intent: admission discovers
and persists each missing field while preserving every explicit value. The Run
controller never performs hardware discovery.

Set all three values to bypass discovery with fully explicit hardware. An unknown
SKU must provide both `budget` and `numGpusPerNode`, because admission cannot map
that identifier to cluster capacity or topology.

```yaml
apiVersion: nvidia.com/v1beta2
kind: DynamoGraphDeploymentRequest
metadata:
  name: future-accelerator
spec:
  model:
    name: Qwen/Qwen3-0.6B
  hardware:
    gpu:
      sku: future_accelerator # Passed to AISimulate unchanged; admission warns if unknown.
      budget: 8
    numGpusPerNode: 8        # Completes explicit hardware; admission performs no discovery.
```

To leave the complete hardware input to AISimulate and `inputOverrides`, use the
empty-object opt-out and supply both the upstream hardware selector and candidate
GPU budget yourself. Request and Run admission validate the merged input against
the bundled AISimulate input schema. Run specs remain immutable; unchanged specs
remain metadata-updatable after a bundled schema change.

```yaml
spec:
  hardware: {}
  aisim:
    inputOverrides:
      engine:
        hardware: h200_sxm
      optimization:
        constraints:
          max_candidate_gpus: 8
```

### v1beta2 KV-transfer bandwidth

In a disaggregated candidate, the prefill worker sends each request's KV cache to a
decode worker before decode starts. `spec.hardware.interconnect.kvTransferBandwidthGBps`
is the sustained bandwidth, in decimal GB/s, that one GPU has for that transfer. It is a
per-GPU value, not the aggregate of a node or of a parallel group. Prefer a measured value,
for example from a NIXL benchmark, to the nominal NIC rate.

The field lowers to AISimulate's `engine.kv_transfer.bandwidth_gb_per_second`. When it is
omitted, AISimulate's default models the transfer as instantaneous, so disaggregated
candidates report optimistic TTFT and goodput. See AISimulate's
[P/D KV transfer](https://github.com/ai-dynamo/aisimulate/blob/main/docs/replay/engine/kv-transfer.md)
documentation for how candidates use the bandwidth, including
[link sharing](https://github.com/ai-dynamo/aisimulate/blob/main/docs/replay/engine/kv-transfer.md#link-sharing).

```yaml
spec:
  model:
    name: Qwen/Qwen3-32B
  hardware:
    interconnect:
      kvTransferBandwidthGBps: 27.7 # Measured NIXL GPU-to-GPU bandwidth across nodes.
```

Setting `interconnect` does not opt out of hardware discovery. `inputOverrides` is applied
after lowering, as for every other field: `engine.kv_transfer` can replace the bandwidth,
set other transfer fields, or delete the transfer model with `null`.

<Note>
  Client-side `kubectl apply` incorrectly removes native `null` values. Use
  `{$null: true}` for deletions, or submit native nulls with `kubectl create`
  or `kubectl apply --server-side`.
</Note>

### v1beta2 Hugging Face Credentials

New Run Jobs give the AISimulate container an optional `HF_TOKEN` environment
variable from the `HF_TOKEN` key of `hf-token-secret` in the Run namespace by
default. [`spec.aisim.huggingFaceToken`](#hugging-face-token-and-data-cache-v1beta2)
selects a required Secret key for that container. Candidate preparation replaces
conventional whole-Secret imports in generated containers with the same optional
key binding after applying DGD overrides. An explicit `HF_TOKEN` binding or
container `envFrom` override takes precedence. Existing Runs and published Candidates
retain their original configuration. See
[Hugging Face credentials](../../developer-guide/security/secure-deployment-guidelines.md#hugging-face-credentials).

### v1beta2 DGD Overrides

DGDR v1beta2 is available without a feature gate and is not feature complete.
`spec.overrides.dgd` accepts one partial
`nvidia.com/v1beta1` DGD, applied to every selected Candidate across backends and topologies.
Other DGD API versions are not accepted here.

Overrides follow the DGD schema's [Server-Side Apply merge rules](https://kubernetes.io/docs/reference/using-api/server-side-apply/#merge-strategy).
For example, components and named containers merge by name; container `command` and
`args` are atomic lists and replace the entire generated list. These are examples:
the schema's map, set, and atomic markers determine how all fields merge. Omitted
fields retain their generated values.

The existing DGD `$patch: {args: append}` customization is also supported on a named
container. It appends the supplied arguments to an explicit generated `args` list and
removes the directive before validation. Both the target container and its `args`
must already exist. This is the only supported `$patch` operation.

```yaml
apiVersion: nvidia.com/v1beta2
kind: DynamoGraphDeploymentRequest
metadata:
  name: custom-worker-image
spec:
  model:
    name: Qwen/Qwen3-0.6B
  backends: [vllm] # OPTIONAL; restricts results to this backend.
  overrides: # OPTIONAL; omitted means no DGD override.
    dgd: # OPTIONAL; partial DGD resource.
      apiVersion: nvidia.com/v1beta1 # REQUIRED when dgd is set.
      kind: DynamoGraphDeployment # REQUIRED when dgd is set.
      metadata:
        labels:
          workload: customized
      spec:
        components:
          - name: worker
            podTemplate:
              spec:
                containers:
                  - name: main
                    image: registry.example/runtime:1.8.0
```

The override is frozen into the immutable Run spec and applied atomically: if a target
component is absent or any part cannot be applied, the Candidate retains the unchanged
generated DGD spec and reports `Valid=False`. A new named container can be added to an
existing component through the normal merge; `$patch: {args: append}` requires an
existing container instead.
For example, a `decode` override can fail for an aggregated Candidate whose topology
contains only `worker`. No subset of a failed override is applied.

Choose target names that exist in the results you want to keep. Restricting `backends`
can avoid engine-specific mismatches, but does not guarantee a particular topology.
A shared `decode` override can invalidate every aggregated result, including the entire
result set. Invalid Candidates still count toward `recommendation.maxCandidates` and
do not trigger replacement searches.

After a successful merge, a copy of the DGD undergoes strict server-side dry-run creation,
including DGD defaults, schema, CEL, and validating webhooks. The dry-run response is
discarded; the stored payload remains the one from before the check.
Unknown fields and incorrect field types remain visible on invalid Candidates;
`Valid=False` records the failure. Infrastructure failures are retried instead of being
recorded as an invalid deployment.

Retryable Candidate preparation errors are visible on the Run as `Published=False`,
reason `PublicationBlocked`, with the error in the condition's message. This includes
HTTP 403 from a DGD dry-run: RBAC changes propagate asynchronously, and a permission or
policy configuration can be repaired. The publisher keeps retrying and preserves the
already published Candidate references and progress. Once publication succeeds, it sets
`Published=True` with reason `PublicationSucceeded`. `Published` is owned by the publisher;
the Run controller independently owns `Completed`. Changing the request's spec stops the
old Run and its publisher before starting the replacement Run.

For example, the Run can report this status while retrying a denied DGD dry-run:

```yaml
status:
  conditions:
    - type: Published
      status: "False"
      reason: PublicationBlocked
      message: "DGD dry-run forbidden: exceeded namespace quota"
      observedGeneration: 1
      lastTransitionTime: "2026-11-04T18:00:00Z"
```

`Candidate.spec` contains exactly the DGD spec, including `backendFramework`.
DGD labels and annotations are copied to Candidate metadata. If an override fails to
apply, only the original generated labels and annotations are copied; metadata from
the failed override is discarded. If the merge succeeds but dry-run validation fails,
the override's labels and annotations remain on the invalid Candidate.
An override that makes the complete Candidate metadata invalid is rejected in full.
The total annotation-size limit includes generated annotations and the reserved
annotations added to the Candidate.

Candidate identity, including name, namespace, and owner references, cannot be overridden.
The following metadata is also reserved; attempts to override it fail atomically:

- Labels `nvidia.com/dgdr-run-uid` and `nvidia.com/dgdr-candidate-id`.
- Annotation `dgdr.nvidia.com/additional-resources`.
- Annotations with the `nvidia.com/dgd-` conversion-bookkeeping prefix.

Evaluation parameters, metrics, and the final `Valid` condition belong to Candidate status.
The condition's statuses and reasons are documented on
[`DynamoGraphDeploymentCandidateStatus.conditions`](full-api-reference.mdx#dynamographdeploymentcandidatestatus).

<Warning>
  A Candidate can retain an invalid DGD, including unknown fields or incorrect field types.
  Check for `status.conditions` with `type: Valid` and `status: "True"` before using its
  `spec` as a DGD. A missing condition does not mean validation succeeded.
</Warning>

```yaml
apiVersion: nvidia.com/v1beta2
kind: DynamoGraphDeploymentCandidate
metadata:
  name: example-candidate
spec: # Immutable, opaque DGD spec; preserved even when validation fails.
  backendFramework: vllm
  components:
    - name: frontend
      type: frontend
      replicas: 1
      podTemplate:
        spec:
          containers:
            - name: main
              image: nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.8.0
    - name: worker
      type: worker
      replicas: 1
      podTemplate:
        spec:
          containers:
            - name: main
              image: nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.8.0
              args: [--model, Qwen/Qwen3-0.6B]
status:
  parameters: # Original resolved simulation inputs.
    tp: 2
  metrics: # Original simulation results; not recomputed after overrides.
    throughput: 12.5
  conditions:
    - type: Valid
      status: "True"
      reason: ValidationSucceeded
      message: Strict DGD dry-run succeeded
      observedGeneration: 1
      lastTransitionTime: "2026-10-30T12:00:00Z"
```

<ParamField path="status.conditions" type="Condition[]">
  The `Valid` condition reports whether the Candidate's DGD passed override application
  and strict API admission. Its absence does not indicate success.

  | Type | Status | Reason | Meaning |
  | --- | --- | --- | --- |
  | `Valid` | `True` | `ValidationSucceeded` | The override was applied in full and the DGD passed strict dry-run admission. |
  | `Valid` | `False` | `OverrideTargetNotFound` | An override names a component absent from the generated DGD; the original DGD is retained. |
  | `Valid` | `False` | `OverrideFailed` | The override could not be applied in full, for example because it changes reserved metadata or has an invalid merge directive; the original DGD is retained. |
  | `Valid` | `False` | `ValidationFailed` | The resulting DGD was rejected by strict dry-run admission. |

  `Valid=True` means the API object is structurally valid and passed strict DGD admission
  at checking time. It does not indicate a running or Ready deployment, or prove image
  availability, GPU capacity, or successful workload scheduling.
</ParamField>

Overrides may change model, backend, GPU allocation, parallelism, images, or arguments.
The original simulation parameters and metrics are not a performance prediction for
the overridden DGD.

List only Candidates with `Valid=True` in the current namespace (requires `jq`):

```bash
kubectl get dynamographdeploymentcandidates -o json \
  | jq -r '.items[] | select(any(.status.conditions[]?; .type == "Valid" and .status == "True")) | .metadata.name'
```

Invalid Candidates count toward `recommendation.maxCandidates` and retain their original
search order in Run references. They do not trigger replacement searches. A successful
Run requires a successful search and at least one `Valid=True` Candidate; when all
selected Candidates are invalid, the Run fails and keeps them for diagnosis.

## Spec reference

Only `model` is unconditionally required by the schema. Admission rejects a new DGDR whose supplied `spec.image` has no parseable semantic-version tag unless `spec.runtimeVersionOverride` is set. When `spec.image` is omitted, the operator supplies a versioned default as described below.

<ParamField path="model" type="string" required={true}>
  Model to deploy — a HuggingFace ID (for example `Qwen/Qwen3-0.6B`, `meta-llama/Llama-3-70b`) or a private model name. Must be non-empty.
</ParamField>

<ParamField path="image" type="string">
  Container image for the profiling job (the planner image), for example `nvcr.io/nvidia/ai-dynamo/dynamo-planner:1.4.0`. For Dynamo < 1.1.0, use `dynamo-frontend`.
</ParamField>

<ParamField path="runtimeVersionOverride" type="string">
  Required when `spec.image` is set and has no parseable semantic-version tag, such as `latest`, a custom build tag, or a digest-only reference. Also supplies the default Dynamo runtime version for generated DGD components that do not set their own override. An explicit component value in `overrides.dgd` takes precedence. Set this when an effective generated component image has no parseable semantic-version tag or its tag does not identify the intended Dynamo runtime.

  Use canonical `MAJOR.MINOR.PATCH`, for example `"1.4.0"`, with each part between `0` and `9999` and no leading zeros, `v` prefix, prerelease suffix, or build metadata. This field does not change any image. See [Profiler image version compatibility](#profiler-image-version-compatibility).
</ParamField>

<ParamField path="backend" type="string" default="auto">
  Inference backend used for profiling and deployment.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>auto</Badge> <Badge intent="note" minimal>vllm</Badge> <Badge intent="note" minimal>sglang</Badge> <Badge intent="note" minimal>trtllm</Badge></span>
</ParamField>

<ParamField path="searchStrategy" type="string" default="rapid">
  Profiling depth. `rapid` performs a fast, AIC-backed sweep (~30s); `thorough` explores more configurations on real GPUs (2–4h).

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>rapid</Badge> <Badge intent="note" minimal>thorough</Badge></span>
</ParamField>

<ParamField path="autoApply" type="boolean" default="true">
  Automatically create a DGD after profiling completes. When `false`, the generated spec is stored in `status` for manual review instead of being applied.
</ParamField>

### Profiler image version compatibility

When `spec.image` is omitted, the operator defaults it on creation to
`nvcr.io/nvidia/ai-dynamo/dynamo-planner:<operatorVersion>`. The operator
requires `operatorVersion` to be valid semantic versioning, so the default
image has a parseable version tag.

The DGDR-level `spec.runtimeVersionOverride` supplies a default for generated
DGD components. After the profiler materializes the DGD and applies
`spec.overrides.dgd`, the operator copies the DGDR value only to components that
do not already have an explicit override. This behavior applies across profiler
versions. Profilers through Dynamo 1.3.0 may discard the field while parsing the
DGDR, but the operator reapplies the default from the stored DGDR.

Set `spec.runtimeVersionOverride` when an effective generated component runtime image
uses a non-semantic-version tag or digest, or when its tag does not identify the
intended Dynamo runtime version. The DGDR value also covers images replaced
through `spec.overrides.dgd` when that component does not set its own
`runtimeVersionOverride`. An explicit component-level value takes precedence.

While a DGDR has `autoApply: false`, you may set or change
`runtimeVersionOverride` during `Profiling` or `Ready`. After it reaches
`Ready`, you may enable `autoApply`, either separately or while changing the
override. The operator applies the current value while creating the new DGD.
These updates do not modify `status.profilingResults.selectedConfig` or the
`nvidia.com/generated-dgd-spec` annotation. Other spec updates remain
forbidden after profiling starts.

When the DGDR-level field is unset, each effective generated DGD component
follows the [component runtime version rules](dynamo-component-deployment.mdx#runtime-version-compatibility) independently. An overridden runtime image without a
parseable semantic-version tag requires `runtimeVersionOverride` on that
component.

Profilers through Dynamo 1.3.0 discard the embedded DGD override's `apiVersion`
and `kind`, then directly merge the remaining dictionary into a generated
`v1alpha1` DGD. Raw storage preserves the override fields but does not convert
between DGD schemas. Use a `v1alpha1`-shaped override under `spec.services`; a
`v1beta1` `spec.components` override is not translated into the generated
service.

<ParamField path="workload" type="WorkloadSpec">
  Expected workload characteristics for SLA-based profiling.
</ParamField>

<Indent>
  <ParamField path="isl" type="integer" default="4000">
    Input Sequence Length — expected average input tokens.
  </ParamField>
  <ParamField path="osl" type="integer" default="1000">
    Output Sequence Length — expected average output tokens.
  </ParamField>
  <ParamField path="concurrency" type="number">
    Optional target concurrency level. Mutually exclusive with `requestRate`. When neither field is set and the Planner is disabled, the profiler uses its default maximum-throughput selection.
  </ParamField>
  <ParamField path="requestRate" type="number">
    Optional target request rate in requests per second. Mutually exclusive with `concurrency`. When neither field is set and the Planner is disabled, the profiler uses its default maximum-throughput selection.
  </ParamField>
</Indent>

<ParamField path="sla" type="SLASpec">
  Service-level agreement targets that drive profiling optimization.
</ParamField>

<Indent>
  <ParamField path="ttft" type="number" default="2000">
    Time To First Token target, in milliseconds.
  </ParamField>
  <ParamField path="itl" type="number" default="30">
    Inter-Token Latency target, in milliseconds.
  </ParamField>
  <ParamField path="e2eLatency" type="number">
    End-to-end request latency target, in milliseconds. An alternative to specifying `ttft` + `itl`; cannot be combined with them.
  </ParamField>
  <ParamField path="optimizationType" type="OptimizationType">
    Optimization target for SLA profiling.

    <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>latency</Badge> <Badge intent="note" minimal>throughput</Badge></span>
  </ParamField>
</Indent>


<ParamField path="hardware" type="HardwareSpec">
  GPU hardware for profiling and deployment.
</ParamField>

<Indent>
  <ParamField path="gpuSku" type="GPUSKUType">
    GPU type to target (see [SKU format](#sku-format)). When omitted, auto-detected as the GPU type of the node with the most GPUs (ties broken by highest VRAM per GPU). In mixed-GPU clusters, set this to choose the GPU type; discovery and `totalGpus` are then restricted to matching nodes.
  </ParamField>
  <ParamField path="vramMb" type="number">
    VRAM per GPU in MiB. Auto-detected from cluster GPU nodes when omitted. An explicit value within 10% of the auto-selected shape's measured VRAM permits automatic GPU-budget discovery; for example, `vramMb: 81920` matches a measured 81079 MiB. This tolerance applies only to the requested value; aggregating discovered nodes still requires equal measured VRAM. If this value differs by more than 10% and `totalGpus` is omitted, automatic GPU-budget discovery fails and the DGDR moves to `phase: Failed` before a profiling Job is created; set `totalGpus` explicitly to use that override.
  </ParamField>
  <ParamField path="totalGpus" type="integer">
    GPU budget for profiling and deployment; the profiler uses it to determine parallelism and replica count. When omitted, computed by summing GPUs on nodes matching the auto-selected shape: GPU type, GPUs per node, and VRAM per GPU. The result is temporarily capped at 32 to limit the profiler search space. This reflects discovered GPUs, not currently free capacity. For example, same-type nodes with 8 and 4 GPUs represent 12 GPUs of inventory, while the auto-selected 8-GPU shape yields an automatic budget of 8. Set explicitly to override the derived budget, use a different `numGpusPerNode`, or use a `vramMb` value more than 10% from the auto-selected shape's measured VRAM; these shape overrides require an explicit `totalGpus`.
  </ParamField>
  <ParamField path="numGpusPerNode" type="integer">
    GPUs per node. When omitted, auto-detected as the highest GPU count on any discovered node of the selected GPU type. If this value differs from the auto-selected shape and `totalGpus` is omitted, automatic GPU-budget discovery fails and the DGDR moves to `phase: Failed` before a profiling Job is created; set `totalGpus` explicitly to use that override.
  </ParamField>
  <ParamField path="interconnect" type="string">
    Primary GPU-to-GPU interconnect within a node, for example `nvlink` or `pcie`. Capability metadata for profiling and planning only — it does not enable any interconnect. Best-effort discovery distinguishes `nvlink` from `pcie` when omitted. An over-optimistic value can lead the planner to overestimate intra-node bandwidth and pick overly aggressive parallelism.
  </ParamField>
  <ParamField path="rdma" type="boolean">
    Whether the cluster has RDMA-capable networking for Dynamo data movement. Capability metadata only — it does not install or configure RDMA. Best-effort discovery via node labels when omitted. A false positive can cause transports to assume RDMA is usable and fail to connect; a false negative falls back to non-RDMA transports.
  </ParamField>
</Indent>

<ParamField path="modelCache" type="ModelCacheSpec">
  Optional PVC configuration for pre-downloaded model weights. When set, weights are loaded from the PVC instead of downloading from HuggingFace.
</ParamField>

<Indent>
  <ParamField path="pvcName" type="string">
    Name of a `ReadWriteMany` PVC containing cached model weights. The PVC must exist in the same namespace as the DGDR.
  </ParamField>
  <ParamField path="pvcModelPath" type="string">
    Path to the model checkpoint directory within the PVC, for example `deepseek-r1` or `models/Llama-3.1-405B-FP8`.
  </ParamField>
  <ParamField path="pvcMountPath" type="string" default="/opt/model-cache">
    Mount path for the PVC inside the container.
  </ParamField>
</Indent>

<ParamField path="features" type="FeaturesSpec">
  Optional Dynamo platform features in the generated deployment.
</ParamField>

<Indent>
  <ParamField path="planner" type="runtime.RawExtension">
    A `PlannerConfig` object passed to the Planner service. The presence of this field (non-null) enables the planner in the generated DGD. DGDR passes it through without field-level validation; the Planner service validates it at startup. See [Planner](#planner) for the full field list.

    <a href="https://pkg.go.dev/k8s.io/apimachinery/pkg/runtime#RawExtension" target="_blank">runtime.RawExtension</a>
  </ParamField>
  <ParamField path="kvRouter" type="KVRouterSpec">
    Configures KV-cache-aware routing for the generated deployment. When enabled, DGDR sets
    `DYN_ROUTER_MODE=kv` on the generated Frontend.
  </ParamField>
  <Indent>
    <ParamField path="enabled" type="boolean">
      Enables KV-cache-aware routing.
    </ParamField>
  </Indent>
  <ParamField path="mocker" type="MockerSpec">
    Configures the simulated (mocker) backend for testing without GPUs.
  </ParamField>
  <Indent>
    <ParamField path="enabled" type="boolean">
      Deploy mocker workers instead of real inference workers.
    </ParamField>
  </Indent>
</Indent>

<Note>
  `spec.overrides.dgd` takes precedence over `features.kvRouter`. A DGD override can replace
  `DYN_ROUTER_MODE` on the Frontend container or provide an explicit `--router-mode` argument. The
  command-line flag takes precedence over the environment variable when both are present. See
  [Generated DGD overrides](#generated-dgd-overrides).
</Note>

### Overrides

<ParamField path="overrides" type="OverridesSpec">
  Customizes the profiling job and the generated DGD.
</ParamField>

<Indent>
  <ParamField path="profilingJob" type="batch/v1.JobSpec">
    Overrides merged into the controller-generated profiling Job spec (for example, tolerations or node selectors). Only customizes the profiling Job — not the deployed worker pods.

    <a href="https://pkg.go.dev/k8s.io/api/batch/v1#JobSpec" target="_blank">batch/v1.JobSpec</a>
  </ParamField>
  <ParamField path="dgd" type="runtime.RawExtension">
    A partial, versioned DGD merged into the generated deployment. Use `nvidia.com/v1beta1` for new overrides; `nvidia.com/v1alpha1` remains supported for compatibility. See [Generated DGD overrides](#generated-dgd-overrides).

    <a href="https://pkg.go.dev/k8s.io/apimachinery/pkg/runtime#RawExtension" target="_blank">runtime.RawExtension</a>
  </ParamField>
</Indent>

## Planner

`spec.features.planner` is a `PlannerConfig` object, passed through to the Planner service without field-level validation; the Planner validates it at startup. Setting it (non-null) enables the planner in the generated DGD. The same object is documented standalone at [Planner Configuration](../components/planner-configuration.mdx); its fields are reproduced here. Nested list-and-object types are expanded under [Additional Types](#additional-types). All fields are optional.

### Core settings

<ParamField path="mode" type="string" default="disagg">
  Planner operating mode, matching the deployment topology.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>disagg</Badge> <Badge intent="note" minimal>prefill</Badge> <Badge intent="note" minimal>decode</Badge> <Badge intent="note" minimal>agg</Badge></span>
</ParamField>

<ParamField path="backend" type="string" default="vllm">
  Inference backend the Planner scales.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>vllm</Badge> <Badge intent="note" minimal>sglang</Badge> <Badge intent="note" minimal>trtllm</Badge> <Badge intent="note" minimal>mocker</Badge></span>
</ParamField>

<ParamField path="environment" type="string" default="kubernetes">
  Runtime environment that determines how the Planner applies scaling actions.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>kubernetes</Badge> <Badge intent="note" minimal>virtual</Badge> <Badge intent="note" minimal>global-planner</Badge></span>
</ParamField>

<ParamField path="namespace" type="string" default="env DYN_NAMESPACE, else dynamo">
  Dynamo namespace of the deployment the Planner manages. Defaults from `DYN_NAMESPACE`, which the operator injects as `{k8s_namespace}-{dgd_name}`. Excluded from serialized output.
</ParamField>

<ParamField path="model_name" type="string" default="null">
  Optional model name override. Auto-detected from the deployment when unset.
</ParamField>

<ParamField path="global_planner_namespace" type="string" default="null">
  Namespace where the GlobalPlanner runs. Required when `environment` is `global-planner`.
</ParamField>

<ParamField path="log_dir" type="string" default="null">
  Optional directory for Planner log output.
</ParamField>

### Optimization target

<ParamField path="optimization_target" type="string" default="throughput">
  Scaling strategy. `throughput` and `latency` use static thresholds on queue depth and KV cache utilization — no SLA targets or profiling required. `load` uses user-defined prefill queue-token and decode KV-utilization thresholds. `sla` uses the AISimulate `RustForwardPassPerfModel.best_available(config)` performance model to target specific `ttft_ms` / `itl_ms` values. Under any target other than `sla`, the Planner forces load scaling on, throughput scaling off, and ignores `ttft_ms` / `itl_ms`.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>throughput</Badge> <Badge intent="note" minimal>latency</Badge> <Badge intent="note" minimal>load</Badge> <Badge intent="note" minimal>sla</Badge></span>
</ParamField>

<ParamField path="enable_throughput_scaling" type="boolean" default="true">
  Enable predictive, traffic-based scaling. Only honored when `optimization_target` is `sla`.
</ParamField>

<ParamField path="enable_load_scaling" type="boolean" default="false">
  Enable reactive, load-based scaling. Only honored when `optimization_target` is `sla`. At least one scaling mode must be enabled.
</ParamField>

<ParamField path="ttft_ms" type="number" default="500.0">
  Time To First Token SLA target, in milliseconds. Also accepts the alias `ttft`. Must be greater than 0. Used only under `optimization_target: sla`.
</ParamField>

<ParamField path="itl_ms" type="number" default="50.0">
  Inter-Token Latency SLA target, in milliseconds. Also accepts the alias `itl`. Used only under `optimization_target: sla`.
</ParamField>

### Performance model and pre-deployment sweeping

<ParamField path="pre_deployment_sweeping_mode" type="string" default="rapid">
  How to generate optional bootstrap performance data. `none` skips bootstrap data; `rapid` uses AIConfigurator to simulate engine performance (~30s); `thorough` measures on real GPUs (several hours).

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>none</Badge> <Badge intent="note" minimal>rapid</Badge> <Badge intent="note" minimal>thorough</Badge></span>
</ParamField>

<ParamField path="profile_results_dir" type="string" default="profiling_results">
  Directory holding profiler-generated performance data (npz or JSON), used to bootstrap or tune the performance model when the `get_perf_metrics` endpoint is unavailable.
</ParamField>

<ParamField path="ais_perf_model" type="object or list of objects" default="null">
  AISimulate perf model of the workers the Planner scales. The value is one perf model
  config, or a list of configs with one `worker_type` each (`prefill`, `decode`, or
  `aggregated`). Available since v1.8.

  ```yaml
  ais_perf_model:
    - worker_type: prefill
      model: Qwen/Qwen3-32B
      system: h200_sxm
      backend: vllm
      tp: 2
    - worker_type: decode
      model: Qwen/Qwen3-32B
      system: h200_sxm
      backend: vllm
      tp: 2
  ```

  A config holds AISimulate `ForwardPassPerfModelConfig` keys, or `from` to take them
  from a template file, a dataset, or a state snapshot. See
  [Unified perf-model input](https://github.com/ai-dynamo/aisimulate/blob/main/docs/perf-model/configuration.md#unified-perf-model-input)
  in the AISimulate documentation. One config without `worker_type` covers every worker
  type. A string is an error; a file path is not read here.

  The profiler job checks a config without `from` that the Planner mode uses in full
  when it reads the request. A directory in `systems_paths` or a state snapshot that such
  a config names must therefore exist in the profiler job; a missing one is an error, for
  example
  `ais_perf_model entry for decode: forward-pass systems path is not a directory: /data/systems`.
  When a path exists only in the Planner pod, write those keys in a template file and
  name it with `from`.

  With `optimization_target: sla`, the profiler writes the field when it is unset and
  compares a value you write with the deployment it selects. With any other
  `optimization_target`, it does neither: an unset field stays unset, and a value you
  write is passed on as written.

  When the field is unset, the profiler writes a list with one config per worker type of
  the Planner mode into the generated Planner config. Each generated config holds
  `model`, `system`, `backend`, `backend_version`, `worker_type`, `tp`, and
  `attention_dp`, plus `pp` when it is not 1, `moe_tp_size` and `moe_ep_size` for an
  MoE deployment, and `cp_size` when it is above 1. The profiler writes the list only
  for a vLLM, SGLang, or TensorRT-LLM backend for which AISimulate has performance data
  on the selected system. Otherwise the field stays unset and the Planner uses FPM
  regression.

  A value you write is kept as written. The profiler compares `model`, `system`,
  `backend`, `worker_type`, `tp`, `pp`, `attention_dp`, `moe_tp_size`, `moe_ep_size`,
  and `cp_size` of each config with the deployment it selects. A key that a config
  without `from` leaves out counts with its default, so no `tp` means `tp: 1`. A
  difference is an error, for example
  `ais_perf_model entry for decode: tp=4 conflicts with selected deployment tp=2`.

  For a config with `from`, the profiler compares only the keys the config writes itself.
  It does not read the file, dataset, or state snapshot that `from` names, so the fields
  that come from there are not compared, and the Planner does not compare them with the
  deployment either. The profiler logs one warning that names these fields for each
  worker type, for example
  `ais_perf_model: the profiler does not read the source a config takes keys from, so it did not compare these fields with the selected deployment: decode: model, system, backend, tp, pp, attention_dp, moe_tp_size, moe_ep_size and cp_size. The Planner takes them from the source without a comparison.`
  Make sure that the source describes the selected deployment.

  Constructs each model through
  `aisim_core.sdk.RustForwardPassPerfModel.best_available(config)` without an
  interpolation sweep. The retired `aic_perf_model` and `hf_id` / pick shape
  are rejected.

  The `roles` and `dataset_profiles` keys are the deprecated form of the value. They
  still work and print one warning, for example
  `ais_perf_model.roles is deprecated and will be removed in v1.9; use ais_perf_model with one perf model config or a list of configs (one per worker_type).`
  `roles` and `dataset_profiles` can be written together when they name different worker
  types. Either of them next to any other key is an error.
</ParamField>

<Indent>
  <ParamField path="model / system / backend" type="string">
    Keys of a config. Model identifier, AISimulate system identifier, and inference backend
    (`vllm`, `sglang`, or `trtllm`). A config without `from` must write all three.
    Optional `backend_version`, `tp`, `pp`,
    `attention_dp`, MoE axes, quantization, KV block size, and speculation fields
    use the upstream schema. Published worker capabilities must agree with the
    configured identity.
  </ParamField>
  <ParamField path="estimation_mode" type="string" default="auto">
    Key of a config. `auto` searches `op_level`, `fpm_interpolation`, then `fpm_regression`.
    Explicit modes select the named estimator.
  </ParamField>
  <ParamField path="fallback_policy" type="string" default="deny">
    Key of a config. `deny` rejects failure of an explicitly selected mode. `allow` tries the other modes in
    `op_level`, `fpm_interpolation`, `fpm_regression` priority order; `regression` permits a regression fallback.
    Auto selection searches the full priority order even with `deny`.
  </ParamField>
  <ParamField path="systems_paths" type="list[string]" default="[]">
    Key of a config. Ordered performance-data roots. The SDK resolves its packaged root when unset.
    `database_mode` and `transfer_policy` are also passed through unchanged.
  </ParamField>
  <ParamField path="estimator_config" type="object" default="{}">
    Key of a config. Complete upstream estimator controls, including independent regression and
    correction sampling, fit settings, feature weights, and correction bounds.
    Explicit settings override Planner sampling defaults. A legacy total bucket
    count of 16 maps to `bins_per_axis: [4, 4]`. Unknown fields are rejected by
    AISimulate. See the [AISimulate core API](https://github.com/ai-dynamo/aisimulate/blob/main/docs/core-api.md).
  </ParamField>
  <ParamField path="roles" type="object" deprecated={true}>
    **Deprecated.** Use a list of configs. Removed in v1.9.

    Maps deployment roles to complete upstream `ForwardPassPerfModelConfig` objects.
    Supply `prefill` and `decode` for `disagg`, the matching single role for `prefill`
    or `decode`, and `aggregated` for `agg`. Each key must match `worker_type`.
    A role takes the config keys above.
  </ParamField>
  <ParamField path="dataset_profiles" type="object" deprecated={true}>
    **Deprecated.** Use `from: {dataset: {root, manifest}}` in a config. Removed in v1.9.

    Maps a role to an execution-profile manifest in a local AISimulate dataset. See
    [Planner configuration](../components/planner-configuration.mdx#local-execution-profile-datasets).
  </ParamField>
</Indent>

<ParamField path="aic_interpolation" type="AICInterpolationSpec" default="null">
  AIConfigurator interpolation spec. Populated by the profiler in rapid mode and written onto the Planner ConfigMap; you do not normally set this by hand. When present, the Planner runs the AIC sweep in-process at bootstrap to seed the performance model. See [AICInterpolationSpec](#aicinterpolationspec).
</ParamField>

### GPU budget

<ParamField path="max_gpu_budget" type="integer" default="8">
  Maximum total GPUs the Planner may allocate across worker types.
</ParamField>

<ParamField path="min_gpu_budget" type="integer" default="-1">
  Per-DGD GPU floor enforced by the local Planner. `-1` disables it. When set with `max_gpu_budget` such that `min == max`, the Planner pins the per-DGD total and only redistributes replicas between prefill and decode.
</ParamField>

<ParamField path="min_endpoint" type="integer" default="1">
  Minimum engine endpoints for aggregated deployments. In disaggregated deployments, this value applies to both prefill and decode unless a role-specific value is set. In prefill-only or decode-only deployments, it supplies the active role when the corresponding role-specific value is unset. Must be nonnegative; use `0` for scale-to-zero compatibility.
</ParamField>

<ParamField path="prefill_min_endpoint" type="integer | null" default="null">
  Minimum prefill endpoints in disaggregated and prefill-only modes. When set, replaces the prefill value supplied by `min_endpoint`. Must be at least `1`.
</ParamField>

<ParamField path="decode_min_endpoint" type="integer | null" default="null">
  Minimum decode endpoints in disaggregated and decode-only modes. When set, replaces the decode value supplied by `min_endpoint`. Aggregated deployments use `min_endpoint`. Must be at least `1`.
</ParamField>

<ParamField path="decode_engine_num_gpu" type="integer" default="null">
  GPUs per decode engine replica. Auto-detected from the deployment when unset.
</ParamField>

<ParamField path="prefill_engine_num_gpu" type="integer" default="null">
  GPUs per prefill engine replica. Auto-detected from the deployment when unset.
</ParamField>

### Throughput-based scaling

<ParamField path="throughput_adjustment_interval_seconds" type="integer" default="180">
  Seconds between throughput-based scaling decisions. Also accepts the alias `throughput_adjustment_interval`.
</ParamField>

<ParamField path="max_throughput_scaling_replicas" type="integer" default="8">
  Maximum replica-count change per component from one throughput observation. The Planner caps and stores the throughput lower bound, so load-scaling ticks cannot repeatedly apply the same uncapped prediction. GPU and power budgets can reduce the change further. At the nominal minimum GPU budget, scale-down-only requests hold. At a full GPU budget, two scale-up requests hold; an opposing prefill/decode proposal applies only the largest atomic pair that fits the budget. Endpoint and out-of-band budget recovery take precedence over this limit. Must be greater than `0`.
</ParamField>

<ParamField path="throughput_metrics_source" type="string" default="frontend">
  Prometheus traffic source. `frontend` reads `dynamo_frontend_*` metrics from the public Frontend; `router` reads `dynamo_component_router_*` from a LocalRouter (use for a pool-local Planner in GlobalPlanner deployments).

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>frontend</Badge> <Badge intent="note" minimal>router</Badge></span>
</ParamField>

The next three fields change how the throughput loop sizes a pool and how its result combines with load-based scaling. Each default is the off setting: a config that sets none of them scales exactly as a Planner without these fields. The Planner reads them at startup: the runtime configuration API rejects them and retune does not search them. For the symptom each one addresses, see [When to tune the scaling knobs](../../kubernetes/auto-deployment/dynamo-planner.mdx#when-to-tune-the-scaling-knobs). For the rules, see [Throughput-Based Scaling](../../developer-guide/knowledge-base/modular-components/planner/planner-design.md#throughput-based-scaling) in the Planner design.

<ParamField path="throughput_target_utilization" type="number" default="1.0">
  Share of the modeled per-replica capacity that throughput sizing plans to use: replicas = `ceil(demand / (throughput_target_utilization × per-replica capacity))`, at least the endpoint floor. The capacity is the request rate that the performance model estimates one replica sustains under the SLA targets. `1.0` sizes at that rate. A value below `1.0` adds headroom. A value above `1.0` plans fewer replicas than the model asks for, for a model that underestimates the capacity. Must be greater than `0` and at most `2`.
</ParamField>

<ParamField path="throughput_require_eligible_capacity" type="boolean" default="false">
  What throughput sizing does with a capacity estimate that misses the SLA (no eligible operating point, or a modeled TTFT or ITL above the target). With `false`, the Planner logs a warning and sizes the pool from the estimate. With `true`, the Planner does not size the pool on that throughput tick, and the decision reason is `capacity_misses_sla`.

  While the estimate misses the SLA, the pool has no throughput lower bound. With load-based scaling enabled, the bound is the endpoint floor (at least `1`), so load-based scaling may scale the pool down. With throughput scaling alone, the pool keeps its current replica count. The other pool of a disaggregated deployment is still sized. An estimate at the SLA boundary can flip between throughput ticks.
</ParamField>

<ParamField path="throughput_mode" type="string" default="floor">
  How the throughput loop acts next to load-based scaling when both are enabled.

  - `floor`: the replica count sized at a throughput tick is a lower bound that load-based scaling never goes below.
  - `feedforward`: load-based scaling keeps the replica level, and the sized count only sizes changes. It raises a pool on a load tick where the latency check scales that pool up, or after a throughput tick whose demand rose by at least one replica's share over the mean of the earlier ticks in the last 300 seconds or five throughput intervals, whichever is longer. It is also a scale-down target: on a load tick where every engine of the deployment reports idle, a pool above the target steps down to it, by at most `max_throughput_scaling_replicas`. A sizing is used for at most two throughput intervals. In `disagg` mode the decode pool takes part only while the mean output length times `itl_ms` fits in one throughput interval.

  `feedforward` requires `optimization_target: sla`, `mode` `disagg` or `agg`, `enable_throughput_scaling: true`, and `enable_load_scaling: true`. For the full rules, see [Feedforward Mode](../../developer-guide/knowledge-base/modular-components/planner/planner-design.md#feedforward-mode).

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>floor</Badge> <Badge intent="note" minimal>feedforward</Badge></span>
</ParamField>

### Load-based scaling

<ParamField path="load_adjustment_interval_seconds" type="integer" default="5">
  Seconds between FPM tuning updates and load-based scaling decisions. Even when only throughput scaling is enabled, live FPM observations feed the performance model at this interval. Also accepts the alias `load_adjustment_interval`. Must be greater than 0 and, when both scaling modes are on, shorter than `throughput_adjustment_interval_seconds`.
</ParamField>

<ParamField path="max_num_fpm_samples" type="integer" default="64">
  Maximum retained ForwardPassMetrics observations for online tuning and regression fallback.
</ParamField>

<ParamField path="fpm_sample_bucket_size" type="integer" default="16">
  Number of buckets for observation retirement. Must be a perfect square.
</ParamField>

<ParamField path="load_scaling_down_sensitivity" type="integer" default="80">
  Scale-down sensitivity from 0 to 100 for SLA-mode load scaling (100 = most aggressive). It sets how much
  latency headroom the performance model must predict before load-based scaling removes a replica; 0 blocks
  these model-based scale-downs. It does not apply when every fresh FPM observation for a pool is idle: the
  Planner then removes one replica per decision, down to the larger of 1 and the endpoint floor. Set
  `min_endpoint` (or the per-component floors) to keep idle capacity. Ignored unless `optimization_target`
  is `sla`.
</ParamField>

<ParamField path="load_min_observations" type="integer" default="5">
  Minimum observations before load-based scaling decisions begin (cold-start threshold).
</ParamField>

The next four fields gate the decisions of load-based scaling, and the fifth selects the aggregated ITL estimate. Each default is the off setting: a config that sets none of them scales exactly as a Planner without these fields. Each gate works on its own, with no enabling switch. A scale-down request passes the in-flight veto, the spacing, and the hold, in that order; the pool's cooldown then applies to any change that is left. A request that gives up replicas that are still starting meets the gates like a scale-down. A held tick reports the gate's decision reason; with `global_planner_managed_allocation`, the Planner publishes it as a hold at the current replica count unless a replica of the deployment is still starting. The Planner reads the five fields at startup: the runtime configuration API rejects them and retune does not search them. For the symptom each field addresses, see [When to tune the scaling knobs](../../kubernetes/auto-deployment/dynamo-planner.mdx#when-to-tune-the-scaling-knobs). For the rules, see [Scale-Down Gates and Cooldown](../../developer-guide/knowledge-base/modular-components/planner/planner-design.md#scale-down-gates-and-cooldown) in the Planner design.

<ParamField path="load_scale_down_min_completion_ratio" type="number" default="null">
  In-flight veto. Blocks load-based scale-downs while in-flight work is growing: over the request-flow window, at least 20 requests arrived and the completed requests are fewer than this fraction of the arrivals. The window is the last 60 seconds, or one reporting interval of the request flow when that is longer. Blocked ticks report the decision reason `scale_down_refused_inflight_growing`. Under `optimization_target: sla`, a pool whose engines are all idle is exempt.

  A live Planner receives the request flow (arrivals, completions, and mean request duration) with the Prometheus traffic pull of throughput ticks only; that pull issues one more query, for the completed requests, when this field or `load_scale_down_spacing_request_factor` is set. When `enable_throughput_scaling` is `false`, this field and `load_scale_down_spacing_request_factor` have no effect, and the Planner logs one warning once it has run without a flow for 300 seconds or two throughput intervals, whichever is longer. With `throughput_metrics_source: router`, the request duration is the mean of `dynamo_component_request_duration_seconds` in the Planner's namespace; while that series has no data, the spacing does not apply. `null` disables the veto. Must be greater than `0` and at most `1`.
</ParamField>

<ParamField path="load_scale_down_spacing_request_factor" type="number" default="0.0">
  Minimum time between two load-based scale-downs of the same pool, as a multiple of the observed mean request duration, capped at 600 seconds. Blocked ticks report `scale_down_spacing`. Under `optimization_target: sla`, a pool whose engines are all idle is exempt. The field needs the request flow described under `load_scale_down_min_completion_ratio`; no spacing applies until a request duration is known. `0` disables the spacing. Must be finite and `0` or greater.
</ParamField>

<ParamField path="load_scale_down_hold_share_ticks" type="number" default="0.0">
  Number of consecutive load ticks that must request a scale-down of a pool before it is applied, scaled by fleet size: `floor(load_scale_down_hold_share_ticks × G / g)`, where `G` is the GPU count of the ready fleet and `g` the GPU count of one replica of the pool. A result of `0` or `1` adds no delay, so a small fleet is not held. Waiting ticks report `scale_down_pending_consecutive`. Under `optimization_target: sla`, a pool whose engines are all idle is exempt. `0` disables the hold. Must be `0` or greater and at most `100`.
</ParamField>

<ParamField path="load_scale_cooldown_seconds" type="number" default="0.0">
  Seconds after a load-based scaling change of a pool during which load-based scaling makes no further change to that pool, scale-ups and idle scale-downs included. Each pool of a disaggregated deployment has its own cooldown: a change of one pool does not hold the other. Held ticks report `scale_cooldown`. A raise to an endpoint floor or to the throughput lower bound is not held, and restarts the cooldown; an aggregated deployment under an `optimization_target` other than `sla` applies its endpoint floor only together with a load decision, so there a held tick delays the raise. When the environment applies none of a change, the cooldown that the change started is cancelled. `0` disables the cooldown. Must be finite and `0` or greater.
</ParamField>

<ParamField path="load_agg_itl_estimate" type="string" default="worst_case">
  Aggregated ITL estimate that SLA-mode load scaling compares with `itl_ms`. `worst_case` is the duration of a forward pass that carries a typical prefill. `expected` estimates the mean inter-token latency of a request as `1 / ((1 - s) / T_decode_only + s / T_mixed)`. `T_decode_only` and `T_mixed` are the estimated durations of a decode pass without and with prefill work, and `s` is the share of the decode passes sampled on recent load ticks, one last completed pass per engine and tick, that carried prefill. On average the estimate is at or below the mean inter-token latency. It gets closer as runs of passes with prefill get longer, for example when prompts are prefilled over several passes. When each pass with prefill is followed by a pass without, it is lower, so the Planner scales down sooner than the measured ITL justifies. It falls back to `worst_case` until a decode pass is sampled. Ignored unless `mode` is `agg` and `optimization_target` is `sla`.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>worst_case</Badge> <Badge intent="note" minimal>expected</Badge></span>
</ParamField>

<ParamField path="prefill_scale_up_queue_tokens" type="integer" default="null">
  Prefill queue-token count that triggers scale-up. Required (with the scale-down field) when `optimization_target` is `load` and `mode` includes prefill. Must be greater than 0 and greater than `prefill_scale_down_queue_tokens`.
</ParamField>

<ParamField path="prefill_scale_down_queue_tokens" type="integer" default="null">
  Prefill queue-token count that allows scale-down. Required alongside `prefill_scale_up_queue_tokens`.
</ParamField>

<ParamField path="decode_scale_up_kv_rate" type="number" default="null">
  Decode KV-utilization percentage (0–100) that triggers scale-up. Required (with the scale-down field) when `optimization_target` is `load` and `mode` includes decode. Must be greater than `decode_scale_down_kv_rate`.
</ParamField>

<ParamField path="decode_scale_down_kv_rate" type="number" default="null">
  Decode KV-utilization percentage (0–100) that allows scale-down. Required alongside `decode_scale_up_kv_rate`.
</ParamField>

<ParamField path="speculative_nextn" type="integer" default="0">
  Manual fallback speculative-decoding depth. A worker's published `runtime_config.runtime_data.spec_decode.nextn` takes precedence when present. Must be 0 or greater.
</ParamField>

### Load prediction

<ParamField path="load_predictor" type="string" default="arima">
  Prediction method for request count, ISL, and OSL.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>constant</Badge> <Badge intent="note" minimal>arima</Badge> <Badge intent="note" minimal>kalman</Badge> <Badge intent="note" minimal>prophet</Badge></span>
</ParamField>

<ParamField path="load_predictor_log1p" type="boolean" default="false">
  Apply a log1p transform to predicted request count, ISL, and OSL.
</ParamField>

<ParamField path="prophet_window_size" type="integer" default="50">
  Window size (seconds) for the Prophet predictor.
</ParamField>

<ParamField path="load_predictor_warmup_trace" type="string" default="null">
  Path to a warmup trace file for bootstrapping predictions.
</ParamField>

<ParamField path="kalman_q_level" type="number" default="1.0">
  Kalman process noise for the level component.
</ParamField>

<ParamField path="kalman_q_trend" type="number" default="0.1">
  Kalman process noise for the trend component.
</ParamField>

<ParamField path="kalman_r" type="number" default="10.0">
  Kalman measurement noise.
</ParamField>

<ParamField path="kalman_min_points" type="integer" default="5">
  Minimum data points before Kalman predictions activate.
</ParamField>

### Prometheus metrics

These fields default from environment variables and are excluded from serialized output.

<ParamField path="metric_pulling_prometheus_endpoint" type="string" default="env PROMETHEUS_ENDPOINT">
  Prometheus endpoint the Planner queries for traffic metrics. Defaults to `PROMETHEUS_ENDPOINT`, else the in-cluster `kube-prometheus` service URL.
</ParamField>

<ParamField path="metric_pulling_prometheus_token" type="string" default="env PROMETHEUS_TOKEN">
  Optional bearer token sent as `Authorization: Bearer <token>` on every PromQL request. Read once at startup.
</ParamField>

<ParamField path="metric_pulling_prometheus_token_file" type="string" default="env PROMETHEUS_TOKEN_FILE">
  Path to a file containing a bearer token, re-read before every request so rotated tokens are picked up without a restart.
</ParamField>

<ParamField path="metric_pulling_prometheus_ssl_verify" type="boolean" default="false">
  Verify the upstream Prometheus TLS certificate. Defaults from `PROMETHEUS_SSL_VERIFY` (`1`/`true`/`yes` enable it). Pair with a CA bundle for a private CA.
</ParamField>

<ParamField path="metric_pulling_prometheus_extra_query_params" type="object" default="env PROMETHEUS_EXTRA_QUERY_PARAMS">
  Fixed key/value pairs appended as URL query parameters on every PromQL request. Set `PROMETHEUS_EXTRA_QUERY_PARAMS` as a URL query string, for example `namespace=my-ns&tenant=foo`.
</ParamField>

<ParamField path="metric_pulling_prometheus_ca_bundle" type="string" default="env PROMETHEUS_CA_BUNDLE">
  Path to a CA bundle for verifying the upstream Prometheus TLS certificate. When set, the bundle is used for verification regardless of `metric_pulling_prometheus_ssl_verify`. Must point to an existing file.
</ParamField>

<ParamField path="metric_pulling_prometheus_request_timeout_seconds" type="number" default="10.0">
  Connection and read inactivity timeout in seconds for each Prometheus API request. Defaults from `DYN_PLANNER_PROMETHEUS_REQUEST_TIMEOUT_SECONDS` and must be greater than `0`. This is not a total wall-clock deadline: a response that continues delivering data can run longer. The Planner does not retry failed requests within the same collection cycle.
</ParamField>

<ParamField path="metric_reporting_prometheus_port" type="integer" default="0">
  Port on which the Planner exposes its own `dynamo_planner_*` metrics. Defaults from `PLANNER_PROMETHEUS_PORT`. `0` disables.
</ParamField>

### Advisory and diagnostics

<ParamField path="advisory" type="boolean" default="false">
  Suggestion-only mode. The Planner computes, logs, exports, and reports recommended replica counts without executing scaling actions or changing the deployment. Use it to evaluate a new configuration or validate SLA targets against production traffic. A planner-in-the-loop replay of the same configuration also keeps the simulated deployment fixed.
</ParamField>

<ParamField path="report_interval_hours" type="number" default="24.0">
  Generate an HTML diagnostics report every N hours (simulated time). Set to `null` to disable. Must be a positive finite number or `null`.
</ParamField>

<ParamField path="report_output_dir" type="string" default="./planner_reports">
  Directory for HTML diagnostics reports.
</ParamField>

<ParamField path="report_filename" type="string" default="null">
  Fixed report filename written under `report_output_dir`. When unset, a timestamped name is used.
</ParamField>

<ParamField path="report_write_gzip_log" type="boolean" default="true">
  Write a compressed JSONL diagnostics log (`.log.jsonl.gz`) next to each HTML report.
</ParamField>

<ParamField path="live_dashboard_port" type="integer" default="8080">
  Port for the live diagnostics dashboard HTTP server. `0` disables. When enabled, visit `http://host:port/` for a real-time Plotly report.
</ParamField>

<ParamField path="control_api_port" type="integer" default="9086">
  Port for the loopback-only runtime minimum-endpoint API. `0` disables the API. The operator does not expose this port through a Kubernetes Service.
</ParamField>

### Scheduling and plugin pipeline

<ParamField path="scheduling" type="SchedulingConfig">
  Plugin-pipeline scheduling. Rejects unknown fields.
</ParamField>

<Indent>
  <ParamField path="scale_interval_seconds" type="number" default="gcd of enabled builtin intervals">
    Base pipeline cadence. The pipeline wakes once per interval; each plugin's `execution_interval_seconds` decides whether it fires. When unset, computed as the gcd of `load_adjustment_interval_seconds` and, when throughput scaling is enabled, `throughput_adjustment_interval_seconds`. Must be greater than 0 and evenly divide both adjustment intervals.
  </ParamField>
  <ParamField path="tick_max_duration_seconds" type="number" default="30.0">
    Outer deadline wrapping the full 4-stage pipeline. Exceeding it aborts the tick; the next tick runs from a clean state. Must be greater than 0.
  </ParamField>
  <ParamField path="external_plugins" type="[]ExternalPluginEntry" default="[]">
    Static external-plugin registrations applied at startup. Per-entry failures are logged but do not crash the Planner. See [ExternalPluginEntry](#externalpluginentry).
  </ParamField>
  <ParamField path="gateway" type="GatewayConfig">
    gRPC registration gateway for self-registering plugins. Disabled by default.
  </ParamField>
  <Indent>
    <ParamField path="enabled" type="boolean" default="false">
      Open the gRPC gateway at `listen`. Not needed for static `external_plugins`.
    </ParamField>
    <ParamField path="listen" type="string" default="unix:///var/run/dynamo/planner/registry.sock">
      Bind address. A `unix:` socket path for in-Pod registration, or `host:port` for TCP.
    </ParamField>
    <ParamField path="allow_insecure" type="boolean" default="false">
      Permit binding a plaintext (no-TLS) gateway on a TCP listen. Fails closed by default because the gateway receives plugins' shared-secret tokens. `unix:` listens are always allowed.
    </ParamField>
  </Indent>
</Indent>

<ParamField path="plugin_registration" type="PluginRegistrationConfig">
  Plugin registry configuration — auth, transport, heartbeat, and in-process plugins. Rejects unknown fields.
</ParamField>

<Indent>
  <ParamField path="auth" type="AuthConfig">
    Registry authentication. In the Planner process, an empty `trusted_sources` activates a legacy compatibility fallback to unauthenticated access and logs a warning. This fallback is **DEV ONLY**; do not rely on it as an intentional configuration. Select `allow_unauthenticated` explicitly for development. Production deployments must configure `static_secret`.
  </ParamField>
  <Indent>
    <ParamField path="trusted_sources" type="[]string" default="[]">
      Accepted auth sources. Use `['allow_unauthenticated']` for development, or `['static_secret']` with `static_secrets` for production.

      <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>static_secret</Badge> <Badge intent="note" minimal>allow_unauthenticated</Badge></span>
    </ParamField>
    <ParamField path="static_secrets" type="object" default="{}">
      Map of `secret_value` to `subject_label`. Populate from a mounted Kubernetes Secret rather than hard-coding in the ConfigMap.
    </ParamField>
  </Indent>
  <ParamField path="transport" type="TransportConfig">
    Outbound gRPC transport settings for calling plugins.
  </ParamField>
  <Indent>
    <ParamField path="allow_insecure_grpc" type="boolean" default="false">
      Allow plaintext `grpc://` plugin endpoints. Required to use any `grpc://` endpoint; mTLS support is not yet shipped.
    </ParamField>
    <ParamField path="request_timeout_seconds" type="number" default="5.0">
      Per-RPC timeout applied to every plugin call. Must be greater than 0.
    </ParamField>
    <ParamField path="keepalive_time_ms" type="integer" default="30000">
      gRPC keepalive time, in milliseconds.
    </ParamField>
    <ParamField path="max_message_size_bytes" type="integer" default="10485760">
      Maximum gRPC message size (10 MB).
    </ParamField>
  </Indent>
  <ParamField path="protocol_version_min" type="string" default="1.0">
    Minimum accepted plugin protocol version.
  </ParamField>
  <ParamField path="protocol_version_max" type="string" default="1.0">
    Maximum accepted plugin protocol version.
  </ParamField>
  <ParamField path="heartbeat_timeout_seconds" type="number" default="15.0">
    Reserved liveness setting. Heartbeats update registry timestamps, but no monitor currently applies this timeout or evicts plugins automatically.
  </ParamField>
  <ParamField path="heartbeat_missed_threshold" type="integer" default="2">
    Reserved liveness setting. Automatic missed-heartbeat eviction is not currently wired.
  </ParamField>
  <ParamField path="in_process_plugins" type="[]InProcessPluginSpec" default="[]">
    In-process plugins loaded from Python modules at startup. See [InProcessPluginSpec](#inprocesspluginspec).
  </ParamField>
  <ParamField path="admin" type="AdminAuthConfig">
    Admin (ListPlugins) RBAC config. Parsed but currently inert — the gateway default-denies `ListPlugins` regardless of `mode`.
  </ParamField>
  <Indent>
    <ParamField path="mode" type="string" default="allow_all">
      <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>allow_all</Badge> <Badge intent="note" minimal>k8s_rbac</Badge></span>
    </ParamField>
  </Indent>
</Indent>

<Note>
  `spec.overrides.dgd` is not required to enable the Planner. Use `spec.features.planner` for Planner enablement and configuration; use `spec.overrides.dgd` to customize profiler-generated benchmark deployments and the final DGD. For the deployment workflow, scaling-mode concepts, and cross-field validation rules, see the [Planner Configuration reference](../components/planner-configuration.mdx) and [Planner Guide](../../developer-guide/knowledge-base/modular-components/planner/planner-guide.md).
</Note>

## Generated DGD overrides

`spec.overrides.dgd` is a partial, versioned DGD. It does not define or extend
the profiler's candidate topology. Thorough profiling merges the override into
each generated benchmark candidate before measurement and into the
interpolation deployment. Every search strategy merges it into the final
generated DGD. Use `apiVersion: nvidia.com/v1beta1` and
`kind: DynamoGraphDeployment` for new overrides. Components, pod-template
containers, and container environment variables merge by `name`; atomic lists
such as graph-level `spec.env` and container `args` replace their generated
values.

To permit custom model repository code without depending on the selected topology, set
`spec.overrides.trustRemoteCode: true`. The profiler applies `--trust-remote-code` to every generated
vLLM or SGLang worker after the component topology is known. Enable this setting only for model
repositories you trust.

### Generated component names

An entry in `spec.overrides.dgd.spec.components` must use the exact, case-sensitive
component name from the generated DGD. These are DGD component names, not Kubernetes
Service resource names. The current profiler templates generate these components:

| Backend | Aggregated | Disaggregated |
|---|---|---|
| vLLM | `Frontend`, `worker` | `Frontend`, `decode`, `prefill` |
| SGLang | `Frontend`, `decode` | `Frontend`, `decode`, `prefill` |
| TensorRT-LLM | `Frontend`, `TRTLLMWorker` | `Frontend`, `decode`, `prefill` |

Setting `spec.features.mocker.enabled: true` replaces the inference workers with `decode` and
`prefill` mocker components. Setting `spec.features.planner` adds a `Planner` component.

Add overrides before profiling starts. The DGDR spec becomes immutable during profiling, so you
cannot inspect `selectedConfig` and then add overrides to the same resource. To inspect the names
generated by a specific Dynamo release, follow the
[discovery workflow](../../kubernetes/auto-deployment/auto-deploy-with-dgdr.md#optional-customize-the-generated-dgd),
then recreate the DGDR with the required overrides.

For example, set an environment variable on one generated component:

```yaml
apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeploymentRequest
metadata:
  name: qwen3-sglang
spec:
  model: Qwen/Qwen3-30B-A3B
  backend: sglang
  overrides:
    dgd:
      apiVersion: nvidia.com/v1beta1
      kind: DynamoGraphDeployment
      spec:
        components:
        - name: decode
          podTemplate:
            spec:
              containers:
              - name: main
                env:
                - name: TRITON_PTXAS_PATH
                  value: /usr/local/cuda/bin/ptxas
```

Overrides can modify only components present in the generated DGD. An unresolved `spec.components` or
`spec.services` name causes DGD materialization to fail. A recognized deprecated name may be
translated to the corresponding component in the selected topology with a warning. An override
cannot add deployment topology. Labels and annotations merge, `metadata.name` selects the final DGD
name, and other identity metadata is ignored. `status`, null values for typed fields, and field
deletion are not supported.

To add flags to a container already present in the generated DGD, set `$patch.args` to `append` on
that named container:

```yaml
spec:
  overrides:
    dgd:
      apiVersion: nvidia.com/v1beta1
      kind: DynamoGraphDeployment
      spec:
        components:
        - name: Frontend
          podTemplate:
            spec:
              containers:
              - name: main
                $patch:
                  args: append
                args:
                - --router-mode
                - kv
```

The only supported modifier is `args: append`, and its `args` list must contain at least one
non-empty string. The target container and its `args` list must already be present in the generated
blueprint. The profiler blueprints define the complete default CLI for `Frontend/main`, so the
example preserves `python3 -m dynamo.frontend` and appends the KV router flags. The override helper
combines the argument lists and removes `$patch` before returning the final DGD. Without `$patch`,
specifying `args` retains the standard replacement behavior and requires the complete desired list.

<Note>
  Existing `nvidia.com/v1alpha1` overrides remain supported. They use the older `spec.services`
  shape, merge services by name, and append `extraPodSpec.mainContainer.args` to generated worker
  arguments. In `v1beta1`, container `args` is atomic and replaces the generated list. Use
  `v1beta1` for new overrides and provide the complete desired argument list when overriding
  `args`.
</Note>

<Note>
  `overrides.profilingJob` customizes only the profiling Job. Use `overrides.dgd` for settings that
  must appear on deployed components.
</Note>

For worked examples, see [DGDR Templates](../../recipes/kubernetes-templates/dgdr.mdx). For router configuration and EPP
topologies, see the [Router Guide](../../developer-guide/knowledge-base/modular-components/router/router-guide.md) and
[Gateway API Inference Extension](../../kubernetes/kv-aware-routing/gateway-api.mdx).

## SKU format

`hardware.gpuSku` uses lowercase underscore format (`h100_sxm`, not `H100-SXM5-80GB`). When
`gpuSku` is omitted, the operator normalizes the discovered GPU product name (for example,
`NVIDIA B300 SXM6 AC`) to the matching value (`b300_sxm`). The observed Vera Rubin product name
`NVIDIA VR NVL72 ES` and its GPU Feature Discovery form `NVIDIA-VR-NVL72-ES` map to the canonical
AISimulate identifier `vr_nvl72`. GB200 discovery uses the canonical AISimulate identifier `gb200`:

```yaml
spec:
  hardware:
    gpuSku: gb200
```

<span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>vr_nvl72</Badge> <Badge intent="note" minimal>gb200</Badge> <Badge intent="note" minimal>gb200_sxm</Badge> <Badge intent="note" minimal>gb10</Badge> <Badge intent="note" minimal>b300_sxm</Badge> <Badge intent="note" minimal>b200_sxm</Badge> <Badge intent="note" minimal>h200_sxm</Badge> <Badge intent="note" minimal>h100_sxm</Badge> <Badge intent="note" minimal>h100_pcie</Badge> <Badge intent="note" minimal>a100_sxm</Badge> <Badge intent="note" minimal>a100_pcie</Badge> <Badge intent="note" minimal>a30</Badge> <Badge intent="note" minimal>l40s</Badge> <Badge intent="note" minimal>l40</Badge> <Badge intent="note" minimal>l4</Badge> <Badge intent="note" minimal>v100_sxm</Badge> <Badge intent="note" minimal>v100_pcie</Badge> <Badge intent="note" minimal>t4</Badge> <Badge intent="note" minimal>mi200</Badge> <Badge intent="note" minimal>mi300</Badge></span>

<Warning>
  `gb200_sxm` is deprecated because GB200 systems use NVL rather than SXM. Existing manifests remain
  admitted with their existing behavior, but admission emits a warning. Update manifests to use
  `gpuSku: gb200`; newly discovered GB200 hardware is stored as `gb200`.
</Warning>

<Note>
  Not all SKUs are supported by the AIC profiler for `rapid` mode.
</Note>

<Warning>
  **PCIe variants not yet supported by the profiler.** The CRD admits PCIe SKUs (`h100_pcie`, `a100_pcie`, `v100_pcie`), but the profiler does not currently ship training data for them. You can submit a DGDR with a PCIe value; the operator accepts it but profiler-assisted sizing falls back to defaults. Profiler support for PCIe SKUs is tracked as an engineering follow-up.
</Warning>

## Status

The operator maintains observed state under `status`. See [Lifecycle](#lifecycle) for how `phase` and `profilingPhase` progress, and for the full condition-type list.

<ParamField path="status.phase" type="DGDRPhase">
  High-level lifecycle phase of the deployment request.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>Pending</Badge> <Badge intent="note" minimal>Profiling</Badge> <Badge intent="note" minimal>Ready</Badge> <Badge intent="note" minimal>Deploying</Badge> <Badge intent="note" minimal>Deployed</Badge> <Badge intent="note" minimal>Failed</Badge></span>
</ParamField>

<ParamField path="status.profilingPhase" type="ProfilingPhase">
  Current sub-phase of the profiling pipeline. Only meaningful while `phase` is `Profiling`; cleared when profiling completes or fails.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>Initializing</Badge> <Badge intent="note" minimal>SweepingPrefill</Badge> <Badge intent="note" minimal>SweepingDecode</Badge> <Badge intent="note" minimal>SelectingConfig</Badge> <Badge intent="note" minimal>BuildingCurves</Badge> <Badge intent="note" minimal>GeneratingDGD</Badge> <Badge intent="note" minimal>Done</Badge></span>
</ParamField>

<ParamField path="status.dgdName" type="string">
  Name of the generated or created `DynamoGraphDeployment`.
</ParamField>

<ParamField path="status.profilingJobName" type="string">
  Name of the Kubernetes Job running the profiler.
</ParamField>

<ParamField path="status.conditions" type="[]metav1.Condition">
  Latest observed conditions. Standard types include `Succeeded`, `Validation`, `Profiling`, `SpecGenerated`, and `DeploymentReady` — see [Conditions](#conditions).

  <a href="https://pkg.go.dev/k8s.io/apimachinery/pkg/apis/meta/v1#Condition" target="_blank">metav1.Condition</a>
</ParamField>

<ParamField path="status.profilingResults" type="ProfilingResultsStatus">
  Output of the profiling process, including the selected deployment configuration.
</ParamField>

<Indent>
  <ParamField path="pareto" type="[]ParetoConfig">
    Deprecated compatibility field retained for status objects written by older releases. The current controller does not populate it.
  </ParamField>
  <ParamField path="selectedConfig" type="runtime.RawExtension">
    Recommended configuration chosen by the profiler based on the SLA targets. This is the configuration used for deployment when `autoApply` is `true`.

    <a href="https://pkg.go.dev/k8s.io/apimachinery/pkg/runtime#RawExtension" target="_blank">runtime.RawExtension</a>
  </ParamField>
</Indent>

<ParamField path="status.deploymentInfo" type="DeploymentInfoStatus">
  State of the deployed `DynamoGraphDeployment`. Populated once a DGD has been created (via `autoApply` or manually).
</ParamField>

<Indent>
  <ParamField path="replicas" type="integer">
    Desired number of replicas.
  </ParamField>
  <ParamField path="availableReplicas" type="integer">
    Number of replicas that are available and ready.
  </ParamField>
</Indent>

<ParamField path="status.observedGeneration" type="integer">
  Most recent `metadata.generation` observed by the controller.
</ParamField>

## Additional Types

Nested struct types referenced by the fields above, broken out here to keep the field lists shallow. Types prefixed `batch/v1.`, `metav1.`, or `runtime.` are standard Kubernetes types and link to their Go package documentation instead of being expanded.

### ParetoConfig

Deprecated compatibility type for `status.profilingResults.pareto`. Current
profiling runs do not populate this type.

<ParamField path="config" type="runtime.RawExtension">
  Full deployment configuration for this Pareto point.

  <a href="https://pkg.go.dev/k8s.io/apimachinery/pkg/runtime#RawExtension" target="_blank">runtime.RawExtension</a>
</ParamField>

### PickedParallelConfig

A parallelism pick emitted by AIConfigurator. Referenced by [AICInterpolationSpec](#aicinterpolationspec).

<ParamField path="tp" type="integer" default="1">
  Tensor-parallel size.
</ParamField>
<ParamField path="pp" type="integer" default="1">
  Pipeline-parallel size.
</ParamField>
<ParamField path="dp" type="integer" default="1">
  Data-parallel (attention-DP) size.
</ParamField>
<ParamField path="moe_tp" type="integer" default="1">
  Mixture-of-Experts tensor-parallel size.
</ParamField>
<ParamField path="moe_ep" type="integer" default="1">
  Mixture-of-Experts expert-parallel size.
</ParamField>

### AICInterpolationSpec

Everything the Planner needs to reproduce a rapid-mode AIC sweep. Written by the profiler onto the Planner ConfigMap; not normally hand-authored. Referenced by `features.planner.aic_interpolation`.

<ParamField path="hf_id" type="string" required={true}>
  HuggingFace model id.
</ParamField>
<ParamField path="system" type="string" required={true}>
  AIC system identifier.
</ParamField>
<ParamField path="backend" type="string" required={true}>
  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>trtllm</Badge> <Badge intent="note" minimal>vllm</Badge> <Badge intent="note" minimal>sglang</Badge></span>
</ParamField>
<ParamField path="isl" type="integer" required={true}>
  Input sequence length for the sweep. Must be greater than 0.
</ParamField>
<ParamField path="osl" type="integer" required={true}>
  Output sequence length for the sweep. Must be greater than 0.
</ParamField>
<ParamField path="sweep_max_context_length" type="integer" required={true}>
  Maximum context length swept. Must be greater than 0.
</ParamField>
<ParamField path="prefill_interpolation_granularity" type="integer" required={true}>
  Number of prefill interpolation points. Must be greater than 0.
</ParamField>
<ParamField path="decode_interpolation_granularity" type="integer" required={true}>
  Number of decode interpolation points. Must be greater than 0.
</ParamField>
<ParamField path="prefill_pick" type="PickedParallelConfig" required={true}>
  Prefill parallelism pick. See [PickedParallelConfig](#pickedparallelconfig).
</ParamField>
<ParamField path="decode_pick" type="PickedParallelConfig" required={true}>
  Decode parallelism pick. See [PickedParallelConfig](#pickedparallelconfig).
</ParamField>

### ExternalPluginEntry

One static external-plugin registration under `features.planner.scheduling.external_plugins`. Rejects unknown fields.

<ParamField path="plugin_id" type="string" required={true}>
  Unique identifier. Must not collide with a builtin plugin id.
</ParamField>
<ParamField path="plugin_type" type="string" required={true}>
  Pipeline stage the plugin participates in.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>predict</Badge> <Badge intent="note" minimal>propose</Badge> <Badge intent="note" minimal>reconcile</Badge> <Badge intent="note" minimal>constrain</Badge></span>
</ParamField>
<ParamField path="priority" type="integer" required={true}>
  Stage priority. Smaller number is more authoritative.
</ParamField>
<ParamField path="endpoint" type="string" required={true}>
  Wire endpoint. Must start with `grpc://host:port`; `inproc://` is rejected here.
</ParamField>
<ParamField path="auth_token" type="string" default="">
  Bearer token validated by the registry. Populate from a mounted Secret.
</ParamField>
<ParamField path="protocol_version" type="string" default="1.0">
  Plugin protocol version. Must fall within the registry's supported range.
</ParamField>
<ParamField path="version" type="string" default="v1">
  Plugin's own version string, surfaced in ListPlugins.
</ParamField>
<ParamField path="execution_interval_seconds" type="number" default="0.0">
  `0.0` runs every tick; a positive value throttles to every N seconds. Must be 0 or greater.
</ParamField>
<ParamField path="hold_policy" type="string" default="HOLD_LAST">
  Behavior when throttled. `HOLD_LAST` reuses the cached result; `ACCEPT_WHEN_IDLE` treats the plugin as no-opinion when not due. Accepts the name (case-insensitive) or its integer value.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>HOLD_LAST</Badge> <Badge intent="note" minimal>ACCEPT_WHEN_IDLE</Badge></span>
</ParamField>
<ParamField path="needs" type="[]string" default="[]">
  Capability list consumed by the type-aware merge.
</ParamField>
<ParamField path="requires_produced_fields" type="[]string" default="[]">
  Dot-paths into the pipeline context (for example `predictions`, `observations.traffic`) that must be set for the plugin to fire on a tick. Empty means no gating.
</ParamField>
<ParamField path="observation_window_seconds" type="number" default="0.0">
  Aggregation window for windowed observation types in `needs`. `0.0` uses `scale_interval` freshness; a positive value aggregates over the last N seconds and must be an integer multiple of `scale_interval_seconds`.
</ParamField>

### InProcessPluginSpec

One in-process plugin under `features.planner.plugin_registration.in_process_plugins`. Rejects unknown fields.

<ParamField path="module" type="string" required={true}>
  Python module path containing the plugin class.
</ParamField>
<ParamField path="class" type="string" required={true}>
  Plugin class name within `module`.
</ParamField>
<ParamField path="plugin_id" type="string" required={true}>
  Unique plugin identifier.
</ParamField>
<ParamField path="plugin_type" type="string" required={true}>
  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>predict</Badge> <Badge intent="note" minimal>propose</Badge> <Badge intent="note" minimal>reconcile</Badge> <Badge intent="note" minimal>constrain</Badge></span>
</ParamField>
<ParamField path="priority" type="integer" required={true}>
  Stage priority. Smaller number is more authoritative.
</ParamField>
<ParamField path="execution_interval_seconds" type="number" default="0.0">
  `0.0` runs every tick; a positive value throttles to every N seconds.
</ParamField>
<ParamField path="hold_policy" type="string" default="ACCEPT_WHEN_IDLE">
  Behavior when throttled.

  <span className="enum-values"><span className="enum-label">Allowed values:</span> <Badge intent="note" minimal>ACCEPT_WHEN_IDLE</Badge> <Badge intent="note" minimal>HOLD_LAST</Badge></span>
</ParamField>
<ParamField path="needs" type="[]string" default="[]">
  Capability list consumed by the type-aware merge.
</ParamField>
<ParamField path="requires_produced_fields" type="[]string" default="[]">
  Dot-paths into the pipeline context that must be set for the plugin to fire on a tick.
</ParamField>
<ParamField path="observation_window_seconds" type="number" default="0.0">
  Aggregation window for windowed observation types in `needs`. Must be `0.0` or a positive integer multiple of `scale_interval_seconds`.
</ParamField>
<ParamField path="kwargs" type="object" default="{}">
  Keyword arguments passed to the plugin class constructor.
</ParamField>

## Lifecycle

When you create a DGDR, it progresses through these phases (`status.phase`):

| Phase | What is happening |
|---|---|
| `Pending` | Spec validated; operator is discovering GPU hardware and preparing the profiling job |
| `Profiling` | Profiling job running — sub-phases in `status.profilingPhase`: `Initializing`, `SweepingPrefill`, `SweepingDecode`, `SelectingConfig`, `BuildingCurves`, `GeneratingDGD`, `Done` |
| `Ready` | Profiling complete; optimal config stored in `status.profilingResults.selectedConfig`. Waits for manual application or for `autoApply` to be enabled. |
| `Deploying` | Creating the DGD (only when `autoApply: true`) |
| `Deployed` | DGD is running and healthy |
| `Failed` | Unrecoverable error — profiling failures are not retried (`backoffLimit: 0`); check events and conditions for details |

### Conditions

The operator maintains these conditions on `status.conditions`:

| Condition | Meaning |
|---|---|
| `Validation` | Spec validation passed or failed |
| `Profiling` | Profiling job is running, succeeded, or failed |
| `SpecGenerated` | Generated DGD spec is available |
| `DeploymentReady` | DGD is deployed and healthy |
| `Succeeded` | Aggregate condition — true when the DGDR has reached its target state |

### Monitoring

```bash
# Watch phase transitions
kubectl get dgdr my-model -n $NAMESPACE -w

# Detailed status, conditions, and events
kubectl describe dgdr my-model -n $NAMESPACE

# Profiling sub-phase
kubectl get dgdr my-model -n $NAMESPACE -o jsonpath='{.status.profilingPhase}'

# Profiling job logs
PROFILING_JOB=$(kubectl get dgdr my-model -n "$NAMESPACE" -o jsonpath='{.status.profilingJobName}')
kubectl logs -f "job/${PROFILING_JOB}" -c profiler -n "$NAMESPACE"

# View generated DGD spec (when autoApply: false)
kubectl get dgdr my-model -n $NAMESPACE \
  -o jsonpath='{.status.profilingResults.selectedConfig}' | python3 -m json.tool

```

### Resource ownership

- The DGDR does **not** set an owner reference on the DGD it creates. Deleting a DGDR does not delete the DGD — it persists independently so it can continue serving traffic.
- The relationship is tracked via labels: `dgdr.nvidia.com/name` and `dgdr.nvidia.com/namespace`.
- Additional resources (planner ConfigMaps) are created in the same namespace and labeled with `dgdr.nvidia.com/name`.

## Rerun a v1beta2 request

Set `spec.rerun.reason` when the search inputs remain unchanged but you need a fresh Run. Changing
the reason advances the Request generation. The Request controller cancels the active immutable Run,
retains it in history, and creates a replacement Run containing the same search input and the new
reason.

```bash
kubectl patch dgdr qwen3-search --type merge \
  --patch '{"spec":{"rerun":{"reason":"repeat after catalog refresh"}}}'
```

Change the reason again to request another Run. Reapplying the same reason does not change the spec
or create a generation. This control always creates a replacement Run; it does not retry execution
within the same Run.

## Replay a recorded trace (v1beta2)

<Note>
The `nvidia.com/v1beta2` Request, Run, and Candidate APIs are available without a feature gate.
They are not feature complete.
See the [installation guide](../../kubernetes/installation/install-dynamo.md).
Planner live retune remains disabled by default with its existing opt-ins.
</Note>

A native `v1beta2` request can evaluate every candidate against a recorded request trace instead
of synthetic traffic. Set `spec.workload.trace` instead of `spec.workload.static`; the two are
mutually exclusive, and admission adds no static default when `trace` is set. To switch an existing
request from static traffic to a trace, set `spec.workload.static` to `null` in the same update.

```yaml
apiVersion: nvidia.com/v1beta2
kind: DynamoGraphDeploymentRequest
metadata:
  name: qwen3-trace-replay
spec:
  model:
    name: Qwen/Qwen3-0.6B
  workload:
    trace:
      # format defaults to Dynamo
      source:
        persistentVolumeClaim:
          claimName: request-traces           # PersistentVolumeClaim in this namespace
          subPath: windows/2026-10-27T10-00.jsonl.gz
      replay:
        arrivalSpeedupRatio: 1.0              # optional; 2.0 replays arrivals twice as fast
```

Before you create the request:

- Create the PersistentVolumeClaim in the request's namespace. Use a filesystem volume, not
  `volumeMode: Block`. When the process that writes the trace keeps running, use `ReadWriteMany`.
  With `ReadWriteOnce`, a Job scheduled to another node than the writer waits in
  `ContainerCreating`, and with `ReadWriteOncePod`, a Job waits in `Pending` until the writer's pod
  is gone. The Run reports `Running` while its Job waits.
- Finish writing the file. `subPath` names one file relative to the claim root; directories and globs
  are not expanded. Every Run of the request reads the file when its Job starts, so do not rewrite
  it afterwards. To replay several rolled `jsonl_gz` segments, concatenate them into one `.jsonl.gz`
  file. A relative symlink to another file in the claim works. An absolute symlink does not,
  because the kubelet resolves it on the node rather than inside the claim, and neither does a
  symlink that leaves the claim.
- Make the file readable by others (for example, mode `0644` in `0755` directories) or by group
  `65532`, which the Job's pod has as a supplemental group. The pod sets no `fsGroup`, so neither
  the kubelet nor a CSI driver changes the ownership or permissions of anything on the claim.

The operator mounts only this file, read-only and only into the AISimulate container, through a
`subPath` of the claim at `/var/run/aisimulate/trace/trace.jsonl.gz`, or at
`/var/run/aisimulate/trace/trace.jsonl` when `subPath` does not end in `.gz`. The kubelet resolves
`subPath` inside the claim and refuses to mount a file outside it. If the file does not exist when
the Job starts, the kubelet cannot mount it either, and the AISimulate container waits; see
[Trace claim lifecycle](#trace-claim-lifecycle). On a volume type whose node directory the kubelet
can write, such as `hostPath`, the kubelet instead creates an empty directory at `subPath` on the
claim, and the Run fails when AISimulate cannot read it.

`format` defaults to `Dynamo`, the only supported format. It reads the Dynamo request trace
(`dynamo.request.trace.v1`) written by the frontend, as JSON Lines or as gzip-compressed JSON Lines
when the file name ends in `.gz`. See the [Request Trace Reference](../observability/request-traces.mdx).

The operator lowers the trace to the AISimulate input `traffic.source` (`type: trace`,
`format: dynamo`, and `paths` with the mounted file) and `traffic.load.type: trace_timestamps`,
with `traffic.load.speedup` when `arrivalSpeedupRatio` is set. It adds no `traffic.stop.requests`.
These values are an underlay, like every value lowered from a typed field:
`spec.aisim.inputOverrides` is applied last as a JSON Merge Patch and can replace any of them,
including `traffic.source.type`, `traffic.source.format`, and `traffic.source.paths`. A `null`
or `{$null: true}` override deletes the named field or parent object, and the operator does not
restore it. For example, this override deletes the lowered traffic configuration:

```yaml
spec:
  aisim:
    inputOverrides:
      traffic: null  # or equivalent {$null: true} for kubectl apply
```

The typed `persistentVolumeClaim` source alone decides which claim the Run's Job mounts and which
claim the Run protects. Overriding `traffic.source.paths` adds no volume mount. Admission validates
the merged input against the bundled AISimulate schema; the Run's Job also applies AISimulate's
runtime validation.

### Trace claim lifecycle

The operator ties the claim's lifetime to the Runs that read it. It decides from structured state
only: the claim's `deletionTimestamp`, `volumeMode`, and phase, the Job's conditions, and the
request's `spec`. It copies container status messages into the Run but never interprets them.

- **Protection.** Before a Run creates its Job, the operator adds the finalizer
  `nvidia.com/dgdr-run-<run-uid>` to the claim, where `<run-uid>` is the Run's `metadata.uid`. Every
  Run that reads the claim adds its own finalizer, so Runs of several requests can share a claim. The
  operator removes a Run's finalizer once the Run is complete and none of its Jobs is still running,
  or once the Run and its Jobs are deleted, for example when the request retires old Runs or is
  deleted. Kubernetes garbage collection deletes the Job of a deleted Run before the Job's pod has
  stopped, so the finalizer of a Run deleted before it completed can be removed while that pod still
  mounts the file; `kubernetes.io/pvc-protection` keeps the claim until the pod is gone.
- **Deleting the claim cancels its Runs.** When the claim has a `deletionTimestamp`, the operator
  stops the Job of every Run that reads it through foreground deletion, whether or not the Job's pod
  has started. Once the Job and its pod are gone, the Run fails with reason `TraceSourceDeleted`, and
  the operator then removes the Run's finalizer. A Job that already completed or failed before the
  claim's deletion, and is not itself being deleted, is not stopped; its own outcome decides the Run.
  Once the operator has started stopping a Job, the Run fails with `TraceSourceDeleted` even if the
  Job is marked failed while its pod is removed. A Run whose claim is already being deleted before it
  creates its Job fails with `TraceSourceDeleted` without creating anything.
- **A missing claim keeps the Run open.** When the claim does not exist, the Run stays `Pending`
  with `Completed=False` and reason `TraceSourceMissing`, and starts once you create the claim.
- **A claim no Job can mount fails the Run before it starts.** Before the Run creates its Job, a
  `volumeMode: Block` claim or a claim in phase `Lost` fails the Run with reason
  `TraceSourceUnavailable`. After the Job exists, the operator does not check the claim's volume mode
  or phase again; the Job's pod waits until the volume is usable, the Job fails, or you cancel the
  Run.
- **A waiting container is a diagnostic, not a failure.** While a container of the Run's Job waits
  on an error, such as a trace file the kubelet cannot mount (a missing file, an absolute symlink,
  or a symlink that leaves the claim) or an image it cannot pull, the Run stays open with
  `Completed=False`, reason `ContainerWaiting`, and the message
  `container "<name>" is waiting: <reason>: <message>`, where `<reason>` and `<message>` are copied
  from the container's status. The operator does not delete the Job, and there is no timeout. The
  kubelet keeps retrying the container, so fixing the cause, for example writing the missing file,
  lets the same Run continue. Waiting in `ContainerCreating` or `PodInitializing` is not reported:
  volume errors that keep a pod there, such as a `ReadWriteOnce` claim attached to another node,
  appear only in the pod's events.

To stop a Run that cannot continue, cancel it explicitly: change the request's `spec` (the Run
fails with reason `Superseded`), delete the request, or delete the claim (`TraceSourceDeleted`). A
Pending claim, such as one that waits for its first consumer, is accepted. The request starts one
Run per `metadata.generation`, so after a Run failed, change the request's `spec` to start a new
Run.

```bash
# Active and recent Runs of the request
kubectl get dynamographdeploymentrequests.v1beta2.nvidia.com qwen3-trace-replay -n "$NAMESPACE" \
  -o jsonpath='{.status.activeRunRef}{"\n"}{.status.recentRunRefs}{"\n"}'

# Why a Run failed or waits
kubectl get dynamographdeploymentrun qwen3-trace-replay-1 -n "$NAMESPACE" \
  -o jsonpath='{.status.conditions}'
```

<Note>
Kubernetes keeps a deleted claim `Terminating` while any pod that mounts it exists
(`kubernetes.io/pvc-protection`), including the completed pods of finished Jobs. The operator keeps
the Runs, Jobs, and pods of a request's five most recent finished Runs, so a deleted trace claim can
stay `Terminating` after every Run released it, until those Runs are retired or the request is
deleted.
</Note>

If the operator is stopped or uninstalled while Runs are in flight, their
finalizers stay on the claim and keep it from being deleted. List them, then remove only the
`nvidia.com/dgdr-run-` finalizers (requires `jq`):

```bash
kubectl get pvc request-traces -n "$NAMESPACE" -o jsonpath='{.metadata.finalizers}{"\n"}'

kubectl get pvc request-traces -n "$NAMESPACE" -o json \
  | jq '.metadata.finalizers |= map(select(startswith("nvidia.com/dgdr-run-") | not))' \
  | kubectl replace -f -
```

## Hugging Face token and data cache (v1beta2)

Two optional `spec.aisim` fields configure the Run Job's environment and mounts.
AISimulate input stays independent of these fields. A new Run that omits both
uses the optional `HF_TOKEN` reference and has no persistent AISimulate data cache.

| Field | Run Job effect |
|---|---|
| `huggingFaceToken.name`, `huggingFaceToken.key` | The AISimulate container gets `HF_TOKEN` from this Secret key in the Request namespace. The publisher container does not. The Secret key must exist; until it does, the container waits with `CreateContainerConfigError`, and the Run stays in phase `Running` with condition reason `ContainerWaiting` and `CreateContainerConfigError` in its message. |
| `dataCache.persistentVolumeClaim.claimName` | The whole claim is mounted at `/var/cache/aisim` into the AISimulate container only, and `AISIM_DATA_CACHE` is set to that path. UID 1000 must be able to read the claim, and write it unless `readOnly` is set; the pod sets no `fsGroup`. |
| `dataCache.persistentVolumeClaim.readOnly` | The claim is mounted read-only and `AISIM_DATA_OFFLINE=1` is set, so AISimulate downloads no operation data and fails when the cache lacks it. Defaults to `false`. |

The operator does not create, seed, or protect the cache claim. When the claim does not exist or
cannot be mounted, the Run's pod stays `Pending` and the Run does not finish; the pod's events say
why. The Run Job validates both fields like its other immutable bindings: a Job whose token,
cache volume, or cache mount differs from the Run is rejected. See
[Run a Search in a Restricted Network](../../kubernetes/auto-deployment/dgdr-v1beta2.md#run-a-search-in-a-restricted-network)
for what the cache holds and how to seed it.

## Known issues

- **PCIe profiler data not yet available.** See the PCIe callout under [SKU format](#sku-format).

## Related pages

<CardGroup cols={2}>
  <Card title="Auto Deploy with DGDR" icon="wand-magic-sparkles" href="../../kubernetes/auto-deployment/auto-deploy-with-dgdr.md">
    Step-by-step walkthrough of authoring a request.
  </Card>
  <Card title="DGDR Templates" icon="file-code" href="../../recipes/kubernetes-templates/dgdr.mdx">
    Ready-to-copy manifests for SLA targets, private models, MoE, and overrides.
  </Card>
  <Card title="DGD Reference" icon="diagram-project" href="dynamo-graph-deployment.mdx">
    The resource DGDR generates.
  </Card>
  <Card title="Profiler Guide" icon="magnifying-glass-chart" href="../../developer-guide/knowledge-base/modular-components/profiler/profiler-guide.md">
    Profiling algorithms, modes, and gate checks.
  </Card>
</CardGroup>
