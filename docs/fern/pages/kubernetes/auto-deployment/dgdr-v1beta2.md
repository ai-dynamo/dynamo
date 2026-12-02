---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Search Deployment Configurations with DGDR v1beta2
subtitle: Run an AISimulate-backed deployment search, inspect immutable runs and candidates, and create a DynamoGraphDeployment from a result
---

`DynamoGraphDeploymentRequest` (DGDR) `v1beta2` uses AISimulate to evaluate deployment
configurations without creating one Kubernetes resource per optimizer trial. A mutable Request
creates immutable `DynamoGraphDeploymentRun` resources. Each Run publishes a bounded set of
immutable `DynamoGraphDeploymentCandidate` (DGDC) resources.

Each Candidate represents one evaluated point. Its spec contains the unpruned
`DynamoGraphDeployment` (DGD) spec. Its status contains the resolved evaluation `parameters`,
evaluation `metrics`, and a `Valid` condition. Choose a valid result and copy its spec into an
independent DGD.

> [!NOTE]
> DGDR v1beta2 is available without a feature gate but is not feature complete. This guide covers
> static and recorded-trace workloads, scalar and Pareto optimization, DGD overrides, and manual
> Candidate-to-DGD creation.

To run a recommendation outside the operator and export deployment files directly, see
[Generate a DGD with AISim](aisimulate-dgd.mdx).

The workflow is **search → generate Candidates → apply DGD overrides → validate through API admission → manually create a DGD**. A search does not deploy a serving workload. `Valid=True` confirms strict DGD admission; review the deployment prerequisites and measure serving performance separately.

## Prerequisites

Install the operator and matching DGDR v1beta2 CRDs as described in the
[installation guide](../installation/install-dynamo.md). The API is available without an API
feature gate. Installations with `dynamo-operator.upgradeCRD=false` require an administrator to
install the matching CRDs before upgrading the operator.

Planner live retune remains a separate, disabled-by-default feature with its existing opt-ins.
It is not required for a manually submitted search. See [Planner Live Retune](planner-live-retune.md).

The operator selects the planner image configured by its Helm release. Requests and Runs cannot
select a different AISimulate image or version.

Helm also supplies the matching operator image for the Run publisher. With a custom operator
command, set `--operator-image` before preparing new Run executions. Omitting it does not prevent
manager startup; see [v1beta2 availability](../../reference/kubernetes-api/dynamo-graph-deployment-request.mdx#v1beta2-availability).

## Create a Search

The following Request pins the hardware topology, so admission does not need cluster discovery:

```yaml
apiVersion: nvidia.com/v1beta2
kind: DynamoGraphDeploymentRequest
metadata:
  name: qwen-search
  namespace: inference
spec:
  model:
    name: Qwen/Qwen3-32B
  hardware:
    gpu:
      sku: h200_sxm
      budget: 8
    numGpusPerNode: 8
```

Admission supplies the omitted stable defaults. The accepted Request is equivalent to this shape:

```yaml
spec:
  model:
    name: Qwen/Qwen3-32B
  backends: [vllm, sglang, trtllm]
  hardware:
    gpu:
      sku: h200_sxm
      budget: 8
    numGpusPerNode: 8
  workload:
    static:
      inputTokens: 1024
      outputTokens: 128
      load:
        concurrency: 10
  objective:
    mode: Optimize
    metric: ThroughputPerGPU
    sla:
      ttftMs: 2000
      itlMs: 30
  recommendation:
    maxCandidates: 1
```

Apply the Request and wait for admission and the Request controller to accept it:

```bash
kubectl apply -f qwen-search.yaml
kubectl get dgdr qwen-search -n inference -w
```

The Request reports the active immutable Run:

```yaml
status:
  observedGeneration: 1
  activeRunRef:
    name: qwen-search-1
  conditions:
    - type: Accepted
      status: "True"
      reason: RunCreated
```

The exact generated name can differ when the Request name needs truncation.

## Adjust the Search

Set `spec.backends` to choose from `vllm`, `sglang`, and `trtllm`; omission searches all three.
Explicit hardware values pin the SKU, GPU budget, and node width. Omit hardware to use cluster
discovery. Explicit empty hardware and static-workload objects opt out of their typed defaults;
use the [DGDR API reference](../../reference/kubernetes-api/dynamo-graph-deployment-request.mdx)
when supplying those inputs through AISimulate overrides.

For static traffic, choose exactly one of `requestsPerSecond`, `concurrency`, or
`kvCapacityFraction` under `spec.workload.static.load`. The following fragment uses an open-loop
arrival rate and keeps up to five published Candidates:

```yaml
spec:
  workload:
    static:
      inputTokens: 2048
      outputTokens: 256
      load:
        requestsPerSecond: 10
  recommendation:
    maxCandidates: 5
```

`maxCandidates` defaults to `1`, accepts 1 through 100, and bounds published Candidates rather than
internal optimizer trials. `Optimize` uses one scalar `metric`; `Goodput` and `GoodputPerGPU` require
at least one SLA bound. See the [objective
reference](../../reference/kubernetes-api/full-api-reference.mdx#objectivespec) for metrics and SLA
combinations.

For an initial trial, set `spec.aisim.inputOverrides.optimizer.max_trials` to bound search effort; omitting it defaults to 320 trials independently of `maxCandidates`. Use [native AISimulate input overrides](#override-native-aisimulate-input) to set this budget. Replace the synthetic workload defaults with representative traffic before using a recommendation to make a capacity decision.

For a Pareto search, set `mode: Pareto`. The supported objectives are `ThroughputPerGPU` and
`ThroughputPerUser`; omitting `metrics` selects that pair. When switching an existing scalar
Request, remove its `metric` in the same update:

```yaml
spec:
  objective:
    mode: Pareto
    metric: null
    metrics: [ThroughputPerGPU, ThroughputPerUser]
```

Pareto Candidates represent trade-offs between the two objectives. Choose a point that meets your
workload requirements; there is no single best Candidate across both objectives.

## Replay a Recorded Trace

To evaluate recorded traffic instead of synthetic load, use a completed Dynamo request trace on a
PersistentVolumeClaim (PVC) in the Request namespace:

```yaml
apiVersion: nvidia.com/v1beta2
kind: DynamoGraphDeploymentRequest
metadata:
  name: qwen-trace-search
  namespace: inference
spec:
  model:
    name: Qwen/Qwen3-32B
  hardware:
    gpu:
      sku: h200_sxm
      budget: 8
    numGpusPerNode: 8
  workload:
    trace:
      format: Dynamo
      source:
        persistentVolumeClaim:
          claimName: workload-traces
          subPath: qwen/window.jsonl.gz
      replay:
        arrivalSpeedupRatio: 1.0
```

`Dynamo` is the only typed trace format, and a PVC is the only typed trace source. The file must
be complete, readable by the Run Job, and immutable before the Request is created. JSON Lines and
gzip-compressed JSON Lines are supported. The operator mounts only that file, read-only, into the
AISimulate container. `1.0` preserves recorded arrival times; a larger speedup replays arrivals faster.

`workload.static` and `workload.trace` are mutually exclusive. When changing an existing Request
from static traffic to a trace, set `workload.static: null` in the same update. No static traffic
default is added to a trace workload. See the [trace source and claim lifecycle
reference](../../reference/kubernetes-api/dynamo-graph-deployment-request.mdx#replay-a-recorded-trace-v1beta2)
for file permissions, PVC access modes, deletion, and input-override behavior.

## Override Native AISimulate Input

Use `spec.aisim.inputOverrides` for supported AISimulate input that is not part of the stable
typed API:

```yaml
spec:
  aisim:
    inputOverrides:
      traffic:
        stop:
          requests: 1000
      optimizer:
        algorithm: random
        max_trials: 50
        parallelism: 4
        candidate_timeout_seconds: 120
```

The object uses the upstream AISimulate field names, including `snake_case`. The operator applies
it as an RFC 7386 JSON Merge Patch over the typed lowering. Override values win; JSON `null` deletes
a lowered field.

The effective input is assembled in this order:

```text
operator underlay
  + typed Request lowering
  + spec.aisim.inputOverrides
  + protected operator-owned dgdr_run values
```

Admission rejects overrides of `dgdr_run.name`, `max_candidates`, `snapshot_dir`, `runtime_image`,
`runtime_version_override`, `derive_runtime_images`, `num_gpus_per_node`, `namespace`, `is_pareto`,
and `pareto_objectives`. These
values define the Run identity, trust boundary, and transport.

Request and Run creation validate the merged input against the bundled AISimulate input schema.
Request spec changes are validated again; unchanged specs remain metadata-updatable after a bundled
schema change. Adapter-owned configuration and Python-only constraints are checked by AISimulate
at execution time. The operator validates DGD overrides independently of AISimulate input. Use the
[AISimulate Sweeper configuration](../../developer-guide/knowledge-base/modular-components/ai-simulate-experimental/sweeper-experimental/configuration.md)
that matches the operator release.

To search only aggregated configurations, also delete the default prefill and decode worker sections:

```yaml
spec:
  aisim:
    inputOverrides:
      engine:
        mode: aggregated
        workers:
          prefill: {"$null": true}
          decode: {"$null": true}
```

The `{"$null": true}` object deletes that field during AISimulate input lowering. Use it with client-side `kubectl apply`, which removes native JSON `null` values before they reach the operator. `kubectl create` and server-side apply preserve native nulls. This alias belongs to `aisim.inputOverrides`, not `overrides.dgd`; see the [DGDR API reference](../../reference/kubernetes-api/dynamo-graph-deployment-request.mdx).

## Customize the Candidate DGD

### Reuse Settings from an Existing Recipe

DGDR v1beta2 searches configurations from its model, hardware, workload, objective, and AISimulate inputs. It does not import an existing DGD as an evaluated baseline. To reuse recipe settings, express the modeled configuration through the search inputs and copy deployment settings into `spec.overrides.dgd`. Recipe settings without a supported AISimulate input remain outside the evaluation; an output override does not add them to it.

The override must use the `nvidia.com/v1beta1` DGD shape. A `v1alpha1` recipe with `spec.services` needs conversion to `spec.components`; changing only `apiVersion` does not convert it. See the [DGD reference](../../reference/kubernetes-api/dynamo-graph-deployment.mdx). Match override component names to the generated topology: a `decode` override cannot be applied to an aggregated result that has no `decode` component.

### Apply an Output Override

Add one partial `nvidia.com/v1beta1` DGD under `spec.overrides.dgd` to customize every selected
Candidate independently. For example, add a scheduling constraint to the generated Frontend:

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
                nodeSelector:
                  workload.nvidia.com/class: inference
```

The publisher applies the override atomically using DGD Server-Side Apply merge rules. Components
must already exist; named containers can be added. Atomic lists, including container `command` and
`args`, replace the generated list. A failed merge preserves the original generated spec. A
successful merge is checked with strict server-side dry-run; its defaulted response is discarded.
The Candidate's `Valid` condition records the result.

Overrides can change deployment configuration, but AISimulate does not reevaluate it. Metrics and
parameters continue to describe the original evaluation. For supported merge directives, metadata
restrictions, and invalid-result diagnostics, see [v1beta2 DGD
Overrides](../../reference/kubernetes-api/dynamo-graph-deployment-request.mdx#v1beta2-dgd-overrides).

For example, changing a generated worker from one replica to three changes the stored deployment, while the metrics still describe the original one-replica evaluation. `Valid=True` can still hold because it checks API admission, not performance equivalence. Put settings that affect the intended evaluation into the search inputs and evaluate the resulting deployment under the target workload.

## Monitor the Run

Resolve the active Run, or the newest retained terminal Run after execution finishes. Use the native v1beta2 representation and wait until the controller has observed the current Request generation:

```bash
RUN=$(kubectl get dynamographdeploymentrequests.v1beta2.nvidia.com qwen-search -n inference -o json \
  | jq -er '
      if .status.observedGeneration != .metadata.generation then
        error("Request generation not yet observed; retry after acceptance")
      else
        .status.activeRunRef.name // .status.recentRunRefs[0].name
        // error("No Run reference yet; retry after acceptance")
      end')

kubectl get dgdrrun "$RUN" -n inference -o yaml
```

The Run spec is an immutable, fully defaulted copy of the accepted Request spec. The Run controller
lowers that snapshot exactly once, writes the effective input to an immutable Run-owned ConfigMap,
and reports the same public input at `status.aisim.input`.

While execution is active, an abridged status resembles:

```yaml
status:
  phase: Running
  jobRef:
    name: qwen-search-1
  aisim:
    input:
      engine:
        model: Qwen/Qwen3-32B
        backend:
          choices: [vllm, sglang, trtllm]
      optimizer:
        max_trials: 320
  progress:
    candidates:
      published: 1
  candidateRefs:
    - name: qwen-search-1-1176365e-evaluated-point-0123456789ab
  conditions:
    - type: Completed
      status: "False"
      reason: JobRunning
```

The publisher updates ordered `candidateRefs`, `progress.candidates.published`, the publication
condition, and coarse progress time. Pareto searches also report `progress.candidates.paretoFront`,
which can exceed the number of published Candidates when `maxCandidates` bounds the projection.
Per-branch rounds and detailed evaluation counters are reserved
in the API but are not currently populated from the snapshot; their absence is not a failed search.

Treat `status.aisim.input` as the authoritative record of what the Job received. For a native
static workload, lowering also sets `traffic.stop.requests` to 1000. It independently defaults
`optimizer.max_trials` to 320. An input override can replace or delete either value.

`Completed=True` marks a terminal Run, including failures. `phase: Succeeded` with reason
`SearchSucceeded` requires a successful search and at least one `Valid=True` Candidate. Inspect
`phase`, conditions, and diagnostic messages before deploying a result.

The publisher owns the Run's `Published` condition. `Published=True` means the current projection
is published, including invalid Candidates; it does not mean that every Candidate is valid.
Retryable preparation errors, including an HTTP 403 from DGD dry-run admission, report
`Published=False` and keep retrying after permissions are repaired. The Run controller owns
`Completed` and the terminal outcome.

Use the conditions together when inspecting results:

| Check | What it establishes |
| --- | --- |
| Run `Completed=True` | Execution is terminal, including failure. |
| Run `phase: Succeeded` | The search succeeded and at least one published Candidate is valid. |
| Run `Published=True` | The current Candidate projection is published, including invalid results. |
| Selected Candidate `Valid=True` | That Candidate passed strict DGD admission. It does not establish serving readiness or measured performance. |

The Job has two containers. The planner image runs `aisimulate recommend` and writes atomic
`dgdr_run` snapshots to a shared `emptyDir`. The publisher in the operator image reads those
snapshots, updates Run progress, and reconciles Candidates. Only the publisher receives projected
Kubernetes credentials.

## Inspect Candidates

Use the Run's ordered `candidateRefs`. Scalar searches list the best-ranked Candidate first;
Pareto searches publish a bounded projection of the current front:

```bash
CANDIDATE=$(kubectl get dgdrrun "$RUN" -n inference \
  -o jsonpath='{.status.candidateRefs[0].name}')

kubectl get dgdc "$CANDIDATE" -n inference -o yaml
```

An abridged Candidate resembles:

```yaml
apiVersion: nvidia.com/v1beta2
kind: DynamoGraphDeploymentCandidate
metadata:
  name: qwen-search-1-1176365e-evaluated-point-0123456789ab
  labels:
    nvidia.com/dgdr-run-uid: 59aeff3d-5d41-4981-85a2-822edeb7976f
    nvidia.com/dgdr-candidate-id: evaluated-point-0123456789ab
spec:
  backendFramework: vllm
  components:
    - name: Frontend
      type: frontend
      replicas: 1
      podTemplate:
        spec:
          containers:
            - name: main
              image: nvcr.io/nvidia/ai-dynamo/dynamo-runtime:latest
    - name: VllmWorker
      type: worker
      replicas: 1
      podTemplate:
        spec:
          containers:
            - name: main
              image: nvcr.io/nvidia/ai-dynamo/vllm-runtime:latest
              resources:
                limits:
                  nvidia.com/gpu: "8"
status:
  parameters:
    backend: vllm
  metrics:
    score: 87.7
    usedGpus: 8
  conditions:
    - type: Valid
      status: "True"
      reason: ValidationSucceeded
      lastTransitionTime: "2026-11-06T10:00:00Z"
      message: Strict DGD dry-run succeeded
```

The Candidate spec is immutable and preserves the DGD before dry-run defaulting or webhook
mutation. Evaluation `parameters` distinguish points with the same deployable DGD. Parameters and
metrics describe the original evaluation even when DGD overrides change the stored spec.

Check for `Valid=True`; a missing condition is not success. `Valid` reports strict API admission
validity, not image availability, GPU scheduling, deployment readiness, or the performance of a
modified deployment. Invalid Candidates remain visible and count toward `maxCandidates`.

## Create a DGD from a Candidate

Wait for the owning Run to become terminal, then inspect its outcome and select a Candidate with
`Valid=True`:

```bash
kubectl wait --for=condition=Completed "dgdrrun/$RUN" -n inference --timeout=30m
kubectl get dgdrrun "$RUN" -n inference
kubectl get dgdrrun "$RUN" -n inference -o json \
  | jq -e 'if .status.phase == "Succeeded" then .status.phase
           else error("Run did not succeed: " + (.status.phase // "Unknown")) end'
```

Continue only when the Run succeeded. If it failed, inspect its condition messages; a search with no feasible result for its explored configurations differs from a Candidate that failed override or DGD validation. A successful Run can also contain invalid Candidates, so inspect the selected result and choose another from `status.candidateRefs` if necessary:

```bash
CANDIDATE=$(kubectl get dgdrrun "$RUN" -n inference \
  -o jsonpath='{.status.candidateRefs[0].name}')
kubectl get dgdc "$CANDIDATE" -n inference -o yaml
```

Export the Candidate spec into an independent DGD. The guard refuses an invalid or unchecked
Candidate; evaluation parameters are already outside the spec:

```bash
kubectl get dgdc "$CANDIDATE" -n inference -o json \
  | jq -e '
      if any(.status.conditions[]?; .type == "Valid" and .status == "True") then
        {
          apiVersion: "nvidia.com/v1beta1",
          kind: "DynamoGraphDeployment",
          metadata: {name: "qwen-production", namespace: "inference"},
          spec: .spec
        }
      else error("Candidate must have Valid=True") end
    ' > qwen-production.yaml
```

Review the generated manifest before creating it:

- Verify that its runtime images exist and are compatible with the generated backend arguments.
- Resolve referenced Secrets and PersistentVolumeClaims in the target namespace. A public model can still have a generated Secret reference that needs to be supplied or adjusted.
- Check GPU placement, resource counts, network devices, and provider-specific settings against the cluster. Selecting a hardware SKU for simulation does not itself bind the DGD to a matching node pool.
- Select any labels and annotations intended for the independent DGD. Performance-affecting output edits retain the original simulation metrics; validate the final deployment under the target workload.

Create the reviewed DGD:

```bash
kubectl create -f qwen-production.yaml
```

The DGD has no owner reference to the Request or Run. Deleting the search history does not delete a
DGD created from a Candidate.

## Start a New Search

Change any native Request spec field to create a new generation. If the previous Run is active, the
Request controller marks it for supersession. The Run controller deletes only the execution Job,
waits for it to disappear, marks the immutable Run terminal with reason `Superseded`, and lets the
newest Request generation start. Rapid successive edits can coalesce intermediate generations.

The Request retains the five newest terminal Runs in `status.recentRunRefs`; older owned Runs and
their Candidates are garbage-collected. Metadata-only Request changes do not create a Run.

To repeat the search without changing its inputs, change `spec.rerun.reason`:

```bash
kubectl patch dgdr qwen-search -n inference --type merge \
  --patch '{"spec":{"rerun":{"reason":"repeat after catalog refresh"}}}'
```

Use a different reason for each rerun. Reapplying the same reason does not create a generation.
The reason is frozen into the replacement Run; this does not retry execution within an existing Run.

## Work with v1beta1 Clients

`v1beta1` and `v1beta2` represent different workflows. Conversion preserves the complete native
payload instead of attempting a semantic conversion:

- A native v1beta2 Request stores its fields directly under `spec`. A v1beta1 client sees that
  payload under `spec.v1beta2`.
- A native v1beta1 Request keeps its profiler fields directly under `spec`. A v1beta2 client sees
  that payload under `spec.v1beta1`.
- Native fields and the foreign-version carrier are mutually exclusive. The carrier is read-only
  through the foreign API version.

Use the native API version to modify a Request. Run and Candidate resources have no v1beta1 form.

## Clean Up

Delete the Request and its owned Runs and Candidates:

```bash
kubectl delete dgdr qwen-search -n inference
```

Independently created DGDs remain until you delete them:

```bash
kubectl delete dgd qwen-production -n inference
```

## Related Documentation

- [Auto Deployment Overview](overview.mdx)
- [Auto Deploy with DGDR v1beta1](auto-deploy-with-dgdr.md)
- [DynamoGraphDeployment Reference](../../reference/kubernetes-api/dynamo-graph-deployment.mdx)
- [Full Kubernetes API Reference](../../reference/kubernetes-api/full-api-reference.mdx#v1beta2-dynamographdeploymentrequest)
- [AISimulate Sweeper Overview](../../developer-guide/knowledge-base/modular-components/ai-simulate-experimental/sweeper-experimental/overview.md)
- [AISimulate Sweeper Configuration](../../developer-guide/knowledge-base/modular-components/ai-simulate-experimental/sweeper-experimental/configuration.md)
- [AISimulate Traffic](../../developer-guide/knowledge-base/modular-components/ai-simulate-experimental/sweeper-experimental/traffic.md)
- [AISimulate Optimization Goals](../../developer-guide/knowledge-base/modular-components/ai-simulate-experimental/sweeper-experimental/optimization-goals.md)
- [Dynamo AISimulate Integration](../../developer-guide/knowledge-base/modular-components/ai-simulate-experimental/sweeper-experimental/dynamo-integration.md)
