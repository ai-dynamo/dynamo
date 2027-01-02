---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Search Deployment Configurations with DGDR v1beta2
subtitle: Run an AISimulate-backed deployment search, inspect immutable runs and candidates, and create a DynamoGraphDeployment from a result
---

import { DeploymentPathSwitch } from "@/components/DeploymentPathSwitch";

<DeploymentPathSwitch />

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

## Authenticate to Hugging Face

For a gated model or to authenticate dataset downloads, create the
[Hugging Face Secret](../../developer-guide/security/secure-deployment-guidelines.md#hugging-face-credentials)
in the Request namespace before you start the search.

By default, new Run Jobs read `hf-token-secret` key `HF_TOKEN` as an optional
environment variable in the AISimulate container. If the Secret or key is missing,
AISimulate can make anonymous requests. Set `spec.aisim.huggingFaceToken` to
[use a different Secret key](#run-a-search-in-a-restricted-network). The explicitly
selected Secret and key must exist. The publisher has its own Kubernetes credentials.

Dynamo replaces generated, unprefixed whole-Secret imports of `hf-token-secret`
with that same optional `HF_TOKEN` key reference after applying the
[DGD override](#customize-the-candidate-dgd). An explicit `HF_TOKEN` binding or
container `envFrom` override takes precedence. If a container needs other keys
from the Secret, give those keys their own references in the override. Before
creating a DGD in another namespace, provision its credential there as well.
Existing Run Jobs and published Candidates keep their original configuration.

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

## Run a Search in a Restricted Network

The search reads two kinds of data from Hugging Face:

- **Operation data.** The measured operation-latency tables in the `ai-dynamo/aisim-data`
  dataset. The AISimulate release in the planner image pins one dataset revision. A Run downloads
  every table of that revision, several thousand files, before it evaluates a Candidate. Without a
  cache, every Run downloads them again.
- **Model metadata.** The model's `config.json`, and its `hf_quant_config.json` when it has one.
  AISimulate bundles these files for many public models, including the Qwen3 family. For other
  models it downloads them from Hugging Face in every Run and does not cache them.

When the Run Job cannot reach Hugging Face, or Hugging Face rate-limits it with HTTP 429, the
AISimulate container fails and the Run ends with reason `SearchFailed`. Two optional fields under
`spec.aisim` help:

```yaml
spec:
  aisim:
    huggingFaceToken:
      name: hf-search-token
      key: HF_TOKEN
    dataCache:
      persistentVolumeClaim:
        claimName: aisim-data-cache
```

`huggingFaceToken` names a Secret key in the Request namespace. The Run Job passes it to the
AISimulate container only, as `HF_TOKEN`. AISimulate sends it with every Hugging Face download,
which raises the rate limits and allows gated models. Use a read-only token. The Secret must exist:
until it does, the container waits with `CreateContainerConfigError`. The Run stays in phase
`Running`, with condition reason `ContainerWaiting` and `CreateContainerConfigError` in its
message.

```bash
kubectl create secret generic hf-search-token -n inference --from-literal=HF_TOKEN=<read-only-token>
```

`dataCache.persistentVolumeClaim` names a claim in the Request namespace. The Run Job mounts the
whole claim at `/var/cache/aisim` into the AISimulate container only and sets `AISIM_DATA_CACHE` to
that path. The cache holds the operation data, not model metadata. The operator does not create
or seed the claim. When the claim does not exist or cannot be mounted, the Run's pod stays
`Pending` and the Run does not finish; the pod's events say why. The container runs as UID 1000
and the pod sets no `fsGroup`, so UID 1000 must be able to read the claim, and to write it unless
the mount is read-only. A new volume's root directory often belongs to root with mode `0755`; in
that case make UID 1000 its owner once, for example with `chown 1000 <mount path>` from a Pod
that runs as root, before you seed it or attach it writable.

Keep one writer per dataset revision until the cache is warm. AISimulate can remove a cached
file before replacing it, so two Runs populating the same revision can interrupt each other's
verification. Let one seed Pod or Run finish before starting other Runs that use that revision.
Once the cache is warm, concurrent Runs can read it when the claim's access mode allows it,
for example `ReadWriteMany`. Repeat this sequence after a planner image upgrade that pins a new
dataset revision.

Choose one of two ways to use the cache:

- **Writable cache (default).** The first Run with Hugging Face access downloads the operation
  data into the claim. Later Runs read it and make no operation-data download, even with Hugging
  Face blocked. After a planner image upgrade that pins a new dataset revision, the next Run
  downloads that revision once; wait for it to finish before starting other Runs for that revision.
- **Read-only cache.** Set `readOnly: true`. The Run Job mounts the claim read-only and sets
  `AISIM_DATA_OFFLINE=1`, so AISimulate never downloads operation data and fails when the cache is
  incomplete. The claim must hold the data that the operator's configured planner image builds.
  Seed it with that same image, and seed it again after each planner image upgrade.

To seed a claim, run the planner image once where Hugging Face is reachable, with the claim
mounted read-write. Keep `runAsUser: 1000` and `runAsNonRoot: true`: the generated AISimulate
Run also uses UID 1000, so it can read files that the seed process makes readable only by their
owner, including through a read-only mount. Apply any additional security settings required by
your namespace's Pod policy. The command builds the same cache that a Run reads:

```yaml
apiVersion: v1
kind: Pod
metadata:
  name: seed-aisim-data-cache
  namespace: inference
spec:
  restartPolicy: Never
  securityContext:
    runAsUser: 1000
    runAsNonRoot: true
  containers:
  - name: seed
    image: <the planner image configured for the operator>
    command: ["python3", "-c"]
    args:
    - from aisim_core.data.default_systems import default_systems_path; print(default_systems_path())
    env:
    - name: AISIM_DATA_CACHE
      value: /var/cache/aisim
    - name: HF_TOKEN
      valueFrom:
        secretKeyRef:
          name: hf-search-token
          key: HF_TOKEN
    volumeMounts:
    - name: cache
      mountPath: /var/cache/aisim
  volumes:
  - name: cache
    persistentVolumeClaim:
      claimName: aisim-data-cache
```

For a model whose metadata AISimulate does not bundle, the Run Job still needs to reach
`huggingface.co` to read the model's configuration files. A cache cannot replace that access.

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

With client-side `kubectl apply`, use `{"$null": true}` to delete a field because that client removes native nulls. `kubectl create` and server-side apply preserve native nulls; see the [DGDR API reference](../../reference/kubernetes-api/dynamo-graph-deployment-request.mdx).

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

## Customize the Candidate DGD

Reusing a recipe requires mapping its modeled settings to search inputs and its deployment customizations to `spec.overrides.dgd`; DGDR does not import the recipe as an evaluated baseline.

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
kubectl get dgdrrun "$RUN" -n inference -o json \
  | jq -e 'if .status.phase == "Succeeded" then .status.phase
           else error("Run did not succeed: " + (.status.phase // "Unknown")) end'
```

Continue only when this check succeeds. A successful Run can contain invalid Candidates; choose a `Valid=True` result from `status.candidateRefs`:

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

Review the manifest's images, Secret and PVC references, GPU placement, and networking against the target cluster. Select any labels and annotations intended for the independent DGD, then create it:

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
- [AISimulate Sweeper Overview](../../developer-guide/knowledge-base/modular-components/ai-simulate-experimental/overview.md#sweeper)
- [AISimulate Sweeper Configuration](../../developer-guide/knowledge-base/modular-components/ai-simulate-experimental/sweeper-experimental/configuration.md)
- [AISimulate Traffic](../../developer-guide/knowledge-base/modular-components/ai-simulate-experimental/sweeper-experimental/traffic.md)
- [AISimulate Optimization Goals](../../developer-guide/knowledge-base/modular-components/ai-simulate-experimental/sweeper-experimental/optimization-goals.md)
- [Dynamo AISimulate Integration](../../developer-guide/knowledge-base/modular-components/ai-simulate-experimental/sweeper-experimental/dynamo-integration.md)
