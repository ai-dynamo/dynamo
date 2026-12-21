---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Auto Deploy with DGDR
subtitle: Deploy a model by intent — describe the model, workload, and SLA targets, and let Dynamo profile your hardware and generate the DynamoGraphDeployment for you.
---

import { DeploymentPathSwitch } from "@/components/DeploymentPathSwitch";

<DeploymentPathSwitch />

A **DynamoGraphDeploymentRequest (DGDR)** is Dynamo's deploy-by-intent path. Instead of hand-authoring a [DynamoGraphDeployment (DGD)](../model-deployment/deploy-with-dgd.md) with explicit parallelism, replica counts, and resource limits, you describe *what* you want to run — model, backend, workload, and optional latency targets — and Dynamo's profiler analyzes your cluster's GPUs, selects a configuration, and generates the DGD that serves traffic.

This guide walks through authoring that request, starting from the smallest possible DGDR and layering on workload targets, search strategy, hardware sizing, model caching, runtime autoscaling, and review-before-deploy as you need them. Each step builds on the previous one. For the component relationships and guidance on choosing DGDR, see the [Auto Deployment overview](overview.mdx). For the full field table and lifecycle reference, see the [DGDR Reference](../../reference/kubernetes-api/dynamo-graph-deployment-request.mdx); for ready-to-copy manifests, see [DGDR Templates](../../recipes/kubernetes-templates/dgdr.mdx).

> [!NOTE]
> In a release installation, when you omit `spec.image`, the DGDR webhook selects
> `nvcr.io/nvidia/ai-dynamo/dynamo-planner:<operator-version>`. For a local
> operator build without a known version, set `spec.image` explicitly. Use the
> `dynamo-planner` image from the same release as the operator. For Dynamo
> releases earlier than 1.1.0, use the matching `dynamo-frontend` image. The
> generated Planner and backend images retain that registry and tag.

## Prerequisites

Before authoring a DGDR, make sure you have:

- A Kubernetes cluster with the **Dynamo Platform installed**, including the operator and profiler. See the [Installation Guide](../installation/install-dynamo.md).
- `kubectl` access to that cluster and a target namespace.
- GPU nodes the operator can discover (via DCGM or node labels). The operator auto-detects SKU, VRAM, and GPU count; you can override any of these (see [Step 4](#set-hardware-and-handle-large-or-multinode-models)).
- The [Hugging Face Secret](../../developer-guide/security/secure-deployment-guidelines.md#hugging-face-credentials) in the Request namespace. The profiling Job requires `hf-token-secret` with key `HF_TOKEN`. An empty value is sufficient for public models that are accessible anonymously. Generated workers and the Planner also reference this Secret.
- New to Dynamo on Kubernetes? Run one model end to end with the [Kubernetes Quickstart](../getting-started/quickstart.mdx) first.

For SLA-driven autoscaling, also install [Prometheus](../installation/install-dynamo.md#kube-prometheus-stack) before creating the DGDR (see [Step 6](#enable-the-planner-for-runtime-autoscaling)).

## How a DGDR is structured

A DGDR is a small intent document. The only required field is `model`; everything else has a default or is auto-detected. The profiler fills in the parts you leave out.

```yaml
apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeploymentRequest
metadata:
  name: my-model
spec:
  model: Qwen/Qwen3-0.6B          # HuggingFace model ID (required)
  backend: auto                   # auto | vllm | sglang | trtllm
  searchStrategy: rapid           # rapid (~30s, simulated) | thorough (2–4h, real GPU)
  autoApply: true                 # deploy the generated DGD automatically
  # workload: { ... }             # expected traffic shape (Step 2)
  # sla: { ... }                  # latency targets (Step 2)
  # hardware: { ... }             # override auto-detected GPUs (Step 4)
  # modelCache: { ... }           # mount cached weights (Step 5)
  # features: { planner: { ... } }# runtime autoscaling (Step 6)
  # overrides: { ... }            # customize the generated DGD (Step 7)
```

The steps below fill in these fields for progressively more demanding deployments. For the complete field reference and defaults, see the [DGDR Reference — Field Reference](../../reference/kubernetes-api/dynamo-graph-deployment-request.mdx#spec-reference).

<Steps toc={true} tocDepth={2}>

<Step title="Submit a minimal DGDR">

Start with the smallest request: a model. With `searchStrategy` and `autoApply` at their defaults, the profiler uses rapid simulation (~30 seconds, no GPUs consumed during profiling) and the operator deploys the result. In a release installation, the webhook selects the matching versioned Planner image.

```yaml
apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeploymentRequest
metadata:
  name: qwen-small
spec:
  model: Qwen/Qwen3-0.6B
```

Apply it and watch the request progress through its phases:

```bash
kubectl apply -f qwen-small.yaml -n <namespace>
kubectl get dgdr qwen-small -n <namespace> -w
```

The DGDR moves through `Pending` → `Profiling` → `Ready` → `Deploying` → `Deployed`. Once it reaches `Deployed`, the generated DGD is running. See [Monitor profiling and deployment](#monitor-profiling-and-deployment) for the full phase list and log commands.

> [!TIP]
> The generated DGD does **not** get an owner reference back to the DGDR. Deleting the DGDR leaves the DGD serving traffic. To tear everything down, delete both (see [Clean up](#clean-up)).

</Step>

<Step title="Describe your workload and SLA targets">

The profiler sizes the deployment against the traffic you expect and the latency you need. Provide a `workload` shape, and optionally `sla` targets, so the profiler optimizes for your case instead of the defaults.

```yaml
spec:
  model: meta-llama/Llama-3.1-8B-Instruct
  backend: vllm
  workload:
    isl: 4000          # average input sequence length (tokens)
    osl: 1000          # average output sequence length (tokens)
    requestRate: 10    # target requests per second
  sla:
    ttft: 500          # target Time To First Token (ms)
    itl: 50            # target Inter-Token Latency (ms)
```

| Field | Meaning | Default |
|---|---|---|
| `workload.isl` | Expected average input sequence length | `4000` |
| `workload.osl` | Expected average output sequence length | `1000` |
| `workload.requestRate` | Target requests per second | — |
| `workload.concurrency` | Target concurrent requests (alternative to `requestRate`) | — |
| `sla.ttft` | Target Time To First Token, ms | `2000` |
| `sla.itl` | Target Inter-Token Latency, ms | `30` |
| `sla.e2eLatency` | Target end-to-end latency, ms. **Cannot** be combined with `ttft`/`itl`. | — |

> [!NOTE]
> SLA targets shape which configuration the profiler selects. They are also what the [Planner](#enable-the-planner-for-runtime-autoscaling) drives toward at runtime. Set realistic targets — unreachable values push the profiler to its most expensive layout.

</Step>

<Step title="Choose a search strategy">

The `searchStrategy` field controls how the profiler explores configurations. The choice trades profiling time against how close to optimal you land.

**Rapid (default)** uses AIC-backed DynoSim-style performance modeling to search configurations without running real inference. Completes in ~30 seconds with no GPUs consumed during profiling.

```yaml
spec:
  searchStrategy: rapid
```

Use rapid when getting started, iterating quickly, or running in CI/CD — provided your GPU SKU is in the [Profiler support matrix](../../developer-guide/knowledge-base/modular-components/profiler/profiler-guide.md#support-matrix). If AIC does not support your model/hardware/backend combination, the profiler falls back to a naive memory-fit config that may not be optimal.

**Thorough** enumerates candidate parallelization configs, deploys each on real GPUs, and benchmarks them with AIPerf. Takes 2–4 hours and produces measured rather than simulated data.

```yaml
spec:
  searchStrategy: thorough
  backend: vllm      # must specify a concrete backend
```

Use thorough when tuning for production, when your hardware is not supported by AIC (for example PCIe GPUs), or when you need measured performance. It has constraints:

- **Disaggregated mode only** — thorough does not run aggregated configurations.
- **`backend: auto` is rejected** — specify `vllm`, `sglang`, or `trtllm`.
- **Requires GPU resources** — the profiler deploys real inference engines during profiling.

For the profiling algorithms, gate checks, and how to pick a mode, see the [Profiler Guide](../../developer-guide/knowledge-base/modular-components/profiler/profiler-guide.md).

</Step>

<Step title="Set hardware and handle large or multinode models">

The operator auto-detects GPU SKU, VRAM, and count (capped at 32). Override any of these under `hardware` when auto-detection is wrong or you want the profiler to consider more GPUs.

```yaml
spec:
  hardware:
    gpuSku: h200_sxm   # lowercase underscore format
    totalGpus: 64      # raise above the 32-GPU auto-detect cap
    numGpusPerNode: 8
```

GPU SKUs use **lowercase underscore format** (`h100_sxm`, not `H100-SXM5-80GB`). For the full list of accepted values and the PCIe-support caveat, see the [DGDR Reference — SKU Format](../../reference/kubernetes-api/dynamo-graph-deployment-request.mdx#sku-format).

**Large and MoE models that span nodes.** When a model needs more GPUs than one node provides, the deployment requires a multinode orchestrator such as Grove or LWS, with gang scheduling strongly recommended. See [Multinode Orchestration](../installation/multinode-orchestration.md) for installation prerequisites.


For **Mixture-of-Experts (MoE)** models (DeepSeek-R1, Qwen3-MoE), use **SGLang** for full support — vLLM and TensorRT-LLM have partial MoE support still under development. The profiler sweeps MoE models across up to **4 nodes**; beyond that, it selects the best config within range and you may need to adjust replica counts manually. See the [Profiler support matrix](../../developer-guide/knowledge-base/modular-components/profiler/profiler-guide.md#support-matrix).

> [!NOTE]
> DGDR does not expose `multinode.nodeCount`. `hardware.totalGpus` sets the
> overall profiling and deployment budget, while `hardware.numGpusPerNode`
> describes per-node capacity. After selecting each worker's parallelism, the
> profiler sets the generated DGD's `multinode.nodeCount` to the per-instance GPU
> count divided by `numGpusPerNode`, rounded up. It omits multinode configuration
> when the worker fits on one node.

</Step>

<Step title="Cache model weights">

By default the profiling job and every generated worker pod download the model from HuggingFace. For large models (>70B) this is slow, and many replicas hit HuggingFace rate limits. Point `modelCache` at a pre-populated `ReadWriteMany` PVC so weights load from shared storage instead.

```yaml
spec:
  model: meta-llama/Llama-3.1-70B-Instruct
  modelCache:
    pvcName: model-cache
    pvcMountPath: /home/dynamo/.cache/huggingface
    pvcModelPath: hub/models--meta-llama--Llama-3.1-70B-Instruct/snapshots/<commit-hash>
```

The operator mounts the PVC read-only into the profiling job and passes it through to the generated DGD, so both profiling and serving use the cached weights.

`pvcModelPath` must be the HuggingFace snapshot path inside the PVC: `hub/models--<org>--<model>/snapshots/<commit-hash>`. Substitute `/` with `--` in the model ID, and replace `<commit-hash>` with the actual snapshot revision.

**Setup:** create a `ReadWriteMany` PVC ([Installation Guide — Shared Storage](../installation/install-dynamo.md#shared-storage-for-model-caching)), run a one-time download Job to populate it, then reference it here. See the [Model Storage Overview](../installation/model-storage/overview.md) to choose a storage backend.

For gated models, create the [Hugging Face Secret](../../developer-guide/security/secure-deployment-guidelines.md#hugging-face-credentials)
that the profiler, generated workers, and generated Planner read.

The generated Planner references the secret as optional, so it still starts in a namespace without it.

### Cache AISim performance data

The profiler's rapid search, the generated Planner, and generated mocker workers use AISim performance tables. The first process in each Pod that needs them downloads about 250 MiB from the Hugging Face dataset `ai-dynamo/aisim-data`, at the revision the image's AISim release pins, and writes about 250 MiB more of composed tables next to the download. By default this cache lives in the container filesystem, so every new Pod downloads again. Without Hugging Face access and without the tables, the Planner exits with `MissingDataError`.

To keep one cache for the profiler and the Planner, create a `ReadWriteMany` PVC that the container user can write to, then mount it through `spec.overrides`:

```yaml
spec:
  model: Qwen/Qwen3-8B
  backend: vllm
  features:
    planner:
      mode: disagg
      backend: vllm
      optimization_target: sla
  overrides:
    profilingJob:
      template:
        spec:
          volumes:
          - name: aisim-cache
            persistentVolumeClaim:
              claimName: aisim-cache
          containers:
          - name: profiler
            env:
            - name: AISIM_DATA_CACHE
              value: /aisim-cache/aisim
            - name: HF_HOME
              value: /aisim-cache/huggingface
            volumeMounts:
            - name: aisim-cache
              mountPath: /aisim-cache
    dgd:
      apiVersion: nvidia.com/v1beta1
      kind: DynamoGraphDeployment
      spec:
        components:
        - name: Planner
          podTemplate:
            spec:
              volumes:
              - name: aisim-cache
                persistentVolumeClaim:
                  claimName: aisim-cache
              containers:
              - name: main
                env:
                - name: AISIM_DATA_CACHE
                  value: /aisim-cache/aisim
                - name: AISIM_DATA_OFFLINE
                  value: "1"
                volumeMounts:
                - name: aisim-cache
                  mountPath: /aisim-cache
```

- `AISIM_DATA_CACHE` is the AISim cache, for the profiler, the Planner, and mocker workers. It holds the AISim dataset, the composed tables, and, under `model-configs/`, the model files that AISim reads, each pinned to one Hugging Face commit. It must be writable.
- `HF_HOME` is the standard Hugging Face Hub cache. It is set on the profiler, and on mocker workers if you share the cache with them. It keeps the model metadata that these processes read with Hugging Face clients, such as `config.json` and `tokenizer.json`, so later runs reuse it. The Planner does not read `HF_HOME`, so the Planner override does not set it.
- The profiler keeps Hugging Face access and the token, so it fills the AISim cache on its first run. The Planner starts after profiling, so with `AISIM_DATA_OFFLINE=1` it reads the AISim tables from the cache and makes no AISim table download. Leave `AISIM_DATA_OFFLINE` out while the cache is still empty. With AISim `0.15.0` and `AISIM_DATA_OFFLINE=1`, AISim also reads the model's config only from `AISIM_DATA_CACHE/model-configs`. An online profiling run writes it there; to run offline from the start, pre-seed it as shown under **Pre-seed the cache**.
- Add the variables and volumes through `env` and `volumes`, which merge with the generated lists by `name`. Do not set `envFrom` in the override: it replaces the generated list, which holds the Hugging Face secret reference.
- To share the cache with generated mocker workers, add the same volume, the AISim variables, and `HF_HOME` to their components. A mocker worker reads the model's `config.json` and tokenizer from `HF_HOME`, and finds them there without a download when the cache holds them. Without `HF_HOME`, it looks in its default Hub cache and tries to download the files. `HF_HUB_CACHE` takes precedence over `HF_HOME`; leave `HF_HUB_CACHE` and the Hugging Face CLI's legacy `HUGGINGFACE_HUB_CACHE` alias unset in the seed Job and workers, or set both to `/aisim-cache/huggingface/hub` on the mounted PVC.

> [!WARNING]
> The `Planner` entry in `overrides.dgd` works only when the profiler applies the
> override to the final DGD alone, as in the default `rapid` search. With
> `searchStrategy: thorough`, or with `features.planner.pre_deployment_sweeping_mode: thorough`
> together with `enable_throughput_scaling` or `features.mocker.enabled`, the profiler also applies
> `overrides.dgd` to the DGDs it benchmarks before it adds the Planner, and profiling fails
> with `override target "Planner" is not present in the generated blueprint`. In those
> cases keep only the `profilingJob` part, set `autoApply: false`, and add the Planner
> volume and variables to the generated DGD before you apply it (see
> [Review the generated DGD](#review-the-generated-dgd)).

**Pre-seed the cache.** When the Planner can't reach Hugging Face, run this Job once in the PVC's namespace on a node or under a network policy that does allow Hugging Face egress, or copy a pre-filled cache into the PVC from outside the cluster. Use the same `dynamo-planner` image as the DGDR: AISim names the composed tables after the files packaged in the image, so another image may compose them again.

Run `pip show aisim` in that image before applying the Job. If it shows
`0.15.0.dev202612010000000115`, leave out the `aisim data fetch` line; see the
version note below for that pin's offline model requirements.

```yaml
apiVersion: batch/v1
kind: Job
metadata:
  name: aisim-cache-seed
spec:
  backoffLimit: 2
  template:
    spec:
      restartPolicy: Never
      containers:
      - name: seed
        image: nvcr.io/nvidia/ai-dynamo/dynamo-planner:<operator-version>
        command: ["/bin/sh", "-c"]
        args:
        - |
          set -e
          python3 -c "from aisim_core.data.default_systems import op_latency_pin, default_systems_path; print(op_latency_pin()); print(default_systems_path())"
          hf download Qwen/Qwen3-8B --include config.json generation_config.json tokenizer.json tokenizer_config.json tiktoken.model "*.tiktoken"
          aisim data fetch --category model-config --model Qwen/Qwen3-8B
        env:
        - name: AISIM_DATA_CACHE
          value: /aisim-cache/aisim
        - name: HF_HOME
          value: /aisim-cache/huggingface
        envFrom:
        - secretRef:
            name: hf-token-secret
        volumeMounts:
        - name: aisim-cache
          mountPath: /aisim-cache
      volumes:
      - name: aisim-cache
        persistentVolumeClaim:
          claimName: aisim-cache
```

- `op_latency_pin()` prints the dataset repository and the commit that the image's AISim release pins. `default_systems_path()` downloads that revision into `AISIM_DATA_CACHE`, under `ai-dynamo__aisim-data/<commit>`, and composes the tables that the Planner reads. `aisim data fetch --category op-latency` downloads the same revision without composing the tables.
- `hf download` writes the model metadata into `HF_HOME`, the standard Hugging Face Hub cache, for Hugging Face clients in the profiler and mocker workers. AISim does not read this copy.
- `aisim data fetch --category model-config` stores the model's files and their pinned commit in `AISIM_DATA_CACHE/model-configs`. AISim `0.15.0`, in Dynamo `1.8.0` images, ships no model configs. With that version and `AISIM_DATA_OFFLINE=1`, the profiler's rapid search, the Planner, and mocker workers read the model config only from this cache. Without it they fail with `ModelFileMissingError`, saying the model's `config.json` has no pinned commit in the AISim data cache. `hf download` alone does not fill this cache.
- Replace `Qwen/Qwen3-8B` with your model, and run both commands for every Hugging Face model ID that runs offline: the served model, and the draft model if you use speculative decoding.
- If you already have a copy of the dataset revision, mount it and set `AISIM_OP_LATENCY_LOCAL` to its directory instead. `AISIM_DATA_CACHE` must still be writable.

> [!NOTE]
> The steps above are for AISim `0.15.0`. To see the AISim version in an image, run
> `pip show aisim`. Images that pin the older AISim `0.15.0.dev202612010000000115`
> read model configs differently:
>
> - That version has no `model-config` category, so the `aisim data fetch` line fails
>   the Job. Leave that line out.
> - For the models in `DefaultHFModels`, that version reads the `config.json` that
>   ships inside its package, under `aisim_core/model_configs/`. No fetch is needed
>   for these models offline. To check a model, run
>   `python3 -c "from aisim_core.sdk.common import DefaultHFModels; print('<model>' in DefaultHFModels)"`
>   in the image.
> - For any other model, that version downloads `config.json` from Hugging Face, even
>   with `AISIM_DATA_OFFLINE=1` and `HF_HUB_OFFLINE=1`. The profiler, the Planner, and
>   mocker workers then need Hugging Face access.

</Step>

<Step title="Enable the Planner for runtime autoscaling">

For a complete first deployment with a GPU budget and verification commands, follow
[Get Started with Planner](planner-get-started.mdx).

The **Planner** provides runtime autoscaling: it adjusts worker replica counts as traffic changes, in aggregated deployments and, with prefill and decode scaled separately, in disaggregated ones. Its default target scales on engine load; TTFT and ITL targets (`ttft_ms`, `itl_ms`) apply only with `optimization_target: sla` (see [Choose a Planner Mode](../../developer-guide/knowledge-base/modular-components/planner/choose-planner-mode.md)). Enable it by setting `features.planner` to a PlannerConfig; DGDR passes the object through to the Planner service and generates Planner support in the final DGD.

```yaml
spec:
  model: Qwen/Qwen3-0.6B
  backend: vllm
  features:
    planner:
      mode: disagg
      backend: vllm
  sla:
    ttft: 500
    itl: 50
```

To evaluate Planner recommendations without applying scaling changes, add `advisory: true` to the same object.

```yaml
spec:
  features:
    planner:
      mode: disagg
      backend: vllm
      advisory: true
```

The Planner's `sla` optimization target reads live TTFT/ITL from Prometheus, so install [Prometheus](../installation/install-dynamo.md#kube-prometheus-stack) before creating the DGDR if you want SLA-driven scaling. The `throughput` and `latency` modes use internal queue-depth signals and work without Prometheus. For scaling modes and the full PlannerConfig field reference, see the [Planner Guide](../../developer-guide/knowledge-base/modular-components/planner/planner-guide.md).

> [!NOTE]
> `features.planner` is the PlannerConfig object itself; it does not use an
> `enabled` wrapper. The DGDR API passes the object through without field-level
> validation. The profiler copies it, adds GPU counts from the selected
> configuration, and propagates explicit DGDR latency targets unless
> `features.planner.ttft_ms` or `features.planner.itl_ms` overrides them. It then
> writes the reconciled object to `planner_config.json` in a ConfigMap, mounts the
> file into the generated Planner service, and starts the service with `--config`.
> For non-advisory operation, it also enables scaling adapters on the worker
> services selected by `mode`.

</Step>

<Step title="Review the generated DGD">

For production, inspect the generated DGD before it deploys. Set `autoApply: false` so the DGDR stops at `Ready` and stores the config instead of deploying it.

```yaml
spec:
  autoApply: false
```

After profiling completes, extract, review, and apply the DGD yourself:

```bash
kubectl get dgdr my-model -n <namespace> \
  -o jsonpath='{.status.profilingResults.selectedConfig}' > my-dgd.yaml
# Review and edit my-dgd.yaml, then:
kubectl apply -f my-dgd.yaml -n <namespace>
```

While `autoApply` is disabled, you may set or change
`runtimeVersionOverride` during `Profiling` or `Ready`. To have the operator
deploy the reviewed snapshot, enable `autoApply`:

```bash
kubectl patch dgdr my-model -n <namespace> --type=merge \
  -p '{"spec":{"runtimeVersionOverride":"1.8.0"}}'
kubectl patch dgdr my-model -n <namespace> --type=merge \
  -p '{"spec":{"autoApply":true}}'
```

You may also set or change the override in the update that enables
`autoApply`. The operator applies the current value to the new DGD without
changing the stored snapshot.

</Step>

</Steps>

## Monitor profiling and deployment

A DGDR progresses through these phases. Profiling failures are terminal — they are not retried (`backoffLimit: 0`).

| Phase | What is happening |
|---|---|
| `Pending` | Spec validated; operator is discovering GPU hardware and preparing the profiling job |
| `Profiling` | Profiling job running (sub-phases: `Initializing`, `SweepingPrefill`, `SweepingDecode`, `SelectingConfig`, `BuildingCurves`, `GeneratingDGD`, `Done`) |
| `Ready` | Profiling complete; config stored in `.status.profilingResults.selectedConfig`. Waits for manual application or for `autoApply` to be enabled. |
| `Deploying` | Creating the DGD (only when `autoApply: true`) |
| `Deployed` | DGD is running and healthy |
| `Failed` | Unrecoverable error — check events and conditions |

Watch progress and read profiling logs:

```bash
NAMESPACE=your-namespace

# Watch phase transitions
kubectl get dgdr my-model -n "$NAMESPACE" -w

# Detailed status, conditions, and events
kubectl describe dgdr my-model -n "$NAMESPACE"

# Current profiling sub-phase
kubectl get dgdr my-model -n "$NAMESPACE" -o jsonpath='{.status.profilingPhase}'

# Profiling job logs
PROFILING_JOB=$(kubectl get dgdr my-model -n "$NAMESPACE" -o jsonpath='{.status.profilingJobName}')
kubectl logs -f "job/${PROFILING_JOB}" -c profiler -n "$NAMESPACE"
```

For the full lifecycle, conditions, and monitoring command reference, see [DGDR Reference — Lifecycle](../../reference/kubernetes-api/dynamo-graph-deployment-request.mdx#lifecycle).

## Troubleshoot

| Symptom | Cause and fix |
|---|---|
| **OOM during profiling or serving** | The model doesn't fit in GPU memory at the selected TP. Raise `hardware.totalGpus`; edge cases (long context, KV overhead) need more than the minimum. |
| **Profiler ignores extra GPUs** | Auto-detection caps at 32. Set `hardware.totalGpus` explicitly. |
| **Profiling job won't schedule** | GPU nodes are tainted. Add tolerations through `overrides.profilingJob`. |
| **Spec edits rejected** | The DGDR spec is immutable once it enters `Profiling`, except that a request with `autoApply: false` may set or change `runtimeVersionOverride` during `Profiling` or `Ready`. In `Ready`, it may also enable `autoApply`. Delete and recreate the DGDR for other changes. |
| **Multinode deployment errors out** | Grove or LWS is missing. See [Multinode Orchestration](../installation/multinode-orchestration.md). |

### Profiling Job Fails to Schedule

GPU nodes commonly use taints. Add the required tolerations to the generated profiling Job through
`overrides.profilingJob`:

```yaml
spec:
  overrides:
    profilingJob:
      template:
        spec:
          containers: []
          tolerations:
            - key: nvidia.com/gpu
              operator: Exists
              effect: NoSchedule
```

The empty `containers` list is a required placeholder. The operator merges the override into the
container configuration it generates for the profiling Job.

## Clean up

Deleting the DGDR does **not** delete the DGD it created — the DGD persists so it can keep serving. To remove both:

```bash
kubectl delete dgdr my-model -n <namespace>
kubectl delete dgd my-model-dgd -n <namespace>
```

> [!NOTE]
> By default, the generated DGD is named `<dgdr-name>-dgd`. An explicit
> `spec.overrides.dgd.metadata.name` replaces that default. To look up the DGD, run
> `kubectl get dgd -n <namespace> -l dgdr.nvidia.com/name=my-model`. The selected
> name is also recorded in `.status.dgdName`.

## Optional: Customize the generated DGD

Use `spec.overrides.dgd` when the generated DGD needs a field that DGDR does not expose directly.
Provide a partial `nvidia.com/v1beta1` DGD. DGDR merges matching components, containers, and
environment variables by `name` after profiling selects a configuration.

For example, enable KV-aware routing on the generated `Frontend` component:

```yaml
spec:
  model: Qwen/Qwen3-0.6B
  backend: vllm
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
                env:
                - name: DYN_ROUTER_MODE
                  value: kv
```

Add overrides before profiling starts, using the exact, case-sensitive component names generated
for the selected backend and topology. To discover the names for a specific Dynamo release:

1. Create a temporary DGDR with `autoApply: false` and without component overrides.
2. Wait for the DGDR to reach the `Ready` phase, then list the generated names:

```bash
kubectl get dgdr <name> -n <namespace> \
  -o jsonpath='{range .status.profilingResults.selectedConfig.spec.components[*]}{.name}{"\n"}{end}'
```

3. Delete the temporary DGDR, then create the final DGDR with overrides that use those names.

The DGDR spec becomes immutable after profiling starts, so you cannot add or change overrides on
the temporary resource. An override can modify only components already present in the generated
DGD; it cannot add a new worker, EPP, or other topology component. See
[Generated component names](../../reference/kubernetes-api/dynamo-graph-deployment-request.mdx#generated-component-names)
for the current profiler names by backend and topology.

> [!IMPORTANT]
> Older overrides used the `nvidia.com/v1alpha1` DGD shape. They remain supported for compatibility,
> but their merge behavior differs: `spec.services` entries merge by service name, and worker
> `extraPodSpec.mainContainer.args` values append to the generated arguments. In `v1beta1`, map lists
> such as components, containers, and environment variables merge by `name`, while atomic lists such
> as graph-level `spec.env` and container `args` replace the generated list. Use `v1beta1` for new
> overrides. Include the complete desired argument list for replacement, or use the append modifier
> described below.

For example, append KV routing flags to the generated frontend arguments:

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

To add flags to a container with explicit generated arguments, set `$patch.args` to `append` on that
named container. The override helper combines the argument lists before returning the final DGD and
removes the `$patch` directive. The append modifier supports only `args: append`, requires a
non-empty argument list, and fails when the generated DGD does not contain the target container or
the target does not define `args`. Without `$patch`, specifying `args` retains the standard
replacement behavior and requires the complete desired argument list.

For the complete merge, metadata, and validation rules, see
[DGDR Reference — Generated DGD overrides](../../reference/kubernetes-api/dynamo-graph-deployment-request.mdx#generated-dgd-overrides).

### Profiling job overrides and the trust boundary

`spec.overrides.profilingJob` accepts a partial Kubernetes `JobSpec` that the operator merges
into the profiling Job it launches (for example, to add tolerations or adjust resources). Because
the operator creates that Job on your behalf, treat this the way Kubernetes treats any
workload-creation API:

> [!IMPORTANT]
> Any principal that can create workloads in a namespace where Dynamo runs — a `Pod` directly, or
> any resource that creates Pods (`Job`, `Deployment`, `DynamoGraphDeploymentRequest`, …) — is
> inside that namespace's trust boundary: it can run code with the Secrets and ServiceAccount
> tokens mounted in that namespace. Creating a DGDR is one such path and is no more privileged than
> creating a `Job` or `Pod` there — including through `overrides.profilingJob`. This is by design
> and matches how Kubernetes treats every Pod-spawning resource.
>
> Enforce Pod security **centrally on the resulting Pods** with
> [Pod Security Admission](https://kubernetes.io/docs/concepts/security/pod-security-admission/)
> (and any admission webhooks), which applies the full
> [Pod Security Standards](https://kubernetes.io/docs/concepts/security/pod-security-standards/) —
> not only `securityContext` fields but also `privileged`, host namespaces, `hostPath` volumes, and
> host ports. PSA applies no policy until you label the namespace — set
> `pod-security.kubernetes.io/enforce: <level>` (plus the matching `audit`/`warn` labels) on every
> namespace where Dynamo runs, exactly as you would for any workload. The operator does not
> re-implement those checks.
>
> Dynamo's operator-generated workloads — including the DGDR profiling Job — satisfy the **`baseline`**
> standard. Enforce **`baseline`** to block the privileged-container, host-namespace, host-device, and
> `hostPath` escalation paths while keeping Dynamo running.
>
> PSA governs a Pod's security *posture*, not its *identity*: `overrides.profilingJob` can set the
> Job's `serviceAccountName` and `automountServiceAccountToken`, and those are bounded by RBAC and
> namespace membership, not by PSA — the same authority any Pod author in the namespace already has.
> So grant `create`/`update` on DGDRs — and on workload resources generally — only to principals you
> would trust to create Pods in that namespace, and use namespaces as the tenancy boundary — see
> [Kubernetes RBAC good practices](https://kubernetes.io/docs/concepts/security/rbac-good-practices/#workload-creation).

The profiling Job object always remains in the DGDR's own namespace and overrides cannot relocate
it — but namespace containment is not node or cross-tenant isolation. If admission permits
privileged containers, host namespaces, host devices, or `hostPath` mounts, a DGDR creator can
obtain those capabilities through the operator, exactly as any Pod author in the namespace could.
Enforcing `baseline` non-exempt on every resulting Pod closes those paths; use namespaces as the
tenancy boundary for anything stronger.

## Next steps

| Goal | Guide |
|---|---|
| Copy-ready DGDR manifests | [DGDR Templates](../../recipes/kubernetes-templates/dgdr.mdx), [Profiler Examples](../../developer-guide/knowledge-base/modular-components/profiler/profiler-examples.md) |
| Full field table and lifecycle | [DGDR Reference](../../reference/kubernetes-api/dynamo-graph-deployment-request.mdx) |
| Author the deployment by hand instead | [DGD Guide](../model-deployment/deploy-with-dgd.md) |
| Profiling algorithms and modes | [Profiler Guide](../../developer-guide/knowledge-base/modular-components/profiler/profiler-guide.md) |
| Runtime autoscaling details | [Planner Guide](../../developer-guide/knowledge-base/modular-components/planner/planner-guide.md) |
| Full CRD reference | [API Reference](../../reference/kubernetes-api/full-api-reference.mdx) |
