---
# SPDX-FileCopyrightText: Copyright (c) 2025-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Deploy with DGD
subtitle: Author a DynamoGraphDeployment spec step by step — choose a model and backend, size parallelism for your hardware, then apply it and send requests.
---

import { DeploymentPathSwitch } from "@/components/DeploymentPathSwitch";

<DeploymentPathSwitch />

A **DynamoGraphDeployment (DGD)** is the Kubernetes Custom Resource (CRD) that describes how to deploy a model with Dynamo. You write the spec, `kubectl apply` it, and the Dynamo operator reconciles it into the running pods, services, and scheduling resources that serve your model. One DGD describes one inference graph: a Frontend plus one or more workers.

This guide walks through authoring that spec end to end: choose a model, pick a backend, choose aggregated or disaggregated serving, size the topology and parallelism for your hardware, then apply the deployment and send it a request. Each step fills in more of a single DGD spec. Environment-specific values — namespace, runtime image, HuggingFace token — stay in shell variables and are filled into the spec at apply time with `envsubst`, so the same YAML file moves between clusters unchanged.

The examples use the `nvidia.com/v1beta1` API: `spec.components` is a list, and each component carries a standard Kubernetes `podTemplate`. (The older `nvidia.com/v1alpha1` API used a `spec.services` map with `extraPodSpec`; the operator still serves it and converts between the two.)

The examples run in-process workers. For workers that run as a sidecar beside a stock engine image, see [Sidecar Backends](../../developer-guide/knowledge-base/concepts/system-architecture/sidecar-backends.mdx).

## Prerequisites

Before authoring a DGD, make sure you have:

- A Kubernetes cluster with the **Dynamo Platform installed**. See the [Installation Guide](../installation/install-dynamo.md).
- `kubectl` access to that cluster and a target namespace.
- A **HuggingFace token** for gated or rate-limited models (you create the Secret in step 1).
- New to Dynamo on Kubernetes? Run one model end to end with the [Kubernetes Quickstart](../getting-started/quickstart.mdx) first, then come back here to author your own spec.

For the concepts behind the CRDs and the operator, see the [Model Deployment](introduction.mdx) and the [API Reference](../../reference/kubernetes-api/full-api-reference.mdx).

## How a DGD is structured

Every DGD has the same top-level shape. `spec.components` is a list, where each entry is one Dynamo component with a stable `name` and a `type`:

```yaml
apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeployment
metadata:
  name: my-deployment
spec:
  components:
  - name: Frontend        # the OpenAI-compatible API gateway
    type: frontend
    # ...
  - name: MyWorker        # one or more inference workers
    type: worker
    # ...
```

- `type: frontend` is the HTTP entry point — see [Frontend](../../developer-guide/knowledge-base/modular-components/frontend/overview.md).
- `type: worker` runs the inference engine (vLLM, SGLang, or TensorRT-LLM).
- Per-component fields you will use most: `replicas`, `multinode`, `sharedMemorySize`, and `podTemplate` — a standard Kubernetes [PodTemplateSpec](https://kubernetes.io/docs/reference/generated/kubernetes-api/v1.28/#podtemplatespec-v1-core). The operator injects its defaults into the container named `main` inside `podTemplate.spec.containers`, where you set the `image`, the `command`/`args` that launch the engine, `resources` (CPU/memory/GPU), `envFrom`, `env`, and `volumeMounts`.

> [!NOTE]
> Environment variable order affects references and overrides. Review the
> [environment variable order](#environment-variable-order) before setting DGD-level or component
> environment variables.

For every backend, a component's `name` is its stable identifier within the DGD. The operator
uses that name to derive Kubernetes resource names and sets it on the
`nvidia.com/dynamo-component` label. Keep the name consistent anywhere commands, selectors, scaling
resources, or overrides refer to that component; renaming it changes those references.

The steps below fill in these fields, building one spec from a model to a running deployment.

<Steps toc={true} tocDepth={2}>

<Step title="Choose your model">

Pick the model you want to serve from HuggingFace. This guide uses **Qwen3-32B** as the running example; substitute your own anywhere you see it.

A few values change per environment — the target namespace, the runtime image, and your HuggingFace token. Rather than hard-code them, keep them in shell variables and fill them into the spec at apply time with `envsubst` (from the `gettext` package). Export the two you know now — you pick the image in the next step:

```bash
export NAMESPACE=your-namespace
export HF_TOKEN=hf_xxxxxxxx                 # your HuggingFace token
```

For gated or rate-limited models, create the [Hugging Face Secret](../../developer-guide/security/secure-deployment-guidelines.md#hugging-face-credentials) in your namespace. If you have the token in `$HF_TOKEN`, use the following command.

```bash
kubectl create secret generic hf-token-secret \
  --from-literal=HF_TOKEN=${HF_TOKEN} \
  -n ${NAMESPACE}
```

Start the spec with a Frontend and one worker. The `${NAMESPACE}` and `${RUNTIME_IMAGE}` placeholders are expanded by `envsubst` when you apply (see the *Apply* step). The worker reads `HF_TOKEN` through an optional `secretKeyRef` and passes the model name to the engine as an argument. The worker's launch command is backend-specific — this guide defaults to **vLLM**; select your backend and the choice syncs across every code block on this page (you set the matching image in the next step):

<Tabs>
<Tab title="vLLM" language="vllm">

```yaml
apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeployment
metadata:
  name: qwen3-32b-agg
  namespace: ${NAMESPACE}
spec:
  components:
  - name: Frontend
    type: frontend
    replicas: 1
    podTemplate:
      spec:
        containers:
        - name: main
          image: ${RUNTIME_IMAGE}
  - name: worker
    type: worker
    replicas: 1
    podTemplate:
      spec:
        containers:
        - name: main
          image: ${RUNTIME_IMAGE}
          env:
          - name: HF_TOKEN
            valueFrom:
              secretKeyRef:
                name: hf-token-secret
                key: HF_TOKEN
                optional: true
          command:
          - python3
          - -m
          - dynamo.vllm
          args:
          - --model
          - Qwen/Qwen3-32B
```

</Tab>
<Tab title="SGLang" language="sglang">

```yaml
apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeployment
metadata:
  name: qwen3-32b-agg
  namespace: ${NAMESPACE}
spec:
  components:
  - name: Frontend
    type: frontend
    replicas: 1
    podTemplate:
      spec:
        containers:
        - name: main
          image: ${RUNTIME_IMAGE}
  - name: SGLangWorker
    type: worker
    replicas: 1
    podTemplate:
      spec:
        containers:
        - name: main
          image: ${RUNTIME_IMAGE}
          env:
          - name: HF_TOKEN
            valueFrom:
              secretKeyRef:
                name: hf-token-secret
                key: HF_TOKEN
                optional: true
          command:
          - python3
          - -m
          - dynamo.sglang
          args:
          - --model-path
          - Qwen/Qwen3-32B
          - --served-model-name
          - Qwen/Qwen3-32B
          - --page-size
          - "16"
          - --tp
          - "1"
          - --trust-remote-code
```

</Tab>
<Tab title="TensorRT-LLM" language="trtllm">

```yaml
apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeployment
metadata:
  name: qwen3-32b-agg
  namespace: ${NAMESPACE}
spec:
  components:
  - name: Frontend
    type: frontend
    replicas: 1
    podTemplate:
      spec:
        containers:
        - name: main
          image: ${RUNTIME_IMAGE}
  - name: TRTLLMWorker
    type: worker
    replicas: 1
    podTemplate:
      spec:
        containers:
        - name: main
          image: ${RUNTIME_IMAGE}
          env:
          - name: HF_TOKEN
            valueFrom:
              secretKeyRef:
                name: hf-token-secret
                key: HF_TOKEN
                optional: true
          command:
          - python3
          - -m
          - dynamo.trtllm
          args:
          - --model-path
          - Qwen/Qwen3-32B
          - --served-model-name
          - Qwen/Qwen3-32B
          - --extra-engine-args
          - ./engine_configs/qwen3/agg.yaml
```

</Tab>
</Tabs>

Substitute `Qwen/Qwen3-32B` with your model, `hf-token-secret` with your Secret name if you changed it. Keeping the namespace, image, and token in the environment means the same YAML file works across clusters — you change the exports, not the spec.

> [!TIP]
> **Large model?** By default every worker pod downloads the weights from HuggingFace on startup — slow for big models and prone to rate limits across many replicas. Cache the weights once on a shared volume and mount them into each worker. See the [Model Storage Overview](../installation/model-storage/overview.md).

</Step>

<Step title="Choose your backend">

The worker in the previous step runs **vLLM**. Dynamo also supports **SGLang** and **TensorRT-LLM**, and the backend you picked there already synced every code block on this page. The backend sets three things: the runtime image, the launch module (`dynamo.vllm` / `dynamo.sglang` / `dynamo.trtllm`), and how you pass the model and parallelism. Export the matching image so `envsubst` fills the `${RUNTIME_IMAGE}` placeholder on both the Frontend and the worker:

<Tabs>
<Tab title="vLLM" language="vllm">

```bash
export RUNTIME_IMAGE=nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.8.0
```

</Tab>
<Tab title="SGLang" language="sglang">

```bash
export RUNTIME_IMAGE=nvcr.io/nvidia/ai-dynamo/sglang-runtime:1.8.0
```

</Tab>
<Tab title="TensorRT-LLM" language="trtllm">

```bash
export RUNTIME_IMAGE=nvcr.io/nvidia/ai-dynamo/tensorrtllm-runtime:1.8.0
```

</Tab>
</Tabs>

The launch module and the way each engine takes the model differ, which is why the worker block changed when you switched tabs above:

| | vLLM | SGLang | TensorRT-LLM |
|---|---|---|---|
| **Image** | `vllm-runtime` | `sglang-runtime` | `tensorrtllm-runtime` |
| **Launch module** | `dynamo.vllm` | `dynamo.sglang` | `dynamo.trtllm` |
| **Model argument** | `--model` | `--model-path` (+ `--served-model-name`) | `--model-path` (+ `--served-model-name`) |
| **Where parallelism lives** | CLI flags | CLI flags | engine-config YAML (`--extra-engine-args`) |

vLLM and SGLang take tensor/pipeline/data parallelism as CLI flags (covered in the topology step). TensorRT-LLM also has worker flags for parallelism, but this guide sets all parallelism in the engine-config YAML referenced by `--extra-engine-args`. See [Engine argument precedence](../../reference/backends/tensorrt-llm-configuration.mdx#engine-argument-precedence).

> [!IMPORTANT]
> **Check the model works on your hardware and backend before you deploy.** Not every model, GPU, and backend combination is valid — a quantization can be unsupported on your GPU architecture (for example, FP8 needs Hopper/Ada or newer; some FP4/NVFP4 paths need Blackwell), or an engine may not yet implement a model's architecture. Confirm against the backend's supported-models list ([vLLM](../../developer-guide/knowledge-base/modular-components/backends/vllm/overview.md), [SGLang](../../developer-guide/knowledge-base/modular-components/backends/sglang/overview.md), [TensorRT-LLM](../../developer-guide/knowledge-base/modular-components/backends/tensorrt-llm/overview.md)) and, for sizing, the [AIConfigurator support matrix](../../developer-guide/additional-resources/aiconfigurator-reference.md).

You normally do not need to set the top-level `spec.backendFramework` field — the operator infers the backend from the worker command. Set it explicitly (`vllm`, `sglang`, or `trtllm`) only when a feature needs the framework known up front, such as GMS failover, or when the operator cannot infer it from the worker command, which includes every native sidecar engine launch.

To run the engine's own server image with a Dynamo sidecar instead of `python3 -m dynamo.<backend>`, see [Deploy with a Sidecar Engine](deploy-with-a-sidecar-engine.mdx).

For per-backend setup and tuning, see [vLLM](../../developer-guide/knowledge-base/modular-components/backends/vllm/overview.md), [SGLang](../../developer-guide/knowledge-base/modular-components/backends/sglang/overview.md), and [TensorRT-LLM](../../developer-guide/knowledge-base/modular-components/backends/tensorrt-llm/overview.md).

> [!NOTE]
> **Private registry?** The operator **auto-discovers and injects** image pull secrets by matching Docker config Secrets in the namespace against your image's registry host, so private registries usually work with no extra config. To take manual control for a component, set the `nvidia.com/disable-image-pull-secret-discovery: "true"` annotation on it and list your own `imagePullSecrets` under `podTemplate.spec`.

</Step>

<Step title="Choose aggregated or disaggregated serving">

Before sizing hardware, decide how prefill (prompt processing) and decode (token generation) are placed. Both patterns work with the same DGD spec — you are choosing how many worker roles it has.

- **Aggregated** — the single worker you have been building does both phases. Simplest to deploy and debug; a good default for smaller models and uniform traffic.
- **Disaggregated** — separate prefill and decode worker pools, each sized, scaled, and parallelized independently, with the KV cache transferred between them over the network. Reach for it when prefill and decode have different bottlenecks — long prompts saturating prefill while decode sits idle, or high concurrency saturating decode.

If you are staying aggregated, keep the single worker and continue to the next step. To go disaggregated, replace the one worker with two, tagged by role. The tabs below use **vLLM** as a concrete example to highlight the structural difference — one worker versus a prefill/decode pair; SGLang and TensorRT-LLM follow the same pattern with their own flags:

<Tabs>
<Tab title="Aggregated (1 worker)">

```yaml
  components:
  - name: Frontend
    type: frontend
  - name: worker
    type: worker
    podTemplate:
      spec:
        containers:
        - name: main
          command: [python3, -m, dynamo.vllm]
          args:
          - --model
          - Qwen/Qwen3-32B
```

</Tab>
<Tab title="Disaggregated (prefill + decode)">

```yaml
  components:
  - name: Frontend
    type: frontend
  - name: prefill
    type: prefill
    sharedMemorySize: 16Gi
    podTemplate:
      spec:
        containers:
        - name: main
          command: [python3, -m, dynamo.vllm]
          args:
          - --model
          - Qwen/Qwen3-32B
          - --disaggregation-mode
          - prefill
          - --kv-transfer-config
          - '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}'
  - name: decode
    type: decode
    sharedMemorySize: 16Gi
    podTemplate:
      spec:
        containers:
        - name: main
          command: [python3, -m, dynamo.vllm]
          args:
          - --model
          - Qwen/Qwen3-32B
          - --disaggregation-mode
          - decode
          - --kv-transfer-config
          - '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}'
```

</Tab>
</Tabs>

In the disaggregated spec, `type: prefill` and `type: decode` tag the roles, the KV cache moves over NIXL (`--kv-transfer-config`), and `sharedMemorySize` is raised for the transfer. When you disaggregate, the next step's sizing applies to prefill and decode **separately** — you pick TP/PP for each role.

The fastest way to start is to copy a ready-to-apply Kubernetes template rather than type the spec from scratch. Choose the [vLLM](../../recipes/kubernetes-templates/dgd/vllm.mdx), [SGLang](../../recipes/kubernetes-templates/dgd/sglang.mdx), or [TensorRT-LLM](../../recipes/kubernetes-templates/dgd/tensorrt-llm.mdx) templates in the Recipes tab, then adapt the model, image, and parallelism to your case.

For disaggregation-specific configuration — RDMA resources, UCX environment variables, and prefill/decode scaling — see [Disaggregated Serving](../disaggregated-serving/overview.md).

> [!IMPORTANT]
> Disaggregated serving moves KV cache between workers over the network. For acceptable performance the cluster needs RDMA — see [RDMA Setup](../installation/rdma-setup/overview.md). Without it, transfers fall back to TCP with severe latency penalties.

</Step>

<Step title="Determine topology and parallelism">

Now decide how many GPUs each worker needs and how to split the model across them. (If you disaggregated in the previous step, answer this once for the prefill worker and once for the decode worker — they size independently.)

**Will it fit?** A rough lower bound for the weights is `parameters × bytes-per-parameter`: 2 bytes for BF16/FP16, 1 for FP8. Qwen3-32B in BF16 is ~64 GB of weights, so it needs at least two 40 GB GPUs or one 80 GB GPU — and that is before the KV cache, which grows with context length and concurrency. Leave headroom.

**The parallelism knobs.** A worker's total GPU count depends on the backend. For TensorRT-LLM, it equals TP × PP × `context_parallel_size`; MoE TP and EP split those GPUs and do not add GPUs. When a worker spans machines, its total also equals `multinode.nodeCount × per-node GPUs`. Five knobs do different jobs:

- **Tensor parallelism (TP)** splits every layer's weight matrices across GPUs so one model copy spans them, cutting memory per GPU. The split is communication-heavy (an all-reduce every layer), so TP wants fast intra-node interconnect (NVLink) — keep it **within a node**.
- **Pipeline parallelism (PP)** splits the model into sequential stages — contiguous blocks of layers, one block per GPU or node. It also cuts memory per GPU, but only passes activations at stage boundaries, so it tolerates slower links and is how you span **across nodes**.
- **Data parallelism (DP) / replicas** runs multiple independent model copies for throughput. It does **not** help a model fit — each copy still needs enough GPUs to hold the model. Scale whole pods with `replicas`, or use the engine's own `--data-parallel-size` (common with MoE attention).
- **Expert parallelism (EP)** applies to Mixture-of-Experts models only: it spreads a layer's experts across GPUs so no single GPU holds them all.
- **`multinode.nodeCount`** is infrastructure, not a model split: it tells the operator how many physical nodes one worker spans. You set it when TP×PP exceeds the GPUs on a single node.

The exact flag differs per backend. vLLM and SGLang take them as CLI args on the worker; for TensorRT-LLM this guide sets them in the engine-config YAML:

| Knob | vLLM (CLI) | SGLang (CLI) | TensorRT-LLM (engine YAML) |
|---|---|---|---|
| **TP** | `--tensor-parallel-size` | `--tp` | `tensor_parallel_size` |
| **PP** | `--pipeline-parallel-size` | `--pp` | `pipeline_parallel_size` |
| **DP** | `--data-parallel-size` | `--dp` (replicas) or `--attention-data-parallel-size` (attention DP) | `enable_attention_dp` |
| **EP** (MoE) | `--enable-expert-parallel` | `--ep-size` | `moe_expert_parallel_size` |
| **MoE TP** | (follows TP) | `--tp` | `moe_tensor_parallel_size` |
| **nodeCount** | `multinode.nodeCount` | `multinode.nodeCount` | `multinode.nodeCount` |

**How to choose.** Work from where the model fits:

- **Fits on one GPU** — no parallelism needed. Leave TP/PP/DP at 1, request one GPU, and skip to the *Apply* step. Add replicas later only for throughput.
- **Doesn't fit on one GPU, fits on one node** — raise **TP** to the number of GPUs the weights (plus KV cache headroom) require, and set the worker's `nvidia.com/gpu` limit to match. TP keeps one model copy on the fast intra-node fabric.
- **Doesn't fit on one node** — combine **PP** with `multinode.nodeCount` so contiguous layer blocks land on separate nodes, typically with TP within each node. Total GPUs = TP × PP = `nodeCount × per-node GPUs`.
- **Need more throughput** — the model already fits; add **replicas** (or `--data-parallel-size`) to run more copies. This scales requests-per-second, not model size.
- **Mixture-of-Experts** — add **EP** on top of the above (see the MoE note below).

To pick actual numbers, start from a **[recipe](https://github.com/ai-dynamo/dynamo/tree/main/recipes)**: if one matches your model, backend, and hardware, copy its TP/PP/DP and adapt. If none fits, use **AIConfigurator**, which sweeps and ranks TP/PP/DP + replica configs for your model, GPU SKU, and latency target — see [Sizing with AIConfigurator](../../developer-guide/additional-resources/aiconfigurator-reference.md).

**Worked example.** Qwen3-32B in BF16 doesn't fit on one 80 GB GPU with room for KV cache, but TP-2 does. Set the parallel size on the worker and match the GPU limit — for TensorRT-LLM the size lives in the engine-config YAML instead, so only the GPU limit changes on the worker:

<Tabs>
<Tab title="vLLM" language="vllm">

```yaml
  - name: worker
    type: worker
    podTemplate:
      spec:
        containers:
        - name: main
          command: [python3, -m, dynamo.vllm]
          args:
          - --model
          - Qwen/Qwen3-32B
          - --tensor-parallel-size
          - "2"
          resources:
            limits:
              nvidia.com/gpu: "2"            # must equal TP × PP
```

</Tab>
<Tab title="SGLang" language="sglang">

```yaml
  - name: SGLangWorker
    type: worker
    podTemplate:
      spec:
        containers:
        - name: main
          command: [python3, -m, dynamo.sglang]
          args:
          - --model-path
          - Qwen/Qwen3-32B
          - --served-model-name
          - Qwen/Qwen3-32B
          - --tp
          - "2"
          resources:
            limits:
              nvidia.com/gpu: "2"            # must equal TP × PP
```

</Tab>
<Tab title="TensorRT-LLM" language="trtllm">

```yaml
  - name: TRTLLMWorker
    type: worker
    podTemplate:
      spec:
        containers:
        - name: main
          command: [python3, -m, dynamo.trtllm]
          args:
          - --model-path
          - Qwen/Qwen3-32B
          - --served-model-name
          - Qwen/Qwen3-32B
          - --extra-engine-args
          - ./engine_configs/qwen3/agg.yaml  # set tensor_parallel_size: 2 here
          resources:
            limits:
              nvidia.com/gpu: "2"            # must equal TP × PP (× CP if above 1) from the engine config
```

</Tab>
</Tabs>

> [!IMPORTANT]
> **For TensorRT-LLM, set parallelism in the engine config.** TP, PP, and MoE parallelism are keys in the engine-config YAML referenced by `--extra-engine-args`: `tensor_parallel_size`, `pipeline_parallel_size`, `moe_tensor_parallel_size`, and `moe_expert_parallel_size`. A key in that file replaces the value from the worker flag that sets the same engine argument, such as `--tensor-parallel-size`, so edit the YAML file. See [Engine argument precedence](../../reference/backends/tensorrt-llm-configuration.mdx#engine-argument-precedence). Start from a per-model config under [`examples/backends/trtllm/engine_configs/`](https://github.com/ai-dynamo/dynamo/tree/main/examples/backends/trtllm/engine_configs/README.md) (it ships `agg.yaml`, `prefill.yaml`, and `decode.yaml` variants), and set the worker's `nvidia.com/gpu` limit to `tensor_parallel_size` × `pipeline_parallel_size` (times `context_parallel_size` when it is above 1). That product is the worker's total; for a multinode worker, set each pod's limit to the product divided by `multinode.nodeCount`. The MoE sizes do not add GPUs. With `moe_cluster_parallel_size` at its default of 1 and the default (Ulysses) context-parallel type, `moe_tensor_parallel_size` × `moe_expert_parallel_size` must equal `tensor_parallel_size`, so TP 4 with MoE TP 2 and EP 2 needs 4 GPUs. With Helix context parallelism and the same default MoE cluster size of 1, that MoE product must equal `tensor_parallel_size` × `context_parallel_size`; TP 2 with CP 2 requires an MoE product of 4. TensorRT-LLM rejects `moe_expert_parallel_size` above 1 when `context_parallel_size` is above 1 with the default (Ulysses) context-parallel type, so keep EP at 1 in that case.

**Context length.** There is no uniform DGD field for maximum context length — it is an engine flag: `--max-model-len` (vLLM), `--context-length` (SGLang), or `max_seq_len` in the engine config (TensorRT-LLM). Longer context needs more free GPU memory for the KV cache, so it trades off against parallel size and concurrency. Set it when the default does not match your workload, for example `--max-model-len 32000`.

**Mixture-of-Experts.** MoE models — DeepSeek-R1, Qwen3-235B, Kimi-K2 — add **expert parallelism (EP)** on top of the knobs above, and expose it as **two** sizes: how experts are split (EP) and how the non-expert (attention) weights are split (a tensor-parallel size for the MoE layers). In vLLM, enable EP with `--enable-expert-parallel`, typically alongside `--data-parallel-size` for the attention layers. In SGLang, use `--ep-size` for expert parallelism and `--attention-data-parallel-size <size>` for attention data parallelism. In TensorRT-LLM, set both `moe_expert_parallel_size` and `moe_tensor_parallel_size` in the engine config. Wide-EP deployments usually pair this with multinode and a fast all-to-all backend (for example `VLLM_ALL2ALL_BACKEND=deepep_low_latency`). For a worked multinode wide-EP example, see the [DeepSeek-R1 recipe](https://github.com/ai-dynamo/dynamo/blob/main/recipes/deepseek-r1/vllm/disagg/deploy_hopper_16gpu.yaml).

**Multinode.** When TP × PP exceeds the GPUs on one node, set `multinode.nodeCount` on the worker so it spans machines; the operator schedules the pods and wires the engine's cross-node communication (Ray for vLLM, `--dist-init-addr`/`--nnodes` for SGLang, MPI for TensorRT-LLM). This needs Grove or LWS installed. To use different images, resources, placement, or commands for the leader and workers, provide [Role-Specific Pod Templates](../installation/multinode-orchestration.md#role-specific-pod-templates). New multinode components expose provider-independent `DYNAMO_RANK` and `DYNAMO_LEADER_ADDRESS` aliases for custom commands. See [Multinode Deployments](../installation/multinode-orchestration.md) and its [Portable Topology Environment Variables](../installation/multinode-orchestration.md#portable-topology-environment-variables) section, plus the `disagg-multinode.yaml` templates under each backend's `deploy/` folder.

> [!WARNING]
> **Leave room for the KV cache.** The weights are only part of GPU memory — the KV cache grows with context length and concurrency, and if it has no room the worker OOMs at load or under traffic. Each engine caps the fraction of GPU memory it will use: `--gpu-memory-utilization` (vLLM, default 0.90), `--mem-fraction-static` (SGLang), or `free_gpu_memory_fraction` in the engine config (TensorRT-LLM). If you hit OOM, lower the fraction, add a GPU (raise TP), or reduce max context length.

</Step>

<Step title="Apply the deployment and check status">

You have exported `NAMESPACE` and `RUNTIME_IMAGE` (and created the token Secret). Expand the placeholders and validate the spec with a server-side dry run, then apply it — pipe the file through `envsubst` both times:

```bash
envsubst < qwen3-32b-agg.yaml | kubectl apply -f - -n ${NAMESPACE} --dry-run=server
envsubst < qwen3-32b-agg.yaml | kubectl apply -f - -n ${NAMESPACE}
```

> [!NOTE]
> `envsubst` only substitutes `${VAR}` tokens. Confirm the exports are set (`echo ${NAMESPACE} ${RUNTIME_IMAGE}`) before applying, or the placeholders expand to empty strings. To see the fully rendered spec first, run `envsubst < qwen3-32b-agg.yaml | less`.

The DGD is the live serving resource. It becomes ready once the Frontend and workers are up — the `Ready` condition reports `True`. Watch it reconcile:

```bash
kubectl get dynamographdeployment -n ${NAMESPACE} -w
```

Or block until it is ready:

```bash
kubectl wait --for=condition=Ready dynamographdeployment/qwen3-32b-agg \
  -n ${NAMESPACE} --timeout=600s
```

If it stalls, `kubectl describe dynamographdeployment <name> -n ${NAMESPACE}` and the operator events surface the cause. Common rejections: a multinode component with neither Grove nor LWS installed, an `nvidia.com/gpu` limit that does not equal tensor-parallel × pipeline-parallel size (for TensorRT-LLM, times `context_parallel_size` when it is above 1), or a required Secret reference that cannot be resolved.

</Step>

<Step title="Send a request">

The operator creates a `ClusterIP` Service named `<name>-frontend` on port 8000. Port-forward it and send requests to the OpenAI-compatible API:

```bash
kubectl port-forward svc/qwen3-32b-agg-frontend 8000:8000 -n ${NAMESPACE}
```

List the served models:

```bash
curl -s http://localhost:8000/v1/models | python3 -m json.tool
```

Send a chat completion — the `model` field must match the model you deployed:

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-32B",
    "messages": [{"role": "user", "content": "What is NVIDIA Dynamo?"}],
    "max_tokens": 200
  }' | python3 -m json.tool
```

For a stable external address instead of `port-forward`, see [Expose the Frontend](expose-the-frontend.md).

</Step>

</Steps>

## Put it all together: Qwen3-32B

The following spec assembles the steps above into one aggregated Qwen3-32B deployment, adapted from the [agg-round-robin recipe](https://github.com/ai-dynamo/dynamo/blob/main/recipes/qwen3-32b/vllm/agg-round-robin/deploy.yaml). It reflects the backend you selected earlier. Comments mark the values you substitute for your model, hardware, and scale:

### Environment variable order

For DGDs with operator origin 1.8.0 or later, environment precedence is operator defaults,
DGD `spec.env`, then the selected component or role PodTemplate's container `env`.
A more-specific definition replaces the entire general definition, including `valueFrom`;
cross-layer overrides do not produce duplicate names. Operator-owned topology, GMS, and
per-engine failover bindings retain their generated values.

For snapshot-less intra-pod vLLM failover, the operator assigns
`VLLM_NIXL_SIDE_CHANNEL_PORT=5600+engineID` and `DYN_VLLM_KV_EVENT_PORT=20080+engineID`,
where `engineID` is 0 or 1. Do not override these variables. The operator retains its
per-engine assignments so the engines use distinct ports within the Pod.

The operator preserves the relative order of surviving entries within each input list. It
topologically orders references between layers, so a DGD-level variable can reference a
component-specific override. Independent entries retain their original general-to-specific
input order; names are never sorted alphabetically. Cycles or conflicting ordering constraints
fail rendering with the variables and source paths in the error.

```yaml
spec:
  env:
    - name: BASE
      value: /models
    - name: MODEL
      value: "$(BASE)/qwen"
  components:
    - name: worker
      podTemplate:
        spec:
          containers:
            - name: main
              env:
                - name: STORAGE
                  value: /fast
                - name: BASE
                  value: "$(STORAGE)/models"
```

These entries render as `STORAGE`, `BASE`, then `MODEL`. Kubernetes expands `MODEL` to
`/fast/models/qwen`. Graph-generated DCDs retain the general list in their separate `spec.env`
until the final renderer adds operator defaults.

Within a single list, Kubernetes' sequential semantics still apply: forward references are not
reordered and remain literal unless an external value is available. `$$(NAME)` is escaped, and
shell syntax such as `$NAME` is not a Kubernetes reference. ConfigMap/Secret values, `envFrom`,
and provider-injected variables remain runtime inputs; the operator does not fetch or expand them
for ordering.

For workloads with a 1.8.x operator origin, SGLang's NIXL exporter-port lookup replays the final ordered list without changing
the manifest. Earlier known values are substituted once, including Kubernetes dollar escaping;
a later definition does not retroactively change an earlier expansion. Values from `valueFrom`,
`envFrom`, or providers such as Grove remain unknown. An unresolved value alone does not cause
rendering to fail. Replay also leaves values unknown if their expansion exceeds its shared
1 MiB output budget. For example, the lookup can resolve
`NIXL_TELEMETRY_PROMETHEUS_PORT: "$(BASE_PORT)"` when `BASE_PORT` is known earlier in the final list.
If the base port is unknown, the operator retains existing port declarations; automatic scrape-port
alignment is not guaranteed. A known invalid port still fails rendering. Starting with origin 1.9.0, the operator skips this lookup. [Configure the exporter and ports on the engine container](../operations/observability.mdx#enable-nixl-telemetry).

Use unique names within the DGD's root `spec.env` list (`spec.envs` in `v1alpha1`), regardless
of origin. For origins 1.8.0 and later, admission rejects duplicates even when an update leaves
the list unchanged. Repair a stored duplicate list before making unrelated updates; the operator
does not silently de-duplicate it. Earlier or missing origins may retain an existing duplicate
list only when the complete ordered list is unchanged. Changing any value, source, position, or
member requires unique names throughout the list. Names are case-sensitive. Same-named entries
in different layers remain valid overrides, as `BASE` demonstrates above. Root DCD `spec.env`
also rejects duplicates on create and update for origins 1.8.0 and later, including unchanged
lists; older or missing origins retain their previous validation behavior.
New or changed root entries must not specify both a non-empty `value` and `valueFrom`.

For example, this root list is rejected on create or when changed on update, and on every
non-terminating update for origins 1.8.0 and later:

```yaml
spec:
  env:
    - name: BASE
      value: /models
    - name: BASE # Duplicate within one root list, not an override between layers.
      value: /fast/models
```

Admission enforces this rule without changing the root list's OpenAPI merge semantics. Kubernetes
does not [ratchet a change to list type or keys](https://kubernetes.io/docs/tasks/extend-kubernetes/custom-resources/custom-resource-definitions/#validation-ratcheting); adding those schema markers would reject
unchanged legacy duplicate lists before the webhook could permit them. Container PodTemplate
schemas and alpha service-level env conversion remain unchanged.

In `v1alpha1`, `service.envs` and `extraPodSpec.mainContainer.env` are combined during API
conversion. When both lists define the same name, the extra container value replaces the
service value at its original position. Conversion also de-duplicates entries within
`extraPodSpec.mainContainer.env`, even when `service.envs` is empty. Only `service.envs`
retains same-list repeated names through conversion, but admission rejects such repetitions on
create or list changes because generated child resources require unique names. Only earlier or
missing origins can retain an unchanged existing service list with duplicates; origins 1.8.0 and
later reject it. New or changed lists also reject a non-empty `value` combined with `valueFrom`.
Keep order-dependent variables with unique names together in
`service.envs`, and avoid redefining those names in the extra
container list. For direct ordered PodTemplate configuration, use `v1beta1` with
`podTemplate.spec.containers[*].env`.

DGDs created by an operator older than 1.8.0, or without the
`nvidia.com/dynamo-operator-origin-version` annotation, retain the legacy sorted and de-duplicated
output after an operator upgrade. See the
[Dynamo Platform v1.8.0 upgrade notes](https://github.com/ai-dynamo/dynamo/blob/main/deploy/helm/charts/platform/README.md#environment-variable-order-in-newly-created-dgds)
for migration guidance.

For origins 1.8.0 and later, changing only environment-list order is a workload change and is
propagated to the selected provider. Switching to order-sensitive resource hashing may update
top-level bookkeeping annotations, but does not change an otherwise unchanged workload spec.

<Tabs>
<Tab title="vLLM" language="vllm">

```yaml
apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeployment
metadata:
  name: qwen3-32b-agg
  namespace: ${NAMESPACE}
spec:
  components:
  - name: Frontend
    type: frontend
    replicas: 1
    podTemplate:
      spec:
        containers:
        - name: main
          image: ${RUNTIME_IMAGE}             # export: vllm-runtime image + tag
  - name: worker
    type: worker
    replicas: 8                               # substitute: scale out for throughput
    podTemplate:
      spec:
        containers:
        - name: main
          image: ${RUNTIME_IMAGE}             # export: vllm-runtime image + tag
          workingDir: /workspace
          env:
          - name: HF_TOKEN
            valueFrom:
              secretKeyRef:
                name: hf-token-secret
                key: HF_TOKEN
                optional: true
          - name: HF_HOME
            value: /home/dynamo/.cache/huggingface
          command:
          - python3
          - -m
          - dynamo.vllm
          args:
          - --model
          - Qwen/Qwen3-32B                     # substitute: your model
          - --tensor-parallel-size
          - "2"
          - --max-model-len
          - "32000"
          resources:
            requests:
              nvidia.com/gpu: "2"
            limits:
              nvidia.com/gpu: "2"              # substitute: must equal --tensor-parallel-size
          volumeMounts:
          - name: model-cache                  # substitute: drop the volume + mount if not caching
            mountPath: /home/dynamo/.cache/huggingface
        volumes:
        - name: model-cache                    # substitute: omit to download from HuggingFace per pod
          persistentVolumeClaim:               #   (see Model Caching to create the PVC + download Job)
            claimName: model-cache
```

</Tab>
<Tab title="SGLang" language="sglang">

```yaml
apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeployment
metadata:
  name: qwen3-32b-agg
  namespace: ${NAMESPACE}
spec:
  components:
  - name: Frontend
    type: frontend
    replicas: 1
    podTemplate:
      spec:
        containers:
        - name: main
          image: ${RUNTIME_IMAGE}             # export: sglang-runtime image + tag
  - name: SGLangWorker
    type: worker
    replicas: 8                               # substitute: scale out for throughput
    podTemplate:
      spec:
        containers:
        - name: main
          image: ${RUNTIME_IMAGE}             # export: sglang-runtime image + tag
          workingDir: /workspace
          env:
          - name: HF_TOKEN
            valueFrom:
              secretKeyRef:
                name: hf-token-secret
                key: HF_TOKEN
                optional: true
          - name: HF_HOME
            value: /home/dynamo/.cache/huggingface
          command:
          - python3
          - -m
          - dynamo.sglang
          args:
          - --model-path
          - Qwen/Qwen3-32B                     # substitute: your model
          - --served-model-name
          - Qwen/Qwen3-32B
          - --page-size
          - "16"
          - --tp
          - "2"
          - --context-length
          - "32000"
          - --trust-remote-code
          resources:
            requests:
              nvidia.com/gpu: "2"
            limits:
              nvidia.com/gpu: "2"              # substitute: must equal --tp
          volumeMounts:
          - name: model-cache                  # substitute: drop the volume + mount if not caching
            mountPath: /home/dynamo/.cache/huggingface
        volumes:
        - name: model-cache                    # substitute: omit to download from HuggingFace per pod
          persistentVolumeClaim:               #   (see Model Caching to create the PVC + download Job)
            claimName: model-cache
```

</Tab>
<Tab title="TensorRT-LLM" language="trtllm">

```yaml
apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeployment
metadata:
  name: qwen3-32b-agg
  namespace: ${NAMESPACE}
spec:
  components:
  - name: Frontend
    type: frontend
    replicas: 1
    podTemplate:
      spec:
        containers:
        - name: main
          image: ${RUNTIME_IMAGE}             # export: tensorrtllm-runtime image + tag
  - name: TRTLLMWorker
    type: worker
    replicas: 8                               # substitute: scale out for throughput
    podTemplate:
      spec:
        containers:
        - name: main
          image: ${RUNTIME_IMAGE}             # export: tensorrtllm-runtime image + tag
          workingDir: /workspace
          env:
          - name: HF_TOKEN
            valueFrom:
              secretKeyRef:
                name: hf-token-secret
                key: HF_TOKEN
                optional: true
          - name: HF_HOME
            value: /home/dynamo/.cache/huggingface
          command:
          - python3
          - -m
          - dynamo.trtllm
          args:
          - --model-path
          - Qwen/Qwen3-32B                     # substitute: your model
          - --served-model-name
          - Qwen/Qwen3-32B
          - --extra-engine-args
          - ./engine_configs/qwen3/agg.yaml    # set tensor_parallel_size: 2, max_seq_len: 32000 here
          resources:
            requests:
              nvidia.com/gpu: "2"
            limits:
              nvidia.com/gpu: "2"              # substitute: must equal TP × PP (× CP if above 1) from the engine config
          volumeMounts:
          - name: model-cache                  # substitute: drop the volume + mount if not caching
            mountPath: /home/dynamo/.cache/huggingface
        volumes:
        - name: model-cache                    # substitute: omit to download from HuggingFace per pod
          persistentVolumeClaim:               #   (see Model Caching to create the PVC + download Job)
            claimName: model-cache
```

</Tab>
</Tabs>


This runs eight TP-2 workers (16 GPUs). To turn it into one of the variations above — disaggregated, multinode, MoE expert-parallel, cached, KV-routed, or offloaded — apply the change from that step or the matching page below.

## Before updating a Grove deployment

Grove uses RollingRecreate by default for every DGD. To opt into Coherent, set `metadata.annotations["nvidia.com/grove-update-strategy"]: Coherent`. New Grove DGDs created by operator 1.6.0 or later default provider-native `minAvailable` to `1` unless the manifest uses a deprecated component minimum. Existing DGDs retain their persisted legacy minima. Moving those minima to provider overrides preserves their effective values and does not select Coherent.

For deployments that explicitly select Coherent, use Grove v0.1.0-alpha.15 or later with its matching CRDs, which includes the [corrective-update recovery fix](https://github.com/ai-dynamo/grove/issues/873), and complete these checks before changing worker images or pod templates:

1. Review each component's effective `minAvailable` and whether it uses the deprecated field or a provider override. It defines the minimum viable replacement unit under Coherent. For new deployments, start at `1` unless the application requires a larger unit; the field is immutable after creation.
2. Review any `providerOverride.value.rollingUpdate.maxUnavailable`. It is a ceiling on unavailable replicas, defaults to the effective minimum under Coherent, and must be at least that minimum.
3. Check how much serving capacity remains while that unit is unavailable. With eight replicas and `minAvailable: 4`, the default disruption budget allows four unavailable replicas. A changed component with only one replica can become completely unavailable.
4. Plan with existing capacity: Grove has no surge support, and replica changes are deferred throughout an active coherent rollout. Do not depend on an HPA or the Planner adding replicas mid-rollout.
5. Update compatible worker components together. Dynamo's shared worker hash can roll all workers when one worker template changes; a frontend participates when its own rendered template changes. Validate latency and throughput under representative traffic before increasing the disruption budget.

See [Coherent capacity and disruption](../../reference/kubernetes-api/dynamo-graph-deployment.mdx#coherent-capacity-and-disruption) for budget semantics and examples. Coherent coordination applies within one PCS and does not guarantee zero downtime.

### Recover from a stalled Coherent update

On Grove alpha.14, a corrective update can stall because old replicas are already unavailable. [Grove issue #873](https://github.com/ai-dynamo/grove/issues/873) is fixed in v0.1.0-alpha.15; upgrade Grove and its matching CRDs together. For an older installation with a stalled update, changing or removing the strategy annotation cannot unblock it: Dynamo waits for the active Grove update to finish before applying a strategy change.

> [!WARNING]
> Recreating the DGD stops its workloads and interrupts serving. Plan downtime or move traffic to another deployment before using this reset path.

1. Prepare a replacement manifest, such as `deployment.yaml`, with the same DGD name and namespace. Remove `metadata.annotations["nvidia.com/grove-update-strategy"]` to use RollingRecreate.
2. Delete the DGD and wait for its owned resources to be removed. Replace the example name and namespace with those from your manifest:

   ```bash
   DGD_NAME="my-dgd"
   DEPLOY_NAMESPACE="default"
   kubectl delete dynamographdeployment "$DGD_NAME" -n "$DEPLOY_NAMESPACE" --cascade=foreground --wait=true
   ```

3. Recreate the deployment from the prepared manifest:

   ```bash
   kubectl apply -f deployment.yaml
   ```

   Verify that the components become Ready and inference succeeds before restoring traffic.

For PodCliqueScalingGroup (PCSG) components, deleting stuck member pods does not unblock this failure: Grove refills them at the old revision. For a standalone PodClique, deleting the stuck pod is a proposed workaround that has not been verified on a running cluster; do not rely on it as a confirmed recovery procedure.

## Optional next steps

These are independent capabilities you opt into per workload. None are required for a working deployment.

<CardGroup cols={2}>
  <Card title="Deploy on Intel GPUs" icon="regular microchip" href="deploy-on-intel-gpus.mdx">
    Adapt the DGD for Intel XPU with a custom vLLM runtime image and Kubernetes DRA.
  </Card>
  <Card title="Set up KV-Aware Routing" icon="regular route" href="../kv-aware-routing/dynamo-frontend.md">
    Route requests to the worker that already holds the prompt's KV cache prefix to cut TTFT.
  </Card>
  <Card title="Set up KV Cache Offloading" icon="regular layer-group" href="../kv-cache-offloading/overview.mdx">
    Spill KV blocks to host memory or disk to serve longer contexts and reuse cache.
  </Card>
  <Card title="Set up Disaggregated Serving" icon="regular arrows-split-up-and-left" href="../disaggregated-serving/overview.md">
    Split prefill and decode into independently scaled workers with KV transfer over RDMA.
  </Card>
  <Card title="Sizing with AIConfigurator" icon="regular ruler-combined" href="../disaggregated-serving/sizing-with-aiconfigurator.mdx">
    Auto-pick TP/PP/DP and replica counts to meet a TTFT/ITL latency target.
  </Card>
  <Card title="Expose the Frontend" icon="regular globe" href="expose-the-frontend.md">
    Give the Frontend a stable external address with a Kubernetes Ingress, a LoadBalancer Service, or GAIE.
  </Card>
  <Card title="Customize Health Probes" icon="regular heart-pulse" href="../operations/observability.mdx#check-and-customize-health-probes">
    Override the operator's default liveness, readiness, and startup probes when needed.
  </Card>
  <Card title="Observability and Metrics" icon="regular chart-line" href="../operations/observability.mdx">
    Scrape Prometheus metrics — on by default; opt out with an annotation.
  </Card>
  <Card title="Auto Deploy with DGDR" icon="regular wand-magic-sparkles" href="../auto-deployment/auto-deploy-with-dgdr.md">
    Let the Planner pick parallelism and autoscale to an SLA — authored as a DGDR, not a DGD.
  </Card>
</CardGroup>

> [!IMPORTANT]
> **The Planner is not part of the DGD spec.** SLA-driven autoscaling with the [Planner](../../developer-guide/knowledge-base/modular-components/planner/overview.md) is configured through a **DynamoGraphDeploymentRequest (DGDR)** — see [Auto Deploy with DGDR](../auto-deployment/auto-deploy-with-dgdr.md). For HPA/KEDA scaling of a DGD service, see the [DynamoGraphDeploymentScalingAdapter API](../../reference/kubernetes-api/full-api-reference.mdx#dynamographdeploymentscalingadapter). For the full field reference, see the [API Reference](../../reference/kubernetes-api/full-api-reference.mdx).
