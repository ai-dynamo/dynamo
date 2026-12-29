---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: "DeepSeek-V4.1-Flash"
subtitle: "Serve DeepSeek-V4.1-Flash with Dynamo on B200, GB200, GB300, and H200 using aggregated or disaggregated workers."
---

import { RecipeStyles } from "@/components/RecipeStyles";

<RecipeStyles />

Deploy DeepSeek-V4.1-Flash with NVIDIA Dynamo. The vLLM B200 and GB200 recipes use eight GPUs, sparse-indexer logits, and DSpark speculative decoding. H200 uses eight GPUs, with CUTLASS MoE, EPLB, and DSpark-3. On GB300, 30-GPU vLLM and SGLang recipes run the stock engine image beside the Dynamo sidecar, with seven DEP2 prefill workers and one DEP16 decode worker. SGLang recipes are also available for GB200.

<div className="dynamo-target-picker">
<p className="dynamo-target-picker-title">Choose your deployment target</p>
<div className="dynamo-target-picker-row">
<span className="dynamo-target-picker-dim">Framework</span>
<input type="radio" id="recipe-framework-vllm" name="recipe-framework" value="vllm" defaultChecked />
<label htmlFor="recipe-framework-vllm">vLLM</label>
<input type="radio" id="recipe-framework-sglang" name="recipe-framework" value="sglang" />
<label htmlFor="recipe-framework-sglang">SGLang</label>
</div>
<div className="dynamo-target-picker-row">
<span className="dynamo-target-picker-dim">GPU</span>
<input type="radio" id="recipe-sku-gb200" name="recipe-sku" value="gb200" defaultChecked />
<label htmlFor="recipe-sku-gb200">GB200</label>
<input type="radio" id="recipe-sku-gb300" name="recipe-sku" value="gb300" />
<label htmlFor="recipe-sku-gb300">GB300</label>
<input type="radio" id="recipe-sku-b200" name="recipe-sku" value="b200" />
<label htmlFor="recipe-sku-b200">B200</label>
<input type="radio" id="recipe-sku-h200" name="recipe-sku" value="h200" />
<label htmlFor="recipe-sku-h200">H200</label>
</div>
<div className="dynamo-target-picker-row">
<span className="dynamo-target-picker-dim">Topology</span>
<input type="radio" id="recipe-variant-agg" name="recipe-variant" value="agg" defaultChecked />
<label htmlFor="recipe-variant-agg">Aggregated</label>
<input type="radio" id="recipe-variant-disagg" name="recipe-variant" value="disagg" />
<label htmlFor="recipe-variant-disagg">Disaggregated</label>
</div>
<div className="dynamo-target-picker-summary" data-recipe-framework="vllm" data-sku="gb200" data-variant="agg">
<span><b>Model</b> deepseek-ai/DeepSeek-V4.1-Flash</span>
<span><b>GPUs</b> 8x GB200</span>
<span><b>Layout</b> Two TP4 workers</span>
<span><b>Configuration</b> MXFP4 sparse-indexer KV and sparse-indexer logits</span>
</div>
<div className="dynamo-target-picker-summary" data-recipe-framework="vllm" data-sku="gb200" data-variant="disagg">
<span><b>Model</b> deepseek-ai/DeepSeek-V4.1-Flash</span>
<span><b>GPUs</b> 8x GB200</span>
<span><b>Layout</b> One TP4 prefill worker and one TP4 decode worker</span>
<span><b>Configuration</b> MXFP4 sparse-indexer KV and sparse-indexer logits</span>
</div>
<div className="dynamo-target-picker-summary" data-recipe-framework="vllm sglang" data-sku="gb300" data-variant="agg">
<span><b>Status</b> No aggregated GB300 recipe. Select Disaggregated.</span>
</div>
<div className="dynamo-target-picker-summary" data-recipe-framework="vllm" data-sku="gb300" data-variant="disagg">
<span><b>Model</b> deepseek-ai/DeepSeek-V4.1-Flash</span>
<span><b>GPUs</b> 30x GB300</span>
<span><b>Layout</b> Seven DEP2 prefill workers and one DEP16 decode worker across four Pods</span>
<span><b>Configuration</b> Dynamo sidecar beside the stock vLLM image, NIXL over MNNVL, host-memory prefix cache</span>
</div>
<div className="dynamo-target-picker-summary" data-recipe-framework="sglang" data-sku="gb300" data-variant="disagg">
<span><b>Model</b> deepseek-ai/DeepSeek-V4.1-Flash</span>
<span><b>GPUs</b> 30x GB300</span>
<span><b>Layout</b> Seven DEP2 prefill workers and one DEP16 decode worker across four Pods</span>
<span><b>Configuration</b> Dynamo sidecar beside the stock SGLang image, Mooncake over MNNVL, host-memory prefix cache (HiCache)</span>
</div>
<div className="dynamo-target-picker-summary" data-recipe-framework="vllm" data-sku="b200" data-variant="agg">
<span><b>Model</b> deepseek-ai/DeepSeek-V4.1-Flash</span>
<span><b>GPUs</b> 8x B200</span>
<span><b>Layout</b> Two TP4 workers</span>
<span><b>Configuration</b> MXFP4 sparse-indexer KV and sparse-indexer logits</span>
</div>
<div className="dynamo-target-picker-summary" data-recipe-framework="vllm" data-sku="b200" data-variant="disagg">
<span><b>Model</b> deepseek-ai/DeepSeek-V4.1-Flash</span>
<span><b>GPUs</b> 8x B200</span>
<span><b>Layout</b> One TP4 prefill worker and one TP4 decode worker</span>
<span><b>Configuration</b> MXFP4 sparse-indexer KV and sparse-indexer logits</span>
</div>
<div className="dynamo-target-picker-summary" data-recipe-framework="vllm" data-sku="h200" data-variant="agg">
<span><b>Model</b> deepseek-ai/DeepSeek-V4.1-Flash</span>
<span><b>GPUs</b> 8x H200</span>
<span><b>Layout</b> Two TP4 workers</span>
<span><b>Configuration</b> CUTLASS MoE, EPLB, DSpark-3</span>
</div>
<div className="dynamo-target-picker-summary" data-recipe-framework="vllm" data-sku="h200" data-variant="disagg">
<span><b>Model</b> deepseek-ai/DeepSeek-V4.1-Flash</span>
<span><b>GPUs</b> 8x H200</span>
<span><b>Layout</b> One TP4 prefill worker and one TP4 decode worker</span>
<span><b>Configuration</b> CUTLASS MoE, EPLB, DSpark-3</span>
</div>
<div className="dynamo-target-picker-summary" data-recipe-framework="sglang" data-sku="h200" data-variant="agg disagg">
<span><b>Status</b> No SGLang recipe for H200. Select vLLM or GB200.</span>
</div>
<div className="dynamo-target-picker-summary" data-recipe-framework="sglang" data-sku="gb200" data-variant="agg">
<span><b>Model</b> deepseek-ai/DeepSeek-V4.1-Flash</span>
<span><b>GPUs</b> 8x GB200</span>
<span><b>Layout</b> Two TP4 workers</span>
<span><b>Configuration</b> TP4 + EP4</span>
</div>
<div className="dynamo-target-picker-summary" data-recipe-framework="sglang" data-sku="gb200" data-variant="disagg">
<span><b>Model</b> deepseek-ai/DeepSeek-V4.1-Flash</span>
<span><b>GPUs</b> 8x GB200</span>
<span><b>Layout</b> One TP4 prefill worker and one TP4 decode worker</span>
<span><b>Configuration</b> TP4 + EP4</span>
</div>
<div className="dynamo-target-picker-summary" data-recipe-framework="sglang" data-sku="b200" data-variant="agg disagg">
<span><b>Status</b> No SGLang recipe for B200. Select vLLM or GB200.</span>
</div>
</div>

## Prerequisites

<div data-sku="gb200 b200 h200">

- A Kubernetes cluster with a compatible Dynamo operator and eight B200, GB200, or H200 GPUs.
- Per frontend: 16 CPU cores and 128 GiB of host memory on B200/GB200, or 4 CPU cores and 8 GiB on H200.
- Per worker: four GPUs, 16 CPU cores, 512 GiB of host memory, 64 GiB of ephemeral storage, and capacity for a 200 GiB shared-memory volume.

The worker memory and shared-memory requests match the tested configuration.

</div>

<div data-sku="gb300">

- A Kubernetes cluster with Dynamo operator 1.7.0 or later, for multinode sidecar roles, and 30 GB300 GPUs on ARM64 nodes in one NVLink domain: 11 nodes as written, or 8 with two prefill workers per node.
- Per frontend: 16 CPU cores and 128 GiB of host memory.
- Per prefill Pod (seven): two GPUs, 48 CPU cores, 400 GiB of host memory, 64 GiB of ephemeral storage, and a 96 GiB shared-memory volume.
- Per decode Pod (four): four GPUs, 120 CPU cores, 600 GiB of host memory, 64 GiB of ephemeral storage, and a 96 GiB shared-memory volume.
- Each worker Pod also runs the Dynamo sidecar, which requests 4 CPU cores and 16 GiB of host memory.
- Kustomize v5.8.1 and your own Kustomization over `kustomize/overlays/generic` (or `aws-roce` for SGLang), if the cluster needs node placement, registry credentials, or PVC binding.

</div>

<div data-recipe-framework="vllm" data-sku="gb300">

- Each prefill rank keeps a 170 GiB prefix cache in host memory.

</div>

<div data-recipe-framework="sglang" data-sku="gb300">

- For `deploy-aws-roce.yaml`, the AWS DRA driver with the
  `roce.networking.k8s.aws` device class: each prefill Pod claims four RoCE
  NICs and each decode Pod claims eight.
- For `deploy-aws-roce.yaml`, Kubernetes 1.34 or later, because its
  ResourceClaimTemplates use `resource.k8s.io/v1`.

</div>

- A populated ReadWriteMany model-cache PVC, referenced as `shared-model-cache` by the recipes.

<div data-recipe-framework="vllm" data-sku="gb200 b200 h200">

- Kustomize v5.8.1 and a filled [cluster Kustomization](https://github.com/ai-dynamo/dynamo/blob/main/recipes/templates/kustomize/README.md) for placement, cache binding, registry credentials, and networking.
- ARM64 worker nodes for GB200 or AMD64 worker nodes for B200/H200.

</div>

<div data-recipe-framework="vllm" data-sku="gb200 b200 h200" data-variant="disagg">

- The recipe Kustomization supplies UCX transport settings. For B200 and GB200,
  add the cluster's RDMA device and interface settings.

</div>

<div data-recipe-framework="vllm" data-sku="h200" data-variant="disagg">

- Place the prefill and decode workers on separate RDMA-capable H200 nodes, with
  four GPUs per worker. The recipe requests four `rdma/ib` devices per worker
  and selects their assigned NICs at startup. Configure the SR-IOV network
  device plugin to provide `rdma/ib`, `PCIDEVICE_RDMA_IB`, and
  `PCIDEVICE_RDMA_IB_INFO`. Do not set a static `UCX_NET_DEVICES` value.

</div>

<div data-sku="gb200 gb300" data-variant="disagg">

- NVIDIA DRA and ComputeDomain support, with the workers placed in one NVLink clique.

</div>

## Deploy

Set the namespace and populate the cache using the [model-cache manifests](https://github.com/ai-dynamo/dynamo/tree/main/recipes/deepseek-v4.1-flash/model-cache). The download Job pins snapshot `dba1be0a40aa45a94ad051997016db3960a90277`.

```bash
export NAMESPACE=your-namespace
export CLUSTER_CONFIG=/path/to/your/filled-cluster-kustomization
```

<div data-recipe-framework="vllm" data-sku="gb200 b200 h200">

Render the selected configuration to a local file:

</div>
<div data-recipe-framework="vllm" data-sku="gb200" data-variant="agg">

```bash
kustomize build recipes/deepseek-v4.1-flash/vllm/agg-gb200-agentic > "${CLUSTER_CONFIG}/recipe.yaml"
```

[Source Kustomization](https://github.com/ai-dynamo/dynamo/blob/main/recipes/deepseek-v4.1-flash/vllm/agg-gb200-agentic/kustomization.yaml)

</div>
<div data-recipe-framework="vllm" data-sku="gb200" data-variant="disagg">

```bash
kustomize build recipes/deepseek-v4.1-flash/vllm/disagg-gb200-agentic > "${CLUSTER_CONFIG}/recipe.yaml"
```

[Source Kustomization](https://github.com/ai-dynamo/dynamo/blob/main/recipes/deepseek-v4.1-flash/vllm/disagg-gb200-agentic/kustomization.yaml)

</div>
<div data-recipe-framework="vllm" data-sku="b200" data-variant="agg">

```bash
kustomize build recipes/deepseek-v4.1-flash/vllm/agg-b200-agentic > "${CLUSTER_CONFIG}/recipe.yaml"
```

[Source Kustomization](https://github.com/ai-dynamo/dynamo/blob/main/recipes/deepseek-v4.1-flash/vllm/agg-b200-agentic/kustomization.yaml)

</div>

<div data-recipe-framework="vllm" data-sku="h200" data-variant="agg">

```bash
kustomize build recipes/deepseek-v4.1-flash/vllm/agg-h200-agentic > "${CLUSTER_CONFIG}/recipe.yaml"
```

[Source Kustomization](https://github.com/ai-dynamo/dynamo/blob/main/recipes/deepseek-v4.1-flash/vllm/agg-h200-agentic/kustomization.yaml)

</div>
<div data-recipe-framework="vllm" data-sku="h200" data-variant="disagg">

```bash
kustomize build recipes/deepseek-v4.1-flash/vllm/disagg-h200-agentic > "${CLUSTER_CONFIG}/recipe.yaml"
```

[Source Kustomization](https://github.com/ai-dynamo/dynamo/blob/main/recipes/deepseek-v4.1-flash/vllm/disagg-h200-agentic/kustomization.yaml)

</div>
<div data-recipe-framework="vllm" data-sku="b200" data-variant="disagg">

```bash
kustomize build recipes/deepseek-v4.1-flash/vllm/disagg-b200-agentic > "${CLUSTER_CONFIG}/recipe.yaml"
```

[Source Kustomization](https://github.com/ai-dynamo/dynamo/blob/main/recipes/deepseek-v4.1-flash/vllm/disagg-b200-agentic/kustomization.yaml)

</div>
<div data-recipe-framework="vllm" data-sku="gb300" data-variant="disagg">

<Warning>
**Experimental.** This recipe was validated only with the AgentX benchmark at
concurrency 6600 (InferenceX variant `override_7p1d_dep2_dep16_c6600`), not
through the standard recipe QA or SLA validation.
</Warning>

The 14 prefill ranks share the Engram embedding and meet once, at startup,
through `/shared-model-cache/.dsv41-flash-vllm-gb300-engram-peers`. No prefill
worker can rejoin alone. Before each deployment, delete that file from the model
cache. A one-off Pod works even when no other Pod mounts the cache:

```bash
kubectl run engram-cleanup -n "${NAMESPACE}" --rm -i --restart=Never --image=busybox \
  --overrides='{"spec":{"volumes":[{"name":"cache","persistentVolumeClaim":{"claimName":"shared-model-cache"}}],"containers":[{"name":"engram-cleanup","image":"busybox","command":["rm","-f","/shared-model-cache/.dsv41-flash-vllm-gb300-engram-peers"],"volumeMounts":[{"name":"cache","mountPath":"/shared-model-cache"}]}]}}'
```

`deploy-generic.yaml` sets no node placement, registry credentials, or PVC
binding. If your cluster needs none of these, apply it as is:

```bash
kubectl apply -f recipes/deepseek-v4.1-flash/vllm/disagg-gb300-agentic-sidecar/deploy-generic.yaml -n "${NAMESPACE}"
```

Otherwise, write your own Kustomization with
`recipes/deepseek-v4.1-flash/vllm/disagg-gb300-agentic-sidecar/kustomize/overlays/generic`
as its resource, add those settings to it, and apply its output:

```bash
set -o pipefail
kustomize build <your-kustomization> | kubectl apply -n "${NAMESPACE}" -f -
```

[Source Kustomization](https://github.com/ai-dynamo/dynamo/blob/main/recipes/deepseek-v4.1-flash/vllm/disagg-gb300-agentic-sidecar/kustomization.yaml)

To restart the prefill workers, run the cleanup Pod again, then delete every
prefill Pod at once. The operator recreates them, and they form a new peer group:

```bash
kubectl delete pod -n "${NAMESPACE}" \
  -l nvidia.com/dynamo-graph-deployment-name=dsv41-flash-vllm-gb300-disagg-agentic,nvidia.com/dynamo-component=PrefillWorker
```

Weight loading and kernel autotuning exceed vLLM's default 10-minute engine
timeout, so the recipe raises it to one hour (`VLLM_ENGINE_READY_TIMEOUT_S=3600`,
with the same deadline on the sidecar) and gives the startup probe up to two hours.

By default, Kubernetes restarts only the container that exits: the engine
(`main`) or the sidecar (`runtime`). To restart every container of a worker Pod
in place when either one exits with an error, apply `deploy-restart-together.yaml`
instead, or use `kustomize/overlays/restart-together` as your Kustomization's
resource. It needs Kubernetes 1.36 or later, or 1.35 with the
`RestartAllContainersOnContainerExits` feature gate; see
[Restart the Engine and Sidecar Together](../../kubernetes/model-deployment/migrate-to-sidecar-backends.md#restart-the-engine-and-sidecar-together).

```bash
kubectl apply -f recipes/deepseek-v4.1-flash/vllm/disagg-gb300-agentic-sidecar/deploy-restart-together.yaml -n "${NAMESPACE}"
```

The measured run used `deploy-generic.yaml`. Either way, a restarted prefill
engine cannot rejoin the Engram peer group alone: delete the peer file and
restart all prefill Pods together, with the commands above.

</div>
<div data-recipe-framework="sglang" data-sku="gb300" data-variant="disagg">

<Warning>
**Experimental.** This recipe was validated only with the AgentX benchmark at
concurrency 6600 (InferenceX variant `override_7p1d_dep2_dep16_b128_c6600`), not
through the standard recipe QA or SLA validation.
</Warning>

The 14 prefill ranks split the Engram rows among themselves and meet once, at
startup, through the directory
`/shared-model-cache/.dsv41-flash-sglang-gb300-engram-group-store`. No prefill
worker can rejoin alone. Before each deployment, empty that directory in the
model cache. A one-off Pod works even when no other Pod mounts the cache:

```bash
kubectl run engram-cleanup -n "${NAMESPACE}" --rm -i --restart=Never --image=busybox \
  --overrides='{"spec":{"volumes":[{"name":"cache","persistentVolumeClaim":{"claimName":"shared-model-cache"}}],"containers":[{"name":"engram-cleanup","image":"busybox","command":["sh","-c","rm -rf /shared-model-cache/.dsv41-flash-sglang-gb300-engram-group-store && mkdir /shared-model-cache/.dsv41-flash-sglang-gb300-engram-group-store"],"volumeMounts":[{"name":"cache","mountPath":"/shared-model-cache"}]}]}}'
```

InferenceX keeps the prefill Engram rows in host memory, which needs Extended
GPU Memory (EGM); this recipe keeps them in GPU memory.

`deploy-generic.yaml` sets no node placement, registry credentials, or PVC
binding. If your cluster needs none of these, apply it as is:

```bash
kubectl apply -f recipes/deepseek-v4.1-flash/sglang/disagg-gb300-agentic-sidecar/deploy-generic.yaml -n "${NAMESPACE}"
```

On AWS GB300 instances, `deploy-aws-roce.yaml` adds the nodes' RoCE NICs for
Mooncake (KV still moves over MNNVL) and selects GB300 nodes; it sets nothing
else:

```bash
kubectl apply -f recipes/deepseek-v4.1-flash/sglang/disagg-gb300-agentic-sidecar/deploy-aws-roce.yaml -n "${NAMESPACE}"
```

Otherwise, write your own Kustomization with
`recipes/deepseek-v4.1-flash/sglang/disagg-gb300-agentic-sidecar/kustomize/overlays/generic`
(or `overlays/aws-roce`) as its resource, add those settings to it, and apply
its output:

```bash
set -o pipefail
kustomize build <your-kustomization> | kubectl apply -n "${NAMESPACE}" -f -
```

[Source Kustomization](https://github.com/ai-dynamo/dynamo/blob/main/recipes/deepseek-v4.1-flash/sglang/disagg-gb300-agentic-sidecar/kustomization.yaml)

To restart the prefill workers, run the cleanup Pod again, then delete every
prefill Pod at once. The operator recreates them, and they form a new group:

```bash
kubectl delete pod -n "${NAMESPACE}" \
  -l nvidia.com/dynamo-graph-deployment-name=dsv41-flash-sglang-gb300-disagg-agentic,nvidia.com/dynamo-component=PrefillWorker
```

Each worker Pod runs SGLang's Rust server, with HTTP on port 30000 and gRPC on
port 30100 for its first attention data-parallel rank, and one more port of each
for every further local rank. Engines take about 30 minutes to become ready,
mostly weight loading and warmup. The sidecar waits up to one hour for the
engine (`--grpc-startup-deadline-secs=3600`), and the startup probe allows up to
two hours.

</div>
<div data-sku="gb300" data-variant="disagg">

Each prefill Pod claims its own ComputeDomain channel, and the NVIDIA DRA driver
provides one channel per node, so as written the seven prefill Pods use seven
nodes (11 GB300 nodes in all). To place two prefill workers per node, as
InferenceX does (eight nodes), split `PrefillWorker` into one component per node
and give each pair a shared, named ResourceClaim. The published results used
that placement.

</div>
<div data-recipe-framework="vllm" data-sku="gb200 b200 h200">

Use the [cluster Kustomization guide](https://github.com/ai-dynamo/dynamo/blob/main/recipes/templates/kustomize/README.md) to configure node placement, registry access, model storage, and networking. Set its single `resources` entry to `recipe.yaml`, then apply:

```bash
set -o pipefail
kustomize build --load-restrictor LoadRestrictionsNone "${CLUSTER_CONFIG}" | \
  kubectl apply --dry-run=server -f - -n "${NAMESPACE}"
kustomize build --load-restrictor LoadRestrictionsNone "${CLUSTER_CONFIG}" | \
  kubectl apply -f - -n "${NAMESPACE}"
```

</div>

<div data-recipe-framework="sglang" data-sku="gb200" data-variant="agg">

```bash
kubectl apply -f recipes/deepseek-v4.1-flash/sglang/agg-gb200/deploy.yaml -n "${NAMESPACE}"
```

</div>

<div data-recipe-framework="sglang" data-sku="gb200" data-variant="disagg">

```bash
kubectl apply -f recipes/deepseek-v4.1-flash/sglang/disagg-gb200/deploy-generic.yaml -n "${NAMESPACE}"
```

The [GKE variant](https://github.com/ai-dynamo/dynamo/blob/main/recipes/deepseek-v4.1-flash/sglang/disagg-gb200/deploy-gke-rdma.yaml) supplies provider RDMA settings.

</div>

## Smoke Test

Forward the selected deployment's frontend Service:

<div data-recipe-framework="vllm" data-sku="gb200" data-variant="agg">

```bash
kubectl port-forward svc/dsv41-flash-vllm-gb200-agg-agentic-frontend 8000:8000 -n "${NAMESPACE}"
```

</div>

<div data-recipe-framework="vllm" data-sku="gb200" data-variant="disagg">

```bash
kubectl port-forward svc/dsv41-flash-vllm-gb200-disagg-agentic-frontend 8000:8000 -n "${NAMESPACE}"
```

</div>

<div data-recipe-framework="vllm" data-sku="gb300" data-variant="disagg">

```bash
kubectl port-forward svc/dsv41-flash-vllm-gb300-disagg-agentic-frontend 8000:8000 -n "${NAMESPACE}"
```

</div>

<div data-recipe-framework="vllm" data-sku="b200" data-variant="agg">

```bash
kubectl port-forward svc/dsv41-flash-vllm-b200-agg-agentic-frontend 8000:8000 -n "${NAMESPACE}"
```

</div>

<div data-recipe-framework="vllm" data-sku="h200" data-variant="agg">

```bash
kubectl port-forward svc/dsv41-flash-vllm-h200-agg-agentic-frontend 8000:8000 -n "${NAMESPACE}"
```

</div>
<div data-recipe-framework="vllm" data-sku="h200" data-variant="disagg">

```bash
kubectl port-forward svc/dsv41-flash-vllm-h200-disagg-agentic-frontend 8000:8000 -n "${NAMESPACE}"
```

</div>

<div data-recipe-framework="vllm" data-sku="b200" data-variant="disagg">

```bash
kubectl port-forward svc/dsv41-flash-vllm-b200-disagg-agentic-frontend 8000:8000 -n "${NAMESPACE}"
```

</div>

<div data-recipe-framework="sglang" data-sku="gb200" data-variant="agg">

```bash
kubectl port-forward svc/deepseek-v41-flash-sglang-gb200-agg-frontend 8000:8000 -n "${NAMESPACE}"
```

</div>

<div data-recipe-framework="sglang" data-sku="gb200" data-variant="disagg">

```bash
kubectl port-forward svc/deepseek-v41-flash-sglang-gb200-disagg-frontend 8000:8000 -n "${NAMESPACE}"
```

</div>

<div data-recipe-framework="sglang" data-sku="gb300" data-variant="disagg">

```bash
kubectl port-forward svc/dsv41-flash-sglang-gb300-disagg-agentic-frontend 8000:8000 -n "${NAMESPACE}"
```

</div>

Send a request in a separate terminal:

```bash
curl -sS http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-ai/DeepSeek-V4.1-Flash","messages":[{"role":"user","content":"Reply with exactly: READY"}],"temperature":0,"max_tokens":512}'
```

Check that the response contains an answer.

<div data-recipe-framework="sglang" data-sku="gb200" data-variant="disagg">

For disaggregated SGLang, HTTP 200 can still contain `content: null` and zero completion tokens when KV transfer fails. Require a nonempty answer. The generic manifest forces Mooncake TCP with `MC_FORCE_TCP=1`; the GKE variant uses RDMA. If you select the NVLink fabric path, place both workers in one NVLink clique. A split can log `cuMemImportFromShareableHandle failed: 400` and return an empty answer.

</div>

## Measured Performance

<div data-recipe-framework="vllm" data-sku="gb300">

Results for the InferenceX AgentX workload: the public multi-turn coding-agent
trace (`semianalysis_cc_traces_weka_062126`) replayed for 3,600 s, with mean
input of 141,570 tokens and mean output of 1,028 tokens. The run used the
InferenceX AgentX harness with DSpark's acceptance length fixed at 3.51, as
InferenceX measures it, and two prefill workers per node; the checked-in
manifest uses real acceptance and one prefill worker per node. The run served
checkpoint snapshot `314113f8a7dadb388215396ba5fbee2c610a04d6`, and its
frontend and sidecar were Dynamo nightly `20261211-e7ebd6f`, because the 1.8.0
images were not yet published.

| Workload | Recipe | Framework | SKU | Concurrency | System output tok/s/GPU | User output tok/s (P50) | TTFT P50 (ms) | TTFT P90 (ms) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Agentic (AgentX coding-agent trace) | Disaggregated (7 DEP2 prefill, 1 DEP16 decode; Dynamo sidecar) | vLLM | GB300 | 6,600 | 8,558 | 149.08 | 2,329 | 8,519 |

Total throughput, input included, was 1,187,362 tok/s/GPU. The
[InferenceX run of the same configuration on Slurm](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/43089248484)
measured 8,419 output tok/s/GPU, 149.47 tok/s per user, and TTFT P50/P90 of
2,651/9,822 ms.

[Benchmark notes](https://github.com/ai-dynamo/dynamo/blob/main/recipes/deepseek-v4.1-flash/perf/README.md#gb300-sidecar-recipes).

</div>

<div data-recipe-framework="vllm" data-sku="gb200 b200 h200">

Results for the agentic workload (64K input tokens, 400 output tokens), using
eight B200, GB200, or H200 GPUs. Output throughput includes reasoning tokens.

| Workload | Recipe | Framework | SKU | Concurrency | System output tok/s/GPU | User output tok/s (P50) | TTFT P50 (ms) | TTFT P90 (ms) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Agentic (64K input, 400 output) | Aggregated (2 × TP4) | vLLM | B200 | 168 | 990.57 | 54.69 | 178.66 | 3,068.28 |
| Agentic (64K input, 400 output) | Disaggregated (1 prefill, 1 decode; TP4 each) | vLLM | B200 | 184 | 1,087.71 | 82.12 | 135.12 | 90,076.83 |
| Agentic (64K input, 400 output) | Aggregated (2 × TP4) | vLLM | GB200 | 168 | 953.08 | 51.83 | 286.75 | 3,524.82 |
| Agentic (64K input, 400 output) | Disaggregated (1 prefill, 1 decode; TP4 each) | vLLM | GB200 | 168 | 1,154.87 | 80.85 | 169.02 | 57,116.54 |
| Agentic (64K input, 400 output) | Aggregated (2 × TP4) | vLLM | H200 | 56 | 315.45 | 50.63 | 153.68 | 3,453.68 |
| Agentic (64K input, 400 output) | Disaggregated (1 prefill, 1 decode; TP4 each) | vLLM | H200 | 64 | 359.41 | 50.63 | 177.59 | 35,043.23 |

The catalog recommends GB200 disaggregated for maximum measured system output
throughput per GPU at these operating points.

For GB200 at the selected concurrency, disaggregated serving delivers 21%
more output tok/s/GPU and 56% more p50 user tok/s. TTFT p90 rises from
3.52 s to 57.12 s.

[Benchmark instructions and full TTFT/ITL distributions](https://github.com/ai-dynamo/dynamo/blob/main/recipes/deepseek-v4.1-flash/perf/README.md).

</div>

<div data-recipe-framework="sglang" data-sku="gb300">

Results for the InferenceX AgentX workload: the public multi-turn coding-agent
trace (`semianalysis_cc_traces_weka_062126`) replayed for 3,600 s, with mean
input of 140,448 tokens and mean output of 1,032 tokens. The run used the
InferenceX AgentX harness with DSpark's acceptance length fixed at 3.51, as
InferenceX measures it, two prefill workers per node, and the generic manifest;
the checked-in manifest uses real acceptance and one prefill worker per node.
The run served checkpoint snapshot `314113f8a7dadb388215396ba5fbee2c610a04d6`,
and its frontend and sidecar were Dynamo nightly `20261211-e7ebd6f`, because the
1.8.0 images were not yet published.

| Workload | Recipe | Framework | SKU | Concurrency | System output tok/s/GPU | User output tok/s (P50) | TTFT P50 (ms) | TTFT P90 (ms) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Agentic (AgentX coding-agent trace) | Disaggregated (7 DEP2 prefill, 1 DEP16 decode; Dynamo sidecar) | SGLang | GB300 | 6,600 | 8,247 | 153.07 | 4,796 | 11,796 |

Total throughput, input included, was 1,130,861 tok/s/GPU. That is 8% below the
[InferenceX run of the same configuration on Slurm](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/46147871534),
which measured 1,229,976 total and 8,827 output tok/s/GPU, 149.25 tok/s per
user, and TTFT P50/P90 of 1,880/6,738 ms. Per-user speed was 2.6% higher.

The run was limited by prefill: TTFT was about 2.5 times the InferenceX value,
while decode used about 30% of its KV cache. GPU placement of the Engram rows
leaves about 13.5 GB less HBM per prefill GPU for KV cache than InferenceX's
host placement. It is the only configuration difference, but it has not been
shown to cause the gap.

[Benchmark notes](https://github.com/ai-dynamo/dynamo/blob/main/recipes/deepseek-v4.1-flash/perf/README.md#gb300-sidecar-recipes).

</div>

<div data-recipe-framework="sglang" data-sku="gb200 b200 h200">

No published benchmark results.

</div>

## Configurations

<div data-recipe-framework="vllm" data-sku="gb300">

The GB300 recipe ports the InferenceX AgentX configuration at concurrency 6600
from Slurm to Kubernetes without changing engine settings. Each worker Pod runs
`vllm serve` with vLLM's gRPC server as the `main` container, and the Dynamo
sidecar as a native sidecar container that reaches it on loopback. The Dynamo
sidecar handles the `deepseek_v41` reasoning and tool-call parsing.

| Setting | Prefill (7 workers) | Decode (1 worker) |
| --- | --- | --- |
| Parallelism | DEP2: TP1, DP2, expert parallel | DEP16 over four Pods: TP1, DP16, expert parallel, hybrid load-balanced DP |
| Speculative decoding | DSpark, 5 draft tokens | DSpark, 5 draft tokens, fused Markov |
| MoE backend | `deep_gemm_mega_moe` | `deep_gemm_mega_moe` |
| Attention backend | `FLASHMLA_MEGA_ATTN_DSV41`, MXFP4 indexer KV, sparse logits | `FLASHMLA_MEGA_ATTN_DSV41`, MXFP4 indexer KV, sparse logits |
| KV cache dtype | `fp8` | `fp8` |
| EPLB | `symm_mem`, 2 redundant experts | `symm_mem`, 16 redundant experts |
| Max context tokens | 1,048,576 | 1,048,576 |
| Max sequences | 64 | 128 |
| Max batched tokens | 32,768 | 1,280 |
| Prefix caching | On, plus a 170 GiB host-memory tier per rank | Off |
| KV transfer | NIXL push over UCX `cuda_ipc` across MNNVL | NIXL consumer |

The frontend routes prefill with KV-aware routing and soft session affinity
(4-hour TTL), predicting cache state from its own routing decisions rather than
engine KV events, and sends decode to the least-loaded DP rank.

</div>

<div data-recipe-framework="vllm" data-sku="gb200 b200 h200">

All vLLM targets use expert parallelism, expert load balancing (EPLB), KV-aware
routing, and DSpark with three draft tokens and block verification. Adaptive
verification is disabled. They serve text using the `deepseek_v41` reasoning
and tool-call parsers. In the table below, P/D means prefill/decode.

| Setting | B200 / GB200 aggregated | B200 disaggregated | GB200 disaggregated | H200 aggregated | H200 disaggregated |
| --- | --- | --- | --- | --- | --- |
| MoE backend | `deep_gemm_mega_moe` | `deep_gemm_mega_moe` | `deep_gemm_mega_moe` | `flashinfer_cutlass` | `flashinfer_cutlass` |
| KV cache dtype | `fp8_ds_mla` | Auto (`nvfp4_ds_mla`) | `fp8_ds_mla` | `fp8_ds_mla` | `fp8_ds_mla` |
| Attention backend | `FLASHMLA_MEGA_ATTN_DSV41` | `FLASHMLA_MEGA_ATTN_DSV41` | `FLASHMLA_MEGA_ATTN_DSV41` | Runtime default | Runtime default |
| Sparse indexer | MXFP4 KV, sparse logits | MXFP4 KV, sparse logits | MXFP4 KV, sparse logits | Runtime default | Runtime default |
| EPLB communicator | `torch_gloo` | `torch_gloo` | `torch_gloo` | Runtime default | Runtime default |
| Max context tokens | 1,048,576 | Runtime default | 1,048,576 | Model default (1,048,576) | Model default (1,048,576) |
| Max sequences | 1,024 | Runtime default | 1,024 | 1,024 | 1,024 |
| Max batched tokens | 16,384 | 32,768 P / runtime default D | 16,384 | 8,192 | 8,192 |
| GPU memory utilization | 0.92 | Runtime default | 0.92 | 0.92 | 0.92 |
| KV block size | 128 | Runtime default | 128 | Runtime default | Runtime default |
| Max CUDA graph capture size | 512 | 512 P / 1,024 D | 512 P / 1,024 D | 512 | 512 |
| Long-prefill threshold | Unset | 4,096 P | 4,096 P | Unset | Unset |
| Prefix-cache retention interval | 1,024 | 1,024 | 1,024 | 1,024 | 1,024 |
| Conditional disaggregation | N/A | `isl_bounding` | Enabled, default policy | N/A | `isl_bounding` |
| KV transfer | N/A | NIXL/UCX over InfiniBand | NIXL/UCX within one NVLink clique | N/A | NIXL/UCX over InfiniBand |

Aggregated targets and H200 disaggregated set the decode-active-request weight
to 50. B200 and H200 disaggregated use `isl_bounding` with effective-input
threshold 2,048, input-ratio threshold 0.70, and decode-busy threshold 0.50.
With the measured image, both B200 disaggregated workers logged
`Using DeepSeek's nvfp4_ds_mla KV cache format` when `kv_cache_dtype=auto`.
See the linked Kustomize sources for the complete flags and container images.

</div>

<div data-recipe-framework="sglang" data-sku="gb300">

The GB300 recipe ports the InferenceX AgentX configuration at concurrency 6600
from Slurm to Kubernetes without changing engine settings. Each worker Pod runs
SGLang's Rust server (`SGLANG_RUST_SERVER=1`) as the `main` container, and the
Dynamo sidecar as a native sidecar container that reaches it over gRPC on
loopback and serves every local rank. The Dynamo sidecar handles the
`deepseek_v41` reasoning and tool-call parsing.

| Setting | Prefill (7 workers) | Decode (1 worker) |
| --- | --- | --- |
| Parallelism | DEP2: TP2, attention DP2, expert parallel | DEP16 over four Pods: TP16, attention DP16, expert parallel, `total_tokens` DP load balancing |
| Speculative decoding | DSpark, block size 5 | DSpark, block size 5 |
| MoE all-to-all backend | `megamoe` | `megamoe` |
| Attention backend | `flashmla_mega` | `flashmla_mega` |
| EPLB | Off | 16 redundant experts, rebalanced every 15,000 iterations |
| Max running requests | 128 | 2,048 (CUDA graphs up to batch 128) |
| Chunked prefill / max prefill tokens | 65,536 / 32,768 | Runtime default |
| Static memory fraction | 0.85 | 0.75 |
| Prefix caching | On, plus a HiCache host-memory tier (2.9x the GPU pool, write-back) | Runtime default |
| Engram | Rows sharded across the 14 prefill ranks, in GPU memory | Reads rows from the prefill shards |
| KV transfer | Mooncake over MNNVL | Mooncake over MNNVL |

The frontend routes prefill with KV-aware routing and soft session affinity
(4-hour TTL), with its busy-worker thresholds off so prefill never waits on
decode load.

</div>

<div data-recipe-framework="sglang" data-sku="gb200 b200 h200">

The SGLang GB200 targets use the `dev.1` runtime. Aggregated serving enables
DSpark; disaggregated serving uses Mooncake without speculative decoding.

</div>

## Source

[Recipe sources](https://github.com/ai-dynamo/dynamo/tree/main/recipes/deepseek-v4.1-flash)
