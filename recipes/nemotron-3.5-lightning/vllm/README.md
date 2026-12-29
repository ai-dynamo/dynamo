<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Nemotron 3.5 Lightning vLLM Recipes

Dynamo vLLM recipes for Nemotron 3.5 Lightning. H100 and H200 use
`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4`, while B200, GB200 and GB300 use
`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`. Aggregate and
disaggregated configurations are available as explained below.

## Configurations

| Hardware | Aggregate recipes | Disaggregated recipes | P/D transport |
|---|---|---|---|
| H100 | `agg-h100-{mtp,dflash,dspark}` | `disagg-h100-{dflash,dspark}` | AWS EFA / Libfabric |
| H200 | `agg-h200-{mtp,dflash,dspark}` | `disagg-h200-{dflash,dspark}` | UCX over IB/RDMA |
| B200 | `agg-b200-{mtp,dspark}-bf16` | `disagg-b200-dspark-bf16` | UCX over IB/RDMA |
| GB200 | `agg-gb200-{mtp,dspark}-bf16` | `disagg-gb200-{dflash,dspark}-bf16` | UCX/NIXL, cluster-specific fabric resources |
| GB300 | [DSpark](agg-gb300-dspark-bf16/deploy.yaml), [MTP](agg-gb300-mtp-bf16/deploy.yaml) | — | — |

B200, GB200 and GB300 directories use BF16 weights and include a `-bf16` suffix, for
example `agg-b200-dspark-bf16` and `disagg-gb200-dspark-bf16`.

Each recipe identifier corresponds to `identifier/deploy.yaml` in this directory.

### KV-aware aggregate DSpark variants

For users who want the highest-performing aggregate DSpark shape with KV-aware routing ready to deploy, the repo also includes event-backed KV-router variants. These keep the vLLM aggregate DSpark worker configuration, run four aggregate replicas, and publish KV-cache events to the frontend KV router. Start benchmark concurrency at approximately 4x the matching non-KV aggregate recommendation.

| Recipe | Worker replicas | Base concurrency | Suggested KV-router concurrency |
|---|---:|---:|---:|
| `agg-h100-dspark-kv-router` | 4 | 20 | 80 |
| `agg-h200-dspark-kv-router` | 4 | 20 | 80 |
| `agg-b200-dspark-kv-router-bf16` | 4 | 50 | 192 |

These recipes are provided for workloads that can benefit from distributing
reusable KV state across several workers, for example when a single worker sees
enough distinct long-prefix families to create KV-cache pressure. For the current
validation trace, KV-aware routing was not promoted over the single-worker
aggregate DSpark recipe: even H100, the lowest-VRAM SKU tested here, peaked at
only 38.1% GPU KV-cache usage in the one-worker full-trace run. The single
worker therefore had enough cache headroom to keep useful prefixes resident
without meaningful eviction pressure, while adding replicas split work across
more GPUs.

## Prerequisites

1. Dynamo Platform and the `DynamoGraphDeployment` CRD installed on the target
   Kubernetes cluster.
2. For GB300, follow the [GB300 steps below](#gb300) to populate the cache with
   the [pinned checkpoints](../README.md#gb300). For the other targets,
   create the shared model cache from `../model-cache/model-cache.yaml`, then run
   the matching NVFP4 or BF16 download Job with `hf-token-secret`.
3. An image-pull secret if your cluster requires one.
4. For disaggregated recipes that use AWS EFA, EFA userspace must be prepared by
   the user before deployment. These manifests request `vpc.amazonaws.com/efa`
   and select the NIXL LIBFABRIC backend, but they do not install AWS EFA
   packages during pod startup because non-AWS clusters should not run
   AWS-specific setup. See [EFA setup](efa.md) for validation and
   deployment-time setup options.

## GB300

The manifests use Dynamo 1.8.0 with vLLM 0.35.0. Both enable prefix caching, a 16,384-token batch budget and FlashInfer Mamba decode and prefill. MTP uses ReplaySSM to buffer recent state updates between checkpoint writes. DSpark keeps the default draft vocabulary.

Use one ARM64 node labeled `nvidia.com/gpu.product=NVIDIA-GB300`. The worker requests one GPU, 8 CPU cores and 128 GiB of memory, with 40 GiB of shared memory. The frontend requests 4 CPU cores and 16 GiB. Provide a writable ReadWriteMany PVC named `shared-model-cache` with at least 70 GiB free.

Both methods serve the same BF16 model. DSpark proposes seven tokens with the [NVFP4 draft](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4-DSpark) paired with the [BF16 base](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16). MTP proposes three tokens with the built-in prediction heads. The GB300 Job caches both pinned revisions so you can switch methods without downloading again.

Set `NAMESPACE` to an existing Dynamo namespace. If your cache uses other revisions, choose a separate namespace with its own PVC. The GB300 Job accepts anonymous access.

```bash
# From the repository root, edit storageClassName before creating a new PVC.
ROOT=recipes/nemotron-3.5-lightning
kubectl get pvc shared-model-cache -n "$NAMESPACE" ||
  kubectl apply -f "$ROOT/model-cache/model-cache.yaml" -n "$NAMESPACE"
kubectl apply -f "$ROOT/model-cache/model-download-gb300.yaml" -n "$NAMESPACE"
kubectl wait -n "$NAMESPACE" --for=condition=Complete job/lightning-gb300-download --timeout=3600s
```

After the cache Job completes, deploy one profile in the same shell.

```bash
METHOD=dspark  # or mtp
DGD_NAME="vllm-agg-gb300-${METHOD}-bf16"
MANIFEST="$ROOT/vllm/agg-gb300-${METHOD}-bf16/deploy.yaml"
kubectl apply -f "$MANIFEST" -n "$NAMESPACE"
kubectl wait -n "$NAMESPACE" --for=condition=Ready "dgd/$DGD_NAME" --timeout=30m
```

After the wait succeeds, forward the selected frontend in the same shell.

```bash
kubectl port-forward "svc/${DGD_NAME}-frontend" 8000:8000 -n "$NAMESPACE"
```

In another terminal, confirm the model ID and send a chat request.

```bash
curl -fsS http://localhost:8000/v1/models
curl -fsS http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16","messages":[{"role":"user","content":"Reply with OK."}],"max_tokens":64,"chat_template_kwargs":{"enable_thinking":false}}'
```

Run the [GB300 benchmark](../perf/README.md#gb300) with the default acceptance policy. Stop the port-forward and run `kubectl delete -n "$NAMESPACE" -f "$MANIFEST"` before changing `METHOD` on the same GPU. Keep the shared cache.

## Synthetic acceptance configuration

The earlier targets define `speculative-config` for standard serving and
`speculative-config-synthetic` for rows with a synthetic acceptance length.
For those rows, change the `SPECULATIVE_CONFIG` ConfigMap key to select synthetic
acceptance. The GB300 profiles provide only standard acceptance.

The synthetic acceptance lengths used in these configurations are based on
internal measurements.

## Notes

- GB200 and GB300 recipes use ARM-node scheduling.
- B200 recipes disable the FlashInfer FP8 ScaledMM linear kernel.
- `disagg-b200-dspark-bf16` sets `--attention-backend FLASH_ATTN` on both
  workers. With vLLM 0.32.0 (the Dynamo 1.7.0 vLLM runtime), the default
  FlashInfer backend on B200 gives the main attention layers a different
  kernel block size from the `TRITON_ATTN` DSpark draft, and NixlConnector
  fails at startup with `KV cache view cannot be partitioned into NIXL
  regions` (vllm-project/vllm#63997).
- Disaggregated recipes require matching speculative-decoding settings on the
  prefill and decode workers for compatible NIXL cache metadata.
- AWS EFA disaggregated recipes require the EFA userspace stack before
  deployment.
- Replace `your-image-pull-secret` and any cluster-specific networking resource
  names with values available in the target cluster.
