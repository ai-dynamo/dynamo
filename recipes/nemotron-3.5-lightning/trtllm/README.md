<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Nemotron 3.5 Lightning TensorRT-LLM Recipes

Aggregate Dynamo TensorRT-LLM recipes for Nemotron 3.5 Lightning. H100 and H200
use the NVFP4 checkpoint. B200, GB200 and GB300 use
`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`.

## Configurations

| Hardware | Recipe | Speculative decoding |
|---|---|---|
| H100 | `agg-h100-mtp/deploy.yaml` | MTP |
| H200 | `agg-h200-mtp/deploy.yaml` | MTP |
| B200 | `agg-b200-bf16/deploy.yaml` | None |
| B200 | `agg-b200-mtp-bf16/deploy.yaml` | MTP |
| GB200 | `agg-gb200-bf16/deploy.yaml` | None |
| GB200 | `agg-gb200-mtp-bf16/deploy.yaml` | MTP |
| GB300 | [agg-gb300-bf16/deploy.yaml](agg-gb300-bf16/deploy.yaml) | None |
| GB300 | [agg-gb300-mtp-bf16/deploy.yaml](agg-gb300-mtp-bf16/deploy.yaml) | MTP |

B200, GB200 and GB300 recipes include `-bf16` in the recipe directory and Kubernetes
resource names, for example `agg-b200-mtp-bf16/deploy.yaml`.

## Platform notes

GB200 and GB300 manifests select ARM nodes.

## Prerequisites

1. Dynamo Platform and the `DynamoGraphDeployment` CRD installed on the target
   Kubernetes cluster.
2. For GB300, follow the [GB300 steps below](#gb300) to populate the cache with
   the [pinned checkpoints](../README.md#gb300). For the other targets,
   create the shared model cache from `../model-cache/model-cache.yaml`, then run
   the matching NVFP4 or BF16 download Job with `hf-token-secret`.
3. An image-pull secret if your cluster requires one.

## GB300

Use one ARM64 node labeled `nvidia.com/gpu.product=NVIDIA-GB300`. The worker requests one GPU, 8 CPU cores and 128 GiB of memory, with 40 GiB of shared memory. The frontend requests 4 CPU cores and 16 GiB. Provide a writable ReadWriteMany PVC named `shared-model-cache` with at least 70 GiB free.

Both experimental targets use TensorRT-LLM 1.3.0rc24 in the Lightning-specific Dynamo runtime, with TP1, FP8 KV cache and the BF16 base checkpoint. Choose three-token MTP or standard decoding. Neither TensorRT-LLM profile requires an external draft model. The shared GB300 download Job also stages the DSpark draft for vLLM.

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
METHOD=trt-mtp  # or trt-base
case "$METHOD" in
  trt-mtp)  PROFILE=agg-gb300-mtp-bf16 ;;
  trt-base) PROFILE=agg-gb300-bf16 ;;
esac
DGD_NAME="trtllm-$PROFILE"
MANIFEST="$ROOT/trtllm/$PROFILE/deploy.yaml"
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

Run the [GB300 benchmark](../perf/README.md#gb300-tensorrt-llm) with the default acceptance policy. Stop the port-forward and run `kubectl delete -n "$NAMESPACE" -f "$MANIFEST"` before changing `METHOD` on the same GPU. Keep the shared cache.

## Quick start

### B200 example

```bash
export NAMESPACE=your-namespace
RECIPE=agg-b200-mtp-bf16

kubectl apply -n "${NAMESPACE}" -f "${RECIPE}/deploy.yaml"
kubectl get dgd -n "${NAMESPACE}" trtllm-agg-b200-mtp-bf16 -w
```

Port-forward the frontend service:

```bash
kubectl port-forward -n "${NAMESPACE}" \
  svc/trtllm-agg-b200-mtp-bf16-frontend 8000:8000
```

```bash
curl http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
    "messages": [{"role": "user", "content": "Say OK."}],
    "max_tokens": 128,
    "temperature": 0
  }'
```

## Notes

- MTP and no-spec recipes are separate serving configurations with their own
  manifest-level engine settings.
- Replace `your-image-pull-secret` with the image-pull secret available in the
  target namespace.
