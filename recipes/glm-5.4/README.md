<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# GLM-5.4 with Dynamo and SGLang

**Experimental.** Aggregated serving of `zai-org/GLM-5.4` on four ARM64 GB300
GPUs: TP4, native MXFP8 weights, 32K context, and four running requests.
The example uses the existing `glm47` tool-call and `glm45` reasoning parsers.

## Build the Runtime

Build and push to a registry your cluster can access:

```bash
export GLM54_IMAGE=registry.example.com/dynamo-glm54-sglang:20261223
docker buildx build --platform linux/arm64 --push -t "$GLM54_IMAGE" \
  recipes/glm-5.4/container
```

The [Dockerfile](container/Dockerfile) pins the public SGLang GLM-5.4 ARM64
base and Dynamo `1.9.0.dev20261223` wheels. `--no-deps` preserves the
model-specific engine packages; do not install `ai-dynamo[sglang]` over this
base. Use the upstream image according to its license and distribution terms.

## Deploy

Requires the Dynamo operator with `nvidia.com/v1beta1` support and NVIDIA
ComputeDomain/Dynamic Resource Allocation support for the GB300 NVLink channel.
Use an authorized namespace and a populated `shared-model-cache` PVC. For a
new cache, the supplied PVC requests 1 TiB using the default storage class,
which must support ReadWriteMany. Skip PVC creation when reusing a cache.

```bash
export NAMESPACE=glm54
kubectl create namespace "$NAMESPACE"
kubectl apply -f recipes/glm-5.4/model-cache/model-cache.yaml -n "$NAMESPACE"
kubectl apply -f recipes/glm-5.4/model-cache/model-download.yaml -n "$NAMESPACE"
kubectl wait --for=condition=Complete job/glm54-model-download \
  -n "$NAMESPACE" --timeout=7200s
```

Make a private copy with your image reference:

```bash
export GLM54_BASE="$(mktemp /tmp/glm54-deploy.XXXXXX.yaml)"
sed "s|dynamo-glm54-sglang:20261223|${GLM54_IMAGE}|g" \
  recipes/glm-5.4/sglang/agg-gb300/deploy.yaml > "$GLM54_BASE"
```

Follow the [cluster Kustomization starter](../templates/kustomize/README.md)
to fill your private cluster bindings. Point its resource at `GLM54_BASE`,
select ARM64 GB300 worker placement, and configure registry access and storage.
Set `GLM54_CLUSTER_CONFIG` to the filled directory, then validate and apply:

```bash
python3 scripts/validate-recipe-kustomization.py \
  "$GLM54_BASE" "$GLM54_CLUSTER_CONFIG/kustomization.yaml"
kustomize build --load-restrictor LoadRestrictionsNone "$GLM54_CLUSTER_CONFIG" \
  > /tmp/glm54-rendered.yaml
kubectl apply --dry-run=server -f /tmp/glm54-rendered.yaml -n "$NAMESPACE"
kubectl apply -f /tmp/glm54-rendered.yaml -n "$NAMESPACE"
```

Use standalone Kustomize v5.8.1. Cold weight loading and kernel warmup took
about an hour in testing; wait for both frontend and worker readiness.

## Smoke Test

```bash
kubectl port-forward svc/glm54-sglang-agg-frontend 8000:8000 -n "$NAMESPACE"
```

In another terminal:

```bash
curl --fail-with-body http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"zai-org/GLM-5.4","messages":[{"role":"user","content":"What is 2 + 2?"}],"temperature":0,"max_tokens":1024}'
```

Expect a visible answer in `choices[0].message.content`; the model also emits
reasoning. Historical chat and tool-call tests used these runtime settings in
a plain Kubernetes Deployment. This beta manifest and public image build have
static validation only. Tool-history requests with `tool_choice:none` and
legacy guided output retain known failures; full qualification remains open.
