<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# GLM-5.4 with Dynamo and SGLang

**Experimental.** Run `zai-org/GLM-5.4` with NVIDIA Dynamo and SGLang on
**four ARM64 GB300 GPUs, TP4, aggregated serving**. The example retains the
native MXFP8 checkpoint, 32,768-token context, and four running requests from
the December 23, 2026 experiments. Existing `glm47` tool-call and `glm45`
reasoning parsers handled the tested chat and tool-call paths without
model-specific Dynamo code changes.

The [deployment](sglang/agg-gb300/deploy.yaml) follows the current portable
`nvidia.com/v1beta1` recipe structure. It adapts the tested runtime settings
from a plain Kubernetes Deployment; this beta manifest and the image build
below have not been rerun on GPUs. See the [model recipe page](https://github.com/ai-dynamo/dynamo/blob/main/docs/fern/pages/recipes/model-recipes/glm-5-4.mdx)
for the historical suite results and known limitations.

## Prerequisites

- A Kubernetes cluster with the Dynamo operator supporting `nvidia.com/v1beta1`.
- Four GB300 GPUs on one ARM64 node, with at least 512 GiB of allocatable host
  memory for the worker. The example's host-memory limit is 800 GiB.
- NVIDIA ComputeDomain/Dynamic Resource Allocation support for the worker's
  multi-node NVLink (MNNVL) channel. The worker is single-node; the channel
  enables the tested GB300 collective configuration.
- A namespace-local `shared-model-cache` PersistentVolumeClaim (PVC), with at
  least 727 GiB free for the pinned checkpoint. The supplied PVC requests 1 TiB.
- Docker Buildx, `kubectl`, standalone Kustomize v5.8.1, Python with PyYAML,
  and a checkout of this repository.

Run the following commands from the repository root. Use your cluster's
authorized namespace:

```bash
export NAMESPACE=glm54
kubectl create namespace "$NAMESPACE"
```

## Build the Runtime Image

The [Dockerfile](container/Dockerfile) starts from the public
`lmsysorg/sglang:glm-5.4` ARM64 manifest, pinned by digest. It installs only
the public `ai-dynamo` and `ai-dynamo-runtime` wheels at
`1.9.0.dev20261223`, with SHA256 hashes in
[requirements.txt](container/requirements.txt). These are the tested runtime
versions, independent of the Git revision containing this example.
Both deployment components set `runtimeVersionOverride: "1.9.0"` so the
operator can resolve Dynamo compatibility when you use your own image tag or
digest. Update that value together with the wheels when changing the runtime.

Build locally, then tag and push to a registry your cluster can pull from.
Replace the example registry below with your own:

```bash
docker buildx build --platform linux/arm64 --load \
  -t dynamo-glm54-sglang:20261223 recipes/glm-5.4/container
export GLM54_IMAGE=registry.example.com/dynamo-glm54-sglang:20261223
docker tag dynamo-glm54-sglang:20261223 "$GLM54_IMAGE"
docker push "$GLM54_IMAGE"
```

Use the upstream image according to its license and distribution terms.
The build uses `--no-deps` to preserve the model-specific SGLang, Torch,
Transformers, and kernel packages. Do not install `ai-dynamo[sglang]` over this
base: its backend dependency pins can replace that stack. Updating either the
base or wheels requires new runtime validation.

The pinned SGLang base has an inherited `--help` formatting error. The build
checks `import dynamo.llm` instead of invoking `dynamo.sglang --help`;
ordinary worker argument parsing worked in the historical run.

## Prepare the Model Cache

The checkpoint revision is
`e123c583d8cea643b7fec941d9b4b925a4ca4c2b`. Reuse an existing
`shared-model-cache` PVC when it has sufficient space, skipping the first
command below. To provision a new cache using the default storage class, apply
the [PVC manifest](model-cache/model-cache.yaml). The class must support the
requested access mode and capacity. If your storage policy requires changes,
apply your private customized PVC manifest instead of the first command.

```bash
kubectl apply -f recipes/glm-5.4/model-cache/model-cache.yaml -n "$NAMESPACE"
kubectl apply -f recipes/glm-5.4/model-cache/model-download.yaml -n "$NAMESPACE"
kubectl wait --for=condition=Complete job/glm54-model-download \
  -n "$NAMESPACE" --timeout=7200s
```

The CPU-only Job downloads the public checkpoint without reserving GPUs.
The worker mounts the cache read-only at `/shared-model-cache` and loads the
exact snapshot in offline mode. Supply any required Hugging Face credentials
through your own namespace-local Secret and private Job customization.

## Deploy

The portable base uses the local image name from the build command. Make a
private copy with your registry reference:

```bash
export GLM54_BASE="$(mktemp /tmp/glm54-deploy.XXXXXX.yaml)"
sed "s|dynamo-glm54-sglang:20261223|${GLM54_IMAGE}|g" \
  recipes/glm-5.4/sglang/agg-gb300/deploy.yaml > "$GLM54_BASE"
```

Follow the [beta cluster Kustomization starter](../templates/kustomize/README.md)
to copy and fill a private cluster configuration. Point its `resources` entry
at the absolute path in `GLM54_BASE`. Configure GB300 ARM64 worker placement,
required tolerations, registry access, and the ComputeDomain driver bindings
for your cluster. Retain cache binding only if your physical PVC has a
different name. Keep all cluster identities and credentials outside this recipe.

Set `GLM54_CLUSTER_CONFIG` to that filled directory, then validate and apply:

```bash
export GLM54_CLUSTER_CONFIG=/path/to/your/filled/cluster-config
python3 scripts/validate-recipe-kustomization.py \
  "$GLM54_BASE" "$GLM54_CLUSTER_CONFIG/kustomization.yaml" \
  --kustomize-bin "$(command -v kustomize)"
kustomize build --load-restrictor LoadRestrictionsNone "$GLM54_CLUSTER_CONFIG" \
  > /tmp/glm54-rendered.yaml
kubectl apply --dry-run=server -f /tmp/glm54-rendered.yaml -n "$NAMESPACE"
kubectl apply -f /tmp/glm54-rendered.yaml -n "$NAMESPACE"
kubectl get dynamographdeployment,pods -n "$NAMESPACE"
```

The operator manages discovery and the frontend/worker Pods. The worker uses
TP4, `--context-length 32768`, `--max-running-requests 4`,
`--chunked-prefill-size 32768`, and `--mem-fraction-static 0.88`.
It explicitly sets both Dynamo parser selectors and SGLang's native
`--reasoning-parser glm45` for guided decoding. Dynamo does not infer those
selectors from the model name.

Allow time for cold startup: the original run spent about 33 minutes loading
weights and another 20 minutes allocating caches, autotuning, and capturing
graphs. The portable base relies on the operator's two-hour worker startup
budget; adapt cluster-wide probe policy through the private starter when
needed. Wait for the frontend and worker to be ready before testing.

## Smoke Test

Forward the frontend port:

```bash
kubectl port-forward svc/glm54-sglang-agg-frontend 8000:8000 -n "$NAMESPACE"
```

In another terminal, verify registration and request a visible answer:

```bash
curl --fail-with-body http://localhost:8000/v1/models
curl --fail-with-body http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"zai-org/GLM-5.4","messages":[{"role":"user","content":"What is 2 + 2?"}],"temperature":0,"max_tokens":1024}'
```

Expect the model ID `zai-org/GLM-5.4` and an answer in
`choices[0].message.content`. The model reasons before answering; do not
require a thinking-off mode or use a token limit too small for a final answer.

Exercise a required tool call:

```bash
curl --fail-with-body http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"zai-org/GLM-5.4","messages":[{"role":"user","content":"Use get_weather to check the weather in Tokyo."}],"tools":[{"type":"function","function":{"name":"get_weather","description":"Get the weather for a city.","parameters":{"type":"object","properties":{"location":{"type":"string"}},"required":["location"]}}}],"tool_choice":"required","temperature":0,"max_tokens":1024}'
```

Expect a structured `get_weather` entry in `choices[0].message.tool_calls`
with valid JSON arguments identifying Tokyo. Add `"stream":true` to either
request to exercise the streaming path.

## Validation Scope

The original runtime passed chat, automatic/required tool calls, and
tool-result follow-ups in both response modes. The full dashboard selections
scored 489/526 for Dynamo's Rust chat processor and 485/526 for SGLang's Python
chat processor, sharing one worker. Each total includes ten preflight failures
that sent no model request. This base selects the Dynamo chat processor.

Known failures remain in tool-history requests with `tool_choice:none` and
legacy guided output. Supplemental guided-output checks passed 2/10. The
[model recipe page](https://github.com/ai-dynamo/dynamo/blob/main/docs/fern/pages/recipes/model-recipes/glm-5-4.mdx#known-limitations)
records these limits. No disaggregated, long-context, or performance
qualification is claimed. Static manifest checks do not replace admission,
readiness, and API testing on your target cluster.

## Cleanup

Delete the resources from your rendered deployment after testing:

```bash
kubectl delete -f /tmp/glm54-rendered.yaml -n "$NAMESPACE"
```

The model-cache PVC and download Job are managed separately and remain available
for reuse.
