---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Switch Engines
subtitle: Replace the engine behind a deployment while the frontend, routing, and clients stay as they are
---

The frontend, the router, and the OpenAI-compatible API do not depend on which engine runs the model. To move a deployment from one engine to another, you change only the worker: its image, its command, and the engine's own arguments. The frontend keeps running, keeps its URL, and picks up the new workers through discovery. This page shows the change on Kubernetes, where a DynamoGraphDeployment (DGD) holds both.

To choose an engine first, see [Choose an Engine](choose-an-engine.mdx). To move to a sidecar engine instead, see [Move an Engine to a Sidecar](move-to-a-sidecar.mdx).

## What Changes and What Stays

| Part of the deployment | When you switch engines |
| --- | --- |
| Frontend component, its image, flags, and Service | Stays. The frontend pod is not restarted. |
| Router mode and router flags on the frontend | Stay. |
| Client requests and the served model name | Stay, if you keep the served model name. |
| Worker image | Changes to the new engine's runtime image. |
| Worker command | Changes: `python3 -m dynamo.vllm`, `dynamo.sglang`, or `dynamo.trtllm`. |
| Engine arguments | Change to the new engine's names for the same settings (table below). |
| `spec.backendFramework` | Immutable by default. A DGD that sets it needs a new DGD to change engines, or, from operator v1.8.0, the opt-in annotation described in [Change the backend framework](../../../../reference/kubernetes-api/dynamo-graph-deployment.mdx#change-the-backend-framework). |

The worker passes engine arguments straight to the engine, so the names follow the engine:

| Setting | vLLM | SGLang | TensorRT-LLM |
| --- | --- | --- | --- |
| Model | `--model` | `--model-path` | `--model-path` |
| Name clients send | `--served-model-name` | `--served-model-name` | `--served-model-name` |
| Tensor parallelism | `--tensor-parallel-size` | `--tp` | `tensor_parallel_size` in the engine YAML |
| Other engine settings | Any vLLM engine argument | Any SGLang server argument | `--extra-engine-args <file.yaml>` |

Each engine's full argument list, and the arguments Dynamo adds, are in its reference guide: [vLLM](vllm/reference-guide.md), [SGLang](sglang/reference-guide.md), [TensorRT-LLM](tensorrt-llm/reference-guide.md). Features that need engine flags, such as [disaggregation](disaggregation.mdx), use different flags per engine; check each feature's page.

## Switch the Worker on Kubernetes

This example starts from the vLLM aggregated example, [`examples/backends/vllm/deploy/agg.yaml`](https://github.com/ai-dynamo/dynamo/blob/main/examples/backends/vllm/deploy/agg.yaml), and moves its worker to SGLang.

<Steps>
<Step title="Note the frontend pod">

Record the frontend pod's UID so you can check later that it was not replaced:

```bash
kubectl get pods -n <namespace> -o custom-columns=NAME:.metadata.name,UID:.metadata.uid | grep frontend
```

</Step>
<Step title="Change the worker component">

Edit only the worker component. Keep its `name` and `type`, change the image and command, and translate the engine arguments. For vLLM to SGLang, the change is:

```yaml
  - name: worker
    type: worker
    podTemplate:
      spec:
        containers:
        - name: main
          image: nvcr.io/nvidia/ai-dynamo/sglang-runtime:<version>   # was vllm-runtime
          command: [python3, -m, dynamo.sglang]                      # was dynamo.vllm
          args:
          - --model-path                                             # was --model
          - Qwen/Qwen3-0.6B
          - --served-model-name
          - Qwen/Qwen3-0.6B
          - --page-size
          - "16"
          - --tp
          - "1"
          - --trust-remote-code
          workingDir: /workspace/examples/backends/sglang
```

The arguments come from the SGLang example, [`examples/backends/sglang/deploy/agg.yaml`](https://github.com/ai-dynamo/dynamo/blob/main/examples/backends/sglang/deploy/agg.yaml). Leave the frontend component unchanged.

</Step>
<Step title="Apply the change">

```bash
kubectl apply -n <namespace> -f agg.yaml
```

The operator replaces the worker pod. The new worker loads the model and registers with discovery, and the frontend adds it to the model's workers.

</Step>
<Step title="Verify the switch">

Wait for the DGD to report ready, then check that the frontend pod has the same UID as before and that the model still answers:

```bash
kubectl get dgd -n <namespace>
kubectl get pods -n <namespace> -o custom-columns=NAME:.metadata.name,UID:.metadata.uid | grep frontend
kubectl port-forward -n <namespace> svc/<dgd-name>-frontend 8000:8000 &
curl -s localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-0.6B","messages":[{"role":"user","content":"Hello"}],"max_tokens":32}'
```

To confirm which engine now serves the model, see [Verify a Worker Registered](verify-a-worker.mdx).

</Step>
</Steps>

## Local Deployments

On a single machine, the frontend command is the same for every engine, so the frontend keeps running while you replace the worker process. The worker commands for each engine are in the [local Deployment Guide](../../../../cli/model-deployment/introduction.mdx).

## Related

- [Engines](overview.md): the engines Dynamo ships and how to choose.
- [Feature Support](../../../../reference/general/compatibility.mdx#feature-support): which features each engine supports.
- [Deploy with a DynamoGraphDeployment](../../../../kubernetes/model-deployment/deploy-with-dgd.md): the DGD structure.
