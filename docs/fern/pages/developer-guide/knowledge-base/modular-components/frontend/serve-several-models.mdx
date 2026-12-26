---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Serve Several Models from One Frontend
subtitle: Register each model in its own namespace, list the models, and pick one per request
---

One frontend serves every model that the workers it discovers register. Clients choose a model with the request's `model` field, and the frontend uses that model's tokenizer, chat template and parsers. This page starts two models behind one frontend on one host. On Kubernetes, each DynamoGraphDeployment runs its own frontend; to put several deployments behind one address, use the [Inference Gateway](../../../../kubernetes/kv-aware-routing/gateway-api.mdx).

![A client sends a chat request that names Qwen/Qwen3-0.6B. Inside Dynamo, the frontend holds one pipeline per model, Qwen3 and Qwen2.5, each with its own tokenizer and template. The Qwen3 pipeline sends tokens to the Qwen3 worker in namespace qwen3. Each worker, the Qwen3 worker in namespace qwen3 and the Qwen2.5 worker in namespace qwen25, sends its model card and files to the frontend.](../../../../../assets/img/frontend-several-models.svg)

## How the Frontend Tells Models Apart

Each worker registers a model card in discovery under an endpoint, `namespace.component.endpoint`, which is `dynamo.backend.generate` unless you change it. An endpoint holds one model. A second worker that registers a different model on the same endpoint stops at startup with:

```text
Cannot register model 'Qwen/Qwen3-0.6B' on endpoint 'dynamo/backend/generate': a different model 'Qwen/Qwen2.5-0.5B-Instruct' is already registered there
```

So give each model its own namespace. Workers that register the **same** model in one namespace are replicas, and the router balances across them.

## Before You Begin

- The [CLI quickstart](../../../../cli/getting-started/quickstart.mdx) working on your host, for one model.
- One GPU per model. To share one GPU, cap each vLLM worker's memory, for example with `--gpu-memory-utilization 0.3`.

## Start Two Models

<Steps>
<Step title="Start the frontend">

```bash
python3 -m dynamo.frontend --discovery-backend file
```

</Step>
<Step title="Start one worker per model, each in its own namespace">

Give each worker its own GPU, namespace and system port. The system port also serves the model's config and tokenizer files to the frontend.

<Tabs>
<Tab title="In-process worker">

```bash
CUDA_VISIBLE_DEVICES=0 DYN_SYSTEM_PORT=8081 python3 -m dynamo.vllm --discovery-backend file \
  --namespace qwen3 --model Qwen/Qwen3-0.6B
```

```bash
CUDA_VISIBLE_DEVICES=1 DYN_SYSTEM_PORT=8082 python3 -m dynamo.vllm --discovery-backend file \
  --namespace qwen25 --model Qwen/Qwen2.5-0.5B-Instruct
```

`dynamo.sglang` and `dynamo.trtllm` take the same `--namespace` flag.

</Tab>
<Tab title="Sidecar">

Start each engine as on [vLLM Sidecar](../../concepts/system-architecture/sidecar-backends.mdx), with its own gRPC port, then pass `--namespace` to each sidecar:

```bash
DYN_SYSTEM_PORT=8081 dynamo-vllm-sidecar --grpc-endpoint 127.0.0.1:30001 --namespace qwen3
```

```bash
DYN_SYSTEM_PORT=8082 dynamo-vllm-sidecar --grpc-endpoint 127.0.0.1:30002 --namespace qwen25
```

The SGLang and TensorRT-LLM sidecars take the same flag.

</Tab>
</Tabs>

</Step>
<Step title="List the models">

```bash
curl -s localhost:8000/v1/models | python3 -m json.tool
```

The `data` list has one entry per model, with `"id": "Qwen/Qwen3-0.6B"` and `"id": "Qwen/Qwen2.5-0.5B-Instruct"`. A model appears once its worker has registered. To wait for one model, poll `/v1/models/<model>/ready` until it returns `200`.

</Step>
<Step title="Send a request to each model">

```bash
for m in Qwen/Qwen3-0.6B Qwen/Qwen2.5-0.5B-Instruct; do
  curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
    -d "{\"model\":\"$m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":8}"
  echo
done
```

Each response names its model. The same message counts a different number of `prompt_tokens` for each model, because each model's own chat template and tokenizer render it.

</Step>
</Steps>

## Choose What Each Frontend Serves

- **Serve a subset.** Start the frontend with `--namespace qwen3` to serve only that namespace, or `--namespace-prefix` to serve every namespace that starts with a prefix. See [Configure the Frontend](configure-the-frontend.mdx#configure-the-frontend).
- **Rename a model.** The name clients send is the worker's served model name: `--served-model-name` on vLLM and SGLang workers.
- **Same model in two namespaces.** The frontend adds both as worker sets of one model and sends each request to one of them, picked at random in proportion to their worker counts. Use this to move traffic from one pool of workers to another; to keep two configurations apart, give them different model names.

## Related Topics

- [Verify and Monitor the Frontend](verify-and-monitor-the-frontend.mdx): per-model readiness and metrics.
- [Troubleshoot the Frontend](troubleshoot-the-frontend.mdx): a model that is missing from `/v1/models`.
- [Life of a Request](../../concepts/system-architecture/life-of-a-request.md): what the frontend does with each request.
