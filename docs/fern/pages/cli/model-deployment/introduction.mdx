---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Model Deployment
description: Deploy and serve a model locally with a Dynamo backend
---

import { DeploymentPathSwitch } from "@/components/DeploymentPathSwitch";

<DeploymentPathSwitch />

This guide walks through the basic **aggregated deployment** flow: a single frontend plus one worker serving a model behind an OpenAI-compatible endpoint. It assumes you have **one node with one or more GPUs** — everything below runs on that single machine. Multi-node and other patterns build on this same flow.

A deployment is always a **frontend** (`python -m dynamo.frontend`, the HTTP ingress) plus **one or more workers** (`python -m dynamo.<backend>`, which wrap an inference engine). Workers register with the frontend automatically on startup. The steps below start one of each.

<Note>
The steps below run the engine inside the Dynamo worker. To run a stock vLLM, SGLang,
or TensorRT-LLM server instead, with Dynamo beside it in a sidecar,
see [Deploy with a Sidecar Engine](deploy-with-a-sidecar-engine.mdx). To compare the two,
see [In-Process and Sidecar Engines](../../developer-guide/knowledge-base/concepts/system-architecture/sidecar-backends.mdx).
</Note>

> **Prerequisites.** Dynamo installed for your backend (see the [installation guide](../installation/install-dynamo.mdx)), and etcd + NATS reachable on localhost so the frontend and worker can discover each other:
>
> ```bash
> docker compose -f dev/docker-compose.yml up -d
> ```

<Note>
If you installed with the **prebuilt container**, run every command below *inside* the container. `docker exec` into it first:

```bash
docker exec -it <container_id> bash
```
</Note>

<Steps toc={true}>
  <Step title="Choose your model">
    Pick any model from Hugging Face (or a local path). This guide uses `Qwen/Qwen3-0.6B`, which fits comfortably on a single GPU. Note the identifier — you pass it to the worker in **Start the worker** and reference it in your requests.

    ```bash
    export MODEL="Qwen/Qwen3-0.6B"
    ```

    Larger models may need more than one GPU — see **Set parallelism** for how to size that.
  </Step>

  <Step title="Start the frontend">
    The frontend serves the OpenAI-compatible HTTP API on port 8000 and routes requests to any workers that register with it. This command is the same regardless of which backend or model you use — run it once and leave it running.

    ```bash
    python -m dynamo.frontend --http-port 8000
    ```

    It will report that it is waiting for workers.
  </Step>

  <Step title="Choose a backend">
    A worker runs one of three inference backends. All three expose the same OpenAI-compatible API through the frontend and support the same deployment patterns — they differ in performance characteristics and model coverage:

    - **[vLLM](../../developer-guide/knowledge-base/modular-components/backends/vllm/overview.md)** (`dynamo.vllm`) — broad model coverage and a mature feature set.
    - **[SGLang](../../developer-guide/knowledge-base/modular-components/backends/sglang/overview.md)** (`dynamo.sglang`) — high-throughput serving with RadixAttention.
    - **[TensorRT-LLM](../../developer-guide/knowledge-base/modular-components/backends/tensorrt-llm/overview.md)** (`dynamo.trtllm`) — NVIDIA-optimized inference for maximum performance.

    Not sure which to pick? See the [Compatibility](../../reference/general/compatibility.mdx) matrix for supported models and features per backend. Use your choice in the tabs for the next two steps.
  </Step>

  <Step title="Set parallelism (optional)">
    <Tip>
    Skip this step if your model fits on a single GPU — the defaults (parallelism size 1) are correct. Come back when you deploy a larger model.
    </Tip>

    Parallelism flags pool multiple GPUs into one worker so a model too large for a single GPU can fit. The main flag is **tensor parallelism (TP)**; pipeline parallelism (PP) and data parallelism (DP) are covered under [scaling](#scaling-and-larger-deployments). Add the flag for your backend to the worker command in the next step:

    <Tabs>
      <Tab title="vLLM" language="vllm">
        | Axis | Flag |
        |---|---|
        | Tensor parallel | `--tensor-parallel-size <N>` |
        | Pipeline parallel | `--pipeline-parallel-size <N>` |
        | Data parallel | `--data-parallel-size <N>` |
        | Expert parallel (MoE) | `--enable-expert-parallel` |

        ```bash
        # Example: pool 4 GPUs for one worker
        python -m dynamo.vllm --model $MODEL --tensor-parallel-size 4
        ```
      </Tab>
      <Tab title="SGLang" language="sglang">
        | Axis | Flag |
        |---|---|
        | Tensor parallel | `--tp <N>` |
        | Pipeline parallel | `--pp <N>` |
        | Data parallel | `--dp <N>` |
        | Expert parallel (MoE) | `--ep <N>` |

        ```bash
        # Example: pool 4 GPUs for one worker
        python -m dynamo.sglang --model-path $MODEL --tp 4
        ```
      </Tab>
      <Tab title="TensorRT-LLM" language="trtllm">
        Set the values in an engine-args YAML and pass it with `--extra-engine-args`:

        | Axis | YAML field |
        |---|---|
        | Tensor parallel | `tensor_parallel_size` |
        | Pipeline parallel | `pipeline_parallel_size` |
        | Expert parallel (MoE) | `moe_expert_parallel_size` |

        ```yaml
        # engine_config.yaml
        tensor_parallel_size: 4
        ```

        ```bash
        python -m dynamo.trtllm --model-path $MODEL --extra-engine-args engine_config.yaml
        ```
      </Tab>
    </Tabs>

    <Note>
    **If your model doesn't fit on one GPU, raise the tensor-parallel size** until the model fits — as long as the **combined VRAM across those GPUs** clears the model plus KV-cache headroom:

    ```
    weights + KV cache + overhead   ≤   (parallelism size) × (VRAM per GPU)
    ```

    Keep the parallelism size **≤ the number of GPUs on the node**, and use powers of 2 (2, 4, 8). See [Scaling and larger deployments](#scaling-and-larger-deployments) for sizing details and multi-node.
    </Note>
  </Step>

  <Step title="Start the worker">
    In a second terminal, start a worker for your chosen backend, adding any parallelism flags from the previous step. It loads the model, then registers with the frontend automatically. Note that vLLM uses `--model` while SGLang and TensorRT-LLM use `--model-path`.

    <Tabs>
      <Tab title="vLLM" language="vllm">
        ```bash
        python -m dynamo.vllm --model $MODEL --enforce-eager --max-model-len 4096
        ```

        `--enforce-eager` and `--max-model-len 4096` keep startup fast and memory low for this walkthrough; drop them for production.
      </Tab>
      <Tab title="SGLang" language="sglang">
        ```bash
        python -m dynamo.sglang --model-path $MODEL
        ```
      </Tab>
      <Tab title="TensorRT-LLM" language="trtllm">
        ```bash
        python -m dynamo.trtllm --model-path $MODEL
        ```

        TensorRT-LLM runs on sensible defaults with no extra configuration. To tune parallelism, batch sizes, or KV cache behavior, pass a YAML file with `--extra-engine-args engine_config.yaml`. See the [TensorRT-LLM guide](../../developer-guide/knowledge-base/modular-components/backends/tensorrt-llm/overview.md) for details.
      </Tab>
    </Tabs>

    Wait until the worker logs that the model has loaded and it has registered with the frontend.
  </Step>

  <Step title="Send a request">
    From any terminal, send an OpenAI-compatible request to the frontend:

    ```bash
    curl localhost:8000/v1/chat/completions \
      -H 'Content-Type: application/json' \
      -d '{
        "model": "Qwen/Qwen3-0.6B",
        "messages": [{"role": "user", "content": "Hello!"}],
        "max_tokens": 100
      }'
    ```

    You should get a completion back. You now have a working local deployment.
  </Step>
</Steps>

## Scaling and larger deployments

The flow above is one worker on one node. To go bigger, you change **flags on the worker** — the frontend command never changes, and you still run just one frontend.

### Sizing the GPU pool

The only hard requirement for a model to fit is that the **combined memory of the pooled GPUs** clears the model, with headroom for the KV cache and framework overhead:

```
weights + KV cache + overhead   ≤   (TP × PP) × VRAM per GPU
```

Estimate weights by multiplying the parameter count by the bytes per parameter for the checkpoint's dtype — **2 bytes** for BF16/FP16, **1 byte** for FP8/INT8, **0.5** for FP4. A 70B model in FP8 is ~70 GB of weights; in BF16, ~140 GB. Add ~10–15% overhead and leave a healthy remainder for the KV cache — that leftover VRAM is what determines how much concurrency and context length you can serve. The **minimum GPUs** to fit one copy is `ceil((weights + KV + overhead) / VRAM per GPU)`, rounded up to a power of 2.

**TP and PP** partition one copy of the model, so either one helps it fit; **DP** replicates the model, so it never helps fit — only raise DP once one copy already fits and you have spare GPUs for throughput. Fill TP up to node width first (it relies on fast intra-node NVLink), and only reach for PP or multiple nodes when one node isn't enough.

### More on one node

Once one copy fits, spare GPUs on the node can serve you in a few ways:

- **Wider parallelism** — raise the tensor-parallel size for more KV headroom (longer contexts, more concurrency).
- **More replicas (data parallelism)** — run a full second copy for throughput. Two replicas roughly double requests/sec.
- **Disaggregated serving** — dedicate some GPUs to prefill and others to decode. See [disaggregated serving](../disaggregated-serving/overview.mdx).

## Next steps

- **Decision models** — classify and score text through OpenAI Decisions and Jev System One. Start with the [Decision APIs guide](../../use-cases/decision-model/apis.md).
- **Size the deployment** — AIConfigurator can evaluate the same model, backend, GPU system, and SLA
  for local or Kubernetes deployments. Copy its recommended TP, PP, and replica counts into your
  worker commands. See the [AIConfigurator reference](../../developer-guide/additional-resources/aiconfigurator-reference.md).
- **Deployment patterns** — add a router or split prefill and decode across workers. See the local deployment examples for [vLLM](../../recipes/cli-templates/vllm.mdx), [SGLang](../../recipes/cli-templates/sglang.mdx), and [TensorRT-LLM](../../recipes/cli-templates/tensorrt-llm.mdx). Each page provides copyable commands for the `launch/*.sh` scripts in the repository.
- **KV cache offloading** — extend effective KV cache capacity beyond GPU memory with
  [LMCache, HiCache, or FlexKV](../kv-cache-offloading/overview.mdx).
