---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Speculative Decoding
subtitle: Use a draft model to propose tokens that the main model verifies in one pass, with any engine
---

Speculative decoding is an optimization technique that uses a smaller "draft" model to predict multiple tokens, which are then verified by the main model in parallel. This can significantly reduce latency for autoregressive generation. Dynamo runs it through each engine's own support; the sections below have a tab per engine.

## How It Works

Speculative decoding works by:

1. **Draft phase**: A smaller, faster model generates candidate tokens
2. **Verify phase**: The main model verifies these candidates in a single forward pass
3. **Accept/reject**: Tokens are accepted if they match what the main model would have generated

This approach trades off additional compute for lower latency, as multiple tokens can be generated per forward pass of the main model.

## Engine Support

| Engine | Status | Notes |
|---------|--------|-------|
| vLLM | ✅ | Eagle3 draft model support |
| SGLang | ✅ | EAGLE3 draft model support |
| TensorRT-LLM | ✅ | Eagle, through the TensorRT-LLM LLM API; see the TensorRT-LLM tab |

## Quick Start

<Tabs>
<Tab title="vLLM">

### Prerequisites

- vLLM container with Eagle3 support
- GPU with at least 16GB VRAM
- Hugging Face access token (for gated models)

### Quick Start: Meta-Llama-3.1-8B-Instruct + Eagle3

This guide walks through deploying **Meta-Llama-3.1-8B-Instruct** with **Eagle3** speculative decoding on a single node.

#### Step 1: Set Up Your Docker Environment

First, initialize a Docker container using the vLLM backend. See the [vLLM Quickstart Guide](../../knowledge-base/modular-components/backends/vllm/overview.md#quick-start) for details.

```bash
# Launch infrastructure services
docker compose -f dev/docker-compose.yml up -d

# Build the container
container/render.py --framework=vllm --target=local-dev --output-short-filename
docker build --build-arg USER_UID=$(id -u) --build-arg USER_GID=$(id -g) \
  -f container/rendered.Dockerfile -t dynamo:latest-vllm-local-dev .

# Run the container
container/run.sh --image dynamo:latest-vllm-local-dev --mount-workspace -it
```

#### Step 2: Get Access to the Llama-3 Model

The **Meta-Llama-3.1-8B-Instruct** model is gated. Request access on Hugging Face:
[Meta-Llama-3.1-8B-Instruct repository](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)

Approval time varies depending on Hugging Face review traffic.

Once approved, set your access token inside the container:

```bash
export HUGGING_FACE_HUB_TOKEN="insert_your_token_here"
export HF_TOKEN=$HUGGING_FACE_HUB_TOKEN
```

#### Step 3: Run Aggregated Speculative Decoding

```bash
# Requires only one GPU
cd examples/backends/vllm
bash launch/agg_spec_decoding.sh
```

Once the weights finish downloading, the server will be ready for inference requests.

#### Step 4: Test the Deployment

```bash
curl http://localhost:8000/v1/chat/completions \
   -H "Content-Type: application/json" \
   -d '{
     "model": "meta-llama/Meta-Llama-3.1-8B-Instruct",
     "messages": [
       {"role": "user", "content": "Write a poem about why Sakura trees are beautiful."}
     ],
     "max_tokens": 250
   }'
```

#### Example Output

```json
{
  "id": "cmpl-3e87ea5c-010e-4dd2-bcc4-3298ebd845a8",
  "choices": [
    {
      "message": {
        "role": "assistant",
        "content": "In cherry blossom's gentle breeze ... A delicate balance of life and death, as petals fade, and new life breathes."
      },
      "index": 0,
      "finish_reason": "stop"
    }
  ],
  "model": "meta-llama/Meta-Llama-3.1-8B-Instruct",
  "usage": {
    "prompt_tokens": 16,
    "completion_tokens": 250,
    "total_tokens": 266
  }
}
```

</Tab>
<Tab title="SGLang">

### Prerequisites

- SGLang container or a local SGLang install. See the [SGLang Backend](../../knowledge-base/modular-components/backends/sglang/overview.md#installation) guide.
- One GPU for aggregated serving, two for disaggregated serving

### Quick Start: Qwen3-8B + EAGLE3

This guide deploys **Qwen/Qwen3-8B** with the **Tengyunw/qwen3_8b_eagle3** EAGLE3 draft model.

#### Step 1: Start Infrastructure Services

```bash
docker compose -f dev/docker-compose.yml up -d
```

#### Step 2: Run Aggregated Speculative Decoding

```bash
cd examples/backends/sglang
./launch/agg_spec_decoding.sh
```

#### Step 3: Test the Deployment

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-8B",
    "messages": [
      {"role": "user", "content": "Write a poem about why Sakura trees are beautiful."}
    ],
    "max_tokens": 250
  }'
```

#### Step 4: Check the Speculative Decoding Metrics

The worker exposes `sglang:spec_*` metrics on its system port:

```bash
curl -s localhost:8081/metrics | grep '^sglang:spec_'
```

See the [SGLang metrics documentation](https://docs.sglang.io/docs/references/production_metrics) for metric definitions.

</Tab>
<Tab title="TensorRT-LLM">

TensorRT-LLM runs speculative decoding through `speculative_config` in its engine configuration (the YAML passed with `--extra-engine-args`). For example, Eagle3 with a separate draft model:

```yaml
speculative_config:
  decoding_type: Eagle3
  max_draft_len: 3
  speculative_model_dir: <eagle3-draft-model>
```

For complete Kubernetes deployments, see the Kimi K2.5 Eagle3 recipes in [`recipes/kimi-k2.5/trtllm/`](https://github.com/ai-dynamo/dynamo/tree/main/recipes/kimi-k2.5/trtllm): `agg-eagle-round-robin` and `agg-eagle-kv-router`. For every `speculative_config` option, see the TensorRT-LLM documentation.

</Tab>
</Tabs>

## Configuration

<Tabs>
<Tab title="vLLM">

Speculative decoding in vLLM uses Eagle3 as the draft model. The launch script configures:

- Target model: `meta-llama/Meta-Llama-3.1-8B-Instruct`
- Draft model: Eagle3 variant
- Aggregated serving mode

See `examples/backends/vllm/launch/agg_spec_decoding.sh` for the full configuration.

### With KV-Aware Routing

With EAGLE or MTP, vLLM hashes each KV block together with the tokens that follow it, which vLLM calls lookahead block hashes. The worker reports this lookahead (`num_hash_lookahead_tokens`) when it registers, and its KV events carry the lookahead tokens. The KV router hashes prompts and events with the same lookahead, so KV-aware routing matches the prefix-cache blocks that vLLM reuses.

</Tab>
<Tab title="SGLang">

### Disaggregated Serving with KV-Aware Routing

Pass the same speculative decoding flags to the prefill and decode workers, and start the frontend with `--router-mode kv`:

```bash
python3 -m dynamo.frontend --router-mode kv &

SPEC_ARGS=(
  --model-path Qwen/Qwen3-8B
  --page-size 16
  --enable-metrics
  --speculative-algorithm EAGLE3
  --speculative-draft-model-path Tengyunw/qwen3_8b_eagle3
  --speculative-num-steps 3
  --speculative-eagle-topk 1
  --speculative-num-draft-tokens 4
  --disaggregation-transfer-backend nixl
  --host 0.0.0.0
)

DYN_SYSTEM_PORT=8081 CUDA_VISIBLE_DEVICES=0 python3 -m dynamo.sglang "${SPEC_ARGS[@]}" \
  --disaggregation-mode prefill \
  --kv-events-config '{"publisher":"zmq","topic":"kv-events","endpoint":"tcp://*:5557"}' &

DYN_SYSTEM_PORT=8082 CUDA_VISIBLE_DEVICES=1 python3 -m dynamo.sglang "${SPEC_ARGS[@]}" \
  --disaggregation-mode decode \
  --kv-events-config '{"publisher":"zmq","topic":"kv-events","endpoint":"tcp://*:5558"}' &
```

Once the workers are ready, send the request from Step 3. Speculation runs on the decode worker, so read its metrics on port 8082.

</Tab>
</Tabs>

## Limitations

<Tabs>
<Tab title="vLLM">

- Currently only supports Eagle3 as the draft model
- Requires compatible model architectures between target and draft

</Tab>
<Tab title="SGLang">

- Only EAGLE3 is validated end to end

</Tab>
</Tabs>

## Related

- [vLLM](../../knowledge-base/modular-components/backends/vllm/overview.md), [SGLang](../../knowledge-base/modular-components/backends/sglang/overview.md), and [TensorRT-LLM](../../knowledge-base/modular-components/backends/tensorrt-llm/overview.md) engine guides
- [SGLang speculative decoding](https://docs.sglang.io/docs/advanced_features/speculative_decoding) in the SGLang docs
- [Meta-Llama-3.1-8B-Instruct on Hugging Face](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)
- [Disaggregated Serving](../../knowledge-base/concepts/system-architecture/disaggregated-serving.md) - Alternative optimization approach
