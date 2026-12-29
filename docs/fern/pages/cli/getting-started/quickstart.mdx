---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Quickstart
subtitle: Get a Dynamo OpenAI-compatible endpoint running locally on an NVIDIA GPU or Intel XPU.
---

import { InstallSelector } from "@/components/InstallSelector";
import { WorkerSelector } from "@/components/WorkerSelector";
import { DeploymentPathSwitch } from "@/components/DeploymentPathSwitch";

<DeploymentPathSwitch current="local" kubernetes="../../kubernetes/getting-started/quickstart" local="quickstart" />

{/* Looking for the project README? See /README.md at the repo root: https://github.com/ai-dynamo/dynamo/blob/main/README.md */}

This page runs Dynamo from a container. To install the wheels with pip instead, see [Local Installation](../installation/install-dynamo.mdx). To build from `main`, see [Building from Source](../../developer-guide/advanced-customizations/building-from-source.md).

## Run Dynamo Locally

<Steps>
  <Step title="Choose and install a build">
    {/* BEGIN:install-selector — dev-only interactive selector; release snapshots replace this block with static, version-pinned commands */}
    <InstallSelector />
    {/* END:install-selector */}

    <Warning>
    **Hugging Face token required for gated models.** Llama, Kimi, Qwen-VL, and other gated models require `HF_TOKEN` in your environment and accepting the model card's license on huggingface.co. Set `export HF_TOKEN=hf_…` before launching.
    </Warning>

    The remaining steps run inside the selected container. If you installed an NVIDIA wheel instead, run the same `python3 -m dynamo.*` commands in your Python environment. See [Local Installation](../installation/install-dynamo.mdx) for host prerequisites and virtual environment setup.

    For published NVIDIA container versions and tags, see [Release Artifacts](../../reference/general/release-artifacts.mdx).
  </Step>

  <Step title="Start the frontend">
    Start the OpenAI-compatible frontend on port 8000:

    ```bash
    python3 -m dynamo.frontend --discovery-backend file
    ```

    <Tip>
    `--discovery-backend file` avoids needing etcd. To run the frontend and worker in the same terminal, background each command with `> logfile.log 2>&1 &`.
    </Tip>
  </Step>

  <Step title="Start a worker">
    In another terminal, select the hardware and backend you installed, then launch the worker:

    <WorkerSelector />
  </Step>

  <Step title="Verify the endpoint">
    Check that the endpoint is up:

    ```bash
    curl -sf http://localhost:8000/health && echo OK
    ```

    If you see `OK`, send a chat completion:

    <CodeBlocks>
    ```bash title="Request"
    curl localhost:8000/v1/chat/completions \
      -H "Content-Type: application/json" \
      -d '{"model": "Qwen/Qwen3-0.6B",
           "messages": [{"role": "user", "content": "Hello!"}],
           "chat_template_kwargs": {"enable_thinking": false},
           "temperature": 0,
           "max_tokens": 128}'
    ```

    ```json title="Example response (excerpt)"
    {
      "choices": [{
        "index": 0,
        "message": {"role": "assistant", "content": "Hello! How can I assist you today?"},
        "finish_reason": "stop"
      }]
    }
    ```
    </CodeBlocks>

    Look for a complete greeting in `choices[0].message.content` and a `finish_reason` of `stop`.

    <Info>
    Connection refused? The frontend takes a few seconds to start — retry. For production liveness and readiness probes, see [Health Check Reference](../../reference/observability/health-checks.mdx).
    </Info>
  </Step>
</Steps>

## From the Digest

<CardGroup cols={2}>
  <Card title="Full-Stack Optimizations for Agentic Inference" icon="regular microchip" href="/dynamo/dev/digest/agentic-inference">
    How Dynamo optimizes for agentic workloads at three layers: the frontend API, the router, and KV cache management.
  </Card>
  <Card title="Flash Indexer: Inter-Galactic KV Routing" icon="regular bolt" href="/dynamo/dev/digest/flash-indexer">
    How Dynamo's concurrent global index evolved through six iterations to sustain over 100M ops/sec.
  </Card>
</CardGroup>

## Dive Deeper

Explore how Dynamo works under the hood:

<CardGroup cols={2}>
  <Card title="Architecture" icon="regular sitemap" href="../../developer-guide/knowledge-base/overview.md">
    How the frontend, router, and workers fit together.
  </Card>
  <Card title="Frontend" icon="regular bolt" href="../../developer-guide/knowledge-base/modular-components/frontend/overview.md">
    Worker discovery, multi-model routing, OpenAI compat.
  </Card>
  <Card title="KV Cache Aware Routing" icon="regular route" href="../../developer-guide/knowledge-base/modular-components/router/routing-concepts.md#kv-cache-routing">
    How the router places requests for prefix reuse.
  </Card>
</CardGroup>
