---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Run Model Express
subtitle: Run the Model Express server in Docker and have a local Dynamo frontend and worker fetch the model through it
---

import { DeploymentPathSwitch } from "@/components/DeploymentPathSwitch";

<DeploymentPathSwitch />

These commands run a Model Express server and a Redis metadata backend in Docker on one machine, then start a Dynamo frontend and vLLM worker that fetch their model through the server. Use this to try the model-file path before deploying it on Kubernetes, or to share one model cache between several local Dynamo processes. Peer-to-peer weight transfer needs RDMA between GPUs and is covered in [Load Weights with Model Express](load-weights-with-model-express.mdx).

## Before You Begin

- Docker.
- Dynamo with the vLLM backend, set up as in the [Quickstart](../../../../cli/getting-started/quickstart.mdx).
- `HF_TOKEN` exported in your shell if the model is gated.

## Run the Server and Dynamo

<Steps>
  <Step title="Create the cache directory">

The server writes models here, and Dynamo reads them from here:

```bash
mkdir -p $HOME/.model-express/cache
```

Dynamo's Model Express client looks for server downloads in `$HOME/.model-express/cache`, so using that directory keeps the server, Dynamo, and vLLM on the same files.

  </Step>
  <Step title="Start Redis and the server">

The server needs a metadata backend to start. This uses Redis:

```bash
docker network create modelexpress
docker run -d --name mx-redis --network modelexpress redis:7-alpine
docker run -d --name modelexpress --network modelexpress \
  --user "$(id -u):$(id -g)" \
  -p 8001:8001 -p 9401:9401 \
  -e MX_METADATA_BACKEND=redis \
  -e REDIS_URL=redis://mx-redis:6379 \
  -e HF_TOKEN \
  -v $HOME/.model-express/cache:/app/cache \
  nvcr.io/nvidia/ai-dynamo/modelexpress-server:0.7.0
```

The image's cache directory is `/app/cache`. `--user` makes the files it writes yours, so Dynamo can read them.

  </Step>
  <Step title="Check the server">

```bash
docker exec modelexpress ./modelexpress-cli health
curl -s localhost:9401/metrics | grep mx_build_info
```

The first command prints `Status: ok`. Port `8001` is gRPC only; use port `9401` for HTTP checks.

  </Step>
  <Step title="Start the frontend">

Point Dynamo at the server and at the shared cache:

```bash
export MODEL_EXPRESS_URL=http://localhost:8001
export HF_HUB_CACHE=$HOME/.model-express/cache
python3 -m dynamo.frontend --discovery-backend file
```

  </Step>
  <Step title="Start a worker">

In another terminal, set the same two variables and start the worker:

```bash
export MODEL_EXPRESS_URL=http://localhost:8001
export HF_HUB_CACHE=$HOME/.model-express/cache
python3 -m dynamo.vllm --model Qwen/Qwen3-0.6B --discovery-backend file
```

If Dynamo runs in a container, mount the cache directory at `/home/dynamo/.model-express/cache`, set `HF_HUB_CACHE` to that path, and set `MODEL_EXPRESS_URL` to an address the container can reach, such as the host's IP address or `localhost` with `--network host`.

  </Step>
  <Step title="Verify">

The worker log shows the server download on the first start of a new model:

```text
Successfully connected to ModelExpress server
Server download succeeded for model: Qwen/Qwen3-0.6B
ModelExpress download completed successfully for model: Qwen/Qwen3-0.6B
```

List what the server holds:

```bash
docker exec modelexpress ./modelexpress-cli model list
```

Stop the worker and start it again. It asks the server again, and the server answers from its cache without downloading from the hub, so the same three lines appear within a second or two. Dynamo's own cache check (`Found cached model ... skipping download`) matches models that it downloaded directly from the hub, not models the server delivered; see [How Model Express Works](how-model-express-works.md#model-files).

  </Step>
</Steps>

## Clean Up

```bash
docker rm -f modelexpress mx-redis
docker network rm modelexpress
```

The models stay in `$HOME/.model-express/cache`.

## Next Steps

- [Deploy Model Express](deploy-model-express-kubernetes.mdx)
- [Verify and Monitor Model Express](verify-and-monitor-model-express.mdx)
- [Model Express CLI reference](https://github.com/ai-dynamo/modelexpress/blob/v0.7.0/docs/CLI.md)
