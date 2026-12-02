---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Frontend
subtitle: API gateway that exposes OpenAI HTTP and KServe gRPC endpoints and handles request preprocessing, routing, and response formatting.
---

The Dynamo Frontend is the API gateway for serving LLM inference requests. It provides OpenAI-compatible HTTP endpoints and KServe gRPC endpoints, handling request preprocessing, routing, and response formatting.

## Use It With Dynamo or On Its Own

| | With Dynamo | On its own |
| --- | --- | --- |
| **What you get** | One API entry point for all workers, with tokenization, routing, and response parsing | The same API in front of a stock vLLM, SGLang, or TensorRT-LLM server (**Experimental.**) |
| **Interface** | HTTP (OpenAI- and Anthropic-compatible) and KServe gRPC in; tokenized requests on the request plane out | The same, with a Dynamo sidecar beside the engine server |
| **What else you need** | Workers registered in discovery with a model card | The engine server and a CPU-only Dynamo sidecar |
| **Start here** | [Life of a Request](../../concepts/system-architecture/life-of-a-request.md) | [In-Process and Sidecar Engines](../../concepts/system-architecture/sidecar-backends.mdx) |

For how the frontend fits with the other components, see [How Components Connect](../../concepts/system-architecture/how-components-connect.md).

## Feature Matrix

| Feature | Status |
|---------|--------|
| OpenAI Chat Completions API (`/v1/chat/completions`) | ✅ Supported |
| OpenAI Completions API (`/v1/completions`) | ✅ Supported |
| OpenAI Embeddings API (`/v1/embeddings`) | ✅ Supported |
| OpenAI Responses API (`/v1/responses`) | ✅ Supported |
| OpenAI Models API (`/v1/models`) | ✅ Supported |
| Image Generation (`/v1/images/generations`) | ✅ Supported |
| Video Generation (`/v1/videos/generations`) | ✅ Supported |
| Anthropic Messages API (`/v1/messages`) | 🧪 Experimental |
| KServe gRPC v2 API | ✅ Supported |
| Streaming responses (SSE) | ✅ Supported |
| Multi-model serving | ✅ Supported |
| Integrated KV-aware routing | ✅ Supported |
| Tool calling | ✅ Supported |
| TLS (HTTPS) | ✅ Supported |
| Swagger UI (`/docs`) | ✅ Supported |
| NVIDIA request extensions (`nvext`) | ✅ Supported |

## Quick Start

### Prerequisites

- Dynamo platform installed
- `etcd` and `nats-server -js` running
- At least one backend worker registered

### HTTP Frontend

```bash
python -m dynamo.frontend --http-port 8000
```

This starts an OpenAI-compatible HTTP server with integrated pre/post processing and routing. Backends are auto-discovered when they call `register_model`.

The frontend does the pre and post processing. To do this it will need access to the model configuration files: `config.json`, `tokenizer.json`, `tokenizer_config.json`, etc. It does not need the weights.

A worker with a system port (`DYN_SYSTEM_PORT`, which the operator sets on Kubernetes) serves these files to the frontend from that port, for Hugging Face models and private or customized models alike, so no setup is required on the frontend. To download each model only once across the whole cluster, we recommend setting up [modelexpress-server](https://github.com/ai-dynamo/modelexpress) and a shared folder such as a Kubernetes PVC for the workers.

If the worker has no system port, or sets `DYN_SELF_HOST_METADATA=0`, the frontend downloads a Hugging Face model's files from Hugging Face itself. A model that is not on Hugging Face, such as a private or customized model, must then be available on the frontend at the same file path as on the backend: the backend's `--model-path <here>` will need to exist on the frontend and contain at least the configuration (JSON) files, or be passed to the frontend's own `--model-path`. See [Troubleshoot the Frontend](troubleshoot-the-frontend.mdx).

### KServe gRPC Frontend

```bash
python -m dynamo.frontend --kserve-grpc-server
```

See the [KServe gRPC Frontend](frontend-guide.md) page for KServe-specific configuration and message formats.

### Kubernetes

```yaml
apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeployment
metadata:
  name: frontend-example
spec:
  components:
  - name: Frontend
    type: frontend
    replicas: 1
    podTemplate:
      spec:
        containers:
        - name: main
          image: nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.7.0
          command:
          - python3
          - -m
          - dynamo.frontend
          - --http-port
          - "8000"
```

## Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--http-port` | 8000 | HTTP server port |
| `--kserve-grpc-server` | false | Enable KServe gRPC server |
| `--router-mode` | `round-robin` | Routing strategy: `round-robin`, `random`, `kv`, `direct`, `least-loaded`, `device-aware-weighted` (`least-loaded` uses synchronous prefill fallback in disaggregated prefill mode) |

See the [KServe gRPC Frontend](frontend-guide.md) page for KServe configuration options.

## Next Steps

| Document | Description |
|----------|-------------|
| [Tokenizer](tokenizer.md) | Select the Hugging Face, fastokens, or Baseten tokenizer backend for BPE models |
| [Protocol Field Handling](protocol-field-handling.md) | Ownership, transport, and end-to-end review contract for request and response fields |
| [OpenAPI Request-Contract Comparison](openapi-request-contract-comparison.md) | Compare declared request and response schemas without treating agreement as support |
| [Configure the Frontend](configure-the-frontend.mdx) | Listen address, TLS, opt-in APIs, request limits, and discovery scope |
| [Serve Several Models from One Frontend](serve-several-models.mdx) | One namespace per model, `/v1/models`, and choosing a model per request |
| [Change the Chat Template](change-the-chat-template.mdx) | Custom templates, template defaults, and checking the rendered prompt |
| [KServe gRPC Frontend](frontend-guide.md) | KServe endpoints, backend registration, and flow-control tuning |
| [Verify and Monitor the Frontend](verify-and-monitor-the-frontend.mdx) | Health and readiness checks, metrics, and queries |
| [Troubleshoot the Frontend](troubleshoot-the-frontend.mdx) | Request errors and models missing from `/v1/models` |
| [Configuration Reference](../../../../reference/components/frontend-configuration.mdx) | All CLI arguments, env vars, and HTTP endpoints |
| [Tool Calling and Reasoning](../../../../use-cases/tool-calling-and-reasoning/overview.mdx) | Tool-call and reasoning parsers, chat processors, and structural tags |
| [Python Route Extensions](python-route-extensions.md) | Add trusted HTTP routes from a Python package or importable module |
| [Generate Format Plugins](generate-format-plugins.md) | Serve engine-native token-in/token-out routes through format plugins |
| [Custom Chat Processors](custom-chat-processors.md) | Serve chat requests with your own Python chat engine inside the frontend |
| [NVIDIA Request Extensions (nvext)](../../../additional-resources/nvidia-request-extensions-nvext.md) | Custom request fields for routing hints and cache control |
| [Router Documentation](../router/overview.md) | KV-aware routing configuration |
