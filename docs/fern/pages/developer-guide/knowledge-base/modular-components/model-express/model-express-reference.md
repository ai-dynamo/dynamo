---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Model Express Configuration Reference
subtitle: Dynamo-side settings, the Model Express settings a Dynamo deployment uses, and removed options
sidebar-title: Configuration Reference
---

This page lists every setting Dynamo reads for Model Express, the Model Express client and server settings that matter in a Dynamo deployment, and options that were removed. The Model Express project's [configuration reference](https://github.com/ai-dynamo/modelexpress/blob/v0.8.0/docs/CONFIGURATION.md) is the complete list for the library.

## Versions

| Item | Version | Where it is set |
|---|---|---|
| Model Express Rust client on Dynamo `main` (model downloads in every Dynamo component) | 0.8.0 | `modelexpress-client` and `modelexpress-common` in `Cargo.toml` |
| Model Express Python package in the vLLM and SGLang runtime images on `main` | 0.8.0 | `modelexpress_version` in `container/context.yaml` |
| Model Express in the TensorRT-LLM runtime image | Not installed | |
| Model Express on `release/1.8.0` | 0.9.0 | Rust client and Python runtime package |
| Model Express in Dynamo 1.7.0 release images | 0.8.0 | |

Run a server whose version matches the client: the server image is `nvcr.io/nvidia/ai-dynamo/modelexpress-server:<version>`, and the Helm chart's default image tag is its own version. Model Express documentation on its `main` branch can describe features newer than the version Dynamo pins; read the docs at the matching tag.

## Dynamo Settings

### Environment Variables

Dynamo components read these when they resolve a model. Boolean variables accept `1`, `true`, `on`, or `yes`, in any case.

| Variable | Default | Effect |
|---|---|---|
| `MODEL_EXPRESS_URL` | Unset; the client then tries `localhost:8001` | Model Express server address, such as `http://modelexpress.my-ns.svc.cluster.local:8001`. The `http://` prefix is optional. The Model Express loader in vLLM and SGLang workers also reads it, and it takes precedence over `MX_SERVER_ADDRESS` |
| `MODEL_EXPRESS_NO_SHARED_STORAGE` | Off | Stream model files from the server over gRPC instead of reading them from a volume shared with the server. Also makes the loader's server-cache strategy eligible |
| `MODEL_EXPRESS_CACHE_PATH` | Unset | Hugging Face cache directory for Dynamo, used only when `HF_HUB_CACHE` and `HF_HOME` are unset |
| `HF_HUB_CACHE` | Unset | Hugging Face cache directory. Dynamo checks it before any download. Precedence: `HF_HUB_CACHE`, then `$HF_HOME/hub`, then `MODEL_EXPRESS_CACHE_PATH`, then `~/.cache/huggingface/hub` |
| `HF_HUB_OFFLINE` | Off | Do not download from the hub directly. The component still asks the Model Express server, and fails to start only if the model is neither cached nor delivered by the server |
| `HF_TOKEN` | Unset | Hugging Face token for gated models and a higher rate limit. Set it on the server, and on components that may fall back to a direct download |

### Kubernetes Operator and Helm

| Setting | Default | Effect |
|---|---|---|
| Platform chart value `dynamo-operator.modelExpressURL` | `""` | Server URL the operator adds as `MODEL_EXPRESS_URL` to every DGD pod. Must parse as a URL |
| Operator configuration `infrastructure.modelExpressURL` | `""` | The same setting in the operator's configuration file, which the chart value fills |

A `MODEL_EXPRESS_URL` in a DGD's `spec.env` or in a container's `env` overrides the operator's value; see [environment variable order](../../../../kubernetes/model-deployment/deploy-with-dgd.md#environment-variable-order). The platform chart does not install a Model Express server.

### Backend Arguments

| Backend | Argument | Effect |
|---|---|---|
| vLLM | `--load-format modelexpress` | Load weights through the Model Express loader. Dynamo then fetches only the configuration and tokenizer files for the worker |
| vLLM | `--load-format mx` | Alias for `modelexpress` |
| SGLang | `--load-format remote_instance --remote-instance-weight-loader-backend modelexpress` | Load weights through the Model Express loader. Dynamo then fetches only the configuration and tokenizer files for Hugging Face models |
| SGLang | `--modelexpress-config '<json>'` | SGLang's handoff settings: `transport` (`nixl` or `transfer_engine`) and an optional `url` that overrides the server address for this process |

## Model Express Client Settings

Set these on workers that use the Model Express loader. Defaults are for Model Express 0.8.0.

| Variable | Default | Effect |
|---|---|---|
| `MX_SERVER_ADDRESS` | Unset | Server address; `MODEL_EXPRESS_URL` wins when both are set |
| `MX_METADATA_BACKEND` | Unset (use the server) | Where the worker finds P2P sources. Leave unset in Dynamo; `k8s-service` selects decentralized discovery through Kubernetes Services |
| `MX_ARTIFACT_READY_URL` | Unset | Health URL a source must pass before it publishes weights or caches. In a DGD, `http://127.0.0.1:9090/health` |
| `MX_ARTIFACT_TRANSFER` | Off | Also transfer compatible JIT compilation caches from the source |
| `MX_ARTIFACT_COMPILE_CONFIG_DIGEST` | Empty | Label that keeps caches from different compile settings apart, such as prefill and decode workers |
| `MX_P2P_METADATA` | `1` | Exchange P2P metadata on demand. Required for cache transfer and `k8s-service` |
| `MX_MODEL_URI` | Unset | Enable ModelStreamer for an `s3://`, `gs://`, or `az://` URI or an absolute local path |
| `MX_MS_DISTRIBUTED` | `1` | Split ModelStreamer reads across tensor-parallel ranks |
| `MX_INSTANT_TENSOR` | `1` | Allow the InstantTensor strategy; `0` disables it |
| `MX_TRANSFER_TIMEOUT` | 300 seconds for RDMA receives | Bound on a P2P transfer before the loader falls through |
| `MX_RDMA_NIC_PIN` | Unset | `auto` picks the NIC closest to each GPU; or give an explicit NIC list |
| `MX_NIXL_BACKEND` | `UCX` | NIXL backend; `LIBFABRIC` for AWS EFA |
| `MX_P2P_SOURCE_SELECTOR` | `random` | Source order: `random` or `rendezvous_hash` |
| `MX_POOL_REG`, `MX_VMM_ARENA` | `0` | Faster NIXL memory registration. Alternatives: enable at most one |
| `MODEL_EXPRESS_CACHE_DIRECTORY` | Unset | Where the loader installs files streamed by the server. Set it to the same path as `HF_HUB_CACHE` |
| `MODEL_EXPRESS_LOG_LEVEL` | Runtime default | `DEBUG` shows each loader decision in detail |
| `MX_METRICS_ENABLED`, `MX_METRICS_PORT`, `PROMETHEUS_MULTIPROC_DIR` | Off | Serve loader metrics; see [Verify and Monitor Model Express](verify-and-monitor-model-express.mdx#monitor-the-loader) |

## Model Express Server Settings

| Setting | Default | Effect |
|---|---|---|
| `MX_METADATA_BACKEND` | Required | `redis` or `kubernetes`. The server does not start without it |
| `REDIS_URL` | Required for `redis` | Redis address; or `MX_REDIS_HOST` and `MX_REDIS_PORT` |
| `POD_NAMESPACE` or `MX_METADATA_NAMESPACE` | Required for `kubernetes` | Namespace for the `ModelCacheEntry` and `ModelMetadata` resources. The Helm chart sets it to the release namespace |
| `MODEL_EXPRESS_SERVER_PORT` | `8001` | gRPC port |
| Metrics port (`--metrics-port`; chart value `metrics.port`) | `9401` | Prometheus `/metrics`; `0` turns it off |
| `MODEL_EXPRESS_CACHE_DIRECTORY` | `./cache`; `/app/cache` in the image; `/root` in the Helm chart | Where the server writes models, in the Hugging Face cache layout |
| `MODEL_EXPRESS_CACHE_EVICTION_ENABLED` | `true` | Evict unused models: least recently used first, after 7 days unused, checked hourly (config-file settings) |
| `MODEL_EXPRESS_LOG_LEVEL` | `info` | Server log level |
| `HF_TOKEN`, `NGC_API_KEY` | Unset | Credentials for the hub downloads the server makes |
| `MODEL_EXPRESS_SECURITY_MODE` | `off` | `enforce` requires callers to present a Kubernetes ServiceAccount token from an allowlist |

## Removed and Deprecated

| Option | Status | Replacement |
|---|---|---|
| vLLM load formats `mx-source` and `mx-target` | Removed (listed under Dynamo 1.3.0 in Deprecations). Every replica now runs the same command, and the loader decides whether it is a source or a target | `--load-format modelexpress` |
| vLLM worker flag `--model-express-url` | **Deprecated.** Still accepted for older manifests, but the Model Express loader ignores it | Set `MODEL_EXPRESS_URL` in the environment; the loader and Dynamo's model download read it directly |
| `VLLM_PLUGINS=modelexpress` | Not needed with the vLLM versions in Dynamo images; vLLM 0.23.0 and newer recognize `modelexpress` natively | None |

The `MODEL_EXPRESS_URL` environment variable is not removed: Dynamo's model download path and the operator use it. See [Deprecations](../../../../reference/general/releases/deprecations.mdx) for the release history.

## Related Topics

- [How Model Express Works](how-model-express-works.md)
- [vLLM Configuration](../../../../reference/backends/vllm-configuration.mdx)
- [Model Express configuration reference](https://github.com/ai-dynamo/modelexpress/blob/v0.8.0/docs/CONFIGURATION.md)
- [Model Express Helm chart values](https://github.com/ai-dynamo/modelexpress/blob/v0.8.0/helm/README.md)
