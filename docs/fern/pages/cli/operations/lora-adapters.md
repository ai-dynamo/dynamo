---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: LoRA Adapters
subtitle: Serve fine-tuned LoRA adapters with dynamic loading and routing in Dynamo
---

import { DeploymentPathSwitch } from "@/components/DeploymentPathSwitch";

<DeploymentPathSwitch />

## What Are LoRA Adapters

Low-Rank Adaptation (LoRA) serves specialized model variants without duplicating full base weights. Dynamo supports dynamic LoRA lifecycle management with vLLM and SGLang, with different validation levels for each backend. It provides:

- **Dynamic loading**: Load and unload adapters without restarting workers
- **Multiple sources**: `file://`, `s3://`, or `hf://` URIs
- **Automatic caching**: Downloaded adapters are cached under `DYN_LORA_PATH`
- **Discovery**: Loaded adapters appear in `/v1/models`
- **KV-aware routing**: Route requests to workers with the matching adapter and cached prefix blocks; validated with vLLM
- **Kubernetes native**: Manage adapters declaratively through the `DynamoModel` CRD; documented for vLLM

## Backend Support

| Backend | Status | Support Scope |
|---------|--------|-----------------|
| vLLM | <Badge intent="success" minimal>Supported</Badge> | Dynamic load/unload for aggregated and disaggregated workers; aggregated adapter-aware KV routing |
| SGLang | <Badge intent="warning" minimal>Experimental</Badge> | Dynamic load/unload and aggregated inference; disaggregated serving and feature pairings are not end-to-end validated |
| TensorRT-LLM | <Badge intent="note" minimal>Not supported</Badge> | — |

See the [feature support matrix](../../reference/general/compatibility.mdx#feature-support) for the backend and interaction matrices.

<AccordionGroup>
  <Accordion title="Architecture">
    ```mermaid
    flowchart TD
        Frontend["Frontend"] --> Router["Router<br/>(LoRA-aware)"]
        Router --> Workers["Workers<br/>(LoRA-loaded)"]
        Workers --> ManagerNode["LoRA Manager"]

        subgraph ManagerGroup["LoRA Manager"]
            Downloader
            Cache
        end

        ManagerNode --> Local["file://<br/>Local"]
        ManagerNode --> S3["s3://<br/>S3/MinIO"]
        ManagerNode --> HF["hf://<br/>(custom)"]
    ```

    - **Rust core** (`lib/lora/`): Downloading, caching, and validation
    - **Python manager** (`components/src/dynamo/common/lora/`): Custom source support
    - **Worker handlers** (`components/src/dynamo/vllm/handlers.py` and `components/src/dynamo/sglang/request_handlers/handler_base.py`): Backend load/unload and inference integration
  </Accordion>
</AccordionGroup>

## Serve a LoRA Adapter

The following Kubernetes and local workflows use vLLM. For the aggregated SGLang workflow, see [Serve a LoRA Adapter with SGLang](#serve-a-lora-adapter-with-sglang).

> [!WARNING]
> Keep `DYN_SYSTEM_PORT` on a trusted administrative network. The system API retrieves and loads model artifacts from configured URI sources; do not expose it to untrusted clients.

<Tabs>
<Tab title="Kubernetes">

<Steps>
  <Step title="Prerequisites">
    - A Kubernetes cluster with the Dynamo Platform installed and a vLLM runtime image
    - A LoRA adapter compatible with your base model
    - For `s3://` sources: AWS credentials in a Kubernetes Secret

    Full manifests and MinIO setup: [Kubernetes LoRA deployment example](https://github.com/ai-dynamo/dynamo/tree/main/examples/backends/vllm/deploy/lora).
  </Step>

  <Step title="Deploy a LoRA-enabled worker">
    Enable LoRA on the **worker**: set LoRA and system API environment variables, and pass vLLM LoRA flags in `args:`. `DYN_SYSTEM_ENABLED` and `DYN_SYSTEM_PORT` expose load/unload on the worker system port.

    Adapted from the [`agg_lora.yaml` example](https://github.com/ai-dynamo/dynamo/blob/main/examples/backends/vllm/deploy/lora/agg_lora.yaml):

    ```yaml
    apiVersion: nvidia.com/v1beta1
    kind: DynamoGraphDeployment
    metadata:
      name: vllm-agg-lora
    spec:
      components:
      - name: Frontend
        type: frontend
        replicas: 1
        podTemplate:
          spec:
            containers:
            - name: main
              image: ${RUNTIME_IMAGE}
      - name: worker
        type: worker
        replicas: 1
        podTemplate:
          spec:
            containers:
            - name: main
              image: ${RUNTIME_IMAGE}
              workingDir: /workspace/examples/backends/vllm
              envFrom:
              - secretRef:
                  name: hf-token-secret
              env:
              - name: DYN_LORA_ENABLED
                value: "true"
              - name: DYN_LORA_PATH
                value: /tmp/dynamo_loras
              - name: DYN_SYSTEM_ENABLED
                value: "true"
              - name: DYN_SYSTEM_PORT
                value: "9090"
              command:
              - python3
              - -m
              - dynamo.vllm
              args:
              - --model
              - Qwen/Qwen3-0.6B
              - --enable-lora
              - --max-lora-rank
              - "64"
              - --enforce-eager
              resources:
                limits:
                  nvidia.com/gpu: "1"
    ```

    Apply and wait for readiness:

    ```bash
    kubectl apply -f vllm-agg-lora.yaml -n ${NAMESPACE}
    kubectl wait --for=condition=Ready dynamographdeployment/vllm-agg-lora \
      -n ${NAMESPACE} --timeout=600s
    ```

    **Worker environment variables**

    | Variable | Description | Default |
    |----------|-------------|---------|
    | `DYN_LORA_ENABLED` | Enable LoRA adapter support | `false` |
    | `DYN_LORA_PATH` | Local cache directory for downloaded LoRAs | `~/.cache/dynamo_loras` |
    | `DYN_SYSTEM_ENABLED` | Expose worker load/unload API | `false` |
    | `DYN_SYSTEM_PORT` | System API port | — |
    | `AWS_ACCESS_KEY_ID` | S3 access key from the environment credential provider | — |
    | `AWS_SECRET_ACCESS_KEY` | S3 secret key from the environment credential provider | — |
    | `AWS_PROFILE` | Shared AWS configuration and credentials profile | `default` |
    | `AWS_SHARED_CREDENTIALS_FILE` | Shared credentials file path | `~/.aws/credentials` |
    | `AWS_CONFIG_FILE` | Shared configuration file path | `~/.aws/config` |
    | `AWS_ENDPOINT_URL_S3` | Service-specific custom S3 endpoint | — |
    | `AWS_ENDPOINT_URL` | Generic custom AWS endpoint | — |
    | `AWS_ENDPOINT` | Legacy custom S3 endpoint fallback | — |
    | `AWS_REGION` | AWS region | `us-east-1` |
    | `AWS_ALLOW_HTTP` | Allow HTTP (non-TLS) connections | `false` |
    | `AWS_VIRTUAL_HOSTED_STYLE_REQUEST` | Use bucket-qualified virtual-hosted requests | `false` |
    | `DYN_LORA_S3_TLS_INSECURE` | Skip TLS certificate verification for S3 LoRA downloads. Use only on trusted internal networks, such as S3-compatible storage with a private-CA or self-signed certificate | `false` |

    For `s3://` sources, Dynamo uses the standard AWS credential provider chain, including environment variables, shared configuration and credentials files, web identity, container credentials, and Amazon EC2 instance metadata. Endpoint precedence is `AWS_ENDPOINT_URL_S3`, the active profile's S3 service endpoint, `AWS_ENDPOINT_URL`, the active profile's generic `endpoint_url`, then the legacy `AWS_ENDPOINT` fallback.

    **vLLM worker arguments**

    | Argument | Description |
    |----------|-------------|
    | `--enable-lora` | Enable LoRA adapter support in vLLM |
    | `--max-lora-rank` | Maximum LoRA rank (must be >= your adapter's rank) |
    | `--max-loras` | Maximum number of LoRAs loaded simultaneously |

    > [!WARNING]
    > Set `--max-lora-rank` to at least your adapter's rank. A lower value causes load failures.

    <AccordionGroup>
      <Accordion title="S3 or MinIO credentials on the worker">
        Mount shared AWS files and set `AWS_PROFILE`, or store environment credentials in a Kubernetes Secret. Set non-secret endpoint and region values inline:

        ```yaml
                  env:
                  - name: DYN_LORA_ENABLED
                    value: "true"
                  - name: AWS_ENDPOINT_URL
                    value: http://minio:9000        # for MinIO; omit for AWS S3
                  - name: AWS_REGION
                    value: us-east-1
                  - name: AWS_ALLOW_HTTP
                    value: "true"                    # MinIO/non-TLS only
                  - name: AWS_ACCESS_KEY_ID
                    valueFrom:
                      secretKeyRef:
                        name: minio-secret
                        key: AWS_ACCESS_KEY_ID
                  - name: AWS_SECRET_ACCESS_KEY
                    valueFrom:
                      secretKeyRef:
                        name: minio-secret
                        key: AWS_SECRET_ACCESS_KEY
        ```
      </Accordion>
    </AccordionGroup>
  </Step>

  <Step title="Load an adapter">
    Use a `DynamoModel` CRD for declarative, cluster-native loading. It discovers worker endpoints for `baseModelName`, creates a Service, and calls the load API on each pod.

    ```yaml
    apiVersion: nvidia.com/v1alpha1
    kind: DynamoModel
    metadata:
      name: customer-support-lora
      namespace: dynamo-system
    spec:
      modelName: customer-support-adapter-v1
      baseModelName: Qwen/Qwen3-0.6B  # Must match the worker --model value
      modelType: lora
      source:
        uri: s3://my-models-bucket/loras/customer-support/v1
    ```

    Verify readiness:

    ```bash
    kubectl get dynamomodel customer-support-lora
    # NAME                    TOTAL   READY   AGE
    # customer-support-lora   2       2       30s
    ```

    See the [DynamoModel API reference](../../reference/kubernetes-api/full-api-reference.mdx#dynamomodel) for the CRD fields.

    <AccordionGroup>
      <Accordion title="Load imperatively with the worker system API">
        Port-forward the worker system port and POST to `/v1/loras`:

        ```bash
        kubectl port-forward svc/vllm-agg-lora-worker 9090:9090 -n ${NAMESPACE}
        ```

        ```bash
        curl -X POST http://localhost:9090/v1/loras \
          -H "Content-Type: application/json" \
          -d '{
            "lora_name": "customer-support-lora",
            "source": {
              "uri": "s3://my-loras/customer-support-v1"
            }
          }'
        ```

        List loaded adapters with `GET /v1/loras`. Unload with `DELETE /v1/loras/{lora_name}`.
      </Accordion>
    </AccordionGroup>
  </Step>

  <Step title="Run inference">
    Port-forward the Frontend and set the request `model` field to the adapter name (`lora_name` or `DynamoModel` `modelName`):

    ```bash
    kubectl port-forward svc/vllm-agg-lora-frontend 8000:8000 -n ${NAMESPACE}
    ```

    ```bash
    curl -X POST http://localhost:8000/v1/chat/completions \
      -H "Content-Type: application/json" \
      -d '{
        "model": "customer-support-lora",
        "messages": [{"role": "user", "content": "Hello!"}],
        "max_tokens": 100
      }'
    ```

    > [!WARNING]
    > The `model` field is case-sensitive and must match the loaded adapter name exactly. For vLLM disaggregated serving, load the adapter on both prefill and decode workers.
  </Step>
</Steps>

</Tab>
<Tab title="Local">

<Steps>
  <Step title="Prerequisites">
    - Dynamo with the vLLM backend installed and a CUDA GPU
    - A LoRA adapter compatible with your base model

    For S3-compatible local storage, run the MinIO setup script first:

    ```bash
    cd examples/backends/vllm/launch/lora
    ./setup_minio.sh
    ```

    See the [local LoRA example](https://github.com/ai-dynamo/dynamo/tree/main/examples/backends/vllm/launch/lora) for the full workflow.
  </Step>

  <Step title="Deploy a LoRA-enabled worker">
    Launch the frontend and a LoRA-enabled vLLM worker:

    ```bash
    cd examples/backends/vllm/launch/lora
    ./agg_lora.sh
    ```

    The script sets `DYN_LORA_ENABLED`, `DYN_LORA_PATH`, MinIO credentials, and starts `dynamo.frontend` plus `dynamo.vllm` with `--enable-lora` and `--max-lora-rank 64`. The script always serves `Qwen/Qwen3-0.6B` and ignores `MODEL`. To use another base model, run [`agg_lora_hf.sh`](https://github.com/ai-dynamo/dynamo/blob/main/examples/backends/vllm/launch/lora/agg_lora_hf.sh) with `MODEL` and a compatible `HF_LORA_REPO`, or change `--model` in the manual commands below.

    To run the commands manually instead:

    ```bash
    export DYN_LORA_ENABLED=true
    export DYN_LORA_PATH=/tmp/dynamo_loras
    export DYN_SYSTEM_ENABLED=true
    export DYN_SYSTEM_PORT=8081

    python -m dynamo.frontend &
    python -m dynamo.vllm --model Qwen/Qwen3-0.6B \
      --enable-lora --max-lora-rank 64 --enforce-eager
    ```

    Set `AWS_*` variables when loading from `s3://` URIs (the launch script configures MinIO defaults).
  </Step>

  <Step title="Load an adapter">
    POST to the worker system API on `DYN_SYSTEM_PORT` (default `8081` in `agg_lora.sh`):

    ```bash
    curl -X POST http://localhost:8081/v1/loras \
      -H "Content-Type: application/json" \
      -d '{
        "lora_name": "my-lora",
        "source": {
          "uri": "s3://my-loras/my-lora"
        }
      }'
    ```

    `agg_lora_hf.sh` loads no adapter. After the worker is ready, send the request it prints. That request loads `LORA_URI` (default `hf://$HF_LORA_REPO`) under the name `LORA_NAME` (default `HF_LORA_REPO` without any `@revision` suffix). With the defaults:

    ```bash
    curl -X POST http://localhost:8081/v1/loras \
      -H "Content-Type: application/json" \
      -d '{
        "lora_name": "codelion/Qwen3-0.6B-accuracy-recovery-lora",
        "source": {
          "uri": "hf://codelion/Qwen3-0.6B-accuracy-recovery-lora"
        }
      }'
    ```

    Then set `model` in the inference request to that `lora_name`.

    Use `file:///path/to/my-lora` for local adapters. List loaded adapters with `GET /v1/loras`. Unload with `DELETE /v1/loras/{lora_name}`.
  </Step>

  <Step title="Run inference">
    Send a chat completion request to the frontend (default port `8000`) with `model` set to the adapter name:

    ```bash
    curl -X POST http://localhost:8000/v1/chat/completions \
      -H "Content-Type: application/json" \
      -d '{
        "model": "my-lora",
        "messages": [{"role": "user", "content": "Hello!"}],
        "max_tokens": 100
      }'
    ```

    > [!WARNING]
    > The `model` field is case-sensitive and must match `lora_name` exactly. For vLLM disaggregated serving, load the adapter on both prefill and decode workers.
  </Step>
</Steps>

</Tab>
</Tabs>

## Serve a LoRA Adapter with SGLang

**Experimental.** The repository validates dynamic loading, discovery, and inference for aggregated SGLang workers. Unloading is implemented but not exercised by an end-to-end test. Prefill and decode lifecycle registration has unit coverage, but disaggregated SGLang LoRA and feature pairings such as KV-aware routing are not end-to-end validated. The Kubernetes workflow above and the adapter-aware routing demo below are vLLM-specific.

<Steps>
  <Step title="Prepare the adapter">
    Start MinIO and upload the example adapter:

    ```bash
    cd examples/backends/sglang/launch/lora
    ./setup_minio.sh
    ```

    See the [SGLang LoRA example](https://github.com/ai-dynamo/dynamo/tree/main/examples/backends/sglang/launch/lora) for the scripts and configurable environment variables.
  </Step>

  <Step title="Launch aggregated serving">
    Start the Dynamo frontend and a LoRA-enabled SGLang worker:

    ```bash
    ./agg_lora.sh
    ```

    The script starts `dynamo.sglang` with `--enable-lora`, `--max-lora-rank 64`, and the example adapter's target modules (`--lora-target-modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj`). It also sets `DYN_LORA_ENABLED`, `DYN_LORA_PATH`, and the worker system port.
  </Step>

  <Step title="Load and query the adapter">
    Load the adapter through the worker system API, then address it by name in the OpenAI-compatible request:

    ```bash
    curl -X POST http://localhost:8081/v1/loras \
      -H "Content-Type: application/json" \
      -d '{
        "lora_name": "codelion/Qwen3-0.6B-accuracy-recovery-lora",
        "source": {
          "uri": "s3://my-loras/codelion/Qwen3-0.6B-accuracy-recovery-lora"
        }
      }'
    ```

    ```bash
    curl -X POST http://localhost:8000/v1/chat/completions \
      -H "Content-Type: application/json" \
      -d '{
        "model": "codelion/Qwen3-0.6B-accuracy-recovery-lora",
        "messages": [{"role": "user", "content": "What is deep learning?"}],
        "max_tokens": 100
      }'
    ```

    List loaded adapters with `GET /v1/loras`. Unload with `DELETE /v1/loras/{lora_name}`.
  </Step>
</Steps>

## Replace a Loaded Adapter

Loading a name that is already loaded keeps the current adapter. Set `DYN_LORA_HOTSWAP_ENABLED=true` on the worker to replace it with the new `source.uri` instead. A swap waits for the adapter's in-flight requests to finish, then resets the prefix cache.

Give each adapter version its own `source.uri`. The worker downloads a remote source, such as `s3://` or `hf://`, once and caches it by URI, so loading the same URI again reuses the cached copy even if the files behind it changed.

RL trainers that update the adapter every step under live traffic can add `"load_inplace": true` to the load request. This is supported on vLLM workers:

```json
{
  "lora_name": "policy",
  "source": {"uri": "s3://my-loras/policy/step-42"},
  "load_inplace": true
}
```

The weights are then replaced right away, under the same LoRA ID: in-flight requests continue on the new weights, and the prefix cache is kept. vLLM keys cached prefixes by adapter name and checkpoint path, so versions loaded from different URIs never share them. The KV router matches cached blocks by adapter name only. To keep it from routing a request toward blocks from an older version, send the version as `nvext.cache_salt` in each generation request:

```json
{
  "model": "policy",
  "messages": [{"role": "user", "content": "Hello"}],
  "nvext": {"cache_salt": "step-42"}
}
```

Requests already running keep the previous checkpoint path, and vLLM reloads the adapter from it if it evicts the adapter from its CPU LoRA cache. An in-place swap therefore requires every adapter on the worker to fit in that cache (`--max-cpu-loras`, which defaults to `--max-loras`). After the swap, loading a new adapter past that limit fails until the adapter has no requests in flight.

## KV Cache-Aware LoRA Routing

This section describes the validated vLLM path. KV-aware routing with SGLang LoRA remains experimental because the combined path is not end-to-end validated.

For static and explicitly loaded adapters, each vLLM worker must register the adapter locally before serving it. vLLM can reload a locally registered adapter after eviction, but one worker's registration does not give another worker the adapter path. Load the adapter on every worker intended to serve it, including workers from older deployments that do not advertise the registration requirement.

> [!IMPORTANT]
> With `DYN_LORA_ENABLED`, only KV, random, and round-robin routing are LoRA-aware.
> Direct, least-loaded, and device-aware-weighted modes fail startup.
> Session affinity with LoRA is supported only in KV mode; random and round-robin
> plus affinity are rejected.

<AccordionGroup>
  <Accordion title="How LoRA-aware KV routing works">
    When KV-aware routing is enabled, the router accounts for LoRA adapter identity when computing block hashes:

    - **Distinct hash spaces per adapter**: Blocks cached under adapter `A` are never confused with adapter `B` or the base model, even when token sequences match. The adapter name is mixed into the `LocalBlockHash` computation.
    - **Prefix sharing within the same adapter**: Requests targeting the same LoRA adapter reuse KV prefix blocks like base-model requests.
    - **No extra configuration**: The LoRA name propagates through KV events (`BlockStored`) from the engine to the router. The router uses the `lora_name` field to route requests to workers with matching cached blocks.

    This works across the publisher pipeline and the routing query path.

    For a local two-worker demo with KV-aware routing, run [`agg_lora_router.sh`](https://github.com/ai-dynamo/dynamo/blob/main/examples/backends/vllm/launch/lora/agg_lora_router.sh) and load the adapter on both worker system ports.
  </Accordion>
</AccordionGroup>

## Request-Time Resolution

**Experimental.** Load an adapter on its first inference request with a worker-side resolver. This opt-in is separate from the load/unload API above.

Use a frontend build with runtime LoRA support and a separate aggregated vLLM worker build that implements runtime LoRA protocol v2. Install an importable protocol-v2 resolver in the worker’s Python environment. Start the worker with `--enable-lora` and Dynamo tokenization for chat or completions. Set the environment variables below on the processes indicated.

Enabling the frontend does not install a resolver or add support to an older worker image, SGLang, or a disaggregated deployment. See the [runtime LoRA RFC](https://github.com/ai-dynamo/dynamo/issues/15018) for the worker plugin contract.

| Environment Variable | Set On | Default | Purpose |
|---|---|---|---|
| `DYN_LORA_ENABLED` | Frontend and worker | `false` | Enable LoRA serving. Set to `true` for runtime loading. |
| `DYN_LORA_RUNTIME_LOAD_ENABLED` | Frontend and worker | `false` | Enable request-time resolution. |
| `DYN_LORA_DOWNLOADER_PLUGIN` | Worker | Unset; required | Import reference, such as `my_resolvers:ArtifactResolver`. |
| `DYN_LORA_ALLOWED_SCHEMES` | Worker | Unset; required | Comma-separated schemes also declared by the resolver. |
| `DYN_LORA_PATH` | Worker | `~/.cache/dynamo_loras` | Absolute cache directory for resolved snapshots. |
| `DYN_LORA_RESOLVE_TIMEOUT_SECONDS` | Worker | `300` | Budget in seconds for resolving an adapter and waiting for its admission. |
| `DYN_LORA_MAX_CONCURRENT_RESOLUTIONS` | Worker | `2` | Maximum concurrent resolutions. |
| `DYN_LORA_MAX_PENDING_RUNTIME_KEYS` | Worker | `64` | Maximum distinct pending adapter keys. |
| `DYN_LORA_MAX_PENDING_ADMISSIONS` | Worker | vLLM `max_num_seqs`, or `256` if unset | Maximum requests waiting for adapter admission. |
| `DYN_LORA_PENDING_ADMISSION_TIMEOUT_SECONDS` | Worker | `30` | Expiry in seconds for a pending admission with no active request owner. |
| `DYN_LORA_MAX_RESIDENT_RUNTIME_LORAS` | Worker | vLLM `max_cpu_loras`, or `max_loras` if unset | Maximum resident runtime adapters. |
| `DYN_LORA_MAX_DOWNLOAD_BYTES` | Worker | `10` GiB | Maximum bytes reserved for one adapter download. |
| `DYN_LORA_MAX_CACHE_BYTES` | Worker | `100` GiB | Maximum bytes in the worker’s adapter cache. |
| `DYN_HTTP_BACKEND_STREAM_TIMEOUT_SECS` | Frontend | Unset or `0` (disabled) | Maximum backend response inactivity in seconds. |

### Request an Adapter

Replace the sample source with a reference understood by your resolver and use your frontend URL. The frontend gives registered model names and aliases precedence. Otherwise it splits only the first `|` in the explicit form, then passes the source unchanged to the worker for scheme and provider validation.

Name the base explicitly. In this example, the deployment serves the base as `Qwen/Qwen3-0.6B`.

```bash
curl -sS http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-0.6B|custom:///example/adapter-v1","messages":[{"role":"user","content":"Explain LoRA briefly."}],"max_tokens":32}'
```

When exactly one canonical base is committed, omit the base:

```bash
curl -sS http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"custom:///example/adapter-v1","messages":[{"role":"user","content":"Explain LoRA briefly."}],"max_tokens":32}'
```

A bare request returns `400` if the frontend cannot infer a unique base. If the inferred base serves the requested API but no committed worker card for that surface advertises v2, the bare request returns the normal unknown-model `404`. Where v2 is advertised, an unrecognized name can still be a resolver input. During a rollout that removes all v2 cards, use the explicit base form to get a retryable `503` while the known base is temporarily unavailable for runtime loading.

### Configure Cold-Load Timeouts

- Set `DYN_LORA_RESOLVE_TIMEOUT_SECONDS` for artifact resolution and worker admission. It is not an end-to-end deadline.
- Size client and any proxy deadlines for the full cold path: resolution, download, validation, engine loading, and time to the first token.
- If you enable `DYN_HTTP_BACKEND_STREAM_TIMEOUT_SECS`, set it above the longest expected gap with no backend response, including the wait for the first item. The transport uses the configured value from dispatch; expiry produces a response timeout and quarantines the worker. The HTTP body monitor uses twice that value as a safety net. Backend errors classified as deadline or response timeouts can also quarantine the worker.
- Do not rely on loading annotations to extend deadlines. Before a runtime stream commits success, Dynamo waits for the first data or error event, buffers at most 16 leading annotations, and discards overflow without failing the request.

> [!WARNING]
> Frontend redaction does not guarantee source-free worker logs. The Python worker framework prints uncaught exception messages and chained causes to stderr; provider and engine logs are independently controlled. Keep sources and credentials out of those messages and local cache-path names, and restrict access to worker logs.

## Troubleshooting

<AccordionGroup>
  <Accordion title="LoRA fails to load">
    **Check S3 connectivity:**

    ```bash
    aws s3 ls s3://my-loras/ --recursive
    ```

    **Check the cache directory:**

    ```bash
    ls -la ~/.cache/dynamo_loras/
    # or the path set in DYN_LORA_PATH
    ```

    **Check worker logs:**

    ```bash
    kubectl logs deployment/my-worker | grep -i lora
    ```

    Confirm `--max-lora-rank` is at least your adapter's rank.
  </Accordion>

  <Accordion title="Model not found after loading">
    - Verify the LoRA name matches exactly (case-sensitive)
    - List loaded adapters: `curl http://localhost:9090/v1/loras` (port-forward the worker's `DYN_SYSTEM_PORT` first on Kubernetes)
    - Check worker logs for discovery registration errors
  </Accordion>

  <Accordion title="Inference returns the base model response">
    - Confirm the request `model` field matches the loaded `lora_name`
    - Verify the adapter is loaded on the worker handling the request
    - For vLLM disaggregated serving, load the adapter on both prefill and decode workers
  </Accordion>
</AccordionGroup>
