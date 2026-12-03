<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# SGLang Kubernetes Deployment Configurations

This directory contains Kubernetes Custom Resource Definition (CRD) templates for deploying SGLang inference graphs using the **DynamoGraphDeployment** resource.

The `deploy/*.yaml` templates use the supported `nvidia.com/v1beta1` API.

## Available Deployment Patterns

### 1. **Aggregated Deployment** (`agg.yaml`)
Basic deployment pattern with frontend and a single decode worker.

**Architecture:**
- `Frontend`: OpenAI-compatible API server
- `SGLangDecodeWorker`: Single worker handling both prefill and decode

### 2. **Aggregated Router Deployment** (`agg_router.yaml`)
Enhanced aggregated deployment with KV cache routing capabilities.

**Architecture:**
- `Frontend`: OpenAI-compatible API server with router mode enabled (`--router-mode kv`)
- `SGLangDecodeWorker`: Single worker handling both prefill and decode

### 3. **Disaggregated Deployment** (`disagg.yaml`)**
High-performance deployment with separated prefill and decode workers.

**Architecture:**
- `Frontend`: HTTP API server coordinating between workers
- `SGLangDecodeWorker`: Specialized decode-only worker (`--disaggregation-mode decode`)
- `SGLangPrefillWorker`: Specialized prefill-only worker (`--disaggregation-mode prefill`)
- Communication via NIXL transfer backend (`--disaggregation-transfer-backend nixl`)

### 4. **Deployments with Intel XPU (Optional)** (see [`xpu/`](./xpu/))
Hardware-specific deployment templates for Intel GPUs using Kubernetes Dynamic Resource Allocation (DRA) or the Intel device plugin.

**Available Templates:**
- `agg_xpu_dra.yaml`: Aggregated deployment with DRA
- `agg_router_xpu_dra.yaml`: Aggregated deployment with the KV router and DRA
- `disagg_xpu_dra.yaml`: Disaggregated deployment with DRA
- `disagg_xpu.yaml`: Disaggregated deployment using traditional device plugin (non-DRA)

See the [XPU deployment README](./xpu/README.md) for detailed prerequisites and usage instructions.

### Gateway API Inference Extension

[gaie/agg.yaml](gaie/agg.yaml) uses a native Dynamo EPP and a direct-mode frontend sidecar
per SGLang worker. For model selection before worker selection, see the
[Switchyard deployment example](gaie/switchyard/README.md).

## Activation monitor setup

Start each [SGLang scorer](https://github.com/sgl-project/sglang/blob/50b27e929f368245e3bf814d35cdaa562f216bd9/docs/docs/advanced_features/activation_monitors.mdx#sidecar-score-service) with the same probe name and checkpoint as the workers. Bind its feature socket and HTTP listener to private addresses reachable by the workers and frontends, respectively.

| Deployment | Each frontend | Each worker |
| --- | --- | --- |
| One fixed scorer | `DYN_MONITOR_SCORES_ENDPOINTS='{"a":"http://scorer-a:8001"}'` | Set `DYN_MONITOR_SCORES_OWNER=a` and pass `--activation-monitor-sidecar-endpoint tcp://scorer-a:5557`. |
| Per-request scorer pool | Source the rendered settings below on every frontend. | Pass the two owner flags below on every eligible aggregate, prefill and decode worker. |

Both modes require `--activation-monitor-sidecar-probes`. Add `--activation-monitor-sidecar-input-scores` to collect prompt scores (both workers for PD).

### Per-request scorer pool

Use an SGLang build with per-request scorer routing. In [scorers.yaml](scorers.yaml), list each scorer’s advertised HTTP `IP:port` and feature endpoint. Mark one `default: true` for worker-local requests such as health checks. From the repository root:

```bash
MODEL=Qwen/Qwen3-0.6B
DEPLOY=examples/backends/sglang/deploy
python3 "$DEPLOY/render_scorer_pool.py" --model "$MODEL" "$DEPLOY/scorers.yaml" > scorer-pool.env &&
  source ./scorer-pool.env &&
  examples/backends/sglang/launch/agg.sh --model-path "$MODEL" \
    --activation-monitor-sidecar-probes '[{"name":"cyber","checkpoint":"/models/probe"}]' \
    --activation-monitor-sidecar-owners "$SGLANG_SCORER_OWNERS" \
    --activation-monitor-sidecar-default-owner "$SGLANG_SCORER_DEFAULT_OWNER"
```

Use the worker’s served model name for `--model`. For a deployment with two prefill workers and one decoder, run four scorer processes on one dedicated GPU. Give each scorer its own HTTP and feature ports and all three workers the same inventory. Send the same `X-Dynamo-Session-ID` on every turn so the conversation stays on one scorer.

For native HTTP re-prefill after retraction, both roles need the same `SGLANG_SCORER_ROUTING_KEY` and API key (if enabled). The prefill endpoint must accept the signed retry.

Add new destinations to workers before enabling them on frontends. To retire a scorer, stop assigning new requests to it and keep a frontend read route until retained scores expire. A scorer restart or history eviction can make cached-prefix scores unavailable. See [Request and read scores](../../../../docs/fern/pages/developer-guide/additional-resources/nvidia-request-extensions-nvext.md#activation-monitor-scores).

## CRD Structure

All templates use the **DynamoGraphDeployment** CRD:

```yaml
apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeployment
metadata:
  name: <deployment-name>
spec:
  components:
  - name: <component-name>
    type: worker
    podTemplate:
      spec:
        containers:
        - name: main
          # Container configuration
```

### Key Configuration Options

**Resource Management:**
```yaml
podTemplate:
  spec:
    containers:
    - name: main
      resources:
        requests:
          cpu: "10"
          memory: "20Gi"
        limits:
          nvidia.com/gpu: "1"
```

**Container Configuration:**
```yaml
podTemplate:
  spec:
    containers:
    - name: main
      image: my-registry/sglang-runtime:my-tag
      workingDir: /workspace/examples/backends/sglang
      command:
      - python3
      - -m
      - dynamo.sglang
      # Model-specific arguments
```

## Prerequisites

Before using these templates, ensure you have:

1. **Dynamo Kubernetes Platform installed** - See [Installing Dynamo Kubernetes Platform](../../../../docs/fern/pages/kubernetes/installation/install-dynamo.md)
2. **Kubernetes cluster with GPU support**
3. **Container registry access** for SGLang runtime images
4. **Hugging Face token secret** (referenced through `envFrom.secretRef`)

## Usage

### 1. Choose Your Template
Select the deployment pattern that matches your requirements:
- Use `agg.yaml` for development/testing
- Use `agg_router.yaml` for production with load balancing
- Use `disagg.yaml` for maximum performance
- Use `disagg_planner.yaml` for SLA-optimized performance
- Use [XPU templates](./xpu/) for Intel GPU clusters

### 2. Customize Configuration
Edit the template to match your environment:

```yaml
# Update image registry and tag
image: my-registry/sglang-runtime:my-tag

# Configure your model
args:
  - "--model-path"
  - "your-org/your-model"
  - "--served-model-name"
  - "your-org/your-model"
```

### 3. Deploy

Use the following command to deploy the deployment file.

First, create a secret for the HuggingFace token.
```bash
export HF_TOKEN=your_hf_token
kubectl create secret generic hf-token-secret \
  --from-literal=HF_TOKEN=${HF_TOKEN} \
  -n ${NAMESPACE}
```

Then, deploy the model using the deployment file.

```bash
export DEPLOYMENT_FILE=agg.yaml
kubectl apply -f $DEPLOYMENT_FILE -n ${NAMESPACE}
```

### 4. Using Custom Dynamo Frameworks Image for SGLang

To use a custom dynamo frameworks image for SGLang, you can update the deployment file using yq:

```bash
export DEPLOYMENT_FILE=agg.yaml
export FRAMEWORK_RUNTIME_IMAGE=<sglang-image>

yq '.spec.components[].podTemplate.spec.containers[] |= (if .name == "main" then .image = env(FRAMEWORK_RUNTIME_IMAGE) else . end)' $DEPLOYMENT_FILE > $DEPLOYMENT_FILE.generated
kubectl apply -f $DEPLOYMENT_FILE.generated -n $NAMESPACE
```

## Model Configuration

All templates use **DeepSeek-R1-Distill-Llama-8B** as the default model. But you can use any sglang argument and configuration. Key parameters:

## Monitoring and Health

- **Frontend health endpoint**: `http://<frontend-service>:8000/health`
- **Liveness probes**: Check process health every 60s

## Further Reading

- **Deployment Guide**: [Deploy with DGD](../../../../docs/fern/pages/kubernetes/model-deployment/deploy-with-dgd.md)
- **Quickstart**: [Deployment Quickstart](../../../../docs/fern/pages/kubernetes/getting-started/quickstart.mdx)
- **Platform Setup**: [Dynamo Kubernetes Platform Installation](../../../../docs/fern/pages/kubernetes/installation/install-dynamo.md)
- **Kubernetes Templates**: [SGLang Deployment Templates](../../../../docs/fern/pages/recipes/kubernetes-templates/dgd/sglang.mdx)
- **Kubernetes CRDs**: [Custom Resources Documentation](https://kubernetes.io/docs/concepts/extend-kubernetes/api-extension/custom-resources/)

## Troubleshooting

Common issues and solutions:

1. **Pod fails to start**: Check image registry access and HuggingFace token secret
2. **GPU not allocated**: Verify cluster has GPU nodes and proper resource limits
3. **Health check failures**: Review model loading logs and increase `initialDelaySeconds`
4. **Out of memory**: Increase memory limits or reduce model batch size

For additional support, refer to the [deployment guide](../../../../docs/fern/pages/kubernetes/getting-started/quickstart.mdx).
