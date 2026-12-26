---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Profiler Examples
subtitle: Complete DGDR profiling examples for dense and MoE models across rapid and thorough search strategies.
---

Complete examples for profiling with DGDRs.

## DGDR Examples

### Dense Model: Rapid

Fast profiling (~30 seconds):

```yaml
apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeploymentRequest
metadata:
  name: qwen-0-6b
spec:
  model: "Qwen/Qwen3-0.6B"
  image: "nvcr.io/nvidia/ai-dynamo/dynamo-planner:1.8.0"  # dynamo-frontend for Dynamo < 1.1.0
```

### Dense Model: Thorough

Profiling with real GPU measurements:

```yaml
apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeploymentRequest
metadata:
  name: vllm-dense-online
spec:
  model: "Qwen/Qwen3-0.6B"
  backend: vllm
  image: "nvcr.io/nvidia/ai-dynamo/dynamo-planner:1.8.0"  # dynamo-frontend for Dynamo < 1.1.0
  searchStrategy: thorough
```

### MoE Model

Multi-node MoE profiling with SGLang:

> [!IMPORTANT]
> The PVC referenced by `modelCache.pvcName` must already exist in the same namespace and contain
> the model weights at the specified `pvcModelPath`. The DGDR controller does not create or
> populate the PVC — it only mounts it into the profiling job and deployed workers.

```yaml
apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeploymentRequest
metadata:
  name: sglang-moe
spec:
  model: "deepseek-ai/DeepSeek-R1"
  backend: sglang
  image: "nvcr.io/nvidia/ai-dynamo/dynamo-planner:1.8.0"  # dynamo-frontend for Dynamo < 1.1.0

  hardware:
    numGpusPerNode: 8

  modelCache:
    pvcName: "model-cache"
    pvcModelPath: "deepseek-r1"      # path within the PVC
```

### Private Model

For gated or private HuggingFace models, create the standard token Secret:

```bash
kubectl create secret generic hf-token-secret \
  --from-literal=HF_TOKEN="${HF_TOKEN}" \
  -n ${NAMESPACE}
```

No DGDR override is required. The operator injects the Secret's `HF_TOKEN` key
into the profiling job as `HUGGING_FACE_HUB_TOKEN`:

```yaml
apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeploymentRequest
metadata:
  name: llama-private
spec:
  model: "meta-llama/Llama-3.1-8B-Instruct"
  image: "nvcr.io/nvidia/ai-dynamo/dynamo-planner:1.8.0"  # dynamo-frontend for Dynamo < 1.1.0
```

### Custom SLA Targets

Control how the profiler optimizes your deployment by specifying latency targets and workload
characteristics.

**Explicit TTFT + ITL targets** (default mode):

```yaml
apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeploymentRequest
metadata:
  name: low-latency-dense
spec:
  model: "Qwen/Qwen3-0.6B"
  image: "nvcr.io/nvidia/ai-dynamo/dynamo-planner:1.8.0"  # dynamo-frontend for Dynamo < 1.1.0

  sla:
    ttft: 500      # Time To First Token target in milliseconds
    itl: 20        # Inter-Token Latency target in milliseconds

  workload:
    isl: 2000      # expected input sequence length (tokens)
    osl: 500       # expected output sequence length (tokens)
```

**End-to-end latency target** (alternative to ttft+itl):

```yaml
spec:
  ...
  sla:
    e2eLatency: 10000    # total request latency budget in milliseconds
```

### Overrides

Use `overrides` to customize the profiling job pod spec — for example to add tolerations for
GPU node taints or inject environment variables.

**GPU node toleration** (common on GKE and shared clusters):

```yaml
apiVersion: nvidia.com/v1beta1
kind: DynamoGraphDeploymentRequest
metadata:
  name: dense-with-tolerations
spec:
  model: "Qwen/Qwen3-0.6B"
  image: "nvcr.io/nvidia/ai-dynamo/dynamo-planner:1.8.0"  # dynamo-frontend for Dynamo < 1.1.0

  overrides:
    profilingJob:
      template:
        spec:
          containers: []    # required placeholder; leave empty to inherit defaults
          tolerations:
            - key: nvidia.com/gpu
              operator: Exists
              effect: NoSchedule
```

**Override the generated DynamoGraphDeployment** (e.g., to inject worker environment variables):

```yaml
spec:
  ...
  overrides:
    dgd:
      apiVersion: nvidia.com/v1beta1
      kind: DynamoGraphDeployment
      spec:
        env:
          - name: TRITON_PTXAS_PATH
            value: "/usr/local/cuda/bin/ptxas"
        components:
          - name: worker
            podTemplate:
              spec:
                containers:
                  - name: main
                    env:
                      - name: CUSTOM_ENV
                        value: "my-value"
```

## SGLang Runtime Profiling

Profile SGLang workers at runtime via HTTP endpoints:

```bash
# Start profiling
curl -X POST http://localhost:9090/engine/control/start_profile \
  -H "Content-Type: application/json" \
  -d '{"output_dir": "/tmp/profiler_output"}'

# Run inference requests to generate profiling data...

# Stop profiling
curl -X POST http://localhost:9090/engine/control/stop_profile
```

A test script is provided at `examples/backends/sglang/test_sglang_profile.py`:

```bash
python examples/backends/sglang/test_sglang_profile.py
```

View traces using Chrome's `chrome://tracing`, [Perfetto UI](https://ui.perfetto.dev/), or TensorBoard.

## TensorRT-LLM Runtime Profiling

Use these endpoints with a Python TensorRT-LLM LLM worker
(`python3 -m dynamo.trtllm`) in aggregated, prefill, decode, or multimodal encode
mode. Diffusion workers and the experimental Rust sidecar have no runtime
profiling endpoints.

Set `DYN_SYSTEM_PORT=9090` when launching the worker, and leave
`TLLM_PROFILE_START_STOP` unset (static and runtime profiling schedules are
mutually exclusive). For classic TensorRT-LLM IPC proxy workers, also set
`TRTLLM_PROXY_BATCH_REQUESTS=1` at launch unless a single-owner request sender
or the dedicated proto admin channel is configured. Use `POST` to start and
stop profiling on the system port. On `1.4.0rc5`, omit `num_steps` and stop
profiling manually with `/engine/control/stop_profile`.

TensorRT-LLM `1.4.0rc5` creates `output_dir` only on the leader rank. If ranks
run on multiple nodes or in separate working directories, use a shared path
writable by every rank, such as `/shared/profiler_output`, or precreate the
directory at the path each rank resolves and grant each rank write access.

```bash
# Start profiling
curl -X POST http://localhost:9090/engine/control/start_profile \
  -H "Content-Type: application/json" \
  -d '{"output_dir": "/shared/profiler_output", "activities": ["CPU", "GPU"]}'

# Send inference requests to generate profiling data.

# Request a profiling stop
curl -X POST http://localhost:9090/engine/control/stop_profile
```

See [Runtime Profiling](profiler-guide.md#runtime-profiling) for the supported fields.
