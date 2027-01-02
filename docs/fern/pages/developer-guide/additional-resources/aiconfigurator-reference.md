---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: AIConfigurator Reference
subtitle: Compare aggregated and disaggregated layouts before deployment
---

This page is the full reference for the `aiconfigurator` command from release 0.12.0 of the
[`aiconfigurator`](https://pypi.org/project/aiconfigurator/) Python package: sizing aggregated and
disaggregated Dynamo deployments, generating deployment artifacts, and validating them. Dynamo does
not depend on the separate `aiconfigurator` or `aiconfigurator-core` distributions; install the
release yourself as shown in [Quick Start](#quick-start).

> [!NOTE]
> The [AISimulate](https://pypi.org/project/aisim/) package (`aisim`), which a Dynamo installation
> includes, also installs a command named `aiconfigurator`. In a shared environment, the package
> installed last owns the command. This page describes release 0.12.0; if `aiconfigurator version`
> prints another version, the command comes from `aisim` and its output differs from the examples
> here.
>
> Release 0.12.0 is deprecated: each run logs a warning that it is planned for removal in
> AIConfigurator 0.13.0 and points to AISimulate. For recommendations from the maintained
> AISimulate models, see
> [DynoSim Sweeps](../../cli/operations/simulation-with-dynosim/dynosim-sweeps.mdx).

If you only need a parallelism layout for a DGD
you are already authoring, use the shorter [Sizing with AIConfigurator](../../kubernetes/disaggregated-serving/sizing-with-aiconfigurator.mdx)
tutorial. For the serving architecture and deployment-path overview, start with
[Disaggregated Serving](../../kubernetes/disaggregated-serving/overview.md).

AIConfigurator is a performance optimization tool that helps you find a strong
starting configuration for deploying LLMs with Dynamo. Given a supported model,
GPU system, backend, and SLA target, it searches aggregated and disaggregated
layouts and can generate deployment artifacts for the selected target.

> [!IMPORTANT]
> **Check support first.** AIConfigurator only produces reliable estimates for
> model + system + backend + version combinations in its
> [support matrix](https://ai-dynamo.github.io/aiconfigurator/support-matrix/).
> Confirm yours is covered before sweeping configurations with
> `aiconfigurator cli support --model-path <model> --system <sku> --backend <backend>`.
> If the combination is not supported, AIConfigurator falls back to weaker
> modeling and the output may not reflect real performance — see
> [Supported Configurations](#supported-configurations) for the full matrix and
> alternatives.

## When to Use AIConfigurator

When deploying LLMs with Dynamo, you need to make several critical decisions:
- **Aggregated vs Disaggregated**: Which architecture gives better performance for your workload?
- **Worker Configuration**: How many prefill and decode workers to deploy?
- **Parallelism Settings**: What tensor/pipeline parallel configuration to use?
- **SLA Compliance**: How to meet your TTFT and TPOT targets?

AIConfigurator is useful when you want:
- candidate configurations that are filtered against your SLA requirements
- generated Dynamo configuration files and Kubernetes manifests
- performance comparisons between aggregated and disaggregated strategies
- a support check for a model/system/backend combination before you tune by hand (see the support-first callout above)

Exact runtime and throughput gains depend on the model, hardware, backend,
traffic shape, and available performance data. Treat AIConfigurator output as a
validated starting point, then benchmark the generated configuration in your
cluster.

### End-to-End Workflow

![Your target, the model, GPU system, backend, GPU count, ISL and OSL, and TTFT and TPOT targets, goes to AIConfigurator, which you run with aiconfigurator cli default (step 1). It writes ranked aggregated and disaggregated configurations to the save directory, which you review (step 2). You apply k8s_deploy.yaml to run a Dynamo deployment (step 3). AIPerf, run from k8s_bench.yaml or bench_run.sh, sends load at the estimated concurrency to the deployment and measures it against the prediction (step 4).](../../../assets/img/simulation-aiconfigurator-workflow.svg)

### Aggregated vs Disaggregated Architecture

AIConfigurator evaluates two deployment architectures and recommends the best one for your workload.
The diagram shows example layouts on 8 GPUs; the walkthrough below reports the ranked results for its
workload.

![Example layouts on 8 GPUs. Aggregated: the frontend, with its router, sends each request to one of two TP4 workers, each running prefill and decode, and streams the tokens back. Disaggregated: the frontend sends the prompt to one of two TP2 prefill workers; the prefill worker hands the KV cache to one TP4 decode worker over NIXL; the decode worker generates the tokens, which stream back through the frontend.](../../../assets/img/simulation-agg-vs-disagg.svg)

### When to Use Each Architecture

![Start from the AIConfigurator results. If disaggregated is not ranked above aggregated, use aggregated. If it is, check for a fast KV transfer path between the prefill and decode pools, RDMA across nodes or NVLink. Without one, the KV cache falls back to TCP, so use aggregated. With one, use disaggregated. Either way, benchmark the chosen layout with AIPerf.](../../../assets/img/simulation-agg-or-disagg.svg)

Two rules of thumb can also help: prefer disaggregated when the ISL/OSL ratio is above 8:1, and when AIConfigurator shows disaggregated more than 20% faster than aggregated. They are not encoded in AIConfigurator, so treat them as starting points and confirm with an AIPerf run.

## Quick Start

Use Python 3.11 through 3.13. Install release 0.12.0 in its own virtual environment so that the
`aiconfigurator` command comes from that release.

```bash
# Install the release that provides the command
python3 -m venv .venv-aiconfigurator
source .venv-aiconfigurator/bin/activate
python3 -m pip install aiconfigurator==0.12.0

# Confirm the command; this prints "aiconfigurator 0.12.0"
aiconfigurator version

# Optional: check whether the model/system/backend is covered
aiconfigurator cli support \
  --model-path Qwen/Qwen3-32B-FP8 \
  --system h200_sxm \
  --backend vllm

# Find optimal configuration for vLLM backend
aiconfigurator cli default \
  --model-path Qwen/Qwen3-32B-FP8 \
  --total-gpus 8 \
  --system h200_sxm \
  --backend vllm \
  --isl 4000 \
  --osl 500 \
  --ttft 600 \
  --tpot 25 \
  --database-mode SILICON \
  --deployment-target dynamo-j2 \
  --save-dir ./results_vllm

# Deploy on Kubernetes. Each run writes a new directory under --save-dir,
# so select the most recent one.
RUN_DIR=$(ls -dt ./results_vllm/Qwen/Qwen3-32B-FP8_* | head -n 1)
kubectl apply -f "$RUN_DIR/agg/top1/k8s_deploy.yaml"
```

## Complete Walkthrough: vLLM on H200

This section walks through a validated example deploying Qwen3-32B-FP8 on 8× H200 GPUs using vLLM.

### Step 1: Run AIConfigurator

```bash
aiconfigurator cli default \
  --model-path Qwen/Qwen3-32B-FP8 \
  --system h200_sxm \
  --total-gpus 8 \
  --isl 4000 \
  --osl 500 \
  --ttft 600 \
  --tpot 25 \
  --backend vllm \
  --deployment-target dynamo-j2 \
  --generator-set K8sConfig.k8s_namespace=$YOUR_NAMESPACE \
  --generator-set K8sConfig.k8s_pvc_name=$YOUR_PVC \
  --save-dir ./results_vllm
```

**Parameters explained:**
- `--model-path`: HuggingFace model ID or local path (e.g., `Qwen/Qwen3-32B-FP8`). `--model` is also accepted as an alias.
- `--system`: GPU system type (`h200_sxm`, `h100_sxm`, `a100_sxm`)
- `--total-gpus`: Number of GPUs available for deployment
- `--isl` / `--osl`: Input/Output sequence lengths in tokens
- `--ttft` / `--tpot`: SLA targets - Time To First Token (ms) and Time Per Output Token (ms)
- `--backend`: Inference backend (`vllm`, `trtllm`, or `sglang`)
- `--backend-version`: Optional backend version. When omitted, AIConfigurator uses its default version for the system and logs the version it loaded (`0.24.0` for vLLM on `h200_sxm` in release 0.12.0). A version without performance data fails and lists the available versions.
- `--deployment-target`: Artifact target. `dynamo-j2` generates Dynamo Kubernetes manifests; other targets are available in the upstream CLI.
- `--save-dir`: Directory to save generated deployment configs

### Step 2: Review the Results

AIConfigurator prints a comparison of aggregated and disaggregated deployment strategies. Release
0.12.0 prints the following for the Step 1 command:

```text
********************************************************************************
*                         AIConfigurator Final Results                         *
********************************************************************************
  ----------------------------------------------------------------------------
  Input Configuration & SLA Target:
    Model: Qwen/Qwen3-32B-FP8 (is_moe: False)
    Total GPUs: 8
    Best Experiment Chosen: disagg at 363.29 tokens/s/gpu (disagg 1.52x better than agg)
  ----------------------------------------------------------------------------
  Overall Best Configuration:
    - Best Throughput: 2,906.28 tokens/s
    - Per-GPU Throughput: 363.29 tokens/s/gpu
    - Per-User Throughput: 40.42 tokens/s/user
    - Request Rate: 5.81 req/s
    - TTFT: 509.16ms
    - TPOT: 24.74ms
    - Request Latency: 12853.92ms
  ----------------------------------------------------------------------------
  Pareto Frontier:
       Qwen/Qwen3-32B-FP8 Pareto Frontier: tokens/s/gpu_cluster vs tokens/s/user
      +------------------------------------------------------------------------+
1300.0+ ** agg                                                                 |
      | ff disagg                                                              |
      | xx disagg selected                                                     |
1083.3+          *                                                             |
      |           *                                                            |
      |            **                                                          |
 866.7+             f**                                                        |
      |              ffffff                                                    |
 650.0+                  **ff                                                  |
      |                    **ff                                                |
      |                       *fff                                             |
 433.3+                          *ffff*                                        |
      |                               fffffx                                   |
      |                                 *** f                                  |
 216.7+                                   ***f*                                |
      |                                       fff***                           |
      |                                          fff*****                      |
   0.0+                                                  **                    |
      ++-----------------+-----------------+----------------+-----------------++
       0                20                40               60                80
tokens/s/gpu_cluster                 tokens/s/user

  ----------------------------------------------------------------------------
  Deployment Details:
    (p) stands for prefill, (d) stands for decode, bs stands for batch size, a replica stands for the smallest scalable unit xPyD of the disagg system
    Some math: total gpus used = replicas * gpus/replica
               gpus/replica = (p)gpus/worker * (p)workers + (d)gpus/worker * (d)workers; for Agg, gpus/replica = gpus/worker
               gpus/worker = tp * pp * dp = etp * ep * pp for MoE models; tp * pp for dense models (underlined numbers are the actual values in math)

agg Top Configurations: (Ranked by tokens/s/gpu)
+------+---------+--------------+---------------+-------+--------+-----------------+-------------+-------------------+----------+--------------+-------------+----------+----+
| Rank | backend | tokens/s/gpu | tokens/s/user | req/s |  TTFT  | request_latency | concurrency | total_gpus (used) | replicas | gpus/replica | gpus/worker | parallel | bs |
+------+---------+--------------+---------------+-------+--------+-----------------+-------------+-------------------+----------+--------------+-------------+----------+----+
|  1   |   vllm  |    239.21    |     40.90     |  3.84 | 315.48 |     12516.09    |  48 (=12x4) |     8 (8=4x2)     |    4     |      2       |   2 (=2x1)  |  tp2pp1  | 12 |
|  2   |   vllm  |    236.71    |     40.77     |  3.79 | 410.54 |     12648.54    |  48 (=6x8)  |     8 (8=8x1)     |    8     |      1       |   1 (=1x1)  |  tp1pp1  | 6  |
|  3   |   vllm  |    172.62    |     47.08     |  2.77 | 241.07 |     10840.56    |  30 (=15x2) |     8 (8=2x4)     |    2     |      4       |   4 (=4x1)  |  tp4pp1  | 15 |
|  4   |   vllm  |    120.96    |     41.00     |  1.94 | 204.50 |     12376.15    |  24 (=24x1) |     8 (8=1x8)     |    1     |      8       |   8 (=8x1)  |  tp8pp1  | 24 |
+------+---------+--------------+---------------+-------+--------+-----------------+-------------+-------------------+----------+--------------+-------------+----------+----+

disagg Top Configurations: (Ranked by tokens/s/gpu)
+------+---------+--------------+---------------+-------+--------+-----------------+-------------+-------------------+----------+--------------+------------+----------------+-------------+-------+------------+----------------+-------------+-------+
| Rank | backend | tokens/s/gpu | tokens/s/user | req/s |  TTFT  | request_latency | concurrency | total_gpus (used) | replicas | gpus/replica | (p)workers | (p)gpus/worker | (p)parallel | (p)bs | (d)workers | (d)gpus/worker | (d)parallel | (d)bs |
+------+---------+--------------+---------------+-------+--------+-----------------+-------------+-------------------+----------+--------------+------------+----------------+-------------+-------+------------+----------------+-------------+-------+
|  1   |   vllm  |    363.29    |     40.42     |  5.81 | 509.16 |     12853.92    |  78 (=39x2) |     8 (8=2x4)     |    2     | 4 (=1x1+3x1) |     1      |    1 (=1x1)    |    tp1pp1   |   1   |     3      |    1 (=1x1)    |    tp1pp1   |   13  |
|  2   |   vllm  |    239.43    |     43.30     |  3.83 | 509.16 |     12034.57    |  48 (=48x1) |     8 (8=1x8)     |    1     | 8 (=2x1+3x2) |     2      |    1 (=1x1)    |    tp1pp1   |   1   |     3      |    2 (=2x1)    |    tp2pp1   |   16  |
|  3   |   vllm  |    93.72     |     40.67     |  1.50 | 509.16 |     12778.08    |  20 (=20x1) |     8 (8=1x8)     |    1     | 8 (=4x1+1x4) |     4      |    1 (=1x1)    |    tp1pp1   |   1   |     1      |    4 (=4x1)    |    tp4pp1   |   20  |
+------+---------+--------------+---------------+-------+--------+-----------------+-------------+-------------------+----------+--------------+------------+----------------+-------------+-------+------------+----------------+-------------+-------+
********************************************************************************
```

**Reading the output:**
- **tokens/s/gpu**: Overall throughput efficiency — higher is better
- **tokens/s/user**: Per-request generation speed (inverse of TPOT)
- **req/s**: Predicted request rate for the whole deployment
- **TTFT**: Predicted time to first token
- **concurrency**: Total concurrent requests across all replicas (e.g., `48 (=12x4)` means batch size 12 × 4 replicas)
- **agg Rank 1** recommends TP2 with 4 replicas — simpler to deploy
- **disagg Rank 1** recommends 2 replicas, each with 1 prefill worker (TP1) and 3 decode workers (TP1). It has higher throughput but needs a fast KV transfer path between the prefill and decode workers: RDMA, or NVLink when they share a node and NVLink is enabled between pods. Without one, the KV cache moves over TCP.

### Step 3: Deploy on Kubernetes

Each run writes its results to a new directory under `--save-dir`:

```text
<save-dir>/<org>/<model>_<system>_<backend>_isl<isl>_osl<osl>_ttft<ttft>_tpot<tpot>_<number>
```

`<org>/<model>` is the Hugging Face model ID. `<number>` is a random integer chosen at each run, so
the path changes from run to run. The run logs the full path in a line that starts with
`Saving results to`. For the Step 1 command, the directory holds ready-to-use Kubernetes manifests:

```text
results_vllm
└── Qwen
    └── Qwen3-32B-FP8_h200_sxm_vllm_isl4000_osl500_ttft600_tpot25_<number>
        ├── agg
        │   ├── best_config_topn.csv
        │   ├── exp_config.yaml
        │   ├── pareto.csv
        │   ├── top1
        │   │   ├── bench_run.sh          # aiperf benchmark sweep script (bare-metal)
        │   │   ├── generator_config.yaml
        │   │   ├── k8s_bench.yaml        # aiperf benchmark sweep Job (Kubernetes)
        │   │   ├── k8s_deploy.yaml       # Kubernetes DynamoGraphDeployment
        │   │   ├── per_ops_source.json
        │   │   ├── run_0.sh
        │   │   └── sflow.yaml
        │   ...
        ├── disagg
        │   ├── best_config_topn.csv
        │   ├── exp_config.yaml
        │   ├── pareto.csv
        │   ├── top1
        │   │   ├── bench_run.sh          # aiperf benchmark sweep script (bare-metal)
        │   │   ├── generator_config.yaml
        │   │   ├── k8s_bench.yaml        # aiperf benchmark sweep Job (Kubernetes)
        │   │   ├── k8s_deploy.yaml       # Kubernetes DynamoGraphDeployment
        │   │   ├── run_0.sh
        │   │   └── sflow.yaml
        │   ...
        └── pareto_frontier.png
```

Each `topN` directory holds the files for the configuration ranked N in the matching Step 2 table.

#### Prerequisites

Before deploying, ensure you have:

1. **HuggingFace Token Secret** (for gated models):
   ```bash
   kubectl create secret generic hf-token-secret \
     -n your-namespace \
     --from-literal=HF_TOKEN="your-huggingface-token"
   ```

2. **Model Cache PVC** (recommended for faster restarts):
   ```yaml
   apiVersion: v1
   kind: PersistentVolumeClaim
   metadata:
     name: model-cache
     namespace: your-namespace
   spec:
     accessModes:
       - ReadWriteMany
     resources:
       requests:
         storage: 100Gi
   ```

#### Deploy the Configuration

The generated `k8s_deploy.yaml` provides a starting point. You'll typically need to customize it for your environment.
To apply the aggregated rank 1 manifest from the most recent run:

```bash
RUN_DIR=$(ls -dt ./results_vllm/Qwen/Qwen3-32B-FP8_* | head -n 1)
kubectl apply -f "$RUN_DIR/agg/top1/k8s_deploy.yaml"
```

**Complete deployment example** with model cache and production settings:

```yaml
apiVersion: nvidia.com/v1alpha1
kind: DynamoGraphDeployment
metadata:
  name: dynamo-agg
  namespace: your-namespace
spec:
  backendFramework: vllm
  pvcs:
    - name: model-cache
      create: false           # Use existing PVC
  services:
    Frontend:
      componentType: frontend
      replicas: 1
      volumeMounts:
        - name: model-cache
          mountPoint: /opt/models
      envs:
        - name: HF_HOME
          value: /opt/models
      extraPodSpec:
        mainContainer:
          image: nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.8.0
          imagePullPolicy: IfNotPresent

    worker:
      envFromSecret: hf-token-secret
      componentType: worker
      replicas: 4
      resources:
        limits:
          gpu: "2"
      sharedMemory:
        size: 16Gi            # Required for vLLM
      volumeMounts:
        - name: model-cache
          mountPoint: /opt/models
      envs:
        - name: HF_HOME
          value: /opt/models
      extraPodSpec:
        mainContainer:
          image: nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.8.0
          workingDir: /workspace
          imagePullPolicy: IfNotPresent
          command:
            - python3
            - -m
            - dynamo.vllm
          args:
            - --model
            - "Qwen/Qwen3-32B-FP8"
            - "--no-enable-prefix-caching"
            - "--tensor-parallel-size"
            - "2"
            - "--pipeline-parallel-size"
            - "1"
            - "--data-parallel-size"
            - "1"
            - "--kv-cache-dtype"
            - "fp8"
            - "--max-model-len"
            - "6000"
            - "--max-num-seqs"
            - "1024"
```

**Key deployment settings:**

| Setting | Purpose | Notes |
|---------|---------|-------|
| `backendFramework: vllm` | Tells Dynamo which runtime to use | Required at spec level |
| `pvcs` + `volumeMounts` | Caches model weights across restarts | Mount at `/opt/models` (not `/root/`) |
| `HF_HOME` env var | Points HuggingFace to cache location | Must match `mountPoint` |
| `sharedMemory.size: 16Gi` | IPC memory for vLLM | 16Gi for vLLM, 80Gi for TRT-LLM |
| `envFromSecret` | Injects HF_TOKEN | Required for gated models |

### Step 4: Validate with AIPerf

After deployment, validate the predictions against actual performance using [AIPerf](https://github.com/ai-dynamo/aiperf).

> ℹ️ Run AIPerf **inside the cluster** to avoid network latency affecting measurements.

AIC automatically generates AIPerf scripts along with Dynamo configs and stores them in the results folder (when `--save-dir ...` is specified). For Kubernetes deployments, you can run benchmarks using `k8s_bench.yaml`; while for bare-metal systems, use the `bench_run.sh` script. These scripts execute AIPerf across a concurrency list: the default set (`1 2 8 16 32 64 128`) along with `BenchConfig.estimated_concurrency` and its values within ±5%. You can also customize this concurrency list as needed.

By default, AIPerf results will be saved in `/tmp/bench_artifacts` of the containers. If PVC name is specified in `--generator-set K8sConfig.k8s_pvc_name=$YOUR_PVC`, result artifacts will be saved in the PVC volume mount instead.

![From the AIConfigurator output: concurrency 48, written 12x4 for batch size times replicas, maps to --concurrency 48; your ISL 4000 and OSL 500 map to --isl 4000 --osl 500; the model Qwen/Qwen3-32B-FP8 maps to -m Qwen/Qwen3-32B-FP8. Best practice adds --num-requests of at least 40 times the concurrency, and --extra-inputs ignore_eos:true so every request generates exactly OSL tokens.](../../../assets/img/simulation-aiperf-params.svg)

| AIC Output | AIPerf Parameter | Notes |
|------------|-----------------|-------|
| `concurrency: 48 (=12x4)` | `--concurrency 48` | Use total concurrency when benchmarking via the frontend |
| ISL/OSL targets | `--isl 4000 --osl 500` | Match your AIC inputs |
| - | `--num-requests 1920` | Use `concurrency × 40` minimum for statistical stability |
| - | `--extra-inputs "ignore_eos:true"` | Ensures exact OSL tokens generated |

> **Note on concurrency**: AIC reports concurrency as `total (=bs × replicas)`. When benchmarking through the frontend (which routes to all replicas), use the total value. If benchmarking a single replica directly, use the per-replica `bs` value instead.

```yaml
apiVersion: batch/v1
kind: Job
metadata:
  name: aiperf-benchmark
  namespace: your-namespace
spec:
  template:
    spec:
      restartPolicy: Never
      containers:
      - name: aiperf
        image: python:3.10
        command:
        - /bin/bash
        - -c
        - |
          pip install aiperf
          aiperf profile \
            -m Qwen/Qwen3-32B-FP8 \
            --endpoint-type chat \
            -u http://dynamo-agg-frontend:8000 \
            --isl 4000 --isl-stddev 0 \
            --osl 500 --osl-stddev 0 \
            --num-requests 1920 \
            --concurrency 48 \
            --streaming \
            --extra-inputs "ignore_eos:true" \
            --num-warmup-requests 40 \
            --ui-type simple
```

```bash
kubectl apply -f k8s_bench.yaml
kubectl logs -f -l job-name=aiperf-benchmark
```

**Validated results** (Qwen3-32B-FP8, 8× H200, TP2×4 replicas, aggregated):

The **AIC Prediction** column comes from an earlier AIConfigurator release, not from the release
0.12.0 output in Step 2, which predicts 239.21 tokens/s/gpu at concurrency 48 for this layout. The
**Actual** column holds the cluster measurements that were compared with that earlier prediction.

| Metric | AIC Prediction (earlier release) | Actual (avg) | Status |
|--------|---------------|--------------|--------|
| TTFT (ms) | 509 | 209 | Better than target |
| ITL/TPOT (ms) | 16.49 | 15.06 | Within 10% |
| Throughput (req/s) | ~6.3 | 6.9 | Within 10% |
| Total Output TPS | ~3,178 | 3,462 | Within 10% |

> [!NOTE]
> The table above is a validation example, not a universal guarantee. Expect
> variance across clusters, backend versions, model cache settings, and network
> fabric. Run multiple benchmark passes and compare against the generated
> concurrency and sequence-length assumptions.

## Fine-Tuning Your Deployment

AIConfigurator provides a strong starting point. Here's how to iterate for production:

### Adjusting for Actual Workload

If your real workload differs from the benchmark parameters:

```bash
# For longer outputs (chat/code generation):
# increase OSL, relax TTFT target
aiconfigurator cli default \
  --model-path Qwen/Qwen3-32B-FP8 \
  --total-gpus 8 \
  --system h200_sxm \
  --backend vllm \
  --isl 2000 \
  --osl 2000 \
  --ttft 1000 \
  --tpot 25 \
  --save-dir ./results_long_output
```

### Exploring Alternative Configurations

Use `exp` mode to compare custom configurations:

```yaml
# custom_exp.yaml
exps:
  - exp_tp2
  - exp_tp4

exp_tp2:
  mode: "patch"
  serving_mode: "agg"
  model_path: "Qwen/Qwen3-32B-FP8"
  total_gpus: 8
  system_name: "h200_sxm"
  backend_name: "vllm"
  isl: 4000
  osl: 500
  ttft: 600
  tpot: 25
  config:
    agg_worker_config:
      tp_list: [2]

exp_tp4:
  mode: "patch"
  serving_mode: "agg"
  model_path: "Qwen/Qwen3-32B-FP8"
  total_gpus: 8
  system_name: "h200_sxm"
  backend_name: "vllm"
  isl: 4000
  osl: 500
  ttft: 600
  tpot: 25
  config:
    agg_worker_config:
      tp_list: [4]
```

```bash
aiconfigurator cli exp --yaml-path custom_exp.yaml --save-dir ./results_custom
```

For production disaggregated deployments, validate the KV transfer path before
tuning replica counts. See [Disaggregated Serving](../../kubernetes/disaggregated-serving/overview.md#enable-multi-node-transfer)
for RDMA prerequisites, the DGD resource pattern, and NIXL/UCX verification.

### Tuning vLLM-Specific Parameters

Override vLLM engine parameters with `--generator-set`:

```bash
aiconfigurator cli default \
  --model-path Qwen/Qwen3-32B-FP8 \
  --total-gpus 8 \
  --system h200_sxm \
  --backend vllm \
  --isl 4000 --osl 500 \
  --ttft 600 --tpot 25 \
  --save-dir ./results_tuned \
  --generator-set Workers.agg.kv_cache_free_gpu_memory_fraction=0.85 \
  --generator-set Workers.agg.max_num_seqs=2048
```

Run `aiconfigurator cli default --generator-help` to see all available parameters.

### Prefix Caching Considerations

For workloads with repeated prefixes such as system prompts:

- Leave `--prefix` at its default `0` when the workload has no reusable prefix.
- Set `--prefix <tokens>` to model a fixed cached prefix, and configure the deployed backend to
  match that assumption.

AIConfigurator's default predictions assume no cached prefix.

## Supported Configurations

### Backends and Versions

For a comprehensive breakdown of which model/system/backend/version combinations are supported in both aggregated and disaggregated modes, refer to the [**support matrix**](https://ai-dynamo.github.io/aiconfigurator/support-matrix/). Release 0.12.0 packages its generated and tested per-system CSV data under `aiconfigurator_core/systems/support_matrix`.

You can also check if a system / framework version is supported via the `aiconfigurator cli support` command. For example:
```bash
aiconfigurator cli support --model-path Qwen/Qwen3-32B-FP8 --system h100_sxm --backend-version 1.2.0rc5
```


## Common Use Cases

```bash
# Strict latency SLAs (real-time chat)
aiconfigurator cli default \
  --model-path meta-llama/Llama-3.1-70B \
  --total-gpus 16 \
  --system h200_sxm \
  --backend vllm \
  --ttft 200 --tpot 8

# High throughput (batch processing)
aiconfigurator cli default \
  --model-path Qwen/Qwen3-32B-FP8 \
  --total-gpus 32 \
  --system h200_sxm \
  --backend trtllm \
  --ttft 2000 --tpot 50

# Request latency constraint (end-to-end SLA)
aiconfigurator cli default \
  --model-path Qwen/Qwen3-32B-FP8 \
  --total-gpus 16 \
  --system h200_sxm \
  --backend vllm \
  --request-latency 12000 \
  --isl 4000 --osl 500
```

## Additional Options

```bash
# Quick config generation (no parameter sweep)
aiconfigurator cli generate \
  --model-path Qwen/Qwen3-32B-FP8 \
  --total-gpus 8 \
  --system h200_sxm \
  --backend vllm

# Check model/system support
aiconfigurator cli support \
  --model-path Qwen/Qwen3-32B-FP8 \
  --system h200_sxm \
  --backend vllm
```

## Troubleshooting

### AIConfigurator Issues

**Model not found**: Use the full HuggingFace path (e.g., `Qwen/Qwen3-32B-FP8` not `QWEN3_32B`)

**Backend version mismatch**: Check supported versions with `aiconfigurator cli support --model-path <model> --system <system> --backend <backend>`

### Deployment Issues

**Pods crash with "Permission denied" on cache directory**:
- Mount the PVC at `/opt/models` instead of `/root/.cache/huggingface`
- Set `HF_HOME=/opt/models` environment variable
- Ensure the PVC has `ReadWriteMany` access mode

**Workers stuck in CrashLoopBackOff**:
- Check logs: `kubectl logs <pod-name> --previous`
- Verify `sharedMemory.size` is set (16Gi for vLLM, 80Gi for TRT-LLM)
- Ensure HuggingFace token secret exists and is named correctly

**Model download slow on every restart**:
- Add PVC for model caching (see deployment example above)
- Verify `volumeMounts` and `HF_HOME` are configured on workers

**"Context stopped or killed" errors (disaggregated only)**:
- Deploy ETCD and NATS infrastructure (required for KV cache transfer)
- See [Dynamo Kubernetes Guide](../../kubernetes/getting-started/quickstart.mdx) for platform setup

### Performance Issues

**OOM errors**: Reduce `--max-num-seqs` or increase tensor parallelism

**Performance below predictions**:
- Verify warmup requests are sufficient (40+ recommended)
- Check for competing workloads on the cluster
- Ensure KV cache memory fraction is optimized
- Run benchmarks from inside the cluster to eliminate network latency

**Disaggregated TTFT extremely high (10+ seconds)**:
Start by checking the **RDMA and KV transfer path**. Without RDMA or another
fast transfer path, KV cache transfer may fall back to TCP and become a severe
bottleneck.

To diagnose:
```bash
# Check if RDMA resources are allocated
kubectl get pod <worker-pod> -o yaml | grep -A5 "resources:"

# Check UCX transport in logs
kubectl logs <worker-pod> | grep -i "UCX\|transport"
```

To fix:
1. Ensure your cluster has RDMA device plugin installed
2. Add `rdma/ib` resource requests to worker pods
3. Add `IPC_LOCK` capability to security context
4. Add UCX environment variables. See [Disaggregated Serving](../../kubernetes/disaggregated-serving/overview.md#enable-multi-node-transfer)
   for the deployment pattern and verification steps.

**Disaggregated working but throughput lower than aggregated**:
For balanced workloads (ISL/OSL ratio between 2:1 and 10:1), aggregated is often better. Disaggregated shines for:
- Very long inputs (ISL > 8000) with short outputs
- Workloads needing independent prefill/decode scaling

## Learn More

- [AISimulate package](https://pypi.org/project/aisim/)
- [AIConfigurator compatibility support matrix](https://ai-dynamo.github.io/aiconfigurator/support-matrix/)
- [Dynamo Installation Guide](../../kubernetes/installation/install-dynamo.md)
- [Benchmarking Guide](../../recipes/feature-benchmarks/benchmarking-guide.md)
