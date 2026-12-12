<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Ergo: SGLang serving on GB300 (aggregated and 1P1D)

These recipes serve Ergo with Dynamo and SGLang on GB300. The aggregated recipe runs one TP8/EP8 worker across 2 nodes (8 GPUs). The disaggregated recipe runs one prefill worker and one decode worker, each TP8/EP8 across 2 nodes (16 GPUs). Both use DSpark speculative decoding.

Status: experimental. The numbers below were measured on GB300 with one workload (AgentX trace).

## What changed in this version

- Checkpoint: Ergo from Hugging Face: `Amazon-FMR/Ergo-mxfp8` (MXFP8 target model) and `Amazon-FMR/Ergo-dspark` (DSpark draft model). The Job stores them as `Ergo-mxfp8_hf` and `dspark_hf`.
- Image: `nvcr.io/nvidia/ai-dynamo/sglang-runtime:1.8.0-ergo-dev.1`. It is self-contained (Dynamo 1.8.0 and the Ergo SGLang runtime).
- Draft KV cache: `--speculative-draft-kv-cache-dtype bf16` is required. Without it the draft KV cache follows the FP8 target KV cache and the acceptance length collapses to about 1.1.
- Parsers and processor: the workers use `--dyn-reasoning-parser ergo --reasoning-parser ergo --dyn-tool-call-parser ergo`. The frontend uses `--dyn-chat-processor dynamo`.
- Frontend: CPU only. It requests no GPU (`NVIDIA_VISIBLE_DEVICES=void`) and does not count in the results.
- Workers set `DYN_HEALTH_CHECK_ENABLED=false`: the Dynamo canary health check restarts the worker on this image.
- Invalid JSON schema requests now return HTTP 400 (they returned HTTP 500 before).

## Layout

```text
recipes/ergo/
├── README.md
├── model-cache/model-cache.yaml          PVC for the weights
├── model-cache/model-download.yaml       Hugging Face download Job
├── perf/perf.yaml                        AIPerf AgentX benchmark Job
└── sglang/
    ├── agg-gb300-agentic/
    │   ├── .kustomize-matrix.yaml
    │   ├── deploy-gb300.yaml             rendered manifest (apply this)
    │   ├── kustomization.yaml
    │   └── kustomize/
    │       ├── base/deploy.yaml          source of the manifest, with comments
    │       └── overlays/gb300/kustomization.yaml
    ├── disagg-gb300-agentic/              same layout, 1P1D
    ├── agg-b200-agentic/                  B200 aggregated (deploy-b200.yaml, overlays/b200)
    └── disagg-b200-agentic/               B200 1P1D (deploy-b200.yaml, overlays/b200)
```

## Hardware

- Aggregated: 2 GB300 NVL nodes, 4 GPUs each, 8 GPUs in total.
- Disaggregated: 4 GB300 NVL nodes, 16 GPUs in total.
- All worker nodes of one deployment must be in one NVLink domain (ComputeDomain / MNNVL).
- The frontend runs on CPU and needs no GPU.

## Prerequisites

- A Kubernetes cluster with the Dynamo platform and operator installed. The `v1beta1` DynamoGraphDeployment API is required.
- The NVIDIA ComputeDomain DRA driver, so that the `ComputeDomain` resource can create an MNNVL channel.
- The operator must accept `runtimeVersionOverride: "1.8.0"`. The override pins the runtime version explicitly.
- Access to nvcr.io for the runtime image.
- A `shared-model-cache` PVC with read access from all pods (ReadOnlyMany or ReadWriteMany). Use `model-cache/model-cache.yaml` as a start and set the storage class. The two model directories are about 1.1 TB.

### PVC layout

```text
ergo/Ergo-mxfp8_hf/    target model weights (MXFP8, 65 shards, 1087 GiB)
ergo/dspark_hf/        DSpark draft model weights
```

The weights come from the public Hugging Face repositories `Amazon-FMR/Ergo-mxfp8` and `Amazon-FMR/Ergo-dspark`. No token is needed. `model-cache/model-download.yaml` contains a Job that downloads them into `Ergo-mxfp8_hf` and `dspark_hf` on the PVC. See the license in each repository.

The workers read `MODEL_PATH` and `DRAFT_MODEL_PATH` from their environment. The defaults point to `/shared-model-cache/ergo/Ergo-mxfp8_hf` and `/shared-model-cache/ergo/dspark_hf`. The frontend takes the same target path in `--model-path` (for the tokenizer and chat template). Change these values in `kustomize/base/deploy.yaml` if your layout is different.

## Deploy

Run from the repository root.

```bash
export NAMESPACE=default   # change to the namespace you deploy into
kubectl apply -f recipes/ergo/model-cache/model-cache.yaml -n ${NAMESPACE}   # once; creates the PVC
kubectl apply -f recipes/ergo/model-cache/model-download.yaml -n ${NAMESPACE}   # once; the Job fills the PVC
kubectl wait --for=condition=complete job/ergo-model-download -n ${NAMESPACE} --timeout=14400s   # the download is about 1.1 TB
kubectl apply -f recipes/ergo/sglang/agg-gb300-agentic/deploy-gb300.yaml -n ${NAMESPACE}
kubectl wait --for=condition=Ready dynamographdeployment/ergo-sglang-gb300-agg-agentic \
  -n ${NAMESPACE} --timeout=7200s
kubectl port-forward svc/ergo-sglang-gb300-agg-agentic-frontend 8000:8000 -n ${NAMESPACE}
```

Run the smoke test and the benchmark from a second terminal, because `kubectl port-forward` stays in the foreground. Run `export NAMESPACE=default` (or your namespace) in that terminal too.

Plan for a long start. Weight loading takes longer when several pods read the same shared volume at once (node-local NVMe loads in about 1 minute). CUDA graph capture comes after that.

Smoke test. The served model name is `ergo`.

```bash
curl http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"ergo","messages":[{"role":"user","content":"Reply with exactly: READY"}],"temperature":0,"max_tokens":256}'
```

To regenerate the rendered manifest after you edit the base:

```bash
scripts/kustomize-matrix.py unfold recipes/ergo/sglang/agg-gb300-agentic/.kustomize-matrix.yaml
scripts/kustomize-matrix.py render recipes/ergo/sglang/agg-gb300-agentic/.kustomize-matrix.yaml
```

## Engine settings that matter

All settings are in `kustomize/base/deploy.yaml`. Do not change them one by one without a benchmark.

- TP8, EP8, `deepep_v2` direct mode, `trtllm_mha` attention, MXFP8 weights, fp8_e4m3 KV cache.
- MoE runner: `deep_gemm`. DeepEP v2 runs only with this runner; `flashinfer_prims_ts` needs `--moe-a2a-backend none`.
- DSpark speculative decoding, block size 7, draft model unquantized, draft KV cache in bf16.
- `--mem-fraction-static 0.85`, HiCache disabled, `--max-running-requests 128`, `--chunked-prefill-size 16384`.
- Aggregated only: `--swa-full-tokens-ratio 0.08`, `--schedule-policy fcfs`, `--cuda-graph-max-bs-decode 256`, `--tokenizer-worker-num 2` together with `DYN_FORWARDPASS_METRIC_PORT=""`.
- Disaggregated: prefill and decode use `--swa-full-tokens-ratio 0.03`, decode uses `--cuda-graph-max-bs-decode 128`. Do not copy the aggregated values over.
- `--dyn-reasoning-parser ergo --reasoning-parser ergo --dyn-tool-call-parser ergo`. Do not add `--tool-call-parser`: `dynamo.sglang` rejects it together with `--dyn-tool-call-parser`.
- `--quantization mxfp8` stays with the pre-quantized `Ergo-mxfp8_hf` checkpoint.

Why `DYN_FORWARDPASS_METRIC_PORT` is empty: the operator injects this port into every worker. `dynamo.sglang` then turns on forward-pass metrics. SGLang rejects `--tokenizer-worker-num` together with forward-pass metrics. An empty value in the pod template overrides the injected value. Cost: no forward-pass metrics (planner and some observability).

## Benchmark method

- Tool: AIPerf 0.13.0, chat endpoint, streaming. See `perf/perf.yaml`.
- Workload: AgentX agentic trace replay (dataset `semianalysis_cc_traces_weka_062126`, scenario `inferencex-agentx-mvp`), 1200 s profiling phase, agentic warmup.
- Concurrency ladder (closed loop users). The knee is the highest concurrency that meets the SLA.
- SLA: user output tok/s P50 at least 50 and TTFT P50 below 2 s.
- Figure of merit: output tok/s per GPU at the knee. The worker GPUs are counted (8 for aggregated, 16 for 1P1D).
- Use a fresh engine for every point (restart the workers between runs). A warm engine gives higher numbers.
- Client tokenizer: use the Ergo tokenizer (the `Ergo-mxfp8_hf` directory). A wrong tokenizer changes the prompt token counts a lot.

```bash
kubectl delete job ergo-aiperf -n ${NAMESPACE} --ignore-not-found   # a finished Job is not run again
kubectl apply -f recipes/ergo/perf/perf.yaml -n ${NAMESPACE}
kubectl logs -f job/ergo-aiperf -n ${NAMESPACE}
```

Set `ENDPOINT`, `CONCURRENCY`, and `DURATION` in the Job `env` section.

### Measurement method

Throughput rows were measured with the DSpark acceptance length pinned to the vendor-measured golden value of 4.28 (block size 7), by using the acceptance simulation of SGLang. This makes runs comparable. Accuracy and functional checks were measured without pinning. The pinning is a measurement setting and is not part of the recipe: the manifests in this directory use real DSpark acceptance. With real acceptance, throughput depends on the acceptance length of your traffic.

## Results

Knobs tested and the settings of the recipes: sweep at concurrency 48 with the acceptance length pinned to 4.28. The fused Ergo/DSpark kernel settings and attention KV splits are in both recipes. DSpark block size 4 (acceptance 3.60) and block size 5 (acceptance 3.92) are both below block size 7 (acceptance 4.28).

| Recipe | GPUs | Concurrency | tok/s/GPU (figure of merit) | user tok/s P50 | TTFT P50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Aggregated | 8 | 48 | 87.9 | 142.4 | 0.49 s |
| Disaggregated 1P1D | 16 | 96 | 106.7 | 114.7 | 1.18 s |

Both rows meet the SLA at the listed concurrency (see "Measurement method"). The aggregated recipe was measured at concurrency 48 only, with a large margin on the user tok/s limit, so its knee is higher.

1P1D ladder at pinned acceptance: c80 91.7 tok/s/GPU (user tok/s P50 131.1, TTFT P50 0.88 s) and c96 106.7 meet the SLA. c112 reaches 123.7 tok/s/GPU but misses it (TTFT P50 6.9 s). The 1P1D knee is c96.

### Accuracy (aggregated, no acceptance pinning)

| Benchmark | Result |
| --- | ---: |
| GPQA-Diamond (198 questions) | 0.909 (180/198) |
| IFEval prompt strict | 0.924 |
| IFEval instruction strict | 0.942 |
| IFEval prompt loose | 0.932 |
| IFEval instruction loose | 0.948 |

For GPQA-Diamond, one standard deviation is about 2.1 points at 198 questions.

### Accuracy (disaggregated 1P1D, no acceptance pinning)

| Benchmark | Result |
| --- | ---: |
| GPQA-Diamond (198 questions) | 0.924 (183/198) |
| IFEval prompt strict | 0.909 |
| IFEval instruction strict | 0.932 |
| IFEval prompt loose | 0.921 |
| IFEval instruction loose | 0.939 |

The aggregated and 1P1D results agree within run-to-run noise.

### Functional gate (aggregated and 1P1D)

The functional gate passes 7/7 checks on both recipes, including SANITY, TOOL_CALL, JSON_SCHEMA, NEEDLE_225K, SCHEMA_A, and SCHEMA_B. SCHEMA_A (`response_format` with an invalid type) and SCHEMA_B (a JSON schema with an unclosed regex class) return HTTP 400.

## GB300 disaggregated (1P1D)

`sglang/disagg-gb300-agentic` runs the same model as one prefill worker and one decode worker: prefill TP8/EP8 over 2 nodes and decode TP8/EP8 over 2 nodes, 16 GPUs in total. Mooncake moves the KV cache between the two workers over MNNVL. DSpark runs on both roles. The layout is the same as the aggregated recipe. The recipe has one `ComputeDomain` for both workers.

```bash
kubectl apply -f recipes/ergo/sglang/disagg-gb300-agentic/deploy-gb300.yaml -n ${NAMESPACE}   # 16 GPUs, 4 nodes
kubectl wait --for=condition=Ready dynamographdeployment/ergo-sglang-gb300-1p1d-agentic \
  -n ${NAMESPACE} --timeout=7200s
kubectl port-forward svc/ergo-sglang-gb300-1p1d-agentic-frontend 8000:8000 -n ${NAMESPACE}
```

Prerequisites, PVC layout, smoke test, and benchmark method are the same as for the aggregated recipe. The 4 worker pods must be in one NVLink domain. Do not run the aggregated and the 1P1D recipe on the same nodes. Start the engine alone: when many pods read the same shared volume at once, the weight load can take a long time, and some clusters remove pods that are not Ready after 2 hours.

When to pick which:

- Aggregated needs half the GPUs. Compare the two figures of merit in the results table.
- The aggregated recipe needs half the GPUs. The two recipes were measured at different concurrency points, so compare them at your own target load. Choose 1P1D when you want prefill and decode as separate workers, for example to scale them independently.
- The 1P1D TTFT tail (P90) is longer, because one prefill pair serves all requests. Use aggregated if you need a short tail.
- Scale both with independent deployments.

## B200 (aggregated and 1P1D)

`sglang/agg-b200-agentic` runs one TP8/EP8 worker on one 8-GPU B200 node (8 GPUs). `sglang/disagg-b200-agentic` runs one TP8/EP8 prefill worker and one TP8/EP8 decode worker, each on one 8-GPU B200 node (16 GPUs), with Mooncake KV transfer between the nodes. Image, checkpoint, PVC layout, parsers, served model name, and the bf16 draft KV cache are the same as for GB300. No ComputeDomain is used.

```bash
kubectl apply -f recipes/ergo/sglang/agg-b200-agentic/deploy-b200.yaml -n ${NAMESPACE}      # 8 GPUs, 1 node
kubectl apply -f recipes/ergo/sglang/disagg-b200-agentic/deploy-b200.yaml -n ${NAMESPACE}   # 16 GPUs, 2 nodes
```

B200 prerequisites in addition to the common ones:

- Host memory: the aggregated worker and the 1P1D prefill worker use HiCache (`--hicache-size 120`). With the bf16 draft KV cache SGLang also allocates a draft host pool, about 1.43 TB of host memory per node in total. The worker requests `memory: 1450Gi` so it lands on a node with that much free host memory; on a node shared with other workloads it is OOMKilled at startup.
- RDMA (1P1D only): the prefill and decode workers move the KV cache over RDMA. If your cluster exposes RDMA through a device plugin resource or needs an explicit device list (`--disaggregation-ib-device`, `NCCL_IB_HCA`), add them in your own overlay. They are cluster specific and not part of the recipe.

B200 engine settings (all in `kustomize/base/deploy.yaml`; they differ from GB300 on purpose):

- `deep_gemm` MoE runner, `--mem-fraction-static 0.9`, `--swa-full-tokens-ratio 0.03`, `--disable-custom-all-reduce`.
- Aggregated: `--max-running-requests 72`, `--cuda-graph-max-bs-decode 72`, HiCache 120 (kernel IO, page_first, write_through), fused Ergo/DSpark env set, `SGLANG_ERGO_PREFILL_SEQ_PARALLEL=1`.
- 1P1D prefill: `--max-running-requests 64`, HiCache 120, `deepep_v2`, no fused env set. 1P1D decode: `--max-running-requests 128`, `--moe-a2a-backend none`, `--disaggregation-decode-enable-radix-cache`, fused env set.
- Aggregated worker: `EP_DISABLE_GIN=1`. DeepEP v2 otherwise needs NCCL GIN (RDMA NICs in the pod) and the worker fails at startup with "NCCL GIN is unavailable"; with it set the single-node worker needs no RDMA.
- Frontend: KV router (`--router-mode kv`) with hard session affinity (`DYN_ROUTER_SESSION_AFFINITY_MODE=hard`), so an agentic session stays on one worker and reuses its prefix cache.

### B200 results

Same method as GB300 (AgentX, 1200 s, fresh engine per point, acceptance length pinned to 4.28 for throughput, SLA user tok/s P50 at least 50 and TTFT P50 below 2 s).

| Recipe | GPUs | Concurrency | tok/s/GPU (figure of merit) | user tok/s P50 | TTFT P50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Aggregated | 8 | 66 | 103.9 | 82.0 | 0.65 s |
| Disaggregated 1P1D | 16 | 32 | 32.8 | 145.4 | 0.94 s |

Both rows meet the SLA. The aggregated point was not pushed to the knee (user tok/s P50 82 leaves headroom).

The rendered manifests were re-checked by deploying `deploy-b200.yaml` as shipped (only cluster scheduling, the PVC path, and for 1P1D the RDMA resource added in a local overlay): aggregated 104.8 tok/s/GPU (user tok/s P50 82.2, TTFT P50 0.68 s) and 1P1D 34.8 tok/s/GPU (user tok/s P50 148.2, TTFT P50 0.54 s) at the same concurrencies, both within run-to-run noise of the table above.

The bf16 draft KV cache costs KV capacity on B200: per worker about 3.58M tokens without it and 2.93M with it (aggregated), 3.54M and 2.96M (1P1D decode). The aggregated recipe loses about 5 percent (109.6 to 103.9 tok/s/GPU at concurrency 66). One B200 decode node limits 1P1D to low concurrency on AgentX; the warmup at concurrency 48 and above did not complete within the 1200 s request timeout.

### B200 accuracy (no acceptance pinning)

| Benchmark | Aggregated | Disaggregated 1P1D |
| --- | ---: | ---: |
| GPQA-Diamond (198 questions) | 0.934 (185/198) | 0.899 (178/198) |
| IFEval prompt strict | 0.919 | 0.891 |
| IFEval instruction strict | 0.940 | 0.920 |
| IFEval prompt loose | 0.934 | 0.909 |
| IFEval instruction loose | 0.951 | 0.932 |

The aggregated and 1P1D results agree within run-to-run noise (GPQA-Diamond one standard deviation is about 2.1 points; both recipes run the same weights, engine settings, and bf16 draft KV cache). GPQA-Diamond: AIPerf 0.13.0 `--accuracy-benchmark gpqa_diamond`, temperature 1.0, top_p 0.95, max tokens 100000, concurrency 10. IFEval: lm-eval `ifeval`, chat template, temperature 0, max_gen_toks 8192. Measured acceptance length (engine log, unpinned): aggregated 3.62 during GPQA-Diamond and 3.42 during IFEval; 1P1D 3.59 during GPQA-Diamond.

### B200 QA suite (aggregated and 1P1D)

API QA suite, P0 tests, run against the endpoint with real acceptance. Aggregated (deployed from `deploy-b200.yaml`): P0 57 PASS, 13 KNOWN (open Dynamo frontend trackers), 1 FAIL, 25 SKIP. 1P1D: P0 57 PASS, 13 KNOWN, 1 FAIL, 25 SKIP. In both, the one P0 FAIL is `high_effort_reasoning` on `/v1/responses` (reasoning-budget exhaustion), the same known failure as on GB300; it is non-blocking under `FOR_CND_CI=true`.

## Known limitations

- The Dynamo frontend rejects some OpenAI parameters:
  - `custom_labels`, `json_schema`, and `response_format` on `/v1/completions`.
  - `max_tool_calls` and `top_logprobs` on `/v1/responses`.
  - `stop_token_ids` is limited to 32 entries.
- `min_p` is not supported together with DSpark speculative decoding (the request returns HTTP 400).
- Streaming on `/v1/responses` does not send the `response.in_progress`, `response.created`, and `response.completed` events.
- A high-effort reasoning request on `/v1/responses` with a small `max_output_tokens` (2048) can spend the whole budget on reasoning and return an incomplete response. Use a larger budget.
- Forward-pass metrics are off in both recipes: the workers set `DYN_FORWARDPASS_METRIC_PORT` to an empty string. In the aggregated recipe this is also the cost of gateway mode (`--tokenizer-worker-num 2`). See the notes above.
- Results were measured with one trace (AgentX) and with the acceptance length pinned (see "Measurement method").

## What we did not ship and why

- Speculative decoding off: a large loss in user tok/s.
- Target KV cache in bf16: the KV pool halves and the SLA is missed.
- Attention backends `flashinfer` and `fa4`: slower, and a crash with fp8 KV.
- Decode context parallel (`--dcp-size`): not supported with `trtllm_mha`.
- Prefill context parallel (`--attention-context-parallel-size 2`): crashes.
- Two-batch overlap: refused by DeepEP v2. Of the MoE runners, only `deep_gemm` runs with DeepEP v2.
- Larger prefill chunks (32768): no gain, and they need a larger DeepEP dispatch budget.
- TP4 (weights do not fit on 4 GPUs) and EP different from TP (DeepEP v2 ties them): not possible.
- 16 GPU layouts with 2 aggregated replicas or one TP16 worker, and 1P2D or 2P1D: worse per GPU than the recipe unit.
- B200 1P2D with the bf16 draft KV cache: the AgentX warmup stalled at concurrency 112 and 84 (decode KV capacity). Without the bf16 draft KV cache 1P2D measured 96.1 tok/s/GPU at concurrency 112, but that configuration collapses the real acceptance length, so it is not shipped.

