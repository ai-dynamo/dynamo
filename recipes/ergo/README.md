<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Ergo: SGLang serving on GB300 (aggregated and 1P1D)

These recipes serve Ergo with Dynamo and SGLang on GB300. The aggregated recipe runs one TP8/EP8 worker across 2 nodes (8 GPUs). The disaggregated recipe runs one prefill worker and one decode worker, each TP8/EP8 across 2 nodes (16 GPUs). Both use DSpark speculative decoding.

Status: experimental. The numbers below were measured on GB300 with one workload (AgentX trace).

## What changed in this version

- Checkpoint: Ergo v3 from NGC (MXFP8 target model `Ergo-mxfp8_hf`, DSpark draft model `dspark_hf`, HF layout).
- Image: `nvcr.io/nvidia/ai-dynamo/sglang-runtime:1.8.0-ergo-dev.1`. It is the 1.8.0-ergo-dev.1 release container and is self-contained (Dynamo 1.8.0 and the Ergo SGLang runtime). The results below were measured on a CI build of the same release content, before this container was published; re-validation on the published container is tracked in the PR description. The runtime-overlay component and all PVC overlay mounts (`/sgl`, `/deps`, `PYTHONPATH`) are removed.
- Draft KV cache: `--speculative-draft-kv-cache-dtype bf16` is required with the v3 draft model. Without it the draft KV cache follows the FP8 target KV cache and the acceptance length collapses to about 1.1.
- Parsers and processor: the workers use `--dyn-reasoning-parser ergo --reasoning-parser ergo --dyn-tool-call-parser ergo`. The frontend uses `--dyn-chat-processor dynamo`.
- Frontend: CPU only. It requests no GPU (`NVIDIA_VISIBLE_DEVICES=void`) and does not count in the results.
- Workers set `DYN_HEALTH_CHECK_ENABLED=false`: the Dynamo canary health check restarts the worker on this image.
- Invalid JSON schema requests now return HTTP 400 (they returned HTTP 500 before).

## Layout

```text
recipes/ergo/
├── README.md
├── model-cache/model-cache.yaml          PVC and NGC download Job for the v3 weights
├── perf/perf.yaml                        AIPerf AgentX benchmark Job
└── sglang/
    ├── agg-gb300-agentx/
    │   ├── .kustomize-matrix.yaml
    │   ├── deploy-gb300.yaml             rendered manifest (apply this)
    │   ├── kustomization.yaml
    │   └── kustomize/
    │       ├── base/deploy.yaml          source of the manifest, with comments
    │       └── overlays/gb300/kustomization.yaml
    └── disagg-gb300-agentx/              same layout, 1P1D
```

## Hardware

- Aggregated: 2 GB300 NVL nodes, 4 GPUs each, 8 GPUs in total.
- Disaggregated: 4 GB300 NVL nodes, 16 GPUs in total.
- All worker nodes of one deployment must be in one NVLink domain (ComputeDomain / MNNVL).
- The frontend runs on CPU and needs no GPU.

## Prerequisites

- A Kubernetes cluster with the Dynamo platform and operator installed. The `v1beta1` DynamoGraphDeployment API is required.
- The NVIDIA ComputeDomain DRA driver, so that the `ComputeDomain` resource can create an MNNVL channel.
- The operator must accept `runtimeVersionOverride: "1.8.0"`. The override pins the runtime version explicitly for this pre-release image tag.
- Access to nvcr.io for the runtime image.
- A `shared-model-cache` PVC with read access from all pods (ReadOnlyMany or ReadWriteMany). Use `model-cache/model-cache.yaml` as a start and set the storage class. The two model directories are about 1.1 TB.

### PVC layout

```text
ergo/Ergo-mxfp8_hf/    target model weights (MXFP8, 65 shards, 1087 GiB)
ergo/dspark_hf/        DSpark draft model weights
```

The model weights come from NGC model `0886876425485018/briskglade-real/briskglade-1t-a55b`, version `v3`. `model-cache/model-cache.yaml` contains a Job that downloads only the two directories above. It needs a secret `ngc-api-secret` with the key `NGC_API_KEY`.

The workers read `MODEL_PATH` and `DRAFT_MODEL_PATH` from their environment. The defaults point to `/shared-model-cache/ergo/Ergo-mxfp8_hf` and `/shared-model-cache/ergo/dspark_hf`. The frontend takes the same target path in `--model-path` (for the tokenizer and chat template). Change these values in `kustomize/base/deploy.yaml` if your layout is different.

## Deploy

Run from the repository root.

```bash
export NAMESPACE=default   # change to the namespace you deploy into
kubectl apply -f recipes/ergo/model-cache/model-cache.yaml -n ${NAMESPACE}   # once; the Job fills the PVC
kubectl apply -f recipes/ergo/sglang/agg-gb300-agentx/deploy-gb300.yaml -n ${NAMESPACE}
kubectl wait --for=condition=Ready dynamographdeployment/ergo-sglang-gb300-agg-agentx \
  -n ${NAMESPACE} --timeout=7200s
kubectl port-forward svc/ergo-sglang-gb300-agg-agentx-frontend 8000:8000 -n ${NAMESPACE}
```

Run the smoke test and the benchmark from a second terminal, because `kubectl port-forward` stays in the foreground.

Plan for a long start. Weight loading takes longer when several pods read the same shared volume at once (node-local NVMe loads in about 1 minute). CUDA graph capture comes after that.

Smoke test. The served model name is `ergo`.

```bash
curl http://localhost:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"ergo","messages":[{"role":"user","content":"Reply with exactly: READY"}],"temperature":0,"max_tokens":256}'
```

To regenerate the rendered manifest after you edit the base:

```bash
scripts/kustomize-matrix.py unfold recipes/ergo/sglang/agg-gb300-agentx/.kustomize-matrix.yaml
scripts/kustomize-matrix.py render recipes/ergo/sglang/agg-gb300-agentx/.kustomize-matrix.yaml
```

## Engine settings that matter

All settings are in `kustomize/base/deploy.yaml`. Do not change them one by one without a benchmark.

- TP8, EP8, `deepep_v2` direct mode, `trtllm_mha` attention, MXFP8 weights, fp8_e4m3 KV cache.
- MoE runner: `flashinfer_prims_ts` in both recipes (about 4 percent more output tok/s per GPU than `deep_gemm` for the aggregated recipe at the same acceptance length on this image; for 1P1D together with the fused kernels +6 percent at c96).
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
kubectl apply -f recipes/ergo/perf/perf.yaml -n ${NAMESPACE}
kubectl logs -f job/ergo-aiperf -n ${NAMESPACE}
```

Set `ENDPOINT`, `CONCURRENCY`, and `DURATION` in the Job `env` section.

### Measurement method

Throughput rows were measured with the DSpark acceptance length pinned to the vendor-measured golden value of 4.28 (block size 7), by using the acceptance simulation of SGLang. This makes runs comparable. Accuracy and functional checks were measured without pinning. The pinning is a measurement setting and is not part of the recipe: the manifests in this directory use real DSpark acceptance. With real acceptance, throughput depends on the acceptance length of your traffic.

## Results

Every result on this page was measured on the v3 checkpoint (`Ergo-mxfp8_hf` with the `dspark_hf` draft).

Knobs tested and the settings of the recipes: sweep at concurrency 48 with the acceptance length pinned to 4.28, output tok/s per GPU: baseline with deep_gemm 86.7; fused Ergo/DSpark kernel env set 87.9 (+1.3 percent); fused env set with the flashinfer_prims_ts MoE runner 90.2 (+4.0 percent, shipped); DSpark block size 4 (acceptance 3.60) 85.5 and block size 5 (acceptance 3.92) 86.9, both below block size 7; prims_ts attention for draft and target 87.8 (no gain, not shipped). The 1P1D recipe carries the same MoE runner and fused kernel settings (not swept separately).

| Recipe | GPUs | Concurrency | tok/s/GPU (figure of merit) | user tok/s P50 | TTFT P50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Aggregated | 8 | 128 | 194.8 | 51.5 | 1.68 s |
| Disaggregated 1P1D | 16 | 96 | 113.1 | 134.0 | 0.90 s |

Both rows meet the SLA at the listed concurrency (see "Measurement method").

Aggregated ladder at pinned acceptance: c64 116.7, c96 188.1, c128 194.8 output tok/s per GPU. c128 is the knee, the highest concurrency that meets the SLA, but only just (user tok/s P50 51.5 against the limit of 50, TTFT P50 1.68 s, TTFT P90 6.9 s). c96 leaves more margin (user tok/s P50 88.0, TTFT P50 0.84 s). The c64 run drew a heavier slice of the trace (input length P50 99K tokens against 74K to 79K for the other runs), which is why its throughput is low; the rows are single runs. 1P1D ladder with the shipped settings: c96 113.1 (meets), c112 146.3 (misses, TTFT P50 2.33 s); with the base settings (deep_gemm, no fused kernels) c80 91.7, c96 106.7, c112 123.7 (misses).

### Accuracy (aggregated, v3 checkpoint, no acceptance pinning)

| Benchmark | Result |
| --- | ---: |
| GPQA-Diamond (198 questions) | 0.934 (185/198) |
| IFEval prompt strict | 0.909 |
| IFEval instruction strict | 0.934 |
| IFEval prompt loose | 0.924 |
| IFEval instruction loose | 0.944 |

For GPQA-Diamond, one standard deviation is about 2.1 points at 198 questions.

### Accuracy (disaggregated 1P1D, v3 checkpoint, no acceptance pinning)

| Benchmark | Result |
| --- | ---: |
| GPQA-Diamond (198 questions) | 0.909 (180/198) |
| IFEval prompt strict | 0.917 |
| IFEval instruction strict | 0.940 |
| IFEval prompt loose | 0.924 |
| IFEval instruction loose | 0.945 |

The aggregated and 1P1D results agree within run-to-run noise.

### Functional gate (aggregated and 1P1D, v3 checkpoint)

The functional gate passes 7/7 checks on both recipes, each measured on the v3 checkpoint, including SANITY, TOOL_CALL, JSON_SCHEMA, NEEDLE_225K, SCHEMA_A, and SCHEMA_B. SCHEMA_A (`response_format` with an invalid type) and SCHEMA_B (a JSON schema with an unclosed regex class) return HTTP 400. They returned HTTP 500 before.

## GB300 disaggregated (1P1D)

`sglang/disagg-gb300-agentx` runs the same model as one prefill worker and one decode worker: prefill TP8/EP8 over 2 nodes and decode TP8/EP8 over 2 nodes, 16 GPUs in total. Mooncake moves the KV cache between the two workers over MNNVL. DSpark runs on both roles. The layout is the same as the aggregated recipe. The recipe has one `ComputeDomain` for both workers.

```bash
kubectl apply -f recipes/ergo/sglang/disagg-gb300-agentx/deploy-gb300.yaml -n ${NAMESPACE}   # 16 GPUs, 4 nodes
kubectl wait --for=condition=Ready dynamographdeployment/ergo-sglang-gb300-1p1d-agentx \
  -n ${NAMESPACE} --timeout=7200s
kubectl port-forward svc/ergo-sglang-gb300-1p1d-agentx-frontend 8000:8000 -n ${NAMESPACE}
```

Prerequisites, PVC layout, smoke test, and benchmark method are the same as for the aggregated recipe. The 4 worker pods must be in one NVLink domain. Do not run the aggregated and the 1P1D recipe on the same nodes. Start the engine alone: when many pods read the same shared volume at once, the weight load can take a long time, and some clusters remove pods that are not Ready after 2 hours.

When to pick which:

- Aggregated needs half the GPUs. Compare the two figures of merit in the results table.
- On this trace the aggregated recipe reached a higher SLA-compliant concurrency than 1P1D (c128 against c96) and needs half the GPUs. Choose 1P1D when you want prefill and decode as separate workers, for example to scale them independently.
- The 1P1D TTFT tail (P90) is longer, because one prefill pair serves all requests. Use aggregated if you need a short tail.
- Scale both with independent deployments.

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
- Two-batch overlap: refused by DeepEP v2. Of the MoE runners, only `deep_gemm` and `flashinfer_prims_ts` run with DeepEP v2.
- Larger prefill chunks (32768): no gain, and they need a larger DeepEP dispatch budget.
- TP4 (weights do not fit on 4 GPUs) and EP different from TP (DeepEP v2 ties them): not possible.
- 16 GPU layouts with 2 aggregated replicas or one TP16 worker, and 1P2D or 2P1D: worse per GPU than the recipe unit.

## Open follow-ups

- Record the Dynamo operator version used for the validation runs.
