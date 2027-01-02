<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Nemotron 3.5 Lightning Benchmark Results

This directory records full-trace benchmark results for the NVFP4 and BF16
variants of Nemotron 3.5 Lightning. The GB300 measurements use standard speculative
acceptance and appear separately from the synthetic acceptance rows.

## Workload

The benchmark replays the short 15% Mooncake-format agentic trace:

- Trace: `traces/64k_400_90kv_agent_new_noschedule_short_15perc.jsonl`
- Requests: 3,541
- Input/output shape: 64k input tokens, 400 output tokens
- KV cache reuse: 90%
- Pass criteria: `tok/s/user >= 50` and TTFT p50 < 5s

Rows use this AIPerf shape with the request count shown in the table:

```text
aiperf profile --custom-dataset-type mooncake_trace --num-requests <Requests> \
  --endpoint-type chat --streaming --use-server-token-count \
  --extra-inputs ignore_eos:true --request-timeout-seconds 1200
```

## Trace Results

### GB300

The highest passing full replays were DSpark at 152 and MTP at 208 concurrent requests. Keep `speculative-config` for normal acceptance. Each run used one GB300, two warm-up bursts at the selected concurrency and one replay of all 3,541 requests. The GB200 reference rows use synthetic acceptance lengths, so these results cannot isolate the effect of the GPU generation.

GB300 uses AIPerf Gen TPS/user p50 for user output. Each run returned 3,411 valid responses and 130 HTTP 400 errors from requests exceeding the 262,144-token context window. Percentiles cover successful requests.

Each aggregated worker uses TP1 and serves the BF16 base with [seven-token DSpark](../vllm/agg-gb300-dspark-bf16/deploy.yaml) or [three-token MTP](../vllm/agg-gb300-mtp-bf16/deploy.yaml). Each method ran on a separate ARM64 GB300 node with Dynamo 1.8.0 and vLLM 0.35.0. The table excludes short tuning trials.

The baseline sets `--max-num-batched-tokens 10240` and uses the default Triton Mamba prefill backend. The tuned profiles set the budget to 16384 and request FlashInfer for Mamba prefill. Both configurations use the FlashInfer Mamba decode backend and keep prefix caching enabled. The MTP profile also enables `--use-replayssm`. For the baseline rows, remove `--mamba-prefill-backend flashinfer` and `--use-replayssm` where present, restore the 10240-token budget and redeploy before changing concurrency.

MTP at 208 cleared the per-user target by 0.50 tok/s. For more headroom, start at 184 and measure on your own cluster.

The GB300 vLLM rows require TTFT p50 below 5,000 ms and Gen TPS/user p50 of at least 50 tok/s. The separate quotient divides aggregate throughput by request concurrency. Output tok/s/GPU is aggregate output throughput divided by one GPU. Bold concurrency marks the highest passing setting tested for each method. To replay another row, set `CONCURRENCY` to that row's value when invoking the script.

| Method | Settings | Concurrency | Valid | Errors | TTFT p50 (ms) | Output tok/s/GPU | Output tok/s ÷ concurrency | Gen tok/s/user p50 | Result |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| DSpark | Baseline | 58 | 3411 | 130 | 95.15 | 6864.51 | 118.35 | 97.77 | Pass |
| DSpark | FlashInfer prefill | 128 | 3411 | 130 | 141.80 | 8798.13 | 68.74 | 58.87 | Pass |
| DSpark | FlashInfer prefill | **152** | 3411 | 130 | 160.06 | 9394.15 | 61.80 | 51.64 | Pass |
| DSpark | FlashInfer prefill | 160 | 3411 | 130 | 163.19 | 9416.35 | 58.85 | 49.55 | Miss |
| DSpark | FlashInfer prefill | 168 | 3411 | 130 | 170.11 | 9437.03 | 56.17 | 47.98 | Miss |
| MTP | Baseline | 18 | 3411 | 130 | 64.39 | 3715.02 | 206.39 | 193.64 | Pass |
| MTP | ReplaySSM | 144 | 3411 | 130 | 136.25 | 9192.40 | 63.84 | 62.87 | Pass |
| MTP | ReplaySSM | 184 | 3411 | 130 | 155.61 | 10067.12 | 54.71 | 54.57 | Pass |
| MTP | ReplaySSM | 200 | 3411 | 130 | 165.19 | 10266.30 | 51.33 | 51.56 | Pass |
| MTP | ReplaySSM | **208** | 3411 | 130 | 171.87 | 10460.65 | 50.29 | 50.50 | Pass |
| MTP | ReplaySSM | 216 | 3411 | 130 | 183.90 | 10570.18 | 48.94 | 49.02 | Miss |

We limited AIPerf to 96 client workers to avoid warm-up resource exhaustion on the following runs (DSpark at 152, DSpark at 160, MTP at 200, MTP at 208, MTP at 216). The other runs used one client worker per concurrent request. The script selects the measured worker count separately from request concurrency. The largest client used a 64 GiB memory limit and a 32-core CPU limit.

Run AIPerf 0.12.0 from the repository root with Git LFS installed. In a new shell, set `METHOD=dspark` or `METHOD=mtp` to match the deployment.

To reproduce the measurements, run the script in the frontend namespace with `URL` unset. The script resolves the Service for the selected method. Schedule the client Pod on an eligible node and add tolerations for any blocking taints. To use the port-forward instead, keep it running and set `export URL=http://localhost:8000` in the client shell.

```bash
git lfs pull --include="recipes/kimi-k2.6/perf/traces/64k_400_90kv_agent_new_noschedule_short_15perc.jsonl"
bash recipes/nemotron-3.5-lightning/perf/benchmark-gb300.sh "$METHOD"
```

AIPerf 0.12.0 reported inconsistent `total_output_tokens` values on these vLLM runs. We verified `output_token_throughput.avg` by summing per-request output lengths and dividing by the measured duration.

### GB300 TensorRT-LLM

Both experimental targets use TensorRT-LLM 1.3.0rc24 in the Lightning-specific Dynamo runtime, with TP1, FP8 KV cache and the BF16 base checkpoint. Choose three-token MTP or standard decoding. Neither TensorRT-LLM profile requires an external draft model. The shared GB300 download Job also stages the DSpark draft for vLLM.

Concurrency 64 was the highest setting that passed, both with three-token MTP and without speculative decoding. Treat 64 as a starting point and not a proven limit. Both methods used normal acceptance. Each AIPerf 0.12.0 replay sent all 3,541 requests after two warm-up bursts. The targets are TTFT p50 below 5,000 ms and Gen TPS/user p50 of at least 50 tok/s. Output tok/s/GPU equals aggregate throughput on this single GPU.

AIPerf recorded 130 requests without generated content per run. The same requests exceeded the context limit on vLLM. Percentiles cover the 3,411 valid responses.

In a separate replay of one affected request on each GB300 TensorRT-LLM profile, both workers logged 287,260 prompt tokens against a 262,144-token limit. Both frontends returned HTTP 200 and streamed an error with code 500 followed by `[DONE]`. The original runs did not retain the raw streams.

Performance varied across runs, and results did not change steadily with concurrency. Standard decoding missed the per-user target at 48 but passed at 64 with little headroom. Validate the chosen concurrency on your cluster.

| Spec decode | Concurrency | Valid | Errors | TTFT p50 (ms) | Output tok/s/GPU | Output tok/s ÷ concurrency | Gen tok/s/user p50 | Result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| None | 48 | 3411 | 130 | 193.11 | 1513.87 | 31.54 | 32.12 | Miss |
| None | **64** | 3411 | 130 | 222.00 | 3054.54 | 47.73 | 50.44 | Pass |
| None | 72 | 3411 | 130 | 223.82 | 2071.70 | 28.77 | 30.00 | Miss |
| MTP | **64** | 3411 | 130 | 252.69 | 4782.67 | 74.73 | 73.67 | Pass |
| MTP | 72 | 3411 | 130 | 269.56 | 3443.88 | 47.83 | 45.52 | Miss |
| MTP | 80 | 3411 | 130 | 262.19 | 3904.00 | 48.80 | 46.73 | Miss |

Run AIPerf 0.12.0 from the repository root with Git LFS installed. In a new shell, set `METHOD=trt-mtp` or `METHOD=trt-base` to match the deployment.

To reproduce the measurements, run the script in the frontend namespace with `URL` unset. The script resolves the Service for the selected method. Schedule the client Pod on an eligible node and add tolerations for any blocking taints. To use the port-forward instead, keep it running and set `export URL=http://localhost:8000` in the client shell. Use `CONCURRENCY` to select another row.

```bash
git lfs pull --include="recipes/kimi-k2.6/perf/traces/64k_400_90kv_agent_new_noschedule_short_15perc.jsonl"
bash recipes/nemotron-3.5-lightning/perf/benchmark-gb300.sh "$METHOD"
```

### H100 and H200

| Precision | Recipe | FW | Mode | GPU | Routing | Spec method | Spec tok | Synthetic AL | Concurrency | Requests | Valid requests | Errors | TTFT p50 (ms) | Output tok/s/GPU | Tok/s/user |
|----------|--------|----|------|-----|---------|-------------|----------|--------------|-------------|----------|----------------|--------|---------------|------------------|------------|
| NVFP4 | `vllm/agg-h100-dflash/deploy.yaml` | vLLM | agg | H100 | Single worker | DFlash | 5 | 3.18 | 16 | 3541 | 3411 | 130 | 216.44 | 1757.75 | 109.86 |
| NVFP4 | `vllm/agg-h100-dspark/deploy.yaml` | vLLM | agg | H100 | Single worker | DSpark | 7 | 3.69 | 20 | 3541 | 3411 | 130 | 238.64 | 1878.11 | 93.91 |
| NVFP4 | `vllm/agg-h100-dspark-kv-router/deploy.yaml` | vLLM | agg | H100 | KV router | DSpark | 7 | 3.69 | 80 | 3541 | 3411 | 130 | 303.84 | 2037.43 | 101.87 |
| NVFP4 | `vllm/agg-h100-mtp/deploy.yaml` | vLLM | agg | H100 | Single worker | MTP | 7 | 3.687 | 12 | 3541 | 3411 | 130 | 241.21 | 1275.37 | 106.28 |
| NVFP4 | `vllm/agg-h200-dflash/deploy.yaml` | vLLM | agg | H200 | Single worker | DFlash | 5 | 3.18 | 16 | 3541 | 3411 | 130 | 243.30 | 1744.04 | 109.00 |
| NVFP4 | `vllm/agg-h200-dspark/deploy.yaml` | vLLM | agg | H200 | Single worker | DSpark | 7 | 3.69 | 20 | 3541 | 3411 | 130 | 243.97 | 2193.59 | 109.68 |
| NVFP4 | `vllm/agg-h200-dspark-kv-router/deploy.yaml` | vLLM | agg | H200 | KV router | DSpark | 7 | 3.69 | 80 | 3541 | 3411 | 130 | 286.67 | 2171.00 | 108.55 |
| NVFP4 | `vllm/agg-h200-mtp/deploy.yaml` | vLLM | agg | H200 | Single worker | MTP | 7 | 3.687 | 12 | 3541 | 3411 | 130 | 250.66 | 1478.67 | 123.22 |
| NVFP4 | `vllm/disagg-h100-dflash/deploy.yaml` | vLLM | disagg | H100 | 1P1D | DFlash | 3 | 2.73 | 12 | 3541 | 3404 | 137 | 542.71 | 1117.29 | 186.21 |
| NVFP4 | `vllm/disagg-h100-dspark/deploy.yaml` | vLLM | disagg | H100 | 1P1D | DSpark | 1 | 1.83 | 24 | 3541 | 3411 | 130 | 2028.23 | 1445.29 | 120.44 |
| NVFP4 | `vllm/disagg-h200-dflash/deploy.yaml` | vLLM | disagg | H200 | 1P1D | DFlash | 3 | 2.73 | 12 | 3541 | 3401 | 140 | 408.30 | 1277.86 | 212.98 |
| NVFP4 | `vllm/disagg-h200-dspark/deploy.yaml` | vLLM | disagg | H200 | 1P1D | DSpark | 1 | 1.83 | 24 | 3541 | 3411 | 130 | 834.80 | 1656.90 | 138.08 |
| NVFP4 | `trtllm/agg-h100-mtp/deploy.yaml` | TensorRT-LLM | agg | H100 | Single worker | MTP | 7 | 3.687 | 12 | 500 | 499 | 1 | 1757.00 | 264.87 | 22.07 |
| NVFP4 | `trtllm/agg-h200-mtp/deploy.yaml` | TensorRT-LLM | agg | H200 | Single worker | MTP | 7 | 3.687 | 12 | 3541 | 3527 | 14 | 1692.98 | 250.05 | 20.84 |

### B200 and GB200

The following table contains BF16 rows for B200 and GB200 recipes.

| Precision | Recipe | FW | Mode | GPU | Routing | Spec method | Spec tok | Synthetic AL | Concurrency | Requests | Valid requests | Errors | TTFT p50 (ms) | Output tok/s/GPU | Tok/s/user |
|----------|--------|----|------|-----|---------|-------------|----------|--------------|-------------|----------|----------------|--------|---------------|------------------|------------|
| BF16 | `vllm/agg-b200-dspark-bf16/deploy.yaml` | vLLM | agg | B200 | Single worker | DSpark | 7 | 3.69 | 50 | 3541 | 3410 | 131 | 221.49 | 4005.48 | 80.11 |
| BF16 | `vllm/agg-b200-dspark-kv-router-bf16/deploy.yaml` | vLLM | agg | B200 | KV router | DSpark | 7 | 3.69 | 192 | 3541 | 3410 | 131 | 254.26 | 4162.09 | 86.71 |
| BF16 | `vllm/agg-b200-mtp-bf16/deploy.yaml` | vLLM | agg | B200 | Single worker | MTP | 3 | 2.874 | 18 | 3541 | 3410 | 131 | 165.43 | 2454.72 | 136.37 |
| BF16 | `vllm/disagg-b200-dspark-bf16/deploy.yaml` | vLLM | disagg | B200 | 1P1D | DSpark | 1 | 1.83 | 80 | 3541 | 3410 | 131 | 1059.12 | 3711.37 | 92.78 |
| BF16 | `vllm/agg-gb200-dspark-bf16/deploy.yaml` | vLLM | agg | GB200 | Single worker | DSpark | 7 | 3.69 | 58 | 3541 | 3410 | 131 | 307.73 | 4327.90 | 74.62 |
| BF16 | `vllm/agg-gb200-mtp-bf16/deploy.yaml` | vLLM | agg | GB200 | Single worker | MTP | 3 | 2.874 | 18 | 3541 | 3410 | 131 | 228.77 | 2289.75 | 127.21 |
| BF16 | `vllm/disagg-gb200-dflash-bf16/deploy.yaml` | vLLM | disagg | GB200 | 1P1D | DFlash | 7 | 3.41 | 24 | 3541 | 3410 | 131 | 10641.10 | 1148.33 | 95.69 |
| BF16 | `vllm/disagg-gb200-dspark-bf16/deploy.yaml` | vLLM | disagg | GB200 | 1P1D | DSpark | 1 | 1.83 | 8 | 3541 | 3410 | 131 | 569.70 | 802.30 | 200.58 |
| BF16 | `trtllm/agg-b200-bf16/deploy.yaml` | TensorRT-LLM | agg | B200 | Single worker | None | 0 | 0.0 | 18 | 3541 | 3411 | 130 | 219.18 | 1869.54 | 103.86 |
| BF16 | `trtllm/agg-b200-mtp-bf16/deploy.yaml` | TensorRT-LLM | agg | B200 | Single worker | MTP | 3 | 2.874 | 18 | 3541 | 3411 | 130 | 244.95 | 3295.50 | 183.08 |
| BF16 | `trtllm/agg-gb200-bf16/deploy.yaml` | TensorRT-LLM | agg | GB200 | Single worker | None | 0 | 0.0 | 18 | 3541 | 3411 | 130 | 216.77 | 1985.84 | 110.32 |
| BF16 | `trtllm/agg-gb200-mtp-bf16/deploy.yaml` | TensorRT-LLM | agg | GB200 | Single worker | MTP | 3 | 2.874 | 18 | 3541 | 3411 | 130 | 231.34 | 3556.40 | 197.58 |

The `vllm/disagg-b200-dspark-bf16` row was measured on the
`1.5.0-nemotron-3.5-lightning-dev.1` image with FlashInfer for the main
attention layers, before the recipe set `--attention-backend FLASH_ATTN`. It
has not been measured with `FLASH_ATTN`.
