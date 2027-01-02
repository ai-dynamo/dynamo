<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# DeepSeek-V4.1-Flash vLLM benchmark

Use the [AIPerf 0.10.0 Job](perf.yaml) to replay the agentic trace against a
running deployment. Results are saved to the `shared-model-cache` volume.

## Select a Target

Set `ENDPOINT` and `CONCURRENCY` in [`perf.yaml`](perf.yaml):

| Target | `ENDPOINT` | `CONCURRENCY` |
| --- | --- | ---: |
| B200 aggregated | `dsv41-flash-vllm-b200-agg-agentic-frontend:8000` | 168 |
| B200 disaggregated | `dsv41-flash-vllm-b200-disagg-agentic-frontend:8000` | 184 |
| GB200 aggregated | `dsv41-flash-vllm-gb200-agg-agentic-frontend:8000` | 168 |
| GB200 disaggregated | `dsv41-flash-vllm-gb200-disagg-agentic-frontend:8000` | 168 |
| GB300 aggregated | `dsv41-gb300-benchmark:8000` | 144 |
| H200 aggregated | `dsv41-flash-vllm-h200-agg-agentic-frontend:8000` | 56 |
| H200 disaggregated | `dsv41-flash-vllm-h200-disagg-agentic-frontend:8000` | 64 |

Run one target per namespace. The benchmark Job is scheduled on the same node
as the frontend.

### GB300 Aggregated Recipe

Use the [eight-GPU vLLM recipe](../vllm/agg-gb300-agentic/kustomization.yaml)
and stage the trace as described below. The benchmark headless Service
selects the recipe's frontend. Concurrency 144 is the measured operating
point that passed both targets. Run these commands from
`recipes/deepseek-v4.1-flash/perf`.

```bash
kubectl apply -n "${NAMESPACE}" -f gb300-aggregated-service.yaml
kubectl set env --local -f perf.yaml \
  ENDPOINT=dsv41-gb300-benchmark:8000 CONCURRENCY=144 -o yaml | \
  kubectl create -n "${NAMESPACE}" -f -
kubectl wait --for=condition=Complete job/dsv41-flash-vllm-bench -n "${NAMESPACE}" --timeout=24h
```

To reproduce the comparison, set `CONCURRENCY=168` for the first run. Save its
logs and artifacts after completion, delete the completed Job, and restart
both workers and the frontend. Wait for readiness and repeat the smoke test
before submitting at concurrency 144.

### GB300 Sidecar Recipes

The [vLLM](../vllm/disagg-gb300-agentic-sidecar/) and
[SGLang](../sglang/disagg-gb300-agentic-sidecar/) GB300 sidecar recipes
reproduce the InferenceX AgentX point at concurrency 6600. To compare
throughput with InferenceX, which fixes DSpark's acceptance length at 3.51
(5 draft tokens, thinking on), edit `kustomize/base/deploy.yaml` on both
workers:

- vLLM: use the commented `--speculative-config` line, with
  `"rejection_sample_method":"synthetic","synthetic_acceptance_length":3.51`,
  in place of the active one.
- SGLang: uncomment the `SGLANG_SIMULATE_ACC_LEN`,
  `SGLANG_SIMULATE_ACC_METHOD` and `SGLANG_SIMULATE_ACC_TOKEN_MODE` lines in
  the `main` container's environment.

Then deploy the rendered overlay, not the checked-in `deploy-*.yaml`, which
does not change with the base. For example, for the vLLM generic overlay:

```bash
kustomize build recipes/deepseek-v4.1-flash/vllm/disagg-gb300-agentic-sidecar/kustomize/overlays/generic | kubectl apply -n "${NAMESPACE}" -f -
```

For SGLang, build `recipes/deepseek-v4.1-flash/sglang/disagg-gb300-agentic-sidecar/kustomize/overlays/generic`,
or `overlays/aws-roce` on AWS.

Drafts are then accepted synthetically, so responses are not real text. Keep
the serving configuration for real traffic.

## Performance Targets

The benchmark targets are:

| Metric (p50) | Target |
| --- | --- |
| Output token throughput per user | >= 50 tok/s |
| Time to first token | < 5000 ms |

> [!NOTE]
> `total_output_tokens` counts the non-reasoning subset only. Add
> `total_reasoning_tokens` when calculating total output throughput.

## Dataset

The benchmark replays a
[Mooncake-format](https://github.com/kvcache-ai/Mooncake) trace through
the AIPerf 0.10.0 `mooncake_trace` dataset format with sequential sampling. Each JSONL line describes one request
with `input_length`, `output_length`, and `hash_ids`.

The [trace](traces/64k_400_90kv_agent_new_noschedule_short_15perc.jsonl)
contains 3,541 requests with approximately 64K input tokens, 400 output tokens,
and 90% KV reuse. The Job saves its resolved `client.yaml` and trace checksum
with the results.

## Workflow

```bash
export NAMESPACE=your-namespace
```

### 1. Deploy the DGD

See the [Dynamo recipe documentation](https://docs.nvidia.com/dynamo/dev/recipes/deepseek-v4-1-flash) for deployment instructions.

### 2. Stage the trace on the PVC

The Flash trace links to a shared Git LFS file under `deepseek-v4`. Pull that
file, then copy the resolved trace through a helper pod that mounts
`shared-model-cache`:

```bash
git lfs pull --include='recipes/deepseek-v4/perf/traces/64k_400_90kv_agent_new_noschedule_short_15perc.jsonl'

kubectl run pvc-helper -n ${NAMESPACE} \
  --image=busybox:1.36 --restart=Never \
  --overrides='{"spec":{"containers":[{"name":"helper","image":"busybox:1.36","command":["sleep","86400"],"volumeMounts":[{"name":"shared-model-cache","mountPath":"/shared-model-cache"}]}],"volumes":[{"name":"shared-model-cache","persistentVolumeClaim":{"claimName":"shared-model-cache"}}]}}' \
  --command -- sleep 86400

kubectl wait --for=condition=Ready pod/pvc-helper -n "${NAMESPACE}" --timeout=300s
TRACE_SOURCE="$(realpath "$(git rev-parse --show-toplevel)/recipes/deepseek-v4.1-flash/perf/traces/64k_400_90kv_agent_new_noschedule_short_15perc.jsonl")"
kubectl exec -n "${NAMESPACE}" pvc-helper -- mkdir -p /shared-model-cache/traces
kubectl cp "${TRACE_SOURCE}" \
  "${NAMESPACE}/pvc-helper:/shared-model-cache/traces/64k_400_90kv_agent_new_noschedule_short_15perc.jsonl"
```

Keep `pvc-helper` for fetching artifacts afterwards, or delete it once staging
is done. It sleeps for 24 h so it outlives the benchmark Job.

### 3. Run the benchmark

From `recipes/deepseek-v4.1-flash/perf`, run:

```bash
kubectl apply -f perf.yaml -n ${NAMESPACE}
kubectl logs -n ${NAMESPACE} -l job-name=dsv41-flash-vllm-bench -f
kubectl wait --for=condition=Complete job/dsv41-flash-vllm-bench -n ${NAMESPACE} --timeout=86400s
```

Results land under `/shared-model-cache/perf/<epoch>_<job-name>/trace_c<CONCURRENCY>/`.

To rerun, wait for the previous Job to finish and save its logs. Results remain
on the PVC. Delete the completed Job, update `perf.yaml`, then run the commands
above again. Do not delete an active benchmark.

```bash
kubectl delete job dsv41-flash-vllm-bench -n "${NAMESPACE}"
```

## Measured Results

Results for the agentic workload (64K input tokens, 400 output tokens), using
eight B200, GB200, GB300, or H200 GPUs. Output throughput includes reasoning tokens.

Each run completed 3,526 requests with 15 over-context errors (AIPerf 0.10.0).

| Workload | Recipe | Framework | SKU | Concurrency | System output tok/s/GPU | User output tok/s (P50) | TTFT P50 (ms) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| Agentic (64K input, 400 output) | Aggregated (2 × TP4) | vLLM | B200 | 168 | 990.57 | 54.69 | 178.66 |
| Agentic (64K input, 400 output) | Disaggregated (1 prefill, 1 decode; TP4 each) | vLLM | B200 | 184 | 1,087.71 | 82.12 | 135.12 |
| Agentic (64K input, 400 output) | Aggregated (2 × TP4) | vLLM | GB200 | 168 | 953.08 | 51.83 | 286.75 |
| Agentic (64K input, 400 output) | Disaggregated (1 prefill, 1 decode; TP4 each) | vLLM | GB200 | 168 | 1,154.87 | 80.85 | 169.02 |
| Agentic (64K input, 400 output) | Aggregated (2 × TP4) | vLLM | GB300 | 144 | 854.53 | 55.59 | 275.71 |
| Agentic (64K input, 400 output) | Aggregated (2 × TP4) | vLLM | GB300 | 168 | 852.34 | 46.83 | 332.53 |
| Agentic (64K input, 400 output) | Aggregated (2 × TP4) | vLLM | H200 | 56 | 315.45 | 50.63 | 153.68 |
| Agentic (64K input, 400 output) | Disaggregated (1 prefill, 1 decode; TP4 each) | vLLM | H200 | 64 | 359.41 | 50.63 | 177.59 |

**GB300 at concurrency 144 passed both p50 targets.** At concurrency 168, p50
TTFT met its target and p50 output throughput fell below 50 tok/s per user.

The GB300 runs used two ARM64 hosts with four GB300 GPUs per host, one vLLM
worker per host, and NVIDIA Dynamo 1.6.0. The vLLM runtime image was
`nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.6.0-deepseek-v4.1-flash-dev.2-post.1`
with digest `sha256:304e7f40c39b6f765a3f7dd2c7dc3793f5e4a9722fa2ddee1a5bb3006ee446d7`.
Both profiles used DSpark with three speculative tokens, probabilistic draft
sampling, block rejection sampling, and adaptive verification disabled.

The workers used an NFS-backed shared cache for the model snapshot at revision
`314113f8a7dadb388215396ba5fbee2c610a04d6` and the trace linked above
(SHA-256 `f20d3f2bc83dd1306cda659fbe34e7c4d85ca5497626c98bc0b1c4d2211379d0`).
AIPerf used a headless Service on port 8000 and ran on the frontend node.
Both workers and the frontend restarted before the 144-concurrency run.

### TTFT Distribution

Milliseconds across successful requests:

| Target | Mean | p50 | p75 | p90 | p95 | p99 | Max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B200 aggregated | 1,408.61 | 178.66 | 775.00 | 3,068.28 | 5,552.72 | 26,864.62 | 59,884.76 |
| B200 disaggregated | 18,597.21 | 135.12 | 2,002.87 | 90,076.83 | 126,866.47 | 168,049.68 | 256,824.39 |
| GB200 aggregated | 1,601.63 | 286.75 | 951.37 | 3,524.82 | 6,980.67 | 26,793.16 | 52,808.90 |
| GB200 disaggregated | 12,149.79 | 169.02 | 1,126.26 | 57,116.54 | 100,309.52 | 124,167.34 | 160,272.44 |
| GB300 aggregated (144) | 1,975.56 | 275.71 | 955.70 | 4,364.33 | 10,070.37 | 28,721.59 | 54,671.13 |
| GB300 aggregated (168) | 2,215.71 | 332.53 | 1,146.55 | 4,958.47 | 12,737.99 | 29,729.51 | 48,768.19 |
| H200 aggregated | 1,330.16 | 153.68 | 645.29 | 3,453.68 | 6,690.01 | 17,691.12 | 52,338.68 |
| H200 disaggregated | 7,957.03 | 177.59 | 514.62 | 35,043.23 | 54,419.43 | 82,772.24 | 118,023.32 |

### ITL Distribution

Milliseconds, calculated from each request's average interval between tokens.

| Target | Mean | p50 | p75 | p90 | p95 | p99 | Max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B200 aggregated | 25.06 | 18.28 | 25.07 | 41.42 | 76.17 | 120.94 | 218.89 |
| B200 disaggregated | 12.64 | 12.18 | 14.34 | 16.52 | 18.58 | 25.03 | 44.31 |
| GB200 aggregated | 26.40 | 19.29 | 27.22 | 48.76 | 83.17 | 110.46 | 321.77 |
| GB200 disaggregated | 13.19 | 12.37 | 14.61 | 17.75 | 21.14 | 30.59 | 81.71 |
| GB300 aggregated (144) | 26.08 | 17.99 | 26.04 | 42.14 | 81.49 | 156.00 | 421.34 |
| GB300 aggregated (168) | 31.07 | 21.35 | 32.43 | 56.80 | 94.81 | 157.48 | 531.30 |
| H200 aggregated | 24.53 | 19.75 | 25.72 | 36.48 | 55.89 | 110.11 | 198.98 |
| H200 disaggregated | 20.19 | 19.75 | 21.64 | 24.00 | 26.56 | 34.31 | 53.45 |

For GB200 at the selected concurrency, disaggregated serving delivers 21%
more output tok/s/GPU and 56% more p50 user tok/s. TTFT p90 rises from
3.52 s to 57.12 s.
