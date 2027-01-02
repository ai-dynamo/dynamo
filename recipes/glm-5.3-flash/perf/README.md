<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

## GLM-5.3-Flash benchmark

[perf.yaml](perf.yaml) contains an AIPerf ConfigMap and a CPU-only Kubernetes
Job for text trace replay against SGLang and vLLM. It follows the
[Kimi-K3 benchmark](../../kimi-k3/perf/perf.yaml) configuration format and shares
the agentic trace used by [GLM-5.2](../../glm-5.2/perf/README.md).

The default target is GB200 disaggregated serving: two TP4/EP4 prefill workers
and one TP4 decode worker, using 12 GPUs. The Job waits for model
registration, runs `CONCURRENCY` warmup requests at that concurrency, then replays
the trace at the same concurrency (default `64`). Results are saved on the
`shared-model-cache` PVC. This workload measures text serving, including prefix
reuse; it does not send images or video. Benchmark warmup is routed normally and
does not guarantee that every worker receives a warmup request.

## GB300 vLLM

Deploy the [GB300 worker and frontend](../README.md#gb300-vllm-aggregated) and run the smoke test.
The [GB300 overlay](../vllm/agg-gb300-agentic/perf/kustomization.yaml) reuses the AIPerf
configuration in `perf.yaml` and selects the FP8 model, its pinned tokenizer revision,
the GB300 frontend and a dedicated output directory.

The text replay uses vLLM `0.35.0` and Dynamo `1.8.0` with FP8 KV cache and three-token MTP. AIPerf 0.13.0 streams chat requests with server token counts and `ignore_eos=true`. The benchmark warms up with 56 requests and then runs at concurrency 56. Concurrency 56 matches the GB200 SGLang reference workload.

The agentic trace contains 3,541 records. The GLM input limit of 500,000 tokens excludes 48 records before replay. The 12,000-token output cap shortens 37 of the 3,493 retained requests. The error count covers only measured requests.

The targets are TTFT p50 below 5,000 ms and AIPerf Gen TPS/user p50 of at least 50 tok/s. System throughput per GPU is aggregate output tok/s divided by four.

| GPU | Worker | Concurrency | Valid | Errors | User output tok/s p50 | System output tok/s/GPU | TTFT p50 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GB300 | 1 × TP4 | 56 | 3490 | 3 | 74.06 | 889.65 | 139.41 |

**Both p50 targets passed** across 3,490 valid requests. Aggregate output reached 3,558.58 tok/s. AIPerf rejected three empty responses. In each case, the frontend returned HTTP 200 and suppressed an unfinished tool call when generation reached the output limit.

AIPerf recorded 8,195,108 server completion tokens in 2,302.90 seconds. Use `total_usage_completion_tokens` for the server count and `output_token_throughput` for the aggregate rate. The separate `output_token_count` metric covered 3,488 requests.

Use a dedicated namespace per deployment. The model weights live in the worker Pod.
For the tokenizer, trace and results, reuse a writable `shared-model-cache` PVC or
create the [12 GiB claim](gb300-cache.yaml) below. The example uses the default
StorageClass. For local storage, use a class with `WaitForFirstConsumer` and ensure
an existing claim is accessible on the frontend node. The helper and the
CPU-only Job run on the frontend node so they can share a ReadWriteOnce volume.
Both tolerate the GPU and ARM64 `NoSchedule` taints. Reserve another 8 CPU cores and 32 GiB of memory for the Job. Run from the
repository root with the same Kubernetes context and `NAMESPACE` as the deployment.

```bash
PERF=recipes/glm-5.3-flash/vllm/agg-gb300-agentic/perf
TRACE=64k_400_90kv_agent_new_noschedule_short_15perc.jsonl
CLAIM=$(kubectl -n "$NAMESPACE" get pvc shared-model-cache --ignore-not-found -o name) &&
  if [ -z "$CLAIM" ]; then
    kubectl -n "$NAMESPACE" create -f recipes/glm-5.3-flash/perf/gb300-cache.yaml
  fi
git lfs pull --include="recipes/kimi-k2.6/perf/traces/$TRACE"
kubectl apply -n "$NAMESPACE" -f "$PERF/helper.yaml"
kubectl wait -n "$NAMESPACE" --for=condition=Ready pod/glm53-perf-helper --timeout=300s
kubectl exec -n "$NAMESPACE" glm53-perf-helper -- mkdir -p /model-cache/traces
kubectl cp -n "$NAMESPACE" "recipes/kimi-k2.6/perf/traces/$TRACE" "glm53-perf-helper:/model-cache/traces/$TRACE"
kubectl exec -n "$NAMESPACE" glm53-perf-helper -- sha256sum "/model-cache/traces/$TRACE"
```

Check the SHA-256 against [Trace and load settings](#trace-and-load-settings).
Submit the GB300 overlay once in place of the base Job.

```bash
kubectl create -n "$NAMESPACE" -k recipes/glm-5.3-flash/vllm/agg-gb300-agentic/perf
kubectl wait -n "$NAMESPACE" --for=create pod -l job-name=glm53-flash-bench --timeout=5m
kubectl wait -n "$NAMESPACE" --for=condition=Ready pod -l job-name=glm53-flash-bench --timeout=15m
kubectl logs -n "$NAMESPACE" -f job/glm53-flash-bench
kubectl wait -n "$NAMESPACE" --for=condition=Complete job/glm53-flash-bench --timeout=6h
```

Each benchmark Pod writes to a directory named with its UID. Copy the results
before cleanup. The commands leave the PVC intact. For another run, reset
the worker and frontend caches and repeat the GB300 steps in this section.

```bash
POD_UID=$(kubectl -n "$NAMESPACE" get pod -l job-name=glm53-flash-bench -o jsonpath='{.items[0].metadata.uid}')
RESULT_DIR=$(mktemp -d "./gb300-vllm-c56.XXXXXXXX")
kubectl cp -n "$NAMESPACE" "glm53-perf-helper:/model-cache/aiperf-artifacts/gb300-c56-$POD_UID" "$RESULT_DIR"
ls "$RESULT_DIR/profile_export_aiperf.json"
```

After verifying the exported report, remove the Job, Service, ConfigMap and helper.

```bash
kubectl delete -n "$NAMESPACE" -k "$PERF"
kubectl delete -n "$NAMESPACE" -f "$PERF/helper.yaml"
```

## Select a target

Update `INFERENCE_URL` and the DGD name in the Job's frontend pod-affinity selector:

| SGLang target | GPUs | DGD name | `INFERENCE_URL` |
| --- | --- | --- | --- |
| GB200 disaggregated (default) | 12 (2P1D) | `glm53-flash-sglang-disagg-gb200` | `http://glm53-flash-sglang-disagg-gb200-frontend:8000/v1/chat/completions` |
| GB200 aggregated | 4 | `glm53-flash-sglang-agg-gb200` | `http://glm53-flash-sglang-agg-gb200-frontend:8000/v1/chat/completions` |
| B200 aggregated | 4 | `glm53-flash-sglang-agg-b200` | `http://glm53-flash-sglang-agg-b200-frontend:8000/v1/chat/completions` |

All three use `RadixArk/GLM-5.3-Flash-NVFP4`. Both the served checkpoint and
benchmark tokenizer are pinned to revision
`f46cf340d35a22d0d83d0c1dac8957cf2b1bcd35`. The deployment workers and
[SGLang model-download Job](../sglang/model-cache/model-download.yaml) set
`--revision`; AIPerf sets `benchmark.tokenizer.revision` through
`TOKENIZER_REVISION`. AIPerf sends the served model name to the endpoint;
the deployment controls which checkpoint is loaded.
The benchmark uses AIPerf 0.13.0, bootstraps pip with the bundled `ensurepip`,
and installs Transformers 5.19.0 with Tokenizers 0.23.2 to read this checkpoint's `TokenizersBackend` tokenizer.
Package installation requires network access. Model assets must already be on
the shared cache as described in the [SGLang deployment guide](../README.md#sglang).

The benchmark pod requests no GPUs and is co-located with the selected frontend.
It tolerates the GB200 frontend's `kubernetes.io/arch=arm64:NoSchedule` taint and
GPU `NoSchedule` taints for either target. Adjust tolerations for additional
cluster-specific taints.

The deployment bases use real speculative verification by default. The perf Job
does not enable synthetic acceptance or change serving flags. Record any optional
synthetic-acceptance component separately when comparing results.

For B200 or GB200 synthetic measurements, first follow the
[synthetic deployment procedure](../README.md#synthetic-acceptance) and wait for
the replacement workers to become ready. It sets acceptance length `2.5657`,
method `match-expected`, and token mode `real-draft-token`.

Before creating the Job, set its `CONCURRENCY` environment variable in
[perf.yaml](perf.yaml) for the corresponding published synthetic result:

| Target | `CONCURRENCY` |
| --- | ---: |
| B200 aggregated | `56` |
| GB200 aggregated | `56` |
| GB200 disaggregated (2P1D) | `128` |

The default `64` does not match those rows. Change `INFERENCE_URL` and the
frontend pod-affinity selector as described above for the selected target.

## Trace and load settings

The [trace symlink](traces/64k_400_90kv_agent_new_noschedule_short_15perc.jsonl)
references the shared 64K-input / 400-output / 90%-KV-reuse agentic profile's
15% subset. These are workload profile names, not fixed lengths: individual
requests have different input and output lengths. The source has 3,541 records
and SHA-256 `f20d3f2bc83dd1306cda659fbe34e7c4d85ca5497626c98bc0b1c4d2211379d0`.

- `CONCURRENCY`: warmup request count and concurrency for both phases; default `64`.
- `MAX_ISL`: input-length limit for trace synthesis; default `500000`.
- `CAP_OSL`: output-length cap; default `12000`.
- `TRACE_FILE`: staged trace path on the shared PVC.
- `ARTIFACT_DIR`: output directory; default `/model-cache/aiperf-artifacts`. Set a unique directory for each run.

The request count is computed from records within `MAX_ISL` (3,493 with the
default limit). The trace has no
timestamps, so replay uses concurrency-based timing. Keep the input and output
limits within the target deployment's configured context length.

## Run

Run commands from the repository root. Set your context and namespace, and deploy
the target from the [SGLang guide](../README.md#sglang) first:

```bash
export CONTEXT=your-context
export NAMESPACE=your-namespace
export DGD=glm53-flash-sglang-disagg-gb200
kubectl --context "$CONTEXT" -n "$NAMESPACE" wait --for=condition=Ready pod \
  -l "nvidia.com/dynamo-graph-deployment-name=$DGD" --timeout=7200s
```

Stage the Git LFS trace through a helper pod mounting `shared-model-cache`:

```bash
git lfs pull --include='recipes/kimi-k2.6/perf/traces/64k_400_90kv_agent_new_noschedule_short_15perc.jsonl'
kubectl --context "$CONTEXT" -n "$NAMESPACE" run glm53-perf-helper \
  --image=busybox:1.36 --restart=Never \
  --overrides='{"spec":{"containers":[{"name":"helper","image":"busybox:1.36","command":["sleep","10800"],"volumeMounts":[{"name":"cache","mountPath":"/model-cache"}]}],"volumes":[{"name":"cache","persistentVolumeClaim":{"claimName":"shared-model-cache"}}]}}' \
  --command -- sleep 10800
kubectl --context "$CONTEXT" -n "$NAMESPACE" wait --for=condition=Ready \
  pod/glm53-perf-helper --timeout=300s
kubectl --context "$CONTEXT" -n "$NAMESPACE" exec glm53-perf-helper -- \
  mkdir -p /model-cache/traces
kubectl --context "$CONTEXT" -n "$NAMESPACE" cp \
  recipes/kimi-k2.6/perf/traces/64k_400_90kv_agent_new_noschedule_short_15perc.jsonl \
  glm53-perf-helper:/model-cache/traces/64k_400_90kv_agent_new_noschedule_short_15perc.jsonl

kubectl --context "$CONTEXT" -n "$NAMESPACE" apply -f recipes/glm-5.3-flash/perf/perf.yaml
kubectl --context "$CONTEXT" -n "$NAMESPACE" logs -f job/glm53-flash-bench
kubectl --context "$CONTEXT" -n "$NAMESPACE" wait --for=condition=Complete \
  job/glm53-flash-bench --timeout=10800s
```

The helper also needs any tolerations required by the storage's eligible nodes.
The Job has no automatic retries, so a failed run is not silently replayed
against warmed caches. Inspect its logs if the completion wait times out.

## Results and repeat runs

Results are written under `ARTIFACT_DIR` on the shared PVC. With the default
`/model-cache/aiperf-artifacts`:

```bash
kubectl --context "$CONTEXT" -n "$NAMESPACE" cp \
  glm53-perf-helper:/model-cache/aiperf-artifacts ./glm53-perf-results
kubectl --context "$CONTEXT" -n "$NAMESPACE" delete job glm53-flash-bench
kubectl --context "$CONTEXT" -n "$NAMESPACE" delete configmap glm53-flash-aiperf-config
kubectl --context "$CONTEXT" -n "$NAMESPACE" delete pod glm53-perf-helper
```

For a concurrency sweep, change `CONCURRENCY`, set a unique `ARTIFACT_DIR`, and
recreate the Job for each point.
Reset worker KV caches and frontend/router state between independent runs, and
wait for all replacement workers to be ready before submitting the next Job.
Keep the warmup policy, trace, tokenizer revision, synthesis limits, and speculative
verification mode identical across comparisons. Preserve the deployed manifest
alongside the AIPerf artifacts so GPU counts and runtime settings are recorded.
