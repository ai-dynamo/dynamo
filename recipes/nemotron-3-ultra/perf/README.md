<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Nemotron-3-Ultra Benchmark Assets

The 13 profiles use the shared AIPerf Job in `perf.yaml` and the runner in
`runner.configmap.yaml`.

Before applying a Job, update its environment block for the selected deployment.

## GB300 aggregated replay

The 256K profile runs two TP4 workers on eight GPUs. After the smoke test, set `NAMESPACE`
and run the following commands from the repository root. The headless Service lets AIPerf
connect directly to the frontend pod. The runner sends two warmup bursts of 96 requests,
then replays all 3,541 agentic Moontrace requests at concurrency 96.

```bash
DGD_NAME=ultra-agg-gb300-256k-kv-router
BENCH_SERVICE=ultra-gb300-256k-bench
PERF_DIR=recipes/nemotron-3-ultra/perf
kubectl expose service "${DGD_NAME}-frontend" -n "${NAMESPACE}" \
  --name="${BENCH_SERVICE}" --cluster-ip=None --port=8000 --target-port=8000 \
  --labels=app.kubernetes.io/part-of=nemotron-3-ultra \
  --selector="nemotron-ultra.nvidia.com/role=frontend,nvidia.com/dynamo-graph-deployment-name=${DGD_NAME}"
kubectl apply -n "${NAMESPACE}" -f "${PERF_DIR}/runner.configmap.yaml"
kubectl set env --local -f "${PERF_DIR}/perf.yaml" -o yaml \
  DGD_NAME="${DGD_NAME}" ENDPOINT="${BENCH_SERVICE}:8000" \
  CONTEXT=256k CONCURRENCY=96 GPU_COUNT=8 WORKER_REPLICAS=2 | \
  kubectl create -n "${NAMESPACE}" -f -
kubectl wait -n "${NAMESPACE}" --for=condition=Ready pod \
  -l app.kubernetes.io/name=perf-nemotron-ultra --timeout=15m
kubectl logs -n "${NAMESPACE}" -f job/perf-nemotron-ultra
```

Save the run directory printed as `RESULT_DIR` before deleting the completed Job and
headless Service. Use `main/profile_export_aiperf.json` for the measurements.
Verify that
`request_count.avg` plus `error_request_count.avg` equals 3,541. Inspect errors in
`main/profile_export.jsonl` and retain all over-context requests. The SLA requires
`output_token_throughput_per_user.p50` of at least 50 and `time_to_first_token.p50` below
5,000 ms. Divide `output_token_throughput.avg` by eight for system output tok/s/GPU.

See the [Nemotron-3-Ultra Fern recipe](../../../docs/fern/pages/recipes/model-recipes/nemotron-3-ultra.mdx#benchmark)
for the benchmark procedure and the
[Expected Performance](../../../docs/fern/pages/recipes/model-recipes/nemotron-3-ultra.mdx#expected-performance)
section for published results.
