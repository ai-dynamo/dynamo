---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Verify and Monitor Model Express
subtitle: Confirm which path delivered the model to each Dynamo component, and watch the server and loader metrics
---

Model Express falls back quietly: when the server cannot be reached or a peer transfer fails, the component still starts, just more slowly. Check the logs after a change to confirm that the path you set up is the one in use, then scrape the server's metrics to catch regressions.

## Check the Server

The server answers gRPC on port `8001`; health checks over HTTP do not work there. Use the CLI that ships in the server image:

```bash
kubectl exec -n ${NAMESPACE} deploy/modelexpress -- ./modelexpress-cli health
```

`Status: ok` means the server is up and reached its metadata backend; it does not start without one. With the Kubernetes backend, list what it has recorded:

```bash
kubectl get modelcacheentries -n ${NAMESPACE}
kubectl get modelmetadatas -n ${NAMESPACE}
```

`ModelCacheEntry` resources are models the server has downloaded or is downloading. `ModelMetadata` resources are workers published as peer-to-peer sources.

## Check Model-File Fetches

Every Dynamo component logs how it got the model. Search the frontend and worker logs:

```bash
kubectl logs -n ${NAMESPACE} <pod> -c main | grep -E "ModelExpress|Server download|Found cached model|direct download"
```

| Log line | Meaning |
|---|---|
| `Found cached model '<model>' at <path>, skipping download` | The model was already in the component's cache from an earlier direct hub download. No server request. Models the server delivered do not match this check; the component asks the server again, and the server answers from its cache |
| `Successfully connected to ModelExpress server` then `Server download succeeded for model: <model>` | The server delivered the model |
| `Cannot connect to ModelExpress server: ... Using direct download.` | No server reachable at `MODEL_EXPRESS_URL` (or `localhost:8001` when it is unset). The component downloaded from the hub |
| `Server download failed for model '<model>': ... Falling back to direct download.` | The server could not download the model. Check the server log |
| `Failed to resolve local model path after server download ... Falling back to direct download.` | The server downloaded the model, but the component could not find it at `$HOME/.model-express/cache`. See [Troubleshoot Model Express](troubleshoot-model-express.mdx#model-files) |

## Check Weight Loading

Workers started with the Model Express load format log the loader's decision:

```bash
kubectl logs -n ${NAMESPACE} <worker-pod> -c main | grep -E "Eligible loaders|Trying strategy|failed, trying next|Transfer complete"
```

```text
Eligible loaders: ['rdma', 'instant_tensor', 'default']
[Worker 0] Trying strategy: rdma
Transfer complete: ...
```

- `Eligible loaders` lists the strategies this worker can use. A strategy missing here is not configured; see the eligibility table in [How Model Express Works](how-model-express-works.md#weight-loading).
- `Trying strategy` shows each attempt in order, and `Strategy <name> failed, trying next` shows a fallback with its reason.
- `Transfer complete` means the weights came from a peer over NIXL.

The first replica of a model always falls through RDMA, because there is no source yet. Only later replicas should show `Transfer complete`.

With `MX_ARTIFACT_TRANSFER=1`, a vLLM worker that used a transferred compile cache logs `vLLM selected torch.compile cache directory <path>, which ModelExpress installed`. A warning naming a different directory means vLLM recompiled anyway.

For more detail, set `MODEL_EXPRESS_LOG_LEVEL=DEBUG` on the worker.

## Monitor the Server

The server serves Prometheus metrics on port `9401` at `/metrics`, on by default. On clusters that run the Prometheus Operator, the chart's default scrape annotations are ignored; enable its PodMonitor instead, with the label your Prometheus selects:

```bash
helm upgrade modelexpress ./modelexpress/helm -n ${NAMESPACE} --reuse-values \
  --set metrics.podAnnotations=false \
  --set metrics.podMonitor.enabled=true \
  --set metrics.podMonitor.additionalLabels.release=kube-prometheus-stack
```

Metrics to watch:

| Metric | Use |
|---|---|
| `mx_grpc_requests_total{method,outcome}` | Request rate and errors per RPC |
| `mx_download_seconds{outcome}` | How long hub downloads take, and how many fail |
| `mx_download_claims_total{result}` | Download claims; `result="takeover"` means a downloader died and the model is being downloaded again |
| `mx_registry_entries{status}` | Models by download status; `status="downloading"` that never drops is a stuck download |
| `mx_backend_ops_total{store,op,result}` | Metadata backend operations and failures |
| `mx_cache_evictions_total{reason}` | Models evicted from the server cache |

The chart can also install alert rules (`metrics.rules.enabled=true`) and a Grafana dashboard (`metrics.dashboard.enabled=true`).

## Monitor the Loader

Loader metrics are off by default. To turn them on in a worker, add:

```yaml
          env:
          - name: MX_METRICS_ENABLED
            value: "1"
          - name: MX_METRICS_PORT
            value: "9402"
          - name: PROMETHEUS_MULTIPROC_DIR
            value: /tmp/mx-metrics
          ports:
          - name: mx-metrics
            containerPort: 9402
```

Use a port that the worker's own metrics do not use. `mx_load_seconds{outcome}` gives the load time per worker, and `mx_p2p_source_attempts_total{result}` and `mx_nixl_receive_total{result}` show how peer transfers end.

## Related Topics

- [Troubleshoot Model Express](troubleshoot-model-express.mdx)
- [Model Express metrics](https://github.com/ai-dynamo/modelexpress/blob/v0.7.0/docs/METRICS.md): every metric family, alert runbook, and dashboard
