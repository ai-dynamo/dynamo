---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Troubleshoot Model Express
subtitle: Fix repeated downloads, skipped peer-to-peer transfer, and server startup failures in a Dynamo deployment
---

Model Express problems rarely stop a deployment: a component that cannot use the server downloads the model itself, and a worker whose peer transfer fails loads from storage. The symptom is usually slow startup or hub rate limits. Start from the log lines in [Verify and Monitor Model Express](verify-and-monitor-model-express.mdx), then find the matching entry below.

## Model Files

<AccordionGroup>
<Accordion title="Components log 'Cannot connect to ModelExpress server' and download from the hub">

The component has no reachable server address.

1. Check the pod's address: `kubectl exec -n <ns> <pod> -c main -- printenv MODEL_EXPRESS_URL`. If it is empty, set it in the DGD's `spec.env` or the platform chart's `dynamo-operator.modelExpressURL`. The operator adds the platform value only to pods it creates, so restart existing pods.
2. Check that the address resolves from the pod's namespace. A server in another namespace needs its full name, `http://<service>.<namespace>.svc.cluster.local:8001`.
3. Check the server: `kubectl exec -n <ns> deploy/modelexpress -- ./modelexpress-cli health`.

Without any server, this warning is expected: Dynamo tries `localhost:8001` and downloads directly.

</Accordion>
<Accordion title="The model downloads again after the server download">

The log shows `Server download succeeded`, then `Failed to resolve local model path after server download ... Falling back to direct download.` The Model Express client in Dynamo looks for the server's snapshot under `$HOME/.model-express/cache` (`/home/dynamo/.model-express/cache` in the Dynamo images), but the shared volume is mounted somewhere else. The direct download then reuses files already in `HF_HUB_CACHE` but still calls the hub, and fails if the hub is unreachable.

Mount the server's volume at `/home/dynamo/.model-express/cache` and set `HF_HUB_CACHE` to the same path, as in [Deploy Model Express](deploy-model-express-kubernetes.mdx#point-dynamo-at-the-server).

</Accordion>
<Accordion title="Every restart streams the whole model from the server again">

With `MODEL_EXPRESS_NO_SHARED_STORAGE=1`, Dynamo streams files into `$HOME/.model-express/cache`, but its cache check reads `HF_HUB_CACHE`. When the two differ, the check never finds the streamed copy. Set `HF_HUB_CACHE` to `$HOME/.model-express/cache`, and mount a volume there if the copy should survive a container restart. Tracked in [#19224](https://github.com/ai-dynamo/dynamo/issues/19224).

</Accordion>
<Accordion title="Pods get HTTP 429 from Hugging Face when many replicas start">

Each replica that downloads on its own makes dozens of hub API calls, and anonymous requests from one egress IP share a small rate limit. A direct download has no retry with backoff, so a 429 on any file can stop the worker. Tracked in [#14315](https://github.com/ai-dynamo/dynamo/issues/14315).

- Set `HF_TOKEN` on every component and on the server.
- Run a Model Express server so the model is downloaded once.
- Without shared storage, also set `HF_HUB_OFFLINE=1` on the Dynamo pods. Streaming from the server alone still leaves the engines calling the hub on every replica. With it set, a server outage stops pods from starting instead of falling back. Tracked in [#16950](https://github.com/ai-dynamo/dynamo/issues/16950).

</Accordion>
<Accordion title="Pods fail to start with HF_HUB_OFFLINE=1">

Offline mode forbids the direct-download fallback, so a pod starts only if its model is already cached or the server delivers it. Check the server first. If the server works, check that the pod's `HF_HUB_CACHE` is the path the files are delivered to.

</Accordion>
<Accordion title="The server log shows a failed download">

Components log `Server download failed for model '<model>'` and fall back. Check the server's log:

- Gated Hugging Face models need `HF_TOKEN` on the server, through the chart's `extraEnv`.
- NGC models need `NGC_API_KEY` on the server.
- A full volume: by default the server evicts only models unused for 7 days. Size the volume for every model you serve.

</Accordion>
</AccordionGroup>

## Server

<AccordionGroup>
<Accordion title="The server pod crashes at startup">

Check the log with `kubectl logs -n <ns> deploy/modelexpress`.

- `MX_METADATA_BACKEND` is missing. It is required; set `env.MX_METADATA_BACKEND` to `kubernetes` or `redis` in the chart values.
- With `redis`: `REDIS_URL` is missing or the Redis Service is unreachable. The chart does not deploy Redis.
- With `kubernetes`: the CRDs are missing or outdated, or the server lacks permissions. Apply `helm/crds/modelexpress-crds.yaml` from the chart version you install, and set `serviceAccount.rbac.enabled=true`.
- The pod restarts with no error: a probe points at the wrong port. Change `service.port`, not the probes; they follow it.

</Accordion>
<Accordion title="Prometheus does not scrape the server">

On clusters with the Prometheus Operator, the chart's default `prometheus.io` annotations are ignored. Enable `metrics.podMonitor.enabled` and set `metrics.podMonitor.additionalLabels` to the label your Prometheus selects, usually `release: <prometheus-release>`. Scrape port `9401`, not the gRPC port.

</Accordion>
</AccordionGroup>

## Weight Loading

<AccordionGroup>
<Accordion title="'rdma' is missing from Eligible loaders">

The worker cannot use peer-to-peer transfer. Look just above the `Eligible loaders` line:

- `No MX server configured, skipping RDMA`: set `MODEL_EXPRESS_URL` on the worker.
- `does not support RDMA P2P, skipping`: the accelerator backend has no RDMA support.
- No message: NIXL is not importable in the worker image. Use the Dynamo vLLM or SGLang runtime image.

If the log has no `Eligible loaders` line at all, the worker is not using the Model Express load format. Check its arguments against [Load Weights with Model Express](load-weights-with-model-express.mdx).

</Accordion>
<Accordion title="New replicas fall through RDMA and load from storage">

The first replica always does this. For later replicas:

1. Check that a source exists: `kubectl get modelmetadatas -n <server-namespace>`. With no entry, the first replica has not published; check its log for `Source published successfully` and check `MX_ARTIFACT_READY_URL`. With that variable set, the first replica publishes only after its health endpoint reports ready, so a replica that starts loading before then logs `No RDMA source available` and loads from storage.
2. Compare the source and target. A source matches only with the same model, revision, and parallelism layout, and a compatible dtype, quantization, and accelerator. A replica with a different tensor-parallel size never matches.
3. Check the network. Pods need the RDMA device resource and the `IPC_LOCK` capability. On nodes with several NICs, set `MX_RDMA_NIC_PIN=auto`, or pin `UCX_NET_DEVICES`. Set `NIXL_LOG_LEVEL=INFO` and `UCX_LOG_LEVEL=INFO` for transport detail.
4. A transfer that stalls ends after `MX_TRANSFER_TIMEOUT` (300 seconds for RDMA by default), then the loader falls through.

</Accordion>
<Accordion title="'NIXL registration failed' with 'Address already in use'">

```text
Socket Bind failed while setting up listener for MD: Address already in use [98]
NIXL registration failed, worker will continue without P2P serving: Failed to bind metadata listener socket
Strategy rdma failed, trying next: NIXL registration failed, cannot receive weights over RDMA
```

Two workers in one network namespace, such as two worker processes in one container, both try to listen on the NIXL metadata port, `MX_METADATA_PORT` (default `5555`). Give each worker its own port. Workers in separate pods do not conflict.

</Accordion>
<Accordion title="'Strategy instant_tensor failed' with 'io_uring_register_buffers failed: Cannot allocate memory'">

InstantTensor could not lock its I/O buffers, and the loader moved on to the next strategy, so the worker still loads. The container's locked-memory limit (`ulimit -l`) is too small for it; in the run behind this entry it was 8 MB. Raise the limit for the worker, or set `MX_INSTANT_TENSOR=0` to skip the strategy and the warning.

</Accordion>
<Accordion title="A source stops serving new replicas after one transfer">

Known issue on UCX and InfiniBand: after a replica that read from a source is torn down, the source can stall new readers until they time out and fall back, while it keeps serving inference and stays marked ready. Restart the source worker pod to restore P2P, and lower `MX_TRANSFER_TIMEOUT` to shorten each stall. The cause is in NIXL's connection state, not in Dynamo.

</Accordion>
<Accordion title="A new replica copies weights from a worker that is still warming up">

Without `MX_ARTIFACT_READY_URL`, a worker publishes itself as a source as soon as its weights load. Set `MX_ARTIFACT_READY_URL=http://127.0.0.1:9090/health` on every worker so sources wait for the Dynamo health endpoint.

</Accordion>
<Accordion title="Weights transfer, but compilation caches are rebuilt">

Check that the worker sets `MX_ARTIFACT_TRANSFER=1`, `MX_P2P_METADATA` is not `0`, the server uses a Redis or Kubernetes backend, and the cache directories are writable. In disaggregated deployments, give prefill and decode workers different `MX_ARTIFACT_COMPILE_CONFIG_DIGEST` values. vLLM logs `vLLM selected torch.compile cache directory <path>, which ModelExpress installed` when it uses a transferred cache.

</Accordion>
<Accordion title="An SGLang worker ignores MX_MODEL_URI">

Passing an `s3://`, `gs://`, or `az://` URI as `--model-path` selects SGLang's own loader and bypasses Model Express. Keep the model name in `--model-path` and the URI in `MX_MODEL_URI`.

</Accordion>
<Accordion title="A target crashes when its source uses vLLM sleep mode">

In Model Express 0.7.0, a P2P source put to sleep stays marked ready, and a target that reads from it can crash the source. Do not use vLLM sleep mode on workers that serve as P2P sources. Tracked in [ai-dynamo/modelexpress#1042](https://github.com/ai-dynamo/modelexpress/issues/1042).

</Accordion>
</AccordionGroup>

## Get More Detail

- Set `MODEL_EXPRESS_LOG_LEVEL=DEBUG` on the worker for every loader decision.
- Search [Model Express issues](https://github.com/ai-dynamo/modelexpress/issues) for loader and transport problems, and [Dynamo issues](https://github.com/ai-dynamo/dynamo/issues) for download and operator problems.
- The Model Express [troubleshooting guide](https://github.com/ai-dynamo/modelexpress/blob/v0.7.0/docs/TROUBLESHOOTING.md) covers the library on its own.
