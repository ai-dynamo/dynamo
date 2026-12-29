---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Troubleshoot Worker Startup
subtitle: Fixes for engine workers that do not start, do not register, or never become ready
---

Start with the symptom. Run the checks in [Verify a Worker Registered](verify-a-worker.mdx) to find where startup stopped: the engine is still loading, the worker did not register, or the frontend does not see it. Problems specific to KV cache transfer are in [Troubleshoot NIXL Transfers](../nixl/troubleshoot-nixl.mdx), and routing problems in [Troubleshoot Routing](../router/troubleshoot-routing.mdx).

## Read the Right Log

An in-process worker logs the engine and Dynamo in one stream. A [sidecar](../../concepts/system-architecture/sidecar-backends.mdx) worker has two: the engine's own process and the sidecar. On Kubernetes, the engine is the `main` container and the sidecar is the `runtime` init container:

```bash
kubectl logs -n <namespace> <worker-pod> -c main
kubectl logs -n <namespace> <worker-pod> -c runtime
kubectl logs -n <namespace> <worker-pod> -c runtime --previous   # after a restart
```

## The Worker Does Not Register

<AccordionGroup>
<Accordion title="Sidecar logs: sidecar gRPC connection attempt failed; retrying">

```text
WARN dynamo_sidecar_common::transport: sidecar gRPC connection attempt failed; retrying peer="TensorRT-LLM" endpoint=http://127.0.0.1:30001 pool_slot=1 attempt=31 elapsed=30.049109874s remaining=1769.950890053s ...
```

The engine has not opened its gRPC port yet. This is normal while the engine loads the model; the sidecar logs it every 30 seconds and registers as soon as the engine answers. It keeps trying for the startup deadline, 1800 seconds by default. For a model that takes longer to load, raise it with `--grpc-startup-deadline-secs` or `DYN_SIDECAR_GRPC_STARTUP_DEADLINE_SECS` on the sidecar.

If the deadline passes, check the engine log for its own startup error, and check that the sidecar's `--grpc-endpoint` matches the engine's gRPC port.

</Accordion>
<Accordion title="TensorRT-LLM sidecar waits for its whole deadline, or rejects requests without max_tokens">

The TensorRT-LLM sidecar reads the served model name and the context length from the engine's `GetModelInfo` RPC. When the engine reports no context length, the sidecar polls for its whole startup deadline and then registers a worker that rejects every request that omits `max_tokens`. Set the same value on both sides: `--max_seq_len` on the engine and `--context-length` on the sidecar, as the [TensorRT-LLM manifests](https://github.com/ai-dynamo/dynamo/blob/main/lib/sidecar/trtllm/deploy/agg.yaml) do.

The sidecar registers the name the engine reports. Set `--served_model_name` on the engine to choose the name clients use; without it, TensorRT-LLM may report its model path. Engines without `GetModelInfo` are not supported.

</Accordion>
<Accordion title="Local launch script warns: dynamo-vllm-sidecar not found">

```text
WARNING: dynamo-vllm-sidecar not found; falling back to python3 -m dynamo.vllm.sidecar
```

The launch scripts prefer the native sidecar executable and fall back to the Python module from the `ai-dynamo` wheel. Both register the same way, so the warning is informational. To require a specific executable, set `DYNAMO_SIDECAR_BIN` to its absolute path; the script then fails instead of falling back.

</Accordion>
</AccordionGroup>

## The Pod Does Not Become Ready on Kubernetes

<AccordionGroup>
<Accordion title="Sidecar worker pod shows Init:CrashLoopBackOff or stays 1/2 Running">

In a sidecar pod, `1/2` means one of the two containers is not ready yet, and `Init:CrashLoopBackOff` means the `runtime` sidecar container keeps exiting. Read the `runtime` log with `--previous` to see why it exited.

A pod can also stay at `1/2` while the engine loads: the example manifests give the engine's startup probe up to 30 minutes (`failureThreshold: 180` at `periodSeconds: 10` for vLLM and SGLang, `360` at `5` for TensorRT-LLM). Watch the `main` log for model loading progress.

</Accordion>
<Accordion title="runtime container fails to start: executable file not found in $PATH">

```text
exec: "dynamo-sglang-sidecar": executable file not found in $PATH
```

`kubectl describe pod` shows this when the `runtime` container runs a native sidecar executable from an image that does not have it. The `dynamo-<engine>-sidecar` executables are only in the `dynamo-sidecar` image. The Dynamo runtime images (`vllm-runtime`, `sglang-runtime`, `tensorrtllm-runtime`) have the sidecar as a Python module, so either switch `runtime` to `dynamo-sidecar`, or keep the runtime image and set `command: [python3, -m, dynamo.<engine>.sidecar]` with the same arguments. See [Container Packaging](../../concepts/system-architecture/sidecar-backends.mdx#container-packaging).

</Accordion>
<Accordion title="spec.backendFramework: Invalid value: ... is immutable and cannot be changed after creation">

```text
The DynamoGraphDeployment "<dgd-name>" is invalid: spec.backendFramework: Invalid value: "vllm": is immutable and cannot be changed after creation
```

By default the operator rejects any change to `spec.backendFramework`, including adding it to a DGD that did not set it. Sidecar DGDs set it, because the operator cannot infer the engine from a native engine command, so moving an in-process DGD to a sidecar, or changing the engine of a DGD that sets the field, needs a new DGD: create it under a new name, verify it, then delete the old one. See [Move an Engine to a Sidecar](move-to-a-sidecar.mdx). From operator v1.8.0, the `nvidia.com/enable-backend-framework-change: "true"` annotation allows the change in place for most DGDs; see [Change the backend framework](../../../../reference/kubernetes-api/dynamo-graph-deployment.mdx#change-the-backend-framework).

</Accordion>
</AccordionGroup>

## Related

- [Verify a Worker Registered](verify-a-worker.mdx)
- [Disaggregation](disaggregation.mdx): the flags a prefill or decode worker needs to start.
- [Troubleshoot NIXL Transfers](../nixl/troubleshoot-nixl.mdx): workers that fail to create a NIXL backend.
- Engine-specific issues: [TensorRT-LLM Known Issues](tensorrt-llm/known-issues.md).
