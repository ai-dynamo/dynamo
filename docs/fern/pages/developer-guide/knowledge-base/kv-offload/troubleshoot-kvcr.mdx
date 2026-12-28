---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Troubleshoot KVCR
subtitle: Fixes for workers that do not start, transfers that do not happen, and cache lost after a restart
---

Most KVCR problems show up in one of two ways: the worker does not start, or `cached_tokens` stays `0` when a second worker should reuse the first one's prefix. Start with the checks below, then find your symptom. To run the transfer check itself, see [Verify and Monitor KVCR](kvcr-testing-monitoring-vllm.md).

## Check the Basics

- The frontend runs `--router-mode kv`. KVCR fetches are planned by the KV router, and round-robin routing never sends hints.
- Each worker publishes KV events (`--kv-events-config` on vLLM) and sets `"self_describing_kv_events": true`.
- Each vLLM worker's `router_capabilities` includes `router_hint`.
- The frontend's `dynamo_component_kv_cache_events_applied` metric is increasing, so the router is indexing the workers' blocks.
- The image has matching Dynamo, engine, KVCR 0.2.1, and NIXL builds. Dynamo release images do not include KVCR yet; build one from the KVCR quick start for [vLLM](https://github.com/ai-dynamo/kvcr/blob/release/0.2.1/docs/quick-start-vllm.md) or [SGLang](https://github.com/ai-dynamo/kvcr/blob/release/0.2.1/docs/quick-start-sglang.md).

## The Worker Does Not Start

**Cause.** A required KVCR setting is missing or two ranks collide.

**Fix.** On vLLM, check that:

- `router_capabilities` includes `router_hint`. The worker does not start without it.
- `self_describing_kv_events` is `true`. The worker does not start without it when a pool, Guard, or disk tier is configured.
- Every control port and KV events port is unique across the ranks on a host.
- `/dev/shm` covers `cpu_bytes_to_use` for every rank, plus any Guard pools. See [Configure KVCR for vLLM](configure-kvcr-vllm.md#before-you-begin).

## The Worker Hangs at Startup

**Cause.** On nodes with several RDMA NICs, a worker that sees every NIC can stall while it exchanges transfer metadata.

**Fix.** Set `UCX_NET_DEVICES` to the one NIC attached to the worker's GPU, marked `PIX` for that GPU in `nvidia-smi topo -m`. The Kubernetes examples take it as `DYNAMO_UCX_NET_DEVICES`.

## No Transfer Happens

**Symptom.** The second request shows `cached_tokens: 0`, and the target worker shows no `remote_deliver` count (vLLM) or no transfer log line (SGLang).

**Causes and fixes:**

- **The router is not in KV mode.** Start the frontend with `--router-mode kv`.
- **The router has not indexed the blocks yet.** Offload, KV events, and router indexing are asynchronous. Wait 15 seconds between the two requests.
- **The router never learns where blocks are.** The worker log shows `KV routing remains disabled`, or `dynamo_component_kv_cache_events_applied` on the frontend does not grow. Check `--kv-events-config` and `self_describing_kv_events`.
- **No hint is sent.** The router sends a hint only when the target advertises the `router_hint` capability and a control endpoint, and an eligible source holds a longer prefix than the target. See [How KV Hints Work](kv-hints.md).
- **The prompt is already cached on both workers.** Use a new prompt. The command in [Verify a Transfer](kvcr-testing-monitoring-vllm.md#verify-a-transfer) adds a random ID to each run.
- **The prompt is too short (SGLang).** SGLang skips the KVCR lookup for prefixes shorter than its HiCache prefetch threshold, 256 tokens by default. Use a prompt of at least 1,000 tokens.

## Transfers Fail Between Hosts

**Cause.** The other worker cannot reach this worker's control endpoint or its NIC.

**Fix.**

- Set `control_advertise_host` to an address the other worker can reach, not `127.0.0.1`.
- Pin `UCX_NET_DEVICES` as in [The Worker Hangs at Startup](#the-worker-hangs-at-startup).
- On Kubernetes, give each worker Pod one share of an RDMA resource (`rdma/shared_ib` by default, set with `DYNAMO_RDMA_RESOURCE`). KVCR moves blocks between workers over NIXL.

## Partial or Failed Deliveries Under Load

**Symptom.** `vllm:kvcr_duration_seconds_count` with `result="partial"` or `result="failed"` rises for `remote_deliver` or `remote_fetch`.

**Fix.** Raise `operation_timeout_ms` (default `1000`) and keep `abandon_timeout_ms` at least twice it.

## The Router Does Not Move Sessions to a Worker That Can Fetch

**Cause.** By default, the router credits only blocks a worker already holds. A prefix that another worker could fetch counts as lost.

**Fix.** Turn on fetchable-block credit with `shared_cache_multiplier`, and raise `prefill_load_scale` with it. The policy file is read at startup, so restart the frontend after changing it. A frontend started with `shared_cache_multiplier` at `0` does not track fetchable blocks, and per-request overrides cannot turn it on. See [Tune Routing for KVCR](kvcr-routing-tuning.md).

## Pods Log `etcd not reachable`

**Cause.** The example uses etcd discovery, and the operator has no etcd configured.

**Fix.** Run etcd in the namespace and set `ETCD_ENDPOINTS` (for example `http://etcd:2379`) in the `env` of every container in the manifest. The Guard examples use Kubernetes discovery and do not need etcd.

## The Operator Reads the Wrong Dynamo Version

**Cause.** A custom KVCR image's tag is not a Dynamo release version, so the operator cannot infer the version from it.

**Fix.** Set `runtimeVersionOverride` on every component to the Dynamo version in the image, for example `1.7.1`.

## Cache Is Lost When a Worker Restarts

**Cause.** Without Guard, the KVCR pool lives in the worker process and goes away with it.

**Fix.** With vLLM, use Guard so the pool survives an engine crash: [Deploy KVCR Guard with vLLM](kvcr-guard-kubernetes-vllm.md). SGLang does not support Guard yet. For how Guard and the KV state agent work, see [KV Cache Runner (KVCR)](kvcr.md#in-process-vs-guard-sidecar).

## Peers Cannot Read a Crashed Worker's Guard

**Cause.** The router dropped the crashed worker's blocks, or the worker cannot reattach.

**Fix.**

- Run the KV state agent (`dynamo.kv_state_agent`), one per Dynamo namespace, and set `dynamo_state_agent` on each vLLM worker. Without the state agent, peers stop finding a crashed worker's blocks once the router removes that worker.
- Keep each worker's `cache_owner_ids` unique and the same across restarts.
- Keep `compatibility_digest` the same on the worker and the Guard service. Change it when the model, dtype, or block layout changes.
- If the Guard service itself restarted, recovery no longer works for its ranks. Restart their workers with it; on Kubernetes, replace the whole Pod.

## The Guard Service Times Out at Startup

**Cause.** Registering a large pool can take tens of seconds.

**Fix.** Raise `--startup-timeout-seconds` (default `60`). Check readiness with `curl localhost:9092/ready`, which returns `200` once the pool is ready.

## `/dev/shm` Fills After Crashes (vLLM with Guard)

**Cause.** Each crash leaves the dead engine's CPU-offload file (`cpu_bytes_to_use`) in `main`'s `/dev/shm` until vLLM [#53073](https://github.com/vllm-project/vllm/pull/53073) is in your vLLM build.

**Fix.** Size `/dev/shm` for it, or remove `/dev/shm/vllm_offload_*` before starting vLLM.

## SGLang (Preview)

SGLang support runs on a custom image: HiCache mode needs SGLang main ([#51381](https://github.com/sgl-project/sglang/pull/51381)), which no SGLang release includes yet, and Linker mode needs the unmerged [#45650](https://github.com/sgl-project/sglang/pull/45650). SGLang does not support Guard yet.

| Symptom | Fix |
|---|---|
| The worker restarts during its first request | SGLang builds a kernel on the first request, which can take a minute. The Kubernetes examples give the liveness probe 10 minutes; keep that if you write your own manifest. |
| The worker logs `KVCR-Service is unreachable` | In Linker mode, the worker looked for a KVCR service at `/run/kvcr/memory.sock` and fell back to an in-process pool. Set `"kvcr_service_socket_path": null`. |

## Expected Log Lines

`kv_offload_tiering_cascade_job_failures` appears in peer-only setups, once per new prefix. It does not affect transfers.

## Related Topics

- [Verify and Monitor KVCR](kvcr-testing-monitoring-vllm.md)
- [Configure KVCR for vLLM](configure-kvcr-vllm.md)
- [Configure KVCR for SGLang](configure-kvcr-sglang.md)
- [Tune Routing for KVCR](kvcr-routing-tuning.md)
- [Troubleshoot NIXL](../modular-components/nixl/troubleshoot-nixl.mdx)
