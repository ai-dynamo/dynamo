---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Known Issues
subtitle: Known issues per Dynamo release, mirrored from the GitHub release notes
---

import { ReferenceStyles } from "@/components/ReferenceStyles";
import { RELEASE_STATS } from "@/components/releases.data";

<ReferenceStyles />

Known issues summarize each release's GitHub release notes. The current release is listed first, with older releases collapsed below; artifact-specific issues sit at the bottom of the page.

<a id="v180"></a>

## v1.8.0 - current release

<span className="dynref-badge dynref-badge--blue">Backend (TensorRT-LLM)</span> **Invalid Video Content:** The Python multimodal worker returns HTTP 500 instead of HTTP 415 when `video_url` points to non-video bytes. **Workaround:** Validate the media type before submitting video.

<span className="dynref-badge dynref-badge--blue">Backend (TensorRT-LLM)</span> **Transparent Image Inputs:** The Python worker drops the alpha channel instead of compositing RGBA images onto white. **Workaround:** Composite transparent images onto white before submission.

<span className="dynref-badge dynref-badge--blue">Backend (TensorRT-LLM)</span> **Invalid JSON Schema References:** With xgrammar, an invalid `$ref` in a structured-output schema returns HTTP 500 instead of HTTP 400. **Workaround:** Validate schema references before submission.

<span className="dynref-badge dynref-badge--blue">Backend (SGLang and TensorRT-LLM)</span> **Source Paths in Structured-Output Errors:** HTTP 400 and streamed errors can include xgrammar C++ source paths. A fix is planned for v1.8.1. **Workaround:** Filter backend error details at the ingress proxy.

<span className="dynref-badge dynref-badge--blue">Backend (vLLM)</span> **Standby Wake with Persisted KV:** At TP=2, the standby ignores the configured KV cache size when allocating scratch space and can fail to wake. **Workaround:** Leave `DYN_GMS_PERSIST_KV` unset so the standby allocates a fresh cache.

<span className="dynref-badge dynref-badge--blue">Frontend</span> **Beam DFlash2 First Request:** Beam DFlash2 speculative decoding can fail on the first request because `DraftMHAView` lacks `follows_target_swa_ids`. The upstream SGLang fix is targeted for v1.9.0. **Workaround:** Disable Beam DFlash2 speculative decoding on affected builds.

<span className="dynref-badge dynref-badge--blue">Frontend</span> **Sparse Kimi-K3 Tool Results:** The Kimi-K3 Python SGLang processor renumbers sparse tool results in native XTML instead of preserving caller-assigned positions. A fix is planned for v1.8.1. **Workaround:** Send tool results with contiguous indices.

<span className="dynref-badge dynref-badge--blue">Frontend</span> **Batch Validation Diagnostics:** A failed preprocessing job reports neither the validation reason nor the input line or model in its batch API object. No workaround is available yet.

<span className="dynref-badge dynref-badge--blue">Planner</span> **Cold-Start Capacity Spike:** Aggregated cold-start capacity estimates can briefly recommend scaling from two workers to one. **Workaround:** Set a minimum worker count during cold start.

<span className="dynref-badge dynref-badge--blue">Planner</span> **Pending Replica Cancellation:** Consecutive hold checks can prevent cancellation of pending replicas under sustained low load. **Workaround:** Scale down pending replicas manually.

<span className="dynref-badge dynref-badge--blue">Planner</span> **Router Throughput Metrics:** With `throughput_metrics_source=router`, the exact namespace filter misses router metrics whose namespace includes a worker hash. Reported demand stays at zero. No workaround is available yet.

<span className="dynref-badge dynref-badge--blue">Runtime & Router</span> **KV Transfer After Worker Eviction:** After a disaggregated prefill or decode worker is evicted or restarted, NIXL RDMA requests can hang for 30 seconds or fail with HTTP 500. **Workaround:** Restart the affected worker group.

<span className="dynref-badge dynref-badge--blue">Runtime & Router</span> **Gateway Disconnects Hold Stream Capacity:** A disconnected SSE client can retain a preprocessing slot in the Dynamo gateway and block later requests. The upstream fix is targeted for v1.9.0. No workaround is available yet.

<span className="dynref-badge dynref-badge--blue">Runtime & Router</span> **Global Router Pool Has No Endpoints:** With Grove, a healthy worker in a Global Router-selected pool can remain outside the KV Router's routable set, leaving no endpoint for the request. No workaround is available yet.

<span className="dynref-badge dynref-badge--blue">Runtime & Router</span> **Missing Candidate Count:** Round-robin and random routing omit `candidate_count` from the selected-worker INFO log. No workaround is available yet.

<span className="dynref-badge dynref-badge--blue">Runtime & Router</span> **Decode-Only Worker Pin:** Pinning only the decode worker in a disaggregated deployment can return HTTP 500 on the prefill hop. **Workaround:** Pin both workers with `x-dynamo-worker-instance-id` and `x-dynamo-prefill-instance-id`, or pin neither.

<span className="dynref-badge dynref-badge--blue">Kubernetes & Operator</span> **Deleted Resource Claim Template:** A DGD rolling update can deadlock when the old DCD scales to zero after its DRA `ResourceClaimTemplate` has been deleted. **Workaround:** Keep the referenced template until the rollout completes.

<span className="dynref-badge dynref-badge--blue">Kubernetes & Operator</span> **Ray Token Authentication:** Operator launch commands can fail with Ray 2.61.0 and later because token authentication is on by default. **Workaround:** Pin Ray below 2.61.0 or configure Ray token authentication explicitly.

<span className="dynref-badge dynref-badge--blue">Kubernetes & Operator</span> **Grove Selector Length:** Grove rejects PodCliqueSet creation when the DGD and component names produce a selector value longer than 63 bytes. **Workaround:** Shorten the names so the resulting selector fits in 63 bytes.

<span className="dynref-badge dynref-badge--blue">Kubernetes & Operator</span> **DGDR Search Job Credentials and Cache:** DGDR v1beta2 search Jobs have no inputs for Hugging Face credentials or a persistent AISim cache. A fix is planned for v1.8.1. No workaround is available yet.

<span className="dynref-badge dynref-badge--blue">Kubernetes & Operator</span> **Offline Mocker Cache Seeding:** The offline seed Job example can populate the AISim cache but leave `config.json` out of the worker's `HF_HOME`, preventing Mocker startup ([#20984](https://github.com/ai-dynamo/dynamo/pull/20984)). **Workaround:** Seed the model configuration and tokenizer in the Hugging Face cache mounted by the worker as well as populating `AISIM_DATA_CACHE/model-configs`.

<span className="dynref-badge dynref-badge--blue">Kubernetes & Operator</span> **Snapshot Chart on EFA:** The EFA snapshot restore example cannot install the checkpoint chart from its former repository path. **Workaround:** Install the `snapshot` chart from `oci://ghcr.io/ai-dynamo/snapshot/snapshot` at the matching version.

<span className="dynref-badge dynref-badge--blue">Kubernetes & Operator</span> **EFA Network Plugin:** On AWS EFA, SGLang and TensorRT-LLM workers can miss the AWS OFI NCCL plugin and silently fall back to sockets. **Workaround:** Include `/opt/amazon/ofi-nccl/lib` in `LD_LIBRARY_PATH` on those workers.

<span className="dynref-badge dynref-badge--blue">Reinforcement Learning</span> **Slime Weight Synchronization:** The documented Slime revision cannot synchronize weights with the SGLang transaction API. No workaround is available yet.

<span className="dynref-badge dynref-badge--blue">Reinforcement Learning</span> **Slime Trainer Restart:** A restarted Slime trainer cannot rejoin surviving external engines that retain the earlier NCCL weight-update group. No workaround is available yet.

<span className="dynref-badge dynref-badge--blue">Reinforcement Learning</span> **Stale KV Cache After verl Refit:** The verl adapter can report a successful refit after cache reset fails or times out. The next rollout can reuse KV data from the previous weights. No workaround is available yet.

<a id="v171"></a>

## v1.7.1

No new known issues. The [v1.7.0 known issues](#v170) still apply, except the misreported migration metrics and the HTTP 503 during a rolling update, which v1.7.1 fixes.

<a id="v170"></a>

## v1.7.0

<span className="dynref-badge dynref-badge--blue">SGLang</span> **Multimodal-Aware KV Routing Falls Back to Text:** Multimodal-aware KV routing does not work with SGLang in v1.7.0. SGLang now owns multimodal item identity ([sgl-project/sglang#43043](https://github.com/sgl-project/sglang/pull/43043)), so Dynamo routes SGLang image and video requests on their text prefix only. The upstream fix ([sgl-project/sglang#45737](https://github.com/sgl-project/sglang/pull/45737)) is merged but is not in SGLang v0.5.23, and a future Dynamo release picks it up with the next SGLang upgrade. No workaround is available yet.

<span className="dynref-badge dynref-badge--blue">SGLang</span> **Out-of-Vocab Stop Token Crash:** A request whose `stop_token_ids` contains an ID greater than or equal to the model's vocabulary size, sent with `min_tokens` greater than 0, crashes the SGLang worker with a CUDA scatter index assertion. The request and every later request to that worker return HTTP 503 until the worker restarts. In v1.7.0, Dynamo rejects such IDs with HTTP 400 before they reach the engine ([#18314](https://github.com/ai-dynamo/dynamo/pull/18314)), but only when the model config exposes a vocabulary size. When it does not, the crash still applies. The issue also affects v1.6.0 and is tracked upstream in [sgl-project/sglang#44535](https://github.com/sgl-project/sglang/issues/44535).

<span className="dynref-badge dynref-badge--blue">SGLang</span> **CUDA Graph Capture Crash at Low Concurrency:** SGLang workers crash at the end of model load with `AssertionError: capture_bs=[]` when `--max-running-requests` is below the attention tensor-parallel width, such as `--max-running-requests 1` for Kimi-K3 at TP16, and restart into the same crash. The root fix is upstream in [sgl-project/sglang#47391](https://github.com/sgl-project/sglang/issues/47391), and a fix is planned for v1.8.0. **Workaround:** set `--max-running-requests` to at least the attention tensor-parallel width, or pass `--cuda-graph-bs` explicitly.

<span className="dynref-badge dynref-badge--blue">SGLang</span> **Snapshot and GMS CUDA Graph Startup Failure:** SGLang workers started in Dynamo Snapshot mode or with GPU Memory Service V1 checkpointing can fail during prefill CUDA graph initialization with a `NotImplementedError` stating that the breakable CUDA graph is not compatible with the memory saver. The issue also affects v1.6.0. **Workaround:** pass `--disable-cuda-graph` to these workers.

<span className="dynref-badge dynref-badge--blue">SGLang</span> **Redundant Memory Resume Crash:** With GPU Memory Service on SGLang, a second `resume_memory_occupation` request sent without a `release_memory_occupation` in between crashes the scheduler with `KeyError: 'kv_cache'`, and the request returns HTTP 500. The issue also affects v1.6.0. **Workaround:** send `resume_memory_occupation` only after a matching `release_memory_occupation`.

<span className="dynref-badge dynref-badge--blue">SGLang</span> **SDXL Text Encoder Precision Startup Failure:** SGLang v0.5.23 exits during SDXL startup with `ValueError: No configured precision for 'text_encoder_2'`, because its generic Diffusers configuration covers only one of SDXL's two text encoders. Dynamo v1.7.0 includes a workaround that sizes every Diffusers-fallback text encoder ([#18874](https://github.com/ai-dynamo/dynamo/pull/18874)), so SDXL starts through Dynamo, but launching SGLang directly still fails. The upstream fix comes with an SGLang upgrade planned for v1.8.0. **Workaround:** when launching SGLang directly, pass `component_precisions={"text_encoder_2": "fp16"}`.

<span className="dynref-badge dynref-badge--blue">vLLM</span> **Realtime ASR Repeats Opening Audio:** With Qwen3-ASR on vLLM in the realtime transcription topology, streaming transcription repeats the opening speech on every 5-second segment and drops audio from later segments, so the transcript is incomplete. The cause is an upstream vLLM defect in resumable decoding on the realtime path, and a fix is planned for v1.8.0. No workaround is available yet.

<span className="dynref-badge dynref-badge--blue">vLLM</span> **GMS Persisted KV Standby Wake Failure:** In vLLM deployments that use GPU Memory Service persisted KV failover (`DYN_GMS_PERSIST_KV`) with tensor parallelism and an explicit `--kv-cache-memory-bytes`, the standby engine fails to adopt the retained KV cache after the active engine dies, with `StaleMemoryLayoutError`. The issue also affects v1.6.0. **Workaround:** leave `DYN_GMS_PERSIST_KV` unset so the standby allocates a fresh KV cache on failover.

<span className="dynref-badge dynref-badge--blue">vLLM</span> **CPU KV Offload Recomputes a Chunk on Aligned Prompts:** With CPU KV cache offloading on hybrid sliding-window and full-attention models, a prompt whose length is a multiple of the 64-token offload alignment reloads one chunk short of its prefix, so the request recomputes 64 prompt tokens instead of 1. Outputs are not affected. The cause is an upstream vLLM v0.33.0 defect, and a fix is planned for v1.8.0. No workaround is available yet.

<span className="dynref-badge dynref-badge--blue">Frontend</span> **Migration Metrics Misreported:** The `dynamo_frontend_model_migration_limit` gauge reports a worker-sourced value instead of the Frontend's `--migration-limit`, and `dynamo_frontend_model_migration_total` increments even when no request moves to another worker. Request handling and failover are not affected. Fixed in [v1.7.1](#v171).

<span className="dynref-badge dynref-badge--blue">Frontend</span> **Request Error Details Dropped:** When a backend worker rejects a request with a request-level error, the Frontend returns a generic error without the worker's message, so clients cannot see why the request failed. The issue also affects v1.6.0. No workaround is available yet.

<span className="dynref-badge dynref-badge--blue">Frontend</span> **Batch Validation Errors Not Reported:** A batch job whose input line fails request validation, such as a chat completion line that sets `"stream": true`, ends in `failed` status with `errors` and `error_file_id` both null, so clients cannot see the reason, the failing line, or the model. The cause is upstream in llm-d, and a fix is planned for v1.8.0. No workaround is available yet.

<span className="dynref-badge dynref-badge--blue">Planner</span> **Queued Prefill Hidden From Scaling:** On TensorRT-LLM disaggregated deployments, prefill workers can report zero load while requests wait on KV cache capacity, so Dynamo Planner can miss queued prefill work when it decides whether to scale. The cause is upstream in TensorRT-LLM, and a fix is planned for v1.8.0. No workaround is available yet.

<span className="dynref-badge dynref-badge--blue">Planner</span> **Inflated Capacity Estimate Suppresses Scaling:** For aggregated vLLM deployments whose Dynamo Planner regression model is seeded from worker self-benchmark data, throughput-based scaling can estimate an implausible per-engine capacity and refuse to scale up while the worker queue grows. The issue also affects v1.6.0. **Workaround:** use a pre-published AISimulate performance model instead of the regression model the Planner builds from live forward-pass metrics.

<span className="dynref-badge dynref-badge--blue">Router</span> **Gateway Disconnects Hold Stream Capacity:** When a client disconnects from a streaming request routed through the agentgateway example deployment, the aborted request keeps its stream slot and later requests stall until it is released. The pinned agentgateway `v1.0.0` does not pass the disconnect downstream; the upstream fix is not yet in a tagged release. A fix is planned for v1.8.0. No workaround is available yet.

<span className="dynref-badge dynref-badge--blue">Router</span> **GlobalRouter Pool Requests Find No Endpoints:** On Kubernetes with Grove, requests that the GlobalRouter sends to a pool can fail with no available endpoints even though the pool's worker is healthy. The issue also affects v1.6.0. No workaround is available yet.

<span className="dynref-badge dynref-badge--blue">Router</span> **Decode-Only Worker Pin Fails in Disaggregated Serving:** In disaggregated deployments, a request that pins only a decode worker with `x-dynamo-worker-instance-id` or `decode_worker_id`, and sets no prefill pin, fails instead of letting the Router select a prefill worker. The issue also affects v1.6.0. **Workaround:** pin both workers with `x-dynamo-worker-instance-id` and `x-dynamo-prefill-instance-id`, or pin neither.

<span className="dynref-badge dynref-badge--blue">Operator</span> **Rolling Update Returns HTTP 503:** During a Deployment-backed rolling update with Grove disabled, requests can fail with HTTP 503 when Dynamo Operator retires the old prefill worker before the replacement generation can serve, for example while a replacement decode pod is unschedulable. Fixed in [v1.7.1](#v171).

<span className="dynref-badge dynref-badge--blue">Operator</span> **Brief 404 Errors During Rolling Updates:** During a rolling update of a disaggregated deployment annotated with `nvidia.com/deployment-rolling-update-max-surge: "1"` and `nvidia.com/deployment-rolling-update-max-unavailable: "0"`, inference requests can return HTTP 404 for up to about one second and then recover on their own. The issue also affects v1.6.0. No workaround is available yet.

<span className="dynref-badge dynref-badge--blue">Operator</span> **DGDR Drops Null Overrides:** On a v1beta2 DynamoGraphDeploymentRequest, null entries in `spec.aisim.inputOverrides` are lost from the stored resource, and recommendation Jobs for aggregated mode still create prefill and decode workers. A fix is planned for v1.8.0. **Workaround:** apply the DGDR with `kubectl apply --server-side` so null overrides are kept.

<span className="dynref-badge dynref-badge--blue">Operator</span> **EFA Network Plugin Not Loaded:** On AWS EFA clusters, SGLang and TensorRT-LLM workers configured with the `LD_LIBRARY_PATH` from the EFA on AWS guide do not load the AWS OFI NCCL plugin, and NCCL silently falls back to socket transport. vLLM workers are not affected. The issue also affects v1.6.0. **Workaround:** use `/opt/amazon/ofi-nccl/lib` in `LD_LIBRARY_PATH` on SGLang and TensorRT-LLM workers.

<span className="dynref-badge dynref-badge--blue">RL</span> **verl Recipe Startup Hang:** The verl integration never finishes startup: the verl-recipe adapter counts ready workers from `/health`, which omits the instance list by default, so it reports zero workers and waits forever. A fix is planned for v1.8.0. **Workaround:** change the recipe's health check in `dynamo/dynamo_async_server.py` to query `/health?instances=true`.

<span className="dynref-badge dynref-badge--blue">RL</span> **Slime Weight Synchronization Failure:** With the experimental Slime integration, the first policy weight update from the Slime trainer to the SGLang engines fails with HTTP 400, so training cannot push updated weights to the serving engines. The issue also affects v1.6.0. No workaround is available yet.

<span className="dynref-badge dynref-badge--blue">RL</span> **verl Refit Can Reuse Stale KV Cache:** In the verl integration, a policy weight update completes even when the prefix cache reset that follows it fails or times out, so the next rollout can reuse KV cache computed with the previous weights. The cause is in verl-recipe, and a fix is planned for v1.8.0. No workaround is available yet.

<span className="dynref-badge dynref-badge--blue">CLI</span> **Replay Module Entrypoint Removal:** Scripts that invoke `python -m dynamo.replay` fail because the module provides no CLI entry point; the replay CLI moved into the AISimulate wheel in v1.5.0. **Workaround:** use `aisimulate predict --stack dynamo --config <file>`.

<a id="v162"></a>

## v1.6.2

No new known issues. The [v1.6.0 known issues](#v160) still apply, except the TensorRT-LLM HTTP 500 on oversized non-streaming `/v1/messages` requests, which v1.6.2 fixes.

<a id="v161"></a>

## v1.6.1

No new known issues. The [v1.6.0 known issues](#v160) still apply.

<a id="v160"></a>

## v1.6.0

<span className="dynref-badge dynref-badge--blue">SGLang</span> **Out-of-Vocab Stop Token Crash:** A request whose `stop_token_ids` includes an ID at or above the model's vocabulary size can crash the SGLang scheduler when any request in the batch sets `min_tokens`, failing every request on that worker until it restarts. The issue also affects v1.5.0. No workaround is available yet.

<span className="dynref-badge dynref-badge--blue">SGLang</span> **Snapshot and GMS CUDA Graph Startup Failure:** SGLang workers in Dynamo Snapshot mode or with GPU Memory Service V1 checkpointing fail at startup with a `NotImplementedError` from prefill CUDA graph initialization. The issue also affects v1.5.0. **Workaround:** pass `--disable-cuda-graph` to these workers.

<span className="dynref-badge dynref-badge--blue">SGLang</span> **Redundant Memory Resume Crash:** With GPU Memory Service on SGLang, sending `resume_memory_occupation` twice without a `release_memory_occupation` in between crashes the scheduler. **Workaround:** send each resume only after a matching release.

<span className="dynref-badge dynref-badge--blue">TRT-LLM</span> **Oversized Anthropic Messages Return 500:** On TensorRT-LLM, non-streaming `/v1/messages` requests whose prompt exceeds the engine's `max_num_tokens` return HTTP 500 instead of HTTP 400. No workaround is available yet.

<span className="dynref-badge dynref-badge--blue">vLLM</span> **Omitted Max Tokens Generates to the Context Limit:** On vLLM, a request without `max_tokens` can generate up to the full remaining context window when the model sets no default output length. **Workaround:** set `max_tokens` on every request.

<span className="dynref-badge dynref-badge--blue">vLLM</span> **GMS Persisted KV Standby Wake Failure:** With GPU Memory Service persisted KV failover (`DYN_GMS_PERSIST_KV`), tensor parallelism, and an explicit `--kv-cache-memory-bytes`, the vLLM standby engine fails to adopt the retained KV cache with `StaleMemoryLayoutError`. The issue also affects v1.5.0. **Workaround:** leave `DYN_GMS_PERSIST_KV` unset.

<span className="dynref-badge dynref-badge--blue">CLI</span> **Replay Module Entrypoint Removal:** `python -m dynamo.replay` fails because the replay CLI moved into the AISimulate wheel in v1.5.0. **Workaround:** use `aisimulate predict --stack dynamo --config <file>`. See [the replay guide](../../../cli/operations/simulation-with-dynosim/dynosim-replay.mdx).

<span className="dynref-badge dynref-badge--blue">Frontend</span> **Logit Bias Ignored:** The Frontend accepts `logit_bias` on `/v1/chat/completions` and `/v1/completions` but drops it before the engine, so no bias is applied. No workaround is available yet.

<span className="dynref-badge dynref-badge--blue">Frontend</span> **Request Error Details Dropped:** When a worker rejects a request, the Frontend returns a generic error without the worker's message. The issue also affects v1.5.0. No workaround is available yet.

<span className="dynref-badge dynref-badge--blue">Planner</span> **Inflated Capacity Estimate Suppresses Scaling:** For aggregated vLLM deployments, a Dynamo Planner regression model seeded from worker self-benchmark data can overestimate per-engine capacity and refuse to scale up under load. **Workaround:** use a pre-published AISimulate performance model.

<span className="dynref-badge dynref-badge--blue">Router</span> **GlobalRouter Pool Requests Find No Endpoints:** On Kubernetes with Grove, requests that the GlobalRouter sends to a pool can fail with no available endpoints even when the pool's worker is healthy. The issue also affects v1.5.0. No workaround is available yet.

<span className="dynref-badge dynref-badge--blue">Router</span> **Decode-Only Worker Pin Fails in Disaggregated Serving:** A request that pins only a decode worker fails instead of letting the Router select a prefill worker. The issue also affects v1.5.0. **Workaround:** pin both workers with `x-dynamo-worker-instance-id` and `x-dynamo-prefill-instance-id`, or pin neither.

<span className="dynref-badge dynref-badge--blue">Operator</span> **Brief 404 Errors During Rolling Updates:** Rolling updates of disaggregated deployments with a max surge of 1 and max unavailable of 0 can return HTTP 404 for up to about one second while a worker is replaced. The rollout still completes. The issue also affects v1.5.0. No workaround is available yet.

<span className="dynref-badge dynref-badge--blue">Operator</span> **EFA Network Plugin Not Loaded:** On AWS EFA clusters, SGLang and TensorRT-LLM workers configured from the [EFA on AWS guide](../../../kubernetes/installation/rdma-setup/efa-on-aws.mdx) silently fall back to socket transport because the guide's `LD_LIBRARY_PATH` entry is wrong. The issue also affects v1.5.0. **Workaround:** use `/opt/amazon/ofi-nccl/lib` instead of `/opt/aws-ofi-nccl/lib`.

<span className="dynref-badge dynref-badge--blue">RL</span> **Slime Weight Synchronization Failure:** With the experimental Slime integration, the first weight update from the Slime trainer to SGLang v0.5.21 engines fails with HTTP 400, and restarting the trainer against engines still running from an earlier job also fails. A fix is planned for a future release. No workaround is available yet.

The other v1.5.0 and v1.5.1 known issues are fixed in v1.6.0 or were closed as intended behavior.

<a id="v151"></a>

## v1.5.1

<span className="dynref-badge dynref-badge--blue">SGLang</span> **SGLang Sidecar Inference 500 Errors:** Every inference request sent to the SGLang sidecar still fails with HTTP 500 and the error `'GenerateReqInput' object has no attribute 'batch_size'`. The cause is a protocol mismatch with the bundled SGLang version that is corrected in upstream SGLang v0.5.19. No workaround is available yet; the fix is targeted for v1.6.0.

<span className="dynref-badge dynref-badge--blue">Multimodal</span> **Video Decode Worker Crash:** Some H.264 videos sent as multimodal input crash the worker serving the request when PyNvVideoCodec 2.2.3 decodes the final frame, and later requests to that worker fail until it restarts. The issue also affects v1.5.0 on SGLang, TensorRT-LLM, and vLLM. Image and audio inputs are not affected. No workaround is available yet; the fix is targeted for v1.6.0.

The other [v1.5.0 known issues](#v150) still apply.

<a id="v150"></a>

## v1.5.0

<span className="dynref-badge dynref-badge--blue">SGLang</span> **SGLang Sidecar Inference 500 Errors:** Every inference request sent to the SGLang sidecar fails with HTTP 500 and the error `'GenerateReqInput' object has no attribute 'batch_size'`. Startup, registration and discovery succeed on the same binaries, so only the generate path is affected; the cause is a protocol mismatch between the sidecar's request handling and the bundled SGLang version, which is corrected in upstream SGLang v0.5.19. No workaround is available yet.

<span className="dynref-badge dynref-badge--blue">SGLang</span> **Missing Prompt Logprobs under Disaggregation:** With the SGLang backend in disaggregated (prefill/decode) serving, requests to the engine-native `/generate` endpoint that set `return_logprob` are accepted but come back with no prompt logprobs. No error or warning explains the omission, while the same request in aggregated serving returns them. The prompt logprobs are produced on the prefill worker and are not propagated through the decode path. The request handler does not surface a diagnostic when they are absent, so callers cannot tell an unsupported option from an empty result. The missing logprobs are a known gap in the current engine-native generate path and are not scheduled for a fix in this release. No workaround is available yet.

<span className="dynref-badge dynref-badge--blue">SGLang</span> **SGLang DCP Worker Request Crash:** SGLang workers launched with `--dcp-size` crash on every real completion request with `RuntimeError: shape '[-1, 1024]' is invalid for input of size 5632`. The attention tensor-parallel size does not account for `dcp_size`, so it mismatches the DCP-aware head split of the KV pool. The root cause is in SGLang. **Workaround:** do not set `--dcp-size` on SGLang workers in v1.5.0. The fix is targeted for v1.6.0 with the next SGLang bump.

<span className="dynref-badge dynref-badge--blue">vLLM</span> **RL Weight Version Tracking Drift:** In reinforcement learning workflows on the vLLM backend, the reported weight version can disagree with the weights actually loaded in the engine, so downstream consumers may treat stale weights as current.

<span className="dynref-badge dynref-badge--blue">CLI</span> **Replay Module Entrypoint Removal:** Scripts and test suites that invoke `python -m dynamo.replay` now fail because the module no longer provides a CLI entry point. The replay CLI moved into the AISimulate wheel with no compatibility shim. **Workaround:** migrate to `aisimulate predict --stack dynamo --config <file>`. It takes a YAML config instead of the previous command-line arguments and does not support online mode. See [the replay guide](https://github.com/ai-dynamo/dynamo/blob/main/docs/fern/pages/cli/operations/simulation-with-dynosim/dynosim-replay.mdx) for usage.

<span className="dynref-badge dynref-badge--blue">Frontend</span> **Bare 500 on Request Errors:** When a request-level error is returned by the backend, clients receive a bare HTTP 500 with no explanatory message, so the actual failure reason is not visible in the response.

<span className="dynref-badge dynref-badge--blue">Planner</span> **Thorough-Mode MoE GPU Overrun:** When the deployment recommender is run in thorough mode against a Mixture-of-Experts model, for example Qwen/Qwen3-30B-A3B, the enumerated profiling candidates can require more GPUs than the cluster GPU budget, so candidate configurations that cannot be deployed are still produced.

<span className="dynref-badge dynref-badge--blue">Planner</span> **Mocker Thorough Profiling GPU Crash:** When a DynamoGraphDeploymentRequest sets `features.mocker.enabled=true` together with `pre_deployment_sweeping_mode=thorough`, the SLA profiler still launches a real GPU worker deployment. That pod enters `CrashLoopBackOff` for lack of GPUs after about 40 seconds and the profiling job aborts. The interpolation path is missing the mocker check, so a GPU-free run still creates a GPU deployment. **Workaround:** use `pre_deployment_sweeping_mode=rapid` for GPU-free profiling with the mocker.

<span className="dynref-badge dynref-badge--blue">Planner</span> **Mocker Perf Model Startup Crash:** Launching `dynamo.mocker` with `--aic-perf-model` crashes on startup instead of serving mock requests. **Workaround:** launch the mocker without `--aic-perf-model`, or run performance modeling through `aisimulate predict`.

<span className="dynref-badge dynref-badge--blue">Router</span> **Explicit Prefill Pin Request Failure:** Requests that specify an explicit prefill target fail hard when that target is locally inhibited: the router neither dispatches the request to the pinned worker nor falls back to another prefill worker.

<span className="dynref-badge dynref-badge--blue">Upstream</span> **FP8 MoE Weight Load Crash:** Serving Qwen3-30B-A3B in its FP8 MoE variant on the vLLM backend crashes during model weight loading, with a shape mismatch raised from the expert weight loader (`routed_experts._load_w13`, tensor a(6) vs b(8)). The failure reproduces on H100, B200, and GB200. The crash reproduces on bare vLLM at the pinned version, so the fix is upstream. This FP8 variant is not covered by any Dynamo recipe, test, or model catalog entry. The non-FP8 Qwen3-30B-A3B checkpoint is unaffected. No workaround is available yet.

<span className="dynref-badge dynref-badge--blue">Upstream</span> **Disagg Prefill Worker Sleep Failure:** In vLLM disaggregated deployments, putting a prefill worker to sleep fails after it has served inference traffic, so the worker cannot be freed or scaled down.

<a id="v140"></a>

## v1.4.0

<span className="dynref-badge dynref-badge--blue">vLLM</span> **Omni Cases Fail On GB200:** On ARM64 (GB200) hosts, every vLLM Omni case fails at startup with `ModuleNotFoundError: No module named vllm_omni`, covering the aggregated text, audio, image, video, and image-to-video paths as well as disaggregated GLM image serving. The cause is that the `vllm_omni` module is not shipped in the ARM64 container image; ARM is not a supported platform for vLLM Omni, as noted in the installation section of the [vLLM-Omni installation guidance](../../../use-cases/diffusion/overview.md#install-the-backend). No workaround is available yet; Omni workloads must run on x86_64 images.

<span className="dynref-badge dynref-badge--blue">vLLM</span> **Blocked vLLM Engine Reports Healthy:** On RL vLLM workers, when the engine execution loop is blocked (for example during a long weight transfer), the `/health` endpoint continues to report ready and the engine monitor emits no error, so requests stall and the worker never restarts or otherwise self-heals. This is the current intended behavior: weight transfer over IPC/ZMQ legitimately runs long on larger models such as GLM 5.2 and Kimi K3, and Dynamo does not interrupt an in-flight transfer; detection plus restart or resume responsibility is planned to move to the RL framework, with Dynamo providing only the signal. No workaround is available yet.

<span className="dynref-badge dynref-badge--blue">vLLM</span> **Stale Weight Version After Update:** In reinforcement learning workflows with the vLLM worker, the reported weight version stays at its initial value after weights are refreshed, so clients cannot tell that new weights were loaded. Weight-version tracking is only incremented on the `/engine` API path, so any out-of-band weight update that bypasses that endpoint leaves the version surface unchanged, and an undeclared version is indistinguishable from a declared one. No workaround is available yet.

<span className="dynref-badge dynref-badge--blue">TRT-LLM</span> **Killed Engine Worker Reports Healthy:** After the TensorRT-LLM engine core dies from an out-of-memory kill or SIGKILL, `check_health()` continues to report the worker as healthy and `TrtllmEngineMonitor` never trips, so the dead worker keeps attracting traffic and requests routed to it hang indefinitely. Carried over from v1.3.0.

<span className="dynref-badge dynref-badge--blue">TRT-LLM</span> **Partial EFA Allocation Transfer Failure:** On GB200 (arm64, p6e) nodes, disaggregated requests return an empty response with `finish_reason=cancelled` and the decode worker logs a NIXL KVReceiver exception when a worker is given fewer EFA devices than the node provides (for example 2 EFA devices with 4 GPUs); libfabric reports a rail 0 completion-queue abort. **Workaround:** allocate all EFA devices present on the node so each GPU is matched 1:1 with an EFA device, and do not request a subset of the node's EFA devices. Carried over from v1.3.0.

<span className="dynref-badge dynref-badge--blue">SGLang</span> **Prefill Worker Startup Assertion:** An SGLang prefill worker fails to start when configured with data parallelism of 2 and `max-running-requests=1`, aborting during initialization with `AssertionError: max_running_request is zero`. Carried over from v1.3.0.

<span className="dynref-badge dynref-badge--blue">Multimodal</span> **Wan2.2 Video Generation Worker Crash:** Video generation requests served through the vLLM-Omni diffusion worker terminate the worker with a CUDA illegal memory access fault raised in the Wan2.2 transformer cross-attention path, and the request fails without a response. Carried over from v1.3.0.

<span className="dynref-badge dynref-badge--blue">Router</span> **Disaggregation Stays Off Permanently:** When the Router briefly sees an ambiguous endpoint-scoped prefill/decode topology, disaggregated serving is turned off and never re-enabled after the topology resolves to a valid P/D layout, so all subsequent requests are served aggregated for the lifetime of the Router. Requests are not failed: they continue to return HTTP 200, only the disaggregation path stays inactive. The cause is the Router's worker removal and deactivation path, which is removed by a desired-state discovery refactor on the main branch that is too broad to backport to this release. No workaround is available yet.

<span className="dynref-badge dynref-badge--blue">Router</span> **Explicit Prefill Pin Request Failure:** A request that explicitly pins a prefill worker fails hard when that target is locally inhibited: it is neither dispatched to the pinned worker nor redirected, even when other healthy prefill workers are available. This is intended behavior for 1.4, since an explicit prefill pin is treated as a hard pin with fail-closed semantics, and no fallback or retry path is implemented; a soft-pin mode with fallback is under consideration for a future release after the routing refactor. No workaround is available yet.

<span className="dynref-badge dynref-badge--blue">Router</span> **Long-Running Request State Eviction:** The KV Router can discard the tracked KV state for a request that is still running if that request stays active longer than the absolute-age expiry window, whose default is 5 minutes. Once the state is removed, the Router no longer accounts for that sequence's blocks when scoring workers, so subsequent routing decisions and cached-prefix accounting for long-lived requests become inaccurate. This is expected behavior of the current stale-state guard rather than a regression: the absolute-age cleanup does not check whether the sequence is still lifecycle-active, and raising the default expiry is under consideration for a future release. No workaround is available yet.

<span className="dynref-badge dynref-badge--blue">Router</span> **KV Source Recovery Diagnostics Incorrect:** After a model worker drops off the Router's KV event source and then rejoins, the Router logs the source-health warning a second time and never emits the `kv_event_source_recovered` signal, so health diagnostics continue to report the KV event source as degraded even though it has recovered. The defect is limited to diagnostics and observability: KV-aware routing recovers on rejoin and serving stays healthy. No workaround is available yet.

<span className="dynref-badge dynref-badge--blue">Planner</span> **SGLang Prefill Queue Depth Underreported:** When running SGLang in disaggregated serving, the prefill role reports a `queued_prefill_tokens` value that stays at or near zero even while requests are backlogged waiting for chunked-prefill compute admission, so the Planner scales on an artificially low prefill load signal and under-provisions prefill workers. Carried over from v1.3.0.

<span className="dynref-badge dynref-badge--blue">Planner</span> **SLA Planner Load Scaler Stall:** The SLA Planner's load scaler stays in the `insufficient_data` state and never issues scaling decisions, so replica counts are not adjusted in response to load. Carried over from v1.3.0.

<span className="dynref-badge dynref-badge--blue">Planner</span> **Mocker Thorough Profiling Pod Failure:** Running the pre-deployment Profiler with the Mocker backend and the thorough sweep mode attempts to schedule a real interpolation pod, which fails on GPU-less or capacity-limited clusters because the interpolation step is invoked without a Mocker guard. Carried over from v1.3.0.

<span className="dynref-badge dynref-badge--blue">Planner</span> **Decode Sweep Returns No Results:** During DGDR profiling with the vLLM backend, thorough decode candidates retain the `--disaggregation-mode decode` argument after their prefill peer is deleted, so the model never registers and the decode sweep always yields no results, reproduced in six independent test cases across three model sizes on H200 with 1.4.0-rc.4. The decode branch of the Profiler never strips that argument, which became a failure once the prefill peer is removed ahead of the decode sweep. Note that this affects the v1 Profiler code path, which is being replaced by the new Profiler and is out of scope for this release. No workaround is available yet.

<span className="dynref-badge dynref-badge--blue">Planner</span> **Model Sizing Fails Non-Llama Configs:** Automatic model sizing fails and the caller raises an error for models whose HuggingFace config uses non-Llama key names, affecting seven architecture families: GPT-2, OPT, BLOOM, GPT-J, GPT-Neo, Falcon, and CodeGen. The naive fallback estimator in the raw-config sizing path reads only `hidden_size`, `num_hidden_layers`, `vocab_size`, and `intermediate_size`, so configs using the aliases `n_embd`, `n_layer`, `ffn_dim`, and `n_inner` produce a null weight size and the sizing call fails. No workaround is available yet.

<span className="dynref-badge dynref-badge--blue">Operator</span> **Thorough Mode Exceeds GPU Capacity:** When a DynamoGraphDeploymentRequest for a Mixture-of-Experts model is run in thorough mode, the configuration enumeration can emit candidate DynamoGraphDeployments whose combined tensor, expert, and data parallel sizes require more GPUs than the target cluster provides, so the recommended deployments fail to schedule. Carried over from v1.3.0.

<span className="dynref-badge dynref-badge--blue">KVBM</span> **Deprecated KVBM Example Fails Deployment:** Deploying `examples/backends/vllm/deploy/agg_kvbm.yaml` does not come up: the KVBM-backed aggregated worker stalls during initialization and never reaches a serving state. KVBM is deprecated in this release, so this is not being fixed as a runtime defect, and the manifest is still shipped in the examples tree even though it no longer deploys. No workaround is available yet.

<span className="dynref-badge dynref-badge--blue">Observability</span> **Responses Endpoint Trace Mislabeling:** Request-trace payload records emitted for `/v1/responses` requests are attributed to the wrong endpoint, appearing as `openai.chat_completion`, and the recorded request snapshot is not pristine, with the streaming flag reflecting the translated request rather than what the client sent. Payload capture was scoped to `/v1/chat/completions` only, and `/v1/responses` requests are translated into chat completion requests before reaching the preprocessor capture point, so the records inherit both the chat endpoint label and the post-translation streaming flag. A partial fix that labels records by route is in review; the distorted streaming flag in the request snapshot is still outstanding. No workaround is available yet.

<a id="v131"></a>

## v1.3.1

<span className="dynref-badge dynref-badge--blue">SGLang</span> **Intermittent Stall in Disaggregated Serving over EFA:** Requests return an empty HTTP 200 response with zero completion tokens after approximately 300 seconds. The condition is intermittent and more likely on newly started decode workers, including after a restart. It affects SGLang disaggregated serving on the NIXL LIBFABRIC backend over EFA; other transports are unaffected. The defect is in the EFA provider in libfabric. The data path and the network are healthy and EFA counters show no drops or errors, so the failure surfaces as a silent stall with no error reported. **Targeted fix:** an AWS EFA release in the coming weeks. It is not included in this release.

<span className="dynref-badge dynref-badge--blue">SGLang</span> **Partial EFA Device Allocation Can Mismatch GPU PCIe Topology:** Workers that request fewer than all EFA devices on a node may be allocated devices that are not on the same PCIe switch as their GPUs, and disaggregated KV transfer fails. Affected requests return an empty HTTP 200 response with zero completion tokens after approximately 10 to 20 seconds, and the decode worker logs `Lost connection with prefill instance`. This is a limitation of EFA device allocation on Kubernetes and is not specific to Dynamo: GPUs and EFA devices are allocated by two independent device plugins, and upstream Kubernetes provides no mechanism for one plugin to observe another's allocations. The impact is greatest where each GPU is paired one-to-one with an EFA NIC, as on GB200, since a mismatched allocation leaves a GPU with no local network device. **Mitigations,** in order of preference: request all EFA devices on the node, which constrains scheduling to one worker per node; or use EFA DRA together with NVIDIA DRA, which allows requesting a GPU and EFA devices on the same PCIe switch.

<span className="dynref-badge dynref-badge--blue">Mocker</span> **`dynamo-mocker` `aic-forward-pass` Feature Fails to Compile from crates.io:** The published `dynamo-mocker` 1.3.0 and 1.3.1 crates do not compile with `aic-forward-pass` enabled, or with `--all-features`. Their `aiconfigurator-core` requirement resolves to `0.10.0`, which added required `cp_size` and `perf_db_sources` fields that the mocker source does not supply. Consumers building with default features are unaffected, as are the published wheels and containers: the wheel builder compiles the feature from local workspace source at the pinned commit and does not read the crates.io metadata. No published `aiconfigurator-core` version satisfies the feature, since `0.9.0` predates the pinned commit and fails on missing APIs. **Workaround:** Build `dynamo-mocker` from release-branch source. **Targeted fix:** A corrective `dynamo-mocker` release once a matching `aiconfigurator-core` is published.

<a id="v130"></a>

## v1.3.0

<span className="dynref-badge dynref-badge--blue">vLLM</span> **GMS + Expert Parallel Crash at Model Load:** When running the GPU Memory Service with Expert Parallel, `Tensor.item()` is called on a meta tensor in `ExpertMapManager` and the worker crashes at model load. The root cause is an upstream vLLM defect (fix in flight as vllm-project/vllm#43928, not yet in v0.23.0 or v0.24.0). **Workaround:** Avoid GMS with Expert Parallel (MoE) on vLLM until the upstream vLLM fix ships.

<span className="dynref-badge dynref-badge--blue">vLLM</span> **Mistral Multimodal Image Fetch Fails on vLLM v0.23.0:** Multimodal Mistral image requests fail because `MistralCommonImageProcessor` is missing the `fetch_images` method. This is an upstream vLLM v0.23.0 gap (fixed upstream in v0.24.0); the v0.24.0 pin bump was not taken for v1.3.0. **Workaround:** None in v1.3.0; resolved by a vLLM pin bump to `>=0.24.0` (already fixed on the development tip).

<span className="dynref-badge dynref-badge--blue">vLLM</span> **Disagg Decode + EAGLE3 Speculative Decoding Crashes Silently:** In a disaggregated deployment, EAGLE3 speculative decoding crashes silently under large KV-transfer volume (an upstream vLLM defect). The crash reproduces even with speculative decoding enabled on both the prefill and decode workers using an identical `--speculative_config`. **Workaround:** None reliable in v1.3.0 — EAGLE3 speculative decoding with disaggregated serving is unsupported. **Targeted fix:** v1.4.0.

<span className="dynref-badge dynref-badge--blue">vLLM</span> **KVBM PdConnector Disaggregated E2E Broken (NIXL VRAM_SEG):** All four disaggregated KVBM/LMCache configurations fail the NIXL `VRAM_SEG` handshake (aggregated paths pass). The KVBM PD connector subclasses vLLM's `MultiConnector`, which in vLLM v0.23.0 inherits `SupportsHMA` and wrongly assumes the PD connector is HMA-capable, tripping the handshake at `MultiConnector.__init__`. **Workaround:** Pass `--disable-hybrid-kv-cache-manager` on both prefill and decode workers. **Targeted fix:** v1.4.0.

<span className="dynref-badge dynref-badge--blue">TRT-LLM</span> **Qwen2-VL-7B Multimodal Inference Fails:** Qwen2-VL-7B multimodal inference fails with `AssertionError: Number of mm_embeds (2) does not match expected total (3897)`. This is an upstream TensorRT-LLM regression introduced across the rc14→rc19 bump (transformers 4.57.3→5.5.4); it affects Qwen2-VL-7B only — Qwen3-VL is unaffected. **Workaround:** Use Qwen3-VL. **Targeted fix:** v1.4.0, contingent on the upstream TensorRT-LLM fix.

<span className="dynref-badge dynref-badge--blue">TRT-LLM</span> **Crashed TensorRT-LLM Worker Keeps Receiving Traffic and Is Never Restarted:** After a TensorRT-LLM engine-core OOM or SIGKILL, `check_health()` still reports healthy, so `TrtllmEngineMonitor` never trips and the worker keeps receiving requests it can no longer serve while the pod is never restarted. Correct idle-gap fatal-state detection requires an upstream TensorRT-LLM change; this is pre-existing behavior, not a v1.3.0 regression. **Workaround:** Manually restart the affected worker. **Targeted fix:** pending upstream TensorRT-LLM.

<span className="dynref-badge dynref-badge--blue">TRT-LLM</span> **Wide-EP Decode Crashes on All Ranks:** Wide Expert-Parallel decode crashes on all WideEP ranks due to a `run_moe()` argument-count mismatch (reproduced since rc1/rc2). The root cause is an upstream TensorRT-LLM ABI skew (a 37-vs-44 argument mismatch present in the rc18–rc20 bases, fixed upstream in rc21); v1.3.0 stays on the rc19 base rather than taking the destabilizing rc21 bump. **Workaround:** Rebuild against a TensorRT-LLM rc21 base, where the upstream `run_moe()` fix is present — v1.3.0 ships the rc21-compatibility changes ([#11769](https://github.com/ai-dynamo/dynamo/pull/11769), [#11799](https://github.com/ai-dynamo/dynamo/pull/11799)) so the Dynamo TensorRT-LLM worker builds against rc21. **Targeted fix:** v1.4.0.

<span className="dynref-badge dynref-badge--blue">SGLang</span> **Disaggregated SGLang Inference over EFA Stalls and Returns Empty Response:** On AWS EFA clusters (GB200 and H100 / P5), the first disaggregated end-to-end SGLang request stalls for roughly 300 seconds and then returns HTTP 200 with empty content and zero completion tokens, because the KV cache is never transferred. The root cause is a NIXL `FI_MORE` multi-rail write-batching deadlock in the KV transfer over the EFA LIBFABRIC backend. **Workaround:** Avoid EFA-based disaggregated SGLang serving; use aggregated serving or a non-EFA transport instead. **Targeted fix:** v1.3.1 resolves this on GB200. H100 / P5 remain affected, pending an AWS EFA release.

<span className="dynref-badge dynref-badge--blue">Planner</span> **Planner SLA and Load-Based Autoscaling Does Not Scale Deployments:** SLA and load-based scaling is an advanced, opt-in path; default throughput-based scaling and core disaggregated serving are unaffected. On that path, decode-side KV-rate scaling never fires on TensorRT-LLM (workers do not report `total_kv_blocks` / `kv_cache_block_size`), disagg-prefill scale-up never triggers on SGLang (the prefill-token signal omits the chunked-prefill backlog), the MTP accept-length discount never reaches replica decisions (accept length pins at 1.0), and GlobalPlanner scale operations fail while reading the deprecated DGD `spec.services` field. **Workaround:** Use throughput-based Planner scaling. **Targeted fix:** v1.4.0.

<span className="dynref-badge dynref-badge--blue">Planner</span> **AIConfigurator-Backed Estimation Unavailable on v0.9.0:** AIConfigurator `v0.9.0` is missing the native forward-pass performance estimator and the KV-memory estimator (`sdk.memory`), so AIConfigurator-backed estimation is unavailable. The Planner may fall back to FPM regression, AIC-backed Mocker and router modes may fail to initialize, and `dynamo.mocker` crashes on startup with `--aic-perf-model`. The Profiler `thorough` sweep also skips its mocker-mode check and can spawn a real-GPU interpolation pod that fails before falling back. **Workaround:** Run the Mocker and router without AIC-backed modes and use FPM-based Planner scaling. **Targeted fix:** v1.4.0, pending the AIConfigurator `v0.10` upgrade.

<a id="v120"></a>

{/* +1: the v1.2.1 patch entry at the bottom of this accordion, on top of the v1.2.0 GA count. */}
<Accordion title={`v1.2.x — ${RELEASE_STATS["v1.2.0"].knownIssues + 1} known issues`}>

<span className="dynref-badge dynref-badge--blue">vLLM</span> **Qwen2.5-Omni Text-to-Text Garbage Output:** When running the Qwen2.5-Omni-7B model through the vLLM-Omni backend in a text-to-text (aggregated) configuration, the model produces garbage tokens instead of coherent text output. The vLLM-Omni backend is not natively designed for pure text generation with this model, and the text-to-text example path is being deprecated. **Workaround:** Use the pure vLLM backend for text-to-text generation; the vLLM-Omni text-to-text path produces garbage output and was deprecated for this reason.

<span className="dynref-badge dynref-badge--blue">vLLM</span> **Disagg Prefill Sleep Fails Post-Inference:** When using disaggregated prefill with the vLLM backend (observed with Qwen/Qwen3-0.6B, TP=1 on B200), attempting to sleep a prefill worker after inference fails with a "pause_scheduler ... not supported yet" error due to stale KV-transfer state in vLLM's sleep/wake lifecycle. Because the sleep handler unregisters the worker from discovery before calling pause_scheduler, and does not roll back on failure, the prefill worker is permanently dropped from the routing pool until the pod is restarted. This is an upstream vLLM limitation related to sleep/wake KV-transfer state cleanup, not a Dynamo defect. **Workaround:** Restart the affected prefill-worker pod to return it to the routing pool; the worker does not auto-recover after a failed sleep.

<span className="dynref-badge dynref-badge--blue">SGLang</span> **Disagg Serving Fails on ARM64:** Disaggregated serving fails on ARM64 platforms (GB200 with EFA) across all backends (vLLM, TensorRT-LLM, and SGLang). The NIXL libfabric backend's `register_memory()` call fails when attempting to register GPU memory for RDMA via the EFA driver. The root cause is an upstream NIXL issue: the bundled libfabric version (2.4.0amzn1.0) lacks the CUDA dmabuf fix required for ARM64 64K-page kernels. The same operation succeeds on x86_64 (H100 + EFA). The fix is available in upstream NIXL v1.1.0 but requires a major version bump with breaking changes that could not be incorporated before the 1.2.0 release. **Workaround:** Run disaggregated serving on an x86_64 platform (e.g., H100 + EFA), where the same NIXL `register_memory` path succeeds; arm64 (GB200) is blocked until upstream NIXL v1.1.0 is integrated.

<span className="dynref-badge dynref-badge--blue">SGLang</span> **Multi-Node Streaming Completions Hang:** In a multi-node aggregated deployment with TP=8 using the SGLang backend, both streaming and unary chat completion requests may hang intermittently (approximately 1 in 3 runs) after prefill. All tensor-parallel ranks become stuck at a `torch.cuda.streams.synchronize()` call due to a CUDA-event deadlock in the upstream SGLang overlap scheduler (see https://github.com/sgl-project/sglang/issues/26454). **Workaround:** Launch the SGLang worker with `--disable-overlap-schedule`. This avoids the deadlock but may reduce scheduling throughput.

<span className="dynref-badge dynref-badge--blue">SGLang</span> **DeepSeek V4 Unsupported on SGLang:** The SGLang backend shipped in v1.2.0 (SGLang 0.5.11) does not support DeepSeek V4 models; in this release DeepSeek V4 is generally available only on the vLLM backend (vLLM 0.20.1). **Workaround:** Run DeepSeek V4 on the vLLM backend, or use the separate experimental SGLang images at https://github.com/ai-dynamo/dynamo/releases/tag/v1.2.0-deepseek-v4-dev.3. SGLang DeepSeek V4 support is planned for a future release.

<span className="dynref-badge dynref-badge--blue">TRT-LLM</span> **Multimodal Disagg Decode Tensor Failure:** When running multimodal disaggregated serving (prefill/decode) with the TensorRT-LLM backend on Kubernetes, the decode worker crashes because it cannot access shared-tensor handles (e.g. multimodal embedding and MRoPE position tensors stored in `/dev/shm`) that were created locally by the prefill worker in a separate pod. Text-only disaggregated serving is unaffected because KV transfer uses NIXL/EFA, but multimodal embedding and MRoPE tensors are passed via local shared-memory references that are not visible across pods. This is a TensorRT-LLM backend limitation where the disaggregated path assumes local-process visibility for multimodal tensor artifacts. **Workaround:** No workaround is available yet.

<span className="dynref-badge dynref-badge--blue">Multimodal</span> **Wan2.2 Video Compiled-Path Crash:** Wan2.2 video generation (Wan-AI/Wan2.1-T2V-1.3B-Diffusers) runs in eager mode only. On the `torch.compile` path the vLLM-Omni diffusion worker crashes with a CUDA illegal memory access during the transformer cross-attention forward pass, because `WanSelfAttention.forward` mutates internal module state in a way that is incompatible with `torch.compile`. The root cause is upstream. **Workaround:** The v1.2.0 video launchers set `--enforce-eager` by default to avoid the crash; keep that flag set. The compiled path remains broken pending an upstream vLLM-Omni fix.

<span className="dynref-badge dynref-badge--blue">KVBM</span> **TRT-LLM KVBM RequestData AttributeError:** All TensorRT-LLM × KV Block Manager container tests fail with `AttributeError: 'RequestData' object has no attribute 'block_hashes'` at `kvbm_connector_leader.py:138`. The failure is 100% reproducible across both H100 and GB200 (aarch64) hardware and affects every KVBM test configuration (aggregated, disaggregated, offload filtering). The root cause is an API attribute drift in the TensorRT-LLM `RequestData` class between upstream release candidates; the Dynamo KVBM connector expects a `block_hashes` attribute that was removed or renamed in the bundled TRT-LLM version. A fix is expected in a future release. **Workaround:** No workaround is available yet.

<span className="dynref-badge dynref-badge--blue">Planner</span> **Scale-Up Gang Roll Strands Planner:** When the Planner issues a latency-mode prefill or decode scale-up in a disaggregated topology (optimization_target=sla, enable_throughput_scaling=True), the resulting DGD patch triggers a full Grove pod-gang roll. All pods are replaced, breaking active connections (observed ~86% request error rate during the roll) and resetting the Planner's in-memory state. After the roll, new workers report zero traffic (wall_time=0.0), the regression model cannot fit, and the throughput scaler enters a permanent model_not_ready hold, leaving the Planner stranded at its post-roll worker count with no further scaling decisions possible. The root cause is non-deterministic PodCliqueSet hash ordering in Grove, which interprets a metadata-only patch as a full topology change. A fix (PodCliqueSet hash stabilization) has been merged upstream in Grove but is not yet included in a tagged Grove release consumed by Dynamo. **Workaround:** No workaround is available yet.

<span className="dynref-badge dynref-badge--blue">Planner</span> **SLA Load Scaler Stuck:** Under certain workloads the Planner's SLA-based load scaler remains stuck in an `insufficient_data` state because the decode regression model lacks noise tolerance for non-relaxable coefficients. This is a follow-up to a partially addressed issue where only one of two deadlock paths was resolved; the remaining path (decode regression noise tolerance) can prevent the scaler from advancing past its initial state, leaving autoscaling decisions stalled. Root cause is identified in the Planner regression-model code but the fix is deferred to a future release. **Workaround:** No workaround is available yet.

<span className="dynref-badge dynref-badge--blue">Recipes</span> **GPT-OSS 120B GB200 Crash:** When deploying the `gpt-oss-120b-agg` recipe on GB200 systems, TRT-LLM automatically selects the DeepEP communication path, which triggers a `cudaErrorIllegalAddress` in the `intranode_combine` kernel (FmhaAutoTuner). The root cause is an upstream TRT-LLM defect where newer releases (rc11/rc12) incorrectly auto-select DeepEP instead of the working AllGather strategy. **Workaround:** Set `TRTLLM_FORCE_COMM_METHOD=ALLGATHER` in the deployment configuration to bypass the broken DeepEP path on GB200.

<span className="dynref-badge dynref-badge--gray">v1.2.1</span> **SGLang ModelExpress peer-to-peer:** SGLang ModelExpress peer-to-peer transfer is not included in this release; the bundled SGLang 0.5.11 runtime does not carry the required upstream support.

</Accordion>

<a id="v110"></a>

<Accordion title={`v1.1.0 — ${RELEASE_STATS["v1.1.0"].knownIssues} known issues`}>

### NIXL

#### TRT-LLM and vLLM on NIXL `v0.10.1` Missing EFA Fixes

TRT-LLM and vLLM ship NIXL `0.10.1`, missing two Libfabric/EFA fixes in NIXL `1.0.1`: an endpoint-thread-safety mutex ([nixl#1457](https://github.com/ai-dynamo/nixl/pull/1457)), without which concurrent I/O can crash the worker, and a notification-override fix ([nixl#1433](https://github.com/ai-dynamo/nixl/pull/1433)), without which reposted transfers can corrupt the KV cache. Dynamo v1.1.1 will upgrade TRT-LLM and vLLM to NIXL `v1.0.1`.

> **Workaround:** None for v1.1.0. Fix lands in v1.1.1 with the NIXL `v1.0.1` bump.

### Planner

#### SLA Mode Throughput-Tick Ignores Decode-Side ITL Violations

Under `optimization_target=sla` with default scaling settings, the 180 s throughput-tick decouples scaling decisions from the latency signal. Prefill never scales above 1 replica because `demand_rps` is capped under HTTP backpressure; decode never fires its ITL-violation check because `find_best_engine_decode_rps` clamps the returned ITL to ≤ target by construction. In QA, decode hit a 16% client `ReadTimeout` rate at the 50 ms ITL target while the planner's reported `est_itl` stayed flat. Prefill-side fix shipped in RC10 (#8861, cherry-pick #8956); decode-side fix is deferred.

> **Workaround:** Enable `enable_load_scaling=True` (the README's "advanced" example) so the reactive 5 s load-tick triggers prefill scale-up based on `queued_prefill_tokens`. For decode, pre-provision sufficient `decode.replicas` for peak load until the fix lands.

#### Latency-Mode Prefill Scale-Up Triggers Grove Gang Roll

On `environment=kubernetes` disagg DGDs with `optimization_target=latency`, planner scale-up patches trigger a Grove full-gang roll that kills and recreates every service in the DGD. The post-roll planner observes one prefill engine and short-circuits its scale-down gate, bricking the loop for the lifetime of the DGD. Throughput mode is unaffected. Tracked as Grove #566 — Grove-side fix.

> **Workaround:** Use `optimization_target=throughput` or pre-provision prefill replicas at the expected peak count.

#### GlobalPlanner Endpoint Health Race

GlobalPlanner can fail to register endpoint health on first reconcile when multiple pool workers come up concurrently. The connector now waits for pool workers ([#8702](https://github.com/ai-dynamo/dynamo/pull/8702), cherry-pick of [#8694](https://github.com/ai-dynamo/dynamo/pull/8694)) and awaits endpoints concurrently ([#8692](https://github.com/ai-dynamo/dynamo/pull/8692), cherry-pick of [#8682](https://github.com/ai-dynamo/dynamo/pull/8682)), but residual races can still surface as a `not ready` status until the next reconcile.

> **Workaround:** Wait for the next reconcile cycle (typically 30 s) or trigger a manual reconcile by patching the DGDR.

#### Multi-DGD GlobalPlanner Scaling Edge Case

Under multi-DGD configurations with GlobalPlanner, readiness gates can transiently report not-ready when one DGD is mid-rollout while a sibling DGD is being scaled. The primary fix landed in [#8514](https://github.com/ai-dynamo/dynamo/pull/8514) (cherry-pick of [#8482](https://github.com/ai-dynamo/dynamo/pull/8482)) but a residual edge case remains.

> **Workaround:** Stagger DGDR rollouts when scaling sibling deployments under a single GlobalPlanner.

### TensorRT-LLM

#### Dynamic Default `max_tokens` Not Effective — Responses Capped at 32 Tokens

The dynamic-default `max_tokens` path for the TensorRT-LLM backend ([#5152](https://github.com/ai-dynamo/dynamo/pull/5152)) is not effective in the released image. When the client omits `max_tokens` from the OpenAI request, the handler should compute `dynamic_default = max(1, max_seq_len - input_length)`, but in practice requests still produce exactly 32 completion tokens with `finish_reason="length"` — identical to the pre-PR behavior.

> **Workaround:** Pass `max_seq_length` in the worker config or set `max_tokens` explicitly per request.

#### Scheduler Deadlock with KV Cache Reuse + Chunked Prefill ([TRT-LLM #13318](https://github.com/NVIDIA/TensorRT-LLM/issues/13318))

Dynamo + TRT-LLM servers hit a scheduler deadlock and crash roughly every 30 minutes when KV cache reuse is combined with chunked prefill. Root cause is a token-accounting bug in TRT-LLM's `microBatchScheduler` that hangs the event loop. v1.1.0 ships TRT-LLM 1.3.0rc11; the fix ([TRT-LLM #12976](https://github.com/NVIDIA/TensorRT-LLM/pull/12976)) is merged upstream and lands in rc13. A v1.1.x bump to rc13 is under consideration.

> **Workaround:** Disable KV cache reuse or chunked prefill until the rc13 bump lands.

#### Qwen3‑235B‑A22B‑FP8 CuTe Experimental NotImplementedError on Blackwell *(carryover from v1.0.0)*

Deploying the `qwen3-235b-a22b-fp8` recipes (both agg and disagg) on GB200/Blackwell still fails at runtime with `NotImplementedError: CuTe Experimental module is only supported on Cuda toolkit 13.1 and above!`. Caused by a packaging mismatch in the container image: the bundled `nvidia-cutlass-dsl==4.3.4` wheel is the pre-CUDA-13.1 variant that stubs out `cutlass.cute.experimental`, while the image itself ships CUDA 13.1 and TRT‑LLM's Blackwell FP8 GEMM path requires `cute.experimental` to be functional.

> **Workaround:** Use the GB200-supported recipe variants until the container packaging is realigned.

#### TRT-LLM Disaggregated Multimodal Path Edge Cases

The TRT-LLM disaggregated embeddings/prefill/decode path has had multiple fixes land in v1.1.0 (#6726, #6810, #6840, #6920, #6924) but specific model+config combinations can still raise input-shape errors because the LLM API does not accept the token IDs + multimodal embeddings tuple for all model classes.

> **Workaround:** Use aggregated mode for affected TRT-LLM multimodal workloads.

#### `tensorrt_llm` ModuleNotFoundError on Bare Imports *(carryover from v0.5.0)*

Importing TRT-LLM-backed Python entry points outside the documented worker launch path can raise `ModuleNotFoundError: No module named 'tensorrt_llm'`. Long-standing carryover from v0.5.0; does not affect supported worker launch scripts, which set the import path correctly before invoking `dynamo.trtllm`.

> **Workaround:** Use the documented TRT-LLM worker launch scripts; do not import `dynamo.trtllm` directly from a bare Python REPL inside the container.

### vLLM Omni / Diffusion

#### `disagg_omni_glm_image` Crashes on Startup

The vLLM disaggregated GLM-Image flow fails at Stage 0 with `Value error, The checkpoint you are trying to load has model type 'glm_image' but Transformers does not recognize this architecture` because the runtime image bundles a `transformers` version that predates `glm_image` support. Stage 0 dies before `/v1/models` becomes healthy and the diffusion stage later fails handshake (exit code 143).

> **Workaround:** Install `transformers>=5.0` inside the container before launching the GLM-Image flow. A docs note has been added; a packaging fix is planned for the next image refresh.

#### `vllm_omni` Missing from ARM64 Image — All Omni Tests Fail on GB200

The `vllm-runtime` ARM64 image does not include the `vllm_omni` module, so all Omni test cases fail on GB200 / arm64. Deferred from the v1.1.0 fix scope per QA.

> **Workaround:** Run vLLM Omni workloads on x86_64 hardware, or install `vllm_omni` manually inside the ARM64 container.

### GMS

#### Disagg Prefill Worker Sleep Fails After Inference

In a disaggregated vLLM deployment with GMS and `--enable-sleep-mode`, `/engine/sleep` on the prefill worker fails after any inference request. The `NixlConnector` leaves KV transfer state that prevents `pause_scheduler` from resetting the cache, and the worker becomes unresponsive (subsequent requests fail with `no instances found`). Decode worker sleep/wake is unaffected.

> **Workaround:** Do not call `/engine/sleep` on prefill workers in disaggregated GMS deployments. Use decode-side sleep only.

#### GMS Failover Not Supported for Disaggregated Serving

The operator-managed GMS failover API ([#8157](https://github.com/ai-dynamo/dynamo/pull/8157)) currently targets aggregated single-engine active/standby pairs. Failover is not yet supported for disaggregated serving topologies, and also fails when DRA-managed and non-DRA workloads co-exist on the same GPU.

> **Workaround:** Use GMS failover only with aggregated deployments where all workloads on a shared GPU use a consistent device-allocation mode.

### KVBM

#### CPU/Disk to GPU Reload Never Triggers for Preempted Requests

The KVBM onboard path (CPU/Disk → GPU reload) does not trigger for preempted requests. Root-caused to an upstream vLLM scheduler bug, not a Dynamo regression.

> **Workaround:** None for v1.1.0; tracking the upstream vLLM fix.

#### NUMA-Aware Pinned Memory Fails on Multi-Socket Systems

KVBM's NUMA worker pool relies on first-touch placement via `cudaHostAlloc()`, but CUDA does not honor per-thread CPU affinity for memory placement. On GB200 NVL4, all pinned memory lands on NUMA node 0, so GPUs 2 and 3 see suboptimal access latency. Does not reproduce on H100. Fix is to call `mbind()` after `cudaHostAlloc()`.

> **Workaround:** Wrap the worker process with `numactl --membind=N --cpunodebind=N` to set process-level NUMA policy, which CUDA does honor.

#### PyO3 Panic in `slot.rs` on TRT-LLM

A PyO3 panic fires in `slot.rs` (`next_position > device_blocks`) under KVBM with the TRT-LLM backend. Deferred from v1.1.0 fix scope.

> **Workaround:** None for v1.1.0; affected configurations should disable KVBM with `DYN_KVBM_ENABLE=0`.

#### NCCL Window-Buffer Init Fails on GB200 with CUDA 13

KVBM MLA on TRT-LLM fails NCCL window-buffer initialization on GB200 with CUDA 13. Failure is inside the TRT-LLM library, not Dynamo source. Deferred from v1.1.0 fix scope.

> **Workaround:** Use a non-MLA configuration or run on CUDA 12 hardware until the TRT-LLM-side fix lands.

#### KVBM Performance vs. Disabled Baseline *(carryover from v1.0.0)*

KVBM end-to-end performance with offload enabled can still trail the KVBM-disabled baseline on certain workloads. Active investigation across SGLang, TRT-LLM, and vLLM backends; v1.1.0 ships scheduler-aware offload sizing, KV-events on TRT-LLM, and event throughput improvements, but KVBM is not yet a default-on feature.

> **Workaround:** Benchmark KVBM on/off for your workload before enabling in production. Default disabled.

### Snapshot

#### Snapshot + GMS Combination Disabled in Admission

The Operator admission webhook explicitly rejects DGDs that combine ModelExpress snapshots with GMS storage. Enforced in [#8688](https://github.com/ai-dynamo/dynamo/pull/8688) (cherry-pick of [#8675](https://github.com/ai-dynamo/dynamo/pull/8675)). This is intentional pending design alignment between the snapshot lifecycle and the GMS attachment model.

> **Workaround:** Use one or the other for v1.1.0; combined support is targeted for a follow-up release.

</Accordion>

<a id="v100"></a>

<Accordion title={`v1.0.0 — ${RELEASE_STATS["v1.0.0"].knownIssues} known issues`}>

### DynamoGraphDeploymentRequest (Preview in v1.0.0)

#### Planner With Empty Defaults Fails on Non-AIC-Supported Model/Hardware

Applying a DGDR with `features.planner: {}` (empty defaults) on a model/hardware combination not supported by AIConfigurator causes the profiling job to fail with `ValueError: Throughput-based planner scaling requires AIC support`. The default planner config assumes throughput scaling with rapid in-depth sweeping, which requires AIC support. The Dynamo profiler validation raises a hard error before AIC is called, even though AIC PR#516 added the backend-side fix.

> **Workaround:** Set `features.planner: {pre_deployment_sweeping_mode: thorough}` to bypass the AIC support gate check.

#### Profiler Rejects Valid SLA Combination

Specifying both `optimizationType` and `ttft`/`itl` SLA targets on a `DynamoGraphDeploymentRequest` triggers a Pydantic validation error because the schema treats them as mutually exclusive. The `optimizationType` field is not yet implemented in Dynamo 1.0.0, and any CRDs or manifests that reference it will fail validation. Users who upgrade from earlier versions with existing DGDR specs that include `optimizationType` alongside latency targets will see immediate admission errors.

> **Workaround:** Remove the `optimizationType` field from SLA specifications. Use only `e2eLatency` or the `ttft`/`itl` pair (which must be specified together) — these two modes are mutually exclusive.

#### Interpolation Does Not Propagate Tolerations

Tolerations defined in `overrides.dgd` on a `DynamoGraphDeploymentRequest` are not propagated to candidate `DynamoGraphDeployments` created during the interpolation phase of profiling. This causes worker pods to remain in `Pending` state on clusters with tainted nodes, because the generated deployments lack the required tolerations to schedule onto those nodes. PR [#7226](https://github.com/ai-dynamo/dynamo/pull/7226) moved override application to before the interpolation step, but the fix is incomplete for all override paths and has been reopened. A complete fix is pending for a patch release.

> **Workaround:** Manually add the required tolerations directly to each generated `DynamoGraphDeployment` after interpolation completes, or remove taints from target nodes during profiling.

#### Thorough Profiler Generates Infeasible TP=1 for MoE Models

The profiler's memory estimation does not account for WideEP communication buffers used by Mixture-of-Experts models, causing it to generate TP=1 configurations that are guaranteed to OOM at runtime. When the thorough profiler enumerates candidate configurations, it underestimates peak memory for MoE architectures, and the resulting deployment crashes immediately upon loading the model.

> **Workaround:** Manually reduce `kv_cache_ratio` to approximately 0.75 in the profiler configuration to reserve headroom for WideEP buffers, or exclude TP=1 from the candidate search space by setting a minimum tensor parallelism degree.

#### Infeasible SLA Targets Silently Accepted

When a user specifies SLA targets (TTFT, ITL, or E2E latency) that cannot be met by any profiled configuration, the profiler logs a warning but does not surface it as a Kubernetes condition on the `DynamoGraphDeploymentRequest` status. Operators monitoring the DGDR via `kubectl` or cluster dashboards will see no indication that the requested SLAs are unachievable, leading to deployments that run but never meet their performance objectives. This issue has been moved to the backlog and will not be fixed in 1.0.0.

> **Workaround:** After profiling completes, manually inspect profiler pod logs for warnings containing "infeasible" or "no valid configuration" to verify that the requested SLA targets are achievable.

### Multimodal

#### TRT-LLM Disaggregated Multimodal Raises AttributeError

Running the disaggregated embeddings/prefill/decode pipeline (`diagg_e_pd.sh`) with TRT-LLM on multimodal models raises `AttributeError: 'NoneType' object has no attribute 'keys'` during input preprocessing. The root cause is that TRT-LLM does not support the token IDs and multimodal embeddings path in its LLM API; the preprocessor must fall back to passing a text prompt via `default_multimodal_input_loader` for the embeddings case. A fix was merged ([#6840](https://github.com/ai-dynamo/dynamo/pull/6840)) and cherry-picked as [#6920](https://github.com/ai-dynamo/dynamo/pull/6920) in RC6, but the fix regressed and the issue persists in the v1.0.0 release.

> **Workaround:** Use aggregated mode instead of disaggregated embeddings/prefill/decode for TRT-LLM multimodal workloads. A corrected fix is planned for a follow-up patch release.

#### Wan2.1 Video Diffusion Requires Manual imageio Install

Deploying `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` for text-to-video generation fails with `ModuleNotFoundError: No module named 'imageio'`. The `imageio` package is intentionally excluded from the TRT-LLM runtime container to reduce image size, as video generation is an experimental feature. This is documented in `docs/backends/trtllm/trtllm-video-diffusion.md`.

> **Workaround:** Install the package manually inside the container: `pip install imageio imageio-ffmpeg`.

#### Embeddings Cache with TensorRT-LLM and enable_block_reuse

Deploying a TensorRT-LLM multimodal workflow with Embeddings Cache and `enable_block_reuse: true` is not supported due to limitations in the backend. This will be supported in upcoming releases.

> **Workaround:** Use Embeddings Cache with `enable_block_reuse: false`. All existing recipes, benchmarks, and guides already reflect this configuration.

### Dynamo Snapshot

#### Snapshot Restore Fails on AKS for vLLM

Snapshot restore of vLLM workers on AKS does not fully reinitialize model state. A single restored worker appears healthy and passes readiness checks but returns empty responses with no generated tokens. Restoring multiple workers simultaneously can hang, causing inference requests to time out. This issue has only been observed on AKS.

> **Workaround:** No workaround available. Fix planned for a follow-up patch release.

### KVBM

#### Pinned Memory Allocation Failure on Blackwell GPUs

KVBM initialization may fail on Blackwell GPUs (GB200, B100, B200) with `CUDA_ERROR_INVALID_VALUE` when allocating pinned host memory. The root cause is that the `PinnedAllocator` was hardcoded to `device_id` 0 instead of using the actual device ID, which causes NUMA binding to select the wrong memory node. A partial fix ([#6809](https://github.com/ai-dynamo/dynamo/pull/6809)) corrects the device ID in the allocator, but some Blackwell configurations may still encounter initialization failures depending on the NUMA topology.

> **Workaround:** Ensure `CUDA_VISIBLE_DEVICES` is set to expose only the intended GPUs, and verify that the NUMA node assignment matches the GPU topology.

#### Performance Degradation When KVBM Is Enabled

Enabling KVBM may degrade inference performance compared to running without it — observed in vLLM disaggregated mode and TensorRT-LLM aggregated mode. KVBM is now enabled by default (#5602), so users may see lower throughput out of the box. The overhead comes from KV cache block management and transfer coordination, which adds latency to each request even when KV cache reuse rates are low.

> **Workaround:** Disable KVBM by unsetting `DYN_KVBM_ENABLE` if KV cache sharing is not needed for your workload.

### SGLang

#### HiCache NIXL Storage Backend Crash on Init

SGLang HiCache with `--hicache-storage-backend nixl` crashes during scheduler initialization with `TypeError: expected str, bytes or os.PathLike object, not MHATokenToKVPoolHost`. The `HiCacheNixl` backend passes the memory pool host object where a file path string is expected. This is an upstream SGLang bug, fixed in [sgl-project/sglang#19517](https://github.com/sgl-project/sglang/pull/19517) but not yet included in the SGLang version pinned by Dynamo 1.0.0.

> **Workaround:** Use a different HiCache storage backend (e.g., `disk`). HiCache works correctly with non-NIXL backends.

#### SGLang DSR1 Recipe Model Loading from PVC Failure

Deploying the SGLang DSR1 recipe or using it as a base config in the SLA profiler may fail because the model-download script downloads the model into a non-standard HuggingFace directory that ModelExpress cannot load, causing prefill and decode workers to enter CrashLoopBackOff.

> **Workaround:** (1) Download the HF model into a standard HF directory and set `HF_HOME` to the PVC-mounted path, (2) update `--model-path` to point at the directory containing the downloaded HF cache (not supported for SLA profiler), or (3) provide `HF_TOKEN` so the model can be downloaded directly.

### TensorRT-LLM

#### Qwen3‑235B‑A22B‑FP8 fails with CuTe Experimental NotImplementedError on Blackwell

Deploying the `qwen3-235b-a22b-fp8` recipes (both agg and disagg) on GB200/Blackwell fails at runtime with: `NotImplementedError: CuTe Experimental module is only supported on Cuda toolkit 13.1 and above!`

> **Workaround:** This is caused by a packaging mismatch in the container image: the `nvidia-cutlass-dsl==4.3.4` wheel baked into the image is the CUDA \< 13.1 variant that stubs out `cutlass.cute.experimental` by unconditionally raising `NotImplementedError`, while the image itself ships CUDA 13.1 and TensorRT‑LLM’s Blackwell FP8 GEMM path (`cute_dsl_fp8_gemm_blackwell`) requires `cute.experimental` to be functional

</Accordion>

## Known Artifact Issues

| Version | Artifact | Issue | Status |
| :---- | :---- | :---- | :---- |
| v0.9.0 | dynamo-platform-0.9.0 | Helm chart sets operator image to 0.7.1 instead of 0.9.0. | Fixed in v0.9.0.post1 |
| v0.8.1 | vllm-runtime:0.8.1-cuda13 | Container fails to launch. | Known issue |
| v0.8.1 | sglang-runtime:0.8.1-cuda13, vllm-runtime:0.8.1-cuda13 | Multimodality not expected to work on ARM64. Works on AMD64. | Known limitation |
| v0.8.0 | sglang-runtime:0.8.0-cuda13 | CuDNN installation issue caused PyTorch v2.9.1 compatibility problems with nn.Conv3d — performance degradation and excessive memory usage in multimodal workloads. | Fixed in v0.8.1 (#5461) |
