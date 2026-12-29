---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Compatibility
subtitle: Hardware, platform, feature, and mixed-version support for Dynamo
slug: reference/compatibility
---

import { ReferenceStyles } from "@/components/ReferenceStyles";
import { CompatibilityHero } from "@/components/CompatibilityHero";
import { FeatureHeatmap } from "@/components/FeatureHeatmap";
import { FeatureInteractions } from "@/components/FeatureInteractions";
import { ReleaseSupportMatrix } from "@/components/ReleaseSupportMatrix";
import { DeploymentPathSwitch } from "@/components/DeploymentPathSwitch";

<DeploymentPathSwitch />

<ReferenceStyles />

<CompatibilityHero />

The card above covers one release at a time. To compare CUDA toolkit and minimum driver requirements across releases per backend, jump to the [Release Support Matrix](#release-support-matrix) at the bottom of this page. For extended driver compatibility beyond the listed minimums, including forward compatibility and `cuda-compat` packages, see the [CUDA Compatibility documentation](https://docs.nvidia.com/deploy/cuda-compatibility/latest/).

<Note>
See [Release Artifacts](release-artifacts.mdx) for the full artifact inventory — container images, wheels, Helm charts, and crates — [Local Installation](../../cli/installation/install-dynamo.mdx) for host OS and architecture requirements, and [Model Early Access Builds](model-early-access-builds.mdx) for per-model early access container builds. For backend-specific runtime workarounds — including the local `docker run --network host` hang first reported on Amazon Linux 2023 — see [TensorRT-LLM Known Issues](../../developer-guide/knowledge-base/modular-components/backends/tensorrt-llm/known-issues.md).
</Note>

## Mixed-Version Compatibility

Dynamo supports mixed-version operation between frontends and workers across an N-2 window: the current release and the two immediately previous release lines. Any frontend and worker combination within that window is supported in both age directions. For example, a current frontend can serve workers from either previous release, and a frontend from either previous release can serve current workers.

A single frontend can discover worker generations from multiple supported releases for the same logical deployment. N-3 and older combinations are unsupported unless a narrower exception is explicitly documented. An explicitly enabled feature may also reject a mixed-version combination when its semantics cannot be represented safely by the other version.

This guarantee covers the frontend-to-worker discovery metadata and wire protocols owned by Dynamo. It does not establish a compatibility window for direct worker-to-worker protocols, such as prefill-to-decode communication.

### SGLang 1.5.x Embedding Workers

Dynamo 1.4.x and 1.5.x SGLang embedding workers register a generation-shaped payload for active health checks by default. The embedding handler requires `model` and `input`, so the default canary fails when active health checks are enabled and can prevent the worker from becoming ready. This affects both same-version and mixed-version deployments, regardless of the frontend version. The N-2 compatibility matrix exposed the issue.

When active health checks are enabled (`DYN_HEALTH_CHECK_ENABLED=true`), set `DYN_HEALTH_CHECK_PAYLOAD` to an embedding request in the worker configuration of the [DynamoGraphDeployment](../kubernetes-api/dynamo-graph-deployment.mdx) (DGD). Use the worker's served model name and a text input. Active checks are disabled by default in the runtime, but the Operator enables them by default for workers with runtime version 1.5.0 or later. See [Active Worker Health Checks](../../developer-guide/knowledge-base/concepts/observability-architecture.md#active-worker-health-checks). The Operator does not supply the payload override automatically.

The following DGD fragment shows the setting for an embedding worker. Merge the `env` entry into the worker's existing `main` container and replace `your-model` with its served model name:

```yaml
spec:
  components:
    - name: decode
      podTemplate:
        spec:
          containers:
            - name: main
              env:
                - name: DYN_HEALTH_CHECK_PAYLOAD
                  value: '{"model":"your-model","input":"Test"}'
```

The environment variable can also be supplied through `valueFrom` or `envFrom`. The `--health-check-payload` CLI flag is not honored by 1.5.x SGLang embedding workers; use `DYN_HEALTH_CHECK_PAYLOAD` instead. Keep an existing custom payload if it already contains a compatible embedding request. This requirement applies to Dynamo 1.4.x and 1.5.x SGLang embedding workers, not to chat workers. For 1.4.x workers, it applies only when you explicitly enable active health checks with `DYN_HEALTH_CHECK_ENABLED=true`, because the Operator leaves active checks disabled for runtime versions before 1.5.0.

The fix is included in the [1.6.0 release branch](https://github.com/ai-dynamo/dynamo/tree/release/1.6.0) and is targeted for Dynamo 1.6.0. It registers an embedding-shaped `SglangEmbeddingHealthCheckPayload` by default, so workers with this fix do not need the override for this issue.

### Rolling Update Behavior

In Kubernetes deployments, worker spec changes during a rolling update create generation-specific Dynamo runtime namespaces (service-discovery scopes, not Kubernetes namespaces). The frontend watches the deployment's base runtime namespace prefix, so it can discover overlapping generations without allowing direct worker-to-worker communication across those generations. In a disaggregated deployment, prefill and decode workers in the same generation share one runtime namespace and remain isolated from other generations.

The frontend excludes incomplete or unready namespaces from routing. When multiple ready WorkerSets are available, it selects a WorkerSet at random with weight proportional to its worker count, then applies the configured routing policy within that WorkerSet.

Worker count is a capacity approximation, not a measurement of end-to-end serving capacity. Selection between WorkerSets also does not provide request stickiness.

## Feature Support

<FeatureHeatmap />

### Per-Backend Detail

<Tabs>
  <Tab title="vLLM">

vLLM offers the broadest feature coverage in Dynamo, with full support for disaggregated serving, KV-aware routing, LoRA adapters, and multimodal inference including video and audio.

*Source: [vLLM backend overview](../../developer-guide/knowledge-base/modular-components/backends/vllm/overview.md)*

| Feature                   | Supported? | Notes                                                                                                                                        |
| :------------------------ | :--------: | :------------------------------------------------------------------------------------------------------------------------------------------- |
| **Disaggregated Serving** | <span className="dynref-badge dynref-badge--green">✓</span> | Prefill/decode separation with NIXL KV transfer                                                                                              |
| **KV-Aware Routing**      | <span className="dynref-badge dynref-badge--green">✓</span> |                                                                                                                                              |
| **SLA-Based Planner**     | <span className="dynref-badge dynref-badge--green">✓</span> |                                                                                                                                              |
| **Multimodal**            | <span className="dynref-badge dynref-badge--green">✓</span> | Image + video; audio experimental (Qwen2-Audio). With KV-aware routing, exact image routing and model-specific video routing on documented paths ([Source](../../use-cases/image-understanding/vlm-performance-optimization/multimodal-kv-routing.md)) |
| **Request Migration**     | <span className="dynref-badge dynref-badge--green">✓</span> |                                                                                                                                              |
| **Request Cancellation**  | <span className="dynref-badge dynref-badge--green">✓</span> |                                                                                                                                              |
| **LoRA**                  | <span className="dynref-badge dynref-badge--green">✓</span> | Dynamic load/unload; KV-aware routing supports adapter affinity                                                                              |
| **Tool Calling**          | <span className="dynref-badge dynref-badge--green">✓</span> |                                                                                                                                              |
| **Speculative Decoding**  | <span className="dynref-badge dynref-badge--green">✓</span> | Eagle3 ([Source](../../developer-guide/additional-resources/speculative-decoding/overview.mdx))                                                                                                                 |
| **GPU Memory Service** | <span className="dynref-badge dynref-badge--green">✓</span> | Weights and KV; upstream integration remains in progress |
| **Shadow Engine Failover** | <span className="dynref-badge dynref-badge--amber">!</span> | Software-process failover only; no KV-cache reuse or hardware fault tolerance |
| **[Dynamo Snapshot API](../kubernetes-api/full-api-reference.mdx#componentcheckpointconfig)** | <span className="dynref-badge dynref-badge--amber">!</span> | Single-node single- and multi-GPU supported; multinode remains in progress |

  </Tab>
  <Tab title="SGLang">

SGLang is optimized for high-throughput serving with fast primitives, providing robust support for disaggregated serving, KV-aware routing, and request migration.

*Source: [SGLang backend overview](../../developer-guide/knowledge-base/modular-components/backends/sglang/overview.md)*

| Feature                   | Supported? | Notes                                                                                                                                 |
| :------------------------ | :--------: | :------------------------------------------------------------------------------------------------------------------------------------ |
| **Disaggregated Serving** | <span className="dynref-badge dynref-badge--green">✓</span> |                                                                                                                                       |
| **KV-Aware Routing**      | <span className="dynref-badge dynref-badge--green">✓</span> |                                                                                                                                       |
| **SLA-Based Planner**     | <span className="dynref-badge dynref-badge--green">✓</span> |                                                                                                                                       |
| **Multimodal**            | <span className="dynref-badge dynref-badge--green">✓</span> | Image + video. KV-aware routing supported on Dynamo's SGLang image; a custom build without the hash-forwarding patch falls back to text-prefix routing. Disagg patterns: EPD, E/PD, E/P/D (not traditional EP/D) ([Source](../../developer-guide/knowledge-base/modular-components/backends/multimodal.mdx)) |
| **Request Migration**     | <span className="dynref-badge dynref-badge--green">✓</span> |                                                                                                                                       |
| **Request Cancellation**  | <span className="dynref-badge dynref-badge--wip">WIP</span> | Remote-prefill-phase cancellation not supported in disaggregated mode ([Source](../../developer-guide/knowledge-base/modular-components/backends/sglang/overview.md))                                       |
| **LoRA** | <span className="dynref-badge dynref-badge--amber">Experimental</span> | Dynamic loading, discovery, and aggregated inference are validated. Unloading and disaggregated inference lack end-to-end validation. |
| **Tool Calling**          | <span className="dynref-badge dynref-badge--green">✓</span> |                                                                                                                                       |
| **Speculative Decoding**  | <span className="dynref-badge dynref-badge--green">✓</span> |                                                                                                                                       |
| **GPU Memory Service** | <span className="dynref-badge dynref-badge--green">✓</span> | Weights and KV; upstream integration remains in progress |
| **Shadow Engine Failover** | <span className="dynref-badge dynref-badge--wip">WIP</span> | Experimental; no KV-cache reuse or hardware fault tolerance |
| **[Dynamo Snapshot API](../kubernetes-api/full-api-reference.mdx#componentcheckpointconfig)** | <span className="dynref-badge dynref-badge--amber">!</span> | Single-node single- and multi-GPU supported; multinode remains in progress |

  </Tab>
  <Tab title="TensorRT-LLM">

TensorRT-LLM delivers maximum inference performance and optimization, with robust disaggregated serving support.

*Source: [TensorRT-LLM backend overview](../../developer-guide/knowledge-base/modular-components/backends/tensorrt-llm/overview.md)*

| Feature                   | Supported? | Notes                                                                                                                                                                         |
| :------------------------ | :--------: | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Disaggregated Serving** | <span className="dynref-badge dynref-badge--green">✓</span> |                                                                                                                                                                               |
| **KV-Aware Routing**      | <span className="dynref-badge dynref-badge--green">✓</span> |                                                                                                                                                                               |
| **SLA-Based Planner**     | <span className="dynref-badge dynref-badge--green">✓</span> |                                                                                                                                                                               |
| **Multimodal**            | <span className="dynref-badge dynref-badge--green">✓</span> | Image only (URLs + pre-computed embeddings). Disagg: EP/D + E/P/D. With KV-aware routing, via dedicated MM Router Worker (requires KV event publishing) ([Source](../../developer-guide/knowledge-base/modular-components/backends/multimodal.mdx)) |
| **Request Migration**     | <span className="dynref-badge dynref-badge--green">✓</span> | Work in progress with multimodal                                                                                                                                                             |
| **Request Cancellation**  | <span className="dynref-badge dynref-badge--amber">!</span> | Engine temporarily not notified of cancellations — resources for cancelled requests are not freed (known issue)                                                               |
| **LoRA**                  | <span className="dynref-badge dynref-badge--gray">—</span> | Not supported                                                                                                                                                                 |
| **Tool Calling**          | <span className="dynref-badge dynref-badge--green">✓</span> |                                                                                                                                                                               |
| **Speculative Decoding**  | <span className="dynref-badge dynref-badge--green">✓</span> |                                                                                                                                                                               |
| **GPU Memory Service** | <span className="dynref-badge dynref-badge--wip">WIP</span> | Weights only; multinode and upstream integration remain in progress |
| **Shadow Engine Failover** | <span className="dynref-badge dynref-badge--wip">WIP</span> | Experimental; no KV-cache reuse or hardware fault tolerance |
| **[Dynamo Snapshot API](../kubernetes-api/full-api-reference.mdx#componentcheckpointconfig)** | <span className="dynref-badge dynref-badge--wip">WIP</span> | Experimental aggregated text-worker path only |

  </Tab>
</Tabs>

### Feature Interactions

Pairwise feature-by-feature compatibility within each backend. Each cell reports whether the row feature works together with the column feature.

<Tabs>
  <Tab title="vLLM">

<FeatureInteractions backend="vLLM" />

  </Tab>
  <Tab title="SGLang">

<FeatureInteractions backend="SGLang" />

  </Tab>
  <Tab title="TensorRT-LLM">

<FeatureInteractions backend="TensorRT-LLM" />

  </Tab>
</Tabs>


## Release Support Matrix

Every stable release and patch, grouped by minor line — newest first. Expand a line to see each release's backend pins, CUDA toolkit, and minimum driver, ordered CUDA 12 before CUDA 13. Releases predating per-release CUDA tracking are listed with their requirements marked "Not recorded" rather than dropped. Platform previews and model-specific builds are excluded; the notes below call out the ones whose toolkit support differs, and the [Releases (machine-readable)](releases-machine-readable.mdx) page has the full inventory.

<ReleaseSupportMatrix />

{/* driver-floors:begin — generated by scripts/gen_llms_tables.py, do not edit */}

Driver already installed? Read across from your version — each cell is the newest release that backend can run on it. A driver meeting a higher floor also runs everything below it.

| Driver | SGLang | TensorRT-LLM | vLLM |
| --- | --- | --- | --- |
| 570.xx+ | 0.7.1 | None | 0.7.0.post1 |
| 575.xx+ | 1.2.1 | None | 1.2.1 |
| 580.xx+ | 1.8.0 | 1.8.0 | 1.8.0 |

{/* driver-floors:end */}

### Sidecar Protocol Versions

[Sidecar workers](../../developer-guide/knowledge-base/concepts/system-architecture/sidecar-backends.mdx) run the stock engine image, so the engine pins above do not apply to them. Instead, the sidecar and the engine must speak compatible versions of the engine's gRPC contract:

| Engine | Engine gRPC server | Proto package | Rust crate |
|---|---|---|---|
| vLLM | `vllm-rs` | `vllm` (`Inference`, `Control`) | [`vllm-proto`](https://crates.io/crates/vllm-proto) |
| SGLang | Rust server (`SGLANG_RUST_SERVER=1`) | `sglang.api.v1` | [`sglang-api-types`](https://crates.io/crates/sglang-api-types) |
| TensorRT-LLM | OpenEngine | `openengine.v1` | [`openengine`](https://crates.io/crates/openengine) |

The proto crates are versioned independently of engine releases and follow [semantic versioning](https://semver.org/). Because protobuf ignores unknown fields, a sidecar can serve an engine on an older or newer proto version, and a feature added in a newer proto works only when both sides have it. For the proto version an engine release serves, see the engine's release notes: [vLLM](https://github.com/vllm-project/vllm/releases), [SGLang](https://github.com/sgl-project/sglang/releases), and [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM/releases).

Proto version built into each Dynamo sidecar:

| Dynamo | vLLM sidecar | SGLang sidecar | TensorRT-LLM sidecar |
|---|---|---|---|
| main (ToT) | `vllm-proto` 0.7.0 | `sglang-api-types` 0.2.0 (`sglang.api.v1`) | `openengine` 0.2.2 |
| 1.8.0 | `vllm-proto` 0.6.0 | `sglang-api-types` 0.1.1 (`sglang.api.v1`) | `openengine` 0.2.2 |
| 1.7.0 to 1.7.1 | `vllm-proto` 0.6.0 | Vendored `sglang.runtime.v1` (deprecated) | Vendored OpenEngine v0.1.0 |
| 1.6.0 to 1.6.2 | `vllm-proto` 0.3.0 | Vendored `sglang.runtime.v1` (deprecated) | Vendored OpenEngine v0.1.0 |

The sidecars check the engine's version where a feature depends on it. The vLLM sidecar serves multinode DP only from an engine on `vllm-proto` 0.3.0 or later, and sends the reasoning gate, `max_thinking_tokens`, forbidden token sequences, and explicit zero sampling values only to an engine that reports `vllm-proto` 0.6.0 or later. The TensorRT-LLM sidecar reads the engine's `ServerInfo.schema_release` before it enables encoder routing.

Nightly CI tests each sidecar against the engine versions pinned above.

To move a deployment from in-process workers to sidecars, see [Migrate to Sidecar Backends](../../kubernetes/model-deployment/migrate-to-sidecar-backends.md).

{/* llms-tables:begin — generated by scripts/gen_llms_tables.py, do not edit */}
<llms-only>

Current stable release: v1.8.0 (container tag `1.8.0`, wheel version `1.8.0`).

**Backend engine pins per Dynamo release**

| Dynamo | Type | SGLang | TensorRT-LLM | vLLM | NIXL (SGL / TRT / vLLM) | UCX |
| --- | --- | --- | --- | --- | --- | --- |
| main (ToT) | development head | 1.0.0 | 1.4.0rc5 | 0.35.0 | 1.5.2 / 1.5.2 / 1.5.2 | - |
| v1.8.0 | stable | 1.0.0 | 1.4.0rc5 | 0.35.0 | 1.5.2 / 1.5.2 / 1.5.2 | 1.22.x |
| v1.7.1 | patch | 0.5.23 | 1.4.0rc2 | 0.33.0 | 1.5.2 / 1.5.2 / 1.5.0 | 1.22.x |
| v1.7.0 | stable | 0.5.23 | 1.4.0rc2 | 0.33.0 | 1.5.2 / 1.5.2 / 1.5.0 | 1.22.x |
| v1.6.2 | patch | 0.5.21 | 1.3.0rc29 | 0.31.0 | 1.5.0 / 1.3.1 / 1.4.1 | 1.21.x |
| v1.6.1 | patch | 0.5.21 | 1.3.0rc29 | 0.31.0 | 1.5.0 / 1.3.1 / 1.4.1 | 1.21.x |
| v1.6.0 | stable | 0.5.21 | 1.3.0rc29 | 0.31.0 | 1.5.0 / 1.3.1 / 1.4.1 | 1.21.x |
| v1.5.1 | patch | 0.5.18 | 1.3.0rc25 | 0.28.0 | 1.4.0 / 1.3.1 / 1.3.2 | 1.21.x |
| v1.5.0 | stable | 0.5.18 | 1.3.0rc25 | 0.28.0 | 1.4.0 / 1.3.1 / 1.3.2 | 1.21.x |
| v1.4.2 | patch | 0.5.16 | 1.3.0rc22 | 0.26.0 | 1.3.0 / 1.3.1 / 1.3.2 | 1.21.x |
| v1.4.1 | patch | 0.5.16 | 1.3.0rc22 | 0.26.0 | 1.3.0 / 1.3.1 / 1.3.2 | 1.21.x |
| v1.4.0 | stable | 0.5.16 | 1.3.0rc22 | 0.26.0 | 1.3.0 / 1.3.1 / 1.3.2 | 1.21.x |
| v1.3.1 | patch | 0.5.14 | 1.3.0rc19 | 0.23.0 | 1.3.2 / 1.0.1 / 1.1.0 | 1.20.x |
| v1.3.0 | stable | 0.5.14 | 1.3.0rc19 | 0.23.0 | 1.3.0 / 1.0.1 / 1.1.0 | 1.20.x |
| v1.3.0-dev.1 | platform-preview | 0.5.12.post1 | 1.3.0rc17 | 0.22.0 | 1.0.1 / 0.10.1 / 1.1.0 | - |
| v1.2.1 | patch | 0.5.11 | 1.3.0rc14 | 0.20.1 | 1.0.1 / 0.10.1 / 0.10.1 | - |
| v1.2.0 | stable | 0.5.11 | 1.3.0rc14 | 0.20.1 | 1.0.1 / 0.10.1 / 0.10.1 | 1.20.0 |
| v1.2.0-deepseek-v4-dev.3 | model-build | upstream DSv4 preview | - | 0.20.1 | - / - / 0.10.1 | - |
| v1.2.0-deepseek-v4-dev.2 | model-build | upstream DSv4 preview | - | 0.20.0 | - / - / 0.10.1 | - |
| v1.1.1 | patch | 0.5.10.post1 | 1.3.0rc11 | 0.19.0 | 1.0.1 / 0.10.1 / 0.10.1 | - |
| v1.1.0 | stable | 0.5.10.post1 | 1.3.0rc11 | 0.19.0 | 1.0.1 / 0.10.1 / 0.10.1 | 1.20 |
| v1.1.0-dev.3 | platform-preview | 0.5.10.post1 | 1.3.0rc11 | 0.19.0 | 1.0.1 / 0.10.1 / 0.10.1 | - |
| v1.1.0-dev.2 | platform-preview | 0.5.9 | 1.3.0rc9 | 0.19.0 | 1.0.1 / 0.10.1 / 0.10.1 | - |
| v1.1.0-dev.1 | platform-preview | 0.5.9 | 1.3.0rc5.post1 | 0.17.1 | 1.0.1 / 0.10.1 / 0.10.1 | - |
| v1.0.2 | patch | 0.5.9 | 1.3.0rc5.post1 | 0.16.0 | 0.10.1 / 0.10.1 / 0.10.1 | - |
| v1.0.1 | patch | 0.5.9 | 1.3.0rc5.post1 | 0.16.0 | 0.10.1 / 0.10.1 / 0.10.1 | - |
| v1.0.0 | stable | 0.5.9 | 1.3.0rc5.post1 | 0.16.0 | 0.10.1 / 0.10.1 / 0.10.1 | - |
| v0.9.1 | patch | 0.5.8 | 1.3.0rc3 | 0.14.1 | 0.9.0 / 0.9.0 / 0.9.0 | - |
| v0.9.0 | stable | 0.5.8 | 1.3.0rc1 | 0.14.1 | 0.9.0 / 0.9.0 / 0.9.0 | - |
| v0.8.1.post3 | patch | 0.5.6.post2 | 1.2.0rc6.post3 | 0.12.0 | 0.8.0 / 0.8.0 / 0.8.0 | - |
| v0.8.1.post2 | patch | 0.5.6.post2 | 1.2.0rc6.post2 | 0.12.0 | 0.8.0 / 0.8.0 / 0.8.0 | - |
| v0.8.1.post1 | patch | 0.5.6.post2 | 1.2.0rc6.post1 | 0.12.0 | 0.8.0 / 0.8.0 / 0.8.0 | - |
| v0.8.1 | patch | 0.5.6.post2 | 1.2.0rc6.post1 | 0.12.0 | 0.8.0 / 0.8.0 / 0.8.0 | - |
| v0.8.0 | stable | 0.5.6.post2 | 1.2.0rc6.post1 | 0.12.0 | 0.8.0 / 0.8.0 / 0.8.0 | - |
| v0.7.1 | patch | 0.5.4.post3 | 1.2.0rc3 | 0.11.0 | 0.8.0 / 0.8.0 / 0.8.0 | - |
| v0.7.0.post1 | patch | 0.5.4.post3 | 1.2.0rc3 | 0.11.0 | 0.8.0 / 0.8.0 / 0.8.0 | - |
| v0.7.0 | stable | 0.5.4.post3 | 1.2.0rc2 | 0.11.0 | 0.8.0 / 0.8.0 / 0.8.0 | - |
| v0.6.1.post1 | patch | 0.5.3.post2 | 1.1.0rc5 | 0.11.0 | 0.6.0 / 0.6.0 / 0.6.0 | - |
| v0.6.1 | patch | 0.5.3.post2 | 1.1.0rc5 | 0.11.0 | 0.6.0 / 0.6.0 / 0.6.0 | - |
| v0.6.0 | stable | 0.5.3.post2 | 1.1.0rc5 | 0.11.0 | 0.6.0 / 0.6.0 / 0.6.0 | - |

**CUDA toolkit and minimum driver per Dynamo release**

| Dynamo | Backend | CUDA Toolkit | Min Driver | Note |
| --- | --- | --- | --- | --- |
| 1.8.0 | SGLang | 13.0 | 580.xx+ | - |
| 1.8.0 | TensorRT-LLM | 13.4 | 580.xx+ | - |
| 1.8.0 | vLLM | 13.2 | 580.xx+ | - |
| 1.7.1 | SGLang | 13.0 | 580.xx+ | - |
| 1.7.1 | TensorRT-LLM | 13.1 | 580.xx+ | - |
| 1.7.1 | vLLM | 13.0 | 580.xx+ | - |
| 1.7.0 | SGLang | 13.0 | 580.xx+ | - |
| 1.7.0 | TensorRT-LLM | 13.1 | 580.xx+ | - |
| 1.7.0 | vLLM | 13.0 | 580.xx+ | - |
| 1.6.2 | SGLang | 13.0 | 580.xx+ | - |
| 1.6.2 | TensorRT-LLM | 13.1 | 580.xx+ | - |
| 1.6.2 | vLLM | 13.0 | 580.xx+ | - |
| 1.6.1 | SGLang | 13.0 | 580.xx+ | - |
| 1.6.1 | TensorRT-LLM | 13.1 | 580.xx+ | - |
| 1.6.1 | vLLM | 13.0 | 580.xx+ | - |
| 1.6.0 | SGLang | 13.0 | 580.xx+ | - |
| 1.6.0 | TensorRT-LLM | 13.1 | 580.xx+ | - |
| 1.6.0 | vLLM | 13.0 | 580.xx+ | - |
| 1.5.1 | SGLang | 13.0 | 580.xx+ | - |
| 1.5.1 | TensorRT-LLM | 13.1 | 580.xx+ | - |
| 1.5.1 | vLLM | 13.0 | 580.xx+ | - |
| 1.5.0 | SGLang | 13.0 | 580.xx+ | - |
| 1.5.0 | TensorRT-LLM | 13.1 | 580.xx+ | - |
| 1.5.0 | vLLM | 13.0 | 580.xx+ | - |
| 1.4.2 | SGLang | 13.0 | 580.xx+ | - |
| 1.4.2 | TensorRT-LLM | 13.1 | 580.xx+ | - |
| 1.4.2 | vLLM | 13.0 | 580.xx+ | - |
| 1.4.1 | SGLang | 13.0 | 580.xx+ | - |
| 1.4.1 | TensorRT-LLM | 13.1 | 580.xx+ | - |
| 1.4.1 | vLLM | 13.0 | 580.xx+ | - |
| 1.4.0 | SGLang | 13.0 | 580.xx+ | - |
| 1.4.0 | TensorRT-LLM | 13.1 | 580.xx+ | - |
| 1.4.0 | vLLM | 13.0 | 580.xx+ | - |
| 1.3.1 | SGLang | 13.0 | 580.xx+ | - |
| 1.3.1 | TensorRT-LLM | 13.1 | 580.xx+ | - |
| 1.3.1 | vLLM | 13.0 | 580.xx+ | - |
| 1.3.0 | SGLang | 13.0 | 580.xx+ | - |
| 1.3.0 | TensorRT-LLM | 13.1 | 580.xx+ | - |
| 1.3.0 | vLLM | 13.0 | 580.xx+ | - |
| 1.2.1 | SGLang | 12.9 | 575.xx+ | - |
| 1.2.1 | SGLang | 13.0 | 580.xx+ | - |
| 1.2.1 | TensorRT-LLM | 13.1 | 580.xx+ | - |
| 1.2.1 | vLLM | 12.9 | 575.xx+ | - |
| 1.2.1 | vLLM | 13.0 | 580.xx+ | - |
| 1.2.0 | SGLang | 12.9 | 575.xx+ | - |
| 1.2.0 | SGLang | 13.0 | 580.xx+ | - |
| 1.2.0 | TensorRT-LLM | 13.1 | 580.xx+ | - |
| 1.2.0 | vLLM | 12.9 | 575.xx+ | - |
| 1.2.0 | vLLM | 13.0 | 580.xx+ | - |
| 1.1.1 | SGLang | 12.9 | 575.xx+ | - |
| 1.1.1 | SGLang | 13.0 | 580.xx+ | - |
| 1.1.1 | TensorRT-LLM | 13.1 | 580.xx+ | - |
| 1.1.1 | vLLM | 12.9 | 575.xx+ | - |
| 1.1.1 | vLLM | 13.0 | 580.xx+ | - |
| 1.1.0 | SGLang | 12.9 | 575.xx+ | - |
| 1.1.0 | SGLang | 13.0 | 580.xx+ | - |
| 1.1.0 | TensorRT-LLM | 13.1 | 580.xx+ | - |
| 1.1.0 | vLLM | 12.9 | 575.xx+ | - |
| 1.1.0 | vLLM | 13.0 | 580.xx+ | - |
| 1.0.2 | SGLang | 12.9 | 575.xx+ | - |
| 1.0.2 | SGLang | 13.0 | 580.xx+ | - |
| 1.0.2 | TensorRT-LLM | 13.1 | 580.xx+ | - |
| 1.0.2 | vLLM | 12.9 | 575.xx+ | - |
| 1.0.2 | vLLM | 13.0 | 580.xx+ | - |
| 1.0.1 | SGLang | 12.9 | 575.xx+ | - |
| 1.0.1 | SGLang | 13.0 | 580.xx+ | - |
| 1.0.1 | TensorRT-LLM | 13.1 | 580.xx+ | - |
| 1.0.1 | vLLM | 12.9 | 575.xx+ | - |
| 1.0.1 | vLLM | 13.0 | 580.xx+ | - |
| 1.0.0 | SGLang | 12.9 | 575.xx+ | - |
| 1.0.0 | SGLang | 13.0 | 580.xx+ | - |
| 1.0.0 | TensorRT-LLM | 13.1 | 580.xx+ | - |
| 1.0.0 | vLLM | 12.9 | 575.xx+ | - |
| 1.0.0 | vLLM | 13.0 | 580.xx+ | - |
| 0.9.1 | SGLang | 12.9 | 575.xx+ | - |
| 0.9.1 | TensorRT-LLM | 13.0 | 580.xx+ | - |
| 0.9.1 | vLLM | 12.9 | 575.xx+ | - |
| 0.9.0 | SGLang | 12.9 | 575.xx+ | - |
| 0.9.0 | TensorRT-LLM | 13.0 | 580.xx+ | - |
| 0.9.0 | vLLM | 12.9 | 575.xx+ | - |
| 0.8.1 | SGLang | 12.9 | 575.xx+ | - |
| 0.8.1 | SGLang | 13.0 | 580.xx+ | Experimental |
| 0.8.1 | TensorRT-LLM | 13.0 | 580.xx+ | - |
| 0.8.1 | vLLM | 12.9 | 575.xx+ | - |
| 0.8.1 | vLLM | 13.0 | 580.xx+ | Experimental |
| 0.8.0 | SGLang | 12.9 | 575.xx+ | - |
| 0.8.0 | SGLang | 13.0 | 580.xx+ | Experimental |
| 0.8.0 | TensorRT-LLM | 13.0 | 580.xx+ | - |
| 0.8.0 | vLLM | 12.9 | 575.xx+ | - |
| 0.8.0 | vLLM | 13.0 | 580.xx+ | Experimental |
| 0.7.1 | SGLang | 12.8 | 570.xx+ | - |
| 0.7.1 | TensorRT-LLM | 13.0 | 580.xx+ | - |
| 0.7.1 | vLLM | 12.9 | 575.xx+ | - |
| 0.7.0 | SGLang | 12.9 | 575.xx+ | - |
| 0.7.0 | TensorRT-LLM | 13.0 | 580.xx+ | - |
| 0.7.0 | vLLM | 12.8 | 570.xx+ | - |

- Patch versions (e.g. v0.8.1.post1, v0.7.0.post1) have the same CUDA support as their base version.
- Early access v1.1.0-dev.* images follow the same CUDA matrix as v1.0.2. The v1.2.0-deepseek-v4-dev.3 vLLM container is CUDA 13.0 multi-arch; the SGLang containers split by arch (CUDA 12.9 on amd64, CUDA 13.0 on arm64).
- Experimental CUDA 13 images are not published for all versions.

**Feature support by backend (v1.8.0)**

| Feature | SGLang | TensorRT-LLM | vLLM |
| --- | --- | --- | --- |
| Disaggregated Serving | Supported | Supported | Supported (Prefill/decode separation with NIXL KV transfer) |
| KV-Aware Routing | Supported | Supported | Supported |
| SLA-Based Planner | Supported | Supported | Supported |
| Multimodal (Image) | Supported (On SGLang 0.5.23, multimodal KV-aware routing matches only the text before the first image or video block (sgl-project/sglang#43043); requests still serve. Separately, multimodal serving supports EPD, E/PD and E/P/D disaggregation (not traditional EP/D)) | Supported (Image URLs + pre-computed embeddings. Disagg: EP/D + E/P/D. KV-aware routing via dedicated MM Router Worker (requires KV event publishing)) | Supported (With KV-aware routing, image-aware routing on documented paths) |
| Multimodal (Video) | Supported | Not supported | Supported (Video input with frame sampling) |
| Multimodal (Audio) | Not supported | Not supported | Experimental (Qwen2-Audio, experimental) |
| Request Migration | Supported | Supported (Work in progress with multimodal) | Supported |
| Request Cancellation | Experimental (Remote-prefill-phase cancellation not supported in disaggregated mode) | Supported with caveat (Engine temporarily not notified of cancellations — resources for cancelled requests are not freed (known issue)) | Supported |
| LoRA | Experimental (Dynamic loading, discovery, and aggregated inference validated; unloading is implemented but not end-to-end tested; disaggregated serving not end-to-end validated) | Not supported | Supported (Dynamic load/unload; KV-aware routing supports adapter affinity) |
| Tool Calling | Supported | Supported | Supported |
| Speculative Decoding | Supported | Supported | Supported (Eagle3) |
| GPU Memory Service | Supported (Weights and KV; upstream integration remains in progress) | Experimental (Weights only; multinode and upstream integration remain in progress) | Supported (Weights and KV; upstream integration remains in progress) |
| Shadow Engine Failover | Experimental (No KV-cache reuse or hardware fault tolerance) | Experimental (No KV-cache reuse or hardware fault tolerance) | Supported with caveat (Software-process failover only; no KV-cache reuse or hardware fault tolerance) |
| Dynamo Snapshot | Supported with caveat (Single-node single- and multi-GPU supported; multinode remains in progress) | Experimental (Aggregated text-worker path only) | Supported with caveat (Single-node single- and multi-GPU supported; multinode remains in progress) |

**Feature interactions by backend**

Each cell states whether the row feature works together with the column feature. The matrix is symmetric: a cell reads the same in either direction.

*vLLM*

| Feature | Disaggregated Serving | KV-Aware Routing | SLA-Based Planner | Multimodal | Request Migration | Request Cancellation | LoRA | Tool Calling | Speculative Decoding |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Disaggregated Serving | n/a | Yes | Yes | Yes — Supports Qwen2-Audio experimentally and video input with frame sampling. (https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/backends/v-llm/vllm-multimodal) | Yes | Yes | Yes | Yes | Yes |
| KV-Aware Routing | Yes | n/a | Yes | Yes — The Rust frontend supports a fixed list of model families; the Python path delegates to vLLM's multimodal processor. (https://docs.nvidia.com/dynamo/dev/multimodal/multimodal-kv-routing) | Yes | Yes | Yes — vLLM routes requests based on LoRA adapter affinity. | Yes | Yes |
| SLA-Based Planner | Yes | Yes | n/a | n/a | Yes | Yes | n/a | Yes | n/a |
| Multimodal | Yes — Supports Qwen2-Audio experimentally and video input with frame sampling. (https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/backends/v-llm/vllm-multimodal) | Yes — The Rust frontend supports a fixed list of model families; the Python path delegates to vLLM's multimodal processor. (https://docs.nvidia.com/dynamo/dev/multimodal/multimodal-kv-routing) | n/a | n/a | Yes | Yes | n/a | Yes | n/a |
| Request Migration | Yes | Yes | Yes | Yes | n/a | Yes | Yes | Yes | Yes |
| Request Cancellation | Yes | Yes | Yes | Yes | Yes | n/a | Yes | Yes | Yes |
| LoRA | Yes | Yes — vLLM routes requests based on LoRA adapter affinity. | n/a | n/a | Yes | Yes | n/a | Yes | n/a |
| Tool Calling | Yes | Yes | Yes | Yes | Yes | Yes | Yes | n/a | Yes — Eagle3 support is documented. (https://docs.nvidia.com/dynamo/dev/additional-resources/speculative-decoding/speculative-decoding-with-v-llm) |
| Speculative Decoding | Yes | Yes | n/a | n/a | Yes | Yes | n/a | Yes — Eagle3 support is documented. (https://docs.nvidia.com/dynamo/dev/additional-resources/speculative-decoding/speculative-decoding-with-v-llm) | n/a |

*SGLang*

| Feature | Disaggregated Serving | KV-Aware Routing | SLA-Based Planner | Multimodal | Request Migration | Request Cancellation | LoRA | Tool Calling | Speculative Decoding |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Disaggregated Serving | n/a | Yes | Yes | Yes — Supports aggregated EPD, E/PD, and E/P/D patterns. Traditional disaggregated EP/D is not supported. (https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/backends/sg-lang/sglang-multimodal) | Yes | Experimental — Cancellation during remote prefill is not supported in disaggregated mode. (https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/backends/sg-lang/overview) | Experimental — Prefill/decode lifecycle registration has unit coverage, but no SGLang disaggregated LoRA end-to-end test. (https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/backends/sg-lang/overview) | Yes | Yes |
| KV-Aware Routing | Yes | n/a | Yes | Yes — SGLang 0.5.23 uses wide pad values (sgl-project/sglang#43043), so routing matches only the text before the first image or video block. Requests still serve. Builds before that change route on image overlap through hash forwarding (SGLang 0.5.13+). (https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/backends/sg-lang/sglang-multimodal) | Yes | Yes | Experimental — Aggregated LoRA inference is validated without the KV router; the combined path remains experimental. (https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/backends/sg-lang/overview) | Yes | Yes |
| SLA-Based Planner | Yes | Yes | n/a | n/a | Yes | Yes | n/a | Yes | n/a |
| Multimodal | Yes — Supports aggregated EPD, E/PD, and E/P/D patterns. Traditional disaggregated EP/D is not supported. (https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/backends/sg-lang/sglang-multimodal) | Yes — SGLang 0.5.23 uses wide pad values (sgl-project/sglang#43043), so routing matches only the text before the first image or video block. Requests still serve. Builds before that change route on image overlap through hash forwarding (SGLang 0.5.13+). (https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/backends/sg-lang/sglang-multimodal) | n/a | n/a | Yes | Experimental | n/a | Yes | n/a |
| Request Migration | Yes | Yes | Yes | Yes | n/a | Yes | Experimental — This LoRA feature pairing is not end-to-end validated. (https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/backends/sg-lang/overview) | Yes | Yes |
| Request Cancellation | Experimental — Cancellation during remote prefill is not supported in disaggregated mode. (https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/backends/sg-lang/overview) | Yes | Yes | Experimental | Yes | n/a | Experimental — This LoRA feature pairing is not end-to-end validated. (https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/backends/sg-lang/overview) | Yes | n/a |
| LoRA | Experimental — Prefill/decode lifecycle registration has unit coverage, but no SGLang disaggregated LoRA end-to-end test. (https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/backends/sg-lang/overview) | Experimental — Aggregated LoRA inference is validated without the KV router; the combined path remains experimental. (https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/backends/sg-lang/overview) | n/a | n/a | Experimental — This LoRA feature pairing is not end-to-end validated. (https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/backends/sg-lang/overview) | Experimental — This LoRA feature pairing is not end-to-end validated. (https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/backends/sg-lang/overview) | n/a | Experimental — Tool calling with SGLang LoRA is not end-to-end validated. (https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/backends/sg-lang/overview) | Experimental — Speculative decoding with SGLang LoRA is not end-to-end validated. (https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/backends/sg-lang/overview) |
| Tool Calling | Yes | Yes | Yes | Yes | Yes | Yes | Experimental — Tool calling with SGLang LoRA is not end-to-end validated. (https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/backends/sg-lang/overview) | n/a | Yes |
| Speculative Decoding | Yes | Yes | n/a | n/a | Yes | n/a | Experimental — Speculative decoding with SGLang LoRA is not end-to-end validated. (https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/backends/sg-lang/overview) | Yes | n/a |

*TensorRT-LLM*

| Feature | Disaggregated Serving | KV-Aware Routing | SLA-Based Planner | Multimodal | Request Migration | Request Cancellation | LoRA | Tool Calling | Speculative Decoding |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Disaggregated Serving | n/a | Yes | Yes | Yes — Supports EP/D and E/P/D image flows with image URLs and pre-computed embeddings. (https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/backends/tensor-rt-llm/tensorrt-llm-multimodal) | Yes | Yes — The engine is temporarily not notified of cancellations, so resources for cancelled requests are not freed. | No — TensorRT-LLM does not support LoRA in Dynamo, so every LoRA pairing is unsupported. (https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/backends/tensor-rt-llm/overview) | Yes | Yes |
| KV-Aware Routing | Yes | n/a | Yes | Yes — Workers must publish KV events with block reuse enabled. (https://docs.nvidia.com/dynamo/dev/multimodal/multimodal-kv-routing) | Yes | Yes — The engine is temporarily not notified of cancellations, so resources for cancelled requests are not freed. | No — TensorRT-LLM does not support LoRA in Dynamo, so every LoRA pairing is unsupported. (https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/backends/tensor-rt-llm/overview) | Yes | Yes |
| SLA-Based Planner | Yes | Yes | n/a | n/a | Yes | Yes — The engine is temporarily not notified of cancellations, so resources for cancelled requests are not freed. | No — TensorRT-LLM does not support LoRA in Dynamo, so every LoRA pairing is unsupported. (https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/backends/tensor-rt-llm/overview) | Yes | n/a |
| Multimodal | Yes — Supports EP/D and E/P/D image flows with image URLs and pre-computed embeddings. (https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/backends/tensor-rt-llm/tensorrt-llm-multimodal) | Yes — Workers must publish KV events with block reuse enabled. (https://docs.nvidia.com/dynamo/dev/multimodal/multimodal-kv-routing) | n/a | n/a | Experimental | Yes — The engine is temporarily not notified of cancellations, so resources for cancelled requests are not freed. | No — TensorRT-LLM does not support LoRA in Dynamo, so every LoRA pairing is unsupported. (https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/backends/tensor-rt-llm/overview) | Yes | n/a |
| Request Migration | Yes | Yes | Yes | Experimental | n/a | Yes — The engine is temporarily not notified of cancellations, so resources for cancelled requests are not freed. | No — TensorRT-LLM does not support LoRA in Dynamo, so every LoRA pairing is unsupported. (https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/backends/tensor-rt-llm/overview) | Yes | Yes |
| Request Cancellation | Yes — The engine is temporarily not notified of cancellations, so resources for cancelled requests are not freed. | Yes — The engine is temporarily not notified of cancellations, so resources for cancelled requests are not freed. | Yes — The engine is temporarily not notified of cancellations, so resources for cancelled requests are not freed. | Yes — The engine is temporarily not notified of cancellations, so resources for cancelled requests are not freed. | Yes — The engine is temporarily not notified of cancellations, so resources for cancelled requests are not freed. | n/a | No — TensorRT-LLM does not support LoRA in Dynamo, so every LoRA pairing is unsupported. (https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/backends/tensor-rt-llm/overview) | Yes | Yes |
| LoRA | No — TensorRT-LLM does not support LoRA in Dynamo, so every LoRA pairing is unsupported. (https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/backends/tensor-rt-llm/overview) | No — TensorRT-LLM does not support LoRA in Dynamo, so every LoRA pairing is unsupported. (https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/backends/tensor-rt-llm/overview) | No — TensorRT-LLM does not support LoRA in Dynamo, so every LoRA pairing is unsupported. (https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/backends/tensor-rt-llm/overview) | No — TensorRT-LLM does not support LoRA in Dynamo, so every LoRA pairing is unsupported. (https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/backends/tensor-rt-llm/overview) | No — TensorRT-LLM does not support LoRA in Dynamo, so every LoRA pairing is unsupported. (https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/backends/tensor-rt-llm/overview) | No — TensorRT-LLM does not support LoRA in Dynamo, so every LoRA pairing is unsupported. (https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/backends/tensor-rt-llm/overview) | n/a | No — TensorRT-LLM does not support LoRA in Dynamo, so every LoRA pairing is unsupported. (https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/backends/tensor-rt-llm/overview) | No — TensorRT-LLM does not support LoRA in Dynamo, so every LoRA pairing is unsupported. (https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/backends/tensor-rt-llm/overview) |
| Tool Calling | Yes | Yes | Yes | Yes | Yes | Yes | No — TensorRT-LLM does not support LoRA in Dynamo, so every LoRA pairing is unsupported. (https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/backends/tensor-rt-llm/overview) | n/a | Yes |
| Speculative Decoding | Yes | Yes | n/a | n/a | Yes | Yes | No — TensorRT-LLM does not support LoRA in Dynamo, so every LoRA pairing is unsupported. (https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/backends/tensor-rt-llm/overview) | Yes | n/a |

**Platform support**

- GPU architectures: Blackwell, Hopper, Ada Lovelace, Ampere
- OS: Ubuntu 24.04 (x86_64, ARM64) — Containers and wheels
- OS: Ubuntu 22.04 (x86_64) — Wheels only
- CSP: AWS — Amazon Linux 2023 (x86_64) — Containers and wheels
- CPU architectures: x86_64, ARM64 (Ubuntu 24.04 only)
- Wheels: Wheels are built in a manylinux_2_28 environment (AlmaLinux 8, glibc 2.28+) and validated on Ubuntu 22.04 and 24.04. They install on any Linux distribution with glibc 2.28+ (Debian 11+, RHEL 9, etc.), but only Ubuntu 22.04/24.04 are officially verified.

</llms-only>
{/* llms-tables:end */}
