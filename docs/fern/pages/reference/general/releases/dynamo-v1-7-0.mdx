---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Dynamo v1.7.0
subtitle: Release notes for Dynamo v1.7.0 (GA Nov 23, 2026), including v1.7.1 and the frontend-only v1.7.1.post1 prerelease
---

import { ReferenceStyles } from "@/components/ReferenceStyles";
import { ReleaseHeader } from "@/components/ReleaseHeader";
import { ReleaseSummaryCards } from "@/components/ReleaseSummaryCards";
import { UpgradePanel } from "@/components/UpgradePanel";
import { PinnedEnvironment } from "@/components/PinnedEnvironment";

<ReferenceStyles />

<ReleaseHeader version="v1.7.0" />

Dynamo v1.7.0 is the 20th feature release of the open-source distributed inference platform, spanning 763 merged PRs from 150 contributors. **Global Router** introduces cross-pool routing: a discovery service registers pools and routers, and **Dynamo Frontend** balances traffic across pools by load with session affinity. **Dynamo Planner** adds batch scheduling, pool-priority GPU budget trades, and an experimental live retune loop, while **Dynamo Router** adds deadline-ordered queues and transfer-island KV fetch hints. On Kubernetes, **Dynamo Operator** runs simulation-backed deployment searches and deploys multinode **Dynamo Sidecar** workloads. **Dynamo Sidecar** now recovers automatically when an engine dies, and Dynamo Frontend migrates eligible in-flight requests to another worker when `--migration-limit > 0`. For **Dynamo Enterprise**, `vllm-runtime-enterprise` now builds on the certified NVIDIA NIM vLLM base image, a production-ready vLLM container with security hardening. The engines move to SGLang v0.5.23, TensorRT-LLM v1.4.0rc2, and vLLM v0.33.0.

<Note>
Breaking changes and deprecations for this release are tracked on the [Deprecations](deprecations.mdx#v170) ledger; known issues on the [Known Issues](known-issues.mdx#v170) page. Key dependency pins live on [Compatibility](../compatibility.mdx); shipped artifacts on [Release Artifacts](../release-artifacts.mdx). Model early access builds (`vX.Y.Z-<model>-dev.N`) are tracked in [Model Early Access Builds](../model-early-access-builds.mdx).
</Note>

<UpgradePanel
  toVersion="v1.7.0"
  fromVersion={{ version: "v1.6.2", label: "v1.6.x" }}
  readingList={[
    { version: "v1.7.0", kind: "breaking" },
    { version: "v1.7.0", kind: "known-issues" },
    { version: "v1.6.1", kind: "breaking" },
    { version: "v1.6.0", kind: "breaking" }
  ]}
/>

## Get v1.7.0

Pull, deploy, and install with every artifact pinned to the v1.7.0 release set.

<PinnedEnvironment version="v1.7.0" />

## Highlights

<ReleaseSummaryCards
  cards={[
    {
      area: "Global Router",
      title: "Pool Discovery & Cross-Pool Routing",
      body: "One Dynamo Frontend can now route traffic across multiple pools. A new discovery service registers Global Router pools and routers over HTTP ([#17331](https://github.com/ai-dynamo/dynamo/pull/17331), [#17371](https://github.com/ai-dynamo/dynamo/pull/17371)), and routers keep a live per-pool load view that survives reconnects ([#17196](https://github.com/ai-dynamo/dynamo/pull/17196), [#17686](https://github.com/ai-dynamo/dynamo/pull/17686)). With `--router-policy affinity`, the Frontend selects a pool by load and keeps each session on that pool ([#17524](https://github.com/ai-dynamo/dynamo/pull/17524)), and it reports per-pool requests, errors, and time to first byte on `/metrics` ([#17525](https://github.com/ai-dynamo/dynamo/pull/17525)). On Kubernetes, a `DynamoPoolRelay` resource deploys two active Relay pods per graph ([#17347](https://github.com/ai-dynamo/dynamo/pull/17347)).",
      anchor: "scheduling",
    },
    {
      area: "Planner",
      title: "Batch Scheduling, Pool Priority & Live Retuning",
      body: "Dynamo Planner adds new controls for replica scaling and GPU budget across pools. An opt-in batch scheduling policy computes safe replica and idle targets for scaling decisions ([#14195](https://github.com/ai-dynamo/dynamo/pull/14195), [#14200](https://github.com/ai-dynamo/dynamo/pull/14200)), and when Planners trade GPU budget, pool priority ordering decides which pools give up budget and which receive it ([#17859](https://github.com/ai-dynamo/dynamo/pull/17859), [#17860](https://github.com/ai-dynamo/dynamo/pull/17860)). Budgets, SLA targets, and scaling thresholds update through `/engine/planner/config` without a restart ([#16843](https://github.com/ai-dynamo/dynamo/pull/16843)). An experimental retune loop replays traces to search runtime-changeable Router and Planner fields, scores candidates on a custom objective, and extends to live Planners on Kubernetes ([#17095](https://github.com/ai-dynamo/dynamo/pull/17095), [#17540](https://github.com/ai-dynamo/dynamo/pull/17540), [#17483](https://github.com/ai-dynamo/dynamo/pull/17483)).",
      anchor: "scheduling",
    },
    {
      area: "Router",
      title: "Deadline Queues, KV Fetch & Worker Affinity",
      body: "Dynamo Router adds deadline-aware request scheduling. Policy-class queues order requests earliest-due-first by default, and opt-in expiry enforcement rejects requests whose due time passes before admission ([#17724](https://github.com/ai-dynamo/dynamo/pull/17724), [#17725](https://github.com/ai-dynamo/dynamo/pull/17725)). A `kv.fetch` hint names only KV sources in the target worker's transfer island, and worker selection and KV source selection merge into one decision ([#16477](https://github.com/ai-dynamo/dynamo/pull/16477), [#16701](https://github.com/ai-dynamo/dynamo/pull/16701)). Routing parameters and busy thresholds update live over `/router_policy` on the opt-in Frontend admin port ([#16818](https://github.com/ai-dynamo/dynamo/pull/16818), [#17165](https://github.com/ai-dynamo/dynamo/pull/17165)). In addition, `dynamo-sticky-min-load` pins each session to its first-bound, least-loaded worker ([#15600](https://github.com/ai-dynamo/dynamo/pull/15600)), and image-aware KV routing reaches TensorRT-LLM ([#17437](https://github.com/ai-dynamo/dynamo/pull/17437), [#18089](https://github.com/ai-dynamo/dynamo/pull/18089)).",
      anchor: "scheduling",
    },
    {
      area: "Frontend",
      title: "New APIs, V2 Parsers & New Models",
      body: "Dynamo Frontend adds speech-to-text and batch inference. An OpenAI-compatible `/v1/audio/transcriptions` endpoint serves transcription from a dedicated vLLM worker ([#16208](https://github.com/ai-dynamo/dynamo/pull/16208)), and the Batch API runs through `/v1/files` and `/v1/batches` ([#15564](https://github.com/ai-dynamo/dynamo/pull/15564)). V2 tool-call and reasoning parsing becomes the default for six model families ([#16822](https://github.com/ai-dynamo/dynamo/pull/16822)), and a unified GPT-OSS parser handles reasoning, content, and parallel tool calls ([#17146](https://github.com/ai-dynamo/dynamo/pull/17146)). Muse Spark Open and Beam 1.0 join the supported models ([#17068](https://github.com/ai-dynamo/dynamo/pull/17068), [#17072](https://github.com/ai-dynamo/dynamo/pull/17072)), and an optional Velo response plane adds TCP and UCX/RDMA transport, with TCP still the default ([#15231](https://github.com/ai-dynamo/dynamo/pull/15231)).",
      anchor: "frontend--agents",
    },
    {
      area: "Multimodal",
      title: "Image Editing & Omni Workflows",
      body: "Diffusion serving adds image editing and new video generation workflows. `/v1/images/edits` accepts bounded multipart PNG, JPEG, and WebP uploads and forwards edit references to vLLM-Omni ([#15390](https://github.com/ai-dynamo/dynamo/pull/15390), [#16455](https://github.com/ai-dynamo/dynamo/pull/16455)), and image responses honor `output_format` and report real `nvext.usage` counts ([#15865](https://github.com/ai-dynamo/dynamo/pull/15865), [#16448](https://github.com/ai-dynamo/dynamo/pull/16448)). Experimental Cosmos3 Nano text-to-image, text-to-video, and image-to-video workflows run on the aggregated vLLM-Omni backend ([#15952](https://github.com/ai-dynamo/dynamo/pull/15952)). SGLang workers now accept image, video, and audio inputs ([#16203](https://github.com/ai-dynamo/dynamo/pull/16203)).",
      anchor: "multimodal--diffusion",
    },
    {
      area: "Kubernetes",
      title: "Simulation-Backed Deployments & Checkpoint Restore",
      body: "Dynamo Operator can now search deployment configurations in simulation before deploying. An experimental `nvidia.com/v1beta2` DynamoGraphDeploymentRequest API runs simulation-backed deployment searches with a candidate flow ([#13603](https://github.com/ai-dynamo/dynamo/pull/13603), [#17308](https://github.com/ai-dynamo/dynamo/pull/17308)). The Operator also fetches and caches a deployment's pinned checkpoint before the workload starts ([#16893](https://github.com/ai-dynamo/dynamo/pull/16893)), and GPU Memory Service restores weights over RDMA ([#17340](https://github.com/ai-dynamo/dynamo/pull/17340)).",
      anchor: "kubernetes-deployment",
    },
    {
      area: "Sidecar",
      title: "Multinode Engines & Engine-Failure Recovery",
      body: "Dynamo v1.7.0 takes the Sidecar to multinode engines and makes it resilient to engine failures. Multinode SGLang, TensorRT-LLM, and vLLM engines run behind the Sidecar on Kubernetes, with explicit leader and worker pod templates for each backend ([#16685](https://github.com/ai-dynamo/dynamo/pull/16685), [#17216](https://github.com/ai-dynamo/dynamo/pull/17216), [#17559](https://github.com/ai-dynamo/dynamo/pull/17559)). When an engine dies, Dynamo Frontend migrates its in-flight requests to another worker when `--migration-limit > 0`, and the Sidecar restarts and re-registers automatically ([#17710](https://github.com/ai-dynamo/dynamo/pull/17710), [#17972](https://github.com/ai-dynamo/dynamo/pull/17972), [#17973](https://github.com/ai-dynamo/dynamo/pull/17973), [#17728](https://github.com/ai-dynamo/dynamo/pull/17728)). The TensorRT-LLM Sidecar also adds image, video, and audio inputs ([#16613](https://github.com/ai-dynamo/dynamo/pull/16613), [#18078](https://github.com/ai-dynamo/dynamo/pull/18078)), and a new `dynamo-sidecar lpx` serves LPX engines ([#16998](https://github.com/ai-dynamo/dynamo/pull/16998)). Dynamo Sidecar does not yet match every feature of the in-process backends.",
      anchor: "dynamo-sidecar",
    },
    {
      area: "Enterprise",
      title: "Certified NIM vLLM Base Image",
      body: "In [Dynamo Enterprise](https://catalog.ngc.nvidia.com/orgs/nvidia/ai-dynamo/collections/dynamo-enterprise), `vllm-runtime-enterprise` now builds on the certified NVIDIA NIM vLLM base image, a production-ready vLLM container with security hardening. The other five Enterprise artifacts match their open-source v1.7.0 builds. An active NVIDIA AI Enterprise subscription provides enterprise support, prioritized Critical and High CVE remediation, and fix-forward defect resolution.",
    },
  ]}
/>

## Features & Improvements

### Scheduling

- **Planner Batch Scheduling Policy:** Added an opt-in batch scheduling policy that computes safe replica and idle targets with admission caps ([#14195](https://github.com/ai-dynamo/dynamo/pull/14195)), backed by shared observation and decision contracts ([#14198](https://github.com/ai-dynamo/dynamo/pull/14198)), new demand and load observation sources ([#14196](https://github.com/ai-dynamo/dynamo/pull/14196)), and a native runtime with leased, fenced execution ([#14197](https://github.com/ai-dynamo/dynamo/pull/14197)), all wired into Planner's tick lifecycle for consistent scaling decisions ([#14200](https://github.com/ai-dynamo/dynamo/pull/14200)).
- **Global Planner Pool Priority Ordering:** Added pool priority configuration and a resolver to Dynamo Planner without altering scaling decisions ([#17859](https://github.com/ai-dynamo/dynamo/pull/17859)), then used priority to pick scale-up donors and scale-down recipients, falling back to a finer-grained partner when needed ([#17860](https://github.com/ai-dynamo/dynamo/pull/17860)), and made equal-priority partners prefer the requesting participant over GPU delta ([#14036](https://github.com/ai-dynamo/dynamo/pull/14036)).
- **Global Discovery Service Added:** Added a discovery service for Global Router pool and router registration ([#17331](https://github.com/ai-dynamo/dynamo/pull/17331)), exposed over HTTP via `POST /pools`, `GET /pools`, `GET /routers`, `POST /routers`, and `GET /healthz` ([#17371](https://github.com/ai-dynamo/dynamo/pull/17371)). Added a client for pool registration and router lookup through `POST /pools` and `GET /routers` ([#17208](https://github.com/ai-dynamo/dynamo/pull/17208)), then added pool caching merging results into a watch channel ([#17702](https://github.com/ai-dynamo/dynamo/pull/17702)).
- **Global Router Pool Views:** Added live, per-pool routing views that track Pool Relay connections and reject stale updates after a reconnect ([#17196](https://github.com/ai-dynamo/dynamo/pull/17196)), and enabled resilient snapshot broadcasting to routers with automatic retries on failed attachments ([#17323](https://github.com/ai-dynamo/dynamo/pull/17323)).
- **Relay-Scoped Pool Load Tracking:** Kept each pool's load reports tied to the replica that sent them, pairing serving and KV load from the same source, validating report versions, and ranking pools from a single fresh view ([#17686](https://github.com/ai-dynamo/dynamo/pull/17686)). Added periodic polling of the router list to keep this view updated ([#17688](https://github.com/ai-dynamo/dynamo/pull/17688)).
- **Planner Live Retune Loop:** Added an experimental, simulation-only retune loop that replays a recorded trace to search runtime-changeable Router and Planner fields and applies improvements that beat a configurable minimum gain ([#17095](https://github.com/ai-dynamo/dynamo/pull/17095)), with an option to score candidates on a custom objective metric ([#17540](https://github.com/ai-dynamo/dynamo/pull/17540)). Extended the loop to live Planners for trace replay from storage with Kubernetes integration ([#17483](https://github.com/ai-dynamo/dynamo/pull/17483)).
- **KV State Agent Scale-Out:** Moved state-agent events onto the pooled direct-ZMQ fan-in and narrowed reconciliation to re-plan only affected CacheOwners ([#16568](https://github.com/ai-dynamo/dynamo/pull/16568)), and relocated the agent's outbound cursor to swap status snapshots only on lifecycle changes ([#16935](https://github.com/ai-dynamo/dynamo/pull/16935)). Connected SGLang HiCacheStorage's KVCR-owned inventory to the state agent so peer-fetch hints reflect actual KVCR DRAM residency ([#17531](https://github.com/ai-dynamo/dynamo/pull/17531)).
- **Mooncake HiCache Session Residency:** Tracked session prefix depth per worker and storage tier across GPU, host-pinned memory, and disk ([#16501](https://github.com/ai-dynamo/dynamo/pull/16501)), extending this to SGLang's direct external linker path ([#16610](https://github.com/ai-dynamo/dynamo/pull/16610)). Scoped HiCache hits to the correct tenant ([#16385](https://github.com/ai-dynamo/dynamo/pull/16385)) and enabled router hint forwarding in the in-process SGLang backend ([#16117](https://github.com/ai-dynamo/dynamo/pull/16117)). Added a bench-only KVCR host-tier mode for tiered lookup testing ([#17353](https://github.com/ai-dynamo/dynamo/pull/17353)).
- **Lower-Tier Lookup Speed Improvements:** Reduced hinted lookup cost for HostPinned and KVCR tiers, cutting latency at 256 workers and 4K-block prompts from about 5 ms to about 0.5 ms ([#16436](https://github.com/ai-dynamo/dynamo/pull/16436)), shrank edge-table and reverse-index memory per slot ([#17143](https://github.com/ai-dynamo/dynamo/pull/17143)), and extended the single-worker fast path to one-hint chains ([#17149](https://github.com/ai-dynamo/dynamo/pull/17149)).
- **Topology-Aware KV Fetch Hints:** Added fetch-source selection that uses topology-aware KV transfer metadata so a `kv.fetch` hint only names a source in the target's transfer island ([#16477](https://github.com/ai-dynamo/dynamo/pull/16477)), merged worker selection and fetch-source choice into one decision ([#16701](https://github.com/ai-dynamo/dynamo/pull/16701)), and added single-source fetch continuations that extend a worker's existing prefix from a source holding only the missing blocks ([#17657](https://github.com/ai-dynamo/dynamo/pull/17657)).
- **ZMQ Replay Recovery:** Added opt-in recovery for ZMQ KV event sources so the local KV index can catch up with the vLLM engine after a connection drop and resume tracking live events ([#16751](https://github.com/ai-dynamo/dynamo/pull/16751)). Shared ZMQ contexts across services and reused replay connections to reduce overhead and improve reliability ([#17253](https://github.com/ai-dynamo/dynamo/pull/17253)).
- **Policy-Queue Busy-Reject Thresholds:** Added a `decode_busy_threshold_frac` option that marks a worker busy when its active requests exceed that fraction of `total_kv_blocks` ([#16618](https://github.com/ai-dynamo/dynamo/pull/16618)). Moved busy-worker rejection in KV mode into the KV router queue so thresholds apply consistently across policies ([#16619](https://github.com/ai-dynamo/dynamo/pull/16619)).
- **EDF Ordering For Policy Queues:** Added earliest-due-first ordering to Dynamo Router policy-class queues, sorting requests by deadline or ingress time plus `slo_ttft_ms`, defaulting YAML policy classes to EDF while keeping FCFS for synthetic classes ([#17724](https://github.com/ai-dynamo/dynamo/pull/17724)).
- **Policy Queue Controlled Delay:** Added opt-in expiry enforcement to EDF policy-class queues in Dynamo Router, rejecting requests whose due time passes before admission even when downstream workers remain busy ([#17725](https://github.com/ai-dynamo/dynamo/pull/17725)).
- **External Session Replication:** Enabled external hosts, such as ray, to replicate session affinity bindings and TTL refreshes from the built-in mesh ([#16969](https://github.com/ai-dynamo/dynamo/pull/16969)), and added a rate-limited warning when the replication channel closes outside shutdown ([#17537](https://github.com/ai-dynamo/dynamo/pull/17537)).
- **Configurable Session-Affinity Entry Limit:** Added `--router-session-affinity-max-entries` / `DYN_ROUTER_SESSION_AFFINITY_MAX_ENTRIES` so the per-frontend session-affinity table can hold more than the previously hard-coded 65,536 sessions, with the default unchanged ([#18240](https://github.com/ai-dynamo/dynamo/pull/18240)), and fixed the environment variable to be read from the frontend parser environment rather than `os.environ` ([#18341](https://github.com/ai-dynamo/dynamo/pull/18341)).
- **Two-Tier KV Default Notice:** Added a startup `WARN` when `--router-mode kv` runs without a worker-selection policy, noting Dynamo 1.8 will default to `dynamo-two-tier-cost-fn` and how to keep `dynamo-default-cost-fn` via `--router-policy-config` ([#17792](https://github.com/ai-dynamo/dynamo/pull/17792)).
- **Scheduler Queue Actor Hot Path:** Moved candidate row construction off the router's serial scheduler queue actor onto the caller task, running in parallel across requests ([#17465](https://github.com/ai-dynamo/dynamo/pull/17465)). Changed the queueing capacity gate to check one rank's load only when needed, instead of projecting every rank on each operation ([#17480](https://github.com/ai-dynamo/dynamo/pull/17480)).
- **Serving Load Streaming API:** Added a `SubscribeServingLoad` gRPC endpoint so a global load balancer can watch router and frontend load, enabled only when `DYN_SERVING_LOAD_PUBLISH` is set ([#13187](https://github.com/ai-dynamo/dynamo/pull/13187)).
- **Declared GPU Cost Fallback:** Added a selector-keyed `gpu_cost` table so GPU-free mocker pools can declare a cost and join Global Planner budget arbitration instead of being rejected as unpriced ([#14055](https://github.com/ai-dynamo/dynamo/pull/14055)).
- **Sticky Min-Load Routing Policy:** Added `dynamo-sticky-min-load`, a worker-selection policy that pins each session to its first-bound, least-loaded worker via `X-Dynamo-Session-ID`, avoiding re-prefill penalties from load-based routing ([#15600](https://github.com/ai-dynamo/dynamo/pull/15600)).
- **Per-Phase Worker Request Gauge:** Added `dynamo_frontend_worker_active_requests`, a gauge exposing active requests per worker and DP rank by phase (prefill or decode), aiding attention-DP routing, debugging, and autoscaling ([#15666](https://github.com/ai-dynamo/dynamo/pull/15666)).
- **Reduced Dispatch Allocation Overhead:** Optimized worker membership checks to avoid unnecessary discovery copies, cutting allocation overhead during prepared dispatch ([#15974](https://github.com/ai-dynamo/dynamo/pull/15974)).
- **Sparse Worker Eligibility Scan:** Changed router filtering to scan the smaller allowed-worker or availability set instead of the full worker catalog when that set is under half the catalog size, cutting CPU time for sparse checks ([#15992](https://github.com/ai-dynamo/dynamo/pull/15992)).
- **KV Router Lookup Improvement:** Replaced the O(N²) prefill queue scan with a BTreeMap-based lookup, cutting removal time to O(log N) and reducing CPU usage by 75.9% in benchmarks ([#15993](https://github.com/ai-dynamo/dynamo/pull/15993)).
- **KV Router Map Capacity:** Added pre-allocated capacity for temporary worker maps in Dynamo Router's overlap projection, reducing map growth at large worker counts and CPU usage in affected paths ([#16018](https://github.com/ai-dynamo/dynamo/pull/16018)).
- **Sharded KV-Metrics Mailbox Lock:** Reduced mailbox lock contention by sharding the active-load mailbox into 16 shards keyed by worker ID and data-parallel rank, cutting lock-wait time from 52.2 ms to 0.02 ms per request ([#16118](https://github.com/ai-dynamo/dynamo/pull/16118)).
- **Worker-Set Storage Optimization:** Changed Dynamo Frontend's worker-set membership storage to a copy-on-write structure, cutting CPU usage by about 10% on high-core-count hosts ([#16119](https://github.com/ai-dynamo/dynamo/pull/16119)).
- **Router Selection Trace Records:** Added an opt-in `router_selection` request-trace record and trace-level `Scored worker candidate` logs exposing per-worker scoring costs, letting operators see why Dynamo Router picked a worker ([#16395](https://github.com/ai-dynamo/dynamo/pull/16395)).
- **Runtime Router Policy API:** Added `/router_policy` and `/router_policy/busy_threshold` HTTP endpoints to update live worker-selection parameters and model-level busy thresholds, with revision checks to reject stale writes and reset to startup values ([#16818](https://github.com/ai-dynamo/dynamo/pull/16818)). The endpoints are served on the Frontend admin listener, which is off by default; set `DYN_ENABLE_FRONTEND_ADMIN_API=1` and call `127.0.0.1:8002`, which on Kubernetes means `kubectl port-forward` to the frontend pod ([#17165](https://github.com/ai-dynamo/dynamo/pull/17165)).
- **Planner Runtime Reconfiguration:** Enabled controllers to update a running Dynamo Planner's budgets, SLA targets, and scaling thresholds via a new `/engine/planner/config` endpoint without restarting the process ([#16843](https://github.com/ai-dynamo/dynamo/pull/16843)).
- **TensorRT-LLM Render Protocol Support:** Added a `trtllm-render` tokenizer protocol enabling the standalone EPP to route KV-aware traffic to stock `trtllm-serve` workers using a shared render client across vLLM, SGLang, and TensorRT-LLM ([#17038](https://github.com/ai-dynamo/dynamo/pull/17038)).
- **Smaller KV Indexer Slots:** Reduced the KV router's `BlockLookup` slot size, cutting memory use by about a quarter and lowering heap and RSS by roughly 15-16 GiB in benchmarks ([#17109](https://github.com/ai-dynamo/dynamo/pull/17109)).
- **Local Execution Profiles:** Dynamo Planner can now load local AISimulate execution profiles via `ais_perf_model.dataset_profiles.<role>.{root,manifest}` for prefill, decode, and aggregated roles ([#17228](https://github.com/ai-dynamo/dynamo/pull/17228)).
- **Faster KV Router Parsing:** Changed selection request parsing to use a typed conversion for token IDs, cutting CPU cost and increasing throughput by 85% ([#17238](https://github.com/ai-dynamo/dynamo/pull/17238)).
- **Pool Model From Registrations:** Changed the Global Discovery Service so `POST /pools` now accepts registrations under MCS pool discovery instead of returning HTTP 501, reading each pool's model and capacity from the PoolRelay's heartbeat ([#17332](https://github.com/ai-dynamo/dynamo/pull/17332)).
- **Faster Token Extraction:** Optimized `token_ids` reads by index instead of iterator, reducing CPU overhead on `select_and_reserve` calls ([#17337](https://github.com/ai-dynamo/dynamo/pull/17337)).
- **Early Decode Terminal Delivery:** Changed the prefill router to forward a successful decode terminal immediately instead of waiting for prefill completion, reducing delay on short answers in disaggregated serving ([#17484](https://github.com/ai-dynamo/dynamo/pull/17484)).
- **Global Frontend Affinity Routing:** Added `--router-policy affinity` to Dynamo Frontend, which selects pools by load and pins each session to one pool, moving it only when another pool has much more headroom ([#17524](https://github.com/ai-dynamo/dynamo/pull/17524)).
- **LPX Engine Load Publishing:** Added polling of the engine's load call to publish KV cache load through the worker's load publisher, matching TensorRT-LLM behavior and enabling the router's busy-worker check for LPX workers ([#17539](https://github.com/ai-dynamo/dynamo/pull/17539)).
- **Moved Router Log Handling:** Moved the "Selected worker" log out of the KV router's scheduler actor into the routing task, improving throughput under concurrent load while keeping log output unchanged ([#17700](https://github.com/ai-dynamo/dynamo/pull/17700)).
- **Faster Token Block Hashing:** Improved token hashing to work directly on token windows without copying, cutting benchmark times by 63-86% while keeping hash values unchanged ([#15701](https://github.com/ai-dynamo/dynamo/pull/15701)).

### Frontend & Agents

- **GPT-OSS Parser Integration:** Integrated the unified GPT-OSS v2 parser for reasoning, content, and tool calls, supporting parallel tool calls and structured JSON output ([#17146](https://github.com/ai-dynamo/dynamo/pull/17146)). Fixed memory growth when continuing a final assistant message ([#17342](https://github.com/ai-dynamo/dynamo/pull/17342)), and reduced repeated parser initialization during streamed tool-call continuations ([#17476](https://github.com/ai-dynamo/dynamo/pull/17476)).
- **V2 Parser Default Selection:** Defaulted tool and reasoning parsing to V2 parsers for Qwen3 Coder, DeepSeek V4/V4.1, Gemma4, GLM4.7, Kimi K2 family, and Muse Glimmer, falling back to V1 when unavailable ([#16822](https://github.com/ai-dynamo/dynamo/pull/16822)). Routed shared-grammar selectors through the V2 UnifiedParser instead of V1 ([#16981](https://github.com/ai-dynamo/dynamo/pull/16981)), and unified validation and routing to reject unsupported selector combinations ([#17475](https://github.com/ai-dynamo/dynamo/pull/17475)).
- **MiniMax M3 Reasoning Parsing:** Fixed reasoning parsing to derive from the rendered prompt instead of request flags, stopping `<mm:think>` markup from leaking into `content` ([#17120](https://github.com/ai-dynamo/dynamo/pull/17120)). Routed M3 and M3.1 through the V2 UnifiedParser so answer text streams as content deltas instead of waiting for completion ([#18131](https://github.com/ai-dynamo/dynamo/pull/18131)), and fixed handling of prompts under `guided_*` decoding that already open a reasoning section ([#18336](https://github.com/ai-dynamo/dynamo/pull/18336)).
- **Dynamo-Owned HTTP Accept Loop:** Replaced the shared shutdown signal with a per-connection cancellation mechanism, removing lock contention and raising throughput from 1,194 to 11,357 requests/s at high concurrency ([#16728](https://github.com/ai-dynamo/dynamo/pull/16728), [#17717](https://github.com/ai-dynamo/dynamo/pull/17717)). Added `Connection: close` to rejected HTTP/1.x responses so they no longer stay reusable after a drain rejection ([#17101](https://github.com/ai-dynamo/dynamo/pull/17101)).
- **Native OpenAPI Contract Schemas:** Exposed native request and response contracts for Chat Completions and Completions via the `/openapi.json` endpoint and CLI export, preserving aliases, required-nullable fields, and reasoning property names ([#15889](https://github.com/ai-dynamo/dynamo/pull/15889)). Added offline comparison of local OpenAPI 3.1/3.2 contracts with evidence-linked Markdown and JSON findings ([#15914](https://github.com/ai-dynamo/dynamo/pull/15914)).
- **Text-Only Media Rejection Policy:** Added an opt-in `--reject-media` policy that rejects media in OpenAI Chat Completions, Responses, and Anthropic Messages requests before model lookup, routing, or stream commit, returning HTTP 415 by default with `--reject-media-status-code` accepting any 400-599 status and labeling refusals `unsupported_modality` ([#17874](https://github.com/ai-dynamo/dynamo/pull/17874)), configurable via Rust, Python, CLI, and environment settings ([#18474](https://github.com/ai-dynamo/dynamo/pull/18474)).
- **Per-DGD Batch Frontend Integration:** Routed the Batch API through Dynamo Frontend so clients use one endpoint for online requests plus `/v1/files` and `/v1/batches` ([#15564](https://github.com/ai-dynamo/dynamo/pull/15564)), and reworked `completions_batch` to move each prompt into its child request instead of cloning the full batch, cutting per-batch allocation memory ([#15973](https://github.com/ai-dynamo/dynamo/pull/15973)).
- **Memory-Aware Tokenizer Cache:** Changed the tokenizer cache default to scale with cgroup memory limits, using min(limit/16, 8 GiB) instead of a fixed 64 MiB, so low-memory containers get a smaller cache ([#15524](https://github.com/ai-dynamo/dynamo/pull/15524)).
- **Decision And SystemOne Endpoints:** Added opt-in HTTP endpoints exposing decision and System One compatibility APIs, giving external callers a documented way to integrate with Dynamo's decision pipeline ([#15854](https://github.com/ai-dynamo/dynamo/pull/15854)).
- **Generation Artifact Delivery:** Added typed artifact delivery for reinforcement-learning workloads, so vLLM workers send sequence IDs, logprobs, and MoE routes inline or to object storage, with legacy presigned URLs still accepted and opaque receipts returned for completions and streaming responses ([#16177](https://github.com/ai-dynamo/dynamo/pull/16177), [#16185](https://github.com/ai-dynamo/dynamo/pull/16185), [#16178](https://github.com/ai-dynamo/dynamo/pull/16178), [#16184](https://github.com/ai-dynamo/dynamo/pull/16184)). Delivery runs through OpenDAL profiles or delegated HTTP PUT with destination policy, journaled receipts, and checksum-verified readback ([#16179](https://github.com/ai-dynamo/dynamo/pull/16179), [#16182](https://github.com/ai-dynamo/dynamo/pull/16182), [#16183](https://github.com/ai-dynamo/dynamo/pull/16183)), and storage rejections return HTTP 400 instead of 500 ([#16612](https://github.com/ai-dynamo/dynamo/pull/16612)).
- **Realtime Transcription Worker Recovery:** Added recovery for `/v1/realtime` transcription sessions after worker loss, replaying buffered audio and reconciling transcripts while keeping the client WebSocket connection open ([#17014](https://github.com/ai-dynamo/dynamo/pull/17014)).
- **Muse Spark Open Support:** Added serving support for Muse Spark Open with native reasoning, tool-call, and commentary parsing, and extended Chat Completions and Responses adapters for native tool namespaces, deferred definitions, and custom tools ([#17068](https://github.com/ai-dynamo/dynamo/pull/17068)).
- **Beam 1.0 Model Support:** Added support for Beam 1.0 model serving, including routing, prompt prefill, response formatting, and completions logprobs for teacher forcing ([#17072](https://github.com/ai-dynamo/dynamo/pull/17072)).
- **Opt-in Strict-Schema Migration:** Added a `DYN_DISABLE_OPENAI_STRICT_SCHEMA_VALIDATION` environment variable that skips the strict function-tool schema preflight check, letting v1.5 clients avoid HTTP 400 errors after upgrading to v1.6 ([#17163](https://github.com/ai-dynamo/dynamo/pull/17163)).
- **Skip Unused Token Decode:** Removed per-token text decode for chunks without logprobs, cutting frontend CPU usage by about 2% ([#17349](https://github.com/ai-dynamo/dynamo/pull/17349)).

### Multimodal & Diffusion

- **Media Fetch Security Controls:** Added `DYN_MM_ALLOW_REMOTE_URLS` to let operators disable server-side fetching of remote media URLs and require inline `data:` URLs, enforced across the Rust frontend and Python loaders ([#16499](https://github.com/ai-dynamo/dynamo/pull/16499)). Enforced vLLM's `--limit-mm-per-prompt` at request admission so over-limit requests return HTTP 400 early ([#15872](https://github.com/ai-dynamo/dynamo/pull/15872)), and routed media loader errors through `describe_media_source()` to keep presigned URL signatures out of logs and client errors ([#16148](https://github.com/ai-dynamo/dynamo/pull/16148)).
- **Omni Image Edit Requests:** Added support for forwarding image-edit `input_reference` payloads to vLLM-Omni, validating request controls and enforcing the inline-media byte limit ([#15390](https://github.com/ai-dynamo/dynamo/pull/15390)). Extended `/v1/images/edits` to accept bounded multipart PNG/JPEG/WebP uploads and ordered `image`/`image[]` fields, normalizing multi-image inputs for the Omni pipeline ([#16455](https://github.com/ai-dynamo/dynamo/pull/16455)).
- **Omni Image Output Encoding:** Honored `output_format` for vLLM-Omni image generation and edit responses, encoding PNG, JPEG, or WebP bytes while rejecting unsupported `quality` and `background` options and preserving response metadata ([#15865](https://github.com/ai-dynamo/dynamo/pull/15865)). Added a configurable `--image-png-compression-level` / `DYN_OMNI_IMAGE_PNG_COMPRESSION_LEVEL` option, validated at startup and applied across aggregated and disaggregated image responses ([#16349](https://github.com/ai-dynamo/dynamo/pull/16349)).
- **Fast-Path Base64 URI Decoding:** Added a fast path that reads base64 image data URIs directly into `RawUrl(String)`, checking payload bytes in 32-byte blocks and skipping the general URL parser to cut Sidecar CPU time ([#15874](https://github.com/ai-dynamo/dynamo/pull/15874)).
- **Cosmos3 Nano Omni Workflows:** Added experimental Cosmos3 Nano text-to-image, text-to-video, and image-to-video workflows through Dynamo's aggregated vLLM-Omni backend, with guardrail configuration mapping and clearer invalid-reference error handling ([#15952](https://github.com/ai-dynamo/dynamo/pull/15952)).
- **SGLang Multimodal Input Forwarding:** Added forwarding of image, video, and audio URLs to SGLang's `GenerateRequest` media fields, fixing 400 errors on multimodal requests, and rejected media kinds absent from `grpc_features` ([#16203](https://github.com/ai-dynamo/dynamo/pull/16203)).
- **Image Usage Accounting Extension:** Added an `nvext.usage` field to `/v1/images/generations` and `/v1/images/edits` responses reporting `output_images`, `input_images`, and `num_inference_steps` for real accounting data instead of a null `usage` object ([#16448](https://github.com/ai-dynamo/dynamo/pull/16448)).

### Performance Modeling & Replay

- **Session-Aware Offline Replay Routing:** Propagated session IDs through DynoSim and Live Mocker replay paths and KV store events for accurate stored-block attribution ([#16382](https://github.com/ai-dynamo/dynamo/pull/16382)), then connected offline replay to the shared session prefix indexer for consistent worker selection ([#16559](https://github.com/ai-dynamo/dynamo/pull/16559)). Added conversation-aware routing to Dynamo simulation, letting `aisimulate predict --stack dynamo` support session or sibling-group affinity across worker pools ([#16854](https://github.com/ai-dynamo/dynamo/pull/16854)).
- **AgentX G2 Replay Qualification:** Qualified AgentX G2 against Dynamo's canonical engine configuration and typed replay APIs, limited to offline vLLM, single aggregated worker or 1P1D, attention DP=1, static pools, and speculation disabled ([#15626](https://github.com/ai-dynamo/dynamo/pull/15626)). Fixed the live driver to settle pending G2 transfers before starting a pass, resolving a panic that left workers stuck answering every request with "live Mocker engine is not running" ([#16555](https://github.com/ai-dynamo/dynamo/pull/16555)).
- **DGD Output Adapter for AISimulate:** Added a `dgd` output adapter so `aisimulate recommend --output dgd` can convert selected candidates into DynamoGraphDeployment manifests or Kustomize output ([#13765](https://github.com/ai-dynamo/dynamo/pull/13765)).
- **Offline Replay KVCR Fetch Hints:** Attached the `kv.fetch` hint from the KV router worker selection to offline replay in AISimulate. Replays now show what KVCR adds over native G2 ([#17856](https://github.com/ai-dynamo/dynamo/pull/17856)).

### Fault Tolerance & Observability

- **Backend Admission Control Gating:** Added admission control for Dynamo backends, reserving engine capacity and queuing bursts in a bounded FIFO, returning overload responses when requests cannot be admitted or queued ([#14369](https://github.com/ai-dynamo/dynamo/pull/14369)). Changed the default queue limit to `40000 / number_of_dp_ranks` per rank ([#17170](https://github.com/ai-dynamo/dynamo/pull/17170)). Made admission control opt-in, defaulting engine limits to unlimited and the queue to zero ([#17481](https://github.com/ai-dynamo/dynamo/pull/17481)).
- **Unified NVTX Profiling Switch:** Consolidated Rust and Python profiling behind a single `DYN_NVTX` environment variable, adding worker-side markers that separate Dynamo overhead from engine time in Nsight Systems captures ([#17334](https://github.com/ai-dynamo/dynamo/pull/17334)). Fixed NVTX color resolution so `DYN_NVTX=1` workers start under nsys without requiring matplotlib ([#17313](https://github.com/ai-dynamo/dynamo/pull/17313)).
- **Explicit ITL Histogram Buckets:** Added a `DYN_METRICS_ITL_BUCKETS` environment variable that lets deployments set exact frontend inter-token latency histogram boundaries instead of rounded log-spaced defaults, falling back to defaults if invalid ([#15131](https://github.com/ai-dynamo/dynamo/pull/15131)).
- **Per-Worker Request Phase Panels:** Added Grafana panels to the KV Routing row charting `dynamo_frontend_worker_active_requests` by prefill, decode, and total phases per worker, giving KV routing users visibility into this metric ([#15986](https://github.com/ai-dynamo/dynamo/pull/15986)).
- **Batched Output-Token Counter:** Changed per-request output-token counting to accumulate locally and flush to the shared counter every 64 tokens or on completion, cutting writes by about 60x ([#17067](https://github.com/ai-dynamo/dynamo/pull/17067)).
- **Operator Build Info Metric:** Added a `dynamo_operator_build_info` Prometheus gauge exposing version, git commit, build date, Go version, and platform as labels, letting operators identify deployed build metadata from metrics ([#17304](https://github.com/ai-dynamo/dynamo/pull/17304)).
- **Global Frontend Prometheus Metrics:** Added a `/metrics` endpoint exposing `dynamo_global_frontend_*` metrics for requests per pool, rejected requests, time to first byte, request duration, errors, and in-flight requests ([#17525](https://github.com/ai-dynamo/dynamo/pull/17525)).

### Kubernetes Deployment

- **DGDR v1beta2 Candidate Flow:** Added the experimental `nvidia.com/v1beta2` API for simulation-backed deployment searches, including `DynamoGraphDeploymentRequest`, `DynamoGraphDeploymentRun`, and `DynamoGraphDeploymentCandidate` resources ([#13603](https://github.com/ai-dynamo/dynamo/pull/13603)). Added lossless conversion between v1beta1 and v1beta2 and moved native defaults to CREATE admission ([#13744](https://github.com/ai-dynamo/dynamo/pull/13744)). Integrated the full candidate flow in Dynamo Operator from request admission through recommendation to a persisted candidate ([#17308](https://github.com/ai-dynamo/dynamo/pull/17308)).
- **DGDR AISimulate Schema Validation:** Added admission-time validation of AISimulate recommendation inputs on DGDR v1beta2 Requests and Runs against the pinned JSON Schema, so invalid fields fail at admission instead of job start ([#17518](https://github.com/ai-dynamo/dynamo/pull/17518)).
- **GMS Checkpoint Artifact Hardening:** Added per-shard digests to GMS checkpoint artifacts under a new v2 schema using BLAKE3, and verified shard bytes on restore so a failed check stops restore before a partial weight epoch is published ([#16146](https://github.com/ai-dynamo/dynamo/pull/16146)). Fixed Dynamo Operator to propagate the snapshot compatibility hash for explicit WaitForCheckpoint references ([#16655](https://github.com/ai-dynamo/dynamo/pull/16655)).
- **GMS V1 Per-GPU Processes:** Changed GMS V1 to run each GPU in its own process, naming V1 sockets by GPU UUID so engines need no fixed order ([#17339](https://github.com/ai-dynamo/dynamo/pull/17339)). Enabled restores to pull weights over RDMA from a ModelExpress peer instead of reading saved artifacts ([#17340](https://github.com/ai-dynamo/dynamo/pull/17340)), and changed allocations to span adjacent slabs instead of one 2 GiB reservation ([#17344](https://github.com/ai-dynamo/dynamo/pull/17344)).
- **Intel XPU Deployment Configs:** Added Kubernetes deployment templates for running SGLang on Intel XPU nodes, covering aggregated, router, disaggregated, and Planner variants with the `intel_xpu` attention backend ([#10023](https://github.com/ai-dynamo/dynamo/pull/10023)).
- **DisaggregatedSet Workload Provider:** Added DisaggregatedSet as a third durable DGD workload provider alongside component and Grove, with immutable provider selection and a `Ready=False` status reported when unavailable ([#12625](https://github.com/ai-dynamo/dynamo/pull/12625)).
- **GMS Support For XPU:** Enabled GPU Memory Service accounting for XPU devices with SGLang, preventing KV cache pools from being oversized ([#15412](https://github.com/ai-dynamo/dynamo/pull/15412)).
- **Controller-Manager Topology Spread:** Added a `controllerManager.topologySpreadConstraints` Helm passthrough defaulting to soft hostname-based spreading, preventing multiple controller-manager replicas from landing on the same node and losing availability together on node failure ([#15414](https://github.com/ai-dynamo/dynamo/pull/15414)).
- **Switchyard Model Routing Example:** Added a GAIE deployment example that routes requests through Switchyard model selection before Dynamo EPP worker selection, using SGLang to serve two Qwen model pools ([#15691](https://github.com/ai-dynamo/dynamo/pull/15691)).
- **Grove Rollout Budget Overrides:** Added support for per-component rollout budget overrides via DynamoGraphDeployment, with admission inferring target cliques automatically, and upgraded the bundled Grove API dependency to v0.1.0-alpha.15 ([#15725](https://github.com/ai-dynamo/dynamo/pull/15725)).
- **Split GBuild Deployment Contracts:** Added support for the new `deployment.v1.capnp.bin` build contract alongside the legacy `manifest.v2.capnp.bin`, letting operators migrate between formats ([#15900](https://github.com/ai-dynamo/dynamo/pull/15900)).
- **Per-DGD SSH Identity Isolation:** Added a dedicated client identity Secret and SSH key pair for each DynamoGraphDeployment, preventing one DGD's key from granting access to another DGD's Pods ([#16292](https://github.com/ai-dynamo/dynamo/pull/16292)).
- **Checkpoint Auto-Download:** Enabled Dynamo Operator to automatically fetch and cache a deployment's pinned Hugging Face checkpoint, holding the workload until the download completes before setting `CYBORG_WEIGHTS_PATH`, removing manual checkpoint copying ([#16893](https://github.com/ai-dynamo/dynamo/pull/16893)).
- **Active-Active PoolRelay Deployment:** Added a `DynamoPoolRelay` Kubernetes resource that deploys two active Relay Pods and a `<dgd>-pool-relay` Service, with configurable image, replica count, and environment independent of worker replicas ([#17347](https://github.com/ai-dynamo/dynamo/pull/17347)).
- **XPU LoRA DRA Templates:** Added Intel XPU deployment variants for text and multimodal vLLM LoRA examples using single-worker DRA templates with `gpu.intel.com` and `VLLM_TARGET_DEVICE=xpu`, with documented prerequisites ([#11745](https://github.com/ai-dynamo/dynamo/pull/11745)).
- **DGDR v1beta2 DGD Overrides:** Added one shared `spec.overrides.dgd` override that customizes every generated deployment, applied atomically and checked with a server-side dry run, so an invalid candidate stays visible with a `Valid=False` condition instead of disappearing ([#17683](https://github.com/ai-dynamo/dynamo/pull/17683)).
- **LPX Placement Units:** Scheduled LPX workloads from compiler-owned placement units for scheduling requests, Agent counts, and runtime inputs, while workloads without units keep the existing path and mixed formats are refused ([#18362](https://github.com/ai-dynamo/dynamo/pull/18362)).

### Dynamo Sidecar

- **Image-Aware KV Routing:** Added image-aware KV routing to the TensorRT-LLM OpenEngine Sidecar, forwarding frontend image identities through the negotiated engine contract when the engine advertises the version-1 capability, and normalized native multimodal KV events into Dynamo Router hash representation ([#17437](https://github.com/ai-dynamo/dynamo/pull/17437), [#18089](https://github.com/ai-dynamo/dynamo/pull/18089)).
- **Engine-Loss Drain And Migration:** Changed Sidecars to end requests interrupted by engine death or SIGTERM with migratable errors instead of HTTP 500 or a silently truncated stream, so the frontend migrates in-flight requests to another worker when `--migration-limit > 0` ([#17710](https://github.com/ai-dynamo/dynamo/pull/17710)). Added an optional `engine_lost()` hook on `LLMEngine` that withdraws the worker from discovery, drains prefill, and exits so its supervisor restarts it ([#17727](https://github.com/ai-dynamo/dynamo/pull/17727)).
- **Explicit Multinode Sidecar Roles:** Added an explicit-role multinode Sidecar contract to the Operator for SGLang, with leader and worker PodTemplates and rejection of Sidecars using a component PodTemplate ([#16685](https://github.com/ai-dynamo/dynamo/pull/16685)). Extended the contract to vLLM, removing Operator engine flag parsing ([#17216](https://github.com/ai-dynamo/dynamo/pull/17216)), and to TensorRT-LLM, where the component owns MPI launch while the Operator injects `DYNAMO_RANK` and `DYNAMO_LEADER_ADDRESS` ([#17559](https://github.com/ai-dynamo/dynamo/pull/17559)).
- **LPX Sidecar Support:** Added `dynamo-sidecar lpx`, serving LPX engines aggregated or as decode workers behind a vLLM prefill worker, rejecting logprobs, guided decoding, and multimodal input ([#16998](https://github.com/ai-dynamo/dynamo/pull/16998)).
- **SGLang Sidecar Auto-Restart:** Made the SGLang Sidecar follow SGLang's `WatchEngineState` stream and exit with code 1 when SGLang crashes, so its supervisor restarts and re-registers it automatically ([#17972](https://github.com/ai-dynamo/dynamo/pull/17972)).
- **SGLang Sidecar Structural Tags:** Enabled structural tag publication by default in the SGLang Sidecar, with a new `--dyn-structural-tag`/`DYN_STRUCTURAL_TAG` flag, fixing truncated tool-call arguments exposed when `max_tokens` cuts off a guided-JSON tool call ([#16494](https://github.com/ai-dynamo/dynamo/pull/16494)).
- **OpenEngine Sidecar Multimodal Input:** Added image, video, and audio URL and data URI inputs to the TensorRT-LLM OpenEngine Sidecar, preserving mixed prompt order and caller UUIDs across aggregated and disaggregated requests and supporting audio engines like Whisper. Capabilities resolve at startup, and requests are rejected when context-window limits cannot be enforced ([#16613](https://github.com/ai-dynamo/dynamo/pull/16613), [#16871](https://github.com/ai-dynamo/dynamo/pull/16871), [#16870](https://github.com/ai-dynamo/dynamo/pull/16870), [#18078](https://github.com/ai-dynamo/dynamo/pull/18078)).
- **TensorRT-LLM Liveness Restart:** Added gRPC liveness monitoring to the TensorRT-LLM Sidecar so it exits via `engine_lost()` when TensorRT-LLM stops serving, letting its supervisor restart and re-register it once recovered ([#17973](https://github.com/ai-dynamo/dynamo/pull/17973)).
- **vLLM Sidecar Runtime Handling:** Made the vLLM Sidecar token-only, so the frontend decoder handles detokenization, stop matching, and cancellation ([#17324](https://github.com/ai-dynamo/dynamo/pull/17324)). Added a gRPC health watch that withdraws the worker from discovery and restarts the Sidecar when vLLM stops serving ([#17728](https://github.com/ai-dynamo/dynamo/pull/17728)).

### SGLang

- **SGLang Native Generate Passthrough:** Routed SGLang's native `/generate` endpoint through the generate pipeline with correct prefill/decode outputs ([#16158](https://github.com/ai-dynamo/dynamo/pull/16158)), and added output token reporting so the KV Router tracks TTFT, ITL, and output length ([#16504](https://github.com/ai-dynamo/dynamo/pull/16504)). Made the SSE event cap configurable via `--native-http-max-event-bytes` ([#16518](https://github.com/ai-dynamo/dynamo/pull/16518)), upgraded `tokio-util` and removed a response clone ([#16765](https://github.com/ai-dynamo/dynamo/pull/16765)), and shortened `pool_idle_timeout` to 2 seconds ([#16974](https://github.com/ai-dynamo/dynamo/pull/16974)).
- **Restricted Scoring Validation Rules:** Rejected scoring requests that reference unsupported, stale, or unavailable workers, matching only model identity, tokenizer, worker incarnation, and registered aliases to prevent silent retargeting during worker churn ([#15851](https://github.com/ai-dynamo/dynamo/pull/15851)).
- **SGLang Router Hint Support:** Enabled the KV state agent to use SGLang's KVCR linker inventory to generate router hints, currently limited to TP1 configurations ([#17655](https://github.com/ai-dynamo/dynamo/pull/17655)).
- **SGLang Worker GC Freeze:** Aligned worker startup with SGLang's warmup sequence before the opt-in `--freeze-gc-after-init` garbage-collection freeze runs ([#17778](https://github.com/ai-dynamo/dynamo/pull/17778)).

### TensorRT-LLM

- **Triton Embeddings Endpoint Support:** Added OpenAI `POST /v1/embeddings` support to the Triton backend via an opt-in `--task embed` flag ([#15690](https://github.com/ai-dynamo/dynamo/pull/15690)), and fixed BF16 input handling to prevent unsupported tensor errors ([#16506](https://github.com/ai-dynamo/dynamo/pull/16506)).
- **TensorRT-LLM KV Routing Affinity:** Enabled KV-cache routing and subagent affinity for TensorRT-LLM via OpenEngine, discovering per-rank KV event sources and forwarding attention-DP ranks with parent-affinity hints across prefill and decode ([#15087](https://github.com/ai-dynamo/dynamo/pull/15087)).

### vLLM

- **vLLM Protocol Version Compatibility:** Upgraded vLLM reasoning controls to align with the vLLM protocol version, forwarding reasoning status and chat template arguments so tool call behavior correctly reflects whether a reasoning parser is active ([#15550](https://github.com/ai-dynamo/dynamo/pull/15550)). Added a workflow that compares vLLM request and response schemas against Dynamo to catch compatibility drift ([#15921](https://github.com/ai-dynamo/dynamo/pull/15921)).
- **vLLM Request Option Forwarding:** Forwarded `vllm_xargs` to vLLM `SamplingParams.extra_args` and raised the `/v1/completions` `logprobs` cap ([#15281](https://github.com/ai-dynamo/dynamo/pull/15281)). Delivered OpenAI `logit_bias` to the vLLM backend instead of discarding it, and rejected duplicate token id keys with a 400 ([#16303](https://github.com/ai-dynamo/dynamo/pull/16303)). Passed `renderer_num_workers` and `mm_processor_cache_gb` into vLLM's `ModelConfig`, preserving defaults when omitted ([#17797](https://github.com/ai-dynamo/dynamo/pull/17797)).
- **Opt-in Worker GC Freeze:** Added an opt-in `--freeze-gc-after-init` flag (`DYN_VLLM_FREEZE_GC_AFTER_INIT`) that freezes the garbage collector after engine init, avoiding gen2 pauses that caused HTTP 529 bursts at high load ([#16106](https://github.com/ai-dynamo/dynamo/pull/16106)).
- **Audio Transcription Endpoint:** Added an OpenAI-compatible `POST /v1/audio/transcriptions` endpoint backed by a dedicated vLLM worker, supporting model routing, health checks, request cancellation, and a 23 MiB upload limit ([#16208](https://github.com/ai-dynamo/dynamo/pull/16208)).

### Infrastructure Modernization

- **Velo TCP And UCX Transport:** Added an optional Velo response plane with TCP and UCX/RDMA support, configurable via `DYN_RESPONSE_PLANE` and `DYN_VELO_RESPONSE_TRANSPORT`, keeping TCP as default ([#15231](https://github.com/ai-dynamo/dynamo/pull/15231)).

### General

- **Payload Size Reduction:** Removed the replay prompt token array once migration retries ended and dropped a redundant copy during preprocessing ([#16223](https://github.com/ai-dynamo/dynamo/pull/16223)), and trimmed worker response frames by omitting unset fields and the default `output_type`, cutting mocker token frames from 138 to 45 bytes ([#17110](https://github.com/ai-dynamo/dynamo/pull/17110)).
- **Native Scoring Validation:** Added strict validation for SGLang prefill-only scoring requests, rejecting malformed, partial, or mismatched results and verifying answer token alignment ([#15850](https://github.com/ai-dynamo/dynamo/pull/15850)).

## Recipes

### New Recipes

Most new recipes run on a model-specific container instead of the stock 1.7.0 runtime images. Each recipe below names the container it needs.

- **Muse Spark Open NVFP4 Recipes:** Requires the custom [sglang-runtime:1.6.0-muse-spark-open-dev.1](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/ai-dynamo/containers/sglang-runtime/tags) or [vllm-runtime:1.6.0-muse-spark-open-dev.1](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/ai-dynamo/containers/vllm-runtime/tags) containers. Added Dynamo deployment recipes for `meta-models/Muse-Spark-Open-816B-A42B-NVFP4` on GB200 and GB300, covering SGLang and experimental vLLM targets ([#16553](https://github.com/ai-dynamo/dynamo/pull/16553)). Renamed vLLM components to a short `worker` name to satisfy naming limits ([#16566](https://github.com/ai-dynamo/dynamo/pull/16566)), and changed recipe page tables to highlight-only rows for visibility ([#16654](https://github.com/ai-dynamo/dynamo/pull/16654)).
- **MiniMax M3.1 Recipes:** Requires the custom [vllm-runtime:1.6.0-minimax-m3.1-flash-dev.1](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/ai-dynamo/containers/vllm-runtime/tags) or [sglang-runtime:1.6.0-minimax-m3.1-flash-dev.1](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/ai-dynamo/containers/sglang-runtime/tags) or [tensorrtllm-runtime:1.6.0-minimax-m3.1-flash-dev.1](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/ai-dynamo/containers/tensorrtllm-runtime/tags) containers. Added aggregated MiniMax M3.1 recipes for vLLM, SGLang and TensorRT-LLM on B200 and GB300, serving MiniMax-M3.1-Flash weights at 1M context with prefix caching and an FP8 KV cache ([#17156](https://github.com/ai-dynamo/dynamo/pull/17156)).
- **DeepSeek-V4.1-Flash vLLM Recipes:** Requires the custom [vllm-runtime:1.6.0-deepseek-v4.1-flash-dev.2](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/ai-dynamo/containers/vllm-runtime/tags) container. Added vLLM deployment recipes for DeepSeek-V4.1-Flash on B200, GB200, and H200, covering aggregated and disaggregated serving with benchmark results ([#15146](https://github.com/ai-dynamo/dynamo/pull/15146)).
- **GLM-5.3-Flash SGLang Recipes:** Requires the custom [sglang-runtime:1.6.0-glm-5.3-flash-dev.1](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/ai-dynamo/containers/sglang-runtime/tags) container. Added SGLang deployment recipes for GLM-5.3-Flash on GB200 with aggregated and disaggregated TP4/EP4 configurations, and removed its experimental designation in the recipe catalog and docs ([#15752](https://github.com/ai-dynamo/dynamo/pull/15752)).
- **Motif-3 3P1D Serving Recipe:** Requires the custom [vllm-runtime:1.5.0-motif-3-dev.2](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/ai-dynamo/containers/vllm-runtime/tags) container. Added a Motif-3 disaggregated serving recipe with KV-aware routing and NIXL transfer across three prefill workers and one decode worker on eight B200 GPUs ([#16314](https://github.com/ai-dynamo/dynamo/pull/16314)).
- **Nemotron Super VL Recipes:** The open-source recipes require the custom [vllm-runtime:1.6.0-nemotron-3.5-super-vl-dev.1](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/ai-dynamo/containers/vllm-runtime/tags) or [tensorrtllm-runtime:1.6.0-nemotron-3.5-super-vl-dev.1](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/ai-dynamo/containers/tensorrtllm-runtime/tags) containers; the certified recipes run on the stock [vllm-runtime-enterprise:1.7.0](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/ai-dynamo/containers/vllm-runtime-enterprise/tags) image. Added deployment recipes for Nemotron 3.5 Super VL 120B-A12B, covering model download, caching, and aggregated and disaggregated serving on Hopper, Blackwell, and Rubin GPUs for TensorRT-LLM and vLLM backends ([#16544](https://github.com/ai-dynamo/dynamo/pull/16544)), plus certified aggregated and disaggregated vLLM recipes on B200 ([#19219](https://github.com/ai-dynamo/dynamo/pull/19219)).
- **Muse Spark TensorRT-LLM Recipes:** Requires the custom [tensorrtllm-runtime:1.6.0-muse-spark-open-dev.1](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/ai-dynamo/containers/tensorrtllm-runtime/tags) container. Added TensorRT-LLM aggregated deployment recipes for Muse-Spark-Open-816B-A42B-NVFP4 on GB200 and GB300, documented with accuracy results on the recipe page ([#16567](https://github.com/ai-dynamo/dynamo/pull/16567)).
- **Beam-1.0-501B-A23B Recipes:** Requires the custom [sglang-runtime:1.6.0-beam-1.0-501b-dev.1](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/ai-dynamo/containers/sglang-runtime/tags) or [vllm-runtime:1.6.0-beam-1.0-501b-dev.1](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/ai-dynamo/containers/vllm-runtime/tags) containers. Added 20 deployment profiles and website documentation for Reflection's Beam-1.0-501B-A23B model, covering SGLang and vLLM in aggregated and disaggregated serving on H200, B200, B300, GB200, and GB300 hardware ([#16666](https://github.com/ai-dynamo/dynamo/pull/16666)).
- **Cosmos3 Nano Reasoner Recipe:** Runs on the [Cosmos3 NIM 2.1.0](https://catalog.ngc.nvidia.com/orgs/nim/teams/nvidia/containers/cosmos3/tags) container. Added an experimental 8x H200 deployment recipe for Cosmos3 Nano Reasoner, showing session affinity delivered 36% to 76% more requests per second than round-robin routing ([#17305](https://github.com/ai-dynamo/dynamo/pull/17305)).
- **Mistral Large 4 Recipes:** Requires the custom [vllm-runtime:1.7.0-mistral-large-4-dev.1](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/ai-dynamo/containers/vllm-runtime/tags) container. Added deployment recipes for Mistral Large 4 on GB300 and Vera Rubin, supporting aggregated and disaggregated vLLM serving with NVFP4 weights, speculative decoding, and CPU KV offload ([#17595](https://github.com/ai-dynamo/dynamo/pull/17595)).

### Recipe Updates

- **Kimi-K3 SGLang Image Update:** Upgraded Kimi-K3 SGLang recipes to the sglang-runtime:1.5.1-kimi-k3-post.1 image, set `SGLANG_FORCE_COARSE_WAR_BARRIER=1` on workers, and refreshed GB300 performance numbers ([#15658](https://github.com/ai-dynamo/dynamo/pull/15658)).
- **DeepSeek V4 Indexer Cache Fix:** Replaced the removed `use_fp4_indexer_cache` key with `indexer_kv_dtype: "mxfp4"` in the DeepSeek V4 recipes, fixing worker argument parsing failures on the newer vLLM runtime image ([#18236](https://github.com/ai-dynamo/dynamo/pull/18236)).
- **SGLang Recipe Flag Removal:** Removed the `--prefill-round-robin-balance` argument from the DeepSeek-R1 SGLang disaggregated recipe, since SGLang removed it and the decode worker rejected it at startup ([#18437](https://github.com/ai-dynamo/dynamo/pull/18437)).
- **GLM Recipes Stock SGLang Image:** Moved GLM-5.2/5.3 SGLang B200 and H200 recipes to the stock `sglang-runtime:1.5.1` image, switched disaggregated transfer to Mooncake, and fixed an H200 decode KV pool size smaller than a max-length request ([#15590](https://github.com/ai-dynamo/dynamo/pull/15590)).
- **MiniMax M3 Health Probe Fix:** Added optional Kustomize components that extend liveness and readiness probe budgets for MiniMax M3 AGG and DISAGG workers, preventing cold FMHA compilation from triggering restarts and HTTP 404 errors ([#16309](https://github.com/ai-dynamo/dynamo/pull/16309)).
- **DeepSeek-R1 Hopper Decode Budget:** Set the decode batched-token budget in the DeepSeek-R1 Hopper vLLM disaggregated recipe ([#18935](https://github.com/ai-dynamo/dynamo/pull/18935)).

## Bug Fixes

### Scheduling

- **Transcription Router Plugin Selectors:** Fixed transcription model registration by passing plugin instance selectors to the router, so RoundRobin, Random, and LeastLoaded modes build correctly and the model appears in `/v1/models` ([#18116](https://github.com/ai-dynamo/dynamo/pull/18116), [#18318](https://github.com/ai-dynamo/dynamo/pull/18318)).
- **Disaggregated Prefill Cancellation Propagation:** Linked the client context to the selected remote prefill context in Dynamo Router so a client disconnect before the first output also stops remote prefill and decode bootstrap work ([#14775](https://github.com/ai-dynamo/dynamo/pull/14775)). Added peer-work cancellation on disaggregated request failures, canceling the matching prefill on decode capacity rejection and propagating prefill failures to terminate the decode leg ([#16766](https://github.com/ai-dynamo/dynamo/pull/16766)), later extending this cancellation propagation further ([#18475](https://github.com/ai-dynamo/dynamo/pull/18475)).
- **FPM Heartbeat Queued-Request Reporting:** Fixed vLLM FPM heartbeats that reported an empty worker during long forward passes by tracking each live `SchedulerOutput` until its output was processed ([#18321](https://github.com/ai-dynamo/dynamo/pull/18321)).
- **Router Trace Context Propagation:** Fixed context loss across Python router boundaries by forwarding request identity, cancellation, and trace context through Dynamo Router and KvRouter bridge ([#14264](https://github.com/ai-dynamo/dynamo/pull/14264)).
- **KV Router Shutdown Cancellation:** Fixed shutdown handling by racing selection and reservation against the cancellation token, releasing claims cleanly, and preserved overlap calculations for workers missing a load projection ([#14994](https://github.com/ai-dynamo/dynamo/pull/14994)).
- **Worker Topology Reconciliation Fix:** Fixed a KV router bug where a worker deletion followed by re-registration under the same ID let the replacement inherit the old worker's bookings, by applying topology updates synchronously ([#15010](https://github.com/ai-dynamo/dynamo/pull/15010)).
- **Session Affinity Preservation Fixed:** Fixed session affinity IDs being dropped during chat processor preprocessing for `--dyn-chat-processor vllm|sglang`, ensuring routed requests retain proper routing ([#15333](https://github.com/ai-dynamo/dynamo/pull/15333)).
- **Hybrid Cache Event Filtering:** Fixed Dynamo Router to filter non-main-attention recurrent events before validating block geometry, preventing valid hybrid events from quarantining the cache-owner stream ([#15535](https://github.com/ai-dynamo/dynamo/pull/15535)).
- **Relay Cached Snapshot Recovery:** Fixed replay of Stored, Removed, and Cleared events in order and filtered admission candidates against final block ownership, preventing the InvalidBlockSequence error during recovery ([#16167](https://github.com/ai-dynamo/dynamo/pull/16167)).
- **Planner Signal Health:** Rejected unhealthy forward-pass-metrics observations and distinguished missing metadata from normal warmup, letting fresh idle observations release surplus replicas even when the performance model was cold ([#16602](https://github.com/ai-dynamo/dynamo/pull/16602)).
- **Soft-Affinity DP Rank Fallback:** Fixed builtin routing to stop carrying a soft-affinity session's data-parallel rank to a fallback worker, preventing SGLang from rejecting out-of-range ranks ([#16721](https://github.com/ai-dynamo/dynamo/pull/16721)).
- **Fail-Closed Prefill Activation:** Fixed the disaggregated router to return a retryable `WorkerUnavailable` (HTTP 503) instead of forwarding requests to a decode-only worker during prefill activation, preventing bogus 500 errors ([#16736](https://github.com/ai-dynamo/dynamo/pull/16736)).
- **Released GIL During FPM Init:** Released the Python GIL during FpmEventRelay and FpmDirectPublisher initialization, preventing constructor waits from blocking Python callbacks that need the GIL ([#16742](https://github.com/ai-dynamo/dynamo/pull/16742)).
- **Skip Self-Echo Replica Ingress:** Fixed replica fan-in to exclude each frontend's own outbound publisher, cutting ingested replica events by 25-45% and reducing busier frontend CPU usage by 42% ([#17114](https://github.com/ai-dynamo/dynamo/pull/17114)).
- **SGLang Multimodal Routing Fallback:** Kept KV routing working on SGLang builds that use engine-owned multimodal pad values by routing on the text before the first image or video block, and stopped sending image identities that Kimi K2.5 and K3 reject ([#17126](https://github.com/ai-dynamo/dynamo/pull/17126)).
- **Direct-Mode KV Metrics Scoping:** Stopped direct-mode Frontend Sidecars from subscribing to every worker's `kv_metrics` stream and enforcing busy-worker thresholds, fixing socket-cap failures and OOM restarts at large worker scale ([#17237](https://github.com/ai-dynamo/dynamo/pull/17237)).
- **Router Bypass Marker Fix:** Fixed the KV router so the `x-bypass-remote-prefill` annotation is only forwarded when a client requests it via `nvext.annotations`, preventing stream aborts in OpenAI SDK clients ([#17268](https://github.com/ai-dynamo/dynamo/pull/17268)).
- **Prefill Booking Release On Retry:** Fixed Migration to release a failed decode's prefill scheduler booking before retrying under the same request ID, preventing HTTP 500 errors during decode worker failover ([#17455](https://github.com/ai-dynamo/dynamo/pull/17455)).
- **Disagg Role Flag Restoration:** Fixed TensorRT-LLM and SGLang profiler configs to re-apply disaggregation role flags, matching vLLM behavior, preventing workers from silently running in aggregated mode ([#17469](https://github.com/ai-dynamo/dynamo/pull/17469)).
- **Hub Checkpoint Size Fix:** Fixed `get_model_weight_size_from_hub` to size models from actual checkpoint files instead of a parameter-count estimate, correcting overstated sizes for quantized checkpoints by 2-3x ([#17563](https://github.com/ai-dynamo/dynamo/pull/17563)).
- **Frontend-Agnostic Worker Scaling:** Fixed Dynamo Planner to stop blocking prefill and decode worker scaling when only the Frontend component is unready, preventing workers from freezing at their last replica count ([#17627](https://github.com/ai-dynamo/dynamo/pull/17627)).
- **Scale-from-Zero DGDSA Bootstrap:** Fixed Dynamo Planner to recover a scaling-adapter component from zero replicas while its parent deployment is still unready, preventing a scale-from-zero deadlock ([#14194](https://github.com/ai-dynamo/dynamo/pull/14194)).
- **KV Router Indexer Correctness Fix:** Fixed the compressed radix-tree KV indexer overcounting worker cache coverage after evictions, including stale lookup rewrites and an equal-size skip that missed divergent workers ([#16032](https://github.com/ai-dynamo/dynamo/pull/16032), [#16033](https://github.com/ai-dynamo/dynamo/pull/16033), [#16265](https://github.com/ai-dynamo/dynamo/pull/16265)). Reclaimed dead leaves as they die instead of waiting on a periodic sweep ([#16313](https://github.com/ai-dynamo/dynamo/pull/16313)), and improved write throughput ([#16134](https://github.com/ai-dynamo/dynamo/pull/16134), [#17259](https://github.com/ai-dynamo/dynamo/pull/17259)).
- **Expired Decode Queue Prefill Cancel:** Fixed Dynamo Router to cancel in-flight prefill when a request's decode queue deadline expires before dispatch ([#19109](https://github.com/ai-dynamo/dynamo/pull/19109)).
- **EPP Async Tokenization Offload:** Moved Endpoint Picker (EPP) tokenization off async worker threads and added per-stage latency metrics ([#18858](https://github.com/ai-dynamo/dynamo/pull/18858)).
- **Profiler & Planner Model Fixes:** Preserved the selected prefill context-parallelism setting in the RAPID MoE performance model ([#18876](https://github.com/ai-dynamo/dynamo/pull/18876)), restricted the PyNvVideoCodec VRAM reservation to video topologies ([#18863](https://github.com/ai-dynamo/dynamo/pull/18863)), and recorded the installed `aisim` version in Planner Gym execution signatures ([#18955](https://github.com/ai-dynamo/dynamo/pull/18955)).

### Frontend & Agents

- **Structural-Tag Guidance Fixes:** Fixed `tool_choice: null` being treated as skip on the SGLang path ([#16373](https://github.com/ai-dynamo/dynamo/pull/16373)), corrected the `qwen3_coder` structural tag trigger exclusion ([#17676](https://github.com/ai-dynamo/dynamo/pull/17676)), and reported which parsers support structural-tag guided decoding ([#17255](https://github.com/ai-dynamo/dynamo/pull/17255)).
- **Rejected Invalid Tool-Choice Requests:** Rejected named `tool_choice` entries missing `name` instead of forwarding them ([#17309](https://github.com/ai-dynamo/dynamo/pull/17309)), and omitted automatic tool choice when no tools were provided ([#17914](https://github.com/ai-dynamo/dynamo/pull/17914)). Applied the single-tool response limit after validation ([#16079](https://github.com/ai-dynamo/dynamo/pull/16079)) and aligned Messages error envelopes with matching request IDs ([#17367](https://github.com/ai-dynamo/dynamo/pull/17367)).
- **Tool Schema Reference Conflicts Fix:** Fixed the Rust frontend's `tool_choice="required"` JSON-schema fallback so each tool's parameters stay isolated under its own definition, preventing collisions between tools with identical `$defs` names ([#15869](https://github.com/ai-dynamo/dynamo/pull/15869)), and extended this isolation to schemas using document-local references without a root `$defs` ([#16780](https://github.com/ai-dynamo/dynamo/pull/16780)).
- **Responses Function Tool Fidelity:** Normalized `tool_choice: "auto"` to the backend default when no function tools were declared, fixing vLLM request validation failures while preserving explicit `none` and existing tool choices ([#17105](https://github.com/ai-dynamo/dynamo/pull/17105)). Echoed a `null` `description` on Responses function tools in the unary body and stream events for strict validator compatibility ([#18324](https://github.com/ai-dynamo/dynamo/pull/18324)). Kept every declared tool in the rendered prompt when `tool_choice: {"type": "allowed_tools"}` restricts only which calls are permitted ([#18429](https://github.com/ai-dynamo/dynamo/pull/18429)).
- **Reported Cached-Token Usage:** Reported engine-provided cached-token usage before generation completes in the vLLM and SGLang token-streaming adapters, emitting usage on the first usable report per choice, when prompt or cache metadata changes, and at completion ([#14932](https://github.com/ai-dynamo/dynamo/pull/14932)), and added `usage.input_tokens_details.cache_write_tokens` to streaming and non-streaming Responses API payloads, defaulted to `0` when absent ([#15103](https://github.com/ai-dynamo/dynamo/pull/15103)).
- **Chat Logprob And Token-ID Fidelity:** Fixed missing prompt logprobs and token IDs in the vLLM and SGLang chat processors, preserving metadata after stops and correct counts in aggregated and disaggregated decode ([#15879](https://github.com/ai-dynamo/dynamo/pull/15879)), and stopped dropped, duplicated, or reordered prompt and completion token IDs and logprobs across SGLang and Rust chat-parser routes ([#18085](https://github.com/ai-dynamo/dynamo/pull/18085)).
- **Tool-Call Streaming Buffering Fix:** Reworked the vLLM chat processor to buffer tool text until a call closes and parse it once, giving parallel calls sequential indices instead of merged or streamed content ([#15829](https://github.com/ai-dynamo/dynamo/pull/15829)). Fixed a tool-call opener split at a reasoning block boundary that leaked as plain text ([#16965](https://github.com/ai-dynamo/dynamo/pull/16965)).
- **vLLM Stream Release Fix:** Released the routed vLLM stream after a local stop finished, preserving terminal usage and prompt logprobs ([#14325](https://github.com/ai-dynamo/dynamo/pull/14325)).
- **Worker Invalid Argument Propagation:** Fixed error handling so typed `InvalidArgument` rejections from workers now propagate as HTTP 400 responses instead of opaque 500 errors, returning the worker's actual rejection message ([#15902](https://github.com/ai-dynamo/dynamo/pull/15902)).
- **Refusal Content Loss Fix:** The `/v1/responses` adapter now preserves non-empty structured refusal text instead of dropping it, surfacing it as its own output part in unary and streaming responses ([#16093](https://github.com/ai-dynamo/dynamo/pull/16093)).
- **Rejected Incompatible Chat Processors:** Rejected `--dyn-chat-processor vllm/sglang` when combined with `--interactive` or `--kserve-grpc-server`, since these modes silently fell back to native preprocessing instead of erroring ([#16290](https://github.com/ai-dynamo/dynamo/pull/16290)).
- **Dotted Tool Name Validation:** Fixed validation to accept dots in tool names like `my-tool.v2` and `server.tool`, which were previously rejected with a 400 error ([#16482](https://github.com/ai-dynamo/dynamo/pull/16482)).
- **Native Generate Session Context:** Fixed native generate requests for SGLang and vLLM to carry agent context from request headers, so session-aware classifiers correctly apply admission, pause, resume, and release ([#16489](https://github.com/ai-dynamo/dynamo/pull/16489)).
- **Explicit Anthropic Thinking Disablement:** Fixed Anthropic-to-chat conversion to preserve an explicit `thinking: {"type":"disabled"}` setting on `/v1/messages`, stopping models like Qwen3 from defaulting to thinking-enabled templates ([#16608](https://github.com/ai-dynamo/dynamo/pull/16608)).
- **Server-Generated Internal Request IDs:** Fixed concurrent requests sharing a client-supplied ID from overwriting each other's state, causing HTTP 500 errors. Dynamo Frontend now generates an internal ID per request ([#17032](https://github.com/ai-dynamo/dynamo/pull/17032)).
- **Gemma4 Reasoning Marker Fix:** Fixed leakage of empty reasoning markers into response content when Gemma4 reasoning and tool-call parsers were paired, stopping stray markers from being read aloud by downstream consumers ([#17486](https://github.com/ai-dynamo/dynamo/pull/17486)).
- **GLM Reasoning Content Fix:** Fixed GLM models from emitting reasoning text into `content` instead of `reasoning_content`, and aligned backend reasoning gates with the prompt's reasoning state ([#17660](https://github.com/ai-dynamo/dynamo/pull/17660)).
- **Early Tool Call Streaming:** Fixed Messages streaming to emit parser-completed tool call blocks as soon as each call's identity and arguments are valid, rather than waiting for turn completion, letting clients consume tools earlier ([#17750](https://github.com/ai-dynamo/dynamo/pull/17750)).
- **MiniMax M3 Guided Output:** Fixed empty `content` and `reasoning_content` in MiniMax M3 chat completions using `guided_json`, `guided_regex`, `guided_choice`, or `guided_grammar`, also preserving content without a `finish_reason` or `<mm:think>` block ([#16704](https://github.com/ai-dynamo/dynamo/pull/16704)).
- **Responses API Logprobs Fix:** Fixed `/v1/responses` returning empty `logprobs` when a client requested them with `include` and `top_logprobs`, so per-token scores now arrive on `output_text` in streaming and non-streaming responses ([#18130](https://github.com/ai-dynamo/dynamo/pull/18130)).
- **Anthropic Stream Stop Sequence Fix:** Fixed streaming `/v1/messages` responses omitting `stop_sequence` from the final `message_delta` when no stop sequence matched, which made strict Anthropic clients and schema validators reject the stream ([#18694](https://github.com/ai-dynamo/dynamo/pull/18694)).
- **Kimi K3 Tool-Call ID Fix:** Fixed Kimi K3 tool calls sharing an ID when the model repeated an index, so each call now gets a unique ID and separate call events ([#18485](https://github.com/ai-dynamo/dynamo/pull/18485)).
- **Non-Terminating Guided Grammar Rejection:** Rejected `/v1/completions` guided grammars whose root rule cannot terminate instead of returning HTTP 500 ([#18698](https://github.com/ai-dynamo/dynamo/pull/18698)).
- **SGLang Tool-Call Delimiter Gating:** Gated SGLang tool-call parsing on delimiter token IDs so regular text is not misparsed as tool calls ([#19082](https://github.com/ai-dynamo/dynamo/pull/19082)).

### Multimodal & Diffusion

- **NIXL Multimodal Transfer Reliability:** Added rollback for failed buffer or metadata preparation to restore receiver descriptors ([#15482](https://github.com/ai-dynamo/dynamo/pull/15482)), released shared memory and unpublished registrations when preparation fails ([#15500](https://github.com/ai-dynamo/dynamo/pull/15500)), returned typed transfer errors to prevent silent fallback to text-only requests ([#15837](https://github.com/ai-dynamo/dynamo/pull/15837)), added Connector warmup to create NIXL agents at loader construction ([#17060](https://github.com/ai-dynamo/dynamo/pull/17060)), and validated RDMA metadata before borrowing embedding buffers ([#17935](https://github.com/ai-dynamo/dynamo/pull/17935)).
- **NVDEC Frame Preservation Fix:** Fixed the NVDEC adapter returning later-frame pixels at earlier sampled indices by copying CPU `uint8` frames before the next decode ([#17963](https://github.com/ai-dynamo/dynamo/pull/17963)).
- **Media Decode Error Handling:** Fixed image loading to accept multi-picture JPEGs (MPO) by loading their primary frame instead of rejecting with 415, relying on the `formats=` allowlist for enforcement ([#16023](https://github.com/ai-dynamo/dynamo/pull/16023)). Changed media fetch and decode failures for `image_url` and `video_url` to return HTTP 400 with a short modality-specific message, hiding the URL and payload while logging full cause ([#16492](https://github.com/ai-dynamo/dynamo/pull/16492)).
- **Video Input Validation Hardening:** Rejected malformed video batch items before load coroutines started and rejected decoded video data when frontend decoding is disabled ([#15208](https://github.com/ai-dynamo/dynamo/pull/15208)). Derived missing video duration from stream packets, normalized timestamps, and checked frame allocation limits safely ([#15816](https://github.com/ai-dynamo/dynamo/pull/15816)), and bounded the Qwen3-VL example to four frames while reporting accurate processor and decoder status ([#17701](https://github.com/ai-dynamo/dynamo/pull/17701)).
- **SGLang Diffusion Multi-Image Support:** Fixed the SGLang image diffusion handler to honor the OpenAI `n` parameter, generating the requested number of images (1-10, rejected outside that range) instead of only one ([#12970](https://github.com/ai-dynamo/dynamo/pull/12970)).
- **Egress Proxy Exemption:** Fixed the connect-time resolver to exempt the configured proxy only on connections routed through it, preventing SSRF bypass on direct fetches ([#15780](https://github.com/ai-dynamo/dynamo/pull/15780)).
- **DeepStack Cache Sizing Fix:** Fixed the multimodal embedding cache budget to charge entries by their encoder output width, preventing DeepStack models like Qwen3-VL from exceeding `multimodal_embedding_cache_capacity_gb` and fixed evicted entries being saved ([#17249](https://github.com/ai-dynamo/dynamo/pull/17249)).
- **Image Step Accounting Fix:** Fixed Dynamo Frontend image generation path to drop the reported step count when a chunk omits `nvext` accounting, instead of reusing another chunk's count ([#18428](https://github.com/ai-dynamo/dynamo/pull/18428)).
- **Image-Edit Download Cancellation Fix:** Fixed vLLM-Omni workers continuing to download a remote reference image after the client disconnected from `/v1/images/edits`, which held the request until a 30-second timeout ([#18572](https://github.com/ai-dynamo/dynamo/pull/18572)).
- **Multimodal Input Validation:** Rejected unsupported modalities before decoding ([#18877](https://github.com/ai-dynamo/dynamo/pull/18877)) and reported unrecognized video inputs as HTTP 415 ([#18878](https://github.com/ai-dynamo/dynamo/pull/18878)).
- **Diffusion Step Count Reporting:** Fixed the vLLM-Omni stage router to report the requested `nvext.usage.num_inference_steps` in disaggregated image generation responses ([#18875](https://github.com/ai-dynamo/dynamo/pull/18875)).

### Fault Tolerance & Observability

- **Health-Check Canary Fixes:** Reset the endpoint health-check canary on engine progress instead of publish success, so busy decode workers are not marked unhealthy when clients disconnect early ([#15738](https://github.com/ai-dynamo/dynamo/pull/15738)). Added native `AsyncOmni.check_health()` support, validated canary overrides at startup, and tightened custom inference probes to require completed results ([#15827](https://github.com/ai-dynamo/dynamo/pull/15827)).
- **Router Worker State Gauges:** Added `dynamo_frontend_router_workers` and `dynamo_frontend_router_worker_state` gauges showing per-worker state and rejection reasons ([#14606](https://github.com/ai-dynamo/dynamo/pull/14606)).
- **Migration Token Count Fix:** Fixed usage reporting after a migration so replayed tokens are no longer double-counted in prompt_tokens and total_tokens, correcting inflated stats for retried requests ([#15395](https://github.com/ai-dynamo/dynamo/pull/15395)).
- **Single-Flight Metrics Scrape Gate:** Fixed `/metrics` rendering to reuse an in-flight or recently completed render instead of running it synchronously on every scrape, preventing overlapping renders from starving the asyncio loop on loaded Python workers ([#16391](https://github.com/ai-dynamo/dynamo/pull/16391)).
- **LPX Conductor Metrics:** Added `lpx` to the `dynamo-worker` PodMonitor selector so Prometheus scrapes LPX conductor workers exposing `dynamo_component_*` metrics, while excluding LPX agents without a system port ([#16898](https://github.com/ai-dynamo/dynamo/pull/16898)).
- **DCGM Bandwidth Gauge Fix:** Stopped applying `rate()` to DCGM NVLink and PCIe bandwidth gauges in Grafana dashboards, since the fields are per-second rates and `rate()` inflated values. Panels now plot gauges directly, matching known values ([#17054](https://github.com/ai-dynamo/dynamo/pull/17054)).
- **Disabled Trace Callsite Filtering:** Fixed JSONL logging without OTLP export so disabled `debug!`/`trace!` callsites stay skipped, restoring up to 4.7x throughput in KV router scheduler benchmarks ([#17699](https://github.com/ai-dynamo/dynamo/pull/17699)).
- **Shutdown Drain & Canary Timeout:** Bounded HTTP and WebSocket draining during runtime shutdown ([#18887](https://github.com/ai-dynamo/dynamo/pull/18887)) and extended the health-check canary timeout on engine forward passes ([#18851](https://github.com/ai-dynamo/dynamo/pull/18851)).
- **GMS V1 Stability Fixes:** Accepted the vLLM 0.32+ `request_memory` signature in shadow mode ([#18869](https://github.com/ai-dynamo/dynamo/pull/18869)), stopped and reaped V1 ranks on supervisor shutdown ([#18836](https://github.com/ai-dynamo/dynamo/pull/18836)), rejected incomplete ModelExpress peer catalogs ([#18833](https://github.com/ai-dynamo/dynamo/pull/18833)), and skipped `FakeTensor` entries during V1 weight copy-out ([#18757](https://github.com/ai-dynamo/dynamo/pull/18757)).

### Kubernetes Deployment

- **LPX Placement Release Decoupling:** Fixed Dynamo Operator LPX controller to delete journaled current, target, and predecessor Pods for matching placement release requests, with ownership and identity checks protecting other graphs and same-name replacements ([#16512](https://github.com/ai-dynamo/dynamo/pull/16512)). Decoupled Pod release from workload resolution and model download so placements still release when those steps fail ([#16681](https://github.com/ai-dynamo/dynamo/pull/16681)).
- **EPP Ext_proc Connection Handling:** Enabled `TCP_NODELAY` on sockets accepted by the EPP's TLS ext_proc accept loop before the TLS handshake, so replies no longer wait on a gateway's delayed ACK ([#16862](https://github.com/ai-dynamo/dynamo/pull/16862)). Removed the requirement for the gateway's `send_body_without_waiting_for_header_response` flag when accepting an ext_proc stream, keeping the full-duplex streamed body mode check ([#17125](https://github.com/ai-dynamo/dynamo/pull/17125)).
- **Frontend Default Args Fixes:** Fixed Dynamo Operator so an authored frontend `command` replaces the default `Args=[-m, dynamo.frontend]` entirely, preventing pods from crash-looping on duplicated arguments ([#16488](https://github.com/ai-dynamo/dynamo/pull/16488)). Changed the default frontend startup probe to generate only when the Operator and frontend versions meet a compatibility check, avoiding probes on incompatible deployments ([#17182](https://github.com/ai-dynamo/dynamo/pull/17182)).
- **LWS Worker Lifecycle Fixes:** Fixed replacement worker generation cleanup in Dynamo Operator by using `readyReplicas` only when `availableReplicas` is nil, deleting old DynamoComponentDeployments only after every replacement worker reaches the desired ready count ([#16132](https://github.com/ai-dynamo/dynamo/pull/16132)).
- **InferencePool Deletion Fix:** Fixed Dynamo Operator to watch owned InferencePools for changes, recreating deleted or drifted pools immediately and preventing broken gateway routing ([#16264](https://github.com/ai-dynamo/dynamo/pull/16264)).
- **Helper Component Version Exemption:** Exempted non-Dynamo-role components from the mandatory `runtimeVersionOverride` check, letting helpers use `:latest` or digest tags, while role-assigned components still require valid runtime versions ([#17306](https://github.com/ai-dynamo/dynamo/pull/17306)).
- **EPP Prefill Worker Detection:** Fixed the Endpoint Picker to correctly identify prefill workers, preventing disaggregated routing failures when workers no longer emit the legacy compatibility marker ([#17325](https://github.com/ai-dynamo/dynamo/pull/17325)).
- **DCGM Scrape Connection Reuse:** Fixed GPU discovery to reuse a single metrics HTTP client across DCGM scrapes instead of creating a new transport per request, preventing leaked TCP sockets and goroutines ([#17387](https://github.com/ai-dynamo/dynamo/pull/17387)).
- **GPU Topology Resolution Fix:** Improved partition topology handling so builds without GPU partitions no longer require a GPU ([#16514](https://github.com/ai-dynamo/dynamo/pull/16514)), hybrid GPU counts now resolve correctly across scalar, request, limit, and claim-based configurations ([#16636](https://github.com/ai-dynamo/dynamo/pull/16636)), and partition shape names now match the published build shapes ([#16679](https://github.com/ai-dynamo/dynamo/pull/16679)).
- **Readiness Enforcement Gating Fix:** Pod readiness now reflects whether the last reconcile cycle actually enforced power caps, instead of staying Ready from startup regardless of failures ([#15223](https://github.com/ai-dynamo/dynamo/pull/15223)).
- **LeaderWorkerSet Name Length Fix:** Fixed multinode workers never starting under LeaderWorkerSet with Grove disabled when long deployment names pushed Pod revision labels past the Kubernetes length limit ([#18322](https://github.com/ai-dynamo/dynamo/pull/18322)).
- **GDS Checkpoint Registration Fix:** Made GPU Memory Service restores over `nixl-gds` fail at once, with an error naming the file system and the supported alternatives, when GDS cannot register checkpoint files, instead of failing after reading every shard ([#18678](https://github.com/ai-dynamo/dynamo/pull/18678)).
- **Operator Upgrade & Lifecycle Fixes:** Gated frontend Sidecar probe replacement on operator origin v1.7.0 and kept `vllm-rs` worker hashes unchanged across operator upgrades ([#18987](https://github.com/ai-dynamo/dynamo/pull/18987)), preserved sequential restart progress and revision checks ([#19057](https://github.com/ai-dynamo/dynamo/pull/19057)), formatted AISimulate SLA floats so PyYAML parses them as numbers ([#19111](https://github.com/ai-dynamo/dynamo/pull/19111)), kept upgrade preflight defaults across `helm upgrade --reuse-values` ([#18867](https://github.com/ai-dynamo/dynamo/pull/18867)), and placed TensorRT-LLM multinode MPI ranks on every node ([#18787](https://github.com/ai-dynamo/dynamo/pull/18787)).

### Dynamo Sidecar

- **GPT-OSS Stop Tokens Fix:** Fixed GPT-OSS tool-calling requests that failed with HTTP 400 on the SGLang and TensorRT-LLM Sidecars by forwarding visible stop token IDs to the engines, matching the vLLM Sidecar ([#16759](https://github.com/ai-dynamo/dynamo/pull/16759)). Applied the same fix to the LPX Sidecar, covering visible stops and `no_stop_trim` requests that were previously rejected ([#17771](https://github.com/ai-dynamo/dynamo/pull/17771)).
- **SGLang Max-Tokens Capping Fix:** Fixed the SGLang Sidecar capping requests without `max_tokens` at 128 output tokens, now computing the remaining context budget to match legacy worker behavior ([#16339](https://github.com/ai-dynamo/dynamo/pull/16339)).
- **SGLang Sidecar Cancellation Hardening:** Fixed native HTTP cancellation and invalid-request recovery so decode requests stay alive until KV transfer completes, using SGLang's injected `SGLANG_GRPC_ENDPOINT` unless overridden ([#15517](https://github.com/ai-dynamo/dynamo/pull/15517)). Reduced per-token cancellation overhead to match TensorRT-LLM and vLLM Sidecars ([#16252](https://github.com/ai-dynamo/dynamo/pull/16252)). Cut CPU overhead from lingering finished requests under load ([#16351](https://github.com/ai-dynamo/dynamo/pull/16351)).
- **Sidecar Shutdown Contention Fix:** Changed TensorRT-LLM Sidecar requests to use a child of the engine shutdown token instead of cloning it, matching vLLM and SGLang, raising throughput and cutting CPU time in cancellation waits ([#16082](https://github.com/ai-dynamo/dynamo/pull/16082)).
- **vLLM TP Rust Frontend Flag:** Set `VLLM_USE_RUST_FRONTEND` on the vLLM tensor-parallel Sidecar worker ([#19041](https://github.com/ai-dynamo/dynamo/pull/19041)).

### SGLang

- **Logit Bias Forwarding Fix:** Added `logit_bias` to the SGLang handler's sampling fields so the bias reached the engine instead of being dropped ([#17511](https://github.com/ai-dynamo/dynamo/pull/17511)). Extended forwarding to the Python SGLang chat processor used by `--dyn-chat-processor sglang` ([#18425](https://github.com/ai-dynamo/dynamo/pull/18425)), and to the multimodal encode worker's request model and sampling parameters across topologies ([#18426](https://github.com/ai-dynamo/dynamo/pull/18426)).
- **SGLang Worker Cancellation Fix:** Fixed a bug where SGLang worker teardown swallowed outer-task cancellation during metrics cleanup, causing shutdown requests to be silently dropped and misreported as normal completion ([#14013](https://github.com/ai-dynamo/dynamo/pull/14013)).
- **SGLang Token ID Validation:** Extended token-id vocabulary checks to all SGLang worker request paths, including decode, prefill, diffusion, embedding, and native `/generate`, preventing out-of-range or negative token ids from reaching the engine ([#15655](https://github.com/ai-dynamo/dynamo/pull/15655)).
- **SGLang Sampling Defaults Fix:** Filled unset `top_k`, `top_p`, and similar sampling fields from the model's `generation_config.json` defaults in decode and prefill handlers, matching `sglang.launch_server` behavior and avoiding slower decode steps ([#17777](https://github.com/ai-dynamo/dynamo/pull/17777)).
- **SGLang Reasoning-Gate Metadata Fix:** Fixed missing reasoning-gate metadata advertisement for SGLang multimodal LLM workers using `--enable-multimodal --frontend-decoding`, so required tool calls with thinking enabled now return tool calls instead of plain-text responses ([#18451](https://github.com/ai-dynamo/dynamo/pull/18451)).
- **Out-of-Vocab Stop Token Fix:** Fixed SGLang workers crashing on a request with an out-of-vocabulary `stop_token_ids` entry and a positive `min_tokens`, which left every later request failing, by rejecting such IDs before they reach the engine ([#18314](https://github.com/ai-dynamo/dynamo/pull/18314)).

### TensorRT-LLM

- **Guided Decoding Rejection Status:** Changed the TensorRT-LLM backend to return HTTP 400 instead of 500 when guided decoding grammar compilation rejects a request, such as an invalid JSON Schema type or malformed regex in `response_format` ([#18311](https://github.com/ai-dynamo/dynamo/pull/18311)).
- **TensorRT-LLM Stop Token Handling:** Fixed visible stop tokens incorrectly mapped to `ignore_eos=True`, causing wasted decode steps on tool-calling requests, and stopped aborting already finished requests ([#16571](https://github.com/ai-dynamo/dynamo/pull/16571)).
- **Disaggregated Max-Tokens Cap:** Fixed TensorRT-LLM disaggregated decode workers to cap output at `max_tokens` instead of generating an extra token when `max_tokens: 1` ([#19104](https://github.com/ai-dynamo/dynamo/pull/19104)).

### vLLM

- **Nixl Connector Detection:** Fixed detection of NIXL connectors nested inside MultiConnector and PdConnector, so NIXL side-channel host initialization is no longer skipped ([#15755](https://github.com/ai-dynamo/dynamo/pull/15755)).
- **Lazy vLLM Import Fix:** Fixed `python -m dynamo.vllm` import failures on newer vLLM releases by resolving engine functions lazily, letting text-generation workers start regardless of version ([#16378](https://github.com/ai-dynamo/dynamo/pull/16378)).
- **Prefill Worker Shutdown Fix:** Fixed disaggregated vLLM prefill workers to explicitly shut down the EngineCore on exit, preventing hangs after SIGINT ([#16401](https://github.com/ai-dynamo/dynamo/pull/16401)).
- **Honor Skip-Tokenizer-Init Flag:** Removed a stale override forcing `skip_tokenizer_init = False` on the vLLM engine, letting operators use `--skip-tokenizer-init` or `--tokens-only` to skip redundant tokenizer work ([#16418](https://github.com/ai-dynamo/dynamo/pull/16418)).
- **KVCR Tier Lookup Fix:** Fixed tier lookup for nested connectors like `MultiConnector` and `PdConnector`, so disaggregated prefill workers correctly publish `router_hint` and the KV router sends fetch hints instead of skipping them ([#16778](https://github.com/ai-dynamo/dynamo/pull/16778)).
- **Sampling-Mask Health Check Fix:** Fixed vLLM workers started with `--return-sampling-mask` failing every health check and never becoming Ready on Kubernetes ([#18708](https://github.com/ai-dynamo/dynamo/pull/18708)).
- **Completions Default Output Length:** Fixed vLLM `/v1/completions` requests that omit `max_tokens` or set it to `null`, so they use the model or vLLM default output length instead of generating to the end of the context window ([#18722](https://github.com/ai-dynamo/dynamo/pull/18722)).
- **vLLM Lifecycle & Benchmark Fixes:** Gave EngineCore a cleanup window on SIGTERM ([#19024](https://github.com/ai-dynamo/dynamo/pull/19024)), preserved self-benchmark prefixes on vLLM v0.33 ([#18971](https://github.com/ai-dynamo/dynamo/pull/18971)), and restored deployment served model names ([#18723](https://github.com/ai-dynamo/dynamo/pull/18723)).

### General

- **Weightless HF Model Fetch:** Changed the worker to fetch Hugging Face models without weight files at registration, since the engine loads its own weights and only config, tokenizer and template files are needed ([#18295](https://github.com/ai-dynamo/dynamo/pull/18295)).
- **ZMQ Subscriber Race Fix:** Fixed a race condition where a stale subscriber task could delete the tracking entry for its replacement after a rapid remove-then-re-add, preventing duplicate or missed event delivery ([#15768](https://github.com/ai-dynamo/dynamo/pull/15768)).
- **Response Stream Establish Timeout:** Added `DYN_RESPONSE_STREAM_ESTABLISH_TIMEOUT_SECS` to bound how long the frontend waits for a worker to open its response stream after acknowledging a request, failing instead of hanging indefinitely ([#15775](https://github.com/ai-dynamo/dynamo/pull/15775)).
- **Etcd Large Response Decoding:** Raised the etcd client's message size limit to the maximum 32-bit value, fixing failures where large clusters exceeded the default 4 MiB cap and stopped registering new workers ([#16136](https://github.com/ai-dynamo/dynamo/pull/16136)).
- **Runtime-Scoped QUIC Response Bundles:** Fixed QUIC response connection pools to key bundles by their Tokio runtime, preventing reuse of unhealthy bundles across runtimes and stopping `sender: QUIC response lane closed` errors ([#17574](https://github.com/ai-dynamo/dynamo/pull/17574)).

## Dependency Changes

Engine and NIXL pins are on [Compatibility](../compatibility.mdx). The other dependency changes in this release:

- **vLLM-Omni:** Upgraded from v0.31.0rc1 to v0.33.0rc1 on CUDA images, and from v0.30.0rc1 to v0.33.0rc1 on CPU and XPU images ([#16757](https://github.com/ai-dynamo/dynamo/pull/16757), [#17862](https://github.com/ai-dynamo/dynamo/pull/17862), [#18857](https://github.com/ai-dynamo/dynamo/pull/18857)).
- **UCX:** Upgraded from v1.21.0 to v1.22.0 ([#15882](https://github.com/ai-dynamo/dynamo/pull/15882)).
- **vLLM (CPU and XPU):** Upgraded from v0.30.0 to v0.33.0 ([#15882](https://github.com/ai-dynamo/dynamo/pull/15882), [#17239](https://github.com/ai-dynamo/dynamo/pull/17239), [#18857](https://github.com/ai-dynamo/dynamo/pull/18857)).
- **AWS EFA Installer:** Upgraded from 1.50.0 to 1.51.0, with libfabric 2.7.0 and aws-ofi-nccl 1.22.0 ([#18003](https://github.com/ai-dynamo/dynamo/pull/18003)).
- **Mooncake Transfer Engine:** Raised the floor to v0.3.14, which ships EFA transport in the standard wheel, and refreshed the TensorRT-LLM system-site package ([#18003](https://github.com/ai-dynamo/dynamo/pull/18003), [#18979](https://github.com/ai-dynamo/dynamo/pull/18979)).
- **Transformers (vLLM Images):** Upgraded from 5.14.1 to 5.19.0, with tokenizers from 0.22.2 to 0.23.3, to match vLLM-Omni ([#17862](https://github.com/ai-dynamo/dynamo/pull/17862)).
- **AISim:** AISimulate is now AISim, published as the `aisim` package. Updated from v0.13.0 to v0.14.0b1 ([#16077](https://github.com/ai-dynamo/dynamo/pull/16077), [#18014](https://github.com/ai-dynamo/dynamo/pull/18014), [#18711](https://github.com/ai-dynamo/dynamo/pull/18711), [#18825](https://github.com/ai-dynamo/dynamo/pull/18825), [#19242](https://github.com/ai-dynamo/dynamo/pull/19242)).
- **Grove:** Upgraded from v0.1.0-alpha.14 to v0.2.0-beta1 ([#17851](https://github.com/ai-dynamo/dynamo/pull/17851)).
- **ModelExpress:** Upgraded from v0.7.0 to v0.8.0 ([#18750](https://github.com/ai-dynamo/dynamo/pull/18750)).

## Documentation

- **Deployment Example Documentation Expansion:** Reworked four SGLang Sidecar examples onto the engine-primary layout, covering aggregated and disaggregated serving with KV routing ([#16377](https://github.com/ai-dynamo/dynamo/pull/16377)), and added a support matrix for vLLM, SGLang, and TensorRT-LLM Sidecar backends ([#17855](https://github.com/ai-dynamo/dynamo/pull/17855)). Published five deployment templates for diffusion and omni-modal workflows ([#14660](https://github.com/ai-dynamo/dynamo/pull/14660)), KV router launch examples for TensorRT-LLM ([#16561](https://github.com/ai-dynamo/dynamo/pull/16561)), and a Kubernetes install page for the AI Cluster Runtime ([#16416](https://github.com/ai-dynamo/dynamo/pull/16416)).
- **Operations And Metrics Guides:** Added a Kubernetes operations page describing how to profile frontend and decode workers with the NVIDIA Nsight operator, covering setup, capture, and limitations ([#17314](https://github.com/ai-dynamo/dynamo/pull/17314)), expanded the metrics catalog to cover all 303 metrics grouped by exposing process ([#17460](https://github.com/ai-dynamo/dynamo/pull/17460)), corrected the build-from-source prerequisites and virtual environment steps ([#17608](https://github.com/ai-dynamo/dynamo/pull/17608)), and clarified the ten percent nominal memory tolerance used for deployment request budgets ([#17679](https://github.com/ai-dynamo/dynamo/pull/17679)).
- **Same-Node KV Transfer Guidance:** Explained why prefill and decode pods on one node fall back to TCP for KV transfer since UCX 1.23, and how to restore CUDA IPC ([#18419](https://github.com/ai-dynamo/dynamo/pull/18419)).
- **Recipe Badges & Decisions Guides:** Added recipe lifecycle badges on recipe pages ([#19249](https://github.com/ai-dynamo/dynamo/pull/19249)), published Decisions API and SGLang guides ([#19084](https://github.com/ai-dynamo/dynamo/pull/19084)), standardized the Metrics Catalog table format with stability markers ([#18752](https://github.com/ai-dynamo/dynamo/pull/18752)), and documented NVTX profiling with `DYN_NVTX` ([#18859](https://github.com/ai-dynamo/dynamo/pull/18859)).
- **Backend & RL Integration Notes:** Fixed SGLang memory-management route paths in the reference docs ([#19105](https://github.com/ai-dynamo/dynamo/pull/19105)), noted that KVCR v0.1.1 does not support SGLang engine integration ([#19100](https://github.com/ai-dynamo/dynamo/pull/19100)), and scoped the verl guide to Dynamo v1.4.x with v1.7.0 blockers noted ([#18751](https://github.com/ai-dynamo/dynamo/pull/18751)).

## Looking Ahead

### Router Hint Policies

Hint policies join request classifiers and worker-selection policies as a third router plugin role, and KV Cache Reuse worker selection and the KV fetch hint move out of router core into plugins.

### Global Router Shared State

Global Router can persist session affinity in DynamoDB, and Global Discovery Service can share pool and router registrations across replicas and regions through one DynamoDB table.

### Runtime LoRA Placement & Routing

Runtime LoRA adapters gain a placement policy and run through hosted and KV-aware routing, while legacy adapter behavior stays unchanged.

### Planner Retune with Scaling & Pareto Search

Live retune through DGDR v1beta2 extends from router-only settings to a Planner with load or throughput scaling, and DGDR v1beta2 gains Pareto multi-objective search.

### Custom Chat Processors

Any `--dyn-chat-processor` value other than `dynamo`, `vllm`, or `sglang` loads a custom Python chat processor that keeps worker error status and can set response headers.

<Accordion title="Open-source contributions and new contributors">

Between v1.6.2 and v1.7.0 the project merged 763 PRs from 150 contributors, 54 of them from outside NVIDIA. Thank you to the external community contributors in this release (organization identified through the commit-author email domain or the public GitHub profile):

- **DaoCloud:** @carlory, @flpanbin, @git-jxj, @my-git9, @panpan0000, @tangming1996, @yankay.
- **Intel:** @dsocek, @sandeep-maddipatla, @VincyZhang, @yao531441, @zxue2.
- **CoreWeave:** @agupta01, @fbie-droid, @surajssd.
- **Microsoft:** @ashnamehrotra, @Jont828.
- **Tenstorrent:** @ayerofieiev-tt, @ksriv001.
- **Aliyun:** @xianlubird.
- **Altera Labs:** @aylonsk.
- **Anyscale:** @jeffreywang88.
- **AWS:** @erezzarum.
- **Barclays:** @cipheraxat.
- **Canva:** @nmpri.
- **Datadog:** @matthieu-n.
- **Docker:** @ericcurtin.
- **Gcore:** @Kaonael.
- **GreenNode:** @DinhKhangHoang.
- **Inworld AI:** @NurullahMorshed.
- **New York University:** @JasperChan929.
- **PaddlePaddle:** @ShaneGZhu.
- **Prime Intellect:** @stu-cao.
- **Telnyx:** @luizanao.
- **UC Davis:** @potsju.
- **UIUC:** @livingshade.
- **Independent:** @Alex-Wengg, @awesome-pro, @barrygreengus, @bojiang-li, @cmdy, @dongjiang1989, @elizabetht, @jorgeantonio21, @jstar0, @junuxyz, @mifegui, @neilkg, @peter-xxxxx, @Pranjulcr7, @Prudctual, @richajoy, @salinawu, @WyattJia.

**New Contributors:** welcome to the 38 first-time contributors in this release:

- @Alex-Wengg made the router fail closed while a prefill target activates and three more reliability fixes ([#16736](https://github.com/ai-dynamo/dynamo/pull/16736)).
- @DinhKhangHoang kept Gemma 4 reasoning parsing enabled alongside the Gemma 4 tool parser ([#17486](https://github.com/ai-dynamo/dynamo/pull/17486)).
- @HanFa completed worker generation cleanup in the operator and surfaced image token accounting failures ([#16132](https://github.com/ai-dynamo/dynamo/pull/16132), [#16947](https://github.com/ai-dynamo/dynamo/pull/16947)).
- @KyleZheng1284 honored vLLM renderer and cache options from the frontend ([#17797](https://github.com/ai-dynamo/dynamo/pull/17797)).
- @MihailoMilenkovic added split build deployment contracts and HX topology reading to the operator ([#15900](https://github.com/ai-dynamo/dynamo/pull/15900), [#16679](https://github.com/ai-dynamo/dynamo/pull/16679)).
- @NurullahMorshed bounded media URLs in loader logs and added vLLM audio transcription serving ([#16148](https://github.com/ai-dynamo/dynamo/pull/16148), [#16208](https://github.com/ai-dynamo/dynamo/pull/16208)).
- @Pranjulcr7 separated engine backend from runtime identity in the Sidecar ([#15923](https://github.com/ai-dynamo/dynamo/pull/15923)).
- @Raytorin kept emitted GLM reasoning out of response content ([#17660](https://github.com/ai-dynamo/dynamo/pull/17660)).
- @WyattJia preserved trace context across Python router boundaries and released the GIL during initialization ([#14264](https://github.com/ai-dynamo/dynamo/pull/14264), [#16742](https://github.com/ai-dynamo/dynamo/pull/16742)).
- @agupta01 forwarded extra sampling arguments from the frontend to vLLM ([#15281](https://github.com/ai-dynamo/dynamo/pull/15281)).
- @arcusbuilds stopped swallowing worker cancellation during SGLang metrics teardown ([#14013](https://github.com/ai-dynamo/dynamo/pull/14013)).
- @ayerofieiev-tt allowed dots in tool names ([#16482](https://github.com/ai-dynamo/dynamo/pull/16482)).
- @barrygreengus streamed serving load from the KV relay ([#13187](https://github.com/ai-dynamo/dynamo/pull/13187)).
- @datdo-msft timed out requests whose worker never opens a response stream and two more router fixes ([#15775](https://github.com/ai-dynamo/dynamo/pull/15775)).
- @dongjiang1989 published an operator build info metric ([#17304](https://github.com/ai-dynamo/dynamo/pull/17304)).
- @egecemkirci preserved NVDEC frames when host buffers are reused ([#17963](https://github.com/ai-dynamo/dynamo/pull/17963)).
- @fbie-droid returned a 400 error for rejected vLLM artifact destinations ([#16612](https://github.com/ai-dynamo/dynamo/pull/16612)).
- @iemAnshuman stopped counting replayed tokens as prompt tokens after migration ([#15395](https://github.com/ai-dynamo/dynamo/pull/15395)).
- @jioffe502 added a Global Discovery Service client and two more global routing features ([#17208](https://github.com/ai-dynamo/dynamo/pull/17208)).
- @jkiczka-nvidia added a Cosmos3 Nano Reasoner recipe ([#17305](https://github.com/ai-dynamo/dynamo/pull/17305)).
- @jstar0 derived video duration from selected packets and honored the requested image output format ([#15816](https://github.com/ai-dynamo/dynamo/pull/15816), [#15865](https://github.com/ai-dynamo/dynamo/pull/15865)).
- @ksriv001 forwarded the conditional disaggregation bypass marker only when requested ([#17268](https://github.com/ai-dynamo/dynamo/pull/17268)).
- @leejnau applied the model's default sampling settings in SGLang and froze garbage collection before serving ([#17777](https://github.com/ai-dynamo/dynamo/pull/17777), [#17778](https://github.com/ai-dynamo/dynamo/pull/17778)).
- @liqiangxl stopped successful decode completions from waiting on prefill to finish ([#17484](https://github.com/ai-dynamo/dynamo/pull/17484)).
- @luizanao reported cached-token usage during vLLM and SGLang streaming ([#14932](https://github.com/ai-dynamo/dynamo/pull/14932)).
- @mifegui kept buffering tool text while a later tool call stays open and accepted multi-picture JPEGs ([#15829](https://github.com/ai-dynamo/dynamo/pull/15829), [#16023](https://github.com/ai-dynamo/dynamo/pull/16023)).
- @nmpri added an option to disable remote media URLs ([#16499](https://github.com/ai-dynamo/dynamo/pull/16499)).
- @peter-xxxxx made the health endpoint status-only by default, listing instances only on request ([#16454](https://github.com/ai-dynamo/dynamo/pull/16454)).
- @potsju treated an unset SGLang tool choice as automatic for structural tags ([#16373](https://github.com/ai-dynamo/dynamo/pull/16373)).
- @reedyalouh2 preserved explicit Anthropic thinking disablement ([#16608](https://github.com/ai-dynamo/dynamo/pull/16608)).
- @richajoy stopped applying rate conversion to per-second GPU bandwidth gauges ([#17054](https://github.com/ai-dynamo/dynamo/pull/17054)).
- @salinawu stopped blocking Planner worker scaling on an unready frontend ([#17627](https://github.com/ai-dynamo/dynamo/pull/17627)).
- @shaharmor98 located vLLM KV cache secondary tiers inside multi-connector setups ([#16778](https://github.com/ai-dynamo/dynamo/pull/16778)).
- @spa5k avoided copying the prompt batch for each child request and three more performance fixes ([#15973](https://github.com/ai-dynamo/dynamo/pull/15973)).
- @steved made container handling consistent and read device info from the model manifest, plus six more cleanups ([#15940](https://github.com/ai-dynamo/dynamo/pull/15940)).
- @stu-cao exposed structural-tag parser capabilities from the frontend ([#17255](https://github.com/ai-dynamo/dynamo/pull/17255)).
- @tangming1996 rejected invalid video batch items ([#15208](https://github.com/ai-dynamo/dynamo/pull/15208)).
- @zhtshr cancelled peer work when disaggregated requests fail ([#16766](https://github.com/ai-dynamo/dynamo/pull/16766)).

For how to contribute code, docs, and recipes, see the [Contribution Guide](../../../community/contributing/overview.md).

</Accordion>

## Patch releases

<a id="v171post1"></a>

### v1.7.1.post1 - Dec 4, 2026

The [v1.7.1.post1 prerelease](https://github.com/ai-dynamo/dynamo/releases/tag/v1.7.1.post1) ships only the Frontend container, `nvcr.io/nvidia/ai-dynamo/dynamo-frontend:1.7.1.post1`. It updates the Go dependencies in the bundled Helm upgrade-preflight module ([#20079](https://github.com/ai-dynamo/dynamo/pull/20079)), in `go.mod` and `go.sum` under [`deploy/helm/charts/platform/tests/upgrade-preflight/helm-upgrade/`](https://github.com/ai-dynamo/dynamo/tree/v1.7.1.post1/deploy/helm/charts/platform/tests/upgrade-preflight/helm-upgrade). All other containers, wheels, crates, and Helm charts remain on v1.7.1.

<a id="v171"></a>

### v1.7.1 - Dec 3, 2026

#### Summary

Dynamo v1.7.1 is a patch release on top of v1.7.0. It fixes **response framing** for oversized uploads to the Frontend, corrects the **migration metrics**, keeps the **old prefill workers** serving during an Operator rollout, adds a **TLS option for S3 LoRA downloads**, and moves **Dynamo Enterprise** to the 20261201 certified NIM vLLM base image.

**Base Branch**: `release/1.7.1`

#### Dependency Changes

- **Transformers Ceiling:** Capped `transformers` below 5.25.0 ([#19605](https://github.com/ai-dynamo/dynamo/pull/19605)). Transformers 5.25.0 requires `huggingface-hub>=2.4`, and the images install `huggingface-hub` 1.x.
- **AISim 0.14.0:** Moved from the `0.14.0b1` beta to the published AISim 0.14.0 Python package and `aisim-core` crate ([#19697](https://github.com/ai-dynamo/dynamo/pull/19697)). The Operator schema is unchanged apart from the version string.
- **Dynamo Enterprise Base Image:** Moved `vllm-runtime-enterprise` to the 20261201 certified NIM vLLM base image ([#19882](https://github.com/ai-dynamo/dynamo/pull/19882)). The base still carries vLLM `v0.33.0`, and the image keeps the `dynamo` user at UID 1000.

#### Bug Fixes

- **Frontend Response Framing:** The Frontend now keeps the body length and trailers when it tracks in-flight requests ([#19298](https://github.com/ai-dynamo/dynamo/pull/19298)). An oversized audio upload now returns a readable HTTP 413 error instead of a client-side `connection error`.
- **Migration Metrics:** The migration-limit gauge now reports the Frontend setting, and the migration counter records each permitted retry once, when it starts ([#19097](https://github.com/ai-dynamo/dynamo/pull/19097)). The initial request and blocked retries are no longer counted.
- **Prefill Rollout:** The Operator keeps the old prefill workers until the new worker generation can serve, so a rolling update no longer drops prefill capacity early ([#19500](https://github.com/ai-dynamo/dynamo/pull/19500)).

#### Features

- **S3 LoRA TLS Option:** Added `DYN_LORA_S3_TLS_INSECURE` for LoRA downloads from S3-compatible endpoints with private-CA or self-signed certificates ([#19085](https://github.com/ai-dynamo/dynamo/pull/19085)). TLS verification stays on by default, and opting out logs a warning. Use it only on trusted internal networks.

#### Recipes

- **Nemotron 3.5 Super VL Certified Recipes:** Moved the B200 vLLM aggregated and disaggregated recipes to the `vllm-runtime-enterprise:1.7.1` and `dynamo-frontend-enterprise:1.7.1` images, enabled image and video serving, and recorded the 1.7.1 NIM Factory performance and accuracy results ([#19918](https://github.com/ai-dynamo/dynamo/pull/19918)).

#### Build and Test

- **Release Version Update:** Set the package versions, Helm charts, and image references to 1.7.1 ([#19926](https://github.com/ai-dynamo/dynamo/pull/19926)).
- **Operator Test Origin:** The Operator integration tests now take their version origin from the chart `appVersion` instead of Git tags, so publishing a release tag no longer changes test results ([#19818](https://github.com/ai-dynamo/dynamo/pull/19818)).
- **Enterprise Image Publishing:** Release-branch pushes now publish the enterprise vLLM runtime to `vllm-runtime-enterprise-nightly` ([#19924](https://github.com/ai-dynamo/dynamo/pull/19924)).
- **Test Requirements:** Capped `redis` below 8.2 in the test requirements, because `fakeredis` cannot build a client on redis-py 8.2.0 ([#19882](https://github.com/ai-dynamo/dynamo/pull/19882)).
- **Crate Versions:** Pinned the internal dev dependencies and stamped the KVBM and runtime-example crates to 1.7.1, so the crates publish at one version ([#19934](https://github.com/ai-dynamo/dynamo/pull/19934), [#19940](https://github.com/ai-dynamo/dynamo/pull/19940)).

#### Known Issues

- **Carried Forward from v1.7.0:** The [v1.7.0 known issues](known-issues.mdx#v170) still apply, except the misreported migration metrics and the HTTP 503 during a rolling update, which v1.7.1 fixes.

Backend runtime versions (SGLang v0.5.23, TensorRT-LLM v1.4.0rc2, vLLM v0.33.0), NIXL refs and UCX v1.22.0 are unchanged from v1.7.0. CUDA variants are 13.0 for SGLang, 13.1 for TensorRT-LLM, and 13.0 for vLLM.
