---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Dynamo v1.8.0
subtitle: Release notes for NVIDIA Dynamo v1.8.0 (GA Dec 17, 2026)
---

import { ReferenceStyles } from "@/components/ReferenceStyles";
import { ReleaseHeader } from "@/components/ReleaseHeader";
import { ReleaseSummaryCards } from "@/components/ReleaseSummaryCards";
import { UpgradePanel } from "@/components/UpgradePanel";
import { PinnedEnvironment } from "@/components/PinnedEnvironment";

<ReferenceStyles />

<ReleaseHeader version="v1.8.0" />

Dynamo v1.8.0 is the 21st feature release of the open-source distributed inference platform, spanning 746 merged PRs from 152 contributors since v1.7.1.post1. **Dynamo Sidecar** graduates from experimental for vLLM, SGLang, and TensorRT-LLM. **Dynamo Router** can favor workers that hold a prefix in CPU memory, and **Dynamo Planner** replays recorded traffic to retune live deployments. **Dynamo Frontend** serves Anthropic Messages by default for chat models, TensorRT-LLM can run image encoding on separate workers, and **Dynamo Operator** serves DGDR v1beta2 without an enable switch. Dynamo now publishes 64 workspace Rust crates to crates.io. For **Dynamo Enterprise**, `sglang-runtime-enterprise` (SGLang 1.0.0) joins `vllm-runtime-enterprise` (vLLM 0.35.0) on certified NVIDIA NIM base images ([#20343](https://github.com/ai-dynamo/dynamo/pull/20343), [#21029](https://github.com/ai-dynamo/dynamo/pull/21029)), alongside `dynamo-sidecar-enterprise` for vLLM and five [certified Enterprise recipes](https://github.com/ai-dynamo/dynamo/tree/main/recipes/certified) (Gemma 4 31B, GLM-5.3, GLM-5.3-Flash, Kimi-K3, and Nemotron 3.5 Super VL).

<Note>
Read the [breaking changes and migration instructions](deprecations.mdx#v180) and [known issues](known-issues.mdx#v180) before upgrading. See [Compatibility](../compatibility.mdx) for dependency pins and [Release Artifacts](../release-artifacts.mdx) for published packages.
</Note>

<UpgradePanel
  toVersion="v1.8.0"
  fromVersion={{ version: "v1.7.1", label: "v1.7.x" }}
  readingList={[
    { version: "v1.8.0", kind: "breaking" },
    { version: "v1.8.0", kind: "known-issues" }
  ]}
/>

## Get v1.8.0

<PinnedEnvironment version="v1.8.0" />

## Highlights

<ReleaseSummaryCards
  cards={[
    {
      area: "Sidecar",
      title: "vLLM, SGLang & TensorRT-LLM Support",
      body: "Dynamo Sidecar graduates from experimental for vLLM, SGLang, and TensorRT-LLM. Dynamo Sidecar runs Dynamo beside an unmodified engine over the engine's native API, so operators keep stock engine launch commands and still get Dynamo routing and disaggregation. Triton Inference Server now connects over HTTP and gRPC, with `--export` to select which models Dynamo serves ([#17902](https://github.com/ai-dynamo/dynamo/pull/17902)). One SGLang Sidecar per node registers all of that node's Rust server listeners over `sglang.api.v1` gRPC as a single Dynamo worker ([#17219](https://github.com/ai-dynamo/dynamo/pull/17219), [#17610](https://github.com/ai-dynamo/dynamo/pull/17610)). New Sidecar docs cover shared model mounts, engine metrics, and migration from in-process backends ([#20579](https://github.com/ai-dynamo/dynamo/pull/20579), [#20632](https://github.com/ai-dynamo/dynamo/pull/20632), [#20974](https://github.com/ai-dynamo/dynamo/pull/20974)), and DeepSeek-V4.1-Flash GB300 sidecar recipes join the catalog ([#20977](https://github.com/ai-dynamo/dynamo/pull/20977)).",
      anchor: "general",
    },
    {
      area: "Router & Planner",
      title: "Two-Tier CPU Cache, Lower Memory & Live Retune",
      body: "Dynamo Router now routes on prefixes held in CPU memory, and Dynamo Planner can retune a live deployment from its own traffic. Dynamo Router can favor a worker that holds a requested prefix in CPU memory after the prefix leaves the GPU ([#15689](https://github.com/ai-dynamo/dynamo/pull/15689)). Custom plugins can supply KV fetch hints separately from request classification and worker selection ([#17359](https://github.com/ai-dynamo/dynamo/pull/17359), [#17647](https://github.com/ai-dynamo/dynamo/pull/17647), [#17360](https://github.com/ai-dynamo/dynamo/pull/17360)), and runtime LoRA adapters run through hosted and KV-aware routing ([#17895](https://github.com/ai-dynamo/dynamo/pull/17895)). On a CPU-saturated Frontend, batching scheduling requests cut median client TTFT by 62.7% at the same throughput ([#18588](https://github.com/ai-dynamo/dynamo/pull/18588)). Compacting per-block KV index state from 139 to 84 bytes reduced vLLM Sidecar resident memory from 1,361 MiB to 941 MiB at 8.4 million cached blocks ([#19763](https://github.com/ai-dynamo/dynamo/pull/19763)). Across pools, Global Router has an optional selection core that skips pools with no ready Relay and supports a DynamoDB session-affinity store ([#17597](https://github.com/ai-dynamo/dynamo/pull/17597), [#17675](https://github.com/ai-dynamo/dynamo/pull/17675)). Dynamo Planner replays recorded traffic to retune a live deployment's scaling policy against its own workload ([#17483](https://github.com/ai-dynamo/dynamo/pull/17483), [#18121](https://github.com/ai-dynamo/dynamo/pull/18121)), and a managed priority mode reclaims lower-priority GPU pool capacity for higher-priority demand ([#17947](https://github.com/ai-dynamo/dynamo/pull/17947)).",
      anchor: "scheduling",
    },
    {
      area: "Frontend",
      title: "Anthropic Messages Default, Custom Processors & Agent Compatibility",
      body: "Dynamo Frontend now serves Anthropic and agent clients with less setup and accepts custom chat processing without worker changes. For chat models, `/v1/messages` and `/v1/messages/count_tokens` are on by default with no enable flag ([#20025](https://github.com/ai-dynamo/dynamo/pull/20025)). Chat Completions accepts OpenAI `allowed_tools`, which keeps the full tool catalog in the prompt while parsers see only allowlisted functions ([#18496](https://github.com/ai-dynamo/dynamo/pull/18496)). `/v1/responses` returns requested logprobs and keeps the data agent clients need to replay multi-turn tool calls ([#18130](https://github.com/ai-dynamo/dynamo/pull/18130), [#18307](https://github.com/ai-dynamo/dynamo/pull/18307)). Custom chat processors load through `--dyn-chat-processor` ([#18459](https://github.com/ai-dynamo/dynamo/pull/18459)), and `--tool-call-parser` and `--reasoning-parser` select parsers in Dynamo Frontend with no worker change ([#19147](https://github.com/ai-dynamo/dynamo/pull/19147)). Dynamo Frontend also serves Mistral v11+ Tekken checkpoints ([#18417](https://github.com/ai-dynamo/dynamo/pull/18417)) and, with `--direct`, serves stock SGLang Rust servers without a Sidecar or etcd ([#19568](https://github.com/ai-dynamo/dynamo/pull/19568)).",
      anchor: "frontend--agents",
    },
    {
      area: "Multimodal",
      title: "Separate TRT-LLM Image Encoders, Audio & New Models",
      body: "TensorRT-LLM can now run image encoding on its own workers, and audio and vision-language coverage grows across backends. Image encoders run on separate workers, with prefill and decode either together (E+PD) or on separate workers (E/P/D) ([#19290](https://github.com/ai-dynamo/dynamo/pull/19290)), and the TensorRT-LLM chat path forwards audio inputs ([#15637](https://github.com/ai-dynamo/dynamo/pull/15637)). vLLM embedding workers accept image, video, and audio content in `/v1/embeddings` ([#16447](https://github.com/ai-dynamo/dynamo/pull/16447)), and a new Qwen3-ASR example covers chat and streaming transcription ([#15671](https://github.com/ai-dynamo/dynamo/pull/15671)). Dynamo Frontend routes GLM-5.3-Flash images through a shared image planner ([#17121](https://github.com/ai-dynamo/dynamo/pull/17121)), Kimi-K3.1-Pro gains backend integration ([#18363](https://github.com/ai-dynamo/dynamo/pull/18363)), and `/inference/v1/generate` accepts multimodal `content_parts` ([#19046](https://github.com/ai-dynamo/dynamo/pull/19046)).",
      anchor: "multimodal--diffusion",
    },
    {
      area: "Kubernetes",
      title: "DGDR v1beta2 Default, Multi-Cluster Pools & LPX Units",
      body: "Dynamo Operator needs less manual setup for simulation-backed and cross-cluster deployments. DGDR v1beta2 APIs graduate from experimental and no longer need a Helm switch ([#18313](https://github.com/ai-dynamo/dynamo/pull/18313)), and Kubernetes Multi-Cluster Services no longer need a manual export for each pool and frontend ([#17412](https://github.com/ai-dynamo/dynamo/pull/17412)). A shared `spec.overrides.dgd` field applies one override atomically ([#17683](https://github.com/ai-dynamo/dynamo/pull/17683)), and `Pareto` objective mode compares deployment candidates across several metrics instead of one ([#17611](https://github.com/ai-dynamo/dynamo/pull/17611)). LPX deployments render from explicit `lpuUnits` ([#18596](https://github.com/ai-dynamo/dynamo/pull/18596)), and an opt-in placement mode keeps GPU Pods in each LPU fabric pod of a hybrid workload ([#19633](https://github.com/ai-dynamo/dynamo/pull/19633)). An experimental annotation permits backend changes on single-node deployments that do not use a Planner, worker checkpointing, failover, or GPU Memory Service ([#20040](https://github.com/ai-dynamo/dynamo/pull/20040)). Several of these changes require action at upgrade, so read Breaking Changes first.",
      anchor: "kubernetes-deployment",
    },
    {
      area: "Backends",
      title: "vLLM v0.35.0, SGLang v1.0.0 & End-to-End Request Tracing",
      body: "Dynamo v1.8.0 moves to vLLM v0.35.0, SGLang v1.0.0, and TensorRT-LLM v1.4.0rc5, and fills gaps in traces and metrics. The CUDA vLLM image moves to v0.35.0 on Python 3.14 and CUDA 13.2. vLLM works with Router support for lookahead block hashes in KV events ([#20717](https://github.com/ai-dynamo/dynamo/pull/20717)), replaces LoRA weights in place under the same adapter ID without draining in-flight requests ([#19474](https://github.com/ai-dynamo/dynamo/pull/19474)), and adds function tools to realtime text sessions ([#17520](https://github.com/ai-dynamo/dynamo/pull/17520)). SGLang moves to v1.0.0 ([#19471](https://github.com/ai-dynamo/dynamo/pull/19471)), and experimental standalone SGLang workers can drain admitted requests and rejoin discovery through `/engine/drain` and `/engine/resume` ([#17570](https://github.com/ai-dynamo/dynamo/pull/17570)). NVTX ranges now carry a request key across the OpenAI HTTP Frontend, vLLM, and TensorRT-LLM, so one Nsight Systems capture follows a request end to end ([#18552](https://github.com/ai-dynamo/dynamo/pull/18552), [#17706](https://github.com/ai-dynamo/dynamo/pull/17706), [#19835](https://github.com/ai-dynamo/dynamo/pull/19835), [#19833](https://github.com/ai-dynamo/dynamo/pull/19833)). OTLP now exports 45 previously missing Frontend, transport, and runtime metric families alongside Triton and Planner metrics ([#18957](https://github.com/ai-dynamo/dynamo/pull/18957)), and trace and log export toggle independently ([#18274](https://github.com/ai-dynamo/dynamo/pull/18274)).",
      anchor: "sglang",
    },
    {
      area: "Rust Crates",
      title: "Rust Crate Publishing on crates.io",
      body: "Rust applications can now depend on individual Dynamo crates without building the full workspace. Dynamo v1.8.0 publishes 64 workspace crates to [crates.io](https://crates.io), adding 45 new crates across runtime, router, frontend, sidecar, and backend packages.",
      anchor: "infrastructure-modernization",
    },
    {
      area: "Enterprise",
      title: "Certified NIM Base Images & Enterprise Sidecar",
      body: "Dynamo Enterprise adds a second security-hardened NVIDIA NIM base image and an enterprise build of Dynamo Sidecar. `sglang-runtime-enterprise` (SGLang v1.0.0) now runs on a security-hardened, certified NVIDIA NIM base image ([#20343](https://github.com/ai-dynamo/dynamo/pull/20343), [#21029](https://github.com/ai-dynamo/dynamo/pull/21029)) alongside `vllm-runtime-enterprise` (vLLM v0.35.0, [#20954](https://github.com/ai-dynamo/dynamo/pull/20954)), and `dynamo-sidecar-enterprise:1.8.0` is commercially supported when paired with `nvcr.io/nvidia/ai-dynamo/vllm-runtime-enterprise:1.8.0` ([#20980](https://github.com/ai-dynamo/dynamo/pull/20980)). Five [certified Enterprise recipes](https://github.com/ai-dynamo/dynamo/tree/main/recipes/certified) ship for v1.8.0: Gemma 4 31B (vLLM), GLM-5.3 (SGLang), GLM-5.3-Flash (SGLang), Kimi-K3 (SGLang), and Nemotron 3.5 Super VL (vLLM) ([#20981](https://github.com/ai-dynamo/dynamo/pull/20981), [#21150](https://github.com/ai-dynamo/dynamo/pull/21150)). All artifacts in the [NVIDIA Dynamo Enterprise](https://catalog.ngc.nvidia.com/orgs/nvidia/ai-dynamo/collections/dynamo-enterprise) collection are free to pull from NGC. Enterprise support, prioritized Critical and High security remediation, and fix-forward defect resolution require an active NVIDIA AI Enterprise subscription.",
      anchor: "dynamo-enterprise",
    },
  ]}
/>

### Open-Source Contributions

Since v1.7.1.post1, Dynamo v1.8.0 has 746 merged PRs from 152 contributors. The contributor count excludes four bot accounts. Of the human PR authors, 66 are external contributors based on public GitHub profiles and commit-author email domains. Thank you to the contributors listed below.

- **DaoCloud:** [@carlory](https://github.com/carlory), [@flpanbin](https://github.com/flpanbin), [@git-jxj](https://github.com/git-jxj), [@panpan0000](https://github.com/panpan0000), [@yankay](https://github.com/yankay).
- **Microsoft:** [@ashnamehrotra](https://github.com/ashnamehrotra), [@devivasudevan](https://github.com/devivasudevan), [@Jont828](https://github.com/Jont828).
- **Boss Zhipin:** [@AllenXu93](https://github.com/AllenXu93), [@cmdy](https://github.com/cmdy).
- **CoreWeave:** [@gshtrasberg](https://github.com/gshtrasberg), [@surajssd](https://github.com/surajssd).
- **Aliyun:** [@xianlubird](https://github.com/xianlubird).
- **Amazon:** [@xwen90](https://github.com/xwen90).
- **Altera Labs:** [@aylonsk](https://github.com/aylonsk).
- **Anyscale:** [@jeffreywang88](https://github.com/jeffreywang88).
- **Arizona State University:** [@cloudnathan5](https://github.com/cloudnathan5).
- **AWS:** [@erezzarum](https://github.com/erezzarum).
- **Barclays:** [@cipheraxat](https://github.com/cipheraxat).
- **Canva:** [@CanvaMatt](https://github.com/CanvaMatt).
- **China Automotive Engineering Research Institute:** [@804533125](https://github.com/804533125).
- **Datadog:** [@matthieu-n](https://github.com/matthieu-n).
- **Docker:** [@ericcurtin](https://github.com/ericcurtin).
- **Gcore:** [@kirillemilio](https://github.com/kirillemilio).
- **H Company:** [@emricksini-h](https://github.com/emricksini-h).
- **HKUST:** [@ZenAlexa](https://github.com/ZenAlexa).
- **Huawei:** [@dongjiang1989](https://github.com/dongjiang1989).
- **Hanoi University of Science and Technology:** [@nguyenthai-duong](https://github.com/nguyenthai-duong).
- **LayerScale:** [@layerscale](https://github.com/layerscale).
- **LUK-Lab:** [@bhargavchintam](https://github.com/bhargavchintam).
- **Marketlane AI:** [@PyExtreme](https://github.com/PyExtreme).
- **Naver:** [@janghyukjin](https://github.com/janghyukjin).
- **Netcompany:** [@bjck](https://github.com/bjck).
- **New York University:** [@JasperChan929](https://github.com/JasperChan929).
- **Nuvo:** [@kamb-code](https://github.com/kamb-code).
- **Pinterest:** [@TailinLyu](https://github.com/TailinLyu).
- **RadixArk:** [@kpham-sgl](https://github.com/kpham-sgl).
- **Sagora Labs:** [@dinhxuanvu](https://github.com/dinhxuanvu).
- **Tesla:** [@skpulipaka26](https://github.com/skpulipaka26).
- **Tongji University:** [@YAMY1234](https://github.com/YAMY1234).
- **UIUC:** [@Jiminator](https://github.com/Jiminator), [@livingshade](https://github.com/livingshade).
- **Affiliation not identified:** [@aarochu](https://github.com/aarochu), [@Alex-Wengg](https://github.com/Alex-Wengg), [@anhalu](https://github.com/anhalu), [@aung-san-i](https://github.com/aung-san-i), [@ayaangazali](https://github.com/ayaangazali), [@Baiiiiiiiiii](https://github.com/Baiiiiiiiiii), [@Bluexvy](https://github.com/Bluexvy), [@bojiang-li](https://github.com/bojiang-li), [@cillian82](https://github.com/cillian82), [@elizabetht](https://github.com/elizabetht), [@ellie-jan](https://github.com/ellie-jan), [@esmaydogdu](https://github.com/esmaydogdu), [@for-zero-one](https://github.com/for-zero-one), [@hbikki](https://github.com/hbikki), [@lonexreb](https://github.com/lonexreb), [@Mlight7](https://github.com/Mlight7), [@neilkg](https://github.com/neilkg), [@nvisional](https://github.com/nvisional), [@paolo-perrone](https://github.com/paolo-perrone), [@Raytorin](https://github.com/Raytorin), [@salinawu](https://github.com/salinawu), [@TanNgocDo](https://github.com/TanNgocDo), [@wguo7](https://github.com/wguo7), [@ydaiming](https://github.com/ydaiming).

For how to contribute code, docs, and recipes, see the [Contribution Guide](../../../community/contributing/overview.md).

## Key Dependencies

| **Dynamo** | **SGLang** | **TensorRT-LLM** | **vLLM** | **NIXL** | **UCX** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **v1.8.0** | `v1.0.0` | `v1.4.0rc5` | `v0.35.0` | `v1.5.2` | `v1.22.0` |

**CUDA Variants**

| **SGLang** | **TensorRT-LLM** | **vLLM** | **Triton** |
| :--- | :--- | :--- | :--- |
| 13.0 | 13.4 (runtime 13.4.1) | 13.2 (Python 3.14) | 13.5 (`26.11-py3`) |

**Dynamo Ecosystem**

| **AIPerf** | **AISimulate** | **Grove** | **KAI Scheduler** | **KV Cache Runner (KVCR)** | **ModelExpress** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `0.14.0` | `0.15.0` | `v0.2.1-beta1` | `0.19.1` | `0.2.1` | `0.9.0` |

## Breaking Changes

**ACTION REQUIRED:** the following changes may require updates before upgrading.

### Cluster and Helm Upgrades

- **Grove and KAI Scheduler:** The bundled Grove chart and external Grove preflight minimum moved `v0.2.0-beta1` -> `v0.2.1-beta1`, and bundled KAI Scheduler moved `0.17.0` -> `0.19.1` ([#20194](https://github.com/ai-dynamo/dynamo/pull/20194), [#20362](https://github.com/ai-dynamo/dynamo/pull/20362)).
  > **Migrate:** Upgrade externally managed Grove and its CRDs to v0.2.1-beta1 or later before upgrading Dynamo, or the Grove preflight fails. Migrate stale stored KAI CRD versions before retrying the Helm upgrade, and keep the KAI staleness setting when using Grove's KAI backend. See [Grove and KAI Scheduler](https://github.com/ai-dynamo/dynamo/blob/release/1.8.0/deploy/helm/charts/platform/README.md#grove-and-kai-scheduler).
- **DGDR v1beta2 APIs:** The operator installs and serves the Request, Run, and Candidate APIs by default. The legacy Helm switch no longer gates Planner live-retune RBAC ([#18313](https://github.com/ai-dynamo/dynamo/pull/18313), [#19424](https://github.com/ai-dynamo/dynamo/pull/19424)).
  > **Migrate:** Remove `--dgdr-v1beta2-enabled` from custom operator and CRD-installer commands and drop `dynamo-operator.dgdrV1Beta2.enabled` and `dynamo-operator.dgdrV1Beta2.plannerLiveRetune` from Helm overrides. With `dynamo-operator.upgradeCRD=false` (including namespace-restricted installs), install the matching CRDs before upgrading. See [DGDR v1beta2 Available by Default](https://github.com/ai-dynamo/dynamo/blob/release/1.8.0/deploy/helm/charts/platform/README.md#dgdr-v1beta2-available-by-default).
- **Environment variable order:** For DGDs whose operator origin is 1.8.0 or later, the operator now preserves source-list order with topological ordering across layers instead of sorting alphabetically, a specific definition replaces the whole general definition (including `valueFrom`), admission rejects duplicate names in `spec.env` even on unchanged updates, and generated DCDs keep graph defaults in `spec.env` instead of flattening them into the PodTemplate ([#15376](https://github.com/ai-dynamo/dynamo/pull/15376)).
  > **Migrate:** Review `spec.env` and each `podTemplate.spec.containers[*].env`, declare source variables before dependents in the same list, de-duplicate `spec.env` names, and update tooling that read defaults from generated DCD containers. Existing DGDs keep legacy output, and recreating one opts it in and causes downtime. See [Environment variable order in newly created DGDs](https://github.com/ai-dynamo/dynamo/blob/release/1.8.0/deploy/helm/charts/platform/README.md#environment-variable-order-in-newly-created-dgds).
- **Backend framework admission:** The webhook now resolves `spec.backendFramework` the way rendering does and rejects a DGD or DCD it cannot resolve (accepted, then failed in status -> rejected on `spec.backendFramework`), including on updates ([#20040](https://github.com/ai-dynamo/dynamo/pull/20040)).
  > **Migrate:** Make `spec.backendFramework` and the worker `python -m dynamo.<backend>` launcher commands name one framework, and deploy workers of different frameworks as separate DGDs. Stored resources in a mismatched state reject updates until corrected.
- **compilationCache:** Admission now requires `compilationCache.mountPath` unless the resolved backend is vLLM ([#19465](https://github.com/ai-dynamo/dynamo/pull/19465)).
  > **Migrate:** Add an explicit `compilationCache.mountPath` (and `volumeMounts[].mountPoint` for v1alpha1 `useAsCompilationCache`) for SGLang and TensorRT-LLM components before applying manifests.
- **DGD status:** A DynamoGraphDeployment now reports `failed` with reason `component_crash_looping` when a component crash-loops (stayed `pending` -> `failed`), and the DCD sets Available=False with reason `ContainerCrashLooping` ([#16426](https://github.com/ai-dynamo/dynamo/pull/16426)).
  > **Migrate:** Update automation and health checks (for example Argo CD or CI waits) that assumed crash-looping graphs stay `pending`.

### Engine and Container Upgrades

- **vLLM:** The `ai-dynamo[vllm]` extra now pins vLLM 0.35.0. The CUDA vLLM image uses Python 3.14 and CUDA 13.2 ([#18899](https://github.com/ai-dynamo/dynamo/pull/18899), [#20612](https://github.com/ai-dynamo/dynamo/pull/20612), [#20954](https://github.com/ai-dynamo/dynamo/pull/20954)).
  > **Migrate:** Python 3.14 and CUDA 13.2 are required for the v1.8.0 CUDA vLLM image (CPU and XPU images use vLLM 0.34.0).
- **SGLang runtime image:** The CUDA image moved `lmsysorg/sglang:v0.5.23-cu130-runtime` -> `lmsysorg/sglang:v1.0.0-cu130-runtime`, and SGLang 1.0.0 removed `--enable-dp-attention` in favor of `--attention-data-parallel-size` / `--attn-dp-size` ([#19471](https://github.com/ai-dynamo/dynamo/pull/19471)).
  > **Migrate:** Rebuild or repull the SGLang CUDA container, replace `--enable-dp-attention` plus `--data-parallel-size` in worker args, or pin the old base image in `container/context.yaml` to stay on SGLang 0.5.23.
- **SGLang sidecars:** Launch scripts and deploy YAMLs now set `SGLANG_RUST_SERVER=1` (Python HTTP server -> SGLang Rust server) and no longer pass `--disaggregation-bootstrap-port` ([#17431](https://github.com/ai-dynamo/dynamo/pull/17431)).
  > **Migrate:** Use SGLang v0.5.23 or later and accept the Rust-server limitations (no LoRA adapters, no `--allowed-media-domains`), stop passing `--disaggregation-bootstrap-port`, or keep pinning the previous scripts.

### Frontend and API Clients

- **Anthropic Messages API:** `/v1/messages` and `/v1/messages/count_tokens` are now served by default for chat models, usage now reports backend cache-write tokens in `cache_creation_input_tokens` and excludes them from `input_tokens`, and streaming `message_delta` always includes `"stop_sequence": null` when unmatched ([#20025](https://github.com/ai-dynamo/dynamo/pull/20025), [#17991](https://github.com/ai-dynamo/dynamo/pull/17991), [#18345](https://github.com/ai-dynamo/dynamo/pull/18345)).
  > **Migrate:** Update clients that sum usage fields to treat `input_tokens`, `cache_read_input_tokens`, and `cache_creation_input_tokens` as non-overlapping, and tolerate an explicit null `stop_sequence`.
- **Frontend chat template kwargs:** `--default-chat-template-kwargs` now merges into every chat, Responses, and Anthropic request for all backends (only with `--dyn-chat-processor vllm` -> everywhere), and the SGLang and vLLM workers no longer accept it ([#16570](https://github.com/ai-dynamo/dynamo/pull/16570)).
  > **Migrate:** Move the flag from SGLang and vLLM workers to `python -m dynamo.frontend`, and review values such as `{"enable_thinking": false}` since they now affect all backends.
- **OpenAI errors:** Handler-rendered OpenAI errors, including backend client errors, now return HTTP 422 even with `--reject-media` off (previous status such as 400 -> 422) ([#17874](https://github.com/ai-dynamo/dynamo/pull/17874)).
  > **Migrate:** Update clients and gateways that key off HTTP status to treat 422 as a client validation error.
- **Frontend Request Input Validation:** Control-token spellings in request text (for example `<|im_end|>`) now encode as ordinary text by default (`DYN_REQUEST_CONTROL_TOKENS_AS_TEXT=1` implicit), rendered chat prompts with NUL bytes are rejected with HTTP 400, and request bodies with duplicate JSON keys are rejected before dispatch ([#18159](https://github.com/ai-dynamo/dynamo/pull/18159), [#18307](https://github.com/ai-dynamo/dynamo/pull/18307)).
  > **Migrate:** Strip NUL bytes and duplicate JSON keys from client request bodies. Set `DYN_REQUEST_CONTROL_TOKENS_AS_TEXT=0` on the Frontend to restore previous control-token tokenization.
- **Responses reasoning replay:** `encrypted_content` is now emitted in a new replay encoding by default (legacy base64 -> new encoding) ([#18307](https://github.com/ai-dynamo/dynamo/pull/18307)).
  > **Migrate:** Set `DYN_RESPONSES_LEGACY_REASONING_REPLAY=1` on the frontend if clients depend on the legacy payloads.
- **`mistral` parser:** `--dyn-tool-call-parser mistral` and `--dyn-reasoning-parser mistral` now map to the Mistral v11+ (Tekken) `mistral_4` family, and pre-v11 tokenizers are rejected at registration under `DYN_PARSER_VERSION=auto` or `2` ([#18417](https://github.com/ai-dynamo/dynamo/pull/18417)).
  > **Migrate:** For pre-v11 checkpoints such as Mistral-7B-Instruct, set `DYN_PARSER_VERSION=1`, or move to a v11+ checkpoint.

### Router and Discovery

- **Two-tier routing:** The `dynamo-two-tier-cost-fn` policy now counts host-pinned (CPU) cache blocks in tier ranking (device blocks only -> `device_blocks + host_cache_hit_weight * host_blocks`, default `DYN_ROUTER_HOST_CACHE_HIT_WEIGHT` 0.75) ([#15689](https://github.com/ai-dynamo/dynamo/pull/15689)).
  > **Migrate:** Set the host cache weight to 0.0 (`--router-host-cache-hit-weight`, `DYN_ROUTER_HOST_CACHE_HIT_WEIGHT`, or `router.host_cache_hit_weight`) to restore device-only ranking.
- **Standalone indexer:** Repeated block store events are now refcounted by default (`idempotent_stores=false`), so a block stays indexed until its last remove ([#18476](https://github.com/ai-dynamo/dynamo/pull/18476)).
  > **Migrate:** Register SGLang event sources with `idempotent_stores: true` (or start the indexer with `--idempotent-stores`) so single removes still evict blocks. Leave it false for vLLM.
- **Worker selection:** The default policy no longer credits blocks a worker could fetch from a peer, which moved to the new `kvcr` policy ([#17647](https://github.com/ai-dynamo/dynamo/pull/17647)).
  > **Migrate:** Set `worker_selection.<role>.type: kvcr` with the same parameters to keep the peer-copy credit.
- **Router mode:** `--router-policy-config <file>` with any `--router-mode` other than `kv` now fails at startup (file silently ignored -> error), and the `--router-mode` default resolves to `kv` when a policy file is given ([#18544](https://github.com/ai-dynamo/dynamo/pull/18544)).
  > **Migrate:** Remove the conflicting `--router-mode`, or drop the policy file if you want non-KV routing.
- **PoolRelay and `--routing-pool`:** Routing now stops when the last ready Relay view is lost even if discovery candidates remain cached, and Relay started with `--routing-pool` now requires `--routing-pool-region` and registers with Global Discovery on each lease heartbeat ([#17716](https://github.com/ai-dynamo/dynamo/pull/17716), [#18077](https://github.com/ai-dynamo/dynamo/pull/18077)).
  > **Migrate:** Keep PoolRelay replicas reachable and ready, pass `--routing-pool-region`, and ensure Global Discovery is reachable from Relays started with `--routing-pool`.
- **Multimodal KV routing:** Exact image-aware KV routing now covers only model families planned by `dynamo-multimodal` (Qwen-VL, Qwen3-Omni, Kimi-K2.5/K3, GLM5-Next) plus the in-tree Nemotron adapter, and other families such as LLaVA fall back to text-prefix routing ([#19774](https://github.com/ai-dynamo/dynamo/pull/19774)).
  > **Migrate:** If you rely on exact image-aware routing for another family, expect text-prefix routing until it is added.

### Planner and AISim

- **AISimulate packaging:** The Python distribution and package renamed `aisimulate` / `aisimulate_core` -> `aisim` / `aisim_core`, and entry-point groups renamed `aisimulate.*` -> `aisim.*` ([#18745](https://github.com/ai-dynamo/dynamo/pull/18745)).
  > **Migrate:** Install `aisim`, update imports, and re-register third-party plugins under the `aisim.*` entry-point groups.
- **Planner `ais_perf_model`:** The `roles` mapping was replaced by a single config or a list keyed by `worker_type` ([#18680](https://github.com/ai-dynamo/dynamo/pull/18680)).
  > **Migrate:** Flatten `ais_perf_model.roles` entries into one config or a list of configs that each name their `worker_type`.
- **Live Retune and Search Space:** Setup moved from DGD root or `spec.experimental` plus hand-written trace env vars, PVC mounts, router args, and admin-port declarations -> `retune.enabled`, `retune.traceStorage.claimName`, and `retune.router.*` on a `planner` component. Admission requires one `frontend` and one `planner` component, Retune Lease state is now format v2 (unreadable by older Planners), and `retune.planner` rejects `min_workers`, `prefill_min_workers`, `decode_min_workers`, `max_num_gpus`, and `min_num_gpus` in favor of searchable `scaling_policy` ([#19493](https://github.com/ai-dynamo/dynamo/pull/19493), [#18111](https://github.com/ai-dynamo/dynamo/pull/18111)).
  > **Migrate:** Finish router rollback and cleanup with the old Planner and remove its Retune Leases, move fixed worker/GPU bounds out of the `retune.planner` search space, then enable component `retune` with a ReadWriteMany trace PVC. Restrict access to unauthenticated frontend admin port 8002. See [Live Retune uses explicit component wiring](https://github.com/ai-dynamo/dynamo/blob/release/1.8.0/deploy/helm/charts/platform/README.md#live-retune-uses-explicit-component-wiring).

### Specialized and Single-Backend Changes

- **LPX deployments:** The operator now reads only `deployment.v1.capnp.bin` with explicit `lpuUnits`, no longer reads `manifest.v2.capnp.bin` or legacy placement fields, no longer creates placement ConfigMaps under `/configs`, and rejects a conductor role on LPU-only builds (`lpx-conductor` allowed on any LPX component -> only valid on a hybrid build). The `LpuPipelineRequest` CRD also dropped `allocationMetadata` and `compilerPartitionId` ([#18596](https://github.com/ai-dynamo/dynamo/pull/18596), [#19243](https://github.com/ai-dynamo/dynamo/pull/19243)).
  > **Migrate:** Recompile models with a compiler that writes `lpuUnits`, delete every DGD with an LPX component (wait for its `LpuPipelineRequest` objects and Pods to disappear) before upgrading the operator and LPU scheduler together, then remove each `/configs` mount and volume from the manifests and re-apply. Rolling overlap is not supported. Also shorten LPX component and deployment names so derived Pod hostnames stay within 63 characters (now rejected at reconcile). See [LPX units-only deployment contract](https://github.com/ai-dynamo/dynamo/blob/release/1.8.0/deploy/helm/charts/platform/README.md#lpx-units-only-deployment-contract).
- **Realtime workers:** The realtime Omni worker now requires a stage config profile that supports `session_mode: duplex`, `--endpoint-types chat,realtime` is rejected at startup, and the realtime text worker aborts startup when `--dyn-tool-call-parser` or `--dyn-reasoning-parser` names a parser vLLM has not registered ([#20116](https://github.com/ai-dynamo/dynamo/pull/20116), [#17520](https://github.com/ai-dynamo/dynamo/pull/17520)).
  > **Migrate:** Pass a duplex profile via `--stage-configs-path` or `DYN_OMNI_STAGE_CONFIGS_PATH`, launch separate chat and realtime workers, and use vLLM-registered parser names.
- **Beam route:** `/v1/chat/completions` on the Beam route now returns HTTP 400 when it cannot enforce forced `tool_choice`, strict tools, or `parallel_tool_calls:false` (served best-effort -> rejected) ([#17626](https://github.com/ai-dynamo/dynamo/pull/17626)).
  > **Migrate:** Supply tool schemas inside OpenAI's strict subset or drop those constraints.

### Deprecated and Removed
- **TRT-LLM KVBM:** The `--connector kvbm` option and the `kvbm.trtllm_integration` Python package were removed ([#17229](https://github.com/ai-dynamo/dynamo/pull/17229)).

  > **Migrate:** Remove `--connector kvbm` and KVBM settings from TRT-LLM deployments and use `--publish-kv-events` for KV-event publishing. For vLLM, also remove `DynamoConnector` (`kvbm.vllm_integration.connector`) from `--kv-transfer-config`, as vLLM KVBM integration has been removed.
- **Per-component AIS perf model flags:** Component-specific flags are deprecated in favor of `--ais-perf-model` / `DYN_AIS_PERF_MODEL` / the `ais_perf_model` config key ([#18680](https://github.com/ai-dynamo/dynamo/pull/18680)).

  > **Migrate:** Switch to the unified input before the v1.9 removal. Mixing old and new inputs is an error.
- **Anthropic API opt-in:** `--enable-anthropic-api`, `--no-enable-anthropic-api`, `DYN_ENABLE_ANTHROPIC_API`, and the Python `enable_anthropic_api` keyword are deprecated no-ops, with removal planned for v1.9 ([#20025](https://github.com/ai-dynamo/dynamo/pull/20025)).

  > **Migrate:** Remove them from launch commands, environments, and entrypoint calls. The Messages API is always on for chat models.
- **Omni realtime selectors:** `--realtime` and `DYN_OMNI_REALTIME=true` are deprecated in favor of `--endpoint-types realtime` and `DYN_ENDPOINT_TYPES=realtime` ([#20116](https://github.com/ai-dynamo/dynamo/pull/20116)).

  > **Migrate:** Replace them when launching `dynamo.vllm.omni`.
- **`muse` parser alias:** `--dyn-tool-call-parser muse` and `--dyn-reasoning-parser muse` are deprecated in favor of `muse_glimmer` ([#18252](https://github.com/ai-dynamo/dynamo/pull/18252)).

  > **Migrate:** Replace `muse` with `muse_glimmer` (or `muse_spark_open` for Muse Spark Open) before the alias is removed.

## Features & Improvements

### Scheduling

- **Two-Tier CPU Cache Affinity:** Counted host-pinned blocks when ranking workers. `DYN_ROUTER_HOST_CACHE_HIT_WEIGHT` defaults to 0.75. Set it to zero for device-only ranking ([#15689](https://github.com/ai-dynamo/dynamo/pull/15689)).
- **Pluggable Router Hint Policies:** Added hint policies as a third Router plugin role. The `kvcr` selection policy enables peer-aware ranking and the built-in `kv_fetch` hint policy ([#17359](https://github.com/ai-dynamo/dynamo/pull/17359), [#17647](https://github.com/ai-dynamo/dynamo/pull/17647), [#17360](https://github.com/ai-dynamo/dynamo/pull/17360)).
- **Experimental Worker-Selection Policy Inputs:** Exposed resident blocks per rank, per-worker KVCR block counts, and host-pinned tier capacity as optional policy inputs. Built-in policies are unchanged ([#16078](https://github.com/ai-dynamo/dynamo/pull/16078), [#18466](https://github.com/ai-dynamo/dynamo/pull/18466)).
- **Global Router Selection Core:** Added `--use-selection-core` for round-robin pool selection. PoolRelay now publishes load and readiness to every replica, and pools without a ready Relay are no longer eligible ([#17597](https://github.com/ai-dynamo/dynamo/pull/17597), [#17716](https://github.com/ai-dynamo/dynamo/pull/17716)).
- **DynamoDB-Backed Global Router Stores:** Added optional DynamoDB stores for session-to-pool bindings and cross-region discovery registrations. Both still default to memory ([#17675](https://github.com/ai-dynamo/dynamo/pull/17675), [#17691](https://github.com/ai-dynamo/dynamo/pull/17691)).
- **Live Retune from Recorded Traces:** Added trace replay from a PVC through DGDR v1beta2 Runs. Live retune now covers scaling policy, load and throughput Planners, admin readiness, and operator-managed configuration ([#17483](https://github.com/ai-dynamo/dynamo/pull/17483), [#18111](https://github.com/ai-dynamo/dynamo/pull/18111), [#18121](https://github.com/ai-dynamo/dynamo/pull/18121), [#18154](https://github.com/ai-dynamo/dynamo/pull/18154), [#19493](https://github.com/ai-dynamo/dynamo/pull/19493)).
- **CRTC Radix-Tree Locking Performance:** Removed a process-wide scan from Router event processing and reduced the cost of single-block stores, stale-leaf cleanup, and worker block lookups ([#18574](https://github.com/ai-dynamo/dynamo/pull/18574), [#18108](https://github.com/ai-dynamo/dynamo/pull/18108), [#18084](https://github.com/ai-dynamo/dynamo/pull/18084), [#17923](https://github.com/ai-dynamo/dynamo/pull/17923)).
- **Dispatch Gate and Affinity Lanes:** Added an experimental dispatch gate for request classifiers. Separate affinity lanes prevent requests waiting on a busy worker from blocking traffic for idle workers ([#18443](https://github.com/ai-dynamo/dynamo/pull/18443), [#17311](https://github.com/ai-dynamo/dynamo/pull/17311), [#19543](https://github.com/ai-dynamo/dynamo/pull/19543)).
- **Session Affinity Store Scaling:** Added `--router-session-affinity-max-entries` (default 65,536) and skipped unnecessary ancestry checks when appending a block to a long session ([#18240](https://github.com/ai-dynamo/dynamo/pull/18240), [#18612](https://github.com/ai-dynamo/dynamo/pull/18612)).
- **Caller-Side Prepared Load Projection:** Moved load projection and threshold checks off the scheduler task. Prepared rows remain usable under backlog unless every rank of the worker is full ([#18540](https://github.com/ai-dynamo/dynamo/pull/18540), [#19433](https://github.com/ai-dynamo/dynamo/pull/19433), [#18009](https://github.com/ai-dynamo/dynamo/pull/18009), [#19236](https://github.com/ai-dynamo/dynamo/pull/19236)).
- **Lazy Decode Progress Input:** Added `DECODE_PROGRESS` so custom policies can read remaining output budgets and observation age on demand ([#16758](https://github.com/ai-dynamo/dynamo/pull/16758)).
- **Adaptive Imbalance Policy Example:** Added a policy example that favors prefix overlap under balanced load, then spreads requests when worker load diverges or sequence slots fill ([#17084](https://github.com/ai-dynamo/dynamo/pull/17084)).
- **Runtime LoRA Routing Integration:** Enabled hosted and KV-aware routing for runtime LoRA adapters. Workers with incomplete placement metadata are excluded ([#17895](https://github.com/ai-dynamo/dynamo/pull/17895)).
- **Managed Priority Pool Allocation:** Added opt-in priority allocation for fixed-shape GPU pools. The Planner waits for donor capacity before growing a higher-priority pool and retains reservations on timeout ([#17947](https://github.com/ai-dynamo/dynamo/pull/17947)).
- **Faster Worker Availability Probes:** Reused the available-worker set across scheduling stages. In a 2,048-worker replay with busy thresholds, saturation throughput rose 18.6% and median admission latency fell 15% ([#18008](https://github.com/ai-dynamo/dynamo/pull/18008)).
- **NVML Power Window Benchmarking:** Added `--benchmark-power-window-s` to record per-GPU NVML energy measurements in vLLM forward-pass benchmark results for AISimulate ([#18335](https://github.com/ai-dynamo/dynamo/pull/18335)).
- **Prompt Overlap Walk Skip:** Skipped the Router prompt-tree walk when no policy requests load. At 8,192 workers with a shared 16K prefix, throughput rose from 2,500 to 3,246 requests/s ([#18528](https://github.com/ai-dynamo/dynamo/pull/18528)).
- **Batched Scheduler Command Drain:** Batched up to eight admissions at a time. On a CPU-saturated Frontend, scheduling wait fell 96.7% and median client TTFT fell 62.7% at the same throughput ([#18538](https://github.com/ai-dynamo/dynamo/pull/18538)).
- **Standalone Router Policy Config:** Allowed `--router-policy-config` without `--router-mode kv` and rejected conflicting router modes at startup ([#18544](https://github.com/ai-dynamo/dynamo/pull/18544)).
- **Worker-Published Active-Sequence Events:** Added worker-published prefill completion and sequence release events over ZMQ, with Rust and Python registration APIs for accurate external worker load estimates ([#18903](https://github.com/ai-dynamo/dynamo/pull/18903)).
- **Online Output Length Prediction:** Added an opt-in classifier that predicts output length from session history and passes the prediction as priority to engines that schedule short replies first ([#18940](https://github.com/ai-dynamo/dynamo/pull/18940)).
- **Tool-Call Reply Signal:** Exposed `RequestProgress::reply_tool_call()` so a classifier can distinguish a tool call from a normal or unfinished reply ([#19231](https://github.com/ai-dynamo/dynamo/pull/19231)).
- **Opt-In Planner Scaling Gates:** Added opt-in gates for scale-down, throughput headroom, SLA capacity, and feedforward sizing. Corrected capacity search for attention data parallelism above one ([#19700](https://github.com/ai-dynamo/dynamo/pull/19700)).
- **Leftover Load Visibility:** Added per-worker `oldest_request_age_secs` and per-model and routing-group `expired_requests` to `GET /loads` so operators can distinguish stale load from active work ([#19731](https://github.com/ai-dynamo/dynamo/pull/19731)).
- **Smaller Per-Block Router State:** Reduced per-cached-block memory in the worker KV index and vLLM refcount dedup filter from 139 to 84 bytes using the compact `EdgeIndex` table, cutting vLLM sidecar RSS from 1,361 MiB to 941 MiB at 8.4M cached blocks ([#19763](https://github.com/ai-dynamo/dynamo/pull/19763)).
- **vLLM Lookahead Block Hashes:** Added Router support for lookahead block hashes in vLLM KV events ([#20717](https://github.com/ai-dynamo/dynamo/pull/20717)).

### Frontend & Agents

- **Anthropic Messages API Default:** Enabled Messages and token counting by default. Corrected Anthropic error shapes, beta thread rejection, cache usage, tool ordering, and refusal text ([#20025](https://github.com/ai-dynamo/dynamo/pull/20025), [#17988](https://github.com/ai-dynamo/dynamo/pull/17988), [#18595](https://github.com/ai-dynamo/dynamo/pull/18595), [#17991](https://github.com/ai-dynamo/dynamo/pull/17991), [#18377](https://github.com/ai-dynamo/dynamo/pull/18377), [#18397](https://github.com/ai-dynamo/dynamo/pull/18397), [#18493](https://github.com/ai-dynamo/dynamo/pull/18493)).
- **Chat Completions Allowed Tools:** Accepted function-only `allowed_tools` without trimming the prompt catalog. Unknown names return HTTP 400, and allowlisted calls support streaming dispatch events ([#18496](https://github.com/ai-dynamo/dynamo/pull/18496), [#19709](https://github.com/ai-dynamo/dynamo/pull/19709)).
- **First-Class Custom Chat Processors:** Added `--dyn-chat-processor`, passed vLLM request options to Python processors, and forwarded session context to Router plugins. Rust completion handling avoids phantom unary tool calls ([#18459](https://github.com/ai-dynamo/dynamo/pull/18459), [#18454](https://github.com/ai-dynamo/dynamo/pull/18454), [#19204](https://github.com/ai-dynamo/dynamo/pull/19204), [#19419](https://github.com/ai-dynamo/dynamo/pull/19419), [#18891](https://github.com/ai-dynamo/dynamo/pull/18891)).
- **SGLang Tokenizer Resolution:** Applied tokenizer overrides and fallback in the main process and preprocessing workers, including SGLang versions that moved `get_tokenizer` ([#17765](https://github.com/ai-dynamo/dynamo/pull/17765), [#18611](https://github.com/ai-dynamo/dynamo/pull/18611)).
- **Text-Only Media Handling Policies:** Added opt-in `--reject-media` for text-only models (default rejection status 415) and an `[image omitted]` replacement when a pipeline explicitly excludes images ([#17874](https://github.com/ai-dynamo/dynamo/pull/17874), [#19135](https://github.com/ai-dynamo/dynamo/pull/19135)).
- **Muse Parser Alias Migration:** Deprecated `muse` in favor of `muse_glimmer` and corrected Gemma 4 argument keys and JSON strings misread as reasoning controls ([#18252](https://github.com/ai-dynamo/dynamo/pull/18252), [#19345](https://github.com/ai-dynamo/dynamo/pull/19345)).
- **Logprobs Reporting on Frontend:** Returned requested logprobs for streamed and unary Responses. Responses and Completions now use the worker's `max_logprobs` instead of a fixed cap of 20 ([#18130](https://github.com/ai-dynamo/dynamo/pull/18130), [#19545](https://github.com/ai-dynamo/dynamo/pull/19545)).
- **Mistral Tekken Checkpoint Serving:** Added Mistral v11+ Tekken checkpoint serving with tokenizer validation at registration. Preserved confirmed tool calls in unary answers that reach the length limit ([#18417](https://github.com/ai-dynamo/dynamo/pull/18417), [#19301](https://github.com/ai-dynamo/dynamo/pull/19301)).
- **Response Id Alignment:** Matched response IDs to the Dynamo context ID in both Python chat processors while keeping `x-request-id` separate for external correlation ([#13349](https://github.com/ai-dynamo/dynamo/pull/13349)).
- **Experimental Custom JSON Modalities:** Accepted custom JSON alongside text in Chat Completions with Rust preprocessing, aggregated Python vLLM token workers, and `--enable-multimodal` ([#15433](https://github.com/ai-dynamo/dynamo/pull/15433)).
- **Base64 Image Response Serialization:** Reduced frontend CPU per 2.9 MB image response by 24% in a mocker benchmark using SIMD serialization for image generation and editing ([#18230](https://github.com/ai-dynamo/dynamo/pull/18230)).
- **Responses Agent Compatibility Alignment:** Preserved tool definitions, session hints, and reasoning order during multi-turn replay, rejected duplicate JSON fields, and retained legacy replay through `DYN_RESPONSES_LEGACY_REASONING_REPLAY=1` ([#18307](https://github.com/ai-dynamo/dynamo/pull/18307)).
- **Python Route Extension Methods:** Added POST, PUT, PATCH, DELETE, async handlers, and runtime access to Python route extensions. Routes have a 64 KiB default body limit and a 64-handler concurrency cap ([#18492](https://github.com/ai-dynamo/dynamo/pull/18492)).
- **Direct-To-Engine Frontend Serving:** Enabled frontend-hosted engines to register as direct workers without a sidecar, retaining routing, disaggregation, migration, and supervised recovery ([#18789](https://github.com/ai-dynamo/dynamo/pull/18789)).
- **Frontend Parser Override Options:** Added `--tool-call-parser` and `--reasoning-parser` for native and SGLang processors. CLI settings take precedence over environment settings and the worker model card ([#19147](https://github.com/ai-dynamo/dynamo/pull/19147)).
- **SGLang DeepSeek Recipe Processing:** Selected DeepSeek V4/V4.1 encoding from checkpoint metadata, honored template overrides, preserved repeated images in order, and kept tool argument whitespace and numeric literals ([#17656](https://github.com/ai-dynamo/dynamo/pull/17656), [#17804](https://github.com/ai-dynamo/dynamo/pull/17804), [#18770](https://github.com/ai-dynamo/dynamo/pull/18770)).
- **Kimi K3 Frontend Enablement:** Passed tool choice, response format, and thinking effort to the Kimi K3 tokenizer without a Jinja template. Assigned unique tool-call IDs and preserved reasoning with structured output ([#18247](https://github.com/ai-dynamo/dynamo/pull/18247), [#18485](https://github.com/ai-dynamo/dynamo/pull/18485), [#19702](https://github.com/ai-dynamo/dynamo/pull/19702)).

### Multimodal & Diffusion

- **Frontend Image Decoding Fidelity:** Matched Pillow's 16-bit narrowing, added optional EXIF orientation, composited transparent images on white, and preserved transparency keys in 16-bit grayscale PNGs ([#18253](https://github.com/ai-dynamo/dynamo/pull/18253), [#18962](https://github.com/ai-dynamo/dynamo/pull/18962), [#18629](https://github.com/ai-dynamo/dynamo/pull/18629), [#18788](https://github.com/ai-dynamo/dynamo/pull/18788)).
- **Qwen3-ASR Speech Recognition Support:** Added Qwen3-ASR chat and realtime transcription examples. Fixed turns over five seconds repeating the opening segment and dropping later speech ([#15671](https://github.com/ai-dynamo/dynamo/pull/15671), [#18637](https://github.com/ai-dynamo/dynamo/pull/18637)).
- **TensorRT-LLM Multimodal Input Handling:** Forwarded audio inputs, accepted images and video in one request, and normalized video bytes so repeated clips reuse KV blocks ([#15637](https://github.com/ai-dynamo/dynamo/pull/15637), [#18442](https://github.com/ai-dynamo/dynamo/pull/18442), [#18600](https://github.com/ai-dynamo/dynamo/pull/18600)).
- **Multimodal Image Routing Planner:** Added GLM-5.3-Flash image routing and unified image counting for Qwen and Kimi families, retaining text-prefix routing when image planning is unavailable ([#17121](https://github.com/ai-dynamo/dynamo/pull/17121), [#19774](https://github.com/ai-dynamo/dynamo/pull/19774)).
- **Multimodal Embedding Worker Input:** Accepted image, video, and audio messages in vLLM `/v1/embeddings` workers and returned HTTP 400 for incompatible frontend tokenization ([#16447](https://github.com/ai-dynamo/dynamo/pull/16447)).
- **Kimi K3.1 Pro Support:** Added Kimi K3.1 Pro integration with SGLang attention selection, vLLM image expansion, and kernel-aware DSA/NSA parallel decode validation ([#18363](https://github.com/ai-dynamo/dynamo/pull/18363)).
- **TITO Content Parts Support:** Accepted multimodal `content_parts` on `/inference/v1/generate`, returned expanded prompt IDs and placeholders, and cached decoded inline images by content ([#19046](https://github.com/ai-dynamo/dynamo/pull/19046)).
- **Required Encoder Stage Preservation:** Kept required encoder and prefill stages in the request path after worker loss or binding changes, rather than silently bypassing them ([#19289](https://github.com/ai-dynamo/dynamo/pull/19289)).
- **Native TRT-LLM Image EPD:** Added native TensorRT-LLM image encoder disaggregation for E+PD and E/P/D. Dynamo selects stages and TensorRT-LLM manages encoded media transfer ([#19290](https://github.com/ai-dynamo/dynamo/pull/19290)).

### Performance Modeling & Replay

- **AISimulate Dynamo Stack Forwarding:** Forwarded KV and GEMM quantization, hybrid-model state cache, and live warmup to AISimulate. Accepted agentx trace clients and chat templates ([#18653](https://github.com/ai-dynamo/dynamo/pull/18653), [#18660](https://github.com/ai-dynamo/dynamo/pull/18660), [#18663](https://github.com/ai-dynamo/dynamo/pull/18663)).
- **Fitted AIS Model Pricing Parity:** Charged one timing query per mixed forward pass in offline replay and logged when a workload store was unavailable for fitted pricing ([#18662](https://github.com/ai-dynamo/dynamo/pull/18662), [#19683](https://github.com/ai-dynamo/dynamo/pull/19683)).
- **Unified AIS Perf-Model Input:** Unified per-role model settings under `--ais-perf-model` and enabled mocker startup tuning from profiler results ([#18680](https://github.com/ai-dynamo/dynamo/pull/18680), [#19225](https://github.com/ai-dynamo/dynamo/pull/19225)).
- **Mocker KV Cache Hit Reporting:** Returned prompt and reused token counts in `engine_data.kv_cache_hit` from mock workers and preserved them through the native SGLang adapter ([#18106](https://github.com/ai-dynamo/dynamo/pull/18106)).
- **Replay Worker-Selection Policy Support:** Loaded configured worker-selection policies from the plugin registry during offline replay, including `dynamo-two-tier-cost-fn` and linked catalogs ([#18883](https://github.com/ai-dynamo/dynamo/pull/18883)).
- **KVCR Disk Tier Replay:** Added replay for KVCR disk-tier deployments using cache-owner KV events and sent fetch hints only to roles that read `KV_COPY` ([#19522](https://github.com/ai-dynamo/dynamo/pull/19522)).

### Fault Tolerance & Observability

- **Request-Keyed NVTX Ranges:** Keyed NVTX ranges by request across worker transport, Python handlers, and Router stages. Added `nsys_request_timeline.py` to print a request timeline across processes ([#18552](https://github.com/ai-dynamo/dynamo/pull/18552), [#19277](https://github.com/ai-dynamo/dynamo/pull/19277), [#19278](https://github.com/ai-dynamo/dynamo/pull/19278), [#19279](https://github.com/ai-dynamo/dynamo/pull/19279), [#19280](https://github.com/ai-dynamo/dynamo/pull/19280)).
- **OpenAI HTTP Path NVTX Instrumentation:** Added frontend HTTP ranges and a first-token marker for Completions, with a separate range for Python response encoding ([#17706](https://github.com/ai-dynamo/dynamo/pull/17706), [#17707](https://github.com/ai-dynamo/dynamo/pull/17707)).
- **OTLP Metrics Export Coverage:** Exported the previously missing 45 Frontend, transport, and runtime metric families over OTLP and added Triton and Planner metrics ([#18957](https://github.com/ai-dynamo/dynamo/pull/18957), [#19622](https://github.com/ai-dynamo/dynamo/pull/19622)).
- **Request Trace File Output:** Added model and external request ID to request-end records and optional time-based file rotation for low-traffic deployments ([#18103](https://github.com/ai-dynamo/dynamo/pull/18103), [#19829](https://github.com/ai-dynamo/dynamo/pull/19829)).
- **Request Migration Correctness Hardening:** Reported the worker that served each migrated request, updated native generation bodies on retry, and read the active attempt's stream directly ([#19363](https://github.com/ai-dynamo/dynamo/pull/19363), [#17802](https://github.com/ai-dynamo/dynamo/pull/17802), [#18404](https://github.com/ai-dynamo/dynamo/pull/18404)).
- **Configurable Engine Metric Prefixes:** Added `DYN_EXTRA_METRIC_PREFIXES` to export custom metrics such as external KV connector series without editing worker code ([#15312](https://github.com/ai-dynamo/dynamo/pull/15312)).
- **Per-Request Metrics Opt-In Flag:** Put TensorRT-LLM per-request counts, latency, and transfer metrics behind `--publish-per-request-metrics`, which requires `--publish-metrics` ([#18170](https://github.com/ai-dynamo/dynamo/pull/18170)).
- **Per-Signal OpenTelemetry Export Switches:** Allowed separate OTLP trace and log export with `OTEL_TRACES_EXPORTER` and `OTEL_LOGS_EXPORTER`, preserving trace and span IDs in logs when tracing is off ([#18274](https://github.com/ai-dynamo/dynamo/pull/18274)).
- **Keyed NVTX vLLM Ranges:** Added request keys to vLLM prefill and decode ranges so Nsight Systems can join worker time to frontend, Router, and transport activity ([#19833](https://github.com/ai-dynamo/dynamo/pull/19833)).
- **Keyed NVTX Request Ranges:** Added request keys and engine request IDs to TensorRT-LLM prefill, decode, and aggregated handler ranges ([#19835](https://github.com/ai-dynamo/dynamo/pull/19835)).

### Kubernetes Deployment

- **Multi-Cluster Services Pool Registry:** Added operator-created `ServiceExport` resources that announce Global Router pools to other clusters through the Multi-Cluster Services API, replacing manual per-pool and per-frontend exports and name-length checks, with the new `global-discovery-mcs` module and `dynamo.mcs.v1` registry proto contract ([#17412](https://github.com/ai-dynamo/dynamo/pull/17412), [#17629](https://github.com/ai-dynamo/dynamo/pull/17629), [#17630](https://github.com/ai-dynamo/dynamo/pull/17630)).
- **DGDR v1beta2 Override Semantics:** Added a shared `spec.overrides.dgd` override applied atomically and validated by a server-side DGD dry run, enabled the DGDR v1beta2 APIs by default by removing the `--dgdr-v1beta2-enabled` gate, and added a `{$null: true}` deletion marker to work around `kubectl apply` stripping nulls ([#17683](https://github.com/ai-dynamo/dynamo/pull/17683), [#18313](https://github.com/ai-dynamo/dynamo/pull/18313), [#19042](https://github.com/ai-dynamo/dynamo/pull/19042)).
- **DGDR AISimulate Input Handling:** Added admission validation of DGDR v1beta2 AISimulate input against JSON Schema generated from the pinned AISimulate model, and added a typed KV-transfer bandwidth field so disaggregated candidates were no longer scored with instantaneous prefill-to-decode transfer ([#17518](https://github.com/ai-dynamo/dynamo/pull/17518), [#19475](https://github.com/ai-dynamo/dynamo/pull/19475)).
- **LPU-Unit LPX Deployment Rendering:** Rendered LPX deployments from explicit `lpuUnits` in `deployment.v1`, removed the legacy manifest and placement-file renderer, restricted LPU-only engines to serving from Agent Pods, and added speculative pairing of an agent-only draft with an agent runtime sidecar target ([#18596](https://github.com/ai-dynamo/dynamo/pull/18596), [#19243](https://github.com/ai-dynamo/dynamo/pull/19243), [#18192](https://github.com/ai-dynamo/dynamo/pull/18192), [#19901](https://github.com/ai-dynamo/dynamo/pull/19901)).
- **Hybrid GPU Pod Placement:** Added opt-in provision-and-prune placement to the LPX controller that keeps GPU Pod replicas in each LPU fabric pod of a strict-hybrid workload, and wrote each placed Pod's pipeline stage so one rank forms one pipeline with one stage per fabric pod ([#19633](https://github.com/ai-dynamo/dynamo/pull/19633), [#20176](https://github.com/ai-dynamo/dynamo/pull/20176)).
- **Snapshot Restore Contract Hardening:** Relaxed the checkpoint restore webhook to accept any direct `python -m <module>` entrypoint under the single `experimental.checkpoint.enabled: true` opt-in, applied destination settings including `HF_HUB_OFFLINE` on restore, and rendered the `mpodcheckpointrestore.kb.io` webhook only when checkpointing is enabled ([#15556](https://github.com/ai-dynamo/dynamo/pull/15556), [#18166](https://github.com/ai-dynamo/dynamo/pull/18166), [#18167](https://github.com/ai-dynamo/dynamo/pull/18167), [#18431](https://github.com/ai-dynamo/dynamo/pull/18431)).
- **Kubernetes Discovery Caching Efficiency:** Reused cached `DynamoWorkerMetadata` parses when uid and resourceVersion were unchanged, and bounded discovery persistence to three attempts with 10-second limits so a stalled API request surfaced a registration error instead of blocking model publication ([#19529](https://github.com/ai-dynamo/dynamo/pull/19529), [#17575](https://github.com/ai-dynamo/dynamo/pull/17575)).
- **Experimental Backend Changes:** Allowed a DGD with `nvidia.com/enable-backend-framework-change: "true"` to roll workers to a different `spec.backendFramework`. Admission rejects the change for deployments with a Planner, multinode components, or workers using checkpointing, failover, or GPU Memory Service ([#20040](https://github.com/ai-dynamo/dynamo/pull/20040)).
- **Explicit DGDR Rerun Intent:** Added an optional `spec.rerun.reason` field to v1beta2 DynamoGraphDeploymentRequest and DynamoGraphDeploymentRun inputs, so changing it creates a fresh immutable Run through cancel-and-replace without altering search inputs, with the reason recorded in the replacement Run for auditability ([#15930](https://github.com/ai-dynamo/dynamo/pull/15930)).
- **EPP Tokenization off Async Workers:** Moved chat template rendering and tokenization in the Endpoint Picker onto the blocking pool so long prompts no longer block shared async workers, and added stage and event-loop delay metrics plus opt-in diagnostics via `DYN_EPP_TASK_METRICS` and `DYN_EPP_STREAM_SUMMARY` ([#17250](https://github.com/ai-dynamo/dynamo/pull/17250)).
- **Pareto Multi-Objective Search Support:** Enabled the `Pareto` objective mode end to end in DGDR v1beta2, replacing the previous CEL guard and stubs with validation requiring `metrics` for Pareto and `metric` for Optimize, and tracked the full live Pareto front using AISimulate's own dominance function ([#17611](https://github.com/ai-dynamo/dynamo/pull/17611)).
- **Operator REST Client Metrics:** Upgraded the Operator to controller-runtime v0.25.2 and enabled client-go REST client metrics on the existing `/metrics` endpoint, exposing Kubernetes API request latency, DNS resolution, payload sizes, rate limiter waits, and retries, with no CRD, chart, or admission changes ([#18012](https://github.com/ai-dynamo/dynamo/pull/18012)).
- **Planner Live Retune RBAC:** Removed the Helm gates on Planner live retune RBAC so every Planner ServiceAccount receives namespace-scoped DGDR Request, Run, Candidate, and Lease permissions, with retune still opt-in via `retune.executor: dgdr` and the retired `dynamo-operator.dgdrV1Beta2.*` values no longer affecting rendering ([#19424](https://github.com/ai-dynamo/dynamo/pull/19424)).
- **Configurable DGDR Output-Copier Image:** Added the optional `dgdr.outputCopierImage` operator setting, exposed as the Helm value `dynamo-operator.dgdr.outputCopierImage`, so v1beta1 DGDR profiling Jobs can use a private registry or digest-pinned kubectl image, while `bitnami/kubectl:latest` stays the default and per-request images still take precedence ([#18201](https://github.com/ai-dynamo/dynamo/pull/18201)).
- **KAI Scheduler Queue Integration:** Added `global.kai-scheduler.schedulerName` and `orchestrators.kaiScheduler.schedulerName` settings, defaulting to `kai-scheduler`, so Grove components using a different scheduler identity still get the KAI queue label, and made the `dynamo-platform` chart wait for the KAI queue controller and webhook, fixing cold `helm install --wait` failures when `global.kai-scheduler.install=true` ([#18961](https://github.com/ai-dynamo/dynamo/pull/18961), [#16723](https://github.com/ai-dynamo/dynamo/pull/16723)).
- **Grove Multinode Restart Cascade:** Added an opt-in Dynamo Graph Deployment annotation (`nvidia.com/grove-recreate-group-on-pod-restart: "true"`) so multi-node vLLM replicas on Grove recover after a leader container restart instead of stalling until Grove's 15m default `terminationDelay`, and deployments without it are unchanged ([#19911](https://github.com/ai-dynamo/dynamo/pull/19911)).
- **Environment Variable Order Preservation:** Added semantic environment handling to the Operator so more-specific definitions replace whole `EnvVar` bindings, including `valueFrom`, and cross-layer references resolve in a stable order without sorting user lists. Added an optional root `spec.env` field to DynamoComponentDeployment that keeps graph defaults through DGD to DCD lowering, and older resources keep their previous rendering and hashing ([#15376](https://github.com/ai-dynamo/dynamo/pull/15376)).
- **Operator Rolling Update Strategy:** Replaced the `Recreate` strategy on the Operator controller-manager with `RollingUpdate` (`maxSurge: 1`, `maxUnavailable: 0`), so the Operator and its CRD conversion webhook stay available during Helm chart upgrades instead of going offline while pods restart ([#15413](https://github.com/ai-dynamo/dynamo/pull/15413)).
- **Crash-Loop Graph Failure Detection:** Added crash-loop detection to the Operator so a DynamoGraphDeployment reports `failed` with reason `component_crash_looping`, naming the Pod, container, and exit code, instead of staying `pending`. It covers Grove, Deployment-backed, and DisaggregatedSet components, so Argo CD health checks and CI waits no longer hit their own timeouts ([#16426](https://github.com/ai-dynamo/dynamo/pull/16426)).

### SGLang

- **SGLang Rust Server Sidecar:** Moved the sidecar's launch scripts, Kubernetes examples and docs to SGLang's Rust server (`SGLANG_RUST_SERVER=1`, SGLang v0.5.23 or later), and one sidecar per node now registers all of that node's Rust listeners as a single Dynamo worker, supporting `--attn-dp-size` and `--dp-size` on aggregated and decode workers ([#17431](https://github.com/ai-dynamo/dynamo/pull/17431), [#17610](https://github.com/ai-dynamo/dynamo/pull/17610)).
- **SGLang api.v1 gRPC Migration:** Moved the SGLang sidecar from the `sglang.runtime.v1` gRPC contract to `sglang.api.v1`, requiring SGLang's Rust server (`SGLANG_RUST_SERVER=1`) v0.5.23 or later and failing at startup with a contract-mismatch error otherwise. Media URLs now forward through typed `image_data`, `video_data` and `audio_data` fields ([#17219](https://github.com/ai-dynamo/dynamo/pull/17219)).
- **Experimental SGLang Worker Withdrawal:** Added reversible request draining for standalone aggregated SGLang workers through `POST /engine/drain`, `GET /engine/status` and `POST /engine/resume` on the system listener, so a worker can leave discovery, finish admitted requests and streams, and rejoin without a process restart ([#17570](https://github.com/ai-dynamo/dynamo/pull/17570)).
- **Direct SGLang Engine Serving:** Added a `--direct` frontend mode that serves stock SGLang Rust servers (v0.5.23+) over `--engine-url` without a Dynamo sidecar or etcd, with each engine reporting its own role, model, parsers and KV publishers, and rewrote loopback KV-event endpoints to the engine host for multi-node KV routing ([#19568](https://github.com/ai-dynamo/dynamo/pull/19568)).

### TensorRT-LLM

- **Priority and Arrival Forwarding:** Forwarded request priority hints and elapsed-since-arrival timing to TensorRT-LLM workers, so the waiting queue honors `routing.priority` when `waiting_queue_policy` is `priority` and disaggregated decode admits requests by original frontend arrival. The Gateway API endpoint picker now sends `x-dynamo-elapsed-since-arrival-ms` ([#18772](https://github.com/ai-dynamo/dynamo/pull/18772)).

### vLLM

- **Realtime Text Tools and Prefill:** Added function tools to vLLM realtime text sessions, including `tools`, `tool_choice`, `parallel_tool_calls`, streamed function call items, `conversation.item.delete`, held-request prefill, reasoning effort, and per-session sampling options. Fixed responses hanging after `response.created` when held prefill passed a null `skip_special_tokens` ([#17520](https://github.com/ai-dynamo/dynamo/pull/17520), [#20290](https://github.com/ai-dynamo/dynamo/pull/20290)).
- **vLLM Causal Scoring Support:** Enabled text-only causal scoring with vLLM through the `POST /v1/decisions` and `POST /v1/systemone` APIs, gated behind an explicit `--systemone-serial` / `DYN_VLLM_SYSTEMONE_SERIAL` opt-in validated before engine startup. Engine errors return a sanitized 500 and cancellations return 503 ([#18381](https://github.com/ai-dynamo/dynamo/pull/18381)).
- **In-Place LoRA Hot Swap:** Added a `load_inplace` option to `load_lora` in the vLLM backend that swaps adapter weights under the same LoRA ID without draining in-flight requests or resetting the prefix cache, so reinforcement learning rollouts pick up the latest policy ([#19474](https://github.com/ai-dynamo/dynamo/pull/19474)).

### Infrastructure Modernization

- **Velo Response-Plane Transport Tuning:** Changed workers to serve requests with a different response plane, logging one warning per process instead of failing, kept Velo on tcp under TLS so rolling upgrades need no config change, removed a per-item serialization copy, and let the kernel autotune frontend-to-worker TCP buffers ([#17885](https://github.com/ai-dynamo/dynamo/pull/17885), [#18229](https://github.com/ai-dynamo/dynamo/pull/18229), [#18703](https://github.com/ai-dynamo/dynamo/pull/18703)).
- **Global Discovery Router Registration:** Added Global Frontend replica registration and renewal through Global Discovery Service via `--router-discovery registrations` with `--router-replica-id` and `--router-advertise-url`, so deployments discover pools and routers through DynamoDB without static lists or MCS, and made the MCS backend take a pool's region from the `topology.kubernetes.io/region` label ([#18198](https://github.com/ai-dynamo/dynamo/pull/18198), [#17604](https://github.com/ai-dynamo/dynamo/pull/17604)).
- **Namespace-Scoped Discovery Watches:** Scoped etcd discovery reads and watches to the queried namespace so a frontend with an exact `--namespace` reconciles only its own, batched Kubernetes custom resource writes, fixed the readiness watch label selector, and let the frontend see model cards of registered but not-yet-Ready workers so models stay up through rolling updates ([#18533](https://github.com/ai-dynamo/dynamo/pull/18533), [#20061](https://github.com/ai-dynamo/dynamo/pull/20061)).

### General

- **Request-Time LoRA Adapter Resolution:** Added a backend-neutral request-time LoRA resolver ABI with typed errors, validated plugin imports, and an operator-allowlisted resolver chain, plus LoRA identity helpers in `dynamo-lora`, a dormant placement policy, and `DYN_LORA_S3_TLS_INSECURE` (default `false`) to skip TLS verification for LoRA S3 downloads from private-CA storage ([#15835](https://github.com/ai-dynamo/dynamo/pull/15835), [#17893](https://github.com/ai-dynamo/dynamo/pull/17893), [#17891](https://github.com/ai-dynamo/dynamo/pull/17891), [#18072](https://github.com/ai-dynamo/dynamo/pull/18072)).
- **TokenSpeed Headless Engine Integration:** Moved the `dynamo.tokenspeed` worker onto TokenSpeed's headless engine, launched as a child process over its msgpack ZMQ wire, and added an opt-in `--freeze-gc-after-init` flag (`DYN_TOKENSPEED_FREEZE_GC_AFTER_INIT`) that freezes the start-up heap and raises GC thresholds ([#18328](https://github.com/ai-dynamo/dynamo/pull/18328), [#19205](https://github.com/ai-dynamo/dynamo/pull/19205)).
- **Python Binding Request-Path Performance:** Linked jemalloc into the `dynamo._core` Python extension with a background purge thread, replacing the `DYN_FRONTEND_JEMALLOC` re-exec and `LD_PRELOAD` path, read `token_ids` and `extra_args` directly in `RoutedEngine.generate`, and boxed large `LLMEngineOutput` fields, cutting `Annotated<LLMEngineOutput>` from 1,112 to 632 bytes ([#18151](https://github.com/ai-dynamo/dynamo/pull/18151), [#18380](https://github.com/ai-dynamo/dynamo/pull/18380), [#18408](https://github.com/ai-dynamo/dynamo/pull/18408)).
- **Triton Sidecar Support:** Added Triton Inference Server support to the Dynamo sidecar, with HTTP and gRPC options, model discovery through Triton's repository index, and repeatable `--export` model filtering, and wrote prompt token ids in one pass in the LPX, SGLang, TensorRT-LLM, and vLLM engines ([#17902](https://github.com/ai-dynamo/dynamo/pull/17902), [#19822](https://github.com/ai-dynamo/dynamo/pull/19822)).
- **Nsight Operator Profiling Skill:** Added the `profile-with-nsight-operator` agent skill, listed in the `AGENTS.md` skill index, so a coding agent can record Nsight Systems profiles of named Dynamo components through NVIDIA Nsight Operator and verify every expected pod produced a report ([#17315](https://github.com/ai-dynamo/dynamo/pull/17315)).
- **Routing Pool Discovery Registration:** Added Relay routing pool registration with Global Discovery, so a pool started with `--routing-pool` appears in `GET /pools` and renews on each lease heartbeat, along with `--routing-pool-region` (now required) and `--routing-pool-frontends` flags and a `routing_pool_unregistered_reason` health field ([#18077](https://github.com/ai-dynamo/dynamo/pull/18077)).
- **Optional Worker Logging Setup:** Added a `configure_logging` field to `WorkerConfig` so engines embedded in another framework's process can skip Dynamo's Python logging setup and keep the host's root handlers and level, with the default remaining `True` for every `python -m dynamo.<backend>` entrypoint ([#18452](https://github.com/ai-dynamo/dynamo/pull/18452)).

### Dynamo Enterprise

- **Certified SGLang Image:** Moved the Enterprise SGLang runtime to a certified NIM base alongside vLLM and refreshed both base images ([#20343](https://github.com/ai-dynamo/dynamo/pull/20343), [#21029](https://github.com/ai-dynamo/dynamo/pull/21029), [#20954](https://github.com/ai-dynamo/dynamo/pull/20954)).
- **Enterprise Sidecar:** Added `dynamo-sidecar-enterprise` to the Enterprise collection with support for vLLM in this release ([#20980](https://github.com/ai-dynamo/dynamo/pull/20980)).

## Recipes

### New Recipes

- **Nemotron 3.5 Super VL Certified Recipes:** Added the first Dynamo Enterprise Certified recipes, aggregated and disaggregated vLLM deployments of Nemotron 3.5 Super VL 120B-A12B-NVFP4 on B200 using Enterprise Support images, with image and video serving enabled ([#19021](https://github.com/ai-dynamo/dynamo/pull/19021), [#19918](https://github.com/ai-dynamo/dynamo/pull/19918), [#20981](https://github.com/ai-dynamo/dynamo/pull/20981)).
- **Kimi-K3.1-Pro Deployment Recipes:** Added experimental Kimi-K3.1-Pro serving recipes with SGLang configurations for GB300 and vLLM configurations for B200, GB300, and Vera Rubin NVL72, covering aggregated and disaggregated deployments plus multimodal and speculative-decoding variants, with setup and benchmark docs ([#18083](https://github.com/ai-dynamo/dynamo/pull/18083)).
- **Cosmos3 Super Reasoner Recipe:** Added a Cosmos3 Super Reasoner (FP8) recipe for 8x H200 with round-robin and session-affinity aggregated vLLM deployments, smoke test, and AIPerf benchmark, and updated the Cosmos3 Nano Reasoner benchmark to send the video before the question so questions about one video reuse the cached prefill ([#18434](https://github.com/ai-dynamo/dynamo/pull/18434)).
- **Inkling 2 Mini Recipes:** Added SGLang recipes for Inkling 2 Mini (`thinkingmachines/Inkling-2-Mini`), a multimodal thinking MoE with NVFP4 routed experts, covering aggregated and disaggregated (1P1D) configurations on B200 and Vera Rubin NVL72 with tensor and expert parallelism 2, multimodal image input, a model cache PVC, and a Hugging Face download Job ([#19276](https://github.com/ai-dynamo/dynamo/pull/19276)).
- **DeepSeek-V4.1-Flash Sidecar Recipes:** Added GB300 deployment recipes for DeepSeek-V4.1-Flash with Dynamo Sidecar ([#20977](https://github.com/ai-dynamo/dynamo/pull/20977)).

### Recipe Updates

- **Required Recipe Lifecycle Badges:** Added a required lifecycle badge (`functional`, `optimized`, `nvidia-certified`, or `community`) to every recipe target in the docs catalog, with `validate.py` enforcing the evidence each badge needs. ([#15856](https://github.com/ai-dynamo/dynamo/pull/15856)).
- **Nemotron Super VL Recipe Tuning:** Dropped the 200 GiB CPU KV tier from decode workers in the B200, GB200, B300, and GB300 disaggregated vLLM recipes so decode uses `NixlConnector` alone ([#17977](https://github.com/ai-dynamo/dynamo/pull/17977)), lowered the frontend memory request from 128Gi to 16Gi across all 16 Super VL recipes where it blocked scheduling ([#17979](https://github.com/ai-dynamo/dynamo/pull/17979)), and restored documented benchmark Job defaults ([#18334](https://github.com/ai-dynamo/dynamo/pull/18334)).
- **DeepSeek V4.1 Flash Recipe Updates:** Pinned the vLLM runtime image to `1.6.0-deepseek-v4.1-flash-dev.2-post.1` across all six DeepSeek V4.1 Flash recipes and changed the H200 aggregated recipe to 2 x TP4 (8 GPUs, 2 replicas) at concurrency 56, with docs updated with new measurements ([#18141](https://github.com/ai-dynamo/dynamo/pull/18141)).
- **B200 DSpark Attention Backend:** Fixed the `nemotron-3.5-lightning/vllm/disagg-b200-dspark-bf16` recipe failing to become Ready by setting `--attention-backend FLASH_ATTN` on prefill and decode workers, keeping a uniform KV-cache layout so NIXL registration succeeds instead of aborting at startup ([#18244](https://github.com/ai-dynamo/dynamo/pull/18244)).
- **DeepSeek V4 Pro NUMA Fix:** Added `--no-numa-bind` to the DeepSeek V4 Pro GB200 aggregated vLLM recipe, working around a vLLM 0.34.0 race that crashed the headless worker pod with `AssertionError: Executable was changed during NUMA binding context` and left the deployment stuck short of Ready ([#19656](https://github.com/ai-dynamo/dynamo/pull/19656)).

## Bug Fixes

### Scheduling

- **Planner Pending-Startup Capacity Handling:** Reworked the Planner's power-disabled startup to proceed once every required role has a serving worker and the only shortfall is verified pending startup capacity, made the FPM subscriber follow a worker's real endpoint, and extended the tolerance to Global Planner pool connectors that previously waited the full 30 minutes ([#16735](https://github.com/ai-dynamo/dynamo/pull/16735), [#18998](https://github.com/ai-dynamo/dynamo/pull/18998)).
- **Positional Indexer Removal Correctness:** Fixed the Router's positional indexer to drop `(position, local_hash)` entries once the last worker holding a block was removed, and made batched Removed events skip unknown block hashes and continue with the remaining blocks, matching RadixTree and CRTC behavior ([#17962](https://github.com/ai-dynamo/dynamo/pull/17962), [#17970](https://github.com/ai-dynamo/dynamo/pull/17970)).
- **Indexer Worker Removal Ordering:** Routed `KvIndexer` worker and DP-rank removals through the FIFO mutation queue so later `Stored` events can no longer resurrect a removed worker with stale blocks, and made standalone indexer deregistration retire its ZMQ listeners before removal ([#16990](https://github.com/ai-dynamo/dynamo/pull/16990), [#19610](https://github.com/ai-dynamo/dynamo/pull/19610)).
- **Repeated KV Event Refcounting:** Stopped refcounting repeated SGLang KV event stores in the worker publisher, and made the standalone indexer refcount repeated vLLM store and remove events, skipping counts for sources registered with the new `idempotent_stores` setting, which the Kubernetes EPP sets when `DYN_EPP_TOKENIZER_PROTOCOL=sglang-renderer` ([#18904](https://github.com/ai-dynamo/dynamo/pull/18904), [#18476](https://github.com/ai-dynamo/dynamo/pull/18476)).
- **Prefill Load Booking Accounting:** Fixed out-of-order prefill completions under `--router-prefill-load-model ais` so remaining prefills keep their booked load, settled excess progress before booking new work, and revised the duplicate `AddRequest` rule so an Add from the router owning an existing mirror replaces the stale mirror ([#19113](https://github.com/ai-dynamo/dynamo/pull/19113), [#17247](https://github.com/ai-dynamo/dynamo/pull/17247), [#19453](https://github.com/ai-dynamo/dynamo/pull/19453)).
- **Decode Surface Plot Robustness:** Kept THOROUGH decode profiling results when SciPy could not triangulate samples by falling back from cubic to linear interpolation, skipping diagnostic surfaces with a warning, reporting a clear error on zero valid measurements, and suppressing a matplotlib polygon padding overflow when saving plots ([#18725](https://github.com/ai-dynamo/dynamo/pull/18725), [#19272](https://github.com/ai-dynamo/dynamo/pull/19272)).
- **Prefill Request Cancellation Propagation:** Propagated client cancellation from the Router to remote prefill workers in disaggregated serving, using paired `disagg_prefill_cancel_anytime_v1` metadata, and extended it to decode queue-deadline refusals that previously left the SGLang prefill worker's active request count at 1 ([#14775](https://github.com/ai-dynamo/dynamo/pull/14775), [#18597](https://github.com/ai-dynamo/dynamo/pull/18597)).
- **Standalone Router Metrics Tracking:** Fixed missing router timing and KV hit-rate metrics in standalone Router deployments by creating a local request tracker when a preprocessed request arrives without one. Requests that already carry a tracker keep their existing behavior ([#10780](https://github.com/ai-dynamo/dynamo/pull/10780)).
- **Planner GPU Ceiling Clamp:** Fixed `proportional_clamp_pair` in the Planner so the GPU ceiling path caps decode replicas at the requested count instead of spending GPUs freed from prefill on unrequested decode replicas with asymmetric worker shapes ([#13064](https://github.com/ai-dynamo/dynamo/pull/13064)).
- **Profiler Attention DP Forwarding:** Fixed endpoint prefill profiling to forward the configured attention data-parallel size and decode benchmarking to forward the requested warmup request count to both AIPerf invocations, so multi-rank and custom warmup settings are no longer replaced with defaults ([#15130](https://github.com/ai-dynamo/dynamo/pull/15130)).
- **Frontend Port Argument Parsing:** Fixed the Profiler's frontend port detection in the vLLM and SGLang configuration modifiers to recognize both `--http-port VALUE` and `--http-port=VALUE`, with the last value winning, and to fall back to the default port when the value is missing ([#15694](https://github.com/ai-dynamo/dynamo/pull/15694)).
- **Session-Affinity Selection Observability:** Unified logging and metrics for KV Router session-affinity hits, which now emit the `Selected worker` log line with a new `selection` field (`session_affinity`, `pinned`, or `kv`). Worker selection is unchanged, but log filters matching the old `Selected pinned worker` text need updating ([#15773](https://github.com/ai-dynamo/dynamo/pull/15773)).
- **Qwen3-VL MoE Image Routing:** Added `qwen3_vl_moe` to the TensorRT-LLM worker's multimodal routing allowlist so Qwen3-VL MoE requests resolve the image token marker instead of falling back to text-prefix routing, giving image-aware KV routing for that checkpoint ([#16970](https://github.com/ai-dynamo/dynamo/pull/16970)).
- **Aggregated Prompt Logprobs Cache Credit:** Denied cached-prefix credit in the Router for aggregated requests that set `prompt_logprobs`, including zero, since scoring recomputes the prompt. Worker selection, queue costing, and prefill booking now account for the full prompt length ([#17441](https://github.com/ai-dynamo/dynamo/pull/17441)).
- **Optional Router Search Policy:** Fixed Router search space generation so a public search spec that sets `prefill_load_model` without `policy` is validated as a `RouterRecommendationConfig` and planned normally, instead of failing with an extra-inputs validation error ([#17767](https://github.com/ai-dynamo/dynamo/pull/17767)).
- **Strict Worker Flag Parsing:** Applied strict boolean parsing to `is_eagle` and `engine_owned_mm_identity` on worker upsert and patch requests in the KV Router selection service, so values such as `"false"` now raise a `ValueError` instead of being coerced to true ([#17910](https://github.com/ai-dynamo/dynamo/pull/17910)).
- **HostPinned Cache Namespace Preservation:** Fixed the KV Router dropping blocks stored on top of a salted prefix when `cache_salt` requests were combined with vLLM's native CPU offload, by skipping namespace demotion for HostPinned placeholder stores ([#18060](https://github.com/ai-dynamo/dynamo/pull/18060)).
- **ARIMA Zero-Forecast Lock Fix:** Fixed the Planner ARIMA load predictor so nearly constant positive request-length observations no longer lock forecasts at zero and make throughput capacity unavailable. Near-constant series are now detected before fitting, and genuine zero-demand forecasts are unchanged ([#18152](https://github.com/ai-dynamo/dynamo/pull/18152)).
- **HiCache Shared Cache Credit:** Fixed the KV Router to credit only the HiCache pages SGLang actually prefetches, skipped the shared-cache lookup for LoRA requests, and fixed shared-cache key matching for attention-DP workers, so requests are no longer routed to workers that recompute most of the prompt ([#18176](https://github.com/ai-dynamo/dynamo/pull/18176)).
- **Binary KV Event Extra Keys:** Fixed KV event decoding so block extra keys arriving as raw non-UTF-8 msgpack binary values, such as vLLM's SHA-256 digests with prompt embeds enabled, no longer fail the whole event batch, while prompt-embeds blocks stay out of the KV index ([#18473](https://github.com/ai-dynamo/dynamo/pull/18473)).
- **Local Checkpoint Size Accuracy:** Fixed the Profiler's local model directory reader to select weight files the same way as the Hugging Face Hub reader, so models stored in multiple formats or with an `original/` copy no longer report a `model_size` two or more times too large ([#18508](https://github.com/ai-dynamo/dynamo/pull/18508)).
- **Offline Replay KV Events:** Fixed offline replay to honor `--no-router-kv-events`, so the replay Router predicts cache hits from its own routing decisions and expires them after the configured TTL. Predict configs now accept `router.use_kv_events`, and hybrid engines with an explicit `prefix_match_unit` replay instead of being refused ([#18650](https://github.com/ai-dynamo/dynamo/pull/18650)).
- **KV Indexer Lane Exit Handling:** Fixed acknowledged KV indexer waits hanging forever when their event lane exited, so worker removal, reset, flushes, snapshot dumps, and related requests now return the existing `IndexerOffline` error ([#19002](https://github.com/ai-dynamo/dynamo/pull/19002)).
- **Packed Token ID Decoding:** Fixed the standalone Router's `best_worker_id` RPC to decode packed little-endian int32 token IDs with the same helper as `get_overlap_scores`, so KV cache hits are no longer missed, and truncated packed input now raises a `ValueError` ([#19248](https://github.com/ai-dynamo/dynamo/pull/19248)).
- **Prefill Hop Block Tracking:** Fixed the KV Router prefill hop to track neither active nor output blocks, which lets a frontend started with `--router-track-output-blocks` serve disaggregated deployments whose prefill workers advertise no router settings instead of failing every request ([#19270](https://github.com/ai-dynamo/dynamo/pull/19270)).
- **In-Process vLLM Inventory Lifetime:** Fixed the KV state agent to treat in-process vLLM KVCR slots as non-durable, resetting inventory on attach and clearing it on detach, so the Router no longer scores KV blocks from a dead or restarted worker ([#19312](https://github.com/ai-dynamo/dynamo/pull/19312)).
- **ThunderAgent Booked Charge Tracking:** Fixed per-worker usage accounting in the ThunderAgent request classifier by tracking each program's exact booked charge, so output-token growth during a turn no longer corrupts other sessions' capacity accounting or bypasses `pause_threshold` backpressure ([#19768](https://github.com/ai-dynamo/dynamo/pull/19768)).
- **Binary Bootstrap Handoff UUIDs:** Fixed `BootstrapInfo.handoff_id` deserialization to accept either UUID text or 16 raw UUID bytes, so decode requests passed from Python through the Router reach the worker with the original handoff identity instead of failing with a type error ([#19773](https://github.com/ai-dynamo/dynamo/pull/19773)).
- **Replica Sync Event Drops:** Removed the explicit yield after a capped batch in the Router's active-sequence replica apply task. On busy frontends it caused dropped replica events and a stale view of load booked by another frontend ([#19800](https://github.com/ai-dynamo/dynamo/pull/19800)).
- **FMHA Quant Mode Support:** Added `fmha_quant_mode` to the supported Dynamo replay capability set so `aisim recommend --stack dynamo` no longer rejects it, and carried the parameter through to the performance config used by the Dynamo mocker path ([#19814](https://github.com/ai-dynamo/dynamo/pull/19814)).
- **Live Prefill Workload Learning:** Fixed the Planner to learn next-request prefill averages and aggregated ITL prefill mixes only from live forward pass metrics (FPMs), so offline profiling samples no longer bias startup TTFT and ITL estimates, and active aggregated pools hold against decode-only scale-down while the signal warms up ([#19844](https://github.com/ai-dynamo/dynamo/pull/19844)).
- **TensorRT-LLM Idle Heartbeat Relay:** Updated the TensorRT-LLM worker to relay the engine's own idle heartbeat (TensorRT-LLM 1.4.0rc5) instead of emitting all-zero forward pass metrics frames that the Planner's idle scale-down misread as idle, and added an optional `iteration_id` field to those frames ([#19852](https://github.com/ai-dynamo/dynamo/pull/19852)).
- **Aligned DP Rank Metrics:** Fixed the Planner's forward pass metrics subscriber to return the frames of a single engine iteration for attention data-parallel workers instead of mixing the latest frame of each rank across two iterations, keeping up to 16 recent frames per rank ([#19854](https://github.com/ai-dynamo/dynamo/pull/19854)).
- **GPU Release Before Scale-Up:** Made Global Planner wait for a scale-down to release GPUs before starting the scale-up that needs them ([#20973](https://github.com/ai-dynamo/dynamo/pull/20973)).
- **Threshold Planner Startup:** Allowed Threshold Planner to start without cached operation-latency data ([#20616](https://github.com/ai-dynamo/dynamo/pull/20616)).
- **Optimization Targets:** Accepted AIPerf metrics as Planner optimization targets ([#20714](https://github.com/ai-dynamo/dynamo/pull/20714)).

### Frontend & Agents

- **Responses Tool Trace Identity:** Corrected `/v1/responses` `request_end` traces to record the public tool name and namespace instead of the backend name or alias ([#18464](https://github.com/ai-dynamo/dynamo/pull/18464)), and derived Responses tool-call item IDs deterministically so traces record the client-facing `call_id` and stay joinable with tool events ([#19813](https://github.com/ai-dynamo/dynamo/pull/19813)).
- **Speculative Prefill Prompt Fidelity:** Encoded speculative prefill warmups in prompt segments like the foreground request so template control tokens stay special and request text stays ordinary ([#20408](https://github.com/ai-dynamo/dynamo/pull/20408)), and carried the request's tools, tool choice, response format, and chat-template arguments through warmup rendering ([#18185](https://github.com/ai-dynamo/dynamo/pull/18185)).
- **Beam Tool-Call Constraint Enforcement:** Fixed loss of a complete constrained tool call when the model ended the tool body at a genuine EOS such as `<|return|>` ([#17625](https://github.com/ai-dynamo/dynamo/pull/17625)), and rejected Beam requests whose tool enforcement cannot be honored, covering forced `tool_choice`, strict tools, and `parallel_tool_calls: false`, instead of silently relaxing them ([#17626](https://github.com/ai-dynamo/dynamo/pull/17626)).
- **Tool Schema Validation Limits:** Fixed the Python SGLang frontend to send tool argument schemas under the key SGLang reads and to stop after one call when `parallel_tool_calls=false`, applied the same limit in the Python vLLM frontend, and rejected conflicting top-level tool definitions and invalid named `tool_choice` selections before generation ([#18016](https://github.com/ai-dynamo/dynamo/pull/18016), [#18719](https://github.com/ai-dynamo/dynamo/pull/18719)).
- **Held Tool-Call Usage Accounting:** Stopped counting held tool-call tokens as reasoning tokens with the `glm47` parser ([#18656](https://github.com/ai-dynamo/dynamo/pull/18656)), published running usage from the Python vLLM chat processor while a tool call is buffered on `/v1/messages` and `/v1/chat/completions` ([#18760](https://github.com/ai-dynamo/dynamo/pull/18760)), and excluded a coalesced `<think>` opener from reasoning usage ([#19547](https://github.com/ai-dynamo/dynamo/pull/19547)).
- **GLM Reasoning State Alignment:** Streamed confirmed GLM JSON immediately when a worker applies grammar from the first token ([#18061](https://github.com/ai-dynamo/dynamo/pull/18061)), and extended the behavior to the Python vLLM and SGLang chat processors so GLM reasoning follows the rendered prompt rather than the `enable_thinking` or `thinking` flags ([#18491](https://github.com/ai-dynamo/dynamo/pull/18491)).
- **OpenAI Stop Sequence Handling:** Accepted an empty `stop` array on `/v1/chat/completions` and `/v1/completions` instead of returning HTTP 400 ([#18204](https://github.com/ai-dynamo/dynamo/pull/18204)), forwarded an all-integer `stop` list as `stop_token_ids` in the vLLM chat processor ([#18894](https://github.com/ai-dynamo/dynamo/pull/18894)), and retained both integer `stop` and top-level `stop_token_ids` in the Rust paths ([#19902](https://github.com/ai-dynamo/dynamo/pull/19902)).
- **Streaming Tool Call Assembly:** Fixed the opt-in `tool_call_dispatch` SSE extension to assemble argument fragments per request, choice, and tool-call index instead of treating a fragment with an ID and name as a complete call, so harnesses no longer receive truncated arguments and malformed calls are suppressed before dispatch ([#13986](https://github.com/ai-dynamo/dynamo/pull/13986)).
- **Frontend Chat Template Defaults:** Applied `--default-chat-template-kwargs` on the frontend across all backends, merging defaults into chat, Responses, and Anthropic requests before thinking controls are read while per-key request values still win, and made `python -m dynamo.sglang` and `python -m dynamo.vllm` reject the flag and point to the frontend ([#16570](https://github.com/ai-dynamo/dynamo/pull/16570)).
- **SGLang Debug-Perf Instrumentation Restored:** Restored the missing `perf_instrumentation` module so `--dyn-debug-perf` no longer fails every SGLang chat request, and corrected the flag's help text to note it applies only to the SGLang chat processor ([#16632](https://github.com/ai-dynamo/dynamo/pull/16632)).
- **Tool-Call Delimiter Token Gating:** Gated SGLang tool-call parsing on single-token `bot_token` and `eot_token` ids so delimiters spelled in untrusted text are not parsed as tool calls, and added the opt-in `--isolate-tool-call-markers` flag (`DYN_ISOLATE_TOOL_CALL_MARKERS`, default off) to strip delimiter tokens from message content ([#17467](https://github.com/ai-dynamo/dynamo/pull/17467)).
- **Uncompilable Tool Regex Handling:** Fixed automatic tool guidance so JSON schema `pattern` constraints XGrammar cannot compile, such as lookahead and backreferences, are left out of the grammar instead of causing the backend to reject the whole request, while explicit `strict: true` tools are unchanged ([#17513](https://github.com/ai-dynamo/dynamo/pull/17513)).
- **Client Tool-Call ID Tracing:** Fixed `/v1/messages` request tracing to record the `toolu_` tool-call IDs clients actually receive instead of backend `call-...` IDs, so harness-reported tool events match traced calls rather than appearing twice in Perfetto traces ([#17800](https://github.com/ai-dynamo/dynamo/pull/17800)).
- **SGLang Token Budget Validation:** Added enforcement of the worker-published token budget for text-only requests in the SGLang chat processor, so over-budget prompts are rejected at the frontend instead of reaching a worker, with backend handling kept when budget metadata is unavailable or media prevents an exact count ([#17918](https://github.com/ai-dynamo/dynamo/pull/17918)).
- **Cache Salt Preservation Fix:** Fixed the vLLM chat processor dropping the public cache salt when reconstructing requests, so preprocessing, Router routing, and worker prompt construction share the same cache namespace, resolving a nonempty `nvext.cache_salt` before the legacy top-level field ([#17933](https://github.com/ai-dynamo/dynamo/pull/17933)).
- **Inkling Native Formatter Selection:** Fixed native formatter selection in the prompt preprocessor so Inkling models use the existing InklingFormatter instead of falling back to the Jinja template, which emits the compact tool JSON format ([#17957](https://github.com/ai-dynamo/dynamo/pull/17957)).
- **SGLang Error Stream Termination:** Fixed the SGLang chat processor so a backend error reported as a finish reason ends the `/v1/chat/completions` stream with a single error frame carrying the backend message, instead of crashing on structured error values or emitting an invalid `finish_reason: "error"` chunk ([#18000](https://github.com/ai-dynamo/dynamo/pull/18000)).
- **MiniMax M3 Keep-Alive Fallback:** Fixed the SSE keep-alive check so MiniMax M3 streams using `force_nonempty_content` receive the 15-second fallback comment frames even when thinking is disabled, preventing idle timeouts across chat completions, Responses, and Anthropic Messages ([#18015](https://github.com/ai-dynamo/dynamo/pull/18015)).
- **Context-Length Rejection Error Messages:** Replaced the generic `Invalid request` text on context-length rejections with protocol-specific messages stating the model's maximum context length and the token count that exceeded it, across OpenAI, Anthropic, and native Generate endpoints including streaming, so clients can tell overflow from malformed input ([#18133](https://github.com/ai-dynamo/dynamo/pull/18133)).
- **Control-Token Spellings as Text:** Changed the Rust preprocessor to render control-token spellings in request text, such as `<|im_end|>`, as ordinary text under every Jinja chat template so user input cannot inject turn boundaries, with `DYN_REQUEST_CONTROL_TOKENS_AS_TEXT=0` to disable and prompts containing a NUL byte now rejected with HTTP 400 ([#18159](https://github.com/ai-dynamo/dynamo/pull/18159)).
- **HTTP Response Framing Preservation:** Fixed frontend inflight request tracking to wrap the original response body and forward framing instead of converting it to a data stream, so oversized audio uploads returning HTTP 413 can be read as complete JSON error bodies rather than failing with a hyper connection error ([#18177](https://github.com/ai-dynamo/dynamo/pull/18177)).
- **Duplicate Reasoning Field Handling:** Fixed an HTTP 400 `duplicate field 'reasoning_content'` error when an assistant message carried both `reasoning` and `reasoning_content`, accepting such requests by keeping `reasoning_content` while other duplicate fields are still rejected ([#18213](https://github.com/ai-dynamo/dynamo/pull/18213)).
- **Hunyuan Reasoning Effort Defaults:** Enabled the Hunyuan SGLang reasoning parser by default, including when the template-derived default is false, and honored `reasoning_effort: none` or `no_think` to disable it, with request-level settings taking precedence over chat-template settings ([#18234](https://github.com/ai-dynamo/dynamo/pull/18234)).
- **Split Tool-Call Opener Handling:** Fixed the vLLM Python chat processor so a tool-call opener split across chunks right after reasoning no longer leaks raw tool markup into content, completed openers produce a structured tool call with a `tool_calls` finish reason, and disproven prefixes are emitted as literal text ([#18302](https://github.com/ai-dynamo/dynamo/pull/18302)).
- **Client Max Tokens Preservation:** Fixed `/v1/chat/completions` replacing a client's `max_tokens` with the request template's limit, so the client-sent limit is honored while the template still applies when neither `max_tokens` nor `max_completion_tokens` is set ([#18396](https://github.com/ai-dynamo/dynamo/pull/18396)).
- **Multi-Choice Stop Signal Fix:** Fixed the Rust frontend to signal the worker to stop once every requested completion has finished and at least one stopped at the frontend, and stopped finishes for out-of-range choice indices from ending the stream and cutting off a running choice ([#18481](https://github.com/ai-dynamo/dynamo/pull/18481)).
- **Response Format After Reasoning:** Fixed `response_format` handling in the Python frontend so a `json_object` or `json_schema` constraint starts after the reasoning block when the vLLM engine has no reasoning parser, where previously the JSON was forced into reasoning and `content` came back null ([#18513](https://github.com/ai-dynamo/dynamo/pull/18513)).
- **Worker Capacity Status Passthrough:** Fixed the vLLM and SGLang chat processors to re-raise classified worker rejections, so a request to a worker at capacity returns HTTP 529 instead of HTTP 500 and statuses such as 404, 413, 429, and 503 reach the client unchanged ([#18864](https://github.com/ai-dynamo/dynamo/pull/18864)).
- **Greedy Sampling Flag Enforcement:** Fixed `nvext.greed_sampling` to set `temperature` to 0 instead of clearing sampling fields, which previously let the engine fall back to `generation_config.json` and sample non-deterministically, and made validation for `n` treat it as `temperature: 0` ([#18932](https://github.com/ai-dynamo/dynamo/pull/18932)).
- **Structural Tag Backend Validation:** Added vLLM structured-output backend checks so incompatible structural tag requests return HTTP 400 naming the incompatible backend before worker dispatch, instead of failing later with an invalid grammar specification error, while native JSON guidance and Guidance fallbacks are preserved ([#19212](https://github.com/ai-dynamo/dynamo/pull/19212)).
- **Stop Token Usage Count:** Fixed `usage.completion_tokens` for requests served through the LPX sidecar that finish on a hidden stop token, which previously reported one token fewer than generated, by sending the matched stop token ID once with pre-decoded empty text ([#19432](https://github.com/ai-dynamo/dynamo/pull/19432)).
- **Python Handler Entry Exception Preservation:** Preserved typed worker exceptions such as `InvalidArgument` and `WorkerOverloaded` raised before a Python handler returns its async generator instead of returning HTTP 503 ([#20580](https://github.com/ai-dynamo/dynamo/pull/20580)).
- **Triton FP16 and BF16 Tensor Outputs:** Fixed KServe gRPC tensor folding in the Triton worker so FP16 and BF16 model outputs return cleanly and worker errors are counted accurately ([#20138](https://github.com/ai-dynamo/dynamo/pull/20138)).
- **MiniMax M3 Thinking Markers:** Corrected thinking markers in JSON-constrained output ([#21027](https://github.com/ai-dynamo/dynamo/pull/21027)).

### Multimodal & Diffusion

- **vLLM-Omni Realtime Duplex Sessions:** Migrated the realtime Omni worker to serve each committed Qwen3-Omni turn through a vLLM-Omni duplex session, running turns in order and releasing the connection slot after teardown, and skipped audio-less Qwen3-TTS chunks in the speech formatter instead of ending the stream early ([#20116](https://github.com/ai-dynamo/dynamo/pull/20116), [#19273](https://github.com/ai-dynamo/dynamo/pull/19273)).
- **Invalid Audio Errors:** Kept invalid-audio errors as client errors in multimodal batch loading ([#17937](https://github.com/ai-dynamo/dynamo/pull/17937)).
- **Unrecognized Video Input:** Reported unrecognized multimodal video input as HTTP 415 ([#18343](https://github.com/ai-dynamo/dynamo/pull/18343)).
- **Undecodable Media Modalities:** Returned HTTP 400 for media modalities the frontend cannot decode ([#18465](https://github.com/ai-dynamo/dynamo/pull/18465)).
- **SGLang Multimodal Validation Errors:** Surfaced multimodal validation errors from SGLang as HTTP 400 ([#18515](https://github.com/ai-dynamo/dynamo/pull/18515)).
- **Corrupt Image and Omni Request Errors:** Returned HTTP 400 for corrupt images and vLLM-Omni request errors ([#18762](https://github.com/ai-dynamo/dynamo/pull/18762)).
- **Image Pixel Limit Errors:** Preserved image pixel limit errors in multimodal requests ([#18923](https://github.com/ai-dynamo/dynamo/pull/18923)).
- **Streaming Image Errors:** Made streaming image errors actionable in the frontend ([#18953](https://github.com/ai-dynamo/dynamo/pull/18953)).
- **Invalid Audio URL Error Status:** Returned HTTP 400 instead of HTTP 500 when an `audio_url` carries non-audio bytes or empty content on vLLM speech recognition workers ([#20565](https://github.com/ai-dynamo/dynamo/pull/20565)).
- **Qwen Audio Inputs:** Corrected Qwen2-Audio chat placeholders and passed the reference code length for Qwen3-TTS Base voice cloning ([#20893](https://github.com/ai-dynamo/dynamo/pull/20893), [#21034](https://github.com/ai-dynamo/dynamo/pull/21034)).

### Performance Modeling & Replay

- **Synthetic Session Prompt Accumulation:** Fixed offline replay of `synthetic-session` sources so later turns carry the session's earlier prompts and outputs, matching AISimulate's engine stack. Previously each turn replayed as an independent short prompt, so sessions showed no prefix reuse and `recommend` undersized deployments ([#18278](https://github.com/ai-dynamo/dynamo/pull/18278)).
- **Offline Model Cache:** Reported missing offline AISim model data at startup ([#21085](https://github.com/ai-dynamo/dynamo/pull/21085)).

### Fault Tolerance & Observability

- **Prometheus Metrics Gather Hardening:** Changed metrics gather to skip a single metric family whose HELP or TYPE conflicts with another of the same name, keeping the rest of `/metrics` and OTLP working and logging once per family ([#18956](https://github.com/ai-dynamo/dynamo/pull/18956)), and cut label-injected scrapes from two full engine registry collections to one ([#18786](https://github.com/ai-dynamo/dynamo/pull/18786)).
- **Canary Ignores Cancelled Requests:** Stopped stopped or killed requests from resetting the health-check canary idle timer, so a worker with a frozen engine no longer reports healthy while clients keep timing out ([#20102](https://github.com/ai-dynamo/dynamo/pull/20102)).
- **SGLang TP Non-Leader Readiness:** Restored Dynamo HTTP and system-health readiness reporting for SGLang tensor-parallel non-leader nodes (`node_rank >= 1`) after the scheduler-ready barrier, keeping them resident for local metrics and clearing health on cleanup or error ([#12556](https://github.com/ai-dynamo/dynamo/pull/12556)).
- **Bounded Shutdown Connection Draining:** Fixed HTTP and WebSocket draining at frontend shutdown so in-flight responses are no longer interrupted, backend connections stay alive while draining, and `/v1/realtime` upgrades receive a 1012 Service Restart close at the deadline ([#17064](https://github.com/ai-dynamo/dynamo/pull/17064)).
- **DCGM Dashboard Legend Hostnames:** Fixed the four DCGM panels in the disaggregated Grafana dashboard to normalize the GPU host label and show it once per legend, so GPUs on different nodes stay distinguishable whether the exporter sends `hostname`, `Hostname`, or both ([#17558](https://github.com/ai-dynamo/dynamo/pull/17558)).
- **Request-Scoped Pre-Stream Rejections:** Fixed pre-stream worker rejections classed as invalid request or unsupported operation to return directly instead of as connection failures, and mapped gRPC `Unimplemented` to `NotImplemented`, so healthy workers are no longer quarantined. Frontend and worker/sidecar images must be upgraded together ([#18907](https://github.com/ai-dynamo/dynamo/pull/18907)).
- **Unknown Traceparent Trace-Flags Masking:** Fixed trace context extraction so requests with a `traceparent` carrying trace-flags above `02`, such as the W3C Level 2 random-trace-id flag, continue the caller's trace instead of starting a new one, across HTTP, gRPC, NATS, and TCP ingress ([#19110](https://github.com/ai-dynamo/dynamo/pull/19110)).
- **GMS V1 Symmetric-Memory Isolation:** Kept PyTorch symmetric-memory peer address tables out of GPU Memory Service V1 pools so peer weight transfers do not copy process-local addresses ([#20448](https://github.com/ai-dynamo/dynamo/pull/20448)).
- **Serving Worker Shutdown:** Delivered SIGTERM to serving processes and stopped standalone workers on SIGTERM or SIGINT ([#20880](https://github.com/ai-dynamo/dynamo/pull/20880), [#21065](https://github.com/ai-dynamo/dynamo/pull/21065)).

### Kubernetes Deployment

- **Restart Revision Progress Checks:** Fixed Operator restart tracking so a component counts as restarted only when its rendered workload carries the requested restart ID in the `nvidia.com/restartAt` annotation, preventing a DynamoGraphDeployment restart from reporting `Completed` while components still run the previous revision ([#18188](https://github.com/ai-dynamo/dynamo/pull/18188)).
- **Dotted Deployment Name Truncation:** Fixed PodCliqueSet name generation in the Operator so trailing dots are removed from truncated DynamoGraphDeployment names before the hash suffix is appended. Long dotted names previously produced invalid DNS-1123 subdomains that Kubernetes rejected, leaving the deployment never started ([#18367](https://github.com/ai-dynamo/dynamo/pull/18367)).
- **Operator Upgrade Rollout Prevention:** Fixed operator-only upgrades from 1.6.0 to 1.7.0 rolling unchanged DynamoGraphDeployments by gating the frontend sidecar probe default merge to deployments created by 1.6.x and reverting `vllm-rs` detection in backend framework inference, so existing Pods are no longer restarted ([#18589](https://github.com/ai-dynamo/dynamo/pull/18589)).
- **Removed Ineffective No-Clear Option:** Removed the `--no-clear` flag from `gms-storage-client load` and the `clear_existing` keyword from `GMSStorageClient.load_to_gms`, since restores always connected to the GPU Memory Service in read-write mode and the server cleared any committed layout regardless. Scripts passing `--no-clear` now fail with an unrecognized-argument error ([#18856](https://github.com/ai-dynamo/dynamo/pull/18856)).
- **Compilation Cache MountPath Validation:** Rejected `compilationCache` specs that omit `mountPath` on engines without a default mount path, such as SGLang and TensorRT-LLM workers, so admission returns a field-path error instead of the operator retrying reconcile without progress. Added a warning for an explicit `mountPath` without cache environment and corrected API docs that claimed backend-wide support ([#19465](https://github.com/ai-dynamo/dynamo/pull/19465)).
- **Generated Planner Hugging Face Secret:** Wired the optional Hugging Face token secret into Profiler-generated Planner pods so deployments with blocked external Hub access do not exit at startup ([#20435](https://github.com/ai-dynamo/dynamo/pull/20435), [#20667](https://github.com/ai-dynamo/dynamo/pull/20667)).
- **SGLang 1.0 Profiler Flag Translation:** Translated the removed `--enable-dp-attention` flag when generating SGLang 1.0 disaggregated deployments from `DynamoGraphDeploymentRequest` ([#20285](https://github.com/ai-dynamo/dynamo/pull/20285)).
- **Schema Validation:** Deferred AISim runtime imports so operator schema validation does not require the simulation runtime ([#21019](https://github.com/ai-dynamo/dynamo/pull/21019)).
- **Component Scale-Down:** Allowed a DCD to scale down its existing workload even if the new specification cannot render ([#20869](https://github.com/ai-dynamo/dynamo/pull/20869)).

### SGLang

- **Language-Only Engine Startup Rejection:** Made the SGLang Sidecar refuse a language-only engine at startup instead of silently skipping the encoder, since the SGLang Rust server ignores `--language-only` through v1.0.0 and runs its own multimodal pipeline ([#20092](https://github.com/ai-dynamo/dynamo/pull/20092)).
- **SGLang Input Logprobs Join:** Fixed the SGLang non-streaming `/generate` join to keep a `prompt` field's earlier value when a later chunk's value is empty or absent, preserving the input logprobs SGLang's Rust server sends only on the first chunk ([#17370](https://github.com/ai-dynamo/dynamo/pull/17370)).
- **SGLang Multimodal Import Compatibility:** Fixed the `MultimodalProcessorOutput` import to use `sglang.srt.managers.req_types` with a fallback to `schedule_batch`, so SGLang workers no longer fail to start with an `ImportError` on recent SGLang builds, including for text-only models ([#18293](https://github.com/ai-dynamo/dynamo/pull/18293)).
- **Disaggregated Decode Prompt Release:** Fixed the SGLang decode handler to pop `token_ids` and clear `input_param` once the engine takes the request, so long prompts no longer stay alive in young garbage collection generations, reducing mid-stream token gaps in native Generate and multimodal disaggregated decode ([#18895](https://github.com/ai-dynamo/dynamo/pull/18895)).
- **SGLang DP Rank Compatibility:** Fixed a `TypeError` in SGLang generation requests by selecting the data-parallel rank keyword from the engine signature, preferring `routed_dp_rank` and falling back to `data_parallel_rank`, so newer and legacy engine builds both receive the Router's selected rank ([#18929](https://github.com/ai-dynamo/dynamo/pull/18929)).
- **prims_ts DSA Decode Parallelism:** Fixed the SGLang DSA decode context parallel gate to accept the `prims_ts` kernel on Kimi-K3.1's sharded index-K path, so workers using `--dsa-prefill-backend prims_ts --dsa-decode-backend prims_ts` with `--dcp-size` greater than 1 no longer fail argument parsing ([#19001](https://github.com/ai-dynamo/dynamo/pull/19001)).
- **SGLang Request Length Limit:** Fixed SGLang worker registration failing with `'TokenizerManager' object has no attribute 'context_len'` on recent SGLang builds by reading the new `max_req_len` attribute and falling back to `context_len` for older releases, including 0.5.23 ([#19712](https://github.com/ai-dynamo/dynamo/pull/19712)).
- **Forward Pass Metrics Diagnostic:** Improved the SGLang worker startup error for forward pass metrics to name the `DYN_FORWARDPASS_METRIC_PORT` environment variable when the Operator sets it and to state the worker counts required for single gateway operation, clarifying conflicts that appeared even without `--enable-forward-pass-metrics` ([#19963](https://github.com/ai-dynamo/dynamo/pull/19963)).
- **Metrics Socket Startup:** Fixed a forward-pass metrics socket race with attention context parallelism ([#21062](https://github.com/ai-dynamo/dynamo/pull/21062)).
- **File Discovery Shutdown:** Made removal of an already absent discovery key succeed during SGLang shutdown ([#21048](https://github.com/ai-dynamo/dynamo/pull/21048)).

### TensorRT-LLM

- **Multimodal Request Handling Fixes:** Reported the real prompt token count for multimodal requests using TensorRT-LLM's expanded `prompt_token_ids`, which also bounds reported cached tokens ([#17242](https://github.com/ai-dynamo/dynamo/pull/17242)), and set `detokenize = False` for every worker, saving about 2.5 ms of event-loop time on a 96-token image request ([#18828](https://github.com/ai-dynamo/dynamo/pull/18828)).
- **Snapshot Worker Iteration Stats Fix:** Disabled TensorRT-LLM iteration stats, per-request metrics and forward-pass metrics on snapshot-enabled workers, so the idle iteration-stats heartbeat no longer calls CUDA while a worker waits for its checkpoint and restored workers became ready again ([#20097](https://github.com/ai-dynamo/dynamo/pull/20097)).
- **TensorRT-LLM Metrics Reporting Fixes:** Fixed `trtllm_num_requests_waiting` and speculative-decoding counters reporting 0 or double counts under attention data parallelism ([#17911](https://github.com/ai-dynamo/dynamo/pull/17911)), and made prompts longer than the context window return a 400 with `context_length` details instead of a 500 on the TensorRT-LLM sidecar ([#18868](https://github.com/ai-dynamo/dynamo/pull/18868)).
- **LLaVA Cache Transceiver Removal:** Removed the `cache_transceiver_config` key from the LLaVA v1.6 Mistral 7B TensorRT-LLM aggregated engine config, so the worker no longer reserves a transfer buffer for KV cache it never transfers ([#17943](https://github.com/ai-dynamo/dynamo/pull/17943)).
- **Disaggregated Decode Token Cap:** Fixed TensorRT-LLM disaggregated serving returning an extra token when `max_tokens` was reached, so the decode worker now caps tokens, logprobs and usage at the requested budget and sets the finish reason to `length` on overshoot ([#18568](https://github.com/ai-dynamo/dynamo/pull/18568)).
- **GPT-OSS Hugging Face Config Loading:** Fixed `GptOssConfig` loading in the TensorRT-LLM runtime image so `openai/gpt-oss-20b` initializes without an attribute error on `rope_scaling_factor` ([#20286](https://github.com/ai-dynamo/dynamo/pull/20286)).
- **GPU Memory Service Startup:** Restored worker startup with GPU Memory Service on TensorRT-LLM 1.4.0rc5 ([#20862](https://github.com/ai-dynamo/dynamo/pull/20862)).
- **Request Validation:** Returned HTTP 400 for pre-submit validation errors rather than a server error ([#20900](https://github.com/ai-dynamo/dynamo/pull/20900)).

### vLLM

- **vLLM Request Error Surfacing:** Converted vLLM worker client-input validation errors to typed `InvalidArgument` so their messages reach clients instead of a generic "Invalid request" body, covering prompt_embeds decode failures, vLLM 400 request errors, rejected multimodal input (now 400 instead of 500), and structured-output rejections ([#16164](https://github.com/ai-dynamo/dynamo/pull/16164), [#16474](https://github.com/ai-dynamo/dynamo/pull/16474), [#18209](https://github.com/ai-dynamo/dynamo/pull/18209), [#18990](https://github.com/ai-dynamo/dynamo/pull/18990), [#18997](https://github.com/ai-dynamo/dynamo/pull/18997), [#18707](https://github.com/ai-dynamo/dynamo/pull/18707)).
- **Real KV Self-Benchmark Warmup:** Removed the expert-parallelism gate so pure-TP MoE decode self-benchmarks prepare real attention KV when warm-up is enabled, and seeded real prefix KV by default for hybrid KV-cache layouts, fixing a worker crash-loop at startup ([#16698](https://github.com/ai-dynamo/dynamo/pull/16698), [#18135](https://github.com/ai-dynamo/dynamo/pull/18135)).
- **Omni Stage Output Handling:** Fixed Omni chat completions returning no text by reading choices from the flattened vLLM-Omni stage output, and reran SamplingParams post-init after stage overrides so greedy requests no longer inherit stage YAML min_p defaults in speculative decoding ([#18369](https://github.com/ai-dynamo/dynamo/pull/18369), [#18256](https://github.com/ai-dynamo/dynamo/pull/18256)).
- **Repetition Finish Reason Mapping:** Mapped vLLM's `repetition` finish reason to `stop` so `/inference/v1/generate` requests using `repetition_detection` returned HTTP 200 with generated tokens instead of HTTP 500 ([#19840](https://github.com/ai-dynamo/dynamo/pull/19840)).
- **vLLM Sidecar Token Reporting Fixes:** Published the sidecar token budget from the discovered `max_model_len` so over-limit prompts return the same 400 as the in-process backend, and passed gRPC `candidate_tokens` through unchanged so `top_logprobs: N` returns exactly N entries ([#18631](https://github.com/ai-dynamo/dynamo/pull/18631), [#18967](https://github.com/ai-dynamo/dynamo/pull/18967)).
- **Immediate Disaggregated Decode Abort:** Fixed vLLM disaggregated decode so a client cancel or disconnect before the first token aborts immediately, releasing the decode slot, admission permit and prefill KV instead of holding them until the first token or NIXL lease expiry ([#17871](https://github.com/ai-dynamo/dynamo/pull/17871)).
- **Native SamplingParams Schema Preservation:** Removed the global Pydantic schema override in the vLLM multimodal protocol, fixing render endpoint serialization failures, and made `/inference/v1/generate` accept JSON string token IDs in `logit_bias` instead of returning HTTP 400 ([#18413](https://github.com/ai-dynamo/dynamo/pull/18413)).
- **Conflicting Tokenizer Flag Rejection:** Fixed the vLLM worker to fail at startup when `--custom-jinja-template` is combined with `--use-vllm-tokenizer` instead of silently ignoring the template, with an error naming the two supported ways to apply a custom template ([#18668](https://github.com/ai-dynamo/dynamo/pull/18668)).
- **vLLM KV-Spec Refactor Compatibility:** Fixed vLLM worker startup failures on recent nightlies that removed `FullAttentionSpec` and `SlidingWindowSpec`, adding a `kv_groups` helper that resolves KV cache group specs across both the old spec-based and new manager-based APIs ([#18840](https://github.com/ai-dynamo/dynamo/pull/18840)).
- **vLLM Generate Usage Reporting:** Fixed `/inference/v1/generate` to return the worker's `completion_usage` as `usage` instead of dropping it, and `usage: null` when no counts exist, so clients that require usage such as the verifiers train client no longer fail ([#19778](https://github.com/ai-dynamo/dynamo/pull/19778)).
- **Text-Mode Chat Model Name:** Fixed vLLM text-mode chat completions returning `"model": "unknown"` with `--use-vllm-tokenizer`, so responses now carry the request's model name, or the served model name when omitted, matching token-mode behavior ([#19886](https://github.com/ai-dynamo/dynamo/pull/19886)).
- **Mixed Transferred and Raw Media Handling:** Fixed HTTP 500 errors in the vLLM multimodal worker when an image sent over shared-memory transfer is later reused in a combined image-and-video request ([#20436](https://github.com/ai-dynamo/dynamo/pull/20436)).
- **Realtime Text Responses:** Returned text rendered after commit with the answer and stopped handoff from waiting for an obsolete prefill render ([#20868](https://github.com/ai-dynamo/dynamo/pull/20868), [#21020](https://github.com/ai-dynamo/dynamo/pull/21020)).
- **NIXL Metrics:** Kept Prometheus telemetry on every tensor-parallel rank ([#21049](https://github.com/ai-dynamo/dynamo/pull/21049)).
- **Shutdown Exit Status:** Preserved exit code zero when a health probe reached an engine already stopping ([#20875](https://github.com/ai-dynamo/dynamo/pull/20875)).

### General

- **Nagle Disabled on Accepted Sockets:** Set `TCP_NODELAY` on connections accepted by the worker's TCP request-plane server, where Nagle could delay the per-request ACK frame and add up to about 40 ms to TTFT ([#18378](https://github.com/ai-dynamo/dynamo/pull/18378)), and on the PoolRelay WAN gRPC server's accepted connections ([#17932](https://github.com/ai-dynamo/dynamo/pull/17932)).
- **Path-Independent Model Card Checksums:** Removed `source_path` from the Model Deployment Card (MDC) checksum so workers loading the same model from different local paths produce identical checksums and join the same discovery cohort ([#14610](https://github.com/ai-dynamo/dynamo/pull/14610)).
- **TCP Stream EOF Cancellation:** Fixed request cancellation when a peer closes a TCP response stream while the producer is idle, so the reader now detects the unexpected EOF, records the cancellation, and stops the context instead of leaving the request active ([#18179](https://github.com/ai-dynamo/dynamo/pull/18179)).
- **Mocker Sequential Disagg Decode:** Fixed `dynamo.mocker` decode workers to admit requests carrying a prefill result through `submit_decode`, reserving the transferred prompt KV so mocked prefill/decode TTFT no longer grows with prompt length, and `cached_tokens` now reports 0 for these requests ([#18384](https://github.com/ai-dynamo/dynamo/pull/18384)).
- **Triton Pooling Input Validation:** Added a startup check in the Python Triton classify and embeddings workers that rejects models declaring required inputs beyond the selected `STRING` input, surfacing a message naming the offending inputs instead of failing every request ([#19639](https://github.com/ai-dynamo/dynamo/pull/19639)).
- **Response Plane Default Version:** Corrected the startup warning and deprecation entry to state that the default response plane changes from `tcp` to `velo` in v2.0.0 rather than v1.10 ([#20373](https://github.com/ai-dynamo/dynamo/pull/20373)).

### Container Images

- **AISim Runtime Dependencies:** Installed missing runtime dependencies, including `ijson` for the TensorRT-LLM AISim CLI and packages needed for offline vLLM runs ([#21100](https://github.com/ai-dynamo/dynamo/pull/21100), [#20951](https://github.com/ai-dynamo/dynamo/pull/20951)).
- **Runtime Packages:** Refreshed glibc and dbus in runtime and sidecar images, removed unused SGLang packages, and excluded soundfile from the Planner and frontend images ([#20793](https://github.com/ai-dynamo/dynamo/pull/20793), [#21078](https://github.com/ai-dynamo/dynamo/pull/21078), [#20510](https://github.com/ai-dynamo/dynamo/pull/20510)).
- **Image Placeholder Resolution:** Logged the source of the image-placeholder token ID and installed the pinned LMCache package ([#20864](https://github.com/ai-dynamo/dynamo/pull/20864)).
- **Operator Dependencies:** Updated the Go networking and compression modules to v0.64.0 and v1.20.2, respectively ([#20794](https://github.com/ai-dynamo/dynamo/pull/20794)).

## Documentation

### New Content

- **Planner and Deployment Guides:** Reorganized the Planner docs around the capacity and latency problem, a bounded first Kubernetes deployment, and task-based groups, and removed the outdated zh-CN Planner pages. Corrected `load_scaling_down_sensitivity: 0` guidance to point to endpoint floors. Added an `aisim recommend --output dgd` guide and DGD output reference ([#19893](https://github.com/ai-dynamo/dynamo/pull/19893), [#19992](https://github.com/ai-dynamo/dynamo/pull/19992), [#17751](https://github.com/ai-dynamo/dynamo/pull/17751), [#19467](https://github.com/ai-dynamo/dynamo/pull/19467)).
- **Sidecar and Backend Guides:** Removed the experimental label from the Sidecar Backends pages for SGLang, TensorRT-LLM, and vLLM, added a "Migrate to Sidecar Backends" page and protocol version matrix, and trimmed multinode sections. Documented the SGLang multimodal fallback limitation, GPT-OSS parallel tool calls, `/generate` format plugins, Triton runtime updates, and verl version scoping ([#19850](https://github.com/ai-dynamo/dynamo/pull/19850), [#19582](https://github.com/ai-dynamo/dynamo/pull/19582), [#20287](https://github.com/ai-dynamo/dynamo/pull/20287), [#19567](https://github.com/ai-dynamo/dynamo/pull/19567), [#19479](https://github.com/ai-dynamo/dynamo/pull/19479), [#17908](https://github.com/ai-dynamo/dynamo/pull/17908), [#18644](https://github.com/ai-dynamo/dynamo/pull/18644)).
- **Use Cases and Agents:** Restructured Use Cases by workload and modality and rewrote the Agents guides as task-based guides. Added a top-level Decision Model section with an SGLang execution guide, and expanded GPU Sharing into a six-page guide covering MPS, MIG, and HAMi ([#16607](https://github.com/ai-dynamo/dynamo/pull/16607), [#18870](https://github.com/ai-dynamo/dynamo/pull/18870), [#18686](https://github.com/ai-dynamo/dynamo/pull/18686)).
- **Metrics and Observability Reference:** Added metrics authoring and review guidelines in `.ai/`, an NVTX Profiling page covering `DYN_NVTX`, and a single-replica Nsight Operator profiling section. Unified the Metrics Catalog into one table format and corrected the `DYN_SYSTEM_USE_ENDPOINT_HEALTH_STATUS` health documentation ([#17516](https://github.com/ai-dynamo/dynamo/pull/17516), [#17517](https://github.com/ai-dynamo/dynamo/pull/17517), [#18282](https://github.com/ai-dynamo/dynamo/pull/18282), [#17869](https://github.com/ai-dynamo/dynamo/pull/17869), [#17922](https://github.com/ai-dynamo/dynamo/pull/17922), [#17936](https://github.com/ai-dynamo/dynamo/pull/17936)).
- **Tutorials and Examples:** Added a runnable Harbor and Pi SWE-bench Verified tutorial for Agent Substrate sandboxes and reworked the first chat request in the Quickstarts. Projected Local Quickstart commands from selector data and expanded the batch gateway README on concurrency tuning ([#17730](https://github.com/ai-dynamo/dynamo/pull/17730), [#19584](https://github.com/ai-dynamo/dynamo/pull/19584), [#19591](https://github.com/ai-dynamo/dynamo/pull/19591), [#18210](https://github.com/ai-dynamo/dynamo/pull/18210)).
- **Sidecar, Operator, and SGLang 1.8.0 Docs:** Removed remaining experimental labels from Sidecar backend and architecture guides, clarified temporary GPU headroom during graceful worker replacement, and updated SGLang KVCR adapter requirements for 1.8.0 ([#20325](https://github.com/ai-dynamo/dynamo/pull/20325), [#20542](https://github.com/ai-dynamo/dynamo/pull/20542), [#20579](https://github.com/ai-dynamo/dynamo/pull/20579), [#20632](https://github.com/ai-dynamo/dynamo/pull/20632)).
- **Sidecar Migration:** Documented shared model mounts, engine metrics, and the vLLM reasoning-parser settings for sidecar deployments ([#20974](https://github.com/ai-dynamo/dynamo/pull/20974), [#21021](https://github.com/ai-dynamo/dynamo/pull/21021)).
- **Offline Profiling:** Documented how to seed the AISim model-config cache before profiling offline ([#20984](https://github.com/ai-dynamo/dynamo/pull/20984)).
- **Batch and Speech Examples:** Added a Nemotron Parse 3.5 batch profile, explained dispatch concurrency and readiness, and clarified the transcription endpoint and bundled SciPy dependency ([#20983](https://github.com/ai-dynamo/dynamo/pull/20983), [#20982](https://github.com/ai-dynamo/dynamo/pull/20982), [#20901](https://github.com/ai-dynamo/dynamo/pull/20901)).
- **Router Imports:** Listed the v1.7 Rust import paths removed in v1.8 ([#20876](https://github.com/ai-dynamo/dynamo/pull/20876)).

## Version Upgrades

### Major Dependencies

- **SGLang:** Upgraded from v0.5.23 to **v1.0.0** ([#19471](https://github.com/ai-dynamo/dynamo/pull/19471), [#20154](https://github.com/ai-dynamo/dynamo/pull/20154)).
- **TensorRT-LLM:** Upgraded from v1.4.0rc2 to **v1.4.0rc5** ([#19875](https://github.com/ai-dynamo/dynamo/pull/19875)).
- **vLLM:** Upgraded from v0.33.0 to **v0.35.0** in the CUDA image (Python 3.14, CUDA 13.2) ([#20612](https://github.com/ai-dynamo/dynamo/pull/20612)).
- **vLLM-Omni:** Upgraded from v0.33.0rc1 to **`1f5a4c31fbbc`** on CUDA ([#20612](https://github.com/ai-dynamo/dynamo/pull/20612)).

### Other Dependencies

- **NIXL:** Updated from v1.5.0 to **v1.5.2** for the frontend and vLLM, matching SGLang and TensorRT-LLM ([#20221](https://github.com/ai-dynamo/dynamo/pull/20221)).
- **ModelExpress:** Updated from v0.8.0 to **v0.9.0** ([#20712](https://github.com/ai-dynamo/dynamo/pull/20712)).
- **AISimulate:** Updated from v0.14.0 to **v0.15.0** (`aisim==0.15.0`, `aisim-core==0.15.0`) ([#21148](https://github.com/ai-dynamo/dynamo/pull/21148)).
- **AIPerf:** Updated from v0.13.0 to **v0.14.0** for Dynamo benchmarks ([#20125](https://github.com/ai-dynamo/dynamo/pull/20125)).
- **Grove:** Updated from v0.2.0-beta1 to **v0.2.1-beta1** ([#20362](https://github.com/ai-dynamo/dynamo/pull/20362)).
- **KAI Scheduler:** Updated from 0.17.0 to **0.19.1** ([#20362](https://github.com/ai-dynamo/dynamo/pull/20362)).
- **PyNvVideoCodec:** Updated from v2.2.4 to **v3.0.0** ([#20792](https://github.com/ai-dynamo/dynamo/pull/20792)).

vLLM CPU and XPU images use v0.34.0. CPU and XPU builds override the default UCX v1.22.0 with v1.23.0-rc1.

## Known Issues

### Backend (TensorRT-LLM)

#### Invalid Video Content

The Python multimodal worker returns HTTP 500 instead of HTTP 415 when `video_url` points to non-video bytes. **Workaround:** Validate the media type before submitting video.

#### Transparent Image Inputs

The Python worker drops the alpha channel instead of compositing RGBA images onto white. **Workaround:** Composite transparent images onto white before submission.

#### Invalid JSON Schema References

With xgrammar, an invalid `$ref` in a structured-output schema returns HTTP 500 instead of HTTP 400. **Workaround:** Validate schema references before submission.

### Backend (SGLang and TensorRT-LLM)

#### Source Paths in Structured-Output Errors

HTTP 400 and streamed errors can include xgrammar C++ source paths. A fix is planned for v1.8.1. **Workaround:** Filter backend error details at the ingress proxy.

### Backend (vLLM)

#### Standby Wake with Persisted KV

At TP=2, the standby ignores the configured KV cache size when allocating scratch space and can fail to wake. **Workaround:** Leave `DYN_GMS_PERSIST_KV` unset so the standby allocates a fresh cache.

### Frontend

#### Beam DFlash2 First Request

Beam DFlash2 speculative decoding can fail on the first request because `DraftMHAView` lacks `follows_target_swa_ids`. The upstream SGLang fix is targeted for v1.9.0. **Workaround:** Disable Beam DFlash2 speculative decoding on affected builds.

#### Sparse Kimi-K3 Tool Results

The Kimi-K3 Python SGLang processor renumbers sparse tool results in native XTML instead of preserving caller-assigned positions. A fix is planned for v1.8.1. **Workaround:** Send tool results with contiguous indices.

#### Batch Validation Diagnostics

A failed preprocessing job reports neither the validation reason nor the input line or model in its batch API object. No workaround is available yet.

### Planner

#### Cold-Start Capacity Spike

Aggregated cold-start capacity estimates can briefly recommend scaling from two workers to one. **Workaround:** Set a minimum worker count during cold start.

#### Pending Replica Cancellation

Consecutive hold checks can prevent cancellation of pending replicas under sustained low load. **Workaround:** Scale down pending replicas manually.

#### Router Throughput Metrics

With `throughput_metrics_source=router`, the exact namespace filter misses router metrics whose namespace includes a worker hash. Reported demand stays at zero. No workaround is available yet.

### Runtime & Router

#### KV Transfer After Worker Eviction

After a disaggregated prefill or decode worker is evicted or restarted, NIXL RDMA requests can hang for 30 seconds or fail with HTTP 500. **Workaround:** Restart the affected worker group.

#### Gateway Disconnects Hold Stream Capacity

A disconnected SSE client can retain a preprocessing slot in the Dynamo gateway and block later requests. The upstream fix is targeted for v1.9.0. No workaround is available yet.

#### Global Router Pool Has No Endpoints

With Grove, a healthy worker in a Global Router-selected pool can remain outside the KV Router's routable set, leaving no endpoint for the request. No workaround is available yet.

#### Missing Candidate Count

Round-robin and random routing omit `candidate_count` from the selected-worker INFO log. No workaround is available yet.

#### Decode-Only Worker Pin

Pinning only the decode worker in a disaggregated deployment can return HTTP 500 on the prefill hop. **Workaround:** Pin both workers with `x-dynamo-worker-instance-id` and `x-dynamo-prefill-instance-id`, or pin neither.

### Kubernetes & Operator

#### Deleted Resource Claim Template

A DGD rolling update can deadlock when the old DCD scales to zero after its DRA `ResourceClaimTemplate` has been deleted. **Workaround:** Keep the referenced template until the rollout completes.

#### Ray Token Authentication

Operator launch commands can fail with Ray 2.61.0 and later because token authentication is on by default. **Workaround:** Pin Ray below 2.61.0 or configure Ray token authentication explicitly.

#### Grove Selector Length

Grove rejects PodCliqueSet creation when the DGD and component names produce a selector value longer than 63 bytes. **Workaround:** Shorten the names so the resulting selector fits in 63 bytes.

#### DGDR Search Job Credentials and Cache

DGDR v1beta2 search Jobs have no inputs for Hugging Face credentials or a persistent AISim cache. A fix is planned for v1.8.1. No workaround is available yet.

#### Offline Mocker Cache Seeding

The offline seed Job example can populate the AISim cache but leave `config.json` out of the worker's `HF_HOME`, preventing Mocker startup ([#20984](https://github.com/ai-dynamo/dynamo/pull/20984)). **Workaround:** Seed the model configuration and tokenizer in the Hugging Face cache mounted by the worker as well as populating `AISIM_DATA_CACHE/model-configs`.

#### Snapshot Chart on EFA

The EFA snapshot restore example cannot install the checkpoint chart from its former repository path. **Workaround:** Install the `snapshot` chart from `oci://ghcr.io/ai-dynamo/snapshot/snapshot` at the matching version.

#### EFA Network Plugin

On AWS EFA, SGLang and TensorRT-LLM workers can miss the AWS OFI NCCL plugin and silently fall back to sockets. **Workaround:** Include `/opt/amazon/ofi-nccl/lib` in `LD_LIBRARY_PATH` on those workers.

### Reinforcement Learning

#### Slime Weight Synchronization

The documented Slime revision cannot synchronize weights with the SGLang transaction API. No workaround is available yet.

#### Slime Trainer Restart

A restarted Slime trainer cannot rejoin surviving external engines that retain the earlier NCCL weight-update group. No workaround is available yet.

#### Stale KV Cache After verl Refit

The verl adapter can report a successful refit after cache reset fails or times out. The next rollout can reuse KV data from the previous weights. No workaround is available yet.

## Looking Ahead

### Router Foundations, Multi-Data-Center Routing & Agent Scheduling

Planned Router work stabilizes custom routing policies and service-class admission, shares session state across Router replicas, and adds hybrid-attention routing with queue primitives (`enqueue`, `dequeue`, `hold`). Global Router adds pool failover on connection errors or overload ([#18371](https://github.com/ai-dynamo/dynamo/pull/18371)), multi-data-center routing through pluggable Global Discovery stores and Kubernetes Multi-Cluster Services, and synced session affinity across Global Frontends.

### Frontend Admission Control, Verifier & Parser Cleanup

Planned Frontend work adds request admission control and Dynext hints, publishes a Dynamo tool-calling and reasoning verifier, and moves the parser API toward pluggable parsers across vLLM, SGLang, and TensorRT-LLM. Dynamo Frontend also adds zstd-compressed JSON request bodies ([#19912](https://github.com/ai-dynamo/dynamo/pull/19912)).

### Sidecar, Heterogeneous Deployments & Non-Disruptive Rollouts

Planned deployment work expands Dynamo Sidecar multimodal, speech, and autoscaling support across vLLM, SGLang, TensorRT-LLM, and Triton. `dynamo-sidecar-enterprise` extends beyond vLLM with closer alignment to certified NVIDIA NIM base images, and DGDR adds automated deployment setup. Non-disruptive rollouts and platform upgrades are designed to keep serving during worker replacement, and experimental engine plugins open Dynamo to custom and direct-mode engines ([#20261](https://github.com/ai-dynamo/dynamo/pull/20261)).

### KVCR Service & Cross-Backend Parity

KVCR extends engine support across vLLM, SGLang, and TensorRT-LLM and moves toward a standalone service outside the worker pod, so cached prefixes survive pod replacement. Planned work also pools prefill and decode memory for fetches and eviction, adds async Router hints, and makes G4 storage tiers pluggable.

### Resilience, Wide-EP Fault Tolerance & GPU Sharing

Planned resilience work covers faster recovery from worker failures, a production resilience test suite, and `dynamo-ft-controller` recovery from rank loss in vLLM Wide-EP deployments ([#19593](https://github.com/ai-dynamo/dynamo/pull/19593)). Cluster utilization work adds GPU Sharing and Batch Inference workflows alongside demand-aware autoscaling, Planner plugins, and Autoscaling Gym benchmarks across 60 traces ([#19951](https://github.com/ai-dynamo/dynamo/pull/19951)).

### Multi-Accelerator Support, LPU Speculative Decoding & RL

Planned hardware and workload work expands accelerator support, including Trainium, advances LPU speculative decoding, deepens Triton integration in Dynamo, and extends RL rollout support with ModelExpress atomic weight versions and faster delta updates.
