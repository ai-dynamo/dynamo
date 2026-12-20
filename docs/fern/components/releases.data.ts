/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * releases.data.ts — single source of truth for the Reference pages
 * (Compatibility, Release Artifacts, Model Early Access Builds).
 *
 * Every value here is transcribed from the authoritative reference pages on
 * main (docs/reference/support-matrix.md, feature-matrix.md,
 * release-artifacts.md, model-early-access-builds.md).
 *
 * PER-RELEASE BUMP CHECKLIST (a release touches more than this file):
 *   1. This file: add the RELEASES entry (pins, ucx, date, delta,
 *      notesSummary, notesHref), CUDA_HISTORY rows, ARTIFACTS tags/versions, MAIN_TOT,
 *      CURRENT_* consts, MODEL_EA_BUILDS, and the RELEASE_STATS entry
 *      (counts from the GitHub body) as applicable.
 *   2. New page reference/release-notes/vX-Y-Z.mdx (ingest the GitHub body;
 *      ReleaseHeader and the UpgradePanel readingList read their counts
 *      from RELEASE_STATS — no per-page count props).
 *   3. reference/general/releases/known-issues.mdx + reference/general/releases/deprecations.mdx: new vXYZ
 *      section + accordion retitles (titles read RELEASE_STATS).
 *   4. Nav: docs/fern/index.yml Release Notes section (+ explicit slug).
 *   5. Regenerate agent twins: python3 scripts/gen_llms_tables.py
 *      (--check must pass afterwards).
 *
 * PARSER NOTE: scripts/gen_llms_tables.py parses this file with a
 * conservative literal parser — keep it a disciplined literal (no computed
 * values, spreads, calls, or ternaries); see the PARSER CONTRACT in that
 * script. The parser fails closed on anything it does not understand.
 */

export type ReleaseKind = "stable" | "patch" | "platform-preview" | "model-build";

export interface BackendPins {
  sglang?: string;
  trtllm?: string;
  vllm?: string;
  nixlSglang?: string;
  nixlTrtllm?: string;
  nixlVllm?: string;
  pinsNote?: string;
}

export interface Release {
  version: string;
  date?: string;
  kind: ReleaseKind;
  github?: string;
  docs?: string;
  /** Docs-native release notes page (absolute site path); GitHub link used when absent. */
  notesHref?: string;
  pins?: BackendPins;
  /** PyPI wheel version when it differs from the container tag (e.g. a .post
   *  rebuild). Falls back to the container version when absent. */
  wheel?: string;
  /** UCX version shipped with the release's NIXL builds — from the release's
   *  Key Dependencies table; omitted where the source never stated one
   *  (v1.0.0 and patch releases). */
  ucx?: string;
  delta?: string;
  note?: string;
  /** Feature-voice one-liner for the Release Notes timeline (stable releases);
   *  composed from the release page's Highlights themes. */
  notesSummary?: string;
  partial?: boolean;
  /** Only the Frontend image shipped. Backend pins refer to the base release. */
  frontendOnly?: boolean;
  /** NGC publish date of the release's -enterprise artifacts. The newest
   *  release carrying it is the enterprise-supported set. */
  enterprise?: string;
}

export const CURRENT_VERSION = "v1.8.0";
export const CURRENT_DATE = "Dec 17, 2026";
export const CURRENT_TAG = "1.8.0";
export const CURRENT_WHEEL = "1.8.0";

export const MAIN_TOT: BackendPins = {
  sglang: "1.0.0",
  trtllm: "1.4.0rc5",
  vllm: "0.35.0",
  nixlSglang: "1.5.2",
  nixlTrtllm: "1.5.2",
  nixlVllm: "1.5.2",
};

const GH = "https://github.com/ai-dynamo/dynamo/releases/tag/";

export const RELEASES: Release[] = [
  {
    version: "v1.8.0",
    notesHref: "/dynamo/dev/reference/releases/v1-8-0",
    date: "Dec 17, 2026",
    kind: "stable",
    github: `${GH}v1.8.0`,
    enterprise: "Dec 17, 2026",
    docs: "https://docs.nvidia.com/dynamo",
    pins: { sglang: "1.0.0", trtllm: "1.4.0rc5", vllm: "0.35.0", nixlSglang: "1.5.2", nixlTrtllm: "1.5.2", nixlVllm: "1.5.2" },
    ucx: "1.22.x",
    delta:
      "The Operator serves DGDR v1beta2 by default. Upgrade externally managed Grove to v0.2.1-beta1 or later. The SGLang sidecar uses the Rust server, the CUDA vLLM image uses Python 3.14, and the Frontend enables Anthropic Messages by default for chat models.",
    notesSummary:
      "Dynamo Sidecar is no longer experimental for SGLang, TensorRT-LLM, and vLLM, and adds Triton Inference Server support. The Router accounts for CPU-cached prefixes, the Planner replays traffic to retune deployments, and TensorRT-LLM can run image encoders on separate workers. Dynamo publishes 64 workspace crates and adds an Enterprise sidecar for vLLM.",
  },
  {
    version: "v1.7.1.post1",
    notesHref: "/dynamo/dev/reference/releases/v1-7-0#v171post1",
    date: "Dec 4, 2026",
    kind: "patch",
    partial: true,
    frontendOnly: true,
    github: `${GH}v1.7.1.post1`,
    pins: { sglang: "0.5.23", trtllm: "1.4.0rc2", vllm: "0.33.0", nixlSglang: "1.5.2", nixlTrtllm: "1.5.2", nixlVllm: "1.5.0" },
    wheel: "1.7.1",
    delta: "Frontend-only prerelease. The nvcr.io/nvidia/ai-dynamo/dynamo-frontend:1.7.1.post1 container updates Go dependencies in the bundled Helm upgrade-preflight module (#20079). All other containers, wheels, crates, and Helm charts remain on v1.7.1.",
  },
  {
    version: "v1.7.1",
    notesHref: "/dynamo/dev/reference/releases/v1-7-0#v171",
    date: "Dec 3, 2026",
    kind: "patch",
    github: `${GH}v1.7.1`,
    enterprise: "Dec 3, 2026",
    docs: "https://docs.nvidia.com/dynamo",
    pins: { sglang: "0.5.23", trtllm: "1.4.0rc2", vllm: "0.33.0", nixlSglang: "1.5.2", nixlTrtllm: "1.5.2", nixlVllm: "1.5.0" },
    ucx: "1.22.x",
    delta:
      "Patch release. The Frontend keeps the body length and trailers on tracked responses, so an oversized audio upload returns HTTP 413 instead of a connection error; the migration metrics report the Frontend limit and count each permitted retry once; the Operator keeps old prefill workers until the new generation can serve; adds DYN_LORA_S3_TLS_INSECURE for S3-compatible LoRA endpoints with private-CA certificates; caps transformers below 5.25.0; moves to the published AISim 0.14.0; moves vllm-runtime-enterprise to the 20261201 certified NIM vLLM base image. Backend pins are unchanged from v1.7.0.",
  },
  {
    version: "v1.7.0",
    notesHref: "/dynamo/dev/reference/releases/v1-7-0",
    date: "Nov 23, 2026",
    kind: "stable",
    github: `${GH}v1.7.0`,
    enterprise: "Nov 23, 2026",
    docs: "https://docs.nvidia.com/dynamo",
    pins: { sglang: "0.5.23", trtllm: "1.4.0rc2", vllm: "0.33.0", nixlSglang: "1.5.2", nixlTrtllm: "1.5.2", nixlVllm: "1.5.0" },
    ucx: "1.22.x",
    delta:
      "KVBM wheel and crates no longer built or shipped; Python 3.11 or newer required; Grove v0.2.0-beta1 required; platform chart rejects skipped-minor and major operator upgrades; Frontend admin routes off by default and moved to a loopback listener on port 8002; /health returns status only unless ?instances=true; V2 tool and reasoning parsers are the default for several model families; NATS_SERVER alone no longer opens a NATS connection; power-of-two router mode removed; GlobalPlanner per-setting flags replaced by --config; vllm-runtime-enterprise moves to the NIM vLLM base image.",
    notesSummary:
      "Cross-pool routing through the Global Router, batch scheduling, pool-priority GPU budgets and live retuning in the Planner, deadline-ordered queues and KV fetch hints in the Router, speech-to-text and the Batch API in the Frontend, image editing for diffusion, simulation-backed deployment search on Kubernetes, and multinode engines with engine-failure recovery behind the Dynamo Sidecar.",
  },
  {
    version: "v1.6.2",
    notesHref: "/dynamo/dev/reference/releases/v1-6-0#v162",
    date: "Nov 5, 2026",
    kind: "patch",
    github: `${GH}v1.6.2`,
    enterprise: "Nov 5, 2026",
    docs: "https://docs.nvidia.com/dynamo",
    pins: { sglang: "0.5.21", trtllm: "1.3.0rc29", vllm: "0.31.0", nixlSglang: "1.5.0", nixlTrtllm: "1.3.1", nixlVllm: "1.4.1" },
    ucx: "1.21.x",
    delta:
      "Patch release. Refreshes OS and Python packages in the runtime images (libgnutls30t64, libbrotli1, Mooncake 0.3.14, PyNvVideoCodec 2.2.4, pyasn1 0.6.5, diffusers 0.40.0 in SGLang), moves the SGLang image to a uv-installed CPython 3.12.16 and the Planner image to Python 3.13.18, returns HTTP 400 instead of HTTP 500 when a TensorRT-LLM prompt exceeds max_num_tokens, and adds an opt-in --freeze-gc-after-init flag for SGLang workers. cuda-gdb in the SGLang image no longer supports Python scripting. Backend pins are unchanged from v1.6.0.",
  },
  {
    version: "v1.6.1",
    notesHref: "/dynamo/dev/reference/releases/v1-6-0#v161",
    date: "Oct 27, 2026",
    kind: "patch",
    github: `${GH}v1.6.1`,
    enterprise: "Oct 27, 2026",
    docs: "https://docs.nvidia.com/dynamo",
    pins: { sglang: "0.5.21", trtllm: "1.3.0rc29", vllm: "0.31.0", nixlSglang: "1.5.0", nixlTrtllm: "1.3.1", nixlVllm: "1.4.1" },
    ucx: "1.21.x",
    delta:
      "Patch release. Refreshes every trust store Dynamo ships, in the container images and the ai-dynamo-runtime and kvbm wheels, which drops the emSign ECC Root CA - G3 root, so TLS connections to endpoints chaining to that root now fail verification. Moves every image to Pillow 13, refreshes the image toolchain (uv 0.13.5, pip 26.2.2, certifi 2026.10.19, Go 1.27.3), and publishes the kvbm-kernels, kvbm-logical, kvbm-physical and kvbm-engine crates that v1.6.0 missed. Backend pins are unchanged from v1.6.0.",
  },
  {
    version: "v1.6.0",
    notesHref: "/dynamo/dev/reference/releases/v1-6-0",
    date: "Oct 22, 2026",
    kind: "stable",
    github: `${GH}v1.6.0`,
    enterprise: "Oct 22, 2026",
    docs: "https://docs.nvidia.com/dynamo",
    pins: { sglang: "0.5.21", trtllm: "1.3.0rc29", vllm: "0.31.0", nixlSglang: "1.5.0", nixlTrtllm: "1.3.1", nixlVllm: "1.4.1" },
    ucx: "1.21.x",
    delta:
      "vLLM worker services renamed to worker, prefill and decode; Dynamo Operator no longer adopts resources it does not own and validates multinode settings more strictly; Grove v0.1.0-alpha.14 required for new multinode deployments, with Coherent updates now opt-in; AIConfigurator options renamed to AISimulate (--aic-* to --ais-*); Router policy YAML takes precedence over the scoring flags, which are deprecated with removal targeted for v1.7.0; structural tags on by default for supported parsers; TensorRT-LLM AutoDeploy backend removed and the TensorRT-LLM sidecar moved to the OpenEngine gRPC API; invalid DYN_REQUEST_PLANE and DYN_EVENT_PLANE values fail at startup.",
    notesSummary:
      "Pluggable flow control on one shared worker-selection core in the Router, V2 tool and reasoning parsers and a rerank endpoint in the Frontend, video-aware KV routing for SGLang, LPX components and role-specific pod templates on Kubernetes, Snapshot-backed engine failover, and runtime GPU budget reconfiguration in the Planner.",
  },
  {
    version: "v1.5.1",
    notesHref: "/dynamo/dev/reference/releases/v1-5-0#v151",
    date: "Oct 6, 2026",
    kind: "patch",
    github: `${GH}v1.5.1`,
    enterprise: "Oct 6, 2026",
    docs: "https://docs.nvidia.com/dynamo",
    pins: { sglang: "0.5.18", trtllm: "1.3.0rc25", vllm: "0.28.0", nixlSglang: "1.4.0", nixlTrtllm: "1.3.1", nixlVllm: "1.3.2" },
    ucx: "1.21.x",
    delta:
      "Patch release. Fixes Router overload-hint expiry, min_tokens on tokenizer-free SGLang decode workers, split stop-sequence leaks, Qwen3-VL video routing across mixed workers, and reinforcement learning worker discovery on Kubernetes. Bounds client-supplied multimodal input (inline data: URL size, remote media downloads, image dimensions, base64 audio) and leaves aiohttp as the only HTTP client backend. Media fetches through an ambient HTTP proxy now require DYN_MM_TRUST_EGRESS_PROXY=1, and local SGLang diffusion input_reference files require DYN_MM_LOCAL_PATH. ModelExpress moves to v0.6.0. Backend pins are unchanged from v1.5.0.",
  },
  {
    version: "v1.5.0",
    notesHref: "/dynamo/dev/reference/releases/v1-5-0",
    date: "Sep 18, 2026",
    kind: "stable",
    github: `${GH}v1.5.0`,
    enterprise: "Sep 28, 2026",
    docs: "https://docs.nvidia.com/dynamo",
    pins: { sglang: "0.5.18", trtllm: "1.3.0rc25", vllm: "0.28.0", nixlSglang: "1.4.0", nixlTrtllm: "1.3.1", nixlVllm: "1.3.2" },
    ucx: "1.21.x",
    delta:
      "KVBM deprecated with removal targeted for v1.7.0; CRD storage version promoted to v1beta1 and the v1alpha1 admission webhook endpoints removed; Go EPP removed in favor of the Rust EPP shipped inside the Frontend image; Dynamo Snapshot moved to a standalone operator and chart, dropping the bundled snapshot chart, snapshot-agent image and DynamoCheckpoint CRD; AIConfigurator renamed to AISimulate; unified-backend entry point removed from the vLLM and SGLang workers; UCX 1.21.x.",
    notesSummary:
      "Pluggable worker selection policies and tiered KV indexing in the Router, guided tool-call streaming and request validation in the Frontend, image decoding at the Frontend for encode-prefill-decode deployments, v1beta1 CRD storage with the Rust EPP as the default Endpoint Picker, GPU Memory Service V1, and a standalone Snapshot operator.",
  },
  {
    version: "v1.4.2",
    notesHref: "/dynamo/dev/reference/releases/v1-4-0#v142",
    date: "Aug 28, 2026",
    kind: "patch",
    github: `${GH}v1.4.2`,
    enterprise: "Aug 28, 2026",
    docs: "https://docs.nvidia.com/dynamo",
    pins: { sglang: "0.5.16", trtllm: "1.3.0rc22", vllm: "0.26.0", nixlSglang: "1.3.0", nixlTrtllm: "1.3.1", nixlVllm: "1.3.2" },
    ucx: "1.21.x",
    delta:
      "Patch release and the first Dynamo Enterprise Support release: a curated set of release artifacts publishes under the -enterprise suffix on NGC, eligible for enterprise support, with no functional or binary differences from the open-source artifacts. Fixes NIXL loader-path resolution in the Frontend and SGLang Runtime images, removes the unused Nsight EFA metrics plugin, and tightens dependency pins (pillow v12.3.0 floor, plotext below v6, EFA Installer v1.50). Backend pins are unchanged from v1.4.0.",
  },
  {
    version: "v1.4.1",
    notesHref: "/dynamo/dev/reference/releases/v1-4-0#v141",
    date: "Aug 21, 2026",
    kind: "patch",
    github: `${GH}v1.4.1`,
    docs: "https://docs.nvidia.com/dynamo",
    pins: { sglang: "0.5.16", trtllm: "1.3.0rc22", vllm: "0.26.0", nixlSglang: "1.3.0", nixlTrtllm: "1.3.1", nixlVllm: "1.3.2" },
    ucx: "1.21.x",
    delta:
      "Patch release. Adds the classify and pooling endpoints, forwards logprob_token_ids through the OpenAI frontend, reconciles request-path overload marks in the Router, and fixes NIXL writable buffers for vLLM. All three Go modules move to Go 1.26.6 with aligned x/net and grpc. Backend pins are unchanged from v1.4.0.",
  },
  {
    version: "v1.4.0",
    notesHref: "/dynamo/dev/reference/releases/v1-4-0",
    date: "Aug 14, 2026",
    kind: "stable",
    github: `${GH}v1.4.0`,
    docs: "https://docs.nvidia.com/dynamo",
    pins: { sglang: "0.5.16", trtllm: "1.3.0rc22", vllm: "0.26.0", nixlSglang: "1.3.0", nixlTrtllm: "1.3.1", nixlVllm: "1.3.2" },
    ucx: "1.21.x",
    delta:
      "Audit subsystem migrated into request trace (DYN_AUDIT_* honored as legacy aliases); HTTP header capture in trace records is an explicit fail-closed allowlist; deprecated multimodal worker flags and vLLM worker-role flags removed; runtime images no longer bundle software video decoders (H.264/H.265 decodes via NVDEC); UCX 1.21.x.",
    notesSummary:
      "Experimental cross-datacenter prefix routing and reservation replay in the Router, a vLLM-compatible generate token endpoint, tokenizer L1 prefix cache on by default, NIXL disaggregation for vLLM-Omni pipelines, and the Spica deployment simulator.",
  },
  {
    version: "v1.3.1",
    notesHref: "/dynamo/dev/reference/releases/v1-3-0#v131",
    date: "Aug 5, 2026",
    kind: "patch",
    github: `${GH}v1.3.1`,
    docs: "https://docs.nvidia.com/dynamo",
    pins: { sglang: "0.5.14", trtllm: "1.3.0rc19", vllm: "0.23.0", nixlSglang: "1.3.2", nixlTrtllm: "1.0.1", nixlVllm: "1.1.0" },
    ucx: "1.20.x",
    delta:
      "Patch release. Fixes disaggregated SGLang serving over AWS EFA on GB200: the SGLang EFA runtime moves to NIXL 1.3.2 and all three EFA images to EFA Installer 1.49.0. Backend pins are otherwise unchanged from v1.3.0.",
  },
  {
    version: "v1.3.0",
    notesHref: "/dynamo/dev/reference/releases/v1-3-0",
    date: "Jul 20, 2026",
    kind: "stable",
    github: `${GH}v1.3.0`,
    docs: "https://docs.nvidia.com/dynamo",
    pins: { sglang: "0.5.14", trtllm: "1.3.0rc19", vllm: "0.23.0", nixlSglang: "1.3.0", nixlTrtllm: "1.0.1", nixlVllm: "1.1.0" },
    wheel: "1.3.0.post1",
    ucx: "1.20.x",
    delta:
      "CUDA 12 container images discontinued; EFA variants retagged from -efa-amd64 to -efa (the images were already multi-arch — the old suffix was misleading); GA wheels published as 1.3.0.post1 (containers stay :1.3.0); UCX 1.20.x.",
    notesSummary:
      "Tool-calling and reasoning overhaul, RL rollout serving, the largest Router buildout to date, SLA-driven Planner autoscaling, and production GPU Memory Service on Kubernetes.",
  },
  {
    version: "v1.3.0-dev.1",
    date: "Jun 9, 2026",
    kind: "platform-preview",
    github: `${GH}v1.3.0-dev.1`,
    pins: { sglang: "0.5.12.post1", trtllm: "1.3.0rc17", vllm: "0.22.0", nixlSglang: "1.0.1", nixlTrtllm: "0.10.1", nixlVllm: "1.1.0" },
    delta:
      "Full-platform preview of v1.3.0: complete runtime matrix, wheels on pypi.nvidia.com, crates, and Helm charts. Superseded by v1.3.0 GA.",
  },
  {
    version: "v1.2.1",
    notesHref: "/dynamo/dev/reference/releases/v1-2-0",
    date: "Jun 13, 2026",
    kind: "patch",
    github: `${GH}v1.2.1`,
    docs: "https://docs.nvidia.com/dynamo",
    pins: { sglang: "0.5.11", trtllm: "1.3.0rc14", vllm: "0.20.1", nixlSglang: "1.0.1", nixlTrtllm: "0.10.1", nixlVllm: "0.10.1" },
    delta: "Patch release. Same backend pins as v1.2.0.",
  },
  {
    version: "v1.2.0",
    notesHref: "/dynamo/dev/reference/releases/v1-2-0",
    date: "Jun 2, 2026",
    kind: "stable",
    github: `${GH}v1.2.0`,
    docs: "https://docs.nvidia.com/dynamo",
    pins: { sglang: "0.5.11", trtllm: "1.3.0rc14", vllm: "0.20.1", nixlSglang: "1.0.1", nixlTrtllm: "0.10.1", nixlVllm: "0.10.1" },
    ucx: "1.20.0",
    delta:
      "603 PRs from 82 authors. DGD/DGDR promoted to v1beta1; CRTC default approximate KV router; inter-pod GMS sidecar; Dynamo Snapshot on CRI-O / OpenShift; UCX 1.20.0.",
    notesSummary:
      "DGD/DGDR v1beta1, CRTC as the default KV router, inter-pod GPU Memory Service, Dynamo Snapshot on CRI-O/OpenShift, and DeepSeek-V4 recipes on vLLM.",
  },
  {
    version: "v1.2.0-deepseek-v4-dev.3",
    date: "May 9, 2026",
    kind: "model-build",
    github: `${GH}v1.2.0-deepseek-v4-dev.3`,
    pins: { sglang: "upstream DSv4 preview", vllm: "0.20.1", nixlVllm: "0.10.1" },
    partial: true,
    note: "DeepSeek-V4 Blackwell preview; vLLM + SGLang containers only.",
  },
  {
    version: "v1.2.0-deepseek-v4-dev.2",
    date: "May 1, 2026",
    kind: "model-build",
    github: `${GH}v1.2.0-deepseek-v4-dev.2`,
    pins: { sglang: "upstream DSv4 preview", vllm: "0.20.0", nixlVllm: "0.10.1" },
    partial: true,
    note: "DeepSeek-V4 Blackwell preview; vLLM + SGLang containers only.",
  },
  {
    version: "v1.1.1",
    notesHref: "/dynamo/dev/reference/releases/v1-1-0",
    date: "May 5, 2026",
    kind: "patch",
    github: `${GH}v1.1.1`,
    docs: "https://docs.nvidia.com/dynamo",
    pins: { sglang: "0.5.10.post1", trtllm: "1.3.0rc11", vllm: "0.19.0", nixlSglang: "1.0.1", nixlTrtllm: "0.10.1", nixlVllm: "0.10.1" },
    delta: "Patch release. Same backend pins as v1.1.0.",
  },
  {
    version: "v1.1.0",
    notesHref: "/dynamo/dev/reference/releases/v1-1-0",
    date: "May 1, 2026",
    kind: "stable",
    github: `${GH}v1.1.0`,
    docs: "https://docs.nvidia.com/dynamo",
    pins: { sglang: "0.5.10.post1", trtllm: "1.3.0rc11", vllm: "0.19.0", nixlSglang: "1.0.1", nixlTrtllm: "0.10.1", nixlVllm: "0.10.1" },
    ucx: "1.20",
    delta:
      "Planner split into its own dynamo-planner image (artifact boundary change). First 1.y.z publication of dynamo-protocols on crates.io; dynamo-async-openai deprecated at final 1.0.2.",
    notesSummary:
      "Resilient KV routing at scale, Anthropic Messages API support, performance modeling and offline replay, and the multimodal embedding cache.",
  },
  {
    version: "v1.1.0-dev.3",
    date: "Apr 18, 2026",
    kind: "platform-preview",
    github: `${GH}v1.1.0-dev.3`,
    pins: { sglang: "0.5.10.post1", trtllm: "1.3.0rc11", vllm: "0.19.0", nixlSglang: "1.0.1", nixlTrtllm: "0.10.1", nixlVllm: "0.10.1" },
    partial: true,
    note: "Partial platform preview: TRT-LLM runtime image + wheels only.",
  },
  {
    version: "v1.1.0-dev.2",
    date: "Apr 9, 2026",
    kind: "platform-preview",
    github: `${GH}v1.1.0-dev.2`,
    pins: { sglang: "0.5.9", trtllm: "1.3.0rc9", vllm: "0.19.0", nixlSglang: "1.0.1", nixlTrtllm: "0.10.1", nixlVllm: "0.10.1" },
    partial: true,
    note: "Partial platform preview: SGLang + TRT-LLM runtime images + wheels.",
  },
  {
    version: "v1.1.0-dev.1",
    date: "Mar 17, 2026",
    kind: "platform-preview",
    github: `${GH}v1.1.0-dev.1`,
    pins: { sglang: "0.5.9", trtllm: "1.3.0rc5.post1", vllm: "0.17.1", nixlSglang: "1.0.1", nixlTrtllm: "0.10.1", nixlVllm: "0.10.1" },
    note: "Platform preview: runtime matrix, wheels on pypi.nvidia.com, Helm charts.",
  },
  {
    version: "v1.0.2",
    notesHref: "/dynamo/dev/reference/releases/v1-0-0",
    date: "Apr 22, 2026",
    kind: "patch",
    github: `${GH}v1.0.2`,
    docs: "https://docs.nvidia.com/dynamo",
    pins: { sglang: "0.5.9", trtllm: "1.3.0rc5.post1", vllm: "0.16.0", nixlSglang: "0.10.1", nixlTrtllm: "0.10.1", nixlVllm: "0.10.1" },
    delta: "No artifact additions or removals versus v1.0.0.",
  },
  {
    version: "v1.0.1",
    notesHref: "/dynamo/dev/reference/releases/v1-0-0",
    date: "Mar 16, 2026",
    kind: "patch",
    github: `${GH}v1.0.1`,
    docs: "https://docs.nvidia.com/dynamo",
    pins: { sglang: "0.5.9", trtllm: "1.3.0rc5.post1", vllm: "0.16.0", nixlSglang: "0.10.1", nixlTrtllm: "0.10.1", nixlVllm: "0.10.1" },
    delta: "No artifact additions or removals versus v1.0.0.",
  },
  {
    version: "v1.0.0",
    notesHref: "/dynamo/dev/reference/releases/v1-0-0",
    date: "Mar 12, 2026",
    kind: "stable",
    github: `${GH}v1.0.0`,
    docs: "https://docs.nvidia.com/dynamo",
    pins: { sglang: "0.5.9", trtllm: "1.3.0rc5.post1", vllm: "0.16.0", nixlSglang: "0.10.1", nixlTrtllm: "0.10.1", nixlVllm: "0.10.1" },
    delta:
      "snapshot-agent image and EFA variants for vLLM and TensorRT-LLM. First publish of dynamo-mocker and dynamo-kv-router crates. snapshot Helm chart added (preview); deprecated dynamo-crds dropped from the publish stream.",
    notesSummary:
      "First GA release: unified configuration, Kubernetes production readiness, multimodal serving, and the agents surface.",
  },
  {
    version: "v0.9.1",
    date: "Mar 4, 2026",
    kind: "patch",
    github: `${GH}v0.9.1`,
    docs: "https://docs.nvidia.com/dynamo",
    pins: { sglang: "0.5.8", trtllm: "1.3.0rc3", vllm: "0.14.1", nixlSglang: "0.9.0", nixlTrtllm: "0.9.0", nixlVllm: "0.9.0" },
    delta: "No artifact additions or removals versus v0.9.0.",
  },
  {
    version: "v0.9.0",
    date: "Feb 11, 2026",
    kind: "stable",
    github: `${GH}v0.9.0`,
    pins: { sglang: "0.5.8", trtllm: "1.3.0rc1", vllm: "0.14.1", nixlSglang: "0.9.0", nixlTrtllm: "0.9.0", nixlVllm: "0.9.0" },
    delta: "First publish of dynamo-tokens crate. Deprecated dynamo-graph Helm chart dropped from the publish stream.",
  },
  {
    version: "v0.8.1.post3",
    kind: "patch",
    pins: { sglang: "0.5.6.post2", trtllm: "1.2.0rc6.post3", vllm: "0.12.0", nixlSglang: "0.8.0", nixlTrtllm: "0.8.0", nixlVllm: "0.8.0" },
    note: "Post-train of v0.8.1: republished the TensorRT-LLM runtime image and PyPI wheels only, with TRT-LLM pinned to 1.2.0rc6.post3. Same CUDA support as v0.8.1.",
  },
  {
    version: "v0.8.1.post2",
    kind: "patch",
    pins: { sglang: "0.5.6.post2", trtllm: "1.2.0rc6.post2", vllm: "0.12.0", nixlSglang: "0.8.0", nixlTrtllm: "0.8.0", nixlVllm: "0.8.0" },
    note: "Post-train of v0.8.1: republished the TensorRT-LLM runtime image and PyPI wheels only, with TRT-LLM pinned to 1.2.0rc6.post2. Same CUDA support as v0.8.1.",
  },
  {
    version: "v0.8.1.post1",
    kind: "patch",
    pins: { sglang: "0.5.6.post2", trtllm: "1.2.0rc6.post1", vllm: "0.12.0", nixlSglang: "0.8.0", nixlTrtllm: "0.8.0", nixlVllm: "0.8.0" },
    note: "Post-train of v0.8.1: republished the TensorRT-LLM runtime image and PyPI wheels only, with TRT-LLM pinned to 1.2.0rc6.post1. Same CUDA support as v0.8.1.",
  },
  {
    version: "v0.8.1",
    date: "Jan 23, 2026",
    kind: "patch",
    github: `${GH}v0.8.1`,
    pins: { sglang: "0.5.6.post2", trtllm: "1.2.0rc6.post1", vllm: "0.12.0", nixlSglang: "0.8.0", nixlTrtllm: "0.8.0", nixlVllm: "0.8.0" },
    delta: "Post trains .post1/.post2/.post3 republished the TRT-LLM runtime image and PyPI wheels only; each carried a distinct TRT-LLM pin (see the v0.8.1.post1/.post2/.post3 rows).",
  },
  {
    version: "v0.8.0",
    date: "Jan 15, 2026",
    kind: "stable",
    github: `${GH}v0.8.0`,
    pins: { sglang: "0.5.6.post2", trtllm: "1.2.0rc6.post1", vllm: "0.12.0", nixlSglang: "0.8.0", nixlTrtllm: "0.8.0", nixlVllm: "0.8.0" },
    delta: "dynamo-frontend image and CUDA 13 variants for vLLM and SGLang. First publish of dynamo-memory and dynamo-config crates.",
  },
  {
    version: "v0.7.1",
    date: "Dec 15, 2025",
    kind: "patch",
    github: `${GH}v0.7.1`,
    pins: { sglang: "0.5.4.post3", trtllm: "1.2.0rc3", vllm: "0.11.0", nixlSglang: "0.8.0", nixlTrtllm: "0.8.0", nixlVllm: "0.8.0" },
  },
  {
    version: "v0.7.0.post1",
    kind: "patch",
    pins: { sglang: "0.5.4.post3", trtllm: "1.2.0rc3", vllm: "0.11.0", nixlSglang: "0.8.0", nixlTrtllm: "0.8.0", nixlVllm: "0.8.0" },
    note: "Post-train of v0.7.0: TensorRT-LLM pin advanced to 1.2.0rc3 (v0.7.0 shipped 1.2.0rc2). Same CUDA support as v0.7.0.",
  },
  {
    version: "v0.7.0",
    date: "Nov 26, 2025",
    kind: "stable",
    github: `${GH}v0.7.0`,
    pins: { sglang: "0.5.4.post3", trtllm: "1.2.0rc2", vllm: "0.11.0", nixlSglang: "0.8.0", nixlTrtllm: "0.8.0", nixlVllm: "0.8.0" },
  },
  {
    version: "v0.6.1.post1",
    kind: "patch",
    pins: { sglang: "0.5.3.post2", trtllm: "1.1.0rc5", vllm: "0.11.0", nixlSglang: "0.6.0", nixlTrtllm: "0.6.0", nixlVllm: "0.6.0" },
    note: "Post-train of v0.6.1: same backend pins as v0.6.1. Same CUDA support as v0.6.1.",
  },
  {
    version: "v0.6.1",
    date: "Nov 6, 2025",
    kind: "patch",
    github: `${GH}v0.6.1`,
    pins: { sglang: "0.5.3.post2", trtllm: "1.1.0rc5", vllm: "0.11.0", nixlSglang: "0.6.0", nixlTrtllm: "0.6.0", nixlVllm: "0.6.0" },
  },
  {
    version: "v0.6.0",
    date: "Oct 28, 2025",
    kind: "stable",
    github: `${GH}v0.6.0`,
    pins: { sglang: "0.5.3.post2", trtllm: "1.1.0rc5", vllm: "0.11.0", nixlSglang: "0.6.0", nixlTrtllm: "0.6.0", nixlVllm: "0.6.0" },
    delta: "Oldest release tracked on this page.",
  },
];

export interface CudaRow {
  version: string;
  backend: "SGLang" | "TensorRT-LLM" | "vLLM";
  toolkit: string;
  minDriver: string;
  note?: string;
}

export const CUDA_HISTORY: CudaRow[] = [
  { version: "1.8.0", backend: "SGLang", toolkit: "13.0", minDriver: "580.xx+" },
  { version: "1.8.0", backend: "TensorRT-LLM", toolkit: "13.4", minDriver: "580.xx+" },
  { version: "1.8.0", backend: "vLLM", toolkit: "13.2", minDriver: "580.xx+" },
  { version: "1.7.1", backend: "SGLang", toolkit: "13.0", minDriver: "580.xx+" },
  { version: "1.7.1", backend: "TensorRT-LLM", toolkit: "13.1", minDriver: "580.xx+" },
  { version: "1.7.1", backend: "vLLM", toolkit: "13.0", minDriver: "580.xx+" },
  { version: "1.7.0", backend: "SGLang", toolkit: "13.0", minDriver: "580.xx+" },
  { version: "1.7.0", backend: "TensorRT-LLM", toolkit: "13.1", minDriver: "580.xx+" },
  { version: "1.7.0", backend: "vLLM", toolkit: "13.0", minDriver: "580.xx+" },
  { version: "1.6.2", backend: "SGLang", toolkit: "13.0", minDriver: "580.xx+" },
  { version: "1.6.2", backend: "TensorRT-LLM", toolkit: "13.1", minDriver: "580.xx+" },
  { version: "1.6.2", backend: "vLLM", toolkit: "13.0", minDriver: "580.xx+" },
  { version: "1.6.1", backend: "SGLang", toolkit: "13.0", minDriver: "580.xx+" },
  { version: "1.6.1", backend: "TensorRT-LLM", toolkit: "13.1", minDriver: "580.xx+" },
  { version: "1.6.1", backend: "vLLM", toolkit: "13.0", minDriver: "580.xx+" },
  { version: "1.6.0", backend: "SGLang", toolkit: "13.0", minDriver: "580.xx+" },
  { version: "1.6.0", backend: "TensorRT-LLM", toolkit: "13.1", minDriver: "580.xx+" },
  { version: "1.6.0", backend: "vLLM", toolkit: "13.0", minDriver: "580.xx+" },
  { version: "1.5.1", backend: "SGLang", toolkit: "13.0", minDriver: "580.xx+" },
  { version: "1.5.1", backend: "TensorRT-LLM", toolkit: "13.1", minDriver: "580.xx+" },
  { version: "1.5.1", backend: "vLLM", toolkit: "13.0", minDriver: "580.xx+" },
  { version: "1.5.0", backend: "SGLang", toolkit: "13.0", minDriver: "580.xx+" },
  { version: "1.5.0", backend: "TensorRT-LLM", toolkit: "13.1", minDriver: "580.xx+" },
  { version: "1.5.0", backend: "vLLM", toolkit: "13.0", minDriver: "580.xx+" },
  { version: "1.4.2", backend: "SGLang", toolkit: "13.0", minDriver: "580.xx+" },
  { version: "1.4.2", backend: "TensorRT-LLM", toolkit: "13.1", minDriver: "580.xx+" },
  { version: "1.4.2", backend: "vLLM", toolkit: "13.0", minDriver: "580.xx+" },
  { version: "1.4.1", backend: "SGLang", toolkit: "13.0", minDriver: "580.xx+" },
  { version: "1.4.1", backend: "TensorRT-LLM", toolkit: "13.1", minDriver: "580.xx+" },
  { version: "1.4.1", backend: "vLLM", toolkit: "13.0", minDriver: "580.xx+" },
  { version: "1.4.0", backend: "SGLang", toolkit: "13.0", minDriver: "580.xx+" },
  { version: "1.4.0", backend: "TensorRT-LLM", toolkit: "13.1", minDriver: "580.xx+" },
  { version: "1.4.0", backend: "vLLM", toolkit: "13.0", minDriver: "580.xx+" },
  { version: "1.3.1", backend: "SGLang", toolkit: "13.0", minDriver: "580.xx+" },
  { version: "1.3.1", backend: "TensorRT-LLM", toolkit: "13.1", minDriver: "580.xx+" },
  { version: "1.3.1", backend: "vLLM", toolkit: "13.0", minDriver: "580.xx+" },
  { version: "1.3.0", backend: "SGLang", toolkit: "13.0", minDriver: "580.xx+" },
  { version: "1.3.0", backend: "TensorRT-LLM", toolkit: "13.1", minDriver: "580.xx+" },
  { version: "1.3.0", backend: "vLLM", toolkit: "13.0", minDriver: "580.xx+" },
  { version: "1.2.1", backend: "SGLang", toolkit: "12.9", minDriver: "575.xx+" },
  { version: "1.2.1", backend: "SGLang", toolkit: "13.0", minDriver: "580.xx+" },
  { version: "1.2.1", backend: "TensorRT-LLM", toolkit: "13.1", minDriver: "580.xx+" },
  { version: "1.2.1", backend: "vLLM", toolkit: "12.9", minDriver: "575.xx+" },
  { version: "1.2.1", backend: "vLLM", toolkit: "13.0", minDriver: "580.xx+" },
  { version: "1.2.0", backend: "SGLang", toolkit: "12.9", minDriver: "575.xx+" },
  { version: "1.2.0", backend: "SGLang", toolkit: "13.0", minDriver: "580.xx+" },
  { version: "1.2.0", backend: "TensorRT-LLM", toolkit: "13.1", minDriver: "580.xx+" },
  { version: "1.2.0", backend: "vLLM", toolkit: "12.9", minDriver: "575.xx+" },
  { version: "1.2.0", backend: "vLLM", toolkit: "13.0", minDriver: "580.xx+" },
  { version: "1.1.1", backend: "SGLang", toolkit: "12.9", minDriver: "575.xx+" },
  { version: "1.1.1", backend: "SGLang", toolkit: "13.0", minDriver: "580.xx+" },
  { version: "1.1.1", backend: "TensorRT-LLM", toolkit: "13.1", minDriver: "580.xx+" },
  { version: "1.1.1", backend: "vLLM", toolkit: "12.9", minDriver: "575.xx+" },
  { version: "1.1.1", backend: "vLLM", toolkit: "13.0", minDriver: "580.xx+" },
  { version: "1.1.0", backend: "SGLang", toolkit: "12.9", minDriver: "575.xx+" },
  { version: "1.1.0", backend: "SGLang", toolkit: "13.0", minDriver: "580.xx+" },
  { version: "1.1.0", backend: "TensorRT-LLM", toolkit: "13.1", minDriver: "580.xx+" },
  { version: "1.1.0", backend: "vLLM", toolkit: "12.9", minDriver: "575.xx+" },
  { version: "1.1.0", backend: "vLLM", toolkit: "13.0", minDriver: "580.xx+" },
  { version: "1.0.2", backend: "SGLang", toolkit: "12.9", minDriver: "575.xx+" },
  { version: "1.0.2", backend: "SGLang", toolkit: "13.0", minDriver: "580.xx+" },
  { version: "1.0.2", backend: "TensorRT-LLM", toolkit: "13.1", minDriver: "580.xx+" },
  { version: "1.0.2", backend: "vLLM", toolkit: "12.9", minDriver: "575.xx+" },
  { version: "1.0.2", backend: "vLLM", toolkit: "13.0", minDriver: "580.xx+" },
  { version: "1.0.1", backend: "SGLang", toolkit: "12.9", minDriver: "575.xx+" },
  { version: "1.0.1", backend: "SGLang", toolkit: "13.0", minDriver: "580.xx+" },
  { version: "1.0.1", backend: "TensorRT-LLM", toolkit: "13.1", minDriver: "580.xx+" },
  { version: "1.0.1", backend: "vLLM", toolkit: "12.9", minDriver: "575.xx+" },
  { version: "1.0.1", backend: "vLLM", toolkit: "13.0", minDriver: "580.xx+" },
  { version: "1.0.0", backend: "SGLang", toolkit: "12.9", minDriver: "575.xx+" },
  { version: "1.0.0", backend: "SGLang", toolkit: "13.0", minDriver: "580.xx+" },
  { version: "1.0.0", backend: "TensorRT-LLM", toolkit: "13.1", minDriver: "580.xx+" },
  { version: "1.0.0", backend: "vLLM", toolkit: "12.9", minDriver: "575.xx+" },
  { version: "1.0.0", backend: "vLLM", toolkit: "13.0", minDriver: "580.xx+" },
  { version: "0.9.1", backend: "SGLang", toolkit: "12.9", minDriver: "575.xx+" },
  { version: "0.9.1", backend: "TensorRT-LLM", toolkit: "13.0", minDriver: "580.xx+" },
  { version: "0.9.1", backend: "vLLM", toolkit: "12.9", minDriver: "575.xx+" },
  { version: "0.9.0", backend: "SGLang", toolkit: "12.9", minDriver: "575.xx+" },
  { version: "0.9.0", backend: "TensorRT-LLM", toolkit: "13.0", minDriver: "580.xx+" },
  { version: "0.9.0", backend: "vLLM", toolkit: "12.9", minDriver: "575.xx+" },
  { version: "0.8.1", backend: "SGLang", toolkit: "12.9", minDriver: "575.xx+" },
  { version: "0.8.1", backend: "SGLang", toolkit: "13.0", minDriver: "580.xx+", note: "Experimental" },
  { version: "0.8.1", backend: "TensorRT-LLM", toolkit: "13.0", minDriver: "580.xx+" },
  { version: "0.8.1", backend: "vLLM", toolkit: "12.9", minDriver: "575.xx+" },
  { version: "0.8.1", backend: "vLLM", toolkit: "13.0", minDriver: "580.xx+", note: "Experimental" },
  { version: "0.8.0", backend: "SGLang", toolkit: "12.9", minDriver: "575.xx+" },
  { version: "0.8.0", backend: "SGLang", toolkit: "13.0", minDriver: "580.xx+", note: "Experimental" },
  { version: "0.8.0", backend: "TensorRT-LLM", toolkit: "13.0", minDriver: "580.xx+" },
  { version: "0.8.0", backend: "vLLM", toolkit: "12.9", minDriver: "575.xx+" },
  { version: "0.8.0", backend: "vLLM", toolkit: "13.0", minDriver: "580.xx+", note: "Experimental" },
  { version: "0.7.1", backend: "SGLang", toolkit: "12.8", minDriver: "570.xx+" },
  { version: "0.7.1", backend: "TensorRT-LLM", toolkit: "13.0", minDriver: "580.xx+" },
  { version: "0.7.1", backend: "vLLM", toolkit: "12.9", minDriver: "575.xx+" },
  { version: "0.7.0", backend: "SGLang", toolkit: "12.9", minDriver: "575.xx+" },
  { version: "0.7.0", backend: "TensorRT-LLM", toolkit: "13.0", minDriver: "580.xx+" },
  { version: "0.7.0", backend: "vLLM", toolkit: "12.8", minDriver: "570.xx+" },
];

export const CUDA_NOTES = [
  "Patch versions (e.g. v0.8.1.post1, v0.7.0.post1) have the same CUDA support as their base version.",
  "Early access v1.1.0-dev.* images follow the same CUDA matrix as v1.0.2. The v1.2.0-deepseek-v4-dev.3 vLLM container is CUDA 13.0 multi-arch; the SGLang containers split by arch (CUDA 12.9 on amd64, CUDA 13.0 on arm64).",
  "Experimental CUDA 13 images are not published for all versions.",
];

export type FeatureStatus = "yes" | "caveat" | "wip" | "no";

export interface FeatureCell {
  status: FeatureStatus;
  note?: string;
}

export interface Feature {
  name: string;
  sglang: FeatureCell;
  trtllm: FeatureCell;
  vllm: FeatureCell;
}

export const FEATURES: Feature[] = [
  {
    name: "Disaggregated Serving",
    sglang: { status: "yes" },
    trtllm: { status: "yes" },
    vllm: { status: "yes", note: "Prefill/decode separation with NIXL KV transfer" },
  },
  {
    name: "KV-Aware Routing",
    sglang: { status: "yes" },
    trtllm: { status: "yes" },
    vllm: { status: "yes" },
  },
  {
    name: "SLA-Based Planner",
    sglang: { status: "yes" },
    trtllm: { status: "yes" },
    vllm: { status: "yes" },
  },
  {
    name: "Multimodal (Image)",
    sglang: {
      status: "yes",
      note: "On SGLang 0.5.23, multimodal KV-aware routing matches only the text before the first image or video block (sgl-project/sglang#43043); requests still serve. Separately, multimodal serving supports EPD, E/PD and E/P/D disaggregation (not traditional EP/D)",
    },
    trtllm: {
      status: "yes",
      note: "Image URLs + pre-computed embeddings. Disagg: EP/D + E/P/D. KV-aware routing via dedicated MM Router Worker (requires KV event publishing)",
    },
    vllm: {
      status: "yes",
      note: "With KV-aware routing, image-aware routing on documented paths",
    },
  },
  {
    name: "Multimodal (Video)",
    sglang: { status: "yes" },
    trtllm: { status: "no" },
    vllm: { status: "yes", note: "Video input with frame sampling" },
  },
  {
    name: "Multimodal (Audio)",
    sglang: { status: "no" },
    trtllm: { status: "no" },
    vllm: { status: "wip", note: "Qwen2-Audio, experimental" },
  },
  {
    name: "Request Migration",
    sglang: { status: "yes" },
    trtllm: { status: "yes", note: "Work in progress with multimodal" },
    vllm: { status: "yes" },
  },
  {
    name: "Request Cancellation",
    sglang: {
      status: "wip",
      note: "Remote-prefill-phase cancellation not supported in disaggregated mode",
    },
    trtllm: {
      status: "caveat",
      note: "Engine temporarily not notified of cancellations — resources for cancelled requests are not freed (known issue)",
    },
    vllm: { status: "yes" },
  },
  {
    name: "LoRA",
    sglang: {
      status: "wip",
      note: "Dynamic loading, discovery, and aggregated inference validated; unloading is implemented but not end-to-end tested; disaggregated serving not end-to-end validated",
    },
    trtllm: { status: "no" },
    vllm: { status: "yes", note: "Dynamic load/unload; KV-aware routing supports adapter affinity" },
  },
  {
    name: "Tool Calling",
    sglang: { status: "yes" },
    trtllm: { status: "yes" },
    vllm: { status: "yes" },
  },
  {
    name: "Speculative Decoding",
    sglang: { status: "yes" },
    trtllm: { status: "yes" },
    vllm: { status: "yes", note: "Eagle3" },
  },
  {
    name: "GPU Memory Service",
    sglang: { status: "yes", note: "Weights and KV; upstream integration remains in progress" },
    trtllm: { status: "wip", note: "Weights only; multinode and upstream integration remain in progress" },
    vllm: { status: "yes", note: "Weights and KV; upstream integration remains in progress" },
  },
  {
    name: "Shadow Engine Failover",
    sglang: { status: "wip", note: "No KV-cache reuse or hardware fault tolerance" },
    trtllm: { status: "wip", note: "No KV-cache reuse or hardware fault tolerance" },
    vllm: { status: "caveat", note: "Software-process failover only; no KV-cache reuse or hardware fault tolerance" },
  },
  {
    name: "Dynamo Snapshot",
    sglang: { status: "caveat", note: "Single-node single- and multi-GPU supported; multinode remains in progress" },
    trtllm: { status: "wip", note: "Aggregated text-worker path only" },
    vllm: { status: "caveat", note: "Single-node single- and multi-GPU supported; multinode remains in progress" },
  },
];

export const BACKEND_BLURBS = {
  vllm: "vLLM offers the broadest feature coverage in Dynamo, with full support for disaggregated serving, KV-aware routing, LoRA adapters, and multimodal inference including video and audio.",
  sglang:
    "SGLang is optimized for high-throughput serving with fast primitives, providing robust support for disaggregated serving, KV-aware routing, and request migration.",
  trtllm:
    "TensorRT-LLM delivers maximum inference performance and optimization, with robust disaggregated serving support.",
};

export type ArtifactCategory = "container" | "wheel" | "helm" | "crate";

export interface EnterpriseArtifact {
  component: string;
  /** Pull reference or chart URL; `{tag}` takes the enterprise release tag. */
  ref: string;
  /** First supported enterprise release (major.minor.patch), inclusive. */
  since?: string;
}

/** The curated -enterprise publication set on NGC. */
export const ENTERPRISE_ARTIFACTS: EnterpriseArtifact[] = [
  { component: "SGLang runtime", ref: "nvcr.io/nvidia/ai-dynamo/sglang-runtime-enterprise:{tag}" },
  { component: "TensorRT-LLM runtime", ref: "nvcr.io/nvidia/ai-dynamo/tensorrtllm-runtime-enterprise:{tag}" },
  { component: "vLLM runtime", ref: "nvcr.io/nvidia/ai-dynamo/vllm-runtime-enterprise:{tag}" },
  { component: "Dynamo Frontend", ref: "nvcr.io/nvidia/ai-dynamo/dynamo-frontend-enterprise:{tag}" },
  { component: "Dynamo Sidecar", ref: "nvcr.io/nvidia/ai-dynamo/dynamo-sidecar-enterprise:{tag}", since: "1.8.0" },
  { component: "Dynamo Kubernetes Operator", ref: "nvcr.io/nvidia/ai-dynamo/kubernetes-operator-enterprise:{tag}" },
  { component: "Dynamo Platform Helm chart", ref: "https://helm.ngc.nvidia.com/nvidia/ai-dynamo/charts/dynamo-platform-enterprise-{tag}.tgz" },
];

export interface Artifact {
  category: ArtifactCategory;
  group?: "runtime" | "component" | "consumed";
  name: string;
  description: string;
  meta?: string;
  href: string;
  tags: { label: string; clipboard: string; variant?: "default" | "experimental" }[];
  badge?: "Preview" | "Experimental" | "Deprecated";
}

const NGC_C = "https://catalog.ngc.nvidia.com/orgs/nvidia/teams/ai-dynamo/containers";

export const ARTIFACTS: Artifact[] = [
  {
    category: "container",
    group: "runtime",
    name: "vllm-runtime",
    description: "vLLM backend runtime",
    meta: "vLLM v0.35.0 · CUDA 13.2 · Python 3.14 · AMD64/ARM64",
    href: `${NGC_C}/vllm-runtime/tags`,
    tags: [
      { label: "1.8.0", clipboard: "nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.8.0" },
      { label: "1.8.0-efa", clipboard: "nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.8.0-efa", variant: "experimental" },
    ],
  },
  {
    category: "container",
    group: "runtime",
    name: "sglang-runtime",
    description: "SGLang backend runtime",
    meta: "SGLang v1.0.0 · CUDA 13.0 · AMD64/ARM64",
    href: `${NGC_C}/sglang-runtime/tags`,
    tags: [
      { label: "1.8.0", clipboard: "nvcr.io/nvidia/ai-dynamo/sglang-runtime:1.8.0" },
      { label: "1.8.0-efa", clipboard: "nvcr.io/nvidia/ai-dynamo/sglang-runtime:1.8.0-efa", variant: "experimental" },
    ],
  },
  {
    category: "container",
    group: "runtime",
    name: "tensorrtllm-runtime",
    description: "TensorRT-LLM backend runtime",
    meta: "TRT-LLM v1.4.0rc5 · CUDA 13.4 · AMD64/ARM64",
    href: `${NGC_C}/tensorrtllm-runtime/tags`,
    tags: [
      { label: "1.8.0", clipboard: "nvcr.io/nvidia/ai-dynamo/tensorrtllm-runtime:1.8.0" },
      { label: "1.8.0-efa", clipboard: "nvcr.io/nvidia/ai-dynamo/tensorrtllm-runtime:1.8.0-efa", variant: "experimental" },
    ],
  },
  {
    category: "container",
    group: "component",
    name: "dynamo-frontend",
    description: "OpenAI-compatible API gateway with Endpoint Prediction Protocol (EPP)",
    meta: "AMD64/ARM64",
    href: `${NGC_C}/dynamo-frontend/tags`,
    tags: [{ label: "1.8.0", clipboard: "nvcr.io/nvidia/ai-dynamo/dynamo-frontend:1.8.0" }],
  },
  {
    category: "container",
    group: "component",
    name: "dynamo-planner",
    description: "Standalone Planner used by Profiler jobs and Planner pods",
    meta: "AMD64/ARM64",
    href: `${NGC_C}/dynamo-planner/tags`,
    tags: [{ label: "1.8.0", clipboard: "nvcr.io/nvidia/ai-dynamo/dynamo-planner:1.8.0" }],
  },
  {
    category: "container",
    group: "component",
    name: "kubernetes-operator",
    description: "Operator that manages Dynamo deployments and CRDs",
    meta: "AMD64/ARM64",
    href: `${NGC_C}/kubernetes-operator/tags`,
    tags: [{ label: "1.8.0", clipboard: "nvcr.io/nvidia/ai-dynamo/kubernetes-operator:1.8.0" }],
  },
  {
    category: "container",
    group: "component",
    name: "dynamo-sidecar",
    description: "Dynamo Sidecar, which runs Dynamo beside SGLang, TensorRT-LLM, Triton Inference Server, or vLLM",
    meta: "CPU-only · AMD64/ARM64",
    href: `${NGC_C}/dynamo-sidecar/tags`,
    tags: [{ label: "1.8.0", clipboard: "nvcr.io/nvidia/ai-dynamo/dynamo-sidecar:1.8.0" }],
  },
  {
    category: "wheel",
    name: "ai-dynamo",
    description: "Main package with backend integrations (vLLM, SGLang, TRT-LLM)",
    meta: "Requires Python 3.11 or later · Linux (glibc v2.28+)",
    href: "https://pypi.org/project/ai-dynamo/1.8.0/",
    tags: [{ label: "uv pip install ai-dynamo==1.8.0", clipboard: "uv pip install ai-dynamo==1.8.0" }],
  },
  {
    category: "wheel",
    name: "ai-dynamo-runtime",
    description: "Core Python bindings for the Dynamo runtime",
    meta: "Requires Python 3.11 or later · Linux (glibc v2.28+)",
    href: "https://pypi.org/project/ai-dynamo-runtime/1.8.0/",
    tags: [
      { label: "uv pip install ai-dynamo-runtime==1.8.0", clipboard: "uv pip install ai-dynamo-runtime==1.8.0" },
    ],
  },
  {
    category: "helm",
    name: "dynamo-platform",
    description: "Platform services (etcd, NATS) and the Dynamo Operator for a Dynamo cluster",
    href: "https://helm.ngc.nvidia.com/nvidia/ai-dynamo/charts/dynamo-platform-1.8.0.tgz",
    tags: [
      {
        label: "helm install · dynamo-platform 1.8.0",
        clipboard:
          "helm install dynamo-platform https://helm.ngc.nvidia.com/nvidia/ai-dynamo/charts/dynamo-platform-1.8.0.tgz",
      },
    ],
  },
  {
    category: "crate",
    name: "dynamo-runtime",
    description: "Dynamo Runtime Library",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-runtime/1.8.0",
    tags: [{ label: "cargo add dynamo-runtime@1.8.0", clipboard: "cargo add dynamo-runtime@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-llm",
    description: "Dynamo LLM Library",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-llm/1.8.0",
    tags: [{ label: "cargo add dynamo-llm@1.8.0", clipboard: "cargo add dynamo-llm@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-protocols",
    description: "Async OpenAI-compatible API client",
    meta: "Independently versioned",
    group: "consumed",
    href: "https://crates.io/crates/dynamo-protocols/10.0.2",
    tags: [{ label: "cargo add dynamo-protocols@10.0.2", clipboard: "cargo add dynamo-protocols@10.0.2" }],
  },
  {
    category: "crate",
    name: "dynamo-async-openai",
    description: "Legacy OpenAI client; use dynamo-protocols",
    meta: "MSRV Rust v1.82 · final release",
    href: "https://crates.io/crates/dynamo-async-openai/1.0.2",
    badge: "Deprecated",
    tags: [{ label: "cargo add dynamo-async-openai@1.0.2", clipboard: "cargo add dynamo-async-openai@1.0.2" }],
  },
  {
    category: "crate",
    name: "dynamo-parsers",
    description: "Protocol parsers (SSE, JSON streaming)",
    meta: "Independently versioned",
    group: "consumed",
    href: "https://crates.io/crates/dynamo-parsers/11.0.16",
    tags: [{ label: "cargo add dynamo-parsers@11.0.16", clipboard: "cargo add dynamo-parsers@11.0.16" }],
  },
  {
    category: "crate",
    name: "dynamo-memory",
    description: "Memory management library for Dynamo",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-memory/1.8.0",
    tags: [{ label: "cargo add dynamo-memory@1.8.0", clipboard: "cargo add dynamo-memory@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-config",
    description: "Configuration management",
    meta: "MSRV Rust v1.82",
    // Not republished for 1.3.0; crates.io tops out at 1.2.1.
    href: "https://crates.io/crates/dynamo-config/1.2.1",
    tags: [{ label: "cargo add dynamo-config@1.2.1", clipboard: "cargo add dynamo-config@1.2.1" }],
  },
  {
    category: "crate",
    name: "dynamo-tokens",
    description: "Token management tools",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-tokens/1.8.0",
    tags: [{ label: "cargo add dynamo-tokens@1.8.0", clipboard: "cargo add dynamo-tokens@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-tokenizers",
    description: "Tokenizer library for LLM inference",
    meta: "Independently versioned",
    group: "consumed",
    href: "https://crates.io/crates/dynamo-tokenizers/4.3.2",
    tags: [{ label: "cargo add dynamo-tokenizers@4.3.2", clipboard: "cargo add dynamo-tokenizers@4.3.2" }],
  },
  {
    category: "crate",
    name: "dynamo-mocker",
    description: "Mock LLM scheduler and KV manager for testing",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-mocker/1.8.0",
    tags: [{ label: "cargo add dynamo-mocker@1.8.0", clipboard: "cargo add dynamo-mocker@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-kv-router",
    description: "KV Router - Radix tree for LLM KV cache routing",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-kv-router/1.8.0",
    tags: [{ label: "cargo add dynamo-kv-router@1.8.0", clipboard: "cargo add dynamo-kv-router@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-kv-hashing",
    description: "Universal Request → PositionalLineageHash contract for KV cache identity across Dynamo (router, frameworks)",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-kv-hashing/1.8.0",
    tags: [{ label: "cargo add dynamo-kv-hashing@1.8.0", clipboard: "cargo add dynamo-kv-hashing@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-data-gen",
    description: "Shared schemas and primitives for Dynamo data generation (e.g. Mooncake replay traces)",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-data-gen/1.8.0",
    tags: [{ label: "cargo add dynamo-data-gen@1.8.0", clipboard: "cargo add dynamo-data-gen@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-rl",
    description: "Dynamo RL worker discovery API",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-rl/1.8.0",
    tags: [{ label: "cargo add dynamo-rl@1.8.0", clipboard: "cargo add dynamo-rl@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-bench",
    description: "Lightweight HTTP benchmarks for Dynamo endpoints",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-bench/1.8.0",
    tags: [{ label: "cargo add dynamo-bench@1.8.0", clipboard: "cargo add dynamo-bench@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-truthy",
    description: "Canonical truthy/falsy boolean flag parsing for Dynamo",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-truthy/1.8.0",
    tags: [{ label: "cargo add dynamo-truthy@1.8.0", clipboard: "cargo add dynamo-truthy@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-renderer",
    description: "Chat-template rendering used by the Dynamo Frontend",
    meta: "Independently versioned",
    group: "consumed",
    href: "https://crates.io/crates/dynamo-renderer/10.7.1",
    tags: [{ label: "cargo add dynamo-renderer@10.7.1", clipboard: "cargo add dynamo-renderer@10.7.1" }],
  },
  {
    category: "crate",
    name: "dynamo-parsers-v2",
    description: "Successor parser line to dynamo-parsers, consumed by the Frontend",
    meta: "Independently versioned",
    group: "consumed",
    href: "https://crates.io/crates/dynamo-parsers-v2/0.11.4",
    tags: [{ label: "cargo add dynamo-parsers-v2@0.11.4", clipboard: "cargo add dynamo-parsers-v2@0.11.4" }],
  },
  {
    category: "crate",
    name: "fastokens",
    description: "Rust BPE tokenizer backend consumed by the Frontend",
    meta: "Independently versioned",
    group: "consumed",
    href: "https://crates.io/crates/fastokens/0.3.4",
    tags: [{ label: "cargo add fastokens@0.3.4", clipboard: "cargo add fastokens@0.3.4" }],
  },
  {
    category: "crate",
    name: "dynamo-admission",
    description: "Admit, hold, or reject now: the Dynamo router's admission stage",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-admission/1.8.0",
    tags: [{ label: "cargo add dynamo-admission@1.8.0", clipboard: "cargo add dynamo-admission@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-backend-common",
    description: "Shared runtime glue for Rust LLM backends: the engine contract, worker and direct hosting, and the connection to an engine.",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-backend-common/1.8.0",
    tags: [{ label: "cargo add dynamo-backend-common@1.8.0", clipboard: "cargo add dynamo-backend-common@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-discovery",
    description: "The Dynamo frontend's model catalog: the model manager, the discovery watcher with WorkerSet admission, and the builder of each WorkerSet's routed pipeline",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-discovery/1.8.0",
    tags: [{ label: "cargo add dynamo-discovery@1.8.0", clipboard: "cargo add dynamo-discovery@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-env-names",
    description: "Names of the environment variables that configure Dynamo",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-env-names/1.8.0",
    tags: [{ label: "cargo add dynamo-env-names@1.8.0", clipboard: "cargo add dynamo-env-names@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-error",
    description: "The semantic error contract Dynamo components classify failures with",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-error/1.8.0",
    tags: [{ label: "cargo add dynamo-error@1.8.0", clipboard: "cargo add dynamo-error@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-fpm",
    description: "Forward Pass Metrics (FPM) relay and direct publisher for Dynamo workers and the mocker engine",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-fpm/1.8.0",
    tags: [{ label: "cargo add dynamo-fpm@1.8.0", clipboard: "cargo add dynamo-fpm@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-frontend-protocols",
    description: "Request and response protocols of the Dynamo frontend and the messages it exchanges with workers",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-frontend-protocols/1.8.0",
    tags: [{ label: "cargo add dynamo-frontend-protocols@1.8.0", clipboard: "cargo add dynamo-frontend-protocols@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-generate-format",
    description: "The contract an engine-native /generate format implements for the Dynamo frontend, and the registry the frontend selects one from",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-generate-format/1.8.0",
    tags: [{ label: "cargo add dynamo-generate-format@1.8.0", clipboard: "cargo add dynamo-generate-format@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-generate-format-catalog",
    description: "Default build-time /generate format catalog for Dynamo",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-generate-format-catalog/1.8.0",
    tags: [{ label: "cargo add dynamo-generate-format-catalog@1.8.0", clipboard: "cargo add dynamo-generate-format-catalog@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-global-common",
    description: "Types shared by the Global Router components",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-global-common/1.8.0",
    tags: [{ label: "cargo add dynamo-global-common@1.8.0", clipboard: "cargo add dynamo-global-common@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-global-discovery-client",
    description: "HTTP client for the Global Router's Global Discovery Service",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-global-discovery-client/1.8.0",
    tags: [{ label: "cargo add dynamo-global-discovery-client@1.8.0", clipboard: "cargo add dynamo-global-discovery-client@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-global-discovery-service",
    description: "Pool discovery for the Global Router, served over HTTP",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-global-discovery-service/1.8.0",
    tags: [{ label: "cargo add dynamo-global-discovery-service@1.8.0", clipboard: "cargo add dynamo-global-discovery-service@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-global-frontend",
    description: "Global Frontend: serves the OpenAI API and forwards each request to a pool frontend",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-global-frontend/1.8.0",
    tags: [{ label: "cargo add dynamo-global-frontend@1.8.0", clipboard: "cargo add dynamo-global-frontend@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-global-router",
    description: "Pool selection for the Global Router",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-global-router/1.8.0",
    tags: [{ label: "cargo add dynamo-global-router@1.8.0", clipboard: "cargo add dynamo-global-router@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-global-router-store-dynamodb",
    description: "DynamoDB persistence for Global Router session affinity",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-global-router-store-dynamodb/1.8.0",
    tags: [{ label: "cargo add dynamo-global-router-store-dynamodb@1.8.0", clipboard: "cargo add dynamo-global-router-store-dynamodb@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-global-view-broadcaster",
    description: "Fan out Pool Relay views to Global Router replicas",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-global-view-broadcaster/1.8.0",
    tags: [{ label: "cargo add dynamo-global-view-broadcaster@1.8.0", clipboard: "cargo add dynamo-global-view-broadcaster@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-global-view-receiver",
    description: "Per-pool state received from Pool Relay replicas",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-global-view-receiver/1.8.0",
    tags: [{ label: "cargo add dynamo-global-view-receiver@1.8.0", clipboard: "cargo add dynamo-global-view-receiver@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-http-server",
    description: "Plane-independent production HTTP server for Dynamo services",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-http-server/1.8.0",
    tags: [{ label: "cargo add dynamo-http-server@1.8.0", clipboard: "cargo add dynamo-http-server@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-kv-events",
    description: "KV cache event types, the engine ZMQ codec, and the replay cursor shared by Dynamo publishers and the router",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-kv-events/1.8.0",
    tags: [{ label: "cargo add dynamo-kv-events@1.8.0", clipboard: "cargo add dynamo-kv-events@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-kv-hints",
    description: "KV transfer hints the router hands engines: the wire, the source choice, and the worker transfer keys",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-kv-hints/1.8.0",
    tags: [{ label: "cargo add dynamo-kv-hints@1.8.0", clipboard: "cargo add dynamo-kv-hints@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-kv-indexer",
    description: "KV events in, prefix knowledge out: the Dynamo router's KV indexer stage",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-kv-indexer/1.8.0",
    tags: [{ label: "cargo add dynamo-kv-indexer@1.8.0", clipboard: "cargo add dynamo-kv-indexer@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-kv-state-agent",
    description: "The KV state agent: per-slot agents that turn an engine's raw KV events into router events, the standalone host that multiplexes them, and the worker-side owner of the attachment intents",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-kv-state-agent/1.8.0",
    tags: [{ label: "cargo add dynamo-kv-state-agent@1.8.0", clipboard: "cargo add dynamo-kv-state-agent@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-lora",
    description: "LoRA identity, placement, allocation, and adapter sources",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-lora/1.8.0",
    tags: [{ label: "cargo add dynamo-lora@1.8.0", clipboard: "cargo add dynamo-lora@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-lpx",
    description: "Dynamo's LPX integration: the engine for the LPX engines' OpenEngine gRPC servers.",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-lpx/1.8.0",
    tags: [{ label: "cargo add dynamo-lpx@1.8.0", clipboard: "cargo add dynamo-lpx@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-lpx-sidecar",
    description: "Dynamo LPX sidecar: hosts the LPX engine from dynamo-lpx in a Dynamo worker.",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-lpx-sidecar/1.8.0",
    tags: [{ label: "cargo add dynamo-lpx-sidecar@1.8.0", clipboard: "cargo add dynamo-lpx-sidecar@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-metrics",
    description: "Prometheus metric names, the hierarchical registry and the frontend request metrics Dynamo components share",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-metrics/1.8.0",
    tags: [{ label: "cargo add dynamo-metrics@1.8.0", clipboard: "cargo add dynamo-metrics@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-mocker-engine",
    description: "Serves a dynamo-mocker scheduler as a token engine on the Dynamo runtime: KV events, forward-pass and native engine metrics, and the prefill/decode handoff",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-mocker-engine/1.8.0",
    tags: [{ label: "cargo add dynamo-mocker-engine@1.8.0", clipboard: "cargo add dynamo-mocker-engine@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-model-card",
    description: "Model deployment card, runtime config, local model and the configuration they carry",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-model-card/1.8.0",
    tags: [{ label: "cargo add dynamo-model-card@1.8.0", clipboard: "cargo add dynamo-model-card@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-pool-relay",
    description: "The Dynamo Pool Relay: endpoint-local CKF pools, pool identity and topology, serving load, and the gRPC stream a global router reads",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-pool-relay/1.8.0",
    tags: [{ label: "cargo add dynamo-pool-relay@1.8.0", clipboard: "cargo add dynamo-pool-relay@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-preprocessor",
    description: "Preprocessor and detokenizer stages of the Dynamo frontend pipeline",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-preprocessor/1.8.0",
    tags: [{ label: "cargo add dynamo-preprocessor@1.8.0", clipboard: "cargo add dynamo-preprocessor@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-router-host",
    description: "The Dynamo router's request path: KvRouter, RoutingHost, the prefill and encode hops, session affinity and request migration around the selection core",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-router-host/1.8.0",
    tags: [{ label: "cargo add dynamo-router-host@1.8.0", clipboard: "cargo add dynamo-router-host@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-router-policies",
    description: "Router plugins shipped with Dynamo",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-router-policies/1.8.0",
    tags: [{ label: "cargo add dynamo-router-policies@1.8.0", clipboard: "cargo add dynamo-router-policies@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-router-protocol",
    description: "Identities and worker-facing wire vocabulary shared by the Dynamo router crates",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-router-protocol/1.8.0",
    tags: [{ label: "cargo add dynamo-router-protocol@1.8.0", clipboard: "cargo add dynamo-router-protocol@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-scheduler",
    description: "Dynamo router scheduler kernel: runs the routing stages atomically for one request",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-scheduler/1.8.0",
    tags: [{ label: "cargo add dynamo-scheduler@1.8.0", clipboard: "cargo add dynamo-scheduler@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-session-affinity",
    description: "Session bindings in, constraints out: the Dynamo router's session affinity stage",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-session-affinity/1.8.0",
    tags: [{ label: "cargo add dynamo-session-affinity@1.8.0", clipboard: "cargo add dynamo-session-affinity@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-sglang",
    description: "Dynamo's SGLang integration: the engine for SGLang's native gRPC server and the SGLang /generate format.",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-sglang/1.8.0",
    tags: [{ label: "cargo add dynamo-sglang@1.8.0", clipboard: "cargo add dynamo-sglang@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-sglang-mocker",
    description: "Mocker-backed implementation of SGLang's native gRPC API",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-sglang-mocker/1.8.0",
    tags: [{ label: "cargo add dynamo-sglang-mocker@1.8.0", clipboard: "cargo add dynamo-sglang-mocker@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-sglang-sidecar",
    description: "Dynamo SGLang sidecar: hosts the SGLang engine from dynamo-sglang in a Dynamo worker.",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-sglang-sidecar/1.8.0",
    tags: [{ label: "cargo add dynamo-sglang-sidecar@1.8.0", clipboard: "cargo add dynamo-sglang-sidecar@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-sidecar-common",
    description: "Command line and runner shared by Dynamo sidecars",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-sidecar-common/1.8.0",
    tags: [{ label: "cargo add dynamo-sidecar-common@1.8.0", clipboard: "cargo add dynamo-sidecar-common@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-slot-tracker",
    description: "Bookings per rank in, load and fullness per request out: the Dynamo router's slot tracker stage",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-slot-tracker/1.8.0",
    tags: [{ label: "cargo add dynamo-slot-tracker@1.8.0", clipboard: "cargo add dynamo-slot-tracker@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-state-sync",
    description: "Keeps a Dynamo router's view of its workers up to date: KV index ingest and recovery, slot-tracker replica sync, worker load, and KV event-source membership",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-state-sync/1.8.0",
    tags: [{ label: "cargo add dynamo-state-sync@1.8.0", clipboard: "cargo add dynamo-state-sync@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-telemetry",
    description: "Request trace, forward-pass metrics trace and stream recorders, with the sinks that write their records",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-telemetry/1.8.0",
    tags: [{ label: "cargo add dynamo-telemetry@1.8.0", clipboard: "cargo add dynamo-telemetry@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-triton",
    description: "Dynamo's NVIDIA Triton Inference Server integration: engines for Triton's KServe v2 gRPC and HTTP APIs.",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-triton/1.8.0",
    tags: [{ label: "cargo add dynamo-triton@1.8.0", clipboard: "cargo add dynamo-triton@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-triton-mocker",
    description: "Minimal KServe v2 gRPC mocker used by the Dynamo Triton sidecar tests",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-triton-mocker/1.8.0",
    tags: [{ label: "cargo add dynamo-triton-mocker@1.8.0", clipboard: "cargo add dynamo-triton-mocker@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-triton-sidecar",
    description: "Dynamo Triton sidecar: hosts the Triton engines from dynamo-triton in Dynamo workers.",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-triton-sidecar/1.8.0",
    tags: [{ label: "cargo add dynamo-triton-sidecar@1.8.0", clipboard: "cargo add dynamo-triton-sidecar@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-trtllm",
    description: "Dynamo's TensorRT-LLM integration: the engine for TensorRT-LLM's OpenEngine gRPC server.",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-trtllm/1.8.0",
    tags: [{ label: "cargo add dynamo-trtllm@1.8.0", clipboard: "cargo add dynamo-trtllm@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-trtllm-mocker",
    description: "Mocker-backed implementation of TensorRT-LLM's OpenEngine gRPC API",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-trtllm-mocker/1.8.0",
    tags: [{ label: "cargo add dynamo-trtllm-mocker@1.8.0", clipboard: "cargo add dynamo-trtllm-mocker@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-trtllm-sidecar",
    description: "Dynamo TensorRT-LLM sidecar: hosts the TensorRT-LLM engine from dynamo-trtllm in a Dynamo worker.",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-trtllm-sidecar/1.8.0",
    tags: [{ label: "cargo add dynamo-trtllm-sidecar@1.8.0", clipboard: "cargo add dynamo-trtllm-sidecar@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-vllm",
    description: "Dynamo's vLLM integration: the engine for vLLM's native gRPC server and the vLLM /generate format.",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-vllm/1.8.0",
    tags: [{ label: "cargo add dynamo-vllm@1.8.0", clipboard: "cargo add dynamo-vllm@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-vllm-mocker",
    description: "Mocker-backed implementation of vLLM's native gRPC API",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-vllm-mocker/1.8.0",
    tags: [{ label: "cargo add dynamo-vllm-mocker@1.8.0", clipboard: "cargo add dynamo-vllm-mocker@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-vllm-sidecar",
    description: "Dynamo vLLM sidecar: hosts the vLLM engine from dynamo-vllm in a Dynamo worker.",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-vllm-sidecar/1.8.0",
    tags: [{ label: "cargo add dynamo-vllm-sidecar@1.8.0", clipboard: "cargo add dynamo-vllm-sidecar@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-worker-selection",
    description: "Candidate rows in, a pick out: the Dynamo router's worker selection stage",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-worker-selection/1.8.0",
    tags: [{ label: "cargo add dynamo-worker-selection@1.8.0", clipboard: "cargo add dynamo-worker-selection@1.8.0" }],
  },
  {
    category: "crate",
    name: "dynamo-worker-selection-policy-catalog",
    description: "Default build-time worker-selection policy catalog for Dynamo",
    meta: "Rust workspace crate",
    href: "https://crates.io/crates/dynamo-worker-selection-policy-catalog/1.8.0",
    tags: [{ label: "cargo add dynamo-worker-selection-policy-catalog@1.8.0", clipboard: "cargo add dynamo-worker-selection-policy-catalog@1.8.0" }],
  },
  {
    category: "crate",
    name: "aisim-core",
    description: "Inference performance simulation",
    meta: "Independently versioned",
    group: "consumed",
    href: "https://crates.io/crates/aisim-core/0.15.0",
    tags: [{ label: "cargo add aisim-core@0.15.0", clipboard: "cargo add aisim-core@0.15.0" }],
  },
  {
    category: "crate",
    name: "openengine",
    description: "TensorRT-LLM OpenEngine protocol",
    meta: "Independently versioned",
    group: "consumed",
    href: "https://crates.io/crates/openengine/0.2.2",
    tags: [{ label: "cargo add openengine@0.2.2", clipboard: "cargo add openengine@0.2.2" }],
  },
  {
    category: "crate",
    name: "dynamo-decisions",
    description: "Request routing decisions",
    meta: "Independently versioned",
    group: "consumed",
    href: "https://crates.io/crates/dynamo-decisions/0.1.2",
    tags: [{ label: "cargo add dynamo-decisions@0.1.2", clipboard: "cargo add dynamo-decisions@0.1.2" }],
  },
  {
    category: "crate",
    name: "dynamo-multimodal",
    description: "Multimodal input planning",
    meta: "Independently versioned",
    group: "consumed",
    href: "https://crates.io/crates/dynamo-multimodal/0.2.28",
    tags: [{ label: "cargo add dynamo-multimodal@0.2.28", clipboard: "cargo add dynamo-multimodal@0.2.28" }],
  },
  {
    category: "crate",
    name: "dynamo-structural-tag",
    description: "Structural tags for constrained generation",
    meta: "Independently versioned",
    group: "consumed",
    href: "https://crates.io/crates/dynamo-structural-tag/0.1.3",
    tags: [{ label: "cargo add dynamo-structural-tag@0.1.3", clipboard: "cargo add dynamo-structural-tag@0.1.3" }],
  },
  {
    category: "crate",
    name: "sglang-api-types",
    description: "SGLang Rust server API types",
    meta: "Independently versioned",
    group: "consumed",
    href: "https://crates.io/crates/sglang-api-types/0.1.1",
    tags: [{ label: "cargo add sglang-api-types@0.1.1", clipboard: "cargo add sglang-api-types@0.1.1" }],
  },
  {
    category: "crate",
    name: "vllm-proto",
    description: "vLLM gRPC protocol",
    meta: "Independently versioned",
    group: "consumed",
    href: "https://crates.io/crates/vllm-proto/0.6.0",
    tags: [{ label: "cargo add vllm-proto@0.6.0", clipboard: "cargo add vllm-proto@0.6.0" }],
  },
  {
    category: "crate",
    name: "nixl-sys",
    description: "Rust bindings to NIXL",
    meta: "Independently versioned",
    group: "consumed",
    href: "https://crates.io/crates/nixl-sys/1.5.2",
    tags: [{ label: "cargo add nixl-sys@1.5.2", clipboard: "cargo add nixl-sys@1.5.2" }],
  },
  {
    category: "crate",
    name: "velo",
    description: "Response transport",
    meta: "Independently versioned",
    group: "consumed",
    href: "https://crates.io/crates/velo/0.22.1",
    tags: [{ label: "cargo add velo@0.22.1", clipboard: "cargo add velo@0.22.1" }],
  },
  {
    category: "crate",
    name: "modelexpress-client",
    description: "ModelExpress download client",
    meta: "Independently versioned",
    group: "consumed",
    href: "https://crates.io/crates/modelexpress-client/0.9.0",
    tags: [{ label: "cargo add modelexpress-client@0.9.0", clipboard: "cargo add modelexpress-client@0.9.0" }],
  },
  {
    category: "crate",
    name: "modelexpress-common",
    description: "Shared ModelExpress types",
    meta: "Independently versioned",
    group: "consumed",
    href: "https://crates.io/crates/modelexpress-common/0.9.0",
    tags: [{ label: "cargo add modelexpress-common@0.9.0", clipboard: "cargo add modelexpress-common@0.9.0" }],
  },
];

export type GaPath = "promoted" | "dev-only" | "recipe-in-ga" | "superseded";

export interface Coverage {
  images: boolean;
  wheels: boolean;
  helm: boolean;
  crates: boolean;
}

export interface ModelEaBuild {
  model: string;
  tag: string;
  releaseLine: string;
  runtimes: string[];
  shipped: string;
  gaPath: GaPath;
  gaLabel: string;
  statusLine: string;
  recipeLabel?: string;
  recipeHref?: string;
  github?: string;
  coverage: Coverage;
}

const MODEL_COVERAGE: Coverage = { images: true, wheels: false, helm: false, crates: false };

// The shared early access reference links to current dev recipes across versions.
export const MODEL_EA_BUILDS: ModelEaBuild[] = [
  {
    model: "Nemotron-3.5-Decision-8B",
    tag: "1.7.1-nemotron-3.5-decision-8b-post.1",
    releaseLine: "v1.7.1",
    runtimes: ["vllm-runtime"],
    shipped: "Dec 15, 2026",
    gaPath: "dev-only",
    gaLabel: "Dev-only",
    statusLine: "Runs on amd64 and arm64 with CUDA 13.2 and Python 3.14. The recipes use NVFP4 on GB300 and RTX PRO 6000, and BF16 on H100.",
    recipeLabel: "Nemotron-3.5-Decision-8B recipe",
    recipeHref: "/dynamo/dev/recipes/nemotron-3-5-decision",
    github: `${GH}v1.7.1-nemotron-3.5-decision-8b-post.1`,
    coverage: MODEL_COVERAGE,
  },
  {
    model: "Inkling-2-Mini",
    tag: "1.8.0-inkling-2-mini-dev.1",
    releaseLine: "v1.8.0",
    runtimes: ["sglang-runtime"],
    shipped: "Dec 14, 2026",
    gaPath: "dev-only",
    gaLabel: "Dev-only",
    statusLine: "Runs on amd64 and arm64 with CUDA 13.0. The arm64 image also includes the CUDA 13.4 toolkit. The B200 and VR200 recipes support aggregated serving or one prefill worker and one decode worker (1P1D).",
    recipeLabel: "Inkling-2-Mini recipe",
    recipeHref: "/dynamo/dev/recipes/inkling-2-mini",
    github: `${GH}v1.8.0-inkling-2-mini-dev.1`,
    coverage: MODEL_COVERAGE,
  },
  {
    model: "Qwen4-35B-A3B",
    tag: "1.8.0-qwen4-35B-dev.1",
    releaseLine: "v1.8.0",
    runtimes: ["vllm-runtime"],
    shipped: "Dec 4, 2026",
    gaPath: "dev-only",
    gaLabel: "Dev-only · amd64",
    statusLine: "The amd64-only image includes CUDA 13.2.1 and Python 3.14. The recipe serves the model on B200 in aggregated mode.",
    recipeLabel: "Qwen4-35B-A3B recipe",
    recipeHref: "/dynamo/dev/recipes/qwen4-35b-a3b",
    github: `${GH}v1.8.0-qwen4-35B-dev.1`,
    coverage: MODEL_COVERAGE,
  },
  {
    model: "Ergo",
    tag: "1.8.0-ergo-dev.1",
    releaseLine: "v1.8.0",
    runtimes: ["sglang-runtime"],
    shipped: "Dec 4, 2026",
    gaPath: "dev-only",
    gaLabel: "Dev-only",
    statusLine: "Runs on amd64 and arm64 with CUDA 13.0 and Python 3.12. The GB300 and B200 recipes support text-only serving in aggregated or 1P1D mode.",
    recipeLabel: "Ergo recipe",
    recipeHref: "/dynamo/dev/recipes/ergo",
    github: `${GH}v1.8.0-ergo-dev.1`,
    coverage: MODEL_COVERAGE,
  },
  {
    model: "Kimi-K3",
    tag: "1.7.0-kimi-k3-post.1",
    releaseLine: "v1.7.0",
    runtimes: ["sglang-runtime"],
    shipped: "Dec 2, 2026",
    gaPath: "dev-only",
    gaLabel: "Dev-only",
    statusLine: "Published multi-arch SGLang image (amd64 + arm64). The Kimi-K3 SGLang recipes on GB300 pin this image. GB200 stays on 1.5.0-kimi-k3-dev.1.",
    recipeLabel: "Kimi-K3 recipe",
    recipeHref: "/dynamo/dev/recipes/kimi-k3",
    github: `${GH}v1.7.0-kimi-k3-post.1`,
    coverage: MODEL_COVERAGE,
  },
  {
    model: "Kimi-K3.1-Pro",
    tag: "1.7.0-kimi-k3.1-pro-dev.1",
    releaseLine: "v1.7.0",
    runtimes: ["vllm-runtime", "sglang-runtime"],
    shipped: "Nov 6, 2026",
    gaPath: "dev-only",
    gaLabel: "Dev-only",
    statusLine: "One tag on both runtimes: vLLM for GB300, B200, and VR200 and SGLang for GB300 (functional only). The recipes pin this image.",
    recipeLabel: "Kimi-K3.1-Pro recipe",
    recipeHref: "/dynamo/dev/recipes/kimi-k3-1-pro",
    github: `${GH}v1.7.0-kimi-k3.1-pro-dev.1`,
    coverage: MODEL_COVERAGE,
  },
  {
    model: "Mistral-Large-4",
    tag: "1.7.0-mistral-large-4-dev.1-post.1",
    releaseLine: "v1.7.0",
    runtimes: ["vllm-runtime"],
    shipped: "Nov 5, 2026",
    gaPath: "dev-only",
    gaLabel: "Dev-only · amd64",
    statusLine:
      "amd64-only companion to 1.7.0-mistral-large-4-dev.1, which is arm64-only. It does not supersede that build; use the one that matches your host architecture.",
    recipeLabel: "Mistral-Large-4 recipe",
    recipeHref: "/dynamo/dev/recipes/mistral-large-4",
    coverage: MODEL_COVERAGE,
  },
  {
    model: "Mistral-Large-4",
    tag: "1.7.0-mistral-large-4-dev.1",
    releaseLine: "v1.7.0",
    runtimes: ["vllm-runtime"],
    shipped: "Nov 2, 2026",
    gaPath: "dev-only",
    gaLabel: "Dev-only · arm64",
    statusLine:
      "arm64-only build; the amd64 build is 1.7.0-mistral-large-4-dev.1-post.1. Carries mistral-common 1.13.0 (needed for the checkpoint's reasoning-effort levels) and, for Vera Rubin, the sm_107 FlashInfer MoE and sparse-indexer kernels. All recipes run it with runtimeVersionOverride 1.6.0.",
    recipeLabel: "Mistral-Large-4 recipe",
    recipeHref: "/dynamo/dev/recipes/mistral-large-4",
    github: `${GH}v1.7.0-mistral-large-4-dev.1`,
    coverage: MODEL_COVERAGE,
  },
  {
    model: "DeepSeek-V4.1-Flash",
    tag: "1.6.0-deepseek-v4.1-flash-dev.2-post.1",
    releaseLine: "v1.6.0",
    runtimes: ["vllm-runtime"],
    shipped: "Nov 5, 2026",
    gaPath: "dev-only",
    gaLabel: "Dev-only",
    statusLine: "Current vLLM image for the DeepSeek-V4.1-Flash recipes on B200, GB200, and H200 (aggregated and disaggregated).",
    recipeLabel: "DeepSeek-V4.1-Flash recipe",
    recipeHref: "/dynamo/dev/recipes/deepseek-v4-1-flash",
    github: `${GH}v1.6.0-deepseek-v4.1-flash-dev.2-post.1`,
    coverage: MODEL_COVERAGE,
  },
  {
    model: "MiniMax-M3.1-Flash",
    tag: "1.6.0-minimax-m3.1-flash-dev.1",
    releaseLine: "v1.6.0",
    runtimes: ["vllm-runtime", "sglang-runtime", "tensorrtllm-runtime"],
    shipped: "Oct 24, 2026",
    gaPath: "dev-only",
    gaLabel: "Dev-only",
    statusLine: "One tag on all three runtimes; the MiniMax-M3.1 recipes pin this image.",
    recipeLabel: "MiniMax-M3.1 recipe",
    recipeHref: "/dynamo/dev/recipes/minimax-m3-1",
    github: `${GH}v1.6.0-minimax-m3.1-flash-dev.1`,
    coverage: MODEL_COVERAGE,
  },
  {
    model: "Muse-Spark-Open",
    tag: "1.6.0-muse-spark-open-dev.1",
    releaseLine: "v1.6.0",
    runtimes: ["vllm-runtime", "sglang-runtime", "tensorrtllm-runtime"],
    shipped: "Oct 20, 2026",
    gaPath: "dev-only",
    gaLabel: "Dev-only",
    statusLine: "One tag on all three runtimes; the Muse-Spark-Open agentic recipes on GB200 and GB300 pin this image.",
    recipeLabel: "Muse-Spark-Open recipe",
    recipeHref: "/dynamo/dev/recipes/Muse-Spark-Open",
    github: `${GH}v1.6.0-muse-spark-open-dev.1`,
    coverage: MODEL_COVERAGE,
  },
  {
    model: "Beam-1.0-501B",
    tag: "1.6.0-beam-1.0-501b-dev.1",
    releaseLine: "v1.6.0",
    runtimes: ["vllm-runtime", "sglang-runtime"],
    shipped: "Oct 19, 2026",
    gaPath: "dev-only",
    gaLabel: "Dev-only",
    statusLine: "One tag on both runtimes; the Beam-1.0-501B recipes on H200, B200, B300, GB200, and GB300 pin this image.",
    recipeLabel: "Beam-1.0-501B recipe",
    recipeHref: "/dynamo/dev/recipes/beam-1-0-501b",
    github: `${GH}v1.6.0-beam-1.0-501b-dev.1`,
    coverage: MODEL_COVERAGE,
  },
  {
    model: "Nemotron-3.5-Super-VL",
    tag: "1.6.0-nemotron-3.5-super-vl-dev.1",
    releaseLine: "v1.6.0",
    runtimes: ["vllm-runtime", "tensorrtllm-runtime"],
    shipped: "Oct 15, 2026",
    gaPath: "dev-only",
    gaLabel: "Dev-only",
    statusLine: "vLLM recipes cover H100 through VR200. TensorRT-LLM recipes cover B200. The certified B200 vLLM targets pin Enterprise 1.7.1. The other targets pin this image.",
    recipeLabel: "Nemotron 3.5 Super VL recipe",
    recipeHref: "/dynamo/dev/recipes/nemotron-3-5-super-vl",
    github: `${GH}v1.6.0-nemotron-3.5-super-vl-dev.1`,
    coverage: MODEL_COVERAGE,
  },
  {
    model: "GLM-5.3-Flash",
    tag: "1.6.0-glm-5.3-flash-dev.1",
    releaseLine: "v1.6.0",
    runtimes: ["sglang-runtime"],
    shipped: "Oct 14, 2026",
    gaPath: "dev-only",
    gaLabel: "Dev-only",
    statusLine: "SGLang image for the GLM-5.3-Flash recipes on B200 and GB200; the vLLM recipes do not use this image.",
    recipeLabel: "GLM-5.3-Flash recipe",
    recipeHref: "/dynamo/dev/recipes/glm-5-3-flash",
    github: `${GH}v1.6.0-glm-5.3-flash-dev.1`,
    coverage: MODEL_COVERAGE,
  },
  {
    model: "MiniMax-M3",
    tag: "1.6.0-minimax-m3-dev.1",
    releaseLine: "v1.6.0",
    runtimes: ["vllm-runtime"],
    shipped: "Oct 9, 2026",
    gaPath: "dev-only",
    gaLabel: "Dev-only",
    statusLine: "vLLM image for the MiniMax-M3 agentic recipes on GB200 (aggregated and disaggregated).",
    recipeLabel: "MiniMax-M3 recipe",
    recipeHref: "/dynamo/dev/recipes/minimax-m3",
    github: `${GH}v1.6.0-minimax-m3-dev.1`,
    coverage: MODEL_COVERAGE,
  },
  {
    model: "DeepSeek-V4.1-Flash",
    tag: "1.6.0-deepseek-v4.1-flash-dev.2",
    releaseLine: "v1.6.0",
    runtimes: ["vllm-runtime"],
    shipped: "Oct 8, 2026",
    gaPath: "superseded",
    gaLabel: "Superseded by dev.2-post.1",
    statusLine: "The vLLM recipes now pin 1.6.0-deepseek-v4.1-flash-dev.2-post.1.",
    recipeLabel: "DeepSeek-V4.1-Flash recipe",
    recipeHref: "/dynamo/dev/recipes/deepseek-v4-1-flash",
    github: `${GH}v1.6.0-deepseek-v4.1-flash-dev.2`,
    coverage: MODEL_COVERAGE,
  },
  {
    model: "DeepSeek-V4.1-Flash",
    tag: "1.6.0-deepseek-v4.1-flash-dev.1",
    releaseLine: "v1.6.0",
    runtimes: ["sglang-runtime"],
    shipped: "Sep 12, 2026",
    gaPath: "dev-only",
    gaLabel: "Dev-only",
    statusLine: "SGLang image for the DeepSeek-V4.1-Flash GB200 recipes; the vLLM recipes use a later build.",
    recipeLabel: "DeepSeek-V4.1-Flash recipe",
    recipeHref: "/dynamo/dev/recipes/deepseek-v4-1-flash",
    github: `${GH}v1.6.0-deepseek-v4.1-flash-dev.1`,
    coverage: MODEL_COVERAGE,
  },
  {
    model: "Kimi-K3",
    tag: "1.5.1-kimi-k3-post.1",
    releaseLine: "v1.5.1",
    runtimes: ["sglang-runtime"],
    shipped: "Oct 8, 2026",
    gaPath: "superseded",
    gaLabel: "Superseded by 1.7.0-kimi-k3-post.1",
    statusLine: "Historical multi-arch SGLang image (amd64 + arm64). The Kimi-K3 SGLang recipes on GB300 now pin 1.7.0-kimi-k3-post.1.",
    recipeLabel: "Kimi-K3 recipe",
    recipeHref: "/dynamo/dev/recipes/kimi-k3",
    github: `${GH}v1.5.1-kimi-k3-post.1`,
    coverage: MODEL_COVERAGE,
  },
  {
    model: "Motif-3",
    tag: "1.5.0-motif-3-dev.2",
    releaseLine: "v1.5.0",
    runtimes: ["vllm-runtime"],
    shipped: "Oct 14, 2026",
    gaPath: "dev-only",
    gaLabel: "Dev-only",
    statusLine: "Current vLLM image for the experimental Motif-3 NVFP4 recipes on B200.",
    recipeLabel: "Motif-3 NVFP4 recipe",
    recipeHref: "/dynamo/dev/recipes/motif-3",
    github: `${GH}v1.5.0-motif-3-dev.2`,
    coverage: MODEL_COVERAGE,
  },
  {
    model: "Motif-3",
    tag: "1.5.0-motif-3-dev.1",
    releaseLine: "v1.5.0",
    runtimes: ["vllm-runtime"],
    shipped: "Oct 1, 2026",
    gaPath: "superseded",
    gaLabel: "Superseded by dev.2",
    statusLine: "The Motif-3 recipes now pin 1.5.0-motif-3-dev.2.",
    recipeLabel: "Motif-3 NVFP4 recipe",
    recipeHref: "/dynamo/dev/recipes/motif-3",
    github: `${GH}v1.5.0-motif-3-dev.1`,
    coverage: MODEL_COVERAGE,
  },
  {
    model: "Kimi-K3",
    tag: "1.5.0-kimi-k3-dev.1",
    releaseLine: "v1.5.0",
    runtimes: ["vllm-runtime", "sglang-runtime"],
    shipped: "Sep 9, 2026",
    gaPath: "dev-only",
    gaLabel: "Dev-only",
    statusLine: "One tag on both runtimes: vLLM for H200, GB200, and GB300 and SGLang for GB200. SGLang on GB300 uses 1.7.0-kimi-k3-post.1.",
    recipeLabel: "Kimi-K3 recipe",
    recipeHref: "/dynamo/dev/recipes/kimi-k3",
    github: `${GH}v1.5.0-kimi-k3-dev.1`,
    coverage: MODEL_COVERAGE,
  },
  {
    model: "DeepSeek-V4-Pro-0813",
    tag: "1.5.0-deepseek-v4-pro-0813-dev.1",
    releaseLine: "v1.5.0",
    runtimes: ["vllm-runtime"],
    shipped: "Sep 4, 2026",
    gaPath: "dev-only",
    gaLabel: "Dev-only",
    statusLine: "vLLM image for the DeepSeek-V4-Pro-0813 GB200 recipes (aggregated and disaggregated).",
    recipeLabel: "DeepSeek-V4-Pro-0813 recipe",
    recipeHref: "/dynamo/dev/recipes/deepseek-v4-pro-0813",
    github: `${GH}v1.5.0-deepseek-v4-pro-0813-dev.1`,
    coverage: MODEL_COVERAGE,
  },
  {
    model: "Gemma-4-31B",
    tag: "1.5.0-gemma-4-31b-dev.1",
    releaseLine: "v1.5.0",
    runtimes: ["tensorrtllm-runtime"],
    shipped: "Sep 3, 2026",
    gaPath: "dev-only",
    gaLabel: "Dev-only",
    statusLine: "TensorRT-LLM image for the Gemma-4-31B agentic recipes on B200, GB200, and H200.",
    recipeLabel: "Gemma-4-31B recipe",
    recipeHref: "/dynamo/dev/recipes/gemma-4-31b",
    github: `${GH}v1.5.0-gemma-4-31b-dev.1`,
    coverage: MODEL_COVERAGE,
  },
  {
    model: "Inkling",
    tag: "1.5.0-inkling-dev.1",
    releaseLine: "v1.5.0",
    runtimes: ["vllm-runtime"],
    shipped: "Sep 3, 2026",
    gaPath: "dev-only",
    gaLabel: "Dev-only · v1.5.0 line",
    statusLine: "vLLM image for the Inkling GB300 agentic recipes; the SGLang recipes stay on the v1.4.0 build below.",
    recipeLabel: "Inkling recipe",
    recipeHref: "/dynamo/dev/recipes/inkling",
    github: `${GH}v1.5.0-inkling-dev.1`,
    coverage: MODEL_COVERAGE,
  },
  {
    model: "Nemotron-3.5-Lightning",
    tag: "1.5.0-nemotron-3.5-lightning-dev.1",
    releaseLine: "v1.5.0",
    runtimes: ["vllm-runtime", "tensorrtllm-runtime"],
    shipped: "Aug 11, 2026",
    gaPath: "dev-only",
    gaLabel: "Dev-only",
    statusLine: "One tag on both runtimes; the Nemotron 3.5 Lightning recipes pin this image.",
    recipeLabel: "Nemotron 3.5 Lightning recipe",
    recipeHref: "/dynamo/dev/recipes/nemotron-3-5-lightning",
    github: `${GH}v1.5.0-nemotron-3.5-lightning-dev.1`,
    coverage: MODEL_COVERAGE,
  },
  {
    model: "K-EXAONE 2.0",
    tag: "1.4.1-k-exaone-2.0-750b-post.1",
    releaseLine: "v1.4.1",
    runtimes: ["vllm-runtime"],
    shipped: "Sep 17, 2026",
    gaPath: "dev-only",
    gaLabel: "Dev-only",
    statusLine: "Post-release vLLM image on the v1.4.1 line for the K-EXAONE 2.0 B200 recipes.",
    recipeLabel: "K-EXAONE 2.0 recipe",
    recipeHref: "/dynamo/dev/recipes/k-exaone-2",
    github: `${GH}v1.4.1-k-exaone-2.0-750b-post.1`,
    coverage: MODEL_COVERAGE,
  },
  {
    model: "Solar Open2 250B",
    tag: "1.4.1-solar-open2-250b-post.1",
    releaseLine: "v1.4.1",
    runtimes: ["vllm-runtime"],
    shipped: "Sep 16, 2026",
    gaPath: "dev-only",
    gaLabel: "Dev-only",
    statusLine: "Post-release vLLM image on the v1.4.1 line for the Solar Open2 250B B200 recipes.",
    recipeLabel: "Solar Open2 250B recipe",
    recipeHref: "/dynamo/dev/recipes/solar-open2-250b",
    github: `${GH}v1.4.1-solar-open2-250b-post.1`,
    coverage: MODEL_COVERAGE,
  },
  {
    model: "A.X-K2",
    tag: "1.4.1-a.x-k2-post.1",
    releaseLine: "v1.4.1",
    runtimes: ["vllm-runtime"],
    shipped: "Sep 15, 2026",
    gaPath: "dev-only",
    gaLabel: "Dev-only",
    statusLine: "Post-release vLLM image on the v1.4.1 line for the A.X-K2 B200 and H200 recipes.",
    recipeLabel: "A.X-K2 recipe",
    recipeHref: "/dynamo/dev/recipes/ax-k2",
    github: `${GH}v1.4.1-a.x-k2-post.1`,
    coverage: MODEL_COVERAGE,
  },
  {
    model: "Qwen3.8-2.4T-A95B",
    tag: "1.4.0-qwen-3.8-2.4t-dev.1",
    releaseLine: "v1.4.0",
    runtimes: ["vllm-runtime", "sglang-runtime"],
    shipped: "Aug 27, 2026",
    gaPath: "dev-only",
    gaLabel: "Dev-only · v1.4.0 line",
    statusLine: "One tag on both runtimes; the Qwen3.8-2.4T-A95B recipes on GB200 and GB300 pin this image.",
    recipeLabel: "Qwen3.8-2.4T-A95B recipe",
    recipeHref: "/dynamo/dev/recipes/qwen-3-8-2-4t-a95b-fp8",
    github: `${GH}v1.4.0-qwen-3.8-2.4t-dev.1`,
    coverage: MODEL_COVERAGE,
  },
  {
    model: "Inkling",
    tag: "1.4.0-inkling-dev.1",
    releaseLine: "v1.4.0",
    runtimes: ["sglang-runtime"],
    shipped: "Jul 17, 2026",
    gaPath: "dev-only",
    gaLabel: "Dev-only · v1.4.0 line",
    statusLine: "First build on the v1.4.0 line; targets the next stable release.",
    recipeLabel: "Inkling recipe (main)",
    recipeHref: "/dynamo/dev/recipes/inkling",
    github: `${GH}v1.4.0-inkling-dev.1`,
    coverage: MODEL_COVERAGE,
  },
  {
    model: "GLM-5.2",
    tag: "1.3.0-glm-5.2-dev.1",
    releaseLine: "v1.3.0",
    runtimes: ["sglang-runtime"],
    shipped: "Jul 20, 2026",
    gaPath: "dev-only",
    gaLabel: "Dev-only",
    statusLine:
      "Container carries SGLang cherry-picks (stability, config parsing, model support) opened upstream but not yet in a released SGLang.",
    recipeLabel: "GLM-5 NVFP4 recipe",
    recipeHref: "/dynamo/dev/recipes/glm-5-nvfp4",
    coverage: MODEL_COVERAGE,
  },
  {
    model: "MiniMax-M3",
    tag: "1.3.0-minimax-m3-dev.1",
    releaseLine: "v1.3.0",
    runtimes: ["vllm-runtime", "sglang-runtime", "tensorrtllm-runtime"],
    shipped: "Jun 12, 2026",
    gaPath: "promoted",
    gaLabel: "Promoted → :1.3.0",
    statusLine: "Dynamo changes and the M2 tool-calling fix are in release/1.3.0; the recipes run on the stock :1.3.0 containers.",
    recipeLabel: "Recipe on release branch",
    recipeHref: "https://github.com/ai-dynamo/dynamo/tree/release/1.3.0-minimax-m3-dev.1/recipes/minimax-m3",
    github: `${GH}v1.3.0-minimax-m3-dev.1`,
    coverage: MODEL_COVERAGE,
  },
  {
    model: "DeepSeek-V4",
    tag: "1.3.0-deepseek-v4-dev.1",
    releaseLine: "v1.3.0",
    runtimes: ["tensorrtllm-runtime"],
    shipped: "Jun 6, 2026",
    gaPath: "recipe-in-ga",
    gaLabel: "Recipe in v1.3.0",
    statusLine: "DeepSeek-V4 Flash and Pro recipes ship in v1.3.0 on the standard TensorRT-LLM release container.",
    recipeLabel: "recipes/deepseek-v4 (main)",
    recipeHref: "https://github.com/ai-dynamo/dynamo/tree/main/recipes/deepseek-v4",
    github: `${GH}v1.3.0-deepseek-v4-dev.1`,
    coverage: MODEL_COVERAGE,
  },
  {
    model: "Nemotron-3-Ultra",
    tag: "1.3.0-nemotron-ultra-dev.1",
    releaseLine: "v1.3.0",
    runtimes: ["vllm-runtime"],
    shipped: "Jun 5, 2026",
    gaPath: "dev-only",
    gaLabel: "Dev-only",
    statusLine:
      "Four un-upstreamed vLLM patches; requires pinned flags VLLM_DISABLED_KERNELS=FlashInferFP8ScaledMMLinearKernel and --no-enable-flashinfer-autotune.",
    recipeLabel: "Nemotron-3-Ultra recipe",
    recipeHref: "/dynamo/dev/recipes/nemotron-3-ultra",
    github: `${GH}v1.3.0-nemotron-ultra-dev.1`,
    coverage: MODEL_COVERAGE,
  },
  {
    model: "Nemotron-3-Super",
    tag: "1.3.0-nemotron-super-dev.1",
    releaseLine: "v1.3.0",
    runtimes: ["vllm-runtime"],
    shipped: "Jun 4, 2026",
    gaPath: "dev-only",
    gaLabel: "Dev-only",
    statusLine: "Requires the dedicated `vllm-runtime:1.3.0-nemotron-super-dev.1` image; the model-specific vLLM patches are not in the v1.3.0 release container.",
    recipeLabel: "Nemotron-3-Super recipe",
    recipeHref: "/dynamo/dev/recipes/nemotron-3-super",
    github: `${GH}v1.3.0-nemotron-super-dev.1`,
    coverage: MODEL_COVERAGE,
  },
  {
    model: "Kimi-K2.6",
    tag: "1.3.0-kimi-k2.6-dev.1",
    releaseLine: "v1.3.0",
    runtimes: ["vllm-runtime"],
    shipped: "Jun 4, 2026",
    gaPath: "promoted",
    gaLabel: "Promoted → :1.3.0",
    statusLine: "The build's only container patch is in vLLM v0.23.0; the recipes run on the stock vllm-runtime:1.3.0.",
    recipeLabel: "Kimi-K2.6 recipe",
    recipeHref: "/dynamo/dev/recipes/kimi-k2-6",
    github: `${GH}v1.3.0-kimi-k2.6-dev.1`,
    coverage: MODEL_COVERAGE,
  },
  {
    model: "Cosmos-3",
    tag: "1.3.0-cosmos3-dev.1",
    releaseLine: "v1.3.0",
    runtimes: ["vllm-runtime"],
    shipped: "Jun 1, 2026",
    gaPath: "dev-only",
    gaLabel: "Dev-only",
    statusLine:
      "Dynamo #10132 (Cosmos3 support in the vLLM-Omni backend) is open, not merged — v1.3.0 containers cannot run Cosmos3.",
    recipeLabel: "Launch scripts (branch)",
    recipeHref: "https://github.com/ai-dynamo/dynamo/tree/release/1.3.0-cosmos3-dev.1/examples/backends/vllm/launch",
    github: `${GH}v1.3.0-cosmos3-dev.1`,
    coverage: MODEL_COVERAGE,
  },
  {
    model: "DeepSeek-V4 preview",
    tag: "1.2.0-deepseek-v4-dev.3",
    releaseLine: "v1.2.0",
    runtimes: ["vllm-runtime", "sglang-runtime"],
    shipped: "May 9, 2026",
    gaPath: "superseded",
    gaLabel: "Superseded — recipe in v1.3.0",
    statusLine:
      "Blackwell (B200 + GB200) preview; per-arch/CUDA tags (e.g. vllm-runtime:1.2.0-deepseek-v4-cuda13-dev.3). Superseded by the v1.3.0 recipe.",
    github: `${GH}v1.2.0-deepseek-v4-dev.3`,
    coverage: MODEL_COVERAGE,
  },
  {
    model: "DeepSeek-V4 preview",
    tag: "1.2.0-deepseek-v4-dev.2",
    releaseLine: "v1.2.0",
    runtimes: ["vllm-runtime", "sglang-runtime"],
    shipped: "May 1, 2026",
    gaPath: "superseded",
    gaLabel: "Superseded — recipe in v1.3.0",
    statusLine: "Blackwell preview on vLLM v0.20.0 (native DSv4 support); superseded by dev.3.",
    github: `${GH}v1.2.0-deepseek-v4-dev.2`,
    coverage: MODEL_COVERAGE,
  },
  {
    model: "DeepSeek-V4 preview",
    tag: "1.2.0-sglang-deepseek-v4-dev.1",
    releaseLine: "v1.2.0",
    runtimes: ["sglang-runtime"],
    shipped: "Apr 25, 2026",
    gaPath: "superseded",
    gaLabel: "Superseded — recipe in v1.3.0",
    statusLine: "Earliest DSv4 preview (SGLang, B200 only); superseded by dev.2/dev.3.",
    github: `${GH}v1.2.0-sglang-deepseek-v4-dev.1`,
    coverage: MODEL_COVERAGE,
  },
];

/* Pairwise feature-by-feature compatibility, one matrix per backend. Only the
 * lower triangle is stored: rows[i] carries i+1 cells, ending on the diagonal.
 * The upper triangle is the mirror and is never authored twice.
 *
 * FeatureInteractions renders this for readers and gen_llms_tables.py emits the
 * same cells as markdown into the <llms-only> twin, so a pairwise status can
 * never be visible on the page but missing from an agent export -- the failure
 * the tables hit while they were hand-authored JSX. */
export const INTERACTION_FEATURES = [
  "Disaggregated Serving",
  "KV-Aware Routing",
  "SLA-Based Planner",
  "Multimodal",
  "Request Migration",
  "Request Cancellation",
  "LoRA",
  "Tool Calling",
  "Speculative Decoding",
];

export type InteractionState = "yes" | "wip" | "no" | "na";

export interface InteractionCell {
  status: InteractionState;
  label?: string; // short screen-reader / summary phrase for a noted cell
  note?: string;
  source?: string; // site-absolute docs path
}

export interface BackendInteractions {
  backend: "SGLang" | "TensorRT-LLM" | "vLLM";
  features: string[];
  rows: InteractionCell[][];
}

export const FEATURE_INTERACTIONS: BackendInteractions[] = [
  {
    backend: "vLLM",
    features: INTERACTION_FEATURES,
    rows: [
      // Disaggregated Serving
      [{ status: "na" }],
      // KV-Aware Routing
      [{ status: "yes" }, { status: "na" }],
      // SLA-Based Planner
      [{ status: "yes" }, { status: "yes" }, { status: "na" }],
      // Multimodal
      [{ status: "yes", label: "Audio and video support", note: "Supports Qwen2-Audio experimentally and video input with frame sampling.", source: "/dynamo/dev/knowledge-base/modular-components/backends/v-llm/vllm-multimodal" }, { status: "yes", label: "Image-aware KV routing", note: "The Rust frontend supports a fixed list of model families; the Python path delegates to vLLM's multimodal processor.", source: "/dynamo/dev/multimodal/multimodal-kv-routing" }, { status: "na" }, { status: "na" }],
      // Request Migration
      [{ status: "yes" }, { status: "yes" }, { status: "yes" }, { status: "yes" }, { status: "na" }],
      // Request Cancellation
      [{ status: "yes" }, { status: "yes" }, { status: "yes" }, { status: "yes" }, { status: "yes" }, { status: "na" }],
      // LoRA
      [{ status: "yes" }, { status: "yes", label: "Adapter-aware routing", note: "vLLM routes requests based on LoRA adapter affinity." }, { status: "na" }, { status: "na" }, { status: "yes" }, { status: "yes" }, { status: "na" }],
      // Tool Calling
      [{ status: "yes" }, { status: "yes" }, { status: "yes" }, { status: "yes" }, { status: "yes" }, { status: "yes" }, { status: "yes" }, { status: "na" }],
      // Speculative Decoding
      [{ status: "yes" }, { status: "yes" }, { status: "na" }, { status: "na" }, { status: "yes" }, { status: "yes" }, { status: "na" }, { status: "yes", label: "Eagle3 support", note: "Eagle3 support is documented.", source: "/dynamo/dev/additional-resources/speculative-decoding/speculative-decoding-with-v-llm" }, { status: "na" }],
    ],
  },
  {
    backend: "SGLang",
    features: INTERACTION_FEATURES,
    rows: [
      // Disaggregated Serving
      [{ status: "na" }],
      // KV-Aware Routing
      [{ status: "yes" }, { status: "na" }],
      // SLA-Based Planner
      [{ status: "yes" }, { status: "yes" }, { status: "na" }],
      // Multimodal
      [{ status: "yes", label: "Supported serving patterns", note: "Supports aggregated EPD, E/PD, and E/P/D patterns. Traditional disaggregated EP/D is not supported.", source: "/dynamo/dev/knowledge-base/modular-components/backends/sg-lang/sglang-multimodal" }, { status: "yes", label: "Text-prefix routing on Dynamo's SGLang image", note: "SGLang 0.5.23 uses wide pad values (sgl-project/sglang#43043), so routing matches only the text before the first image or video block. Requests still serve. Builds before that change route on image overlap through hash forwarding (SGLang 0.5.13+).", source: "/dynamo/dev/knowledge-base/modular-components/backends/sg-lang/sglang-multimodal" }, { status: "na" }, { status: "na" }],
      // Request Migration
      [{ status: "yes" }, { status: "yes" }, { status: "yes" }, { status: "yes" }, { status: "na" }],
      // Request Cancellation
      [{ status: "wip", label: "Remote-prefill limitation", note: "Cancellation during remote prefill is not supported in disaggregated mode.", source: "/dynamo/dev/knowledge-base/modular-components/backends/sg-lang/overview" }, { status: "yes" }, { status: "yes" }, { status: "wip" }, { status: "yes" }, { status: "na" }],
      // LoRA
      [{ status: "wip", label: "Disaggregated LoRA not end-to-end validated", note: "Prefill/decode lifecycle registration has unit coverage, but no SGLang disaggregated LoRA end-to-end test.", source: "/dynamo/dev/knowledge-base/modular-components/backends/sg-lang/overview" }, { status: "wip", label: "Adapter-aware routing not end-to-end validated", note: "Aggregated LoRA inference is validated without the KV router; the combined path remains experimental.", source: "/dynamo/dev/knowledge-base/modular-components/backends/sg-lang/overview" }, { status: "na" }, { status: "na" }, { status: "wip", label: "Experimental combination", note: "This LoRA feature pairing is not end-to-end validated.", source: "/dynamo/dev/knowledge-base/modular-components/backends/sg-lang/overview" }, { status: "wip", label: "Experimental combination", note: "This LoRA feature pairing is not end-to-end validated.", source: "/dynamo/dev/knowledge-base/modular-components/backends/sg-lang/overview" }, { status: "na" }],
      // Tool Calling
      [{ status: "yes" }, { status: "yes" }, { status: "yes" }, { status: "yes" }, { status: "yes" }, { status: "yes" }, { status: "wip", label: "Experimental combination", note: "Tool calling with SGLang LoRA is not end-to-end validated.", source: "/dynamo/dev/knowledge-base/modular-components/backends/sg-lang/overview" }, { status: "na" }],
      // Speculative Decoding
      [{ status: "yes" }, { status: "yes" }, { status: "na" }, { status: "na" }, { status: "yes" }, { status: "na" }, { status: "wip", label: "Experimental combination", note: "Speculative decoding with SGLang LoRA is not end-to-end validated.", source: "/dynamo/dev/knowledge-base/modular-components/backends/sg-lang/overview" }, { status: "yes" }, { status: "na" }],
    ],
  },
  {
    backend: "TensorRT-LLM",
    features: INTERACTION_FEATURES,
    rows: [
      // Disaggregated Serving
      [{ status: "na" }],
      // KV-Aware Routing
      [{ status: "yes" }, { status: "na" }],
      // SLA-Based Planner
      [{ status: "yes" }, { status: "yes" }, { status: "na" }],
      // Multimodal
      [{ status: "yes", label: "Disaggregated image flows", note: "Supports EP/D and E/P/D image flows with image URLs and pre-computed embeddings.", source: "/dynamo/dev/knowledge-base/modular-components/backends/tensor-rt-llm/tensorrt-llm-multimodal" }, { status: "yes", label: "Image-aware KV routing", note: "Workers must publish KV events with block reuse enabled.", source: "/dynamo/dev/multimodal/multimodal-kv-routing" }, { status: "na" }, { status: "na" }],
      // Request Migration
      [{ status: "yes" }, { status: "yes" }, { status: "yes" }, { status: "wip" }, { status: "na" }],
      // Request Cancellation
      [{ status: "yes", label: "Known engine limitation", note: "The engine is temporarily not notified of cancellations, so resources for cancelled requests are not freed." }, { status: "yes", label: "Known engine limitation", note: "The engine is temporarily not notified of cancellations, so resources for cancelled requests are not freed." }, { status: "yes", label: "Known engine limitation", note: "The engine is temporarily not notified of cancellations, so resources for cancelled requests are not freed." }, { status: "yes", label: "Known engine limitation", note: "The engine is temporarily not notified of cancellations, so resources for cancelled requests are not freed." }, { status: "yes", label: "Known engine limitation", note: "The engine is temporarily not notified of cancellations, so resources for cancelled requests are not freed." }, { status: "na" }],
      // LoRA
      [{ status: "no", label: "LoRA not supported", note: "TensorRT-LLM does not support LoRA in Dynamo, so every LoRA pairing is unsupported.", source: "/dynamo/dev/knowledge-base/modular-components/backends/tensor-rt-llm/overview" }, { status: "no", label: "LoRA not supported", note: "TensorRT-LLM does not support LoRA in Dynamo, so every LoRA pairing is unsupported.", source: "/dynamo/dev/knowledge-base/modular-components/backends/tensor-rt-llm/overview" }, { status: "no", label: "LoRA not supported", note: "TensorRT-LLM does not support LoRA in Dynamo, so every LoRA pairing is unsupported.", source: "/dynamo/dev/knowledge-base/modular-components/backends/tensor-rt-llm/overview" }, { status: "no", label: "LoRA not supported", note: "TensorRT-LLM does not support LoRA in Dynamo, so every LoRA pairing is unsupported.", source: "/dynamo/dev/knowledge-base/modular-components/backends/tensor-rt-llm/overview" }, { status: "no", label: "LoRA not supported", note: "TensorRT-LLM does not support LoRA in Dynamo, so every LoRA pairing is unsupported.", source: "/dynamo/dev/knowledge-base/modular-components/backends/tensor-rt-llm/overview" }, { status: "no", label: "LoRA not supported", note: "TensorRT-LLM does not support LoRA in Dynamo, so every LoRA pairing is unsupported.", source: "/dynamo/dev/knowledge-base/modular-components/backends/tensor-rt-llm/overview" }, { status: "na" }],
      // Tool Calling
      [{ status: "yes" }, { status: "yes" }, { status: "yes" }, { status: "yes" }, { status: "yes" }, { status: "yes" }, { status: "no", label: "LoRA not supported", note: "TensorRT-LLM does not support LoRA in Dynamo, so every LoRA pairing is unsupported.", source: "/dynamo/dev/knowledge-base/modular-components/backends/tensor-rt-llm/overview" }, { status: "na" }],
      // Speculative Decoding
      [{ status: "yes" }, { status: "yes" }, { status: "na" }, { status: "na" }, { status: "yes" }, { status: "yes" }, { status: "no", label: "LoRA not supported", note: "TensorRT-LLM does not support LoRA in Dynamo, so every LoRA pairing is unsupported.", source: "/dynamo/dev/knowledge-base/modular-components/backends/tensor-rt-llm/overview" }, { status: "yes" }, { status: "na" }],
    ],
  },
];

export const PLATFORM_PREVIEW_COVERAGE: Record<string, Coverage> = {
  "v1.3.0-dev.1": { images: true, wheels: true, helm: true, crates: true },
  "v1.1.0-dev.3": { images: true, wheels: true, helm: false, crates: false },
  "v1.1.0-dev.2": { images: true, wheels: true, helm: false, crates: false },
  "v1.1.0-dev.1": { images: true, wheels: true, helm: true, crates: false },
};

/* PLATFORM.os splits two distinct facts a reader needs to keep straight:
 *   * "Containers and wheels" — the Dynamo CUDA container images (vLLM, SGLang,
 *     TensorRT-LLM) are built on this OS; wheels install here too. Ubuntu
 *     24.04 is the shipped container base (see container/context.yaml —
 *     every CUDA runtime image uses cuda-dl-base 25.11-cuda13.x-devel-ubuntu24.04).
 *   * "Wheels only" — the OS is not a shipped container base, but the wheels
 *     are manylinux_2_28 (glibc 2.28+), so `pip install ai-dynamo` runs on it.
 *     Getting Started's Local Installation lists Ubuntu 22.04 for that reason.
 * A future host that carries neither status would take a third scope value. */
export const PLATFORM = {
  gpus: ["Blackwell", "Hopper", "Ada Lovelace", "Ampere"],
  os: [
    { name: "Ubuntu", version: "24.04", arch: "x86_64, ARM64", scope: "Containers and wheels", chip: "ubuntu" },
    { name: "Ubuntu", version: "22.04", arch: "x86_64", scope: "Wheels only", chip: "ubuntu" },
  ],
  /* Cloud host images validated by CI. Scope matches the OS rows: AL2023 runs
     the shipped containers, it is not itself a container base. */
  csp: [{ provider: "AWS", os: "Amazon Linux 2023", arch: "x86_64", scope: "Containers and wheels" }],
  arch: ["x86_64", "ARM64 (Ubuntu 24.04 only)"],
  wheelsNote:
    "Wheels are built in a manylinux_2_28 environment (AlmaLinux 8, glibc 2.28+) and validated on Ubuntu 22.04 and 24.04. They install on any Linux distribution with glibc 2.28+ (Debian 11+, RHEL 9, etc.), but only Ubuntu 22.04/24.04 are officially verified.",
};

export const KNOWN_ARTIFACT_ISSUES = [
  {
    version: "v0.9.0",
    artifact: "dynamo-platform-0.9.0",
    issue: "Helm chart sets operator image to 0.7.1 instead of 0.9.0.",
    status: "Fixed in v0.9.0.post1",
  },
  {
    version: "v0.8.1",
    artifact: "vllm-runtime:0.8.1-cuda13",
    issue: "Container fails to launch.",
    status: "Known issue",
  },
  {
    version: "v0.8.1",
    artifact: "sglang-runtime:0.8.1-cuda13, vllm-runtime:0.8.1-cuda13",
    issue: "Multimodality not expected to work on ARM64. Works on AMD64.",
    status: "Known limitation",
  },
  {
    version: "v0.8.0",
    artifact: "sglang-runtime:0.8.0-cuda13",
    issue:
      "CuDNN installation issue caused PyTorch v2.9.1 compatibility problems with nn.Conv3d — performance degradation and excessive memory usage in multimodal workloads.",
    status: "Fixed in v0.8.1 (#5461)",
  },
];

export const CRATES_FIRST_PUBLISHED = [
  { crate: "dynamo-runtime", version: "0.1.0", date: "2025-03-18" },
  { crate: "dynamo-llm", version: "0.2.0", date: "2025-05-01" },
  { crate: "dynamo-async-openai", version: "0.4.1", date: "2025-08-27" },
  { crate: "dynamo-parsers", version: "0.5.0", date: "2025-09-18" },
  { crate: "dynamo-memory", version: "0.8.0", date: "2026-01-15" },
  { crate: "dynamo-config", version: "0.8.0", date: "2026-01-15" },
  { crate: "dynamo-tokens", version: "0.9.0", date: "2026-02-12" },
  { crate: "dynamo-mocker", version: "1.0.0", date: "2026-03-13" },
  { crate: "dynamo-kv-router", version: "1.0.0", date: "2026-03-13" },
  { crate: "dynamo-protocols", version: "1.1.0", date: "2026-05-04" },
  { crate: "dynamo-tokenizers", version: "1.2.0", date: "2026-06-02" },
];

/* Per-release ingestion-time stats for the Release Notes pages (ReleaseHeader
   tiles, UpgradePanel reading list) and the Deprecations / Known Issues
   accordion titles. Counted from each release's GitHub body at ingestion. */
export interface ReleaseStats {
  prs?: number;
  contributors?: number;
  firstTimers?: number;
  breaking: number;
  knownIssues: number;
}

/* COUNTING RULES — apply these when ingesting a new release so rows stay
   comparable across the two release-note eras:
   - prs / contributors: use the figure the body states outright ("merged 930
     PRs from 125 contributors"). Omit rather than derive: v1.0.0 states
     commits, not PRs, so prs is absent.
   - firstTimers: the release-wide figure the body states, or the complete
     release-wide list it enumerates when it states no figure. Scope and
     completeness both matter, because the bodies vary: a list confined to
     external contributors is not a release-wide count, and one introduced with
     "include" is by its own wording not the whole set. A cell that can only be
     backed by such a list is absent, not a number — v1.1.0 offers twelve
     bulleted "first-time external contributors ... include", which is both,
     so it is absent, and v1.2.0 names no first-timers at all.
     Bodies are the source for this column, as they are for every other column
     here. GitHub's own New Contributors lists compute a different quantity —
     first-ever merged PR anywhere in the repo, over the compare range — and
     disagree with the hand-written pre-v1.0.0 announcements (11 against the
     20 and 14 those bodies state). Neither is wrong; they answer different
     questions. Do not mix them into one column.
   - breaking: top-level entries under Breaking Changes, including its
     Deprecated/Removed subsections, but excluding subsections that only
     restate a prior release's announced deprecations ("vX.Y.Z
     Future-Deprecation Reminders"). Pre-v1.0.0 bodies have no Breaking Changes
     section; v0.9.0's lone Deprecation Notices entry is the same entry class
     and counts, and a release with no such section at all is a true 0.
   - knownIssues: one per named issue — the per-issue heading where the body
     gives each issue its own, otherwise the top-level bullets.
   Known exception: v1.0.0 breaking is published as 41, but its body holds 40
   top-level entries and no rule reproduces 41. Left as published.

   The absent prs and contributors cells are absent for cause, not for want of
   looking. Neither the release bodies, the TPM release archive, nor the git
   history yields a figure comparable to the stated ones: the archive's own
   numbers disagree with each other (v0.9.0 is written up as both 217 and 935
   PRs for the identical window, and v1.0.0's 708 is quoted as commits in one
   place and as merged PRs in another), and no tag-to-tag count reproduces the
   three published anchors — the closest method returns 910/572/899 against a
   published 930/603/896, missing in both directions, so it cannot be trusted
   to fill the rest. Leave them absent unless a method reproduces all three. */
export const RELEASE_STATS: Record<string, ReleaseStats> = {
  "v1.8.0": { prs: 746, contributors: 152, breaking: 32, knownIssues: 26 },
  "v1.7.1": { breaking: 0, knownIssues: 0 },
  "v1.7.0": { prs: 763, contributors: 150, firstTimers: 38, breaking: 40, knownIssues: 25 },
  "v1.6.2": { breaking: 0, knownIssues: 0 },
  "v1.6.1": { breaking: 1, knownIssues: 0 },
  "v1.6.0": { prs: 654, contributors: 148, firstTimers: 45, breaking: 41, knownIssues: 15 },
  "v1.5.1": { breaking: 2, knownIssues: 2 },
  "v1.5.0": { prs: 658, contributors: 123, firstTimers: 23, breaking: 44, knownIssues: 12 },
  "v1.4.0": { prs: 640, contributors: 127, firstTimers: 29, breaking: 51, knownIssues: 19 },
  "v1.3.0": { prs: 930, contributors: 125, firstTimers: 24, breaking: 24, knownIssues: 10 },
  "v1.2.0": { prs: 603, contributors: 82, breaking: 5, knownIssues: 11 },
  "v1.1.0": { prs: 896, contributors: 113, breaking: 8, knownIssues: 20 },
  "v1.0.0": { contributors: 90, firstTimers: 34, breaking: 41, knownIssues: 14 },
  "v0.9.0": { firstTimers: 14, breaking: 1, knownIssues: 13 },
  "v0.8.0": { firstTimers: 20, breaking: 0, knownIssues: 14 },
  "v0.7.0": { firstTimers: 2, breaking: 0, knownIssues: 7 },
  "v0.6.0": { firstTimers: 4, breaking: 0, knownIssues: 3 },
};

export const NIGHTLIES_NOTE =
  "ai-dynamo and ai-dynamo-runtime nightly builds from main publish wheels tagged `*.devYYYYMMDD` (since Apr 24, 2026). Install with pip or uv using `--pre` and the NVIDIA extra-index pattern shown above. Runtime containers publish to the `*-runtime-nightly` repositories on NGC, under a dated `YYYYMMDD-<shortsha>` tag plus a rolling `latest` tag. A night is listed once both its `ai-dynamo` and `ai-dynamo-runtime` wheels published; a night with an incomplete wheel train is omitted.";
