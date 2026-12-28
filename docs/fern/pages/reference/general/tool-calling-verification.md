---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Tool-Calling Verification
subtitle: Recorded Custom and BFCL subset scores by model and Dynamo backend
---

NVIDIA Dynamo uses the same Custom cases, BFCL subset, and scoring code for
standalone verification and E2E nightly execution. This page records their
scores by model and backend and is updated manually for each release.

Each cell is **Custom % / BFCL subset %**. Custom measures the fraction of
selected API, parser, and model-behavior checks that pass. BFCL measures task
success on a fixed 50-case qualification subset. A numeric Custom score can
accompany a failed compatibility verdict; BFCL has no qualification pass
threshold. Completed behavioral failures remain in the scores. Infrastructure,
unclassified, and incomplete results cannot supply a final percentage.

## Latest Recorded Nightly Results

Snapshot: **2026-12-28**. Searched all **324 recorded nightly jobs**, from
**2026-08-26 through 2026-12-28**, covering **5,182 Custom/BFCL suite records**.
Each metric uses its latest complete, valid nightly result independently.
Manual and dashboard-triggered runs are excluded.

The tables include **15 distinct models**. V2 is the default parser route, so
redundant V2-suffixed configurations share their model's row. Qwen3.6 27B remains
separate from Qwen3.6 35B A3B. Source records retain the original configuration
keys and recorded parser settings.

**Source IDs identify the date, tested Dynamo version, verifier SHA, and case
counts in the [source index](#source-index).** Custom and BFCL can have different
sources in one cell. These are historical nightly observations across different
builds and selections. Use a common verifier revision and coverage when making
a controlled release or backend comparison.

`—` means no valid nightly result exists in the examined history for that model,
backend, and suite. It does not declare the configuration unsupported. The
[recorded results](https://github.com/ai-dynamo/dynamo/blob/main/benchmarks/tool_calling/results/2026-12-28.json)
retain exact counts, statuses, source job IDs, selection hashes, recorded setup
metadata, and reasons for skipping newer invalid results.

### Integrated Backends

| Model | Dynamo-vLLM | Dynamo-SGLang | Dynamo-TRT-LLM |
|---|---:|---:|---:|
| MiniMax M3 NVFP4 | 96.53 / 78.00 [S2](#source-s2) | 96.53 / 86.00 [S2](#source-s2) | — |
| Kimi K3 | 95.83 / 82.00 [S2](#source-s2) | 94.44 / 84.00 [S2](#source-s2) | — |
| Gemma 4 31B IT | 92.36 / 84.00 [S2](#source-s2) | 92.36 / 84.00 [S2](#source-s2) | — |
| Kimi K2.6 NVFP4 | 96.62 / 86.00 [S2](#source-s2) | 96.58 / 82.00 [S4](#source-s4) | — |
| MiniMax M2.7 | 94.26 [S6](#source-s6) / 82.00 [S2](#source-s2) | 95.90 [S6](#source-s6) / 74.00 [S2](#source-s2) | — |
| Qwen3.6 35B A3B | 93.92 / 78.00 [S2](#source-s2) | 95.27 / 84.00 [S2](#source-s2) | — |
| Qwen3.6 27B | — | — | — |
| GLM 5.2 NVFP4 | 98.36 [S6](#source-s6) / 88.00 [S2](#source-s2) | 96.72 [S6](#source-s6) / 90.00 [S2](#source-s2) | — |
| GLM 5.3 Flash | — | — | — |
| GPT-OSS 120B | 90.97 / 50.00 [S2](#source-s2) | 90.97 / 48.00 [S2](#source-s2) | — |
| DeepSeek V4 Flash | 97.22 / 80.00 [S3](#source-s3) | 97.92 / 82.00 [S3](#source-s3) | — |
| DeepSeek V4.1 Flash 1214 | 98.61 / 82.00 [S2](#source-s2) | 98.61 / 86.00 [S2](#source-s2) | — |
| DeepSeek V4 Pro | — | — | — |
| Muse Glimmer 30B | — | — | — |
| Qwen3.5 0.8B | — | — | — |

### Sidecar Backends

| Model | Dynamo-vLLM sidecar | Dynamo-SGLang sidecar | Dynamo-TRT-LLM sidecar |
|---|---:|---:|---:|
| MiniMax M3 NVFP4 | — | — | — |
| Kimi K3 | — | — | — |
| Gemma 4 31B IT | 92.36 / 84.00 [S1](#source-s1) | 92.36 / 84.00 [S1](#source-s1) | 87.50 / 84.00 [S1](#source-s1) |
| Kimi K2.6 NVFP4 | — | — | — |
| MiniMax M2.7 | 94.26 [S5](#source-s5) / 80.00 [S1](#source-s1) | 94.26 [S7](#source-s7) / 82.00 [S1](#source-s1) | 90.98 [S5](#source-s5) / 80.00 [S1](#source-s1) |
| Qwen3.6 35B A3B | 94.59 / 80.00 [S1](#source-s1) | 93.92 / 80.00 [S1](#source-s1) | 91.80 [S5](#source-s5) / 80.00 [S1](#source-s1) |
| Qwen3.6 27B | — | — | — |
| GLM 5.2 NVFP4 | — | — | — |
| GLM 5.3 Flash | — | — | — |
| GPT-OSS 120B | — | — | — |
| DeepSeek V4 Flash | — | — | — |
| DeepSeek V4.1 Flash 1214 | — | — | — |
| DeepSeek V4 Pro | — | — | — |
| Muse Glimmer 30B | — | — | — |
| Qwen3.5 0.8B | — | — | — |

### Source Index

Commit suffixes are abbreviated below; the results snapshot retains full build
identities and source job IDs. Sidecar runs did not record a full Dynamo SHA.

| Source | Nightly date | Dynamo version | Verifier Dynamo SHA | Custom records |
|---|---|---|---|---:|
| <a id="source-s1"></a>S1 | 2026-12-28 | `1.9.0.dev20261223` | [b725c68b9337](https://github.com/ai-dynamo/dynamo/commit/b725c68b93377b60a2e01f9fa5388e34a307bf31) | 144, 148 |
| <a id="source-s2"></a>S2 | 2026-12-28 | `1.9.0-ci-cd28951461be` | [b725c68b9337](https://github.com/ai-dynamo/dynamo/commit/b725c68b93377b60a2e01f9fa5388e34a307bf31) | 144, 148 |
| <a id="source-s3"></a>S3 | 2026-12-15 | `1.9.0-ci-3987c3bcc07f` | [b725c68b9337](https://github.com/ai-dynamo/dynamo/commit/b725c68b93377b60a2e01f9fa5388e34a307bf31) | 144 |
| <a id="source-s4"></a>S4 | 2026-12-05 | `1.9.0-ci-b8e416b2c5ff` | [c9f2a746e81f](https://github.com/ai-dynamo/dynamo/commit/c9f2a746e81fec674e926152b1bd60c2dc86bec3) | 146 |
| <a id="source-s5"></a>S5 | 2026-11-23 | `1.8.0.dev20261122` | [ff301609dbaa](https://github.com/ai-dynamo/dynamo/commit/ff301609dbaa00b6bdd98863b23d1099ff1433c6) | 122 |
| <a id="source-s6"></a>S6 | 2026-11-23 | `1.8.0-ci-d8a5fba7016d` | [ff301609dbaa](https://github.com/ai-dynamo/dynamo/commit/ff301609dbaa00b6bdd98863b23d1099ff1433c6) | 122 |
| <a id="source-s7"></a>S7 | 2026-11-19 | `1.8.0.dev20261118` | [ff301609dbaa](https://github.com/ai-dynamo/dynamo/commit/ff301609dbaa00b6bdd98863b23d1099ff1433c6) | 122 |

The older S5–S7 Custom results use a 122-record selection. Newer MiniMax M2.7
and GLM 5.2 Custom attempts contain unclassified failures; newer Qwen3.6
TRT-LLM sidecar Custom attempts contain infrastructure failures. Their latest
valid historical scores are shown with the older source IDs rather than being
presented as current-build scores. Kimi K2.6 on SGLang uses December 5 results;
DeepSeek V4 Flash uses December 15 results.

### Remaining Nightly Gaps

- No integrated Dynamo-TRT-LLM nightly was recorded in the examined history.
- Qwen3.6 27B, DeepSeek V4 Pro, Muse Glimmer 30B, and Qwen3.5 0.8B have no
  recorded Custom/BFCL nightly attempt. GLM 5.3 Flash has only skipped attempts.
- The recorded sidecar nightly matrix covers Gemma 4, MiniMax M2.7, and
  Qwen3.6 35B A3B. Other sidecar/model combinations have no nightly result.

Manual or dashboard-triggered results are not substituted into these nightly
cells. Some older source records lack a resolved checkpoint or request-control
snapshot; the results file marks those fields as unavailable.

## Updating the Release Tables

1. Select the Dynamo release images and model checkpoints to evaluate. Run
   Custom and BFCL through the E2E harness or the
   [standalone verifier](https://github.com/ai-dynamo/dynamo/blob/main/benchmarks/tool_calling/README.md#run-both-suites),
   using the same verifier Dynamo SHA and effective profile for directly
   comparable releases.
2. Check each suite's `suite-result.json`: publish a percentage only when
   execution is complete, selected and completed counts match, and no execution,
   infrastructure, or unclassified failure prevents interpretation. Retain
   completed behavioral failures and show missing results as `—`.
3. Add or update the tables manually. State the Dynamo version under test and
   verifier Dynamo SHA beside each release table. For a historical nightly
   overview, label each metric with its actual source date, build, and verifier
   revision. Keep one row per distinct model and separate backend and sidecar
   columns.
4. Retain per-suite evidence and a compact results snapshot with counts,
   statuses, source run IDs, and selection hashes. Preserve previously published
   release results when adding a new release.

The [coverage and result reference](https://github.com/ai-dynamo/dynamo/blob/main/benchmarks/tool_calling/REFERENCE.md)
describes model applicability, failure categories, and verifier limitations.
