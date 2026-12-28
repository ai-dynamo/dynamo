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
success on a fixed 50-case qualification subset. The scores have different
meanings and are reported separately. A numeric Custom score can accompany a
failed compatibility verdict; BFCL has no qualification pass threshold.

`—` means no complete, valid score is available for that build and configuration.
It does not declare the model or backend unsupported. Completed behavioral
failures remain in the scores; infrastructure failures and incomplete execution
are unavailable. Case counts and selections can differ between model profiles.

## Current E2E Snapshot

Snapshot: **2026-12-28**, from results generated at **15:41 UTC**. These are
nightly/development builds, not released-version qualification results. The
integrated and sidecar builds are shown separately because their Dynamo versions
differ. Each table includes all 20 configured model and parser profiles; entries
outside the selected nightly matrices have no score.

Verifier Dynamo SHA:
[`b725c68b93377b60a2e01f9fa5388e34a307bf31`](https://github.com/ai-dynamo/dynamo/commit/b725c68b93377b60a2e01f9fa5388e34a307bf31).
These recorded runs predate the reporting changes in this PR.
The [recorded results](https://github.com/ai-dynamo/dynamo/blob/main/benchmarks/tool_calling/results/2026-12-28.json)
retain exact counts, suite status, compatibility verdict, selection hashes, and
source job IDs. Earlier results are not substituted into this snapshot.

### Integrated Backends

Dynamo version: **1.9.0-ci-cd28951461be19b7e391188499ccd7318649d023**.
Dynamo SHA:
[`cd28951461be19b7e391188499ccd7318649d023`](https://github.com/ai-dynamo/dynamo/commit/cd28951461be19b7e391188499ccd7318649d023).

| Model | Dynamo-vLLM | Dynamo-SGLang | Dynamo-TRT-LLM |
|---|---:|---:|---:|
| MiniMax M3 NVFP4 | 96.53 / 78.00 | 96.53 / 86.00 | — / — |
| MiniMax M3 NVFP4 (Parsers V2) | — / — | — / — | — / — |
| Kimi K3 | 95.83 / 82.00 | 94.44 / 84.00 | — / — |
| Kimi K3 (Parsers V2) | — / — | — / — | — / — |
| Gemma 4 31B IT | 92.36 / 84.00 | 92.36 / 84.00 | — / — |
| Kimi K2.6 NVFP4 | 96.62 / 86.00 | — / — | — / — |
| MiniMax M2.7 | 88.31 / 82.00 | 88.96 / 74.00 | — / — |
| Qwen3.6 35B A3B | 93.92 / 78.00 | 95.27 / 84.00 | — / — |
| Qwen3.6 35B A3B (Parsers V2) | — / — | — / — | — / — |
| Qwen3.6 27B (Parsers V2) | — / — | — / — | — / — |
| GLM 5.2 NVFP4 | 88.96 / 88.00 | 88.96 / 90.00 | — / — |
| GLM 5.3 Flash | — / — | — / — | — / — |
| GPT-OSS 120B | 90.97 / 50.00 | 90.97 / 48.00 | — / — |
| DeepSeek V4 Flash | — / — | — / — | — / — |
| DeepSeek V4 Flash (Parsers V2) | — / — | — / — | — / — |
| DeepSeek V4.1 Flash 1214 | 98.61 / 82.00 | 98.61 / 86.00 | — / — |
| DeepSeek V4.1 Flash 1214 (Parsers V2) | — / — | — / — | — / — |
| DeepSeek V4 Pro | — / — | — / — | — / — |
| Muse Glimmer 30B | — / — | — / — | — / — |
| Qwen3.5 0.8B | — / — | — / — | — / — |

The selected nightly has no Dynamo-TRT-LLM results. Kimi K2.6 NVFP4 on
Dynamo-SGLang did not reach suite execution because deployment failed.

### Sidecar Backends

Dynamo version: **1.9.0.dev20261223**. The recorded frontend and sidecar image
tag is `20261223-a1e81f6`; the dashboard did not record a full Dynamo commit
for these runs.

| Model | Dynamo-vLLM sidecar | Dynamo-SGLang sidecar | Dynamo-TRT-LLM sidecar |
|---|---:|---:|---:|
| MiniMax M3 NVFP4 | — / — | — / — | — / — |
| MiniMax M3 NVFP4 (Parsers V2) | — / — | — / — | — / — |
| Kimi K3 | — / — | — / — | — / — |
| Kimi K3 (Parsers V2) | — / — | — / — | — / — |
| Gemma 4 31B IT | 92.36 / 84.00 | 92.36 / 84.00 | 87.50 / 84.00 |
| Kimi K2.6 NVFP4 | — / — | — / — | — / — |
| MiniMax M2.7 | 88.31 / 80.00 | 88.96 / 82.00 | 85.06 / 80.00 |
| Qwen3.6 35B A3B | 94.59 / 80.00 | 93.92 / 80.00 | — / 80.00 |
| Qwen3.6 35B A3B (Parsers V2) | — / — | — / — | — / — |
| Qwen3.6 27B (Parsers V2) | — / — | — / — | — / — |
| GLM 5.2 NVFP4 | — / — | — / — | — / — |
| GLM 5.3 Flash | — / — | — / — | — / — |
| GPT-OSS 120B | — / — | — / — | — / — |
| DeepSeek V4 Flash | — / — | — / — | — / — |
| DeepSeek V4 Flash (Parsers V2) | — / — | — / — | — / — |
| DeepSeek V4.1 Flash 1214 | — / — | — / — | — / — |
| DeepSeek V4.1 Flash 1214 (Parsers V2) | — / — | — / — | — / — |
| DeepSeek V4 Pro | — / — | — / — | — / — |
| Muse Glimmer 30B | — / — | — / — | — / — |
| Qwen3.5 0.8B | — / — | — / — | — / — |

Qwen3.6 35B A3B on the TRT-LLM sidecar completed all Custom records but
reported two infrastructure failures, so its Custom percentage is withheld.
Its complete BFCL subset result remains visible. A failure in a different suite
of the same job does not invalidate complete Custom or BFCL results.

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
3. Add or update the tables manually. State the Dynamo version under test above
   each table and the verifier Dynamo SHA beside the snapshot date. Keep model
   rows and separate backend and sidecar columns. When compared builds or test
   selections differ, state the difference beside those tables.
4. Retain the per-suite evidence and add a compact results snapshot with counts,
   statuses, source run IDs, and selection hashes alongside the tables. Preserve
   previously published release results when adding a new release.

The [coverage and result reference](https://github.com/ai-dynamo/dynamo/blob/main/benchmarks/tool_calling/REFERENCE.md)
describes model applicability, failure categories, and verifier limitations.
