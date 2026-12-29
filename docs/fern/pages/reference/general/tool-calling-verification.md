---
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: Tool-Calling Verification
subtitle: Custom and BFCL subset scores by model and Dynamo backend
---

NVIDIA Dynamo runs the same Custom tests and BFCL subset through the standalone
verifier and the E2E dashboard. These tables show the latest valid recorded
nightly results, updated **2026-12-28**. Results can come from different nightly
builds.

Each cell is **Custom % / BFCL subset %**. Custom reports passed checks; BFCL
reports task success on a 50-case subset. `—` means no valid nightly result is
available. A score is separate from the verifier's compatibility verdict.

## Integrated Backends

| Model | Dynamo-vLLM | Dynamo-SGLang | Dynamo-TRT-LLM |
|---|---:|---:|---:|
| MiniMax M3 NVFP4 | 96.53 / 78.00 | 96.53 / 86.00 | — |
| Kimi K3 | 95.83 / 82.00 | 94.44 / 84.00 | — |
| Gemma 4 31B IT | 92.36 / 84.00 | 92.36 / 84.00 | — |
| Kimi K2.6 NVFP4 | 96.62 / 86.00 | 96.58 / 82.00 | — |
| MiniMax M2.7 | 94.26 / 82.00 | 95.90 / 74.00 | — |
| Qwen3.6 35B A3B | 93.92 / 78.00 | 95.27 / 84.00 | — |
| Qwen3.6 27B | — | — | — |
| GLM 5.2 NVFP4 | 98.36 / 88.00 | 96.72 / 90.00 | — |
| GLM 5.3 Flash | — | — | — |
| GPT-OSS 120B | 90.97 / 50.00 | 90.97 / 48.00 | — |
| DeepSeek V4 Flash | 97.22 / 80.00 | 97.92 / 82.00 | — |
| DeepSeek V4.1 Flash 1214 | 98.61 / 82.00 | 98.61 / 86.00 | — |
| DeepSeek V4 Pro | — | — | — |
| Muse Glimmer 30B | — | — | — |
| Qwen3.5 0.8B | — | — | — |

## Sidecar Backends

| Model | Dynamo-vLLM sidecar | Dynamo-SGLang sidecar | Dynamo-TRT-LLM sidecar |
|---|---:|---:|---:|
| MiniMax M3 NVFP4 | — | — | — |
| Kimi K3 | — | — | — |
| Gemma 4 31B IT | 92.36 / 84.00 | 92.36 / 84.00 | 87.50 / 84.00 |
| Kimi K2.6 NVFP4 | — | — | — |
| MiniMax M2.7 | 94.26 / 80.00 | 94.26 / 82.00 | 90.98 / 80.00 |
| Qwen3.6 35B A3B | 94.59 / 80.00 | 93.92 / 80.00 | 91.80 / 80.00 |
| Qwen3.6 27B | — | — | — |
| GLM 5.2 NVFP4 | — | — | — |
| GLM 5.3 Flash | — | — | — |
| GPT-OSS 120B | — | — | — |
| DeepSeek V4 Flash | — | — | — |
| DeepSeek V4.1 Flash 1214 | — | — | — |
| DeepSeek V4 Pro | — | — | — |
| Muse Glimmer 30B | — | — | — |
| Qwen3.5 0.8B | — | — | — |

## Updating Results

Update the tables manually for each Dynamo release. Use complete Custom and
BFCL results, retain behavioral failures in the scores, and leave incomplete or
infrastructure-invalid results as `—`. State the Dynamo version being tested
when adding a release table.

See the [verifier guide](https://github.com/ai-dynamo/dynamo/blob/main/benchmarks/tool_calling/README.md)
for running the suites, interpreting results, and adding tests.
