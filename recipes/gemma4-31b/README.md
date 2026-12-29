<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Gemma-4-31B Recipe

See the [Gemma-4-31B recipe documentation](https://docs.nvidia.com/dynamo/dev/recipes/gemma-4-31b) for deployment, smoke-test, benchmarking, performance, and configuration guidance.

## GB300 TensorRT-LLM

The [aggregated deployment](trtllm/agg-gb300-agentic/deploy.yaml) uses eight
ARM64 GB300 GPUs with one worker per GPU. Select GB300 in the guide above.
Create the shared cache and run only the [pinned download Job](model-cache/model-download-gb300.yaml).
The default download Job populates a different cache. See the
[agentic replay and measurements](perf/README.md) for the concurrency 272 profile.
