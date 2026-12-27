<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Nemotron-3-Ultra Recipes

This directory contains the optimized Dynamo 1.4.0 recipes for
`nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4`. The 13 profiles include aggregated and
disaggregated serving on B200, GB200, and H200 at native 256K and opt-in 1M context lengths.
GB300 supports [aggregated 256K serving](vllm/agg-gb300-agentic-256K-kv-router/deploy.yaml)
with two TP4 workers on eight GPUs. The 1M profiles override the serving framework's model-length
guardrail and keep the native context length in `config.json`.

Use the [Nemotron-3-Ultra Fern recipe](../../docs/fern/pages/recipes/model-recipes/nemotron-3-ultra.mdx)
to select a target, prepare the model cache, deploy a manifest, run a smoke test, and review known
limitations.

Repository assets are organized as follows:

- `model-cache/`: persistent volume, download, and validation manifests
- `vllm/`: 13 deployment manifests
- `perf/`: shared AIPerf assets

The deployment manifests are the source of truth for runtime images, worker topology, scheduling,
and transport configuration.
