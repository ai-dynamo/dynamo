<!-- # SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 -->

# vLLM

See [docs/backends/vllm/](../../../../docs/fern/pages/developer-guide/knowledge-base/modular-components/backends/vllm/overview.md) for documentation.

## Nemotron Decision Release Limitations

This model-specific release targets text-only Nemotron Decision serving.
With the pinned vLLM runtime, multimodal KV routing without embedding transfer
has cache-overlap mismatches, and frontend-decoded video routing falls back to
text-only blocks. These two failing test cases are skipped on this release
branch; shared-memory and NIXL image-routing tests remain enabled.

The bundled LMCache no longer provides the legacy `LMCacheConnectorV1` adapter.
Its tests skip when that adapter is absent. `LMCacheMPConnector` remains covered
using legacy CUDA IPC, which supports the examples' fixed KV cache byte budget.
