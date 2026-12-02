# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Project vLLM's per-generation statistics without changing their semantics."""

from typing import Any

from vllm.entrypoints.generate.base.serving import (
    build_per_request_timing_metrics,
    build_spec_decoding_metrics,
)
from vllm.outputs import RequestOutput


def per_request_metrics(
    output: RequestOutput, num_generation_tokens: int
) -> dict[str, Any]:
    metrics = build_per_request_timing_metrics(output.metrics, num_generation_tokens)
    metrics.speculative_decoding = build_spec_decoding_metrics(output)
    # TTFC belongs to the frontend parser, not to the engine's timing data.
    return metrics.model_dump(exclude_none=True)
