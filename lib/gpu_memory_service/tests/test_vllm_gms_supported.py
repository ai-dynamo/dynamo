# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configurations a GMS engine cannot serve are refused before GMS connects.

- EPLB moves expert weights in place; published weights are read-only.
- A draft model loads through the same loader as the target, and GMS
  publishes one model per worker.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from _deps import HAS_GMS, HAS_TORCH

if not HAS_GMS:
    pytest.skip(
        "gpu_memory_service package is not available in this test image",
        allow_module_level=True,
    )

if not HAS_TORCH:
    pytest.skip("torch is required", allow_module_level=True)

from gpu_memory_service.integrations.vllm.model_loader import check_gms_supported

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.none,
    pytest.mark.gpu_0,
]


def _config(enable_eplb=False, method=None):
    speculative = None if method is None else SimpleNamespace(method=method)
    return SimpleNamespace(
        parallel_config=SimpleNamespace(enable_eplb=enable_eplb),
        speculative_config=speculative,
    )


def test_plain_engine_is_supported():
    check_gms_supported(_config())


def test_eplb_is_refused():
    with pytest.raises(RuntimeError, match="EPLB"):
        check_gms_supported(_config(enable_eplb=True))


@pytest.mark.parametrize("method", ["eagle", "eagle3", "mtp", "draft_model", "dspark"])
def test_speculative_decoding_with_a_draft_model_is_refused(method):
    with pytest.raises(RuntimeError, match="draft model"):
        check_gms_supported(_config(method=method))


@pytest.mark.parametrize("method", ["ngram", "ngram_gpu", "suffix", "custom_class"])
def test_draft_free_speculative_decoding_is_supported(method):
    check_gms_supported(_config(method=method))
