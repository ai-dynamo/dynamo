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


_TARGET = SimpleNamespace(model="target")


def _config(enable_eplb=False, speculative=None):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(enable_eplb=enable_eplb),
        speculative_config=speculative,
    )


def _speculative(method, draft, custom_method=None):
    """A speculative config as vLLM leaves it once set up.

    `draft` is "own" for a draft model config of its own, "target" when vLLM
    reuses the target's config, or None for no draft config.
    """
    draft_model_config = {
        "own": SimpleNamespace(model="draft"),
        "target": _TARGET,
        None: None,
    }[draft]
    return SimpleNamespace(
        method=method,
        custom_method=custom_method,
        target_model_config=_TARGET,
        draft_model_config=draft_model_config,
    )


def test_plain_engine_is_supported():
    check_gms_supported(_config())


def test_eplb_is_refused():
    with pytest.raises(RuntimeError, match="EPLB"):
        check_gms_supported(_config(enable_eplb=True))


@pytest.mark.parametrize(
    "method",
    [
        "eagle",
        "eagle3",
        "mtp",
        "draft_model",
        "dflash",
        "dspark",
        "extract_hidden_states",
    ],
)
def test_speculative_decoding_with_a_draft_model_is_refused(method):
    with pytest.raises(RuntimeError, match="draft model"):
        check_gms_supported(_config(speculative=_speculative(method, "own")))


@pytest.mark.parametrize(
    ("method", "draft"),
    [
        ("ngram", "target"),
        ("ngram_gpu", "target"),
        ("suffix", None),
        # vLLM 0.33 and earlier: a custom proposer class.
        ("custom_class", "target"),
    ],
)
def test_draft_free_speculative_decoding_is_supported(method, draft):
    check_gms_supported(_config(speculative=_speculative(method, draft)))


def test_draft_free_custom_speculator_is_supported():
    # vLLM 0.34+ moves a registered custom method to `custom_method` and sets
    # `method` to the built-in method it is based on: None here.
    speculative = _speculative(None, "target", custom_method="my_speculator")
    check_gms_supported(_config(speculative=speculative))


def test_custom_speculator_with_a_draft_model_is_refused():
    speculative = _speculative("eagle3", "own", custom_method="my_eagle3")
    with pytest.raises(RuntimeError, match="draft model"):
        check_gms_supported(_config(speculative=speculative))
