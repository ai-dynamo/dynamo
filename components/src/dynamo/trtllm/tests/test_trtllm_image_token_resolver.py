# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for TensorRT-LLM rc21 image-marker resolution."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip(
        "CUDA/GPU unavailable; importing the TensorRT-LLM worker requires CUDA.",
        allow_module_level=True,
    )

from dynamo.trtllm.workers import llm_worker
from dynamo.trtllm.workers.llm_worker import (
    _MM_ROUTING_MODEL_TYPES,
    _resolve_image_token_id,
)

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.trtllm,
    pytest.mark.multimodal,
    pytest.mark.unit,
    pytest.mark.gpu_1,
]

# Intentionally unprofiled: these import-heavy, zero-VRAM tests run in the
# sequential GPU stage so TensorRT-LLM initialization is shared.


def _config(model: str = "org/model") -> SimpleNamespace:
    return SimpleNamespace(model=model, revision=None)


@pytest.mark.parametrize("model_type", sorted(_MM_ROUTING_MODEL_TYPES))
def test_supported_family_uses_the_resolved_marker(
    model_type: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(llm_worker, "_resolve_model_dir", lambda _: "/models/cached")
    monkeypatch.setattr(llm_worker, "resolve_routing_image_token_id", lambda *_: 163605)

    assert _resolve_image_token_id(model_type, _config()) == 163605


def test_unresolved_marker_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm_worker, "resolve_routing_image_token_id", lambda *_: None)

    assert _resolve_image_token_id("qwen3_vl", _config()) is None


def test_missing_binding_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm_worker, "resolve_routing_image_token_id", None)

    assert _resolve_image_token_id("qwen3_vl_moe", _config()) is None


@pytest.mark.parametrize(
    "model_type", ["kimi_k25", "llava_next", "step3p7_vl", "unknown_vlm"]
)
def test_unvalidated_family_skips_the_resolver(
    model_type: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*_: object) -> int:
        raise AssertionError("resolver must not be called")

    monkeypatch.setattr(llm_worker, "resolve_routing_image_token_id", fail)

    assert _resolve_image_token_id(model_type, _config()) is None
