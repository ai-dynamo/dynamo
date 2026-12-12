# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""API regression coverage for the TensorRT-LLM GMS model loader patch."""

import pytest
from _deps import HAS_GMS, HAS_TORCH

if not HAS_GMS:
    pytest.skip(
        "gpu_memory_service package is not available in this test image",
        allow_module_level=True,
    )

if not HAS_TORCH:
    pytest.skip("torch is required", allow_module_level=True)

from gpu_memory_service.integrations.trtllm import model_loader

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.trtllm,
    pytest.mark.core,
    pytest.mark.gpu_0,
]


def test_patch_model_loader_wraps_installed_model_loader(monkeypatch):
    """The patch applies to the installed TensorRT-LLM and delegates when GMS is off."""
    # On CPU-only runners the import fails with ImportError for libcuda.so.1.
    trt_loader = pytest.importorskip(
        "tensorrt_llm._torch.pyexecutor.model_loader", exc_type=ImportError
    )

    calls = []

    def original_load(self, checkpoint_dir, checkpoint_loader):
        calls.append((self, checkpoint_dir, checkpoint_loader))
        return "loaded"

    monkeypatch.setattr(trt_loader.ModelLoader, "load", original_load)
    monkeypatch.setattr(model_loader, "_model_loader_patched", False)
    monkeypatch.setattr(model_loader, "_gms_enabled", False)

    model_loader.patch_model_loader()

    assert trt_loader.ModelLoader.load is not original_load
    loader, checkpoint_loader = object(), object()
    assert trt_loader.ModelLoader.load(loader, "/ckpt", checkpoint_loader) == "loaded"
    assert calls == [(loader, "/ckpt", checkpoint_loader)]
