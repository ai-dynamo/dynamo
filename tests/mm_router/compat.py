# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib

import pytest

from dynamo.vllm._compat import glm5next_image_skip_reason


def skip_incompatible_glm_items(config, items):
    if config.option.collectonly:
        return
    glm_items = [
        item
        for item in items
        if item.path.name == "test_router_rust_mm_glm5_next_e2e.py"
        and item.get_closest_marker("skip") is None
    ]
    for backend in ("vllm", "sglang"):
        backend_items = [
            item for item in glm_items if item.get_closest_marker(backend) is not None
        ]
        if not backend_items:
            continue
        if backend == "vllm":
            reason = glm5next_image_skip_reason()
        else:
            compat = importlib.import_module("dynamo.sglang._compat")
            reason = (
                "exact SGLang image routing needs #17082"
                if compat.sglang_has_wide_mm_pad_values()
                else None
            )
        if reason:
            for item in backend_items:
                item.add_marker(pytest.mark.skip(reason=reason))
