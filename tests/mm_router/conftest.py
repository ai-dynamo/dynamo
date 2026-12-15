# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared fixtures for multimodal router integration tests."""

import importlib.util

import pytest

from tests.conftest import EtcdServer, NatsServer


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    if config.option.collectonly:
        return
    glm_vllm_items = [
        item
        for item in items
        if item.path.name == "test_router_rust_mm_glm5_next_e2e.py"
        and item.get_closest_marker("vllm") is not None
        and item.get_closest_marker("skip") is None
    ]
    if not glm_vllm_items or importlib.util.find_spec("vllm") is None:
        return
    glm5next_mm = importlib.import_module("vllm.models.glm5next.common.multimodal")
    if hasattr(glm5next_mm, "Glm5NextProfilingProcessor"):
        skip = pytest.mark.skip(
            reason="GLM-5-Next images on the in-process vLLM worker need #20338"
        )
        for item in glm_vllm_items:
            item.add_marker(skip)


@pytest.fixture(scope="module")
def mm_runtime_services(request):
    """Run isolated discovery services and restore the caller's environment."""
    with (
        NatsServer(request, port=0) as nats,
        EtcdServer(request, port=0) as etcd,
        pytest.MonkeyPatch.context() as monkeypatch,
    ):
        monkeypatch.setenv("NATS_SERVER", f"nats://localhost:{nats.port}")
        monkeypatch.setenv("ETCD_ENDPOINTS", f"http://localhost:{etcd.port}")
        yield
