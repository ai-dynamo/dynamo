# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio

import pytest

from dynamo.common.lora.manager import runtime_lora_enabled
from dynamo.common.rl import (
    LoRALoadRequest,
    RLAdminValidationError,
    RLRouteRegistry,
    first_endpoint_response,
    register_rl_routes,
    require_lora_load_request,
    require_lora_unload_request,
)

pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]


class _Runtime:
    def __init__(self, system_url: str | None = None) -> None:
        self.system_url = system_url
        self.registered: list[tuple[str, object]] = []

    def system_status_server_url(self) -> str | None:
        return self.system_url

    def register_engine_route(self, name: str, handler: object) -> None:
        self.registered.append((name, handler))


def test_route_registry_describes_routes() -> None:
    runtime = _Runtime("http://worker:8081")
    registry = RLRouteRegistry(runtime)

    async def ping(body: dict) -> dict:
        return {"status": "ok", "body": body}

    registry.add_route("ping", ping)

    routes = asyncio.run(registry.dispatch({"method": "routes"}))
    assert routes == {
        "status": "ok",
        "routes": ["ping"],
        "system_url": "http://worker:8081",
    }

    routes_with_kwargs = asyncio.run(
        registry.dispatch({"method": "routes", "kwargs": {}})
    )
    assert routes_with_kwargs == routes


def test_route_registry_describes_world_size() -> None:
    registry = RLRouteRegistry(_Runtime("http://worker:8081"), world_size=4)

    assert registry.describe() == {
        "status": "ok",
        "routes": [],
        "system_url": "http://worker:8081",
        "world_size": 4,
    }


@pytest.mark.parametrize("world_size", [True, 0, -1, 1.5, "4"])
def test_route_registry_rejects_invalid_world_size(world_size) -> None:
    with pytest.raises(ValueError, match="world_size"):
        RLRouteRegistry(_Runtime(), world_size=world_size)


def test_route_registry_rejects_request_plane_admin_execution() -> None:
    registry = RLRouteRegistry(_Runtime())

    response = asyncio.run(registry.dispatch({"method": "missing"}))

    assert response["status"] == "error"
    assert response["method"] == "missing"
    assert (
        response["message"] == "rl request-plane endpoint only supports method='routes'"
    )


def test_route_registry_rejects_non_object_kwargs_for_routes() -> None:
    registry = RLRouteRegistry(_Runtime())

    response = asyncio.run(registry.dispatch({"method": "routes", "kwargs": []}))

    assert response == {
        "status": "error",
        "method": "routes",
        "message": "rl_dispatch: 'kwargs' must be an object",
    }


def test_register_rl_routes_registers_only_when_rl_enabled() -> None:
    async def route(body: dict) -> dict:
        return {"status": "ok", "body": body}

    routes = {
        "update_weights_from_disk": route,
        "init_weights_update_group": route,
        "pause_generation": route,
    }

    runtime = _Runtime()
    registry = RLRouteRegistry(runtime)
    register_rl_routes(runtime, registry, routes, enable_dispatch=False)

    assert runtime.registered == []
    assert registry.routes == {}

    runtime = _Runtime()
    registry = RLRouteRegistry(runtime)
    register_rl_routes(runtime, registry, routes, enable_dispatch=True)

    assert runtime.registered == list(routes.items())
    assert registry.describe()["routes"] == sorted(routes)


def test_first_endpoint_response_returns_first_chunk() -> None:
    async def endpoint(_body: dict):
        yield {"status": "ok", "value": 1}
        yield {"status": "ok", "value": 2}

    response = asyncio.run(first_endpoint_response(endpoint, {}))

    assert response == {"status": "ok", "value": 1}


def test_lora_load_request_validation() -> None:
    assert require_lora_load_request(
        {"lora_name": "adapter", "source": {"uri": "file:///tmp/adapter"}}
    ) == LoRALoadRequest("adapter", "file:///tmp/adapter")
    assert require_lora_load_request(
        {
            "lora_name": "adapter",
            "source": {"uri": "file:///tmp/adapter"},
            "load_inplace": True,
        }
    ) == LoRALoadRequest("adapter", "file:///tmp/adapter", load_inplace=True)

    try:
        require_lora_load_request({"lora_name": "adapter"})
    except RLAdminValidationError as exc:
        assert str(exc) == "'source' object is required in request"
    else:
        raise AssertionError("expected validation error")


def test_lora_unload_request_validation() -> None:
    assert require_lora_unload_request({"lora_name": "adapter"}) == "adapter"

    try:
        require_lora_unload_request({})
    except RLAdminValidationError as exc:
        assert str(exc) == "'lora_name' is required and must be a string"
    else:
        raise AssertionError("expected validation error")

    # Non-string scalars must be rejected, not str()-coerced.
    for bad in ([], {}, 123, ["adapter"]):
        try:
            require_lora_unload_request({"lora_name": bad})
        except RLAdminValidationError:
            pass
        else:
            raise AssertionError(f"expected validation error for lora_name={bad!r}")


def test_runtime_adapter_names_are_reserved_for_new_loads() -> None:
    runtime_name = "dyn-lora-0123456789abcdef0123456789abcdef"

    with pytest.raises(RLAdminValidationError, match="reserved"):
        require_lora_load_request(
            {"lora_name": runtime_name, "source": {"uri": "file:///adapter"}}
        )

    with pytest.raises(RLAdminValidationError, match="reserved"):
        require_lora_unload_request({"lora_name": runtime_name})


def test_lora_load_request_rejects_non_string_fields() -> None:
    # lora_name / source.uri must be strings (no str() coercion of lists/dicts).
    for req in (
        {"lora_name": ["a"], "source": {"uri": "file:///x"}},
        {"lora_name": "a", "source": {"uri": {}}},
        {"lora_name": "a", "source": {"uri": ["file:///x"]}},
        {"lora_name": "a", "source": {"uri": "file:///x"}, "load_inplace": "true"},
    ):
        try:
            require_lora_load_request(req)
        except RLAdminValidationError:
            pass
        else:
            raise AssertionError(f"expected validation error for {req!r}")


def test_lora_load_request_rejects_runtime_delimiter_when_enabled(monkeypatch) -> None:
    request = {
        "lora_name": "base|adapter",
        "source": {"uri": "file:///tmp/adapter"},
    }

    monkeypatch.delenv("DYN_LORA_RUNTIME_LOAD_ENABLED", raising=False)
    assert require_lora_load_request(request) == LoRALoadRequest(
        "base|adapter", "file:///tmp/adapter"
    )

    monkeypatch.setenv("DYN_LORA_RUNTIME_LOAD_ENABLED", "true")
    with pytest.raises(RLAdminValidationError, match="reserved"):
        require_lora_load_request(request)


@pytest.mark.parametrize("value", ["on", " true ", "false"])
def test_lora_name_restriction_uses_runtime_enablement_parser(monkeypatch, value):
    monkeypatch.setenv("DYN_LORA_RUNTIME_LOAD_ENABLED", value)
    request = {"lora_name": "base|adapter", "source": {"uri": "file:///adapter"}}
    if runtime_lora_enabled():
        with pytest.raises(RLAdminValidationError, match="reserved"):
            require_lora_load_request(request)
    else:
        assert require_lora_load_request(request) == LoRALoadRequest(
            "base|adapter", "file:///adapter"
        )
