# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for TRT-LLM sleep/wake handler logic.

Tests cover in-flight tracking, reject-flag, and sleep/wake delegation to
TRTLLMEnginePauseController without requiring a real GPU or TRT-LLM engine.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, call

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip(
        "Skipping: CUDA not available (tensorrt_llm import requires GPU).",
        allow_module_level=True,
    )
pytest.importorskip(
    "dynamo._core",
    reason="dynamo Rust Python bindings are required for HandlerBase",
)
pytest.importorskip(
    "dynamo.nixl_connect",
    reason="NIXL bindings are required to import HandlerBase",
)
pytest.importorskip("tensorrt_llm")

from dynamo.trtllm.request_handlers.handler_base import (  # noqa: E402
    HandlerBase,
    TRTLLMEnginePauseController,
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.trtllm,
    pytest.mark.pre_merge,
    pytest.mark.gpu_0,
]


# ---------------------------------------------------------------------------
# Test fixture helpers
# ---------------------------------------------------------------------------


class _ConcreteHandler(HandlerBase):
    async def generate(self, request, context):
        yield {}


def _make_handler() -> _ConcreteHandler:
    """Create a HandlerBase subclass with mocked pause controller and endpoint."""
    handler = _ConcreteHandler.__new__(_ConcreteHandler)
    handler.generate_endpoint = SimpleNamespace(
        unregister_endpoint_instance=AsyncMock(),
        register_endpoint_instance=AsyncMock(),
    )
    handler._pause_lock = asyncio.Lock()
    handler._inflight_lock = asyncio.Lock()
    handler._inflight_requests = 0
    handler._no_inflight_requests = asyncio.Event()
    handler._no_inflight_requests.set()
    handler._reject_new_requests = False
    handler.first_token_source = None
    # Mock the pause controller that release/resume delegate to.
    # pause side_effect mirrors the real implementation;
    # tests don't need to manually update state after a release call.
    handler._pause_controller = MagicMock()
    handler._pause_controller.is_paused = False
    handler._pause_controller.needs_resume_recovery = False

    async def _pause(tags=None):
        handler._pause_controller.is_paused = True
        return True

    handler._pause_controller.pause = AsyncMock(side_effect=_pause)
    handler._pause_controller.resume = AsyncMock(return_value=True)
    handler._pause_controller.mark_resumed = MagicMock()
    return handler


# ---------------------------------------------------------------------------
# TRTLLMEnginePauseController recovery state
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pause_tracks_partial_state_for_resume_recovery():
    controller = TRTLLMEnginePauseController(MagicMock())
    controller._collective_rpc = MagicMock()
    controller._release_gms_weights = MagicMock(
        side_effect=RuntimeError("weights failed")
    )
    controller._restore_gms_weights = MagicMock()

    with pytest.raises(RuntimeError, match="weights failed"):
        await controller.pause()

    assert controller.is_paused is False
    assert controller.needs_resume_recovery is True

    resumed = await controller.resume()

    assert resumed is True
    controller._collective_rpc.assert_has_calls(
        [call("sleep", ["kv_cache"]), call("wakeup", ["kv_cache"])]
    )
    controller._restore_gms_weights.assert_called_once_with()
    controller.mark_resumed()
    assert controller.needs_resume_recovery is False


@pytest.mark.asyncio
async def test_resume_restores_completed_pause_domains():
    controller = TRTLLMEnginePauseController(MagicMock())
    controller._collective_rpc = MagicMock()
    controller._release_gms_weights = MagicMock()
    controller._restore_gms_weights = MagicMock()

    assert await controller.pause(["kv_cache"]) is True

    resumed = await controller.resume(["weights"])

    assert resumed is True
    controller._collective_rpc.assert_has_calls(
        [call("sleep", ["kv_cache"]), call("wakeup", ["kv_cache"])]
    )
    controller._restore_gms_weights.assert_not_called()
    controller.mark_resumed()
    assert controller.is_paused is False
    assert controller.needs_resume_recovery is False


# ---------------------------------------------------------------------------
# In-flight tracking
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mark_request_started_respects_reject_flag():
    handler = _make_handler()
    await handler._set_reject_new_requests(True)
    assert not await handler._mark_request_started()
    assert handler._inflight_requests == 0


@pytest.mark.asyncio
async def test_mark_request_started_and_finished():
    handler = _make_handler()
    assert await handler._mark_request_started()
    assert handler._inflight_requests == 1
    assert not handler._no_inflight_requests.is_set()
    await handler._mark_request_finished()
    assert handler._inflight_requests == 0
    assert handler._no_inflight_requests.is_set()


@pytest.mark.asyncio
async def test_mark_request_finished_is_idempotent():
    handler = _make_handler()
    # Extra call when count is already 0 must not underflow
    await handler._mark_request_finished()
    assert handler._inflight_requests == 0


# ---------------------------------------------------------------------------
# release_memory_occupation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_release_is_noop_when_already_paused():
    handler = _make_handler()
    handler._pause_controller.is_paused = True
    result = await handler.release_memory_occupation({})
    assert result["status"] == "ok"
    assert "already released" in result["message"]
    handler._pause_controller.pause.assert_not_called()


@pytest.mark.asyncio
async def test_release_returns_error_for_non_numeric_timeout():
    handler = _make_handler()
    result = await handler.release_memory_occupation({"timeout_s": "bad"})
    assert result["status"] == "error"


@pytest.mark.asyncio
async def test_release_delegates_to_pause_controller():
    handler = _make_handler()
    result = await handler.release_memory_occupation({})
    assert result["status"] == "ok"
    handler._pause_controller.pause.assert_awaited_once_with(None)


@pytest.mark.asyncio
async def test_release_passes_tags_to_controller():
    handler = _make_handler()
    result = await handler.release_memory_occupation({"tags": ["weights"]})
    assert result["status"] == "ok"
    handler._pause_controller.pause.assert_awaited_once_with(["weights"])


@pytest.mark.asyncio
async def test_release_unregisters_endpoint_and_restores_on_error():
    handler = _make_handler()
    handler._pause_controller.pause = AsyncMock(
        side_effect=RuntimeError("engine error")
    )
    result = await handler.release_memory_occupation({})
    assert result["status"] == "error"
    handler.generate_endpoint.unregister_endpoint_instance.assert_called_once()
    handler.generate_endpoint.register_endpoint_instance.assert_called_once()
    assert not handler._reject_new_requests


@pytest.mark.asyncio
async def test_release_rejected_while_resume_recovery_pending():
    handler = _make_handler()
    # A prior release left the controller half-paused; pause() would no-op.
    handler._pause_controller.needs_resume_recovery = True

    result = await handler.release_memory_occupation({})

    assert result["status"] == "error"
    assert "resume_memory_occupation required" in result["message"]
    handler._pause_controller.pause.assert_not_called()
    handler.generate_endpoint.unregister_endpoint_instance.assert_not_called()


@pytest.mark.asyncio
async def test_release_recovers_partial_pause_before_restoring_endpoint():
    handler = _make_handler()

    async def _pause_failed(tags=None):
        handler._pause_controller.needs_resume_recovery = True
        raise RuntimeError("engine error")

    async def _resume(tags=None):
        handler._pause_controller.needs_resume_recovery = False
        return True

    handler._pause_controller.pause = AsyncMock(side_effect=_pause_failed)
    handler._pause_controller.resume = AsyncMock(side_effect=_resume)

    result = await handler.release_memory_occupation({})

    assert result["status"] == "error"
    handler._pause_controller.resume.assert_awaited_once_with(None)
    handler._pause_controller.mark_resumed.assert_called_once_with()
    handler.generate_endpoint.unregister_endpoint_instance.assert_called_once()
    handler.generate_endpoint.register_endpoint_instance.assert_called_once()
    assert not handler._reject_new_requests


# ---------------------------------------------------------------------------
# resume_memory_occupation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_resume_is_noop_when_not_paused():
    handler = _make_handler()
    result = await handler.resume_memory_occupation({})
    assert result["status"] == "ok"
    assert "already resumed" in result["message"]
    handler._pause_controller.resume.assert_not_called()


@pytest.mark.asyncio
async def test_release_and_resume_round_trip():
    handler = _make_handler()
    release = await handler.release_memory_occupation({})
    assert release["status"] == "ok"

    resume = await handler.resume_memory_occupation({})
    assert resume["status"] == "ok"
    handler._pause_controller.resume.assert_awaited_once()
    handler._pause_controller.mark_resumed.assert_called_once()
    assert not handler._reject_new_requests
    handler.generate_endpoint.register_endpoint_instance.assert_called_once()


@pytest.mark.asyncio
async def test_resume_passes_tags_to_controller():
    handler = _make_handler()
    handler._pause_controller.is_paused = True
    result = await handler.resume_memory_occupation({"tags": ["kv_cache"]})
    assert result["status"] == "ok"
    handler._pause_controller.resume.assert_awaited_once_with(["kv_cache"])


@pytest.mark.asyncio
async def test_resume_retries_reregistration_after_partial_pause_recovery_failure():
    """Transient register_endpoint_instance() failure after partial-pause
    engine recovery must leave resume_memory_occupation retryable instead of
    early-returning 'Memory already resumed' with the endpoint unregistered.
    """
    handler = _make_handler()
    controller = TRTLLMEnginePauseController(MagicMock())
    controller._collective_rpc = MagicMock()
    controller._release_gms_weights = MagicMock(
        side_effect=RuntimeError("weights release failed")
    )
    controller._restore_gms_weights = MagicMock(
        side_effect=RuntimeError("weights restore failed")
    )
    handler._pause_controller = controller

    # Partial pause fails on weights and rollback resume also fails, leaving
    # is_paused=False, needs_resume_recovery=True, endpoint unregistered, and
    # _reject_new_requests=True.
    release_res = await handler.release_memory_occupation({})
    assert release_res["status"] == "error"
    assert controller.is_paused is False
    assert controller.needs_resume_recovery is True
    assert handler._reject_new_requests is True
    handler.generate_endpoint.unregister_endpoint_instance.assert_awaited_once()

    # Engine recovery succeeds (clearing _pending_resume_tags), but discovery
    # re-registration fails transiently.
    controller._restore_gms_weights = MagicMock()
    handler.generate_endpoint.register_endpoint_instance = AsyncMock(
        side_effect=RuntimeError("discovery write timeout")
    )
    first_resume = await handler.resume_memory_occupation({})
    assert first_resume["status"] == "error"
    assert controller.is_paused is False
    assert controller.needs_resume_recovery is False
    assert handler._reject_new_requests is True

    # Retry once discovery recovers: must re-register endpoint and re-enable
    # admission without redundantly re-running engine wakeup.
    handler.generate_endpoint.register_endpoint_instance = AsyncMock()
    controller._restore_gms_weights.reset_mock()
    controller._collective_rpc.reset_mock()

    second_resume = await handler.resume_memory_occupation({})
    assert second_resume == {"status": "ok", "message": "Memory resumed"}
    handler.generate_endpoint.register_endpoint_instance.assert_awaited_once()
    controller._restore_gms_weights.assert_not_called()
    controller._collective_rpc.assert_not_called()
    assert handler._reject_new_requests is False

    third_resume = await handler.resume_memory_occupation({})
    assert third_resume == {"status": "ok", "message": "Memory already resumed"}
    handler.generate_endpoint.register_endpoint_instance.assert_awaited_once()


@pytest.mark.asyncio
async def test_resume_recovers_after_release_rollback_reregister_failure():
    """If release_memory_occupation rollback fails to re-register the endpoint,
    a subsequent resume_memory_occupation must complete re-registration and
    re-enable request admission.
    """
    handler = _make_handler()
    handler._pause_controller.pause = AsyncMock(
        side_effect=RuntimeError("engine error")
    )
    handler.generate_endpoint.register_endpoint_instance = AsyncMock(
        side_effect=RuntimeError("discovery unavailable")
    )

    release_res = await handler.release_memory_occupation({})
    assert release_res["status"] == "error"
    assert handler._reject_new_requests is True
    handler.generate_endpoint.unregister_endpoint_instance.assert_awaited_once()

    handler.generate_endpoint.register_endpoint_instance = AsyncMock()
    resume_res = await handler.resume_memory_occupation({})
    assert resume_res == {"status": "ok", "message": "Memory resumed"}
    handler.generate_endpoint.register_endpoint_instance.assert_awaited_once()
    handler._pause_controller.resume.assert_not_awaited()
    assert handler._reject_new_requests is False


@pytest.mark.asyncio
async def test_release_rollback_reregisters_when_unregister_raises():
    """When unregister_endpoint_instance() raises (e.g., discovery applied
    removal before failing), rollback must still attempt re-registration and
    leave resume_memory_occupation() retryable if that re-registration fails.
    """
    handler = _make_handler()
    handler.generate_endpoint.unregister_endpoint_instance = AsyncMock(
        side_effect=RuntimeError("discovery write failed after apply")
    )

    result = await handler.release_memory_occupation({})
    assert result["status"] == "error"
    handler.generate_endpoint.register_endpoint_instance.assert_awaited_once()
    assert handler._endpoint_unregistered is False
    assert handler._reject_new_requests is False

    handler.generate_endpoint.register_endpoint_instance = AsyncMock(
        side_effect=RuntimeError("discovery unavailable")
    )
    failed_rollback = await handler.release_memory_occupation({})
    assert failed_rollback["status"] == "error"
    assert handler._endpoint_unregistered is True
    assert handler._reject_new_requests is True

    handler.generate_endpoint.register_endpoint_instance = AsyncMock()
    resume_res = await handler.resume_memory_occupation({})
    assert resume_res == {"status": "ok", "message": "Memory resumed"}
    handler.generate_endpoint.register_endpoint_instance.assert_awaited_once()
    assert handler._endpoint_unregistered is False
    assert handler._reject_new_requests is False


# ---------------------------------------------------------------------------
# generate_locally inflight guard
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_generate_locally_rejected_when_sleeping():
    handler = _make_handler()
    handler._reject_new_requests = True

    chunks = []
    ctx = MagicMock()
    async for chunk in handler.generate_locally({"token_ids": []}, ctx):
        chunks.append(chunk)

    assert len(chunks) == 1
    assert "error" in str(chunks[0].get("finish_reason", ""))
