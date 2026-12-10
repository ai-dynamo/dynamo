# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: E402 - optional vLLM dependency is checked before Dynamo imports

import asyncio
import threading
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("vllm.lora.request")

from dynamo.common.lora.runtime import ResolvedLoRA
from dynamo.llm import HttpError
from dynamo.vllm import runtime_lora
from dynamo.vllm.tests.test_vllm_runtime_lora import _coordinator, _request, _snapshot

pytestmark = [
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]


@pytest.mark.asyncio
@pytest.mark.timeout(10)
async def test_validation_timeout_and_shutdown_keep_slot_until_thread_exits(
    monkeypatch, tmp_path
):
    snapshot = _snapshot(tmp_path)
    monkeypatch.setenv("DYN_LORA_MAX_CONCURRENT_RESOLUTIONS", "1")
    handler, coordinator = _coordinator(
        monkeypatch, tmp_path, ResolvedLoRA(snapshot, "digest:immutable")
    )
    coordinator._settings = replace(coordinator.settings, resolve_timeout_seconds=0.1)
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    finish = threading.Event()
    threads = []

    def validate(*_args, **_kwargs):
        threads.append(threading.current_thread().name)
        loop.call_soon_threadsafe(started.set)
        assert finish.wait(timeout=4)
        return snapshot

    monkeypatch.setattr(runtime_lora, "validate_snapshot", validate)
    request = _request("wandb-artifact:///entity/project/adapter:v1")
    waiter = asyncio.create_task(coordinator.ensure_from_request(request, "first"))
    closing = None
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        with pytest.raises(HttpError, match="runtime_lora_resolve_timeout"):
            await asyncio.wait_for(waiter, timeout=2)
        closing = asyncio.create_task(coordinator.close())
        done, _ = await asyncio.wait({closing}, timeout=0.1)
        assert closing not in done
        assert handler._lora_state.runtime_resolution_semaphore.locked()
        assert threads[0].startswith("dynamo-lora-validation")
    finally:
        finish.set()
        await asyncio.gather(waiter, return_exceptions=True)
        if closing is not None:
            await closing
        else:
            await coordinator.close()
    assert not handler._lora_state.runtime_resolution_semaphore.locked()
    handler.engine_client.add_lora.assert_not_awaited()


@pytest.mark.asyncio
async def test_cold_load_timeout_retains_engine_ownership_until_late_completion(
    monkeypatch, tmp_path
):
    snapshot = _snapshot(tmp_path)
    handler, coordinator = _coordinator(
        monkeypatch, tmp_path, ResolvedLoRA(snapshot, "digest:immutable")
    )
    coordinator._settings = replace(coordinator.settings, resolve_timeout_seconds=0.1)
    started = asyncio.Event()
    finish = asyncio.Event()

    async def add_lora(_request):
        started.set()
        await finish.wait()
        return True

    handler.engine_client.add_lora.side_effect = add_lora
    request = _request("wandb-artifact:///entity/project/adapter:v1")
    waiter = asyncio.create_task(coordinator.ensure_from_request(request, "first"))
    await asyncio.wait_for(started.wait(), timeout=2)
    load_task = next(iter(handler._lora_state.runtime_load_tasks.values()))
    try:
        with pytest.raises(HttpError, match="runtime_lora_resolve_timeout") as error:
            await asyncio.wait_for(waiter, timeout=1)
        assert error.value.code == 504
        assert not load_task.done()
        assert handler._pause_lock.locked()
        assert handler._lora_state.runtime_reserved_ids
        assert not handler._lora_state.runtime_pending_admissions
        assert not coordinator._initial_waiters
        handler.engine_client.remove_lora.assert_not_awaited()
    finally:
        finish.set()
        await load_task

    result = await coordinator.ensure_from_request(request, "late-client")
    assert result.lora_name == request["routing"]["lora_name"]
    handler.engine_client.add_lora.assert_awaited_once()
    assert not handler._pause_lock.locked()
    assert not handler._lora_state.runtime_reserved_ids
    await coordinator.close()


@pytest.mark.asyncio
async def test_admission_timeout_includes_initial_eviction_transition_wait(
    monkeypatch, tmp_path
):
    snapshot = _snapshot(tmp_path)
    handler, coordinator = _coordinator(
        monkeypatch, tmp_path, ResolvedLoRA(snapshot, "digest:immutable")
    )
    coordinator._settings = replace(coordinator.settings, resolve_timeout_seconds=0.05)
    request = _request("wandb-artifact:///entity/project/adapter:v1")
    key = request["routing"]["lora_name"]
    transition = asyncio.Event()
    handler._lora_state.runtime_eviction_events[key] = transition
    try:
        with pytest.raises(HttpError, match="runtime_lora_resolve_timeout") as error:
            await asyncio.wait_for(
                coordinator.ensure_from_request(request, "request"), timeout=1
            )
        assert error.value.code == 504
        assert handler._lora_state.runtime_eviction_events[key] is transition
        assert not transition.is_set()
        assert not handler._lora_state.runtime_pending_admissions
        assert not handler._lora_state.runtime_load_tasks
    finally:
        transition.set()
        handler._lora_state.runtime_eviction_events.pop(key)
        await coordinator.close()


@pytest.mark.asyncio
async def test_cold_load_wait_preserves_task_timeout_error(monkeypatch, tmp_path):
    snapshot = _snapshot(tmp_path)
    _handler, coordinator = _coordinator(
        monkeypatch, tmp_path, ResolvedLoRA(snapshot, "digest:immutable")
    )
    coordinator._resolve_validate_and_load = AsyncMock(
        side_effect=TimeoutError("task-owned timeout")
    )
    with pytest.raises(TimeoutError, match="task-owned timeout"):
        await coordinator.ensure_from_request(
            _request("wandb-artifact:///entity/project/adapter:v1"), "request"
        )
    assert not coordinator._initial_waiters
    await coordinator.close()
