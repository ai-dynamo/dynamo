# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

pytest.importorskip("vllm.lora.request")

from dynamo.common.lora.manager import LoRAInfo  # noqa: E402
from dynamo.vllm import handlers  # noqa: E402
from dynamo.vllm import lora_lifecycle, lora_state  # noqa: E402
from dynamo.vllm.tests.test_vllm_legacy_lora import _make_prefill_handler  # noqa: E402

pytestmark = [
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.core,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.timeout(10),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("max_cpu_loras", [None, 2])
async def test_standard_handler_preserves_administrative_registration_capacity(
    monkeypatch, enabled, max_cpu_loras
):
    monkeypatch.delenv("DYN_LORA_RUNTIME_LOAD_ENABLED", raising=False)
    config = handlers.Config()
    config.model = "base"
    config.engine_args = SimpleNamespace(
        model="base",
        load_format="auto",
        trust_remote_code=False,
        enable_lora=enabled,
        max_loras=1,
        max_cpu_loras=max_cpu_loras,
    )
    engine = SimpleNamespace(
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(
                data_parallel_external_lb=True, data_parallel_rank=0
            )
        )
    )
    monkeypatch.setattr(handlers, "VllmEngineMonitor", Mock())
    monkeypatch.setattr(handlers, "VllmMultimodalRequestProcessor", Mock())

    handler = handlers.DecodeWorkerHandler(
        runtime=Mock(), config=config, engine=engine, default_sampling_params=None
    )

    assert handler._lora_capacity is None
    if enabled:
        handler._lora_state.loaded_loras = {
            "first": LoRAInfo(id=1, path="/cache/first"),
            "second": LoRAInfo(id=2, path="/cache/second"),
        }
        reserved_id = await handler._reserve_admin_lora_slot(
            "third", handler._lora_capacity
        )
        assert reserved_id is not None
        assert reserved_id not in (1, 2)
        assert handler._lora_state.loaded_loras["third"].id == -1


@pytest.mark.asyncio
@pytest.mark.parametrize("quarantined", [False, True])
async def test_admin_name_cannot_reclaim_quarantined_rollback_id(
    monkeypatch, quarantined
):
    handler = _make_prefill_handler()
    if quarantined:
        handler._lora_state.rollback_reserved_ids.add(123)
        handler._lora_state.uncertain_engine_lora_ids.add(123)
    monkeypatch.setattr(handlers, "lora_name_to_id", lambda _name: 123)

    reserved = await handler._reserve_admin_lora_slot("<rollback-reserved>", None)

    assert reserved == (124 if quarantined else 123)
    if quarantined:
        assert 123 in handler._lora_state.rollback_reserved_ids
        assert 123 in handler._lora_state.uncertain_engine_lora_ids


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "generation_error", [None, RuntimeError("engine failed"), GeneratorExit()]
)
@pytest.mark.parametrize("cleanup_fails", [False, True])
async def test_cleanup_error_preserves_generation_failure(
    generation_error, cleanup_fails, caplog
):
    handler = _make_prefill_handler()
    handler._lora_state.loaded_loras["adapterA"] = LoRAInfo(
        id=123, path="/cache/adapter"
    )
    cleanup_error = ValueError("private-provider-detail")

    class FailingGenerator:
        def __aiter__(self):
            return self

        async def __anext__(self):
            if generation_error is not None:
                raise generation_error
            raise StopAsyncIteration

        async def aclose(self):
            if cleanup_fails:
                raise cleanup_error

    admission = handler._generate_with_lora_admission_lock(
        handler._resolve_lora_request("adapterA"), lambda _: FailingGenerator()
    )
    expected = generation_error or (
        cleanup_error if cleanup_fails else StopAsyncIteration()
    )
    with pytest.raises(type(expected)) as error:
        await anext(admission)
    if not isinstance(expected, StopAsyncIteration):
        assert error.value is expected
    assert handler._lora_state.active_requests == {}
    assert "private-provider-detail" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("load_inplace", [False, True])
async def test_hot_swap_download_does_not_block_same_adapter_admission(
    monkeypatch, load_inplace
):
    handler = _make_prefill_handler()
    old_info = LoRAInfo(id=123, path="/cache/old")
    handler._lora_state.loaded_loras["adapter"] = old_info
    handler._lora_enabled = True
    started = asyncio.Event()
    finish = asyncio.Event()

    async def download(_uri):
        started.set()
        await finish.wait()
        return True, "/cache/new"

    async def generate(request):
        yield request.lora_path

    handler._resolve_lora_source_path = download
    monkeypatch.setenv("DYN_LORA_HOTSWAP_ENABLED", "true")

    async def swap():
        return [
            response
            async for response in handler.load_lora(
                {
                    "lora_name": "adapter",
                    "source": {"uri": "file:///new"},
                    "load_inplace": load_inplace,
                }
            )
        ]

    swapping = asyncio.create_task(swap())
    try:
        await started.wait()
        admission = handler._generate_with_lora_admission_lock(
            handler._resolve_lora_request("adapter"), generate
        )
        try:
            assert await asyncio.wait_for(anext(admission), 0.5) == old_info.path
        finally:
            await admission.aclose()
    finally:
        finish.set()
        await asyncio.wait_for(swapping, 1)
    assert swapping.result()[-1]["status"] == "success"
    assert handler._lora_state.loaded_loras["adapter"].path == "/cache/new"


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["swap", "unload"])
async def test_admin_drain_timeout_preserves_serving_adapter(monkeypatch, operation):
    handler = _make_prefill_handler()
    old_info = LoRAInfo(id=123, path="/cache/old")
    handler._lora_state.loaded_loras["adapter"] = old_info
    handler._engine_loaded_loras.add("adapter")
    handler._lora_state.begin_request("adapter")
    handler._resolve_lora_source_path = AsyncMock(return_value=(True, "/cache/new"))
    handler._unregister_lora_discovery = AsyncMock()
    monkeypatch.setenv("DYN_LORA_HOTSWAP_ENABLED", "true")
    monkeypatch.setattr(lora_state, "_ADMIN_LORA_DRAIN_TIMEOUT_S", 0.02, raising=False)

    stream = (
        handler.load_lora({"lora_name": "adapter", "source": {"uri": "file:///new"}})
        if operation == "swap"
        else handler.unload_lora({"lora_name": "adapter"})
    )
    try:
        result = await asyncio.wait_for(anext(stream), 0.5)
    finally:
        await stream.aclose()
        handler._lora_state.end_request("adapter")

    assert result["status"] == "error"
    assert "drain" in result["message"].lower()
    assert handler._lora_state.loaded_loras["adapter"] == old_info
    handler._unregister_lora_discovery.assert_not_awaited()
    handler.engine_client.remove_lora.assert_not_awaited()


@pytest.mark.asyncio
async def test_cancelled_admin_load_waiting_for_pause_never_submits(monkeypatch):
    handler = _make_prefill_handler()
    handler.config.disaggregation_mode = handlers.DisaggregationMode.AGGREGATED
    handler._resolve_lora_source_path = AsyncMock(return_value=(True, "/cache/new"))
    handler._register_lora_discovery = AsyncMock()

    async def load():
        return [
            result
            async for result in handler.load_lora(
                {"lora_name": "adapter", "source": {"uri": "file:///new"}}
            )
        ]

    async with handler._pause_lock:
        loading = asyncio.create_task(load())
        await asyncio.sleep(0)
        assert handler._lora_state.loaded_loras["adapter"].id == -1
        loading.cancel()
        done, _ = await asyncio.wait({loading}, timeout=0.5)
        completed_while_paused = loading in done
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(loading, 1)
    assert completed_while_paused
    assert "adapter" not in handler._lora_state.loaded_loras
    handler.engine_client.add_lora.assert_not_called()


@pytest.mark.asyncio
async def test_cancelled_unload_waiting_for_pause_restores_discovery():
    handler = _make_prefill_handler()
    old_info = LoRAInfo(id=123, path="/cache/old")
    handler._lora_state.loaded_loras["adapter"] = old_info
    handler._engine_loaded_loras.add("adapter")
    unregister_started = asyncio.Event()
    finish_unregister = asyncio.Event()
    remove_queued = asyncio.Event()

    class ObservedPauseLock(asyncio.Lock):
        async def acquire(self):
            if self.locked():
                remove_queued.set()
            return await super().acquire()

    handler._pause_lock = ObservedPauseLock()

    async def unregister(_name):
        unregister_started.set()
        await finish_unregister.wait()

    handler._unregister_lora_discovery = unregister
    handler._register_lora_discovery = AsyncMock()
    stream = handler.unload_lora({"lora_name": "adapter"})
    unloading = asyncio.ensure_future(anext(stream))
    try:
        await unregister_started.wait()
        async with handler._pause_lock:
            finish_unregister.set()
            await remove_queued.wait()
            unloading.cancel()
            done, _ = await asyncio.wait({unloading}, timeout=0.5)
            assert unloading in done
        assert unloading.cancelled()
        assert handler._lora_state.loaded_loras["adapter"] == old_info
        handler._register_lora_discovery.assert_awaited_once_with("adapter", 123)
        handler.engine_client.remove_lora.assert_not_called()
    finally:
        finish_unregister.set()
        await asyncio.gather(unloading, return_exceptions=True)
        await stream.aclose()


@pytest.mark.asyncio
async def test_admin_rpc_timeout_quarantines_candidate_and_releases_pause_lock(
    monkeypatch,
):
    handler = _make_prefill_handler()
    handler.config.disaggregation_mode = handlers.DisaggregationMode.AGGREGATED
    handler._resolve_lora_source_path = AsyncMock(return_value=(True, "/cache/new"))
    handler._register_lora_discovery = AsyncMock()
    monkeypatch.setattr(handlers, "lora_name_to_id", lambda _name: 123)
    monkeypatch.setattr(
        lora_lifecycle, "_ADMIN_LORA_RPC_TIMEOUT_S", 0.02, raising=False
    )
    unblock = asyncio.Event()

    async def blocked_add(_request):
        await unblock.wait()
        return True

    handler.engine_client.add_lora.side_effect = blocked_add
    stream = handler.load_lora(
        {"lora_name": "adapter", "source": {"uri": "file:///new"}}
    )
    loading = asyncio.ensure_future(anext(stream))
    try:
        done, _ = await asyncio.wait({loading}, timeout=0.5)
        assert loading in done
        assert loading.result()["status"] == "error"
        assert not handler._pause_lock.locked()
        assert handler._lora_state.uncertain_engine_lora_ids == {123}
        assert handler._lora_state.rollback_reserved_ids == {123}
        assert "adapter" not in handler._lora_state.loaded_loras
        retry = await anext(
            handler.load_lora(
                {"lora_name": "adapter", "source": {"uri": "file:///new"}}
            )
        )
        assert "quarantined" in retry["message"]
        handler.engine_client.add_lora.assert_awaited_once()
        handler._register_lora_discovery.assert_not_awaited()
    finally:
        unblock.set()
        await asyncio.gather(loading, return_exceptions=True)
        await stream.aclose()


@pytest.mark.asyncio
async def test_unsettled_discovery_write_blocks_compensation_and_retry(monkeypatch):
    handler = _make_prefill_handler()
    handler._resolve_lora_source_path = AsyncMock(return_value=(True, "/cache/new"))
    handler._unregister_lora_discovery = AsyncMock()
    monkeypatch.setattr(
        lora_lifecycle, "_ADMIN_LORA_RPC_TIMEOUT_S", 0.02, raising=False
    )
    unblock = asyncio.Event()
    finished = asyncio.Event()

    async def register(_name, _id):
        await unblock.wait()
        finished.set()

    handler._register_lora_discovery = AsyncMock(side_effect=register)

    async def load():
        return [
            result
            async for result in handler.load_lora(
                {"lora_name": "adapter", "source": {"uri": "file:///new"}}
            )
        ]

    loading = asyncio.create_task(load())
    try:
        done, _ = await asyncio.wait({loading}, timeout=0.5)
        assert loading in done
        assert loading.result()[-1]["status"] == "error"
        assert "adapter" in handler._lora_state.loaded_loras
        assert (await load())[-1]["status"] == "error"
        handler._register_lora_discovery.assert_awaited_once()
        handler._unregister_lora_discovery.assert_not_awaited()
    finally:
        unblock.set()
        await asyncio.gather(loading, return_exceptions=True)
        await finished.wait()
    assert (await load())[-1]["status"] == "success"
