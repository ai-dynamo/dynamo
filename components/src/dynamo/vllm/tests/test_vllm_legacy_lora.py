# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""vLLM worker-factory LoRA lifecycle tests."""

import asyncio
import gc
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("vllm.lora.request")

from vllm.config import StructuredOutputsConfig  # noqa: E402

from dynamo.common.constants import (  # noqa: E402
    KV_HINT_TRANSFER_CAPABILITY_KEY,
    KV_HINT_TRANSFER_SOURCE_CONTROL_ENDPOINTS_RUNTIME_KEY,
    DisaggregationMode,
)
from dynamo.common.lora.manager import LoRAInfo  # noqa: E402
from dynamo.llm import ModelType, WorkerType  # noqa: E402
from dynamo.vllm import handlers as handlers_mod  # noqa: E402
from dynamo.vllm.cache_info import DYNAMO_KV_EVENT_BLOCK_SIZE_KEY  # noqa: E402
from dynamo.vllm.lora_state import RuntimeLoRAInfo  # noqa: E402

pytestmark = [
    pytest.mark.unit,
    pytest.mark.core,
    pytest.mark.vllm,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]


def _make_prefill_handler():
    handler = handlers_mod.PrefillWorkerHandler.__new__(
        handlers_mod.PrefillWorkerHandler
    )
    handler.config = SimpleNamespace(
        disaggregation_mode=DisaggregationMode.PREFILL,
        route_to_encoder=False,
        enable_multimodal=False,
        model="/models/base",
        dyn_tool_call_parser=None,
        dyn_reasoning_parser=None,
        engine_args=SimpleNamespace(block_size=16, max_loras=4, model="/models/base"),
        use_kv_events=True,
    )
    handler.engine_client = SimpleNamespace(
        add_lora=AsyncMock(return_value=True),
        remove_lora=AsyncMock(return_value=True),
        reset_prefix_cache=AsyncMock(return_value=True),
        # LoRA MDC registration reads the engine-actual main-attention block
        # size from here (hybrid-attention models inflate it past the CLI's
        # engine_args.block_size=16 above).
        vllm_config=SimpleNamespace(
            additional_config={DYNAMO_KV_EVENT_BLOCK_SIZE_KEY: 1056},
            cache_config=SimpleNamespace(block_size=16),
            lora_config=None,
            structured_outputs_config=StructuredOutputsConfig(backend="auto"),
        ),
    )
    handler.generate_endpoint = object()
    handler.model_max_len = 8192
    # Initialize LoRA state
    from dynamo.vllm.lora_state import LoRAState

    handler._lora_capacity = None
    handler._lora_capacity_guard = asyncio.Lock()
    handler.engine_args = handler.config.engine_args
    handler.dp_range = (0, 1)
    handler._served_model_name = "llama2-7b"
    handler._served_model_aliases = ("llama2-7b-alias",)
    handler._lora_state = LoRAState()
    handler._engine_loaded_loras = set()
    handler._lora_capacity_guard = asyncio.Lock()
    handler._pause_lock = asyncio.Lock()
    handler._paused = False
    return handler


@pytest.mark.asyncio
async def test_prefill_load_records_and_publishes_without_eager_engine_add(
    monkeypatch,
):
    handler = _make_prefill_handler()
    manager = SimpleNamespace(
        download_lora=AsyncMock(
            return_value={"status": "success", "local_path": "/cache/adapter"}
        )
    )
    register = AsyncMock()
    monkeypatch.delenv("DYN_LORA_HOTSWAP_ENABLED", raising=False)
    monkeypatch.setattr(handlers_mod, "get_lora_manager", lambda: manager)
    monkeypatch.setattr(handlers_mod, "lora_name_to_id", lambda _name: 123)
    monkeypatch.setattr(handlers_mod, "register_model", register)

    results = [
        result
        async for result in handler.load_lora(
            {"lora_name": "adapterA", "source": {"uri": "file:///adapter"}}
        )
    ]

    assert results[-1]["status"] == "success"
    handler.engine_client.add_lora.assert_not_awaited()
    assert handler._lora_state.loaded_loras["adapterA"] == LoRAInfo(
        id=123, path="/cache/adapter"
    )
    register.assert_awaited_once()
    kwargs = register.await_args.kwargs
    assert str(kwargs["model_type"]) == str(ModelType.Prefill)
    assert kwargs["worker_type"] == WorkerType.Prefill
    assert kwargs["needs"] == [[WorkerType.Decode]]
    assert kwargs["ignore_weights"] is True
    runtime_config = kwargs["runtime_config"]
    assert runtime_config.context_length == 8192
    assert runtime_config.runtime_data["vllm_structured_output_backend"] == '"auto"'
    assert runtime_config.runtime_data["vllm_structural_tag_format_supported"] == "true"
    token_budget = json.loads(runtime_config.runtime_data["token_budget"])
    assert token_budget["combined_limit"] == 8192
    assert runtime_config.kv_event_publishing_enabled is True
    # The adapter card must carry the engine-actual main-attention block size,
    # not engine_args.block_size (16) — see #11866.
    assert kwargs["kv_cache_block_size"] == 1056


@pytest.mark.asyncio
async def test_prefill_lora_registration_preserves_worker_dp_range(monkeypatch):
    # LoRA registration builds a fresh ModelRuntimeConfig for the adapter card.
    # This checks that a parent worker owning global DP ranks 4 and 5 publishes
    # the same range on the LoRA card, with local control ports mapped onto
    # global endpoints as {"4": "tcp://...:24000", "5": "tcp://...:24001"}.
    handler = _make_prefill_handler()
    handler.dp_range = (4, 2)
    handler.config.engine_args.kv_transfer_config = SimpleNamespace(
        kv_connector_extra_config={
            "secondary_tiers": [
                {
                    "type": "custom",
                    "router_capabilities": [KV_HINT_TRANSFER_CAPABILITY_KEY],
                    "control_advertise_host": "worker-a",
                    "control_ports": ["24000", "24001"],
                }
            ]
        }
    )
    manager = SimpleNamespace(
        download_lora=AsyncMock(
            return_value={"status": "success", "local_path": "/cache/adapter"}
        )
    )
    register = AsyncMock()
    monkeypatch.delenv("DYN_LORA_HOTSWAP_ENABLED", raising=False)
    monkeypatch.setattr(handlers_mod, "get_lora_manager", lambda: manager)
    monkeypatch.setattr(handlers_mod, "lora_name_to_id", lambda _name: 123)
    monkeypatch.setattr(handlers_mod, "register_model", register)

    results = [
        result
        async for result in handler.load_lora(
            {"lora_name": "adapterA", "source": {"uri": "file:///adapter"}}
        )
    ]

    assert results[-1]["status"] == "success"
    runtime_config = register.await_args.kwargs["runtime_config"]
    assert runtime_config.data_parallel_start_rank == 4
    assert runtime_config.data_parallel_size == 2
    assert json.loads(
        runtime_config.runtime_data[
            KV_HINT_TRANSFER_SOURCE_CONTROL_ENDPOINTS_RUNTIME_KEY
        ]
    ) == {"4": "tcp://worker-a:24000", "5": "tcp://worker-a:24001"}


@pytest.mark.asyncio
async def test_decode_load_still_eagerly_adds_to_engine(monkeypatch):
    handler = _make_prefill_handler()
    handler.config.disaggregation_mode = DisaggregationMode.DECODE
    manager = SimpleNamespace(
        download_lora=AsyncMock(
            return_value={"status": "success", "local_path": "/cache/adapter"}
        )
    )
    monkeypatch.delenv("DYN_LORA_HOTSWAP_ENABLED", raising=False)
    monkeypatch.setattr(handlers_mod, "get_lora_manager", lambda: manager)
    monkeypatch.setattr(handlers_mod, "lora_name_to_id", lambda _name: 123)
    monkeypatch.setattr(handlers_mod, "register_model", AsyncMock())

    results = [
        result
        async for result in handler.load_lora(
            {"lora_name": "adapterA", "source": {"uri": "file:///adapter"}}
        )
    ]

    assert results[-1]["status"] == "success"
    handler.engine_client.add_lora.assert_awaited_once()


@pytest.mark.asyncio
async def test_hot_swap_rejects_paused_adapter_with_active_request(monkeypatch):
    handler = _make_prefill_handler()
    handler.config.disaggregation_mode = DisaggregationMode.AGGREGATED
    handler._paused = True
    handler._lora_state.loaded_loras = {"adapterA": LoRAInfo(id=123, path="/cache/old")}
    handler._engine_loaded_loras = {"adapterA"}
    handler._lora_state.begin_request("adapterA")
    manager = SimpleNamespace(
        download_lora=AsyncMock(
            return_value={"status": "success", "local_path": "/cache/new"}
        )
    )
    monkeypatch.setenv("DYN_LORA_HOTSWAP_ENABLED", "true")
    monkeypatch.setattr(handlers_mod, "get_lora_manager", lambda: manager)

    results = [
        result
        async for result in handler.load_lora(
            {"lora_name": "adapterA", "source": {"uri": "file:///adapter"}}
        )
    ]

    assert results[-1]["status"] == "error"
    assert "paused" in results[-1]["message"]
    handler.engine_client.remove_lora.assert_not_awaited()
    handler._lora_state.end_request("adapterA")


@pytest.mark.asyncio
async def test_load_inplace_cancellation_during_download_does_not_mutate(monkeypatch):
    handler = _make_prefill_handler()
    old_info = LoRAInfo(id=123, path="/cache/old")
    handler._lora_state.loaded_loras = {"adapterA": old_info}
    handler._engine_loaded_loras = {"adapterA"}
    handler._lora_state.begin_request("adapterA")
    started, finish = asyncio.Event(), asyncio.Event()

    async def download(_uri):
        started.set()
        await finish.wait()
        return {"status": "success", "local_path": "/cache/new"}

    monkeypatch.setenv("DYN_LORA_HOTSWAP_ENABLED", "true")
    monkeypatch.setattr(
        handlers_mod,
        "get_lora_manager",
        lambda: SimpleNamespace(download_lora=download),
    )

    async def load():
        return [
            result
            async for result in handler.load_lora(
                {
                    "lora_name": "adapterA",
                    "source": {"uri": "file:///adapter"},
                    "load_inplace": True,
                }
            )
        ]

    task = asyncio.create_task(load())
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        done, _ = await asyncio.wait({task}, timeout=0.5)
        assert task in done
        with pytest.raises(asyncio.CancelledError):
            await task
        handler.engine_client.add_lora.assert_not_awaited()
        assert handler._lora_state.loaded_loras["adapterA"] == old_info
        assert not handler._lora_state.has_stale_path_requests()
    finally:
        finish.set()
        await asyncio.gather(task, return_exceptions=True)
        handler._lora_state.end_request("adapterA")


@pytest.mark.asyncio
async def test_load_inplace_cancellation_waits_for_engine_mutation(monkeypatch):
    handler = _make_prefill_handler()
    handler._lora_state.loaded_loras = {"adapterA": LoRAInfo(id=123, path="/cache/old")}
    handler._engine_loaded_loras = {"adapterA"}
    started, finish = asyncio.Event(), asyncio.Event()

    async def add_lora(_request):
        started.set()
        await finish.wait()
        return True

    handler.engine_client.add_lora = AsyncMock(side_effect=add_lora)
    monkeypatch.setenv("DYN_LORA_HOTSWAP_ENABLED", "true")
    monkeypatch.setattr(
        handlers_mod,
        "get_lora_manager",
        lambda: SimpleNamespace(
            download_lora=AsyncMock(
                return_value={"status": "success", "local_path": "/cache/new"}
            )
        ),
    )

    async def load():
        return [
            result
            async for result in handler.load_lora(
                {
                    "lora_name": "adapterA",
                    "source": {"uri": "file:///adapter"},
                    "load_inplace": True,
                }
            )
        ]

    task = asyncio.create_task(load())
    await asyncio.wait_for(started.wait(), timeout=5)
    task.cancel()
    await asyncio.sleep(0)
    assert not task.done()
    finish.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert handler._lora_state.loaded_loras["adapterA"].path == "/cache/new"
    assert handler.engine_client.add_lora.await_args.args[0].lora_int_id == 123


@pytest.mark.asyncio
async def test_load_inplace_hot_swap_reloads_under_active_requests(monkeypatch):
    handler = _make_prefill_handler()
    handler.config.disaggregation_mode = DisaggregationMode.AGGREGATED
    handler._lora_state.loaded_loras = {"adapterA": LoRAInfo(id=123, path="/cache/old")}
    handler._engine_loaded_loras = {"adapterA"}
    handler._lora_state.begin_request("adapterA")
    manager = SimpleNamespace(
        download_lora=AsyncMock(
            return_value={"status": "success", "local_path": "/cache/new"}
        )
    )
    monkeypatch.setenv("DYN_LORA_HOTSWAP_ENABLED", "true")
    monkeypatch.setattr(handlers_mod, "get_lora_manager", lambda: manager)
    monkeypatch.setattr(handlers_mod, "lora_name_to_id", lambda _name: 123)

    async def load():
        return [
            result
            async for result in handler.load_lora(
                {
                    "lora_name": "adapterA",
                    "source": {"uri": "file:///adapter"},
                    "load_inplace": True,
                }
            )
        ]

    results = await asyncio.wait_for(load(), timeout=5)

    assert results[-1]["status"] == "success"
    assert results[-1]["hot_swap"] is True
    (lora_request,), _ = handler.engine_client.add_lora.await_args
    assert lora_request.load_inplace is True
    assert lora_request.lora_int_id == 123
    assert lora_request.lora_path == "/cache/new"
    assert handler._lora_state.loaded_loras["adapterA"].path == "/cache/new"
    handler.engine_client.remove_lora.assert_not_awaited()
    handler.engine_client.reset_prefix_cache.assert_not_awaited()
    handler._lora_state.end_request("adapterA")


@pytest.mark.asyncio
async def test_load_inplace_on_unused_prefill_registration_updates_metadata_only(
    monkeypatch,
):
    handler = _make_prefill_handler()
    handler._lora_state.loaded_loras = {"adapterA": LoRAInfo(id=123, path="/cache/old")}
    manager = SimpleNamespace(
        download_lora=AsyncMock(
            return_value={"status": "success", "local_path": "/cache/new"}
        )
    )
    monkeypatch.setenv("DYN_LORA_HOTSWAP_ENABLED", "true")
    monkeypatch.setattr(handlers_mod, "get_lora_manager", lambda: manager)
    monkeypatch.setattr(handlers_mod, "lora_name_to_id", lambda _name: 123)

    results = [
        result
        async for result in handler.load_lora(
            {
                "lora_name": "adapterA",
                "source": {"uri": "file:///adapter"},
                "load_inplace": True,
            }
        )
    ]

    assert results[-1]["status"] == "success"
    assert handler._lora_state.loaded_loras["adapterA"].path == "/cache/new"
    handler.engine_client.add_lora.assert_not_awaited()
    handler.engine_client.reset_prefix_cache.assert_not_awaited()


@pytest.mark.asyncio
async def test_failed_load_inplace_restores_previous_adapter(monkeypatch):
    handler = _make_prefill_handler()
    handler.config.disaggregation_mode = DisaggregationMode.AGGREGATED
    handler._lora_state.loaded_loras = {"adapterA": LoRAInfo(id=123, path="/cache/old")}
    handler._engine_loaded_loras = {"adapterA"}
    handler.engine_client.add_lora.side_effect = [RuntimeError("bad adapter"), True]
    manager = SimpleNamespace(
        download_lora=AsyncMock(
            return_value={"status": "success", "local_path": "/cache/new"}
        )
    )
    monkeypatch.setenv("DYN_LORA_HOTSWAP_ENABLED", "true")
    monkeypatch.setattr(handlers_mod, "get_lora_manager", lambda: manager)
    monkeypatch.setattr(handlers_mod, "lora_name_to_id", lambda _name: 123)

    results = [
        result
        async for result in handler.load_lora(
            {
                "lora_name": "adapterA",
                "source": {"uri": "file:///adapter"},
                "load_inplace": True,
            }
        )
    ]

    assert results[-1]["status"] == "error"
    handler.engine_client.remove_lora.assert_not_awaited()
    (restored,), _ = handler.engine_client.add_lora.await_args
    assert restored.lora_path == "/cache/old"
    assert restored.load_inplace is True
    assert handler._lora_state.loaded_loras["adapterA"].path == "/cache/old"
    assert "adapterA" in handler._engine_loaded_loras


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failed_restore", [False, RuntimeError("old checkpoint deleted")]
)
async def test_failed_inplace_restore_quarantines_ambiguous_engine_residency(
    monkeypatch, failed_restore
):
    handler = _make_prefill_handler()
    handler.config.disaggregation_mode = DisaggregationMode.AGGREGATED
    handler._lora_state.loaded_loras = {"adapterA": LoRAInfo(id=123, path="/cache/old")}
    handler._engine_loaded_loras = {"adapterA"}
    handler.engine_client.add_lora.side_effect = [
        False,
        failed_restore,
    ]
    handler.engine_client.list_loras = AsyncMock(return_value={123})
    manager = SimpleNamespace(
        download_lora=AsyncMock(
            return_value={"status": "success", "local_path": "/cache/new"}
        )
    )
    monkeypatch.setenv("DYN_LORA_HOTSWAP_ENABLED", "true")
    monkeypatch.setattr(handlers_mod, "get_lora_manager", lambda: manager)
    monkeypatch.setattr(handlers_mod, "lora_name_to_id", lambda _name: 123)
    unregister = AsyncMock()
    monkeypatch.setattr(handlers_mod, "unregister_model", unregister)

    results = [
        result
        async for result in handler.load_lora(
            {
                "lora_name": "adapterA",
                "source": {"uri": "file:///adapter"},
                "load_inplace": True,
            }
        )
    ]

    assert results[-1]["status"] == "error"
    assert "adapterA" not in handler._lora_state.loaded_loras
    assert "adapterA" not in handler._engine_loaded_loras
    assert 123 in handler._lora_state.rollback_reserved_ids
    handler.engine_client.list_loras.assert_not_awaited()
    unregister.assert_awaited_once()


@pytest.mark.asyncio
async def test_load_inplace_rejected_when_adapters_exceed_cpu_cache(monkeypatch):
    handler = _make_prefill_handler()
    handler.config.disaggregation_mode = DisaggregationMode.AGGREGATED
    handler.config.engine_args.max_cpu_loras = 1
    handler._lora_state.loaded_loras = {
        "adapterA": LoRAInfo(id=123, path="/cache/old"),
        "adapterB": LoRAInfo(id=456, path="/cache/b"),
    }
    handler._engine_loaded_loras = {"adapterA", "adapterB"}
    monkeypatch.setenv("DYN_LORA_HOTSWAP_ENABLED", "true")

    results = [
        result
        async for result in handler.load_lora(
            {
                "lora_name": "adapterA",
                "source": {"uri": "file:///adapter"},
                "load_inplace": True,
            }
        )
    ]

    assert results[-1]["status"] == "error"
    assert "--max-cpu-loras 1" in results[-1]["message"]
    handler.engine_client.add_lora.assert_not_awaited()
    assert handler._lora_state.loaded_loras["adapterA"].path == "/cache/old"


@pytest.mark.asyncio
async def test_new_lora_rejected_past_cpu_cache_while_stale_path_requests_run(
    monkeypatch,
):
    handler = _make_prefill_handler()
    handler.config.disaggregation_mode = DisaggregationMode.AGGREGATED
    handler.config.engine_args.max_cpu_loras = 1
    handler._lora_state.loaded_loras = {"adapterA": LoRAInfo(id=123, path="/cache/old")}
    handler._engine_loaded_loras = {"adapterA"}
    handler._lora_state.begin_request("adapterA")
    manager = SimpleNamespace(
        download_lora=AsyncMock(
            return_value={"status": "success", "local_path": "/cache/new"}
        )
    )
    monkeypatch.setenv("DYN_LORA_HOTSWAP_ENABLED", "true")
    monkeypatch.setattr(handlers_mod, "get_lora_manager", lambda: manager)
    monkeypatch.setattr(handlers_mod, "register_model", AsyncMock())

    async def load(request):
        return [result async for result in handler.load_lora(request)]

    swap = await load(
        {
            "lora_name": "adapterA",
            "source": {"uri": "file:///adapter"},
            "load_inplace": True,
        }
    )
    assert swap[-1]["status"] == "success"

    new_adapter = {"lora_name": "adapterB", "source": {"uri": "file:///b"}}
    assert (await load(new_adapter))[-1]["status"] == "error"
    assert "adapterB" not in handler._lora_state.loaded_loras

    handler._lora_state.end_request("adapterA")
    assert (await load(new_adapter))[-1]["status"] == "success"


@pytest.mark.asyncio
async def test_unload_rejects_paused_adapter_with_active_request(monkeypatch):
    handler = _make_prefill_handler()
    handler._paused = True
    handler._lora_state.loaded_loras = {
        "adapterA": LoRAInfo(id=123, path="/cache/adapter")
    }
    handler._engine_loaded_loras = {"adapterA"}
    handler._lora_state.begin_request("adapterA")
    unregister = AsyncMock()
    monkeypatch.setattr(handlers_mod, "unregister_model", unregister)

    results = [
        result async for result in handler.unload_lora({"lora_name": "adapterA"})
    ]

    assert results[-1]["status"] == "error"
    assert "paused" in results[-1]["message"]
    unregister.assert_not_awaited()
    handler.engine_client.remove_lora.assert_not_awaited()
    handler._lora_state.end_request("adapterA")


@pytest.mark.asyncio
async def test_prefill_publish_failure_rolls_back_metadata_only(monkeypatch):
    handler = _make_prefill_handler()
    manager = SimpleNamespace(
        download_lora=AsyncMock(
            return_value={"status": "success", "local_path": "/cache/adapter"}
        )
    )
    register = AsyncMock(side_effect=RuntimeError("discovery is down"))
    monkeypatch.delenv("DYN_LORA_HOTSWAP_ENABLED", raising=False)
    monkeypatch.setattr(handlers_mod, "get_lora_manager", lambda: manager)
    monkeypatch.setattr(handlers_mod, "lora_name_to_id", lambda _name: 123)
    monkeypatch.setattr(handlers_mod, "register_model", register)
    monkeypatch.setattr(handlers_mod, "unregister_model", AsyncMock())

    results = [
        result
        async for result in handler.load_lora(
            {"lora_name": "adapterA", "source": {"uri": "file:///adapter"}}
        )
    ]

    assert results[-1]["status"] == "error"
    assert "adapterA" not in handler._lora_state.loaded_loras
    handler.engine_client.add_lora.assert_not_awaited()
    handler.engine_client.remove_lora.assert_not_awaited()


@pytest.mark.asyncio
async def test_legacy_unload_unregisters_before_engine_removal(monkeypatch):
    handler = _make_prefill_handler()
    handler._lora_state.loaded_loras = {
        "adapterA": LoRAInfo(id=123, path="/cache/adapter")
    }
    handler._engine_loaded_loras = {"adapterA"}
    order: list[str] = []
    unregister = AsyncMock(side_effect=lambda **_kwargs: order.append("unregister"))
    handler.engine_client.remove_lora.side_effect = lambda _id: order.append("remove")
    monkeypatch.setattr(handlers_mod, "unregister_model", unregister)

    results = [
        result async for result in handler.unload_lora({"lora_name": "adapterA"})
    ]

    assert results[-1]["status"] == "success"
    assert order == ["unregister", "remove"]
    assert "adapterA" not in handler._lora_state.loaded_loras


@pytest.mark.asyncio
async def test_admin_unload_rejects_resident_request_time_adapter(monkeypatch):
    handler = _make_prefill_handler()
    adapter_key = "dyn-lora-0123456789abcdef0123456789abcdef"
    handler._lora_state.loaded_loras = {
        adapter_key: LoRAInfo(id=123, path="/cache/runtime-adapter")
    }
    handler._lora_state.runtime_loras = {
        adapter_key: RuntimeLoRAInfo(
            adapter_key=adapter_key,
            full_identity_digest=bytes(32),
            base_model_name="/models/base",
            source_revision="immutable-revision",
            id=123,
            path="/cache/runtime-adapter",
        )
    }
    handler._engine_loaded_loras = {adapter_key}
    unregister = AsyncMock()
    monkeypatch.setattr(handlers_mod, "unregister_model", unregister)

    results = [
        result async for result in handler.unload_lora({"lora_name": adapter_key})
    ]

    assert results == [
        {
            "status": "error",
            "message": "'dyn-lora-' names are reserved for request-time adapters",
        }
    ]
    assert adapter_key in handler._lora_state.loaded_loras
    assert adapter_key in handler._lora_state.runtime_loras
    assert adapter_key in handler._engine_loaded_loras
    unregister.assert_not_awaited()
    handler.engine_client.remove_lora.assert_not_awaited()


@pytest.mark.asyncio
async def test_legacy_prefill_unload_skips_engine_removal_for_metadata_only_adapter(
    monkeypatch,
):
    handler = _make_prefill_handler()
    manager = SimpleNamespace(
        download_lora=AsyncMock(
            return_value={"status": "success", "local_path": "/cache/adapter"}
        )
    )
    unregister = AsyncMock()
    monkeypatch.setattr(handlers_mod, "get_lora_manager", lambda: manager)
    monkeypatch.setattr(handlers_mod, "lora_name_to_id", lambda _name: 123)
    monkeypatch.setattr(handlers_mod, "register_model", AsyncMock())
    monkeypatch.setattr(handlers_mod, "unregister_model", unregister)

    load_results = [
        result
        async for result in handler.load_lora(
            {"lora_name": "adapterA", "source": {"uri": "file:///adapter"}}
        )
    ]
    unload_results = [
        result async for result in handler.unload_lora({"lora_name": "adapterA"})
    ]

    assert load_results[-1]["status"] == "success"
    assert unload_results[-1]["status"] == "success"
    unregister.assert_awaited_once()
    handler.engine_client.add_lora.assert_not_awaited()
    handler.engine_client.remove_lora.assert_not_awaited()


@pytest.mark.asyncio
async def test_legacy_prefill_unload_removes_request_activated_adapter(monkeypatch):
    handler = _make_prefill_handler()
    handler._lora_state.loaded_loras = {
        "adapterA": LoRAInfo(id=123, path="/cache/adapter")
    }
    handler._track_lora_request_activation(handler._resolve_lora_request("adapterA"))
    monkeypatch.setattr(handlers_mod, "unregister_model", AsyncMock())

    results = [
        result async for result in handler.unload_lora({"lora_name": "adapterA"})
    ]

    assert results[-1]["status"] == "success"
    handler.engine_client.remove_lora.assert_awaited_once_with(123)


@pytest.mark.asyncio
@pytest.mark.timeout(5)
async def test_legacy_lora_request_admission_serializes_with_unload(
    monkeypatch,
):
    handler = _make_prefill_handler()
    handler._lora_state.loaded_loras = {
        "adapterA": LoRAInfo(id=123, path="/cache/adapter")
    }
    monkeypatch.setattr(handlers_mod, "unregister_model", AsyncMock())

    admission_started = asyncio.Event()
    allow_admission = asyncio.Event()
    admitted = asyncio.Event()

    async def _blocked_generate(_lora_request):
        admission_started.set()
        await allow_admission.wait()
        admitted.set()
        yield SimpleNamespace()

    async def _remove_lora(lora_id):
        assert lora_id == 123
        assert admitted.is_set()

    handler.engine_client.remove_lora = AsyncMock(side_effect=_remove_lora)
    admission = handler._generate_with_lora_admission_lock(
        handler._resolve_lora_request("adapterA"),
        _blocked_generate,
    )
    admission_task = asyncio.create_task(anext(admission))
    await admission_started.wait()

    async def _unload():
        return [
            result async for result in handler.unload_lora({"lora_name": "adapterA"})
        ]

    unload_task = asyncio.create_task(_unload())
    await asyncio.sleep(0)
    assert not unload_task.done()
    assert "adapterA" in handler._lora_state.loaded_loras

    allow_admission.set()
    await admission_task
    await asyncio.sleep(0)
    assert not unload_task.done()
    await admission.aclose()
    results = await unload_task

    assert results[-1]["status"] == "success"
    handler.engine_client.remove_lora.assert_awaited_once_with(123)


@pytest.mark.asyncio
@pytest.mark.timeout(5)
@pytest.mark.parametrize("runtime_lora", [False, True])
@pytest.mark.parametrize("cancel_cleanup", [False, True])
async def test_lora_request_closes_engine_generator_before_drain(
    runtime_lora, cancel_cleanup
):
    handler = _make_prefill_handler()
    handler._lora_state.loaded_loras = {
        "adapterA": LoRAInfo(id=123, path="/cache/adapter")
    }
    cleanup_started = asyncio.Event()
    allow_cleanup = asyncio.Event()
    engine_generator_closed = asyncio.Event()
    release = AsyncMock()
    handler._runtime_lora_coordinator = SimpleNamespace(
        activate_pending_admission=AsyncMock(
            return_value=handler._resolve_lora_request("adapterA")
        ),
        release_active_admission=release,
    )

    async def _generate(_lora_request):
        try:
            yield SimpleNamespace()
        finally:
            cleanup_started.set()
            await allow_cleanup.wait()
            engine_generator_closed.set()

    admission = handler._generate_with_lora_admission_lock(
        handler._resolve_lora_request("adapterA"),
        _generate,
        request_id="request-1",
        runtime_lora=runtime_lora,
    )

    await anext(admission)
    assert handler._lora_state.active_requests == {"adapterA": 1}

    close_task = asyncio.create_task(admission.aclose())
    await cleanup_started.wait()

    assert handler._lora_state.active_requests == {"adapterA": 1}
    assert not close_task.done()
    release.assert_not_awaited()
    if cancel_cleanup:
        close_task.cancel()
        await asyncio.sleep(0)
        assert handler._lora_state.active_requests == {"adapterA": 1}
        assert not close_task.done()
        release.assert_not_awaited()

    allow_cleanup.set()
    if cancel_cleanup:
        with pytest.raises(asyncio.CancelledError):
            await close_task
    else:
        await close_task
    assert engine_generator_closed.is_set()
    assert handler._lora_state.active_requests == {}
    if runtime_lora:
        release.assert_awaited_once_with("adapterA")
    else:
        release.assert_not_awaited()


@pytest.mark.asyncio
async def test_legacy_lora_request_drain_preserves_concurrent_generation():
    handler = _make_prefill_handler()
    handler.config.disaggregation_mode = DisaggregationMode.AGGREGATED
    handler._lora_state.loaded_loras = {
        "adapterA": LoRAInfo(id=123, path="/cache/adapter")
    }
    started = 0
    both_started = asyncio.Event()
    release = asyncio.Event()

    async def _blocked_generate(_lora_request):
        nonlocal started
        started += 1
        if started == 2:
            both_started.set()
        await release.wait()
        yield SimpleNamespace()

    admissions = [
        handler._generate_with_lora_admission_lock(
            handler._resolve_lora_request("adapterA"),
            _blocked_generate,
        )
        for _ in range(2)
    ]
    tasks = [asyncio.create_task(anext(admission)) for admission in admissions]

    await asyncio.wait_for(both_started.wait(), timeout=1)
    assert handler._lora_state.active_requests == {"adapterA": 2}

    release.set()
    await asyncio.gather(*tasks)
    await asyncio.gather(*(admission.aclose() for admission in admissions))

    assert handler._lora_state.active_requests == {}
    assert handler._lora_state.request_drained == {}


@pytest.mark.asyncio
async def test_lora_unload_drain_allows_other_adapter_admission(monkeypatch):
    handler = _make_prefill_handler()
    handler._lora_state.loaded_loras = {
        "adapterA": LoRAInfo(id=123, path="/cache/adapter-a"),
        "adapterB": LoRAInfo(id=456, path="/cache/adapter-b"),
    }
    handler._engine_loaded_loras = {"adapterA"}
    handler._lora_state.begin_request("adapterA")
    monkeypatch.setattr(handlers_mod, "unregister_model", AsyncMock())

    async def _generate(_lora_request):
        yield SimpleNamespace()

    async def _run_unload():
        return [
            result async for result in handler.unload_lora({"lora_name": "adapterA"})
        ]

    unload_task = asyncio.create_task(_run_unload())
    await asyncio.sleep(0)

    admission = handler._generate_with_lora_admission_lock(
        handler._resolve_lora_request("adapterB"),
        _generate,
    )
    await asyncio.wait_for(anext(admission), timeout=1)
    await admission.aclose()
    assert handler._lora_state.active_requests == {"adapterA": 1}

    handler._lora_state.end_request("adapterA")
    results = await unload_task

    assert results[-1]["status"] == "success"


@pytest.mark.asyncio
async def test_lora_download_allows_other_adapter_admission(monkeypatch):
    handler = _make_prefill_handler()
    handler._lora_state.loaded_loras = {
        "adapterB": LoRAInfo(id=456, path="/cache/adapter-b")
    }
    download_started = asyncio.Event()
    allow_download = asyncio.Event()

    async def _blocked_download(_uri):
        download_started.set()
        await allow_download.wait()
        return {"status": "success", "local_path": "/cache/adapter-a"}

    async def _generate(_lora_request):
        yield SimpleNamespace()

    manager = SimpleNamespace(download_lora=_blocked_download)
    monkeypatch.setattr(handlers_mod, "get_lora_manager", lambda: manager)
    monkeypatch.setattr(handlers_mod, "register_model", AsyncMock())

    async def _run_load():
        return [
            result
            async for result in handler.load_lora(
                {"lora_name": "adapterA", "source": {"uri": "file:///adapter-a"}}
            )
        ]

    load_task = asyncio.create_task(_run_load())
    await download_started.wait()

    admission = handler._generate_with_lora_admission_lock(
        handler._resolve_lora_request("adapterB"),
        _generate,
    )
    await asyncio.wait_for(anext(admission), timeout=1)
    await admission.aclose()

    allow_download.set()
    results = await load_task
    assert results[-1]["status"] == "success"


@pytest.mark.asyncio
@pytest.mark.timeout(5)
@pytest.mark.parametrize("runtime_lora", [False, True])
async def test_lora_admission_waits_for_pause_and_rejects_when_paused(runtime_lora):
    handler = _make_prefill_handler()
    handler._lora_state.loaded_loras = {
        "adapterA": LoRAInfo(id=123, path="/cache/adapter")
    }
    pause_started = asyncio.Event()
    allow_pause = asyncio.Event()
    generation_started = asyncio.Event()
    activate = AsyncMock(return_value=handler._resolve_lora_request("adapterA"))
    handler._runtime_lora_coordinator = SimpleNamespace(
        activate_pending_admission=activate,
        release_active_admission=AsyncMock(),
    )

    async def _pause_generation(**_kwargs):
        pause_started.set()
        await allow_pause.wait()

    async def _generate(_lora_request):
        generation_started.set()
        yield SimpleNamespace()

    handler.engine_client.pause_generation = AsyncMock(side_effect=_pause_generation)
    pause_task = asyncio.create_task(handler.pause_generation({"mode": "keep"}))
    await pause_started.wait()

    admission = handler._generate_with_lora_admission_lock(
        handler._resolve_lora_request("adapterA"),
        _generate,
        request_id="request-1",
        runtime_lora=runtime_lora,
    )
    admission_task = asyncio.create_task(anext(admission))
    await asyncio.sleep(0)

    assert not generation_started.is_set()
    assert not admission_task.done()

    allow_pause.set()
    pause_result = await pause_task
    assert pause_result["status"] == "ok"
    with pytest.raises(RuntimeError, match="generation is paused"):
        await admission_task

    assert handler._lora_state.active_requests == {}
    assert not generation_started.is_set()
    activate.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.timeout(5)
async def test_runtime_lora_active_request_rejects_keep_pause():
    handler = _make_prefill_handler()
    handler._lora_state.loaded_loras["adapterA"] = LoRAInfo(
        id=123, path="/cache/adapter"
    )
    lora_request = handler._resolve_lora_request("adapterA")
    handler._runtime_lora_coordinator = SimpleNamespace(
        activate_pending_admission=AsyncMock(return_value=lora_request),
        release_active_admission=AsyncMock(),
    )
    handler.engine_client.pause_generation = AsyncMock()

    async def generate(_request):
        yield SimpleNamespace()

    admission = handler._generate_with_lora_admission_lock(
        lora_request, generate, request_id="request-1", runtime_lora=True
    )
    try:
        await anext(admission)
        result = await handler.pause_generation({"mode": "keep"})
        assert result["status"] == "error"
        assert "active LoRA requests" in result["message"]
        handler.engine_client.pause_generation.assert_not_awaited()
        assert handler._paused is False
    finally:
        await admission.aclose()


@pytest.mark.asyncio
@pytest.mark.timeout(5)
async def test_legacy_unload_cancellation_does_not_unregister_active_lora(
    monkeypatch,
):
    handler = _make_prefill_handler()
    handler._lora_state.loaded_loras = {
        "adapterA": LoRAInfo(id=123, path="/cache/adapter")
    }
    handler._engine_loaded_loras = {"adapterA"}
    handler._lora_state.begin_request("adapterA")
    unregister = AsyncMock()
    monkeypatch.setattr(handlers_mod, "unregister_model", unregister)

    async def _run_unload():
        return [
            result async for result in handler.unload_lora({"lora_name": "adapterA"})
        ]

    unload_task = asyncio.create_task(_run_unload())
    await asyncio.sleep(0)

    unregister.assert_not_awaited()
    unload_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await unload_task
    assert handler._lora_state.loaded_loras["adapterA"].id == 123
    assert "adapterA" in handler._engine_loaded_loras

    handler._lora_state.end_request("adapterA")


@pytest.mark.asyncio
async def test_legacy_prefill_request_rejects_adapter_unloaded_before_admission(
    monkeypatch, caplog
):
    handler = _make_prefill_handler()
    handler._lora_state.loaded_loras = {
        "adapterA": LoRAInfo(id=123, path="/cache/adapter")
    }
    monkeypatch.setattr(handlers_mod, "unregister_model", AsyncMock())
    stale_request = handler._resolve_lora_request("adapterA")

    results = [
        result async for result in handler.unload_lora({"lora_name": "adapterA"})
    ]

    assert results[-1]["status"] == "success"

    async def _must_not_generate(_lora_request):
        raise AssertionError("stale request must not reach vLLM")
        yield  # pragma: no cover - marks this as an async generator

    with pytest.raises(
        handlers_mod.InvalidArgument, match="unknown model or LoRA adapter"
    ):
        await anext(
            handler._generate_with_lora_admission_lock(
                stale_request,
                _must_not_generate,
            )
        )

    assert "adapterA was unloaded before vLLM admission" in caplog.text


def test_resolve_lora_request_treats_served_alias_as_base_model_when_enabled():
    handler = _make_prefill_handler()
    handler.config.engine_args.enable_lora = True

    assert handler._resolve_lora_request("llama2-7b-alias") is None


def test_lora_lock_table_does_not_retain_transient_adapter_names():
    handler = _make_prefill_handler()

    # Create many distinct lock names without holding on to lock references.
    for idx in range(200):
        handler._get_lora_lock(f"transient-adapter-{idx}")

    # Weak lock entries should be reclaimable once references drop.
    gc.collect()
    assert len(handler._lora_state.lora_load_locks) == 0


@pytest.mark.asyncio
async def test_load_lora_cancellation_releases_capacity_placeholder(monkeypatch):
    handler = _make_prefill_handler()
    handler._lora_capacity = 1
    handler._lora_capacity_guard = asyncio.Lock()

    gate = asyncio.Event()
    download_started = asyncio.Event()

    async def _blocked_download(_uri):
        download_started.set()
        await gate.wait()
        return {"status": "success", "local_path": "/cache/adapter"}

    manager = SimpleNamespace(download_lora=_blocked_download)
    monkeypatch.setattr(handlers_mod, "get_lora_manager", lambda: manager)
    monkeypatch.setattr(handlers_mod, "unregister_model", AsyncMock())

    async def _run_load():
        return [
            result
            async for result in handler.load_lora(
                {"lora_name": "adapterA", "source": {"uri": "file:///adapter"}}
            )
        ]

    task = asyncio.create_task(_run_load())
    await download_started.wait()

    # Placeholder reservation is inserted while download is in flight.
    assert handler._lora_state.loaded_loras["adapterA"].id == -1

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    # Cancellation must not leave ghost placeholder capacity entries.
    assert "adapterA" not in handler._lora_state.loaded_loras


@pytest.mark.asyncio
async def test_legacy_prefill_unload_treats_missing_request_adapter_as_idempotent(
    monkeypatch,
):
    handler = _make_prefill_handler()
    handler._lora_state.loaded_loras = {
        "adapterA": LoRAInfo(id=123, path="/cache/adapter")
    }
    handler._engine_loaded_loras = {"adapterA"}
    handler.engine_client.remove_lora.side_effect = RuntimeError("adapter not found")
    monkeypatch.setattr(handlers_mod, "unregister_model", AsyncMock())

    results = [
        result async for result in handler.unload_lora({"lora_name": "adapterA"})
    ]

    assert results[-1]["status"] == "success"
    assert "adapterA" not in handler._lora_state.loaded_loras


@pytest.mark.asyncio
async def test_legacy_unload_unregister_failure_preserves_engine_state(monkeypatch):
    handler = _make_prefill_handler()
    original = LoRAInfo(id=123, path="/cache/adapter")
    handler._lora_state.loaded_loras = {"adapterA": original}
    monkeypatch.setattr(
        handlers_mod,
        "unregister_model",
        AsyncMock(side_effect=RuntimeError("discovery is down")),
    )

    results = [
        result async for result in handler.unload_lora({"lora_name": "adapterA"})
    ]

    assert results[-1]["status"] == "error"
    handler.engine_client.remove_lora.assert_not_awaited()
    assert handler._lora_state.loaded_loras["adapterA"] == original
