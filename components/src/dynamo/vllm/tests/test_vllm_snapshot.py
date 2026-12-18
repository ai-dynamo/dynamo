# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import pytest

from dynamo.common.snapshot.constants import SNAPSHOT_REFRESH_ENVIRONMENT_FILE
from dynamo.common.snapshot.restore_context import apply_snapshot_restore_env
from dynamo.vllm import snapshot
from dynamo.vllm.handlers import VllmEnginePauseController
from dynamo.vllm.publisher import StatLoggerFactory

pytestmark = [
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.core,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]


@pytest.mark.asyncio
async def test_prepare_snapshot_preserves_engine_stat_loggers(monkeypatch):
    snapshot_config = Mock()
    snapshot_config.run_lifecycle = AsyncMock(return_value=True)
    monkeypatch.setattr(snapshot.SnapshotConfig, "from_env", lambda: snapshot_config)
    monkeypatch.setattr(snapshot, "configure_snapshot_capture_env", Mock())

    engine_client = Mock(checkpoint_prepare=Mock(), checkpoint_restore=Mock())
    engine_setup = (
        engine_client,
        Mock(),
        Mock(),
        Mock(),
        Mock(),
    )
    setup_vllm_engine = Mock(return_value=engine_setup)
    config = SimpleNamespace(
        headless=False,
        embedding_worker=False,
        engine_args=SimpleNamespace(enable_sleep_mode=False),
    )

    controller = await snapshot.prepare_snapshot_engine(config, setup_vllm_engine)

    assert controller is not None
    restored_engine, stat_logger_factory = controller.engine
    assert restored_engine is engine_setup
    assert isinstance(stat_logger_factory, StatLoggerFactory)
    setup_vllm_engine.assert_called_once_with(config, stat_logger_factory)
    assert config.engine_args.enable_sleep_mode is True


class _CheckpointLifecycleEngine:
    """vLLM 0.34's lifecycle: prepare refuses a sleeping engine and drains."""

    def __init__(self):
        self.sleeping = False
        self.state = "running"
        self.worker_calls = []
        self.generation_pauses = 0

    async def pause_generation(self):
        self.generation_pauses += 1

    async def release_kv_cache_memory(self):
        self.sleeping = True

    async def sleep(self):
        self.sleeping = True

    async def collective_rpc(self, method):
        self.worker_calls.append(method)

    async def checkpoint_prepare(self):
        if self.sleeping:
            return "Preparing for a checkpoint requires an awake engine"
        self.state = "preparing"
        return None

    async def checkpoint_state(self):
        state = self.state
        if state == "preparing":
            self.state, self.sleeping = "prepared", True
        return state, None

    async def checkpoint_restore(self):
        self.state, self.sleeping = "running", False

    async def wake_up(self):
        pass

    async def resume_generation(self):
        pass


def _snapshot_config(load_format=None, **engine_args):
    return SimpleNamespace(
        engine_args=SimpleNamespace(load_format=load_format, **engine_args)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("gms_v1", [False, True])
async def test_snapshot_pause_prepares_checkpoint_on_awake_engine(monkeypatch, gms_v1):
    """With vLLM's lifecycle the engine is neither paused nor put to sleep
    first, also with GMS V1, whose backend releases the weights in the prepare."""
    monkeypatch.setattr("dynamo.vllm.handlers._CHECKPOINT_STATE_POLL_INTERVAL_SEC", 0)
    if gms_v1:
        monkeypatch.setenv("DYN_GMS_USE_V1", "true")
    else:
        monkeypatch.delenv("DYN_GMS_USE_V1", raising=False)
    engine = _CheckpointLifecycleEngine()
    engine_client, checkpoint_lifecycle = snapshot._snapshot_engine_client(
        _snapshot_config(), engine
    )
    assert engine_client is engine
    controller = VllmEnginePauseController(
        engine_client,
        prepare_for_process_checkpoint=True,
        checkpoint_lifecycle=checkpoint_lifecycle,
    )

    assert await controller.pause(None) is True
    assert engine.state == "prepared"
    assert engine.generation_pauses == 0
    assert engine.worker_calls == []
    assert await controller.resume() is True
    assert engine.state == "running"


@pytest.mark.parametrize(
    "load_format, engine_args, gms_v1, has_lifecycle, expected",
    [
        # The legacy GMS worker unmaps its weights in sleep().
        ("gms", {}, False, True, snapshot._GmsCheckpoint),
        # A ModelExpress loader withdraws its publication in a sleep hook.
        ("mx", {}, True, True, snapshot._GmsCheckpoint),
        ("modelexpress", {}, True, True, snapshot._GmsCheckpoint),
        # vLLM releases communicator memory in sleep().
        (None, {"enable_nccl_comm_suspend": True}, True, True, snapshot._GmsCheckpoint),
        # vLLM 0.33 has no lifecycle.
        (None, {}, True, False, snapshot._GmsCheckpoint),
        (None, {}, False, False, snapshot._ReleaseOnlyKvCache),
    ],
)
def test_snapshot_engines_that_still_sleep_before_the_checkpoint(
    monkeypatch, load_format, engine_args, gms_v1, has_lifecycle, expected
):
    monkeypatch.setenv("DYN_GMS_USE_V1", "true" if gms_v1 else "false")
    engine = _CheckpointLifecycleEngine() if has_lifecycle else SimpleNamespace()

    engine_client, checkpoint_lifecycle = snapshot._snapshot_engine_client(
        _snapshot_config(load_format, **engine_args), engine
    )

    assert isinstance(engine_client, expected)
    assert checkpoint_lifecycle is False


@pytest.mark.asyncio
async def test_snapshot_pause_without_lifecycle_releases_only_the_kv_cache(monkeypatch):
    """vLLM 0.33's checkpoint_prepare expects a released KV cache."""
    monkeypatch.delenv("DYN_GMS_USE_V1", raising=False)
    methods = (
        "pause_generation",
        "release_kv_cache_memory",
        "checkpoint_prepare",
        "checkpoint_restore",
        "wake_up",
        "resume_generation",
    )
    engine = Mock(
        spec=methods, **{name: AsyncMock(return_value=None) for name in methods}
    )
    engine_client, checkpoint_lifecycle = snapshot._snapshot_engine_client(
        _snapshot_config(), engine
    )
    controller = VllmEnginePauseController(
        engine_client,
        prepare_for_process_checkpoint=True,
        checkpoint_lifecycle=checkpoint_lifecycle,
    )

    assert await controller.pause(None) is True
    assert await controller.resume() is True

    assert engine.mock_calls == [
        call.pause_generation(),
        call.release_kv_cache_memory(),
        call.checkpoint_prepare(),
        call.checkpoint_restore(),
        call.wake_up(),
        call.resume_generation(),
    ]


@pytest.mark.asyncio
async def test_gms_snapshot_pause_prepares_workers_after_sleep():
    engine = _CheckpointLifecycleEngine()
    controller = VllmEnginePauseController(
        snapshot._GmsCheckpoint(engine), prepare_for_process_checkpoint=True
    )

    assert await controller.pause(None) is True
    assert engine.sleeping
    assert engine.worker_calls == ["checkpoint_prepare"]
    assert await controller.resume() is True
    assert engine.worker_calls == ["checkpoint_prepare", "checkpoint_restore"]


@pytest.mark.parametrize(
    "restore_pod_name, expected",
    [
        ("tenant-a,alias-a", ("tenant-a", ["alias-a"])),
        (None, ("captured", [])),
    ],
)
def test_restore_served_model_name(monkeypatch, tmp_path, restore_pod_name, expected):
    # Restore clears every supported variable missing from the destination.
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.delenv("SNAPSHOT_CONTROL_DIR", raising=False)
    monkeypatch.setenv("DYN_SNAPSHOT_CONTROL_DIR", str(tmp_path))
    refresh_environment = (
        f"DYN_SERVED_MODEL_NAME={restore_pod_name}\0".encode()
        if restore_pod_name is not None
        else b""
    )
    (tmp_path / SNAPSHOT_REFRESH_ENVIRONMENT_FILE).write_bytes(refresh_environment)
    # The restored process still carries the env it was captured with.
    monkeypatch.setenv("DYN_SERVED_MODEL_NAME", "captured")
    apply_snapshot_restore_env()
    config = SimpleNamespace(served_model_name="captured", served_model_aliases=[])

    snapshot.apply_restore_served_model_name(config)

    assert (config.served_model_name, config.served_model_aliases) == expected
