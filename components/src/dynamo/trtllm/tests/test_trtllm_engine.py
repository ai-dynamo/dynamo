# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the TRTLLM engine wrapper."""

import asyncio
import gc
import itertools
import logging
import threading
import time
import weakref
from unittest import mock

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip(
        "Skipping to avoid errors during collection with '-m gpu_0'. "
        "CUDA/GPU not available, but tensorrt_llm import and the test require GPU.",
        allow_module_level=True,
    )
import tensorrt_llm.llmapi.llm as trtllm_llm_module

from dynamo.llm.exceptions import EngineShutdown
from dynamo.trtllm.engine import PreprocessingFailed, TensorRTLLMEngine, get_llm_engine

pytestmark = [
    pytest.mark.unit,
    pytest.mark.trtllm,
    # NOTE: these tests use no GPU, but importing tensorrt_llm needs one, and the
    # gpu_0 stage also runs on GPU-less runners.
    pytest.mark.gpu_1,
    pytest.mark.pre_merge,
]

# Intentionally unprofiled: these import-heavy, zero-VRAM tests run in the
# sequential GPU stage so TensorRT-LLM initialization is shared.

_PYTORCH_LLM_CLS_NAME = "dynamo.trtllm.engine.LLM"


class TestTensorRTLLMEngine:
    @pytest.mark.parametrize("backend", ["foo", "bar", "cpp", "_autodeploy"])
    def test_raises_on_unsupported_backends(self, backend):
        with pytest.raises(ValueError, match="Unsupported backend"):
            TensorRTLLMEngine(engine_args={"backend": backend})

    @pytest.mark.asyncio
    async def test_picks_expected_llm_cls(self):
        with mock.patch(_PYTORCH_LLM_CLS_NAME) as mocked_cls:
            engine = TensorRTLLMEngine(engine_args={"backend": "pytorch"})
            await engine.initialize()

        mocked_cls.assert_called_once()

    def test_get_kv_cache_capacity_delegates_to_llm(self):
        capacity = {
            "maxNumBlocks": 123,
            "tokensPerBlock": 64,
            "maxNumTokens": 7872,
        }
        engine = TensorRTLLMEngine(engine_args={})
        engine._llm = mock.Mock()
        engine._llm.get_kv_cache_capacity.return_value = capacity

        assert engine.get_kv_cache_capacity() == capacity
        engine._llm.get_kv_cache_capacity.assert_called_once_with()

    def test_get_kv_cache_capacity_returns_empty_when_api_is_unavailable(self):
        engine = TensorRTLLMEngine(engine_args={})
        engine._llm = mock.Mock(spec=[])

        assert engine.get_kv_cache_capacity() == {}

    def test_fatal_error_prefers_executor_fatal_error(self):
        engine = TensorRTLLMEngine(engine_args={})
        fatal = RuntimeError("executor died")
        engine._llm = mock.Mock()
        engine._llm._executor = mock.Mock(spec=["_fatal_error", "engine"])
        engine._llm._executor._fatal_error = fatal
        engine._llm._executor.engine = mock.Mock(spec=["_event_loop_error"])
        engine._llm._executor.engine._event_loop_error = RuntimeError("loop died")

        assert engine.get_health_check_fatal_error() is fatal

    def test_fatal_error_reads_single_process_event_loop_error(self):
        engine = TensorRTLLMEngine(engine_args={})
        loop_error = RuntimeError("CUDA error: unspecified launch failure")
        engine._llm = mock.Mock()
        engine._llm._executor = mock.Mock(spec=["_fatal_error", "engine"])
        engine._llm._executor._fatal_error = None
        engine._llm._executor.engine = mock.Mock(spec=["_event_loop_error"])
        engine._llm._executor.engine._event_loop_error = loop_error

        assert engine.get_health_check_fatal_error() is loop_error

    def test_fatal_error_is_none_for_healthy_proxy_executor(self):
        engine = TensorRTLLMEngine(engine_args={})
        engine._llm = mock.Mock()
        engine._llm._executor = mock.Mock(spec=["_fatal_error"])
        engine._llm._executor._fatal_error = None

        assert engine.get_health_check_fatal_error() is None


@pytest.mark.asyncio
async def test_get_llm_engine_forwards_backend():
    engine_args = {"foo": mock.Mock(), "backend": "pytorch"}
    with mock.patch(
        "dynamo.trtllm.engine.TensorRTLLMEngine", return_value=mock.AsyncMock()
    ) as mocked_engine:
        async with get_llm_engine(engine_args=engine_args):
            pass

    mocked_engine.assert_called_once_with(engine_args, None)
    mocked_engine.return_value.start_preprocess_pool.assert_not_awaited()


@pytest.mark.multimodal
@pytest.mark.asyncio
async def test_get_llm_engine_runs_a_preprocess_pool_on_request():
    calls = mock.Mock()

    def build_llm(**engine_args):
        # The LLM builds its input processor while it is constructed.
        trtllm_llm_module.create_input_processor("model-dir", tokenizer=None)
        return calls.llm

    with (
        mock.patch.object(
            trtllm_llm_module, "create_input_processor", return_value=calls.processor
        ),
        mock.patch(_PYTORCH_LLM_CLS_NAME, side_effect=build_llm),
        mock.patch(
            "dynamo.trtllm.engine.PreprocessPool.start", return_value=calls.pool
        ) as start,
    ):
        async with get_llm_engine(engine_args={}, mm_preprocess_processes=4) as engine:
            start.assert_called_once_with(
                trtllm_llm_module,
                calls.llm,
                [(("model-dir",), {"tokenizer": None}, calls.processor)],
                4,
                engine._in_process,
            )

    # The pool closes before the LLM shuts down.
    assert calls.mock_calls == [mock.call.pool.close(), mock.call.llm.shutdown()]


@pytest.fixture
def engine():
    """An engine with a mock LLM, shut down after the test."""
    engine = TensorRTLLMEngine(engine_args={})
    engine._llm = mock.Mock()
    yield engine
    engine.shutdown()


@pytest.mark.multimodal
class TestPreprocess:
    @pytest.mark.asyncio
    async def test_releases_partial_tensor_exports_when_preprocessing_fails(
        self, engine
    ):
        from tensorrt_llm._torch.shared_tensor import SharedTensorContainer

        original = SharedTensorContainer.dump_to_dict
        handles = []

        def preprocess(*args):
            tensor = SharedTensorContainer.from_tensor(torch.zeros(1))
            handles.append(tensor.dump_to_dict())
            raise RuntimeError("next export failed")

        engine._llm.preprocess.side_effect = preprocess
        with mock.patch.object(
            SharedTensorContainer,
            "release_dict",
            wraps=SharedTensorContainer.release_dict,
        ) as release:
            with pytest.raises(PreprocessingFailed, match="next export failed"):
                await engine.preprocess("inputs", None, None)
            release.assert_called_once_with(handles[0])
        assert SharedTensorContainer.dump_to_dict is original

    @pytest.mark.asyncio
    async def test_preprocesses_one_request_per_pool_process(self, engine):
        with mock.patch("dynamo.trtllm.engine.PreprocessPool.start"):
            await engine.start_preprocess_pool(3, [])
        # Each request waits until all three are in pool processes at once.
        barrier = threading.Barrier(3, timeout=10)

        def preprocess(inputs, *args):
            # The pool gives up the in-process lock while a process works.
            with engine._in_process.released():
                barrier.wait()
            return inputs

        engine._llm.preprocess.side_effect = preprocess
        results = await asyncio.gather(
            *(engine.preprocess(i, None, None) for i in range(3))
        )
        assert results == [0, 1, 2]

    @pytest.mark.asyncio
    async def test_runs_the_in_process_steps_one_request_at_a_time(self, engine):
        with mock.patch("dynamo.trtllm.engine.PreprocessPool.start"):
            await engine.start_preprocess_pool(3, [])
        lock = threading.Lock()
        running = 0
        most = 0

        def preprocess(inputs, *args):
            nonlocal running, most
            with lock:
                running += 1
                most = max(most, running)
            time.sleep(0.05)
            with lock:
                running -= 1
            return inputs

        engine._llm.preprocess.side_effect = preprocess
        results = await asyncio.gather(
            *(engine.preprocess(i, None, None) for i in range(3))
        )
        assert results == [0, 1, 2]
        assert most == 1

    @pytest.mark.asyncio
    async def test_releases_the_inputs_of_a_request_cancelled_while_it_waits_for_the_thread(
        self, engine
    ):
        started, finish = threading.Event(), threading.Event()

        class Inputs:
            pass

        def preprocess(inputs, *args):
            started.set()
            assert finish.wait(timeout=10)
            return inputs

        engine._llm.preprocess.side_effect = preprocess
        first = asyncio.create_task(engine.preprocess("first", None, None))
        assert await asyncio.to_thread(started.wait, 10)
        inputs = Inputs()
        released = weakref.ref(inputs)
        second = asyncio.create_task(engine.preprocess(inputs, None, None))
        await asyncio.sleep(0)
        del inputs
        second.cancel()
        with pytest.raises(asyncio.CancelledError):
            await second
        del second

        # The cancelled call is still queued behind the first one.
        gc.collect()
        assert released() is None
        finish.set()
        assert await first == "first"

    @pytest.mark.asyncio
    async def test_drops_a_request_cancelled_while_it_waits_for_the_thread(
        self, engine
    ):
        started, finish = threading.Event(), threading.Event()

        def preprocess(inputs, *args):
            started.set()
            assert finish.wait(timeout=10)
            return inputs

        engine._llm.preprocess.side_effect = preprocess
        first = asyncio.create_task(engine.preprocess("first", None, None))
        assert await asyncio.to_thread(started.wait, 10)
        # Without a pool, the second request waits for the first one's thread.
        second = asyncio.create_task(engine.preprocess("second", None, None))
        await asyncio.sleep(0)
        second.cancel()
        with pytest.raises(asyncio.CancelledError):
            await second

        finish.set()
        assert await first == "first"
        engine._llm.preprocess.assert_called_once_with("first", None, None)

    @pytest.mark.asyncio
    async def test_releases_the_inputs_of_a_request_cancelled_while_preprocessing(
        self, engine
    ):
        started, finish, released = (threading.Event() for _ in range(3))
        preprocessed = mock.Mock()
        preprocessed.multimodal_params.release_handles.side_effect = released.set

        def preprocess(*args):
            started.set()
            assert finish.wait(timeout=10)
            return preprocessed

        engine._llm.preprocess.side_effect = preprocess
        task = asyncio.create_task(engine.preprocess("inputs", None, None))
        assert await asyncio.to_thread(started.wait, 10)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        # Preprocessing finishes after the request was cancelled.
        finish.set()
        assert await asyncio.to_thread(released.wait, 10)

    @pytest.mark.asyncio
    async def test_cleanup_waits_for_running_preprocessing_and_releases_it(
        self, engine
    ):
        llm = engine._llm
        started, finish = threading.Event(), threading.Event()
        preprocessed = mock.Mock()

        def preprocess(*args):
            started.set()
            assert finish.wait(timeout=10)
            return preprocessed

        llm.preprocess.side_effect = preprocess
        request = asyncio.create_task(engine.preprocess("inputs", None, None))
        assert await asyncio.to_thread(started.wait, 10)
        cleanup = asyncio.create_task(engine.cleanup())
        await asyncio.sleep(0)

        # Shutdown admits no more requests, and the LLM stays up while
        # preprocessing runs.
        with pytest.raises(EngineShutdown):
            await engine.preprocess("late", None, None)
        done, _ = await asyncio.wait({cleanup}, timeout=0.5)
        assert not done
        llm.shutdown.assert_not_called()

        finish.set()
        await cleanup
        llm.shutdown.assert_called_once_with()
        # The LLM can no longer take the preprocessed inputs, so they are released.
        with pytest.raises(EngineShutdown):
            await request
        preprocessed.multimodal_params.release_handles.assert_called_once_with()
        llm.preprocess.assert_called_once_with("inputs", None, None)

    @pytest.mark.asyncio
    async def test_cleanup_stops_waiting_for_preprocessing_that_hangs(self, engine):
        llm = engine._llm
        started, finish = threading.Event(), threading.Event()

        def preprocess(*args):
            started.set()
            assert finish.wait(timeout=30)
            return mock.Mock()

        llm.preprocess.side_effect = preprocess
        request = asyncio.create_task(engine.preprocess("inputs", None, None))
        assert await asyncio.to_thread(started.wait, 10)
        try:
            with mock.patch("dynamo.trtllm.engine._PREPROCESS_DRAIN_TIMEOUT_S", 0.2):
                await asyncio.wait_for(engine.cleanup(), timeout=10)
            llm.shutdown.assert_called_once_with()
        finally:
            finish.set()
            with pytest.raises(EngineShutdown):
                await request

    @pytest.mark.asyncio
    async def test_an_invalid_request_keeps_its_error(self, engine):
        engine._llm.preprocess.side_effect = ValueError("bad image")

        with pytest.raises(ValueError, match="bad image"):
            await engine.preprocess("inputs", None, None)

    @pytest.mark.asyncio
    async def test_other_preprocessing_failures_fail_only_the_request(self, engine):
        error = RuntimeError("No space left on device")
        engine._llm.preprocess.side_effect = error

        with pytest.raises(PreprocessingFailed) as caught:
            await engine.preprocess("inputs", None, None)

        assert caught.value.__cause__ is error

    @pytest.mark.asyncio
    @pytest.mark.parametrize("routed", [True, False])
    async def test_warns_once_when_a_media_request_does_not_reach_the_pool(
        self, engine, caplog, routed
    ):
        with mock.patch("dynamo.trtllm.engine.PreprocessPool.start") as start:
            await engine.start_preprocess_pool(2, [])
        lookups = start.return_value.lookups_on_this_thread
        if routed:
            lookups.side_effect = itertools.count()
        else:
            lookups.return_value = 0
        engine._llm.preprocess.side_effect = lambda inputs, *args: inputs
        media = {"prompt": "<image>", "multi_modal_data": {"image": [object()]}}

        with caplog.at_level(logging.WARNING, logger="dynamo.trtllm.engine"):
            for _ in range(2):
                await engine.preprocess(dict(media), None, None)

        warnings = [r for r in caplog.records if "did not look up" in r.message]
        assert len(warnings) == (0 if routed else 1)

    @pytest.mark.asyncio
    async def test_has_two_slots_per_preprocessing_thread(self, engine):
        with mock.patch("dynamo.trtllm.engine.PreprocessPool.start"):
            await engine.start_preprocess_pool(3, [])
        slots = engine.preprocess_slots

        for _ in range(6):
            assert not slots.locked()
            await slots.acquire()
        assert slots.locked()

    @pytest.mark.asyncio
    async def test_closes_a_pool_that_starts_after_startup_was_cancelled(self, engine):
        started, finish, closed = (threading.Event() for _ in range(3))
        pool = mock.Mock()
        pool.close.side_effect = closed.set

        def start(*args):
            started.set()
            assert finish.wait(timeout=10)
            return pool

        with mock.patch("dynamo.trtllm.engine.PreprocessPool.start", side_effect=start):
            task = asyncio.create_task(engine.start_preprocess_pool(2, []))
            assert await asyncio.to_thread(started.wait, 10)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

            # The processes finish starting after startup was cancelled.
            finish.set()
            assert await asyncio.to_thread(closed.wait, 10)
        pool.close.assert_called_once_with()
