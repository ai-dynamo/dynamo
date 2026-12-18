# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for TensorRT-LLM runtime profiling controls."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Thread, get_ident
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, create_autospec

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip(
        "Skipping: CUDA not available (tensorrt_llm import requires GPU).",
        allow_module_level=True,
    )
from dynamo.trtllm import metrics
from dynamo.trtllm.args import parse_args
from dynamo.trtllm.engine import TensorRTLLMEngine
from dynamo.trtllm.request_handlers import handler_base
from dynamo.trtllm.request_handlers.handler_base import HandlerBase
from dynamo.trtllm.workers import llm_worker

pytestmark = [
    pytest.mark.unit,
    pytest.mark.trtllm,
    pytest.mark.pre_merge,
    pytest.mark.gpu_1,
    pytest.mark.core,
]

# Importing TensorRT-LLM requires CUDA. These mocked tests run in the
# sequential single-GPU stage and do not initialize a model.


class _ConcreteHandler(HandlerBase):
    async def generate(self, request, context):
        yield {}


def _make_handler(engine=None):
    handler = _ConcreteHandler.__new__(_ConcreteHandler)
    handler.engine = (
        engine
        if engine is not None
        else SimpleNamespace(
            llm=SimpleNamespace(start_profile=Mock(), stop_profile=Mock())
        )
    )
    handler._init_profile_control_state()
    return handler


@pytest.fixture
def handler(monkeypatch):
    monkeypatch.delenv("TLLM_PROFILE_START_STOP", raising=False)
    return _make_handler()


@pytest.fixture
def profile_routes(handler):
    runtime = Mock(spec=["register_engine_http_handler", "system_status_server_url"])
    runtime.system_status_server_url.return_value = "http://localhost:9090"
    llm_worker._register_profile_routes(runtime, handler)
    return {
        route: callback
        for (route, callback), _ in runtime.register_engine_http_handler.call_args_list
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["start_profile", "stop_profile"])
@pytest.mark.parametrize("body", [{}, None])
async def test_profile_call_runs_off_event_loop(handler, method, body):
    event_loop_thread = get_ident()
    engine_call = getattr(handler.engine.llm, method)

    def check_thread():
        assert get_ident() != event_loop_thread

    engine_call.side_effect = check_thread

    assert (await getattr(handler, method)(body))["status"] == "ok"
    engine_call.assert_called_once_with()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("is_ipc", "confirms_start_ack", "message"),
    [
        (True, False, "Profiling start requested"),
        (True, True, "Profiling started"),
        (False, False, "Profiling started"),
        (False, True, "Profiling started"),
    ],
)
async def test_start_profile_reports_ipc_ack_guarantee(
    handler, monkeypatch, is_ipc, confirms_start_ack, message
):
    request_module = SimpleNamespace()
    if confirms_start_ack:
        request_module.PROFILE_START_TIMEOUT = "Start timeout"
    monkeypatch.setattr(handler_base, "trtllm_request", request_module)
    if is_ipc:
        handler.engine.llm._executor = SimpleNamespace(
            request_queue=object(),
            _profile_control_executor=object(),
            _request_sender=object(),
        )
    else:
        handler.engine.llm._executor = SimpleNamespace(
            _profile_control_executor=object()
        )

    assert await handler.start_profile({}) == {"status": "ok", "message": message}
    handler.engine.llm.start_profile.assert_called_once_with()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("confirms_completion", "message"),
    [(False, "Profiling stop requested"), (True, "Profiling stopped")],
)
async def test_stop_profile_reports_backend_guarantee(
    handler, monkeypatch, confirms_completion, message
):
    request_module = SimpleNamespace()
    if confirms_completion:
        request_module.PROFILE_STOP_TIMEOUT = "Stop timeout"
    monkeypatch.setattr(handler_base, "trtllm_request", request_module)

    assert await handler.stop_profile(None) == {"status": "ok", "message": message}
    handler.engine.llm.stop_profile.assert_called_once_with()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("first_action", "second_action"),
    [
        ("start_profile", "stop_profile"),
        ("start_profile", "start_profile"),
        ("stop_profile", "start_profile"),
        ("stop_profile", "stop_profile"),
    ],
)
async def test_profile_controls_reject_overlapping_calls(
    handler, profile_routes, monkeypatch, first_action, second_action
):
    monkeypatch.setattr(
        handler_base,
        "trtllm_request",
        SimpleNamespace(
            PROFILE_START_TIMEOUT="Start timeout",
            PROFILE_STOP_TIMEOUT="Stop timeout",
        ),
    )
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = Event()

    def slow_call(**_kwargs):
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(timeout=5.0)

    first_fn = getattr(handler.engine.llm, first_action)
    second_fn = getattr(handler.engine.llm, second_action)
    first_fn.side_effect = slow_call

    first_task = asyncio.create_task(
        profile_routes[f"control/{first_action}"](
            {"method": "POST", "path": "", "body": {}}
        )
    )
    try:
        await asyncio.wait_for(entered.wait(), timeout=5.0)

        overlap = await profile_routes[f"control/{second_action}"](
            {"method": "POST", "path": "", "body": {}}
        )
        assert overlap == {
            "status": 409,
            "body": {
                "status": "error",
                "message": "Another profiling control operation is already in progress",
            },
        }
        if first_action != second_action:
            second_fn.assert_not_called()
        else:
            assert first_fn.call_count == 1
    finally:
        release.set()

    first_response = await first_task
    assert first_response["status"] == 200

    first_fn.side_effect = None
    followup = await profile_routes[f"control/{second_action}"](
        {"method": "POST", "path": "", "body": {}}
    )
    assert followup["status"] == 200


@pytest.mark.asyncio
@pytest.mark.parametrize("raise_in_backend", [False, True])
async def test_profile_control_guard_survives_caller_disconnect(
    handler, profile_routes, monkeypatch, raise_in_backend
):
    monkeypatch.setattr(handler_base, "trtllm_request", SimpleNamespace())
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = Event()
    background_done = asyncio.Event()
    orig_run_in_executor = loop.run_in_executor

    def track_executor(executor, func, *args):
        fut = orig_run_in_executor(executor, func, *args)
        fut.add_done_callback(lambda _f: background_done.set())
        return fut

    monkeypatch.setattr(loop, "run_in_executor", track_executor)

    def slow_start(**_kwargs):
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(timeout=5.0)
        if raise_in_backend:
            raise RuntimeError("backend failed")

    handler.engine.llm.start_profile.side_effect = slow_start

    task = asyncio.create_task(
        profile_routes["control/start_profile"](
            {"method": "POST", "path": "", "body": {}}
        )
    )
    try:
        await asyncio.wait_for(entered.wait(), timeout=5.0)

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        for action in ("stop_profile", "start_profile"):
            overlap = await profile_routes[f"control/{action}"](
                {"method": "POST", "path": "", "body": {}}
            )
            assert overlap["status"] == 409
            assert "already in progress" in overlap["body"]["message"]
    finally:
        release.set()

    await asyncio.wait_for(background_done.wait(), timeout=5.0)

    handler.engine.llm.start_profile.side_effect = None
    if raise_in_backend:
        next_start = await profile_routes["control/start_profile"](
            {"method": "POST", "path": "", "body": {}}
        )
        assert next_start["status"] == 200
    else:
        # Unbounded start completed despite disconnect, so rc5 rejects overlapping start.
        overlap_start = await profile_routes["control/start_profile"](
            {"method": "POST", "path": "", "body": {}}
        )
        assert overlap_start["status"] == 409
        assert "already in progress" in overlap_start["body"]["message"]

        stop_response = await profile_routes["control/stop_profile"](
            {"method": "POST", "path": "", "body": {}}
        )
        assert stop_response["status"] == 200

        next_start = await profile_routes["control/start_profile"](
            {"method": "POST", "path": "", "body": {}}
        )
        assert next_start["status"] == 200


@pytest.mark.asyncio
async def test_run_profile_control_releases_guard_when_executor_cancels_queued_future(
    handler, profile_routes, monkeypatch
):
    loop = asyncio.get_running_loop()
    blocker_entered = Event()
    blocker_release = Event()
    orig_run_in_executor = loop.run_in_executor
    submitted_futures = []
    submitted = asyncio.Event()

    with ThreadPoolExecutor(max_workers=1) as pool:
        blocker = pool.submit(
            lambda: (blocker_entered.set(), blocker_release.wait(timeout=5.0))
        )
        assert blocker_entered.wait(timeout=5.0)

        def use_single_worker_pool(_executor, func, *args):
            fut = orig_run_in_executor(pool, func, *args)
            submitted_futures.append(fut)
            submitted.set()
            return fut

        try:
            with monkeypatch.context() as mp:
                mp.setattr(loop, "run_in_executor", use_single_worker_pool)
                task = asyncio.create_task(
                    profile_routes["control/start_profile"](
                        {"method": "POST", "path": "", "body": {}}
                    )
                )
                await asyncio.wait_for(submitted.wait(), timeout=5.0)

                assert submitted_futures[0].cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task

            # Guard must be released immediately after queued-future cancellation.
            recovered = await profile_routes["control/stop_profile"](
                {"method": "POST", "path": "", "body": {}}
            )
            assert recovered["status"] == 200
            handler.engine.llm.start_profile.assert_not_called()
        finally:
            blocker_release.set()
            blocker.result(timeout=5.0)


@pytest.mark.asyncio
@pytest.mark.parametrize("worker_already_started", [False, True])
async def test_run_profile_control_handles_executor_submit_failure_after_queuing(
    handler, profile_routes, monkeypatch, worker_already_started
):
    loop = asyncio.get_running_loop()
    worker_entered = Event()
    worker_release = Event()
    worker_thread_done = Event()
    queued_callbacks = []

    def fake_run_in_executor(_executor, func, *args):
        if worker_already_started:

            def run_in_bg():
                try:
                    func(*args)
                finally:
                    worker_thread_done.set()

            t = Thread(target=run_in_bg)
            t.start()
            assert worker_entered.wait(timeout=5.0)
        else:
            queued_callbacks.append((func, args))
        raise RuntimeError("can't start new thread")

    def backend_start(**_kwargs):
        worker_entered.set()
        if worker_already_started:
            assert worker_release.wait(timeout=5.0)

    handler.engine.llm.start_profile.side_effect = backend_start

    try:
        with monkeypatch.context() as mp:
            mp.setattr(loop, "run_in_executor", fake_run_in_executor)
            failed = await profile_routes["control/start_profile"](
                {"method": "POST", "path": "", "body": {}}
            )
        assert failed["status"] == 500
        assert "can't start new thread" in failed["body"]["message"]

        handler.engine.llm.start_profile.side_effect = None

        if worker_already_started:
            # Worker thread is still inside backend_start; guard must reject overlap.
            overlap = await profile_routes["control/stop_profile"](
                {"method": "POST", "path": "", "body": {}}
            )
            assert overlap["status"] == 409
            assert "already in progress" in overlap["body"]["message"]

            worker_release.set()
            assert worker_thread_done.wait(timeout=5.0)
        else:
            # Run the queued callback late; it must see the aborted state and no-op.
            for func, args in queued_callbacks:
                func(*args)
            handler.engine.llm.start_profile.assert_not_called()

        recovered = await profile_routes["control/stop_profile"](
            {"method": "POST", "path": "", "body": {}}
        )
        assert recovered["status"] == 200
    finally:
        worker_release.set()


@pytest.mark.asyncio
async def test_start_profile_blocks_overlapping_unbounded_window_after_deferred_stop_echo(
    handler, profile_routes, monkeypatch
):
    """Regression test for rc5 deferred stop broadcast clearing pending_start."""
    monkeypatch.setattr(handler_base, "trtllm_request", SimpleNamespace())

    state = {"pending_start": None, "deferred_stop_pending": False}

    def rc5_start(**_kwargs):
        if state["pending_start"] is not None:
            raise RuntimeError("Profiling is already in progress")
        state["pending_start"] = 0

    def rc5_stop():
        # Simulate cancelling a pending start while leaving a stop broadcast queued.
        state["pending_start"] = None
        state["deferred_stop_pending"] = True

    handler.engine.llm.start_profile.side_effect = rc5_start
    handler.engine.llm.stop_profile.side_effect = rc5_stop

    # Start A -> Stop A -> Start B (bounded rejected on rc5, unbounded allowed)
    assert (
        await profile_routes["control/start_profile"](
            {"method": "POST", "path": "", "body": {"start_step": 10}}
        )
    )["status"] == 200
    assert (
        await profile_routes["control/stop_profile"](
            {"method": "POST", "path": "", "body": {}}
        )
    )["status"] == 200
    bounded_after_stop = await profile_routes["control/start_profile"](
        {"method": "POST", "path": "", "body": {"num_steps": 10}}
    )
    assert bounded_after_stop["status"] == 400
    assert "num_steps" in bounded_after_stop["body"]["message"]
    assert (
        await profile_routes["control/start_profile"](
            {"method": "POST", "path": "", "body": {}}
        )
    )["status"] == 200

    # Simulate Stop A's late stop echo clearing Start B's pending marker on rc5.
    assert state["deferred_stop_pending"]
    state["pending_start"] = None
    state["deferred_stop_pending"] = False

    # Start C must still be rejected by Dynamo with 409 without reaching rc5.
    start_c = await profile_routes["control/start_profile"](
        {"method": "POST", "path": "", "body": {"start_step": 1}}
    )
    assert start_c["status"] == 409
    assert "already in progress" in start_c["body"]["message"]
    assert handler.engine.llm.start_profile.call_count == 2

    # Stopping B re-enables starting a subsequent window.
    assert (
        await profile_routes["control/stop_profile"](
            {"method": "POST", "path": "", "body": {}}
        )
    )["status"] == 200
    assert (
        await profile_routes["control/start_profile"](
            {"method": "POST", "path": "", "body": {}}
        )
    )["status"] == 200


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("executor", "expected_unbounded_message"),
    [
        (None, "Profiling started"),
        (
            SimpleNamespace(
                request_queue=object(),
                _profile_control_executor=object(),
                _request_sender=object(),
            ),
            "Profiling start requested",
        ),
        (SimpleNamespace(_rpc_client=object()), "Profiling started"),
    ],
    ids=["direct", "ipc-proxy", "rpc"],
)
async def test_start_profile_rejects_bounded_capture_on_older_build(
    handler, profile_routes, monkeypatch, executor, expected_unbounded_message
):
    monkeypatch.setattr(handler_base, "trtllm_request", SimpleNamespace())
    handler.engine.llm._executor = executor

    bounded = await profile_routes["control/start_profile"](
        {"method": "POST", "path": "", "body": {"num_steps": 10}}
    )
    assert bounded["status"] == 400
    assert bounded["body"]["status"] == "error"
    assert "num_steps" in bounded["body"]["message"]
    handler.engine.llm.start_profile.assert_not_called()

    unbounded = await profile_routes["control/start_profile"](
        {"method": "POST", "path": "", "body": {}}
    )
    assert unbounded == {
        "status": 200,
        "body": {"status": "ok", "message": expected_unbounded_message},
    }

    second_start = await profile_routes["control/start_profile"](
        {"method": "POST", "path": "", "body": {}}
    )
    assert second_start["status"] == 409

    stopped = await profile_routes["control/stop_profile"](
        {"method": "POST", "path": "", "body": {}}
    )
    assert stopped == {
        "status": 200,
        "body": {"status": "ok", "message": "Profiling stop requested"},
    }

    # Newer builds with confirmed start/stop ack allow bounded captures and early stop.
    monkeypatch.setattr(
        handler_base,
        "trtllm_request",
        SimpleNamespace(
            PROFILE_START_TIMEOUT="Start timeout",
            PROFILE_STOP_TIMEOUT="Stop timeout",
        ),
    )
    newer_bounded = await profile_routes["control/start_profile"](
        {"method": "POST", "path": "", "body": {"num_steps": 10}}
    )
    assert newer_bounded == {
        "status": 200,
        "body": {"status": "ok", "message": "Profiling started"},
    }
    newer_stop = await profile_routes["control/stop_profile"](
        {"method": "POST", "path": "", "body": {}}
    )
    assert newer_stop == {
        "status": 200,
        "body": {"status": "ok", "message": "Profiling stopped"},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["start_profile", "stop_profile"])
@pytest.mark.parametrize(
    "executor_kind", ["ipc-without-sender", "inherited-generation-executor"]
)
async def test_profile_routes_static_schedule_takes_precedence_over_executor_unavailable(
    monkeypatch, action, executor_kind
):
    monkeypatch.setenv("TLLM_PROFILE_START_STOP", "3-9")
    configured_handler = _make_handler()
    if executor_kind == "ipc-without-sender":
        configured_handler.engine.llm._executor = SimpleNamespace(
            request_queue=object(),
            _profile_control_executor=object(),
            _request_sender=None,
        )
    else:

        class DummyBaseExecutor:
            def start_profile(self, **_kwargs):
                pass

            def stop_profile(self):
                pass

        class DummyInheritedExecutor(DummyBaseExecutor):
            pass

        monkeypatch.setattr(handler_base, "GenerationExecutor", DummyBaseExecutor)
        configured_handler.engine.llm._executor = DummyInheritedExecutor()

    runtime = Mock(spec=["register_engine_http_handler", "system_status_server_url"])
    runtime.system_status_server_url.return_value = "http://localhost:9090"
    llm_worker._register_profile_routes(runtime, configured_handler)
    routes = {
        route: callback
        for (route, callback), _ in runtime.register_engine_http_handler.call_args_list
    }

    response = await routes[f"control/{action}"](
        {"method": "POST", "path": "", "body": {}}
    )
    assert response["status"] == 409
    assert "TLLM_PROFILE_START_STOP" in response["body"]["message"]
    getattr(configured_handler.engine.llm, action).assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["start_profile", "stop_profile"])
async def test_profile_routes_snapshot_static_schedule_at_init(monkeypatch, action):
    # Configured at initialization: clearing env later must not bypass the guard.
    monkeypatch.setenv("TLLM_PROFILE_START_STOP", "3-9")
    configured_handler = _make_handler()
    runtime = Mock(spec=["register_engine_http_handler", "system_status_server_url"])
    runtime.system_status_server_url.return_value = "http://localhost:9090"
    llm_worker._register_profile_routes(runtime, configured_handler)
    configured_routes = {
        route: callback
        for (route, callback), _ in runtime.register_engine_http_handler.call_args_list
    }
    monkeypatch.delenv("TLLM_PROFILE_START_STOP", raising=False)

    engine_call = getattr(configured_handler.engine.llm, action)
    response = await configured_routes[f"control/{action}"](
        {"method": "POST", "path": "", "body": {}}
    )
    assert response["status"] == 409
    assert response["body"]["status"] == "error"
    assert "TLLM_PROFILE_START_STOP" in response["body"]["message"]
    assert await getattr(configured_handler, action)({}) == response["body"]
    engine_call.assert_not_called()

    # Unset at initialization: setting env later must not block active runtime control.
    unconfigured_handler = _make_handler()
    runtime.register_engine_http_handler.reset_mock()
    llm_worker._register_profile_routes(runtime, unconfigured_handler)
    unconfigured_routes = {
        route: callback
        for (route, callback), _ in runtime.register_engine_http_handler.call_args_list
    }
    monkeypatch.setenv("TLLM_PROFILE_START_STOP", "3-9")

    ok_response = await unconfigured_routes[f"control/{action}"](
        {"method": "POST", "path": "", "body": {}}
    )
    assert ok_response["status"] == 200
    getattr(unconfigured_handler.engine.llm, action).assert_called_once_with()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("initial_env", "env_overrides", "expected_configured"),
    [
        ("3-9", None, True),
        ("", None, False),
        ("", {"TLLM_PROFILE_START_STOP": "3-9"}, True),
        ("3-9", {"TLLM_PROFILE_START_STOP": ""}, False),
    ],
    ids=["env-set", "env-unset", "override-enables", "override-clears"],
)
async def test_engine_initialize_snapshots_static_profile_schedule(
    monkeypatch, initial_env, env_overrides, expected_configured
):
    if initial_env:
        monkeypatch.setenv("TLLM_PROFILE_START_STOP", initial_env)
    else:
        monkeypatch.delenv("TLLM_PROFILE_START_STOP", raising=False)

    fake_llm = SimpleNamespace(start_profile=Mock(), stop_profile=Mock())
    engine_args = {"env_overrides": env_overrides} if env_overrides is not None else {}
    engine = TensorRTLLMEngine(engine_args)

    def fake_llm_cls(**kwargs):
        # Mirror TRT-LLM LLM._process_env_overrides() applying overrides during init.
        for key, value in (kwargs.get("env_overrides") or {}).items():
            monkeypatch.setenv(key, str(value))
        return fake_llm

    engine._llm_cls = Mock(side_effect=fake_llm_cls)

    await engine.initialize()
    assert engine.static_profile_schedule_configured is expected_configured

    # Flip the environment after engine initialization; handler must follow engine snapshot.
    if expected_configured:
        monkeypatch.delenv("TLLM_PROFILE_START_STOP", raising=False)
    else:
        monkeypatch.setenv("TLLM_PROFILE_START_STOP", "3-9")

    handler = _make_handler(engine=engine)
    status, payload = await handler._start_profile({})
    if expected_configured:
        assert status == 409
        assert "TLLM_PROFILE_START_STOP" in payload["message"]
        fake_llm.start_profile.assert_not_called()
    else:
        assert status == 200
        fake_llm.start_profile.assert_called_once_with()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "controller_attr",
    ["_profile_controller", "_profiler"],
    ids=["py-executor", "scheduled-encoder-executor"],
)
@pytest.mark.parametrize(
    "controller",
    [
        SimpleNamespace(profile_start_iters={3}, profile_stop_iters={9}),
        SimpleNamespace(
            _env_start_iters=frozenset({3}),
            _env_stop_iters=frozenset({9}),
            profile_start_iters=set(),
            profile_stop_iters=set(),
        ),
    ],
    ids=["rc5-controller", "newer-controller"],
)
async def test_engine_initialize_detects_cached_controller_static_profile_schedule(
    monkeypatch, controller_attr, controller
):
    # Simulate in-process re-init where env_overrides clears TLLM_PROFILE_START_STOP,
    # but TRT-LLM's cached load_iteration_indexes() still populated the controller.
    monkeypatch.setenv("TLLM_PROFILE_START_STOP", "3-9")
    fake_llm = SimpleNamespace(
        _executor=SimpleNamespace(
            engine=SimpleNamespace(**{controller_attr: controller})
        ),
        start_profile=Mock(),
        stop_profile=Mock(),
    )
    engine = TensorRTLLMEngine({"env_overrides": {"TLLM_PROFILE_START_STOP": ""}})

    def fake_llm_cls(**kwargs):
        for key, value in (kwargs.get("env_overrides") or {}).items():
            monkeypatch.setenv(key, str(value))
        return fake_llm

    engine._llm_cls = Mock(side_effect=fake_llm_cls)

    await engine.initialize()
    assert engine.static_profile_schedule_configured is True

    handler = _make_handler(engine=engine)
    status, payload = await handler._start_profile({})
    assert status == 409
    assert "TLLM_PROFILE_START_STOP" in payload["message"]
    fake_llm.start_profile.assert_not_called()


@pytest.mark.asyncio
async def test_start_profile_forwards_all_parameters(handler, monkeypatch, tmp_path):
    monkeypatch.setattr(
        handler_base,
        "trtllm_request",
        SimpleNamespace(PROFILE_STOP_TIMEOUT="Stop timeout"),
    )
    body = {
        "output_dir": str(tmp_path),
        "num_steps": 1,
        "start_step": 0,
        "activities": ["cpu", "GPU", "CUDA", "cuda_profiler"],
        "with_stack": True,
        "record_shapes": True,
        "profile_memory": False,
        "profile_prefix": "é" * 93,
    }

    assert await handler.start_profile(body) == {
        "status": "ok",
        "message": "Profiling started",
    }
    handler.engine.llm.start_profile.assert_called_once_with(**body)


@pytest.mark.asyncio
async def test_start_profile_delegates_profile_prefix_validation_to_trtllm(
    handler, monkeypatch
):
    validator = Mock(side_effect=ValueError("profile_prefix rejected by trtllm"))
    monkeypatch.setattr(
        handler_base,
        "trtllm_request",
        SimpleNamespace(validate_profile_prefix=validator),
    )

    result = await handler.start_profile({"profile_prefix": "ok"})
    assert result == {
        "status": "error",
        "message": "profile_prefix rejected by trtllm",
    }
    validator.assert_called_once_with("ok")
    handler.engine.llm.start_profile.assert_not_called()


@pytest.mark.asyncio
async def test_start_profile_accepts_nullable_parameters(handler):
    body = dict(output_dir=None, num_steps=None, activities=None, profile_prefix=None)

    assert (await handler.start_profile(body))["status"] == "ok"
    handler.engine.llm.start_profile.assert_called_once_with(**body)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("output_dir", ""),
        ("output_dir", 1),
        ("output_dir", "path\0suffix"),
        ("num_steps", 0),
        ("num_steps", -1),
        ("num_steps", True),
        ("num_steps", 1.5),
        ("start_step", -1),
        ("start_step", False),
        ("start_step", None),
        ("start_step", "1"),
        ("activities", []),
        ("activities", "CPU"),
        ("activities", 1),
        ("activities", ["UNKNOWN"]),
        ("activities", ["XPU"]),
        ("activities", ["CPU", 1]),
        ("with_stack", "true"),
        ("record_shapes", 1),
        ("profile_memory", None),
        ("profile_prefix", ""),
        ("profile_prefix", 1),
        ("profile_prefix", "../escape"),
        ("profile_prefix", "sub/trace"),
        ("profile_prefix", "sub\\trace"),
        ("profile_prefix", "trace..json"),
        ("profile_prefix", "trace\0"),
        ("profile_prefix", "é" * 93 + "a"),
    ],
)
async def test_start_profile_rejects_invalid_parameter_values(handler, name, value):
    result = await handler.start_profile({name: value})

    assert result["status"] == "error"
    assert name in result["message"]
    handler.engine.llm.start_profile.assert_not_called()


@pytest.mark.asyncio
async def test_start_profile_rejects_unknown_parameters(handler):
    result = await handler.start_profile({"typo": True, "extra": 1})

    assert result == {
        "status": "error",
        "message": "Unsupported profiling parameter(s): extra, typo",
    }
    handler.engine.llm.start_profile.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["start_profile", "stop_profile"])
@pytest.mark.parametrize("body", [[], "invalid", False])
async def test_profile_rejects_non_object_body(handler, method, body):
    result = await getattr(handler, method)(body)

    assert result == {"status": "error", "message": "Expected a JSON object"}
    getattr(handler.engine.llm, method).assert_not_called()


@pytest.fixture
def older_start_profile(handler):
    def start_profile(output_dir=None, num_steps=None, start_step=0, activities=None):
        pass

    handler.engine.llm.start_profile = create_autospec(start_profile)
    return handler.engine.llm.start_profile


@pytest.mark.asyncio
async def test_start_profile_with_older_signature(
    handler, older_start_profile, monkeypatch, tmp_path
):
    monkeypatch.setattr(handler_base, "trtllm_request", SimpleNamespace())

    result = await handler.start_profile({"output_dir": str(tmp_path), "start_step": 5})

    assert result == {"status": "ok", "message": "Profiling started"}
    older_start_profile.assert_called_once_with(output_dir=str(tmp_path), start_step=5)
    older_start_profile.reset_mock()

    bounded = await handler.start_profile({"output_dir": str(tmp_path), "num_steps": 5})
    assert bounded["status"] == "error"
    assert "num_steps" in bounded["message"]
    older_start_profile.assert_not_called()

    result = await handler.start_profile({"with_stack": False})

    assert result["status"] == "error"
    assert "installed TensorRT-LLM version" in result["message"]
    assert "with_stack" in result["message"]
    older_start_profile.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("activities", [["MEM"], ["CPU", "MEM"], ["CPU", "mem"]])
async def test_start_profile_rejects_mem_with_older_signature(
    handler, older_start_profile, activities
):
    assert await handler.start_profile({"activities": activities}) == {
        "status": "error",
        "message": (
            "Unsupported profiling activity in the installed TensorRT-LLM version: MEM"
        ),
    }
    older_start_profile.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("opaque", [False, True], ids=["kwargs-wrapper", "opaque"])
async def test_start_profile_rejects_mem_without_explicit_capability(handler, opaque):
    engine_start = handler.engine.llm.start_profile

    def wrapped_start_profile(**kwargs):
        engine_start(**kwargs)

    if opaque:
        wrapped_start_profile.__signature__ = object()  # type: ignore[attr-defined]
    handler.engine.llm.start_profile = wrapped_start_profile

    assert await handler.start_profile({"activities": ["MEM"]}) == {
        "status": "error",
        "message": (
            "Unsupported profiling activity in the installed TensorRT-LLM version: MEM"
        ),
    }
    engine_start.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("activities", [["MEM"], ["CPU", "MEM"]])
async def test_start_profile_accepts_mem_with_newer_signature(handler, activities):
    def start_profile(
        output_dir=None,
        num_steps=None,
        start_step=0,
        activities=None,
        with_stack=False,
        record_shapes=False,
        profile_memory=False,
        profile_prefix=None,
    ):
        pass

    handler.engine.llm.start_profile = create_autospec(start_profile)

    assert await handler.start_profile({"activities": activities}) == {
        "status": "ok",
        "message": "Profiling started",
    }
    handler.engine.llm.start_profile.assert_called_once_with(activities=activities)


@pytest.mark.asyncio
@pytest.mark.parametrize("signature_error", [TypeError, ValueError])
async def test_start_profile_without_signature_metadata(
    handler, monkeypatch, signature_error
):
    signature = Mock(side_effect=signature_error("No signature metadata"))
    monkeypatch.setattr(handler_base, "inspect", SimpleNamespace(signature=signature))
    body = {"start_step": 2, "activities": ["CPU"]}

    assert (await handler.start_profile(body))["status"] == "ok"
    signature.assert_called_once_with(handler.engine.llm.start_profile)
    handler.engine.llm.start_profile.assert_called_once_with(**body)


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["start_profile", "stop_profile"])
async def test_profile_method_is_unavailable(handler, method):
    delattr(handler.engine.llm, method)

    result = await getattr(handler, method)({})

    assert result["status"] == "error"
    assert method in result["message"]
    assert "installed TensorRT-LLM version" in result["message"]


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["start_profile", "stop_profile"])
@pytest.mark.parametrize("engine_present", [False, True])
async def test_profile_engine_is_uninitialized(
    handler, profile_routes, method, engine_present
):
    handler.engine = TensorRTLLMEngine({}) if engine_present else None

    response = await profile_routes[f"control/{method}"](
        {"method": "POST", "path": "", "body": {}}
    )

    assert response == {
        "status": 503,
        "body": {"status": "error", "message": "Engine not initialized"},
    }
    assert await getattr(handler, method)({}) == response["body"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "message"),
    [
        ("start_profile", "Profiling already in progress"),
        ("stop_profile", "Trace flush failed"),
    ],
)
async def test_profile_engine_exception(handler, method, message):
    getattr(handler.engine.llm, method).side_effect = RuntimeError(message)

    assert await getattr(handler, method)({}) == {"status": "error", "message": message}


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["start_profile", "stop_profile"])
@pytest.mark.parametrize(
    "method", ["GET", "HEAD", "OPTIONS", "PUT", "DELETE", "post", "PoSt"]
)
async def test_profile_routes_require_post(handler, profile_routes, action, method):
    response = await profile_routes[f"control/{action}"](
        {"method": method, "path": "", "body": {}}
    )

    assert response == {
        "status": 405,
        "body": {"status": "error", "message": "Method not allowed; use POST"},
    }
    getattr(handler.engine.llm, action).assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["start_profile", "stop_profile"])
async def test_profile_routes_reject_subpaths(handler, profile_routes, action):
    response = await profile_routes[f"control/{action}"](
        {"method": "POST", "path": "extra", "body": {}}
    )

    assert response == {
        "status": 404,
        "body": {"status": "error", "message": "Route not found"},
    }
    getattr(handler.engine.llm, action).assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["start_profile", "stop_profile"])
@pytest.mark.parametrize(
    ("executor", "error_message"),
    [
        (
            SimpleNamespace(
                request_queue=object(),
                _profile_control_executor=object(),
                _request_sender=None,
            ),
            "Runtime profiling on the TensorRT-LLM IPC proxy requires a single-owner "
            "request sender. Launch the worker with TRTLLM_PROXY_BATCH_REQUESTS=1 "
            "or use an RPC orchestrator.",
        ),
        (
            SimpleNamespace(
                request_queue=object(),
                _profile_control_executor=None,
                _request_sender=object(),
            ),
            "Runtime profiling is unavailable on this attached TensorRT-LLM IPC proxy.",
        ),
        (
            SimpleNamespace(
                request_queue=object(),
                _proto_admin_client=object(),
                _profile_control_executor=None,
                _frontend_id=1,
                _request_sender=object(),
            ),
            "Runtime profiling is unavailable on this attached TensorRT-LLM IPC proxy.",
        ),
        (
            SimpleNamespace(
                request_queue=object(),
                _proto_admin_client=object(),
                _profile_control_executor=object(),
                _frontend_id=1,
                _request_sender=None,
            ),
            "Runtime profiling is unavailable on this attached TensorRT-LLM IPC proxy.",
        ),
        (
            SimpleNamespace(
                request_queue=object(),
                _proto_admin_client=object(),
                _profile_control_executor=object(),
                _frontend_id=0,
                _request_sender=None,
            ),
            None,
        ),
        (
            SimpleNamespace(
                request_queue=object(),
                _profile_control_executor=object(),
                _request_sender=object(),
            ),
            None,
        ),
        (SimpleNamespace(_profile_control_executor=object()), None),
    ],
    ids=[
        "ipc-without-sender",
        "attached-ipc",
        "attached-ipc-proto-admin",
        "attached-ipc-proto-admin-nonzero-frontend",
        "ipc-proto-admin-owner",
        "ipc-with-sender",
        "non-ipc",
    ],
)
async def test_profile_routes_require_safe_ipc_sender(
    handler, profile_routes, action, executor, error_message
):
    handler.engine.llm._executor = executor
    engine_call = getattr(handler.engine.llm, action)
    response = await profile_routes[f"control/{action}"](
        {"method": "POST", "path": "", "body": {}}
    )

    if error_message is not None:
        assert response == {
            "status": 503,
            "body": {"status": "error", "message": error_message},
        }
        assert await getattr(handler, action)({}) == response["body"]
        engine_call.assert_not_called()
    else:
        assert response["status"] == 200
        assert response["body"]["status"] == "ok"
        if (
            action == "start_profile"
            and getattr(executor, "_proto_admin_client", None) is not None
        ):
            assert response["body"]["message"] == "Profiling started"
        engine_call.assert_called_once_with()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["start_profile", "stop_profile"])
@pytest.mark.parametrize("overrides_profile", [False, True])
async def test_profile_routes_require_executor_implementation(
    handler, profile_routes, monkeypatch, action, overrides_profile
):
    class GenerationExecutor:
        def start_profile(self):
            pass

        def stop_profile(self):
            pass

    class LegacyRayExecutor(GenerationExecutor):
        pass

    class RayExecutor(GenerationExecutor):
        def start_profile(self):
            pass

        def stop_profile(self):
            pass

    monkeypatch.setattr(handler_base, "GenerationExecutor", GenerationExecutor)
    executor_type = RayExecutor if overrides_profile else LegacyRayExecutor
    handler.engine.llm._executor = executor_type()
    engine_call = getattr(handler.engine.llm, action)

    response = await profile_routes[f"control/{action}"](
        {"method": "POST", "path": "", "body": {}}
    )

    if overrides_profile:
        assert response["status"] == 200
        assert response["body"]["status"] == "ok"
        engine_call.assert_called_once_with()
    else:
        assert response == {
            "status": 503,
            "body": {
                "status": "error",
                "message": (
                    "Runtime profiling is not supported on LegacyRayExecutor "
                    "in the installed TensorRT-LLM version"
                ),
            },
        }
        engine_call.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "body", "error", "status"),
    [
        ("start_profile", {"num_steps": 5}, None, 200),
        ("start_profile", {"num_steps": 0}, None, 400),
        ("start_profile", {"unsupported": True}, None, 400),
        ("start_profile", [], None, 400),
        ("stop_profile", [], None, 400),
        ("stop_profile", {"unsupported": True}, None, 400),
        (
            "start_profile",
            {},
            RuntimeError("Profiling is already in progress (or a pending start)"),
            409,
        ),
        ("stop_profile", {}, TimeoutError("Stop timed out"), 504),
        ("stop_profile", {}, RuntimeError("Confirmed backend stop timeout"), 504),
        ("stop_profile", {}, RuntimeError("Trace flush failed"), 500),
        ("start_profile", {}, TimeoutError("Start timed out"), 504),
        ("start_profile", {}, RuntimeError("Confirmed backend start timeout"), 504),
        (
            "start_profile",
            {},
            NotImplementedError(
                "/start_profile is not supported on external frontends"
            ),
            503,
        ),
        (
            "stop_profile",
            {},
            NotImplementedError("/stop_profile is not supported on external frontends"),
            503,
        ),
    ],
)
async def test_profile_routes_map_post_status(
    handler, profile_routes, monkeypatch, action, body, error, status
):
    monkeypatch.setattr(
        handler_base,
        "trtllm_request",
        SimpleNamespace(
            PROFILE_START_TIMEOUT="Confirmed backend start timeout",
            PROFILE_STOP_TIMEOUT="Confirmed backend stop timeout",
        ),
    )
    engine_call = getattr(handler.engine.llm, action)
    engine_call.side_effect = error
    response = await profile_routes[f"control/{action}"](
        {"method": "POST", "path": "", "body": body}
    )

    assert response["status"] == status
    assert response["body"]["status"] == ("ok" if status == 200 else "error")
    if status == 200:
        engine_call.assert_called_once_with(**body)
    elif error is None:
        engine_call.assert_not_called()
    else:
        assert response["body"]["message"] == str(error)
        engine_call.assert_called_once_with()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "cause", "status"),
    [
        ("start_profile", RuntimeError("Profiling is already in progress"), 409),
        ("start_profile", TimeoutError("Start timed out"), 504),
        ("stop_profile", TimeoutError("Stop timed out"), 504),
        ("stop_profile", ValueError("Trace export failed"), 500),
    ],
)
async def test_profile_routes_map_rpc_errors(
    handler, profile_routes, action, cause, status
):
    if handler_base.RPCError is None:
        pytest.skip("TensorRT-LLM RPC error types are unavailable")
    getattr(handler.engine.llm, action).side_effect = handler_base.RPCError(
        "Wrapped worker error", cause=cause
    )

    response = await profile_routes[f"control/{action}"](
        {"method": "POST", "path": "", "body": {}}
    )

    assert response == {
        "status": status,
        "body": {"status": "error", "message": str(cause)},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["start_profile", "stop_profile"])
@pytest.mark.parametrize("unavailable", ["engine", "api"])
async def test_profile_routes_return_503_when_unavailable(
    handler, profile_routes, action, unavailable
):
    if unavailable == "engine":
        handler.engine = None
    else:
        delattr(handler.engine.llm, action)

    response = await profile_routes[f"control/{action}"](
        {"method": "POST", "path": "", "body": {}}
    )
    assert response == {"status": 503, "body": await getattr(handler, action)({})}
    assert response["body"]["status"] == "error"


@pytest.mark.asyncio
@pytest.mark.parametrize("system_url", [None, "http://localhost:9090"])
@pytest.mark.parametrize(
    "publish_metrics", [False, True], ids=["no-publisher", "publisher"]
)
async def test_init_llm_worker_registers_profile_routes_before_serving(
    handler, monkeypatch, publish_metrics, system_url
):
    config = parse_args(["--model", "fake-model", "--gpus-per-node", "1"])
    config.publish_metrics = publish_metrics
    config.publish_kv_events = False
    config.publish_forward_pass_metrics = False

    runtime = Mock(
        spec=[
            "endpoint",
            "register_engine_route",
            "register_engine_http_handler",
            "system_status_server_url",
        ]
    )
    runtime.system_status_server_url.return_value = system_url
    endpoint = runtime.endpoint.return_value
    endpoint.connection_id.return_value = 1
    endpoint.first_token_source = AsyncMock()
    endpoint.serve_endpoint = AsyncMock()

    engine_context = MagicMock()
    engine = Mock(spec=TensorRTLLMEngine)
    engine_context.__aenter__.return_value = engine
    engine.get_attention_dp_size.return_value = 1
    engine.get_kv_cache_capacity.return_value = None
    publisher_context = MagicMock()
    publisher = publisher_context.__aenter__.return_value
    get_publisher = Mock(return_value=publisher_context)
    handler_factory = Mock()
    handler_factory.return_value.get_request_handler.return_value = handler

    monkeypatch.setattr(llm_worker, "is_snapshot_enabled", lambda: False)
    monkeypatch.setattr(llm_worker, "tokenizer_factory", Mock(return_value=None))
    monkeypatch.setattr(llm_worker, "dump_config", Mock())
    monkeypatch.setattr(llm_worker, "LLMBackendMetrics", Mock())
    monkeypatch.setattr(llm_worker, "MetricsCollector", Mock())
    monkeypatch.setattr(metrics, "AdditionalMetricsCollector", Mock())
    monkeypatch.setattr(llm_worker, "get_llm_engine", Mock(return_value=engine_context))
    monkeypatch.setattr(llm_worker, "get_publisher", get_publisher)
    monkeypatch.setattr(llm_worker, "RequestHandlerFactory", handler_factory)
    monkeypatch.setattr(llm_worker, "register_engine_metrics_callback", Mock())
    monkeypatch.setattr(llm_worker, "register_model", AsyncMock())
    monkeypatch.setattr(llm_worker, "register_model_taint_route", Mock())

    await llm_worker.init_llm_worker(runtime, config, asyncio.Event())

    handler_config = handler_factory.return_value.get_request_handler.call_args.args[0]
    if publish_metrics:
        get_publisher.assert_called_once()
        assert handler_config.publisher is publisher
    else:
        get_publisher.assert_not_called()
        assert handler_config.publisher is None

    endpoint.serve_endpoint.assert_awaited_once()
    assert endpoint.serve_endpoint.call_args.args == (handler.generate,)
    expected_routes = (
        ["control/start_profile", "control/stop_profile"] if system_url else []
    )
    runtime.register_engine_route.assert_not_called()
    assert [
        route for (route, _), _ in runtime.register_engine_http_handler.call_args_list
    ] == expected_routes
    assert [
        name
        for name, _, _ in runtime.mock_calls
        if name in {"register_engine_http_handler", "endpoint().serve_endpoint"}
    ] == [
        *(["register_engine_http_handler"] * len(expected_routes)),
        "endpoint().serve_endpoint",
    ]
