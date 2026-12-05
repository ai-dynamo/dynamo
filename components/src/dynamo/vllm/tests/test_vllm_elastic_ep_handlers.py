# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for BaseWorkerHandler.scale_elastic_ep.

Two concerns: input validation (the TP-derived EP-size floor) and fail-fast
handling of a failed grow. vLLM does no rollback on a failed scale, so the
handler restarts the worker instead of recovering in process; the fail-fast
tests assert the restart is actually triggered (via ``_WorkerShutdown``), not
just that a value was returned.

``ray`` is stubbed via the ``stub_ray`` fixture (the scale path imports it
lazily and CI lacks it).
"""

import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("torch")
pytest.importorskip("vllm.config")

from vllm.v1.engine.exceptions import EngineDeadError  # noqa: E402

import dynamo.vllm.handlers as mod  # noqa: E402
from dynamo.vllm.handlers import BaseWorkerHandler  # noqa: E402

pytestmark = [
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]


class _TestWorkerHandler(BaseWorkerHandler):
    async def generate(self, request, context):
        yield {}


def _make_handler(
    tensor_parallel_size: int,
    prefill_context_parallel_size: int = 1,
    data_parallel_size: int = 1,
) -> _TestWorkerHandler:
    handler = _TestWorkerHandler.__new__(_TestWorkerHandler)
    handler.engine_client = SimpleNamespace(
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(
                tensor_parallel_size=tensor_parallel_size,
                prefill_context_parallel_size=prefill_context_parallel_size,
                data_parallel_size=data_parallel_size,
                data_parallel_rank=0,
                data_parallel_external_lb=False,
                data_parallel_hybrid_lb=False,
                # Elastic EP enabled + Ray backend so the capability gate passes.
                enable_elastic_ep=True,
                data_parallel_backend="ray",
            ),
        ),
        scale_elastic_ep=AsyncMock(),
    )
    handler._scale_ep_lock = asyncio.Lock()
    handler._scale_ep_in_progress = False
    return handler


@pytest.fixture
def stub_ray(monkeypatch):
    """Stand in for ray, which the scale path imports lazily and CI lacks."""
    state = SimpleNamespace(list_nodes=lambda **kwargs: [])
    util = SimpleNamespace(state=state)
    monkeypatch.setitem(
        sys.modules, "ray", SimpleNamespace(nodes=lambda: [], util=util)
    )
    monkeypatch.setitem(sys.modules, "ray.util", util)
    monkeypatch.setitem(sys.modules, "ray.util.state", state)
    return state


# --------------------------------------------------------------------------- #
# Input validation and the TP-derived EP-size floor.
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_missing_size_is_rejected():
    handler = _make_handler(tensor_parallel_size=4)

    result = await handler.scale_elastic_ep({})

    assert result["status"] == "error"
    assert "new_data_parallel_size" in result["message"]
    handler.engine_client.scale_elastic_ep.assert_not_awaited()


@pytest.mark.parametrize("size", [0, -1])
@pytest.mark.asyncio
async def test_sizes_below_one_are_rejected(size):
    handler = _make_handler(tensor_parallel_size=4)

    result = await handler.scale_elastic_ep({"new_data_parallel_size": size})

    assert result["status"] == "error"
    assert "must be >= 1" in result["message"]
    handler.engine_client.scale_elastic_ep.assert_not_awaited()


@pytest.mark.parametrize("size", [1.5, "1.5", "abc", [2], True])
@pytest.mark.asyncio
async def test_non_integer_sizes_are_rejected(size):
    """A bare int() would truncate 1.5 -> 1 and coerce True -> 1; reject instead."""
    handler = _make_handler(tensor_parallel_size=4)

    result = await handler.scale_elastic_ep({"new_data_parallel_size": size})

    assert result["status"] == "error"
    assert "must be an integer" in result["message"]
    handler.engine_client.scale_elastic_ep.assert_not_awaited()


@pytest.mark.parametrize("size", [2.0, "2"])
@pytest.mark.asyncio
async def test_integer_valued_sizes_are_accepted(size, stub_ray):
    """Integer-valued floats and decimal-free strings coerce to the exact int."""
    handler = _make_handler(tensor_parallel_size=1)

    result = await handler.scale_elastic_ep({"new_data_parallel_size": size})

    assert result["status"] == "ok"
    handler.engine_client.scale_elastic_ep.assert_awaited_once_with(2)


@pytest.mark.asyncio
async def test_successful_scale_refreshes_dp_range(stub_ray):
    """Prefill DP-rank pinning reads dp_range, so it must follow a shrink."""
    handler = _make_handler(tensor_parallel_size=1, data_parallel_size=4)
    handler.dp_range = (0, 4)
    parallel_config = handler.engine_client.vllm_config.parallel_config

    async def scale(size):  # vLLM updates the config when the scale completes
        parallel_config.data_parallel_size = size

    handler.engine_client.scale_elastic_ep.side_effect = scale
    result = await handler.scale_elastic_ep({"new_data_parallel_size": 2})

    assert result["status"] == "ok"
    assert handler.dp_range == (0, 2)


@pytest.mark.parametrize("old_size, new_size", [(4, 1), (1, 4)])
@pytest.mark.asyncio
async def test_mooncake_scale_across_dp_one_is_rejected(
    old_size, new_size, monkeypatch, stub_ray
):
    """vLLM fixes each core's engine-id suffix at start (only when DP > 1), so a
    Mooncake worker must not scale across DP=1."""
    handler = _make_handler(tensor_parallel_size=2, data_parallel_size=old_size)
    monkeypatch.setattr(mod, "_uses_mooncake_protocol", lambda _cfg: True)

    result = await handler.scale_elastic_ep({"new_data_parallel_size": new_size})

    assert result["status"] == "error"
    assert "cannot cross data_parallel_size=1" in result["message"]
    handler.engine_client.scale_elastic_ep.assert_not_awaited()


@pytest.mark.asyncio
async def test_mooncake_scale_within_dp_above_one_is_allowed(monkeypatch, stub_ray):
    handler = _make_handler(tensor_parallel_size=1, data_parallel_size=4)
    handler.dp_range = (0, 4)
    monkeypatch.setattr(mod, "_uses_mooncake_protocol", lambda _cfg: True)

    result = await handler.scale_elastic_ep({"new_data_parallel_size": 2})

    assert result["status"] == "ok"
    handler.engine_client.scale_elastic_ep.assert_awaited_once_with(2)


@pytest.mark.asyncio
async def test_single_rank_expert_group_is_rejected():
    """At TP=1 a target of dp=1 leaves one EP rank, which EPLB does not allow."""
    handler = _make_handler(tensor_parallel_size=1)

    result = await handler.scale_elastic_ep({"new_data_parallel_size": 1})

    assert result["status"] == "error"
    assert "must be > 1" in result["message"]
    handler.engine_client.scale_elastic_ep.assert_not_awaited()


@pytest.mark.asyncio
async def test_dp_one_allowed_when_tensor_parallelism_widens_the_group(stub_ray):
    """One pod per DP rank: TP=4 still leaves four EP ranks at dp=1."""
    handler = _make_handler(tensor_parallel_size=4)

    result = await handler.scale_elastic_ep({"new_data_parallel_size": 1})

    assert result["status"] == "ok"
    assert result["new_data_parallel_size"] == 1
    handler.engine_client.scale_elastic_ep.assert_awaited_once_with(1)


@pytest.mark.asyncio
async def test_dp_two_allowed_at_tp_one(stub_ray):
    handler = _make_handler(tensor_parallel_size=1)

    result = await handler.scale_elastic_ep({"new_data_parallel_size": 2})

    assert result["status"] == "ok"
    handler.engine_client.scale_elastic_ep.assert_awaited_once_with(2)


@pytest.mark.parametrize("size", [1, 2])
@pytest.mark.asyncio
async def test_prefill_context_parallelism_is_rejected(size):
    """vLLM's elastic EP sizes the EP world as data_parallel_size * tensor_parallel_size
    (excluding PCP) and forbids PCP>1 with DP>1, so a PCP>1 engine cannot be scaled --
    reject instead of admitting a topology elastic EP does not model."""
    handler = _make_handler(tensor_parallel_size=1, prefill_context_parallel_size=2)

    result = await handler.scale_elastic_ep({"new_data_parallel_size": size})

    assert result["status"] == "error"
    assert "prefill_context_parallel_size" in result["message"]
    handler.engine_client.scale_elastic_ep.assert_not_awaited()


# --------------------------------------------------------------------------- #
# Fail-fast handling of a failed grow.
# --------------------------------------------------------------------------- #


class _WorkerShutdown(BaseException):
    """Stand-in for the NoReturn _shutdown_worker / _shutdown_on_engine_dead.
    BaseException (not Exception) so the handler's broad ``except Exception``
    can't swallow it -- the test sees the restart as production does: control
    leaves scale_elastic_ep without reporting success.
    """


_RESTARTED = object()  # sentinel: handler restarted the worker instead of returning


class _FakeVllmEngine:
    """Stand-in engine client: scaling to a ``fail_sizes`` size raises
    ``RuntimeError`` and to a ``dead_sizes`` size raises ``EngineDeadError``.
    ``tensor_parallel_size`` is set so the TP floor check passes and the grow is
    actually attempted.
    """

    def __init__(
        self,
        prev_dp,
        fail_sizes=(),
        dead_sizes=(),
        tensor_parallel_size=1,
        enable_elastic_ep=True,
        data_parallel_backend="ray",
    ):
        self.vllm_config = SimpleNamespace(
            parallel_config=SimpleNamespace(
                data_parallel_size=prev_dp,
                data_parallel_rank=0,
                data_parallel_external_lb=False,
                data_parallel_hybrid_lb=False,
                tensor_parallel_size=tensor_parallel_size,
                enable_elastic_ep=enable_elastic_ep,
                data_parallel_backend=data_parallel_backend,
            )
        )
        self._fail_sizes = list(fail_sizes)
        self._dead_sizes = list(dead_sizes)
        self.calls: list[int] = []  # every requested size, in order

    async def scale_elastic_ep(self, size: int) -> None:
        self.calls.append(size)
        if size in self._dead_sizes:
            raise EngineDeadError()
        if size in self._fail_sizes:
            raise RuntimeError(f"scale to {size} failed")
        self.vllm_config.parallel_config.data_parallel_size = size


def _make_self(engine: _FakeVllmEngine, shutdown_log: list) -> SimpleNamespace:
    def _shutdown_worker():
        shutdown_log.append("worker")
        raise _WorkerShutdown()

    def _shutdown_on_engine_dead(err):
        shutdown_log.append("engine_dead")
        raise _WorkerShutdown()

    return SimpleNamespace(
        _scale_ep_lock=asyncio.Lock(),
        _scale_ep_in_progress=False,
        engine_client=engine,
        _shutdown_worker=_shutdown_worker,
        _shutdown_on_engine_dead=_shutdown_on_engine_dead,
    )


def _run(engine: _FakeVllmEngine, body: dict):
    """Drive scale_elastic_ep. Returns ``(result, shutdown_log)``; ``result`` is
    ``_RESTARTED`` when the handler restarted the worker instead of returning."""
    shutdown_log: list[str] = []

    async def _coro():
        fake_self = _make_self(engine, shutdown_log)
        return await BaseWorkerHandler.scale_elastic_ep(fake_self, body)

    try:
        result = asyncio.run(_coro())
    except _WorkerShutdown:
        result = _RESTARTED
    return result, shutdown_log


def test_scale_success(stub_ray):
    engine = _FakeVllmEngine(prev_dp=2)

    result, shutdown = _run(engine, {"new_data_parallel_size": 3})

    assert shutdown == []  # no restart on success
    assert result["status"] == "ok"
    assert result["new_data_parallel_size"] == 3
    assert engine.calls == [3]


def test_validation_error_does_not_restart_the_worker(stub_ray):
    # Fail-fast is scoped to real scale failures: a request rejected up front
    # (dp=1 at TP=1 collapses the EP world) returns an error and must NOT restart
    # the worker or touch the engine.
    engine = _FakeVllmEngine(prev_dp=2, tensor_parallel_size=1)

    result, shutdown = _run(engine, {"new_data_parallel_size": 1})

    assert shutdown == []  # no restart on a rejected request
    assert result["status"] == "error"
    assert engine.calls == []  # never reached the engine


def test_unsupported_config_is_rejected_without_restart(stub_ray):
    # control/scale_elastic_ep is registered on every worker, but a worker
    # without elastic EP / the Ray DP backend must get a nonfatal error, not a
    # fail-fast restart -- vLLM would raise NotImplementedError before any scale
    # state is mutated.
    engine = _FakeVllmEngine(
        prev_dp=2, enable_elastic_ep=False, data_parallel_backend="mp"
    )

    result, shutdown = _run(engine, {"new_data_parallel_size": 3})

    assert shutdown == []  # a healthy worker is NOT restarted
    assert result["status"] == "error"
    assert "not enabled" in result["message"]
    assert engine.calls == []  # never reached the engine


def test_failed_grow_restarts_the_worker(stub_ray):
    # vLLM does not roll back a failed scale, so a failed grow must fail fast:
    # restart the worker rather than report a recovery that no caller acts on.
    engine = _FakeVllmEngine(prev_dp=2, fail_sizes=[3])

    result, shutdown = _run(engine, {"new_data_parallel_size": 3})

    assert result is _RESTARTED  # never returned a success/recovery dict
    assert shutdown == ["worker"]  # worker restart was triggered
    assert engine.calls == [3]  # grow attempted once; no rollback call


def test_engine_dead_restarts_the_worker(stub_ray):
    # A dead engine routes through the same _shutdown_on_engine_dead path the rest
    # of the handler uses for engine death.
    engine = _FakeVllmEngine(prev_dp=2, dead_sizes=[3])

    result, shutdown = _run(engine, {"new_data_parallel_size": 3})

    assert result is _RESTARTED
    assert shutdown == ["engine_dead"]
    assert engine.calls == [3]  # no rollback call
