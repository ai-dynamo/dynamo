# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for BaseWorkerHandler.scale_elastic_ep.

Three concerns: input validation (the TP-derived EP-size floor), refreshing
the worker's data-parallel range after a successful scale (its per-rank KV
event publishers and FPM relays, then the published range), and fail-fast
handling of a failed grow. vLLM does no rollback on a failed scale, so the
handler restarts the worker instead of recovering in process; the fail-fast
tests assert the restart is actually triggered (via ``_WorkerShutdown``), not
just that a value was returned.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call, patch

import pytest

pytest.importorskip("torch")
pytest.importorskip("vllm.config")

from vllm.v1.engine.exceptions import EngineDeadError  # noqa: E402

from dynamo.llm.exceptions import HttpError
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
    handler.dp_range = (0, data_parallel_size)
    handler._dp_range_has_changed = False
    handler.generate_endpoint = None
    handler.kv_publishers = None
    handler.fpm_relays = None
    handler.start_kv_publishers = None
    handler.start_fpm_relays = None
    return handler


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
async def test_integer_valued_sizes_are_accepted(size):
    """Integer-valued floats and decimal-free strings coerce to the exact int."""
    handler = _make_handler(tensor_parallel_size=1)

    result = await handler.scale_elastic_ep({"new_data_parallel_size": size})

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
async def test_dp_one_allowed_when_tensor_parallelism_widens_the_group():
    """One pod per DP rank: TP=4 still leaves four EP ranks at dp=1."""
    handler = _make_handler(tensor_parallel_size=4)

    result = await handler.scale_elastic_ep({"new_data_parallel_size": 1})

    assert result["status"] == "ok"
    assert result["new_data_parallel_size"] == 1
    handler.engine_client.scale_elastic_ep.assert_awaited_once_with(1)


@pytest.mark.asyncio
async def test_dp_two_allowed_at_tp_one():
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

        def source_addresses(method):
            port = 5557 if method == "get_dynamo_kv_event_source" else 20380
            return [
                (rank, f"tcp://node-{rank}:{port + rank}")
                for rank in range(self.vllm_config.parallel_config.data_parallel_size)
            ]

        self.engine_core = SimpleNamespace(
            call_utility_all_async=AsyncMock(side_effect=source_addresses)
        )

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
        config=SimpleNamespace(engine_args=SimpleNamespace()),
        _shutdown_worker=_shutdown_worker,
        _shutdown_on_engine_dead=_shutdown_on_engine_dead,
        dp_range=(0, engine.vllm_config.parallel_config.data_parallel_size),
        launch_dp_range=(0, engine.vllm_config.parallel_config.data_parallel_size),
        _dp_range_has_changed=False,
        generate_endpoint=_GENERATE_ENDPOINT,
        kv_publishers=None,
        fpm_relays=None,
        start_kv_publishers=None,
        start_fpm_relays=None,
        restore_stat_loggers=None,
    )


_GENERATE_ENDPOINT = object()


class _RankSource:
    """A KV event publisher or FPM relay covering ``ranks``."""

    def __init__(self, ranks):
        self.ranks = ranks
        self.stopped = False

    async def ready(self):
        pass

    def shutdown(self):
        self.stopped = True


def _add_rank_sources(handler: SimpleNamespace) -> None:
    """Give ``handler`` a KV publisher per rank and one FPM relay, as the worker
    factory does, with starters that cover the ranks of the config they get."""
    ranks = range(handler.dp_range[0], sum(handler.dp_range))
    handler.kv_publishers = {rank: _RankSource([rank]) for rank in ranks}
    handler.start_kv_publishers = Mock(
        side_effect=lambda _config, dp_ranks, publisher_endpoints: {
            rank: _RankSource([rank]) for rank in dp_ranks
        }
    )
    handler.fpm_relays = [_RankSource(ranks)]
    handler.start_fpm_relays = Mock(
        side_effect=lambda config, publisher_endpoints: [
            _RankSource(range(config.parallel_config.data_parallel_size))
        ]
    )


def _run(engine: _FakeVllmEngine, body: dict, fake_self=None, publish=None):
    """Drive scale_elastic_ep. Returns ``(result, shutdown_log)``; ``result`` is
    ``_RESTARTED`` when the handler restarted the worker instead of returning.
    ``publish`` stands in for update_model_data_parallel_range."""
    shutdown_log: list[str] = []
    if fake_self is None:
        fake_self = _make_self(engine, shutdown_log)

    async def _coro():
        return await BaseWorkerHandler.scale_elastic_ep(fake_self, body)

    with patch(
        "dynamo.vllm.handlers.update_model_data_parallel_range",
        publish or AsyncMock(),
    ):
        try:
            result = asyncio.run(_coro())
        except _WorkerShutdown:
            result = _RESTARTED
    return result, shutdown_log


@pytest.mark.parametrize("prev_dp,new_dp", [(2, 3), (3, 2)])
def test_scale_success(prev_dp, new_dp):
    engine = _FakeVllmEngine(prev_dp=prev_dp)
    shutdown: list[str] = []
    handler = _make_self(engine, shutdown)
    _add_rank_sources(handler)
    launch_publishers = dict(handler.kv_publishers)
    launch_relay = handler.fpm_relays[0]
    handler.restore_stat_loggers = Mock()
    published_with: list = []
    # Routers and the FPM tracker follow the published range, so its sources
    # must already be running when it is published.
    publish = AsyncMock(
        side_effect=lambda *_: published_with.append(
            (sorted(handler.kv_publishers), list(handler.fpm_relays[0].ranks))
        )
    )

    result, _ = _run(
        engine, {"new_data_parallel_size": new_dp}, fake_self=handler, publish=publish
    )

    assert shutdown == []  # no restart on success
    assert result["status"] == "ok"
    assert result["new_data_parallel_size"] == new_dp
    assert "warning" not in result
    assert engine.calls == [new_dp]
    if new_dp > prev_dp:
        handler.restore_stat_loggers.assert_called_once_with(engine)
    else:
        handler.restore_stat_loggers.assert_not_called()
    assert handler.dp_range == (0, new_dp)
    publish.assert_awaited_once_with(_GENERATE_ENDPOINT, 0, new_dp)
    for rank in range(max(prev_dp, new_dp)):
        if rank < new_dp:
            assert BaseWorkerHandler._to_local_dp_rank(handler, rank) == rank
        else:
            with pytest.raises(
                HttpError, match="outside the worker's current range"
            ) as error:
                BaseWorkerHandler._to_local_dp_rank(handler, rank)
            assert error.value.code == 503
    # The FPM tracker expects every published rank and so reports a missing rank
    # (and the planner drops the pool's metrics) unless one relay covers each.
    assert published_with == [(list(range(new_dp)), list(range(new_dp)))]
    engine.engine_core.call_utility_all_async.assert_any_await("get_dynamo_fpm_source")
    assert engine.engine_core.call_utility_all_async.await_count == (
        2 if new_dp > prev_dp else 1
    )
    handler.start_fpm_relays.assert_called_once_with(
        engine.vllm_config,
        publisher_endpoints={
            rank: f"tcp://node-{rank}:{20380 + rank}" for rank in range(new_dp)
        },
    )
    assert launch_relay.stopped
    for rank, publisher in launch_publishers.items():
        assert publisher.stopped == (rank >= new_dp)
        assert rank >= new_dp or handler.kv_publishers[rank] is publisher
    added = list(range(prev_dp, new_dp))
    if added:
        handler.start_kv_publishers.assert_called_once_with(
            engine.vllm_config,
            dp_ranks=added,
            publisher_endpoints={
                rank: f"tcp://node-{rank}:{5557 + rank}" for rank in added
            },
        )
    else:
        handler.start_kv_publishers.assert_not_called()


@pytest.mark.core
def test_scale_round_trip_rejects_removed_ranks():
    engine = _FakeVllmEngine(prev_dp=2)
    handler = _make_self(engine, [])
    assert BaseWorkerHandler._to_local_dp_rank(handler, 3) is None
    publish = AsyncMock()

    for size in [2, 4, 2, 2]:
        result, _ = _run(
            engine,
            {"new_data_parallel_size": size},
            fake_self=handler,
            publish=publish,
        )
        assert result["status"] == "ok"
        assert handler.dp_range == (0, size)
        for rank in range(size):
            assert BaseWorkerHandler._to_local_dp_rank(handler, rank) == rank
    assert handler.launch_dp_range == (0, 2)
    assert BaseWorkerHandler._to_local_dp_rank(handler, None) is None
    for rank in [2, 3]:
        with pytest.raises(
            HttpError, match="outside the worker's current range"
        ) as error:
            BaseWorkerHandler._to_local_dp_rank(handler, rank)
        assert error.value.code == 503
    assert publish.await_args_list == [
        call(_GENERATE_ENDPOINT, 0, 4),
        call(_GENERATE_ENDPOINT, 0, 2),
    ]


@pytest.mark.parametrize("prev_dp,new_dp", [(2, 3), (3, 2)])
def test_state_agent_mode_warns_about_added_ranks(prev_dp, new_dp):
    # State-agent mode has no per-rank publishers to start, so a grow publishes
    # ranks that send no KV events. Say so instead of failing silently.
    engine = _FakeVllmEngine(prev_dp=prev_dp)
    with patch("dynamo.vllm.handlers.state_agent_settings", return_value=object()):
        result, shutdown = _run(engine, {"new_data_parallel_size": new_dp})

    assert shutdown == []
    assert result["status"] == "ok"
    if new_dp > prev_dp:
        assert "KV state-agent mode" in result["warning"]
    else:
        assert "warning" not in result


def test_scale_success_survives_a_failed_dp_range_publish():
    # The engine has already scaled, so a failure to start a relay or to update
    # discovery must not turn the scale into an error or a restart.
    engine = _FakeVllmEngine(prev_dp=2)
    shutdown: list[str] = []
    handler = _make_self(engine, shutdown)
    _add_rank_sources(handler)
    launch_relays = handler.fpm_relays
    handler.start_kv_publishers.side_effect = Exception("publisher bind failed")
    handler.start_fpm_relays.side_effect = RuntimeError("relay bind failed")
    publish = AsyncMock(side_effect=OSError("discovery unavailable"))

    result, _ = _run(
        engine, {"new_data_parallel_size": 3}, fake_self=handler, publish=publish
    )

    assert shutdown == []
    assert result["status"] == "ok"
    assert "discovery unavailable" in result["warning"]
    assert "publisher bind failed" in result["warning"]
    assert "relay bind failed" in result["warning"]
    assert handler.dp_range == (0, 3)
    assert handler.fpm_relays is launch_relays
    assert not launch_relays[0].stopped
    publish.assert_awaited_once_with(_GENERATE_ENDPOINT, 0, 3)


@pytest.mark.parametrize(
    "source,error_type",
    [("kv", TypeError), ("fpm", AttributeError), ("discovery", ValueError)],
)
def test_scale_reraises_unexpected_post_scale_errors(source, error_type):
    engine = _FakeVllmEngine(prev_dp=2)
    shutdown: list[str] = []
    handler = _make_self(engine, shutdown)
    _add_rank_sources(handler)
    publish = AsyncMock()
    error = error_type("unexpected post-scale failure")
    if source == "kv":
        handler.start_kv_publishers.side_effect = error
    elif source == "fpm":
        handler.start_fpm_relays.side_effect = error
    else:
        publish.side_effect = error

    with pytest.raises(error_type, match="unexpected post-scale failure") as raised:
        _run(engine, {"new_data_parallel_size": 3}, fake_self=handler, publish=publish)

    assert raised.value is error
    assert shutdown == []
    assert handler.dp_range == (0, 3)
    assert handler._scale_ep_in_progress is False
    if source != "discovery":
        publish.assert_not_awaited()


def test_scale_warns_when_added_publisher_is_not_ready():
    engine = _FakeVllmEngine(prev_dp=2)
    handler = _make_self(engine, [])
    _add_rank_sources(handler)
    added = _RankSource([2])
    added.ready = AsyncMock(side_effect=RuntimeError("source registration failed"))
    handler.start_kv_publishers.return_value = {2: added}
    handler.start_kv_publishers.side_effect = None
    published_with = []
    publish = AsyncMock(
        side_effect=lambda *_: published_with.append(
            added.stopped and 2 not in handler.kv_publishers
        )
    )

    result, _ = _run(
        engine, {"new_data_parallel_size": 3}, fake_self=handler, publish=publish
    )

    assert result["status"] == "ok"
    assert "source registration failed" in result["warning"]
    assert added.stopped
    assert 2 not in handler.kv_publishers
    assert publish.await_count == 1
    assert published_with == [True]


@pytest.mark.parametrize("source_ranks", [[0, 1], [0, 1, 2, 2]])
def test_scale_preserves_fpm_relay_when_rank_sources_are_incomplete(source_ranks):
    engine = _FakeVllmEngine(prev_dp=2)
    handler = _make_self(engine, [])
    _add_rank_sources(handler)
    launch_relays = handler.fpm_relays
    engine.engine_core.call_utility_all_async.side_effect = None
    engine.engine_core.call_utility_all_async.return_value = [
        (rank, f"tcp://node-{rank}:{20380 + rank}") for rank in source_ranks
    ]
    publish = AsyncMock()

    result, _ = _run(
        engine, {"new_data_parallel_size": 3}, fake_self=handler, publish=publish
    )

    assert result["status"] == "ok"
    assert "FPM publisher addresses do not cover" in result["warning"]
    assert handler.fpm_relays is launch_relays
    assert not launch_relays[0].stopped
    handler.start_fpm_relays.assert_not_called()
    publish.assert_awaited_once_with(_GENERATE_ENDPOINT, 0, 3)


@pytest.mark.parametrize("source_ranks", [[0, 1], [0, 1, 2, 2]])
def test_scale_does_not_start_kv_publishers_with_incomplete_sources(source_ranks):
    engine = _FakeVllmEngine(prev_dp=2)
    handler = _make_self(engine, [])
    _add_rank_sources(handler)
    handler.fpm_relays = None
    engine.engine_core.call_utility_all_async.side_effect = None
    engine.engine_core.call_utility_all_async.return_value = [
        (rank, f"tcp://node-{rank}:{5557 + rank}") for rank in source_ranks
    ]

    result, shutdown = _run(engine, {"new_data_parallel_size": 3}, fake_self=handler)

    assert shutdown == []
    assert result["status"] == "ok"
    assert "KV publisher addresses do not cover" in result["warning"]
    handler.start_kv_publishers.assert_not_called()
    assert list(handler.kv_publishers) == [0, 1]


def test_validation_error_does_not_restart_the_worker():
    # Fail-fast is scoped to real scale failures: a request rejected up front
    # (dp=1 at TP=1 collapses the EP world) returns an error and must NOT restart
    # the worker or touch the engine.
    engine = _FakeVllmEngine(prev_dp=2, tensor_parallel_size=1)

    result, shutdown = _run(engine, {"new_data_parallel_size": 1})

    assert shutdown == []  # no restart on a rejected request
    assert result["status"] == "error"
    assert engine.calls == []  # never reached the engine


def test_unsupported_config_is_rejected_without_restart():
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


def test_failed_grow_restarts_the_worker():
    # vLLM does not roll back a failed scale, so a failed grow must fail fast:
    # restart the worker rather than report a recovery that no caller acts on.
    engine = _FakeVllmEngine(prev_dp=2, fail_sizes=[3])
    publish = AsyncMock()

    result, shutdown = _run(engine, {"new_data_parallel_size": 3}, publish=publish)

    assert result is _RESTARTED  # never returned a success/recovery dict
    assert shutdown == ["worker"]  # worker restart was triggered
    assert engine.calls == [3]  # grow attempted once; no rollback call
    publish.assert_not_awaited()


def test_engine_dead_restarts_the_worker():
    # A dead engine routes through the same _shutdown_on_engine_dead path the rest
    # of the handler uses for engine death.
    engine = _FakeVllmEngine(prev_dp=2, dead_sizes=[3])
    publish = AsyncMock()

    result, shutdown = _run(engine, {"new_data_parallel_size": 3}, publish=publish)

    assert result is _RESTARTED
    assert shutdown == ["engine_dead"]
    assert engine.calls == [3]  # no rollback call
    publish.assert_not_awaited()
