# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for forward pass metrics published from vLLM's own stats."""

import logging
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.metrics.loggers import LoggingStatLogger
from vllm.v1.metrics.stats import SchedulerIterationDetails

from dynamo.vllm import engine_fpm
from dynamo.vllm.engine_fpm import EngineFpm, select_fpm_source
from dynamo.vllm.instrumented_scheduler import InstrumentedScheduler
from dynamo.vllm.publisher import StatLoggerFactory

pytestmark = [
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.core,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]

# vLLM 0.34 (CPU and XPU images) has no workload summaries.
workload = pytest.importorskip("vllm.v1.metrics.iteration_workload")
QueuedWorkload = workload.QueuedWorkload
ScheduledWorkload = workload.ScheduledWorkload

_NO_QUEUE = {
    "queued_num_prefill_requests": 0,
    "queued_sum_prefill_tokens": 0,
    "queued_var_prefill_length": 0.0,
    "queued_num_decode_requests": 0,
    "queued_sum_decode_kv_tokens": 0,
    "queued_var_decode_kv_tokens": 0.0,
}


class _CustomScheduler:
    pass


def _vllm_config(
    *,
    dp_size=1,
    is_moe=False,
    elastic=False,
    gpu_timing=True,
    scheduler_cls=None,
):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_external_lb=False,
            data_parallel_hybrid_lb=False,
            data_parallel_rank=0,
            data_parallel_size=dp_size,
            enable_elastic_ep=elastic,
        ),
        model_config=SimpleNamespace(is_moe=is_moe),
        scheduler_config=SimpleNamespace(
            scheduler_cls=scheduler_cls,
            get_scheduler_cls=lambda: scheduler_cls or AsyncScheduler,
        ),
        observability_config=SimpleNamespace(enable_logging_iteration_details=False),
        gpu_iteration_timing=gpu_timing,
    )


def _stats(*records, queued=QueuedWorkload(), idle=None, running=0):
    """The fields of ``SchedulerStats`` that are read; vLLM 0.35 cannot build one
    with ``engine_idle``."""
    return SimpleNamespace(
        iteration_records=list(records),
        queued_workload=queued,
        engine_idle=idle,
        num_running_reqs=running,
        kv_cache_usage=0.0,
    )


def _iteration(index=0, **fields):
    counts = {
        "num_ctx_requests": 0,
        "num_ctx_tokens": 0,
        "num_generation_requests": 1,
        "num_generation_tokens": 1,
        "elapsed_ms": 10.0,
        "scheduled_workload": ScheduledWorkload(sum_decode_kv_tokens=100),
    }
    return SchedulerIterationDetails(iteration_index=index, **{**counts, **fields})


@pytest.fixture
def clock(monkeypatch):
    clock = Mock(return_value=100.0)
    monkeypatch.setattr(engine_fpm, "time", SimpleNamespace(monotonic=clock))
    return clock


@pytest.fixture
def publisher(monkeypatch, clock):
    publisher = Mock()
    monkeypatch.setattr(
        engine_fpm,
        "FpmDirectPublisher",
        SimpleNamespace(for_engine=Mock(return_value=publisher)),
    )
    return publisher


def test_record_publishes_each_iteration_with_the_queue_of_its_message(publisher):
    fpm = EngineFpm(_vllm_config())
    fpm.start("endpoint", "worker")
    queued = QueuedWorkload(
        num_prefill_requests=3,
        sum_prefill_tokens=300,
        var_prefill_length=4.0,
        num_decode_requests=2,
        sum_decode_kv_tokens=50,
        var_decode_kv_tokens=1.5,
    )
    mixed = _iteration(
        num_ctx_requests=2,
        num_ctx_tokens=512,
        num_generation_requests=4,
        num_generation_tokens=4,
        elapsed_ms=12.5,
        scheduled_workload=ScheduledWorkload(
            sum_prefill_kv_tokens=64,
            var_prefill_length=9.0,
            sum_decode_kv_tokens=4000,
            var_decode_kv_tokens=2.5,
        ),
    )
    dummy = _iteration(
        1, num_generation_requests=0, is_dummy=True, scheduled_workload=None
    )

    fpm.record(0, _stats(mixed, dummy, queued=queued, running=6))

    queue = {
        "queued_num_prefill_requests": 3,
        "queued_sum_prefill_tokens": 300,
        "queued_var_prefill_length": 4.0,
        "queued_num_decode_requests": 2,
        "queued_sum_decode_kv_tokens": 50,
        "queued_var_decode_kv_tokens": 1.5,
    }
    assert publisher.mock_calls == [
        call.publish(
            dp_rank=0,
            scheduled_num_prefill_requests=2,
            scheduled_sum_prefill_tokens=512,
            scheduled_var_prefill_length=9.0,
            scheduled_sum_prefill_kv_tokens=64,
            scheduled_num_decode_requests=4,
            scheduled_sum_decode_kv_tokens=4000,
            scheduled_var_decode_kv_tokens=2.5,
            wall_time_secs=0.0125,
            iteration_id=None,
            **queue,
        ),
        call.publish(
            dp_rank=0,
            scheduled_num_prefill_requests=0,
            scheduled_sum_prefill_tokens=0,
            scheduled_var_prefill_length=0.0,
            scheduled_sum_prefill_kv_tokens=0,
            scheduled_num_decode_requests=0,
            scheduled_sum_decode_kv_tokens=0,
            scheduled_var_decode_kv_tokens=0.0,
            wall_time_secs=0.01,
            iteration_id=None,
            **queue,
        ),
    ]


@pytest.mark.parametrize(
    ("config", "iteration_id"),
    [
        ({"dp_size": 2, "is_moe": True}, 7),
        # Dense ranks step on their own, so equal indexes mean nothing.
        ({"dp_size": 2, "is_moe": False}, None),
        ({"dp_size": 1, "is_moe": True}, None),
        ({"dp_size": 2, "is_moe": True, "elastic": True}, None),
    ],
)
def test_iteration_id_is_set_only_for_ranks_that_step_together(
    publisher, config, iteration_id
):
    fpm = EngineFpm(_vllm_config(**config))
    fpm.start("endpoint", "worker")

    fpm.record(0, _stats(_iteration(7)))

    assert publisher.publish.call_args.kwargs["iteration_id"] == iteration_id


def test_long_pass_reports_progress_before_its_record_arrives(publisher, clock):
    fpm = EngineFpm(_vllm_config())
    fpm.start("endpoint", "worker")

    # The engine resumes and runs two 2 s passes. The record of the first one
    # comes with the stats of the second.
    fpm.record(0, _stats(idle=False, running=1))
    clock.return_value += 2.0
    fpm.record(0, _stats(running=1))
    assert publisher.mock_calls == [call.note_progress()]

    clock.return_value += 2.0
    fpm.record(0, _stats(_iteration(), running=1))
    assert [c[0] for c in publisher.mock_calls] == [
        "note_progress",
        "note_progress",
        "publish",
    ]


def test_steps_without_a_pass_and_idle_reports_are_no_progress(publisher, clock):
    fpm = EngineFpm(_vllm_config())
    fpm.start("endpoint", "worker")

    # The engine steps without a batch while requests wait for remote KV.
    for _ in range(200):
        fpm.record(0, _stats(running=1))
        clock.return_value += 0.002
    fpm.record(0, _stats(idle=True))
    clock.return_value += 60.0
    fpm.record(0, _stats(idle=False, running=1))

    publisher.note_progress.assert_not_called()


def test_idle_state_reported_before_start_is_kept(publisher):
    fpm = EngineFpm(_vllm_config(dp_size=3))
    fpm.record(0, _stats(idle=True))
    fpm.record(1, _stats(idle=True))
    fpm.record(1, _stats(idle=False, running=1))
    fpm.record(2, _stats(_iteration()))

    assert fpm.start("endpoint", "worker") is publisher

    assert engine_fpm.FpmDirectPublisher.for_engine.mock_calls == [
        call("endpoint", "worker", first_rank=0, dp_size=3)
    ]
    assert publisher.mock_calls == [call.set_idle(dp_rank=0, **_NO_QUEUE)]


def test_idle_and_resume_reports_start_and_stop_heartbeats(publisher):
    fpm = EngineFpm(_vllm_config())
    fpm.start("endpoint", "worker")
    waiting = QueuedWorkload(num_prefill_requests=1, sum_prefill_tokens=8)

    fpm.record(0, _stats(running=1))
    fpm.record(0, _stats(idle=True, queued=waiting))
    fpm.record(0, _stats(idle=False, running=1))
    fpm.record(0, _stats(running=1))

    queue = _NO_QUEUE | {
        "queued_num_prefill_requests": 1,
        "queued_sum_prefill_tokens": 8,
    }
    assert publisher.mock_calls == [
        call.set_idle(dp_rank=0, **queue),
        call.clear_idle(0),
    ]


def test_paused_engine_with_running_requests_is_not_idle(publisher):
    fpm = EngineFpm(_vllm_config())
    fpm.start("endpoint", "worker")

    fpm.record(0, _stats(idle=True, running=2))

    assert publisher.mock_calls == []


def test_rank_outside_the_worker_is_ignored(publisher):
    fpm = EngineFpm(_vllm_config(dp_size=2, is_moe=True, elastic=True))
    fpm.start("endpoint", "worker")

    fpm.record(2, _stats(_iteration(), idle=True))

    assert publisher.mock_calls == []


def test_publish_error_stops_the_metrics_and_not_the_engine(publisher, caplog):
    publisher.publish.side_effect = RuntimeError("FPM publisher channel closed")
    fpm = EngineFpm(_vllm_config())
    fpm.start("endpoint", "worker")

    with caplog.at_level(logging.WARNING, logger=engine_fpm.__name__):
        fpm.record(0, _stats(_iteration()))
        fpm.record(0, _stats(_iteration(), idle=True))

    assert publisher.publish.call_count == 1
    publisher.shutdown.assert_called_once_with()
    publisher.set_idle.assert_not_called()
    assert caplog.text.count("Forward pass metrics stopped") == 1


def test_stat_logger_passes_scheduler_stats_to_the_metrics():
    factory = StatLoggerFactory(endpoint=None, component_gauges=Mock())
    factory.fpm = Mock()
    stat_logger = factory.create_stat_logger(dp_rank=1)
    stats = _stats()

    stat_logger.record(stats, None)
    stat_logger.record(None, None)

    assert factory.fpm.mock_calls == [call.record(1, stats)]


@pytest.fixture
def iteration_log(caplog):
    """Log one iteration as vLLM does, and return whether the line came out."""
    logger = logging.getLogger(LoggingStatLogger.__module__)
    # VLLM_LOGGING_LEVEL can be above INFO.
    caplog.set_level(logging.INFO, logger=logger.name)
    filters = list(logger.filters)

    def log_iteration():
        caplog.clear()
        logger.addHandler(caplog.handler)
        try:
            LoggingStatLogger._log_iteration(
                Mock(_log_prefix_for_engine=lambda _idx: "", kv_cache_device="GPU"),
                _iteration(),
                SimpleNamespace(kv_cache_usage=0.0),
                0,
            )
            logger.info("Avg prompt throughput")
        finally:
            logger.removeHandler(caplog.handler)
        assert "Avg prompt throughput" in caplog.text
        return "Iteration(0)" in caplog.text

    yield log_iteration
    logger.filters[:] = filters


@pytest.mark.parametrize("user_wants_log", [False, True])
def test_engine_stats_are_selected_without_the_line_per_iteration(
    iteration_log, user_wants_log
):
    config = _vllm_config(scheduler_cls=_CustomScheduler)
    config.observability_config.enable_logging_iteration_details = user_wants_log
    assert iteration_log()

    assert isinstance(select_fpm_source(config), EngineFpm)

    assert config.observability_config.enable_logging_iteration_details is True
    assert config.scheduler_config.scheduler_cls is _CustomScheduler
    assert iteration_log() is user_wants_log


def test_instrumented_scheduler_is_selected_without_gpu_timing(iteration_log):
    config = _vllm_config(gpu_timing=False)

    assert select_fpm_source(config) is None

    assert config.observability_config.enable_logging_iteration_details is False
    assert (
        config.scheduler_config.scheduler_cls
        == "dynamo.vllm.instrumented_scheduler.InstrumentedScheduler"
    )
    assert iteration_log()


def test_instrumented_scheduler_that_the_user_chose_is_kept(iteration_log):
    config = _vllm_config(scheduler_cls=InstrumentedScheduler)

    assert select_fpm_source(config) is None

    assert config.observability_config.enable_logging_iteration_details is False
    assert config.scheduler_config.scheduler_cls is InstrumentedScheduler
