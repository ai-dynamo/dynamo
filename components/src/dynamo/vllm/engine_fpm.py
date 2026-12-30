# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Forward pass metrics from the stats that vLLM gives its stat loggers.

With ``enable_logging_iteration_details``, vLLM 0.36 reports the GPU time and
the workload of each iteration, a summary of the waiting requests, and when an
engine stops and resumes stepping. ``EngineFpm`` publishes these reports from
the worker process, so the engine keeps its own scheduler class. Where vLLM
cannot give them, ``InstrumentedScheduler`` produces the metrics instead.
"""

from __future__ import annotations

import logging
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from vllm.config import VllmConfig
from vllm.v1.metrics.loggers import LoggingStatLogger
from vllm.v1.metrics.stats import SchedulerStats

from dynamo.llm import FpmDirectPublisher
from dynamo.runtime import Endpoint

from .args import fpm_scheduler_cls
from .dp_topology import get_dp_range_for_worker
from .instrumented_scheduler import InstrumentedScheduler

if TYPE_CHECKING:
    # vLLM 0.34 (CPU and XPU images) has no such module.
    from vllm.v1.metrics.iteration_workload import QueuedWorkload
    from vllm.v1.metrics.stats import SchedulerIterationDetails

logger = logging.getLogger(__name__)

# A step that takes this long ran a forward pass. One without a batch, such as
# one that waits for remote KV, is faster, and the record of a shorter pass comes
# soon enough.
_MIN_PASS_SECS = 0.1

# A dummy batch, which a rank without work runs while its peers step.
_NO_WORKLOAD = SimpleNamespace(
    sum_prefill_kv_tokens=0,
    var_prefill_length=0.0,
    sum_decode_kv_tokens=0,
    var_decode_kv_tokens=0.0,
)


class EngineFpm:
    """Publishes the iterations and the idle state that vLLM reports.

    Stat loggers call ``record`` from engine start on. Until ``start``, only the
    idle state is kept: vLLM reports it once, when a rank stops stepping.
    """

    def __init__(self, vllm_config: VllmConfig) -> None:
        self._first_rank, self._dp_size = get_dp_range_for_worker(vllm_config)
        parallel_config = vllm_config.parallel_config
        # The DP ranks of an MoE model step together, so equal indexes are the
        # same iteration. A rank added by elastic EP starts its index at 0.
        self._ranks_share_index = (
            parallel_config.data_parallel_size > 1
            and vllm_config.model_config.is_moe
            and not parallel_config.enable_elastic_ep
        )
        self._idle: dict[int, dict[str, Any]] = {}
        self._last_stats: dict[int, float] = {}
        self._publisher: FpmDirectPublisher | None = None
        self._failed = False

    def start(self, endpoint: Endpoint, worker_id: str) -> FpmDirectPublisher:
        """Publish from now on, as ``worker_id`` on ``endpoint``."""
        publisher = FpmDirectPublisher.for_engine(
            endpoint, worker_id, first_rank=self._first_rank, dp_size=self._dp_size
        )
        for dp_rank, queued in self._idle.items():
            publisher.set_idle(dp_rank=dp_rank, **queued)
        self._publisher = publisher
        return publisher

    def record(self, dp_rank: int, stats: SchedulerStats) -> None:
        """Publish one stats message of ``dp_rank``."""
        # Elastic EP can add ranks that the publisher was not made for.
        if self._failed or not 0 <= dp_rank - self._first_rank < self._dp_size:
            return
        try:
            self._record(dp_rank, stats)
        except Exception:
            # An error here would end vLLM's output handler, and with it all
            # requests. Without heartbeats the metrics go stale, not idle.
            self._failed = True
            if self._publisher is not None:
                self._publisher.shutdown()
            logger.warning(
                "Forward pass metrics stopped: a vLLM stats message could not "
                "be published",
                exc_info=True,
            )

    def _record(self, dp_rank: int, stats: SchedulerStats) -> None:
        # vLLM sends stats at the end of each step, but the record of a pass
        # often one or two steps later. During long passes, a canary that waits
        # behind them would time out before the record comes.
        now = time.monotonic()
        step_secs = now - self._last_stats.get(dp_rank, now)
        self._last_stats[dp_rank] = now
        if (
            self._publisher is not None
            and stats.engine_idle is None
            and step_secs >= _MIN_PASS_SECS
        ):
            self._publisher.note_progress()

        if self._publisher is not None and stats.iteration_records:
            queued = _queued_fields(stats.queued_workload)
            for iteration in stats.iteration_records:
                self._publish(dp_rank, iteration, queued)

        # A paused engine stops stepping too, but can keep running requests.
        if stats.engine_idle and not stats.num_running_reqs:
            self._idle[dp_rank] = _queued_fields(stats.queued_workload)
            if self._publisher is not None:
                self._publisher.set_idle(dp_rank=dp_rank, **self._idle[dp_rank])
        elif self._idle.pop(dp_rank, None) is not None:
            if self._publisher is not None:
                self._publisher.clear_idle(dp_rank)

    def _publish(
        self,
        dp_rank: int,
        iteration: SchedulerIterationDetails,
        queued: dict[str, Any],
    ) -> None:
        assert self._publisher is not None
        workload = iteration.scheduled_workload or _NO_WORKLOAD
        self._publisher.publish(
            dp_rank=dp_rank,
            scheduled_num_prefill_requests=iteration.num_ctx_requests,
            scheduled_sum_prefill_tokens=iteration.num_ctx_tokens,
            scheduled_var_prefill_length=workload.var_prefill_length,
            scheduled_sum_prefill_kv_tokens=workload.sum_prefill_kv_tokens,
            scheduled_num_decode_requests=iteration.num_generation_requests,
            scheduled_sum_decode_kv_tokens=workload.sum_decode_kv_tokens,
            scheduled_var_decode_kv_tokens=workload.var_decode_kv_tokens,
            wall_time_secs=iteration.elapsed_ms / 1000,
            iteration_id=(
                iteration.iteration_index if self._ranks_share_index else None
            ),
            **queued,
        )


def _queued_fields(queued: QueuedWorkload) -> dict[str, Any]:
    return {
        "queued_num_prefill_requests": queued.num_prefill_requests,
        "queued_sum_prefill_tokens": queued.sum_prefill_tokens,
        "queued_var_prefill_length": queued.var_prefill_length,
        "queued_num_decode_requests": queued.num_decode_requests,
        "queued_sum_decode_kv_tokens": queued.sum_decode_kv_tokens,
        "queued_var_decode_kv_tokens": queued.var_decode_kv_tokens,
    }


def uses_instrumented_scheduler(vllm_config: VllmConfig) -> bool:
    """Whether the EngineCore runs an InstrumentedScheduler, and with it an FPM
    publisher of its own.

    Resolution errors propagate: the EngineCore resolves the same class.
    """
    scheduler_cls = vllm_config.scheduler_config.get_scheduler_cls()
    return isinstance(scheduler_cls, type) and issubclass(
        scheduler_cls, InstrumentedScheduler
    )


def select_fpm_source(vllm_config: VllmConfig) -> EngineFpm | None:
    """Turn on vLLM's reports, or ``InstrumentedScheduler`` where it has none.

    vLLM times iterations only on some setups: not with a Ray executor, for
    example. A user who asks for ``InstrumentedScheduler`` gets its metrics.
    Call this before the engine starts.
    """
    if uses_instrumented_scheduler(vllm_config):
        return None

    observability_config = vllm_config.observability_config
    user_wants_log = observability_config.enable_logging_iteration_details
    observability_config.enable_logging_iteration_details = True
    if vllm_config.gpu_iteration_timing:
        if not user_wants_log:
            logging.getLogger(LoggingStatLogger.__module__).addFilter(
                _is_not_iteration_line
            )
        logger.info("Forward pass metrics enabled: published from vLLM's own stats")
        return EngineFpm(vllm_config)

    observability_config.enable_logging_iteration_details = user_wants_log
    scheduler_config = vllm_config.scheduler_config
    scheduler_config.scheduler_cls = fpm_scheduler_cls(scheduler_config.scheduler_cls)
    return None


def _is_not_iteration_line(record: logging.LogRecord) -> bool:
    """Filter out the line that vLLM logs for each iteration it reports."""
    return record.funcName != LoggingStatLogger._log_iteration.__name__
