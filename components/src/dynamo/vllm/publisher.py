# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import logging
from typing import TYPE_CHECKING, Optional

from prometheus_client import CollectorRegistry
from vllm.config import VllmConfig
from vllm.v1.metrics.loggers import StatLoggerBase
from vllm.v1.metrics.stats import IterationStats, SchedulerStats

from dynamo.common.utils.prometheus import LLMBackendMetrics
from dynamo.llm import WorkerMetricsPublisher
from dynamo.runtime import Endpoint

if TYPE_CHECKING:
    from .engine_fpm import EngineFpm

# Create a dedicated registry for dynamo_component metrics
# This ensures these metrics are isolated and can be exposed via their own callback
DYNAMO_COMPONENT_REGISTRY = CollectorRegistry()


class DynamoStatLoggerPublisher(StatLoggerBase):
    """Stat logger publisher. Wrapper for the WorkerMetricsPublisher to match the StatLoggerBase interface."""

    def __init__(
        self,
        endpoint: Optional[Endpoint],
        dp_rank: int = 0,
        component_gauges: Optional[LLMBackendMetrics] = None,
        fpm: Optional["EngineFpm"] = None,
    ) -> None:
        self.inner = WorkerMetricsPublisher()
        self.fpm = fpm
        self._endpoint = endpoint
        self._endpoint_task: Optional[asyncio.Task[None]] = None
        self.dp_rank = dp_rank
        self.component_gauges = component_gauges or LLMBackendMetrics()
        self.num_gpu_block = 1
        if endpoint is not None:
            self.bind_endpoint(endpoint)

    async def _create_endpoint(self, endpoint: Endpoint) -> None:
        """Create the NATS endpoint asynchronously."""
        try:
            await self.inner.create_endpoint(endpoint)
            logging.debug("vLLM metrics publisher endpoint created")
        except Exception:
            logging.exception("Failed to create vLLM metrics publisher endpoint")
            raise

    def bind_endpoint(self, endpoint: Endpoint) -> None:
        if self._endpoint_task is not None:
            raise RuntimeError("vLLM metrics publisher endpoint is already bound")
        if self._endpoint is None:
            # Drop pre-restore samples so init_publish emits into the newly bound
            # publisher instead of being deduplicated against snapshot state.
            self.inner = WorkerMetricsPublisher()
        self._endpoint = endpoint
        self._endpoint_task = asyncio.create_task(self._create_endpoint(endpoint))

    # TODO: Remove this and pass as metadata through shared storage
    def set_num_gpu_block(self, num_blocks: int) -> None:
        self.num_gpu_block = num_blocks

    def record(
        self,
        scheduler_stats: Optional[SchedulerStats],
        iteration_stats: Optional[IterationStats],
        mm_cache_stats: object = None,
        engine_idx: int = 0,
        *args: object,
        **kwargs: object,
    ) -> None:
        if scheduler_stats is None:
            return

        if self.fpm is not None:
            self.fpm.record(self.dp_rank, scheduler_stats)

        active_decode_blocks = int(self.num_gpu_block * scheduler_stats.kv_cache_usage)
        self.inner.publish(self.dp_rank, kv_used_blocks=active_decode_blocks)

        dp_rank_str = str(self.dp_rank)
        self.component_gauges.set_total_blocks(dp_rank_str, self.num_gpu_block)

        # Set GPU cache usage percentage directly from scheduler_stats
        # Note: vLLM's scheduler_stats.kv_cache_usage returns very small values
        # (e.g., 0.0000834 for ~0.08% usage), which Prometheus outputs in scientific
        # notation (8.34e-05). This is the correct value and will be properly parsed.
        self.component_gauges.set_gpu_cache_usage(
            dp_rank_str, scheduler_stats.kv_cache_usage
        )

    def init_publish(self) -> None:
        self.inner.publish(self.dp_rank, kv_used_blocks=0)
        dp_rank_str = str(self.dp_rank)
        self.component_gauges.set_total_blocks(dp_rank_str, self.num_gpu_block)
        self.component_gauges.set_gpu_cache_usage(dp_rank_str, 0.0)

    def log_engine_initialized(self) -> None:
        pass


class NoopStatLogger(StatLoggerBase):
    """Stat logger that drops every record.

    vLLM's ``AsyncLLM`` always invokes a ``StatLoggerBase`` subclass
    during engine init, but for some worker shapes the chat-style
    publish path (KV cache usage, scheduler gauges) is meaningless --
    embedding/pooling workers are the current driver, but the same
    no-op semantics fit any future worker that wants to satisfy vLLM's
    factory contract without registering Prometheus collectors. Reach
    for this class instead of writing a new throwaway subclass each
    time.
    """

    def __init__(
        self,
        vllm_config: Optional[VllmConfig] = None,
        engine_index: int = 0,
    ) -> None:
        # vLLM's ``StatLoggerBase`` declares ``__init__`` as abstract, so
        # subclasses must provide one even when they hold no state.
        # Without this, instantiation raises ``TypeError: Can't
        # instantiate abstract class NoopStatLogger without an
        # implementation for abstract method '__init__'``. The
        # ``(vllm_config, engine_index)`` signature mirrors what vLLM
        # passes to concrete ``StatLoggerBase`` subclasses, so this
        # logger remains a drop-in if vLLM ever wires the factory call
        # to invoke the constructor directly.
        del vllm_config, engine_index

    def record(
        self,
        scheduler_stats: Optional[SchedulerStats],
        iteration_stats: Optional[IterationStats],
        mm_cache_stats: object = None,
        engine_idx: int = 0,
        *args: object,
        **kwargs: object,
    ) -> None:
        return

    def log_engine_initialized(self) -> None:
        pass


class StatLoggerFactory:
    """Factory for creating stat logger publishers. Required by vLLM."""

    def __init__(
        self,
        endpoint: Optional[Endpoint],
        component_gauges: Optional[LLMBackendMetrics] = None,
        embedding_worker: bool = False,
    ) -> None:
        self.endpoint = endpoint
        self.component_gauges = component_gauges
        self.embedding_worker = embedding_worker
        # Set by setup_vllm_engine() when vLLM's stats feed the forward pass
        # metrics.
        self.fpm: Optional["EngineFpm"] = None
        self.created_loggers: dict[int, DynamoStatLoggerPublisher] = {}

    def create_stat_logger(self, dp_rank: int) -> StatLoggerBase:
        # Embedding workers have no KV cache and no scheduler stats worth
        # publishing -- short-circuit before constructing the chat-shaped
        # WorkerMetricsPublisher and skipping the component_gauges check.
        if self.embedding_worker:
            return NoopStatLogger()
        # component_gauges must be set by setup_vllm_engine() before vLLM
        # calls create_stat_logger() during engine initialization.
        assert (
            self.component_gauges is not None
        ), "component_gauges must be set before creating stat loggers"
        logger = DynamoStatLoggerPublisher(
            endpoint=self.endpoint,
            dp_rank=dp_rank,
            component_gauges=self.component_gauges,
            fpm=self.fpm,
        )
        self.created_loggers[dp_rank] = logger

        return logger

    def __call__(self, vllm_config: VllmConfig, dp_rank: int) -> StatLoggerBase:
        return self.create_stat_logger(dp_rank=dp_rank)

    def bind_endpoint(self, endpoint: Endpoint) -> None:
        if self.endpoint is not None:
            raise RuntimeError("vLLM stat logger endpoint is already bound")
        self.endpoint = endpoint
        for logger in self.created_loggers.values():
            logger.bind_endpoint(endpoint)

    # TODO Remove once we publish metadata to shared storage
    def set_num_gpu_blocks_all(self, num_blocks: int) -> None:
        for logger in self.created_loggers.values():
            logger.set_num_gpu_block(num_blocks)

    def init_publish(self) -> None:
        for logger in self.created_loggers.values():
            logger.init_publish()
