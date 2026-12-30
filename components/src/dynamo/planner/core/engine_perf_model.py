# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Engine performance model interface consumed by the planner core.

SLA scaling asks one model per worker role how long a queue takes to prefill,
what ITL a batch gives, and how many requests per second one engine sustains.
The core only knows this interface. The host of the planner passes a factory;
Dynamo's is ``core/perf_model/ais_adapter.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Optional, Protocol

if TYPE_CHECKING:
    from dynamo.common.forward_pass_metrics import ForwardPassMetrics
    from dynamo.planner.config.planner_config import PlannerConfig
    from dynamo.planner.core.types import EngineCapabilities

WorkerType = Literal["prefill", "decode", "aggregated"]


@dataclass(frozen=True)
class PlannerEngineCapacity:
    """Normalized capacity result consumed by planner throughput scaling."""

    rps: float
    ttft_ms: Optional[float] = None
    itl_ms: Optional[float] = None
    e2e_latency_ms: Optional[float] = None
    eligible: bool = True


class EnginePerfModel(Protocol):
    """Performance model of one engine role.

    Every estimate returns ``None`` when the model cannot answer, and the core
    then skips that decision. A model must not raise for a failed query.
    """

    @property
    def avg_isl(self) -> float:
        """Mean input length of the live prefills, in tokens."""

    @property
    def has_live_prefill(self) -> bool:
        """Whether a live prefill has been observed."""

    @property
    def num_observations(self) -> int:
        """Observations the model retains."""

    @property
    def min_observations(self) -> int:
        """Observations the model needs before ``has_sufficient_data``."""

    def has_sufficient_data(self) -> bool:
        """Whether the model can answer estimates now."""

    def has_valid_engine_limits(self) -> bool:
        """Whether the worker metadata permits a model, independent of warmup."""

    def update_capabilities(self, capabilities: Optional[EngineCapabilities]) -> None:
        """Take new worker metadata, keeping the observed history."""

    def add_observations(
        self, fpm_stats: dict[tuple[str, int], ForwardPassMetrics]
    ) -> None:
        """Learn from live metrics, keyed by worker id and DP rank."""

    def load_benchmark_fpms(self, fpms: list[ForwardPassMetrics]) -> None:
        """Learn from pre-deployment samples, which do not describe live load."""

    def query_groups(
        self, fpm_stats: dict[tuple[str, int], ForwardPassMetrics]
    ) -> list[tuple[str, list[ForwardPassMetrics]]]:
        """Split live metrics into the labelled groups one estimate takes."""

    def estimate_queued_prefill_time(
        self,
        metrics_by_rank: list[ForwardPassMetrics],
        *,
        max_num_batched_tokens: int,
        kv_hit_rate: Optional[float] = None,
        queue_scale: float = 1.0,
        decode_scale: float = 1.0,
        include_queued_decode: bool = False,
    ) -> Optional[float]:
        """TTFT of the next request behind the queued prefills, in seconds.

        ``queue_scale`` and ``decode_scale`` scale the queued prefills and the
        decode load, to ask about another replica count; ``queue_scale=0``
        leaves the prefill time of the request itself.
        ``include_queued_decode`` adds the queued decodes to the decode load.
        """

    def estimate_idle_prefill_time(
        self, isl: float, *, kv_hit_rate: Optional[float] = None
    ) -> Optional[float]:
        """Prefill time of one request on an idle engine, in seconds."""

    def estimate_scheduled_decode_itl(
        self,
        metrics_by_rank: list[ForwardPassMetrics],
        *,
        decode_scale: float = 1.0,
        include_queued_decode: bool = True,
        include_queued_prefill_as_kv: bool = False,
        expected: bool = False,
    ) -> Optional[float]:
        """ITL of the scheduled decodes plus the next request, in seconds.

        ``decode_scale`` scales the decode load, to ask about another replica
        count. The include flags add queued work to that load. ``expected``
        asks for the mean decode pass of an aggregated engine instead of a pass
        that carries a typical prefill.
        """

    def find_engine_capacity_rps(
        self,
        *,
        isl: float,
        osl: float,
        ttft_sla_ms: Optional[float] = None,
        itl_sla_ms: Optional[float] = None,
        kv_hit_rate: Optional[float] = None,
        accept_length: float = 1.0,
    ) -> Optional[PlannerEngineCapacity]:
        """Request rate one engine sustains for a request shape."""


class EnginePerfModelFactory(Protocol):
    """Builds the model of one role when the planner state is created."""

    def __call__(
        self,
        *,
        worker_type: WorkerType,
        config: PlannerConfig,
        capabilities: Optional[EngineCapabilities],
    ) -> EnginePerfModel:
        ...
