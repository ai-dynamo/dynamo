# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Planner-owned engine-level queries over AISimulate forward-pass estimates.

``aisim_core.sdk.RustForwardPassPerfModel`` owns native AISimulate
estimation, online correction, and regression fallback. This module owns the
Dynamo policy above that forward-pass abstraction: queue-drain estimates,
TTFT/ITL derivation, engine-limit checks, and bounded capacity searches.
"""

from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass, field
from enum import Enum
from itertools import pairwise
from random import Random
from typing import Any, Callable, Literal, Optional

import msgspec
from aisim_core.sdk import RustForwardPassPerfModel as AISForwardPassPerfModel

from dynamo._internal.ais import create_perf_model
from dynamo.common.forward_pass_metrics import (
    FPM_VERSION,
    ForwardPassMetrics,
    QueuedRequestMetrics,
    ScheduledRequestMetrics,
)
from dynamo.planner.core.types import PrefillKVAllocation, PrefillKVLayout

MAX_CAPACITY_SEARCH_CANDIDATES = 128
MAX_KV_HIT_RATE_DISCOUNT = 0.95
_MAX_HETEROGENEOUS_STEP_SAMPLES = 128
_U32_MAX = (1 << 32) - 1
_DURATION_EXCLUSIVE_MAX_SECONDS = float(1 << 64)

WorkerType = Literal["prefill", "decode", "aggregated"]


@dataclass(frozen=True)
class EnginePerfLimits:
    """Runtime limits of one attention-DP rank, as workers publish them."""

    max_num_batched_tokens: int
    max_num_seqs: int
    max_kv_tokens: int
    # None preserves mixed pricing for older worker cards with unknown mode.
    prefill_shares_decode_budget: Optional[bool] = True
    prefill_chunk_size: Optional[int] = None
    prefill_page_size: int = 1
    prefill_kv_allocation: Optional[PrefillKVLayout] = field(default=None, kw_only=True)
    prefill_context_limit: Optional[int] = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        for name, value in (
            ("max_num_batched_tokens", self.max_num_batched_tokens),
            ("max_num_seqs", self.max_num_seqs),
            ("max_kv_tokens", self.max_kv_tokens),
            ("prefill_page_size", self.prefill_page_size),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}")
            if value > _U32_MAX:
                raise ValueError(f"{name} exceeds u32::MAX")


class EngineLoadStatus(Enum):
    """A valid load signal without a finite estimated duration."""

    SATURATED = "prefill_budget_saturated"


LoadEstimate = float | EngineLoadStatus | None


class OptimizationTarget(str, Enum):
    """Capacity-search objective."""

    THROUGHPUT = "throughput"
    LATENCY = "latency"


@dataclass(frozen=True)
class EngineCapacityRequest:
    """Request shape and SLA policy for a per-engine capacity search."""

    isl: int
    osl: int
    ttft_sla_s: Optional[float] = None
    itl_sla_s: Optional[float] = None
    e2e_latency_sla_s: Optional[float] = None
    accept_length: float = 1.0
    kv_hit_rate: Optional[float] = None
    optimization_target: OptimizationTarget = OptimizationTarget.THROUGHPUT

    def __post_init__(self) -> None:
        if self.isl < 0 or self.isl > _U32_MAX:
            raise ValueError(f"isl must fit u32, got {self.isl}")
        if self.osl < 0 or self.osl > _U32_MAX:
            raise ValueError(f"osl must fit u32, got {self.osl}")
        for name, value in (
            ("ttft_sla_s", self.ttft_sla_s),
            ("itl_sla_s", self.itl_sla_s),
            ("e2e_latency_sla_s", self.e2e_latency_sla_s),
        ):
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and non-negative, got {value}")


@dataclass(frozen=True)
class EngineCapacity:
    """Sustainable per-engine request rate and modeled latency."""

    rps: float
    ttft_s: Optional[float] = None
    itl_s: Optional[float] = None
    e2e_latency_s: Optional[float] = None
    eligible: bool = True


class _MovingAverage:
    def __init__(self, max_len: int) -> None:
        self._values: deque[float] = deque()
        self._sum = 0.0
        self._max_len = max(1, max_len)
        self._seen_nonzero = False

    def add_after_first_nonzero(self, value: float) -> None:
        if value > 0:
            self._seen_nonzero = True
        if self._seen_nonzero:
            self.add(max(0.0, value))

    def add(self, value: float) -> None:
        self._values.append(value)
        self._sum += value
        while len(self._values) > self._max_len:
            self._sum -= self._values.popleft()

    @property
    def value(self) -> float:
        if not self._values:
            return 0.0
        return self._sum / len(self._values)


@dataclass(frozen=True)
class _PassMixSample:
    """Per-worker pass mix of one load tick."""

    decode_passes: int
    mixed_passes: int
    mixed_requests: float
    mixed_tokens: float

    @classmethod
    def from_iterations(
        cls, iterations: list[list[ForwardPassMetrics]]
    ) -> _PassMixSample:
        by_worker: dict[str, list[ForwardPassMetrics]] = {}
        for metrics_by_rank in iterations:
            for metrics in metrics_by_rank:
                by_worker.setdefault(metrics.worker_id, []).append(metrics)

        decode_passes = mixed_passes = 0
        mixed_requests = mixed_tokens = 0.0
        for ranks in by_worker.values():
            if not any(m.scheduled_requests.num_decode_requests > 0 for m in ranks):
                continue
            decode_passes += 1
            prefill = [
                m.scheduled_requests
                for m in ranks
                if m.scheduled_requests.sum_prefill_tokens > 0
            ]
            if not prefill:
                continue
            mixed_passes += 1
            mixed_requests += sum(r.num_prefill_requests for r in prefill) / len(
                prefill
            )
            mixed_tokens += sum(r.sum_prefill_tokens for r in prefill) / len(prefill)
        return cls(
            decode_passes=decode_passes,
            mixed_passes=mixed_passes,
            mixed_requests=mixed_requests,
            mixed_tokens=mixed_tokens,
        )


# Load ticks of forward-pass samples behind the expected aggregated ITL.
_PASS_MIX_WINDOW_TICKS = 24


class AggPrefillWorkload:
    """Live prefill mix used by the aggregated ITL estimate."""

    def __init__(self, max_observations: int) -> None:
        self._avg_num_prefill = _MovingAverage(max_observations)
        self._avg_prefill_tokens = _MovingAverage(max_observations)

    def observe_iterations(
        self, iterations: list[list[ForwardPassMetrics]], *, attention_dp_size: int
    ) -> None:
        expected_ranks = (
            set(range(attention_dp_size)) if attention_dp_size > 1 else None
        )
        for metrics_by_rank in iterations:
            if len(metrics_by_rank) != attention_dp_size:
                continue
            if (
                expected_ranks is not None
                and {item.dp_rank for item in metrics_by_rank} != expected_ranks
            ):
                continue
            self._observe_iteration(metrics_by_rank)

    def _observe_iteration(self, metrics_by_rank: list[ForwardPassMetrics]) -> None:
        snapshot = max(
            metrics_by_rank,
            key=lambda item: (
                item.scheduled_requests.sum_prefill_tokens
                + item.scheduled_requests.sum_decode_kv_tokens
                + item.scheduled_requests.num_decode_requests
            ),
        )
        scheduled = snapshot.scheduled_requests
        self._avg_num_prefill.add_after_first_nonzero(
            float(scheduled.num_prefill_requests)
        )
        self._avg_prefill_tokens.add_after_first_nonzero(
            float(scheduled.sum_prefill_tokens)
        )

    def typical_prefill_for_mixed_itl(self) -> tuple[int, int]:
        tokens = _ceil_u32(self._avg_prefill_tokens.value, "avg prefill tokens")
        requests = _ceil_u32(self._avg_num_prefill.value, "avg prefill requests")
        return (max(requests, int(tokens > 0)), tokens)


class _AggPassMix:
    def __init__(self) -> None:
        # Expected-ITL inputs, one entry per load tick. They are sampled per
        # worker: the ranks of one attention-DP worker finish a pass
        # together, so their FPMs of one tick describe the same pass.
        self._pass_mix: deque[_PassMixSample] = deque(maxlen=_PASS_MIX_WINDOW_TICKS)

    def observe_load_tick(self, iterations: list[list[ForwardPassMetrics]]) -> None:
        """Sample the pass mix of one load tick: each worker's latest pass.

        Only a load tick is a sample. Bootstrap FPMs and the history that is
        replayed into a rebuilt model tune the fit and are not sampled here.
        """
        if iterations:
            self._pass_mix.append(_PassMixSample.from_iterations(iterations))

    def mixed_pass_share(self) -> Optional[float]:
        """Share of the sampled decode passes that also carried prefill work
        (a share of passes, not of time); ``None`` until a decode pass has
        been sampled in the window."""
        decode_passes = sum(entry.decode_passes for entry in self._pass_mix)
        if decode_passes == 0:
            return None
        return sum(entry.mixed_passes for entry in self._pass_mix) / decode_passes

    def prefill_of_mixed_pass(self) -> Optional[tuple[int, int]]:
        """Mean per-rank ``(requests, tokens)`` of prefill in a mixed pass."""
        mixed_passes = sum(entry.mixed_passes for entry in self._pass_mix)
        if mixed_passes == 0:
            return None
        tokens = _ceil_u32(
            sum(entry.mixed_tokens for entry in self._pass_mix) / mixed_passes,
            "mixed-pass prefill tokens",
        )
        requests = _ceil_u32(
            sum(entry.mixed_requests for entry in self._pass_mix) / mixed_passes,
            "mixed-pass prefill requests",
        )
        return (max(requests, int(tokens > 0)), tokens)


@dataclass(frozen=True)
class _PrefillChunkPlan:
    full_chunks: int
    tail_tokens: int

    @classmethod
    def build(cls, tokens: int, max_chunk: int) -> _PrefillChunkPlan:
        if max_chunk <= 0:
            raise ValueError(f"max_chunk must be positive, got {max_chunk}")
        return cls(full_chunks=tokens // max_chunk, tail_tokens=tokens % max_chunk)

    def chunk_at(self, iteration: int, max_chunk: int) -> int:
        if iteration < self.full_chunks:
            return max_chunk
        if iteration == self.full_chunks:
            return self.tail_tokens
        return 0


@dataclass(frozen=True)
class _StandalonePrefillPlan:
    chunks: _PrefillChunkPlan
    budget: int
    prompt_charge: int
    padding: int
    num_requests: int

    def shape_at(self, step: int) -> tuple[int, int]:
        chunk = self.chunks.chunk_at(step, self.budget)
        if self.prompt_charge:
            return _packed_prefill_step_shape(
                self.prompt_charge, self.padding, step * self.budget, chunk
            )
        return _estimate_prefill_request_count(self.num_requests, chunk), chunk

    @property
    def period(self) -> int:
        if not self.prompt_charge:
            return 1
        return self.prompt_charge // math.gcd(self.prompt_charge, self.budget)


class AISCoreEnginePerfModel:
    """Dynamo engine-query layer backed by the AISimulate SDK shipped in AISimulate."""

    def __init__(
        self,
        *,
        model: Any,
        worker_type: WorkerType,
        limits: EnginePerfLimits,
        attention_dp_size: int,
        max_observations: int,
        prefill_workload: Optional[AggPrefillWorkload] = None,
    ) -> None:
        if worker_type not in ("prefill", "decode", "aggregated"):
            raise ValueError(f"invalid worker_type {worker_type!r}")
        if attention_dp_size <= 0:
            raise ValueError(
                f"attention_dp_size must be positive, got {attention_dp_size}"
            )
        self._model = model
        self._worker_type = worker_type
        self._limits = limits
        self._attention_dp_size = attention_dp_size
        self._prefill_workload = prefill_workload or AggPrefillWorkload(
            max_observations
        )
        self._pass_mix = _AggPassMix()

    @classmethod
    def best_available(
        cls,
        *,
        ais_config: dict[str, Any],
        worker_type: WorkerType,
        limits: EnginePerfLimits,
        max_observations: int,
        attention_dp_size: int,
        prefill_workload: Optional[AggPrefillWorkload] = None,
    ) -> AISCoreEnginePerfModel:
        if ais_config["worker_type"] != worker_type:
            raise ValueError("AIS worker_type must match the Planner deployment role")
        model = create_perf_model(
            ais_config, best_available=AISForwardPassPerfModel.best_available
        )
        return cls(
            model=model,
            worker_type=worker_type,
            limits=limits,
            attention_dp_size=attention_dp_size,
            max_observations=max_observations,
            prefill_workload=prefill_workload,
        )

    def tune_with_fpms(self, iterations: list[list[ForwardPassMetrics]]) -> None:
        for metrics_by_rank in iterations:
            self._validate_metrics_by_rank(metrics_by_rank)
        self._model.tune_with_fpms(
            [
                [_fpm_to_ais_dict(metrics) for metrics in metrics_by_rank]
                for metrics_by_rank in iterations
            ]
        )

    def observe_load_tick(self, iterations: list[list[ForwardPassMetrics]]) -> None:
        """Record the forward passes one load tick read, one per worker."""
        self._pass_mix.observe_load_tick(iterations)

    def diagnostics(self) -> dict[str, Any]:
        diagnostics = self._model.diagnostics()
        if not isinstance(diagnostics, dict):
            raise TypeError(
                "AISimulate diagnostics must be a mapping, "
                f"got {type(diagnostics).__name__}"
            )
        return diagnostics

    def get_queued_prefill_time(
        self, metrics_by_rank: list[ForwardPassMetrics]
    ) -> LoadEstimate:
        """Estimate queue drain or report known prefill budget saturation."""
        if self._worker_type == "decode":
            return None
        self._validate_metrics_by_rank(metrics_by_rank)

        if all(
            metrics.queued_requests.sum_prefill_tokens == 0
            for metrics in metrics_by_rank
        ):
            return 0.0

        shares_budget = self._limits.prefill_shares_decode_budget
        if self._limits.prefill_chunk_size is not None and (
            self._worker_type == "prefill" or shares_budget is False
        ):
            standalone_plans = [
                self._standalone_prefill_plan(row.queued_requests)
                for row in metrics_by_rank
            ]
            if any(plan is None for plan in standalone_plans):
                return EngineLoadStatus.SATURATED
            return self._standalone_prefill_time(
                [plan for plan in standalone_plans if plan is not None], metrics_by_rank
            )

        mixed = self._worker_type == "aggregated" and shares_budget is not False
        chunk_limits = [
            self._mixed_prefill_headroom(metrics.scheduled_requests.num_decode_requests)
            if mixed and shares_budget is True
            else self._prefill_step_budget()
            for metrics in metrics_by_rank
        ]
        if any(
            limit <= 0 and row.queued_requests.sum_prefill_tokens > 0
            for row, limit in zip(metrics_by_rank, chunk_limits, strict=True)
        ):
            return EngineLoadStatus.SATURATED

        plans: list[_PrefillChunkPlan] = []
        for metrics, max_chunk in zip(metrics_by_rank, chunk_limits, strict=True):
            queued_tokens = metrics.queued_requests.sum_prefill_tokens
            if (
                max_chunk < 0
                and metrics.scheduled_requests.num_decode_requests
                > self._limits.max_num_batched_tokens
            ):
                return None
            plans.append(
                _PrefillChunkPlan.build(queued_tokens, max_chunk)
                if max_chunk > 0
                else _PrefillChunkPlan(full_chunks=0, tail_tokens=0)
            )

        breakpoints = {0}
        for plan in plans:
            if plan.full_chunks > 0:
                breakpoints.add(plan.full_chunks)
            if plan.tail_tokens > 0:
                breakpoints.add(plan.full_chunks + 1)

        total_s = 0.0
        for start, end in pairwise(sorted(breakpoints)):
            repeat_count = end - start
            chunk_metrics: list[ForwardPassMetrics] = []
            for snapshot, plan, max_chunk in zip(
                metrics_by_rank, plans, chunk_limits, strict=True
            ):
                chunk = plan.chunk_at(start, max_chunk)
                scheduled = ScheduledRequestMetrics(
                    num_prefill_requests=_estimate_prefill_request_count(
                        snapshot.queued_requests.num_prefill_requests, chunk
                    ),
                    sum_prefill_tokens=chunk,
                    var_prefill_length=(snapshot.queued_requests.var_prefill_length),
                    num_decode_requests=(
                        snapshot.scheduled_requests.num_decode_requests if mixed else 0
                    ),
                    sum_decode_kv_tokens=(
                        snapshot.scheduled_requests.sum_decode_kv_tokens if mixed else 0
                    ),
                    var_decode_kv_tokens=(
                        snapshot.scheduled_requests.var_decode_kv_tokens
                        if mixed
                        else 0.0
                    ),
                )
                chunk_metrics.append(_replace_scheduled(snapshot, scheduled))
            duration_s = self._estimate_forward_pass_seconds(chunk_metrics)
            if duration_s is None:
                return None
            total_s = _checked_duration_add(
                total_s,
                _checked_duration_mul(duration_s, repeat_count, "queued prefill time"),
                "queued prefill time",
            )
        return total_s

    def get_scheduled_decode_itl(
        self,
        metrics_by_rank: list[ForwardPassMetrics],
        *,
        expected: bool = False,
        prefill_share_scale: float = 1.0,
    ) -> Optional[float]:
        """Estimate one scheduled decode iteration in seconds.

        ``expected`` (aggregated only): the mean over the sampled decode
        passes with and without prefill (``_expected_decode_itl``) instead of
        a pass that carries a typical prefill.
        """
        if self._worker_type == "prefill":
            return None
        self._validate_metrics_by_rank(metrics_by_rank)
        if expected and self._worker_type == "aggregated":
            return self._expected_decode_itl(metrics_by_rank, prefill_share_scale)
        return self._decode_pass_seconds(
            metrics_by_rank,
            self._prefill_workload.typical_prefill_for_mixed_itl()
            if self._worker_type == "aggregated"
            else None,
        )

    def _expected_decode_itl(
        self, metrics_by_rank: list[ForwardPassMetrics], prefill_share_scale: float
    ) -> Optional[float]:
        """Expected decode-pass duration, ``1 / ((1 - s) / T_decode_only + s / T_mixed)``.

        ``s`` is ``mixed_pass_share`` scaled by ``prefill_share_scale`` (the
        consolidation factor) and clamped to ``[0, 1]``. Returns the default
        (worst-case) estimate while no decode pass has been sampled in the
        window or the fit has no positive answer for either duration.
        """
        typical = self._prefill_workload.typical_prefill_for_mixed_itl()
        worst_case = self._decode_pass_seconds(metrics_by_rank, typical)
        share = self._pass_mix.mixed_pass_share()
        if share is None:
            return worst_case

        decode_only = self._decode_pass_seconds(metrics_by_rank, None)
        if decode_only is None or decode_only <= 0.0:
            return worst_case

        scale = prefill_share_scale if math.isfinite(prefill_share_scale) else 1.0
        scaled_share = min(1.0, max(0.0, share * max(0.0, scale)))
        if scaled_share == 0.0:
            return decode_only
        mixed = self._decode_pass_seconds(
            metrics_by_rank, self._pass_mix.prefill_of_mixed_pass() or typical
        )
        if mixed is None or mixed <= 0.0:
            return worst_case
        # TODO: the sampled share is a share of passes, not of time, so on
        # average this form is below the mean inter-token latency, less so
        # as passes of one kind come in longer runs. An exact estimate needs
        # the engine to report pass counts by kind.
        return 1.0 / ((1.0 - scaled_share) / decode_only + scaled_share / mixed)

    def _decode_pass_seconds(
        self,
        metrics_by_rank: list[ForwardPassMetrics],
        fallback_prefill: Optional[tuple[int, int]],
    ) -> Optional[float]:
        """Forward-pass estimate for the scheduled decode work of each rank.

        Aggregated ranks without scheduled prefill get ``fallback_prefill``
        ``(requests, tokens)``; ``None`` estimates a pure-decode pass.
        """
        estimates: list[ForwardPassMetrics] = []
        for snapshot in metrics_by_rank:
            source = snapshot.scheduled_requests
            prefill_requests = 0
            prefill_tokens = 0
            prefill_variance = 0.0
            prefill_kv_tokens = 0
            if self._worker_type == "aggregated" and fallback_prefill is not None:
                if source.sum_prefill_tokens > 0 or source.num_prefill_requests > 0:
                    prefill_requests = source.num_prefill_requests
                    prefill_tokens = source.sum_prefill_tokens
                else:
                    prefill_requests, prefill_tokens = fallback_prefill
                prefill_variance = source.var_prefill_length
                prefill_kv_tokens = source.sum_prefill_kv_tokens

            estimates.append(
                _replace_scheduled(
                    snapshot,
                    ScheduledRequestMetrics(
                        num_prefill_requests=prefill_requests,
                        sum_prefill_tokens=prefill_tokens,
                        var_prefill_length=prefill_variance,
                        sum_prefill_kv_tokens=prefill_kv_tokens,
                        num_decode_requests=source.num_decode_requests,
                        sum_decode_kv_tokens=source.sum_decode_kv_tokens,
                        var_decode_kv_tokens=source.var_decode_kv_tokens,
                    ),
                )
            )
        return self._estimate_forward_pass_seconds(estimates)

    def find_engine_capacity_rps(
        self, request: EngineCapacityRequest
    ) -> Optional[EngineCapacity]:
        """Search sustainable per-engine RPS under request/SLA constraints.

        The limits hold for one attention-DP rank. The search sizes the batch
        of one rank and models the engine as ``attention_dp_size`` ranks that
        each carry that batch, so the rate it returns is the whole engine's.
        """
        if request.isl == 0:
            return None
        if self._worker_type == "prefill":
            return self._find_prefill_capacity(request)
        if self._worker_type == "decode":
            return self._find_decode_capacity(request)
        return self._find_aggregated_capacity(request)

    def _find_prefill_capacity(
        self, request: EngineCapacityRequest
    ) -> Optional[EngineCapacity]:
        prefill_isl = _effective_prefill_isl(request)
        max_batch = self._prefill_max_batch(prefill_isl, request.isl)
        if max_batch == 0:
            return None

        best: Optional[EngineCapacity] = None
        for batch_size in _capacity_batch_sizes(max_batch):
            if (
                self._attention_dp_size > 1
                or self._limits.prefill_chunk_size is not None
            ):
                ttft_s = self._standalone_agg_prefill_time(prefill_isl, batch_size)
            else:
                ttft_s = self._prefill_time_for_tokens(
                    _saturating_mul_u32(prefill_isl, batch_size)
                )
            if ttft_s is None:
                if self._attention_dp_size == 1:
                    return None
                continue
            if ttft_s == 0:
                continue
            capacity = EngineCapacity(
                rps=self._attention_dp_size * batch_size / ttft_s,
                ttft_s=ttft_s,
                e2e_latency_s=ttft_s,
                eligible=(
                    _sla_ok(ttft_s, request.ttft_sla_s)
                    and _sla_ok(None, request.itl_sla_s)
                    and _sla_ok(ttft_s, request.e2e_latency_sla_s)
                ),
            )
            best = _select_capacity(best, capacity, request.optimization_target)
        return best

    def _find_decode_capacity(
        self, request: EngineCapacityRequest
    ) -> Optional[EngineCapacity]:
        if request.osl == 0:
            return None
        accept_length = _normalized_accept_length(request.accept_length)
        context_length = _decode_context_length(request)
        max_batch = self._decode_max_batch(context_length)
        if max_batch == 0:
            return None

        best: Optional[EngineCapacity] = None
        for batch_size in _capacity_batch_sizes(max_batch):
            forward_s = self._decode_time_for_batch(batch_size, context_length)
            if forward_s is None:
                return None
            itl_s = forward_s / accept_length
            if itl_s == 0:
                continue
            capacity = EngineCapacity(
                rps=self._attention_dp_size * batch_size / (request.osl * itl_s),
                itl_s=itl_s,
                eligible=(
                    _sla_ok(None, request.ttft_sla_s)
                    and _sla_ok(itl_s, request.itl_sla_s)
                    and _sla_ok(None, request.e2e_latency_sla_s)
                ),
            )
            best = _select_capacity(best, capacity, request.optimization_target)
        return best

    def _find_aggregated_capacity(
        self, request: EngineCapacityRequest
    ) -> Optional[EngineCapacity]:
        if request.osl == 0:
            return None

        shares_budget = self._limits.prefill_shares_decode_budget is not False
        prefill_isl = _effective_prefill_isl(request)
        accept_length = _normalized_accept_length(request.accept_length)
        context_length = _decode_context_length(request)
        hard_cap = self._decode_max_batch(context_length)
        if shares_budget:
            page = (
                self._limits.prefill_page_size
                if self._limits.prefill_shares_decode_budget is True
                else 1
            )
            hard_cap = min(hard_cap, max(0, self._prefill_step_budget() - page))
        if hard_cap == 0:
            return None

        best: Optional[EngineCapacity] = None
        for batch_size in _capacity_batch_sizes(hard_cap):
            if shares_budget:
                if not _prefill_decode_balanced(
                    prefill_isl,
                    request.osl,
                    batch_size,
                    self._mixed_prefill_headroom(batch_size),
                    accept_length,
                ):
                    continue
                decode_kv = _saturating_mul_u32(batch_size, context_length)
                prefill_per_iteration = min(
                    self._prefill_step_budget(),
                    _aggregate_prefill_per_iteration(
                        prefill_isl, request.osl, batch_size, accept_length
                    ),
                )
                forward_s = self._mixed_time(
                    prefill_per_iteration, batch_size, decode_kv
                )
                ttft_s = self._aggregated_ttft(
                    min(_U32_MAX, prefill_per_iteration + prefill_isl),
                    batch_size,
                    decode_kv,
                )
            else:
                # One prefill sequence per request, then its remaining decode steps.
                forward_s = (
                    self._decode_time_for_batch(batch_size, context_length)
                    if request.osl > 1
                    else 0.0
                )
                ttft_s = self._standalone_agg_prefill_time(prefill_isl, batch_size)
            if forward_s is None or ttft_s is None:
                return None
            itl_s = forward_s / accept_length
            decode_tail_s = _checked_duration_mul(
                itl_s, request.osl - 1, "aggregate E2E latency"
            )
            e2e_s = _checked_duration_add(
                ttft_s, decode_tail_s, "aggregate E2E latency"
            )
            batch_s = request.osl * itl_s if shares_budget else e2e_s
            if batch_s == 0:
                continue
            capacity = EngineCapacity(
                rps=self._attention_dp_size * batch_size / batch_s,
                ttft_s=ttft_s,
                itl_s=itl_s,
                e2e_latency_s=e2e_s,
                eligible=(
                    _sla_ok(ttft_s, request.ttft_sla_s)
                    and _sla_ok(itl_s, request.itl_sla_s)
                    and _sla_ok(e2e_s, request.e2e_latency_sla_s)
                ),
            )
            best = _select_capacity(best, capacity, request.optimization_target)
        return best

    def _prefill_time_for_tokens(self, tokens: int) -> Optional[float]:
        return self._prefill_chunk_time(
            tokens,
            lambda chunk: self._estimate_forward_pass_seconds(
                _synthetic_prefill_by_rank(chunk, self._attention_dp_size)
            ),
        )

    def _decode_time_for_batch(
        self, batch_size: int, context_length: int
    ) -> Optional[float]:
        return self._estimate_forward_pass_seconds(
            _synthetic_decode_by_rank(
                batch_size,
                _saturating_mul_u32(batch_size, context_length),
                self._attention_dp_size,
            )
        )

    def _mixed_time(
        self, prefill_tokens: int, decode_requests: int, decode_kv: int
    ) -> Optional[float]:
        return self._estimate_forward_pass_seconds(
            _synthetic_mixed_by_rank(
                prefill_tokens,
                decode_requests,
                decode_kv,
                self._attention_dp_size,
            )
        )

    def _aggregated_ttft(
        self,
        queued_prefill_tokens: int,
        current_decode_requests: int,
        current_decode_kv: int,
    ) -> Optional[float]:
        if self._limits.prefill_shares_decode_budget is False:
            return self._standalone_agg_prefill_time(queued_prefill_tokens)

        if self._limits.prefill_shares_decode_budget is None:
            return self._prefill_chunk_time(
                queued_prefill_tokens,
                lambda chunk: self._mixed_time(
                    chunk, current_decode_requests, current_decode_kv
                ),
            )

        max_chunk = self._mixed_prefill_headroom(current_decode_requests)
        return self._prefill_chunk_time(
            queued_prefill_tokens,
            lambda chunk: self._mixed_time(
                chunk, current_decode_requests, current_decode_kv
            ),
            max_chunk=max_chunk,
        )

    def _prefill_step_budget(self) -> int:
        budget = self._limits.max_num_batched_tokens
        chunk_size = self._limits.prefill_chunk_size
        return min(budget, chunk_size) if chunk_size else budget

    def _mixed_prefill_headroom(self, decode_requests: int) -> int:
        headroom = self._prefill_step_budget() - decode_requests
        if self._limits.prefill_shares_decode_budget is True:
            headroom -= headroom % self._limits.prefill_page_size
        return headroom

    def _standalone_agg_prefill_time(
        self, prompt_tokens: int, batch_size: int = 1
    ) -> Optional[float]:
        if prompt_tokens == 0:
            return 0.0
        queued = QueuedRequestMetrics(
            num_prefill_requests=batch_size,
            sum_prefill_tokens=batch_size * prompt_tokens,
        )
        plan = self._standalone_prefill_plan(queued)
        if plan is None:
            return None
        return self._standalone_prefill_time(
            [plan] * self._attention_dp_size,
            [_empty_fpm(rank) for rank in range(self._attention_dp_size)],
        )

    def _standalone_prefill_plan(
        self, queued: QueuedRequestMetrics
    ) -> Optional[_StandalonePrefillPlan]:
        budget = self._prefill_step_budget()
        page_size = self._limits.prefill_page_size
        prompt_tokens = _uniform_queued_prompt_size(queued)
        charged_prompt = -(-prompt_tokens // page_size) * page_size
        if self._limits.prefill_chunk_size == 0:
            if charged_prompt:
                # An oversized first prompt is allowed. Subsequent prompts
                # must fit strictly below the remaining input budget.
                budget = max(1, (budget - 1) // charged_prompt) * charged_prompt
        else:
            budget -= budget % page_size
            if budget == 0:
                return None

        charged_tokens = (
            queued.num_prefill_requests * charged_prompt
            if charged_prompt
            else queued.sum_prefill_tokens
        )
        return _StandalonePrefillPlan(
            chunks=_PrefillChunkPlan.build(charged_tokens, budget),
            budget=budget,
            prompt_charge=charged_prompt,
            padding=charged_prompt - prompt_tokens,
            num_requests=queued.num_prefill_requests,
        )

    def _standalone_prefill_time(
        self,
        plans: list[_StandalonePrefillPlan],
        metrics_by_rank: list[ForwardPassMetrics],
    ) -> Optional[float]:
        boundaries = {0}
        for plan in plans:
            boundaries.add(plan.chunks.full_chunks)
            if plan.chunks.tail_tokens:
                boundaries.add(plan.chunks.full_chunks + 1)
        total = 0.0
        for start, end in pairwise(sorted(boundaries)):
            shapes = _standalone_prefill_step_shapes(plans, start, end)
            for rank_shapes, frequency in shapes:
                if frequency == 0:
                    continue
                seconds = self._estimate_forward_pass_seconds(
                    [
                        _replace_scheduled(
                            snapshot,
                            ScheduledRequestMetrics(
                                num_prefill_requests=requests,
                                sum_prefill_tokens=tokens,
                                var_prefill_length=(
                                    snapshot.queued_requests.var_prefill_length
                                    if tokens
                                    else 0.0
                                ),
                            ),
                        )
                        for snapshot, (requests, tokens) in zip(
                            metrics_by_rank, rank_shapes, strict=True
                        )
                    ]
                )
                if seconds is None:
                    return None
                total = _checked_duration_add(
                    total,
                    _checked_duration_mul(
                        seconds, frequency, "standalone prefill steps"
                    ),
                    "standalone prefill time",
                )
        return total

    def _prefill_chunk_time(
        self,
        tokens: int,
        estimate_chunk: Callable[[int], Optional[float]],
        *,
        max_chunk: Optional[int] = None,
    ) -> Optional[float]:
        if tokens == 0:
            return 0.0
        if max_chunk is None:
            max_chunk = self._prefill_step_budget()
        if max_chunk <= 0:
            return None
        plan = _PrefillChunkPlan.build(tokens, max_chunk)
        total_s = 0.0
        if plan.full_chunks > 0:
            duration_s = estimate_chunk(max_chunk)
            if duration_s is None:
                return None
            total_s = _checked_duration_add(
                total_s,
                _checked_duration_mul(
                    duration_s, plan.full_chunks, "prefill chunk time"
                ),
                "prefill chunk time",
            )
        if plan.tail_tokens > 0:
            duration_s = estimate_chunk(plan.tail_tokens)
            if duration_s is None:
                return None
            total_s = _checked_duration_add(total_s, duration_s, "prefill chunk time")
        return total_s

    def _prefill_max_batch(self, fresh_isl: int, context_length: int) -> int:
        context_limit = self._limits.prefill_context_limit
        if context_limit is not None and context_length > context_limit:
            return 0

        step_budget = self._prefill_step_budget()
        page_size = self._limits.prefill_page_size
        admission_cost = -(-fresh_isl // page_size) * page_size
        if self._limits.prefill_chunk_size == 0:
            step_budget -= 1
        slots = min(max(1, step_budget // admission_cost), self._limits.max_num_seqs)
        allocation = self._limits.prefill_kv_allocation
        if self._attention_dp_size == 1 or allocation is None:
            return slots
        if not isinstance(allocation, PrefillKVAllocation):
            # A hybrid pool or an older worker card lacks verified per-request
            # geometry. Do not expand the batch based on guessed full retention.
            return min(slots, 1)

        tokens = context_length + allocation.lookahead_tokens
        if context_limit is not None:
            tokens = min(tokens, context_limit)
        block_size = allocation.block_size
        blocks_per_prompt = -(-tokens // block_size)
        if allocation.max_admission_blocks is not None:
            blocks_per_prompt = min(blocks_per_prompt, allocation.max_admission_blocks)
        pool_blocks = self._limits.max_kv_tokens // block_size
        usable_blocks = pool_blocks - allocation.reserved_blocks
        if blocks_per_prompt > usable_blocks:
            return 0

        # The first admission into an empty step can use the watermark reserve.
        after_watermark = usable_blocks - int(pool_blocks * allocation.watermark)
        return min(slots, max(1, after_watermark // blocks_per_prompt))

    def _decode_max_batch(self, context_length: int) -> int:
        if context_length == 0:
            return 0
        return min(
            self._limits.max_num_seqs,
            self._limits.max_kv_tokens // context_length,
        )

    def _validate_metrics_by_rank(
        self, metrics_by_rank: list[ForwardPassMetrics]
    ) -> None:
        if not metrics_by_rank:
            raise ValueError("at least one attention-DP rank metric is required")
        if len(metrics_by_rank) != self._attention_dp_size:
            raise ValueError(
                f"expected {self._attention_dp_size} attention-DP rank metrics, "
                f"got {len(metrics_by_rank)}"
            )
        seen: set[int] = set()
        for metrics in metrics_by_rank:
            if metrics.version not in (0, FPM_VERSION):
                raise ValueError(
                    f"unsupported FPM version {metrics.version}; expected {FPM_VERSION}"
                )
            if self._attention_dp_size > 1:
                if not 0 <= metrics.dp_rank < self._attention_dp_size:
                    raise ValueError(
                        f"dp_rank {metrics.dp_rank} out of range for "
                        f"attention_dp_size {self._attention_dp_size}"
                    )
                if metrics.dp_rank in seen:
                    raise ValueError(f"duplicate dp_rank {metrics.dp_rank}")
                seen.add(metrics.dp_rank)

    def _estimate_forward_pass_seconds(
        self, metrics_by_rank: list[ForwardPassMetrics]
    ) -> Optional[float]:
        estimate_ms = self._model.estimate_forward_pass_time_ms(
            [_fpm_to_ais_dict(metrics) for metrics in metrics_by_rank]
        )
        if estimate_ms is None:
            return None
        if not math.isfinite(estimate_ms):
            raise ValueError(
                f"AISimulate forward-pass estimate must be finite, got {estimate_ms}"
            )
        return _checked_duration_seconds(
            max(0.0, estimate_ms) / 1000.0,
            "AISimulate forward-pass estimate",
        )


def _fpm_to_ais_dict(metrics: ForwardPassMetrics) -> dict[str, Any]:
    payload = msgspec.to_builtins(metrics)
    if not isinstance(payload, dict):
        raise TypeError(
            f"ForwardPassMetrics must serialize to a mapping, got {type(payload).__name__}"
        )
    if metrics.version == 0:
        payload["version"] = FPM_VERSION
    return payload


def _replace_scheduled(
    source: ForwardPassMetrics, scheduled: ScheduledRequestMetrics
) -> ForwardPassMetrics:
    return ForwardPassMetrics(
        version=FPM_VERSION if source.version == 0 else source.version,
        worker_id=source.worker_id,
        dp_rank=source.dp_rank,
        counter_id=source.counter_id,
        wall_time=source.wall_time,
        scheduled_requests=scheduled,
        queued_requests=QueuedRequestMetrics(),
    )


def _empty_fpm(dp_rank: int) -> ForwardPassMetrics:
    return ForwardPassMetrics(dp_rank=dp_rank)


def _same_on_every_rank(
    scheduled: ScheduledRequestMetrics, ranks: int
) -> list[ForwardPassMetrics]:
    return [
        _replace_scheduled(_empty_fpm(dp_rank), scheduled)
        for dp_rank in range(max(1, ranks))
    ]


def _synthetic_prefill_by_rank(tokens: int, ranks: int) -> list[ForwardPassMetrics]:
    """A pass in which every rank prefills ``tokens``."""
    return _same_on_every_rank(
        ScheduledRequestMetrics(
            num_prefill_requests=int(tokens > 0),
            sum_prefill_tokens=tokens,
        ),
        ranks,
    )


def _synthetic_decode_by_rank(
    num_requests: int, kv_tokens: int, ranks: int
) -> list[ForwardPassMetrics]:
    """A pass in which every rank decodes ``num_requests`` over ``kv_tokens``."""
    return _same_on_every_rank(
        ScheduledRequestMetrics(
            num_decode_requests=num_requests,
            sum_decode_kv_tokens=kv_tokens,
        ),
        ranks,
    )


def _synthetic_mixed_by_rank(
    prefill_tokens: int,
    decode_requests: int,
    decode_kv_tokens: int,
    ranks: int,
) -> list[ForwardPassMetrics]:
    """A pass in which every rank carries the given prefill and decode work."""
    return _same_on_every_rank(
        ScheduledRequestMetrics(
            num_prefill_requests=int(prefill_tokens > 0),
            sum_prefill_tokens=prefill_tokens,
            num_decode_requests=decode_requests,
            sum_decode_kv_tokens=decode_kv_tokens,
        ),
        ranks,
    )


def _uniform_queued_prompt_size(queued: QueuedRequestMetrics) -> int:
    """Recover a rank's prompt length when its waiting requests have one size."""
    if queued.num_prefill_requests == 0 or queued.var_prefill_length != 0:
        return 0
    tokens, remainder = divmod(queued.sum_prefill_tokens, queued.num_prefill_requests)
    return tokens if remainder == 0 else 0


def _standalone_prefill_step_shapes(
    plans: list[_StandalonePrefillPlan], start: int, end: int
) -> list[tuple[tuple[tuple[int, int], ...], int]]:
    steps = end - start
    if steps == 1:
        return [(tuple(plan.shape_at(start) for plan in plans), 1)]

    # Only full chunks can span multiple steps between rank boundaries.
    active = [plan for plan in plans if plan.chunks.full_chunks > start]
    common = active[0]
    if common.prompt_charge and all(
        (plan.prompt_charge, plan.padding, plan.budget)
        == (common.prompt_charge, common.padding, common.budget)
        for plan in active
    ):
        return [
            (
                tuple(
                    (requests, tokens) if plan.chunks.full_chunks > start else (0, 0)
                    for plan in plans
                ),
                count,
            )
            for requests, tokens, count in _full_prefill_step_shapes(
                common.prompt_charge, common.padding, common.budget, start, end
            )
        ]

    period = 1
    for plan in active:
        period = math.lcm(period, plan.period)
        if min(steps, period) > _MAX_HETEROGENEOUS_STEP_SAMPLES:
            break

    frequencies: Counter[tuple[tuple[int, int], ...]] = Counter()
    if min(steps, period) <= _MAX_HETEROGENEOUS_STEP_SAMPLES:
        for step in range(start, min(end, start + period)):
            shape = tuple(plan.shape_at(step) for plan in plans)
            frequencies[shape] += 1 + (end - step - 1) // period
    else:
        # Preserve span length and rank boundaries. Vary the phase within
        # each stratum so a regular sampling stride cannot lock onto one
        # phase of the joint schedule.
        sampler = Random(start)
        for i in range(_MAX_HETEROGENEOUS_STEP_SAMPLES):
            lo = start + steps * i // _MAX_HETEROGENEOUS_STEP_SAMPLES
            hi = start + steps * (i + 1) // _MAX_HETEROGENEOUS_STEP_SAMPLES
            step = sampler.randrange(lo, hi)
            shape = tuple(plan.shape_at(step) for plan in plans)
            frequencies[shape] += hi - lo
    return list(frequencies.items())


def _packed_prefill_step_shape(
    charged_prompt: int, padding: int, offset: int, chunk: int
) -> tuple[int, int]:
    if chunk == 0:
        return 0, 0
    first_prompt = offset // charged_prompt
    last_prompt = (offset + chunk - 1) // charged_prompt
    completed = (offset + chunk) // charged_prompt - first_prompt
    return last_prompt - first_prompt + 1, chunk - completed * padding


def _full_prefill_step_shapes(
    charged_prompt: int, padding: int, budget: int, start: int, end: int
) -> list[tuple[int, int, int]]:
    """Count the (requests, computed tokens, occurrences) of full steps."""
    completed, remainder = divmod(budget, charged_prompt)
    if remainder == 0:
        return [(completed, budget - completed * padding, end - start)]

    # A step completes either q or q+1 prompts. An aligned end touches
    # exactly the prompts it completes. Other steps also touch the next one.
    dense = end * remainder // charged_prompt - start * remainder // charged_prompt
    period = charged_prompt // math.gcd(charged_prompt, budget)
    aligned = end // period - start // period
    dense_tokens = budget - (completed + 1) * padding
    return [
        (completed + 1, budget - completed * padding, end - start - dense),
        (completed + 1, dense_tokens, aligned),
        (completed + 2, dense_tokens, dense - aligned),
    ]


def _saturating_mul_u32(lhs: int, rhs: int) -> int:
    return min(_U32_MAX, lhs * rhs)


def _checked_duration_seconds(value: float, context: str) -> float:
    if not math.isfinite(value) or value >= _DURATION_EXCLUSIVE_MAX_SECONDS:
        raise ValueError(f"{context} overflow")
    return max(0.0, value)


def _checked_duration_add(lhs: float, rhs: float, context: str) -> float:
    return _checked_duration_seconds(lhs + rhs, context)


def _checked_duration_mul(value: float, factor: int, context: str) -> float:
    return _checked_duration_seconds(value * factor, context)


def _estimate_prefill_request_count(num_requests: int, chunk_tokens: int) -> int:
    if chunk_tokens == 0:
        return 0
    return max(1, num_requests)


def _decode_context_length(request: EngineCapacityRequest) -> int:
    return max(1, min(_U32_MAX, request.isl + request.osl // 2))


def _effective_prefill_isl(request: EngineCapacityRequest) -> int:
    scale = 1.0 - _clamp_kv_hit_rate(request.kv_hit_rate)
    return max(
        1,
        _ceil_u32(
            request.isl * scale,
            "effective prefill ISL after kv_hit_rate discount",
        ),
    )


def _normalized_accept_length(value: float) -> float:
    if math.isfinite(value) and value > 1.0:
        return value
    return 1.0


def _clamp_kv_hit_rate(value: Optional[float]) -> float:
    if value is None or not math.isfinite(value):
        return 0.0
    return min(MAX_KV_HIT_RATE_DISCOUNT, max(0.0, value))


def _prefill_decode_balanced(
    isl: int,
    osl: int,
    batch_size: int,
    prefill_budget: int,
    accept_length: float,
) -> bool:
    if prefill_budget == 0:
        return False
    return (
        _aggregate_prefill_per_iteration(isl, osl, batch_size, accept_length)
        <= prefill_budget
    )


def _aggregate_prefill_per_iteration(
    isl: int, osl: int, batch_size: int, accept_length: float
) -> int:
    return _ceil_u32(
        batch_size * _normalized_accept_length(accept_length) * isl / max(1, osl),
        "aggregate prefill per iteration",
    )


def _capacity_batch_sizes(max_batch: int) -> list[int]:
    if max_batch <= 0:
        return []
    if max_batch <= MAX_CAPACITY_SEARCH_CANDIDATES:
        return list(range(1, max_batch + 1))
    span = max_batch - 1
    denominator = MAX_CAPACITY_SEARCH_CANDIDATES - 1
    return [
        1 + index * span // denominator
        for index in range(MAX_CAPACITY_SEARCH_CANDIDATES)
    ]


def _sla_ok(value_s: Optional[float], sla_s: Optional[float]) -> bool:
    if sla_s is None:
        return True
    return value_s is not None and value_s <= sla_s


def _select_capacity(
    current: Optional[EngineCapacity],
    candidate: EngineCapacity,
    target: OptimizationTarget,
) -> EngineCapacity:
    if current is None:
        return candidate
    if not current.eligible and candidate.eligible:
        return candidate
    if current.eligible and not candidate.eligible:
        return current
    if target == OptimizationTarget.THROUGHPUT:
        return candidate if candidate.rps > current.rps else current

    current_latency = _capacity_latency(current)
    candidate_latency = _capacity_latency(candidate)
    return candidate if candidate_latency < current_latency else current


def _capacity_latency(capacity: EngineCapacity) -> float:
    for value in (
        capacity.e2e_latency_s,
        capacity.ttft_s,
        capacity.itl_s,
    ):
        if value is not None:
            return value
    return math.inf


def _ceil_u32(value: float, name: str) -> int:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if value <= 0:
        return 0
    rounded = math.ceil(value)
    if rounded > _U32_MAX:
        raise ValueError(f"{name} exceeds u32::MAX")
    return rounded
