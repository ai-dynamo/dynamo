# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Builtin PROPOSE plugins that run a whole scaling policy: MPC and agent scaling.

``mpc_scaling`` and ``agent_scaling`` each replace the load and throughput
loops with one policy that decides both pools together. The policy speaks the
planner's tick types; the plugin here builds it from the planner config and
the workers' capabilities, hands it each tick's observations, and returns its
fleet as SET targets. Minimum endpoints, the GPU budget and every later stage
of the pipeline apply to those targets as to any other proposal.

Both policies learn from the outcomes of completed requests, as
completion-feedback samples (``core/outcome_feedback.py``). With
``feedback: frontend`` the samples are built from the frontend's Prometheus
series (``core/frontend_feedback.py``), which a live planner reads and replay
emulates. With ``feedback: telemetry`` replay delivers its own per-request
samples through ``on_completion_feedback``. A planner that has received no
sample decides nothing and says so. A decision that fails rejects the tick:
the fleet is held and the tick records why.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Literal, Mapping, Optional

from dynamo.common.forward_pass_metrics import ForwardPassMetrics
from dynamo.common.forward_pass_metrics import decode as decode_fpm
from dynamo.planner.config.planner_config import (
    AISPerfModelSpec,
    PlannerConfig,
    ais_perf_model_role_config,
)
from dynamo.planner.core.agent_scaling import AgentAutoscaler, feasible_fleets
from dynamo.planner.core.frontend_feedback import FrontendFeedback
from dynamo.planner.core.live_signals import LiveSignals
from dynamo.planner.core.mpc_scaling import AISCapacityModel, MPCAutoscaler
from dynamo.planner.core.outcome_feedback import COMPLETION_FEEDBACK_INTERVAL_S
from dynamo.planner.core.types import (
    EngineCapabilities,
    FpmObservations,
    ScheduledTick,
    TickInput,
    WorkerCapabilities,
    WorkerCounts,
)
from dynamo.planner.plugins.builtins.local_planner import (
    _decision_targets,
    _traffic_observation,
)
from dynamo.planner.plugins.clock import Clock
from dynamo.planner.plugins.types import (
    AcceptResult,
    OverrideResult,
    ProposeStageRequest,
    ProposeStageResponse,
    RejectResult,
)

log = logging.getLogger(__name__)


def _gpus_per_worker(capabilities: Optional[EngineCapabilities], pool: str) -> int:
    gpus = capabilities.resolved_gpu_cost_per_replica if capabilities else None
    if not gpus or gpus < 1:
        raise ValueError(
            f"the GPUs of one {pool} worker are not known; the scaling policy "
            "needs the workers' capabilities"
        )
    return gpus


def _role_perf_config(
    config: PlannerConfig, role: Literal["prefill", "decode", "aggregated"]
) -> dict[str, Any]:
    """The AISimulate perf model config of one worker type of the deployment."""
    spec = config.ais_perf_model
    if spec is None:
        raise ValueError("mpc_scaling needs ais_perf_model")
    if isinstance(spec, AISPerfModelSpec):
        if role not in spec.roles:
            raise ValueError(f"mpc_scaling needs ais_perf_model.roles.{role}")
        return dict(spec.roles[role])
    from dynamo.common.ais_perf_model import engine_perf_config

    return ais_perf_model_role_config(role, engine_perf_config(spec, role))


class _PolicyEnginePropose:
    """PROPOSE plugin over a policy that takes ``TickInput`` and returns targets."""

    plugin_id = ""
    reason = ""
    setting = ""

    def __init__(
        self,
        config: PlannerConfig,
        capabilities: Optional[WorkerCapabilities],
        clock: Clock,
    ) -> None:
        self._config = config
        self._capabilities = capabilities
        self._clock = clock
        self._engine: Any = None
        self._feedback_seen = False
        self._warned = False
        # The frontend's series and what turns them into feedback samples.
        self._series: Optional[LiveSignals] = None
        self._frontend_feedback: Optional[FrontendFeedback] = None
        # The frame last decoded for each rank, with its payload: a rank that
        # has not reported again keeps the same object, which is how the
        # policies tell a frame they have counted from a new one.
        self._frames: dict[tuple[str, str], tuple[bytes, ForwardPassMetrics]] = {}

    def update_capabilities(self, capabilities: WorkerCapabilities) -> None:
        """Take late-discovered capabilities; a built policy keeps its own."""
        self._capabilities = capabilities

    def _build(self) -> Any:
        raise NotImplementedError

    def _policy(self) -> Any:
        # Built on first use: the workers' capabilities can arrive after the
        # planner's engine is constructed.
        if self._engine is None:
            self._engine = self._build()
        return self._engine

    def _limits(self) -> dict[str, int]:
        """Replica bounds and GPU costs of the deployment's pools."""
        config, caps = self._config, self._capabilities
        disagg = config.mode == "disagg"
        decode_gpus = _gpus_per_worker(caps.decode if caps else None, "decode")
        prefill_gpus = (
            _gpus_per_worker(caps.prefill if caps else None, "prefill") if disagg else 0
        )
        return {
            "decode_gpus": decode_gpus,
            "prefill_gpus": prefill_gpus,
            # Neither policy plans a pool without workers.
            "min_decode": max(1, config.effective_decode_min_endpoint),
            "min_prefill": max(1, config.effective_prefill_min_endpoint),
        }

    @property
    def reads_telemetry(self) -> bool:
        """Whether the policy takes its feedback from replay telemetry."""
        return getattr(self._config, self.setting).feedback == "telemetry"

    def attach_frontend_series(self, series: Optional[LiveSignals]) -> None:
        """Take the frontend series the host feeds; None detaches them."""
        self._series = series

    def _read_frontend_series(self, tick_input: TickInput) -> None:
        """Hand the policy the scrapes that became readable since the last tick."""
        if self._series is None:
            return
        if self._frontend_feedback is None:
            limits = self._limits()
            self._frontend_feedback = FrontendFeedback(
                ttft_ms=self._config.ttft_ms,
                itl_ms=self._config.itl_ms,
                prefill_gpus=limits["prefill_gpus"],
                decode_gpus=limits["decode_gpus"],
            )
        self._frontend_feedback.observe_fleet(
            tick_input.now_s, tick_input.worker_counts
        )
        for sample in self._frontend_feedback.samples(self._series, tick_input.now_s):
            self.on_completion_feedback(sample)

    @property
    def completion_feedback_interval_s(self) -> float:
        """The telemetry sampling interval the policy was derived at."""
        return COMPLETION_FEEDBACK_INTERVAL_S

    def on_completion_feedback(self, sample: Mapping[str, Any]) -> None:
        """Take one telemetry sample that carries ``completion_feedback``."""
        if sample.get("kind") == "periodic":
            sampled_s = (sample["sampled_at_ms"] - sample["interval_start_ms"]) / 1000.0
            if abs(sampled_s - COMPLETION_FEEDBACK_INTERVAL_S) > 1e-3:
                raise ValueError(
                    f"{self.plugin_id} reads completion feedback sampled every "
                    f"{COMPLETION_FEEDBACK_INTERVAL_S:g} s; this telemetry is "
                    f"sampled every {sampled_s:g} s"
                )
        self._feedback_seen = True
        self._policy().on_telemetry(sample)

    def _decode_frames(
        self, pool: str, raw: Mapping[str, bytes]
    ) -> Optional[dict[tuple[str, int], ForwardPassMetrics]]:
        frames: dict[tuple[str, int], ForwardPassMetrics] = {}
        for key, payload in raw.items():
            worker_id, sep, dp_rank = key.rpartition("/")
            if not sep or not dp_rank.isdigit():
                log.warning("Skipping FPM payload with invalid key %r", key)
                continue
            cached = self._frames.get((pool, key))
            if cached is not None and cached[0] == payload:
                frame: Optional[ForwardPassMetrics] = cached[1]
            else:
                frame = decode_fpm(payload)
            if frame is not None:
                self._frames[(pool, key)] = (payload, frame)
                frames[(worker_id, int(dp_rank))] = frame
        for stale in [k for k in self._frames if k[0] == pool and k[1] not in raw]:
            del self._frames[stale]
        return frames or None

    def _tick_input(self, req: ProposeStageRequest, now_s: float) -> TickInput:
        ctx = req.context
        obs = ctx.observations if ctx is not None else None
        workers = obs.workers if obs is not None else None
        fpm = obs.fpm if obs is not None else None
        return TickInput(
            now_s=now_s,
            traffic=(
                _traffic_observation(obs.traffic)
                if obs is not None and obs.traffic is not None
                else None
            ),
            worker_counts=(
                WorkerCounts(
                    ready_num_prefill=workers.ready_prefill,
                    ready_num_decode=workers.ready_decode,
                    expected_num_prefill=workers.expected_prefill,
                    expected_num_decode=workers.expected_decode,
                    prefill_scaling_in_progress=bool(
                        workers.prefill_scaling_in_progress
                    ),
                    decode_scaling_in_progress=bool(workers.decode_scaling_in_progress),
                )
                if workers is not None
                else None
            ),
            fpm_observations=FpmObservations(
                prefill=(
                    self._decode_frames("prefill", fpm.prefill_engines) if fpm else None
                ),
                decode=(
                    self._decode_frames("decode", fpm.decode_engines) if fpm else None
                ),
            ),
        )

    async def Propose(self, req: ProposeStageRequest) -> ProposeStageResponse:
        now_s = self._clock.now()
        try:
            tick_input = self._tick_input(req, now_s)
            if not self.reads_telemetry:
                self._read_frontend_series(tick_input)
            if not self._feedback_seen:
                # Neither policy substitutes a guess for a missing measurement.
                if not self._warned:
                    log.warning(
                        "%s has received no completion feedback yet; it "
                        "proposes no fleet until the %s deliver it",
                        self.plugin_id,
                        "replay telemetry"
                        if self.reads_telemetry
                        else "frontend's Prometheus series",
                    )
                    self._warned = True
                return ProposeStageResponse(accept=AcceptResult())
            effects = await self._policy().tick(ScheduledTick(at_s=now_s), tick_input)
        except Exception as exc:
            # A decision that failed holds the fleet for this tick, and says
            # so: a reject is recorded with the tick, where an exception would
            # only trip the plugin's circuit breaker.
            failure = f"{type(exc).__name__}: {exc}"[:200]
            log.error("%s decision failed: %s", self.plugin_id, failure)
            return ProposeStageResponse(
                reject=RejectResult(reason=f"{self.reason}_failed: {failure}")
            )
        targets = (
            _decision_targets(effects.scale_to) if effects.scale_to is not None else []
        )
        if not targets:
            return ProposeStageResponse(accept=AcceptResult())
        return ProposeStageResponse(
            override=OverrideResult(targets=targets, reason=self.reason)
        )

    async def shutdown(self) -> None:
        if self._engine is not None:
            await self._engine.shutdown()


class BuiltinMpcPropose(_PolicyEnginePropose):
    """PROPOSE plugin for model predictive control (``mpc_scaling``)."""

    plugin_id = "builtin_mpc_propose"
    reason = "mpc_scale"
    setting = "mpc_scaling"

    def _build(self) -> MPCAutoscaler:
        config, settings = self._config, self._config.mpc_scaling
        caps, limits = self._capabilities, self._limits()
        disagg = config.mode == "disagg"
        decode_caps = caps.decode if caps else None
        prefill_caps = caps.prefill if caps else None
        capacity_model = AISCapacityModel(
            config=_role_perf_config(config, "prefill" if disagg else "aggregated"),
            decode_config=_role_perf_config(
                config, "decode" if disagg else "aggregated"
            ),
            max_kv_tokens=decode_caps.max_kv_tokens if decode_caps else None,
            max_num_seqs=decode_caps.max_num_seqs if decode_caps else None,
            max_batched_tokens=(
                decode_caps.max_num_batched_tokens if decode_caps else None
            ),
            prefill_max_batched_tokens=(
                prefill_caps.max_num_batched_tokens if prefill_caps else None
            ),
        )
        budget = config.max_gpu_budget
        feasible = feasible_fleets(
            topology=config.mode,
            # Without a GPU budget only the replica bounds limit the fleet.
            gpu_budget=(
                budget
                if budget > 0
                else settings.max_replicas
                * (limits["decode_gpus"] + limits["prefill_gpus"])
            ),
            prefill_gpus=limits["prefill_gpus"],
            decode_gpus=limits["decode_gpus"],
            min_prefill=limits["min_prefill"],
            max_prefill=settings.max_replicas,
            min_decode=limits["min_decode"],
            max_decode=settings.max_replicas,
            max_total=2 * settings.max_replicas,
        )
        return MPCAutoscaler(
            capacity_model=capacity_model,
            mode=config.mode,
            slo_ttft_ms=config.ttft_ms,
            slo_itl_ms=config.itl_ms,
            gpus_per_worker=limits["decode_gpus"],
            prefill_gpus_per_worker=limits["prefill_gpus"] or None,
            poll_interval_s=float(settings.adjustment_interval_seconds),
            min_replicas=(
                min(limits["min_prefill"], limits["min_decode"])
                if disagg
                else limits["min_decode"]
            ),
            max_replicas=settings.max_replicas,
            cold_start_s=settings.cold_start_seconds,
            rho_scale=settings.rho_scale,
            patience=settings.patience,
            target_margin=settings.target_margin,
            burst_sigma=settings.burst_sigma,
            scale_up=settings.scale_up,
            scale_down=settings.scale_down,
            feasible_targets=feasible,
            short_output_itl=settings.short_output_itl,
        )


class BuiltinAgentPropose(_PolicyEnginePropose):
    """PROPOSE plugin for a decision model that chooses the fleet (``agent_scaling``)."""

    plugin_id = "builtin_agent_propose"
    reason = "agent_scale"
    setting = "agent_scaling"

    def _build(self) -> AgentAutoscaler:
        config, settings = self._config, self._config.agent_scaling
        limits = self._limits()
        disagg = config.mode == "disagg"
        engines = {
            "decode"
            if disagg
            else "aggregate": {
                "gpus_per_worker": limits["decode_gpus"],
                "cold_start_delay_s": settings.cold_start_seconds,
            }
        }
        if disagg:
            engines["prefill"] = {
                "gpus_per_worker": limits["prefill_gpus"],
                "cold_start_delay_s": settings.cold_start_seconds,
            }
        if settings.model is None or settings.base_url is None:
            raise ValueError("agent_scaling requires base_url and model")
        return AgentAutoscaler(
            mode=config.mode,
            context={
                "slo": {"ttft_ms": config.ttft_ms, "itl_ms": config.itl_ms},
                "short_output_itl": settings.short_output_itl,
                "gpu_budget": config.max_gpu_budget,
                "engines": engines,
            },
            model=settings.model,
            base_url=settings.base_url,
            api_key_env=settings.api_key_env,
            capabilities=self._capabilities,
            min_prefill=limits["min_prefill"],
            max_prefill=settings.max_replicas,
            min_decode=limits["min_decode"],
            max_decode=settings.max_replicas,
            poll_interval_s=float(settings.adjustment_interval_seconds),
            step=settings.step,
            timeout_s=settings.timeout_seconds,
            min_confidence=settings.min_confidence,
            history_ticks=settings.history_ticks,
            # A failed decision raises here and becomes a rejected tick.
            failure_mode="raise",
            decision_log=(
                Path(settings.decision_log) if settings.decision_log else None
            ),
        )


__all__ = ["BuiltinAgentPropose", "BuiltinMpcPropose"]
