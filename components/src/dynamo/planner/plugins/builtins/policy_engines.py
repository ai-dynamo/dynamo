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

import asyncio
import logging
import random
from concurrent.futures import Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Optional

from dynamo.common.ais_perf_model import engine_perf_config
from dynamo.common.forward_pass_metrics import ForwardPassMetrics
from dynamo.common.forward_pass_metrics import decode as decode_fpm
from dynamo.planner.config.planner_config import (
    AISPerfModelSpec,
    PlannerConfig,
    ais_perf_model_role_config,
)
from dynamo.planner.core.agent_scaling import AgentAutoscaler, feasible_fleets
from dynamo.planner.core.frontend_feedback import MAX_PAIRS, FrontendFeedback
from dynamo.planner.core.live_signals import LiveSignals
from dynamo.planner.core.mpc_scaling import AISCapacityModel, MPCAutoscaler
from dynamo.planner.core.outcome_feedback import COMPLETION_FEEDBACK_INTERVAL_S
from dynamo.planner.core.types import (
    EngineCapabilities,
    FpmObservations,
    PlannerEffects,
    ScalingDecision,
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

# What a policy raises for a decision it cannot make: feedback that is stale
# or does not match the fleet, a failed call of the decision model. The fleet
# is then held and the tick records it. Any other exception is a defect and
# reaches the pipeline as a failed plugin call.
_DECISION_FAILURES = (ValueError, RuntimeError)


def _joined_pairs(samples: list[Mapping[str, Any]]) -> list[Any]:
    """At most ``MAX_PAIRS`` latency pairs for the requests of ``samples``
    together. The pairs of a sample stand for its ``latency_population``
    requests, so a pair of a busy interval counts for more requests than one
    of a quiet interval. The requests the pairs stand for are cut into as
    many equal parts as pairs are drawn, and one pair is drawn at a random
    place of each part: a draw at even steps would follow a pattern that
    repeats in the requests and keep one side of it. The places are seeded
    with the interval's start, so the same samples give the same pairs."""
    weighted: list[tuple[Any, float]] = []
    for sample in samples:
        feedback = sample["completion_feedback"]
        pairs = feedback["latency_samples"]
        if pairs:
            weight = feedback["latency_population"] / len(pairs)
            weighted.extend((pair, weight) for pair in pairs)
    weights = [weight for _, weight in weighted]
    if len(weighted) <= MAX_PAIRS and max(weights, default=0.0) == min(
        weights, default=0.0
    ):
        return [pair for pair, _ in weighted]
    count = min(MAX_PAIRS, len(weighted))
    step = sum(weights) / count
    places = random.Random(int(samples[0]["interval_start_ms"]))
    place = places.random() * step
    drawn: list[Any] = []
    reached = 0.0
    for pair, weight in weighted:
        reached += weight
        while len(drawn) < count and place < reached:
            drawn.append(pair)
            place = (len(drawn) + places.random()) * step
    # A place within rounding of the end belongs to the last pair.
    drawn.extend([weighted[-1][0]] * (count - len(drawn)))
    return drawn


def _joined(samples: list[Mapping[str, Any]]) -> dict[str, Any]:
    """One feedback sample over the interval that ``samples`` cover together."""
    last = samples[-1]
    pairs = _joined_pairs(samples)
    population = sum(
        sample["completion_feedback"]["latency_population"] for sample in samples
    )
    traffic = dict(last["traffic"])
    for mean, count in (("avg_ttft_ms", "ttft_count"), ("avg_itl_ms", "itl_count")):
        observed = sum(sample["traffic"][count] for sample in samples)
        traffic[count] = observed
        traffic[mean] = (
            sum(
                sample["traffic"][mean] * sample["traffic"][count] for sample in samples
            )
            / observed
            if observed
            else 0.0
        )
    return {
        **last,
        "interval_start_ms": samples[0]["interval_start_ms"],
        "traffic": traffic,
        "completion_feedback": {
            **last["completion_feedback"],
            "latency_samples": pairs,
            "latency_population": population,
        },
    }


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
    return ais_perf_model_role_config(role, engine_perf_config(spec, role))


class _PolicyEnginePropose:
    """PROPOSE plugin over a policy that takes ``TickInput`` and returns targets."""

    plugin_id = ""
    reason = ""
    setting = ""
    # Whether a frontend-feedback sample names the workers of its own
    # interval, and not those of the inventory it is read with
    # (``FrontendFeedback``).
    fleet_over_interval = False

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
        # The limits and objectives the policy was built with; a runtime
        # update changes them.
        self._built_for: Optional[tuple[float, ...]] = None
        self._feedback_seen = False
        self._warned = False
        # Telemetry samples finer than the policy's interval, until they
        # make up one interval; and the last sample handed to the policy.
        self._partial: list[Mapping[str, Any]] = []
        self._last_sample: Optional[Mapping[str, Any]] = None
        self._series: Optional[LiveSignals] = None
        self._frontend_feedback: Optional[FrontendFeedback] = None
        # The inventory of this tick as the adapter reported it: it counts
        # the workers that are starting and draining, which the plugin
        # context does not carry.
        self._inventory: Optional[WorkerCounts] = None
        # The frame last decoded for each rank, with its payload: a rank that
        # has not reported again keeps the same object, which is how the
        # policies tell a frame they have counted from a new one.
        self._frames: dict[tuple[str, str], tuple[bytes, ForwardPassMetrics]] = {}
        # The call that books this tick's decision in the policy, kept until
        # the pipeline has the fleet it applies (``settle``).
        self._book: Optional[Callable[..., None]] = None

    def update_capabilities(self, capabilities: WorkerCapabilities) -> None:
        """Take late-discovered capabilities; a built policy keeps its own."""
        self._capabilities = capabilities

    def _build(self) -> Any:
        raise NotImplementedError

    def _built_from(self) -> tuple[float, ...]:
        """What a policy and its feedback scorer copy from the config when
        they are built, and a runtime update can change."""
        config = self._config
        return (
            config.max_gpu_budget,
            config.effective_prefill_min_endpoint,
            config.effective_decode_min_endpoint,
            config.ttft_ms,
            config.itl_ms,
        )

    def _policy(self) -> Any:
        # Built on first use: the workers' capabilities can arrive after the
        # planner's engine is constructed.
        if self._engine is None:
            self._built_for = self._built_from()
            self._engine = self._build()
        return self._engine

    async def _rebuild_for_new_limits(self) -> None:
        """Build the policy again when the GPU budget, the minimum endpoints
        or the SLA targets were changed at runtime: the fleets it may choose
        and the objectives it and its feedback scorer judge by are fixed
        when they are built. It starts again from the feedback at hand."""
        if self._engine is None or self._built_for == self._built_from():
            return
        log.info(
            "%s: the fleet limits or the SLA targets changed; rebuilding the policy",
            self.plugin_id,
        )
        retired, self._engine = self._engine, None
        self._frontend_feedback = None
        self._feedback_seen = False
        await retired.shutdown()
        if self.reads_telemetry and self._last_sample is not None:
            # The counters go on from the last sample, as from a baseline.
            last = self._last_sample
            self._deliver(
                {
                    **last,
                    "kind": "baseline",
                    "interval_start_ms": last["sampled_at_ms"],
                }
            )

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

    def observe_worker_counts(self, counts: Optional[WorkerCounts]) -> None:
        """Take the inventory of the tick that is about to run."""
        self._inventory = counts

    def settle(self, applied: Optional[ScalingDecision]) -> None:
        """Take the fleet the pipeline applies for this tick; None when it
        applies none.

        PROPOSE is the first stage: RECONCILE, CONSTRAIN and the final
        budgets can change the fleet a policy proposed, and a tick that is
        skipped or times out applies none. What a policy records of its own
        decision (``MPCAutoscaler.decide``) is entered here, for the fleet
        that was applied."""
        book, self._book = self._book, None
        if book is not None and applied is not None:
            book(applied)

    def _worker_counts(self, workers: Any) -> WorkerCounts:
        """The fleet a policy decides on, from the plugin context and the
        inventory of the tick.

        During a verified startup the adapter leaves ``expected`` unknown and
        reports the starting workers as pending: ready plus pending is then
        the fleet. A policy that read the ready workers alone would hold the
        fleet at them, which the pipeline reads as a request to cancel the
        startup.
        """
        inventory = self._inventory or WorkerCounts()
        counts = WorkerCounts(
            ready_num_prefill=workers.ready_prefill,
            ready_num_decode=workers.ready_decode,
            expected_num_prefill=workers.expected_prefill,
            expected_num_decode=workers.expected_decode,
            prefill_scaling_in_progress=bool(workers.prefill_scaling_in_progress),
            decode_scaling_in_progress=bool(workers.decode_scaling_in_progress),
            pending_num_prefill=inventory.pending_num_prefill,
            pending_num_decode=inventory.pending_num_decode,
            draining_num_prefill=inventory.draining_num_prefill,
            draining_num_decode=inventory.draining_num_decode,
        )
        if counts.expected_num_prefill is None and counts.pending_num_prefill > 0:
            counts.expected_num_prefill = (
                counts.ready_num_prefill or 0
            ) + counts.pending_num_prefill
        if counts.expected_num_decode is None and counts.pending_num_decode > 0:
            counts.expected_num_decode = (
                counts.ready_num_decode or 0
            ) + counts.pending_num_decode
        return counts

    def _series_time(self, now_s: float) -> float:
        """The time this tick's frontend series were read at: the feedback
        is as old as it was then (``LiveSignals.time_of_read``)."""
        series = self._series
        return now_s if series is None else series.time_of_read(now_s)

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
                fleet_over_interval=self.fleet_over_interval,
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
        """Take one telemetry sample that carries ``completion_feedback``.

        The policies read one sample per ``COMPLETION_FEEDBACK_INTERVAL_S``.
        Samples of a finer telemetry are joined into one per interval, so a
        replay that also captures telemetry at its own rate runs the same.
        """
        if sample.get("kind") == "baseline":
            self._deliver(sample)
            return
        interval_ms = COMPLETION_FEEDBACK_INTERVAL_S * 1000.0
        self._partial.append(sample)
        covered_ms = sample["sampled_at_ms"] - self._partial[0]["interval_start_ms"]
        if covered_ms > interval_ms + 1.0:
            self._partial.clear()
            raise ValueError(
                f"{self.plugin_id} reads one completion feedback sample per "
                f"{COMPLETION_FEEDBACK_INTERVAL_S:g} s; the samples of this "
                f"telemetry add up to {covered_ms / 1000.0:g} s instead"
            )
        # The last sample of a replay can end before a whole interval.
        if covered_ms >= interval_ms - 1.0 or sample.get("kind") == "final":
            joined = sample if len(self._partial) == 1 else _joined(self._partial)
            self._partial.clear()
            self._deliver(joined)

    def _deliver(self, sample: Mapping[str, Any]) -> None:
        self._feedback_seen = True
        self._last_sample = sample
        self._policy().on_telemetry(sample)

    def _refuse_while_deciding(self) -> None:
        """Raise while the decision of an earlier tick is still being made."""

    async def _decide(self, tick: ScheduledTick, tick_input: TickInput) -> Any:
        """The policy's decision for this tick."""
        return await self._policy().tick(tick, tick_input)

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
                self._worker_counts(workers) if workers is not None else None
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
        # A decision of an earlier tick that the pipeline did not settle is
        # not booked with this one.
        self._book = None
        try:
            self._refuse_while_deciding()
            await self._rebuild_for_new_limits()
            if not self.reads_telemetry:
                now_s = self._series_time(now_s)
            tick_input = self._tick_input(req, now_s)
            if not self.reads_telemetry:
                self._read_frontend_series(tick_input)
            if not self._feedback_seen:
                # Neither policy substitutes a guess for a missing
                # measurement: the fleet is held, and the tick records why.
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
                return ProposeStageResponse(
                    reject=RejectResult(reason=f"{self.reason}_no_feedback")
                )
            effects = await self._decide(ScheduledTick(at_s=now_s), tick_input)
        except _DECISION_FAILURES as exc:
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
    # The MPC calibrates its latency model on the intervals of a steady fleet.
    fleet_over_interval = True

    def __init__(
        self,
        config: PlannerConfig,
        capabilities: Optional[WorkerCapabilities],
        clock: Clock,
    ) -> None:
        super().__init__(config, capabilities, clock)
        # The search over the candidate fleets is computation, seconds of it
        # with many fleets and a long horizon. On a thread of its own it
        # leaves the event loop to the planner's other tasks, and a call the
        # pipeline gave up on ends without a decision to apply.
        self._solver = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="mpc-scaling"
        )
        self._search: Optional[
            Future[tuple[PlannerEffects, Callable[..., None]]]
        ] = None

    def _searching(self) -> bool:
        return self._search is not None and not self._search.done()

    def _refuse_while_deciding(self) -> None:
        if self._searching():
            raise RuntimeError(
                "the search of an earlier tick is still running; its decision "
                "is not applied"
            )

    async def _decide(self, tick: ScheduledTick, tick_input: TickInput) -> Any:
        policy = self._policy()
        self._search = self._solver.submit(asyncio.run, policy.decide(tick, tick_input))
        # Only a search that ended within the call's deadline gets here, and
        # only its decision is booked, once the pipeline has the fleet it
        # applies: one the pipeline gave up on, or dropped in a later stage,
        # would otherwise leave the controller planning around workers that
        # were never ordered.
        effects, book = await asyncio.wrap_future(self._search)
        self._book = book
        return effects

    def _deliver(self, sample: Mapping[str, Any]) -> None:
        # Feedback changes what a search reads: it waits for one to end.
        if self._search is not None:
            wait([self._search])
        super()._deliver(sample)

    async def shutdown(self) -> None:
        self._solver.shutdown(wait=True)
        await super().shutdown()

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
