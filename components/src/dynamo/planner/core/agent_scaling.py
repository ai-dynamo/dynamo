# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Agent scaling: a decision model chooses the next fleet from measured outcomes.

At every step the policy states the fleets the deployment may move to (whole
workers within the replica bounds and the GPU budget, at most one step from
the current fleet) and what was measured: queue, traffic and cache use of each
pool, and the outcomes of the requests that completed. A decision model behind
an HTTP endpoint picks one of those fleets. The answer is validated, and is
applied only at or above a confidence threshold. A failed or invalid answer
leaves the fleet as it is.

No forecast and no recommendation of another scaling policy is supplied to the
model. See gyms/planner-gym/docs/dynamo-agent.md for the decision contract.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import ssl
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path
from typing import Any

from dynamo.planner.config.decision_endpoint import decision_endpoint_origin
from dynamo.planner.config.fleet_bounds import (
    MAX_POLICY_FLEETS,
    feasible_decodes,
    feasible_fleet_count,
)
from dynamo.planner.core.fleet_signals import (
    Role,
    aggregate_kv_util,
    aggregate_queue_depth,
    aggregate_queued_prefill_tokens,
    current_replica_target,
)
from dynamo.planner.core.outcome_feedback import (
    COMPLETION_FEEDBACK_INTERVAL_S,
    OutcomeFeedback,
    resident_workers,
)
from dynamo.planner.core.types import (
    PlannerEffects,
    ScalingDecision,
    ScheduledTick,
    TickInput,
    WorkerCapabilities,
)

try:
    import httpx
except ImportError:  # the client is needed only when the policy runs
    httpx = None  # type: ignore[assignment]

# Identity of the decision request: what the model is told and asked.
POLICY_CONTRACT = "joint-fleet-measured-efficiency-v2"
DECISION_PATH = "/v1/systemone"
# What a failed call or an invalid answer raises: the fleet is then held.
_DECISION_ERRORS: tuple[type[BaseException], ...] = (
    ValueError,
    TypeError,
    asyncio.TimeoutError,
) + ((httpx.HTTPError,) if httpx is not None else ())


def feasible_fleets(
    *,
    topology: str,
    gpu_budget: int,
    prefill_gpus: int,
    decode_gpus: int,
    min_prefill: int = 1,
    max_prefill: int | None = None,
    min_decode: int = 1,
    max_decode: int | None = None,
    min_total: int = 1,
    max_total: int | None = None,
) -> tuple[tuple[int, int], ...]:
    """Return the (prefill, decode) pairs within the worker and GPU limits.

    An aggregated deployment has no prefill pool: its pairs are ``(0, n)``.
    """
    if topology not in {"agg", "disagg"}:
        raise ValueError("fleets require agg or disagg topology")
    if decode_gpus < 1 or (topology == "disagg" and prefill_gpus < 1):
        raise ValueError("active pools must have positive GPU costs")
    limits: dict[str, Any] = {
        "topology": topology,
        "gpu_budget": gpu_budget,
        "prefill_gpus": prefill_gpus,
        "decode_gpus": decode_gpus,
        "min_prefill": min_prefill,
        "max_prefill": max_prefill,
        "min_decode": min_decode,
        "max_decode": max_decode,
        "min_total": min_total,
        "max_total": max_total,
    }
    if feasible_fleet_count(**limits) > MAX_POLICY_FLEETS:
        raise ValueError(
            "the replica bounds and the GPU budget leave more than "
            f"{MAX_POLICY_FLEETS} fleets; lower max_replicas or max_gpu_budget"
        )
    return tuple(
        (prefill, decode)
        for prefill, decodes in feasible_decodes(**limits)
        for decode in decodes
    )


class FleetChoicePolicy:
    """The decision request: admissible fleets and the measured outcomes.

    ``context`` holds what the model is told about the deployment:
    ``gpu_budget``, ``engines`` (GPUs per worker of each pool), ``slo`` and,
    optionally, ``worker_limits`` (``min_total``, ``max_total``) and
    ``short_output_itl``.
    """

    def __init__(self, mode, context, bounds, step):
        self.mode = mode
        self.step = step
        self.budget = context["gpu_budget"]
        engines = context["engines"]
        self.costs = (
            engines["prefill"]["gpus_per_worker"] if mode == "disagg" else 0,
            engines["decode" if mode == "disagg" else "aggregate"]["gpus_per_worker"],
        )
        if (
            type(self.budget) is not int
            or self.budget <= 0
            or any(
                type(c) is not int or c <= 0
                for c in (self.costs if mode == "disagg" else self.costs[1:])
            )
        ):
            raise ValueError(
                "agent scaling requires a positive GPU budget and worker costs"
            )
        limits = context.get("worker_limits") or {}
        self.targets = feasible_fleets(
            topology=mode,
            gpu_budget=self.budget,
            prefill_gpus=self.costs[0],
            decode_gpus=self.costs[1],
            min_prefill=bounds["prefill"][0],
            max_prefill=bounds["prefill"][1],
            min_decode=bounds["decode"][0],
            max_decode=bounds["decode"][1],
            min_total=limits.get("min_total", 1),
            max_total=limits.get("max_total"),
        )
        if not self.targets:
            raise ValueError("agent scaling has no feasible fleet")
        self.feedback = OutcomeFeedback(
            slo=context["slo"], short_output_itl=context.get("short_output_itl", "skip")
        )

    def decision_inputs(self, snapshot, current, history):
        now = snapshot["now_s"]
        outcomes = self.feedback.view(now)
        latest = self.feedback.latest
        if latest is None:
            raise ValueError(
                "agent scaling requires fleet telemetry before its first decision"
            )
        pair = (current.get("prefill", 0), current["decode"])
        resident = tuple(
            resident_workers(latest, role) for role in ("prefill", "decode")
        )
        requested = tuple(
            len(latest["active_" + role + "_ids"])
            + len(latest["starting_" + role + "_ids"])
            for role in ("prefill", "decode")
        )
        allocated = sum(n * c for n, c in zip(resident, self.costs))
        # A stale fleet snapshot must not create fictitious headroom. Replay
        # publishes telemetry before the tick at the same simulated timestamp.
        if requested != pair or pair not in self.targets or allocated > self.budget:
            raise ValueError(
                "agent fleet telemetry disagrees with the current feasible fleet"
            )
        snapshot["outcomes"] = outcomes
        snapshot["allocation"] = {
            "resident_workers": {"prefill": resident[0], "decode": resident[1]},
            "resident_gpus": allocated,
            "free_gpus": self.budget - allocated,
            "includes": ["active", "starting", "draining"],
        }
        snapshot["previous_action"] = None
        if history:
            previous = history[-1]
            snapshot["previous_action"] = {
                "requested_targets": previous["targets"],
                "elapsed_s": now - previous["now_s"],
                "outcomes_before": previous.get("outcomes"),
                "outcomes_now": outcomes,
                "interpretation": "Observed outcomes can lag actions; this comparison is not a causal attribution.",
            }
        criteria = {}
        for p, d in self.targets:
            target = (p, d)
            if any(abs(n - old) > self.step for n, old in zip(target, pair)):
                continue
            added = sum(
                max(0, n - old) * c for n, old, c in zip(target, pair, self.costs)
            )
            if added > self.budget - allocated:
                continue
            criteria[f"p={p},d={d}"] = {
                "prefill_workers": p,
                "decode_workers": d,
                "target_gpus": sum(n * c for n, c in zip(target, self.costs)),
                "additional_gpus_now": added,
            }
        if not criteria:
            raise ValueError("agent scaling has no immediately admissible fleet")
        return {
            "fleet": {
                "type": "choice",
                "instructions": (
                    "Choose ONE joint fleet to maximize requests meeting ALL configured SLOs per GPU-second. "
                    "Use current.outcomes.goodput_per_gpu, good_rate, mean_ttft_ms, mean_itl_ms, "
                    "the current queue and traffic, and previous_action/history to judge efficiency. "
                    "Higher SLO success alone is not the objective: extra capacity must earn its GPU cost. "
                    "Options are absolute WHOLE worker counts; worker GPU costs differ by role. "
                    "All options satisfy the shared budget and worker bounds. Active, starting and draining GPUs count. "
                    "Removed workers retain GPUs while draining, so reductions cannot immediately fund additions. "
                    "Expected workers include starts. Allow startup time and avoid repeated actions before outcomes arrive. "
                    "Outcome metrics cover past completions, including failures, not the final arrival-cohort score; "
                    "long requests can complete after the action that served them. Null means unknown. "
                    "Prefer holding when evidence is insufficient."
                ),
                "criteria": criteria,
            }
        }


def fleet_snapshot(
    tick_input: TickInput,
    *,
    mode: str,
    capabilities: WorkerCapabilities | None,
) -> dict[str, Any]:
    """What one tick observed of each pool and of the traffic."""
    pools = {}
    wc, fpm = tick_input.worker_counts, tick_input.fpm_observations
    for role in ("prefill", "decode") if mode == "disagg" else ("decode",):
        prefill = role == "prefill"
        observed_pool: Any = "all" if mode == "agg" else role
        observations = None
        if fpm is not None:
            observations = fpm.prefill if prefill else fpm.decode
        ready = expected = scaling = None
        if wc is not None:
            ready = wc.ready_num_prefill if prefill else wc.ready_num_decode
            expected = wc.expected_num_prefill if prefill else wc.expected_num_decode
            scaling = (
                wc.prefill_scaling_in_progress
                if prefill
                else wc.decode_scaling_in_progress
            )
        queue = aggregate_queue_depth(fpm, pool=observed_pool) if observations else None
        pools[role] = {
            "ready": ready,
            "expected": expected,
            "scaling_in_progress": scaling,
            "waiting_requests": queue,
            "waiting_requests_per_ready_worker": (
                queue / ready if queue is not None and ready else None
            ),
            "queued_prefill_tokens": (
                aggregate_queued_prefill_tokens(fpm, pool=observed_pool)
                if observations
                else None
            ),
            "mean_kv_utilization": aggregate_kv_util(
                fpm, capabilities, pool=observed_pool
            ),
        }
    traffic = asdict(tick_input.traffic) if tick_input.traffic else None
    if traffic and traffic["duration_s"] > 0:
        traffic["requests_per_second"] = traffic["num_req"] / traffic["duration_s"]
    return {"now_s": tick_input.now_s, "pools": pools, "traffic": traffic}


def is_probability(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and 0 <= value <= 1
    )


def validate_answer(answer: Any, options: dict[str, Any]) -> None:
    """Raise ``ValueError`` unless ``answer`` is a consistent choice of one option."""
    if not isinstance(answer, dict) or answer.get("type") != "choice":
        raise ValueError("expected a Choice answer")
    probabilities = answer.get("probabilities")
    if (
        not isinstance(probabilities, dict)
        or set(probabilities) != set(options)
        or not all(is_probability(p) for p in probabilities.values())
        or not is_probability(answer.get("confidence"))
        or not isinstance(answer.get("choice"), str)
        or answer["choice"] not in options
    ):
        raise ValueError("invalid Choice distribution or selection")
    # An endpoint can round each probability to two decimal places (e.g.
    # 0.05 + 0.93 + 0.01). Allow only the resulting quantization error;
    # retain the reported distribution and chosen action without renormalizing.
    rounded = all(
        math.isclose(p, round(p, 2), rel_tol=0, abs_tol=1e-12)
        for p in probabilities.values()
    )
    if rounded:
        # Each value stands for an unrounded probability within half a
        # hundredth of it and inside [0, 1]; some such set must sum to one.
        lowest = math.fsum(max(0.0, p - 0.005) for p in probabilities.values())
        highest = math.fsum(min(1.0, p + 0.005) for p in probabilities.values())
        consistent = lowest - 1e-12 <= 1 <= highest + 1e-12
    else:
        consistent = math.isclose(
            math.fsum(probabilities.values()), 1, rel_tol=0, abs_tol=1e-3
        )
    if not consistent:
        raise ValueError("Choice probability mass exceeds rounding tolerance")
    if probabilities[answer["choice"]] < max(probabilities.values()):
        raise ValueError("Choice selection is not a highest-probability option")


def decision_http_client(
    *, base_url: str, api_key_env: str | None = None, timeout_s: float
) -> Any:
    """Client of the decision endpoint. The key is read from the environment."""
    origin = decision_endpoint_origin(base_url, api_key_env)
    headers = {}
    if api_key_env is not None:
        key = os.environ.get(api_key_env, "").strip()
        if not key:
            raise ValueError(
                f"decision endpoint requires {api_key_env} in the environment"
            )
        headers["Authorization"] = f"Bearer {key}"
    if httpx is None:
        raise ImportError("the decision endpoint client needs httpx")
    verify: Any = True
    if origin.startswith("https://"):
        # Without trust_env, httpx also ignores the standard CA variables that
        # an endpoint signed by a private CA is verified with.
        cafile = os.environ.get("SSL_CERT_FILE") or None
        capath = os.environ.get("SSL_CERT_DIR") or None
        if cafile or capath:
            verify = ssl.create_default_context(cafile=cafile, capath=capath)
    # The endpoint is internal: it must not be routed through ambient proxies.
    return httpx.AsyncClient(
        base_url=origin,
        headers=headers,
        timeout=timeout_s,
        follow_redirects=False,
        verify=verify,
        trust_env=False,
    )


class AgentAutoscaler:
    """Let a decision model choose the fleet at every step.

    ``failure_mode="hold"`` keeps the fleet when a decision fails;
    ``"raise"`` stops instead. Every decision can be written to
    ``decision_log``, one JSON row per step.
    """

    consumes_replay_telemetry = True
    telemetry_interval_s = COMPLETION_FEEDBACK_INTERVAL_S

    def __init__(
        self,
        *,
        mode: str,
        context: dict[str, Any],
        model: str,
        base_url: str,
        capabilities: WorkerCapabilities | None = None,
        min_prefill: int = 1,
        max_prefill: int = 16,
        min_decode: int = 1,
        max_decode: int = 16,
        poll_interval_s: float = 15.0,
        step: int = 1,
        api_key_env: str | None = None,
        timeout_s: float = 5.0,
        min_confidence: float = 0.0,
        history_ticks: int = 4,
        failure_mode: str = "hold",
        decision_log: Path | None = None,
        client: Any = None,
    ) -> None:
        if mode not in {"agg", "disagg"}:
            raise ValueError("mode must be agg or disagg")
        for name, value in {
            "min_prefill": min_prefill,
            "max_prefill": max_prefill,
            "min_decode": min_decode,
            "max_decode": max_decode,
            "step": step,
            "history_ticks": history_ticks,
        }.items():
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if min_prefill > max_prefill or min_decode > max_decode:
            raise ValueError("replica minimum must not exceed maximum")
        for seconds in (poll_interval_s, timeout_s):
            if isinstance(seconds, bool) or not math.isfinite(seconds) or seconds <= 0:
                raise ValueError(
                    "poll interval and timeout must be finite and positive"
                )
        if not is_probability(min_confidence) or failure_mode not in {"raise", "hold"}:
            raise ValueError("invalid confidence threshold or failure mode")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be nonempty")
        self._base_url = decision_endpoint_origin(base_url, api_key_env)
        if client is None:
            client = decision_http_client(
                base_url=base_url, api_key_env=api_key_env, timeout_s=timeout_s
            )
        self._client = client
        self._mode = mode
        self._caps = capabilities
        self._bounds = {
            "prefill": (min_prefill, max_prefill),
            "decode": (min_decode, max_decode),
        }
        self._roles: tuple[Role, ...] = (
            ("prefill", "decode") if mode == "disagg" else ("decode",)
        )
        self._interval = poll_interval_s
        self._model = model
        self._timeout = timeout_s
        self._confidence = min_confidence
        self._history: deque[dict[str, Any]] = deque(maxlen=history_ticks)
        self._failure_mode = failure_mode
        self._context = context
        self._policy = FleetChoicePolicy(mode, context, self._bounds, step)
        self._log_path = decision_log

    def on_telemetry(self, sample) -> None:
        self._policy.feedback.observe(sample)

    def initial_tick(self, start_s: float) -> ScheduledTick:
        return ScheduledTick(
            at_s=start_s,
            need_worker_states=True,
            need_worker_fpm=True,
            need_traffic_metrics=True,
            use_full_traffic_metrics=True,
            traffic_metrics_duration_s=self._interval,
        )

    async def _ask(self, payload: dict[str, Any]) -> Any:
        response = await self._client.post(DECISION_PATH, json=payload)
        response.raise_for_status()
        return response.json()

    def _effects(
        self, scheduled_tick: ScheduledTick, target: dict[Role, int]
    ) -> PlannerEffects:
        return PlannerEffects(
            scale_to=ScalingDecision(
                num_prefill=target.get("prefill"), num_decode=target["decode"]
            ),
            next_tick=self.initial_tick(scheduled_tick.at_s + self._interval),
        )

    def _record(self, record: dict[str, Any]) -> None:
        if self._log_path is not None:
            with self._log_path.open("a", encoding="utf-8") as log:
                log.write(json.dumps(record, allow_nan=False) + "\n")

    def _within_limits(self, fleet: dict[Role, int]) -> dict[Role, int]:
        """``fleet``, or the feasible fleet below it when the GPU budget or
        the worker limits do not allow it: the one that keeps the most GPUs,
        then the most workers, without adding a worker to a pool."""
        pair = (fleet.get("prefill", 0), fleet["decode"])
        targets = self._policy.targets
        if pair in targets:
            return fleet
        costs = self._policy.costs
        below = [t for t in targets if t[0] <= pair[0] and t[1] <= pair[1]]
        if not below:
            return fleet
        prefill, decode = max(
            below,
            key=lambda t: (t[0] * costs[0] + t[1] * costs[1], t[0] + t[1], t[1]),
        )
        return {role: prefill if role == "prefill" else decode for role in self._roles}

    def _observed_fleet(self, tick_input: TickInput) -> dict[str, int | None]:
        """Workers of each pool as observed: expected, else ready."""
        wc = tick_input.worker_counts
        if wc is None:
            return {role: None for role in self._roles}
        counts = {
            "prefill": (wc.expected_num_prefill, wc.ready_num_prefill),
            "decode": (wc.expected_num_decode, wc.ready_num_decode),
        }
        return {
            role: counts[role][0] if counts[role][0] is not None else counts[role][1]
            for role in self._roles
        }

    async def tick(
        self, scheduled_tick: ScheduledTick, tick_input: TickInput
    ) -> PlannerEffects:
        snapshot = fleet_snapshot(tick_input, mode=self._mode, capabilities=self._caps)
        current = {
            role: current_replica_target(
                tick_input.worker_counts, role=role, minimum=self._bounds[role][0]
            )
            for role in self._roles
        }
        bounded = self._within_limits(
            {role: min(current[role], self._bounds[role][1]) for role in self._roles}
        )
        observed = self._observed_fleet(tick_input)
        if any(
            observed[role] is not None and observed[role] != bounded[role]
            for role in self._roles
        ):
            # A fleet outside the replica bounds or above the GPU budget, as
            # after a runtime change of either, is brought back inside them:
            # there is no decision to make, and its telemetry would not match
            # a feasible fleet.
            self._record(
                {
                    "schema_version": 1,
                    "base_url": self._base_url,
                    "tick_s": scheduled_tick.at_s,
                    "status": "ok",
                    "response_source": "bounds_repair",
                    "targets": bounded,
                }
            )
            self._history.append(
                {**snapshot, "targets": bounded, "decision_status": "ok"}
            )
            return self._effects(scheduled_tick, bounded)
        questions = self._policy.decision_inputs(snapshot, current, self._history)
        options = questions["fleet"]["criteria"]
        payload = {
            "model": self._model,
            "state": {
                "topology": self._mode,
                "control_interval_s": self._interval,
                "context": self._context,
                "current": snapshot,
                "history": list(self._history),
                "policy_contract": POLICY_CONTRACT,
            },
            "questions": questions,
        }
        # Reject non-finite observations before sending or writing a request.
        json.dumps(payload, sort_keys=True, allow_nan=False)
        record: dict[str, Any] = {
            "schema_version": 1,
            "base_url": self._base_url,
            "tick_s": scheduled_tick.at_s,
            "request": payload,
            "status": "ok",
            "gated": False,
        }
        target = dict(current)
        started = time.perf_counter()
        failure = None
        usage = None
        stage = "http_or_json"
        try:
            if len(options) == 1:
                # A fleet with one admissible target has no decision to make.
                choice = next(iter(options))
                answer = {
                    "type": "choice",
                    "choice": choice,
                    "probabilities": {choice: 1.0},
                    "confidence": 1.0,
                }
                record["response_source"] = "forced_bounds"
            else:
                result = await asyncio.wait_for(
                    self._ask(payload), timeout=self._timeout
                )
                record["response_source"] = "api"
                stage = "model"
                if not isinstance(result, dict) or result.get("model") != self._model:
                    raise ValueError("response model differs from the configured model")
                stage = "answer_keys"
                answers = result.get("answers")
                if not isinstance(answers, dict) or set(answers) != {"fleet"}:
                    raise ValueError("missing or unexpected answers")
                answer = answers["fleet"]
                usage = result.get("usage")
            stage = "choice"
            validate_answer(answer, options)
            # Python decodes an out-of-range number as infinity, but the
            # decision log is strict JSON.
            stage = "strict_json"
            json.dumps([answer, usage], allow_nan=False)
            record.update(answer=answer, usage=usage)
            if answer["confidence"] >= self._confidence:
                fleet = options[answer["choice"]]
                target = {role: fleet[role + "_workers"] for role in self._roles}
            else:
                record["gated"] = True
        except _DECISION_ERRORS as exc:
            # A failed call or an invalid answer leaves the fleet as it is.
            # The record keeps a category, never exception text or an HTTP
            # body that could include credentials.
            failure = type(exc).__name__
            record.update(status="error", error_type=failure, error_stage=stage)
            record.pop("answer", None)
        except asyncio.CancelledError:
            record.update(
                status="interrupted", error_type="CancelledError", error_stage=stage
            )
            raise
        except Exception as exc:
            record.update(
                status="interrupted", error_type=type(exc).__name__, error_stage=stage
            )
            raise
        finally:
            record.update(wall_latency_s=time.perf_counter() - started, targets=target)
            self._record(record)
        self._history.append(
            {**snapshot, "targets": target, "decision_status": record["status"]}
        )
        if failure and self._failure_mode == "raise":
            raise RuntimeError(f"agent decision failed ({failure})") from None
        return self._effects(scheduled_tick, target)

    async def shutdown(self) -> None:
        await self._client.aclose()


__all__ = [
    "AgentAutoscaler",
    "DECISION_PATH",
    "FleetChoicePolicy",
    "POLICY_CONTRACT",
    "decision_endpoint_origin",
    "decision_http_client",
    "feasible_fleets",
    "fleet_snapshot",
    "is_probability",
    "validate_answer",
]
