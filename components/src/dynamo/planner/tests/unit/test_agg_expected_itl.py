# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ``load_agg_itl_estimate="expected"``: the expected
decode-pass duration of an aggregated engine and its fallback.

The forward-pass model is a fake whose fit is 10 ms for a pass without
prefill; a pass with prefill takes 5 ms more plus 0.1 ms per prefill token.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import pytest

from dynamo.common.forward_pass_metrics import (
    ForwardPassMetrics,
    ScheduledRequestMetrics,
)
from dynamo.planner.config.planner_config import PlannerConfig
from dynamo.planner.core.perf_model import ais_adapter, engine_query
from dynamo.planner.core.perf_model.ais_adapter import PlannerEnginePerfModel
from dynamo.planner.core.perf_model.engine_query import (
    AISCoreEnginePerfModel,
    EnginePerfLimits,
)
from dynamo.planner.core.state_machine import PlannerScalingState
from dynamo.planner.core.types import (
    EngineCapabilities,
    WorkerCapabilities,
    WorkerCounts,
)

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.planner,
]

Estimate = Callable[[list[dict[str, Any]]], Optional[float]]


def _fit_ms(metrics_by_rank: list[dict[str, Any]]) -> float:
    tokens = metrics_by_rank[0]["scheduled_requests"]["sum_prefill_tokens"]
    return 10.0 + (5.0 + 0.1 * tokens if tokens else 0.0)


class _FakeForwardPassModel:
    def __init__(self, estimate: Estimate) -> None:
        self._estimate = estimate
        self.estimate_calls: list[list[dict[str, Any]]] = []

    def estimate_forward_pass_time_ms(
        self, metrics_by_rank: list[dict[str, Any]]
    ) -> Optional[float]:
        self.estimate_calls.append(metrics_by_rank)
        return self._estimate(metrics_by_rank)

    def tune_with_fpms(self, iterations: list[list[dict[str, Any]]]) -> None:
        pass

    def diagnostics(self) -> dict[str, Any]:
        return {"source": "fake", "readiness": "ready"}

    def prefill_tokens_of_calls(self) -> list[int]:
        return [
            call[0]["scheduled_requests"]["sum_prefill_tokens"]
            for call in self.estimate_calls
        ]


def _model(
    estimate: Estimate = _fit_ms, attention_dp_size: int = 1
) -> tuple[AISCoreEnginePerfModel, _FakeForwardPassModel]:
    forward_pass_model = _FakeForwardPassModel(estimate)
    model = AISCoreEnginePerfModel(
        model=forward_pass_model,
        worker_type="aggregated",
        limits=EnginePerfLimits(
            max_num_batched_tokens=8192, max_num_seqs=64, max_kv_tokens=1_000_000
        ),
        attention_dp_size=attention_dp_size,
        max_observations=64,
    )
    return model, forward_pass_model


def _pass(
    worker: str,
    *,
    decode: int = 4,
    prefill_tokens: int = 0,
    prefill_requests: int = 0,
    wall_ms: float = 0.0,
    dp_rank: int = 0,
    counts: Optional[tuple[int, int]] = None,
) -> ForwardPassMetrics:
    """A pass; ``counts`` is the publisher's (decode-only, mixed) totals."""
    decode_only, mixed = counts if counts is not None else (None, None)
    return ForwardPassMetrics(
        worker_id=worker,
        dp_rank=dp_rank,
        wall_time=wall_ms / 1000.0,
        num_decode_only_passes=decode_only,
        num_mixed_passes=mixed,
        scheduled_requests=ScheduledRequestMetrics(
            num_prefill_requests=prefill_requests,
            sum_prefill_tokens=prefill_tokens,
            num_decode_requests=decode,
            sum_decode_kv_tokens=1000 * decode,
        ),
    )


def _clean(worker: str, **kw: Any) -> ForwardPassMetrics:
    return _pass(worker, **kw)


def _load_tick(model: AISCoreEnginePerfModel, tick: list[list[Any]]) -> None:
    """One load tick: its passes tune the fit and are the pass-mix sample."""
    model.tune_with_fpms(tick)
    model._prefill_workload.observe_iterations(
        tick, attention_dp_size=model._attention_dp_size
    )
    model.observe_load_tick(tick)


QUERY = [_pass("q", decode=5)]


def _mean(share: float, decode_only_s: float, mixed_s: float) -> float:
    return (1.0 - share) * decode_only_s + share * mixed_s


def test_expected_itl_is_the_pass_weighted_mean_over_decode_only_and_mixed_passes():
    model, forward_pass_model = _model()

    # Two load ticks of four workers: one decode pass that also carried 2
    # prefill requests of 300 tokens, three decode-only passes. The first
    # tick sets the baseline of the counts; since then w0 counted one mixed
    # pass and the others one decode-only pass each.
    def tick(counted: int) -> list[list[ForwardPassMetrics]]:
        mixed = _pass("w0", prefill_tokens=300, prefill_requests=2, counts=(0, counted))
        return [[mixed]] + [[_clean(f"w{i}", counts=(counted, 0))] for i in (1, 2, 3)]

    _load_tick(model, tick(0))
    _load_tick(model, tick(1))

    worst_case = model.get_scheduled_decode_itl(QUERY)
    not_expected = model.get_scheduled_decode_itl(QUERY, expected=False)
    expected = model.get_scheduled_decode_itl(QUERY, expected=True)
    doubled = model.get_scheduled_decode_itl(
        QUERY, expected=True, prefill_share_scale=2.0
    )

    # The default estimate: a pass with the average prefill (1 request, 75
    # tokens).
    assert worst_case == not_expected == pytest.approx(0.0225)
    # Share 1/4, 10 ms decode-only, 45 ms with the prefill of a mixed pass.
    assert expected == pytest.approx(_mean(0.25, 0.010, 0.045))
    assert expected == pytest.approx(0.01875)
    # Consolidation to half the workers doubles the share.
    assert doubled == pytest.approx(_mean(0.5, 0.010, 0.045))
    # The scaled share stops at 1: every pass carries prefill.
    assert model.get_scheduled_decode_itl(
        QUERY, expected=True, prefill_share_scale=8.0
    ) == pytest.approx(0.045)
    # One query of the fit per default estimate; an expected one adds a pass
    # without prefill and one with the prefill of the sampled mixed pass.
    assert forward_pass_model.prefill_tokens_of_calls() == [75, 75] + [75, 0, 300] * 3


def test_mixed_passes_are_averaged_per_pass_over_their_ranks_with_prefill():
    # Two load ticks of five two-rank workers. w0: both ranks carry prefill
    # (1 request of 200 tokens, 3 requests of 400 tokens); w1: one rank
    # carries 4 requests of 600 tokens; w2 and w3 decode only. Each rank
    # counts the kind of its pass after the first tick. w4: rank 0 decodes,
    # rank 1 only prefills, so the step is mixed for the worker, but rank 0
    # counts it as decode-only and rank 1 does not count it.
    def tick(n: int) -> list[list[ForwardPassMetrics]]:
        mixed, clean = (0, n), (n, 0)
        prefill_only = _pass(
            "w4",
            decode=0,
            prefill_tokens=500,
            prefill_requests=1,
            dp_rank=1,
            counts=(0, 0),
        )
        return [
            [
                _pass("w0", prefill_tokens=200, prefill_requests=1, counts=mixed),
                _pass(
                    "w0",
                    prefill_tokens=400,
                    prefill_requests=3,
                    dp_rank=1,
                    counts=mixed,
                ),
            ],
            [
                _pass("w1", prefill_tokens=600, prefill_requests=4, counts=mixed),
                _clean("w1", dp_rank=1, counts=clean),
            ],
            [_clean("w2", counts=clean), _clean("w2", dp_rank=1, counts=clean)],
            [_clean("w3", counts=clean), _clean("w3", dp_rank=1, counts=clean)],
            [_clean("w4", counts=clean), prefill_only],
        ]

    query = [_pass("q", decode=5, dp_rank=rank) for rank in (0, 1)]
    model, _ = _model(attention_dp_size=2)
    _load_tick(model, tick(0))
    _load_tick(model, tick(1))

    # The prefill of a mixed pass is the mean over its ranks with prefill,
    # (2 requests, 300 tokens), (4, 600) and (1, 500), then the mean over the
    # passes: (7/3, 1400/3), which rounds up to (3, 467).
    assert model._pass_mix.prefill_of_mixed_pass() == (3, 467)

    # Per-rank counts cannot show which steps the ranks shared, so workers
    # with several ranks add none and the estimate is the default one.
    worst_case = model.get_scheduled_decode_itl(query)
    assert worst_case is not None
    assert model.get_scheduled_decode_itl(query, expected=True) == worst_case


def test_pass_mix_is_sampled_per_worker():
    # Two two-rank workers whose ranks arrive as separate iterations: w0 ran
    # a mixed pass (prefill on one rank), w1 a decode-only one.
    def tick(n: int) -> list[list[ForwardPassMetrics]]:
        return [
            [_pass("w0", prefill_tokens=300, prefill_requests=2, counts=(0, n))],
            [_clean("w0", dp_rank=1, counts=(n, 0))],
            [_clean("w1", counts=(n, 0))],
            [_clean("w1", dp_rank=1, counts=(n, 0))],
        ]

    model, _ = _model()
    _load_tick(model, tick(0))
    _load_tick(model, tick(1))

    # One of two worker passes is mixed, not one of the four rank rows.
    assert [entry.mixed_passes for entry in model._pass_mix._pass_mix] == [1, 1]
    # The workers have two ranks each, so they add no counts and the
    # estimate is the default one.
    assert model.get_scheduled_decode_itl(QUERY, expected=True) == (
        model.get_scheduled_decode_itl(QUERY)
    )


def test_expected_itl_is_the_mean_over_counted_passes_not_sampled_ones():
    # One worker. Each load tick samples a mixed pass (300 prefill tokens),
    # but between the ticks the worker counted 30 decode-only passes and 10
    # mixed ones. The fit prices them at 10 ms and 45 ms.
    model, _ = _model()
    for counts in [(0, 0), (30, 10)]:
        _load_tick(
            model,
            [[_pass("w0", prefill_tokens=300, prefill_requests=2, counts=counts)]],
        )

    expected = model.get_scheduled_decode_itl(QUERY, expected=True)

    # The mean inter-token latency over those 40 passes.
    actual_mean_s = (30 * 0.010 + 10 * 0.045) / 40
    assert expected == pytest.approx(actual_mean_s, rel=1e-9)


def test_counts_continue_across_heartbeats_and_restart_after_a_drop():
    model, _ = _model()
    mixed = _pass("w0", prefill_tokens=300, prefill_requests=2, counts=(0, 0))
    _load_tick(model, [[mixed]])

    # The latest frame is a heartbeat; its totals still count the passes.
    heartbeat = ForwardPassMetrics(
        worker_id="w0", num_decode_only_passes=3, num_mixed_passes=1
    )
    _load_tick(model, [[heartbeat]])
    assert model.get_scheduled_decode_itl(QUERY, expected=True) == pytest.approx(
        _mean(0.25, 0.010, 0.045)
    )

    # A lower total: the publisher restarted. That tick only sets a baseline,
    # although its other total rose.
    _load_tick(model, [[_clean("w0", counts=(1, 4))]])
    assert model.get_scheduled_decode_itl(QUERY, expected=True) == pytest.approx(
        _mean(0.25, 0.010, 0.045)
    )
    _load_tick(model, [[_clean("w0", counts=(2, 7))]])
    assert model.get_scheduled_decode_itl(QUERY, expected=True) == pytest.approx(
        _mean(0.5, 0.010, 0.045)
    )


def test_no_counted_decode_pass_falls_back_to_the_default_estimate():
    never_tuned, _ = _model()
    only_prefill, forward_pass_model = _model()
    _load_tick(
        only_prefill,
        [[_pass("w0", decode=0, prefill_tokens=400, prefill_requests=1)]],
    )

    assert never_tuned.get_scheduled_decode_itl(QUERY, expected=True) == pytest.approx(
        0.010
    )
    # Worst case: a pass with the typical prefill (400 tokens).
    assert only_prefill.get_scheduled_decode_itl(QUERY, expected=True) == (
        pytest.approx(0.055)
    )
    assert forward_pass_model.prefill_tokens_of_calls() == [400]

    # Frames without counts (older workers, SGLang), and counts that have
    # not moved since the previous tick, give the default estimate too.
    mixed = _pass("w0", prefill_tokens=300, prefill_requests=2)
    uncounted, _ = _model()
    _load_tick(uncounted, [[mixed]] + [[_clean(f"w{i}")] for i in (1, 2, 3)])
    unchanged, _ = _model()
    still = _pass("w0", prefill_tokens=300, prefill_requests=2, counts=(5, 2))
    for _tick in range(2):
        _load_tick(unchanged, [[still]] + [[_clean(f"w{i}")] for i in (1, 2, 3)])
    # The default estimate: a pass with the average prefill (75 tokens).
    for model in (uncounted, unchanged):
        assert model.get_scheduled_decode_itl(QUERY, expected=True) == (
            pytest.approx(0.0225)
        )


def test_a_fit_without_a_pass_duration_falls_back_to_the_default_estimate():
    # One mixed pass in four. The first fit is zero for a pass without
    # prefill, the second has no answer above 30 ms (the mixed pass), the
    # third is zero there. The wall times the passes report do not stand in
    # for the fit: they do not follow the decode batch of the query.
    def tick(n: int) -> list[list[ForwardPassMetrics]]:
        mixed = _pass(
            "w0", prefill_tokens=300, prefill_requests=2, wall_ms=45.0, counts=(0, n)
        )
        return [[mixed]] + [
            [_clean(f"w{i}", wall_ms=12.0, counts=(n, 0))] for i in (1, 2, 3)
        ]

    no_decode_only, _ = _model(lambda ranks: _fit_ms(ranks) - 10.0)
    no_mixed, _ = _model(lambda ranks: None if _fit_ms(ranks) > 30 else _fit_ms(ranks))
    zero_mixed, _ = _model(lambda ranks: 0.0 if _fit_ms(ranks) > 30 else _fit_ms(ranks))
    models = ((no_decode_only, 0.0125), (no_mixed, 0.0225), (zero_mixed, 0.0225))

    for model, default_s in models:
        _load_tick(model, tick(0))
        _load_tick(model, tick(1))
        # The default estimate: a pass with the average prefill (75 tokens).
        assert model.get_scheduled_decode_itl(QUERY) == pytest.approx(default_s)
        assert model.get_scheduled_decode_itl(QUERY, expected=True) == (
            pytest.approx(default_s)
        )


def _config(**fields: Any) -> PlannerConfig:
    role = dict(worker_type="aggregated", model="m", system="s", backend="vllm")
    settings = dict(mode="agg", optimization_target="sla", itl_ms=50.0)
    return PlannerConfig.model_validate(dict(settings, ais_perf_model=[role], **fields))


def test_only_a_load_tick_samples_the_pass_mix(monkeypatch):
    monkeypatch.setattr(
        engine_query.AISForwardPassPerfModel,
        "best_available",
        staticmethod(lambda ais_config: _FakeForwardPassModel(_fit_ms)),
    )
    limits = dict(max_num_batched_tokens=8192, max_kv_tokens=1_000_000)
    model = PlannerEnginePerfModel(
        worker_type="aggregated",
        config=_config(load_agg_itl_estimate="expected"),
        capabilities=EngineCapabilities(max_num_seqs=64, **limits),
    )

    def estimate(expected: bool) -> Optional[float]:
        return model.estimate_scheduled_decode_itl(
            QUERY, add_next_request=False, expected=expected
        )

    # The benchmark calibrates the fit. It never contributes a prefill to
    # the decode workload, including after the fit is rebuilt and replayed.
    model.load_benchmark_fpms(
        [_pass("benchmark", prefill_tokens=8192, prefill_requests=1)]
    )
    assert estimate(False) == pytest.approx(0.010)

    # Four load ticks of one worker, the first one a mixed pass. Since the
    # first tick the worker counted three decode-only passes and one mixed.
    mixed = _pass("w0", prefill_tokens=300, prefill_requests=2, counts=(0, 0))
    counts = [(1, 0), (2, 0), (3, 1)]
    for latest in [mixed] + [_clean("w0", counts=c) for c in counts]:
        model.add_observations({("w0", 0): latest})
    assert estimate(False) == pytest.approx(0.0225)
    assert estimate(True) == pytest.approx(_mean(0.25, 0.010, 0.045))

    # A changed engine limit rebuilds the model, which is tuned with the four
    # ticks in one call. That call is not a load tick: the estimate is the
    # default one until two load ticks count a pass between them.
    model.update_capabilities(EngineCapabilities(max_num_seqs=128, **limits))
    assert estimate(True) == estimate(False) == pytest.approx(0.0225)
    model.add_observations({("w0", 0): _clean("w0", counts=(4, 1))})
    assert estimate(True) == estimate(False)
    model.add_observations({("w0", 0): _clean("w0", counts=(5, 1))})
    assert estimate(True) == pytest.approx(0.010)


class _FakeEngineModel:
    def __init__(self) -> None:
        self.decode_itl_kwargs: list[dict[str, Any]] = []

    def diagnostics(self) -> dict[str, Any]:
        return {"source": "fake", "readiness": "ready"}

    def get_scheduled_decode_itl(self, fpms: Any, **kwargs: Any) -> float:
        self.decode_itl_kwargs.append(kwargs)
        return 0.02


@pytest.mark.parametrize(
    ("config", "kwargs"),
    [
        # The default estimate: the engine model gets no keyword at all.
        ({}, [{}, {}]),
        # Consolidation (2 -> 1 workers) doubles the share of mixed passes.
        (
            {"load_agg_itl_estimate": "expected"},
            [{"expected": True, "prefill_share_scale": s} for s in (1.0, 2.0)],
        ),
    ],
)
def test_agg_decode_scaling_asks_for_the_configured_estimate(
    monkeypatch, config, kwargs
):
    engine_model = _FakeEngineModel()
    monkeypatch.setattr(
        ais_adapter.AISCoreEnginePerfModel,
        "best_available",
        classmethod(lambda cls, **kwargs: engine_model),
    )
    state = PlannerScalingState(
        _config(**config),
        WorkerCapabilities(decode=EngineCapabilities(max_num_batched_tokens=8192)),
    )
    state.observe_worker_counts(WorkerCounts(ready_num_decode=2))

    state._agg_decode_scaling({("w0", 0): _clean("w0")}, 2)

    # The current-load estimate and the post-consolidation one.
    assert engine_model.decode_itl_kwargs == kwargs
    assert state.diagnostics().estimated_itl_ms == pytest.approx(20.0)
