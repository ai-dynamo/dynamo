# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ``load_agg_itl_estimate="expected"``: the expected
decode-pass duration of an aggregated engine and its fallback.

With ``s`` the sampled share of decode passes that also carried prefill
(a time share), the estimate is ``1 / ((1 - s) / T_decode_only + s /
T_mixed)``. The forward-pass model is a fake whose fit is 10 ms for a pass
without prefill plus 0.1 ms per prefill token.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import pytest

from dynamo.common.forward_pass_metrics import (
    ForwardPassMetrics,
    ScheduledRequestMetrics,
)
from dynamo.planner.config.planner_config import PlannerConfig
from dynamo.planner.core.perf_model import ais_adapter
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
    return 10.0 + 0.1 * metrics_by_rank[0]["scheduled_requests"]["sum_prefill_tokens"]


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
) -> ForwardPassMetrics:
    return ForwardPassMetrics(
        worker_id=worker,
        dp_rank=dp_rank,
        wall_time=wall_ms / 1000.0,
        scheduled_requests=ScheduledRequestMetrics(
            num_prefill_requests=prefill_requests,
            sum_prefill_tokens=prefill_tokens,
            num_decode_requests=decode,
            sum_decode_kv_tokens=1000 * decode,
        ),
    )


def _clean(worker: str, wall_ms: float = 12.0, **kw: Any) -> ForwardPassMetrics:
    return _pass(worker, wall_ms=wall_ms, **kw)


QUERY = [_pass("q", decode=5)]


def _harmonic(share: float, decode_only_s: float, mixed_s: float) -> float:
    return 1.0 / ((1.0 - share) / decode_only_s + share / mixed_s)


def test_expected_itl_weights_decode_only_and_mixed_passes_by_time_share():
    model, forward_pass_model = _model()
    # One load tick of four workers: one decode pass that also carried 2
    # prefill requests of 300 tokens, three decode-only passes.
    mixed = _pass("w0", prefill_tokens=300, prefill_requests=2, wall_ms=45.0)
    model.tune_with_fpms([[mixed]] + [[_clean(f"w{i}")] for i in (1, 2, 3)])

    worst_case = model.get_scheduled_decode_itl(QUERY)
    not_expected = model.get_scheduled_decode_itl(QUERY, expected=False)
    expected = model.get_scheduled_decode_itl(QUERY, expected=True)
    doubled = model.get_scheduled_decode_itl(
        QUERY, expected=True, prefill_share_scale=2.0
    )

    # The default estimate: a pass with the average prefill (1 request, 75
    # tokens).
    assert worst_case == not_expected == pytest.approx(0.0175)
    # Share 1/4, 10 ms decode-only, 40 ms with the prefill of a mixed pass.
    assert expected == pytest.approx(_harmonic(0.25, 0.010, 0.040))
    assert expected == pytest.approx(0.012308, abs=1e-6)
    # Consolidation to half the workers doubles the share.
    assert doubled == pytest.approx(_harmonic(0.5, 0.010, 0.040))
    # One query of the fit per default estimate; an expected one adds a pass
    # without prefill and one with the prefill of the sampled mixed pass.
    assert forward_pass_model.prefill_tokens_of_calls() == [75, 75] + [75, 0, 300] * 2


@pytest.mark.parametrize("no_fit", [None, 0.0])
def test_mixed_passes_are_averaged_per_pass_over_their_ranks_with_prefill(no_fit):
    # One load tick of four two-rank workers. w0: both ranks carry prefill
    # (1 request of 200 tokens, 3 requests of 400 tokens); w1: one rank
    # carries 4 requests of 600 tokens; w2 and w3 decode only.
    tick = [
        [
            _pass("w0", prefill_tokens=200, prefill_requests=1, wall_ms=45.0),
            _pass(
                "w0", prefill_tokens=400, prefill_requests=3, wall_ms=40.0, dp_rank=1
            ),
        ],
        [
            _pass("w1", prefill_tokens=600, prefill_requests=4, wall_ms=75.0),
            _clean("w1", 70.0, dp_rank=1),
        ],
        [_clean("w2", 12.0), _clean("w2", 10.0, dp_rank=1)],
        [_clean("w3", 16.0), _clean("w3", 14.0, dp_rank=1)],
    ]
    query = [_pass("q", decode=5, dp_rank=rank) for rank in (0, 1)]
    model, forward_pass_model = _model(attention_dp_size=2)
    model.tune_with_fpms(tick)
    # A fit that is not ready, or one clamped at zero: the sampled pass
    # durations take its place.
    sampled, _ = _model(lambda metrics_by_rank: no_fit, attention_dp_size=2)
    sampled.tune_with_fpms(tick)

    expected = model.get_scheduled_decode_itl(query, expected=True)

    # The prefill of a mixed pass is the mean over its ranks with prefill,
    # (2 requests, 300 tokens) and (4, 600), then the mean over the passes:
    # (3, 450), which the fit prices at 55 ms.
    mixed = forward_pass_model.estimate_calls[-1][0]["scheduled_requests"]
    assert (mixed["num_prefill_requests"], mixed["sum_prefill_tokens"]) == (3, 450)
    assert expected == pytest.approx(_harmonic(0.5, 0.010, 0.055))
    # A sampled pass lasts as long as its slowest rank: 14 ms decode-only
    # and 60 ms mixed on average.
    assert sampled.get_scheduled_decode_itl(query, expected=True) == pytest.approx(
        _harmonic(0.5, 0.014, 0.060)
    )


def test_pass_mix_is_sampled_per_worker():
    # Two two-rank workers whose ranks arrive as separate iterations: w0 ran
    # a mixed pass (prefill on one rank), w1 a decode-only one.
    model, _ = _model()
    model.tune_with_fpms(
        [
            [_pass("w0", prefill_tokens=300, prefill_requests=2, wall_ms=45.0)],
            [_clean("w0", 45.0, dp_rank=1)],
            [_clean("w1")],
            [_clean("w1", dp_rank=1)],
        ]
    )

    expected = model.get_scheduled_decode_itl(QUERY, expected=True)

    # One of two worker passes is mixed: a share of one half, not one of the
    # four rank rows.
    assert expected == pytest.approx(_harmonic(0.5, 0.010, 0.040))


def test_no_sampled_decode_pass_falls_back_to_the_default_estimate():
    never_tuned, _ = _model()
    only_prefill, forward_pass_model = _model()
    only_prefill.tune_with_fpms(
        [[_pass("w0", decode=0, prefill_tokens=400, prefill_requests=1, wall_ms=50)]]
    )

    assert never_tuned.get_scheduled_decode_itl(QUERY, expected=True) == pytest.approx(
        0.010
    )
    # Worst case: a pass with the typical prefill (400 tokens).
    assert only_prefill.get_scheduled_decode_itl(QUERY, expected=True) == (
        pytest.approx(0.050)
    )
    assert forward_pass_model.prefill_tokens_of_calls() == [400]


def test_no_usable_pass_duration_falls_back_to_the_default_estimate():
    # One mixed pass in four, no wall time reported. The first fit is zero
    # for a pass without prefill, the second has no answer above 30 ms (the
    # mixed pass): neither the fit nor a sample gives that duration.
    mixed = _pass("w0", prefill_tokens=300, prefill_requests=2)
    tick = [[mixed]] + [[_clean(f"w{i}", 0.0)] for i in (1, 2, 3)]
    no_decode_only, _ = _model(lambda ranks: _fit_ms(ranks) - 10.0)
    no_mixed, _ = _model(lambda ranks: None if _fit_ms(ranks) > 30 else _fit_ms(ranks))

    for model, default_s in ((no_decode_only, 0.0075), (no_mixed, 0.0175)):
        model.tune_with_fpms(tick)
        # The default estimate: a pass with the average prefill (75 tokens).
        assert model.get_scheduled_decode_itl(QUERY) == pytest.approx(default_s)
        assert model.get_scheduled_decode_itl(QUERY, expected=True) == (
            pytest.approx(default_s)
        )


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
    # The planner's perf model over a stand-in for the engine-query model.
    engine_model = _FakeEngineModel()
    monkeypatch.setattr(
        ais_adapter.AISCoreEnginePerfModel,
        "best_available",
        classmethod(lambda cls, **kwargs: engine_model),
    )
    role = dict(worker_type="aggregated", model="m", system="s", backend="vllm")
    settings = dict(mode="agg", optimization_target="sla", itl_ms=50.0)
    state = PlannerScalingState(
        PlannerConfig.model_validate(dict(settings, ais_perf_model=[role], **config)),
        WorkerCapabilities(decode=EngineCapabilities(max_num_batched_tokens=8192)),
    )
    state.observe_worker_counts(WorkerCounts(ready_num_decode=2))

    state._agg_decode_scaling({("w0", 0): _clean("w0")}, 2)

    # The current-load estimate and the post-consolidation one.
    assert engine_model.decode_itl_kwargs == kwargs
    assert state.diagnostics().estimated_itl_ms == pytest.approx(20.0)
