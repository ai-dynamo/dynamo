# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ``load_agg_itl_estimate="expected"``: the expected
decode-pass duration of an aggregated engine and its fallback rules.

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
from dynamo.planner.config.planner_config import AISPerfModelSpec, PlannerConfig
from dynamo.planner.core.perf_model import ais_adapter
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
    return 10.0 + 0.1 * metrics_by_rank[0]["scheduled_requests"]["sum_prefill_tokens"]


def _fit_without(unusable_ms: Optional[float]) -> Estimate:
    """The fit, clamped at zero where it would answer ``unusable_ms``;
    ``None`` is a fit that is not ready at all."""
    if unusable_ms is None:
        return lambda metrics_by_rank: None
    return lambda metrics_by_rank: (
        0.0 if _fit_ms(metrics_by_rank) == unusable_ms else _fit_ms(metrics_by_rank)
    )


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
    estimate: Estimate = _fit_ms,
    *,
    worker_type: str = "aggregated",
    attention_dp_size: int = 1,
) -> tuple[AISCoreEnginePerfModel, _FakeForwardPassModel]:
    forward_pass_model = _FakeForwardPassModel(estimate)
    model = AISCoreEnginePerfModel(
        model=forward_pass_model,
        worker_type=worker_type,  # type: ignore[arg-type]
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


def _mixed(worker: str, wall_ms: float = 45.0, **kw: Any) -> ForwardPassMetrics:
    """A decode pass that also carried 2 prefill requests of 300 tokens."""
    return _pass(worker, prefill_tokens=300, prefill_requests=2, wall_ms=wall_ms, **kw)


def _clean(worker: str, wall_ms: float = 12.0, **kw: Any) -> ForwardPassMetrics:
    return _pass(worker, wall_ms=wall_ms, **kw)


def _one_in_four(
    clean_wall_ms: float = 12.0, mixed_wall_ms: float = 45.0
) -> list[list[ForwardPassMetrics]]:
    """One load tick of four workers: one mixed pass, three decode-only."""
    return [[_mixed("w0", mixed_wall_ms)]] + [
        [_clean(f"w{i}", clean_wall_ms)] for i in (1, 2, 3)
    ]


QUERY = [_pass("q", decode=5)]
# The default estimate after ``_one_in_four``: a pass with the average
# prefill (1 request, 75 tokens).
WORST_CASE_S = 0.0175


def _harmonic(share: float, decode_only_s: float, mixed_s: float) -> float:
    return 1.0 / ((1.0 - share) / decode_only_s + share / mixed_s)


def test_expected_itl_weights_decode_only_and_mixed_passes_by_time_share():
    model, forward_pass_model = _model()
    model.tune_with_fpms(_one_in_four())

    worst_case = model.get_scheduled_decode_itl(QUERY)
    not_expected = model.get_scheduled_decode_itl(QUERY, expected=False)
    expected = model.get_scheduled_decode_itl(QUERY, expected=True)

    assert worst_case == not_expected == pytest.approx(WORST_CASE_S)
    # Share 1/4, 10 ms decode-only, 40 ms with the prefill of a mixed pass.
    assert expected == pytest.approx(_harmonic(0.25, 0.010, 0.040))
    assert expected == pytest.approx(0.012308, abs=1e-6)
    # One query of the fit per default estimate; the expected one adds a pass
    # without prefill and one with the prefill of the sampled mixed pass.
    assert forward_pass_model.prefill_tokens_of_calls() == [75, 75, 75, 0, 300]


def test_mixed_passes_are_averaged_per_pass_over_their_ranks_with_prefill():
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
    sampled, _ = _model(_fit_without(None), attention_dp_size=2)
    sampled.tune_with_fpms(tick)

    expected = model.get_scheduled_decode_itl(query, expected=True)

    # The prefill of a mixed pass is the mean over its ranks with prefill,
    # (2 requests, 300 tokens) and (4, 600), then the mean over the passes:
    # (3, 450), which the fit prices at 55 ms.
    mixed = forward_pass_model.estimate_calls[-1][0]["scheduled_requests"]
    assert (mixed["num_prefill_requests"], mixed["sum_prefill_tokens"]) == (3, 450)
    assert expected == pytest.approx(_harmonic(0.5, 0.010, 0.055))
    # Sampled durations: a pass lasts as long as its slowest rank, so 14 ms
    # decode-only and 60 ms mixed on average.
    assert sampled.get_scheduled_decode_itl(query, expected=True) == pytest.approx(
        _harmonic(0.5, 0.014, 0.060)
    )


def test_share_is_counted_per_worker_over_the_last_24_load_ticks():
    model, _ = _model()

    model.tune_with_fpms([[_mixed("w0")]])
    only_mixed = model.get_scheduled_decode_itl(QUERY, expected=True)
    for _ in range(23):
        model.tune_with_fpms([[_clean("w0")]])
    one_in_24 = model.get_scheduled_decode_itl(QUERY, expected=True)
    # The mixed tick leaves the window.
    model.tune_with_fpms([[_clean("w0")]])
    none_mixed = model.get_scheduled_decode_itl(QUERY, expected=True)

    assert only_mixed == pytest.approx(0.040)
    assert one_in_24 == pytest.approx(_harmonic(1 / 24, 0.010, 0.040))
    assert none_mixed == pytest.approx(0.010)


@pytest.mark.parametrize(
    ("scale", "share"),
    [
        (2.0, 0.5),  # consolidation: each survivor takes more prefill
        (100.0, 1.0),  # clamped
        (0.0, 0.0),
        (float("nan"), 0.25),  # unusable scale: no scaling
    ],
)
def test_prefill_share_scale(scale, share):
    model, _ = _model()
    model.tune_with_fpms(_one_in_four())

    expected = model.get_scheduled_decode_itl(
        QUERY, expected=True, prefill_share_scale=scale
    )

    assert expected == pytest.approx(_harmonic(share, 0.010, 0.040))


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


@pytest.mark.parametrize(
    ("unusable_fit_ms", "clean_wall_ms", "mixed_wall_ms", "estimate_s"),
    [
        # A fit that is not ready: both sampled pass durations.
        (None, 12.0, 45.0, _harmonic(0.25, 0.012, 0.045)),
        # Decode-only fit clamped at zero: the sampled decode-only duration.
        (10.0, 12.0, 45.0, _harmonic(0.25, 0.012, 0.040)),
        # Mixed fit not usable: the sampled mixed duration.
        (40.0, 12.0, 45.0, _harmonic(0.25, 0.010, 0.045)),
        # No decode-only time, or no mixed time, from the fit or the samples.
        (10.0, 0.0, 45.0, WORST_CASE_S),
        (40.0, 12.0, 0.0, WORST_CASE_S),
    ],
)
def test_sampled_pass_durations_replace_a_fit_that_is_not_usable(
    unusable_fit_ms, clean_wall_ms, mixed_wall_ms, estimate_s
):
    model, _ = _model(_fit_without(unusable_fit_ms))
    model.tune_with_fpms(_one_in_four(clean_wall_ms, mixed_wall_ms))

    expected = model.get_scheduled_decode_itl(QUERY, expected=True)

    assert expected == pytest.approx(estimate_s)
    if estimate_s == WORST_CASE_S:
        assert expected == model.get_scheduled_decode_itl(QUERY)


def test_sampled_pass_without_a_duration_is_left_out_of_the_mean():
    model, _ = _model(_fit_without(None))
    model.tune_with_fpms(_one_in_four() + [[_clean("w4", 0.0)], [_mixed("w5", 0.0)]])

    # Both count towards the share (2 of 6); the means stay 12 ms and 45 ms.
    assert model.get_scheduled_decode_itl(QUERY, expected=True) == pytest.approx(
        _harmonic(2 / 6, 0.012, 0.045)
    )


def test_rank_local_fpms_use_the_sampled_durations_instead_of_the_fits():
    # Two-rank workers without attention-DP grouping: every rank is an
    # iteration of its own that carries the whole worker's pass time. w0 ran
    # a mixed pass, w1 a decode-only one; a worker's pass lasts as long as
    # its slowest rank reports (50 ms and 20 ms).
    ranks = [
        _mixed("w0", 50.0, dp_rank=0),
        _clean("w0", 45.0, dp_rank=1),
        _clean("w1", 15.0, dp_rank=0),
        _clean("w1", 20.0, dp_rank=1),
    ]
    model, forward_pass_model = _model()
    model.tune_with_fpms([[fpm] for fpm in ranks])

    expected = model.get_scheduled_decode_itl(QUERY, expected=True)

    assert expected == pytest.approx(_harmonic(0.5, 0.020, 0.050))
    # Only the default estimate queried the fit.
    assert len(forward_pass_model.estimate_calls) == 1


class _FakeEngineModel:
    def __init__(self) -> None:
        self.decode_itl_kwargs: list[dict[str, Any]] = []

    def diagnostics(self) -> dict[str, Any]:
        return {"source": "fake", "readiness": "ready"}

    def get_scheduled_decode_itl(self, fpms: Any, **kwargs: Any) -> float:
        self.decode_itl_kwargs.append(kwargs)
        return 0.02


@pytest.mark.parametrize(
    ("worker_type", "scales"),
    # A decode engine has no mixed passes: it gets no keyword at all.
    [("aggregated", [1.0, 1.5]), ("decode", None)],
)
def test_perf_model_passes_expected_and_the_consolidation_scale(
    monkeypatch, worker_type, scales
):
    engine_model = _FakeEngineModel()
    monkeypatch.setattr(
        ais_adapter.AISCoreEnginePerfModel,
        "best_available",
        classmethod(lambda cls, **kwargs: engine_model),
    )
    role = dict(model="m", system="s", backend="vllm", attention_dp=1)
    model = PlannerEnginePerfModel(
        worker_type=worker_type,  # type: ignore[arg-type]
        config=PlannerConfig.model_construct(
            ais_perf_model=AISPerfModelSpec(
                roles={name: role for name in ("prefill", "decode", "aggregated")}
            ),
            max_num_fpm_samples=16,
            load_min_observations=5,
            fpm_sample_bucket_size=16,
            ttft_ms=500.0,
            itl_ms=50.0,
        ),
        capabilities=EngineCapabilities(),
    )

    model.estimate_scheduled_decode_itl(QUERY)
    model.estimate_scheduled_decode_itl(QUERY, decode_scale=1.5)
    model.estimate_scheduled_decode_itl(QUERY, expected=True)
    model.estimate_scheduled_decode_itl(QUERY, decode_scale=1.5, expected=True)

    with_expected = [{"expected": True, "prefill_share_scale": s} for s in scales or []]
    # Without ``expected`` the engine model gets no keyword at all.
    assert engine_model.decode_itl_kwargs == [{}, {}, *(with_expected or [{}, {}])]


class _RecordingRegression:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def query_groups(self, fpm_stats: dict) -> list[tuple[str, list]]:
        return [("all", list(fpm_stats.values()))]

    def estimate_scheduled_decode_itl(self, group: Any, **kwargs: Any) -> float:
        self.calls.append(kwargs)
        return 0.02


@pytest.mark.parametrize(
    ("config", "expected"), [({}, False), ({"load_agg_itl_estimate": "expected"}, True)]
)
def test_agg_decode_scaling_asks_for_the_configured_estimate(config, expected):
    state = PlannerScalingState(
        PlannerConfig.model_validate(
            dict(mode="agg", optimization_target="sla", itl_ms=50.0, **config)
        ),
        WorkerCapabilities(),
    )
    regression = _RecordingRegression()
    state._agg_regression = regression  # type: ignore[assignment]
    state.observe_worker_counts(WorkerCounts(ready_num_decode=2))

    state._agg_decode_scaling({("w0", 0): _clean("w0"), ("w1", 0): _clean("w1")}, 2)

    # The current-load estimate and the post-consolidation (2 -> 1) one.
    asked = {"include_queued_decode": True, "expected": expected}
    consolidated = {"decode_scale": 2.0, "include_queued_prefill_as_kv": True}
    assert regression.calls == [asked, {**asked, **consolidated}]
    assert state.diagnostics().estimated_itl_ms == pytest.approx(20.0)
