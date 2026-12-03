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
from dynamo.planner.config.planner_config import AISPerfModelSpec, PlannerConfig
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


def _mixed(worker: str, **kw: Any) -> ForwardPassMetrics:
    """A decode pass that also carried 2 prefill requests of 300 tokens."""
    return _pass(worker, prefill_tokens=300, prefill_requests=2, **kw)


def _clean(worker: str, **kw: Any) -> ForwardPassMetrics:
    return _pass(worker, **kw)


def _one_in_four() -> list[list[ForwardPassMetrics]]:
    """One load tick of four workers: one mixed pass, three decode-only."""
    return [[_mixed("w0")]] + [[_clean(f"w{i}")] for i in (1, 2, 3)]


def _load_tick(model: AISCoreEnginePerfModel, tick: list[list[Any]]) -> None:
    """One load tick: its passes tune the fit and are the pass-mix sample."""
    model.tune_with_fpms(tick)
    model.observe_load_tick(tick)


QUERY = [_pass("q", decode=5)]
# The default estimate after ``_one_in_four``: a pass with the average
# prefill (1 request, 75 tokens).
WORST_CASE_S = 0.0225


def _harmonic(share: float, decode_only_s: float, mixed_s: float) -> float:
    return 1.0 / ((1.0 - share) / decode_only_s + share / mixed_s)


# ----------------------------------------------------------------------
# The estimate
# ----------------------------------------------------------------------


def test_expected_itl_is_the_harmonic_form_over_decode_only_and_mixed_passes():
    model, forward_pass_model = _model()
    _load_tick(model, _one_in_four())

    worst_case = model.get_scheduled_decode_itl(QUERY)
    not_expected = model.get_scheduled_decode_itl(QUERY, expected=False)
    expected = model.get_scheduled_decode_itl(QUERY, expected=True)
    doubled = model.get_scheduled_decode_itl(
        QUERY, expected=True, prefill_share_scale=2.0
    )

    assert worst_case == not_expected == pytest.approx(WORST_CASE_S)
    # Share 1/4, 10 ms decode-only, 45 ms with the prefill of a mixed pass.
    assert expected == pytest.approx(_harmonic(0.25, 0.010, 0.045))
    assert expected == pytest.approx(0.012414, rel=1e-4)
    # Consolidation to half the workers doubles the share.
    assert doubled == pytest.approx(_harmonic(0.5, 0.010, 0.045))
    # One query of the fit per default estimate; an expected one adds a pass
    # without prefill and one with the prefill of the sampled mixed pass.
    assert forward_pass_model.prefill_tokens_of_calls() == [75, 75] + [75, 0, 300] * 2


def test_mixed_pass_uses_the_prefill_the_rank_has_scheduled():
    model, forward_pass_model = _model()
    _load_tick(model, _one_in_four())
    query = [_pass("q", decode=5, prefill_tokens=500, prefill_requests=1)]

    expected = model.get_scheduled_decode_itl(query, expected=True)

    # T_mixed keeps the 500 scheduled tokens (65 ms), T_decode_only drops them.
    assert expected == pytest.approx(_harmonic(0.25, 0.010, 0.065))
    assert forward_pass_model.prefill_tokens_of_calls() == [500, 0, 500]


def test_mixed_passes_are_averaged_per_pass_over_their_ranks_with_prefill():
    # One load tick of four two-rank workers. w0: both ranks carry prefill
    # (1 request of 200 tokens, 3 requests of 400 tokens); w1: one rank
    # carries 4 requests of 600 tokens; w2 and w3 decode only.
    tick = [
        [
            _pass("w0", prefill_tokens=200, prefill_requests=1),
            _pass("w0", prefill_tokens=400, prefill_requests=3, dp_rank=1),
        ],
        [
            _pass("w1", prefill_tokens=600, prefill_requests=4),
            _clean("w1", dp_rank=1),
        ],
        [_clean("w2"), _clean("w2", dp_rank=1)],
        [_clean("w3"), _clean("w3", dp_rank=1)],
    ]
    query = [_pass("q", decode=5, dp_rank=rank) for rank in (0, 1)]
    model, forward_pass_model = _model(attention_dp_size=2)
    _load_tick(model, tick)

    expected = model.get_scheduled_decode_itl(query, expected=True)

    # The prefill of a mixed pass is the mean over its ranks with prefill,
    # (2 requests, 300 tokens) and (4, 600), then the mean over the passes:
    # (3, 450), which the fit prices at 60 ms.
    mixed = forward_pass_model.estimate_calls[-1][0]["scheduled_requests"]
    assert (mixed["num_prefill_requests"], mixed["sum_prefill_tokens"]) == (3, 450)
    assert expected == pytest.approx(_harmonic(0.5, 0.010, 0.060))


def test_share_is_counted_per_worker_over_the_window(monkeypatch):
    # The window is 24 load ticks; two keep the test short.
    monkeypatch.setattr(engine_query, "_PASS_MIX_WINDOW_TICKS", 2)
    model, _ = _model()

    _load_tick(model, [[_mixed("w0")]])
    only_mixed = model.get_scheduled_decode_itl(QUERY, expected=True)
    _load_tick(model, [[_clean("w0")]])
    half = model.get_scheduled_decode_itl(QUERY, expected=True)
    # The mixed tick leaves the two-tick window.
    _load_tick(model, [[_clean("w0")]])
    none_mixed = model.get_scheduled_decode_itl(QUERY, expected=True)

    assert only_mixed == pytest.approx(0.045)
    assert half == pytest.approx(_harmonic(0.5, 0.010, 0.045))
    assert none_mixed == pytest.approx(0.010)


def test_passes_without_decode_do_not_count_towards_the_share():
    model, _ = _model()
    # A pure-prefill pass and an idle one next to one mixed and one clean pass.
    _load_tick(
        model,
        [
            [_pass("w0", decode=0, prefill_tokens=900, prefill_requests=3)],
            [_pass("w1", decode=0)],
            [_mixed("w2")],
            [_clean("w3")],
        ],
    )

    expected = model.get_scheduled_decode_itl(QUERY, expected=True)

    assert expected == pytest.approx(_harmonic(0.5, 0.010, 0.045))


@pytest.mark.parametrize(
    ("scale", "share"),
    [
        (1.0, 0.25),
        (2.0, 0.5),  # consolidation: each survivor takes more prefill
        (100.0, 1.0),  # clamped
        (0.0, 0.0),
        (-3.0, 0.0),
        (float("nan"), 0.25),  # unusable scale: no scaling
        (float("inf"), 0.25),
    ],
)
def test_prefill_share_scale(scale, share):
    model, _ = _model()
    _load_tick(model, _one_in_four())

    expected = model.get_scheduled_decode_itl(
        QUERY, expected=True, prefill_share_scale=scale
    )

    assert expected == pytest.approx(_harmonic(share, 0.010, 0.045))


@pytest.mark.parametrize("attention_dp_size", [1, 2])
def test_pass_mix_is_sampled_per_worker(attention_dp_size):
    # Two-rank workers: w0 ran a mixed pass (prefill on one rank), w1 a
    # decode-only one. One of two worker passes is mixed, whether the model
    # groups the ranks of a worker (attention_dp 2) or gets one iteration per
    # rank (attention_dp 1).
    workers = [
        [_mixed("w0", dp_rank=0), _clean("w0", dp_rank=1)],
        [_clean("w1", dp_rank=0), _clean("w1", dp_rank=1)],
    ]
    grouped = attention_dp_size == 2
    model, forward_pass_model = _model(attention_dp_size=attention_dp_size)
    _load_tick(
        model, workers if grouped else [[fpm] for ranks in workers for fpm in ranks]
    )
    query = [_pass("q", decode=5, dp_rank=rank) for rank in range(attention_dp_size)]

    expected = model.get_scheduled_decode_itl(query, expected=True)

    # The fits (10 ms and 45 ms) at a share of one half, not one of the four
    # rank rows.
    assert expected == pytest.approx(_harmonic(0.5, 0.010, 0.045))
    assert len(forward_pass_model.estimate_calls) == 3


# ----------------------------------------------------------------------
# Fallbacks
# ----------------------------------------------------------------------


def test_no_sampled_decode_pass_falls_back_to_the_default_estimate():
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


def test_tuning_alone_does_not_sample_the_pass_mix():
    # Passes that only tune the fit (bootstrap FPMs, the history replayed
    # into a rebuilt model) are no load tick: the estimate stays the default.
    model, _ = _model()
    model.tune_with_fpms(_one_in_four())

    assert model.get_scheduled_decode_itl(QUERY, expected=True) == pytest.approx(
        WORST_CASE_S
    )


def test_a_fit_without_a_pass_duration_falls_back_to_the_default_estimate():
    # One mixed pass in four. The first fit is zero for a pass without
    # prefill, the second has no answer above 30 ms (the mixed pass). The
    # wall times the passes report do not stand in for the fit: they do not
    # follow the decode batch of the query.
    mixed = _pass("w0", prefill_tokens=300, prefill_requests=2, wall_ms=45.0)
    tick = [[mixed]] + [[_clean(f"w{i}", wall_ms=12.0)] for i in (1, 2, 3)]
    no_decode_only, _ = _model(lambda ranks: _fit_ms(ranks) - 10.0)
    no_mixed, _ = _model(lambda ranks: None if _fit_ms(ranks) > 30 else _fit_ms(ranks))

    for model, default_s in ((no_decode_only, 0.0125), (no_mixed, 0.0225)):
        _load_tick(model, tick)
        # The default estimate: a pass with the average prefill (75 tokens).
        assert model.get_scheduled_decode_itl(QUERY) == pytest.approx(default_s)
        assert model.get_scheduled_decode_itl(QUERY, expected=True) == (
            pytest.approx(default_s)
        )


def test_fit_that_is_not_ready_stays_unavailable():
    model, _ = _model(lambda ranks: None)
    _load_tick(model, [[_mixed("w0", wall_ms=45.0)], [_clean("w1", wall_ms=12.0)]])

    assert model.get_scheduled_decode_itl(QUERY) is None
    assert model.get_scheduled_decode_itl(QUERY, expected=True) is None


@pytest.mark.parametrize(
    ("worker_type", "estimate_s"), [("decode", 0.010), ("prefill", None)]
)
def test_expected_only_applies_to_aggregated_engines(worker_type, estimate_s):
    model, forward_pass_model = _model(worker_type=worker_type)
    _load_tick(model, _one_in_four())

    expected = model.get_scheduled_decode_itl(QUERY, expected=True)

    assert expected == (None if estimate_s is None else pytest.approx(estimate_s))
    assert expected == model.get_scheduled_decode_itl(QUERY)
    # One query of the fit per estimate of a decode engine, never with prefill.
    assert forward_pass_model.prefill_tokens_of_calls() == (
        [] if estimate_s is None else [0, 0]
    )


def _config(**fields: Any) -> PlannerConfig:
    role = dict(model="m", system="s", backend="vllm")
    settings = dict(mode="agg", optimization_target="sla", itl_ms=50.0)
    return PlannerConfig.model_validate(
        dict(settings, ais_perf_model={"roles": {"aggregated": role}}, **fields)
    )


@pytest.mark.parametrize("estimate_field", ["expected", "worst_case"])
def test_only_a_load_tick_samples_the_pass_mix(monkeypatch, estimate_field):
    # The planner's perf model over the fake fit.
    monkeypatch.setattr(
        engine_query.AISForwardPassPerfModel,
        "best_available",
        staticmethod(lambda ais_config: _FakeForwardPassModel(_fit_ms)),
    )
    limits = dict(max_num_batched_tokens=8192, max_kv_tokens=1_000_000)
    model = PlannerEnginePerfModel(
        worker_type="aggregated",
        config=_config(load_agg_itl_estimate=estimate_field),
        capabilities=EngineCapabilities(max_num_seqs=64, **limits),
    )

    def estimate(expected: bool) -> Optional[float]:
        return model.estimate_scheduled_decode_itl(
            QUERY, add_next_request=False, expected=expected
        )

    # Four load ticks of one worker, the first one a mixed pass.
    for latest in [_mixed("w0")] + [_clean("w0")] * 3:
        model.add_observations({("w0", 0): latest})
    if estimate_field == "worst_case":
        # Nothing is sampled under the default estimate.
        assert estimate(True) == estimate(False) == pytest.approx(WORST_CASE_S)
        return
    assert estimate(True) == pytest.approx(_harmonic(0.25, 0.010, 0.045))

    # A changed engine limit rebuilds the model, which is tuned with the four
    # ticks in one call. That call is not a load tick: the estimate is the
    # default one until the next load tick samples a pass.
    model.update_capabilities(EngineCapabilities(max_num_seqs=128, **limits))
    assert estimate(True) == estimate(False) == pytest.approx(WORST_CASE_S)
    model.add_observations({("w0", 0): _clean("w0")})
    assert estimate(True) == pytest.approx(0.010)


# ----------------------------------------------------------------------
# Planner perf model and load scaling wiring
# ----------------------------------------------------------------------


class _FakeEngineModel:
    def __init__(self) -> None:
        self.decode_itl_kwargs: list[dict[str, Any]] = []

    def diagnostics(self) -> dict[str, Any]:
        return {"source": "fake", "readiness": "ready"}

    def get_scheduled_decode_itl(self, fpms: Any, **kwargs: Any) -> float:
        self.decode_itl_kwargs.append(kwargs)
        return 0.02


@pytest.mark.parametrize(
    ("worker_type", "expected_kwargs"),
    [
        (
            "aggregated",
            [
                {"expected": True, "prefill_share_scale": 1.0},
                {"expected": True, "prefill_share_scale": 1.5},
            ],
        ),
        ("decode", [{}, {}]),  # a decode engine has no mixed passes
    ],
)
def test_perf_model_passes_expected_and_the_consolidation_scale(
    monkeypatch, worker_type, expected_kwargs
):
    engine_model = _FakeEngineModel()
    monkeypatch.setattr(
        ais_adapter.AISCoreEnginePerfModel,
        "best_available",
        classmethod(lambda cls, **kwargs: engine_model),
    )
    role = {
        "model": "Qwen/Qwen3-0.6B",
        "system": "h200_sxm",
        "backend": "vllm",
        "attention_dp": 1,
    }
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

    # Without ``expected`` the engine model is called as it always was.
    assert engine_model.decode_itl_kwargs == [{}, {}, *expected_kwargs]


class _RecordingRegression:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def query_groups(self, fpm_stats: dict) -> list[tuple[str, list]]:
        return [("all", list(fpm_stats.values()))]

    def estimate_scheduled_decode_itl(self, group: Any, **kwargs: Any) -> float:
        self.calls.append(kwargs)
        return 0.02


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ({}, False),
        ({"load_agg_itl_estimate": "expected"}, True),
    ],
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
    assert regression.calls == [
        {"include_queued_decode": True, "expected": expected},
        {
            "decode_scale": 2.0,
            "include_queued_decode": True,
            "include_queued_prefill_as_kv": True,
            "expected": expected,
        },
    ]
    assert state.diagnostics().estimated_itl_ms == pytest.approx(20.0)
