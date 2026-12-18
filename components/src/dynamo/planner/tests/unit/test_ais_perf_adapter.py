# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for Planner's AISimulate performance-model adapter."""

from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
from unittest.mock import Mock

import pytest
from aisim_core.data.fetch import HfTransport

try:
    from dynamo.common.forward_pass_metrics import (
        ForwardPassMetrics,
        QueuedRequestMetrics,
        ScheduledRequestMetrics,
    )
except ImportError:
    pytest.skip("forward_pass_metrics not available", allow_module_level=True)

from dynamo.planner.config.planner_config import AISPerfModelSpec, PlannerConfig
from dynamo.planner.core.perf_model import ais_adapter, engine_query
from dynamo.planner.core.perf_model.ais_adapter import PlannerEnginePerfModel
from dynamo.planner.core.state_machine import PlannerScalingState
from dynamo.planner.core.types import (
    EngineCapabilities,
    FpmObservations,
    WorkerCapabilities,
    WorkerCounts,
)

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.planner,
]


class _FakeEngineModel:
    def __init__(
        self,
        *,
        diagnostics,
        queued_prefill_time=None,
        capacity=None,
        tune_error=None,
        tune_fail_after=0,
    ):
        self._diagnostics = diagnostics
        self._queued_prefill_time = queued_prefill_time
        self._capacity = capacity
        self._tune_error = tune_error
        self._tune_fail_after = tune_fail_after
        self.tuned_iterations = []
        self.capacity_requests = []

    def diagnostics(self):
        return self._diagnostics

    def tune_with_fpms(self, iterations):
        if self._tune_error is not None:
            self.tuned_iterations.extend(iterations[: self._tune_fail_after])
            raise self._tune_error
        self.tuned_iterations.extend(iterations)

    def get_queued_prefill_time(self, _metrics_by_rank):
        return self._queued_prefill_time

    def find_engine_capacity_rps(self, request):
        self.capacity_requests.append(request)
        return self._capacity


class _FakeCapacity:
    def __init__(
        self,
        *,
        rps,
        itl_s=None,
        ttft_s=None,
        e2e_latency_s=None,
        eligible=True,
    ):
        self.rps = rps
        self.itl_s = itl_s
        self.ttft_s = ttft_s
        self.e2e_latency_s = e2e_latency_s
        self.eligible = eligible


def _install_fake_engine(fake_engine_factory, fake_model: _FakeEngineModel) -> None:
    fake_engine_factory.next_model = fake_model
    fake_engine_factory.last_kwargs = None


def _config(
    *,
    dp: int = 1,
    min_observations: int = 5,
    speculative_nextn: int = 0,
) -> PlannerConfig:
    return PlannerConfig.model_construct(
        ais_perf_model=AISPerfModelSpec(
            roles={
                role: {
                    "model": "Qwen/Qwen3-0.6B",
                    "system": "h200_sxm",
                    "backend": "vllm",
                    "attention_dp": dp,
                }
                for role in ("prefill", "decode", "aggregated")
            },
        ),
        max_num_fpm_samples=16,
        load_min_observations=min_observations,
        fpm_sample_bucket_size=16,
        ttft_ms=500.0,
        itl_ms=50.0,
        speculative_nextn=speculative_nextn,
    )


def _caps(*, speculative_nextn: int | None = None) -> EngineCapabilities:
    return EngineCapabilities(
        max_num_batched_tokens=1024,
        max_num_seqs=128,
        max_kv_tokens=100_000,
        kv_cache_block_size=16,
        speculative_nextn=speculative_nextn,
    )


def _prefill_fpm(
    *,
    scheduled_tokens: int = 0,
    queued_tokens: int = 0,
    wall_time: float = 0.01,
) -> ForwardPassMetrics:
    return ForwardPassMetrics(
        worker_id="w0",
        dp_rank=0,
        wall_time=wall_time,
        scheduled_requests=ScheduledRequestMetrics(
            num_prefill_requests=1 if scheduled_tokens else 0,
            sum_prefill_tokens=scheduled_tokens,
        ),
        queued_requests=QueuedRequestMetrics(
            num_prefill_requests=1 if queued_tokens else 0,
            sum_prefill_tokens=queued_tokens,
        ),
    )


def _decode_fpm(
    *,
    worker_id: str = "w0",
    requests: int = 1,
    kv_tokens: int = 128,
    wall_time: float = 0.01,
    dp_rank: int = 0,
) -> ForwardPassMetrics:
    return ForwardPassMetrics(
        worker_id=worker_id,
        dp_rank=dp_rank,
        wall_time=wall_time,
        scheduled_requests=ScheduledRequestMetrics(
            num_decode_requests=requests,
            sum_decode_kv_tokens=kv_tokens,
        ),
    )


def test_benchmark_tunes_ais_without_seeding_next_prefill(fake_engine_factory):
    fake = _FakeEngineModel(
        diagnostics={"source": "aic", "readiness": "ready"},
        queued_prefill_time=0.125,
    )
    _install_fake_engine(fake_engine_factory, fake)
    model = PlannerEnginePerfModel(
        worker_type="prefill", config=_config(), capabilities=_caps()
    )
    benchmark = _prefill_fpm(scheduled_tokens=8192)
    model.load_benchmark_fpms([benchmark])
    queued = [_prefill_fpm(queued_tokens=4096)]

    assert fake.tuned_iterations == [[benchmark]]
    assert model.has_sufficient_data()
    assert (
        model.estimate_queued_prefill_time(queued, max_num_batched_tokens=1024) is None
    )
    assert model.estimate_queued_prefill_time(
        queued, max_num_batched_tokens=1024, add_next_request=False
    ) == pytest.approx(0.125)

    model.add_observations({("w0", 0): _prefill_fpm(scheduled_tokens=512)})
    assert model.avg_isl == pytest.approx(512.0)
    assert model.estimate_queued_prefill_time(
        queued, max_num_batched_tokens=1024, queue_scale=0.0
    ) == pytest.approx(0.125)


@pytest.mark.parametrize("mode", ["prefill", "agg"])
def test_cold_ttft_does_not_authorize_scale_down(fake_engine_factory, mode):
    class LowLatencyModel(_FakeEngineModel):
        def get_scheduled_decode_itl(self, _metrics_by_rank):
            return 0.001

    _install_fake_engine(
        fake_engine_factory,
        LowLatencyModel(
            diagnostics={"source": "aic", "readiness": "ready"},
            queued_prefill_time=0.001,
        ),
    )
    config = _config().model_copy(
        update={
            "mode": mode,
            "optimization_target": "sla",
            "enable_load_scaling": True,
            "enable_throughput_scaling": False,
        }
    )
    state = PlannerScalingState(
        config, WorkerCapabilities(prefill=_caps(), decode=_caps())
    )
    model = state._agg_regression if mode == "agg" else state._prefill_regression
    model.load_benchmark_fpms([_prefill_fpm(scheduled_tokens=8192)])
    state.observe_worker_counts(WorkerCounts(ready_num_prefill=2, ready_num_decode=2))
    active = {
        ("w0", 0): _prefill_fpm(queued_tokens=256),
        ("w1", 0): _decode_fpm(worker_id="w1"),
    }
    observations = FpmObservations(prefill=active, decode=active)

    assert state.advance_load(observations) is None

    model.add_observations({("w0", 0): _prefill_fpm(scheduled_tokens=512)})
    decision = state.advance_load(observations)
    assert decision is not None
    assert (decision.num_decode if mode == "agg" else decision.num_prefill) == 1


def test_ais_diagnostics_gate_sufficient_data(fake_engine_factory):
    fake = _FakeEngineModel(
        diagnostics={
            "source": "fallback_regression",
            "readiness": "insufficient_data",
            "retained_observations": 0,
            "correction_ready_buckets": 0,
            "last_warning": None,
        }
    )
    _install_fake_engine(fake_engine_factory, fake)
    model = PlannerEnginePerfModel(
        worker_type="prefill",
        config=_config(),
        capabilities=_caps(),
    )

    assert not model.has_sufficient_data()

    fake._diagnostics["readiness"] = "ready"
    assert model.has_sufficient_data()


def test_idle_fpms_release_long_prefill_consolidation_veto(fake_engine_factory):
    class TokenCostModel(_FakeEngineModel):
        def get_queued_prefill_time(self, metrics_by_rank):
            return (
                max(fpm.queued_requests.sum_prefill_tokens for fpm in metrics_by_rank)
                * 0.00001
            )

    fake = TokenCostModel(
        diagnostics={
            "source": "aic",
            "readiness": "ready",
            "retained_observations": 3,
            "correction_ready_buckets": 0,
            "last_warning": None,
        }
    )
    _install_fake_engine(fake_engine_factory, fake)
    config = _config(min_observations=1).model_copy(
        update={
            "mode": "prefill",
            "optimization_target": "sla",
            "ttft_ms": 200.0,
            "max_num_fpm_samples": 3,
        }
    )
    state = PlannerScalingState(config, WorkerCapabilities(prefill=_caps()))
    model = state._prefill_regression
    for _ in range(config.max_num_fpm_samples):
        model.add_observations({("w0", 0): _prefill_fpm(scheduled_tokens=25_000)})
    idle = {("w0", 0): _prefill_fpm(wall_time=0.0)}

    assert model.avg_isl == 25_000
    assert (
        state._prefill_load_decision(
            {("w0", 0): _prefill_fpm(queued_tokens=1)}, num_workers=2
        )
        == 3
    )

    for _ in range(config.max_num_fpm_samples):
        model.add_observations(idle)

    assert model.avg_isl == 0
    assert state._prefill_load_decision(idle, num_workers=2) == 1


def test_missing_capability_fields_use_engine_query_defaults(fake_engine_factory):
    fake = _FakeEngineModel(
        diagnostics={
            "source": "fallback_regression",
            "readiness": "insufficient_data",
            "retained_observations": 0,
            "correction_ready_buckets": 0,
            "last_warning": None,
        }
    )
    _install_fake_engine(fake_engine_factory, fake)

    PlannerEnginePerfModel(
        worker_type="prefill",
        config=_config(),
        capabilities=EngineCapabilities(max_num_batched_tokens=2048),
    )

    assert fake_engine_factory.last_kwargs is not None
    limits = fake_engine_factory.last_kwargs["limits"]
    assert limits.max_num_batched_tokens == 2048
    assert limits.max_num_seqs == ais_adapter.DEFAULT_MAX_NUM_SEQS
    assert limits.max_kv_tokens == ais_adapter.DEFAULT_MAX_KV_TOKENS


@pytest.mark.parametrize(
    ("capability_nextn", "config_nextn", "expected_nextn"),
    [
        (3, 5, "3"),
        (None, 4, "4"),
    ],
)
def test_ais_config_requests_raw_spec_decode_iteration_time(
    fake_engine_factory,
    capability_nextn,
    config_nextn,
    expected_nextn,
):
    fake = _FakeEngineModel(
        diagnostics={
            "source": "aic",
            "readiness": "ready",
            "retained_observations": 0,
            "correction_ready_buckets": 0,
            "last_warning": None,
        }
    )
    _install_fake_engine(fake_engine_factory, fake)

    PlannerEnginePerfModel(
        worker_type="decode",
        config=_config(speculative_nextn=config_nextn),
        capabilities=_caps(speculative_nextn=capability_nextn),
    )

    assert fake_engine_factory.last_kwargs is not None
    ais_config = fake_engine_factory.last_kwargs["ais_config"]
    assert ais_config["nextn"] == int(expected_nextn)


def test_capability_nextn_update_rebuilds_ais_model_and_replays_fpms(
    fake_engine_factory,
):
    first = _FakeEngineModel(
        diagnostics={
            "source": "aic",
            "readiness": "ready",
            "retained_observations": 0,
            "correction_ready_buckets": 0,
            "last_warning": None,
        }
    )
    _install_fake_engine(fake_engine_factory, first)
    model = PlannerEnginePerfModel(
        worker_type="decode",
        config=_config(),
        capabilities=_caps(),
    )
    fpm = _decode_fpm(requests=2, kv_tokens=256, wall_time=0.02)
    model.add_observations({("w0", 0): fpm})
    assert first.tuned_iterations == [[fpm]]

    second = _FakeEngineModel(
        diagnostics={
            "source": "aic",
            "readiness": "ready",
            "retained_observations": 0,
            "correction_ready_buckets": 0,
            "last_warning": None,
        }
    )
    fake_engine_factory.next_model = second

    model.update_capabilities(_caps(speculative_nextn=3))

    assert fake_engine_factory.last_kwargs is not None
    ais_config = fake_engine_factory.last_kwargs["ais_config"]
    assert ais_config["nextn"] == 3
    assert second.tuned_iterations == [[fpm]]


def test_partial_replay_failure_waits_for_fresh_model_before_full_retry(
    fake_engine_factory,
):
    first = _FakeEngineModel(
        diagnostics={
            "source": "aic",
            "readiness": "ready",
            "retained_observations": 0,
            "correction_ready_buckets": 0,
            "last_warning": None,
        },
        tune_error=ValueError("invalid retained observation"),
        tune_fail_after=1,
    )
    _install_fake_engine(fake_engine_factory, first)
    model = PlannerEnginePerfModel(
        worker_type="decode",
        config=_config(),
        capabilities=None,
    )
    first_fpm = _decode_fpm(worker_id="w0", requests=2, kv_tokens=256, wall_time=0.02)
    invalid_fpm = _decode_fpm(worker_id="w1", requests=3, kv_tokens=384, wall_time=0.03)
    model.add_observations(
        {
            ("w0", 0): first_fpm,
            ("w1", 0): invalid_fpm,
        }
    )

    model.update_capabilities(_caps())

    assert model._engine_model is first
    assert first.tuned_iterations == [[first_fpm]]
    assert model._pending_iterations == [[first_fpm], [invalid_fpm]]
    assert model.has_sufficient_data()

    first._tune_error = None
    later_fpm = _decode_fpm(worker_id="w2", requests=4, kv_tokens=512, wall_time=0.04)
    model.add_observations({("w2", 0): later_fpm})

    assert first.tuned_iterations == [[first_fpm], [later_fpm]]
    assert model._pending_iterations == [[first_fpm], [invalid_fpm]]

    second = _FakeEngineModel(
        diagnostics={
            "source": "aic",
            "readiness": "ready",
            "retained_observations": 0,
            "correction_ready_buckets": 0,
            "last_warning": None,
        }
    )
    fake_engine_factory.next_model = second

    model.update_capabilities(_caps(speculative_nextn=3))

    assert second.tuned_iterations == [[first_fpm], [invalid_fpm], [later_fpm]]
    assert model._pending_iterations == []


def test_ais_none_result_remains_unavailable(fake_engine_factory):
    fake = _FakeEngineModel(
        diagnostics={
            "source": "aic",
            "readiness": "ready",
            "retained_observations": 0,
            "correction_ready_buckets": 0,
            "last_warning": None,
        },
        queued_prefill_time=None,
    )
    _install_fake_engine(fake_engine_factory, fake)
    model = PlannerEnginePerfModel(
        worker_type="prefill",
        config=_config(min_observations=1),
        capabilities=_caps(),
    )
    model.add_observations({("w0", 0): _prefill_fpm(scheduled_tokens=256)})

    result = model.estimate_queued_prefill_time(
        [_prefill_fpm(queued_tokens=512)],
        max_num_batched_tokens=1024,
    )

    assert result is None


class _RecordingEngineModel(_FakeEngineModel):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.prefill_queries = []

    def get_queued_prefill_time(self, metrics_by_rank):
        self.prefill_queries.append(metrics_by_rank)
        return self._queued_prefill_time


@pytest.mark.parametrize("worker_type", ["prefill", "aggregated"])
def test_idle_prefill_time_asks_for_one_request_on_an_idle_engine(
    fake_engine_factory, worker_type
):
    fake = _RecordingEngineModel(
        diagnostics={"source": "aic", "readiness": "ready"},
        queued_prefill_time=0.25,
    )
    _install_fake_engine(fake_engine_factory, fake)
    model = PlannerEnginePerfModel(
        worker_type=worker_type, config=_config(dp=2), capabilities=_caps()
    )

    # No observation is needed: the query does not use the FPM-derived ISL.
    assert model.estimate_idle_prefill_time(40000.0) == pytest.approx(0.25)
    assert model.estimate_idle_prefill_time(40000.0, kv_hit_rate=0.75) == pytest.approx(
        0.25
    )

    full, cached = fake.prefill_queries
    # One request on one attention-DP rank, nothing scheduled anywhere.
    assert [fpm.dp_rank for fpm in full] == [0, 1]
    assert [fpm.queued_requests.num_prefill_requests for fpm in full] == [1, 0]
    assert [fpm.queued_requests.sum_prefill_tokens for fpm in full] == [40000, 0]
    assert all(fpm.scheduled_requests.num_decode_requests == 0 for fpm in full)
    assert all(fpm.scheduled_requests.sum_prefill_tokens == 0 for fpm in full)
    assert cached[0].queued_requests.sum_prefill_tokens == 10000


def test_idle_prefill_time_is_unknown_without_a_prefill_answer(fake_engine_factory):
    fake = _RecordingEngineModel(
        diagnostics={"source": "aic", "readiness": "ready"},
        queued_prefill_time=None,
    )
    _install_fake_engine(fake_engine_factory, fake)
    prefill = PlannerEnginePerfModel(
        worker_type="prefill", config=_config(), capabilities=_caps()
    )
    assert prefill.estimate_idle_prefill_time(3000.0) is None
    assert prefill.estimate_idle_prefill_time(0.0) is None
    assert prefill.estimate_idle_prefill_time(float("nan")) is None
    assert len(fake.prefill_queries) == 1

    _install_fake_engine(fake_engine_factory, fake)
    decode = PlannerEnginePerfModel(
        worker_type="decode", config=_config(), capabilities=_caps()
    )
    assert decode.estimate_idle_prefill_time(3000.0) is None
    assert len(fake.prefill_queries) == 1


def test_flat_bootstrap_fpms_skip_aic_tuning_for_attention_dp(fake_engine_factory):
    fake = _FakeEngineModel(
        diagnostics={
            "source": "aic",
            "readiness": "ready",
            "retained_observations": 0,
            "correction_ready_buckets": 0,
            "last_warning": None,
        }
    )
    _install_fake_engine(fake_engine_factory, fake)
    model = PlannerEnginePerfModel(
        worker_type="prefill",
        config=_config(dp=2, min_observations=1),
        capabilities=_caps(),
    )

    model.load_benchmark_fpms([_prefill_fpm(scheduled_tokens=256, wall_time=0.02)])

    assert fake.tuned_iterations == []
    assert model.num_observations == 0
    assert model.avg_isl == 0


def test_capacity_request_passes_kv_hit_rate(fake_engine_factory):
    fake = _FakeEngineModel(
        diagnostics={
            "source": "aic",
            "readiness": "ready",
            "retained_observations": 0,
            "correction_ready_buckets": 0,
            "last_warning": None,
        }
    )
    _install_fake_engine(fake_engine_factory, fake)
    model = PlannerEnginePerfModel(
        worker_type="aggregated",
        config=_config(min_observations=1),
        capabilities=_caps(),
    )

    assert model.find_engine_capacity_rps(isl=1000, osl=100, kv_hit_rate=0.4) is None
    assert fake.capacity_requests
    assert fake.capacity_requests[0].kv_hit_rate == 0.4


def test_prefill_capacity_does_not_pass_accept_length(fake_engine_factory):
    fake = _FakeEngineModel(
        diagnostics={
            "source": "aic",
            "readiness": "ready",
            "retained_observations": 0,
            "correction_ready_buckets": 0,
            "last_warning": None,
        },
        capacity=_FakeCapacity(rps=10.0, ttft_s=0.1),
    )
    _install_fake_engine(fake_engine_factory, fake)
    model = PlannerEnginePerfModel(
        worker_type="prefill",
        config=_config(min_observations=1),
        capabilities=_caps(),
    )

    capacity = model.find_engine_capacity_rps(
        isl=1000,
        osl=100,
        ttft_sla_ms=500.0,
        accept_length=2.0,
    )

    assert fake.capacity_requests[0].accept_length == 1.0
    assert capacity is not None
    assert capacity.rps == 10.0


def test_decode_capacity_passes_accept_length_to_engine_model(fake_engine_factory):
    fake = _FakeEngineModel(
        diagnostics={
            "source": "aic",
            "readiness": "ready",
            "retained_observations": 0,
            "correction_ready_buckets": 0,
            "last_warning": None,
        },
        capacity=_FakeCapacity(rps=200.0, itl_s=0.025),
    )
    _install_fake_engine(fake_engine_factory, fake)
    model = PlannerEnginePerfModel(
        worker_type="decode",
        config=_config(min_observations=1),
        capabilities=_caps(),
    )

    capacity = model.find_engine_capacity_rps(
        isl=1000,
        osl=100,
        itl_sla_ms=30.0,
        accept_length=2.0,
    )

    assert fake.capacity_requests[0].itl_sla_s == 0.03
    assert fake.capacity_requests[0].accept_length == 2.0
    assert capacity is not None
    assert capacity.rps == 200.0
    assert capacity.itl_ms == 25.0


@pytest.fixture
def recorded_forward_passes(monkeypatch):
    estimator = Mock()
    estimator.diagnostics.return_value = {}
    estimator.estimate_forward_pass_time_ms.return_value = 1.0
    monkeypatch.setattr(
        engine_query.AISForwardPassPerfModel, "best_available", lambda _: estimator
    )
    return estimator.estimate_forward_pass_time_ms


def _largest_decode_batch(estimate) -> list[int]:
    return max(
        (
            [rank["scheduled_requests"]["num_decode_requests"] for rank in call.args[0]]
            for call in estimate.call_args_list
        ),
        key=sum,
    )


@pytest.mark.parametrize(
    ("dp", "kv_bound", "backend", "speculation", "expected"),
    [
        pytest.param(1, 256, "vllm", None, [64], id="single-rank"),
        pytest.param(2, 256, "vllm", None, [64, 64], id="two-ranks"),
        pytest.param(4, 256, "vllm", None, [64, 64, 64, 64], id="four-ranks"),
        pytest.param(2, 31, "vllm", None, [31, 31], id="kv-bound"),
        pytest.param(2, 256, "sglang", None, [256, 256], id="sglang"),
        pytest.param(2, 256, "vllm", "worker", [256, 256], id="worker-speculative"),
        pytest.param(2, 256, "vllm", "profile", [256, 256], id="profile-speculative"),
    ],
)
def test_decode_capacity_respects_vllm_rank_budget(
    recorded_forward_passes, dp, kv_bound, backend, speculation, expected
):
    config = _config(dp=dp)
    config.backend = backend
    role = config.ais_perf_model.roles["decode"]
    role["backend"] = backend
    if speculation == "profile":
        role["nextn"] = 3

    model = PlannerEnginePerfModel(
        worker_type="decode",
        config=config,
        capabilities=EngineCapabilities(
            max_num_batched_tokens=64,
            max_num_seqs=256,
            max_kv_tokens=kv_bound * 48,  # ISL + OSL / 2.
            speculative_nextn=3 if speculation == "worker" else None,
        ),
    )

    assert model.find_engine_capacity_rps(isl=32, osl=32) is not None
    assert _largest_decode_batch(recorded_forward_passes) == expected


@pytest.mark.parametrize(
    ("registered_ranks", "rank_groups", "expected_shape"),
    [(2, ((0, 1), (4, 5)), [64, 64]), (None, ((0, 1),), [128])],
    ids=["two-hybrid-workers", "unknown-legacy-topology"],
)
def test_decode_capacity_respects_registered_topology_without_ais_profile(
    recorded_forward_passes, registered_ranks, rank_groups, expected_shape
):
    config = _config()
    config.ais_perf_model = None
    config.backend = "vllm"
    model = PlannerEnginePerfModel(
        worker_type="decode",
        config=config,
        capabilities=EngineCapabilities(
            max_num_batched_tokens=64,
            max_num_seqs=128,
            max_kv_tokens=100_000,
            data_parallel_size=registered_ranks,
        ),
    )
    fpms = {
        (f"w{worker}", rank): ForwardPassMetrics(
            worker_id=f"w{worker}",
            dp_rank=rank,
            scheduled_requests=ScheduledRequestMetrics(
                num_decode_requests=64, sum_decode_kv_tokens=640
            ),
        )
        for worker, ranks in enumerate(rank_groups)
        for rank in ranks
    }
    groups = model.query_groups(fpms)
    if registered_ranks:
        assert len(groups) == 2
        for _, group in groups:
            assert [fpm.dp_rank for fpm in group] == [0, 1]
            assert model.estimate_scheduled_decode_itl(group) is not None
        recorded_forward_passes.reset_mock()

    capacity = model.find_engine_capacity_rps(isl=32, osl=32)
    assert capacity is not None
    assert _largest_decode_batch(recorded_forward_passes) == expected_shape
    if registered_ranks:
        first_ranks = recorded_forward_passes.call_args_list[0].args[0]
        assert [
            (
                rank["scheduled_requests"]["num_decode_requests"],
                rank["scheduled_requests"]["sum_decode_kv_tokens"],
            )
            for rank in first_ranks
        ] == [(1, 48), (1, 48)]


def test_decode_capacity_matches_live_and_replay_rank_topology(recorded_forward_passes):
    from dynamo.planner.core.base import _engine_caps as live_caps
    from dynamo.planner.monitoring.worker_info import WorkerInfo
    from dynamo.replay.planner import _engine_caps as replay_caps

    config = _config()
    config.ais_perf_model = None
    config.backend = "vllm"
    worker = WorkerInfo(
        data_parallel_size=2,
        max_num_batched_tokens=64,
        max_num_seqs=256,
        total_kv_blocks=4096,
        kv_cache_block_size=16,
        context_length=512,
    )
    replay = {
        "dp_size": 2,
        "tensor_parallel_size": 1,
        "engine": {
            "num_gpu_blocks": 4096,
            "block_size": 16,
            "max_model_len": 512,
            "aic_nextn": None,
            "max_num_batched_tokens": 64,
            "max_num_seqs": 256,
        },
    }
    results = []
    for caps in (live_caps(worker, 2, None), replay_caps(replay)):
        recorded_forward_passes.reset_mock()
        model = PlannerEnginePerfModel(
            worker_type="decode", config=config, capabilities=caps
        )
        results.append(model.find_engine_capacity_rps(isl=32, osl=32))
        assert _largest_decode_batch(recorded_forward_passes) == [64, 64]
    assert results[0] is not None
    assert results[0] == results[1]


@pytest.mark.parametrize("old_dp, old_nextn", [(None, None), (2, 4)])
def test_decode_metadata_change_drops_incompatible_history(
    recorded_forward_passes,
    old_dp,
    old_nextn,
):
    config = _config()
    config.ais_perf_model = None
    config.backend = "vllm"
    caps = EngineCapabilities(
        max_num_batched_tokens=64,
        max_num_seqs=128,
        max_kv_tokens=100_000,
        data_parallel_size=old_dp,
        speculative_nextn=old_nextn,
    )
    model = PlannerEnginePerfModel(
        worker_type="decode", config=config, capabilities=caps
    )
    model.add_observations(
        {("w0", rank): _decode_fpm(dp_rank=rank) for rank in range(old_dp or 1)}
    )
    assert model._retained_iterations

    model.update_capabilities(
        EngineCapabilities(
            max_num_batched_tokens=64,
            max_num_seqs=128,
            max_kv_tokens=100_000,
            data_parallel_size=2,
        )
    )

    assert not model._retained_iterations
    capacity = model.find_engine_capacity_rps(isl=32, osl=32)
    assert capacity is not None
    assert _largest_decode_batch(recorded_forward_passes) == [64, 64]


def test_decode_capacity_refreshes_when_advertised_default_budget_disappears(
    recorded_forward_passes,
):
    caps = EngineCapabilities(
        max_num_batched_tokens=8192,
        max_num_seqs=8193,
        max_kv_tokens=8193 * 48,
    )
    model = PlannerEnginePerfModel(
        worker_type="decode", config=_config(), capabilities=caps
    )

    assert model.find_engine_capacity_rps(isl=32, osl=32) is not None
    assert _largest_decode_batch(recorded_forward_passes) == [8192]

    recorded_forward_passes.reset_mock()
    model.update_capabilities(
        EngineCapabilities(max_num_seqs=8193, max_kv_tokens=8193 * 48)
    )

    assert model.find_engine_capacity_rps(isl=32, osl=32) is not None
    assert _largest_decode_batch(recorded_forward_passes) == [8193]


def test_agg_capacity_passes_accept_length_to_engine_model(fake_engine_factory):
    fake = _FakeEngineModel(
        diagnostics={
            "source": "aic",
            "readiness": "ready",
            "retained_observations": 0,
            "correction_ready_buckets": 0,
            "last_warning": None,
        },
        capacity=_FakeCapacity(rps=100.0, ttft_s=0.01, itl_s=0.025),
    )
    _install_fake_engine(fake_engine_factory, fake)
    model = PlannerEnginePerfModel(
        worker_type="aggregated",
        config=_config(min_observations=1),
        capabilities=EngineCapabilities(
            max_num_batched_tokens=1000,
            max_num_seqs=1000,
            max_kv_tokens=100_000,
            kv_cache_block_size=16,
        ),
    )

    capacity = model.find_engine_capacity_rps(
        isl=100,
        osl=100,
        ttft_sla_ms=1000.0,
        itl_sla_ms=30.0,
        accept_length=2.0,
    )

    assert fake.capacity_requests[0].itl_sla_s == 0.03
    assert fake.capacity_requests[0].accept_length == 2.0
    assert capacity is not None
    assert capacity.rps == 100.0
    assert capacity.itl_ms == 25.0


def test_adapter_does_not_expose_legacy_prediction_passthroughs():
    for name in (
        "add_observation",
        "estimate_next_ttft",
        "estimate_next_itl",
        "find_best_engine_prefill_rps",
        "find_best_engine_decode_rps",
        "find_best_engine_agg_rps",
    ):
        assert not hasattr(PlannerEnginePerfModel, name)


def test_two_rank_regression_model_answers_decode_capacity():
    """AISimulate rejects a rank that holds KV tokens without a decode request."""
    config = PlannerConfig(
        mode="disagg",
        optimization_target="sla",
        ais_perf_model=[
            {
                "worker_type": worker_type,
                "model": "example/model",
                "system": "unprofiled",
                "backend": "vllm",
                "estimation_mode": "fpm_regression",
                "attention_dp": 2,
            }
            for worker_type in ("prefill", "decode")
        ],
    )
    model = PlannerEnginePerfModel(
        worker_type="decode", config=config, capabilities=_caps()
    )
    for batch in range(1, 17):
        model.add_observations(
            {
                ("w0", rank): ForwardPassMetrics(
                    worker_id="w0",
                    dp_rank=rank,
                    wall_time=0.004 + 0.0001 * batch,
                    scheduled_requests=ScheduledRequestMetrics(
                        num_decode_requests=batch, sum_decode_kv_tokens=batch * 250
                    ),
                )
                for rank in range(2)
            }
        )

    capacity = model.find_engine_capacity_rps(isl=200, osl=100, itl_sla_ms=50.0)

    assert capacity is not None
    assert capacity.rps > 0


def _decode_sla_config(**settings) -> PlannerConfig:
    return PlannerConfig(
        mode="decode",
        optimization_target="sla",
        ais_perf_model={
            "model": "Qwen/Qwen3-32B",
            "system": "h200_sxm",
            "backend": "vllm",
            **settings,
        },
    )


@pytest.mark.parametrize(
    "settings",
    [
        {"estimation_mode": "auto"},
        {"estimation_mode": "op_level", "fallback_policy": "allow"},
        {"estimation_mode": "op_level", "fallback_policy": "regression"},
    ],
)
def test_missing_op_latency_data_follows_fallback_policy(
    no_op_latency_data, caplog, settings
):
    model = PlannerEnginePerfModel(
        worker_type="decode",
        config=_decode_sla_config(**settings),
        capabilities=_caps(),
    )

    assert model._engine_diagnostics()["source"] == "fallback_regression"
    assert "falling back to estimation_mode=fpm_regression" in caplog.text


@pytest.mark.parametrize(
    "settings,advice",
    [
        pytest.param(
            {"estimation_mode": "op_level", "fallback_policy": "deny"},
            "or set fallback_policy: allow",
            id="deny",
        ),
        # fpm_regression cannot model ngram speculation.
        pytest.param(
            {
                "estimation_mode": "auto",
                "speculation": {
                    "kind": "ngram",
                    "params": {"num_speculative_tokens": 2},
                },
            },
            "the fpm_regression fallback, which needs no op-latency data, "
            "cannot serve this config",
            id="fallback-cannot-serve",
        ),
    ],
)
def test_missing_op_latency_data_without_fallback_reports_recovery(
    no_op_latency_data, caplog, settings, advice
):
    model = PlannerEnginePerfModel(
        worker_type="decode",
        config=_decode_sla_config(**settings),
        capabilities=_caps(),
    )

    assert model._engine_model is None
    assert "op-latency data ai-dynamo/aisim-data@" in caplog.text
    assert "To recover, pre-seed AISIM_DATA_CACHE" in caplog.text
    assert advice in caplog.text


@pytest.mark.parametrize(
    "settings,expected_source",
    [
        pytest.param(
            {"estimation_mode": "op_level", "fallback_policy": "allow"},
            "fallback_regression",
            id="allow",
        ),
        pytest.param(
            {"estimation_mode": "op_level", "fallback_policy": "deny"},
            None,
            id="deny",
        ),
    ],
)
@pytest.mark.parametrize("client_module", ["httpx", "httpx2"])
@pytest.mark.timeout(30)
def test_hub_disconnect_is_handled_as_missing_op_latency_data(
    no_op_latency_data, monkeypatch, caplog, settings, expected_source, client_module
):
    client = pytest.importorskip(client_module)

    class DisconnectHandler(BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.close_connection = True

    monkeypatch.delenv("AISIM_DATA_OFFLINE")
    monkeypatch.setattr(HfTransport, "file_size", lambda *args, **kwargs: None)
    with (
        HTTPServer(("127.0.0.1", 0), DisconnectHandler) as server,
        client.Client(timeout=2, trust_env=False) as connection,
    ):
        thread = Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        thread.start()

        def disconnect(*args, **kwargs):
            connection.head(f"http://127.0.0.1:{server.server_port}/dataset")

        monkeypatch.setattr(HfTransport, "open_file", disconnect)
        try:
            model = PlannerEnginePerfModel(
                worker_type="decode",
                config=_decode_sla_config(**settings),
                capabilities=_caps(),
            )
        finally:
            server.shutdown()
            thread.join(timeout=3)

    if expected_source is None:
        assert model._engine_model is None
        assert "To recover, pre-seed AISIM_DATA_CACHE" in caplog.text
    else:
        assert model._engine_diagnostics()["source"] == expected_source
        assert "falling back to estimation_mode=fpm_regression" in caplog.text
    assert "Server disconnected" in caplog.text


def test_explicit_dataset_pin_reports_failed_regression_recovery(
    no_op_latency_data, monkeypatch, caplog
):
    pin = "ai-dynamo/aisim-data@c231f32bf3510fcd1addfe613d14619a79a4c24e"
    monkeypatch.setenv("AISIM_DATASET", pin)
    model = PlannerEnginePerfModel(
        worker_type="decode",
        config=_decode_sla_config(estimation_mode="op_level", fallback_policy="allow"),
        capabilities=_caps(),
    )

    assert model._engine_model is None
    assert "the fpm_regression fallback also could not load" in caplog.text
    assert f"AISIM_DATASET={pin} remains authoritative" in caplog.text
    assert "populate that dataset in AISIM_DATA_CACHE" in caplog.text
    assert "or set fallback_policy: allow" not in caplog.text
