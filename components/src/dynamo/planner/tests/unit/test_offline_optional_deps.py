# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests verifying offline planner/replay modules load and run without
optional live-monitoring, plotting, or forecasting dependencies."""

from __future__ import annotations

import subprocess
import sys
import textwrap
from unittest.mock import MagicMock

import pytest

from dynamo.planner.config.planner_config import PlannerConfig
from dynamo.planner.core.load import predictors as predictors_module
from dynamo.planner.monitoring import diagnostics_recorder as diagnostics_module
from dynamo.planner.monitoring import traffic_metrics as traffic_metrics_module

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.planner,
]

_OPTIONAL_MODULES = (
    "prometheus_api_client",
    "plotly",
    "pandas",
    "pmdarima",
    "prophet",
    "filterpy",
)


def _run_with_blocked_imports(
    blocked: tuple[str, ...], body: str
) -> subprocess.CompletedProcess[str]:
    script = (
        textwrap.dedent(
            """
        import sys
        from importlib.abc import MetaPathFinder

        _BLOCKED = set(%r)

        class _Blocker(MetaPathFinder):
            def find_spec(self, fullname, path, target=None):
                root = fullname.split(".", 1)[0]
                if root in _BLOCKED:
                    raise ModuleNotFoundError(
                        f"Blocked optional module {fullname!r}", name=root
                    )
                return None

        sys.meta_path.insert(0, _Blocker())
        """
            % (list(blocked),)
        )
        + "\n"
        + textwrap.dedent(body)
    )
    return subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )


def test_offline_planner_imports_and_constant_predictor_without_optional_deps():
    proc = _run_with_blocked_imports(
        _OPTIONAL_MODULES,
        """
        from dynamo.planner.config.planner_config import PlannerConfig
        from dynamo.planner.core.load.predictors import (
            ARIMAPredictor,
            ConstantPredictor,
            KalmanPredictor,
            ProphetPredictor,
        )
        from dynamo.planner.monitoring.diagnostics_recorder import (
            DiagnosticsRecorder,
            TickSnapshot,
        )
        from dynamo.planner.monitoring.traffic_metrics import (
            Metrics,
            PrometheusAPIClient,
        )
        from dynamo.planner.offline import replay_adapter

        assert replay_adapter.create_replay_planner_adapter is not None

        cfg = PlannerConfig(
            environment="virtual",
            mode="agg",
            backend="vllm",
            load_predictor="constant",
            enable_load_scaling=True,
            enable_throughput_scaling=False,
        )

        # ConstantPredictor needs no optional forecasting libraries.
        const = ConstantPredictor(cfg)
        const.add_data_point(12.5)
        assert const.predict_next() == 12.5

        # Forecasting predictors fail fast with clear ModuleNotFoundError.
        for cls, expected_pkg in (
            (ARIMAPredictor, "pmdarima"),
            (ProphetPredictor, "pandas"),
            (KalmanPredictor, "filterpy"),
        ):
            try:
                cls(cfg)
            except ModuleNotFoundError as exc:
                assert expected_pkg in str(exc), f"{cls}: {exc}"
            else:
                raise AssertionError(f"{cls} should fail without {expected_pkg}")

        # Metrics works; PrometheusAPIClient fails cleanly when constructed.
        m = Metrics(ttft=10.0, itl=5.0, num_req=4.0, isl=100.0, osl=20.0, request_duration=1.0)
        assert m.is_valid()
        try:
            PrometheusAPIClient("http://localhost:9090", "ns")
        except ModuleNotFoundError as exc:
            assert "prometheus-api-client" in str(exc), str(exc)
        else:
            raise AssertionError("PrometheusAPIClient should fail without prometheus_api_client")

        # DiagnosticsRecorder constructs cleanly; HTML rendering fails cleanly without plotly.
        rec = DiagnosticsRecorder(config=cfg)
        try:
            rec._build_report_html([TickSnapshot(timestamp_s=1.0)])
        except ModuleNotFoundError as exc:
            assert "plotly" in str(exc), str(exc)
        else:
            raise AssertionError("_build_report_html should fail without plotly")
        """,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_offline_replay_adapter_instantiates_and_finalizes_without_optional_deps():
    proc = _run_with_blocked_imports(
        _OPTIONAL_MODULES,
        """
        from dynamo.planner.config.planner_config import PlannerConfig, RetuneEngineSpec
        from dynamo.planner.core.types import RetuneInputs, WorkerCapabilities
        from dynamo.planner.monitoring.diagnostics_recorder import TickSnapshot
        from dynamo.planner.offline.replay_adapter import create_replay_planner_adapter

        retune_inputs = RetuneInputs(
            engine=RetuneEngineSpec(
                extra_engine_args={"engine": {"backend": "vllm"}},
                router_mode="kv_router",
                router_config={
                    "overlap_score_credit": 1.0,
                    "prefill_load_scale": 1.0,
                    "router_temperature": 0.0,
                },
            ),
            trace_paths=("/tmp/nonexistent-trace.jsonl",),
            trace_origin_ms=0.0,
        )

        for label, extra, inputs in (
            (
                "retune_only",
                {
                    "enable_load_scaling": False,
                    "enable_throughput_scaling": False,
                    "retune": {
                        "interval_seconds": 60,
                        "grace_seconds": 0,
                        "executor": "local",
                        "objective": "GoodputPerGPU",
                        "sla_ttft_ms": 500.0,
                        "sla_itl_ms": 50.0,
                        "router": {
                            "overlap_score_credit": 1.0,
                            "prefill_load_scale": {"choices": [1.0, 4.0]},
                            "temperature": 0.0,
                        },
                    },
                },
                retune_inputs,
            ),
            (
                "load_only",
                {
                    "enable_load_scaling": True,
                    "enable_throughput_scaling": False,
                },
                None,
            ),
            (
                "constant_throughput",
                {
                    "enable_load_scaling": False,
                    "enable_throughput_scaling": True,
                    "load_predictor": "constant",
                },
                None,
            ),
        ):
            cfg = PlannerConfig(
                environment="virtual",
                mode="agg",
                backend="vllm",
                optimization_target="sla",
                ttft_ms=500.0,
                itl_ms=50.0,
                **extra,
            )
            adapter = create_replay_planner_adapter(
                cfg,
                capabilities=WorkerCapabilities(),
                capture_details=True,
                retune_inputs=inputs,
            )
            try:
                adapter.initial_tick_ms()
                # Seed one snapshot so finalize() exercises DiagnosticsRecorder.finalize()
                # when plotly is absent and verifies graceful degradation.
                adapter._recorder._snapshots.append(TickSnapshot(timestamp_s=10.0))
                details = adapter.finalize()
                assert details.html_report_path is None, (label, details.html_report_path)
            finally:
                adapter.close()
        """,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_optional_dependency_guards_in_process(monkeypatch):
    cfg = PlannerConfig(
        environment="virtual",
        mode="agg",
        backend="vllm",
        enable_load_scaling=True,
        enable_throughput_scaling=False,
    )

    monkeypatch.setattr(traffic_metrics_module, "PrometheusConnect", None)
    with pytest.raises(ModuleNotFoundError, match="prometheus-api-client"):
        traffic_metrics_module.PrometheusAPIClient("http://localhost:9090", "ns")

    monkeypatch.setattr(diagnostics_module, "go", None)
    recorder = diagnostics_module.DiagnosticsRecorder(config=cfg)
    with pytest.raises(ModuleNotFoundError, match="plotly"):
        recorder._build_report_html([diagnostics_module.TickSnapshot(timestamp_s=1.0)])

    monkeypatch.setattr(predictors_module, "pmdarima", None)
    with pytest.raises(ModuleNotFoundError, match="pmdarima"):
        predictors_module.ARIMAPredictor(cfg)

    monkeypatch.setattr(predictors_module, "pd", None)
    with pytest.raises(ModuleNotFoundError, match="pandas"):
        predictors_module.ProphetPredictor(cfg)

    monkeypatch.setattr(predictors_module, "pd", MagicMock())
    monkeypatch.setattr(predictors_module, "Prophet", None)
    with pytest.raises(ModuleNotFoundError, match="prophet"):
        predictors_module.ProphetPredictor(cfg)

    monkeypatch.setattr(predictors_module, "KalmanFilter", None)
    with pytest.raises(ModuleNotFoundError, match="filterpy"):
        predictors_module.KalmanPredictor(cfg)


def test_replay_adapter_finalize_reraises_non_plotly_module_not_found():
    from dynamo.planner.offline.replay_adapter import ReplayPlannerAdapter

    adapter = ReplayPlannerAdapter.__new__(ReplayPlannerAdapter)
    adapter._capture_details = True
    adapter._recorder = MagicMock()
    adapter._recorder.finalize.side_effect = ModuleNotFoundError(
        "No module named 'other_dep'", name="other_dep"
    )
    with pytest.raises(ModuleNotFoundError, match="other_dep"):
        adapter.finalize()
