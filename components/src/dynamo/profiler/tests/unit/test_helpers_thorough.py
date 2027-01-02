# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for thorough.py's _pick_thorough_best_config helper.

Benchmarking helpers (_benchmark_prefill_candidates, _benchmark_decode_candidates)
require live K8s deployments and are covered by the mocked end-to-end tests
in test_profile_sla_dgdr.py.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.gpu_0,
    pytest.mark.unit,
    pytest.mark.planner,
]

try:
    from dynamo.profiler.aic.task_v2 import Task
    from dynamo.profiler.rapid import _generate_dgd_from_pick
    from dynamo.profiler.thorough import (
        _enable_chunked_prefill_for_trtllm_candidates,
        _pick_thorough_best_config,
    )
    from dynamo.profiler.utils.aic_dataframe import build_decode_row, build_prefill_row
    from dynamo.profiler.utils.dgdr_v1beta1_types import (
        DynamoGraphDeploymentRequestSpec,
        HardwareSpec,
        SLASpec,
        WorkloadSpec,
    )
except ImportError as e:
    pytest.skip(f"Skip (missing dependency): {e}", allow_module_level=True)


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


def _make_dgdr(**overrides) -> DynamoGraphDeploymentRequestSpec:
    base = dict(
        model="Qwen/Qwen3-32B",
        backend="trtllm",
        image="nvcr.io/nvidia/ai-dynamo/dynamo-frontend:latest",
        hardware=HardwareSpec(gpuSku="h200_sxm", totalGpus=8, numGpusPerNode=8),
        workload=WorkloadSpec(isl=4000, osl=1000),
        sla=SLASpec(ttft=2000.0, itl=50.0),
    )
    base.update(overrides)
    return DynamoGraphDeploymentRequestSpec(**base)


def _stub_dfs():
    """Minimal prefill/decode DataFrames that satisfy pick function inputs.

    Uses build_prefill_row / build_decode_row so the DataFrames contain all
    columns expected by _build_disagg_summary_dict (called via
    build_disagg_df_from_static in load_match / default paths).
    """
    prefill_row = build_prefill_row(
        model="Qwen/Qwen3-32B",
        isl=4000,
        osl=1000,
        ttft=50.0,
        tp=1,
        pp=1,
        dp=1,
        moe_tp=1,
        moe_ep=1,
        backend="trtllm",
        system="h200_sxm",
    )
    decode_row = build_decode_row(
        tpot=10.0,
        thpt_per_gpu=100.0,
        num_request=1,
        num_gpus=1,
        osl=1000,
        tp=1,
        pp=1,
        dp=1,
        moe_tp=1,
        moe_ep=1,
        backend="trtllm",
        system="h200_sxm",
    )
    prefill_df = pd.DataFrame([prefill_row])
    decode_df = pd.DataFrame([decode_row])
    return prefill_df, decode_df


def _layout_dfs(*tps: int):
    """One prefill row and one decode row per tensor-parallel size."""
    prefill_rows = [
        build_prefill_row(
            model="Qwen/Qwen3-32B",
            isl=4000,
            osl=1000,
            ttft=400.0 / tp,
            tp=tp,
            pp=1,
            dp=1,
            moe_tp=1,
            moe_ep=1,
            backend="trtllm",
            system="h200_sxm",
        )
        for tp in tps
    ]
    decode_rows = [
        build_decode_row(
            tpot=10.0,
            thpt_per_gpu=100.0 + 20 * tp,
            num_request=8 * tp,
            num_gpus=tp,
            osl=1000,
            tp=tp,
            pp=1,
            dp=1,
            moe_tp=1,
            moe_ep=1,
            backend="trtllm",
            system="h200_sxm",
        )
        for tp in tps
    ]
    return pd.DataFrame(prefill_rows), pd.DataFrame(decode_rows)


def _mock_result():
    return {
        "best_config_df": pd.DataFrame(),
        "best_latencies": {"ttft": 0.0, "tpot": 0.0, "request_latency": 0.0},
    }


# ---------------------------------------------------------------------------
# _pick_thorough_best_config
# ---------------------------------------------------------------------------


def test_profile_candidates_enable_trtllm_chunked_prefill():
    prefill = SimpleNamespace(
        dgd_config={
            "spec": {
                "components": [
                    {
                        "name": "prefill",
                        "type": "prefill",
                        "podTemplate": {
                            "spec": {"containers": [{"name": "main", "args": []}]}
                        },
                    }
                ]
            }
        }
    )
    decode = SimpleNamespace(
        dgd_config={
            "spec": {
                "components": [
                    {
                        "name": "decode",
                        "type": "decode",
                        "podTemplate": {
                            "spec": {"containers": [{"name": "main", "args": []}]}
                        },
                    }
                ]
            }
        }
    )

    _enable_chunked_prefill_for_trtllm_candidates([prefill], [decode])

    for candidate in (prefill, decode):
        worker = candidate.dgd_config["spec"]["components"][0]
        args = worker["podTemplate"]["spec"]["containers"][0]["args"]
        idx = args.index("--trtllm.enable_chunked_prefill")
        assert args[idx + 1] == "true"


class TestPickThoroughBestConfig:
    @pytest.mark.parametrize(
        "mode, workload, expected_decode",
        [
            ("default", {}, "tp2"),
            ("load_match", {"requestRate": 0.1}, "tp1"),
            ("load_match", {"concurrency": 1}, "tp1"),
        ],
    )
    def test_honors_feasible_ttft(self, mode, workload, expected_decode):
        prefill, decode = _layout_dfs(1, 2)
        dgdr = _make_dgdr(
            workload=WorkloadSpec(**workload), sla=SLASpec(ttft=250.0, itl=50.0)
        )
        result = _pick_thorough_best_config(
            prefill, decode, mode, 250.0, 50.0, None, 8, dgdr
        )

        best = result["best_config_df"].iloc[0]
        assert (best["(p)parallel"], best["(d)parallel"]) == ("tp2", expected_decode)

    def test_preserves_fallback_when_fast_prefill_exceeds_budget(self):
        prefill, decode = _layout_dfs(1, 2)
        # TP2 prefill meets TTFT but leaves no GPU for decode.
        result = _pick_thorough_best_config(
            prefill, decode, "default", 250.0, 50.0, None, 2, _make_dgdr()
        )

        best = result["best_config_df"].iloc[0]
        assert (best["(p)parallel"], best["(d)parallel"]) == ("tp1", "tp1")

    @pytest.mark.pre_merge
    @pytest.mark.gpu_0
    def test_autoscale_calls_pick_autoscale(self):
        """autoscale mode delegates to pick_autoscale with ttft/tpot targets."""
        prefill_df, decode_df = _stub_dfs()
        dgdr = _make_dgdr()
        mock_result = _mock_result()

        with patch(
            "dynamo.profiler.thorough.pick_autoscale", return_value=mock_result
        ) as mock_pick:
            result = _pick_thorough_best_config(
                prefill_df,
                decode_df,
                "autoscale",
                2000.0,
                50.0,
                None,
                8,
                dgdr,
            )

        mock_pick.assert_called_once_with(prefill_df, decode_df, 2000.0, 50.0)
        assert result is mock_result

    @pytest.mark.pre_merge
    @pytest.mark.gpu_0
    def test_load_match_uses_request_latency_when_set(self):
        """load_match passes target_request_latency when request_latency is provided."""
        prefill_df, decode_df = _stub_dfs()
        dgdr = _make_dgdr(workload=WorkloadSpec(isl=4000, osl=1000, requestRate=5.0))

        with patch(
            "dynamo.profiler.thorough.pick_load_match", return_value=_mock_result()
        ) as mock_pick:
            _pick_thorough_best_config(
                prefill_df,
                decode_df,
                "load_match",
                2000.0,
                50.0,
                35000.0,
                8,
                dgdr,
            )

        kwargs = mock_pick.call_args.kwargs
        assert kwargs["target_request_latency"] == 35000.0
        assert "target_tpot" not in kwargs
        assert kwargs["target_request_rate"] == 5.0
        assert kwargs["max_total_gpus"] == 8

    @pytest.mark.pre_merge
    @pytest.mark.gpu_0
    def test_load_match_falls_back_to_target_tpot(self):
        """load_match passes target_tpot when no request_latency."""
        prefill_df, decode_df = _stub_dfs()
        dgdr = _make_dgdr()

        with patch(
            "dynamo.profiler.thorough.pick_load_match", return_value=_mock_result()
        ) as mock_pick:
            _pick_thorough_best_config(
                prefill_df,
                decode_df,
                "load_match",
                2000.0,
                50.0,
                None,
                8,
                dgdr,
            )

        kwargs = mock_pick.call_args.kwargs
        assert kwargs["target_tpot"] == 50.0
        assert "target_request_latency" not in kwargs

    @pytest.mark.pre_merge
    @pytest.mark.gpu_0
    def test_default_uses_request_latency_when_set(self):
        """default mode passes target_request_latency when provided."""
        prefill_df, decode_df = _stub_dfs()
        dgdr = _make_dgdr()

        with patch(
            "dynamo.profiler.thorough.pick_default", return_value=_mock_result()
        ) as mock_pick:
            _pick_thorough_best_config(
                prefill_df,
                decode_df,
                "default",
                2000.0,
                50.0,
                35000.0,
                8,
                dgdr,
            )

        kwargs = mock_pick.call_args.kwargs
        assert kwargs["target_request_latency"] == 35000.0
        assert kwargs["total_gpus"] == 8
        assert kwargs["serving_mode"] == "disagg"

    @pytest.mark.pre_merge
    @pytest.mark.gpu_0
    def test_default_falls_back_to_target_tpot(self):
        """default mode passes target_tpot when no request_latency."""
        prefill_df, decode_df = _stub_dfs()
        dgdr = _make_dgdr()

        with patch(
            "dynamo.profiler.thorough.pick_default", return_value=_mock_result()
        ) as mock_pick:
            _pick_thorough_best_config(
                prefill_df,
                decode_df,
                "default",
                2000.0,
                50.0,
                None,
                8,
                dgdr,
            )

        kwargs = mock_pick.call_args.kwargs
        assert kwargs["target_tpot"] == 50.0
        assert "target_request_latency" not in kwargs

    @pytest.mark.pre_merge
    @pytest.mark.gpu_0
    def test_load_match_omits_workload_kwargs_when_no_workload(self):
        """When dgdr.workload has no rate/concurrency, those kwargs are absent."""
        prefill_df, decode_df = _stub_dfs()
        dgdr = _make_dgdr()  # no requestRate or concurrency

        with patch(
            "dynamo.profiler.thorough.pick_load_match", return_value=_mock_result()
        ) as mock_pick:
            _pick_thorough_best_config(
                prefill_df,
                decode_df,
                "load_match",
                2000.0,
                50.0,
                None,
                0,
                dgdr,
            )

        kwargs = mock_pick.call_args.kwargs
        assert "target_request_rate" not in kwargs
        assert "max_total_gpus" not in kwargs


class TestLayoutLargerThanTheBudget:
    """Engines are benchmarked one at a time, so a pair can need more than the budget."""

    @staticmethod
    def _pick(*tps: int):
        prefill_df, decode_df = _layout_dfs(*tps)
        # More load than 8 GPUs can serve, so load_match ranks by throughput.
        dgdr = _make_dgdr(workload=WorkloadSpec(isl=4000, osl=1000, requestRate=1000.0))
        result = _pick_thorough_best_config(
            prefill_df, decode_df, "load_match", 2000.0, 50.0, None, 8, dgdr
        )
        return dgdr, result

    def test_load_match_picks_the_layout_that_fits(self):
        """TP8 + TP8 needs 16 GPUs and ranked first; TP4 + TP4 fits in 8."""
        dgdr, result = self._pick(8, 4)

        best = result["best_config_df"].iloc[0]
        assert (best["(p)parallel"], best["(d)parallel"]) == ("tp4", "tp4")

        task = Task(
            serving_mode="disagg",
            prefill_model_path=dgdr.model,
            decode_model_path=dgdr.model,
            prefill_system_name="h200_sxm",
            decode_system_name="h200_sxm",
            prefill_backend_name="trtllm",
            decode_backend_name="trtllm",
            total_gpus=8,
            isl=4000,
            osl=1000,
            ttft=2000.0,
            tpot=50.0,
        )
        seen: dict = {}

        def fake_generate_backend_artifacts(params, **_kw):
            seen["workers"] = params["WorkerConfig"]
            return {"k8s_deploy.yaml": ""}

        with patch(
            "dynamo.profiler.rapid.generate_backend_artifacts",
            side_effect=fake_generate_backend_artifacts,
        ):
            _generate_dgd_from_pick(
                dgdr, result["best_config_df"], "disagg", {"disagg": task}, "load_match"
            )

        assert seen["workers"]["prefill_workers"] == 1
        assert seen["workers"]["decode_workers"] == 1

    def test_load_match_reports_that_no_layout_fits(self):
        with pytest.raises(ValueError, match="No profiled layout fits 8 GPUs"):
            self._pick(8)
