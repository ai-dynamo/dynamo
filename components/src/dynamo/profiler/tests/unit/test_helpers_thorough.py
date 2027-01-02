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
        assert "target_ttft" not in kwargs
        assert "target_tpot" not in kwargs
        assert kwargs["target_request_rate"] == 5.0
        assert kwargs["max_total_gpus"] == 8

    @pytest.mark.pre_merge
    @pytest.mark.gpu_0
    def test_load_match_falls_back_to_target_tpot(self):
        """load_match passes target_ttft and target_tpot when no request_latency."""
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
        assert kwargs["target_ttft"] == 2000.0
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
        assert "target_ttft" not in kwargs
        assert "target_tpot" not in kwargs
        assert kwargs["total_gpus"] == 8
        assert kwargs["serving_mode"] == "disagg"

    @pytest.mark.pre_merge
    @pytest.mark.gpu_0
    def test_default_falls_back_to_target_tpot(self):
        """default mode passes target_ttft and target_tpot when no request_latency."""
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
        assert kwargs["target_ttft"] == 2000.0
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


class TestThoroughPickerRespectsTtftAndItl:
    """Both TTFT and ITL constraints must participate in default and load_match picking."""

    def test_default_picks_config_meeting_both_ttft_and_itl(self):
        """TP1+TP2 ties TP2+TP2 on 8-GPU throughput (64.4), but only TP2+TP2 meets TTFT<=250ms."""
        prefill, decode = _layout_dfs(1, 2)
        dgdr = _make_dgdr(sla=SLASpec(ttft=250.0, itl=50.0))

        result = _pick_thorough_best_config(
            prefill, decode, "default", 250.0, 50.0, None, 8, dgdr
        )

        best = result["best_config_df"].iloc[0]
        assert (best["(p)parallel"], best["(d)parallel"]) == ("tp2", "tp2")
        assert best["ttft"] == 200.0
        assert best["tpot"] == 10.0
        assert best["num_total_gpus"] == 4
        assert result["best_latencies"]["ttft"] == 200.0
        assert result["best_latencies"]["tpot"] == 10.0

    def test_load_match_picks_lowest_gpu_config_meeting_both_ttft_and_itl(self):
        """At 0.1 req/s, TP1+TP1 uses 2 GPUs but misses TTFT (400ms); TP2+TP1 meets both on 3 GPUs."""
        prefill, decode = _layout_dfs(1, 2)
        dgdr = _make_dgdr(
            workload=WorkloadSpec(isl=4000, osl=1000, requestRate=0.1),
            sla=SLASpec(ttft=250.0, itl=50.0),
        )

        result = _pick_thorough_best_config(
            prefill, decode, "load_match", 250.0, 50.0, None, 8, dgdr
        )

        best = result["best_config_df"].iloc[0]
        assert (best["(p)parallel"], best["(d)parallel"]) == ("tp2", "tp1")
        assert best["ttft"] == 200.0
        assert best["tpot"] == 10.0
        assert best["num_total_gpus"] == 3
        assert best["replicas_needed"] == 1
        assert best["total_gpus_needed"] == 3
        assert result["best_latencies"]["ttft"] == 200.0
        assert result["best_latencies"]["tpot"] == 10.0

    def test_none_ttft_or_itl_targets_remain_supported(self):
        """Missing TTFT or ITL targets apply only the non-None constraint without failing."""
        prefill, decode = _layout_dfs(1, 2)
        dgdr_default = _make_dgdr()
        dgdr_lm = _make_dgdr(
            workload=WorkloadSpec(isl=4000, osl=1000, requestRate=0.1),
        )

        # Only TTFT set (ITL is None)
        res_ttft_only = _pick_thorough_best_config(
            prefill, decode, "load_match", 250.0, None, None, 8, dgdr_lm
        )
        best_ttft_only = res_ttft_only["best_config_df"].iloc[0]
        assert (best_ttft_only["(p)parallel"], best_ttft_only["(d)parallel"]) == (
            "tp2",
            "tp1",
        )

        # Only ITL set (TTFT is None)
        res_itl_only = _pick_thorough_best_config(
            prefill, decode, "load_match", None, 50.0, None, 8, dgdr_lm
        )
        best_itl_only = res_itl_only["best_config_df"].iloc[0]
        assert (best_itl_only["(p)parallel"], best_itl_only["(d)parallel"]) == (
            "tp1",
            "tp1",
        )

        # Neither TTFT nor ITL set
        res_unconstrained_default = _pick_thorough_best_config(
            prefill, decode, "default", None, None, None, 8, dgdr_default
        )
        assert not res_unconstrained_default["best_config_df"].empty

        res_unconstrained_lm = _pick_thorough_best_config(
            prefill, decode, "load_match", None, None, None, 8, dgdr_lm
        )
        assert not res_unconstrained_lm["best_config_df"].empty

    def test_unachievable_ttft_falls_back_to_closest_while_respecting_itl(self):
        """When no prefill meets TTFT (150ms), fallback prefers closest TTFT (200ms over 400ms)."""
        prefill, decode = _layout_dfs(1, 2)
        dgdr_default = _make_dgdr(sla=SLASpec(ttft=150.0, itl=50.0))
        dgdr_lm = _make_dgdr(
            workload=WorkloadSpec(isl=4000, osl=1000, requestRate=0.1),
            sla=SLASpec(ttft=150.0, itl=50.0),
        )

        res_default = _pick_thorough_best_config(
            prefill, decode, "default", 150.0, 50.0, None, 8, dgdr_default
        )
        best_default = res_default["best_config_df"].iloc[0]
        assert (best_default["(p)parallel"], best_default["(d)parallel"]) == (
            "tp2",
            "tp2",
        )
        assert best_default["ttft"] == 200.0

        res_lm = _pick_thorough_best_config(
            prefill, decode, "load_match", 150.0, 50.0, None, 8, dgdr_lm
        )
        best_lm = res_lm["best_config_df"].iloc[0]
        assert (best_lm["(p)parallel"], best_lm["(d)parallel"]) == ("tp2", "tp1")
        assert best_lm["ttft"] == 200.0

    def test_unachievable_itl_falls_back_to_closest_while_respecting_ttft(self):
        """When ITL is unachievable (5ms vs 10ms), fallback still prefers TTFT-compliant prefill."""
        prefill, decode = _layout_dfs(1, 2)
        dgdr_default = _make_dgdr(sla=SLASpec(ttft=250.0, itl=5.0))
        dgdr_lm = _make_dgdr(
            workload=WorkloadSpec(isl=4000, osl=1000, requestRate=0.1),
            sla=SLASpec(ttft=250.0, itl=5.0),
        )

        res_default = _pick_thorough_best_config(
            prefill, decode, "default", 250.0, 5.0, None, 8, dgdr_default
        )
        best_default = res_default["best_config_df"].iloc[0]
        assert (best_default["(p)parallel"], best_default["(d)parallel"]) == (
            "tp2",
            "tp2",
        )
        assert best_default["ttft"] == 200.0
        assert best_default["tpot"] == 10.0

        res_lm = _pick_thorough_best_config(
            prefill, decode, "load_match", 250.0, 5.0, None, 8, dgdr_lm
        )
        best_lm = res_lm["best_config_df"].iloc[0]
        assert (best_lm["(p)parallel"], best_lm["(d)parallel"]) == ("tp2", "tp1")
        assert best_lm["ttft"] == 200.0
        assert best_lm["tpot"] == 10.0

    def test_default_excludes_layouts_exceeding_gpu_budget(self):
        """TP8+TP2 meets TTFT<=100ms (50ms) but needs 10 GPUs > 8; default falls back to TP2+TP2."""
        prefill, decode = _layout_dfs(2, 8)
        dgdr = _make_dgdr(sla=SLASpec(ttft=100.0, itl=50.0))

        result = _pick_thorough_best_config(
            prefill, decode, "default", 100.0, 50.0, None, 8, dgdr
        )

        best = result["best_config_df"].iloc[0]
        assert (best["(p)parallel"], best["(d)parallel"]) == ("tp2", "tp2")
        assert best["num_total_gpus"] == 4

    def test_load_match_caps_replicas_within_gpu_ceiling_on_sla_fallback(self):
        """TTFT-violating but TPOT-compliant candidate still respects max_total_gpus and reports load_served_pct."""
        prefill, decode = _layout_dfs(1)
        dgdr = _make_dgdr(
            workload=WorkloadSpec(isl=4000, osl=1000, requestRate=100.0),
            sla=SLASpec(ttft=250.0, itl=50.0),
        )

        result = _pick_thorough_best_config(
            prefill, decode, "load_match", 250.0, 50.0, None, 8, dgdr
        )

        best = result["best_config_df"].iloc[0]
        assert best["ttft"] == 400.0
        assert best["tpot"] == 10.0
        assert best["replicas_needed"] == 4
        assert best["total_gpus_needed"] == 8
        assert "load_served_pct" in best.index
        assert 0.0 < best["load_served_pct"] < 100.0
        assert result["best_latencies"]["replicas_needed"] == 4
        assert result["best_latencies"]["total_gpus_needed"] == 8
        assert result["best_latencies"]["load_served_pct"] == pytest.approx(
            best["load_served_pct"]
        )

    def test_load_match_sla_fallback_preserves_violation_ranking_under_gpu_ceiling(
        self,
    ):
        """Under SLA fallback, GPU ceiling filters or caps replicas while preserving normalized-violation order."""
        prefill, decode = _layout_dfs(1, 2)

        # Capping path: all pairs violate TTFT<=150ms and exceed 8 GPUs at 100 req/s.
        # TP2 prefill (200ms) must still beat TP1 prefill (400ms), capped within 8 GPUs.
        dgdr_capped = _make_dgdr(
            workload=WorkloadSpec(isl=4000, osl=1000, requestRate=100.0),
            sla=SLASpec(ttft=150.0, itl=50.0),
        )
        res_capped = _pick_thorough_best_config(
            prefill, decode, "load_match", 150.0, 50.0, None, 8, dgdr_capped
        )
        best_capped = res_capped["best_config_df"].iloc[0]
        assert (best_capped["(p)parallel"], best_capped["(d)parallel"]) == (
            "tp2",
            "tp2",
        )
        assert best_capped["ttft"] == 200.0
        assert best_capped["replicas_needed"] == 2
        assert best_capped["total_gpus_needed"] == 8
        assert 0.0 < best_capped["load_served_pct"] < 100.0

        # Filtering path: at 0.3 req/s with 7 GPUs, TP2 prefill pairs need 8-9 GPUs
        # (> 7) so they are filtered out in favor of TP1 pairs that fit in 6 GPUs.
        dgdr_filtered = _make_dgdr(
            hardware=HardwareSpec(gpuSku="h200_sxm", totalGpus=7, numGpusPerNode=8),
            workload=WorkloadSpec(isl=4000, osl=1000, requestRate=0.3),
            sla=SLASpec(ttft=150.0, itl=50.0),
        )
        res_filtered = _pick_thorough_best_config(
            prefill, decode, "load_match", 150.0, 50.0, None, 7, dgdr_filtered
        )
        best_filtered = res_filtered["best_config_df"].iloc[0]
        assert best_filtered["total_gpus_needed"] <= 7
        assert "load_served_pct" not in best_filtered.index
