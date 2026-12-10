#  SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#  SPDX-License-Identifier: Apache-2.0

"""Tests for aggregated (agg) mode pool routing in the global router."""

import json
from pathlib import Path

import pytest

from dynamo.global_router.pool_selection import (
    AggPoolSelectionStrategy,
    GlobalRouterConfig,
    PriorityPoolOverride,
    load_config,
)

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.parallel,
    pytest.mark.unit,
]


# --- Helpers ---


def _make_agg_strategy(
    num_pools=2, priority_overrides=None
) -> AggPoolSelectionStrategy:
    return AggPoolSelectionStrategy(
        ttft_min_ms=10,
        ttft_max_ms=3000,
        ttft_resolution=2,
        itl_min_ms=5,
        itl_max_ms=200,
        itl_resolution=2,
        agg_pool_mapping=[[0, 1], [1, 1]],
        priority_overrides=priority_overrides or [],
    )


def _write_config(tmp_dir: Path, config_data: dict) -> Path:
    config_path = tmp_dir / "config.json"
    config_path.write_text(json.dumps(config_data))
    return config_path


def _agg_base_config(**overrides) -> dict:
    config = {
        "mode": "agg",
        "num_agg_pools": 2,
        "agg_pool_dynamo_namespaces": ["ns-agg-0", "ns-agg-1"],
        "agg_pool_selection_strategy": {
            "ttft_min": 10,
            "ttft_max": 3000,
            "ttft_resolution": 2,
            "itl_min": 5,
            "itl_max": 200,
            "itl_resolution": 2,
            "agg_pool_mapping": [[0, 1], [1, 1]],
        },
    }
    config.update(overrides)
    return config


# --- AggPoolSelectionStrategy tests ---

_OVERRIDE_RULE = (
    PriorityPoolOverride(min_priority=10, max_priority=100, target_pool=0),
)

_CUSTOM_3X3_STRATEGY = AggPoolSelectionStrategy(
    ttft_min_ms=10,
    ttft_max_ms=3010,
    ttft_resolution=3,
    itl_min_ms=10,
    itl_max_ms=100,
    itl_resolution=3,
    agg_pool_mapping=[[0, 1, 2], [1, 2, 0], [2, 0, 1]],
)

_ISL_STRATEGY = AggPoolSelectionStrategy(
    ttft_min_ms=1,
    ttft_max_ms=10000,
    ttft_resolution=1,
    itl_min_ms=1,
    itl_max_ms=100,
    itl_resolution=1,
    agg_pool_mapping=[[[0]], [[1]]],
    isl_min=0,
    isl_max=24576,
    isl_resolution=2,
)


class TestAggPoolSelection:
    """Tests for the TTFT x ITL (and optional ISL / priority) grid selection."""

    @pytest.mark.parametrize(
        ("strategy", "select_kwargs", "expected_pool"),
        [
            # Default 2x2 grid [[0, 1], [1, 1]]
            (_make_agg_strategy(), {"ttft_target_ms": 100, "itl_target_ms": 10}, 0),
            (_make_agg_strategy(), {"ttft_target_ms": 100, "itl_target_ms": 150}, 1),
            (_make_agg_strategy(), {"ttft_target_ms": 2000, "itl_target_ms": 10}, 1),
            (_make_agg_strategy(), {"ttft_target_ms": 2000, "itl_target_ms": 150}, 1),
            # Midpoint defaults when targets are omitted
            (_make_agg_strategy(), {"itl_target_ms": 10}, 1),
            (_make_agg_strategy(), {"ttft_target_ms": 100}, 1),
            (_make_agg_strategy(), {}, 1),
            # Clamping below min / above max
            (_make_agg_strategy(), {"ttft_target_ms": 0, "itl_target_ms": 0}, 0),
            (
                _make_agg_strategy(),
                {"ttft_target_ms": 10000, "itl_target_ms": 1000},
                1,
            ),
            # Priority overrides vs grid fallback
            (
                _make_agg_strategy(priority_overrides=list(_OVERRIDE_RULE)),
                {"ttft_target_ms": 2000, "itl_target_ms": 150, "priority": 50},
                0,
            ),
            (
                _make_agg_strategy(priority_overrides=list(_OVERRIDE_RULE)),
                {"ttft_target_ms": 2000, "itl_target_ms": 150},
                1,
            ),
            (
                _make_agg_strategy(priority_overrides=list(_OVERRIDE_RULE)),
                {"ttft_target_ms": 2000, "itl_target_ms": 150, "priority": 5},
                1,
            ),
            (
                _make_agg_strategy(),
                {"ttft_target_ms": 100, "itl_target_ms": 10, "priority": 50},
                0,
            ),
            # ISL 3D grid
            (_ISL_STRATEGY, {"isl": 4096}, 0),
            (_ISL_STRATEGY, {"isl": 16384}, 1),
            # Custom 3x3 mapping
            (_CUSTOM_3X3_STRATEGY, {"ttft_target_ms": 100, "itl_target_ms": 15}, 0),
            (_CUSTOM_3X3_STRATEGY, {"ttft_target_ms": 100, "itl_target_ms": 90}, 2),
            (_CUSTOM_3X3_STRATEGY, {"ttft_target_ms": 1500, "itl_target_ms": 55}, 2),
            (_CUSTOM_3X3_STRATEGY, {"ttft_target_ms": 2500, "itl_target_ms": 15}, 2),
        ],
    )
    def test_select_pool(self, strategy, select_kwargs, expected_pool):
        assert strategy.select_pool(**select_kwargs) == expected_pool


# --- GlobalRouterConfig agg validation tests ---


def _agg_router_config(**overrides) -> GlobalRouterConfig:
    kwargs: dict = {
        "mode": "agg",
        "num_agg_pools": 2,
        "agg_pool_dynamo_namespaces": ["a", "b"],
        "agg_pool_selection_strategy": _make_agg_strategy(),
    }
    kwargs.update(overrides)
    return GlobalRouterConfig(**kwargs)


class TestAggConfigValidation:
    def test_valid_agg_config_defaults_priorities_to_pool_order(self):
        config = _agg_router_config()
        config.validate()
        assert config.agg_pool_priorities == [0, 1]

    @pytest.mark.parametrize(
        ("config", "match"),
        [
            (_agg_router_config(num_agg_pools=None), "num_agg_pools required"),
            (
                _agg_router_config(agg_pool_dynamo_namespaces=None),
                "agg_pool_dynamo_namespaces required",
            ),
            (
                _agg_router_config(agg_pool_selection_strategy=None),
                "agg_pool_selection_strategy required",
            ),
            (
                _agg_router_config(num_agg_pools=3),
                "num_agg_pools.*does not match",
            ),
            (
                _agg_router_config(
                    agg_pool_selection_strategy=AggPoolSelectionStrategy(
                        ttft_min_ms=10,
                        ttft_max_ms=3000,
                        ttft_resolution=2,
                        itl_min_ms=5,
                        itl_max_ms=200,
                        itl_resolution=2,
                        agg_pool_mapping=[[0, 5], [0, 1]],
                    )
                ),
                "Invalid agg pool index",
            ),
            (
                _agg_router_config(
                    agg_pool_selection_strategy=AggPoolSelectionStrategy(
                        ttft_min_ms=10,
                        ttft_max_ms=3000,
                        ttft_resolution=3,
                        itl_min_ms=5,
                        itl_max_ms=200,
                        itl_resolution=2,
                        agg_pool_mapping=[[0, 1], [0, 1]],
                    )
                ),
                "agg_pool_mapping rows.*does not match",
            ),
            (
                _agg_router_config(
                    agg_pool_selection_strategy=AggPoolSelectionStrategy(
                        ttft_min_ms=10,
                        ttft_max_ms=3000,
                        ttft_resolution=2,
                        itl_min_ms=5,
                        itl_max_ms=200,
                        itl_resolution=3,
                        agg_pool_mapping=[[0, 1], [0, 1]],
                    )
                ),
                "agg_pool_mapping row.*does not match",
            ),
            (
                _agg_router_config(
                    agg_pool_selection_strategy=_make_agg_strategy(
                        priority_overrides=[
                            PriorityPoolOverride(
                                min_priority=1, max_priority=10, target_pool=5
                            )
                        ]
                    )
                ),
                "invalid target_pool",
            ),
            (
                _agg_router_config(
                    agg_pool_selection_strategy=_make_agg_strategy(
                        priority_overrides=[
                            PriorityPoolOverride(
                                min_priority=20, max_priority=5, target_pool=1
                            )
                        ]
                    )
                ),
                "min_priority",
            ),
            (GlobalRouterConfig(mode="invalid"), "Unknown mode"),
            (
                _agg_router_config(
                    agg_pool_selection_strategy=AggPoolSelectionStrategy(
                        ttft_min_ms=3000,
                        ttft_max_ms=10,
                        ttft_resolution=2,
                        itl_min_ms=5,
                        itl_max_ms=200,
                        itl_resolution=2,
                        agg_pool_mapping=[[0, 1], [0, 1]],
                    )
                ),
                "ttft_min_ms.*must be less than",
            ),
            (
                _agg_router_config(
                    agg_pool_selection_strategy=AggPoolSelectionStrategy(
                        ttft_min_ms=10,
                        ttft_max_ms=3000,
                        ttft_resolution=2,
                        itl_min_ms=200,
                        itl_max_ms=5,
                        itl_resolution=2,
                        agg_pool_mapping=[[0, 1], [0, 1]],
                    )
                ),
                "itl_min_ms.*must be less than",
            ),
            (
                _agg_router_config(agg_pool_priorities=[0]),
                "agg_pool_priorities length",
            ),
            (
                _agg_router_config(agg_pool_priorities=[0, False]),
                r"agg_pool_priorities\[1\]",
            ),
        ],
    )
    def test_invalid_agg_config_raises(self, config, match):
        with pytest.raises(ValueError, match=match):
            config.validate()

    def test_isl_fields_must_be_configured_together(self):
        strategy = _make_agg_strategy()
        strategy.isl_min = 0
        config = _agg_router_config(agg_pool_selection_strategy=strategy)
        with pytest.raises(ValueError, match="isl_min, isl_max, and isl_resolution"):
            config.validate()
        with pytest.raises(ValueError, match="isl_min, isl_max, and isl_resolution"):
            strategy.select_pool()


# --- Config loading tests ---


class TestLoadAggConfig:
    def test_load_agg_config_and_route(self, tmp_path):
        config = load_config(_write_config(tmp_path, _agg_base_config()))
        assert config.mode == "agg"
        assert config.num_agg_pools == 2
        assert config.agg_pool_dynamo_namespaces == ["ns-agg-0", "ns-agg-1"]
        assert config.agg_pool_selection_strategy is not None
        assert config.agg_pool_selection_strategy.ttft_min_ms == 10
        assert config.agg_pool_selection_strategy.ttft_max_ms == 3000
        assert config.agg_pool_selection_strategy.itl_min_ms == 5
        assert config.agg_pool_selection_strategy.itl_max_ms == 200
        assert config.agg_pool_selection_strategy.priority_overrides == []

        with_overrides = _agg_base_config(
            enable_priority_retry=True,
            agg_pool_priorities=[5, 0],
        )
        with_overrides["agg_pool_selection_strategy"]["priority_overrides"] = [
            {"min_priority": 50, "max_priority": 100, "target_pool": 0}
        ]
        loaded = load_config(_write_config(tmp_path, with_overrides))
        assert loaded.enable_priority_retry is True
        assert loaded.agg_pool_priorities == [5, 0]
        strategy = loaded.agg_pool_selection_strategy
        assert len(strategy.priority_overrides) == 1
        assert strategy.select_pool(ttft_target_ms=100, itl_target_ms=10) == 0
        assert strategy.select_pool(ttft_target_ms=2000, itl_target_ms=150) == 1
        assert (
            strategy.select_pool(ttft_target_ms=2000, itl_target_ms=150, priority=75)
            == 0
        )

    def test_load_agg_config_isl_and_unknown_mode(self, tmp_path):
        config_data = _agg_base_config()
        config_data["agg_pool_selection_strategy"].update(
            {
                "isl_min": 0,
                "isl_max": 24576,
                "isl_resolution": 2,
                "agg_pool_mapping": [[[0, 0], [0, 0]], [[1, 1], [1, 1]]],
            }
        )
        config = load_config(_write_config(tmp_path, config_data))
        strategy = config.agg_pool_selection_strategy
        assert strategy is not None
        assert strategy.select_pool(isl=4096, ttft_target_ms=100, itl_target_ms=10) == 0
        assert (
            strategy.select_pool(isl=16384, ttft_target_ms=100, itl_target_ms=10) == 1
        )

        with pytest.raises(ValueError, match="Unknown mode"):
            load_config(_write_config(tmp_path, {"mode": "invalid"}))
