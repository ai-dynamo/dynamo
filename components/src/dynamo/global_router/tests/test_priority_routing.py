#  SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#  SPDX-License-Identifier: Apache-2.0

"""Tests for priority-based pool routing in the global router."""

import json
from pathlib import Path

import pytest

from dynamo.global_router.pool_selection import (
    DecodePoolSelectionStrategy,
    GlobalRouterConfig,
    PrefillPoolSelectionStrategy,
    PriorityPoolOverride,
    _apply_priority_overrides,
    get_priority_retry_order,
    load_config,
)

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.parallel,
    pytest.mark.unit,
]

# --- _apply_priority_overrides & retry order tests ---

_SINGLE_RULE = (PriorityPoolOverride(min_priority=5, max_priority=10, target_pool=1),)
_OVERLAPPING_RULES = (
    PriorityPoolOverride(min_priority=1, max_priority=10, target_pool=1),
    PriorityPoolOverride(min_priority=5, max_priority=20, target_pool=2),
)


class TestApplyPriorityOverrides:
    @pytest.mark.parametrize(
        ("base_pool", "priority", "rules", "expected"),
        [
            (0, None, _SINGLE_RULE, 0),
            (0, 5, [], 0),
            (3, None, [], 3),
            (
                0,
                10,
                [PriorityPoolOverride(min_priority=5, max_priority=15, target_pool=2)],
                2,
            ),
            (
                0,
                20,
                [PriorityPoolOverride(min_priority=5, max_priority=15, target_pool=2)],
                0,
            ),
            (0, 7, _OVERLAPPING_RULES, 1),  # first matching rule wins
            (0, 5, _SINGLE_RULE, 1),  # inclusive lower boundary
            (0, 10, _SINGLE_RULE, 1),  # inclusive upper boundary
            (0, 4, _SINGLE_RULE, 0),
            (0, 11, _SINGLE_RULE, 0),
        ],
    )
    def test_apply_priority_overrides(self, base_pool, priority, rules, expected):
        assert _apply_priority_overrides(base_pool, priority, rules) == expected


class TestPriorityRetryOrder:
    @pytest.mark.parametrize(
        ("selected_pool", "priorities", "enabled", "expected"),
        [
            (2, [0, 1, 2], False, [2]),
            (2, [0, 1, 2], True, [2, 1, 0]),
            (0, [0, 1, 2], True, [0]),
            (0, [10, 0, 5], True, [0, 2, 1]),
            (3, [0, 1, 1, 2], True, [3, 1, 2, 0]),
        ],
    )
    def test_get_priority_retry_order(
        self, selected_pool, priorities, enabled, expected
    ):
        assert get_priority_retry_order(selected_pool, priorities, enabled) == expected


# --- Prefill / Decode selection with priority ---


def _make_prefill_strategy(
    num_pools=2, priority_overrides=None
) -> PrefillPoolSelectionStrategy:
    return PrefillPoolSelectionStrategy(
        ttft_min_ms=10,
        ttft_max_ms=3000,
        ttft_resolution=2,
        isl_min=0,
        isl_max=32000,
        isl_resolution=2,
        prefill_pool_mapping=[[0, 1], [0, 1]],
        priority_overrides=priority_overrides or [],
    )


def _make_decode_strategy(
    num_pools=2, priority_overrides=None
) -> DecodePoolSelectionStrategy:
    return DecodePoolSelectionStrategy(
        itl_min_ms=10,
        itl_max_ms=500,
        itl_resolution=2,
        context_length_min=0,
        context_length_max=32000,
        context_length_resolution=2,
        decode_pool_mapping=[[0, 1], [0, 1]],
        priority_overrides=priority_overrides or [],
    )


_DISAGG_OVERRIDE = (
    PriorityPoolOverride(min_priority=10, max_priority=100, target_pool=1),
)


class TestDisaggSelectPoolWithPriority:
    @pytest.mark.parametrize(
        ("strategy", "select_kwargs", "expected"),
        [
            (
                _make_prefill_strategy(priority_overrides=list(_DISAGG_OVERRIDE)),
                {"isl": 100, "ttft_target_ms": 50, "priority": 50},
                1,
            ),
            (
                _make_prefill_strategy(priority_overrides=list(_DISAGG_OVERRIDE)),
                {"isl": 100, "ttft_target_ms": 50},
                0,
            ),
            (
                _make_prefill_strategy(priority_overrides=list(_DISAGG_OVERRIDE)),
                {"isl": 100, "ttft_target_ms": 50, "priority": 5},
                0,
            ),
            (
                _make_prefill_strategy(),
                {"isl": 100, "ttft_target_ms": 50, "priority": 50},
                0,
            ),
            (
                _make_decode_strategy(priority_overrides=list(_DISAGG_OVERRIDE)),
                {"context_length": 100, "itl_target_ms": 20, "priority": 50},
                1,
            ),
            (
                _make_decode_strategy(priority_overrides=list(_DISAGG_OVERRIDE)),
                {"context_length": 100, "itl_target_ms": 20},
                0,
            ),
        ],
    )
    def test_select_pool(self, strategy, select_kwargs, expected):
        assert strategy.select_pool(**select_kwargs) == expected


# --- Config loading & validation tests ---


def _write_config(tmp_dir: Path, config_data: dict) -> Path:
    config_path = tmp_dir / "config.json"
    config_path.write_text(json.dumps(config_data))
    return config_path


def _base_config(**overrides) -> dict:
    config = {
        "num_prefill_pools": 2,
        "num_decode_pools": 2,
        "prefill_pool_dynamo_namespaces": ["ns-prefill-0", "ns-prefill-1"],
        "decode_pool_dynamo_namespaces": ["ns-decode-0", "ns-decode-1"],
        "prefill_pool_selection_strategy": {
            "isl_min": 0,
            "isl_max": 32000,
            "isl_resolution": 2,
            "ttft_min": 10,
            "ttft_max": 3000,
            "ttft_resolution": 2,
            "prefill_pool_mapping": [[0, 1], [0, 1]],
        },
        "decode_pool_selection_strategy": {
            "context_length_min": 0,
            "context_length_max": 32000,
            "context_length_resolution": 2,
            "itl_min": 10,
            "itl_max": 500,
            "itl_resolution": 2,
            "decode_pool_mapping": [[0, 1], [0, 1]],
        },
    }
    config.update(overrides)
    return config


def _disagg_router_config(**overrides) -> GlobalRouterConfig:
    kwargs: dict = {
        "mode": "disagg",
        "num_prefill_pools": 2,
        "num_decode_pools": 2,
        "prefill_pool_dynamo_namespaces": ["a", "b"],
        "decode_pool_dynamo_namespaces": ["c", "d"],
        "prefill_pool_selection_strategy": _make_prefill_strategy(),
        "decode_pool_selection_strategy": _make_decode_strategy(),
    }
    kwargs.update(overrides)
    return GlobalRouterConfig(**kwargs)


class TestLoadAndValidateDisaggPriorityConfig:
    def test_load_defaults_and_explicit_priority_settings(self, tmp_path):
        default_cfg = load_config(_write_config(tmp_path, _base_config()))
        assert default_cfg.mode == "disagg"
        assert default_cfg.enable_priority_retry is False
        assert default_cfg.prefill_pool_priorities == [0, 1]
        assert default_cfg.decode_pool_priorities == [0, 1]
        assert default_cfg.prefill_pool_selection_strategy.priority_overrides == []
        assert default_cfg.decode_pool_selection_strategy.priority_overrides == []

        explicit_data = _base_config(
            enable_priority_retry=True,
            prefill_pool_priorities=[10, 0],
            decode_pool_priorities=[5, 1],
        )
        explicit_data["prefill_pool_selection_strategy"]["priority_overrides"] = [
            {"min_priority": 10, "max_priority": 100, "target_pool": 1}
        ]
        explicit_data["decode_pool_selection_strategy"]["priority_overrides"] = [
            {"min_priority": 5, "max_priority": 50, "target_pool": 0}
        ]
        explicit_cfg = load_config(_write_config(tmp_path, explicit_data))
        assert explicit_cfg.enable_priority_retry is True
        assert explicit_cfg.prefill_pool_priorities == [10, 0]
        assert explicit_cfg.decode_pool_priorities == [5, 1]
        assert (
            explicit_cfg.prefill_pool_selection_strategy.priority_overrides[
                0
            ].target_pool
            == 1
        )
        assert (
            explicit_cfg.decode_pool_selection_strategy.priority_overrides[
                0
            ].target_pool
            == 0
        )

    @pytest.mark.parametrize(
        ("overrides", "match"),
        [
            (
                {
                    "prefill_pool_selection_strategy": _make_prefill_strategy(
                        priority_overrides=[
                            PriorityPoolOverride(
                                min_priority=1, max_priority=10, target_pool=1
                            )
                        ]
                    )
                },
                None,
            ),
            (
                {
                    "prefill_pool_selection_strategy": _make_prefill_strategy(
                        priority_overrides=[
                            PriorityPoolOverride(
                                min_priority=1, max_priority=10, target_pool=5
                            )
                        ]
                    )
                },
                "invalid target_pool",
            ),
            (
                {
                    "decode_pool_selection_strategy": _make_decode_strategy(
                        priority_overrides=[
                            PriorityPoolOverride(
                                min_priority=1, max_priority=10, target_pool=3
                            )
                        ]
                    )
                },
                "invalid target_pool",
            ),
            (
                {
                    "prefill_pool_selection_strategy": _make_prefill_strategy(
                        priority_overrides=[
                            PriorityPoolOverride(
                                min_priority=20, max_priority=5, target_pool=1
                            )
                        ]
                    )
                },
                "min_priority",
            ),
            ({"prefill_pool_priorities": [0]}, "prefill_pool_priorities length"),
            ({"decode_pool_priorities": [0, "1"]}, r"decode_pool_priorities\[1\]"),
            ({"enable_priority_retry": "yes"}, "enable_priority_retry"),
        ],
    )
    def test_validate_priority_config(self, overrides, match):
        config = _disagg_router_config(**overrides)
        if match is None:
            config.validate()
        else:
            with pytest.raises(ValueError, match=match):
                config.validate()
