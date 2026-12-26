# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Startup values and search domains shared by the frontend, AISimulate and Planner."""

import math

DEFAULT_THRESHOLDS = {
    "cache_threshold": 0.5,
    "balance_abs_threshold": 32.0,
    "balance_rel_threshold": 1.1,
}

ROUTER_PUBLIC_TO_LIVE = {key: key for key in DEFAULT_THRESHOLDS}

THRESHOLD_DOMAINS = {
    "cache_threshold": (0.25, 0.5, 0.75),
    "balance_abs_threshold": (16.0, 32.0, 64.0),
    "balance_rel_threshold": (1.0, 1.1, 1.5),
}


def validate_threshold(name: str, value: float) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if name == "cache_threshold" and not 0 <= value <= 1:
        raise ValueError("cache_threshold must be between 0 and 1")
    if name == "balance_abs_threshold" and (value < 0 or not float(value).is_integer()):
        raise ValueError("balance_abs_threshold must be a non-negative integer")
    if name == "balance_rel_threshold" and value < 1:
        raise ValueError("balance_rel_threshold must be at least 1")
