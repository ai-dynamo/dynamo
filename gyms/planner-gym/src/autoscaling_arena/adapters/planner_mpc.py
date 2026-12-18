# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dynamo-MPC on the Gym's engine seam.

The controller is the Planner's own (``dynamo.planner.core.mpc_scaling``). Here
it takes the Gym's replay contract: no regression bootstrap, and the identity
its results are recorded with.
"""

from __future__ import annotations

from autoscaling_arena.adapters._regression_bootstrap import _NoopRegressionBootstrap
from autoscaling_arena.policy_contracts import POLICY_CONTRACTS

from dynamo.planner.core import mpc_scaling
from dynamo.planner.core.mpc_scaling import (
    AISCapacityModel,
    CapacityModel,
    RooflineCapacityModel,
    _ArrivalForecaster,
)


class MPCAutoscaler(_NoopRegressionBootstrap, mpc_scaling.MPCAutoscaler):
    """The Planner's MPC controller as a Gym autoscaler."""

    policy_contract = POLICY_CONTRACTS["mpc"]


__all__ = [
    "AISCapacityModel",
    "CapacityModel",
    "MPCAutoscaler",
    "RooflineCapacityModel",
    "_ArrivalForecaster",
]
