# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Budget settings belong to standalone discovery, not the KV selection policy."""

import pytest

from dynamo.router.args import parse_args

pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]

_ENDPOINT = ["--endpoint", "test.worker.generate"]


def test_replica_budget_is_opt_in(monkeypatch):
    monkeypatch.delenv("DYN_ROUTER_REPLICA_BUDGET", raising=False)
    assert parse_args(_ENDPOINT).router_replica_budget is None
    monkeypatch.setenv("DYN_ROUTER_REPLICA_BUDGET", "1")
    assert parse_args(_ENDPOINT).router_replica_budget == 1
    config = parse_args([*_ENDPOINT, "--router-replica-budget", "2"])
    assert config.router_replica_budget == 2
    assert "router_replica_budget" not in config.kv_router_kwargs()


@pytest.mark.parametrize("value", ["0", "-1", "4294967296"])
def test_invalid_replica_budget(value):
    with pytest.raises(ValueError, match="router-replica-budget"):
        parse_args([*_ENDPOINT, "--router-replica-budget", value])
