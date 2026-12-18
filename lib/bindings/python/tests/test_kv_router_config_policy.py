# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""KvRouterConfig JSON serialization and resolved default-policy parameters."""

import json

import pytest

from dynamo.llm import KvRouterConfig

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.parallel,
    pytest.mark.pre_merge,
    pytest.mark.router,
    pytest.mark.unit,
]

NON_DEFAULT_PARAMETERS = {
    "cache_threshold": 0.75,
    "balance_abs_threshold": 16.0,
    "balance_rel_threshold": 1.5,
}


def _non_default_config() -> KvRouterConfig:
    return KvRouterConfig(
        **NON_DEFAULT_PARAMETERS,
        router_queue_threshold=0.8,
        router_queue_policy="wspt",
        router_track_output_blocks=True,
        router_ttl_secs=60.0,
    )


def test_to_json_round_trip_is_idempotent() -> None:
    config = _non_default_config()
    text = config.to_json()
    data = json.loads(text)
    assert {name: data[name] for name in NON_DEFAULT_PARAMETERS} == pytest.approx(
        NON_DEFAULT_PARAMETERS
    )
    assert data["router_queue_policy"] == "wspt"
    # Process-local fields are dropped by design.
    assert "router_prefill_policy" not in data
    # The object has no __eq__, so compare serialized forms.
    assert KvRouterConfig.from_json(text).to_json() == text


def test_router_queue_policy_keeps_fcfs_default_and_accepts_edf() -> None:
    # Configured policy classes default to EDF; the router-wide policy stays FCFS.
    assert json.loads(KvRouterConfig().to_json())["router_queue_policy"] == "fcfs"
    text = KvRouterConfig(router_queue_policy="edf").to_json()
    assert json.loads(text)["router_queue_policy"] == "edf"
    assert KvRouterConfig.from_json(text).to_json() == text
    with pytest.raises(ValueError, match="expected 'edf', 'fcfs', 'lcfs', or 'wspt'"):
        KvRouterConfig(router_queue_policy="random")


def test_policy_parameters_resolve_every_worker_type() -> None:
    config = _non_default_config()
    for worker_type in ("aggregated", "prefill", "decode"):
        parameters = config.policy_parameters(worker_type)
        assert set(parameters) == set(NON_DEFAULT_PARAMETERS)
        assert all(isinstance(value, float) for value in parameters.values())
        assert parameters == pytest.approx(NON_DEFAULT_PARAMETERS), worker_type

    for worker_type in ("encode", "Aggregated"):
        with pytest.raises(ValueError, match="worker_type"):
            config.policy_parameters(worker_type)


def test_policy_parameters_rejects_a_selected_policy_instance(tmp_path, monkeypatch):
    # A selected instance's own parameters (credit 3.0 here) are not resolved,
    # so the startup map is not reported for the role it serves.
    monkeypatch.delenv("DYN_ROUTER_WORKER_SELECTION_POLICY", raising=False)
    policy = tmp_path / "router_policy.yaml"
    policy.write_text(
        "worker_selection:\n"
        "  aggregated: tuned\n"
        "  instances:\n"
        "    - name: tuned\n"
        "      type: dynamo-default-cost-fn\n"
        "      parameters:\n"
        "        overlap_score_credit: 3.0\n",
        encoding="utf-8",
    )
    config = KvRouterConfig(router_policy_config=str(policy))

    with pytest.raises(ValueError, match="selects worker-selection policy instance"):
        config.policy_parameters("aggregated")
    assert config.policy_parameters("prefill") == KvRouterConfig().policy_parameters(
        "prefill"
    )

    monkeypatch.setenv("DYN_ROUTER_WORKER_SELECTION_POLICY", "tuned")
    with pytest.raises(ValueError, match="selects worker-selection policy instance"):
        KvRouterConfig().policy_parameters("decode")
