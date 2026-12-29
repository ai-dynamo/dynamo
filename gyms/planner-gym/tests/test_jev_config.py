# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from autoscaling_arena.match_config import (
    MatchConfigError,
    feasible_worker_targets,
    load_match_config,
)
from autoscaling_arena.match_runner import (
    MatchPublishError,
    _redact_report_paths,
    execution_signature,
    match_replay_sha256,
    preflight_publish_destinations,
)

pytestmark = [pytest.mark.unit, pytest.mark.gpu_0, pytest.mark.pre_merge]


def load_example(tmp_path, changes=None, edit=None):
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "configs/match.jev.example.yaml").read_text())
    config["backend"]["planner_config"] = str(root / "configs/planner.sim.example.yaml")
    config["backend"]["autoscalers"][0]["config"].update(changes or {})
    if edit is not None:
        edit(config)
    path = tmp_path / "match.yaml"
    path.write_text(yaml.safe_dump(config))
    return load_match_config(path)


def test_jev_pilot_defaults_and_matrix(tmp_path):
    config = load_example(tmp_path)
    assert config.backend.autoscalers[0].type == "jev"
    assert config.backend.autoscalers[0].config["max_prefill"] == 16
    assert config.backend.autoscalers[0].config["min_confidence"] == 0


def test_hosted_provider_stays_out_of_the_resolved_config(tmp_path):
    # The hosted provider is the default; only a self-hosted entry resolves it.
    hosted = load_example(tmp_path).to_dict()["backend"]["autoscalers"][0]
    assert "provider" not in hosted["config"]
    agent = load_example(
        tmp_path,
        {"provider": "self_hosted", "model": "open-model", "base_url": "http://[::1]"},
        lambda config: config["backend"]["replay"].update(
            telemetry_sample_interval_s=5
        ),
    ).to_dict()["backend"]["autoscalers"][0]
    assert agent["config"]["provider"] == "self_hosted"


def test_dynamo_agent_example_selects_the_self_hosted_model():
    root = Path(__file__).resolve().parents[1]
    config = load_match_config(root / "configs/match.dynamo-agent.example.yaml")
    agent = config.backend.autoscalers[0]
    assert (agent.name, agent.type) == ("dynamo-agent", "jev")
    assert agent.config["provider"] == "self_hosted"
    assert agent.config["model"] == "PelaAI/KnowLine-31B-Gen1"
    assert config.backend.replay.telemetry_sample_interval_s == 5


def test_self_hosted_endpoint_survives_match_resolution(tmp_path):
    config = load_example(
        tmp_path,
        {
            "provider": "self_hosted",
            "base_url": "http://localhost:8123",
            "model": "PelaAI/KnowLine-31B-Gen1",
            "max_calls": 40400,
        },
    )
    parameters = config.backend.autoscalers[0].config
    assert parameters["provider"] == "self_hosted"
    assert parameters["base_url"] == "http://localhost:8123"
    assert parameters["max_calls"] == 40400


def test_self_hosted_jev_needs_only_a_starting_fleet_within_the_budget(tmp_path):
    def asymmetric_workers(config):
        # Four-GPU prefill and eight-GPU decode workers under a 16-GPU budget.
        backend = config["backend"]
        backend["gpu_budget"] = 16
        backend["autoscalers"] = backend["autoscalers"][:1]
        for key in ("tp_size", "moe_tp_size", "moe_ep_size"):
            del backend["engines"]["common"][key]
        backend["engines"]["prefill"]["tp_size"] = 4
        backend["engines"]["decode"]["tp_size"] = 8

    bounds = {"max_prefill": 2, "max_decode": 2}
    self_hosted = {
        "provider": "self_hosted",
        "base_url": "http://localhost:8123",
        "model": "PelaAI/KnowLine-31B-Gen1",
    }
    backend = load_example(
        tmp_path, {**bounds, **self_hosted}, edit=asymmetric_workers
    ).backend
    # Both pools at two workers would need 24 GPUs; the joint choices stop at 16.
    assert set(feasible_worker_targets(backend, backend.autoscalers[0])) == {
        (1, 1),
        (2, 1),
    }
    # Hosted Jev sizes each pool on its own, so both ceilings must fit together.
    with pytest.raises(MatchConfigError, match="maximum fleet requires 24 GPUs"):
        load_example(tmp_path, bounds, edit=asymmetric_workers)


@pytest.mark.parametrize(
    "change",
    [
        {"min_confidence": 1.1},
        {"min_confidence": -1},
        {"timeout_s": 0},
        {"max_calls": 0},
        {"history_ticks": True},
        {"failure_mode": "planner"},
        {"api_key": "do-not-accept-secrets-in-config"},
        {"max_prefill": 33},
        {"min_decode": 2},
        {"model": ""},
        {"provider": "self_hosted"},
        {"base_url": "http://localhost:8123"},
        {"timeout_s": float("nan")},
        {"failure_mode": ["hold"]},
        {"prior_calls": -1},
        {"prior_calls": True},
        {"prior_calls": 601},
        {"replay_decisions": "missing.jsonl"},
        {"replay_decisions_sha256": "0" * 64},
    ],
)
def test_jev_rejects_invalid_or_unsafe_configuration(tmp_path, change):
    with pytest.raises(MatchConfigError):
        load_example(tmp_path, change)


def one_run(config):
    config["evaluations"]["workloads"] = ["staircase"]


def test_recovery_log_is_resolved_and_budget_is_retained(tmp_path):
    source = tmp_path / "previous.jsonl"
    source.write_text("")
    config = load_example(
        tmp_path,
        {
            "prior_calls": 10,
            "max_calls": 600,
            "replay_decisions": "previous.jsonl",
            "replay_decisions_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        },
        edit=one_run,
    )
    parameters = config.backend.autoscalers[0].config
    assert parameters["replay_decisions"] == str(source)
    assert parameters["max_calls"] == 600
    assert parameters["prior_calls"] == 10


def test_recovery_log_must_exist(tmp_path):
    with pytest.raises(MatchConfigError, match="file does not exist"):
        load_example(
            tmp_path,
            {
                "replay_decisions": "missing.jsonl",
                "replay_decisions_sha256": "0" * 64,
            },
        )


SELF_HOSTED = {
    "provider": "self_hosted",
    "base_url": "http://localhost:8123",
    "model": "PelaAI/KnowLine-31B-Gen1",
}


@pytest.mark.parametrize("interval", [None, 10])
def test_self_hosted_requires_five_second_telemetry(tmp_path, interval):
    def change_cadence(config):
        config["backend"]["replay"]["telemetry_sample_interval_s"] = interval

    with pytest.raises(MatchConfigError, match="5-second replay telemetry"):
        load_example(tmp_path, SELF_HOSTED, edit=change_cadence)
    # Hosted Jev does not read replay telemetry, so its cadence stays optional.
    load_example(tmp_path, edit=change_cadence)


@pytest.mark.parametrize("interval", [3, 4.9])
def test_self_hosted_decisions_wait_for_a_telemetry_sample(tmp_path, interval):
    with pytest.raises(MatchConfigError, match="at least the 5-second telemetry"):
        load_example(tmp_path, {**SELF_HOSTED, "poll_interval_s": interval})
    # Unlike MPC, the interval need not be a multiple of the telemetry cadence.
    load_example(tmp_path, {**SELF_HOSTED, "poll_interval_s": 7})
    # Hosted Jev does not read replay telemetry.
    load_example(tmp_path, {"poll_interval_s": interval})


def test_self_hosted_token_requires_https_beyond_loopback(tmp_path):
    remote = {**SELF_HOSTED, "api_key_env": "MODEL_TOKEN"}
    with pytest.raises(MatchConfigError, match="https"):
        load_example(tmp_path, {**remote, "base_url": "http://decision.internal:8123"})
    load_example(tmp_path, {**remote, "base_url": "https://decision.internal:8123"})
    load_example(tmp_path, remote)


def _recovery(source):
    source.write_text("")
    return {
        "replay_decisions": source.name,
        "replay_decisions_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    }


@pytest.mark.parametrize(
    "widen",
    [
        lambda c: c["evaluations"].update(workloads=["staircase", "flash_crowd"]),
        lambda c: c["slo_profiles"].append(
            {"name": "tight", "ttft_ms": 500, "itl_ms": 50}
        ),
        lambda c: c["execution"].update(repetitions=2),
    ],
    ids=["workloads", "slo_profiles", "repetitions"],
)
def test_recovery_log_serves_a_single_run(tmp_path, widen):
    def more_than_one_run(config):
        one_run(config)
        widen(config)

    source = tmp_path / "previous.jsonl"
    with pytest.raises(MatchConfigError, match="replays one run, but .* 2 runs"):
        load_example(tmp_path, _recovery(source), edit=more_than_one_run)
    # The same matrix is fine without a log to replay.
    load_example(tmp_path, edit=more_than_one_run)


def test_recovery_log_cannot_be_a_publish_destination(tmp_path):
    source = tmp_path / "previous.jsonl"

    def publish_over_the_log(config):
        one_run(config)
        config["publish"]["destinations"] = [
            {"type": "json", "path": str(source), "overwrite": True}
        ]

    with pytest.raises(MatchConfigError, match="must not overwrite an input"):
        load_example(tmp_path, _recovery(source), edit=publish_over_the_log)


def test_publication_preflight_protects_the_recovery_log(tmp_path):
    source = tmp_path / "previous.jsonl"
    results = tmp_path / "results.json"

    def publish_beside_the_log(config):
        one_run(config)
        config["publish"] = {
            "artifact_root": str(tmp_path / "artifacts"),
            "destinations": [{"type": "json", "path": str(results), "overwrite": True}],
        }

    config = load_example(tmp_path, _recovery(source), edit=publish_beside_the_log)
    preflight_publish_destinations(config)
    # The destination now resolves to the log a recovery verifies by checksum.
    results.symlink_to(source)
    with pytest.raises(MatchPublishError, match="refusing to overwrite input"):
        preflight_publish_destinations(config)


def test_checkpoint_reuse_requires_the_configured_recovery_log(tmp_path):
    source = tmp_path / "previous.jsonl"
    config = load_example(tmp_path, _recovery(source), edit=one_run)
    signature = execution_signature(config)
    # An unchanged log keeps the signature that guards saved checkpoints.
    assert execution_signature(config) == signature
    source.write_text('{"decision_index": 0}\n')
    with pytest.raises(ValueError, match="does not match replay_decisions_sha256"):
        execution_signature(config)
    # A selection without the agent, such as the Static run alone, replays
    # none of its decisions and does not read its log. One with it still does.
    names = {a.name for a in config.backend.autoscalers}
    agents = {
        a.name for a in config.backend.autoscalers if "replay_decisions" in a.config
    }
    assert agents and names - agents
    assert execution_signature(config, names - agents) == signature
    with pytest.raises(ValueError, match="does not match replay_decisions_sha256"):
        execution_signature(config, agents)


def test_recovery_log_location_stays_out_of_the_portable_digest(tmp_path):
    digests = []
    for name in ("left", "right"):
        root = tmp_path / name
        root.mkdir()
        digests.append(
            match_replay_sha256(
                load_example(root, _recovery(root / "previous.jsonl"), edit=one_run)
            )
        )
    assert digests[0] == digests[1]
    # The log's content is still part of the digest through its checksum.
    other = tmp_path / "other"
    other.mkdir()
    log = other / "previous.jsonl"
    changed = _recovery(log)
    log.write_text("{}\n")
    changed["replay_decisions_sha256"] = hashlib.sha256(log.read_bytes()).hexdigest()
    assert match_replay_sha256(load_example(other, changed, edit=one_run)) != digests[0]


def test_reports_do_not_publish_the_recovery_log_location(tmp_path):
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    source = outside / "previous.jsonl"
    root = tmp_path / "config"
    root.mkdir()
    recovery = _recovery(source)
    recovery["replay_decisions"] = str(source)
    config = load_example(root, recovery, edit=one_run)
    context = SimpleNamespace(
        session_root=tmp_path / "session", external_trace_root=None
    )
    resolved = config.to_dict()["backend"]["autoscalers"][0]["config"]
    assert resolved["replay_decisions"] == str(source)
    redacted = _redact_report_paths(resolved, config, context)
    assert redacted["replay_decisions"] == "<decision-log>"
    assert redacted["replay_decisions_sha256"] == recovery["replay_decisions_sha256"]
