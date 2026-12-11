# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E402

"""Dynamo-MPC and Dynamo-Agent through ``aisimulate predict`` and
``aisimulate recommend`` with ``--stack dynamo``.

One aggregated worker receives 120 requests per second, more than it serves
within the SLA, so a policy that runs adds workers and a fixed fleet stays at
one. The decision endpoint of the Agent is a local server that always answers
with the largest fleet it is offered.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
import yaml

pytest.importorskip(
    "aisim.config.cli",
    reason="AISimulate is an optional Dynamo simulation dependency",
)

pytestmark = [
    pytest.mark.e2e,
    pytest.mark.pre_merge,
    pytest.mark.parallel,
    pytest.mark.planner,
    pytest.mark.gpu_0,
]

_TINY_MODEL = (
    Path(__file__).resolve().parent / "configs/unified_cli/fixtures/tiny-model"
)
_REQUESTS_PER_SECOND = 120.0
_SECONDS = 30
_PLUGINS = {
    "mpc_scaling": "builtin_mpc_propose",
    "agent_scaling": "builtin_agent_propose",
}


class _DecisionEndpoint(ThreadingHTTPServer):
    """Answers every decision with the fleet of the most decode workers."""

    def __init__(self) -> None:
        # Port 0: the system picks a free one.
        super().__init__(("127.0.0.1", 0), _DecisionHandler)
        self.chosen_decode_workers: list[int] = []

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server_port}"


class _DecisionHandler(BaseHTTPRequestHandler):
    server: _DecisionEndpoint

    def do_POST(self) -> None:
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        fleets = request["questions"]["fleet"]["criteria"]
        chosen = max(fleets, key=lambda name: fleets[name]["decode_workers"])
        self.server.chosen_decode_workers.append(fleets[chosen]["decode_workers"])
        answer = {
            "type": "choice",
            "choice": chosen,
            "confidence": 1.0,
            "probabilities": {name: float(name == chosen) for name in fleets},
        }
        body = json.dumps(
            {"model": request["model"], "answers": {"fleet": answer}}
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        pass


@pytest.fixture
def decision_endpoint() -> Iterator[_DecisionEndpoint]:
    server = _DecisionEndpoint()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def _policy_block(policy: str, endpoint: _DecisionEndpoint) -> dict[str, Any]:
    if policy == "mpc_scaling":
        return {"enabled": True, "max_replicas": 4, "cold_start_seconds": 0.0}
    return {
        "enabled": True,
        "base_url": endpoint.base_url,
        "model": "decision-model",
        "max_replicas": 4,
        "adjustment_interval_seconds": 5,
    }


def _config(parallelism: Any, planner: dict[str, Any]) -> dict[str, Any]:
    return {
        "traffic": {
            "source": {"type": "synthetic", "input_tokens": 2000, "output_tokens": 300},
            "load": {
                "type": "constant_rate",
                "requests_per_second": _REQUESTS_PER_SECOND,
            },
            "stop": {"requests": int(_REQUESTS_PER_SECOND * _SECONDS)},
        },
        "engine": {
            "mode": "aggregated",
            "model": str(_TINY_MODEL),
            "hardware": "h200_sxm",
            "backend": "vllm",
            "context_length": 4096,
            "workers": {
                "aggregated": {
                    "parallelism": parallelism,
                    "scheduler": {"max_batched_tokens": 8192, "max_sequences": 256},
                    "kv_cache": {
                        "block_size": 64,
                        "prefix_caching": True,
                        "capacity": {"type": "fixed", "blocks": 4096},
                    },
                    # The perf model MPC predicts with is the engines' own.
                    "timing": {"type": "default"},
                }
            },
        },
        "planner": {"policy": "enabled", "max_num_gpus": 4, **planner},
        "evaluation": {"sla": {"ttft_ms": 2000.0, "itl_ms": 50.0}},
    }


_ONE_WORKER = {
    "replicas": 1,
    "tensor": 1,
    "pipeline": 1,
    "attention_data": 1,
    "moe_tensor": 1,
    "moe_expert": 1,
}


def _run_cli(
    command: str, config: Path, output: Path, *, timeout: float
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "aisim",
            command,
            "--stack",
            "dynamo",
            "--config",
            str(config),
            "--output-dir",
            str(output),
            "--format",
            "json",
        ],
        cwd=config.parent,
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    return result


def _predicted_planner(config: Path, output: Path) -> dict[str, Any]:
    _run_cli("predict", config, output, timeout=110)
    report = json.loads((output / "prediction.json").read_text(encoding="utf-8"))
    assert report["summary"]["completed_requests"] == _REQUESTS_PER_SECOND * _SECONDS
    return report["planner"]


def _assert_policy_scaled(planner: dict[str, Any], policy: str) -> None:
    """The policy was the Planner's only built-in plugin and added workers."""

    assert planner["metadata"]["builtin_plugin_ids"] == [_PLUGINS[policy]]
    first = planner["scaling_events"][0]
    assert first["from_count"] == 1
    assert first["to_count"] > 1


@pytest.mark.timeout(120)  # ~14 s measured; a first use fetches the op-latency data
@pytest.mark.parametrize("policy", list(_PLUGINS))
def test_predict_cli_scales_with_a_fleet_policy(
    policy: str, tmp_path: Path, decision_endpoint: _DecisionEndpoint
) -> None:
    config = tmp_path / "predict.yaml"
    config.write_text(
        yaml.safe_dump(
            _config(
                _ONE_WORKER,
                {"target": "sla", policy: _policy_block(policy, decision_endpoint)},
            )
        )
    )

    planner = _predicted_planner(config, tmp_path / "out")

    _assert_policy_scaled(planner, policy)
    answers = decision_endpoint.chosen_decode_workers
    if policy == "agent_scaling":
        # The fleet follows the answers of the endpoint.
        assert [event["to_count"] for event in planner["scaling_events"]] == sorted(
            set(answers)
        )
    else:
        assert answers == []


@pytest.mark.timeout(180)  # ~40 s measured: one sweep process, two candidates
def test_recommend_cli_scores_each_fleet_policy_as_its_own_candidate(
    tmp_path: Path, decision_endpoint: _DecisionEndpoint
) -> None:
    config = tmp_path / "recommend.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                **_config(
                    {"preset": [_ONE_WORKER]},
                    {
                        "scaling_policy": {
                            "preset": [
                                {policy: _policy_block(policy, decision_endpoint)}
                                for policy in _PLUGINS
                            ]
                        }
                    },
                ),
                "optimization": {
                    "target": "goodput",
                    "constraints": {"max_candidate_gpus": 1},
                },
                "optimizer": {
                    "algorithm": "random",
                    "max_trials": 4,
                    "parallelism": 1,
                    "candidate_timeout_seconds": 80.0,
                    "seed": 27,
                },
            }
        )
    )
    output = tmp_path / "out"

    _run_cli("recommend", config, output, timeout=170)

    recommendation = json.loads(
        (output / "recommendation.json").read_text(encoding="utf-8")
    )
    scored = set()
    for candidate in recommendation["candidates"]:
        assert candidate["status"] == "feasible", candidate["reason"]
        section = candidate["config"]["adapters"]["dynamo.planner"]
        (policy,) = _PLUGINS.keys() & section.keys()
        scored.add(policy)
        # Both loops are off, and the candidate still replayed with a Planner
        # that ran the policy alone and grew the fleet past its one worker.
        assert section[policy]["enabled"] is True
        assert section["enable_load_scaling"] is False
        assert section["enable_throughput_scaling"] is False
        ran = candidate["provenance"]["runner_metadata"]["planner_builtin_plugin_ids"]
        assert ran == [_PLUGINS[policy]]
        metrics = candidate["metrics"]
        assert metrics["decode_worker_seconds"] > 1.5 * metrics["duration_ms"] / 1000.0
    assert scored == _PLUGINS.keys()
    # The Agent candidate asked the endpoint during the sweep.
    assert decision_endpoint.chosen_decode_workers

    # Each recommendation is a prediction config that names its policy.
    recommended = [
        yaml.safe_load(path.read_text(encoding="utf-8"))["planner"]
        for path in sorted((output / "recommendations").glob("*.yaml"))
    ]
    assert sorted(
        policy
        for section in recommended
        for policy in _PLUGINS
        if section.get(policy, {}).get("enabled")
    ) == sorted(_PLUGINS)
