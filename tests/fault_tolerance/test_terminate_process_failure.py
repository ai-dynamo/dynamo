# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging

import pytest

from tests.fault_tolerance.deploy.scenarios import TerminateProcessFailure, scenarios

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.unit,
]

# `ps -aux` commands in a TRT-LLM worker at TP1 (tensorrtllm-runtime image with
# TRT-LLM 1.4.0rc4). The engine rank's inline startup script is shortened.
_TRTLLM_WORKER_COMMANDS = [
    "python3 -m dynamo.trtllm --model Qwen/Qwen3-0.6B",
    "orted --hnp --set-sid --report-uri 9 --singleton-died-pipe 10",
    "/opt/dynamo/venv/bin/python3 -R -c import os ... "
    "from mpi4py.futures.server import main main() -m mpi4py.futures.server",
]

_TRTLLM_ENGINE_CORE_SCENARIOS = sorted(
    name
    for name in scenarios
    if name.startswith("trtllm-") and name.endswith("_engine_core")
)


class _FakeProcess:
    def __init__(self, pid: int, command: str):
        self.pid = pid
        self.command = command
        self.signals: list[str] = []

    def kill(self, signal=None):
        self.signals.append(signal)


class _FakePod:
    name = "fault-tolerance-test-worker-0"


class _FakeDeployment:
    def __init__(self, commands: list[str], pods_by_service=None):
        self.processes = [
            _FakeProcess(pid, command) for pid, command in enumerate(commands, 100)
        ]
        self.pods_by_service = pods_by_service

    def get_pods(self, service_names):
        if self.pods_by_service is not None:
            return {name: self.pods_by_service[name] for name in service_names}
        return {name: [_FakePod()] for name in service_names}

    def get_processes(self, pod):
        return self.processes


def _skip_pod_calls(monkeypatch, failure: TerminateProcessFailure) -> None:
    monkeypatch.setattr(failure, "_log_pod_diagnostics", lambda pod, phase: None)
    monkeypatch.setattr(failure, "_wait_for_pod_ready", lambda pod: 1)
    monkeypatch.setattr(
        failure, "_check_frontend_health_after_restart", lambda **kwargs: "ready"
    )


def test_trtllm_engine_core_scenarios_exist():
    assert _TRTLLM_ENGINE_CORE_SCENARIOS


@pytest.mark.parametrize("scenario_name", _TRTLLM_ENGINE_CORE_SCENARIOS)
async def test_trtllm_engine_core_scenario_kills_the_engine_rank(
    monkeypatch, scenario_name
):
    (failure,) = scenarios[scenario_name].failures
    _skip_pod_calls(monkeypatch, failure)
    deployment = _FakeDeployment(_TRTLLM_WORKER_COMMANDS)

    await failure.execute(deployment, logging.getLogger(__name__))

    assert [process.signals for process in deployment.processes] == [
        [],
        [],
        ["SIGKILL"],
    ]


async def test_terminate_process_failure_fails_when_no_process_matches(monkeypatch):
    failure = TerminateProcessFailure(
        0, ["TRTLLMWorker"], "SIGKILL", process_name="TRTLLM::EngineCore"
    )
    _skip_pod_calls(monkeypatch, failure)
    deployment = _FakeDeployment(_TRTLLM_WORKER_COMMANDS)

    with pytest.raises(RuntimeError, match="No process matching 'TRTLLM::EngineCore'"):
        await failure.execute(deployment, logging.getLogger(__name__))

    assert not any(process.signals for process in deployment.processes)


@pytest.mark.parametrize(
    "pods_by_service",
    [
        {"TRTLLMWorker": []},
        {"TRTLLMDecodeWorker": [_FakePod()], "TRTLLMPrefillWorker": []},
    ],
    ids=["only-service-empty", "second-of-two-empty"],
)
async def test_terminate_process_failure_fails_when_a_service_has_no_pods(
    monkeypatch, pods_by_service
):
    failure = TerminateProcessFailure(
        0, list(pods_by_service), "SIGKILL", process_name="mpi4py.futures.server"
    )
    _skip_pod_calls(monkeypatch, failure)
    deployment = _FakeDeployment(_TRTLLM_WORKER_COMMANDS, pods_by_service)

    with pytest.raises(RuntimeError, match="No pods found"):
        await failure.execute(deployment, logging.getLogger(__name__))

    # The service that has a pod is not killed either.
    assert not any(process.signals for process in deployment.processes)
