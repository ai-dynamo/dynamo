# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Canary detects rank-pause hangs across {trtllm, vllm, sglang} x {agg, disagg-prefill, disagg-decode}.

To also validate that canary adds signal (vs. always failing), set
DYN_HEALTH_CHECK_ENABLED=false and re-run one scenario locally: /health
should stay 200 after SIGSTOP.

The `client_timeouts` scenario also sends requests that time out while the rank
is paused. Each timeout cancels the request, and the backend's abort yields a
`cancelled` frame; that frame must not reset the canary timer.
"""

from __future__ import annotations

import dataclasses
import logging
import os
import signal
import threading
import time
from dataclasses import dataclass
from typing import Any

import psutil
import pytest
import requests

from tests.serve.test_sglang import sglang_configs
from tests.serve.test_trtllm import trtllm_configs
from tests.serve.test_vllm import vllm_configs
from tests.utils.engine_process import EngineProcess

logger = logging.getLogger(__name__)

PAUSE_DETECT_BUDGET_S = 45
RESUME_RECOVER_BUDGET_S = 30
STARTUP_READY_BUDGET_S = 120
# Client-timeout traffic: requests start every interval, which is shorter than
# the canary wait, so a reset on every cancelled request would keep the canary
# from firing.
CLIENT_TIMEOUT_CANARY_WAIT_S = 6
CLIENT_TIMEOUT_INTERVAL_S = 3.0
CLIENT_TIMEOUT_S = 2.0

_RANK_PATTERNS: dict[str, tuple[str, ...]] = {
    "trtllm": ("mpi4py.futures.server", "TRTLLM:EngineCore", "tensorrt_llm"),
    "vllm": ("VLLM::EngineCore", "EngineCoreProc"),
    "sglang": ("sglang::scheduler",),
}

_CONFIGS_BY_BACKEND = {
    "trtllm": trtllm_configs,
    "vllm": vllm_configs,
    "sglang": sglang_configs,
}


@dataclass
class RankPauseScenario:
    label: str
    backend: str
    base_config_key: str
    system_port_index: int
    client_timeouts: bool = False


def _scenarios_for(backend: str) -> list:
    mark = getattr(pytest.mark, backend)
    return [
        pytest.param(
            RankPauseScenario(f"{backend}-agg", backend, "aggregated", 0),
            marks=mark,
            id=f"{backend}-agg",
        ),
        pytest.param(
            RankPauseScenario(
                f"{backend}-disagg-prefill", backend, "disaggregated_same_gpu", 0
            ),
            marks=mark,
            id=f"{backend}-disagg-prefill",
        ),
        pytest.param(
            RankPauseScenario(
                f"{backend}-disagg-decode", backend, "disaggregated_same_gpu", 1
            ),
            marks=mark,
            id=f"{backend}-disagg-decode",
        ),
    ]


SCENARIOS = [
    p for backend in ("trtllm", "vllm", "sglang") for p in _scenarios_for(backend)
] + [
    pytest.param(
        RankPauseScenario(
            "vllm-agg-client-timeouts", "vllm", "aggregated", 0, client_timeouts=True
        ),
        marks=pytest.mark.vllm,
        id="vllm-agg-client-timeouts",
    ),
]


def _find_engine_rank_pid(
    parent_pid: int,
    patterns: tuple[str, ...],
    target_port: int,
    timeout_s: float = 30.0,
) -> int:
    """Find the rank process for the worker whose DYN_SYSTEM_PORT matches target_port.

    Same-GPU disagg has multiple Python processes sharing env (frontend + both
    workers). We match the candidate that both carries target_port in its env
    AND has a rank descendant matching `patterns`.
    """
    target = str(target_port)
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            root = psutil.Process(parent_pid)
            for child in root.children(recursive=True):
                try:
                    env = child.environ()
                except psutil.Error:
                    continue
                if env.get("DYN_SYSTEM_PORT") != target:
                    continue
                for desc in child.children(recursive=True):
                    try:
                        dcmd = " ".join(desc.cmdline())
                    except psutil.Error:
                        continue
                    if any(p in dcmd for p in patterns):
                        return desc.pid
        except psutil.NoSuchProcess:
            pass
        time.sleep(0.5)
    raise RuntimeError(
        f"no engine-rank matching {patterns} with DYN_SYSTEM_PORT={target_port} "
        f"under pid={parent_pid}"
    )


def _health_status(url: str, timeout: float = 2.0) -> int:
    try:
        return requests.get(url, timeout=timeout).status_code
    except requests.exceptions.RequestException:
        return 0


def _chat_payload(model: str, stream: bool) -> dict[str, Any]:
    return {
        "model": model,
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 16,
        "stream": stream,
    }


def _send_timing_out_requests(
    url: str, model: str, stop: threading.Event, outcomes: list[tuple[str, float]]
) -> None:
    """Start a streaming chat request every interval until `stop` is set.

    The engine is paused, so each request hits the client timeout and the
    frontend cancels it upstream. Appends one outcome per request, with the
    monotonic time it ended: `timeout` (read timeout: the frontend took the
    request), `connect timeout`, `completed`, `http <status>`, or the
    exception type.
    """
    payload = _chat_payload(model, stream=True)

    def record(outcome: str) -> None:
        outcomes.append((outcome, time.monotonic()))

    while not stop.is_set():
        started = time.monotonic()
        try:
            with requests.post(
                url, json=payload, stream=True, timeout=CLIENT_TIMEOUT_S
            ) as resp:
                if resp.status_code != 200:
                    record(f"http {resp.status_code}")
                else:
                    for _ in resp.iter_lines():
                        pass
                    record("completed")
        except requests.exceptions.ConnectTimeout:
            record("connect timeout")
        except requests.exceptions.Timeout:
            record("timeout")
        except requests.exceptions.ConnectionError as exc:
            # A read timeout while streaming the body surfaces as ConnectionError.
            record("timeout" if "timed out" in str(exc) else type(exc).__name__)
        stop.wait(max(0.0, CLIENT_TIMEOUT_INTERVAL_S - (time.monotonic() - started)))


def _held_statuses(url: str, hold_s: float) -> list[int]:
    """Sample `url`'s health status for `hold_s` seconds."""
    statuses = []
    deadline = time.monotonic() + hold_s
    while time.monotonic() < deadline:
        statuses.append(_health_status(url))
        time.sleep(0.5)
    return statuses


def _wait_for_status(url: str, target: int, deadline_s: float) -> int:
    deadline = time.monotonic() + deadline_s
    last = -1
    while time.monotonic() < deadline:
        last = _health_status(url)
        if last == target:
            return last
        time.sleep(1.0)
    return last


@pytest.mark.fault_tolerance
@pytest.mark.e2e
@pytest.mark.nightly
@pytest.mark.gpu_1
@pytest.mark.timeout(300)
@pytest.mark.model("Qwen/Qwen3-0.6B")
@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("num_system_ports", [2], indirect=True)
def test_canary_detects_rank_pause(
    scenario: RankPauseScenario,
    request: Any,
    runtime_services_dynamic_ports,  # noqa: ANN001
    dynamo_dynamic_ports,  # noqa: ANN001
    num_system_ports,  # noqa: ANN001
    predownload_models,  # noqa: ANN001
) -> None:
    base = _CONFIGS_BY_BACKEND[scenario.backend][scenario.base_config_key]
    # Fresh env dict — dataclasses.replace shallow-copies, so reusing base.env
    # would mutate the shared module-level config across parametrized runs.
    config = dataclasses.replace(
        base,
        frontend_port=dynamo_dynamic_ports.frontend_port,
        env={
            **base.env,
            "MODEL_PATH": base.model,
            "SERVED_MODEL_NAME": base.model,
            "DYN_HEALTH_CHECK_ENABLED": "true",
        },
    )
    if scenario.client_timeouts:
        config.env["DYN_CANARY_WAIT_TIME"] = str(CLIENT_TIMEOUT_CANARY_WAIT_S)

    system_ports = [int(p) for p in dynamo_dynamic_ports.system_ports]
    target_port = system_ports[scenario.system_port_index]
    health_url = f"http://localhost:{target_port}/health"

    extra_env: dict[str, str] = {
        f"DYN_SYSTEM_PORT{i}": str(p) for i, p in enumerate(system_ports, start=1)
    }
    extra_env["DYN_SYSTEM_PORT"] = str(system_ports[0])
    extra_env["DYN_HTTP_PORT"] = str(dynamo_dynamic_ports.frontend_port)
    extra_env["DYN_HEALTH_CHECK_ENABLED"] = "true"

    with EngineProcess.from_script(config, request, extra_env=extra_env) as proc:
        assert (
            _wait_for_status(health_url, 200, STARTUP_READY_BUDGET_S) == 200
        ), f"[{scenario.label}] worker never Ready"

        rank_pid = _find_engine_rank_pid(
            proc.proc.pid, _RANK_PATTERNS[scenario.backend], target_port
        )
        chat_url = (
            f"http://localhost:{dynamo_dynamic_ports.frontend_port}/v1/chat/completions"
        )
        if scenario.client_timeouts:
            # A completed request resets the canary timer just before the pause.
            # Otherwise a canary already due could fire before the first
            # cancellation and flip /health to 503 even if cancellations reset
            # the timer.
            resp = requests.post(
                chat_url, json=_chat_payload(config.model, stream=False), timeout=30
            )
            assert resp.status_code == 200, f"warm-up request failed: {resp.text}"
        logger.info("[%s] SIGSTOP rank pid=%d", scenario.label, rank_pid)
        os.kill(rank_pid, signal.SIGSTOP)
        stop_traffic = threading.Event()
        traffic = None
        outcomes: list[tuple[str, float]] = []
        hold_start = hold_end = 0.0
        if scenario.client_timeouts:
            traffic = threading.Thread(
                target=_send_timing_out_requests,
                args=(chat_url, config.model, stop_traffic, outcomes),
                daemon=True,
            )
            traffic.start()
        try:
            assert (
                _wait_for_status(health_url, 503, PAUSE_DETECT_BUDGET_S) == 503
            ), f"[{scenario.label}] canary did not flip /health to 503"
            if scenario.client_timeouts:
                # Any reset marks the endpoint ready again, so a 503 from a
                # canary already in flight at the pause would not last past
                # the next cancellation unless cancellations stopped resetting.
                hold_start = time.monotonic()
                held = _held_statuses(
                    health_url, CLIENT_TIMEOUT_INTERVAL_S + CLIENT_TIMEOUT_S
                )
                hold_end = time.monotonic()
                assert set(held) == {
                    503
                }, f"[{scenario.label}] /health left 503 during client timeouts: {held}"
        finally:
            stop_traffic.set()
            if traffic is not None:
                traffic.join(timeout=CLIENT_TIMEOUT_S + CLIENT_TIMEOUT_INTERVAL_S)
            try:
                os.kill(rank_pid, signal.SIGCONT)
            except ProcessLookupError:
                pass

        if scenario.client_timeouts:
            names = [outcome for outcome, _ in outcomes]
            logger.info("[%s] client request outcomes: %s", scenario.label, names)
            # Requests started after the worker went unhealthy may be refused
            # with a 5xx; anything else means the cancel path was not exercised.
            assert names.count("timeout") >= 2, names
            unexpected = [
                o for o in names if o != "timeout" and not o.startswith("http 5")
            ]
            assert not unexpected, f"unexpected request outcomes: {names}"
            # The hold above proves nothing unless a request was cancelled
            # while it ran.
            assert any(
                outcome == "timeout" and hold_start <= ended <= hold_end
                for outcome, ended in outcomes
            ), f"[{scenario.label}] no request timed out while /health was held"

        assert (
            _wait_for_status(health_url, 200, RESUME_RECOVER_BUDGET_S) == 200
        ), f"[{scenario.label}] /health did not recover after SIGCONT"
