# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import subprocess
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from benchmarks.tool_calling.e2e_verifier import bfcl_executor_client as client
from benchmarks.tool_calling.e2e_verifier import cli

pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]


def encoded(value):
    return json.dumps(value).encode() + b"\n"


@pytest.fixture
def connection(monkeypatch):
    transport = MagicMock()
    transport.__enter__.return_value = transport
    monkeypatch.setattr(client.socket, "socket", MagicMock(return_value=transport))
    return transport


def sent_messages(connection):
    return [json.loads(call.args[0]) for call in connection.sendall.call_args_list]


def test_session_preserves_one_connection_and_checks_ordered_phase_replies(connection):
    connection.recv.side_effect = (
        [b'{"ok":tr', b'ue,"protocol":1}\n']
        + [
            encoded({"ok": True, "phase": phase, "returncode": 0})
            for phase in ("preflight", "generate", "evaluate")
        ]
        + [encoded({"ok": True})]
    )
    with client.executor_session("test.sock", {"timeout_seconds": 5}) as session:
        for phase in ("preflight", "generate", "evaluate"):
            assert session.run_phase(phase).returncode == 0
    assert sent_messages(connection) == [
        {"op": "open", "protocol": 1, "timeout_seconds": 5},
        {"op": "run", "phase": "preflight"},
        {"op": "run", "phase": "generate"},
        {"op": "run", "phase": "evaluate"},
        {"op": "close"},
    ]
    connection.connect.assert_called_once_with("test.sock")
    connection.__exit__.assert_called_once()


@pytest.mark.parametrize(
    "reply",
    [
        b"",
        b"not-json\n",
        b"[]\n",
        encoded({"ok": True, "protocol": 2}),
        encoded({"ok": True, "protocol": True}),
        encoded({"ok": False, "error": "evaluator busy"}),
        encoded({"ok": True, "protocol": 1}) + b"unexpected",
        b"x" * (client.MAX_MESSAGE_BYTES + 1),
    ],
)
def test_invalid_handshake_aborts_without_phase_or_close_message(connection, reply):
    connection.recv.side_effect = [reply]
    with pytest.raises(OSError):
        with client.executor_session("test.sock", {"timeout_seconds": 5}):
            pytest.fail("Invalid handshake must not enter the session")
    assert [message["op"] for message in sent_messages(connection)] == ["open"]
    connection.__exit__.assert_called_once()


@pytest.mark.parametrize(
    "reply",
    [
        {"ok": True, "phase": "evaluate", "returncode": 0},
        {"ok": True, "phase": "preflight", "returncode": True},
        {"ok": False, "error": "phase rejected"},
    ],
)
def test_invalid_phase_response_disconnects_instead_of_reusing_session(
    connection, reply
):
    connection.recv.side_effect = [encoded({"ok": True, "protocol": 1}), encoded(reply)]
    with pytest.raises(OSError):
        with client.executor_session("test.sock", {"timeout_seconds": 5}) as session:
            session.run_phase("preflight")
    assert [message["op"] for message in sent_messages(connection)] == ["open", "run"]
    connection.__exit__.assert_called_once()


def test_whole_session_deadline_expires_between_phases(connection, monkeypatch):
    monkeypatch.setattr(client.time, "monotonic", lambda: 100)
    connection.recv.side_effect = [encoded({"ok": True, "protocol": 1})]
    with pytest.raises(subprocess.TimeoutExpired):
        with client.executor_session("test.sock", {"timeout_seconds": 5}) as session:
            monkeypatch.setattr(client.time, "monotonic", lambda: 106)
            session.run_phase("preflight")
    assert [message["op"] for message in sent_messages(connection)] == ["open"]
    connection.__exit__.assert_called_once()


def test_interrupt_closes_connection_without_sending_another_command(connection):
    connection.recv.side_effect = [encoded({"ok": True, "protocol": 1})]
    with pytest.raises(KeyboardInterrupt):
        with client.executor_session("test.sock", {"timeout_seconds": 5}):
            raise KeyboardInterrupt
    assert [message["op"] for message in sent_messages(connection)] == ["open"]
    connection.__exit__.assert_called_once()


def test_oversized_request_and_nonfinite_deadline_do_not_send_work(connection):
    with pytest.raises(ValueError, match="size limit"):
        with client.executor_session(
            "test.sock", {"timeout_seconds": 5, "model": "x" * client.MAX_MESSAGE_BYTES}
        ):
            pytest.fail("Oversized request must not enter the session")
    connection.sendall.assert_not_called()
    with pytest.raises(ValueError, match="finite"):
        with client.executor_session("test.sock", {"timeout_seconds": float("nan")}):
            pytest.fail("Nonfinite deadline must not enter the session")


@pytest.fixture
def bfcl_run(tmp_path, monkeypatch):
    monkeypatch.delenv("DYNAMO_BFCL_EXECUTOR_SOCKET", raising=False)
    profile, _ = cli._profile(cli.DEFAULT_PROFILES, "qualification")
    config = {
        **profile["bfcl"],
        "cases": {"simple": ["simple_0", "simple_1"]},
        "parallelism": 2,
        "native_calling": False,
    }
    args = SimpleNamespace(
        api_key=None,
        base_url="http://localhost/v1",
        dry_run=False,
        model="example/model",
        runtime="dynamo-vllm",
        suite="bfcl",
        profile="qualification",
        profiles=str(cli.DEFAULT_PROFILES),
        output_dir=str(tmp_path),
    )
    result = cli._base_result(args, config, "test-profile-hash", "test-start")
    return args, config, result


def test_socket_backend_uses_dynamic_cases_and_existing_generation_scoring_checks(
    bfcl_run, monkeypatch
):
    args, config, result = bfcl_run
    opened, phases = [], []
    monkeypatch.setenv("DYNAMO_BFCL_EXECUTOR_SOCKET", "test.sock")

    def run_phase(phase):
        phases.append(phase)
        if phase == "generate":
            target = Path(args.output_dir) / "result/model/BFCL_v3_simple_result.json"
            target.parent.mkdir(parents=True)
            target.write_text(
                "\n".join(
                    json.dumps({"id": case, "result": []})
                    for case in config["cases"]["simple"]
                )
            )
        elif phase == "evaluate":
            target = Path(args.output_dir) / "score/model/BFCL_v3_simple_score.json"
            target.parent.mkdir(parents=True)
            target.write_text(json.dumps({"correct_count": 1, "total_count": 2}))
        return subprocess.CompletedProcess([], 0, "")

    @contextmanager
    def session(path, request):
        opened.append((path, request))
        yield SimpleNamespace(run_phase=run_phase)

    monkeypatch.setattr(cli, "executor_session", session)
    monkeypatch.setattr(
        cli,
        "_run_command",
        lambda *args, **kwargs: pytest.fail("Socket mode must not run Docker"),
    )
    cli._run_bfcl(args, config, result)
    assert phases == ["preflight", "generate", "evaluate"]
    assert result["execution_status"] == "complete"
    assert result["provenance"]["executor"] == "unix-socket"
    assert result["summary"] == {
        "passed": 1,
        "failed": 1,
        "total": 2,
        "completed": 2,
        "score": 0.5,
    }
    assert result["verdict"] == "inconclusive"
    path, request = opened[0]
    assert path == "test.sock"
    assert request == {
        "image": config["image"],
        "cases": config["cases"],
        "model": args.model,
        "base_url": args.base_url,
        "output_dir": str(Path(args.output_dir).resolve()),
        "native_calling": False,
        "parallelism": 2,
        "timeout_seconds": config["timeout_seconds"],
        "preflight_sha256": hashlib.sha256(
            cli.BFCL_PREFLIGHT_SCRIPT.encode()
        ).hexdigest(),
        "capture_sha256": hashlib.sha256(
            (cli.ROOT / "bfcl_capture.py").read_bytes()
        ).hexdigest(),
    }


def test_socket_generation_drift_stops_before_evaluation(bfcl_run, monkeypatch):
    args, config, result = bfcl_run
    phases = []
    monkeypatch.setenv("DYNAMO_BFCL_EXECUTOR_SOCKET", "test.sock")

    def run_phase(phase):
        phases.append(phase)
        return subprocess.CompletedProcess([], 0, "")

    @contextmanager
    def session(path, request):
        yield SimpleNamespace(run_phase=run_phase)

    monkeypatch.setattr(cli, "executor_session", session)
    cli._run_bfcl(args, config, result)
    assert phases == ["preflight", "generate"]
    assert result["execution_status"] == "error"
    assert "generated case IDs" in result["error"]
    assert result["summary"]["score"] is None


def test_socket_failure_is_a_normalized_error_without_docker_fallback(
    bfcl_run, monkeypatch
):
    args, config, result = bfcl_run
    monkeypatch.setenv("DYNAMO_BFCL_EXECUTOR_SOCKET", "test.sock")
    monkeypatch.setattr(
        cli, "executor_session", MagicMock(side_effect=OSError("evaluator busy"))
    )
    monkeypatch.setattr(
        cli,
        "_run_command",
        lambda *args, **kwargs: pytest.fail("No fallback after a socket error"),
    )
    cli._run_bfcl(args, config, result)
    assert result["execution_status"] == "error"
    assert "evaluator busy" in result["error"]
    assert result["summary"]["score"] is None


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        (OSError("socket unavailable"), "error"),
        (subprocess.TimeoutExpired(("bfcl-executor",), 5), "incomplete"),
    ],
)
def test_cli_persists_normalized_result_when_executor_never_starts(
    tmp_path, monkeypatch, failure, expected
):
    monkeypatch.setenv("DYNAMO_BFCL_EXECUTOR_SOCKET", "test.sock")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(cli, "executor_session", MagicMock(side_effect=failure))
    code = cli.main(
        [
            "--suite",
            "bfcl",
            "--base-url",
            "http://localhost/v1",
            "--model",
            "example/model",
            "--runtime",
            "dynamo-vllm",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert code == 2
    result = json.loads((tmp_path / "suite-result.json").read_text())
    assert result["execution_status"] == expected
    assert result["summary"]["score"] is None
    assert result["finished_at"]


def test_socket_rejects_credentials_and_dry_run_never_opens_socket(
    bfcl_run, monkeypatch
):
    args, config, result = bfcl_run
    monkeypatch.setenv("DYNAMO_BFCL_EXECUTOR_SOCKET", "test.sock")
    session = MagicMock(side_effect=AssertionError("Must not contact socket"))
    monkeypatch.setattr(cli, "executor_session", session)
    args.api_key = "secret-not-forwarded"
    cli._run_bfcl(args, config, result)
    assert result["execution_status"] == "error"
    assert "secret-not-forwarded" not in result["error"]
    args.dry_run = True
    cli._run_bfcl(args, config, result)
    assert result["artifacts"]["commands"][0][:3] == ["docker", "run", "--rm"]
    session.assert_not_called()
