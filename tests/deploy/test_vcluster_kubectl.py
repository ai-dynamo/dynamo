# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise vCluster shell recovery without a Kubernetes cluster."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.timeout(10),
]


@pytest.fixture(autouse=True, params=[False, True], ids=["clean", "bash-startup"])
def shell_startup_environment(request, tmp_path, monkeypatch):
    for name in ("BASH_ENV", "ENV"):
        monkeypatch.delenv(name, raising=False)
    if request.param:
        startup = tmp_path / "bashrc"
        startup.write_text('echo "${PS1:?unexpected shell startup}"\nexit 99\n')
        monkeypatch.delenv("PS1", raising=False)
        monkeypatch.setenv("BASH_ENV", str(startup))
        monkeypatch.setenv("ENV", str(startup))


def shell_environment():
    # CI images may source interactive configuration through BASH_ENV. These
    # subprocesses test standalone scripts and must not execute that startup code.
    return {k: v for k, v in os.environ.items() if k not in {"BASH_ENV", "ENV"}}


@pytest.fixture
def kubectl_stub(tmp_path, monkeypatch):
    executable = tmp_path / "kubectl"
    executable.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys\n"
        "state = pathlib.Path(os.environ['CALLS'])\n"
        "calls = json.loads(state.read_text()) if state.exists() else []\n"
        "args = sys.argv[1:]\n"
        "payload = pathlib.Path(args[args.index('-f') + 1]).read_text() if '-f' in args else None\n"
        "calls.append({'args': args, 'payload': payload})\n"
        "state.write_text(json.dumps(calls))\n"
        "if len(calls) <= int(os.environ['FAILURES']):\n"
        "    print(os.environ['ERROR'], file=sys.stderr)\n"
        "    sys.exit(7)\n"
        "print('ok')\n"
    )
    executable.chmod(0o755)
    sleep = tmp_path / "sleep"
    sleep.write_text('#!/bin/sh\nprintf "%s\\n" "$1" >> "$DELAYS"\n')
    sleep.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("CALLS", str(tmp_path / "calls.json"))
    monkeypatch.setenv("DELAYS", str(tmp_path / "delays"))
    return tmp_path


def run_retry(*args):
    script = Path(__file__).resolve().parents[2] / ".github/scripts/retry_kubectl.sh"
    return subprocess.run(
        [
            "bash",
            "-euo",
            "pipefail",
            "-c",
            'source "$1"; shift; retry_kubectl "$@"',
            "test",
            str(script),
            *args,
        ],
        capture_output=True,
        text=True,
        timeout=5,
        env=shell_environment(),
    )


@pytest.mark.parametrize(
    "error",
    [
        "Unable to connect to the server: EOF",
        "The connection to the server 127.0.0.1:8443 was refused - did you specify the right host or port?",
        "Unable to connect to the server: read: connection reset by peer",
        "Unable to connect to the server: net/http: TLS handshake timeout",
        'error: error validating "manifest.yaml": error validating data: failed to download openapi: '
        'Get "https://127.0.0.1:8443/openapi/v2?timeout=30s": dial tcp 127.0.0.1:8443: connect: connection refused',
        'error: failed to download openapi: Get "https://127.0.0.1:8443/openapi/v2?timeout=30s": unexpected EOF',
        'error: Get "https://127.0.0.1:8443/api?timeout=30s": context deadline exceeded',
        'error: Get "https://127.0.0.1:8443/api?timeout=30s": net/http: request canceled '
        "(Client.Timeout exceeded while awaiting headers)",
        "error: context deadline exceeded",
    ],
)
def test_recovers_connection_failure(kubectl_stub, monkeypatch, error):
    monkeypatch.setenv("ERROR", error)
    monkeypatch.setenv("FAILURES", "1")
    manifest = kubectl_stub / "manifest.yaml"
    manifest.write_text("kind: Namespace\n")

    result = run_retry("apply", "-f", str(manifest))

    assert result.returncode == 0, result.stderr
    calls = json.loads((kubectl_stub / "calls.json").read_text())
    assert len(calls) == 2
    assert all(call["payload"] == manifest.read_text() for call in calls)
    assert all("--request-timeout=30s" in call["args"] for call in calls)
    assert (kubectl_stub / "delays").read_text() == "5\n"


def test_stops_after_three_retries(kubectl_stub, monkeypatch):
    monkeypatch.setenv("ERROR", "Unable to connect to the server: EOF")
    monkeypatch.setenv("FAILURES", "10")

    result = run_retry("get", "namespaces")

    assert result.returncode == 7
    assert len(json.loads((kubectl_stub / "calls.json").read_text())) == 4
    assert (kubectl_stub / "delays").read_text() == "5\n10\n15\n"


@pytest.mark.parametrize(
    "error",
    [
        "Error from server (Forbidden): namespaces is forbidden",
        "error: error parsing manifest: unexpected EOF",
        "error: timed out waiting for the condition",
        'error: failed to download openapi: Get "https://127.0.0.1:8443/openapi/v2?timeout=30s": '
        "tls: failed to verify certificate: x509: certificate signed by unknown authority",
    ],
)
def test_does_not_retry_non_connection_errors(kubectl_stub, monkeypatch, error):
    monkeypatch.setenv("ERROR", error)
    monkeypatch.setenv("FAILURES", "10")

    result = run_retry("get", "namespaces")

    assert result.returncode == 7
    assert len(json.loads((kubectl_stub / "calls.json").read_text())) == 1
    assert not (kubectl_stub / "delays").exists()


def test_collects_logs_without_live_tunnel(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / ".vcluster-port-forward.log").write_text("tunnel lost\n")
    (workspace / ".vcluster-port-forward-watchdog.log").write_text("restart\n")
    (workspace / ".kubeconfig-vcluster").write_text("credentials must not be uploaded")
    curl = tmp_path / "curl"
    curl.write_text("#!/bin/sh\nexit 7\n")
    curl.chmod(0o755)
    monkeypatch.setenv("GITHUB_WORKSPACE", str(workspace))
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    output = tmp_path / "diagnostics"
    script = (
        Path(__file__).resolve().parents[2]
        / ".github/scripts/collect_vcluster_diagnostics.sh"
    )

    result = subprocess.run(
        ["bash", str(script), str(output)],
        capture_output=True,
        text=True,
        timeout=5,
        env=shell_environment(),
    )

    assert result.returncode == 0, result.stderr
    assert sorted(path.name for path in output.iterdir()) == [
        "vcluster-port-forward-status.log",
        "vcluster-port-forward-watchdog.log",
        "vcluster-port-forward.log",
    ]
    assert (output / "vcluster-port-forward.log").read_text() == "tunnel lost\n"
    assert (
        "healthz_unreachable=true"
        in (output / "vcluster-port-forward-status.log").read_text()
    )


@pytest.mark.parametrize("shell_startup_environment", [False], indirect=True)
@pytest.mark.parametrize(
    "initial_pid,probes,restart_reason,delays",
    [
        pytest.param("alive", [28, 0], None, [1, 3], id="one-slow-probe"),
        pytest.param(
            "alive",
            [28, 28, 0, 28, 28],
            None,
            [1, 1, 3, 1, 1],
            id="success-resets-count",
        ),
        pytest.param(
            "alive",
            [28, 28, 28],
            "consecutive probe failures",
            [1, 1, 1],
            id="repeated-failure",
        ),
        pytest.param(
            "alive", [7], "loopback listener unreachable", [1], id="listener-gone"
        ),
        pytest.param(
            "alive",
            [7, 7, 7, 7, 7, 0],
            "loopback listener unreachable",
            [1, 1, 1, 1, 1, 3],
            id="slow-binding-replacement",
        ),
        pytest.param(
            "alive",
            [7] * 10 + [0],
            "loopback listener unreachable",
            [1] * 10 + [3],
            id="replacement-ready-at-deadline",
        ),
        pytest.param("dead", [], "process exited", [1], id="dead-process"),
        pytest.param("unknown", [0], None, [3], id="untracked-but-healthy"),
    ],
)
def test_watchdog_recovery(tmp_path, initial_pid, probes, restart_reason, delays):
    script = (
        Path(__file__).resolve().parents[2]
        / ".github/actions/connect-vcluster/port-forward-watchdog.sh"
    )
    pid_file = tmp_path / "port-forward.pid"
    port_log = tmp_path / "port-forward.log"
    hold_replacement = probes.count(7) > 1
    (tmp_path / "probes").write_text("".join(f"{status}\n" for status in probes))
    (tmp_path / "ticks-left").write_text(str(max(len(probes), 1)))
    stubs = {
        "curl": (
            'read -r status < "$STATE/probes" || exit 99\n'
            'sed -i "1d" "$STATE/probes"\n'
            'echo "http=000 connect_s=0.001 tls_s=0.000 first_byte_s=0.000 total_s=1.001"\n'
            'exit "$status"\n'
        ),
        "kubectl": (
            'if [ "$1" = "--request-timeout=3s" ]; then\n'
            '  [ "$*" = "--request-timeout=3s get --raw=/version" ] || exit 99\n'
            '  [ "$KUBECONFIG" = "host-config" ] || exit 98\n'
            "  exit 0\n"
            "fi\n"
            'echo "$*"\n'
            '[ "$HOLD_REPLACEMENT" != "1" ] || exec /bin/sleep 60\n'
        ),
        "sleep": (
            'case "$1" in 1|3) ;; *) exec /bin/sleep "$1";; esac\n'
            'echo "$1" >> "$STATE/delays"\n'
            'read -r ticks < "$STATE/ticks-left"\n'
            'echo "$((ticks - 1))" > "$STATE/ticks-left"\n'
            '[ "$ticks" -gt 1 ]\n'
        ),
    }
    for name, contents in stubs.items():
        executable = tmp_path / name
        executable.write_text(f"#!/bin/sh\n{contents}")
        executable.chmod(0o755)

    with subprocess.Popen(["sleep", "60"]) as initial_forward:
        try:
            if initial_pid == "dead":
                initial_forward.terminate()
                initial_forward.wait(timeout=2)
            if initial_pid != "unknown":
                pid_file.write_text(f"{initial_forward.pid}\n")
            result = subprocess.run(
                [
                    "bash",
                    "-c",
                    "unset SECONDS; SECONDS=0; "
                    'sleep() { if [[ "$1" != *.* ]]; then SECONDS=$((SECONDS + $1)); fi; '
                    'command sleep "$@"; }; source "$@"',
                    "_",
                    str(script),
                    str(pid_file),
                    str(port_log),
                    "ci-ns",
                    "ci-vc",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                env={
                    **shell_environment(),
                    "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
                    "STATE": str(tmp_path),
                    "KUBECONFIG": "host-config",
                    "HOLD_REPLACEMENT": "1" if hold_replacement else "0",
                },
            )
            assert result.returncode == 0, result.stderr
            assert (tmp_path / "probes").read_text() == ""
            assert (tmp_path / "delays").read_text().splitlines() == list(
                map(str, delays)
            )
            if restart_reason:
                assert initial_forward.wait(timeout=2) is not None
                assert pid_file.read_text().strip() != str(initial_forward.pid)
                deadline = time.monotonic() + 2
                while True:
                    log = port_log.read_text() if port_log.exists() else ""
                    if "\n" in log or time.monotonic() >= deadline:
                        break
                    time.sleep(0.01)
                assert log == "port-forward -n ci-ns svc/ci-vc 8443:443\n"
                assert f"reason={restart_reason}" in result.stdout
            else:
                assert initial_forward.poll() is None
                assert not port_log.exists()
            if 28 in probes:
                assert "exit=28 http=000 connect_s=0.001 tls_s=0.000" in result.stdout
                assert "first_byte_s=0.000 total_s=1.001" in result.stdout
                assert (
                    f"pid={initial_forward.pid} liveness=alive failures=1/3"
                    in result.stdout
                )
            if any(probes) or initial_pid == "dead":
                assert "Host API sample: exit=0 total_ms=" in result.stdout
        finally:
            initial_forward.terminate()
            if hold_replacement and pid_file.exists():
                replacement_pid = int(pid_file.read_text())
                if replacement_pid != initial_forward.pid:
                    try:
                        os.kill(replacement_pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
