# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise vCluster tunnel shell helpers without a Kubernetes cluster or real delays."""

import contextlib
import json
import os
import re
import select
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from tests.utils.managed_process import ManagedProcess

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.timeout(10),
]


shell_startup_variants = pytest.mark.parametrize(
    "shell_startup_environment",
    [False, True],
    ids=["clean", "bash-startup"],
    indirect=True,
)


@pytest.fixture(autouse=True)
def shell_startup_environment(request, tmp_path, monkeypatch):
    for name in ("BASH_ENV", "ENV"):
        monkeypatch.delenv(name, raising=False)
    if getattr(request, "param", False):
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
def sleep_stub(tmp_path, monkeypatch):
    sleep = tmp_path / "sleep"
    sleep.write_text('#!/bin/sh\nprintf "%s\\n" "$1" >> "$DELAYS"\n')
    sleep.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("DELAYS", str(tmp_path / "delays"))
    return tmp_path


@pytest.fixture
def kubectl_stub(sleep_stub, monkeypatch):
    executable = sleep_stub / "kubectl"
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
    monkeypatch.setenv("CALLS", str(sleep_stub / "calls.json"))
    return sleep_stub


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
    ],
)
@shell_startup_variants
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


@shell_startup_variants
def test_stops_after_three_retries(kubectl_stub, monkeypatch):
    monkeypatch.setenv("ERROR", "Unable to connect to the server: EOF")
    monkeypatch.setenv("FAILURES", "10")

    result = run_retry("get", "namespaces")

    assert result.returncode == 7
    assert len(json.loads((kubectl_stub / "calls.json").read_text())) == 4
    assert (kubectl_stub / "delays").read_text() == "5\n5\n5\n"


@pytest.mark.parametrize(
    "error",
    [
        "Error from server (Forbidden): namespaces is forbidden",
        "error: error parsing manifest: unexpected EOF",
        "error: timed out waiting for the condition",
    ],
)
@shell_startup_variants
def test_does_not_retry_non_connection_errors(kubectl_stub, monkeypatch, error):
    monkeypatch.setenv("ERROR", error)
    monkeypatch.setenv("FAILURES", "10")

    result = run_retry("get", "namespaces")

    assert result.returncode == 7
    assert len(json.loads((kubectl_stub / "calls.json").read_text())) == 1
    assert not (kubectl_stub / "delays").exists()


@shell_startup_variants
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
    assert (output / "vcluster-port-forward-watchdog.log").read_text() == "restart\n"
    assert (
        "healthz_unreachable=true"
        in (output / "vcluster-port-forward-status.log").read_text()
    )


# Report readiness only after installing the signal disposition.
PORT_FORWARD = """\
from pathlib import Path
import signal, sys
if "ignore-sigterm" in sys.argv:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
Path(sys.argv[1]).write_bytes(b"x")
while True:
    signal.pause()
"""

WATCHDOG_KUBECTL = """\
import json, os, sys
if sys.argv[1:2] == ["get"]:
    assert sys.argv[2:9] == [
        "pods", "-n", "vcluster-ns", "-l", "app=vcluster,release=vcluster",
        "--request-timeout=3s", "-o",
    ]
    print("pod=vcluster-0 uid=test-uid syncer_restarts=2")
    sys.exit(int(os.environ.get("POD_LOOKUP_EXIT", "0")))
with open(os.environ["STARTS"], "a") as starts:
    starts.write(json.dumps({"pid": os.getpid(), "args": sys.argv[1:]}) + "\\n")
with open(os.environ["STARTED"], "wb") as started:
    started.write(b"x")
with open(os.environ["RELEASE"], "rb") as release:
    release.read(1)
"""

WATCHDOG_CURL = """\
import json, os, pathlib, sys
args = sys.argv[1:]
state = pathlib.Path(os.environ["PROBES"])
probes = json.loads(state.read_text()) if state.exists() else []
probes.append(args)
state.write_text(json.dumps(probes))
outcomes = json.loads(os.environ["OUTCOMES"])
if len(probes) > len(outcomes):
    pathlib.Path(os.environ["PROBES_DONE"]).touch()
    sys.exit(0)
outcome = outcomes[len(probes) - 1]
if outcome == "slow":
    # The TLS handshake through the loaded tunnel takes 3s.
    outcome = "ok" if float(args[args.index("--max-time") + 1]) > 3 else "timeout"
errors = {
    "timeout": (28, "Operation timed out"),
    "refused": (7, "Failed to connect to 127.0.0.1 port 8443: Connection refused"),
}
if outcome in errors:
    code, message = errors[outcome]
    print(f"curl: ({code}) {message}", file=sys.stderr)
    print("http_code=000", end="")
    sys.exit(code)
print("http_code=200", end="")
"""

# Finish between watchdog iterations, after Bash has reaped the last curl.
WATCHDOG_DRIVER = """\
sleep() {
    if [[ -f ${PROBES_DONE} ]]; then
        printf x > "${DONE}"
        wait
        exit 0
    fi
    command sleep "$@"
}
source "$@" >> "${WATCHDOG_LOG}" 2>&1
"""


@pytest.fixture
def watchdog_stubs(sleep_stub, monkeypatch):
    for name, source in (("kubectl", WATCHDOG_KUBECTL), ("curl", WATCHDOG_CURL)):
        executable = sleep_stub / name
        executable.write_text(f"#!{sys.executable}\n{source}")
        executable.chmod(0o755)
    monkeypatch.setenv("STARTS", str(sleep_stub / "starts"))
    monkeypatch.setenv("STARTED", str(sleep_stub / "started"))
    monkeypatch.setenv("RELEASE", str(sleep_stub / "release"))
    monkeypatch.setenv("PROBES", str(sleep_stub / "probes.json"))
    monkeypatch.setenv("DONE", str(sleep_stub / "done"))
    monkeypatch.setenv("PROBES_DONE", str(sleep_stub / "probes-done"))
    return sleep_stub


@pytest.fixture
def port_forward(watchdog_stubs):
    with contextlib.ExitStack() as stack:

        def start(*args):
            ready_path = watchdog_stubs / "ready"
            ready = stack.enter_context(process_signal(ready_path))
            process = stack.enter_context(
                ManagedProcess(
                    command=[
                        sys.executable,
                        "-c",
                        PORT_FORWARD,
                        str(ready_path),
                        *args,
                    ],
                    env=shell_environment(),
                    health_check_funcs=[ready],
                    log_dir=str(watchdog_stubs),
                    display_name="initial-port-forward",
                    timeout=5,
                    terminate_all_matching_process_names=False,
                )
            ).proc
            (watchdog_stubs / "port-forward.pid").write_text(f"{process.pid}\n")
            return process

        yield start


@contextlib.contextmanager
def process_signal(path):
    os.mkfifo(path)
    fd = os.open(path, os.O_RDWR)
    try:

        def received(timeout):
            return (
                bool(select.select([fd], [], [], timeout)[0]) and os.read(fd, 1) == b"x"
            )

        yield received
    finally:
        os.close(fd)


def port_forward_starts(stubs):
    starts = stubs / "starts"
    if not starts.exists():
        return []
    return [json.loads(line) for line in starts.read_text().splitlines()]


def run_watchdog(stubs, outcomes, **settings):
    """Run the watchdog until curl has answered every scripted probe."""
    script = (
        Path(__file__).resolve().parents[2]
        / ".github/actions/connect-vcluster/port-forward-watchdog.sh"
    )
    pid_file = stubs / "port-forward.pid"
    pf_log = stubs / "port-forward.log"
    pf_log.write_text("original port-forward stderr\n")
    watchdog_log = stubs / "watchdog-output.log"
    watchdog_log.touch()
    initial_pid = int(pid_file.read_text()) if pid_file.exists() else None
    env = shell_environment()
    env["OUTCOMES"] = json.dumps(outcomes)
    env["WATCHDOG_LOG"] = str(watchdog_log)
    # The stub sleep returns at once, so give a port-forward that honors
    # SIGTERM plenty of polls to exit before the watchdog escalates to SIGKILL.
    env["VCLUSTER_WATCHDOG_STOP_TIMEOUT"] = "1000"
    env.update(settings)

    with contextlib.ExitStack() as stack:
        done = stack.enter_context(process_signal(stubs / "done"))
        started = stack.enter_context(process_signal(stubs / "started"))
        stack.enter_context(process_signal(stubs / "release"))
        with ManagedProcess(
            command=[
                "bash",
                "-c",
                WATCHDOG_DRIVER,
                "watchdog-driver",
                str(script),
                str(pid_file),
                str(pf_log),
                "vcluster-ns",
                "vcluster",
            ],
            env=env,
            log_dir=str(stubs),
            display_name="watchdog",
            terminate_all_matching_process_names=False,
        ) as watchdog:
            assert done(5), watchdog_log.read_text()
            # The replacement records its start independently of the watchdog.
            pid = int(pid_file.read_text()) if pid_file.exists() else None
            if pid != initial_pid:
                assert started(5), watchdog_log.read_text()
                (stubs / "release").write_bytes(b"x")
            assert watchdog.proc.wait(timeout=5) == 0, watchdog_log.read_text()
    return watchdog_log.read_text()


@pytest.mark.parametrize(
    "outcomes, failures",
    [
        # A probe slower than the former 1s connect timeout passes, and a
        # single failed probe leaves a running port-forward alone.
        (["slow", "timeout", "ok"], ["1/3"]),
        # A successful probe resets the count of consecutive failures.
        (
            ["timeout", "timeout", "ok", "timeout", "timeout"],
            ["1/3", "2/3", "1/3", "2/3"],
        ),
    ],
    ids=["slow-probe", "intermediate-success"],
)
def test_watchdog_keeps_running_port_forward(
    port_forward, watchdog_stubs, outcomes, failures
):
    running = port_forward()

    log = run_watchdog(watchdog_stubs, outcomes)

    assert re.findall(r"Probe failed \((\d+/\d+)\)", log) == failures
    assert "Watchdog restarting" not in log
    assert port_forward_starts(watchdog_stubs) == []
    assert running.poll() is None
    assert (watchdog_stubs / "port-forward.pid").read_text() == f"{running.pid}\n"
    probes = json.loads((watchdog_stubs / "probes.json").read_text())
    assert all(
        probe[probe.index("--max-time") + 1] == "10"
        and probe[-1] == "https://127.0.0.1:8443/healthz"
        for probe in probes
    )
    assert (watchdog_stubs / "delays").read_text().split() == ["3"] * len(outcomes)


def test_watchdog_reuses_reachable_tunnel_without_pid(watchdog_stubs):
    log = run_watchdog(watchdog_stubs, ["ok", "refused", "ok"])

    assert "Watchdog restarting" not in log
    assert port_forward_starts(watchdog_stubs) == []
    assert not (watchdog_stubs / "port-forward.pid").exists()


def test_watchdog_recovers_unreachable_tunnel_without_pid(watchdog_stubs):
    log = run_watchdog(watchdog_stubs, ["refused"] * 3 + ["ok"])

    assert re.findall(r"Probe failed \((\d+/\d+)\)", log) == ["1/3", "2/3", "3/3"]
    assert (
        "Watchdog restarting vCluster API port-forward: "
        "3 consecutive failed probes with no recorded port-forward PID"
    ) in log
    diagnostics = log.split("Watchdog restarting", 1)[0]
    assert "Last probe: curl_exit=7" in diagnostics
    assert "http_code=000" in diagnostics
    assert "original port-forward stderr" in diagnostics
    assert "pod=vcluster-0 uid=test-uid syncer_restarts=2" in diagnostics
    [start] = port_forward_starts(watchdog_stubs)
    assert (watchdog_stubs / "port-forward.pid").read_text() == f"{start['pid']}\n"


@pytest.mark.parametrize("reaped", [True, False], ids=["reaped", "zombie"])
def test_watchdog_restarts_exited_port_forward(port_forward, watchdog_stubs, reaped):
    exited = port_forward()
    exited.kill()
    if reaped:
        exited.wait()
    else:
        # Once the connect-vcluster step ends, its port-forward may go unreaped.
        os.waitid(os.P_PID, exited.pid, os.WEXITED | os.WNOWAIT)

    log = run_watchdog(watchdog_stubs, ["ok"], POD_LOOKUP_EXIT="1")

    assert (
        f"Watchdog restarting vCluster API port-forward: pid {exited.pid} exited" in log
    )
    assert "Probe failed" not in log
    assert "Last probe: curl_exit=not-run" in log
    assert "original port-forward stderr" in log
    assert "pod=vcluster-0 uid=test-uid syncer_restarts=2" in log
    [start] = port_forward_starts(watchdog_stubs)
    assert start["args"] == [
        "port-forward",
        "-n",
        "vcluster-ns",
        "svc/vcluster",
        "8443:443",
    ]
    assert (watchdog_stubs / "port-forward.pid").read_text() == f"{start['pid']}\n"


@pytest.mark.parametrize(
    "args, settings, stopped_by",
    [
        ((), {}, signal.SIGTERM),
        (
            ("ignore-sigterm",),
            {"VCLUSTER_WATCHDOG_STOP_TIMEOUT": "200"},
            signal.SIGKILL,
        ),
    ],
    ids=["sigterm", "sigkill"],
)
def test_watchdog_replaces_unresponsive_port_forward(
    port_forward, watchdog_stubs, args, settings, stopped_by
):
    unresponsive = port_forward(*args)

    log = run_watchdog(watchdog_stubs, ["timeout"] * 3 + ["ok"], **settings)

    assert re.findall(r"Probe failed \((\d+/\d+)\)", log) == ["1/3", "2/3", "3/3"]
    assert (
        "Watchdog restarting vCluster API port-forward: "
        f"3 consecutive failed probes with pid {unresponsive.pid} running"
    ) in log
    assert ("sending SIGKILL" in log) == (stopped_by == signal.SIGKILL)
    diagnostics = log.split("Watchdog restarting", 1)[0]
    assert "Last probe: curl_exit=28 curl: (28) Operation timed out" in diagnostics
    assert "http_code=000" in diagnostics
    assert "original port-forward stderr" in diagnostics
    assert "pod=vcluster-0 uid=test-uid syncer_restarts=2" in diagnostics
    # The replacement started only after the old port-forward had exited.
    assert "starting a replacement anyway" not in log
    assert unresponsive.poll() == -stopped_by
    [start] = port_forward_starts(watchdog_stubs)
    assert (watchdog_stubs / "port-forward.pid").read_text() == f"{start['pid']}\n"
