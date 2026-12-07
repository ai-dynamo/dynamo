# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise shell retries without a Kubernetes cluster or real retry delays."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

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
    assert (kubectl_stub / "delays").read_text() == "5\n5\n5\n"


@pytest.mark.parametrize(
    "error",
    [
        "Error from server (Forbidden): namespaces is forbidden",
        "error: error parsing manifest: unexpected EOF",
        "error: timed out waiting for the condition",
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


@pytest.mark.parametrize("exit_code", [0, 1])
def test_aks_job_collects_junit_without_forward(tmp_path, monkeypatch, exit_code):
    endpoint = "https://test-vcluster.test-namespace:443"
    stub = tmp_path / "kubectl"
    stub.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "if args[0] == 'connect':\n"
        "    assert args[-3:] == ['--server', os.environ['ENDPOINT'], '--print']\n"
        "    print('guest-config-placeholder')\n"
        "elif 'config' in args:\n"
        "    print(os.environ['ENDPOINT'])\n"
        "elif Path(sys.argv[0]).name == 'helm':\n"
        "    assert args[1] == 'dgdr-smoke'\n"
        "    with Path(os.environ['RESULTS_DIR'], 'helm-calls').open('a') as calls:\n"
        "        print(args[0], file=calls)\n"
        "    if args[0] == 'install':\n"
        "        assert args[2] == '.github/ci/dgdr-aks-pilot'\n"
        "        assert 'platformChartParts=2' in args\n"
        "        config = args[args.index('--set-file') + 1].split('=', 1)[1]\n"
        "        assert Path(config).read_text().strip() == 'guest-config-placeholder'\n"
        "    elif args[0] == 'test':\n"
        "        sys.exit(int(os.environ['TEST_EXIT']))\n"
        "else:\n"
        "    assert args[:3] == ['--request-timeout=15s', '-n', 'test-namespace']\n"
        "    assert not set(args) & {'port-forward', 'exec', 'attach', '-f=true', '--follow'}\n"
        "    if args[3:5] == ['create', 'configmap']:\n"
        "        part = Path(args[-1].split('=', 2)[2]).read_bytes()\n"
        "        Path(os.environ['RESULTS_DIR'], args[5]).write_bytes(part)\n"
        "    elif args[3:5] == ['get', 'pods'] and 'jsonpath=' in args[-1]:\n"
        "        print('dgdr-smoke-testpod')\n"
        "    elif args[3] == 'logs':\n"
        "        assert args[4:] == ['dgdr-smoke-testpod', '-c', 'smoke']\n"
        "        print('DGDR_JUNIT_BASE64:PHRlc3RzdWl0ZXMvPg==')\n"
    )
    stub.chmod(0o755)
    (tmp_path / "vcluster").symlink_to(stub)
    (tmp_path / "helm").symlink_to(stub)
    platform_chart = tmp_path / "platform.tgz"
    platform_chart.write_bytes(bytes(512 * 1024) + b"last part")
    for name, value in {
        "NAMESPACE": "test-namespace",
        "VCLUSTER_NAME": "test-vcluster",
        "SOURCE_SHA": "a" * 40,
        "REGISTRY": "registry.example.com",
        "REPOSITORY": "operator",
        "OPERATOR_TAG": "operator-tag",
        "PLANNER_IMAGE": "registry.example.com/planner:tag",
        "RESULTS_DIR": str(tmp_path),
        "ENDPOINT": endpoint,
        "TEST_EXIT": str(exit_code),
        "PLATFORM_CHART": str(platform_chart),
        "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
    }.items():
        monkeypatch.setenv(name, value)
    script = Path(__file__).resolve().parents[2] / ".github/scripts/dgdr-aks-job.sh"
    result = subprocess.run(
        ["bash", str(script)],
        capture_output=True,
        text=True,
        timeout=5,
        env=shell_environment(),
    )

    assert result.returncode == exit_code, result.stderr
    assert (tmp_path / "junit.xml").read_text() == "<testsuites/>"
    assert (tmp_path / "helm-calls").read_text().splitlines() == [
        "install",
        "test",
        "uninstall",
    ]
    staged_chart = (tmp_path / "dgdr-smoke-platform-00").read_bytes() + (
        tmp_path / "dgdr-smoke-platform-01"
    ).read_bytes()
    assert staged_chart == platform_chart.read_bytes()


def test_aks_helm_chart_uses_restricted_job():
    helm = shutil.which("helm")
    if helm is None:
        pytest.skip("Helm is required to render the pilot chart")
    chart = Path(__file__).resolve().parents[2] / ".github/ci/dgdr-aks-pilot"
    result = subprocess.run(
        [
            helm,
            "template",
            "dgdr-smoke",
            str(chart),
            "--set",
            "platformChartParts=2",
            "--set-string",
            "guestKubeconfig=guest-config-placeholder,sourceSHA=test,operatorImageRepository=operator,operatorTag=tag,plannerImage=planner",
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    )
    secret, job = list(yaml.safe_load_all(result.stdout))
    assert secret["kind"] == "Secret"
    assert job["kind"] == "Job"
    assert job["metadata"]["annotations"]["helm.sh/hook"] == "test"
    pod = job["spec"]["template"]["spec"]
    container = pod["containers"][0]
    assert job["spec"]["activeDeadlineSeconds"] == 1800
    assert job["spec"]["ttlSecondsAfterFinished"] == 900
    assert pod["automountServiceAccountToken"] is False
    assert pod["securityContext"]["runAsNonRoot"] is True
    assert container["securityContext"]["readOnlyRootFilesystem"] is True
    assert container["volumeMounts"][0] == {
        "name": "guest",
        "mountPath": "/guest",
        "readOnly": True,
    }
    assert "guest-config-placeholder" not in json.dumps(job)
    assert [
        item["configMap"]["name"] for item in pod["volumes"][1]["projected"]["sources"]
    ] == ["dgdr-smoke-platform-00", "dgdr-smoke-platform-01"]
