# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise shell retries without a Kubernetes cluster or real retry delays."""

import json
import os
import re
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

REPO = Path(__file__).resolve().parents[2]
ACTIONS = REPO / ".github/actions"
RETRY_SCRIPT = REPO / ".github/scripts/retry_kubectl.sh"
GATE_SCRIPT = REPO / ".github/scripts/wait_for_stable_vcluster_api.sh"
MARKER = "::warning title=ci-retry::"

# stderr of the four setup failures seen in CI, as kubectl and helm printed it.
EOF_ON_APPLY = "Unable to connect to the server: unexpected EOF"
HELM_EOF_THEN_REFUSED = (
    'Error: could not get server version from Kubernetes: Get "https://127.0.0.1:8443/version?timeout=32s": '
    "dial tcp 127.0.0.1:8443: connect: connection refused - error from a previous attempt: unexpected EOF"
)
OPENAPI_CLIENT_TIMEOUT = (
    'E1209 20:11:09.328148     251 request.go:1196] "Unexpected error when reading response body" '
    'err="context deadline exceeded (Client.Timeout or context cancellation while reading body)"\n'
    'error: error validating "STDIN": error validating data: failed to download openapi: unexpected error '
    "when reading response body. Please retry. Original error: net/http: request canceled "
    "(Client.Timeout or context cancellation while reading body); if you choose to ignore these errors, "
    "turn validation off with --validate=false"
)
HELM_OPENAPI_REFUSED = (
    'Error: unable to build kubernetes objects from release manifest: error validating "": error validating '
    'data: failed to download openapi: Get "https://127.0.0.1:8443/openapi/v2?timeout=32s": dial tcp '
    "127.0.0.1:8443: connect: connection refused"
)

TRANSIENT_ERRORS = {
    "eof-on-apply": EOF_ON_APPLY,
    "helm-eof-then-refused": HELM_EOF_THEN_REFUSED,
    "openapi-client-timeout": OPENAPI_CLIENT_TIMEOUT,
    "helm-openapi-refused": HELM_OPENAPI_REFUSED,
    "eof": "Unable to connect to the server: EOF",
    "refused": "The connection to the server 127.0.0.1:8443 was refused - did you specify the right host or port?",
    "reset": "Unable to connect to the server: read: connection reset by peer",
    "tls-timeout": "Unable to connect to the server: net/http: TLS handshake timeout",
    "deadline": "Unable to connect to the server: context deadline exceeded",
    "request-canceled": "Unable to connect to the server: net/http: request canceled "
    "(Client.Timeout exceeded while awaiting headers)",
    "http2-lost": "Unable to connect to the server: http2: client connection lost",
    "io-timeout": "Unable to connect to the server: dial tcp 127.0.0.1:8443: i/o timeout",
    "url-eof": 'error: unable to recognize "/tmp/manifest": Get "https://127.0.0.1:8443/api?timeout=32s": EOF',
    "url-deadline": 'Error: Kubernetes cluster unreachable: Get "https://127.0.0.1:8443/version": '
    "context deadline exceeded",
    "unavailable": "Error from server (ServiceUnavailable): the server is currently unable to handle the request",
    "etcd-timeout": "Error from server: etcdserver: request timed out",
}

PERMANENT_ERRORS = {
    "forbidden": "Error from server (Forbidden): namespaces is forbidden",
    "already-exists": 'Error from server (AlreadyExists): namespaces "dynamo" already exists',
    "not-found": 'Error from server (NotFound): namespaces "dynamo" not found',
    "invalid": 'Error from server (Invalid): PersistentVolume "model-cache" is invalid: '
    "spec.capacity: Required value",
    "parse-eof": "error: error parsing manifest: unexpected EOF",
    "wait-timeout": "error: timed out waiting for the condition",
    # A webhook that refuses a connection is still an answer to the request.
    "webhook-refused": 'Error from server (InternalError): error when creating "cache.yaml": Internal error '
    'occurred: failed calling webhook "validate.nvidia.com": failed to call webhook: Post '
    '"https://dynamo-webhook.default.svc:443/validate?timeout=10s": dial tcp 10.0.12.7:443: connect: '
    "connection refused",
    # One rejected object fails the apply even after the tunnel comes back.
    "forbidden-and-eof": "Error from server (Forbidden): namespaces is forbidden\n"
    + EOF_ON_APPLY,
    # A watch that lost its tunnel logs through klog; the wait itself timed out.
    "wait-timeout-after-klog-refused": "W1209 20:11:09.328148     251 reflector.go:561] failed to list: Get "
    '"https://127.0.0.1:8443/apis": dial tcp 127.0.0.1:8443: connect: connection refused\n'
    "error: timed out waiting for the condition on customresourcedefinitions/dgdr.nvidia.com",
}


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


def write_executable(path, text):
    path.write_text(text)
    path.chmod(0o755)


# Records every call. Calls whose arguments contain FAIL_MATCH fail with ERROR
# FAILURES times; RESPONSES maps an argument substring to the stdout of a call.
KUBECTL_STUB = """
import json, os, pathlib, sys
state = pathlib.Path(os.environ['CALLS'])
calls = json.loads(state.read_text()) if state.exists() else []
args = sys.argv[1:]
manifest = args[args.index('-f') + 1] if '-f' in args else None
payload = None
if manifest is not None:
    payload = sys.stdin.read() if manifest == '-' else pathlib.Path(manifest).read_text()
calls.append({'args': args, 'payload': payload, 'manifest': manifest})
state.write_text(json.dumps(calls))
match = os.environ.get('FAIL_MATCH', '')
joined = ' '.join(args)
matching = [c for c in calls if match in ' '.join(c['args'])]
if match in joined and len(matching) <= int(os.environ.get('FAILURES', '0')):
    sys.stdout.write(os.environ.get('FAIL_STDOUT', ''))
    print(os.environ['ERROR'], file=sys.stderr)
    sys.exit(7)
for needle, text in json.loads(os.environ.get('RESPONSES', '[]')):
    if needle in joined:
        print(text)
        break
else:
    print('ok')
"""

# A release history kept in HELM_STATE. upgrade/install fails FAILURES times
# with ERROR and can leave a LEAVE_PENDING revision behind, and it refuses a
# release with a pending revision the way helm does.
HELM_STUB = """
import json, os, pathlib, sys
path = pathlib.Path(os.environ['HELM_STATE'])
if path.exists():
    state = json.loads(path.read_text())
else:
    state = {'calls': [], 'revisions': json.loads(os.environ.get('REVISIONS', '[]'))}
args = sys.argv[1:]
state['calls'].append({'args': args, 'kubeconfig': os.environ.get('KUBECONFIG')})
revisions = state['revisions']
code = 0
if args[0] == 'history':
    if os.environ.get('HISTORY_ERROR'):
        print(os.environ['HISTORY_ERROR'], file=sys.stderr)
        code = 1
    elif not revisions:
        print('Error: release: not found', file=sys.stderr)
        code = 1
    else:
        print(json.dumps(revisions[-1:] if '--max' in args else revisions))
elif args[0] == 'rollback':
    if os.environ.get('ROLLBACK_ERROR'):
        print(os.environ['ROLLBACK_ERROR'], file=sys.stderr)
        code = 1
    else:
        for revision in revisions:
            revision['status'] = 'superseded'
        revisions.append({'revision': revisions[-1]['revision'] + 1, 'status': 'deployed'})
        print('Rollback was a success! Happy Helming!')
elif args[0] == 'uninstall':
    revisions.clear()
    print('release uninstalled')
else:
    attempts = [c for c in state['calls'] if c['args'][0] in ('upgrade', 'install')]
    if len(attempts) <= int(os.environ.get('FAILURES', '0')):
        for line in os.environ.get('DEBUG_LINES', '').splitlines():
            print(line, file=sys.stderr)
        print(os.environ['ERROR'], file=sys.stderr)
        if os.environ.get('LEAVE_PENDING'):
            number = revisions[-1]['revision'] + 1 if revisions else 1
            revisions.append({'revision': number, 'status': os.environ['LEAVE_PENDING']})
        code = 1
    elif any(r['status'].startswith('pending') for r in revisions):
        print('Error: UPGRADE FAILED: another operation (install/upgrade/rollback) is in progress',
              file=sys.stderr)
        code = 1
    else:
        number = revisions[-1]['revision'] + 1 if revisions else 1
        revisions.append({'revision': number, 'status': 'deployed'})
        print('Release has been upgraded. Happy Helming!')
path.write_text(json.dumps(state))
sys.exit(code)
"""

# Answers /readyz with the outcomes in READYZ, one per call; the last repeats.
READYZ_STUB = """
import json, os, pathlib, sys
state = pathlib.Path(os.environ['CALLS'])
calls = json.loads(state.read_text()) if state.exists() else []
calls.append(sys.argv[1:])
state.write_text(json.dumps(calls))
outcomes = os.environ['READYZ'].split()
if outcomes[min(len(calls), len(outcomes)) - 1] == 'ok':
    print('ok')
else:
    print('Unable to connect to the server: unexpected EOF', file=sys.stderr)
    sys.exit(1)
"""

# Drops the options and the duration of `timeout`, then runs the command.
TIMEOUT_STUB = """#!/bin/sh
while [ "$#" -gt 0 ]; do
    case "$1" in
        -*) shift ;;
        *) shift; break ;;
    esac
done
exec "$@"
"""


@pytest.fixture
def stubs(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    write_executable(bin_dir / "kubectl", f"#!{sys.executable}\n{KUBECTL_STUB}")
    write_executable(bin_dir / "helm", f"#!{sys.executable}\n{HELM_STUB}")
    write_executable(bin_dir / "timeout", TIMEOUT_STUB)
    write_executable(bin_dir / "sleep", '#!/bin/sh\nprintf "%s\\n" "$1" >> "$DELAYS"\n')
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("CALLS", str(tmp_path / "calls.json"))
    monkeypatch.setenv("HELM_STATE", str(tmp_path / "helm.json"))
    monkeypatch.setenv("DELAYS", str(tmp_path / "delays"))
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    return tmp_path


def kubectl_calls(tmp_path):
    return json.loads((tmp_path / "calls.json").read_text())


def helm_calls(tmp_path):
    return json.loads((tmp_path / "helm.json").read_text())["calls"]


def delays(tmp_path):
    path = tmp_path / "delays"
    return path.read_text().split() if path.exists() else []


def marker_lines(output):
    return [line for line in output.splitlines() if line.startswith(MARKER)]


def run_bash(script, *args, env=None):
    return subprocess.run(
        ["bash", "-euo", "pipefail", "-c", script, "test", str(RETRY_SCRIPT), *args],
        capture_output=True,
        text=True,
        timeout=8,
        env=env or shell_environment(),
    )


def run_retry(*args):
    return run_bash('source "$1"; shift; retry_kubectl "$@"', *args)


# "bare" keeps errexit active inside the function; "or-exit" suspends it.
CALL_FORMS = {
    "bare": 'source "$1"; shift; KUBECONFIG="$KC" retry_helm "$@"',
    "or-exit": 'source "$1"; shift; KUBECONFIG="$KC" retry_helm "$@" || exit "$?"',
}


def run_helm_retry(tmp_path, *args, form="bare"):
    env = shell_environment()
    env["KC"] = str(tmp_path / "kubeconfig-vcluster")
    return run_bash(CALL_FORMS[form], *args, env=env)


HELM_ARGS = (
    "dynamo-platform",
    "default",
    "--",
    "upgrade",
    "--install",
    "dynamo-platform",
    ".",
)


@pytest.mark.parametrize(
    "error", list(TRANSIENT_ERRORS.values()), ids=list(TRANSIENT_ERRORS)
)
def test_recovers_connection_failure(stubs, monkeypatch, error):
    monkeypatch.setenv("ERROR", error)
    monkeypatch.setenv("FAILURES", "1")
    manifest = stubs / "manifest.yaml"
    manifest.write_text("kind: Namespace\n")

    result = run_retry("apply", "-f", str(manifest))

    assert result.returncode == 0, result.stderr
    calls = kubectl_calls(stubs)
    assert len(calls) == 2
    assert all(call["payload"] == manifest.read_text() for call in calls)
    assert all("--request-timeout=30s" in call["args"] for call in calls)
    assert delays(stubs) == ["5"]
    assert marker_lines(result.stderr) == [
        f"{MARKER}kubectl attempt 1/6 failed with a transport error; retrying in 5s"
    ]


def test_stops_after_six_attempts(stubs, monkeypatch):
    monkeypatch.setenv("ERROR", EOF_ON_APPLY)
    monkeypatch.setenv("FAILURES", "10")
    manifest = stubs / "manifest.yaml"
    manifest.write_text("kind: PersistentVolume\n")

    result = run_retry("apply", "-f", str(manifest))

    assert result.returncode == 7
    calls = kubectl_calls(stubs)
    assert len(calls) == 6
    assert all(call["payload"] == "kind: PersistentVolume\n" for call in calls)
    assert delays(stubs) == ["5", "10", "15", "20", "30"]
    assert len(marker_lines(result.stderr)) == 5


@pytest.mark.parametrize(
    "error", list(PERMANENT_ERRORS.values()), ids=list(PERMANENT_ERRORS)
)
def test_does_not_retry_non_connection_errors(stubs, monkeypatch, error):
    monkeypatch.setenv("ERROR", error)
    monkeypatch.setenv("FAILURES", "10")

    result = run_retry("get", "namespaces")

    assert result.returncode == 7
    assert len(kubectl_calls(stubs)) == 1
    assert delays(stubs) == []
    assert marker_lines(result.stderr) == []


def test_retried_output_stays_out_of_stdout(stubs, monkeypatch):
    monkeypatch.setenv("ERROR", EOF_ON_APPLY)
    monkeypatch.setenv("FAILURES", "1")
    monkeypatch.setenv(
        "FAIL_STDOUT", "persistentvolume/model-cache serverside-applied\n"
    )

    result = run_retry("get", "pv", "model-cache", "-o", "name")

    assert result.returncode == 0, result.stderr
    assert result.stdout == "ok\n"
    assert "persistentvolume/model-cache serverside-applied" in result.stderr


@pytest.mark.parametrize(
    "error",
    [HELM_EOF_THEN_REFUSED, HELM_OPENAPI_REFUSED],
    ids=["eof-then-refused", "openapi-refused"],
)
def test_helm_retries_transport_error(stubs, monkeypatch, error):
    monkeypatch.setenv("ERROR", error)
    monkeypatch.setenv("FAILURES", "1")
    monkeypatch.setenv(
        "DEBUG_LINES",
        "E1209 17:31:50.411860     604 request.go:1255] Unexpected error when reading response body: "
        "unexpected EOF\nhelm.go:86: [debug] could not get server version from Kubernetes",
    )

    result = run_helm_retry(stubs, *HELM_ARGS)

    assert result.returncode == 0, result.stderr
    assert [call["args"][0] for call in helm_calls(stubs)] == ["upgrade", "upgrade"]
    assert delays(stubs) == ["5"]
    assert marker_lines(result.stderr) == [
        f"{MARKER}helm attempt 1/6 failed with a transport error; retrying in 5s"
    ]
    assert result.stdout == "Release has been upgraded. Happy Helming!\n"


@pytest.mark.parametrize(
    "debug_lines,error",
    [
        # helm --wait gave up; a status poll had lost the tunnel meanwhile.
        (
            "wait.go:48: [debug] Error received when checking status of resource snapshot-agent. Error: "
            '\'Get "https://127.0.0.1:8443/apis/apps/v1/namespaces/default/daemonsets/snapshot-agent": '
            "dial tcp 127.0.0.1:8443: connect: connection refused'",
            "Error: INSTALLATION FAILED: context deadline exceeded",
        ),
        (
            "",
            "Error: UPGRADE FAILED: another operation (install/upgrade/rollback) is in progress",
        ),
        (
            "",
            'Error: INSTALLATION FAILED: namespaces "default" is forbidden: User "ci" cannot get resource '
            '"namespaces" in API group "" in the namespace "default"',
        ),
        (
            "",
            'Error: INSTALLATION FAILED: Internal error occurred: failed calling webhook "validate.nvidia.com": '
            'failed to call webhook: Post "https://dynamo-webhook.default.svc:443/validate?timeout=10s": dial '
            "tcp 10.0.12.7:443: connect: connection refused",
        ),
    ],
    ids=["wait-timeout", "pending-operation", "forbidden", "webhook-refused"],
)
def test_helm_does_not_retry_non_transport_errors(
    stubs, monkeypatch, debug_lines, error
):
    monkeypatch.setenv("DEBUG_LINES", debug_lines)
    monkeypatch.setenv("ERROR", error)
    monkeypatch.setenv("FAILURES", "10")

    result = run_helm_retry(stubs, *HELM_ARGS)

    assert result.returncode == 1
    assert [call["args"][0] for call in helm_calls(stubs)] == ["upgrade"]
    assert delays(stubs) == []
    assert marker_lines(result.stderr) == []


@pytest.mark.parametrize("form", CALL_FORMS)
def test_helm_stops_after_six_attempts(stubs, monkeypatch, form):
    monkeypatch.setenv("ERROR", HELM_EOF_THEN_REFUSED)
    monkeypatch.setenv("FAILURES", "10")

    result = run_helm_retry(stubs, *HELM_ARGS, form=form)

    assert result.returncode == 1
    assert [call["args"][0] for call in helm_calls(stubs)] == ["upgrade"] * 6
    assert delays(stubs) == ["5", "10", "15", "20", "30"]
    assert len(marker_lines(result.stderr)) == 5


@pytest.mark.parametrize("form", CALL_FORMS)
@pytest.mark.parametrize(
    "revisions,pending,cleanup",
    [
        (
            [],
            "pending-install",
            ["uninstall", "dynamo-platform", "--namespace", "default"],
        ),
        (
            [{"revision": 1, "status": "deployed"}],
            "pending-upgrade",
            ["rollback", "dynamo-platform", "1", "--namespace", "default"],
        ),
        (
            [
                {"revision": 1, "status": "superseded"},
                {"revision": 2, "status": "deployed"},
            ],
            "pending-rollback",
            ["rollback", "dynamo-platform", "2", "--namespace", "default"],
        ),
    ],
    ids=["pending-install", "pending-upgrade", "pending-rollback"],
)
def test_helm_cleans_own_pending_revision_before_retry(
    stubs, monkeypatch, form, revisions, pending, cleanup
):
    monkeypatch.setenv("REVISIONS", json.dumps(revisions))
    monkeypatch.setenv("LEAVE_PENDING", pending)
    monkeypatch.setenv("ERROR", HELM_EOF_THEN_REFUSED)
    monkeypatch.setenv("FAILURES", "1")

    result = run_helm_retry(stubs, "--reset-pending=true", *HELM_ARGS, form=form)

    assert result.returncode == 0, result.stderr
    calls = helm_calls(stubs)
    assert [call["args"][0] for call in calls] == [
        "history",
        "upgrade",
        "history",
        "history",
        cleanup[0],
        "upgrade",
    ]
    assert calls[4]["args"] == cleanup
    # The cleanup reaches the same cluster as the command.
    assert {call["kubeconfig"] for call in calls} == {
        str(stubs / "kubeconfig-vcluster")
    }
    assert len(marker_lines(result.stderr)) == 1


def test_helm_leaves_pending_revision_it_did_not_create(stubs, monkeypatch):
    # Another job's install is in flight before this call starts.
    monkeypatch.setenv(
        "REVISIONS", json.dumps([{"revision": 1, "status": "pending-install"}])
    )
    monkeypatch.setenv("ERROR", HELM_EOF_THEN_REFUSED)
    monkeypatch.setenv("FAILURES", "1")

    result = run_helm_retry(stubs, "--reset-pending=true", *HELM_ARGS)

    assert result.returncode == 1
    assert [call["args"][0] for call in helm_calls(stubs)] == [
        "history",
        "upgrade",
        "upgrade",
    ]
    assert "already pending-install" in result.stderr
    assert (
        "another operation (install/upgrade/rollback) is in progress" in result.stderr
    )


@pytest.mark.parametrize(
    "flag",
    [None, "--reset-pending=false", "--reset-pending="],
    ids=["absent", "false", "empty"],
)
def test_helm_keeps_pending_revision_without_ownership(stubs, monkeypatch, flag):
    monkeypatch.setenv("LEAVE_PENDING", "pending-install")
    monkeypatch.setenv("ERROR", HELM_EOF_THEN_REFUSED)
    monkeypatch.setenv("FAILURES", "1")
    args = HELM_ARGS if flag is None else (flag, *HELM_ARGS)

    result = run_helm_retry(stubs, *args)

    assert result.returncode == 1
    assert [call["args"][0] for call in helm_calls(stubs)] == ["upgrade", "upgrade"]


def test_helm_unreadable_history_disables_cleanup(stubs, monkeypatch):
    monkeypatch.setenv(
        "HISTORY_ERROR",
        'Error: Kubernetes cluster unreachable: Get "https://127.0.0.1:8443/version": dial tcp '
        "127.0.0.1:8443: connect: connection refused",
    )
    monkeypatch.setenv("ERROR", HELM_EOF_THEN_REFUSED)
    monkeypatch.setenv("FAILURES", "1")

    result = run_helm_retry(stubs, "--reset-pending=true", *HELM_ARGS)

    assert result.returncode == 0, result.stderr
    assert [call["args"][0] for call in helm_calls(stubs)] == [
        "history",
        "upgrade",
        "upgrade",
    ]


def test_helm_failing_cleanup_still_ends_after_six_attempts(stubs, monkeypatch):
    monkeypatch.setenv("REVISIONS", json.dumps([{"revision": 1, "status": "deployed"}]))
    monkeypatch.setenv("LEAVE_PENDING", "pending-upgrade")
    monkeypatch.setenv("ROLLBACK_ERROR", "Error: rollback refused")
    monkeypatch.setenv("ERROR", HELM_EOF_THEN_REFUSED)
    monkeypatch.setenv("FAILURES", "1")

    result = run_helm_retry(stubs, "--reset-pending=true", *HELM_ARGS)

    assert result.returncode == 1
    commands = [call["args"][0] for call in helm_calls(stubs)]
    # The pending revision is never cleaned, so no second upgrade runs.
    assert commands == ["history", "upgrade"] + ["history", "history", "rollback"] * 5
    assert delays(stubs) == ["5", "10", "15", "20", "30"]


@pytest.mark.parametrize(
    "args",
    [
        ("dynamo-platform", "default", "upgrade", "--install", "dynamo-platform", "."),
        HELM_ARGS + ("--kubeconfig", "/tmp/host"),
        HELM_ARGS + ("--kube-context=host",),
    ],
    ids=["missing-separator", "kubeconfig-flag", "kube-context-flag"],
)
def test_helm_rejects_bad_usage(stubs, args):
    result = run_helm_retry(stubs, *args)

    assert result.returncode == 2
    assert not (stubs / "helm.json").exists()


def run_gate(tmp_path, monkeypatch, outcomes, *settings):
    write_executable(tmp_path / "bin" / "kubectl", f"#!{sys.executable}\n{READYZ_STUB}")
    monkeypatch.setenv("READYZ", outcomes)
    kubeconfig = tmp_path / "kubeconfig-vcluster"
    return subprocess.run(
        ["bash", str(GATE_SCRIPT), str(kubeconfig), *settings],
        capture_output=True,
        text=True,
        timeout=8,
        env=shell_environment(),
    )


def test_gate_passes_after_consecutive_reads(stubs, monkeypatch):
    result = run_gate(stubs, monkeypatch, "ok", "3", "5", "60")

    assert result.returncode == 0, result.stdout + result.stderr
    calls = kubectl_calls(stubs)
    assert (
        calls
        == [
            [
                f"--kubeconfig={stubs / 'kubeconfig-vcluster'}",
                "--request-timeout=10s",
                "get",
                "--raw",
                "/readyz",
            ]
        ]
        * 3
    )
    assert delays(stubs) == ["5", "5"]
    assert re.search(
        r"vCluster API stable after \d+s: 3 reads, 0 failed", result.stdout
    )
    assert marker_lines(result.stdout) == []


def test_gate_failure_restarts_the_count(stubs, monkeypatch):
    result = run_gate(stubs, monkeypatch, "ok ok fail ok ok ok", "3", "5", "60")

    assert result.returncode == 0, result.stdout + result.stderr
    assert len(kubectl_calls(stubs)) == 6
    assert "/readyz read 3 failed after 2 in a row:" in result.stdout
    assert "/readyz read 6 succeeded (3/3 in a row)" in result.stdout
    assert re.search(
        r"vCluster API stable after \d+s: 6 reads, 1 failed", result.stdout
    )
    assert len(marker_lines(result.stdout)) == 1


def test_gate_gives_up_after_bounded_reads(stubs, monkeypatch):
    result = run_gate(stubs, monkeypatch, "fail", "3", "5", "20")

    assert result.returncode == 1
    # 20 s / 5 s plus the 3 reads needed; the fake sleep never advances time.
    assert len(kubectl_calls(stubs)) == 7
    assert (
        "::error::vCluster API was not stable within 20s: 7 reads, 7 failed"
        in result.stdout
    )
    assert len(marker_lines(result.stdout)) == 6


def load_step(action, name):
    data = yaml.safe_load((ACTIONS / action / "action.yml").read_text())
    return next(step for step in data["runs"]["steps"] if step.get("name") == name)


def render(text, context):
    # Fails with KeyError on an expression the test did not expect.
    return re.sub(r"\$\{\{\s*(.+?)\s*\}\}", lambda m: context[m.group(1)], text)


def run_action_step(tmp_path, action, name, context):
    workspace = tmp_path / "workspace"
    workspace.mkdir(exist_ok=True)
    context = {
        "github.workspace": str(workspace),
        "github.action_path": str(ACTIONS / action),
        "github.run_id": "1",
        **context,
    }
    step = load_step(action, name)
    env = shell_environment()
    env.update(
        {key: render(str(value), context) for key, value in step.get("env", {}).items()}
    )
    for variable in ("GITHUB_OUTPUT", "GITHUB_ENV", "GITHUB_STEP_SUMMARY"):
        env[variable] = str(tmp_path / variable.lower())
    env["GITHUB_WORKSPACE"] = str(workspace)
    script = tmp_path / "step.sh"
    script.write_text(render(step["run"], context))
    # The command line GitHub uses for `shell: bash`.
    return subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", str(script)],
        capture_output=True,
        text=True,
        timeout=8,
        cwd=workspace,
        env=env,
    )


def test_model_cache_step_survives_tunnel_drop(stubs, monkeypatch):
    # The PV applied, then the tunnel dropped before the PVC (deploy-operator job).
    monkeypatch.setenv("FAIL_MATCH", "apply")
    monkeypatch.setenv("FAILURES", "1")
    monkeypatch.setenv("ERROR", EOF_ON_APPLY)
    monkeypatch.setenv(
        "FAIL_STDOUT", "persistentvolume/model-cache serverside-applied\n"
    )

    result = run_action_step(
        stubs,
        "setup-dynamo-operator",
        "Create shared model cache PV/PVC",
        {
            "inputs.model_cache_server": "cache.example",
            "inputs.model_cache_path": "/models",
            "inputs.model_cache_pvc": "model-cache",
        },
    )

    assert result.returncode == 0, result.stdout + result.stderr
    calls = kubectl_calls(stubs)
    assert len(calls) == 2
    assert calls[0]["payload"] == calls[1]["payload"]
    assert "kind: PersistentVolume\n" in calls[0]["payload"]
    assert "kind: PersistentVolumeClaim\n" in calls[0]["payload"]
    assert "server: cache.example\n" in calls[0]["payload"]
    assert len(marker_lines(result.stderr)) == 1


def test_hf_secret_step_survives_tunnel_drop_and_removes_manifest(stubs, monkeypatch):
    monkeypatch.setenv("FAIL_MATCH", "apply")
    monkeypatch.setenv("FAILURES", "1")
    monkeypatch.setenv("ERROR", EOF_ON_APPLY)
    monkeypatch.setenv(
        "RESPONSES",
        json.dumps([["--dry-run=client", "kind: Secret\ndata: {HF_TOKEN: c2VjcmV0}"]]),
    )

    result = run_action_step(
        stubs,
        "setup-dynamo-operator",
        "Create HF token secret",
        {"inputs.hf_token": "secret"},
    )

    assert result.returncode == 0, result.stdout + result.stderr
    applies = [call for call in kubectl_calls(stubs) if "apply" in call["args"]]
    assert len(applies) == 2
    assert (
        applies[0]["payload"]
        == applies[1]["payload"]
        == "kind: Secret\ndata: {HF_TOKEN: c2VjcmV0}\n"
    )
    # The file held the token; the step removes it on exit.
    assert not Path(applies[0]["manifest"]).exists()


def test_host_namespace_step_survives_api_timeout(stubs, monkeypatch):
    # The host API timed out reading OpenAPI (SGLang Snapshot Operator Setup job).
    monkeypatch.setenv("FAIL_MATCH", "apply")
    monkeypatch.setenv("FAILURES", "1")
    monkeypatch.setenv("ERROR", OPENAPI_CLIENT_TIMEOUT)
    monkeypatch.setenv(
        "RESPONSES",
        json.dumps(
            [["--dry-run=client", "kind: Namespace\nmetadata: {name: gh-id-1}"]]
        ),
    )

    result = run_action_step(
        stubs,
        "setup-dynamo-operator",
        "Create host namespace",
        {
            "steps.resolve-names.outputs.namespace": "gh-id-1-pr-1-dt",
            "steps.resolve-names.outputs.namespace_suffix": "pr-1",
        },
    )

    assert result.returncode == 0, result.stdout + result.stderr
    commands = [call["args"] for call in kubectl_calls(stubs)]
    applies = [call for call in kubectl_calls(stubs) if "apply" in call["args"]]
    assert len(applies) == 2
    assert (
        applies[0]["payload"]
        == applies[1]["payload"]
        == "kind: Namespace\nmetadata: {name: gh-id-1}\n"
    )
    assert any("label" in args for args in commands)


def test_snapshot_agent_step_survives_tunnel_drop(stubs, monkeypatch):
    # helm lost the tunnel while reading the server version (vLLM Snapshot Agent Setup job).
    monkeypatch.setenv("ERROR", HELM_EOF_THEN_REFUSED)
    monkeypatch.setenv("FAILURES", "1")
    # Only helm fails here: no kubectl call carries this argument.
    monkeypatch.setenv("FAIL_MATCH", "--no-such-argument")
    monkeypatch.setenv(
        "RESPONSES",
        json.dumps(
            [
                ["get deployment -n", "snapshot-operator"],
                ["get daemonset -n", "snapshot-agent"],
                ['@.name=="agent"', "500m"],
                ['@.name=="pagebroker"', "1"],
                ["accessModes", "ReadWriteMany"],
                ["desiredNumberScheduled", "2"],
            ]
        ),
    )

    result = run_action_step(
        stubs,
        "setup-snapshot-agent",
        "Install snapshot-agent",
        {
            "inputs.namespace": "default",
            "inputs.release_name": "snapshot",
            "inputs.chart_version": "0.2.0",
            "inputs.storage_size": "64Gi",
            "inputs.storage_class": "azurefile-csi",
            "inputs.storage_pvc_name": "snapshot-pvc",
        },
    )

    assert result.returncode == 0, result.stdout + result.stderr
    upgrades = [
        call["args"] for call in helm_calls(stubs) if call["args"][0] == "upgrade"
    ]
    assert len(upgrades) == 2
    assert upgrades[0] == upgrades[1]
    assert len(marker_lines(result.stderr)) == 1


@pytest.mark.parametrize(
    "namespace,reset_existing,expected",
    [
        (
            "gh-id-1-checkpoint-vllm-dt",
            "true",
            ["history", "upgrade", "history", "history", "uninstall", "upgrade"],
        ),
        # Another run may own the pending revision in the shared namespace.
        ("dynamo-deploy-test", "true", ["upgrade", "upgrade"]),
        ("gh-id-1-checkpoint-vllm-dt", "false", ["upgrade", "upgrade"]),
    ],
    ids=["owner", "shared-namespace", "not-owner"],
)
def test_hostpath_mapper_cleans_pending_release_only_as_owner(
    stubs, monkeypatch, namespace, reset_existing, expected
):
    monkeypatch.setenv("LEAVE_PENDING", "pending-install")
    monkeypatch.setenv("ERROR", HELM_EOF_THEN_REFUSED)
    monkeypatch.setenv("FAILURES", "1")
    monkeypatch.setenv("FAIL_MATCH", "--no-such-argument")

    result = run_action_step(
        stubs,
        "setup-dynamo-operator",
        "Install vCluster HostPath Mapper",
        {
            "steps.resolve-names.outputs.vcluster_name": "ci-1-checkpoint-vllm",
            "steps.resolve-names.outputs.namespace": namespace,
            "inputs.reset_existing": reset_existing,
        },
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert [call["args"][0] for call in helm_calls(stubs)] == expected
    # Without cleanup the retry meets the pending revision and the step adopts it.
    adopted = "vcluster-hpm was installed concurrently; adopting it" in result.stdout
    assert adopted == ("uninstall" not in expected)


@pytest.mark.parametrize(
    "action", ["connect-vcluster", "setup-dynamo-operator", "setup-snapshot-agent"]
)
def test_actions_load_scripts_from_their_own_checkout(action):
    # cross-version-compatibility.yml checks out an older ref into the
    # workspace, so a workspace path can load an older script or none.
    steps = yaml.safe_load((ACTIONS / action / "action.yml").read_text())["runs"][
        "steps"
    ]
    users = [step for step in steps if "/scripts/" in step.get("run", "")]
    assert users
    for step in users:
        assert step["env"]["ACTION_PATH"] == "${{ github.action_path }}"
        for script in re.findall(r'"\$\{ACTION_PATH\}/([^"]+)"', step["run"]):
            assert (ACTIONS / action / script).resolve().is_file(), script
        assert "github.workspace }}/.github/scripts" not in step["run"]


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
