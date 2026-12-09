# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
from pathlib import Path

import pytest
import yaml

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.gpu_0,
    pytest.mark.unit,
    pytest.mark.parallel,
    pytest.mark.timeout(30),
]

ACTIONS = Path(__file__).resolve().parents[2] / ".github/actions"


def action_steps(name):
    path = ACTIONS / name / "action.yml"
    if not path.exists():
        pytest.skip("GitHub Actions source is not available")
    return yaml.safe_load(path.read_text())["runs"]["steps"]


def run_step(script, mocks, namespace="gh-test"):
    return subprocess.run(
        ["bash", "-e", "-o", "pipefail"],
        input=mocks + "\n" + script,
        capture_output=True,
        text=True,
        env=dict(os.environ, NAMESPACE=namespace, VCLUSTER_NAME="ci-test"),
        timeout=10,
        check=False,
    )


def test_teardown_falls_back_when_vcluster_download_fails():
    (installer,) = action_steps("install-vcluster-cli")
    download = run_step(
        installer["run"].replace("${{ inputs.vcluster_version }}", "v0.33.0"),
        'command() { return 1; }; curl() { echo "$*"; return 56; }',
    )
    assert download.returncode == 56
    assert "--retry-all-errors" in download.stdout

    teardown = action_steps("teardown-dynamo-operator")
    steps = {step["name"]: step for step in teardown}
    assert steps["Install vCluster CLI"]["continue-on-error"] is True
    assert teardown[-1]["name"] == "Delete host namespace"
    assert teardown[-1]["if"].startswith("always()")

    fallback = run_step(
        steps["Delete vCluster"]["run"],
        """command() { return 1; }
helm() { return 1; }
kubectl() {
    echo "kubectl $1 $2"
    case "$1 $2" in
        "get namespace"|"wait statefulset/ci-test") return 1 ;;
        "get statefulset") echo statefulset/ci-test ;;
    esac
}
""",
    )
    assert fallback.returncode == 0
    assert "kubectl delete statefulset" in fallback.stdout


@pytest.mark.parametrize(
    ("helm_mode", "secret_status"),
    [("works", 0), ("fails", 0), ("missing", 0), ("missing", 1)],
)
def test_shared_namespace_fallback_removes_helm_release(helm_mode, secret_status):
    step = next(
        step
        for step in action_steps("teardown-dynamo-operator")
        if step["name"] == "Delete vCluster"
    )
    result = run_step(
        step["run"],
        f"HELM_MODE={helm_mode}\nSECRET_STATUS={secret_status}\n"
        """command() { [ "$2" = helm ] && [ "$HELM_MODE" != missing ]; }
timeout() {
    [ "$1 $2 $3 $4" = "--kill-after=10s 150s helm uninstall" ] || return 2
    echo "timeout $*"
    shift 2
    "$@"
}
helm() {
    [ "$HELM_MODE" != missing ] || return 127
    echo "helm $*"
    [ "$HELM_MODE" = works ]
}
kubectl() {
    case "$1 $2" in
        "get namespace") echo namespace/dynamo-deploy-test ;;
        "delete secret") echo "kubectl $*"; return "$SECRET_STATUS" ;;
        "delete statefulset") echo "kubectl $*" ;;
    esac
}
""",
        "dynamo-deploy-test",
    )
    assert result.returncode == secret_status, result.stderr
    assert "kubectl delete statefulset ci-test" in result.stdout
    assert (
        "timeout --kill-after=10s 150s helm uninstall ci-test -n dynamo-deploy-test"
        in result.stdout
    ) == (helm_mode != "missing")
    assert (
        "kubectl delete secret -n dynamo-deploy-test -l owner=helm,name=ci-test"
        in result.stdout
    ) == (helm_mode != "works")


@pytest.mark.parametrize("namespace", ["gh-test", "dynamo-deploy-test"])
def test_final_namespace_delete_preserves_shared_namespace(namespace):
    step = action_steps("teardown-dynamo-operator")[-1]
    result = run_step(
        step["run"],
        """kubectl() {
    echo "kubectl $1 $2" >&2
}
""",
        namespace,
    )
    assert result.returncode == 0
    assert ("kubectl delete namespace" in result.stderr) == (namespace == "gh-test")
