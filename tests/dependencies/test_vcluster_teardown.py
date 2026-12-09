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
    ("namespace", "helm_mode", "secret_status", "expect_secret_delete", "status"),
    [
        ("dynamo-deploy-test", "works", 0, False, 0),
        ("dynamo-deploy-test", "fails", 0, False, 1),
        ("dynamo-deploy-test", "times-out", 0, False, 1),
        ("dynamo-deploy-test", "missing", 0, True, 0),
        ("dynamo-deploy-test", "missing", 1, True, 1),
        ("gh-test", "fails", 0, True, 0),
    ],
)
def test_fallback_helm_release_cleanup(
    namespace, helm_mode, secret_status, expect_secret_delete, status
):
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
    [ "$HELM_MODE" != times-out ] || return 124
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
        "get namespace") echo "namespace/$NAMESPACE" ;;
        "delete secret") echo "kubectl $*"; return "$SECRET_STATUS" ;;
        "delete statefulset") echo "kubectl $*" ;;
    esac
}
""",
        namespace,
    )
    assert result.returncode == status, result.stderr
    assert "kubectl delete statefulset ci-test" in result.stdout
    assert (
        f"timeout --kill-after=10s 150s helm uninstall ci-test -n {namespace}"
        in result.stdout
    ) == (helm_mode != "missing")
    assert (
        f"kubectl delete secret -n {namespace} -l owner=helm,name=ci-test"
        in result.stdout
    ) == expect_secret_delete


def test_efa_setup_resets_existing_vcluster():
    path = ACTIONS.parent / "workflows/nightly-ci.yml"
    if not path.exists():
        pytest.skip("GitHub Actions source is not available")
    steps = yaml.safe_load(path.read_text())["jobs"]["efa-deploy-operator"]["steps"]
    setup = next(step for step in steps if step.get("id") == "setup")
    assert setup["with"]["reset_existing"] == "true"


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
