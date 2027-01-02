# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ast
import json
import logging
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import requests
import yaml
from kubernetes_asyncio.client import exceptions

from tests.deploy import test_n2_compatibility as suite
from tests.deploy.dgd_utils import (
    DeploymentSpec,
    DeploymentStartupError,
    ManagedDeployment,
    PodStatusDetail,
)
from tests.deploy.n2_matrix import (
    DEFAULT_RELEASE_LINE,
    RELEASE_CATALOG,
    VersionPair,
    historical_images,
    nightly_release_line,
    runtime_version,
    version_matrix,
)
from tests.deploy.n2_utils import (
    MODELS,
    compatibility_spec,
    lacks_bounded_discovery_persistence,
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.pre_merge,
    pytest.mark.gpu_0,
    pytest.mark.sglang,
    pytest.mark.core,
    pytest.mark.framework_agnostic,
]
ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("scenario", ["embedding", "chat"])
@pytest.mark.parametrize("recover", [True, False])
async def test_api_checks_rebuild_failed_port_forward(
    monkeypatch, tmp_path, unused_tcp_port_factory, scenario, recover
):
    deployment = ManagedDeployment(
        str(tmp_path), SimpleNamespace(name="test", api_version="v1beta1"), "test"
    )
    pod = MagicMock()
    initial, replacement = MagicMock(), MagicMock()
    initial.local_port = unused_tcp_port_factory()
    replacement.local_port = unused_tcp_port_factory()
    deployment.get_pods = MagicMock(return_value={"Frontend": [pod]})
    deployment.port_forward = MagicMock(side_effect=[initial, replacement])
    response = MagicMock()
    failure = requests.ReadTimeout("port-forward stalled")
    sender = MagicMock(
        side_effect=[failure, response, response] if recover else [failure, failure]
    )
    monkeypatch.setattr(suite, "send_request", sender, raising=False)
    monkeypatch.setattr(suite, "wait_for_model_availability", lambda *a, **kw: True)
    monkeypatch.setattr("tests.deploy.dgd_utils.time.sleep", lambda _: None)

    def check_api(url, model, output, *, request_sender):
        for stream in (False, True):
            assert (
                request_sender(
                    url, {"model": model}, timeout=120, method="POST", stream=stream
                )
                is response
            )

    monkeypatch.setattr(suite, f"check_{scenario}_api", check_api)
    if recover:
        await suite.test_n2_compatibility((deployment, tmp_path, "wk:1.9.0"), scenario)
        assert [call.kwargs["stream"] for call in sender.call_args_list] == [
            False,
            False,
            True,
        ]
        assert sender.call_args_list[1].args[0] == sender.call_args_list[2].args[0]
    else:
        with pytest.raises(requests.ReadTimeout, match="port-forward stalled"):
            await suite.test_n2_compatibility(
                (deployment, tmp_path, "wk:1.9.0"), scenario
            )
        assert sender.call_count == 2
    initial.stop.assert_called_once()
    assert deployment.port_forward.call_count == 2
    endpoint = "/v1/embeddings" if scenario == "embedding" else "/v1/chat/completions"
    assert sender.call_args_list[0].args[0] == (
        f"http://localhost:{initial.local_port}{endpoint}"
    )
    assert sender.call_args_list[1].args[0] == (
        f"http://localhost:{replacement.local_port}{endpoint}"
    )
    assert all(call.kwargs["method"] == "POST" for call in sender.call_args_list)


@pytest.mark.parametrize(
    "image,expected",
    [
        ("nvcr.io/nvidia/ai-dynamo/sglang-runtime:1.6.2", True),
        ("nvcr.io/nvidia/ai-dynamo/sglang-runtime:1.7.1", True),
        ("nvcr.io/nvidia/ai-dynamo/sglang-runtime:1.8.0", False),
        ("registry:5000/sglang-runtime:1.9.0-ci-abc", False),
    ],
)
def test_bounded_discovery_persistence_gate(image, expected):
    assert lacks_bounded_discovery_persistence(image) is expected


# The recovery branch does not read the scenario, and the gate test above
# covers tag parsing, so one scenario and three images cover every branch.
@pytest.mark.parametrize(
    "worker_image,listed,recovers",
    [
        ("wk:1.7.1", False, True),
        ("wk:1.7.1", True, False),
        ("wk:1.8.0", False, False),
    ],
)
async def test_unpublished_model_replaces_only_a_historical_worker(
    monkeypatch, tmp_path, worker_image, listed, recovers
):
    scenario = "embedding"
    stalled, replacement = MagicMock(), MagicMock()
    stalled.name, replacement.name = "decode-old", "decode-new"
    # The deleted pod stays listed and Ready, and the replacement is not Ready
    # on the first poll, so only a wait for a different Ready pod returns.
    stalled.ready.return_value = True
    replacement.ready.side_effect = [False, True]
    deployment = MagicMock()
    deployment._capture_discovery_state = AsyncMock()

    def get_pods(services):
        if services == ["Frontend"]:
            return {"Frontend": [MagicMock()]}
        return {
            "decode": [stalled, replacement] if stalled.delete.called else [stalled]
        }

    deployment.get_pods.side_effect = get_pods
    model = MODELS[scenario][0]
    models = MagicMock()
    models.json.return_value = {"data": [{"id": model}] if listed else []}
    list_models = MagicMock(return_value=models)
    monkeypatch.setattr(suite.requests, "get", list_models)
    monkeypatch.setattr(suite.asyncio, "sleep", AsyncMock())
    availability = MagicMock(side_effect=[False, True])
    monkeypatch.setattr(suite, "wait_for_model_availability", availability)
    check_api = MagicMock()
    monkeypatch.setattr(suite, f"check_{scenario}_api", check_api)

    run = suite.test_n2_compatibility((deployment, tmp_path, worker_image), scenario)
    if recovers:
        await run
        deployment.get_pod_manifest_logs_metrics.assert_called_once_with(
            "decode", stalled, ".before-restart"
        )
        deployment._capture_discovery_state.assert_awaited_once()
        stalled.delete.assert_called_once()
        assert replacement.ready.call_count == 2
        assert availability.call_count == 2
        check_api.assert_called_once()
    else:
        with pytest.raises(AssertionError, match=f"Model {model} did not become"):
            await run
        stalled.delete.assert_not_called()
        assert availability.call_count == 1
    # Current workers fail without querying the model list.
    assert list_models.called is (worker_image == "wk:1.7.1")


def test_matrix_uses_both_age_directions_without_candidate_controls():
    n_minus_one = {"frontend": "fe:1.4.2", "worker": "wk:1.4.2"}
    n_minus_two = {"frontend": "fe:1.3.1", "worker": "wk:1.3.1"}
    releases = {"1.4": n_minus_one, "1.3": n_minus_two}
    pairs = version_matrix(releases, "1.5", "candidate-fe", "candidate-wk")
    assert pairs == [
        VersionPair("old-frontend-1", n_minus_one["frontend"], "candidate-wk"),
        VersionPair("old-worker-1", "candidate-fe", n_minus_one["worker"]),
        VersionPair("old-frontend-2", n_minus_two["frontend"], "candidate-wk"),
        VersionPair("old-worker-2", "candidate-fe", n_minus_two["worker"]),
    ]


def test_release_catalog_covers_configured_n_minus_one_and_two():
    releases = json.loads(RELEASE_CATALOG.read_text())

    assert len(historical_images(releases, DEFAULT_RELEASE_LINE)) == 4


def test_nightly_rejects_stale_window_after_a_stable_release():
    major, minor = map(int, DEFAULT_RELEASE_LINE.split("."))
    preceding_stable = f"v{major}.{minor - 1}.12"
    prerelease = f"v{major}.{minor}.0-rc.1"
    assert nightly_release_line([preceding_stable, prerelease]) == DEFAULT_RELEASE_LINE

    with pytest.raises(ValueError, match=rf"expected {major}\.{minor + 1}, configured"):
        nightly_release_line([preceding_stable, f"v{major}.{minor}.0"])


def test_historical_images_rejects_a_pin_from_another_release_line():
    releases = {
        "1.4": {"frontend": "fe:1.4.2", "worker": "wk:1.3.1"},
        "1.3": {"frontend": "fe:1.3.1", "worker": "wk:1.3.1"},
    }

    with pytest.raises(ValueError, match=r"release 1\.4 pins worker to wk:1\.3\.1"):
        historical_images(releases, "1.5")


def test_matrix_names_missing_release_catalog_entry():
    releases = json.loads(RELEASE_CATALOG.read_text())
    major, minor = map(int, DEFAULT_RELEASE_LINE.split("."))
    missing = f"{major}.{minor - 1}"
    releases.pop(missing)

    with pytest.raises(ValueError) as exc_info:
        version_matrix(releases, DEFAULT_RELEASE_LINE, "candidate-fe", "candidate-wk")

    assert f"release line {DEFAULT_RELEASE_LINE}" in str(exc_info.value)
    assert f"missing: {missing}" in str(exc_info.value)


@pytest.mark.parametrize("scenario", ["chat", "embedding"])
@pytest.mark.parametrize("worker_version", ["1.4.2", "1.5.0", "1.5.1", "1.7.1"])
def test_example_patching_preserves_command_and_sets_component_versions(
    scenario, worker_version
):
    pair = VersionPair(
        "test",
        "registry:5000/fe:1.4.2",
        f"registry:5000/wk:{worker_version}-ci-abc",
    )
    spec = compatibility_spec(ROOT, pair, scenario, "test", "shared", "/models")
    components = spec.spec()["spec"]["components"]
    assert components[0]["runtimeVersionOverride"] == "1.4.2"
    assert components[1]["runtimeVersionOverride"] == worker_version
    worker = components[1]["podTemplate"]["spec"]["containers"][0]
    assert worker["command"] == ["python3", "-m", "dynamo.sglang"]
    if scenario == "embedding":
        assert "--embedding-worker" in worker["args"]
        assert "--use-sglang-tokenizer" in worker["args"]
    payloads = [e for e in worker["env"] if e["name"] == "DYN_HEALTH_CHECK_PAYLOAD"]
    if scenario == "embedding" and worker_version in ("1.5.0", "1.5.1"):
        assert len(payloads) == 1
        assert json.loads(payloads[0]["value"]) == {
            "model": MODELS[scenario][0],
            "input": "Test",
        }
    else:
        assert payloads == []
    frontend = components[0]["podTemplate"]["spec"]["containers"][0]
    assert all(e["name"] != "DYN_HEALTH_CHECK_PAYLOAD" for e in frontend["env"])
    assert MODELS[scenario][1] in spec["decode"].model
    assert "pvcs" not in spec.spec()["spec"]
    for component in components:
        pod = component["podTemplate"]["spec"]
        assert {
            "name": "shared",
            "persistentVolumeClaim": {"claimName": "shared"},
        } in pod["volumes"]
        main = next(c for c in pod["containers"] if c["name"] == "main")
        assert {"name": "shared", "mountPath": "/models"} in main["volumeMounts"]
        assert {"name": "HF_HOME", "value": "/models"} in main["env"]
    assert runtime_version("registry:5000/fe:1.5.0.dev20260911-ci") == "1.5.0"
    with pytest.raises(ValueError):
        compatibility_spec(ROOT, pair, scenario, "test", "", "/models")


@pytest.mark.parametrize("schema", ["v1alpha1", "v1beta1"])
def test_model_cache_mount_preserves_schema_and_is_idempotent(tmp_path, schema):
    container = {"name": "main", "env": [{"name": "KEEP", "value": "yes"}]}
    if schema == "v1beta1":
        body = {
            "components": [
                {"name": "decode", "podTemplate": {"spec": {"containers": [container]}}}
            ]
        }
    else:
        body = {"services": {"decode": {"envs": [{"name": "KEEP", "value": "yes"}]}}}
    path = tmp_path / "dgd.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "apiVersion": f"nvidia.com/{schema}",
                "kind": "DynamoGraphDeployment",
                "metadata": {"name": "test"},
                "spec": body,
            }
        )
    )
    spec = DeploymentSpec(str(path))
    spec.mount_model_cache_pvc("cache", "/cache")
    first = json.dumps(spec.spec(), sort_keys=True)
    spec.mount_model_cache_pvc("cache", "/cache")
    assert json.dumps(spec.spec(), sort_keys=True) == first
    result = spec.spec()["spec"]
    if schema == "v1beta1":
        assert "pvcs" not in result and "envs" not in result
        component = result["components"][0]
        assert "volumeMounts" not in component
        pod = component["podTemplate"]["spec"]
        assert pod["volumes"] == [
            {"name": "cache", "persistentVolumeClaim": {"claimName": "cache"}}
        ]
        assert pod["containers"][0]["volumeMounts"] == [
            {"name": "cache", "mountPath": "/cache"}
        ]
        assert pod["containers"][0]["env"] == [
            {"name": "KEEP", "value": "yes"},
            {"name": "HF_HOME", "value": "/cache"},
        ]
    else:
        assert result["pvcs"] == [{"name": "cache", "create": False}]
        assert result["envs"] == [{"name": "HF_HOME", "value": "/cache"}]
        assert result["services"]["decode"]["volumeMounts"] == [
            {"name": "cache", "mountPoint": "/cache"}
        ]
        assert result["services"]["decode"]["envs"] == [
            {"name": "KEEP", "value": "yes"}
        ]


def test_snapshot_preflight_reads_files_and_rejects_missing_blob(tmp_path):
    pair = version_matrix(
        {
            "1.4": {"frontend": "fe:1.4.2", "worker": "wk:1.4.2"},
            "1.3": {"frontend": "fe:1.3.2", "worker": "wk:1.3.2"},
        },
        "1.5",
        "fe:1.5.0",
        "wk:1.5.0",
    )[0]
    spec = compatibility_spec(ROOT, pair, "chat", "test", "cache", "/models")
    init = spec.spec()["spec"]["components"][1]["podTemplate"]["spec"][
        "initContainers"
    ][0]
    assert init["volumeMounts"] == [
        {"name": "cache", "mountPath": "/models", "readOnly": True}
    ]
    for name in ["config.json", "tokenizer.json", "model.safetensors"]:
        (tmp_path / name).write_bytes(b"test")
    command = [sys.executable, "-c", init["args"][0], str(tmp_path)]
    assert subprocess.run(command, capture_output=True).returncode == 0
    (tmp_path / "model.safetensors").unlink()
    (tmp_path / "model.safetensors").symlink_to(tmp_path / "missing-blob")
    assert subprocess.run(command, capture_output=True).returncode != 0


def test_preparation_job_downloads_the_exact_snapshots_without_a_gpu():
    job = yaml.safe_load((ROOT / "tests/deploy/n2/model-download.yaml").read_text())
    container = job["spec"]["template"]["spec"]["containers"][0]
    tree = ast.parse(container["args"][0])
    models = next(
        ast.literal_eval(n.value)
        for n in tree.body
        if isinstance(n, ast.Assign) and n.targets[0].id == "models"
    )
    assert models == dict(MODELS.values())
    assert "resources" not in container


async def test_delete_waits_for_cr_and_owned_pods(monkeypatch, tmp_path):
    deployment = ManagedDeployment(
        str(tmp_path),
        DeploymentSpec(str(ROOT / "examples/backends/sglang/deploy/agg.yaml")),
        "test",
    )
    deployment._deployment_name = "test"
    not_found = exceptions.ApiException(status=404)
    deployment._custom_api = SimpleNamespace(
        delete_namespaced_custom_object=AsyncMock(),
        get_namespaced_custom_object=AsyncMock(side_effect=[{}, not_found, not_found]),
    )
    deployment._core_api = SimpleNamespace(
        list_namespaced_pod=AsyncMock(
            side_effect=[
                SimpleNamespace(items=[1]),
                SimpleNamespace(items=[1]),
                SimpleNamespace(items=[]),
            ]
        )
    )
    monkeypatch.setattr("tests.deploy.dgd_utils.asyncio.sleep", AsyncMock())
    await deployment._delete_deployment()
    assert deployment._core_api.list_namespaced_pod.await_count == 3
    assert (
        deployment._custom_api.delete_namespaced_custom_object.call_args.kwargs[
            "body"
        ].propagation_policy
        == "Foreground"
    )


async def test_cleanup_keeps_request_failure_and_records_cleanup_failure(tmp_path):
    deployment = ManagedDeployment(str(tmp_path), SimpleNamespace(name="test"), "test")
    deployment._logger = logging.getLogger(__name__)
    failure = RuntimeError("delete failed")
    deployment._cleanup = AsyncMock(side_effect=failure)
    primary = ValueError("bad response")
    await deployment.__aexit__(ValueError, primary, None)
    assert deployment.cleanup_errors == [failure]
    with pytest.raises(RuntimeError, match="delete failed"):
        await deployment.__aexit__(None, None, None)


async def test_cleanup_creates_log_dir_when_deployment_has_no_pods(tmp_path):
    log_dir = tmp_path / "missing"
    deployment = ManagedDeployment(str(log_dir), SimpleNamespace(name="test"), "test")
    deployment._logger = logging.getLogger(__name__)
    deployment._get_service_logs = MagicMock()
    deployment._get_pod_events = AsyncMock(return_value=["test event"])
    deployment._delete_deployment = AsyncMock()

    await deployment._cleanup_preserving_error(ValueError("startup failed"))

    assert deployment.cleanup_errors == []
    assert (log_dir / "events.log").read_text() == "test event"
    deployment._delete_deployment.assert_awaited_once_with(fail_on_timeout=False)


@pytest.mark.parametrize("exit_code,fatal", [(0, False), (1, True)])
async def test_restarted_init_container_only_fails_for_nonzero_exit(
    monkeypatch, tmp_path, exit_code, fatal
):
    deployment = ManagedDeployment(
        str(tmp_path),
        SimpleNamespace(name="test", api_version="v1beta1"),
        "test",
        fail_fast_startup=True,
    )
    deployment._custom_api = SimpleNamespace(
        get_namespaced_custom_object=AsyncMock(
            return_value={
                "status": {
                    "state": "successful",
                    "conditions": [{"type": "Ready", "status": "True"}],
                }
            }
        )
    )
    monkeypatch.setattr(
        deployment,
        "_get_pod_status_details",
        AsyncMock(
            return_value=[
                PodStatusDetail(
                    "pod",
                    "init",
                    "Terminated",
                    "Completed" if exit_code == 0 else "Error",
                    exit_code=exit_code,
                    restart_count=2,
                )
            ]
        ),
    )
    if fatal:
        with pytest.raises(DeploymentStartupError):
            await deployment._wait_for_ready(timeout=1)
    else:
        assert await deployment._wait_for_ready(timeout=1)


async def test_delete_timeout_is_reported(monkeypatch, tmp_path):
    deployment = ManagedDeployment(
        str(tmp_path), SimpleNamespace(name="test", api_version="v1beta1"), "test"
    )
    deployment._deployment_name = "test"
    deployment._custom_api = SimpleNamespace(
        delete_namespaced_custom_object=AsyncMock(),
        get_namespaced_custom_object=AsyncMock(return_value={}),
    )
    deployment._core_api = SimpleNamespace(
        list_namespaced_pod=AsyncMock(return_value=SimpleNamespace(items=[1]))
    )
    times = iter([0, 121])
    monkeypatch.setattr(
        "tests.deploy.dgd_utils.time", SimpleNamespace(monotonic=lambda: next(times))
    )
    with pytest.raises(TimeoutError, match="not deleted"):
        await deployment._delete_deployment()


async def test_delete_timeout_warns_during_cleanup(monkeypatch, tmp_path, caplog):
    deployment = ManagedDeployment(
        str(tmp_path), SimpleNamespace(name="test", api_version="v1beta1"), "test"
    )
    deployment._logger = logging.getLogger(__name__)
    deployment._deployment_name = "test"
    deployment._custom_api = SimpleNamespace(
        delete_namespaced_custom_object=AsyncMock(),
        get_namespaced_custom_object=AsyncMock(return_value={}),
    )
    pod = SimpleNamespace(metadata=SimpleNamespace(name="leftover-pod"))
    deployment._core_api = SimpleNamespace(
        list_namespaced_pod=AsyncMock(return_value=SimpleNamespace(items=[pod]))
    )
    times = iter([0, 121])
    monkeypatch.setattr(
        "tests.deploy.dgd_utils.time", SimpleNamespace(monotonic=lambda: next(times))
    )

    with caplog.at_level(logging.WARNING):
        await deployment._delete_deployment(fail_on_timeout=False)

    assert "remaining Pods: ['leftover-pod']" in caplog.text


async def test_cleanup_failure_stops_session_without_replacing_body_error(
    monkeypatch, tmp_path
):
    failure = RuntimeError("cleanup failed")

    class Deployment:
        cleanup_errors = [failure]

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    options = {"--model-cache-pvc": "shared", "--model-cache-mount": "/models"}
    request = SimpleNamespace(
        config=SimpleNamespace(getoption=options.__getitem__),
        node=SimpleNamespace(name="test"),
        session=SimpleNamespace(shouldstop=False),
    )
    pair = version_matrix(
        {
            "1.4": {"frontend": "fe:1.4.2", "worker": "wk:1.4.2"},
            "1.3": {"frontend": "fe:1.3.1", "worker": "wk:1.3.1"},
        },
        "1.5",
        "fe:1.5.0",
        "wk:1.5.0",
    )
    monkeypatch.setattr(
        suite, "ManagedDeployment", lambda *args, **kwargs: Deployment()
    )
    monkeypatch.setattr(suite, "resolve_test_output_path", lambda _: str(tmp_path))
    fixture = suite.mixed_deployment.__wrapped__(request, pair, 0, "chat", "test")
    await anext(fixture)
    primary = ValueError("bad response")
    with pytest.raises(ValueError, match="bad response"):
        await fixture.athrow(primary)
    assert (
        request.session.shouldstop
        == "N-2 cleanup failed; remaining pairs are not validated"
    )
