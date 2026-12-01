# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ``KubernetesRetuneKube``.

The tests run the real ``kubernetes`` API classes and replace only
the REST transport, so they check the URLs, query parameters, timeouts and
bodies the client library actually sends, and the error mapping.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, Optional

import pytest
from kubernetes import client
from kubernetes.client import ApiException

from dynamo.planner.retune.live.contracts import (
    KubeAlreadyExists,
    KubeConflict,
    KubeError,
    KubeInvalid,
    KubeNotFound,
    PodInfo,
    RetuneKube,
)
from dynamo.planner.retune.live.kube import KubernetesRetuneKube, request_timeout

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.planner,
]

NS = "test-ns"


class FakeResponse:
    def __init__(self, body: Any, status: int = 200) -> None:
        self.status = status
        self.reason = "OK"
        self.data = body if isinstance(body, (str, bytes)) else json.dumps(body)

    def getheaders(self) -> dict:
        return {"content-type": "application/json"}

    def getheader(self, name: str, default: Optional[str] = None) -> Optional[str]:
        return self.getheaders().get(name.lower(), default)


class Transport:
    """Stands in for ``RESTClientObject.request``: records and replies."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.replies: list[Any] = []

    def reply(self, value: Any) -> None:
        self.replies.append(value)

    def __call__(
        self,
        method,
        url,
        query_params=None,
        headers=None,
        post_params=None,
        body=None,
        _preload_content=True,
        _request_timeout=None,
    ):
        self.calls.append(
            {
                "method": method,
                "url": url,
                "query": dict(query_params or []),
                "body": body,
                "preload": _preload_content,
                "timeout": _request_timeout,
            }
        )
        value = self.replies.pop(0) if self.replies else {}
        if isinstance(value, Exception):
            raise value
        if isinstance(value, FakeResponse):
            return value
        return FakeResponse(value)


def api_error(status: int, message: str = "nope") -> ApiException:
    error = ApiException(status=status, reason="Error")
    error.body = json.dumps({"kind": "Status", "message": message})
    return error


@pytest.fixture
def kube():
    api_client = client.ApiClient(client.Configuration())
    transport = Transport()
    api_client.rest_client.request = transport
    retune_kube = KubernetesRetuneKube(NS, api_client=api_client)
    yield retune_kube, transport
    api_client.close()


def path(call: dict) -> str:
    return call["url"].split("://", 1)[-1].split("/", 1)[-1]


# ---------------------------------------------------------------- client


def test_request_timeout_is_a_tuple_of_whole_seconds():
    assert request_timeout(10.0) == (10, 10)
    assert request_timeout(2.5) == (3, 3)
    assert request_timeout(0.2) == (1, 1)
    assert request_timeout(0.0) == (1, 1)
    assert request_timeout(float("nan")) == (1, 1)


def test_satisfies_the_protocol(kube):
    retune_kube, _ = kube
    assert isinstance(retune_kube, KubernetesRetuneKube)
    _: RetuneKube = retune_kube
    assert retune_kube.namespace == NS
    with pytest.raises(ValueError):
        KubernetesRetuneKube("", api_client=retune_kube.api_client)


def test_get_dgd(kube):
    retune_kube, transport = kube
    dgd = {"metadata": {"name": "llm", "uid": "u1"}, "spec": {"services": {}}}
    transport.reply(dgd)
    assert retune_kube.get_dgd("llm", timeout_s=4) == dgd
    (call,) = transport.calls
    assert call["method"] == "GET"
    assert (
        path(call)
        == f"apis/nvidia.com/v1beta1/namespaces/{NS}/dynamographdeployments/llm"
    )
    assert call["timeout"] == (4, 4)

    transport.reply(api_error(404))
    with pytest.raises(KubeNotFound) as raised:
        retune_kube.get_dgd("gone")
    assert raised.value.status == 404


def test_create_request_is_strict_and_dry_run_on_request(kube):
    retune_kube, transport = kube
    body = {"metadata": {"name": "r1"}, "spec": {"model": {"name": "m"}}}
    transport.reply({**body, "metadata": {"name": "r1", "uid": "x"}})
    created = retune_kube.create_request(body, timeout_s=2.5)
    assert created["metadata"]["uid"] == "x"
    call = transport.calls[-1]
    assert call["method"] == "POST"
    assert (
        path(call)
        == f"apis/nvidia.com/v1beta2/namespaces/{NS}/dynamographdeploymentrequests"
    )
    assert call["query"]["fieldValidation"] == "Strict"
    assert call["query"]["fieldManager"] == "dynamo-planner-retune"
    assert "dryRun" not in call["query"]
    assert call["body"] == body
    assert call["timeout"] == (3, 3)

    transport.reply(body)
    retune_kube.create_request(body, dry_run=True)
    assert transport.calls[-1]["query"]["dryRun"] == "All"
    assert transport.calls[-1]["query"]["fieldValidation"] == "Strict"


@pytest.mark.parametrize(
    "status, error_type",
    [
        (409, KubeAlreadyExists),
        (422, KubeInvalid),
        (400, KubeInvalid),
        (403, KubeError),
        (500, KubeError),
    ],
)
def test_create_request_maps_api_errors(kube, status, error_type):
    retune_kube, transport = kube
    transport.reply(api_error(status, "strict decoding error: unknown field"))
    with pytest.raises(error_type) as raised:
        retune_kube.create_request({"metadata": {"name": "r1"}})
    assert raised.value.status == status
    assert f"HTTP {status}" in str(raised.value)
    assert "unknown field" in str(raised.value)
    if error_type is KubeError:
        assert type(raised.value) is KubeError


def test_network_errors_become_kube_errors(kube):
    retune_kube, transport = kube
    # Imported here: the marker-report hook collects tests without urllib3.
    from urllib3.exceptions import ReadTimeoutError

    transport.reply(ReadTimeoutError(None, "url", "timed out"))
    with pytest.raises(KubeError) as raised:
        retune_kube.get_request("r1")
    assert raised.value.status is None
    assert "ReadTimeoutError" in str(raised.value)


def test_requests_runs_and_candidates(kube):
    retune_kube, transport = kube
    transport.reply({"metadata": {"name": "r1"}})
    assert retune_kube.get_request("r1") == {"metadata": {"name": "r1"}}
    transport.reply(api_error(404))
    assert retune_kube.get_request("missing") is None

    transport.reply({"items": [{"metadata": {"name": "r1"}}]})
    assert retune_kube.list_requests("a=b,c=d") == [{"metadata": {"name": "r1"}}]
    call = transport.calls[-1]
    assert (
        path(call)
        == f"apis/nvidia.com/v1beta2/namespaces/{NS}/dynamographdeploymentrequests"
    )
    assert call["query"]["labelSelector"] == "a=b,c=d"

    transport.reply({"metadata": {"name": "r1-1"}})
    assert retune_kube.get_run("r1-1") == {"metadata": {"name": "r1-1"}}
    assert path(transport.calls[-1]).endswith("dynamographdeploymentruns/r1-1")
    transport.reply(api_error(404))
    assert retune_kube.get_run("gone") is None

    transport.reply({"items": []})
    assert retune_kube.list_candidates("nvidia.com/dgdr-run-uid=u") == []
    call = transport.calls[-1]
    assert path(call).endswith("dynamographdeploymentcandidates")
    assert call["query"]["labelSelector"] == "nvidia.com/dgdr-run-uid=u"

    transport.reply({})
    retune_kube.delete_request("r1", propagation="Foreground", timeout_s=7)
    call = transport.calls[-1]
    assert call["method"] == "DELETE"
    assert path(call).endswith("dynamographdeploymentrequests/r1")
    assert call["query"]["propagationPolicy"] == "Foreground"
    assert call["timeout"] == (7, 7)
    transport.reply(api_error(404))
    retune_kube.delete_request("gone")  # missing is not an error
    transport.reply(api_error(500))
    with pytest.raises(KubeError):
        retune_kube.delete_request("r1")


def _pod(
    name: str,
    *,
    ready: bool = True,
    deleting: bool = False,
    containers: Optional[list] = None,
    ip: Optional[str] = "10.0.0.5",
) -> dict:
    return {
        "metadata": {
            "name": name,
            "uid": f"uid-{name}",
            "labels": {"nvidia.com/dynamo-component-type": "frontend"},
            **({"deletionTimestamp": "2026-10-28T00:00:00Z"} if deleting else {}),
        },
        "spec": {
            "containers": containers
            if containers is not None
            else [
                {
                    "name": "sidecar",
                    "env": [
                        {"name": "DYN_ENABLE_FRONTEND_ADMIN_API", "value": "1"},
                        {"name": "DYN_FRONTEND_ADMIN_PORT", "value": "9999"},
                    ],
                },
                {
                    "name": "main",
                    "ports": [{"name": "http", "containerPort": 8000}],
                    "env": [
                        {"name": "DYN_ENABLE_FRONTEND_ADMIN_API", "value": "1"},
                        {"name": "DYN_FRONTEND_ADMIN_HOST", "value": "0.0.0.0"},
                        {"name": "DYN_FRONTEND_ADMIN_PORT", "value": "9100"},
                    ],
                },
            ]
        },
        "status": {
            "podIP": ip,
            "conditions": [
                {"type": "PodScheduled", "status": "True"},
                {"type": "Ready", "status": "True" if ready else "False"},
            ],
            "containerStatuses": [
                {"name": "sidecar", "restartCount": 7, **_CONTAINER_STATUS},
                {"name": "main", "restartCount": 2, **_CONTAINER_STATUS},
            ],
        },
    }


# The fields V1ContainerStatus requires besides name and restartCount.
_CONTAINER_STATUS = {"image": "img", "imageID": "", "ready": True}


def test_list_pods_builds_pod_info(kube):
    retune_kube, transport = kube
    transport.reply(
        {
            "kind": "PodList",
            "apiVersion": "v1",
            "metadata": {},
            "items": [
                _pod("a"),
                _pod("b", ready=False, deleting=True, ip=None),
                _pod("c", containers=[{"name": "main"}]),
            ],
        }
    )
    pods = retune_kube.list_pods("x=y", timeout_s=3)
    call = transport.calls[-1]
    assert path(call) == f"api/v1/namespaces/{NS}/pods"
    assert call["query"]["labelSelector"] == "x=y"
    assert call["timeout"] == (3, 3)
    assert pods[0] == PodInfo(
        name="a",
        uid="uid-a",
        ip="10.0.0.5",
        ready=True,
        terminating=False,
        labels={"nvidia.com/dynamo-component-type": "frontend"},
        restarts=2,  # the main container's
    )
    assert (pods[1].ready, pods[1].terminating, pods[1].ip) == (False, True, None)
    assert not hasattr(pods[2], "admin_port")  # no raw Pod-env interpretation


@pytest.mark.parametrize(
    ("mount", "claim", "obscuring_mounts", "expected"),
    [
        ({}, {}, [], {"/trace": "traces"}),
        ({"readOnly": True}, {}, [], {}),
        ({}, {"readOnly": True}, [], {}),
        ({"subPath": "somewhere"}, {}, [], {}),
        ({"subPathExpr": "$(POD_NAME)"}, {}, [], {}),
        ({}, {}, [{"name": "nested", "mountPath": "/trace/segments"}], {}),
        ({}, {}, [{"name": "nested", "mountPath": "/trace"}], {}),
        (
            {},
            {},
            [{"name": "nested", "mountPath": "/trace-other"}],
            {"/trace": "traces"},
        ),
    ],
    ids=[
        "writable",
        "mount-readonly",
        "claim-readonly",
        "subpath",
        "subpath-expr",
        "shadowed-child",
        "shadowed-root",
        "neighbor",
    ],
)
def test_list_pods_projects_actual_main_pvc_mounts(
    kube, mount, claim, obscuring_mounts, expected
):
    retune_kube, transport = kube
    target = _pod(
        "p",
        containers=[
            {
                "name": "sidecar",
                "volumeMounts": [{"name": "nested", "mountPath": "/trace"}],
            },
            {
                "name": "main",
                "volumeMounts": [
                    {"name": "capture", "mountPath": "/trace", **mount},
                    *obscuring_mounts,
                ],
            },
        ],
    )
    target["spec"]["volumes"] = [
        {"name": "capture", "persistentVolumeClaim": {"claimName": "traces", **claim}},
        {"name": "nested", "emptyDir": {}},
    ]
    transport.reply({"kind": "PodList", "apiVersion": "v1", "items": [target]})

    (actual,) = retune_kube.list_pods("x=y")

    assert actual.pvc_mounts == expected


def _admin_pod(*env: dict) -> dict:
    return _pod("p", containers=[{"name": "main", "env": list(env)}])


ENABLED = {"name": "DYN_ENABLE_FRONTEND_ADMIN_API", "value": "true"}


@pytest.mark.parametrize(
    "env, port",
    [
        ((ENABLED,), 8002),  # the frontend's default port
        ((ENABLED, {"name": "DYN_FRONTEND_ADMIN_PORT", "value": "9100"}), 9100),
        (({"name": "DYN_ENABLE_FRONTEND_ADMIN_API", "value": "0"},), None),
        # The pod spec holds $(VAR) unexpanded: the port is unknown.
        ((ENABLED, {"name": "DYN_FRONTEND_ADMIN_PORT", "value": "$(PORT)"}), None),
    ],
)
def test_list_pods_does_not_interpret_admin_environment(kube, env, port):
    retune_kube, transport = kube
    transport.reply(
        {
            "kind": "PodList",
            "apiVersion": "v1",
            "metadata": {},
            "items": [_admin_pod(*env)],
        }
    )
    assert not hasattr(retune_kube.list_pods("x=y").pop(), "admin_port")


def test_leases_round_trip_raw_json(kube):
    retune_kube, transport = kube
    lease = {
        "apiVersion": "coordination.k8s.io/v1",
        "kind": "Lease",
        "metadata": {"name": "llm-planner-retune", "resourceVersion": "5"},
        "spec": {
            "holderIdentity": "pod/abc",
            "leaseDurationSeconds": 60,
            "renewTime": "2026-10-28T12:00:00.000000Z",
        },
    }
    transport.reply(FakeResponse(json.dumps(lease).encode()))
    # MicroTime strings come back verbatim, not re-serialized datetimes.
    assert retune_kube.get_lease("llm-planner-retune") == lease
    call = transport.calls[-1]
    assert call["preload"] is False
    assert (
        path(call)
        == f"apis/coordination.k8s.io/v1/namespaces/{NS}/leases/llm-planner-retune"
    )
    transport.reply(api_error(404))
    assert retune_kube.get_lease("gone") is None

    body = {"metadata": {"name": "l2"}, "spec": {"holderIdentity": "me"}}
    transport.reply({**body, "metadata": {"name": "l2", "resourceVersion": "1"}})
    created = retune_kube.create_lease(body)
    assert created["metadata"]["resourceVersion"] == "1"
    call = transport.calls[-1]
    assert call["method"] == "POST"
    assert call["body"]["apiVersion"] == "coordination.k8s.io/v1"
    assert call["body"]["kind"] == "Lease"
    assert "apiVersion" not in body  # the caller's dict is not mutated
    transport.reply(api_error(409))
    with pytest.raises(KubeAlreadyExists):
        retune_kube.create_lease(body)

    transport.reply(lease)
    retune_kube.replace_lease("llm-planner-retune", lease, timeout_s=2)
    call = transport.calls[-1]
    assert call["method"] == "PUT"
    assert call["body"]["metadata"]["resourceVersion"] == "5"
    assert call["timeout"] == (2, 2)
    transport.reply(api_error(409, "the object has been modified"))
    with pytest.raises(KubeConflict) as raised:
        retune_kube.replace_lease("llm-planner-retune", lease)
    assert raised.value.status == 409
    transport.reply(api_error(404))
    with pytest.raises(KubeNotFound):
        retune_kube.replace_lease("gone", lease)

    transport.reply({"kind": "Status", "status": "Success"})
    retune_kube.delete_lease("l2")
    assert transport.calls[-1]["method"] == "DELETE"
    assert transport.calls[-1]["body"] is None
    transport.reply(api_error(404))
    retune_kube.delete_lease("l2")
    # Conditional on a resourceVersion: a changed Lease is a conflict.
    transport.reply(api_error(409, "Precondition failed: ResourceVersion"))
    with pytest.raises(KubeConflict):
        retune_kube.delete_lease("l2", resource_version="5")
    assert transport.calls[-1]["body"]["preconditions"] == {"resourceVersion": "5"}


def test_from_kube_api_shares_the_connector_client():
    api_client = client.ApiClient(client.Configuration())
    kube_api = SimpleNamespace(
        current_namespace="ns2",
        custom_api=client.CustomObjectsApi(api_client),
    )
    retune_kube = KubernetesRetuneKube.from_kube_api(kube_api)
    assert retune_kube.namespace == "ns2"
    assert retune_kube.api_client is api_client
    api_client.close()
