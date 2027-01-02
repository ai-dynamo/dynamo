# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Kubernetes HTTP-boundary tests of fenced scale and conservative release."""

import asyncio
import copy
import threading
from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest
from kubernetes import client
from urllib3.exceptions import HTTPError

from dynamo.global_planner.allocation_policy import AllocationPolicy
from dynamo.global_planner.managed_capacity import ManagedCapacityError
from dynamo.global_planner.managed_kubernetes import ManagedKubernetesCapacity
from dynamo.planner.connectors.clients.kubernetes_api import (
    DGD_PLURAL,
    DGDSA_PLURAL,
    DYNAMO_COMPONENT_LABEL,
    DYNAMO_DGD_NAME_LABEL,
    PLANNER_WRITER_FENCE_ANNOTATION,
    KubernetesAPI,
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.planner,
]


def _pod(graph: str, index: int, resource: str) -> client.V1Pod:
    return client.V1Pod(
        metadata=client.V1ObjectMeta(
            name=f"{graph}-worker-generation-rs-{index}",
            namespace="prod",
            uid=f"{graph}-pod-{index}",
            labels={
                DYNAMO_DGD_NAME_LABEL: graph,
                DYNAMO_COMPONENT_LABEL: "Worker",
                "nvidia.com/dynamo-worker-hash": "generation",
            },
            owner_references=[
                client.V1OwnerReference(
                    api_version="apps/v1",
                    kind="ReplicaSet",
                    name=f"{graph}-worker-generation-rs",
                    uid=f"{graph}-rs",
                    controller=True,
                )
            ],
        ),
        spec=client.V1PodSpec(
            containers=[
                client.V1Container(
                    name="main",
                    resources=client.V1ResourceRequirements(
                        requests={resource: "4"}, limits={resource: "4"}
                    ),
                )
            ]
        ),
        status=client.V1PodStatus(
            phase="Running",
            conditions=[client.V1PodCondition(type="Ready", status="True")],
        ),
    )


class FakeKubernetes(KubernetesAPI):
    """Fake only generated HTTP methods; retain production identity helpers."""

    def __init__(self, resource: str) -> None:
        self.deployments: dict[str, dict] = {}
        self.adapters: dict[str, dict] = {}
        self.pods: dict[str, list[client.V1Pod]] = {}
        self.calls: list[tuple[str, dict, int]] = []
        self.truncated = False
        self.before_scale = None
        for graph in ("interactive", "batch"):
            self.deployments[graph] = {
                "metadata": {
                    "name": graph,
                    "namespace": "prod",
                    "uid": f"{graph}-uid",
                    "generation": 1,
                    "annotations": {
                        "nvidia.com/workload-provider": "component",
                        "nvidia.com/current-worker-hash": "generation",
                    },
                },
                "spec": {
                    "components": [
                        {
                            "name": "Worker",
                            "type": "decode",
                            "replicas": 2,
                            "scalingAdapter": {},
                            "podTemplate": {
                                "spec": {
                                    "containers": [
                                        {
                                            "name": "main",
                                            "resources": {
                                                "requests": {resource: "4"},
                                                "limits": {resource: "4"},
                                            },
                                        }
                                    ]
                                }
                            },
                        }
                    ]
                },
                "status": {
                    "state": "successful",
                    "observedGeneration": 1,
                    "conditions": [
                        {"type": "Ready", "status": "True", "observedGeneration": 1}
                    ],
                    "components": {
                        "Worker": {
                            "componentKind": "Deployment",
                            "componentNames": [f"{graph}-worker-generation"],
                            "gpusPerReplica": 4,
                            "gpusPerEngine": 4,
                            "replicas": 2,
                            "updatedReplicas": 2,
                            "readyReplicas": 2,
                        }
                    },
                },
            }
            self.adapters[f"{graph}-worker"] = {
                "metadata": {
                    "name": f"{graph}-worker",
                    "namespace": "prod",
                    "uid": f"{graph}-adapter",
                    "resourceVersion": "1",
                    "ownerReferences": [
                        {
                            "apiVersion": "nvidia.com/v1beta1",
                            "kind": "DynamoGraphDeployment",
                            "name": graph,
                            "uid": f"{graph}-uid",
                            "controller": True,
                        }
                    ],
                },
                "spec": {
                    "dgdRef": {"name": graph, "componentName": "Worker"},
                    "replicas": 2,
                },
            }
            self.pods[graph] = [_pod(graph, i, resource) for i in range(2)]
        self.custom_api = MagicMock()
        self.custom_api.get_namespaced_custom_object.side_effect = self._get
        self.custom_api.patch_namespaced_custom_object.side_effect = self._claim
        self.custom_api.patch_namespaced_custom_object_scale.side_effect = self._scale
        self.core_api = MagicMock()
        self.core_api.list_namespaced_pod.side_effect = self._list

    def _record(self, operation: str, kwargs: dict) -> None:
        assert kwargs["namespace"] == "prod"
        assert kwargs["_request_timeout"] == (3, 10)
        self.calls.append((operation, copy.deepcopy(kwargs), threading.get_ident()))

    def _get(self, **kwargs) -> dict:
        self._record("get", kwargs)
        objects = self.deployments if kwargs["plural"] == DGD_PLURAL else self.adapters
        return copy.deepcopy(objects[kwargs["name"]])

    def _cas(self, kwargs: dict) -> dict:
        assert kwargs["plural"] == DGDSA_PLURAL
        adapter = self.adapters[kwargs["name"]]
        metadata = kwargs["body"]["metadata"]
        if (
            metadata["resourceVersion"] != adapter["metadata"]["resourceVersion"]
            or metadata["uid"] != adapter["metadata"]["uid"]
        ):
            raise client.ApiException(status=409, reason="CAS conflict")
        adapter["metadata"]["resourceVersion"] = str(
            int(adapter["metadata"]["resourceVersion"]) + 1
        )
        return adapter

    def _claim(self, **kwargs) -> dict:
        self._record("claim", kwargs)
        adapter = self._cas(kwargs)
        adapter["metadata"].setdefault("annotations", {}).update(
            kwargs["body"]["metadata"]["annotations"]
        )
        return copy.deepcopy(adapter)

    def _scale(self, **kwargs) -> dict:
        self._record("scale", kwargs)
        if self.before_scale:
            self.before_scale()
        adapter = self._cas(kwargs)
        adapter["spec"]["replicas"] = kwargs["body"]["spec"]["replicas"]
        return copy.deepcopy(adapter)

    def _list(self, **kwargs) -> client.V1PodList:
        self._record("list", kwargs)
        assert kwargs["limit"] == 1000
        graph = kwargs["label_selector"].split("=", 1)[1]
        return client.V1PodList(
            metadata=client.V1ListMeta(_continue="next" if self.truncated else None),
            items=copy.deepcopy(self.pods[graph]),
        )

    def reconcile(self, graph: str, replicas: int, *, ready: bool = True) -> None:
        deployment = self.deployments[graph]
        deployment["spec"]["components"][0]["replicas"] = replicas
        deployment["metadata"]["generation"] += 1
        deployment["status"]["observedGeneration"] = deployment["metadata"][
            "generation"
        ]
        deployment["status"]["conditions"][0]["observedGeneration"] = deployment[
            "metadata"
        ]["generation"]
        for field in ("replicas", "updatedReplicas", "readyReplicas"):
            deployment["status"]["components"]["Worker"][field] = (
                replicas if ready else 0
            )


def _backend(resource, **settings):
    policy = AllocationPolicy.model_validate(
        {
            "min_total_gpus": 4,
            "max_total_gpus": 16,
            "pools": [
                {
                    "pool_id": name,
                    "participant_id": f"prod/{name}",
                    "component_name": "Worker",
                    "role": "decode",
                    "gpu_per_replica": 4,
                    "min_gpus": 4,
                    "max_gpus": 16,
                    "priority": priority,
                }
                for name, priority in (("interactive", 100), ("batch", 10))
            ],
        }
    )
    api = FakeKubernetes(resource)
    return (
        ManagedKubernetesCapacity(
            policy, "prod", kube_api=api, accelerator_resource=resource, **settings
        ),
        api,
    )


@pytest.fixture
def backend():
    return _backend("nvidia.com/gpu")


@pytest.fixture
def ascend_backend():
    return _backend("huawei.com/Ascend910")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "resource",
    [
        "nvidia.com/gpu",
        "huawei.com/Ascend310",
        "huawei.com/Ascend310P",
        "huawei.com/Ascend910",
        "huawei.com/Ascend910A5",
        "huawei.com/Ascend910B4-1",
        "huawei.com/Ascend950DT",
        "huawei.com/Ascend960",
        "huawei.com/ascend-310",
        "huawei.com/ascend-1980",
    ],
)
async def test_release_is_not_inferred_from_a_lower_target_or_ready_count(resource):
    capacity, api = _backend(resource)
    await capacity.acquire("writer")
    initial = await capacity.observe()
    assert {key: value.observed_replicas * 4 for key, value in initial.items()} == {
        "interactive": 8,
        "batch": 8,
    }
    await capacity.scale(
        "batch", 1, expected_identity=initial["batch"].identity, expected_target=2
    )
    snapshot = (await capacity.observe())["batch"]
    assert snapshot.target_replicas == 1
    assert snapshot.observed_replicas == 2
    assert not snapshot.settled

    api.reconcile("batch", 1)
    draining = api.pods["batch"][1]
    draining.metadata.deletion_timestamp = datetime.now(timezone.utc)
    draining.status.conditions[0].status = "False"
    snapshot = (await capacity.observe())["batch"]
    assert (
        snapshot.observed_replicas,
        snapshot.ready_replicas,
        snapshot.terminating_replicas,
    ) == (2, 1, 1)
    assert not snapshot.settled
    with pytest.raises(ManagedCapacityError, match="unsettled"):
        await capacity.scale(
            "interactive",
            3,
            expected_identity=initial["interactive"].identity,
            expected_target=2,
        )
    assert api.custom_api.patch_namespaced_custom_object_scale.call_count == 1

    api.pods["batch"].pop()
    snapshot = (await capacity.observe())["batch"]
    assert snapshot.settled
    await capacity.scale(
        "interactive",
        3,
        expected_identity=initial["interactive"].identity,
        expected_target=2,
    )
    api.reconcile("interactive", 3)
    api.pods["interactive"].append(_pod("interactive", 2, resource))
    final = await capacity.observe()
    assert all(item.settled for item in final.values())
    assert {key: value.observed_replicas * 4 for key, value in final.items()} == {
        "interactive": 12,
        "batch": 4,
    }
    assert all(thread_id != threading.get_ident() for _, _, thread_id in api.calls)


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["Pending", "Unknown", "Failed", "Succeeded", None])
async def test_present_nonready_pods_remain_charged(backend, phase):
    capacity, api = backend
    await capacity.acquire("writer")
    api.pods["batch"][1].status.phase = phase
    snapshot = (await capacity.observe())["batch"]
    assert snapshot.observed_replicas == 2
    assert snapshot.ready_replicas == 1
    assert not snapshot.settled


@pytest.mark.asyncio
async def test_old_generation_pods_are_included_and_block_settlement(backend):
    capacity, api = backend
    await capacity.acquire("writer")
    api.pods["batch"][1].metadata.labels["nvidia.com/dynamo-worker-hash"] = "previous"
    snapshot = (await capacity.observe())["batch"]
    assert snapshot.observed_replicas == 2
    assert snapshot.ready_replicas == 1
    assert not snapshot.settled


@pytest.mark.asyncio
async def test_expected_scaling_generation_lag_waits_without_losing_identity(backend):
    capacity, api = backend
    await capacity.acquire("writer")
    before = (await capacity.observe())["batch"]
    api.deployments["batch"]["metadata"]["generation"] += 1
    after = (await capacity.observe())["batch"]
    assert after.identity == before.identity
    assert not after.settled
    api.deployments["batch"]["status"]["observedGeneration"] += 1
    api.deployments["batch"]["status"]["conditions"][0]["observedGeneration"] += 1
    assert (await capacity.observe())["batch"].settled


@pytest.mark.asyncio
async def test_component_status_must_catch_up_even_when_pod_count_matches(backend):
    capacity, api = backend
    await capacity.acquire("writer")
    api.deployments["batch"]["status"]["components"]["Worker"]["updatedReplicas"] = 1
    assert not (await capacity.observe())["batch"].settled


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change", ["condition_generation", "condition_false", "condition_missing", "state"]
)
async def test_projected_readiness_must_prove_backing_controller_convergence(
    backend, change
):
    capacity, api = backend
    await capacity.acquire("writer")
    status = api.deployments["batch"]["status"]
    if change == "condition_generation":
        status["conditions"][0]["observedGeneration"] = 0
    elif change == "condition_false":
        status["conditions"][0]["status"] = "False"
    elif change == "condition_missing":
        status["conditions"] = []
    else:
        status["state"] = "pending"
    assert not (await capacity.observe())["batch"].settled


@pytest.mark.asyncio
async def test_stale_target_and_identity_cannot_write(backend):
    capacity, api = backend
    await capacity.acquire("writer")
    initial = (await capacity.observe())["batch"]
    for identity, target in (("old", 2), (initial.identity, 3)):
        with pytest.raises(ManagedCapacityError, match="identity or replica target"):
            await capacity.scale(
                "batch", 1, expected_identity=identity, expected_target=target
            )
    api.custom_api.patch_namespaced_custom_object_scale.assert_not_called()


@pytest.mark.asyncio
async def test_new_writer_fences_a_late_old_scale_patch(backend):
    capacity, api = backend
    await capacity.acquire("old")
    initial = (await capacity.observe())["batch"]

    def replace_writer():
        adapter = api.adapters["batch-worker"]
        adapter["metadata"]["resourceVersion"] = str(
            int(adapter["metadata"]["resourceVersion"]) + 1
        )
        adapter["metadata"]["annotations"][PLANNER_WRITER_FENCE_ANNOTATION] = "new"

    api.before_scale = replace_writer
    with pytest.raises(ManagedCapacityError, match="409"):
        await capacity.scale(
            "batch", 1, expected_identity=initial.identity, expected_target=2
        )
    assert api.adapters["batch-worker"]["spec"]["replicas"] == 2
    with pytest.raises(ManagedCapacityError, match="writer fence"):
        await capacity.observe()


@pytest.mark.asyncio
async def test_acquisition_cas_conflict_does_not_allow_observation_or_scaling(backend):
    capacity, api = backend
    api.custom_api.patch_namespaced_custom_object.side_effect = client.ApiException(
        status=409
    )
    with pytest.raises(ManagedCapacityError):
        await capacity.acquire("writer")
    with pytest.raises(ManagedCapacityError, match="not been acquired"):
        await capacity.observe()
    api.custom_api.patch_namespaced_custom_object_scale.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change", ["dgd_uid", "adapter_uid", "template", "backing", "worker_hash", "fence"]
)
async def test_changed_enrollment_fails_closed(backend, change):
    capacity, api = backend
    await capacity.acquire("writer")
    graph = api.deployments["batch"]
    adapter = api.adapters["batch-worker"]
    if change == "dgd_uid":
        graph["metadata"]["uid"] = "replacement"
        adapter["metadata"]["ownerReferences"][0]["uid"] = "replacement"
    elif change == "adapter_uid":
        adapter["metadata"]["uid"] = "replacement"
    elif change == "template":
        graph["spec"]["components"][0]["podTemplate"]["spec"]["containers"][0][
            "image"
        ] = "different"
    elif change == "backing":
        graph["status"]["components"]["Worker"]["componentNames"] = ["different"]
    elif change == "worker_hash":
        graph["metadata"]["annotations"]["nvidia.com/current-worker-hash"] = "different"
    else:
        adapter["metadata"]["annotations"][
            PLANNER_WRITER_FENCE_ANNOTATION
        ] = "different"
    with pytest.raises(ManagedCapacityError):
        await capacity.observe()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        "role",
        "cost",
        "projected_cost",
        "multinode",
        "grove",
        "lws",
        "dra",
        "gpu_init",
        "rollout",
        "restart",
        "extra_worker",
        "missing_adapter",
        "initial_generation",
        "missing_hash",
    ],
)
async def test_unsupported_deployments_are_rejected_before_claiming(backend, change):
    capacity, api = backend
    graph = api.deployments["batch"]
    component = graph["spec"]["components"][0]
    pod_spec = component["podTemplate"]["spec"]
    if change == "role":
        component["type"] = "prefill"
    elif change == "cost":
        pod_spec["containers"][0]["resources"]["requests"]["nvidia.com/gpu"] = "8"
    elif change == "projected_cost":
        graph["status"]["components"]["Worker"]["gpusPerReplica"] = 8
    elif change == "multinode":
        component["multinode"] = {"nodeCount": 2}
    elif change == "grove":
        graph["metadata"]["annotations"]["nvidia.com/workload-provider"] = "grove"
    elif change == "lws":
        graph["status"]["components"]["Worker"]["componentKind"] = "LeaderWorkerSet"
    elif change == "dra":
        pod_spec["resourceClaims"] = [{"name": "gpu"}]
    elif change == "gpu_init":
        pod_spec["initContainers"] = [pod_spec["containers"][0]]
    elif change == "rollout":
        graph["status"]["rollingUpdate"] = {"phase": "InProgress"}
    elif change == "restart":
        graph["status"]["restart"] = {"phase": "Restarting"}
    elif change == "extra_worker":
        other = copy.deepcopy(component)
        other["name"] = "Other"
        graph["spec"]["components"].append(other)
    elif change == "missing_adapter":
        del component["scalingAdapter"]
    elif change == "initial_generation":
        graph["metadata"]["generation"] = 2
    else:
        graph["metadata"]["annotations"].pop("nvidia.com/current-worker-hash")
    with pytest.raises(ManagedCapacityError):
        await capacity.acquire("writer")
    api.custom_api.patch_namespaced_custom_object.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    ["uid", "component", "cost", "owner", "namespace", "duplicate", "missing_metadata"],
)
async def test_unknown_or_ambiguous_pods_are_not_ignored(backend, change):
    capacity, api = backend
    await capacity.acquire("writer")
    pod = api.pods["batch"][0]
    if change == "uid":
        pod.metadata.uid = None
    elif change == "component":
        pod.metadata.labels[DYNAMO_COMPONENT_LABEL] = "Unknown"
    elif change == "cost":
        pod.spec.containers[0].resources.requests["nvidia.com/gpu"] = "8"
    elif change == "owner":
        pod.metadata.owner_references = []
    elif change == "namespace":
        pod.metadata.namespace = "other"
    elif change == "missing_metadata":
        pod.metadata = None
    else:
        api.pods["batch"].append(copy.deepcopy(pod))
    with pytest.raises(ManagedCapacityError):
        await capacity.observe()


@pytest.mark.asyncio
async def test_read_errors_and_truncated_lists_never_report_release(backend):
    capacity, api = backend
    await capacity.acquire("writer")
    api.truncated = True
    with pytest.raises(ManagedCapacityError, match="truncated"):
        await capacity.observe()
    api.truncated = False
    api.core_api.list_namespaced_pod.side_effect = client.ApiException(status=503)
    with pytest.raises(ManagedCapacityError):
        await capacity.observe()
    api.custom_api.patch_namespaced_custom_object_scale.assert_not_called()


@pytest.mark.asyncio
async def test_slow_reads_do_not_block_the_event_loop(backend):
    capacity, api = backend
    await capacity.acquire("writer")
    entered = threading.Event()
    release = threading.Event()

    def blocking_list(**kwargs):
        entered.set()
        assert release.wait(timeout=5)
        return api._list(**kwargs)

    api.core_api.list_namespaced_pod.side_effect = blocking_list
    task = asyncio.create_task(capacity.observe())
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        assert not task.done()
        await asyncio.wait_for(asyncio.sleep(0), timeout=1)
    finally:
        release.set()
        await task


@pytest.mark.asyncio
async def test_cancelled_http_call_keeps_lock_until_the_worker_finishes(backend):
    capacity, api = backend
    await capacity.acquire("writer")
    entered = threading.Event()
    release = threading.Event()

    def blocking_list(**kwargs):
        entered.set()
        assert release.wait(timeout=5)
        return api._list(**kwargs)

    api.core_api.list_namespaced_pod.side_effect = blocking_list
    task = asyncio.create_task(capacity.observe())
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        task.cancel()
        await asyncio.sleep(0)
        assert capacity._lock.locked()
        assert not task.done()
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert not capacity._lock.locked()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        OSError("network unavailable"),
        HTTPError("transport unavailable"),
        KeyError("metadata"),
        ValueError("malformed response"),
    ],
)
async def test_transport_and_malformed_response_failures_use_capacity_error(
    backend, failure
):
    capacity, api = backend
    await capacity.acquire("writer")
    api.custom_api.get_namespaced_custom_object.side_effect = failure
    with pytest.raises(ManagedCapacityError) as caught:
        await capacity.observe()
    assert caught.value.__cause__ is failure


def test_policy_requires_exact_same_namespace_identities(backend):
    capacity, _ = backend
    with pytest.raises(ValueError, match="one namespace"):
        ManagedKubernetesCapacity(capacity._policy, "other")


def test_zero_floor_requires_stronger_backing_observation_than_existing_rbac(backend):
    capacity, _ = backend
    document = capacity._policy.model_dump()
    document["pools"][0]["min_gpus"] = 0
    with pytest.raises(ValueError, match="minimum of one replica"):
        ManagedKubernetesCapacity(AllocationPolicy.model_validate(document), "prod")


@pytest.mark.asyncio
@pytest.mark.parametrize("changed", [False, True])
async def test_growth_rechecks_fresh_settlement_and_headroom(backend, changed):
    capacity, api = backend
    await capacity.acquire("writer")
    if changed:
        api.adapters["batch-worker"]["spec"]["replicas"] = 1
        api.reconcile("batch", 1)
        api.pods["batch"].pop()
    initial = (await capacity.observe())["interactive"]
    if changed:
        # Readiness can change after the controller's last full observation.
        api.pods["batch"][0].status.conditions[0].status = "False"
    with pytest.raises(ManagedCapacityError, match="unsettled|fresh capacity"):
        await capacity.scale(
            "interactive", 3, expected_identity=initial.identity, expected_target=2
        )
    api.custom_api.patch_namespaced_custom_object_scale.assert_not_called()


@pytest.mark.asyncio
async def test_managed_ascend_allows_limits_only_and_rdma(ascend_backend):
    capacity, api = ascend_backend
    spec = api.deployments["batch"]["spec"]["components"][0]["podTemplate"]["spec"]
    resources = spec["containers"][0]["resources"]
    del resources["requests"]
    resources["limits"]["rdma.example.com/hca"] = "1"
    for pod in api.pods["batch"]:
        pod.spec.containers[0].resources.limits["rdma.example.com/hca"] = "1"
    await capacity.acquire("writer")
    assert (await capacity.observe())["batch"].settled


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "resource",
    [
        "gpu.intel.com/xe",
        "amd.com/gpu",
        "amd.com/cpx_nps4",
        "amd.com/gpu-mi210",
        "nvidia.com/gpu.shared",
        "huawei.com/Ascend310P",
        "huawei.com/ascend-1980",
        "huawei.com/Ascend910-4c",
        "huawei.com/npu",
        "huawei.com/npu-core",
    ],
)
@pytest.mark.parametrize("init", [False, True], ids=["app", "init"])
async def test_injected_device_blocks_ascend_scale(ascend_backend, resource, init):
    capacity, api = ascend_backend
    await capacity.acquire("writer")
    batch = (await capacity.observe())["batch"]
    spec = api.pods["batch"][0].spec
    extra = client.V1Container(
        name="extra", resources=client.V1ResourceRequirements(limits={resource: "1"})
    )
    if init:
        spec.init_containers = [extra]
    else:
        spec.containers.append(extra)
    with pytest.raises(ManagedCapacityError, match="unexpected accelerator"):
        await capacity.scale(
            "batch", 1, expected_identity=batch.identity, expected_target=2
        )
    api.custom_api.patch_namespaced_custom_object_scale.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("location", ["graph", "template", "pod"])
@pytest.mark.parametrize(
    "field, marker",
    [
        ("labels", {"huawei.com/scheduler.softShareDev.policy": "fixed-share"}),
        ("annotations", {"huawei.com/scheduler.softShareDev.hbmQuota": "16384"}),
        ("annotations", {"huawei.com/schedule_policy": "chip1-softShareDev"}),
        ("annotations", {"huawei.com/vnpu-mode": "hami-core"}),
        ("annotations", {"huawei.com/vnpu-mode": "enpu"}),
        ("annotations", {"huawei.com/enpu-policy": "elastic"}),
    ],
)
async def test_ascend_soft_sharing_blocks_whole_device_budget(
    ascend_backend, location, field, marker
):
    capacity, api = ascend_backend
    spec = api.deployments["batch"]["spec"]
    if location == "graph":
        spec[field] = marker
    elif location == "template":
        spec["components"][0]["podTemplate"]["metadata"] = {field: marker}
    else:
        metadata = api.pods["batch"][0].metadata
        setattr(metadata, field, {**(getattr(metadata, field) or {}), **marker})
    with pytest.raises(ManagedCapacityError, match="shared Ascend"):
        await capacity.acquire("writer")
    api.custom_api.patch_namespaced_custom_object.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("resource", ["huawei.com/Ascend910", "nvidia.com/gpu"])
async def test_equivalent_device_quantities(resource):
    capacity, api = _backend(resource)
    spec = api.deployments["batch"]["spec"]["components"][0]["podTemplate"]["spec"]
    resources = spec["containers"][0]["resources"]
    resources["requests"][resource] = "4000m"
    resources["limits"][resource] = "4.0"
    api.pods["batch"][0].spec.containers[0].resources.limits[resource] = "4e0"
    await capacity.acquire("writer")
    assert (await capacity.observe())["batch"].settled


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [True, "-4", "NaN", "Inf", "4.1", "1e999999"])
async def test_invalid_device_quantity(ascend_backend, value):
    capacity, api = ascend_backend
    spec = api.deployments["batch"]["spec"]["components"][0]["podTemplate"]["spec"]
    spec["containers"][0]["resources"] = {"limits": {"huawei.com/Ascend910": value}}
    with pytest.raises(ManagedCapacityError, match="whole numbers"):
        await capacity.acquire("writer")
    api.custom_api.patch_namespaced_custom_object.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    ["none", "partial", "mismatch", "missing", "other", "sidecar", "shared", "core"],
)
async def test_hami_admission_and_live_recheck(change):
    key = "huawei.com/Ascend910B4-1"
    memory = f"{key}-memory"
    capacity, api = _backend(key, hami_memory_per_device=65536)
    # HAMi admission writes one per-device value even for four NPUs.
    for pods in api.pods.values():
        for pod in pods:
            resources = pod.spec.containers[0].resources
            resources.requests[memory] = resources.limits[memory] = "65536"
    await capacity.acquire("writer")
    batch = (await capacity.observe())["batch"]
    assert batch.settled
    pod = api.pods["batch"][0]
    resources = pod.spec.containers[0].resources
    if change == "partial":
        resources.requests[memory] = resources.limits[memory] = "16384"
    elif change == "mismatch":
        resources.requests[memory] = "32768"
    elif change == "missing":
        del resources.requests[memory]
        del resources.limits[memory]
    elif change == "other":
        resources.limits["huawei.com/Ascend310P-memory"] = "65536"
    elif change == "sidecar":
        pod.spec.containers.append(
            client.V1Container(
                name="extra",
                resources=client.V1ResourceRequirements(
                    requests={memory: "65536"}, limits={memory: "65536"}
                ),
            )
        )
    elif change == "shared":
        pod.metadata.annotations = {"huawei.com/vnpu-mode": "ubs-virt"}
    elif change == "core":
        resources.limits[f"{key}-core"] = "50"
    scale = capacity.scale(
        "batch", 1, expected_identity=batch.identity, expected_target=2
    )
    if change == "none":
        await scale
        api.custom_api.patch_namespaced_custom_object_scale.assert_called_once()
    else:
        with pytest.raises(ManagedCapacityError):
            await scale
        api.custom_api.patch_namespaced_custom_object_scale.assert_not_called()


@pytest.mark.asyncio
async def test_hami_memory_exception_only_applies_to_live_pods():
    key = "huawei.com/Ascend910B4-1"
    capacity, api = _backend(key, hami_memory_per_device=65536)
    spec = api.deployments["interactive"]["spec"]["components"][0]["podTemplate"][
        "spec"
    ]
    resources = spec["containers"][0]["resources"]
    resources["requests"][f"{key}-memory"] = resources["limits"][
        f"{key}-memory"
    ] = "65536"
    with pytest.raises(ManagedCapacityError, match="unexpected accelerator"):
        await capacity.acquire("writer")
    api.custom_api.patch_namespaced_custom_object.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("suffix", ["memory", "core"])
async def test_ascend_partition_with_whole_device_key_is_rejected(suffix):
    resource = "huawei.com/Ascend910B4-1"
    capacity, api = _backend(resource)
    pod = api.pods["batch"][0]
    pod.spec.containers[0].resources.limits[f"{resource}-{suffix}"] = "1"
    with pytest.raises(ManagedCapacityError, match="unexpected accelerator"):
        await capacity.acquire("writer")
    api.custom_api.patch_namespaced_custom_object.assert_not_called()


@pytest.mark.asyncio
async def test_ascend_pools_require_identical_resource_names(ascend_backend):
    capacity, api = ascend_backend
    other = FakeKubernetes("huawei.com/Ascend310P")
    api.deployments["batch"] = other.deployments["batch"]
    api.pods["batch"] = other.pods["batch"]
    with pytest.raises(ManagedCapacityError, match="unexpected accelerator"):
        await capacity.acquire("writer")
    api.custom_api.patch_namespaced_custom_object.assert_not_called()


def test_backend_rejects_partition_budget():
    with pytest.raises(ValueError):
        _backend("huawei.com/Ascend910-4c")


@pytest.mark.asyncio
@pytest.mark.parametrize("resource", ["gpu.intel.com/xe", "example.com/mig-1g.5gb"])
async def test_ascend_rejects_gpu_frontend_before_claiming(ascend_backend, resource):
    capacity, api = ascend_backend
    container = {"name": "main", "resources": {"requests": {resource: "1"}}}
    api.deployments["batch"]["spec"]["components"].append(
        {
            "name": "Frontend",
            "type": "frontend",
            "podTemplate": {"spec": {"containers": [container]}},
        }
    )
    with pytest.raises(ManagedCapacityError, match="unexpected accelerator"):
        await capacity.acquire("writer")
    api.custom_api.patch_namespaced_custom_object.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case, error",
    [
        ("mixed", "unexpected accelerator"),
        ("template", "unexpected accelerator"),
        ("drift", "actual Pod GPU cost"),
        ("conflict", "requests and limits must agree"),
        ("fraction", "whole numbers"),
        ("init", "init containers"),
        ("projection", "projected GPU cost"),
    ],
)
async def test_managed_ascend_rejects_invalid_capacity(ascend_backend, case, error):
    capacity, api = ascend_backend
    await capacity.acquire("writer")
    graph = api.deployments["batch"]
    spec = graph["spec"]["components"][0]["podTemplate"]["spec"]
    pod = api.pods["batch"][0]
    resources = pod.spec.containers[0].resources
    if case == "mixed":
        resources.limits["nvidia.com/gpu"] = "1"
    elif case == "template":
        spec["containers"][0]["resources"] = {"limits": {"nvidia.com/gpu": "4"}}
    elif case == "drift":
        resources.requests["huawei.com/Ascend910"] = "2"
        resources.limits["huawei.com/Ascend910"] = "2"
    elif case == "conflict":
        resources.requests["huawei.com/Ascend910"] = "2"
    elif case == "fraction":
        resources.requests["huawei.com/Ascend910"] = "500m"
    elif case == "init":
        pod.spec.init_containers = [
            client.V1Container(name="init", resources=resources)
        ]
    else:
        graph["status"]["components"]["Worker"]["gpusPerReplica"] = 0
    with pytest.raises(ManagedCapacityError, match=error):
        await capacity.observe()
