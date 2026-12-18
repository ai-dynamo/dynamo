# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for KubernetesCapacityManager — the K8s observe/scale backend.

Pool state is read from the v1beta1 DGD component model (``spec.components[]``).
"""

import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from kubernetes.client import ApiException
from urllib3.exceptions import HTTPError

import dynamo.global_planner.kubernetes_capacity_manager as kcm_module
from dynamo.global_planner.capacity_manager import PoolSpec
from dynamo.global_planner.gpu_cost import GpuCostConfig, GpuCostResolver
from dynamo.global_planner.kubernetes_capacity_manager import (
    KubernetesCapacityManager,
    compute_dynamo_namespace,
)
from dynamo.planner import SubComponentType, TargetReplica
from dynamo.planner.errors import GPUShapeUnavailableError

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.planner,
]


def _component(name, replicas, gpu=1, ctype=None, node_count=None):
    main_container = {"name": "main"}
    if gpu is not None:
        main_container["resources"] = {"limits": {"nvidia.com/gpu": gpu}}
    component = {
        "name": name,
        "replicas": replicas,
        "podTemplate": {"spec": {"containers": [main_container]}},
    }
    if ctype is not None:
        component["type"] = ctype
    if node_count is not None:
        component["multinode"] = {"nodeCount": node_count}
    return component


def _with_operator_gpu_status(components):
    statuses = {}
    for component in components:
        main = component["podTemplate"]["spec"]["containers"][0]
        gpu = main.get("resources", {}).get("limits", {}).get("nvidia.com/gpu")
        status = {}
        if gpu is not None:
            total_gpu = int(gpu) * component.get("multinode", {}).get("nodeCount", 1)
            status = {"gpusPerEngine": total_gpu, "gpusPerReplica": total_gpu}
        statuses[component["name"]] = status
    return {
        "metadata": {"generation": 1},
        "spec": {"components": components},
        "status": {"observedGeneration": 1, "components": statuses},
    }


def _dgd_spec(
    prefill_replicas,
    decode_replicas,
    prefill_gpu=1,
    decode_gpu=1,
    prefill_node_count=None,
):
    """A v1beta1 DGD spec with typed prefill and decode components."""
    return _with_operator_gpu_status(
        [
            _component(
                "prefill-svc",
                prefill_replicas,
                gpu=prefill_gpu,
                ctype="prefill",
                node_count=prefill_node_count,
            ),
            _component("decode-svc", decode_replicas, gpu=decode_gpu, ctype="decode"),
        ]
    )


def _worker_dgd_spec(replicas, gpu=1, name="worker-svc", ctype="worker"):
    """A v1beta1 DGD spec with a single generic worker component."""
    return _with_operator_gpu_status([_component(name, replicas, gpu=gpu, ctype=ctype)])


def _install_connector(cm, key, spec, parent_dgd_name="my-dgd"):
    connector = MagicMock()
    connector.parent_dgd_name = parent_dgd_name
    connector.set_component_replicas = AsyncMock()
    connector.kube_api = MagicMock()
    connector.kube_api.get_graph_deployment = MagicMock(return_value=spec)
    cm.connectors[key] = connector
    return connector


# ---------------------------------------------------------------------------- #
# Deployment-name derivation (K8s operator convention)                         #
# ---------------------------------------------------------------------------- #


# Every non-global case in deploy/operator/api/dynamo_namespace_test.go.
@pytest.mark.parametrize(
    "namespace, dgd_name, want",
    [
        ("default", "graph", "default-graph"),
        ("default", "qwen3-0.6b", "default-qwen3-0-6b"),
        ("n" * 36, "g" + "a" * 25, "n" * 36 + "-g" + "a" * 25),
        ("n" * 36, "g" + "a" * 26, "n" * 36 + "-gaaaaaaaa-27479653da05e5b6"),
        ("n" * 36, "g" + "a" * 27, "n" * 36 + "-gaaaaaaaa-7a36c9d0a158ef97"),
        ("n" * 63, "g" * 253, "n" * 46 + "-157805ad40ce537b"),
        ("n" * 45, "g" * 30, "n" * 45 + "-06d6fb254bb1ce6f"),
        ("n" * 36, "g" * 35 + "-v1", "n" * 36 + "-ggggggggg-1e3408b7c8511096"),
        ("n" * 36, "g" * 35 + "-v2", "n" * 36 + "-ggggggggg-a79bf6d68f7c92a9"),
        ("n" * 36, "g" * 30 + ".v1", "n" * 36 + "-ggggggggg-f10edfd42a3d1379"),
        ("n" * 36, "g" * 30 + "-v1", "n" * 36 + "-ggggggggg-5e504c90d7339d87"),
        ("a-b", "c" + "g" * 61, "a-b-c" + "g" * 41 + "-32d278bf93ca9881"),
        ("a", "b-c" + "g" * 61, "a-b-c" + "g" * 41 + "-c611648e5ddf3f08"),
    ],
)
def test_compute_dynamo_namespace_matches_operator(namespace, dgd_name, want):
    assert compute_dynamo_namespace(namespace, dgd_name) == want


# ---------------------------------------------------------------------------- #
# Discovery                                                                    #
# ---------------------------------------------------------------------------- #


def test_discover_explicit_mode():
    cm = KubernetesCapacityManager("default")
    with (
        patch(
            "dynamo.global_planner.kubernetes_capacity_manager.KubernetesAPI"
        ) as mock_kube_cls,
        patch(
            "dynamo.global_planner.kubernetes_capacity_manager.KubernetesConnector"
        ) as mock_connector_cls,
    ):
        mock_kube = MagicMock()
        mock_kube_cls.return_value = mock_kube
        mock_kube.list_graph_deployments.return_value = [
            {"metadata": {"name": "model-a"}},
            {"metadata": {"name": "model-b"}},
            {"metadata": {"name": "gp-ctrl"}},
        ]
        mock_connector_cls.return_value = MagicMock()

        # Managed callers are namespaces; the deployment name is derived.
        discovered = cm.discover({"default-model-a"})

        assert discovered == ["model-a"]
        assert "default/model-a" in cm.connectors
        assert "default/model-b" not in cm.connectors
        assert mock_connector_cls.call_count == 1


# Golden values from deploy/operator/api/dynamo_namespace_test.go.
@pytest.mark.parametrize(
    "namespace, dgd_name, dynamo_namespace",
    [
        ("default", "qwen3-0.6b", "default-qwen3-0-6b"),
        (
            "n" * 36,
            "gaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "nnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnn-gaaaaaaaa-27479653da05e5b6",
        ),
        (
            "n" * 36,
            "gggggggggggggggggggggggggggggg.v1",
            "nnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnn-ggggggggg-f10edfd42a3d1379",
        ),
    ],
)
def test_discover_explicit_mode_matches_operator_namespace(
    namespace, dgd_name, dynamo_namespace
):
    # The operator writes dots as hyphens and shortens values over 63 bytes, so
    # the DGD name can't be recovered by stripping the namespace prefix.
    cm = KubernetesCapacityManager(namespace)
    with (
        patch(
            "dynamo.global_planner.kubernetes_capacity_manager.KubernetesAPI"
        ) as mock_kube_cls,
        patch("dynamo.global_planner.kubernetes_capacity_manager.KubernetesConnector"),
    ):
        mock_kube_cls.return_value.list_graph_deployments.return_value = [
            {"metadata": {"name": dgd_name}},
            {"metadata": {"name": "other"}},
        ]

        assert cm.discover({dynamo_namespace}) == [dgd_name]
        assert f"{namespace}/{dgd_name}" in cm.connectors


def test_discover_implicit_mode():
    cm = KubernetesCapacityManager("default")
    with (
        patch(
            "dynamo.global_planner.kubernetes_capacity_manager.KubernetesAPI"
        ) as mock_kube_cls,
        patch(
            "dynamo.global_planner.kubernetes_capacity_manager.KubernetesConnector"
        ) as mock_connector_cls,
    ):
        mock_kube = MagicMock()
        mock_kube_cls.return_value = mock_kube
        mock_kube.list_graph_deployments.return_value = [
            {"metadata": {"name": "model-a"}},
            {"metadata": {"name": "model-b"}},
        ]
        mock_connector_cls.return_value = MagicMock()

        discovered = cm.discover(None)

        assert set(discovered) == {"model-a", "model-b"}
        assert "default/model-a" in cm.connectors
        assert "default/model-b" in cm.connectors
        assert mock_connector_cls.call_count == 2


def test_discover_tolerates_api_failure():
    cm = KubernetesCapacityManager("default")
    with patch(
        "dynamo.global_planner.kubernetes_capacity_manager.KubernetesAPI",
        side_effect=RuntimeError("no cluster"),
    ):
        # Best-effort: must not raise, returns nothing discovered.
        assert cm.discover(None) == []
    assert cm.connectors == {}


# ---------------------------------------------------------------------------- #
# Registration / scale                                                        #
# ---------------------------------------------------------------------------- #


def test_ensure_participant_idempotent():
    cm = KubernetesCapacityManager("default")
    with patch(
        "dynamo.global_planner.kubernetes_capacity_manager.KubernetesConnector"
    ) as mock_connector_cls:
        mock_connector_cls.return_value = MagicMock()
        cm.ensure_participant(
            "default/my-dgd",
            caller_name="app-ns",
            namespace="default",
            deployment_name="my-dgd",
        )
        cm.ensure_participant(
            "default/my-dgd",
            caller_name="app-ns",
            namespace="default",
            deployment_name="my-dgd",
        )
        assert mock_connector_cls.call_count == 1
        assert cm.participant_exists("default/my-dgd")
        assert not cm.participant_exists("default/other")


@pytest.mark.asyncio
async def test_scale_calls_connector():
    cm = KubernetesCapacityManager("default")
    connector = _install_connector(cm, "default/my-dgd", _dgd_spec(1, 1))
    targets = [
        TargetReplica(sub_component_type=SubComponentType.PREFILL, desired_replicas=3)
    ]
    await cm.scale("default/my-dgd", targets, blocking=True)
    connector.set_component_replicas.assert_awaited_once_with(targets, blocking=True)


# ---------------------------------------------------------------------------- #
# Observe / current_replicas (v1beta1 component reading)                       #
# ---------------------------------------------------------------------------- #


def test_observe_parses_typed_components():
    cm = KubernetesCapacityManager("default")
    _install_connector(
        cm,
        "default/my-dgd",
        _dgd_spec(prefill_replicas=2, decode_replicas=3, decode_gpu=2),
    )
    pools = cm.observe()["default/my-dgd"]
    assert pools["prefill"] == PoolSpec(
        sub_type="prefill",
        current_replicas=2,
        gpu_per_replica=1,
        component_name="prefill-svc",
    )
    assert pools["decode"] == PoolSpec(
        sub_type="decode",
        current_replicas=3,
        gpu_per_replica=2,
        component_name="decode-svc",
    )


def test_observe_multinode_scales_gpu_count():
    cm = KubernetesCapacityManager("default")
    _install_connector(
        cm, "default/my-dgd", _dgd_spec(1, 1, prefill_gpu=2, prefill_node_count=2)
    )
    # gpu_per_replica = main-container GPUs (2) × nodeCount (2) = 4.
    assert cm.observe()["default/my-dgd"]["prefill"].gpu_per_replica == 4


def test_observe_dra_worker_uses_operator_resolved_gpu_count():
    cm = KubernetesCapacityManager("default")
    deployment = {
        "metadata": {"generation": 2},
        "spec": {
            "components": [
                _component(
                    "decode-svc", replicas=1, gpu=None, ctype="decode", node_count=2
                )
            ]
        },
        "status": {
            "observedGeneration": 2,
            "components": {"decode-svc": {"gpusPerEngine": 4, "gpusPerReplica": 5}},
        },
    }
    _install_connector(cm, "default/my-dgd", deployment)

    pools = cm.observe(require_complete=True)["default/my-dgd"]

    assert pools["decode"].gpu_per_replica == 5


def test_observe_generic_worker_keyed_by_name_then_role_hint():
    cm = KubernetesCapacityManager("default")
    _install_connector(cm, "default/w", _worker_dgd_spec(replicas=2, gpu=2))

    # No hint yet: the worker still counts, keyed by its component name.
    pools = cm.observe()["default/w"]
    assert "worker-svc" in pools and pools["worker-svc"].gpu_per_replica == 2

    # After its Planner sends a role hint, the worker maps to that pool.
    cm.remember_roles(
        "default/w",
        [
            TargetReplica(
                sub_component_type=SubComponentType.DECODE,
                component_name="worker-svc",
                desired_replicas=2,
            )
        ],
    )
    pools = cm.observe()["default/w"]
    assert "worker-svc" not in pools
    assert pools["decode"].component_name == "worker-svc"


def test_generic_worker_cost_uses_component_identity_before_and_after_role_hint():
    cm = KubernetesCapacityManager(
        "default",
        gpu_cost=GpuCostResolver(
            GpuCostConfig(
                pools=[
                    {"selector": "default/w/worker-svc", "gpu_per_replica": 4},
                    {"selector": "default/w/other-svc", "gpu_per_replica": 2},
                    {"selector": "default/w/decode", "gpu_per_replica": 9},
                ]
            )
        ),
    )
    deployment = _with_operator_gpu_status(
        [
            _component("worker-svc", 2, gpu=None, ctype="worker"),
            _component("other-svc", 1, gpu=None, ctype="worker"),
        ]
    )
    deployment["status"]["components"] = {
        "worker-svc": {"gpusPerEngine": 0, "gpusPerReplica": 0},
        "other-svc": {"gpusPerEngine": 0, "gpusPerReplica": 0},
    }
    _install_connector(cm, "default/w", deployment)

    pools = cm.observe(require_complete=True)["default/w"]
    assert pools["worker-svc"].gpu_per_replica == 4
    assert pools["other-svc"].gpu_per_replica == 2

    cm.remember_roles(
        "default/w",
        [
            TargetReplica(
                sub_component_type=SubComponentType.DECODE,
                component_name="worker-svc",
                desired_replicas=2,
            )
        ],
    )
    pools = cm.observe(require_complete=True)["default/w"]
    assert pools["decode"].gpu_per_replica == 4
    assert pools["other-svc"].gpu_per_replica == 2


def test_observe_untyped_worker_with_gpu_counts_toward_budget():
    cm = KubernetesCapacityManager("default")
    _install_connector(cm, "default/w", _worker_dgd_spec(replicas=2, gpu=2, ctype=None))
    pools = cm.observe()["default/w"]
    assert pools["worker-svc"].gpu_per_replica == 2


def test_observe_skips_explicit_zero_gpu_dra_component():
    cm = KubernetesCapacityManager("default")
    component = _component("frontend", replicas=1, gpu=None, ctype=None)
    component["podTemplate"]["spec"] = {
        "resourceClaims": [
            {"name": "rdma", "resourceClaimTemplateName": "frontend-rdma"}
        ],
        "containers": [{"name": "main", "resources": {"claims": [{"name": "rdma"}]}}],
    }
    deployment = {
        "metadata": {"generation": 2},
        "spec": {"components": [component]},
        "status": {
            "observedGeneration": 2,
            "components": {"frontend": {"gpusPerEngine": 0, "gpusPerReplica": 0}},
        },
    }
    _install_connector(cm, "default/frontend", deployment)

    assert cm.observe(require_complete=True)["default/frontend"] == {}


def test_observe_untyped_dra_worker_missing_shape_fails_closed():
    cm = KubernetesCapacityManager("default")
    component = _component("worker", replicas=1, gpu=None, ctype=None)
    component["podTemplate"]["spec"] = {
        "resourceClaims": [{"name": "gpu", "resourceClaimTemplateName": "worker-gpu"}],
        "containers": [{"name": "main", "resources": {"claims": [{"name": "gpu"}]}}],
    }
    deployment = {
        "metadata": {"generation": 2},
        "spec": {"components": [component]},
        "status": {"observedGeneration": 2, "components": {"worker": {}}},
    }
    _install_connector(cm, "default/worker", deployment)

    with pytest.raises(RuntimeError, match="GPU shape") as exc_info:
        cm.observe(require_complete=True)
    assert isinstance(exc_info.value.__cause__, GPUShapeUnavailableError)


def test_observe_tolerates_read_failure():
    cm = KubernetesCapacityManager("default")
    good = _install_connector(
        cm, "default/good", _dgd_spec(1, 1), parent_dgd_name="good"
    )
    bad = MagicMock()
    bad.parent_dgd_name = "bad"
    bad.kube_api = MagicMock()
    bad.kube_api.get_graph_deployment = MagicMock(side_effect=RuntimeError("boom"))
    cm.connectors["default/bad"] = bad

    snapshot = cm.observe()
    assert snapshot["default/good"]["prefill"].current_replicas == 1
    assert snapshot["default/bad"] == {}  # tolerated, empty
    assert good.kube_api.get_graph_deployment.called


def test_observe_require_complete_raises_on_read_failure():
    cm = KubernetesCapacityManager("default")
    bad = MagicMock()
    bad.parent_dgd_name = "bad"
    bad.kube_api = MagicMock()
    bad.kube_api.get_graph_deployment = MagicMock(side_effect=RuntimeError("boom"))
    cm.connectors["default/bad"] = bad
    with pytest.raises(RuntimeError):
        cm.observe(require_complete=True)


def test_current_replicas():
    cm = KubernetesCapacityManager("default")
    _install_connector(
        cm, "default/my-dgd", _dgd_spec(prefill_replicas=2, decode_replicas=5)
    )
    assert cm.current_replicas("default/my-dgd") == {"prefill": 2, "decode": 5}


# Capacity release (held GPUs vs the allowed total)


def _pod(component="prefill-svc", phase="Running", terminating=False, capture=False):
    labels = {"nvidia.com/dynamo-component": component}
    owners = []
    if capture:
        labels["nvidia.com/snapshot-job-uid"] = "uid"
        labels["nvidia.com/snapshot-job"] = "capture"
        owners = [
            SimpleNamespace(
                controller=True, api_version="batch/v1", kind="Job", name="capture"
            )
        ]
    return SimpleNamespace(
        metadata=SimpleNamespace(
            labels=labels,
            owner_references=owners,
            deletion_timestamp="2026-12-13T09:00:00Z" if terminating else None,
        ),
        status=SimpleNamespace(phase=phase),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extra_prefill_pod, node_count, released",
    [
        (_pod(terminating=True), None, False),
        (_pod(phase="Pending"), None, False),
        (_pod(phase="Succeeded", terminating=True), None, True),
        (_pod(phase="Failed"), None, True),
        (_pod(capture=True), None, True),
        (_pod(), 2, True),
        (ApiException(status=403), None, True),
    ],
    ids=[
        "terminating",
        "pending",
        "succeeded",
        "failed",
        "checkpoint-capture",
        "multinode",
        "pods-forbidden",
    ],
)
async def test_wait_for_capacity_release_counts_live_pods(
    extra_prefill_pod, node_count, released
):
    """With no headroom past the replica targets, a second present prefill Pod
    holds capacity unless it is terminal, a capture Pod, or a multinode peer."""
    cm = KubernetesCapacityManager("default")
    connector = _install_connector(
        cm,
        "default/my-dgd",
        _dgd_spec(prefill_replicas=1, decode_replicas=1, prefill_node_count=node_count),
    )
    if isinstance(extra_prefill_pod, Exception):
        connector.kube_api.list_pods_for_graph.side_effect = extra_prefill_pod
    else:
        connector.kube_api.list_pods_for_graph.return_value = [
            _pod(),
            extra_prefill_pod,
            _pod("decode-svc"),
        ]

    pools = cm.observe()
    target_gpus = sum(
        spec.current_replicas * spec.gpu_per_replica
        for spec in pools["default/my-dgd"].values()
    )
    assert (
        await cm.wait_for_capacity_release(pools, target_gpus, timeout_s=0)
    ) is released


def _released_capacity_manager():
    cm = KubernetesCapacityManager("default", capacity_release_poll_interval_s=0)
    connector = _install_connector(
        cm, "default/my-dgd", _dgd_spec(prefill_replicas=1, decode_replicas=1)
    )
    connector.kube_api.list_pods_for_graph.return_value = [
        _pod(),
        _pod("decode-svc"),
    ]
    pools = cm.observe()
    held = sum(
        spec.current_replicas * spec.gpu_per_replica
        for spec in pools["default/my-dgd"].values()
    )
    return cm, connector, pools, held


@pytest.mark.asyncio
async def test_wait_for_capacity_release_retries_read_failures():
    """A failed read is retried, and each Pod list carries a request timeout."""
    cm, connector, pools, held = _released_capacity_manager()
    pods = connector.kube_api.list_pods_for_graph.return_value
    connector.kube_api.list_pods_for_graph.side_effect = [
        HTTPError("read timed out"),
        pods,
    ]

    assert await cm.wait_for_capacity_release(pools, held, timeout_s=5) is True
    assert connector.kube_api.list_pods_for_graph.call_count == 2
    connector.kube_api.list_pods_for_graph.assert_called_with(
        "my-dgd", request_timeout=(3, 10)
    )


@pytest.mark.asyncio
async def test_wait_for_capacity_release_raises_unexpected_errors():
    cm, connector, pools, held = _released_capacity_manager()
    connector.kube_api.list_pods_for_graph.side_effect = AttributeError("bug")

    with pytest.raises(AttributeError):
        await cm.wait_for_capacity_release(pools, held, timeout_s=5)


@pytest.mark.asyncio
async def test_wait_for_capacity_release_bounds_a_stalled_read(monkeypatch):
    """A read that does not return fails closed at the deadline."""
    monkeypatch.setattr(kcm_module, "_MIN_READ_WAIT_S", 0.05)
    cm, connector, pools, held = _released_capacity_manager()
    unblock = threading.Event()
    connector.kube_api.list_pods_for_graph.side_effect = (
        lambda *_args, **_kwargs: unblock.wait(5)
    )
    try:
        started = time.monotonic()
        assert await cm.wait_for_capacity_release(pools, held, timeout_s=0) is False
        assert time.monotonic() - started < 2
    finally:
        unblock.set()
