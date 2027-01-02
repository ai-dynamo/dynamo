# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from dynamo.sglang import gpu_metrics as worker
from dynamo.sglang import gpu_metrics_route as route

pytestmark = [
    pytest.mark.unit,
    pytest.mark.sglang,
    pytest.mark.core,
    pytest.mark.gpu_0,
    pytest.mark.profiled_vram_gib(0),
    pytest.mark.pre_merge,
]


def _args(**kwargs):
    return SimpleNamespace(
        **{
            "device": "cuda",
            "tp_size": 2,
            "pp_size": 1,
            "dp_size": 1,
            "base_gpu_id": 0,
            "gpu_id_step": 1,
            "nnodes": 1,
            "node_rank": 0,
            "disaggregation_mode": "null",
            **kwargs,
        }
    )


@pytest.mark.parametrize(
    "changes,expected",
    [
        (dict(base_gpu_id=1, gpu_id_step=2, dp_size=2), [1, 3, 5, 7]),
        (dict(dp_size=2, enable_dp_attention=True), [0, 1]),
        (dict(attn_dp_size=2), [0, 1]),
        (dict(pp_size=2), [0, 1, 2, 3]),
        (dict(tp_size=8, nnodes=2, node_rank=1), [0, 1, 2, 3]),
    ],
)
def test_scheduler_placement(changes, expected):
    pytest.importorskip("sglang.srt")
    assert worker.local_gpu_ordinals(_args(**changes)) == expected


def _uuid(i):
    return f"GPU-00000000-0000-0000-0000-{i:012d}"


def test_driver_samples_preserve_zero_and_isolate_unavailable_cards(monkeypatch):
    class Unsupported(Exception):
        pass

    def sample(stamp, value):
        return SimpleNamespace(
            timeStamp=stamp, sampleValue=SimpleNamespace(uiVal=value)
        )

    nvml = SimpleNamespace(
        nvmlInit=Mock(),
        nvmlShutdown=Mock(),
        NVMLError=Exception,
        NVMLError_NotSupported=Unsupported,
        NVML_GPU_UTILIZATION_SAMPLES=1,
        NVML_VALUE_TYPE_UNSIGNED_INT=2,
        nvmlDeviceGetHandleByUUID=lambda uuid: uuid,
        nvmlDeviceGetUUID=lambda handle: (
            _uuid(9) if handle == _uuid(3) else handle
        ).encode(),
        nvmlDeviceGetSamples=Mock(
            side_effect=[
                (2, [sample(1500000, 0), sample(1000000, 93)]),
                Unsupported(),
                (2, []),
                (2, [sample(1500000, 101)]),
            ]
        ),
    )
    monkeypatch.setattr(worker, "pynvml", nvml)
    monkeypatch.setattr(worker, "cuda_device_uuid", _uuid)
    monkeypatch.setattr(worker, "local_gpu_ordinals", lambda args: range(5))
    rows = worker._read_node(_args())["devices"]
    assert rows[0] == {
        "uuid": _uuid(0),
        "cuda_ordinal": 0,
        "sampled_at_unix_seconds": 1.5,
        "value": 0,
    }
    assert [row["error"] for row in rows[1:]] == [
        "not_supported",
        "no_sample",
        "device_identity_mismatch",
        "invalid_sample",
    ]
    assert all(row["value"] is None for row in rows[1:])
    nvml.nvmlShutdown.assert_called_once()
    monkeypatch.setattr(worker, "pynvml", None)
    assert worker._read_node(_args()) == {"error": "nvml_unavailable"}
    assert worker._read_node(_args(device="cpu")) == {"error": "unsupported_device"}


@pytest.mark.asyncio
async def test_deadline_does_not_start_a_second_driver_read(monkeypatch):
    release = threading.Event()

    def blocked_read(args):
        release.wait()
        return {"devices": []}

    read = Mock(side_effect=blocked_read)
    monkeypatch.setattr(worker, "_read_node", read)
    monkeypatch.setattr(worker, "_READ_TIMEOUT_S", 0.02)
    reader = worker.GpuMetrics(_args(), None)
    try:
        for _ in range(2):
            reply = await asyncio.wait_for(anext(reader.snapshot({})), 1)
            assert reply["error"] == "gpu_read_timeout"
            assert reply["role"] == "aggregated"
    finally:
        release.set()
    await reader._read
    read.assert_called_once()
    monkeypatch.setattr(worker, "_READ_TIMEOUT_S", 1)
    assert "error" not in await anext(reader.snapshot({}))
    assert read.call_count == 2


def _card(i, value, at=100):
    return dict(uuid=_uuid(i), cuda_ordinal=i, value=value, sampled_at_unix_seconds=at)


def _node(*devices, role="prefill", **kwargs):
    return route._Node.model_validate(
        dict(role=role, devices=devices, **{"node_rank": 0, "nnodes": 1, **kwargs})
    )


def test_role_means_use_fresh_unique_devices_and_exclude_shared_cards():
    result = route._summarize(
        {
            1: _node(_card(0, 0, 98), _card(1, 30, 99), _card(2, 70)),
            2: _node(_card(1, 90), _card(3, 42, 94), _card(4, 75, 101)),
            3: _node(_card(2, 70, 93), role="decode"),
        },
        {},
        100,
    )
    roles = result["gpu_utilization"]["roles"]
    assert roles["prefill"] == dict(
        known_gpus=5,
        shared_gpus=1,
        conflicting_gpus=0,
        sampled_gpus=2,
        mean_percent=45,
        oldest_sampled_at_unix_seconds=98,
        newest_sampled_at_unix_seconds=100,
    )
    assert roles["decode"]["mean_percent"] is None
    assert not result["complete"]
    for row in result["workers"]["2"]["devices"][1:]:
        assert row["error"] == "stale_sample" and row["value"] is None


def test_conflicting_values_at_the_latest_timestamp_are_not_averaged():
    nodes = {1: _node(_card(0, 12)), 2: _node(_card(0, 45))}
    result = route._summarize(nodes, {}, 100)
    role = result["gpu_utilization"]["roles"]["prefill"]
    assert not result["complete"] and role["conflicting_gpus"] == 1
    assert role["mean_percent"] is None
    assert role["newest_sampled_at_unix_seconds"] is None


def test_multinode_group_requires_all_local_ranks():
    nodes = {1: _node(_card(0, 50), nnodes=2, group="a")}
    assert not route._summarize(nodes, {}, 100)["complete"]
    nodes[2] = _node(_card(1, 80), nnodes=2, node_rank=1, group="a")
    result = route._summarize(nodes, {}, 100)
    assert result["complete"]
    assert "group" not in result["workers"]["1"]


@pytest.mark.asyncio
async def test_queueing_counts_toward_rpc_deadline(monkeypatch):
    monkeypatch.setattr(route, "_RPC_TIMEOUT_S", 0.02)
    snapshots = route._Snapshots("test")
    snapshots._slots = asyncio.Semaphore(0)
    snapshots.client = SimpleNamespace(instance_ids=lambda: [1], direct=AsyncMock())
    result = await asyncio.wait_for(snapshots.collect(None), 1)
    assert result["errors"] == {"1": "worker_unavailable"}
    snapshots.client.direct.assert_not_called()


@pytest.mark.asyncio
async def test_fanout_keeps_successful_peers(monkeypatch):
    monkeypatch.setattr(route, "_RPC_TIMEOUT_S", 0.05)

    async def direct(request, worker, annotated):
        assert not annotated
        if worker > 1:
            await asyncio.Event().wait()

        async def stream():
            yield {} if worker else _node(_card(0, 0, route.time.time())).model_dump()

        return stream()

    snapshots = route._Snapshots("test")
    snapshots.client = SimpleNamespace(instance_ids=lambda: range(3), direct=direct)
    result = await asyncio.wait_for(snapshots.collect(None), 1)
    assert list(result["workers"]) == ["0"]
    assert result["gpu_utilization"]["roles"]["prefill"]["mean_percent"] == 0
    assert result["errors"] == {"1": "invalid_response", "2": "worker_unavailable"}
    assert not result["complete"]


@pytest.mark.asyncio
async def test_route_scopes_discovery_and_reuses_client(monkeypatch):
    monkeypatch.setattr(
        route, "FrontendRoute", lambda method, path, handler, **kwargs: handler
    )
    monkeypatch.setattr(route, "FrontendResponse", lambda code, body: code)
    (handler,) = route.routes()

    async def stream():
        yield _node(_card(0, 50, route.time.time())).model_dump()

    client = SimpleNamespace(
        instance_ids=Mock(return_value=[]),
        wait_for_instances=AsyncMock(return_value=[7]),
        direct=AsyncMock(side_effect=lambda *a, **kw: stream()),
    )
    endpoint = Mock(return_value=SimpleNamespace(client=AsyncMock(return_value=client)))
    ctx = SimpleNamespace(
        runtime=SimpleNamespace(endpoint=endpoint),
        model_namespaces=lambda model: ["one", "two"] if model == "org/m" else [],
    )
    for query, code in [
        ("", 400),
        ("model=", 400),
        ("model=a&model=b", 400),
        ("model=bad", 404),
        ("model=org/m", 400),
        ("model=org/m&namespace=outside", 404),
    ]:
        ctx.query_string = query
        assert await handler(ctx) == code
    endpoint.assert_not_called()
    ctx.query_string = "model=org%2Fm&namespace=one"
    result = await handler(ctx)
    assert result["complete"] and result["model"] == "org/m"
    client.direct.assert_awaited_once_with({}, 7, annotated=False)
    client.instance_ids.return_value = [8]
    assert "8" in (await handler(ctx))["workers"]
    endpoint.assert_called_once_with(route.snapshot_endpoint("one", "org/m"))
    client.instance_ids.return_value = []
    client.wait_for_instances.side_effect = asyncio.TimeoutError
    assert await handler(ctx) == 503
