# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import zmq

import dynamo.sglang._compat as sglang_compat
import dynamo.sglang._disagg as disagg_mod
import dynamo.sglang.publisher as publisher_mod
from dynamo.sglang._disagg import SGLANG_WORKER_GROUP_ID_KEY, get_sglang_worker_group_id
from dynamo.sglang.nixl_telemetry import _share_scheduler_metrics_ipc_name
from dynamo.sglang.publisher import (
    DynamoSglangPublisher,
    _resolve_multinode_leader_worker_ids,
    cancel_metrics_task,
    finish_worker_teardown,
    get_local_dp_rank_range,
    handle_non_leader_node,
    run_to_completion,
    set_forward_pass_metrics_worker_id,
    setup_sgl_metrics,
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.sglang,
    pytest.mark.gpu_0,
    pytest.mark.profiled_vram_gib(0),
    pytest.mark.pre_merge,
]


def test_get_local_dp_rank_range_defaults_to_rank_zero():
    server_args = SimpleNamespace(
        dp_size=1,
        enable_dp_attention=False,
        nnodes=1,
        node_rank=0,
    )

    assert list(get_local_dp_rank_range(server_args)) == [0]


def test_get_local_dp_rank_range_respects_multinode_dp_attention():
    server_args = SimpleNamespace(
        dp_size=8,
        enable_dp_attention=True,
        nnodes=2,
        node_rank=1,
    )

    assert list(get_local_dp_rank_range(server_args)) == [4, 5, 6, 7]


def test_set_forward_pass_metrics_worker_id_declares_endpoint_identity(monkeypatch):
    class ReadOnlyServerArgs:
        def __init__(self):
            object.__setattr__(self, "enable_forward_pass_metrics", True)

        def __setattr__(self, name, value):
            raise AttributeError("server args are read-only")

    server_args = ReadOnlyServerArgs()
    endpoint = SimpleNamespace(connection_id=lambda: "endpoint-9")
    declarations = []

    def declare(args, source, **fields):
        declarations.append((args, source, fields))

    monkeypatch.setattr(publisher_mod, "override_server_args", declare)

    set_forward_pass_metrics_worker_id(server_args, endpoint)

    args, source, fields = declarations[0]
    assert args is server_args
    assert source == "dynamo.forward_pass_metrics"
    assert fields["forward_pass_metrics_worker_id"] == "endpoint-9"
    assert fields["forward_pass_metrics_ipc_name"].startswith("ipc://")


def test_set_forward_pass_metrics_worker_id_is_noop_when_disabled():
    server_args = SimpleNamespace(enable_forward_pass_metrics=False)
    endpoint = SimpleNamespace(connection_id=lambda: "endpoint-9")

    set_forward_pass_metrics_worker_id(server_args, endpoint)

    assert not hasattr(server_args, "forward_pass_metrics_worker_id")


class FakeNetworkAddress:
    def __init__(self, host: str, port: int):
        self.host = host
        self.port = port

    @staticmethod
    def parse(value: str):
        host, port = value.rsplit(":", 1)
        return FakeNetworkAddress(host, int(port))

    def resolved(self):
        return self

    def to_tcp(self):
        return f"tcp://{self.host}:{self.port}"


class FakeRuntime:
    def __init__(self):
        self.health_calls = []

    def set_health_status(self, ready):
        self.health_calls.append(ready)


def test_sglang_worker_group_id_matches_across_node_ranks(monkeypatch):
    monkeypatch.setattr(disagg_mod, "_network_address_cls", lambda: FakeNetworkAddress)
    node0_args = SimpleNamespace(nnodes=2, node_rank=0, dist_init_addr="10.0.0.1:2345")
    node1_args = SimpleNamespace(nnodes=2, node_rank=1, dist_init_addr="10.0.0.1:2345")

    assert get_sglang_worker_group_id(node0_args) == get_sglang_worker_group_id(
        node1_args
    )


def test_sglang_worker_group_id_differs_by_dist_init_addr(monkeypatch):
    monkeypatch.setattr(disagg_mod, "_network_address_cls", lambda: FakeNetworkAddress)
    group_a = get_sglang_worker_group_id(
        SimpleNamespace(nnodes=2, dist_init_addr="10.0.0.1:2345")
    )
    group_b = get_sglang_worker_group_id(
        SimpleNamespace(nnodes=2, dist_init_addr="10.0.0.2:2345")
    )

    assert group_a != group_b


def test_sglang_worker_group_id_returns_none_without_dist_init_addr():
    server_args = SimpleNamespace(nnodes=2, node_rank=1)

    assert get_sglang_worker_group_id(server_args) is None


def test_sglang_worker_group_id_returns_none_when_unparseable(monkeypatch):
    class BrokenNetworkAddress:
        @staticmethod
        def parse(value: str):
            raise ValueError(f"bad address: {value}")

    monkeypatch.setattr(
        disagg_mod, "_network_address_cls", lambda: BrokenNetworkAddress
    )
    server_args = SimpleNamespace(nnodes=2, dist_init_addr="not an address")

    assert get_sglang_worker_group_id(server_args) is None


@pytest.mark.asyncio
async def test_resolve_multinode_leader_worker_id_uses_single_instance():
    class FakeClient:
        async def wait_for_instances(self):
            return [1234]

    class FakeEndpoint:
        async def client(self):
            return FakeClient()

    server_args = SimpleNamespace(nnodes=2, node_rank=1)

    worker_ids = await _resolve_multinode_leader_worker_ids(FakeEndpoint(), server_args)

    assert worker_ids == [1234]


@pytest.mark.asyncio
async def test_resolve_multinode_leader_worker_id_uses_worker_group(monkeypatch):
    calls = []

    class FakeClient:
        async def wait_for_instance_by_runtime_data(self, key, value, timeout_s=None):
            calls.append((key, value, timeout_s))
            return 1234

    class FakeEndpoint:
        async def client(self):
            return FakeClient()

    monkeypatch.setattr(
        publisher_mod,
        "get_sglang_worker_group_id",
        lambda server_args: "dist_init:tcp://10.0.0.1:2345",
    )
    server_args = SimpleNamespace(
        nnodes=2,
        node_rank=1,
        dist_timeout=5,
    )

    worker_ids = await _resolve_multinode_leader_worker_ids(FakeEndpoint(), server_args)

    assert worker_ids == [1234]
    assert calls == [
        (
            SGLANG_WORKER_GROUP_ID_KEY,
            "dist_init:tcp://10.0.0.1:2345",
            5.0,
        )
    ]


@pytest.mark.asyncio
async def test_resolve_multinode_leader_worker_id_has_no_default_timeout(monkeypatch):
    calls = []

    class FakeClient:
        async def wait_for_instance_by_runtime_data(self, key, value, timeout_s=None):
            calls.append((key, value, timeout_s))
            return 1234

    class FakeEndpoint:
        async def client(self):
            return FakeClient()

    monkeypatch.setattr(
        publisher_mod,
        "get_sglang_worker_group_id",
        lambda server_args: "dist_init:tcp://10.0.0.1:2345",
    )
    server_args = SimpleNamespace(
        nnodes=2,
        node_rank=1,
    )

    worker_ids = await _resolve_multinode_leader_worker_ids(FakeEndpoint(), server_args)

    assert worker_ids == [1234]
    assert calls == [
        (
            SGLANG_WORKER_GROUP_ID_KEY,
            "dist_init:tcp://10.0.0.1:2345",
            None,
        )
    ]


@pytest.mark.asyncio
async def test_resolve_multinode_leader_worker_ids_waits_for_every_gateway(monkeypatch):
    calls = []

    class FakeClient:
        async def wait_for_instances_by_runtime_data(
            self, key, value, min_count, timeout_s=None
        ):
            calls.append((key, value, min_count, timeout_s))
            return [7, 5, 6]

    class FakeEndpoint:
        async def client(self):
            return FakeClient()

    monkeypatch.setattr(
        publisher_mod,
        "get_sglang_worker_group_id",
        lambda server_args: "dist_init:tcp://10.0.0.1:2345",
    )
    server_args = SimpleNamespace(nnodes=2, node_rank=1, dist_timeout=5)

    worker_ids = await _resolve_multinode_leader_worker_ids(
        FakeEndpoint(), server_args, expected=3
    )

    assert worker_ids == [7, 5, 6]
    assert calls == [
        (SGLANG_WORKER_GROUP_ID_KEY, "dist_init:tcp://10.0.0.1:2345", 3, 5.0)
    ]


@pytest.mark.asyncio
async def test_resolve_multinode_leader_worker_ids_needs_group_id_for_gateways():
    class FakeClient:
        async def wait_for_instances(self):
            return [1234]

    class FakeEndpoint:
        async def client(self):
            return FakeClient()

    with pytest.raises(RuntimeError, match="dist_init_addr"):
        await _resolve_multinode_leader_worker_ids(
            FakeEndpoint(), SimpleNamespace(nnodes=2, node_rank=1), expected=2
        )


@pytest.mark.asyncio
async def test_resolve_multinode_leader_worker_id_ignores_ambiguous_instances():
    class FakeClient:
        async def wait_for_instances(self):
            return [1234, 5678]

    class FakeEndpoint:
        async def client(self):
            return FakeClient()

    server_args = SimpleNamespace(nnodes=2, node_rank=1)

    worker_ids = await _resolve_multinode_leader_worker_ids(FakeEndpoint(), server_args)

    assert worker_ids == []


@pytest.mark.asyncio
async def test_handle_non_leader_node_resolves_worker_before_kv_publish(monkeypatch):
    calls = []
    init_called = asyncio.Event()

    class FakeClient:
        async def wait_for_instance_by_runtime_data(self, key, value, timeout_s=None):
            return 1234

    class FakeEndpoint:
        async def client(self):
            return FakeClient()

    server_args = SimpleNamespace(
        nnodes=2,
        node_rank=1,
        dp_size=8,
        enable_dp_attention=True,
        dist_timeout=5,
        kv_events_config='{"endpoint": "tcp://*:5557"}',
        forward_pass_metrics_ipc_name="ipc:///tmp/fpm",
    )

    class FakePublisher:
        def __init__(self):
            self.generate_endpoint = FakeEndpoint()
            self.server_args = server_args
            self.dynamo_args = SimpleNamespace(use_kv_events=True)
            self.kv_worker_id = None

        def init_kv_event_publish(self):
            calls.append(self.kv_worker_id)
            init_called.set()

        def init_fpm_relay(self, worker_id=None):
            calls.append(worker_id)

        def cleanup(self):
            pass

    monkeypatch.setattr(
        publisher_mod,
        "get_sglang_worker_group_id",
        lambda server_args: "dist_init:tcp://10.0.0.1:2345",
    )
    metrics_task = asyncio.create_task(asyncio.Event().wait())
    task = asyncio.create_task(
        handle_non_leader_node(
            FakeRuntime(),
            SimpleNamespace(server_args=server_args),
            FakePublisher(),
            metrics_task,
        )
    )

    await asyncio.wait_for(init_called.wait(), timeout=1)
    assert calls == [1234, "1234"]

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert metrics_task.cancelled()


@pytest.mark.asyncio
async def test_handle_non_leader_node_relays_fpm_under_leader_worker_id(monkeypatch):
    """Only the leader registers a model card, so consumers drop frames that
    carry the non-leader's own identity."""
    relayed = []
    shut_down = []

    class FakeFpmEventRelay:
        def __init__(self, *, endpoint, zmq_endpoint, worker_id):
            self.zmq_endpoint = zmq_endpoint
            relayed.append((zmq_endpoint, worker_id))

        def shutdown(self):
            shut_down.append(self.zmq_endpoint)

    monkeypatch.setattr("dynamo.llm.FpmEventRelay", FakeFpmEventRelay, raising=False)
    monkeypatch.setattr(
        publisher_mod,
        "_resolve_multinode_leader_worker_ids",
        AsyncMock(return_value=[1234]),
    )
    server_args = SimpleNamespace(
        forward_pass_metrics_ipc_name="ipc:///tmp/fpm",
        attn_dp_size=8,
        nnodes=2,
        node_rank=1,
    )
    publisher = DynamoSglangPublisher(
        engine=SimpleNamespace(),
        config=SimpleNamespace(
            server_args=server_args,
            dynamo_args=SimpleNamespace(use_kv_events=False),
        ),
        generate_endpoint=SimpleNamespace(),
        component_gauges=SimpleNamespace(),
    )
    metrics_task = asyncio.create_task(asyncio.Event().wait())
    task = asyncio.create_task(
        handle_non_leader_node(
            FakeRuntime(),
            SimpleNamespace(server_args=server_args),
            publisher,
            metrics_task,
        )
    )

    await asyncio.sleep(0)

    endpoints = [f"ipc:///tmp/fpm.{rank}" for rank in (4, 5, 6, 7)]
    assert relayed == [(endpoint, "1234") for endpoint in endpoints]

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert shut_down == endpoints


@pytest.mark.asyncio
async def test_handle_non_leader_node_survives_failed_resolution_for_fpm(monkeypatch):
    """Without KV events, the leader id is only needed for metrics."""
    fpm_relay = Mock()
    # The binding raises a plain Exception when discovery fails.
    resolve_leader = AsyncMock(side_effect=Exception("discovery unavailable"))
    monkeypatch.setattr(
        publisher_mod, "_resolve_multinode_leader_worker_ids", resolve_leader
    )
    server_args = SimpleNamespace(
        forward_pass_metrics_ipc_name="ipc:///tmp/fpm",
        attn_dp_size=8,
        nnodes=2,
        node_rank=1,
    )
    publisher = SimpleNamespace(
        server_args=server_args,
        dynamo_args=SimpleNamespace(use_kv_events=False),
        generate_endpoint=SimpleNamespace(),
        init_fpm_relay=fpm_relay,
        cleanup=Mock(),
    )
    metrics_task = asyncio.create_task(asyncio.Event().wait())
    task = asyncio.create_task(
        handle_non_leader_node(
            FakeRuntime(),
            SimpleNamespace(server_args=server_args),
            publisher,
            metrics_task,
        )
    )

    # A node that stops takes several loop turns to tear down.
    for _ in range(10):
        await asyncio.sleep(0)

    resolve_leader.assert_awaited_once()
    fpm_relay.assert_not_called()
    publisher.cleanup.assert_not_called()
    assert not task.done()

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
async def test_handle_non_leader_node_skips_tp_only_kv_event_setup(monkeypatch):
    resolve_leader = AsyncMock(return_value=[1234])
    kv_event_publisher = Mock()
    fpm_relay = Mock()
    monkeypatch.setattr(
        publisher_mod,
        "_resolve_multinode_leader_worker_ids",
        resolve_leader,
    )
    monkeypatch.setattr(publisher_mod, "KvEventPublisher", kv_event_publisher)

    server_args = SimpleNamespace(
        dp_size=1,
        enable_dp_attention=False,
        forward_pass_metrics_ipc_name="ipc:///tmp/fpm",
        nnodes=2,
        node_rank=1,
    )
    runtime = FakeRuntime()
    cleanup = Mock()
    publisher = SimpleNamespace(
        server_args=server_args,
        dynamo_args=SimpleNamespace(
            use_kv_events=True,
        ),
        generate_endpoint=SimpleNamespace(),
        init_kv_event_publish=lambda: publisher_mod.KvEventPublisher(),
        init_fpm_relay=fpm_relay,
        cleanup=cleanup,
    )
    metrics_task = asyncio.create_task(asyncio.Event().wait())
    task = asyncio.create_task(
        handle_non_leader_node(
            runtime,
            SimpleNamespace(server_args=server_args),
            publisher,
            metrics_task,
        )
    )

    await asyncio.sleep(0)

    resolve_leader.assert_not_awaited()
    kv_event_publisher.assert_not_called()
    fpm_relay.assert_not_called()
    assert runtime.health_calls == [True]
    assert not task.done()

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    cleanup.assert_called_once_with()
    assert metrics_task.cancelled()
    assert runtime.health_calls == [True, False]


@pytest.mark.asyncio
async def test_handle_non_leader_node_skips_kv_publish_without_resolved_worker(
    monkeypatch,
):
    resolution_done = asyncio.Event()
    init_called = asyncio.Event()
    cleanup_called = asyncio.Event()

    async def missing_resolution(generate_endpoint, server_args, expected=1):
        resolution_done.set()
        return []

    class FakePublisher:
        generate_endpoint = object()
        server_args = SimpleNamespace(
            nnodes=2,
            node_rank=1,
            dp_size=8,
            enable_dp_attention=True,
            forward_pass_metrics_ipc_name="ipc:///tmp/fpm",
            kv_events_config='{"endpoint": "tcp://*:5557"}',
        )
        dynamo_args = SimpleNamespace(use_kv_events=True)
        kv_worker_id = None

        def init_kv_event_publish(self):
            init_called.set()

        def init_fpm_relay(self, worker_id=None):
            init_called.set()

        def cleanup(self):
            cleanup_called.set()

    monkeypatch.setattr(
        publisher_mod,
        "_resolve_multinode_leader_worker_ids",
        missing_resolution,
    )
    metrics_task = asyncio.create_task(asyncio.Event().wait())
    task = asyncio.create_task(
        handle_non_leader_node(
            FakeRuntime(),
            SimpleNamespace(server_args=SimpleNamespace(node_rank=1)),
            FakePublisher(),
            metrics_task,
        )
    )

    await asyncio.wait_for(resolution_done.wait(), timeout=1)
    await asyncio.sleep(0)

    assert not init_called.is_set()
    assert not task.done()

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cleanup_called.is_set()
    assert metrics_task.cancelled()


@pytest.mark.asyncio
async def test_handle_non_leader_node_cleans_up_when_resolution_fails(monkeypatch):
    cleanup_called = asyncio.Event()

    async def fail_resolution(generate_endpoint, server_args, expected=1):
        raise RuntimeError("resolution failed")

    class FakePublisher:
        generate_endpoint = object()
        server_args = SimpleNamespace(
            nnodes=2,
            node_rank=1,
            dp_size=8,
            enable_dp_attention=True,
            kv_events_config='{"endpoint": "tcp://*:5557"}',
            forward_pass_metrics_ipc_name="ipc:///tmp/fpm",
        )
        dynamo_args = SimpleNamespace(use_kv_events=True)

        def cleanup(self):
            cleanup_called.set()

    monkeypatch.setattr(
        publisher_mod,
        "_resolve_multinode_leader_worker_ids",
        fail_resolution,
    )
    metrics_task = asyncio.create_task(asyncio.Event().wait())

    with pytest.raises(RuntimeError, match="resolution failed"):
        await asyncio.wait_for(
            handle_non_leader_node(
                FakeRuntime(),
                SimpleNamespace(server_args=SimpleNamespace(node_rank=1)),
                FakePublisher(),
                metrics_task,
            ),
            timeout=1,
        )

    assert cleanup_called.is_set()
    assert metrics_task.cancelled()


@pytest.mark.parametrize(
    ("endpoint", "expected"),
    [
        ("tcp://*:5557", "127.0.0.1"),
        ("tcp://0.0.0.0:5557", "127.0.0.1"),
        ("tcp://[::]:5557", "127.0.0.1"),
        ("tcp://192.0.2.10:5557", "2001:db8::7"),
    ],
)
def test_kv_event_connect_ip_uses_loopback_for_wildcard_binds(
    monkeypatch, endpoint, expected
):
    monkeypatch.setattr(publisher_mod, "get_local_ip_auto", lambda: "2001:db8::7")

    assert publisher_mod.kv_event_connect_ip(endpoint) == expected


@pytest.mark.asyncio
async def test_handle_non_leader_node_marks_ready_until_cancel(
    monkeypatch,
):
    entered = asyncio.Event()
    runtime = FakeRuntime()

    async def wait_forever(generate_endpoint, server_args, expected):
        entered.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(
        publisher_mod, "_resolve_multinode_leader_worker_ids", wait_forever
    )
    metrics_task = asyncio.create_task(asyncio.Event().wait())
    task = asyncio.create_task(
        handle_non_leader_node(
            runtime,
            SimpleNamespace(server_args=SimpleNamespace(node_rank=1)),
            SimpleNamespace(
                generate_endpoint=object(),
                server_args=SimpleNamespace(
                    nnodes=2,
                    node_rank=1,
                    dp_size=8,
                    enable_dp_attention=True,
                    kv_events_config=None,
                ),
                dynamo_args=SimpleNamespace(use_kv_events=True),
                cleanup=lambda: None,
            ),
            metrics_task,
        )
    )

    await asyncio.wait_for(entered.wait(), timeout=1)
    assert runtime.health_calls == [True]

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert runtime.health_calls == [True, False]
    metrics_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await metrics_task


@pytest.mark.asyncio
async def test_handle_non_leader_node_clears_ready_on_error(
    monkeypatch,
):
    runtime = FakeRuntime()

    async def fail(generate_endpoint, server_args, expected):
        raise RuntimeError("non-leader failed")

    monkeypatch.setattr(publisher_mod, "_resolve_multinode_leader_worker_ids", fail)
    metrics_task = asyncio.create_task(asyncio.Event().wait())

    with pytest.raises(RuntimeError, match="non-leader failed"):
        await asyncio.wait_for(
            handle_non_leader_node(
                runtime,
                SimpleNamespace(server_args=SimpleNamespace(node_rank=1)),
                SimpleNamespace(
                    generate_endpoint=object(),
                    server_args=SimpleNamespace(
                        nnodes=2,
                        node_rank=1,
                        dp_size=8,
                        enable_dp_attention=True,
                        kv_events_config=None,
                    ),
                    dynamo_args=SimpleNamespace(use_kv_events=True),
                    cleanup=lambda: None,
                ),
                metrics_task,
            ),
            timeout=1,
        )

    assert runtime.health_calls == [True, False]
    metrics_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await metrics_task


@pytest.mark.asyncio
async def test_handle_non_leader_node_preserves_cancel_when_metrics_task_fails():
    runtime = FakeRuntime()
    cleanup_called = asyncio.Event()

    async def fail_on_cancel():
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError as exc:
            raise RuntimeError("metrics failed during shutdown") from exc

    publisher = SimpleNamespace(
        generate_endpoint=object(),
        server_args=SimpleNamespace(
            nnodes=2,
            node_rank=1,
            dp_size=1,
            enable_dp_attention=False,
            kv_events_config=None,
        ),
        dynamo_args=SimpleNamespace(use_kv_events=True),
        cleanup=cleanup_called.set,
    )
    metrics_task = asyncio.create_task(fail_on_cancel())
    task = asyncio.create_task(
        handle_non_leader_node(
            runtime,
            SimpleNamespace(server_args=SimpleNamespace(node_rank=1)),
            publisher,
            metrics_task,
        )
    )

    await asyncio.sleep(0)
    assert runtime.health_calls == [True]

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert cleanup_called.is_set()
    assert runtime.health_calls == [True, False]


def test_init_kv_event_publish_uses_worker_id_override(monkeypatch):
    calls = []

    class FakeKvEventPublisher:
        def __init__(self, **kwargs):
            calls.append(kwargs)

    monkeypatch.setattr(publisher_mod, "KvEventPublisher", FakeKvEventPublisher)
    monkeypatch.setattr(publisher_mod, "get_local_ip_auto", lambda: "127.0.0.1")
    monkeypatch.setattr(
        publisher_mod,
        "ZmqEventPublisher",
        SimpleNamespace(
            offset_endpoint_port=staticmethod(
                lambda base_ep, dp_rank: f"tcp://*:{5557 + dp_rank}"
            )
        ),
    )
    monkeypatch.setattr(
        publisher_mod,
        "format_zmq_endpoint",
        lambda endpoint, ip_address: endpoint.replace("*", ip_address),
    )

    server_args = SimpleNamespace(
        kv_events_config='{"endpoint": "tcp://*:5557"}',
        page_size=16,
        dcp_size=2,
        dp_size=8,
        enable_dp_attention=True,
        nnodes=2,
        node_rank=1,
    )
    config = SimpleNamespace(
        server_args=server_args,
        dynamo_args=SimpleNamespace(
            enable_local_indexer=True,
            kv_state_endpoint=None,
            use_kv_events=True,
        ),
    )
    publisher = DynamoSglangPublisher(
        engine=SimpleNamespace(),
        config=config,
        generate_endpoint=SimpleNamespace(),
        component_gauges=SimpleNamespace(),
        kv_worker_id=1234,
    )

    publishers = publisher.init_kv_event_publish()

    assert len(publishers) == 4
    assert [call["dp_rank"] for call in calls] == [4, 5, 6, 7]
    assert {call["worker_id"] for call in calls} == {1234}
    assert {call["kv_block_size"] for call in calls} == {32}


@pytest.mark.parametrize("engine_owned", [False, True])
def test_init_kv_event_publish_passes_engine_owned_mm_identity(
    monkeypatch, engine_owned
):
    calls = []

    class FakeKvEventPublisher:
        def __init__(self, **kwargs):
            calls.append(kwargs)

    monkeypatch.setattr(publisher_mod, "KvEventPublisher", FakeKvEventPublisher)
    monkeypatch.setattr(
        publisher_mod, "sglang_has_wide_mm_pad_values", lambda: engine_owned
    )
    monkeypatch.setattr(publisher_mod, "get_local_ip_auto", lambda: "127.0.0.1")
    monkeypatch.setattr(
        publisher_mod,
        "ZmqEventPublisher",
        SimpleNamespace(
            offset_endpoint_port=staticmethod(
                lambda base_ep, dp_rank: f"tcp://*:{5557 + dp_rank}"
            )
        ),
    )
    monkeypatch.setattr(
        publisher_mod,
        "format_zmq_endpoint",
        lambda endpoint, ip_address: endpoint.replace("*", ip_address),
    )
    # A non-leader node skips the scheduler metrics sockets.
    server_args = SimpleNamespace(
        kv_events_config='{"endpoint": "tcp://*:5557"}',
        page_size=16,
        dp_size=4,
        enable_dp_attention=True,
        nnodes=2,
        node_rank=1,
    )
    config = SimpleNamespace(
        server_args=server_args,
        dynamo_args=SimpleNamespace(
            enable_local_indexer=True,
            kv_state_endpoint=None,
            use_kv_events=True,
        ),
    )
    publisher = DynamoSglangPublisher(
        engine=SimpleNamespace(),
        config=config,
        generate_endpoint=SimpleNamespace(),
        component_gauges=SimpleNamespace(),
        kv_worker_id=1234,
    )

    publisher.init_kv_event_publish()

    assert len(calls) == 2
    assert [call["engine_owned_mm_identity"] for call in calls] == [engine_owned] * 2
    assert [call["idempotent_stores"] for call in calls] == [True] * 2


def test_init_kv_event_publish_subscribes_to_every_pure_dp_replica(monkeypatch):
    calls = []

    class FakeKvEventPublisher:
        def __init__(self, **kwargs):
            calls.append(kwargs)

        def shutdown(self):
            pass

    monkeypatch.setattr(publisher_mod, "KvEventPublisher", FakeKvEventPublisher)
    monkeypatch.setattr(
        publisher_mod,
        "get_zmq_socket",
        lambda *args, **kwargs: SimpleNamespace(close=lambda linger=0: None),
    )
    monkeypatch.setattr(publisher_mod, "get_local_ip_auto", lambda: "127.0.0.1")
    monkeypatch.setattr(
        publisher_mod,
        "ZmqEventPublisher",
        SimpleNamespace(
            offset_endpoint_port=staticmethod(
                lambda base_ep, dp_rank: f"tcp://*:{5557 + dp_rank}"
            )
        ),
    )

    server_args = SimpleNamespace(
        kv_events_config='{"endpoint": "tcp://*:5557"}',
        page_size=16,
        dcp_size=1,
        dp_size=4,
        enable_dp_attention=False,
        nnodes=1,
        node_rank=0,
    )
    config = SimpleNamespace(
        server_args=server_args,
        dynamo_args=SimpleNamespace(
            enable_local_indexer=False,
            kv_state_endpoint=None,
            use_kv_events=True,
        ),
    )
    publisher = DynamoSglangPublisher(
        engine=SimpleNamespace(
            port_args=SimpleNamespace(metrics_ipc_name="ipc://metrics", instance_id="")
        ),
        config=config,
        generate_endpoint=SimpleNamespace(),
        component_gauges=SimpleNamespace(),
    )

    publishers = publisher.init_kv_event_publish()

    assert len(publishers) == 4
    assert [call["dp_rank"] for call in calls] == [0, 1, 2, 3]
    assert [call["zmq_endpoint"] for call in calls] == [
        "tcp://127.0.0.1:5557",
        "tcp://127.0.0.1:5558",
        "tcp://127.0.0.1:5559",
        "tcp://127.0.0.1:5560",
    ]
    publisher.cleanup()


@pytest.mark.parametrize(
    ("layout", "expected_ranks"),
    [
        ({"dp_size": 4}, [0, 1, 2, 3]),
        # A scale joiner's one-rank group must still relay its own rank.
        ({"ep_join_mode": "scale", "nnodes": 2, "node_rank": 1}, [0]),
    ],
    ids=["pure-dp", "elastic-ep-scale-joiner"],
)
def test_init_fpm_relay_follows_local_dp_rank_bounds(
    monkeypatch, layout, expected_ranks
):
    relayed = []

    class FakeFpmEventRelay:
        def __init__(self, *, endpoint, zmq_endpoint, worker_id):
            assert worker_id is None
            relayed.append(zmq_endpoint)

    monkeypatch.setattr("dynamo.llm.FpmEventRelay", FakeFpmEventRelay, raising=False)
    server_args = SimpleNamespace(
        forward_pass_metrics_ipc_name="ipc:///tmp/fpm",
        dp_size=1,
        nnodes=1,
        node_rank=0,
    )
    for key, value in layout.items():
        setattr(server_args, key, value)
    publisher = DynamoSglangPublisher(
        engine=SimpleNamespace(
            port_args=SimpleNamespace(metrics_ipc_name="ipc://metrics", instance_id="")
        ),
        config=SimpleNamespace(
            server_args=server_args,
            dynamo_args=SimpleNamespace(
                enable_local_indexer=False,
                kv_state_endpoint=None,
                use_kv_events=False,
            ),
        ),
        generate_endpoint=SimpleNamespace(),
        component_gauges=SimpleNamespace(),
    )

    relays = publisher.init_fpm_relay()

    assert len(relays) == len(expected_ranks)
    assert relayed == [f"ipc:///tmp/fpm.{rank}" for rank in expected_ranks]


@pytest.mark.parametrize("child_index, expected", [("0", ["77", "77"]), ("1", [])])
def test_gateway_child_zero_alone_relays_fpm_under_its_identity(
    monkeypatch, child_index, expected
):
    """The leader stamps the shared schedulers' FPM with its own identity, which
    no gateway child registers: child 0 re-stamps it, its siblings relay none."""
    monkeypatch.setenv("DYN_SGLANG_GATEWAY_PARENT_PID", "4242")
    monkeypatch.setenv("DYN_SGLANG_GATEWAY_CHILD_INDEX", child_index)
    relayed = []

    class FakeFpmEventRelay:
        def __init__(self, *, endpoint, zmq_endpoint, worker_id):
            relayed.append(worker_id)

    monkeypatch.setattr("dynamo.llm.FpmEventRelay", FakeFpmEventRelay, raising=False)
    server_args = SimpleNamespace(
        forward_pass_metrics_ipc_name="ipc:///tmp/fpm",
        dp_size=2,
        enable_dp_attention=False,
        nnodes=1,
        node_rank=0,
    )
    publisher = DynamoSglangPublisher.__new__(DynamoSglangPublisher)
    publisher.server_args = server_args
    publisher.generate_endpoint = SimpleNamespace(connection_id=lambda: 77)
    publisher.dynamo_args = SimpleNamespace()

    publisher.init_fpm_relay()

    assert relayed == expected


def test_init_kv_event_publish_uses_effective_kv_event_setting():
    server_args = SimpleNamespace(
        kv_events_config='{"publisher": "null", "endpoint": "tcp://*:5557"}',
        node_rank=1,
    )
    config = SimpleNamespace(
        server_args=server_args,
        dynamo_args=SimpleNamespace(use_kv_events=False),
    )
    publisher = DynamoSglangPublisher(
        engine=SimpleNamespace(),
        config=config,
        generate_endpoint=SimpleNamespace(),
        component_gauges=SimpleNamespace(),
    )

    assert publisher.init_kv_event_publish() == []


def test_init_kv_event_publish_allows_zero_worker_id_override(monkeypatch):
    calls = []

    class FakeKvEventPublisher:
        def __init__(self, **kwargs):
            calls.append(kwargs)

        def shutdown(self):
            pass

    monkeypatch.setattr(publisher_mod, "KvEventPublisher", FakeKvEventPublisher)
    monkeypatch.setattr(
        publisher_mod,
        "get_zmq_socket",
        lambda *args, **kwargs: SimpleNamespace(close=lambda linger=0: None),
    )
    monkeypatch.setattr(publisher_mod, "get_local_ip_auto", lambda: "127.0.0.1")
    monkeypatch.setattr(
        publisher_mod,
        "ZmqEventPublisher",
        SimpleNamespace(
            offset_endpoint_port=staticmethod(lambda base_ep, dp_rank: "tcp://*:5557")
        ),
    )
    monkeypatch.setattr(
        publisher_mod,
        "format_zmq_endpoint",
        lambda endpoint, ip_address: endpoint.replace("*", ip_address),
    )

    server_args = SimpleNamespace(
        kv_events_config='{"endpoint": "tcp://*:5557"}',
        page_size=16,
        dp_size=1,
        enable_dp_attention=False,
        nnodes=1,
        node_rank=0,
    )
    config = SimpleNamespace(
        server_args=server_args,
        dynamo_args=SimpleNamespace(
            enable_local_indexer=True,
            kv_state_endpoint=None,
            use_kv_events=True,
        ),
    )
    publisher = DynamoSglangPublisher(
        engine=SimpleNamespace(
            port_args=SimpleNamespace(metrics_ipc_name="ipc://metrics", instance_id="")
        ),
        config=config,
        generate_endpoint=SimpleNamespace(),
        component_gauges=SimpleNamespace(),
        kv_worker_id=0,
    )

    publisher.init_kv_event_publish()

    assert calls[0]["worker_id"] == 0
    publisher.cleanup()


def _scheduler_entry(server_args, port_args, gpu_id, tp_rank, pp_rank, dp_rank):
    """Stands in for SGLang's ``run_scheduler_process`` signature."""


@pytest.mark.timeout(5)
@pytest.mark.asyncio
async def test_every_pure_dp_scheduler_reaches_the_metrics_socket(
    monkeypatch, tmp_path
):
    """SGLang gives each pure-DP scheduler a fresh ``metrics_ipc_name`` and keeps
    only ``instance_id``; the scheduler wrapper must make every rank's metrics
    reach the PULL socket the publisher binds from the parent ``port_args``."""
    monkeypatch.setattr(sglang_compat, "sglang_resolved_view", None)
    instance_id = uuid.uuid4().hex[:12]
    server_args = SimpleNamespace(
        dp_size=2, enable_dp_attention=False, nnodes=1, node_rank=0, page_size=16
    )
    parent = SimpleNamespace(
        metrics_ipc_name=f"ipc://{tmp_path}/parent", instance_id=instance_id
    )
    publisher = DynamoSglangPublisher(
        engine=SimpleNamespace(port_args=parent),
        config=SimpleNamespace(server_args=server_args, dynamo_args=SimpleNamespace()),
        generate_endpoint=SimpleNamespace(),
        component_gauges=SimpleNamespace(),
    )
    ctx = zmq.Context()
    pushes = []
    try:
        for dp_rank in (0, 1):
            port_args = SimpleNamespace(
                metrics_ipc_name=f"ipc://{tmp_path}/rank-{dp_rank}",
                instance_id=instance_id,
            )
            _share_scheduler_metrics_ipc_name(
                _scheduler_entry, (server_args, port_args, 0, 0, 0, dp_rank), {}
            )
            push = ctx.socket(zmq.PUSH)
            push.setsockopt(zmq.LINGER, 0)
            push.connect(port_args.metrics_ipc_name)
            push.send_pyobj(SimpleNamespace(data_parallel_rank=dp_rank))
            pushes.append(push)

        received = [
            await asyncio.wait_for(publisher._sock.recv_pyobj(), timeout=2)
            for _ in range(2)
        ]
        assert sorted(m.data_parallel_rank for m in received) == [0, 1]
    finally:
        for push in pushes:
            push.close()
        ctx.term()
        publisher.cleanup()


# ---- per-worker metric gating (embedding vs chat) ----


@pytest.mark.asyncio
@pytest.mark.parametrize("role", ["embedding_worker", "rerank_worker"])
async def test_setup_sgl_metrics_skips_chat_pipeline_for_pooling_worker(
    monkeypatch, role
):
    """``setup_sgl_metrics`` short-circuits for embedding workers.

    Chat-shaped collectors (``sglang:*`` multiproc metrics, the Dynamo
    ``LLMBackendMetrics`` gauges, ``DynamoSglangPublisher`` itself with
    its KV-events / FPM relay wiring) emit zeros forever on a pooling
    engine. Verify they are not constructed when
    ``config.dynamo_args.embedding_worker`` is True, while preserving
    the ``(publisher, task, metrics_labels)`` return shape so the
    embedding init path can keep its uniform cleanup.
    """
    calls: dict[str, int] = {}

    def _track(name):
        def _wrapped(*_a, **_kw):
            calls[name] = calls.get(name, 0) + 1
            raise AssertionError(
                f"setup_sgl_metrics should not call {name} on the embedding-worker path"
            )

        return _wrapped

    monkeypatch.setattr(
        publisher_mod, "setup_prometheus_registry", _track("setup_prometheus_registry")
    )
    monkeypatch.setattr(
        publisher_mod,
        "register_engine_metrics_callback",
        _track("register_engine_metrics_callback"),
    )
    monkeypatch.setattr(publisher_mod, "LLMBackendMetrics", _track("LLMBackendMetrics"))
    monkeypatch.setattr(
        publisher_mod, "DynamoSglangPublisher", _track("DynamoSglangPublisher")
    )

    engine = SimpleNamespace(
        server_args=SimpleNamespace(
            served_model_name="Qwen/Qwen3-Embedding-4B",
            enable_metrics=True,  # would normally enable chat-shaped sglang:* metrics
            node_rank=0,
        )
    )
    config = SimpleNamespace(
        dynamo_args=SimpleNamespace(**{role: True}),
        server_args=engine.server_args,
    )
    generate_endpoint = SimpleNamespace()

    publisher, task, metrics_labels = await setup_sgl_metrics(
        engine, config, generate_endpoint
    )

    try:
        assert publisher is None
        assert metrics_labels == [("model", "Qwen/Qwen3-Embedding-4B")]
        assert isinstance(task, asyncio.Task)
        # Task is intentionally a never-completing waiter so callers can
        # ``cancel()`` + ``await`` uniformly in their finally blocks.
        assert not task.done()
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    # Hard assertion: NONE of the chat-shaped constructors fired.
    assert calls == {}


@pytest.mark.parametrize(
    ("layout", "fpm_relay_setups"),
    [
        ({"node_rank": 0}, 1),
        ({"attn_dp_size": 8, "nnodes": 2, "node_rank": 1}, 0),
        ({"nnodes": 2, "node_rank": 1}, 1),
    ],
    ids=["leader", "attn-dp-non-leader", "tp-only-non-leader"],
)
@pytest.mark.asyncio
async def test_setup_sgl_metrics_returns_publisher_for_chat_worker(
    monkeypatch, layout, fpm_relay_setups
):
    """The chat-worker path still constructs the publisher.

    Sibling to the embedding-worker test above: gives confidence the
    gating doesn't accidentally short-circuit the default code path.
    An attention-DP non-leader node starts its FPM relays later, under the
    leader's worker id.
    """
    constructed: dict[str, int] = {}

    def _count(name):
        def _wrapped(*_a, **_kw):
            constructed[name] = constructed.get(name, 0) + 1
            return SimpleNamespace()

        return _wrapped

    monkeypatch.setattr(
        publisher_mod, "setup_prometheus_registry", _count("setup_prometheus_registry")
    )
    monkeypatch.setattr(
        publisher_mod,
        "register_engine_metrics_callback",
        _count("register_engine_metrics_callback"),
    )
    monkeypatch.setattr(publisher_mod, "LLMBackendMetrics", _count("LLMBackendMetrics"))

    # Replace the publisher constructor with one that returns a stub whose
    # methods exist but no-op, so we can keep the test free of real ZMQ / NATS.
    class _StubPublisher:
        def __init__(self, *_a, **_kw):
            constructed["DynamoSglangPublisher"] = (
                constructed.get("DynamoSglangPublisher", 0) + 1
            )
            self.metrics_publisher = SimpleNamespace(
                create_endpoint=lambda _ep: _async_noop()
            )

        def init_engine_metrics_publish(self):
            pass

        def init_kv_event_publish(self):
            pass

        init_fpm_relay = _count("init_fpm_relay")

        async def run(self):
            await asyncio.Event().wait()

    async def _async_noop():
        return None

    monkeypatch.setattr(publisher_mod, "DynamoSglangPublisher", _StubPublisher)

    engine = SimpleNamespace(
        server_args=SimpleNamespace(
            served_model_name="Qwen/Qwen3-0.6B",
            enable_metrics=False,  # skip setup_prometheus_registry but still run chat path
            **layout,
        )
    )
    config = SimpleNamespace(
        dynamo_args=SimpleNamespace(
            embedding_worker=False,
            component="sglang-decode",
            use_kv_events=False,
        ),
        server_args=engine.server_args,
    )
    generate_endpoint = SimpleNamespace()

    publisher, task, _labels = await setup_sgl_metrics(
        engine, config, generate_endpoint
    )

    try:
        assert publisher is not None
        # All three chat-shaped constructors fired.
        assert constructed.get("register_engine_metrics_callback", 0) == 1
        assert constructed.get("LLMBackendMetrics", 0) == 1
        assert constructed.get("DynamoSglangPublisher", 0) == 1
        assert constructed.get("init_fpm_relay", 0) == fpm_relay_setups
        # setup_prometheus_registry was gated off by enable_metrics=False.
        assert "setup_prometheus_registry" not in constructed
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


def _publisher_with_sockets(sock, fanout, owner, stop_after_publish):
    """A DynamoSglangPublisher with only what run() touches, no engine or runtime."""
    pub = publisher_mod.DynamoSglangPublisher.__new__(
        publisher_mod.DynamoSglangPublisher
    )
    pub._sock, pub._fanout = sock, fanout
    pub._publishes_engine_gauges = owner
    pub._running = True
    pub.dp_rank = 0
    pub.server_args = SimpleNamespace(page_size=1)
    published = []

    def publish(dp_rank, kv_used_blocks):
        published.append((dp_rank, kv_used_blocks))
        if stop_after_publish:
            pub._running = False

    pub.metrics_publisher = SimpleNamespace(publish=publish)
    pub.component_gauges = Mock()
    return pub, published


@pytest.mark.asyncio
async def test_metrics_fanout_reaches_sibling_gateways(tmp_path, monkeypatch):
    import zmq
    import zmq.asyncio

    monkeypatch.setattr(
        publisher_mod, "kv_metrics_block_values", lambda metrics, page_size: (7, 100)
    )
    metrics_ep = f"ipc://{tmp_path}/metrics"
    fanout_ep = f"ipc://{tmp_path}/fanout"
    ctx = zmq.asyncio.Context()
    sockets = []
    try:
        owner_sock, fanout = publisher_mod._open_metrics_sockets(
            ctx, metrics_ep, fanout_ep, owner=True
        )
        sockets += [owner_sock, fanout]
        assert fanout is not None
        sibling_sock, sibling_fanout = publisher_mod._open_metrics_sockets(
            ctx, metrics_ep, fanout_ep, owner=False
        )
        sockets.append(sibling_sock)
        assert sibling_fanout is None
        await asyncio.sleep(0.3)  # PUB/SUB slow joiner

        owner, owner_published = _publisher_with_sockets(
            owner_sock, fanout, owner=True, stop_after_publish=True
        )
        sibling, sibling_published = _publisher_with_sockets(
            sibling_sock, None, owner=False, stop_after_publish=True
        )

        scheduler = ctx.socket(zmq.PUSH)
        sockets.append(scheduler)
        scheduler.connect(metrics_ep)
        kv_metrics = SimpleNamespace(data_parallel_rank=3, gpu_cache_usage_perc=0.5)
        await asyncio.wait_for(scheduler.send_pyobj(kv_metrics), 5)

        # The owner's run() consumes the scheduler message and relays it; the
        # sibling's run() must see it through the fan-out with no other source.
        await asyncio.wait_for(asyncio.gather(owner.run(), sibling.run()), 10)

        assert owner_published == [(3, 7)]
        assert sibling_published == [(3, 7)]
        owner.component_gauges.set_total_blocks.assert_called_once_with("3", 100)
        sibling.component_gauges.set_total_blocks.assert_not_called()

        with pytest.raises(ValueError, match="fan-out"):
            publisher_mod._open_metrics_sockets(ctx, metrics_ep, None, owner=False)
    finally:
        for s in sockets:
            if s is not None:
                s.close(linger=0)
        ctx.term()


@pytest.mark.timeout(5)
@pytest.mark.asyncio
async def test_cancel_metrics_task_waits_for_a_real_shaped_task():
    """The real metrics tasks (publisher.run, _idle) park on a single await and
    unwind with no further awaits after cancel(). Cancelling one must leave it
    done and cancelled, and must not raise at the caller."""

    started = asyncio.Event()

    async def metrics_loop():
        started.set()
        await asyncio.Event().wait()

    metrics_task = asyncio.create_task(metrics_loop())
    await started.wait()

    await cancel_metrics_task(metrics_task)

    assert metrics_task.done()
    assert metrics_task.cancelled()


@pytest.mark.timeout(5)
@pytest.mark.asyncio
async def test_cancel_metrics_task_propagates_a_real_failure():
    """A non-cancellation failure inside the metrics task still surfaces."""

    started = asyncio.Event()

    async def metrics_loop():
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            raise RuntimeError("zmq close blew up") from None

    metrics_task = asyncio.create_task(metrics_loop())
    await started.wait()

    with pytest.raises(RuntimeError, match="zmq close blew up"):
        await cancel_metrics_task(metrics_task)


@pytest.mark.timeout(5)
@pytest.mark.asyncio
async def test_cancel_metrics_task_propagates_a_caller_cancellation():
    """A cancellation aimed at the caller while it is suspended inside
    cancel_metrics_task must reach the caller."""

    started = asyncio.Event()
    unwinding = asyncio.Event()
    release_unwind = asyncio.Event()

    async def metrics_loop():
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            unwinding.set()
            await release_unwind.wait()
            raise

    metrics_task = asyncio.create_task(metrics_loop())
    await started.wait()

    outer = asyncio.create_task(cancel_metrics_task(metrics_task))
    await unwinding.wait()
    outer.cancel()
    release_unwind.set()

    with pytest.raises(asyncio.CancelledError):
        await outer

    with pytest.raises(asyncio.CancelledError):
        await metrics_task


@pytest.mark.timeout(5)
@pytest.mark.asyncio
async def test_run_to_completion_finishes_the_body_when_the_caller_is_cancelled():
    """The whole point: a cancellation aimed at the caller must not truncate
    the teardown body, and must be reported rather than raised."""
    started = asyncio.Event()
    release = asyncio.Event()
    steps = []

    async def body():
        steps.append("first")
        started.set()
        await release.wait()
        steps.append("second")

    result = {}

    async def caller():
        result["cancelled"] = await run_to_completion(body())
        steps.append("caller.observed")

    outer = asyncio.create_task(caller())
    await started.wait()
    outer.cancel()
    release.set()

    await outer

    assert result["cancelled"] is True
    assert steps == ["first", "second", "caller.observed"]


@pytest.mark.timeout(5)
@pytest.mark.asyncio
async def test_run_to_completion_propagates_a_body_failure():
    """A teardown step blowing up is a real error and must not be swallowed."""

    async def body():
        raise RuntimeError("cleanup blew up")

    with pytest.raises(RuntimeError, match="cleanup blew up"):
        await run_to_completion(body())


@pytest.mark.timeout(5)
@pytest.mark.asyncio
async def test_run_to_completion_warns_under_repeated_cancellation(monkeypatch, caplog):
    """A caller cancelling faster than the warn interval must still get the
    "teardown is taking a while" warning."""
    release = asyncio.Event()
    ticked = asyncio.Event()
    now = [0.0]

    def fake_monotonic():
        ticked.set()
        return now[0]

    monkeypatch.setattr(publisher_mod, "_TEARDOWN_WARN_INTERVAL_S", 10.0)
    monkeypatch.setattr(publisher_mod, "monotonic", fake_monotonic)

    outer = asyncio.create_task(run_to_completion(release.wait()))
    # Each cancel lands under the 10s interval; only the elapsed total crosses it.
    for t in (6.0, 12.0):
        await ticked.wait()
        ticked.clear()
        now[0] = t
        outer.cancel()
    await ticked.wait()
    release.set()

    assert await outer is True
    assert "Worker teardown still running" in caplog.text


@pytest.mark.timeout(5)
@pytest.mark.asyncio
async def test_finish_worker_teardown_continues_after_metrics_task_failure():
    """A metrics task that fails (not just cancels) during teardown -- e.g. a
    real ZMQ error -- must not skip cleanup() and run_deferred_handlers(), and
    must still surface once they have run."""

    started = asyncio.Event()

    async def failing_metrics_loop():
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            raise RuntimeError("zmq close blew up") from None

    metrics_task = asyncio.create_task(failing_metrics_loop())
    await started.wait()

    steps = []

    def cleanup():
        steps.append("cleanup")

    async def run_deferred_handlers():
        steps.append("run_deferred_handlers")

    with pytest.raises(RuntimeError, match="zmq close blew up"):
        await finish_worker_teardown(metrics_task, cleanup, run_deferred_handlers)

    assert steps == ["cleanup", "run_deferred_handlers"]
