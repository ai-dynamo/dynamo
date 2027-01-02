# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve KV publisher addresses independently of the configured scheduler."""

import queue
from importlib.metadata import entry_points
from types import SimpleNamespace

import pytest
from vllm.v1.engine import EngineCoreRequestType
from vllm.v1.engine.core import EngineCore, EngineCoreProc, EngineShutdownState

from dynamo.vllm import engine_core_extension

pytestmark = [
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.core,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]


def _engine(config):
    return SimpleNamespace(
        scheduler=SimpleNamespace(get_kv_event_publisher_config=lambda: config),
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(data_parallel_rank=0, data_parallel_index=7)
        ),
    )


def test_installed_plugin_dispatches_with_the_default_scheduler(monkeypatch):
    (plugin,) = entry_points(
        group="vllm.general_plugins", name="dynamo_kv_event_sources"
    )
    assert plugin.load() is engine_core_extension.install_kv_event_source_utility
    monkeypatch.setattr(EngineCore, "get_dynamo_kv_event_source", None, raising=False)
    plugin.load()()
    first_install = EngineCore.get_dynamo_kv_event_source
    plugin.load()()
    assert EngineCore.get_dynamo_kv_event_source is first_install

    stub = _engine(SimpleNamespace(publisher="zmq", endpoint="tcp://remote:6607"))
    engine = object.__new__(EngineCoreProc)
    engine.scheduler = stub.scheduler
    engine.vllm_config = stub.vllm_config
    engine.shutdown_state = EngineShutdownState.RUNNING
    engine.output_queue = queue.Queue()

    engine._handle_client_request(
        EngineCoreRequestType.UTILITY, (0, 1, "get_dynamo_kv_event_source", ())
    )
    _, outputs = engine.output_queue.get_nowait()
    assert outputs.utility_output.failure_message is None
    assert outputs.utility_output.result.result == (7, "tcp://remote:6607")


@pytest.mark.parametrize(
    ("endpoint", "node_ip", "expected"),
    [
        ("tcp://*:6607", "10.0.0.7", "tcp://10.0.0.7:6607"),
        ("tcp://0.0.0.0:7707", "10.0.0.7", "tcp://10.0.0.7:7707"),
        ("tcp://[::]:8807", "2001:db8::7", "tcp://[2001:db8::7]:8807"),
        ("tcp://remote:9907", None, "tcp://remote:9907"),
        ("ipc:///tmp/kv-events", None, "ipc:///tmp/kv-events"),
    ],
)
def test_kv_source_preserves_the_bound_port(monkeypatch, endpoint, node_ip, expected):
    def node_address():
        assert node_ip is not None, "explicit publisher hosts must be preserved"
        return node_ip

    monkeypatch.setattr(engine_core_extension, "get_ip", node_address)
    engine = _engine(SimpleNamespace(publisher="zmq", endpoint=endpoint))

    assert engine_core_extension.get_dynamo_kv_event_source(engine) == (7, expected)


@pytest.mark.parametrize("node_ip", ["", "*", "0.0.0.0", "::"])
def test_kv_source_rejects_an_unknown_node_address(monkeypatch, node_ip):
    monkeypatch.setattr(engine_core_extension, "get_ip", lambda: node_ip)
    engine = _engine(SimpleNamespace(publisher="zmq", endpoint="tcp://*:6607"))

    with pytest.raises(RuntimeError, match="reachable node IP"):
        engine_core_extension.get_dynamo_kv_event_source(engine)


@pytest.mark.parametrize("config", [None, SimpleNamespace(publisher="null")])
def test_kv_source_requires_a_live_zmq_publisher(config):
    with pytest.raises(RuntimeError, match="no ZMQ KV event publisher"):
        engine_core_extension.get_dynamo_kv_event_source(_engine(config))
