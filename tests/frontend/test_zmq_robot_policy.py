# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End to end: a ZMQ client reaches a mock gRPC policy scheduler through the frontend.

The frontend runs the experimental ZMQ input (``--zmq-endpoint``) in direct mode with
the ``policy-scheduler`` backend. A DEALER client's session goes through the frontend's
router to a ``PolicyReplica``, which calls the mock ``robotics.scheduler.v1`` scheduler
over gRPC. The HTTP system routes stay on ``--http-port``.
"""

from __future__ import annotations

import importlib
import sys
import time
from concurrent import futures
from pathlib import Path

import pytest
import requests
import zmq

from tests.utils.managed_process import DynamoFrontendProcess
from tests.utils.port_utils import ServicePorts

msgpack = pytest.importorskip("msgpack")

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.integration,
    pytest.mark.gpu_0,
]

PROTO = (
    Path(__file__).resolve().parents[2] / "lib/backends/robot-policy/proto/policy.proto"
)
POLICY = "mock-policy"
METADATA = msgpack.packb({"policy": POLICY})


def _scheduler_stubs(out_dir: Path):
    """Generate the scheduler's protobuf and gRPC modules into ``out_dir``."""
    from grpc_tools import protoc

    status = protoc.main(
        [
            "grpc_tools.protoc",
            f"-I{PROTO.parent}",
            f"--python_out={out_dir}",
            f"--grpc_python_out={out_dir}",
            str(PROTO),
        ]
    )
    assert status == 0, "protoc failed to compile policy.proto"
    sys.path.insert(0, str(out_dir))
    try:
        return importlib.import_module("policy_pb2"), importlib.import_module(
            "policy_pb2_grpc"
        )
    finally:
        sys.path.remove(str(out_dir))


@pytest.fixture
def mock_scheduler(tmp_path):
    """A gRPC policy scheduler that answers each observation with its own tick."""
    import grpc

    pb2, pb2_grpc = _scheduler_stubs(tmp_path)
    observations: list = []

    class Scheduler(pb2_grpc.PolicySchedulerServicer):
        def Describe(self, request, context):
            return pb2.PolicyInfo(model=POLICY, metadata=METADATA, max_batch=1)

        def Predict(self, request, context):
            observations.append(request)
            action = msgpack.packb({"tick": request.tick, "actions": [0.1, 0.2]})
            return pb2.Prediction(request_id=request.request_id, action=action)

    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    pb2_grpc.add_PolicySchedulerServicer_to_server(Scheduler(), server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    try:
        yield f"grpc://127.0.0.1:{port}", observations
    finally:
        server.stop(grace=None)


def _recv(socket: zmq.Socket) -> tuple[bytes, bytes]:
    kind, payload = socket.recv_multipart()
    return kind, payload


@pytest.mark.timeout(120)
def test_zmq_session_reaches_grpc_scheduler_through_router(
    request, monkeypatch, mock_scheduler, dynamo_dynamic_ports: ServicePorts
) -> None:
    engine_url, observations = mock_scheduler
    http_port = dynamo_dynamic_ports.frontend_port
    zmq_port = dynamo_dynamic_ports.system_ports[0]
    zmq_endpoint = f"tcp://127.0.0.1:{zmq_port}"
    # Direct mode needs no etcd or NATS; an ambient NATS_SERVER would require one.
    monkeypatch.delenv("NATS_SERVER", raising=False)

    with DynamoFrontendProcess(
        request,
        frontend_port=http_port,
        extra_args=[
            "--direct",
            "--direct-backend",
            "policy-scheduler",
            "--engine-url",
            engine_url,
            "--event-plane",
            "zmq",
            "--zmq-endpoint",
            zmq_endpoint,
        ],
    ):
        context = zmq.Context.instance()
        socket = context.socket(zmq.DEALER)
        socket.setsockopt(zmq.RCVTIMEO, 5_000)
        socket.setsockopt(zmq.LINGER, 0)
        socket.connect(zmq_endpoint)
        try:
            # Until the frontend has started and discovered the policy, an open is
            # refused with a close (or not answered while the socket is unbound).
            deadline = time.monotonic() + 60
            while True:
                socket.send_multipart([b"open", POLICY.encode()])
                try:
                    kind, payload = _recv(socket)
                except zmq.Again:
                    kind, payload = b"", b""
                if kind == b"binary":
                    break
                assert time.monotonic() < deadline, f"no session: {kind!r} {payload!r}"
                time.sleep(0.5)
            assert msgpack.unpackb(payload) == {"policy": POLICY}

            for tick in range(3):
                observation = msgpack.packb({"state": [tick, tick + 1]})
                socket.send_multipart([b"binary", observation])
                kind, payload = _recv(socket)
                assert kind == b"binary", payload
                assert msgpack.unpackb(payload) == {
                    "tick": tick,
                    "actions": [0.1, 0.2],
                }
            assert [o.tick for o in observations] == [0, 1, 2]
            assert msgpack.unpackb(observations[0].observation) == {"state": [0, 1]}

            socket.send_multipart([b"close", (1000).to_bytes(2, "big") + b"done"])
        finally:
            socket.close()

        health = requests.get(f"http://127.0.0.1:{http_port}/health", timeout=5)
        assert health.status_code == 200, health.text
        metrics = requests.get(f"http://127.0.0.1:{http_port}/metrics", timeout=5)
        assert metrics.status_code == 200
