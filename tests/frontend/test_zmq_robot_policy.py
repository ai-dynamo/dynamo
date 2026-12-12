# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End to end: a ZMQ client reaches a mock gRPC policy scheduler through the frontend.

The frontend runs the experimental ZMQ input (``--zmq-endpoint``) in direct mode with
the ``policy-scheduler`` backend. A DEALER client's session goes through the frontend's
router to a ``PolicyReplica``, which calls the mock ``robotics.scheduler.v1`` scheduler
over gRPC. The HTTP system routes stay on ``--http-port``.
"""

from __future__ import annotations

import time
from concurrent import futures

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

POLICY = "mock-policy"
METADATA = msgpack.packb({"policy": POLICY})


def _varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _encode(fields: list[tuple[int, int | bytes]]) -> bytes:
    """Encode protobuf fields: ints as varints, bytes as length-delimited."""
    out = bytearray()
    for number, value in fields:
        if isinstance(value, int):
            out += _varint(number << 3) + _varint(value)
        else:
            out += _varint(number << 3 | 2) + _varint(len(value)) + value
    return bytes(out)


def _decode(data: bytes) -> dict[int, int | bytes]:
    """Decode the varint and length-delimited fields of a protobuf message."""
    fields: dict[int, int | bytes] = {}
    pos = 0

    def varint() -> int:
        nonlocal pos
        value = shift = 0
        while True:
            byte = data[pos]
            pos += 1
            value |= (byte & 0x7F) << shift
            shift += 7
            if not byte & 0x80:
                return value

    while pos < len(data):
        key = varint()
        if key & 7 == 0:
            fields[key >> 3] = varint()
        elif key & 7 == 2:
            length = varint()
            fields[key >> 3] = data[pos : pos + length]
            pos += length
        else:
            raise AssertionError(f"unexpected wire type {key & 7}")
    return fields


@pytest.fixture
def mock_scheduler():
    """A ``robotics.scheduler.v1.PolicyScheduler`` that answers each tick.

    Messages are hand-encoded against ``lib/backends/robot-policy/proto/policy.proto``
    so the test needs no generated stubs.
    """
    import grpc

    observations: list[dict[int, int | bytes]] = []

    def describe(_request: bytes, _context) -> bytes:
        # PolicyInfo: model = 1, metadata = 2, max_batch = 4.
        return _encode([(1, POLICY.encode()), (2, METADATA), (4, 1)])

    def predict(request: bytes, _context) -> bytes:
        # Observation: request_id = 1, tick = 4, observation = 6.
        observation = _decode(request)
        observations.append(observation)
        action = msgpack.packb({"tick": observation.get(4, 0), "actions": [0.1, 0.2]})
        # Prediction: request_id = 1, action = 2.
        return _encode([(1, observation.get(1, b"")), (2, action)])

    def unary(handler):
        return grpc.unary_unary_rpc_method_handler(
            handler,
            request_deserializer=lambda data: data,
            response_serializer=lambda data: data,
        )

    service = grpc.method_handlers_generic_handler(
        "robotics.scheduler.v1.PolicyScheduler",
        {"Describe": unary(describe), "Predict": unary(predict)},
    )
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    server.add_generic_rpc_handlers((service,))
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
            assert [o.get(4, 0) for o in observations] == [0, 1, 2]
            assert msgpack.unpackb(observations[0][6]) == {"state": [0, 1]}

            socket.send_multipart([b"close", (1000).to_bytes(2, "big") + b"done"])
        finally:
            socket.close()

        health = requests.get(f"http://127.0.0.1:{http_port}/health", timeout=5)
        assert health.status_code == 200, health.text
        metrics = requests.get(f"http://127.0.0.1:{http_port}/metrics", timeout=5)
        assert metrics.status_code == 200
