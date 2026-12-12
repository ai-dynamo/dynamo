# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import contextlib
import uuid

import pytest

from dynamo._core import DecodeRejectedBeforeKvReceiver, InvalidArgument, RouterMode

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.integration,
]


async def _generate(request, context):
    assert dict(context.metadata.items()) == request.get("expected_metadata", {})
    if request["kind"] == "error":
        raise ValueError("direct adapter test error")
    if request["kind"] == "decode-failure":
        error_type = (
            DecodeRejectedBeforeKvReceiver if request["explicit"] else InvalidArgument
        )
        raise error_type("invalid sampling options")
    if request["kind"] == "malformed":
        yield object()
        return
    if request["kind"] == "explicit-none":
        yield {
            "_dynamo_annotated": True,
            "data": {"nested": {"value": 42}},
            "id": None,
            "event": None,
            "comment": None,
            "error": None,
        }
        return
    if request["kind"] == "reused-mutable":
        shared = {"sequence": 0}
        for sequence in range(64):
            shared["sequence"] = sequence
            yield shared
        return

    yield request["payload"]
    yield {
        "_dynamo_annotated": True,
        "data": {"annotated": request["payload"]},
        "id": "chunk-2",
        "event": "delta",
        "comment": ["direct", "python"],
    }


@pytest.fixture
async def request_plane_client(runtime, request):
    """A client of the test endpoint, in the indirect param's `RouterMode` if any."""
    endpoint = runtime.endpoint(f"direct-python-{uuid.uuid4().hex}.backend.generate")
    health_payload = {
        "kind": "normal",
        "payload": {"health": True},
        "expected_metadata": {},
    }
    server_task = asyncio.ensure_future(
        endpoint.serve_endpoint(_generate, health_check_payload=health_payload)
    )
    client = await endpoint.client(router_mode=getattr(request, "param", None))
    try:
        await client.wait_for_instances()
        yield client
    finally:
        server_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await server_task


@pytest.mark.asyncio
@pytest.mark.timeout(30)
@pytest.mark.parametrize("request_plane", ["tcp", "nats"], indirect=True)
@pytest.mark.parametrize("explicit", [False, True])
async def test_decode_rejection_preserves_invalid_argument(
    request_plane_client, explicit
):
    assert issubclass(DecodeRejectedBeforeKvReceiver, InvalidArgument)
    assert not isinstance(InvalidArgument("ordinary"), DecodeRejectedBeforeKvReceiver)

    stream = await request_plane_client.generate(
        {"kind": "decode-failure", "explicit": explicit}
    )
    with pytest.raises(InvalidArgument, match="^invalid sampling options$") as error:
        async for _ in stream:
            pass
    assert type(error.value) is InvalidArgument


@pytest.mark.asyncio
@pytest.mark.timeout(30)
@pytest.mark.parametrize("request_plane", ["tcp", "nats"], indirect=True)
async def test_client_instances_snapshot(request_plane, request_plane_client):
    """Client.instances() exposes the endpoint's instances with transport
    details on each request plane: "tcp" carries a "host:port/..." address,
    "nats" carries a "nats_tcp" subject address."""
    expected_kind = "nats_tcp" if request_plane == "nats" else "tcp"

    instances = request_plane_client.instances()
    assert {i.instance_id for i in instances} == set(
        request_plane_client.instance_ids()
    )
    for instance in instances:
        assert instance.namespace.startswith("direct-python-")
        assert instance.component == "backend"
        assert instance.endpoint == "generate"
        assert instance.device_type in (None, "cpu", "cuda")
        assert instance.transport.kind == expected_kind
        assert instance.transport.address  # populated on both planes


@pytest.mark.asyncio
@pytest.mark.timeout(30)
@pytest.mark.parametrize("request_plane", ["tcp"], indirect=True)
async def test_python_request_plane_plain_annotated_error_and_malformed_frames(
    request_plane_client,
):
    payload = {
        "text": "hello 中",
        "tokens": [1, 2, 65535],
        "nested": {"stream": True, "temperature": 0.25},
        "nullable": None,
    }
    request = {
        "kind": "normal",
        "payload": payload,
        "expected_metadata": {"trace": "adapter-test"},
    }

    from dynamo.runtime import Context

    context = Context()
    context.metadata["trace"] = "adapter-test"
    stream = await request_plane_client.generate(request, context=context)
    responses = [response async for response in stream]

    assert len(responses) == 2
    assert responses[0].data() == payload
    assert responses[1].data() == {"annotated": payload}
    assert responses[1].id() == "chunk-2"
    assert responses[1].event() == "delta"
    assert responses[1].comments() == ["direct", "python"]

    stream = await request_plane_client.generate(
        {"kind": "explicit-none", "expected_metadata": {}}
    )
    explicit_none_responses = [response async for response in stream]
    assert len(explicit_none_responses) == 1
    assert explicit_none_responses[0].data() == {"nested": {"value": 42}}
    assert explicit_none_responses[0].id() is None
    assert explicit_none_responses[0].event() is None
    assert explicit_none_responses[0].comments() is None

    stream = await request_plane_client.generate(
        {"kind": "reused-mutable", "expected_metadata": {}}
    )
    reused_mutable_responses = [response.data() async for response in stream]
    assert reused_mutable_responses == [
        {"sequence": sequence} for sequence in range(64)
    ]

    for kind, error_type, message in [
        # The handler's ValueError is classified InvalidRequest without a
        # public message: the stream boundary raises a typed InvalidArgument
        # with the generic label; the private diagnostic stays server-side.
        ("error", InvalidArgument, "Invalid request"),
        ("malformed", ValueError, "failed serializing Python response"),
    ]:
        stream = await request_plane_client.generate(
            {"kind": kind, "expected_metadata": {}}
        )
        with pytest.raises(error_type, match=message):
            async for _ in stream:
                pass


@pytest.mark.asyncio
@pytest.mark.timeout(30)
@pytest.mark.parametrize("request_plane", ["tcp"], indirect=True)
@pytest.mark.parametrize(
    "request_plane_client",
    [RouterMode.DeviceAwareWeighted],
    ids=["device_aware_weighted_router"],
    indirect=True,
)
async def test_every_client_routing_strategy(request_plane_client):
    """Each routing method shares one request bridge. Pin, per method, the context
    metadata, the annotated default, error mapping, and the `direct` destination.
    `device_aware_weighted` needs a client built in that router mode, which the
    other methods also serve."""
    from dynamo.runtime import Context

    client = request_plane_client
    instance_id = client.instance_ids()[0]
    payload = {"text": "hello", "tokens": [1, 2]}
    routes = {
        "round_robin": client.round_robin,
        "random": client.random,
        "device_aware_weighted": client.device_aware_weighted,
        "direct": lambda request, **kwargs: client.direct(
            request, instance_id, **kwargs
        ),
    }
    for name, route in routes.items():
        context = Context()
        context.metadata["route"] = name
        request = {
            "kind": "normal",
            "payload": payload,
            "expected_metadata": {"route": name},
        }
        responses = [
            response async for response in await route(request, context=context)
        ]
        assert [response.data() for response in responses] == [
            payload,
            {"annotated": payload},
        ], name

        request = {"kind": "normal", "payload": payload}
        for annotated in (False, None):
            responses = [
                response async for response in await route(request, annotated=annotated)
            ]
            assert responses == [payload, {"annotated": payload}], (name, annotated)

        stream = await route({"kind": "error"})
        with pytest.raises(InvalidArgument, match="Invalid request"):
            async for _ in stream:
                pass

    with pytest.raises(
        Exception, match=f"instance_id={instance_id + 1} not found"
    ) as exc_info:
        await client.direct({"kind": "normal", "payload": payload}, instance_id + 1)
    assert type(exc_info.value) is Exception

    # The request converts at the call, before anything is awaited.
    with pytest.raises(TypeError, match="unsupported type object"):
        client.round_robin(object())
