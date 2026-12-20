# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The reference session protocol's client, against services each test scripts."""

import asyncio
import contextlib
import socket
import struct

import pytest

from dynamo.spec_decode_adapter.protocol import (
    SessionInvalid,
    SessionLost,
    SessionRefused,
)
from dynamo.spec_decode_adapter.tcp_client import TcpSessionClient

pytestmark = [pytest.mark.unit, pytest.mark.gpu_0, pytest.mark.pre_merge]

PROMPT = [1, 2, 3]
SAMPLING = {
    "sampling_options": {"temperature": 0.5, "seed": 7},
    "stop_conditions": {"max_tokens": 4},
}
OPEN_LINE = (
    b'{"version":2,"token_ids":[1,2,3],"temperature":0.5,"top_p":1.0,"top_k":0,'
    b'"seed":7,"max_output_tokens":4}\n'
)
FULL = b'{"error":"draft session capacity is occupied"}\n'


class Service:
    """A session service that runs ``script(reader, writer)`` on each connection, once it
    has read the open line."""

    def __init__(self, script):
        self.script = script
        #: The open lines received, with their newlines.
        self.lines: list[bytes] = []
        #: What each script returned.
        self.results: list = []
        self._tasks: set[asyncio.Task] = set()

    async def _serve(self, reader, writer):
        task = asyncio.current_task()
        self._tasks.add(task)
        try:
            self.lines.append(await reader.readline())
            self.results.append(await self.script(reader, writer))
        except (OSError, asyncio.CancelledError):
            pass
        finally:
            writer.close()


@contextlib.asynccontextmanager
async def _service(script, **client_args):
    service = Service(script)
    server = await asyncio.start_server(service._serve, "127.0.0.1", 0)
    host, port = server.sockets[0].getsockname()[:2]
    try:
        yield service, TcpSessionClient(host, port, **client_args)
    finally:
        server.close()
        for task in service._tasks:
            task.cancel()
        await asyncio.gather(*service._tasks, return_exceptions=True)
        await server.wait_closed()


async def _client_acts(reader) -> str:
    """What the client does next: "closed" (its side), "data" or "reset"."""
    try:
        data = await reader.read(4096)
    except ConnectionResetError:
        return "reset"
    return "data" if data else "closed"


def _reset(writer):
    writer.get_extra_info("socket").setsockopt(
        socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
    )
    writer.transport.abort()


def _send(writer, *lines: bytes):
    for line in lines:
        writer.write(line)


async def _open(client, draft_prefill=None, sampling=SAMPLING, **kwargs):
    return await asyncio.wait_for(
        client.open(PROMPT, sampling, draft_prefill, request_id="r1", **kwargs), 5
    )


def _run(loop, scenario):
    """Run ``scenario()`` on ``loop``: asyncio's own, or uvloop, which workers run on and
    whose socket view raises ``ValueError`` once a connection's socket is closed."""
    if loop == "uvloop":
        pytest.importorskip("uvloop").run(scenario())
    else:
        asyncio.run(scenario())


async def _released(reader, writer, *, prefilled_first=False):
    """Serve a session to its end: "prefilled", then "released" once the client closes."""
    _send(writer, b'{"ready":5}\n')
    if not prefilled_first:
        _send(writer, b'{"prefilled":5}\n')
    acted = await _client_acts(reader)
    if acted == "closed":
        if prefilled_first:
            _send(writer, b'{"prefilled":5}\n')
        _send(writer, b'{"released":5}\n')
        await writer.drain()
    return acted


async def test_a_session_is_opened_prefilled_and_released():
    async with _service(_released) as (service, client):
        session = await _open(client)
        assert session.descriptor == {"request_id": 5}
        await asyncio.wait_for(session.prefilled(), 5)
        lost = asyncio.ensure_future(session.lost())
        await asyncio.wait_for(session.close(), 5)
        await asyncio.sleep(0.05)
        assert not lost.done(), "a released session is never lost"
        lost.cancel()
    assert service.lines == [OPEN_LINE]
    assert service.results == ["closed"]


async def test_the_salt_and_the_producer_url_ride_in_the_open_line():
    async with _service(_released, send_cache_salts=True) as (service, client):
        assert client.separates_cache_salts
        session = await _open(
            client, draft_prefill="10.0.0.1:7000", cache_salt="dynamo-cache-salt:t"
        )
        await asyncio.wait_for(session.close(), 5)
    assert service.lines == [
        OPEN_LINE[:-2]
        + b',"producer_url":"10.0.0.1:7000","cache_salt":"dynamo-cache-salt:t"}\n'
    ]


async def test_the_descriptor_carries_the_draft_api_address():
    async with _service(_released, draft_api="10.0.0.2:9000") as (_, client):
        session = await _open(client)
        assert session.descriptor == {"request_id": 5, "draft_api": "10.0.0.2:9000"}
        await asyncio.wait_for(session.close(), 5)


@pytest.mark.parametrize(
    "draft_prefill, kwargs, sampling",
    [
        # The reference protocol takes a draft prefill server's address as a string.
        ({"host": "10.0.0.1"}, {}, SAMPLING),
        # No salt without the capability.
        (None, {"cache_salt": "dynamo-cache-salt:t"}, SAMPLING),
        # No session without a seed or max_tokens.
        (None, {}, {"stop_conditions": {"max_tokens": 4}}),
        (None, {}, {"sampling_options": {"seed": 7}}),
    ],
)
async def test_a_request_the_service_cannot_take_is_invalid_before_connecting(
    draft_prefill, kwargs, sampling
):
    async with _service(_released) as (service, client):
        with pytest.raises(SessionInvalid):
            await _open(client, draft_prefill, sampling, **kwargs)
    assert service.lines == []


@pytest.mark.parametrize(
    "reply, outcome",
    [
        (FULL, SessionRefused),
        # A close before any reply is "full" too.
        (b"", SessionRefused),
        (b'{"error":"the prompt is too long"}\n', SessionInvalid),
        (b'{"error":""}\n', SessionInvalid),
        (b'{"error":5}\n', SessionLost),
        (b'{"error":"x","code":1}\n', SessionLost),
        (b'{"ready":0}\n', SessionLost),
        (b'{"ready":2147483648}\n', SessionLost),
        (b'{"ready":true}\n', SessionLost),
        (b'{"ready":5.0}\n', SessionLost),
        (b'{"ready":"5"}\n', SessionLost),
        (b'{"ready":5,"slot":1}\n', SessionLost),
        (b'{"prefilled":5}\n', SessionLost),
        (b"not json\n", SessionLost),
        (b"[5]\n", SessionLost),
        # Cut short by the close.
        (b'{"ready":5', SessionLost),
    ],
)
async def test_each_admission_reply_has_its_outcome(reply, outcome):
    async def answer(reader, writer):
        _send(writer, reply)
        await writer.drain()

    async with _service(answer) as (_, client):
        with pytest.raises(outcome):
            await _open(client)


@pytest.mark.parametrize("loop", ["asyncio", "uvloop"])
def test_a_reset_before_any_reply_is_full(loop):
    async def reset(reader, writer):
        _reset(writer)

    async def scenario():
        async with _service(reset) as (_, client):
            with pytest.raises(SessionRefused):
                await _open(client)

    _run(loop, scenario)


@pytest.mark.parametrize(
    "length, outcome", [(1024, SessionInvalid), (1025, SessionLost)]
)
async def test_a_reply_is_at_most_1024_bytes(length, outcome):
    empty = b'{"error":""}'
    reply = empty[:-2] + b"x" * (length - len(empty)) + b'"}'
    assert len(reply) == length

    async def answer(reader, writer):
        _send(writer, reply + b"\n")
        await writer.drain()
        await _client_acts(reader)

    async with _service(answer) as (_, client):
        with pytest.raises(outcome):
            await _open(client)


async def test_ready_ids_span_1_to_2_31_minus_1():
    for session_id in (1, 2**31 - 1):

        async def ready(reader, writer, session_id=session_id):
            _send(writer, b'{"ready":%d}\n' % session_id)
            await _client_acts(reader)

        async with _service(ready) as (_, client):
            session = await _open(client)
            assert session.descriptor == {"request_id": session_id}
            session.abort()


async def test_an_unreachable_service_loses_the_session():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with pytest.raises(SessionLost, match="cannot reach"):
        await _open(TcpSessionClient("127.0.0.1", port, connect_timeout=1))


async def test_prefilled_waits_for_the_service():
    go = asyncio.Event()

    async def slow(reader, writer):
        _send(writer, b'{"ready":5}\n')
        await go.wait()
        _send(writer, b'{"prefilled":5}\n')
        await _client_acts(reader)

    async with _service(slow) as (_, client):
        session = await _open(client)
        prefilled = asyncio.ensure_future(session.prefilled())
        await asyncio.sleep(0.05)
        assert not prefilled.done()
        go.set()
        await asyncio.wait_for(prefilled, 5)
        session.abort()


@pytest.mark.parametrize(
    "after_ready",
    [
        b"",
        b'{"prefilled":6}\n',
        b'{"released":5}\n',
        b'{"ready":5}\n',
        b'{"prefilled":5,"x":1}\n',
        b"not json\n",
    ],
)
async def test_anything_but_prefilled_after_ready_loses_the_session(after_ready):
    async def fault(reader, writer):
        _send(writer, b'{"ready":5}\n', after_ready)
        await writer.drain()

    async with _service(fault) as (_, client):
        session = await _open(client)
        with pytest.raises(SessionLost, match="before 'prefilled'"):
            await asyncio.wait_for(session.prefilled(), 5)
        assert "before 'prefilled'" in str(await asyncio.wait_for(session.lost(), 5))
        with pytest.raises(SessionLost):
            await session.close()


@pytest.mark.parametrize(
    "while_held",
    [b"", b'{"prefilled":5}\n', b'{"released":5}\n', b'{"error":"x"}\n', b"\n"],
)
async def test_anything_while_held_loses_the_session(while_held):
    async def fault(reader, writer):
        _send(writer, b'{"ready":5}\n', b'{"prefilled":5}\n')
        await writer.drain()
        await asyncio.sleep(0.05)
        _send(writer, while_held)
        await writer.drain()

    async with _service(fault) as (_, client):
        session = await _open(client)
        await asyncio.wait_for(session.prefilled(), 5)
        error = await asyncio.wait_for(session.lost(), 5)
        assert "while the session was held" in str(error)


@pytest.mark.parametrize("loop", ["asyncio", "uvloop"])
def test_a_session_the_service_closed_can_still_be_dropped(loop):
    """The adapter drops every session it lets go. A session that the service closed while
    it was held is dropped already, and dropping it again raises nothing."""

    async def close_when_held(reader, writer):
        _send(writer, b'{"ready":5}\n', b'{"prefilled":5}\n')
        await writer.drain()

    async def scenario():
        async with _service(close_when_held) as (_, client):
            session = await _open(client)
            await asyncio.wait_for(session.prefilled(), 5)
            error = await asyncio.wait_for(session.lost(), 5)
            assert "closed the connection while the session was held" in str(error)
            # Once the connection's socket is closed.
            await asyncio.sleep(0.05)
            session.abort()
            session.abort()

    _run(loop, scenario)


async def test_prefilled_may_come_with_the_close():
    async with _service(lambda r, w: _released(r, w, prefilled_first=True)) as (
        service,
        client,
    ):
        session = await _open(client)
        prefilled = asyncio.ensure_future(session.prefilled())
        await asyncio.sleep(0.05)
        assert not prefilled.done()
        await asyncio.wait_for(session.close(), 5)
        await asyncio.wait_for(prefilled, 5)
    assert service.results == ["closed"]


@pytest.mark.parametrize(
    "after_close",
    [b"", b'{"released":6}\n', b'{"prefilled":5}\n', b'{"error":"x"}\n'],
)
async def test_anything_but_released_after_the_close_loses_the_session(after_close):
    async def fault(reader, writer):
        _send(writer, b'{"ready":5}\n', b'{"prefilled":5}\n')
        if await _client_acts(reader) == "closed":
            _send(writer, after_close)
            await writer.drain()

    async with _service(fault) as (_, client):
        session = await _open(client)
        await asyncio.wait_for(session.prefilled(), 5)
        with pytest.raises(SessionLost, match="before 'released'"):
            await asyncio.wait_for(session.close(), 5)


async def test_a_session_never_released_can_be_dropped():
    async def never_release(reader, writer):
        _send(writer, b'{"ready":5}\n', b'{"prefilled":5}\n')
        await _client_acts(reader)
        # Silent until the test ends.
        await asyncio.Event().wait()

    async with _service(never_release) as (_, client):
        session = await _open(client)
        await asyncio.wait_for(session.prefilled(), 5)
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(session.close(), 0.2)
        session.abort()
        error = await asyncio.wait_for(session.lost(), 5)
        assert "dropped" in str(error)


async def test_aborting_a_held_session_resets_the_connection():
    async with _service(_released) as (service, client):
        session = await _open(client)
        await asyncio.wait_for(session.prefilled(), 5)
        session.abort()
        for _ in range(100):
            if service.results:
                break
            await asyncio.sleep(0.01)
    assert service.results == ["reset"]


async def test_cancelling_open_resets_the_connection():
    async def silent(reader, writer):
        return await _client_acts(reader)

    async with _service(silent) as (service, client):
        opening = asyncio.ensure_future(_open(client))
        for _ in range(100):
            if service.lines:
                break
            await asyncio.sleep(0.01)
        opening.cancel()
        with pytest.raises(asyncio.CancelledError):
            await opening
        for _ in range(100):
            if service.results:
                break
            await asyncio.sleep(0.01)
    assert service.results == ["reset"]
