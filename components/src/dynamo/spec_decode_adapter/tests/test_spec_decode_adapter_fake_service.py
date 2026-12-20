# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The fake session service, through the reference protocol's client and over raw
connections.

The protocol cases run against the fake service, or against another session service given
as ``host:port`` in ``DYN_TEST_SPEC_DECODE_SESSION_SERVICE``. Against another service, the
"full" case needs its capacity in ``DYN_TEST_SPEC_DECODE_SESSION_CAPACITY``, and the
``producer_url`` case a draft prefill server it reaches in
``DYN_TEST_SPEC_DECODE_PRODUCER_URL``; each is skipped without. The fault channel's cases
run against the fake only.
"""

import asyncio
import json
import logging
import os
import time

import pytest

from dynamo.spec_decode_adapter.fake_service import FakeSessionService, check_open
from dynamo.spec_decode_adapter.faults import write_plan
from dynamo.spec_decode_adapter.line_protocol import (
    FULL_ERROR,
    MAX_SESSION_ID,
    encode,
    open_message,
)
from dynamo.spec_decode_adapter.protocol import (
    SessionInvalid,
    SessionLost,
    SessionRefused,
)
from dynamo.spec_decode_adapter.tcp_client import TcpSessionClient

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.timeout(120),
]

SERVICE_LOGGER = "dynamo.spec_decode_adapter.fake_service"
#: Where the protocol cases find another session service, its capacity and a draft prefill
#: server it reaches.
SERVICE_ENV = "DYN_TEST_SPEC_DECODE_SESSION_SERVICE"
CAPACITY_ENV = "DYN_TEST_SPEC_DECODE_SESSION_CAPACITY"
PRODUCER_URL_ENV = "DYN_TEST_SPEC_DECODE_PRODUCER_URL"
#: The fake's capacity.
CAPACITY = 2
#: Seconds a protocol step may take, on real hardware too.
STEP = 30


def _sampling(seed=11):
    return {
        "sampling_options": {
            "temperature": 0.7,
            "top_p": 0.95,
            "top_k": 40,
            "seed": seed,
        },
        "stop_conditions": {"max_tokens": 4},
    }


async def _open(client, seed=11, *, draft_prefill=None, cache_salt=None):
    return await asyncio.wait_for(
        client.open(
            [1, 2, 3],
            _sampling(seed),
            draft_prefill,
            request_id="r1",
            cache_salt=cache_salt,
        ),
        STEP,
    )


async def _until(condition, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        await asyncio.sleep(0.01)


@pytest.fixture
async def target():
    """The protocol cases' service: ``(host, port, capacity)``, the capacity ``None`` when
    unknown."""
    external = os.environ.get(SERVICE_ENV)
    if external:
        host, _, port = external.rpartition(":")
        capacity = os.environ.get(CAPACITY_ENV)
        yield host, int(port), int(capacity) if capacity else None
        return
    service = FakeSessionService(CAPACITY, prefill_delay=0.001)
    await service.start()
    try:
        assert service.address is not None
        yield service.address[0], service.address[1], CAPACITY
    finally:
        await service.stop()


@pytest.fixture
def client(target):
    return TcpSessionClient(target[0], target[1])


@pytest.fixture
async def service(tmp_path):
    """A fake service with a fault channel in ``tmp_path``."""
    service = FakeSessionService(CAPACITY, fault_dir=tmp_path, prefill_delay=0.001)
    await service.start()
    try:
        yield service
    finally:
        await service.stop()


@pytest.fixture
def fake_client(service):
    assert service.address is not None
    return TcpSessionClient(*service.address)


async def _raw(host, port, line: bytes) -> bytes:
    """The service's answer to ``line``, sent on a connection of its own."""
    reader, writer = await asyncio.open_connection(host, port)
    try:
        writer.write(line)
        await writer.drain()
        return await asyncio.wait_for(reader.readline(), STEP)
    finally:
        writer.close()


# The protocol cases.


async def test_a_session_is_ready_prefilled_and_released(client):
    session = await _open(client)
    assert 1 <= session.descriptor["request_id"] <= MAX_SESSION_ID
    await asyncio.wait_for(session.prefilled(), STEP)
    lost = asyncio.ensure_future(session.lost())
    await asyncio.wait_for(session.close(), STEP)
    await asyncio.sleep(0.05)
    assert not lost.done(), "a released session is never lost"
    lost.cancel()


async def test_a_session_closed_before_prefilled_is_released(client):
    session = await _open(client)
    await asyncio.wait_for(session.close(), STEP)
    # "prefilled" came first, if it had not come already.
    await asyncio.wait_for(session.prefilled(), 1)


async def test_ready_ids_are_unique(client, target):
    count = target[2] or 1
    sessions = [await _open(client, seed=11 + i) for i in range(count)]
    ids = [session.descriptor["request_id"] for session in sessions]
    assert len(set(ids)) == len(ids)
    assert all(1 <= i <= MAX_SESSION_ID for i in ids)
    for session in sessions:
        await asyncio.wait_for(session.close(), STEP)


async def test_a_full_service_answers_full(client, target):
    capacity = target[2]
    if capacity is None:
        pytest.skip(f"set {CAPACITY_ENV} to the service's capacity")
    sessions = [await _open(client, seed=11 + i) for i in range(capacity)]
    for session in sessions:
        await asyncio.wait_for(session.prefilled(), STEP)
    with pytest.raises(SessionRefused, match="full"):
        await _open(client, seed=99)
    await asyncio.wait_for(sessions.pop().close(), STEP)
    # Room again.
    sessions.append(await _open(client, seed=99))
    for session in sessions:
        await asyncio.wait_for(session.close(), STEP)


async def test_a_salted_session_is_taken(target):
    client = TcpSessionClient(target[0], target[1], send_cache_salts=True)
    session = await _open(client, cache_salt="dynamo-cache-salt:tenant-a")
    await asyncio.wait_for(session.close(), STEP)


async def test_a_session_with_a_producer_url_is_taken(client):
    producer_url = os.environ.get(PRODUCER_URL_ENV)
    if os.environ.get(SERVICE_ENV) and not producer_url:
        pytest.skip(
            f"set {PRODUCER_URL_ENV} to a draft prefill server the service reaches"
        )
    session = await _open(client, draft_prefill=producer_url or "127.0.0.1:1")
    await asyncio.wait_for(session.close(), STEP)


def _line(**changes):
    message = open_message([1, 2, 3], _sampling())
    for name, value in changes.items():
        if value is ...:
            del message[name]
        else:
            message[name] = value
    return encode(message)


@pytest.mark.parametrize(
    "line",
    [
        b"not json\n",
        b"[1, 2, 3]\n",
        _line(version=1),
        _line(version=3),
        _line(version="2"),
        _line(version=2.0),
        _line(priority=1),
        _line(annotations=["spec_decode_test_id:t1"]),
        _line(seed=...),
        _line(max_output_tokens=...),
        _line(token_ids=...),
        _line(token_ids="1 2 3"),
        _line(token_ids=[1, "2"]),
        _line(token_ids=[1, True]),
        _line(token_ids=[-1]),
        _line(temperature="0.7"),
        _line(top_p=None),
        _line(top_k=40.5),
        _line(seed="11"),
        _line(max_output_tokens=True),
        _line(producer_url={"host": "10.0.0.1"}),
        _line(cache_salt=7),
    ],
)
async def test_an_invalid_open_line_gets_an_error_other_than_full(target, line):
    reply = json.loads(await _raw(target[0], target[1], line))
    assert reply.keys() == {"error"}
    assert isinstance(reply["error"], str)
    assert reply["error"] != FULL_ERROR


# The fake only.


def test_the_fake_checks_open_lines_as_the_client_writes_them():
    assert check_open(open_message([1], _sampling())) is None
    message = open_message(
        [1], _sampling(), producer_url="10.0.0.1:7000", cache_salt="dynamo-cache-salt:a"
    )
    assert check_open(message) is None


async def test_the_fake_logs_each_open_line_and_each_session(
    service, fake_client, tmp_path, caplog
):
    caplog.set_level(logging.INFO, logger=SERVICE_LOGGER)
    write_plan(tmp_path, 11, test_id="t1")
    session = await _open(fake_client, draft_prefill="10.0.0.1:7000")
    await asyncio.wait_for(session.prefilled(), 5)
    assert service.open_sessions == 1
    await asyncio.wait_for(session.close(), 5)
    await _until(lambda: service.open_sessions == 0)
    assert service.open_lines == [
        encode(open_message([1, 2, 3], _sampling(), producer_url="10.0.0.1:7000"))[:-1]
    ]
    assert service.connections == 1
    session_id = session.descriptor["request_id"]
    assert (
        "spec-decode session open test_id=t1 version=2 token_ids=[1,2,3] "
        "temperature=0.699999988079071 top_p=0.949999988079071 top_k=40 seed=11 "
        'max_output_tokens=4 producer_url="10.0.0.1:7000"'
    ) in caplog.text
    assert f"spec-decode session ready test_id=t1 session={session_id} open=1" in (
        caplog.text
    )
    assert f"spec-decode session prefilled test_id=t1 session={session_id}" in (
        caplog.text
    )
    assert (
        f"spec-decode session ended test_id=t1 session={session_id} "
        "outcome=released open=0"
    ) in caplog.text


async def test_without_a_plan_the_test_id_is_a_dash(fake_client, caplog):
    caplog.set_level(logging.INFO, logger=SERVICE_LOGGER)
    await asyncio.wait_for((await _open(fake_client, seed=12)).close(), 5)
    assert "spec-decode session open test_id=- version=2" in caplog.text


async def test_full_fires_on_the_first_n_opens(service, fake_client, tmp_path, caplog):
    caplog.set_level(logging.INFO, logger=SERVICE_LOGGER)
    write_plan(tmp_path, 11, {"full": 2}, test_id="t1")
    for _ in range(2):
        with pytest.raises(SessionRefused, match="full"):
            await _open(fake_client)
    session = await _open(fake_client)
    await asyncio.wait_for(session.close(), 5)
    assert caplog.text.count("refused test_id=t1 reason=full") == 2


async def test_full_ms_fires_for_its_window(fake_client, tmp_path):
    write_plan(tmp_path, 11, {"full_ms": 200}, test_id="t1")
    started = time.monotonic()
    refused = 0
    while True:
        try:
            session = await _open(fake_client)
            break
        except SessionRefused:
            refused += 1
            await asyncio.sleep(0.02)
    assert time.monotonic() - started >= 0.2
    assert refused >= 2
    await asyncio.wait_for(session.close(), 5)


async def test_invalid_and_close_before_reply(service, fake_client, tmp_path, caplog):
    caplog.set_level(logging.INFO, logger=SERVICE_LOGGER)
    write_plan(tmp_path, 11, {"invalid": True}, test_id="t1")
    write_plan(tmp_path, 12, {"close_before_reply": True}, test_id="t2")
    with pytest.raises(SessionInvalid, match="planned fault"):
        await _open(fake_client, seed=11)
    with pytest.raises(SessionRefused, match="before replying"):
        await _open(fake_client, seed=12)
    assert "refused test_id=t1 reason=invalid" in caplog.text
    assert "refused test_id=t2 reason=closed" in caplog.text
    # Each fires once: the retries are taken.
    for seed in (11, 12):
        await asyncio.wait_for((await _open(fake_client, seed=seed)).close(), 5)
    assert service.open_sessions == 0


async def test_a_bad_plan_makes_the_open_line_invalid(fake_client, tmp_path):
    (tmp_path / "session-plan-11.json").write_text('{"faults": {"refuse": true}}')
    with pytest.raises(SessionInvalid, match="unknown session fault"):
        await _open(fake_client)


async def test_a_slow_answer_comes_late(service, fake_client, tmp_path):
    write_plan(tmp_path, 11, {"slow_ready": 200})
    write_plan(tmp_path, 12, {"slow_ready": 200, "full": 1})
    started = time.monotonic()
    session = await _open(fake_client, seed=11)
    assert time.monotonic() - started >= 0.2
    await asyncio.wait_for(session.close(), 5)
    # A slow "full" takes no session meanwhile.
    started = time.monotonic()
    opening = asyncio.ensure_future(_open(fake_client, seed=12))
    await asyncio.sleep(0.05)
    assert service.open_sessions == 0
    with pytest.raises(SessionRefused):
        await opening
    assert time.monotonic() - started >= 0.2


async def test_cancelling_open_drops_the_session(
    service, fake_client, tmp_path, caplog
):
    caplog.set_level(logging.INFO, logger=SERVICE_LOGGER)
    write_plan(tmp_path, 11, {"slow_ready": 5000}, test_id="t1")
    opening = asyncio.ensure_future(_open(fake_client))
    await _until(lambda: service.open_sessions == 1)
    opening.cancel()
    with pytest.raises(asyncio.CancelledError):
        await opening
    await _until(lambda: service.open_sessions == 0)
    assert "test_id=t1 session=" in caplog.text
    assert "outcome=dropped" in caplog.text
    assert "spec-decode session ready" not in caplog.text


async def test_close_after_ready_loses_the_session_before_prefilled(
    service, fake_client, tmp_path, caplog
):
    caplog.set_level(logging.INFO, logger=SERVICE_LOGGER)
    write_plan(tmp_path, 11, {"close_after_ready": 20}, test_id="t1")
    session = await _open(fake_client)
    with pytest.raises(SessionLost, match="before 'prefilled'"):
        await asyncio.wait_for(session.prefilled(), 5)
    await _until(lambda: service.open_sessions == 0)
    assert "outcome=lost" in caplog.text
    assert "spec-decode session prefilled" not in caplog.text


async def test_a_slow_prefilled_comes_late(fake_client, tmp_path):
    write_plan(tmp_path, 11, {"slow_prefilled": 200})
    session = await _open(fake_client)
    started = time.monotonic()
    await asyncio.wait_for(session.prefilled(), 5)
    assert time.monotonic() - started >= 0.15
    await asyncio.wait_for(session.close(), 5)


async def test_close_after_prefilled_loses_the_held_session(
    service, fake_client, tmp_path, caplog
):
    caplog.set_level(logging.INFO, logger=SERVICE_LOGGER)
    write_plan(tmp_path, 11, {"close_after_prefilled": 50}, test_id="t1")
    session = await _open(fake_client)
    await asyncio.wait_for(session.prefilled(), 5)
    error = await asyncio.wait_for(session.lost(), 5)
    assert "while the session was held" in str(error)
    with pytest.raises(SessionLost):
        await session.close()
    await _until(lambda: service.open_sessions == 0)
    assert "outcome=lost" in caplog.text
    # Fired once: the retry's session is held.
    retry = await _open(fake_client)
    await asyncio.wait_for(retry.prefilled(), 5)
    lost = asyncio.ensure_future(retry.lost())
    await asyncio.sleep(0.1)
    assert not lost.done()
    lost.cancel()
    await asyncio.wait_for(retry.close(), 5)


async def test_a_session_never_released_can_be_dropped(
    service, fake_client, tmp_path, caplog
):
    caplog.set_level(logging.INFO, logger=SERVICE_LOGGER)
    write_plan(tmp_path, 11, {"never_release": True}, test_id="t1")
    session = await _open(fake_client)
    await asyncio.wait_for(session.prefilled(), 5)
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(session.close(), 0.2)
    # The service ended it at the close, without releasing it.
    assert service.open_sessions == 0
    assert "outcome=unreleased" in caplog.text
    session.abort()
    error = await asyncio.wait_for(session.lost(), 1)
    assert "dropped" in str(error)


async def test_a_slow_release_comes_late(fake_client, tmp_path):
    write_plan(tmp_path, 11, {"slow_release": 200})
    session = await _open(fake_client)
    await asyncio.wait_for(session.prefilled(), 5)
    started = time.monotonic()
    await asyncio.wait_for(session.close(), 5)
    assert time.monotonic() - started >= 0.2


async def test_a_reset_drops_the_session(service, fake_client, caplog):
    caplog.set_level(logging.INFO, logger=SERVICE_LOGGER)
    session = await _open(fake_client)
    await asyncio.wait_for(session.prefilled(), 5)
    session.abort()
    await _until(lambda: service.open_sessions == 0)
    assert "outcome=dropped" in caplog.text


async def test_data_after_the_open_line_loses_the_session(service, caplog):
    caplog.set_level(logging.INFO, logger=SERVICE_LOGGER)
    assert service.address is not None
    reader, writer = await asyncio.open_connection(*service.address)
    try:
        writer.write(encode(open_message([1], _sampling())))
        assert b"ready" in await asyncio.wait_for(reader.readline(), 5)
        assert b"prefilled" in await asyncio.wait_for(reader.readline(), 5)
        writer.write(b'{"cancel":true}\n')
        await writer.drain()
        assert await asyncio.wait_for(reader.read(), 5) == b""
    finally:
        writer.close()
    await _until(lambda: service.open_sessions == 0)
    assert "outcome=lost" in caplog.text


async def test_the_service_stopping_loses_its_sessions(service, fake_client):
    session = await _open(fake_client)
    await asyncio.wait_for(session.prefilled(), 5)
    await service.stop()
    error = await asyncio.wait_for(session.lost(), 5)
    assert "closed the connection while the session was held" in str(error)
