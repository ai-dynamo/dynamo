# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The adapter's session requests, against the in-process fake session service, and over
TCP against the fake service; its command line and its registration."""

import asyncio
import logging
import os
import time

import pytest

from dynamo._core import Context
from dynamo.common.backend.health_check import HEALTH_CHECK_KEY
from dynamo.common.constants import DisaggregationMode
from dynamo.llm.exceptions import (
    BackendProtocol,
    Disconnected,
    InvalidArgument,
    WorkerOverloaded,
)
from dynamo.spec_decode_adapter.engine import (
    ENGINE_REQUEST_LIMIT_ENV,
    ENGINE_REQUEST_WAITING_LIMIT_ENVS,
    NODE_RANK_ENV,
    REQUEST_QUEUE_LIMIT_ENV,
    SessionAdapterEngine,
    parse_args,
)
from dynamo.spec_decode_adapter.fake_service import FakeSessionService
from dynamo.spec_decode_adapter.faults import write_plan
from dynamo.spec_decode_adapter.in_process import InProcessSessionClient
from dynamo.spec_decode_adapter.protocol import Session, SessionClient, SessionLost
from dynamo.spec_decode_adapter.tcp_client import TcpSessionClient

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.timeout(120),
]

DRAFT = "draft-model"
DRAFT_DECODER = "dd-0"
ENGINE_LOGGER = "dynamo.spec_decode_adapter.engine"
ARGS = [
    "--model-name",
    DRAFT,
    "--draft-decoder",
    DRAFT_DECODER,
    "--max-sessions",
    "3",
    "--session-service",
    "127.0.0.1:7100",
]


@pytest.fixture
def adapter_env(monkeypatch):
    """Undo what ``from_args`` sets in the environment, and clear the node rank."""
    monkeypatch.setenv(ENGINE_REQUEST_LIMIT_ENV, "99")
    monkeypatch.setenv(REQUEST_QUEUE_LIMIT_ENV, "5")
    monkeypatch.delenv(NODE_RANK_ENV, raising=False)
    for name in ENGINE_REQUEST_WAITING_LIMIT_ENVS:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def _request(seed=7, *, draft_prefill=None, test_id="t1", salt=None):
    request = {
        "token_ids": [1, 2, 3],
        "model": DRAFT,
        "sampling_options": {"temperature": 0.5, "seed": seed},
        "stop_conditions": {"max_tokens": 8},
        "extra_args": {
            "disagg_spec_decode": {
                "version": 1,
                "session": {"draft_prefill": draft_prefill},
            }
        },
        "annotations": [f"spec_decode_test_id:{test_id}"],
    }
    if salt is not None:
        request["routing"] = {"cache_salt": salt}
    return request


def _adapter(client, **kwargs):
    kwargs.setdefault("release_timeout", 2.0)
    kwargs.setdefault("max_sessions", 2)
    return SessionAdapterEngine(
        model_name=DRAFT,
        draft_decoder=DRAFT_DECODER,
        client=client,
        **kwargs,
    )


def _ready_frame(descriptor):
    return {
        "token_ids": [],
        "index": 0,
        "disaggregated_params": {
            "disagg_spec_decode": {
                "version": 1,
                "descriptor": descriptor,
                "draft_decoder": DRAFT_DECODER,
            }
        },
    }


async def _next(stream, timeout=5.0):
    return await asyncio.wait_for(anext(stream), timeout)


async def _ended(stream):
    with pytest.raises(StopAsyncIteration):
        await _next(stream)


async def _stop_and_end(stream, context):
    context.stop_generating()
    assert (await _next(stream))["finish_reason"] == "cancelled"
    await _ended(stream)


async def test_a_ready_session_is_held_until_the_request_stops():
    client = InProcessSessionClient()
    adapter = _adapter(client)
    context = Context(id="r1")
    stream = adapter.generate(_request(draft_prefill={"server": "s1"}), context)

    assert await _next(stream) == _ready_frame({"request_id": 1})
    [opened] = client.opened
    assert opened.prompt == [1, 2, 3]
    assert opened.draft_prefill == {"server": "s1"}
    assert opened.sampling == {
        "sampling_options": {"temperature": 0.5, "seed": 7},
        "stop_conditions": {"max_tokens": 8},
    }
    assert opened.request_id == "r1"
    assert opened.cache_salt is None
    assert client.open_sessions == 1

    # Nothing more until the request stops.
    following = asyncio.ensure_future(anext(stream))
    await asyncio.sleep(0.05)
    assert not following.done()
    context.stop_generating()
    final = await asyncio.wait_for(following, 2)
    assert final["finish_reason"] == "cancelled"
    assert final["token_ids"] == []
    await _ended(stream)
    assert client.sessions[0].outcome == "released"
    assert client.open_sessions == 0


async def test_abort_takes_the_close_path():
    client = InProcessSessionClient()
    adapter = _adapter(client)
    context = Context(id="r1")
    stream = adapter.generate(_request(), context)
    await _next(stream)
    await adapter.abort(context)
    assert (await _next(stream))["finish_reason"] == "cancelled"
    await _ended(stream)
    assert client.sessions[0].outcome == "released"


async def test_ready_waits_for_prefilled(tmp_path):
    client = InProcessSessionClient(fault_dir=tmp_path)
    write_plan(tmp_path, 7, {"slow_prefilled": 200})
    adapter = _adapter(client)
    context = Context()
    stream = adapter.generate(_request(), context)
    started = time.monotonic()
    first = asyncio.ensure_future(anext(stream))
    await asyncio.sleep(0.05)
    # Ready at the service, not yet prefilled: no "ready" frame.
    assert client.sessions[0].ready
    assert not first.done()
    assert await asyncio.wait_for(first, 5) == _ready_frame({"request_id": 1})
    assert time.monotonic() - started >= 0.2
    assert client.sessions[0].is_prefilled
    await _stop_and_end(stream, context)


async def test_a_stale_full_is_retried_until_the_session_opens(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger=ENGINE_LOGGER)
    client = InProcessSessionClient(fault_dir=tmp_path)
    write_plan(tmp_path, 7, {"full": 3})
    adapter = _adapter(client)
    context = Context(id="r1")
    stream = adapter.generate(_request(), context)
    started = time.monotonic()
    assert await _next(stream) == _ready_frame({"request_id": 1})
    # Retried every 100 ms.
    assert time.monotonic() - started >= 0.3
    assert len(client.opened) == 4
    await _stop_and_end(stream, context)
    assert "request_id=r1 outcome=released attempts=4" in caplog.text


async def test_a_close_before_any_reply_is_retried_as_full(tmp_path):
    client = InProcessSessionClient(fault_dir=tmp_path)
    write_plan(tmp_path, 7, {"close_before_reply": True})
    adapter = _adapter(client)
    context = Context()
    stream = adapter.generate(_request(), context)
    await _next(stream)
    assert len(client.opened) == 2
    await _stop_and_end(stream, context)


async def test_a_draft_decoder_full_of_released_sessions_is_retried():
    """The draft decoder takes one session; the adapter's gate would take two. The second
    request is retried until the first one's session is released."""
    client = InProcessSessionClient(capacity=1, release_delay=0.2)
    adapter = _adapter(client)
    first_context = Context()
    first = adapter.generate(_request(seed=7), first_context)
    await _next(first)
    second_context = Context()
    second = adapter.generate(_request(seed=8), second_context)
    opening = asyncio.ensure_future(anext(second))
    await asyncio.sleep(0.15)
    assert not opening.done()
    await _stop_and_end(first, first_context)
    assert await asyncio.wait_for(opening, 5) == _ready_frame({"request_id": 2})
    assert len(client.opened) > 2
    await _stop_and_end(second, second_context)


async def test_session_requests_above_the_sessions_wait_in_the_order_of_arrival():
    """The draft decoder takes one session, and the adapter takes three session requests.
    The second and the third wait in the adapter: neither tries an open while the session
    is in use, and they get it in the order of arrival."""
    client = InProcessSessionClient(capacity=1)
    adapter = _adapter(client, max_sessions=1, session_requests=3)
    contexts = [Context() for _ in range(3)]
    streams = [
        adapter.generate(_request(seed=seed), context)
        for seed, context in zip((7, 8, 9), contexts)
    ]
    await _next(streams[0])
    second = asyncio.ensure_future(anext(streams[1]))
    await asyncio.sleep(0.05)
    third = asyncio.ensure_future(anext(streams[2]))
    await asyncio.sleep(0.1)
    assert not second.done() and not third.done()
    # A request that waits sends nothing to the draft decoder.
    assert len(client.opened) == 1

    await _stop_and_end(streams[0], contexts[0])
    assert await asyncio.wait_for(second, 5) == _ready_frame({"request_id": 2})
    await asyncio.sleep(0.1)
    assert not third.done()
    await _stop_and_end(streams[1], contexts[1])
    assert await asyncio.wait_for(third, 5) == _ready_frame({"request_id": 3})
    assert [
        opened.sampling["sampling_options"]["seed"] for opened in client.opened
    ] == [
        7,
        8,
        9,
    ]
    await _stop_and_end(streams[2], contexts[2])
    assert client.open_sessions == 0


async def test_a_request_stopped_while_it_waits_opens_no_session():
    client = InProcessSessionClient(capacity=1)
    adapter = _adapter(client, max_sessions=1, session_requests=2)
    first_context = Context()
    first = adapter.generate(_request(seed=7), first_context)
    await _next(first)
    second_context = Context()
    second = adapter.generate(_request(seed=8), second_context)
    waiting = asyncio.ensure_future(anext(second))
    await asyncio.sleep(0.05)
    assert not waiting.done()

    second_context.stop_generating()
    assert (await asyncio.wait_for(waiting, 5))["finish_reason"] == "cancelled"
    await _ended(second)
    assert len(client.opened) == 1
    # The session the stopped request did not take is free for the next one.
    await _stop_and_end(first, first_context)
    third_context = Context()
    third = adapter.generate(_request(seed=9), third_context)
    assert await _next(third) == _ready_frame({"request_id": 2})
    await _stop_and_end(third, third_context)


async def test_a_lasting_full_fails_as_overloaded(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger=ENGINE_LOGGER)
    client = InProcessSessionClient(fault_dir=tmp_path)
    write_plan(tmp_path, 7, {"full_ms": 60_000})
    adapter = _adapter(client, open_retry_timeout=0.3)
    started = time.monotonic()
    with pytest.raises(WorkerOverloaded, match="refused the session"):
        await _next(adapter.generate(_request(), Context(id="r1")))
    assert time.monotonic() - started >= 0.3
    assert 3 <= len(client.opened) <= 6
    assert not client.sessions
    assert "request_id=r1 outcome=refused" in caplog.text


async def test_without_retries_a_full_fails_at_once(tmp_path):
    client = InProcessSessionClient(fault_dir=tmp_path)
    write_plan(tmp_path, 7, {"full": 1})
    adapter = _adapter(client, open_retry_timeout=0)
    with pytest.raises(WorkerOverloaded, match="attempts: 1"):
        await _next(adapter.generate(_request(), Context()))
    assert len(client.opened) == 1


async def test_a_stop_ends_the_retries(tmp_path):
    client = InProcessSessionClient(fault_dir=tmp_path)
    write_plan(tmp_path, 7, {"full_ms": 60_000})
    adapter = _adapter(client, open_retry_timeout=30)
    context = Context()
    stream = adapter.generate(_request(), context)
    first = asyncio.ensure_future(anext(stream))
    await asyncio.sleep(0.25)
    context.stop_generating()
    assert (await asyncio.wait_for(first, 2))["finish_reason"] == "cancelled"
    await _ended(stream)
    tries = len(client.opened)
    assert tries >= 2
    await asyncio.sleep(0.2)
    assert len(client.opened) == tries
    assert not client.sessions


@pytest.mark.parametrize(
    "plan, request_fields",
    [
        ({"invalid": True}, {}),
        # A version-2 service needs the seed and max_tokens.
        ({}, {"sampling_options": {"temperature": 0.5}}),
        ({}, {"stop_conditions": {}}),
    ],
)
async def test_an_invalid_request_fails_as_invalid_argument_without_retries(
    tmp_path, caplog, plan, request_fields
):
    caplog.set_level(logging.INFO, logger=ENGINE_LOGGER)
    client = InProcessSessionClient(fault_dir=tmp_path)
    write_plan(tmp_path, 7, plan)
    adapter = _adapter(client)
    request = {**_request(), **request_fields}
    with pytest.raises(InvalidArgument, match="will never take the request"):
        await _next(adapter.generate(request, Context(id="r1")))
    assert len(client.opened) == 1
    assert not client.sessions
    assert "request_id=r1 outcome=invalid attempts=1" in caplog.text


async def test_a_session_lost_before_prefilled_fails_as_disconnected(tmp_path):
    client = InProcessSessionClient(fault_dir=tmp_path)
    write_plan(tmp_path, 7, {"close_after_ready": 20})
    adapter = _adapter(client)
    with pytest.raises(Disconnected, match="before 'prefilled'"):
        await _next(adapter.generate(_request(), Context()))
    assert client.sessions[0].outcome == "lost"


async def test_a_session_lost_after_ready_fails_as_disconnected(tmp_path):
    client = InProcessSessionClient(fault_dir=tmp_path)
    adapter = _adapter(client)
    stream = adapter.generate(_request(), Context())
    await _next(stream)
    client.sessions[0].lose()
    with pytest.raises(Disconnected, match="lost the session"):
        await _next(stream)
    assert client.sessions[0].outcome == "lost"

    # The service's own fault, while the session is held.
    write_plan(tmp_path, 8, {"close_after_prefilled": 20})
    stream = adapter.generate(_request(seed=8), Context())
    await _next(stream)
    with pytest.raises(Disconnected, match="lost the session"):
        await _next(stream)
    assert client.open_sessions == 0


def test_a_session_the_service_closes_while_held_fails_as_disconnected_on_uvloop(
    tmp_path,
):
    """Over TCP, on uvloop as a worker runs the adapter: the request fails as
    ``Disconnected``, not with an error from dropping a connection the service closed.
    """
    uvloop = pytest.importorskip("uvloop")

    async def scenario():
        service = FakeSessionService(2, fault_dir=tmp_path, prefill_delay=0.001)
        await service.start()
        try:
            assert service.address is not None
            adapter = _adapter(TcpSessionClient(*service.address))
            write_plan(tmp_path, 7, {"close_after_prefilled": 20})
            stream = adapter.generate(_request(), Context())
            await _next(stream)
            with pytest.raises(Disconnected, match="lost the session"):
                await _next(stream)
            assert service.open_sessions == 0
        finally:
            await service.stop()

    uvloop.run(scenario())


class _BrokenDropSession(Session):
    """A session that is lost when the test says so, or before "prefilled"; never
    released; and whose ``abort()`` raises, as a client's broken drop might."""

    def __init__(self, *, prefills: bool = True) -> None:
        self.prefills = prefills
        self.aborts = 0
        self._lost: asyncio.Future[
            SessionLost
        ] = asyncio.get_running_loop().create_future()

    @property
    def descriptor(self):
        return {"request_id": 1}

    async def prefilled(self) -> None:
        if not self.prefills:
            raise SessionLost("the service closed the connection before 'prefilled'")

    def lose(self) -> None:
        self._lost.set_result(SessionLost("the service closed the connection"))

    async def lost(self) -> SessionLost:
        return await asyncio.shield(self._lost)

    async def close(self) -> None:
        await asyncio.Event().wait()

    def abort(self) -> None:
        self.aborts += 1
        raise ValueError("negative file descriptor")


class _OneSessionClient(SessionClient):
    def __init__(self, session: Session) -> None:
        self.session = session

    async def open(self, prompt, sampling, draft_prefill, **kwargs) -> Session:
        return self.session


@pytest.mark.parametrize("when", ["held", "before prefilled"])
async def test_a_drop_that_raises_does_not_replace_the_requests_error(when, caplog):
    """Dropping a failed session is cleanup: an error from it is logged, and the
    request still fails as ``Disconnected``, with its status and retry."""
    session = _BrokenDropSession(prefills=when == "held")
    adapter = _adapter(_OneSessionClient(session))
    stream = adapter.generate(_request(), Context(id="r1"))
    with caplog.at_level(logging.WARNING, logger=ENGINE_LOGGER):
        if when == "held":
            await _next(stream)
            session.lose()
            with pytest.raises(Disconnected, match="lost the session"):
                await _next(stream)
        else:
            with pytest.raises(Disconnected, match="before 'prefilled'"):
                await _next(stream)
    assert session.aborts == 1
    [warning] = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert "r1" in warning.getMessage(), warning.getMessage()
    assert "negative file descriptor" in caplog.text


async def test_a_drop_that_raises_still_ends_an_unreleased_session(caplog):
    session = _BrokenDropSession()
    adapter = _adapter(_OneSessionClient(session), release_timeout=0.05)
    context = Context(id="r1")
    stream = adapter.generate(_request(), context)
    await _next(stream)
    with caplog.at_level(logging.INFO, logger=ENGINE_LOGGER):
        await _stop_and_end(stream, context)
    assert session.aborts == 1
    assert "outcome=unreleased" in caplog.text
    assert "negative file descriptor" in caplog.text


async def test_a_leg_log_that_raises_does_not_replace_the_requests_error():
    """Dynamo's log handler can raise; the leg's last log line is cleanup too."""

    class Broken(logging.Handler):
        def emit(self, record):
            if record.getMessage().startswith("spec-decode leg ended"):
                raise RuntimeError("the log handler failed")

    client = InProcessSessionClient()
    adapter = _adapter(client)
    engine_logger = logging.getLogger(ENGINE_LOGGER)
    handler = Broken()
    engine_logger.addHandler(handler)
    level = engine_logger.level
    engine_logger.setLevel(logging.INFO)
    try:
        stream = adapter.generate(_request(), Context(id="r1"))
        await _next(stream)
        client.sessions[0].lose()
        with pytest.raises(Disconnected, match="lost the session"):
            await _next(stream)
    finally:
        engine_logger.removeHandler(handler)
        engine_logger.setLevel(level)


@pytest.mark.parametrize(
    "extra_args",
    [
        None,
        {"disagg_spec_decode": {"version": 2, "session": {}}},
        {"disagg_spec_decode": {"version": 1, "offer": {"models": [DRAFT]}}},
    ],
)
async def test_a_request_without_a_session_block_fails_as_a_protocol_error(
    extra_args,
):
    client = InProcessSessionClient()
    adapter = _adapter(client)
    request = _request()
    request["extra_args"] = extra_args
    with pytest.raises(BackendProtocol, match="session request"):
        await _next(adapter.generate(request, Context()))
    assert client.opened == []


async def test_a_health_check_probe_is_answered_without_a_session():
    """A probe, as a global DYN_HEALTH_CHECK_PAYLOAD sends it, carries no session block:
    it gets one final chunk at once, and no session is opened."""
    client = InProcessSessionClient()
    adapter = _adapter(client)
    probe = {
        "token_ids": [1],
        "stop_conditions": {"max_tokens": 1},
        HEALTH_CHECK_KEY: True,
    }
    stream = adapter.generate(probe, Context(id="probe"))
    final = await _next(stream)
    assert final["finish_reason"] == "stop"
    assert final["token_ids"] == []
    await _ended(stream)
    assert client.opened == []
    assert client.open_sessions == 0


@pytest.mark.parametrize("fault", ["slow_ready", "slow_prefilled"])
async def test_a_request_stopped_before_ready_drops_the_session(tmp_path, fault):
    """Stopped before the service's "ready", or after it and before "prefilled": the
    session is dropped, not closed."""
    client = InProcessSessionClient(fault_dir=tmp_path)
    write_plan(tmp_path, 7, {fault: 5000})
    adapter = _adapter(client)
    context = Context()
    stream = adapter.generate(_request(), context)
    first = asyncio.ensure_future(anext(stream))
    await asyncio.sleep(0.05)
    assert client.open_sessions == 1
    context.stop_generating()
    assert (await asyncio.wait_for(first, 2))["finish_reason"] == "cancelled"
    await _ended(stream)
    assert client.sessions[0].outcome == "dropped"


async def test_a_request_stopped_after_ready_closes_the_session(tmp_path):
    """The close waits for "released", holding the request's permit meanwhile."""
    client = InProcessSessionClient(fault_dir=tmp_path)
    write_plan(tmp_path, 7, {"slow_release": 200})
    adapter = _adapter(client)
    context = Context()
    stream = adapter.generate(_request(), context)
    await _next(stream)
    context.stop_generating()
    started = time.monotonic()
    assert (await _next(stream))["finish_reason"] == "cancelled"
    assert time.monotonic() - started >= 0.2
    await _ended(stream)
    assert client.sessions[0].outcome == "released"


async def test_a_session_never_released_is_dropped_after_the_release_timeout(tmp_path):
    client = InProcessSessionClient(fault_dir=tmp_path)
    write_plan(tmp_path, 7, {"never_release": True})
    adapter = _adapter(client, release_timeout=0.1)
    context = Context()
    stream = adapter.generate(_request(), context)
    await _next(stream)
    await _stop_and_end(stream, context)
    assert client.sessions[0].outcome == "unreleased"
    assert client.open_sessions == 0


async def test_a_dropped_stream_drops_the_session():
    client = InProcessSessionClient()
    adapter = _adapter(client)
    stream = adapter.generate(_request(), Context())
    await _next(stream)
    await stream.aclose()
    assert client.sessions[0].outcome == "dropped"
    assert client.open_sessions == 0


async def test_the_release_limit_comes_from_the_flag_the_client_or_the_default(
    adapter_env,
):
    client = InProcessSessionClient()
    assert _adapter(client, release_timeout=None).release_timeout == 660
    assert _adapter(client, release_timeout=7.5).release_timeout == 7.5
    with_limit = InProcessSessionClient(release_timeout=42)
    assert _adapter(with_limit, release_timeout=None).release_timeout == 42
    assert _adapter(with_limit, release_timeout=7.5).release_timeout == 7.5

    adapter, _ = await SessionAdapterEngine.from_args(ARGS)
    assert adapter.release_timeout == 660
    adapter, _ = await SessionAdapterEngine.from_args(
        ARGS + ["--release-timeout", "30"]
    )
    assert adapter.release_timeout == 30


async def test_the_card_block_publishes_the_release_limit_and_the_salt_capability():
    registration = await _adapter(
        InProcessSessionClient(release_timeout=42), release_timeout=None
    ).start(0)
    assert registration.llm.disagg_spec_decode == {
        "version": 1,
        "release_timeout_secs": 42,
    }
    registration = await _adapter(
        InProcessSessionClient(separates_cache_salts=True), release_timeout=2.5
    ).start(0)
    assert registration.llm.disagg_spec_decode == {
        "version": 1,
        "release_timeout_secs": 2.5,
        "cache_salt": True,
    }


async def test_a_salted_request_needs_an_adapter_that_separates_salts(caplog):
    caplog.set_level(logging.INFO, logger=ENGINE_LOGGER)
    client = InProcessSessionClient()
    adapter = _adapter(client)
    with pytest.raises(InvalidArgument, match="cache salt"):
        await _next(adapter.generate(_request(salt="tenant-a"), Context(id="r1")))
    assert client.opened == []
    assert "request_id=r1 outcome=invalid attempts=0" in caplog.text
    # An empty salt is no salt.
    context = Context()
    stream = adapter.generate(_request(salt=""), context)
    await _next(stream)
    assert client.opened[0].cache_salt is None
    await _stop_and_end(stream, context)


async def test_an_adapter_that_separates_salts_passes_the_tagged_salt():
    client = InProcessSessionClient(separates_cache_salts=True)
    adapter = _adapter(client)
    context = Context()
    stream = adapter.generate(_request(salt="tenant-a"), context)
    await _next(stream)
    await _stop_and_end(stream, context)
    unsalted = Context()
    stream = adapter.generate(_request(seed=8), unsalted)
    await _next(stream)
    await _stop_and_end(stream, unsalted)
    assert [opened.cache_salt for opened in client.opened] == [
        "dynamo-cache-salt:tenant-a",
        None,
    ]


async def test_a_cache_salt_that_is_not_a_string_fails_as_a_protocol_error():
    client = InProcessSessionClient(separates_cache_salts=True)
    adapter = _adapter(client)
    request = _request()
    request["routing"] = {"cache_salt": 7}
    with pytest.raises(BackendProtocol, match="cache_salt"):
        await _next(adapter.generate(request, Context()))
    assert client.opened == []


async def test_sessions_over_tcp(tmp_path):
    service = FakeSessionService(2, fault_dir=tmp_path, prefill_delay=0.001)
    await service.start()
    try:
        assert service.address is not None
        client = TcpSessionClient(
            *service.address, draft_api="10.0.0.2:9000", send_cache_salts=True
        )
        adapter = _adapter(client, open_retry_timeout=0)
        context = Context(id="r1")
        stream = adapter.generate(
            _request(draft_prefill="10.0.0.1:7000", salt="tenant-a"), context
        )
        ready = await _next(stream)
        block = ready["disaggregated_params"]["disagg_spec_decode"]
        assert block["descriptor"].keys() == {"request_id", "draft_api"}
        assert block["descriptor"]["draft_api"] == "10.0.0.2:9000"
        assert service.open_sessions == 1
        assert service.open_lines[0].endswith(
            b',"producer_url":"10.0.0.1:7000",'
            b'"cache_salt":"dynamo-cache-salt:tenant-a"}'
        )
        await _stop_and_end(stream, context)
        assert service.open_sessions == 0

        write_plan(tmp_path, 8, {"full": 1})
        with pytest.raises(WorkerOverloaded):
            await _next(adapter.generate(_request(seed=8), Context()))
        write_plan(tmp_path, 9, {"invalid": True})
        with pytest.raises(InvalidArgument):
            await _next(adapter.generate(_request(seed=9), Context()))
        write_plan(tmp_path, 10, {"close_after_ready": 0})
        with pytest.raises(Disconnected, match="before 'prefilled'"):
            await _next(adapter.generate(_request(seed=10), Context()))
        # A draft prefill server's address that is not a string cannot be sent.
        with pytest.raises(InvalidArgument, match="string"):
            await _next(
                adapter.generate(_request(seed=11, draft_prefill={"x": 1}), Context())
            )
    finally:
        await service.stop()


async def test_the_adapter_registers_as_a_paired_draft_decoder(adapter_env):
    # A waiting limit set for other workers, under either name.
    for name in ENGINE_REQUEST_WAITING_LIMIT_ENVS:
        adapter_env.setenv(name, "1")
    adapter, config = await SessionAdapterEngine.from_args(ARGS + ["--namespace", "ns"])
    # S is the engine request limit, and a full adapter refuses at once.
    assert os.environ[ENGINE_REQUEST_LIMIT_ENV] == "3"
    assert os.environ[REQUEST_QUEUE_LIMIT_ENV] == "0"
    # An open session never yields a token: no waiting limit.
    for name in ENGINE_REQUEST_WAITING_LIMIT_ENVS:
        assert name not in os.environ, name
    assert config.namespace == "ns"
    assert config.disaggregation_mode == DisaggregationMode.DECODE
    assert config.enable_kv_routing is False
    assert config.served_model_name == DRAFT
    assert config.model_name == ""
    assert isinstance(adapter.client, TcpSessionClient)
    assert adapter.client.service == "127.0.0.1:7100"
    assert adapter.client.draft_api is None
    assert not adapter.client.separates_cache_salts
    assert adapter.open_retry_timeout == 5

    registration = await adapter.start(0)
    assert registration.model == DRAFT
    llm = registration.llm
    assert llm.max_num_seqs == 3
    assert llm.model_role == "draft"
    assert llm.disagg_spec_decode == {"version": 1, "release_timeout_secs": 660}
    assert llm.draft_decoder == DRAFT_DECODER
    # No canary: it would open a session.
    assert await adapter.health_check_payload() is None


async def test_the_flags_reach_the_client_and_the_card(adapter_env):
    adapter, _ = await SessionAdapterEngine.from_args(
        ARGS
        + [
            "--draft-api",
            "10.0.0.2:9000",
            "--separate-cache-salts",
            "--open-retry-timeout",
            "0",
            "--release-timeout",
            "700",
        ]
    )
    assert isinstance(adapter.client, TcpSessionClient)
    assert adapter.client.draft_api == "10.0.0.2:9000"
    assert adapter.client.separates_cache_salts
    assert adapter.open_retry_timeout == 0
    registration = await adapter.start(0)
    assert registration.llm.disagg_spec_decode == {
        "version": 1,
        "release_timeout_secs": 700,
        "cache_salt": True,
    }


async def test_session_requests_set_the_gate_and_the_published_limit(adapter_env):
    adapter, _ = await SessionAdapterEngine.from_args(
        ARGS + ["--session-requests", "5"]
    )
    # The gate lets in R requests; the adapter still holds S sessions.
    assert os.environ[ENGINE_REQUEST_LIMIT_ENV] == "5"
    assert adapter.max_sessions == 3
    assert (await adapter.start(0)).llm.max_num_seqs == 5


@pytest.mark.parametrize(
    "argv",
    [
        ["--session-service", "no-port"],
        ["--session-service", "host:port"],
        ["--max-sessions", "0"],
        ["--session-requests", "2"],
        ["--release-timeout", "0"],
        ["--release-timeout", "-1"],
        ["--release-timeout", "nan"],
        ["--release-timeout", "soon"],
        ["--open-retry-timeout", "-1"],
        ["--draft-api", "10.0.0.2"],
        ["--node-rank", "-1"],
        ["--node-rank", "one"],
        ["--node-rank", ""],
    ],
)
async def test_bad_adapter_arguments_are_refused(adapter_env, argv):
    with pytest.raises(SystemExit):
        await SessionAdapterEngine.from_args(ARGS + argv)


@pytest.mark.parametrize(
    "value, rank",
    [(None, 0), ("0", 0), ("2", 2)],
)
def test_the_node_rank_defaults_to_dynamo_rank(adapter_env, value, rank):
    if value is not None:
        adapter_env.setenv(NODE_RANK_ENV, value)
    assert parse_args(ARGS).node_rank == rank
    # The flag wins.
    assert parse_args(ARGS + ["--node-rank", "1"]).node_rank == 1


@pytest.mark.parametrize("value", ["", "one", "-1", " 1"])
def test_a_bad_dynamo_rank_is_an_error_not_rank_0(monkeypatch, capsys, value):
    monkeypatch.setenv(NODE_RANK_ENV, value)
    with pytest.raises(SystemExit):
        parse_args(ARGS)
    assert NODE_RANK_ENV in capsys.readouterr().err


async def test_a_standby_rank_builds_no_adapter(adapter_env):
    with pytest.raises(ValueError, match="standby"):
        SessionAdapterEngine.from_parsed(parse_args(ARGS + ["--node-rank", "1"]))
