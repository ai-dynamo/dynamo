# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the realtime Omni handler's duplex session bridge.

These exercise RealtimeOmniHandler in isolation (no frontend, no engine): a
fake duplex session records the commands it receives and answers each commit
with vLLM-Omni's typed session events, and we assert the OpenAI-spec server
events the handler emits, including PCM16 round-tripping.
"""

from __future__ import annotations

import asyncio
import base64
import itertools
import sys
import warnings

import numpy as np
import pytest

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore", message="'audioop' is deprecated", category=DeprecationWarning
    )
    try:
        # Importing the omni package pulls omni_handler -> vllm_omni.
        from vllm_omni.engine.duplex.config import DuplexSessionConfig
        from vllm_omni.engine.duplex.events import (
            ErrorEvent,
            InputCommitted,
            Listen,
            SessionClosed,
        )
        from vllm_omni.engine.duplex.messages import DuplexSessionError
        from vllm_omni.protocol.duplex import RealtimeInputDefaults

        from dynamo.vllm.omni import realtime_utils
        from dynamo.vllm.omni.realtime_handler import (
            INPUT_SAMPLE_RATE_HZ,
            MAX_AUDIO_CHUNK_BYTES,
            RealtimeOmniHandler,
            decode_pcm16,
        )
        from tests.utils.realtime_omni import FakeDuplexSession as _FakeSession
    except (ImportError, ModuleNotFoundError):
        pytest.skip("vLLM omni dependencies not available", allow_module_level=True)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.multimodal,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.timeout(30),
    pytest.mark.filterwarnings("ignore:'audioop' is deprecated:DeprecationWarning"),
]

MODEL_NAME = "omni-realtime-unit"


class _FakeContext:
    """Minimal Context stand-in; the handler calls is_stopped() and id()."""

    def __init__(self, stopped: bool = False) -> None:
        self._stopped = asyncio.Event()
        if stopped:
            self._stopped.set()

    def stop(self) -> None:
        self._stopped.set()

    def is_stopped(self) -> bool:
        return self._stopped.is_set()

    async def async_killed_or_stopped(self) -> bool:
        await self._stopped.wait()
        return True

    def id(self) -> str:
        return "ctx-unit"


class _SessionLimits:
    def __init__(self, max_sessions: int) -> None:
        self.max_sessions = max_sessions


class _FakeEngine:
    """Stands in for DuplexOmni: opens a new ``_FakeSession`` per call."""

    def __init__(
        self,
        open_error: Exception | None = None,
        max_sessions: int = 8,
        **session_kwargs,
    ):
        self.open_error = open_error
        self.duplex_session_config = _SessionLimits(max_sessions)
        self.session_kwargs = session_kwargs
        self._response_numbers = itertools.count(1)
        self.opened: list[DuplexSessionConfig] = []
        self.sessions: list[_FakeSession] = []

    async def open_session(self, config: DuplexSessionConfig):
        self.opened.append(config)
        if self.open_error is not None:
            raise self.open_error
        session = _FakeSession(
            response_numbers=self._response_numbers,
            text_only=config.modalities is not None
            and "audio" not in config.modalities,
            **self.session_kwargs,
        )
        self.sessions.append(session)
        return session


def _make_handler(engine, **kwargs):
    return RealtimeOmniHandler(engine_client=engine, model_name=MODEL_NAME, **kwargs)


async def _iter(events):
    for ev in events:
        yield ev


async def _drive(handler, events, context):
    return [event async for event in handler.generate(_iter(events), context)]


def _audio_b64(n: int = 16) -> str:
    return base64.b64encode(
        np.linspace(-8000, 8000, n, dtype=np.int16).tobytes()
    ).decode()


def test_full_turn_event_sequence():
    # Input PCM16 chunk: a short ramp, base64-encoded like the wire format.
    pcm16 = np.linspace(-8000, 8000, 64, dtype=np.int16).tobytes()
    audio_b64 = base64.b64encode(pcm16).decode("utf-8")

    engine = _FakeEngine(text="hi there")
    handler = _make_handler(engine)

    events = [
        {
            "type": "session.update",
            "session": {"type": "realtime", "model": MODEL_NAME},
        },
        {"type": "input_audio_buffer.append", "audio": audio_b64},
        {"type": "input_audio_buffer.commit"},
    ]

    out = asyncio.run(_drive(handler, events, _FakeContext()))
    types = [e["type"] for e in out]

    assert types == [
        "session.updated",
        "response.created",
        "response.output_audio_transcript.delta",
        "response.output_audio.delta",
        "response.output_audio.delta",
        "response.output_audio.done",
        "response.done",
    ]
    assert out[0]["session"]["model"] == MODEL_NAME

    session = engine.sessions[0]
    assert ("append", "pcm16", INPUT_SAMPLE_RATE_HZ) in session.commands
    assert ("commit", True) in session.commands
    assert session.closed

    # response ids are consistent across the turn's frames.
    response_id = out[1]["response"]["id"]
    for e in out[2:-1]:
        assert e["response_id"] == response_id
    assert out[-1]["response"]["id"] == response_id
    assert out[-1]["response"]["status"] == "completed"

    assert out[2]["delta"] == "hi there"

    # Concatenated audio deltas decode back to the input PCM16 (echo round-trip).
    deltas = b"".join(
        base64.b64decode(e["delta"])
        for e in out
        if e["type"] == "response.output_audio.delta"
    )
    assert deltas == pcm16


@pytest.mark.parametrize("rejected", [False, True])
def test_commit_waits_for_a_response_created_after_heartbeat(rejected):
    engine = _FakeEngine(defer_response_created=True, reject_before_response=rejected)
    handler = _make_handler(engine)
    events = [
        {"type": "input_audio_buffer.append", "audio": _audio_b64()},
        {"type": "input_audio_buffer.commit"},
    ]
    out = asyncio.run(
        asyncio.wait_for(_drive(handler, events, _FakeContext()), timeout=5)
    )
    assert engine.sessions[0].heartbeat_before_response
    if rejected:
        assert [event["type"] for event in out] == ["error"]
        assert out[0]["error"]["code"] == "internal_error"
        assert engine.sessions[0].closed
        return
    assert out[0]["type"] == "response.created"
    assert out[-1]["type"] == "response.done"
    assert out[-1]["response"]["status"] == "completed"
    assert not [event for event in out if event["type"] == "error"]


@pytest.mark.parametrize("outcome", ["no_response", "listen"])
def test_commit_with_explicit_no_response_closes_the_turn(monkeypatch, outcome):
    async def commit_without_response(session, *, create_response=None):
        session.commands.append(("commit", create_response))
        event = (
            InputCommitted(details={"no_response": True})
            if outcome == "no_response"
            else Listen()
        )
        session._events.put_nowait(event)

    monkeypatch.setattr(_FakeSession, "commit", commit_without_response)
    engine = _FakeEngine(max_sessions=1)
    handler = _make_handler(engine)
    events = [
        {"type": "input_audio_buffer.append", "audio": _audio_b64()},
        {"type": "input_audio_buffer.commit"},
    ]
    out = asyncio.run(
        asyncio.wait_for(_drive(handler, events, _FakeContext()), timeout=5)
    )
    assert out == []
    assert engine.sessions[0].closed
    assert handler.reserve_slot()


@pytest.mark.parametrize("client_selects_text", [False, True])
@pytest.mark.parametrize(
    "text_as_transcript", [False, True], ids=["text_delta", "qwen_transcript_delta"]
)
def test_text_only_response_uses_text_events(client_selects_text, text_as_transcript):
    engine = _FakeEngine(
        text_as_transcript=text_as_transcript, text_chunks=("hel", "lo")
    )
    handler = _make_handler(
        engine,
        default_output_modalities=["audio"] if client_selects_text else ["text"],
        emit_transcript=False,
    )
    events = (
        [{"type": "session.update", "session": {"output_modalities": ["text"]}}]
        if client_selects_text
        else []
    )
    events.extend(
        [
            {"type": "input_audio_buffer.append", "audio": _audio_b64()},
            {"type": "input_audio_buffer.commit"},
        ]
    )
    out = asyncio.run(
        asyncio.wait_for(_drive(handler, events, _FakeContext()), timeout=5)
    )
    response_events = [event for event in out if event["type"] != "session.updated"]
    assert [event["type"] for event in response_events] == [
        "response.created",
        "response.output_text.delta",
        "response.output_text.delta",
        "response.output_text.done",
        "response.done",
    ]
    assert response_events[0]["response"]["output_modalities"] == ["text"]
    assert "".join(event["delta"] for event in response_events[1:3]) == "hello"
    assert response_events[3]["text"] == "hello"
    assert response_events[3]["item_id"] == response_events[1]["item_id"]
    assert response_events[-1]["response"]["output"][0]["content"] == [
        {"type": "output_text", "text": "hello"}
    ]
    assert response_events[-1]["response"]["output_modalities"] == ["text"]
    assert response_events[-1]["response"]["status"] == "completed"


def test_unknown_client_events_are_ignored():
    engine = _FakeEngine()
    handler = _make_handler(engine, emit_transcript=False)
    events = [
        {"type": "session.update", "session": {"model": MODEL_NAME}},
        {"type": "conversation.item.create", "item": {}},
        {"type": "response.cancel"},
    ]
    out = asyncio.run(_drive(handler, events, _FakeContext()))
    # Only the session.updated echo; no turn started, no error frame.
    assert [e["type"] for e in out] == ["session.updated"]
    assert len(engine.opened) == 1
    assert engine.sessions[0].closed
    assert not [c for c in engine.sessions[0].commands if c[0] == "commit"]


def test_stopped_context_emits_no_turn():
    engine = _FakeEngine()
    handler = _make_handler(engine)
    events = [
        {"type": "input_audio_buffer.append", "audio": _audio_b64()},
        {"type": "input_audio_buffer.commit"},
    ]
    out = asyncio.run(_drive(handler, events, _FakeContext(stopped=True)))
    assert out == []
    assert engine.opened == []


@pytest.mark.parametrize(
    "session, default, expected",
    [
        ({"model": MODEL_NAME, "output_modalities": ["text"]}, ["audio"], ["text"]),
        ({"model": MODEL_NAME, "modalities": ["text"]}, ["audio"], ["text"]),
        ({"model": MODEL_NAME}, ["AUDIO"], ["audio"]),  # worker default applies
        (
            {"model": MODEL_NAME},
            None,
            DuplexSessionConfig(model=MODEL_NAME).modalities,
        ),  # engine default
    ],
)
def test_session_output_modalities_forwarded_to_engine(session, default, expected):
    engine = _FakeEngine()
    handler = _make_handler(engine, default_output_modalities=default)
    # A common OpenAI Realtime client default; server VAD must stay off.
    vad = {"type": "server_vad"}
    events = [
        {
            "type": "session.update",
            "session": {
                **session,
                "turn_detection": vad,
                "audio": {"input": {"format": "pcm16", "turn_detection": vad}},
            },
        },
        {"type": "input_audio_buffer.append", "audio": _audio_b64()},
        {
            "type": "session.update",
            "session": {"output_modalities": ["audio"], "turn_detection": vad},
        },
        {"type": "input_audio_buffer.commit"},
    ]
    asyncio.run(_drive(handler, events, _FakeContext()))
    assert len(engine.opened) == 1
    assert engine.opened[0].modalities == expected
    assert "realtime_turn_detection" not in engine.opened[0].extra_body
    assert (
        engine.opened[0].extra_body["realtime_session_payload"]["input_audio_format"]
        == "pcm16"
    )
    assert ("update", {"output_modalities": ["audio"]}) in engine.sessions[0].commands


@pytest.mark.parametrize("while_open", [False, True])
def test_acknowledged_settings_carry_over_to_the_next_turn(while_open):
    engine = _FakeEngine()
    handler = _make_handler(engine)
    initial = {
        "instructions": "Keep this.",
        "voice": "Ethan",
        "max_output_tokens": 16,
        "modalities": ["audio"],
        "audio": {
            "input": {"format": {"type": "audio/pcm", "rate": 24_000}},
            "output": {"format": "g711_ulaw", "sample_rate_hz": 8_000},
        },
        "extra_body": {"first_setting": True},
    }
    patch = {
        "output_modalities": ["text"],
        "max_response_output_tokens": 128,
        "audio": {"output": {"speed": 1.25}},
        "extra_body": {"second_setting": True},
    }
    append = {"type": "input_audio_buffer.append", "audio": _audio_b64()}
    events = [
        {"type": "session.update", "session": initial},
        *([append] if while_open else []),
        {"type": "session.update", "session": patch},
        *([] if while_open else [append]),
        {"type": "input_audio_buffer.commit"},
        append,
        {"type": "input_audio_buffer.commit"},
    ]
    out = asyncio.run(
        asyncio.wait_for(_drive(handler, events, _FakeContext()), timeout=5)
    )
    assert not [event for event in out if event["type"] == "error"], out
    assert [event["type"] for event in out].count("response.done") == 2
    first, second = engine.opened
    assert first.instructions == second.instructions == "Keep this."
    assert first.voice == second.voice == "Ethan"
    assert first.max_tokens == 16
    assert first.modalities == ["audio"]
    assert first.speed is None
    assert second.max_tokens == 128
    assert second.modalities == ["text"]
    assert second.speed == 1.25
    assert second.response_format == "pcm"
    assert second.extra_body["first_setting"] is True
    assert second.extra_body["second_setting"] is True
    wire = second.extra_body["realtime_session_payload"]
    assert wire["input_audio_format"] == "pcm16"
    assert wire["sample_rate_hz"] == 24_000
    defaults = RealtimeInputDefaults().with_session_payload(wire)
    assert defaults.input_audio_format == "pcm16"
    assert defaults.input_sample_rate_hz == 24_000
    assert defaults.output_audio_format == "g711_ulaw"
    assert defaults.output_sample_rate_hz == 8_000
    assert all(
        ("append", "pcm16", 24_000) in session.commands for session in engine.sessions
    )
    assert initial["audio"]["output"] == {
        "format": "g711_ulaw",
        "sample_rate_hz": 8_000,
    }
    if while_open:
        assert ("update", patch) in engine.sessions[0].commands


def test_refused_session_settings_are_not_stored():
    engine = _FakeEngine()
    handler = _make_handler(engine)
    events = [
        {
            "type": "session.update",
            "event_id": "evt_bad",
            "session": {"tool_result_timeout_s": -1},
        },
        {"type": "input_audio_buffer.append", "audio": _audio_b64()},
        {"type": "input_audio_buffer.commit"},
    ]
    out = asyncio.run(
        asyncio.wait_for(_drive(handler, events, _FakeContext()), timeout=5)
    )
    assert out[0]["type"] == "error"
    assert out[0]["error"]["code"] == "invalid_tool_result_timeout"
    assert out[0]["error"]["event_id"] == "evt_bad"
    assert "session.updated" not in [e["type"] for e in out]
    assert out[-1]["type"] == "response.done"
    assert "tool_result_timeout_s" not in engine.opened[0].extra_body


def test_update_refused_by_the_open_session_is_not_stored():
    engine = _FakeEngine(refuse_updates=True)
    handler = _make_handler(engine)
    turn = [
        {"type": "input_audio_buffer.append", "audio": _audio_b64()},
        {"type": "input_audio_buffer.commit"},
    ]
    events = [
        {"type": "input_audio_buffer.append", "audio": _audio_b64()},
        {
            "type": "session.update",
            "event_id": "evt_voice",
            "session": {"voice": "Ethan"},
        },
        {"type": "input_audio_buffer.commit"},
        *turn,
    ]
    out = asyncio.run(
        asyncio.wait_for(_drive(handler, events, _FakeContext()), timeout=5)
    )
    types = [e["type"] for e in out]
    assert "session.updated" not in types, types
    assert types[0] == "error"
    assert out[0]["error"]["code"] == "voice_update_after_audio_unsupported"
    assert out[0]["error"]["event_id"] == "evt_voice"
    assert types.count("response.done") == 2
    assert ("update", {"voice": "Ethan"}) in engine.sessions[0].commands
    assert engine.opened[1].voice is None


def test_each_update_waits_for_its_own_answer():
    # The session answers late. The first update's acknowledgement must not
    # count as the answer to the refused second update.
    engine = _FakeEngine(refuse_updates=True, reply_delay=0.01)
    handler = _make_handler(engine)
    events = [
        {"type": "input_audio_buffer.append", "audio": _audio_b64()},
        {"type": "session.update", "session": {"instructions": "Be brief."}},
        {"type": "session.update", "session": {"voice": "Ethan"}},
        {"type": "input_audio_buffer.commit"},
        {"type": "input_audio_buffer.append", "audio": _audio_b64()},
        {"type": "input_audio_buffer.commit"},
    ]
    out = asyncio.run(
        asyncio.wait_for(_drive(handler, events, _FakeContext()), timeout=5)
    )
    types = [e["type"] for e in out]
    assert types[:2] == ["session.updated", "error"], types
    assert types.count("session.updated") == 1
    assert engine.opened[1].instructions == "Be brief."
    assert engine.opened[1].voice is None


def test_stopped_context_ends_an_update_the_engine_never_answers():
    engine = _FakeEngine(refuse_updates=True, reply_delay=60, max_sessions=1)
    handler = _make_handler(engine)
    context = _FakeContext()
    events = [
        {"type": "input_audio_buffer.append", "audio": _audio_b64()},
        {"type": "session.update", "session": {"instructions": "Be brief."}},
        {"type": "input_audio_buffer.commit"},
    ]

    async def scenario():
        asyncio.get_running_loop().call_later(0.05, context.stop)
        return await _drive(handler, events, context)

    out = asyncio.run(asyncio.wait_for(scenario(), timeout=5))
    assert out == []
    session = engine.sessions[0]
    assert session.closed
    assert ("commit", True) not in session.commands
    assert handler.reserve_slot()


def test_stopped_context_releases_slot_with_input_iterator_still_open():
    engine = _FakeEngine(max_sessions=1)
    handler = _make_handler(engine)
    context = _FakeContext()

    async def scenario():
        waiting_for_input = asyncio.Event()
        input_closed = asyncio.Event()

        async def stream():
            try:
                yield {"type": "session.update", "session": {"model": MODEL_NAME}}
                waiting_for_input.set()
                await asyncio.Event().wait()
            finally:
                input_closed.set()

        async def consume():
            return [event async for event in handler.generate(stream(), context)]

        first = asyncio.create_task(consume())
        await waiting_for_input.wait()
        context.stop()
        out = await first
        assert input_closed.is_set()
        assert engine.sessions[0].closed
        assert handler._connections == 0
        next_out = await _drive(
            handler,
            [{"type": "session.update", "session": {"model": MODEL_NAME}}],
            _FakeContext(),
        )
        return out, next_out

    first, second = asyncio.run(asyncio.wait_for(scenario(), timeout=5))
    assert [event["type"] for event in first] == ["session.updated"]
    assert [event["type"] for event in second] == ["session.updated"]
    assert handler._connections == 0


@pytest.mark.parametrize("rate", [16_000, 24_000])
def test_append_uses_the_acknowledged_input_rate(rate):
    engine = _FakeEngine()
    handler = _make_handler(engine)
    settings = {"audio": {"input": {"format": {"type": "audio/pcm", "rate": rate}}}}
    audio = _audio_b64(2400)
    events = [
        {"type": "session.update", "session": settings},
        {"type": "input_audio_buffer.append", "audio": audio},
        {"type": "input_audio_buffer.commit"},
    ]
    out = asyncio.run(
        asyncio.wait_for(_drive(handler, events, _FakeContext()), timeout=5)
    )
    assert out[0]["type"] == "session.updated"
    assert out[0]["session"]["audio"]["input"]["format"]["rate"] == rate
    assert ("append", "pcm16", rate) in engine.sessions[0].commands
    echoed = b"".join(
        base64.b64decode(event["delta"])
        for event in out
        if event["type"] == "response.output_audio.delta"
    )
    assert echoed == base64.b64decode(audio)
    assert out[-1]["response"]["status"] == "completed"


def test_expired_audio_requires_clear_and_full_resend():
    engine = _FakeEngine()
    handler = _make_handler(engine)
    prefix, suffix = _audio_b64(48), _audio_b64(32)
    whole = base64.b64encode(
        base64.b64decode(prefix) + base64.b64decode(suffix)
    ).decode()

    async def scenario():
        loss_reported = asyncio.Event()

        async def stream():
            yield {"type": "input_audio_buffer.append", "audio": prefix}
            session = engine.sessions[0]
            session.closed = True
            session.close_reason = "idle_timeout"
            session._pending = b""
            session._events.put_nowait(SessionClosed(reason="idle_timeout"))
            await loss_reported.wait()
            yield {
                "type": "input_audio_buffer.append",
                "audio": suffix,
                "event_id": "suffix",
            }
            yield {"type": "input_audio_buffer.commit", "event_id": "partial_commit"}
            assert len(engine.sessions) == 1
            assert not [
                command for command in session.commands if command[0] == "commit"
            ]
            yield {"type": "input_audio_buffer.clear"}
            yield {"type": "input_audio_buffer.append", "audio": whole}
            yield {"type": "input_audio_buffer.commit"}

        out = []
        async for event in handler.generate(stream(), _FakeContext()):
            out.append(event)
            if event["type"] == "error":
                loss_reported.set()
        return out

    out = asyncio.run(asyncio.wait_for(scenario(), timeout=5))
    errors = [event["error"] for event in out if event["type"] == "error"]
    assert len(errors) == 3
    assert all(error["code"] == "input_audio_buffer_expired" for error in errors)
    assert errors[1]["event_id"] == "suffix"
    assert errors[2]["event_id"] == "partial_commit"
    assert len(engine.sessions) == 2
    assert [event["type"] for event in out].count("response.done") == 1
    echoed = b"".join(
        base64.b64decode(event["delta"])
        for event in out
        if event["type"] == "response.output_audio.delta"
    )
    assert echoed == base64.b64decode(whole)
    assert out[-1]["response"]["status"] == "completed"


@pytest.mark.parametrize("error_after_barrier", [False, True])
def test_previous_append_error_does_not_reject_a_live_update(
    monkeypatch, error_after_barrier
):
    append_audio = _FakeSession.append_audio
    heartbeat = _FakeSession.heartbeat

    def earlier_error(session):
        session._reply(
            ErrorEvent(code="previous_append_error", message="earlier append failed")
        )

    async def append_with_error(session, audio, **kwargs):
        await append_audio(session, audio, **kwargs)
        if not error_after_barrier:
            earlier_error(session)

    async def heartbeat_with_late_error(session):
        await heartbeat(session)
        if [command[0] for command in session.commands].count("heartbeat") == 1:
            earlier_error(session)

    monkeypatch.setattr(_FakeSession, "append_audio", append_with_error)
    if error_after_barrier:
        monkeypatch.setattr(_FakeSession, "heartbeat", heartbeat_with_late_error)
    engine = _FakeEngine(reply_delay=0.01)
    handler = _make_handler(engine)
    events = [
        {"type": "input_audio_buffer.append", "audio": _audio_b64()},
        {"type": "session.update", "session": {"instructions": "Be brief."}},
        {"type": "input_audio_buffer.commit"},
        {"type": "input_audio_buffer.append", "audio": _audio_b64()},
        {"type": "input_audio_buffer.commit"},
    ]
    out = asyncio.run(
        asyncio.wait_for(_drive(handler, events, _FakeContext()), timeout=5)
    )
    assert out[0]["error"]["code"] == "previous_append_error"
    assert out[1]["type"] == "session.updated"
    assert engine.opened[1].instructions == "Be brief."
    assert [command[0] for command in engine.sessions[0].commands][:3] == [
        "append",
        "heartbeat",
        "update",
    ]


@pytest.mark.parametrize("ending", ["closed", "eof"])
@pytest.mark.parametrize("report_error", [False, True])
def test_unconfirmed_live_update_is_not_adopted_at_eof(
    monkeypatch, ending, report_error
):
    update_session = _FakeSession.update

    async def reject_voice(session, settings):
        if "voice" not in settings:
            await update_session(session, settings)
            return
        session.commands.append(("update", settings))
        if report_error:
            session._reply(
                ErrorEvent(
                    code="voice_update_after_audio_unsupported", message="voice refused"
                )
            )
        session.closed = True
        session.close_reason = "engine_dead"
        session._reply(SessionClosed(reason="engine_dead"))

    monkeypatch.setattr(_FakeSession, "update", reject_voice)
    if ending == "eof":

        async def events_until_closed(session):
            while True:
                event = await session._events.get()
                if isinstance(event, SessionClosed):
                    return
                yield event

        monkeypatch.setattr(_FakeSession, "events", events_until_closed)
    engine = _FakeEngine(reply_delay=0.01)
    handler = _make_handler(engine)
    events = [
        {"type": "session.update", "session": {"instructions": "Keep this."}},
        {"type": "session.update", "session": {"voice": "Ethan"}},
        {"type": "input_audio_buffer.append", "audio": _audio_b64()},
        {"type": "input_audio_buffer.commit"},
        {"type": "input_audio_buffer.append", "audio": _audio_b64()},
        {"type": "input_audio_buffer.commit"},
    ]
    out = asyncio.run(
        asyncio.wait_for(_drive(handler, events, _FakeContext()), timeout=5)
    )
    assert [event["type"] for event in out].count("session.updated") == 1
    if report_error:
        assert any(
            event["type"] == "error"
            and event["error"]["code"] == "voice_update_after_audio_unsupported"
            for event in out
        )
    assert len(engine.opened) >= 2
    assert all(config.voice is None for config in engine.opened)
    assert all(config.instructions == "Keep this." for config in engine.opened)


@pytest.mark.parametrize("error_type", [ValueError, DuplexSessionError])
def test_initial_model_rejection_is_not_acknowledged_and_can_be_corrected(
    monkeypatch, error_type
):
    open_session = _FakeEngine.open_session

    class ModelSettingsError(error_type):
        code = "unsupported_tool_choice"

    async def open_with_model_validation(engine, config):
        if config.extra_body.get("realtime_tool_choice") == "none":
            engine.opened.append(config)
            message = "this model does not support tool_choice none"
            if error_type is DuplexSessionError:
                raise ModelSettingsError(message, code="unsupported_tool_choice")
            raise ModelSettingsError(message)
        return await open_session(engine, config)

    monkeypatch.setattr(_FakeEngine, "open_session", open_with_model_validation)
    engine = _FakeEngine()
    handler = _make_handler(engine)
    events = [
        {
            "type": "session.update",
            "event_id": "bad_settings",
            "session": {"tool_choice": "none"},
        },
        {"type": "session.update", "session": {"instructions": "Use defaults."}},
        {"type": "input_audio_buffer.append", "audio": _audio_b64()},
        {"type": "input_audio_buffer.commit"},
    ]
    out = asyncio.run(
        asyncio.wait_for(_drive(handler, events, _FakeContext()), timeout=5)
    )
    assert out[0]["type"] == "error"
    assert out[0]["error"]["code"] == "unsupported_tool_choice"
    assert out[0]["error"]["event_id"] == "bad_settings"
    assert out[1]["type"] == "session.updated"
    assert [event["type"] for event in out].count("session.updated") == 1
    assert "realtime_tool_choice" not in engine.opened[1].extra_body
    assert engine.opened[1].instructions == "Use defaults."
    assert out[-1]["response"]["status"] == "completed"


@pytest.mark.parametrize("after_append", [False, True])
@pytest.mark.parametrize("tool_field", ["tools", "extra_body"])
def test_tool_declarations_are_rejected_without_storing_them(after_append, tool_field):
    engine = _FakeEngine()
    handler = _make_handler(engine)
    append = {"type": "input_audio_buffer.append", "audio": _audio_b64()}
    tools = [{"type": "function", "name": "weather", "parameters": {"type": "object"}}]
    settings = (
        {"tools": tools}
        if tool_field == "tools"
        else {"extra_body": {"realtime_tools": tools}}
    )
    events = [
        *([append] if after_append else []),
        {"type": "session.update", "event_id": "tools", "session": settings},
        {"type": "session.update", "session": {"tools": []}},
        *([] if after_append else [append]),
        {"type": "input_audio_buffer.commit"},
    ]
    out = asyncio.run(
        asyncio.wait_for(_drive(handler, events, _FakeContext()), timeout=5)
    )
    assert out[0]["type"] == "error"
    assert out[0]["error"]["event_id"] == "tools"
    assert "tool" in out[0]["error"]["message"].lower()
    assert [event["type"] for event in out].count("session.updated") == 1
    assert all(not config.extra_body.get("realtime_tools") for config in engine.opened)
    assert not any(
        command[0] == "update" and command[1].get("tools")
        for session in engine.sessions
        for command in session.commands
    )
    assert out[-1]["response"]["status"] == "completed"


def test_turn_responses_forwarded_in_order():
    engine = _FakeEngine()
    handler = _make_handler(engine)
    events = [
        {"type": "session.update", "session": {"model": MODEL_NAME}},
        {"type": "input_audio_buffer.append", "audio": _audio_b64()},
        {"type": "input_audio_buffer.commit"},
        {"type": "input_audio_buffer.append", "audio": _audio_b64()},
        {"type": "input_audio_buffer.commit"},
    ]
    out = asyncio.run(
        asyncio.wait_for(_drive(handler, events, _FakeContext()), timeout=5)
    )

    assert not [e for e in out if e["type"] == "error"], out
    assert len(engine.opened) == 2
    for session in engine.sessions:
        assert [c for c in session.commands if c[0] == "commit"] == [("commit", True)]
        assert session.closed
    created = [e["response"]["id"] for e in out if e["type"] == "response.created"]
    done = [e["response"]["id"] for e in out if e["type"] == "response.done"]
    assert len(created) == 2, created
    assert created == done, (created, done)

    first_done = next(
        i
        for i, e in enumerate(out)
        if e["type"] == "response.done" and e["response"]["id"] == created[0]
    )
    second_created = next(
        i
        for i, e in enumerate(out)
        if e["type"] == "response.created" and e["response"]["id"] == created[1]
    )
    assert first_done < second_created


@pytest.mark.parametrize(
    "modalities, text_as_transcript",
    [(["audio"], False), (["text"], False), (["text"], True)],
    ids=["audio", "text_delta", "qwen_transcript_delta"],
)
@pytest.mark.parametrize(
    "session_kwargs, code, message",
    [
        # The engine reports an error and ends the response as failed.
        ({"fail": True}, "internal_error", "boom"),
        # The engine closes the session mid-response with no error event.
        ({"drop": True}, "omni_generation_error", "engine_dead"),
    ],
    ids=["failed_response", "session_closed_mid_response"],
)
def test_engine_failure_emits_error_and_failed_response_done(
    session_kwargs, code, message, modalities, text_as_transcript
):
    # A failure sends a top-level `error` (no response_id) and a terminal
    # response.done(status=failed) that closes the response by its id.
    handler = _make_handler(
        _FakeEngine(
            **session_kwargs,
            text_chunks=("par", "tial"),
            text_as_transcript=text_as_transcript,
        ),
        default_output_modalities=modalities,
    )
    events = [
        {"type": "session.update", "session": {"model": MODEL_NAME}},
        {"type": "input_audio_buffer.append", "audio": _audio_b64()},
        {"type": "input_audio_buffer.commit"},
    ]
    out = asyncio.run(
        asyncio.wait_for(_drive(handler, events, _FakeContext()), timeout=5)
    )
    types = [e["type"] for e in out]

    response_id = next(e for e in out if e["type"] == "response.created")["response"][
        "id"
    ]

    errors = [e for e in out if e["type"] == "error"]
    assert len(errors) == 1
    assert errors[0]["error"]["code"] == code
    assert message in errors[0]["error"]["message"]

    done = next(e for e in out if e["type"] == "response.done")
    assert done["response"]["id"] == response_id  # correlatable, unlike `error`
    assert done["response"]["status"] == "failed"
    assert done["response"]["status_details"]["type"] == "failed"
    assert (
        done["response"]["status_details"]["error"]["code"] == "omni_generation_error"
    )
    assert types.index("error") < types.index("response.done")
    assert done["response"]["output_modalities"] == modalities
    if modalities == ["text"]:
        deltas = [e for e in out if e["type"] == "response.output_text.delta"]
        text_done = [e for e in out if e["type"] == "response.output_text.done"]
        assert [e["delta"] for e in deltas] == ["par", "tial"]
        assert len(text_done) == 1
        assert text_done[0]["text"] == "partial"
        assert all(e["response_id"] == response_id for e in [*deltas, *text_done])
        item_id = deltas[0]["item_id"]
        assert all(e["item_id"] == item_id for e in [*deltas, *text_done])
        assert done["response"]["output"] == [
            {
                "id": item_id,
                "object": "realtime.item",
                "type": "message",
                "status": "incomplete",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "partial"}],
            }
        ]
        assert types.index("response.output_text.done") < types.index("response.done")
        assert not any("audio" in event_type for event_type in types)


@pytest.mark.parametrize(
    "command, response_started",
    [
        ("commit", False),
        ("heartbeat", False),
        ("heartbeat", True),
        ("precommit_heartbeat", False),
    ],
    ids=[
        "commit_rejected",
        "heartbeat_rejected",
        "heartbeat_rejected_after_response",
        "precommit_fence_rejected",
    ],
)
def test_command_submission_failure_ends_the_response(
    monkeypatch, command, response_started
):
    engine = _FakeEngine(hang=True, max_sessions=1)
    handler = _make_handler(engine)
    response_seen = asyncio.Event()

    heartbeat = _FakeSession.heartbeat

    async def reject_command(session, **kwargs):
        if command == "heartbeat" and not any(
            c[0] == "commit" for c in session.commands
        ):
            await heartbeat(session)
            return
        if response_started:
            await response_seen.wait()
        raise DuplexSessionError("command queue is full", code="engine_backpressure")

    monkeypatch.setattr(
        _FakeSession,
        "heartbeat" if command == "precommit_heartbeat" else command,
        reject_command,
    )
    events = [
        {"type": "input_audio_buffer.append", "audio": _audio_b64()},
        {"type": "input_audio_buffer.commit"},
    ]

    async def scenario():
        out = []
        async for event in handler.generate(_iter(events), _FakeContext()):
            out.append(event)
            if event["type"] == "response.created":
                response_seen.set()
        return out

    out = asyncio.run(asyncio.wait_for(scenario(), timeout=5))
    if response_started:
        assert [e["type"] for e in out] == [
            "response.created",
            "error",
            "response.done",
        ]
        assert out[-1]["response"]["id"] == out[0]["response"]["id"]
        assert out[-1]["response"]["status"] == "failed"
        error = out[1]
        assert ("cancel_response",) in engine.sessions[0].commands
    else:
        assert [e["type"] for e in out] == ["error"]
        error = out[0]
    assert error["error"]["code"] == "omni_generation_error"
    assert "command queue is full" in error["error"]["message"]
    assert engine.sessions[0].closed
    assert handler.reserve_slot()


def test_session_closed_before_response_reports_an_error():
    # The commit gets an error even though no response was created; there is
    # no response.done because the client never saw response.created.
    handler = _make_handler(_FakeEngine(drop_before_response=True))
    events = [
        {"type": "input_audio_buffer.append", "audio": _audio_b64()},
        {"type": "input_audio_buffer.commit"},
    ]
    out = asyncio.run(
        asyncio.wait_for(_drive(handler, events, _FakeContext()), timeout=5)
    )
    assert [e["type"] for e in out] == ["error"], out
    assert out[0]["error"]["code"] == "omni_generation_error"
    assert "engine_dead" in out[0]["error"]["message"]


def test_stopped_context_ends_a_turn_the_engine_never_answers():
    engine = _FakeEngine(hang=True, max_sessions=1)
    handler = _make_handler(engine)
    context = _FakeContext()
    events = [
        {"type": "input_audio_buffer.append", "audio": _audio_b64()},
        {"type": "input_audio_buffer.commit"},
    ]

    async def scenario():
        async for event in handler.generate(_iter(events), context):
            if event["type"] == "response.created":
                context.stop()

    asyncio.run(asyncio.wait_for(scenario(), timeout=5))
    session = engine.sessions[0]
    assert session.closed
    assert ("cancel_response",) in session.commands
    assert handler.reserve_slot()


def test_teardown_closes_the_session():
    engine = _FakeEngine(hang=True)
    handler = _make_handler(engine)
    events = [
        {"type": "session.update", "session": {"model": MODEL_NAME}},
        {"type": "input_audio_buffer.append", "audio": _audio_b64()},
        {"type": "input_audio_buffer.commit"},
    ]

    async def disconnect_mid_response():
        gen = handler.generate(_iter(events), _FakeContext())
        async for event in gen:
            if event["type"] == "response.created":
                break
        await gen.aclose()

    asyncio.run(disconnect_mid_response())
    session = engine.sessions[0]
    assert session.closed
    assert ("cancel_response",) in session.commands


def test_slot_is_held_until_the_session_close_completes():
    gate = asyncio.Event()
    engine = _FakeEngine(max_sessions=1, close_gate=gate)
    handler = _make_handler(engine)
    events = [
        {"type": "input_audio_buffer.append", "audio": _audio_b64()},
        {"type": "input_audio_buffer.commit"},
    ]

    async def scenario():
        gen = handler.generate(_iter(events), _FakeContext())
        async for event in gen:
            if event["type"] == "response.done":
                break
        # Let the turn reach the blocked close before the client leaves.
        while ("close", "client_close") not in engine.sessions[0].commands:
            await asyncio.sleep(0.01)
        leaving = asyncio.create_task(gen.aclose())
        await asyncio.sleep(0.05)
        held = not handler.reserve_slot()
        gate.set()
        await leaving
        return held

    assert asyncio.run(asyncio.wait_for(scenario(), timeout=5))
    assert engine.sessions[0].closed
    assert handler.reserve_slot()


def test_session_capacity_rejection_ends_the_connection():
    error = DuplexSessionError(
        "duplex_session_capacity_exhausted: limit=1", code="resource_exhausted"
    )
    handler = _make_handler(_FakeEngine(open_error=error))
    events = [
        {"type": "session.update", "session": {"model": MODEL_NAME}},
        {"type": "input_audio_buffer.append", "audio": _audio_b64()},
        {"type": "input_audio_buffer.commit"},
    ]
    out = asyncio.run(
        asyncio.wait_for(_drive(handler, events, _FakeContext()), timeout=5)
    )
    assert [e["type"] for e in out] == ["error"], out
    assert out[0]["error"]["code"] == "resource_exhausted"


def test_connection_keeps_its_slot_between_turns():
    engine = _FakeEngine(max_sessions=1)
    handler = _make_handler(engine)
    turn = [
        {"type": "input_audio_buffer.append", "audio": _audio_b64()},
        {"type": "input_audio_buffer.commit"},
    ]

    async def scenario():
        first_answered = asyncio.Event()
        second_refused = asyncio.Event()

        async def first_stream():
            for ev in turn:
                yield ev
            await first_answered.wait()
            await second_refused.wait()
            for ev in turn:
                yield ev

        async def first_connection():
            out = []
            async for event in handler.generate(first_stream(), _FakeContext()):
                out.append(event)
                if event["type"] == "response.done":
                    first_answered.set()
            return out

        task = asyncio.create_task(first_connection())
        await first_answered.wait()
        refused = await _drive(handler, turn, _FakeContext())
        second_refused.set()
        first = await task
        third = await _drive(handler, turn, _FakeContext())
        return first, refused, third

    first, refused, third = asyncio.run(asyncio.wait_for(scenario(), timeout=5))
    assert [e["type"] for e in first].count("response.done") == 2
    assert [e["type"] for e in refused] == ["error"]
    assert refused[0]["error"]["code"] == "resource_exhausted"
    assert third[-1]["type"] == "response.done"
    assert len(engine.opened) == 3


def test_clear_discards_uncommitted_input():
    engine = _FakeEngine()
    handler = _make_handler(engine)
    events = [
        {"type": "input_audio_buffer.append", "audio": _audio_b64()},
        {"type": "input_audio_buffer.clear"},
        {"type": "input_audio_buffer.commit"},
    ]
    out = asyncio.run(
        asyncio.wait_for(_drive(handler, events, _FakeContext()), timeout=5)
    )
    assert [e["type"] for e in out] == ["error"], out
    assert out[0]["error"]["code"] == "input_audio_buffer_empty"
    assert [c[0] for c in engine.sessions[0].commands] == [
        "append",
        "clear",
        "heartbeat",
        "commit",
        "heartbeat",
        "close",
    ]


@pytest.mark.parametrize(
    "engine_version", ["0.34.0", "0.35.0", "0.35.0.dev0+g1f5a4c31fb", "0.36.0"]
)
def test_realtime_encoder_workaround_is_limited_to_034_and_035(
    monkeypatch, engine_version
):
    monkeypatch.setattr(realtime_utils, "version", lambda _: engine_version)
    upstream_engine = object()
    monkeypatch.setattr(
        realtime_utils.DuplexOmni,
        "_create_engine",
        lambda self, **kwargs: upstream_engine,
    )
    monkeypatch.setattr(realtime_utils, "DuplexOmniEngine", lambda **kwargs: kwargs)
    engine = realtime_utils.RealtimeDuplexOmni.__new__(
        realtime_utils.RealtimeDuplexOmni
    )
    created = engine._create_engine(model="test-model")
    if not engine_version.startswith(("0.34.", "0.35.")):
        assert created is upstream_engine
        return
    assert created["model"] == "test-model"
    monkeypatch.setitem(sys.modules, "av", None)
    encoder = created["duplex_audio_encoder"]
    samples = np.array([0.0, 0.5, -0.5, 1.5], dtype=np.float32)
    for _ in range(2):
        encoded = encoder(samples, 24_000, "pcm", None)
        assert np.frombuffer(base64.b64decode(encoded), dtype="<i2").tolist() == [
            0,
            16383,
            -16383,
            32767,
        ]
    assert encoder(samples, 24_000, "wav", None) is None


class TestDecodePcm16:
    """decode_pcm16 never raises: a chunk it cannot use is dropped, not fatal."""

    def test_valid_chunk_round_trips(self):
        pcm16 = np.linspace(-8000, 8000, 64, dtype=np.int16).tobytes()
        assert decode_pcm16(base64.b64encode(pcm16).decode()) == pcm16

    def test_drops_malformed_base64(self):
        assert decode_pcm16("a") is None

    def test_drops_whitespace_wrapped_base64(self):
        # Pins validate=True: permissive b64decode strips the newlines and
        # returns 16 bytes, so dropping the flag fails this.
        wrapped = base64.encodebytes(b"\x00\x01" * 8).decode()
        assert decode_pcm16(wrapped) is None

    @pytest.mark.parametrize("audio", [123, {"a": 1}, [1, 2], 1.5])
    def test_drops_non_string_audio(self, audio):
        # b64decode raises TypeError for these, which `except ValueError` does
        # not catch -- unguarded it escapes handle and kills the session.
        assert decode_pcm16(audio) is None

    @pytest.mark.parametrize("audio", ["", None, 0])
    def test_falsy_payloads_are_not_audio(self, audio):
        assert decode_pcm16(audio) is None

    def test_drops_odd_length_chunk(self):
        assert decode_pcm16(base64.b64encode(b"\x00\x01\x02").decode()) is None

    def test_drops_oversized_chunk(self):
        oversized = base64.b64encode(b"\x00" * (MAX_AUDIO_CHUNK_BYTES + 2)).decode()
        assert decode_pcm16(oversized) is None

    def test_accepts_a_chunk_at_the_cap(self):
        at_cap = base64.b64encode(b"\x00" * MAX_AUDIO_CHUNK_BYTES).decode()
        pcm16 = decode_pcm16(at_cap)
        assert pcm16 is not None and len(pcm16) == MAX_AUDIO_CHUNK_BYTES


class TestRejectedAudioReporting:
    """A rejected chunk is reported to the client and leaves the session alive."""

    @pytest.mark.parametrize(
        "audio, reason",
        [
            (123, "non-string"),
            ("a", "malformed base64"),
            (base64.encodebytes(b"\x00\x01" * 8).decode(), "whitespace-wrapped"),
            (base64.b64encode(b"\x00\x01\x02").decode(), "odd-length"),
        ],
    )
    def test_rejected_chunk_emits_an_error_and_completes(self, audio, reason):
        handler = _make_handler(_FakeEngine())
        events = [
            {"type": "input_audio_buffer.append", "audio": audio, "event_id": "evt_1"},
            {"type": "input_audio_buffer.append", "audio": _audio_b64()},
            {"type": "input_audio_buffer.commit"},
        ]

        out = asyncio.run(_drive(handler, events, _FakeContext()))
        types = [e["type"] for e in out]

        errors = [e for e in out if e["type"] == "error"]
        assert len(errors) == 1, f"{reason} chunk was dropped silently"
        assert errors[0]["error"]["code"] == "invalid_audio"
        assert errors[0]["error"]["event_id"] == "evt_1"
        # The session survives: one bad frame must not tear down the connection.
        assert "response.done" in types

    def test_valid_chunk_emits_no_error(self):
        handler = _make_handler(_FakeEngine())
        events = [
            {"type": "input_audio_buffer.append", "audio": _audio_b64(64)},
            {"type": "input_audio_buffer.commit"},
        ]

        out = asyncio.run(_drive(handler, events, _FakeContext()))

        assert not [e for e in out if e["type"] == "error"]
        assert out[-1]["type"] == "response.done"

    def test_empty_payload_is_not_reported_as_an_error(self):
        # An empty append carries no audio but is not a client mistake.
        engine = _FakeEngine()
        handler = _make_handler(engine)
        events = [{"type": "input_audio_buffer.append", "audio": ""}]

        out = asyncio.run(_drive(handler, events, _FakeContext()))

        assert out == []
        assert engine.opened == []
