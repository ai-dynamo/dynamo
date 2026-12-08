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

import numpy as np
import pytest

try:
    # Importing the omni package pulls omni_handler -> vllm_omni.
    from vllm_omni.engine.duplex.config import DuplexSessionConfig
    from vllm_omni.engine.duplex.events import (
        AudioDelta,
        AudioDone,
        ErrorEvent,
        ResponseCreated,
        ResponseDone,
        SessionClosed,
        SessionHeartbeatAck,
        SessionUpdated,
        TranscriptDelta,
    )
    from vllm_omni.engine.duplex.messages import DuplexSessionError

    from dynamo.vllm.omni.realtime_handler import (
        INPUT_SAMPLE_RATE_HZ,
        MAX_AUDIO_CHUNK_BYTES,
        RealtimeOmniHandler,
        decode_pcm16,
        encode_model_audio,
    )
except (ImportError, ModuleNotFoundError):
    pytest.skip("vLLM omni dependencies not available", allow_module_level=True)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.multimodal,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.timeout(30),
]

MODEL_NAME = "omni-realtime-unit"
# Response numbers, unique across the fake sessions of a test run.
_RESPONSE_NUMBERS = itertools.count(1)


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


class _FakeSession:
    """Records commands; answers each commit like a vLLM-Omni 0.34 session.

    The response echoes the PCM16 appended since the last commit, split into
    two audio deltas and preceded by a transcript delta. ``response.created``
    is emitted while the commit is handled and the rest of the response a
    moment later, so client events can arrive while it runs. ``fail`` makes the
    response end with ``status: failed`` after an engine error; ``drop`` makes
    the engine close the session mid-response, as on engine death;
    ``drop_before_response`` closes it before ``response.created``; ``hang``
    leaves it in progress. ``refuse_updates`` answers an ``update`` that sets
    ``voice`` with an error and any other with ``session.updated``.
    ``reply_delay`` delivers those answers and heartbeat acknowledgements late,
    in command order, and ``close_gate`` holds ``close`` until it is set.

    Like the engine, the session counts audio it sent as still playing until
    ``ack_playback`` covers it, and drops input while it plays. A commit then
    finds an empty buffer and gets ``input_audio_buffer_empty``.
    """

    def __init__(
        self,
        text: str = "hello",
        fail: bool = False,
        drop: bool = False,
        drop_before_response: bool = False,
        hang: bool = False,
        refuse_updates: bool = False,
        reply_delay: float = 0.0,
        close_gate: asyncio.Event | None = None,
    ) -> None:
        self.text = text
        self.refuse_updates = refuse_updates
        self.reply_delay = reply_delay
        self.close_gate = close_gate
        self._replies: asyncio.Queue = asyncio.Queue()
        self._delivery: asyncio.Task | None = None
        self.fail = fail
        self.drop = drop
        self.drop_before_response = drop_before_response
        self.hang = hang
        self.commands: list[tuple] = []
        self.closed = False
        self.close_reason: str | None = None
        self._pending = b""
        self._unacked_ms = 0
        self._events: asyncio.Queue = asyncio.Queue()

    def _reply(self, event):
        if not self.reply_delay:
            self._events.put_nowait(event)
            return
        if self._delivery is None:
            self._delivery = asyncio.create_task(self._deliver_replies())
        self._replies.put_nowait(event)

    async def _deliver_replies(self):
        while True:
            event = await self._replies.get()
            await asyncio.sleep(self.reply_delay)
            self._events.put_nowait(event)

    async def update(self, session):
        self.commands.append(("update", session))
        if self.refuse_updates and "voice" in session:
            self._reply(
                ErrorEvent(
                    code="voice_update_after_audio_unsupported",
                    message="session.update cannot change voice",
                )
            )
        else:
            self._reply(SessionUpdated(session=dict(session)))

    async def append_audio(self, audio, *, format, sample_rate_hz):
        self.commands.append(("append", format, sample_rate_hz))
        if not self._unacked_ms:
            self._pending += audio

    async def commit(self, *, create_response=None):
        self.commands.append(("commit", create_response))
        audio, self._pending = self._pending, b""
        put = self._events.put_nowait
        if not audio:
            put(
                ErrorEvent(
                    code="input_audio_buffer_empty",
                    message="input_audio_buffer.commit requires a non-empty "
                    "input audio buffer.",
                )
            )
            return
        if self.drop_before_response:
            self.closed, self.close_reason = True, "engine_dead"
            put(SessionClosed(reason="engine_dead"))
            return
        number = next(_RESPONSE_NUMBERS)
        rid, item = f"resp_{number}", f"item_{number}"
        put(ResponseCreated(response_id=rid, response={"id": rid}))
        if not self.hang:
            asyncio.get_running_loop().call_later(0.01, self._respond, rid, item, audio)

    def _respond(self, rid, item, audio):
        put = self._events.put_nowait
        put(TranscriptDelta(response_id=rid, item_id=item, delta=self.text))
        if self.fail:
            put(ErrorEvent(code="internal_error", message="boom"))
            put(ResponseDone(response_id=rid, response={"id": rid, "status": "failed"}))
            return
        if self.drop:
            self.closed, self.close_reason = True, "engine_dead"
            put(SessionClosed(reason="engine_dead"))
            return
        half = len(audio) // 4 * 2
        for chunk in (audio[:half], audio[half:]):
            put(
                AudioDelta(
                    response_id=rid,
                    item_id=item,
                    delta=base64.b64encode(chunk).decode(),
                )
            )
        # PCM16 at the model's 24 kHz output rate.
        self._unacked_ms += len(audio) * 1000 // (2 * 24_000) or 1
        put(AudioDone(response_id=rid, item_id=item))
        put(ResponseDone(response_id=rid, response={"id": rid, "status": "completed"}))

    async def ack_playback(self, played_ms, *, response_id=None, item_id=None):
        self.commands.append(("ack_playback", played_ms))
        self._unacked_ms = max(0, self._unacked_ms - played_ms)

    async def heartbeat(self):
        self.commands.append(("heartbeat",))
        self._reply(SessionHeartbeatAck())

    async def clear_input(self):
        self.commands.append(("clear",))
        self._pending = b""

    async def cancel_response(self):
        self.commands.append(("cancel_response",))

    async def close(self, *, reason="client_close"):
        self.commands.append(("close", reason))
        if self.close_gate is not None:
            await self.close_gate.wait()
        if self._delivery is not None:
            self._delivery.cancel()
        self.closed = True
        self._events.put_nowait(SessionClosed(reason=reason))

    async def events(self):
        while True:
            event = await self._events.get()
            yield event
            if event.is_terminal:
                return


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
        self.opened: list[dict] = []
        self.sessions: list[_FakeSession] = []

    async def open_session(self, config):
        self.opened.append(config)
        if self.open_error is not None:
            raise self.open_error
        session = _FakeSession(**self.session_kwargs)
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
        ({"model": MODEL_NAME}, None, None),  # unset -> engine's session default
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
    assert engine.opened[0].get("output_modalities") == expected
    # Only one spelling is forwarded, so vLLM-Omni cannot pick a stale one.
    assert "modalities" not in engine.opened[0]
    assert "turn_detection" not in engine.opened[0]
    assert engine.opened[0]["audio"] == {"input": {"format": "pcm16"}}
    assert ("update", {"output_modalities": ["audio"]}) in engine.sessions[0].commands


def test_modality_spellings_replace_each_other():
    engine = _FakeEngine()
    handler = _make_handler(engine)
    events = [
        {"type": "session.update", "session": {"modalities": ["audio"]}},
        {"type": "session.update", "session": {"output_modalities": ["text"]}},
        {"type": "input_audio_buffer.append", "audio": _audio_b64()},
        {"type": "input_audio_buffer.commit"},
        {"type": "input_audio_buffer.append", "audio": _audio_b64()},
        {"type": "input_audio_buffer.commit"},
    ]
    asyncio.run(asyncio.wait_for(_drive(handler, events, _FakeContext()), timeout=5))
    assert engine.opened[0]["output_modalities"] == ["audio"]
    assert ("update", {"output_modalities": ["text"]}) in engine.sessions[0].commands
    assert engine.opened[1]["output_modalities"] == ["text"]
    assert "modalities" not in engine.opened[1]


@pytest.mark.parametrize(
    "open_session", [False, True], ids=["before_open", "while_open"]
)
@pytest.mark.parametrize(
    "update_input", [False, True], ids=["output_only", "input_also"]
)
def test_partial_audio_updates_preserve_settings_between_turns(
    open_session, update_input
):
    engine = _FakeEngine()
    handler = _make_handler(engine)
    initial = {
        "audio": {
            "input": {"format": "pcm16", "noise_reduction": {"type": "near_field"}},
            "output": {"format": "g711_ulaw"},
        },
        "extra_body": {"first_setting": True},
    }
    patch = {
        "audio": {"output": {"speed": 1.25}},
        "extra_body": {"second_setting": True},
    }
    if update_input:
        patch["audio"]["input"] = {"format": "pcm16"}
    append = {"type": "input_audio_buffer.append", "audio": _audio_b64()}
    events = [
        {"type": "session.update", "session": initial},
        *([append] if open_session else []),
        {"type": "session.update", "session": patch},
        *([] if open_session else [append]),
        {"type": "input_audio_buffer.commit"},
        append,
        {"type": "input_audio_buffer.commit"},
    ]
    out = asyncio.run(
        asyncio.wait_for(_drive(handler, events, _FakeContext()), timeout=5)
    )
    assert not [e for e in out if e["type"] == "error"], out
    assert [e["type"] for e in out].count("response.done") == 2
    expected_input = {"format": "pcm16"}
    if not update_input:
        expected_input["noise_reduction"] = {"type": "near_field"}
    assert engine.opened[1]["audio"] == {
        "input": expected_input,
        "output": {"format": "g711_ulaw", "speed": 1.25},
    }
    assert engine.opened[1]["extra_body"] == {
        "first_setting": True,
        "second_setting": True,
    }
    assert initial["audio"]["output"] == {"format": "g711_ulaw"}
    if open_session:
        assert engine.opened[0]["audio"]["output"] == {"format": "g711_ulaw"}
        assert ("update", patch) in engine.sessions[0].commands


@pytest.mark.parametrize(
    "open_session", [False, True], ids=["before_open", "while_open"]
)
@pytest.mark.parametrize(
    "field, first_key, second_key, first_value, second_value",
    [
        (field, first_key, second_key, first_value, second_value)
        for field, keys, first_value, second_value in (
            (
                "response_format",
                ("output_audio_format", "response_format", "nested"),
                "pcm16",
                "g711_ulaw",
            ),
            (
                "max_tokens",
                ("max_response_output_tokens", "max_output_tokens", "max_tokens"),
                16,
                128,
            ),
            ("voice", ("voice", "nested"), "Ethan", "Chelsie"),
            ("speed", ("speed", "nested"), 1.0, 1.25),
        )
        for first_key, second_key in itertools.permutations(keys, 2)
    ],
)
def test_session_setting_spellings_replace_each_other(
    open_session, field, first_key, second_key, first_value, second_value
):
    nested_key = "format" if field == "response_format" else field

    def settings(key, value):
        return (
            {"audio": {"output": {nested_key: value}}}
            if key == "nested"
            else {key: value}
        )

    engine = _FakeEngine()
    handler = _make_handler(engine)
    initial = settings(first_key, first_value)
    patch = settings(second_key, second_value)
    append = {"type": "input_audio_buffer.append", "audio": _audio_b64()}
    events = [
        {"type": "session.update", "session": initial},
        *([append] if open_session else []),
        {"type": "session.update", "session": patch},
        *([] if open_session else [append]),
        {"type": "input_audio_buffer.commit"},
        append,
        {"type": "input_audio_buffer.commit"},
    ]
    out = asyncio.run(
        asyncio.wait_for(_drive(handler, events, _FakeContext()), timeout=5)
    )
    assert not [e for e in out if e["type"] == "error"], out
    assert [e["type"] for e in out].count("session.updated") == 2
    assert [e["type"] for e in out].count("response.done") == 2
    expected = DuplexSessionConfig.from_realtime(initial)
    expected.apply_realtime_update(patch)
    assert getattr(
        DuplexSessionConfig.from_realtime(engine.opened[1]), field
    ) == getattr(expected, field)
    if first_key == "nested":
        assert nested_key not in engine.opened[1]["audio"]["output"]
    else:
        assert first_key not in engine.opened[1]
    assert initial == settings(first_key, first_value)
    if open_session:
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
    assert "tool_result_timeout_s" not in engine.opened[0]


def test_update_refused_by_the_open_session_is_not_stored():
    engine = _FakeEngine(refuse_updates=True)
    handler = _make_handler(engine)
    turn = [
        {"type": "input_audio_buffer.append", "audio": _audio_b64()},
        {"type": "input_audio_buffer.commit"},
    ]
    events = [
        {"type": "input_audio_buffer.append", "audio": _audio_b64()},
        {"type": "session.update", "session": {"voice": "Ethan"}},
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
    assert types.count("response.done") == 2
    assert ("update", {"voice": "Ethan"}) in engine.sessions[0].commands
    assert "voice" not in engine.opened[1]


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
    assert engine.opened[1]["instructions"] == "Be brief."
    assert "voice" not in engine.opened[1]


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
    assert engine.opened[1]["instructions"] == "Be brief."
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
    assert all("voice" not in config for config in engine.opened)
    assert all(config["instructions"] == "Keep this." for config in engine.opened)


@pytest.mark.parametrize("error_type", [ValueError, DuplexSessionError])
def test_initial_model_rejection_is_not_acknowledged_and_can_be_corrected(
    monkeypatch, error_type
):
    open_session = _FakeEngine.open_session

    class ModelSettingsError(error_type):
        code = "unsupported_tool_choice"

    async def open_with_model_validation(engine, config):
        if config.get("tool_choice") == "none":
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
    assert "tool_choice" not in engine.opened[1]
    assert engine.opened[1]["instructions"] == "Use defaults."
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
    assert all(not config.get("tools") for config in engine.opened)
    assert all(
        not config.get("extra_body", {}).get("realtime_tools")
        for config in engine.opened
    )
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
    session_kwargs, code, message
):
    # A failure sends a top-level `error` (no response_id) and a terminal
    # response.done(status=failed) that closes the response by its id.
    handler = _make_handler(_FakeEngine(**session_kwargs))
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


@pytest.mark.parametrize(
    "command, response_started",
    [("commit", False), ("heartbeat", False), ("heartbeat", True)],
    ids=["commit_rejected", "heartbeat_rejected", "heartbeat_rejected_after_response"],
)
def test_command_submission_failure_ends_the_response(
    monkeypatch, command, response_started
):
    engine = _FakeEngine(hang=True, max_sessions=1)
    handler = _make_handler(engine)
    response_seen = asyncio.Event()

    async def reject_command(session, **kwargs):
        if response_started:
            await response_seen.wait()
        raise DuplexSessionError("command queue is full", code="engine_backpressure")

    monkeypatch.setattr(_FakeSession, command, reject_command)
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
        "commit",
        "heartbeat",
        "close",
    ]


def test_encode_model_audio_is_pcm16():
    samples = np.array([0.0, 0.5, -0.5, 1.5], dtype=np.float32)
    encoded = encode_model_audio(samples, 24000, "pcm", None)
    pcm16 = np.frombuffer(base64.b64decode(encoded), dtype=np.int16)
    assert pcm16.tolist() == [0, 16383, -16383, 32767]  # clipped to [-1, 1]
    assert encode_model_audio(samples, 24000, "wav", None) is None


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
