# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared duplex session fake for handler unit tests and the frontend bridge."""

from __future__ import annotations

import asyncio
import base64
import itertools

from vllm_omni.engine.duplex.commands import UpdateSession
from vllm_omni.engine.duplex.events import (
    AudioDelta,
    AudioDone,
    ErrorEvent,
    InputCommitted,
    ResponseCreated,
    ResponseDone,
    SessionClosed,
    SessionHeartbeatAck,
    SessionUpdated,
    TextDelta,
    TranscriptDelta,
)


class FakeDuplexSession:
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
        text_chunks: tuple[str, ...] | None = None,
        response_numbers: itertools.count | None = None,
        text_only: bool = False,
        text_as_transcript: bool = False,
        defer_response_created: bool = False,
        reject_before_response: bool = False,
        fail: bool = False,
        drop: bool = False,
        drop_before_response: bool = False,
        hang: bool = False,
        refuse_updates: bool = False,
        reply_delay: float = 0.0,
        close_gate: asyncio.Event | None = None,
    ) -> None:
        self.text = text
        self.text_chunks = text_chunks
        self._response_numbers = response_numbers or itertools.count(1)
        self.text_only = text_only
        self.text_as_transcript = text_as_transcript
        self.defer_response_created = defer_response_created
        self.reject_before_response = reject_before_response
        self._deferred_response: tuple | None = None
        self.heartbeat_before_response = False
        self._update_event_id: str | None = None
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

    async def submit(self, command: UpdateSession) -> None:
        self._update_event_id = command.event_id
        try:
            await self.update(command.patch)
        finally:
            self._update_event_id = None

    async def update(self, session):
        self.commands.append(("update", session))
        if self.refuse_updates and "voice" in session:
            self._reply(
                ErrorEvent(
                    code="voice_update_after_audio_unsupported",
                    message="session.update cannot change voice",
                    related_event_id=self._update_event_id,
                )
            )
        else:
            modalities = session.get("modalities") or session.get("output_modalities")
            if modalities is not None:
                self.text_only = "audio" not in modalities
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
        number = next(self._response_numbers)
        rid, item = f"resp_{number}", f"item_{number}"
        if self.defer_response_created:
            put(InputCommitted(details={"no_response": False}))
            self._deferred_response = (rid, item, audio)
        else:
            self._start_response(rid, item, audio)

    def _start_response(self, rid, item, audio):
        if self.closed:
            return
        if self.reject_before_response:
            self._events.put_nowait(
                ErrorEvent(code="internal_error", message="deferred generation failed")
            )
            return
        self._events.put_nowait(ResponseCreated(response_id=rid, response={"id": rid}))
        if not self.hang:
            asyncio.get_running_loop().call_later(0.01, self._respond, rid, item, audio)

    def _respond(self, rid, item, audio):
        put = self._events.put_nowait
        text_event = (
            TextDelta
            if self.text_only and not self.text_as_transcript
            else TranscriptDelta
        )
        for text in self.text_chunks or (self.text,):
            put(text_event(response_id=rid, item_id=item, delta=text))
        if self.fail:
            put(ErrorEvent(code="internal_error", message="boom"))
            put(ResponseDone(response_id=rid, response={"id": rid, "status": "failed"}))
            return
        if self.drop:
            self.closed, self.close_reason = True, "engine_dead"
            put(SessionClosed(reason="engine_dead"))
            return
        if self.text_only:
            put(
                ResponseDone(
                    response_id=rid, response={"id": rid, "status": "completed"}
                )
            )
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
        if self._deferred_response is not None:
            self.heartbeat_before_response = True
            response, self._deferred_response = self._deferred_response, None
            asyncio.get_running_loop().call_soon(self._start_response, *response)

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
