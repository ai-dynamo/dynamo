# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Realtime (bidirectional) handler backed by a vLLM-Omni duplex session.

This handler expects ``request_stream`` to yield ``RealtimeClientEvent`` frames.
Each realtime connection owns one engine-resident duplex session
(``DuplexOmni.open_session``), opened on the first ``session.update``,
``input_audio_buffer.append`` or ``input_audio_buffer.commit`` and closed when
the connection ends, fails or is stopped.

Client events:

  * ``session.update``            -> opens the session with the client's
    ``session`` object (or updates it), then ``session.updated`` echoing it.
    When the client sets no output modalities, the worker's
    ``--output-modalities`` apply.
  * ``input_audio_buffer.append`` -> base64 PCM16 chunk, validated and appended
    to the session at 16 kHz.
  * ``input_audio_buffer.commit`` -> commits the buffered audio and asks the
    session for a response. ``final: false`` keeps the input open.
  * ``input_audio_buffer.clear``  -> discards uncommitted input.

The session serializes committed turns, so responses reach the client in commit
order and never interleave. Each response emits ``response.created`` ->
``response.output_audio.delta``* (+ ``response.output_audio_transcript.delta``
for the model's text) -> ``response.output_audio.done`` -> ``response.done``.
A failed response emits ``error`` and ``response.done(status=failed)``.

Conversation: turns on one connection share the session, so the model sees the
earlier turns of the conversation (the duplex plugin's history policy, which is
full history for Qwen3-Omni). ``conversation.item.*``, ``response.create`` and
``response.cancel`` are accepted and ignored.
"""

from __future__ import annotations

import asyncio
import base64
import logging
from typing import Any, AsyncGenerator, Sequence

import numpy as np
from vllm_omni.engine.duplex.events import (
    AudioDelta,
    AudioDone,
    ErrorEvent,
    ResponseCreated,
    ResponseDone,
    TextDelta,
    TranscriptDelta,
)

from dynamo._core import Context

from ..realtime import events as realtime_events
from ..realtime.handlers.transcription import MAX_AUDIO_CHUNK_BYTES

logger = logging.getLogger(__name__)

# The PCM16 input rate of an OpenAI Realtime session; it is what
# ``realtime_audio_client.py`` sends and the duplex session's default.
INPUT_SAMPLE_RATE_HZ = 16_000
# Server events buffered per connection before the session's event reader waits
# for the client to catch up.
MAX_PENDING_SERVER_EVENTS = 256
GENERATION_ERROR_CODE = "omni_generation_error"
# Responses always report audio output, as they did before duplex sessions.
RESPONSE_OUTPUT_MODALITIES = ["audio"]


class SessionUnavailable(Exception):
    """The engine refused to open a session; the connection ends."""


class RealtimeOmniHandler:
    """Bridge OpenAI Realtime client events to one vLLM-Omni duplex session.

    ``engine_client`` is a ``DuplexOmni``; only ``open_session`` is used.
    """

    def __init__(
        self,
        *,
        engine_client: Any,
        model_name: str,
        default_output_modalities: Sequence[str] | None = None,
        emit_transcript: bool = True,
    ) -> None:
        self.engine_client = engine_client
        self.model_name = model_name
        self._default_output_modalities = (
            [m.lower() for m in default_output_modalities]
            if default_output_modalities
            else None
        )
        self.emit_transcript = emit_transcript

    async def generate(
        self, request_stream: AsyncGenerator[Any, None], context: Context
    ) -> AsyncGenerator[dict, None]:
        """Serve one realtime connection until its input ends and every
        committed turn is answered, or until the context stops."""
        connection = SessionConnection(self, context)
        pump = asyncio.create_task(connection.pump(request_stream))
        try:
            while (event := await connection.out.get()) is not None:
                yield event
            await pump
        finally:
            pump.cancel()
            await asyncio.gather(pump, return_exceptions=True)
            # Shielded so a second cancellation cannot leak the engine session.
            await asyncio.shield(connection.close())

    def session_config(self, session: Any) -> dict:
        """The client's ``session`` object, with the worker's default output
        modalities when the client chose none."""
        config = dict(session) if isinstance(session, dict) else {}
        if (
            self._default_output_modalities is not None
            and parse_output_modalities(config) is None
        ):
            config["output_modalities"] = list(self._default_output_modalities)
        return config


class SessionConnection:
    """One realtime connection bound to one engine duplex session."""

    def __init__(self, handler: RealtimeOmniHandler, context: Context) -> None:
        self._handler = handler
        self._context = context
        # Server events in send order; ``None`` ends the connection.
        self.out: asyncio.Queue[dict | None] = asyncio.Queue(
            maxsize=MAX_PENDING_SERVER_EVENTS
        )
        self._session: Any = None
        self._reader: asyncio.Task[None] | None = None
        # Valid audio appended since the last commit or clear.
        self._has_input = False
        # Committed turns not answered yet, so the connection can let them
        # finish after the client's input ends.
        self._awaiting = 0
        self._answered = asyncio.Event()
        # The response the session is producing now (turns are serialized).
        self._response_id: str | None = None
        self._response_has_audio = False
        self._response_reported_error = False

    async def pump(self, request_stream: AsyncGenerator[Any, None]) -> None:
        """Apply client events to the session, then wait for open turns."""
        error: Exception | None = None
        try:
            async for client_event in request_stream:
                if self._context.is_stopped():
                    break
                await self.handle(client_event)
            else:
                await self.wait_answered()
        except SessionUnavailable:
            pass
        except Exception as exc:  # noqa: BLE001 - re-raised after the end marker
            error = exc
        # Not in a ``finally``: a cancelled pump has no reader left, and a put
        # into a full queue would never return.
        await self.out.put(None)
        if error is not None:
            raise error

    async def handle(self, client_event: Any) -> None:
        event_type = (
            client_event.get("type") if isinstance(client_event, dict) else None
        )
        if event_type == "session.update":
            session = client_event.get("session")
            if self._session is None:
                await self.open(session)
            elif isinstance(session, dict):
                await self._session.update(session)
            await self.out.put(realtime_events.session_updated_event(session))
        elif event_type == "input_audio_buffer.append":
            audio_b64 = client_event.get("audio", "")
            pcm16 = decode_pcm16(audio_b64)
            if pcm16 is None:
                if audio_b64:
                    # A non-empty payload that decoded to nothing was rejected.
                    # Say so: a silently dropped chunk leaves the client with a
                    # session that completes and produces no audio.
                    await self.out.put(
                        realtime_events.invalid_request_error_event(
                            "invalid_audio",
                            "audio must be a base64-encoded PCM16 chunk of at "
                            f"most {MAX_AUDIO_CHUNK_BYTES} bytes",
                            client_event_id=client_event.get("event_id"),
                        )
                    )
                return
            session = await self.ensure_session()
            await session.append_audio(
                pcm16, format="pcm16", sample_rate_hz=INPUT_SAMPLE_RATE_HZ
            )
            self._has_input = True
        elif event_type == "input_audio_buffer.commit":
            # A bare commit closes the input; final=false keeps it open.
            if not client_event.get("final", True):
                return
            session = await self.ensure_session()
            # Counted before the commit, so its answer cannot arrive first.
            if self._has_input:
                self._has_input = False
                self._awaiting += 1
            # Without server VAD the session answers a commit only when asked.
            await session.commit(create_response=True)
        elif event_type == "input_audio_buffer.clear":
            # Discards uncommitted input; an in-flight response keeps running.
            self._has_input = False
            if self._session is not None:
                await self._session.clear_input()
        else:
            # Events not used by this bridge remain non-fatal.
            logger.debug("realtime omni: ignoring client event %s", event_type)

    async def ensure_session(self) -> Any:
        if self._session is None:
            await self.open(None)
        return self._session

    async def open(self, session: Any) -> None:
        config = self._handler.session_config(session)
        try:
            self._session = await self._handler.engine_client.open_session(config)
        except Exception as exc:  # noqa: BLE001 - reported on the wire
            # Includes the engine's session limit (``resource_exhausted``).
            logger.warning("realtime omni: could not open a duplex session: %s", exc)
            code = getattr(exc, "code", None) or "omni_session_error"
            if isinstance(exc, ValueError):
                error = realtime_events.invalid_request_error_event(code, str(exc))
            else:
                error = realtime_events.server_error_event(code, str(exc))
            await self.out.put(error)
            raise SessionUnavailable from exc
        self._reader = asyncio.create_task(self.read_events(self._session))

    async def wait_answered(self) -> None:
        """Wait until every committed turn is answered or the session ends."""
        while (
            self._awaiting
            and self._reader is not None
            and not self._reader.done()
            and not self._context.is_stopped()
        ):
            self._answered.clear()
            await self._answered.wait()

    def answer_turn(self) -> None:
        if self._awaiting:
            self._awaiting -= 1
        self._answered.set()

    async def read_events(self, session: Any) -> None:
        """Forward the session's ordered events as OpenAI-spec server events."""
        try:
            async for event in session.events():
                if self._context.is_stopped():
                    return
                for server_event in self.translate(event):
                    await self.out.put(server_event)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - surface engine errors on the wire
            logger.exception("realtime omni session failed: %s", exc)
            if self._response_id is not None and not self._context.is_stopped():
                await self.out.put(
                    realtime_events.server_error_event(GENERATION_ERROR_CODE, str(exc))
                )
                await self.out.put(self.response_failed_event(self._response_id))
        finally:
            self._response_id = None
            self._awaiting = 0
            self._answered.set()

    def translate(self, event: Any) -> list[dict]:
        """Map one duplex session event to the server events the client gets.

        Session-level events the client contract does not use
        (``session.created``, ``input_audio_buffer.committed`` and others) map
        to nothing.
        """
        if isinstance(event, ResponseCreated):
            response_id = event.response_id or event.response.get("id")
            self._response_id = response_id
            self._response_has_audio = False
            self._response_reported_error = False
            return [
                realtime_events.response_created_event(
                    response_id, output_modalities=RESPONSE_OUTPUT_MODALITIES
                )
            ]
        if isinstance(event, AudioDelta):
            if not event.delta:
                return []
            self._response_has_audio = True
            return [
                realtime_events.response_output_audio_delta_event(
                    event.response_id, event.item_id, event.delta
                )
            ]
        if isinstance(event, (TranscriptDelta, TextDelta)):
            if not event.delta or not self._handler.emit_transcript:
                return []
            return [
                realtime_events.response_output_audio_transcript_delta_event(
                    event.response_id, event.item_id, event.delta
                )
            ]
        if isinstance(event, AudioDone):
            if not self._response_has_audio:
                return []
            return [
                realtime_events.response_output_audio_done_event(
                    event.response_id, event.item_id
                )
            ]
        if isinstance(event, ResponseDone):
            response_id = event.response_id or event.response.get("id")
            reported_error = self._response_reported_error
            self._response_id = None
            self.answer_turn()
            if event.status == "completed":
                return [
                    realtime_events.response_done_event(
                        response_id, output_modalities=RESPONSE_OUTPUT_MODALITIES
                    )
                ]
            # The top-level ``error`` carries the message but no response id;
            # ``response.done(status=failed)`` carries the id, so the client can
            # correlate the failure and the response reaches a terminal state.
            failed = [self.response_failed_event(response_id)]
            if reported_error:
                return failed
            message = f"response {response_id} ended with status {event.status}"
            return [
                realtime_events.server_error_event(GENERATION_ERROR_CODE, message),
                *failed,
            ]
        if isinstance(event, ErrorEvent):
            if self._response_id is not None:
                self._response_reported_error = True
            else:
                # A commit the session refused is answered by an error alone.
                self.answer_turn()
            if getattr(event, "error_type", None) == "invalid_request_error":
                return [
                    realtime_events.invalid_request_error_event(
                        event.code,
                        event.message,
                        client_event_id=event.related_event_id,
                    )
                ]
            return [realtime_events.server_error_event(event.code, event.message)]
        return []

    @staticmethod
    def response_failed_event(response_id: str) -> dict:
        return realtime_events.response_failed_event(
            response_id,
            output_modalities=RESPONSE_OUTPUT_MODALITIES,
            code=GENERATION_ERROR_CODE,
        )

    async def close(self) -> None:
        """Stop reading and close the session; never raises."""
        # Read before the reader stops: its cleanup forgets the response.
        in_response = self._response_id is not None
        if self._reader is not None:
            self._reader.cancel()
            await asyncio.gather(self._reader, return_exceptions=True)
        session = self._session
        if session is None or session.closed:
            return
        try:
            if in_response:
                await session.cancel_response()
            await session.close(reason="client_close")
        except Exception as exc:  # noqa: BLE001 - teardown must not raise
            logger.warning("realtime omni: closing the duplex session failed: %s", exc)


def parse_output_modalities(session: Any) -> list[str] | None:
    """Extract requested output modalities from a session.update `session` block.

    Reads OpenAI Realtime ``output_modalities`` (falling back to the older
    ``modalities``); returns a list of strings, or None when unset/malformed.
    """
    if not isinstance(session, dict):
        return None
    modalities = session.get("output_modalities")
    if modalities is None:
        modalities = session.get("modalities")
    if isinstance(modalities, list) and all(isinstance(m, str) for m in modalities):
        return modalities
    return None


def decode_pcm16(audio_b64: str) -> bytes | None:
    """Decode and validate a base64 PCM16 chunk.

    Empty / blank payloads yield ``None`` so they are not appended, and so does
    any payload that is not aligned PCM16 -- one bad frame must not tear down
    the session. The caller reports a non-empty payload that yields ``None``
    back to the client.
    """
    if not audio_b64:
        return None
    if not isinstance(audio_b64, str):
        # b64decode raises TypeError, not ValueError, for a non-string; without
        # this the exception escapes handle and kills the connection.
        logger.warning(
            "realtime omni: dropping non-string audio chunk (%s)",
            type(audio_b64).__name__,
        )
        return None
    try:
        raw = base64.b64decode(audio_b64, validate=True)
    except ValueError:
        logger.warning("realtime omni: dropping malformed base64 audio chunk")
        return None
    if len(raw) > MAX_AUDIO_CHUNK_BYTES:
        # Matches the cap the non-omni realtime handler applies.
        logger.warning(
            "realtime omni: dropping oversized (%d-byte) audio chunk", len(raw)
        )
        return None
    if len(raw) % 2:
        # PCM16 is 2-byte aligned. Drop the malformed chunk rather than let one
        # bad frame tear down the whole session.
        logger.warning(
            "realtime omni: dropping odd-length (%d-byte) audio chunk", len(raw)
        )
        return None
    return raw or None


def encode_model_audio(
    audio_data: Any,
    sample_rate_hz: int,
    response_format: str,
    speed: float | None,
) -> str | None:
    """``duplex_audio_encoder`` for ``DuplexOmniEngine``: model audio to base64.

    Same signature as vLLM-Omni's ``encode_audio``. A Realtime ``pcm16`` (or
    G.711) session asks the model for ``pcm``; the session converts G.711
    itself. Audio stays at the model's rate and ``speed`` is not applied, as
    before duplex sessions. Other formats return ``None`` (no audio), as
    upstream does when encoding fails.
    """
    if audio_data is None:
        return None
    if response_format not in ("pcm", "pcm16"):
        logger.warning(
            "realtime omni: unsupported output audio format %r", response_format
        )
        return None
    if hasattr(audio_data, "detach"):
        audio_data = audio_data.detach().float().cpu().numpy()
    audio = np.asarray(audio_data, dtype=np.float32).reshape(-1)
    return pcm16_b64(audio) if audio.size else None


def pcm16_b64(audio_f32: np.ndarray) -> str:
    clipped = np.clip(audio_f32, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    return base64.b64encode(pcm16.tobytes()).decode("utf-8")
