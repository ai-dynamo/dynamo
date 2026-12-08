# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Realtime (bidirectional) handler backed by vLLM-Omni duplex sessions.

This handler expects ``request_stream`` to yield ``RealtimeClientEvent`` frames.
Each committed utterance runs in its own engine-resident duplex session
(``DuplexOmni.open_session``): the session opens on ``session.update`` or the
turn's first ``input_audio_buffer.append`` (or ``commit``), and closes once it is
answered. Turns therefore share no conversation history, as before duplex
sessions. A connection holds one of the engine's session slots from its first
event until it ends, so another connection cannot take the slot between turns.

Client events:

  * ``session.update``            -> stored for the connection's sessions and
    applied to an open one, then ``session.updated`` echoing it. Settings
    vLLM-Omni or the open session refuses get an ``error`` and are not
    stored. When the
    client sets no output modalities, the worker's ``--output-modalities``
    apply. ``turn_detection`` is dropped: server VAD stays off.
  * ``input_audio_buffer.append`` -> base64 PCM16 chunk, validated and appended
    to the turn's session at the accepted input rate (16 kHz by default).
  * ``input_audio_buffer.commit`` -> commits the buffered audio, asks for a
    response and forwards it. ``final: false`` keeps the input open.
  * ``input_audio_buffer.clear``  -> discards uncommitted input.

Turns run one at a time in commit order: client events that arrive during a
response wait until the turn ends, so responses never interleave. Each response
emits ``response.created`` -> ``response.output_audio.delta``* (+
``response.output_audio_transcript.delta`` for the model's text) ->
``response.output_audio.done`` -> ``response.done``. A failed response emits
``error`` and ``response.done(status=failed)``; a commit the session refuses
emits ``error`` alone. ``conversation.item.*``, ``response.create`` and
``response.cancel`` are accepted and ignored.
"""

from __future__ import annotations

import asyncio
import base64
import logging
from typing import Any, AsyncGenerator, Awaitable, Sequence

import numpy as np
from vllm_omni.engine.duplex.config import DuplexSessionConfig
from vllm_omni.engine.duplex.events import (
    AudioDelta,
    AudioDone,
    ErrorEvent,
    ResponseCreated,
    ResponseDone,
    SessionHeartbeatAck,
    SessionUpdated,
    TextDelta,
    TranscriptDelta,
)
from vllm_omni.engine.duplex.messages import DuplexSessionError
from vllm_omni.protocol.duplex import RealtimeInputDefaults, realtime_error_type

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
CAPACITY_ERROR_CODE = "resource_exhausted"
# Responses always report audio output, as they did before duplex sessions.
RESPONSE_OUTPUT_MODALITIES = ["audio"]


class SessionUnavailable(Exception):
    """No session slot or engine session for this connection; it ends."""


class RealtimeOmniHandler:
    """Bridge OpenAI Realtime client events to vLLM-Omni duplex sessions.

    ``engine_client`` is a ``DuplexOmni``; ``open_session`` and its
    ``duplex_session_config.max_sessions`` are used.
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
        # Connections holding a session slot, capped at the engine's session limit.
        # A connection keeps its slot between turns, with no engine session open.
        self.max_connections: int = engine_client.duplex_session_config.max_sessions
        self._connections = 0

    def reserve_slot(self) -> bool:
        if self._connections >= self.max_connections:
            return False
        self._connections += 1
        return True

    def release_slot(self) -> None:
        self._connections -= 1

    async def generate(
        self, request_stream: AsyncGenerator[Any, None], context: Context
    ) -> AsyncGenerator[dict, None]:
        """Serve one realtime connection until its input ends and its last
        committed turn is answered, or until the context stops."""
        connection = SessionConnection(self, context)
        pump = asyncio.create_task(connection.pump(request_stream))

        async def stop_pump() -> None:
            await context.async_killed_or_stopped()
            pump.cancel()
            await asyncio.gather(pump, return_exceptions=True)
            await connection.out.put(None)

        stopped = asyncio.create_task(stop_pump())
        try:
            while (event := await connection.out.get()) is not None:
                yield event
            if not pump.cancelled():
                await pump
        finally:
            pump.cancel()
            stopped.cancel()
            await asyncio.gather(pump, stopped, return_exceptions=True)
            # Shielded so a second cancellation cannot leak the engine session.
            await asyncio.shield(connection.close())

    def session_config(self, session: dict) -> dict:
        """The client's ``session`` object, with the worker's default output
        modalities when the client chose none."""
        config = dict(session)
        if (
            self._default_output_modalities is not None
            and parse_output_modalities(config) is None
        ):
            config["output_modalities"] = list(self._default_output_modalities)
        return config

    def validate_session(self, session: dict) -> None:
        """Raise ``DuplexConfigError`` (a ``ValueError``) if vLLM-Omni would
        refuse to open a session with these settings."""
        config = DuplexSessionConfig.from_realtime(
            self.session_config(session), model=self.model_name
        )
        if config.extra_body.get("realtime_tools"):
            raise ValueError("tools are not supported by the realtime Omni bridge")


class SessionConnection:
    """One realtime connection; each committed turn gets a fresh duplex session."""

    def __init__(self, handler: RealtimeOmniHandler, context: Context) -> None:
        self._handler = handler
        self._context = context
        # Server events in send order; ``None`` ends the connection.
        self.out: asyncio.Queue[dict | None] = asyncio.Queue(
            maxsize=MAX_PENDING_SERVER_EVENTS
        )
        self._has_slot = False
        # The client's session settings, merged across ``session.update``.
        self._config: dict = {}
        # The current turn's session and the task forwarding its events.
        self._session: Any = None
        self._reader: asyncio.Task[None] | None = None
        # Engine session closes still running; the slot waits for them.
        self._closing: set[asyncio.Task[None]] = set()
        self._update_adopted: asyncio.Future[bool] | None = None
        self._heartbeat_ack: asyncio.Future[bool] | None = None
        self._update_refused = False
        self._update_accepted = False
        self._input_defaults = RealtimeInputDefaults()
        self._has_audio = False
        self._input_expired = False
        # Set once the turn's commit is answered (or its session ends).
        self._turn_done = asyncio.Event()
        self._commit_sent = False
        self._response_created = False
        self._response_id: str | None = None
        self._response_has_audio = False
        self._response_reported_error = False

    async def pump(self, request_stream: AsyncGenerator[Any, None]) -> None:
        """Apply client events in order; each commit runs its turn to the end."""
        error: Exception | None = None
        try:
            async for client_event in request_stream:
                if self._context.is_stopped():
                    break
                await self.handle(client_event)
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
        if not self._has_slot:
            await self.reserve_slot()
        if event_type == "session.update":
            session = client_event.get("session")
            patch = with_one_output_modalities_key(without_turn_detection(session))
            config = merge_session_settings(self._config, patch)
            try:
                self._handler.validate_session(config)
            except (TypeError, ValueError) as exc:
                # Keep the last accepted settings; the next session opens with them.
                await self.out.put(
                    realtime_events.invalid_request_error_event(
                        getattr(exc, "code", None) or "invalid_session",
                        str(exc),
                        client_event_id=client_event.get("event_id"),
                    )
                )
                return
            if self._session is not None and self._session.closed:
                if self._reader is not None:
                    await self._reader
                await self.close_session()
            if self._session is None:
                if not await self.open(config, client_event.get("event_id")):
                    return
            elif patch:
                if not await self.update_session(self._session, patch):
                    # The session's own ``error`` has been forwarded.
                    return
            self._config = config
            self._input_defaults = self._input_defaults.with_session_payload(patch)
            await self.out.put(realtime_events.session_updated_event(session))
        elif event_type == "input_audio_buffer.append":
            audio_b64 = client_event.get("audio", "")
            pcm16 = decode_pcm16(audio_b64)
            if pcm16 is None:
                if audio_b64:
                    # A non-empty payload that decoded to nothing was rejected: say so,
                    # or the session completes with no audio and no error.
                    await self.out.put(
                        realtime_events.invalid_request_error_event(
                            "invalid_audio",
                            "audio must be a base64-encoded PCM16 chunk of at "
                            f"most {MAX_AUDIO_CHUNK_BYTES} bytes",
                            client_event_id=client_event.get("event_id"),
                        )
                    )
                return
            session = await self.ensure_session(client_event.get("event_id"))
            if session is None:
                return
            await session.append_audio(
                pcm16,
                format="pcm16",
                sample_rate_hz=self._input_defaults.input_sample_rate_hz,
            )
            self._has_audio = True
        elif event_type == "input_audio_buffer.commit":
            # A bare commit closes the input; final=false keeps it open.
            if not client_event.get("final", True):
                return
            session = await self.ensure_session(client_event.get("event_id"))
            if session is not None:
                await self.run_turn(session)
        elif event_type == "input_audio_buffer.clear":
            # Discards uncommitted input. Committed turns have already been
            # answered: a commit runs its turn before the next event.
            if self._session is not None and not self._session.closed:
                await self._session.clear_input()
            elif self._session is not None:
                await self.close_session()
            self._has_audio = False
            self._input_expired = False
        else:
            # Events not used by this bridge remain non-fatal.
            logger.debug("realtime omni: ignoring client event %s", event_type)

    async def update_session(self, session: Any, patch: dict) -> bool:
        """Apply ``patch`` to the open session; ``False`` if it refused it.

        Fence earlier acknowledgements before submitting the update. Only its
        ``session.updated`` confirms acceptance; an ended stream rejects it.
        """
        ack = self._heartbeat_ack = asyncio.get_running_loop().create_future()
        try:
            await session.heartbeat()
            if not await self.wait_unless_stopped(ack):
                raise SessionUnavailable
            if not ack.result():
                await self.out.put(
                    realtime_events.server_error_event(
                        "omni_session_error",
                        "The engine session ended before applying session.update.",
                    )
                )
                return False
        finally:
            self._heartbeat_ack = None
        self._update_refused = False
        self._update_accepted = False
        adopted = self._update_adopted = asyncio.get_running_loop().create_future()
        try:
            await session.update(patch)
            await session.heartbeat()
            if not await self.wait_unless_stopped(adopted):
                raise SessionUnavailable
            accepted = adopted.result()
            if not accepted and not self._update_refused:
                await self.out.put(
                    realtime_events.server_error_event(
                        "omni_session_error",
                        "The engine did not confirm session.update.",
                    )
                )
            return accepted
        finally:
            self._update_adopted = None

    async def reserve_slot(self) -> None:
        if not self._handler.reserve_slot():
            message = (
                "duplex session capacity exhausted: "
                f"limit={self._handler.max_connections}"
            )
            logger.warning("realtime omni [%s]: %s", self._context.id(), message)
            await self.out.put(
                realtime_events.server_error_event(CAPACITY_ERROR_CODE, message)
            )
            raise SessionUnavailable
        self._has_slot = True

    async def ensure_session(self, client_event_id: str | None = None) -> Any:
        """The current turn's session, opened on first use."""
        if self._session is not None and self._session.closed:
            if self._reader is not None:
                await self._reader
            if self._has_audio and not self._input_expired:
                self._input_expired = True
            await self.close_session()
        if self._input_expired:
            await self.report_expired_input(client_event_id)
            return None
        if self._session is None:
            if not await self.open(self._config, client_event_id):
                return None
        return self._session

    async def open(self, config: dict, client_event_id: str | None = None) -> bool:
        config = self._handler.session_config(config)
        try:
            self._session = await self._handler.engine_client.open_session(config)
        except Exception as exc:  # noqa: BLE001 - reported on the wire
            # Includes the engine's session limit (``resource_exhausted``).
            logger.warning(
                "realtime omni [%s]: could not open a duplex session: %s",
                self._context.id(),
                exc,
            )
            code = getattr(exc, "code", None) or "omni_session_error"
            if isinstance(exc, ValueError) or (
                isinstance(exc, DuplexSessionError)
                and realtime_error_type(code) == "invalid_request_error"
            ):
                await self.out.put(
                    realtime_events.invalid_request_error_event(
                        code, str(exc), client_event_id=client_event_id
                    )
                )
                return False
            else:
                error = realtime_events.server_error_event(code, str(exc))
            await self.out.put(error)
            raise SessionUnavailable from exc
        self._turn_done.clear()
        self._commit_sent = False
        self._response_created = False
        self._reader = asyncio.create_task(self.read_events(self._session))
        return True

    async def run_turn(self, session: Any) -> None:
        """Commit the turn, forward its answer, then close its session."""
        self._commit_sent = True
        self._has_audio = False
        try:
            # Without server VAD the session answers a commit only when asked.
            await session.commit(create_response=True)
            # Commands run in order and a responding commit emits ``response.created``,
            # so once this is acknowledged a commit without a response has been answered.
            await session.heartbeat()
            await self.wait_turn_done()
        except DuplexSessionError as exc:
            await self.fail_response(str(exc))
            raise SessionUnavailable from exc
        finally:
            await self.close_session()

    async def wait_turn_done(self) -> None:
        """Wait until the turn's commit is answered or the context stops."""
        await self.wait_unless_stopped(self._turn_done.wait())

    async def wait_unless_stopped(self, waiter: Awaitable[Any]) -> bool:
        """Await ``waiter``; ``False`` if the context stops first.

        A silent engine must not hold the connection's slot after a stop.
        """
        if self._context.is_stopped():
            waiter = asyncio.ensure_future(waiter)
            waiter.cancel()
            await asyncio.gather(waiter, return_exceptions=True)
            return False
        task = asyncio.ensure_future(waiter)
        stopped = asyncio.ensure_future(self._context.async_killed_or_stopped())
        try:
            await asyncio.wait((task, stopped), return_when=asyncio.FIRST_COMPLETED)
            return task.done()
        finally:
            for future in (task, stopped):
                if not future.done():
                    future.cancel()
            await asyncio.gather(task, stopped, return_exceptions=True)

    async def read_events(self, session: Any) -> None:
        """Forward the session's ordered events as OpenAI-spec server events."""
        try:
            async for event in session.events():
                if self._context.is_stopped():
                    return
                self.settle_update(event)
                for server_event in self.translate(event):
                    await self.out.put(server_event)
                # After the puts, so the turn's events are queued before the
                # session closes.
                if self.answers_commit(event):
                    self._turn_done.set()
            # The engine closed the session mid-response (engine death or a runtime
            # failure); the stream ends without an error event.
            reason = getattr(session, "close_reason", None) or "closed"
            message = f"duplex session ended during the response: {reason}"
            await self.fail_response(message)
            if self._has_audio and not self._commit_sent:
                self._input_expired = True
                await self.report_expired_input()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - surface engine errors on the wire
            logger.exception(
                "realtime omni [%s]: session failed: %s", self._context.id(), exc
            )
            await self.fail_response(str(exc))
        finally:
            self._response_id = None
            self._turn_done.set()
            if self._update_adopted is not None and not self._update_adopted.done():
                self._update_adopted.set_result(False)
            if self._heartbeat_ack is not None and not self._heartbeat_ack.done():
                self._heartbeat_ack.set_result(False)

    async def report_expired_input(self, client_event_id: str | None = None) -> None:
        await self.out.put(
            realtime_events.invalid_request_error_event(
                "input_audio_buffer_expired",
                "The engine session ended and discarded the utterance. Send "
                "input_audio_buffer.clear, then resend the complete audio before committing.",
                client_event_id=client_event_id,
            )
        )

    def settle_update(self, event: Any) -> None:
        if (
            isinstance(event, SessionHeartbeatAck)
            and self._heartbeat_ack is not None
            and not self._heartbeat_ack.done()
        ):
            self._heartbeat_ack.set_result(True)
        if self._update_adopted is None or self._update_adopted.done():
            return
        if isinstance(event, ErrorEvent):
            self._update_refused = True
        elif isinstance(event, SessionUpdated):
            self._update_accepted = True
        elif isinstance(event, SessionHeartbeatAck):
            self._update_adopted.set_result(self._update_accepted)

    async def fail_response(self, message: str) -> None:
        """End the response in progress, if any, with ``error`` and
        ``response.done(status=failed)``, so it reaches a terminal state.

        A commit still waiting for ``response.created`` gets ``error`` alone.
        """
        if self._context.is_stopped():
            return
        if self._response_id is None:
            if (
                self._commit_sent
                and not self._response_created
                and not self._turn_done.is_set()
            ):
                logger.warning(
                    "realtime omni [%s]: commit failed before a response: %s",
                    self._context.id(),
                    message,
                )
                await self.out.put(
                    realtime_events.server_error_event(GENERATION_ERROR_CODE, message)
                )
            return
        logger.warning(
            "realtime omni [%s]: response %s failed: %s",
            self._context.id(),
            self._response_id,
            message,
        )
        await self.out.put(
            realtime_events.server_error_event(GENERATION_ERROR_CODE, message)
        )
        await self.out.put(self.response_failed_event(self._response_id))

    def answers_commit(self, event: Any) -> bool:
        if isinstance(event, ResponseDone):
            return True
        return (
            isinstance(event, SessionHeartbeatAck)
            and self._commit_sent
            and not self._response_created
        )

    def translate(self, event: Any) -> list[dict]:
        """Map one duplex session event to the server events the client gets.

        Session-level events the client contract does not use
        (``session.created``, ``input_audio_buffer.committed`` and others) map
        to nothing.
        """
        if isinstance(event, ResponseCreated):
            response_id = event.response_id or event.response.get("id")
            self._response_created = True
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
            if event.status == "completed":
                return [
                    realtime_events.response_done_event(
                        response_id, output_modalities=RESPONSE_OUTPUT_MODALITIES
                    )
                ]
            message = f"response {response_id} ended with status {event.status}"
            logger.warning("realtime omni [%s]: %s", self._context.id(), message)
            # The ``error`` lacks a response id; the failed ``response.done`` carries it
            # so the client can correlate the failure and the response ends.
            failed = [self.response_failed_event(response_id)]
            if reported_error:
                return failed
            return [
                realtime_events.server_error_event(GENERATION_ERROR_CODE, message),
                *failed,
            ]
        if isinstance(event, ErrorEvent):
            logger.warning(
                "realtime omni [%s]: session error %s: %s",
                self._context.id(),
                event.code,
                event.message,
            )
            if self._response_id is not None:
                self._response_reported_error = True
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

    async def close_session(self) -> None:
        """Stop reading and close the turn's session; never raises."""
        # Read before the reader stops: its cleanup forgets the response.
        in_response = self._response_id is not None
        reader, session = self._reader, self._session
        self._reader = self._session = None
        try:
            if reader is not None:
                reader.cancel()
                await asyncio.gather(reader, return_exceptions=True)
        finally:
            # Shielded and in a ``finally``; ``close`` waits for it, so the
            # session is closed before the slot is given back, even on cancel.
            if session is not None and not session.closed:
                closing = asyncio.create_task(
                    self.close_engine_session(session, in_response)
                )
                self._closing.add(closing)
                closing.add_done_callback(self._closing.discard)
                await asyncio.shield(closing)

    async def close_engine_session(self, session: Any, in_response: bool) -> None:
        if in_response:
            try:
                await session.cancel_response()
            except Exception as exc:  # noqa: BLE001 - the close below still runs
                logger.warning(
                    "realtime omni [%s]: cancelling the response failed: %s",
                    self._context.id(),
                    exc,
                )
        try:
            await session.close(reason="client_close")
        except Exception as exc:  # noqa: BLE001 - teardown must not raise
            logger.warning(
                "realtime omni [%s]: closing the duplex session failed: %s",
                self._context.id(),
                exc,
            )

    async def close(self) -> None:
        """Close any open session and give back the slot; never raises."""
        await self.close_session()
        await asyncio.gather(*self._closing, return_exceptions=True)
        if self._has_slot:
            self._has_slot = False
            self._handler.release_slot()


def merge_session_settings(session: dict, patch: dict) -> dict:
    """Apply a patch without dropping sibling audio settings."""
    config = {**session, **patch}
    previous_audio, audio_patch = session.get("audio"), patch.get("audio")
    if isinstance(previous_audio, dict) and isinstance(audio_patch, dict):
        audio = {**previous_audio, **audio_patch}
        for direction in ("input", "output"):
            previous, updated = previous_audio.get(direction), audio_patch.get(
                direction
            )
            if isinstance(previous, dict) and isinstance(updated, dict):
                audio[direction] = {**previous, **updated}
                if direction == "input" and "noise_reduction" not in updated:
                    audio[direction].pop("noise_reduction", None)
        config["audio"] = audio
    previous_extra, extra_patch = session.get("extra_body"), patch.get("extra_body")
    if isinstance(previous_extra, dict) and isinstance(extra_patch, dict):
        config["extra_body"] = {**previous_extra, **extra_patch}
    output_patch = audio_patch.get("output") if isinstance(audio_patch, dict) else None
    nested_format = (
        output_patch.get("format") if isinstance(output_patch, dict) else None
    )
    flat_format = patch.get("output_audio_format") or patch.get("response_format")
    output_fields = (
        (
            ("output_audio_format", "response_format"),
            "format",
            flat_format is not None or nested_format is not None,
        ),
        (
            ("voice",),
            "voice",
            "voice" in patch
            or isinstance(output_patch, dict)
            and "voice" in output_patch,
        ),
        (
            ("speed",),
            "speed",
            isinstance(patch.get("speed"), (int, float))
            or isinstance(output_patch, dict)
            and isinstance(output_patch.get("speed"), (int, float)),
        ),
    )
    for flat_keys, nested_key, requested in output_fields:
        if not requested:
            continue
        for key in flat_keys:
            if key not in patch:
                config.pop(key, None)
        if not isinstance(output_patch, dict) or nested_key not in output_patch:
            stored_audio = config.get("audio")
            output = (
                stored_audio.get("output") if isinstance(stored_audio, dict) else None
            )
            if (
                isinstance(stored_audio, dict)
                and isinstance(output, dict)
                and nested_key in output
            ):
                output = dict(output)
                output.pop(nested_key)
                config["audio"] = {**stored_audio, "output": output}
    token_keys = ("max_response_output_tokens", "max_output_tokens", "max_tokens")
    if any(key in patch for key in token_keys):
        for key in token_keys:
            if key not in patch:
                config.pop(key, None)
    return config


def without_turn_detection(session: Any) -> dict:
    """The client's ``session`` object without its turn detection settings.

    Server VAD is not supported here; passing ``turn_detection`` (or
    ``audio.input.turn_detection``) on would turn on the engine's VAD,
    auto-commit and barge-in.
    """
    if not isinstance(session, dict):
        return {}
    config = {key: value for key, value in session.items() if key != "turn_detection"}
    audio = config.get("audio")
    if not isinstance(audio, dict):
        return config
    audio_input = audio.get("input")
    if isinstance(audio_input, dict) and "turn_detection" in audio_input:
        audio_input = {
            key: value for key, value in audio_input.items() if key != "turn_detection"
        }
        config["audio"] = {**audio, "input": audio_input}
    return config


def with_one_output_modalities_key(session: dict) -> dict:
    """``session`` with its output modality selection under
    ``output_modalities`` only.

    vLLM-Omni reads ``modalities`` before ``output_modalities``, so storing
    both spellings across updates would let an older selection win.
    """
    if "modalities" not in session and "output_modalities" not in session:
        return session
    modalities = parse_output_modalities(session)
    config = {
        key: value
        for key, value in session.items()
        if key not in ("modalities", "output_modalities")
    }
    if modalities is not None:
        config["output_modalities"] = modalities
    return config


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
