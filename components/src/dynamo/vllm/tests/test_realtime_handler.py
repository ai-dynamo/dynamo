# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import base64
import logging
from types import SimpleNamespace

import numpy as np
import pytest

from dynamo.vllm.realtime import (
    RealtimeHandler,
    RealtimeTextHandler,
    RealtimeTranscriptionHandler,
)
from dynamo.vllm.realtime.factories import (
    _HELD_REQUEST,
    HeldTextRequest,
    TextPrefillCommit,
    _HeldRequestEngine,
    build_realtime_text_factories,
)
from dynamo.vllm.realtime.handlers.qwen3_asr import Qwen3ASRTranscriber
from dynamo.vllm.realtime.handlers.text import _TextPrefill, _TextTurn
from dynamo.vllm.realtime.handlers.text_utils import _text_prompt
from dynamo.vllm.realtime.handlers.transcription import _Turn

try:
    from vllm import SamplingParams
    from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
    from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder
except ImportError as exc:
    pytest.skip(
        f"vLLM text serving dependencies not available: {exc}", allow_module_level=True
    )

pytestmark = [
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.core,
    pytest.mark.pre_merge,
    pytest.mark.gpu_0,
]

MODEL = "test/realtime-asr"


class _Context:
    def __init__(self) -> None:
        self.stopped = False
        self.killed = False
        self._stop_waiters: list[asyncio.Future[bool]] = []

    def id(self) -> str:
        return "ctx-test"

    def is_stopped(self) -> bool:
        return self.stopped

    def is_killed(self) -> bool:
        return self.killed

    def async_killed_or_stopped(self) -> asyncio.Future[bool]:
        waiter = asyncio.get_running_loop().create_future()
        if self.stopped:
            waiter.set_result(True)
        else:
            self._stop_waiters.append(waiter)
        return waiter

    def stop_generating(self) -> None:
        self.stopped = True
        for waiter in self._stop_waiters:
            if not waiter.done():
                waiter.set_result(True)
        self._stop_waiters.clear()

    def kill(self) -> None:
        self.killed = True
        self.stop_generating()


class _RecordingHandler:
    def __init__(self) -> None:
        self.events: list[dict] = []

    async def generate(self, request_stream, context):
        del context
        async for event in request_stream:
            self.events.append(event)
        yield {"type": "session.updated"}


class _FakeEngine:
    def __init__(self) -> None:
        self.audio: list[np.ndarray] = []
        self.request_ids: list[str] = []

    async def generate(self, *, prompt, sampling_params, request_id):
        del sampling_params
        self.request_ids.append(request_id)
        async for chunk in prompt:
            self.audio.append(chunk)
        yield SimpleNamespace(
            prompt_token_ids=[1, 2, 3],
            outputs=[SimpleNamespace(text="hello ", token_ids=[10, 11])],
        )
        yield SimpleNamespace(
            prompt_token_ids=[1, 2, 3],
            outputs=[SimpleNamespace(text="world", token_ids=[12])],
        )


async def _stream_audio(audio_stream, input_stream):
    del input_stream
    async for chunk in audio_stream:
        yield chunk


def _handler(engine: _FakeEngine) -> RealtimeTranscriptionHandler:
    return RealtimeTranscriptionHandler(
        engine_client=engine,
        model_name=MODEL,
        model_sample_rate=16_000.0,
        streaming_input_factory=_stream_audio,
        sampling_params_factory=lambda: object(),
    )


def _session(*, turn_detection=None) -> dict:
    return {
        "type": "transcription",
        "audio": {
            "input": {
                "format": {"type": "audio/pcm", "rate": 24_000},
                "transcription": {"model": MODEL, "language": "en"},
                "noise_reduction": None,
                "turn_detection": turn_detection,
            }
        },
    }


async def _drive(handler, events, *, before_commit: asyncio.Event | None = None):
    async def request_stream():
        for event in events:
            if event["type"] == "input_text.commit" and before_commit is not None:
                await asyncio.wait_for(before_commit.wait(), timeout=5)
            yield event

    return [event async for event in handler.generate(request_stream(), _Context())]


def test_dispatches_session_and_replays_initial_update():
    transcription = _RecordingHandler()
    handler = RealtimeHandler({"transcription": transcription})
    events = [
        {
            "type": "session.update",
            "event_id": "event_1",
            "session": {"type": "transcription"},
        },
        {"type": "input_audio_buffer.commit"},
    ]

    result = asyncio.run(_drive(handler, events))

    assert result == [{"type": "session.updated"}]
    assert transcription.events == events


def test_rejects_unsupported_session_type():
    transcription = _RecordingHandler()
    handler = RealtimeHandler({"transcription": transcription})

    result = asyncio.run(
        _drive(
            handler,
            [
                {
                    "type": "session.update",
                    "event_id": "event_1",
                    "session": {"type": "realtime"},
                }
            ],
        )
    )

    assert result[0]["type"] == "error"
    assert result[0]["error"]["code"] == "unsupported_session"
    assert result[0]["error"]["event_id"] == "event_1"
    assert transcription.events == []


TEXT_MODEL = "test/realtime-llm"


def _text_session(**updates) -> dict:
    session = {
        "type": "realtime",
        "model": TEXT_MODEL,
        "instructions": "Answer clearly.",
        "max_output_tokens": 32,
        "output_modalities": ["text"],
    }
    session.update(updates)
    return session


def _text_item(text: str, *, item_id: str = "user_1") -> dict:
    return {
        "type": "conversation.item.create",
        "item": {
            "id": item_id,
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": text}],
        },
    }


def _text_response(**updates) -> dict:
    # Supply a complete response object accepted by the frontend's typed decoder.
    return {
        "type": "response.create",
        "response": {
            "audio": {
                "output": {
                    "format": {"type": "audio/pcm", "rate": 24000},
                    "voice": "alloy",
                }
            },
            "conversation": "none",
            "input": [],
            "instructions": "Fallback instruction",
            "max_output_tokens": 32,
            "output_modalities": ["text"],
            **updates,
        },
    }


def test_text_turn_finalization_is_idempotent():
    items = []
    turn = _TextTurn(
        messages=[],
        max_output_tokens=32,
        wire_max_output_tokens=32,
        add_to_conversation=True,
        items=items,
    )

    first = turn.final_events(status="completed")
    second = turn.final_events(status="cancelled")

    assert first[-1]["response"]["status"] == "completed"
    assert second == []
    assert len(items) == 1
    assert _text_prompt(items, "") == [{"role": "assistant", "content": ""}]


def test_text_session_streams_canonical_response_and_preserves_usage():
    calls = []

    async def chat_completion(messages, max_output_tokens, tool_options, prefill):
        calls.append((messages, max_output_tokens))

        async def frames():
            yield 'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
            yield 'data: {"choices":[{"delta":{"content":"hello "}}]}\n\n'
            yield 'data: {"choices":[{"delta":{"content":"world"},"finish_reason":"stop"}]}\n\n'
            yield (
                'data: {"choices":[],"usage":{"prompt_tokens":5,'
                '"completion_tokens":2,"total_tokens":7}}\n\n'
            )
            yield "data: [DONE]\n\n"

        return frames()

    handler = RealtimeTextHandler(
        model_name=TEXT_MODEL,
        chat_completion_factory=chat_completion,
    )
    result = asyncio.run(
        _drive(
            handler,
            [
                {"type": "session.update", "session": _text_session()},
                _text_item("Hello"),
                {"type": "response.create"},
            ],
        )
    )

    assert calls == [
        (
            [
                {"role": "system", "content": "Answer clearly."},
                {"role": "user", "content": "Hello"},
            ],
            32,
        )
    ]
    assert [event["type"] for event in result] == [
        "session.updated",
        "conversation.item.added",
        "conversation.item.done",
        "response.created",
        "response.output_item.added",
        "conversation.item.added",
        "response.content_part.added",
        "response.output_text.delta",
        "response.output_text.delta",
        "response.output_text.done",
        "response.content_part.done",
        "response.output_item.done",
        "conversation.item.done",
        "response.done",
    ]
    assert (
        "".join(
            event["delta"]
            for event in result
            if event["type"] == "response.output_text.delta"
        )
        == "hello world"
    )
    response = result[-1]["response"]
    assert response["status"] == "completed"
    assert response["output"][0]["content"] == [
        {"type": "output_text", "text": "hello world"}
    ]
    assert response["usage"] == {
        "input_tokens": 5,
        "output_tokens": 2,
        "total_tokens": 7,
    }


class _FakeHeldRequest(HeldTextRequest):
    def __init__(self) -> None:
        self.closed = 0

    async def close(self) -> None:
        self.closed += 1


@pytest.mark.parametrize("overflow", [False, True])
def test_text_commit_hands_prefill_to_final_generation(monkeypatch, overflow):
    monkeypatch.setattr(
        "dynamo.vllm.realtime.handlers.text.MAX_TEXT_BUFFER_BYTES", len("Hello world")
    )
    updates_seen = []
    prefill_messages = []
    prefill_done = asyncio.Event()
    prefill_seen = asyncio.Event()
    held = _FakeHeldRequest()

    async def prefill(messages, updates, tool_options, committed):
        prefill_messages.extend(messages)
        async for update in updates:
            assert committed() is False
            updates_seen.append(update)
            if update == "Hello world":
                prefill_seen.set()
        assert committed() is True
        prefill_done.set()
        return held

    async def chat_completion(messages, max_output_tokens, tool_options, prefill):
        assert prefill_done.is_set()
        assert prefill is held
        assert messages[-1] == {"role": "user", "content": "Hello world"}
        assert max_output_tokens == 32

        async def frames():
            yield 'data: {"choices":[{"delta":{"content":"Hi"},"finish_reason":"stop"}]}\n\n'
            yield "data: [DONE]\n\n"

        return frames()

    handler = RealtimeTextHandler(
        model_name=TEXT_MODEL,
        chat_completion_factory=chat_completion,
        text_prefill_factory=prefill,
    )
    result = asyncio.run(
        _drive(
            handler,
            [
                {"type": "session.update", "session": _text_session()},
                {"type": "input_text.append", "text": "Hello"},
                {"type": "input_text.append", "text": " world"},
                *([{"type": "input_text.append", "text": "!"}] if overflow else []),
                {"type": "input_text.commit"},
                {"type": "response.create"},
            ],
            before_commit=prefill_seen,
        )
    )

    assert prefill_messages == [{"role": "system", "content": "Answer clearly."}]
    assert updates_seen == ["Hello world"]
    errors = [event for event in result if event["type"] == "error"]
    assert len(errors) == int(overflow)
    if overflow:
        assert errors[0]["error"]["code"] == "invalid_text"
    user_items = [
        event["item"]
        for event in result
        if event["type"] == "conversation.item.done" and event["item"]["role"] == "user"
    ]
    assert len(user_items) == 1
    assert user_items[0]["content"] == [{"type": "input_text", "text": "Hello world"}]
    done = next(event for event in result if event["type"] == "response.done")
    assert done["response"]["status"] == "completed"
    assert held.closed == 1


def test_cancelled_response_closes_its_held_prefill():
    held = _FakeHeldRequest()
    prefill_seen = asyncio.Event()

    async def prefill(messages, updates, tool_options, committed):
        async for _ in updates:
            prefill_seen.set()
        return held

    async def chat_completion(messages, max_output_tokens, tool_options, prefill):
        raise AssertionError("cancelled response must not start generation")

    result = asyncio.run(
        _drive(
            RealtimeTextHandler(
                model_name=TEXT_MODEL,
                chat_completion_factory=chat_completion,
                text_prefill_factory=prefill,
            ),
            [
                {"type": "session.update", "session": _text_session()},
                {"type": "input_text.append", "text": "Hello"},
                {"type": "input_text.commit"},
                {"type": "response.create"},
                {"type": "response.cancel"},
            ],
            before_commit=prefill_seen,
        )
    )

    done = next(event for event in result if event["type"] == "response.done")
    assert done["response"]["status"] == "cancelled"
    assert held.closed == 1


class _StreamingEngine:
    """Engine fake that answers each StreamingInput chunk like vLLM."""

    def __init__(self) -> None:
        self.chunks = []
        self.calls = []
        self.aborted = []
        self.held_aborted_before_direct = None

    async def generate(self, prompt, sampling_params, request_id, **kwargs):
        self.calls.append((prompt, request_id))
        if isinstance(prompt, dict):
            self.held_aborted_before_direct = bool(self.aborted)
            yield SimpleNamespace(text="direct", finished=True)
            return
        async for chunk in prompt:
            self.chunks.append(chunk)
            if chunk.params is _PREFILL_PARAMS:
                yield SimpleNamespace(text="warm", finished=False)
            else:
                yield SimpleNamespace(text="a", finished=False)
                yield SimpleNamespace(text="b", finished=True)

    async def abort(self, request_id):
        self.aborted.append(request_id)


def _sampling_params(**overrides):
    values = {
        "structured_outputs": None,
        "seed": None,
        "skip_special_tokens": True,
        "spaces_between_special_tokens": True,
    }
    return SimpleNamespace(**{**values, **overrides})


_PREFILL_PARAMS = _sampling_params()


def _held_request(engine):
    return HeldTextRequest(
        engine,
        lambda token_ids, params: SimpleNamespace(token_ids=token_ids, params=params),
        _PREFILL_PARAMS,
    )


def test_held_request_answers_as_the_last_chunk_of_one_engine_request():
    async def run():
        engine = _StreamingEngine()
        held = _held_request(engine)
        held.feed([1, 2])
        await asyncio.sleep(0.01)
        held.feed([1, 2, 3])
        await asyncio.sleep(0.01)
        final = _sampling_params()
        token = _HELD_REQUEST.set(held)
        try:
            outputs = [
                output.text
                async for output in _HeldRequestEngine(engine).generate(
                    {"prompt_token_ids": [1, 2, 3, 4]}, final, "chat-1"
                )
            ]
        finally:
            _HELD_REQUEST.reset(token)
        await held.close()
        return engine, held, final, outputs

    engine, held, final, outputs = asyncio.run(run())
    assert outputs == ["a", "b"]
    assert len(engine.calls) == 1
    assert [chunk.token_ids for chunk in engine.chunks] == [[1, 2], [3], [4]]
    assert engine.chunks[-1].params is final
    assert engine.aborted == [held._request_id]
    assert not held.extends([1, 2, 3, 4, 5])


@pytest.mark.parametrize(
    ("prompt", "params"),
    [
        ([9, 9, 9], _sampling_params()),
        ([1, 2], _sampling_params()),
        ([1, 2, 3], _sampling_params(structured_outputs=object())),
        ([1, 2, 3], _sampling_params(skip_special_tokens=False)),
        ([1, 2, 3], _sampling_params(seed=7)),
    ],
    ids=["diverged", "no-new-tokens", "structured", "special-tokens", "seed"],
)
def test_held_request_engine_falls_back_to_a_new_request(prompt, params):
    async def run():
        engine = _StreamingEngine()
        held = _held_request(engine)
        held.feed([1, 2])
        await asyncio.sleep(0.01)
        token = _HELD_REQUEST.set(held)
        try:
            outputs = [
                output.text
                async for output in _HeldRequestEngine(engine).generate(
                    {"prompt_token_ids": prompt}, params, "chat-1"
                )
            ]
        finally:
            _HELD_REQUEST.reset(token)
        await held.close()
        return engine, held, outputs

    engine, held, outputs = asyncio.run(run())
    assert outputs == ["direct"]
    assert all(chunk.params is _PREFILL_PARAMS for chunk in engine.chunks)
    assert engine.calls[-1] == ({"prompt_token_ids": prompt}, "chat-1")
    assert engine.held_aborted_before_direct
    assert engine.aborted == [held._request_id]


class _StoppingEngine(_StreamingEngine):
    """Engine fake that stops after the first prefill chunk, once released."""

    def __init__(self, error: Exception | None) -> None:
        super().__init__()
        self.error = error
        self.stop = asyncio.Event()

    async def generate(self, prompt, sampling_params, request_id, **kwargs):
        async for chunk in prompt:
            self.chunks.append(chunk)
            yield SimpleNamespace(text="warm", finished=False)
            await self.stop.wait()
            if self.error is not None:
                raise self.error
            return


class _LongAnswerEngine(_StreamingEngine):
    """Engine fake that streams a long answer and counts the outputs it produced."""

    def __init__(self, length: int) -> None:
        super().__init__()
        self.length = length
        self.produced = 0

    async def generate(self, prompt, sampling_params, request_id, **kwargs):
        async for chunk in prompt:
            if chunk.params is _PREFILL_PARAMS:
                yield SimpleNamespace(text="warm", finished=False)
                continue
            for index in range(self.length):
                self.produced += 1
                yield SimpleNamespace(text="x", finished=index == self.length - 1)


def test_held_answer_reads_engine_outputs_only_as_the_client_takes_them():
    async def run():
        engine = _LongAnswerEngine(100)
        held = _held_request(engine)
        held.feed([1, 2])
        await asyncio.sleep(0.01)
        answer = held.answer([1, 2, 3], _sampling_params())
        try:
            first = await anext(answer)
            await asyncio.sleep(0.05)
            produced_while_stalled = engine.produced
            rest = [output async for output in answer]
        finally:
            await held.close()
        return produced_while_stalled, [first, *rest]

    produced_while_stalled, outputs = asyncio.run(asyncio.wait_for(run(), timeout=5))
    assert produced_while_stalled <= 2
    assert len(outputs) == 100
    assert outputs[-1].finished


def test_held_request_closes_while_its_answer_waits_for_the_client():
    async def run():
        engine = _LongAnswerEngine(100)
        held = _held_request(engine)
        held.feed([1, 2])
        await asyncio.sleep(0.01)
        answer = held.answer([1, 2, 3], _sampling_params())
        await anext(answer)
        await asyncio.sleep(0.01)
        await answer.aclose()
        await held.close()
        return engine, held

    engine, held = asyncio.run(asyncio.wait_for(run(), timeout=5))
    assert engine.produced <= 2
    assert engine.aborted == [held._request_id]


@pytest.mark.parametrize("error", [None, RuntimeError("engine stopped")])
def test_held_request_ends_an_answer_the_engine_never_took(error):
    async def run():
        engine = _StoppingEngine(error)
        held = _held_request(engine)
        held.feed([1, 2])
        await asyncio.sleep(0.01)
        answer = held.answer([1, 2, 3], _sampling_params())
        engine.stop.set()
        try:
            return [output.text async for output in answer]
        finally:
            await held.close()

    if error is None:
        assert asyncio.run(asyncio.wait_for(run(), timeout=1)) == []
    else:
        with pytest.raises(RuntimeError, match="engine stopped"):
            asyncio.run(asyncio.wait_for(run(), timeout=1))


def test_turn_closes_its_held_prefill_when_cancelled_during_generation_setup():
    held = _FakeHeldRequest()
    prefill_seen = asyncio.Event()
    generation_started = asyncio.Event()
    borrowed = []

    async def prefill(messages, updates, tool_options, committed):
        async for _ in updates:
            prefill_seen.set()
        return held

    async def chat_completion(messages, max_output_tokens, tool_options, prefill):
        borrowed.append(prefill)
        generation_started.set()
        await asyncio.Event().wait()

    async def request_stream():
        yield {"type": "session.update", "session": _text_session()}
        yield {"type": "input_text.append", "text": "Hello"}
        await asyncio.wait_for(prefill_seen.wait(), timeout=5)
        yield {"type": "input_text.commit"}
        yield {"type": "response.create"}
        await asyncio.wait_for(generation_started.wait(), timeout=5)
        yield {"type": "response.cancel"}

    async def run():
        handler = RealtimeTextHandler(
            model_name=TEXT_MODEL,
            chat_completion_factory=chat_completion,
            text_prefill_factory=prefill,
        )
        return [event async for event in handler.generate(request_stream(), _Context())]

    result = asyncio.run(asyncio.wait_for(run(), timeout=5))

    done = next(event for event in result if event["type"] == "response.done")
    assert done["response"]["status"] == "cancelled"
    assert borrowed == [held]
    assert held.closed == 1


def test_response_cancel_waits_for_committed_prefill_cleanup():
    async def run():
        prefill_seen = asyncio.Event()
        cleanup_started = asyncio.Event()
        release_cleanup = asyncio.Event()
        prefill_done = asyncio.Event()

        async def prefill(messages, updates, tool_options, committed):
            try:
                async for _ in updates:
                    prefill_seen.set()
            finally:
                cleanup_started.set()
                await release_cleanup.wait()
                prefill_done.set()

        async def chat_completion(messages, max_output_tokens, tool_options, prefill):
            raise AssertionError("cancelled response must not start generation")

        handler = RealtimeTextHandler(
            model_name=TEXT_MODEL,
            chat_completion_factory=chat_completion,
            text_prefill_factory=prefill,
        )
        task = asyncio.create_task(
            _drive(
                handler,
                [
                    {"type": "session.update", "session": _text_session()},
                    {"type": "input_text.append", "text": "Hello"},
                    {"type": "input_text.commit"},
                    {"type": "response.create"},
                    {"type": "response.cancel"},
                ],
                before_commit=prefill_seen,
            )
        )
        try:
            await asyncio.wait_for(cleanup_started.wait(), timeout=5)
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(asyncio.shield(task), timeout=0.01)
        finally:
            release_cleanup.set()
            result = await asyncio.wait_for(task, timeout=5)
            await asyncio.wait_for(prefill_done.wait(), timeout=5)

        responses = [event for event in result if event["type"] == "response.done"]
        assert len(responses) == 1
        assert responses[0]["response"]["status"] == "cancelled"

    asyncio.run(run())


def test_text_buffer_clear_discards_input_and_allows_replay():
    prefill_texts = []
    prefill_seen = asyncio.Event()

    async def prefill(messages, updates, tool_options, committed):
        del messages
        async for text in updates:
            prefill_texts.append(text)
            if text == "correct":
                prefill_seen.set()

    async def chat_completion(messages, max_output_tokens, tool_options, prefill):
        del max_output_tokens
        assert messages[-1] == {"role": "user", "content": "correct"}

        async def frames():
            yield 'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'

        return frames()

    result = asyncio.run(
        _drive(
            RealtimeTextHandler(
                model_name=TEXT_MODEL,
                chat_completion_factory=chat_completion,
                text_prefill_factory=prefill,
            ),
            [
                {"type": "session.update", "session": _text_session()},
                {"type": "input_text.append", "text": "incorrect"},
                {"type": "input_text.clear"},
                {"type": "input_text.append", "text": "correct"},
                {"type": "input_text.commit"},
                {"type": "response.create"},
            ],
            before_commit=prefill_seen,
        )
    )

    user_items = [
        event["item"]
        for event in result
        if event["type"] == "conversation.item.done" and event["item"]["role"] == "user"
    ]
    assert len(user_items) == 1
    assert user_items[0]["content"][0]["text"] == "correct"
    assert "correct" in prefill_texts
    done = next(event for event in result if event["type"] == "response.done")
    assert done["response"]["status"] == "completed"


def test_text_prefill_failure_does_not_fail_final_generation():
    prefill_failed = asyncio.Event()

    async def failed_prefill(messages, updates, tool_options, committed):
        del messages
        async for _ in updates:
            prefill_failed.set()
            raise RuntimeError("prefill failed")

    async def chat_completion(messages, max_output_tokens, tool_options, prefill):
        del messages, max_output_tokens

        async def frames():
            yield 'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'

        return frames()

    result = asyncio.run(
        _drive(
            RealtimeTextHandler(
                model_name=TEXT_MODEL,
                chat_completion_factory=chat_completion,
                text_prefill_factory=failed_prefill,
            ),
            [
                {"type": "session.update", "session": _text_session()},
                {"type": "input_text.append", "text": "Hello"},
                {"type": "input_text.commit"},
                {"type": "response.create"},
            ],
            before_commit=prefill_failed,
        )
    )

    done = next(event for event in result if event["type"] == "response.done")
    assert done["response"]["status"] == "completed"


@pytest.mark.parametrize("prefill_fails", [False, True])
def test_text_buffer_coalesces_updates_and_limits_bytes(monkeypatch, prefill_fails):
    monkeypatch.setattr("dynamo.vllm.realtime.handlers.text.MAX_TEXT_BUFFER_BYTES", 8)

    async def scenario():
        seen = asyncio.Event()
        updates_seen = []

        async def factory(messages, updates, tool_options, committed):
            async for text in updates:
                updates_seen.append(text)
                seen.set()
                if prefill_fails:
                    raise RuntimeError("prefill failed")

        prefill = _TextPrefill(messages=[], factory=factory)
        try:
            prefill.append("ab")
            prefill.append("\u20ac")
            await seen.wait()
            if prefill_fails:
                await asyncio.gather(prefill.task, return_exceptions=True)
            assert updates_seen == ["ab\u20ac"]
            prefill.append("123")
            with pytest.raises(ValueError, match="input text exceeds"):
                prefill.append("4")
            assert prefill.text == "ab\u20ac123"
        finally:
            await prefill.cancel()

    asyncio.run(asyncio.wait_for(scenario(), timeout=1))


def test_text_buffer_must_be_committed_before_response():
    async def unused_chat_completion(
        messages, max_output_tokens, tool_options, prefill
    ):
        raise AssertionError((messages, max_output_tokens))

    async def prefill(messages, updates, tool_options, committed):
        del messages
        async for _ in updates:
            pass

    result = asyncio.run(
        _drive(
            RealtimeTextHandler(
                model_name=TEXT_MODEL,
                chat_completion_factory=unused_chat_completion,
                text_prefill_factory=prefill,
            ),
            [
                {"type": "session.update", "session": _text_session()},
                {"type": "input_text.append", "text": "Hello"},
                {"type": "response.create"},
            ],
        )
    )

    error = next(event for event in result if event["type"] == "error")
    assert error["error"]["code"] == "input_not_committed"


@pytest.mark.parametrize(
    "event,message",
    [
        ({"type": "input_text.append", "text": ""}, "non-empty"),
        ({"type": "input_text.append", "text": 123}, "non-empty"),
        ({"type": "input_text.append", "text": "123456789"}, "exceeds"),
        ({"type": "input_text.commit"}, "buffer is empty"),
    ],
)
def test_invalid_text_buffer_events_are_recoverable(monkeypatch, event, message):
    monkeypatch.setattr("dynamo.vllm.realtime.handlers.text.MAX_TEXT_BUFFER_BYTES", 8)

    async def chat_completion(messages, max_output_tokens, tool_options, prefill):
        assert messages == [
            {"role": "system", "content": "Recovered"},
            {"role": "user", "content": "Hi"},
        ]

        async def frames():
            yield 'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'

        return frames()

    async def unused_prefill(messages, updates, tool_options, committed):
        raise AssertionError((messages, updates))

    result = asyncio.run(
        _drive(
            RealtimeTextHandler(
                model_name=TEXT_MODEL,
                chat_completion_factory=chat_completion,
                text_prefill_factory=unused_prefill,
            ),
            [
                {"type": "session.update", "session": _text_session()},
                event,
                {
                    "type": "session.update",
                    "session": _text_session(instructions="Recovered"),
                },
                _text_item("Hi"),
                {"type": "response.create"},
            ],
        )
    )

    errors = [item for item in result if item["type"] == "error"]
    assert len(errors) == 1
    assert message in errors[0]["error"]["message"]
    assert result[-1]["response"]["status"] == "completed"


LOOKUP_TOOL = {
    "type": "function",
    "name": "lookup",
    "description": "Look up a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
}
CHAT_LOOKUP_TOOL = {
    "type": "function",
    "function": {
        "name": "lookup",
        "description": "Look up a city.",
        "parameters": LOOKUP_TOOL["parameters"],
    },
}


@pytest.mark.parametrize(
    "option",
    [
        {"prompt": {"id": "pmpt_required", "variables": {"context": "required"}}},
        {"reasoning": {"effort": "huge"}},
        {"tool_choice": {"type": "mcp", "server_label": "remote", "name": "lookup"}},
        {"tools": [{"type": "mcp", "server_label": "remote"}]},
        {"tool_choice": "required"},
        {"tool_choice": {"type": "function", "name": "lookup"}},
        {"tools": [LOOKUP_TOOL], "tool_choice": {"type": "function", "name": "other"}},
        {"metadata": []},
        {"metadata": {"topic": 1}},
        {"parallel_tool_calls": "no"},
    ],
)
def test_response_rejects_unsupported_options(option):
    async def unused_chat_completion(
        messages, max_output_tokens, tool_options, prefill
    ):
        raise AssertionError((messages, max_output_tokens))

    result = asyncio.run(
        _drive(
            RealtimeTextHandler(
                model_name=TEXT_MODEL,
                chat_completion_factory=unused_chat_completion,
            ),
            [
                {"type": "session.update", "session": _text_session()},
                _text_response(**option),
            ],
        )
    )
    assert [event["type"] for event in result] == ["session.updated", "error"]
    assert result[-1]["error"]["code"] == "invalid_response"


def test_text_session_streams_function_calls_and_accepts_their_output():
    calls = []

    async def chat_completion(messages, max_output_tokens, tool_options, prefill):
        calls.append((messages, tool_options))

        async def frames():
            if len(calls) == 1:
                yield 'data: {"choices":[{"delta":{"reasoning":"think","content":"Checking."}}]}\n\n'
                yield (
                    'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1",'
                    '"type":"function","function":{"name":"lookup","arguments":"{\\"city\\""}}]}}]}\n\n'
                )
                yield (
                    'data: {"choices":[{"delta":{"tool_calls":[{"index":0,'
                    '"function":{"arguments":": \\"Pune\\"}"}}]},"finish_reason":"tool_calls"}]}\n\n'
                )
            else:
                yield 'data: {"choices":[{"delta":{"content":"Sunny."},"finish_reason":"stop"}]}\n\n'
            yield "data: [DONE]\n\n"

        return frames()

    async def run():
        first_done = asyncio.Event()

        async def request_stream():
            yield {
                "type": "session.update",
                "session": _text_session(tools=[LOOKUP_TOOL], tool_choice="auto"),
            }
            yield _text_item("Weather in Pune?")
            yield {"type": "response.create"}
            await asyncio.wait_for(first_done.wait(), timeout=5)
            yield {
                "type": "conversation.item.create",
                "item": {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": '{"sky": "sunny"}',
                },
            }
            yield {"type": "response.create"}

        handler = RealtimeTextHandler(
            model_name=TEXT_MODEL, chat_completion_factory=chat_completion
        )
        events = []
        async for event in handler.generate(request_stream(), _Context()):
            events.append(event)
            if event["type"] == "response.done":
                first_done.set()
        return events

    result = asyncio.run(run())

    assert calls[0][1] == {"tools": [CHAT_LOOKUP_TOOL], "tool_choice": "auto"}
    deltas = [
        event["delta"]
        for event in result
        if event["type"] == "response.function_call_arguments.delta"
    ]
    assert "".join(deltas) == '{"city": "Pune"}'
    first_done = next(event for event in result if event["type"] == "response.done")
    assert first_done["response"]["status"] == "completed"
    message, function_call = first_done["response"]["output"]
    assert message["content"] == [{"type": "output_text", "text": "Checking."}]
    assert function_call["type"] == "function_call"
    assert function_call["call_id"] == "call_1"
    assert function_call["name"] == "lookup"
    assert function_call["arguments"] == '{"city": "Pune"}'
    assert calls[1][0][-3:] == [
        {"role": "user", "content": "Weather in Pune?"},
        {
            "role": "assistant",
            "content": "Checking.",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": '{"city": "Pune"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": '{"sky": "sunny"}'},
    ]
    assert result[-1]["response"]["output"][0]["content"] == [
        {"type": "output_text", "text": "Sunny."}
    ]


def test_text_prefill_renders_with_session_tools():
    prefill_options = []
    prefill_seen = asyncio.Event()

    async def prefill(messages, updates, tool_options, committed):
        prefill_options.append(tool_options)
        async for _ in updates:
            prefill_seen.set()

    async def chat_completion(messages, max_output_tokens, tool_options, prefill):
        assert tool_options == {"tools": [CHAT_LOOKUP_TOOL]}

        async def frames():
            yield 'data: {"choices":[{"delta":{"content":"Hi"},"finish_reason":"stop"}]}\n\n'
            yield "data: [DONE]\n\n"

        return frames()

    asyncio.run(
        _drive(
            RealtimeTextHandler(
                model_name=TEXT_MODEL,
                chat_completion_factory=chat_completion,
                text_prefill_factory=prefill,
            ),
            [
                {
                    "type": "session.update",
                    "session": _text_session(tools=[LOOKUP_TOOL]),
                },
                {"type": "input_text.append", "text": "Hello"},
                {"type": "input_text.commit"},
                {"type": "response.create"},
            ],
            before_commit=prefill_seen,
        )
    )

    assert prefill_options == [{"tools": [CHAT_LOOKUP_TOOL]}]


@pytest.mark.parametrize("metadata", [None, {}, {"topic": "classification"}])
@pytest.mark.parametrize("finish_reason", ["stop", "length"])
def test_out_of_band_response_preserves_metadata(metadata, finish_reason):
    async def chat_completion(messages, max_output_tokens, tool_options, prefill):
        async def frames():
            yield f'data: {{"choices":[{{"delta":{{"content":"support"}},"finish_reason":"{finish_reason}"}}]}}\n\n'
            yield "data: [DONE]\n\n"

        return frames()

    result = asyncio.run(
        _drive(
            RealtimeTextHandler(
                model_name=TEXT_MODEL,
                chat_completion_factory=chat_completion,
            ),
            [
                {"type": "session.update", "session": _text_session()},
                _text_response(metadata=metadata, tool_choice="none"),
            ],
        )
    )

    responses = [
        event["response"]
        for event in result
        if event["type"] in ("response.created", "response.done")
    ]
    assert len(responses) == 2
    for response in responses:
        if metadata is None:
            assert "metadata" not in response
        else:
            assert response["metadata"] == metadata
    assert responses[-1]["status"] == (
        "completed" if finish_reason == "stop" else "incomplete"
    )
    assert responses[-1]["output"][0]["content"] == [
        {"type": "output_text", "text": "support"}
    ]
    assert not any(event["type"].startswith("conversation.") for event in result)


@pytest.mark.parametrize(
    "session_update, item, code",
    [
        ({"output_modalities": ["audio"]}, _text_item("Hello"), "invalid_session"),
        ({"truncation": "auto"}, _text_item("Hello"), "invalid_session"),
        ({"tool_choice": "required"}, _text_item("Hello"), "invalid_session"),
        (
            {
                "truncation": {
                    "type": "retention_ratio",
                    "retention_ratio": 0.5,
                    "token_limits": {"post_instructions": 1},
                }
            },
            _text_item("Hello"),
            "invalid_session",
        ),
        (
            {},
            {
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_audio", "audio": "..."}],
                },
            },
            "invalid_item",
        ),
    ],
)
def test_text_session_rejects_unsupported_options(session_update, item, code):
    async def unused_chat_completion(
        messages, max_output_tokens, tool_options, prefill
    ):
        raise AssertionError((messages, max_output_tokens))

    result = asyncio.run(
        _drive(
            RealtimeTextHandler(
                model_name=TEXT_MODEL,
                chat_completion_factory=unused_chat_completion,
            ),
            [
                {
                    "type": "session.update",
                    "session": _text_session(**session_update),
                },
                item,
            ],
        )
    )

    errors = [event for event in result if event["type"] == "error"]
    assert len(errors) == 1
    assert errors[0]["error"]["code"] == code
    if code == "invalid_session":
        assert not any(event["type"] == "session.updated" for event in result)


@pytest.mark.parametrize("after_first_delta", [False, True])
def test_response_cancel_aborts_generation(after_first_delta):
    metadata = {"request_id": "cancelled-turn"}

    async def scenario():
        started = asyncio.Event()

        async def chat_completion(messages, max_output_tokens, tool_options, prefill):
            del messages, max_output_tokens

            async def frames():
                started.set()
                yield 'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'
                await asyncio.Event().wait()
                yield "data: [DONE]\n\n"

            return frames()

        handler = RealtimeTextHandler(
            model_name=TEXT_MODEL,
            chat_completion_factory=chat_completion,
        )

        async def request_stream():
            yield {"type": "session.update", "session": _text_session()}
            yield _text_item("Wait")
            yield _text_response(conversation="auto", metadata=metadata)
            if after_first_delta:
                await started.wait()
            yield {"type": "response.cancel"}

        return [event async for event in handler.generate(request_stream(), _Context())]

    result = asyncio.run(asyncio.wait_for(scenario(), timeout=1))

    done = [event for event in result if event["type"] == "response.done"]
    assert len(done) == 1
    assert done[0]["response"]["metadata"] == metadata
    assert done[0]["response"]["status"] == "cancelled"
    assert done[0]["response"]["status_details"] == {
        "type": "cancelled",
        "reason": "client_cancelled",
    }
    response_events = [
        event["type"] for event in result if event["type"].startswith("response.")
    ]
    assert response_events == [
        "response.created",
        "response.output_item.added",
        "response.content_part.added",
        *(["response.output_text.delta"] if after_first_delta else []),
        "response.output_text.done",
        "response.content_part.done",
        "response.output_item.done",
        "response.done",
    ]
    assert done[0]["response"]["output"][0]["status"] == "incomplete"
    assert done[0]["response"]["output"][0]["content"] == (
        [{"type": "output_text", "text": "partial"}] if after_first_delta else []
    )


@pytest.mark.parametrize("signal", ["stop_generating", "kill"])
@pytest.mark.parametrize("pending", ["factory", "first_frame", "next_frame"])
@pytest.mark.parametrize("cancel_response", [False, True])
def test_context_cancellation_closes_pending_text_generation(
    signal, pending, cancel_response
):
    async def scenario():
        started = asyncio.Event()
        closed = asyncio.Event()
        context = _Context()

        async def cleanup():
            if cancel_response:
                # Disconnect while response.cancel is already aborting the engine.
                getattr(context, signal)()
            await asyncio.sleep(0)
            closed.set()

        async def chat_completion(messages, max_output_tokens, tool_options, prefill):
            del messages, max_output_tokens
            if pending == "factory":
                try:
                    started.set()
                    await asyncio.Event().wait()
                finally:
                    await cleanup()

            async def frames():
                try:
                    if pending == "next_frame":
                        yield 'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'
                    started.set()
                    await asyncio.Event().wait()
                finally:
                    await cleanup()

            return frames()

        handler = RealtimeTextHandler(
            model_name=TEXT_MODEL, chat_completion_factory=chat_completion
        )

        async def request_stream():
            yield {"type": "session.update", "session": _text_session()}
            yield _text_item("Wait")
            yield {"type": "response.create"}
            await started.wait()
            if cancel_response:
                yield {"type": "response.cancel"}
            else:
                getattr(context, signal)()

        result = [event async for event in handler.generate(request_stream(), context)]
        assert closed.is_set()
        assert any(event["type"] == "response.created" for event in result)
        responses = [event for event in result if event["type"] == "response.done"]
        assert len(responses) == int(cancel_response)
        if cancel_response:
            assert responses[0]["response"]["status"] == "cancelled"

    asyncio.run(asyncio.wait_for(scenario(), timeout=1))


def test_connection_cancellation_waits_for_response_cancel_cleanup():
    async def scenario():
        started = asyncio.Event()
        cleanup_started = asyncio.Event()
        release_cleanup = asyncio.Event()
        closed = asyncio.Event()

        async def chat_completion(messages, max_output_tokens, tool_options, prefill):
            del messages, max_output_tokens

            async def frames():
                try:
                    started.set()
                    yield 'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'
                    await asyncio.Event().wait()
                finally:
                    cleanup_started.set()
                    await release_cleanup.wait()
                    closed.set()

            return frames()

        handler = RealtimeHandler(
            {
                "realtime": RealtimeTextHandler(
                    model_name=TEXT_MODEL, chat_completion_factory=chat_completion
                )
            }
        )

        async def request_stream():
            yield {"type": "session.update", "session": _text_session()}
            yield _text_item("Wait")
            yield {"type": "response.create"}
            await started.wait()
            yield {"type": "response.cancel"}

        async def consume():
            async for _ in handler.generate(request_stream(), _Context()):
                pass

        consumer = asyncio.create_task(consume())
        try:
            await cleanup_started.wait()
            consumer.cancel()
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(asyncio.shield(consumer), timeout=0.01)
        finally:
            release_cleanup.set()
            result = await asyncio.gather(consumer, return_exceptions=True)

        assert isinstance(result[0], asyncio.CancelledError)
        assert closed.is_set()

    asyncio.run(asyncio.wait_for(scenario(), timeout=5))


@pytest.mark.parametrize("stop_context", [False, True])
def test_cancellation_under_backpressure_closes_chat_stream(stop_context):
    async def scenario():
        started = asyncio.Event()
        closed = asyncio.Event()
        context = _Context()

        async def frames():
            try:
                started.set()
                yield 'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'
            finally:
                await asyncio.sleep(0)
                closed.set()

        stream = frames()

        async def chat_completion(messages, max_tokens, tool_options, prefill):
            return stream

        handler = RealtimeTextHandler(
            model_name=TEXT_MODEL, chat_completion_factory=chat_completion
        )
        turn = _TextTurn(
            messages=[],
            max_output_tokens=32,
            wire_max_output_tokens=32,
            add_to_conversation=False,
            items=[],
        )
        while not turn.events.full():
            turn.events.put_nowait({})
        task = asyncio.create_task(handler._run_turn(turn, context))
        await started.wait()
        task.cancel()
        if stop_context:
            # Queue the stop callback behind the already scheduled task cleanup.
            context.stop_generating()
        await asyncio.gather(task, return_exceptions=True)
        assert closed.is_set()

    asyncio.run(asyncio.wait_for(scenario(), timeout=1))


@pytest.mark.parametrize("close_early", [False, True])
@pytest.mark.parametrize("requested", [None, 8, 32, 64])
def test_text_serving_closes_nested_engine_stream(monkeypatch, close_early, requested):
    from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
    from vllm.entrypoints.serve.utils.api_utils import get_max_tokens

    from dynamo.vllm.realtime.factories import build_realtime_text_factories

    monkeypatch.setattr(OpenAIServingChat, "__init__", lambda self, **kwargs: None)
    monkeypatch.setattr(
        "vllm.renderers.online_renderer.OnlineRenderer", lambda **kwargs: None
    )
    monkeypatch.setattr(
        "dynamo.vllm.realtime.factories._build_models", lambda **kwargs: None
    )

    async def scenario():
        closed = asyncio.Event()

        async def engine_output():
            try:
                yield "data: [DONE]\n\n"
            finally:
                await asyncio.sleep(0)
                closed.set()

        engine_stream = engine_output()

        async def create(self, request):
            # Omission stays unset; vLLM applies the ceiling while resolving it.
            assert request.max_completion_tokens == requested
            assert get_max_tokens(
                4096, request.max_completion_tokens, 8, {}, self.override_max_tokens
            ) == (32 if requested is None else min(requested, 32))
            return self.chat_completion_stream_generator(request, engine_stream)

        async def frames(self, request, result_generator):
            async for frame in result_generator:
                yield frame

        monkeypatch.setattr(OpenAIServingChat, "create_chat_completion", create)
        monkeypatch.setattr(
            OpenAIServingChat, "chat_completion_stream_generator", frames
        )
        factory, _ = build_realtime_text_factories(
            engine_client=SimpleNamespace(model_config=None, renderer=None),
            model_name=TEXT_MODEL,
            model_path=TEXT_MODEL,
            chat_template_path=None,
            output_token_limit=32,
        )
        stream = await factory([{"role": "user", "content": "Hi"}], requested, {}, None)
        await anext(stream)
        if close_early:
            await stream.aclose()
        else:
            assert [frame async for frame in stream] == []
        assert closed.is_set()

    asyncio.run(asyncio.wait_for(scenario(), timeout=1))


def test_generation_failure_closes_announced_response_item():
    metadata = {"request_id": "failed-turn"}

    async def failed_chat_completion(
        messages, max_output_tokens, tool_options, prefill
    ):
        del messages, max_output_tokens
        raise RuntimeError("engine unavailable")

    result = asyncio.run(
        _drive(
            RealtimeTextHandler(
                model_name=TEXT_MODEL,
                chat_completion_factory=failed_chat_completion,
            ),
            [
                {"type": "session.update", "session": _text_session()},
                _text_item("Hello"),
                _text_response(conversation="auto", metadata=metadata),
            ],
        )
    )

    response_events = [
        event["type"] for event in result if event["type"].startswith("response.")
    ]
    assert response_events == [
        "response.created",
        "response.output_item.added",
        "response.content_part.added",
        "response.output_text.done",
        "response.content_part.done",
        "response.output_item.done",
        "response.done",
    ]
    assert result[-1]["response"]["status"] == "failed"
    assert result[-1]["response"]["metadata"] == metadata


@pytest.mark.parametrize(
    "cancelled_text, response_options",
    [
        pytest.param(None, {}, id="completed"),
        pytest.param("", {}, id="cancelled-empty"),
        pytest.param("partial", {}, id="cancelled-partial"),
        pytest.param(None, {"conversation": "none"}, id="out-of-band"),
        pytest.param(None, {"input": []}, id="empty-input"),
        pytest.param(
            None, {"conversation": "none", "input": []}, id="out-of-band-empty-input"
        ),
    ],
)
def test_text_session_starts_next_turn_immediately_after_response_done(
    cancelled_text, response_options
):
    async def scenario():
        calls = []
        started = asyncio.Event()

        async def chat_completion(messages, max_output_tokens, tool_options, prefill):
            del max_output_tokens
            calls.append(messages)
            started.set()

            async def frames():
                if len(calls) == 1 and cancelled_text is not None:
                    if cancelled_text:
                        yield f'data: {{"choices":[{{"delta":{{"content":"{cancelled_text}"}}}}]}}\n\n'
                    await asyncio.Event().wait()
                reply = f"reply {len(calls)}"
                yield f'data: {{"choices":[{{"delta":{{"content":"{reply}"}},"finish_reason":"stop"}}]}}\n\n'
                yield "data: [DONE]\n\n"

            return frames()

        requests = asyncio.Queue()

        async def request_stream():
            while (event := await requests.get()) is not None:
                yield event

        responses = RealtimeTextHandler(
            model_name=TEXT_MODEL,
            chat_completion_factory=chat_completion,
        ).generate(request_stream(), _Context())
        await requests.put({"type": "session.update", "session": _text_session()})
        item = _text_item("Fi", item_id="user_1")
        item["item"]["content"].append({"type": "input_text", "text": "rst"})
        await requests.put(item)
        await requests.put(
            _text_response(
                conversation=response_options.get("conversation", "auto"),
                input=response_options.get("input"),
                instructions="Answer clearly.",
            )
            if response_options
            else {"type": "response.create"}
        )

        first = []
        while not first or first[-1]["type"] != "response.done":
            first.append(await anext(responses))
            cancel_after = (
                "response.output_text.delta" if cancelled_text else "response.created"
            )
            if cancelled_text is not None and first[-1]["type"] == cancel_after:
                await started.wait()
                await requests.put({"type": "response.cancel"})

        await requests.put(_text_item("Second", item_id="user_2"))
        await requests.put({"type": "response.create"})
        await requests.put(None)
        remaining = [event async for event in responses]

        return calls, first + remaining

    calls, events = asyncio.run(asyncio.wait_for(scenario(), timeout=1))

    done = [event for event in events if event["type"] == "response.done"]
    assert len(done) == 2
    assert done[0]["response"]["status"] == (
        "completed" if cancelled_text is None else "cancelled"
    )
    first_input = (
        []
        if response_options.get("input") == []
        else [{"role": "user", "content": "First"}]
    )
    assistant_history = (
        []
        if response_options.get("conversation") == "none"
        else [
            {
                "role": "assistant",
                "content": "reply 1" if cancelled_text is None else cancelled_text,
            }
        ]
    )
    assert calls == [
        [
            {"role": "system", "content": "Answer clearly."},
            *first_input,
        ],
        [
            {"role": "system", "content": "Answer clearly."},
            {"role": "user", "content": "First"},
            *assistant_history,
            {"role": "user", "content": "Second"},
        ],
    ]


def test_transcription_session_streams_canonical_events_and_resamples_audio():
    pcm = np.linspace(-12_000, 12_000, 2_400, dtype=np.int16).tobytes()
    engine = _FakeEngine()
    events = [
        {"type": "session.update", "session": _session()},
        {
            "type": "input_audio_buffer.append",
            "audio": base64.b64encode(pcm).decode(),
        },
        {"type": "input_audio_buffer.commit"},
    ]

    result = asyncio.run(_drive(_handler(engine), events))
    event_types = [event["type"] for event in result]

    assert event_types == [
        "session.updated",
        "input_audio_buffer.committed",
        "conversation.item.input_audio_transcription.delta",
        "conversation.item.input_audio_transcription.delta",
        "conversation.item.input_audio_transcription.completed",
    ]
    committed = result[1]
    assert all(event.get("item_id") == committed["item_id"] for event in result[2:])
    assert "".join(event["delta"] for event in result[2:4]) == "hello world"
    assert result[-1]["transcript"] == "hello world"
    assert result[-1]["usage"] == {
        "type": "tokens",
        "input_tokens": 3,
        "output_tokens": 3,
        "total_tokens": 6,
        "input_token_details": {"audio_tokens": 3, "text_tokens": 0},
    }
    assert len(engine.audio) == 1
    assert abs(engine.audio[0].size - 1_600) <= 1


@pytest.mark.parametrize(
    "event, message",
    [
        ({"type": "input_audio_buffer.append", "audio": "not base64"}, "valid base64"),
        ({"type": "input_audio_buffer.append", "audio": 123}, "base64 string"),
        ({"type": "input_audio_buffer.commit"}, "buffer is empty"),
    ],
)
def test_invalid_audio_events_return_recoverable_errors(event, message):
    result = asyncio.run(
        _drive(
            _handler(_FakeEngine()),
            [{"type": "session.update", "session": _session()}, event],
        )
    )

    errors = [item for item in result if item["type"] == "error"]
    assert len(errors) == 1
    assert message in errors[0]["error"]["message"]


def test_invalid_audio_format_returns_recoverable_session_error():
    session = _session()
    session["audio"]["input"]["format"] = "pcm16"

    result = asyncio.run(
        _drive(
            _handler(_FakeEngine()),
            [{"type": "session.update", "session": session}],
        )
    )

    assert [event["type"] for event in result] == ["error"]
    assert result[0]["error"]["code"] == "invalid_session"
    assert "format must be an object" in result[0]["error"]["message"]


@pytest.mark.parametrize(
    "audio_input_update, transcription_update, message",
    [
        ({"format": {"type": "audio/pcm", "rate": 16_000}}, {}, "24000 Hz"),
        ({}, {"language": "fr"}, "only English"),
        ({}, {"prompt": "Dynamo vocabulary"}, "prompts are not supported"),
        ({"noise_reduction": {"type": "near_field"}}, {}, "not supported"),
    ],
)
def test_unsupported_session_options_are_rejected(
    audio_input_update, transcription_update, message
):
    session = _session()
    audio_input = session["audio"]["input"]
    audio_input.update(audio_input_update)
    audio_input["transcription"].update(transcription_update)

    result = asyncio.run(
        _drive(
            _handler(_FakeEngine()),
            [{"type": "session.update", "session": session}],
        )
    )

    assert [event["type"] for event in result] == ["error"]
    assert message in result[0]["error"]["message"]


def test_server_vad_is_rejected_until_worker_supports_it():
    server_vad = {
        "type": "server_vad",
        "prefix_padding_ms": 300,
        "silence_duration_ms": 500,
        "threshold": 0.5,
    }
    result = asyncio.run(
        _drive(
            _handler(_FakeEngine()),
            [
                {
                    "type": "session.update",
                    "session": _session(turn_detection=server_vad),
                }
            ],
        )
    )

    assert [event["type"] for event in result] == ["error"]
    assert "server turn detection is not supported" in result[0]["error"]["message"]


def test_clear_cancels_uncommitted_turn_and_allows_next_utterance():
    pcm = base64.b64encode(np.ones(480, dtype=np.int16).tobytes()).decode()
    engine = _FakeEngine()
    result = asyncio.run(
        _drive(
            _handler(engine),
            [
                {"type": "session.update", "session": _session()},
                {"type": "input_audio_buffer.append", "audio": pcm},
                {"type": "input_audio_buffer.clear"},
                {"type": "input_audio_buffer.append", "audio": pcm},
                {"type": "input_audio_buffer.commit"},
            ],
        )
    )

    assert "input_audio_buffer.cleared" in [event["type"] for event in result]
    completed = [
        event
        for event in result
        if event["type"] == "conversation.item.input_audio_transcription.completed"
    ]
    assert len(completed) == 1


def test_transcription_bare_engine_error_fails_the_turn():
    class ErrorEngine:
        async def generate(self, *, prompt, sampling_params, request_id):
            async for _ in prompt:
                pass
            yield SimpleNamespace(
                prompt_token_ids=[1, 2, 3],
                outputs=[
                    SimpleNamespace(text="hel", token_ids=[10], finish_reason="error")
                ],
            )

    pcm = base64.b64encode(np.ones(480, dtype=np.int16).tobytes()).decode()
    result = asyncio.run(
        _drive(
            _handler(ErrorEngine()),
            [
                {"type": "session.update", "session": _session()},
                {"type": "input_audio_buffer.append", "audio": pcm},
                {"type": "input_audio_buffer.commit"},
            ],
        )
    )

    types = [event["type"] for event in result]
    assert "conversation.item.input_audio_transcription.failed" in types
    assert "conversation.item.input_audio_transcription.completed" not in types


def test_next_turn_is_pumped_while_previous_turn_uses_engine_slot():
    class _BlockingFirstEngine:
        def __init__(self, release: asyncio.Event) -> None:
            self.release = release
            self.started = 0

        async def generate(self, *, prompt, sampling_params, request_id):
            del sampling_params, request_id
            async for _ in prompt:
                pass
            self.started += 1
            if self.started == 1:
                await self.release.wait()
            yield SimpleNamespace(
                prompt_token_ids=[1],
                outputs=[SimpleNamespace(text="ok", token_ids=[2])],
            )

    async def scenario():
        release = asyncio.Event()
        engine = _BlockingFirstEngine(release)
        handler = _handler(engine)
        pcm = base64.b64encode(np.ones(480, dtype=np.int16).tobytes()).decode()

        async def request_stream():
            yield {"type": "session.update", "session": _session()}
            for _ in range(2):
                yield {"type": "input_audio_buffer.append", "audio": pcm}
                yield {"type": "input_audio_buffer.commit"}
            release.set()

        result = await asyncio.wait_for(
            _collect(handler.generate(request_stream(), _Context())), timeout=1
        )
        return result, engine

    async def _collect(stream):
        return [event async for event in stream]

    result, engine = asyncio.run(scenario())

    completed = [
        event
        for event in result
        if event["type"] == "conversation.item.input_audio_transcription.completed"
    ]
    assert engine.started == 2
    assert len(completed) == 2


def test_from_engine_rejects_unsupported_model_at_startup(monkeypatch):
    pytest.importorskip("vllm.model_executor.models.interfaces")
    serving = SimpleNamespace(model_cls=SimpleNamespace(supports_realtime=False))
    monkeypatch.setattr(
        "dynamo.vllm.realtime.handlers.transcription.build_realtime_serving",
        lambda **_: serving,
    )

    with pytest.raises(ValueError, match="does not support realtime transcription"):
        RealtimeTranscriptionHandler.from_engine(
            engine_client=object(), model_name=MODEL, model_path=MODEL
        )


def test_native_transcription_emits_before_commit_and_feeds_tokens_back():
    async def scenario():
        partial_received = asyncio.Event()
        feedback = []

        async def streaming_input(audio_stream, input_stream):
            async for audio in audio_stream:
                yield audio
                feedback.append(await input_stream.get())

        class FeedbackEngine:
            async def generate(self, *, prompt, sampling_params, request_id):
                async for _ in prompt:
                    yield SimpleNamespace(
                        prompt_token_ids=[1, 2, 3],
                        outputs=[SimpleNamespace(text="word ", token_ids=[4, 5])],
                    )

        handler = RealtimeTranscriptionHandler(
            engine_client=FeedbackEngine(),
            model_name=MODEL,
            model_sample_rate=16_000,
            streaming_input_factory=streaming_input,
            sampling_params_factory=lambda: object(),
        )
        pcm = base64.b64encode(np.ones(2_400, dtype=np.int16).tobytes()).decode()

        async def request_stream():
            yield {"type": "session.update", "session": _session()}
            yield {"type": "input_audio_buffer.append", "audio": pcm}
            # A buffered-only implementation cannot finish this turn.
            await partial_received.wait()
            yield {"type": "input_audio_buffer.append", "audio": pcm}
            yield {"type": "input_audio_buffer.commit"}

        async def collect():
            events = []
            async for event in handler.generate(request_stream(), _Context()):
                events.append(event)
                if event["type"] == "conversation.item.input_audio_transcription.delta":
                    partial_received.set()
            return events

        events = await asyncio.wait_for(collect(), timeout=5)
        assert feedback == [[4, 5], [4, 5]]
        return events

    events = asyncio.run(scenario())
    types = [event["type"] for event in events]
    assert types.index(
        "conversation.item.input_audio_transcription.delta"
    ) < types.index("input_audio_buffer.committed")
    assert events[-1]["type"] == "conversation.item.input_audio_transcription.completed"
    assert events[-1]["transcript"] == "word word "
    assert events[-1]["usage"]["input_tokens"] == 3
    assert events[-1]["usage"]["output_tokens"] == 4


_QWEN_TEMPLATE = [100, 101]
_QWEN_GUESS = 900
_QWEN_EOS = 999
_QWEN_CLIP_SECONDS = 13


class _QwenTokenizer:
    def encode(self, text, *, truncation=None, add_special_tokens=True):
        del text, truncation, add_special_tokens
        return list(_QWEN_TEMPLATE)

    def decode(self, token_ids, *, skip_special_tokens=False):
        del skip_special_tokens
        names = {_QWEN_GUESS: "guess ", _QWEN_EOS: "<eos>"}
        return "".join(names.get(token, f"w{token} ") for token in token_ids)


class _QwenEngine:
    """Generates words within the token budget; guesses the clip's last two."""

    def __init__(
        self, *, words_per_second: int = 2, clip_seconds: int = _QWEN_CLIP_SECONDS
    ) -> None:
        self.prompts: list = []
        self.request_ids: list[str] = []
        self.words_per_second = words_per_second
        self.clip_seconds = clip_seconds

    async def generate(self, *, prompt, sampling_params, request_id):
        self.prompts.append(prompt)
        self.request_ids.append(request_id)
        if not isinstance(prompt, dict):
            # vLLM StreamingInput path: one resumable request per turn.
            async for _ in prompt:
                pass
            return
        seconds = len(prompt["multi_modal_data"]["audio"]) / 16_000
        words = list(range(1, round(seconds * self.words_per_second) + 1))
        if round(seconds) < self.clip_seconds:
            words[-2:] = [_QWEN_GUESS, _QWEN_GUESS]
        prefix = prompt["prompt_token_ids"][len(_QWEN_TEMPLATE) :]
        tokens = words[len(prefix) :] + [_QWEN_EOS]
        truncated = len(tokens) > sampling_params.max_tokens
        yield SimpleNamespace(
            prompt_token_ids=prompt["prompt_token_ids"],
            outputs=[
                SimpleNamespace(
                    token_ids=tokens[: sampling_params.max_tokens],
                    finish_reason="length" if truncated else "stop",
                    stop_reason=None,
                )
            ],
        )


def _realtime_serving(monkeypatch, model_cls):
    async def render_cmpl_async(prompts):
        return prompts

    async def transcribe_realtime(audio_stream, input_stream):
        del input_stream
        async for audio in audio_stream:
            yield {"prompt_token_ids": _QWEN_TEMPLATE, "multi_modal_data": audio}

    serving = SimpleNamespace(
        model_cls=model_cls,
        model_config=SimpleNamespace(is_encoder_decoder=False),
        renderer=SimpleNamespace(
            get_tokenizer=_QwenTokenizer, render_cmpl_async=render_cmpl_async
        ),
        transcribe_realtime=transcribe_realtime,
    )
    monkeypatch.setattr(
        "dynamo.vllm.realtime.handlers.transcription.build_realtime_serving",
        lambda **_: serving,
    )
    return serving


def _qwen_realtime_cls():
    qwen = pytest.importorskip("vllm.model_executor.models.qwen3_asr_realtime")

    class QwenRealtime(qwen.Qwen3ASRRealtimeGeneration):
        @classmethod
        def get_speech_to_text_config(cls, model_config, task_type):
            del model_config, task_type
            return SimpleNamespace(sample_rate=16_000)

    return QwenRealtime


def _seconds_of_pcm(seconds: int) -> list[dict]:
    pcm = base64.b64encode(np.ones(24_000, dtype=np.int16).tobytes()).decode()
    return [{"type": "input_audio_buffer.append", "audio": pcm}] * seconds


async def _drive_qwen_turn(handler) -> list[dict]:
    deltas = asyncio.Queue()

    async def request_stream():
        yield {"type": "session.update", "session": _session()}
        for seconds, wait_for_delta in ((6, False), (6, True), (1, True)):
            if wait_for_delta:
                await deltas.get()
            for event in _seconds_of_pcm(seconds):
                yield event
        yield {"type": "input_audio_buffer.commit"}

    events = []
    async for event in handler.generate(request_stream(), _Context()):
        events.append(event)
        if event["type"] == "conversation.item.input_audio_transcription.delta":
            deltas.put_nowait(event)
    return events


def test_qwen_transcription_decodes_accumulated_audio_as_one_user_turn(monkeypatch):
    _realtime_serving(monkeypatch, _qwen_realtime_cls())
    engine = _QwenEngine()
    handler = RealtimeTranscriptionHandler.from_engine(
        engine_client=engine, model_name=MODEL, model_path=MODEL
    )

    asyncio.run(asyncio.wait_for(_drive_qwen_turn(handler), timeout=5))

    # Each request is a plain prompt with one audio item: all audio so far,
    # never per-segment prompts appended to an earlier conversation.
    assert len(engine.prompts) >= 3
    assert all(isinstance(prompt, dict) for prompt in engine.prompts)
    lengths = [len(prompt["multi_modal_data"]["audio"]) for prompt in engine.prompts]
    assert lengths == sorted(set(lengths))
    assert lengths[-1] == _QWEN_CLIP_SECONDS * 16_000
    for prompt in engine.prompts:
        token_ids = prompt["prompt_token_ids"]
        assert token_ids[: len(_QWEN_TEMPLATE)] == _QWEN_TEMPLATE
        # The assistant prefix holds only heard words, never a rolled-back
        # guess or an end-of-sequence token.
        prefix = token_ids[len(_QWEN_TEMPLATE) :]
        assert prefix == list(range(1, len(prefix) + 1))
    assert len(set(engine.request_ids)) == len(engine.request_ids)


def test_qwen_transcription_deltas_only_grow_and_join_to_transcript(monkeypatch):
    _realtime_serving(monkeypatch, _qwen_realtime_cls())
    engine = _QwenEngine()
    handler = RealtimeTranscriptionHandler.from_engine(
        engine_client=engine, model_name=MODEL, model_path=MODEL
    )

    events = asyncio.run(asyncio.wait_for(_drive_qwen_turn(handler), timeout=5))

    types = [event["type"] for event in events]
    deltas = [
        event["delta"]
        for event in events
        if event["type"] == "conversation.item.input_audio_transcription.delta"
    ]
    expected = "".join(f"w{word} " for word in range(1, _QWEN_CLIP_SECONDS * 2 + 1))
    assert types.index(
        "conversation.item.input_audio_transcription.delta"
    ) < types.index("input_audio_buffer.committed")
    assert events[-1]["type"] == "conversation.item.input_audio_transcription.completed"
    assert events[-1]["transcript"] == expected
    assert "".join(deltas) == expected
    usage = events[-1]["usage"]
    assert usage["output_tokens"] == _QWEN_CLIP_SECONDS * 2
    # The last prompt's committed transcript prefix is text, not audio.
    last_prompt = engine.prompts[-1]["prompt_token_ids"]
    prefix_tokens = len(last_prompt) - len(_QWEN_TEMPLATE)
    assert prefix_tokens > 0
    assert usage["input_tokens"] == len(last_prompt)
    assert usage["input_token_details"] == {
        "audio_tokens": len(_QWEN_TEMPLATE),
        "text_tokens": prefix_tokens,
    }
    assert len({event["item_id"] for event in events if "item_id" in event}) == 1


@pytest.mark.parametrize("words_per_second", [12, 13])
def test_qwen_final_pass_reserves_uncommitted_tokens(words_per_second):
    engine = _QwenEngine(words_per_second=words_per_second, clip_seconds=10)
    tokenizer = _QwenTokenizer()

    async def render_prompt(audio, prefix):
        return {
            "prompt_token_ids": _QWEN_TEMPLATE + prefix,
            "multi_modal_data": {"audio": audio},
        }

    transcriber = Qwen3ASRTranscriber(
        engine_client=engine,
        render_prompt=render_prompt,
        decode=tokenizer.decode,
        sampling_params=lambda max_tokens: SimpleNamespace(max_tokens=max_tokens),
        sample_rate=16_000,
        max_tokens_per_segment=64,
    )

    async def drive():
        turn = _Turn(input_rate=16_000, model_sample_rate=16_000)
        turn.audio.put_nowait(np.ones(5 * 16_000, dtype=np.float32))
        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(transcriber.run_turn(turn, _Context()))
            first_delta = await turn.events.get()
            # Queue the final interval and commit together before the next pass.
            turn.audio.put_nowait(np.ones(5 * 16_000, dtype=np.float32))
            turn.audio.put_nowait(None)
        events = [first_delta]
        while not turn.events.empty():
            events.append(turn.events.get_nowait())
        return events

    events = asyncio.run(asyncio.wait_for(drive(), timeout=5))

    assert len(engine.prompts) == 2
    assert events[0]["type"] == "conversation.item.input_audio_transcription.delta"
    if words_per_second == 12:
        expected = "".join(f"w{word} " for word in range(1, 121))
        assert (
            events[-1]["type"]
            == "conversation.item.input_audio_transcription.completed"
        )
        assert events[-1]["transcript"] == expected
        assert events[-1]["usage"]["output_tokens"] == 120
        assert "".join(event.get("delta", "") for event in events) == expected
    else:
        assert (
            events[-1]["type"] == "conversation.item.input_audio_transcription.failed"
        )
        assert not any(
            event["type"] == "conversation.item.input_audio_transcription.completed"
            for event in events
        )


def test_qwen_transcription_failure_logs_request_id(monkeypatch, caplog):
    _realtime_serving(monkeypatch, _qwen_realtime_cls())
    engine = _QwenEngine()

    async def fail(**kwargs):
        raise RuntimeError("engine down")
        yield

    engine.generate = fail
    handler = RealtimeTranscriptionHandler.from_engine(
        engine_client=engine, model_name=MODEL, model_path=MODEL
    )

    async def request_stream():
        yield {"type": "session.update", "session": _session()}
        for event in _seconds_of_pcm(6):
            yield event
        yield {"type": "input_audio_buffer.commit"}

    async def drive():
        return [event async for event in handler.generate(request_stream(), _Context())]

    with caplog.at_level(logging.ERROR):
        events = asyncio.run(asyncio.wait_for(drive(), timeout=5))

    assert events[-1]["type"] == "conversation.item.input_audio_transcription.failed"
    assert any("ctx-test" in message for message in caplog.messages)


def test_qwen_transcription_bare_engine_error_fails_the_turn(monkeypatch):
    _realtime_serving(monkeypatch, _qwen_realtime_cls())
    engine = _QwenEngine()

    async def bare_error(*, prompt, sampling_params, request_id):
        del sampling_params, request_id
        yield SimpleNamespace(
            prompt_token_ids=prompt["prompt_token_ids"],
            outputs=[
                SimpleNamespace(token_ids=[1], finish_reason="error", stop_reason=None)
            ],
        )

    engine.generate = bare_error
    handler = RealtimeTranscriptionHandler.from_engine(
        engine_client=engine, model_name=MODEL, model_path=MODEL
    )

    async def request_stream():
        yield {"type": "session.update", "session": _session()}
        for event in _seconds_of_pcm(6):
            yield event
        yield {"type": "input_audio_buffer.commit"}

    async def drive():
        return [event async for event in handler.generate(request_stream(), _Context())]

    events = asyncio.run(asyncio.wait_for(drive(), timeout=5))

    types = [event["type"] for event in events]
    assert types[-1] == "conversation.item.input_audio_transcription.failed"
    assert "conversation.item.input_audio_transcription.completed" not in types


@pytest.mark.parametrize("operation", ["create_chat_completion", "render_chat_request"])
def test_text_serving_preserves_error_message(monkeypatch, caplog, operation):
    from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
    from vllm.entrypoints.serve.engine.protocol import ErrorInfo, ErrorResponse

    from dynamo.vllm.realtime.factories import build_realtime_text_factories

    monkeypatch.setattr(OpenAIServingChat, "__init__", lambda self, **kwargs: None)
    monkeypatch.setattr(
        "vllm.renderers.online_renderer.OnlineRenderer", lambda **kwargs: None
    )
    monkeypatch.setattr(
        "dynamo.vllm.realtime.factories._build_models", lambda **kwargs: None
    )
    message = "The model has no chat template configured"

    async def fail_request(self, request):
        return ErrorResponse(
            error=ErrorInfo(message=message, type="BadRequestError", code=400)
        )

    monkeypatch.setattr(OpenAIServingChat, operation, fail_request)

    async def generate(prompt, **kwargs):
        async for item in prompt:
            yield item

    engine = SimpleNamespace(
        model_config=None,
        renderer=None,
        generate=generate,
        vllm_config=SimpleNamespace(
            cache_config=SimpleNamespace(enable_prefix_caching=True, block_size=16)
        ),
    )
    create_chat_completion, prefill_text = build_realtime_text_factories(
        engine_client=engine,
        model_name=TEXT_MODEL,
        model_path=TEXT_MODEL,
        chat_template_path=None,
    )

    async def updates():
        yield "Hello there"

    if operation == "create_chat_completion":
        with pytest.raises(ValueError, match=message):
            asyncio.run(
                create_chat_completion(
                    [{"role": "user", "content": "Hi"}], 32, {}, None
                )
            )
    else:
        asyncio.run(prefill_text([], updates(), {}, TextPrefillCommit()))
        assert caplog.messages == [
            f"realtime text prefill disabled for this turn: {message}"
        ]


@pytest.mark.parametrize(
    ("requested", "defaults", "expected"),
    [
        (None, {}, True),
        (None, {"skip_special_tokens": False}, False),
        (True, {"skip_special_tokens": False}, True),
        (False, {}, False),
    ],
)
def test_text_prefill_resolves_skip_special_tokens_for_engine_core(
    monkeypatch, requested, defaults, expected
):
    def serving_init(self, **kwargs):
        self.default_sampling_params = defaults

    async def render_chat_request(self, request):
        return None, [{"prompt_token_ids": [1, 2, 3]}]

    monkeypatch.setattr(OpenAIServingChat, "__init__", serving_init)
    monkeypatch.setattr(OpenAIServingChat, "render_chat_request", render_chat_request)
    monkeypatch.setattr(
        "vllm.renderers.online_renderer.OnlineRenderer", lambda **kwargs: None
    )
    monkeypatch.setattr(
        "dynamo.vllm.realtime.factories._build_models", lambda **kwargs: None
    )

    async def generate(prompt, **kwargs):
        async for _ in prompt:
            pass
        yield

    async def abort(request_id):
        pass

    engine = SimpleNamespace(
        model_config=None, renderer=None, generate=generate, abort=abort
    )
    _, prefill_text = build_realtime_text_factories(
        engine_client=engine,
        model_name=TEXT_MODEL,
        model_path=TEXT_MODEL,
        chat_template_path=None,
    )

    async def updates():
        yield "Hello there"

    async def prefill():
        options = {} if requested is None else {"skip_special_tokens": requested}
        held = await prefill_text([], updates(), options, TextPrefillCommit())
        assert held is not None
        await held.close()
        return held.prefill_params

    params = asyncio.run(prefill())

    decoded = MsgpackDecoder(SamplingParams).decode(MsgpackEncoder().encode(params))
    assert params.skip_special_tokens is expected
    assert decoded.skip_special_tokens is expected
    assert decoded.spaces_between_special_tokens is params.spaces_between_special_tokens


def test_text_prefill_render_finishing_after_commit_joins_the_answer(monkeypatch):
    prefix, suffix = "The passcode ", "is ready now "
    render_started = asyncio.Event()
    release_render = asyncio.Event()
    chunk_seen = asyncio.Event()
    steps = []

    def serving_init(self, **kwargs):
        self.default_sampling_params = {}

    async def render_chat_request(self, request):
        text = request.messages[-1]["content"]
        if text != prefix.rstrip():
            render_started.set()
            # vLLM queues its next renderer pool job from a later loop pass.
            await asyncio.sleep(0)
            steps.append("pool job")
            await release_render.wait()
        return None, [{"prompt_token_ids": list(text.encode())}]

    monkeypatch.setattr(OpenAIServingChat, "__init__", serving_init)
    monkeypatch.setattr(OpenAIServingChat, "render_chat_request", render_chat_request)
    monkeypatch.setattr(
        "vllm.renderers.online_renderer.OnlineRenderer", lambda **kwargs: None
    )
    monkeypatch.setattr(
        "dynamo.vllm.realtime.factories._build_models", lambda **kwargs: None
    )

    chunks = []
    aborts = []

    async def generate(prompt, sampling_params, request_id, **kwargs):
        async for chunk in prompt:
            chunks.append(chunk)
            chunk_seen.set()
            answering = chunk.sampling_params is final
            yield SimpleNamespace(text="a", finished=answering)

    async def abort(request_id):
        aborts.append(request_id)

    engine = SimpleNamespace(
        model_config=None, renderer=None, generate=generate, abort=abort
    )
    _, prefill_text = build_realtime_text_factories(
        engine_client=engine,
        model_name=TEXT_MODEL,
        model_path=TEXT_MODEL,
        chat_template_path=None,
    )
    full = list(f"{prefix}{suffix}?".encode())
    prefix_ids = list(prefix.rstrip().encode())
    final = _sampling_params()

    async def run():
        prefill = _TextPrefill(messages=[], factory=prefill_text)
        prefill.append(prefix)
        await chunk_seen.wait()
        prefill.append(suffix)
        await render_started.wait()
        prefill.commit()
        steps.append("commit")
        # The handoff must not wait for the obsolete suffix render, and commit
        # must stop it before it queues more renderer work.
        held = await asyncio.wait_for(prefill.held(), timeout=1)
        assert steps == ["commit"]
        assert held is not None
        assert held.fed == prefix_ids
        token = _HELD_REQUEST.set(held)
        try:
            outputs = [
                output.text
                async for output in _HeldRequestEngine(engine).generate(
                    {"prompt_token_ids": full}, final, "chat-1"
                )
            ]
        finally:
            _HELD_REQUEST.reset(token)
        # Nothing may close the request the answer owns before the test does.
        assert not aborts
        await held.close()
        return outputs

    assert asyncio.run(asyncio.wait_for(run(), timeout=5)) == ["a"]
    assert [chunk.prompt["prompt_token_ids"] for chunk in chunks] == [
        prefix_ids,
        full[len(prefix_ids) :],
    ]
    assert chunks[-1].sampling_params is final


def test_text_prefill_commit_during_prefix_cleanup_stops_prefill(monkeypatch):
    prefix, suffix = "The passcode ", "is ready now "
    chunk_seen = asyncio.Event()
    abort_started = asyncio.Event()
    release_abort = asyncio.Event()

    def serving_init(self, **kwargs):
        self.default_sampling_params = {}

    async def render_chat_request(self, request):
        text = request.messages[-1]["content"]
        token_ids = list(text.encode()) if text == prefix.rstrip() else [0]
        return None, [{"prompt_token_ids": token_ids}]

    monkeypatch.setattr(OpenAIServingChat, "__init__", serving_init)
    monkeypatch.setattr(OpenAIServingChat, "render_chat_request", render_chat_request)
    monkeypatch.setattr(
        "vllm.renderers.online_renderer.OnlineRenderer", lambda **kwargs: None
    )
    monkeypatch.setattr(
        "dynamo.vllm.realtime.factories._build_models", lambda **kwargs: None
    )

    chunks = []

    async def generate(prompt, sampling_params, request_id, **kwargs):
        async for chunk in prompt:
            chunks.append(chunk)
            chunk_seen.set()
            yield SimpleNamespace(text="a", finished=False)

    async def abort(request_id):
        abort_started.set()
        await release_abort.wait()

    engine = SimpleNamespace(
        model_config=None, renderer=None, generate=generate, abort=abort
    )
    _, prefill_text = build_realtime_text_factories(
        engine_client=engine,
        model_name=TEXT_MODEL,
        model_path=TEXT_MODEL,
        chat_template_path=None,
    )

    async def run():
        prefill = _TextPrefill(messages=[], factory=prefill_text)
        prefill.append(prefix)
        await chunk_seen.wait()
        prefill.append(suffix)
        await abort_started.wait()
        prefill.commit()
        release_abort.set()
        held = await prefill.held()
        try:
            assert held is None
        finally:
            if held is not None:
                await held.close()

    asyncio.run(asyncio.wait_for(run(), timeout=5))
    assert [chunk.prompt["prompt_token_ids"] for chunk in chunks] == [
        list(prefix.rstrip().encode())
    ]


def test_text_factories_configure_tool_and_reasoning_parsers(monkeypatch):
    from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat

    from dynamo.vllm.realtime.factories import build_realtime_text_factories

    serving_kwargs = {}
    renderer_kwargs = {}

    def serving_init(self, **kwargs):
        serving_kwargs.update(kwargs)

    def renderer(**kwargs):
        renderer_kwargs.update(kwargs)

    monkeypatch.setattr(OpenAIServingChat, "__init__", serving_init)
    monkeypatch.setattr("vllm.renderers.online_renderer.OnlineRenderer", renderer)
    monkeypatch.setattr(
        "dynamo.vllm.realtime.factories._build_models", lambda **kwargs: None
    )

    build_realtime_text_factories(
        engine_client=SimpleNamespace(model_config=None, renderer=None),
        model_name=TEXT_MODEL,
        model_path=TEXT_MODEL,
        chat_template_path=None,
        tool_parser="hermes",
        reasoning_parser="qwen3",
        default_chat_template_kwargs={"enable_thinking": False},
    )

    expected = {
        "enable_auto_tools": True,
        "tool_parser": "hermes",
        "reasoning_parser": "qwen3",
        "default_chat_template_kwargs": {"enable_thinking": False},
    }
    for kwargs in (serving_kwargs, renderer_kwargs):
        assert {key: kwargs[key] for key in expected} == expected


@pytest.mark.parametrize(
    ("tool_parser", "reasoning_parser", "flag"),
    [
        ("nemotron3", "nemotron_v3", "--dyn-tool-call-parser 'nemotron3'"),
        ("hermes", "gpt_oss", "--dyn-reasoning-parser 'gpt_oss'"),
    ],
)
def test_vllm_parser_validation_rejects_unknown_names(
    tool_parser, reasoning_parser, flag
):
    from dynamo.vllm.realtime.factories import validate_vllm_parsers

    validate_vllm_parsers("hermes", "nemotron_v3")
    validate_vllm_parsers(None, None)
    with pytest.raises(ValueError, match=f"^{flag} is not a vLLM parser"):
        validate_vllm_parsers(tool_parser, reasoning_parser)


@pytest.mark.parametrize(
    "session_update, response, accepted",
    [
        ({"tools": [LOOKUP_TOOL]}, {}, False),
        ({"tools": [LOOKUP_TOOL], "tool_choice": "auto"}, {}, False),
        ({"tools": [LOOKUP_TOOL], "tool_choice": "required"}, {}, False),
        (
            {
                "tools": [LOOKUP_TOOL],
                "tool_choice": {"type": "function", "name": LOOKUP_TOOL["name"]},
            },
            {},
            False,
        ),
        ({"tools": [LOOKUP_TOOL], "tool_choice": "none"}, {}, True),
        ({}, {"tools": [LOOKUP_TOOL]}, False),
    ],
)
def test_tools_require_a_tool_parser(session_update, response, accepted):
    tool_options = []

    async def chat_completion(messages, max_output_tokens, options, prefill):
        tool_options.append(options)

        async def frames():
            yield 'data: {"choices":[{"delta":{"content":"Ok."},"finish_reason":"stop"}]}\n\n'

        return frames()

    result = asyncio.run(
        _drive(
            RealtimeTextHandler(
                model_name=TEXT_MODEL,
                chat_completion_factory=chat_completion,
                tool_parsing=False,
            ),
            [
                {"type": "session.update", "session": _text_session(**session_update)},
                _text_item("Weather in Pune?"),
                _text_response(**response),
            ],
        )
    )

    errors = [event["error"] for event in result if event["type"] == "error"]
    if accepted:
        assert not errors
        assert tool_options[0]["tool_choice"] == session_update["tool_choice"]
    else:
        assert all("tools" not in options for options in tool_options)
        assert errors[-1]["code"] == (
            "invalid_response" if response else "invalid_session"
        )
        assert "need a vLLM tool call parser" in errors[-1]["message"]


@pytest.mark.parametrize(
    "response, expected", [({}, False), ({"parallel_tool_calls": True}, True)]
)
def test_parallel_tool_calls_reach_chat_completion(response, expected):
    tool_options = []

    async def chat_completion(messages, max_output_tokens, options, prefill):
        tool_options.append(options)

        async def frames():
            yield 'data: {"choices":[{"delta":{"content":"Ok."},"finish_reason":"stop"}]}\n\n'

        return frames()

    asyncio.run(
        _drive(
            RealtimeTextHandler(
                model_name=TEXT_MODEL, chat_completion_factory=chat_completion
            ),
            [
                {
                    "type": "session.update",
                    "session": _text_session(
                        tools=[LOOKUP_TOOL], parallel_tool_calls=False
                    ),
                },
                _text_item("Weather in Pune?"),
                _text_response(**response),
            ],
        )
    )

    assert tool_options[0]["parallel_tool_calls"] is expected


def test_cancel_under_backpressure_finishes_only_announced_function_calls():
    async def scenario():
        turn = _TextTurn(
            messages=[],
            max_output_tokens=32,
            wire_max_output_tokens=32,
            add_to_conversation=True,
            items=[],
        )
        while not turn.events.full():
            turn.events.put_nowait({})
        call = {"index": 0, "id": "call_1", "function": {"name": "lookup"}}
        emit = asyncio.create_task(turn.emit_function_call(call))
        await asyncio.sleep(0)
        emit.cancel()
        await asyncio.gather(emit, return_exceptions=True)
        return turn.final_events(status="cancelled")

    events = asyncio.run(asyncio.wait_for(scenario(), timeout=1))

    assert [event["type"] for event in events] == [
        "response.output_text.done",
        "response.content_part.done",
        "response.output_item.done",
        "conversation.item.done",
        "response.done",
    ]
    assert [item["type"] for item in events[-1]["response"]["output"]] == ["message"]


def test_text_session_deletes_conversation_items():
    calls = []

    async def chat_completion(messages, max_output_tokens, tool_options, prefill):
        calls.append(messages)

        async def frames():
            yield 'data: {"choices":[{"delta":{"content":"Hi"},"finish_reason":"stop"}]}\n\n'
            yield "data: [DONE]\n\n"

        return frames()

    result = asyncio.run(
        _drive(
            RealtimeTextHandler(
                model_name=TEXT_MODEL,
                chat_completion_factory=chat_completion,
            ),
            [
                {"type": "session.update", "session": _text_session()},
                _text_item("First", item_id="user_1"),
                _text_item("Second", item_id="user_2"),
                {"type": "conversation.item.delete", "item_id": "user_1"},
                {"type": "conversation.item.delete", "item_id": "missing"},
                {"type": "conversation.item.delete", "item_id": 7},
                {"type": "response.create"},
            ],
        )
    )

    assert {"type": "conversation.item.deleted", "item_id": "user_1"}.items() <= next(
        event for event in result if event["type"] == "conversation.item.deleted"
    ).items()
    errors = [event for event in result if event["type"] == "error"]
    assert [error["error"]["code"] for error in errors] == [
        "item_not_found",
        "invalid_item",
    ]
    assert calls[0][1:] == [{"role": "user", "content": "Second"}]


def test_chat_completion_options_event_reaches_prefill_and_generation():
    prefill_options = []
    generation_options = []
    prefill_seen = asyncio.Event()

    async def prefill(messages, updates, tool_options, committed):
        prefill_options.append(tool_options)
        async for _ in updates:
            prefill_seen.set()

    async def chat_completion(messages, max_output_tokens, tool_options, prefill):
        generation_options.append(tool_options)

        async def frames():
            yield 'data: {"choices":[{"delta":{"content":"Hi"},"finish_reason":"stop"}]}\n\n'
            yield "data: [DONE]\n\n"

        return frames()

    options = {
        "temperature": 0.3,
        "top_p": 0.9,
        "seed": None,
        "chat_template_kwargs": {"enable_thinking": True},
        "thinking_token_budget": 256,
    }
    result = asyncio.run(
        _drive(
            RealtimeTextHandler(
                model_name=TEXT_MODEL,
                chat_completion_factory=chat_completion,
                text_prefill_factory=prefill,
            ),
            [
                {"type": "session.update", "session": _text_session()},
                {
                    "type": "session.chat_completion_options.update",
                    "chat_completion_options": options,
                },
                {"type": "input_text.append", "text": "Hello"},
                {"type": "input_text.commit"},
                {"type": "response.create"},
            ],
            before_commit=prefill_seen,
        )
    )

    expected = {key: value for key, value in options.items() if value is not None}
    updates = [event for event in result if event["type"] == "session.updated"]
    assert updates[-1]["session"]["chat_completion_options"] == options
    assert prefill_options == [expected]
    assert generation_options == [expected]
    done = next(event for event in result if event["type"] == "response.done")
    assert done["response"]["status"] == "completed"


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ([], "chat_completion_options must be an object"),
        ({"logprobs": True}, "chat_completion_options.logprobs is not supported"),
        (
            {"chat_template_kwargs": []},
            "chat_completion_options.chat_template_kwargs must be an object",
        ),
        ({"temperature": "hot"}, "temperature: Input should be a valid number"),
        ({"seed": 1.5}, "seed: Input should be a valid integer"),
        ({"temperature": -1}, "temperature must be non-negative"),
        ({"top_p": 0}, "top_p must be in (0, 1]"),
        (
            {"thinking_token_budget": 256},
            "thinking_token_budget is set but reasoning_config is not configured",
        ),
    ],
)
def test_chat_completion_options_event_rejects_invalid_options(options, message):
    from dynamo.vllm.realtime.factories import validate_chat_options

    async def chat_completion(messages, max_output_tokens, tool_options, prefill):
        raise AssertionError("invalid session must not generate")

    result = asyncio.run(
        _drive(
            RealtimeTextHandler(
                model_name=TEXT_MODEL,
                chat_completion_factory=chat_completion,
                chat_options_validator=validate_chat_options,
            ),
            [
                {"type": "session.update", "session": _text_session()},
                {
                    "type": "session.chat_completion_options.update",
                    "chat_completion_options": options,
                },
            ],
        )
    )

    errors = [event["error"]["message"] for event in result if event["type"] == "error"]
    assert len(errors) == 1 and errors[0].startswith(message)
    assert [event["type"] for event in result].count("session.updated") == 1


def test_chat_options_accept_thinking_budget_with_reasoning_config():
    from dynamo.vllm.realtime.factories import validate_chat_options

    validate_chat_options(
        {"thinking_token_budget": 256},
        reasoning_config=SimpleNamespace(enabled=True),
    )


@pytest.mark.parametrize(
    ("tool_parser", "model_type", "expected"),
    [(None, "qwen2", False), ("hermes", "qwen2", True), (None, "gpt_oss", True)],
)
def test_has_tool_parsing_matches_vllm(tool_parser, model_type, expected):
    from dynamo.vllm.realtime.factories import has_tool_parsing

    engine = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type=model_type)),
        renderer=SimpleNamespace(tokenizer=None),
    )
    assert has_tool_parsing(engine, tool_parser) is expected


@pytest.mark.parametrize(
    (
        "session_effort",
        "response_effort",
        "client_kwargs",
        "prefill_thinking",
        "answer_thinking",
    ),
    [
        ("minimal", None, {}, False, False),
        ("low", None, {}, True, True),
        ("minimal", "high", {}, False, True),
        ("minimal", None, {"enable_thinking": True}, True, True),
    ],
)
def test_text_reasoning_effort_switches_chat_template_thinking(
    session_effort, response_effort, client_kwargs, prefill_thinking, answer_thinking
):
    prefill_options = []
    generation_options = []
    prefill_seen = asyncio.Event()

    async def prefill(messages, updates, tool_options, committed):
        prefill_options.append(tool_options)
        async for _ in updates:
            prefill_seen.set()

    async def chat_completion(messages, max_output_tokens, tool_options, prefill):
        generation_options.append(tool_options)

        async def frames():
            yield 'data: {"choices":[{"delta":{"content":"Hi"},"finish_reason":"stop"}]}\n\n'
            yield "data: [DONE]\n\n"

        return frames()

    response = {"reasoning": {"effort": response_effort}} if response_effort else {}
    session = {
        **_text_session(),
        "reasoning": {"effort": session_effort},
        "chat_completion_options": {
            "chat_template_kwargs": {"custom": 1, **client_kwargs}
        },
    }
    asyncio.run(
        _drive(
            RealtimeTextHandler(
                model_name=TEXT_MODEL,
                chat_completion_factory=chat_completion,
                text_prefill_factory=prefill,
            ),
            [
                {"type": "session.update", "session": session},
                {"type": "input_text.append", "text": "Hello"},
                {"type": "input_text.commit"},
                {"type": "response.create", "response": response},
            ],
            before_commit=prefill_seen,
        )
    )

    assert prefill_options == [
        {
            "reasoning_effort": session_effort,
            "chat_template_kwargs": {"custom": 1, "enable_thinking": prefill_thinking},
        }
    ]
    assert generation_options == [
        {
            "reasoning_effort": response_effort or session_effort,
            "chat_template_kwargs": {"custom": 1, "enable_thinking": answer_thinking},
        }
    ]


@pytest.mark.parametrize(
    ("reasoning", "message"),
    [
        ("high", "reasoning must be an object"),
        ({"effort": "none"}, "reasoning.effort must be one of minimal, low"),
    ],
)
def test_text_session_rejects_invalid_reasoning(reasoning, message):
    async def chat_completion(messages, max_output_tokens, tool_options, prefill):
        raise AssertionError("invalid session must not generate")

    result = asyncio.run(
        _drive(
            RealtimeTextHandler(
                model_name=TEXT_MODEL, chat_completion_factory=chat_completion
            ),
            [
                {
                    "type": "session.update",
                    "session": {**_text_session(), "reasoning": reasoning},
                },
            ],
        )
    )

    errors = [event["error"]["message"] for event in result if event["type"] == "error"]
    assert len(errors) == 1 and errors[0].startswith(message)
