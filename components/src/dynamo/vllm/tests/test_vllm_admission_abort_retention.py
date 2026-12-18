# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An abort must not be lost when it arrives before vLLM registers the request.

vLLM registers a request ID only at the end of admission, after input
processing, and ignores any abort before that. When a caller disconnects, an
admin calls abort_request, or the worker shuts down during that window, the
handler must repeat the abort at the first output instead of letting the
request run on.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from vllm.outputs import CompletionOutput, RequestOutput

from dynamo.llm.exceptions import EngineShutdown
from dynamo.vllm.constants import DisaggregationMode
from dynamo.vllm.handlers import DecodeWorkerHandler
from dynamo.vllm.multimodal_utils.request_processor import PreparedMultimodalInput

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.gpu_0,
    pytest.mark.fault_tolerance,
    pytest.mark.asyncio,
    pytest.mark.timeout(10),
]

_REQUEST_ID = "pre-reg-abort"
_REQUEST_CASES = (
    pytest.param(DisaggregationMode.DECODE, "router-kv", id="decode-router-kv"),
    pytest.param(DisaggregationMode.DECODE, "empty-handoff", id="decode-empty-handoff"),
    pytest.param(DisaggregationMode.AGGREGATED, "plain", id="aggregated-plain"),
)
_REQUEST_MODES = pytest.mark.parametrize(
    ("decode", "request_body"), _REQUEST_CASES, indirect=["decode", "request_body"]
)
_LIFETIME_MODES = pytest.mark.parametrize(
    ("decode", "request_body"),
    (*_REQUEST_CASES, pytest.param("text", "text", id="text")),
    indirect=["decode", "request_body"],
)


@pytest.fixture
def request_body(request):
    if request.param == "text":
        return {"prompt": "test", "max_tokens": 2}
    body = {"token_ids": [1, 2], "stop_conditions": {"max_tokens": 2}}
    if request.param in ("router-kv", "empty-handoff"):
        kv_params = {}
        if request.param == "router-kv":
            kv_params = {
                "do_remote_prefill": True,
                "do_remote_decode": False,
                "remote_engine_id": "prefill-worker",
                "remote_request_id": "prefill-request",
                "remote_block_ids": [[1, 2]],
                "remote_host": "127.0.0.1",
                "remote_port": 12345,
            }
        body["prefill_result"] = {
            "disaggregated_params": {"kv_transfer_params": kv_params}
        }
    return body


class _Engine:
    """Minimal AsyncLLM stand-in for the pre-registration abort window.

    AsyncLLM.generate registers the request ID only after input processing,
    and AsyncLLM.abort is a no-op for unregistered IDs while ending the stream
    of registered ones.
    """

    def __init__(self) -> None:
        self.events: list[str] = []
        self.admission_started = asyncio.Event()
        self.admit = asyncio.Event()
        self.registered = asyncio.Event()
        self.abort_called = asyncio.Event()
        self.silent_until_abort = False
        self.admission_error: Exception | None = None
        self.empty_stream = False
        self._aborted: dict[str, asyncio.Event] = {}
        self.vllm_config = SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=8),
            model_config=SimpleNamespace(max_model_len=4096),
        )

    async def abort(self, request_id: str) -> None:
        aborted = self._aborted.pop(request_id, asyncio.Event())
        self.events.append("abort" if self.registered.is_set() else "abort-ignored")
        aborted.set()
        self.abort_called.set()

    async def generate_tokens(self, prompt, sampling_params, request_id, **kwargs):
        self.admission_started.set()
        await self.admit.wait()
        if self.admission_error is not None:
            raise self.admission_error
        if self.empty_stream:
            return
        aborted = self._aborted.setdefault(request_id, asyncio.Event())
        self.events.append("registered")
        self.registered.set()
        if self.silent_until_abort:
            await aborted.wait()
        else:
            yield {"token_ids": [3], "index": 0}
        if aborted.is_set():
            self.events.append("stopped")
            return
        self.events.append("ran-on")
        yield {"token_ids": [4], "index": 0, "finish_reason": "length"}

    async def generate(self, prompt, sampling_params, request_id, **kwargs):
        tokens = []
        async for chunk in self.generate_tokens(
            prompt, sampling_params, request_id, **kwargs
        ):
            tokens.extend(chunk["token_ids"])
            yield RequestOutput(
                request_id=request_id,
                prompt=None,
                prompt_token_ids=[1, 2],
                prompt_logprobs=None,
                outputs=[
                    CompletionOutput(
                        index=0,
                        text="x" * len(tokens),
                        token_ids=list(tokens),
                        cumulative_logprob=None,
                        logprobs=None,
                        finish_reason=chunk.get("finish_reason"),
                    )
                ],
                finished=bool(chunk.get("finish_reason")),
            )


@pytest.fixture
def decode(request):
    engine = _Engine()
    stopped = asyncio.Event()
    context = MagicMock()
    context.id.return_value = _REQUEST_ID
    context.is_stopped.side_effect = stopped.is_set
    context.is_killed.return_value = False
    context.async_killed_or_stopped.side_effect = lambda: asyncio.create_task(
        stopped.wait()
    )
    context.trace_headers.return_value = None

    handler = DecodeWorkerHandler.__new__(DecodeWorkerHandler)
    handler.config = SimpleNamespace(
        disaggregation_mode=(
            DisaggregationMode.AGGREGATED if request.param == "text" else request.param
        ),
        enable_rl=False,
        max_output_tokens=None,
    )
    handler.use_vllm_tokenizer = request.param == "text"
    handler.input_param_manager = SimpleNamespace(
        get_input_param=lambda request, **kwargs: [1, 2]
    )
    handler._served_model_name = "test-model"
    handler._first_token_source = None
    handler._custom_encoder = None
    handler.shutdown_event = asyncio.Event()
    handler.model_max_len = 4096
    handler.max_output_tokens = None
    handler.default_sampling_params = {}
    handler.engine_args = SimpleNamespace()
    handler.artifact_router_profile = None
    handler._admin_aborts_before_first_output = {}
    handler._resolve_lora_request = lambda _: None
    handler._validate_structural_tag_backend = lambda _: None
    handler._build_prompt_from_request = lambda *args, **kwargs: {
        "prompt_token_ids": [1, 2]
    }
    handler._to_local_dp_rank = lambda _: None
    handler.engine_client = engine
    handler.generate_tokens = engine.generate_tokens

    async def prepare(request, *args):
        return PreparedMultimodalInput(
            request=request, multi_modal_data=None, mm_processor_kwargs=None
        )

    handler._multimodal_request_processor = SimpleNamespace(
        prepare_input=prepare,
        validate_multimodal_request=lambda request: None,
        enable_multimodal=False,
    )
    return SimpleNamespace(
        handler=handler, engine=engine, context=context, stopped=stopped
    )


async def _caller_disconnects(d) -> None:
    d.stopped.set()


async def _admin_aborts(d) -> None:
    reply = await d.handler.abort_request({"request_id": _REQUEST_ID})
    assert reply == {"status": "ok", "request_id": _REQUEST_ID}


async def _worker_shuts_down(d) -> None:
    d.handler.shutdown_event.set()


async def _consume(d, request_body) -> list[dict]:
    return [chunk async for chunk in d.handler.generate(request_body, d.context)]


_ABORT_BY_CALLER_OR_ADMIN = pytest.mark.parametrize(
    "abort", [_caller_disconnects, _admin_aborts], ids=["disconnect", "admin-abort"]
)


@_REQUEST_MODES
@_ABORT_BY_CALLER_OR_ADMIN
async def test_abort_before_registration_is_repeated_at_first_output(
    decode, request_body, abort
):
    d = decode
    task = asyncio.create_task(_consume(d, request_body))
    await d.engine.admission_started.wait()

    await abort(d)
    await d.engine.abort_called.wait()
    d.engine.admit.set()

    assert [chunk["token_ids"] for chunk in await task] == [[3]]
    assert d.engine.events == ["abort-ignored", "registered", "abort", "stopped"]
    assert d.handler._admin_aborts_before_first_output == {}


@_REQUEST_MODES
async def test_shutdown_before_registration_is_repeated_at_first_output(
    decode, request_body
):
    d = decode
    task = asyncio.create_task(_consume(d, request_body))
    await d.engine.admission_started.wait()

    await _worker_shuts_down(d)
    await d.engine.abort_called.wait()
    d.engine.admit.set()

    with pytest.raises(EngineShutdown):
        await task
    assert d.engine.events == ["abort-ignored", "registered", "abort", "stopped"]
    assert d.handler._admin_aborts_before_first_output == {}


@_REQUEST_MODES
@_ABORT_BY_CALLER_OR_ADMIN
async def test_abort_of_registered_request_does_not_wait_for_output(
    decode, request_body, abort
):
    d = decode
    d.engine.silent_until_abort = True
    d.engine.admit.set()
    task = asyncio.create_task(_consume(d, request_body))
    await d.engine.registered.wait()

    await abort(d)

    assert await task == []
    assert d.engine.events == ["registered", "abort", "stopped"]
    assert d.handler._admin_aborts_before_first_output == {}


@_REQUEST_MODES
async def test_admin_abort_after_first_output_is_sent_once(decode, request_body):
    d = decode
    d.engine.admit.set()
    stream = d.handler.generate(request_body, d.context)
    try:
        assert (await anext(stream))["token_ids"] == [3]

        await _admin_aborts(d)

        assert await anext(stream, None) is None
        assert d.engine.events == ["registered", "abort", "stopped"]
    finally:
        await stream.aclose()


@_REQUEST_MODES
async def test_request_without_abort_runs_to_the_end(decode, request_body):
    d = decode
    d.engine.admit.set()

    chunks = await _consume(d, request_body)

    assert [chunk["token_ids"] for chunk in chunks] == [[3], [4]]
    assert d.engine.events == ["registered", "ran-on"]
    assert d.handler._admin_aborts_before_first_output == {}


@_LIFETIME_MODES
async def test_no_abort_record_is_left_after_admission_fails(decode, request_body):
    d = decode
    d.engine.admission_error = RuntimeError("admission failed")
    d.engine.admit.set()

    with pytest.raises(RuntimeError, match="admission failed"):
        await _consume(d, request_body)

    assert d.handler._admin_aborts_before_first_output == {}


@_LIFETIME_MODES
async def test_no_abort_record_is_left_after_request_task_is_cancelled(
    decode, request_body
):
    d = decode
    task = asyncio.create_task(_consume(d, request_body))
    await d.engine.admission_started.wait()

    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task
    assert d.handler._admin_aborts_before_first_output == {}


@_LIFETIME_MODES
async def test_no_abort_record_is_left_after_stream_is_closed_early(
    decode, request_body
):
    d = decode
    d.engine.admit.set()
    stream = d.handler.generate(request_body, d.context)
    await anext(stream)

    await stream.aclose()

    assert d.handler._admin_aborts_before_first_output == {}


@_REQUEST_MODES
async def test_admin_abort_during_prompt_preparation_is_retained(decode, request_body):
    d = decode
    preparing = asyncio.Event()
    prepared = asyncio.Event()
    original_prepare = d.handler._multimodal_request_processor.prepare_input

    async def prepare(request, *args):
        preparing.set()
        await prepared.wait()
        return await original_prepare(request, *args)

    d.handler._multimodal_request_processor.prepare_input = prepare
    d.engine.admit.set()
    task = asyncio.create_task(_consume(d, request_body))
    await preparing.wait()
    await _admin_aborts(d)
    prepared.set()

    await task

    assert "ran-on" not in d.engine.events, d.engine.events
    assert d.handler._admin_aborts_before_first_output == {}


@pytest.mark.parametrize("decode", [DisaggregationMode.AGGREGATED], indirect=True)
@pytest.mark.parametrize(
    "abort",
    [_caller_disconnects, _admin_aborts, _worker_shuts_down],
    ids=["disconnect", "admin-abort", "shutdown"],
)
async def test_text_mode_abort_before_registration_is_retained(decode, abort):
    d = decode
    d.handler.use_vllm_tokenizer = True
    task = asyncio.create_task(_consume(d, {"prompt": "test", "max_tokens": 2}))
    await d.engine.admission_started.wait()
    await abort(d)
    await d.engine.abort_called.wait()
    d.engine.admit.set()

    if abort is _worker_shuts_down:
        with pytest.raises(EngineShutdown):
            await task
    else:
        await task

    assert "ran-on" not in d.engine.events, d.engine.events
    assert d.handler._admin_aborts_before_first_output == {}


@pytest.mark.parametrize("decode", [DisaggregationMode.AGGREGATED], indirect=True)
async def test_text_mode_without_abort_runs_to_completion(decode):
    d = decode
    d.handler.use_vllm_tokenizer = True
    d.engine.admit.set()

    chunks = await _consume(d, {"prompt": "test", "max_tokens": 2})

    assert [chunk["choices"][0]["delta"]["content"] for chunk in chunks] == ["x", "x"]
    assert chunks[-1]["choices"][0]["finish_reason"] == "length"
    assert d.engine.events == ["registered", "ran-on"]


@_REQUEST_MODES
async def test_no_abort_record_is_left_after_prompt_preparation_fails(
    decode, request_body
):
    async def prepare(request, *args):
        raise RuntimeError("prompt preparation failed")

    decode.handler._multimodal_request_processor.prepare_input = prepare

    with pytest.raises(RuntimeError, match="prompt preparation failed"):
        await _consume(decode, request_body)

    assert decode.handler._admin_aborts_before_first_output == {}
    assert decode.engine.events == []


@_REQUEST_MODES
async def test_no_abort_record_is_left_after_prompt_preparation_is_cancelled(
    decode, request_body
):
    preparing = asyncio.Event()
    prepared = asyncio.Event()

    async def prepare(request, *args):
        preparing.set()
        await prepared.wait()

    decode.handler._multimodal_request_processor.prepare_input = prepare
    task = asyncio.create_task(_consume(decode, request_body))
    await preparing.wait()

    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task
    assert decode.handler._admin_aborts_before_first_output == {}
    assert decode.engine.events == []


@_LIFETIME_MODES
async def test_no_abort_record_is_left_after_empty_engine_stream(decode, request_body):
    decode.engine.empty_stream = True
    decode.engine.admit.set()

    assert await _consume(decode, request_body) == []
    assert decode.handler._admin_aborts_before_first_output == {}
