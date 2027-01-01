# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import base64
import json
import logging
from contextlib import aclosing, asynccontextmanager
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, create_autospec

import pytest
from pydantic import ValidationError
from sglang.srt.managers.io_struct import GenerateReqInput

from dynamo.common.constants import DisaggregationMode
from dynamo.common.http.url_validator import UrlValidationError
from dynamo.common.metadata_upload import MetadataUploader
from dynamo.llm import HttpError
from dynamo.llm.exceptions import EngineShutdown, InvalidArgument
from dynamo.sglang.engine_generate import (
    build_native_generate_request,
    native_generate_stream,
)
from dynamo.sglang.protocol import (
    PreprocessedRequest,
    SamplingOptions,
    SglangMultimodalRequest,
    StopConditions,
)
from dynamo.sglang.request_handlers.llm.decode_handler import (
    DecodeWorkerHandler,
    _extract_sglang_stop_reason,
    _kv_cache_hit_engine_data,
    _model_default_sampling_params,
    _native_payload_is_batched,
    _nvext_extra_field_requested,
    _openai_stop_sampling_params,
    _ordered_cancellation_request_id,
    _public_native_response_id,
    _user_stop_token_ids,
)
from dynamo.sglang.request_handlers.llm.mm_disagg_utils import (
    engine_consumes_media,
    raise_if_unextracted_multimodal,
    reject_unconsumed_media,
)
from dynamo.sglang.request_handlers.llm.prefill_handler import PrefillWorkerHandler
from dynamo.sglang.request_handlers.multimodal.worker_handler import SglangUtils
from dynamo.sglang.request_utils import request_cache_salt

pytestmark = [
    pytest.mark.unit,
    pytest.mark.sglang,
    pytest.mark.core,
    pytest.mark.gpu_0,
    pytest.mark.profiled_vram_gib(0),
    pytest.mark.pre_merge,
]


def _read_zstd_payload(path):
    import zstandard as zstd

    raw = zstd.ZstdDecompressor().decompress(path.read_bytes())
    import msgspec

    return msgspec.msgpack.decode(raw)


@pytest.mark.asyncio
@pytest.mark.multimodal
async def test_prefill_rejects_cache_uuid_before_building_media_kwargs(
    monkeypatch: pytest.MonkeyPatch,
):
    build_media_kwargs_called = False

    def record_build_media_kwargs(_request):
        nonlocal build_media_kwargs_called
        build_media_kwargs_called = True
        return {}

    monkeypatch.setattr(
        "dynamo.sglang.request_handlers.llm.prefill_handler.build_disagg_mm_kwargs",
        record_build_media_kwargs,
    )

    handler = PrefillWorkerHandler.__new__(PrefillWorkerHandler)
    handler.engine = SimpleNamespace()
    handler.config = SimpleNamespace(
        server_args=SimpleNamespace(), dynamo_args=SimpleNamespace(enable_rl=False)
    )
    handler._default_sampling_params = {}
    handler.bootstrap_host = "127.0.0.1"
    handler.bootstrap_port = 1234
    handler._generate_bootstrap_room = lambda: "room"
    handler._get_input_param = lambda request: {}
    handler.use_sglang_tokenizer = False
    context = SimpleNamespace(
        id=lambda: "request-id",
        trace_id="trace-id",
    )
    request = {
        "token_ids": [1, 2, 3],
        "multi_modal_data": {"image_url": [{"UuidOnly": "cached-image"}]},
        "multi_modal_uuids": {"image_url": ["cached-image"]},
    }

    with pytest.raises(ValueError, match="supported only by the vLLM backend"):
        async for _ in handler.generate(request, context):
            pass

    assert not build_media_kwargs_called


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "options, wrapped, expected",
    [
        pytest.param({}, False, {}, id="default"),
        pytest.param(
            {"logprobs": 0},
            False,
            {"return_logprob": True, "top_logprobs_num": 0},
            id="chosen-token",
        ),
        pytest.param(
            {"prompt_logprobs": 0},
            False,
            {},
            id="prompt-only-excluded",
        ),
        pytest.param(
            {"logprobs": 3},
            False,
            {"return_logprob": True, "top_logprobs_num": 3},
            id="top-allowed-by-default",
        ),
        pytest.param(
            {"logprobs": 0, "prompt_logprobs": 5},
            True,
            {"return_logprob": True, "top_logprobs_num": 0},
            id="wrapped-mixed-excludes-prompt",
        ),
    ],
)
async def test_prefill_forwards_first_token_logprob_options(wrapped, options, expected):
    calls = []

    async def async_generate(**kwargs):
        calls.append(kwargs)

        async def results():
            yield {"meta_info": {"id": "prefill-request"}}

        return results()

    handler = PrefillWorkerHandler.__new__(PrefillWorkerHandler)
    handler.engine = SimpleNamespace(async_generate=async_generate)
    handler.config = SimpleNamespace(
        server_args=SimpleNamespace(), dynamo_args=SimpleNamespace(enable_rl=False)
    )
    handler._default_sampling_params = {}
    handler.bootstrap_host = "prefill.invalid"
    handler.bootstrap_port = None
    handler.enable_trace = False
    handler._generate_bootstrap_room = lambda: 1
    handler._get_input_param = lambda request: {"input_ids": request["token_ids"]}
    handler.use_sglang_tokenizer = False
    handler._resolve_lora = lambda request: None
    handler._priority_kwargs = lambda priority: {}
    request = {"token_ids": [1, 2, 3], "output_options": options}
    if wrapped:
        request = {"request": request, "sampling_params": {"max_new_tokens": 4}}

    context = SimpleNamespace(id=lambda: "request-id", trace_id="trace-id")
    async with aclosing(handler.generate(request, context)) as stream:
        await anext(stream)

    assert len(calls) == 1
    assert calls[0]["sampling_params"]["max_new_tokens"] == 1
    assert {
        key: value for key, value in calls[0].items() if "logprob" in key
    } == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("wrapped", [False, True])
async def test_prefill_rejects_incompatible_structural_tag_before_generation(wrapped):
    handler = PrefillWorkerHandler.__new__(PrefillWorkerHandler)
    handler.engine = SimpleNamespace(async_generate=AsyncMock())
    handler.config = SimpleNamespace(
        server_args=SimpleNamespace(grammar_backend="llguidance"),
        dynamo_args=SimpleNamespace(enable_rl=False),
    )
    handler._default_sampling_params = {}
    tag = {
        "type": "structural_tag",
        "format": {"type": "json_schema", "json_schema": {"type": "object"}},
    }
    request = {"token_ids": [1]}
    if wrapped:
        request = {
            "request": request,
            "sampling_params": {"structural_tag": json.dumps(tag)},
        }
    else:
        request["sampling_options"] = {"guided_decoding": {"structural_tag": tag}}

    context = SimpleNamespace(id=lambda: "request-id")
    async with aclosing(handler.generate(request, context)) as stream:
        with pytest.raises(InvalidArgument, match="'llguidance'.*structural tag"):
            await anext(stream)
    handler.engine.async_generate.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("enable_rl", "nvext", "expected_top_k"),
    [(False, {}, 20), (True, {"token_data": [1, 2]}, None)],
)
async def test_prefill_applies_model_default_sampling_params(
    enable_rl, nvext, expected_top_k
):
    calls = []

    async def async_generate(**kwargs):
        calls.append(kwargs)

        async def results():
            yield {"meta_info": {"id": "prefill-request"}}

        return results()

    handler = PrefillWorkerHandler.__new__(PrefillWorkerHandler)
    handler.engine = SimpleNamespace(async_generate=async_generate)
    handler.config = SimpleNamespace(
        server_args=SimpleNamespace(),
        dynamo_args=SimpleNamespace(enable_rl=enable_rl),
    )
    handler._default_sampling_params = _model_default_sampling_params(
        _engine_with_sampling_defaults({"top_k": 20, "top_p": 0.95})
    )
    handler.bootstrap_host = "prefill.invalid"
    handler.bootstrap_port = None
    handler.enable_trace = False
    handler._generate_bootstrap_room = lambda: 1
    handler._get_input_param = lambda request: {"input_ids": request["token_ids"]}
    handler.use_sglang_tokenizer = False
    handler._resolve_lora = lambda request: None
    handler._priority_kwargs = lambda priority: {}
    request = {
        "token_ids": [1, 2, 3],
        "sampling_options": {"top_p": 0.5},
        "nvext": nvext,
    }

    context = SimpleNamespace(id=lambda: "request-id", trace_id="trace-id")
    async with aclosing(handler.generate(request, context)) as stream:
        await anext(stream)

    assert calls[0]["sampling_params"].get("top_k") == expected_top_k
    assert calls[0]["sampling_params"]["top_p"] == 0.5


@pytest.mark.parametrize(
    ("finish_reason", "expected"),
    [
        ({"type": "stop", "matched": "END"}, "END"),
        ({"type": "stop", "matched": 128001}, 128001),
        ({"type": "stop", "matched": [128001, 128009]}, [128001, 128009]),
        ({"type": "stop", "matched": True}, None),
        ({"type": "stop", "matched": ["END"]}, None),
        ({"type": "length"}, None),
        (None, None),
    ],
)
def test_extract_sglang_stop_reason(finish_reason, expected):
    assert _extract_sglang_stop_reason(finish_reason) == expected


def test_extract_sglang_stop_reason_filters_hidden_token_ids():
    finish_reason = {"type": "stop", "matched": 128001}

    assert _extract_sglang_stop_reason(finish_reason, {576}) is None
    assert _extract_sglang_stop_reason(finish_reason, {128001}) == 128001


def test_extract_sglang_stop_reason_filters_hidden_token_id_arrays():
    finish_reason = {"type": "stop", "matched": [128001, 128009]}

    assert _extract_sglang_stop_reason(finish_reason, {128001}) is None
    assert _extract_sglang_stop_reason(finish_reason, {128001, 128009}) == [
        128001,
        128009,
    ]


def test_user_stop_token_ids_ignores_hidden_ids():
    assert _user_stop_token_ids(
        {
            "stop_conditions": {
                "stop_token_ids": [576],
                "stop_token_ids_hidden": [128001],
            }
        }
    ) == {576}


def test_user_stop_token_ids_handles_null_fields():
    assert _user_stop_token_ids({"stop_conditions": {"stop_token_ids": None}}) == set()
    assert _user_stop_token_ids({"stop_token_ids": None}) == set()


def test_user_stop_token_ids_accepts_stop_token_id_array():
    assert _user_stop_token_ids({"stop": [32, 34]}) == {32, 34}


def test_user_stop_token_ids_treats_token_id_display_as_string_stop():
    assert _user_stop_token_ids({"stop": ["token_id:576"]}) == set()


def test_openai_stop_sampling_params_preserves_string_stops():
    assert _openai_stop_sampling_params({"stop": "END"}) == {"stop": "END"}
    assert _openai_stop_sampling_params({"stop": ["END"]}) == {"stop": ["END"]}
    assert _openai_stop_sampling_params({"stop": ["token_id:576"]}) == {
        "stop": ["token_id:576"]
    }


def test_openai_stop_sampling_params_maps_token_id_stop_array():
    assert _openai_stop_sampling_params({"stop": [32, 34]}) == {
        "stop_token_ids": [32, 34]
    }
    assert _openai_stop_sampling_params({"stop_token_ids": [32, 34]}) == {
        "stop_token_ids": [32, 34]
    }


def _new_decode_handler(
    *,
    use_sglang_tokenizer: bool = False,
    skip_tokenizer_init: bool = False,
    enable_rl: bool = False,
    enable_strict_thinking: bool = True,
    reasoning_parser: str | None = "qwen3",
    grammar_backend: str = "xgrammar",
    serving_mode: DisaggregationMode = DisaggregationMode.AGGREGATED,
):
    handler = DecodeWorkerHandler.__new__(DecodeWorkerHandler)
    handler.serving_mode = serving_mode
    handler.shutdown_event = None
    handler.use_sglang_tokenizer = use_sglang_tokenizer
    handler.config = SimpleNamespace(
        server_args=SimpleNamespace(
            served_model_name="test-model",
            skip_tokenizer_init=skip_tokenizer_init,
            enable_strict_thinking=enable_strict_thinking,
            reasoning_parser=reasoning_parser,
            grammar_backend=grammar_backend,
        ),
        dynamo_args=SimpleNamespace(enable_rl=enable_rl),
    )
    handler._first_token_source = None
    handler._default_sampling_params = {}

    @asynccontextmanager
    async def no_cancellation_monitor(*args, **kwargs):
        async def wait_forever():
            await asyncio.Future()

        task = asyncio.create_task(wait_forever())
        try:
            yield task
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    handler._cancellation_monitor = no_cancellation_monitor
    return handler


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "processor_name", ["_process_token_stream", "_process_text_stream"]
)
@pytest.mark.parametrize(
    "finish_reason",
    [
        pytest.param({"type": "abort"}, id="cancellation"),
        pytest.param(
            {
                "type": "abort",
                "message": "Failed to compile json grammar",
                "status_code": 400,
                "err_type": "BadRequestError",
            },
            id="validation-error",
        ),
    ],
)
async def test_shutdown_abort_chunk_raises_engine_shutdown(
    processor_name, finish_reason
):
    """Shutdown remains retryable even when its abort carries validation details."""
    handler = _new_decode_handler()
    handler.shutdown_event = asyncio.Event()
    handler.shutdown_event.set()
    context = SimpleNamespace(id=lambda: "request-id", is_stopped=lambda: False)

    async def stream():
        """Yield the terminal abort from the shutting-down backend."""
        yield {
            "text": "",
            "output_ids": [],
            "meta_info": {
                "id": "sglang-request-id",
                "finish_reason": finish_reason,
            },
        }

    with pytest.raises(EngineShutdown, match="shut down during token generation"):
        async for _ in getattr(handler, processor_name)(stream(), context):
            pass


@pytest.fixture
def abort_context():
    """Track first-token notification without cancelling the test request."""
    return SimpleNamespace(
        id=lambda: "request-id",
        is_stopped=lambda: False,
        notify_first_token=Mock(),
    )


def _abort_chunk(finish_reason):
    """Model the placeholder token and text SGLang can emit after grammar failure."""
    return {
        "output_ids": [101],
        "text": "_color",
        "meta_info": {
            "id": "sglang-request-id",
            "finish_reason": finish_reason,
            "prompt_tokens": 1,
            "completion_tokens": 1,
        },
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "processor_name", ["_process_token_stream", "_process_text_stream"]
)
@pytest.mark.parametrize(
    ("status_code", "message", "err_type", "public_message"),
    [
        pytest.param(
            400,
            "Failed to compile json grammar: [04:33:48] "
            '/project/cpp/json_schema_converter.cc:2999: Unsupported type "invalid_type"\n',
            "BadRequestError",
            "Invalid structured-output constraint",
            id="invalid-schema-type",
        ),
        pytest.param(
            400,
            "Failed to compile json grammar: [03:53:16] "
            "/project/cpp/json_schema_converter.cc:4181: Cannot find field $defs in #/$defs/missing\n",
            "BadRequestError",
            "Invalid structured-output constraint",
            id="missing-ref",
        ),
        pytest.param(
            400,
            "Failed to compile json grammar: [04:33:48] "
            '/opt/source tree/cpp/json_schema_converter.cc:2999: Unsupported type "invalid_type"\n',
            "BadRequestError",
            "Invalid structured-output constraint",
            id="posix-path-with-spaces",
        ),
        pytest.param(
            400,
            "Failed to compile json grammar: [04:33:48] "
            r'C:\source tree\cpp\json_schema_converter.cc:2999: Unsupported type "invalid_type"'
            "\n",
            "BadRequestError",
            "Invalid structured-output constraint",
            id="windows-path-with-spaces",
        ),
        pytest.param(
            400,
            "x" * 8192 + "[04:33:48] /project/compiler.cc:2999: Unsupported type",
            "BadRequestError",
            "Invalid structured-output constraint",
            id="compiler-location-past-log-limit",
        ),
        pytest.param(
            400,
            "Token ID 999999 is out of vocabulary [0, 151936)",
            "BadRequestError",
            "Token ID 999999 is out of vocabulary [0, 151936)",
            id="authored-validation-error",
        ),
        pytest.param(
            422,
            "Request validation failed",
            "UnprocessableEntityError",
            "Request validation failed",
            id="other-client-error",
        ),
        pytest.param(
            500,
            "Grammar compiler failed internally",
            "InternalServerError",
            "Grammar compiler failed internally",
            id="backend-server-error",
        ),
    ],
)
async def test_error_abort_preserves_http_error_before_output(
    processor_name,
    status_code,
    message,
    err_type,
    public_message,
    abort_context,
    caplog,
):
    """Raise the backend error before exposing placeholder output or token timing."""
    caplog.set_level(logging.WARNING)
    handler = _new_decode_handler()
    finish_reason = {
        "type": "abort",
        "message": message,
        "status_code": status_code,
        "err_type": err_type,
    }
    stream = getattr(handler, processor_name)(
        _stream([_abort_chunk(finish_reason)]), abort_context
    )

    expected_error = InvalidArgument if status_code == 400 else HttpError
    with pytest.raises(expected_error) as error:
        await anext(stream)

    if status_code == 400:
        assert str(error.value) == public_message
        assert "/project/" not in str(error.value)
        assert ".cc:" not in str(error.value)
        if public_message != message:
            assert "Request request-id:" in caplog.text
            assert message[:8192] in caplog.text
            if len(message) > 8192:
                assert message[8192:] not in caplog.text
    else:
        assert error.value.code == status_code
        assert error.value.message == public_message
    abort_context.notify_first_token.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "processor_name", ["_process_token_stream", "_process_text_stream"]
)
@pytest.mark.parametrize(
    ("message", "public_message"),
    [
        pytest.param(
            "Failed to compile json grammar: unsupported schema type",
            "Failed to compile json grammar: unsupported schema type",
            id="authored",
        ),
        pytest.param(
            "Failed to compile json grammar: [03:53:16] "
            '/project/cpp/json_schema_converter.cc:4175: Unsupported type "not_a_real_type"\n',
            "Invalid structured-output constraint",
            id="compiler-location",
        ),
    ],
)
async def test_error_abort_after_output_preserves_error_and_stops(
    processor_name, message, public_message, abort_context, caplog
):
    """Preserve an earlier delta, then terminate with the public validation error."""
    caplog.set_level(logging.WARNING)
    handler = _new_decode_handler()
    normal_chunk = _abort_chunk(None)
    normal_chunk["output_ids"] = [42]
    normal_chunk["text"] = "hello"
    error_chunk = _abort_chunk(
        {
            "type": "abort",
            "message": message,
            "status_code": 400,
            "err_type": "BadRequestError",
        }
    )
    stream = getattr(handler, processor_name)(
        _stream([normal_chunk, error_chunk]), abort_context
    )

    first = await anext(stream)
    if processor_name == "_process_token_stream":
        assert first["token_ids"] == [42]
        assert first.get("finish_reason") is None
    else:
        assert first["choices"][0]["delta"]["content"] == "hello"
        assert first["choices"][0]["finish_reason"] is None

    with pytest.raises(InvalidArgument) as error:
        await anext(stream)
    assert str(error.value) == public_message
    if public_message != message:
        assert "Request request-id:" in caplog.text
        assert message in caplog.text

    # Neither the abort's placeholder nor a successful terminal chunk can follow.
    with pytest.raises(StopAsyncIteration):
        await anext(stream)
    abort_context.notify_first_token.assert_called_once_with()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "processor_name", ["_process_token_stream", "_process_text_stream"]
)
@pytest.mark.parametrize(
    "status_fields",
    [
        pytest.param({}, id="missing"),
        pytest.param({"status_code": None}, id="null"),
        pytest.param({"status_code": "400"}, id="string"),
        pytest.param({"status_code": True}, id="boolean"),
        pytest.param({"status_code": 400.0}, id="float"),
        pytest.param({"status_code": 200}, id="success-status"),
        pytest.param({"status_code": 302}, id="redirect-status"),
        pytest.param({"status_code": 600}, id="out-of-range"),
    ],
)
async def test_error_abort_with_missing_or_invalid_status_uses_server_error(
    processor_name, status_fields, abort_context
):
    """Malformed error metadata fails as a server error instead of a completion."""
    handler = _new_decode_handler()
    message = "Failed to compile json grammar"
    finish_reason = {
        "type": "abort",
        "message": message,
        "err_type": "BadRequestError",
        **status_fields,
    }
    stream = getattr(handler, processor_name)(
        _stream([_abort_chunk(finish_reason)]), abort_context
    )

    with pytest.raises(HttpError) as error:
        await anext(stream)

    assert error.value.code == 500
    assert error.value.message == message
    abort_context.notify_first_token.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "processor_name", ["_process_token_stream", "_process_text_stream"]
)
@pytest.mark.parametrize(
    "finish_fields",
    [
        pytest.param({}, id="missing"),
        pytest.param({"message": None}, id="null"),
        pytest.param({"message": ""}, id="empty"),
        pytest.param(
            {"message": "Aborted", "status_code": None, "err_type": None},
            id="sglang-cancellation",
        ),
    ],
)
async def test_abort_without_error_details_remains_cancelled(
    processor_name, finish_fields, abort_context
):
    """An ordinary SGLang cancellation keeps its existing finish mapping."""
    handler = _new_decode_handler()
    chunk = _abort_chunk({"type": "abort", **finish_fields})
    chunk["output_ids"] = []
    chunk["text"] = ""

    chunks = await _collect(
        getattr(handler, processor_name)(_stream([chunk]), abort_context)
    )

    assert len(chunks) == 1
    if processor_name == "_process_token_stream":
        assert chunks[0]["finish_reason"] == "cancelled"
        assert chunks[0]["token_ids"] == []
    else:
        assert chunks[0]["choices"][0]["finish_reason"] == "cancelled"
        assert chunks[0]["choices"][0]["delta"]["content"] == ""
    abort_context.notify_first_token.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "processor_name", ["_process_token_stream", "_process_text_stream"]
)
async def test_shutdown_during_abort_metadata_upload_raises_engine_shutdown(
    processor_name,
):
    handler = _new_decode_handler()
    handler.shutdown_event = asyncio.Event()
    context = SimpleNamespace(
        id=lambda: "request-id",
        is_stopped=lambda: False,
        notify_first_token=lambda: None,
    )

    class ShutdownUploader:
        async def upload_choice(self, *_args):
            handler.shutdown_event.set()

    async def stream():
        yield {
            "text": "",
            "output_ids": [],
            "meta_info": {
                "id": "sglang-request-id",
                "finish_reason": {"type": "abort"},
            },
        }

    with pytest.raises(EngineShutdown, match="shut down during token generation"):
        async for _ in getattr(handler, processor_name)(
            stream(), context, metadata_uploader=ShutdownUploader()
        ):
            pass


@pytest.mark.asyncio
@pytest.mark.timeout(5)
@pytest.mark.parametrize(
    "processor_name", ["_process_token_stream", "_process_text_stream"]
)
async def test_ordered_cancellation_skips_stopped_chunk_processing(processor_name):
    handler = _new_decode_handler()
    notified = False

    def notify_first_token():
        nonlocal notified
        notified = True

    context = SimpleNamespace(
        id=lambda: "request-id",
        is_stopped=lambda: True,
        notify_first_token=notify_first_token,
    )

    class UnexpectedUploader:
        async def upload_choice(self, *_args):
            raise AssertionError("stopped chunks must not upload metadata")

    async def stream():
        yield {
            "text": "ignored",
            "output_ids": [1],
            "meta_info": {
                "id": "internal-request-id",
                "finish_reason": {"type": "stop"},
            },
        }

    outputs = await _collect(
        getattr(handler, processor_name)(
            stream(),
            context,
            metadata_uploader=UnexpectedUploader(),
            submitted_request_id="internal-request-id",
        )
    )

    assert outputs == []
    assert not notified


@pytest.mark.parametrize(
    "router_hint", [None, {"protocol_version": "0.1", "actions": []}]
)
@pytest.mark.parametrize("supports_hints", [False, True])
def test_native_generate_uses_only_router_hints(
    monkeypatch, router_hint, supports_hints
):
    if supports_hints and "kv_hints" not in GenerateReqInput.__dataclass_fields__:
        pytest.skip("installed SGLang does not support kv_hints")
    payload = {"kv_hints": {"caller_controlled": True}}
    if not supports_hints:
        monkeypatch.delitem(
            GenerateReqInput.__dataclass_fields__, "kv_hints", raising=False
        )
    native = build_native_generate_request(
        payload,
        input_ids=[7],
        request_id="internal",
        priority=None,
        kv_hint=router_hint,
    )
    assert getattr(native, "kv_hints", None) == (
        router_hint if supports_hints else None
    )
    assert payload == {"kv_hints": {"caller_controlled": True}}


@pytest.mark.parametrize(
    "body_salt,routing_salt,expected_salt",
    [
        (None, None, None),
        ("", None, None),
        ("body-salt", None, "body-salt"),
        ("body-salt", "", None),
        ("body-salt", "tenant-a", "tenant-a"),
    ],
)
def test_engine_generate_preserves_native_fields_and_overrides_worker_state(
    body_salt, routing_salt, expected_salt
):
    request = {
        "cache_salt": body_salt,
        "rid": "resolved-request",
        "sampling_params": {
            "max_new_tokens": 32,
            "n": 1,
            "sampling_seed": 17,
            "custom_params": {"future_engine_control": True},
        },
        "return_logprob": True,
        "return_text_in_logprobs": True,
        "token_ids_logprob": [11],
        "return_routed_experts": True,
        "routed_experts_start_len": 4,
        "session_id": "session-1",
        "bootstrap_host": "client.example",
        "routed_dp_rank": 7,
    }

    native = build_native_generate_request(
        request,
        input_ids=[7, 8],
        request_id="internal-request-id",
        priority=9,
        sampling_overrides={"n": 1, "max_new_tokens": 1},
        bootstrap_host="prefill.internal",
        routed_dp_rank=3,
        cache_salt=routing_salt,
    )

    assert native.rid == "internal-request-id"
    assert native.input_ids == [7, 8]
    assert native.stream is True
    assert native.priority == 9
    assert native.cache_salt == expected_salt
    assert native.session_id == "session-1"
    assert native.return_logprob is True
    assert native.return_text_in_logprobs is True
    assert native.token_ids_logprob == [11]
    assert native.return_routed_experts is True
    assert native.routed_experts_start_len == 4
    assert native.bootstrap_host == "prefill.internal"
    assert native.routed_dp_rank == 3
    assert native.sampling_params == {
        "max_new_tokens": 1,
        "n": 1,
        "sampling_seed": 17,
        "custom_params": {"future_engine_control": True},
    }


def test_native_generate_rejects_salt_without_engine_support(monkeypatch):
    monkeypatch.delitem(GenerateReqInput.__dataclass_fields__, "cache_salt")
    kwargs = {"input_ids": [1], "request_id": "request", "priority": None}

    with pytest.raises(ValueError, match="cache_salt is not supported"):
        build_native_generate_request({"cache_salt": "tenant-a"}, **kwargs)

    native = build_native_generate_request({"cache_salt": ""}, **kwargs)
    assert native.cache_salt is None


def test_request_cache_salt_precedence():
    request = {
        "routing": {"cache_salt": "routing"},
        "extra_args": {"nvext": {"cache_salt": "extra"}},
        "nvext": {"cache_salt": "nvext"},
        "cache_salt": "body",
    }
    for source in [
        request["routing"],
        request["extra_args"]["nvext"],
        request["nvext"],
        request,
    ]:
        assert request_cache_salt(request) == source["cache_salt"]
        source["cache_salt"] = ""
    assert request_cache_salt(request) is None
    assert request_cache_salt({}) is None
    assert request_cache_salt({"extra_args": [1], "cache_salt": "body"}) == "body"


def test_engine_generate_requires_object_sampling_params_for_prefill_override():
    request = {"sampling_params": [1, 2]}

    with pytest.raises(ValueError, match="sampling_params must be an object"):
        build_native_generate_request(
            request,
            input_ids=[1],
            request_id="prefill-request",
            priority=None,
            sampling_overrides={"max_new_tokens": 1},
        )


def test_engine_generate_allows_top_logprobs_by_default():
    native = build_native_generate_request(
        {"return_logprob": True, "top_logprobs_num": 1},
        input_ids=[1],
        request_id="request",
        priority=None,
    )

    assert native.top_logprobs_num == 1


_REMOTE = "https://example.com/media"


@pytest.mark.parametrize("field", ["image_data", "audio_data", "video_data"])
@pytest.mark.parametrize(
    "value",
    [_REMOTE, [_REMOTE], [[_REMOTE]], {"url": _REMOTE}],
    ids=["item", "list", "batch", "dict"],
)
def test_native_generate_rejects_remote_media_when_disabled(monkeypatch, field, value):
    monkeypatch.setenv("DYN_MM_ALLOW_REMOTE_URLS", "0")

    with pytest.raises(UrlValidationError, match="DYN_MM_ALLOW_REMOTE_URLS"):
        build_native_generate_request(
            {field: value}, input_ids=[1], request_id="request", priority=None
        )


@pytest.mark.parametrize(
    "allow,url", [("0", "data:image/png;base64,AAAA"), ("1", _REMOTE)]
)
def test_native_generate_keeps_allowed_media(monkeypatch, allow, url):
    monkeypatch.setenv("DYN_MM_ALLOW_REMOTE_URLS", allow)

    native = build_native_generate_request(
        {"image_data": [url]}, input_ids=[1], request_id="request", priority=None
    )

    assert native.image_data == [url]


@pytest.mark.asyncio
async def test_native_generate_remote_media_never_reaches_engine(monkeypatch):
    monkeypatch.setenv("DYN_MM_ALLOW_REMOTE_URLS", "0")
    handler = _new_decode_handler()
    handler._engine_supports_priority = False
    handler.enable_trace = False
    handler._get_input_param = lambda request: {"input_ids": [1, 2]}
    handler._resolve_lora = lambda request: None
    handler.engine = SimpleNamespace(
        tokenizer_manager=SimpleNamespace(generate_request=Mock()),
        async_generate=AsyncMock(),
    )
    request = {"extra_args": {"sglang_tito": {"image_data": [_REMOTE]}}}

    with pytest.raises(UrlValidationError):
        await anext(handler.generate(request, _Context()))

    handler.engine.tokenizer_manager.generate_request.assert_not_called()
    handler.engine.async_generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_native_generate_stream_forwards_opaque_response_and_token_ids():
    native_response = {
        "output_ids": [101],
        "meta_info": {
            "id": "request-1",
            "output_token_logprobs": [(-0.1, 101, "a")],
        },
    }

    class TokenizerManager:
        async def generate_request(self, request, request_context):
            assert request == "native-request"
            assert request_context is None
            yield native_response

    engine = SimpleNamespace(tokenizer_manager=TokenizerManager())
    handler = _new_decode_handler()
    chunks = await _collect(
        handler._process_native_generate_stream(
            native_generate_stream(engine, "native-request"),
            _Context(),
        )
    )

    assert chunks == [
        {"token_ids": [101], "engine_data": {"sglang_response": native_response}}
    ]
    assert chunks[0]["engine_data"]["sglang_response"] is native_response


async def _native_terminal_chunks(finish_reason, public_finish_reason=None, **usage):
    """Run a non-terminal and a terminal native chunk through the decode path."""
    responses = [
        {"output_ids": [101], "meta_info": {"id": "r", "finish_reason": None}},
        {
            "output_ids": [102],
            "meta_info": {"id": "r", "finish_reason": finish_reason, **usage},
        },
    ]
    snapshot = deepcopy(responses)
    chunks = await _collect(
        _new_decode_handler(
            serving_mode=DisaggregationMode.DECODE
        )._process_native_generate_stream(
            _stream(
                [
                    {
                        "token_ids": r["output_ids"],
                        "engine_data": {"sglang_response": r},
                    }
                    for r in responses
                ]
            ),
            _Context(),
        )
    )
    assert responses == snapshot
    if public_finish_reason is not None:
        snapshot[1]["meta_info"]["finish_reason"] = public_finish_reason
    assert [c["engine_data"] for c in chunks] == [
        {"sglang_response": r} for r in snapshot
    ]
    assert set(chunks[0]) == {"token_ids", "engine_data"}
    return chunks[1]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("finish_reason", "expected"),
    [
        ({"type": "stop"}, "stop"),
        ({"type": "length", "length": 4}, "length"),
        ({"type": "abort", "message": "Aborted"}, "cancelled"),
        (
            {"type": "abort", "message": "Aborted", "status_code": None},
            "cancelled",
        ),
        (
            {"type": "abort", "message": "bad grammar", "status_code": 400},
            "error: bad grammar",
        ),
        (
            {
                "type": "abort",
                "status_code": 400,
                "message": "[04:33:48] /source tree/compiler.cc:123: invalid schema",
            },
            "error: Invalid structured-output constraint",
        ),
        (
            {"type": "abort", "message": "", "err_type": "InternalError"},
            "error: SGLang aborted the request with an error",
        ),
        ({"type": "mystery"}, "stop"),
    ],
)
async def test_native_generate_stream_maps_terminal_finish_reason(
    finish_reason, expected, caplog
):
    caplog.set_level(logging.WARNING)
    public_finish_reason = None
    if expected == "error: Invalid structured-output constraint":
        public_finish_reason = {
            **finish_reason,
            "message": "Invalid structured-output constraint",
        }
    final = await _native_terminal_chunks(finish_reason, public_finish_reason)
    assert final["finish_reason"] == expected
    assert "stop_reason" not in final
    assert "completion_usage" not in final
    if public_finish_reason is not None:
        assert finish_reason["message"] in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        (
            {"prompt_tokens": 4, "completion_tokens": 2, "cached_tokens": 3},
            {
                "prompt_tokens": 4,
                "completion_tokens": 2,
                "total_tokens": 6,
                "prompt_tokens_details": {"cached_tokens": 3},
            },
        ),
        (
            {"prompt_tokens": 4, "completion_tokens": 2, "cached_tokens": 0},
            {
                "prompt_tokens": 4,
                "completion_tokens": 2,
                "total_tokens": 6,
                "prompt_tokens_details": {"cached_tokens": 0},
            },
        ),
        (
            {"prompt_tokens": 4, "completion_tokens": 2, "cached_tokens": None},
            {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
        ),
        (
            {"prompt_tokens": 4, "completion_tokens": 2},
            {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
        ),
        ({"prompt_tokens": 4}, None),
    ],
)
async def test_native_generate_stream_reports_completion_usage(usage, expected):
    final = await _native_terminal_chunks({"type": "stop"}, **usage)
    assert final.get("completion_usage") == expected
    assert final["token_ids"] == [102]


@pytest.mark.asyncio
async def test_native_generate_stream_maps_internal_id_without_mutation():
    native_response = {
        "output_ids": [101],
        "meta_info": {"id": "internal-request-id"},
    }

    async def stream():
        yield {
            "token_ids": [],
            "engine_data": {"sglang_response": native_response},
        }

    handler = _new_decode_handler()
    chunks = await _collect(
        handler._process_native_generate_stream(
            stream(),
            _Context(),
            submitted_request_id="internal-request-id",
            internal_request_id="internal-request-id",
            response_request_id="caller-visible-id",
        )
    )

    mapped_response = chunks[0]["engine_data"]["sglang_response"]
    assert mapped_response["meta_info"]["id"] == "caller-visible-id"
    assert native_response["meta_info"]["id"] == "internal-request-id"
    assert mapped_response is not native_response
    assert mapped_response["meta_info"] is not native_response["meta_info"]


@pytest.mark.asyncio
async def test_native_generate_stream_maps_batched_ids_without_collapsing():
    native_responses = [
        {
            "output_ids": [101 + index],
            "index": index,
            "meta_info": {"id": f"internal-request-id_{index}"},
        }
        for index in range(2)
    ]

    async def stream():
        for native_response in native_responses:
            yield {
                "token_ids": [],
                "engine_data": {"sglang_response": native_response},
            }

    handler = _new_decode_handler()
    chunks = await _collect(
        handler._process_native_generate_stream(
            stream(),
            _Context(),
            submitted_request_id=None,
            internal_request_id="internal-request-id",
            response_request_id=["caller-request-0", "caller-request-1"],
        )
    )

    assert [
        chunk["engine_data"]["sglang_response"]["meta_info"]["id"] for chunk in chunks
    ] == ["caller-request-0", "caller-request-1"]
    assert [response["meta_info"]["id"] for response in native_responses] == [
        "internal-request-id_0",
        "internal-request-id_1",
    ]


@pytest.mark.parametrize(
    ("engine_id", "index", "public_id", "expected"),
    [
        ("internal_0", 0, "caller", "caller_0"),
        ("actual-child-a", 0, "caller", "actual-child-a"),
        ("internal_2", 2, ["caller-0", "caller-1"], "internal_2"),
        ("internal_0", True, "caller", "internal_0"),
        ("internal_0", 0, [123], "internal_0"),
    ],
)
def test_public_native_response_id_maps_only_derived_string_ids(
    engine_id, index, public_id, expected
):
    assert (
        _public_native_response_id(engine_id, index, "internal", public_id) == expected
    )


def _new_token_input_handler(maximum_input_token_id: int = 151935):
    handler = _new_decode_handler()
    handler._max_input_token_id = maximum_input_token_id
    handler.input_param_manager = SimpleNamespace(
        get_input_param=lambda request, use_tokenizer: request.get("token_ids")
    )
    return handler


def test_resolve_max_input_token_id_uses_model_vocabulary():
    tokenizer = SimpleNamespace(get_vocab=lambda: {"base": 0, "added": 151668})
    engine = SimpleNamespace(
        tokenizer_manager=SimpleNamespace(
            tokenizer=tokenizer,
            model_config=SimpleNamespace(
                vocab_size=151936,
            ),
        )
    )

    assert DecodeWorkerHandler._resolve_max_input_token_id(engine) == 151935


def test_resolve_max_input_token_id_rejects_tokenizer_only_vocabulary():
    tokenizer = SimpleNamespace(get_vocab=lambda: {"base": 0, "added": 151940})
    engine = SimpleNamespace(
        tokenizer_manager=SimpleNamespace(
            tokenizer=tokenizer,
            model_config=SimpleNamespace(
                vocab_size=151936,
            ),
        )
    )

    assert DecodeWorkerHandler._resolve_max_input_token_id(engine) == 151935


def test_resolve_max_input_token_id_supports_hf_text_config_fallback():
    engine = SimpleNamespace(
        tokenizer_manager=SimpleNamespace(
            tokenizer=SimpleNamespace(),
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(vocab_size=151936)
            ),
        )
    )

    assert DecodeWorkerHandler._resolve_max_input_token_id(engine) == 151935


def test_resolve_max_input_token_id_supports_missing_tokenizer():
    engine = SimpleNamespace(
        tokenizer_manager=SimpleNamespace(
            tokenizer=None,
            model_config=SimpleNamespace(
                vocab_size=151936,
            ),
        )
    )

    assert DecodeWorkerHandler._resolve_max_input_token_id(engine) == 151935


def test_resolve_max_input_token_id_supports_missing_tokenizer_metadata():
    engine = SimpleNamespace(
        tokenizer_manager=SimpleNamespace(
            tokenizer=SimpleNamespace(),
            model_config=SimpleNamespace(
                vocab_size=151936,
            ),
        )
    )

    assert DecodeWorkerHandler._resolve_max_input_token_id(engine) == 151935


def test_resolve_max_input_token_id_supports_missing_model_metadata():
    engine = SimpleNamespace(
        tokenizer_manager=SimpleNamespace(
            tokenizer=SimpleNamespace(),
        )
    )

    assert DecodeWorkerHandler._resolve_max_input_token_id(engine) is None


def test_nvext_token_data_accepts_maximum_valid_token_id():
    handler = _new_token_input_handler()
    request = {
        "token_ids": [1, 151935],
        "extra_args": {"nvext": {"token_in": True}},
    }

    assert handler._get_input_param(request) == {"input_ids": [1, 151935]}


def test_nvext_token_data_allows_only_llava_image_token_with_image():
    handler = _new_token_input_handler(maximum_input_token_id=31999)
    handler.engine = SimpleNamespace(
        tokenizer_manager=SimpleNamespace(
            mm_processor=SimpleNamespace(),
            model_config=SimpleNamespace(image_token_id=32000),
        )
    )
    request = {
        "token_ids": [1, 32000],
        "multi_modal_data": {"image_url": [{"Url": "https://example.com/image.png"}]},
        "extra_args": {"nvext": {"token_in": True}},
    }

    assert handler._get_input_param(request) == {"input_ids": [1, 32000]}

    request["token_ids"].append(2**32 - 1)
    with pytest.raises(HttpError, match="4294967295"):
        handler._get_input_param(request)


def test_nvext_token_data_handles_missing_multimodal_metadata():
    handler = _new_token_input_handler()
    handler.engine = SimpleNamespace(tokenizer_manager=SimpleNamespace())
    request = {
        "token_ids": [1],
        "multi_modal_data": {"image_url": [{"Url": "https://example.com/image.png"}]},
        "extra_args": {"nvext": {"token_in": True}},
    }

    assert handler._get_input_param(request) == {"input_ids": [1]}


@pytest.mark.parametrize("invalid_token_id", [151936, 2**32 - 1])
def test_nvext_token_data_rejects_out_of_vocabulary_token_id(invalid_token_id):
    handler = _new_token_input_handler()
    request = {
        "token_ids": [1, invalid_token_id],
        "extra_args": {"nvext": {"token_in": True}},
    }

    with pytest.raises(
        HttpError,
        match=rf"Token id {invalid_token_id} is out of vocabulary at nvext\.token_data\[1\]$",
    ) as error:
        handler._get_input_param(request)

    assert error.value.code == 400


def test_nvext_token_data_accepts_empty_token_list():
    handler = _new_token_input_handler()
    request = {
        "token_ids": [],
        "extra_args": {"nvext": {"token_in": True}},
    }

    assert handler._get_input_param(request) == {"input_ids": []}


def test_nvext_token_data_rejects_marked_string_payload():
    handler = _new_token_input_handler()
    request = {
        "token_ids": "not-token-ids",
        "extra_args": {"nvext": {"token_in": True}},
    }

    with pytest.raises(
        HttpError,
        match=r"nvext\.token_data must resolve to a token ID list",
    ) as error:
        handler._get_input_param(request)

    assert error.value.code == 400


def test_nvext_token_data_skips_validation_when_model_bound_is_unavailable():
    handler = _new_token_input_handler()
    handler._max_input_token_id = None
    request = {
        "token_ids": [2**32 - 1],
        "extra_args": {"nvext": {"token_in": True}},
    }

    assert handler._get_input_param(request) == {"input_ids": [2**32 - 1]}


def test_nvext_token_data_without_model_bound_rejects_locally_invalid_token_id():
    handler = _new_token_input_handler()
    handler._max_input_token_id = None
    request = {
        "token_ids": [True],
        "extra_args": {"nvext": {"token_in": True}},
    }

    with pytest.raises(HttpError) as error:
        handler._get_input_param(request)

    assert error.value.code == 400


@pytest.mark.parametrize("invalid_token_id", [True, 1.5, "1"])
def test_nvext_token_data_rejects_invalid_token_id(invalid_token_id):
    handler = _new_token_input_handler()
    request = {
        "token_ids": [invalid_token_id],
        "extra_args": {"nvext": {"token_in": True}},
    }

    with pytest.raises(HttpError) as error:
        handler._get_input_param(request)

    assert error.value.code == 400


async def _stream(items):
    for item in items:
        yield item


class _Context:
    def id(self):
        return "public-request-id"

    def is_stopped(self):
        return False

    def notify_first_token(self):
        pass


def test_build_sampling_params_passes_n_for_token_requests():
    handler = _new_decode_handler(use_sglang_tokenizer=False)

    sampling_params = handler._build_sampling_params(
        {
            "sampling_options": {"temperature": 0.2, "top_p": 0.9, "n": 3},
            "stop_conditions": {"max_tokens": 8},
        }
    )

    assert sampling_params["n"] == 3
    assert sampling_params["temperature"] == 0.2
    assert sampling_params["max_new_tokens"] == 8


@pytest.mark.parametrize(
    ("sampling_params", "supported", "expected"),
    [
        ({}, True, "request-id"),
        ({"n": 1}, True, "request-id"),
        ([{"n": 1}], True, "request-id"),
        ({"n": 3}, True, None),
        ([{"n": 3}], True, None),
        ({"n": 3, "beam_width": 2}, True, "request-id"),
        ({"n": 1}, False, None),
    ],
)
def test_ordered_cancellation_requires_stable_sglang_request_id(
    sampling_params, supported, expected
):
    request_id = _ordered_cancellation_request_id(
        "request-id", sampling_params, supported=supported
    )
    assert request_id == expected


@pytest.mark.parametrize(
    ("native_payload", "expected"),
    [
        ({}, False),
        ({"prompt": "hello"}, False),
        ({"prompt": ["hello", "world"]}, True),
        ({"text": ["hello", "world"]}, True),
        ({"input_ids": [1, 2]}, False),
        ({"input_ids": [[1], [2]]}, True),
        ({"input_embeds": [[0.1], [0.2]]}, False),
        ({"input_embeds": [[[0.1]], [[0.2]]]}, True),
    ],
)
def test_native_payload_batch_detection(native_payload, expected):
    assert _native_payload_is_batched(native_payload) is expected


def test_ordered_cancellation_rejects_native_batch():
    assert (
        _ordered_cancellation_request_id(
            "request-id", {"n": 1}, supported=True, batched=True
        )
        is None
    )


def test_build_sampling_params_forwards_sampling_options_for_token_requests():
    handler = _new_decode_handler(use_sglang_tokenizer=False)

    sampling_params = handler._build_sampling_params(
        {
            "sampling_options": {
                "presence_penalty": 0.1,
                "frequency_penalty": 0.2,
                "repetition_penalty": 1.05,
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 40,
                "min_p": 0.01,
                # The msgpack request plane decodes the Rust u32 keys as ints.
                "logit_bias": {18: -10.0},
                "seed": 1234,
                "watermarking": False,
            },
            "stop_conditions": {"max_tokens": 8},
        }
    )

    assert sampling_params["presence_penalty"] == 0.1
    assert sampling_params["frequency_penalty"] == 0.2
    assert sampling_params["repetition_penalty"] == 1.05
    assert sampling_params["temperature"] == 1.0
    assert sampling_params["top_p"] == 0.95
    assert sampling_params["top_k"] == 40
    assert sampling_params["min_p"] == 0.01
    assert sampling_params["logit_bias"] == {"18": -10.0}
    assert sampling_params["sampling_seed"] == 1234
    assert sampling_params["watermark"] == {"enabled": False}
    assert "seed" not in sampling_params


def _engine_with_sampling_defaults(defaults):
    model_config = SimpleNamespace(get_default_sampling_params=lambda: defaults)
    return SimpleNamespace(tokenizer_manager=SimpleNamespace(model_config=model_config))


def test_model_default_sampling_params_keeps_only_sampling_fields():
    engine = _engine_with_sampling_defaults(
        {
            "temperature": 0.6,
            "top_k": 20,
            "top_p": 0.95,
            "min_p": None,
            "max_new_tokens": 9,
        }
    )

    assert _model_default_sampling_params(engine) == {
        "temperature": 0.6,
        "top_k": 20,
        "top_p": 0.95,
    }
    assert _model_default_sampling_params(SimpleNamespace()) == {}


@pytest.mark.parametrize("use_sglang_tokenizer", [False, True])
def test_build_sampling_params_fills_unset_fields_from_model_defaults(
    use_sglang_tokenizer,
):
    handler = _new_decode_handler(use_sglang_tokenizer=use_sglang_tokenizer)
    handler._default_sampling_params = _model_default_sampling_params(
        _engine_with_sampling_defaults({"temperature": 0.6, "top_k": 20, "top_p": 0.95})
    )
    if use_sglang_tokenizer:
        request = {"temperature": 1.0, "max_tokens": 8}
    else:
        request = {
            "sampling_options": {"temperature": 1.0},
            "stop_conditions": {"max_tokens": 8},
        }

    sampling_params = handler._build_sampling_params(request)

    assert sampling_params["temperature"] == 1.0
    assert sampling_params["top_k"] == 20
    assert sampling_params["top_p"] == 0.95


@pytest.mark.parametrize(
    ("enable_rl", "nvext", "expect_defaults"),
    [
        (True, {"token_data": [1, 2]}, False),
        (True, {}, True),
        (False, {"token_data": [1, 2]}, True),
    ],
)
def test_build_sampling_params_skips_model_defaults_for_rl_token_in(
    enable_rl, nvext, expect_defaults
):
    handler = _new_decode_handler(enable_rl=enable_rl)
    handler._default_sampling_params = {"top_k": 20}

    sampling_params = handler._build_sampling_params(
        {"sampling_options": {}, "stop_conditions": {"max_tokens": 8}, "nvext": nvext}
    )

    assert ("top_k" in sampling_params) is expect_defaults


def test_build_sampling_params_maps_thinking_budget_for_token_requests():
    handler = _new_decode_handler(use_sglang_tokenizer=False)

    sampling_params = handler._build_sampling_params(
        {
            "sampling_options": {},
            "require_reasoning": True,
            "stop_conditions": {
                "max_tokens": 128,
                "max_thinking_tokens": 32,
            },
        }
    )

    assert sampling_params["custom_params"] == {"thinking_budget": 32}


@pytest.mark.parametrize("budget", [0, 16])
def test_build_sampling_params_rejects_gpt_oss_structured_budget(monkeypatch, budget):
    monkeypatch.setenv("SGLANG_MAX_THINK_TOKENS", "128")
    handler = _new_decode_handler(use_sglang_tokenizer=False)
    handler.config.server_args.reasoning_parser = "gpt-oss"
    with pytest.raises(InvalidArgument, match="GPT-OSS.*json_schema"):
        handler._build_sampling_params(
            {
                "sampling_options": {"guided_decoding": {"json": {"type": "object"}}},
                "stop_conditions": {"max_tokens": 128, "max_thinking_tokens": budget},
                "require_reasoning": True,
            }
        )


@pytest.mark.parametrize("budget", [0, 32])
def test_build_sampling_params_ignores_budget_when_wire_omits_false_reasoning(budget):
    handler = _new_decode_handler(use_sglang_tokenizer=False)
    # Rust omits require_reasoning when preprocessing disables thinking.
    request = json.loads(
        '{"model":"test-model","token_ids":[1,2,3],'
        '"sampling_options":{},"output_options":{},'
        f'"stop_conditions":{{"max_tokens":128,"max_thinking_tokens":{budget}}}}}'
    )

    sampling_params = handler._build_sampling_params(request)

    assert sampling_params["max_new_tokens"] == 128
    assert "custom_params" not in sampling_params


def test_build_sampling_params_rejects_budget_with_sglang_tokenizer():
    handler = _new_decode_handler(use_sglang_tokenizer=True)

    with pytest.raises(InvalidArgument, match="requires Dynamo frontend preprocessing"):
        handler._build_sampling_params(
            {
                "max_tokens": 128,
                "thinking_token_budget": 0,
                "require_reasoning": True,
            }
        )


def test_build_sampling_params_drops_raw_custom_params_without_public_budget():
    handler = _new_decode_handler(use_sglang_tokenizer=True)

    sampling_params = handler._build_sampling_params(
        {
            "max_tokens": 128,
            "custom_params": {"thinking_budget": -1},
        }
    )

    assert "custom_params" not in sampling_params


def test_build_sampling_params_omits_thinking_budget_when_unset():
    handler = _new_decode_handler(use_sglang_tokenizer=False)

    sampling_params = handler._build_sampling_params(
        {
            "sampling_options": {},
            "stop_conditions": {"max_tokens": 128},
        }
    )

    assert "custom_params" not in sampling_params


def test_build_sampling_params_maps_guided_decoding_to_json_schema():
    handler = _new_decode_handler(use_sglang_tokenizer=False)

    sampling_params = handler._build_sampling_params(
        {
            "sampling_options": {
                "guided_decoding": {
                    "json": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    }
                }
            },
            "stop_conditions": {"max_tokens": 8},
        }
    )

    assert sampling_params["json_schema"] == (
        '{"type": "object", "properties": {"city": {"type": "string"}}}'
    )


@pytest.mark.parametrize(
    "guided_decoding, expected",
    [
        ({"regex": "a+"}, {"regex": "a+"}),
        ({"choice": ["yes", "no"]}, {"regex": "(yes|no)"}),
        ({"grammar": 'root ::= "a"'}, {"ebnf": 'root ::= "a"'}),
        (
            {"grammar": 'root ::= "a"', "ebnf_full_assistant": True},
            {"ebnf": 'root ::= "a"', "ebnf_full_assistant": True},
        ),
    ],
)
def test_build_sampling_params_maps_non_json_guided_decoding(guided_decoding, expected):
    handler = _new_decode_handler(use_sglang_tokenizer=False)

    sampling_params = handler._build_sampling_params(
        {
            "sampling_options": {"guided_decoding": guided_decoding},
            "stop_conditions": {"max_tokens": 8},
        }
    )

    for key, value in expected.items():
        assert sampling_params[key] == value


@pytest.mark.parametrize(
    ("backend", "tag_format", "rejected"),
    [
        ("xgrammar", "modern", False),
        ("xgrammar", "legacy", False),
        ("llguidance", "modern", True),
        ("llguidance", "legacy", False),
        ("outlines", "modern", True),
        ("outlines", "legacy", True),
        ("none", "modern", True),
        ("custom-backend", "modern", False),
        ("llguidance", "json", False),
    ],
)
def test_build_sampling_params_checks_structural_tag_backend(
    backend, tag_format, rejected
):
    handler = _new_decode_handler(grammar_backend=backend)
    schema = {"type": "object"}
    tag = {
        "modern": {
            "type": "structural_tag",
            "format": {"type": "json_schema", "json_schema": schema},
        },
        "legacy": {
            "triggers": ["<tool>"],
            "structures": [{"begin": "<tool>", "end": "</tool>", "schema": schema}],
        },
    }.get(tag_format)
    guidance = {"json": schema} if tag is None else {"structural_tag": tag}
    request = {"sampling_options": {"guided_decoding": guidance}}

    if rejected:
        with pytest.raises(InvalidArgument, match=rf"{backend!r}.*structural tag"):
            handler._build_sampling_params(request)
    else:
        sampling = handler._build_sampling_params(request)
        key = "json_schema" if tag is None else "structural_tag"
        assert json.loads(sampling[key]) == (schema if tag is None else tag)


def test_build_sampling_params_degenerate_choice_does_not_hide_later_constraint():
    """A choice list that filters to nothing must not consume the constraint slot.

    The nested cascade this replaced entered the choice branch on a truthy list,
    filtered it empty, and then skipped grammar and structural_tag entirely.
    """
    handler = _new_decode_handler(use_sglang_tokenizer=False)

    sampling_params = handler._build_sampling_params(
        {
            "sampling_options": {
                "guided_decoding": {"choice": [None], "grammar": 'root ::= "a"'}
            },
            "stop_conditions": {"max_tokens": 8},
        }
    )

    assert sampling_params["ebnf"] == 'root ::= "a"'


@pytest.mark.parametrize(
    "guided_decoding",
    [
        {"json": {"type": "object"}},
        {"regex": "a+"},
        {"choice": ["yes", "no"]},
        {"grammar": 'root ::= "a"'},
        {"grammar": 'root ::= "a"', "ebnf_full_assistant": True},
        # Modifiers ride along with a constraint on the wire. SGLang has no
        # SamplingParams field for either, so they must not be forwarded.
        {"json": {"type": "object"}, "whitespace_pattern": "[\n ]?"},
        {"regex": "a+", "backend": "xgrammar"},
    ],
)
def test_guided_decoding_params_are_accepted_by_sglang(guided_decoding):
    """Every key we emit must exist on SGLang's SamplingParams.

    SamplingParams raises TypeError on an unknown keyword rather than ignoring
    it, and the dict built here is passed straight to engine.async_generate,
    which splats it into that constructor. Asserting only on the dict we return
    cannot catch a key SGLang does not accept, so construct it for real.
    """
    from sglang.srt.sampling.sampling_params import SamplingParams

    handler = _new_decode_handler(use_sglang_tokenizer=False)
    sampling_params = handler._build_sampling_params(
        {
            "sampling_options": {"guided_decoding": guided_decoding},
            "stop_conditions": {"max_tokens": 8},
        }
    )

    SamplingParams(**sampling_params)


def test_build_sampling_params_holds_tokenizer_free_engine_open_for_min_tokens():
    handler = _new_decode_handler(
        use_sglang_tokenizer=False,
        skip_tokenizer_init=True,
    )

    sampling_params = handler._build_sampling_params(
        {
            "sampling_options": {},
            "stop_conditions": {
                "max_tokens": 64,
                "min_tokens": 8,
                "stop_token_ids": [7],
                "stop_token_ids_hidden": [151643],
            },
        }
    )

    assert "min_new_tokens" not in sampling_params
    assert "stop_token_ids" not in sampling_params
    assert sampling_params["ignore_eos"] is True
    assert sampling_params["max_new_tokens"] == 64

    from sglang.srt.sampling.sampling_params import SamplingParams

    SamplingParams(**sampling_params).normalize(tokenizer=None)


def _min_tokens_engine(frames, last_reason):
    """A fake engine that ignores stops and ends after *frames* or an abort."""
    handler = _new_decode_handler(skip_tokenizer_init=True)
    aborted = []
    handler.engine = SimpleNamespace(
        tokenizer_manager=SimpleNamespace(abort_request=aborted.append)
    )

    async def stream():
        generated = 0
        # An abort takes effect one step later.
        for position, frame in enumerate(frames):
            generated += len(frame)
            last = bool(aborted) or position == len(frames) - 1
            meta_info = {
                "id": "rid",
                "finish_reason": None,
                "prompt_tokens": 3,
                "completion_tokens": generated,
                "output_token_logprobs": [(-float(t), t, None) for t in frame],
            }
            if last:
                meta_info |= {
                    "finish_reason": {"type": "abort"} if aborted else last_reason,
                    "reasoning_tokens": generated,
                    "routed_experts": base64.b64encode(
                        bytes(2 * (3 + generated - 1))
                    ).decode(),
                }
            yield {"output_ids": list(frame), "meta_info": meta_info}
            if last:
                return

    return handler, stream(), aborted


@pytest.mark.asyncio
@pytest.mark.parametrize("upload", [False, True])
@pytest.mark.parametrize(
    ("frames", "stops", "output", "stop_reason", "aborts"),
    [
        # Stop 7 after two tokens; the earlier 7 is below the minimum.
        ([[7, 1], [7, 5], [5], [5]], {"stop_token_ids": [7]}, [7, 1, 7], 7, True),
        ([[1], [2], [7], [5], [5]], {"stop_token_ids": [7]}, [1, 2, 7], 7, True),
        # The stop is in the engine's last frame.
        ([[1, 2], [3, 7, 5]], {"stop_token_ids": [7]}, [1, 2, 3, 7], 7, False),
        # A model EOS is not reported as a stop reason.
        ([[1, 2, 9, 5], [5]], {"stop_token_ids_hidden": [9]}, [1, 2, 9], None, True),
        ([[1, 2, 8, 5], [5]], {"stop_token_ids_visible": [8]}, [1, 2, 8], None, True),
        ([[1, 2, 0, 5], [5]], {}, [1, 2, 0], None, True),
        ([[1, 2, 0, 5], [5]], {"ignore_eos": True}, [1, 2, 0, 5, 5], None, False),
        ([[1, 2], [3]], {"stop_token_ids": [7]}, [1, 2, 3], None, False),
    ],
)
async def test_min_tokens_stop_ends_a_tokenizer_free_engine(
    frames, stops, output, stop_reason, aborts, upload
):
    """The response and the upload look as if SGLang had stopped there."""
    handler, stream, aborted = _min_tokens_engine(frames, {"type": "length"})
    request = {"stop_conditions": {"min_tokens": 2, **stops}, "eos_token_ids": [0]}
    uploaded = {}

    class Uploader:
        async def upload_choice(self, _index, metadata):
            uploaded.update(metadata)

    chunks = await _collect(
        handler._process_token_stream(
            handler._stop_after_min_tokens(stream, request),
            SimpleNamespace(
                id=lambda: "request-id",
                is_stopped=lambda: False,
                notify_first_token=lambda: None,
            ),
            user_stop_token_ids=set(stops.get("stop_token_ids", [])),
            metadata_uploader=Uploader() if upload else None,
            report_kv_cache_hit=False,
        )
    )

    stopped = len(output) < sum(map(len, frames))
    assert [t for chunk in chunks for t in chunk["token_ids"]] == output
    assert aborted == (["rid"] if aborts else [])
    last = chunks[-1]
    assert last["finish_reason"] == ("stop" if stopped else "length")
    assert last.get("stop_reason") == stop_reason
    usage = last["completion_usage"]
    assert usage["completion_tokens"] == len(output)
    assert usage["completion_tokens_details"] == {"reasoning_tokens": len(output)}
    routed = uploaded if upload else last["engine_data"]
    assert len(base64.b64decode(routed["routed_experts"])) == 2 * (3 + len(output) - 1)
    if upload:
        assert uploaded["completion_tokens"] == len(output)
    else:
        assert [p for chunk in chunks for p in chunk["log_probs"]] == [
            -float(t) for t in output
        ]


@pytest.mark.asyncio
async def test_min_tokens_stop_keeps_an_engine_error():
    error = {"type": "abort", "status_code": 500, "message": "engine failed"}
    handler, stream, _ = _min_tokens_engine([[1, 2, 7, 5]], error)
    request = {"stop_conditions": {"min_tokens": 2, "stop_token_ids": [7]}}

    chunks = await _collect(handler._stop_after_min_tokens(stream, request))

    assert [chunk["meta_info"]["finish_reason"] for chunk in chunks] == [error]


def test_build_sampling_params_forwards_min_tokens_when_engine_has_tokenizer():
    handler = _new_decode_handler(
        use_sglang_tokenizer=False,
        skip_tokenizer_init=False,
    )

    sampling_params = handler._build_sampling_params(
        {
            "sampling_options": {},
            "stop_conditions": {
                "max_tokens": 64,
                "min_tokens": 8,
                "stop_token_ids": [7],
            },
        }
    )

    assert sampling_params["min_new_tokens"] == 8
    assert sampling_params["stop_token_ids"] == [7]
    assert "ignore_eos" not in sampling_params
    assert sampling_params["max_new_tokens"] == 64


def test_build_sampling_params_maps_min_tokens_for_sglang_tokenizer_requests():
    handler = _new_decode_handler(use_sglang_tokenizer=True)

    sampling_params = handler._build_sampling_params(
        {"max_tokens": 64, "min_tokens": 16}
    )

    assert sampling_params["min_new_tokens"] == 16
    assert sampling_params["max_new_tokens"] == 64


def test_build_sampling_params_omits_min_new_tokens_when_min_tokens_absent():
    handler = _new_decode_handler(
        use_sglang_tokenizer=False,
        skip_tokenizer_init=True,
    )

    sampling_params = handler._build_sampling_params(
        {"sampling_options": {}, "stop_conditions": {"max_tokens": 8}}
    )

    assert "min_new_tokens" not in sampling_params


def test_build_sampling_params_forwards_explicit_zero_min_tokens():
    handler = _new_decode_handler(
        use_sglang_tokenizer=False,
        skip_tokenizer_init=True,
    )

    sampling_params = handler._build_sampling_params(
        {"sampling_options": {}, "stop_conditions": {"max_tokens": 8, "min_tokens": 0}}
    )

    assert sampling_params["min_new_tokens"] == 0


def test_multimodal_build_sampling_params_maps_min_tokens():
    request = SglangMultimodalRequest(
        request=PreprocessedRequest(
            token_ids=[1, 2, 3],
            stop_conditions=StopConditions(
                max_tokens=64, min_tokens=64, ignore_eos=True
            ),
            sampling_options=SamplingOptions(),
        )
    )

    sampling_params = SglangUtils.build_sampling_params(request)

    assert sampling_params["min_new_tokens"] == 64
    assert sampling_params["max_new_tokens"] == 64
    assert sampling_params["ignore_eos"] is True


@pytest.mark.parametrize("multimodal", [False, True])
@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({}, None),
        ({"watermarking": None}, None),
        ({"watermarking": False}, False),
        ({"watermarking": True}, True),
    ],
)
def test_watermarking_params_are_accepted_by_sglang(options, expected, multimodal):
    from sglang.srt.sampling.sampling_params import SamplingParams

    raw = {"token_ids": [1], "stop_conditions": {}, "sampling_options": options}
    if multimodal:
        request = SglangMultimodalRequest.model_validate({"request": raw})
        params = SglangUtils.build_sampling_params(request)
    else:
        params = _new_decode_handler()._build_sampling_params(raw)

    watermark = SamplingParams(**params).watermark
    if expected is None:
        assert "watermark" not in params
        assert watermark is None
    else:
        assert watermark is not None
        assert watermark.enabled is expected


@pytest.mark.parametrize(
    ("raw_options", "expected"),
    [
        ({}, None),
        ({"logit_bias": {}}, {}),
        # The msgpack request plane delivers int keys; JSON delivers str keys.
        ({"logit_bias": {3862: 4}}, {"3862": 4.0}),
        ({"logit_bias": {"3862": 4}}, {"3862": 4.0}),
        ({"logit_bias": {"3862": 4, "18": -10}}, {"3862": 4.0, "18": -10.0}),
        ({"logit_bias": {3862: 4, 18: -10}}, {"3862": 4.0, "18": -10.0}),
    ],
)
def test_multimodal_logit_bias_survives_handoff_and_reaches_sampling_params(
    raw_options, expected
):
    """Keep bias maps through the encoder handoff and forward non-empty maps."""
    preprocessed = PreprocessedRequest.model_validate(
        {
            "token_ids": [1, 2, 3],
            "stop_conditions": {"max_tokens": 2},
            "sampling_options": {"temperature": 0.0, **raw_options},
        }
    )
    request = SglangMultimodalRequest.model_validate_json(
        SglangMultimodalRequest(request=preprocessed).model_dump_json()
    )
    expected_internal = (
        None if expected is None else {int(key): bias for key, bias in expected.items()}
    )
    assert request.request.sampling_options.logit_bias == expected_internal

    sampling_params = SglangUtils.build_sampling_params(request)

    if expected:
        assert sampling_params["logit_bias"] == expected
    else:
        assert "logit_bias" not in sampling_params


@pytest.mark.parametrize("use_sglang_tokenizer", [False, True])
@pytest.mark.parametrize("requested", [None, 512, 131072, 131073, 1000000])
def test_worker_output_ceiling(use_sglang_tokenizer, requested):
    handler = _new_decode_handler(use_sglang_tokenizer=use_sglang_tokenizer)
    handler.max_output_tokens = 131072
    stop = {"max_tokens": requested, "ignore_eos": True}
    request = (
        {"max_tokens": requested} if use_sglang_tokenizer else {"stop_conditions": stop}
    )
    params = handler._build_sampling_params(request)
    # SGLang's scheduler bounds an omitted budget via SGLANG_MAX_NEW_TOKENS_LIMIT.
    assert params["max_new_tokens"] == (
        None if requested is None else min(requested, 131072)
    )
    if not use_sglang_tokenizer:
        assert params["ignore_eos"] is True


def test_worker_ceiling_checks_floor_with_tokenizer_skipped():
    handler = _new_decode_handler(skip_tokenizer_init=True)
    handler.max_output_tokens = 131072
    with pytest.raises(InvalidArgument):
        handler._build_sampling_params(
            {"stop_conditions": {"max_tokens": 1000000, "min_tokens": 131073}}
        )


@pytest.mark.parametrize("requested", [None, 512, 131072, 131073, 1000000])
def test_multimodal_output_ceiling(requested):
    request = SglangMultimodalRequest(
        request=PreprocessedRequest(
            token_ids=[1, 2, 3],
            stop_conditions=StopConditions(max_tokens=requested, ignore_eos=True),
            sampling_options=SamplingOptions(),
        )
    )
    params = SglangUtils.build_sampling_params(request, max_output_tokens=131072)
    assert params.get("max_new_tokens") == (
        None if requested is None else min(requested, 131072)
    )
    assert params["ignore_eos"] is True


@pytest.mark.parametrize("value", [True, "32", 1.0, -1, 2**32])
def test_multimodal_stop_conditions_reject_invalid_thinking_budget(value):
    with pytest.raises(ValidationError):
        StopConditions.model_validate({"max_thinking_tokens": value})


def test_multimodal_build_sampling_params_maps_thinking_budget():
    request = SglangMultimodalRequest(
        request=PreprocessedRequest(
            token_ids=[1, 2, 3],
            require_reasoning=True,
            stop_conditions=StopConditions(
                max_tokens=64,
                max_thinking_tokens=16,
            ),
            sampling_options=SamplingOptions(),
        )
    )

    sampling_params = SglangUtils.build_sampling_params(
        request,
        server_args=SimpleNamespace(
            enable_strict_thinking=True,
            reasoning_parser="qwen3",
            skip_tokenizer_init=False,
            grammar_backend="xgrammar",
        ),
    )

    assert sampling_params["custom_params"] == {"thinking_budget": 16}


@pytest.mark.parametrize(
    "schema",
    [
        {"$ref": "#"},
        {
            "$defs": {
                "A": {"$ref": "#/$defs/B"},
                "B": {"$ref": "#/$defs/A"},
            },
            "$ref": "#/$defs/A",
        },
    ],
)
def test_build_sampling_params_rejects_guided_json_reference_cycles(schema):
    handler = _new_decode_handler(use_sglang_tokenizer=False)

    with pytest.raises(HttpError) as error:
        handler._build_sampling_params(
            {
                "sampling_options": {"guided_decoding": {"json": schema}},
                "stop_conditions": {"max_tokens": 8},
            }
        )

    assert error.value.code == 400


def test_build_sampling_params_passes_n_for_sglang_tokenizer_requests():
    handler = _new_decode_handler(use_sglang_tokenizer=True)

    sampling_params = handler._build_sampling_params(
        {
            "temperature": 0.2,
            "top_p": 0.9,
            "n": 2,
            "max_tokens": 8,
            "stop": [32, 34],
        }
    )

    assert sampling_params["n"] == 2
    assert sampling_params["temperature"] == 0.2
    assert sampling_params["max_new_tokens"] == 8
    assert sampling_params["stop_token_ids"] == [32, 34]


def test_build_sampling_params_forwards_sampling_options_for_openai_requests():
    handler = _new_decode_handler(use_sglang_tokenizer=True)

    sampling_params = handler._build_sampling_params(
        {
            "presence_penalty": 0.1,
            "frequency_penalty": 0.2,
            "repetition_penalty": 1.05,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 40,
            "min_p": 0.01,
            "logit_bias": {"18": -10.0},
            "seed": 1234,
            "watermarking": True,
            "max_tokens": 8,
        }
    )

    assert sampling_params["presence_penalty"] == 0.1
    assert sampling_params["frequency_penalty"] == 0.2
    assert sampling_params["repetition_penalty"] == 1.05
    assert sampling_params["temperature"] == 1.0
    assert sampling_params["top_p"] == 0.95
    assert sampling_params["top_k"] == 40
    assert sampling_params["min_p"] == 0.01
    assert sampling_params["logit_bias"] == {"18": -10.0}
    assert sampling_params["sampling_seed"] == 1234
    assert sampling_params["watermark"] == {"enabled": True}
    assert "seed" not in sampling_params


class TestMultimodalGuard:
    """Tests for multimodal guard when frontend extraction is missing."""

    @pytest.mark.multimodal
    def test_rejects_multimodal_cache_uuid(self):
        with pytest.raises(ValueError, match="supported only by the vLLM backend"):
            raise_if_unextracted_multimodal(
                {
                    "token_ids": [10, 20, 30],
                    "multi_modal_uuids": {"image_url": ["cached-image"]},
                }
            )

    @pytest.mark.parametrize(
        "engine, consumes_media",
        [
            (
                SimpleNamespace(
                    tokenizer_manager=SimpleNamespace(
                        model_config=SimpleNamespace(is_multimodal=False)
                    )
                ),
                False,
            ),
            (
                SimpleNamespace(
                    tokenizer_manager=SimpleNamespace(
                        model_config=SimpleNamespace(is_multimodal=True)
                    )
                ),
                True,
            ),
            (SimpleNamespace(), True),
            (None, True),
        ],
        ids=["text_only", "multimodal", "no_model_config", "no_engine"],
    )
    def test_engine_consumes_media(self, engine, consumes_media):
        assert engine_consumes_media(engine) is consumes_media

    @pytest.mark.parametrize(
        "media_request",
        [
            {
                "token_ids": [1, 2, 3],
                "multi_modal_data": {
                    "image_url": [{"Url": "https://example.com/a.jpg"}]
                },
            },
            {
                "token_ids": [1, 2, 3],
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": "https://example.com/a.jpg"},
                            }
                        ],
                    }
                ],
            },
        ],
        ids=["extracted", "raw_message"],
    )
    def test_rejects_media_the_engine_does_not_consume(self, media_request):
        with pytest.raises(InvalidArgument, match="does not accept image input"):
            reject_unconsumed_media(media_request, consumes_media=False)

    def test_allows_media_the_engine_consumes(self):
        reject_unconsumed_media(
            {
                "token_ids": [1, 2, 3],
                "multi_modal_data": {
                    "image_url": [{"Url": "https://example.com/a.jpg"}]
                },
            },
            consumes_media=True,
        )

    def test_allows_text_and_empty_media_lists(self):
        reject_unconsumed_media(
            {"token_ids": [1, 2, 3], "multi_modal_data": {"image_url": []}},
            consumes_media=False,
        )


def test_build_logprob_kwargs_allows_chosen_token_logprobs():
    kwargs = DecodeWorkerHandler._build_logprob_kwargs(
        {"output_options": {"logprobs": 0}}
    )

    assert kwargs == {"return_logprob": True, "top_logprobs_num": 0}


def test_build_logprob_kwargs_allows_top_logprobs_by_default():
    kwargs = DecodeWorkerHandler._build_logprob_kwargs(
        {"output_options": {"logprobs": 2}}
    )

    assert kwargs == {"return_logprob": True, "top_logprobs_num": 2}


def test_extract_logprobs_formats_top_tokens_as_token_ids():
    log_probs, top_logprobs = DecodeWorkerHandler._extract_logprobs(
        {
            "output_token_logprobs": [(-0.1, 101, "a")],
            "output_top_logprobs": [[(-0.1, 101, "a"), (-0.2, 102, "b")]],
        },
        return_tokens_as_token_ids=True,
    )

    assert log_probs == [-0.1]
    assert top_logprobs == [
        [
            {"rank": 1, "token_id": 101, "token": "token_id:101", "logprob": -0.1},
            {"rank": 2, "token_id": 102, "token": "token_id:102", "logprob": -0.2},
        ]
    ]


def test_metadata_uploader_parses_extra_args_nvext():
    uploader = MetadataUploader.from_backend_request(
        {
            "extra_args": {
                "nvext": {
                    "metadata_upload": {
                        "url": "s3://bucket/root/rollouts",
                    }
                }
            }
        }
    )

    assert uploader is not None
    assert uploader.url == "s3://bucket/root/rollouts"

    uploader = MetadataUploader.from_backend_request(
        {"nvext": {"metadata_upload": {"url": "s3://bucket/root/rollouts"}}}
    )
    assert uploader is not None


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({}, "metadata_upload.url is required"),
        ({"url": ""}, "metadata_upload.url must not be empty"),
        ({"url": 1}, "metadata_upload.url must be a string"),
        ("invalid", "metadata_upload must be an object"),
        (
            {"url": "s3://bucket/root/rollouts", "format": "json"},
            "metadata_upload.format is not supported",
        ),
    ],
)
def test_metadata_uploader_rejects_invalid_settings(settings, message):
    with pytest.raises(ValueError, match=message):
        MetadataUploader.from_backend_request({"nvext": {"metadata_upload": settings}})


def test_nvext_extra_field_requested_supports_raw_and_preprocessed_shapes():
    assert _nvext_extra_field_requested(
        {"nvext": {"extra_fields": ["stop_reason"]}}, "stop_reason"
    )
    assert _nvext_extra_field_requested(
        {"extra_args": {"nvext": {"extra_fields": ["stop_reason"]}}},
        "stop_reason",
    )
    assert not _nvext_extra_field_requested(
        {"extra_args": {"nvext": {"extra_fields": ["engine_data"]}}},
        "stop_reason",
    )


def test_metadata_upload_requires_enable_rl():
    request = {
        "extra_args": {
            "nvext": {"metadata_upload": {"url": "s3://bucket/root/rollouts/run-1"}}
        }
    }

    assert _new_decode_handler()._metadata_uploader_from_request(request) is None

    uploader = _new_decode_handler(enable_rl=True)._metadata_uploader_from_request(
        request
    )
    assert uploader is not None
    assert uploader.url == "s3://bucket/root/rollouts/run-1"


@pytest.mark.asyncio
async def test_metadata_upload_normalizes_tensor_values(tmp_path):
    torch = pytest.importorskip("torch")
    uploader = MetadataUploader(url=(tmp_path / "metadata/tensors").as_uri())
    tensor = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)

    await uploader.upload_choice(0, {"router_tensor": tensor})

    payload = _read_zstd_payload(tmp_path / "metadata/tensors/choice_0.msgpack.zst")
    uploaded_tensor = payload["metadata"]["router_tensor"]
    assert uploaded_tensor["type"] == "tensor"
    assert uploaded_tensor["dtype"] == "int32"
    assert uploaded_tensor["shape"] == [2, 2]
    assert uploaded_tensor["data"] == tensor.numpy().tobytes()

    bfloat_tensor = torch.tensor([1, 2], dtype=torch.bfloat16)
    await uploader.upload_choice(1, {"router_tensor": bfloat_tensor})

    payload = _read_zstd_payload(tmp_path / "metadata/tensors/choice_1.msgpack.zst")
    uploaded_tensor = payload["metadata"]["router_tensor"]
    assert uploaded_tensor["dtype"] == "bfloat16"
    assert uploaded_tensor["shape"] == [2]
    assert uploaded_tensor["data"] == bfloat_tensor.view(torch.uint8).numpy().tobytes()


@pytest.mark.asyncio
async def test_metadata_upload_normalizes_numpy_values(tmp_path):
    np = pytest.importorskip("numpy")
    uploader = MetadataUploader(url=(tmp_path / "metadata/arrays").as_uri())
    array = np.array([[1.5, 2.5], [3.5, 4.5]], dtype=np.float32)

    await uploader.upload_choice(0, {"scores": array[:, ::-1]})

    payload = _read_zstd_payload(tmp_path / "metadata/arrays/choice_0.msgpack.zst")
    uploaded_array = payload["metadata"]["scores"]
    expected = np.ascontiguousarray(array[:, ::-1])
    assert uploaded_array["type"] == "ndarray"
    assert uploaded_array["dtype"] == "float32"
    assert uploaded_array["shape"] == [2, 2]
    assert uploaded_array["data"] == expected.tobytes()


@pytest.mark.asyncio
async def test_process_token_stream_treats_completion_usage_as_optional():
    handler = _new_decode_handler()

    chunks = await _collect(
        handler._process_token_stream(
            _stream(
                [
                    {
                        "index": 0,
                        "output_ids": [],
                        "meta_info": {
                            "id": "request-1",
                            "finish_reason": {"type": "stop"},
                        },
                    },
                    {
                        "index": 1,
                        "output_ids": [],
                        "meta_info": {
                            "id": "request-1",
                            "finish_reason": {"type": "stop"},
                            "prompt_tokens": 2,
                            "completion_tokens": 3,
                        },
                    },
                ]
            ),
            _Context(),
        )
    )

    assert chunks == [
        {"index": 0, "finish_reason": "stop", "token_ids": []},
        {
            "index": 1,
            "finish_reason": "stop",
            "token_ids": [],
            "completion_usage": {
                "prompt_tokens": 2,
                "completion_tokens": 3,
                "total_tokens": 5,
            },
            "engine_data": {"kv_cache_hit": {"prompt_tokens": 2, "reused_tokens": 0}},
        },
    ]


def test_kv_cache_hit_engine_data_uses_cached_tokens():
    assert _kv_cache_hit_engine_data({"prompt_tokens": 4, "cached_tokens": 3}) == {
        "prompt_tokens": 4,
        "reused_tokens": 3,
    }


def test_kv_cache_hit_engine_data_defaults_null_cached_tokens_to_zero():
    assert _kv_cache_hit_engine_data({"prompt_tokens": 4, "cached_tokens": None}) == {
        "prompt_tokens": 4,
        "reused_tokens": 0,
    }


@pytest.mark.parametrize(
    "meta_info", [{}, {"cached_tokens": 3}, {"prompt_tokens": None, "cached_tokens": 3}]
)
def test_kv_cache_hit_engine_data_omits_missing_prompt_tokens(meta_info):
    assert _kv_cache_hit_engine_data(meta_info) == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("serving_mode", "reports"),
    [(DisaggregationMode.AGGREGATED, True), (DisaggregationMode.DECODE, False)],
)
async def test_process_token_stream_reports_kv_cache_hit_on_final_chunk_only(
    serving_mode, reports
):
    handler = _new_decode_handler(serving_mode=serving_mode)
    final_meta_info = {
        "id": "sglang-1",
        "finish_reason": {"type": "stop"},
        "prompt_tokens": 4,
        "completion_tokens": 2,
        "cached_tokens": 3,
    }

    chunks = await _collect(
        handler._process_token_stream(
            _stream(
                [
                    {
                        "index": 0,
                        "output_ids": [101],
                        "meta_info": {
                            "id": "sglang-1",
                            "finish_reason": None,
                            "prompt_tokens": 4,
                            "cached_tokens": 3,
                        },
                    },
                    {"index": 0, "output_ids": [102], "meta_info": final_meta_info},
                ]
            ),
            _Context(),
        )
    )

    assert len(chunks) == 2
    assert "kv_cache_hit" not in chunks[0].get("engine_data", {})
    # Disaggregated decode would only echo the prefill worker's hit.
    expected = {"prompt_tokens": 4, "reused_tokens": 3} if reports else None
    assert chunks[1].get("engine_data", {}).get("kv_cache_hit") == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("serving_mode", "reports"),
    [(DisaggregationMode.AGGREGATED, True), (DisaggregationMode.DECODE, False)],
)
async def test_native_generate_stream_reports_kv_cache_hit_on_final_chunk(
    serving_mode, reports
):
    responses = [
        {"output_ids": [101], "meta_info": {"id": "request-1", "prompt_tokens": 4}},
        {
            "output_ids": [102],
            "meta_info": {
                "id": "request-1",
                "finish_reason": {"type": "stop"},
                "prompt_tokens": 4,
                "cached_tokens": 3,
            },
        },
    ]

    chunks = await _collect(
        _new_decode_handler(serving_mode=serving_mode)._process_native_generate_stream(
            _stream(
                [
                    {"token_ids": [], "engine_data": {"sglang_response": response}}
                    for response in responses
                ]
            ),
            _Context(),
        )
    )

    assert chunks[0]["engine_data"] == {"sglang_response": responses[0]}
    expected = {"sglang_response": responses[1]}
    if reports:
        expected["kv_cache_hit"] = {"prompt_tokens": 4, "reused_tokens": 3}
    assert chunks[1]["engine_data"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("missing_field", ["prompt_tokens", "completion_tokens"])
async def test_process_token_stream_waits_for_complete_usage_metadata(missing_field):
    handler = _new_decode_handler()
    complete_meta = {
        "id": "cache-usage-request",
        "finish_reason": None,
        "prompt_tokens": 3,
        "completion_tokens": 2,
        "cached_tokens": 2,
    }
    incomplete_meta = dict(complete_meta)
    del incomplete_meta[missing_field]

    chunks = await _collect(
        handler._process_token_stream(
            _stream(
                [
                    {"output_ids": [101], "meta_info": incomplete_meta},
                    {"output_ids": [102], "meta_info": complete_meta},
                ]
            ),
            _Context(),
        )
    )

    assert "completion_usage" not in chunks[0]
    assert "finish_reason" not in chunks[1]
    assert chunks[1]["completion_usage"]["prompt_tokens_details"] == {
        "cached_tokens": 2
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("has_reasoning", [True, False])
async def test_process_token_stream_reports_metadata_changes_per_choice(has_reasoning):
    handler = _new_decode_handler()
    responses = [
        {
            "index": index,
            "output_ids": [] if reason else [101],
            "meta_info": {
                "id": "cache-usage-request",
                "finish_reason": reason,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "cached_tokens": cached_tokens,
                "reasoning_tokens": (
                    ({0: 4, 1: 8}[index] if reason else 1) if has_reasoning else 0
                ),
            },
        }
        for index, prompt_tokens, completion_tokens, cached_tokens, reason in [
            (0, 3, 1, None, None),
            (1, 3, 1, None, None),
            (0, 3, 2, 0, None),
            (1, 3, 2, None, None),
            (0, 4, 3, 0, None),
            (0, 4, 4, 2, None),
            (0, 4, 5, 2, None),
            (1, 3, 2, None, {"type": "stop"}),
            (0, 4, 5, 2, {"type": "stop"}),
        ]
    ]

    chunks = await _collect(
        handler._process_token_stream(_stream(responses), _Context(), num_choices=2)
    )

    assert ["completion_usage" in chunk for chunk in chunks] == [
        True,
        True,
        True,
        False,
        True,
        True,
        False,
        True,
        True,
    ]
    assert chunks[2]["completion_usage"]["prompt_tokens_details"] == {
        "cached_tokens": 0
    }
    assert chunks[4]["completion_usage"]["prompt_tokens"] == 4
    assert chunks[5]["completion_usage"]["prompt_tokens_details"] == {
        "cached_tokens": 2
    }
    assert "prompt_tokens_details" not in chunks[0]["completion_usage"]
    assert chunks[-2]["completion_usage"]["completion_tokens"] == 2
    assert all(
        "completion_tokens_details" not in chunk.get("completion_usage", {})
        for chunk in chunks[:-1]
    )
    assert chunks[-1]["completion_usage"]["completion_tokens"] == 7
    assert chunks[-1]["completion_usage"]["total_tokens"] == 11
    if has_reasoning:
        assert chunks[-1]["completion_usage"]["completion_tokens_details"] == {
            "reasoning_tokens": 6
        }
    else:
        assert "completion_tokens_details" not in chunks[-1]["completion_usage"]


@pytest.mark.asyncio
async def test_process_token_stream_preserves_cache_usage_before_metadata_clear():
    handler = _new_decode_handler()
    uploader = SimpleNamespace(upload_choice=AsyncMock())
    metadata = [
        {
            "id": "cache-usage-request",
            "finish_reason": reason,
            "prompt_tokens": 3,
            "completion_tokens": index + 1,
            "cached_tokens": 2,
        }
        for index, reason in enumerate([None, None, {"type": "stop"}])
    ]

    chunks = await _collect(
        handler._process_token_stream(
            _stream(
                [
                    {"output_ids": [101 + index], "meta_info": meta}
                    for index, meta in enumerate(metadata)
                ]
            ),
            _Context(),
            metadata_uploader=uploader,
        )
    )

    assert metadata == [{}, {}, {}]
    assert "completion_usage" not in chunks[1]
    assert all(
        chunk["completion_usage"]["prompt_tokens_details"] == {"cached_tokens": 2}
        for chunk in (chunks[0], chunks[-1])
    )
    uploader.upload_choice.assert_awaited_once()


@pytest.mark.asyncio
async def test_disagg_decode_drops_prompt_ids_once_dispatched():
    handler = _new_decode_handler(serving_mode=DisaggregationMode.DECODE)
    handler._enable_frontend_decoding = False
    handler._mm_hashes_supported = False
    handler._engine_supports_priority = False
    handler._routed_experts_kwargs = {}
    handler.enable_trace = False
    input_params = []

    def get_input_param(request):
        input_params.append({"input_ids": request["token_ids"]})
        return input_params[-1]

    handler._get_input_param = get_input_param
    handler._resolve_lora = lambda request: None

    state_at_first_output = []

    async def output():
        state_at_first_output.append(("token_ids" in request, dict(input_params[-1])))
        yield {
            "output_ids": [68],
            "meta_info": {"id": "r", "finish_reason": {"type": "stop"}},
        }

    handler.engine = SimpleNamespace(async_generate=AsyncMock(return_value=output()))
    context = SimpleNamespace(
        id=lambda: "request-id",
        trace_id="trace-id",
        is_stopped=lambda: False,
        notify_first_token=lambda: None,
    )
    prompt = [1, 17]
    request = {
        "token_ids": prompt,
        "stop_conditions": {"max_tokens": 1},
        "bootstrap_info": {
            "bootstrap_host": "prefill.invalid",
            "bootstrap_port": 1234,
            "bootstrap_room": 123,
        },
    }

    chunks = await _collect(handler.generate(request, context))

    assert [chunk["token_ids"] for chunk in chunks] == [[68]]
    assert handler.engine.async_generate.await_args.kwargs["input_ids"] is prompt
    assert state_at_first_output == [(False, {})]


@pytest.mark.asyncio
async def test_native_disagg_decode_drops_prompt_ids_once_dispatched():
    handler = _new_decode_handler(serving_mode=DisaggregationMode.DECODE)
    handler._engine_supports_priority = False
    handler.enable_trace = False
    input_params = []

    def get_input_param(request):
        input_params.append({"input_ids": request["token_ids"]})
        return input_params[-1]

    handler._get_input_param = get_input_param
    handler._resolve_lora = lambda request: None
    prompt = [1, 17]
    request = {
        "token_ids": prompt,
        "extra_args": {"sglang_tito": {"sampling_params": {"max_new_tokens": 1}}},
        "bootstrap_info": {
            "bootstrap_host": "prefill.invalid",
            "bootstrap_port": 1234,
            "bootstrap_room": 123,
        },
    }
    native_requests = []
    state_at_first_output = []

    class TokenizerManager:
        async def generate_request(self, native_request, request_context):
            native_requests.append(native_request)
            state_at_first_output.append(
                ("token_ids" in request, dict(input_params[-1]))
            )
            yield {
                "output_ids": [68],
                "meta_info": {"id": "r", "finish_reason": {"type": "stop"}},
            }

    handler.engine = SimpleNamespace(
        tokenizer_manager=TokenizerManager(), async_generate=AsyncMock()
    )

    chunks = await _collect(handler.generate(request, _Context()))

    assert [chunk["token_ids"] for chunk in chunks] == [[68]]
    assert [native.input_ids for native in native_requests] == [prompt]
    assert state_at_first_output == [(False, {})]
    handler.engine.async_generate.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode", [DisaggregationMode.AGGREGATED, DisaggregationMode.DECODE]
)
@pytest.mark.parametrize(
    "prompt_count,completion_count,expected_tokens",
    [
        (0, 3, {"17"}),
        (1, 3, {"17", "65"}),
        (3, 0, {"17", "65", "66", "67"}),
        (3, 1, {"17", "65", "66", "67"}),
        (3, 3, {"17", "65", "66", "67"}),
    ],
)
async def test_generate_limits_prompt_and_completion_logprobs_independently(
    monkeypatch, mode, prompt_count, completion_count, expected_tokens
):
    monkeypatch.setenv("DYN_SGL_ALLOW_TOP_LOGPROBS", "1")
    handler = _new_decode_handler(serving_mode=mode)
    handler._enable_frontend_decoding = False
    handler._mm_hashes_supported = False
    handler._mm_routing_labels_supported = False
    handler._engine_supports_priority = False
    handler._routed_experts_kwargs = {}
    handler.enable_trace = False
    handler._get_input_param = lambda request: {"input_ids": request["token_ids"]}
    handler._resolve_lora = lambda request: None
    alternatives = [(-0.1, 65, "A"), (-0.2, 66, "B"), (-0.3, 67, "C")]
    engine_chunks = [
        {
            "output_ids": [68],
            "meta_info": {
                "id": "sample-0",
                "finish_reason": None,
                "output_token_logprobs": [(-0.4, 68, "D")],
                "output_top_logprobs": [alternatives],
            },
        },
        {
            "output_ids": [69],
            "meta_info": {
                "id": "sample-0",
                "finish_reason": {"type": "length"},
                "input_token_logprobs": [(None, 1, None), (-0.5, 17, "p")],
                "input_top_logprobs": [None, alternatives],
                "output_token_logprobs": [(-0.5, 69, "E")],
                "output_top_logprobs": [alternatives],
            },
        },
    ]
    original_chunks = deepcopy(engine_chunks)
    handler.engine = SimpleNamespace(
        async_generate=AsyncMock(return_value=_stream(engine_chunks))
    )
    context = SimpleNamespace(
        id=lambda: "request-id",
        trace_id="trace-id",
        is_stopped=lambda: False,
        notify_first_token=lambda: None,
    )
    request = {
        "token_ids": [1, 17],
        "stop_conditions": {"max_tokens": 2},
        "output_options": {
            "prompt_logprobs": prompt_count,
            "logprobs": completion_count,
        },
        "bootstrap_info": {
            "bootstrap_host": "prefill.invalid",
            "bootstrap_port": 1234,
            "bootstrap_room": 123,
        },
    }

    chunks = await _collect(handler.generate(request, context))

    assert len(chunks) == 2
    kwargs = handler.engine.async_generate.await_args.kwargs
    assert kwargs["top_logprobs_num"] == max(prompt_count, completion_count)
    assert kwargs["logprob_start_len"] == 0
    prompt_logprobs = chunks[-1]["engine_data"]["prompt_logprobs"]
    assert prompt_logprobs[0] is None
    assert set(prompt_logprobs[1]) == expected_tokens
    assert prompt_logprobs[1]["17"] == {"logprob": -0.5, "decoded_token": "p"}
    assert [chunk["token_ids"] for chunk in chunks] == [[68], [69]]
    assert [chunk["log_probs"] for chunk in chunks] == [[-0.4], [-0.5]]
    for chunk in chunks:
        assert chunk["top_logprobs"] == [
            [
                {"rank": rank, "token_id": token_id, "token": token, "logprob": lp}
                for rank, (lp, token_id, token) in enumerate(
                    alternatives[:completion_count], start=1
                )
            ]
        ]
    assert engine_chunks == original_chunks


@pytest.mark.asyncio
async def test_process_token_stream_accepts_incremental_logprob_arrays():
    handler = _new_decode_handler()

    chunks = await _collect(
        handler._process_token_stream(
            _stream(
                [
                    {
                        "index": 0,
                        "output_ids": [101],
                        "text": "a",
                        "meta_info": {
                            "id": "request-1",
                            "finish_reason": None,
                            "output_token_logprobs": [(-0.1, 101, "")],
                            "output_top_logprobs": [
                                [
                                    (-0.1, 101, "a"),
                                    (-0.2, 201, "b"),
                                    (-0.3, 202, "c"),
                                    (-0.4, 203, "d"),
                                    (-0.5, 204, "e"),
                                ]
                            ],
                        },
                        "engine_data": {"native_chunk": 1},
                    },
                    {
                        "index": 0,
                        "output_ids": [102],
                        "text": "c",
                        "meta_info": {
                            "id": "request-1",
                            "finish_reason": None,
                            "output_token_logprobs": [(-0.3, 102, "")],
                            "output_top_logprobs": [
                                [
                                    (-0.3, 102, "c"),
                                    (-0.4, 301, "d"),
                                    (-0.5, 302, "e"),
                                    (-0.6, 303, "f"),
                                    (-0.7, 304, "g"),
                                ]
                            ],
                        },
                        "engine_data": {"native_chunk": 2},
                    },
                ]
            ),
            _Context(),
        )
    )

    assert [chunk["token_ids"] for chunk in chunks] == [[101], [102]]
    assert [chunk["log_probs"] for chunk in chunks] == [[-0.1], [-0.3]]
    assert [
        [len(position) for position in chunk["top_logprobs"]] for chunk in chunks
    ] == [[5], [5]]
    assert all("text" not in chunk for chunk in chunks)
    assert all("tokens" not in chunk for chunk in chunks)
    assert [chunk["engine_data"]["native_chunk"] for chunk in chunks] == [1, 2]


@pytest.mark.asyncio
async def test_process_token_stream_passes_through_encoded_routed_experts():
    """Preserve SGLang's base64 routed-experts payload without re-encoding."""
    handler = _new_decode_handler()

    chunks = await _collect(
        handler._process_token_stream(
            _stream(
                [
                    {
                        "index": 0,
                        "output_ids": [101],
                        "meta_info": {
                            "id": "request-1",
                            "finish_reason": None,
                            "routed_experts": "AQIDBA==",
                        },
                    }
                ]
            ),
            _Context(),
        )
    )

    assert chunks[0]["engine_data"]["routed_experts"] == "AQIDBA=="


@pytest.mark.asyncio
async def test_process_token_stream_uploads_large_metadata(tmp_path):
    handler = _new_decode_handler()
    uploader = MetadataUploader(
        url=(tmp_path / "metadata/rollout-7").as_uri(),
    )
    meta_info = {
        "id": "sglang-1",
        "finish_reason": {"type": "stop"},
        "output_token_logprobs": [(-0.1, 101, "a")],
        "output_top_logprobs": [[(-0.1, 101, "a"), (-0.2, 102, "b")]],
        "routed_experts": b"expert-bytes",
        "custom_router_state": {"step": 1, "scores": [0.25, 0.75]},
        "prompt_tokens": 2,
        "completion_tokens": 1,
        "cached_tokens": 0,
    }

    chunks = await _collect(
        handler._process_token_stream(
            _stream(
                [
                    {
                        "index": 0,
                        "output_ids": [101],
                        "meta_info": meta_info,
                    }
                ]
            ),
            _Context(),
            metadata_uploader=uploader,
        )
    )

    assert len(chunks) == 1
    chunk = chunks[0]
    assert "log_probs" not in chunk
    assert "top_logprobs" not in chunk
    assert "disaggregated_params" not in chunk
    assert chunk["engine_data"] == {
        "kv_cache_hit": {"prompt_tokens": 2, "reused_tokens": 0}
    }
    uploaded_path = tmp_path / "metadata/rollout-7/choice_0.msgpack.zst"

    payload = _read_zstd_payload(uploaded_path)
    assert payload["metadata"]["id"] == "sglang-1"
    assert payload["metadata"]["finish_reason"] == {"type": "stop"}
    assert payload["metadata"]["output_token_logprobs"] == [[-0.1, 101, "a"]]
    assert payload["metadata"]["output_top_logprobs"][0][1][1] == 102
    assert payload["metadata"]["routed_experts"] == b"expert-bytes"
    assert payload["metadata"]["custom_router_state"] == {
        "step": 1,
        "scores": [0.25, 0.75],
    }
    assert payload["metadata"]["prompt_tokens"] == 2
    assert meta_info == {}


@pytest.mark.asyncio
async def test_process_token_stream_uploads_only_final_meta_info(tmp_path):
    handler = _new_decode_handler()
    uploader = MetadataUploader(url=(tmp_path / "metadata/rollout-final").as_uri())
    first_meta_info = {
        "id": "sglang-1",
        "finish_reason": None,
        "output_token_logprobs": [(-0.1, 101, "a")],
        "custom_router_state": {"step": 1},
    }
    final_meta_info = {
        "id": "sglang-1",
        "finish_reason": {"type": "stop"},
        "output_token_logprobs": [(-0.1, 101, "a"), (-0.2, 102, "b")],
        "custom_router_state": {"step": 2},
        "prompt_tokens": 2,
        "completion_tokens": 2,
        "cached_tokens": 0,
    }

    chunks = await _collect(
        handler._process_token_stream(
            _stream(
                [
                    {"index": 0, "output_ids": [101], "meta_info": first_meta_info},
                    {"index": 0, "output_ids": [102], "meta_info": final_meta_info},
                ]
            ),
            _Context(),
            metadata_uploader=uploader,
        )
    )

    assert len(chunks) == 2
    assert "log_probs" not in chunks[0]
    assert "log_probs" not in chunks[1]
    payload = _read_zstd_payload(
        tmp_path / "metadata/rollout-final/choice_0.msgpack.zst"
    )
    assert payload["metadata"]["output_token_logprobs"] == [
        [-0.1, 101, "a"],
        [-0.2, 102, "b"],
    ]
    assert payload["metadata"]["custom_router_state"] == {"step": 2}
    assert first_meta_info == {}
    assert final_meta_info == {}


@pytest.mark.asyncio
async def test_process_token_stream_upload_failure_blocks_final_chunk(tmp_path):
    handler = _new_decode_handler()

    class FailingUploader(MetadataUploader):
        async def upload_choice(self, choice_index, metadata):
            raise RuntimeError("metadata upload failed")

    with pytest.raises(RuntimeError, match="metadata upload failed"):
        await _collect(
            handler._process_token_stream(
                _stream(
                    [
                        {
                            "index": 0,
                            "output_ids": [101],
                            "meta_info": {
                                "id": "sglang-1",
                                "finish_reason": {"type": "stop"},
                                "output_token_logprobs": [(-0.1, 101, "a")],
                                "prompt_tokens": 2,
                                "completion_tokens": 1,
                                "cached_tokens": 0,
                            },
                        }
                    ]
                ),
                _Context(),
                metadata_uploader=FailingUploader(
                    url=(tmp_path / "metadata/rollout-fail").as_uri(),
                ),
            )
        )


@pytest.mark.asyncio
async def test_process_text_stream_forwards_incremental_text_per_choice():
    handler = _new_decode_handler()

    chunks = await _collect(
        handler._process_text_stream(
            _stream(
                [
                    {
                        "index": 0,
                        "text": "He",
                        "meta_info": {"id": "request-1", "finish_reason": None},
                    },
                    {
                        "index": 1,
                        "text": "Go",
                        "meta_info": {"id": "request-1", "finish_reason": None},
                    },
                    {
                        "index": 0,
                        "text": "llo",
                        "meta_info": {"id": "request-1", "finish_reason": None},
                    },
                    {
                        "index": 1,
                        "text": "od",
                        "meta_info": {"id": "request-1", "finish_reason": None},
                    },
                ]
            ),
            _Context(),
        )
    )

    choices = [chunk["choices"][0] for chunk in chunks]
    assert [choice["index"] for choice in choices] == [0, 1, 0, 1]
    assert [choice["delta"]["content"] for choice in choices] == [
        "He",
        "Go",
        "llo",
        "od",
    ]
    assert [chunk["id"] for chunk in chunks] == ["public-request-id"] * 4


@pytest.mark.asyncio
async def test_process_text_stream_forwards_sglang_trimmed_stop_response():
    """SGLang trims display text but retains matched token IDs upstream."""
    handler = _new_decode_handler()

    chunks = await _collect(
        handler._process_text_stream(
            _stream(
                [
                    {
                        "index": 0,
                        "text": " delta",
                        "output_ids": [9477],
                        "meta_info": {"id": "request-1", "finish_reason": None},
                    },
                    {
                        "index": 0,
                        # Vanilla SGLang's default no_stop_trim=False response:
                        # the text is already trimmed while output_ids still
                        # include the three-token matched stop string.
                        "text": " epsilon",
                        "output_ids": [31204, 1147, 1915, 38997, 18526],
                        "meta_info": {
                            "id": "request-1",
                            "finish_reason": {
                                "type": "stop",
                                "matched": " zeta eta theta",
                            },
                        },
                    },
                ]
            ),
            _Context(),
            request={"stop": [" zeta eta theta"]},
        )
    )

    assert [chunk["choices"][0]["delta"]["content"] for chunk in chunks] == [
        " delta",
        " epsilon",
    ]
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"


@pytest.mark.asyncio
async def test_process_text_stream_notifies_for_empty_decoded_token():
    handler = _new_decode_handler()

    class Context(_Context):
        def __init__(self):
            self.notifications = 0

        def notify_first_token(self):
            self.notifications += 1

    context = Context()

    async def token_stream():
        yield {
            "output_ids": [101],
            "text": "",
            "meta_info": {"id": "request-1", "finish_reason": None},
        }
        assert context.notifications == 1
        yield {
            "output_ids": [102],
            "text": "a",
            "meta_info": {"id": "request-1", "finish_reason": None},
        }

    await _collect(handler._process_text_stream(token_stream(), context))

    assert context.notifications == 1


@pytest.mark.asyncio
async def test_process_text_stream_stop_reason_uses_response_nvext():
    handler = _new_decode_handler()

    chunks = await _collect(
        handler._process_text_stream(
            _stream(
                [
                    {
                        "index": 0,
                        "text": "Hello",
                        "meta_info": {
                            "id": "request-1",
                            "finish_reason": {"type": "stop", "matched": "END"},
                        },
                    }
                ]
            ),
            _Context(),
            request={"nvext": {"extra_fields": ["stop_reason"]}},
        )
    )

    assert "stop_reason" not in chunks[0]["choices"][0]
    assert chunks[0]["nvext"]["stop_reason"] == "END"


@pytest.mark.asyncio
async def test_process_text_stream_stop_reason_requires_nvext_extra_field():
    handler = _new_decode_handler()

    chunks = await _collect(
        handler._process_text_stream(
            _stream(
                [
                    {
                        "index": 0,
                        "text": "Hello",
                        "meta_info": {
                            "id": "request-1",
                            "finish_reason": {"type": "stop", "matched": "END"},
                        },
                    }
                ]
            ),
            _Context(),
        )
    )

    assert "stop_reason" not in chunks[0]["choices"][0]
    assert "nvext" not in chunks[0]


@pytest.mark.asyncio
async def test_process_text_stream_passes_through_encoded_routed_experts():
    handler = _new_decode_handler()

    chunks = await _collect(
        handler._process_text_stream(
            _stream(
                [
                    {
                        "index": 0,
                        "text": "Hello",
                        "meta_info": {
                            "id": "request-1",
                            "finish_reason": None,
                            "routed_experts": "AQIDBA==",
                        },
                    }
                ]
            ),
            _Context(),
            request={"nvext": {"extra_fields": ["routed_experts"]}},
        )
    )

    assert chunks[0]["nvext"]["routed_experts"] == "AQIDBA=="


@pytest.mark.asyncio
async def test_process_text_stream_uploads_routed_experts(tmp_path):
    handler = _new_decode_handler(use_sglang_tokenizer=True)
    uploader = MetadataUploader(url=(tmp_path / "metadata/rollout-8").as_uri())
    meta_info = {
        "id": "sglang-2",
        "finish_reason": {"type": "stop"},
        "routed_experts": "base64-experts",
    }

    chunks = await _collect(
        handler._process_text_stream(
            _stream(
                [
                    {
                        "index": 0,
                        "text": "Hello",
                        "meta_info": meta_info,
                    }
                ]
            ),
            _Context(),
            metadata_uploader=uploader,
        )
    )

    assert "nvext" not in chunks[0]
    payload = _read_zstd_payload(tmp_path / "metadata/rollout-8/choice_0.msgpack.zst")
    assert payload["metadata"]["id"] == "sglang-2"
    assert payload["metadata"]["finish_reason"] == {"type": "stop"}
    assert payload["metadata"]["routed_experts"] == "base64-experts"
    assert meta_info == {}


@pytest.mark.asyncio
async def test_process_token_stream_preserves_hidden_stop_token_but_not_reason():
    handler = _new_decode_handler()

    chunks = await _collect(
        handler._process_token_stream(
            _stream(
                [
                    {
                        "index": 0,
                        "output_ids": [128001],
                        "meta_info": {
                            "id": "request-1",
                            "finish_reason": {"type": "stop", "matched": 128001},
                            "prompt_tokens": 1,
                            "completion_tokens": 1,
                            "cached_tokens": None,
                        },
                    }
                ]
            ),
            _Context(),
            user_stop_token_ids={576},
        )
    )

    assert chunks[0]["token_ids"] == [128001]
    assert "stop_reason" not in chunks[0]


async def _collect(stream):
    return [item async for item in stream]


@pytest.mark.asyncio
@pytest.mark.parametrize("handler_type", [PrefillWorkerHandler, DecodeWorkerHandler])
@pytest.mark.parametrize(
    "payload",
    [
        {"sampling_options": {"n": 2}},
        {"n": 2},
        {"request": {"sampling_options": {"n": 2}}, "sampling_params": {"n": 1}},
        {"request": {}, "sampling_params": {"n": 2}},
        {"extra_args": {"sglang_tito": {"sampling_params": {"n": 2}}}},
        {"request": {"extra_args": {"sglang_tito": {"sampling_params": {"n": 2}}}}},
    ],
    ids=[
        "tokens",
        "openai",
        "wrapped-original",
        "wrapped-params",
        "native",
        "wrapped-native",
    ],
)
async def test_disagg_parallel_sampling_rejected_before_handoff(handler_type, payload):
    """Reject n greater than one before either disaggregated handler starts work."""
    handler = handler_type.__new__(handler_type)
    handler.serving_mode = DisaggregationMode.DECODE
    handler._first_token_source = None
    handler.engine = SimpleNamespace(async_generate=AsyncMock())
    handler._generate_bootstrap_room = Mock(return_value=123)
    handler._get_input_param = Mock(
        side_effect=AssertionError("input preparation ran before rejection")
    )
    handler.bootstrap_host = "prefill.invalid"
    handler.bootstrap_port = 1234
    context = SimpleNamespace(id=lambda: "request-id", trace_id="trace-id")
    original = deepcopy(payload)

    with pytest.raises(
        InvalidArgument, match="disaggregated serving supports only n=1"
    ):
        await anext(handler.generate(payload, context))

    handler.engine.async_generate.assert_not_awaited()
    handler._generate_bootstrap_room.assert_not_called()
    handler._get_input_param.assert_not_called()
    assert payload == original


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode,n", [(DisaggregationMode.AGGREGATED, 2), (DisaggregationMode.DECODE, 1)]
)
async def test_supported_sampling_reaches_engine(mode, n):
    """Allow aggregated parallel sampling and disaggregated single sampling."""
    handler = _new_decode_handler()
    handler.serving_mode = mode
    handler._enable_frontend_decoding = False
    handler._mm_hashes_supported = False
    handler._mm_routing_labels_supported = False
    handler._engine_supports_priority = False
    handler._routed_experts_kwargs = {}
    handler.enable_trace = False
    handler._get_input_param = lambda request: {"input_ids": [1, 2]}
    handler._resolve_lora = lambda request: None
    chunks = [
        {
            "index": index,
            "output_ids": [42],
            "meta_info": {"id": f"sample-{index}", "finish_reason": {"type": "length"}},
        }
        for index in range(n)
    ]
    handler.engine = SimpleNamespace(
        async_generate=AsyncMock(return_value=_stream(chunks))
    )
    context = SimpleNamespace(
        id=lambda: "request-id",
        trace_id="trace-id",
        is_stopped=lambda: False,
        notify_first_token=lambda: None,
    )
    request = {
        "sampling_options": {"n": n},
        "stop_conditions": {"max_tokens": 1},
        "bootstrap_info": {
            "bootstrap_host": "prefill.invalid",
            "bootstrap_port": 1234,
            "bootstrap_room": 123,
        },
    }

    outputs = [output async for output in handler.generate(request, context)]

    assert [output["index"] for output in outputs] == list(range(n))
    assert handler.engine.async_generate.await_args.kwargs["sampling_params"]["n"] == n
    assert all(output["finish_reason"] for output in outputs)


@pytest.mark.asyncio
@pytest.mark.parametrize("n", [1, 2])
async def test_parallel_sampling_omits_kv_cache_hit(n):
    """SGLang warms the prompt cache before n > 1 samples, so no sample reports."""
    handler = _new_decode_handler()
    handler._enable_frontend_decoding = False
    handler._mm_hashes_supported = False
    handler._mm_routing_labels_supported = False
    handler._engine_supports_priority = False
    handler._routed_experts_kwargs = {}
    handler.enable_trace = False
    handler._get_input_param = lambda request: {"input_ids": [1, 2]}
    handler._resolve_lora = lambda request: None
    chunks = [
        {
            "index": index,
            "output_ids": [42],
            "meta_info": {
                "id": f"sample-{index}",
                "finish_reason": {"type": "length"},
                "prompt_tokens": 2,
                "completion_tokens": 1,
                "cached_tokens": 1,
            },
        }
        for index in range(n)
    ]
    handler.engine = SimpleNamespace(
        async_generate=AsyncMock(return_value=_stream(chunks))
    )
    context = SimpleNamespace(
        id=lambda: "request-id",
        trace_id="trace-id",
        is_stopped=lambda: False,
        notify_first_token=lambda: None,
    )
    request = {"sampling_options": {"n": n}, "stop_conditions": {"max_tokens": 1}}

    outputs = [output async for output in handler.generate(request, context)]

    reports = [output.get("engine_data", {}).get("kv_cache_hit") for output in outputs]
    expected = {"prompt_tokens": 2, "reused_tokens": 1} if n == 1 else None
    assert reports == [expected] * n


def test_prefill_dp_rank_kwargs_follows_engine_signature():
    from dynamo.sglang._compat import prefill_dp_rank_kwargs

    class Engine:
        async def async_generate(
            self, *, bootstrap_room=None, disagg_prefill_dp_rank=None
        ):
            pass

    class OlderEngine:
        async def async_generate(self, *, bootstrap_room=None):
            pass

    assert prefill_dp_rank_kwargs(Engine(), 3) == {"disagg_prefill_dp_rank": 3}
    assert prefill_dp_rank_kwargs(Engine(), None) == {}
    assert prefill_dp_rank_kwargs(OlderEngine(), 3) == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("rank_kwarg", ["routed_dp_rank", "data_parallel_rank"])
@pytest.mark.parametrize("dp_rank", [None, 0, 1])
async def test_disagg_decode_passes_prefill_dp_rank_to_engine(rank_kwarg, dp_rank):
    handler = _new_decode_handler()
    handler.serving_mode = DisaggregationMode.DECODE
    handler._enable_frontend_decoding = False
    handler._mm_hashes_supported = False
    handler._mm_routing_labels_supported = False
    handler._engine_supports_priority = False
    handler._routed_experts_kwargs = {}
    handler.enable_trace = False
    handler._get_input_param = lambda request: {"input_ids": [1, 2]}
    handler._resolve_lora = lambda request: None
    chunk = {
        "index": 0,
        "output_ids": [42],
        "meta_info": {"id": "sample-0", "finish_reason": {"type": "length"}},
    }

    async def modern_generate(
        *, routed_dp_rank=None, disagg_prefill_dp_rank=None, **kwargs
    ):
        pass

    async def legacy_generate(
        *, data_parallel_rank=None, disagg_prefill_dp_rank=None, **kwargs
    ):
        pass

    generate = modern_generate if rank_kwarg == "routed_dp_rank" else legacy_generate
    handler.engine = SimpleNamespace(
        async_generate=create_autospec(generate, return_value=_stream([chunk]))
    )
    context = SimpleNamespace(
        id=lambda: "request-id",
        trace_id="trace-id",
        is_stopped=lambda: False,
        notify_first_token=lambda: None,
    )
    request = {
        "sampling_options": {"n": 1},
        "stop_conditions": {"max_tokens": 1},
        "routing": {"dp_rank": dp_rank, "prefill_dp_rank": 3},
        "bootstrap_info": {
            "bootstrap_host": "prefill.invalid",
            "bootstrap_port": 1234,
            "bootstrap_room": 23,
        },
    }
    [output async for output in handler.generate(request, context)]
    kwargs = handler.engine.async_generate.await_args.kwargs
    assert kwargs["disagg_prefill_dp_rank"] == 3
    routed_rank = {
        name: kwargs[name]
        for name in ("routed_dp_rank", "data_parallel_rank")
        if name in kwargs
    }
    assert routed_rank == ({} if dp_rank is None else {rank_kwarg: dp_rank})


def test_build_native_generate_request_forwards_prefill_dp_rank():
    native = build_native_generate_request(
        {"sampling_params": {"max_new_tokens": 1}},
        input_ids=[7, 8],
        request_id="internal-request-id",
        priority=None,
        bootstrap_host="prefill.internal",
        bootstrap_port=1234,
        bootstrap_room=23,
        routed_dp_rank=1,
        prefill_dp_rank=3,
    )
    assert native.disagg_prefill_dp_rank == 3
