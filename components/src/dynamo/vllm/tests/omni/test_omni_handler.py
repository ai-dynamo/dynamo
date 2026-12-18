# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import base64
import io
import logging
from contextlib import asynccontextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from dynamo.common.backend.health_check import build_raw_health_check_payload
from dynamo.common.lora.manager import LoRAInfo
from dynamo.health_check import HEALTH_CHECK_KEY
from dynamo.vllm.omni.image_edit import ImageEditLimits
from dynamo.vllm.tests.test_structured_output_validation import (
    native_validation_config as native_validation_config,
)

try:
    from PIL import Image
    from vllm.exceptions import VLLMNotFoundError, VLLMValidationError
    from vllm.sampling_params import RequestOutputKind, SamplingParams
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    import dynamo.common.http as dynamo_http
    from dynamo.common.http import (
        AiohttpClient,
        HttpConfigurationError,
        HttpError,
        HttpStatusError,
    )
    from dynamo.common.multimodal import ImageLoader
    from dynamo.common.protocols.audio_protocol import NvCreateAudioSpeechRequest
    from dynamo.common.protocols.image_protocol import NvCreateImageRequest
    from dynamo.common.protocols.video_protocol import NvCreateVideoRequest, VideoNvExt
    from dynamo.common.utils.output_modalities import RequestType
    from dynamo.llm.exceptions import HttpError as LlmHttpError
    from dynamo.llm.exceptions import InvalidArgument
    from dynamo.vllm.lora_state import LoRAState
    from dynamo.vllm.omni.audio_handler import AudioGenerationHandler
    from dynamo.vllm.omni.main import _register_lora_engine_routes
    from dynamo.vllm.omni.omni_handler import EngineInputs, OmniHandler
    from dynamo.vllm.omni.utils import (
        MAX_IMAGE_DIMENSION,
        build_original_prompt,
        image_generation_size_from_request,
        parse_omni_request,
        streaming_sampling_params,
    )
except ImportError:
    pytest.skip("vLLM omni dependencies not available", allow_module_level=True)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.gpu_0,
    pytest.mark.multimodal,
    pytest.mark.pre_merge,
]


def _live_context() -> MagicMock:
    """A request context whose client never disconnects."""
    context = MagicMock()
    context.async_killed_or_stopped = asyncio.Event().wait
    return context


_TEXT_MODALITY_ORDERS = (
    ("text", "audio"),
    ("audio", "text"),
    ("text", "image"),
    ("image", "text"),
    ("text", "video"),
    ("video", "text"),
)


def _json_schema_request(*, valid=True, streaming=False):
    return {
        "messages": [{"role": "user", "content": "Respond with JSON"}],
        "stream": streaming,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "schema": {
                    "type": "object",
                    "properties": {
                        "value": {"type": "string", "enum": ["ok"] if valid else []}
                    },
                    "required": ["value"],
                    "additionalProperties": False,
                },
            },
        },
    }


def _text_stage_config(**overrides):
    fields = dict(
        stage_id=0,
        stage_type="llm",
        is_comprehension=True,
        final_output=True,
        final_output_type="text",
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _make_handler(stage_types=("diffusion",)):
    with patch(
        "dynamo.vllm.omni.omni_handler.BaseOmniHandler.__init__", return_value=None
    ):
        handler = OmniHandler.__new__(OmniHandler)

    config = MagicMock()
    config.model = "test-model"
    config.served_model_name = None
    config.output_modalities = ["text"]
    config.default_video_fps = 16
    config.enable_lora = False  # Disable LoRA for tests unless explicitly set
    config.engine_args = SimpleNamespace(enable_lora=False)
    handler.config = config

    defaults = []
    for st in stage_types:
        if st == "diffusion":
            defaults.append(OmniDiffusionSamplingParams())
        else:
            llm_default = MagicMock(spec=SamplingParams)
            llm_default.clone.return_value = SamplingParams()
            defaults.append(llm_default)

    engine_client = MagicMock()
    engine_client.engine.od_config = SimpleNamespace(model_class_name=None)
    engine_client.default_sampling_params_list = defaults
    engine_client.engine.get_stage_metadata.side_effect = lambda i: SimpleNamespace(
        stage_type=stage_types[i]
    )
    handler.engine_client = engine_client

    # BaseOmniHandler.__init__ is mocked out in tests; recreate LoRA state attrs
    # expected by BaseWorkerHandler helpers called by OmniHandler.
    handler._lora_state = LoRAState()
    handler._paused = False
    handler._pause_lock = asyncio.Lock()
    handler.loaded_loras = handler._lora_state.loaded_loras
    handler._lora_load_locks = handler._lora_state.lora_load_locks
    handler._lora_load_locks_guard = handler._lora_state.lora_load_locks_guard
    handler._lora_capacity = None
    handler._lora_capacity_guard = (
        asyncio.Lock()
    )  # Shared capacity guard for concurrent loads
    handler._engine_loaded_loras = set()

    # Add attributes required by _resolve_lora_request() (called by _resolve_and_apply_lora)
    handler._served_model_name = config.served_model_name or config.model
    handler._served_model_aliases = tuple(
        getattr(config, "served_model_aliases", ()) or ()
    )
    handler.engine_args = SimpleNamespace(model=config.model)

    return handler


class TestHealthCanaries:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "output_modalities", _TEXT_MODALITY_ORDERS, ids=lambda modes: "-".join(modes)
    )
    async def test_json_schema_probe_uses_chat_completion(self, output_modalities):
        handler = _make_handler(stage_types=("llm",))
        modalities = list(output_modalities)
        handler.config.output_modalities = modalities
        handler.engine_client.stage_configs = [_text_stage_config()]
        handler.engine_client.check_health = AsyncMock()
        context = MagicMock()
        context.id.return_value = "schema-health-test"
        request = {**_json_schema_request(), HEALTH_CHECK_KEY: True}

        async def generate(raw, received_context, request_id):
            assert raw is request
            assert received_context is context
            assert request_id == "schema-health-test"
            yield {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}

        handler._generate_openai_mode = generate

        assert [chunk async for chunk in handler.generate(request, context)] == [{}]
        assert handler.engine_client.check_health.await_count == 2
        assert handler.config.output_modalities is modalities
        assert modalities == list(output_modalities)

    @pytest.mark.parametrize(
        "failure",
        [
            {"status": "failed", "error": "Media encoding failed"},
            {"choices": [{"finish_reason": "error"}]},
        ],
    )
    @pytest.mark.asyncio
    async def test_normal_formatter_error_does_not_count_as_success(self, failure):
        handler = _make_handler()
        context = MagicMock()
        context.id.return_value = "normal-request"
        finalized = []

        async def generate(*args):
            try:
                yield {"status": "in_progress"}
                yield failure
            finally:
                finalized.append(True)

        handler._generate_openai_mode = generate
        response = handler.generate({"prompt": "A teapot"}, context)
        assert await anext(response) == {"status": "in_progress"}
        with pytest.raises(RuntimeError, match="Omni generation failed"):
            await anext(response)
        assert finalized == [True]

    @pytest.mark.parametrize(
        "modality,chunks",
        [
            ("image", [{"status": "in_progress", "progress": 50}]),
            ("image", [{"created": 1, "data": []}]),
            ("image", [{"created": 1, "data": [{}]}]),
            ("image", [{"created": 1, "data": [{"b64_json": ""}]}]),
            ("audio", [{"status": "in_progress", "data": [{"b64_json": "audio"}]}]),
            ("video", [{"status": "completed", "data": []}]),
            (
                "text",
                [{"choices": [{"delta": {"content": "Hello"}, "finish_reason": None}]}],
            ),
        ],
        ids=[
            "progress-only",
            "empty-images",
            "missing-image",
            "empty-image",
            "unfinished-audio",
            "empty-video",
            "unfinished-text",
        ],
    )
    @pytest.mark.asyncio
    async def test_custom_probe_rejects_incomplete_output(self, modality, chunks):
        handler = _make_handler()
        handler.config.output_modalities = [modality]
        handler.engine_client.check_health = AsyncMock()
        context = MagicMock()
        context.id.return_value = "health-test"

        async def generate(*args):
            for chunk in chunks:
                yield chunk

        handler._generate_openai_mode = generate
        request = {
            HEALTH_CHECK_KEY: True,
            "prompt": "A teapot",
            "model": "test",
            "input": "Hello.",
        }
        with pytest.raises(RuntimeError, match="completed output"):
            async for _ in handler.generate(request, context):
                pytest.fail("Incomplete inference must not pass a health probe")

    @pytest.mark.asyncio
    async def test_custom_probe_timeout_closes_generator(self):
        handler = _make_handler()
        handler.engine_client.check_health = AsyncMock()
        context = MagicMock()
        context.id.return_value = "health-test"
        finalized = asyncio.Event()

        async def generate(*args):
            try:
                yield {"status": "in_progress"}
                await asyncio.Event().wait()
            finally:
                finalized.set()

        handler._generate_openai_mode = generate
        probe = handler.generate(
            {HEALTH_CHECK_KEY: True, "prompt": "A teapot"}, context
        )
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(anext(probe), timeout=0.05)
        assert finalized.is_set()

    @pytest.mark.parametrize("modality", ["image", "video", "audio", "text"])
    @pytest.mark.asyncio
    async def test_default_probe_checks_engine_without_parsing_media(
        self, monkeypatch, modality
    ):
        monkeypatch.delenv("DYN_HEALTH_CHECK_PAYLOAD", raising=False)
        handler = _make_handler()
        handler.config.output_modalities = [modality]
        handler.engine_client.check_health = AsyncMock()
        handler._generate_openai_mode = MagicMock()
        context = MagicMock()
        context.id.return_value = "health-test"

        response = [
            chunk
            async for chunk in handler.generate(
                build_raw_health_check_payload({}), context
            )
        ]

        assert response == [{}]
        handler.engine_client.check_health.assert_awaited_once_with()
        handler._generate_openai_mode.assert_not_called()

    @pytest.mark.asyncio
    async def test_dead_stage_probe_propagates_failure(self):
        handler = _make_handler()
        handler.engine_client.check_health = AsyncMock(
            side_effect=RuntimeError("Stage-0 has no live replica")
        )
        context = MagicMock()
        context.id.return_value = "health-test"

        with pytest.raises(RuntimeError, match="Stage-0 has no live replica"):
            async for _ in handler.generate({HEALTH_CHECK_KEY: True}, context):
                pytest.fail("A failed engine must not yield a successful probe")

    @pytest.mark.parametrize(
        "failure",
        [
            None,
            {"status": "failed", "error": "Stage-0 has no live replica"},
            {
                "choices": [
                    {
                        "delta": {"content": "Error: stage failed"},
                        "finish_reason": "error",
                    }
                ]
            },
        ],
        ids=["completed", "failed-media", "failed-chat"],
    )
    @pytest.mark.asyncio
    async def test_custom_probe_waits_for_completion(self, monkeypatch, failure):
        monkeypatch.setenv("DYN_HEALTH_CHECK_PAYLOAD", '{"input":"Hello."}')
        request = build_raw_health_check_payload({})
        handler = _make_handler()
        handler.config.output_modalities = ["audio"]
        handler.engine_client.check_health = AsyncMock()
        context = MagicMock()
        context.id.return_value = "health-test"
        consumed = []
        finalized = []

        async def generate(raw, received_context, request_id):
            assert raw == {"input": "Hello.", HEALTH_CHECK_KEY: True}
            assert received_context is context
            assert request_id == "health-test"
            try:
                yield {"status": "in_progress"}
                if failure is not None:
                    yield failure
                else:
                    yield {"status": "completed", "data": [{"b64_json": "audio"}]}
                consumed.append(True)
            finally:
                finalized.append(True)

        handler._generate_openai_mode = generate
        probe = handler.generate(request, context)
        if failure is not None:
            with pytest.raises(RuntimeError, match="health check failed"):
                await anext(probe)
        else:
            assert await anext(probe) == {}
            assert consumed == [True]
            with pytest.raises(StopAsyncIteration):
                await anext(probe)
        assert finalized == [True]

    @pytest.mark.asyncio
    async def test_empty_custom_probe_is_unhealthy(self):
        handler = _make_handler()
        handler.engine_client.check_health = AsyncMock()
        context = MagicMock()
        context.id.return_value = "health-test"

        async def generate(*args):
            for chunk in ():
                yield chunk

        handler._generate_openai_mode = generate
        with pytest.raises(RuntimeError, match="no completed output"):
            async for _ in handler.generate(
                {HEALTH_CHECK_KEY: True, "input": "Hello."}, context
            ):
                pytest.fail("An empty generation must not pass a custom probe")

    @pytest.mark.parametrize("failure", ["late-error", "stage-died"])
    @pytest.mark.asyncio
    async def test_completed_output_does_not_hide_later_failure(self, failure):
        handler = _make_handler()
        handler.config.output_modalities = ["image"]
        handler.engine_client.check_health = AsyncMock(
            side_effect=[None, RuntimeError("stage died")]
            if failure == "stage-died"
            else None
        )
        context = MagicMock()
        context.id.return_value = "health-test"

        async def generate(*args):
            yield {"data": [{"b64_json": "image"}]}
            if failure == "late-error":
                yield {"status": "failed", "error": "late error"}

        handler._generate_openai_mode = generate
        with pytest.raises(RuntimeError, match="late error|stage died"):
            async for _ in handler.generate(
                {HEALTH_CHECK_KEY: True, "prompt": "A teapot"}, context
            ):
                pytest.fail("A completed chunk must not hide a later failure")

    @pytest.mark.parametrize(
        "error,expected_type,code",
        [
            (RuntimeError("Stage-0 has no live replica"), RuntimeError, None),
            (ValueError("Stage-0 has no live replica"), ValueError, None),
            # A vLLM request error is not a ValueError, so the endpoint must
            # translate it or the bindings answer 500.
            (
                VLLMValidationError("prompt is longer than the maximum model length"),
                InvalidArgument,
                None,
            ),
            (VLLMNotFoundError("adapter not found"), LlmHttpError, 404),
        ],
        ids=["runtime_error", "value_error", "validation_400", "not_found_404"],
    )
    @pytest.mark.asyncio
    async def test_normal_generation_propagates_engine_failure(
        self, error, expected_type, code
    ):
        """A live request must still raise an engine failure after preloading,
        and a vLLM request error keeps its client status."""
        handler = _make_handler()
        handler.config.output_modalities = ["image"]
        context = _live_context()
        context.id.return_value = "image-request"

        async def fail_generation(**kwargs):
            raise error
            yield  # pragma: no cover

        @asynccontextmanager
        async def no_abort_monitor(*args):
            yield

        handler.engine_client.generate = fail_generation
        handler._abort_monitor = no_abort_monitor
        with pytest.raises(expected_type) as exc_info:
            async for _ in handler.generate({"prompt": "A teapot"}, context):
                pytest.fail("An engine failure must not count as successful activity")
        raised = exc_info.value
        assert raised is error or raised.__cause__ is error
        assert str(error) in str(raised)
        if code is not None:
            assert raised.code == code


def test_handler_passes_png_compression_to_formatter():
    config = SimpleNamespace(
        model="test-model",
        served_model_name=None,
        default_video_fps=16,
        image_png_compression_level=0,
    )
    handler = OmniHandler.__new__(OmniHandler)
    handler.engine_client = MagicMock()
    with (
        patch(
            "dynamo.vllm.omni.omni_handler.BaseOmniHandler.__init__", return_value=None
        ),
        patch("dynamo.vllm.omni.omni_handler.AudioGenerationHandler"),
        patch("dynamo.vllm.omni.omni_handler.OutputFormatter") as formatter,
    ):
        OmniHandler.__init__(
            handler, runtime=None, config=config, default_sampling_params={}
        )

    formatter.assert_called_once_with(
        model_name="test-model",
        media_fs=None,
        media_http_url=None,
        default_fps=16,
        image_png_compression_level=0,
    )


class TestEngineInputs:
    def test_defaults(self):
        """EngineInputs uses CHAT_COMPLETION, fps=0, and None optionals by default."""
        ei = EngineInputs(prompt={"prompt": "hello"})
        assert ei.request_type == RequestType.CHAT_COMPLETION
        assert ei.fps == 0
        assert ei.sampling_params_list is None
        assert ei.response_format is None
        assert ei.output_format is None
        assert ei.stream_audio is False


def test_streaming_sampling_params_preserves_request_overrides():
    engine_client = SimpleNamespace(
        default_sampling_params_list=[SamplingParams(temperature=0.1, max_tokens=8)]
    )
    requested = SamplingParams(temperature=0.7, max_tokens=42, top_p=0.8)

    result = streaming_sampling_params(engine_client, [requested])

    assert result[0].temperature == 0.7
    assert result[0].max_tokens == 42
    assert result[0].top_p == 0.8
    assert result[0].output_kind == RequestOutputKind.DELTA
    assert requested.output_kind == RequestOutputKind.CUMULATIVE


def test_streaming_sampling_params_preserves_explicit_empty_list():
    engine_client = SimpleNamespace(
        default_sampling_params_list=[SamplingParams(temperature=0.1)]
    )

    result = streaming_sampling_params(engine_client, [])

    assert result == []


def test_streaming_sampling_params_preserves_empty_engine_defaults():
    engine_client = SimpleNamespace(default_sampling_params_list=[])

    result = streaming_sampling_params(engine_client)

    assert result == []


class TestBuildEngineInputs:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("streaming", [False, True])
    @pytest.mark.parametrize("enum_values", [("ok",), ()], ids=["valid", "invalid"])
    async def test_json_schema_without_stage_metadata_rejected_before_engine_dispatch(
        self, streaming, enum_values
    ):
        handler = _make_handler(stage_types=("llm",))
        handler.engine_client.stage_configs = []
        context = _live_context()
        context.id.return_value = "json-schema-request"
        request = {
            "messages": [{"role": "user", "content": "Respond with JSON"}],
            "stream": streaming,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "answer",
                    "schema": {"type": "string", "enum": list(enum_values)},
                },
            },
        }

        with pytest.raises(InvalidArgument) as caught:
            _ = [chunk async for chunk in handler.generate(request, context)]

        assert str(caught.value) == (
            "response_format.type=json_schema is not supported by this "
            "Dynamo vLLM-Omni configuration"
        )
        handler.engine_client.generate.assert_not_called()

    @pytest.mark.asyncio
    async def test_json_schema_rejects_image_output_even_with_text_stage(self):
        handler = _make_handler(stage_types=("llm", "diffusion"))
        handler.config.output_modalities = ["image"]
        handler.engine_client.stage_configs = [
            _text_stage_config(),
            _text_stage_config(
                stage_id=1,
                stage_type="diffusion",
                is_comprehension=False,
                final_output_type="image",
            ),
        ]
        context = _live_context()
        context.id.return_value = "schema-image"

        with pytest.raises(InvalidArgument, match="not supported"):
            _ = [
                chunk
                async for chunk in handler.generate(_json_schema_request(), context)
            ]

        handler.engine_client.generate.assert_not_called()

    @pytest.mark.asyncio
    async def test_json_schema_rejects_additional_public_text_stage(self):
        handler = _make_handler(stage_types=("llm", "llm"))
        handler.engine_client.stage_configs = [
            _text_stage_config(),
            _text_stage_config(stage_id=1, is_comprehension=False),
        ]

        with pytest.raises(InvalidArgument, match="not supported"):
            await handler.build_engine_inputs(
                _json_schema_request(), RequestType.CHAT_COMPLETION
            )

        handler.engine_client.generate.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "failure,reason",
        [
            ("wrapper", "Invalid response_format"),
            ("conflict", "Invalid structured-output constraint"),
        ],
    )
    async def test_json_schema_admission_errors_are_client_errors(
        self, failure, reason
    ):
        from vllm.sampling_params import StructuredOutputsParams

        handler = _make_handler(stage_types=("llm",))
        handler.engine_client.stage_configs = [_text_stage_config()]
        handler.engine_client.default_sampling_params_list = [SamplingParams()]
        context = _live_context()
        context.id.return_value = "schema-wrapper"
        request = _json_schema_request()
        if failure == "wrapper":
            request["response_format"] = {"type": "json_schema"}
        else:
            handler.engine_client.default_sampling_params_list = [
                SamplingParams(structured_outputs=StructuredOutputsParams(regex="ok"))
            ]

        with pytest.raises(InvalidArgument, match=f"^{reason}$"):
            _ = [chunk async for chunk in handler.generate(request, context)]

        handler.engine_client.generate.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("skip_clone", [False, True])
    async def test_json_schema_preserves_defaults_and_other_stages(self, skip_clone):
        from vllm.sampling_params import StructuredOutputsParams
        from vllm_omni.config.stage_config import StageType

        handler = _make_handler(stage_types=("llm", "llm", "diffusion"))
        default_outputs = StructuredOutputsParams(json={"type": "integer"})
        text_default = SamplingParams(
            temperature=0.7,
            max_tokens=64,
            structured_outputs=default_outputs,
            skip_clone=skip_clone,
        )
        audio_default = SamplingParams(temperature=0.4, max_tokens=32)
        diffusion_default = OmniDiffusionSamplingParams(num_inference_steps=4)
        defaults = [text_default, audio_default, diffusion_default]
        handler.engine_client.default_sampling_params_list = defaults
        handler.engine_client.stage_configs = [
            _text_stage_config(stage_type=StageType.LLM),
            _text_stage_config(
                stage_id=1, is_comprehension=False, final_output_type="audio"
            ),
            _text_stage_config(
                stage_id=2,
                stage_type="diffusion",
                is_comprehension=False,
                final_output_type="image",
            ),
        ]
        request = _json_schema_request()
        first = await handler.build_engine_inputs(request, RequestType.CHAT_COMPLETION)
        second = await handler.build_engine_inputs(request, RequestType.CHAT_COMPLETION)
        ordinary = await handler.build_engine_inputs(
            {"messages": request["messages"]}, RequestType.CHAT_COMPLETION
        )

        first_params, first_audio, first_diffusion = first.sampling_params_list
        second_params = second.sampling_params_list[0]
        schema = request["response_format"]["json_schema"]["schema"]
        assert first_params.structured_outputs.json == schema
        assert second_params.structured_outputs.json == schema
        assert first_params.structured_outputs is not second_params.structured_outputs
        assert first_params.structured_outputs is not default_outputs
        assert first_params.temperature == 0.7
        assert first_params.max_tokens == 64
        first_params.structured_outputs._backend = "xgrammar"
        assert second_params.structured_outputs._backend is None
        assert default_outputs._backend is None
        assert default_outputs.json == {"type": "integer"}
        assert first_audio is not audio_default
        assert first_audio.temperature == 0.4
        assert first_audio.structured_outputs is None
        assert first_diffusion is not diffusion_default
        assert first_diffusion.num_inference_steps == 4
        assert ordinary.sampling_params_list is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("streaming", [False, True])
    @pytest.mark.parametrize("valid", [False, True], ids=["invalid", "valid"])
    @pytest.mark.parametrize(
        "output_modalities", _TEXT_MODALITY_ORDERS, ids=lambda modes: "-".join(modes)
    )
    async def test_json_schema_native_validation_at_engine_boundary(
        self, native_validation_config, streaming, valid, output_modalities
    ):
        from vllm.config import StructuredOutputsConfig

        model, tokenizer = native_validation_config
        handler = _make_handler(stage_types=("llm",))
        modalities = list(output_modalities)
        handler.config.output_modalities = modalities
        handler.engine_client.stage_configs = [_text_stage_config()]
        handler.engine_client.default_sampling_params_list = [SamplingParams()]
        handler._abort_monitor = lambda *args: nullcontext()
        received = []

        async def generate(**kwargs):
            assert kwargs["output_modalities"] == ["text"]
            params = kwargs["sampling_params_list"][0]
            received.append(params)
            params.verify(
                model, None, StructuredOutputsConfig(backend="xgrammar"), tokenizer
            )
            if False:
                yield None

        handler.engine_client.generate = generate
        context = _live_context()
        context.id.return_value = "json-schema-native"
        response = handler.generate(
            _json_schema_request(valid=valid, streaming=streaming), context
        )
        if valid:
            assert [chunk async for chunk in response] == []
        else:
            with pytest.raises(
                InvalidArgument,
                match="^Invalid JSON schema: enum array must not be empty$",
            ):
                _ = [chunk async for chunk in response]
        assert len(received) == 1
        assert received[0].output_kind == RequestOutputKind.DELTA
        assert handler.config.output_modalities is modalities
        assert modalities == list(output_modalities)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "output_modalities", _TEXT_MODALITY_ORDERS, ids=lambda modes: "-".join(modes)
    )
    async def test_json_schema_parse_omni_request_uses_text_modalities(
        self, output_modalities
    ):
        modalities = list(output_modalities)

        result = await parse_omni_request(
            _json_schema_request(), modalities, stage_config=_text_stage_config()
        )

        assert result["engine_inputs"] == "Respond with JSON"
        assert result["original_prompt"] == {"prompt": "Respond with JSON"}
        assert result["sampling_params_list"] is None
        assert modalities == list(output_modalities)

    @pytest.mark.asyncio
    async def test_chat_completion(self):
        """Chat request extracts text prompt with no sampling params."""
        handler = _make_handler()
        raw = {"messages": [{"role": "user", "content": "hello"}]}
        inputs = await handler.build_engine_inputs(raw, RequestType.CHAT_COMPLETION)
        assert inputs.request_type == RequestType.CHAT_COMPLETION
        assert inputs.prompt["prompt"] == "hello"
        assert inputs.sampling_params_list is None

    @pytest.mark.asyncio
    async def test_image_generation(self):
        """Image request parses prompt, size, and creates diffusion sampling params."""
        handler = _make_handler()
        req = NvCreateImageRequest(prompt="a cat", size="512x512")
        inputs = await handler.build_engine_inputs(req, RequestType.IMAGE_GENERATION)
        assert inputs.request_type == RequestType.IMAGE_GENERATION
        assert inputs.prompt["prompt"] == "a cat"
        assert inputs.prompt["modalities"] == ["image"]
        assert inputs.prompt["mm_processor_kwargs"] == {
            "target_h": 512,
            "target_w": 512,
        }
        assert len(inputs.sampling_params_list) == 1
        sp = inputs.sampling_params_list[0]
        assert sp.height == 512
        assert sp.width == 512

    @pytest.mark.asyncio
    async def test_image_generation_normalizes_output_format(self):
        handler = _make_handler()
        req = NvCreateImageRequest(prompt="a cat", size="512x512", output_format="JPEG")

        inputs = await handler.build_engine_inputs(req, RequestType.IMAGE_GENERATION)

        assert inputs.output_format == "jpeg"

    @pytest.mark.parametrize(
        ("request_overrides", "error"),
        [
            ({"output_format": "gif"}, "Unsupported output_format"),
            ({"quality": "high"}, "quality is not supported"),
            ({"background": "transparent"}, "background is not supported"),
        ],
    )
    @pytest.mark.asyncio
    async def test_image_generation_rejects_unsupported_image_options(
        self, request_overrides, error
    ):
        handler = _make_handler()
        req = NvCreateImageRequest(prompt="a cat", **request_overrides)

        with pytest.raises(ValueError, match=error):
            await handler.build_engine_inputs(req, RequestType.IMAGE_GENERATION)

    @pytest.mark.asyncio
    async def test_image_chat_completion_uses_multimodal_prompt(self):
        """Image chat requests must use vLLM-Omni multimodal preprocessing."""
        handler = _make_handler(stage_types=("llm", "diffusion"))
        handler.config.output_modalities = ["image"]
        raw = {
            "messages": [{"role": "user", "content": "a glass teapot"}],
            "extra_body": {"height": 768, "width": 512, "seed": 123},
        }

        inputs = await handler.build_engine_inputs(raw, RequestType.CHAT_COMPLETION)

        assert inputs.request_type == RequestType.CHAT_COMPLETION
        assert inputs.prompt["prompt"] == "a glass teapot"
        assert inputs.prompt["modalities"] == ["image"]
        assert inputs.prompt["mm_processor_kwargs"] == {
            "target_h": 768,
            "target_w": 512,
        }
        assert len(inputs.sampling_params_list) == 2
        sp = inputs.sampling_params_list[1]
        assert sp.height == 768
        assert sp.width == 512

    @pytest.mark.asyncio
    async def test_video_generation(self):
        """Video request parses prompt, size, seconds, and sets fps."""
        handler = _make_handler()
        req = NvCreateVideoRequest(
            prompt="a drone", model="test-model", size="832x480", seconds=2
        )
        inputs = await handler.build_engine_inputs(req, RequestType.VIDEO_GENERATION)
        assert inputs.request_type == RequestType.VIDEO_GENERATION
        assert inputs.prompt["prompt"] == "a drone"
        assert inputs.fps > 0
        assert inputs.response_format is None

    @pytest.mark.parametrize("response_format", ["b64_json", "url"])
    @pytest.mark.asyncio
    async def test_video_and_i2v_forward_response_format(self, response_format):
        """T2V and I2V share _engine_inputs_from_video; b64_json must not be dropped."""
        handler = _make_handler()
        req = NvCreateVideoRequest(
            prompt="a drone",
            model="test-model",
            size="832x480",
            response_format=response_format,
        )
        t2v = await handler.build_engine_inputs(req, RequestType.VIDEO_GENERATION)
        assert t2v.response_format == response_format

        img = Image.new("RGB", (64, 64), color="red")
        i2v = await handler.build_engine_inputs(
            req, RequestType.VIDEO_GENERATION, image=img
        )
        assert i2v.response_format == response_format

    @pytest.mark.asyncio
    async def test_video_generation_normalizes_mp4_output_format(self):
        handler = _make_handler()
        req = NvCreateVideoRequest(
            prompt="a drone", model="test-model", output_format="MP4"
        )

        inputs = await handler.build_engine_inputs(req, RequestType.VIDEO_GENERATION)

        assert inputs.output_format == "mp4"

    @pytest.mark.asyncio
    async def test_audio_generation_delegates_toaudio(self):
        """Audio request delegates to audio."""
        handler = _make_handler()
        expected = EngineInputs(
            prompt={"prompt": "Hello world"},
            request_type=RequestType.AUDIO_GENERATION,
        )

        seen = {}

        async def mock_engine_inputs(req, request_id=None):
            """Record the request id the handler forwarded to the audio handler."""
            seen["request_id"] = request_id
            return expected

        handler.audio = MagicMock()
        handler.audio.build_engine_inputs = mock_engine_inputs
        inputs = await handler.build_engine_inputs(
            NvCreateAudioSpeechRequest(input="Hello world"),
            RequestType.AUDIO_GENERATION,
            request_id="req-1",
        )
        assert inputs.request_type == RequestType.AUDIO_GENERATION
        assert inputs.prompt["prompt"] == "Hello world"
        # Audex binds its CFG pair id to the final request id.
        assert seen["request_id"] == "req-1"


def _cumulative_stage_params():
    """A stand-in for stage params that reach the engine asking for snapshots.

    Deliberately not a real ``SamplingParams``: the coercion in
    ``streaming_sampling_params`` would rewrite that to ``DELTA``, and no params
    type the pinned vLLM-Omni actually ships can carry ``CUMULATIVE`` past it
    (see ``utils.audio_output_is_cumulative``). So this pins the *branch* --
    that a cumulative answer de-duplicates rather than concatenates -- not a
    reachable deployment. The delta test below is the one guarding production.
    """
    return [SimpleNamespace(output_kind=RequestOutputKind.CUMULATIVE)]


class TestAggregatedAudioFollowsOutputKind:
    """Buffering must follow the output kind the engine was actually given.

    Under ``DELTA`` the output processor drains the audio it emits, so the
    payloads are disjoint pieces that must all be kept; under ``CUMULATIVE``
    every payload repeats the whole waveform decoded so far, so they must be
    de-duplicated to the longest. Reading the model's identity instead
    truncated Audex — whose stages are coerced to ``DELTA`` — to one 100 ms
    delta.
    """

    @staticmethod
    def _audio_output(samples):
        """One streamed audio stage output carrying the given samples."""
        import numpy as np

        return SimpleNamespace(
            final_output_type="audio",
            multimodal_output={
                "audio": np.asarray(samples, dtype=np.float32),
                "sr": 24000,
            },
        )

    async def _run(
        self,
        handler,
        stage_outputs,
        *,
        sampling_params_list=None,
        reuse_formatter=False,
        stream_audio=False,
    ):
        """Drive the handler over ``stage_outputs`` and collect the responses.

        Uses a real OutputFormatter so the buffering path under test is the
        production one; only the engine and the abort monitor are stubbed.
        ``sampling_params_list`` is what the request carries into the handler,
        so it goes through the same streaming coercion a real request does.
        ``reuse_formatter`` keeps the formatter from a previous call, so a
        second request runs against the state the first one left behind.
        """
        from contextlib import asynccontextmanager

        from dynamo.vllm.omni.output_formatter import OutputFormatter

        if not reuse_formatter:
            handler.output_formatter = OutputFormatter(model_name="test-model")

        async def fake_generate(**kwargs):
            """Replay the scripted stage outputs as the engine's stream."""
            for so in stage_outputs:
                yield so

        handler.engine_client.generate = fake_generate

        @asynccontextmanager
        async def no_abort_monitor(context, request_id):
            """Abort monitor that never fires."""
            yield None

        handler._abort_monitor = no_abort_monitor
        handler.config.output_modalities = ["audio"]
        handler.audio = MagicMock()
        handler.audio.build_engine_inputs = _AsyncReturn(
            EngineInputs(
                prompt={"prompt": "hi"},
                request_type=RequestType.AUDIO_GENERATION,
                sampling_params_list=sampling_params_list,
                stream_audio=stream_audio,
            )
        )

        return [
            c
            async for c in handler._generate_openai_mode(
                {"input": "hi"}, _live_context(), "req-1"
            )
        ]

    @staticmethod
    def _decode(chunk):
        """Read the response's base64 audio back as (samples, sample_rate)."""
        import base64
        import io

        import soundfile as sf

        return sf.read(io.BytesIO(base64.b64decode(chunk["data"][0]["b64_json"])))

    @pytest.mark.asyncio
    async def test_delta_payloads_are_all_concatenated(self):
        """Every delta must survive: the engine already drained what it emitted.

        This is the Audex shape — its code2wav stage never re-decodes left
        context — and the regression the keep-longest branch caused: the client
        used to receive only the longest single delta.
        """
        handler = _make_handler(stage_types=("llm",))
        chunks = await self._run(
            handler,
            [
                self._audio_output([]),  # streams can open with an empty payload
                self._audio_output([0.1] * 1200),
                self._audio_output([0.1] * 2400),
            ],
            sampling_params_list=[SamplingParams()],
        )

        assert len(chunks) == 1
        assert chunks[0]["status"] == "completed"
        audio, sr = self._decode(chunks[0])
        assert len(audio) == 3600
        assert sr == 24000

    @pytest.mark.asyncio
    async def test_cumulative_payloads_are_deduplicated(self):
        """Snapshots repeat the waveform, so concatenating them triples it."""
        handler = _make_handler(stage_types=("llm",))
        chunks = await self._run(
            handler,
            [
                self._audio_output([]),
                self._audio_output([0.1] * 1200),
                self._audio_output([0.1] * 2400),
            ],
            sampling_params_list=_cumulative_stage_params(),
        )

        assert len(chunks) == 1
        assert chunks[0]["status"] == "completed"
        audio, sr = self._decode(chunks[0])
        # The final snapshot verbatim: not the partial one, and not 3600 samples
        # of the snapshots concatenated.
        assert len(audio) == 2400
        assert sr == 24000

    @pytest.mark.asyncio
    async def test_no_audio_at_all_reports_failure(self):
        """Otherwise the client gets a valid but silent, header-only file."""
        handler = _make_handler()
        chunks = await self._run(handler, [self._audio_output([])])

        assert len(chunks) == 1
        assert chunks[0]["status"] == "failed"

    @pytest.mark.asyncio
    async def test_missing_audio_stage_output_reports_failure(self):
        """A buffered request must not end on an empty stream.

        A thinker-only stream yields no audio-typed output at all, so nothing
        is ever buffered and there is no payload to report per chunk.
        """
        handler = _make_handler()
        chunks = await self._run(
            handler, [SimpleNamespace(final_output_type="unknown")]
        )

        assert [c["status"] for c in chunks] == ["failed"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "stage_output",
        [
            pytest.param({"audio": [], "sr": 24000}, id="empty-audio"),
            pytest.param(None, id="no-audio-stage"),
        ],
    )
    async def test_streamed_request_without_audio_reports_failure(self, stage_output):
        """A streamed request must fail like a buffered one when no audio comes."""
        handler = _make_handler()
        outputs = (
            [self._audio_output(stage_output["audio"])]
            if stage_output is not None
            else [SimpleNamespace(final_output_type="unknown")]
        )
        chunks = await self._run(handler, outputs, stream_audio=True)

        assert [c["status"] for c in chunks] == ["failed"]
        assert chunks[0]["error"] == "No audio generated"

    @pytest.mark.asyncio
    async def test_streamed_audio_is_not_followed_by_failure(self):
        handler = _make_handler()
        chunks = await self._run(
            handler,
            [self._audio_output([]), self._audio_output([0.1] * 1200)],
            stream_audio=True,
        )

        assert [c["status"] for c in chunks] == ["completed"]

    @pytest.mark.asyncio
    async def test_audio_does_not_leak_into_the_next_request(self):
        """The formatter is shared across requests, so its audio must not be.

        Buffering lives in a per-request AudioAggregateState the handler
        creates, so a second request through the same formatter must answer
        with its own waveform only. Both requests run cumulative with the longer
        waveform first on purpose: that is the mode where keep-longest
        de-duplication would let the first request's audio win on length alone,
        so shared state would otherwise go unnoticed.
        """
        import numpy as np

        handler = _make_handler(stage_types=("llm",))
        cumulative = dict(sampling_params_list=_cumulative_stage_params())
        await self._run(handler, [self._audio_output([0.2] * 2400)], **cumulative)
        chunks = await self._run(
            handler,
            [self._audio_output([0.1] * 1200)],
            reuse_formatter=True,
            **cumulative,
        )

        assert len(chunks) == 1
        audio, _ = self._decode(chunks[0])
        assert len(audio) == 1200
        assert np.allclose(audio, 0.1, atol=1e-3)


class TestAggregatedTextStreamsDeltas:
    """Text chat must emit every delta the engine streams, whole.

    Text chat sends no ``sampling_params_list``, so vLLM-Omni's
    ``resolve_sampling_params_list`` coerces the stage defaults to ``DELTA``:
    each ``OmniRequestOutput.outputs[0].text`` is only the new text.
    """

    @staticmethod
    def _delta_steps():
        """Real DELTA text steps, shaped as vLLM-Omni's output processor emits them."""
        from vllm.outputs import CompletionOutput
        from vllm_omni.outputs import OmniRequestOutput

        steps = []
        cumulative_token_ids: list[int] = []
        for text, token_ids, finish_reason in (
            ("Hel", [1], None),
            ("lo", [2], None),
            (" world", [3, 4], "stop"),
        ):
            cumulative_token_ids = cumulative_token_ids + token_ids
            output = CompletionOutput(
                index=0,
                text=text,
                token_ids=token_ids,
                cumulative_logprob=None,
                logprobs=None,
                finish_reason=finish_reason,
            )
            # vLLM-Omni sets this on every step; token_ids holds only the delta.
            output.cumulative_token_ids = list(cumulative_token_ids)
            steps.append(
                OmniRequestOutput(
                    request_id="req-1",
                    final_output_type="text",
                    prompt_token_ids=[10, 20, 30],
                    outputs=[output],
                    finished=finish_reason is not None,
                )
            )
        return steps

    @pytest.mark.asyncio
    @pytest.mark.parametrize("schema_requested", [False, True])
    @pytest.mark.parametrize("streaming", [False, True])
    async def test_delta_text_is_emitted_whole(self, schema_requested, streaming):
        pytest.importorskip("vllm_omni.outputs")
        from vllm_omni.entrypoints.utils import coerce_param_message_types

        from dynamo.vllm.omni.output_formatter import OutputFormatter

        # The upstream behavior this handler relies on; if a pin stops
        # coercing, this fails instead of the stream silently changing kind.
        coerced = coerce_param_message_types([SamplingParams()], is_streaming=True)
        assert coerced[0].output_kind == RequestOutputKind.DELTA

        handler = _make_handler(stage_types=("llm",))
        handler.engine_client.stage_configs = [_text_stage_config()]
        handler.engine_client.default_sampling_params_list = [SamplingParams()]
        handler.output_formatter = OutputFormatter(model_name="test-model")
        generate_calls = []
        steps = self._delta_steps()

        async def fake_generate(**kwargs):
            """Replay the scripted DELTA steps as the engine's stream."""
            generate_calls.append(kwargs)
            for step in steps:
                yield step

        handler.engine_client.generate = fake_generate

        @asynccontextmanager
        async def no_abort_monitor(context, request_id):
            """Abort monitor that never fires."""
            yield None

        handler._abort_monitor = no_abort_monitor
        handler.config.output_modalities = ["text"]

        request = _json_schema_request(streaming=streaming)
        if not schema_requested:
            del request["response_format"]
        chunks = [
            c
            async for c in handler._generate_openai_mode(
                request,
                _live_context(),
                "req-1",
            )
        ]

        assert len(generate_calls) == 1
        if schema_requested:
            params = generate_calls[0]["sampling_params_list"][0]
            assert params.output_kind == RequestOutputKind.DELTA
            assert (
                params.structured_outputs.json
                == request["response_format"]["json_schema"]["schema"]
            )
        else:
            assert "sampling_params_list" not in generate_calls[0]
        assert len(chunks) == 3
        assert "".join(c["choices"][0]["delta"]["content"] for c in chunks) == (
            "Hello world"
        )
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
        assert chunks[-1]["usage"]["prompt_tokens"] == 3
        assert chunks[-1]["usage"]["completion_tokens"] == 4


class _AsyncReturn:
    """Awaitable stub that ignores its arguments and returns a fixed value."""

    def __init__(self, value):
        """Store the value every call resolves to."""
        self._value = value

    async def __call__(self, *args, **kwargs):
        """Return the fixed value, ignoring the arguments."""
        return self._value


class TestI2VEngineInputs:
    """Tests for image-to-video: multi_modal_data attachment, I2V nvext params, and protocol fields."""

    @pytest.mark.asyncio
    async def test_invalid_reference_preserves_http_status(self):
        handler = _make_handler()
        handler.config.output_modalities = ["video"]
        handler._image_loader = ImageLoader()
        request = {
            "model": "test-model",
            "prompt": "a car",
            "input_reference": "data:image/png;base64,bm90IGFuIGltYWdl",
        }

        with pytest.raises(HttpStatusError) as excinfo:
            async for _ in handler._generate_openai_mode(request, None, "req-1"):
                pytest.fail("Invalid reference must not yield a video response")

        assert excinfo.value.status == 415
        handler.engine_client.generate.assert_not_called()

    @pytest.mark.asyncio
    async def test_reference_value_error_is_sanitized(self, image_request_handler):
        """Do not expose loader details such as signed reference URLs."""
        handler = image_request_handler
        handler.config.output_modalities = ["video"]
        reference = "https://example.com/reference.png?signature=private"
        error = ValueError(f"Failed to load image: {reference}")
        handler._image_loader.load_image.side_effect = error
        request = {
            "model": "test-model",
            "prompt": "a car",
            "input_reference": reference,
        }

        with pytest.raises(InvalidArgument) as excinfo:
            async for _ in handler._generate_openai_mode(request, None, "req-1"):
                pytest.fail("Invalid reference must not yield a video response")

        assert str(excinfo.value) == "Failed to load input_reference"
        assert excinfo.value.__cause__ is error
        handler.engine_client.generate.assert_not_called()

    @pytest.mark.asyncio
    async def test_reference_exceeding_pixel_limit_rejected(
        self, image_request_handler, monkeypatch
    ):
        """Convert Pillow's pixel-limit failure to a client validation error."""
        handler = image_request_handler
        handler.config.output_modalities = ["video"]
        monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 16)
        with io.BytesIO() as buffer:
            Image.new("RGB", (8, 8)).save(buffer, format="PNG")
            encoded = base64.b64encode(buffer.getvalue()).decode()
        request = {
            "model": "test-model",
            "prompt": "a car",
            "input_reference": f"data:image/png;base64,{encoded}",
        }

        with pytest.raises(HttpStatusError) as excinfo:
            async for _ in handler._generate_openai_mode(request, None, "req-1"):
                pytest.fail("Invalid reference must not yield a video response")

        assert excinfo.value.status == 413
        assert excinfo.value.message == "Image exceeds the decoded pixel limit"
        assert isinstance(excinfo.value.__cause__, Image.DecompressionBombError)
        handler.engine_client.generate.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "error",
        [
            HttpConfigurationError("invalid proxy configuration"),
            RuntimeError("image decoder failed unexpectedly"),
        ],
    )
    async def test_reference_server_errors_are_preserved(self, error):
        """Let deployment and decoder failures propagate before engine admission."""
        handler = _make_handler()
        handler.config.output_modalities = ["video"]
        handler._image_loader = SimpleNamespace(load_image=AsyncMock(side_effect=error))
        request = {
            "model": "test-model",
            "prompt": "a car",
            "input_reference": "https://example.com/reference.png",
        }

        with pytest.raises(type(error)) as excinfo:
            async for _ in handler._generate_openai_mode(request, None, "req-1"):
                pytest.fail("Reference loading errors must not yield a video response")

        assert excinfo.value is error
        handler.engine_client.generate.assert_not_called()

    @pytest.mark.parametrize(
        "negative_prompt,with_image",
        [
            (None, False),
            ("", False),
            ("blurry", False),
            ("模糊 🛶", False),
            ("blurry", True),
        ],
    )
    def test_video_negative_prompt(self, negative_prompt, with_image):
        handler = _make_handler()
        req = NvCreateVideoRequest(
            prompt="a small boat",
            model="test-model",
            response_format="b64_json",
            nvext=VideoNvExt(negative_prompt=negative_prompt),
        )
        image = Image.new("RGB", (64, 64)) if with_image else None

        result = handler._engine_inputs_from_video(req, image=image)

        assert result.prompt["prompt"] == req.prompt
        if negative_prompt is None:
            assert "negative_prompt" not in result.prompt
        else:
            assert result.prompt["negative_prompt"] == negative_prompt
        if with_image:
            assert result.prompt["multi_modal_data"]["image"] is image
        else:
            assert "multi_modal_data" not in result.prompt
        assert result.request_type == RequestType.VIDEO_GENERATION
        assert result.response_format == "b64_json"

    @pytest.mark.asyncio
    async def test_t2v_no_multi_modal_data_and_i2v_attaches_image(self):
        """T2V has no multi_modal_data; I2V attaches image to prompt."""
        handler = _make_handler()
        req = NvCreateVideoRequest(
            prompt="a drone", model="test-model", size="832x480", seconds=2
        )

        # T2V: no image
        t2v = await handler.build_engine_inputs(req, RequestType.VIDEO_GENERATION)
        assert "multi_modal_data" not in t2v.prompt

        # I2V: image attached
        img = Image.new("RGB", (64, 64), color="red")
        i2v = await handler.build_engine_inputs(
            req, RequestType.VIDEO_GENERATION, image=img
        )
        assert i2v.prompt["multi_modal_data"]["image"] is img

    @pytest.mark.asyncio
    async def test_i2v_nvext_params_on_sampling_params(self):
        """boundary_ratio and guidance_scale_2 are forwarded to sampling params."""
        handler = _make_handler()
        req = NvCreateVideoRequest(
            prompt="bear",
            model="test-model",
            size="832x480",
            nvext=VideoNvExt(
                boundary_ratio=0.875, guidance_scale_2=1.0, num_inference_steps=40
            ),
        )
        result = await handler.build_engine_inputs(req, RequestType.VIDEO_GENERATION)
        sp = result.sampling_params_list[0]
        assert sp.boundary_ratio == 0.875
        assert sp.guidance_scale_2 == 1.0
        assert sp.num_inference_steps == 40

    @pytest.mark.asyncio
    async def test_video_preserves_each_stage_default_and_merges_passthrough(self):
        handler = _make_handler(stage_types=("diffusion", "diffusion"))
        (
            first_default,
            second_default,
        ) = handler.engine_client.default_sampling_params_list
        first_default.num_frames = 209
        first_default.seed = 7
        first_default.extra_args = {"stage": "first", "flow_shift": 11.0}
        second_default.num_frames = 243
        second_default.seed = 8
        second_default.extra_args = {"stage": "second", "flow_shift": 10.0}
        req = NvCreateVideoRequest(
            prompt="cat playing piano",
            model="video-model",
            nvext=VideoNvExt(num_inference_steps=50),
            extra_args={
                "media_passthrough": {
                    "task": "t2va",
                    "duration": 10.0,
                    "flow_shift": 12.0,
                    "audio_flow_shift": 3.0,
                }
            },
        )

        result = await handler.build_engine_inputs(req, RequestType.VIDEO_GENERATION)
        first, second = result.sampling_params_list

        assert (first.num_frames, first.seed) == (209, 7)
        assert (second.num_frames, second.seed) == (243, 8)
        assert first.extra_args == {
            "stage": "first",
            "flow_shift": 12.0,
            "task": "t2va",
            "duration": 10.0,
            "audio_flow_shift": 3.0,
        }
        assert second.extra_args == {
            "stage": "second",
            "flow_shift": 12.0,
            "task": "t2va",
            "duration": 10.0,
            "audio_flow_shift": 3.0,
        }
        assert first_default.extra_args == {"stage": "first", "flow_shift": 11.0}
        assert second_default.extra_args == {"stage": "second", "flow_shift": 10.0}

    @pytest.mark.asyncio
    async def test_video_passthrough_does_not_leak_between_requests(self):
        handler = _make_handler()
        first = NvCreateVideoRequest(
            prompt="first",
            model="video-model",
            extra_args={"media_passthrough": {"task": "t2va"}},
        )
        second = NvCreateVideoRequest(prompt="second", model="video-model")

        first_inputs = await handler.build_engine_inputs(
            first, RequestType.VIDEO_GENERATION
        )
        second_inputs = await handler.build_engine_inputs(
            second, RequestType.VIDEO_GENERATION
        )

        assert first_inputs.sampling_params_list[0].extra_args == {"task": "t2va"}
        assert second_inputs.sampling_params_list[0].extra_args == {}

    @pytest.mark.asyncio
    async def test_video_fps_only_preserves_model_num_frames(self):
        handler = _make_handler()
        model_defaults = handler.engine_client.default_sampling_params_list[0]
        model_defaults.num_frames = 33
        req = NvCreateVideoRequest(
            prompt="cat", model="video-model", nvext=VideoNvExt(fps=8)
        )

        result = await handler.build_engine_inputs(req, RequestType.VIDEO_GENERATION)
        sp = result.sampling_params_list[0]

        assert sp.num_frames == 33
        assert sp.fps == 8
        assert sp.frame_rate == 8.0

    @pytest.mark.asyncio
    async def test_explicit_video_fields_override_model_defaults(self):
        handler = _make_handler()
        model_defaults = handler.engine_client.default_sampling_params_list[0]
        model_defaults.width = 1024
        model_defaults.height = 576
        model_defaults.num_frames = 209
        model_defaults.fps = None
        model_defaults.seed = 7
        req = NvCreateVideoRequest(
            prompt="cat",
            model="video-model",
            size="448x256",
            seconds=10,
            nvext=VideoNvExt(fps=24, seed=42),
        )

        result = await handler.build_engine_inputs(req, RequestType.VIDEO_GENERATION)
        sp = result.sampling_params_list[0]

        assert (sp.width, sp.height) == (448, 256)
        assert sp.num_frames == 240
        assert sp.fps == 24
        assert sp.frame_rate == 24.0
        assert sp.seed == 42
        assert result.fps == 24

    @pytest.mark.parametrize("fps", [None, 8])
    @pytest.mark.asyncio
    async def test_video_uses_video_default_for_image_num_frames_sentinel(self, fps):
        handler = _make_handler()
        req = NvCreateVideoRequest(
            prompt="cat", model="video-model", nvext=VideoNvExt(fps=fps)
        )

        result = await handler.build_engine_inputs(req, RequestType.VIDEO_GENERATION)

        assert result.sampling_params_list[0].num_frames == 97

    @pytest.mark.asyncio
    async def test_video_resolves_fractional_frame_rate(self):
        handler = _make_handler()
        model_defaults = handler.engine_client.default_sampling_params_list[0]
        model_defaults.fps = 16
        model_defaults.frame_rate = 23.976
        req = NvCreateVideoRequest(prompt="cat", model="video-model", seconds=10)

        result = await handler.build_engine_inputs(req, RequestType.VIDEO_GENERATION)
        sp = result.sampling_params_list[0]

        assert sp.num_frames == 240
        assert isinstance(sp.num_frames, int)
        assert result.fps == 24

    @pytest.mark.asyncio
    async def test_video_rejection_by_the_model_propagates(self):
        """The shared request model rejects a non-positive fps, as the frontend
        does. The client gets InvalidArgument (a 400) that names the field and
        the rule, and not the rejected value, which str(ValidationError) would
        carry as input_value."""
        handler = _make_handler()
        handler.config.output_modalities = ["video"]
        request = {
            "prompt": "cat",
            "model": "video-model",
            "nvext": {"fps": 0},
        }

        with pytest.raises(InvalidArgument) as excinfo:
            async for _ in handler._generate_openai_mode(request, None, "req-1"):
                pass
        assert (
            str(excinfo.value)
            == "nvext.fps: Input should be greater than or equal to 1"
        )

    async def test_media_passthrough_reaches_sampling_params(self):
        """A top-level SDK extra_body field, nested by the frontend under
        extra_args["media_passthrough"], rides sampling params extra_args to
        the engine. Nothing is set on the sampling params by attribute name."""
        handler = _make_handler()
        req = NvCreateVideoRequest(
            prompt="a cat by the sea",
            model="test-model",
            size="832x480",
            extra_args={
                "media_passthrough": {
                    "backend_custom_knob": 0.5,
                    "denoise_strength": 0.8,
                }
            },
        )
        result = await handler.build_engine_inputs(req, RequestType.VIDEO_GENERATION)
        sp = result.sampling_params_list[0]
        assert sp.extra_args["backend_custom_knob"] == 0.5
        assert sp.extra_args["denoise_strength"] == 0.8

    @pytest.mark.parametrize(
        "bad_knob",
        [
            {"frame_interpolation_model_path": "attacker/repository"},
            {"guardrails": False},
            {"safety_checker": None},
            {"vae_checkpoint_url": "http://evil/x.pkl"},
        ],
    )
    async def test_media_passthrough_rejects_load_and_policy_knobs(self, bad_knob):
        """A path/checkpoint field or a policy control is refused while the
        request is being built, before any engine call, so it cannot reach a
        model load or a guardrail switch."""
        handler = _make_handler()
        handler.engine_client.generate = MagicMock(
            side_effect=AssertionError("engine must not run for a rejected request")
        )
        req = NvCreateVideoRequest(
            prompt="a cat",
            model="test-model",
            size="832x480",
            extra_args={"media_passthrough": bad_knob},
        )
        with pytest.raises(ValueError):
            await handler.build_engine_inputs(req, RequestType.VIDEO_GENERATION)

    def test_media_passthrough_absent_is_a_no_op(self):
        req = NvCreateVideoRequest(prompt="a cat", model="test-model")
        assert req.extra_args is None
        handler = _make_handler()
        inputs = handler._engine_inputs_from_video(req)
        assert inputs.sampling_params_list is not None

    def test_i2v_protocol_roundtrip(self):
        """VideoNvExt and NvCreateVideoRequest serialize/deserialize I2V fields correctly."""
        req = NvCreateVideoRequest(
            prompt="bear playing",
            model="Wan-AI/Wan2.2-TI2V-5B-Diffusers",
            input_reference="/tmp/bear.png",
            size="832x480",
            nvext=VideoNvExt(boundary_ratio=0.9, guidance_scale_2=2.0, seed=42),
        )
        data = req.model_dump()
        assert data["input_reference"] == "/tmp/bear.png"
        assert data["nvext"]["boundary_ratio"] == 0.9
        assert data["nvext"]["guidance_scale_2"] == 2.0

        # Defaults are None
        empty = VideoNvExt()
        assert empty.boundary_ratio is None
        assert empty.guidance_scale_2 is None


class TestBuildSamplingParamsList:
    def test_single_diffusion_stage(self):
        handler = _make_handler(stage_types=("diffusion",))
        sp = OmniDiffusionSamplingParams(height=512, width=512)
        result = handler._build_sampling_params_list(sp)
        assert len(result) == 1
        assert result[0] is sp

    def test_llm_then_diffusion(self):
        handler = _make_handler(stage_types=("llm", "diffusion"))
        sp = OmniDiffusionSamplingParams(height=512, width=512)
        result = handler._build_sampling_params_list(sp)
        assert len(result) == 2
        assert isinstance(result[0], SamplingParams)
        assert result[1] is sp

    def test_fallback_when_defaults_empty(self):
        handler = _make_handler()
        handler.engine_client.default_sampling_params_list = []
        sp = OmniDiffusionSamplingParams(height=512, width=512)
        result = handler._build_sampling_params_list(sp)
        assert result == [sp]

    def test_llm_default_is_cloned(self):
        handler = _make_handler(stage_types=("llm", "diffusion"))
        sp = OmniDiffusionSamplingParams()
        handler._build_sampling_params_list(sp)
        handler.engine_client.default_sampling_params_list[0].clone.assert_called_once()


class TestLoraEngineRouteRegistration:
    @pytest.mark.asyncio
    async def test_register_lora_engine_routes_dispatches_each_handler(self):
        runtime = MagicMock()
        handler = SimpleNamespace(
            load_lora=MagicMock(),
            unload_lora=MagicMock(),
            list_loras=MagicMock(),
        )

        async def _yield_once(payload):
            yield {"status": "ok", "payload": payload}

        handler.load_lora.side_effect = _yield_once
        handler.unload_lora.side_effect = _yield_once
        handler.list_loras.side_effect = _yield_once

        _register_lora_engine_routes(runtime, handler)

        registered = {
            call.args[0]: call.args[1]
            for call in runtime.register_engine_route.call_args_list
        }

        # Routes use the update/ engine-management prefix.
        assert set(registered) == {
            "update/load_lora",
            "update/unload_lora",
            "update/list_loras",
        }

        body = {"lora_name": "adapterA"}
        assert await registered["update/load_lora"](body) == {
            "status": "ok",
            "payload": body,
        }
        assert await registered["update/unload_lora"](body) == {
            "status": "ok",
            "payload": body,
        }
        assert await registered["update/list_loras"](body) == {
            "status": "ok",
            "payload": body,
        }


class TestLoraRequestParsing:
    def test_extract_lora_name_accepts_delete_route_alias_shape(self):
        handler = _make_handler()

        assert (
            handler._extract_lora_name_from_request({"name": "adapterA"}) == "adapterA"
        )
        assert (
            handler._extract_lora_name_from_request({"adapter_name": "adapterA"})
            == "adapterA"
        )
        assert (
            handler._extract_lora_name_from_request({"model": "adapterA"}) == "adapterA"
        )


class TestLoraEnablement:
    @pytest.mark.asyncio
    async def test_json_schema_keeps_admitted_text_lora_top_level(self):
        handler = _make_handler(stage_types=("llm",))
        handler.config.engine_args.enable_lora = True
        handler.engine_client.stage_configs = [_text_stage_config()]
        handler.engine_client.default_sampling_params_list = [SamplingParams()]
        handler._abort_monitor = lambda *args: nullcontext()
        handler._lora_state.loaded_loras["adapterA"] = LoRAInfo(
            id=123, path="/cache/adapterA"
        )
        original_build = handler.build_engine_inputs

        async def build_then_reload(*args, **kwargs):
            inputs = await original_build(*args, **kwargs)
            handler._lora_state.loaded_loras["adapterA"] = LoRAInfo(
                id=124, path="/cache/adapterA-new"
            )
            return inputs

        handler.build_engine_inputs = build_then_reload
        received = []

        async def generate(**kwargs):
            received.append(kwargs)
            if False:
                yield None

        handler.engine_client.generate = generate
        request = _json_schema_request()
        request["model"] = "adapterA"
        with patch(
            "dynamo.vllm.omni.omni_handler.get_lora_manager", return_value=MagicMock()
        ):
            assert [
                chunk
                async for chunk in handler._generate_openai_mode(request, None, "req")
            ] == []

        assert len(received) == 1
        assert received[0]["lora_request"].lora_int_id == 124
        assert received[0]["sampling_params_list"][0].structured_outputs is not None

    def test_resolve_lora_request_unknown_adapter_raises_when_enabled(self):
        handler = _make_handler()
        handler.config.engine_args.enable_lora = True

        with patch(
            "dynamo.vllm.omni.omni_handler.get_lora_manager",
            return_value=MagicMock(),
        ):
            with pytest.raises(InvalidArgument, match="unknown model or LoRA adapter"):
                handler._resolve_lora_request("ghost-adapter")

    def test_resolve_lora_request_unknown_adapter_is_none_when_manager_missing(self):
        handler = _make_handler()
        handler.config.engine_args.enable_lora = True

        with patch("dynamo.vllm.omni.omni_handler.get_lora_manager", return_value=None):
            assert handler._resolve_lora_request("ghost-adapter") is None

    def test_resolve_lora_request_served_alias_is_treated_as_base_model(self):
        handler = _make_handler()
        handler.config.engine_args.enable_lora = True
        handler.config.served_model_aliases = ["test-model-alias"]
        handler._served_model_aliases = tuple(handler.config.served_model_aliases)

        with patch(
            "dynamo.vllm.omni.omni_handler.get_lora_manager",
            return_value=MagicMock(),
        ):
            assert handler._resolve_lora_request("test-model-alias") is None

    @pytest.mark.asyncio
    async def test_unknown_adapter_chat_rejected_before_generation(self):
        handler = _make_handler()
        handler.config.engine_args.enable_lora = True
        handler._abort_monitor = MagicMock(return_value=nullcontext())
        handler.engine_client.generate = MagicMock(
            side_effect=AssertionError("engine must not run for a rejected request")
        )
        request = {
            "model": "ghost-adapter",
            "messages": [{"role": "user", "content": "hi"}],
        }

        with patch(
            "dynamo.vllm.omni.omni_handler.get_lora_manager",
            return_value=MagicMock(),
        ):
            with pytest.raises(InvalidArgument, match="unknown model or LoRA adapter"):
                async for _ in handler._generate_openai_mode(request, None, "req-1"):
                    pass

        handler.engine_client.generate.assert_not_called()

    @pytest.mark.asyncio
    async def test_admission_recheck_failure_propagates_as_invalid_argument(self):
        """An adapter unloaded between input build and lock admission must
        surface as a public InvalidArgument (HTTP 400), not an in-band error
        chunk inside a 200 stream."""
        handler = _make_handler()
        handler.config.engine_args.enable_lora = True
        handler._abort_monitor = MagicMock(return_value=nullcontext())
        handler.engine_client.generate = MagicMock(
            side_effect=AssertionError("engine must not run for a rejected request")
        )
        handler._lora_state.loaded_loras["adapterA"] = LoRAInfo(
            id=123, path="/cache/adapterA"
        )

        original_build = handler.build_engine_inputs

        async def _build_then_unload(*args, **kwargs):
            inputs = await original_build(*args, **kwargs)
            # A concurrent unload_lora lands between input build and
            # admission-lock acquisition.
            handler._lora_state.loaded_loras.pop("adapterA")
            return inputs

        handler.build_engine_inputs = _build_then_unload

        request = {
            "model": "adapterA",
            "messages": [{"role": "user", "content": "hi"}],
        }
        with patch(
            "dynamo.vllm.omni.omni_handler.get_lora_manager",
            return_value=MagicMock(),
        ):
            with pytest.raises(InvalidArgument, match="unknown model or LoRA adapter"):
                async for _ in handler._generate_openai_mode(request, None, "req-1"):
                    pass

        handler.engine_client.generate.assert_not_called()


class TestLoraCapacity:
    def test_resolve_lora_capacity_uses_configured_max_loras(self):
        """Omni Base handler should defer LoRA capacity to configured max_loras."""
        from dynamo.vllm.omni.base_handler import BaseOmniHandler

        handler = BaseOmniHandler.__new__(BaseOmniHandler)
        config = SimpleNamespace(
            engine_args=SimpleNamespace(enable_lora=True, max_loras=4)
        )

        assert handler._resolve_lora_capacity(config) == 4

    @pytest.mark.asyncio
    async def test_second_distinct_adapter_load_is_rejected_at_capacity_one(self):
        handler = _make_handler()
        handler._lora_capacity = 1
        handler._lora_state.loaded_loras = {
            "adapterA": LoRAInfo(id=123, path="/cache/adapterA")
        }
        handler.loaded_loras = handler._lora_state.loaded_loras

        results = [
            result
            async for result in handler.load_lora(
                {"lora_name": "adapterB", "source": {"uri": "file:///adapter-b"}}
            )
        ]

        assert results[-1]["status"] == "error"
        assert "LoRA capacity exceeded" in results[-1]["message"]
        handler.engine_client.add_lora.assert_not_called()

    @pytest.mark.asyncio
    async def test_new_adapter_still_rejected_at_capacity_when_hot_swap_enabled(self):
        handler = _make_handler()
        handler._lora_capacity = 1
        handler._lora_state.loaded_loras = {
            "adapterA": LoRAInfo(id=123, path="/cache/adapterA")
        }
        handler.loaded_loras = handler._lora_state.loaded_loras

        with patch.dict("os.environ", {"DYN_LORA_HOTSWAP_ENABLED": "true"}):
            results = [
                result
                async for result in handler.load_lora(
                    {"lora_name": "adapterB", "source": {"uri": "file:///adapter-b"}}
                )
            ]

        assert results[-1]["status"] == "error"
        assert "LoRA capacity exceeded" in results[-1]["message"]
        handler.engine_client.add_lora.assert_not_called()


class TestDiffusionLoraAttachment:
    def test_apply_lora_to_diffusion_sampling_params_sets_lora_request(self):
        diffusion_sp = OmniDiffusionSamplingParams()
        llm_sp = SamplingParams()
        lora_request = MagicMock()

        OmniHandler._apply_lora_to_sampling_params(
            [llm_sp, diffusion_sp],
            lora_request,
        )

        assert diffusion_sp.lora_request is lora_request

    def test_apply_lora_to_diffusion_sampling_params_raises_when_attr_missing(self):
        class _NoLoraRequestSamplingParams(OmniDiffusionSamplingParams):
            def __setattr__(self, name, value):
                if name == "lora_request" and value is not None:
                    raise AttributeError("lora_request is not supported")
                super().__setattr__(name, value)

        diffusion_sp = _NoLoraRequestSamplingParams()
        lora_request = MagicMock()

        with pytest.raises(
            RuntimeError,
            match="OmniDiffusionSamplingParams no longer exposes 'lora_request'",
        ):
            OmniHandler._apply_lora_to_sampling_params([diffusion_sp], lora_request)


class TestBuildOriginalPrompt:
    """build_original_prompt only carries prompt/negative_prompt/multi_modal_data.

    height/width/num_inference_steps live in OmniDiffusionSamplingParams, not the prompt.
    """

    def test_basic_fields(self):
        result = build_original_prompt(
            {"prompt": "a cat"}, nvext={}, height=512, width=512
        )
        assert result["prompt"] == "a cat"
        assert result.get("negative_prompt") is None
        assert "height" not in result
        assert "width" not in result

    def test_negative_prompt_from_request(self):
        result = build_original_prompt(
            {"prompt": "a cat", "negative_prompt": "blurry"},
            nvext={"negative_prompt": "ignored"},
            height=1024,
            width=1024,
        )
        assert result["negative_prompt"] == "blurry"

    def test_multi_modal_data_forwarded(self):
        img = object()
        result = build_original_prompt(
            {"prompt": "x", "multi_modal_data": {"image": img}},
            nvext={},
            height=512,
            width=512,
        )
        assert result["multi_modal_data"]["image"] is img

    def test_no_inference_steps_or_guidance(self):
        result = build_original_prompt(
            {"prompt": "x"},
            nvext={"num_inference_steps": 50, "guidance_scale": 7.5},
            height=512,
            width=512,
        )
        assert "num_inference_steps" not in result
        assert "guidance_scale" not in result


class TestParseOmniRequest:
    """parse_omni_request: image geometry goes into sampling params and processor kwargs."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("streaming", [False, True])
    @pytest.mark.parametrize("enum_values", [("ok",), ()], ids=["valid", "invalid"])
    async def test_json_schema_without_stage_metadata_rejected_before_tokenization(
        self, streaming, enum_values
    ):
        tokenizer_getter = AsyncMock()
        request = {
            "messages": [{"role": "user", "content": "Respond with JSON"}],
            "stream": streaming,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "answer",
                    "schema": {"type": "string", "enum": list(enum_values)},
                },
            },
        }

        with pytest.raises(InvalidArgument) as caught:
            await parse_omni_request(
                request, ["text"], tokenizer_getter=tokenizer_getter
            )

        assert str(caught.value) == (
            "response_format.type=json_schema is not supported by this "
            "Dynamo vLLM-Omni configuration"
        )
        tokenizer_getter.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_json_schema_stays_out_of_generic_stage_overrides(self):
        request = _json_schema_request()
        result = await parse_omni_request(
            request, ["text"], stage_config=_text_stage_config()
        )
        assert result["engine_inputs"] == "Respond with JSON"
        assert result["sampling_params_list"] is None
        assert "response_format" not in result["original_prompt"]

    @pytest.mark.asyncio
    async def test_image_sampling_params_has_geometry(self):
        request = {
            "prompt": "a sunset",
            "size": "512x512",
            "output_modalities": ["image"],
        }
        result = await parse_omni_request(request, ["image"])
        sp = result["sampling_params_list"]
        assert sp["height"] == 512
        assert sp["width"] == 512

    @pytest.mark.asyncio
    async def test_image_prompt_uses_multimodal_preprocessor_kwargs(self):
        request = {
            "prompt": "a sunset",
            "size": "512x512",
            "output_modalities": ["image"],
        }
        result = await parse_omni_request(request, ["image"])
        prompt = result["engine_inputs"]
        assert prompt["prompt"] == "a sunset"
        assert prompt["modalities"] == ["image"]
        assert prompt["mm_processor_kwargs"] == {"target_h": 512, "target_w": 512}

        op = result["original_prompt"]
        assert op["prompt"] == "a sunset"
        assert "height" not in op
        assert "width" not in op
        assert op["modalities"] == ["image"]
        assert op["mm_processor_kwargs"] == {"target_h": 512, "target_w": 512}

    def test_image_request_uses_nvext_negative_prompt(self):
        request = {
            "prompt": "a red apple",
            "size": "1024x1024",
            "nvext": {"negative_prompt": "blurry, low quality"},
        }

        result = asyncio.run(parse_omni_request(request, ["image"]))

        assert result["engine_inputs"]["negative_prompt"] == "blurry, low quality"
        assert result["original_prompt"]["negative_prompt"] == "blurry, low quality"

    def test_video_request_uses_nvext_negative_prompt(self):
        request = {
            "model": "test-model",
            "prompt": "a small boat",
            "size": "320x192",
            "nvext": {"negative_prompt": "blurry, distorted"},
        }

        result = asyncio.run(parse_omni_request(request, ["video"]))

        assert result["engine_inputs"]["negative_prompt"] == "blurry, distorted"
        assert result["original_prompt"]["negative_prompt"] == "blurry, distorted"

    def test_video_request_without_negative_prompt_omits_it(self):
        request = {"model": "test-model", "prompt": "a small boat", "size": "320x192"}

        result = asyncio.run(parse_omni_request(request, ["video"]))

        assert "negative_prompt" not in result["engine_inputs"]

    def test_image_request_uses_nvext_dimensions_consistently(self):
        request = {
            "prompt": "a red apple",
            "size": "512x512",
            "nvext": {"height": 640, "width": 768},
        }

        result = asyncio.run(parse_omni_request(request, ["image"]))

        assert result["sampling_params_list"]["height"] == 640
        assert result["sampling_params_list"]["width"] == 768
        assert result["engine_inputs"]["mm_processor_kwargs"] == {
            "target_h": 640,
            "target_w": 768,
        }
        assert result["original_prompt"]["mm_processor_kwargs"] == {
            "target_h": 640,
            "target_w": 768,
        }

    @pytest.mark.asyncio
    async def test_nvext_params_go_into_sampling_params_not_prompt(self):
        request = {
            "prompt": "x",
            "size": "512x512",
            "nvext": {"num_inference_steps": 30, "guidance_scale": 4.0},
        }
        result = await parse_omni_request(request, ["image"])
        sp = result["sampling_params_list"]
        assert sp["num_inference_steps"] == 30
        assert sp["guidance_scale"] == 4.0
        op = result["original_prompt"]
        assert "num_inference_steps" not in op
        assert "guidance_scale" not in op

    @pytest.mark.asyncio
    async def test_image_chat_request_uses_multimodal_preprocessor_kwargs(self):
        request = {
            "messages": [{"role": "user", "content": "a glass teapot"}],
            "extra_body": {"height": 768, "width": 512, "guidance_scale": 1.5},
        }

        result = await parse_omni_request(request, ["image"])

        prompt = result["engine_inputs"]
        assert prompt["prompt"] == "a glass teapot"
        assert prompt["modalities"] == ["image"]
        assert prompt["mm_processor_kwargs"] == {"target_h": 768, "target_w": 512}
        assert result["original_prompt"] == prompt
        assert result["sampling_params_list"] == {
            "height": 768,
            "width": 512,
            "guidance_scale": 1.5,
        }

    @pytest.mark.parametrize("bad", ["abc", [1, 2], {"w": 1}, 1.5, True])
    def test_nvext_dimensions_reject_non_integers(self, bad):
        # nvext is applied after image_generation_size_from_request and wins, so
        # it needs its own bound or it reopens every case that helper rejects.
        request = {"prompt": "x", "size": "512x512", "nvext": {"width": bad}}
        with pytest.raises(ValueError, match=r"nvext\.width must be an integer"):
            asyncio.run(parse_omni_request(request, ["image"]))

    @pytest.mark.parametrize("bad", [0, -1, MAX_IMAGE_DIMENSION + 1])
    def test_nvext_dimensions_reject_out_of_range(self, bad):
        request = {"prompt": "x", "size": "512x512", "nvext": {"height": bad}}
        with pytest.raises(ValueError, match=r"nvext\.height must be between"):
            asyncio.run(parse_omni_request(request, ["image"]))

    def test_nvext_overrides_an_out_of_range_size(self):
        # nvext is the highest-priority source, so the size it replaces never
        # reaches the engine and must not be validated on the way past.
        request = {
            "prompt": "x",
            "size": "99999x99999",
            "nvext": {"width": 512, "height": 512},
        }
        result = asyncio.run(parse_omni_request(request, ["image"]))
        sp = result["sampling_params_list"]
        assert (sp["width"], sp["height"]) == (512, 512)
        assert result["engine_inputs"]["mm_processor_kwargs"] == {
            "target_h": 512,
            "target_w": 512,
        }

    def test_nvext_partial_override_still_validates_the_surviving_size(self):
        # Only width is replaced, so the height that survives from `size` is
        # still the value that reaches the engine, and still has to be bounded.
        request = {"prompt": "x", "size": "512x99999", "nvext": {"width": 512}}
        with pytest.raises(ValueError, match=r"height in size='512x99999'"):
            asyncio.run(parse_omni_request(request, ["image"]))


class TestImageGenerationSizeValidation:
    """Client-supplied image dimensions are bounded wherever they enter."""

    @pytest.mark.parametrize("bad", ["not-a-number", [1], {"w": 1}, 1.5, True])
    def test_rejects_non_integer_width(self, bad):
        with pytest.raises(ValueError, match="width must be an integer"):
            image_generation_size_from_request({"width": bad})

    @pytest.mark.parametrize("bad", [0, -1, MAX_IMAGE_DIMENSION + 1])
    def test_rejects_out_of_range_width(self, bad):
        with pytest.raises(ValueError, match="width must be between"):
            image_generation_size_from_request({"width": bad})

    @pytest.mark.parametrize("size", ["0x0", "-1x-1", "8192x8192"])
    def test_rejects_out_of_range_size(self, size):
        # The message must name ``size``: the client never sent ``width`` and
        # would have no field to correct.
        with pytest.raises(ValueError, match=r"width in size='"):
            image_generation_size_from_request({"size": size})

    def test_unparseable_size_still_falls_back_to_defaults(self):
        # parse_size's documented contract: only what it does parse is bounded.
        assert image_generation_size_from_request({"size": "not-a-size"}) == (
            1024,
            1024,
        )

    def test_explicit_width_overrides_an_out_of_range_size(self):
        # The size value is discarded, so it must not be validated on its way out.
        request = {"size": "99999x99999", "width": 512, "height": 512}
        assert image_generation_size_from_request(request) == (512, 512)

    def test_a_discarded_extra_body_width_is_not_validated(self):
        # Same rule one level down: the top-level field wins over extra_body, so
        # the extra_body value never reaches the engine and must not fail the
        # request. Only the value that survives the precedence chain is checked.
        request = {"extra_body": {"width": "abc"}, "width": 512}
        assert image_generation_size_from_request(request) == (512, 1024)

    def test_extra_body_width_still_applies_when_not_overridden(self):
        request = {"extra_body": {"width": 100, "height": 100}}
        assert image_generation_size_from_request(request) == (100, 100)

    def test_accepts_the_maximum(self):
        maximum = f"{MAX_IMAGE_DIMENSION}x{MAX_IMAGE_DIMENSION}"
        assert image_generation_size_from_request({"size": maximum}) == (
            MAX_IMAGE_DIMENSION,
            MAX_IMAGE_DIMENSION,
        )

    def test_a_long_size_is_truncated_in_the_error(self):
        # size is unbounded client input and this message reaches both the
        # caller and the handler's log line, so it must not echo all of it.
        long_size = "9" * 100 + "x1"
        with pytest.raises(ValueError) as excinfo:
            image_generation_size_from_request({"size": long_size})
        message = str(excinfo.value)
        assert long_size not in message
        assert "..." in message and len(message) < 120

    def test_non_string_size_falls_back_to_defaults(self):
        # parse_size tolerates a non-string size; the error label must too.
        assert image_generation_size_from_request({"size": 1024}) == (1024, 1024)


@pytest.fixture
def image_request_handler():
    """Exercise real reference loading while replacing GPU generation with a mock."""
    handler = _make_handler()
    handler.config.output_modalities = ["image"]
    handler._image_loader = ImageLoader()
    handler._image_loader.load_image = AsyncMock(wraps=handler._image_loader.load_image)
    handler._image_edit_limits = ImageEditLimits()
    handler._image_edit_loader = ImageLoader()
    handler._image_edit_loader.load_image = AsyncMock(
        wraps=handler._image_edit_loader.load_image
    )
    handler._abort_monitor = MagicMock(return_value=nullcontext())
    handler.engine_client.generate.return_value.__aiter__.return_value = []
    return handler


class TestImageReferenceInputs:
    @pytest.mark.asyncio
    async def test_edit_capability_uses_resolved_pipeline_not_request_alias(
        self, image_request_handler
    ):
        """Client-visible aliases must not select or override model capabilities."""
        handler = image_request_handler
        handler.engine_client.engine.od_config.model_class_name = "Flux2KleinPipeline"
        image = Image.new("RGB", (2, 2), "red")
        handler._image_edit_loader.load_image = AsyncMock(return_value=image)
        metadata = SimpleNamespace(
            supports_multimodal_inputs=True, max_multimodal_image_inputs=4
        )
        with patch(
            "dynamo.vllm.omni.image_edit.get_diffusion_model_metadata",
            return_value=metadata,
        ) as lookup:
            async for _ in handler._generate_openai_mode(
                {
                    "prompt": "edit",
                    "model": "a-served-model-alias",
                    "input_reference": "https://example.com/reference.png",
                },
                None,
                "req-1",
            ):
                pass
        lookup.assert_called_once_with("Flux2KleinPipeline")
        handler._image_edit_loader.load_image.assert_awaited_once_with(
            "https://example.com/reference.png", max_pixels=32_000_000
        )
        prompt = handler.engine_client.generate.call_args.kwargs["prompt"]
        assert prompt["multi_modal_data"]["image"] == [image]

    @pytest.mark.asyncio
    async def test_rejected_controls_do_not_load_reference(self, image_request_handler):
        """Invalid generation controls must fail before any reference I/O."""
        handler = image_request_handler
        handler._image_edit_loader.load_image.side_effect = AssertionError(
            "Invalid controls must be rejected before image loading"
        )
        request = {
            "prompt": "edit",
            "input_reference": "https://example.com/ref.png",
            "extra_args": {"media_passthrough": {"guardrails": False}},
        }

        with pytest.raises(InvalidArgument, match="cannot be set per request"):
            async for _ in handler._generate_openai_mode(request, None, "req-1"):
                pass

        handler._image_edit_loader.load_image.assert_not_awaited()
        handler.engine_client.generate.assert_not_called()

    @staticmethod
    def _reference_data_url() -> str:
        with io.BytesIO() as buffer:
            Image.new("RGB", (8, 8), color="red").save(buffer, format="PNG")
            return (
                "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
            )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "image_count", [0, 1, 2], ids=["t2i", "edit", "multi-image-edit"]
    )
    async def test_engine_inputs_carry_image_accounting_to_the_formatter(
        self, image_request_handler, image_count
    ):
        """The handler, not the engine output, knows the accounting inputs:
        the reference image it loaded and the step count the request asked
        for. Both reach the formatter through `EngineInputs`."""
        handler = image_request_handler
        handler.engine_client.engine.od_config.model_class_name = "Flux2KleinPipeline"
        handler.output_formatter = AsyncMock()
        handler.output_formatter.format.return_value = {"data": []}
        stage_output = SimpleNamespace(final_output_type="image", images=[])
        handler.engine_client.generate.return_value.__aiter__.return_value = [
            stage_output
        ]
        request = {"prompt": "a teapot", "nvext": {"num_inference_steps": 4}}
        if image_count:
            reference = self._reference_data_url()
            request["input_reference"] = (
                reference if image_count == 1 else [reference] * image_count
            )

        with patch(
            "dynamo.vllm.omni.image_edit.get_diffusion_model_metadata",
            return_value=SimpleNamespace(
                supports_multimodal_inputs=True, max_multimodal_image_inputs=4
            ),
        ):
            chunks = [
                chunk
                async for chunk in handler._generate_openai_mode(request, None, "req-1")
            ]

        assert chunks == [{"data": []}]
        kwargs = handler.output_formatter.format.call_args.kwargs
        assert kwargs["input_images"] == image_count
        assert kwargs["num_inference_steps"] == 4

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "model_class_name, image_modality, edit_prompt",
        [
            (None, "image", "a teapot"),
            ("QwenImageEditPipeline", "image", "a teapot"),
            (
                "BagelPipeline",
                "img2img",
                "<|fim_middle|><|im_start|>a teapot<|im_end|>",
            ),
            ("MingImagePipeline", "img2img", "a teapot"),
        ],
    )
    async def test_references_reach_engine_and_do_not_leak(
        self, image_request_handler, model_class_name, image_modality, edit_prompt
    ):
        """Check model-specific prompt placement and isolation between requests."""
        handler = image_request_handler
        handler.engine_client.engine.od_config.model_class_name = model_class_name
        # Text-only recovery bypasses the model-specific image builder.
        colors = (
            ("red", "green", None) if model_class_name is None else ("red", "green")
        )
        for index, color in enumerate(colors):
            request = {
                "prompt": "a teapot",
                "size": "512x768",
                "nvext": {"negative_prompt": "blurry"},
            }
            if color is not None:
                reference = Image.new("RGB", (8, 8), color=color)
                with io.BytesIO() as buffer:
                    reference.save(buffer, format="PNG")
                    encoded = base64.b64encode(buffer.getvalue()).decode()
                request["input_reference"] = f"data:image/png;base64,{encoded}"

            chunks = [
                chunk
                async for chunk in handler._generate_openai_mode(
                    request, None, f"req-{index}"
                )
            ]
            assert chunks == []
            prompt = handler.engine_client.generate.call_args.kwargs["prompt"]
            assert prompt["negative_prompt"] == "blurry"
            processor_kwargs = {"target_h": 768, "target_w": 512}
            if color is None:
                assert prompt["prompt"] == request["prompt"]
                assert prompt["modalities"] == ["image"]
                assert "multi_modal_data" not in prompt
            else:
                assert prompt["prompt"] == edit_prompt
                assert prompt["modalities"] == [image_modality]
                assert set(prompt["multi_modal_data"]) == {image_modality}
                images = prompt["multi_modal_data"][image_modality]
                assert len(images) == 1
                assert images[0].size == reference.size
                assert images[0].tobytes() == reference.tobytes()
                if image_modality == "img2img":
                    processor_kwargs["modalities"] = ["img2img"]
            assert prompt["mm_processor_kwargs"] == processor_kwargs

        assert handler.engine_client.generate.call_count == len(colors)
        assert handler._image_edit_loader.load_image.await_count == 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "reference",
        [
            "data:image/png;base64,%%%",
            "",
        ],
        ids=["invalid-base64", "empty-reference"],
    )
    async def test_invalid_reference_rejected_before_generation(
        self, image_request_handler, reference
    ):
        handler = image_request_handler
        request = {"prompt": "a teapot", "input_reference": reference}

        with pytest.raises(InvalidArgument, match="Failed to load input_reference"):
            async for _ in handler._generate_openai_mode(request, None, "req-1"):
                pass

        handler.engine_client.generate.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("modality", ["image", "IMAGE"])
    async def test_invalid_reference_schema_is_redacted_case_insensitively(
        self, image_request_handler, modality
    ):
        """Accepted modality casing must not expose raw Pydantic input values."""
        handler = image_request_handler
        handler.config.output_modalities = [modality]
        request = {
            "prompt": "a teapot",
            "input_reference": {
                "url": "https://example.com/input.png?signature=private"
            },
        }

        with pytest.raises(InvalidArgument) as exc_info:
            async for _ in handler._generate_openai_mode(request, None, "req-1"):
                pass

        # parse_media_request names the field and the rule, never the value.
        message = str(exc_info.value)
        assert message.startswith("input_reference: ")
        assert "signature=private" not in message
        handler._image_edit_loader.load_image.assert_not_awaited()
        handler.engine_client.generate.assert_not_called()

    @pytest.mark.asyncio
    async def test_oversized_reference_rejected_before_generation(
        self, image_request_handler
    ):
        """Preserve a byte-limit 413 and prove the engine was never called."""
        handler = image_request_handler
        handler._image_edit_loader = ImageLoader(max_bytes=1)
        with io.BytesIO() as buffer:
            Image.new("RGB", (8, 8), color="red").save(buffer, format="PNG")
            encoded = base64.b64encode(buffer.getvalue()).decode()
        request = {
            "prompt": "a teapot",
            "input_reference": f"data:image/png;base64,{encoded}",
        }

        with pytest.raises(HttpStatusError) as exc_info:
            async for _ in handler._generate_openai_mode(request, None, "req-1"):
                pass

        assert exc_info.value.status == 413
        assert "byte limit" in exc_info.value.message
        handler.engine_client.generate.assert_not_called()

    @pytest.mark.asyncio
    async def test_unsupported_reference_preserves_status(self, image_request_handler):
        handler = image_request_handler
        request = {
            "prompt": "a teapot",
            "input_reference": "data:image/png;base64,bm90IGFuIGltYWdl",
        }

        with pytest.raises(HttpStatusError) as exc_info:
            async for _ in handler._generate_openai_mode(request, None, "req-1"):
                pass

        assert exc_info.value.status == 415
        handler.engine_client.generate.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "error",
        [
            HttpStatusError(503, "Service Unavailable", "https://example.com/image"),
            HttpConfigurationError("Untrusted configured egress proxy"),
            HttpError("fetch failed"),
        ],
        ids=["origin-unavailable", "configuration", "fetch"],
    )
    async def test_reference_http_error_preserved_before_generation(
        self, image_request_handler, error
    ):
        """Retain typed origin failures while redacting their reference details."""
        handler = image_request_handler
        handler._image_edit_loader.load_image.side_effect = error
        request = {
            "prompt": "a teapot",
            "input_reference": "https://example.com/reference.png",
        }

        with pytest.raises(type(error)) as exc_info:
            async for _ in handler._generate_openai_mode(request, None, "req-1"):
                pass

        if isinstance(error, HttpStatusError):
            assert exc_info.value.status == error.status
            assert exc_info.value.message == "input_reference could not be loaded"
        else:
            assert exc_info.value is error
        handler.engine_client.generate.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("source", ["https", "data"])
    async def test_truncated_reference_preserves_loader_error_contract(
        self, image_request_handler, source
    ):
        handler = image_request_handler
        with io.BytesIO() as buffer:
            Image.new("RGB", (64, 64), color="red").save(buffer, format="JPEG")
            truncated = buffer.getvalue()[:-20]
        reference = "https://8.8.8.8/reference.jpg"
        if source == "data":
            reference = "data:image/jpeg;base64," + base64.b64encode(truncated).decode()

        with patch(
            "dynamo.common.multimodal.image_loader.fetch_bytes",
            new=AsyncMock(return_value=truncated),
        ) as fetch:
            with pytest.raises(HttpStatusError) as exc_info:
                async for _ in handler._generate_openai_mode(
                    {"prompt": "a teapot", "input_reference": reference}, None, "req-1"
                ):
                    pass

        assert exc_info.value.status == 400
        if source == "data":
            fetch.assert_not_awaited()
        else:
            fetch.assert_awaited_once()
        handler.engine_client.generate.assert_not_called()

    @pytest.mark.asyncio
    async def test_reference_exceeding_pixel_limit_rejected(
        self, image_request_handler, monkeypatch
    ):
        """Pillow decompression limits must become admission errors, not GPU work."""
        handler = image_request_handler
        monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 16)
        with io.BytesIO() as buffer:
            Image.new("RGB", (8, 8)).save(buffer, format="PNG")
            encoded = base64.b64encode(buffer.getvalue()).decode()
        request = {
            "prompt": "a teapot",
            "input_reference": f"data:image/png;base64,{encoded}",
        }

        with pytest.raises(HttpStatusError) as caught:
            async for _ in handler._generate_openai_mode(request, None, "req-1"):
                pass

        assert caught.value.status == 413
        handler.engine_client.generate.assert_not_called()


class TestImageEndpointSizeValidation:
    """/v1/images/generations takes the same bound as the chat path."""

    @pytest.mark.asyncio
    async def test_rejects_out_of_range_size(self):
        handler = _make_handler()
        req = NvCreateImageRequest(prompt="x", size="99999x99999")
        with pytest.raises(ValueError, match=r"width in size='99999x99999'"):
            await handler.build_engine_inputs(req, RequestType.IMAGE_GENERATION)

    @pytest.mark.asyncio
    async def test_accepts_a_supported_size(self):
        handler = _make_handler()
        req = NvCreateImageRequest(prompt="x", size="1024x768")
        inputs = await handler.build_engine_inputs(req, RequestType.IMAGE_GENERATION)
        assert inputs.prompt["mm_processor_kwargs"] == {
            "target_h": 768,
            "target_w": 1024,
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize("reference", [None, "https://example.com/reference.png"])
    async def test_rejection_propagates_instead_of_yielding_a_chat_chunk(
        self, image_request_handler, reference
    ):
        """Image admission errors must reach HTTP mapping before response generation."""
        handler = image_request_handler
        handler._image_edit_loader.load_image.side_effect = AssertionError(
            "Invalid dimensions must be rejected before image loading"
        )
        request = {"prompt": "x", "size": "99999x99999"}
        if reference is not None:
            request["input_reference"] = reference

        with pytest.raises(InvalidArgument) as excinfo:
            async for _ in handler._generate_openai_mode(request, None, "req-1"):
                pass

        # The client-facing message is the reason alone: errors.rs reads a
        # registered exception's .value(py).str(), so no "ValueError: " prefix.
        assert str(excinfo.value) == (
            "width in size='99999x99999' must be between 1 and 4096"
        )
        handler._image_edit_loader.load_image.assert_not_awaited()
        handler.engine_client.generate.assert_not_called()


class TestChatAudioValidation:
    @pytest.mark.parametrize(
        "modality,payload,reason",
        [
            ("text", {"messages": []}, "No user message"),
            ("image", {"messages": []}, "No user message"),
            ("audio", {"input": "   "}, "Input text cannot be empty"),
            ("audio", {"input": None}, "input"),
        ],
    )
    @pytest.mark.asyncio
    async def test_client_validation_raises_invalid_argument(
        self, modality, payload, reason
    ):
        """Invalid chat and audio inputs must fail before engine generation."""
        handler = _make_handler()
        handler.config.output_modalities = [modality]
        handler.audio = _make_audio_handler()
        context = _live_context()
        context.id.return_value = "invalid-request"

        with pytest.raises(InvalidArgument, match=reason):
            async for _ in handler.generate(payload, context):
                pytest.fail("Invalid requests must not produce response chunks")
        handler.engine_client.generate.assert_not_called()


class TestVideoEndpointValidation:
    """Video requests reject invalid controls before generation."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "reference",
        ["https://127.0.0.1/reference.png", "data:image/png;base64,%%%", ""],
        ids=["blocked-url", "invalid-base64", "empty-reference"],
    )
    async def test_i2v_invalid_reference_is_a_client_error(
        self, monkeypatch, reference
    ):
        """Blocked URLs and malformed image data must raise a client error."""
        monkeypatch.delenv("DYN_MM_ALLOW_INTERNAL", raising=False)
        handler = _make_handler()
        handler.config.output_modalities = ["video"]
        handler._image_loader = ImageLoader()
        context = _live_context()
        context.id.return_value = "req-1"

        with pytest.raises(InvalidArgument, match="Failed to load input_reference"):
            async for _ in handler.generate(
                {
                    "prompt": "a drone",
                    "model": "test-model",
                    "input_reference": reference,
                },
                context,
            ):
                pytest.fail("Invalid references must not produce response chunks")
        handler.engine_client.generate.assert_not_called()

    @pytest.mark.asyncio
    async def test_i2v_unsupported_reference_preserves_status(self):
        """An unsupported reference image must keep its HTTP 415 status."""
        handler = _make_handler()
        handler.config.output_modalities = ["video"]
        handler._image_loader = ImageLoader()
        context = _live_context()
        context.id.return_value = "req-1"

        with pytest.raises(HttpStatusError) as exc_info:
            async for _ in handler.generate(
                {
                    "prompt": "a drone",
                    "model": "test-model",
                    "input_reference": "data:image/png;base64,bm90IGFuIGltYWdl",
                },
                context,
            ):
                pytest.fail("Invalid references must not produce response chunks")
        assert exc_info.value.status == 415
        handler.engine_client.generate.assert_not_called()

    @pytest.mark.asyncio
    async def test_i2v_pixel_limit_is_a_bounded_client_error(self):
        """An oversized image must fail without exposing loader details."""
        handler = _make_handler()
        handler.config.output_modalities = ["video"]
        error = Image.DecompressionBombError("unbounded loader details")
        handler._image_loader = SimpleNamespace(load_image=AsyncMock(side_effect=error))
        context = _live_context()
        context.id.return_value = "req-1"

        with pytest.raises(InvalidArgument) as exc_info:
            async for _ in handler.generate(
                {
                    "prompt": "a drone",
                    "model": "test-model",
                    "input_reference": "https://example.com/image",
                },
                context,
            ):
                pytest.fail("Invalid references must not produce response chunks")
        assert str(exc_info.value) == "Failed to load input_reference"
        assert exc_info.value.__cause__ is error
        handler.engine_client.generate.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "error",
        [
            HttpStatusError(503, "Service Unavailable", "https://example.com/image"),
            RuntimeError("Unexpected loader failure"),
        ],
        ids=["origin-unavailable", "unexpected-failure"],
    )
    async def test_i2v_loader_server_errors_are_preserved(self, error):
        """Origin and unexpected loader failures must reach the caller intact."""
        handler = _make_handler()
        handler.config.output_modalities = ["video"]
        handler._image_loader = SimpleNamespace(load_image=AsyncMock(side_effect=error))
        context = _live_context()
        context.id.return_value = "req-1"

        with pytest.raises(type(error)) as exc_info:
            async for _ in handler.generate(
                {
                    "prompt": "a drone",
                    "model": "test-model",
                    "input_reference": "https://example.com/image",
                },
                context,
            ):
                pytest.fail("Failed references must not produce response chunks")
        assert exc_info.value is error
        handler.engine_client.generate.assert_not_called()

    @pytest.mark.asyncio
    async def test_video_rejection_propagates_before_generation(self):
        handler = _make_handler()
        handler.config.output_modalities = ["video"]
        handler.engine_client.generate = MagicMock(
            side_effect=AssertionError("engine must not run for a rejected request")
        )
        request = {
            "prompt": "a drone",
            "model": "test-model",
            "output_format": "webm",
        }

        with pytest.raises(InvalidArgument, match="only 'mp4' is supported"):
            async for _ in handler._generate_openai_mode(request, None, "req-1"):
                pass


# ---------------------------------------------------------------------------
# AudioGenerationHandler — data_source / response_format field mapping
# ---------------------------------------------------------------------------


def _make_audio_handler():
    config = MagicMock()
    config.tts_max_instructions_length = 200
    config.tts_max_new_tokens_min = 1
    config.tts_max_new_tokens_max = 4096
    config.tts_ref_audio_timeout = 10
    config.tts_ref_audio_max_bytes = 1024 * 1024
    engine_client = MagicMock()
    engine_client.model_config.hf_config.talker_config = None
    return AudioGenerationHandler(config, engine_client, None, None)


class TestAudioHandlerFieldMapping:
    """AudioGenerationHandler maps data_source→response_format and response_format→output_format."""

    @pytest.mark.asyncio
    async def test_generic_path_maps_data_source_to_response_format(self):
        handler = _make_audio_handler()
        handler._is_tts_model = MagicMock(return_value=False)

        req = NvCreateAudioSpeechRequest(
            input="hello", data_source="url", response_format="mp3"
        )
        result = await handler.build_engine_inputs(req)

        assert result.response_format == "url"  # data_source → response_format
        assert result.output_format == "mp3"  # response_format → output_format

    @pytest.mark.asyncio
    async def test_generic_path_maps_data_source_b64_json(self):
        handler = _make_audio_handler()
        handler._is_tts_model = MagicMock(return_value=False)

        req = NvCreateAudioSpeechRequest(
            input="hello", data_source="b64_json", response_format="opus"
        )
        result = await handler.build_engine_inputs(req)

        assert result.response_format == "b64_json"
        assert result.output_format == "opus"

    @pytest.mark.asyncio
    async def test_generic_path_no_data_source_passes_none(self):
        handler = _make_audio_handler()
        handler._is_tts_model = MagicMock(return_value=False)

        # No data_source → response_format in EngineInputs will be None
        req = NvCreateAudioSpeechRequest(input="hello", response_format="wav")
        result = await handler.build_engine_inputs(req)

        assert result.response_format is None
        assert result.output_format == "wav"

    @pytest.mark.asyncio
    async def test_tts_path_applies_same_field_mapping(self):
        handler = _make_audio_handler()
        handler._is_tts_model = MagicMock(return_value=True)
        handler._validate_tts_request = MagicMock()
        handler._estimate_tts_prompt_len = MagicMock(return_value=10)

        req = NvCreateAudioSpeechRequest(
            input="hi", data_source="url", response_format="flac"
        )
        result = await handler.build_engine_inputs(req)

        assert result.response_format == "url"
        assert result.output_format == "flac"

    @pytest.mark.asyncio
    async def test_request_type_is_audio_generation(self):
        handler = _make_audio_handler()
        handler._is_tts_model = MagicMock(return_value=False)

        result = await handler.build_engine_inputs(
            NvCreateAudioSpeechRequest(input="hi")
        )
        assert result.request_type == RequestType.AUDIO_GENERATION


class TestRefAudioRejection:
    """A rejected ref_audio URL is a client validation failure."""

    @pytest.mark.asyncio
    async def test_a_blocked_ref_audio_url_fails_the_request(self, monkeypatch):
        """A blocked audio reference must fail before engine generation."""
        monkeypatch.delenv("DYN_MM_ALLOW_INTERNAL", raising=False)
        monkeypatch.setattr(dynamo_http, "_default", AiohttpClient())
        handler = _make_handler()
        handler.config.output_modalities = ["audio"]
        handler.audio = _make_audio_handler()
        handler.audio._is_tts_model = MagicMock(return_value=True)
        handler.engine_client.generate = MagicMock(
            side_effect=AssertionError("engine must not run for a rejected request")
        )

        context = _live_context()
        context.id.return_value = "req-1"
        with pytest.raises(InvalidArgument, match="blocked range"):
            async for _ in handler.generate(
                {"input": "hi", "ref_audio": "https://100.64.0.1/ref.wav"},
                context,
            ):
                pytest.fail("Invalid references must not produce response chunks")
        handler.engine_client.generate.assert_not_called()


@pytest.mark.asyncio
async def test_multi_image_references_reach_omni_in_order(image_request_handler):
    """Verify the engine-bound image list, not only protocol normalization."""
    handler = image_request_handler
    handler.engine_client.engine.od_config.model_class_name = "Flux2KleinPipeline"
    images = [Image.new("RGB", (2, 2), color) for color in ["red", "blue"]]
    handler._image_edit_loader.load_image = AsyncMock(side_effect=images)
    metadata = SimpleNamespace(
        supports_multimodal_inputs=True, max_multimodal_image_inputs=4
    )
    with patch(
        "dynamo.vllm.omni.image_edit.get_diffusion_model_metadata",
        return_value=metadata,
    ):
        async for _ in handler._generate_openai_mode(
            {
                "prompt": "edit",
                "input_reference": ["https://example.com/a", "https://example.com/b"],
            },
            None,
            "multi-ref",
        ):
            pass
    prompt = handler.engine_client.generate.call_args.kwargs["prompt"]
    assert prompt["multi_modal_data"]["image"] == images


@pytest.mark.asyncio
async def test_failed_second_image_never_generates_from_first(image_request_handler):
    """An incomplete edit must not silently succeed using only its first image."""
    handler = image_request_handler
    handler.engine_client.engine.od_config.model_class_name = "Flux2KleinPipeline"
    handler._image_edit_loader.load_image = AsyncMock(
        side_effect=[Image.new("RGB", (2, 2)), ValueError("secret")]
    )
    metadata = SimpleNamespace(
        supports_multimodal_inputs=True, max_multimodal_image_inputs=4
    )
    with patch(
        "dynamo.vllm.omni.image_edit.get_diffusion_model_metadata",
        return_value=metadata,
    ):
        with pytest.raises(InvalidArgument, match=r"input_reference\[1\]"):
            async for _ in handler._generate_openai_mode(
                {
                    "prompt": "edit",
                    "input_reference": [
                        "https://example.com/a",
                        "https://example.com/b",
                    ],
                },
                None,
                "multi-ref",
            ):
                pass
    handler.engine_client.generate.assert_not_called()


@pytest.mark.asyncio
async def test_context_stop_cancels_stalled_reference_download(
    image_request_handler, monkeypatch
):
    """A client disconnect must end a stalled reference download promptly,
    start no later download, and never reach generation."""
    handler = image_request_handler
    handler.engine_client.engine.od_config.model_class_name = "Flux2KleinPipeline"
    started, released = asyncio.Event(), asyncio.Event()

    async def stalled_fetch(*args, **kwargs):
        """Hold the download open and record when cancellation releases it."""
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            released.set()

    fetch = AsyncMock(side_effect=stalled_fetch)
    monkeypatch.setattr("dynamo.common.multimodal.image_loader.fetch_bytes", fetch)
    killed = asyncio.get_running_loop().create_future()
    context = SimpleNamespace(async_killed_or_stopped=lambda: killed)
    metadata = SimpleNamespace(
        supports_multimodal_inputs=True, max_multimodal_image_inputs=4
    )

    async def run():
        """Consume the edit request so its download can be cancelled."""
        async for _ in handler._generate_openai_mode(
            {
                "prompt": "edit",
                "input_reference": ["https://8.8.8.8/slow", "https://8.8.8.8/next"],
            },
            context,
            "stalled-ref",
        ):
            pass

    with patch(
        "dynamo.vllm.omni.image_edit.get_diffusion_model_metadata",
        return_value=metadata,
    ):
        task = asyncio.create_task(run())
        await asyncio.wait_for(started.wait(), 1)
        killed.set_result(None)
        # Far below the loader's 30 s download timeout.
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 1)

    assert released.is_set()
    fetch.assert_awaited_once()
    assert not handler._image_edit_loader._inflight
    handler.engine_client.generate.assert_not_called()


@pytest.mark.asyncio
async def test_live_context_does_not_cancel_successful_edit(image_request_handler):
    """Watching the context must not disturb a healthy multi-image edit."""
    handler = image_request_handler
    handler.engine_client.engine.od_config.model_class_name = "Flux2KleinPipeline"
    images = [Image.new("RGB", (2, 2), color) for color in ["red", "blue"]]
    handler._image_edit_loader.load_image = AsyncMock(side_effect=images)
    killed = asyncio.get_running_loop().create_future()
    context = SimpleNamespace(async_killed_or_stopped=lambda: killed)
    metadata = SimpleNamespace(
        supports_multimodal_inputs=True, max_multimodal_image_inputs=4
    )
    with patch(
        "dynamo.vllm.omni.image_edit.get_diffusion_model_metadata",
        return_value=metadata,
    ):
        async for _ in handler._generate_openai_mode(
            {
                "prompt": "edit",
                "input_reference": ["https://example.com/a", "https://example.com/b"],
            },
            context,
            "live-ref",
        ):
            pass
    prompt = handler.engine_client.generate.call_args.kwargs["prompt"]
    assert prompt["multi_modal_data"]["image"] == images
    # The context watcher is torn down once preloading finishes.
    assert killed.cancelled()


class TestCmafStreaming:
    """The aggregated handler streams CMAF for the frontend's CMAF route, and only for it."""

    @staticmethod
    def _video_stage(label="image", frames=20, **attrs):
        """A diffusion stage output holding one generated clip.

        ``attrs`` are set on it as given, such as the engine's ``finished``.
        """
        import numpy as np

        return SimpleNamespace(
            final_output_type=label,
            images=[np.zeros((frames, 8, 8, 3), dtype=np.float32)],
            **attrs,
        )

    @staticmethod
    async def _run(request, stage_outputs, started=None):
        """Drive the handler over ``stage_outputs`` and collect the responses.

        Uses a real OutputFormatter; only the engine, the abort monitor and the
        input build are stubbed. ``started``, a list, gets an entry when the
        engine is asked to generate.
        """
        from dynamo.vllm.omni.output_formatter import OutputFormatter

        handler = _make_handler()
        handler.output_formatter = OutputFormatter(model_name="test-model")
        handler.config.output_modalities = ["video"]

        async def fake_generate(**kwargs):
            """Replay the scripted stage outputs as the engine's stream."""
            if started is not None:
                started.append(kwargs.get("request_id"))
            for stage_output in stage_outputs:
                yield stage_output

        handler.engine_client.generate = fake_generate

        @asynccontextmanager
        async def no_abort_monitor(context, request_id):
            """Abort monitor that never fires."""
            yield None

        handler._abort_monitor = no_abort_monitor
        handler.build_engine_inputs = _AsyncReturn(
            EngineInputs(
                prompt={"prompt": "a cat"},
                request_type=RequestType.VIDEO_GENERATION,
                fps=16,
                response_format="b64_json",
            )
        )
        return [
            chunk
            async for chunk in handler._generate_openai_mode(
                request, _live_context(), "req-1"
            )
        ]

    @staticmethod
    def _cmaf_request():
        """What the frontend's CMAF route forwards: the flag in ``extra_args``."""
        return {
            "prompt": "a cat",
            "model": "test-model",
            "extra_args": {"cmaf_stream": True},
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize("label", ["image", "video"])
    async def test_a_diffusion_output_is_streamed_under_either_label(
        self, fake_cmaf_encoder, label
    ):
        """The pinned vLLM-Omni labels Wan output ``video``; skipping it left the
        client with "Backend produced no CMAF frames"."""
        chunks = await self._run(self._cmaf_request(), [self._video_stage(label)])

        assert [chunk["cmaf"] for chunk in chunks] == [
            "cmaf:metadata",
            "cmaf:init",
            "cmaf:segment:1",
            "cmaf:segment:2",
            "cmaf:segment:3",
        ]
        assert fake_cmaf_encoder.enc.fps == 16
        assert fake_cmaf_encoder.enc.closed
        assert fake_cmaf_encoder.ready_checks == 1

    @pytest.mark.asyncio
    async def test_a_stage_without_frames_is_not_framed(self, fake_cmaf_encoder):
        """On a multi-stage pipeline only the diffusion stage has a CMAF form."""
        text_stage = SimpleNamespace(final_output_type="text", outputs=[])
        chunks = await self._run(
            self._cmaf_request(), [text_stage, self._video_stage("video", frames=8)]
        )

        assert [chunk["cmaf"] for chunk in chunks] == [
            "cmaf:metadata",
            "cmaf:init",
            "cmaf:segment:1",
        ]

    @pytest.mark.asyncio
    async def test_nothing_a_client_sends_selects_cmaf(self, fake_cmaf_encoder):
        """`/v1/videos` keeps its contract whatever the request body says.

        This is the request a client produces by sending the annotation an
        earlier design used, the flag as a top-level field, and its own
        ``extra_args``: the frontend never deserializes a client's
        ``extra_args`` and nests unknown fields under ``media_passthrough``.
        """
        request = {
            "prompt": "a cat",
            "model": "test-model",
            "nvext": {"annotations": ["cmaf", "cmaf_stream"]},
            "extra_args": {
                "media_passthrough": {
                    "cmaf_stream": True,
                    "extra_args": {"cmaf_stream": True},
                }
            },
        }
        with patch(
            "dynamo.vllm.omni.output_formatter.encode_to_video_bytes",
            return_value=b"complete-mp4",
        ):
            chunks = await self._run(request, [self._video_stage("video")])

        assert fake_cmaf_encoder.enc is None
        # The batch route encodes through imageio: it has no use for the check.
        assert fake_cmaf_encoder.ready_checks == 0
        assert len(chunks) == 1
        (response,) = chunks
        assert response["status"] == "completed" and response["progress"] == 100
        assert response["cmaf"] is None
        assert base64.b64decode(response["data"][0]["b64_json"]) == b"complete-mp4"

    @pytest.mark.asyncio
    async def test_an_encoder_failure_raises_instead_of_ending_the_stream(
        self, fake_cmaf_encoder
    ):
        """The frontend turns the raised error into the terminal error frame."""

        class _Failing(fake_cmaf_encoder.cls):
            async def finish(self):
                """Fail like an ffmpeg exit after frames went out."""
                raise RuntimeError("ffmpeg libvpx-vp9 CMAF encode failed (exit 1)")
                yield  # unreachable; keeps finish an async generator

        fake_cmaf_encoder.cls = _Failing
        with pytest.raises(RuntimeError, match="CMAF encode failed"):
            await self._run(self._cmaf_request(), [self._video_stage("video")])

        assert fake_cmaf_encoder.enc.closed

    @pytest.mark.asyncio
    async def test_the_encode_session_follows_the_request_context(
        self, fake_cmaf_encoder
    ):
        """The handler hands the request's cancellation signal to the stream."""
        from dynamo.vllm.omni.output_formatter import DiffusionFormatter

        seen = {}
        original = DiffusionFormatter.stream_cmaf

        def spy(self, stage_output, request_id, **ctx):
            seen.update(ctx)
            return original(self, stage_output, request_id, **ctx)

        with patch.object(DiffusionFormatter, "stream_cmaf", spy):
            await self._run(self._cmaf_request(), [self._video_stage("video")])

        assert callable(seen["cancelled"])
        assert seen["fps"] == 16

    @pytest.mark.asyncio
    async def test_a_worker_that_cannot_encode_refuses_before_generation(
        self, fake_cmaf_encoder, caplog
    ):
        """The ffmpeg binary and the segment length are checked first.

        Checked only when the encoder starts, a missing ffmpeg cost the whole
        generation before the request failed.
        """
        fake_cmaf_encoder.ready_error = RuntimeError(
            "CMAF streaming needs an ffmpeg binary, but '/usr/local/bin/ffmpeg' "
            "(from the default) is not an executable file."
        )
        started: list = []

        with caplog.at_level(logging.ERROR, logger="dynamo.vllm.omni.omni_handler"):
            with pytest.raises(RuntimeError, match="not an executable file"):
                await self._run(
                    self._cmaf_request(), [self._video_stage("video")], started
                )

        assert started == [], "the engine generated a clip that cannot be streamed"
        assert fake_cmaf_encoder.built == 0
        assert "CMAF request req-1 refused before generation" in caplog.text

    @pytest.mark.asyncio
    async def test_a_partial_engine_output_is_refused(self, fake_cmaf_encoder):
        """A chunk of a clip still being generated is not a clip to stream.

        vLLM-Omni's ``streaming_output`` makes some pipelines emit one output
        per chunk. An encoder session for each would send the client a new init
        segment, and restart the segment numbers, with every chunk; so the
        first chunk fails the request, before any encoder starts.
        """
        chunk = self._video_stage("video", frames=8, finished=False)
        final = self._video_stage("video", frames=8, finished=True)

        with pytest.raises(RuntimeError, match="partial video output"):
            await self._run(self._cmaf_request(), [chunk, final])

        assert fake_cmaf_encoder.built == 0

    @pytest.mark.asyncio
    async def test_a_second_video_output_is_refused(self, fake_cmaf_encoder):
        """One request is one stream, whatever the engine returns after it."""
        outputs = [
            self._video_stage("video", frames=8, finished=True),
            self._video_stage("video", frames=8, finished=True),
        ]

        with pytest.raises(RuntimeError, match="second video output"):
            await self._run(self._cmaf_request(), outputs)

        # The first clip was streamed and its session closed; no second session.
        assert fake_cmaf_encoder.built == 1
        assert fake_cmaf_encoder.enc.closed
