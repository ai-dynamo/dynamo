#  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#  SPDX-License-Identifier: Apache-2.0

"""Unit tests for vLLM processor components.

Tests for the tool-stripping behaviour of _prepare_request when
tool_choice='none' and the exclude_tools_when_tool_choice_none flag.
"""

import inspect
import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from _routed_engine_fakes import FakeRoutedEngine as _FakeRoutedEngine
from _routed_engine_fakes import FakeRoutedItem
from _routed_engine_fakes import reported_tokens as _reported_tokens
from _thinking_parity import THINKING_PARITY_CASES
from _tool_guidance_parity import (
    TOOL_GUIDANCE_PARITY_CASES,
    assistant_response_format,
    classify_guidance_source,
    parity_tool,
    tool_choice_value,
)
from huggingface_hub import constants as hf_constants
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
from vllm.config import DeviceConfig
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionToolsParam,
)
from vllm.reasoning import ReasoningParserManager
from vllm.sampling_params import (
    RequestOutputKind,
    SamplingParams,
    StructuredOutputsParams,
)
from vllm.tool_parsers import ToolParser, ToolParserManager
from vllm.tool_parsers.qwen3_engine_tool_parser import Qwen3EngineToolParser
from vllm.v1.engine import EngineCoreOutput, EngineCoreRequest, FinishReason
from vllm.v1.engine.output_processor import OutputProcessor

from dynamo._core import _raise_routed_http_error
from dynamo.common.constants import IMAGE_FETCH_ERROR_MESSAGES
from dynamo.common.utils.guided_json import admits_only_empty_object
from dynamo.frontend import prepost as prepost_module
from dynamo.frontend.prepost import (
    StreamingPostProcessor,
    _prepare_request,
    build_tool_call_guided_decoding,
    is_gemma4_parser_pair,
)
from dynamo.llm.exceptions import (
    HttpError,
    InvalidArgument,
    RoutedEngineError,
    WorkerUnavailable,
)

# NOTE: dynamo.frontend.vllm_processor is imported lazily inside the tests that
# need it (and via the real_vllm_processor_module fixture). Importing it at module
# top level would run its `from vllm.tasks import ...` /
# `from vllm.v1.engine.parallel_sampling import ...` imports during pytest
# collection, which breaks the pytest-marker-report pre-commit hook (its vllm
# stub list does not cover those submodules).

# Needs vllm packages, but never touches a GPU.
pytestmark = [
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.gpu_0,
    # This file builds a real tokenizer. The marker declares it in the session
    # predownload manifest (tests/conftest.py), which is what keeps it fetchable
    # on a lane that predownloads and flips HF_HUB_OFFLINE; the CPU lane has no
    # predownload consumer today, so there it is fetched live.
    pytest.mark.model("Qwen/Qwen3-0.6B"),
    pytest.mark.xpu_1,
    pytest.mark.pre_merge,
    pytest.mark.profiled_vram_gib(0),
    pytest.mark.timeout(180),  # 0-GiB unit tests, floor 180s
]

MODEL = "Qwen/Qwen3-0.6B"
_DEFAULT_MM_DATA = object()

TOOL_REQUEST = {
    "model": MODEL,
    "messages": [{"role": "user", "content": "Hello"}],
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                },
            },
        }
    ],
}


class TestDynamoJsonToolCallFallback:
    """Dynamo's forced-choice JSON fallback must emit OpenAI tool calls."""

    def _post_processor(
        self,
        tokenizer,
        *,
        tool_choice,
        stream_response,
        parallel_tool_calls=None,
        tool_parameters=None,
        tool_catalog_names=None,
    ):
        request = json.loads(json.dumps(TOOL_REQUEST))
        request["tool_choice"] = tool_choice
        if parallel_tool_calls is not None:
            request["parallel_tool_calls"] = parallel_tool_calls
        if tool_parameters is not None:
            request["tools"][0]["function"]["parameters"] = tool_parameters
        request, _, _, _, _ = _prepare_request(
            request,
            tokenizer=tokenizer,
            tool_parser_class=None,
        )
        return StreamingPostProcessor(
            tokenizer=tokenizer,
            request_for_sampling=request,
            sampling_params=SamplingParams(),
            prompt_token_ids=[],
            tool_parser=None,
            reasoning_parser_class=None,
            chat_template_kwargs={},
            stream_response=stream_response,
            uses_dynamo_json_tool_call_fallback=True,
            tool_catalog_names=tool_catalog_names,
        )

    @pytest.mark.parametrize("stream_response", [False, True])
    @pytest.mark.parametrize("name", ["get_weather", "other_tool"])
    def test_fallback_keeps_declared_calls_for_http_allowlist(
        self, tokenizer, stream_response, name
    ):
        post = self._post_processor(
            tokenizer,
            tool_choice="required",
            stream_response=stream_response,
            tool_catalog_names=frozenset({"get_weather", "other_tool"}),
        )
        text = json.dumps([{"name": name, "parameters": {}}])
        if stream_response:
            assert (
                post.process_output(
                    SimpleNamespace(
                        index=0,
                        text=text[:12],
                        token_ids=[],
                        finish_reason=None,
                        logprobs=None,
                    )
                )
                is None
            )
            text = text[12:]

        choice = post.process_output(
            SimpleNamespace(
                index=0,
                text=text,
                token_ids=[],
                finish_reason="stop",
                logprobs=None,
            )
        )

        assert choice["finish_reason"] == "tool_calls"
        assert "content" not in choice["delta"]
        assert choice["delta"]["tool_calls"][0]["function"]["name"] == name

    def test_streaming_required_choice_converts_json_to_tool_calls(self, tokenizer):
        post = self._post_processor(
            tokenizer, tool_choice="required", stream_response=True
        )

        assert (
            post.process_output(
                SimpleNamespace(
                    index=0,
                    text='[{"name":"get_weather","parameters":',
                    token_ids=[],
                    finish_reason=None,
                    logprobs=None,
                )
            )
            is None
        )

        choice = post.process_output(
            SimpleNamespace(
                index=0,
                text='{"city":"Paris"}}]',
                token_ids=[],
                finish_reason="stop",
                logprobs=None,
            )
        )

        assert choice["finish_reason"] == "tool_calls"
        assert "content" not in choice["delta"]
        tool_call = choice["delta"]["tool_calls"][0]
        assert tool_call["function"] == {
            "name": "get_weather",
            "arguments": '{"city":"Paris"}',
        }

    def test_non_streaming_named_choice_converts_json_to_tool_calls(self, tokenizer):
        post = self._post_processor(
            tokenizer,
            tool_choice={
                "type": "function",
                "function": {"name": "get_weather"},
            },
            stream_response=False,
        )

        choice = post.process_output(
            SimpleNamespace(
                index=0,
                text='{"city":"Paris"}',
                token_ids=[],
                finish_reason="stop",
                logprobs=None,
            )
        )

        assert choice["finish_reason"] == "tool_calls"
        assert "content" not in choice["delta"]
        assert choice["delta"]["tool_calls"][0]["function"] == {
            "name": "get_weather",
            "arguments": '{"city":"Paris"}',
        }

    def test_invalid_fallback_output_is_returned_as_content(self, tokenizer):
        post = self._post_processor(
            tokenizer, tool_choice="required", stream_response=True
        )

        choice = post.process_output(
            SimpleNamespace(
                index=0,
                text='[{"name":"get_weather","parameters":',
                token_ids=[],
                finish_reason="length",
                logprobs=None,
            )
        )

        assert choice["finish_reason"] == "length"
        assert choice["delta"] == {
            "role": "assistant",
            "content": '[{"name":"get_weather","parameters":',
        }

    def test_multiple_fallback_tool_calls_respect_parallel_setting(self, tokenizer):
        post = self._post_processor(
            tokenizer,
            tool_choice="required",
            stream_response=False,
            parallel_tool_calls=False,
        )
        text = (
            '[{"name":"get_weather","parameters":{"city":"Paris"}},'
            '{"name":"get_weather","parameters":{"city":"London"}}]'
        )

        choice = post.process_output(
            SimpleNamespace(
                index=0,
                text=text,
                token_ids=[],
                finish_reason="stop",
                logprobs=None,
            )
        )

        assert choice["finish_reason"] == "stop"
        assert choice["delta"] == {"role": "assistant", "content": text}

    def test_non_finite_fallback_arguments_are_returned_as_content(self, tokenizer):
        post = self._post_processor(
            tokenizer, tool_choice="required", stream_response=False
        )
        text = '[{"name":"get_weather","parameters":{"temperature":NaN}}]'

        choice = post.process_output(
            SimpleNamespace(
                index=0,
                text=text,
                token_ids=[],
                finish_reason="stop",
                logprobs=None,
            )
        )

        assert choice is not None
        assert choice["finish_reason"] == "stop"
        assert choice["delta"] == {"role": "assistant", "content": text}

    def test_invalid_fallback_does_not_leave_partial_tool_state(self, tokenizer):
        post = self._post_processor(
            tokenizer, tool_choice="required", stream_response=False
        )
        text = (
            '[{"name":"get_weather","parameters":{"city":"Paris"}},'
            '{"name":"unknown","parameters":{}}]'
        )

        choice = post.process_output(
            SimpleNamespace(
                index=0,
                text=text,
                token_ids=[],
                finish_reason="stop",
                logprobs=None,
            )
        )

        assert choice is not None
        assert choice["finish_reason"] == "stop"
        assert choice["delta"] == {"role": "assistant", "content": text}
        assert post.in_progress_tool_calls == {}

    def test_named_choice_accepts_array_arguments(self, tokenizer):
        post = self._post_processor(
            tokenizer,
            tool_choice={
                "type": "function",
                "function": {"name": "get_weather"},
            },
            stream_response=False,
            tool_parameters={"type": "array", "items": {"type": "string"}},
        )

        choice = post.process_output(
            SimpleNamespace(
                index=0,
                text='["Paris","Seoul"]',
                token_ids=[],
                finish_reason="stop",
                logprobs=None,
            )
        )

        assert choice is not None
        assert choice["delta"]["tool_calls"][0]["function"]["arguments"] == (
            '["Paris","Seoul"]'
        )

    def test_required_choice_accepts_null_arguments(self, tokenizer):
        post = self._post_processor(
            tokenizer,
            tool_choice="required",
            stream_response=False,
            tool_parameters={"type": "null"},
        )

        choice = post.process_output(
            SimpleNamespace(
                index=0,
                text='[{"name":"get_weather","parameters":null}]',
                token_ids=[],
                finish_reason="stop",
                logprobs=None,
            )
        )

        assert choice is not None
        assert choice["delta"]["tool_calls"][0]["function"]["arguments"] == "null"

    def test_missing_parameters_are_returned_as_content(self, tokenizer):
        post = self._post_processor(
            tokenizer, tool_choice="required", stream_response=False
        )
        text = '[{"name":"get_weather"}]'

        choice = post.process_output(
            SimpleNamespace(
                index=0,
                text=text,
                token_ids=[],
                finish_reason="stop",
                logprobs=None,
            )
        )

        assert choice is not None
        assert choice["delta"] == {"role": "assistant", "content": text}

    def test_streaming_choices_keep_independent_json_buffers(self, tokenizer):
        post = self._post_processor(
            tokenizer, tool_choice="required", stream_response=True
        )

        for index in (0, 1):
            assert (
                post.process_output(
                    SimpleNamespace(
                        index=index,
                        text='[{"name":"get_weather","parameters":{"city":"',
                        token_ids=[],
                        finish_reason=None,
                        logprobs=None,
                    )
                )
                is None
            )

        choices = [
            post.process_output(
                SimpleNamespace(
                    index=index,
                    text=f'{city}"}}}}]',
                    token_ids=[],
                    finish_reason="stop",
                    logprobs=None,
                )
            )
            for index, city in ((1, "Seoul"), (0, "Paris"))
        ]

        for choice, (index, city) in zip(choices, ((1, "Seoul"), (0, "Paris"))):
            assert choice is not None
            assert choice["index"] == index
            assert choice["finish_reason"] == "tool_calls"
            assert choice["delta"]["tool_calls"][0]["function"]["arguments"] == (
                f'{{"city":"{city}"}}'
            )


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(MODEL)


# Qwen3's tokenizer has GLM's <think>/</think> markers, so the real vLLM GLM
# parser runs on these prompts. Only the tail matters to the reasoning state.
_GLM_PROMPT_PREFIX = "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
_GLM_OPEN_PROMPT = _GLM_PROMPT_PREFIX + "<think>\n"
_GLM_CLOSED_PROMPT = _GLM_PROMPT_PREFIX + "<think>\n\n</think>\n\n"


# ---------------------------------------------------------------------------
# _prepare_request: tool_choice=none tool-stripping
# ---------------------------------------------------------------------------


class TestPrepareRequestToolStripping:  # FRONTEND.1 + FRONTEND.3 — tool stripping when tool_choice=none on chat-template input
    """Test that _prepare_request strips/keeps tools based on the flag."""

    def test_tool_choice_none_strips_tools_from_template(self, tokenizer):
        """When exclude flag is on and tool_choice=none, tools are excluded from template kwargs."""
        _, _, _, _, chat_params = _prepare_request(
            {**TOOL_REQUEST, "tool_choice": "none"},
            tokenizer=tokenizer,
            tool_parser_class=None,
            exclude_tools_when_tool_choice_none=True,
        )
        assert (
            chat_params.chat_template_kwargs["tools"] is None
        ), "tool_choice=none with exclude flag should strip tools from template"

    def test_tool_choice_none_keeps_tools_when_flag_off(self, tokenizer):
        """When exclude flag is off, tool_choice=none still includes tools in template kwargs."""
        _, _, _, _, chat_params = _prepare_request(
            {**TOOL_REQUEST, "tool_choice": "none"},
            tokenizer=tokenizer,
            tool_parser_class=None,
            exclude_tools_when_tool_choice_none=False,
        )
        tools = chat_params.chat_template_kwargs["tools"]
        assert (
            tools is not None and len(tools) == 1
        ), "tool_choice=none with flag off should keep tools in template"

    def test_tool_choice_auto_keeps_tools(self, tokenizer):
        """tool_choice=auto should always include tools regardless of flag."""
        _, _, _, _, chat_params = _prepare_request(
            {**TOOL_REQUEST, "tool_choice": "auto"},
            tokenizer=tokenizer,
            tool_parser_class=None,
            exclude_tools_when_tool_choice_none=True,
        )
        tools = chat_params.chat_template_kwargs["tools"]
        assert (
            tools is not None and len(tools) == 1
        ), "tool_choice=auto should keep tools in template"

    def test_tool_choice_required_keeps_tools(self, tokenizer):
        """tool_choice=required should always include tools regardless of flag."""
        _, _, _, _, chat_params = _prepare_request(
            {**TOOL_REQUEST, "tool_choice": "required"},
            tokenizer=tokenizer,
            tool_parser_class=None,
            exclude_tools_when_tool_choice_none=True,
        )
        tools = chat_params.chat_template_kwargs["tools"]
        assert (
            tools is not None and len(tools) == 1
        ), "tool_choice=required should keep tools in template"

    def test_no_tools_in_request(self, tokenizer):
        """Request without tools should produce None tools in template kwargs."""
        _, _, _, _, chat_params = _prepare_request(
            {"model": MODEL, "messages": [{"role": "user", "content": "Hello"}]},
            tokenizer=tokenizer,
            tool_parser_class=None,
            exclude_tools_when_tool_choice_none=True,
        )
        assert (
            chat_params.chat_template_kwargs["tools"] is None
        ), "No tools in request should produce None tools in template"


class TestChatTemplateArgsPassthrough:
    """Per-request chat template kwargs must survive into the rendered template.

    pythonize serializes the request field under its Rust name
    ``chat_template_args`` (serde ``alias`` is deserialize-only), so the vLLM
    processor must read that key, not only vLLM's native ``chat_template_kwargs``.
    """

    def test_chat_template_args_reaches_template(self, tokenizer):
        """Kwargs keyed as chat_template_args (the pythonize'd key) reach the template."""
        _, _, _, _, chat_params = _prepare_request(
            {
                "model": MODEL,
                "messages": [{"role": "user", "content": "Hello"}],
                "chat_template_args": {"enable_thinking": False},
            },
            tokenizer=tokenizer,
            tool_parser_class=None,
        )
        assert (
            chat_params.chat_template_kwargs.get("enable_thinking") is False
        ), "chat_template_args must be forwarded to the chat template"

    def test_chat_template_kwargs_native_key_still_works(self, tokenizer):
        """The vLLM-native chat_template_kwargs key keeps working."""
        _, _, _, _, chat_params = _prepare_request(
            {
                "model": MODEL,
                "messages": [{"role": "user", "content": "Hello"}],
                "chat_template_kwargs": {"enable_thinking": False},
            },
            tokenizer=tokenizer,
            tool_parser_class=None,
        )
        assert (
            chat_params.chat_template_kwargs.get("enable_thinking") is False
        ), "native chat_template_kwargs must be forwarded to the chat template"

    def test_nested_reasoning_effort_is_not_clobbered(self, tokenizer):
        """A reasoning_effort nested in template kwargs survives the top-level default."""
        _, _, _, _, chat_params = _prepare_request(
            {
                "model": MODEL,
                "messages": [{"role": "user", "content": "Hello"}],
                "chat_template_args": {"reasoning_effort": "high"},
            },
            tokenizer=tokenizer,
            tool_parser_class=None,
        )
        assert (
            chat_params.chat_template_kwargs.get("reasoning_effort") == "high"
        ), "nested reasoning_effort must not be overwritten by an absent top-level field"

    def test_top_level_reasoning_effort_wins_over_nested(self, tokenizer):
        """An explicit top-level reasoning_effort overrides a nested one."""
        _, _, _, _, chat_params = _prepare_request(
            {
                "model": MODEL,
                "messages": [{"role": "user", "content": "Hello"}],
                "reasoning_effort": "low",
                "chat_template_args": {"reasoning_effort": "high"},
            },
            tokenizer=tokenizer,
            tool_parser_class=None,
        )
        assert chat_params.chat_template_kwargs.get("reasoning_effort") == "low"

    def test_reserved_render_key_in_template_args_does_not_crash(self, tokenizer):
        """A renderer-reserved key nested in template kwargs must not raise TypeError."""
        _, _, _, _, chat_params = _prepare_request(
            {
                "model": MODEL,
                "messages": [{"role": "user", "content": "Hello"}],
                "chat_template_args": {"documents": [{"text": "doc"}]},
            },
            tokenizer=tokenizer,
            tool_parser_class=None,
        )
        # Renderer-managed value wins over the client's nested key (no crash either).
        assert chat_params.chat_template_kwargs["documents"] is None


class TestMultimodalFeatureMetadata:
    def _feature(
        self, modality, mm_hash, offset, length, data=_DEFAULT_MM_DATA, is_embed=None
    ):
        return SimpleNamespace(
            modality=modality,
            mm_hash=mm_hash,
            data=data,
            mm_position=SimpleNamespace(
                offset=offset,
                length=length,
                is_embed=is_embed,
            ),
        )

    def test_groups_hashes_and_placeholders_by_modality(self):
        from dynamo.frontend.vllm_processor import _group_mm_feature_metadata

        features = [
            self._feature("image", "image_hash", 4, 8),
            self._feature("audio", "audio_hash", 20, 6),
        ]

        (
            flat_hashes,
            flat_placeholders,
            hashes_by_modality,
            placeholders_by_modality,
        ) = _group_mm_feature_metadata(features)

        assert flat_hashes == []
        assert flat_placeholders == []
        assert hashes_by_modality == {
            "image": ["image_hash"],
            "audio": ["audio_hash"],
        }
        assert placeholders_by_modality == {
            "image": [(4, 8)],
            "audio": [(20, 6)],
        }

    def test_image_only_metadata_keeps_legacy_flat_fields(self):
        from dynamo.frontend.vllm_processor import _group_mm_feature_metadata

        features = [
            self._feature("image", "image_hash_0", 4, 8),
            self._feature("image", "image_hash_1", 20, 6),
        ]

        (
            flat_hashes,
            flat_placeholders,
            hashes_by_modality,
            placeholders_by_modality,
        ) = _group_mm_feature_metadata(features)

        assert flat_hashes == ["image_hash_0", "image_hash_1"]
        assert flat_placeholders == [(4, 8), (20, 6)]
        assert hashes_by_modality == {"image": ["image_hash_0", "image_hash_1"]}
        assert placeholders_by_modality == {"image": [(4, 8), (20, 6)]}

    def test_placeholder_metadata_preserves_is_embed_mask(self):
        from dynamo.frontend.vllm_processor import _group_mm_feature_metadata

        mask = [False, True, True, False]
        features = [
            self._feature("image", "image_hash", 4, 4, is_embed=mask),
        ]

        _, flat_placeholders, _, placeholders_by_modality = _group_mm_feature_metadata(
            features
        )

        expected = {"offset": 4, "length": 4, "is_embed": mask}
        assert flat_placeholders == [expected]
        assert placeholders_by_modality == {"image": [expected]}

    def test_missing_hash_skips_only_that_feature(self):
        from dynamo.frontend.vllm_processor import _group_mm_feature_metadata

        features = [
            self._feature("image", "image_hash", 4, 8),
            self._feature("image", None, 20, 8),
        ]

        assert _group_mm_feature_metadata(features) == (
            ["image_hash"],
            [(4, 8)],
            {"image": ["image_hash"]},
            {"image": [(4, 8)]},
        )

    def test_single_transfer_modality_rejects_mixed_features(self):
        from dynamo.frontend.vllm_processor import _single_transfer_modality

        assert (
            _single_transfer_modality(
                [
                    self._feature("image", "image_hash", 4, 8),
                    self._feature("audio", "audio_hash", 20, 6),
                ]
            )
            is None
        )
        assert (
            _single_transfer_modality(
                [
                    self._feature("image", "image_hash_0", 4, 8),
                    self._feature("image", "image_hash_1", 20, 8),
                ]
            )
            == "image"
        )


@pytest.mark.asyncio
async def test_prepare_mm_routing_skips_single_modality_transfer_for_mixed_features(
    vllm_processor_module,
    monkeypatch,
):
    def fail_sender():
        raise AssertionError("mixed-modality requests must not construct a sender")

    monkeypatch.setattr(vllm_processor_module, "MmKwargsShmSender", fail_sender)

    processor = vllm_processor_module.VllmProcessor.__new__(
        vllm_processor_module.VllmProcessor
    )
    processor.block_size = 16
    processor.nixl_mm_enabled = True
    processor.use_shm_transfer = True
    processor._sender = None

    def feature(modality, mm_hash, offset, length):
        return SimpleNamespace(
            modality=modality,
            mm_hash=mm_hash,
            data=object(),
            mm_position=SimpleNamespace(offset=offset, length=length),
        )

    vllm_preproc = SimpleNamespace(
        prompt_token_ids=list(range(32)),
        mm_features=[
            feature("image", "a" * 64, 0, 16),
            feature("audio", "b" * 64, 16, 8),
        ],
    )
    dynamo_preproc = {}

    mm_routing_info, cleanup_items, transferred = await processor._prepare_mm_routing(
        vllm_preproc,
        dynamo_preproc,
    )

    assert mm_routing_info is not None
    assert cleanup_items == []
    assert transferred is False
    assert dynamo_preproc["extra_args"]["mm_hashes"] == []
    assert dynamo_preproc["extra_args"]["mm_hashes_by_modality"] == {
        "image": ["a" * 64],
        "audio": ["b" * 64],
    }


@pytest.mark.asyncio
async def test_prepare_mm_routing_does_not_forward_hashes_without_exact_routing(
    vllm_processor_module,
    monkeypatch,
):
    monkeypatch.setattr(
        vllm_processor_module,
        "build_mm_routing_info_from_features",
        lambda *_, **__: None,
    )

    processor = vllm_processor_module.VllmProcessor.__new__(
        vllm_processor_module.VllmProcessor
    )
    processor.block_size = 16
    processor.nixl_mm_enabled = False
    processor.use_shm_transfer = True
    processor._sender = None

    vllm_preproc = SimpleNamespace(
        prompt_token_ids=list(range(16)),
        mm_features=[
            SimpleNamespace(
                modality="image",
                mm_hash="a" * 64,
                data=object(),
                mm_position=SimpleNamespace(offset=0, length=16),
            )
        ],
    )
    dynamo_preproc = {}

    mm_routing_info, cleanup_items, transferred = await processor._prepare_mm_routing(
        vllm_preproc,
        dynamo_preproc,
    )

    assert mm_routing_info is None
    assert cleanup_items == []
    assert transferred is False
    assert "mm_hashes" not in dynamo_preproc["extra_args"]
    assert "mm_hashes_by_modality" not in dynamo_preproc["extra_args"]


@pytest.mark.asyncio
async def test_prepare_mm_routing_processor_kwargs_keep_transfer_but_skip_exact_routing(
    vllm_processor_module,
    monkeypatch,
):
    def fail_routing(*args, **kwargs):
        raise AssertionError("processor kwargs must disable exact MM routing")

    monkeypatch.setattr(
        vllm_processor_module,
        "build_mm_routing_info_from_features",
        fail_routing,
    )

    processor = vllm_processor_module.VllmProcessor.__new__(
        vllm_processor_module.VllmProcessor
    )
    processor.block_size = 16
    processor.nixl_mm_enabled = True
    processor.use_shm_transfer = True
    processor._sender = SimpleNamespace(
        prepare=AsyncMock(
            return_value=({"mm_kwargs_shm": {"modality": "image"}}, ["cleanup"])
        )
    )

    vllm_preproc = SimpleNamespace(
        prompt_token_ids=list(range(16)),
        mm_features=[
            SimpleNamespace(
                modality="image",
                mm_hash="a" * 64,
                data=object(),
                mm_position=SimpleNamespace(offset=0, length=16),
            )
        ],
    )
    dynamo_preproc = {}

    mm_routing_info, cleanup_items, transferred = await processor._prepare_mm_routing(
        vllm_preproc,
        dynamo_preproc,
        mm_processor_kwargs={"max_pixels": 4096},
    )

    assert mm_routing_info is None
    assert cleanup_items == ["cleanup"]
    assert transferred is True
    assert "mm_hashes" not in dynamo_preproc["extra_args"]
    assert "mm_hashes_by_modality" not in dynamo_preproc["extra_args"]
    assert dynamo_preproc["extra_args"]["mm_kwargs_shm"] == {"modality": "image"}
    assert dynamo_preproc["extra_args"]["mm_placeholders"] == [(0, 16)]
    assert dynamo_preproc["extra_args"]["expanded_token_ids"] == list(range(16))


@pytest.mark.asyncio
@pytest.mark.multimodal
async def test_prepare_mm_routing_opaque_uuid_skips_routing_and_transfer(
    vllm_processor_module,
    monkeypatch,
):
    def fail_routing(*args, **kwargs):
        raise AssertionError("opaque user UUIDs must not be parsed as routing hashes")

    monkeypatch.setattr(
        vllm_processor_module,
        "build_mm_routing_info_from_features",
        fail_routing,
    )

    def fail_sender():
        raise AssertionError("opaque user UUIDs must be processed by the worker")

    monkeypatch.setattr(vllm_processor_module, "MmKwargsShmSender", fail_sender)

    processor = vllm_processor_module.VllmProcessor.__new__(
        vllm_processor_module.VllmProcessor
    )
    processor.block_size = 16
    processor.nixl_mm_enabled = True
    processor.use_shm_transfer = True
    processor._sender = None

    feature_hash = "derived-from-uuid-and-processor-kwargs"
    vllm_preproc = SimpleNamespace(
        prompt_token_ids=list(range(16)),
        mm_features=[
            SimpleNamespace(
                modality="image",
                mm_hash=feature_hash,
                data=object(),
                mm_position=SimpleNamespace(offset=0, length=16),
            )
        ],
    )
    dynamo_preproc = {"multi_modal_uuids": {"image_url": ["opaque-user-key"]}}

    mm_routing_info, cleanup_items, transferred = await processor._prepare_mm_routing(
        vllm_preproc,
        dynamo_preproc,
    )

    assert mm_routing_info is None
    assert cleanup_items == []
    assert transferred is False
    assert "extra_args" not in dynamo_preproc


class TestReasoningParserMetadata:
    def test_no_reasoning_parser_returns_none(self):
        from dynamo.frontend.vllm_processor import _build_reasoning_parser_metadata

        metadata = _build_reasoning_parser_metadata(
            None,
            object(),
            {},
            SimpleNamespace(include_reasoning=True),
            [1, 2, 3],
        )

        assert metadata.engine_reasoning_ended is None
        assert metadata.response_reasoning_ended is None
        assert metadata.parser_kwargs is None

    @pytest.mark.parametrize("backend_defers_grammar", [False, True])
    def test_include_reasoning_false_preserves_configured_json_deferral(
        self, backend_defers_grammar
    ):
        from dynamo.frontend.vllm_processor import _build_reasoning_parser_metadata

        class FakeReasoningParser:
            def __init__(self, tokenizer, *, chat_template_kwargs, model_config=None):
                self.tokenizer = tokenizer
                self.chat_template_kwargs = chat_template_kwargs

            def is_reasoning_end(self, prompt_token_ids):
                return prompt_token_ids == [9, 9]

        metadata = _build_reasoning_parser_metadata(
            FakeReasoningParser,
            object(),
            {"reasoning_effort": "low"},
            SimpleNamespace(include_reasoning=False),
            [1, 2, 3],
            guided_decoding={"json": {"type": "object"}},
            backend_defers_grammar=backend_defers_grammar,
        )

        assert metadata.engine_reasoning_ended is not backend_defers_grammar
        assert metadata.response_reasoning_ended is False
        assert metadata.parser_kwargs == {
            "chat_template_kwargs": {"reasoning_effort": "low"}
        }

    def test_parser_receives_chat_template_kwargs(self):
        from dynamo.frontend.vllm_processor import _build_reasoning_parser_metadata

        class FakeReasoningParser:
            def __init__(self, tokenizer, *, chat_template_kwargs, model_config=None):
                self.tokenizer = tokenizer
                self.chat_template_kwargs = chat_template_kwargs

            def is_reasoning_end(self, prompt_token_ids):
                return prompt_token_ids == [9, 9]

        tokenizer = object()
        metadata = _build_reasoning_parser_metadata(
            FakeReasoningParser,
            tokenizer,
            {"reasoning_effort": "high"},
            SimpleNamespace(include_reasoning=True),
            [9, 9],
        )

        assert metadata.engine_reasoning_ended is True
        assert metadata.response_reasoning_ended is True
        assert metadata.parser_kwargs == {
            "chat_template_kwargs": {"reasoning_effort": "high"}
        }

    @staticmethod
    def _glm_metadata(
        tokenizer,
        parser_name,
        prompt_text,
        chat_template_kwargs,
        **request_fields,
    ):
        """Read reasoning controls for a real GLM parser and a chosen prompt tail."""
        from vllm.reasoning import ReasoningParserManager

        from dynamo.frontend.vllm_processor import _build_reasoning_parser_metadata

        request = SimpleNamespace(
            **{
                "include_reasoning": True,
                "add_generation_prompt": True,
                "continue_final_message": False,
                **request_fields,
            }
        )
        return _build_reasoning_parser_metadata(
            ReasoningParserManager.get_reasoning_parser(parser_name),
            tokenizer,
            chat_template_kwargs,
            request,
            tokenizer.encode(prompt_text, add_special_tokens=False),
        )

    # Mirrors glm_generation_reasoning_follows_rendered_prompt in preprocessor.rs.
    @pytest.mark.parametrize(
        "trailing_whitespace",
        ["", "\n " * 64, "\u2003" * 64],
        ids=["short-tail", "long-tail", "multibyte-whitespace"],
    )
    @pytest.mark.parametrize("requested", [False, True])
    @pytest.mark.parametrize("control", ["enable_thinking", "thinking"])
    @pytest.mark.parametrize("prompt_open", [True, False], ids=["open", "closed"])
    @pytest.mark.parametrize("parser_name", ["glm45", "glm47"])
    def test_glm_reasoning_follows_rendered_prompt(
        self,
        tokenizer,
        parser_name,
        prompt_open,
        control,
        requested,
        trailing_whitespace,
    ):
        """GLM worker controls must follow the template when request flags disagree."""
        chat_template_kwargs = {control: requested, "reasoning_effort": "low"}
        metadata = self._glm_metadata(
            tokenizer,
            parser_name,
            (_GLM_OPEN_PROMPT if prompt_open else _GLM_CLOSED_PROMPT)
            + trailing_whitespace,
            chat_template_kwargs,
        )

        assert metadata.engine_reasoning_ended is (not prompt_open)
        assert metadata.response_reasoning_ended is (not prompt_open)
        assert metadata.parser_kwargs == {
            "chat_template_kwargs": {
                "reasoning_effort": "low",
                "thinking": prompt_open,
                "enable_thinking": prompt_open,
            }
        }
        assert chat_template_kwargs == {control: requested, "reasoning_effort": "low"}

    @pytest.mark.parametrize("parser_name", ["glm45", "glm47"])
    def test_glm_open_prompt_keeps_hidden_reasoning_active(
        self, tokenizer, parser_name
    ):
        """Hiding reasoning must not start the worker's grammar before </think>."""
        metadata = self._glm_metadata(
            tokenizer,
            parser_name,
            _GLM_OPEN_PROMPT,
            {"enable_thinking": False},
            include_reasoning=False,
        )

        assert metadata.engine_reasoning_ended is False
        assert metadata.response_reasoning_ended is False

    def test_kv_router_copies_reasoning_metadata_to_extra_args(self):
        from dynamo.frontend.vllm_processor import _inject_routing_metadata

        kv_kwargs = {"extra_args": {"mm_hashes": [123]}}
        _inject_routing_metadata(
            {
                "reasoning_ended": False,
                "reasoning_parser_kwargs": {
                    "chat_template_kwargs": {"reasoning_effort": "high"}
                },
            },
            kv_kwargs,
        )

        assert kv_kwargs["extra_args"] == {
            "mm_hashes": [123],
            "reasoning_ended": False,
            "reasoning_parser_kwargs": {
                "chat_template_kwargs": {"reasoning_effort": "high"}
            },
        }


class TestReasoningParserOutputCapability:
    def test_harmony_note_only_for_gptoss(self):
        from dynamo.frontend.vllm_processor import (
            _ensure_reasoning_parser_output_capable,
        )

        class BoundaryOnlyParser:
            def __init__(self, tokenizer, *args, **kwargs):
                pass

            def extract_reasoning_streaming(self, *args):
                raise NotImplementedError("boundary detection only")

        with pytest.raises(RuntimeError, match="boundary detection") as exc_info:
            _ensure_reasoning_parser_output_capable(
                "future_parser", BoundaryOnlyParser, object(), {}, None
            )
        assert "HarmonyParser" not in str(exc_info.value)

        with pytest.raises(RuntimeError, match="HarmonyParser"):
            _ensure_reasoning_parser_output_capable(
                "openai_gptoss", BoundaryOnlyParser, object(), {}, None
            )

    def test_output_capable_parser_accepted(self):
        from dynamo.frontend.vllm_processor import (
            _ensure_reasoning_parser_output_capable,
        )

        class WorkingParser:
            def __init__(self, tokenizer, *args, **kwargs):
                pass

            def extract_reasoning_streaming(self, *args):
                return None

        _ensure_reasoning_parser_output_capable(
            "fake", WorkingParser, object(), {}, None
        )

    def test_probe_tolerates_other_empty_input_failures(self):
        from dynamo.frontend.vllm_processor import (
            _ensure_reasoning_parser_output_capable,
        )

        class PickyParser:
            def __init__(self, tokenizer, *args, **kwargs):
                pass

            def extract_reasoning_streaming(self, *args):
                raise IndexError("empty input")

        _ensure_reasoning_parser_output_capable("fake", PickyParser, object(), {}, None)

    def test_incompatible_signature_rejected(self):
        from dynamo.frontend.vllm_processor import (
            _ensure_reasoning_parser_output_capable,
        )

        class WrongSignatureParser:
            def __init__(self, tokenizer, *args, **kwargs):
                pass

            def extract_reasoning_streaming(self, delta_text):
                return None

        with pytest.raises(RuntimeError, match="signature"):
            _ensure_reasoning_parser_output_capable(
                "fake", WrongSignatureParser, object(), {}, None
            )

    def test_real_gptoss_parser_rejected(self):
        pytest.importorskip("vllm.reasoning.gptoss_reasoning_parser")
        from vllm.reasoning import ReasoningParserManager

        from dynamo.frontend.vllm_processor import (
            _ensure_reasoning_parser_output_capable,
        )

        class GptOssTokenizer:
            vocab = {"<|end|>": 1}
            encoded = {
                "<|channel|>final": [2],
                "<|message|>": [3],
                "<|start|>assistant<|channel|>final<|message|>": [4],
            }

            def encode(self, text, *args, **kwargs):
                return self.encoded[text]

            def get_vocab(self):
                return self.vocab

        parser_class = ReasoningParserManager.get_reasoning_parser("openai_gptoss")
        with pytest.raises(RuntimeError, match="openai_gptoss"):
            _ensure_reasoning_parser_output_capable(
                "openai_gptoss", parser_class, GptOssTokenizer(), {}, None
            )


@pytest.mark.asyncio
@pytest.mark.multimodal
async def test_build_engine_inputs_preserves_multimodal_uuids(
    vllm_processor_module,
):
    class Renderer:
        async def process_for_engine_async(self, prompt, arrival_time):
            assert prompt == {
                "prompt": "rendered prompt",
                "prompt_token_ids": [1, 2, 3],
                "multi_modal_data": {"image": [image]},
                "multi_modal_uuids": {"image": ["opaque-user-key"]},
                "cache_salt": "salt",
                "mm_processor_kwargs": {"do_sample_frames": False},
            }
            assert isinstance(arrival_time, float)
            return {"type": "multimodal", "mm_hashes": ["opaque-user-key"]}

    image = object()
    engine_inputs = await vllm_processor_module._build_engine_inputs(
        Renderer(),
        {
            "prompt": "rendered prompt",
            "multi_modal_data": {"image": [image]},
            "multi_modal_uuids": {"image": ["opaque-user-key"]},
        },
        [1, 2, 3],
        cache_salt="salt",
        mm_processor_kwargs={"do_sample_frames": False},
    )

    assert engine_inputs == {
        "type": "multimodal",
        "mm_hashes": ["opaque-user-key"],
    }


@pytest.mark.asyncio
@pytest.mark.multimodal
async def test_build_engine_inputs_defers_uuid_only_processing_to_worker(
    vllm_processor_module,
):
    class Renderer:
        async def process_for_engine_async(self, prompt, arrival_time):
            assert prompt == {
                "prompt": "rendered prompt",
                "prompt_token_ids": [1, 2, 3],
                "cache_salt": "salt",
                "mm_processor_kwargs": {"do_sample_frames": False},
            }
            assert isinstance(arrival_time, float)
            return {"type": "token", "prompt_token_ids": [1, 2, 3]}

    engine_inputs = await vllm_processor_module._build_engine_inputs(
        Renderer(),
        {
            "prompt": "rendered prompt",
            "multi_modal_data": {"image": [None]},
            "multi_modal_uuids": {"image": ["worker-cached-image"]},
        },
        [1, 2, 3],
        cache_salt="salt",
        mm_processor_kwargs={"do_sample_frames": False},
        defer_multimodal_processing=True,
    )

    assert engine_inputs == {"type": "token", "prompt_token_ids": [1, 2, 3]}


@pytest.mark.multimodal
def test_normalize_vllm_image_parts_defaults_detail_without_lifting_nested_uuid(
    vllm_processor_module,
) -> None:
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "https://example.com/image.png",
                        "detail": None,
                        "uuid": "92b888ad-e64a-478f-b688-5091e16544e3",
                    },
                }
            ],
        }
    ]

    vllm_processor_module._normalize_vllm_image_parts(messages)

    part = messages[0]["content"][0]
    assert "uuid" not in part
    assert part["image_url"]["detail"] == "auto"


class _FakeOutputProcessor:
    def __init__(self):
        self.request_states = {}
        self.added_requests = []
        self.aborted_requests = []

    def add_request(self, preproc, *args, **kwargs):
        self.added_requests.append((preproc, args, kwargs))
        self.request_states[preproc.request_id] = object()

    def process_outputs(self, outputs):
        return SimpleNamespace(
            reqs_to_abort=[],
            request_outputs=[SimpleNamespace(outputs=[SimpleNamespace(index=0)])],
        )

    def abort_requests(self, request_ids, internal=False):
        self.aborted_requests.append((request_ids, internal))
        for request_id in request_ids:
            self.request_states.pop(request_id, None)


class _FakePostProcessor:
    reasoning_token_total = 0

    def process_output(self, output):
        return {
            "index": output.index,
            "delta": {"content": "x"},
            "finish_reason": None,
        }


class _FakeContext:
    def __init__(self, request_id="ctx-request"):
        self._request_id = request_id

    def id(self):
        return self._request_id


@pytest.fixture
def real_vllm_processor_module():
    """Defer real vLLM imports until execution so marker collection stays light."""
    import dynamo.frontend.vllm_processor as module

    return module


@pytest.fixture
def vllm_processor_module(monkeypatch, real_vllm_processor_module):
    """Replace engine-facing types while retaining real frontend orchestration."""
    module = real_vllm_processor_module

    class FakeEngineCoreOutput:
        __struct_fields__ = ()

        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    monkeypatch.setattr(module, "EngineCoreOutput", FakeEngineCoreOutput)
    monkeypatch.setattr(module._nvtx, "start_range", lambda *args, **kwargs: object())
    monkeypatch.setattr(module._nvtx, "end_range", lambda rng: None)
    return module


@pytest.fixture
def cache_salt_processor(vllm_processor_module, monkeypatch):
    """Keep the real request-to-engine path, with model work replaced by fakes."""
    module = vllm_processor_module

    async def preprocess(request, **kwargs):
        return SimpleNamespace(
            request_for_sampling=prepost_module.ChatCompletionRequest.model_construct(
                **request
            ),
            tool_parser=None,
            chat_template_kwargs={},
            engine_prompt={"prompt": "Hello"},
            prompt_token_ids=[1, 2, 3],
            guided_decoding=None,
            uses_dynamo_json_tool_call_fallback=False,
        )

    monkeypatch.setattr(module, "preprocess_chat_request", preprocess)
    monkeypatch.setattr(
        module.InputProcessor, "assign_request_id", lambda request: None
    )
    monkeypatch.setattr(
        module, "StreamingPostProcessor", lambda **kwargs: _FakePostProcessor()
    )

    def make_processor(mm_features=None):
        def process_inputs(request_id, engine_inputs, sampling_params, supported_tasks):
            return SimpleNamespace(
                request_id=request_id,
                external_req_id=None,
                sampling_params=sampling_params,
                prompt_token_ids=engine_inputs["prompt_token_ids"],
                mm_features=mm_features,
            )

        routed_engine = _FakeRoutedEngine([])
        processor = module.VllmProcessor(
            tokenizer=SimpleNamespace(eos_token_id=2, all_special_tokens=[]),
            input_processor=SimpleNamespace(
                generation_config_fields={},
                renderer=SimpleNamespace(
                    process_for_engine_async=AsyncMock(
                        side_effect=lambda prompt, arrival_time: prompt
                    )
                ),
                process_inputs=process_inputs,
                model_config=None,
            ),
            output_processor=_FakeOutputProcessor(),
            tool_parser_class=None,
            reasoning_parser_class=None,
            routed_engine=routed_engine,
        )
        processor.nixl_mm_enabled = False
        return processor, routed_engine

    return make_processor


@pytest.mark.asyncio
@pytest.mark.router
@pytest.mark.parametrize(
    "fields,expected",
    [
        pytest.param({}, None, id="absent"),
        pytest.param({"cache_salt": ""}, None, id="empty-legacy"),
        pytest.param({"nvext": {"cache_salt": ""}}, None, id="empty-canonical"),
        pytest.param({"cache_salt": "legacy"}, "legacy", id="legacy"),
        pytest.param(
            {"nvext": {"cache_salt": None}, "cache_salt": "legacy"},
            "legacy",
            id="null-canonical-fallback",
        ),
        pytest.param(
            {"nvext": {"cache_salt": ""}, "cache_salt": "legacy"},
            "legacy",
            id="empty-canonical-fallback",
        ),
        pytest.param(
            {"nvext": {"cache_salt": "canonical"}, "cache_salt": "legacy"},
            "canonical",
            id="canonical-precedence",
        ),
        pytest.param(
            {"nvext": {"cache_salt": "dynamo-cache-salt:租户"}},
            "dynamo-cache-salt:租户",
            id="public-value-preserved",
        ),
    ],
)
async def test_generator_preserves_cache_salt(cache_salt_processor, fields, expected):
    """Salt the local prompt with the public salt.

    RoutedEngine.generate gives the router and the worker theirs.
    """
    processor, routed_engine = cache_salt_processor()
    request = {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Hello"}],
        "max_completion_tokens": 1,
        **fields,
    }
    original = deepcopy(request)
    assert [chunk async for chunk in processor._generator_inner(request)] == []

    assert request == original
    assert len(routed_engine.requests) == 1
    preprocessed = routed_engine.requests[0]
    renderer = processor.input_processor.renderer.process_for_engine_async
    local_prompt = renderer.await_args.args[0]
    assert "routing" not in preprocessed
    assert "extra_args" not in preprocessed
    if expected is None:
        assert "cache_salt" not in local_prompt
    else:
        assert local_prompt["cache_salt"] == expected


@pytest.mark.asyncio
@pytest.mark.multimodal
async def test_generator_cache_salt_survives_multimodal_metadata(
    cache_salt_processor, vllm_processor_module, monkeypatch
):
    """Send multimodal metadata without the salt and without mutating the request."""
    feature = SimpleNamespace(
        modality="image",
        mm_hash="a" * 64,
        data=object(),
        mm_position=SimpleNamespace(offset=0, length=3),
    )
    mm_routing_info = {"block_mm_infos": [None]}
    monkeypatch.setattr(
        vllm_processor_module,
        "build_mm_routing_info_from_features",
        lambda *args, **kwargs: mm_routing_info,
    )
    processor, routed_engine = cache_salt_processor([feature])
    request = {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Hello"}],
        "max_completion_tokens": 1,
        "nvext": {"cache_salt": "canonical"},
    }
    original = deepcopy(request)
    assert [chunk async for chunk in processor._generator_inner(request)] == []

    assert request == original
    preprocessed = routed_engine.requests[0]
    assert "routing" not in preprocessed
    assert preprocessed["extra_args"] == {
        "mm_hashes": [feature.mm_hash],
        "mm_hashes_by_modality": {"image": [feature.mm_hash]},
        "mm_placeholders": [(0, 3)],
        "mm_placeholders_by_modality": {"image": [(0, 3)]},
        "expanded_token_ids": [1, 2, 3],
    }
    assert preprocessed["mm_routing_info"] == mm_routing_info


@pytest.mark.asyncio
@pytest.mark.multimodal
@pytest.mark.parametrize(
    ("frontend_flags", "expected_options"),
    [
        pytest.param({}, {}, id="omitted"),
        pytest.param(
            {"renderer_num_workers": None, "mm_processor_cache_gb": None},
            {},
            id="unset",
        ),
        pytest.param(
            {"renderer_num_workers": 4},
            {"renderer_num_workers": 4},
            id="renderer-only",
        ),
        pytest.param(
            {"mm_processor_cache_gb": 0.0},
            {"mm_processor_cache_gb": 0.0},
            id="disable-mm-cache",
        ),
        pytest.param(
            {"renderer_num_workers": 4, "mm_processor_cache_gb": 0.0},
            {"renderer_num_workers": 4, "mm_processor_cache_gb": 0.0},
            id="renderer-and-disabled-cache",
        ),
        pytest.param(
            {"renderer_num_workers": 1, "mm_processor_cache_gb": 1.5},
            {"renderer_num_workers": 1, "mm_processor_cache_gb": 1.5},
            id="fractional-cache-budget",
        ),
        pytest.param(
            {"renderer_num_workers": 4, "mm_processor_cache_gb": 4.0},
            {"renderer_num_workers": 4, "mm_processor_cache_gb": 4.0},
            id="delegate-combination-validation-to-vllm",
        ),
    ],
)
async def test_chat_factory_forwards_renderer_and_mm_cache_options(
    vllm_processor_module,
    monkeypatch,
    tmp_path,
    frontend_flags,
    expected_options,
):
    # Stop at the configuration boundary: this test needs no model or renderer.
    config_error = ValueError("model configuration boundary")
    model_config = Mock(side_effect=config_error)
    monkeypatch.setattr(vllm_processor_module, "ModelConfig", model_config)
    mdc = SimpleNamespace(
        model_type=lambda: SimpleNamespace(supports_chat=lambda: True),
        local_dir=lambda: str(tmp_path),
        runtime_config=lambda: {},
    )
    factory = vllm_processor_module.EngineFactory(
        SimpleNamespace(preprocess_workers=0, trust_remote_code=False),
        SimpleNamespace(**frontend_flags),
    )

    with pytest.raises(ValueError) as exc_info:
        await factory.chat_engine_factory(None, mdc, None)

    assert exc_info.value is config_error
    model_config.assert_called_once_with(
        model=str(tmp_path),
        tokenizer_mode="auto",
        config_format="auto",
        trust_remote_code=False,
        max_logprobs=-1,
        **expected_options,
    )


def _logprobs_processor(vllm_processor_module):
    return vllm_processor_module.VllmProcessor(
        tokenizer=object(),
        input_processor=SimpleNamespace(renderer=object(), model_config=None),
        output_processor=object(),
        tool_parser_class=None,
        reasoning_parser_class=None,
        routed_engine=object(),
    )


def test_disabled_mm_transfer_omits_shm_requirement_log(
    vllm_processor_module,
    monkeypatch,
    caplog,
):
    monkeypatch.setenv("DYNAMO_DISABLE_NIXL_MM", "1")
    monkeypatch.delenv("DYNAMO_MM_TRANSFER", raising=False)

    with caplog.at_level("INFO"):
        _logprobs_processor(vllm_processor_module)

    assert "SHM transfer requires" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("top_logprobs", [-1])
async def test_generator_rejects_negative_top_logprobs_before_preprocess(
    vllm_processor_module,
    monkeypatch,
    top_logprobs,
):
    preprocess_chat_request = AsyncMock()
    monkeypatch.setattr(
        vllm_processor_module,
        "preprocess_chat_request",
        preprocess_chat_request,
    )
    processor = _logprobs_processor(vllm_processor_module)

    with pytest.raises(HttpError) as excinfo:
        await anext(
            processor._generator_inner(
                {
                    "model": "test",
                    "messages": [{"role": "user", "content": "Hello"}],
                    "logprobs": True,
                    "top_logprobs": top_logprobs,
                }
            )
        )

    assert excinfo.value.code == 400
    assert "top_logprobs" in excinfo.value.message
    assert str(top_logprobs) in excinfo.value.message
    preprocess_chat_request.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("logprobs", [False, None])
async def test_generator_rejects_top_logprobs_without_logprobs(
    vllm_processor_module, monkeypatch, logprobs
):
    preprocess = AsyncMock(
        side_effect=AssertionError("must reject before preprocessing")
    )
    monkeypatch.setattr(vllm_processor_module, "preprocess_chat_request", preprocess)
    request = {
        "model": "test",
        "messages": [{"role": "user", "content": "Hello"}],
        "top_logprobs": 1,
    }
    if logprobs is not None:
        request["logprobs"] = logprobs
    processor = _logprobs_processor(vllm_processor_module)
    with pytest.raises(HttpError) as excinfo:
        await anext(processor._generator_inner(request))
    assert excinfo.value.code == 400
    assert "`logprobs` must be set to true" in excinfo.value.message
    preprocess.assert_not_awaited()


@pytest.mark.asyncio
async def test_generator_vllm_validation_error_keeps_reason_for_client(
    vllm_processor_module,
):
    from vllm.exceptions import VLLMValidationError

    message = "The decoder prompt is longer than the maximum model length."

    async def _inner(request, context=None):
        raise VLLMValidationError(message)
        yield  # pragma: no cover

    processor = vllm_processor_module.VllmProcessor.__new__(
        vllm_processor_module.VllmProcessor
    )
    processor._generator_inner = _inner

    with pytest.raises(InvalidArgument, match="longer than the maximum model length"):
        await anext(processor.generator({"model": "test"}))


@pytest.mark.asyncio
@pytest.mark.core
@pytest.mark.parametrize(
    ("diagnostic", "expected_message"),
    [
        pytest.param(
            "Unrecognized grammar diagnostic: "
            "[18:15:10] /private/compiler.cc:123: private schema details",
            "Invalid structured-output constraint",
            id="unknown_compiler_diagnostic",
        ),
    ],
)
async def test_generator_vllm_unknown_validation_error_preserves_scoped_policy(
    vllm_processor_module, diagnostic, expected_message
):
    from vllm.exceptions import VLLMValidationError

    error = VLLMValidationError(diagnostic)

    async def _inner(request, context=None):
        raise error
        yield  # pragma: no cover

    processor = vllm_processor_module.VllmProcessor.__new__(
        vllm_processor_module.VllmProcessor
    )
    processor._generator_inner = _inner
    request = {
        "model": "test",
        "response_format": {"type": "json_object"},
    }

    with pytest.raises(InvalidArgument) as rejected:
        await anext(processor.generator(request))

    assert str(rejected.value) == expected_message
    assert rejected.value.__cause__ is error
    assert str(rejected.value.__cause__) == diagnostic


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error_type", "expected_status"),
    [("VLLMNotFoundError", 404), ("VLLMUnprocessableEntityError", 422)],
)
async def test_generator_vllm_non_400_client_error_keeps_status(
    vllm_processor_module, error_type, expected_status
):
    from vllm import exceptions as vllm_exceptions

    async def _inner(request, context=None):
        raise getattr(vllm_exceptions, error_type)("rejected")
        yield  # pragma: no cover

    processor = vllm_processor_module.VllmProcessor.__new__(
        vllm_processor_module.VllmProcessor
    )
    processor._generator_inner = _inner

    with pytest.raises(HttpError) as excinfo:
        await anext(processor.generator({"model": "test"}))
    assert excinfo.value.code == expected_status


@pytest.mark.asyncio
async def test_generator_rejects_integer_chat_logprobs_before_preprocess(
    vllm_processor_module,
    monkeypatch,
):
    preprocess_chat_request = AsyncMock()
    monkeypatch.setattr(
        vllm_processor_module,
        "preprocess_chat_request",
        preprocess_chat_request,
    )
    processor = _logprobs_processor(vllm_processor_module)

    with pytest.raises(HttpError) as excinfo:
        await anext(
            processor._generator_inner(
                {
                    "model": "test",
                    "messages": [{"role": "user", "content": "Hello"}],
                    "logprobs": 3,
                }
            )
        )

    assert excinfo.value.code == 400
    assert "boolean" in excinfo.value.message
    preprocess_chat_request.assert_not_awaited()


@pytest.mark.asyncio
async def test_generator_accepts_zero_top_logprobs(
    vllm_processor_module,
    monkeypatch,
):
    class _ReachedPreprocess(Exception):
        pass

    async def stop_at_preprocess(*args, **kwargs):
        raise _ReachedPreprocess

    monkeypatch.setattr(
        vllm_processor_module,
        "preprocess_chat_request",
        stop_at_preprocess,
    )
    processor = _logprobs_processor(vllm_processor_module)

    with pytest.raises(_ReachedPreprocess):
        await anext(
            processor._generator_inner(
                {
                    "model": "test",
                    "messages": [{"role": "user", "content": "Hello"}],
                    "logprobs": True,
                    "top_logprobs": 0,
                }
            )
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "request_options,expected_logprobs,expected_prompt_logprobs",
    [
        ({}, None, None),
        ({"logprobs": False, "top_logprobs": 0, "prompt_logprobs": None}, None, None),
        ({"logprobs": True}, 0, None),
        ({"logprobs": True, "top_logprobs": 1}, 1, None),
        ({"logprobs": True, "top_logprobs": 0, "prompt_logprobs": 0}, 0, 0),
        ({"logprobs": True, "top_logprobs": 1, "prompt_logprobs": 3}, 1, 3),
        # Explicit ids replace the top-k count, as on the worker.
        (
            {"logprobs": True, "top_logprobs": 1, "logprob_token_ids": [5, 6]},
            None,
            None,
        ),
        ({"prompt_logprobs": 0}, None, 0),
        ({"stream": True}, None, None),
        ({"stream": True, "prompt_logprobs": 0}, None, None),
        ({"stream": True, "prompt_logprobs": 3}, None, None),
        (
            {
                "stream": True,
                "prompt_logprobs": 0,
                "nvext": {"extra_fields": ["prompt_logprobs"]},
            },
            None,
            0,
        ),
        (
            {
                "stream": True,
                "prompt_logprobs": 3,
                "nvext": {"extra_fields": ["prompt_logprobs"]},
            },
            None,
            3,
        ),
    ],
)
@pytest.mark.parametrize(
    "generation_config", [{}, {"logprobs": 2, "prompt_logprobs": 2}]
)
async def test_generator_forwards_chat_logprobs_count(
    vllm_processor_module,
    monkeypatch,
    request_options,
    expected_logprobs,
    expected_prompt_logprobs,
    generation_config,
):
    class RequestForSampling(SimpleNamespace):
        model_fields = frozenset({"prompt_logprobs", "logprob_token_ids"})

    monkeypatch.setattr(
        vllm_processor_module,
        "preprocess_chat_request",
        AsyncMock(
            return_value=SimpleNamespace(
                request_for_sampling=RequestForSampling(
                    max_completion_tokens=None,
                    max_tokens=1,
                    logprobs=request_options.get("logprobs"),
                    top_logprobs=request_options.get("top_logprobs"),
                    prompt_logprobs=request_options.get("prompt_logprobs"),
                    logprob_token_ids=request_options.get("logprob_token_ids"),
                    top_k=None,
                    min_p=None,
                    cache_salt=None,
                    mm_processor_kwargs=None,
                    response_format=None,
                ),
                tool_parser=None,
                chat_template_kwargs={},
                engine_prompt={"prompt": "Hello"},
                prompt_token_ids=[1],
                guided_decoding=None,
                uses_dynamo_json_tool_call_fallback=False,
            )
        ),
    )
    monkeypatch.setattr(
        vllm_processor_module.InputProcessor,
        "assign_request_id",
        lambda request: None,
    )

    def process_inputs(request_id, engine_inputs, sampling_params, supported_tasks):
        assert sampling_params.logprobs == expected_logprobs
        assert sampling_params.prompt_logprobs == expected_prompt_logprobs
        return SimpleNamespace(sampling_params=sampling_params, mm_features=None)

    input_processor = SimpleNamespace(
        generation_config_fields=generation_config,
        renderer=SimpleNamespace(process_for_engine_async=AsyncMock(return_value={})),
        process_inputs=process_inputs,
        model_config=None,
    )
    processor = vllm_processor_module.VllmProcessor(
        tokenizer=SimpleNamespace(eos_token_id=2, all_special_tokens=[]),
        input_processor=input_processor,
        output_processor=object(),
        tool_parser_class=None,
        reasoning_parser_class=None,
        routed_engine=object(),
    )
    monkeypatch.setattr(
        processor,
        "_prepare_mm_routing",
        AsyncMock(return_value=(None, [], False)),
    )
    captured = {}

    async def capture_generate_and_stream(*args, **kwargs):
        captured["dynamo_preproc"] = args[2]
        yield {"captured": True}

    monkeypatch.setattr(processor, "_generate_and_stream", capture_generate_and_stream)

    results = [
        item
        async for item in processor._generator_inner(
            {
                "model": "test",
                "messages": [{"role": "user", "content": "Hello"}],
                **request_options,
            }
        )
    ]

    assert results == [{"captured": True}]
    assert captured["dynamo_preproc"]["output_options"]["logprobs"] == expected_logprobs
    assert (
        captured["dynamo_preproc"]["output_options"]["prompt_logprobs"]
        == expected_prompt_logprobs
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("context_id", ["ctx-123", None])
async def test_include_reasoning_false_keeps_response_parser_active(
    vllm_processor_module,
    monkeypatch,
    context_id,
):
    class RequestForSampling(SimpleNamespace):
        model_fields = frozenset()

    class FakeReasoningParser:
        engine_based_streaming = False

        def __init__(self, tokenizer, *, chat_template_kwargs, model_config=None):
            self.tokenizer = tokenizer
            self.chat_template_kwargs = chat_template_kwargs
            self.adjusted_prompt_token_ids = None

        def is_reasoning_end(self, prompt_token_ids):
            return False

        def adjust_initial_state_from_prompt(self, prompt_token_ids):
            self.adjusted_prompt_token_ids = prompt_token_ids

        def extract_reasoning_streaming(
            self,
            previous_text,
            current_text,
            delta_text,
            previous_token_ids,
            current_token_ids,
            delta_token_ids,
        ):
            if "</think>" in delta_text:
                return prepost_module.DeltaMessage(
                    reasoning="hidden tail",
                    content="visible answer",
                )
            return prepost_module.DeltaMessage(reasoning="hidden reasoning")

        def is_reasoning_end_streaming(self, current_token_ids, delta_token_ids):
            return 3 in delta_token_ids

    monkeypatch.setattr(
        vllm_processor_module,
        "preprocess_chat_request",
        AsyncMock(
            return_value=SimpleNamespace(
                request_for_sampling=RequestForSampling(
                    max_completion_tokens=None,
                    max_tokens=1,
                    logprobs=None,
                    top_logprobs=None,
                    cache_salt=None,
                    mm_processor_kwargs=None,
                    response_format=None,
                    include_reasoning=False,
                    top_k=None,
                    min_p=None,
                ),
                tool_parser=None,
                chat_template_kwargs={"reasoning_effort": "low"},
                engine_prompt={"prompt": "Hello"},
                prompt_token_ids=[1],
                guided_decoding=None,
                uses_dynamo_json_tool_call_fallback=False,
            )
        ),
    )
    monkeypatch.setattr(
        vllm_processor_module.InputProcessor,
        "assign_request_id",
        lambda request: None,
    )

    def process_inputs(request_id, engine_inputs, sampling_params, supported_tasks):
        captured["input_request_id"] = request_id
        return SimpleNamespace(sampling_params=sampling_params, mm_features=None)

    input_processor = SimpleNamespace(
        generation_config_fields={},
        renderer=SimpleNamespace(process_for_engine_async=AsyncMock(return_value={})),
        process_inputs=process_inputs,
        # Real InputProcessor always carries this (vllm_config.model_config);
        # _generator_inner forwards it to the reasoning parser.
        model_config=None,
    )
    processor = vllm_processor_module.VllmProcessor(
        tokenizer=_PieceTokenizer(
            SimpleNamespace(eos_token_id=2, all_special_tokens=[]),
            [(2, "<think>hidden reasoning"), (3, "</think>visible answer")],
        ),
        input_processor=input_processor,
        output_processor=object(),
        tool_parser_class=None,
        reasoning_parser_class=FakeReasoningParser,
        routed_engine=object(),
    )
    monkeypatch.setattr(
        processor,
        "_prepare_mm_routing",
        AsyncMock(return_value=(None, [], False)),
    )

    captured = {}

    async def capture_generate_and_stream(
        request_id,
        request,
        dynamo_preproc,
        vllm_preproc,
        post_processors,
        *,
        mm_routing_info,
        context,
    ):
        captured["stream_request_id"] = request_id
        captured["dynamo_preproc"] = dynamo_preproc
        captured["post_processor"] = post_processors[0]
        yield {"captured": True}

    monkeypatch.setattr(
        processor,
        "_generate_and_stream",
        capture_generate_and_stream,
    )

    results = [
        item
        async for item in processor._generator_inner(
            {
                "model": "test",
                "messages": [{"role": "user", "content": "Hello"}],
            },
            context=_FakeContext(context_id) if context_id is not None else None,
        )
    ]

    assert results == [{"captured": True}]
    assert captured["input_request_id"] == captured["stream_request_id"]
    if context_id is not None:
        assert captured["stream_request_id"] == context_id
    else:
        assert len(captured["stream_request_id"]) == 16
    assert captured["dynamo_preproc"]["reasoning_ended"] is True
    post_processor = captured["post_processor"]
    assert post_processor.reasoning_is_done is False
    assert isinstance(post_processor.reasoning_parser, FakeReasoningParser)
    assert post_processor.reasoning_parser.adjusted_prompt_token_ids == [1]

    reasoning_choice = post_processor.process_output(
        SimpleNamespace(
            index=0,
            text="<think>hidden reasoning",
            token_ids=[2],
            finish_reason=None,
            logprobs={"tokens": ["hidden"]},
        )
    )
    assert reasoning_choice is None

    content_choice = post_processor.process_output(
        SimpleNamespace(
            index=0,
            text="</think>visible answer",
            token_ids=[3],
            finish_reason="stop",
            logprobs={"tokens": ["hidden", "visible"]},
        )
    )
    assert content_choice == {
        "index": 0,
        "delta": {"role": "assistant", "content": "visible answer"},
        "finish_reason": "stop",
        "logprobs": None,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("generation_config", "requested", "expected_top_k", "expected_min_p"),
    [
        ({}, {}, None, None),
        ({"top_k": 20}, {}, 20, None),
        ({"top_k": 20}, {"temperature": 0.0, "min_p": 0.05}, None, None),
        ({}, {"top_k": 5, "min_p": 0.1}, 5, 0.1),
        ({"top_k": 20}, {"top_k": -1, "min_p": 0.0}, -1, 0.0),
        ({"top_k": 20}, {"temperature": 0.0, "top_k": -1}, 0, None),
        ({"seed": 41, "n": 2, "min_tokens": 1}, {}, None, None),
    ],
    ids=[
        "no-defaults",
        "config-top-k",
        "greedy-reset",
        "client-enabled",
        "client-disabled",
        "greedy-client-disabled",
        "config-seed-n-min-tokens",
    ],
)
async def test_generator_sends_the_sampling_values_vllm_resolved(
    vllm_processor_module,
    monkeypatch,
    generation_config,
    requested,
    expected_top_k,
    expected_min_p,
):
    class RequestForSampling(SimpleNamespace):
        model_fields = frozenset({"temperature", "top_k", "min_p", "watermarking"})

    request_for_sampling = RequestForSampling(
        watermarking=False,
        max_completion_tokens=None,
        max_tokens=1,
        logprobs=None,
        top_logprobs=None,
        cache_salt=None,
        mm_processor_kwargs=None,
        response_format=None,
        **{"temperature": None, "top_k": None, "min_p": None, **requested},
    )
    monkeypatch.setattr(
        vllm_processor_module,
        "preprocess_chat_request",
        AsyncMock(
            return_value=SimpleNamespace(
                request_for_sampling=request_for_sampling,
                tool_parser=None,
                chat_template_kwargs={},
                engine_prompt={"prompt": "Hello"},
                prompt_token_ids=[1],
                guided_decoding=None,
                uses_dynamo_json_tool_call_fallback=False,
            )
        ),
    )
    monkeypatch.setattr(
        vllm_processor_module.InputProcessor,
        "assign_request_id",
        lambda request: None,
    )

    def process_inputs(request_id, engine_inputs, sampling_params, supported_tasks):
        assert sampling_params.watermarking is None
        # InputProcessor.process_inputs clones, which applies the greedy reset.
        return SimpleNamespace(
            sampling_params=sampling_params.clone(), mm_features=None
        )

    processor = vllm_processor_module.VllmProcessor(
        tokenizer=SimpleNamespace(eos_token_id=2, all_special_tokens=[]),
        input_processor=SimpleNamespace(
            generation_config_fields=generation_config,
            renderer=SimpleNamespace(
                process_for_engine_async=AsyncMock(return_value={})
            ),
            process_inputs=process_inputs,
            model_config=None,
        ),
        output_processor=object(),
        tool_parser_class=None,
        reasoning_parser_class=None,
        routed_engine=object(),
    )
    captured = {}

    async def capture_generate_and_stream(
        request_id, request, dynamo_preproc, *args, **kwargs
    ):
        captured["sampling_options"] = dynamo_preproc["sampling_options"]
        captured["stop_conditions"] = dynamo_preproc["stop_conditions"]
        yield {}

    monkeypatch.setattr(processor, "_generate_and_stream", capture_generate_and_stream)

    async for _ in processor._generator_inner(
        {
            "model": "test",
            "messages": [{"role": "user", "content": "Hello"}],
            "watermarking": False,
        }
    ):
        pass

    assert captured["sampling_options"]["top_k"] == expected_top_k
    assert captured["sampling_options"]["min_p"] == expected_min_p
    assert captured["sampling_options"]["watermarking"] is False
    # The worker's own generation-config defaults do not carry these, so a value
    # the config sets reaches it only from here.
    assert captured["sampling_options"]["seed"] == generation_config.get("seed")
    assert captured["sampling_options"]["n"] == generation_config.get("n", 1)
    assert captured["stop_conditions"]["min_tokens"] == generation_config.get(
        "min_tokens", 0
    )


@pytest.mark.core
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stop_fields,skip_validation,expected_stop,expected_stop_token_ids",
    [
        pytest.param({"stop": [576]}, True, [], [576], id="token-ids"),
        pytest.param({"stop": [576]}, False, [], [576], id="token-ids-validated"),
        pytest.param(
            {"stop": [576], "tools": [TOOL_REQUEST["tools"][0]]},
            True,
            [],
            [576],
            id="token-ids-with-tools",
        ),
        pytest.param(
            {"stop": [576], "stop_token_ids": [7]}, True, [], [7, 576], id="merged"
        ),
        pytest.param({"stop": ["END", "576"]}, True, ["END", "576"], [], id="strings"),
    ],
)
async def test_generator_sends_integer_stop_as_stop_token_ids(
    vllm_processor_module,
    monkeypatch,
    stop_fields,
    skip_validation,
    expected_stop,
    expected_stop_token_ids,
):
    monkeypatch.setattr(prepost_module, "SKIP_REQUEST_VALIDATION", skip_validation)
    monkeypatch.setattr(
        vllm_processor_module.InputProcessor,
        "assign_request_id",
        lambda request: None,
    )

    def process_inputs(request_id, engine_inputs, sampling_params, supported_tasks):
        # InputProcessor.process_inputs clones, which runs __post_init__ again.
        return SimpleNamespace(
            sampling_params=sampling_params.clone(), mm_features=None
        )

    processor = vllm_processor_module.VllmProcessor(
        tokenizer=SimpleNamespace(eos_token_id=2, all_special_tokens=[]),
        input_processor=SimpleNamespace(
            generation_config_fields={},
            renderer=SimpleNamespace(
                render_messages_async=AsyncMock(
                    return_value=(None, {"prompt_token_ids": [1]})
                ),
                process_for_engine_async=AsyncMock(return_value={}),
            ),
            process_inputs=process_inputs,
            model_config=None,
        ),
        output_processor=object(),
        tool_parser_class=None,
        reasoning_parser_class=None,
        routed_engine=object(),
    )
    captured = {}

    async def capture_generate_and_stream(
        request_id, request, dynamo_preproc, *args, **kwargs
    ):
        captured["stop_conditions"] = dynamo_preproc["stop_conditions"]
        yield {}

    monkeypatch.setattr(processor, "_generate_and_stream", capture_generate_and_stream)

    async for _ in processor._generator_inner(
        {
            "model": "test",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_completion_tokens": 8,
            **stop_fields,
        }
    ):
        pass

    assert captured["stop_conditions"]["stop"] == expected_stop
    assert captured["stop_conditions"]["stop_token_ids"] == expected_stop_token_ids


@pytest.mark.asyncio
async def test_generator_inner_forwards_reasoning_parser_and_model_config(
    vllm_processor_module,
    monkeypatch,
):
    """The processor must hand its own parser AND model config to preprocessing.

    Every other reasoning-parser test calls preprocess_chat_request or
    _prepare_request directly with an explicit reasoning_parser_class, so all of
    them keep passing if the production call in _generator_inner stops forwarding
    them. This is the boundary check that does not: it reads the arguments off the
    real call site. Deleting either wiring line makes exactly this test fail.

    model_config is checked alongside because it is equally load-bearing and
    equally invisible: without it the shipped Cohere parsers return the request
    untouched and adjust_request() is a silent no-op.
    """

    class _SentinelReasoningParser:
        """Identity is the whole point -- this is never instantiated."""

    class _StopAfterPreprocess(Exception):
        """Ends the generator at the boundary under test."""

    sentinel_model_config = SimpleNamespace(architecture="SentinelForCausalLM")
    captured: dict = {}

    async def spy_preprocess_chat_request(request, **kwargs):
        captured.update(kwargs)
        raise _StopAfterPreprocess

    monkeypatch.setattr(
        vllm_processor_module,
        "preprocess_chat_request",
        spy_preprocess_chat_request,
    )

    processor = vllm_processor_module.VllmProcessor(
        tokenizer=SimpleNamespace(eos_token_id=2),
        input_processor=SimpleNamespace(
            renderer=object(), model_config=sentinel_model_config
        ),
        output_processor=object(),
        tool_parser_class=None,
        reasoning_parser_class=_SentinelReasoningParser,
        routed_engine=object(),
    )

    with pytest.raises(_StopAfterPreprocess):
        await anext(
            processor._generator_inner(
                {
                    "model": "test",
                    "messages": [{"role": "user", "content": "Hello"}],
                }
            )
        )

    assert captured.get("reasoning_parser_class") is _SentinelReasoningParser
    assert captured.get("model_config") is sentinel_model_config


async def _capture_rendered_reasoning_processors(
    module,
    monkeypatch,
    tokenizer,
    request,
    prompt_text,
    parser_name,
    backend_defers_grammar,
):
    """Use real preprocessing and capture the worker controls and response parser."""
    original_request = deepcopy(request)
    monkeypatch.setattr(
        module.InputProcessor,
        "assign_request_id",
        lambda request: None,
    )
    render_messages = AsyncMock(
        return_value=(
            None,
            {
                "prompt_token_ids": tokenizer.encode(
                    prompt_text, add_special_tokens=False
                )
            },
        )
    )
    processor = module.VllmProcessor(
        tokenizer=tokenizer,
        input_processor=SimpleNamespace(
            generation_config_fields={},
            renderer=SimpleNamespace(
                render_messages_async=render_messages,
                process_for_engine_async=AsyncMock(return_value={}),
            ),
            process_inputs=lambda request_id, inputs, sampling_params, tasks: (
                SimpleNamespace(
                    sampling_params=sampling_params.clone(), mm_features=None
                )
            ),
            model_config=None,
        ),
        output_processor=object(),
        tool_parser_class=None,
        reasoning_parser_class=ReasoningParserManager.get_reasoning_parser(parser_name),
        backend_defers_grammar=backend_defers_grammar,
        routed_engine=object(),
    )
    captured = {}

    async def capture_generate_and_stream(
        request_id, request, dynamo_preproc, vllm_preproc, post_processors, **_
    ):
        captured["dynamo_preproc"] = dynamo_preproc
        captured["post"] = post_processors[0]
        yield {}

    monkeypatch.setattr(processor, "_generate_and_stream", capture_generate_and_stream)
    async for _ in processor._generator_inner(request):
        pass

    render_messages.assert_awaited_once()
    messages, chat_params = render_messages.await_args.args
    assert messages == original_request["messages"]
    template_kwargs = chat_params.chat_template_kwargs
    expected_tools = [
        ChatCompletionToolsParam.model_validate(tool).model_dump()
        for tool in (original_request.get("tools") or [])
    ]
    assert template_kwargs["tools"] == (expected_tools or None)
    for key, value in original_request.get("chat_template_kwargs", {}).items():
        assert template_kwargs[key] == value

    return captured["dynamo_preproc"], captured["post"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "prompt_text",
        "chat_template_kwargs",
        "expected",
        "tool_choice",
        "include_reasoning",
        "stream_response",
        "combined_chunk",
    ),
    [
        pytest.param(
            _GLM_OPEN_PROMPT,
            {control: False},
            ("plan", "Hello"),
            tool_choice,
            include_reasoning,
            stream_response,
            combined_chunk,
            id=f"open-{control}-{choice_id}-{'combined' if combined_chunk else 'split'}",
        )
        for control in ("enable_thinking", "thinking")
        for choice_id, tool_choice, include_reasoning, stream_response in (
            ("plain", None, True, True),
            ("required-tool", "required", True, True),
            ("required-tool-hidden-reasoning-stream", "required", False, True),
            ("required-tool-hidden-reasoning-buffered", "required", False, False),
            (
                "named-tool-hidden-reasoning-stream",
                {"type": "function", "function": {"name": "get_weather"}},
                False,
                True,
            ),
            (
                "named-tool-hidden-reasoning",
                {"type": "function", "function": {"name": "get_weather"}},
                False,
                False,
            ),
        )
        for combined_chunk in (False, True)
    ]
    + [
        pytest.param(
            _GLM_CLOSED_PROMPT,
            {"enable_thinking": True},
            (None, "plan</think>Hello"),
            None,
            True,
            True,
            False,
            id="closed-plain-split",
        ),
        pytest.param(
            _GLM_CLOSED_PROMPT,
            {"enable_thinking": True},
            (None, "plan</think>Hello"),
            None,
            True,
            True,
            True,
            id="closed-plain-combined",
        ),
        pytest.param(
            _GLM_CLOSED_PROMPT,
            {"enable_thinking": True},
            (None, ""),
            "required",
            True,
            True,
            False,
            id="closed-required-tool",
        ),
        pytest.param(
            _GLM_CLOSED_PROMPT,
            {"enable_thinking": True},
            (None, ""),
            {"type": "function", "function": {"name": "get_weather"}},
            False,
            False,
            False,
            id="closed-named-tool-hidden-reasoning",
        ),
    ],
)
# _generator_inner reads the deprecated max_tokens field of a real request.
@pytest.mark.filterwarnings(
    "ignore:max_tokens is deprecated in favor of the max_completion_tokens field"
    ":DeprecationWarning"
)
async def test_generator_inner_follows_rendered_glm_reasoning_state(
    vllm_processor_module,
    monkeypatch,
    tokenizer,
    prompt_text,
    chat_template_kwargs,
    expected,
    tool_choice,
    include_reasoning,
    stream_response,
    combined_chunk,
):
    """The worker controls and the response parser follow the GLM prompt."""
    prompt_open = prompt_text == _GLM_OPEN_PROMPT
    request = {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Hi"}],
        "chat_template_kwargs": chat_template_kwargs,
        "stream": stream_response,
        "include_reasoning": include_reasoning,
        **(
            {"tools": TOOL_REQUEST["tools"], "tool_choice": tool_choice}
            if tool_choice is not None
            else {}
        ),
    }
    dynamo_preproc, post = await _capture_rendered_reasoning_processors(
        vllm_processor_module,
        monkeypatch,
        tokenizer,
        request,
        prompt_text,
        "glm45",
        True,
    )
    assert dynamo_preproc["reasoning_ended"] is (not prompt_open)
    assert dynamo_preproc["reasoning_parser_kwargs"] == {
        "chat_template_kwargs": {
            "thinking": prompt_open,
            "enable_thinking": prompt_open,
        }
    }
    # vLLM's GLM parser needs the markers detokenized.
    assert dynamo_preproc["output_options"]["skip_special_tokens"] is False

    assert post.reasoning_is_done is dynamo_preproc["reasoning_ended"]
    assert post._uses_dynamo_json_tool_call_fallback is (tool_choice is not None)
    reasoning, content = "", ""
    tool_calls = []
    answer = "Hello"
    if tool_choice is not None:
        answer = (
            '[{"name":"get_weather","parameters":{"city":"Paris"}}]'
            if tool_choice == "required"
            else '{"city":"Paris"}'
        )
    pieces = ["plan", "</think>", answer]
    # Replay the worker's grammar gate: an ended state permits tool JSON first.
    # Hidden reasoning on an open prompt must still generate the closing marker.
    if tool_choice is not None and dynamo_preproc["reasoning_ended"]:
        pieces = [answer]
    if combined_chunk:
        pieces = ["".join(pieces)]
    for index, piece in enumerate(pieces):
        choice = post.process_output(
            SimpleNamespace(
                index=0,
                text=piece,
                token_ids=tokenizer.encode(piece, add_special_tokens=False),
                finish_reason="stop" if index == len(pieces) - 1 else None,
                logprobs=None,
            )
        )
        delta = choice["delta"] if choice else {}
        reasoning += delta.get("reasoning_content") or ""
        content += delta.get("content") or ""
        tool_calls.extend(delta.get("tool_calls") or [])
        if index < len(pieces) - 1 and prompt_open and include_reasoning and index == 0:
            assert delta.get("reasoning_content") == "plan"
    if tool_choice is None:
        assert (reasoning or None, content) == expected
        assert tool_calls == []
    else:
        assert reasoning == ("plan" if prompt_open and include_reasoning else "")
        assert content == ""
        assert len(tool_calls) == 1
        assert tool_calls[0]["function"] == {
            "name": "get_weather",
            "arguments": '{"city":"Paris"}',
        }
        assert choice["finish_reason"] == "tool_calls"


@pytest.mark.asyncio
@pytest.mark.core
@pytest.mark.parametrize(
    ("parser_name", "guidance", "backend_defers_grammar", "include_reasoning"),
    [
        (parser, guidance, defers, False)
        for parser in ("glm45", "glm47")
        for guidance in ("named", "required", "json")
        for defers in (False, True)
    ]
    + [("qwen3", guidance, False, False) for guidance in ("named", "required")]
    # Non-GLM parsers rely on the worker grammar policy alone (DYN-5947).
    + [
        (parser, guidance, True, False)
        for parser in ("deepseek_v41", "qwen3")
        for guidance in ("named", "required")
    ]
    + [("deepseek_v41", "required", True, True)],
)
@pytest.mark.parametrize("combined_chunk", [False, True], ids=["split", "combined"])
@pytest.mark.filterwarnings(
    "ignore:max_tokens is deprecated in favor of the max_completion_tokens field:DeprecationWarning"
)
async def test_guided_json_follows_worker_grammar_scheduling(
    vllm_processor_module,
    monkeypatch,
    tokenizer,
    parser_name,
    guidance,
    backend_defers_grammar,
    include_reasoning,
    combined_chunk,
):
    """Immediate and delayed worker grammars must both preserve hidden tool calls."""
    thinking = not parser_name.startswith("glm")
    request = {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Hi"}],
        "chat_template_kwargs": {"enable_thinking": thinking, "thinking": thinking},
        "include_reasoning": include_reasoning,
        "stream": True,
    }
    answer = '{"city":"Paris"}'
    if guidance == "json":
        request["response_format"] = {"type": "json_object"}
    else:
        request["tools"] = TOOL_REQUEST["tools"]
        request["tool_choice"] = (
            "required"
            if guidance == "required"
            else {"type": "function", "function": {"name": "get_weather"}}
        )
        if guidance == "required":
            answer = '[{"name":"get_weather","parameters":{"city":"Paris"}}]'
    metadata, post = await _capture_rendered_reasoning_processors(
        vllm_processor_module,
        monkeypatch,
        tokenizer,
        request,
        _GLM_OPEN_PROMPT,
        parser_name,
        backend_defers_grammar,
    )
    if parser_name.startswith("glm") or backend_defers_grammar:
        assert metadata["reasoning_ended"] is (not backend_defers_grammar)
        assert post.reasoning_is_done is (not backend_defers_grammar)
    pieces = ["plan", "</think>", answer] if backend_defers_grammar else [answer]
    if combined_chunk:
        pieces = ["".join(pieces)]
    deltas = []
    for index, piece in enumerate(pieces):
        choice = post.process_output(
            SimpleNamespace(
                index=0,
                text=piece,
                token_ids=tokenizer.encode(piece, add_special_tokens=False),
                finish_reason="stop" if index == len(pieces) - 1 else None,
                logprobs=None,
            )
        )
        if choice:
            deltas.append(choice["delta"])
    reasoning = "".join(delta.get("reasoning_content") or "" for delta in deltas)
    assert reasoning == ("plan" if include_reasoning else "")
    calls = [call for delta in deltas for call in delta.get("tool_calls", [])]
    if guidance == "json":
        assert "".join(delta.get("content", "") for delta in deltas) == answer
        assert calls == []
        assert choice["finish_reason"] == "stop"
    else:
        assert "".join(delta.get("content", "") for delta in deltas) == ""
        assert len(calls) == 1
        assert calls[0]["function"] == {
            "name": "get_weather",
            "arguments": answer if guidance == "named" else '{"city":"Paris"}',
        }
        assert choice["finish_reason"] == "tool_calls"


@pytest.mark.asyncio
@pytest.mark.core
@pytest.mark.parametrize("tool_choice_kind", ["named", "required"])
@pytest.mark.parametrize(
    ("prompt_text", "backend_defers_grammar", "worker_output", "terminal_reasons"),
    [
        pytest.param(
            _GLM_OPEN_PROMPT,
            False,
            ("{answer}",),
            ("stop", "tool_calls"),
            id="json-before-finish",
        ),
        pytest.param(
            _GLM_OPEN_PROMPT,
            False,
            ("{answer_start}", "{answer_end}"),
            ("stop", "tool_calls"),
            id="split-json-before-finish",
        ),
        pytest.param(
            _GLM_CLOSED_PROMPT,
            False,
            ("{answer_start}", "{answer_end}"),
            ("stop", "tool_calls"),
            id="closed-prompt-split-json",
        ),
        pytest.param(
            _GLM_OPEN_PROMPT,
            True,
            ("{hidden_reasoning}", "</think>", "{answer}"),
            ("stop", "tool_calls"),
            id="tool-shaped-hidden-reasoning",
        ),
        pytest.param(
            _GLM_OPEN_PROMPT,
            True,
            ("{hidden_reasoning}", "</think>{answer_start}", "{answer_end}"),
            ("stop", "tool_calls"),
            id="split-json-starts-with-reasoning-close",
        ),
        pytest.param(
            _GLM_OPEN_PROMPT,
            True,
            ("{hidden_reasoning}",),
            ("length", "length"),
            id="length-limit-before-reasoning-close",
        ),
    ],
)
@pytest.mark.filterwarnings(
    "ignore:max_tokens is deprecated in favor of the max_completion_tokens field:DeprecationWarning"
)
async def test_glm_hidden_reasoning_replays_scripted_worker_chunks(
    vllm_processor_module,
    monkeypatch,
    tokenizer,
    tool_choice_kind,
    prompt_text,
    backend_defers_grammar,
    worker_output,
    terminal_reasons,
):
    """Replay forced tool streams with JSON on either side of the reasoning boundary."""
    request = {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Hi"}],
        "tools": TOOL_REQUEST["tools"],
        "tool_choice": (
            "required"
            if tool_choice_kind == "required"
            else {"type": "function", "function": {"name": "get_weather"}}
        ),
        "chat_template_kwargs": {"enable_thinking": False},
        "include_reasoning": False,
        "stream": True,
    }
    metadata, post = await _capture_rendered_reasoning_processors(
        vllm_processor_module,
        monkeypatch,
        tokenizer,
        request,
        prompt_text,
        "glm45",
        backend_defers_grammar,
    )
    assert metadata["sampling_options"]["guided_decoding"]["json"]
    assert metadata["reasoning_ended"] is (not backend_defers_grammar)

    arguments = '{"city":"Paris"}'
    answer = (
        '[{"name":"get_weather","parameters":{"city":"Paris"}}]'
        if tool_choice_kind == "required"
        else arguments
    )
    boundary = answer.index("Paris") + len("Pa")
    chunks = [
        piece.format(
            answer=answer,
            answer_start=answer[:boundary],
            answer_end=answer[boundary:],
            hidden_reasoning=answer.replace("Paris", "Rome"),
        )
        for piece in worker_output
    ]
    chunks.append("")

    worker_finish_reason, expected_finish_reason = terminal_reasons
    deltas = []
    for index, text in enumerate(chunks):
        choice = post.process_output(
            SimpleNamespace(
                index=0,
                text=text,
                token_ids=tokenizer.encode(text, add_special_tokens=False),
                finish_reason=worker_finish_reason
                if index == len(chunks) - 1
                else None,
                logprobs=None,
            )
        )
        if choice is not None:
            if index < len(chunks) - 1:
                assert choice["finish_reason"] is None
            deltas.append(choice["delta"])

    assert not any(
        delta.get("content") or delta.get("reasoning_content") for delta in deltas
    )
    calls = [
        (call["function"]["name"], json.loads(call["function"]["arguments"]))
        for delta in deltas
        for call in delta.get("tool_calls", [])
    ]
    expected_calls = (
        [("get_weather", {"city": "Paris"})]
        if expected_finish_reason == "tool_calls"
        else []
    )
    assert calls == expected_calls
    assert choice is not None
    assert choice["finish_reason"] == expected_finish_reason


def _make_processor(module, routed_engine):
    processor = module.VllmProcessor.__new__(module.VllmProcessor)
    processor.routed_engine = routed_engine
    processor.output_processor = _FakeOutputProcessor()
    return processor


def _base_preproc():
    return {
        "model": MODEL,
        "token_ids": [1, 2, 3],
        "stop_conditions": {"max_tokens": 4},
        "sampling_options": {"temperature": 0.0},
        "output_options": {},
        "eos_token_ids": [],
        "annotations": [],
        "routing": None,
    }


async def _run_generate(
    processor,
    preproc,
    *,
    request_id="request-id",
    mm_routing_info=None,
    context=None,
    request=None,
    post_processors=None,
):
    vllm_preproc = SimpleNamespace(
        sampling_params=SimpleNamespace(n=1),
        request_id="vllm-request",
        external_req_id=None,
    )
    if post_processors is None:
        post_processors = {0: _FakePostProcessor()}

    return [
        item
        async for item in processor._generate_and_stream(
            request_id,
            request if request is not None else {"model": MODEL},
            preproc,
            vllm_preproc,
            post_processors,
            mm_routing_info=mm_routing_info,
            context=context,
        )
    ]


def _parsed_steps(items):
    """The parsed steps among what the processor yielded (the rest are events)."""
    return [item for item in items if item.get("_dynamo_parsed")]


def _step_text(steps, index=0):
    return "".join(
        (step.get("delta") or {}).get("content", "")
        for step in steps
        if step["index"] == index
    )


class TestRoutedEnginePath:
    @pytest.mark.asyncio
    async def test_steps_carry_tokens_and_the_engine_usage_reports(
        self, vllm_processor_module
    ):
        """Dynamo computes usage from each step's tokens and the engine's reports."""
        reports = [
            {
                "prompt_tokens": 3,
                "completion_tokens": 1,
                "total_tokens": 4,
                "prompt_tokens_details": {"cached_tokens": 0},
            },
            {
                "prompt_tokens": 4,
                "completion_tokens": 4,
                "total_tokens": 8,
                "prompt_tokens_details": {"cached_tokens": 2},
            },
        ]
        responses = [
            {"token_ids": [101], "completion_usage": reports[0]},
            {"token_ids": [102, 103]},
            {"token_ids": [104], "completion_usage": reports[1]},
            {"token_ids": [105]},
            {"token_ids": [], "finish_reason": "stop"},
        ]
        processor = _make_processor(vllm_processor_module, _FakeRoutedEngine(responses))
        steps = _parsed_steps(await _run_generate(processor, _base_preproc()))

        assert [step.get("token_ids", []) for step in steps] == [
            [101],
            [102, 103],
            [104],
            [105],
            [],
        ]
        assert [step.get("completion_usage") for step in steps] == [
            reports[0],
            None,
            reports[1],
            None,
            None,
        ]

    @pytest.mark.asyncio
    async def test_stream_usage_retains_metadata_from_suppressed_chunk(
        self, vllm_processor_module
    ):
        class SuppressFirstDelta(_FakePostProcessor):
            def __init__(self):
                self.first = True

            def process_output(self, output):
                if self.first:
                    self.first = False
                    return None
                return super().process_output(output)

        processor = _make_processor(
            vllm_processor_module,
            _FakeRoutedEngine(
                [
                    {
                        "token_ids": [101, 102],
                        "completion_usage": {
                            "prompt_tokens": 3,
                            "completion_tokens": 2,
                            "total_tokens": 5,
                            "prompt_tokens_details": {"cached_tokens": 2},
                        },
                    },
                    {"token_ids": [103]},
                ]
            ),
        )
        chunks = await _run_generate(
            processor,
            _base_preproc(),
            post_processors={0: SuppressFirstDelta()},
        )
        # The suppressed delta's tokens and the engine's report still count.
        assert chunks[0] == {
            "_dynamo_parsed": True,
            "index": 0,
            "token_ids": [101, 102],
            "completion_usage": {
                "prompt_tokens": 3,
                "completion_tokens": 2,
                "total_tokens": 5,
                "prompt_tokens_details": {"cached_tokens": 2},
            },
        }
        assert chunks[1]["delta"] == {"content": "x"}
        assert chunks[1]["token_ids"] == [103]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "finish_reason",
        [
            {"error": "Multimodal SHM transfer failed"},
            "error: Multimodal SHM transfer failed",
        ],
    )
    async def test_generation_error_ends_stream_with_error_envelope(
        self,
        vllm_processor_module,
        finish_reason,
    ):
        class _UnexpectedOutputProcessor(_FakeOutputProcessor):
            def process_outputs(self, outputs):
                raise AssertionError("error response reached normal output processing")

        routed_engine = _FakeRoutedEngine(
            [
                {"token_ids": [], "index": 0, "finish_reason": finish_reason},
                {"token_ids": [101], "index": 0, "finish_reason": None},
            ]
        )
        processor = _make_processor(vllm_processor_module, routed_engine)
        processor.output_processor = _UnexpectedOutputProcessor()

        chunks = await _run_generate(processor, _base_preproc())

        assert chunks == [
            {
                "_dynamo_annotated": True,
                "event": "error",
                "comment": ["Multimodal SHM transfer failed"],
            }
        ]
        assert routed_engine.yielded == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "status,from_stream", [(None, False), (403, False), (404, True), (503, True)]
    )
    async def test_routed_error_is_raised_not_enveloped(
        self, vllm_processor_module, status, from_stream
    ):
        if status is None:
            rejection = WorkerUnavailable("prefill routing is still activating")
        else:
            message = IMAGE_FETCH_ERROR_MESSAGES.get(status, "worker unavailable")
            with pytest.raises(RoutedEngineError) as backend:
                _raise_routed_http_error(status, message)
            rejection = backend.value

        class _RejectingRoutedEngine(_FakeRoutedEngine):
            async def generate(self, preprocessed, **kwargs):
                if not from_stream:
                    raise rejection

                async def stream():
                    raise rejection
                    yield  # pragma: no cover

                return stream()

        processor = _make_processor(vllm_processor_module, _RejectingRoutedEngine([]))
        with pytest.raises(type(rejection)) as caught:
            await _run_generate(processor, _base_preproc())
        assert caught.value is rejection

    @pytest.mark.asyncio
    @pytest.mark.parametrize("http_status", [499, 529])
    @pytest.mark.parametrize("rejected_after_frames", [None, 1])
    async def test_routed_engine_error_is_raised_not_enveloped(
        self, vllm_processor_module, rejected_after_frames, http_status
    ):
        # Keep cancellation (499) and capacity (529) errors before or during a stream.
        with pytest.raises(RoutedEngineError) as raised:
            _raise_routed_http_error(http_status, "worker rejected request")
        rejection = raised.value

        class _RejectingRoutedEngine(_FakeRoutedEngine):
            async def generate(self, preprocessed, **kwargs):
                if rejected_after_frames is None:
                    raise rejection
                stream = await super().generate(preprocessed, **kwargs)

                async def _stream():
                    async for item in stream:
                        yield item
                    raise rejection

                return _stream()

        routed_engine = _RejectingRoutedEngine(
            [{"token_ids": [101], "index": 0}] * (rejected_after_frames or 0)
        )
        processor = _make_processor(vllm_processor_module, routed_engine)

        with pytest.raises(RoutedEngineError) as caught:
            await _run_generate(processor, _base_preproc())
        assert caught.value is rejection

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "request_options", [{}, {"logprobs": False, "top_logprobs": 0}]
    )
    async def test_unrequested_logprobs_skip_chunk_processing(
        self, vllm_processor_module, monkeypatch, request_options
    ):
        def unexpected_logprob_work(*args, **kwargs):
            raise AssertionError("unrequested logprobs must not be processed")

        monkeypatch.setattr(
            vllm_processor_module, "_append_worker_logprobs", unexpected_logprob_work
        )
        monkeypatch.setattr(
            vllm_processor_module, "_apply_choice_logprobs", unexpected_logprob_work
        )
        processor = _make_processor(
            vllm_processor_module,
            _FakeRoutedEngine(
                [
                    {
                        "token_ids": [101],
                        "log_probs": [-0.25],
                        "top_logprobs": [[{"token_id": 101, "logprob": -0.25}]],
                        "engine_data": {"prompt_logprobs": "unrequested"},
                    }
                ]
            ),
        )
        preproc = _base_preproc()
        steps = [
            item
            async for item in processor._generate_and_stream(
                "request-id",
                {"model": MODEL, **request_options},
                preproc,
                SimpleNamespace(
                    sampling_params=SimpleNamespace(n=1),
                    request_id="vllm-request",
                    external_req_id=None,
                ),
                {0: _FakePostProcessor()},
            )
        ]

        assert len(steps) == 1
        assert steps[0]["logprobs"] is None
        assert not processor.output_processor.request_states

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "texts,backend_end",
        [
            pytest.param(texts, backend_end, id=f"{case_name}-{backend_end}")
            for case_name, texts in [
                ("single", ("hello STOP",)),
                ("one-stop", ("hello STOP", "world")),
                ("both-stop", ("hello STOP", "world STOP")),
            ]
            for backend_end in [
                "metadata",
                "empty",
                "eof",
                "error",
                "error-finish",
                "abort",
            ]
        ]
        + [
            pytest.param(
                ("hello STOP",), "error-dict-finish", id="single-error-dict-finish"
            ),
            pytest.param(("hello STOP",), "close", id="single-close"),
            pytest.param(("hello STOP", "world"), "close", id="one-stop-close"),
            pytest.param(
                ("hello STOP", "world"),
                "metadata-other-choice",
                id="one-stop-metadata-other-choice",
            ),
            pytest.param(("hello STOP tail",), "empty", id="tokens-after-stop-empty"),
        ],
    )
    async def test_local_stop_preserves_late_backend_outcome(
        self, tokenizer, texts, backend_end
    ):
        import dynamo.frontend.vllm_processor as module

        request = {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Hello"}],
            "prompt_logprobs": 0,
            "nvext": {"extra_fields": ["prompt_logprobs"]},
        }
        sampling_params = SamplingParams(
            n=len(texts),
            max_tokens=16,
            stop=["STOP"],
            output_kind=module.RequestOutputKind.DELTA,
        )
        tokens = tokenizer.encode("Hello", add_special_tokens=False)
        vllm_preproc = module.EngineCoreRequest(
            request_id="internal",
            external_req_id="external",
            prompt_token_ids=tokens,
            mm_features=None,
            sampling_params=sampling_params,
            pooling_params=None,
            arrival_time=0.0,
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
        )
        posts = {
            index: StreamingPostProcessor(
                tokenizer=tokenizer,
                request_for_sampling=prepost_module.ChatCompletionRequest.model_validate(
                    request
                ),
                sampling_params=sampling_params,
                prompt_token_ids=tokens,
                tool_parser=None,
                reasoning_parser_class=None,
                chat_template_kwargs={},
            )
            for index in range(len(texts))
        }
        payload = [None, {"17": {"logprob": -0.25, "rank": 1}}]
        frames = [
            {
                "index": index,
                "token_ids": tokenizer.encode(text, add_special_tokens=False),
            }
            for index, text in enumerate(texts)
        ]
        # vLLM drops the tokens after a stop string it matches inside a frame.
        output_tokens = sum(
            len(
                tokenizer.encode(
                    text[: text.index("STOP") + len("STOP")]
                    if "STOP" in text
                    else text,
                    add_special_tokens=False,
                )
            )
            for text in texts
        )
        frames.append(
            {"token_ids": tokenizer.encode(" hidden", add_special_tokens=False)}
        )
        if backend_end == "error":
            frames.append(
                FakeRoutedItem(None, is_error=True, comments=["backend disconnected"])
            )
        elif backend_end != "eof":
            terminal = {"token_ids": [], "finish_reason": "length"}
            if backend_end == "metadata-other-choice":
                # The worker's report arrives on the other choice's last frame.
                terminal["index"] = 1
            if backend_end.startswith("metadata"):
                terminal["engine_data"] = {"prompt_logprobs": payload}
                terminal["completion_usage"] = {
                    "prompt_tokens": 7,
                    "completion_tokens": 999,
                    "prompt_tokens_details": {"cached_tokens": 0},
                }
            elif backend_end == "error-finish":
                terminal["finish_reason"] = "error: backend disconnected"
            elif backend_end == "error-dict-finish":
                terminal["finish_reason"] = {"error": "backend disconnected"}
            elif backend_end == "abort":
                terminal["finish_reason"] = "cancelled"
            frames.append(terminal)
        if len(texts) == 2 and backend_end != "metadata-other-choice":
            frames.append({"index": 1, "token_ids": [], "finish_reason": "length"})
        engine = _FakeRoutedEngine(frames)
        processor = _make_processor(module, engine)
        # vLLM 0.33 (enterprise) and 0.34 (CPU/XPU) use log_stats; remove once they ship 0.35.
        stats_kwarg = (
            "collect_stats"
            if "collect_stats"
            in inspect.signature(module.OutputProcessor.__init__).parameters
            else "log_stats"
        )
        processor.output_processor = module.OutputProcessor(
            tokenizer, **{stats_kwarg: False}
        )
        response_stream = processor._generate_and_stream(
            "external", request, _base_preproc(), vllm_preproc, posts
        )

        # The stopped choice's last step waits for the worker's prompt logprobs;
        # its tokens are reported at once.
        first = await anext(response_stream)
        assert first == {
            "_dynamo_parsed": True,
            "index": 0,
            "token_ids": frames[0]["token_ids"],
        }
        assert engine.yielded == 1
        assert len(processor.output_processor.request_states) == len(texts) - 1
        if backend_end == "close":
            await response_stream.aclose()
            assert engine.yielded == 1
            assert not processor.output_processor.request_states
            return

        envelopes = [first] + [item async for item in response_stream]
        assert not processor.output_processor.request_states
        steps = _parsed_steps(envelopes)
        if backend_end in {"error", "error-finish", "error-dict-finish", "abort"}:
            assert envelopes[-1]["event"] == "error"
            if backend_end == "error-dict-finish":
                assert envelopes[-1]["comment"] == ["backend disconnected"]
            assert not any(step.get("finish_reason") for step in steps)
            return
        expected_frames = len(frames)
        if backend_end == "metadata" and all("STOP" in text for text in texts):
            # Once metadata completes all local stops, release the stream before
            # reading another worker terminal for an already finished choice.
            expected_frames -= len(texts) - 1
        assert engine.yielded == expected_frames
        for index, text in enumerate(texts):
            assert _step_text(steps, index) == text.partition("STOP")[0]
            assert [
                step["finish_reason"]
                for step in steps
                if step["index"] == index and step.get("finish_reason")
            ] == ["stop" if "STOP" in text else "length"]
        # The worker's late report reaches Dynamo once, as the worker sent it,
        # on the choice whose frame carried it.
        metadata = backend_end.startswith("metadata")
        assert [
            (step["index"], step["engine_data"])
            for step in steps
            if "engine_data" in step
        ] == (
            [(terminal.get("index", 0), {"prompt_logprobs": payload})]
            if metadata
            else []
        )
        assert [
            step["completion_usage"] for step in steps if "completion_usage" in step
        ] == ([terminal["completion_usage"]] if metadata else [])
        # A choice's reasoning tokens are counted once, on the step that ends it.
        assert all(
            ("reasoning_tokens" in step) == ("finish_reason" in step) for step in steps
        )
        # Tokens after a local stop are not reported.
        assert _reported_tokens(steps) == output_tokens

    @pytest.mark.asyncio
    async def test_prompt_logprobs_survive_buffered_output(self, vllm_processor_module):
        payload = [None, {"17": {"logprob": -0.25, "rank": 1}}]
        processor = _make_processor(
            vllm_processor_module,
            _FakeRoutedEngine(
                [
                    {
                        "token_ids": [101],
                        "engine_data": {"prompt_logprobs": payload},
                    },
                    {"token_ids": [], "finish_reason": "stop"},
                ]
            ),
        )

        class OutputProcessor(_FakeOutputProcessor):
            def process_outputs(self, outputs):
                choice = SimpleNamespace(
                    index=0,
                    finish_reason=(
                        "stop" if outputs[0].finish_reason is not None else None
                    ),
                )
                return SimpleNamespace(
                    reqs_to_abort=[],
                    request_outputs=[SimpleNamespace(outputs=[choice])],
                )

        class BufferedPostProcessor(_FakePostProcessor):
            def process_output(self, output):
                if output.finish_reason is None:
                    return None
                choice = super().process_output(output)
                choice["finish_reason"] = output.finish_reason
                return choice

        processor.output_processor = OutputProcessor()
        preproc = _base_preproc()
        steps = [
            item
            async for item in processor._generate_and_stream(
                "prompt-logprobs",
                {"model": MODEL, "prompt_logprobs": 0},
                preproc,
                SimpleNamespace(
                    sampling_params=SimpleNamespace(n=1),
                    request_id="vllm-prompt-logprobs",
                ),
                {0: BufferedPostProcessor()},
            )
        ]

        # The engine data arrives before the parser releases anything; Dynamo
        # keeps its prompt logprobs for the chunk that ends the choice.
        assert steps[0] == {
            "_dynamo_parsed": True,
            "index": 0,
            "token_ids": [101],
            "engine_data": {"prompt_logprobs": payload},
        }
        assert steps[1]["delta"] == {"content": "x"}
        assert steps[1]["finish_reason"] == "stop"
        assert len(steps) == 2

    @pytest.mark.asyncio
    async def test_local_stop_in_the_workers_last_frame_is_the_reported_stop(
        self, tokenizer
    ):
        """A stop string matched in the frame that also ends the worker's stream
        is the reported stop, and the tokens after it are not reported."""
        import dynamo.frontend.vllm_processor as module

        request = {"model": MODEL, "messages": [{"role": "user", "content": "Hello"}]}
        sampling_params = SamplingParams(
            max_tokens=16, stop=["STOP"], output_kind=module.RequestOutputKind.DELTA
        )
        tokens = tokenizer.encode("Hello", add_special_tokens=False)
        vllm_preproc = module.EngineCoreRequest(
            request_id="internal",
            external_req_id="external",
            prompt_token_ids=tokens,
            mm_features=None,
            sampling_params=sampling_params,
            pooling_params=None,
            arrival_time=0.0,
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
        )
        posts = {
            0: StreamingPostProcessor(
                tokenizer=tokenizer,
                request_for_sampling=prepost_module.ChatCompletionRequest.model_validate(
                    request
                ),
                sampling_params=sampling_params,
                prompt_token_ids=tokens,
                tool_parser=None,
                reasoning_parser_class=None,
                chat_template_kwargs={},
            )
        }
        frame_ids = tokenizer.encode("hello STOP tail", add_special_tokens=False)
        kept_ids = tokenizer.encode("hello STOP", add_special_tokens=False)
        engine = _FakeRoutedEngine(
            [{"token_ids": frame_ids, "finish_reason": "eos", "stop_reason": 2}]
        )
        processor = _make_processor(module, engine)
        stats_kwarg = (
            "collect_stats"
            if "collect_stats" in inspect.signature(module.OutputProcessor).parameters
            else "log_stats"
        )
        processor.output_processor = module.OutputProcessor(
            tokenizer, **{stats_kwarg: False}
        )

        steps = [
            step
            async for step in processor._generate_and_stream(
                "external", request, _base_preproc(), vllm_preproc, posts
            )
        ]

        assert sum((step.get("token_ids") or [] for step in steps), []) == kept_ids
        last = steps[-1]
        assert last["finish_reason"] == "stop"
        assert last["stop_reason"] == "STOP"

    @pytest.mark.parametrize("late_prompt_logprobs", [None, "metadata", "eof"])
    @pytest.mark.parametrize(
        "n,other_request,backend_usage,natural_finish_first",
        [
            (1, False, False, False),
            (2, False, False, False),
            (1, True, False, False),
            (2, False, True, False),
            (2, False, True, True),
        ],
        ids=[
            "single-choice",
            "parallel-choices",
            "concurrent-request",
            "backend-usage",
            "earlier-backend-usage",
        ],
    )
    async def test_local_stop_releases_only_the_completed_request(
        self,
        tokenizer,
        n,
        other_request,
        backend_usage,
        natural_finish_first,
        late_prompt_logprobs,
        real_vllm_processor_module,
    ):
        """Stopped choices must not inflate the reported tokens."""
        module = real_vllm_processor_module

        sampling_params = SamplingParams(
            n=n, stop=["STOP"], output_kind=module.RequestOutputKind.DELTA
        )
        vllm_request = module.EngineCoreRequest(
            request_id="local-stop",
            external_req_id="local-stop",
            prompt_token_ids=[1],
            mm_features=None,
            sampling_params=sampling_params,
            pooling_params=None,
            arrival_time=0.0,
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
        )
        # Split the stop string across token chunks, as it arrives from a
        # tokenizer-free worker that leaves string stopping to the frontend.
        stop_tokens = tokenizer.encode("hello ST", add_special_tokens=False)
        stop_tokens += tokenizer.encode("OP", add_special_tokens=False)
        items = [{"token_ids": [token], "index": 0} for token in stop_tokens]
        expected_tokens = len(stop_tokens)
        expected_prompt_tokens = 128 if backend_usage else 1
        if n > 1:
            # The shared stream may deliver more tokens for the stopped choice
            # while another choice is still active.
            items.append({"token_ids": [42, 43], "index": 0})
            other_tokens = tokenizer.encode("other answer", add_special_tokens=False)
            items.append(
                {
                    "token_ids": other_tokens,
                    "index": 1,
                    "finish_reason": "length",
                }
            )
            expected_tokens += len(other_tokens)
            if backend_usage:
                items[-1]["completion_usage"] = {
                    "prompt_tokens": expected_prompt_tokens,
                    "completion_tokens": expected_tokens + 2,
                    "total_tokens": expected_prompt_tokens + expected_tokens + 2,
                    "prompt_tokens_details": {"cached_tokens": 64},
                }
            if natural_finish_first:
                # The natural finish reports usage before the local stop; the
                # terminal chunk must retain its metadata for aggregation.
                items.insert(0, items.pop())
                items.pop()  # No late chunk is consumed after both choices finish.
        prompt_payload = [None, {"17": {"logprob": -0.25, "rank": 1}}]
        if late_prompt_logprobs == "metadata":
            items.append(
                {"token_ids": [], "engine_data": {"prompt_logprobs": prompt_payload}}
            )
            if backend_usage:
                # A later sparse report must not erase the earlier cache count.
                items[-1]["completion_usage"] = {
                    "prompt_tokens": expected_prompt_tokens
                }
        expected_chunks = len(items) + (late_prompt_logprobs == "eof")
        items.append({"token_ids": [42], "index": 0})
        routed_engine = _FakeRoutedEngine(items)
        processor = _make_processor(module, routed_engine)
        # vLLM 0.33 (enterprise) and 0.34 (CPU/XPU) use log_stats; remove once they ship 0.35.
        stats_kwarg = (
            "collect_stats"
            if "collect_stats"
            in inspect.signature(module.OutputProcessor.__init__).parameters
            else "log_stats"
        )
        processor.output_processor = module.OutputProcessor(
            tokenizer, **{stats_kwarg: False}
        )
        if other_request:
            processor.output_processor.add_request(
                module.msgspec_replace(
                    vllm_request, request_id="unrelated", external_req_id="unrelated"
                ),
                None,
            )

        request = prepost_module.ChatCompletionRequest(
            model=MODEL, messages=[{"role": "user", "content": "hi"}]
        )
        posts = {
            index: StreamingPostProcessor(
                tokenizer=tokenizer,
                request_for_sampling=request,
                sampling_params=sampling_params,
                prompt_token_ids=[1],
                tool_parser=None,
                reasoning_parser_class=None,
                chat_template_kwargs={},
            )
            for index in range(n)
        }
        request_data = {"model": MODEL}
        if late_prompt_logprobs:
            request_data.update(
                prompt_logprobs=0,
                nvext={"extra_fields": ["prompt_logprobs"]},
            )
        chunks = [
            chunk
            async for chunk in processor._generate_and_stream(
                "local-stop", request_data, {}, vllm_request, posts
            )
        ]

        assert routed_engine.yielded == expected_chunks
        steps = _parsed_steps(chunks)
        assert steps == chunks
        assert {index: _step_text(steps, index) for index in range(n)} == (
            {0: "hello ", 1: "other answer"} if n > 1 else {0: "hello "}
        )
        assert {
            step["index"]: step["finish_reason"]
            for step in steps
            if step.get("finish_reason")
        } == ({0: "stop", 1: "length"} if n > 1 else {0: "stop"})
        assert _reported_tokens(steps) == expected_tokens
        # The worker's reports reach Dynamo as sent: it takes the prompt count
        # and details from them, and counts completion tokens from the steps.
        reports = [
            step["completion_usage"] for step in steps if "completion_usage" in step
        ]
        if backend_usage:
            assert reports[0]["prompt_tokens"] == expected_prompt_tokens
            assert reports[0]["prompt_tokens_details"] == {"cached_tokens": 64}
        else:
            assert reports == []
        assert [step["engine_data"] for step in steps if "engine_data" in step] == (
            [{"prompt_logprobs": prompt_payload}]
            if late_prompt_logprobs == "metadata"
            else []
        )
        assert set(processor.output_processor.request_states) == (
            {"unrelated"} if other_request else set()
        )

    @pytest.mark.asyncio
    async def test_backend_rejection_keeps_the_backend_status(
        self, vllm_processor_module
    ):
        # A worker-side rejection crosses the Rust boundary as a plain ValueError
        # whose text carries the real status. It must reach the client as that
        # status with that message -- not as a generic 500 with both discarded.
        class _RejectingEngine(_FakeRoutedEngine):
            async def generate(self, preprocessed, **kwargs):
                raise ValueError(
                    'BackendInvalidArgument: {"message":"The min_p and logit_bias '
                    "sampling parameters are not yet supported with speculative "
                    'decoding.","code":400}'
                )

        processor = _make_processor(vllm_processor_module, _RejectingEngine())

        with pytest.raises(HttpError) as excinfo:
            await _run_generate(processor, _base_preproc())

        assert excinfo.value.code == 400
        assert "min_p" in excinfo.value.message
        # The serialized envelope must not leak to the client.
        assert "BackendInvalidArgument" not in excinfo.value.message

    @pytest.mark.asyncio
    async def test_invalid_argument_rejection_propagates(self, vllm_processor_module):
        class _RefusingEngine(_FakeRoutedEngine):
            async def generate(self, preprocessed, **kwargs):
                raise InvalidArgument("use --enable-multimodal")

        processor = _make_processor(vllm_processor_module, _RefusingEngine())

        with pytest.raises(InvalidArgument, match="--enable-multimodal"):
            await _run_generate(processor, _base_preproc())

    @pytest.mark.asyncio
    async def test_genuine_internal_failure_is_still_internal(
        self, vllm_processor_module
    ):
        """A real engine fault stays internal, and is sent as a tagged frame."""

        class _BrokenEngine(_FakeRoutedEngine):
            async def generate(self, preprocessed, **kwargs):
                raise RuntimeError("CUDA out of memory")

        processor = _make_processor(vllm_processor_module, _BrokenEngine())

        chunks = await _run_generate(processor, _base_preproc())

        # Yielded, not raised: an error without the discriminator is not a 4xx.
        last = chunks[-1]
        # It must also be tagged. An untagged dict fails to parse and becomes a 500.
        assert last["_dynamo_annotated"] is True
        assert last["event"] == "error"
        assert "CUDA out of memory" in last["comment"][0]

    @pytest.mark.asyncio
    async def test_unregistered_choice_index_ends_the_stream(
        self, vllm_processor_module
    ):
        """An unknown choice index ends the stream instead of reading on."""

        class _WrongIndexOutputProcessor(_FakeOutputProcessor):
            def process_outputs(self, outputs):
                # Index 1 is never registered below, so the lookup misses.
                return SimpleNamespace(
                    reqs_to_abort=[],
                    request_outputs=[
                        SimpleNamespace(outputs=[SimpleNamespace(index=1)])
                    ],
                )

        # Two frames: with `continue` the second one yields a second error.
        routed_engine = _FakeRoutedEngine(
            [
                {"token_ids": [101], "index": 0, "finish_reason": None},
                {"token_ids": [102], "index": 0, "finish_reason": None},
            ]
        )
        processor = _make_processor(vllm_processor_module, routed_engine)
        processor.output_processor = _WrongIndexOutputProcessor()
        preproc = _base_preproc()
        vllm_preproc = SimpleNamespace(
            sampling_params=SimpleNamespace(n=1),
            request_id="vllm-request",
            external_req_id=None,
        )

        chunks = [
            item
            async for item in processor._generate_and_stream(
                "request-id",
                {"model": MODEL},
                preproc,
                vllm_preproc,
                {0: _FakePostProcessor()},
                mm_routing_info=None,
                context=None,
            )
        ]

        assert len(chunks) == 1, f"stream continued after the error: {chunks}"
        assert chunks[0]["event"] == "error"
        assert "Invalid postprocessor choice index 1" in chunks[0]["comment"][0]

    @pytest.mark.asyncio
    async def test_routed_engine_gets_extra_args_metadata(self, vllm_processor_module):
        routed_engine = _FakeRoutedEngine()
        processor = _make_processor(vllm_processor_module, routed_engine)
        preproc = _base_preproc()
        preproc["extra_args"] = {"mm_hashes": [123]}
        preproc["reasoning_ended"] = False
        preproc["reasoning_parser_kwargs"] = {
            "chat_template_kwargs": {"reasoning_effort": "high"}
        }
        preproc["mm_processor_kwargs"] = {"use_audio_in_video": True}

        await _run_generate(processor, preproc)

        assert routed_engine.requests[0]["extra_args"] == {
            "mm_hashes": [123],
            "reasoning_ended": False,
            "reasoning_parser_kwargs": {
                "chat_template_kwargs": {"reasoning_effort": "high"}
            },
            "mm_processor_kwargs": {"use_audio_in_video": True},
        }

    @pytest.mark.asyncio
    async def test_routed_stream_yields_parsed_steps(self, vllm_processor_module):
        routed_engine = _FakeRoutedEngine(
            [{"token_ids": [101], "index": 0, "finish_reason": None}]
        )
        processor = _make_processor(vllm_processor_module, routed_engine)

        steps = await _run_generate(processor, _base_preproc())

        # Dynamo builds the chunk: the step has no id, usage or metrics.
        assert steps == [
            {
                "_dynamo_parsed": True,
                "index": 0,
                "delta": {"content": "x"},
                "logprobs": None,
                "token_ids": [101],
            }
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("context_id", ["ctx-123", None])
    async def test_routed_stream_passes_the_caller_context(
        self, vllm_processor_module, context_id
    ):
        routed_engine = _FakeRoutedEngine(
            [
                {"token_ids": [101], "index": 0, "finish_reason": None},
                {"token_ids": [102], "index": 0, "finish_reason": "stop"},
            ]
        )
        processor = _make_processor(vllm_processor_module, routed_engine)

        steps = await _run_generate(
            processor,
            _base_preproc(),
            request_id="resolved-request",
            context=_FakeContext(context_id),
        )

        assert len(steps) == 2
        assert routed_engine.kwargs[0]["context"].id() == context_id


OBJECT_TYPED_TOOL_REQUEST = {
    "model": MODEL,
    "messages": [{"role": "user", "content": "set my profile"}],
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "set_profile",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "profile": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "age": {"type": "integer"},
                            },
                        }
                    },
                    "required": ["profile"],
                },
            },
        }
    ],
    "tool_choice": "auto",
}


# ---------------------------------------------------------------------------
# _prepare_request: schema-aware tool-parser end-to-end regression
# ---------------------------------------------------------------------------


class TestSchemaAwareToolParser:
    """Schema-aware parsers (e.g. qwen3_coder) need ``tools`` at construction
    to coerce object/array-typed parameter values from raw text into JSON;
    without them, the value comes through as a string-in-a-string inside the
    final ``arguments`` JSON.
    """

    def test_qwen3_coder_coerces_object_typed_arg(self, tokenizer):
        """qwen3_coder must coerce object-typed parameter values into nested
        objects, not leave them as JSON-encoded strings inside ``arguments``.
        """
        model_output = (
            "<tool_call><function=set_profile>\n"
            "<parameter=profile>\n"
            '{"name": "Alice", "age": 30}\n'
            "</parameter>\n"
            "</function></tool_call>"
        )

        from vllm.tool_parsers.qwen3_engine_tool_parser import Qwen3EngineToolParser

        request_for_sampling, parser, _, _, _ = _prepare_request(
            OBJECT_TYPED_TOOL_REQUEST,
            tokenizer=tokenizer,
            tool_parser_class=Qwen3EngineToolParser,
        )
        assert parser is not None, "Expected _prepare_request to construct the parser"

        result = parser.extract_tool_calls(model_output, request_for_sampling)

        assert result.tools_called, f"Expected tools_called=True; got {result!r}"
        assert len(result.tool_calls) == 1
        args = json.loads(result.tool_calls[0].function.arguments)
        assert isinstance(args["profile"], dict), (
            f"Schema-aware parser should coerce object-typed arg to dict; "
            f"got {type(args['profile']).__name__}: {args['profile']!r}"
        )
        assert args["profile"] == {"name": "Alice", "age": 30}


class _FakeStructuralTag:
    def __init__(self, value):
        self.value = value

    def model_dump(self):
        return self.value


class _FakeStructuralTagParser:
    structural_tag_model = None

    def __init__(self):
        self.requests = []

    def get_structural_tag(self, request, *, reasoning=False):
        self.requests.append(request)
        strict = [tool.function.strict for tool in request.tools]
        return _FakeStructuralTag({"format": {"strict": strict}})


class _FakeGrammarToolParser:
    def get_structural_tag(self, request, *, reasoning=False):
        return None


class _FakeAdjustRequestGrammarToolParser(_FakeGrammarToolParser):
    def __init__(self, tokenizer, tools):
        del tokenizer, tools

    def adjust_request(self, request):
        request.structured_outputs = StructuredOutputsParams(
            grammar='root ::= "<tool_call>"'
        )
        return request


class _FakePassthroughToolParser(_FakeGrammarToolParser):
    def __init__(self, tokenizer, tools):
        del tokenizer, tools

    def adjust_request(self, request):
        return request


class _FakeResponseFormatConsumingToolParser(_FakeAdjustRequestGrammarToolParser):
    def adjust_request(self, request):
        request.response_format = None
        return super().adjust_request(request)


class _FakeNativeSyntaxToolParser(_FakeGrammarToolParser):
    # Mirrors parsers like Gemma4Engine/PoolsideV1 that emit native tool syntax
    # and decline a forced JSON constraint for required/named choices.
    supports_required_and_named = False


class TestPreprocessRawRequestControls:
    """Transport-only controls must survive the preprocess_chat_request boundary.

    Regression: preprocess_chat_request passed the validated model into
    _prepare_request, making its dict-only reads of chat_template_args and root
    thinking unreachable. Direct _prepare_request tests do not cover this path.
    """

    @staticmethod
    def _renderer():
        return SimpleNamespace(
            render_messages_async=AsyncMock(
                return_value=(None, {"prompt_token_ids": [1]})
            )
        )

    @pytest.mark.asyncio
    async def test_chat_template_args_survive_preprocess(self, tokenizer):
        result = await prepost_module.preprocess_chat_request(
            {
                "model": MODEL,
                "messages": [{"role": "user", "content": "Hello"}],
                "chat_template_args": {"enable_thinking": False},
            },
            structural_tag_backend="auto",
            tokenizer=tokenizer,
            renderer=self._renderer(),
            tool_parser_class=None,
        )
        assert result.chat_template_kwargs.get("enable_thinking") is False

    @pytest.mark.asyncio
    async def test_root_thinking_suppresses_deployment_default(self, tokenizer):
        # An explicit root thinking control must block the deployment default
        # from injecting its own thinking_mode.
        result = await prepost_module.preprocess_chat_request(
            {
                "model": MODEL,
                "messages": [{"role": "user", "content": "Hello"}],
                "thinking": True,
            },
            structural_tag_backend="auto",
            tokenizer=tokenizer,
            renderer=self._renderer(),
            tool_parser_class=None,
            default_thinking_mode="disabled",
        )
        assert "thinking_mode" not in result.chat_template_kwargs


class _FakeResponseFormatConsumingReasoningParser:
    def __init__(self, tokenizer, chat_template_kwargs=None, model_config=None):
        del tokenizer, chat_template_kwargs, model_config

    def adjust_request(self, request):
        request.response_format = None
        return request


class TestChatParamsResponseFormat:
    """The renderer must see the caller's response_format, as in vLLM's serving.

    vLLM renders from build_chat_params() before any parser adjusts the request,
    and renderers such as Kimi K3 consume ChatParams.response_format directly.
    Stock vLLM 0.33.0's Mistral renderer/tokenizer do not forward that field.
    """

    def _prepare(self, tokenizer, request_extra, **parsers):
        request_for_sampling, _, _, _, chat_params = _prepare_request(
            {
                "model": MODEL,
                "messages": [{"role": "user", "content": "Hello"}],
                "response_format": {"type": "json_object"},
                **request_extra,
            },
            tokenizer=tokenizer,
            tool_parser_class=parsers.get("tool_parser_class"),
            reasoning_parser_class=parsers.get("reasoning_parser_class"),
        )
        return request_for_sampling, chat_params

    def test_without_parsers(self, tokenizer):
        request_for_sampling, chat_params = self._prepare(tokenizer, {})
        assert chat_params.response_format.type == "json_object"
        assert request_for_sampling.response_format.type == "json_object"

    def test_reasoning_parser_clears_it(self, tokenizer):
        # No tools: only the reasoning parser runs, as for a Mistral json_object request.
        request_for_sampling, chat_params = self._prepare(
            tokenizer,
            {},
            reasoning_parser_class=_FakeResponseFormatConsumingReasoningParser,
        )
        assert chat_params.response_format.type == "json_object"
        assert request_for_sampling.response_format is None

    def test_tool_parser_clears_it(self, tokenizer):
        request_for_sampling, chat_params = self._prepare(
            tokenizer,
            {"tools": TOOL_REQUEST["tools"], "tool_choice": "auto"},
            tool_parser_class=_FakeResponseFormatConsumingToolParser,
        )
        assert chat_params.response_format.type == "json_object"
        assert request_for_sampling.response_format is None


class _FakeStructuralTagReasoningParser:
    """A reasoning parser that rewrites the caller's constraint.

    Mirrors a real text-grammar parser converting response_format into the
    structural tag its model actually speaks.
    """

    # ReasoningParser's defaults: no markers.
    reasoning_start_str = None
    reasoning_end_str = None

    def __init__(self, tokenizer, chat_template_kwargs=None, model_config=None):
        del tokenizer, chat_template_kwargs
        self._model_config = model_config

    def adjust_request(self, request):
        request.skip_special_tokens = False
        request.structured_outputs = StructuredOutputsParams(
            structural_tag='{"format": "reasoning"}'
        )
        return request


class _FakePassthroughReasoningParser(_FakeStructuralTagReasoningParser):
    def adjust_request(self, request):
        return request


class _ModelConfigGatedReasoningParser(_FakeStructuralTagReasoningParser):
    """Rewrites the constraint only when it was given a model_config.

    This is the shipped Cohere parsers' actual contract:
    BaseCohereCommandReasoningParser.adjust_request reads
    ``self._model_config.architecture`` and returns the request untouched when the
    config is absent. A fake that ignores model_config cannot tell a working call
    from a no-op, which is how the missing kwarg went unnoticed.
    """

    def adjust_request(self, request):
        if self._model_config is None:
            return request
        return super().adjust_request(request)


class TestReasoningParserGuidanceForwarding:
    """A reasoning parser's guidance must be recomputed and forwarded.

    Regression: parser_guided_decoding was gated on `tool_parser is not None`, and
    build_tool_call_guided_decoding returns early when there is no tool-call
    guidance to build. A reasoning parser that rewrote the caller's constraint
    therefore never surfaced: the request carried the adjusted constraint while the
    engine received the pre-adjustment copy captured before _prepare_request ran.
    """

    @staticmethod
    def _request(**overrides):
        """A fresh request each call, so no test can perturb another's input."""
        return {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Hello"}],
            "response_format": {"type": "json_object"},
            **overrides,
        }

    @staticmethod
    def _renderer():
        return SimpleNamespace(
            render_messages_async=AsyncMock(
                return_value=(None, {"prompt_token_ids": [1]})
            )
        )

    async def _preprocess(self, tokenizer, *, request=None, **kwargs):
        kwargs.setdefault("tool_parser_class", None)
        return await prepost_module.preprocess_chat_request(
            request if request is not None else self._request(),
            structural_tag_backend="auto",
            tokenizer=tokenizer,
            renderer=self._renderer(),
            **kwargs,
        )

    @pytest.mark.asyncio
    async def test_rewrite_is_forwarded_without_a_tool_parser(self, tokenizer):
        """The whole point: no tool parser anywhere in the request."""
        result = await self._preprocess(
            tokenizer,
            reasoning_parser_class=_FakeStructuralTagReasoningParser,
        )

        assert result.guided_decoding == {"structural_tag": '{"format": "reasoning"}'}
        # The pre-adjustment copy must not win.
        assert result.guided_decoding != {"json": {"type": "object"}}

    @pytest.mark.asyncio
    async def test_passthrough_parser_keeps_the_caller_constraint(self, tokenizer):
        """adjust_request that changes nothing must not disturb the caller."""
        result = await self._preprocess(
            tokenizer,
            reasoning_parser_class=_FakePassthroughReasoningParser,
        )

        assert result.guided_decoding == {"json": {"type": "object"}}

    @pytest.mark.asyncio
    async def test_thinking_disabled_does_not_recompute(self, tokenizer):
        """The gate is off, so no parser runs and nothing may be recomputed.

        Recomputing here would forward a constraint from a parser that the
        postprocessor will not build.
        """
        result = await self._preprocess(
            tokenizer,
            request=self._request(chat_template_kwargs={"enable_thinking": False}),
            reasoning_parser_class=_FakeStructuralTagReasoningParser,
        )

        assert result.guided_decoding == {"json": {"type": "object"}}
        assert result.request_for_sampling.skip_special_tokens is not False

    @pytest.mark.asyncio
    async def test_rewrite_is_forwarded_with_a_tool_parser_also_active(self, tokenizer):
        """Attribution is measured, so a tool parser being present is irrelevant.

        Both parsers run against the same request inside _prepare_request. The
        snapshot taken between them shows the tool parser left the guidance alone
        and the reasoning parser rewrote it, so the rewrite is attributable and
        wins -- exactly as it does with no tool parser at all.
        """
        result = await self._preprocess(
            tokenizer,
            request=self._request(tools=TOOL_REQUEST["tools"], tool_choice="auto"),
            tool_parser_class=_FakePassthroughToolParser,
            reasoning_parser_class=_FakeStructuralTagReasoningParser,
        )

        assert result.guided_decoding == {"structural_tag": '{"format": "reasoning"}'}

    @pytest.mark.asyncio
    async def test_tool_parser_rewrite_still_loses_to_the_caller(self, tokenizer):
        """The other half: tool-path precedence is deliberately unchanged.

        Same measurement, opposite attribution -- the tool parser moved the
        guidance and the reasoning parser did not -- so the caller's explicit
        constraint still wins, as pinned by
        test_assistant_guidance_takes_precedence_over_auto_tool_guidance and the
        response-format-precedence row of TOOL_GUIDANCE_PARITY_CASES.
        """
        result = await self._preprocess(
            tokenizer,
            request=self._request(tools=TOOL_REQUEST["tools"], tool_choice="auto"),
            tool_parser_class=_FakeAdjustRequestGrammarToolParser,
            reasoning_parser_class=_FakePassthroughReasoningParser,
        )

        assert result.guided_decoding == {"json": {"type": "object"}}

    @pytest.mark.asyncio
    async def test_model_config_reaches_the_parser(self, tokenizer):
        """A parser that needs model_config must actually receive it.

        Without it the shipped Cohere parsers return the request untouched, which
        made the whole adjust_request() call a no-op for the only parser in vLLM
        that overrides it.
        """
        result = await self._preprocess(
            tokenizer,
            reasoning_parser_class=_ModelConfigGatedReasoningParser,
            model_config=SimpleNamespace(architecture="CohereForCausalLM"),
        )

        assert result.guided_decoding == {"structural_tag": '{"format": "reasoning"}'}

    @pytest.mark.asyncio
    async def test_without_model_config_the_gated_parser_is_a_no_op(self, tokenizer):
        """The negative control: same parser, no config, caller's constraint stands.

        This is the behaviour the PR shipped before model_config was threaded
        through -- kept so the pair documents the difference.
        """
        result = await self._preprocess(
            tokenizer,
            reasoning_parser_class=_ModelConfigGatedReasoningParser,
        )

        assert result.guided_decoding == {"json": {"type": "object"}}


class _PassthroughStreamingToolParser(ToolParser):
    """A tool parser that finds no tool call and passes the raw delta through.

    Subclasses the real ToolParser so every attribute the postprocessor touches
    exists, and returns the unstripped `delta_text` the way a real parser does.
    """

    def extract_tool_calls_streaming(self, **kwargs):
        return prepost_module.DeltaMessage(content=kwargs["delta_text"])

    def get_structural_tag(self, request, *, reasoning=False):
        return None


class _InactiveReasoningParser:
    """A configured reasoning parser that never becomes active on a request.

    `enable_thinking=False` and `response_reasoning_ended=True` both leave
    StreamingPostProcessor.reasoning_parser None, so this is only ever passed as a
    class -- constructing it is the bug this fake exists to catch.
    """

    def __init__(self, tokenizer, *, chat_template_kwargs):
        raise AssertionError("must not be constructed for an inactive request")


class _MarkerOwningToolParser(_PassthroughStreamingToolParser):
    """A tool parser that owns two of the tokenizer's special tokens."""

    tool_call_start_token = "<|im_start|>"
    tool_call_end_token = "<|im_end|>"


_GLM_CALL = (
    "<tool_call>get_weather<arg_key>city</arg_key><arg_value>{}</arg_value></tool_call>"
)
_GLM_TWO_CALLS = (
    "<think>x</think>" + _GLM_CALL.format("Paris") + _GLM_CALL.format("Rome")
)


def _assert_two_glm_calls_streamed(tokenizer, steps):
    from vllm.reasoning import ReasoningParserManager

    request, _, _, _, _ = _prepare_request(
        json.loads(json.dumps(TOOL_REQUEST)),
        tokenizer=tokenizer,
        tool_parser_class=None,
    )
    post = StreamingPostProcessor(
        tokenizer=tokenizer,
        request_for_sampling=request,
        sampling_params=SamplingParams(),
        prompt_token_ids=[],
        tool_parser=ToolParserManager.get_tool_parser("glm47")(
            tokenizer, tools=request.tools
        ),
        reasoning_parser_class=ReasoningParserManager.get_reasoning_parser("glm45"),
        chat_template_kwargs={},
        stream_response=True,
    )
    calls: dict[int, tuple[str, str]] = {}
    content = ""
    for n, (text, token_ids) in enumerate(steps):
        choice = post.process_output(
            SimpleNamespace(
                index=0,
                text=text,
                token_ids=token_ids,
                finish_reason="tool_calls" if n == len(steps) - 1 else None,
                logprobs=None,
            )
        )
        delta = choice["delta"] if choice else {}
        content += delta.get("content") or ""
        # Rebuild calls by index, as an OpenAI client does.
        for tool_call in delta.get("tool_calls") or []:
            function = tool_call.get("function") or {}
            name, arguments = calls.get(tool_call["index"], ("", ""))
            calls[tool_call["index"]] = (
                name + (function.get("name") or ""),
                arguments + (function.get("arguments") or ""),
            )

    assert [
        (name, json.loads(arguments)["city"])
        for name, arguments in (calls[i] for i in sorted(calls))
    ] == [("get_weather", "Paris"), ("get_weather", "Rome")], (calls, content)
    assert not content.strip(), content


@pytest.mark.parametrize("step_tokens", [3, 4, 5, 6])
def test_parallel_tool_calls_survive_multi_token_steps(tokenizer, step_tokens):
    """One step can close a call and open the next (e.g. MTP)."""
    ids = tokenizer.encode(_GLM_TWO_CALLS, add_special_tokens=False)
    for offset in range(step_tokens):
        steps = [ids[:offset]] if offset else []
        steps += [
            ids[i : i + step_tokens] for i in range(offset, len(ids), step_tokens)
        ]
        _assert_two_glm_calls_streamed(
            tokenizer,
            [(tokenizer.decode(s, skip_special_tokens=False), s) for s in steps],
        )


def test_parallel_tool_calls_survive_split_start_marker(tokenizer):
    end = _GLM_TWO_CALLS.index("</tool_call>")
    split = _GLM_TWO_CALLS.rindex("<tool_call>") + len("<tool")
    _assert_two_glm_calls_streamed(
        tokenizer,
        [
            (_GLM_TWO_CALLS[:end], []),
            (_GLM_TWO_CALLS[end:split], []),
            (_GLM_TWO_CALLS[split:], []),
        ],
    )


def test_tool_call_opener_split_at_reasoning_end(tokenizer):
    split = _GLM_TWO_CALLS.index("</think>") + len("</think><tool")
    _assert_two_glm_calls_streamed(
        tokenizer,
        [(_GLM_TWO_CALLS[:split], []), (_GLM_TWO_CALLS[split:], [])],
    )


@pytest.mark.parametrize(
    ("suffix_chunks", "expected_content", "expected_finish"),
    [
        (
            [
                "_ca",
                'll>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>',
            ],
            "I can help. ",
            "tool_calls",
        ),
        (["box"], "I can help. <toolbox", "stop"),
        ([""], "I can help. <tool", "stop"),
    ],
    ids=["split-tool-opener", "literal-prefix", "end-of-stream"],
)
def test_hermes_split_tool_opener_at_reasoning_end(
    tokenizer, suffix_chunks, expected_content, expected_finish
):
    request, _, _, _, _ = _prepare_request(
        {**TOOL_REQUEST, "tool_choice": "auto"},
        tokenizer=tokenizer,
        tool_parser_class=None,
    )
    post = StreamingPostProcessor(
        tokenizer=tokenizer,
        request_for_sampling=request,
        sampling_params=SamplingParams(),
        prompt_token_ids=[],
        tool_parser=ToolParserManager.get_tool_parser("hermes")(
            tokenizer, tools=request.tools
        ),
        reasoning_parser_class=_AccountingReasoningParser,
        chat_template_kwargs={},
    )
    # Reasoning ends on the end token, as with a real parser: a multi-token
    # chunk reaches this parser one token at a time.
    end_id = tokenizer.convert_tokens_to_ids("</think>")
    post.reasoning_parser.is_reasoning_end_streaming = Mock(
        side_effect=lambda current_token_ids, delta_token_ids: end_id in delta_token_ids
    )

    chunks = ["Think</think>I can help. <tool", *suffix_chunks]
    choices = []
    for index, text in enumerate(chunks):
        choice = post.process_output(
            SimpleNamespace(
                index=0,
                text=text,
                token_ids=tokenizer.encode(text, add_special_tokens=False),
                finish_reason="stop" if index == len(chunks) - 1 else None,
                logprobs=None,
            )
        )
        if choice is not None:
            choices.append(choice)

    assert choices[0]["delta"]["content"] == "I can help. "
    assert "".join(c["delta"].get("content", "") for c in choices) == expected_content
    assert choices[-1]["finish_reason"] == expected_finish
    calls = [call for c in choices for call in c["delta"].get("tool_calls", [])]
    if expected_finish == "tool_calls":
        assert len(calls) == 1
        assert calls[0]["function"]["name"] == "get_weather"
        assert json.loads(calls[0]["function"]["arguments"]) == {"city": "Paris"}
    else:
        assert calls == []


class TestControlMarkerStrip:
    """Unconsumed special tokens must not reach the client.

    A text-grammar reasoning parser can only split the stream if the model's
    content-kind markers survive detokenisation, which is why
    ParserEngine.adjust_request forces skip_special_tokens=False. Nothing then
    removes the markers the parser did not consume, so terminal ones leak into
    visible content -- the report was content = "<|end_message|>408<|end_message|>",
    a special token on that model's tokenizer. These use `<|im_end|>`, which is
    the equivalent on Qwen3-0.6B.
    """

    @staticmethod
    def _post(
        tokenizer,
        *,
        tool_parser=None,
        reasoning_parser_class=None,
        response_reasoning_ended=None,
        chat_template_kwargs=None,
        response_format=None,
    ):
        request = json.loads(json.dumps(TOOL_REQUEST))
        request.pop("tools", None)
        request["tool_choice"] = "none"
        if response_format is not None:
            request["response_format"] = response_format
        request, _, _, _, _ = _prepare_request(
            request, tokenizer=tokenizer, tool_parser_class=None
        )
        return StreamingPostProcessor(
            tokenizer=tokenizer,
            request_for_sampling=request,
            sampling_params=SamplingParams(),
            prompt_token_ids=[],
            tool_parser=tool_parser,
            reasoning_parser_class=reasoning_parser_class,
            chat_template_kwargs=chat_template_kwargs or {},
            response_reasoning_ended=response_reasoning_ended,
            stream_response=True,
        )

    @staticmethod
    def _content(post, text):
        choice = post.process_output(
            SimpleNamespace(
                index=0,
                text=text,
                token_ids=[],
                finish_reason="stop",
                logprobs=None,
            )
        )
        assert choice is not None
        return choice["delta"].get("content")

    @staticmethod
    def _chunked_content(post, chunks):
        content = ""
        for at, text in enumerate(chunks):
            choice = post.process_output(
                SimpleNamespace(
                    index=0,
                    text=text,
                    token_ids=[],
                    finish_reason="stop" if at == len(chunks) - 1 else None,
                    logprobs=None,
                )
            )
            if choice is not None:
                content += choice["delta"].get("content") or ""
        return content

    def test_reported_leak_is_removed(self, tokenizer):
        post = self._post(
            tokenizer, tool_parser=_PassthroughStreamingToolParser(tokenizer)
        )
        assert self._content(post, "<|im_end|>408<|im_end|>") == "408"

    def test_non_special_literal_of_the_same_shape_survives(self, tokenizer):
        """Looking like a control token is not proof of being one.

        `<|not_a_real_special_token|>` is absent from all_special_tokens and
        encodes to ordinary token IDs, so it is generated text and must reach the
        client intact.
        """
        post = self._post(
            tokenizer, tool_parser=_PassthroughStreamingToolParser(tokenizer)
        )
        literal = "The literal is <|not_a_real_special_token|>."
        assert self._content(post, literal) == literal

    def test_parser_owned_markers_are_preserved(self, tokenizer):
        """A marker the parser owns is wire format, consumed downstream."""
        post = self._post(tokenizer, tool_parser=_MarkerOwningToolParser(tokenizer))
        assert (
            post._strip_control_markers("<|im_start|>{}<|im_end|>")
            == "<|im_start|>{}<|im_end|>"
        )
        # A special token it does not own is still removed.
        assert post._strip_control_markers("<|endoftext|>x") == "x"

    def test_no_parser_configured_is_passthrough(self, tokenizer):
        """Only a *configured* parser forces skip_special_tokens off."""
        post = self._post(tokenizer)
        assert post.tool_parser is None and post.reasoning_parser is None
        assert self._content(post, "<|im_end|>408") == "<|im_end|>408"

    @pytest.mark.parametrize(
        "inactive_kwargs",
        [
            {"response_reasoning_ended": True},
            {"chat_template_kwargs": {"enable_thinking": False}},
        ],
        ids=["reasoning-already-ended", "thinking-disabled"],
    )
    def test_configured_but_inactive_reasoning_parser_still_strips(
        self, tokenizer, inactive_kwargs
    ):
        """The CONFIGURED parser forces skip_special_tokens off, not the instance.

        preprocessor.rs::parser_requires_special_tokens keys the
        skip_special_tokens=false default off the deployment's configured
        reasoning_parser NAME; it never sees this request's enable_thinking or
        response_reasoning_ended. But this class leaves self.reasoning_parser None on
        exactly those requests, so gating the strip on the instance made it a no-op
        precisely where markers still arrive undecoded.
        """
        post = self._post(
            tokenizer,
            reasoning_parser_class=_InactiveReasoningParser,
            **inactive_kwargs,
        )
        assert post.reasoning_parser is None
        assert self._content(post, "<|im_end|>408<|im_end|>") == "408"

    @pytest.mark.parametrize(
        "chunks",
        [
            ['{"note":"<|im_end|>"}'],
            ['{"a":"\\', '"<|im_end|>"}'],
            ['{"note":"', '<|im_end|>"}'],
        ],
        ids=["one-chunk", "split-escape", "split-string"],
    )
    def test_structured_json_keeps_literal_markers(self, tokenizer, chunks):
        """A marker inside the leading JSON document's strings is data (#19345)."""
        post = self._post(
            tokenizer,
            reasoning_parser_class=_InactiveReasoningParser,
            chat_template_kwargs={"enable_thinking": False},
            response_format={"type": "json_object"},
        )
        assert self._chunked_content(post, chunks) == "".join(chunks)

    @pytest.mark.parametrize(
        "text, expected, response_format",
        [
            ('{"a":1}<|im_end|>', '{"a":1}', "json_object"),
            ("<|im_end|>408", "408", "json_object"),
            ('{"a":1 <|im_end|>', '{"a":1 ', "json_object"),
            ('{"note":"<|im_end|>"}', '{"note":""}', "text"),
        ],
        ids=["after-document", "not-json", "unquoted-markup", "text-format"],
    )
    def test_structured_json_suffix_and_non_json_still_strip(
        self, tokenizer, text, expected, response_format
    ):
        post = self._post(
            tokenizer,
            reasoning_parser_class=_InactiveReasoningParser,
            chat_template_kwargs={"enable_thinking": False},
            response_format={"type": response_format},
        )
        assert self._content(post, text) == expected

    @pytest.mark.parametrize(
        "tool_choice, expected",
        [
            ("auto", '{"note":"<|im_end|>"}'),
            ("required", '{"note":""}'),
            (
                {"type": "function", "function": {"name": "get_weather"}},
                '{"note":""}',
            ),
        ],
        ids=["auto", "required", "named"],
    )
    def test_forced_tool_choice_with_retained_response_format_still_strips(
        self, tokenizer, tool_choice, expected
    ):
        # Some tool parsers leave response_format set even for forced choices.
        request, _, _, _, _ = _prepare_request(
            {
                **TOOL_REQUEST,
                "tool_choice": tool_choice,
                "response_format": {"type": "json_object"},
            },
            tokenizer=tokenizer,
            tool_parser_class=None,
        )
        post = StreamingPostProcessor(
            tokenizer=tokenizer,
            request_for_sampling=request,
            sampling_params=SamplingParams(),
            prompt_token_ids=[],
            tool_parser=_PassthroughStreamingToolParser(tokenizer, tools=request.tools),
            reasoning_parser_class=None,
            chat_template_kwargs={},
        )
        assert self._content(post, '{"note":"<|im_end|>"}<|im_end|>') == expected


class _Gemma4ChannelTokenizer:
    """The Qwen3 fixture plus Gemma 4's channel special tokens.

    Ids match google/gemma-4-E2B-it: `<|channel>`=100, `<channel|>`=101, and
    `thought\n` encodes to [45518, 107]. Keeps the file on its one model.
    """

    OPEN_ID = 100
    CLOSE_ID = 101
    LABEL_IDS = (45518, 107)

    def __init__(self, base):
        self._base = base

    def __getattr__(self, name):
        return getattr(self._base, name)

    @property
    def all_special_tokens(self):
        return [*self._base.all_special_tokens, "<|channel>", "<channel|>"]

    def convert_tokens_to_ids(self, token):
        ids = {"<|channel>": self.OPEN_ID, "<channel|>": self.CLOSE_ID}
        if token in ids:
            return ids[token]
        return self._base.convert_tokens_to_ids(token)

    def encode(self, text, add_special_tokens=True):
        if text == "thought\n" and not add_special_tokens:
            return list(self.LABEL_IDS)
        return self._base.encode(text, add_special_tokens=add_special_tokens)


_G4 = _Gemma4ChannelTokenizer
# (text, id) per generated token, as the engine detokenizes them.
_G4_LABEL_EMPTY = [
    ("", _G4.OPEN_ID),
    ("thought", _G4.LABEL_IDS[0]),
    ("\n", _G4.LABEL_IDS[1]),
    ("", _G4.CLOSE_ID),
    ("final", 7),
    (" answer", 8),
]
_G4_RAW_EMPTY = [
    ("<|channel>", _G4.OPEN_ID),
    ("thought", _G4.LABEL_IDS[0]),
    ("\n", _G4.LABEL_IDS[1]),
    ("<channel|>", _G4.CLOSE_ID),
    ("final", 7),
    (" answer", 8),
]
_G4_LABEL_NON_EMPTY = [
    ("", _G4.OPEN_ID),
    ("thought", _G4.LABEL_IDS[0]),
    ("\n", _G4.LABEL_IDS[1]),
    ("private", 9),
    ("", _G4.CLOSE_ID),
    ("final", 7),
    (" answer", 8),
]
_G4_LABEL_WITHOUT_CHANNEL = [
    ("thought", _G4.LABEL_IDS[0]),
    ("\n", _G4.LABEL_IDS[1]),
    ("final", 7),
    (" answer", 8),
]


def _gemma4_parser_classes():
    return (
        ToolParserManager.get_tool_parser("gemma4"),
        ReasoningParserManager.get_reasoning_parser("gemma4"),
    )


class TestGemma4EmptyThoughtChannel:
    """A leading empty Gemma 4 thought channel must not reach content.

    With the Gemma 4 parser pair configured, enable_thinking=false, and no
    tools, no parser runs, so the special tokens are removed but the plain
    `thought\n` label would leak. Mirrors the no-tool cases of
    assert_gemma4_without_enable_thinking in
    lib/llm/tests/postprocessor_parsing_stream.rs: every split point across
    two deltas plus a final empty chunk.
    """

    @staticmethod
    def _post(
        tokenizer,
        *,
        gemma4_parser_pair=True,
        chat_template_kwargs=None,
        response_reasoning_ended=None,
    ):
        request = json.loads(json.dumps(TOOL_REQUEST))
        request.pop("tools", None)
        request, _, _, _, _ = _prepare_request(
            request, tokenizer=tokenizer, tool_parser_class=None
        )
        _, reasoning_parser_class = _gemma4_parser_classes()
        return StreamingPostProcessor(
            tokenizer=_Gemma4ChannelTokenizer(tokenizer),
            request_for_sampling=request,
            sampling_params=SamplingParams(),
            prompt_token_ids=[],
            tool_parser=None,
            reasoning_parser_class=reasoning_parser_class,
            chat_template_kwargs=(
                {"enable_thinking": False}
                if chat_template_kwargs is None
                else chat_template_kwargs
            ),
            response_reasoning_ended=response_reasoning_ended,
            stream_response=True,
            gemma4_parser_pair=gemma4_parser_pair,
        )

    @staticmethod
    def _stream(post, deltas):
        """Feed (text, token_ids) deltas plus a final empty stop chunk."""
        pieces = []
        chunks = [*deltas, ("", [])]
        for i, (text, token_ids) in enumerate(chunks):
            last = i == len(chunks) - 1
            choice = post.process_output(
                SimpleNamespace(
                    index=0,
                    text=text,
                    token_ids=list(token_ids),
                    finish_reason="stop" if last else None,
                    logprobs=None,
                )
            )
            if last:
                assert choice is not None and choice["finish_reason"] == "stop"
            if choice is not None and choice["delta"].get("content"):
                pieces.append(choice["delta"]["content"])
        return "".join(pieces)

    @staticmethod
    def _text_splits(text):
        """Every char split into two text-only deltas (no token ids)."""
        return [[(text[:k], []), (text[k:], [])] for k in range(len(text) + 1)]

    @staticmethod
    def _token_splits(tokens):
        """Every token-boundary split into two deltas carrying their ids."""
        splits = []
        for k in range(len(tokens) + 1):
            deltas = []
            for part in (tokens[:k], tokens[k:]):
                deltas.append(
                    ("".join(t for t, _ in part), [token_id for _, token_id in part])
                )
            splits.append(deltas)
        return splits

    def _assert_all_splits(self, tokenizer, splits, expected, **post_kwargs):
        for deltas in splits:
            post = self._post(tokenizer, **post_kwargs)
            assert self._stream(post, deltas) == expected, deltas

    def test_pair_detected_from_parser_classes(self):
        tool_parser_class, reasoning_parser_class = _gemma4_parser_classes()
        assert is_gemma4_parser_pair(tool_parser_class, reasoning_parser_class)
        assert not is_gemma4_parser_pair(None, reasoning_parser_class)
        assert not is_gemma4_parser_pair(tool_parser_class, None)
        assert not is_gemma4_parser_pair(
            ToolParserManager.get_tool_parser("hermes"), reasoning_parser_class
        )

    def test_raw_empty_channel_text_is_stripped(self, tokenizer):
        self._assert_all_splits(
            tokenizer,
            self._text_splits("<|channel>thought\n<channel|>final answer"),
            "final answer",
        )

    def test_raw_empty_channel_tokens_are_stripped(self, tokenizer):
        self._assert_all_splits(
            tokenizer, self._token_splits(_G4_RAW_EMPTY), "final answer"
        )

    def test_bare_label_after_channel_token_is_stripped(self, tokenizer):
        """skip_special_tokens=true leaves only `thought\n`; the ids prove it."""
        self._assert_all_splits(
            tokenizer, self._token_splits(_G4_LABEL_EMPTY), "final answer"
        )

    @pytest.mark.parametrize("whitespace", ["\n", " \n\t"])
    @pytest.mark.parametrize(
        "tokens", [_G4_LABEL_EMPTY, _G4_RAW_EMPTY], ids=["hidden", "visible"]
    )
    def test_empty_channel_after_whitespace_is_stripped(
        self, tokenizer, whitespace, tokens
    ):
        """Leading whitespace must be skipped in both the text and token checks."""
        prefix = [
            (tokenizer.decode([token_id]), token_id)
            for token_id in tokenizer.encode(whitespace, add_special_tokens=False)
        ]
        self._assert_all_splits(
            tokenizer, self._token_splits([*prefix, *tokens]), "final answer"
        )
        post = self._post(tokenizer)
        deltas = [(text, [token_id]) for text, token_id in [*prefix, *tokens]]
        assert self._stream(post, deltas) == "final answer"

    @pytest.mark.parametrize(
        "tokens, expected",
        [
            (_G4_LABEL_WITHOUT_CHANNEL, "thought\nfinal answer"),
            (_G4_LABEL_NON_EMPTY, "thought\nprivatefinal answer"),
        ],
        ids=["ordinary-label", "non-empty-channel"],
    )
    def test_whitespace_before_other_text_is_preserved(
        self, tokenizer, tokens, expected
    ):
        """Whitespace does not make a label or a non-empty channel removable."""
        prefix = [
            (tokenizer.decode([token_id]), token_id)
            for token_id in tokenizer.encode("\n", add_special_tokens=False)
        ]
        self._assert_all_splits(
            tokenizer, self._token_splits([*prefix, *tokens]), "\n" + expected
        )

    def test_one_token_per_chunk_is_stripped(self, tokenizer):
        post = self._post(tokenizer)
        deltas = [(text, [token_id]) for text, token_id in _G4_LABEL_EMPTY]
        assert self._stream(post, deltas) == "final answer"

    @pytest.mark.parametrize("whitespace", ["", "\n"])
    def test_text_lagging_ids_is_stripped(self, tokenizer, whitespace):
        """A request `stop` makes vLLM's detokenizer hold text back, so the
        channel ids can be complete while the text is still `thought`."""
        post = self._post(tokenizer)
        deltas = [
            (whitespace, tokenizer.encode(whitespace, add_special_tokens=False)),
            ("", [100]),
            ("thought", [45518]),
            ("", [107]),
            ("", [101]),
            ("\nfinal", [7]),
            (" answer", [8]),
        ]
        assert self._stream(post, deltas) == "final answer"

    def test_plain_answer_is_unchanged(self, tokenizer):
        self._assert_all_splits(
            tokenizer, self._text_splits("final answer"), "final answer"
        )

    @pytest.mark.parametrize(
        "splits",
        [
            pytest.param(
                lambda cls: cls._token_splits(_G4_LABEL_WITHOUT_CHANNEL),
                id="token-ids",
            ),
            pytest.param(
                lambda cls: cls._text_splits("thought\nfinal answer"),
                id="no-token-ids",
            ),
        ],
    )
    def test_answer_starting_with_thought_label_is_unchanged(self, tokenizer, splits):
        """Without the channel token ids the label is ordinary answer text."""
        self._assert_all_splits(
            tokenizer,
            splits(TestGemma4EmptyThoughtChannel),
            "thought\nfinal answer",
        )

    def test_non_empty_channel_is_not_stripped(self, tokenizer):
        """Only the empty channel is removed; the markers still are."""
        self._assert_all_splits(
            tokenizer,
            self._token_splits(_G4_LABEL_NON_EMPTY),
            "thought\nprivatefinal answer",
        )
        raw_text = {_G4.OPEN_ID: "<|channel>", _G4.CLOSE_ID: "<channel|>"}
        raw_non_empty = [
            (raw_text.get(token_id, text), token_id)
            for text, token_id in _G4_LABEL_NON_EMPTY
        ]
        self._assert_all_splits(
            tokenizer, self._token_splits(raw_non_empty), "thought\nprivatefinal answer"
        )

    @pytest.mark.parametrize(
        "deltas, expected",
        [
            ([("<|chan", [])], "<|chan"),
            ([("thou", [])], "thou"),
            ([("", [_G4.OPEN_ID]), ("thought", [_G4.LABEL_IDS[0]])], "thought"),
            ([("  ", [])], "  "),
            ([("<|channel>thought\n<channel|>", [])], None),
        ],
        ids=["raw-prefix", "label-prefix", "label-with-ids", "whitespace", "full"],
    )
    def test_undecided_buffer_is_flushed_at_eof(self, tokenizer, deltas, expected):
        post = self._post(tokenizer)
        content = self._stream(post, deltas)
        assert content == (expected or "")

    @pytest.mark.parametrize(
        "post_kwargs",
        [
            {"gemma4_parser_pair": False},
            {"chat_template_kwargs": {}, "response_reasoning_ended": True},
            {
                "chat_template_kwargs": {"enable_thinking": True},
                "response_reasoning_ended": True,
            },
        ],
        ids=["parser-pair-not-configured", "thinking-unset", "thinking-enabled"],
    )
    def test_cleanup_needs_pair_and_disabled_thinking(self, tokenizer, post_kwargs):
        post = self._post(tokenizer, **post_kwargs)
        assert post._fast_plain_text and not post._empty_thought_pending
        deltas = [(text, [token_id]) for text, token_id in _G4_LABEL_EMPTY]
        assert self._stream(post, deltas) == "thought\nfinal answer"


class TestToolCallGuidedDecoding:
    def _request(self, tokenizer, **overrides):
        raw_request = {**TOOL_REQUEST, "tool_choice": "auto", **overrides}
        request, _, _, _, _ = _prepare_request(
            raw_request,
            tokenizer=tokenizer,
            tool_parser_class=None,
        )
        return request

    def test_mode_off_emits_no_guidance(self, tokenizer):
        parser = _FakeStructuralTagParser()
        guided = build_tool_call_guided_decoding(
            self._request(tokenizer),
            parser,
            structural_tag_mode="off",
            structural_tag_scope="always",
            structural_tag_schema="strict",
        )

        assert guided is None
        assert parser.requests == []

    # Forced choices need a JSON constraint even when structural tags are disabled.
    @pytest.mark.parametrize(
        "tool_choice",
        [
            "required",
            {"type": "function", "function": {"name": "get_weather"}},
        ],
    )
    def test_forced_choice_uses_json_guidance_when_mode_off(
        self, tokenizer, tool_choice
    ):
        parser = _FakeStructuralTagParser()
        guided = build_tool_call_guided_decoding(
            self._request(tokenizer, tool_choice=tool_choice),
            parser,
            structural_tag_mode="off",
        )

        assert guided is not None
        assert set(guided) == {"json"}
        assert parser.requests == []

    def test_named_closed_zero_arg_tool_uses_exact_regex_guidance(self, tokenizer):
        guided = build_tool_call_guided_decoding(
            self._request(
                tokenizer,
                tool_choice={"type": "function", "function": {"name": "get_weather"}},
                tools=[
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "parameters": {
                                "type": "object",
                                "properties": {},
                                "required": [],
                                "additionalProperties": False,
                            },
                        },
                    }
                ],
            ),
            tool_parser=None,
        )

        assert guided == {"regex": r"\{\}"}

    @pytest.mark.parametrize(
        "extra",
        [
            {"minProperties": 0},
            {"maxProperties": 1},
            {"examples": [{}]},
        ],
    )
    def test_zero_arg_schema_allows_neutral_bounds_and_annotations(self, extra):
        assert admits_only_empty_object(
            {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
                **extra,
            }
        )

    def test_required_choice_disables_parallel_calls_in_json_guidance(self, tokenizer):
        guided = build_tool_call_guided_decoding(
            self._request(
                tokenizer,
                tool_choice="required",
                parallel_tool_calls=False,
            ),
            tool_parser=None,
        )

        assert guided is not None
        assert guided["json"]["type"] == "array"
        assert guided["json"]["maxItems"] == 1

    def test_named_choice_with_array_parameters_gets_no_max_items(self, tokenizer):
        array_tool = {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {"type": "array", "items": {"type": "string"}},
            },
        }
        request = self._request(
            tokenizer,
            tools=[array_tool],
            tool_choice={"type": "function", "function": {"name": "get_weather"}},
            parallel_tool_calls=False,
        )
        guided = build_tool_call_guided_decoding(request, tool_parser=None)

        assert guided is not None
        assert guided["json"]["type"] == "array"
        assert "maxItems" not in guided["json"]

    # Parsers that require native tool syntax must not get a forced JSON schema.
    @pytest.mark.parametrize(
        "tool_choice",
        [
            "required",
            {"type": "function", "function": {"name": "get_weather"}},
        ],
    )
    def test_forced_choice_skips_json_for_native_syntax_parser(
        self, tokenizer, tool_choice
    ):
        guided = build_tool_call_guided_decoding(
            self._request(tokenizer, tool_choice=tool_choice),
            _FakeNativeSyntaxToolParser(),
            structural_tag_mode="off",
        )

        assert guided is None

    def test_strict_schema_uses_copy(self, tokenizer):
        request = self._request(tokenizer)
        parser = _FakeStructuralTagParser()
        guided = build_tool_call_guided_decoding(
            request,
            parser,
            structural_tag_mode="on",
            structural_tag_scope="always",
            structural_tag_schema="strict",
        )

        assert guided == {"structural_tag": {"format": {"strict": [True]}}}
        assert request.tools[0].function.strict is None
        assert parser.requests[0].messages is request.messages

    # In auto schema mode, omitted strict is schema-enforced. Only an explicit
    # strict:false opts out.
    def test_auto_schema_enforces_omitted_strict(self, tokenizer):
        parser = _FakeStructuralTagParser()
        guided = build_tool_call_guided_decoding(
            self._request(tokenizer),
            parser,
            structural_tag_mode="on",
            structural_tag_scope="always",
            structural_tag_schema="auto",
        )

        assert guided == {"structural_tag": {"format": {"strict": [True]}}}

    def test_auto_schema_preserves_explicit_strict_false(self, tokenizer):
        parser = _FakeStructuralTagParser()
        request = self._request(
            tokenizer,
            tools=[
                {
                    **TOOL_REQUEST["tools"][0],
                    "function": {
                        **TOOL_REQUEST["tools"][0]["function"],
                        "strict": False,
                    },
                }
            ],
        )

        guided = build_tool_call_guided_decoding(
            request,
            parser,
            structural_tag_mode="on",
            structural_tag_scope="always",
            structural_tag_schema="auto",
        )

        assert guided == {"structural_tag": {"format": {"strict": [False]}}}

    @pytest.mark.parametrize(
        "token_suffix", [":6124c78e", ""], ids=["suffixed", "plain"]
    )
    @pytest.mark.parametrize("tool_choice_kind", ["auto", "required", "named"])
    @pytest.mark.parametrize("stream_response", [False, True], ids=["batch", "stream"])
    def test_hyv4_structural_tag_matches_checkpoint_tokens(
        self, tokenizer, monkeypatch, token_suffix, tool_choice_kind, stream_response
    ):
        import vllm.envs as vllm_envs
        import xgrammar as xgr
        from vllm.tool_parsers.hy_v4_tool_parser import HYV4ToolParser

        # Dynamo's explicit policy must work without vLLM's environment gate.
        monkeypatch.setattr(vllm_envs, "VLLM_ENFORCE_STRICT_TOOL_CALLING", False)
        request = self._request(
            tokenizer,
            tools=[parity_tool()],
            tool_choice=tool_choice_value(tool_choice_kind),
        )
        markers = [
            f"<{closing}{name}{token_suffix}>"
            for name in ("tool_calls", "tool_call", "arg_key", "arg_value")
            for closing in ("", "/")
        ]
        # Only the vocabulary is needed to detect this checkpoint's suffix.
        vocab = {marker: index for index, marker in enumerate(markers)}
        parser = HYV4ToolParser(
            SimpleNamespace(get_vocab=lambda: vocab, init_kwargs={}), request.tools
        )
        assert parser.get_structural_tag(request) is None

        guided = build_tool_call_guided_decoding(
            request,
            parser,
            structural_tag_mode="on",
            structural_tag_scope="always",
        )
        assert guided is not None
        assert set(guided) == {"structural_tag"}
        compiler = xgr.GrammarCompiler(
            xgr.TokenizerInfo(["x"], vocab_type=xgr.VocabType.RAW), max_threads=1
        )
        compiled = compiler.compile_structural_tag(json.dumps(guided["structural_tag"]))
        native_output = (
            f"<tool_calls{token_suffix}><tool_call{token_suffix}>get_weather"
            f"<arg_key{token_suffix}>city</arg_key{token_suffix}>"
            f"<arg_value{token_suffix}>Paris</arg_value{token_suffix}>"
            f"</tool_call{token_suffix}></tool_calls{token_suffix}>"
        )
        assert xgr.GrammarMatcher(compiled).accept_string(native_output)
        assert not xgr.GrammarMatcher(compiled).accept_string(
            native_output.replace("get_weather", "unknown_tool")
        )

        post = StreamingPostProcessor(
            tokenizer=tokenizer,
            request_for_sampling=request,
            sampling_params=SamplingParams(),
            prompt_token_ids=[],
            tool_parser=parser,
            reasoning_parser_class=None,
            chat_template_kwargs={},
            stream_response=stream_response,
        )
        choice = post.process_output(
            SimpleNamespace(
                index=0,
                text=native_output,
                token_ids=list(vocab.values()),
                finish_reason="stop",
                logprobs=None,
            )
        )
        assert choice is not None
        assert choice["finish_reason"] == "tool_calls"
        assert not choice["delta"].get("content")
        function = choice["delta"]["tool_calls"][0]["function"]
        assert function["name"] == "get_weather"
        assert json.loads(function["arguments"]) == {"city": "Paris"}

    # poolside_v1 declines JSON guidance for forced choices, so nothing constrains
    # the native call's name; a named choice must still expose only that tool.
    @pytest.mark.parametrize("stream_response", [False, True], ids=["batch", "stream"])
    @pytest.mark.parametrize(
        "selected, generated",
        [
            ("get_weather", ["get_weather", "search_books"]),
            ("get_weather", ["search_books", "get_weather", "search_books"]),
            ("get_weather", ["search_books", "get_weather", "get_weather"]),
            ("search_books", ["get_weather"]),
            (None, ["search_books", "get_weather"]),
        ],
        ids=["selected_first", "selected_second", "dense", "none_selected", "auto"],
    )
    def test_named_choice_drops_other_native_tool_calls(
        self, tokenizer, selected, generated, stream_response
    ):
        from openai.lib.streaming.chat import ChatCompletionStreamState
        from openai.types.chat import ChatCompletionChunk
        from vllm.tool_parsers.poolside_v1_tool_parser import PoolsideV1ToolParser

        arguments = {"get_weather": {"city": "Paris"}, "search_books": {"query": "x"}}
        search_tool = {
            "type": "function",
            "function": {
                "name": "search_books",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                },
            },
        }
        request = self._request(
            tokenizer,
            tools=[TOOL_REQUEST["tools"][0], search_tool],
            tool_choice=(
                {"type": "function", "function": {"name": selected}}
                if selected
                else "auto"
            ),
        )
        parser = PoolsideV1ToolParser(tokenizer, request.tools)
        assert not parser.supports_required_and_named
        native_output = "".join(
            f"<tool_call>{name}\n"
            + "".join(
                f"<arg_key>{key}</arg_key><arg_value>{value}</arg_value>"
                for key, value in arguments[name].items()
            )
            + "</tool_call>"
            for name in generated
        )
        post = StreamingPostProcessor(
            tokenizer=tokenizer,
            request_for_sampling=request,
            sampling_params=SamplingParams(),
            prompt_token_ids=[],
            tool_parser=parser,
            reasoning_parser_class=None,
            chat_template_kwargs={},
            stream_response=stream_response,
        )
        # Small text pieces split markers, names and arguments across chunks.
        pieces = [native_output[i : i + 5] for i in range(0, len(native_output), 5)]
        choices = []
        for position, piece in enumerate(pieces):
            choice = post.process_output(
                SimpleNamespace(
                    index=0,
                    text=piece,
                    token_ids=[],
                    finish_reason="stop" if position == len(pieces) - 1 else None,
                    logprobs=None,
                )
            )
            if choice is not None:
                choices.append(choice)

        expected = [name for name in generated if selected in (None, name)]
        emitted = [
            call for choice in choices for call in choice["delta"].get("tool_calls", [])
        ]
        assert {call["index"] for call in emitted} == set(range(len(expected)))
        assert all(
            call["function"]["name"] in expected
            for call in emitted
            if call.get("function", {}).get("name")
        )
        assert not any(choice["delta"].get("content") for choice in choices)
        assert choices[-1]["finish_reason"] == ("tool_calls" if expected else "stop")

        state = ChatCompletionStreamState()
        for choice in choices:
            state.handle_chunk(
                ChatCompletionChunk(
                    id="test",
                    created=0,
                    model=MODEL,
                    object="chat.completion.chunk",
                    choices=[choice],
                )
            )
        calls = state.current_completion_snapshot.choices[0].message.tool_calls or []
        assert [call.function.name for call in calls] == expected
        assert [json.loads(call.function.arguments) for call in calls] == [
            arguments[name] for name in expected
        ]

    def test_named_choice_holds_arguments_sent_before_the_name(self, tokenizer):
        def call(index, name=None, arguments=None):
            return prepost_module.DeltaToolCall(
                index=index,
                id=f"call_{index}" if name else None,
                type="function" if name else None,
                function=prepost_module.DeltaFunctionCall(
                    name=name, arguments=arguments
                ),
            )

        # Each call's arguments start before its name arrives; index 1 calls
        # another tool and must be dropped with its early fragment.
        script = iter(
            [
                [call(0, arguments='{"city": ')],
                [call(0, name="get_weather")],
                [call(0, arguments='"Paris"}'), call(1, arguments='{"query": ')],
                [call(1, name="search_books"), call(1, arguments='"x"}')],
            ]
        )

        class ScriptedParser(_PassthroughStreamingToolParser):
            def extract_tool_calls_streaming(self, **kwargs):
                return prepost_module.DeltaMessage(tool_calls=next(script))

        request = self._request(
            tokenizer,
            tool_choice={"type": "function", "function": {"name": "get_weather"}},
        )
        post = StreamingPostProcessor(
            tokenizer=tokenizer,
            request_for_sampling=request,
            sampling_params=SamplingParams(),
            prompt_token_ids=[],
            tool_parser=ScriptedParser(tokenizer),
            reasoning_parser_class=None,
            chat_template_kwargs={},
        )
        emitted = []
        for position in range(4):
            choice = post.process_output(
                SimpleNamespace(
                    index=0,
                    text="x",
                    token_ids=[],
                    finish_reason="stop" if position == 3 else None,
                    logprobs=None,
                )
            )
            if choice is not None:
                emitted.extend(choice["delta"].get("tool_calls", []))

        assert {tool_call["index"] for tool_call in emitted} == {0}
        names = [tool_call["function"].get("name") for tool_call in emitted]
        assert [name for name in names if name] == ["get_weather"]
        arguments = "".join(
            tool_call["function"].get("arguments") or "" for tool_call in emitted
        )
        assert json.loads(arguments) == {"city": "Paris"}

    def test_drop_warning_bounds_model_generated_tool_names(self):
        # Markup parsers take everything up to a delimiter as the name.
        assert prepost_module._tool_name_for_log("search_books") == "'search_books'"
        logged = prepost_module._tool_name_for_log("x" * 10_000)
        assert len(logged) < 100
        assert logged.endswith("(10000 chars)")

    def test_structural_tag_builder_error_uses_forced_json_fallback(self, tokenizer):
        class RaisingParser(_FakeStructuralTagParser):
            def get_structural_tag(self, request, *, reasoning=False):
                del request, reasoning
                raise ValueError("unsupported schema")

        guided = build_tool_call_guided_decoding(
            self._request(tokenizer, tool_choice="required"),
            RaisingParser(),
            structural_tag_mode="on",
            structural_tag_scope="always",
        )

        assert guided is not None
        assert set(guided) == {"json"}

    @pytest.mark.parametrize("strict, expects_tag", [(True, True), (False, False)])
    def test_declared_model_registry_matches_pinned_vllm_auto_floor(
        self, tokenizer, monkeypatch, strict, expects_tag
    ):
        seen = {}

        class RegistryParser:
            structural_tag_model = "qwen_3_coder"

            def get_structural_tag(self, request):
                raise AssertionError(f"unexpected parser-level env gate: {request}")

        # vLLM 0.29.0 has no strict_level argument and returns no auto tag
        # when every tool is explicitly non-strict.
        def fake_get_model_structural_tag(*, model, tools, tool_choice, reasoning):
            seen.update(
                model=model,
                strict=tools[0].function.strict,
                tool_choice=tool_choice,
                reasoning=reasoning,
            )
            return _FakeStructuralTag({"format": {"type": "tag"}}) if strict else None

        monkeypatch.setattr(
            prepost_module,
            "get_model_structural_tag",
            fake_get_model_structural_tag,
        )

        request = self._request(
            tokenizer,
            tools=[
                {
                    **TOOL_REQUEST["tools"][0],
                    "function": {
                        **TOOL_REQUEST["tools"][0]["function"],
                        "strict": strict,
                    },
                }
            ],
        )
        guided = build_tool_call_guided_decoding(
            request,
            RegistryParser(),
            structural_tag_mode="on",
            structural_tag_scope="always",
        )

        assert guided == (
            {"structural_tag": {"format": {"type": "tag"}}} if expects_tag else None
        )
        assert seen == {
            "model": "qwen_3_coder",
            "strict": strict,
            "tool_choice": "auto",
            "reasoning": False,
        }

    # Parser-created grammar must survive preprocessing as guided decoding.
    @pytest.mark.asyncio
    async def test_parser_adjust_request_generated_grammar_is_forwarded(
        self, tokenizer
    ):
        result = await prepost_module.preprocess_chat_request(
            {**TOOL_REQUEST, "tool_choice": "required"},
            structural_tag_backend="auto",
            tokenizer=tokenizer,
            renderer=SimpleNamespace(
                render_messages_async=AsyncMock(
                    return_value=(None, {"prompt_token_ids": [1]})
                )
            ),
            tool_parser_class=_FakeAdjustRequestGrammarToolParser,
            structural_tag_mode="on",
            structural_tag_scope="auto",
            structural_tag_schema="strict",
        )

        assert result.guided_decoding == {"grammar": 'root ::= "<tool_call>"'}
        assert result.uses_dynamo_json_tool_call_fallback is False

    @pytest.mark.parametrize(
        "tool_parser_class",
        [None, _FakePassthroughToolParser],
        ids=["no-parser", "parser-without-guidance"],
    )
    @pytest.mark.asyncio
    async def test_generic_json_guidance_enables_matching_postprocessor(
        self, tokenizer, tool_parser_class
    ):
        result = await prepost_module.preprocess_chat_request(
            {**TOOL_REQUEST, "tool_choice": "required"},
            structural_tag_backend="auto",
            tokenizer=tokenizer,
            renderer=SimpleNamespace(
                render_messages_async=AsyncMock(
                    return_value=(None, {"prompt_token_ids": [1]})
                )
            ),
            tool_parser_class=tool_parser_class,
            structural_tag_mode="off",
        )

        assert result.guided_decoding is not None
        assert set(result.guided_decoding) == {"json"}
        assert result.uses_dynamo_json_tool_call_fallback is True

        post = StreamingPostProcessor(
            tokenizer=tokenizer,
            request_for_sampling=result.request_for_sampling,
            sampling_params=SamplingParams(),
            prompt_token_ids=result.prompt_token_ids,
            tool_parser=result.tool_parser,
            reasoning_parser_class=None,
            chat_template_kwargs=result.chat_template_kwargs,
            stream_response=False,
            uses_dynamo_json_tool_call_fallback=(
                result.uses_dynamo_json_tool_call_fallback
            ),
        )
        choice = post.process_output(
            SimpleNamespace(
                index=0,
                text='[{"name":"get_weather","parameters":{"city":"Paris"}}]',
                token_ids=[],
                finish_reason="stop",
                logprobs=None,
            )
        )

        assert choice is not None
        assert choice["finish_reason"] == "tool_calls"
        assert choice["delta"]["tool_calls"][0]["function"] == {
            "name": "get_weather",
            "arguments": '{"city":"Paris"}',
        }

    @pytest.mark.asyncio
    async def test_named_closed_zero_arg_regex_becomes_a_tool_call(self, tokenizer):
        request = json.loads(json.dumps(TOOL_REQUEST))
        request["tool_choice"] = {
            "type": "function",
            "function": {"name": "get_weather"},
        }
        request["tools"][0]["function"]["parameters"] = {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        }
        result = await prepost_module.preprocess_chat_request(
            request,
            structural_tag_backend="auto",
            tokenizer=tokenizer,
            renderer=SimpleNamespace(
                render_messages_async=AsyncMock(
                    return_value=(None, {"prompt_token_ids": [1]})
                )
            ),
            tool_parser_class=None,
            structural_tag_mode="off",
        )

        assert result.guided_decoding == {"regex": r"\{\}"}
        assert result.uses_dynamo_json_tool_call_fallback is True

        post = StreamingPostProcessor(
            tokenizer=tokenizer,
            request_for_sampling=result.request_for_sampling,
            sampling_params=SamplingParams(),
            prompt_token_ids=result.prompt_token_ids,
            tool_parser=result.tool_parser,
            reasoning_parser_class=None,
            chat_template_kwargs=result.chat_template_kwargs,
            stream_response=False,
            uses_dynamo_json_tool_call_fallback=(
                result.uses_dynamo_json_tool_call_fallback
            ),
        )
        choice = post.process_output(
            SimpleNamespace(
                index=0,
                text="{}",
                token_ids=[],
                finish_reason="stop",
                logprobs=None,
            )
        )

        assert choice is not None
        assert choice["finish_reason"] == "tool_calls"
        assert choice["delta"]["tool_calls"][0]["function"] == {
            "name": "get_weather",
            "arguments": "{}",
        }

    # Explicit assistant constraints must override automatic tool-call guidance.
    @pytest.mark.parametrize(
        "assistant_constraint, expected",
        [
            (
                {"response_format": {"type": "json_object"}},
                {"json": {"type": "object"}},
            ),
            ({"guided_regex": "yes|no"}, {"regex": "yes|no"}),
        ],
    )
    @pytest.mark.asyncio
    async def test_assistant_guidance_takes_precedence_over_auto_tool_guidance(
        self, tokenizer, assistant_constraint, expected
    ):
        result = await prepost_module.preprocess_chat_request(
            {
                **TOOL_REQUEST,
                "tool_choice": "auto",
                **assistant_constraint,
            },
            structural_tag_backend="auto",
            tokenizer=tokenizer,
            renderer=SimpleNamespace(
                render_messages_async=AsyncMock(
                    return_value=(None, {"prompt_token_ids": [1]})
                )
            ),
            tool_parser_class=_FakeResponseFormatConsumingToolParser,
            structural_tag_mode="on",
            structural_tag_scope="always",
        )

        assert result.guided_decoding == expected

    # A forced tool choice with a client-provided structured_outputs constraint
    # is a conflict: reject it rather than silently reuse or replace it. (The
    # parser-generated case is covered by the test above, which is not rejected.)
    @pytest.mark.asyncio
    async def test_forced_choice_with_client_structured_outputs_is_rejected(
        self, tokenizer
    ):
        with pytest.raises(InvalidArgument):
            await prepost_module.preprocess_chat_request(
                {
                    **TOOL_REQUEST,
                    "tool_choice": "required",
                    "structured_outputs": {"grammar": 'root ::= "not_a_tool_call"'},
                },
                tokenizer=tokenizer,
                renderer=SimpleNamespace(
                    render_messages_async=AsyncMock(
                        return_value=(None, {"prompt_token_ids": [1]})
                    )
                ),
                tool_parser_class=_FakePassthroughToolParser,
                structural_tag_mode="on",
            )

    # A forced tool choice plus an explicit constraint is a client error (400),
    # matching the Rust path, not a silently dropped constraint.
    @pytest.mark.asyncio
    async def test_forced_choice_with_explicit_constraint_is_rejected(self, tokenizer):
        with pytest.raises(InvalidArgument):
            await prepost_module.preprocess_chat_request(
                {
                    **TOOL_REQUEST,
                    "tool_choice": "required",
                    "guided_regex": "yes|no",
                },
                tokenizer=tokenizer,
                renderer=SimpleNamespace(
                    render_messages_async=AsyncMock(
                        return_value=(None, {"prompt_token_ids": [1]})
                    )
                ),
                tool_parser_class=_FakePassthroughToolParser,
                structural_tag_mode="on",
            )

    # response_format is scoped to the message returned to the user, not to tool
    # calls, so a forced tool choice drops it and keeps the tool constraint -- it
    # is NOT the 400 that guided_*/structured_outputs get. This matches
    # preprocessor/tool_choice.rs (clears gd.json) and vLLM's own
    # ToolParser.adjust_request (sets response_format = None).
    @pytest.mark.parametrize(
        "tool_choice",
        [
            "required",
            {"type": "function", "function": {"name": "get_weather"}},
        ],
        ids=["required", "named"],
    )
    @pytest.mark.parametrize(
        "response_format",
        [
            {"type": "json_object"},
            {
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": {"type": "object"}},
            },
        ],
        ids=["json_object", "json_schema"],
    )
    @pytest.mark.asyncio
    async def test_forced_choice_with_response_format_keeps_tool_guidance(
        self, tokenizer, tool_choice, response_format
    ):
        result = await prepost_module.preprocess_chat_request(
            {
                **TOOL_REQUEST,
                "tool_choice": tool_choice,
                "response_format": response_format,
            },
            structural_tag_backend="auto",
            tokenizer=tokenizer,
            renderer=SimpleNamespace(
                render_messages_async=AsyncMock(
                    return_value=(None, {"prompt_token_ids": [1]})
                )
            ),
            tool_parser_class=_FakeResponseFormatConsumingToolParser,
            structural_tag_mode="on",
        )

        # The parser's tool grammar survives; response_format is dropped rather
        # than rejected or allowed to win.
        assert result.guided_decoding == {"grammar": 'root ::= "<tool_call>"'}

    # response_format={"type": "structural_tag"} is not a content format -- vLLM
    # normalizes it into structured_outputs.structural_tag, a grammar over the
    # whole token stream. A forced choice must reject it rather than silently
    # discard it the way the json_object/json_schema variants are dropped.
    @pytest.mark.asyncio
    async def test_forced_choice_with_structural_tag_response_format_is_rejected(
        self, tokenizer
    ):
        with pytest.raises(InvalidArgument):
            await prepost_module.preprocess_chat_request(
                {
                    **TOOL_REQUEST,
                    "tool_choice": "required",
                    "response_format": {
                        "type": "structural_tag",
                        "format": {"type": "any_text"},
                    },
                },
                tokenizer=tokenizer,
                renderer=SimpleNamespace(
                    render_messages_async=AsyncMock(
                        return_value=(None, {"prompt_token_ids": [1]})
                    )
                ),
                tool_parser_class=_FakePassthroughToolParser,
                structural_tag_mode="on",
            )

    # On the DYN_VLLM_SKIP_REQUEST_VALIDATION fast path, an already-typed `tools`
    # list means the request is never re-validated, so `tool_choice` stays a raw
    # dict. vLLM branches on the typed named param: get_json_schema_from_tools
    # returns None for a dict (no constraint at all) and get_structural_tag raises
    # AttributeError on .model_dump(). Normalize once at the validation boundary.
    def _fast_path_named_request(self, tokenizer):
        typed_tools = _prepare_request(
            TOOL_REQUEST, tokenizer=tokenizer, tool_parser_class=None
        )[0].tools
        return prepost_module._validate_chat_completion_request(
            {
                **TOOL_REQUEST,
                "tools": typed_tools,
                "tool_choice": {
                    "type": "function",
                    "function": {"name": "get_weather"},
                },
            }
        )

    def test_raw_named_tool_choice_is_normalized_at_the_boundary(self, tokenizer):
        request = self._fast_path_named_request(tokenizer)
        assert not isinstance(request.tool_choice, dict)
        assert request.tool_choice.function.name == "get_weather"

    def test_normalized_named_choice_still_builds_json_schema(self, tokenizer):
        guided = build_tool_call_guided_decoding(
            self._fast_path_named_request(tokenizer), None
        )
        assert guided is not None, "named forced choice must still be constrained"
        assert "json" in guided

    def test_normalized_named_choice_does_not_break_structural_tag(self, tokenizer):
        # Regression: a raw dict reached vLLM's structural-tag registry and raised
        # AttributeError on .model_dump(), surfacing as a 500 rather than a
        # constraint. Uses the REAL hermes parser -- a fake never reaches the
        # registry, so it cannot reproduce this.
        from vllm.tool_parsers import ToolParserManager

        hermes_cls = ToolParserManager.get_tool_parser("hermes")
        request = self._fast_path_named_request(tokenizer)
        parser = hermes_cls(tokenizer, request.tools)

        guided = build_tool_call_guided_decoding(
            request, parser, structural_tag_mode="on"
        )

        assert guided is not None
        assert "structural_tag" in guided

    # A malformed tool_choice object is not a named tool choice, so it must not be
    # treated as forced and must not trigger the forced-choice conflict check.
    @pytest.mark.parametrize(
        "tool_choice",
        [{}, {"type": "function"}, {"type": "function", "function": {}}],
        ids=["empty", "no_function", "no_name"],
    )
    def test_malformed_tool_choice_is_not_forced(self, tool_choice):
        assert prepost_module._is_named_tool_choice(tool_choice) is False
        assert prepost_module._is_forced_tool_choice(tool_choice) is False

    # Legacy guided_* conflicts must be rejected rather than silently discarded.
    @pytest.mark.asyncio
    async def test_legacy_guided_fields_reject_conflicts(self, tokenizer):
        with pytest.raises(
            InvalidArgument,
            match="Only one guided-decoding constraint can be set; received: json, regex",
        ):
            await prepost_module.preprocess_chat_request(
                {
                    "model": MODEL,
                    "messages": [{"role": "user", "content": "Hello"}],
                    "guided_json": {"type": "object"},
                    "guided_regex": "\\d+",
                },
                tokenizer=tokenizer,
                renderer=SimpleNamespace(
                    render_messages_async=AsyncMock(
                        return_value=(None, {"prompt_token_ids": [1]})
                    )
                ),
                tool_parser_class=None,
            )

    # Keep vLLM's guidance decisions aligned with the shared backend matrix.
    @pytest.mark.parametrize(
        "case",
        TOOL_GUIDANCE_PARITY_CASES,
        ids=lambda case: case.name,
    )
    @pytest.mark.asyncio
    async def test_shared_tool_guidance_policy(self, tokenizer, case):
        request = {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Hello"}],
        }
        if case.has_tools:
            request["tools"] = [parity_tool()]
            request["tool_choice"] = tool_choice_value(case.tool_choice)
        if case.has_assistant_constraint:
            request["response_format"] = assistant_response_format()

        result = await prepost_module.preprocess_chat_request(
            request,
            structural_tag_backend="auto",
            tokenizer=tokenizer,
            renderer=SimpleNamespace(
                render_messages_async=AsyncMock(
                    return_value=(None, {"prompt_token_ids": [1]})
                )
            ),
            tool_parser_class=_FakeResponseFormatConsumingToolParser,
            structural_tag_mode="on",
            structural_tag_scope="always",
        )

        assert (
            classify_guidance_source(
                result.guided_decoding,
                has_assistant_constraint=case.has_assistant_constraint,
            )
            == case.expected
        )

    def test_tool_choice_none_does_not_request_vllm_guidance(self, tokenizer):
        parser = _FakeStructuralTagParser()
        guided = build_tool_call_guided_decoding(
            self._request(tokenizer, tool_choice="none"),
            parser,
            structural_tag_mode="on",
            structural_tag_scope="always",
            structural_tag_schema="strict",
        )

        assert guided is None
        assert parser.requests == []

    @pytest.mark.parametrize(
        "schema_mode, expects_unconstrained_schema",
        [("auto", True), ("strict", False)],
    )
    def test_vllm_parser_receives_schema_mode(
        self, tokenizer, schema_mode, expects_unconstrained_schema
    ):
        tools = [
            TOOL_REQUEST["tools"][0],
            {
                "type": "function",
                "function": {
                    "name": "get_temperature",
                    "description": "Get the temperature for a location",
                    "parameters": {
                        "type": "object",
                        "properties": {"location": {"type": "string"}},
                        "required": ["location"],
                    },
                    "strict": False,
                },
            },
        ]
        tools[0] = {
            **tools[0],
            "function": {**tools[0]["function"], "strict": True},
        }
        request = self._request(tokenizer, tools=tools)
        parser = _FakeStructuralTagParser()

        guided = build_tool_call_guided_decoding(
            request,
            parser,
            structural_tag_mode="on",
            structural_tag_scope="always",
            structural_tag_schema=schema_mode,
        )

        assert guided is not None
        strict_values = guided["structural_tag"]["format"]["strict"]
        assert strict_values == [True, not expects_unconstrained_schema]

    def test_auto_scope_requires_parallel_tool_calls_to_be_explicit(self, tokenizer):
        explicit_request = self._request(tokenizer, parallel_tool_calls=False)
        request = type(explicit_request).model_construct(
            _fields_set=explicit_request.model_fields_set - {"parallel_tool_calls"},
            **explicit_request.__dict__,
        )

        assert request.parallel_tool_calls is False
        assert "parallel_tool_calls" not in request.model_fields_set
        assert not prepost_module._should_build_tool_call_guidance(
            request,
            structural_tag_mode="on",
            structural_tag_scope="auto",
        )

    @pytest.mark.parametrize(
        "mode, tool_choice, scope, strict, parallel, expected",
        [
            ("off", "auto", "always", False, None, False),
            ("off", "none", "always", False, None, False),
            (
                "on",
                {"type": "function", "function": {"name": "get_weather"}},
                "auto",
                False,
                None,
                True,
            ),
            ("on", "none", "auto", False, None, False),
            ("on", "required", "auto", False, None, True),
            ("on", "auto", "always", False, None, True),
            ("on", "auto", "auto", True, None, True),
            ("on", "auto", "auto", False, False, True),
            ("on", "auto", "auto", False, None, False),
        ],
    )
    def test_runtime_policy_matrix(
        self,
        tokenizer,
        mode,
        tool_choice,
        scope,
        strict,
        parallel,
        expected,
    ):
        request = self._request(
            tokenizer,
            tool_choice=tool_choice,
            parallel_tool_calls=parallel,
            tools=[
                {
                    **TOOL_REQUEST["tools"][0],
                    "function": {
                        **TOOL_REQUEST["tools"][0]["function"],
                        "strict": strict,
                    },
                }
            ],
        )

        assert (
            prepost_module._should_build_tool_call_guidance(
                request,
                structural_tag_mode=mode,
                structural_tag_scope=scope,
            )
            is expected
        )


# ---------------------------------------------------------------------------
# _prepare_request: chat_template_kwargs forwarding
# ---------------------------------------------------------------------------


@pytest.mark.core
class TestChatTemplateKwargsForwarding:
    """chat_template_kwargs from the request are forwarded to ChatParams.

    Uses Qwen3 which supports enable_thinking: False to suppress <think> blocks.
    """

    @staticmethod
    def _messages():
        return [{"role": "user", "content": "Hello"}]

    def _prepare(self, request, tokenizer):
        """Return (chat_params, messages) from _prepare_request."""
        _, _, _, messages, chat_params = _prepare_request(
            request,
            tokenizer=tokenizer,
            tool_parser_class=None,
        )
        return chat_params, messages

    def _render(self, tokenizer, chat_params) -> str:
        """Render prompt text using the chat_params template kwargs."""
        kwargs = {**chat_params.chat_template_kwargs, "tokenize": False}
        return tokenizer.apply_chat_template(self._messages(), **kwargs)

    def test_qwen3_enable_thinking_true_no_closed_think_block(self, tokenizer):
        """enable_thinking=True leaves reasoning open (model generates <think> itself)."""
        chat_params, _ = self._prepare(
            {
                "model": MODEL,
                "messages": self._messages(),
                "chat_template_kwargs": {"enable_thinking": True},
            },
            tokenizer,
        )
        prompt = self._render(tokenizer, chat_params)
        assert "</think>" not in prompt

    def test_qwen3_thinking_flag_changes_tokens(self, tokenizer):
        """enable_thinking=True vs False produces different rendered prompts."""
        think_params, _ = self._prepare(
            {
                "model": MODEL,
                "messages": self._messages(),
                "chat_template_kwargs": {"enable_thinking": True},
            },
            tokenizer,
        )
        no_think_params, _ = self._prepare(
            {
                "model": MODEL,
                "messages": self._messages(),
                "chat_template_kwargs": {"enable_thinking": False},
            },
            tokenizer,
        )
        assert self._render(tokenizer, think_params) != self._render(
            tokenizer, no_think_params
        )

    def test_reasoning_effort_forwarded_to_template_kwargs(self, tokenizer):
        """reasoning_effort is always present in chat_params.chat_template_kwargs."""
        chat_params, _ = self._prepare(
            {
                "model": MODEL,
                "messages": self._messages(),
                "reasoning_effort": "low",
            },
            tokenizer,
        )
        assert chat_params.chat_template_kwargs.get("reasoning_effort") == "low"

    def test_reasoning_effort_takes_precedence_over_deployment_default(self, tokenizer):
        _, _, chat_template_kwargs, _, _ = _prepare_request(
            {
                "model": MODEL,
                "messages": self._messages(),
                "reasoning_effort": "high",
            },
            tokenizer=tokenizer,
            tool_parser_class=None,
            default_thinking_mode="disabled",
        )

        assert chat_template_kwargs["reasoning_effort"] == "high"
        assert "thinking" not in chat_template_kwargs
        assert "enable_thinking" not in chat_template_kwargs
        assert "thinking_mode" not in chat_template_kwargs

    def test_default_thinking_mode_disabled_reaches_template_kwargs(self, tokenizer):
        _, _, chat_template_kwargs, _, chat_params = _prepare_request(
            {
                "model": MODEL,
                "messages": self._messages(),
            },
            tokenizer=tokenizer,
            tool_parser_class=None,
            default_thinking_mode="disabled",
        )

        for kwargs in (chat_template_kwargs, chat_params.chat_template_kwargs):
            assert kwargs["thinking"] is False
            assert kwargs["enable_thinking"] is False
            assert kwargs["thinking_mode"] == "disabled"

    def test_default_thinking_mode_does_not_override_request_kwargs(self, tokenizer):
        _, _, chat_template_kwargs, _, chat_params = _prepare_request(
            {
                "model": MODEL,
                "messages": self._messages(),
                "chat_template_kwargs": {"enable_thinking": True},
            },
            tokenizer=tokenizer,
            tool_parser_class=None,
            default_thinking_mode="disabled",
        )

        for kwargs in (chat_template_kwargs, chat_params.chat_template_kwargs):
            assert kwargs["enable_thinking"] is True
            assert "thinking" not in kwargs
            assert "thinking_mode" not in kwargs

    def test_null_root_thinking_does_not_suppress_deployment_default(self, tokenizer):
        _, _, chat_template_kwargs, _, _ = _prepare_request(
            {
                "model": MODEL,
                "messages": self._messages(),
                "thinking": None,
            },
            tokenizer=tokenizer,
            tool_parser_class=None,
            default_thinking_mode="disabled",
        )

        assert chat_template_kwargs["enable_thinking"] is False


@pytest.mark.parametrize(
    ("runtime_config", "expected"),
    [
        ({"context_length": 1048576}, 1048576),
        ({}, None),
        ({"context_length": None}, None),
        ({"context_length": 0}, None),
        ({"context_length": -1}, None),
        ({"context_length": "1048576"}, None),
        ({"context_length": True}, None),
        (None, None),
    ],
)
def test_runtime_config_context_length(vllm_processor_module, runtime_config, expected):
    mdc = SimpleNamespace(runtime_config=lambda: runtime_config)

    assert vllm_processor_module._runtime_config_context_length(mdc) == expected


# Regression: MistralTokenizer (--tokenizer-mode mistral) has no chat_template
# attribute; a direct read used to crash vLLM preprocessing.


def _make_mistral_tokenizer():
    # Bare instance: these tests only touch attribute access, not tokenization.
    from vllm.tokenizers.mistral import MistralTokenizer

    return MistralTokenizer.__new__(MistralTokenizer)


def test_mistral_tokenizer_has_no_chat_template_attribute():
    """Direct read raises; getattr is safe; the attribute is assignable."""
    tok = _make_mistral_tokenizer()

    with pytest.raises(AttributeError):
        _ = tok.chat_template

    assert getattr(tok, "chat_template", None) is None
    tok.chat_template = "x"
    assert tok.chat_template == "x"


def test_ensure_chat_template_mistral_no_crash(vllm_processor_module, tmp_path):
    """_ensure_chat_template leaves a MistralTokenizer untouched (no attribute)."""
    tok = _make_mistral_tokenizer()

    vllm_processor_module._ensure_chat_template(tok, str(tmp_path), None)

    assert not hasattr(tok, "chat_template")


def test_ensure_chat_template_mistral_ignores_on_disk_template(
    vllm_processor_module, tmp_path
):
    """A chat_template.jinja beside a Mistral model is not attached to it."""
    (tmp_path / "chat_template.jinja").write_text("{{ messages }}")
    tok = _make_mistral_tokenizer()

    vllm_processor_module._ensure_chat_template(tok, str(tmp_path), None)

    assert not hasattr(tok, "chat_template")


def test_ensure_chat_template_preserves_existing_hf_template(
    vllm_processor_module, tokenizer, tmp_path
):
    """An HF tokenizer's existing chat_template is left untouched."""
    existing = tokenizer.chat_template
    assert existing is not None

    vllm_processor_module._ensure_chat_template(tokenizer, str(tmp_path), None)

    assert tokenizer.chat_template == existing


class TestThinkingControlParity:  # FRONTEND.10
    # Keep vLLM's thinking kwargs aligned with the shared backend matrix.
    @pytest.mark.parametrize("case", THINKING_PARITY_CASES, ids=lambda case: case.name)
    def test_shared_thinking_policy(self, tokenizer, case):
        _, _, kwargs, _, _ = _prepare_request(
            {
                "model": MODEL,
                "messages": [{"role": "user", "content": "Hello"}],
                **case.request,
            },
            tokenizer=tokenizer,
            tool_parser_class=None,
        )
        assert kwargs == case.expected


class _AccountingReasoningParser:
    """Emits reasoning until a chunk contains "</think>", then visible content."""

    engine_based_streaming = False

    def __init__(self, tokenizer, *, chat_template_kwargs=None, model_config=None):
        self.tokenizer = tokenizer
        self.chat_template_kwargs = chat_template_kwargs or {}
        self.model_config = model_config

    def is_reasoning_end(self, prompt_token_ids):
        return False

    def adjust_initial_state_from_prompt(self, prompt_token_ids):
        return None

    def extract_reasoning_streaming(
        self,
        previous_text,
        current_text,
        delta_text,
        previous_token_ids,
        current_token_ids,
        delta_token_ids,
    ):
        if "</think>" in delta_text:
            return prepost_module.DeltaMessage(content=delta_text.split("</think>")[-1])
        return prepost_module.DeltaMessage(reasoning=delta_text)

    def is_reasoning_end_streaming(self, current_token_ids, delta_token_ids):
        return False

    def extract_reasoning(self, text, request=None):
        if "</think>" in text:
            reasoning, _, content = text.partition("</think>")
            return reasoning, content
        return text, ""

    def count_reasoning_tokens(self, token_ids):
        """Everything up to and including the end marker counts as reasoning.

        The production code delegates to this, so the fake has to provide it --
        a fake that omits it inherits ReasoningParser's base, which returns 0.
        """
        end = self.tokenizer.encode("</think>", add_special_tokens=False)
        end_id = end[-1] if end else None
        count = 0
        for tid in token_ids:
            count += 1
            if tid == end_id:
                break
        return count


class _PassthroughToolParser:
    """Finds no tool calls; returns the text as content.

    The buffered non-streaming path only needs `tool_parser is not None` to engage,
    so this keeps the reasoning-accounting test focused on reasoning.
    """

    def __init__(self, tokenizer, *args, **kwargs):
        self.tokenizer = tokenizer

    def extract_tool_calls(self, text, request=None):
        return SimpleNamespace(tools_called=False, tool_calls=[], content=text)


class TestReasoningTokenAccounting:
    """Reasoning-token usage on the Python chat-processor path (NVBug 6678449b).

    dynamo #12181 added this only to the Rust OpenAIPreprocessor, which
    `--dyn-chat-processor vllm` bypasses, so `reasoning_tokens` was absent from usage
    entirely (the worker's _build_completion_usage emits no completion_tokens_details).

    The count is accumulated where the reasoning parser CLASSIFIES output, NOT where
    the response is projected. The two regression tests below both reported 0 when it
    was derived from the emitted choices.
    """

    @staticmethod
    def _post(tokenizer, *, include_reasoning=True, stream_response=True, tools=False):
        request = SimpleNamespace(
            include_reasoning=include_reasoning,
            tool_choice="auto" if tools else "none",
            model_fields=frozenset(),
            response_format=None,
        )
        return StreamingPostProcessor(
            tokenizer=tokenizer,
            request_for_sampling=request,
            sampling_params=SamplingParams(),
            prompt_token_ids=[],
            tool_parser=_PassthroughToolParser(tokenizer) if tools else None,
            reasoning_parser_class=_AccountingReasoningParser,
            chat_template_kwargs={},
            stream_response=stream_response,
        )

    @staticmethod
    def _out(text, token_ids, finish_reason=None, index=0):
        return SimpleNamespace(
            index=index,
            text=text,
            token_ids=token_ids,
            finish_reason=finish_reason,
            logprobs=None,
        )

    # -- streaming classification ------------------------------------------

    def test_streaming_counts_reasoning_only_not_the_answer(self, tokenizer):
        """Real parser, real ids: the visible answer must not be counted."""
        from vllm.reasoning import ReasoningParserManager

        reasoning = tokenizer.encode("<think>abc</think>", add_special_tokens=False)
        answer = tokenizer.encode("the answer", add_special_tokens=False)
        native = ReasoningParserManager.get_reasoning_parser("qwen3")(
            tokenizer
        ).count_reasoning_tokens(reasoning + answer)

        post = self._qwen3_post(tokenizer)
        for tid in reasoning + answer:
            post.process_output(self._out(tokenizer.decode([tid]), [tid]))
        assert post.reasoning_token_total == native
        assert 0 < native < len(reasoning + answer)

    # -- P1 #1: account before the include_reasoning projection ------------

    def test_hidden_reasoning_is_counted_when_include_reasoning_false(self, tokenizer):
        """include_reasoning=false suppresses the reasoning DELTA, not the tokens.

        Observing emitted choices saw no reasoning_content here and reported 0 for a
        response that really did spend tokens reasoning.
        """
        post = self._post(tokenizer, include_reasoning=False)
        choice = post.process_output(self._out("hidden", [1, 2, 3]))

        # The projection still hides it -- that part is intended...
        assert choice is None or "reasoning_content" not in (choice.get("delta") or {})
        # ...but the tokens are accounted anyway.
        assert post.reasoning_token_total == 3

    # -- P1 #2: survive non-streaming tool buffering ------------------------

    def test_non_streaming_tool_buffering_preserves_count(self, tokenizer):
        """The non-streaming tool path emits nothing per chunk and releases on the
        terminal delta, where chunk_tokens is 0. Per-chunk observation of emitted
        choices therefore saw only zeros and reported 0.
        """
        post = self._post(tokenizer, stream_response=False, tools=True)
        for chunk in ("think a", "think b", "think c"):
            assert post.process_output(self._out(chunk, [1, 2])) is None
        post.process_output(self._out("</think>answer", [3], finish_reason="stop"))

        assert post.reasoning_token_total > 0

    def test_non_streaming_buffering_counts_even_when_suppressed(self, tokenizer):
        """Both projections at once: buffered AND include_reasoning=false."""
        post = self._post(
            tokenizer, stream_response=False, tools=True, include_reasoning=False
        )
        post.process_output(self._out("thinking hard", [1, 2]))
        post.process_output(self._out("</think>answer", [3], finish_reason="stop"))
        assert post.reasoning_token_total > 0

    def test_no_reasoning_parser_counts_nothing(self, tokenizer):
        """Without a reasoning parser there is nothing to delegate to -> 0.

        Note the counterpart is NOT true: with a parser, plain content is not
        automatically zero. Qwen3's parser counts an unopened span as reasoning
        (the model is trained to reason first), so delegating means inheriting
        that contract -- which is the point, since it is what vLLM itself
        reports.
        """
        request = SimpleNamespace(
            include_reasoning=True,
            tool_choice="none",
            model_fields=frozenset(),
            response_format=None,
        )
        post = StreamingPostProcessor(
            tokenizer=tokenizer,
            request_for_sampling=request,
            sampling_params=SamplingParams(),
            prompt_token_ids=[],
            tool_parser=None,
            reasoning_parser_class=None,
            chat_template_kwargs={},
            stream_response=True,
        )
        for tid in tokenizer.encode("just an answer", add_special_tokens=False):
            post.process_output(self._out(tokenizer.decode([tid]), [tid]))
        assert post.reasoning_token_total == 0

    # -- the parser's OWN counter, not a re-derivation -----------------------

    @staticmethod
    def _qwen3_post(tokenizer):
        from vllm.reasoning import ReasoningParserManager

        request = SimpleNamespace(
            include_reasoning=True,
            tool_choice="none",
            model_fields=frozenset(),
            response_format=None,
        )
        return StreamingPostProcessor(
            tokenizer=tokenizer,
            request_for_sampling=request,
            sampling_params=SamplingParams(),
            prompt_token_ids=[],
            tool_parser=None,
            reasoning_parser_class=ReasoningParserManager.get_reasoning_parser("qwen3"),
            chat_template_kwargs={},
            stream_response=True,
        )

    def test_count_matches_the_parser_for_split_marker_tokens(self, tokenizer):
        """`<think>`, `abc`, `<`, `x` -- the parser counts 3.

        A per-chunk classifier that adds len(delta_token_ids) whenever the chunk
        carried reasoning reported 2 here. Delegating to the parser's own
        count_reasoning_tokens is what makes this exact.
        """
        from vllm.reasoning import ReasoningParserManager

        ids = [
            i
            for piece in ("<think>", "abc", "<", "x")
            for i in tokenizer.encode(piece, add_special_tokens=False)
        ]
        native = ReasoningParserManager.get_reasoning_parser("qwen3")(
            tokenizer
        ).count_reasoning_tokens(ids)
        assert native == 3, f"fixture drift: parser now counts {native}"

        post = self._qwen3_post(tokenizer)
        for tid in ids:
            post.process_output(self._out(tokenizer.decode([tid]), [tid]))
        assert post.reasoning_token_total == native == 3

    def test_count_survives_non_injective_detokenisation(self, tokenizer):
        """Generated id 77150 decodes to '１０', which RE-ENCODES to two tokens.

        Counting by re-encoding the decoded reasoning text therefore reported 2
        for a single generated token. The ledger keeps the original ids, so the
        parser sees exactly what was generated.
        """
        think = tokenizer.encode("<think>", add_special_tokens=False)
        ids = think + [77150]
        assert (
            len(tokenizer.encode(tokenizer.decode([77150]), add_special_tokens=False))
            == 2
        ), "fixture drift: 77150 no longer re-encodes to 2 tokens"

        from vllm.reasoning import ReasoningParserManager

        native = ReasoningParserManager.get_reasoning_parser("qwen3")(
            tokenizer
        ).count_reasoning_tokens(ids)
        post = self._qwen3_post(tokenizer)
        for tid in ids:
            post.process_output(self._out(tokenizer.decode([tid]), [tid]))
        assert post.reasoning_token_total == native == 1


def test_sampling_logprobs_count_accepts_chat_bool(vllm_processor_module):
    count = vllm_processor_module._sampling_logprobs_count
    assert count(True, 1) == 1
    assert count(True, None) == 0
    assert count(True, 0) == 0
    assert count(True, -1) is None
    assert count(None, None) is None
    assert count(False, 0) is None
    assert count(None, 0) is None
    assert count(False, True) is None


@pytest.mark.parametrize(
    "request_options,expected",
    [
        ({"logprobs": True}, 0),
        ({"logprobs": True, "top_logprobs": 1}, 1),
        ({"logprobs": True, "logprob_token_ids": [5, 6]}, 3),
        ({"logprobs": True, "top_logprobs": 1, "logprob_token_ids": [5, 6]}, 3),
        ({"logprob_token_ids": [5, 6]}, None),
    ],
)
def test_choice_top_logprobs_lists_every_explicit_token(
    vllm_processor_module, request_options, expected
):
    """Explicit ids list the sampled token and every named id, as vLLM does."""
    assert vllm_processor_module._choice_top_logprobs(request_options) == expected


def test_chat_choice_logprobs_from_worker_chunk(vllm_processor_module, tokenizer):
    built = vllm_processor_module._chat_choice_logprobs(
        [
            {
                "token_id": 10,
                "logprob": -0.5,
                "top": [
                    {
                        "rank": 2,
                        "token_id": 11,
                        "token": "Yo",
                        "logprob": -1.5,
                        "bytes": [89, 111],
                    },
                    {
                        "rank": 1,
                        "token_id": 10,
                        "token": "Hi",
                        "logprob": -0.5,
                        "bytes": [72, 105],
                    },
                ],
            }
        ],
        1,
        tokenizer=tokenizer,
    )
    assert built is not None
    entry = built["content"][0]
    assert entry["token"] == "Hi"
    assert entry["logprob"] == -0.5
    assert "token_id" not in entry
    assert entry["top_logprobs"] == [
        {"token": "Hi", "logprob": -0.5, "bytes": [72, 105]}
    ]


@pytest.mark.parametrize("token_text", [None, ""])
def test_chat_choice_logprobs_decode_null_but_preserve_empty_text(
    vllm_processor_module, tokenizer, token_text
):
    selected_id, alternative_id = tokenizer.encode(
        "Hello world", add_special_tokens=False
    )
    rows = [
        {"token_id": selected_id, "rank": 1, "token": token_text, "logprob": -0.25},
        {"token_id": alternative_id, "rank": 2, "token": token_text, "logprob": -0.5},
    ]
    built = vllm_processor_module._chat_choice_logprobs(
        [{"token_id": selected_id, "logprob": -0.25, "top": rows}],
        2,
        tokenizer=tokenizer,
    )
    assert built is not None
    expected = [
        {
            "token": text,
            "logprob": logprob,
            "bytes": list(text.encode()) if text else None,
        }
        for text, logprob in zip(
            ["Hello", " world"] if token_text is None else ["", ""],
            [-0.25, -0.5],
        )
    ]
    assert built["content"] == [{**expected[0], "top_logprobs": expected}]


def test_chat_choice_logprobs_zero_top_count_omits_alternatives(
    vllm_processor_module, tokenizer
):
    built = vllm_processor_module._chat_choice_logprobs(
        [
            {
                "token_id": 10,
                "logprob": -0.5,
                "top": [
                    {
                        "rank": 1,
                        "token_id": 10,
                        "token": "Hi",
                        "logprob": -0.5,
                        "bytes": [72, 105],
                    }
                ],
            }
        ],
        0,
        tokenizer=tokenizer,
    )
    assert built is not None
    entry = built["content"][0]
    assert entry["token"] == "Hi"
    assert entry["logprob"] == -0.5
    assert entry["top_logprobs"] == []


def test_append_worker_logprobs_drops_misaligned_chunk(vllm_processor_module):
    pending: list = []
    vllm_processor_module._append_worker_logprobs(pending, [1, 2], [-0.1], None)
    assert pending == []


def test_chat_choice_logprobs_skips_non_dict_top_entry(
    vllm_processor_module, tokenizer
):
    built = vllm_processor_module._chat_choice_logprobs(
        [
            {
                "token_id": 10,
                "logprob": -0.5,
                "top": [
                    None,
                    {
                        "rank": 1,
                        "token_id": 10,
                        "token": "Hi",
                        "logprob": -0.5,
                        "bytes": [72, 105],
                    },
                ],
            }
        ],
        1,
        tokenizer=tokenizer,
    )
    assert built is not None
    assert built["content"][0]["top_logprobs"] == [
        {"token": "Hi", "logprob": -0.5, "bytes": [72, 105]}
    ]


def test_chat_choice_logprobs_formats_token_ids(vllm_processor_module, tokenizer):
    built = vllm_processor_module._chat_choice_logprobs(
        [
            {
                "token_id": 10,
                "logprob": -0.5,
                "top": [
                    {
                        "rank": 2,
                        "token_id": 11,
                        "token": "Yo",
                        "logprob": -1.5,
                        "bytes": [89, 111],
                    },
                    {
                        "rank": 1,
                        "token_id": 10,
                        "token": "Hi",
                        "logprob": -0.5,
                        "bytes": [72, 105],
                    },
                ],
            }
        ],
        2,
        tokenizer=tokenizer,
        return_tokens_as_token_ids=True,
    )
    assert built is not None
    entry = built["content"][0]
    assert entry["token"] == "token_id:10"
    assert entry["bytes"] == list(b"token_id:10")
    assert "token_id" not in entry
    assert entry["top_logprobs"] == [
        {
            "token": "token_id:10",
            "logprob": -0.5,
            "bytes": list(b"token_id:10"),
        },
        {
            "token": "token_id:11",
            "logprob": -1.5,
            "bytes": list(b"token_id:11"),
        },
    ]


def _logprob_output(token_ids, finish_reason=None):
    return SimpleNamespace(token_ids=list(token_ids), finish_reason=finish_reason)


def _top_entry(token_id, logprob, token="t", raw_bytes=None):
    entry = {"token_id": token_id, "token": token, "logprob": logprob}
    if raw_bytes is not None:
        entry["bytes"] = raw_bytes
    return [entry]


def test_choice_logprobs_decode_selected_tokens_without_top_rows(
    vllm_processor_module, tokenizer
):
    token_ids = tokenizer.encode("Hello world", add_special_tokens=False)
    assert len(token_ids) == 2
    pending: list = []
    emitted: list = []
    post = SimpleNamespace(tokenizer=tokenizer, _suppress_reasoning_output=False)
    vllm_processor_module._append_worker_logprobs(
        pending, token_ids, [-0.25, -0.5], None
    )
    choice: dict = {"index": 0}
    vllm_processor_module._apply_choice_logprobs(
        choice, post, _logprob_output(token_ids), pending, emitted, 0
    )
    assert choice["logprobs"]["content"] == [
        {
            "token": "Hello",
            "logprob": -0.25,
            "bytes": list(b"Hello"),
            "top_logprobs": [],
        },
        {
            "token": " world",
            "logprob": -0.5,
            "bytes": list(b" world"),
            "top_logprobs": [],
        },
    ]


def test_choice_logprobs_cover_one_multi_token_delta(vllm_processor_module, tokenizer):
    pending: list = []
    emitted: list = []
    append = vllm_processor_module._append_worker_logprobs
    apply = vllm_processor_module._apply_choice_logprobs
    post = SimpleNamespace(
        tokenizer=tokenizer, _fast_plain_text=True, _suppress_reasoning_output=False
    )
    for token_id, logprob in ((1, -0.1), (2, -0.2), (3, -0.3)):
        append(
            pending,
            [token_id],
            [logprob],
            [_top_entry(token_id, logprob, raw_bytes=[116])],
        )
    choice: dict = {"index": 0}
    apply(choice, post, _logprob_output([1, 2, 3]), pending, emitted, 0)
    assert [entry["logprob"] for entry in choice["logprobs"]["content"]] == [
        -0.1,
        -0.2,
        -0.3,
    ]
    assert pending == []
    assert emitted == []


def test_choice_logprobs_wait_for_buffered_tool_parse(vllm_processor_module, tokenizer):
    """Non-streaming tool parsing emits one choice for every held chunk."""
    pending: list = []
    emitted: list = []
    append = vllm_processor_module._append_worker_logprobs
    apply = vllm_processor_module._apply_choice_logprobs
    post = SimpleNamespace(
        tokenizer=tokenizer, _fast_plain_text=False, _suppress_reasoning_output=False
    )
    for token_id, logprob in ((1, -0.1), (2, -0.2)):
        append(
            pending,
            [token_id],
            [logprob],
            [_top_entry(token_id, logprob, raw_bytes=[116])],
        )
        apply(None, post, _logprob_output([token_id]), pending, emitted, 1)
    assert [record["token_id"] for record in pending] == [1, 2]
    assert emitted == [1, 2]
    append(pending, [3], [-0.3], [_top_entry(3, -0.3, raw_bytes=[116])])
    choice: dict = {"index": 0, "logprobs": None}
    apply(choice, post, _logprob_output([3], "stop"), pending, emitted, 1)
    assert [entry["logprob"] for entry in choice["logprobs"]["content"]] == [
        -0.1,
        -0.2,
        -0.3,
    ]
    assert pending == []


def test_choice_logprobs_use_token_id_text(vllm_processor_module, tokenizer):
    pending: list = []
    emitted: list = []
    post = SimpleNamespace(
        tokenizer=tokenizer, _fast_plain_text=True, _suppress_reasoning_output=False
    )
    vllm_processor_module._append_worker_logprobs(
        pending,
        [10],
        [-0.5],
        [_top_entry(10, -0.5, token="Hi", raw_bytes=[72, 105])],
    )
    choice: dict = {"index": 0}
    vllm_processor_module._apply_choice_logprobs(
        choice,
        post,
        _logprob_output([10]),
        pending,
        emitted,
        1,
        return_tokens_as_token_ids=True,
    )
    entry = choice["logprobs"]["content"][0]
    assert entry["token"] == "token_id:10"
    assert entry["bytes"] == list(b"token_id:10")
    assert entry["top_logprobs"] == [
        {
            "token": "token_id:10",
            "logprob": -0.5,
            "bytes": list(b"token_id:10"),
        }
    ]


def test_trimmed_stop_token_is_not_attached(vllm_processor_module, tokenizer):
    pending: list = []
    emitted: list = []
    append = vllm_processor_module._append_worker_logprobs
    post = SimpleNamespace(
        tokenizer=tokenizer, _fast_plain_text=True, _suppress_reasoning_output=False
    )
    append(pending, [42], [-0.4], [_top_entry(42, -0.4, token="A", raw_bytes=[65])])
    append(pending, [99], [-1.0], [_top_entry(99, -1.0, token="<stop>")])
    choice: dict = {"index": 0, "logprobs": object()}
    vllm_processor_module._apply_choice_logprobs(
        choice,
        post,
        _logprob_output([42], "stop"),
        pending,
        emitted,
        0,
    )
    assert [entry["logprob"] for entry in choice["logprobs"]["content"]] == [-0.4]
    assert pending == []
    assert emitted == []


def test_misaligned_logprobs_do_not_poison_the_next_choice(
    vllm_processor_module, tokenizer
):
    pending: list = []
    emitted: list = []
    append = vllm_processor_module._append_worker_logprobs
    apply = vllm_processor_module._apply_choice_logprobs
    post = SimpleNamespace(
        tokenizer=tokenizer, _fast_plain_text=True, _suppress_reasoning_output=False
    )
    append(pending, [3], [-0.3], [_top_entry(3, -0.3, raw_bytes=[116])])
    missed: dict = {"index": 0, "logprobs": object()}
    apply(missed, post, _logprob_output([4]), pending, emitted, 0)
    assert missed["logprobs"] is None
    assert pending == []
    assert emitted == []
    append(pending, [5], [-0.5], [_top_entry(5, -0.5, token="n", raw_bytes=[110])])
    nxt: dict = {"index": 0}
    apply(nxt, post, _logprob_output([5]), pending, emitted, 0)
    assert [entry["logprob"] for entry in nxt["logprobs"]["content"]] == [-0.5]
    assert nxt["logprobs"]["content"][0]["token"] == "n"


def test_empty_terminal_choice_clears_raw_logprobs(vllm_processor_module):
    post = SimpleNamespace(_fast_plain_text=True, _suppress_reasoning_output=False)
    choice = {"index": 0, "logprobs": object()}
    vllm_processor_module._apply_choice_logprobs(
        choice, post, _logprob_output([], "stop"), [], [], 0
    )
    assert choice["logprobs"] is None


def test_hidden_reasoning_logprobs_stay_suppressed(vllm_processor_module):
    pending = [{"token_id": 7, "logprob": -0.4, "top": []}]
    emitted = [7]
    post = SimpleNamespace(
        _fast_plain_text=False,
        _suppress_reasoning_output=True,
        previous_token_ids=[7, 8],
    )
    choice = {"index": 0, "logprobs": object()}
    vllm_processor_module._apply_choice_logprobs(
        choice, post, _logprob_output([8], "stop"), pending, emitted, 0
    )
    assert choice["logprobs"] is None
    assert pending == []
    assert emitted == []


def test_unrequested_logprobs_stay_null(vllm_processor_module):
    pending = [{"token_id": 7, "logprob": -0.4, "top": []}]
    emitted = [7]
    post = SimpleNamespace(_fast_plain_text=True, _suppress_reasoning_output=False)
    choice = {"index": 0, "logprobs": object()}
    vllm_processor_module._apply_choice_logprobs(
        choice, post, _logprob_output([8]), pending, emitted, None
    )
    assert choice["logprobs"] is None
    assert pending == []
    assert emitted == []


class _ReasoningRecordingToolParser(_FakeStructuralTagParser):
    def __init__(self, tokenizer=None, tools=None):
        super().__init__()
        self.reasoning = []

    def adjust_request(self, request):
        return request

    def get_structural_tag(self, request, *, reasoning=False):
        self.reasoning.append(reasoning)
        return super().get_structural_tag(request)


def _prompt_reasoning_parser(start: str | None = "<think>"):
    class PromptReasoningParser:
        reasoning_start_str = start
        reasoning_end_str = None

        def __init__(self, tokenizer, chat_template_kwargs=None, model_config=None):
            self.tokenizer = tokenizer

        def adjust_request(self, request):
            return request

        def is_reasoning_end(self, prompt_token_ids):
            if start is None:
                return True
            prompt = self.tokenizer.decode(prompt_token_ids, skip_special_tokens=False)
            return prompt.rfind(start) <= prompt.rfind("</think>")

    return PromptReasoningParser


class TestToolCallGrammarReasoningStart:
    """The tool-call grammar must match where generation starts.

    Templates that end the generation prompt inside an open reasoning block
    (e.g. DeepSeek V4.1 with thinking on) start generation in reasoning. Unless
    the worker engine holds the grammar back until reasoning ends, a tag built
    for the post-reasoning output forbids the end-of-reasoning marker from the
    first token, so thinking-mode tool calls can never complete.
    """

    @staticmethod
    def _prompt(tokenizer, text):
        return tokenizer.encode(text, add_special_tokens=False)

    async def _reasoning_requested(
        self,
        tokenizer,
        *,
        prompt_text,
        reasoning_parser_class,
        structural_tag_excludes_reasoning=False,
        chat_template_kwargs=None,
    ):
        """Capture whether tool guidance starts inside the rendered reasoning block."""
        parsers = []

        def make_parser(tokenizer, tools):
            parser = _ReasoningRecordingToolParser(tokenizer, tools)
            parsers.append(parser)
            return parser

        request = {**TOOL_REQUEST, "tool_choice": "auto"}
        if chat_template_kwargs is not None:
            request["chat_template_kwargs"] = chat_template_kwargs
        result = await prepost_module.preprocess_chat_request(
            request,
            structural_tag_backend="auto",
            tokenizer=tokenizer,
            renderer=SimpleNamespace(
                render_messages_async=AsyncMock(
                    return_value=(
                        None,
                        {"prompt_token_ids": self._prompt(tokenizer, prompt_text)},
                    )
                )
            ),
            tool_parser_class=make_parser,
            reasoning_parser_class=reasoning_parser_class,
            enable_auto_tool_choice=True,
            structural_tag_mode="on",
            structural_tag_scope="always",
            structural_tag_excludes_reasoning=structural_tag_excludes_reasoning,
        )
        assert "structural_tag" in result.guided_decoding
        return [r for parser in parsers for r in parser.reasoning]

    @pytest.mark.parametrize(
        ("prompt_text", "parser_start", "excludes_reasoning", "expected"),
        [
            # The template opened reasoning: the tag starts inside it.
            ("<|im_start|>assistant\n<think>", "<think>", False, True),
            ("<|im_start|>assistant\n<think>\n", "<think>", False, True),
            # The worker engine already holds the grammar until reasoning ends.
            ("<|im_start|>assistant\n<think>", "<think>", True, False),
            # Thinking off: the template already closed reasoning.
            ("<|im_start|>assistant\n<think>\n\n</think>\n\n", "<think>", False, False),
            # No reasoning marker: the model emits its own opener.
            ("<|im_start|>assistant\n", "<think>", False, False),
            # A parser without an opening marker never starts in reasoning.
            ("<|im_start|>assistant\n<think>", None, False, False),
        ],
        ids=[
            "prompt-opened",
            "prompt-opened-trailing-newline",
            "engine-gated",
            "prompt-closed",
            "marker-free-prompt",
            "parser-without-start",
        ],
    )
    @pytest.mark.asyncio
    async def test_reasoning_start(
        self,
        tokenizer,
        prompt_text,
        parser_start,
        excludes_reasoning,
        expected,
    ):
        reasoning = await self._reasoning_requested(
            tokenizer,
            prompt_text=prompt_text,
            reasoning_parser_class=_prompt_reasoning_parser(parser_start),
            structural_tag_excludes_reasoning=excludes_reasoning,
        )
        assert reasoning == [expected]

    @pytest.mark.parametrize(
        ("prompt_text", "parser_name", "expected"),
        [
            (_GLM_OPEN_PROMPT, "glm45", True),
            (_GLM_CLOSED_PROMPT, "glm47", False),
            (_GLM_OPEN_PROMPT, "qwen3", False),
        ],
        ids=["glm-open", "glm-closed", "non-glm-open"],
    )
    @pytest.mark.asyncio
    async def test_glm_prompt_state_overrides_false_thinking_flag(
        self, tokenizer, prompt_text, parser_name, expected
    ):
        """Only GLM prompt markers override a false flag when tool guidance starts."""
        from vllm.reasoning import ReasoningParserManager

        reasoning = await self._reasoning_requested(
            tokenizer,
            prompt_text=prompt_text,
            reasoning_parser_class=ReasoningParserManager.get_reasoning_parser(
                parser_name
            ),
            chat_template_kwargs={"enable_thinking": False},
        )
        assert reasoning == [expected]

    @pytest.mark.asyncio
    async def test_no_reasoning_parser_keeps_post_reasoning_tag(self, tokenizer):
        reasoning = await self._reasoning_requested(
            tokenizer,
            prompt_text="<|im_start|>assistant\n<think>",
            reasoning_parser_class=None,
        )
        assert reasoning == [False]

    @pytest.mark.asyncio
    async def test_registry_path_receives_reasoning(self, tokenizer, monkeypatch):
        seen = {}

        class RegistryParser(_ReasoningRecordingToolParser):
            structural_tag_model = "deepseek_v4_1"

        def fake_get_model_structural_tag(*, model, tools, tool_choice, reasoning):
            seen["reasoning"] = reasoning
            return _FakeStructuralTag({"format": {"type": "tag"}})

        monkeypatch.setattr(
            prepost_module, "get_model_structural_tag", fake_get_model_structural_tag
        )
        result = await prepost_module.preprocess_chat_request(
            {**TOOL_REQUEST, "tool_choice": "auto"},
            structural_tag_backend="auto",
            tokenizer=tokenizer,
            renderer=SimpleNamespace(
                render_messages_async=AsyncMock(
                    return_value=(
                        None,
                        {
                            "prompt_token_ids": self._prompt(
                                tokenizer, "<|im_start|>assistant\n<think>"
                            )
                        },
                    )
                )
            ),
            tool_parser_class=RegistryParser,
            reasoning_parser_class=_prompt_reasoning_parser("<think>"),
            enable_auto_tool_choice=True,
            structural_tag_mode="on",
            structural_tag_scope="always",
        )
        assert seen == {"reasoning": True}
        assert result.guided_decoding == {"structural_tag": {"format": {"type": "tag"}}}


@pytest.mark.core
@pytest.mark.parametrize(
    "native,choice,exclude",
    [
        (False, "auto", True),
        (True, "auto", True),
        (True, "none", True),
        (True, "none", False),
    ],
    ids=["legacy", "native", "excluded", "retained"],
)
def test_prepare_request_preserves_responses_native_tools(native, choice, exclude):
    template = (
        "{% set deferred_render_mode = deferred_render_mode | default('tool_name_only') %}"
        if native
        else ""
    ) + "TOOL_USE {{ tools | tojson }}"
    default = "DEFAULT {{ tools | tojson }}"
    tokenizer = SimpleNamespace(
        chat_template=template,
        get_chat_template=lambda chat_template=None, tools=None: chat_template
        or (template if tools else default),
    )
    function = {"name": "read", "parameters": {"type": "object"}}
    flat = [{"type": "function", "function": function}]
    catalog = [
        {
            "type": "namespace",
            "name": "fs",
            "description": "Files",
            "defer_loading": True,
            "tools": [function],
        }
    ]
    request = {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Read a file"}],
        "tool_choice": choice,
        "tools": flat,
    }
    request["responses_native_tools"] = {
        "tools": [{"type": "function", "function": {**function, "name": "fs.read"}}],
        "template_tools": catalog,
        "messages": request["messages"],
        "tool_choice": choice,
    }
    sampling, _, _, _, params = _prepare_request(
        request,
        tokenizer=tokenizer,
        tool_parser_class=None,
        exclude_tools_when_tool_choice_none=exclude,
    )
    excluded = choice == "none" and exclude
    assert sampling.tools[0].function.name == (
        "fs.read" if native and not excluded else "read"
    )
    rendered_tools = params.chat_template_kwargs["tools"]
    if excluded:
        assert rendered_tools is None
    else:
        assert rendered_tools == (
            catalog if native else [tool.model_dump() for tool in sampling.tools]
        )
    selected_template = params.chat_template or tokenizer.get_chat_template(
        tools=rendered_tools
    )
    assert selected_template == (default if excluded else template)
    assert request["tools"][0]["function"]["name"] == "read"


def _prompt_reasoning_parser_with_end(
    start: str | None = "<think>", end: str | None = "</think>"
):
    class PromptReasoningParser(_prompt_reasoning_parser(start)):
        reasoning_end_str = end

    return PromptReasoningParser


_JSON_SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
}


class TestResponseFormatReasoningStart:
    """A JSON response_format applies to the answer, after the reasoning block.

    With the reasoning parser on the frontend only, the worker engine has no
    reasoner and applies a grammar from the first token. A prompt that opens
    reasoning then forces the model to write the JSON inside the reasoning
    block (content null). The frontend must start the JSON after the parser's
    end marker unless the engine already holds the grammar back.
    """

    @staticmethod
    async def _guided(
        tokenizer,
        *,
        prompt_text,
        reasoning_parser_class,
        structural_tag_excludes_reasoning=False,
        response_format=None,
        extra=None,
        extra_kwargs=None,
        structural_tag_backend="auto",
        backend_defers_grammar=None,
    ):
        """Preprocess a JSON request whose rendered prompt is ``prompt_text``.

        Returns the guided decoding that the frontend sends to the engine.
        """
        request = {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Weather city as JSON"}],
            "response_format": response_format or {"type": "json_object"},
            **(extra or {}),
        }
        result = await prepost_module.preprocess_chat_request(
            request,
            structural_tag_backend=structural_tag_backend,
            tokenizer=tokenizer,
            renderer=SimpleNamespace(
                render_messages_async=AsyncMock(
                    return_value=(
                        None,
                        {
                            "prompt_token_ids": tokenizer.encode(
                                prompt_text, add_special_tokens=False
                            )
                        },
                    )
                )
            ),
            tool_parser_class=None,
            reasoning_parser_class=reasoning_parser_class,
            structural_tag_excludes_reasoning=structural_tag_excludes_reasoning,
            backend_defers_grammar=(
                structural_tag_excludes_reasoning
                if backend_defers_grammar is None
                else backend_defers_grammar
            ),
            **(extra_kwargs or {}),
        )
        return result.guided_decoding

    @staticmethod
    def _after_reasoning(schema, end):
        """Expected tag; ``end`` is a token id, or the text of a multi-token end."""
        if isinstance(end, int):
            reasoning = {
                "type": "tag",
                "begin": "",
                "content": {"type": "any_tokens", "exclude_tokens": [end]},
                "end": {"type": "token", "token": end},
            }
        else:
            reasoning = {
                "type": "tag",
                "begin": "",
                "content": {"type": "any_text"},
                "end": end,
            }
        return {
            "structural_tag": {
                "type": "structural_tag",
                "format": {
                    "type": "sequence",
                    "elements": [
                        reasoning,
                        {"type": "json_schema", "json_schema": schema},
                    ],
                },
            }
        }

    @pytest.mark.parametrize(
        ("prompt_text", "parser", "excludes_reasoning", "wrapped"),
        [
            # The template opened reasoning and the engine has no reasoner.
            (
                "<|im_start|>assistant\n<think>",
                _prompt_reasoning_parser_with_end(),
                False,
                True,
            ),
            (
                "<|im_start|>assistant\n<think>\n",
                _prompt_reasoning_parser_with_end(),
                False,
                True,
            ),
            # The worker engine already holds the grammar until reasoning ends.
            (
                "<|im_start|>assistant\n<think>",
                _prompt_reasoning_parser_with_end(),
                True,
                False,
            ),
            # Thinking off: the template already closed reasoning.
            (
                "<|im_start|>assistant\n<think>\n\n</think>\n\n",
                _prompt_reasoning_parser_with_end(),
                False,
                False,
            ),
            # No reasoning marker in the prompt: the model emits its own opener.
            (
                "<|im_start|>assistant\n",
                _prompt_reasoning_parser_with_end(),
                False,
                False,
            ),
            # A parser without an end marker cannot bound the reasoning block.
            (
                "<|im_start|>assistant\n<think>",
                _prompt_reasoning_parser_with_end(end=None),
                False,
                False,
            ),
            ("<|im_start|>assistant\n<think>", None, False, False),
        ],
        ids=[
            "prompt-opened",
            "prompt-opened-trailing-newline",
            "engine-gated",
            "prompt-closed",
            "marker-free-prompt",
            "parser-without-end",
            "no-reasoning-parser",
        ],
    )
    @pytest.mark.asyncio
    async def test_json_object(
        self, tokenizer, prompt_text, parser, excludes_reasoning, wrapped
    ):
        """json_object starts after reasoning only when the prompt opened it."""
        guided = await self._guided(
            tokenizer,
            prompt_text=prompt_text,
            reasoning_parser_class=parser,
            structural_tag_excludes_reasoning=excludes_reasoning,
        )
        plain = {"json": {"type": "object"}}
        end = tokenizer.convert_tokens_to_ids("</think>")
        assert guided == (
            self._after_reasoning(plain["json"], end) if wrapped else plain
        )

    @pytest.mark.asyncio
    async def test_json_schema_keeps_the_schema(self, tokenizer):
        guided = await self._guided(
            tokenizer,
            prompt_text="<|im_start|>assistant\n<think>",
            reasoning_parser_class=_prompt_reasoning_parser_with_end(),
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "city", "schema": _JSON_SCHEMA},
            },
        )
        assert guided == self._after_reasoning(
            _JSON_SCHEMA, tokenizer.convert_tokens_to_ids("</think>")
        )

    @pytest.mark.asyncio
    async def test_multi_token_end_marker_is_matched_as_text(self, tokenizer):
        assert len(tokenizer.encode("<|end_of_thought|>", add_special_tokens=False)) > 1
        guided = await self._guided(
            tokenizer,
            prompt_text="<|im_start|>assistant\n<think>",
            reasoning_parser_class=_prompt_reasoning_parser_with_end(
                end="<|end_of_thought|>"
            ),
        )
        assert guided == self._after_reasoning(
            {"type": "object"}, end="<|end_of_thought|>"
        )

    @pytest.mark.asyncio
    async def test_other_reasoning_end_tokens_are_excluded(self, tokenizer):
        # The parser also ends reasoning at a tool-call opener; the block must
        # not contain it, or grammar and parser disagree on where JSON starts.
        end = tokenizer.convert_tokens_to_ids("</think>")
        tool_call = tokenizer.convert_tokens_to_ids("<tool_call>")

        class Parser(_prompt_reasoning_parser_with_end()):
            reasoning_end_token_ids = frozenset({end, tool_call})

        guided = await self._guided(
            tokenizer,
            prompt_text="<|im_start|>assistant\n<think>",
            reasoning_parser_class=Parser,
        )
        reasoning = guided["structural_tag"]["format"]["elements"][0]
        assert reasoning["content"]["exclude_tokens"] == sorted({end, tool_call})
        assert reasoning["end"] == {"type": "token", "token": end}

    @pytest.mark.asyncio
    async def test_nonprogressing_ref_cycle_is_rejected(self, tokenizer):
        # Wrapped, the schema is no longer in guided_decoding.json, where the
        # worker rejects it.
        with pytest.raises(HttpError) as exc_info:
            await self._guided(
                tokenizer,
                prompt_text="<|im_start|>assistant\n<think>",
                reasoning_parser_class=_prompt_reasoning_parser_with_end(),
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": "loop", "schema": {"$ref": "#"}},
                },
            )
        assert exc_info.value.code == 400

    @pytest.mark.asyncio
    async def test_schema_xgrammar_cannot_enforce_is_not_wrapped(self, tokenizer):
        # Unwrapped, vLLM falls back to a backend that enforces multipleOf.
        schema = {
            "type": "object",
            "properties": {"count": {"type": "integer", "multipleOf": 5}},
        }
        guided = await self._guided(
            tokenizer,
            prompt_text="<|im_start|>assistant\n<think>",
            reasoning_parser_class=_prompt_reasoning_parser_with_end(),
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "count", "schema": schema},
            },
        )
        assert guided == {"json": schema}

    @pytest.mark.asyncio
    async def test_missing_end_marker_warning_names_the_request(
        self, tokenizer, caplog
    ):
        with caplog.at_level("WARNING"):
            guided = await self._guided(
                tokenizer,
                prompt_text="<|im_start|>assistant\n<think>",
                reasoning_parser_class=_prompt_reasoning_parser_with_end(end=None),
                extra_kwargs={"request_id": "req-123"},
            )
        assert guided == {"json": {"type": "object"}}
        assert "request req-123: reasoning parser" in caplog.text

    @pytest.mark.asyncio
    async def test_thinking_disabled_by_request_is_not_wrapped(self, tokenizer):
        guided = await self._guided(
            tokenizer,
            prompt_text="<|im_start|>assistant\n<think>",
            reasoning_parser_class=_prompt_reasoning_parser_with_end(),
            extra={"chat_template_kwargs": {"enable_thinking": False}},
        )
        assert guided == {"json": {"type": "object"}}

    @pytest.mark.asyncio
    async def test_explicit_guided_json_is_not_wrapped(self, tokenizer):
        # Legacy guided_json takes precedence over response_format and
        # constrains the whole token stream.
        guided = await self._guided(
            tokenizer,
            prompt_text="<|im_start|>assistant\n<think>",
            reasoning_parser_class=_prompt_reasoning_parser_with_end(),
            extra={"guided_json": _JSON_SCHEMA},
        )
        assert guided == {"json": _JSON_SCHEMA}


class _PieceTokenizer:
    """Decode fixed token ids to the given texts, as vLLM's slow detokenizer does."""

    is_fast = True

    def __init__(self, tokenizer, pieces):
        self._tokenizer = tokenizer
        self._texts = dict(pieces)

    def __len__(self):
        return max(self._texts) + 1

    def convert_ids_to_tokens(self, token_ids, skip_special_tokens=False):
        return [self._texts.get(token_id, "") for token_id in token_ids]

    def convert_tokens_to_string(self, tokens):
        return "".join(tokens)

    def __getattr__(self, name):
        return getattr(self._tokenizer, name)


class TestBufferedToolPathReasoningSplit:
    """Unary requests with a tool parser split reasoning like streaming does.

    The reasoning block contains `</think>` spelled with ordinary tokens before
    the real end token. Only the end token ends reasoning.
    """

    @staticmethod
    def _ids(tokenizer):
        end_id = tokenizer.convert_tokens_to_ids("</think>")
        reasoning = [
            i
            for piece in ("Consider the literal </", "think", "> spelling.")
            for i in tokenizer.encode(piece, add_special_tokens=False)
        ] + tokenizer.encode(" Still reasoning.", add_special_tokens=False)
        answer = tokenizer.encode('{"city":"Paris"}', add_special_tokens=False)
        assert end_id not in reasoning
        assert "</think> spelling." in tokenizer.decode(reasoning)
        return reasoning + [end_id] + answer

    @pytest.mark.parametrize("chunk_size", [1, 64])
    @pytest.mark.parametrize("stream_response", [True, False])
    def test_only_the_end_token_ends_reasoning(
        self, tokenizer, stream_response, chunk_size
    ):
        request = SimpleNamespace(
            include_reasoning=True,
            tool_choice="auto",
            model_fields=frozenset(),
            response_format=None,
        )
        post = StreamingPostProcessor(
            tokenizer=tokenizer,
            request_for_sampling=request,
            sampling_params=SamplingParams(),
            prompt_token_ids=tokenizer.encode(
                "<|im_start|>assistant\n<think>", add_special_tokens=False
            ),
            tool_parser=Qwen3EngineToolParser(tokenizer),
            reasoning_parser_class=ReasoningParserManager.get_reasoning_parser("qwen3"),
            chat_template_kwargs={},
            stream_response=stream_response,
        )
        ids = self._ids(tokenizer)
        chunks = [ids[i : i + chunk_size] for i in range(0, len(ids), chunk_size)]
        content, reasoning = [], []
        for n, chunk in enumerate(chunks):
            choice = post.process_output(
                SimpleNamespace(
                    index=0,
                    text=tokenizer.decode(chunk),
                    token_ids=chunk,
                    finish_reason="stop" if n == len(chunks) - 1 else None,
                    logprobs=None,
                )
            )
            delta = (choice or {}).get("delta") or {}
            content.append(delta.get("content") or "")
            reasoning.append(delta.get("reasoning_content") or "")

        assert "".join(content) == '{"city":"Paris"}'
        assert "</think> spelling. Still reasoning." in "".join(reasoning)

    @pytest.mark.parametrize("single_token_chunks", [0, 5])
    def test_multi_token_chunk_with_one_token_parser(
        self, tokenizer, single_token_chunks
    ):
        """hunyuan_a13b's streaming split asserts one token per call.

        A multi-token chunk must not reach it, also after single-token chunks
        did; the whole output is then split with extract_reasoning(). The
        parser matches its own hardcoded token ids, so each id below is paired
        with the text it stands for.
        """
        pieces = [
            (14023, "<"),
            (771, "think"),
            (397, ">\n"),
            (1000, "Reasoning"),
            (1001, " here."),
            (198, "\n"),
            (524, "</"),
            (27963, "think"),
            (397, ">\n"),
            (27, "<"),
            (9399, "answer"),
            (397, ">\n"),
            (2000, '{"city":'),
            (2001, '"Paris"}'),
            (198, "\n"),
            (524, "</"),
            (9399, "answer"),
            (29, ">"),
        ]
        request = SimpleNamespace(
            include_reasoning=True,
            tool_choice="auto",
            model_fields=frozenset(),
            response_format=None,
        )
        post = StreamingPostProcessor(
            tokenizer=_PieceTokenizer(tokenizer, pieces),
            request_for_sampling=request,
            sampling_params=SamplingParams(),
            prompt_token_ids=tokenizer.encode(
                "<|im_start|>assistant\n", add_special_tokens=False
            ),
            tool_parser=Qwen3EngineToolParser(tokenizer),
            reasoning_parser_class=ReasoningParserManager.get_reasoning_parser(
                "hunyuan_a13b"
            ),
            chat_template_kwargs={},
            stream_response=False,
        )
        chunks = [[piece] for piece in pieces[:single_token_chunks]]
        chunks.append(pieces[single_token_chunks:])
        content, reasoning = [], []
        for n, chunk in enumerate(chunks):
            choice = post.process_output(
                SimpleNamespace(
                    index=0,
                    text="".join(text for _, text in chunk),
                    token_ids=[token_id for token_id, _ in chunk],
                    finish_reason="stop" if n == len(chunks) - 1 else None,
                    logprobs=None,
                )
            )
            delta = (choice or {}).get("delta") or {}
            content.append(delta.get("content") or "")
            reasoning.append(delta.get("reasoning_content") or "")

        assert "".join(content) == '{"city":"Paris"}'
        assert "".join(reasoning) == "Reasoning here."


class TestOneTokenReasoningParserStreaming:
    """A multi-token chunk reaches a one-token reasoning parser token by token.

    vLLM's hunyuan_a13b streaming split asserts one token per call. The parser
    matches its own hardcoded token ids, so the tokenizer below decodes each of
    those ids to the text it stands for.
    """

    PIECES = [
        (14023, "<"),
        (771, "think"),
        (397, ">\n"),
        (1000, "Reasoning"),
        (1001, " here."),
        (198, "\n"),
        (524, "</"),
        (27963, "think"),
        (397, ">\n"),
        (27, "<"),
        (9399, "answer"),
        (397, ">\n"),
        (2000, '{"city":'),
        (2001, '"Paris"}'),
        (198, "\n"),
        (524, "</"),
        (9399, "answer"),
        (29, ">"),
    ]

    def _post(self, tokenizer):
        return StreamingPostProcessor(
            tokenizer=_PieceTokenizer(tokenizer, self.PIECES),
            request_for_sampling=SimpleNamespace(
                include_reasoning=True,
                tool_choice="none",
                model_fields=frozenset(),
                response_format=None,
            ),
            sampling_params=SamplingParams(),
            prompt_token_ids=tokenizer.encode(
                "<|im_start|>assistant\n", add_special_tokens=False
            ),
            tool_parser=None,
            reasoning_parser_class=ReasoningParserManager.get_reasoning_parser(
                "hunyuan_a13b"
            ),
            chat_template_kwargs={},
            stream_response=True,
        )

    def _stream(self, tokenizer, chunk_size):
        post = self._post(tokenizer)
        pieces = self.PIECES
        chunks = [pieces[i : i + chunk_size] for i in range(0, len(pieces), chunk_size)]
        content, reasoning = [], []
        for n, chunk in enumerate(chunks):
            choice = post.process_output(
                SimpleNamespace(
                    index=0,
                    text="".join(text for _, text in chunk),
                    token_ids=[token_id for token_id, _ in chunk],
                    finish_reason="stop" if n == len(chunks) - 1 else None,
                    logprobs=None,
                )
            )
            delta = (choice or {}).get("delta") or {}
            content.append(delta.get("content") or "")
            reasoning.append(delta.get("reasoning_content") or "")
        return "".join(content), "".join(reasoning)

    @pytest.mark.parametrize("chunk_size", [4, 64])
    def test_multi_token_chunks_split_like_single_tokens(self, tokenizer, chunk_size):
        single = self._stream(tokenizer, 1)
        # Single-token chunks: the parser's own split. It leaves the closing
        # tag in content because reasoning is done before it.
        assert single == ('{"city":"Paris"}\n</answer>', "Reasoning here.")
        assert self._stream(tokenizer, chunk_size) == single

    @pytest.mark.parametrize("chunk_size", [2, 3, 8])
    def test_deepseek_r1_multi_token_chunks(self, tokenizer, chunk_size):
        """A real parser and tokenizer; the worker text comes from DecodeStream,
        which holds back a character until its last token arrives."""
        from tokenizers.decoders import DecodeStream

        ids = tokenizer.encode(
            "<think>Suy nghĩ 🤔 về câu hỏi.\nBước 2 ✅</think>Câu trả lời 😀",
            add_special_tokens=False,
        )
        stream = DecodeStream(skip_special_tokens=True)
        texts = [stream.step(tokenizer._tokenizer, i) or "" for i in ids]

        def run(size):
            post = StreamingPostProcessor(
                tokenizer=tokenizer,
                request_for_sampling=SimpleNamespace(
                    include_reasoning=True,
                    tool_choice="none",
                    model_fields=frozenset(),
                    response_format=None,
                ),
                sampling_params=SamplingParams(),
                prompt_token_ids=[],
                tool_parser=None,
                reasoning_parser_class=ReasoningParserManager.get_reasoning_parser(
                    "deepseek_r1"
                ),
                chat_template_kwargs={},
                stream_response=True,
            )
            content, reasoning = [], []
            for start in range(0, len(ids), size):
                choice = post.process_output(
                    SimpleNamespace(
                        index=0,
                        text="".join(texts[start : start + size]),
                        token_ids=ids[start : start + size],
                        finish_reason="stop" if start + size >= len(ids) else None,
                        logprobs=None,
                    )
                )
                delta = (choice or {}).get("delta") or {}
                content.append(delta.get("content") or "")
                reasoning.append(delta.get("reasoning_content") or "")
            return "".join(content), "".join(reasoning)

        assert run(1) == ("Câu trả lời 😀", "Suy nghĩ 🤔 về câu hỏi.\nBước 2 ✅")
        assert run(chunk_size) == run(1)

    @staticmethod
    def _run_output_processor(
        tokenizer,
        text,
        *,
        reasoning_parser,
        tool_parser=None,
        stop=None,
        stream_interval=1,
        step_tokens=1,
        stream_response=True,
        include_reasoning=True,
        prompt="<|im_start|>assistant\n",
    ):
        request = ChatCompletionRequest.model_validate(
            {
                **TOOL_REQUEST,
                "tool_choice": "auto" if tool_parser else "none",
                "include_reasoning": include_reasoning,
            }
        )
        prompt_token_ids = tokenizer.encode(prompt, add_special_tokens=False)
        sampling_params = SamplingParams(
            stop=stop,
            skip_special_tokens=False,
            output_kind=RequestOutputKind.DELTA,
        )
        # vLLM 0.33 and 0.34 call it log_stats; remove once every image ships 0.35.
        stats_kwarg = (
            "collect_stats"
            if "collect_stats" in inspect.signature(OutputProcessor.__init__).parameters
            else "log_stats"
        )
        output_processor = OutputProcessor(
            tokenizer, stream_interval=stream_interval, **{stats_kwarg: False}
        )
        output_processor.add_request(
            EngineCoreRequest(
                request_id="r",
                external_req_id="r",
                prompt_token_ids=prompt_token_ids,
                mm_features=None,
                sampling_params=sampling_params,
                pooling_params=None,
                arrival_time=0.0,
                lora_request=None,
                cache_salt=None,
                data_parallel_rank=None,
            ),
            None,
        )
        post = StreamingPostProcessor(
            tokenizer=tokenizer,
            request_for_sampling=request,
            sampling_params=sampling_params,
            prompt_token_ids=prompt_token_ids,
            tool_parser=(
                ToolParserManager.get_tool_parser(tool_parser)(tokenizer, request.tools)
                if tool_parser
                else None
            ),
            reasoning_parser_class=ReasoningParserManager.get_reasoning_parser(
                reasoning_parser
            ),
            chat_template_kwargs={},
            stream_response=stream_response,
        )
        ids = tokenizer.encode(text, add_special_tokens=False)
        ids.append(tokenizer.eos_token_id)
        content, reasoning, names, arguments = [], [], [], []
        finish_reason = None
        for start in range(0, len(ids), step_tokens):
            last = start + step_tokens >= len(ids)
            processed = output_processor.process_outputs(
                [
                    EngineCoreOutput(
                        request_id="r",
                        new_token_ids=ids[start : start + step_tokens],
                        finish_reason=FinishReason.STOP if last else None,
                    )
                ]
            )
            for request_output in processed.request_outputs:
                for output in request_output.outputs:
                    choice = post.process_output(output)
                    if choice is None:
                        continue
                    delta = choice["delta"]
                    content.append(delta.get("content") or "")
                    reasoning.append(delta.get("reasoning_content") or "")
                    for call in delta.get("tool_calls") or []:
                        function = call.get("function") or {}
                        names.append(function.get("name") or "")
                        arguments.append(function.get("arguments") or "")
                    finish_reason = choice["finish_reason"] or finish_reason
        return {
            "content": "".join(content),
            "reasoning": "".join(reasoning),
            "names": [name for name in names if name],
            "arguments": "".join(arguments),
            "finish_reason": finish_reason,
        }

    @pytest.mark.parametrize("stop", [None, ["\nObservation:"]])
    @pytest.mark.parametrize("stream_interval", [1, 2, 3, 5, 20])
    @pytest.mark.parametrize("reasoning_parser", ["granite", "hunyuan_a13b"])
    def test_content_without_reasoning_keeps_its_text(
        self, tokenizer, reasoning_parser, stream_interval, stop
    ):
        """Text held back by a stop string, or by a character split across
        chunks, is not reasoning when the parser returns content."""
        text = "Tốt 🤔 ok 😀 xong ✅ rồi 🎉 nhé, cảm ơn bạn."
        result = self._run_output_processor(
            tokenizer,
            text,
            reasoning_parser=reasoning_parser,
            stop=stop,
            stream_interval=stream_interval,
        )

        assert result["content"] == text
        assert result["reasoning"] == ""

    @pytest.mark.parametrize("include_reasoning", [True, False])
    @pytest.mark.parametrize("stream_interval", [1, 3, 8, 20])
    def test_held_back_reasoning_stays_out_of_content(
        self, tokenizer, stream_interval, include_reasoning
    ):
        """A parser that is not engine-based ends reasoning on the token id."""
        result = self._run_output_processor(
            tokenizer,
            "Simple question.</think>The capital is Paris.",
            reasoning_parser="deepseek_r1",
            stop=["\nObservation:"],
            stream_interval=stream_interval,
            include_reasoning=include_reasoning,
            prompt="<|im_start|>assistant\n<think>",
        )

        assert result["content"] == "The capital is Paris."
        assert result["reasoning"] == ("Simple question." if include_reasoning else "")

    @pytest.mark.parametrize("stream_interval", [1, 3, 20])
    def test_last_chunk_with_only_a_trimmed_stop_string(
        self, tokenizer, stream_interval
    ):
        """The last chunk then has no token left for the parser to read."""
        result = self._run_output_processor(
            tokenizer,
            "The answer is 4! ignored",
            reasoning_parser="hunyuan_a13b",
            stop=["!"],
            stream_interval=stream_interval,
        )

        assert result["content"] == "The answer is 4"
        assert result["finish_reason"] == "stop"

    @pytest.mark.parametrize("stop", [None, ["\nObservation:"]])
    @pytest.mark.parametrize("stream_interval", [1, 3, 20])
    def test_every_one_token_parser_ignores_chunk_boundaries(
        self, tokenizer, stream_interval, stop
    ):
        """Every one-token parser vLLM registers splits the output the
        same way, whatever the chunks and whether or not text is held back."""
        text = "<think>\nCần 🤔 xem.\n</think>\n\nTrả lời 😀 nhé, cảm ơn bạn."
        checked, different = [], {}
        for name in ReasoningParserManager.list_registered():
            try:
                parser_class = ReasoningParserManager.get_reasoning_parser(name)
                parser_class(tokenizer)
            except Exception:
                continue  # Needs an optional package or another tokenizer.
            if parser_class.engine_based_streaming:
                continue
            single = self._run_output_processor(tokenizer, text, reasoning_parser=name)
            if not single["content"] and not single["reasoning"]:
                continue  # Not a parser for this format.
            result = self._run_output_processor(
                tokenizer,
                text,
                reasoning_parser=name,
                stop=stop,
                stream_interval=stream_interval,
            )
            checked.append(name)
            if result != single:
                different[name] = (result, single)

        assert "deepseek_r1" in checked
        assert different == {}

    @pytest.mark.parametrize("stream_interval", [1, 3, 20])
    def test_literal_replacement_character_keeps_the_split(
        self, tokenizer, stream_interval
    ):
        """A literal U+FFFD looks like an incomplete character to the worker."""
        result = self._run_output_processor(
            tokenizer,
            "x\ufffdY</think>Answer",
            reasoning_parser="deepseek_r1",
            stream_interval=stream_interval,
            prompt="<|im_start|>assistant\n<think>",
        )

        assert result["content"] == "Answer"
        assert result["reasoning"] == "x\ufffdY"

    @pytest.mark.parametrize("single_token_chunks", [0, 5])
    def test_json_fallback_after_deferred_grammar_with_one_token_parser(
        self, tokenizer, single_token_chunks
    ):
        """Forced-tool JSON after reasoning must not stream through hunyuan_a13b.

        The worker starts the grammar after reasoning, so the reasoning parser
        splits the output; a multi-token chunk must not reach its one-token
        streaming split.
        """
        pieces = [
            (14023, "<"),
            (771, "think"),
            (397, ">\n"),
            (1000, "Reasoning"),
            (1001, " here."),
            (198, "\n"),
            (524, "</"),
            (27963, "think"),
            (397, ">\n"),
            (27, "<"),
            (9399, "answer"),
            (397, ">\n"),
            (2000, '[{"name":"get_weather",'),
            (2001, '"parameters":{"city":"Paris"}}]'),
            (198, "\n"),
            (524, "</"),
            (9399, "answer"),
            (29, ">"),
        ]
        request = SimpleNamespace(
            include_reasoning=True,
            tool_choice="required",
            parallel_tool_calls=None,
            tools=None,
            model_fields=frozenset(),
            response_format=None,
        )
        post = StreamingPostProcessor(
            tokenizer=_PieceTokenizer(tokenizer, pieces),
            request_for_sampling=request,
            sampling_params=SamplingParams(),
            prompt_token_ids=tokenizer.encode(
                "<|im_start|>assistant\n", add_special_tokens=False
            ),
            tool_parser=None,
            reasoning_parser_class=ReasoningParserManager.get_reasoning_parser(
                "hunyuan_a13b"
            ),
            chat_template_kwargs={},
            response_reasoning_ended=False,
            uses_dynamo_json_tool_call_fallback=True,
            backend_defers_grammar=True,
            tool_catalog_names=frozenset({"get_weather"}),
        )
        chunks = [[piece] for piece in pieces[:single_token_chunks]]
        chunks.append(pieces[single_token_chunks:])
        deltas = []
        for n, chunk in enumerate(chunks):
            choice = post.process_output(
                SimpleNamespace(
                    index=0,
                    text="".join(text for _, text in chunk),
                    token_ids=[token_id for token_id, _ in chunk],
                    finish_reason="stop" if n == len(chunks) - 1 else None,
                    logprobs=None,
                )
            )
            if choice:
                deltas.append(choice["delta"])

        assert not any(delta.get("content") for delta in deltas)
        assert "".join(d.get("reasoning_content") or "" for d in deltas) == (
            "Reasoning here."
        )
        calls = [call for delta in deltas for call in delta.get("tool_calls", [])]
        assert [call["function"]["name"] for call in calls] == ["get_weather"]
        assert json.loads(calls[0]["function"]["arguments"]) == {"city": "Paris"}


@pytest.mark.parametrize(
    "backend",
    ["auto", "xgrammar", "guidance", "outlines", "lm-format-enforcer", None, "future"],
)
@pytest.mark.parametrize("schema", [False, True])
@pytest.mark.parametrize("defers", [False, True])
@pytest.mark.asyncio
async def test_response_format_backend_support(tokenizer, backend, schema, defers):
    response_format = (
        {
            "type": "json_schema",
            "json_schema": {"name": "answer", "schema": _JSON_SCHEMA},
        }
        if schema
        else {"type": "json_object"}
    )
    kwargs = dict(
        prompt_text="<think>",
        reasoning_parser_class=_prompt_reasoning_parser_with_end(),
        response_format=response_format,
        structural_tag_backend=backend,
        backend_defers_grammar=defers,
    )
    if not defers and backend in ("guidance", "outlines", "lm-format-enforcer"):
        with pytest.raises(InvalidArgument, match="backend.*structural tag"):
            await TestResponseFormatReasoningStart._guided(tokenizer, **kwargs)
    else:
        guidance = await TestResponseFormatReasoningStart._guided(tokenizer, **kwargs)
        assert set(guidance) == ({"json"} if defers else {"structural_tag"})


@pytest.mark.asyncio
async def test_reasoning_boundary_override_is_not_engine_deferral(tokenizer):
    with pytest.raises(InvalidArgument, match="backend.*structural tag"):
        await TestResponseFormatReasoningStart._guided(
            tokenizer,
            prompt_text="<think>",
            reasoning_parser_class=_prompt_reasoning_parser_with_end(),
            structural_tag_backend="guidance",
            structural_tag_excludes_reasoning=True,
            backend_defers_grammar=False,
        )


@pytest.mark.parametrize(
    "backend", ["guidance", "outlines", "lm-format-enforcer", None]
)
@pytest.mark.asyncio
async def test_closed_reasoning_keeps_native_json_on_incompatible_backend(
    tokenizer, backend
):
    guidance = await TestResponseFormatReasoningStart._guided(
        tokenizer,
        prompt_text="<think>done</think>\n",
        reasoning_parser_class=_prompt_reasoning_parser_with_end(),
        structural_tag_backend=backend,
    )
    assert guidance == {"json": {"type": "object"}}


class _BackendTestToolParser(_ReasoningRecordingToolParser):
    supports_required_and_named = True


class _BackendNativeToolParser(_BackendTestToolParser):
    supports_required_and_named = False


class _BackendBareJsonToolParser(_BackendTestToolParser):
    def adjust_request(self, request):
        request.structured_outputs = StructuredOutputsParams(
            json=prepost_module.get_json_schema_from_tools(
                request.tool_choice, request.tools
            )
        )
        return request


class _BackendDifferentJsonToolParser(_BackendTestToolParser):
    def adjust_request(self, request):
        request.structured_outputs = StructuredOutputsParams(json={"type": "object"})
        return request


@pytest.mark.parametrize(
    "choice", ["required", {"type": "function", "function": {"name": "get_weather"}}]
)
@pytest.mark.parametrize(
    "backend,prompt,defers,parser,rejected",
    [
        ("guidance", "Answer:", False, _BackendTestToolParser, False),
        ("guidance", "Answer:", False, _BackendBareJsonToolParser, False),
        ("guidance", "Answer:", False, _BackendDifferentJsonToolParser, True),
        ("guidance", "<think>", False, _BackendTestToolParser, True),
        ("guidance", "<think>partial reasoning", False, _BackendTestToolParser, True),
        ("guidance", "<think>", True, _BackendTestToolParser, True),
        ("guidance", "Answer:", False, _BackendNativeToolParser, True),
        ("outlines", "Answer:", False, _BackendTestToolParser, True),
        ("lm-format-enforcer", "Answer:", False, _BackendTestToolParser, True),
        (None, "Answer:", False, _BackendTestToolParser, False),
    ],
)
@pytest.mark.asyncio
async def test_forced_tool_backend_fallback_preserves_boundary(
    tokenizer, monkeypatch, choice, backend, prompt, defers, parser, rejected
):
    monkeypatch.setattr(prepost_module, "get_model_structural_tag", None)
    request = deepcopy({**TOOL_REQUEST, "tool_choice": choice})
    request["tools"][0]["function"]["parameters"] = {
        "type": "object",
        "properties": {"n": {"type": "integer", "minimum": 5}},
        "required": ["n"],
        "additionalProperties": False,
    }
    kwargs = dict(
        tokenizer=tokenizer,
        renderer=SimpleNamespace(
            render_messages_async=AsyncMock(
                return_value=(
                    None,
                    {
                        "prompt_token_ids": tokenizer.encode(
                            prompt,
                            add_special_tokens=False,
                        )
                    },
                )
            )
        ),
        tool_parser_class=parser,
        reasoning_parser_class=_prompt_reasoning_parser_with_end(),
        structural_tag_mode="on",
        structural_tag_backend=backend,
        backend_defers_grammar=defers,
        structural_tag_excludes_reasoning=defers,
    )
    if rejected:
        with pytest.raises(InvalidArgument, match="backend.*structural tag"):
            await prepost_module.preprocess_chat_request(request, **kwargs)
    else:
        result = await prepost_module.preprocess_chat_request(request, **kwargs)
        if backend is None:
            assert set(result.guided_decoding) == {"structural_tag"}
            assert not result.uses_dynamo_json_tool_call_fallback
            known = await prepost_module.preprocess_chat_request(
                request, **(kwargs | {"structural_tag_backend": "auto"})
            )
            assert result.guided_decoding == known.guided_decoding
            return
        assert set(result.guided_decoding) == {"json"}
        assert result.uses_dynamo_json_tool_call_fallback is True
        assert result.guided_decoding[
            "json"
        ] == prepost_module.get_json_schema_from_tools(
            result.request_for_sampling.tool_choice, result.request_for_sampling.tools
        )


@pytest.mark.parametrize("schema_mode", ["auto", "strict"])
@pytest.mark.asyncio
async def test_tool_fallback_respects_explicitly_relaxed_arguments(
    tokenizer, monkeypatch, schema_mode
):
    monkeypatch.setattr(prepost_module, "get_model_structural_tag", None)
    request = deepcopy({**TOOL_REQUEST, "tool_choice": "required"})
    request["tools"][0]["function"]["strict"] = False
    kwargs = dict(
        tokenizer=tokenizer,
        renderer=TestPreprocessRawRequestControls._renderer(),
        tool_parser_class=_BackendTestToolParser,
        structural_tag_mode="on",
        structural_tag_schema=schema_mode,
        structural_tag_backend="guidance",
    )
    if schema_mode == "auto":
        with pytest.raises(InvalidArgument, match="'guidance'.*structural tag"):
            await prepost_module.preprocess_chat_request(request, **kwargs)
    else:
        result = await prepost_module.preprocess_chat_request(request, **kwargs)
        assert set(result.guided_decoding) == {"json"}
        assert result.uses_dynamo_json_tool_call_fallback


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.asyncio
async def test_backend_check_after_tool_guidance_precedence(
    tokenizer, monkeypatch, explicit
):
    monkeypatch.setattr(prepost_module, "get_model_structural_tag", None)
    request = {**TOOL_REQUEST, "tool_choice": "auto"}
    if explicit:
        request["guided_json"] = _JSON_SCHEMA
    kwargs = dict(
        tokenizer=tokenizer,
        renderer=TestPreprocessRawRequestControls._renderer(),
        tool_parser_class=_BackendTestToolParser,
        structural_tag_mode="on",
        structural_tag_scope="always",
        structural_tag_backend="guidance",
    )
    if explicit:
        result = await prepost_module.preprocess_chat_request(request, **kwargs)
        assert result.guided_decoding == {"json": _JSON_SCHEMA}
    else:
        with pytest.raises(InvalidArgument, match="backend.*structural tag"):
            await prepost_module.preprocess_chat_request(request, **kwargs)


@pytest.mark.parametrize("backend", ["guidance", None])
@pytest.mark.parametrize("parser_generated", [False, True])
@pytest.mark.asyncio
async def test_backend_checks_surviving_caller_and_parser_tags(
    tokenizer, parser_generated, backend
):
    request = TestReasoningParserGuidanceForwarding._request()
    if not parser_generated:
        request.pop("response_format")
        request["structured_outputs"] = {
            "structural_tag": json.dumps(
                {
                    "type": "structural_tag",
                    "format": {
                        "type": "json_schema",
                        "json_schema": {"type": "object"},
                    },
                }
            )
        }
    kwargs = dict(
        tokenizer=tokenizer,
        renderer=TestPreprocessRawRequestControls._renderer(),
        tool_parser_class=None,
        reasoning_parser_class=_FakeStructuralTagReasoningParser
        if parser_generated
        else None,
        structural_tag_backend=backend,
    )
    if backend == "guidance":
        with pytest.raises(InvalidArgument, match="backend.*structural tag"):
            await prepost_module.preprocess_chat_request(request, **kwargs)
    else:
        result = await prepost_module.preprocess_chat_request(request, **kwargs)
        assert set(result.guided_decoding) == {"structural_tag"}
        known = await prepost_module.preprocess_chat_request(
            request, **(kwargs | {"structural_tag_backend": "auto"})
        )
        assert result.guided_decoding == known.guided_decoding


@pytest.mark.timeout(180)
@pytest.mark.parametrize("truncation_side", ["left", "right"])
@pytest.mark.asyncio
async def test_kimi_k3_sparse_result_native_renderer(
    real_vllm_processor_module, monkeypatch, truncation_side
):
    # A model marker would make the shared predownload fixture fetch weights.
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setattr(hf_constants, "HF_HUB_OFFLINE", False)
    local_dir = snapshot_download(
        "moonshotai/Kimi-K3",
        allow_patterns=["*.json", "*.py", "*.tiktoken", "*.model", "*.jinja", "*.txt"],
    )
    module = real_vllm_processor_module
    model_config = module.ModelConfig(
        model=local_dir, trust_remote_code=True, max_model_len=4096
    )
    input_processor = module.InputProcessor(
        module.VllmConfig(
            model_config=model_config,
            device_config=DeviceConfig(device="cpu"),
            load_config=module.LoadConfig(load_format="dummy"),
            cache_config=module.CacheConfig(),
        )
    )
    tokenizer = input_processor.get_tokenizer()
    tokenizer.truncation_side = truncation_side
    request = {
        "model": "moonshotai/Kimi-K3",
        "messages": [
            {"role": "user", "content": "Read both files"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": f"read_{call_id}", "arguments": "{}"},
                    }
                    for call_id in ("a", "b")
                ],
            },
            {"role": "tool", "tool_call_id": "b", "content": "result b"},
        ],
        "chat_template_kwargs": {"thinking": False},
    }
    request["positional_tool_history"] = deepcopy(request["messages"])
    request["positional_tool_result_indices"] = [[0, 2]]
    result = await prepost_module.preprocess_chat_request(
        request,
        tokenizer=tokenizer,
        renderer=input_processor.renderer,
        tool_parser_class=None,
        model_config=model_config,
    )
    prompt = tokenizer.decode(result.prompt_token_ids, skip_special_tokens=False)
    assert (
        '<|open|>message role="tool" tool="read_b" index="2"<|sep|>result b' in prompt
    ), prompt
    assert 'tool="read_b" index="1"' not in prompt, prompt

    limit = len(result.prompt_token_ids) - 1
    truncated_request = deepcopy(request)
    truncated_request["chat_template_kwargs"].update(truncation=True, max_length=limit)
    truncated = await prepost_module.preprocess_chat_request(
        truncated_request,
        tokenizer=tokenizer,
        renderer=input_processor.renderer,
        tool_parser_class=None,
        model_config=model_config,
    )
    assert truncated.prompt_token_ids == (
        result.prompt_token_ids[-limit:]
        if truncation_side == "left"
        else result.prompt_token_ids[:limit]
    )
    assert (
        '<|open|>message role="tool" tool="read_b" index="2"<|sep|>result b'
        in tokenizer.decode(truncated.prompt_token_ids, skip_special_tokens=False)
    )

    canonical = deepcopy(request)
    canonical["messages"].insert(
        -1, {"role": "tool", "tool_call_id": "a", "content": "result a"}
    )
    canonical["positional_tool_history"] = deepcopy(canonical["messages"])
    canonical.pop("positional_tool_result_indices")
    canonical_result = await prepost_module.preprocess_chat_request(
        canonical,
        tokenizer=tokenizer,
        renderer=input_processor.renderer,
        tool_parser_class=None,
        model_config=model_config,
    )
    canonical_prompt = tokenizer.decode(
        canonical_result.prompt_token_ids, skip_special_tokens=False
    )
    for call_id, index in [("a", 1), ("b", 2)]:
        assert (
            f'<|open|>message role="tool" tool="read_{call_id}" index="{index}"'
            f"<|sep|>result {call_id}" in canonical_prompt
        ), canonical_prompt

    reversed_request = deepcopy(canonical)
    reversed_request["messages"][-2:] = reversed_request["messages"][-2:][::-1]
    # Rust supplies normalized call order to the Python processor.
    reversed_result = await prepost_module.preprocess_chat_request(
        reversed_request,
        tokenizer=tokenizer,
        renderer=input_processor.renderer,
        tool_parser_class=None,
        model_config=model_config,
    )
    assert reversed_result.prompt_token_ids == canonical_result.prompt_token_ids


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 5, 64])
def test_tool_parser_keeps_its_text_at_reasoning_end(tokenizer, chunk_size):
    """minimax_m2_append_think returns reasoning as content, with its own prefix.

    The tool parser reads that content before and after the end of reasoning, so
    its text must not restart there: hermes then skipped the text after it.
    """
    request, _, _, _, _ = _prepare_request(
        {**TOOL_REQUEST, "tool_choice": "auto"},
        tokenizer=tokenizer,
        tool_parser_class=None,
    )
    post = StreamingPostProcessor(
        tokenizer=tokenizer,
        request_for_sampling=request,
        sampling_params=SamplingParams(),
        prompt_token_ids=[],
        tool_parser=ToolParserManager.get_tool_parser("hermes")(
            tokenizer, request.tools
        ),
        reasoning_parser_class=ReasoningParserManager.get_reasoning_parser(
            "minimax_m2_append_think"
        ),
        chat_template_kwargs={},
    )
    text = "I need the weather.</think>Let me check the weather in Paris for you. "
    ids = tokenizer.encode(
        text + '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n'
        "</tool_call>",
        add_special_tokens=False,
    )
    content, calls = [], []
    for start in range(0, len(ids), chunk_size):
        chunk = ids[start : start + chunk_size]
        choice = post.process_output(
            SimpleNamespace(
                index=0,
                text=tokenizer.decode(chunk),
                token_ids=chunk,
                finish_reason="stop" if start + chunk_size >= len(ids) else None,
                logprobs=None,
            )
        )
        if choice is not None:
            content.append(choice["delta"].get("content") or "")
            calls.extend(choice["delta"].get("tool_calls") or [])

    assert "".join(content) == "<think>" + text
    assert [c["function"]["name"] for c in calls if c["function"].get("name")] == [
        "get_weather"
    ]
    arguments = "".join(c["function"].get("arguments") or "" for c in calls)
    assert json.loads(arguments) == {"city": "Paris"}
