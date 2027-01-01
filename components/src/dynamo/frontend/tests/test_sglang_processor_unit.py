#  SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#  SPDX-License-Identifier: Apache-2.0

"""Unit tests for SGLang processor components.

Tests for preprocessing, sampling parameter projection, finish reason mapping,
incremental detokenization, and error handling.

Parallels test_vllm_unit.py for the vLLM backend.
"""

import asyncio
import base64
import copy
import json
import shutil
import sys
import types
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from enum import IntEnum
from pathlib import Path

import mistral_common
import pytest
import xgrammar as xgr
from _routed_engine_fakes import FakeRoutedEngine, FakeRoutedItem
from _routed_engine_fakes import reported_tokens as _reported_tokens
from _thinking_parity import RESOLVED_DISABLED, RESOLVED_ENABLED, THINKING_PARITY_CASES
from _tool_guidance_parity import (
    TOOL_GUIDANCE_PARITY_CASES,
    ToolChoice,
    assistant_response_format,
    classify_guidance_source,
    parity_tool,
    tool_choice_value,
)
from huggingface_hub import constants as hf_constants
from huggingface_hub import snapshot_download
from jinja2.exceptions import TemplateError, UndefinedError
from sglang.srt.constrained.reasoner_grammar_backend import ReasonerGrammarObject
from sglang.srt.constrained.xgrammar_backend import (
    XGrammarGrammar,
    XGrammarGrammarBackend,
)
from sglang.srt.function_call.core_types import ToolCallItem
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.function_call.json_array_parser import JsonArrayParser
from transformers import AutoTokenizer

import dynamo.frontend.sglang_prepost as sglang_prepost_module
import dynamo.frontend.sglang_processor as sglang_processor_module
import dynamo.frontend.sglang_prompt_renderer as sglang_prompt_renderer_module
from dynamo._core import _raise_routed_http_error
from dynamo.common.backend.logprobs import (
    build_sglang_logprob_kwargs,
    extract_from_sglang_meta,
    extract_prompt_logprobs_from_sglang_meta,
)
from dynamo.common.constants import IMAGE_FETCH_ERROR_MESSAGES
from dynamo.frontend.sglang_glm import GlmOutputParser
from dynamo.frontend.sglang_prepost import (
    SglangPreprocessResult,
    SglangStreamingPostProcessor,
    _guided_output_requires_reasoning,
    _normalize_assistant_tool_call_arguments,
    _normalize_sglang_parser_name,
    _parse_json_array_buffer,
    build_response_format_guided_decoding,
    build_tool_call_guided_decoding,
    convert_tools,
    create_parsers,
    preprocess_chat_request,
    resolve_request_force_reasoning,
)
from dynamo.frontend.sglang_processor import (
    SglangPreprocessWorkerResult,
    SglangProcessor,
    _build_dynamo_preproc,
    _init_worker,
    _load_chat_template,
    _load_tokenizer,
    _map_finish_reason,
    _model_eos_token_ids,
    _normalize_eos_token_ids,
    _normalize_inline_audio,
    _preprocess_worker,
    _runtime_config_parser_name,
    _tokenizer_eos_token_ids,
    get_tokenizer,
)
from dynamo.frontend.sglang_prompt_renderer import (
    _flatten_message_content,
    _normalize_prompt_token_ids,
    build_prompt_renderer,
)
from dynamo.frontend.sglang_prompt_types import RenderedPrompt
from dynamo.frontend.utils import (
    PreprocessError,
    nvext_extra_field_requested,
    random_call_id,
    random_uuid,
)
from dynamo.llm.exceptions import (
    InvalidArgument,
    RoutedEngineError,
    Unknown,
    WorkerUnavailable,
)
from dynamo.sglang.thinking_budget import apply_thinking_budget

# Needs sglang packages (gpu_1 container), but does not allocate GPU VRAM.
pytest_plugins = ["_deepseek_recipe_fixtures"]

pytestmark = [
    pytest.mark.unit,
    pytest.mark.sglang,
    pytest.mark.gpu_0,
    # Registers the tokenizer in the session predownload manifest (tests/conftest.py)
    # so it stays fetchable after a worker's predownload test flips HF_HUB_OFFLINE.
    pytest.mark.model("Qwen/Qwen3-0.6B"),
    pytest.mark.pre_merge,
    pytest.mark.profiled_vram_gib(0),
]

MODEL = "Qwen/Qwen3-0.6B"
BYTE_FALLBACK_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"


def _delta_steps(items, *, keep_events=False):
    """The parsed steps that carry a delta, as the processor yielded them.

    Dynamo builds the response chunks: it names the finish reason for the
    client (``tool_calls`` after a tool call) and adds IDs, usage and metrics.
    """
    return [
        item
        for item in items
        if "delta" in item or (keep_events and not item.get("_dynamo_parsed"))
    ]


@pytest.fixture(scope="module")
def tokenizer():
    return get_tokenizer(MODEL)


@pytest.fixture(scope="module")
def tool_grammar_compiler(tokenizer):
    return xgr.GrammarCompiler(
        xgr.TokenizerInfo.from_huggingface(tokenizer), max_threads=1
    )


@pytest.fixture(scope="module")
def tool_grammar_backend(tokenizer):
    backend = XGrammarGrammarBackend(tokenizer, vocab_size=len(tokenizer))
    yield backend
    backend.executor.shutdown(wait=True)


@pytest.fixture(scope="module")
def byte_fallback_tokenizer():
    return get_tokenizer(BYTE_FALLBACK_MODEL)


# ---------------------------------------------------------------------------
# _build_dynamo_preproc: sampling parameter projection
# ---------------------------------------------------------------------------


class TestBuildDynamoPreproc:  # FRONTEND.7 — worker subprocess preproc construction
    """Test sampling parameter projection from request to Dynamo format."""

    @pytest.mark.parametrize(
        "request_data,expected",
        [
            ({}, None),
            ({"prompt_logprobs": None}, None),
            ({"stream": True}, None),
            ({"stream": True, "prompt_logprobs": None}, None),
            ({"prompt_logprobs": 0}, 0),
            ({"stream": False, "prompt_logprobs": 3}, 3),
            ({"stream": True, "prompt_logprobs": 0}, None),
            ({"stream": True, "prompt_logprobs": 3}, None),
            (
                {
                    "stream": True,
                    "prompt_logprobs": 0,
                    "nvext": {"extra_fields": ["prompt_logprobs"]},
                },
                0,
            ),
            (
                {
                    "stream": True,
                    "prompt_logprobs": 3,
                    "nvext": {"extra_fields": ["prompt_logprobs"]},
                },
                3,
            ),
        ],
    )
    def test_prompt_logprobs_projection(self, request_data, expected):
        request = {"model": "test", "messages": [], **request_data}
        result = _build_dynamo_preproc(request, [1, 2], "test", None)
        assert result["output_options"]["prompt_logprobs"] == expected
        if expected is None:
            assert build_sglang_logprob_kwargs(result["output_options"]) == {}

    def test_defaults(self):
        """Default sampling options when request has minimal fields."""
        result = _build_dynamo_preproc(
            {"model": "test", "messages": []},
            prompt_token_ids=[1, 2, 3],
            model_name="my-model",
            eos_token_ids=2,
        )
        assert result["model"] == "my-model"
        assert result["token_ids"] == [1, 2, 3]
        sampling = result["sampling_options"]
        assert sampling["n"] == 1
        assert sampling["temperature"] == 1.0
        assert sampling["top_p"] == 1.0
        assert sampling["top_k"] == -1  # 0 -> -1 for SGLang
        assert sampling["min_p"] == 0.0
        assert sampling["presence_penalty"] == 0.0
        assert sampling["frequency_penalty"] == 0.0
        assert sampling["repetition_penalty"] == 1.0
        assert sampling["seed"] is None
        assert sampling["logit_bias"] is None
        assert "watermarking" not in sampling

    @pytest.mark.core
    @pytest.mark.parametrize(
        ("request_data", "expected"),
        [
            pytest.param({"logit_bias": {"151667": 2}}, {151667: 2.0}, id="positive"),
            pytest.param({}, None, id="omitted"),
            pytest.param({"logit_bias": None}, None, id="null"),
            pytest.param({"logit_bias": {}}, None, id="empty"),
        ],
    )
    def test_logit_bias_projection(self, request_data, expected):
        request = {"model": "test", "messages": [], **request_data}
        result = _build_dynamo_preproc(request, [1, 2], "test", None)
        assert result["sampling_options"]["logit_bias"] == expected
        if expected is not None:
            # The preproc holds its own copy, so the request map stays isolated.
            assert result["sampling_options"]["logit_bias"] is not (
                request["logit_bias"]
            )

    @pytest.mark.parametrize(
        ("request_data", "expected"),
        [
            ({"thinking_token_budget": 32}, 32),
            ({"thinking_token_budget": 0}, 0),
            ({"nvext": {"max_thinking_tokens": 16}}, 16),
        ],
    )
    def test_thinking_token_budget_uses_canonical_stop_condition(
        self, request_data, expected
    ):
        result = _build_dynamo_preproc(
            request_data, [1], "test", None, force_reasoning=True
        )

        assert result["stop_conditions"]["max_thinking_tokens"] == expected
        assert result["require_reasoning"] is True

    def test_root_thinking_token_budget_overrides_legacy_nvext(self):
        result = _build_dynamo_preproc(
            {
                "thinking_token_budget": 32,
                "nvext": {"max_thinking_tokens": 16},
            },
            [1],
            "test",
            None,
            force_reasoning=True,
        )

        assert result["stop_conditions"]["max_thinking_tokens"] == 32

    def test_omitted_thinking_token_budget_does_not_require_reasoning(self):
        result = _build_dynamo_preproc({}, [1], "test", None)

        assert result["stop_conditions"]["max_thinking_tokens"] is None
        assert result["require_reasoning"] is False

    @pytest.mark.parametrize(
        ("overrides", "error"),
        [
            ({}, None),
            ({"enable_strict_thinking": False}, "--enable-strict-thinking"),
            ({"skip_tokenizer_init": True}, "--skip-tokenizer-init"),
        ],
    )
    def test_disabled_thinking_preserves_budget_for_backend_validation(
        self, overrides, error
    ):
        result = _build_dynamo_preproc(
            {"thinking_token_budget": 32}, [1], "test", None, force_reasoning=False
        )
        assert result["stop_conditions"]["max_thinking_tokens"] == 32
        assert result["require_reasoning"] is False
        server_args = types.SimpleNamespace(
            **{
                "enable_strict_thinking": True,
                "reasoning_parser": "qwen3",
                "skip_tokenizer_init": False,
                **overrides,
            }
        )
        if error is None:
            assert apply_thinking_budget(result, {}, server_args) == {}
        else:
            with pytest.raises(InvalidArgument, match=error):
                apply_thinking_budget(result, {}, server_args)

    @pytest.mark.asyncio
    async def test_disabled_thinking_budget_still_rejected_by_diffusion_worker(self):
        from dynamo.sglang.request_handlers.llm.diffusion_handler import (
            DiffusionWorkerHandler,
        )

        result = _build_dynamo_preproc(
            {"thinking_token_budget": 32}, [1], "test", None, force_reasoning=False
        )
        handler = object.__new__(DiffusionWorkerHandler)
        with pytest.raises(InvalidArgument, match="diffusion language model"):
            await anext(handler.generate(result, None))

    @pytest.mark.multimodal
    @pytest.mark.parametrize(
        ("fmt", "mime"), [("wav", "audio/wav"), ("mp3", "audio/mpeg")]
    )
    def test_inline_audio_becomes_an_audio_url_in_source_order(self, fmt, mime):
        url = "https://example.com/first.wav"
        inline = {
            "type": "input_audio",
            "input_audio": {"data": "AQ==", "format": fmt},
        }
        request = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "audio_url", "audio_url": {"url": url}},
                        inline,
                    ],
                }
            ]
        }
        normalized = _normalize_inline_audio(request)
        assert normalized["messages"][0]["content"][1] == {
            "type": "audio_url",
            "audio_url": {"url": f"data:{mime};base64,AQ=="},
        }
        assert request["messages"][0]["content"][1] is inline
        projected = _build_dynamo_preproc(normalized, [1, 2], "audio", None)
        assert projected["multi_modal_data"]["audio_url"] == [
            {"Url": url},
            {"Url": f"data:{mime};base64,AQ=="},
        ]

    @pytest.mark.multimodal
    def test_inline_audio_enforces_data_url_size_before_projection(self, monkeypatch):
        monkeypatch.setattr(sglang_processor_module, "max_data_url_bytes", lambda: 24)
        part = {
            "type": "input_audio",
            "input_audio": {"format": "wav", "data": "AAAAAA=="},
        }
        with pytest.raises(InvalidArgument, match="DYN_MM_MAX_DATA_URL_MB"):
            _normalize_inline_audio({"messages": [{"role": "user", "content": [part]}]})

    @pytest.mark.multimodal
    def test_inline_audio_of_a_chat_request_reaches_the_worker(self, tokenizer):
        engine = FakeRoutedEngine(items=[{"token_ids": [], "finish_reason": "stop"}])
        processor = SglangProcessor(tokenizer, engine, None, None, None)
        request = {
            "model": MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Transcribe this."},
                        {
                            "type": "input_audio",
                            "input_audio": {"data": "AQ==", "format": "wav"},
                        },
                    ],
                }
            ],
            "max_tokens": 4,
        }

        async def collect():
            return [item async for item in processor.generator(request)]

        asyncio.run(collect())
        assert engine.requests[0]["multi_modal_data"]["audio_url"] == [
            {"Url": "data:audio/wav;base64,AQ=="}
        ]

    @pytest.mark.multimodal
    def test_rejects_multimodal_cache_uuid(self):
        request = {
            "model": "test",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": "https://example.com/image.png"},
                            "uuid": "cached-image",
                        }
                    ],
                }
            ],
        }

        with pytest.raises(PreprocessError, match="supported only by the vLLM backend"):
            _build_dynamo_preproc(request, [1], "test", None)

    @pytest.mark.multimodal
    @pytest.mark.parametrize(
        ("content_part", "message"),
        [
            (
                {
                    "type": "video_url",
                    "video_url": {"url": "https://example.com/video.mp4"},
                    "uuid": "cached-video",
                },
                "supported only by the vLLM backend",
            ),
            (
                {
                    "type": "image_url",
                    "image_url": {"url": "https://example.com/image.png"},
                    "uuid": "",
                },
                "must be a non-empty string",
            ),
            (
                {"type": "image_url", "image_url": None},
                "must contain a non-empty URL or uuid",
            ),
        ],
    )
    def test_maps_invalid_multimodal_input_to_preprocess_error(
        self,
        content_part,
        message,
    ):
        request = {
            "model": "test",
            "messages": [
                {
                    "role": "user",
                    "content": [content_part],
                }
            ],
        }

        with pytest.raises(PreprocessError, match=message):
            _build_dynamo_preproc(request, [1], "test", None)

    def test_top_k_zero_maps_to_negative_one(self):
        """SGLang uses -1 for disabled top_k, OpenAI uses 0."""
        result = _build_dynamo_preproc(
            {"model": "test", "top_k": 0},
            prompt_token_ids=[1],
            model_name="test",
            eos_token_ids=None,
        )
        assert result["sampling_options"]["top_k"] == -1

    def test_top_k_positive_preserved(self):
        """Positive top_k values pass through unchanged."""
        result = _build_dynamo_preproc(
            {"model": "test", "top_k": 50},
            prompt_token_ids=[1],
            model_name="test",
            eos_token_ids=None,
        )
        assert result["sampling_options"]["top_k"] == 50

    def test_sampling_options_from_request(self):
        """All sampling fields are projected from request."""
        request = {
            "model": "test",
            "temperature": 0.7,
            "top_p": 0.9,
            "top_k": 40,
            "min_p": 0.05,
            "presence_penalty": 0.1,
            "frequency_penalty": 0.2,
            "repetition_penalty": 1.1,
            "seed": 42,
            "watermarking": False,
            "n": 1,
        }
        result = _build_dynamo_preproc(request, [1], "test", None)
        sampling = result["sampling_options"]
        assert sampling["temperature"] == 0.7
        assert sampling["top_p"] == 0.9
        assert sampling["top_k"] == 40
        assert sampling["min_p"] == 0.05
        assert sampling["presence_penalty"] == 0.1
        assert sampling["frequency_penalty"] == 0.2
        assert sampling["repetition_penalty"] == 1.1
        assert sampling["seed"] == 42
        assert sampling["watermarking"] is False

    def test_guided_decoding_passthrough(self):
        result = _build_dynamo_preproc(
            {"model": "test"},
            prompt_token_ids=[1, 2, 3],
            model_name="test",
            eos_token_ids=None,
            guided_decoding={"json": {"type": "object"}},
        )
        assert result["sampling_options"]["guided_decoding"] == {
            "json": {"type": "object"}
        }

    @pytest.mark.parametrize("require_reasoning", [False, True])
    def test_require_reasoning_passthrough(self, require_reasoning):
        """The Python chat processor preserves SGLang's reasoning gate."""
        result = _build_dynamo_preproc(
            {"model": "test"},
            prompt_token_ids=[1, 2, 3],
            model_name="test",
            eos_token_ids=None,
            require_reasoning=require_reasoning,
        )
        assert result["require_reasoning"] is require_reasoning

    def test_stop_conditions_none(self):
        """None stop becomes empty list."""
        result = _build_dynamo_preproc(
            {"model": "test"},
            [1],
            "test",
            None,
        )
        assert result["stop_conditions"]["stop"] == []

    def test_max_tokens_from_max_completion_tokens(self):
        """max_completion_tokens takes precedence over max_tokens."""
        result = _build_dynamo_preproc(
            {"model": "test", "max_completion_tokens": 200, "max_tokens": 100},
            [1],
            "test",
            None,
        )
        assert result["stop_conditions"]["max_tokens"] == 200

    def test_max_tokens_fallback(self):
        """max_tokens used when max_completion_tokens not set."""
        result = _build_dynamo_preproc(
            {"model": "test", "max_tokens": 100},
            [1],
            "test",
            None,
        )
        assert result["stop_conditions"]["max_tokens"] == 100

    def test_eos_token_id_present(self):
        """eos_token_id is wrapped in a list."""
        result = _build_dynamo_preproc({"model": "test"}, [1], "test", 151643)
        assert result["eos_token_ids"] == [151643]

    def test_eos_token_ids_list_deduped(self):
        """All configured EOS token IDs are forwarded."""
        result = _build_dynamo_preproc({"model": "test"}, [1], "test", [2, 3, 2])
        assert result["eos_token_ids"] == [2, 3]

    def test_eos_token_id_none(self):
        """None eos_token_id becomes empty list."""
        result = _build_dynamo_preproc({"model": "test"}, [1], "test", None)
        assert result["eos_token_ids"] == []

    def test_tokenizer_eos_token_ids_prefers_full_list(self):
        tokenizer = types.SimpleNamespace(eos_token_ids=[2, 3, 2], eos_token_id=2)
        assert _tokenizer_eos_token_ids(tokenizer) == [2, 3]

    def test_tokenizer_eos_token_ids_falls_back_to_single_id(self):
        tokenizer = types.SimpleNamespace(eos_token_id=2)
        assert _tokenizer_eos_token_ids(tokenizer) == [2]

    def test_model_eos_token_ids_merge_generation_config(self, tmp_path):
        tokenizer = types.SimpleNamespace(eos_token_ids=[2, 3], eos_token_id=2)
        (tmp_path / "generation_config.json").write_text(
            json.dumps({"eos_token_id": [3, 4, 5]}),
            encoding="utf-8",
        )

        assert _model_eos_token_ids(tokenizer, str(tmp_path)) == [2, 3, 4, 5]

    def test_model_eos_token_ids_fall_back_when_config_is_absent(self, tmp_path):
        tokenizer = types.SimpleNamespace(eos_token_id=2)

        assert _model_eos_token_ids(tokenizer, str(tmp_path)) == [2]

    def test_normalize_eos_token_ids_ignores_non_ints_and_bools(self):
        assert _normalize_eos_token_ids([2, True, "3", 4, 2]) == [2, 4]

    def test_logprobs_true_with_top_logprobs(self):
        """logprobs=True with top_logprobs=5 yields 5."""
        result = _build_dynamo_preproc(
            {"model": "test", "logprobs": True, "top_logprobs": 5},
            [1],
            "test",
            None,
        )
        assert result["output_options"]["logprobs"] == 5

    def test_logprobs_true_preserves_zero_top_logprobs(self):
        result = _build_dynamo_preproc(
            {"model": "test", "logprobs": True, "top_logprobs": 0},
            [1],
            "test",
            None,
        )
        assert result["output_options"]["logprobs"] == 0

    def test_logprobs_true_without_top_logprobs(self):
        """logprobs=True without top_logprobs asks for the sampled token only."""
        result = _build_dynamo_preproc(
            {"model": "test", "logprobs": True},
            [1],
            "test",
            None,
        )
        assert result["output_options"]["logprobs"] == 0

    @pytest.mark.parametrize("logprobs", [None, False, 3])
    def test_top_logprobs_without_logprobs_true_is_rejected(self, logprobs):
        with pytest.raises(PreprocessError, match="`logprobs` must be set to true"):
            _build_dynamo_preproc(
                {"model": "test", "logprobs": logprobs, "top_logprobs": 5},
                [1],
                "test",
                None,
            )

    @pytest.mark.parametrize("top_logprobs", [-1, True, "2"])
    def test_invalid_top_logprobs_is_rejected(self, top_logprobs):
        with pytest.raises(PreprocessError, match="must be an integer >= 0"):
            _build_dynamo_preproc(
                {"model": "test", "logprobs": True, "top_logprobs": top_logprobs},
                [1],
                "test",
                None,
            )

    def test_logprobs_integer(self):
        """Integer logprobs pass through."""
        result = _build_dynamo_preproc(
            {"model": "test", "logprobs": 3},
            [1],
            "test",
            None,
        )
        assert result["output_options"]["logprobs"] == 3

    @pytest.mark.parametrize(
        "request_options",
        [
            {},
            {"logprobs": None},
            {"logprobs": None, "top_logprobs": 0},
            {"logprobs": False, "top_logprobs": 0},
        ],
    )
    def test_logprobs_disabled(self, request_options):
        """Disabled logprobs must not enable backend computation."""
        result = _build_dynamo_preproc(
            {"model": "test", **request_options},
            [1],
            "test",
            None,
        )
        assert result["output_options"]["logprobs"] is None
        assert build_sglang_logprob_kwargs(result["output_options"]) == {}

    def test_stop_token_id_array_maps_to_stop_token_ids(self):
        """Integer stop arrays are token-id stops, not string stops."""
        result = _build_dynamo_preproc(
            {"model": "test", "stop": [32, 34]},
            [1],
            "test",
            None,
        )

        assert result["stop_conditions"]["stop"] == []
        assert result["stop_conditions"]["stop_token_ids"] == [32, 34]

    def test_string_stops_remain_string_stops(self):
        """String stops are forwarded as string stops."""
        result = _build_dynamo_preproc(
            {"model": "test", "stop": " The"},
            [1],
            "test",
            None,
        )

        assert result["stop_conditions"]["stop"] == [" The"]
        assert result["stop_conditions"]["stop_token_ids"] == []

        result = _build_dynamo_preproc(
            {"model": "test", "stop": ["A", "B"]},
            [1],
            "test",
            None,
        )

        assert result["stop_conditions"]["stop"] == ["A", "B"]
        assert result["stop_conditions"]["stop_token_ids"] == []

    def test_token_id_display_string_remains_string_stop(self):
        """token_id:N strings are output display strings, not token-id stops."""
        result = _build_dynamo_preproc(
            {"model": "test", "stop": "token_id:576"},
            [1],
            "test",
            None,
        )

        assert result["stop_conditions"]["stop"] == ["token_id:576"]
        assert result["stop_conditions"]["stop_token_ids"] == []

        result = _build_dynamo_preproc(
            {"model": "test", "stop": ["token_id:576"]},
            [1],
            "test",
            None,
        )

        assert result["stop_conditions"]["stop"] == ["token_id:576"]
        assert result["stop_conditions"]["stop_token_ids"] == []


# ---------------------------------------------------------------------------
# _map_finish_reason
# ---------------------------------------------------------------------------


class TestMapFinishReason:  # FRONTEND.5 — finish_reason remap (frontend layer)
    """Test Dynamo-to-OpenAI finish reason mapping."""

    @pytest.mark.parametrize(
        ("reason", "expected"),
        [
            (None, None),
            ("eos", "stop"),
            ("stop", "stop"),
            ("length", "length"),
            ("error", "error"),
            ("error:timeout", "error"),
            ("abort", "stop"),
            ("abort:cancelled", "stop"),
            ("cancelled", "stop"),
            ("content_filter", "stop"),
            ("tool_calls", "tool_calls"),
            ({"error": "kv transfer failed"}, None),
        ],
    )
    def test_map_finish_reason(self, reason, expected):
        assert _map_finish_reason(reason) == expected


# ---------------------------------------------------------------------------
# convert_tools
# ---------------------------------------------------------------------------


class TestConvertTools:  # FRONTEND.3 — OpenAI tool schema → SGLang Tool/Function
    """Test OpenAI tool dict to SGLang Tool conversion."""

    @pytest.mark.parametrize(
        "function_flag, tool_flag, expected",
        [
            (None, None, None),
            (True, None, True),
            (False, None, False),
            (None, True, True),
            (None, False, False),
            (False, True, False),
            (True, False, True),
        ],
    )
    def test_defer_loading_reaches_template(self, function_flag, tool_flag, expected):
        tool = {"type": "function", "function": {"name": "lookup"}}
        if function_flag is not None:
            tool["function"]["defer_loading"] = function_flag
        if tool_flag is not None:
            tool["defer_loading"] = tool_flag
        original = copy.deepcopy(tool)
        dumped = convert_tools([tool])[0].model_dump()
        assert dumped["function"].get("defer_loading") is expected
        assert ("defer_loading" in dumped["function"]) == (expected is not None)
        assert tool == original

    @pytest.mark.parametrize("nested", [False, True])
    def test_named_choice_renders_deferred_tool_eagerly(self, nested):
        tool = {
            "type": "function",
            "function": {
                "name": "lookup",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                },
            },
        }
        if nested:
            tool["function"]["defer_loading"] = True
        else:
            tool["defer_loading"] = True
        sglang_tools = convert_tools(
            [tool, {"type": "function", "function": {"name": "other"}}]
        )
        original = [value.model_dump() for value in sglang_tools]
        selected = sglang_prepost_module._filter_template_tools(
            {"tool_choice": {"type": "function", "function": {"name": "lookup"}}},
            sglang_tools=sglang_tools,
            exclude_tools_when_tool_choice_none=True,
        )
        assert len(selected) == 1
        assert selected[0]["function"]["name"] == "lookup"
        assert "defer_loading" not in selected[0]
        assert "defer_loading" not in selected[0]["function"]
        assert selected[0]["function"]["parameters"] == tool["function"]["parameters"]
        assert [value.model_dump() for value in sglang_tools] == original
        for choice in ("auto", "required"):
            visible = sglang_prepost_module._filter_template_tools(
                {"tool_choice": choice},
                sglang_tools=sglang_tools,
                exclude_tools_when_tool_choice_none=True,
            )
            assert len(visible) == 2
            assert visible[0]["function"]["defer_loading"] is True

    def test_none_returns_none(self):
        assert convert_tools(None) is None

    def test_empty_list_returns_none(self):
        assert convert_tools([]) is None

    def test_single_tool(self):
        tools = [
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
        ]
        result = convert_tools(tools)
        assert len(result) == 1
        assert result[0].function.name == "get_weather"
        assert result[0].type == "function"

    def test_multiple_tools(self):
        tools = [
            {
                "type": "function",
                "function": {"name": "f1", "description": "d1", "parameters": {}},
            },
            {
                "type": "function",
                "function": {"name": "f2", "description": "d2", "parameters": {}},
            },
        ]
        result = convert_tools(tools)
        assert len(result) == 2
        assert result[0].function.name == "f1"
        assert result[1].function.name == "f2"

    def test_model_dump_roundtrip(self):
        """Converted tools can be model_dump()'d for chat templates."""
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "search",
                    "description": "Search",
                    "parameters": {
                        "type": "object",
                        "properties": {"q": {"type": "string"}},
                    },
                },
            }
        ]
        result = convert_tools(tools)
        dumped = result[0].model_dump()
        assert dumped["function"]["name"] == "search"
        assert "properties" in dumped["function"]["parameters"]

    def test_guidance_copy_leaves_out_patterns_the_backend_cannot_compile(self):
        parameters = {
            "type": "object",
            "properties": {"value": {"type": "string", "pattern": r"^(?!\s*$).+"}},
            "required": ["value"],
        }
        tools = [
            {
                "type": "function",
                "function": {"name": "record_value", "parameters": parameters},
            }
        ]

        guided = convert_tools(tools, structural_tag_schema="auto")

        assert guided[0].function.parameters == {
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "required": ["value"],
        }
        assert guided[0].function.strict is True
        # Prompt and parser copies keep the client's schema.
        assert convert_tools(tools)[0].function.parameters == parameters


# ---------------------------------------------------------------------------
# create_parsers
# ---------------------------------------------------------------------------


class _ByteTokenizer:
    """Decode each token as one byte to exercise split UTF-8 sequences."""

    def decode(self, token_ids, *, skip_special_tokens=False):
        del skip_special_tokens
        return bytes(token_ids).decode("utf-8", errors="replace")


def _assembled_tool_calls(delta):
    fragments = {}
    deltas = delta if isinstance(delta, list) else [delta]
    for call in (call for item in deltas for call in item.get("tool_calls") or []):
        target = fragments.setdefault(call["index"], {"name": [], "arguments": []})
        target["name"].append(call["function"].get("name") or "")
        target["arguments"].append(call["function"].get("arguments") or "")
    return {
        index: {field: "".join(parts) for field, parts in call.items()}
        for index, call in fragments.items()
    }


class TestCreateParsers:  # FRONTEND.2 — tool/reasoning parser dispatch
    """Test parser creation logic."""

    def test_no_parsers(self):
        tcp, rp = create_parsers(
            {}, tool_call_parser_name=None, reasoning_parser_name=None
        )
        assert tcp is None
        assert rp is None

    def test_reasoning_only(self):
        tcp, rp = create_parsers(
            {}, tool_call_parser_name=None, reasoning_parser_name="qwen3"
        )
        assert tcp is None
        assert rp is not None

    @pytest.mark.parametrize("force_reasoning", [False, True])
    def test_reasoning_for_required_tool_follows_effective_mode(self, force_reasoning):
        """Required tools parse reasoning only when the prompt enables it."""
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]
        tcp, rp = create_parsers(
            {"tools": tools, "tool_choice": "required"},
            tool_call_parser_name="qwen25",
            reasoning_parser_name="qwen3",
            force_reasoning=force_reasoning,
        )
        assert tcp is not None
        assert (rp is not None) is force_reasoning

    @pytest.mark.parametrize("force_reasoning", [False, True])
    def test_reasoning_for_named_tool_follows_effective_mode(self, force_reasoning):
        """Named tools parse reasoning only when the prompt enables it."""
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]
        tcp, rp = create_parsers(
            {
                "tools": tools,
                "tool_choice": {
                    "type": "function",
                    "function": {"name": "get_weather"},
                },
            },
            tool_call_parser_name="qwen25",
            reasoning_parser_name="qwen3",
            force_reasoning=force_reasoning,
        )
        assert tcp is not None
        assert (rp is not None) is force_reasoning

    def test_reasoning_active_when_tool_choice_auto(self):
        """Reasoning parser remains active for tool_choice=auto (no guided decoding)."""
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]
        tcp, rp = create_parsers(
            {"tools": tools, "tool_choice": "auto"},
            tool_call_parser_name="qwen25",
            reasoning_parser_name="qwen3",
        )
        assert tcp is not None
        assert rp is not None

    @pytest.mark.parametrize("tokenizer", [None, object()])
    def test_minimax_m3_dynamo_aliases_are_normalized_for_sglang(
        self, monkeypatch, tokenizer
    ):
        """Dynamo parser aliases should not leak into SGLang parser lookup."""

        # Test double: capture the parser name Dynamo passes to SGLang without
        # depending on SGLang's real parser implementation. Their signatures
        # also cover SGLang versions without checkpoint-tokenizer support.
        class FakeFunctionCallParser:
            def __init__(self, *, tools, tool_call_parser):
                self.tools = tools
                self.tool_call_parser = tool_call_parser

        class FakeReasoningParser:
            def __init__(self, *, model_type, stream_reasoning, force_reasoning):
                self.model_type = model_type
                self.stream_reasoning = stream_reasoning
                self.force_reasoning = force_reasoning

        monkeypatch.setattr(
            sglang_prepost_module,
            "FunctionCallParser",
            FakeFunctionCallParser,
        )
        monkeypatch.setattr(
            sglang_prepost_module,
            "ReasoningParser",
            FakeReasoningParser,
        )

        tcp, rp = create_parsers(
            {
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "parameters": {"type": "object", "properties": {}},
                        },
                    }
                ],
                "tool_choice": "auto",
            },
            tool_call_parser_name="minimax-m3-nom",
            reasoning_parser_name="minimax_m3",
            tokenizer=tokenizer,
        )

        assert tcp.tool_call_parser == "minimax-m3"
        assert rp.model_type == "minimax-m3"

    @pytest.mark.parametrize(
        (
            "request_payload",
            "tool_call_parser_name",
            "force_reasoning",
            "guided_decoding",
            "expected_active",
        ),
        [
            (
                {
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "parameters": {"type": "object", "properties": {}},
                            },
                        }
                    ],
                    "tool_choice": "auto",
                },
                "muse",
                False,
                None,
                True,
            ),
            (
                {
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "parameters": {"type": "object", "properties": {}},
                            },
                        }
                    ],
                    "tool_choice": "auto",
                },
                "qwen",
                False,
                None,
                False,
            ),
            (
                {
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "parameters": {"type": "object", "properties": {}},
                            },
                        }
                    ],
                    "tool_choice": "required",
                },
                "kimi_k3",
                True,
                {"structural_tag": {"type": "structural_tag"}},
                False,
            ),
            (
                {
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "parameters": {"type": "object", "properties": {}},
                            },
                        }
                    ],
                    "tool_choice": "required",
                },
                "muse",
                True,
                {"json": {"type": "array", "items": {"type": "object"}}},
                False,
            ),
            (
                {
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "parameters": {"type": "object", "properties": {}},
                            },
                        }
                    ],
                    "tool_choice": "none",
                },
                "muse",
                False,
                None,
                False,
            ),
            ({}, "muse", False, None, False),
        ],
    )
    def test_tool_call_parser_active_forwarded_to_reasoning_parser(
        self,
        monkeypatch,
        request_payload,
        tool_call_parser_name,
        force_reasoning,
        guided_decoding,
        expected_active,
    ):
        class _RecordingReasoningParser:
            def __init__(
                self,
                *,
                model_type,
                stream_reasoning,
                force_reasoning,
                tool_call_parser_active=False,
            ):
                self.model_type = model_type
                self.stream_reasoning = stream_reasoning
                self.force_reasoning = force_reasoning
                self.tool_call_parser_active = tool_call_parser_active

        monkeypatch.setattr(
            sglang_prepost_module,
            "ReasoningParser",
            _RecordingReasoningParser,
        )

        _, rp = create_parsers(
            request_payload,
            tool_call_parser_name=tool_call_parser_name,
            reasoning_parser_name="muse",
            force_reasoning=force_reasoning,
            guided_decoding=guided_decoding,
        )
        assert rp is not None
        assert rp.tool_call_parser_active is expected_active

    @pytest.mark.parametrize("chunk_size", [None, 7])
    def test_muse_reasoning_and_tool_call_handoff(self, chunk_size):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ]
        raw = (
            " to=self<|message|>Need weather<|eom|>"
            "<|start|>assistant to=user<|message|>Checking Paris<|eom|>"
            "<|start|>assistant to=get_weather<|message|>"
            "<atem:function_calls>\n"
            '<atem:invoke name="get_weather">\n'
            '<atem:parameter name="city">Paris</atem:parameter>\n'
            "</atem:invoke>\n"
            "</atem:function_calls><|eom|>"
        )
        tcp, rp = create_parsers(
            {"tools": tools, "tool_choice": "auto"},
            tool_call_parser_name="muse",
            reasoning_parser_name="muse",
        )
        post = SglangStreamingPostProcessor(
            tokenizer=_ByteTokenizer(),
            tool_call_parser=tcp,
            reasoning_parser=rp,
        )
        token_ids = list(raw.encode("utf-8"))
        step = len(token_ids) if chunk_size is None else chunk_size

        deltas: list[dict] = []
        finish_reason = None

        for start in range(0, len(token_ids), step):
            batch = token_ids[start : start + step]
            is_last = start + step >= len(token_ids)
            choice = post.process_output(
                {"token_ids": batch, "finish_reason": "stop" if is_last else None}
            )
            if not choice:
                continue
            deltas.append(choice.get("delta", {}))
            if choice.get("finish_reason") is not None:
                finish_reason = choice["finish_reason"]

        content = "".join(delta.get("content") or "" for delta in deltas)
        reasoning = "".join(delta.get("reasoning_content") or "" for delta in deltas)
        tool_calls = _assembled_tool_calls(deltas)
        assert finish_reason == "tool_calls"
        assert reasoning == "Need weather"
        assert content == "Checking Paris"
        assert "<atem:function_calls>" not in content
        assert "<|start|>" not in content
        assert len(tool_calls) == 1
        assert tool_calls[0]["name"] == "get_weather"
        assert json.loads(tool_calls[0]["arguments"]) == {"city": "Paris"}

    @pytest.mark.parametrize(
        ("tool_choice", "tool_call_parser_name"),
        [("auto", "muse"), ("auto", "qwen"), ("none", "muse")],
    )
    def test_muse_plain_answer_has_no_channel_framing(
        self, tool_choice, tool_call_parser_name
    ):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]
        raw = (
            " to=self<|message|>Just answer<|eom|>"
            "<|start|>assistant to=user<|message|>Hello from Paris<|eom|>"
        )
        tcp, rp = create_parsers(
            {"tools": tools, "tool_choice": tool_choice},
            tool_call_parser_name=tool_call_parser_name,
            reasoning_parser_name="muse",
        )
        post = SglangStreamingPostProcessor(
            tokenizer=_ByteTokenizer(),
            tool_call_parser=tcp,
            reasoning_parser=rp,
        )
        choice = post.process_output(
            {"token_ids": list(raw.encode("utf-8")), "finish_reason": "stop"}
        )
        assert choice is not None
        assert choice["finish_reason"] == "stop"
        assert choice["delta"].get("tool_calls") is None
        assert choice["delta"]["reasoning_content"] == "Just answer"
        assert choice["delta"]["content"] == "Hello from Paris"


def test_normalize_sglang_parser_name_accepts_minimax_m3_aliases():
    assert _normalize_sglang_parser_name("minimax-m3") == "minimax-m3"
    assert _normalize_sglang_parser_name("minimax_m3") == "minimax-m3"
    assert _normalize_sglang_parser_name("minimax_m3_nom") == "minimax-m3"
    assert _normalize_sglang_parser_name("minimax-m3-nom") == "minimax-m3"
    assert _normalize_sglang_parser_name("kimi_k2") == "kimi_k2"
    assert _normalize_sglang_parser_name("kimi-k3") == "kimi_k3"
    assert _normalize_sglang_parser_name("gemma-4") == "gemma4"


def test_minimax_m3_force_reasoning_uses_thinking_mode():
    assert (
        resolve_request_force_reasoning(
            {"chat_template_kwargs": {}},
            "minimax_m3",
            template_default=False,
        )
        is True
    )
    assert (
        resolve_request_force_reasoning(
            {"chat_template_kwargs": {"thinking_mode": "disabled"}},
            "minimax-m3",
            template_default=True,
        )
        is False
    )


@pytest.mark.parametrize(
    ("request_data", "expected"),
    [
        ({}, False),
        ({"reasoning_effort": "none"}, False),
        ({"reasoning_effort": "high"}, True),
        ({"chat_template_kwargs": {"reasoning_effort": "medium"}}, True),
    ],
)
def test_mistral_force_reasoning_uses_reasoning_effort(request_data, expected):
    """Mistral follows SGLang's explicit non-none reasoning-effort rule."""
    assert (
        resolve_request_force_reasoning(request_data, "mistral", template_default=False)
        is expected
    )


@pytest.mark.parametrize("template_default", [False, True])
@pytest.mark.parametrize(
    ("request_data", "expected"),
    [
        ({}, True),
        ({"reasoning_effort": "high"}, True),
        ({"reasoning_effort": "none"}, False),
        ({"reasoning_effort": "no_think"}, False),
        ({"chat_template_kwargs": {"reasoning_effort": "none"}}, False),
        ({"chat_template_args": {"reasoning_effort": "no_think"}}, False),
        (
            {
                "reasoning_effort": "high",
                "chat_template_kwargs": {"reasoning_effort": "none"},
            },
            True,
        ),
    ],
)
def test_hunyuan_force_reasoning_uses_reasoning_effort(
    request_data, expected, template_default
):
    assert (
        resolve_request_force_reasoning(
            request_data, "hunyuan", template_default=template_default
        )
        is expected
    )


def _mistral_guided_request(tool_choice):
    return {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Check the weather."}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ],
        "tool_choice": tool_choice,
        "reasoning_effort": "high",
    }


def _qwen_guided_request_without_separation(tool_choice):
    request = _mistral_guided_request(tool_choice)
    request.pop("reasoning_effort")
    request["separate_reasoning"] = False
    return request


@pytest.mark.parametrize(
    "failure,from_stream",
    [
        ("unavailable", False),
        ("capacity", False),
        ("internal", False),
        (403, False),
        (404, True),
    ],
)
def test_routed_engine_rejection_keeps_its_semantic_error(
    tokenizer, failure, from_stream
):
    if failure == "unavailable":
        routed_error = WorkerUnavailable("prefill routing is still activating")
        expected = WorkerUnavailable
    elif failure == "capacity":
        routed_error = RoutedEngineError("worker pool at capacity")
        expected = RoutedEngineError
    elif failure == "internal":
        routed_error = RuntimeError("worker crashed")
        expected = Unknown
    else:
        with pytest.raises(RoutedEngineError) as backend:
            _raise_routed_http_error(failure, IMAGE_FETCH_ERROR_MESSAGES[failure])
        routed_error = backend.value
        expected = RoutedEngineError

    class RejectingRoutedEngine(FakeRoutedEngine):
        async def generate(self, preprocessed, **kwargs):
            if not from_stream:
                raise routed_error

            async def stream():
                raise routed_error
                yield  # pragma: no cover

            return stream()

    processor = SglangProcessor(
        tokenizer=tokenizer,
        routed_engine=RejectingRoutedEngine(),
        tool_call_parser_name="qwen25",
        reasoning_parser_name="qwen3",
        eos_token_ids=[tokenizer.eos_token_id],
    )
    request = {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Say hello."}],
        "max_tokens": 4,
    }

    async def collect():
        return [item async for item in processor.generator(request)]

    with pytest.raises(expected) as caught:
        asyncio.run(collect())
    if expected is not Unknown:
        assert caught.value is routed_error


@pytest.mark.parametrize(
    "tool_choice",
    [
        "required",
        {"type": "function", "function": {"name": "get_weather"}},
    ],
)
def test_mistral_high_effort_sets_reasoning_gate_inline(tokenizer, tool_choice):
    """Inline preprocessing enables SGLang's gate for required and named tools."""
    routed_engine = FakeRoutedEngine(items=[{"token_ids": [], "finish_reason": "stop"}])
    processor = SglangProcessor(
        tokenizer=tokenizer,
        routed_engine=routed_engine,
        tool_call_parser_name="qwen25",
        reasoning_parser_name="mistral",
        eos_token_ids=None,
    )

    async def collect():
        return [
            item
            async for item in processor.generator(_mistral_guided_request(tool_choice))
        ]

    asyncio.run(collect())
    assert routed_engine.requests[0]["require_reasoning"] is True


@pytest.mark.parametrize(
    "tool_choice",
    [
        "required",
        {"type": "function", "function": {"name": "get_weather"}},
    ],
)
def test_mistral_high_effort_sets_reasoning_gate_pool(
    tokenizer, tool_choice, monkeypatch
):
    """Pool-worker preprocessing enables the same required and named gates."""
    monkeypatch.setattr(sglang_processor_module, "_w_tokenizer", tokenizer)
    monkeypatch.setattr(sglang_processor_module, "_w_tool_call_parser_name", "qwen25")
    monkeypatch.setattr(sglang_processor_module, "_w_reasoning_parser_name", "mistral")
    monkeypatch.setattr(
        sglang_processor_module, "_w_exclude_tools_when_tool_choice_none", True
    )
    monkeypatch.setattr(sglang_processor_module, "_w_template_force_reasoning", False)

    result = _preprocess_worker(
        _mistral_guided_request(tool_choice), MODEL, eos_token_ids=None
    )
    assert result.force_reasoning is True
    assert result.dynamo_preproc["require_reasoning"] is True


@pytest.mark.parametrize(
    "tool_choice",
    [
        "required",
        {"type": "function", "function": {"name": "get_weather"}},
    ],
)
def test_qwen_separate_reasoning_false_keeps_generation_gate(tokenizer, tool_choice):
    """Response placement does not disable Qwen's guided reasoning gate."""
    request = _qwen_guided_request_without_separation(tool_choice)
    result = preprocess_chat_request(
        request,
        tokenizer=tokenizer,
        tool_call_parser_name="qwen25",
        reasoning_parser_name="qwen3",
    )

    assert result.force_reasoning is True
    assert result.reasoning_parser is not None
    assert _guided_output_requires_reasoning(request, result.force_reasoning)


@pytest.mark.parametrize(
    "tool_choice",
    [
        "required",
        {"type": "function", "function": {"name": "get_weather"}},
    ],
)
def test_qwen_separate_reasoning_false_sets_gate_inline(tokenizer, tool_choice):
    """Inline preprocessing preserves the gate when reasoning is displayed as content."""
    routed_engine = FakeRoutedEngine(items=[{"token_ids": [], "finish_reason": "stop"}])
    processor = SglangProcessor(
        tokenizer=tokenizer,
        routed_engine=routed_engine,
        tool_call_parser_name="qwen25",
        reasoning_parser_name="qwen3",
        eos_token_ids=None,
    )

    async def collect():
        return [
            item
            async for item in processor.generator(
                _qwen_guided_request_without_separation(tool_choice)
            )
        ]

    asyncio.run(collect())
    assert routed_engine.requests[0]["require_reasoning"] is True


@pytest.mark.parametrize(
    "tool_choice",
    [
        "required",
        {"type": "function", "function": {"name": "get_weather"}},
    ],
)
def test_qwen_separate_reasoning_false_sets_gate_pool(
    tokenizer, tool_choice, monkeypatch
):
    """Pool preprocessing keeps the boundary when reasoning is displayed as content."""
    monkeypatch.setattr(sglang_processor_module, "_w_tokenizer", tokenizer)
    monkeypatch.setattr(sglang_processor_module, "_w_tool_call_parser_name", "qwen25")
    monkeypatch.setattr(sglang_processor_module, "_w_reasoning_parser_name", "qwen3")
    monkeypatch.setattr(
        sglang_processor_module, "_w_exclude_tools_when_tool_choice_none", True
    )
    monkeypatch.setattr(sglang_processor_module, "_w_template_force_reasoning", False)

    result = _preprocess_worker(
        _qwen_guided_request_without_separation(tool_choice),
        MODEL,
        eos_token_ids=None,
    )
    assert result.force_reasoning is True
    assert result.dynamo_preproc["require_reasoning"] is True
    assert result.effective_reasoning_parser_name == "qwen3"


@pytest.mark.parametrize(
    ("tool_choice", "force_reasoning", "expected"),
    [
        ("required", True, True),
        ({"type": "function", "function": {"name": "get_weather"}}, True, True),
        ("auto", True, False),
        ("none", True, False),
        ("required", False, False),
    ],
)
def test_guided_tool_choice_requires_effective_reasoning(
    tool_choice, force_reasoning, expected
):
    """Only reasoning-enabled required or named tools activate the gate."""
    request = {"tool_choice": tool_choice}
    assert _guided_output_requires_reasoning(request, force_reasoning) is expected


@pytest.mark.core
def test_structured_response_requires_effective_reasoning():
    request = {"response_format": {"type": "json_schema"}}

    assert _guided_output_requires_reasoning(request, True, "deepseek-v4") is True
    assert _guided_output_requires_reasoning(request, False, "deepseek-v4") is False
    assert _guided_output_requires_reasoning(request, True, "gpt-oss") is False
    assert not _guided_output_requires_reasoning(
        {"response_format": {"type": "text"}}, True, "deepseek-v4"
    )


@pytest.mark.parametrize(
    ("request_fields", "force_reasoning", "expected"),
    [
        ({}, True, True),
        ({"response_format": {"type": "text"}}, True, True),
        # A structural_tag response_format keeps the gpt-oss exception.
        ({"response_format": {"type": "structural_tag"}}, True, False),
    ],
)
def test_auto_tool_structural_tag_requires_effective_reasoning(
    request_fields, force_reasoning, expected
):
    request = {"tool_choice": "auto", **request_fields}
    guided_decoding = {"structural_tag": {}}
    assert (
        _guided_output_requires_reasoning(
            request, force_reasoning, "gpt-oss", guided_decoding
        )
        is expected
    )


@pytest.mark.parametrize("thinking", [True, False])
def test_kimi_k3_auto_tool_sets_reasoning_gate_pool(thinking, monkeypatch):
    """Kimi K3's auto tool grammar forbids <|close|>think<|sep|>, so it must
    only apply after thinking ends."""

    class StubTokenizer:
        chat_template = "template"

        def apply_chat_template(self, messages, **kwargs):
            return [1, 2, 3]

    monkeypatch.setattr(sglang_processor_module, "_w_tokenizer", StubTokenizer())
    monkeypatch.setattr(sglang_processor_module, "_w_tool_call_parser_name", "kimi_k3")
    monkeypatch.setattr(sglang_processor_module, "_w_reasoning_parser_name", "kimi_k3")
    monkeypatch.setattr(
        sglang_processor_module, "_w_exclude_tools_when_tool_choice_none", True
    )
    monkeypatch.setattr(sglang_processor_module, "_w_template_force_reasoning", False)
    # Exercise enabled guidance independently of worker initialization or test order.
    monkeypatch.setattr(sglang_processor_module, "_w_structural_tag_mode", "on")
    monkeypatch.setattr(sglang_processor_module, "_w_structural_tag_scope", "always")
    monkeypatch.setattr(sglang_processor_module, "_w_structural_tag_schema", "auto")

    request = {
        "model": "moonshotai/Kimi-K3",
        "messages": [{"role": "user", "content": "Weather in San Francisco?"}],
        "chat_template_kwargs": {"thinking": thinking},
        "tool_choice": "auto",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ],
    }
    result = _preprocess_worker(request, MODEL, eos_token_ids=None)

    guided_decoding = result.dynamo_preproc["sampling_options"]["guided_decoding"]
    assert "structural_tag" in guided_decoding
    assert result.dynamo_preproc["require_reasoning"] is thinking


# A GLM-style template that ignores the thinking flags, so the prompt decides
# the reasoning state. Qwen3's tokenizer has GLM's <think>/</think> markers.
_GLM_PROMPT_TEMPLATE = (
    "{% for message in messages %}<|im_start|>{{ message.role }}\n"
    "{{ message.content }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{{ GENERATION }}"
    "{% endif %}"
)
_GLM_OPEN_GENERATION = "<think>\n"
_GLM_CLOSED_GENERATION = "<think>\n\n</think>\n\n"


def _glm_tokenizer(tokenizer, generation):
    """Use a template that ignores flags so the prompt decides reasoning state."""
    glm = copy.copy(tokenizer)
    glm.chat_template = _GLM_PROMPT_TEMPLATE.replace("{{ GENERATION }}", generation)
    return glm


def _glm_request(request_fields, chat_template_kwargs):
    """Build a guided request whose thinking flags may disagree with its prompt."""
    return {
        **_mistral_guided_request("auto"),
        "reasoning_effort": None,
        "chat_template_kwargs": chat_template_kwargs,
        **request_fields,
    }


_GLM_GUIDED_REQUESTS = [
    pytest.param({"response_format": {"type": "json_object"}}, id="json-object"),
    pytest.param({"tool_choice": "required"}, id="required-tool"),
]


# Mirrors glm_generation_reasoning_follows_rendered_prompt in preprocessor.rs.
@pytest.mark.parametrize(
    "trailing_whitespace",
    ["", "\n " * 64, "\u2003" * 64],
    ids=["short-tail", "long-tail", "multibyte-whitespace"],
)
@pytest.mark.parametrize("requested", [False, True])
@pytest.mark.parametrize("prompt_open", [True, False], ids=["open", "closed"])
@pytest.mark.parametrize("request_fields", _GLM_GUIDED_REQUESTS)
def test_glm_reasoning_gate_follows_rendered_prompt(
    tokenizer, request_fields, prompt_open, requested, trailing_whitespace
):
    """A template that ignores thinking flags must still set the reasoning gate."""
    glm_tokenizer = _glm_tokenizer(
        tokenizer,
        (_GLM_OPEN_GENERATION if prompt_open else _GLM_CLOSED_GENERATION)
        + trailing_whitespace,
    )
    request = _glm_request(request_fields, {"enable_thinking": requested})

    result = preprocess_chat_request(
        request,
        tokenizer=glm_tokenizer,
        tool_call_parser_name="glm45",
        reasoning_parser_name="glm45",
    )

    assert result.force_reasoning is prompt_open
    assert (
        _guided_output_requires_reasoning(
            request, result.force_reasoning, "glm45", result.guided_decoding
        )
        is prompt_open
    )
    if request_fields.get("tool_choice") == "required":
        assert (result.reasoning_parser is not None) is prompt_open
    assert result.request["chat_template_kwargs"] == {"enable_thinking": requested}


@pytest.mark.parametrize(
    ("generation", "requested"),
    [(_GLM_OPEN_GENERATION, False), (_GLM_CLOSED_GENERATION, True)],
    ids=["open-flag-false", "closed-flag-true"],
)
@pytest.mark.parametrize("request_fields", _GLM_GUIDED_REQUESTS)
def test_glm_rendered_prompt_sets_reasoning_gate_inline(
    tokenizer, request_fields, generation, requested
):
    """The inline processor must send the rendered reasoning state to the worker."""
    routed_engine = FakeRoutedEngine(items=[{"token_ids": [], "finish_reason": "stop"}])
    processor = SglangProcessor(
        tokenizer=_glm_tokenizer(tokenizer, generation),
        routed_engine=routed_engine,
        tool_call_parser_name="glm45",
        reasoning_parser_name="glm45",
        eos_token_ids=None,
    )
    request = _glm_request(request_fields, {"enable_thinking": requested})

    async def collect():
        return [item async for item in processor.generator(request)]

    asyncio.run(collect())
    assert routed_engine.requests[0]["require_reasoning"] is (not requested)


@pytest.mark.parametrize(
    ("generation", "requested"),
    [(_GLM_OPEN_GENERATION, False), (_GLM_CLOSED_GENERATION, True)],
    ids=["open-flag-false", "closed-flag-true"],
)
@pytest.mark.parametrize("request_fields", _GLM_GUIDED_REQUESTS)
def test_glm_rendered_prompt_sets_reasoning_gate_pool(
    tokenizer, request_fields, generation, requested, monkeypatch
):
    """Pool preprocessing must use the same rendered reasoning state as inline."""
    monkeypatch.setattr(
        sglang_processor_module, "_w_tokenizer", _glm_tokenizer(tokenizer, generation)
    )
    monkeypatch.setattr(sglang_processor_module, "_w_tool_call_parser_name", "glm45")
    monkeypatch.setattr(sglang_processor_module, "_w_reasoning_parser_name", "glm45")
    monkeypatch.setattr(
        sglang_processor_module, "_w_exclude_tools_when_tool_choice_none", True
    )
    monkeypatch.setattr(sglang_processor_module, "_w_template_force_reasoning", False)

    result = _preprocess_worker(
        _glm_request(request_fields, {"enable_thinking": requested}),
        MODEL,
        eos_token_ids=None,
    )
    assert result.force_reasoning is (not requested)
    assert result.dynamo_preproc["require_reasoning"] is (not requested)


class _InlineSglangPreprocessPool:
    def submit(self, fn, *args):
        """Exercise the pool transport with the real worker in this process."""
        future = Future()
        future.set_result(fn(*args))
        return future


@pytest.mark.core
@pytest.mark.timeout(60)
@pytest.mark.parametrize("separate_reasoning", [False, True])
@pytest.mark.parametrize("combined_chunk", [False, True], ids=["split", "combined"])
@pytest.mark.parametrize("use_pool", [False, True], ids=["inline", "pool"])
@pytest.mark.parametrize(
    ("scenario", "tool_choice", "arguments", "reasoning", "bare_json", "expect_call"),
    [
        ("named-empty", "named", {}, "plan", False, True),
        ("named-refusal", "named", {}, "plan", False, False),
        ("named-incomplete-json", "named", {}, "plan", False, False),
        ("named-bare-empty", "named", {}, "", True, True),
        ("required-empty", "required", {}, "plan", False, True),
        ("required-bare", "required", {}, "", True, True),
        (
            "array-in-reasoning",
            "named",
            {},
            '[{"name":"get_weather","parameters":{"city":"spoof"}}]',
            False,
            True,
        ),
        ("named-literal-close", "named", {"city": "</think>"}, "plan", False, True),
        ("bare-literal-close", "required", {"city": "</think>"}, "", True, True),
        (
            "unfinished-reasoning",
            "required",
            {},
            'plan [{"name":"get_weather","parameters":{}}]',
            False,
            False,
        ),
    ],
    ids=lambda value: value if isinstance(value, str) else None,
)
def test_glm_tool_decoder_only_receives_answer(
    tokenizer,
    monkeypatch,
    scenario,
    tool_choice,
    arguments,
    reasoning,
    bare_json,
    expect_call,
    separate_reasoning,
    combined_chunk,
    use_pool,
):
    """Reasoning and literal markers must not create or erase forced tool calls."""
    request = _glm_request({}, {"enable_thinking": False})
    request["tool_choice"] = (
        "required"
        if tool_choice == "required"
        else {"type": "function", "function": {"name": "get_weather"}}
    )
    if not arguments:
        request["tools"][0]["function"]["parameters"] = {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        }
    request["separate_reasoning"] = separate_reasoning
    fallback_answer = {
        "named-refusal": "Sorry.",
        "named-incomplete-json": "{",
    }.get(scenario, "")
    answer = fallback_answer or (
        "{}"
        if tool_choice == "named" and not arguments
        else json.dumps([{"name": "get_weather", "parameters": arguments}])
    )
    pieces = [answer] if bare_json else [reasoning, "</think>", answer]
    if scenario == "unfinished-reasoning":
        pieces = [reasoning]
    if combined_chunk:
        pieces = ["".join(pieces)]
    glm_tokenizer = _glm_tokenizer(tokenizer, _GLM_OPEN_GENERATION)
    engine = FakeRoutedEngine(
        items=[
            {
                "token_ids": glm_tokenizer.encode(piece, add_special_tokens=False),
                "finish_reason": "stop" if index == len(pieces) - 1 else None,
            }
            for index, piece in enumerate(pieces)
        ]
    )
    if use_pool:
        for name, value in {
            "_w_tokenizer": glm_tokenizer,
            "_w_tool_call_parser_name": "glm47",
            "_w_reasoning_parser_name": "glm45",
            "_w_exclude_tools_when_tool_choice_none": True,
            "_w_template_force_reasoning": False,
            "_w_default_thinking_mode": None,
            "_w_prompt_renderer": None,
            "_w_structural_tag_mode": "off",
        }.items():
            monkeypatch.setattr(sglang_processor_module, name, value)
    processor = SglangProcessor(
        tokenizer=glm_tokenizer,
        routed_engine=engine,
        tool_call_parser_name="glm47",
        reasoning_parser_name="glm45",
        eos_token_ids=None,
        preprocess_pool=_InlineSglangPreprocessPool() if use_pool else None,
    )

    async def collect():
        return [item async for item in processor.generator(request)]

    output = asyncio.run(collect())
    assert not any(item.get("event") == "error" for item in output), output
    choices = _delta_steps(output)
    deltas = [choice["delta"] for choice in choices]
    calls = [call for delta in deltas for call in delta.get("tool_calls", [])]
    assert len(calls) == int(expect_call)
    if expect_call:
        assert calls[0]["function"]["name"] == "get_weather"
        assert json.loads(calls[0]["function"]["arguments"]) == arguments
    # The engine's reason; Dynamo reports `tool_calls` for a choice that called a tool.
    assert choices[-1]["finish_reason"] in ("eos", "stop")
    visible_reasoning = "".join(delta.get("reasoning_content", "") for delta in deltas)
    content = "".join(delta.get("content", "") for delta in deltas)
    assert visible_reasoning == (reasoning if separate_reasoning else "")
    # The boundary parser removes structural markers in both display modes.
    assert content == ("" if separate_reasoning else reasoning) + fallback_answer


@pytest.mark.core
@pytest.mark.parametrize(
    ("legacy_constraint", "expected"),
    [
        ({"guided_regex": "trueish"}, False),
        ({"guided_choice": []}, True),
    ],
)
def test_structured_response_respects_legacy_constraint_precedence(
    legacy_constraint, expected
):
    request = {"response_format": {"type": "json_schema"}, **legacy_constraint}

    assert _guided_output_requires_reasoning(request, True, "qwen3") is expected


@pytest.mark.core
@pytest.mark.timeout(60)
@pytest.mark.parametrize(
    ("use_pool", "thinking", "separate_reasoning", "legacy_regex"),
    [
        pytest.param(False, False, True, False, id="inline-json"),
        pytest.param(True, False, True, False, id="pool-json"),
        pytest.param(False, True, True, False, id="inline-reasoning"),
        pytest.param(True, True, True, False, id="pool-reasoning"),
        pytest.param(False, True, False, False, id="separation-disabled"),
        pytest.param(False, True, True, True, id="legacy-regex"),
    ],
)
def test_structured_response_content_and_reasoning_gate(
    tokenizer, monkeypatch, use_pool, thinking, separate_reasoning, legacy_regex
):
    response_format = {
        "type": "json_schema",
        "json_schema": {
            "name": "answer",
            "schema": {
                "type": "object",
                "properties": {"answer": {"type": "integer"}},
                "required": ["answer"],
            },
        },
    }
    request = {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Return answer 42 as JSON."}],
        "response_format": response_format,
        "tools": [parity_tool()],
        "chat_template_kwargs": {"enable_thinking": thinking},
        "separate_reasoning": separate_reasoning,
        "logprobs": True,
    }
    if legacy_regex:
        request["guided_regex"] = ".*"
    answer = '{"answer":42}'
    if not thinking:
        # Parser markers inside JSON strings are data, including special tokens.
        answer = json.dumps(
            {
                "answer": 42,
                "literal": "<think>x</think><tool_call>x</tool_call><|im_end|>",
            }
        )
    text = f"<think>Plan.</think>{answer}" if thinking else answer
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    batches = [token_ids[offset : offset + 3] for offset in range(0, len(token_ids), 3)]
    routed_engine = FakeRoutedEngine(
        items=[
            {"token_ids": batch, "log_probs": [-0.25] * len(batch)} for batch in batches
        ]
        + [{"token_ids": [tokenizer.eos_token_id], "finish_reason": "stop"}]
    )

    class InlinePreprocessPool:
        # Keep the real worker and pool generator path without spawning processes.
        def submit(self, fn, *args):
            future = Future()
            future.set_result(fn(*args))
            return future

    if use_pool:
        monkeypatch.setattr(sglang_processor_module, "_w_tokenizer", tokenizer)
        monkeypatch.setattr(
            sglang_processor_module, "_w_tool_call_parser_name", "qwen25"
        )
        monkeypatch.setattr(
            sglang_processor_module, "_w_reasoning_parser_name", "qwen3"
        )
        monkeypatch.setattr(
            sglang_processor_module, "_w_exclude_tools_when_tool_choice_none", True
        )
        monkeypatch.setattr(
            sglang_processor_module, "_w_template_force_reasoning", False
        )
        monkeypatch.setattr(sglang_processor_module, "_w_default_thinking_mode", None)
    processor = SglangProcessor(
        tokenizer=tokenizer,
        routed_engine=routed_engine,
        tool_call_parser_name="qwen25",
        reasoning_parser_name="qwen3",
        eos_token_ids=[tokenizer.eos_token_id],
        preprocess_pool=InlinePreprocessPool() if use_pool else None,
    )

    async def collect():
        return [item async for item in processor.generator(request)]

    choices = _delta_steps(asyncio.run(collect()))
    deltas = [choice["delta"] for choice in choices]
    assert "".join(delta.get("content", "") for delta in deltas) == (
        answer if separate_reasoning else text
    )
    assert "".join(delta.get("reasoning_content", "") for delta in deltas) == (
        "Plan." if thinking and separate_reasoning else ""
    )
    assert not any(delta.get("tool_calls") for delta in deltas)
    assert choices[-1]["finish_reason"] == "stop"
    assert (
        "".join(
            entry["token"]
            for choice in choices
            for entry in (choice.get("logprobs") or {}).get("content", [])
        )
        == text
    )
    assert len(routed_engine.requests) == 1
    assert routed_engine.requests[0]["require_reasoning"] is (
        thinking and not legacy_regex
    )
    if legacy_regex:
        assert routed_engine.requests[0]["sampling_options"]["guided_decoding"] == {
            "regex": ".*"
        }
    else:
        assert routed_engine.requests[0]["sampling_options"]["guided_decoding"] == {
            "json": response_format["json_schema"]["schema"]
        }


@pytest.mark.core
@pytest.mark.timeout(60)
@pytest.mark.parametrize(
    "use_pool,separate_reasoning,budget",
    [(False, True, 16), (False, False, 0), (True, True, 0), (True, False, 16)],
)
def test_gpt_oss_budget_uses_harmony_reasoning_without_think_template(
    tokenizer, monkeypatch, use_pool, separate_reasoning, budget
):
    tokenizer = copy.deepcopy(tokenizer)
    tokenizer.chat_template = "{{ messages[0]['content'] }}"
    request = {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Return a short answer."}],
        "thinking_token_budget": budget,
        "separate_reasoning": separate_reasoning,
    }
    if use_pool:
        for name, value in {
            "_w_tokenizer": tokenizer,
            "_w_reasoning_parser_name": "gpt-oss",
            "_w_tool_call_parser_name": None,
            "_w_template_force_reasoning": False,
            "_w_default_thinking_mode": None,
        }.items():
            monkeypatch.setattr(sglang_processor_module, name, value)
        result = _preprocess_worker(request, MODEL, None).dynamo_preproc
    else:
        pre = preprocess_chat_request(
            request,
            tokenizer=tokenizer,
            tool_call_parser_name=None,
            reasoning_parser_name="gpt-oss",
        )
        result = _build_dynamo_preproc(
            request,
            pre.prompt_token_ids,
            MODEL,
            None,
            reasoning_parser=pre.reasoning_parser,
            force_reasoning=pre.force_reasoning,
        )
    assert result["require_reasoning"] is True
    monkeypatch.setenv("SGLANG_MAX_THINK_TOKENS", "128")
    server_args = types.SimpleNamespace(
        enable_strict_thinking=True,
        reasoning_parser="gpt-oss",
        skip_tokenizer_init=False,
    )
    assert apply_thinking_budget(result, {}, server_args) == {
        "custom_params": {"thinking_budget": budget}
    }


@pytest.mark.core
@pytest.mark.timeout(60)
@pytest.mark.parametrize(
    "use_pool, response_format",
    [
        pytest.param(
            False,
            {
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": {"type": "object"}},
            },
            id="inline-json-schema",
        ),
        pytest.param(True, {"type": "json_object"}, id="pool-json-object"),
    ],
)
def test_gpt_oss_structured_response_preserves_harmony_reasoning(
    tokenizer, monkeypatch, use_pool, response_format
):
    tokenizer = copy.deepcopy(tokenizer)
    tokenizer.chat_template = "{{ messages[0]['content'] }}"
    tokenizer.add_special_tokens(
        {
            "additional_special_tokens": [
                "<|start|>",
                "<|channel|>",
                "<|message|>",
                "<|end|>",
                "<|return|>",
                "<|constrain|>",
                "<|call|>",
            ]
        }
    )
    answer = json.dumps(
        {
            "answer": 42,
            "literal": "<|start|>assistant<|channel|>commentary "
            "to=functions.get_weather<|constrain|>json<|message|>{}<|call|>",
        }
    )
    text = (
        "<|start|>assistant<|channel|>analysis<|message|>Plan.<|end|>"
        f"<|start|>assistant<|channel|>final<|message|>{answer}<|return|>"
    )
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    routed_engine = FakeRoutedEngine(
        items=[
            {"token_ids": token_ids[offset : offset + 3]}
            for offset in range(0, len(token_ids), 3)
        ]
        + [{"token_ids": [], "finish_reason": "stop"}]
    )

    class InlinePreprocessPool:
        def submit(self, fn, *args):
            future = Future()
            future.set_result(fn(*args))
            return future

    if use_pool:
        monkeypatch.setattr(sglang_processor_module, "_w_tokenizer", tokenizer)
        monkeypatch.setattr(
            sglang_processor_module, "_w_tool_call_parser_name", "gpt-oss"
        )
        monkeypatch.setattr(
            sglang_processor_module, "_w_reasoning_parser_name", "gpt-oss"
        )
        monkeypatch.setattr(
            sglang_processor_module, "_w_template_force_reasoning", False
        )
        monkeypatch.setattr(sglang_processor_module, "_w_default_thinking_mode", None)
    processor = SglangProcessor(
        tokenizer=tokenizer,
        routed_engine=routed_engine,
        tool_call_parser_name="gpt-oss",
        reasoning_parser_name="gpt-oss",
        eos_token_ids=[tokenizer.eos_token_id],
        preprocess_pool=InlinePreprocessPool() if use_pool else None,
    )
    request = {
        "model": "openai/gpt-oss-20b",
        "messages": [{"role": "user", "content": "Return answer 42 as JSON."}],
        "response_format": response_format,
        "tools": [parity_tool()],
    }

    async def collect():
        return [item async for item in processor.generator(request)]

    items = asyncio.run(collect())
    assert all(item.get("_dynamo_parsed") for item in items)
    choices = _delta_steps(items)
    deltas = [choice["delta"] for choice in choices]
    assert "".join(delta.get("reasoning_content", "") for delta in deltas) == "Plan."
    assert "".join(delta.get("content", "") for delta in deltas) == answer
    assert not any(delta.get("tool_calls") for delta in deltas)
    assert choices[-1]["finish_reason"] == "stop"
    assert len(routed_engine.requests) == 1
    assert routed_engine.requests[0]["require_reasoning"] is False
    assert routed_engine.requests[0]["sampling_options"]["guided_decoding"] == {
        "json": {"type": "object"}
    }


class _CapturingReasoningParser:
    def __init__(self, *, model_type, stream_reasoning, force_reasoning):
        self.model_type = model_type
        self.stream_reasoning = stream_reasoning
        self.force_reasoning = force_reasoning


def test_minimax_m3_openai_disabled_thinking_sets_thinking_mode(monkeypatch):
    """`thinking:false`, `{"type":"disabled"}` and `reasoning_effort:none` all
    arrive here as the same resolved kwargs, so one case covers them."""
    monkeypatch.setattr(
        sglang_prepost_module,
        "ReasoningParser",
        _CapturingReasoningParser,
    )

    request = {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Hello"}],
        "chat_template_args": RESOLVED_DISABLED,
    }

    class CapturingTokenizer:
        chat_template = "template"

        def apply_chat_template(self, messages, **kwargs):
            return [1, 2, 3]

    result = preprocess_chat_request(
        request,
        tokenizer=CapturingTokenizer(),
        tool_call_parser_name=None,
        reasoning_parser_name="minimax_m3",
    )

    assert result.request["chat_template_kwargs"]["thinking"] is False
    assert result.request["chat_template_kwargs"]["enable_thinking"] is False
    assert result.request["chat_template_kwargs"]["thinking_mode"] == "disabled"
    assert result.force_reasoning is False
    assert result.reasoning_parser.model_type == "minimax-m3"
    assert result.reasoning_parser.force_reasoning is False


def test_minimax_m3_reasoning_effort_none_keeps_explicit_thinking_mode(monkeypatch):
    monkeypatch.setattr(
        sglang_prepost_module,
        "ReasoningParser",
        _CapturingReasoningParser,
    )

    request = {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Hello"}],
        "chat_template_kwargs": {"thinking_mode": "enabled"},
        "reasoning_effort": "none",
    }

    class CapturingTokenizer:
        chat_template = "template"

        def apply_chat_template(self, messages, **kwargs):
            return [1, 2, 3]

    result = preprocess_chat_request(
        request,
        tokenizer=CapturingTokenizer(),
        tool_call_parser_name=None,
        reasoning_parser_name="minimax-m3",
    )

    assert result.request["chat_template_kwargs"]["thinking_mode"] == "enabled"
    assert result.force_reasoning is True
    assert result.reasoning_parser.model_type == "minimax-m3"
    assert result.reasoning_parser.force_reasoning is True


class TestBuildResponseFormatGuidedDecoding:
    def test_json_schema_builds_guided_decoding(self):
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "city_result",
                "schema": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }

        guided = build_response_format_guided_decoding(
            {"model": "test", "response_format": response_format}
        )

        assert guided == {
            "json": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            }
        }

    def test_top_level_schema_builds_guided_decoding(self):
        schema = {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "strict": {"type": "boolean", "default": True},
            },
            "required": ["city"],
        }

        guided = build_response_format_guided_decoding(
            {
                "model": "test",
                "response_format": {"type": "json_schema", "schema": schema},
            }
        )

        assert guided == {
            "json": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            }
        }
        assert "strict" in schema["properties"]

    def test_json_schema_requires_schema(self):
        with pytest.raises(
            PreprocessError,
            match="schema is required for json_schema response format request",
        ):
            build_response_format_guided_decoding(
                {"model": "test", "response_format": {"type": "json_schema"}}
            )

    def test_json_object_builds_guided_decoding(self):
        assert build_response_format_guided_decoding(
            {"model": "test", "response_format": {"type": "json_object"}}
        ) == {"json": {"type": "object"}}

    def test_structural_tag_builds_guided_decoding(self):
        response_format = {
            "type": "structural_tag",
            "structures": [
                {
                    "begin": "<json>",
                    "schema": {"type": "object"},
                    "end": "</json>",
                }
            ],
            "triggers": ["<json>"],
        }

        assert build_response_format_guided_decoding(
            {"model": "test", "response_format": response_format}
        ) == {"structural_tag": response_format}


@pytest.mark.core
@pytest.mark.timeout(60)
@pytest.mark.parametrize("use_pool", [False, True], ids=["inline", "pool"])
@pytest.mark.parametrize(
    "tool_choice",
    [
        pytest.param("required", id="required"),
        pytest.param(
            {"type": "function", "function": {"name": "get_weather"}}, id="named"
        ),
    ],
)
def test_forced_structural_tag_returns_tool_call(
    tokenizer, monkeypatch, use_pool, tool_choice
):
    """Native forced-tool guidance must be decoded into an API tool call."""
    request = {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Weather in Paris?"}],
        "chat_template_kwargs": {"enable_thinking": False},
        "stream": True,
        "tool_choice": tool_choice,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ],
    }
    native_call = (
        "<tool_call>\n<function=get_weather>\n"
        "<parameter=city>\nParis\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    engine = FakeRoutedEngine(
        items=[{"token_ids": tokenizer.encode(native_call), "finish_reason": "stop"}]
    )

    if use_pool:
        # Exercise the real worker and parser reconstruction without a subprocess.
        monkeypatch.setattr(sglang_processor_module, "_w_tokenizer", tokenizer)
        monkeypatch.setattr(
            sglang_processor_module, "_w_tool_call_parser_name", "qwen3_coder"
        )
        monkeypatch.setattr(sglang_processor_module, "_w_reasoning_parser_name", None)
        monkeypatch.setattr(
            sglang_processor_module, "_w_exclude_tools_when_tool_choice_none", True
        )
        monkeypatch.setattr(
            sglang_processor_module, "_w_template_force_reasoning", False
        )
        monkeypatch.setattr(sglang_processor_module, "_w_default_thinking_mode", None)
        monkeypatch.setattr(sglang_processor_module, "_w_structural_tag_mode", "on")
        monkeypatch.setattr(
            sglang_processor_module, "_w_structural_tag_scope", "always"
        )
        monkeypatch.setattr(sglang_processor_module, "_w_structural_tag_schema", "auto")

    with ThreadPoolExecutor(max_workers=1) if use_pool else nullcontext() as pool:
        processor = SglangProcessor(
            tokenizer=tokenizer,
            routed_engine=engine,
            tool_call_parser_name="qwen3_coder",
            reasoning_parser_name=None,
            eos_token_ids=None,
            preprocess_pool=pool,
            preprocess_workers=1 if use_pool else 0,
            structural_tag_mode="on",
            structural_tag_scope="always",
        )

        async def collect():
            return [item async for item in processor.generator(request)]

        output = asyncio.run(collect())

    # Check the actual installed guidance, not just the requested policy.
    assert "structural_tag" in engine.requests[0]["sampling_options"]["guided_decoding"]
    choices = _delta_steps(output)
    calls = [
        call for choice in choices for call in choice["delta"].get("tool_calls", [])
    ]
    assert calls, output
    assert {call["index"] for call in calls} == {0}
    assert [
        call["function"]["name"] for call in calls if call["function"].get("name")
    ] == ["get_weather"]
    assert json.loads(
        "".join(call["function"].get("arguments", "") for call in calls)
    ) == {"city": "Paris"}
    assert not any(choice["delta"].get("content") for choice in choices)
    # The engine's reason; Dynamo reports `tool_calls` for a choice that called a tool.
    assert choices[-1]["finish_reason"] in ("eos", "stop")


@pytest.mark.core
@pytest.mark.timeout(60)
@pytest.mark.parametrize("tool_choice", ["auto", "required", "named"])
@pytest.mark.parametrize("thinking", [False, True], ids=["chat", "thinking"])
def test_tool_structural_tag_enforced_after_one_reasoning_boundary(
    tokenizer, tool_grammar_compiler, tool_choice, thinking
):
    """The backend consumes reasoning; the inner grammar must enforce tools next."""
    request = {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Weather in Paris?"}],
        "tools": [parity_tool()],
        "tool_choice": tool_choice_value(tool_choice),
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    pre = preprocess_chat_request(
        request,
        tokenizer=tokenizer,
        tool_call_parser_name="qwen3_coder",
        reasoning_parser_name="qwen3",
        structural_tag_mode="on",
        structural_tag_scope="always",
    )
    assert pre.force_reasoning is thinking
    require_reasoning = _guided_output_requires_reasoning(
        request, pre.force_reasoning, "qwen3", pre.guided_decoding
    )
    assert require_reasoning is thinking
    assert pre.guided_decoding is not None
    compiled = tool_grammar_compiler.compile_structural_tag(
        pre.guided_decoding["structural_tag"]
    )

    def grammar_after_reasoning():
        inner = XGrammarGrammar(
            matcher=xgr.GrammarMatcher(compiled),
            vocab_size=compiled.tokenizer_info.vocab_size,
            ctx=compiled,
            override_stop_tokens=None,
        )
        grammar = ReasonerGrammarObject(
            inner, think_end_ids=tokenizer.encode("</think>", add_special_tokens=False)
        )
        grammar.maybe_init_reasoning(require_reasoning)
        if thinking:
            for token in tokenizer.encode(
                "I should check the weather.</think>", add_special_tokens=False
            ):
                grammar.accept_token(token)
            # The wrapper consumes the prefix, including the end marker.
            assert inner.accepted_tokens == []
        return grammar

    native_call = (
        "<tool_call>\n<function=get_weather>\n"
        "<parameter=city>\nParis\n</parameter>\n"
        "</function>\n</tool_call>"
    )
    grammar = grammar_after_reasoning()
    for token in tokenizer.encode(native_call, add_special_tokens=False):
        grammar.accept_token(token)
    grammar.accept_token(tokenizer.eos_token_id)
    assert grammar.is_terminated()

    # A second reasoning prefix must not leave an undeclared tool unconstrained.
    grammar = grammar_after_reasoning()
    unknown_call = native_call.replace("get_weather", "undeclared_tool")
    with pytest.raises(ValueError, match="Tokens not accepted"):
        for token in tokenizer.encode(unknown_call, add_special_tokens=False):
            grammar.accept_token(token)


@pytest.mark.core
@pytest.mark.timeout(60)
@pytest.mark.filterwarnings(
    "ignore:max_rollback_tokens is deprecated.*:DeprecationWarning"
)
@pytest.mark.parametrize("parser_name", ["qwen25", "qwen3_coder"])
@pytest.mark.parametrize("tool_choice", ["auto", "required", "named"])
@pytest.mark.parametrize("parallel", [True, False])
def test_structural_tag_respects_named_tool_choice(
    tokenizer, tool_grammar_backend, parser_name, tool_choice, parallel
):
    """A named choice excludes other declared tools, including legacy tags."""
    raw_tools = [parity_tool(), parity_tool()]
    raw_tools[1]["function"]["name"] = "get_forecast"
    request = {
        "tools": raw_tools,
        "parallel_tool_calls": parallel,
        "tool_choice": (
            {"type": "function", "function": {"name": "get_forecast"}}
            if tool_choice == "named"
            else tool_choice
        ),
    }
    guided = build_tool_call_guided_decoding(
        request,
        tool_call_parser_name=parser_name,
        sglang_tools=convert_tools(raw_tools),
        structural_tag_mode="on",
        structural_tag_scope="always",
    )
    assert guided is not None
    grammar = tool_grammar_backend.dispatch_structural_tag(
        json.dumps(guided["structural_tag"])
    )
    assert isinstance(grammar, XGrammarGrammar)

    def call_for(name):
        if parser_name == "qwen25":
            call = (
                '<tool_call>\n{"name":"' + name + '", "arguments":'
                '{"city":"Paris"}}\n</tool_call>'
            )
        else:
            call = (
                f"<tool_call>\n<function={name}>\n"
                "<parameter=city>\nParis\n</parameter>\n"
                "</function>\n</tool_call>"
            )
        return call

    assert grammar.copy().matcher.accept_token(tokenizer.eos_token_id) is (
        tool_choice == "auto"
    )
    call = call_for("get_forecast")
    single = grammar.copy().matcher
    assert single.accept_string(call)
    assert single.accept_token(tokenizer.eos_token_id)
    assert grammar.copy().matcher.accept_string(call_for("get_weather")) is (
        tool_choice != "named"
    )
    missing_argument = (
        call.replace('{"city":"Paris"}', "{}")
        if parser_name == "qwen25"
        else call.replace("<parameter=city>\nParis\n</parameter>\n", "")
    )
    assert not grammar.copy().matcher.accept_string(missing_argument)
    double = grammar.copy().matcher
    # Qwen JSON uses a legacy repeatable tag, even for a named choice.
    # Qwen XML's named-choice format always describes one call.
    expect_parallel = parallel and (parser_name == "qwen25" or tool_choice != "named")
    assert double.accept_string(call + "\n" + call) is expect_parallel
    if expect_parallel:
        assert double.accept_token(tokenizer.eos_token_id)
    assert [tool["function"]["name"] for tool in raw_tools] == [
        "get_weather",
        "get_forecast",
    ]


_QWEN25_SEARCH_CALL_HEAD = '<tool_call>\n{"name":"search_web", "arguments":'
_QWEN25_SEARCH_CALL = (
    _QWEN25_SEARCH_CALL_HEAD + '{"query":"population of Tokyo"}}\n</tool_call>'
)


@pytest.mark.core
@pytest.mark.timeout(60)
@pytest.mark.filterwarnings(
    "ignore:max_rollback_tokens is deprecated.*:DeprecationWarning"
)
@pytest.mark.parametrize(
    "output",
    [
        # Engine outputs that reached clients of the chained tool-use e2e test.
        _QWEN25_SEARCH_CALL + "\n" + _QWEN25_SEARCH_CALL,
        _QWEN25_SEARCH_CALL + "\n<think>\nOkay, the user wants",
        _QWEN25_SEARCH_CALL_HEAD + '[{"query": "population of Tokyo"}]}\n</tool_call>',
        _QWEN25_SEARCH_CALL_HEAD
        + '"{\\"query\\": \\"population of Tokyo\\"}"}\n</tool_call>',
    ],
    ids=["second_call", "think_after_call", "list_arguments", "string_arguments"],
)
def test_named_single_call_structural_tag_enforced_by_backend(
    tokenizer, tool_grammar_backend, output
):
    """The grammar the backend compiles allows one schema-valid call, then EOS."""
    raw_tools = [
        {
            "type": "function",
            "function": {
                "name": "search_web",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "num_results": {"type": "integer"},
                    },
                    "required": ["query"],
                    "additionalProperties": True,
                },
            },
        }
    ]
    guided = build_tool_call_guided_decoding(
        {
            "tools": raw_tools,
            "tool_choice": {"type": "function", "function": {"name": "search_web"}},
            "parallel_tool_calls": False,
        },
        tool_call_parser_name="qwen25",
        sglang_tools=convert_tools(raw_tools),
        structural_tag_mode="on",
    )
    assert guided is not None
    grammar = tool_grammar_backend.dispatch_structural_tag(
        json.dumps(guided["structural_tag"])
    )
    assert isinstance(grammar, XGrammarGrammar)

    single_call = grammar.copy().matcher
    assert single_call.accept_string(_QWEN25_SEARCH_CALL)
    assert single_call.accept_token(tokenizer.convert_tokens_to_ids("<|im_end|>"))
    assert not grammar.copy().matcher.accept_string(output)


class TestBuildToolCallGuidedDecoding:  # FRONTEND.3 — guided-decoding setup for tool_choice
    # Keep SGLang's guidance decisions aligned with the shared backend matrix.
    @pytest.mark.parametrize(
        "case",
        TOOL_GUIDANCE_PARITY_CASES,
        ids=lambda case: case.name,
    )
    def test_shared_tool_guidance_policy(self, tokenizer, case):
        # A divergent case still runs the backend and asserts its RECORDED current
        # answer, so an exception or any other behavior change fails here rather
        # than being absorbed. Fixing SGLang makes this fail with "expected
        # assistant, got tool", which is the signal to drop the entry.
        expected = case.divergent_source("sglang") or case.expected
        request = {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Hello"}],
        }
        if case.has_tools:
            request["tools"] = [parity_tool()]
            request["tool_choice"] = tool_choice_value(case.tool_choice)
        if case.has_assistant_constraint:
            request["response_format"] = assistant_response_format()

        result = preprocess_chat_request(
            request,
            tokenizer=tokenizer,
            tool_call_parser_name="kimi_k2",
            reasoning_parser_name=None,
            structural_tag_mode="on",
            structural_tag_scope="always",
        )

        assert (
            classify_guidance_source(
                result.guided_decoding,
                has_assistant_constraint=case.has_assistant_constraint,
            )
            == expected
        )

    def test_none_when_no_tools(self):
        assert (
            build_tool_call_guided_decoding(
                {"tool_choice": "auto"},
                tool_call_parser_name="hermes",
                sglang_tools=None,
            )
            is None
        )

    def test_none_when_tool_choice_none(self):
        tools = convert_tools(
            [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ]
        )
        assert (
            build_tool_call_guided_decoding(
                {"tool_choice": "none"},
                tool_call_parser_name="hermes",
                sglang_tools=tools,
            )
            is None
        )

    @pytest.mark.parametrize("tokenizer", [None, object()])
    def test_auto_tool_guidance_normalizes_minimax_m3_alias(
        self, monkeypatch, tokenizer
    ):
        raw_tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]
        tools = convert_tools(raw_tools)
        seen = {}

        # Test double: capture the parser name used for guided decoding setup.
        class FakeFunctionCallParser:
            def __init__(self, *, tools, tool_call_parser):
                seen["tool_call_parser"] = tool_call_parser

            def get_structure_constraint(self, tool_choice, **kwargs):
                assert tool_choice == "auto"
                return "structural_tag", {"type": "object"}

        monkeypatch.setattr(
            sglang_prepost_module,
            "FunctionCallParser",
            FakeFunctionCallParser,
        )

        guided = build_tool_call_guided_decoding(
            {"tool_choice": "auto", "tools": raw_tools},
            tool_call_parser_name="minimax_m3_nom",
            sglang_tools=tools,
            structural_tag_mode="on",
            structural_tag_scope="always",
            tokenizer=tokenizer,
        )

        assert seen["tool_call_parser"] == "minimax-m3"
        assert guided == {"structural_tag": {"type": "object"}}

    def test_glm47_native_guidance_requires_worker_capability(self):
        raw_tools = [
            {
                "type": "function",
                "function": {
                    "name": "f",
                    "parameters": {
                        "type": "object",
                        "properties": {"x": {"type": "string"}},
                    },
                },
            }
        ]
        guided = build_tool_call_guided_decoding(
            {"tools": raw_tools, "tool_choice": "auto"},
            tool_call_parser_name="glm47",
            sglang_tools=convert_tools(raw_tools),
            full_assistant_ebnf_supported=False,
        )
        assert guided is None

    @pytest.mark.parametrize("structural_tag_mode", ["off", "on"])
    @pytest.mark.parametrize(
        "capability,budget,expect_ebnf",
        [(None, None, False), (True, 0, False), (True, None, True)],
    )
    def test_glm47_full_assistant_guidance_respects_worker_and_budget(
        self, tokenizer, structural_tag_mode, capability, budget, expect_ebnf
    ):
        tool = parity_tool()
        tool["function"]["strict"] = False
        request = {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Weather in Paris?"}],
            "tools": [tool],
            "tool_choice": "required",
        }
        if budget is not None:
            request["thinking_token_budget"] = budget
        worker_options = {}
        if capability is not None:
            worker_options["full_assistant_ebnf_supported"] = capability
        pre = preprocess_chat_request(
            request,
            tokenizer=tokenizer,
            tool_call_parser_name="glm47",
            reasoning_parser_name="glm45",
            structural_tag_mode=structural_tag_mode,
            structural_tag_scope="always",
            **worker_options,
        )

        if expect_ebnf:
            assert pre.guided_decoding["ebnf_full_assistant"] is True
        else:
            assert set(pre.guided_decoding) == {"json"}
        if budget is not None:
            assert _guided_output_requires_reasoning(
                request, pre.force_reasoning, "glm45", pre.guided_decoding
            )

    @pytest.mark.parametrize(
        ("constraint", "named", "expected"),
        [
            (None, False, "json"),
            (None, True, "regex"),
            (("structural_tag", {"structures": []}), False, "json"),
        ],
    )
    def test_glm47_unusable_native_constraint_keeps_forced_tool_fallback(
        self, monkeypatch, constraint, named, expected
    ):
        monkeypatch.setattr(
            FunctionCallParser, "get_structure_constraint", lambda *args: constraint
        )
        tool = parity_tool()
        if named:
            tool["function"]["parameters"] = {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            }
        choice = tool_choice_value("named") if named else "required"
        request = {"tools": [tool], "tool_choice": choice}
        guided = build_tool_call_guided_decoding(
            request,
            tool_call_parser_name="glm47",
            sglang_tools=convert_tools([tool]),
            structural_tag_mode="off",
            full_assistant_ebnf_supported=True,
        )
        assert set(guided) == {expected}
        if named:
            assert guided == {"regex": r"\{\}"}

    @pytest.mark.parametrize("schema_mode", ["auto", "strict"])
    def test_glm47_native_guidance_preserves_enabled_schema_policy(self, schema_mode):
        raw_tools = [
            {
                "type": "function",
                "function": {
                    "name": "f",
                    "strict": False,
                    "parameters": {
                        "type": "object",
                        "properties": {"x": {"type": "string"}},
                        "required": ["x"],
                    },
                },
            }
        ]
        guided = build_tool_call_guided_decoding(
            {"tools": raw_tools, "tool_choice": "required"},
            tool_call_parser_name="glm47",
            sglang_tools=convert_tools(raw_tools),
            structural_tag_mode="on",
            structural_tag_schema=schema_mode,
            full_assistant_ebnf_supported=True,
        )
        assert ("structural_tag" in guided) is (schema_mode == "strict")
        assert raw_tools[0]["function"]["strict"] is False

    @pytest.mark.parametrize(
        "tool_choice_field",
        [{}, {"tool_choice": None}, {"tool_choice": "auto"}],
        ids=["omitted", "null", "auto"],
    )
    @pytest.mark.parametrize("scope", ["always", "auto"])
    def test_null_tool_choice_uses_auto_structural_tag_policy(
        self, monkeypatch, tool_choice_field, scope
    ):
        raw_tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ]
        seen = {}

        class FakeFunctionCallParser:
            def __init__(self, *, tools, tool_call_parser):
                pass

            def get_structure_constraint(self, tool_choice, **kwargs):
                seen["tool_choice"] = tool_choice
                return "structural_tag", {"type": "object"}

        monkeypatch.setattr(
            sglang_prepost_module,
            "FunctionCallParser",
            FakeFunctionCallParser,
        )

        guided = build_tool_call_guided_decoding(
            {
                **tool_choice_field,
                "tools": raw_tools,
                "parallel_tool_calls": False,
            },
            tool_call_parser_name="qwen3_coder",
            sglang_tools=convert_tools(raw_tools),
            structural_tag_mode="on",
            structural_tag_scope=scope,
        )

        assert seen["tool_choice"] == "auto"
        assert guided == {"structural_tag": {"type": "object"}}

    def test_required_tool_choice_builds_json_schema_guidance(self):
        tools = convert_tools(
            [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"],
                        },
                    },
                }
            ]
        )

        guided = build_tool_call_guided_decoding(
            {"tool_choice": "required"},
            tool_call_parser_name="hermes",
            sglang_tools=tools,
        )

        assert isinstance(guided, dict)
        assert "json" in guided

    @staticmethod
    def _function_tool(name, parameters):
        return {
            "type": "function",
            "function": {"name": name, "parameters": parameters},
        }

    @pytest.mark.parametrize("choice", ["required", "named"])
    def test_forced_tool_choice_preserves_local_references(
        self, choice: ToolChoice
    ) -> None:
        parameters = {
            "type": "object",
            "properties": {"value": {"$ref": "#/definitions/value"}},
            "definitions": {"value": {"type": "string", "enum": ["a", "b"]}},
        }
        raw_tools = [self._function_tool("get_weather", parameters)]
        tools = convert_tools(raw_tools)

        guided = build_tool_call_guided_decoding(
            {
                "tool_choice": tool_choice_value(choice),
                "tools": raw_tools,
                "parallel_tool_calls": False,
            },
            tool_call_parser_name=None,
            sglang_tools=tools,
        )

        assert guided is not None
        schema = guided["json"]
        assert schema["maxItems"] == 1
        xgr.Grammar.from_json_schema(json.dumps(schema))
        entry = schema["items"]["anyOf"][0]
        assert entry["properties"]["parameters"] == {"$ref": "#/$defs/tool_0"}
        assert schema["$defs"]["tool_0"]["properties"]["value"]["$ref"] == (
            "#/$defs/tool_0/definitions/value"
        )
        assert tools[0].function.parameters == parameters

    @pytest.mark.parametrize("choice", ["required", "named"])
    def test_forced_tool_choice_rejects_non_object_defs(
        self, choice: ToolChoice
    ) -> None:
        raw_tools = [
            self._function_tool("get_weather", {"type": "object", "$defs": []})
        ]

        with pytest.raises(InvalidArgument, match=r"tool 'get_weather' must be an"):
            build_tool_call_guided_decoding(
                {"tool_choice": tool_choice_value(choice), "tools": raw_tools},
                tool_call_parser_name=None,
                sglang_tools=convert_tools(raw_tools),
            )

    def test_named_closed_zero_arg_tool_uses_exact_regex_guidance(self):
        tools = convert_tools(
            [
                {
                    "type": "function",
                    "function": {
                        "name": "get_server_time",
                        "parameters": {
                            "type": "object",
                            "properties": {},
                            "required": [],
                            "additionalProperties": False,
                        },
                    },
                }
            ]
        )

        guided = build_tool_call_guided_decoding(
            {
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_server_time",
                            "parameters": {
                                "type": "object",
                                "properties": {},
                                "required": [],
                                "additionalProperties": False,
                            },
                        },
                    }
                ],
                "tool_choice": {
                    "type": "function",
                    "function": {"name": "get_server_time"},
                },
            },
            tool_call_parser_name="hermes",
            sglang_tools=tools,
        )

        assert guided == {"regex": r"\{\}"}

    def test_named_tool_choice_rejects_missing_function(self) -> None:
        with pytest.raises(InvalidArgument, match="missing"):
            build_tool_call_guided_decoding(
                {"tool_choice": {"type": "function", "function": {"name": "missing"}}},
                tool_call_parser_name=None,
                sglang_tools=convert_tools([self._function_tool("lookup", {})]),
            )

    @pytest.mark.filterwarnings(
        "ignore:max_rollback_tokens is deprecated.*:DeprecationWarning"
    )
    @pytest.mark.parametrize("empty_first", [False, True])
    def test_named_tool_choice_uses_first_matching_schema(
        self,
        empty_first: bool,
        tool_grammar_backend: XGrammarGrammarBackend,
    ) -> None:
        parameters = {
            "type": "object",
            "properties": {"city": {"$ref": "#/$defs/City"}},
            "required": ["city"],
            "$defs": {"City": {"type": "string"}},
        }
        empty = self._function_tool(
            "lookup", {"type": "object", "additionalProperties": False}
        )
        city = self._function_tool("lookup", parameters)
        raw_tools = [
            self._function_tool("other", {"$defs": []}),
            *([empty, city] if empty_first else [city, empty]),
        ]
        request = {
            "tools": raw_tools,
            "tool_choice": {"type": "function", "function": {"name": "lookup"}},
        }
        original = copy.deepcopy(request)
        guided = build_tool_call_guided_decoding(
            request,
            tool_call_parser_name=None,
            sglang_tools=convert_tools(raw_tools),
        )

        assert request == original
        assert sglang_prepost_module.named_closed_zero_arg_tool(request) == (
            "lookup" if empty_first else None
        )
        if empty_first:
            assert guided == {"regex": r"\{\}"}
            return

        assert guided is not None
        schema = guided["json"]
        assert "maxItems" not in schema
        grammar = tool_grammar_backend.dispatch_json(json.dumps(schema))
        assert isinstance(grammar, XGrammarGrammar)
        call = '[{"name":"lookup","parameters":{"city":"Boston"}}]'
        assert grammar.copy().matcher.accept_string(call)
        assert not grammar.copy().matcher.accept_string(call.replace('"Boston"', "1"))
        assert not grammar.copy().matcher.accept_string(call.replace("lookup", "other"))

    def test_auto_tool_choice_supports_older_structure_constraint_signature(
        self, monkeypatch
    ):
        raw_tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "strict": True,
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    },
                },
            }
        ]
        tools = convert_tools(raw_tools)

        class OldFunctionCallParser:
            def __init__(self, *, tools, tool_call_parser):
                self.tools = tools
                self.tool_call_parser = tool_call_parser

            def get_structure_constraint(self, tool_choice):
                assert tool_choice == "auto"
                return "structural_tag", {"type": "object"}

        monkeypatch.setattr(
            sglang_prepost_module,
            "FunctionCallParser",
            OldFunctionCallParser,
        )

        guided = build_tool_call_guided_decoding(
            {
                "tool_choice": "auto",
                "parallel_tool_calls": False,
                "tools": raw_tools,
            },
            tool_call_parser_name="kimi_k2",
            sglang_tools=tools,
            structural_tag_mode="on",
        )

        assert guided == {"structural_tag": {"type": "object"}}

    def test_auto_strict_tools_can_build_structural_tag_guidance(self):
        raw_tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "strict": True,
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ]
        tools = convert_tools(raw_tools)

        guided = build_tool_call_guided_decoding(
            {"tool_choice": "auto", "tools": raw_tools},
            tool_call_parser_name="kimi_k2",
            sglang_tools=tools,
            structural_tag_mode="on",
            structural_tag_scope="auto",
        )

        assert isinstance(guided, dict)
        assert "structural_tag" in guided

    @pytest.mark.parametrize(
        ("request_strict", "include_strict", "schema_mode", "expected_strict"),
        [
            (None, False, "auto", True),
            (True, True, "auto", True),
            (False, True, "auto", False),
            (False, True, "strict", True),
        ],
    )
    def test_structural_tag_guidance_uses_effective_schema_policy(
        self,
        monkeypatch,
        request_strict,
        include_strict,
        schema_mode,
        expected_strict,
    ):
        function = {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
            },
        }
        if include_strict:
            function["strict"] = request_strict
        raw_tools = [{"type": "function", "function": function}]
        seen = {}

        class FakeToolStrictLevel(IntEnum):
            AUTO = 0
            FUNCTION = 1

        class CapturingFunctionCallParser:
            def __init__(self, *, tools, tool_call_parser):
                del tool_call_parser
                seen["strict"] = tools[0].function.strict
                self.tool_strict_level = FakeToolStrictLevel.AUTO

            def get_structure_constraint(
                self, tool_choice, *, parallel_tool_calls=None, thinking_mode=False
            ):
                del tool_choice, parallel_tool_calls
                seen["thinking_mode"] = thinking_mode
                seen["strict_level"] = self.tool_strict_level.name
                return "structural_tag", {"type": "object"}

        monkeypatch.setattr(
            sglang_prepost_module,
            "FunctionCallParser",
            CapturingFunctionCallParser,
        )

        guided = build_tool_call_guided_decoding(
            {"tool_choice": "auto", "tools": raw_tools},
            tool_call_parser_name="kimi_k2",
            sglang_tools=convert_tools(raw_tools),
            structural_tag_mode="on",
            structural_tag_scope="always",
            structural_tag_schema=schema_mode,
        )

        assert guided == {"structural_tag": {"type": "object"}}
        assert seen == {
            "strict": expected_strict,
            "thinking_mode": False,
            "strict_level": "FUNCTION",
        }
        assert function.get("strict") is request_strict

    def test_mode_off_does_not_probe_auto_structural_tag(self, monkeypatch):
        raw_tools = [parity_tool()]

        class UnexpectedFunctionCallParser:
            def __init__(self, **kwargs):
                raise AssertionError(f"unexpected structural-tag probe: {kwargs}")

        monkeypatch.setattr(
            sglang_prepost_module,
            "FunctionCallParser",
            UnexpectedFunctionCallParser,
        )

        assert (
            build_tool_call_guided_decoding(
                {"tool_choice": "auto", "tools": raw_tools},
                tool_call_parser_name="kimi_k2",
                sglang_tools=convert_tools(raw_tools),
                structural_tag_mode="off",
                structural_tag_scope="always",
            )
            is None
        )

    def test_builder_error_uses_required_json_fallback(self, monkeypatch):
        raw_tools = [parity_tool()]

        class RaisingFunctionCallParser:
            def __init__(self, **kwargs):
                del kwargs
                raise ValueError("unsupported schema")

        monkeypatch.setattr(
            sglang_prepost_module,
            "FunctionCallParser",
            RaisingFunctionCallParser,
        )

        guided = build_tool_call_guided_decoding(
            {"tool_choice": "required", "tools": raw_tools},
            tool_call_parser_name="kimi_k2",
            sglang_tools=convert_tools(raw_tools),
            structural_tag_mode="on",
            structural_tag_scope="always",
        )

        assert guided is not None
        assert set(guided) == {"json"}

    def test_tool_parser_requires_tools(self):
        """Tool parser is not created if no tools in request."""
        tcp, rp = create_parsers(
            {}, tool_call_parser_name="hermes", reasoning_parser_name=None
        )
        assert tcp is None

    def test_tool_parser_with_tools(self):
        """Tool parser is created when tools are present."""
        request = {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "f",
                        "description": "d",
                        "parameters": {},
                    },
                }
            ]
        }
        tcp, rp = create_parsers(
            request, tool_call_parser_name="hermes", reasoning_parser_name=None
        )
        assert tcp is not None
        assert rp is None

    def test_tool_choice_none_skips_parser(self):
        """tool_choice='none' should skip tool parser creation."""
        request = {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "f",
                        "description": "d",
                        "parameters": {},
                    },
                }
            ],
            "tool_choice": "none",
        }
        tcp, rp = create_parsers(
            request, tool_call_parser_name="hermes", reasoning_parser_name=None
        )
        assert tcp is None

    def test_both_parsers(self):
        """Both parsers created when tools and reasoning requested."""
        request = {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "f",
                        "description": "d",
                        "parameters": {},
                    },
                }
            ]
        }
        tcp, rp = create_parsers(
            request,
            tool_call_parser_name="hermes",
            reasoning_parser_name="qwen3",
        )
        assert tcp is not None
        assert rp is not None

    def test_required_creates_json_array_parser(self):
        """Required choice without structural-tag guidance keeps JsonArrayParser."""
        request = {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "f",
                        "description": "d",
                        "parameters": {},
                    },
                }
            ],
            "tool_choice": "required",
        }
        tcp, _ = create_parsers(
            request, tool_call_parser_name="hermes", reasoning_parser_name=None
        )
        assert isinstance(tcp, JsonArrayParser)

    def test_named_tool_choice_creates_json_array_parser(self):
        """Named choice without structural-tag guidance keeps JsonArrayParser."""
        request = {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather",
                        "parameters": {},
                    },
                }
            ],
            "tool_choice": {
                "type": "function",
                "function": {"name": "get_weather"},
            },
        }
        tcp, _ = create_parsers(
            request, tool_call_parser_name="hermes", reasoning_parser_name=None
        )
        assert isinstance(tcp, JsonArrayParser)

    def test_auto_creates_function_call_parser(self):
        """tool_choice='auto' creates FunctionCallParser."""
        request = {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "f",
                        "description": "d",
                        "parameters": {},
                    },
                }
            ],
            "tool_choice": "auto",
        }
        tcp, _ = create_parsers(
            request, tool_call_parser_name="hermes", reasoning_parser_name=None
        )
        assert isinstance(tcp, FunctionCallParser)

    def test_required_without_parser_name_still_creates_json_array_parser(self):
        """tool_choice='required' doesn't need tool_call_parser_name."""
        request = {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "f",
                        "description": "d",
                        "parameters": {},
                    },
                }
            ],
            "tool_choice": "required",
        }
        tcp, _ = create_parsers(
            request, tool_call_parser_name=None, reasoning_parser_name=None
        )
        assert isinstance(tcp, JsonArrayParser)


# ---------------------------------------------------------------------------
# _parse_json_array_buffer
# ---------------------------------------------------------------------------


class TestParseJsonArrayBuffer:  # FRONTEND.6 — incremental JSON-array buffer parsing
    """Test JSON array fallback parser for constrained decoding output."""

    def test_single_tool_call(self):
        buffer = json.dumps([{"name": "get_weather", "parameters": {"city": "NYC"}}])
        calls = _parse_json_array_buffer(buffer)
        assert len(calls) == 1
        assert calls[0].name == "get_weather"
        assert calls[0].tool_index == 0
        assert json.loads(calls[0].parameters) == {"city": "NYC"}

    def test_multiple_tool_calls(self):
        buffer = json.dumps(
            [
                {"name": "get_weather", "parameters": {"city": "NYC"}},
                {"name": "search", "parameters": {"q": "hello"}},
            ]
        )
        calls = _parse_json_array_buffer(buffer)
        assert len(calls) == 2
        assert calls[0].name == "get_weather"
        assert calls[0].tool_index == 0
        assert calls[1].name == "search"
        assert calls[1].tool_index == 1

    def test_arguments_key_also_accepted(self):
        """Some formats use 'arguments' instead of 'parameters'."""
        buffer = json.dumps([{"name": "f", "arguments": {"x": 1}}])
        calls = _parse_json_array_buffer(buffer)
        assert len(calls) == 1
        assert json.loads(calls[0].parameters) == {"x": 1}

    def test_string_parameters_preserved(self):
        buffer = json.dumps([{"name": "f", "parameters": "already_a_string"}])
        calls = _parse_json_array_buffer(buffer)
        assert calls[0].parameters == "already_a_string"

    def test_invalid_json_returns_empty(self):
        assert _parse_json_array_buffer("not json") == []

    def test_non_array_returns_empty(self):
        assert _parse_json_array_buffer('{"name": "f"}') == []

    def test_empty_buffer_returns_empty(self):
        assert _parse_json_array_buffer("") == []

    def test_non_dict_items_skipped(self):
        buffer = json.dumps(["not_a_dict", {"name": "f", "parameters": {}}])
        calls = _parse_json_array_buffer(buffer)
        assert len(calls) == 1
        assert calls[0].name == "f"
        assert calls[0].tool_index == 1

    def test_trailing_special_token(self):
        """Trailing EOS/special tokens should not break parsing."""
        buffer = '[{"name": "f", "parameters": {"x": 1}}]<|endoftext|>'
        calls = _parse_json_array_buffer(buffer)
        assert len(calls) == 1
        assert calls[0].name == "f"
        assert json.loads(calls[0].parameters) == {"x": 1}

    def test_leading_text_with_array(self):
        """Leading non-JSON text before the array should be tolerated."""
        buffer = 'some preamble [{"name": "f", "parameters": {"x": 1}}]'
        calls = _parse_json_array_buffer(buffer)
        assert len(calls) == 1
        assert calls[0].name == "f"

    def test_trailing_and_leading_noise(self):
        """Both leading and trailing noise."""
        buffer = 'text [{"name": "g", "parameters": {"y": 2}}] <|end|>'
        calls = _parse_json_array_buffer(buffer)
        assert len(calls) == 1
        assert calls[0].name == "g"


class TestNormalizePromptTokenIds:  # FRONTEND.6 — prompt-token-id normalization
    def test_batch_encoding_like_object_uses_input_ids(self):
        class FakeBatchEncoding:
            def __init__(self):
                self.input_ids = [11, 22, 33]

            def __iter__(self):
                yield from ("input_ids", "attention_mask")

        assert _normalize_prompt_token_ids(FakeBatchEncoding()) == [11, 22, 33]

    def test_mapping_uses_input_ids(self):
        assert _normalize_prompt_token_ids(
            {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1]}
        ) == [1, 2, 3]


class TestFlattenMessageContent:  # FRONTEND.1 — DSv4 content-parts array → string
    # Mirrors SGLang's "string" content format (serving_chat._process_messages):
    # text parts joined by a single space, non-text parts dropped.
    def test_string_passes_through(self):
        assert _flatten_message_content("hello") == "hello"

    def test_none_passes_through(self):
        assert _flatten_message_content(None) is None

    def test_single_text_part(self):
        # The common case that crashed the DSv4 encoder.
        assert _flatten_message_content([{"type": "text", "text": "hi"}]) == "hi"

    def test_text_parts_array_is_space_joined(self):
        content = [
            {"type": "text", "text": "first"},
            {"type": "text", "text": "second"},
        ]
        assert _flatten_message_content(content) == "first second"

    def test_non_text_parts_are_dropped(self):
        content = [
            {"type": "text", "text": "caption"},
            {"type": "image_url", "image_url": {"url": "http://x/y.png"}},
        ]
        assert _flatten_message_content(content) == "caption"

    def test_bare_string_items_are_ignored(self):
        # SGLang's string format only flattens {"type": "text"} dict parts.
        assert _flatten_message_content(["a", "b"]) == ""

    def test_empty_array_becomes_empty_string(self):
        assert _flatten_message_content([]) == ""


class TestRuntimeConfigParserName:  # FRONTEND.2 — parser name resolution from runtime config
    def test_missing_runtime_config_returns_none(self):
        class FakeMdc:
            def runtime_config(self):
                return None

        assert _runtime_config_parser_name(FakeMdc(), "tool_call_parser") is None

    def test_missing_key_returns_none(self):
        class FakeMdc:
            def runtime_config(self):
                return {"reasoning_parser": "qwen3"}

        assert _runtime_config_parser_name(FakeMdc(), "tool_call_parser") is None

    def test_reads_non_empty_string_value(self):
        class FakeMdc:
            def runtime_config(self):
                return {"tool_call_parser": "hermes"}

        assert _runtime_config_parser_name(FakeMdc(), "tool_call_parser") == "hermes"


# ---------------------------------------------------------------------------
# preprocess_chat_request
# ---------------------------------------------------------------------------


@pytest.mark.core
class TestChatTemplateErrors:
    @pytest.mark.parametrize(
        ("stage", "error_type"),
        [
            ("render", error_type)
            for error_type in (TemplateError, UndefinedError, TypeError, RuntimeError)
        ]
        + [
            (stage, error_type)
            for stage in ("messages", "tokens", "parsers")
            for error_type in (TemplateError, TypeError)
        ],
    )
    def test_render_error_boundary(self, tokenizer, monkeypatch, stage, error_type):
        error = error_type("render failure")

        def fail(*args, **kwargs):
            raise error

        if stage == "render":
            tokenizer = copy.copy(tokenizer)
            monkeypatch.setattr(tokenizer, "apply_chat_template", fail)
        else:
            target = {
                "messages": "_normalize_messages_for_template",
                "tokens": "_normalize_prompt_token_ids",
                "parsers": "create_parsers",
            }[stage]
            module = (
                sglang_prepost_module
                if stage == "parsers"
                else sglang_prompt_renderer_module
            )
            monkeypatch.setattr(module, target, fail)
        classified = stage == "render" and error_type is not RuntimeError
        with pytest.raises(PreprocessError if classified else error_type) as caught:
            preprocess_chat_request(
                {"model": MODEL, "messages": [{"role": "user", "content": "Hi"}]},
                tokenizer=tokenizer,
                tool_call_parser_name=None,
                reasoning_parser_name=None,
            )
        assert str(caught.value) == "render failure"
        assert (caught.value.__cause__ if classified else caught.value) is error

    @pytest.mark.parametrize("effort", [None, "custom-budget", 32, "ultra"])
    def test_template_owns_reasoning_values(self, tokenizer, monkeypatch, effort):
        monkeypatch.setattr(
            tokenizer,
            "chat_template",
            "{% if reasoning_effort is defined and reasoning_effort not in ['custom-budget', 32] %}{{ raise_exception('Unsupported reasoning_effort') }}{% endif %}Ready",
        )
        request = {"model": MODEL, "messages": [{"role": "user", "content": "Hi"}]}
        if effort is not None:
            request["chat_template_kwargs"] = {"reasoning_effort": effort}
        engine = FakeRoutedEngine(
            items=[
                {
                    "token_ids": tokenizer.encode("ok", add_special_tokens=False),
                    "finish_reason": "stop",
                }
            ]
        )
        processor = SglangProcessor(tokenizer, engine, None, None, None)

        async def collect():
            return [item async for item in processor.generator(request)]

        if effort == "ultra":
            with pytest.raises(
                InvalidArgument, match="Unsupported reasoning_effort"
            ) as caught:
                asyncio.run(collect())
            assert isinstance(caught.value.__cause__, PreprocessError)
            assert isinstance(caught.value.__cause__.__cause__, TemplateError)
            assert not engine.requests
        else:
            assert asyncio.run(collect())
            assert len(engine.requests) == 1


class TestPreprocessChatRequest:  # FRONTEND.1 — chat-template input preprocessing (multi-turn assistant tool_calls, role handling)
    """Test end-to-end preprocessing with a real tokenizer."""

    def test_legacy_guided_constraints_reject_conflicts(self, tokenizer):
        with pytest.raises(
            InvalidArgument,
            match="Only one guided-decoding constraint can be set; received:",
        ):
            preprocess_chat_request(
                {
                    "model": MODEL,
                    "messages": [{"role": "user", "content": "Hello"}],
                    "guided_json": {"type": "object"},
                    "guided_regex": "a+",
                },
                tokenizer=tokenizer,
                tool_call_parser_name=None,
                reasoning_parser_name=None,
            )

    def test_legacy_guided_constraint_matching_forced_tool_is_allowed(self, tokenizer):
        """An explicit constraint identical to the generated one displaces nothing.

        A named zero-argument tool builds {"regex": r"\\{\\}"}, and a caller may send
        exactly that as guided_regex. Rejecting it would refuse a request both
        sides agree on, and would break the named_zero_arg_tool reconstruction
        that keys off this exact value.
        """
        result = preprocess_chat_request(
            {
                "model": MODEL,
                "messages": [{"role": "user", "content": "Hello"}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_server_time",
                            "parameters": {
                                "type": "object",
                                "properties": {},
                                "required": [],
                                "additionalProperties": False,
                            },
                        },
                    }
                ],
                "tool_choice": {
                    "type": "function",
                    "function": {"name": "get_server_time"},
                },
                "guided_regex": r"\{\}",
            },
            tokenizer=tokenizer,
            tool_call_parser_name=None,
            reasoning_parser_name=None,
        )

        assert result.guided_decoding == {"regex": r"\{\}"}
        assert result.named_zero_arg_tool == "get_server_time"

    @pytest.mark.parametrize(
        "tool_choice",
        ["required", {"type": "function", "function": {"name": "get_weather"}}],
    )
    def test_legacy_guided_constraint_conflicts_with_forced_tool_choice(
        self, tokenizer, tool_choice
    ):
        """A forced tool choice and a legacy guided_* constrain the same tokens.

        Honoring the guided_* constraint would drop the tool constraint while the
        forced-tool response parser stays selected, so the model's output could not
        satisfy the parser. prepost.py and preprocessor/tool_choice.rs both reject
        this combination; SGLang must agree.
        """
        with pytest.raises(
            InvalidArgument,
            match="tool_choice forces a tool call",
        ):
            preprocess_chat_request(
                {
                    "model": MODEL,
                    "messages": [{"role": "user", "content": "Hello"}],
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "parameters": {"type": "object", "properties": {}},
                            },
                        }
                    ],
                    "tool_choice": tool_choice,
                    "guided_regex": "foo",
                },
                tokenizer=tokenizer,
                tool_call_parser_name=None,
                reasoning_parser_name=None,
            )

    @pytest.mark.parametrize(
        ("payload", "expected"),
        [
            (
                {"guided_json": {"type": "object"}},
                {"json": {"type": "object"}},
            ),
            ({"guided_regex": "a+"}, {"regex": "a+"}),
            ({"guided_grammar": 'root ::= "a"'}, {"grammar": 'root ::= "a"'}),
            ({"guided_choice": ["a", "b"]}, {"choice": ["a", "b"]}),
        ],
    )
    def test_legacy_guided_constraints_are_forwarded(
        self, tokenizer, payload, expected
    ):
        result = preprocess_chat_request(
            {
                "model": MODEL,
                "messages": [{"role": "user", "content": "Hello"}],
                **payload,
            },
            tokenizer=tokenizer,
            tool_call_parser_name=None,
            reasoning_parser_name=None,
        )

        assert result.guided_decoding == expected

    def test_basic_chat(self, tokenizer):
        """Simple user message preprocesses to non-empty token IDs."""
        request = {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Hello"}],
        }
        result = preprocess_chat_request(
            request,
            tokenizer=tokenizer,
            tool_call_parser_name=None,
            reasoning_parser_name=None,
        )
        assert isinstance(result, SglangPreprocessResult)
        assert len(result.prompt_token_ids) > 0
        assert result.tool_call_parser is None
        assert result.reasoning_parser is None

    def test_multi_turn(self, tokenizer):
        """Multi-turn conversation produces more tokens than single turn."""
        single = preprocess_chat_request(
            {
                "model": MODEL,
                "messages": [{"role": "user", "content": "Hello"}],
            },
            tokenizer=tokenizer,
            tool_call_parser_name=None,
            reasoning_parser_name=None,
        )
        multi = preprocess_chat_request(
            {
                "model": MODEL,
                "messages": [
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": "Hi there!"},
                    {"role": "user", "content": "How are you?"},
                ],
            },
            tokenizer=tokenizer,
            tool_call_parser_name=None,
            reasoning_parser_name=None,
        )
        assert len(multi.prompt_token_ids) > len(single.prompt_token_ids)

    def test_with_tools(self, tokenizer):
        """Tools are passed through to chat template, producing more tokens."""
        without_tools = preprocess_chat_request(
            {
                "model": MODEL,
                "messages": [{"role": "user", "content": "Hello"}],
            },
            tokenizer=tokenizer,
            tool_call_parser_name=None,
            reasoning_parser_name=None,
        )
        with_tools = preprocess_chat_request(
            {
                "model": MODEL,
                "messages": [{"role": "user", "content": "Hello"}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "description": "Get weather for a city",
                            "parameters": {
                                "type": "object",
                                "properties": {"city": {"type": "string"}},
                            },
                        },
                    }
                ],
            },
            tokenizer=tokenizer,
            tool_call_parser_name="hermes",
            reasoning_parser_name=None,
        )
        assert len(with_tools.prompt_token_ids) > len(without_tools.prompt_token_ids)
        assert with_tools.tool_call_parser is not None

    @pytest.mark.parametrize("tools", [None, []], ids=["missing", "empty"])
    def test_required_tool_choice_rejects_missing_tools(self, tools):
        request = {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Hello"}],
            "response_format": {"type": "json_object"},
            "tool_choice": "required",
        }
        if tools is not None:
            request["tools"] = tools

        with pytest.raises(
            PreprocessError, match='tool_choice is "required" but tools is empty'
        ):
            preprocess_chat_request(
                request,
                tokenizer=None,
                tool_call_parser_name="hermes",
                reasoning_parser_name=None,
            )

    @pytest.mark.parametrize(
        "tool_choice",
        ["required", tool_choice_value("named")],
        ids=["required", "named"],
    )
    def test_forced_tool_choice_rejects_structural_tag_response_format(
        self, tool_choice
    ):
        with pytest.raises(
            PreprocessError,
            match="cannot be combined with a structural_tag response format",
        ):
            preprocess_chat_request(
                {
                    "model": MODEL,
                    "messages": [{"role": "user", "content": "Hello"}],
                    "tools": [parity_tool()],
                    "tool_choice": tool_choice,
                    "response_format": {
                        "type": "structural_tag",
                        "format": {"type": "any_text"},
                    },
                },
                tokenizer=None,
                tool_call_parser_name="hermes",
                reasoning_parser_name=None,
            )

    def test_forced_tool_guidance_takes_precedence_over_response_format(
        self, tokenizer, caplog
    ):
        result = preprocess_chat_request(
            {
                "model": MODEL,
                "messages": [{"role": "user", "content": "Hello"}],
                "response_format": {"type": "json_object"},
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "parameters": {
                                "type": "object",
                                "properties": {"city": {"type": "string"}},
                            },
                        },
                    }
                ],
                "tool_choice": "required",
            },
            tokenizer=tokenizer,
            tool_call_parser_name="hermes",
            reasoning_parser_name=None,
        )

        assert result.guided_decoding is not None
        assert result.guided_decoding["json"]["type"] == "array"
        assert (
            "response_format guided decoding will be ignored because tool_choice is forced."
            in caplog.text
        )

    def test_named_zero_arg_tool_guidance_takes_precedence_over_response_format(
        self, tokenizer
    ):
        result = preprocess_chat_request(
            {
                "model": MODEL,
                "messages": [{"role": "user", "content": "Hello"}],
                "response_format": {"type": "json_object"},
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_server_time",
                            "parameters": {
                                "type": "object",
                                "properties": {},
                                "additionalProperties": False,
                            },
                        },
                    }
                ],
                "tool_choice": {
                    "type": "function",
                    "function": {"name": "get_server_time"},
                },
            },
            tokenizer=tokenizer,
            tool_call_parser_name="hermes",
            reasoning_parser_name=None,
        )

        assert result.guided_decoding == {"regex": r"\{\}"}
        assert result.named_zero_arg_tool == "get_server_time"

    def test_assistant_tool_calls_with_string_arguments(self, tokenizer):
        """Multi-turn with prior assistant tool_calls renders without raising.

        Regression: the qwen3-coder Jinja template calls ``arguments | items``
        on assistant tool_calls and required ``arguments`` to be a mapping.
        Dynamo carries arguments as a JSON string per the OpenAI wire
        contract; the prepost must parse them to dict before templating.
        """
        request = {
            "model": MODEL,
            "messages": [
                {"role": "user", "content": "Weather in Tokyo?"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_001",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                "arguments": json.dumps({"city": "Tokyo"}),
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_001",
                    "content": json.dumps({"temperature": 22}),
                },
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather for a city",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"],
                        },
                    },
                }
            ],
        }
        result = preprocess_chat_request(
            request,
            tokenizer=tokenizer,
            tool_call_parser_name="hermes",
            reasoning_parser_name=None,
        )
        assert len(result.prompt_token_ids) > 0
        # Original request dict must not be mutated by the normaliser
        # (callers reuse it for downstream processing).
        original_args = request["messages"][1]["tool_calls"][0]["function"]["arguments"]
        assert isinstance(original_args, str)

    def test_normalize_assistant_tool_call_arguments_helper(self):
        """The string→dict normaliser parses valid JSON and skips bad input."""
        messages = [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "function": {
                            "name": "f",
                            "arguments": json.dumps({"a": 1}),
                        }
                    },
                    {
                        "function": {
                            "name": "g",
                            "arguments": "not-json",
                        }
                    },
                    {
                        "function": {
                            "name": "h",
                            "arguments": {"already": "dict"},
                        }
                    },
                ],
            },
            # Tool messages are not assistant; arguments key shouldn't exist
            # but if it did we wouldn't touch it.
            {"role": "tool", "tool_call_id": "x", "content": "ok"},
        ]
        _normalize_assistant_tool_call_arguments(messages)
        tcs = messages[1]["tool_calls"]
        assert tcs[0]["function"]["arguments"] == {"a": 1}
        # Malformed JSON left as-is so the template error stays visible.
        assert tcs[1]["function"]["arguments"] == "not-json"
        # Already-dict values pass through untouched.
        assert tcs[2]["function"]["arguments"] == {"already": "dict"}

    def test_tool_choice_none_strips_tools_from_template(self, tokenizer):
        """When exclude flag is on and tool_choice=none, tools are excluded from template."""
        tool_request = {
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
        with_tools_auto = preprocess_chat_request(
            {**tool_request, "tool_choice": "auto"},
            tokenizer=tokenizer,
            tool_call_parser_name=None,
            reasoning_parser_name=None,
            exclude_tools_when_tool_choice_none=True,
        )
        with_tools_none = preprocess_chat_request(
            {**tool_request, "tool_choice": "none"},
            tokenizer=tokenizer,
            tool_call_parser_name=None,
            reasoning_parser_name=None,
            exclude_tools_when_tool_choice_none=True,
        )
        # tool_choice=none should produce fewer tokens (no tool defs in template)
        assert len(with_tools_none.prompt_token_ids) < len(
            with_tools_auto.prompt_token_ids
        ), "tool_choice=none with exclude flag should strip tools from template"

    def test_tool_choice_none_keeps_tools_when_flag_off(self, tokenizer):
        """When exclude flag is off, tool_choice=none still includes tools in template."""
        tool_request = {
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
        with_auto = preprocess_chat_request(
            {**tool_request, "tool_choice": "auto"},
            tokenizer=tokenizer,
            tool_call_parser_name=None,
            reasoning_parser_name=None,
            exclude_tools_when_tool_choice_none=False,
        )
        with_none = preprocess_chat_request(
            {**tool_request, "tool_choice": "none"},
            tokenizer=tokenizer,
            tool_call_parser_name=None,
            reasoning_parser_name=None,
            exclude_tools_when_tool_choice_none=False,
        )
        # With flag off, both should have similar token counts (tools in template)
        assert len(with_none.prompt_token_ids) == len(
            with_auto.prompt_token_ids
        ), "tool_choice=none with flag off should keep tools in template"

    def test_named_tool_choice_missing_function_raises(self, tokenizer):
        """Named tool_choice referencing a function absent from tools raises ValueError."""
        request = {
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
            "tool_choice": {
                "type": "function",
                "function": {"name": "does_not_exist"},
            },
        }
        with pytest.raises(ValueError, match="does_not_exist"):
            preprocess_chat_request(
                request,
                tokenizer=tokenizer,
                tool_call_parser_name="hermes",
                reasoning_parser_name=None,
            )

    def test_chat_template_override_helpers(self, tmp_path):
        """Chat template overrides can be supplied as a Jinja file path."""
        template_file = tmp_path / "template.jinja"
        template_file.write_text("custom template\\n\n", encoding="utf-8")

        template = _load_chat_template(str(template_file))

        assert template == "custom template\n"

    def test_chat_template_override_expands_path(self, tmp_path, monkeypatch):
        """Chat template file paths expand environment variables and home dirs."""
        template_file = tmp_path / "template.jinja"
        template_file.write_text("custom template", encoding="utf-8")

        monkeypatch.setenv("CHAT_TEMPLATE_DIR", str(tmp_path))
        assert _load_chat_template("$CHAT_TEMPLATE_DIR/template.jinja") == (
            "custom template"
        )

        monkeypatch.setenv("HOME", str(tmp_path))
        assert _load_chat_template("~/template.jinja") == "custom template"

    def test_chat_template_override_rejects_missing_path(self, tmp_path):
        """Missing path-like chat templates fail at startup."""
        missing_template = tmp_path / "missing.jinja"

        with pytest.raises(FileNotFoundError, match="Chat template file not found"):
            _load_chat_template(str(missing_template))

    def test_chat_template_override_rejects_builtin_template_name(self):
        """SGLang built-in template names are not supported in this path."""
        with pytest.raises(ValueError, match="built-in chat template names"):
            _load_chat_template("llama-2")

    def test_chat_template_override_rejects_non_jinja_file(self, tmp_path):
        """SGLang JSON template files are not supported in this path."""
        template_file = tmp_path / "template.json"
        template_file.write_text("{}", encoding="utf-8")

        with pytest.raises(ValueError, match="supports only .jinja"):
            _load_chat_template(str(template_file))

    def test_init_worker_propagates_exclude_flag_true(self, monkeypatch):
        """_init_worker sets the worker-global exclude_tools flag to True."""
        monkeypatch.setattr(sglang_processor_module, "_w_prompt_renderer", None)
        _init_worker(MODEL, None, None, exclude_tools_when_tool_choice_none=True)
        assert sglang_processor_module._w_exclude_tools_when_tool_choice_none is True

    def test_init_worker_propagates_exclude_flag_false(self, monkeypatch):
        """_init_worker sets the worker-global exclude_tools flag to False."""
        monkeypatch.setattr(sglang_processor_module, "_w_prompt_renderer", None)
        _init_worker(MODEL, None, None, exclude_tools_when_tool_choice_none=False)
        assert sglang_processor_module._w_exclude_tools_when_tool_choice_none is False
        # Reset to default
        sglang_processor_module._w_exclude_tools_when_tool_choice_none = True

    @pytest.mark.parametrize("override", [None, "custom template"])
    def test_init_worker_renders_checkpoint_with_template_precedence(
        self, monkeypatch, tmp_path, override
    ):
        (tmp_path / "config.json").write_text('{"model_type": "deepseek_v41"}')

        class FakeTokenizer:
            chat_template = "checkpoint template"

            def apply_chat_template(self, messages, **kwargs):
                assert self.chat_template == override
                return [4, 5, 6]

        def render_recipe(request, *, spec, **kwargs):
            assert spec == "dsv41"
            return RenderedPrompt([1, 2, 3])

        monkeypatch.setattr(
            sglang_processor_module,
            "get_tokenizer",
            lambda *args, **kwargs: FakeTokenizer(),
        )
        monkeypatch.setattr(sglang_prompt_renderer_module, "recipe_renderer", object())
        monkeypatch.setattr(
            sglang_prompt_renderer_module, "render_recipe_prompt", render_recipe
        )
        monkeypatch.setattr(sglang_processor_module, "_w_prompt_renderer", None)
        _init_worker(
            str(tmp_path),
            None,
            None,
            chat_template=override,
            default_thinking_mode="disabled",
            structural_tag_mode="on",
            structural_tag_scope="always",
            structural_tag_schema="strict",
        )
        result = _preprocess_worker(
            {
                "model": "served-alias",
                "messages": [{"role": "user", "content": "Hello"}],
            },
            "served-alias",
            None,
        )
        assert result.prompt_token_ids == ([1, 2, 3] if override is None else [4, 5, 6])
        assert sglang_processor_module._w_default_thinking_mode == "disabled"
        assert sglang_processor_module._w_structural_tag_mode == "on"
        assert sglang_processor_module._w_structural_tag_scope == "always"
        assert sglang_processor_module._w_structural_tag_schema == "strict"

    def test_with_reasoning_parser(self, tokenizer):
        """Reasoning parser is attached to result."""
        result = preprocess_chat_request(
            {
                "model": MODEL,
                "messages": [{"role": "user", "content": "Hello"}],
            },
            tokenizer=tokenizer,
            tool_call_parser_name=None,
            reasoning_parser_name="qwen3",
        )
        assert result.reasoning_parser is not None

    def test_system_message(self, tokenizer):
        """System message is included in tokenization."""
        without_system = preprocess_chat_request(
            {
                "model": MODEL,
                "messages": [{"role": "user", "content": "Hello"}],
            },
            tokenizer=tokenizer,
            tool_call_parser_name=None,
            reasoning_parser_name=None,
        )
        with_system = preprocess_chat_request(
            {
                "model": MODEL,
                "messages": [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": "Hello"},
                ],
            },
            tokenizer=tokenizer,
            tool_call_parser_name=None,
            reasoning_parser_name=None,
        )
        assert len(with_system.prompt_token_ids) > len(without_system.prompt_token_ids)

    def test_deepseek_v4_uses_sglang_encoder_when_chat_template_missing(
        self, monkeypatch
    ):
        """DeepSeek-V4 uses SGLang's encoder instead of HF chat_template."""
        monkeypatch.setattr(sglang_prompt_renderer_module, "recipe_renderer", None)
        captured = {}
        fake_module = types.ModuleType("sglang.srt.entrypoints.openai.encoding_dsv4")

        def fake_encode_messages(messages, *, thinking_mode, reasoning_effort=None):
            captured["messages"] = messages
            captured["thinking_mode"] = thinking_mode
            captured["reasoning_effort"] = reasoning_effort
            return "<dsv4-prompt>"

        fake_module.encode_messages = fake_encode_messages
        monkeypatch.setitem(
            sys.modules,
            "sglang.srt.entrypoints.openai.encoding_dsv4",
            fake_module,
        )

        class NoTemplateTokenizer:
            chat_template = None

            def apply_chat_template(self, *args, **kwargs):
                raise AssertionError("apply_chat_template should not be called")

            def encode(self, prompt):
                assert prompt == "<dsv4-prompt>"
                return [1, 2, 3]

        request = {
            "model": "deepseek-ai/DeepSeek-V4-Pro",
            "messages": [{"role": "user", "content": "Hello"}],
            "chat_template_kwargs": {
                "thinking": True,
                "reasoning_effort": "max",
            },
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

        result = preprocess_chat_request(
            request,
            tokenizer=NoTemplateTokenizer(),
            tool_call_parser_name=None,
            reasoning_parser_name="deepseek-v4",
        )

        assert result.prompt_token_ids == [1, 2, 3]
        assert captured["thinking_mode"] == "thinking"
        assert captured["reasoning_effort"] == "max"
        assert captured["messages"][0]["role"] == "system"
        assert captured["messages"][0]["tools"][0]["function"]["name"] == "get_weather"
        assert captured["messages"][1]["role"] == "user"

    @pytest.mark.parametrize("chat_template", [None, "checkpoint template"])
    def test_deepseek_checkpoint_spec_overrides_model_alias(
        self, monkeypatch, tmp_path, chat_template
    ):
        (tmp_path / "config.json").write_text('{"model_type": "deepseek_v41"}')
        captured = {}

        def render(request, **kwargs):
            captured.update(kwargs)
            return RenderedPrompt([1, 2, 3])

        class CheckpointTokenizer:
            def __init__(self):
                self.chat_template = chat_template

            def apply_chat_template(self, *args, **kwargs):
                raise AssertionError("checkpoint recipe must take precedence")

        monkeypatch.setattr(sglang_prompt_renderer_module, "recipe_renderer", object())
        monkeypatch.setattr(
            sglang_prompt_renderer_module,
            "_render_deepseek_prompt",
            render,
        )
        tokenizer = CheckpointTokenizer()
        result = preprocess_chat_request(
            {
                "model": "deepseek-v4-prod",
                "messages": [{"role": "user", "content": "Hello"}],
                "chat_template_kwargs": {"thinking": False},
            },
            tokenizer=tokenizer,
            tool_call_parser_name=None,
            reasoning_parser_name=None,
            prompt_renderer=build_prompt_renderer(tokenizer, model_path=str(tmp_path)),
        )
        assert captured["spec"] == "dsv41"
        assert result.prompt_token_ids == [1, 2, 3]

    def test_deepseek_v41_rejects_legacy_v4_encoder(self, monkeypatch):
        monkeypatch.setattr(sglang_prompt_renderer_module, "recipe_renderer", None)
        with pytest.raises(ValueError, match="DeepSeek-V4.1 preprocessing requires"):
            sglang_prompt_renderer_module._render_deepseek_prompt(
                {}, messages=[], tokenizer=object(), template_tools=None, spec="dsv41"
            )

    def test_deepseek_v4_tool_call_arguments_reach_encoder_as_json_string(
        self, monkeypatch
    ):
        """Assistant tool_call arguments must reach the V4 encoder as a JSON
        string, not a dict.

        _materialize_messages parses ``arguments`` from the OpenAI-wire JSON
        string to a dict (for Jinja templates that iterate ``arguments|items``),
        but the V4 encoder's ``encode_arguments_to_dsml`` ``json.loads()``es a
        string; a dict trips its fallback into a single ``name="arguments"``
        parameter wrapping the whole object, which the model then imitates as a
        spurious nested ``{"arguments": {...}}`` call. The render path must
        re-serialize to a string.
        """
        monkeypatch.setattr(sglang_prompt_renderer_module, "recipe_renderer", None)
        captured = {}
        fake_module = types.ModuleType("sglang.srt.entrypoints.openai.encoding_dsv4")

        def fake_encode_messages(messages, *, thinking_mode, reasoning_effort=None):
            captured["messages"] = messages
            return "<dsv4-prompt>"

        fake_module.encode_messages = fake_encode_messages
        monkeypatch.setitem(
            sys.modules,
            "sglang.srt.entrypoints.openai.encoding_dsv4",
            fake_module,
        )

        class NoTemplateTokenizer:
            chat_template = None

            def apply_chat_template(self, *args, **kwargs):
                raise AssertionError("apply_chat_template should not be called")

            def encode(self, prompt):
                return [1, 2, 3]

        tool_args = {"city": "Paris", "unit": "celsius"}
        request = {
            "model": "deepseek-ai/DeepSeek-V4-Pro",
            "messages": [
                {"role": "user", "content": "Weather in Paris?"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "get_weather",
                                # OpenAI wire format: arguments is a JSON string.
                                "arguments": json.dumps(tool_args),
                            },
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "{}"},
                {"role": "user", "content": "And in Tokyo?"},
            ],
        }

        preprocess_chat_request(
            request,
            tokenizer=NoTemplateTokenizer(),
            tool_call_parser_name=None,
            reasoning_parser_name="deepseek-v4",
        )

        assistant = next(
            m for m in captured["messages"] if m.get("role") == "assistant"
        )
        args = assistant["tool_calls"][0]["function"]["arguments"]
        # Must arrive as the JSON *string* the V4 encoder expects (not a dict),
        # round-tripping to the original arguments.
        assert isinstance(args, str)
        assert json.loads(args) == tool_args

    def test_deepseek_v4_accepts_openai_thinking_payload(self, monkeypatch):
        """OpenAI-style thinking payload maps to DS-V4 thinking."""
        monkeypatch.setattr(sglang_prompt_renderer_module, "recipe_renderer", None)
        captured = {}
        fake_module = types.ModuleType("sglang.srt.entrypoints.openai.encoding_dsv4")

        def fake_encode_messages(messages, *, thinking_mode, reasoning_effort=None):
            captured["thinking_mode"] = thinking_mode
            captured["reasoning_effort"] = reasoning_effort
            return "<dsv4-prompt>"

        fake_module.encode_messages = fake_encode_messages
        monkeypatch.setitem(
            sys.modules,
            "sglang.srt.entrypoints.openai.encoding_dsv4",
            fake_module,
        )

        class NoTemplateTokenizer:
            chat_template = None

            def apply_chat_template(self, *args, **kwargs):
                raise AssertionError("apply_chat_template should not be called")

            def encode(self, prompt):
                assert prompt == "<dsv4-prompt>"
                return [1, 2, 3]

        request = {
            "model": "deepseek-ai/DeepSeek-V4-Pro",
            "messages": [{"role": "user", "content": "Hello"}],
            "chat_template_args": {**RESOLVED_ENABLED, "reasoning_effort": "max"},
            "reasoning_effort": "max",
        }

        result = preprocess_chat_request(
            request,
            tokenizer=NoTemplateTokenizer(),
            tool_call_parser_name=None,
            reasoning_parser_name="deepseek-v4",
        )

        assert result.prompt_token_ids == [1, 2, 3]
        assert captured["thinking_mode"] == "thinking"
        assert captured["reasoning_effort"] == "max"

    def test_openai_thinking_payload_reaches_generic_chat_template(self):
        """Root thinking payload is normalized before generic rendering."""
        captured = {}

        class CapturingTokenizer:
            chat_template = "template"

            def apply_chat_template(self, messages, **kwargs):
                captured["messages"] = messages
                captured["kwargs"] = kwargs
                return [1, 2, 3]

        request = {
            "model": "generic-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "chat_template_args": RESOLVED_ENABLED,
        }

        result = preprocess_chat_request(
            request,
            tokenizer=CapturingTokenizer(),
            tool_call_parser_name=None,
            reasoning_parser_name=None,
        )

        assert result.prompt_token_ids == [1, 2, 3]
        assert captured["kwargs"]["thinking"] is True
        assert captured["kwargs"]["enable_thinking"] is True
        assert captured["kwargs"]["thinking_mode"] == "enabled"
        assert result.request["chat_template_kwargs"]["thinking"] is True
        assert result.request["chat_template_kwargs"]["enable_thinking"] is True
        assert result.request["chat_template_kwargs"]["thinking_mode"] == "enabled"
        assert "chat_template_kwargs" not in request

    def test_reasoning_disabled_openai_inputs_set_qwen3_template_flags(self):
        captured = {}

        class CapturingTokenizer:
            chat_template = "template"

            def apply_chat_template(self, messages, **kwargs):
                captured["kwargs"] = kwargs
                return [1, 2, 3]

        request = {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Hello"}],
            "chat_template_args": RESOLVED_DISABLED,
        }

        result = preprocess_chat_request(
            request,
            tokenizer=CapturingTokenizer(),
            tool_call_parser_name=None,
            reasoning_parser_name="qwen3",
        )

        assert captured["kwargs"]["thinking"] is False
        assert captured["kwargs"]["enable_thinking"] is False
        assert captured["kwargs"]["thinking_mode"] == "disabled"
        assert result.request["chat_template_kwargs"]["thinking"] is False
        assert result.request["chat_template_kwargs"]["enable_thinking"] is False
        assert result.request["chat_template_kwargs"]["thinking_mode"] == "disabled"
        assert result.force_reasoning is False

    def test_reasoning_effort_none_keeps_explicit_template_flags(self):
        captured = {}

        class CapturingTokenizer:
            chat_template = "template"

            def apply_chat_template(self, messages, **kwargs):
                captured["kwargs"] = kwargs
                return [1, 2, 3]

        request = {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Hello"}],
            "chat_template_kwargs": {
                "thinking": True,
                "enable_thinking": True,
            },
            "reasoning_effort": "none",
        }

        result = preprocess_chat_request(
            request,
            tokenizer=CapturingTokenizer(),
            tool_call_parser_name=None,
            reasoning_parser_name="qwen3",
        )

        assert captured["kwargs"]["thinking"] is True
        assert captured["kwargs"]["enable_thinking"] is True
        assert result.request["chat_template_kwargs"]["thinking"] is True
        assert result.request["chat_template_kwargs"]["enable_thinking"] is True
        assert result.force_reasoning is True

    def test_default_thinking_mode_disabled_reaches_generic_chat_template(self):
        captured = {}

        class CapturingTokenizer:
            chat_template = "template"

            def apply_chat_template(self, messages, **kwargs):
                captured["kwargs"] = kwargs
                return [1, 2, 3]

        request = {
            "model": "generic-model",
            "messages": [{"role": "user", "content": "Hello"}],
        }

        result = preprocess_chat_request(
            request,
            tokenizer=CapturingTokenizer(),
            tool_call_parser_name=None,
            reasoning_parser_name=None,
            default_thinking_mode="disabled",
        )

        assert result.prompt_token_ids == [1, 2, 3]
        assert captured["kwargs"]["thinking"] is False
        assert captured["kwargs"]["enable_thinking"] is False
        assert captured["kwargs"]["thinking_mode"] == "disabled"
        assert result.request["chat_template_kwargs"]["thinking_mode"] == "disabled"
        assert "chat_template_kwargs" not in request

    def test_default_thinking_mode_does_not_override_request_kwargs(self):
        captured = {}

        class CapturingTokenizer:
            chat_template = "template"

            def apply_chat_template(self, messages, **kwargs):
                captured["kwargs"] = kwargs
                return [1, 2, 3]

        result = preprocess_chat_request(
            {
                "model": "generic-model",
                "messages": [{"role": "user", "content": "Hello"}],
                "chat_template_kwargs": {"enable_thinking": True},
            },
            tokenizer=CapturingTokenizer(),
            tool_call_parser_name=None,
            reasoning_parser_name=None,
            default_thinking_mode="disabled",
        )

        assert result.prompt_token_ids == [1, 2, 3]
        assert captured["kwargs"]["enable_thinking"] is True
        assert "thinking" not in captured["kwargs"]
        assert "thinking_mode" not in captured["kwargs"]

    def test_default_thinking_mode_does_not_override_pythonized_args(self):
        captured = {}

        class CapturingTokenizer:
            chat_template = "template"

            def apply_chat_template(self, messages, **kwargs):
                captured["kwargs"] = kwargs
                return [1, 2, 3]

        result = preprocess_chat_request(
            {
                "model": "generic-model",
                "messages": [{"role": "user", "content": "Hello"}],
                "chat_template_args": {"enable_thinking": True},
            },
            tokenizer=CapturingTokenizer(),
            tool_call_parser_name=None,
            reasoning_parser_name=None,
            default_thinking_mode="disabled",
        )

        assert result.prompt_token_ids == [1, 2, 3]
        assert captured["kwargs"]["enable_thinking"] is True
        assert "thinking" not in captured["kwargs"]
        assert "thinking_mode" not in captured["kwargs"]

    def test_null_root_thinking_does_not_suppress_deployment_default(self):
        captured = {}

        class CapturingTokenizer:
            chat_template = "template"

            def apply_chat_template(self, messages, **kwargs):
                captured["kwargs"] = kwargs
                return [1, 2, 3]

        preprocess_chat_request(
            {
                "model": "generic-model",
                "messages": [{"role": "user", "content": "Hello"}],
                "thinking": None,
            },
            tokenizer=CapturingTokenizer(),
            tool_call_parser_name=None,
            reasoning_parser_name=None,
            default_thinking_mode="disabled",
        )

        assert captured["kwargs"]["enable_thinking"] is False

    def test_reasoning_effort_takes_precedence_over_deployment_default(self):
        captured = {}

        class CapturingTokenizer:
            chat_template = "template"

            def apply_chat_template(self, messages, **kwargs):
                captured["kwargs"] = kwargs
                return [1, 2, 3]

        preprocess_chat_request(
            {
                "model": "generic-model",
                "messages": [{"role": "user", "content": "Hello"}],
                "reasoning_effort": "high",
            },
            tokenizer=CapturingTokenizer(),
            tool_call_parser_name=None,
            reasoning_parser_name=None,
            default_thinking_mode="disabled",
        )

        assert captured["kwargs"]["reasoning_effort"] == "high"
        assert "thinking" not in captured["kwargs"]
        assert "enable_thinking" not in captured["kwargs"]
        assert "thinking_mode" not in captured["kwargs"]

    def test_deepseek_v4_named_tool_choice_filters_encoder_tools(self, monkeypatch):
        monkeypatch.setattr(sglang_prompt_renderer_module, "recipe_renderer", None)
        captured = {}
        fake_module = types.ModuleType("sglang.srt.entrypoints.openai.encoding_dsv4")

        def fake_encode_messages(messages, *, thinking_mode, reasoning_effort=None):
            captured["messages"] = messages
            return "<dsv4-prompt>"

        fake_module.encode_messages = fake_encode_messages
        monkeypatch.setitem(
            sys.modules,
            "sglang.srt.entrypoints.openai.encoding_dsv4",
            fake_module,
        )

        class NoTemplateTokenizer:
            chat_template = None

            def encode(self, prompt):
                return [1]

        request = {
            "model": "deepseek-ai/DeepSeek-V4-Pro",
            "messages": [{"role": "user", "content": "Hello"}],
            "tools": [
                {
                    "type": "function",
                    "function": {"name": "get_weather", "parameters": {}},
                },
                {
                    "type": "function",
                    "function": {"name": "get_time", "parameters": {}},
                },
            ],
            "tool_choice": {
                "type": "function",
                "function": {"name": "get_time"},
            },
        }

        preprocess_chat_request(
            request,
            tokenizer=NoTemplateTokenizer(),
            tool_call_parser_name=None,
            reasoning_parser_name="deepseek-v4",
        )

        tools = captured["messages"][0]["tools"]
        assert [tool["function"]["name"] for tool in tools] == ["get_time"]

    def test_deepseek_v4_respects_existing_chat_template(self, monkeypatch):
        monkeypatch.setattr(sglang_prompt_renderer_module, "recipe_renderer", object())
        fake_module = types.ModuleType("sglang.srt.entrypoints.openai.encoding_dsv4")

        def fake_encode_messages(messages, *, thinking_mode, reasoning_effort=None):
            raise AssertionError("encoding_dsv4 should not be called")

        fake_module.encode_messages = fake_encode_messages
        monkeypatch.setitem(
            sys.modules,
            "sglang.srt.entrypoints.openai.encoding_dsv4",
            fake_module,
        )

        class TemplateTokenizer:
            chat_template = (
                "{% for message in messages %}{{ message.content }}{% endfor %}"
            )

            def apply_chat_template(self, messages, **kwargs):
                assert kwargs["add_generation_prompt"] is True
                assert kwargs["tokenize"] is True
                return [4, 5, 6]

            def encode(self, prompt):
                raise AssertionError("encode should not be called")

        result = preprocess_chat_request(
            {
                "model": "deepseek-ai/DeepSeek-V4-Pro",
                "messages": [{"role": "user", "content": "Hello"}],
            },
            tokenizer=TemplateTokenizer(),
            tool_call_parser_name=None,
            reasoning_parser_name=None,
        )

        assert result.prompt_token_ids == [4, 5, 6]

    def test_deepseek_v4_normalizes_none_content_without_mutating_request(
        self, monkeypatch
    ):
        monkeypatch.setattr(sglang_prompt_renderer_module, "recipe_renderer", None)
        captured = {}
        fake_module = types.ModuleType("sglang.srt.entrypoints.openai.encoding_dsv4")

        def fake_encode_messages(messages, *, thinking_mode, reasoning_effort=None):
            captured["messages"] = messages
            return "<dsv4-prompt>"

        fake_module.encode_messages = fake_encode_messages
        monkeypatch.setitem(
            sys.modules,
            "sglang.srt.entrypoints.openai.encoding_dsv4",
            fake_module,
        )

        class NoTemplateTokenizer:
            chat_template = None

            def encode(self, prompt):
                return [7]

        request = {
            "model": "deepseek-ai/DeepSeek-V4-Pro",
            "messages": [{"role": "assistant", "content": None}],
        }

        result = preprocess_chat_request(
            request,
            tokenizer=NoTemplateTokenizer(),
            tool_call_parser_name=None,
            reasoning_parser_name=None,
        )

        assert result.prompt_token_ids == [7]
        assert captured["messages"] == [{"role": "assistant", "content": ""}]
        assert request["messages"] == [{"role": "assistant", "content": None}]

    def test_deepseek_v4_tool_choice_none_strips_encoder_tools(self, monkeypatch):
        monkeypatch.setattr(sglang_prompt_renderer_module, "recipe_renderer", None)
        captured = {}
        fake_module = types.ModuleType("sglang.srt.entrypoints.openai.encoding_dsv4")

        def fake_encode_messages(messages, *, thinking_mode, reasoning_effort=None):
            captured["messages"] = messages
            return "<dsv4-prompt>"

        fake_module.encode_messages = fake_encode_messages
        monkeypatch.setitem(
            sys.modules,
            "sglang.srt.entrypoints.openai.encoding_dsv4",
            fake_module,
        )

        class NoTemplateTokenizer:
            chat_template = None

            def encode(self, prompt):
                return [8]

        preprocess_chat_request(
            {
                "model": "deepseek-ai/DeepSeek-V4-Pro",
                "messages": [{"role": "system", "content": "Stay terse."}],
                "tools": [
                    {
                        "type": "function",
                        "function": {"name": "get_weather", "parameters": {}},
                    }
                ],
                "tool_choice": "none",
            },
            tokenizer=NoTemplateTokenizer(),
            tool_call_parser_name=None,
            reasoning_parser_name=None,
            exclude_tools_when_tool_choice_none=True,
        )

        assert "tools" not in captured["messages"][0]

    @pytest.mark.parametrize("key", ["chat_template_kwargs", "chat_template_args"])
    def test_enable_thinking_false_forwarded_to_template(self, tokenizer, key):
        """enable_thinking=False reaches apply_chat_template via both key aliases."""
        tokenizer = copy.copy(tokenizer)
        captured = {}
        original_apply = tokenizer.apply_chat_template

        def spy_apply(messages, **kwargs):
            captured.update(kwargs)
            return original_apply(messages, **kwargs)

        tokenizer.apply_chat_template = spy_apply
        try:
            request = {
                "model": MODEL,
                "messages": [{"role": "user", "content": "Hello"}],
                key: {"enable_thinking": False},
            }
            result = preprocess_chat_request(
                request,
                tokenizer=tokenizer,
                tool_call_parser_name=None,
                reasoning_parser_name="qwen3",
            )
            assert captured.get("enable_thinking") is False
            assert result.force_reasoning is False
        finally:
            tokenizer.apply_chat_template = original_apply

    def test_qwen3_defaults_to_thinking_mode(self, tokenizer):
        """Without enable_thinking=False, qwen3 defaults to force_reasoning=True."""
        result = preprocess_chat_request(
            {"model": MODEL, "messages": [{"role": "user", "content": "Hello"}]},
            tokenizer=tokenizer,
            tool_call_parser_name=None,
            reasoning_parser_name="qwen3",
        )
        assert result.force_reasoning is True
        assert result.reasoning_parser is not None

    def test_qwen3_thinking_budget_is_ignored_with_explicit_thinking_opt_out(
        self, tokenizer
    ):
        request = {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Hello"}],
            "chat_template_kwargs": {"enable_thinking": False},
            "thinking_token_budget": 32,
        }
        pre = preprocess_chat_request(
            request,
            tokenizer=tokenizer,
            tool_call_parser_name=None,
            reasoning_parser_name="qwen3",
        )

        assert pre.force_reasoning is False
        result = _build_dynamo_preproc(
            request,
            pre.prompt_token_ids,
            MODEL,
            None,
            force_reasoning=pre.force_reasoning,
        )
        assert result["stop_conditions"]["max_thinking_tokens"] == 32
        assert result["require_reasoning"] is False

    # Only the explicit case is covered: with no `thinking` key we deliberately
    # do NOT materialize one, so the K3 chat template applies its own default
    # (measured: an unset `thinking` renders byte-identically to `thinking=True`).
    # The parser reaches the same conclusion independently via
    # `_THINKING_BY_DEFAULT`, so template and parser agree without our help.
    @pytest.mark.parametrize(
        ("chat_template_kwargs", "expected"),
        [
            ({"thinking": False}, False),
        ],
    )
    def test_kimi_k3_template_and_parser_share_thinking_state(
        self,
        monkeypatch,
        chat_template_kwargs,
        expected,
    ):
        captured = {}

        class CapturingTokenizer:
            chat_template = "template"

            def apply_chat_template(self, messages, **kwargs):
                captured["kwargs"] = kwargs
                return [1, 2, 3]

        def fake_create_parsers(*args, force_reasoning=False, **kwargs):
            return None, types.SimpleNamespace(force_reasoning=force_reasoning)

        monkeypatch.setattr(
            sglang_prepost_module,
            "create_parsers",
            fake_create_parsers,
        )

        result = preprocess_chat_request(
            {
                "model": "moonshotai/Kimi-K3",
                "messages": [{"role": "user", "content": "Hello"}],
                "chat_template_kwargs": chat_template_kwargs,
            },
            tokenizer=CapturingTokenizer(),
            tool_call_parser_name=None,
            reasoning_parser_name="kimi_k3",
        )

        assert captured["kwargs"]["thinking"] is expected
        assert result.request["chat_template_kwargs"]["thinking"] is expected
        assert result.force_reasoning is expected
        assert result.reasoning_parser.force_reasoning is expected

    @pytest.mark.multimodal
    @pytest.mark.parametrize("native_renderer", [False, True])
    def test_kimi_k3_normalizes_template_media_but_forwards_original_url(
        self,
        monkeypatch,
        native_renderer,
    ):
        captured = {}

        class CapturingTokenizer:
            chat_template = None if native_renderer else "template"

            def apply_chat_template(self, messages, **kwargs):
                captured["messages"] = messages
                return [1, 2, 3]

        def normalize_for_template(message, *args, **kwargs):
            normalized = copy.deepcopy(message)
            for part in normalized.get("content", []):
                if part.get("type") == "image_url":
                    part["type"] = "image"
            return normalized

        monkeypatch.setattr(
            sglang_prompt_renderer_module,
            "process_content_for_template_format",
            normalize_for_template,
        )
        request = {
            "model": "moonshotai/Kimi-K3",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe this image"},
                        {
                            "type": "image_url",
                            "image_url": {"url": "https://example.com/k3.png"},
                        },
                    ],
                }
            ],
        }
        positional_history = copy.deepcopy(request["messages"])
        positional_history[0]["content"][1]["image_url"][
            "url"
        ] = "https://example.com/replayed.png"
        request["positional_tool_history"] = positional_history

        result = preprocess_chat_request(
            request,
            tokenizer=CapturingTokenizer(),
            tool_call_parser_name=None,
            reasoning_parser_name=None,
        )
        dynamo_preproc = _build_dynamo_preproc(
            request,
            result.prompt_token_ids,
            request["model"],
            None,
            positional_tool_history=result.positional_tool_history,
        )

        expected_url = (
            "https://example.com/replayed.png"
            if native_renderer
            else "https://example.com/k3.png"
        )
        assert captured["messages"][0]["content"][1]["type"] == "image"
        assert captured["messages"][0]["content"][1]["image_url"]["url"] == expected_url
        assert request["messages"][0]["content"][1]["type"] == "image_url"
        assert dynamo_preproc["multi_modal_data"] == {
            "image_url": [{"Url": expected_url}]
        }

    def _preprocess_with_kimi_k3_template_capture(
        self,
        monkeypatch,
        request,
        *,
        chat_template=None,
        mutate_template_kwargs=None,
        tool_call_parser_name=None,
        reasoning_parser_name="kimi_k3",
        cached_renderer=False,
        renderer_chat_template=None,
    ):
        captured = {}

        class CapturingTokenizer:
            def apply_chat_template(self, messages, **kwargs):
                captured["messages"] = messages
                captured["kwargs"] = kwargs
                if mutate_template_kwargs is not None:
                    mutate_template_kwargs(kwargs)
                return [1, 2, 3]

        CapturingTokenizer.chat_template = chat_template

        def fake_create_parsers(*args, force_reasoning=False, **kwargs):
            return None, types.SimpleNamespace(force_reasoning=force_reasoning)

        monkeypatch.setattr(
            sglang_prepost_module,
            "create_parsers",
            fake_create_parsers,
        )
        monkeypatch.setattr(
            sglang_prompt_renderer_module,
            "process_content_for_template_format",
            lambda message, *args, **kwargs: message,
        )

        tokenizer = CapturingTokenizer()
        prompt_renderer = (
            build_prompt_renderer(
                tokenizer,
                chat_template=renderer_chat_template,
                tool_call_parser_name=tool_call_parser_name,
                reasoning_parser_name=reasoning_parser_name,
            )
            if cached_renderer
            else None
        )
        result = preprocess_chat_request(
            request,
            tokenizer=tokenizer,
            tool_call_parser_name=tool_call_parser_name,
            reasoning_parser_name=reasoning_parser_name,
            prompt_renderer=prompt_renderer,
        )
        return result, captured

    def test_kimi_k3_forwards_required_choice_response_format_and_effort(
        self, monkeypatch
    ):
        request = {
            "model": "moonshotai/Kimi-K3",
            "messages": [{"role": "user", "content": "Hello"}],
            "tools": [parity_tool()],
            "tool_choice": "required",
            "response_format": {"type": "json_object"},
            "reasoning_effort": "high",
        }

        _, captured = self._preprocess_with_kimi_k3_template_capture(
            monkeypatch, request
        )
        kwargs = captured["kwargs"]

        assert kwargs["tool_choice"] == "required"
        assert kwargs["response_format"] == {"type": "json_object"}
        assert kwargs["thinking_effort"] == "high"
        assert "reasoning_effort" not in kwargs
        assert kwargs["tokenize"] is True
        assert kwargs["return_dict"] is False
        assert len(captured["messages"]) == 1

    @pytest.mark.parametrize("structural_tag_mode", ["off", "on"])
    @pytest.mark.parametrize("choice", ["required", "named"])
    def test_kimi_k3_forced_choice_keeps_guidance_and_parser_paired(
        self, structural_tag_mode, choice
    ):
        class NativeTokenizer:
            chat_template = None

            def apply_chat_template(self, messages, **kwargs):
                return [1, 2, 3]

        request = {
            "model": "moonshotai/Kimi-K3.1-Pro",
            "messages": [{"role": "user", "content": "Weather in Paris?"}],
            "tools": [parity_tool()],
            "tool_choice": tool_choice_value(choice),
            "chat_template_kwargs": {"thinking": False},
        }
        result = preprocess_chat_request(
            request,
            tokenizer=NativeTokenizer(),
            tool_call_parser_name="kimi_k3",
            reasoning_parser_name="kimi_k3",
            structural_tag_mode=structural_tag_mode,
        )

        assert result.guided_decoding is not None
        if structural_tag_mode == "off":
            assert set(result.guided_decoding) == {"json"}
            assert isinstance(result.tool_call_parser, JsonArrayParser)
            payload = '[{"name":"get_weather","parameters":{"city":"Paris"}}]'
            # Dynamo reparses JSON-array output at finish time via this helper.
            calls = _parse_json_array_buffer(payload)
        else:
            assert set(result.guided_decoding) == {"structural_tag"}
            assert isinstance(result.tool_call_parser, FunctionCallParser)
            payload = (
                '<|open|>tools<|sep|><|open|>call tool="get_weather" index="1"<|sep|>'
                '<|open|>argument key="city" type="string"<|sep|>Paris'
                "<|close|>argument<|sep|><|close|>call<|sep|><|close|>tools<|sep|>"
            )
            _, calls = result.tool_call_parser.parse_non_stream(payload)
        assert len(calls) == 1
        assert calls[0].name == "get_weather"
        assert json.loads(calls[0].parameters) == {"city": "Paris"}

    def test_kimi_k3_named_choice_renders_forced_call_without_filtering_tools(
        self, monkeypatch
    ):
        request = {
            "model": "moonshotai/Kimi-K3",
            "messages": [{"role": "user", "content": "Hello"}],
            "tools": [
                parity_tool(),
                {
                    "type": "function",
                    "function": {"name": "get_time", "parameters": {}},
                },
            ],
            "tool_choice": {
                "type": "function",
                "function": {"name": "get_weather"},
            },
        }

        _, captured = self._preprocess_with_kimi_k3_template_capture(
            monkeypatch, request
        )
        kwargs = captured["kwargs"]

        assert "tool_choice" not in kwargs
        assert kwargs["thinking"] is False
        assert kwargs["enable_thinking"] is False
        assert [tool["function"]["name"] for tool in kwargs["tools"]] == [
            "get_weather",
            "get_time",
        ]
        assert captured["messages"][-1] == {
            "role": "system",
            "content": (
                "The system is invoked with `tool_choice=specified`.\n"
                "You MUST call the tool `get_weather` in the next message."
            ),
        }
        assert len(request["messages"]) == 1

    def test_kimi_k3_developer_tools_render_as_system_without_mutating_request(
        self, monkeypatch
    ):
        request = {
            "model": "moonshotai/Kimi-K3",
            "messages": [
                {
                    "role": "developer",
                    "content": "Use the declared tools.",
                    "tools": [parity_tool()],
                },
                {"role": "user", "content": "Hello"},
            ],
            "tool_choice": "auto",
        }
        original_messages = copy.deepcopy(request["messages"])

        _, captured = self._preprocess_with_kimi_k3_template_capture(
            monkeypatch, request
        )

        assert captured["messages"][0]["role"] == "system"
        assert request["messages"] == original_messages

    def test_kimi_k3_does_not_forward_none_without_tools(self, monkeypatch):
        request = {
            "model": "moonshotai/Kimi-K3",
            "messages": [{"role": "user", "content": "Hello"}],
            "tool_choice": "none",
        }

        _, captured = self._preprocess_with_kimi_k3_template_capture(
            monkeypatch, request
        )

        assert "tool_choice" not in captured["kwargs"]
        assert "tools" not in captured["kwargs"]

    def test_kimi_k3_forwards_none_with_tools(self, monkeypatch):
        request = {
            "model": "moonshotai/Kimi-K3",
            "messages": [{"role": "user", "content": "Hello"}],
            "tools": [parity_tool()],
            "tool_choice": "none",
        }

        _, captured = self._preprocess_with_kimi_k3_template_capture(
            monkeypatch, request
        )

        assert captured["kwargs"]["tool_choice"] == "none"

    def test_kimi_k3_rejects_required_without_tools(self, monkeypatch):
        request = {
            "model": "moonshotai/Kimi-K3",
            "messages": [{"role": "user", "content": "Hello"}],
            "tool_choice": "required",
        }

        with pytest.raises(
            PreprocessError, match='tool_choice is "required" but tools is empty'
        ):
            self._preprocess_with_kimi_k3_template_capture(monkeypatch, request)

    def test_kimi_k3_rejects_unsupported_effort(self, monkeypatch):
        request = {
            "model": "moonshotai/Kimi-K3",
            "messages": [{"role": "user", "content": "Hello"}],
            "reasoning_effort": "medium",
        }

        with pytest.raises(
            PreprocessError,
            match=(
                r"Kimi K3 does not support reasoning_effort='medium'; "
                r"supported values are 'low', 'high', and 'max'"
            ),
        ):
            self._preprocess_with_kimi_k3_template_capture(monkeypatch, request)

    def test_kimi_k3_rejects_unsupported_explicit_thinking_effort(self, monkeypatch):
        request = {
            "model": "moonshotai/Kimi-K3",
            "messages": [{"role": "user", "content": "Hello"}],
            "chat_template_kwargs": {"thinking_effort": "medium"},
        }

        with pytest.raises(
            PreprocessError,
            match=(
                r"Kimi K3 does not support thinking_effort='medium'; "
                r"supported values are 'low', 'high', and 'max'"
            ),
        ):
            self._preprocess_with_kimi_k3_template_capture(monkeypatch, request)

    def test_kimi_k3_reasoning_effort_none_does_not_set_an_effort(self, monkeypatch):
        request = {
            "model": "moonshotai/Kimi-K3",
            "messages": [{"role": "user", "content": "Hello"}],
            "reasoning_effort": "none",
            "chat_template_kwargs": {"thinking": False},
        }

        _, captured = self._preprocess_with_kimi_k3_template_capture(
            monkeypatch, request
        )

        assert "thinking_effort" not in captured["kwargs"]
        assert "reasoning_effort" not in captured["kwargs"]

    def test_kimi_k3_explicit_thinking_effort_wins_over_root_effort(self, monkeypatch):
        request = {
            "model": "moonshotai/Kimi-K3",
            "messages": [{"role": "user", "content": "Hello"}],
            "reasoning_effort": "high",
            "chat_template_kwargs": {"thinking_effort": "low"},
        }

        _, captured = self._preprocess_with_kimi_k3_template_capture(
            monkeypatch, request
        )

        assert captured["kwargs"]["thinking_effort"] == "low"
        assert "reasoning_effort" not in captured["kwargs"]

    @pytest.mark.parametrize("cached_renderer", [False, True])
    @pytest.mark.parametrize("explicit_null", [False, True])
    def test_kimi_k3_preserves_null_versus_omitted_effort(
        self, monkeypatch, cached_renderer, explicit_null
    ):
        request = {
            "model": "moonshotai/Kimi-K3.1-Pro",
            "messages": [{"role": "user", "content": "Hello"}],
        }
        if explicit_null:
            request["reasoning_effort"] = "high"
            request["chat_template_kwargs"] = {"thinking_effort": None}
        original = copy.deepcopy(request)

        _, captured = self._preprocess_with_kimi_k3_template_capture(
            monkeypatch, request, cached_renderer=cached_renderer
        )

        kwargs = captured["kwargs"]
        assert ("thinking_effort" in kwargs) is explicit_null
        if explicit_null:
            assert kwargs["thinking_effort"] is None
        assert "reasoning_effort" not in kwargs
        assert request == original

    @pytest.mark.parametrize("effort_key", ["thinking_effort", "reasoning_effort"])
    @pytest.mark.parametrize("effort", [[], {}])
    @pytest.mark.parametrize("thinking_disabled", [False, True])
    def test_kimi_k3_nonstring_effort_respects_thinking_mode(
        self, monkeypatch, effort_key, effort, thinking_disabled
    ):
        request = {
            "model": "moonshotai/Kimi-K3",
            "messages": [{"role": "user", "content": "Hello"}],
            "chat_template_kwargs": {"thinking": not thinking_disabled},
        }
        if effort_key == "thinking_effort":
            request["chat_template_kwargs"][effort_key] = effort
        else:
            request[effort_key] = effort

        if thinking_disabled:
            result, _ = self._preprocess_with_kimi_k3_template_capture(
                monkeypatch, request
            )
            assert result.force_reasoning is False
        else:
            with pytest.raises(
                PreprocessError, match=f"does not support {effort_key}="
            ):
                self._preprocess_with_kimi_k3_template_capture(monkeypatch, request)

    @pytest.mark.parametrize(
        ("model", "tool_parser", "reasoning_parser", "is_kimi"),
        [
            ("moonshotai/Kimi-K3.1-Pro", None, None, True),
            ("team/Kimi--K3", None, None, True),
            ("local-model", "kimi_k3", None, True),
            ("local-model", None, "kimi-k3", True),
            ("moonshotai/Kimi-K2.5", None, "kimi_k2", False),
            ("generic-model", None, None, False),
        ],
    )
    def test_kimi_k3_cached_renderer_selects_by_request_or_parser_hints(
        self, monkeypatch, model, tool_parser, reasoning_parser, is_kimi
    ):
        request = {
            "model": model,
            "messages": [{"role": "developer", "content": "Hello"}],
            "positional_tool_history": [
                {"role": "developer", "content": "Positional view"}
            ],
            "reasoning_effort": "high",
        }

        _, captured = self._preprocess_with_kimi_k3_template_capture(
            monkeypatch,
            request,
            tool_call_parser_name=tool_parser,
            reasoning_parser_name=reasoning_parser,
            cached_renderer=True,
        )

        assert captured["messages"][0]["role"] == ("system" if is_kimi else "developer")
        assert captured["messages"][0]["content"] == (
            "Positional view" if is_kimi else "Hello"
        )
        assert (
            captured["kwargs"].get("thinking_effort" if is_kimi else "reasoning_effort")
            == "high"
        )
        assert ("return_dict" in captured["kwargs"]) is is_kimi

    def test_kimi_k3_explicit_jinja_renderer_bypasses_native_preprocessing(
        self, monkeypatch
    ):
        request = {
            "model": "moonshotai/Kimi-K3",
            "messages": [{"role": "developer", "content": "Hello"}],
            "positional_tool_history": [
                {"role": "developer", "content": "Positional view"}
            ],
            "tools": [
                parity_tool(),
                {"type": "function", "function": {"name": "get_time"}},
            ],
            "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
            "chat_template_kwargs": {"thinking": True},
            "reasoning_effort": "high",
        }

        result, captured = self._preprocess_with_kimi_k3_template_capture(
            monkeypatch,
            request,
            cached_renderer=True,
            renderer_chat_template="custom-template",
        )

        assert captured["messages"] == request["messages"]
        assert result.force_reasoning is True
        assert captured["kwargs"]["thinking"] is True
        assert captured["kwargs"]["reasoning_effort"] == "high"
        assert "thinking_effort" not in captured["kwargs"]
        assert "return_dict" not in captured["kwargs"]
        assert [tool["function"]["name"] for tool in captured["kwargs"]["tools"]] == [
            "get_weather"
        ]

    def test_kimi_k3_template_kwargs_override_controls_not_token_output_shape(
        self, monkeypatch
    ):
        request = {
            "model": "moonshotai/Kimi-K3",
            "messages": [{"role": "user", "content": "Hello"}],
            "tools": [parity_tool()],
            "tool_choice": "required",
            "response_format": {"type": "json_object"},
            "chat_template_kwargs": {
                "tool_choice": "none",
                "response_format": {"type": "text"},
                "tokenize": False,
                "return_dict": True,
            },
        }

        _, captured = self._preprocess_with_kimi_k3_template_capture(
            monkeypatch, request
        )

        assert captured["kwargs"]["tool_choice"] == "none"
        assert captured["kwargs"]["response_format"] == {"type": "text"}
        assert captured["kwargs"]["tokenize"] is True
        assert captured["kwargs"]["return_dict"] is False

    def test_kimi_k3_jinja_template_keeps_openai_reasoning_effort(self, monkeypatch):
        request = {
            "model": "moonshotai/Kimi-K3",
            "messages": [{"role": "user", "content": "Hello"}],
            "tools": [parity_tool()],
            "tool_choice": "required",
            "response_format": {"type": "json_object"},
            "reasoning_effort": "high",
        }

        _, captured = self._preprocess_with_kimi_k3_template_capture(
            monkeypatch, request, chat_template="template"
        )
        kwargs = captured["kwargs"]

        assert kwargs["reasoning_effort"] == "high"
        assert "thinking_effort" not in kwargs
        assert "tool_choice" not in kwargs
        assert "response_format" not in kwargs
        assert "return_dict" not in kwargs

    def test_kimi_k3_forwards_json_schema_response_format(self, monkeypatch):
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "schema": {
                    "type": "object",
                    "properties": {"answer": {"type": "string"}},
                    "required": ["answer"],
                },
            },
        }
        request = {
            "model": "moonshotai/Kimi-K3",
            "messages": [{"role": "user", "content": "Hello"}],
            "response_format": response_format,
        }

        _, captured = self._preprocess_with_kimi_k3_template_capture(
            monkeypatch, request
        )

        assert captured["kwargs"]["response_format"] == response_format

    def test_kimi_k3_tokenizer_cannot_mutate_request_response_format(self, monkeypatch):
        request = {
            "model": "moonshotai/Kimi-K3",
            "messages": [{"role": "user", "content": "Hello"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "answer",
                    "schema": {"type": "object"},
                },
            },
        }
        original_response_format = copy.deepcopy(request["response_format"])

        def mutate_response_format(kwargs):
            forwarded = kwargs["response_format"]
            forwarded["type"] = "mutated"
            forwarded["json_schema"]["schema"]["type"] = "string"

        self._preprocess_with_kimi_k3_template_capture(
            monkeypatch,
            request,
            mutate_template_kwargs=mutate_response_format,
        )

        assert request["response_format"] == original_response_format

    @pytest.mark.timeout(180)
    @pytest.mark.parametrize("truncation_side", ["left", "right"])
    def test_kimi_k3_sparse_result_real_tokenizer(self, truncation_side, monkeypatch):
        # A model marker would make the shared predownload fixture fetch weights.
        monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
        monkeypatch.setattr(hf_constants, "HF_HUB_OFFLINE", False)
        local_dir = snapshot_download(
            "moonshotai/Kimi-K3",
            allow_patterns=[
                "*.json",
                "*.py",
                "*.tiktoken",
                "*.model",
                "*.jinja",
                "*.txt",
            ],
        )
        tokenizer = AutoTokenizer.from_pretrained(
            local_dir, trust_remote_code=True, local_files_only=True
        )
        tokenizer.truncation_side = truncation_side
        history = [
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
        ]
        request = {
            "model": "moonshotai/Kimi-K3",
            "messages": history,
            "positional_tool_history": history,
            "positional_tool_result_indices": [[0, 2]],
            "chat_template_kwargs": {"thinking": False},
        }
        result = preprocess_chat_request(
            request,
            tokenizer=tokenizer,
            tool_call_parser_name=None,
            reasoning_parser_name="kimi_k3",
        )
        prompt = tokenizer.decode(result.prompt_token_ids, skip_special_tokens=False)
        expected = (
            '<|open|>message role="tool" tool="read_b" index="2"' "<|sep|>result b"
        )
        assert expected in prompt, prompt
        assert 'tool="read_b" index="1"' not in prompt, prompt

        limit = len(result.prompt_token_ids) - 1
        request["chat_template_kwargs"].update(truncation=True, max_length=limit)
        truncated = preprocess_chat_request(
            request,
            tokenizer=tokenizer,
            tool_call_parser_name=None,
            reasoning_parser_name="kimi_k3",
        )
        assert truncated.prompt_token_ids == (
            result.prompt_token_ids[-limit:]
            if truncation_side == "left"
            else result.prompt_token_ids[:limit]
        )
        truncated_prompt = tokenizer.decode(
            truncated.prompt_token_ids, skip_special_tokens=False
        )
        assert expected in truncated_prompt, truncated_prompt

    @pytest.mark.parametrize(
        ("profile", "results", "result_indices", "expected_index"),
        [
            ("sparse", ["b"], [[0, 2]], ["2"]),
            # Rust sorts reversed results into call order, so nothing is corrected.
            ("reversed", ["a", "b"], None, ["1", "2"]),
            ("missing_index", ["b"], [[0, 2]], None),
            ("truncated_prefix", ["b"], [[1, 2]], []),
            ("truncated_suffix", ["b"], [[1, 2]], ["2"]),
        ],
    )
    def test_kimi_k3_tool_result_keeps_call_index(
        self, profile, results, result_indices, expected_index
    ):
        open_id, sep_id = 1_000_001, 1_000_002

        class SegmentTokenizer:
            """Encodes like K3: one id per character, tag delimiters special."""

            chat_template = None
            truncation_side = "left" if profile == "truncated_suffix" else "right"

            def convert_tokens_to_ids(self, tokens):
                return [{"<|open|>": open_id, "<|sep|>": sep_id}[t] for t in tokens]

            def encode(self, text):
                return [ord(ch) for ch in text]

            def decode(self, ids):
                special = {open_id: "<|open|>", sep_id: "<|sep|>"}
                return "".join(special.get(i, chr(i)) for i in ids)

            def tag(self, header):
                return [open_id, *self.encode(header), sep_id]

            def apply_chat_template(self, messages, **kwargs):
                ids, tool_index = [], 0
                for message in messages:
                    if message["role"] == "tool":
                        tool_index += 1
                        index_attr = (
                            ""
                            if profile == "missing_index"
                            else f' index="{tool_index}"'
                        )
                        header = (
                            f'message role="tool" tool="read_{message["tool_call_id"]}"'
                            f"{index_attr}"
                        )
                        ids += self.tag(header) + self.encode(message["content"])
                    else:
                        if message["role"] == "assistant":
                            tool_index = 0
                        ids += self.tag(f'message role="{message["role"]}"')
                if kwargs.get("truncation") and len(ids) > kwargs["max_length"]:
                    limit = kwargs["max_length"]
                    return (
                        ids[-limit:] if self.truncation_side == "left" else ids[:limit]
                    )
                return ids

        calls = [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": f"read_{call_id}", "arguments": "{}"},
            }
            for call_id in ("a", "b")
        ]
        tool_messages = [
            {"role": "tool", "tool_call_id": call_id, "content": f"result {call_id}"}
            for call_id in results
        ]
        history = [
            {"role": "user", "content": "Read both files"},
            {"role": "assistant", "content": None, "tool_calls": calls},
        ]
        request = {
            "model": "moonshotai/Kimi-K3",
            "messages": history
            + (tool_messages[::-1] if profile == "reversed" else tool_messages),
            "positional_tool_history": history + tool_messages,
            "chat_template_kwargs": {"thinking": False},
        }
        if result_indices is not None:
            request["positional_tool_result_indices"] = result_indices

        tokenizer = SegmentTokenizer()
        if profile.startswith("truncated_"):
            first_turn = [
                {"role": "user", "content": "Read one file"},
                {"role": "assistant", "content": None, "tool_calls": calls[:1]},
                {"role": "tool", "tool_call_id": "a", "content": "first result"},
            ]
            request["messages"] = first_turn + request["messages"]
            request["positional_tool_history"] = (
                first_turn + request["positional_tool_history"]
            )
            prefix = tokenizer.apply_chat_template(first_turn)
            suffix = tokenizer.tag(
                'message role="tool" tool="read_b" index="2"'
            ) + tokenizer.encode("result b")
            request["chat_template_kwargs"].update(
                truncation=True,
                max_length=len(prefix if profile == "truncated_prefix" else suffix),
            )
        if expected_index is None:
            with pytest.raises(PreprocessError, match="missing its index"):
                preprocess_chat_request(
                    request,
                    tokenizer=tokenizer,
                    tool_call_parser_name=None,
                    reasoning_parser_name="kimi_k3",
                )
            return
        result = preprocess_chat_request(
            request,
            tokenizer=tokenizer,
            tool_call_parser_name=None,
            reasoning_parser_name="kimi_k3",
        )

        prompt = tokenizer.decode(result.prompt_token_ids)
        if profile == "truncated_prefix":
            assert result.prompt_token_ids == prefix
            return
        if profile == "truncated_suffix":
            assert result.prompt_token_ids == suffix
        tool_results = [
            tag
            for tag in prompt.split("<|open|>")
            if tag.startswith('message role="tool"')
        ]
        assert tool_results == [
            f'message role="tool" tool="read_{call_id}" index="{index}"<|sep|>'
            f"result {call_id}"
            for call_id, index in zip(results, expected_index)
        ]


@pytest.mark.multimodal
@pytest.mark.parametrize("mode", ["inline", "worker"])
def test_recipe_image_order_reaches_worker_payload(
    recipe_tokenizer, tool_image_request, monkeypatch, mode
):
    request, expected = tool_image_request
    original = copy.deepcopy(request)
    if mode == "worker":
        for key, value in {
            "_w_tokenizer": recipe_tokenizer,
            "_w_tool_call_parser_name": None,
            "_w_reasoning_parser_name": None,
            "_w_prompt_renderer": sglang_prompt_renderer_module.DeepSeekPromptRenderer(
                recipe_tokenizer,
                "dsv41",
                tool_call_parser_name=None,
                reasoning_parser_name=None,
            ),
            "_w_template_force_reasoning": False,
            "_w_default_thinking_mode": None,
            "_w_structural_tag_mode": "off",
        }.items():
            monkeypatch.setattr(sglang_processor_module, key, value)
        result = _preprocess_worker(request, request["model"], None).dynamo_preproc
    else:
        engine = FakeRoutedEngine(items=[])
        processor = SglangProcessor(
            tokenizer=recipe_tokenizer,
            routed_engine=engine,
            tool_call_parser_name=None,
            reasoning_parser_name=None,
            eos_token_ids=None,
            prompt_renderer=sglang_prompt_renderer_module.DeepSeekPromptRenderer(
                recipe_tokenizer,
                "dsv41",
                tool_call_parser_name=None,
                reasoning_parser_name=None,
            ),
        )

        async def collect():
            return [item async for item in processor.generator(request)]

        asyncio.run(collect())
        result = engine.requests[0]
    assert result["multi_modal_data"]["image_url"] == [{"Url": url} for url in expected]
    wire_images = {
        part["image_url"]["url"]: part["image_url"]["url"]
        for message in request["messages"]
        if message["role"] == "tool"
        for part in message["content"]
    }
    assert all(
        media["Url"] is wire_images[url]
        for media, url in zip(result["multi_modal_data"]["image_url"], expected)
    )
    image_id = recipe_tokenizer.backend_tokenizer.token_to_id("<｜deepseek_image｜>")
    assert result["token_ids"].count(image_id) == len(expected)
    assert request == original


# ---------------------------------------------------------------------------
# SglangStreamingPostProcessor: incremental detokenization
# ---------------------------------------------------------------------------


@pytest.mark.core
@pytest.mark.parametrize(
    "requested",
    [
        pytest.param(None, id="omitted"),
        pytest.param(True, id="true"),
        pytest.param(False, id="false"),
    ],
)
@pytest.mark.parametrize("use_pool", [False, True], ids=["inline", "pool"])
def test_generator_preserves_decode_options(requested, use_pool, monkeypatch):
    class SpecialTokenTokenizer:
        chat_template = ""

        def apply_chat_template(self, messages, **kwargs):
            return [1]

        def decode(self, token_ids, *, skip_special_tokens):
            return "".join(
                "<special>" if token == 2 else "A"
                for token in token_ids
                if token != 2 or not skip_special_tokens
            )

    tokenizer = SpecialTokenTokenizer()
    engine = FakeRoutedEngine(items=[{"token_ids": [2, 3], "finish_reason": "length"}])
    request = {"model": "test", "messages": [{"role": "user", "content": "Hi"}]}
    if requested is not None:
        request["skip_special_tokens"] = requested

    # RoutedEngine.generate reads routing hints from the client's request.
    request["nvext"] = {"backend_instance_id": 7}

    if use_pool:
        # Run the real worker through the pool branch without loading a model
        # or spawning a process; monkeypatch restores its globals afterwards.
        monkeypatch.setattr(sglang_processor_module, "_w_tokenizer", tokenizer)
        monkeypatch.setattr(sglang_processor_module, "_w_tool_call_parser_name", None)
        monkeypatch.setattr(sglang_processor_module, "_w_reasoning_parser_name", None)
        monkeypatch.setattr(
            sglang_processor_module, "_w_exclude_tools_when_tool_choice_none", True
        )
        monkeypatch.setattr(
            sglang_processor_module, "_w_template_force_reasoning", False
        )
        monkeypatch.setattr(sglang_processor_module, "_w_default_thinking_mode", None)

    with ThreadPoolExecutor(max_workers=1) if use_pool else nullcontext() as pool:
        processor = SglangProcessor(
            tokenizer,
            engine,
            None,
            None,
            None,
            preprocess_pool=pool,
            preprocess_workers=1 if use_pool else 0,
        )

        async def collect():
            return [item async for item in processor.generator(request)]

        output = asyncio.run(collect())

    content = "".join(
        chunk["delta"].get("content", "") for chunk in _delta_steps(output)
    )
    assert content == ("<special>A" if requested is False else "A")
    assert engine.requests[0]["output_options"]["skip_special_tokens"] is (
        requested is not False
    )
    assert "routing" not in engine.requests[0]


class TestIncrementalDetokenization:  # FRONTEND.6 — token-id stream → text
    """Test safe-boundary incremental detokenization."""

    ByteTokenizer = _ByteTokenizer

    @pytest.mark.parametrize("batch_size", [512, 7])
    @pytest.mark.parametrize("name", ["lookup", "other_tool"])
    def test_catalogued_calls_reach_http_allowlist(self, batch_size, name):
        tokenizer = self.ByteTokenizer()
        lookup, other = (
            {"type": "function", "function": {"name": tool_name}}
            for tool_name in ("lookup", "other_tool")
        )
        request = {
            "tools": [lookup],
            "chat_template_tools": [lookup, other],
            "tool_choice": "auto",
        }
        processor = SglangProcessor(
            tokenizer=tokenizer,
            routed_engine=FakeRoutedEngine(items=[]),
            tool_call_parser_name="hermes",
            reasoning_parser_name=None,
            eos_token_ids=None,
        )
        parser, reasoner = create_parsers(
            request, tool_call_parser_name="hermes", reasoning_parser_name=None
        )
        post = processor._build_postprocessor(
            request,
            {"sampling_options": {"guided_decoding": None}},
            tool_call_parser=parser,
            reasoning_parser=reasoner,
            named_zero_arg_tool=None,
            prompt_token_ids=[],
        )
        text = (
            "<tool_call>\n"
            + json.dumps({"name": name, "arguments": {}})
            + "\n</tool_call>"
        )
        token_ids = list(text.encode())

        for start in range(0, len(token_ids), batch_size):
            end = start + batch_size
            choice = post.process_output(
                {
                    "token_ids": token_ids[start:end],
                    "finish_reason": "stop" if end >= len(token_ids) else None,
                }
            )

        assert choice["finish_reason"] == "tool_calls"
        assert choice["delta"]["tool_calls"][0]["function"]["name"] == name

    def test_basic_decode(self, tokenizer):
        """Tokens decode to expected text."""
        post = SglangStreamingPostProcessor(
            tokenizer=tokenizer, tool_call_parser=None, reasoning_parser=None
        )
        token_ids = tokenizer.encode("Hello world")
        choice = post.process_output({"token_ids": token_ids, "finish_reason": "stop"})
        assert choice is not None
        assert "Hello world" in choice["delta"]["content"]

    def test_incremental_batches(self, tokenizer):
        """Batched tokens produce the full text when concatenated."""
        post = SglangStreamingPostProcessor(
            tokenizer=tokenizer, tool_call_parser=None, reasoning_parser=None
        )
        text = "The quick brown fox jumps over the lazy dog."
        token_ids = tokenizer.encode(text)

        content = ""
        batch_size = 3
        for i in range(0, len(token_ids), batch_size):
            batch = token_ids[i : i + batch_size]
            is_last = i + batch_size >= len(token_ids)
            choice = post.process_output(
                {"token_ids": batch, "finish_reason": "stop" if is_last else None}
            )
            if choice and "content" in choice.get("delta", {}):
                content += choice["delta"]["content"]
        assert text in content

    def test_split_multibyte_character_is_not_replaced(self):
        """A UTF-8 character split across chunks is emitted once completed."""
        post = SglangStreamingPostProcessor(
            tokenizer=self.ByteTokenizer(),
            tool_call_parser=None,
            reasoning_parser=None,
        )

        content = ""
        encoded = "한".encode("utf-8")
        for index, token_id in enumerate(encoded):
            choice = post.process_output(
                {
                    "token_ids": [token_id],
                    "finish_reason": "stop" if index == len(encoded) - 1 else None,
                }
            )
            if choice and "content" in choice["delta"]:
                content += choice["delta"]["content"]

        assert content == "한"
        assert "\ufffd" not in content

    def test_logprobs_reconstruct_split_multibyte_character(self):
        """Logprob token strings use context to reconstruct split UTF-8."""
        post = SglangStreamingPostProcessor(
            tokenizer=self.ByteTokenizer(),
            tool_call_parser=None,
            reasoning_parser=None,
        )

        encoded = list("한".encode("utf-8"))
        choice = None
        for index, token_id in enumerate(encoded):
            choice = post.process_output(
                {
                    "token_ids": [token_id],
                    "finish_reason": "stop" if index == len(encoded) - 1 else None,
                    "log_probs": [-0.1 * (index + 1)],
                    "top_logprobs": [
                        [
                            {
                                "token_id": token_id,
                                "token": "\ufffd",
                                "logprob": -0.1 * (index + 1),
                            }
                        ]
                    ],
                }
            )

        assert choice is not None
        assert choice["delta"]["content"] == "한"
        logprob_content = choice["logprobs"]["content"]
        assert [entry["token"] for entry in logprob_content] == ["", "", "한"]
        assert [entry["bytes"] for entry in logprob_content] == [
            None,
            None,
            list("한".encode("utf-8")),
        ]
        assert [entry["top_logprobs"][0]["token"] for entry in logprob_content] == [
            "",
            "",
            "한",
        ]

    def test_logprobs_regular_token_is_unchanged(self):
        """Ordinary tokens keep their decoded text and UTF-8 bytes."""
        post = SglangStreamingPostProcessor(
            tokenizer=self.ByteTokenizer(),
            tool_call_parser=None,
            reasoning_parser=None,
        )

        choice = post.process_output(
            {
                "token_ids": [ord("A")],
                "finish_reason": "stop",
                "log_probs": [-0.3],
            }
        )

        assert choice is not None
        assert choice["logprobs"]["content"] == [
            {
                "token": "A",
                "logprob": -0.3,
                "bytes": [65],
                "top_logprobs": [],
            }
        ]

    def test_prompt_logprobs_survive_batched_output(self):
        payload = [None, {"17": {"logprob": -0.25, "rank": 1}}]
        processor = SglangProcessor(
            tokenizer=self.ByteTokenizer(),
            routed_engine=FakeRoutedEngine(
                items=[
                    {"token_ids": [ord("A")]},
                    {
                        "token_ids": [ord("B")],
                        "engine_data": {"prompt_logprobs": payload},
                    },
                    {"token_ids": [], "finish_reason": "stop", "stop_reason": "END"},
                ]
            ),
            tool_call_parser_name=None,
            reasoning_parser_name=None,
            eos_token_ids=None,
            stream_interval=20,
        )
        post = SglangStreamingPostProcessor(
            tokenizer=self.ByteTokenizer(),
            tool_call_parser=None,
            reasoning_parser=None,
        )
        request = {"model": MODEL, "prompt_logprobs": 0}

        async def collect():
            return [
                item
                async for item in processor._generate_and_stream(
                    "prompt-logprobs", request, {}, post
                )
            ]

        # The engine data waits with the batched tokens and reaches Dynamo on
        # the step that ends the choice.
        chunks = _delta_steps(asyncio.run(collect()))
        assert len(chunks) == 2
        assert "engine_data" not in chunks[0]
        assert chunks[1]["engine_data"] == {"prompt_logprobs": payload}
        assert chunks[1]["stop_reason"] == "END"

    def _run_logprob_stream(
        self, items, request=None, eos_token_ids=None, prompt_ids=()
    ):
        if request is None:
            request = {"model": "test-model", "logprobs": True}
        processor = SglangProcessor(
            tokenizer=self.ByteTokenizer(),
            routed_engine=FakeRoutedEngine(items=items),
            tool_call_parser_name=None,
            reasoning_parser_name=None,
            eos_token_ids=None,
            stream_interval=20,
        )
        post = SglangStreamingPostProcessor(
            tokenizer=self.ByteTokenizer(),
            tool_call_parser=None,
            reasoning_parser=None,
            eos_token_ids=eos_token_ids,
        )

        async def collect():
            return [
                item
                async for item in processor._generate_and_stream(
                    "req-logprobs", request, {}, post
                )
            ]

        return _delta_steps(asyncio.run(collect()))

    def test_hidden_eos_keeps_score_and_requested_ids(self):
        """All 48 generated tokens keep a score and ID; only EOS text stays hidden."""
        eos = 0
        generated = [*b"x" * 47, eos]
        logprobs = [-float(position) for position in range(1, len(generated) + 1)]
        items = [
            {"token_ids": [token_id], "log_probs": [logprob]}
            for token_id, logprob in zip(generated, logprobs)
        ]
        items[-1]["finish_reason"] = "stop"

        chunks = self._run_logprob_stream(
            items,
            request={
                "model": "test-model",
                "logprobs": True,
                "nvext": {"extra_fields": ["completion_token_ids", "prompt_token_ids"]},
            },
            eos_token_ids=[eos],
            prompt_ids=[1, 2, 3],
        )

        choices = chunks
        content = "".join(choice["delta"].get("content", "") for choice in choices)
        assert content == "x" * 47
        assert choices[-1]["finish_reason"] == "stop"
        scores = [
            entry["logprob"]
            for choice in choices
            for entry in choice["logprobs"]["content"]
        ]
        assert scores == logprobs
        completion_ids = [
            token_id for chunk in chunks for token_id in chunk["completion_token_ids"]
        ]
        assert completion_ids == generated

    @pytest.mark.parametrize(
        "prompt_count,logprobs,top_logprobs,expected_top_count",
        [
            (0, None, None, None),
            (0, False, None, None),
            (0, True, 0, 0),
            (3, True, None, 0),
            (3, True, 1, 1),
            (0, True, 3, 3),
            (1, True, 3, 3),
        ],
    )
    @pytest.mark.parametrize("stream", [False, True])
    def test_prompt_and_completion_logprob_counts_are_independent(
        self, prompt_count, logprobs, top_logprobs, expected_top_count, stream
    ):
        request = {
            "model": MODEL,
            "prompt_logprobs": prompt_count,
            "logprobs": logprobs,
            "top_logprobs": top_logprobs,
            "stream": stream,
            "nvext": {"extra_fields": ["prompt_logprobs"]},
        }
        preproc = _build_dynamo_preproc(request, [1, 17], MODEL, None)
        options = preproc["output_options"]
        kwargs = build_sglang_logprob_kwargs(options)
        assert kwargs["top_logprobs_num"] == max(prompt_count, expected_top_count or 0)
        alternatives = [
            (-0.1, ord("A"), "A"),
            (-0.2, ord("B"), "B"),
            (-0.3, ord("C"), "C"),
        ][: kwargs["top_logprobs_num"]]
        meta = {
            "input_token_logprobs": [(None, 1, None), (-0.5, 17, "p")],
            "input_top_logprobs": [None, alternatives],
            "output_token_logprobs": [(-0.1, ord("A"), "A")],
            "output_top_logprobs": [alternatives],
        }
        payload = extract_prompt_logprobs_from_sglang_meta(
            meta, prompt_logprobs_count=options["prompt_logprobs"]
        )
        log_probs, output_top_logprobs = extract_from_sglang_meta(meta)
        chunks = self._run_logprob_stream(
            [
                {
                    "token_ids": [ord("A")],
                    "log_probs": log_probs,
                    "top_logprobs": output_top_logprobs,
                    "finish_reason": "stop",
                    "engine_data": {"prompt_logprobs": payload},
                }
            ],
            request=request,
        )
        expected_prompt = [
            None,
            {
                "17": {"logprob": -0.5, "decoded_token": "p"},
                **{
                    str(token_id): {"logprob": lp, "decoded_token": token}
                    for lp, token_id, token in alternatives[:prompt_count]
                },
            },
        ]
        assert len(chunks) == 1
        assert chunks[0]["engine_data"]["prompt_logprobs"] == expected_prompt
        completion_logprobs = chunks[0]["logprobs"]
        if expected_top_count is None:
            assert completion_logprobs is None
        else:
            content = completion_logprobs["content"]
            assert content[0]["token"] == "A"
            assert len(content[0]["top_logprobs"]) == expected_top_count

    def test_missing_chunk_logprobs_do_not_drop_adjacent_logprobs(self):
        """A missing-logprob chunk is isolated from adjacent valid chunks."""
        chunks = self._run_logprob_stream(
            [
                {"token_ids": [ord("A")], "log_probs": [-0.1]},
                {"token_ids": [ord("B")], "log_probs": [-0.2]},
                {"token_ids": [ord("C")]},
                {
                    "token_ids": [ord("D")],
                    "log_probs": [-0.4],
                    "finish_reason": "stop",
                },
            ]
        )

        choices = chunks
        assert [choice["delta"]["content"] for choice in choices] == [
            "A",
            "B",
            "C",
            "D",
        ]
        assert [
            (
                choice["logprobs"]["content"][0]["logprob"]
                if choice["logprobs"] is not None
                else None
            )
            for choice in choices
        ] == [-0.1, -0.2, None, -0.4]
        assert choices[-1]["finish_reason"] == "stop"

    def test_consistent_chunk_logprobs_keep_normal_batching(self):
        """Consistent logprob chunks retain the configured stream interval."""
        chunks = self._run_logprob_stream(
            [
                {"token_ids": [ord("A")], "log_probs": [-0.1]},
                {"token_ids": [ord("B")], "log_probs": [-0.2]},
                {"token_ids": [ord("C")], "log_probs": [-0.3]},
                {
                    "token_ids": [ord("D")],
                    "log_probs": [-0.4],
                    "finish_reason": "stop",
                },
            ]
        )

        choices = chunks
        assert [choice["delta"]["content"] for choice in choices] == ["A", "BCD"]
        assert [entry["logprob"] for entry in choices[1]["logprobs"]["content"]] == [
            -0.2,
            -0.3,
            -0.4,
        ]

    def test_byte_fallback_sequence_longer_than_six_tokens(
        self, byte_fallback_tokenizer
    ):
        """A long byte-fallback sequence remains pending until it is complete."""
        token_ids = byte_fallback_tokenizer.encode("🙂🙂", add_special_tokens=False)
        assert len(token_ids) == 9

        post = SglangStreamingPostProcessor(
            tokenizer=byte_fallback_tokenizer,
            tool_call_parser=None,
            reasoning_parser=None,
        )

        pending = post.process_output(
            {"token_ids": token_ids[:8], "finish_reason": None}
        )
        finished = post.process_output(
            {"token_ids": token_ids[8:], "finish_reason": "stop"}
        )

        assert pending is None
        assert finished is not None
        assert finished["delta"]["content"] == "🙂🙂"
        assert "\ufffd" not in finished["delta"]["content"]

    def test_trailing_replacement_character_is_flushed_on_finish(self):
        """A legitimate trailing U+FFFD is delayed, not dropped."""
        post = SglangStreamingPostProcessor(
            tokenizer=self.ByteTokenizer(),
            tool_call_parser=None,
            reasoning_parser=None,
        )

        pending = post.process_output(
            {"token_ids": list("\ufffd".encode("utf-8")), "finish_reason": None}
        )
        finished = post.process_output({"token_ids": [], "finish_reason": "stop"})

        assert pending is None
        assert finished is not None
        assert finished["delta"]["content"] == "\ufffd"

    def test_final_stop_string_suffix_is_not_emitted(self, tokenizer):
        post = SglangStreamingPostProcessor(
            tokenizer=tokenizer,
            tool_call_parser=None,
            reasoning_parser=None,
            stop_strings={"<|user|>"},
        )

        first = post.process_output(
            {"token_ids": tokenizer.encode("Hello"), "finish_reason": None}
        )
        final = post.process_output(
            {
                "token_ids": tokenizer.encode("<|user|>"),
                "finish_reason": "stop",
                "stop_reason": "<|user|>",
            }
        )

        assert first is not None
        assert first["delta"]["content"] == "Hello"
        assert final is not None
        assert final["delta"] == {}
        assert final["finish_reason"] == "stop"

    def test_processor_passes_typed_stop_reason_to_postprocessor(self):
        processor = SglangProcessor(
            tokenizer=self.ByteTokenizer(),
            routed_engine=FakeRoutedEngine(
                items=[
                    {
                        "token_ids": list(b"AEND"),
                        "finish_reason": "stop",
                        "stop_reason": "END",
                    }
                ]
            ),
            tool_call_parser_name=None,
            reasoning_parser_name=None,
            eos_token_ids=None,
            stream_interval=20,
        )
        post = SglangStreamingPostProcessor(
            tokenizer=self.ByteTokenizer(),
            tool_call_parser=None,
            reasoning_parser=None,
            stop_strings={"END"},
        )

        async def collect():
            return [
                item
                async for item in processor._generate_and_stream(
                    "req-stop", {"model": "test-model"}, {}, post
                )
            ]

        chunks = _delta_steps(asyncio.run(collect()))

        assert chunks[0]["delta"]["content"] == "A"
        assert chunks[0]["finish_reason"] == "stop"

    @pytest.mark.parametrize("with_tool_parser", [False, True])
    @pytest.mark.parametrize(
        "backend_end",
        [
            "unrequested",
            "metadata",
            "empty",
            "eof",
            "error",
            "error-finish",
            "cancelled",
            "usage-then-eof",
        ],
    )
    @pytest.mark.parametrize("usage_mode", ["stream", "unary"])
    def test_processor_finishes_locally_without_stopping_parent_context(
        self, with_tool_parser, backend_end, usage_mode
    ):
        payload = [None, {"17": {"logprob": -0.25, "rank": 1}}]
        terminal = {"token_ids": list(b"not-displayed"), "finish_reason": "stop"}
        if backend_end == "metadata":
            terminal["engine_data"] = {"prompt_logprobs": payload}
            terminal["completion_usage"] = {
                "prompt_tokens": 7,
                "completion_tokens": 999,
                "prompt_tokens_details": {"cached_tokens": 0},
            }
        elif backend_end == "error":
            terminal = FakeRoutedItem(
                None, is_error=True, comments=["backend disconnected"]
            )
        elif backend_end == "error-finish":
            terminal = {
                "token_ids": [],
                "finish_reason": "error: backend disconnected",
                "engine_data": {"prompt_logprobs": payload},
            }
        elif backend_end == "cancelled":
            terminal["finish_reason"] = "cancelled"
        elif backend_end == "usage-then-eof":
            # A usage report without the prompt logprobs, then the stream ends.
            terminal = {
                "token_ids": list(b"late"),
                "completion_usage": {"prompt_tokens": 7, "completion_tokens": 11},
            }
        routed_engine = FakeRoutedEngine(
            items=[
                {
                    "token_ids": list(b"AEN"),
                    "finish_reason": None,
                    "log_probs": [-0.1, -0.2, -0.3],
                },
                {
                    "token_ids": list(b"Dignored"),
                    "finish_reason": None,
                    "log_probs": [-0.4] * len(b"Dignored"),
                },
            ]
            + ([] if backend_end == "eof" else [terminal])
        )
        processor = SglangProcessor(
            tokenizer=self.ByteTokenizer(),
            routed_engine=routed_engine,
            tool_call_parser_name=None,
            reasoning_parser_name=None,
            eos_token_ids=None,
            stream_interval=20,
        )
        post = SglangStreamingPostProcessor(
            tokenizer=self.ByteTokenizer(),
            tool_call_parser=(
                FunctionCallParser(
                    tools=convert_tools([parity_tool()]), tool_call_parser="gpt-oss"
                )
                if with_tool_parser
                else None
            ),
            reasoning_parser=None,
            stop_strings={"END"},
        )

        class Context:
            stopped = False

            def stop_generating(self):
                self.stopped = True

        context = Context()

        async def collect():
            return [
                item
                async for item in processor._generate_and_stream(
                    "req-stop",
                    {
                        "model": "test-model",
                        "stream": usage_mode == "stream",
                        "nvext": (
                            {"extra_fields": ["prompt_logprobs"]}
                            if usage_mode == "stream" and backend_end != "unrequested"
                            else {}
                        ),
                        "logprobs": True,
                        "prompt_logprobs": None if backend_end == "unrequested" else 0,
                        "stream_options": (
                            {"include_usage": True} if usage_mode == "stream" else None
                        ),
                    },
                    {},
                    post,
                    context,
                )
            ]

        items = asyncio.run(collect())
        chunks = _delta_steps(items, keep_events=True)

        assert chunks[0]["delta"]["content"] == "A"
        assert chunks[0].get("finish_reason") is None
        assert [entry["token"] for entry in chunks[0]["logprobs"]["content"]] == ["A"]
        assert not context.stopped
        assert routed_engine.yielded == (
            2 if backend_end in {"unrequested", "eof"} else 3
        )
        assert routed_engine.stream_released
        assert len(chunks) == 2
        if backend_end in {"error", "error-finish"}:
            assert chunks[1]["event"] == "error"
            assert "backend disconnected" in chunks[1]["comment"][0]
            return
        assert chunks[1]["delta"] == {}
        assert chunks[1]["finish_reason"] == "stop"
        assert chunks[1]["logprobs"] is None
        # Only the tokens through the stop (`AEND`) are reported, and the worker's
        # late report reaches Dynamo as it sent it.
        assert _reported_tokens(items) == 4
        assert chunks[1].get("completion_usage") == (
            terminal["completion_usage"]
            if backend_end in {"metadata", "usage-then-eof"}
            else None
        )
        assert chunks[1].get("engine_data") == (
            {"prompt_logprobs": payload} if backend_end == "metadata" else None
        )

    @pytest.mark.parametrize(
        ("request_fields", "frames", "text", "reported", "finish", "reason"),
        [
            pytest.param(
                {"min_tokens": 3, "stop_token_ids": [44]},
                [b"1,", b"2,3,"],
                "1,2",
                4,
                "stop",
                44,
                id="first-stop-id-after-the-minimum",
            ),
            pytest.param(
                {"min_tokens": 3, "stop_token_ids": [44]},
                [b"12,", b"3,4"],
                "12,3",
                5,
                "stop",
                44,
                id="stop-id-as-the-last-token-of-the-minimum",
            ),
            pytest.param(
                {"min_tokens": 1},
                [b"\x00", b"ab\x00cd"],
                "\x00ab",
                4,
                "stop",
                None,
                id="eos-is-not-a-reported-reason",
            ),
            pytest.param(
                {"min_tokens": 1, "stop_token_ids": [0]},
                [b"ab\x00cd"],
                "ab",
                3,
                "stop",
                0,
                id="requested-eos-is",
            ),
            pytest.param(
                {"min_tokens": 1, "stop_token_ids": [44], "ignore_eos": True},
                [b"ab\x00c,d"],
                "ab\x00c,d",
                6,
                "length",
                None,
                id="ignore-eos",
            ),
            pytest.param(
                {"min_tokens": 9, "stop_token_ids": [44]},
                [b"1,2,", b"3,"],
                "1,2,3,",
                6,
                "length",
                None,
                id="minimum-not-reached",
            ),
            pytest.param(
                {"min_tokens": 0, "stop_token_ids": [44]},
                [b"1,2"],
                "1,2",
                3,
                "length",
                None,
                id="worker-stops-without-a-minimum",
            ),
        ],
    )
    @pytest.mark.parametrize("late_frame", [False, True])
    def test_min_tokens_token_stop_ends_a_worker_that_ignores_it(
        self, request_fields, frames, text, reported, finish, reason, late_frame
    ):
        """The worker runs to its token limit and never reports a stop."""
        items = [
            {
                "token_ids": list(frame),
                "finish_reason": None,
                "log_probs": [-0.1] * len(frame),
            }
            for frame in frames
        ]
        if late_frame:
            items.append({"token_ids": [], "finish_reason": "length"})
        else:
            items[-1]["finish_reason"] = "length"
        routed_engine = FakeRoutedEngine(items=items)
        processor = SglangProcessor(
            tokenizer=self.ByteTokenizer(),
            routed_engine=routed_engine,
            tool_call_parser_name=None,
            reasoning_parser_name=None,
            eos_token_ids=[0],
            stream_interval=20,
        )
        request = {"model": "test-model", "logprobs": True, **request_fields}
        post = SglangStreamingPostProcessor(
            tokenizer=self.ByteTokenizer(),
            tool_call_parser=None,
            reasoning_parser=None,
            eos_token_ids=[0],
            stop_token_ids=set(request_fields.get("stop_token_ids", [])),
        )

        async def collect():
            return [
                item
                async for item in processor._generate_and_stream(
                    "req-min-tokens", request, {}, post
                )
            ]

        steps = asyncio.run(collect())
        chunks = _delta_steps(steps)

        assert "".join(c["delta"].get("content", "") for c in chunks) == text
        assert [c["finish_reason"] for c in chunks if c.get("finish_reason")] == [
            finish
        ]
        assert chunks[-1].get("stop_reason") == reason
        assert _reported_tokens(steps) == reported
        scored = [
            e for c in chunks for e in (c.get("logprobs") or {"content": []})["content"]
        ]
        assert len(scored) == reported
        assert routed_engine.stream_released
        if finish == "stop" and late_frame:
            # The rest of the worker's stream is not read.
            assert routed_engine.yielded == len(frames)

    def test_min_tokens_token_stop_waits_for_prompt_logprobs(self):
        payload = [None, {"17": {"logprob": -0.25, "rank": 1}}]
        routed_engine = FakeRoutedEngine(
            items=[
                {"token_ids": list(b"1,2"), "finish_reason": None},
                {"token_ids": list(b"3"), "finish_reason": None},
                {
                    "token_ids": list(b"4"),
                    "finish_reason": "length",
                    "engine_data": {"prompt_logprobs": payload},
                },
            ]
        )
        processor = SglangProcessor(
            tokenizer=self.ByteTokenizer(),
            routed_engine=routed_engine,
            tool_call_parser_name=None,
            reasoning_parser_name=None,
            eos_token_ids=[0],
            stream_interval=20,
        )
        request = {
            "model": "test-model",
            "min_tokens": 1,
            "stop_token_ids": [44],
            "prompt_logprobs": 0,
        }
        post = SglangStreamingPostProcessor(
            tokenizer=self.ByteTokenizer(),
            tool_call_parser=None,
            reasoning_parser=None,
            eos_token_ids=[0],
            stop_token_ids={44},
        )

        async def collect():
            return [
                item
                async for item in processor._generate_and_stream(
                    "req-min-tokens", request, {}, post
                )
            ]

        steps = asyncio.run(collect())

        assert len(steps) == 1
        assert steps[0]["delta"]["content"] == "1"
        assert steps[0]["finish_reason"] == "stop"
        assert steps[0]["stop_reason"] == 44
        assert steps[0]["engine_data"] == {"prompt_logprobs": payload}
        assert _reported_tokens(steps) == 2

    @pytest.mark.parametrize("worker_end", ["finish", "upload-error"])
    @pytest.mark.parametrize(
        ("stop", "frames"),
        [
            pytest.param("token", [b"ab,cd", b"ef"], id="token-stop"),
            pytest.param("string", [b"aENDcd", b"ef"], id="stop-string"),
            pytest.param("string", [b"a", b"END", b"cd"], id="stop-string-shape"),
        ],
    )
    def test_local_stop_waits_for_the_metadata_upload(self, stop, frames, worker_end):
        """The worker uploads just before its last frame."""
        items = [{"token_ids": list(frame), "finish_reason": None} for frame in frames]
        if frames[-1] == b"cd":
            # A frame with another logprob shape flushes the batch with the stop.
            items[-1]["log_probs"] = [-0.1, -0.1]
        items.append(
            {"token_ids": list(b"gh"), "finish_reason": "length"}
            if worker_end == "finish"
            else FakeRoutedItem(None, is_error=True, comments=["upload failed"])
        )
        routed_engine = FakeRoutedEngine(items=items)
        processor = SglangProcessor(
            tokenizer=self.ByteTokenizer(),
            routed_engine=routed_engine,
            tool_call_parser_name=None,
            reasoning_parser_name=None,
            eos_token_ids=[0],
            stream_interval=20,
        )
        request = {
            "model": "test-model",
            "logprobs": True,
            "nvext": {"metadata_upload": {"url": "s3://bucket/key"}},
        }
        if stop == "token":
            request |= {"min_tokens": 1, "stop_token_ids": [44]}
        post = SglangStreamingPostProcessor(
            tokenizer=self.ByteTokenizer(),
            tool_call_parser=None,
            reasoning_parser=None,
            eos_token_ids=[0],
            stop_token_ids={44} if stop == "token" else None,
            stop_strings={"END"} if stop == "string" else None,
        )

        async def collect():
            return [
                item
                async for item in processor._generate_and_stream(
                    "req-metadata-upload", request, {}, post
                )
            ]

        steps = asyncio.run(collect())

        assert routed_engine.yielded == len(items)
        finishes = [s["finish_reason"] for s in steps if s.get("finish_reason")]
        if worker_end == "upload-error":
            assert steps[-1]["event"] == "error"
            assert "upload failed" in steps[-1]["comment"][0]
            assert not finishes
            return
        assert finishes == ["stop"]
        text = "".join((s.get("delta") or {}).get("content") or "" for s in steps)
        assert text == ("ab" if stop == "token" else "a")
        assert _reported_tokens(steps) == (3 if stop == "token" else 4)

    @pytest.mark.parametrize("rows", ["match", "mismatch"])
    @pytest.mark.parametrize("prompt_logprobs", [False, True])
    @pytest.mark.parametrize("stop", ["token", "string", "none"])
    def test_routed_experts_end_at_a_local_stop(self, stop, prompt_logprobs, rows):
        """The worker sends one row per token but the last, also after the stop."""
        prompt_tokens, row_size = 3, 4
        # The stop is in the last frame, or before it while prompt scores are due.
        frames = [b"aEND,c", b"ef"] if prompt_logprobs else [b"a", b"END,cd"]
        generated = sum(map(len, frames))
        size = row_size * (prompt_tokens + generated - 1)
        data = bytes(range(size if rows == "match" else size - 1))
        engine_data = {"routed_experts": base64.b64encode(data).decode()}
        if prompt_logprobs:
            engine_data["prompt_logprobs"] = [None]
        items = [{"token_ids": list(frame), "finish_reason": None} for frame in frames]
        items[-1] |= {
            "finish_reason": "length",
            "engine_data": engine_data,
            "completion_usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": generated,
                "total_tokens": prompt_tokens + generated,
            },
        }
        processor = SglangProcessor(
            tokenizer=self.ByteTokenizer(),
            routed_engine=FakeRoutedEngine(items=items),
            tool_call_parser_name=None,
            reasoning_parser_name=None,
            eos_token_ids=[0],
            stream_interval=20,
        )
        request = {"model": "test-model"}
        if prompt_logprobs:
            request["prompt_logprobs"] = 0
        if stop == "token":
            request |= {"min_tokens": 1, "stop_token_ids": [44]}
        post = SglangStreamingPostProcessor(
            tokenizer=self.ByteTokenizer(),
            tool_call_parser=None,
            reasoning_parser=None,
            eos_token_ids=[0],
            stop_token_ids={44} if stop == "token" else None,
            stop_strings={"END"} if stop == "string" else None,
        )

        async def collect():
            return [
                item
                async for item in processor._generate_and_stream(
                    "req-routed-experts", request, {}, post
                )
            ]

        steps = asyncio.run(collect())

        kept = {"token": 5, "string": 4, "none": generated}[stop]
        assert _reported_tokens(steps) == kept
        routed = steps[-1]["engine_data"].get("routed_experts")
        if stop == "none":
            assert base64.b64decode(routed) == data
        elif rows == "mismatch":
            assert routed is None
        else:
            expected = data[: row_size * (prompt_tokens + kept - 1)]
            assert base64.b64decode(routed) == expected

    @pytest.mark.parametrize(
        ("stop", "frames", "output_tokens"),
        [
            pytest.param("token", [b"ab,cd"], 3, id="token-stop"),
            pytest.param("token", [b"a", b"b,cd"], 3, id="token-stop-second-frame"),
            pytest.param("token", [b"ab,cd", b"late"], 3, id="token-stop-held"),
            pytest.param("string", [b"aENDcd"], 4, id="stop-string"),
            pytest.param("string", [b"aENDcd", b"late"], 4, id="stop-string-held"),
            pytest.param("string", [b"a", b"END", b"cd"], 4, id="stop-string-shape"),
            pytest.param(None, [b"ab", b"cd"], 4, id="no-local-stop"),
        ],
    )
    @pytest.mark.parametrize("reasoning_ended", [False, True])
    def test_reasoning_usage_excludes_tokens_after_a_local_stop(
        self, stop, frames, output_tokens, reasoning_ended
    ):
        """The worker's count covers every token that it generated."""
        generated = sum(len(frame) for frame in frames)
        reasoning_tokens = 2 if reasoning_ended else generated
        items = [{"token_ids": list(frame), "finish_reason": None} for frame in frames]
        if frames[-1] == b"cd" and stop == "string":
            # A frame with another logprob shape flushes the batch with the stop.
            items[-1]["log_probs"] = [-0.1, -0.1]
        items[-1]["finish_reason"] = "length"
        items[-1]["completion_usage"] = {
            "prompt_tokens": 7,
            "completion_tokens": generated,
            "prompt_tokens_details": {"cached_tokens": 5},
            "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
        }
        processor = SglangProcessor(
            tokenizer=self.ByteTokenizer(),
            routed_engine=FakeRoutedEngine(items=items),
            tool_call_parser_name=None,
            reasoning_parser_name=None,
            eos_token_ids=[0],
            stream_interval=20,
        )
        request = {"model": "test-model", "logprobs": True}
        if frames[-1] == b"late":
            request["prompt_logprobs"] = 0
        if stop == "token":
            request |= {"min_tokens": 1, "stop_token_ids": [44]}
        post = SglangStreamingPostProcessor(
            tokenizer=self.ByteTokenizer(),
            tool_call_parser=None,
            reasoning_parser=None,
            eos_token_ids=[0],
            stop_token_ids={44} if stop == "token" else None,
            stop_strings={"END"} if stop == "string" else None,
        )

        async def collect():
            return [
                item
                async for item in processor._generate_and_stream(
                    "req-reasoning-usage", request, {}, post
                )
            ]

        steps = asyncio.run(collect())

        assert _reported_tokens(steps) == output_tokens
        usage = steps[-1]["completion_usage"]
        assert usage["completion_tokens_details"] == {
            "reasoning_tokens": min(reasoning_tokens, output_tokens)
        }
        assert usage["prompt_tokens"] == 7
        assert usage["prompt_tokens_details"] == {"cached_tokens": 5}

    @pytest.mark.parametrize("include_prompt_logprobs", [False, True])
    def test_logprob_shape_flush_finishes_without_stopping_parent_context(
        self, include_prompt_logprobs
    ):
        payload = [None, {"17": {"logprob": -0.25, "rank": 1}}]
        routed_engine = FakeRoutedEngine(
            items=[
                {"token_ids": list(b"A"), "finish_reason": None},
                {"token_ids": list(b"END"), "finish_reason": None},
                {
                    "token_ids": list(b"x"),
                    "finish_reason": None,
                    "log_probs": [-0.1],
                },
                {
                    "token_ids": list(b"not-displayed"),
                    "finish_reason": "stop",
                    "engine_data": {"prompt_logprobs": payload},
                },
            ]
        )
        processor = SglangProcessor(
            tokenizer=self.ByteTokenizer(),
            routed_engine=routed_engine,
            tool_call_parser_name=None,
            reasoning_parser_name=None,
            eos_token_ids=None,
            stream_interval=20,
        )
        post = SglangStreamingPostProcessor(
            tokenizer=self.ByteTokenizer(),
            tool_call_parser=None,
            reasoning_parser=None,
            stop_strings={"END"},
        )

        class Context:
            stopped = False

            def stop_generating(self):
                self.stopped = True

        context = Context()

        async def collect():
            return [
                item
                async for item in processor._generate_and_stream(
                    "req-stop",
                    {
                        "model": "test-model",
                        "logprobs": True,
                        "stream": True,
                        "nvext": {
                            "extra_fields": (
                                ["prompt_logprobs"] if include_prompt_logprobs else []
                            )
                        },
                        "stream_options": {"include_usage": True},
                    },
                    {},
                    post,
                    context,
                )
            ]

        items = asyncio.run(collect())
        chunks = _delta_steps(items)

        assert chunks[0]["delta"]["content"] == "A"
        assert chunks[1]["delta"] == {}
        assert chunks[1]["finish_reason"] == "stop"
        assert _reported_tokens(items) == 4
        assert not context.stopped
        assert routed_engine.yielded == (4 if include_prompt_logprobs else 3)
        assert routed_engine.stream_released
        assert len(chunks) == 2
        assert chunks[1].get("engine_data") == (
            {"prompt_logprobs": payload} if include_prompt_logprobs else None
        )

    def test_split_stop_string_suffix_is_not_emitted(self, tokenizer):
        post = SglangStreamingPostProcessor(
            tokenizer=tokenizer,
            tool_call_parser=None,
            reasoning_parser=None,
            stop_strings={"<|user|>"},
        )

        first = post.process_output(
            {"token_ids": tokenizer.encode("Hello<|us"), "finish_reason": None}
        )
        final = post.process_output(
            {
                "token_ids": tokenizer.encode("er|>"),
                "finish_reason": None,
            }
        )

        assert first is not None
        assert first["delta"]["content"] == "Hello"
        assert final is not None
        assert final["delta"] == {}
        assert final["finish_reason"] == "stop"

    def test_split_stop_string_logprobs_are_not_emitted(self):
        post = SglangStreamingPostProcessor(
            tokenizer=self.ByteTokenizer(),
            tool_call_parser=None,
            reasoning_parser=None,
            stop_strings={"END"},
        )

        first = post.process_output(
            {
                "token_ids": list(b"AEN"),
                "finish_reason": None,
                "log_probs": [-0.1, -0.2, -0.3],
            }
        )
        final = post.process_output(
            {
                "token_ids": [ord("D")],
                "finish_reason": None,
                "log_probs": [-0.4],
            }
        )

        assert first is not None
        assert first["delta"]["content"] == "A"
        assert [entry["token"] for entry in first["logprobs"]["content"]] == ["A"]
        assert final is not None
        assert final["delta"] == {}
        assert final["finish_reason"] == "stop"
        assert final["logprobs"] is None

    def test_pending_stop_logprobs_are_flushed_without_match(self):
        post = SglangStreamingPostProcessor(
            tokenizer=self.ByteTokenizer(),
            tool_call_parser=None,
            reasoning_parser=None,
            stop_strings={"END"},
        )

        first = post.process_output(
            {
                "token_ids": list(b"AEN"),
                "finish_reason": None,
                "log_probs": [-0.1, -0.2, -0.3],
            }
        )
        final = post.process_output(
            {
                "token_ids": [],
                "finish_reason": "stop",
            }
        )

        assert first is not None
        assert first["delta"]["content"] == "A"
        assert final is not None
        assert final["delta"]["content"] == "EN"
        assert [entry["token"] for entry in final["logprobs"]["content"]] == [
            "E",
            "N",
        ]

    def test_complete_stop_string_is_suppressed_before_backend_finish(self, tokenizer):
        post = SglangStreamingPostProcessor(
            tokenizer=tokenizer,
            tool_call_parser=None,
            reasoning_parser=None,
            stop_strings={"\n\n"},
        )

        final = post.process_output(
            {
                "token_ids": tokenizer.encode("Hello\n\nignored"),
                "finish_reason": None,
            }
        )

        assert final is not None
        assert final["delta"]["content"] == "Hello"
        assert final["finish_reason"] == "stop"

    def test_empty_token_ids(self, tokenizer):
        """Empty token_ids with no finish_reason returns None."""
        post = SglangStreamingPostProcessor(
            tokenizer=tokenizer, tool_call_parser=None, reasoning_parser=None
        )
        result = post.process_output({"token_ids": [], "finish_reason": None})
        assert result is None

    def test_finish_reason_only(self, tokenizer):
        """finish_reason without new tokens emits a finish chunk."""
        post = SglangStreamingPostProcessor(
            tokenizer=tokenizer, tool_call_parser=None, reasoning_parser=None
        )
        # First send some tokens
        token_ids = tokenizer.encode("Hello")
        post.process_output({"token_ids": token_ids, "finish_reason": None})
        # Then send finish with no new tokens
        choice = post.process_output({"token_ids": [], "finish_reason": "stop"})
        assert choice is not None
        assert choice["finish_reason"] == "stop"
        assert choice["delta"] == {}

    def test_stop_reason_not_emitted_on_choice(self, tokenizer):
        """Backend stop_reason is not part of the OpenAI choice shape."""
        post = SglangStreamingPostProcessor(
            tokenizer=tokenizer, tool_call_parser=None, reasoning_parser=None
        )

        choice = post.process_output(
            {"token_ids": [], "finish_reason": "stop", "stop_reason": "END"}
        )

        assert choice is not None
        assert "stop_reason" not in choice

    def test_stop_reason_emits_in_nvext_when_requested(self, tokenizer):
        """Frontend emits backend stop_reason under nvext when requested."""

        async def collect():
            processor = SglangProcessor(
                tokenizer=tokenizer,
                routed_engine=FakeRoutedEngine(
                    items=[
                        {
                            "token_ids": [],
                            "finish_reason": "stop",
                            "stop_reason": "END",
                        }
                    ]
                ),
                tool_call_parser_name=None,
                reasoning_parser_name=None,
                eos_token_ids=None,
            )
            post = SglangStreamingPostProcessor(
                tokenizer=tokenizer, tool_call_parser=None, reasoning_parser=None
            )
            request = {
                "model": "test-model",
                "nvext": {"extra_fields": ["stop_reason"]},
            }
            return [
                item
                async for item in processor._generate_and_stream(
                    "req-stop", request, {}, post
                )
            ]

        items = asyncio.run(collect())

        assert len(items) == 1
        assert items[0]["stop_reason"] == "END"
        assert "stop_reason" not in items[0]["delta"]

    @pytest.mark.parametrize("want_ids", [False, True])
    def test_local_stop_in_the_workers_last_frame_is_the_reported_stop(self, want_ids):
        """A stop string matched in the frame that also ends the worker's stream
        is the reported stop, and the tokens after it are not reported."""
        tokenizer = self.ByteTokenizer()
        processor = SglangProcessor(
            tokenizer=tokenizer,
            routed_engine=FakeRoutedEngine(
                items=[
                    {
                        "token_ids": list(b"hello END after"),
                        "finish_reason": "eos",
                        "stop_reason": 2,
                    }
                ]
            ),
            tool_call_parser_name=None,
            reasoning_parser_name=None,
            eos_token_ids=None,
        )
        post = SglangStreamingPostProcessor(
            tokenizer=tokenizer,
            tool_call_parser=None,
            reasoning_parser=None,
            stop_strings={"END"},
        )
        request = {"model": "test-model"}
        if want_ids:
            request["nvext"] = {"extra_fields": ["completion_token_ids"]}

        async def collect():
            return [
                item
                async for item in processor._generate_and_stream(
                    "req-stop", request, {}, post
                )
            ]

        (step,) = asyncio.run(collect())
        assert step["delta"]["content"] == "hello "
        assert step["token_ids"] == list(b"hello END")
        assert step["finish_reason"] == "stop"
        assert step["stop_reason"] == "END"
        if want_ids:
            assert step["completion_token_ids"] == list(b"hello END")

    def _split_character_steps(self, frames, stop_strings, request):
        tokenizer = self.ByteTokenizer()
        processor = SglangProcessor(
            tokenizer=tokenizer,
            routed_engine=FakeRoutedEngine(items=frames),
            tool_call_parser_name=None,
            reasoning_parser_name=None,
            eos_token_ids=None,
        )
        post = SglangStreamingPostProcessor(
            tokenizer=tokenizer,
            tool_call_parser=None,
            reasoning_parser=None,
            stop_strings=stop_strings,
        )

        async def collect():
            return [
                item
                async for item in processor._generate_and_stream(
                    "req-split", request, {}, post
                )
            ]

        return asyncio.run(collect())

    @pytest.mark.parametrize("want_ids", [False, True])
    def test_stop_found_after_a_split_character_drops_earlier_ids(self, want_ids):
        """A frame that ends inside a multi-byte character has no text yet. A stop
        string found once the character completes drops the tokens after it,
        the ones from that earlier frame included."""
        first_byte, second_byte = "\u00e9".encode()
        request = {"model": "test-model"}
        if want_ids:
            request["nvext"] = {"extra_fields": ["completion_token_ids"]}

        steps = self._split_character_steps(
            [
                {"token_ids": [*b"hello END after ", first_byte]},
                {"token_ids": [second_byte]},
            ],
            {"END"},
            request,
        )

        reported = [token_id for step in steps for token_id in step["token_ids"]]
        assert reported == list(b"hello END")
        assert steps[-1]["delta"]["content"] == "hello "
        assert steps[-1]["finish_reason"] == "stop"
        assert steps[-1]["stop_reason"] == "END"
        if want_ids:
            assert steps[-1]["completion_token_ids"] == list(b"hello END")

    @pytest.mark.parametrize("stop_strings", [None, {"END"}])
    def test_ids_of_a_split_character_are_all_reported(self, stop_strings):
        """IDs that wait for their text are reported once it is decoded. Without
        stop strings nothing can drop them, so they do not wait."""
        first_byte, second_byte = "\u00e9".encode()
        steps = self._split_character_steps(
            [
                {"token_ids": [*b"hi ", first_byte]},
                {"token_ids": [second_byte], "finish_reason": "length"},
            ],
            stop_strings,
            {"model": "test-model"},
        )

        reported = [token_id for step in steps for token_id in step["token_ids"]]
        assert reported == [*b"hi ", first_byte, second_byte]
        assert bool(steps[0]["token_ids"]) == (stop_strings is None)

    def _run_stream(self, tokenizer, items, engine=None):
        processor = SglangProcessor(
            tokenizer=tokenizer,
            routed_engine=engine or FakeRoutedEngine(items=items),
            tool_call_parser_name=None,
            reasoning_parser_name=None,
            eos_token_ids=None,
        )
        post = SglangStreamingPostProcessor(
            tokenizer=tokenizer, tool_call_parser=None, reasoning_parser=None
        )

        async def collect():
            raw_items = [
                item
                async for item in processor._generate_and_stream(
                    "req-err", {"model": "test-model"}, {}, post
                )
            ]
            return _delta_steps(raw_items, keep_events=True)

        return asyncio.run(collect())

    @pytest.mark.parametrize("after_output", [False, True])
    def test_routed_engine_is_error_yields_error_envelope(self, after_output):
        """An annotated engine error terminates with a binding-compatible error frame."""
        prefix = [{"token_ids": [ord("A")]}] if after_output else []
        items = self._run_stream(
            self.ByteTokenizer(),
            [
                *prefix,
                FakeRoutedItem(None, is_error=True, comments=["backend disconnected"]),
                {"token_ids": [], "finish_reason": "stop"},
            ],
        )
        assert len(items) == len(prefix) + 1
        if after_output:
            assert items[0]["delta"]["content"] == "A"
            assert items[0].get("finish_reason") is None
        assert items[-1] == {
            "_dynamo_annotated": True,
            "event": "error",
            "comment": ["backend disconnected"],
        }

    @pytest.mark.parametrize(
        "finish_reason",
        [{"error": "kv transfer failed"}, "error: kv transfer failed"],
    )
    @pytest.mark.parametrize("after_output", [False, True])
    def test_finish_reason_error_ends_stream_with_error_envelope(
        self, after_output, finish_reason
    ):
        """An error finish_reason ends the stream with one error frame."""
        prefix = [{"token_ids": [ord("A")]}] if after_output else []
        engine = FakeRoutedEngine(
            items=[
                *prefix,
                {"token_ids": [], "finish_reason": finish_reason},
                {"token_ids": [ord("B")], "finish_reason": None},
            ]
        )
        items = self._run_stream(self.ByteTokenizer(), [], engine=engine)
        assert len(items) == len(prefix) + 1
        if after_output:
            assert items[0]["delta"]["content"] == "A"
            assert items[0].get("finish_reason") is None
        assert items[-1] == {
            "_dynamo_annotated": True,
            "event": "error",
            "comment": ["kv transfer failed"],
        }
        # The chunk after the error was never read from the routed stream.
        assert engine.yielded == len(prefix) + 1

    @pytest.mark.parametrize("after_output", [False, True])
    def test_routed_validation_exception_preserves_type_and_message(self, after_output):
        """A typed iterator failure survives before or after an emitted delta."""
        message = "Failed to compile json grammar: unsupported schema type"

        class FailingEngine:
            async def generate(self, preprocessed, **kwargs):
                """Model the routed iterator raising a native validation exception."""

                async def stream():
                    if after_output:
                        yield FakeRoutedItem({"token_ids": [ord("A")]})
                    raise InvalidArgument(message)

                return stream()

        async def check():
            tokenizer = self.ByteTokenizer()
            processor = SglangProcessor(
                tokenizer=tokenizer,
                routed_engine=FailingEngine(),
                tool_call_parser_name=None,
                reasoning_parser_name=None,
                eos_token_ids=None,
            )
            post = SglangStreamingPostProcessor(
                tokenizer=tokenizer, tool_call_parser=None, reasoning_parser=None
            )
            stream = processor._generate_and_stream(
                "req-invalid", {"model": "test-model"}, {}, post
            )
            if after_output:
                first = await anext(stream)
                assert first["delta"]["content"] == "A"
                assert "finish_reason" not in first
            with pytest.raises(InvalidArgument) as error:
                await anext(stream)
            assert str(error.value) == message
            with pytest.raises(StopAsyncIteration):
                await anext(stream)

        asyncio.run(check())

    def test_routed_engine_none_data_is_skipped(self, tokenizer):
        """data() is None (e.g. comment-only event) is skipped, not yielded as error."""
        items = self._run_stream(
            tokenizer,
            [
                FakeRoutedItem(None),
                {"token_ids": [], "finish_reason": "stop"},
            ],
        )
        # Only the real chunk is yielded; the None-data item is dropped silently.
        assert len(items) == 1
        assert items[0]["finish_reason"] == "stop"

    def test_malformed_engine_response_yields_engine_error(self, tokenizer):
        """A response dict missing token_ids goes through handle_engine_error."""
        items = self._run_stream(
            tokenizer,
            [{"status": "error", "message": "kv cache exhausted"}],
        )
        assert len(items) == 1
        assert items[0] == {
            "_dynamo_annotated": True,
            "event": "error",
            "comment": ["kv cache exhausted"],
        }

    def test_completed_batches_replace_decode_context(self):
        """Completed batches replace context instead of accumulating history."""
        post = SglangStreamingPostProcessor(
            tokenizer=self.ByteTokenizer(),
            tool_call_parser=None,
            reasoning_parser=None,
        )
        for _ in range(200):
            post.process_output({"token_ids": [ord("a")], "finish_reason": None})

        assert post._decode_context_ids == [ord("a")]
        assert post._pending_decode_ids == []

    @pytest.mark.parametrize("stop_kind", ["eos", "token", "string"])
    def test_gpt_oss_retains_stop_closer(self, stop_kind):
        closer = "<|call|>"

        class ToolTokenizer:
            def decode(self, token_ids, *, skip_special_tokens):
                return "".join(closer if i == 200012 else chr(i) for i in token_ids)

        tools = convert_tools([parity_tool()])
        post = SglangStreamingPostProcessor(
            tokenizer=ToolTokenizer(),
            tool_call_parser=FunctionCallParser(
                tools=tools, tool_call_parser="gpt-oss"
            ),
            reasoning_parser=None,
            sglang_tools=tools,
            tool_call_parser_name="gpt-oss",
            eos_token_ids=[200012],
            stop_token_ids={200012},
            stop_strings={closer} if stop_kind == "string" else set(),
        )
        wire = (
            "<|start|>assistant<|channel|>commentary to=functions.get_weather"
            '<|constrain|>json<|message|>{"city":"Paris"}'
        )
        token_ids = list(wire.encode()) + [200012]
        expected_logprob_text = wire + closer
        if stop_kind == "string":
            post.process_output({"token_ids": list((wire + "<|ca").encode())})
            token_ids = list(b"ll|>ignored")
            expected_logprob_text = "ll|>"
        result = post.process_output(
            {
                "token_ids": token_ids,
                "finish_reason": None if stop_kind == "string" else "stop",
                "stop_reason": 200012 if stop_kind == "token" else None,
                "log_probs": [-0.25] * len(token_ids),
            }
        )
        assert result["finish_reason"] == "tool_calls"
        calls = result["delta"]["tool_calls"]
        assert len(calls) == 1
        assert calls[0]["function"]["name"] == "get_weather"
        assert json.loads(calls[0]["function"]["arguments"]) == {"city": "Paris"}
        assert not result["delta"].get("content")
        assert "".join(post._tool_text_parts) == wire + closer
        assert (
            "".join(entry["token"] for entry in result["logprobs"]["content"])
            == expected_logprob_text
        )
        if stop_kind == "string":
            assert post.local_stop_reason == closer
            assert post.process_output({"token_ids": list(b"later")}) is None

    @pytest.mark.parametrize("stop_kind", ["string", "token", "eos"])
    def test_json_array_retains_stop_closer(self, stop_kind):
        tools = convert_tools([parity_tool()])
        parser, _ = create_parsers(
            {"tool_choice": "required"},
            tool_call_parser_name="hermes",
            reasoning_parser_name=None,
            sglang_tools=tools,
        )
        post = SglangStreamingPostProcessor(
            tokenizer=self.ByteTokenizer(),
            tool_call_parser=parser,
            reasoning_parser=None,
            sglang_tools=tools,
            eos_token_ids=[ord("]")] if stop_kind == "eos" else [],
            stop_token_ids={ord("]")} if stop_kind == "token" else set(),
            stop_strings={"]"} if stop_kind == "string" else set(),
        )
        wire = '[{"name":"get_weather","arguments":{"city":"Paris"}}]'
        # One batch leaves argument recovery to finish-time JSON parsing.
        token_ids = list((wire + ("ignored" if stop_kind == "string" else "")).encode())
        result = post.process_output(
            {
                "token_ids": token_ids,
                "finish_reason": None if stop_kind == "string" else "stop",
                "stop_reason": ord("]") if stop_kind == "token" else None,
                "log_probs": [-0.25] * len(token_ids),
            }
        )
        assert result["finish_reason"] == "tool_calls"
        calls = result["delta"]["tool_calls"]
        assert len(calls) == 1
        assert calls[0]["function"]["name"] == "get_weather"
        assert json.loads(calls[0]["function"]["arguments"]) == {"city": "Paris"}
        assert not result["delta"].get("content")
        assert (
            "".join(entry["token"] for entry in result["logprobs"]["content"]) == wire
        )
        if stop_kind == "string":
            assert post.local_stop_reason == "]"
            assert post.process_output({"token_ids": list(b"later")}) is None

    @pytest.mark.parametrize("keep", [False, True])
    def test_reasoning_only_explicit_retention(self, keep):
        reasoner = types.SimpleNamespace(
            detector=types.SimpleNamespace(no_stop_trim=keep),
            parse_stream_chunk=lambda text: (text, ""),
        )
        post = SglangStreamingPostProcessor(
            tokenizer=self.ByteTokenizer(),
            tool_call_parser=None,
            reasoning_parser=reasoner,
            eos_token_ids=[ord("!")],
        )
        result = post.process_output(
            {"token_ids": list(b"done!"), "finish_reason": "stop"}
        )
        assert result["delta"]["reasoning_content"] == ("done!" if keep else "done")

    @pytest.mark.parametrize("retention", ["closer", "explicit"])
    def test_guided_answer_does_not_retain_disabled_parser_stops(self, retention):
        tools = convert_tools([parity_tool()])
        tool_parser, reasoner = create_parsers(
            {},
            tool_call_parser_name="hermes",
            reasoning_parser_name="qwen3",
            sglang_tools=tools,
        )
        stop = "</tool_call>"
        if retention == "explicit":
            reasoner.detector.no_stop_trim = True
            stop = "!"
        post = SglangStreamingPostProcessor(
            tokenizer=self.ByteTokenizer(),
            tool_call_parser=tool_parser,
            reasoning_parser=reasoner,
            sglang_tools=tools,
            guided_json_is_content=True,
            stop_strings={stop},
        )
        answer = '{"answer":42}'
        result = post.process_output(
            {"token_ids": list((answer + stop).encode()), "finish_reason": "stop"}
        )
        assert result["delta"]["content"] == answer
        assert not result["delta"].get("reasoning_content")
        assert not result["delta"].get("tool_calls")
        assert result["finish_reason"] == "stop"

    def test_strips_only_the_exact_matched_stop_suffix(self, tokenizer):
        """Matched metadata, not configured membership alone, selects the suffix."""
        post = SglangStreamingPostProcessor(
            tokenizer=tokenizer,
            tool_call_parser=None,
            reasoning_parser=None,
            eos_token_ids=[2, 3],
            stop_token_ids={4, 5},
        )

        assert post._strip_matched_stop_token_ids([10, 3, 2], None) == [10, 3]
        assert post._strip_matched_stop_token_ids([10, 4, 5], 5) == [10, 4]
        assert post._strip_matched_stop_token_ids([10, 4, 5], [4, 5]) == [10]

    @pytest.mark.parametrize(
        "stop_config",
        [
            {"stop_token_ids": {ord("A")}},
            {"eos_token_ids": [ord("A")]},
        ],
        ids=["request-stop-id", "model-eos-id"],
    )
    def test_length_finish_keeps_configured_token_and_logprob(self, stop_config):
        """A length finish does not turn a configured final ID into a match."""
        routed_engine = FakeRoutedEngine(
            items=[
                {
                    "token_ids": [ord("A")],
                    "finish_reason": "length",
                    "log_probs": [-0.25],
                }
            ]
        )
        processor = SglangProcessor(
            tokenizer=self.ByteTokenizer(),
            routed_engine=routed_engine,
            tool_call_parser_name=None,
            reasoning_parser_name=None,
            eos_token_ids=None,
        )
        post = SglangStreamingPostProcessor(
            tokenizer=self.ByteTokenizer(),
            tool_call_parser=None,
            reasoning_parser=None,
            **stop_config,
        )

        async def collect():
            return [
                item
                async for item in processor._generate_and_stream(
                    "req-length",
                    {"model": "test-model", "logprobs": True},
                    {},
                    post,
                )
            ]

        chunks = _delta_steps(asyncio.run(collect()))

        assert len(chunks) == 1
        choice = chunks[0]
        assert choice["delta"]["content"] == "A"
        assert choice["finish_reason"] == "length"
        assert choice["logprobs"]["content"] == [
            {
                "token": "A",
                "logprob": -0.25,
                "bytes": [65],
                "top_logprobs": [],
            }
        ]

    def test_string_match_inside_configured_stop_token_keeps_visible_prefix(
        self, tokenizer
    ):
        """An engine-reported string match wins over configured token membership."""
        token_ids = tokenizer.encode("alphabet")
        assert len(token_ids) == 1
        post = SglangStreamingPostProcessor(
            tokenizer=tokenizer,
            tool_call_parser=None,
            reasoning_parser=None,
            stop_strings={"pha"},
            stop_token_ids=set(token_ids),
        )

        choice = post.process_output(
            {
                "token_ids": token_ids,
                "finish_reason": "stop",
                "stop_reason": "pha",
                "stop_terminated": True,
            }
        )

        assert choice is not None
        assert choice["delta"]["content"] == "al"
        assert choice["finish_reason"] == "stop"

    def test_request_stop_token_id_is_hidden_by_python_frontend(self):
        """Match the Rust frontend when SGLang returns a request stop token."""

        class RequestTokenizer(self.ByteTokenizer):
            chat_template = "{{ messages }}"
            eos_token_id = 0

            def encode(self, text, *, add_special_tokens=False):
                del add_special_tokens
                return list(text.encode())

            def apply_chat_template(self, messages, **kwargs):
                del messages, kwargs
                return [1, 2, 3]

        tokenizer = RequestTokenizer()
        generated_ids = tokenizer.encode("Hello world", add_special_tokens=False)
        assert len(generated_ids) >= 2
        stop_token_id = generated_ids[-1]
        visible_ids = generated_ids[:-1]
        routed_engine = FakeRoutedEngine(
            items=[
                {
                    # Native SGLang includes the matched stop position.
                    "token_ids": generated_ids,
                    "finish_reason": "stop",
                    "stop_reason": stop_token_id,
                }
            ]
        )
        processor = SglangProcessor(
            tokenizer=tokenizer,
            routed_engine=routed_engine,
            tool_call_parser_name=None,
            reasoning_parser_name=None,
            eos_token_ids=[tokenizer.eos_token_id],
        )
        request = {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Say hello"}],
            "stop_token_ids": [stop_token_id],
            # Displaying special tokens must not expose a matched stop suffix.
            "skip_special_tokens": False,
        }

        async def collect():
            return [item async for item in processor.generator(request)]

        items = asyncio.run(collect())
        content = "".join(
            chunk["delta"].get("content", "") for chunk in _delta_steps(items)
        )

        assert routed_engine.requests[0]["stop_conditions"]["stop_token_ids"] == [
            stop_token_id
        ]
        assert content == tokenizer.decode(visible_ids, skip_special_tokens=False)


# ---------------------------------------------------------------------------
# SglangStreamingPostProcessor: fast plain text path
# ---------------------------------------------------------------------------


class TestFastPlainTextPath:  # FRONTEND.6 — fast path that skips parser when no markers
    """Test the fast path when no parsers are active."""

    def test_fast_path_active(self, tokenizer):
        """No parsers -> fast plain text path."""
        post = SglangStreamingPostProcessor(
            tokenizer=tokenizer, tool_call_parser=None, reasoning_parser=None
        )
        assert post._fast_plain_text is True

    def test_fast_path_inactive_with_reasoning(self, tokenizer):
        """Reasoning parser disables fast path."""
        from sglang.srt.parser.reasoning_parser import ReasoningParser

        rp = ReasoningParser(model_type="qwen3", stream_reasoning=True)
        post = SglangStreamingPostProcessor(
            tokenizer=tokenizer, tool_call_parser=None, reasoning_parser=rp
        )
        assert post._fast_plain_text is False

    def test_fast_path_content_output(self, tokenizer):
        """Fast path produces role and content in delta."""
        post = SglangStreamingPostProcessor(
            tokenizer=tokenizer, tool_call_parser=None, reasoning_parser=None
        )
        token_ids = tokenizer.encode("Hello")
        choice = post.process_output({"token_ids": token_ids, "finish_reason": None})
        assert choice is not None
        assert choice["delta"]["role"] == "assistant"
        assert "content" in choice["delta"]
        assert choice["index"] == 0
        assert choice["logprobs"] is None

    def test_fast_path_emits_role_only_once(self, tokenizer):
        """Only the first emitted content delta includes the assistant role."""
        post = SglangStreamingPostProcessor(
            tokenizer=tokenizer, tool_call_parser=None, reasoning_parser=None
        )
        token_ids = tokenizer.encode("Hello world again", add_special_tokens=False)
        assert len(token_ids) >= 2

        first = post.process_output({"token_ids": token_ids[:1], "finish_reason": None})
        second = post.process_output(
            {"token_ids": token_ids[1:], "finish_reason": None}
        )

        assert first is not None
        assert first["delta"]["role"] == "assistant"
        assert second is not None
        assert "role" not in second["delta"]

    def test_finish_only_output_emits_initial_role(self, tokenizer):
        """An immediate finish still emits the stream's initial role."""
        post = SglangStreamingPostProcessor(
            tokenizer=tokenizer, tool_call_parser=None, reasoning_parser=None
        )

        choice = post.process_output({"token_ids": [], "finish_reason": "stop"})

        assert choice is not None
        assert choice["delta"] == {"role": "assistant"}
        assert choice["finish_reason"] == "stop"


# ---------------------------------------------------------------------------
# SglangStreamingPostProcessor: reasoning parsing
# ---------------------------------------------------------------------------


class TestReasoningParsing:  # FRONTEND.9 — reasoning ↔ tool-call orchestration
    """Test reasoning content extraction via post-processor."""

    def test_reasoning_separated(self, tokenizer):
        """<think>...</think> content goes to reasoning_content field."""
        from sglang.srt.parser.reasoning_parser import ReasoningParser

        rp = ReasoningParser(model_type="qwen3", stream_reasoning=True)
        post = SglangStreamingPostProcessor(
            tokenizer=tokenizer, tool_call_parser=None, reasoning_parser=rp
        )
        text = "<think>\nLet me think about this.\n</think>\n\nThe answer is 42."
        token_ids = tokenizer.encode(text)

        reasoning = ""
        content = ""
        roles = []
        for i in range(0, len(token_ids), 5):
            batch = token_ids[i : i + 5]
            is_last = i + 5 >= len(token_ids)
            choice = post.process_output(
                {"token_ids": batch, "finish_reason": "stop" if is_last else None}
            )
            if choice:
                delta = choice.get("delta", {})
                if "role" in delta:
                    roles.append(delta["role"])
                reasoning += delta.get("reasoning_content", "")
                content += delta.get("content", "")

        assert "think about this" in reasoning
        assert "42" in content
        assert roles == ["assistant"]

    @pytest.mark.parametrize(
        ("parser_name", "reasoning_output", "expected_reasoning", "tool_choice"),
        [
            ("qwen3", None, "", "required"),
            ("qwen3", "Check the request.</think>", "Check the request.", "required"),
            ("qwen3", "[check the request]</think>", "[check the request]", "required"),
            (
                "mistral",
                "[THINK]Check the request.[/THINK]",
                "Check the request.",
                "required",
            ),
        ],
    )
    def test_required_tool_distinguishes_bare_json_from_reasoning(
        self, tokenizer, parser_name, reasoning_output, expected_reasoning, tool_choice
    ):
        """Guided tool JSON bypasses only when the complete output is bare JSON."""
        request = {
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"],
                        },
                    },
                }
            ],
            "tool_choice": tool_choice_value(tool_choice),
        }
        tools = convert_tools(request["tools"])
        tool_parser, reasoning_parser = create_parsers(
            request,
            tool_call_parser_name=None,
            reasoning_parser_name=parser_name,
            sglang_tools=tools,
            force_reasoning=True,
        )
        assert reasoning_parser is not None
        case_tokenizer = copy.deepcopy(tokenizer)
        detector = reasoning_parser.detector
        # Model tokenizers keep their reasoning delimiters atomic.
        case_tokenizer.add_special_tokens(
            {
                "additional_special_tokens": [
                    detector.think_start_token,
                    detector.think_end_token,
                ]
            }
        )
        post = SglangStreamingPostProcessor(
            tokenizer=case_tokenizer,
            tool_call_parser=tool_parser,
            reasoning_parser=reasoning_parser,
            sglang_tools=tools,
            guided_json_is_content=reasoning_output is None,
        )

        tool_json = json.dumps(
            [{"name": "get_weather", "parameters": {"city": "New York"}}]
        )
        text = f"{reasoning_output or ''}{tool_json}"
        token_ids = case_tokenizer.encode(text)
        reasoning = ""
        content = ""
        tool_calls = []
        finish_reason = None
        for offset in range(0, len(token_ids), 3):
            batch = token_ids[offset : offset + 3]
            is_last = offset + 3 >= len(token_ids)
            choice = post.process_output(
                {"token_ids": batch, "finish_reason": "stop" if is_last else None}
            )
            if choice:
                delta = choice.get("delta", {})
                reasoning += delta.get("reasoning_content", "")
                content += delta.get("content", "")
                tool_calls.extend(delta.get("tool_calls", []))
                finish_reason = choice.get("finish_reason") or finish_reason

        assert reasoning == expected_reasoning
        assert content == ""
        assert finish_reason == "tool_calls"
        assert len(tool_calls) == 1
        assert tool_calls[0]["function"]["name"] == "get_weather"
        assert json.loads(tool_calls[0]["function"]["arguments"]) == {
            "city": "New York"
        }

    @pytest.mark.core
    @pytest.mark.timeout(60)
    @pytest.mark.parametrize(
        ("chunk_size", "finish_with_tokens"), [(1, False), (10000, True)]
    )
    @pytest.mark.parametrize(
        ("text", "expected_reasoning", "expected_content", "finish_reason"),
        [
            ('{"answer":42}', '{"answer":42}', "", "stop"),
            ('{"answer":42}', '{"answer":42}', "", "length"),
            (
                '{"answer":41}</think>{"answer":42}',
                '{"answer":41}',
                '{"answer":42}',
                "stop",
            ),
        ],
    )
    def test_structured_response_preserves_reasoning_boundaries(
        self,
        tokenizer,
        chunk_size,
        finish_with_tokens,
        text,
        expected_reasoning,
        expected_content,
        finish_reason,
    ):
        _, reasoning_parser = create_parsers(
            {},
            tool_call_parser_name=None,
            reasoning_parser_name="qwen3",
            force_reasoning=True,
        )
        assert reasoning_parser is not None
        case_tokenizer = copy.deepcopy(tokenizer)
        detector = reasoning_parser.detector
        case_tokenizer.add_special_tokens(
            {
                "additional_special_tokens": [
                    detector.think_start_token,
                    detector.think_end_token,
                ]
            }
        )
        post = SglangStreamingPostProcessor(
            tokenizer=case_tokenizer,
            tool_call_parser=None,
            reasoning_parser=reasoning_parser,
        )
        token_ids = case_tokenizer.encode(text, add_special_tokens=False)
        responses = []
        for offset in range(0, len(token_ids), chunk_size):
            is_last = offset + chunk_size >= len(token_ids)
            choice = post.process_output(
                {
                    "token_ids": token_ids[offset : offset + chunk_size],
                    "finish_reason": (
                        finish_reason if finish_with_tokens and is_last else None
                    ),
                }
            )
            if choice:
                responses.append(choice)
        if not finish_with_tokens:
            terminal = post.process_output(
                {"token_ids": [], "finish_reason": finish_reason}
            )
            assert terminal is not None
            responses.append(terminal)
        content = "".join(item["delta"].get("content", "") for item in responses)
        reasoning = "".join(
            item["delta"].get("reasoning_content", "") for item in responses
        )
        assert content == expected_content
        assert reasoning == expected_reasoning
        assert responses[-1]["finish_reason"] == finish_reason


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------


class TestUtilities:  # (mixed — see per-test annotations)
    """Test shared utility functions."""

    def test_random_uuid_format(self):  # FRONTEND.4
        """random_uuid produces 16-char hex string."""
        uid = random_uuid()
        assert len(uid) == 16
        int(uid, 16)  # Should not raise

    def test_random_uuid_unique(self):  # FRONTEND.4
        """Two calls produce different UUIDs."""
        assert random_uuid() != random_uuid()

    def test_random_call_id_format(self):  # FRONTEND.4
        """random_call_id produces call_<16hex> format."""
        cid = random_call_id()
        assert cid.startswith("call_")
        assert len(cid) == 21  # "call_" + 16 hex chars
        int(cid[5:], 16)  # Should not raise

    def test_nvext_extra_field_requested(self):
        assert nvext_extra_field_requested(
            {"nvext": {"extra_fields": ["stop_reason"]}}, "stop_reason"
        )
        assert not nvext_extra_field_requested({"nvext": {}}, "stop_reason")
        assert not nvext_extra_field_requested({}, "stop_reason")


# ---------------------------------------------------------------------------
# SglangPreprocessWorkerResult picklability
# ---------------------------------------------------------------------------


class TestWorkerResultPicklability:  # FRONTEND.7 — worker subprocess boundary picklability
    """Test that worker results survive ProcessPoolExecutor round-trip."""

    def test_full_result(self):
        """Full SglangPreprocessWorkerResult survives pickle round-trip."""
        import pickle

        result = SglangPreprocessWorkerResult(
            prompt_token_ids=[1, 2, 3],
            dynamo_preproc={
                "model": "test-model",
                "token_ids": [1, 2, 3],
                "stop_conditions": {
                    "max_tokens": 100,
                    "stop": [],
                    "stop_token_ids": [2],
                    "min_tokens": 0,
                    "ignore_eos": False,
                },
                "sampling_options": {
                    "n": 1,
                    "presence_penalty": 0.0,
                    "frequency_penalty": 0.0,
                    "repetition_penalty": 1.0,
                    "temperature": 1.0,
                    "top_p": 1.0,
                    "top_k": -1,
                    "min_p": 0.0,
                    "seed": None,
                },
                "output_options": {
                    "logprobs": None,
                    "prompt_logprobs": None,
                    "skip_special_tokens": True,
                },
                "eos_token_ids": [2],
                "annotations": [],
            },
            request={"model": "test-model", "messages": [], "tools": None},
        )

        data = pickle.dumps(result)
        restored = pickle.loads(data)

        assert restored.prompt_token_ids == result.prompt_token_ids
        assert restored.dynamo_preproc == result.dynamo_preproc
        assert restored.request == result.request


# ---------------------------------------------------------------------------
# chat_template_kwargs forwarding
# ---------------------------------------------------------------------------


@pytest.mark.core
class TestChatTemplateKwargsForwarding:
    """chat_template_kwargs from the request are forwarded to apply_chat_template.

    Uses Qwen3 which supports enable_thinking: False to suppress <think> blocks.
    """

    @staticmethod
    def _messages():
        return [{"role": "user", "content": "Hello"}]

    def _preprocess(self, request, tokenizer):
        return preprocess_chat_request(
            request,
            tokenizer=tokenizer,
            tool_call_parser_name=None,
            reasoning_parser_name=None,
        )

    def _decode(self, tokenizer, token_ids: list[int]) -> str:
        return tokenizer.decode(token_ids, skip_special_tokens=False)

    def test_qwen3_enable_thinking_true_no_closed_think_block(self, tokenizer):
        """enable_thinking=True leaves reasoning open (model generates <think> itself)."""
        result = self._preprocess(
            {
                "model": MODEL,
                "messages": self._messages(),
                "chat_template_kwargs": {"enable_thinking": True},
            },
            tokenizer,
        )
        prompt = self._decode(tokenizer, result.prompt_token_ids)
        assert "</think>" not in prompt

    def test_qwen3_thinking_flag_changes_tokens(self, tokenizer):
        """enable_thinking=True vs False produces different token sequences."""
        think = self._preprocess(
            {
                "model": MODEL,
                "messages": self._messages(),
                "chat_template_kwargs": {"enable_thinking": True},
            },
            tokenizer,
        )
        no_think = self._preprocess(
            {
                "model": MODEL,
                "messages": self._messages(),
                "chat_template_kwargs": {"enable_thinking": False},
            },
            tokenizer,
        )
        assert think.prompt_token_ids != no_think.prompt_token_ids


class TestThinkingControlParity:  # FRONTEND.10
    # Keep SGLang's thinking kwargs aligned with the shared backend matrix.
    @pytest.mark.parametrize("case", THINKING_PARITY_CASES, ids=lambda case: case.name)
    def test_shared_thinking_policy(self, case):
        class CapturingTokenizer:
            chat_template = "template"

            def apply_chat_template(self, messages, **kwargs):
                return [1, 2, 3]

        result = preprocess_chat_request(
            {
                "model": MODEL,
                "messages": [{"role": "user", "content": "Hello"}],
                **case.request,
            },
            tokenizer=CapturingTokenizer(),
            tool_call_parser_name=None,
            reasoning_parser_name=None,
        )
        assert result.request.get("chat_template_kwargs", {}) == case.expected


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
def test_preprocess_preserves_responses_native_tools(native, choice, exclude):
    seen = []
    template = (
        "{% set deferred_render_mode = deferred_render_mode | default('tool_name_only') %}"
        if native
        else ""
    ) + "TOOL_USE {{ tools | tojson }}"
    default = "DEFAULT {{ tools | tojson }}"

    class CapturingTokenizer:
        chat_template = template

        def get_chat_template(self, chat_template=None, tools=None):
            return chat_template or (template if tools else default)

        def apply_chat_template(self, messages, **kwargs):
            seen.append(
                (
                    kwargs.get("tools"),
                    kwargs.get("chat_template")
                    or self.get_chat_template(tools=kwargs.get("tools")),
                )
            )
            return [1]

    function = {"name": "read", "parameters": {"type": "object"}}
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
        "tools": [{"type": "function", "function": function}],
    }
    request["responses_native_tools"] = {
        "tools": [{"type": "function", "function": {**function, "name": "fs.read"}}],
        "template_tools": catalog,
        "messages": request["messages"],
        "tool_choice": choice,
    }
    result = preprocess_chat_request(
        request,
        tokenizer=CapturingTokenizer(),
        tool_call_parser_name=None,
        reasoning_parser_name=None,
        exclude_tools_when_tool_choice_none=exclude,
    )
    excluded = choice == "none" and exclude
    assert result.request["tools"][0]["function"]["name"] == (
        "fs.read" if native and not excluded else "read"
    )
    rendered_tools, selected_template = seen[0]
    assert selected_template == (default if excluded else template)
    if excluded:
        assert rendered_tools is None
    elif native:
        assert rendered_tools == catalog
    else:
        assert rendered_tools[0]["type"] == "function"
        assert rendered_tools[0]["function"]["name"] == "read"
    assert request["tools"][0]["function"]["name"] == "read"


@pytest.fixture(scope="module")
def tekken_only_tokenizer(tmp_path_factory):
    """A checkpoint with tekken.json and no tokenizer.json, loaded as the frontend does."""
    model_dir = tmp_path_factory.mktemp("tekken_only")
    shutil.copy(
        Path(mistral_common.__file__).parent / "data" / "tekken_240911.json",
        model_dir / "tekken.json",
    )
    # SGLang warns for every tokenizer that is not a PreTrainedTokenizerFast.
    with pytest.warns(UserWarning, match="Using a slow tokenizer"):
        return _load_tokenizer(str(model_dir), trust_remote_code=False)


@pytest.mark.core
def test_tekken_only_tokenizer_renders_responses_native_tools(tekken_only_tokenizer):
    """Native-tools Responses requests render through a mistral-common tokenizer (#20466)."""
    assert "MistralCommon" in type(tekken_only_tokenizer).__name__
    function = {"name": "read", "parameters": {"type": "object"}}
    request = {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Read a file"}],
        "tools": [{"type": "function", "function": function}],
    }
    native_request = {
        **request,
        "responses_native_tools": {
            "tools": [
                {"type": "function", "function": {**function, "name": "fs.read"}}
            ],
            "template_tools": [
                {
                    "type": "namespace",
                    "name": "fs",
                    "description": "Files",
                    "tools": [function],
                }
            ],
            "messages": request["messages"],
            "tool_choice": "auto",
        },
    }
    engine = FakeRoutedEngine(items=[{"token_ids": [], "finish_reason": "stop"}])
    processor = SglangProcessor(
        tokenizer=tekken_only_tokenizer,
        routed_engine=engine,
        tool_call_parser_name="mistral",
        reasoning_parser_name=None,
        eos_token_ids=None,
    )

    async def collect(chat_request):
        return [item async for item in processor.generator(chat_request)]

    asyncio.run(collect(native_request))
    asyncio.run(collect(request))
    # No native-tools template exists, so the prompt is the function-tools prompt.
    assert engine.requests[0]["token_ids"] == engine.requests[1]["token_ids"]


class TestGlmNativeOutput:
    _assembled = staticmethod(_assembled_tool_calls)

    _MALFORMED_CALL = '<tool_call>bad<arg_key>value</arg_key><arg_value>{"bad":"unfinished</arg_value></tool_call>'

    @staticmethod
    def _malformed_call_tools():
        return convert_tools(
            [
                {
                    "type": "function",
                    "function": {
                        "name": "bad",
                        "parameters": {"properties": {"value": {"type": "object"}}},
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "f",
                        "parameters": {"properties": {"x": {"type": "string"}}},
                    },
                },
            ]
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stream", [True, False])
    @pytest.mark.parametrize(
        "tool_choice",
        ["auto", "required", {"type": "function", "function": {"name": "get_weather"}}],
    )
    async def test_reasoning_and_tool_output_follow_request_mode(
        self, tokenizer, stream, tool_choice
    ):
        text = (
            "done</think><tool_call>get_weather<arg_key>city</arg_key>"
            "<arg_value><think>Paris</think></arg_value></tool_call>"
        )
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        engine = FakeRoutedEngine(
            items=[{"token_ids": token_ids, "finish_reason": "stop"}]
        )
        processor = SglangProcessor(
            tokenizer,
            engine,
            "glm47",
            "glm45",
            [tokenizer.eos_token_id],
            full_assistant_ebnf_supported=True,
        )
        request = {
            "model": "test",
            "messages": [{"role": "user", "content": "weather"}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                        },
                    },
                }
            ],
            "stream": stream,
            "tool_choice": tool_choice,
        }
        choices = []
        async for step in processor._generator_inner(request):
            if "delta" in step:
                choices.append(step)
        calls = self._assembled(
            {
                "tool_calls": [
                    call
                    for choice in choices
                    for call in choice["delta"].get("tool_calls", [])
                ]
            }
        )
        city = json.loads(calls[0]["arguments"])["city"]
        assert city == ("Paris</think>" if stream else "<think>Paris</think>")
        assert choices[-1]["finish_reason"] == "stop"
        assert engine.requests[0]["sampling_options"]["guided_decoding"][
            "ebnf_full_assistant"
        ]
        assert engine.requests[0]["require_reasoning"] is False

    @pytest.mark.parametrize("stream", [True, False])
    def test_native_reasoning_is_emitted_as_content_when_requested(
        self, tokenizer, stream
    ):
        _, reasoning_parser = create_parsers(
            {},
            tool_call_parser_name=None,
            reasoning_parser_name="glm45",
            force_reasoning=True,
        )
        post = SglangStreamingPostProcessor(
            tokenizer=tokenizer,
            tool_call_parser=None,
            reasoning_parser=reasoning_parser,
            native_glm_stream=stream,
            separate_reasoning=False,
        )
        token_ids = tokenizer.encode("plan</think>answer", add_special_tokens=False)
        choice = post.process_output({"token_ids": token_ids, "finish_reason": "stop"})
        assert choice["delta"]["content"] == "plananswer"
        assert "reasoning_content" not in choice["delta"]

    def test_native_guidance_survives_worker_preprocessing(
        self, tokenizer, monkeypatch
    ):
        for name, value in {
            "_w_tokenizer": tokenizer,
            "_w_tool_call_parser_name": "glm47",
            "_w_reasoning_parser_name": "glm45",
            "_w_full_assistant_ebnf_supported": True,
            "_w_structural_tag_mode": "off",
            "_w_prompt_renderer": build_prompt_renderer(
                tokenizer, tool_call_parser_name="glm47", reasoning_parser_name="glm45"
            ),
        }.items():
            monkeypatch.setattr(sglang_processor_module, name, value)
        request = {
            "model": MODEL,
            "messages": [{"role": "user", "content": "test"}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "f",
                        "parameters": {
                            "type": "object",
                            "properties": {"x": {"type": "string"}},
                        },
                    },
                }
            ],
            "tool_choice": "required",
        }
        result = _preprocess_worker(request, MODEL, [tokenizer.eos_token_id])
        guided = result.dynamo_preproc["sampling_options"]["guided_decoding"]
        assert guided["ebnf_full_assistant"] is True
        assert result.dynamo_preproc["require_reasoning"] is False
        parser, _ = create_parsers(
            result.request,
            tool_call_parser_name="glm47",
            reasoning_parser_name="glm45",
            force_reasoning=result.force_reasoning,
            guided_decoding=guided,
            tokenizer=tokenizer,
        )
        assert isinstance(parser, FunctionCallParser)

    def test_always_thinking_template_overrides_enable_thinking_false(self):
        template = (
            "[gMASK]<sop>Reasoning Effort: Max <tool_call><arg_key><arg_value>"
            "<|assistant|><think>"
        )
        force = sglang_prepost_module.detect_force_reasoning_from_template(template)
        assert force
        assert resolve_request_force_reasoning(
            {"chat_template_kwargs": {"enable_thinking": False}},
            "glm45",
            force,
            template=template,
        )

    @pytest.mark.parametrize("field", ["thinking_token_budget", "nvext"])
    @pytest.mark.parametrize("budget", [0, 16])
    def test_explicit_budget_keeps_legacy_guidance(self, tokenizer, field, budget):
        tool = parity_tool()
        tool["function"]["strict"] = False
        request = {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Weather in Paris?"}],
            "tools": [tool],
            "tool_choice": "required",
            field: {"max_thinking_tokens": budget} if field == "nvext" else budget,
        }
        pre = preprocess_chat_request(
            request,
            tokenizer=tokenizer,
            tool_call_parser_name="glm47",
            reasoning_parser_name="glm45",
            full_assistant_ebnf_supported=True,
        )
        assert pre.guided_decoding
        assert not pre.guided_decoding.get("ebnf_full_assistant")
        assert _guided_output_requires_reasoning(
            request, pre.force_reasoning, "glm45", pre.guided_decoding
        )
        wire = _build_dynamo_preproc(
            pre.request,
            pre.prompt_token_ids,
            MODEL,
            None,
            force_reasoning=pre.force_reasoning,
            guided_decoding=pre.guided_decoding,
        )
        assert wire["stop_conditions"]["max_thinking_tokens"] == budget
        assert wire["require_reasoning"] is True

    @pytest.mark.timeout(60)
    @pytest.mark.parametrize(
        ("field", "prompt_open"),
        [
            ("chat_template_kwargs", True),
            ("chat_template_args", True),
            ("chat_template_kwargs", False),
        ],
    )
    def test_glm47_grammar_follows_rendered_reasoning_boundary(
        self, tokenizer, tool_grammar_compiler, field, prompt_open
    ):
        generation = _GLM_OPEN_GENERATION if prompt_open else _GLM_CLOSED_GENERATION
        tool = parity_tool()
        tool["function"]["strict"] = False
        result = preprocess_chat_request(
            {
                "model": MODEL,
                "messages": [{"role": "user", "content": "Check the weather."}],
                "tools": [tool],
                "tool_choice": "required",
                field: {"enable_thinking": not prompt_open},
            },
            tool_call_parser_name="glm47",
            reasoning_parser_name="glm45",
            tokenizer=_glm_tokenizer(tokenizer, generation),
            full_assistant_ebnf_supported=True,
        )
        assert result.force_reasoning is prompt_open
        assert (result.reasoning_parser is not None) is prompt_open
        assert result.guided_decoding["ebnf_full_assistant"] is True

        compiled = tool_grammar_compiler.compile_grammar(
            result.guided_decoding["grammar"]
        )
        call = (
            "<tool_call>get_weather<arg_key>city</arg_key>"
            "<arg_value>Paris</arg_value></tool_call>"
        )
        assert (
            xgr.GrammarMatcher(compiled).accept_string("Checking.</think>" + call)
            is prompt_open
        )
        assert xgr.GrammarMatcher(compiled).accept_string(call) is not prompt_open

    @pytest.mark.parametrize("field", ["chat_template_kwargs", "chat_template_args"])
    @pytest.mark.parametrize("legacy_detector", [False, True])
    def test_force_nonempty_content_reaches_native_parser(
        self, field, legacy_detector, monkeypatch
    ):
        if legacy_detector:
            detector = sglang_prepost_module.ReasoningParser.DetectorMap["glm45"]

            class LegacyGlm45Detector(detector):
                # SGLang 0.5.11's constructor does not accept parser options.
                def __init__(self, stream_reasoning=True, force_reasoning=False):
                    super().__init__(
                        stream_reasoning=stream_reasoning,
                        force_reasoning=force_reasoning,
                    )

            monkeypatch.setitem(
                sglang_prepost_module.ReasoningParser.DetectorMap,
                "glm45",
                LegacyGlm45Detector,
            )
        request = {field: {"force_nonempty_content": True}}
        _, reasoning = create_parsers(
            request,
            tool_call_parser_name=None,
            reasoning_parser_name="glm45",
            force_reasoning=True,
        )
        # Older detectors keep their existing reasoning-only behavior.
        expected = ("Hello", "") if legacy_detector else ("", "Hello")
        assert reasoning.parse_non_stream("Hello") == expected
        assert request[field] == {"force_nonempty_content": True}

    @pytest.mark.parametrize("call_count", [2, 3])
    @pytest.mark.parametrize("batch_size", [1, 20, 10000])
    def test_finish_drains_buffered_tool_calls(self, tokenizer, call_count, batch_size):
        tools = convert_tools([parity_tool()])
        output = GlmOutputParser(
            reasoning_parser=None,
            tool_parser=FunctionCallParser(tools, "glm47"),
            tools=tools,
            stream=True,
        )
        token_ids = tokenizer.encode(
            "".join(
                "<tool_call>get_weather<arg_key>city</arg_key>"
                f"<arg_value>City{index}</arg_value></tool_call>"
                for index in range(call_count)
            ),
            add_special_tokens=False,
        )
        deltas = [
            delta
            for start in range(0, len(token_ids), batch_size)
            for delta in output.parse(
                tokenizer.decode(token_ids[start : start + batch_size]),
                "stop" if start + batch_size >= len(token_ids) else None,
            )
        ]
        calls = self._assembled(
            {
                "tool_calls": [
                    call for delta in deltas for call in delta.get("tool_calls", [])
                ]
            }
        )
        assert [call["name"] for call in calls.values()] == ["get_weather"] * call_count
        assert [json.loads(call["arguments"]) for call in calls.values()] == [
            {"city": f"City{index}"} for index in range(call_count)
        ]

    @pytest.mark.parametrize("stream", [True, False])
    @pytest.mark.parametrize("calls", [(), ("Paris",), ("Tokyo",)])
    def test_only_dedicated_token_ids_open_glm_tools(self, tokenizer, stream, calls):
        raw_tools = [parity_tool()]
        tool_parser, _ = create_parsers(
            {"tools": raw_tools},
            tool_call_parser_name="glm47",
            reasoning_parser_name=None,
        )
        post = SglangStreamingPostProcessor(
            tokenizer=tokenizer,
            tool_call_parser=tool_parser,
            reasoning_parser=None,
            sglang_tools=convert_tools(raw_tools),
            tool_call_parser_name="glm47",
            native_glm_stream=stream,
        )
        marker_ids = sglang_prepost_module.tool_call_marker_token_ids(
            tokenizer, "glm47"
        )
        assert len(marker_ids) == 2
        pieces = ["Here is an XML example: "]
        token_ids = tokenizer.encode(pieces[0], add_special_tokens=False)
        for city in ("Paris", "Tokyo"):
            body = f"get_weather<arg_key>city</arg_key><arg_value>{city}</arg_value>"
            frame = f"<tool_call>{body}</tool_call>"
            native_ids = tokenizer.encode(frame, add_special_tokens=False)
            assert set(marker_ids) <= set(native_ids)
            literal_ids = [
                token
                for piece in ("<", "tool_call", ">", body, "</", "tool_call", ">")
                for token in tokenizer.encode(piece, add_special_tokens=False)
            ]
            assert not set(marker_ids).intersection(literal_ids)
            assert (
                tokenizer.decode(native_ids) == tokenizer.decode(literal_ids) == frame
            )
            token_ids.extend(native_ids if city in calls else literal_ids)
            if city not in calls:
                pieces.append(frame)

        # Spread ordinary and dedicated markers across engine chunks as well.
        choices = []
        for index in range(0, len(token_ids), 3):
            end = index + 3
            result = post.process_output(
                {
                    "token_ids": token_ids[index:end],
                    "finish_reason": "stop" if end >= len(token_ids) else None,
                }
            )
            choices.extend(
                result if isinstance(result, list) else [result] if result else []
            )
        assert "".join(
            choice["delta"].get("content", "") for choice in choices
        ) == "".join(pieces)
        assembled = self._assembled(
            {
                "tool_calls": [
                    call
                    for choice in choices
                    for call in choice["delta"].get("tool_calls", [])
                ]
            }
        )
        assert [
            json.loads(call["arguments"])["city"] for call in assembled.values()
        ] == list(calls)
        assert choices[-1]["finish_reason"] == ("tool_calls" if calls else "stop")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("delimiter_gate", [True, False])
    async def test_terminal_drain_preserves_event_order_and_metadata(
        self, tokenizer, monkeypatch, delimiter_gate
    ):
        assert sglang_prepost_module.tool_call_marker_token_ids(tokenizer, "glm47")
        if not delimiter_gate:
            monkeypatch.setattr(
                sglang_prepost_module, "tool_call_marker_token_ids", lambda *_: ()
            )
        text = (
            "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>"
            " then "
            "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Tokyo</arg_value></tool_call>"
            " done."
        )
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        earlier_ids = tokenizer.encode("Checking. ", add_special_tokens=False)
        engine = FakeRoutedEngine(
            items=[
                {"token_ids": earlier_ids, "finish_reason": None},
                {
                    "token_ids": token_ids,
                    "finish_reason": "stop",
                    "completion_usage": {"prompt_tokens": 1},
                },
            ]
        )
        processor = SglangProcessor(
            tokenizer,
            engine,
            "glm47",
            None,
            [tokenizer.eos_token_id],
            full_assistant_ebnf_supported=True,
        )
        request = {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Check both cities."}],
            "tools": [parity_tool()],
            "stream": True,
            "stream_options": {"include_usage": True},
            "nvext": {"extra_fields": ["completion_token_ids"]},
        }
        frames = _delta_steps(
            [step async for step in processor._generator_inner(request)]
        )
        events = []
        for frame in frames:
            delta = frame["delta"]
            if content := delta.get("content"):
                events.append(("content", content))
            for call in delta.get("tool_calls", []):
                if name := call["function"].get("name"):
                    events.append(("tool", name))
        assert events == [
            ("content", "Checking. "),
            ("tool", "get_weather"),
            ("content", " then "),
            ("tool", "get_weather"),
            ("content", " done."),
        ]
        assert all("finish_reason" not in frame for frame in frames[:-1])
        assert frames[-1]["finish_reason"] == "stop"
        assert frames[0]["completion_token_ids"] == earlier_ids
        assert all(not frame.get("token_ids") for frame in frames[1:-1])
        assert all(not frame.get("completion_token_ids") for frame in frames[1:-1])
        assert all("completion_usage" not in frame for frame in frames[:-1])
        assert frames[-1]["completion_usage"] == {"prompt_tokens": 1}
        assert frames[-1]["completion_token_ids"] == token_ids
        assert _reported_tokens(frames) == len(earlier_ids) + len(token_ids)

    @pytest.mark.skipif(
        sys.get_int_max_str_digits() == 0,
        reason="Python integer conversion limit disabled",
    )
    def test_oversized_integer_does_not_fail_finalization(self):
        tools = convert_tools(
            [
                {
                    "type": "function",
                    "function": {
                        "name": "f",
                        "parameters": {
                            "type": "object",
                            "properties": {"value": {"type": "object"}},
                        },
                    },
                }
            ]
        )
        output = GlmOutputParser(
            reasoning_parser=None,
            tool_parser=FunctionCallParser(tools, "glm47"),
            tools=tools,
            stream=True,
        )
        value = '{"n":' + "1" * (sys.get_int_max_str_digits() + 1) + "}"
        deltas = output.parse(
            f"<tool_call>f<arg_key>value</arg_key><arg_value>{value}</arg_value></tool_call>",
            None,
        )
        emitted = self._assembled(deltas)
        assert emitted[0]["arguments"] == '{"value": ' + value + "}"
        assert self._assembled(deltas + output.parse("", "stop")) == emitted

    def test_native_later_call_needs_no_second_parse(self, monkeypatch):
        tools = self._malformed_call_tools()
        native = FunctionCallParser(tools, "glm47")
        if not hasattr(native, "parse_stream_segments"):
            pytest.skip("Requires the SGLang 1.0 streaming detector")

        def unexpected_batch_parse(*args):
            pytest.fail("Native streaming should never reparse the output")

        monkeypatch.setattr(
            FunctionCallParser, "parse_non_stream", unexpected_batch_parse
        )
        output = GlmOutputParser(
            reasoning_parser=None, tool_parser=native, tools=tools, stream=True
        )
        text = (
            self._MALFORMED_CALL
            + "<tool_call>f<arg_key>x</arg_key><arg_value>Paris</arg_value></tool_call>"
        )
        calls = self._assembled(output.parse(text, "stop"))
        assert [call["name"] for call in calls.values()] == ["bad", "f"]
        assert calls[0]["arguments"] == '{"value": {"bad":"unfinished}'
        assert json.loads(calls[1]["arguments"]) == {"x": "Paris"}

    def test_legacy_detector_keeps_its_malformed_call_without_reparsing(self):
        def parse_chunk(text):
            assert text, "The legacy drain stops at malformed arguments"
            return "", [
                ToolCallItem(
                    tool_index=0, name="bad", parameters='{"value": {"bad":"unfinished}'
                )
            ]

        tools = self._malformed_call_tools()
        output = GlmOutputParser(
            reasoning_parser=None,
            tool_parser=types.SimpleNamespace(parse_stream_chunk=parse_chunk),
            tools=tools,
            stream=True,
        )
        text = (
            self._MALFORMED_CALL
            + "<tool_call>f<arg_key>x</arg_key><arg_value>Paris</arg_value></tool_call>"
        )
        assert self._assembled(output.parse(text, "stop")) == {
            0: {"name": "bad", "arguments": '{"value": {"bad":"unfinished}'}
        }

    def test_glm45_template_keeps_thinking_opt_out(self):
        template = (
            "[gMASK]<sop><tool_call><arg_key><arg_value>"
            "{% if enable_thinking %}<|assistant|><think>{% endif %}"
        )
        force = sglang_prepost_module.detect_force_reasoning_from_template(template)
        assert not resolve_request_force_reasoning(
            {"chat_template_kwargs": {"enable_thinking": False}},
            "glm45",
            force,
            template=template,
        )

    @pytest.mark.parametrize("batch_size", [1, 10000])
    def test_tool_fragments_arrive_before_finish(self, tokenizer, batch_size):
        tools = convert_tools(
            [
                {
                    "type": "function",
                    "function": {
                        "name": "f",
                        "parameters": {
                            "type": "object",
                            "properties": {"x": {"type": "string"}},
                        },
                    },
                }
            ]
        )
        parser = create_parsers(
            {"tools": [tool.model_dump() for tool in tools]},
            tool_call_parser_name="glm47",
            reasoning_parser_name=None,
        )[0]
        post = SglangStreamingPostProcessor(
            tokenizer=tokenizer,
            tool_call_parser=parser,
            reasoning_parser=None,
            sglang_tools=tools,
            tool_call_parser_name="glm47",
            native_glm_stream=True,
        )
        ids = tokenizer.encode(
            "<tool_call>f<arg_key>x</arg_key><arg_value>one</arg_value></tool_call>After.",
            add_special_tokens=False,
        )
        choices = [
            choice
            for i in range(0, len(ids), batch_size)
            for result in [post.process_output({"token_ids": ids[i : i + batch_size]})]
            for choice in (result if isinstance(result, list) else [result])
        ]
        tool_positions = [
            i for i, c in enumerate(choices) if c and c["delta"].get("tool_calls")
        ]
        assert tool_positions
        if batch_size == 1:
            text_positions = [
                i for i, c in enumerate(choices) if c and c["delta"].get("content")
            ]
            assert text_positions and tool_positions[0] < text_positions[0]
        terminal = post.process_output({"token_ids": [], "finish_reason": "stop"})
        if isinstance(terminal, list):
            terminal = terminal[-1]
        assert terminal["finish_reason"] == "tool_calls"

    def test_unoffered_tool_names_are_not_exposed(self):
        tools = convert_tools([{"type": "function", "function": {"name": "f"}}])
        output = GlmOutputParser(
            reasoning_parser=None,
            tool_parser=FunctionCallParser(tools, "glm47"),
            tools=tools,
            stream=True,
        )
        delta = output.parse("<tool_call>unoffered</tool_call>", "stop")
        assert not any(item.get("tool_calls") for item in delta)
        assert not output.has_calls
