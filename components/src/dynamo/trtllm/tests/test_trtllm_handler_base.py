# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import logging
import os
import re as re_mod
import threading
from copy import deepcopy
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
from unittest import mock
from unittest.mock import MagicMock

import pytest
import torch

from dynamo.llm.exceptions import HttpError, InvalidArgument

if not torch.cuda.is_available():
    pytest.skip(
        "Skipping to avoid errors during collection with '-m gpu_0'. "
        "CUDA/GPU not available, but tensorrt_llm import and the test require GPU.",
        allow_module_level=True,
    )
from tensorrt_llm.executor.request import DEFAULT_REQUEST_PRIORITY
from tensorrt_llm.executor.utils import EngineDeadError, RequestError
from tensorrt_llm.llmapi import DisaggregatedParams
from tensorrt_llm.llmapi.llm import SamplingParams
from tensorrt_llm.llmapi.llm_args import WaitingQueuePolicy

from dynamo.common.backend.logprobs import extract_from_completion_output
from dynamo.llm.exceptions import EngineShutdown
from dynamo.trtllm.constants import DisaggregationMode
from dynamo.trtllm.errors import guided_decoding_error_to_invalid_argument
from dynamo.trtllm.health_check import HEALTH_CHECK_CACHE_SALT, TrtllmHealthCheckPayload
from dynamo.trtllm.multimodal_processor import MultimodalRequestProcessor
from dynamo.trtllm.request_handlers.handler_base import (
    BYPASS_REMOTE_PREFILL_ANNOTATION,
    HandlerBase,
    _abort_unless_finished,
)
from dynamo.trtllm.utils.disagg_utils import TRTLLM_HAS_ORIG_ELAPSED_S

pytestmark = [
    pytest.mark.unit,
    pytest.mark.trtllm,
    pytest.mark.pre_merge,
    pytest.mark.gpu_1,
]

# Intentionally omit profiled_vram_gib so this import-heavy module runs in the
# sequential GPU stage instead of starting one TRT-LLM subprocess per test node.


@dataclass
class MockSamplingParams:
    """Mock sampling params object for testing."""

    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 50
    repetition_penalty: float = 1.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    seed: int | None = None
    n: int | None = None
    best_of: int = 1
    ignore_eos: bool = False
    guided_decoding: object | None = None
    prompt_logprobs: int | None = None
    max_tokens: int | None = None
    min_tokens: int | None = None
    stop_token_ids: list[int] | None = None

    def __post_init__(self):
        """Called after dataclass initialization (including via replace())."""
        if self.n is not None and self.best_of < self.n:
            raise ValueError(
                f"best_of ({self.best_of}) cannot be less than n ({self.n})"
            )


class TestOverrideSamplingParams:
    """Tests for _override_sampling_params method.

    The key bug fix being tested: using `if value is None` instead of `if not value`
    ensures that falsy values like 0, False, and "" are correctly applied.
    """

    def test_falsy_values_are_applied(self):
        """Test that falsy values (0, False) are correctly set.

        This is the main regression test for the bug fix. Previously, using
        `if not value` would skip setting values like 0 or False.
        """
        sampling_params = MockSamplingParams()
        request = {
            "sampling_options": {
                "temperature": 0,  # Falsy but valid - should be set
                "top_k": 0,  # Falsy but valid - should be set
                "ignore_eos": False,  # Falsy but valid - should be set
            }
        }

        result = HandlerBase._override_sampling_params(sampling_params, request)

        assert result.temperature == 0
        assert result.top_k == 0
        assert result.ignore_eos is False

    def test_none_values_are_skipped(self):
        """Test that None values do not override existing params."""
        sampling_params = MockSamplingParams()
        original_temperature = sampling_params.temperature
        original_top_p = sampling_params.top_p

        request = {
            "sampling_options": {
                "temperature": None,
                "top_p": None,
                "watermarking": None,
            }
        }

        result = HandlerBase._override_sampling_params(sampling_params, request)

        assert result.temperature == original_temperature
        assert result.top_p == original_top_p

    def test_disabled_top_k_sentinel_is_converted(self):
        sampling_params = MockSamplingParams()
        request = {"sampling_options": {"top_k": -1}}

        result = HandlerBase._override_sampling_params(sampling_params, request)

        assert result.top_k == 0

    def test_truthy_values_are_applied(self):
        """Test that normal truthy values are correctly set."""
        sampling_params = MockSamplingParams()
        request = {
            "sampling_options": {
                "temperature": 0.7,
                "top_p": 0.9,
                "top_k": 40,
                "seed": 42,
            }
        }

        result = HandlerBase._override_sampling_params(sampling_params, request)

        assert result.temperature == 0.7
        assert result.top_p == 0.9
        assert result.top_k == 40
        assert result.seed == 42

    def test_n_is_passed_through(self):
        """Test that n is passed through to sampling params."""
        sampling_params = MockSamplingParams()
        request = {"sampling_options": {"n": 2}}

        result = HandlerBase._override_sampling_params(sampling_params, request)

        assert result.n == 2
        assert result.best_of == 2

    def test_logit_bias_is_rejected(self):
        sampling_params = MockSamplingParams()
        request = {
            "sampling_options": {
                "logit_bias": {"18": -100},
                "temperature": 0.5,
            }
        }

        with pytest.raises(InvalidArgument, match="logit_bias"):
            HandlerBase._override_sampling_params(sampling_params, request)

    @pytest.mark.parametrize("enabled", [False, True])
    def test_unsupported_watermarking_is_rejected(self, enabled):
        request = {"sampling_options": {"watermarking": enabled}}
        with pytest.raises(InvalidArgument, match="watermarking"):
            HandlerBase._override_sampling_params(MockSamplingParams(), request)

    def test_unknown_attributes_raise_error(self):
        """Test that unknown attributes raise a TypeError.

        dataclasses.replace() does not accept unknown field names.
        """
        sampling_params = MockSamplingParams()
        request = {
            "sampling_options": {
                "nonexistent_param": 123,
            }
        }

        with pytest.raises(TypeError):
            HandlerBase._override_sampling_params(sampling_params, request)

    def test_mixed_values(self):
        """Test a mix of None, falsy, and truthy values."""
        sampling_params = MockSamplingParams()
        original_top_p = sampling_params.top_p

        request = {
            "sampling_options": {
                "temperature": 0,  # Falsy - should be set
                "top_p": None,  # None - should be skipped
                "top_k": 100,  # Truthy - should be set
                "seed": 0,  # Falsy - should be set
            }
        }

        result = HandlerBase._override_sampling_params(sampling_params, request)

        assert result.temperature == 0
        assert result.top_p == original_top_p  # Unchanged
        assert result.top_k == 100
        assert result.seed == 0

    def test_unsupported_fields_raise(self):
        sampling_params = MockSamplingParams()
        request = {"sampling_options": {"non_existent_param": 123}}

        with pytest.raises(TypeError, match="unexpected keyword argument"):
            _ = HandlerBase._override_sampling_params(sampling_params, request)

    def test_post_init_called_when_overriding(self):
        # This allows us to check that potential validation logic in `__post_init__` is run when
        # overriding the sampling params with what comes from the requests.
        sampling_params = MockSamplingParams()
        request = {"sampling_options": {"temperature": 0.5}}

        with mock.patch.object(MockSamplingParams, "__post_init__") as mock_post_init:
            HandlerBase._override_sampling_params(sampling_params, request)

        mock_post_init.assert_called_once()


class TestNormalizeRequestFormat:
    def test_moves_openai_stop_fields_without_overwriting_internal_values(self):
        request = {
            "max_tokens": 64,
            "min_tokens": 32,
            "ignore_eos": True,
            "temperature": 0.5,
            "stop_conditions": {"min_tokens": 16},
            "sampling_options": {"temperature": 0.25},
        }

        HandlerBase._normalize_request_format(request)

        assert request["stop_conditions"] == {
            "max_tokens": 64,
            "min_tokens": 16,
            "ignore_eos": True,
        }
        assert "max_tokens" not in request
        assert "min_tokens" not in request
        assert "ignore_eos" not in request
        assert request["sampling_options"] == {"temperature": 0.25}
        assert "temperature" not in request


class TestGuidedDecodingFromToolChoice:
    """Tests that guided_decoding dicts from Rust are converted to GuidedDecodingParams.

    The Rust frontend serializes guided_decoding as a plain dict over TCP.
    _override_sampling_params must convert it to a GuidedDecodingParams
    object before passing to TRT-LLM, which expects attribute access
    (e.g. .json_object, .json) on the guided_decoding field.
    """

    # Matches what the Rust frontend serializes when
    # tool_choice="required" with a single tool definition.
    GUIDED_DECODING_DICT = {
        "json": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "anyOf": [
                    {
                        "properties": {
                            "name": {"type": "string", "enum": ["get_weather"]},
                            "parameters": {
                                "type": "object",
                                "properties": {"location": {"type": "string"}},
                                "required": ["location"],
                            },
                        },
                        "required": ["name", "parameters"],
                    }
                ],
            },
        }
    }

    def test_guided_decoding_dict_is_converted(self):
        """guided_decoding dict from Rust must be converted to GuidedDecodingParams.

        The Rust frontend serializes GuidedDecodingOptions as a JSON dict.
        _override_sampling_params must convert it to TRT-LLM's
        GuidedDecodingParams so that downstream attribute access like
        .json_object works without AttributeError.
        """
        sampling_params = MockSamplingParams()
        request = {
            "sampling_options": {
                "temperature": 0.7,
                "guided_decoding": self.GUIDED_DECODING_DICT,
            }
        }

        result = HandlerBase._override_sampling_params(sampling_params, request)

        assert not isinstance(
            result.guided_decoding, dict
        ), "guided_decoding should be converted from dict to GuidedDecodingParams"
        # Downstream code (TRT-LLM sampling_params.py) accesses these attributes:
        assert result.guided_decoding.json_object is False
        assert result.guided_decoding.json == self.GUIDED_DECODING_DICT["json"]

    def test_choice_converted_to_regex(self):
        """guided_decoding with 'choice' must be converted to a regex pattern.

        TRT-LLM's GuidedDecodingParams doesn't have a 'choice' field.
        The handler should convert choice=["yes", "no", "maybe"] to
        regex="(yes|no|maybe)" so that GuidedDecodingParams can enforce it.
        """
        sampling_params = MockSamplingParams()
        request = {
            "sampling_options": {
                "guided_decoding": {
                    "choice": ["yes", "no", "maybe"],
                },
            }
        }

        result = HandlerBase._override_sampling_params(sampling_params, request)

        assert not isinstance(result.guided_decoding, dict)
        assert result.guided_decoding.regex == "(yes|no|maybe)"
        assert result.guided_decoding.json is None

    def test_choice_with_special_chars_escaped(self):
        """Choice values with regex special characters must be escaped."""
        sampling_params = MockSamplingParams()
        request = {
            "sampling_options": {
                "guided_decoding": {
                    "choice": ["yes (confirmed)", "no [rejected]"],
                },
            }
        }

        result = HandlerBase._override_sampling_params(sampling_params, request)

        assert not isinstance(result.guided_decoding, dict)
        expected = (
            "("
            + "|".join(re_mod.escape(c) for c in ["yes (confirmed)", "no [rejected]"])
            + ")"
        )
        assert result.guided_decoding.regex == expected

    def test_choice_not_used_when_regex_present(self):
        """If both choice and regex are specified, regex takes priority."""
        sampling_params = MockSamplingParams()
        request = {
            "sampling_options": {
                "guided_decoding": {
                    "choice": ["yes", "no"],
                    "regex": "[0-9]+",
                },
            }
        }

        result = HandlerBase._override_sampling_params(sampling_params, request)

        assert result.guided_decoding.regex == "[0-9]+"

    def test_empty_choice_ignored(self):
        """Empty choice list should not produce a regex."""
        sampling_params = MockSamplingParams()
        request: dict[str, Any] = {
            "sampling_options": {
                "guided_decoding": {
                    "choice": [],
                },
            }
        }

        result = HandlerBase._override_sampling_params(sampling_params, request)

        assert result.guided_decoding.regex is None

    def test_choice_with_none_items_filtered(self):
        """Choice list with None items should filter them out."""
        sampling_params = MockSamplingParams()
        request = {
            "sampling_options": {
                "guided_decoding": {
                    "choice": [None, "yes", None, "no"],
                },
            }
        }

        result = HandlerBase._override_sampling_params(sampling_params, request)

        assert not isinstance(result.guided_decoding, dict)
        assert result.guided_decoding.regex == "(yes|no)"

    def test_choice_all_none_items_no_regex(self):
        """Choice list with all None items should not produce a regex."""
        sampling_params = MockSamplingParams()
        request = {
            "sampling_options": {
                "guided_decoding": {
                    "choice": [None, None],
                },
            }
        }

        result = HandlerBase._override_sampling_params(sampling_params, request)

        assert result.guided_decoding.regex is None


class _ConcreteHandler(HandlerBase):
    """Concrete subclass of HandlerBase for testing (satisfies abstract method)."""

    async def generate(self, *args, **kwargs):
        raise NotImplementedError


class TestDeferredAbortGuard:
    """Tests for _DeferredAbort in disaggregated decode cancellation.

    In disaggregated serving, decode abort must be deferred until the first
    generation result is received (indicating KV cache transfer is complete).
    _DeferredAbort wraps GenerationResult.abort() to spawn a background task
    that waits for the first token before calling real abort.
    """

    def _make_handler(self) -> HandlerBase:
        config = MagicMock()
        config.max_output_tokens = None
        config.shutdown_event = None
        config.conversation_affinity = False
        return _ConcreteHandler(config)

    @pytest.mark.asyncio
    async def test_deferred_abort_before_first_token(self):
        """abort() before first token should NOT call real abort immediately."""
        from dynamo.trtllm.request_handlers.handler_base import _DeferredAbort

        generation_result = MagicMock()
        generation_result.finished = False
        # Make generation_result iterable (background task will try to read it)
        generation_result.__aiter__ = MagicMock(return_value=generation_result)
        never_resolve = asyncio.get_event_loop().create_future()
        generation_result.__anext__ = MagicMock(return_value=never_resolve)

        guard = _DeferredAbort(generation_result)
        guard.abort()

        # Real abort should NOT have been called — deferred to background task
        generation_result.abort.assert_not_called()

    @pytest.mark.asyncio
    async def test_deferred_abort_after_first_token(self):
        """abort() after signal_first_token should call real abort immediately."""
        from dynamo.trtllm.request_handlers.handler_base import _DeferredAbort

        generation_result = MagicMock()
        generation_result.finished = False
        guard = _DeferredAbort(generation_result)

        guard.signal_first_token()
        guard.abort()

        generation_result.abort.assert_called_once()

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_deferred_task_completes(self):
        """Background task should call abort after first result from generation_result."""
        from dynamo.trtllm.request_handlers.handler_base import _DeferredAbort

        generation_result = MagicMock()
        generation_result.finished = False
        result_queue = asyncio.Queue()

        async def mock_anext(self_mock):
            val = await result_queue.get()
            if val is StopAsyncIteration:
                raise StopAsyncIteration
            return val

        generation_result.__aiter__ = MagicMock(return_value=generation_result)
        generation_result.__anext__ = lambda self: mock_anext(self)

        guard = _DeferredAbort(generation_result)
        guard.abort()  # Spawns background task

        generation_result.abort.assert_not_called()

        # Simulate first result arriving (KV transfer complete)
        await result_queue.put("first_token")
        await asyncio.sleep(0.05)  # Let background task run

        generation_result.abort.assert_called_once()

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_deferred_task_skips_abort_when_first_result_finishes(
        self, monkeypatch
    ):
        from dynamo.trtllm.request_handlers.handler_base import _DeferredAbort

        generation_result = MagicMock()
        generation_result.finished = False
        result_queue = asyncio.Queue()

        async def mock_anext(self_mock):
            val = await result_queue.get()
            generation_result.finished = True
            return val

        generation_result.__aiter__ = MagicMock(return_value=generation_result)
        generation_result.__anext__ = lambda self: mock_anext(self)

        original_create_task = asyncio.create_task
        deferred_tasks = []

        def track_deferred_task(coro):
            task = original_create_task(coro)
            deferred_tasks.append(task)
            return task

        monkeypatch.setattr(asyncio, "create_task", track_deferred_task)

        guard = _DeferredAbort(generation_result)
        guard.abort()

        await result_queue.put("only_token")
        await deferred_tasks[0]

        generation_result.abort.assert_not_called()

    @pytest.mark.asyncio
    async def test_no_guard_in_non_disagg_mode(self):
        """Without _DeferredAbort wrapper, abort fires immediately on cancel."""
        handler = self._make_handler()
        generation_result = MagicMock()
        generation_result.finished = False
        context = MagicMock()
        killed_future = asyncio.get_event_loop().create_future()
        killed_future.set_result(None)
        context.async_killed_or_stopped.return_value = killed_future
        context.id.return_value = "test-no-guard"

        # Pass real generation_result (no wrapper) — non-disagg path
        await handler._handle_cancellation(generation_result, context)
        generation_result.abort.assert_called_once()

    @pytest.mark.asyncio
    async def test_finished_request_is_not_aborted(self):
        handler = self._make_handler()
        generation_result = MagicMock()
        generation_result.finished = True
        context = MagicMock()
        killed_future = asyncio.get_event_loop().create_future()
        killed_future.set_result(None)
        context.async_killed_or_stopped.return_value = killed_future
        context.id.return_value = "test-finished"

        await handler._handle_cancellation(generation_result, context)
        generation_result.abort.assert_not_called()

    @pytest.mark.asyncio
    async def test_cancellation_monitor_cleans_up_waiters_on_normal_completion(
        self, monkeypatch
    ):
        handler = self._make_handler()
        handler.shutdown_event = asyncio.Event()
        generation_result = MagicMock()
        generation_result.finished = False
        context = MagicMock()
        killed_future = asyncio.get_event_loop().create_future()
        context.async_killed_or_stopped.return_value = killed_future
        context.id.return_value = "test-waiter-cleanup"

        original_create_task = asyncio.create_task
        shutdown_tasks = []

        def track_shutdown_task(coro):
            task = original_create_task(coro)
            shutdown_tasks.append(task)
            return task

        monkeypatch.setattr(asyncio, "create_task", track_shutdown_task)
        monitor_task = original_create_task(
            handler._handle_cancellation(generation_result, context)
        )
        await asyncio.sleep(0)
        monitor_task.cancel()
        await monitor_task

        assert killed_future.cancelled()
        assert shutdown_tasks[0].cancelled()

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_shutdown_calls_abort_directly(self):
        """Shutdown calls abort on whatever is passed (wrapper or real), immediately."""
        handler = self._make_handler()
        handler.shutdown_event = asyncio.Event()

        # Pass a _DeferredAbort wrapper — shutdown should still call .abort()
        from dynamo.trtllm.request_handlers.handler_base import _DeferredAbort

        generation_result = MagicMock()
        generation_result.finished = False
        guard = _DeferredAbort(generation_result)

        context = MagicMock()
        killed_future = asyncio.get_event_loop().create_future()
        context.async_killed_or_stopped.return_value = killed_future
        context.id.return_value = "test-shutdown"

        task = asyncio.create_task(handler._handle_cancellation(guard, context))
        await asyncio.sleep(0.05)

        # Trigger shutdown
        handler.shutdown_event.set()

        with pytest.raises(EngineShutdown):
            await task
        # Shutdown calls guard.abort() → since no first token, spawns background task
        # The important thing is EngineShutdown is raised and abort path is entered


class TestMultimodalGuard:
    """Tests for multimodal guard when --modality multimodal is not configured."""

    IMAGE_MESSAGE = {
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": "http://example.com/a.jpg"}},
            {"type": "text", "text": "describe image"},
        ],
    }

    def _make_handler(self, multimodal_processor=None) -> HandlerBase:
        config = MagicMock()
        config.max_output_tokens = None
        config.multimodal_processor = multimodal_processor
        config.shutdown_event = None
        config.conversation_affinity = False
        return _ConcreteHandler(config)

    async def _prepare(self, handler, request, epd_metadata=None):
        return await handler._prepare_input_for_generation(
            request=request,
            embeddings=None,
            ep_disaggregated_params=None,
            epd_metadata=epd_metadata or {},
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "request_factory",
        [
            lambda msg: {"token_ids": [1, 2, 3], "extra_args": {"messages": [msg]}},
            lambda msg: {"token_ids": [1, 2, 3], "messages": [msg]},
        ],
        ids=["extra_args_messages", "top_level_messages"],
    )
    async def test_raises_for_image_url(self, request_factory):
        handler = self._make_handler(multimodal_processor=None)
        request = request_factory(self.IMAGE_MESSAGE)

        # InvalidArgument, not RuntimeError: the type is what makes the
        # frontend answer 4xx instead of 500.
        with pytest.raises(InvalidArgument, match="--modality multimodal"):
            await self._prepare(handler, request)

    @pytest.mark.asyncio
    async def test_text_only_request_falls_back_to_token_ids(self):
        handler = self._make_handler(multimodal_processor=None)
        result = await self._prepare(handler, {"token_ids": [10, 20, 30]})
        assert result == [10, 20, 30]

    @pytest.mark.asyncio
    @pytest.mark.multimodal
    async def test_rejected_cache_uuid_does_not_mutate_request(self):
        handler = _ConcreteHandler.__new__(_ConcreteHandler)
        request = {
            "token_ids": [1, 2, 3],
            "multi_modal_uuids": {"image_url": ["cached-image"]},
            "max_tokens": 8,
            "prefill_result": {
                "disaggregated_params": {
                    "worker_id": 7,
                    "_epd_metadata": {"_prefill_prompt": "describe image"},
                }
            },
        }
        original_request = deepcopy(request)

        with pytest.raises(ValueError, match="supported only by the vLLM backend"):
            async for _ in handler._generate_locally_impl(request, MagicMock()):
                pass

        assert request == original_request

    @pytest.mark.asyncio
    async def test_decode_with_prefill_metadata_bypasses_guard(self):
        handler = self._make_handler(multimodal_processor=None)
        handler.disaggregation_mode = DisaggregationMode.DECODE

        request = {"token_ids": [1, 2, 3], "messages": [self.IMAGE_MESSAGE]}
        epd_metadata = {
            "_prefill_prompt": "describe image",
            "_prefill_prompt_token_ids": [1, 2, 3],
        }

        result = await self._prepare(handler, request, epd_metadata)
        assert result["prompt"] == "describe image"
        assert result["prompt_token_ids"] == [1, 2, 3]
        assert result["multi_modal_data"] is None


class TestPrefillPromptMetadata:
    """Tests for prompt metadata in the legacy prefill handoff."""

    def _make_handler(self) -> HandlerBase:
        config = MagicMock()
        config.max_output_tokens = None
        config.multimodal_processor = MagicMock()
        config.shutdown_event = None
        config.conversation_affinity = False
        return _ConcreteHandler(config)

    def _pack_metadata(self, request, processed_input, prompt, prompt_token_ids):
        params = DisaggregatedParams(request_type="context_only")
        output = MagicMock(disaggregated_params=params)
        result = MagicMock(prompt=prompt, prompt_token_ids=prompt_token_ids)

        return self._make_handler()._encode_and_pack_disaggregated_params(
            output,
            params,
            request,
            result,
            processed_input,
        )

    def test_text_only_prefill_omits_prompt_metadata(self):
        result = self._pack_metadata(
            request={"token_ids": [1, 2, 3]},
            processed_input=[1, 2, 3],
            prompt="text prompt",
            prompt_token_ids=[1, 2, 3],
        )

        assert "_epd_metadata" not in result

    def test_multimodal_prefill_preserves_prompt_metadata(self):
        result = self._pack_metadata(
            request={
                "token_ids": [1, 2, 3],
                "multi_modal_data": {
                    "image_url": [{"Url": "http://example.com/image.jpg"}]
                },
            },
            processed_input={"prompt": "describe image"},
            prompt="raw prompt",
            prompt_token_ids=[1, 2, 3],
        )

        assert result["_epd_metadata"] == {
            "_prefill_prompt": "describe image",
            "_prefill_prompt_token_ids": [1, 2, 3],
        }

    def test_epd_prefill_preserves_encoder_metadata(self):
        result = self._pack_metadata(
            request={
                "token_ids": [1, 2, 3],
                "_epd_processed_prompt": "encoder prompt",
                "_epd_prompt_token_ids": [1, 2, 3],
            },
            processed_input={"prompt": "encoder prompt"},
            prompt="engine prompt",
            prompt_token_ids=[4, 5, 6],
        )

        assert result["_epd_metadata"] == {
            "_prefill_prompt": "encoder prompt",
            "_prefill_prompt_token_ids": [4, 5, 6],
            "_epd_processed_prompt": "engine prompt",
            "_epd_prompt_token_ids": [4, 5, 6],
        }


class TestDisaggRequestId:
    """Tests for _setup_disaggregated_params_for_mode: disagg_request_id population
    and the decode handoff."""

    def _make_prefill_handler(self, machine_id: int = 42) -> HandlerBase:
        config = MagicMock()
        config.max_output_tokens = None
        config.shutdown_event = None
        config.disagg_machine_id = machine_id
        config.conversation_affinity = False
        handler = _ConcreteHandler(config)
        handler.disaggregation_mode = DisaggregationMode.PREFILL
        return handler

    def _make_decode_handler(self) -> HandlerBase:
        config = MagicMock()
        config.max_output_tokens = None
        config.shutdown_event = None
        handler = _ConcreteHandler(config)
        handler.disaggregation_mode = DisaggregationMode.DECODE
        return handler

    def test_disagg_request_id_populated_in_prefill_mode(self):
        """When mode is PREFILL and no ep_disaggregated_params, disagg_request_id is set."""
        handler = self._make_prefill_handler()
        disagg_params, _, _ = handler._setup_disaggregated_params_for_mode(
            request={}, ep_disaggregated_params=None
        )
        assert disagg_params is not None
        assert disagg_params.disagg_request_id is not None
        assert isinstance(disagg_params.disagg_request_id, int)

    def test_disagg_request_id_unique_across_calls(self):
        """Multiple calls should produce different IDs."""
        handler = self._make_prefill_handler()
        ids = set()
        for _ in range(10):
            params, _, _ = handler._setup_disaggregated_params_for_mode(
                request={}, ep_disaggregated_params=None
            )
            ids.add(params.disagg_request_id)
        assert len(ids) == 10, f"Expected 10 unique IDs, got {len(ids)}"

    def test_disagg_request_id_set_on_ep_params_with_none(self):
        """When ep_disaggregated_params has disagg_request_id=None, it gets populated."""
        handler = self._make_prefill_handler()
        ep_params = MagicMock()
        ep_params.disagg_request_id = None
        # Make bool(ep_params) truthy so the if-branch is taken
        ep_params.__bool__ = lambda self: True

        params, _, _ = handler._setup_disaggregated_params_for_mode(
            request={}, ep_disaggregated_params=ep_params
        )
        assert params.disagg_request_id is not None
        assert isinstance(params.disagg_request_id, int)

    def test_disagg_request_id_not_overwritten_when_set(self):
        """When ep_disaggregated_params already has a disagg_request_id, keep it."""
        handler = self._make_prefill_handler()
        existing_id = 12345678
        ep_params = MagicMock()
        ep_params.disagg_request_id = existing_id
        ep_params.__bool__ = lambda self: True

        params, _, _ = handler._setup_disaggregated_params_for_mode(
            request={}, ep_disaggregated_params=ep_params
        )
        assert params.disagg_request_id == existing_id

    def test_machine_id_from_config(self):
        """disagg_machine_id is taken from the handler config."""
        handler = self._make_prefill_handler(machine_id=123)
        assert handler.disagg_machine_id == 123

    def test_different_machine_ids_produce_different_id_ranges(self):
        """Handlers with different machine_ids produce non-overlapping snowflake IDs."""
        handler_a = self._make_prefill_handler(machine_id=1)
        handler_b = self._make_prefill_handler(machine_id=2)
        params_a, _, _ = handler_a._setup_disaggregated_params_for_mode(
            request={}, ep_disaggregated_params=None
        )
        params_b, _, _ = handler_b._setup_disaggregated_params_for_mode(
            request={}, ep_disaggregated_params=None
        )
        assert params_a.disagg_request_id != params_b.disagg_request_id

    def test_decode_conditional_bypass_uses_request_disagg_params(self):
        """Conditional-disagg bypass runs full context+generation on decode."""
        handler = self._make_decode_handler()
        params, _, _ = handler._setup_disaggregated_params_for_mode(
            request={
                "annotations": [BYPASS_REMOTE_PREFILL_ANNOTATION],
                "disaggregated_params": {"request_type": "context_and_generation"},
            },
            ep_disaggregated_params=None,
        )
        assert params.request_type == "context_and_generation"

    @pytest.mark.parametrize(
        ("request_extra", "has_field", "expected"),
        [
            ({"elapsed_since_arrival_ms": 1500.0}, True, 1.5),
            ({}, True, None),
            ({"elapsed_since_arrival_ms": 1500.0}, False, None),
        ],
        ids=["stamped", "unstamped", "older-trtllm"],
    )
    def test_decode_passes_frontend_elapsed_as_orig_elapsed_s(
        self, monkeypatch, request_extra, has_field, expected
    ):
        """A decode leg orders by its arrival at the frontend, when the router stamped it.

        A TRT-LLM build without the field keeps its params untouched: they are slotted.
        """
        monkeypatch.setattr(
            "dynamo.trtllm.request_handlers.handler_base.TRTLLM_HAS_ORIG_ELAPSED_S",
            has_field,
        )
        handler = self._make_decode_handler()
        handler._decode_disaggregated_params_from_prefill = MagicMock(
            return_value=(SimpleNamespace(request_type="generation_only"), {})
        )

        params, _, _ = handler._setup_disaggregated_params_for_mode(
            request={"prefill_result": {"disaggregated_params": {}}, **request_extra},
            ep_disaggregated_params=None,
        )

        assert getattr(params, "orig_elapsed_s", None) == expected

    def test_decode_handoff_matches_installed_disaggregated_params(self):
        """The real params take orig_elapsed_s only on a TRT-LLM build that defines it.

        Before TRT-LLM 1.4.0rc3 the slotted dataclass has no such attribute, and
        setting one would raise.
        """
        handler = self._make_decode_handler()
        params, _, _ = handler._setup_disaggregated_params_for_mode(
            request={
                "elapsed_since_arrival_ms": 1500.0,
                "prefill_result": {
                    "disaggregated_params": {
                        "request_type": "context_only",
                        "ctx_request_id": 1,
                        "first_gen_tokens": [7],
                    }
                },
            },
            ep_disaggregated_params=None,
        )

        assert params.request_type == "generation_only"
        expected = 1.5 if TRTLLM_HAS_ORIG_ELAPSED_S else None
        assert getattr(params, "orig_elapsed_s", None) == expected


class TestGenerateLocally:
    """Verify generate_locally forwards request options to generate_async.

    Health check requests (built by TrtllmHealthCheckPayload) must reach
    the TRT-LLM engine at priority=1.0.  Regular inference requests
    (built by the Rust frontend as PreprocessedRequest, which carries a
    priority only under routing) reach it at routing.priority mapped onto
    TRT-LLM's scale when the engine's waiting queue orders by priority, and
    at DEFAULT_REQUEST_PRIORITY (0.5) otherwise.
    """

    @pytest.mark.asyncio
    @pytest.mark.parametrize("requested", [None, 512, 131072, 131073, 1000000])
    async def test_output_ceiling_reaches_engine(self, requested):
        handler = self._make_handler()
        handler.max_output_tokens = 131072
        handler.default_sampling_params = SamplingParams(max_tokens=131072)
        result = self._make_mock_generation_result()
        handler.engine.llm.generate_async = MagicMock(return_value=result)
        request = {
            "token_ids": [1, 2, 3],
            "stop_conditions": {"max_tokens": requested, "ignore_eos": True},
            "sampling_options": {},
        }
        chunks = [
            chunk
            async for chunk in handler.generate_locally(request, self._make_context())
        ]
        assert chunks
        params = handler.engine.llm.generate_async.call_args.kwargs["sampling_params"]
        assert params.max_tokens == (
            131072 if requested is None else min(requested, 131072)
        )
        assert params.ignore_eos is True

    @pytest.mark.asyncio
    async def test_output_ceiling_rejects_floor_before_engine_submission(self):
        handler = self._make_handler()
        handler.max_output_tokens = 131072
        handler.default_sampling_params = SamplingParams(max_tokens=131072)
        request = {
            "token_ids": [1, 2, 3],
            "stop_conditions": {"max_tokens": 1000000, "min_tokens": 131073},
            "sampling_options": {},
        }
        with pytest.raises(InvalidArgument):
            async for _ in handler.generate_locally(request, self._make_context()):
                pass
        handler.engine.llm.generate_async.assert_not_called()

    def _make_handler(self) -> HandlerBase:
        config = MagicMock()
        config.max_output_tokens = None
        config.shutdown_event = None
        config.disaggregation_mode = DisaggregationMode.AGGREGATED
        config.conversation_affinity = False
        handler = _ConcreteHandler(config)
        handler.publisher = None
        handler.multimodal_processor = None
        handler.additional_metrics = None
        handler.max_seq_len = None
        handler.default_sampling_params = MockSamplingParams()
        handler.engine.get_health_check_fatal_error.return_value = None
        return handler

    def _make_mock_generation_result(self, prompt_logprobs=None):
        """Mock GenerationResult that yields a single finished token."""
        if prompt_logprobs is None:
            prompt_logprobs = []
        return self._make_mock_generation_result_sequence([prompt_logprobs])

    def _make_mock_generation_result_sequence(
        self,
        prompt_logprobs_per_chunk,
        cached_tokens=mock.sentinel.unset,
        prompt_token_ids=(1, 2, 3),
    ):
        """Mock GenerationResult with cumulative output across streaming chunks."""
        results = []
        last_index = len(prompt_logprobs_per_chunk) - 1
        for index, prompt_logprobs in enumerate(prompt_logprobs_per_chunk):
            output = MagicMock()
            output.token_ids = list(range(42, 43 + index))
            output.finish_reason = "stop" if index == last_index else None
            output.stop_reason = None
            output.request_perf_metrics = None
            output.prompt_logprobs = prompt_logprobs

            res = MagicMock()
            res.outputs = [output]
            res.prompt_token_ids = (
                None if prompt_token_ids is None else list(prompt_token_ids)
            )
            res.finished = index == last_index
            if cached_tokens is not mock.sentinel.unset:
                res.cached_tokens = cached_tokens
            results.append(res)

        generation_result = MagicMock()
        generation_result.abort = MagicMock()

        async def mock_aiter(self_mock):
            for res in results:
                yield res

        generation_result.__aiter__ = mock_aiter
        return generation_result

    def _make_context(self):
        """Mock Context whose cancellation never fires."""
        context = MagicMock()
        never_resolve = asyncio.get_event_loop().create_future()
        context.async_killed_or_stopped.return_value = never_resolve
        context.id.return_value = "test-priority"
        return context

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("mode", "request_type", "multimodal", "cached_tokens", "expected"),
        [
            (
                DisaggregationMode.AGGREGATED,
                None,
                False,
                2,
                {"prompt_tokens": 3, "reused_tokens": 2},
            ),
            (
                DisaggregationMode.PREFILL,
                "context_only",
                False,
                1,
                {"prompt_tokens": 3, "reused_tokens": 1},
            ),
            (DisaggregationMode.DECODE, "generation_only", False, 3, None),
            (DisaggregationMode.AGGREGATED, None, True, 2, None),
            (DisaggregationMode.AGGREGATED, None, False, None, None),
        ],
        ids=[
            "aggregated",
            "prefill",
            "generation-only",
            "multimodal",
            "missing-counter",
        ],
    )
    async def test_final_chunk_reports_context_attempt_cache_reuse(
        self, mode, request_type, multimodal, cached_tokens, expected
    ):
        handler = self._make_handler()
        handler.disaggregation_mode = mode
        if multimodal:
            # The multimodal processor hands the engine a prompt dict whose
            # cached count covers expanded image tokens.
            handler._prepare_input_for_generation = mock.AsyncMock(
                return_value={"prompt_token_ids": [1, 2, 3], "multi_modal_data": {}}
            )
        params = (
            None
            if request_type is None
            else SimpleNamespace(request_type=request_type, disagg_request_id=None)
        )
        handler._setup_disaggregated_params_for_mode = MagicMock(
            return_value=(params, None, {})
        )
        handler._encode_and_pack_disaggregated_params = MagicMock(return_value=None)
        handler.engine.llm.generate_async = MagicMock(
            return_value=self._make_mock_generation_result_sequence(
                [[]], cached_tokens=cached_tokens
            )
        )
        request = {
            "token_ids": [1, 2, 3],
            "stop_conditions": {"max_tokens": 10},
            "sampling_options": {},
        }

        chunks = [
            c async for c in handler.generate_locally(request, self._make_context())
        ]

        assert chunks[-1].get("engine_data", {}).get("kv_cache_hit") == expected

    @pytest.mark.multimodal
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "mode",
        [
            DisaggregationMode.AGGREGATED,
            DisaggregationMode.PREFILL,
            DisaggregationMode.DECODE,
        ],
    )
    async def test_usage_counts_expanded_multimodal_prompt(self, mode):
        handler = self._make_handler()
        handler.disaggregation_mode = mode
        expanded_ids = list(range(104))
        handler._prepare_input_for_generation = mock.AsyncMock(
            return_value={"prompt_token_ids": expanded_ids, "multi_modal_data": None}
        )
        params = SimpleNamespace(
            request_type="generation_only"
            if mode == DisaggregationMode.DECODE
            else "context_only",
            disagg_request_id=None,
        )
        handler._setup_disaggregated_params_for_mode = MagicMock(
            return_value=(params, None, {})
        )
        handler._encode_and_pack_disaggregated_params = MagicMock(return_value=None)
        handler.engine.llm.generate_async = MagicMock(
            return_value=self._make_mock_generation_result_sequence(
                [[]], cached_tokens=96, prompt_token_ids=expanded_ids
            )
        )
        request = {
            "token_ids": [1, 91, 2],
            "stop_conditions": {"max_tokens": 10},
            "sampling_options": {},
        }
        chunks = [
            chunk
            async for chunk in handler.generate_locally(request, self._make_context())
        ]
        usage = chunks[-1]["completion_usage"]
        assert usage["prompt_tokens"] == 104
        assert usage["prompt_tokens_details"]["cached_tokens"] == 96
        assert usage["total_tokens"] == 105

    @pytest.mark.core
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("request_ids", "engine_prompt_ids"),
        [
            ([42], [2, 0]),
            ([11, 12, 13, 14, 15], [2, 0]),
            ([11, 12, 13, 14, 15], [11, 12, 13, 14, 15]),
            ([11, 12, 13, 14, 15], None),
        ],
        ids=["encoder-decoder-short", "encoder-decoder", "text", "no-engine-prompt"],
    )
    async def test_usage_keeps_request_length_for_text_prompt(
        self, request_ids, engine_prompt_ids
    ):
        # An encoder-decoder engine prompt is only the decoder start tokens.
        handler = self._make_handler()
        cached_tokens = len(request_ids) - 1
        handler.engine.llm.generate_async = MagicMock(
            return_value=self._make_mock_generation_result_sequence(
                [[]], cached_tokens=cached_tokens, prompt_token_ids=engine_prompt_ids
            )
        )
        request = {
            "token_ids": list(request_ids),
            "stop_conditions": {"max_tokens": 10},
            "sampling_options": {},
        }
        chunks = [
            chunk
            async for chunk in handler.generate_locally(request, self._make_context())
        ]
        usage = chunks[-1]["completion_usage"]
        assert usage["prompt_tokens"] == len(request_ids)
        assert usage["prompt_tokens_details"]["cached_tokens"] == cached_tokens
        assert usage["total_tokens"] == len(request_ids) + 1

    @pytest.mark.asyncio
    async def test_first_chunk_carries_completion_usage_cached_tokens(self):
        """Frontend may stop_generating before the finishing chunk (#15386)."""
        handler = self._make_handler()
        handler.engine.llm.generate_async = MagicMock(
            return_value=self._make_mock_generation_result_sequence(
                [[], []], cached_tokens=2
            )
        )
        request = {
            "token_ids": [1, 2, 3],
            "stop_conditions": {"max_tokens": 10},
            "sampling_options": {},
        }

        gen = handler.generate_locally(request, self._make_context())
        first = await gen.__anext__()
        await gen.aclose()

        assert first.get("finish_reason") is None
        usage = first.get("completion_usage")
        assert usage is not None
        assert usage["prompt_tokens"] == 3
        assert usage["prompt_tokens_details"]["cached_tokens"] == 2

    def _open_generation_result(self, responses):
        generation_result = MagicMock()
        generation_result.abort = MagicMock()

        async def mock_aiter(self_mock):
            for res in responses:
                yield res

        generation_result.__aiter__ = mock_aiter
        return generation_result

    def _engine_output(
        self, token_ids, index=0, finish_reason=None, kv_cache_metrics=None
    ):
        output = MagicMock()
        output.token_ids = list(token_ids)
        output.index = index
        output.finish_reason = finish_reason
        output.stop_reason = None
        output.prompt_logprobs = []
        if kv_cache_metrics is None:
            output.request_perf_metrics = None
        else:
            output.request_perf_metrics = SimpleNamespace(
                kv_cache_metrics=SimpleNamespace(**kv_cache_metrics)
            )
        return output

    def _engine_response(self, outputs, cached_tokens, finished=False):
        res = MagicMock()
        res.outputs = outputs
        res.finished = finished
        res.cached_tokens = cached_tokens
        return res

    @pytest.mark.asyncio
    async def test_generation_only_early_cached_tokens_use_kv_reuse_metrics(self):
        handler = self._make_handler()
        handler.disaggregation_mode = DisaggregationMode.DECODE
        handler._setup_disaggregated_params_for_mode = MagicMock(
            return_value=(
                SimpleNamespace(request_type="generation_only", disagg_request_id=None),
                None,
                {},
            )
        )
        handler._encode_and_pack_disaggregated_params = MagicMock(return_value=None)
        # 1 reused / 1 missed over 4 prompt tokens -> 2, not the transferred 4.
        metrics = {"num_reused_blocks": 1, "num_missed_blocks": 1}
        first = self._engine_response(
            [self._engine_output([42], kv_cache_metrics=metrics)],
            cached_tokens=4,
            finished=False,
        )
        finished = self._engine_response(
            [self._engine_output([42, 43], finish_reason="stop")],
            cached_tokens=4,
            finished=True,
        )
        handler.engine.llm.generate_async = MagicMock(
            return_value=self._open_generation_result([first, finished])
        )
        request = {
            "token_ids": [1, 2, 3, 4],
            "stop_conditions": {"max_tokens": 10},
            "sampling_options": {},
        }

        gen = handler.generate_locally(request, self._make_context())
        chunk = await gen.__anext__()
        await gen.aclose()

        usage = chunk.get("completion_usage")
        assert usage is not None
        assert usage["prompt_tokens_details"]["cached_tokens"] == 2
        assert "_engine_reported" not in usage["prompt_tokens_details"]

    @pytest.mark.asyncio
    async def test_early_completion_tokens_count_yielded_choices_only(self):
        """n>1 must not floor scheduler progress with choices not yet yielded."""
        handler = self._make_handler()
        first = self._engine_response(
            [
                self._engine_output([10, 11, 12], index=0),
                self._engine_output([20, 21], index=1),
            ],
            cached_tokens=1,
            finished=False,
        )
        finished = self._engine_response(
            [
                self._engine_output([10, 11, 12, 13], index=0, finish_reason="stop"),
                self._engine_output([20, 21, 22], index=1, finish_reason="stop"),
            ],
            cached_tokens=1,
            finished=True,
        )
        handler.engine.llm.generate_async = MagicMock(
            return_value=self._open_generation_result([first, finished])
        )
        request = {
            "token_ids": [1, 2, 3],
            "stop_conditions": {"max_tokens": 10},
            "sampling_options": {},
        }

        gen = handler.generate_locally(request, self._make_context())
        first_chunk = await gen.__anext__()
        second_chunk = await gen.__anext__()
        await gen.aclose()

        usage = first_chunk.get("completion_usage")
        assert usage is not None
        assert usage["completion_tokens"] == 3
        assert usage["total_tokens"] == 6
        assert second_chunk.get("completion_usage") is None

    @pytest.mark.asyncio
    async def test_generation_only_attaches_when_kv_metrics_arrive_later(self):
        handler = self._make_handler()
        handler.disaggregation_mode = DisaggregationMode.DECODE
        handler._setup_disaggregated_params_for_mode = MagicMock(
            return_value=(
                SimpleNamespace(request_type="generation_only", disagg_request_id=None),
                None,
                {},
            )
        )
        handler._encode_and_pack_disaggregated_params = MagicMock(return_value=None)
        metrics = {"num_reused_blocks": 1, "num_missed_blocks": 1}
        responses = [
            self._engine_response(
                [self._engine_output([42])], cached_tokens=4, finished=False
            ),
            self._engine_response(
                [self._engine_output([42, 43], kv_cache_metrics=metrics)],
                cached_tokens=4,
                finished=False,
            ),
            self._engine_response(
                [self._engine_output([42, 43, 44], finish_reason="stop")],
                cached_tokens=4,
                finished=True,
            ),
        ]
        handler.engine.llm.generate_async = MagicMock(
            return_value=self._open_generation_result(responses)
        )
        request = {
            "token_ids": [1, 2, 3, 4],
            "stop_conditions": {"max_tokens": 10},
            "sampling_options": {},
        }

        gen = handler.generate_locally(request, self._make_context())
        first = await gen.__anext__()
        second = await gen.__anext__()
        await gen.aclose()

        assert first.get("completion_usage") is None
        usage = second.get("completion_usage")
        assert usage is not None
        assert usage["prompt_tokens_details"]["cached_tokens"] == 2
        assert usage["completion_tokens"] == 2

    @pytest.mark.asyncio
    @pytest.mark.multimodal
    async def test_audio_inputs_reach_generate_async(self):
        handler = self._make_handler()
        audio = object()
        handler.multimodal_processor = MagicMock()
        handler.multimodal_processor.process_openai_request = mock.AsyncMock(
            return_value={
                "prompt": "<|audio|> Transcribe this",
                "multi_modal_data": {"audio": [(audio, 16000)]},
            }
        )
        handler.engine.llm.generate_async = MagicMock(
            return_value=self._make_mock_generation_result()
        )

        request = {
            "token_ids": [1],
            "multi_modal_data": {"audio_url": [{"Url": "data:audio/wav;base64,AA=="}]},
            "stop_conditions": {"max_tokens": 10},
            "sampling_options": {},
        }
        chunks = [
            chunk
            async for chunk in handler.generate_locally(request, self._make_context())
        ]

        assert chunks
        inputs = handler.engine.llm.generate_async.call_args.kwargs["inputs"]
        assert inputs["multi_modal_data"]["audio"] == [(audio, 16000)]
        assert inputs["prompt"] == "<|audio|> Transcribe this"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        (
            "mode",
            "max_tokens",
            "engine_steps",
            "expected_tokens",
            "expected_finish",
            "expected_stop_reason",
            "logprob_kind",
        ),
        [
            # TensorRT-LLM 1.4.0rc2 imports the prefill token without a length
            # check and then samples one more token.
            (
                DisaggregationMode.DECODE,
                1,
                [([11], None, None), ([11, 12], "length", None)],
                [11],
                "length",
                None,
                "flat",
            ),
            (
                DisaggregationMode.DECODE,
                1,
                [([11, 12], "stop", 12)],
                [11],
                "length",
                None,
                "dict",
            ),
            (
                DisaggregationMode.DECODE,
                2,
                [([11], None, None), ([11, 12], "length", None)],
                [11, 12],
                "length",
                None,
                "flat",
            ),
            (
                DisaggregationMode.DECODE,
                8,
                [([11], None, None), (list(range(11, 19)), "length", None)],
                list(range(11, 19)),
                "length",
                None,
                "flat",
            ),
            (
                DisaggregationMode.AGGREGATED,
                1,
                [([11], None, None), ([11, 12], "length", None)],
                [11, 12],
                "length",
                None,
                "flat",
            ),
            (
                DisaggregationMode.DECODE,
                2,
                [([11], None, None), ([11, 12], "stop", 12)],
                [11, 12],
                "stop",
                12,
                "flat",
            ),
            (
                DisaggregationMode.DECODE,
                1,
                [([11, 12], "stop", 12)],
                [11],
                "length",
                None,
                "dict-missing-discarded",
            ),
            (
                DisaggregationMode.DECODE,
                1,
                [
                    ([11], None, None),
                    ([11, 12], None, None),
                    ([11, 12, 13], "stop", 13),
                ],
                [11],
                "length",
                None,
                "dict",
            ),
        ],
        ids=[
            "decode-1-extra-step",
            "decode-1-stop-cut-off",
            "decode-2",
            "decode-8",
            "aggregated-not-capped",
            "decode-2-stop-at-cap",
            "decode-1-missing-discarded-logprob",
            "decode-1-drain-extra-steps",
        ],
    )
    async def test_generation_only_output_is_capped_at_max_tokens(
        self,
        mode,
        max_tokens,
        engine_steps,
        expected_tokens,
        expected_finish,
        expected_stop_reason,
        logprob_kind,
        monkeypatch,
        caplog,
    ):
        """Cap decode output without finishing before the engine or losing logprobs."""
        monkeypatch.setattr(
            "dynamo.trtllm.request_handlers.handler_base._decode_token_cap_warned",
            False,
        )
        handler = self._make_handler()
        handler.disaggregation_mode = mode
        params = (
            SimpleNamespace(request_type="generation_only", disagg_request_id=None)
            if mode == DisaggregationMode.DECODE
            else None
        )
        handler._setup_disaggregated_params_for_mode = MagicMock(
            return_value=(params, None, {})
        )

        results = []
        for token_ids, finish_reason, stop_reason in engine_steps:
            output = MagicMock()
            output.index = 0
            output.token_ids = token_ids
            if logprob_kind == "flat":
                output.logprobs = [-0.5] * len(token_ids)
            else:
                output.logprobs = [
                    {
                        token_id: SimpleNamespace(
                            logprob=-0.5, rank=1, decoded_token=str(token_id)
                        )
                    }
                    for token_id in token_ids
                ]
                if logprob_kind == "dict-missing-discarded":
                    output.logprobs[-1] = None
            output.finish_reason = finish_reason
            output.stop_reason = stop_reason
            output.request_perf_metrics = None
            output.prompt_logprobs = []
            res = MagicMock()
            res.outputs = [output]
            res.finished = finish_reason is not None
            res.cached_tokens = None
            results.append(res)

        generation_result = MagicMock()
        generation_result.finished = False
        consumed = []

        async def mock_aiter(self_mock):
            """Record engine steps and set completion before yielding its final output."""
            for res in results:
                consumed.append(res)
                generation_result.finished = res.finished
                yield res

        generation_result.__aiter__ = mock_aiter
        handler.engine.llm.generate_async = MagicMock(return_value=generation_result)
        request = {
            "token_ids": [1, 2, 3],
            "stop_conditions": {"max_tokens": max_tokens},
            "sampling_options": {},
            "output_options": {"logprobs": 0},
        }
        context = self._make_context()
        chunks = []
        with caplog.at_level(logging.WARNING):
            async for chunk in handler.generate_locally(request, context):
                chunks.append(chunk)
                if "finish_reason" in chunk:
                    assert generation_result.finished
                    assert len(consumed) == len(engine_steps)
                    # A client disconnect after the terminal chunk must not abort.
                    _abort_unless_finished(generation_result, context.id())

        assert [t for c in chunks for t in c["token_ids"]] == expected_tokens
        assert [lp for c in chunks for lp in c.get("log_probs", [])] == [-0.5] * len(
            expected_tokens
        )
        if logprob_kind != "flat":
            assert [
                entry[0]["token_id"]
                for c in chunks
                for entry in c.get("top_logprobs", [])
            ] == expected_tokens
        assert chunks[-1]["finish_reason"] == expected_finish
        assert chunks[-1].get("stop_reason") == expected_stop_reason
        assert chunks[-1]["completion_usage"]["completion_tokens"] == len(
            expected_tokens
        )
        assert sum("finish_reason" in c for c in chunks) == 1
        # The engine must run to completion so the KV transfer finishes.
        assert len(consumed) == len(engine_steps)
        generation_result.abort.assert_not_called()
        cap_warnings = [
            record
            for record in caplog.records
            if "Clamping TensorRT-LLM decode output" in record.message
        ]
        overshot = mode == DisaggregationMode.DECODE and any(
            len(tokens) > max_tokens for tokens, _, _ in engine_steps
        )
        assert len(cap_warnings) == int(overshot)
        if overshot:
            assert context.id() in cap_warnings[0].message
            first_overshoot = next(
                len(tokens) for tokens, _, _ in engine_steps if len(tokens) > max_tokens
            )
            assert f"{first_overshoot} tokens exceed max_tokens={max_tokens}" in (
                cap_warnings[0].message
            )

    @pytest.mark.asyncio
    async def test_health_check_gets_priority_1(self):
        """TrtllmHealthCheckPayload → generate_locally → generate_async priority=1.0."""
        handler = self._make_handler()
        generation_result = self._make_mock_generation_result()
        handler.engine.llm.generate_async = MagicMock(return_value=generation_result)

        request = TrtllmHealthCheckPayload(
            disaggregation_mode=DisaggregationMode.AGGREGATED,
        ).to_dict()

        context = self._make_context()
        chunks = [c async for c in handler.generate_locally(request, context)]
        assert len(chunks) > 0

        handler.engine.llm.generate_async.assert_called_once()
        _, kwargs = handler.engine.llm.generate_async.call_args
        assert kwargs["priority"] == 1.0

    @pytest.mark.asyncio
    async def test_regular_request_gets_default_priority(self):
        """Rust PreprocessedRequest shape (no routing priority) → default 0.5."""
        handler = self._make_handler()
        generation_result = self._make_mock_generation_result()
        handler.engine.llm.generate_async = MagicMock(return_value=generation_result)

        # Mirrors the Rust PreprocessedRequest struct without routing hints.
        request = {
            "token_ids": [1, 2, 3],
            "stop_conditions": {"max_tokens": 10},
            "sampling_options": {"temperature": 0.7},
        }

        context = self._make_context()
        chunks = [c async for c in handler.generate_locally(request, context)]
        assert len(chunks) > 0

        handler.engine.llm.generate_async.assert_called_once()
        _, kwargs = handler.engine.llm.generate_async.call_args
        assert kwargs["priority"] == DEFAULT_REQUEST_PRIORITY

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("waiting_queue_policy", "expected"),
        [
            (WaitingQueuePolicy.PRIORITY, 0.5 + 2**-24),
            (WaitingQueuePolicy.FCFS, DEFAULT_REQUEST_PRIORITY),
            (None, DEFAULT_REQUEST_PRIORITY),
        ],
        ids=["priority-queue", "fcfs-queue", "no-scheduler-config"],
    )
    async def test_routing_priority_follows_engine_waiting_queue(
        self, waiting_queue_policy, expected
    ):
        """routing.priority reaches a priority-queue engine on TRT-LLM's scale.

        The default FCFS queue ignores priorities and warns for each request
        that carries one, so it keeps the default. Engine args without a
        scheduler config run that default queue.
        """
        handler = self._make_handler()
        if waiting_queue_policy is None:
            del handler.engine.llm.args.scheduler_config
        else:
            handler.engine.llm.args.scheduler_config.waiting_queue_policy = (
                waiting_queue_policy
            )
        generation_result = self._make_mock_generation_result()
        handler.engine.llm.generate_async = MagicMock(return_value=generation_result)
        request = {
            "token_ids": [1, 2, 3],
            "stop_conditions": {"max_tokens": 10},
            "sampling_options": {},
            "routing": {"priority": 1},
        }

        context = self._make_context()
        chunks = [c async for c in handler.generate_locally(request, context)]
        assert len(chunks) > 0

        handler.engine.llm.generate_async.assert_called_once()
        _, kwargs = handler.engine.llm.generate_async.call_args
        assert kwargs["priority"] == expected

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "error",
        [
            ValueError("invalid sampling bounds"),
            NotImplementedError("unsupported input path"),
        ],
        ids=["value-error", "not-implemented-error"],
    )
    async def test_presubmit_validation_error_is_request_local(self, error):
        handler = self._make_handler()
        handler.engine.llm.generate_async = MagicMock(side_effect=error)
        handler._initiate_shutdown = mock.AsyncMock()

        request = {
            "token_ids": [1, 2, 3],
            "stop_conditions": {"max_tokens": 10},
            "sampling_options": {},
        }
        with pytest.raises(HttpError) as exc_info:
            async for _ in handler.generate_locally(request, self._make_context()):
                pass

        assert exc_info.value.code == 400
        assert exc_info.value.message == str(error)
        assert exc_info.value.__cause__ is error
        handler._initiate_shutdown.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_bind_compatible_presubmit_type_error_is_request_local(self):
        handler = self._make_handler()
        error = TypeError("malformed inputs")

        def reject_inputs(
            *,
            inputs,
            sampling_params,
            disaggregated_params,
            streaming,
            trace_headers,
            scheduling_params,
            priority,
            cache_salt,
        ):
            raise error

        handler.engine.llm.generate_async = reject_inputs
        handler._initiate_shutdown = mock.AsyncMock()

        request = {
            "token_ids": [1, 2, 3],
            "stop_conditions": {"max_tokens": 10},
            "sampling_options": {},
        }
        with pytest.raises(HttpError) as exc_info:
            async for _ in handler.generate_locally(request, self._make_context()):
                pass

        assert exc_info.value.code == 400
        assert exc_info.value.message == str(error)
        assert exc_info.value.__cause__ is error
        handler._initiate_shutdown.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.core
    async def test_presubmit_request_error_raises_invalid_argument(self):
        """Preserve an engine rejection as a client error without shutting down."""
        handler = self._make_handler()
        error = RequestError(
            "The prompt length (5.0) should not exceed max_num_tokens (4)"
        )
        handler.engine.llm.generate_async = MagicMock(side_effect=error)
        handler._initiate_shutdown = mock.AsyncMock()

        request = {
            "token_ids": [1, 2, 3, 4, 5],
            "stop_conditions": {"max_tokens": 10},
            "sampling_options": {},
        }
        with pytest.raises(InvalidArgument) as exc_info:
            async for _ in handler.generate_locally(request, self._make_context()):
                pass

        assert str(exc_info.value) == str(error)
        assert exc_info.value.__cause__ is error
        handler.engine.llm.generate_async.assert_called_once()
        handler._initiate_shutdown.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.core
    @pytest.mark.parametrize(
        "error",
        [
            RequestError("CUDA error: unspecified launch failure"),
            ValueError("fatal background executor error"),
        ],
        ids=["request-error", "value-error"],
    )
    @pytest.mark.parametrize("shutdown_started", [False, True])
    async def test_presubmit_request_error_after_engine_death_is_migratable(
        self, error, shutdown_started
    ):
        """A submission refused because the engine already died migrates the
        request instead of returning 400, and starts the worker exit once."""
        handler = self._make_handler()
        fatal_error = RuntimeError("CUDA error: unspecified launch failure")
        if not shutdown_started:
            handler.engine.get_health_check_fatal_error.return_value = fatal_error
        handler.engine.llm.generate_async = MagicMock(side_effect=error)
        handler._initiate_shutdown = mock.AsyncMock()
        if shutdown_started:
            handler._end_request_on_engine_death("earlier-request", fatal_error)
            await handler._engine_death_shutdown

        request = {
            "token_ids": [1, 2, 3],
            "stop_conditions": {"max_tokens": 10},
            "sampling_options": {},
        }
        with pytest.raises(EngineShutdown) as exc_info:
            async for _ in handler.generate_locally(request, self._make_context()):
                pass

        assert exc_info.value.__cause__ is error
        await handler._engine_death_shutdown
        handler._initiate_shutdown.assert_awaited_once_with(
            fatal_error if shutdown_started else error
        )

    @pytest.mark.asyncio
    @pytest.mark.core
    async def test_long_encoder_prompt_reaches_engine(self):
        """Let the engine validate decoder length after encoder preprocessing."""
        handler = self._make_handler()
        handler.engine.llm.args = SimpleNamespace(
            backend="pytorch",
            enable_chunked_prefill=False,
            max_num_tokens=4,
            parallel_config=SimpleNamespace(cp_size=1),
        )
        handler.engine.llm._is_encoder_decoder_model.return_value = True
        handler.engine.llm.generate_async = MagicMock(
            return_value=self._make_mock_generation_result()
        )
        handler._initiate_shutdown = mock.AsyncMock()
        request = {
            "token_ids": [1, 2, 3, 4, 5],
            "stop_conditions": {"max_tokens": 10},
            "sampling_options": {},
        }

        chunks = [
            chunk
            async for chunk in handler.generate_locally(request, self._make_context())
        ]

        assert chunks[-1]["token_ids"] == [42]
        handler.engine.llm.generate_async.assert_called_once()
        assert handler.engine.llm.generate_async.call_args.kwargs["inputs"] == [
            1,
            2,
            3,
            4,
            5,
        ]
        handler._initiate_shutdown.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_presubmit_signature_type_error_is_fatal(self):
        handler = self._make_handler()

        def legacy_generate_async(
            *,
            inputs,
            sampling_params,
            disaggregated_params,
            streaming,
            trace_headers,
            scheduling_params,
            priority,
        ):
            raise AssertionError("the incompatible call must not enter the function")

        handler.engine.llm.generate_async = legacy_generate_async
        handler._initiate_shutdown = mock.AsyncMock()

        request = {
            "token_ids": [1, 2, 3],
            "stop_conditions": {"max_tokens": 10},
            "sampling_options": {},
        }
        chunks = [
            chunk
            async for chunk in handler.generate_locally(request, self._make_context())
        ]

        assert len(chunks) == 1
        error_message = chunks[0]["finish_reason"]["error"]
        assert "unexpected keyword argument 'cache_salt'" in error_message
        assert chunks[0]["token_ids"] == []
        handler._initiate_shutdown.assert_awaited_once()
        shutdown_error = handler._initiate_shutdown.await_args.args[0]
        assert isinstance(shutdown_error, TypeError)
        assert str(shutdown_error) == error_message

    @pytest.mark.asyncio
    @pytest.mark.core
    @pytest.mark.parametrize(
        "error",
        [
            ValueError("invalid executor result"),
            RequestError("request failed"),
            RequestError("Guided decoding error: CUDA error: illegal memory access"),
            RequestError(
                "Guided decoding error: Request 7 failed to accept last new token: 42."
            ),
        ],
        ids=[
            "fatal-error",
            "request-error",
            "guided-internal-error",
            "guided-token-error",
        ],
    )
    async def test_error_during_iteration_keeps_existing_handling(self, error):
        """During iteration, a RequestError other than a guided-decoding
        rejection keeps the error chunk; it is not an InvalidArgument."""
        handler = self._make_handler()
        generation_result = MagicMock()
        generation_result.abort = MagicMock()

        async def raise_during_iteration(self_mock):
            raise error
            yield

        generation_result.__aiter__ = raise_during_iteration
        handler.engine.llm.generate_async = MagicMock(return_value=generation_result)
        handler._initiate_shutdown = mock.AsyncMock()

        request = {
            "token_ids": [1, 2, 3],
            "stop_conditions": {"max_tokens": 10},
            "sampling_options": {},
        }
        chunks = [
            chunk
            async for chunk in handler.generate_locally(request, self._make_context())
        ]

        assert chunks == [
            {
                "finish_reason": {"error": str(error)},
                "token_ids": [],
            }
        ]
        if isinstance(error, RequestError):
            handler._initiate_shutdown.assert_not_awaited()
        else:
            handler._initiate_shutdown.assert_awaited_once_with(error)

    @pytest.mark.asyncio
    @pytest.mark.core
    @pytest.mark.parametrize(
        "yield_token", [False, True], ids=["before-token", "after-token"]
    )
    @pytest.mark.parametrize(
        "error, engine_fatal_error, shutdown_started",
        [
            (
                RequestError(
                    "Event loop terminated with error: void "
                    "tensorrt_llm::batch_manager::kv_cache_manager::KVCacheManager::"
                    "discardPendingStats(): KV cache manager is unusable. "
                    "CUDA driver error: 719 (unspecified launch failure)"
                ),
                None,
                False,
            ),
            (
                RequestError("request failed"),
                RuntimeError("CUDA error: unspecified launch failure"),
                False,
            ),
            (EngineDeadError(RuntimeError("MPI worker rank 0 exited")), None, False),
            (
                RuntimeError("executor failed"),
                RuntimeError("CUDA error: unspecified launch failure"),
                False,
            ),
            (RequestError("request failed"), None, True),
            (RuntimeError("executor failed"), None, True),
        ],
        ids=[
            "event-loop-error",
            "engine-fatal-state",
            "engine-dead-error",
            "catch-all-fatal-state",
            "request-error-after-shutdown",
            "catch-all-after-shutdown",
        ],
    )
    async def test_engine_death_during_iteration_is_migratable(
        self, error, engine_fatal_error, shutdown_started, yield_token
    ):
        """An engine-level failure ends the request with EngineShutdown, which
        the frontend migrates, and starts the worker exit once."""
        handler = self._make_handler()
        handler.engine.get_health_check_fatal_error.return_value = engine_fatal_error
        token_result = self._make_mock_generation_result_sequence([[], []])
        generation_result = MagicMock()
        generation_result.abort = MagicMock()

        async def raise_during_iteration(self_mock):
            if yield_token:
                async for result in token_result:
                    yield result
                    break
            raise error

        generation_result.__aiter__ = raise_during_iteration
        handler.engine.llm.generate_async = MagicMock(return_value=generation_result)
        handler._initiate_shutdown = mock.AsyncMock()
        fatal_error = RuntimeError("earlier engine failure")
        if shutdown_started:
            handler._end_request_on_engine_death("earlier-request", fatal_error)
            await handler._engine_death_shutdown

        request = {
            "token_ids": [1, 2, 3],
            "stop_conditions": {"max_tokens": 10},
            "sampling_options": {},
        }
        chunks = []
        with pytest.raises(EngineShutdown) as exc_info:
            async for chunk in handler.generate_locally(request, self._make_context()):
                chunks.append(chunk)

        assert [chunk["token_ids"] for chunk in chunks] == (
            [[42]] if yield_token else []
        )
        assert all("finish_reason" not in chunk for chunk in chunks)
        assert exc_info.value.__cause__ is error
        await handler._engine_death_shutdown
        handler._initiate_shutdown.assert_awaited_once_with(
            fatal_error if shutdown_started else error
        )

    @pytest.mark.asyncio
    @pytest.mark.core
    @pytest.mark.parametrize(
        "error_msg,guided_decoding",
        [
            (
                'Guided decoding error: [12:00:00] json_schema_converter.cc:1: Unsupported type "invalid_type"',
                {"json": {"type": "invalid_type"}},
            ),
            (
                "Guided decoding error: [12:00:00] regex_converter.cc:100: Regex parsing error at position 11: Unclosed '['",
                {"regex": "[abc"},
            ),
            (
                "Guided decoding error: [04:03:41] /project/cpp/json_schema_converter.cc:4950: Cannot find field $defs in #/$defs/missing\nStack trace:\n...",
                {"json": {"$ref": "#/$defs/missing"}},
            ),
            (
                "Guided decoding error: [04:03:41] /project/cpp/json_schema_converter.cc:4950: Cannot find field missing\nfield in #/missing\nfield\nStack trace:\n...",
                {"json": {"$ref": "#/missing\nfield"}},
            ),
            (
                "Guided decoding error: [04:03:41] /project/cpp/regex_converter.cc:83: Regex parsing error at position 5: The parenthesis is not closed.",
                {"regex": "(abc"},
            ),
            (
                'Guided decoding error: [04:03:41] /project/cpp/grammar_parser.cc:820: EBNF parser error at line 1, column 10: Rule "foo" is not defined',
                {"grammar": "root ::= foo"},
            ),
            (
                'Guided decoding error: [04:39:57] /project/cpp/grammar_parser.cc:106: EBNF lexer error at line 1, column 14: Expect " in string literal',
                {"grammar": 'root ::= "abc'},
            ),
            (
                "Guided decoding error: [12:00:00] /work/My Checkout/cpp/regex_converter.cc:100: Regex parsing error at position 11: Unclosed '['",
                {"regex": "[abc"},
            ),
            (
                "Guided decoding error: [12:00:00] C:\\xgrammar src\\cpp\\json_schema_converter.cc:902: $ref must be a string",
                {"json": {"$ref": 1}},
            ),
            (
                "Guided decoding error: [04:03:41] /project/cpp/json_schema_converter.cc:4944: minLength 0 is greater than maxLength -2",
                {"json": {"type": "string", "maxLength": -2}},
            ),
        ],
        ids=[
            "invalid-schema",
            "malformed-regex",
            "missing-ref",
            "missing-ref-with-newline",
            "unclosed-group",
            "ebnf-undefined-rule",
            "ebnf-lexer-error",
            "path-with-spaces",
            "windows-path-with-spaces",
            "negative-max-length",
        ],
    )
    async def test_guided_decoding_error_during_iteration_raises_invalid_argument(
        self,
        error_msg,
        guided_decoding,
    ):
        """A grammar rejection from the engine is a client error, not a shutdown."""
        handler = self._make_handler()
        error = RequestError(error_msg)
        generation_result = MagicMock()
        generation_result.abort = MagicMock()

        async def raise_during_iteration(self_mock):
            raise error
            yield

        generation_result.__aiter__ = raise_during_iteration
        handler.engine.llm.generate_async = MagicMock(return_value=generation_result)
        handler._initiate_shutdown = mock.AsyncMock()

        request = {
            "token_ids": [1, 2, 3],
            "stop_conditions": {"max_tokens": 10},
            "sampling_options": {"guided_decoding": guided_decoding},
        }
        with pytest.raises(InvalidArgument) as exc_info:
            async for _ in handler.generate_locally(request, self._make_context()):
                pass

        public_message = str(exc_info.value)
        assert public_message == "Invalid structured-output constraint"
        for private in ("/project/", ".cc:", "Stack trace"):
            assert private not in public_message
        assert exc_info.value.__cause__ is error
        handler._initiate_shutdown.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.core
    @pytest.mark.parametrize(
        "error_msg",
        [
            "Guided decoding error: Request 7 failed to accept last new token: 42.",
            'Guided decoding error: [12:00:00] json_schema_converter.cc:1: Unsupported type "invalid_type"',
            "Guided decoding error: [12:00:00] regex_converter.cc:100: Regex parsing error at position 11: Unclosed '['",
        ],
        ids=["token-error", "schema-error", "regex-error"],
    )
    async def test_guided_decoding_error_after_output_keeps_error_chunk(
        self, error_msg
    ):
        """After a token is emitted, a guided decoding error is engine-side."""
        handler = self._make_handler()
        error = RequestError(error_msg)
        output = MagicMock()
        output.token_ids = [42]
        output.finish_reason = None
        output.stop_reason = None
        output.request_perf_metrics = None
        output.prompt_logprobs = []
        res = MagicMock()
        res.outputs = [output]
        res.finished = False
        generation_result = MagicMock()
        generation_result.abort = MagicMock()

        async def yield_then_raise(self_mock):
            yield res
            raise error

        generation_result.__aiter__ = yield_then_raise
        handler.engine.llm.generate_async = MagicMock(return_value=generation_result)
        handler._initiate_shutdown = mock.AsyncMock()

        request = {
            "token_ids": [1, 2, 3],
            "stop_conditions": {"max_tokens": 10},
            "sampling_options": {},
        }
        chunks = [
            chunk
            async for chunk in handler.generate_locally(request, self._make_context())
        ]

        assert len(chunks) == 2
        assert chunks[0]["token_ids"] == [42]
        assert chunks[1] == {
            "finish_reason": {"error": str(error)},
            "token_ids": [],
        }
        handler._initiate_shutdown.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.timeout(10)
    async def test_engine_dead_error_exits_without_engine_teardown(self, monkeypatch):
        """After an MPI rank dies, TRT-LLM teardown can block forever on IPC to
        the dead rank. The fatal path must skip it and exit promptly."""
        from tensorrt_llm.executor.utils import EngineDeadError

        from dynamo.trtllm import engine_monitor as engine_monitor_module

        exit_calls = []
        monkeypatch.setattr(os, "_exit", exit_calls.append)
        monkeypatch.setattr(
            engine_monitor_module, "_fatal_exit_lock", threading.Lock(), raising=False
        )

        handler = self._make_handler()
        error = EngineDeadError(RuntimeError("MPI worker rank 0 exited unexpectedly"))
        release = threading.Event()
        engine = MagicMock()
        engine.get_health_check_fatal_error.return_value = error
        engine.shutdown.side_effect = lambda: release.wait()
        engine.cleanup = mock.AsyncMock(side_effect=lambda: release.wait())
        engine.llm.generate_async = MagicMock(side_effect=error)
        handler.engine = engine
        handler.runtime = MagicMock()

        request = {
            "token_ids": [1, 2, 3],
            "stop_conditions": {"max_tokens": 10},
            "sampling_options": {},
        }
        try:
            with pytest.raises(EngineShutdown):
                async for _ in handler.generate_locally(request, self._make_context()):
                    pass
            await handler._engine_death_shutdown
        finally:
            release.set()

        assert exit_calls == [1]
        handler.runtime.shutdown.assert_called_once()
        engine.shutdown.assert_not_called()

    @pytest.mark.asyncio
    async def test_zero_prompt_logprobs_is_forwarded_and_returned(self):
        handler = self._make_handler()
        prompt_logprob = MagicMock(
            logprob=-0.25,
            rank=1,
            decoded_token="two",
        )
        generation_result = self._make_mock_generation_result(
            prompt_logprobs=[None, {2: prompt_logprob}]
        )
        handler.engine.llm.generate_async = MagicMock(return_value=generation_result)

        request = {
            "token_ids": [1, 2, 3],
            "stop_conditions": {"max_tokens": 10},
            "sampling_options": {},
            "output_options": {"prompt_logprobs": 0},
        }

        chunks = [
            chunk
            async for chunk in handler.generate_locally(request, self._make_context())
        ]
        assert chunks

        _, kwargs = handler.engine.llm.generate_async.call_args
        assert kwargs["sampling_params"].prompt_logprobs == 0
        assert chunks[-1]["engine_data"]["prompt_logprobs"] == [
            None,
            {
                "2": {
                    "logprob": -0.25,
                    "rank": 1,
                    "decoded_token": "two",
                }
            },
        ]

    @pytest.mark.asyncio
    async def test_empty_prompt_logprobs_is_not_returned(self):
        handler = self._make_handler()
        generation_result = self._make_mock_generation_result()
        handler.engine.llm.generate_async = MagicMock(return_value=generation_result)

        request = {
            "token_ids": [1, 2, 3],
            "stop_conditions": {"max_tokens": 10},
            "sampling_options": {},
        }

        chunks = [
            chunk
            async for chunk in handler.generate_locally(request, self._make_context())
        ]

        assert "prompt_logprobs" not in chunks[-1].get("engine_data", {})

    @pytest.mark.asyncio
    async def test_prompt_logprobs_can_arrive_after_empty_streaming_chunk(self):
        handler = self._make_handler()
        prompt_logprob = MagicMock(
            logprob=-0.25,
            rank=1,
            decoded_token="two",
        )
        generation_result = self._make_mock_generation_result_sequence(
            [[], [None, {2: prompt_logprob}]]
        )
        handler.engine.llm.generate_async = MagicMock(return_value=generation_result)

        request = {
            "token_ids": [1, 2, 3],
            "stop_conditions": {"max_tokens": 10},
            "sampling_options": {},
            "output_options": {"prompt_logprobs": 0},
        }

        chunks = [
            chunk
            async for chunk in handler.generate_locally(request, self._make_context())
        ]

        assert chunks[-1]["engine_data"]["prompt_logprobs"] == [
            None,
            {
                "2": {
                    "logprob": -0.25,
                    "rank": 1,
                    "decoded_token": "two",
                }
            },
        ]

    def test_trtllm_sampling_params_accepts_zero_prompt_logprobs(self):
        sampling_params = SamplingParams(prompt_logprobs=0)

        assert sampling_params.prompt_logprobs == 0

    @pytest.mark.asyncio
    async def test_default_max_tokens_uses_processed_prompt_token_ids(self):
        """DECODE-style processed tokens size the remaining context correctly."""
        handler = self._make_handler()
        handler.max_seq_len = 100
        handler._prepare_input_for_generation = mock.AsyncMock(
            return_value={"prompt_token_ids": list(range(40))}
        )
        generation_result = self._make_mock_generation_result()
        handler.engine.llm.generate_async = MagicMock(return_value=generation_result)

        request = {
            "token_ids": [1, 2, 3],
            "stop_conditions": {"max_tokens": None},
            "sampling_options": {},
        }

        chunks = [
            chunk
            async for chunk in handler.generate_locally(request, self._make_context())
        ]
        assert chunks

        _, kwargs = handler.engine.llm.generate_async.call_args
        assert kwargs["sampling_params"].max_tokens == 60

    @pytest.mark.asyncio
    async def test_expanded_prompt_len_is_not_forwarded_to_engine(self):
        handler = self._make_handler()
        handler._prepare_input_for_generation = mock.AsyncMock(
            return_value={
                "prompt_token_ids": [1, 2, 3],
                "expanded_prompt_len": 42,
            }
        )
        generation_result = self._make_mock_generation_result()
        handler.engine.llm.generate_async = MagicMock(return_value=generation_result)

        request = {
            "token_ids": [1, 2, 3],
            "stop_conditions": {"max_tokens": 10},
            "sampling_options": {},
        }

        chunks = [
            chunk
            async for chunk in handler.generate_locally(request, self._make_context())
        ]
        assert chunks

        _, kwargs = handler.engine.llm.generate_async.call_args
        assert "expanded_prompt_len" not in kwargs["inputs"]

    @pytest.mark.asyncio
    async def test_routing_cache_salt_forwarded_to_generate_async(self):
        handler = self._make_handler()
        generation_result = self._make_mock_generation_result()
        handler.engine.llm.generate_async = MagicMock(return_value=generation_result)

        request = {
            "token_ids": [1, 2, 3],
            "stop_conditions": {"max_tokens": 10},
            "sampling_options": {"temperature": 0.7},
            "routing": {"cache_salt": "tenant-a"},
        }

        chunks = [
            c async for c in handler.generate_locally(request, self._make_context())
        ]
        assert len(chunks) > 0

        handler.engine.llm.generate_async.assert_called_once()
        _, kwargs = handler.engine.llm.generate_async.call_args
        assert kwargs["cache_salt"] == "tenant-a"

    @pytest.mark.asyncio
    async def test_health_check_gets_dedicated_cache_salt(self):
        """Keep the default canary out of the attention-DP dummy's cache namespace."""
        handler = self._make_handler()
        generation_result = self._make_mock_generation_result()
        handler.engine.llm.generate_async = MagicMock(return_value=generation_result)

        # An unsalted canary of [1] collides with TRT-LLM's attention-DP dummy
        # request prefix, so the canary must use its own salt.
        request = TrtllmHealthCheckPayload(
            disaggregation_mode=DisaggregationMode.AGGREGATED,
        ).to_dict()
        assert request["token_ids"] == [1]

        chunks = [
            c async for c in handler.generate_locally(request, self._make_context())
        ]
        assert len(chunks) > 0

        handler.engine.llm.generate_async.assert_called_once()
        _, kwargs = handler.engine.llm.generate_async.call_args
        assert kwargs["cache_salt"] == HEALTH_CHECK_CACHE_SALT

    @pytest.mark.asyncio
    async def test_prefill_applies_stop_conditions_matching_native_context_only(self):
        # PREFILL forces max_tokens=1 (asserted separately below) but must
        # otherwise apply the full stop conditions, matching native TRT-LLM
        # context_only behavior: it overrides only max_tokens, not the rest
        # of the request's stop parameters. Skipping ignore_eos here in
        # particular let TRT-LLM treat EOS as a stop condition on prefill's
        # single sampled token, so a prompt whose first token happened to be
        # EOS terminated the request right there instead of letting the KV
        # handoff to decode proceed -- the request "succeeded" with zero
        # visible output instead of continuing generation normally.
        handler = self._make_handler()
        handler.disaggregation_mode = DisaggregationMode.PREFILL
        handler.disagg_machine_id = 0
        handler.default_sampling_params = MockSamplingParams(stop_token_ids=[300])
        generation_result = MagicMock()

        async def empty_aiter(_self):
            for _ in ():
                yield

        generation_result.__aiter__ = empty_aiter
        handler.engine.llm.generate_async = MagicMock(return_value=generation_result)

        request = {
            "token_ids": [1, 2, 3],
            "stop_conditions": {
                "max_tokens": 10,
                "min_tokens": 8,
                "ignore_eos": True,
                "stop_token_ids_hidden": [100],
                "stop_token_ids_visible": [200],
            },
            "sampling_options": {},
        }

        chunks = [
            c async for c in handler.generate_locally(request, self._make_context())
        ]
        assert chunks == []

        handler.engine.llm.generate_async.assert_called_once()
        _, kwargs = handler.engine.llm.generate_async.call_args
        sampling_params = kwargs["sampling_params"]
        assert sampling_params.max_tokens == 1
        assert sampling_params.min_tokens == 8
        assert sampling_params.ignore_eos is True
        assert set(sampling_params.stop_token_ids) == {100, 300}
        assert kwargs["streaming"] is False

    @pytest.mark.asyncio
    @pytest.mark.parametrize("no_stop_trim", [False, True])
    async def test_prefill_stop_consumption_respects_no_stop_trim(self, no_stop_trim):
        handler = self._make_handler()
        handler.disaggregation_mode = DisaggregationMode.PREFILL
        handler.disagg_machine_id = 0
        handler.default_sampling_params = MockSamplingParams(stop_token_ids=[300])
        generation_result = MagicMock()

        async def empty_aiter(_self):
            for _ in ():
                yield

        generation_result.__aiter__ = empty_aiter
        handler.engine.llm.generate_async = MagicMock(return_value=generation_result)

        request = {
            "token_ids": [1, 2, 3],
            "stop_conditions": {
                "max_tokens": 10,
                "min_tokens": 8,
                "ignore_eos": False,
                "stop_token_ids_hidden": [100],
            },
            "sampling_options": {},
            "output_options": {"no_stop_trim": no_stop_trim},
        }

        chunks = [
            c async for c in handler.generate_locally(request, self._make_context())
        ]
        assert chunks == []

        handler.engine.llm.generate_async.assert_called_once()
        _, kwargs = handler.engine.llm.generate_async.call_args
        sampling_params = kwargs["sampling_params"]
        assert sampling_params.max_tokens == 1
        assert sampling_params.min_tokens == 8
        assert sampling_params.ignore_eos is no_stop_trim
        assert set(sampling_params.stop_token_ids) == {100, 300}
        assert kwargs["streaming"] is False


class TestDefaultMaxTokens:
    """Unit tests for HandlerBase._default_max_tokens (omitted max_tokens sizing)."""

    def test_text_fills_remaining_context(self):
        # 100 - len([1,2,3]) = 97
        assert HandlerBase._default_max_tokens(100, [1, 2, 3], False, None) == 97

    def test_text_on_multimodal_worker_ignores_expanded(self):
        # A text request (no images) uses len(token_ids) even if an expanded
        # length is somehow present; it must not defer like an image request.
        assert HandlerBase._default_max_tokens(100, [1, 2, 3], False, 40) == 97

    def test_returns_none_without_max_seq_len(self):
        assert HandlerBase._default_max_tokens(None, [1, 2, 3], False, None) is None

    def test_image_uses_expanded_len(self):
        # 100 - 40 = 60; token_ids ignored in favor of the expanded length
        assert HandlerBase._default_max_tokens(100, [1, 2, 3], True, 40) == 60

    def test_image_without_expanded_defers(self):
        # No expanded length available -> defer to engine default (None)
        assert HandlerBase._default_max_tokens(100, [1, 2, 3], True, None) is None

    def test_image_zero_expanded_len_is_valid(self):
        assert HandlerBase._default_max_tokens(100, [], True, 0) == 100

    def test_floors_at_one(self):
        # Prompt already at/over context -> never returns <= 0
        assert HandlerBase._default_max_tokens(3, [1, 2, 3, 4, 5], False, None) == 1


class TestExpandedPromptLen:
    """Unit tests for MultimodalRequestProcessor._expanded_prompt_len."""

    def _processor(self, mm_token_ids, tokens_per_image):
        # Bypass __init__ (which would build a real input processor) and inject a mock.
        proc = MultimodalRequestProcessor.__new__(MultimodalRequestProcessor)
        ip = MagicMock()
        ip.get_mm_token_ids.return_value = (
            torch.tensor(mm_token_ids) if mm_token_ids is not None else None
        )
        ip.get_num_tokens_per_image.side_effect = lambda image: tokens_per_image
        proc.input_processor = ip
        return proc

    def test_replaces_placeholders_with_image_tokens(self):
        # token_ids has one placeholder (99); one image expands to 256 tokens.
        # 4 tokens - 1 placeholder + 256 = 259
        proc = self._processor(mm_token_ids=[99], tokens_per_image=256)
        assert proc._expanded_prompt_len([1, 2, 99, 3], images=["img"]) == 259

    def test_multiple_images_sum(self):
        # Two placeholders, two images x 10 tokens: 5 - 2 + 20 = 23
        proc = self._processor(mm_token_ids=[99], tokens_per_image=10)
        assert proc._expanded_prompt_len([1, 99, 2, 99, 3], ["a", "b"]) == 23

    def test_none_without_input_processor(self):
        proc = MultimodalRequestProcessor.__new__(MultimodalRequestProcessor)
        proc.input_processor = None
        assert proc._expanded_prompt_len([1, 2, 3], ["img"]) is None

    def test_none_without_images(self):
        proc = self._processor(mm_token_ids=[99], tokens_per_image=256)
        assert proc._expanded_prompt_len([1, 2, 3], None) is None

    def test_none_on_processor_error(self):
        proc = MultimodalRequestProcessor.__new__(MultimodalRequestProcessor)
        ip = MagicMock()
        ip.get_mm_token_ids.side_effect = RuntimeError("boom")
        proc.input_processor = ip
        assert proc._expanded_prompt_len([1, 2, 3], ["img"]) is None


class TestRequestHasImages:
    """Unit tests for HandlerBase._request_has_images (image-vs-text classification).

    Regression coverage for the bug where a text request to a multimodal worker
    was mis-classified as multimodal and its omitted max_tokens deferred to the
    engine default (32) instead of filling from len(token_ids).
    """

    def test_text_request_has_no_images(self):
        # processed_input for text on a multimodal worker: no mm keys.
        assert HandlerBase._request_has_images({"prompt_token_ids": [1, 2, 3]}) is False

    def test_multi_modal_data_is_images(self):
        assert (
            HandlerBase._request_has_images({"multi_modal_data": {"image": ["x"]}})
            is True
        )

    def test_multi_modal_embeddings_is_images(self):
        assert (
            HandlerBase._request_has_images(
                {"multi_modal_embeddings": {"image": ["x"]}}
            )
            is True
        )

    def test_empty_mm_data_is_not_images(self):
        # mm key present but falsy (text path sets these to None) -> not images.
        assert HandlerBase._request_has_images({"multi_modal_data": None}) is False

    def test_none_is_not_images(self):
        assert HandlerBase._request_has_images(None) is False

    def test_non_dict_is_not_images(self):
        assert HandlerBase._request_has_images([1, 2, 3]) is False


class _FakeConversationParams:
    """Stand-in for tensorrt_llm.llmapi.ConversationParams. Only ``conversation_id``
    is read back by the assertions."""

    def __init__(self, conversation_id):
        self.conversation_id = conversation_id


class TestConversationAffinity:
    """Verify generate_locally's conversation-affinity branching on the legacy path.

    When engine-owned conversation-affinity ADP routing is enabled, the handler
    must (a) NOT force ``attention_dp_rank`` and (b) forward the frontend's
    ``agent_context.session_id`` as ``ConversationParams`` to
    ``generate_async``. When disabled, the router's ``dp_rank`` still drives
    ``SchedulingParams`` as before.
    """

    def _make_handler(
        self,
        *,
        conversation_affinity: bool,
        dp_rank_source: str = "engine",
    ) -> HandlerBase:
        config = MagicMock()
        config.max_output_tokens = None
        config.shutdown_event = None
        config.disaggregation_mode = DisaggregationMode.AGGREGATED
        config.conversation_affinity = False
        config.conversation_affinity_dp_rank_source = dp_rank_source
        handler = _ConcreteHandler(config)
        handler.publisher = None
        handler.multimodal_processor = None
        handler.additional_metrics = None
        handler.max_seq_len = None
        handler.default_sampling_params = MockSamplingParams()
        # Pre-resolve the gate so the lazy path in _generate_locally_impl is a
        # no-op — the branching under test happens downstream.
        handler._conversation_affinity = conversation_affinity
        return handler

    def _make_mock_generation_result(self):
        output = MagicMock()
        output.token_ids = [42]
        output.finish_reason = "stop"
        output.stop_reason = None
        output.request_perf_metrics = None

        res = MagicMock()
        res.outputs = [output]
        res.finished = True

        generation_result = MagicMock()
        generation_result.abort = MagicMock()

        async def mock_aiter(self_mock):
            yield res

        generation_result.__aiter__ = mock_aiter
        return generation_result

    def _make_context(self):
        context = MagicMock()
        never_resolve = asyncio.get_event_loop().create_future()
        context.async_killed_or_stopped.return_value = never_resolve
        context.id.return_value = "conv-affinity-test"
        return context

    async def _drive(self, handler, request):
        generation_result = self._make_mock_generation_result()
        handler.engine.llm.generate_async = MagicMock(return_value=generation_result)
        chunks = [
            c async for c in handler.generate_locally(request, self._make_context())
        ]
        assert len(chunks) > 0
        handler.engine.llm.generate_async.assert_called_once()
        _, kwargs = handler.engine.llm.generate_async.call_args
        return kwargs

    @pytest.mark.asyncio
    async def test_affinity_off_forwards_router_dp_rank(self):
        """affinity=False + router dp_rank → SchedulingParams with that rank."""
        handler = self._make_handler(conversation_affinity=False)
        kwargs = await self._drive(
            handler,
            {
                "token_ids": [1, 2, 3],
                "stop_conditions": {"max_tokens": 10},
                "sampling_options": {"temperature": 0.7},
                "routing": {"dp_rank": 3},
            },
        )
        scheduling_params = kwargs["scheduling_params"]
        assert scheduling_params is not None
        assert scheduling_params.attention_dp_rank == 3
        assert scheduling_params.attention_dp_relax is False
        assert "conversation_params" not in kwargs

    @pytest.mark.asyncio
    async def test_affinity_off_no_rank_leaves_scheduling_params_none(self):
        """affinity=False + no router rank → scheduling_params=None, no conv kwarg."""
        handler = self._make_handler(conversation_affinity=False)
        kwargs = await self._drive(
            handler,
            {
                "token_ids": [1, 2, 3],
                "stop_conditions": {"max_tokens": 10},
                "sampling_options": {"temperature": 0.7},
            },
        )
        assert kwargs["scheduling_params"] is None
        assert "conversation_params" not in kwargs

    @pytest.mark.asyncio
    async def test_affinity_on_with_session_id_suppresses_rank(self, monkeypatch):
        """affinity=True + session id → scheduling_params=None + ConversationParams."""
        monkeypatch.setattr(
            "dynamo.trtllm.conversation_affinity.ConversationParams",
            _FakeConversationParams,
        )
        handler = self._make_handler(conversation_affinity=True)
        # Router still stamps a rank; affinity mode must ignore it — an explicit
        # rank would bypass the engine's ConversationAwareADPRouter.
        kwargs = await self._drive(
            handler,
            {
                "token_ids": [1, 2, 3],
                "stop_conditions": {"max_tokens": 10},
                "sampling_options": {"temperature": 0.7},
                "routing": {"dp_rank": 3},
                "agent_context": {"session_id": "run-42:agent-0"},
            },
        )
        assert kwargs["scheduling_params"] is None
        conv_params = kwargs["conversation_params"]
        assert conv_params is not None
        assert conv_params.conversation_id == "run-42:agent-0"

    @pytest.mark.asyncio
    async def test_affinity_on_with_dynamo_rank_source_forwards_rank(self, monkeypatch):
        """Dynamo-owned placement forwards both the rank and conversation id."""
        monkeypatch.setattr(
            "dynamo.trtllm.conversation_affinity.ConversationParams",
            _FakeConversationParams,
        )
        handler = self._make_handler(
            conversation_affinity=True,
            dp_rank_source="dynamo",
        )
        kwargs = await self._drive(
            handler,
            {
                "token_ids": [1, 2, 3],
                "stop_conditions": {"max_tokens": 10},
                "sampling_options": {"temperature": 0.7},
                "routing": {"dp_rank": 3},
                "agent_context": {"session_id": "run-42:agent-0"},
            },
        )
        scheduling_params = kwargs["scheduling_params"]
        assert scheduling_params is not None
        assert scheduling_params.attention_dp_rank == 3
        assert scheduling_params.attention_dp_relax is False
        conv_params = kwargs["conversation_params"]
        assert conv_params is not None
        assert conv_params.conversation_id == "run-42:agent-0"

    @pytest.mark.asyncio
    async def test_affinity_on_with_dynamo_rank_source_and_no_session_suppresses_rank(
        self, monkeypatch
    ):
        """Without a conversation id, preserve TRT-LLM's no-id balancing path."""
        monkeypatch.setattr(
            "dynamo.trtllm.conversation_affinity.ConversationParams",
            _FakeConversationParams,
        )
        handler = self._make_handler(
            conversation_affinity=True,
            dp_rank_source="dynamo",
        )
        kwargs = await self._drive(
            handler,
            {
                "token_ids": [1, 2, 3],
                "stop_conditions": {"max_tokens": 10},
                "sampling_options": {"temperature": 0.7},
                "routing": {"dp_rank": 3},
            },
        )
        assert kwargs["scheduling_params"] is None
        assert kwargs["conversation_params"] is None

    @pytest.mark.asyncio
    async def test_affinity_on_without_session_id_passes_none_conversation_params(
        self, monkeypatch
    ):
        """affinity=True + no session id → scheduling_params=None,
        conversation_params kwarg present with value None (no-id balancing)."""
        monkeypatch.setattr(
            "dynamo.trtllm.conversation_affinity.ConversationParams",
            _FakeConversationParams,
        )
        handler = self._make_handler(conversation_affinity=True)
        kwargs = await self._drive(
            handler,
            {
                "token_ids": [1, 2, 3],
                "stop_conditions": {"max_tokens": 10},
                "sampling_options": {"temperature": 0.7},
            },
        )
        assert kwargs["scheduling_params"] is None
        assert "conversation_params" in kwargs
        assert kwargs["conversation_params"] is None

    @pytest.mark.asyncio
    async def test_lazy_resolution_raises_when_api_missing(self, monkeypatch):
        """Startup gate: engine has affinity ON but ConversationParams API is
        missing → RuntimeError on first request, before generate_async is called."""
        monkeypatch.setattr(
            "dynamo.trtllm.request_handlers.handler_base.CONVERSATION_PARAMS_AVAILABLE",
            False,
        )
        handler = self._make_handler(conversation_affinity=False)
        # Trigger the lazy path with an engine config that enables affinity.
        handler._conversation_affinity = None
        handler.engine.llm.args.attention_dp_config = {
            "kv_cache_routing_conversation_affinity": True
        }
        handler.engine.llm.generate_async = MagicMock()

        request = {
            "token_ids": [1, 2, 3],
            "stop_conditions": {"max_tokens": 10},
            "sampling_options": {"temperature": 0.7},
        }
        with pytest.raises(RuntimeError, match="ConversationParams API"):
            async for _ in handler.generate_locally(request, self._make_context()):
                pass
        handler.engine.llm.generate_async.assert_not_called()

    @pytest.mark.asyncio
    async def test_override_suppresses_dp_rank_and_forwards_conversation_params(
        self, monkeypatch
    ):
        """DYN_ENGINE_CONV_AFFINITY override=True + engine detection disabled →
        dp_rank suppressed, conversation_params forwarded on first request."""
        monkeypatch.setattr(
            "dynamo.trtllm.request_handlers.handler_base.CONVERSATION_PARAMS_AVAILABLE",
            True,
        )
        monkeypatch.setattr(
            "dynamo.trtllm.conversation_affinity.ConversationParams",
            _FakeConversationParams,
        )
        monkeypatch.setattr(
            "dynamo.trtllm.request_handlers.handler_base.engine_conversation_affinity_enabled",
            lambda _: False,
        )
        handler = self._make_handler(conversation_affinity=False)
        # Reset to None so lazy init runs on first request and folds in the override.
        handler._conversation_affinity = None
        handler._engine_conversation_affinity_override = True
        kwargs = await self._drive(
            handler,
            {
                "token_ids": [1, 2, 3],
                "stop_conditions": {"max_tokens": 10},
                "sampling_options": {"temperature": 0.7},
                "routing": {"dp_rank": 3},
                "agent_context": {"session_id": "run-99:agent-0"},
            },
        )
        # Override must suppress the router rank just like auto-detection does.
        assert kwargs["scheduling_params"] is None
        conv_params = kwargs["conversation_params"]
        assert conv_params is not None
        assert conv_params.conversation_id == "run-99:agent-0"

    @pytest.mark.asyncio
    async def test_override_raises_when_conversation_params_api_missing(
        self, monkeypatch
    ):
        """DYN_ENGINE_CONV_AFFINITY=true on a build without ConversationParams →
        RuntimeError on first request during lazy init."""
        monkeypatch.setattr(
            "dynamo.trtllm.request_handlers.handler_base.CONVERSATION_PARAMS_AVAILABLE",
            False,
        )
        handler = self._make_handler(conversation_affinity=False)
        # Reset to None so lazy init runs and hits the guard.
        handler._conversation_affinity = None
        handler._engine_conversation_affinity_override = True
        handler.engine.llm.generate_async = MagicMock()

        with pytest.raises(RuntimeError, match="DYN_ENGINE_CONV_AFFINITY"):
            async for _ in handler.generate_locally(
                {
                    "token_ids": [1, 2, 3],
                    "stop_conditions": {"max_tokens": 10},
                    "sampling_options": {"temperature": 0.7},
                },
                self._make_context(),
            ):
                pass
        handler.engine.llm.generate_async.assert_not_called()


class TestEngineIdMapLogging:
    """The submit-time "Engine ID map" INFO line is the only artifact that pairs
    the Dynamo request UUID with the TRT-LLM executor client ID (and, on the
    disaggregated path, the cross-phase disagg_request_id). Offline joins between
    Dynamo traces and engine-side per-request records key on its exact shape, so
    the format is a contract: assert the rendered message, not just that a log
    happened."""

    def _make_handler(self) -> HandlerBase:
        config = MagicMock()
        config.max_output_tokens = None
        config.shutdown_event = None
        config.disaggregation_mode = DisaggregationMode.AGGREGATED
        config.conversation_affinity = False
        handler = _ConcreteHandler(config)
        handler.publisher = None
        handler.multimodal_processor = None
        handler.additional_metrics = None
        handler.max_seq_len = None
        handler.default_sampling_params = MockSamplingParams()
        handler._conversation_affinity = False
        return handler

    def _make_mock_generation_result(self):
        output = MagicMock()
        output.token_ids = [42]
        output.finish_reason = "stop"
        output.stop_reason = None
        output.request_perf_metrics = None

        res = MagicMock()
        res.outputs = [output]
        res.finished = True

        generation_result = MagicMock()
        generation_result.abort = MagicMock()
        # The executor assigns the client ID inside submit(), so it is readable
        # synchronously on the object generate_async returns.
        generation_result.request_id = 51420

        async def mock_aiter(self_mock):
            yield res

        generation_result.__aiter__ = mock_aiter
        return generation_result

    def _make_context(self):
        context = MagicMock()
        never_resolve = asyncio.get_event_loop().create_future()
        context.async_killed_or_stopped.return_value = never_resolve
        # The mapping line must use the Context UUID, not the request payload:
        # real-run data showed payload ids are absent on some paths.
        context.id.return_value = "11111111-2222-3333-4444-555555555555"
        return context

    @pytest.mark.asyncio
    async def test_mapping_logged_once_at_submit(self, caplog):
        handler = self._make_handler()
        handler.engine.llm.generate_async = MagicMock(
            return_value=self._make_mock_generation_result()
        )
        # Deliberately NO id field in the payload -- the line must still carry
        # the Context UUID.
        request = {
            "token_ids": [1, 2, 3],
            "stop_conditions": {"max_tokens": 10},
            "sampling_options": {"temperature": 0.7},
        }

        with caplog.at_level(logging.INFO):
            chunks = [
                c async for c in handler.generate_locally(request, self._make_context())
            ]

        assert chunks, "the mocked engine result should still yield a chunk"
        maps = [
            r.getMessage()
            for r in caplog.records
            if r.getMessage().startswith("Engine ID map:")
        ]
        assert len(maps) == 1, f"expected exactly one mapping line, got {maps}"
        # The rendered message is the offline-join contract.
        assert "request_id=11111111-2222-3333-4444-555555555555" in maps[0]
        assert "trtllm_client_id=51420" in maps[0]
        # Aggregated mode carries no cross-phase disagg id.
        assert "disagg_request_id=None" in maps[0]


def _logprob(lp: float, rank: int = 1, decoded: str | None = None):
    return SimpleNamespace(logprob=lp, rank=rank, decoded_token=decoded)


def test_trtllm_handler_matches_shared():
    """HandlerBase must not drift from the shared logprob extractor.

    Lives here rather than beside the other shared-logprob tests in
    components/src/dynamo/common/backend/tests/test_logprobs.py because
    importing HandlerBase pulls in the native TRT-LLM bindings, which need a
    GPU, and that module is gpu_0.
    """
    output = SimpleNamespace(
        token_ids=[11, 12],
        logprobs=[
            {11: _logprob(-0.1), 110: _logprob(-1.1)},
            # Selected token missing -- exercises the fallback flag.
            {99: _logprob(-9.9)},
        ],
    )

    wrapper_lp, wrapper_top = HandlerBase._extract_logprobs(output, 0)
    direct_lp, direct_top = extract_from_completion_output(
        output, 0, fallback_to_first_on_missing=True, include_bytes=False
    )
    assert wrapper_lp == direct_lp
    assert wrapper_top == direct_top


_BRANCHES = {"anyOf": [{"type": "integer"}, {"type": "string"}]}


def _xgrammar_error(source: str, diagnostic: str) -> str:
    return f"Guided decoding error: [04:03:41] /project/cpp/{source}: {diagnostic}"


@pytest.mark.core
@pytest.mark.parametrize(
    "error_msg,guided_decoding,client_error",
    [
        (
            _xgrammar_error(
                "json_schema_converter.cc:4950", "Cannot find field 0 in #/anyOf/0"
            ),
            {"json": {**_BRANCHES, "$ref": "#/anyOf/0"}},
            False,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:4950",
                "Cannot find field a~1b\nc in #/$defs/a~1b\nc\nStack trace:\n...",
            ),
            {"json": {"$defs": {"a/b\nc": {}}, "$ref": "#/$defs/a~1b\nc"}},
            False,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:4950",
                "Cannot find field missing\nfield in #/missing\nfield",
            ),
            {"json": {"$ref": "#/missing\nfield"}},
            True,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:4950",
                "Cannot find field missing in #/missing\nStack trace:\nfield",
            ),
            {
                "json": {
                    "missing\nStack trace:\nfield": {},
                    "$defs": {"unused": {"$ref": "#/missing"}},
                    "$ref": "#/missing\nStack trace:\nfield",
                }
            },
            False,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:4950", "Cannot find field 2 in #/anyOf/2"
            ),
            {"json": {**_BRANCHES, "$ref": "#/anyOf/2"}},
            True,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:4950", "Cannot find field 01 in #/anyOf/01"
            ),
            {
                "json": {
                    "anyOf": [{"type": "integer"}, {"type": "string"}]
                    + [{} for _ in range(8)],
                    "$ref": "#/anyOf/01",
                }
            },
            True,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:4950",
                "Cannot find field " + "9" * 5000 + " in #/anyOf/" + "9" * 5000,
            ),
            {"json": {**_BRANCHES, "$ref": "#/anyOf/" + "9" * 5000}},
            True,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:4950",
                "Cannot find field a~1b in #/$defs/a~1b",
            ),
            {"json": {"$defs": {"a/b": {}}, "$ref": "#/$defs/a~1b"}},
            False,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:4950",
                "Cannot find field a~1c in #/$defs/a~1c",
            ),
            {"json": '{"$defs": {"a/b": {}}, "$ref": "#/$defs/a~1c"}'},
            True,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:4950", "Cannot find field str in #/$defs/str"
            ),
            {
                "json": {
                    "$defs": {
                        "s": {
                            "$id": "https://example.com/s",
                            "$defs": {"str": {"type": "string"}},
                            "$ref": "#/$defs/str",
                        }
                    },
                    "$ref": "#/$defs/s",
                }
            },
            False,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:4950",
                "Cannot find field $defs in #/$defs/missing",
            ),
            {"regex": "a"},
            False,
        ),
        (
            "Guided decoding error: Request 7 failed to accept last new token: "
            + _xgrammar_error(
                "json_schema_converter.cc:4950",
                "Cannot find field $defs in #/$defs/missing",
            )[len("Guided decoding error: ") :],
            {"json": {"$ref": "#/$defs/missing"}},
            False,
        ),
        (
            _xgrammar_error("json_schema_converter.cc:1", "Internal compiler failure"),
            {"json": {"type": "object"}},
            False,
        ),
        (
            _xgrammar_error("json_schema_converter.cc:1462", "enum must be an array"),
            {"json": {"enum": "abc"}},
            True,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1466", "enum array must not be empty"
            ),
            {"json": {"enum": []}},
            True,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1184", "prefixItems must be an array"
            ),
            {"json": {"type": "array", "prefixItems": {}}},
            True,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1421",
                "maxProperties must be a non-negative integer",
            ),
            {"json": {"type": "object", "maxProperties": -1}},
            True,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1421",
                "maxProperties must be a non-negative integer",
            ),
            {"json": {"type": "object", "maxProperties": 2147483648}},
            False,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1411",
                "minProperties must be a non-negative integer",
            ),
            {"json": {"type": "object", "minProperties": 2147483648}},
            False,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1147",
                "minLength 5 is greater than maxLength 1",
            ),
            {
                "json": {
                    "anyOf": [
                        {"type": "string", "minLength": 5, "maxLength": 1},
                        {"type": "integer"},
                    ]
                }
            },
            False,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1147",
                "minLength 5 is greater than maxLength 1",
            ),
            {
                "json": {
                    "type": "object",
                    "properties": {
                        "optional": {"type": "string", "minLength": 5, "maxLength": 1}
                    },
                }
            },
            False,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1147",
                "minLength 5 is greater than maxLength 1",
            ),
            {"json": {"type": ["string", "integer"], "minLength": 5, "maxLength": 1}},
            False,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1466", "enum array must not be empty"
            ),
            {"json": {"anyOf": [{"enum": []}, {"type": "integer"}]}},
            False,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1147",
                "minLength 5 is greater than maxLength 1",
            ),
            {"json": {"type": "string", "minLength": 5, "maxLength": 1}},
            True,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1",
                "minProperties is greater than the number of properties,"
                " but additional properties aren't allowed: 1 > 0",
            ),
            {"json": {"type": "object", "minProperties": 1}},
            False,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1",
                "minProperties is greater than the number of properties,"
                " but additional properties aren't allowed: 1 > 0",
            ),
            {
                "json": {
                    "type": "object",
                    "minProperties": 1,
                    "additionalProperties": False,
                }
            },
            True,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1",
                "minItems is greater than the number of prefixItems,"
                " but additional items are not allowed: 1 > 0",
            ),
            {"json": {"type": "array", "minItems": 1}},
            False,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1",
                "minItems is greater than the number of prefixItems,"
                " but additional items are not allowed: 1 > 0",
            ),
            {"json": {"type": "array", "minItems": 1, "items": False}},
            True,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1277",
                "minItems is greater than maxItems: 2 > 1",
            ),
            {"json": {"type": "array", "minContains": 2, "maxItems": 1}},
            False,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1277",
                "minItems is greater than maxItems: 2 > 1",
            ),
            {"json": {"type": "array", "minItems": 2, "maxItems": 1}},
            True,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1092", "Invalid range: empty range"
            ),
            {
                "json": {
                    "type": "number",
                    "minimum": 9007199254740992,
                    "exclusiveMaximum": 9007199254740993,
                }
            },
            False,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1092", "Invalid range: empty range"
            ),
            {
                "json": {
                    "type": "number",
                    "minimum": 9007199254740992,
                    "exclusiveMaximum": 9007199254740992,
                }
            },
            True,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1092", "Invalid range: empty range"
            ),
            {"json": {"type": "number", "minimum": 2, "maximum": 1}},
            True,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1092", "Invalid range: empty range"
            ),
            {
                "json": '{"type":"number","minimum":9007199254740992.0,'
                '"exclusiveMaximum":9007199254740993.0}'
            },
            False,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1092", "Invalid range: empty range"
            ),
            {"json": '{"type":"number","minimum":2.5,"maximum":1.5}'},
            True,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1092", "Invalid range: empty range"
            ),
            {
                "json": {
                    "type": "number",
                    "minimum": 9007199254740992.0,
                    "exclusiveMaximum": 9007199254740992.0,
                }
            },
            False,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1092", "Invalid range: empty range"
            ),
            {
                "json": '{"type":"number","minimum":1e999999999999999999999,'
                '"exclusiveMaximum":2e999999999999999999999}'
            },
            False,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1", "multipleOf must be greater than 0"
            ),
            {"json": '{"type":"number","multipleOf":1e-400}'},
            False,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1", "multipleOf must be greater than 0"
            ),
            {"json": {"type": "integer", "multipleOf": 0}},
            True,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1", "multipleOf must be greater than 0"
            ),
            {"json": {"type": "number", "multipleOf": -1}},
            True,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1", "multipleOf must be greater than 0"
            ),
            {"json": '{"type":"number","multipleOf":0.0}'},
            True,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1", "multipleOf must be greater than 0"
            ),
            {"json": '{"type":"number","multipleOf":-1e-400}'},
            True,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1", "multipleOf must be greater than 0"
            ),
            {"json": {"type": "number", "multipleOf": 0.0}},
            False,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1",
                "Invalid range: minimum greater than maximum",
            ),
            {
                "json": '{"type":"integer","minimum":9007199254740992,"exclusiveMaximum":9007199254740993.0}'
            },
            False,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1",
                "Invalid range: minimum greater than maximum",
            ),
            {"json": {"type": "integer", "exclusiveMinimum": 1, "exclusiveMaximum": 2}},
            True,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1", "range contains no multipleOf value"
            ),
            {
                "json": '{"type":"integer","minimum":9007199254740991,"maximum":9007199254740993.0,"multipleOf":3}'
            },
            False,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1", "range contains no multipleOf value"
            ),
            {"json": {"type": "integer", "minimum": 4, "maximum": 5, "multipleOf": 3}},
            True,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1", "range contains no multipleOf value"
            ),
            {
                "json": {
                    "type": "integer",
                    "minimum": 9007199254740993,
                    "maximum": 9007199254740993,
                    "multipleOf": 3,
                }
            },
            False,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1", "range contains no multipleOf value"
            ),
            {
                "json": {
                    "type": "integer",
                    "minimum": 9007199254740994,
                    "maximum": 9007199254740995,
                    "multipleOf": 3,
                }
            },
            True,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1", "range contains no multipleOf value"
            ),
            {
                "json": {
                    "type": "integer",
                    "exclusiveMinimum": -7,
                    "exclusiveMaximum": -5,
                    "multipleOf": 3,
                }
            },
            False,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1", "range contains no multipleOf value"
            ),
            {"json": {"type": "integer", "minimum": 4, "multipleOf": 3}},
            False,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1",
                "Invalid range: minimum greater than maximum",
            ),
            {
                "json": '{"type":"integer","exclusiveMinimum":9007199254740992,"maximum":9007199254740993.0}'
            },
            False,
        ),
        (
            _xgrammar_error("json_schema_converter.cc:1", "Type should be a string"),
            {
                "json": {
                    "$defs": {"": {"type": "integer"}, "type": {"type": "string"}},
                    "$ref": "#/$defs/",
                }
            },
            False,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1",
                "Schema should be an object or bool, but got 1",
            ),
            {
                "json": {
                    "node": 1,
                    "$defs": {
                        "s": {
                            "$id": "https://example.com/s",
                            "node": {"type": "integer"},
                            "$ref": "#/node",
                        }
                    },
                    "$ref": "#/$defs/s",
                }
            },
            False,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1", "items must be a boolean or an object"
            ),
            {
                "json": {
                    "$schema": "http://json-schema.org/draft-07/schema#",
                    "type": "array",
                    "items": [{"type": "integer"}],
                }
            },
            False,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1", "items must be a boolean or an object"
            ),
            {"json": {"type": "array", "items": 123}},
            True,
        ),
        (
            _xgrammar_error(
                "regex_converter.cc:1",
                "Regex parsing error at position 1: Escape sequence is not finished.",
            ),
            {"json": {"type": "string", "pattern": "é\\x"}},
            False,
        ),
        (
            _xgrammar_error(
                "grammar_parser.cc:1",
                "EBNF parser error at line 1, column 1: Nest layer exceeded the maximum limit",
            ),
            {"grammar": "root ::= " + "(" * 1001 + '"a"' + ")" * 1001},
            False,
        ),
        (
            _xgrammar_error(
                "regex_converter.cc:1",
                "Regex parsing error at position 1: Unclosed '['",
            )
            + "\n",
            {"regex": "["},
            True,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1", "Cannot find field missing in #/missing"
            )
            + "\n",
            {"json": {"$ref": "#/missing"}},
            True,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1",
                "Cannot find field missing\n in #/missing\n",
            )
            + "\n",
            {"json": {"$ref": "#/missing\n"}},
            True,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1", "prefixItems must be an array"
            ),
            {
                "json": {
                    "$schema": "http://json-schema.org/draft-07/schema#",
                    "type": "array",
                    "prefixItems": 123,
                }
            },
            False,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1",
                "unevaluatedItems must be a boolean or an object",
            ),
            {
                "json": {
                    "$schema": "http://json-schema.org/draft-07/schema#",
                    "type": "array",
                    "unevaluatedItems": 123,
                }
            },
            False,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1", "minContains must be an integer"
            ),
            {
                "json": {
                    "$schema": "http://json-schema.org/draft-04/schema#",
                    "type": "array",
                    "minContains": "ignored",
                }
            },
            False,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1", "prefixItems must be an array"
            ),
            {
                "json": {
                    "$schema": "https://example.com/custom-dialect",
                    "type": "array",
                    "prefixItems": 123,
                }
            },
            False,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1", "prefixItems must be an array"
            ),
            {"json": {"$schema": [], "type": "array", "prefixItems": 123}},
            False,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1", "prefixItems must be an array"
            ),
            {
                "json": {
                    "$schema": "https://json-schema.org/draft/2020-12/schema",
                    "type": "array",
                    "prefixItems": 123,
                }
            },
            True,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1136", "maxLength must be an integer"
            ),
            {"json": {"type": "string", "maxLength": 2.0}},
            False,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1353", "propertyNames must be an object"
            ),
            {"json": {"type": "object", "propertyNames": True}},
            False,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:1190", "prefixItems contains false"
            ),
            {"json": {"type": "array", "prefixItems": [False]}},
            False,
        ),
        (
            _xgrammar_error(
                "json_schema_converter.cc:918",
                "Integer constraint must be a whole number",
            ),
            {"json": {"type": "integer", "minimum": 1.5}},
            False,
        ),
        (
            _xgrammar_error(
                "regex_converter.cc:279",
                "Regex parsing error at position 3: Lookahead is not supported yet.",
            ),
            {"json": {"type": "string", "pattern": "(?=é)é"}},
            False,
        ),
        (
            _xgrammar_error(
                "regex_converter.cc:335",
                "Regex parsing error at position 4: Unmatched ')'",
            ),
            {"regex": "abc)"},
            True,
        ),
        (
            _xgrammar_error("regex_converter.cc:1", "Internal matcher failure"),
            {"regex": "a"},
            False,
        ),
        (
            _xgrammar_error(
                "grammar_parser.cc:106",
                "EBNF lexer error at line 1, column 11: "
                "Character class should not contain newline",
            ),
            {"json": {"type": "string", "pattern": "[\n]"}},
            False,
        ),
        (
            _xgrammar_error("grammar_parser.cc:1", "Internal parser failure"),
            {"grammar": 'root ::= "a"'},
            False,
        ),
    ],
    ids=[
        "valid-array-ref",
        "valid-escaped-ref-with-newline",
        "missing-ref-with-newline-without-stack",
        "ref-with-stack-marker",
        "missing-array-ref",
        "leading-zero-index",
        "oversized-index",
        "valid-escaped-ref",
        "missing-escaped-ref-in-json-text",
        "ref-in-nested-resource",
        "missing-ref-without-schema",
        "wrapped-schema-rejection",
        "schema-internal-error",
        "non-array-enum",
        "empty-enum",
        "non-array-prefix-items",
        "negative-max-properties",
        "overflowing-max-properties",
        "overflowing-min-properties",
        "contradictory-any-of-branch",
        "contradictory-optional-property",
        "contradictory-one-type-of-many",
        "empty-enum-in-any-of",
        "contradictory-root-string",
        "open-object-strict-mode",
        "closed-object-contradiction",
        "open-array-strict-mode",
        "closed-array-contradiction",
        "min-contains-without-contains",
        "contradictory-root-array",
        "numeric-bound-precision-loss",
        "exclusive-root-numeric-contradiction",
        "inclusive-root-numeric-contradiction",
        "decimal-bound-precision-loss-in-json-text",
        "contradictory-decimal-bounds-in-json-text",
        "parsed-float-bounds-with-unknown-precision",
        "decimal-exponent-out-of-range",
        "positive-multiple-underflow",
        "zero-integer-multiple",
        "negative-integer-multiple",
        "zero-decimal-multiple",
        "negative-decimal-underflow",
        "parsed-float-multiple-unknown-precision",
        "integer-exclusive-upper-precision-loss",
        "contradictory-integer-gap",
        "decimal-multiple-range-precision-loss",
        "integer-range-without-multiple",
        "large-integer-range-with-multiple",
        "large-integer-range-without-multiple",
        "negative-exclusive-range-with-multiple",
        "unbounded-integer-range-with-multiple",
        "integer-exclusive-lower-precision-loss",
        "shape-error-from-wrong-reference-target",
        "shape-error-in-nested-resource",
        "draft7-tuple-items",
        "invalid-items-type",
        "ecmascript-identity-escape",
        "ebnf-nesting-limit",
        "regex-terminal-newline",
        "missing-ref-terminal-newline",
        "missing-ref-ending-in-newline",
        "draft7-unknown-prefix-items",
        "draft7-unknown-unevaluated-items",
        "draft4-unknown-min-contains",
        "unknown-schema-dialect",
        "non-string-schema-dialect",
        "known-schema-dialect",
        "whole-number-float-bound",
        "boolean-property-names",
        "false-prefix-item",
        "fractional-integer-minimum",
        "unsupported-regex-feature",
        "unmatched-paren",
        "regex-internal-error",
        "generated-ebnf-error",
        "grammar-internal-error",
    ],
)
def test_guided_decoding_error_classification(error_msg, guided_decoding, client_error):
    """Only a confirmed problem in the client's constraint becomes a 400."""
    result = guided_decoding_error_to_invalid_argument(error_msg, guided_decoding)

    if client_error:
        assert str(result) == "Invalid structured-output constraint"
    else:
        assert result is None
