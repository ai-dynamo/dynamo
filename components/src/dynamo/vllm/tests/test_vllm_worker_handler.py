# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for WorkerHandler in combination with multimodal handling."""
# [gluo FIXME] This suite of tests is added for MultimodalPDWorkerHandler,
# which is now removed. Yet the concept of this tests is still valid that
# we need to have unit tests for the worker handlers.
# Need to revisit the tests and update them to test the worker handlers.

import asyncio
import base64
import json
import sqlite3
from contextlib import asynccontextmanager, nullcontext
from types import SimpleNamespace
from typing import Optional
from unittest.mock import AsyncMock, MagicMock, call, patch

import numpy as np
import pytest
import torch
from vllm.logprobs import Logprob
from vllm.outputs import CompletionOutput, RequestOutput
from vllm.v1.engine.exceptions import EngineDeadError

import dynamo.vllm.handlers as mod
from dynamo.common.memory.multimodal_embedding_cache_manager import (
    MultimodalEmbeddingCacheManager,
)
from dynamo.health_check import HEALTH_CHECK_KEY
from dynamo.llm.exceptions import HttpError, InvalidArgument
from dynamo.vllm.health_check import VllmPrefillHealthCheckPayload
from dynamo.vllm.multimodal_utils.protocol import (
    PatchedTokensPrompt,
    vLLMMultimodalRequest,
)
from dynamo.vllm.multimodal_utils.request_processor import (
    PreparedMultimodalInput,
    VllmMultimodalRequestProcessor,
)

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.gpu_0,
    pytest.mark.multimodal,
]


def test_rl_weight_world_size_accepts_tensor_parallel_topology():
    parallel_config = SimpleNamespace(
        data_parallel_size=1,
        distributed_executor_backend="mp",
        world_size=4,
    )

    assert mod.resolve_rl_weight_world_size(parallel_config) == 4


@pytest.mark.parametrize(
    "parallel_config",
    [
        SimpleNamespace(
            data_parallel_size=2,
            distributed_executor_backend="mp",
            world_size=4,
        ),
        SimpleNamespace(
            data_parallel_size=1,
            distributed_executor_backend="external_launcher",
            world_size=4,
        ),
    ],
)
def test_rl_weight_world_size_rejects_unsupported_topologies(parallel_config):
    with pytest.raises(ValueError, match="data parallelism and external launcher"):
        mod.resolve_rl_weight_world_size(parallel_config)


def test_native_generate_cache_salt_applies_to_prefill_prompt():
    request = {
        "extra_args": {"vllm_tito": {"cache_salt": "policy-7"}},
    }
    prompt = {"prompt_token_ids": [1, 2, 3]}

    mod._apply_nvext_cache_salt(request, prompt)

    assert prompt["cache_salt"] == "dynamo-cache-salt:policy-7"


# ── Helpers ──────────────────────────────────────────────────────────


def _make_config(
    model: str = "test-model",
    enable_multimodal: bool = True,
    multimodal_embedding_cache_capacity_gb: float = 0,
    disaggregation_mode: str | None = None,
) -> MagicMock:
    """Create a mock Config with the fields used by MultimodalPDWorkerHandler."""
    from dynamo.vllm.constants import DisaggregationMode, EmbeddingTransferMode

    config = MagicMock()
    config.model = model
    if disaggregation_mode is not None:
        config.disaggregation_mode = getattr(DisaggregationMode, disaggregation_mode)
    else:
        config.disaggregation_mode = DisaggregationMode.AGGREGATED
    # NIXL_WRITE / NIXL_READ modes require GPU, the tests may run in CPU-only environments,
    # so set to LOCAL mode.
    config.embedding_transfer_mode = EmbeddingTransferMode.LOCAL
    config.enable_multimodal = enable_multimodal
    config.enable_rl = False
    config.artifact_router_profile = None
    config.multimodal_embedding_cache_capacity_gb = (
        multimodal_embedding_cache_capacity_gb
    )
    config.engine_args.create_model_config.return_value.get_diff_sampling_param.return_value = (
        {}
    )
    return config


def _make_handler(
    config: MagicMock | None = None,
    encode_worker_client: MagicMock | None = None,
    decode_worker_client: MagicMock | None = None,
) -> mod.DecodeWorkerHandler:
    """Construct a handler with BaseWorkerHandler.__init__ bypassed."""
    if config is None:
        config = _make_config()
    model_config = MagicMock(enable_prompt_embeds=True)
    with patch.object(mod.BaseWorkerHandler, "__init__", return_value=None):
        handler = mod.DecodeWorkerHandler(
            runtime=MagicMock(),
            config=config,
            engine=MagicMock(),
            default_sampling_params={},
            model_config=model_config,
            encode_worker_client=encode_worker_client,
        )
    handler.model_config = model_config
    handler._multimodal_request_processor = VllmMultimodalRequestProcessor(
        model=config.model,
        enable_multimodal=config.enable_multimodal,
        use_unified_vision_chunk=False,
    )
    handler._weight_version = mod._WEIGHT_VERSION_UNDECLARED
    handler.shutdown_event = None
    return handler


def _make_raw_frontend_request(image_urls: list[str] | None = None) -> dict:
    """Build a raw dict that mimics what the Rust frontend sends."""
    mm_data = None
    if image_urls:
        mm_data = {
            "image_url": [{"Url": url} for url in image_urls],
        }
    return {
        "token_ids": [1, 2, 3],
        "multi_modal_data": mm_data,
        "sampling_options": {},
        "stop_conditions": {},
        "output_options": {},
    }


def _make_vllm_request(request_id: str = "req-1") -> vLLMMultimodalRequest:
    """Build a minimal vLLMMultimodalRequest."""
    from vllm.sampling_params import SamplingParams

    return vLLMMultimodalRequest(
        engine_prompt=PatchedTokensPrompt(prompt_token_ids=[1, 2, 3]),
        sampling_params=SamplingParams(),
        request_id=request_id,
        multimodal_inputs=[],
    )


def _make_engine_response(request_id: str = "req-1", finished: bool = True):
    """Create a mock engine response with the fields _format_engine_output needs."""
    resp = MagicMock()
    resp.request_id = request_id
    resp.prompt = "test"
    resp.prompt_token_ids = [1, 2, 3]
    resp.prompt_logprobs = None
    resp.outputs = []
    resp.finished = finished
    resp.metrics = None
    resp.kv_transfer_params = {"do_remote_decode": False}
    return resp


@pytest.mark.parametrize(
    ("disaggregation_mode", "expected_worker_type"),
    [
        (None, mod.WorkerType.Aggregated),
        ("PREFILL", mod.WorkerType.Prefill),
        ("DECODE", mod.WorkerType.Decode),
    ],
)
def test_lora_discovery_publishes_engine_generate_capability(
    disaggregation_mode, expected_worker_type
):
    config = _make_config(disaggregation_mode=disaggregation_mode)
    handler = _make_handler(config)
    handler.config = config
    handler.generate_endpoint = MagicMock()
    handler.dp_range = (0, 1)
    handler.model_max_len = 4096
    handler.config.route_to_encoder = False
    handler.config.engine_args.max_loras = 2
    handler.engine_client = SimpleNamespace(
        vllm_config=SimpleNamespace(
            lora_config=SimpleNamespace(enable_tower_connector_lora=True),
            structured_outputs_config=SimpleNamespace(
                backend="auto", reasoning_parser="qwen3", enable_in_reasoning=False
            ),
        )
    )
    runtime_config = MagicMock()

    with (
        patch.object(mod, "ModelRuntimeConfig", return_value=runtime_config),
        patch.object(mod, "apply_data_parallel_runtime_config"),
        patch.object(mod, "publish_kv_hint_capabilities"),
        patch.object(mod, "publish_vllm_token_budget"),
        patch.object(mod, "state_agent_settings", return_value=None),
        patch.object(mod, "get_configured_kv_event_block_size", return_value=16),
        patch.object(
            mod,
            "publish_engine_generate_capability",
            create=True,
            return_value=True,
        ) as publish_generate,
        patch.object(mod, "register_model", new=AsyncMock()) as register_model,
    ):
        asyncio.run(handler._register_lora_discovery("adapter-v1", 42))

    runtime_config.set_engine_specific.assert_any_call(
        "vllm_structured_output_backend", '"auto"'
    )
    runtime_config.set_engine_specific.assert_any_call(
        "vllm_structural_tag_format_supported", "true"
    )
    runtime_config.set_engine_specific.assert_any_call(
        "tool_call_structural_tag_excludes_reasoning", "true"
    )

    if expected_worker_type == mod.WorkerType.Prefill:
        publish_generate.assert_not_called()
    else:
        publish_generate.assert_called_once()
        (
            runtime_arg,
            input_arg,
            model_type_arg,
            worker_arg,
            tower_lora_arg,
        ) = publish_generate.call_args.args
        assert runtime_arg is runtime_config
        assert input_arg == mod.ModelInput.Tokens
        assert model_type_arg.supports_chat()
        assert worker_arg == expected_worker_type
        assert tower_lora_arg is True
    assert register_model.await_args.kwargs["runtime_config"] is runtime_config


@pytest.mark.asyncio
async def test_clear_kv_blocks_resets_vllm_external_cache():
    handler = _make_handler()
    handler.engine_client = SimpleNamespace(
        reset_prefix_cache=AsyncMock(return_value=True)
    )

    chunks = [chunk async for chunk in handler.clear_kv_blocks()]

    assert chunks == [{"status": "success", "message": "KV cache cleared"}]
    handler.engine_client.reset_prefix_cache.assert_awaited_once_with(
        reset_connector=True
    )


@pytest.mark.asyncio
async def test_clear_kv_blocks_reports_reset_failure():
    handler = _make_handler()
    handler.engine_client = SimpleNamespace(
        reset_prefix_cache=AsyncMock(return_value=False)
    )

    chunks = [chunk async for chunk in handler.clear_kv_blocks()]

    assert chunks == [{"status": "error", "message": "KV cache reset failed"}]
    handler.engine_client.reset_prefix_cache.assert_awaited_once_with(
        reset_connector=True
    )


class TestReasoningParserForwarding:
    def test_request_reasoning_metadata_reads_extra_args(self):
        request = {
            "extra_args": {
                "reasoning_ended": False,
                "reasoning_parser_kwargs": {
                    "chat_template_kwargs": {"reasoning_effort": "high"}
                },
            }
        }

        assert mod._request_reasoning_metadata(request) == (
            False,
            {"chat_template_kwargs": {"reasoning_effort": "high"}},
        )

    @pytest.mark.asyncio
    async def test_generate_tokens_forwards_reasoning_parser_metadata(self):
        from vllm.sampling_params import SamplingParams

        handler = _make_handler()
        calls = {}

        async def fake_generate(
            prompt,
            sampling_params,
            request_id,
            *,
            lora_request=None,
            data_parallel_rank=None,
            trace_headers=None,
            priority=0,
            session_id=None,
            reasoning_ended=None,
            reasoning_parser_kwargs=None,
        ):
            calls["reasoning_ended"] = reasoning_ended
            calls["reasoning_parser_kwargs"] = reasoning_parser_kwargs
            if False:
                yield None

        handler.engine_client = MagicMock()
        handler.engine_client.generate = fake_generate

        chunks = []
        async for chunk in handler.generate_tokens(
            PatchedTokensPrompt(prompt_token_ids=[1]),
            SamplingParams(max_tokens=1),
            "req-1",
            reasoning_ended=False,
            reasoning_parser_kwargs={
                "chat_template_kwargs": {"reasoning_effort": "high"}
            },
        ):
            chunks.append(chunk)

        assert chunks == []
        assert calls == {
            "reasoning_ended": False,
            "reasoning_parser_kwargs": {
                "chat_template_kwargs": {"reasoning_effort": "high"}
            },
        }

    @pytest.mark.asyncio
    async def test_generate_tokens_emits_routed_experts_on_final_chunk(self):
        from vllm.sampling_params import SamplingParams

        handler = _make_handler()
        handler._extract_logprobs = MagicMock(return_value=(None, None))

        routed_experts = np.array([[[1]], [[2]]], dtype=np.int16)

        async def fake_generate(*args, **kwargs):
            yield SimpleNamespace(
                outputs=[
                    SimpleNamespace(
                        index=0,
                        token_ids=[11],
                        routed_experts=None,
                        finish_reason=None,
                        stop_reason=None,
                    )
                ],
                prompt_token_ids=[1, 2],
                prompt_logprobs=None,
                num_cached_tokens=None,
            )
            # DELTA output_kind: each chunk carries only its own new token(s),
            # and generate_tokens passes output.token_ids through verbatim — so
            # the second chunk is the delta [12], not the cumulative [11, 12].
            yield SimpleNamespace(
                outputs=[
                    SimpleNamespace(
                        index=0,
                        token_ids=[12],
                        routed_experts=routed_experts,
                        finish_reason="stop",
                        stop_reason=None,
                    )
                ],
                prompt_token_ids=[1, 2],
                prompt_logprobs=None,
                num_cached_tokens=None,
            )

        handler.engine_client = MagicMock()
        handler.engine_client.generate = fake_generate

        chunks = []
        async for chunk in handler.generate_tokens(
            PatchedTokensPrompt(prompt_token_ids=[1]),
            SamplingParams(max_tokens=2),
            "req-1",
        ):
            chunks.append(chunk)

        assert [chunk["token_ids"] for chunk in chunks] == [[11], [12]]
        # routed_experts must ride engine_data (where the Rust postprocessor's
        # build_response_nvext reads it from), not disaggregated_params. It is
        # only emitted on the final chunk.
        assert "engine_data" not in chunks[0]
        assert "disaggregated_params" not in chunks[1]
        routed = chunks[1]["engine_data"]["routed_experts"]
        assert routed["shape"] == [2, 1, 1]
        assert routed["dtype"] == "int16"
        # start defaults to 0 when routed_experts_prompt_start is unset.
        assert routed["start"] == 0
        decoded = np.frombuffer(
            base64.b64decode(routed["data"]), dtype=np.dtype(routed["dtype"])
        )
        np.testing.assert_array_equal(decoded, routed_experts.reshape(-1))

    @pytest.mark.asyncio
    async def test_generate_tokens_emits_sampling_mask_only_on_final_chunk(self):
        from vllm.sampling_params import SamplingParams

        handler = _make_handler()
        handler._extract_logprobs = MagicMock(return_value=(None, None))

        async def fake_generate(*args, **kwargs):
            yield SimpleNamespace(
                outputs=[
                    SimpleNamespace(
                        index=0,
                        token_ids=[11],
                        routed_experts=None,
                        sampling_mask=None,
                        finish_reason=None,
                        stop_reason=None,
                    )
                ],
                prompt_token_ids=[1, 2],
                prompt_logprobs=None,
                num_cached_tokens=None,
            )
            yield SimpleNamespace(
                outputs=[
                    SimpleNamespace(
                        index=0,
                        token_ids=[12],
                        routed_experts=None,
                        sampling_mask=SimpleNamespace(token_ids=[[11, 21], [12, 22]]),
                        finish_reason="stop",
                        stop_reason=None,
                    )
                ],
                prompt_token_ids=[1, 2],
                prompt_logprobs=None,
                num_cached_tokens=None,
            )

        handler.engine_client = MagicMock()
        handler.engine_client.generate = fake_generate

        chunks = []
        async for chunk in handler.generate_tokens(
            PatchedTokensPrompt(prompt_token_ids=[1]),
            SamplingParams(max_tokens=2),
            "req-mask",
        ):
            chunks.append(chunk)

        assert "engine_data" not in chunks[0]
        assert chunks[1]["engine_data"]["sampling_mask"] == [[11, 21], [12, 22]]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("report_kv_cache_hit", [True, False])
    async def test_generate_tokens_emits_final_kv_transfer_params(
        self, report_kv_cache_hit
    ):
        from vllm.sampling_params import SamplingParams

        handler = _make_handler()
        handler._extract_logprobs = MagicMock(return_value=(None, None))

        async def fake_generate(*args, **kwargs):
            yield SimpleNamespace(
                outputs=[
                    SimpleNamespace(
                        index=0,
                        token_ids=[11],
                        finish_reason="stop",
                        stop_reason=None,
                    )
                ],
                prompt_token_ids=[1, 2],
                prompt_logprobs=None,
                num_cached_tokens=1,
                kv_transfer_params={"connector": "nixl"},
            )

        handler.engine_client = MagicMock()
        handler.engine_client.generate = fake_generate

        chunks = [
            chunk
            async for chunk in handler.generate_tokens(
                PatchedTokensPrompt(prompt_token_ids=[1]),
                SamplingParams(max_tokens=1),
                "req-kv",
                report_kv_cache_hit=report_kv_cache_hit,
            )
        ]

        engine_data = chunks[-1]["engine_data"]
        assert engine_data["kv_transfer_params"] == {"connector": "nixl"}
        if report_kv_cache_hit:
            assert engine_data["kv_cache_hit"] == {
                "prompt_tokens": 2,
                "reused_tokens": 1,
            }
        else:
            assert "kv_cache_hit" not in engine_data

    @pytest.mark.asyncio
    async def test_generate_tokens_omits_cache_hit_for_parallel_samples(self):
        """No n > 1 sample's cached count reliably measures prior reuse."""
        from vllm.sampling_params import SamplingParams

        handler = _make_handler()
        handler._extract_logprobs = MagicMock(return_value=(None, None))

        async def fake_generate(*args, **kwargs):
            # Sample 1 finishes first, with a count inflated by sample 0.
            for index, cached in ((1, 2), (0, 0)):
                yield SimpleNamespace(
                    outputs=[
                        SimpleNamespace(
                            index=index,
                            token_ids=[11],
                            finish_reason="stop",
                            stop_reason=None,
                        )
                    ],
                    prompt_token_ids=[1, 2],
                    prompt_logprobs=None,
                    num_cached_tokens=cached,
                )

        handler.engine_client = MagicMock()
        handler.engine_client.generate = fake_generate

        chunks = [
            chunk
            async for chunk in handler.generate_tokens(
                PatchedTokensPrompt(prompt_token_ids=[1, 2]),
                SamplingParams(n=2, max_tokens=1),
                "req-n2",
            )
        ]

        reports = {
            chunk["index"]: chunk.get("engine_data", {}).get("kv_cache_hit")
            for chunk in chunks
        }
        assert reports == {1: None, 0: None}

    @pytest.mark.asyncio
    async def test_generate_tokens_rejects_sampling_mask_length_mismatch(self):
        from vllm.sampling_params import SamplingParams

        handler = _make_handler()
        handler._extract_logprobs = MagicMock(return_value=(None, None))

        async def fake_generate(*args, **kwargs):
            yield SimpleNamespace(
                outputs=[
                    SimpleNamespace(
                        index=0,
                        token_ids=[11, 12],
                        routed_experts=None,
                        sampling_mask=SimpleNamespace(token_ids=[[11]]),
                        finish_reason="stop",
                        stop_reason=None,
                    )
                ],
                prompt_token_ids=[1, 2],
                prompt_logprobs=None,
                num_cached_tokens=None,
            )

        handler.engine_client = MagicMock()
        handler.engine_client.generate = fake_generate

        with pytest.raises(ValueError, match="sampling mask"):
            async for _ in handler.generate_tokens(
                PatchedTokensPrompt(prompt_token_ids=[1]),
                SamplingParams(max_tokens=2),
                "req-mask",
            ):
                pass

    async def test_generate_tokens_routed_experts_start_echoes_prompt_start(self):
        """routed_experts.start echoes SamplingParams.routed_experts_prompt_start
        (the offset vLLM trimmed) so the RL consumer can align the completion."""
        from vllm.sampling_params import SamplingParams

        # routed_experts_prompt_start is an RL-patch field; set it post-construct
        # so the test runs against stock vLLM too (the worker reads it via
        # getattr, defaulting to 0 when absent).
        sampling_params = SamplingParams(max_tokens=1)
        try:
            sampling_params.routed_experts_prompt_start = 5
        except (AttributeError, TypeError):
            pytest.skip("installed vLLM has no routed_experts_prompt_start support")

        handler = _make_handler()
        handler._extract_logprobs = MagicMock(return_value=(None, None))
        routed_experts = np.array([[[3]], [[4]]], dtype=np.int16)

        # Prompt longer than the requested start, so the echoed offset is not
        # clamped to the prompt length.
        prompt_token_ids = [1, 2, 3, 4, 5, 6]

        async def fake_generate(*args, **kwargs):
            yield SimpleNamespace(
                outputs=[
                    SimpleNamespace(
                        index=0,
                        token_ids=[12],
                        routed_experts=routed_experts,
                        finish_reason="stop",
                        stop_reason=None,
                    )
                ],
                prompt_token_ids=prompt_token_ids,
                prompt_logprobs=None,
                num_cached_tokens=None,
            )

        handler.engine_client = MagicMock()
        handler.engine_client.generate = fake_generate

        chunks = []
        async for chunk in handler.generate_tokens(
            PatchedTokensPrompt(prompt_token_ids=prompt_token_ids),
            sampling_params,
            "req-2",
        ):
            chunks.append(chunk)

        assert chunks[-1]["engine_data"]["routed_experts"]["start"] == 5

    @pytest.mark.asyncio
    async def test_generate_tokens_routed_experts_start_clamped_to_prompt_len(self):
        """An out-of-range routed_experts_prompt_start is clamped to the prompt
        length (vLLM clamps the returned rows the same way)."""
        from vllm.sampling_params import SamplingParams

        sampling_params = SamplingParams(max_tokens=1)
        try:
            sampling_params.routed_experts_prompt_start = 99
        except (AttributeError, TypeError):
            pytest.skip("installed vLLM has no routed_experts_prompt_start support")

        handler = _make_handler()
        handler._extract_logprobs = MagicMock(return_value=(None, None))
        routed_experts = np.array([[[3]], [[4]]], dtype=np.int16)

        async def fake_generate(*args, **kwargs):
            yield SimpleNamespace(
                outputs=[
                    SimpleNamespace(
                        index=0,
                        token_ids=[12],
                        routed_experts=routed_experts,
                        finish_reason="stop",
                        stop_reason=None,
                    )
                ],
                prompt_token_ids=[1, 2, 3],
                prompt_logprobs=None,
                num_cached_tokens=None,
            )

        handler.engine_client = MagicMock()
        handler.engine_client.generate = fake_generate

        chunks = []
        async for chunk in handler.generate_tokens(
            PatchedTokensPrompt(prompt_token_ids=[1, 2, 3]),
            sampling_params,
            "req-3",
        ):
            chunks.append(chunk)

        # start=99 clamped to prompt_len=3
        assert chunks[-1]["engine_data"]["routed_experts"]["start"] == 3


# ── Tests ────────────────────────────────────────────────────────────


@pytest.mark.skip(reason="Need to revisit tests, see comment at top of the file")
class TestInit:
    def test_embedding_cache_created_when_capacity_set(self):
        capacity_gb = 0.1
        handler = _make_handler(
            config=_make_config(multimodal_embedding_cache_capacity_gb=capacity_gb)
        )
        assert isinstance(
            handler.embedding_cache_manager, MultimodalEmbeddingCacheManager
        )
        expected_bytes = int(capacity_gb * 1024**3)
        assert handler.embedding_cache_manager._capacity_bytes == expected_bytes


@pytest.mark.skip(reason="Need to revisit tests, see comment at top of the file")
class TestParseFrontendRequest:
    def test_extracts_token_ids_and_sampling_params(self):
        """Parses token_ids and sampling_params from raw frontend dict."""
        handler = _make_handler()
        handler.default_sampling_params = {}

        raw = _make_raw_frontend_request()
        request, image_urls = handler._parse_frontend_request(raw)

        assert request.engine_prompt["prompt_token_ids"] == [1, 2, 3]
        assert image_urls == []

    def test_extracts_image_urls(self):
        """Extracts image URLs from multi_modal_data."""
        handler = _make_handler()
        handler.default_sampling_params = {}

        raw = _make_raw_frontend_request(image_urls=["http://a.png", "http://b.png"])
        request, image_urls = handler._parse_frontend_request(raw)

        assert image_urls == ["http://a.png", "http://b.png"]


@pytest.mark.skip(reason="Need to revisit tests, see comment at top of the file")
class TestGenerateAgg:
    @pytest.mark.asyncio
    async def test_streams_serialized_responses(self):
        """_generate_agg yields dicts formatted by _format_engine_output."""
        handler = _make_handler()
        request = _make_vllm_request()
        engine_resp = _make_engine_response()

        output = MagicMock()
        output.token_ids = [10, 11]
        output.finish_reason = "stop"
        output.stop_reason = None
        engine_resp.outputs = [output]

        async def fake_generate(**kwargs):
            yield engine_resp

        handler.engine_client = MagicMock()
        handler.engine_client.generate = fake_generate

        chunks = []
        async for chunk in handler._generate_agg(request, {"image": []}):
            chunks.append(chunk)

        assert len(chunks) == 1
        assert chunks[0]["token_ids"] == [10, 11]
        assert chunks[0]["finish_reason"] == "stop"


@pytest.mark.skip(reason="Need to revisit tests, see comment at top of the file")
class TestGenerateDisagg:
    @pytest.mark.asyncio
    async def test_prefills_then_forwards_to_decode(self):
        """_generate_disagg prefills locally, then round-robins to decode worker."""
        config = _make_config(model="test-model", disaggregation_mode="PREFILL")
        decode_client = MagicMock()
        handler = _make_handler(config=config, decode_worker_client=decode_client)
        handler.engine_client = MagicMock()

        prefill_resp = _make_engine_response()
        prefill_resp.kv_transfer_params = {"block_ids": [0, 1]}

        async def fake_generate(**kwargs):
            yield prefill_resp

        handler.engine_client.generate = fake_generate

        decode_json = json.dumps(
            {
                "request_id": "req-1",
                "prompt": "test",
                "prompt_token_ids": [1, 2, 3],
                "outputs": [
                    {
                        "index": 0,
                        "text": "",
                        "token_ids": [42],
                        "cumulative_logprob": None,
                        "logprobs": None,
                        "finish_reason": "stop",
                        "stop_reason": None,
                    }
                ],
                "finished": True,
                "kv_transfer_params": {"block_ids": [0, 1]},
            }
        )
        decode_resp = MagicMock()
        decode_resp.data.return_value = decode_json

        async def fake_round_robin(payload, context=None):
            async def _stream():
                yield decode_resp

            return _stream()

        decode_client.round_robin = fake_round_robin

        request = _make_vllm_request()
        chunks = []
        async for chunk in handler._generate_disagg(request, {"image": []}):
            chunks.append(chunk)

        assert len(chunks) == 1
        assert isinstance(chunks[0], dict)
        assert chunks[0]["token_ids"] == [42]
        assert chunks[0]["finish_reason"] == "stop"


# ── Decode worker multimodal branching tests ───────────────────────


def _make_decode_handler(
    model: str = "test-model",
    disaggregation_mode: str = "DECODE",
) -> mod.DecodeWorkerHandler:
    """Construct a DecodeWorkerHandler with mocked internals."""
    config = _make_config(model=model, disaggregation_mode=disaggregation_mode)
    model_config = MagicMock(enable_prompt_embeds=True)
    with patch.object(mod.BaseWorkerHandler, "__init__", return_value=None):
        handler = mod.DecodeWorkerHandler(
            runtime=MagicMock(),
            config=config,
            engine=MagicMock(),
            default_sampling_params={},
            model_config=model_config,
        )
    handler.config = config
    handler.model_config = model_config
    handler.model_max_len = 4096
    handler.default_sampling_params = {}
    handler.kv_event_publisher = None
    handler.otel_tracing_enabled = False
    handler.input_param_manager = MagicMock()
    handler.input_param_manager.get_extra_params.return_value = {}
    handler._multimodal_request_processor = VllmMultimodalRequestProcessor(
        model=model,
        enable_multimodal=True,
        use_unified_vision_chunk=False,
    )
    # Real BaseWorkerHandler.__init__ (patched out above) sets this; the
    # aggregated branch in _generate_token_mode reads it, so mirror the default.
    handler._custom_encoder = None
    handler.shutdown_event = None
    return handler


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("input_ids", "engine_ids", "opted_in", "first_chunk_only"),
    [
        ([1, 99, 2], [1, 99, 99, 99, 2], True, False),
        ([1, 99, 2], [1, 99, 99, 99, 2], True, True),
        ([1, 99, 99, 99, 2], [1, 99, 99, 99, 2], True, False),
        ([1, 99, 2], [1, 99, 99, 99, 2], False, False),
    ],
    ids=["engine-expands", "first-chunk-prompt", "already-expanded", "opt-out"],
)
async def test_engine_data_uses_effective_engine_prompt(
    input_ids, engine_ids, opted_in, first_chunk_only
):
    handler = _make_decode_handler(disaggregation_mode="AGGREGATED")
    request = {
        "token_ids": input_ids,
        "sampling_options": {},
        "stop_conditions": {"max_tokens": 2},
        "output_options": {"logprobs": 1},
    }
    if opted_in:
        request["nvext"] = {"extra_fields": ["engine_data"]}
    handler._multimodal_request_processor.prepare_input = AsyncMock(
        return_value=PreparedMultimodalInput(
            request=request, multi_modal_data=None, mm_processor_kwargs=None
        )
    )
    handler._build_prompt_from_request = MagicMock(
        return_value=PatchedTokensPrompt(prompt_token_ids=input_ids)
    )
    handler._resolve_lora_request = MagicMock(return_value=None)
    handler._abort_monitor = MagicMock(return_value=nullcontext())

    async def fake_generate(*args, **kwargs):
        for i, token in enumerate([11, 12]):
            yield RequestOutput(
                request_id="req-engine-prompt",
                prompt=None,
                prompt_token_ids=None if first_chunk_only and i else engine_ids,
                prompt_logprobs=None,
                outputs=[
                    CompletionOutput(
                        index=0,
                        text="",
                        token_ids=[token],
                        cumulative_logprob=None,
                        logprobs=[{token: Logprob(logprob=-0.1 * (i + 1))}],
                        finish_reason="stop" if i else None,
                        stop_reason=None,
                    )
                ],
                finished=bool(i),
            )

    handler.engine_client = SimpleNamespace(generate=fake_generate, tokenizer=None)
    chunks = [
        chunk
        async for chunk in handler._generate_token_mode(
            request, MagicMock(), "req-engine-prompt"
        )
    ]
    assert [chunk["token_ids"] for chunk in chunks] == [[11], [12]]
    assert "engine_data" not in chunks[0]
    if opted_in:
        metadata = chunks[-1]["engine_data"]
        assert metadata["prompt_token_ids"] == engine_ids
        assert metadata["completion_token_ids"] == [11, 12]
        assert metadata["completion_logprobs"] == pytest.approx([-0.1, -0.2])
    else:
        assert "engine_data" not in chunks[-1]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "shutting_down", [True, False], ids=["planned-shutdown", "engine-crash"]
)
async def test_engine_dead_exits_worker_only_outside_planned_shutdown(
    monkeypatch, shutting_down
):
    # A health-check canary can reach a dead engine while a SIGTERM shutdown is
    # tearing it down; that must not exit the worker with code 1 (DYN-6108).
    handler = _make_decode_handler(disaggregation_mode="AGGREGATED")
    handler.runtime = MagicMock()
    handler.shutdown_event = asyncio.Event()
    if shutting_down:
        handler.shutdown_event.set()
    request = {
        "token_ids": [1, 2],
        "sampling_options": {},
        "stop_conditions": {"max_tokens": 2},
    }
    handler._multimodal_request_processor.prepare_input = AsyncMock(
        return_value=PreparedMultimodalInput(
            request=request, multi_modal_data=None, mm_processor_kwargs=None
        )
    )
    handler._build_prompt_from_request = MagicMock(
        return_value=PatchedTokensPrompt(prompt_token_ids=[1, 2])
    )
    handler._resolve_lora_request = MagicMock(return_value=None)
    handler._abort_monitor = MagicMock(return_value=nullcontext())

    async def dead_generate(*args, **kwargs):
        raise EngineDeadError("engine dead")
        yield

    handler.engine_client = SimpleNamespace(generate=dead_generate, tokenizer=None)
    exit_mock = MagicMock(side_effect=SystemExit(1))
    monkeypatch.setattr(mod.os, "_exit", exit_mock)

    expected = mod.EngineShutdown if shutting_down else SystemExit
    with pytest.raises(expected):
        async for _ in handler._generate_token_mode(
            request, MagicMock(), "req-engine-dead"
        ):
            pass

    if shutting_down:
        handler.runtime.shutdown.assert_not_called()
        exit_mock.assert_not_called()
    else:
        handler.runtime.shutdown.assert_called_once_with()
        exit_mock.assert_called_once_with(1)


@pytest.mark.asyncio
@pytest.mark.parametrize("image_kind", ["anonymous", "seed", "reuse"])
@pytest.mark.parametrize("rejected", [False, True])
async def test_tito_images_take_the_multimodal_path(rejected, image_kind):
    uuid_only = image_kind == "reuse"
    uses_sender_cache = image_kind != "anonymous"

    from vllm.multimodal.inputs import PlaceholderRange

    handler = _make_decode_handler(disaggregation_mode="AGGREGATED")
    # The rejected case renders only because max_tokens is omitted.
    tito = {"sampling_params": {}, "return_token_ids": not rejected}
    request = {
        "token_ids": [1, 99, 2],
        "multi_modal_data": {"image_url": [{"Url": "data:image/png;base64,AAAA"}]},
        "extra_args": {"vllm_tito": tito},
    }
    if image_kind == "seed":
        request["multi_modal_uuids"] = {"image_url": ["client-image"]}
    # A UUID-only slot has no data; vLLM resolves it from its sender cache.
    # The second image is also a sender-cache hit, the third is new.
    images = [None, "cached-image", "new-image"] if uuid_only else ["new-image"]
    prompt = {"multi_modal_data": {"image": images}}
    prepare_input = handler._multimodal_request_processor.prepare_input = AsyncMock(
        return_value=PreparedMultimodalInput(request, None, None, prompt)
    )
    placeholders = {"image": [PlaceholderRange(offset=1, length=3)]}
    rendered = {
        "type": "multimodal",
        "prompt_token_ids": [1, 7, 7, 7, 2],
        "mm_hashes": {
            "image": ["seen-hash", "cached-hash", "image-hash"][-len(images) :]
        },
        # Sender-cache hits carry no data.
        "mm_kwargs": {"image": [None, None, "new-data"][-len(images) :]},
        "mm_placeholders": placeholders,
    }
    renderer = SimpleNamespace(
        render_cmpl_async=AsyncMock(return_value=[rendered]),
        queue_mm_cache_invalidations=MagicMock(),
    )
    handler.engine_client = SimpleNamespace(
        vllm_config=SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=1),
            model_config=SimpleNamespace(
                max_model_len=16,
                is_encoder_decoder=False,
                generation_config="vllm",
                override_generation_config={},
            ),
        ),
        renderer=renderer,
    )
    handler._resolve_lora_request = MagicMock(return_value=None)
    handler._abort_monitor = MagicMock(return_value=nullcontext())
    seen_max_tokens = []

    async def generate_tokens(prompt, sampling_params, *args, **kwargs):
        seen_max_tokens.append(sampling_params.max_tokens)
        if rejected:
            # e.g. LoRA admission refused after the render.
            raise InvalidArgument("rejected before the engine")
        yield {"token_ids": [11]}
        yield {"token_ids": [12], "finish_reason": "stop"}

    handler.generate_tokens = generate_tokens
    gen = handler._generate_token_mode(request, MagicMock(), "r")

    # The default max_tokens counts the expanded image tokens: 16 - 5.
    if rejected:
        with pytest.raises(InvalidArgument):
            [c async for c in gen]
    else:
        chunks = [c async for c in gen]
    assert seen_max_tokens == [11]
    # A rejected request must not leave its images marked as sent in vLLM's
    # sender cache. Without a UUID-only image the render never writes to it.
    # With one, only the image this render sent is invalidated, so cached
    # images stay reusable by UUID.
    renderer.render_cmpl_async.assert_awaited_once_with(
        [prompt], skip_mm_cache=not uses_sender_cache
    )
    if rejected and uses_sender_cache:
        renderer.queue_mm_cache_invalidations.assert_called_once_with(["image-hash"])
    else:
        renderer.queue_mm_cache_invalidations.assert_not_called()
    if rejected:
        return

    # The token-only TITO prompt would drop the images.
    prepare_input.assert_awaited_once()
    expected = {"image": [{"offset": 1, "length": 3}]}
    assert chunks[0]["engine_data"]["mm_placeholders"] == expected
    assert "engine_data" not in chunks[1]


@pytest.mark.asyncio
@pytest.mark.timeout(5)
async def test_transferred_image_rejection_then_reuse(monkeypatch):
    import threading

    from vllm.multimodal.cache import LruKeyReplicatedSenderCache
    from vllm.multimodal.inputs import (
        MultiModalBatchedField,
        MultiModalFieldElem,
        MultiModalKwargsItem,
    )
    from vllm.renderers.base import BaseRenderer
    from vllm.v1.engine.input_processor import InputProcessor

    import dynamo.vllm.multimodal_utils.request_processor as processor_mod

    class Renderer(SimpleNamespace):
        queue_mm_cache_invalidations = BaseRenderer.queue_mm_cache_invalidations
        _drain_mm_cache_invalidations = BaseRenderer._drain_mm_cache_invalidations

    class Processor(SimpleNamespace):
        inject_into_mm_cache = InputProcessor.inject_into_mm_cache

    cache = LruKeyReplicatedSenderCache(
        SimpleNamespace(
            get_multimodal_config=lambda: SimpleNamespace(mm_processor_cache_gb=1)
        )
    )
    renderer = Renderer(
        mm_processor_cache=cache,
        _mm_cache_invalidation_lock=threading.Lock(),
        _pending_mm_cache_invalidations=set(),
        update_mm_cache_stats=MagicMock(),
    )
    handler = _make_decode_handler(disaggregation_mode="AGGREGATED")
    handler.engine_client = SimpleNamespace(renderer=renderer)
    processor = handler._multimodal_request_processor
    processor.engine_client = SimpleNamespace(
        renderer=renderer, input_processor=Processor(renderer=renderer)
    )

    def decode_item(_payload):
        return MultiModalKwargsItem(
            {
                "pixel_values": MultiModalFieldElem(
                    data=torch.ones(2), field=MultiModalBatchedField()
                )
            }
        )

    monkeypatch.setattr(processor_mod, "decode_mm_kwargs_item", decode_item)
    receiver = SimpleNamespace(
        receive=AsyncMock(return_value={"__pickled_kwargs_item__": [b"payload"]})
    )
    request = {"token_ids": [10, 11, 12], "stop_conditions": {"max_tokens": 2}}
    handler._resolve_lora_request = MagicMock(return_value=None)
    handler._abort_monitor = MagicMock(return_value=nullcontext())
    rejected = True

    async def generate_tokens(prompt, *_args, **_kwargs):
        if rejected:
            raise InvalidArgument("LoRA admission paused")
        assert prompt["mm_kwargs"]["image"][0] is not None
        yield {"token_ids": [11], "finish_reason": "stop"}

    handler.generate_tokens = generate_tokens
    for attempt in range(2):
        prompt = await processor._receive_mm_kwargs(
            {"mm_placeholders": [[1, 2]], "expanded_token_ids": [10, 11, 12]},
            "shm",
            receiver,
            SimpleNamespace(modality="image", mm_hashes=["image-hash"]),
        )
        processor.prepare_input = AsyncMock(
            return_value=PreparedMultimodalInput(request, None, None, prompt)
        )
        gen = handler._generate_token_mode(request, MagicMock(), f"transfer-{attempt}")
        if rejected:
            with pytest.raises(InvalidArgument, match="LoRA admission paused"):
                [chunk async for chunk in gen]
            assert "image-hash" in renderer._pending_mm_cache_invalidations
            rejected = False
        else:
            chunks = [chunk async for chunk in gen]
            assert chunks[-1]["finish_reason"] == "stop"
            assert not renderer._pending_mm_cache_invalidations


@pytest.mark.asyncio
@pytest.mark.timeout(5)
@pytest.mark.parametrize("return_token_ids", [False, True])
async def test_tito_client_uuid_seeds_later_uuid_only_request(return_token_ids):
    handler = _make_decode_handler(disaggregation_mode="AGGREGATED")
    sender = set()
    receiver = set()
    pending = set()

    async def render(prompts, *, skip_mm_cache):
        assert not skip_mm_cache
        sender.difference_update(pending)
        pending.clear()
        prompt = prompts[0]
        image = prompt["multi_modal_data"]["image"][0]
        if image is None:
            assert "client-image" in sender
        kwargs = None if "client-image" in sender else "image-data"
        sender.add("client-image")
        return [
            {
                "type": "multimodal",
                "prompt_token_ids": [1, 7, 7, 2],
                "mm_hashes": {"image": ["client-image"]},
                "mm_kwargs": {"image": [kwargs]},
                "mm_placeholders": {},
            }
        ]

    handler.engine_client = SimpleNamespace(
        renderer=SimpleNamespace(
            render_cmpl_async=render, queue_mm_cache_invalidations=pending.update
        ),
        vllm_config=SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=1),
            model_config=SimpleNamespace(
                max_model_len=16,
                is_encoder_decoder=False,
                generation_config="vllm",
                override_generation_config={},
            ),
        ),
    )
    handler._resolve_lora_request = MagicMock(return_value=None)
    handler._abort_monitor = MagicMock(return_value=nullcontext())

    async def generate_tokens(prompt, *_args, **_kwargs):
        if prompt["mm_kwargs"]["image"][0] is None:
            assert "client-image" in receiver
        receiver.add("client-image")
        yield {"token_ids": [11], "finish_reason": "stop"}

    handler.generate_tokens = generate_tokens
    for image in ["image-data", None]:
        request = {
            "token_ids": [1, 99, 2],
            "multi_modal_data": {"image_url": [{"Url": "data:image/png;base64,AAAA"}]},
            "multi_modal_uuids": {"image_url": ["client-image"]},
            "extra_args": {
                "vllm_tito": {
                    "sampling_params": {"max_tokens": 2} if return_token_ids else {},
                    "return_token_ids": return_token_ids,
                }
            },
        }
        prompt = {"multi_modal_data": {"image": [image]}}
        handler._multimodal_request_processor.prepare_input = AsyncMock(
            return_value=PreparedMultimodalInput(request, None, None, prompt)
        )
        chunks = [
            chunk
            async for chunk in handler._generate_token_mode(
                request, MagicMock(), "uuid-reuse"
            )
        ]
        assert chunks[-1]["finish_reason"] == "stop"
    assert receiver == sender == {"client-image"}
    assert not pending


@pytest.mark.asyncio
@pytest.mark.timeout(5)
@pytest.mark.parametrize("case", ["grammar_rejected", "engine_error"])
async def test_generate_engine_failure_status(case):
    """A structured-output grammar vLLM cannot compile is a client error (400),
    not a 500. Since vLLM 0.33, AsyncLLM.generate() raises it as
    VLLMValidationError; vLLM 0.31/0.32 dropped the reason and finished the
    request with a bare finish_reason="error". That bare "error" is now only
    vLLM's internal request failure (KV load, encoder cache, ...), which vLLM
    itself maps to 500, so it stays the terminal error chunk."""
    from vllm.exceptions import VLLMValidationError

    handler = _make_decode_handler(disaggregation_mode="AGGREGATED")
    handler.use_vllm_tokenizer = False
    handler._to_local_dp_rank = MagicMock(return_value=None)
    handler._resolve_lora_request = MagicMock(return_value=None)
    handler._abort_monitor = MagicMock(return_value=nullcontext())
    request = {
        "token_ids": [1, 2, 3],
        "sampling_options": {},
        "stop_conditions": {"max_tokens": 2},
        "output_options": {},
    }
    handler._multimodal_request_processor.prepare_input = AsyncMock(
        return_value=PreparedMultimodalInput(
            request=request, multi_modal_data=None, mm_processor_kwargs=None
        )
    )
    handler._build_prompt_from_request = MagicMock(
        return_value=PatchedTokensPrompt(prompt_token_ids=[1, 2, 3])
    )
    # The message vLLM 0.33's scheduler builds for a failed grammar compile.
    error = VLLMValidationError(
        "Invalid structured outputs: regex lookahead is not supported"
    )

    async def fake_generate(*args, **kwargs):
        if case == "grammar_rejected":
            raise error
        yield RequestOutput(
            request_id="req-engine-failure",
            prompt=None,
            prompt_token_ids=[1, 2, 3],
            prompt_logprobs=None,
            outputs=[
                CompletionOutput(
                    index=0,
                    text="",
                    token_ids=[],
                    cumulative_logprob=None,
                    logprobs=None,
                    finish_reason="error",
                    stop_reason=None,
                )
            ],
            finished=True,
        )

    handler.engine_client = SimpleNamespace(generate=fake_generate, tokenizer=None)
    generate = handler.generate(request, MagicMock())
    if case == "engine_error":
        chunks = [chunk async for chunk in generate]
        assert chunks[-1]["finish_reason"] == "error"
        return

    chunks = []
    # HttpError(400) today; InvalidArgument once the 400's reason is made public.
    with pytest.raises((HttpError, mod.InvalidArgument)) as exc_info:
        async for chunk in generate:
            chunks.append(chunk)
    assert getattr(exc_info.value, "code", 400) == 400
    assert str(error) in str(exc_info.value)
    assert exc_info.value.__cause__ is error
    assert chunks == []


@pytest.mark.asyncio
async def test_generate_captures_artifact_without_emitting_raw_routes(monkeypatch):
    from dynamo.artifacts.vllm import capture as artifact_capture
    from dynamo.artifacts.vllm.format import decode_generation_artifact

    handler = _make_decode_handler(disaggregation_mode="AGGREGATED")
    handler.use_vllm_tokenizer = False
    handler.artifact_router_profile = ((3, 8, 2),)
    handler.config.engine_args.enable_return_routed_experts = True
    handler.engine_args = handler.config.engine_args
    handler._to_local_dp_rank = MagicMock(return_value=None)
    handler._resolve_lora_request = MagicMock(return_value=None)
    handler._extract_logprobs = MagicMock(return_value=(None, None))
    handler._abort_monitor = MagicMock(return_value=nullcontext())
    request = {
        "model": "test-model",
        "token_ids": [10, 11],
        "sampling_options": {},
        "stop_conditions": {"max_tokens": 1},
        "output_options": {},
        "extra_args": {
            "nvext": {
                "metadata_upload": {
                    "kind": "generation_artifact",
                    "mode": "inline_base64",
                    "contents": ["moe_routes", "selected_logprobs"],
                }
            }
        },
    }
    handler._multimodal_request_processor.prepare_input = AsyncMock(
        return_value=PreparedMultimodalInput(
            request=request, multi_modal_data=None, mm_processor_kwargs=None
        )
    )
    handler._build_prompt_from_request = MagicMock(
        return_value=PatchedTokensPrompt(prompt_token_ids=[10, 11])
    )
    routed = np.asarray([[[1, 2]], [[3, 4]]], dtype=np.int64)
    observed = {}

    async def fake_generate(*args, **kwargs):
        observed["logprobs"] = args[1].logprobs
        yield SimpleNamespace(
            prompt_token_ids=[10, 11],
            prompt_logprobs=None,
            num_cached_tokens=None,
            outputs=[
                SimpleNamespace(
                    index=0,
                    token_ids=[12],
                    logprobs=[{12: Logprob(logprob=-0.2)}],
                    routed_experts=routed,
                    finish_reason="stop",
                    stop_reason=None,
                )
            ],
        )

    handler.engine_client = SimpleNamespace(generate=fake_generate, tokenizer=None)
    context = MagicMock()
    context.id.return_value = "artifact-request"
    chunks = [chunk async for chunk in handler.generate(request, context)]

    assert len(chunks) == 1
    assert observed["logprobs"] == 1
    assert chunks[0]["token_ids"] == [12]
    assert "routed_experts" not in chunks[0].get("engine_data", {})
    artifact = chunks[0]["engine_data"]["metadata_upload"]
    assert artifact["kind"] == "generation_artifact"
    assert artifact["mode"] == "inline_base64"
    choice = decode_generation_artifact(
        base64.b64decode(artifact["data_base64"])
    ).choices[0]
    assert choice.sequence_token_ids.as_array().tolist() == [10, 11, 12]
    assert {type(component).__name__ for component in choice.components} == {
        "MoeRoutes",
        "SelectedLogprobs",
    }

    monkeypatch.setattr(
        artifact_capture,
        "process_capture_budget",
        lambda: artifact_capture.CaptureBudget(1),
    )
    with pytest.raises(mod.WorkerOverloaded, match="capture capacity"):
        async for _ in handler.generate(request, context):
            pass


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "engine_finish_reason",
        "expected_finish_reason",
        "should_submit",
        "submit_error",
        "client_logprobs",
    ),
    [
        ("abort", "cancelled", False, None, None),
        ("error: engine failed", "error: engine failed", False, None, None),
        ("stop", "stop", True, None, None),
        ("stop", "stop", True, sqlite3.OperationalError("database is locked"), None),
        ("stop", "stop", True, None, 1025),
    ],
)
async def test_artifact_terminal_delivery_only_on_success(
    monkeypatch,
    engine_finish_reason,
    expected_finish_reason,
    should_submit,
    submit_error,
    client_logprobs,
):
    from dynamo.artifacts.vllm import capture as artifact_capture

    handler = _make_decode_handler(disaggregation_mode="AGGREGATED")
    handler.use_vllm_tokenizer = False
    handler.artifact_router_profile = ()
    handler.engine_args = handler.config.engine_args
    handler._to_local_dp_rank = MagicMock(return_value=None)
    handler._resolve_lora_request = MagicMock(return_value=None)
    handler._extract_logprobs = MagicMock(return_value=(None, None))
    handler._abort_monitor = MagicMock(return_value=nullcontext())
    request = {
        "model": "test-model",
        "token_ids": [10, 11],
        "sampling_options": {},
        "stop_conditions": {"max_tokens": 2},
        "output_options": (
            {"logprobs": client_logprobs} if client_logprobs is not None else {}
        ),
        "extra_args": {
            "nvext": {
                "metadata_upload": {
                    "kind": "generation_artifact",
                    "mode": "object_store",
                    "contents": [],
                    "destination": {"url": "https://example.invalid/upload"},
                }
            }
        },
    }
    handler._multimodal_request_processor.prepare_input = AsyncMock(
        return_value=PreparedMultimodalInput(
            request=request, multi_modal_data=None, mm_processor_kwargs=None
        )
    )
    handler._build_prompt_from_request = MagicMock(
        return_value=PatchedTokensPrompt(prompt_token_ids=[10, 11])
    )
    receipt = {
        "kind": "generation_artifact",
        "mode": "object_store",
        "format": "generation_artifact_v1",
        "contents": [],
        "state": "pending",
        "operation_id": "test-operation",
    }
    runtime = SimpleNamespace(
        validate=MagicMock(), submit=AsyncMock(return_value=receipt)
    )
    if submit_error is not None:
        runtime.submit.side_effect = submit_error
    budget = artifact_capture.CaptureBudget(1 << 20)
    monkeypatch.setattr(artifact_capture, "process_capture_budget", lambda: budget)
    monkeypatch.setattr(
        "dynamo.artifacts.runtime.configured_artifact_runtime", lambda: runtime
    )
    observations = []
    observe_async = artifact_capture.VllmArtifactSession.observe_async

    async def track_observation(self, output, prompt_token_ids):
        observations.append(output.finish_reason)
        await observe_async(self, output, prompt_token_ids)

    monkeypatch.setattr(
        artifact_capture.VllmArtifactSession, "observe_async", track_observation
    )

    async def fake_generate(*args, **kwargs):
        for token, reason in ((12, None), (13, engine_finish_reason)):
            yield SimpleNamespace(
                prompt_token_ids=[10, 11],
                prompt_logprobs=None,
                num_cached_tokens=None,
                outputs=[
                    SimpleNamespace(
                        index=0,
                        token_ids=[token],
                        logprobs=None,
                        routed_experts=None,
                        finish_reason=reason,
                        stop_reason=None,
                    )
                ],
            )

    handler.engine_client = SimpleNamespace(generate=fake_generate, tokenizer=None)
    context = MagicMock()
    context.id.return_value = "artifact-request"

    chunks = [chunk async for chunk in handler.generate(request, context)]

    assert chunks[-1]["finish_reason"] == expected_finish_reason
    if should_submit:
        delivered = chunks[-1]["engine_data"]["metadata_upload"]
        if submit_error is None:
            assert delivered == receipt
        else:
            assert delivered["state"] == "failed"
            assert delivered["error_code"] == "delivery_rejected"
        runtime.submit.assert_awaited_once()
        assert observations == [None, "stop"]
    else:
        assert "metadata_upload" not in chunks[-1].get("engine_data", {})
        runtime.submit.assert_not_awaited()
        assert observations == [None]
    assert budget.used == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("output_options", "expected_top_count", "route_start"),
    [({}, None, None), ({"logprobs": 0}, 0, None), ({"logprobs": 1}, 2, 99)],
)
async def test_artifact_logprobs_do_not_widen_client_output(
    monkeypatch, output_options, expected_top_count, route_start
):
    from dynamo.artifacts.vllm.format import decode_generation_artifact

    handler = _make_decode_handler(disaggregation_mode="AGGREGATED")
    handler.use_vllm_tokenizer = False
    handler.artifact_router_profile = ()
    handler.engine_args = handler.config.engine_args
    handler._to_local_dp_rank = MagicMock(return_value=None)
    handler._resolve_lora_request = MagicMock(return_value=None)
    handler._abort_monitor = MagicMock(return_value=nullcontext())
    request = {
        "model": "test-model",
        "token_ids": [10, 11],
        "sampling_options": {},
        "stop_conditions": {"max_tokens": 1},
        "output_options": output_options,
        "extra_args": {
            "nvext": {
                "metadata_upload": {
                    "kind": "generation_artifact",
                    "mode": "inline_base64",
                    "contents": ["selected_logprobs"],
                }
            }
        },
    }
    handler._multimodal_request_processor.prepare_input = AsyncMock(
        return_value=PreparedMultimodalInput(
            request=request, multi_modal_data=None, mm_processor_kwargs=None
        )
    )
    handler._build_prompt_from_request = MagicMock(
        return_value=PatchedTokensPrompt(prompt_token_ids=[10, 11])
    )
    observed = {}

    async def fake_generate(*args, **kwargs):
        observed["logprobs"] = args[1].logprobs
        yield SimpleNamespace(
            prompt_token_ids=[10, 11],
            prompt_logprobs=None,
            num_cached_tokens=None,
            outputs=[
                SimpleNamespace(
                    index=0,
                    token_ids=[12],
                    logprobs=[
                        {
                            12: Logprob(logprob=-0.2),
                            13: Logprob(logprob=-0.3),
                        }
                    ],
                    routed_experts=None,
                    finish_reason="stop",
                    stop_reason=None,
                )
            ],
        )

    handler.engine_client = SimpleNamespace(generate=fake_generate, tokenizer=None)
    if route_start is not None:
        build = mod.build_sampling_params

        def with_route_start(*args, **kwargs):
            sampling = build(*args, **kwargs)
            sampling.routed_experts_prompt_start = route_start
            return sampling

        monkeypatch.setattr(mod, "build_sampling_params", with_route_start)
    context = MagicMock()
    context.id.return_value = "artifact-request"

    chunks = [chunk async for chunk in handler.generate(request, context)]

    assert observed["logprobs"] == 1
    assert chunks[-1]["token_ids"] == [12]
    artifact = chunks[-1]["engine_data"]["metadata_upload"]
    choice = decode_generation_artifact(
        base64.b64decode(artifact["data_base64"])
    ).choices[0]
    assert choice.components[0].logprobs.as_array().tolist() == pytest.approx([-0.2])
    if expected_top_count is None:
        assert "log_probs" not in chunks[-1]
        assert "top_logprobs" not in chunks[-1]
    else:
        assert chunks[-1]["log_probs"] == pytest.approx([-0.2])
        assert len(chunks[-1]["top_logprobs"][0]) == expected_top_count


@pytest.mark.asyncio
async def test_artifact_operation_status_validates_identifier_and_hides_store_errors(
    monkeypatch,
):
    authority = SimpleNamespace(status=MagicMock(return_value={"state": "ready"}))
    monkeypatch.setattr(
        "dynamo.artifacts.runtime.configured_artifact_runtime", lambda: authority
    )
    handler = _make_decode_handler(disaggregation_mode="AGGREGATED")

    for body in ({}, {"operation_id": 3}, {"operation_id": "x" * 129}):
        assert await handler.artifact_operation_status(body) == {
            "status": "error",
            "message": "invalid operation identifier",
        }
    authority.status.assert_not_called()

    assert await handler.artifact_operation_status({"operation_id": "known"}) == {
        "state": "ready"
    }
    authority.status.assert_called_once_with("known")

    authority.status.side_effect = KeyError("missing")
    assert await handler.artifact_operation_status({"operation_id": "missing"}) == {
        "status": "error",
        "message": "operation not found",
    }

    authority.status.side_effect = sqlite3.OperationalError("database is locked")
    assert await handler.artifact_operation_status({"operation_id": "known"}) == {
        "status": "error",
        "message": "artifact status unavailable",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("authority_state", ["missing", "closing"])
async def test_artifact_authority_unavailable_returns_typed_error(
    monkeypatch, authority_state
):
    from dynamo.artifacts.runtime import ArtifactAuthorityClosed

    handler = _make_decode_handler(disaggregation_mode="AGGREGATED")
    handler.use_vllm_tokenizer = False
    handler.artifact_router_profile = ()
    handler.engine_args = handler.config.engine_args
    handler._to_local_dp_rank = MagicMock(return_value=None)
    handler._resolve_lora_request = MagicMock(return_value=None)
    request = {
        "model": "test-model",
        "token_ids": [10, 11],
        "sampling_options": {},
        "stop_conditions": {"max_tokens": 1},
        "output_options": {},
        "extra_args": {
            "nvext": {
                "metadata_upload": {
                    "kind": "generation_artifact",
                    "mode": "object_store",
                    "contents": [],
                    "destination": {"kind": "managed_store"},
                }
            }
        },
    }
    handler._multimodal_request_processor.prepare_input = AsyncMock(
        return_value=PreparedMultimodalInput(
            request=request, multi_modal_data=None, mm_processor_kwargs=None
        )
    )
    handler._build_prompt_from_request = MagicMock(
        return_value=PatchedTokensPrompt(prompt_token_ids=[10, 11])
    )
    authority = None
    if authority_state == "closing":
        authority = SimpleNamespace(
            validate=MagicMock(side_effect=ArtifactAuthorityClosed("closed"))
        )
    monkeypatch.setattr(
        "dynamo.artifacts.runtime.configured_artifact_runtime", lambda: authority
    )
    expected = (
        mod.InvalidArgument if authority_state == "missing" else mod.WorkerOverloaded
    )
    with pytest.raises(expected):
        async for _ in handler.generate(request, MagicMock()):
            pass


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("code", "client_error"),
    [
        ("destination_denied", True),
        ("invalid_target", True),
        ("expired", True),
        ("unsupported", False),
    ],
)
async def test_artifact_destination_rejection_is_invalid_argument(
    monkeypatch, code, client_error
):
    from dynamo.artifacts.storage import ArtifactStorageError
    from dynamo.artifacts.vllm import capture as artifact_capture

    handler = _make_decode_handler(disaggregation_mode="AGGREGATED")
    handler.use_vllm_tokenizer = False
    handler.artifact_router_profile = ()
    handler.engine_args = handler.config.engine_args
    handler._to_local_dp_rank = MagicMock(return_value=None)
    handler._resolve_lora_request = MagicMock(return_value=None)
    request = {
        "model": "test-model",
        "token_ids": [10, 11],
        "sampling_options": {},
        "stop_conditions": {"max_tokens": 1},
        "output_options": {},
        "extra_args": {
            "nvext": {
                "metadata_upload": {
                    "kind": "generation_artifact",
                    "mode": "object_store",
                    "contents": [],
                    "destination": {"kind": "managed_store"},
                }
            }
        },
    }
    handler._multimodal_request_processor.prepare_input = AsyncMock(
        return_value=PreparedMultimodalInput(
            request=request, multi_modal_data=None, mm_processor_kwargs=None
        )
    )
    handler._build_prompt_from_request = MagicMock(
        return_value=PatchedTokensPrompt(prompt_token_ids=[10, 11])
    )
    authority = SimpleNamespace(
        validate=MagicMock(side_effect=ArtifactStorageError(code, "policy says no")),
        submit=AsyncMock(),
    )
    monkeypatch.setattr(
        "dynamo.artifacts.runtime.configured_artifact_runtime", lambda: authority
    )
    budget = artifact_capture.CaptureBudget(1 << 20)
    monkeypatch.setattr(artifact_capture, "process_capture_budget", lambda: budget)
    handler.engine_client = SimpleNamespace(generate=MagicMock(), tokenizer=None)

    expected = mod.InvalidArgument if client_error else ArtifactStorageError
    with pytest.raises(expected, match="policy says no"):
        async for _ in handler.generate(request, MagicMock()):
            pass
    handler.engine_client.generate.assert_not_called()
    authority.submit.assert_not_called()
    assert budget.used == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("worker_mode", "message"),
    [
        ("text", "token-in/token-out"),
        ("prefill", "prefill-only worker"),
    ],
)
async def test_artifact_request_rejects_unsupported_worker_mode(worker_mode, message):
    request = {
        "token_ids": [10, 11],
        "extra_args": {
            "nvext": {
                "metadata_upload": {
                    "kind": "generation_artifact",
                    "mode": "inline_base64",
                    "contents": [],
                }
            }
        },
    }
    if worker_mode == "text":
        handler = _make_decode_handler(disaggregation_mode="AGGREGATED")
        handler.use_vllm_tokenizer = True
        generate = handler.generate(request, MagicMock())
    else:
        generate = mod.PrefillWorkerHandler.generate(MagicMock(), request, MagicMock())

    with pytest.raises(mod.InvalidArgument, match=message):
        async for _ in generate:
            pass


@pytest.mark.asyncio(loop_scope="function")
class TestDecodeWorkerMultimodalBranching:
    """Tests for the mode-aware multimodal branching in _generate_token_mode."""

    @pytest.mark.parametrize(
        "request_payload",
        [
            {"multi_modal_data": {"image_url": [{"Url": "http://img.png"}]}},
            {"extra_args": {"mm_kwargs_shm": {"modality": "image"}}},
        ],
    )
    async def test_text_mode_rejects_multimodal_input_when_disabled(
        self, request_payload
    ):
        handler = _make_decode_handler(disaggregation_mode="AGGREGATED")
        handler.use_vllm_tokenizer = True
        handler._multimodal_request_processor.enable_multimodal = False

        with pytest.raises(mod.InvalidArgument, match="--enable-multimodal"):
            async for _ in handler.generate(request_payload, MagicMock()):
                pass

    async def test_decode_only_qwen_with_mm_data_no_prefill_result_errors(self):
        """Decode-only Qwen worker receiving mm request without prefill_result -> error."""
        handler = _make_decode_handler(
            model="Qwen/Qwen3-VL-2B-Instruct",
            disaggregation_mode="DECODE",
        )
        request = {
            "token_ids": [1, 2, 3],
            "multi_modal_data": {"image_url": [{"Url": "http://img.png"}]},
            "sampling_options": {},
            "stop_conditions": {},
            "output_options": {},
        }
        context = MagicMock()
        chunks = []
        async for chunk in handler._generate_token_mode(request, context, "req-1"):
            chunks.append(chunk)

        assert chunks == [
            {
                "finish_reason": (
                    "error: Decode worker received multimodal request without "
                    "prefill result"
                ),
                "index": 0,
                "token_ids": [],
            }
        ]

    async def test_decode_only_qwen_missing_embedding_params_errors(self):
        """Decode-only Qwen VL with prefill_result but no embedding_params -> error."""
        handler = _make_decode_handler(
            model="Qwen/Qwen3-VL-2B-Instruct",
            disaggregation_mode="DECODE",
        )
        request = {
            "token_ids": [1, 2, 3],
            "multi_modal_data": {"image_url": [{"Url": "http://img.png"}]},
            "sampling_options": {},
            "stop_conditions": {},
            "output_options": {},
            "prefill_result": {
                "disaggregated_params": {
                    "kv_transfer_params": {"block_ids": [0]},
                    # embedding_params intentionally missing
                },
            },
        }
        context = MagicMock()
        chunks = []
        async for chunk in handler._generate_token_mode(request, context, "req-1"):
            chunks.append(chunk)

        assert len(chunks) == 1
        assert chunks[0]["token_ids"] == []
        assert "embedding metadata" in chunks[0]["finish_reason"]

    async def test_aggregated_transfer_failure_returns_actionable_error(self):
        handler = _make_decode_handler(disaggregation_mode="AGGREGATED")
        transfer_error = mod.MultimodalTransferError(
            "shm", "the worker could not open the shared-memory segment"
        )
        handler._multimodal_request_processor.prepare_input = AsyncMock(
            side_effect=transfer_error
        )
        request = {
            "token_ids": [1, 2, 3],
            "sampling_options": {},
            "stop_conditions": {},
            "output_options": {},
        }

        chunks = [
            chunk
            async for chunk in handler._generate_token_mode(
                request, MagicMock(), "req-transfer-error"
            )
        ]

        assert chunks == [
            {
                "finish_reason": f"error: {transfer_error}",
                "index": 0,
                "token_ids": [],
            }
        ]
        assert "use DYNAMO_MM_TRANSFER=nixl" in chunks[0]["finish_reason"]

    async def test_decode_only_non_qwen_proceeds_without_embedding_params(self):
        """Decode-only non-Qwen with prefill_result but no embedding_params -> proceeds.

        Non-Qwen models don't need embedding_params — the KV cache from
        prefill already contains the vision context.
        """
        handler = _make_decode_handler(
            model="llava-hf/llava-1.5-7b-hf",
            disaggregation_mode="DECODE",
        )
        handler._build_prompt_from_request = MagicMock(
            side_effect=RuntimeError("test stop")
        )
        image_url = (
            "data:image/png;base64,"
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ"
            "/pLvAAAAAElFTkSuQmCC"
        )
        request = {
            "token_ids": [1, 2, 3],
            "multi_modal_data": {"image_url": [{"Url": image_url}]},
            "sampling_options": {},
            "stop_conditions": {},
            "output_options": {},
            "prefill_result": {
                "disaggregated_params": {
                    "kv_transfer_params": {"block_ids": [0]},
                },
            },
        }
        context = MagicMock()
        with pytest.raises(RuntimeError, match="test stop"):
            async for _ in handler._generate_token_mode(request, context, "req-1"):
                pass

        # Should reach _build_prompt_from_request (not error at decode guard)
        handler._build_prompt_from_request.assert_called_once()

    async def test_decode_passes_resolved_uuids_to_prompt_builder(self):
        handler = _make_decode_handler(disaggregation_mode="AGGREGATED")
        request = {
            "token_ids": [1, 2, 3],
            "multi_modal_data": {"image_url": [{"Url": "http://img.png"}]},
            "sampling_options": {},
            "stop_conditions": {},
            "output_options": {},
        }
        mm_uuids = {"image": ["a" * 64]}
        handler._multimodal_request_processor.prepare_input = AsyncMock(
            return_value=PreparedMultimodalInput(
                request=request,
                multi_modal_data={"image": object()},
                mm_processor_kwargs=None,
                mm_uuids=mm_uuids,
            )
        )
        handler._build_prompt_from_request = MagicMock(
            side_effect=RuntimeError("test stop")
        )

        with pytest.raises(RuntimeError, match="test stop"):
            async for _ in handler._generate_token_mode(request, MagicMock(), "req-1"):
                pass

        call = handler._build_prompt_from_request.call_args
        assert call.kwargs["mm_uuids"] is mm_uuids

    async def test_aggregated_mode_calls_extract_multimodal_data(self):
        """Aggregated mode delegates media loading to the shared processor."""
        handler = _make_decode_handler(disaggregation_mode="AGGREGATED")
        handler._multimodal_request_processor.extract_multimodal_data = AsyncMock(
            return_value=None
        )

        # Raise from _build_prompt_from_request so generation stops before the
        # engine call — no need to mock the engine.
        handler._build_prompt_from_request = MagicMock(
            side_effect=RuntimeError("test stop")
        )

        request = {
            "token_ids": [1, 2, 3],
            "multi_modal_data": {"image_url": [{"Url": "http://img.png"}]},
            "sampling_options": {},
            "stop_conditions": {},
            "output_options": {},
        }
        context = MagicMock()

        with pytest.raises(RuntimeError, match="test stop"):
            async for _ in handler._generate_token_mode(request, context, "req-1"):
                pass

        handler._multimodal_request_processor.extract_multimodal_data.assert_awaited_once()

    async def test_decode_only_bypass_annotation_runs_as_agg(self):
        """Decode worker with conditional-disagg bypass annotation runs as AGG."""
        handler = _make_decode_handler(
            model="Qwen/Qwen3-VL-2B-Instruct",
            disaggregation_mode="DECODE",
        )
        handler._multimodal_request_processor.extract_multimodal_data = AsyncMock(
            return_value=None
        )
        handler._build_prompt_from_request = MagicMock(
            side_effect=RuntimeError("test stop")
        )

        request = {
            "token_ids": [1, 2, 3],
            "multi_modal_data": {"image_url": [{"Url": "http://img.png"}]},
            "sampling_options": {},
            "stop_conditions": {},
            "output_options": {},
            "annotations": [mod.BYPASS_REMOTE_PREFILL_ANNOTATION],
        }
        context = MagicMock()

        with pytest.raises(RuntimeError, match="test stop"):
            async for _ in handler._generate_token_mode(request, context, "req-1"):
                pass

        handler._multimodal_request_processor.extract_multimodal_data.assert_awaited_once()

    async def test_decode_only_bypass_annotation_text_only_does_not_require_prefill_kv_params(
        self,
    ):
        """Text-only bypass does not require incoming prefill KV params."""
        handler = _make_decode_handler(disaggregation_mode="DECODE")
        handler._build_prompt_from_request = MagicMock(side_effect=RuntimeError("stop"))

        request = {
            "token_ids": [1, 2, 3],
            "sampling_options": {},
            "stop_conditions": {},
            "output_options": {},
            "annotations": [mod.BYPASS_REMOTE_PREFILL_ANNOTATION],
        }
        context = MagicMock()

        with pytest.raises(RuntimeError, match="stop"):
            async for _ in handler._generate_token_mode(request, context, "req-1"):
                pass

    @pytest.mark.parametrize(
        "mm_processor_kwargs",
        [None, {"use_audio_in_video": True}],
    )
    async def test_handler_prompt_builder_delegates_processor_kwargs(
        self, mm_processor_kwargs
    ):
        handler = _make_decode_handler(disaggregation_mode="AGGREGATED")

        prompt = handler._build_prompt_from_request(
            {"token_ids": [1, 2, 3]},
            "request-prompt",
            multi_modal_data=None,
            mm_processor_kwargs=mm_processor_kwargs,
        )

        if mm_processor_kwargs is None:
            assert "mm_processor_kwargs" not in prompt
        else:
            assert prompt["mm_processor_kwargs"] is mm_processor_kwargs

    async def test_handler_prompt_builder_rejects_disabled_prompt_embeds(self):
        handler = _make_decode_handler(disaggregation_mode="AGGREGATED")
        handler.config.engine_args.enable_prompt_embeds = False

        with pytest.raises(mod.InvalidArgument, match="--enable-prompt-embeds"):
            handler._build_prompt_from_request(
                {"prompt_embeds": "unused"},
                "request-prompt",
                multi_modal_data=None,
            )

    async def test_handler_prompt_builder_preserves_server_errors(self):
        handler = _make_decode_handler(disaggregation_mode="AGGREGATED")
        server_error = RuntimeError("backend allocation failed")
        handler._create_prompt_from_embeddings = MagicMock(side_effect=server_error)

        with pytest.raises(RuntimeError) as exc_info:
            handler._build_prompt_from_request(
                {"prompt_embeds": "unused"},
                "request-prompt",
                multi_modal_data=None,
            )

        assert exc_info.value is server_error


@pytest.fixture
def prefill_probe_handler():
    handler = mod.PrefillWorkerHandler.__new__(mod.PrefillWorkerHandler)
    handler.config = _make_config(disaggregation_mode="PREFILL")
    handler.default_sampling_params = {}
    handler.model_max_len = 4096
    handler._resolve_lora_request = MagicMock(return_value=None)
    handler._build_prompt_from_request = MagicMock(
        return_value={"prompt_token_ids": [1]}
    )

    async def prepare_input(request, *args):
        # Input preparation may replace the request without internal markers.
        prepared = dict(request)
        prepared.pop(HEALTH_CHECK_KEY, None)
        return PreparedMultimodalInput(
            request=prepared, multi_modal_data=None, mm_processor_kwargs=None
        )

    handler._multimodal_request_processor = SimpleNamespace(
        validate_multimodal_request=MagicMock(),
        prepare_input=AsyncMock(side_effect=prepare_input),
        build_prefill_handoff=MagicMock(return_value={"embeddings": "handoff"}),
    )

    @asynccontextmanager
    async def abort_monitor(*args, **kwargs):
        yield

    handler._abort_monitor = abort_monitor
    response = _make_engine_response()
    response.prompt_token_ids = [1]
    response.outputs = [SimpleNamespace(token_ids=[2])]
    response.num_cached_tokens = 0

    async def generate(*args, **kwargs):
        yield response

    handler.engine_client = SimpleNamespace(
        generate=MagicMock(side_effect=generate), vllm_config=object()
    )
    return handler


@pytest.fixture
def json_after_reasoning_guidance():
    return {
        "structural_tag": {
            "type": "structural_tag",
            "format": {
                "type": "sequence",
                "elements": [
                    {
                        "type": "tag",
                        "begin": "",
                        "end": {"type": "token", "token": 3},
                        "content": {"type": "any_tokens", "exclude_tokens": [3]},
                    },
                    {"type": "json_schema", "json_schema": {"type": "object"}},
                ],
            },
        }
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("backend", "guidance", "rejected"),
    [
        ("guidance", None, True),
        ("outlines", None, True),
        ("lm-format-enforcer", None, True),
        ("auto", None, False),
        ("xgrammar", None, False),
        ("guidance", {"json": {"type": "object"}}, False),
        (
            "guidance",
            {
                "structural_tag": {
                    "triggers": ["<tool>"],
                    "structures": [
                        {
                            "begin": "<tool>",
                            "end": "</tool>",
                            "schema": {"type": "object"},
                        }
                    ],
                }
            },
            False,
        ),
    ],
)
async def test_prefill_checks_structural_tags_against_local_backend(
    prefill_probe_handler, json_after_reasoning_guidance, backend, guidance, rejected
):
    handler = prefill_probe_handler
    handler.engine_client.vllm_config = SimpleNamespace(
        structured_outputs_config=SimpleNamespace(backend=backend)
    )
    if guidance is None:
        guidance = json_after_reasoning_guidance
    request = VllmPrefillHealthCheckPayload().to_dict()
    request.setdefault("sampling_options", {})["guided_decoding"] = guidance
    stream = handler.generate(request, MagicMock())
    if rejected:
        with pytest.raises(InvalidArgument, match=rf"{backend!r}.*structural tag"):
            await anext(stream)
        handler.engine_client.generate.assert_not_called()
    else:
        assert [chunk["token_ids"] async for chunk in stream] == [[2]]
        structured_outputs = handler.engine_client.generate.call_args.args[
            1
        ].structured_outputs
        for name, value in guidance.items():
            actual = getattr(structured_outputs, name)
            assert (json.loads(actual) if name == "structural_tag" else actual) == value


@pytest.mark.asyncio
async def test_decode_rejects_incompatible_tool_tag_before_generation():
    handler = _make_decode_handler(disaggregation_mode="AGGREGATED")
    handler._build_prompt_from_request = MagicMock(
        return_value={"prompt_token_ids": [1]}
    )
    handler._resolve_lora_request = MagicMock(return_value=None)
    handler._to_local_dp_rank = MagicMock(return_value=None)
    handler._abort_monitor = MagicMock(return_value=nullcontext())

    async def generate_tokens(*args, **kwargs):
        yield {"token_ids": [2]}

    handler.generate_tokens = MagicMock(side_effect=generate_tokens)
    handler.engine_client = SimpleNamespace(
        generate=MagicMock(),
        vllm_config=SimpleNamespace(
            structured_outputs_config=SimpleNamespace(backend="guidance")
        ),
    )
    request = {
        "token_ids": [1],
        "sampling_options": {
            "guided_decoding": {
                "structural_tag": {
                    "type": "structural_tag",
                    "format": {
                        "type": "tag",
                        "begin": "<tool>",
                        "end": "</tool>",
                        "content": {
                            "type": "json_schema",
                            "json_schema": {"type": "object"},
                        },
                    },
                }
            }
        },
        "stop_conditions": {"max_tokens": 2},
    }
    stream = handler._generate_token_mode(request, MagicMock(), "req-tool-tag")
    with pytest.raises(InvalidArgument, match=r"'guidance'.*structural tag"):
        await anext(stream)
    handler.generate_tokens.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("custom_payload", [False, True])
async def test_prefill_probe_runs_locally_without_handoff(
    prefill_probe_handler, monkeypatch, custom_payload
):
    handler = prefill_probe_handler
    extra_args = {"kv_transfer_params": {"do_remote_decode": True}, "other": 7}
    if custom_payload:
        monkeypatch.setenv(
            "DYN_HEALTH_CHECK_PAYLOAD",
            json.dumps(
                {
                    "token_ids": [1],
                    "sampling_options": {"extra_args": extra_args},
                    "stop_conditions": {"max_tokens": 8},
                }
            ),
        )
    else:
        monkeypatch.delenv("DYN_HEALTH_CHECK_PAYLOAD", raising=False)
    request = VllmPrefillHealthCheckPayload().to_dict()
    original_extra_args = request.get("sampling_options", {}).get("extra_args")

    with patch.object(mod, "make_kv_connector_protocol") as make_protocol:
        chunks = [chunk async for chunk in handler.generate(request, MagicMock())]

    make_protocol.assert_not_called()
    handler.engine_client.generate.assert_called_once()
    sampling = handler.engine_client.generate.call_args.args[1]
    assert sampling.max_tokens == sampling.min_tokens == 1
    assert "kv_transfer_params" not in (sampling.extra_args or {})
    if custom_payload:
        assert sampling.extra_args == {"other": 7}
        assert sampling.extra_args is not original_extra_args
        assert original_extra_args == extra_args
    assert chunks[0]["token_ids"] == [2]
    assert chunks[0]["completion_usage"]["completion_tokens"] == 1
    assert chunks[0]["disaggregated_params"] is None
    handler._multimodal_request_processor.build_prefill_handoff.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "marker, decode_params",
    [
        (None, {"remote_block_ids": [1]}),
        (1, {}),
    ],
    ids=["no_marker", "truthy_marker_empty_params"],
)
async def test_prefill_non_probe_keeps_protocol_handoff(
    prefill_probe_handler, marker, decode_params
):
    handler = prefill_probe_handler
    request = _make_raw_frontend_request()
    if marker is not None:
        request[HEALTH_CHECK_KEY] = marker
    protocol = MagicMock(spec=mod.KvConnectorProtocol)
    protocol.prefill_request_kv_transfer_params.return_value = {
        "do_remote_decode": True
    }
    protocol.decode_request_kv_transfer_params.return_value = decode_params
    with patch.object(mod, "make_kv_connector_protocol", return_value=protocol):
        chunks = [chunk async for chunk in handler.generate(request, MagicMock())]

    sampling = handler.engine_client.generate.call_args.args[1]
    assert sampling.extra_args["kv_transfer_params"] == {"do_remote_decode": True}
    protocol.prefill_request_kv_transfer_params.assert_called_once_with()
    protocol.decode_request_kv_transfer_params.assert_called_once()
    assert chunks[0]["disaggregated_params"] == {
        "kv_transfer_params": decode_params,
        "embedding_params": {"embeddings": "handoff"},
    }


@pytest.mark.asyncio
async def test_prefill_probe_preserves_engine_error(prefill_probe_handler):
    handler = prefill_probe_handler
    handler.engine_client.generate.side_effect = RuntimeError("engine failed")
    with pytest.raises(RuntimeError, match="engine failed"):
        async for _ in handler.generate(
            {"token_ids": [1], HEALTH_CHECK_KEY: True}, MagicMock()
        ):
            pass


@pytest.mark.asyncio
async def test_prefill_delegates_mode_policy_to_shared_processor():
    handler = mod.PrefillWorkerHandler.__new__(mod.PrefillWorkerHandler)
    prepared_request = {"token_ids": [9, 10]}
    multi_modal_data = {"image": object()}
    mm_processor_kwargs = {"max_pixels": 4096}
    mm_uuids = {"image": ["a" * 64]}
    processor = SimpleNamespace(
        prepare_input=AsyncMock(
            return_value=PreparedMultimodalInput(
                request=prepared_request,
                multi_modal_data=multi_modal_data,
                mm_processor_kwargs=mm_processor_kwargs,
                mm_uuids=mm_uuids,
            )
        )
    )
    handler._multimodal_request_processor = processor
    handler._build_prompt_from_request = MagicMock(side_effect=RuntimeError("stop"))
    context = MagicMock()

    with pytest.raises(RuntimeError, match="stop"):
        async for _ in handler._generate_token_mode(
            {"token_ids": [1, 2]},
            context,
            "request-prefill",
        ):
            pass
    processor.prepare_input.assert_awaited_once_with(
        {"token_ids": [1, 2]},
        "request-prefill",
        context,
        mod.DisaggregationMode.PREFILL,
    )
    handler._build_prompt_from_request.assert_called_once_with(
        prepared_request,
        "request-prefill",
        multi_modal_data,
        log_prefix="Prefill ",
        mm_processor_kwargs=mm_processor_kwargs,
        mm_uuids=mm_uuids,
    )


@pytest.mark.asyncio
async def test_prefill_caps_client_min_tokens_before_building_sampling_params(
    monkeypatch,
):
    # The PrefillRouter sends max_tokens=1 with the client's min_tokens.
    request = {
        "token_ids": [1, 2],
        "sampling_options": {},
        "stop_conditions": {"max_tokens": 1, "min_tokens": 5, "ignore_eos": True},
        "output_options": {},
    }
    handler = mod.PrefillWorkerHandler.__new__(mod.PrefillWorkerHandler)
    handler._multimodal_request_processor = SimpleNamespace(
        prepare_input=AsyncMock(
            return_value=PreparedMultimodalInput(
                request=request, multi_modal_data=None, mm_processor_kwargs=None
            )
        )
    )
    handler._build_prompt_from_request = MagicMock(return_value={})
    handler.default_sampling_params = {}
    handler.model_max_len = 128
    handler.config = SimpleNamespace(enable_rl=False)
    handler.engine_client = SimpleNamespace(vllm_config=None)
    monkeypatch.setattr(
        mod,
        "make_kv_connector_protocol",
        lambda _: SimpleNamespace(prefill_request_kv_transfer_params=dict),
    )
    handler._resolve_lora_request = MagicMock(side_effect=RuntimeError("stop"))
    built = []
    build = mod.build_sampling_params
    monkeypatch.setattr(
        mod,
        "build_sampling_params",
        lambda *args, **kwargs: built.append(build(*args, **kwargs)) or built[-1],
    )

    with pytest.raises(RuntimeError, match="stop"):
        async for _ in handler._generate_token_mode(
            request, MagicMock(), "request-prefill"
        ):
            pass

    assert (built[0].max_tokens, built[0].min_tokens) == (1, 1)
    assert request["stop_conditions"]["min_tokens"] == 5


@pytest.mark.asyncio
async def test_prefill_raises_typed_error_when_multimodal_is_disabled():
    handler = mod.PrefillWorkerHandler.__new__(mod.PrefillWorkerHandler)
    processor = SimpleNamespace(
        validate_multimodal_request=MagicMock(
            side_effect=mod.InvalidArgument("use --enable-multimodal")
        )
    )
    handler._multimodal_request_processor = processor
    context = MagicMock()
    context.id.return_value = "request-prefill-disabled"

    with pytest.raises(mod.InvalidArgument, match="use --enable-multimodal"):
        [chunk async for chunk in handler.generate({}, context)]

    processor.validate_multimodal_request.assert_called_once_with({})


@pytest.mark.asyncio
@pytest.mark.parametrize(("cached_tokens", "n"), [(0, 1), (2, 1), (None, 1), (2, 2)])
async def test_prefill_emits_attempt_cache_reuse(monkeypatch, cached_tokens, n):
    handler = mod.PrefillWorkerHandler.__new__(mod.PrefillWorkerHandler)
    request = {"token_ids": [1, 2, 3]}
    response = mod.RequestOutput(
        request_id="prefill-reuse",
        prompt=None,
        prompt_token_ids=request["token_ids"],
        prompt_logprobs=None,
        outputs=[],
        finished=True,
        num_cached_tokens=cached_tokens,
    )

    async def responses():
        yield response

    handler._multimodal_request_processor = SimpleNamespace(
        prepare_input=AsyncMock(
            return_value=PreparedMultimodalInput(
                request=request, multi_modal_data=None, mm_processor_kwargs=None
            )
        ),
        build_prefill_handoff=MagicMock(return_value=None),
    )
    handler._build_prompt_from_request = MagicMock(
        return_value={"prompt_token_ids": request["token_ids"]}
    )
    handler.default_sampling_params = {}
    handler.model_max_len = 128
    handler.config = SimpleNamespace(enable_rl=False)
    handler.engine_client = MagicMock()
    handler._resolve_lora_request = MagicMock(return_value=None)
    handler._to_local_dp_rank = MagicMock(return_value=None)
    handler._abort_monitor = MagicMock(return_value=AsyncMock())
    handler._generate_with_lora_admission_lock = MagicMock(return_value=responses())
    handler._log_with_lora_context = MagicMock()
    protocol = MagicMock()
    protocol.prefill_request_kv_transfer_params.return_value = {}
    protocol.decode_request_kv_transfer_params.return_value = None
    monkeypatch.setattr(mod, "make_kv_connector_protocol", lambda _: protocol)
    monkeypatch.setattr(
        mod, "build_sampling_params", lambda *args, **kwargs: mod.SamplingParams(n=n)
    )

    chunks = [
        chunk
        async for chunk in handler._generate_token_mode(
            request, MagicMock(), "prefill-reuse"
        )
    ]

    if cached_tokens is None or n > 1:
        assert "engine_data" not in chunks[0]
    else:
        assert chunks[0]["engine_data"]["kv_cache_hit"] == {
            "prompt_tokens": 3,
            "reused_tokens": cached_tokens,
        }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "shutting_down", [True, False], ids=["planned-shutdown", "engine-crash"]
)
async def test_prefill_engine_dead_during_iteration_exits_only_outside_shutdown(
    monkeypatch, shutting_down, prefill_probe_handler
):
    # The engine call starts when the prefill generator is first iterated, so
    # the error must be caught around the loop, not only around its creation.
    handler = prefill_probe_handler
    request = {"token_ids": [1, 2, 3]}

    async def dead_responses(*args, **kwargs):
        raise EngineDeadError("engine dead")
        yield

    handler.engine_client.generate.side_effect = dead_responses
    handler.runtime = MagicMock()
    handler.shutdown_event = asyncio.Event()
    if shutting_down:
        handler.shutdown_event.set()
    monkeypatch.setattr(mod, "make_kv_connector_protocol", lambda _: MagicMock())
    exit_mock = MagicMock(side_effect=SystemExit(1))
    monkeypatch.setattr(mod.os, "_exit", exit_mock)

    expected = mod.EngineShutdown if shutting_down else SystemExit
    with pytest.raises(expected):
        async for _ in handler._generate_token_mode(
            request, MagicMock(), "prefill-engine-dead"
        ):
            pass

    if shutting_down:
        handler.runtime.shutdown.assert_not_called()
        exit_mock.assert_not_called()
    else:
        handler.runtime.shutdown.assert_called_once_with()
        exit_mock.assert_called_once_with(1)


@pytest.mark.asyncio
@pytest.mark.timeout(5)
@pytest.mark.parametrize(
    ("prefill_result", "expected_report"),
    [
        (None, True),
        ({"disaggregated_params": {"kv_transfer_params": {"remote": 1}}}, False),
    ],
)
async def test_decode_reports_cache_hit_only_without_transferred_kv(
    prefill_result, expected_report
):
    """A decode worker loading prefill KV counts it as cached, so it must not report."""
    config = _make_config(disaggregation_mode="DECODE")
    handler = _make_handler(config=config)
    handler.engine_client = MagicMock()
    handler.engine_client.abort = AsyncMock()
    handler.shutdown_event = None
    handler.runtime = MagicMock()
    handler.config = config
    handler.default_sampling_params = {}
    handler.model_max_len = None
    handler._resolve_lora_request = MagicMock(return_value=None)
    handler._build_prompt_from_request = MagicMock(return_value=MagicMock())

    seen_report_flags: list[bool] = []

    async def _fake_generate_tokens(*args, report_kv_cache_hit=True, **kwargs):
        seen_report_flags.append(report_kv_cache_hit)
        if False:
            yield None

    handler.generate_tokens = _fake_generate_tokens
    context = MagicMock()
    context.async_killed_or_stopped.return_value = (
        asyncio.get_running_loop().create_future()
    )
    request = {
        "token_ids": [1, 2, 3],
        "sampling_options": {},
        "stop_conditions": {},
        "output_options": {},
        "prefill_result": prefill_result,
        "routing": {},
        "model": "test-model",
    }

    with patch.object(mod, "_update_kv_transfer_params"):
        async for _ in handler._generate_token_mode(request, context, "req-decode"):
            pass

    assert seen_report_flags == [expected_report]


# ── Abort monitor tests ────────


class TestAbortMonitor:
    """Tests for ``_monitor_abort`` / ``_abort_monitor``.

    Client cancellation calls ``engine_client.abort`` immediately in every
    mode, including DECODE before the first output.
    """

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_monitor_abort_calls_engine_abort(self):
        """_monitor_abort calls engine_client.abort directly on cancellation."""
        handler = _make_handler()
        handler.engine_client = MagicMock()
        handler.engine_client.abort = AsyncMock()
        handler.shutdown_event = None

        killed_future = asyncio.get_event_loop().create_future()
        killed_future.set_result(None)
        context = MagicMock()
        context.async_killed_or_stopped.return_value = killed_future

        await handler._monitor_abort(context, "req-6", is_prefill=False)

        handler.engine_client.abort.assert_awaited_once_with("req-6")

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_abort_monitor_cleans_waitables_after_normal_completion(self):
        handler = _make_handler()
        handler.shutdown_event = asyncio.Event()

        killed_future = asyncio.get_running_loop().create_future()
        context = MagicMock()
        context.async_killed_or_stopped.return_value = killed_future

        async with handler._abort_monitor(context, "req-cleanup"):
            for _ in range(10):
                if handler.shutdown_event._waiters:
                    break
                await asyncio.sleep(0)
            assert len(handler.shutdown_event._waiters) == 1

        assert killed_future.cancelled()
        assert not handler.shutdown_event._waiters

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_abort_monitor_preserves_engine_shutdown_during_cleanup(self):
        handler = _make_handler()
        handler.engine_client = MagicMock()
        handler.engine_client.abort = AsyncMock()
        handler.shutdown_event = asyncio.Event()

        killed_future = asyncio.get_running_loop().create_future()
        context = MagicMock()
        context.async_killed_or_stopped.return_value = killed_future

        real_gather = asyncio.gather
        gather_entered = asyncio.Event()
        gather_release = asyncio.Event()

        async def delayed_gather(*args, **kwargs):
            gather_entered.set()
            await gather_release.wait()
            return await real_gather(*args, **kwargs)

        with patch.object(mod.asyncio, "gather", side_effect=delayed_gather):
            with pytest.raises(mod.EngineShutdown):
                async with handler._abort_monitor(
                    context, "req-shutdown"
                ) as monitor_task:
                    for _ in range(10):
                        if handler.shutdown_event._waiters:
                            break
                        await asyncio.sleep(0)
                    assert len(handler.shutdown_event._waiters) == 1

                    handler.shutdown_event.set()
                    for _ in range(10):
                        if monitor_task.done() or gather_entered.is_set():
                            break
                        await asyncio.sleep(0)
                    assert monitor_task.done() or gather_entered.is_set()

        handler.engine_client.abort.assert_awaited_once_with("req-shutdown")
        assert killed_future.cancelled()
        assert not handler.shutdown_event._waiters
        assert not gather_entered.is_set()

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_generate_token_mode_aborts_before_first_token_in_decode_mode(
        self,
    ):
        """A DECODE request whose generator never yields is aborted on cancellation."""
        config = _make_config(disaggregation_mode="DECODE")
        handler = _make_handler(config=config)
        handler.engine_client = MagicMock()
        aborted = asyncio.Event()

        async def _abort(request_id):
            aborted.set()

        handler.engine_client.abort = AsyncMock(side_effect=_abort)
        handler.shutdown_event = None
        handler.runtime = MagicMock()
        handler.config = config
        handler.default_sampling_params = {}
        handler.model_max_len = None
        handler.input_param_manager = MagicMock()
        handler.input_param_manager.get_input_param.return_value = [1, 2, 3]
        handler._resolve_lora_request = MagicMock(return_value=None)
        handler._build_prompt_from_request = MagicMock(return_value=MagicMock())

        killed_future = asyncio.get_event_loop().create_future()
        killed_future.set_result(None)
        context = MagicMock()
        context.async_killed_or_stopped.return_value = killed_future

        async def _stalled_gen(*args, **kwargs):
            # No output ever arrives: the KV read is stuck. Only the abort
            # ends the request.
            await asyncio.wait_for(aborted.wait(), timeout=2.0)
            if False:
                yield None

        handler.generate_tokens = _stalled_gen

        request = {
            "token_ids": [1, 2, 3],
            "sampling_options": {},
            "stop_conditions": {},
            "output_options": {},
            "prefill_result": None,
            "routing": {},
            "model": "test-model",
        }

        chunks = [
            chunk
            async for chunk in handler._generate_token_mode(
                request, context, "req-decode-stalled"
            )
        ]

        assert chunks == []
        handler.engine_client.abort.assert_awaited_once_with("req-decode-stalled")


class TestClassifyEmbeddingInput:
    """Unit tests for the embedding input classifier.

    Covers the four OpenAI-spec input shapes (str / list[str] / list[int] /
    list[list[int]]) and the previous bug where `[1, 2, 3]` was silently
    coerced to three text prompts via `str(item)`. Pure-function logic, no
    async / vLLM engine needed.
    """

    def test_single_string(self):
        assert mod._classify_embedding_input("hello") == ["hello"]

    def test_list_of_strings(self):
        result = mod._classify_embedding_input(["a", "b", "c"])
        assert result == ["a", "b", "c"]

    def test_list_of_ints_is_one_tokenized_prompt(self):
        # The bug: previously this returned ["1", "2", "3"] (three text
        # prompts). Correct behavior is one tokenized prompt.
        result = mod._classify_embedding_input([1, 2, 3])
        assert result == [[1, 2, 3]]

    def test_list_of_list_of_ints_is_batch_of_tokenized_prompts(self):
        result = mod._classify_embedding_input([[1, 2], [3, 4, 5]])
        assert result == [[1, 2], [3, 4, 5]]

    def test_mixed_str_and_int_rejected(self):
        with pytest.raises(mod.InvalidArgument, match="mixes str and non-str"):
            mod._classify_embedding_input(["hello", 42])

    def test_mixed_int_and_str_rejected(self):
        with pytest.raises(mod.InvalidArgument, match="mixes int and non-int"):
            mod._classify_embedding_input([1, "two"])

    def test_mixed_list_of_lists_with_str_rejected(self):
        with pytest.raises(mod.InvalidArgument, match="must be a list of"):
            mod._classify_embedding_input([[1, 2], "three"])

    def test_inner_list_with_non_int_rejected(self):
        with pytest.raises(mod.InvalidArgument, match="must be a list of"):
            mod._classify_embedding_input([[1, 2], [3.5, 4]])

    def test_bool_is_not_treated_as_int(self):
        # `bool` is a subclass of `int`; token ids must be real ints.
        with pytest.raises(mod.InvalidArgument):
            mod._classify_embedding_input([True, False])

    def test_empty_list_rejected(self):
        with pytest.raises(mod.InvalidArgument, match="must be non-empty"):
            mod._classify_embedding_input([])

    def test_unsupported_top_level_type_rejected(self):
        with pytest.raises(mod.InvalidArgument, match="Invalid 'input' type"):
            mod._classify_embedding_input({"text": "hi"})

    def test_unsupported_element_type_rejected(self):
        with pytest.raises(mod.InvalidArgument, match="Unsupported 'input' element"):
            mod._classify_embedding_input([3.14, 2.71])


class TestEmbeddingWorkerHandlerCancellation:
    """Tests for partial-failure cleanup in ``EmbeddingWorkerHandler.generate``.

    Each prompt's encode runs as its own asyncio task in ``asyncio.gather``.
    If one task raises, gather re-raises but does NOT cancel the others by
    default -- they keep consuming vLLM engine capacity for output that the
    handler would discard. The handler's ``try/finally`` block must cancel
    every still-pending task and await them with ``return_exceptions=True``
    before propagating the failure to the frontend.
    """

    def _make_embedding_handler(self) -> "mod.EmbeddingWorkerHandler":
        """Construct an ``EmbeddingWorkerHandler`` with the engine monitor
        stubbed so it does not spawn a real background task during the test.
        """
        with patch.object(mod, "VllmEngineMonitor"):
            handler = mod.EmbeddingWorkerHandler(
                runtime=MagicMock(),
                engine=MagicMock(),
                config=MagicMock(served_model_name="test-model"),
                shutdown_event=None,
            )
        # Replace the engine client wholesale: each test installs its own
        # ``encode`` async generator behaviour. ``abort`` may be called by
        # the per-prompt ``_monitor_abort`` task on cancellation paths.
        handler.engine_client = MagicMock()
        handler.engine_client.abort = AsyncMock()
        return handler

    def _make_context(self) -> MagicMock:
        """Mock dynamo.Context whose ``async_killed_or_stopped()`` never
        resolves (so the per-prompt ``_monitor_abort`` task parks until
        cancelled by the wrapping ``_abort_monitor`` context manager).
        """
        context = MagicMock()
        context.id.return_value = "test-req"
        context.async_killed_or_stopped.return_value = (
            asyncio.get_event_loop().create_future()
        )
        return context

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_abort_monitor_cleans_up_all_waiters(self):
        handler = self._make_embedding_handler()
        handler.shutdown_event = asyncio.Event()
        context = self._make_context()
        killed_or_stopped = context.async_killed_or_stopped.return_value

        async with handler._abort_monitor(context, "test-req"):
            while not handler.shutdown_event._waiters:
                await asyncio.sleep(0)
            assert len(handler.shutdown_event._waiters) == 1

        assert killed_or_stopped.cancelled()
        assert not handler.shutdown_event._waiters

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_partial_failure_cancels_in_flight_encodes(self):
        """When one prompt's encode raises, the siblings must be cancelled.

        Mocks ``engine_client.encode`` as a per-prompt async generator. For
        the failing index it raises immediately; for the others it parks on
        ``asyncio.sleep`` and records cancellation when it occurs. Without
        the ``finally``-cancel pass the test would hang on the asleep
        siblings until the 5s pytest timeout fires.
        """
        handler = self._make_embedding_handler()
        context = self._make_context()
        cancelled: set[int] = set()
        started: dict[int, asyncio.Event] = {i: asyncio.Event() for i in range(4)}

        async def fake_encode(prompt, pooling_params, request_id):
            idx = int(request_id.rsplit("-", 1)[-1])
            started[idx].set()
            if idx == 1:
                raise RuntimeError("boom")
            try:
                # Would hang past the 5s pytest timeout if not cancelled.
                await asyncio.sleep(60)
                yield MagicMock()  # unreachable
            except asyncio.CancelledError:
                cancelled.add(idx)
                raise

        handler.engine_client.encode = fake_encode

        request = {"input": ["a", "b", "c", "d"], "model": "test-model"}
        with pytest.raises(RuntimeError, match="boom"):
            async for _ in handler.generate(request, context):
                pass

        # Sibling encodes (0, 2, 3) must have started (so we know they were
        # in flight when idx=1 failed) AND been observed as cancelled.
        assert started[0].is_set()
        assert started[2].is_set()
        assert started[3].is_set()
        assert cancelled == {
            0,
            2,
            3,
        }, f"sibling encodes were not cancelled: cancelled={cancelled}"

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_happy_path_yields_response_without_cancelling(self):
        """When every prompt succeeds, the ``finally`` block sees no pending
        tasks and exits cleanly; the handler yields the OpenAI-shaped
        response. Guards against the cleanup pass accidentally aborting
        completed tasks.
        """
        handler = self._make_embedding_handler()
        context = self._make_context()
        aborted: list[str] = []
        handler.engine_client.abort = AsyncMock(side_effect=aborted.append)

        async def fake_encode(prompt, pooling_params, request_id):
            output = MagicMock()
            output.outputs.data = torch.tensor([0.1, 0.2, 0.3])
            output.prompt_token_ids = [1, 2, 3]
            yield output

        handler.engine_client.encode = fake_encode

        request = {"input": ["a", "b"], "model": "test-model"}
        responses = [r async for r in handler.generate(request, context)]

        assert len(responses) == 1
        response = responses[0]
        assert response["object"] == "list"
        assert response["model"] == "test-model"
        assert len(response["data"]) == 2
        assert response["data"][0]["index"] == 0
        assert response["data"][1]["index"] == 1
        expected_b64 = mod._encode_floats_to_base64([0.1, 0.2, 0.3])
        assert response["data"][0]["embedding"] == expected_b64
        assert response["data"][1]["embedding"] == expected_b64
        # No tasks were in flight at gather completion, so the finally
        # cancel-and-await pass must not have touched the engine.
        assert aborted == []

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    @pytest.mark.parametrize(
        "encoding_fields",
        [{}, {"encoding_format": None}, {"encoding_format": "float"}],
        ids=["omitted", "null", "float"],
    )
    async def test_tokens_default_response_uses_base64_engine_output_shape(
        self, encoding_fields
    ):
        handler = self._make_embedding_handler()
        context = self._make_context()

        async def fake_encode(prompt, pooling_params, request_id):
            output = MagicMock()
            output.outputs.data = torch.tensor([0.1, 0.2, 0.3])
            output.prompt_token_ids = prompt["prompt_token_ids"]
            yield output

        handler.engine_client.encode = fake_encode
        responses = [
            response
            async for response in handler.generate(
                {
                    "token_ids": [[11, 12, 13]],
                    "model": "test-model",
                    **encoding_fields,
                },
                context,
            )
        ]

        assert responses == [
            {
                "embeddings": [mod._encode_floats_to_base64([0.1, 0.2, 0.3])],
                "prompt_tokens": 3,
                "total_tokens": 3,
            }
        ]

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_tokens_invalid_encoding_format_is_rejected(self):
        handler = self._make_embedding_handler()
        context = self._make_context()

        with pytest.raises(
            mod.InvalidArgument, match="Invalid 'encoding_format' value"
        ):
            async for _ in handler.generate(
                {
                    "token_ids": [[11, 12, 13]],
                    "model": "test-model",
                    "encoding_format": "invalid",
                },
                context,
            ):
                pass

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_dimensions_forwarded_to_pooling_params(self):
        """``dimensions`` is forwarded to vLLM via ``PoolingParams`` rather
        than applied as post-hoc truncation in the handler.

        vLLM's pooler then does the Matryoshka reduction (truncate +
        re-normalize) and validates that the model supports it. The handler
        must NOT slice the returned vector itself, so it emits exactly what
        the engine produced.
        """
        handler = self._make_embedding_handler()
        context = self._make_context()
        captured: dict = {}
        # vLLM's pooler has already reduced to the requested ``dimensions``, so
        # the stub returns the final 128-dim vector.
        vec = [i * 0.01 for i in range(128)]

        async def fake_encode(prompt, pooling_params, request_id):
            captured["pooling_params"] = pooling_params
            output = MagicMock()
            output.outputs.data = torch.tensor(vec)
            output.prompt_token_ids = [1, 2, 3]
            yield output

        handler.engine_client.encode = fake_encode

        request = {"input": ["hello"], "model": "test-model", "dimensions": 128}
        responses = [r async for r in handler.generate(request, context)]

        pp = captured["pooling_params"]
        assert pp.task == "embed"
        assert pp.dimensions == 128
        # No post-hoc truncation: the handler transports the vector produced
        # by vLLM unchanged. A separate defensive guard rejects outputs shorter
        # than the requested dimensions.
        assert responses[0]["data"][0]["embedding"] == (
            mod._encode_floats_to_base64(vec)
        )

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_no_dimensions_omits_pooling_dimensions(self):
        """Without ``dimensions`` the handler requests ``task="embed"`` only,
        leaving ``PoolingParams.dimensions`` unset so vLLM returns the model's
        native embedding size.
        """
        handler = self._make_embedding_handler()
        context = self._make_context()
        captured: dict = {}

        async def fake_encode(prompt, pooling_params, request_id):
            captured["pooling_params"] = pooling_params
            output = MagicMock()
            output.outputs.data = torch.tensor([0.1, 0.2, 0.3])
            output.prompt_token_ids = [1, 2, 3]
            yield output

        handler.engine_client.encode = fake_encode

        request = {"input": ["hello"], "model": "test-model"}
        _ = [r async for r in handler.generate(request, context)]

        pp = captured["pooling_params"]
        assert pp.task == "embed"
        assert pp.dimensions is None

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_raw_text_truncation_forwarded_to_vllm(self):
        """Raw text inputs forward ``truncate_prompt_tokens`` to vLLM's
        tokenizer path, including the ``-1`` sentinel vLLM accepts.
        """
        handler = self._make_embedding_handler()
        context = self._make_context()
        captured: list[dict] = []

        async def fake_encode(
            prompt, pooling_params, request_id, *, tokenization_kwargs=None
        ):
            captured.append(
                {"prompt": prompt, "tokenization_kwargs": tokenization_kwargs}
            )
            output = MagicMock()
            output.outputs.data = torch.tensor([0.1, 0.2, 0.3])
            output.prompt_token_ids = [1, 2, 3]
            yield output

        handler.engine_client.encode = fake_encode

        for truncate_prompt_tokens in (2048, -1):
            request = {
                "input": "hello",
                "model": "test-model",
                "truncate_prompt_tokens": truncate_prompt_tokens,
            }
            _ = [r async for r in handler.generate(request, context)]

        assert captured == [
            {
                "prompt": "hello",
                "tokenization_kwargs": {"truncate_prompt_tokens": 2048},
            },
            {
                "prompt": "hello",
                "tokenization_kwargs": {"truncate_prompt_tokens": -1},
            },
        ]

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_raw_text_add_special_tokens_forwarded_to_vllm(self):
        handler = self._make_embedding_handler()
        context = self._make_context()
        captured: list[dict | None] = []

        async def fake_encode(
            prompt, pooling_params, request_id, *, tokenization_kwargs=None
        ):
            captured.append(tokenization_kwargs)
            output = MagicMock()
            output.outputs.data = torch.tensor([0.1, 0.2, 0.3])
            output.prompt_token_ids = [1, 2, 3]
            yield output

        handler.engine_client.encode = fake_encode

        for add_special_tokens in (True, False):
            request = {
                "input": "hello",
                "model": "test-model",
                "add_special_tokens": add_special_tokens,
                "truncate_prompt_tokens": 128,
            }
            _ = [r async for r in handler.generate(request, context)]

        assert captured == [
            {"truncate_prompt_tokens": 128, "add_special_tokens": True},
            {"truncate_prompt_tokens": 128, "add_special_tokens": False},
        ]

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_omitted_add_special_tokens_is_not_forwarded_to_vllm(self):
        handler = self._make_embedding_handler()
        context = self._make_context()
        captured: list[dict] = []

        async def fake_encode(prompt, pooling_params, request_id, **kwargs):
            captured.append(kwargs)
            output = MagicMock()
            output.outputs.data = torch.tensor([0.1, 0.2, 0.3])
            output.prompt_token_ids = [1, 2, 3]
            yield output

        handler.engine_client.encode = fake_encode
        request = {"input": "hello", "model": "test-model"}
        _ = [r async for r in handler.generate(request, context)]

        assert captured == [{}]

    @pytest.mark.parametrize("value", ["true", 1, 0, []])
    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_add_special_tokens_rejects_non_bool(self, value):
        handler = self._make_embedding_handler()
        context = self._make_context()
        request = {
            "input": "hello",
            "model": "test-model",
            "add_special_tokens": value,
        }
        with pytest.raises(
            mod.InvalidArgument, match="Invalid 'add_special_tokens' type"
        ):
            async for _ in handler.generate(request, context):
                pass

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_rust_preprocessed_token_ids_are_not_retokenized(self):
        handler = self._make_embedding_handler()
        context = self._make_context()
        captured = []

        async def fake_encode(prompt, pooling_params, request_id):
            captured.append(prompt)
            output = MagicMock()
            output.outputs.data = torch.tensor([0.1, 0.2, 0.3])
            output.prompt_token_ids = prompt["prompt_token_ids"]
            yield output

        handler.engine_client.encode = fake_encode
        request = {
            "token_ids": [[11, 12, 13], [21, 22]],
            "model": "test-model",
            "add_special_tokens": True,
            "truncate_prompt_tokens": 2,
        }
        _ = [r async for r in handler.generate(request, context)]

        assert [p["prompt_token_ids"] for p in captured] == [
            [11, 12, 13],
            [21, 22],
        ]

    @pytest.mark.parametrize(
        ("truncate_prompt_tokens", "match"),
        [
            ("2048", "Invalid 'truncate_prompt_tokens' type"),
            (True, "Invalid 'truncate_prompt_tokens' type"),
            (-2, "truncate_prompt_tokens must be >= -1"),
        ],
    )
    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_truncate_prompt_tokens_rejects_invalid_values(
        self, truncate_prompt_tokens, match
    ):
        """Invalid truncation values fail before the request reaches vLLM."""
        handler = self._make_embedding_handler()
        context = self._make_context()

        request = {
            "input": "hello",
            "model": "test-model",
            "truncate_prompt_tokens": truncate_prompt_tokens,
        }
        with pytest.raises(mod.InvalidArgument, match=match):
            async for _ in handler.generate(request, context):
                pass

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_truncation_uses_default_encode_shape_when_not_tokenizing(self):
        """Pretokenized inputs stay on the default encode path because callers
        already control token-id truncation before reaching vLLM.
        """
        handler = self._make_embedding_handler()
        context = self._make_context()
        prompts = []

        async def fake_encode(prompt, pooling_params, request_id):
            prompts.append(prompt)
            output = MagicMock()
            output.outputs.data = torch.tensor([0.1, 0.2, 0.3])
            output.prompt_token_ids = [1, 2, 3]
            yield output

        handler.engine_client.encode = fake_encode

        request = {"input": "hello", "model": "test-model"}
        _ = [r async for r in handler.generate(request, context)]

        request = {
            "input": [1, 2, 3],
            "model": "test-model",
            "truncate_prompt_tokens": 2,
        }
        _ = [r async for r in handler.generate(request, context)]

        assert prompts[0] == "hello"
        assert prompts[1]["prompt_token_ids"] == [1, 2, 3]

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_oversized_dimensions_raises(self):
        """When vLLM silently clamps an oversized ``dimensions`` request (a
        model enabled via ``--hf-overrides '{"is_matryoshka": true}'`` with no
        ``matryoshka_dimensions`` list), the handler raises a clear error
        instead of returning a shorter-than-requested vector.
        """
        handler = self._make_embedding_handler()
        context = self._make_context()

        async def fake_encode(prompt, pooling_params, request_id):
            output = MagicMock()
            # vLLM clamped to the model's native size (3 dims here) even though
            # 2048 was requested.
            output.outputs.data = torch.tensor([0.1, 0.2, 0.3])
            output.prompt_token_ids = [1, 2, 3]
            yield output

        handler.engine_client.encode = fake_encode

        request = {"input": ["hello"], "model": "test-model", "dimensions": 2048}
        with pytest.raises(
            mod.InvalidArgument, match="exceeds model embedding dimension"
        ):
            async for _ in handler.generate(request, context):
                pass


class TestEmbeddingWorkerHandlerChatInput:
    """Chat-style (``messages``) embedding requests are rendered by vLLM's
    renderer and the rendered prompts are encoded unchanged, one per
    conversation."""

    IMAGE_CONVERSATION = [
        {
            "role": "document",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,AAAA"},
                },
                {"type": "text", "text": "a chart"},
            ],
        }
    ]
    AUDIO_CONVERSATION = [
        {
            "role": "user",
            "content": [
                {
                    "type": "input_audio",
                    "input_audio": {"data": "AAAA", "format": "wav"},
                }
            ],
        }
    ]

    def _make_handler(self, custom_jinja_template=None):
        with patch.object(mod, "VllmEngineMonitor"):
            handler = mod.EmbeddingWorkerHandler(
                runtime=MagicMock(),
                engine=MagicMock(),
                config=MagicMock(
                    served_model_name="test-model",
                    custom_jinja_template=custom_jinja_template,
                ),
                shutdown_event=None,
            )
        handler.engine_client = MagicMock()
        handler.engine_client.abort = AsyncMock()
        handler.engine_client.model_config.multimodal_config = None
        handler.engine_client.renderer.tokenizer = object()
        encoded: list = []

        async def fake_encode(prompt, pooling_params, request_id):
            encoded.append((prompt, pooling_params))
            output = MagicMock()
            output.outputs.data = torch.tensor([float(prompt["index"]), 0.5])
            output.prompt_token_ids = prompt["prompt_token_ids"]
            yield output

        handler.engine_client.encode = fake_encode
        return handler, encoded

    @staticmethod
    def _make_context(stopped: Optional[asyncio.Future] = None) -> MagicMock:
        """Like the real Context, each ``async_killed_or_stopped()`` call
        returns a new future; the first one is ``stopped`` when given."""
        loop = asyncio.get_running_loop()
        first = [stopped] if stopped is not None else []
        context = MagicMock()
        context.id.return_value = "test-req"
        context.async_killed_or_stopped.side_effect = lambda: (
            first.pop() if first else loop.create_future()
        )
        return context

    @staticmethod
    def _rendered(conversations):
        # Stand-ins for vLLM's rendered engine inputs; image and audio
        # placeholders expand to several prompt tokens each.
        return list(conversations), [
            {"index": i, "prompt_token_ids": list(range(10 + i))}
            for i in range(len(conversations))
        ]

    async def _generate(self, handler, request, context=None):
        tok_params = object()
        with (
            patch(
                "vllm.entrypoints.pooling.embed.protocol.EmbeddingChatRequest.build_tok_params",
                return_value=tok_params,
            ),
            patch(
                "vllm.entrypoints.pooling.embed.protocol.EmbeddingBatchChatRequest.build_tok_params",
                return_value=tok_params,
            ),
        ):
            responses = [
                r
                async for r in handler.generate(
                    request, context or self._make_context()
                )
            ]
        return responses, tok_params

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_conversation_is_rendered_and_encoded(self):
        handler, encoded = self._make_handler()
        render = AsyncMock(
            side_effect=lambda convs, *_, **_kwargs: self._rendered(convs)
        )
        handler.engine_client.renderer.render_chat_async = render

        responses, tok_params = await self._generate(
            handler,
            {
                "model": "test-model",
                "messages": self.IMAGE_CONVERSATION,
                "dimensions": 2,
            },
        )

        conversations, chat_params, passed_tok_params = render.await_args.args
        assert len(conversations) == 1
        assert conversations[0][0]["role"] == "document"
        assert chat_params.chat_template is None  # the model's own template
        assert passed_tok_params is tok_params
        assert render.await_args.kwargs == {"skip_mm_cache": True}
        # The rendered prompt reaches the engine unchanged, as an embed task.
        assert [prompt for prompt, _ in encoded] == [
            {"index": 0, "prompt_token_ids": list(range(10))}
        ]
        assert encoded[0][1].task == "embed"
        assert encoded[0][1].dimensions == 2

        assert len(responses) == 1
        response = responses[0]
        assert [item["index"] for item in response["data"]] == [0]
        assert response["data"][0]["embedding"] == mod._encode_floats_to_base64(
            [0.0, 0.5]
        )
        assert response["usage"] == {"prompt_tokens": 10, "total_tokens": 10}

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_batch_keeps_conversation_order(self):
        handler, encoded = self._make_handler()
        render = AsyncMock(
            side_effect=lambda convs, *_, **_kwargs: self._rendered(convs)
        )
        handler.engine_client.renderer.render_chat_async = render

        responses, _ = await self._generate(
            handler,
            {
                "model": "test-model",
                "messages": [self.IMAGE_CONVERSATION, self.AUDIO_CONVERSATION],
            },
        )

        conversations = render.await_args.args[0]
        assert [conv[0]["role"] for conv in conversations] == ["document", "user"]
        assert len(encoded) == 2
        data = responses[0]["data"]
        assert [item["index"] for item in data] == [0, 1]
        assert data[1]["embedding"] == mod._encode_floats_to_base64([1.0, 0.5])
        assert responses[0]["usage"]["prompt_tokens"] == 10 + 11

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_custom_jinja_template_is_used(self, tmp_path):
        template = tmp_path / "embed.jinja"
        template.write_text("{{ messages[0]['content'] }}")
        handler, _ = self._make_handler(custom_jinja_template=str(template))
        render = AsyncMock(
            side_effect=lambda convs, *_, **_kwargs: self._rendered(convs)
        )
        handler.engine_client.renderer.render_chat_async = render

        await self._generate(
            handler,
            {
                "model": "test-model",
                "messages": [{"role": "query", "content": "hello"}],
            },
        )

        chat_params = render.await_args.args[1]
        assert chat_params.chat_template == "{{ messages[0]['content'] }}"

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_invalid_message_is_rejected_before_encoding(self):
        handler, encoded = self._make_handler()
        handler.engine_client.renderer.render_chat_async = AsyncMock()

        with pytest.raises(mod.InvalidArgument, match="content"):
            await self._generate(
                handler,
                {"model": "test-model", "messages": [{"role": "user", "content": 5}]},
            )
        handler.engine_client.renderer.render_chat_async.assert_not_awaited()
        assert encoded == []

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    @pytest.mark.parametrize(
        ("case", "expected_status"),
        [
            ("text_only_model", None),
            ("unsupported_modality", 400),
            ("media_not_loadable", 422),
        ],
    )
    async def test_vllm_rejection_is_a_client_error(self, case, expected_status):
        """vLLM's rejection is a client error, not a 500. Typed vLLM client
        errors keep their status through the shared mapper, as on the other
        vLLM paths, so a media URL that can't be loaded is a 422; other
        validation failures are InvalidArgument with vLLM's message."""
        from vllm.exceptions import VLLMUnprocessableEntityError, VLLMValidationError

        error = {
            # vLLM on a text-only model given media (a plain ValueError).
            "text_only_model": ValueError("test-model is not a multimodal model"),
            # vLLM on a model without the modality.
            "unsupported_modality": VLLMValidationError(
                "At most 0 audio(s) may be provided in one prompt.",
                parameter="audio",
            ),
            # vLLM when a media URL returns 404.
            "media_not_loadable": VLLMUnprocessableEntityError(
                "Failed to load media from URL", parameter="image_url"
            ),
        }[case]
        handler, encoded = self._make_handler()
        handler.engine_client.renderer.render_chat_async = AsyncMock(side_effect=error)

        expected_type = mod.InvalidArgument if expected_status is None else HttpError
        with pytest.raises(expected_type) as exc_info:
            await self._generate(
                handler,
                {"model": "test-model", "messages": self.AUDIO_CONVERSATION},
            )
        if expected_status is not None:
            assert exc_info.value.code == expected_status
        assert str(error) in str(exc_info.value)
        assert exc_info.value.__cause__ is error
        assert encoded == []

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_engine_rejection_is_a_client_error(self):
        """A conversation that renders but that the engine rejects (e.g. an
        embedding template that renders roles it doesn't know as an empty
        prompt) is a 400, as with ``vllm serve``, not a 500."""
        from vllm.exceptions import VLLMValidationError

        error = VLLMValidationError(
            "The decoder prompt cannot be empty", parameter="prompt"
        )
        handler, _ = self._make_handler()
        handler.engine_client.renderer.render_chat_async = AsyncMock(
            side_effect=lambda convs, *_, **_kwargs: self._rendered(convs)
        )

        async def rejecting_encode(**_kwargs):
            raise error
            yield  # pragma: no cover - makes this an async generator

        handler.engine_client.encode = rejecting_encode

        with pytest.raises(HttpError) as exc_info:
            await self._generate(
                handler,
                {
                    "model": "test-model",
                    "messages": [{"role": "query", "content": "hello"}],
                },
            )
        assert exc_info.value.code == 400
        assert str(error) in str(exc_info.value)
        assert exc_info.value.__cause__ is error

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    @pytest.mark.parametrize("signal", ["request_stopped", "worker_shutdown"])
    async def test_stop_during_render_cancels_it_and_skips_encoding(self, signal):
        """A client disconnect or worker shutdown while the media is still
        being loaded cancels the render instead of leaving it running until
        it finishes or times out, and nothing is encoded."""
        handler, encoded = self._make_handler()
        handler.shutdown_event = asyncio.Event()
        stopped = asyncio.get_running_loop().create_future()
        render_started = asyncio.Event()
        render_cancelled = asyncio.Event()

        async def blocked_render(conversations, *_, **kwargs):
            assert kwargs["skip_mm_cache"] is True
            if render_started.is_set():
                return self._rendered(conversations)
            render_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                render_cancelled.set()
                raise

        handler.engine_client.renderer.render_chat_async = blocked_render
        generate = asyncio.create_task(
            self._generate(
                handler,
                {"model": "test-model", "messages": self.IMAGE_CONVERSATION},
                context=self._make_context(stopped),
            )
        )
        await render_started.wait()

        if signal == "request_stopped":
            stopped.set_result(True)
            # Not an empty stream, which would aggregate to a successful
            # response with no embeddings.
            with pytest.raises(mod.Cancelled):
                await generate
        else:
            handler.shutdown_event.set()
            with pytest.raises(mod.EngineShutdown):
                await generate
        assert render_cancelled.is_set()
        assert encoded == []
        handler.shutdown_event.clear()
        await self._generate(
            handler,
            {"model": "test-model", "messages": self.IMAGE_CONVERSATION},
        )
        assert len(encoded) == 1

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    @pytest.mark.parametrize("seed_outcome", ["success", "cancelled", "rejected"])
    async def test_client_uuid_reuse_after_render(self, seed_outcome):
        handler, encoded = self._make_handler()
        sender = set()
        receiver = set()
        pending_invalidations = set()
        started = asyncio.Event()
        release = asyncio.Event()
        stopped = asyncio.get_running_loop().create_future()
        calls = 0

        def invalidate(hashes):
            pending_invalidations.update(hashes)

        handler.engine_client.renderer.queue_mm_cache_invalidations = invalidate

        async def render(conversations, *_args, skip_mm_cache):
            nonlocal calls
            assert skip_mm_cache is False
            sender.difference_update(pending_invalidations)
            pending_invalidations.clear()
            part = conversations[0][0]["content"][0]
            image_hash = part["uuid"]
            has_data = part.get("image_url") is not None
            if image_hash not in sender and not has_data:
                raise ValueError("UUID is missing from the sender cache")
            kwargs = None if image_hash in sender else "image-data"
            sender.add(image_hash)
            calls += 1
            if seed_outcome == "cancelled" and calls == 1:
                started.set()
                await release.wait()
            return conversations, [
                {
                    "index": 0,
                    "prompt_token_ids": [1, 2],
                    "mm_hashes": {"image": [image_hash]},
                    "mm_kwargs": {"image": [kwargs]},
                }
            ]

        async def encode(prompt, pooling_params, request_id):
            if seed_outcome == "rejected" and calls == 1:
                raise mod.InvalidArgument("rejected before the engine")
            image_hash = prompt["mm_hashes"]["image"][0]
            if prompt["mm_kwargs"]["image"][0] is None:
                assert image_hash in receiver
            receiver.add(image_hash)
            encoded.append(prompt)
            output = MagicMock()
            output.outputs.data = torch.tensor([0.0, 0.5])
            output.prompt_token_ids = prompt["prompt_token_ids"]
            yield output

        handler.engine_client.renderer.render_chat_async = render
        handler.engine_client.encode = encode
        image = {
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64,AAAA"},
            "uuid": "image-a",
        }
        request = {
            "model": "test-model",
            "messages": [{"role": "user", "content": [image]}],
        }
        if seed_outcome == "cancelled":
            generation = asyncio.create_task(
                self._generate(handler, request, self._make_context(stopped))
            )
            await started.wait()
            stopped.set_result(True)
            asyncio.get_running_loop().call_soon(release.set)
            with pytest.raises(mod.Cancelled):
                await generation
            assert encoded == []
            assert pending_invalidations == {"image-a"}
        elif seed_outcome == "rejected":
            with pytest.raises(mod.InvalidArgument):
                await self._generate(handler, request)
            assert encoded == []
            assert pending_invalidations == {"image-a"}

        # A successful request sends the data, even after a canceled seed.
        await self._generate(handler, request)
        image.pop("image_url")
        await self._generate(handler, request)
        assert len(encoded) == 2
        assert encoded[0]["mm_kwargs"]["image"] == ["image-data"]
        assert encoded[1]["mm_kwargs"]["image"] == [None]
        assert receiver == {"image-a"}
        assert pending_invalidations == set()


class TestRLAdminRouteHardening:
    """Regressions for the codex round-2 RL admin fixes."""

    @pytest.mark.asyncio
    async def test_admin_rejects_non_dict_body(self):
        handler = _make_handler()
        handler.engine_client = MagicMock()
        for body in ([], "x", 5, ["pause"]):
            for fn in (
                handler.pause_generation,
                handler.resume_generation,
                handler.flush_cache,
                handler.abort_request,
                handler.get_weight_version,
                handler.set_weight_version,
            ):
                resp = await fn(body)
                assert resp["status"] == "error", (fn.__name__, body, resp)
                assert "JSON object" in resp["message"]

    @pytest.mark.asyncio
    async def test_keep_pause_rejects_active_lora_requests(self):
        handler = _make_handler()
        handler._pause_lock = asyncio.Lock()
        handler._paused = False
        handler._lora_state = mod.LoRAState()
        handler.engine_client = MagicMock()
        handler.engine_client.pause_generation = AsyncMock()
        handler._lora_state.begin_request("adapterA")

        resp = await handler.pause_generation({"mode": "keep"})

        assert resp["status"] == "error"
        assert "active LoRA requests" in resp["message"]
        handler.engine_client.pause_generation.assert_not_awaited()
        handler._lora_state.end_request("adapterA")

    @pytest.mark.asyncio
    async def test_distributed_update_can_match_async_rl_semantics(self):
        handler = _make_handler()
        handler._pause_lock = asyncio.Lock()
        handler._paused = False
        handler.engine_client = MagicMock()
        handler.engine_client.collective_rpc = AsyncMock()
        handler.engine_client.reset_prefix_cache = AsyncMock()

        resp = await handler.update_weights_from_distributed(
            {
                "allow_unpaused": True,
                "reset_prefix_cache": False,
                "engine_rpc": "update_weights",
                "weight_version": 7,
                "update_info": {"names": ["weight"]},
            }
        )

        assert resp == {"status": "ok", "version": 7, "version_declared": True}
        handler.engine_client.collective_rpc.assert_awaited_once_with(
            "update_weights",
            kwargs={"update_info": {"names": ["weight"]}},
        )
        handler.engine_client.reset_prefix_cache.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_distributed_update_rejects_unpaused_cache_reset(self):
        handler = _make_handler()
        handler._pause_lock = asyncio.Lock()
        handler._paused = False
        handler.engine_client = MagicMock()
        handler.engine_client.collective_rpc = AsyncMock()
        handler.engine_client.reset_prefix_cache = AsyncMock()

        resp = await handler.update_weights_from_distributed(
            {"allow_unpaused": True, "engine_rpc": "update_weights"}
        )

        assert resp["status"] == "error"
        assert "cannot reset the prefix cache" in resp["message"]
        handler.engine_client.collective_rpc.assert_not_awaited()
        handler.engine_client.reset_prefix_cache.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_distributed_update_preserves_safe_defaults(self):
        handler = _make_handler()
        handler._pause_lock = asyncio.Lock()
        handler.engine_client = MagicMock()
        handler.engine_client.collective_rpc = AsyncMock()
        handler.engine_client.reset_prefix_cache = AsyncMock()

        handler._paused = False
        resp = await handler.update_weights_from_distributed({})
        assert resp["status"] == "error"
        handler.engine_client.collective_rpc.assert_not_awaited()

        handler._paused = True
        resp = await handler.update_weights_from_distributed(
            {"engine_rpc": "finish_weight_update"}
        )
        assert resp["status"] == "ok"
        handler.engine_client.collective_rpc.assert_awaited_once_with(
            "finish_weight_update", kwargs={}
        )
        handler.engine_client.reset_prefix_cache.assert_awaited_once_with()

    @staticmethod
    def _make_rl_handler():
        handler = _make_handler()
        handler._pause_lock = asyncio.Lock()
        handler._paused = False
        handler.engine_client = MagicMock()
        handler.engine_client.collective_rpc = AsyncMock()
        handler.engine_client.reset_prefix_cache = AsyncMock()
        return handler

    @pytest.mark.asyncio
    async def test_get_weight_version_reports_undeclared_before_any_update(self):
        config = _make_config(enable_multimodal=False)
        config.custom_encoder_class = None
        with patch.object(mod, "VllmEngineMonitor"):
            handler = mod.DecodeWorkerHandler(
                runtime=MagicMock(),
                config=config,
                engine=MagicMock(),
                default_sampling_params={},
            )

        resp = await handler.get_weight_version({})

        assert resp["status"] == "ok"
        assert resp["version_declared"] is False
        assert resp["version"] is None

    @staticmethod
    def _constructed_handler(load_format):
        config = _make_config(enable_multimodal=False)
        config.custom_encoder_class = None
        config.engine_args.load_format = load_format
        with patch.object(mod, "VllmEngineMonitor"):
            return mod.DecodeWorkerHandler(
                runtime=MagicMock(),
                config=config,
                engine=MagicMock(),
                default_sampling_params={},
            )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("load_format", "desired"),
        [
            ("modelexpress", "policy-7"),
            ("mx", "policy-8"),
        ],
    )
    async def test_modelexpress_rl_startup_declares_the_desired_version(
        self, monkeypatch, load_format, desired
    ):
        envs = {
            "modelexpress.envs": SimpleNamespace(MX_LOAD_STRATEGY_CHAIN="RL"),
            "modelexpress_rl.envs": SimpleNamespace(
                MX_REFIT_DESIRED_VERSION_UID=desired
            ),
        }
        import_module = MagicMock(side_effect=envs.__getitem__)
        monkeypatch.setattr(mod.importlib, "import_module", import_module)

        handler = self._constructed_handler(load_format)

        assert import_module.call_args_list == [
            call("modelexpress.envs"),
            call("modelexpress_rl.envs"),
        ]
        assert await handler.get_weight_version({}) == {
            "status": "ok",
            "version": desired,
            "version_declared": True,
        }

    @pytest.mark.asyncio
    async def test_startup_version_stays_undeclared_without_rl_policy_attributes(
        self, monkeypatch
    ):
        envs = {
            "modelexpress.envs": SimpleNamespace(),
            "modelexpress_rl.envs": SimpleNamespace(),
        }
        monkeypatch.setattr(
            mod.importlib, "import_module", MagicMock(side_effect=envs.__getitem__)
        )

        handler = self._constructed_handler("modelexpress")

        resp = await handler.get_weight_version({})
        assert resp["version_declared"] is False
        assert resp["version"] is None

    @pytest.mark.asyncio
    async def test_startup_version_stays_undeclared_without_rl_loader_support(
        self, monkeypatch
    ):
        monkeypatch.setattr(
            mod.importlib,
            "import_module",
            MagicMock(
                side_effect=ModuleNotFoundError(
                    "ModelExpress is not installed", name="modelexpress"
                )
            ),
        )

        handler = self._constructed_handler("modelexpress")

        resp = await handler.get_weight_version({})
        assert resp["version_declared"] is False
        assert resp["version"] is None

    def test_modelexpress_startup_propagates_broken_install(self, monkeypatch):
        monkeypatch.setattr(
            mod.importlib,
            "import_module",
            MagicMock(side_effect=RuntimeError("incompatible grpcio")),
        )

        with pytest.raises(RuntimeError, match="incompatible grpcio"):
            self._constructed_handler("modelexpress")

    def test_startup_version_reads_declared_load_format_directly(self, monkeypatch):
        config = _make_config(enable_multimodal=False)
        config.engine_args = SimpleNamespace()
        import_module = MagicMock()
        monkeypatch.setattr(mod.importlib, "import_module", import_module)

        with pytest.raises(AttributeError):
            mod._modelexpress_startup_weight_version(config)
        import_module.assert_not_called()

    @pytest.mark.asyncio
    async def test_non_modelexpress_startup_does_not_import_modelexpress(
        self, monkeypatch
    ):
        import_module = MagicMock(side_effect=RuntimeError("incompatible grpcio"))
        monkeypatch.setattr(mod.importlib, "import_module", import_module)

        handler = self._constructed_handler("auto")

        import_module.assert_not_called()
        resp = await handler.get_weight_version({})
        assert resp["version_declared"] is False
        assert resp["version"] is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("load_format", "chain", "desired"),
        [
            # The INFERENCE chain ignores the desired version and loads base weights.
            ("modelexpress", "INFERENCE", "policy-7"),
            ("modelexpress", "RL", None),
        ],
    )
    async def test_startup_version_stays_undeclared_without_the_rl_loader(
        self, monkeypatch, load_format, chain, desired
    ):
        envs = {
            "modelexpress.envs": SimpleNamespace(MX_LOAD_STRATEGY_CHAIN=chain),
            "modelexpress_rl.envs": SimpleNamespace(
                MX_REFIT_DESIRED_VERSION_UID=desired
            ),
        }
        monkeypatch.setattr(
            mod.importlib, "import_module", MagicMock(side_effect=envs.__getitem__)
        )

        handler = self._constructed_handler(load_format)

        resp = await handler.get_weight_version({})
        assert resp["version_declared"] is False
        assert resp["version"] is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("version", [None, 7, "policy-43"])
    async def test_set_weight_version_declares_without_touching_the_engine(
        self, version
    ):
        handler = self._make_rl_handler()

        resp = await handler.set_weight_version({"weight_version": version})

        assert resp == {"status": "ok", "version": version}
        assert await handler.get_weight_version({}) == {
            "status": "ok",
            "version": version,
            "version_declared": True,
        }
        handler.engine_client.collective_rpc.assert_not_awaited()
        handler.engine_client.reset_prefix_cache.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_set_weight_version_rejects_a_missing_version(self):
        handler = self._make_rl_handler()

        resp = await handler.set_weight_version({})

        assert resp["status"] == "error"
        assert (await handler.get_weight_version({}))["version_declared"] is False

    @pytest.mark.asyncio
    @pytest.mark.parametrize("version", [None, "initial", "unknown"])
    @pytest.mark.parametrize(
        ("route", "body"),
        [
            ("update_weights_from_disk", {"model_path": "/models/checkpoint-42"}),
            ("update_weights_from_distributed", {"engine_rpc": "update_weights"}),
        ],
    )
    async def test_explicit_version_is_declared(self, route, body, version):
        handler = self._make_rl_handler()
        handler._paused = True

        response = await getattr(handler, route)({**body, "weight_version": version})

        assert response == {
            "status": "ok",
            "version": version,
            "version_declared": True,
        }
        assert await handler.get_weight_version({}) == {
            "status": "ok",
            "version": version,
            "version_declared": True,
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "version",
        [mod._WEIGHT_VERSION_UNDECLARED, None, "policy-42"],
        ids=["undeclared", "declared-null", "declared-string"],
    )
    @pytest.mark.parametrize(
        ("route", "body"),
        [
            ("update_weights_from_disk", {"model_path": "/models/checkpoint-43"}),
            ("update_weights_from_distributed", {"engine_rpc": "update_weights"}),
        ],
    )
    async def test_update_without_a_version_preserves_declaration(
        self, route, body, version
    ):
        handler = self._make_rl_handler()
        handler._paused = True
        if version is not mod._WEIGHT_VERSION_UNDECLARED:
            await handler.set_weight_version({"weight_version": version})
        previous = await handler.get_weight_version({})

        response = await getattr(handler, route)(body)

        assert response == {
            "status": "ok",
            "version": "unknown",
            "version_declared": False,
        }
        assert await handler.get_weight_version({}) == previous

    @pytest.mark.asyncio
    async def test_init_weights_update_group_succeeds_within_timeout(self):
        handler = _make_handler()
        handler._pause_lock = asyncio.Lock()
        handler.engine_client = MagicMock()
        handler.engine_client.collective_rpc = AsyncMock()

        resp = await handler.init_weights_update_group(
            {
                "engine_rpc": "init_weight_transfer_engine",
                "init_info": {"master_address": "trainer", "master_port": 29500},
            }
        )

        assert resp == {
            "status": "ok",
            "message": "Weight update group initialized",
        }
        handler.engine_client.collective_rpc.assert_awaited_once_with(
            "init_weight_transfer_engine",
            kwargs={
                "init_info": {
                    "master_address": "trainer",
                    "master_port": 29500,
                }
            },
        )
        assert not handler._pause_lock.locked()

    def test_init_weights_update_group_timeout_defaults_to_30_seconds(
        self, monkeypatch
    ):
        monkeypatch.delenv("DYN_RL_INIT_WEIGHTS_TIMEOUT_S", raising=False)

        assert mod._rl_init_weights_timeout_s() == 30.0

    @pytest.mark.asyncio
    @pytest.mark.timeout(5)
    async def test_init_weights_update_group_timeout_exits_worker(self, monkeypatch):
        handler = _make_handler()
        handler._pause_lock = asyncio.Lock()
        handler.runtime = MagicMock()
        handler.engine_client = MagicMock()

        rpc_cancelled = asyncio.Event()

        async def blocked_rpc(*_args, **_kwargs):
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                rpc_cancelled.set()
                raise

        handler.engine_client.collective_rpc = AsyncMock(side_effect=blocked_rpc)
        monkeypatch.setenv("DYN_RL_INIT_WEIGHTS_TIMEOUT_S", "0.01")
        exit_mock = MagicMock(side_effect=SystemExit(1))
        monkeypatch.setattr(mod.os, "_exit", exit_mock)

        with pytest.raises(SystemExit) as exc_info:
            await handler.init_weights_update_group(
                {"engine_rpc": "init_weight_transfer_engine"}
            )

        assert exc_info.value.code == 1
        assert rpc_cancelled.is_set()
        handler.runtime.shutdown.assert_called_once_with()
        exit_mock.assert_called_once_with(1)

    @pytest.mark.asyncio
    async def test_init_weights_update_group_returns_inner_timeout_error(
        self, monkeypatch
    ):
        handler = _make_handler()
        handler._pause_lock = asyncio.Lock()
        handler.runtime = MagicMock()
        handler.engine_client = MagicMock()
        handler.engine_client.collective_rpc = AsyncMock(
            side_effect=TimeoutError("transport timed out")
        )
        exit_mock = MagicMock(side_effect=SystemExit(1))
        monkeypatch.setattr(mod.os, "_exit", exit_mock)

        resp = await handler.init_weights_update_group(
            {"engine_rpc": "init_weight_transfer_engine"}
        )

        assert resp == {"status": "error", "message": "transport timed out"}
        handler.runtime.shutdown.assert_not_called()
        exit_mock.assert_not_called()
        assert not handler._pause_lock.locked()

    @pytest.mark.asyncio
    async def test_init_weights_update_group_engine_dead_exits_worker(
        self, monkeypatch
    ):
        from vllm.v1.engine.exceptions import EngineDeadError

        handler = _make_handler()
        handler._pause_lock = asyncio.Lock()
        handler.runtime = MagicMock()
        handler.engine_client = MagicMock()
        handler.engine_client.collective_rpc = AsyncMock(
            side_effect=EngineDeadError("engine dead")
        )
        exit_mock = MagicMock(side_effect=SystemExit(1))
        monkeypatch.setattr(mod.os, "_exit", exit_mock)

        with pytest.raises(SystemExit) as exc_info:
            await handler.init_weights_update_group(
                {"engine_rpc": "init_weight_transfer_engine"}
            )

        assert exc_info.value.code == 1
        handler.runtime.shutdown.assert_called_once_with()
        exit_mock.assert_called_once_with(1)

    @pytest.mark.asyncio
    async def test_init_weights_update_group_returns_ordinary_errors(self):
        handler = _make_handler()
        handler._pause_lock = asyncio.Lock()
        handler.runtime = MagicMock()
        handler.engine_client = MagicMock()
        handler.engine_client.collective_rpc = AsyncMock(
            side_effect=RuntimeError("init failed")
        )

        resp = await handler.init_weights_update_group(
            {"engine_rpc": "init_weight_transfer_engine"}
        )

        assert resp == {"status": "error", "message": "init failed"}
        handler.runtime.shutdown.assert_not_called()
        assert not handler._pause_lock.locked()

    @pytest.mark.asyncio
    async def test_abort_request_aborts_engine_directly(self):
        handler = _make_handler()
        handler.engine_client = MagicMock()
        handler.engine_client.abort = AsyncMock()

        resp = await handler.abort_request({"request_id": "req-x"})

        handler.engine_client.abort.assert_awaited_once_with("req-x")
        assert resp == {"status": "ok", "request_id": "req-x"}

    @pytest.mark.asyncio
    async def test_abort_request_reports_engine_abort_failure(self):
        handler = _make_handler()
        handler.engine_client = MagicMock()
        handler.engine_client.abort = AsyncMock(side_effect=RuntimeError("boom"))

        resp = await handler.abort_request({"request_id": "req-y"})

        assert resp["status"] == "error"
        assert "boom" in resp["message"]
