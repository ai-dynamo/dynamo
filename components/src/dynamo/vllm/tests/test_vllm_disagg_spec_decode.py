# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Disaggregated speculative decoding in the in-process vLLM worker's handlers: a Topology A
prefill (target and draft) and a Topology B target decoder. The rules themselves are tested
in ``test_disagg_spec_decode.py``."""

import asyncio
import importlib
import json
from contextlib import asynccontextmanager, nullcontext
from types import SimpleNamespace
from typing import Optional
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest

import dynamo.llm as dynamo_llm
import dynamo.vllm.handlers as mod
from dynamo.llm.exceptions import BackendProtocol, InvalidArgument
from dynamo.vllm import disagg_spec_decode
from dynamo.vllm.constants import DisaggregationMode, EmbeddingTransferMode
from dynamo.vllm.health_check import (
    VllmHealthCheckPayload,
    VllmPrefillHealthCheckPayload,
)
from dynamo.vllm.kv_connector_protocols import NixlConnectorProtocol
from dynamo.vllm.multimodal_utils.protocol import PatchedTokensPrompt
from dynamo.vllm.multimodal_utils.request_processor import (
    PreparedMultimodalInput,
    VllmMultimodalRequestProcessor,
)
from dynamo.vllm.tests.test_disagg_spec_decode import descriptor
from dynamo.vllm.tests.test_vllm_backend_args import create_config

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.gpu_0,
]

SESSION_DECODER = {
    "model_role": "target",
    "draft_model": "draft-model",
    "disagg_spec_decode": {"version": 1, "order": "session"},
    "spec_decode_draft_decoder": "dd-0",
    "spec_decode_descriptor_key": "session_descriptor",
}
DRAFT_PREFILL = {"model_role": "draft", "disagg_spec_decode": {"version": 1}}
STAGED_KV = {"remote_engine_id": "prefill-0", "remote_block_ids": [[0, 1]]}


def _config(mode: str, **spec):
    config = MagicMock()
    config.model = "test-model"
    config.disaggregation_mode = getattr(DisaggregationMode, mode)
    config.embedding_transfer_mode = EmbeddingTransferMode.LOCAL
    config.enable_multimodal = False
    config.enable_rl = False
    config.artifact_router_profile = None
    config.multimodal_embedding_cache_capacity_gb = 0
    fields = dict.fromkeys(
        [
            "model_role",
            "draft_model",
            "disagg_spec_decode",
            "spec_decode_draft_decoder",
            "spec_decode_descriptor_key",
        ]
    )
    fields.update(spec)
    for name, value in fields.items():
        setattr(config, name, value)
    return config


def _context(stopped: bool = False):
    context = MagicMock()
    context.id.return_value = "req-1"
    context.is_stopped.return_value = stopped
    context.is_killed.return_value = False
    context.trace_headers.return_value = None
    context.async_killed_or_stopped.side_effect = (
        lambda: asyncio.get_running_loop().create_future()
    )
    return context


def _request(block=None, **fields):
    request = {
        "token_ids": [1, 2, 3],
        "sampling_options": {},
        "stop_conditions": {"max_tokens": 4},
        "output_options": {},
        "model": "test-model",
        **fields,
    }
    if block is not None:
        request["extra_args"] = {disagg_spec_decode.BLOCK_KEY: block}
    return request


def _session(draft_decoder: Optional[str] = "dd-0"):
    """A session's block; without ``draft_decoder`` when ``draft_decoder`` is ``None``."""
    block = {"version": 1, "descriptor": descriptor()}
    if draft_decoder is not None:
        block["draft_decoder"] = draft_decoder
    return block


#: The block of a release request.
RELEASE = {"version": 1, "release_only": True}


def _handoff():
    return {"disaggregated_params": {"kv_transfer_params": dict(STAGED_KV)}}


# ── Topology A prefill ─────────────────────────────────────────────────


def _prefill_handler(config):
    async def prepare_input(request, *args):
        return PreparedMultimodalInput(
            request=dict(request), multi_modal_data=None, mm_processor_kwargs=None
        )

    def base_init(self, *args, **kwargs):
        self._multimodal_request_processor = SimpleNamespace(
            initialize_prefill_handoff=MagicMock(),
            validate_multimodal_request=MagicMock(),
            prepare_input=AsyncMock(side_effect=prepare_input),
            build_prefill_handoff=MagicMock(return_value=None),
        )

    with patch.object(mod.BaseWorkerHandler, "__init__", base_init):
        handler = mod.PrefillWorkerHandler(
            runtime=MagicMock(),
            config=config,
            engine=MagicMock(),
            default_sampling_params={},
        )
    handler.config = config
    handler.default_sampling_params = {}
    handler.model_max_len = 4096
    handler._resolve_lora_request = MagicMock(return_value=None)
    handler._build_prompt_from_request = MagicMock(
        return_value={"prompt_token_ids": [1, 2, 3]}
    )

    @asynccontextmanager
    async def abort_monitor(*args, **kwargs):
        yield

    handler._abort_monitor = abort_monitor
    response = MagicMock()
    response.prompt_token_ids = [1, 2, 3]
    response.prompt_logprobs = None
    response.outputs = [SimpleNamespace(token_ids=[2])]
    response.num_cached_tokens = 0
    response.finished = True
    response.metrics = None
    response.kv_transfer_params = dict(STAGED_KV)

    async def generate(*args, **kwargs):
        yield response

    handler.engine_client = SimpleNamespace(
        generate=MagicMock(side_effect=generate), vllm_config=object()
    )
    return handler


async def _prefill(handler, request):
    return [chunk async for chunk in handler.generate(request, _context())]


@pytest.mark.asyncio
@pytest.mark.parametrize("admission", [None, {"disaggregated_params": "decoder-0"}])
async def test_a_draft_prefill_refuses_a_request_without_an_admission(admission):
    handler = _prefill_handler(_config("PREFILL", **DRAFT_PREFILL))
    request = _request({"version": 1, "model": "draft-model"})
    if admission is not None:
        request["decode_admission"] = admission

    with pytest.raises(InvalidArgument, match="needs a decode admission"):
        await _prefill(handler, request)
    handler.engine_client.generate.assert_not_called()


@pytest.mark.asyncio
async def test_a_draft_prefill_passes_its_admission_to_the_connector():
    handler = _prefill_handler(_config("PREFILL", **DRAFT_PREFILL))
    admission = {"kv_transfer_params": {"push_to": "decoder-0"}}
    request = _request(
        {"version": 1, "model": "draft-model"},
        decode_admission={"disaggregated_params": admission},
    )
    protocol = MagicMock(spec=mod.KvConnectorProtocol)
    protocol.prefill_request_kv_transfer_params.return_value = {
        "do_remote_decode": True
    }
    protocol.decode_admission_kv_transfer_params.return_value = {"to": "decoder-0"}
    protocol.decode_request_kv_transfer_params.return_value = None
    with patch.object(mod, "make_kv_connector_protocol", return_value=protocol):
        await _prefill(handler, request)

    protocol.decode_admission_kv_transfer_params.assert_called_once_with(admission)
    sampling = handler.engine_client.generate.call_args.args[1]
    assert sampling.extra_args["kv_transfer_params"] == {
        "do_remote_decode": True,
        "to": "decoder-0",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("block", [None, {"version": 1, "model": "test-model"}])
async def test_a_target_prefill_runs_a_request_without_an_admission_as_a_plain_prefill(
    block,
):
    # A target prefill registers no role and no block. With the default connector
    # protocol (NIXL), it asks vLLM to keep the prompt's KV for a decode worker to pull,
    # and hands the decode worker the blocks to pull, as any plain prefill does.
    handler = _prefill_handler(_config("PREFILL"))
    protocol = NixlConnectorProtocol(None)
    with patch.object(mod, "make_kv_connector_protocol", return_value=protocol):
        chunks = await _prefill(handler, _request(block))

    sampling = handler.engine_client.generate.call_args.args[1]
    assert (
        sampling.extra_args["kv_transfer_params"]
        == protocol.prefill_request_kv_transfer_params()
    )
    assert sampling.max_tokens == 1
    assert chunks[0]["disaggregated_params"]["kv_transfer_params"] == STAGED_KV


@pytest.mark.asyncio
@pytest.mark.parametrize("spec", [{}, DRAFT_PREFILL], ids=["target", "draft"])
async def test_every_prefill_refuses_a_block_at_an_unknown_version(spec):
    handler = _prefill_handler(_config("PREFILL", **spec))
    request = _request(
        {"version": 2, "model": "test-model"},
        decode_admission={"disaggregated_params": {"push_to": "decoder-0"}},
    )

    with pytest.raises(BackendProtocol, match="unsupported block version 2"):
        await _prefill(handler, request)
    handler.engine_client.generate.assert_not_called()


@pytest.mark.asyncio
async def test_a_draft_prefill_serves_its_health_check_probe():
    handler = _prefill_handler(_config("PREFILL", **DRAFT_PREFILL))
    probe = VllmPrefillHealthCheckPayload().to_dict()

    chunks = await _prefill(handler, probe)

    handler.engine_client.generate.assert_called_once()
    assert chunks[0]["token_ids"] == [2]


# ── Topology B target decoder ──────────────────────────────────────────


def _decode_handler(config):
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
    handler.use_vllm_tokenizer = False
    handler._custom_encoder = None
    handler._multimodal_request_processor = VllmMultimodalRequestProcessor(
        model="test-model", enable_multimodal=False, use_unified_vision_chunk=False
    )
    handler._build_prompt_from_request = MagicMock(
        return_value=PatchedTokensPrompt(prompt_token_ids=[1, 2, 3])
    )
    handler._resolve_lora_request = MagicMock(return_value=None)
    handler._to_local_dp_rank = MagicMock(return_value=None)
    handler._abort_monitor = MagicMock(return_value=nullcontext())
    handler.engine_requests = []

    async def generate_tokens(prompt, sampling_params, request_id, **kwargs):
        handler.engine_requests.append(sampling_params)
        yield {"token_ids": [7], "index": 0, "finish_reason": "stop"}

    handler.generate_tokens = generate_tokens
    return handler


async def _decode(handler, request, context):
    return [chunk async for chunk in handler.generate(request, context)]


@pytest.mark.asyncio
async def test_a_session_decoder_passes_the_descriptor_as_json_text_in_kv_transfer_params():
    handler = _decode_handler(_config("DECODE", **SESSION_DECODER))
    request = _request(_session(), prefill_result=_handoff())

    chunks = await _decode(handler, request, _context())

    assert chunks[0]["token_ids"] == [7]
    [sampling] = handler.engine_requests
    assert sampling.extra_args.keys() == {"kv_transfer_params"}
    params = dict(sampling.extra_args["kv_transfer_params"])
    text = params.pop("session_descriptor")
    assert isinstance(text, str)
    # Parsing it gives back the descriptor exactly: the same values, of the same types.
    assert json.dumps(json.loads(text), sort_keys=True) == json.dumps(
        descriptor(), sort_keys=True
    )
    # The connector's keys are the prefill's handoff, unchanged.
    assert params == STAGED_KV


@pytest.mark.asyncio
async def test_a_session_decoder_refuses_a_handoff_that_already_has_the_key():
    handler = _decode_handler(_config("DECODE", **SESSION_DECODER))
    handoff = _handoff()
    handoff["disaggregated_params"]["kv_transfer_params"][
        "session_descriptor"
    ] = "the connector's"

    with pytest.raises(BackendProtocol, match="descriptor key 'session_descriptor'"):
        await _decode(handler, _request(_session(), prefill_result=handoff), _context())
    assert handler.engine_requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fields",
    [{}, {"prefill_result": {"disaggregated_params": None}}],
    ids=["no-prefill-result", "no-kv-transfer-params"],
)
async def test_a_session_decoder_refuses_a_session_without_a_handoff(fields):
    handler = _decode_handler(_config("DECODE", **SESSION_DECODER))

    with pytest.raises(BackendProtocol, match="needs a prefill handoff"):
        await _decode(handler, _request(_session(), **fields), _context())
    assert handler.engine_requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("block", "message"),
    [
        (_session("dd-1"), "draft decoder 'dd-1'"),
        ({"version": 1, "descriptor": None}, "malformed session"),
        ({"version": 2}, "unsupported block version 2"),
        ({**_session(), "release_only": True}, "a block has one role"),
        # The block's shape before the descriptor moved to its top level.
        (
            {"version": 1, "session": {"descriptor": {"slot": 7}}},
            "needs the session block",
        ),
    ],
    ids=["other-draft-decoder", "malformed", "unknown-version", "two-roles", "nested"],
)
async def test_a_session_decoder_refuses_a_bad_session(block, message):
    handler = _decode_handler(_config("DECODE", **SESSION_DECODER))

    with pytest.raises(BackendProtocol, match=message):
        await _decode(handler, _request(block, prefill_result=_handoff()), _context())
    assert handler.engine_requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize("staged", [False, True], ids=["no-kv", "staged-kv"])
async def test_a_session_decoder_refuses_a_request_without_a_session(staged):
    handler = _decode_handler(_config("DECODE", **SESSION_DECODER))
    fields = {"prefill_result": _handoff()} if staged else {}

    # A release has its own block, so a stopped request with staged KV and no block is
    # refused too.
    with pytest.raises(BackendProtocol, match="needs the session block"):
        await _decode(handler, _request(**fields), _context(stopped=True))
    assert handler.engine_requests == []


@pytest.mark.asyncio
async def test_a_session_decoder_takes_a_session_that_names_no_draft_decoder():
    handler = _decode_handler(_config("DECODE", **SESSION_DECODER))

    await _decode(
        handler, _request(_session(None), prefill_result=_handoff()), _context()
    )

    [sampling] = handler.engine_requests
    text = sampling.extra_args["kv_transfer_params"]["session_descriptor"]
    assert json.loads(text) == descriptor()


@pytest.mark.asyncio
async def test_a_release_reaches_vllm_with_its_staged_kv_and_the_release_text():
    handler = _decode_handler(_config("DECODE", **SESSION_DECODER))

    await _decode(
        handler, _request(RELEASE, prefill_result=_handoff()), _context(stopped=True)
    )

    [sampling] = handler.engine_requests
    assert sampling.extra_args == {
        "kv_transfer_params": {
            **STAGED_KV,
            "session_descriptor": '{"release_only":true}',
        }
    }


@pytest.mark.asyncio
async def test_a_release_without_a_handoff_is_refused():
    handler = _decode_handler(_config("DECODE", **SESSION_DECODER))

    with pytest.raises(BackendProtocol, match="needs the target prefill's handoff"):
        await _decode(handler, _request(RELEASE), _context(stopped=True))
    assert handler.engine_requests == []


@pytest.mark.asyncio
async def test_the_descriptor_key_defaults_to_disagg_spec_decode():
    spec = {**SESSION_DECODER, "spec_decode_descriptor_key": None}
    handler = _decode_handler(_config("DECODE", **spec))

    await _decode(handler, _request(_session(), prefill_result=_handoff()), _context())

    [sampling] = handler.engine_requests
    text = sampling.extra_args["kv_transfer_params"]["disagg_spec_decode"]
    assert json.loads(text) == descriptor()


@pytest.mark.asyncio
async def test_a_session_decoder_serves_its_health_check_probe_with_no_descriptor():
    handler = _decode_handler(_config("DECODE", **SESSION_DECODER))
    probe = VllmHealthCheckPayload().to_dict()

    chunks = await _decode(handler, probe, _context())

    assert chunks[0]["token_ids"] == [7]
    [sampling] = handler.engine_requests
    assert "kv_transfer_params" not in (sampling.extra_args or {})


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["DECODE", "AGGREGATED"])
async def test_a_plain_decoder_serves_as_before(mode):
    handler = _decode_handler(_config(mode))
    assert handler._spec_decode is None
    request = _request({"version": 9}, prefill_result=_handoff())
    request["sampling_options"] = {"vllm_xargs": {"session_descriptor": "client"}}

    await _decode(handler, request, _context())

    [sampling] = handler.engine_requests
    assert sampling.extra_args["session_descriptor"] == "client"


# ── Startup ────────────────────────────────────────────────────────────


def _session_decoder_config(**overrides):
    config = create_config()
    config.embedding_transfer_mode = "local"
    config.disaggregation_mode = "decode"
    for name, value in {**SESSION_DECODER, **overrides}.items():
        setattr(config, name, value)
    return config


def test_the_worker_checks_the_flags_at_startup():
    _session_decoder_config().validate()

    with pytest.raises(ValueError, match="--spec-decode-draft-decoder"):
        _session_decoder_config(spec_decode_draft_decoder=None).validate()


@pytest.mark.asyncio
async def test_registration_publishes_the_card_fields_and_the_pairing(monkeypatch):
    vllm_main = importlib.import_module("dynamo.vllm.main")
    registered = {}

    async def fake_register_model(*_args, **kwargs):
        registered.update(kwargs)

    monkeypatch.setattr(vllm_main, "register_model", fake_register_model)
    for name in (
        "publish_json_multimodal_capability",
        "publish_vllm_structural_tag_reasoning_policy",
        "publish_vllm_structural_tag_backend",
        "publish_vllm_llguidance_lark_grammar",
        "publish_vllm_qwen_video_processor_contract",
        "publish_vllm_nemotron_video_processor_contract",
        "publish_vllm_decision_capability",
        "apply_data_parallel_runtime_config",
        "publish_kv_hint_capabilities",
        "publish_vllm_token_budget",
        "publish_vllm_max_logprobs",
        "apply_topology_config",
        "_register_model_source_path",
        "build_router_config",
        "should_register_model_ignore_weights",
        "maybe_freeze_gc_after_init",
    ):
        monkeypatch.setattr(vllm_main, name, Mock())
    monkeypatch.setattr(vllm_main, "get_dp_range_for_worker", lambda _: (0, 1))
    monkeypatch.setattr(vllm_main, "state_agent_settings", lambda _: None)
    monkeypatch.setattr(
        vllm_main, "publish_engine_generate_capability", lambda *_: False
    )
    monkeypatch.setattr(vllm_main, "per_rank_kv_blocks", lambda blocks, _: blocks)
    monkeypatch.setattr(vllm_main, "get_spec_decode_runtime_data", lambda *_: None)
    monkeypatch.setattr(
        vllm_main, "create_frontend_media_config", lambda _: (None, None)
    )
    monkeypatch.setattr(
        vllm_main,
        "get_engine_cache_info",
        lambda _: {
            "num_gpu_blocks": 16,
            "max_num_seqs": 8,
            "max_num_batched_tokens": 512,
            "block_size": 16,
            "kv_event_block_size": 16,
        },
    )
    config = Mock(
        freeze_gc_after_init=False,
        dyn_default_thinking_mode=None,
        dyn_tool_call_parser=None,
        dyn_reasoning_parser=None,
        enable_local_indexer=False,
        use_kv_events=False,
        kv_state_endpoint=None,
        exclude_tools_when_tool_choice_none=False,
        structural_tag=None,
        engine_args=SimpleNamespace(
            enable_lora=False,
            max_loras=1,
            stream_interval=None,
            kv_transfer_config=None,
        ),
        disaggregation_mode=DisaggregationMode.DECODE,
        **SESSION_DECODER,
    )
    vllm_config = Mock(lora_config=None, model_config=Mock(max_model_len=2048))
    vllm_config.num_hash_lookahead_tokens = 0

    await vllm_main.register_vllm_model(
        dynamo_llm.ModelInput.Tokens,
        dynamo_llm.ModelType.Chat,
        Mock(),
        config,
        Mock(),
        vllm_config,
        worker_type=dynamo_llm.WorkerType.Decode,
    )

    assert registered["model_role"] == "target"
    assert registered["draft_model"] == "draft-model"
    # A session target decoder says that it takes a release request.
    assert registered["disagg_spec_decode"] == {
        "version": 1,
        "order": "session",
        "release_only": True,
    }
    assert registered["spec_decode_draft_decoder"] == "dd-0"
