# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native-adapter contracts, without an engine, model download or accelerator."""

import asyncio
import copy
import dataclasses
import json
import pickle
import types
from concurrent.futures import Future

import pytest
from _routed_engine_fakes import FakeRoutedEngine
from test_sglang_processor_metrics_unit import _load_processor_module
from test_sglang_processor_metrics_unit import module_stubs as _module_stubs

from dynamo.frontend import sglang_chat_encoding as native

module_stubs = _module_stubs

pytestmark = [
    pytest.mark.unit,
    pytest.mark.sglang,
    pytest.mark.core,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]


@dataclasses.dataclass
class NativeRequest:
    input_ids: list
    sampling_params: dict
    require_reasoning: bool = True
    rid: str = "engine-owned"
    stream: bool = False
    bootstrap_room: int | None = None


class ChatRequest:
    def __init__(self, fields):
        self.fields = copy.deepcopy(fields)

    @classmethod
    def model_validate(cls, fields):
        return cls(fields)

    def model_dump(self, **_kwargs):
        return copy.deepcopy(self.fields)


class ServingChat:
    def __init__(self):
        self.converted = []

    def _validate_request(self, request):
        return None if request.fields.get("messages") else "Messages cannot be empty"

    def _convert_to_internal_request(self, request):
        self.converted.append(request.model_dump())
        fields = request.fields
        thinking = fields.get("chat_template_kwargs", {}).get("thinking", True)
        tools = [t["function"]["name"] for t in fields.get("tools", [])]
        return (
            NativeRequest(
                [7, *([8] if thinking else [9]), len(tools)],
                {
                    "temperature": fields.get("temperature", 0.0),
                    "top_p": fields.get("top_p", 1.0),
                    "max_new_tokens": fields.get("max_tokens", 32),
                    "structural_tag": {"trigger_tokens": [10], "tools": tools},
                },
                thinking,
            ),
            request,
        )


@pytest.fixture
def bridge(monkeypatch):
    protocol = types.SimpleNamespace(ChatCompletionRequest=ChatRequest)
    original = native.importlib.import_module

    def load(name):
        if name == "sglang.srt.entrypoints.openai.protocol":
            return protocol
        return original(name)

    monkeypatch.setattr(native.importlib, "import_module", load)
    result = object.__new__(native.SglangChatEncodingBridge)
    result.config = native.ChatEncodingBridgeConfig(
        "ergo", "/metadata", "adapter", "ergo", "ergo", True
    )
    result.chat = ServingChat()
    return result


def request(thinking=True):
    return {
        "model": "adapter",
        "messages": [{"role": "user", "content": "Hi"}],
        "temperature": 0.001,
        "top_p": 1.0,
        "max_tokens": 17,
        "chat_template_args": {"thinking": thinking},
    }


@pytest.mark.parametrize("thinking", [True, False])
def test_native_conversion_aliases_and_portable_result(bridge, thinking):
    body = request(thinking)
    original = copy.deepcopy(body)
    inline = bridge.preprocess(body)
    portable = pickle.loads(pickle.dumps(bridge.preprocess(body, portable=True)))
    assert (
        inline.prompt_token_ids
        == portable.prompt_token_ids
        == [7, 8 if thinking else 9, 0]
    )
    assert inline.require_reasoning is portable.require_reasoning is thinking
    assert inline.native_payload == portable.native_payload
    assert inline.native_payload["sampling_params"]["temperature"] == 0.001
    assert inline.max_new_tokens == 17
    assert portable.chat_request["chat_template_kwargs"] == {"thinking": thinking}
    assert body == original


def test_explicit_native_kwargs_override_alias_without_mutation():
    body = {
        "chat_template_args": {"thinking": True, "x": 1},
        "chat_template_kwargs": {"thinking": False},
    }
    result = native.sglang_chat_fields(body)
    assert result["chat_template_kwargs"] == {"thinking": False, "x": 1}
    assert body["chat_template_args"]["thinking"] is True


@pytest.mark.parametrize("mode,thinking", [("enabled", True), ("disabled", False)])
def test_deployment_thinking_default_and_explicit_request_override(
    bridge, mode, thinking
):
    bridge.config = dataclasses.replace(bridge.config, default_thinking_mode=mode)
    body = request()
    body.pop("chat_template_args")
    assert bridge.preprocess(body).require_reasoning is thinking
    body["chat_template_args"] = {"thinking": not thinking}
    assert bridge.preprocess(body).require_reasoning is not thinking


def test_catalog_prompt_retains_reference_but_grammar_uses_allowed_subset(bridge):
    allowed = {"type": "function", "function": {"name": "report"}}
    reference = {
        "type": "function",
        "function": {"name": "reference", "description": "TOKEN_REFERENCE_73"},
    }
    body = {
        **request(),
        "tools": [allowed],
        "chat_template_tools": [allowed, reference],
        "tool_choice": "required",
    }
    result = bridge.preprocess(body)
    assert result.prompt_token_ids[-1] == 2
    assert result.native_payload["sampling_params"]["structural_tag"]["tools"] == [
        "report"
    ]
    assert bridge.chat.converted[-1]["tools"][1] == reference
    assert result.chat_request.fields["tools"] == [allowed]


def test_native_payload_excludes_only_worker_fields_and_preserves_json():
    literal = {"$serde_json::private::Number": "10"}
    schema = {"const": 9007199254740993, "minimum": 0.001, "literal": literal}
    adapted = NativeRequest([7], {"json_schema": schema}, bootstrap_room=44)
    payload = native.native_payload_of(adapted)
    assert payload == {"sampling_params": {"json_schema": schema}}
    assert adapted.input_ids == [7] and adapted.bootstrap_room == 44


@pytest.mark.parametrize(
    "spec,selected",
    [
        (None, False),
        ("dsv4", False),
        ("dsv41", False),
        ("kimi_k3", False),
        ("inkling", False),
        ("inkling2", False),
        ("ernie45", False),
        ("ergo", True),
        ("future", False),
    ],
)
def test_capability_gate_keeps_existing_renderers(
    monkeypatch, tmp_path, spec, selected
):
    (tmp_path / "config.json").write_text(json.dumps({"architectures": ["Adapter"]}))
    modules = {
        "sglang.srt.entrypoints.openai.chat_encoding": types.SimpleNamespace(
            resolve_chat_encoding_spec=lambda **_kwargs: spec
        ),
        "sglang.srt.entrypoints.openai.chat_encoding_adapters": types.SimpleNamespace(
            has_chat_encoding_adapter=lambda _spec: True,
            ADAPTER_OUTPUT_PARSERS={"ergo": ("ergo", "ergo")},
        ),
    }
    monkeypatch.setattr(native.importlib, "import_module", modules.__getitem__)
    kwargs = dict(
        served_model_name="adapter",
        tool_call_parser=None,
        reasoning_parser=None,
        trust_remote_code=False,
        chat_template_override=None,
        context_length=8192,
    )
    result = native.resolve_bridge_config(str(tmp_path), object(), **kwargs)
    assert (result is not None) is selected
    if selected:
        assert pickle.loads(pickle.dumps(result)) == result
        argv = native._server_argv(result)
        assert argv[-2:] == ["--context-length", "8192"]
        assert argv[argv.index("--model-path") + 1] == "dummy"
        assert argv[argv.index("--tokenizer-path") + 1] == str(tmp_path)
        if spec == "ergo":
            assert result.tool_call_parser == result.reasoning_parser == "ergo"
            assert "--enable-strict-thinking" in argv
            assert argv[argv.index("--grammar-backend") + 1] == "xgrammar"
            assert json.loads(
                argv[argv.index("--default-chat-template-kwargs") + 1]
            ) == {"thinking": True}
    assert (
        native.resolve_bridge_config(
            str(tmp_path), object(), **{**kwargs, "chat_template_override": "explicit"}
        )
        is None
    )


class OutputAdapter:
    def __init__(self):
        self.inputs = []

    def stream_chat_chunks(
        self, *, content, has_tool_calls, finish_reason_type, **_kwargs
    ):
        self.inputs.append(copy.deepcopy(content["output_ids"]))
        deltas = []
        for token in content["output_ids"]:
            if token == 8:
                delta = {"reasoning_content": "thought"}
            elif token == 10:
                has_tool_calls[0] = True
                delta = {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call1",
                            "type": "function",
                            "function": {"name": "f", "arguments": '{"value":42}'},
                        }
                    ]
                }
            elif token == 9:
                continue
            else:
                delta = {"content": str(token)}
            deltas.append("data: " + json.dumps({"choices": [{"delta": delta}]}))
        return deltas


@pytest.mark.parametrize("terminal_ids", [[], [9]])
def test_raw_control_ids_incremental_parser_and_terminal_once(terminal_ids):
    output = OutputAdapter()
    post = native.AdapterStreamingPostProcessor(output, ChatRequest(request()))
    first = post.process_output({"token_ids": [8], "finish_reason": None})
    second = post.process_output({"token_ids": [10], "finish_reason": None})
    last = post.process_output({"token_ids": terminal_ids, "finish_reason": "stop"})
    assert first["delta"]["reasoning_content"] == "thought"
    assert second["delta"]["tool_calls"][0]["function"]["arguments"] == '{"value":42}'
    assert last["finish_reason"] == "tool_calls"
    assert output.inputs == [[8], [10], terminal_ids]
    assert post.process_output({"token_ids": [100], "finish_reason": "stop"}) is None


def test_native_output_error_is_not_silently_dropped():
    with pytest.raises(native.ChatEncodingBridgeError, match="bad adapter"):
        native._merge_sse_deltas(['data: {"error":"bad adapter"}'])


@pytest.mark.parametrize("pooled", [False, True])
def test_inline_pool_route_same_native_fields_and_release_stream(
    module_stubs, bridge, pooled
):
    module = _load_processor_module(module_stubs)
    bridge.new_postprocessor = lambda _request: native.AdapterStreamingPostProcessor(
        OutputAdapter(), _request
    )
    engine = FakeRoutedEngine(items=[{"token_ids": [8, 10], "finish_reason": "stop"}])
    processor = module.SglangProcessor(
        tokenizer=None,
        routed_engine=engine,
        tool_call_parser_name=None,
        reasoning_parser_name=None,
        eos_token_ids=[1],
        chat_encoding_bridge=bridge,
    )
    if pooled:

        class Pool:
            def submit(self, _fn, body, model, eos):
                pre = bridge.preprocess(body, portable=True)
                result = module.SglangPreprocessWorkerResult(
                    prompt_token_ids=pre.prompt_token_ids,
                    dynamo_preproc=module._build_bridge_preproc(body, pre, model, eos),
                    request=body,
                    bridge_chat_request=pre.chat_request,
                )
                future = Future()
                future.set_result(result)
                return future

        processor.preprocess_pool = Pool()
        processor._worker_semaphore = asyncio.Semaphore(1)

    async def collect():
        method = (
            processor._generator_inner_pool if pooled else processor._generator_inner
        )
        return [item async for item in method(request())]

    rows = asyncio.run(collect())
    sent = engine.requests[0]
    assert sent["token_ids"] == [7, 8, 0]
    assert sent["require_reasoning"] is True
    assert isinstance(sent["extra_args"]["sglang_tito"], str)
    assert (
        json.loads(sent["extra_args"]["sglang_tito"])["sampling_params"]["temperature"]
        == 0.001
    )
    assert sent["stop_conditions"]["max_tokens"] == 17
    assert sent["stop_conditions"]["stop"] == []
    assert rows[-1]["data"]["choices"][0]["finish_reason"] == "tool_calls"
    assert engine.stream_released is True


def _processor(module, bridge, engine, *, pooled=False):
    bridge.new_postprocessor = lambda chat: native.AdapterStreamingPostProcessor(
        OutputAdapter(), chat
    )
    processor = module.SglangProcessor(
        tokenizer=None,
        routed_engine=engine,
        tool_call_parser_name=None,
        reasoning_parser_name=None,
        eos_token_ids=[1],
        chat_encoding_bridge=bridge,
    )
    if pooled:
        # Execute the actual worker branch. The portable result must contain
        # enough request state to recreate only the output parser in the parent.
        module._w_chat_encoding_bridge = bridge

        class Pool:
            def submit(self, function, *args):
                future = Future()
                try:
                    future.set_result(pickle.loads(pickle.dumps(function(*args))))
                except Exception as exc:
                    future.set_exception(exc)
                return future

        processor.preprocess_pool = Pool()
        processor._worker_semaphore = asyncio.Semaphore(1)
    return processor


@pytest.mark.parametrize("pooled", [False, True])
def test_closing_client_stream_closes_route_immediately(module_stubs, bridge, pooled):
    module = _load_processor_module(module_stubs)
    engine = FakeRoutedEngine(
        items=[
            {"token_ids": [8], "finish_reason": None},
            {"token_ids": [10], "finish_reason": "stop"},
        ]
    )
    processor = _processor(module, bridge, engine, pooled=pooled)

    async def cancel():
        stream = processor.generator(request())
        await anext(stream)
        await stream.aclose()
        # Assert before asyncio.run's own shutdown closes stray generators.
        assert engine.stream_released is True
        assert engine.yielded == 1

    asyncio.run(cancel())


@pytest.mark.parametrize("pooled", [False, True])
def test_transport_eof_does_not_invent_success_terminal(module_stubs, bridge, pooled):
    module = _load_processor_module(module_stubs)
    engine = FakeRoutedEngine(items=[{"token_ids": [8], "finish_reason": None}])
    processor = _processor(module, bridge, engine, pooled=pooled)

    async def collect():
        return [row async for row in processor.generator(request())]

    rows = asyncio.run(collect())
    assert rows
    assert all(row["data"]["choices"][0]["finish_reason"] is None for row in rows)
    assert engine.stream_released is True


@pytest.mark.parametrize("pooled", [False, True])
@pytest.mark.parametrize("max_completion", [None, 17])
def test_native_clamping_cannot_hide_requested_context_overflow(
    module_stubs, bridge, pooled, max_completion
):
    module = _load_processor_module(module_stubs)
    engine = FakeRoutedEngine(items=[])
    processor = _processor(module, bridge, engine, pooled=pooled)
    processor.token_budget = module.TokenBudget(10, True, True)
    convert = bridge.preprocess

    def clamping(body, **kwargs):
        result = convert(body, **kwargs)
        result.max_new_tokens = 1
        return result

    bridge.preprocess = clamping

    async def collect():
        body = {**request(), "max_completion_tokens": max_completion}
        return [row async for row in processor.generator(body)]

    with pytest.raises(module.InvalidArgument, match="(?i)(token|context|limit)"):
        asyncio.run(collect())
    assert engine.requests == []


def test_worker_initializer_transports_config_and_resets_model_state(
    module_stubs, monkeypatch
):
    module = _load_processor_module(module_stubs)
    tokenizer = object()
    config = native.ChatEncodingBridgeConfig(
        "ergo", "/metadata", "adapter", "ergo", "ergo", True, 8192
    )
    created = []

    def build(received, *, tokenizer):
        result = types.SimpleNamespace(config=received, tokenizer=tokenizer)
        created.append(result)
        return result

    monkeypatch.setattr(module, "SglangChatEncodingBridge", build)
    monkeypatch.setattr(
        module,
        "_load_tokenizer_with_fallback",
        lambda *_args: (tokenizer, "huggingface"),
    )
    monkeypatch.setattr(module, "build_prompt_renderer", lambda *_args, **_kw: None)
    module._init_worker(
        "/metadata",
        "ergo",
        "ergo",
        chat_encoding_config=pickle.loads(pickle.dumps(config)),
    )
    assert created[0].config == config
    assert created[0].tokenizer is tokenizer
    assert module._w_chat_encoding_bridge is created[0]
    module._init_worker("/generic", None, None)
    assert module._w_chat_encoding_bridge is None


@pytest.mark.parametrize("body", [{"n": 2}, {"logprobs": True}])
def test_unsupported_native_options_fail_before_engine(module_stubs, bridge, body):
    module = _load_processor_module(module_stubs)
    engine = FakeRoutedEngine(items=[])
    processor = _processor(module, bridge, engine)

    async def collect():
        return [row async for row in processor.generator({**request(), **body})]

    with pytest.raises(module.InvalidArgument):
        asyncio.run(collect())
    assert engine.requests == []
