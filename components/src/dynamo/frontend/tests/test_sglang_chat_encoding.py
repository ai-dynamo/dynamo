# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native-adapter contracts, without an engine, model download or accelerator."""

import asyncio
import copy
import dataclasses
import importlib
import importlib.util
import json
import pickle
import types
from concurrent.futures import Future
from contextlib import contextmanager, nullcontext
from pathlib import Path

import pytest
from _routed_engine_fakes import FakeRoutedEngine
from test_sglang_processor_metrics_unit import (
    _load_processor_module as _load_base_processor_module,
)
from test_sglang_processor_metrics_unit import module_stubs as _module_stubs

from dynamo.frontend import sglang_chat_encoding as native
from dynamo.frontend.responses_history import responses_tools_request

module_stubs = _module_stubs

pytestmark = [
    pytest.mark.unit,
    pytest.mark.sglang,
    pytest.mark.core,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]


def _load_processor_module(module_stubs):
    # The native adapter bypasses the Jinja renderer, including its unrelated
    # compiled model helpers. Reuse the existing processor fixture for the rest.
    install_module, _ = module_stubs
    install_module(
        "dynamo.frontend.sglang_prompt_renderer",
        PromptRenderer=object,
        build_prompt_renderer=lambda *_args, **_kwargs: None,
    )
    install_module(
        "dynamo.frontend.structural_tag_policy",
        runtime_structural_tag_options=lambda _config: ("off", "auto", "auto"),
    )
    return _load_base_processor_module(module_stubs)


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


def _native_history_cases():
    fixture = (
        Path(__file__).resolve().parents[5]
        / "lib/frontend/llm/tests/data/sample-models/mock-ergo/prompts.json"
    )
    cases = json.loads(fixture.read_text())["native_history_cases"]
    assert cases, "native Ergo history oracle must not be empty"
    return tuple(
        pytest.param(case, id=f"{case['api_scope']}/{case['name']}") for case in cases
    )


@pytest.fixture(scope="module")
def native_ergo_encoder():
    """Use the installed native encoder; never substitute an oracle echo."""
    module_name = "sglang.srt.entrypoints.openai.serving_ergo"
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name and (
            exc.name == module_name or module_name.startswith(f"{exc.name}.")
        ):
            pytest.skip("requires SGLang's native Ergo chat encoder API")
        raise
    encoder = getattr(module, "encode_messages", None)
    if encoder is None:
        pytest.skip("requires SGLang's native Ergo chat encoder API")
    return encoder


class HistoryTokenizer:
    """Record encode boundaries while returning integer byte/control IDs."""

    CONTROL_IDS = (
        ("open_id", "<ctrl0>", 900),
        ("close_id", "<ctrl100>", 901),
        ("reasoning_open_id", "<ctrl1>", 902),
        ("reasoning_close_id", "<ctrl2>", 903),
        ("function_open_id", "<ctrl3>", 904),
        ("function_close_id", "<ctrl4>", 905),
    )

    def __init__(self):
        self.control_protocol = types.SimpleNamespace(
            **{field: token for field, _text, token in self.CONTROL_IDS}
        )
        self.encoded_text = []

    def encode(self, text):
        if text:
            self.encoded_text.append(text)
        return list(text.encode("utf-8"))

    @classmethod
    def expected_ids(cls, segments):
        controls = {text: token for _field, text, token in cls.CONTROL_IDS}
        return [
            token
            for segment in segments
            for token in (
                [controls[segment["text"]]]
                if segment["allow_special"]
                else segment["text"].encode("utf-8")
            )
        ]


class NativeHistoryServing(ServingChat):
    """Delegate history construction to real SGLang without starting an engine."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.tokenizer = HistoryTokenizer()

    def _convert_to_internal_request(self, request):
        fields = request.fields
        thinking = (fields.get("chat_template_kwargs") or {}).get("thinking", True)
        prompt_ids = self.encoder(
            fields["messages"],
            tokenizer=self.tokenizer,
            tools=fields.get("tools"),
            thinking=thinking,
            continue_final_message=fields.get("continue_final_message", False),
        )
        return NativeRequest(prompt_ids, {}, bool(thinking)), request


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
    result._context_scope = nullcontext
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


@pytest.mark.parametrize("case", _native_history_cases())
@pytest.mark.parametrize("portable", [False, True], ids=["inline", "portable"])
def test_native_history_contract_through_bridge(
    native_ergo_encoder, bridge, case, portable
):
    """Replay the Rust formatter's native oracle through the actual encoder.

    The request/serving shells and byte vocabulary keep this CPU-only. Rows
    marked formatter_only intentionally exercise generic formatter inputs;
    missing/null IDs do not pass Dynamo's typed public Chat admission.
    Ordinary Chat uses the native empty joined-index default, unlike Responses.
    """
    assert case["api_scope"] in ("chat", "formatter_only")
    bridge.chat = NativeHistoryServing(native_ergo_encoder)
    body = copy.deepcopy(case["request"])
    body.setdefault("model", "adapter")
    original = copy.deepcopy(body)
    if case["accepted"]:
        result = bridge.preprocess(body, portable=portable)
        assert result.prompt_token_ids == HistoryTokenizer.expected_ids(
            case["segments"]
        )
        assert bridge.chat.tokenizer.encoded_text == [
            segment["text"]
            for segment in case["segments"]
            if not segment["allow_special"] and segment["text"]
        ]
    else:
        with pytest.raises(native.ChatEncodingBridgeError) as exc:
            bridge.preprocess(body, portable=portable)
        assert str(exc.value) == case["error"]
    assert body == original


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


@pytest.mark.parametrize("portable", [False, True])
@pytest.mark.parametrize(
    "controls, expected",
    [
        ({"thinking_token_budget": 32}, 32),
        ({"thinking_token_budget": 0}, 0),
        ({"nvext": {"max_thinking_tokens": 16}}, 16),
        ({"thinking_token_budget": 0, "nvext": {"max_thinking_tokens": 64}}, 0),
    ],
)
def test_native_thinking_budget_reaches_worker(
    module_stubs, bridge, monkeypatch, portable, controls, expected
):
    module = _load_processor_module(module_stubs)
    # Load the real resolver without common.utils' compiled-binding imports.
    install_module, _ = module_stubs
    install_module("dynamo.common.utils.token_ids", token_ids_to_list=list)
    source = Path(native.__file__).parents[1] / "common/utils/input_params.py"
    spec = importlib.util.spec_from_file_location("_budget_input_params", source)
    params = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(params)
    monkeypatch.setattr(
        module, "resolve_thinking_token_budget", params.resolve_thinking_token_budget
    )
    body = {**request(), **controls}
    pre = bridge.preprocess(body, portable=portable)
    original_payload = copy.deepcopy(pre.native_payload)
    routed = module._build_bridge_preproc(body, pre, "adapter", [1])
    assert routed["stop_conditions"]["max_thinking_tokens"] == expected
    assert (
        routed["extra_args"][native.NATIVE_PAYLOAD_KEY]["max_thinking_tokens"]
        == expected
    )
    assert pre.native_payload == original_payload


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


@pytest.mark.parametrize(
    "catalog_key", ["chat_template_tools", "responses_declared_template_tools"]
)
@pytest.mark.parametrize("portable", [False, True])
def test_catalog_prompt_retains_reference_but_grammar_uses_allowed_subset(
    bridge, catalog_key, portable
):
    allowed = {"type": "function", "function": {"name": "report"}}
    reference = {
        "type": "function",
        "function": {"name": "reference", "description": "TOKEN_REFERENCE_73"},
    }
    body = {
        **request(),
        "tools": [allowed],
        catalog_key: [allowed, reference],
        "tool_choice": "required",
    }
    original = copy.deepcopy(body)
    result = pickle.loads(pickle.dumps(bridge.preprocess(body, portable=portable)))
    assert result.prompt_token_ids[-1] == 2
    assert result.native_payload["sampling_params"]["structural_tag"]["tools"] == [
        "report"
    ]
    assert len(bridge.chat.converted) == 2
    assert bridge.chat.converted[-1]["tools"][1] == reference
    converted_request = result.chat_request if portable else result.chat_request.fields
    assert converted_request["tools"] == [allowed]
    assert converted_request["tool_choice"] == "required"
    assert catalog_key not in result.native_payload
    assert body == original


def test_explicit_chat_catalog_precedes_responses_catalog(bridge):
    allowed = {"type": "function", "function": {"name": "report"}}
    reference = {"type": "function", "function": {"name": "reference"}}
    body = {
        **request(),
        "tools": [allowed],
        "chat_template_tools": [allowed],
        "responses_declared_template_tools": [allowed, reference],
    }
    result = bridge.preprocess(body)
    assert result.prompt_token_ids[-1] == 1
    assert len(bridge.chat.converted) == 1


@pytest.mark.parametrize(
    "catalog_key", ["chat_template_tools", "responses_declared_template_tools"]
)
@pytest.mark.parametrize("portable", [False, True])
def test_matching_tool_catalog_converts_request_once(bridge, catalog_key, portable):
    tool = {"type": "function", "function": {"name": "report"}}
    body = {**request(), "tools": [tool], catalog_key: [copy.deepcopy(tool)]}
    original = copy.deepcopy(body)

    result = bridge.preprocess(body, portable=portable)

    assert result.prompt_token_ids[-1] == 1
    assert len(bridge.chat.converted) == 1
    assert body == original


class SamplingServingChat(ServingChat):
    def _validate_request(self, request):
        error = super()._validate_request(request)
        if error:
            return error
        stop = request.fields.get("stop")
        if stop is not None and not (
            isinstance(stop, str)
            or (isinstance(stop, list) and all(isinstance(s, str) for s in stop))
        ):
            return "native stop must contain strings"
        if request.fields.get("top_k") == 0:
            return "native top_k must be positive or -1"
        return None

    def _convert_to_internal_request(self, request):
        adapted, converted = super()._convert_to_internal_request(request)
        for key in ("stop", "stop_token_ids", "top_k"):
            if key in request.fields:
                adapted.sampling_params[key] = request.fields[key]
        return adapted, converted


@pytest.mark.parametrize("portable", [False, True])
@pytest.mark.parametrize(
    "stop, expected_stop, expected_ids",
    [
        ([32, 34], None, [34, 90, 32]),
        (["DONE", 32], ["DONE"], [34, 90, 32]),
        (32, None, [34, 90, 32]),
    ],
)
def test_native_sampling_normalizes_dynamo_stops_and_top_k(
    bridge, portable, stop, expected_stop, expected_ids
):
    bridge.chat = SamplingServingChat()
    body = {**request(), "stop": stop, "stop_token_ids": [34, 90], "top_k": 0}
    original = copy.deepcopy(body)

    result = bridge.preprocess(body, portable=portable)

    sampling = result.native_payload["sampling_params"]
    assert sampling.get("stop") == expected_stop
    assert sampling["stop_token_ids"] == expected_ids
    assert sampling["top_k"] == -1
    assert bridge.chat.converted[0]["top_k"] == -1
    assert body == original


@pytest.mark.parametrize("top_k", [-1, 1, 5])
def test_native_sampling_preserves_supported_top_k(bridge, top_k):
    bridge.chat = SamplingServingChat()
    result = bridge.preprocess({**request(), "stop": ["DONE"], "top_k": top_k})
    assert result.native_payload["sampling_params"]["stop"] == ["DONE"]
    assert result.native_payload["sampling_params"]["top_k"] == top_k


@pytest.mark.parametrize("native_template", [False, True])
def test_responses_catalog_metadata_preserves_existing_template_tool_views(
    native_template,
):
    flat_tool = {"type": "function", "function": {"name": "fs__read"}}
    native_tool = {"type": "function", "function": {"name": "read"}}
    body = {
        **request(),
        "tools": [flat_tool],
        "tool_choice": {"type": "function", "function": {"name": "fs__read"}},
        "responses_native_tools": {
            "render_named_tool_eagerly": True,
            "template_tools": [{"type": "namespace", "name": "fs", "tools": []}],
            "tools": [native_tool],
            "tool_choice": {"type": "function", "function": {"name": "read"}},
            "messages": [{"role": "user", "content": "native history"}],
        },
    }
    template = (
        "{% set deferred_render_mode = true %}"
        if native_template
        else "{{ tools | tojson }}"
    )
    expected = responses_tools_request(body, template)
    transported = {
        **body,
        "responses_declared_template_tools": [
            flat_tool,
            {"type": "function", "function": {"name": "db__read"}},
        ],
    }
    selected = responses_tools_request(transported, template)
    selected.pop("responses_declared_template_tools")
    assert selected == expected
    assert selected["tools"] == [native_tool if native_template else flat_tool]
    assert "chat_template_tools" not in selected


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


@pytest.fixture
def bridge_config_kwargs():
    return dict(
        served_model_name="adapter",
        tool_call_parser=None,
        reasoning_parser=None,
        trust_remote_code=False,
        chat_template_override=None,
    )


@pytest.mark.parametrize(
    "config, tokenizer_config, parser",
    [
        ({"model_type": "ergo"}, {}, None),
        ({"architectures": ["ErgoForCausalLM"]}, {}, None),
        ({"tokenizer_class": "ErgoTokenizer"}, {}, None),
        ({"model_type": "llama"}, {"tokenizer_class": "ErgoTokenizer"}, None),
        ({"model_type": "llama"}, {}, "ergo"),
    ],
)
def test_ergo_without_native_adapter_fails_model_setup(
    monkeypatch, tmp_path, bridge_config_kwargs, config, tokenizer_config, parser
):
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps(tokenizer_config))

    def missing(name):
        raise ModuleNotFoundError("missing native adapter API", name=name)

    monkeypatch.setattr(native.importlib, "import_module", missing)
    with pytest.raises(RuntimeError, match="native Ergo chat-encoding adapter"):
        native.resolve_bridge_config(
            str(tmp_path),
            object(),
            **{**bridge_config_kwargs, "reasoning_parser": parser},
        )


def test_non_ergo_keeps_renderer_without_native_adapter(
    monkeypatch, tmp_path, bridge_config_kwargs
):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama"}))

    def missing(name):
        raise ModuleNotFoundError("missing native adapter API", name=name)

    monkeypatch.setattr(native.importlib, "import_module", missing)
    assert (
        native.resolve_bridge_config(str(tmp_path), object(), **bridge_config_kwargs)
        is None
    )


@pytest.mark.parametrize("tokenizer_metadata", [b"{", b"[]", b"\xff"])
def test_non_ergo_with_unusable_tokenizer_metadata_keeps_renderer(
    monkeypatch, tmp_path, bridge_config_kwargs, tokenizer_metadata
):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama"}))
    (tmp_path / "tokenizer_config.json").write_bytes(tokenizer_metadata)

    def missing(name):
        raise ModuleNotFoundError("missing native adapter API", name=name)

    monkeypatch.setattr(native.importlib, "import_module", missing)
    assert (
        native.resolve_bridge_config(str(tmp_path), object(), **bridge_config_kwargs)
        is None
    )


@pytest.mark.parametrize("spec, registered", [(None, True), ("ergo", False)])
def test_ergo_without_usable_adapter_fails_model_setup(
    monkeypatch, tmp_path, bridge_config_kwargs, spec, registered
):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "ergo"}))
    modules = {
        "sglang.srt.entrypoints.openai.chat_encoding": types.SimpleNamespace(
            resolve_chat_encoding_spec=lambda **_kwargs: spec
        ),
        "sglang.srt.entrypoints.openai.chat_encoding_adapters": types.SimpleNamespace(
            has_chat_encoding_adapter=lambda _spec: registered
        ),
    }
    monkeypatch.setattr(native.importlib, "import_module", modules.__getitem__)
    with pytest.raises(RuntimeError, match="native Ergo chat-encoding adapter"):
        native.resolve_bridge_config(str(tmp_path), object(), **bridge_config_kwargs)


def test_ergo_custom_template_cannot_fall_back_to_jinja(tmp_path, bridge_config_kwargs):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "ergo"}))
    with pytest.raises(RuntimeError, match="custom chat templates"):
        native.resolve_bridge_config(
            str(tmp_path),
            object(),
            **{**bridge_config_kwargs, "chat_template_override": "{{ messages }}"},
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
    post = native.AdapterStreamingPostProcessor(
        output, ChatRequest(request()), context_scope=nullcontext
    )
    first = post.process_output({"token_ids": [8], "finish_reason": None})
    second = post.process_output({"token_ids": [10], "finish_reason": None})
    last = post.process_output({"token_ids": terminal_ids, "finish_reason": "stop"})
    assert first["delta"]["reasoning_content"] == "thought"
    assert second["delta"]["tool_calls"][0]["function"]["arguments"] == '{"value":42}'
    assert last["finish_reason"] == "tool_calls"
    assert output.inputs == [[8], [10], terminal_ids]
    assert post.process_output({"token_ids": [100], "finish_reason": "stop"}) is None


def test_native_output_preserves_text_call_text_order_in_one_chunk():
    post = native.AdapterStreamingPostProcessor(
        OutputAdapter(), ChatRequest(request()), context_scope=nullcontext
    )
    steps = post.process_output({"token_ids": [11, 10, 12], "finish_reason": "stop"})
    assert isinstance(steps, list)
    assert [step["delta"] for step in steps] == [
        {"role": "assistant", "content": "11"},
        {
            "tool_calls": [
                {
                    "index": 0,
                    "id": "call1",
                    "type": "function",
                    "function": {"name": "f", "arguments": '{"value":42}'},
                }
            ]
        },
        {"content": "12"},
    ]
    assert [step["finish_reason"] for step in steps] == [None, None, "tool_calls"]
    assert post.process_output({"token_ids": [], "finish_reason": "stop"}) is None


def test_native_output_preserves_empty_terminal_before_any_delta():
    post = native.AdapterStreamingPostProcessor(
        OutputAdapter(), ChatRequest(request()), context_scope=nullcontext
    )
    assert post.process_output({"token_ids": [9], "finish_reason": None}) is None
    assert post.process_output({"token_ids": [], "finish_reason": "stop"}) == {
        "index": 0,
        "delta": {"role": "assistant"},
        "finish_reason": "stop",
        "logprobs": None,
    }
    assert post.process_output({"token_ids": [], "finish_reason": "stop"}) is None


@pytest.mark.parametrize(
    "finish_reason,stop_reason,aborted,finish_type",
    [
        ("stop", "END", False, "stop"),
        ("stop", 248, False, "stop"),
        ("stop", None, False, "stop"),
        ("eos", 1, False, "stop"),
        ("length", None, False, "length"),
        ("error", None, False, "abort"),
        ("cancelled", None, False, "abort"),
        ("stop", None, True, "abort"),
    ],
)
def test_native_output_receives_terminal_stop_metadata(
    finish_reason, stop_reason, aborted, finish_type
):
    class FinishMetadataAdapter:
        def __init__(self):
            self.seen = []

        def stream_chat_chunks(self, *, content, finish_reason_type, **_kwargs):
            meta = copy.deepcopy(content["meta_info"])
            # Native adapters read this key before branching on terminal state.
            native_finish_reason = meta["finish_reason"]
            self.seen.append(meta)
            if finish_reason_type is None:
                assert native_finish_reason is None
            else:
                assert finish_reason_type == finish_type
                assert native_finish_reason == {
                    "type": finish_type,
                    "matched": stop_reason,
                }
            return ['data: {"choices":[{"delta":{"content":"piece"}}]}']

    adapter = FinishMetadataAdapter()
    post = native.AdapterStreamingPostProcessor(
        adapter, ChatRequest(request()), context_scope=nullcontext
    )
    post.process_output(
        {"token_ids": [4], "finish_reason": None, "stop_reason": "not-terminal"}
    )
    result = post.process_output(
        {
            "token_ids": [5],
            "finish_reason": finish_reason,
            "stop_reason": stop_reason,
            "aborted": aborted,
        }
    )
    assert result["finish_reason"] == finish_reason
    assert len(adapter.seen) == 2
    assert post.process_output({"token_ids": [], "finish_reason": "stop"}) is None
    assert len(adapter.seen) == 2


@pytest.mark.parametrize("stop_reason", [None, "top-level", 0])
def test_native_terminal_prefers_top_level_matched_stop(stop_reason):
    seen = []

    class StopMetadataAdapter:
        def stream_chat_chunks(self, *, content, **_kwargs):
            seen.append(content["meta_info"]["finish_reason"])
            return []

    post = native.AdapterStreamingPostProcessor(
        StopMetadataAdapter(), ChatRequest(request()), context_scope=nullcontext
    )
    post.process_output(
        {
            "token_ids": [],
            "finish_reason": "stop",
            "stop_reason": stop_reason,
            "engine_data": {
                "sglang_response": {
                    "meta_info": {
                        "finish_reason": {"type": "stop", "matched": "nested"}
                    }
                }
            },
        }
    )
    assert seen == [
        {"type": "stop", "matched": "nested" if stop_reason is None else stop_reason}
    ]


def test_native_output_error_is_not_silently_dropped():
    with pytest.raises(native.ChatEncodingBridgeError, match="bad adapter"):
        native._parse_sse_deltas(['data: {"error":"bad adapter"}'])


@pytest.mark.parametrize("pooled", [False, True])
def test_inline_pool_route_same_native_fields_and_release_stream(
    module_stubs, bridge, pooled
):
    module = _load_processor_module(module_stubs)
    bridge.new_postprocessor = lambda _request: native.AdapterStreamingPostProcessor(
        OutputAdapter(), _request, context_scope=nullcontext
    )
    usage = {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
    engine = FakeRoutedEngine(
        items=[
            {"token_ids": [8]},
            {"token_ids": [10]},
            {"token_ids": [], "finish_reason": "stop", "completion_usage": usage},
        ]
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
    assert isinstance(sent["extra_args"]["sglang_tito"], dict)
    assert sent["extra_args"]["sglang_tito"]["sampling_params"]["temperature"] == 0.001
    assert sent["stop_conditions"]["max_tokens"] == 17
    assert sent["stop_conditions"]["stop"] == []
    assert all(row["_dynamo_parsed"] is True for row in rows)
    assert [row["token_ids"] for row in rows] == [[8], [10], []]
    assert rows[0]["delta"]["reasoning_content"] == "thought"
    assert rows[1]["delta"]["tool_calls"][0]["function"]["arguments"] == '{"value":42}'
    assert rows[-1]["finish_reason"] == "stop"
    assert rows[-1]["completion_usage"] == usage
    assert engine.stream_released is True


def _processor(module, bridge, engine, *, pooled=False):
    bridge.new_postprocessor = lambda chat: native.AdapterStreamingPostProcessor(
        OutputAdapter(), chat, context_scope=nullcontext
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
@pytest.mark.parametrize("no_stop_trim", [False, True])
def test_native_nested_worker_stop_reaches_adapter_with_trim_policy(
    module_stubs, bridge, pooled, no_stop_trim
):
    module = _load_processor_module(module_stubs)
    observed = []

    class MatchedStopAdapter:
        def stream_chat_chunks(self, *, content, request, **_kwargs):
            finish = content["meta_info"]["finish_reason"]
            keep = request.fields["no_stop_trim"]
            observed.append((copy.deepcopy(finish), keep))
            # Model the native parser's finish contract: matched metadata owns
            # trimming, while no_stop_trim keeps that stop in the response.
            text = "A brown fox"
            if finish["matched"] == "ox" and not keep:
                text = "A brown f"
            return ["data: " + json.dumps({"choices": [{"delta": {"content": text}}]})]

    ids = list(b"A brown fox")
    terminal = {
        "token_ids": ids,
        "finish_reason": "stop",
        "engine_data": {
            "sglang_response": {
                "output_ids": ids,
                "meta_info": {"finish_reason": {"type": "stop", "matched": "ox"}},
            }
        },
    }
    original_terminal = copy.deepcopy(terminal)
    engine = FakeRoutedEngine(items=[terminal])
    processor = _processor(module, bridge, engine, pooled=pooled)
    bridge.new_postprocessor = lambda chat: native.AdapterStreamingPostProcessor(
        MatchedStopAdapter(),
        ChatRequest.model_validate(chat) if isinstance(chat, dict) else chat,
        context_scope=nullcontext,
    )
    body = {**request(False), "stop": ["ox"], "no_stop_trim": no_stop_trim}

    async def collect():
        return [row async for row in processor.generator(body)]

    rows = asyncio.run(collect())
    assert observed == [({"type": "stop", "matched": "ox"}, no_stop_trim)]
    assert rows[-1]["delta"]["content"] == (
        "A brown fox" if no_stop_trim else "A brown f"
    )
    assert rows[-1]["token_ids"] == ids
    assert rows[-1]["finish_reason"] == "stop"
    assert terminal == original_terminal
    assert engine.stream_released is True


@pytest.mark.parametrize("pooled", [False, True])
def test_native_ordered_steps_account_tokens_and_terminal_metadata_once(
    module_stubs, bridge, pooled
):
    module = _load_processor_module(module_stubs)
    usage = {"prompt_tokens": 3, "completion_tokens": 3, "total_tokens": 6}
    engine = FakeRoutedEngine(
        items=[
            {
                "token_ids": [11, 10, 12],
                "finish_reason": "stop",
                "completion_usage": usage,
                "engine_data": {"native_report": "last-only"},
            }
        ]
    )
    processor = _processor(module, bridge, engine, pooled=pooled)
    body = {**request(), "nvext": {"extra_fields": ["completion_token_ids"]}}

    async def collect():
        return [row async for row in processor.generator(body)]

    rows = asyncio.run(collect())
    assert [row["delta"].get("content") for row in rows] == ["11", None, "12"]
    assert rows[1]["delta"]["tool_calls"][0]["function"]["name"] == "f"
    assert [row["delta"].get("role") for row in rows] == ["assistant", None, None]
    for row in rows[:-1]:
        assert "token_ids" not in row
        assert row["completion_token_ids"] == []
        assert "finish_reason" not in row
        assert "completion_usage" not in row
        assert "engine_data" not in row
    assert rows[-1]["token_ids"] == rows[-1]["completion_token_ids"] == [11, 10, 12]
    assert rows[-1]["finish_reason"] == "stop"
    assert rows[-1]["completion_usage"] == usage
    assert rows[-1]["engine_data"] == {"native_report": "last-only"}
    assert engine.stream_released is True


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
    assert [row["token_ids"] for row in rows] == [[8]]
    assert all(row.get("finish_reason") is None for row in rows)
    assert engine.stream_released is True


@pytest.mark.parametrize("pooled", [False, True])
@pytest.mark.parametrize("max_completion", [None, 19])
def test_native_clamping_preserves_requested_budget_for_router(
    module_stubs, bridge, pooled, max_completion
):
    module = _load_processor_module(module_stubs)
    engine = FakeRoutedEngine(items=[])
    processor = _processor(module, bridge, engine, pooled=pooled)
    convert = bridge.preprocess

    def clamping(body, **kwargs):
        result = convert(body, **kwargs)
        result.max_new_tokens = 1
        result.native_payload["sampling_params"]["max_new_tokens"] = 1
        return result

    bridge.preprocess = clamping

    async def collect():
        body = {**request(), "max_completion_tokens": max_completion}
        return [row async for row in processor.generator(body)]

    asyncio.run(collect())
    # Main validates the canonical request in RoutedEngine. Keep the original
    # caller's limit there even when native conversion clamps its own payload.
    assert engine.requests[0]["stop_conditions"]["max_tokens"] == (
        max_completion if max_completion is not None else 17
    )
    payload = engine.requests[0]["extra_args"]["sglang_tito"]
    assert payload["sampling_params"]["max_new_tokens"] == 1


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


@pytest.mark.parametrize("pooled", [False, True])
@pytest.mark.parametrize(
    "body",
    [
        {"n": 2},
        {"logprobs": True},
        {"prompt_logprobs": 0},
        {"prompt_logprobs": 2},
        {"prompt_logprobs": 0, "stream": False},
        {
            "prompt_logprobs": 0,
            "stream": True,
            "nvext": {"extra_fields": ["prompt_logprobs"]},
        },
        {
            "prompt_logprobs": 2,
            "stream": True,
            "nvext": {"extra_fields": ["prompt_logprobs"]},
        },
    ],
)
def test_unsupported_native_options_fail_before_engine(
    module_stubs, bridge, body, pooled
):
    module = _load_processor_module(module_stubs)
    engine = FakeRoutedEngine(items=[])
    processor = _processor(module, bridge, engine, pooled=pooled)

    async def collect():
        return [row async for row in processor.generator({**request(), **body})]

    with pytest.raises(module.InvalidArgument):
        asyncio.run(collect())
    assert engine.requests == []


@pytest.mark.parametrize("count", [0, 2])
@pytest.mark.parametrize("extra_fields", [[], ["completion_token_ids"]])
def test_native_stream_without_prompt_logprobs_extra_keeps_existing_behavior(
    module_stubs, bridge, count, extra_fields
):
    module = _load_processor_module(module_stubs)
    body = {
        **request(),
        "prompt_logprobs": count,
        "stream": True,
        "nvext": {"extra_fields": extra_fields},
    }
    pre = bridge.preprocess(body)
    routed = module._build_bridge_preproc(body, pre, "adapter", [1])
    assert routed["output_options"]["prompt_logprobs"] is None


def test_interleaved_models_keep_native_validation_and_lazy_output_context(monkeypatch):
    # Native publish() is last-publish-wins. Native validation and the output
    # adapter read the active context at call/iteration time, not just at init.
    ambient = types.SimpleNamespace(name="ambient", context_length=65536)
    state = types.SimpleNamespace(current=ambient)
    events = []

    def create_context(args, **_kwargs):
        return types.SimpleNamespace(
            name=args.served_model_name,
            context_length=args.context_length,
            config_leaf=lambda name: getattr(args, name),
        )

    def publish(args, **kwargs):
        state.current = create_context(args, **kwargs)
        return state.current

    @contextmanager
    def use_context(context):
        previous, state.current = state.current, context
        try:
            yield context
        finally:
            state.current = previous

    def prepare(argv):
        return types.SimpleNamespace(
            served_model_name=argv[argv.index("--served-model-name") + 1],
            context_length=int(argv[argv.index("--context-length") + 1]),
            tool_call_parser="ergo",
            reasoning_parser="ergo",
            chat_template=None,
        )

    class ModelConfig:
        @classmethod
        def from_server_args(cls, args, *, model_path):
            events.append(("model", args.served_model_name, state.current.name))
            return types.SimpleNamespace(model_path=model_path)

    class TemplateManager:
        def initialize_templates(self, **_kwargs):
            events.append(("template", state.current.name))

    class ScopedOutput:
        def stream_chat_chunks(self, **_kwargs):
            # Deliberately lazy: consuming the returned iterable is part of the
            # native call and must stay inside the owning model's context.
            events.append(("output", state.current.name))
            yield "data: " + json.dumps(
                {"choices": [{"delta": {"content": state.current.name}}]}
            )

    class ScopedServingChat(ServingChat):
        def __init__(self, manager, _templates):
            super().__init__()
            self.chat_encoding_spec = "ergo"
            self.tool_call_parser = manager.config_value("tool_call_parser")
            self.reasoning_parser = manager.config_value("reasoning_parser")
            self.encoding_adapter = types.SimpleNamespace(output=ScopedOutput())

        def _validate_request(self, request):
            events.append(("validate", request.fields["model"], state.current.name))
            if request.fields.get("max_tokens", 0) > state.current.context_length:
                return "max_tokens exceeds this model's context length"
            return super()._validate_request(request)

        def _convert_to_internal_request(self, request):
            events.append(("convert", request.fields["model"], state.current.name))
            return super()._convert_to_internal_request(request)

    modules = {
        "sglang.srt.configs.model_config": types.SimpleNamespace(
            ModelConfig=ModelConfig
        ),
        "sglang.srt.entrypoints.openai.serving_chat": types.SimpleNamespace(
            OpenAIServingChat=ScopedServingChat
        ),
        "sglang.srt.server_args": types.SimpleNamespace(prepare_server_args=prepare),
        "sglang.srt.parser.template_manager": types.SimpleNamespace(
            TemplateManager=TemplateManager
        ),
        "sglang.srt.runtime_context": types.SimpleNamespace(
            publish=publish,
            create_context=create_context,
            use_context=use_context,
            get_context=lambda: state.current,
        ),
        "sglang.srt.entrypoints.openai.protocol": types.SimpleNamespace(
            ChatCompletionRequest=ChatRequest
        ),
    }
    monkeypatch.setattr(native.importlib, "import_module", modules.__getitem__)
    a, b = [
        native.SglangChatEncodingBridge(
            native.ChatEncodingBridgeConfig(
                "ergo", "/metadata", name, "ergo", "ergo", False, limit
            ),
            tokenizer=object(),
        )
        for name, limit in [("a", 32768), ("b", 8192)]
    ]
    # Model B's smaller limit must not reject a valid request to model A.
    converted_a = a.preprocess(
        {**request(), "model": "a", "max_tokens": 16000}, portable=True
    )
    converted_b = b.preprocess({**request(), "model": "b", "max_tokens": 1024})
    posts = [
        a.new_postprocessor(converted_a.chat_request),
        b.new_postprocessor(converted_b.chat_request),
    ]
    for index in (0, 1, 0):
        item = posts[index].process_output({"token_ids": [7], "finish_reason": None})
        assert item["delta"]["content"] == ("a" if index == 0 else "b")
        assert state.current is ambient
    assert a._tokenizer_manager.config_value("context_length") == 32768
    assert b._tokenizer_manager.config_value("context_length") == 8192
    assert ("model", "a", "a") in events
    assert ("model", "b", "b") in events
    assert all(
        event[1] == event[2]
        for event in events
        if event[0] in {"validate", "convert", "model"}
    )
    with pytest.raises(native.ChatEncodingBridgeError, match="context length"):
        b.preprocess({**request(), "model": "b", "max_tokens": 16000})
    assert state.current is ambient
