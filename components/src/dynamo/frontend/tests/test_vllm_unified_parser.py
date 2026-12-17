#  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#  SPDX-License-Identifier: Apache-2.0

"""vLLM unified parsers through `VllmProcessor.generator`.

vLLM's `hf` and `beam` parsers read a checkpoint's `response_template`, so a
tokenizer with one token per character that carries a template drives the real
parsers. Only the renderer, vLLM's output processor and the routed worker are
stand-ins.
"""

import copy
import json
import logging
from itertools import zip_longest
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from _routed_engine_fakes import FakeRoutedEngine
from vllm.entrypoints.generate.base.protocol import (
    DeltaFunctionCall,
    DeltaMessage,
    DeltaToolCall,
)
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser import response_template
from vllm.tool_parsers import ToolParser, ToolParserManager
from xgrammar import Grammar, GrammarCompiler, GrammarMatcher, TokenizerInfo

from dynamo.frontend import vllm_unified_parser
from dynamo.frontend.vllm_unified_parser import (
    UnifiedParserPostProcessor,
    adjust_unified_request,
    new_unified_parser,
    resolve_unified_parser,
)
from dynamo.llm.exceptions import InvalidArgument

pytestmark = [
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.core,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.profiled_vram_gib(0),
    pytest.mark.timeout(180),  # 0-GiB unit tests, floor 180s
]

TEMPLATE = {
    "defaults": {"role": "assistant"},
    "start_anchor": "<assistant>",
    "fields": {
        "thinking": {"open": "<think>", "close": "</think>", "content": "text"},
        "content": {"content": "text"},
        "tool_calls": {
            "open_pattern": r"<call:(?P<name>\w+)>",
            "close": "</call>",
            "repeats": True,
            "content": "json",
            "transform": {
                "type": "function",
                "function": {"name": "{name}", "arguments": "{content}"},
            },
        },
    },
}
# The `response_template` of vLLM's Beam checkpoints, for which `beam` builds
# grammars. vLLM's package does not ship it; its parser tests carry this copy.
BEAM_TEMPLATE = {
    "defaults": {"role": "assistant"},
    "start_anchor_pattern": r"<\|start\|>assistant",
    "fields": {
        "thinking": {
            "open": "<|channel|>analysis<|message|>",
            "close": "<|end|><|start|>assistant",
            "content": "text",
        },
        "content": {
            "open": "<|channel|>final<|message|>",
            "close": ["<|return|>", "<|end|>", "<|call|>"],
            "content": "text",
        },
        "tool_calls": {
            "open_pattern": (
                r" to=(?P<name>[^\s<]+)"
                r"<\|channel\|>analysis <\|constrain\|>xml<\|message\|>"
            ),
            "close": ["<|end|><|start|>assistant", "<|call|>"],
            "repeats": True,
            "content": "xml-inline",
            "content_args": {
                "tag_pattern": (
                    r'<rfl:parameter name="(?P<key>[^"]+)">'
                    r'\n(?P<value>.*?)\n(?:</rfl:parameter>|(?=<rfl:parameter name="))'
                ),
                "value_parser": {"name": "text", "args": {"strip": False}},
            },
            "transform": {
                "type": "function",
                "function": {"name": "{name}", "arguments": "{content}"},
            },
        },
    },
}
PROMPTS = {"hf": "<user>hi<assistant>", "beam": "hi<|start|>assistant"}
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "additionalProperties": False,
            },
        },
    }
]
REQUEST = {
    "model": "test",
    "messages": [{"role": "user", "content": "Weather in Paris?"}],
    "tools": TOOLS,
}
REPLY = '<think>Let me check.</think>Sure.<call:get_weather>{"city": "Paris"}</call>'
PARIS_CALL = ("get_weather", {"city": "Paris"})
BEAM_THOUGHT = "<|channel|>analysis<|message|>plan<|end|><|start|>assistant"


def beam_call(name, end="<|call|>", **arguments):
    body = "".join(
        f'<rfl:parameter name="{key}">\n{value}\n</rfl:parameter>'
        for key, value in arguments.items()
    )
    return f" to={name}<|channel|>analysis <|constrain|>xml<|message|>{body}{end}"


class CharTokenizer:
    """One token per character, with a `response_template`."""

    all_special_tokens: list[str] = []
    all_special_ids: list[int] = []
    eos_token_id = None

    def __init__(self, template):
        self.response_template = template
        self.init_kwargs = {"response_template": template}

    def get_vocab(self):
        return {}

    def encode(self, text, **kwargs):
        return [ord(char) for char in text]

    def decode(self, token_ids, **kwargs):
        return "".join(map(chr, token_ids))


class Renderer:
    def __init__(self, prompt_token_ids):
        self.prompt_token_ids = prompt_token_ids

    async def render_messages_async(self, messages, params):
        return None, {"prompt_token_ids": list(self.prompt_token_ids)}

    async def process_for_engine_async(self, prompt, arrival_time):
        return prompt


class OutputProcessor:
    """vLLM's output processor in DELTA mode: one output per worker item."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.request_states = {}

    def add_request(self, request, prompt, parent_req=None, request_index=0):
        self.request_states[request.request_id] = request_index

    def abort_requests(self, request_ids, internal=False):
        for request_id in request_ids:
            self.request_states.pop(request_id, None)

    def process_outputs(self, outputs):
        (engine_output,) = outputs
        finish = engine_output.finish_reason
        output = SimpleNamespace(
            index=self.request_states[engine_output.request_id],
            text=self.tokenizer.decode(engine_output.new_token_ids),
            token_ids=list(engine_output.new_token_ids),
            finish_reason=None if finish is None else str(finish),
            logprobs=None,
            stop_reason=None,
        )
        if finish is not None:
            self.request_states.pop(engine_output.request_id)
        return SimpleNamespace(
            request_outputs=[SimpleNamespace(outputs=[output])], reqs_to_abort=[]
        )


@pytest.fixture
def processor_module(monkeypatch):
    # Imported here, as in test_vllm_processor_unit.py: the processor pulls in
    # modules the marker-report hook cannot import.
    import dynamo.frontend.vllm_processor as processor_module

    class EngineCoreOutput:
        __struct_fields__ = ()

        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    monkeypatch.setattr(processor_module, "EngineCoreOutput", EngineCoreOutput)
    monkeypatch.setattr(processor_module._nvtx, "start_range", lambda *a, **k: None)
    monkeypatch.setattr(processor_module._nvtx, "end_range", lambda *a: None)
    monkeypatch.setattr(
        processor_module.InputProcessor, "assign_request_id", lambda request: None
    )
    # The engine request is a msgspec struct; the stand-in is a namespace.
    monkeypatch.setattr(
        processor_module,
        "msgspec_replace",
        lambda request, **fields: SimpleNamespace(**{**vars(request), **fields}),
    )
    return processor_module


def worker_items(text, *, chunk, finish, index):
    token_ids = [ord(char) for char in text]
    groups = [token_ids[i : i + chunk] for i in range(0, len(token_ids), chunk)]
    items = [
        {
            "token_ids": group,
            "index": index,
            "log_probs": [-0.5] * len(group),
            "top_logprobs": [
                [{"rank": 1, "token_id": t, "token": chr(t), "logprob": -0.5}]
                for t in group
            ],
        }
        for group in groups
    ]
    items[-1]["finish_reason"] = finish
    return items


@pytest.fixture
def serve(processor_module):
    return lambda *args, **kwargs: _serve(processor_module, *args, **kwargs)


async def _serve(
    processor_module,
    request,
    completions,
    *,
    parser="hf",
    tool_parser=True,
    reasoning_parser=True,
    chunk=20,
    finish="stop",
    structural_tag=("off", "auto", "auto"),
    structural_tag_backend=None,
    backend_defers_grammar=True,
):
    """The parsed choices and the request the worker received."""
    template = TEMPLATE if parser == "hf" else BEAM_TEMPLATE
    tokenizer = CharTokenizer(template)
    parser_class = resolve_unified_parser(
        parser if tool_parser else None,
        parser if reasoning_parser else None,
        tokenizer,
    )
    per_choice = [
        worker_items(completion, chunk=chunk, finish=finish, index=index)
        for index, completion in enumerate(completions)
    ]
    # Interleave the choices of an n > 1 request, as the worker does.
    items = [item for step in zip_longest(*per_choice) for item in step if item]
    engine = FakeRoutedEngine(items)
    mode, scope, schema = structural_tag
    sampling = []
    processor = processor_module.VllmProcessor(
        tokenizer=tokenizer,
        input_processor=SimpleNamespace(
            generation_config_fields={},
            renderer=Renderer(tokenizer.encode(PROMPTS[parser])),
            process_inputs=lambda request_id, inputs, sampling_params, tasks: (
                sampling.append(sampling_params)
                or SimpleNamespace(
                    sampling_params=sampling_params,
                    # ParentRequest reads the parameters of an n > 1 request here.
                    params=sampling_params,
                    mm_features=None,
                    request_id=request_id,
                    external_req_id=None,
                    prompt_token_ids=inputs["prompt_token_ids"],
                )
            ),
            model_config=None,
        ),
        output_processor=OutputProcessor(tokenizer),
        tool_parser_class=None,
        reasoning_parser_class=None,
        routed_engine=engine,
        unified_parser_class=parser_class,
        structural_tag_mode=mode,
        structural_tag_scope=scope,
        structural_tag_schema=schema,
        backend_defers_grammar=backend_defers_grammar,
        structural_tag_backend=structural_tag_backend,
    )
    processor._prepare_mm_routing = AsyncMock(return_value=(None, [], False))
    steps = {}
    async for item in processor.generator(copy.deepcopy(request)):
        assert item.get("_dynamo_parsed"), item
        if "delta" in item:
            steps.setdefault(item["index"], []).append(item)
    (worker_request,) = engine.requests
    # What vLLM's frontend checks before the request is routed.
    (worker_request["sampling_params"],) = sampling
    return [merge(steps[index]) for index in sorted(steps)], worker_request


def merge(steps):
    """One choice's parsed steps, merged as a client merges its chunks."""
    reasoning = content = ""
    calls = {}
    for step in steps:
        delta = step["delta"]
        reasoning += delta.get("reasoning_content", "")
        content += delta.get("content", "")
        for call in delta.get("tool_calls", []):
            merged = calls.setdefault(call["index"], {"name": "", "arguments": ""})
            for key in ("id", "type"):
                merged.setdefault(key, call.get(key))
            merged["name"] += call["function"].get("name", "")
            merged["arguments"] += call["function"].get("arguments", "")
    assert all(call["id"] and call["type"] == "function" for call in calls.values())
    return {
        "reasoning": reasoning,
        "content": content,
        "calls": [
            (call["name"], json.loads(call["arguments"]))
            for _, call in sorted(calls.items())
        ],
        "finish_reason": steps[-1].get("finish_reason"),
        "reasoning_tokens": steps[-1].get("reasoning_tokens"),
        "logprobs": [step.get("logprobs") for step in steps],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("chunk", [1, 20, 1000])
async def test_reasoning_content_and_calls_in_any_chunking(serve, chunk):
    (choice,), worker_request = await serve(REQUEST, [REPLY], chunk=chunk)
    assert choice["reasoning"] == "Let me check."
    assert choice["content"] == "Sure."
    assert choice["calls"] == [PARIS_CALL]
    # The engine's reason; Dynamo's response writer reports `tool_calls` for
    # a choice whose steps carried calls.
    assert choice["finish_reason"] == "stop"
    # One token per character of the reasoning.
    assert choice["reasoning_tokens"] == len("Let me check.")
    # The parser reads its markers from the text, which the worker keeps.
    assert worker_request["output_options"]["skip_special_tokens"] is False


@pytest.mark.asyncio
async def test_each_choice_has_its_own_parser(serve):
    second = '<think>Hm.</think><call:get_weather>{"city": "Rome"}</call>'
    choices, _ = await serve({**REQUEST, "n": 2}, [REPLY, second], chunk=4)
    assert [choice["calls"] for choice in choices] == [
        [PARIS_CALL],
        [("get_weather", {"city": "Rome"})],
    ]
    assert [choice["reasoning"] for choice in choices] == ["Let me check.", "Hm."]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool_parser", "fields", "returned"),
    [
        # As for split parsers, a named tool parser returns calls without
        # --enable-auto-tool-choice.
        (True, {}, True),
        (True, {"tools": None}, False),
        (True, {"tool_choice": "none"}, False),
        # Only a reasoning parser: calls are text the client did not ask for.
        (False, {}, False),
    ],
)
async def test_calls_follow_the_tool_parser_and_tool_choice(
    serve, tool_parser, fields, returned
):
    (choice,), _ = await serve({**REQUEST, **fields}, [REPLY], tool_parser=tool_parser)
    assert choice["calls"] == ([PARIS_CALL] if returned else [])
    assert choice["reasoning"] == "Let me check."


@pytest.mark.asyncio
async def test_a_call_to_an_undeclared_tool_is_returned(serve):
    # As vLLM returns it; the client decides what to tell the model.
    (choice,), _ = await serve(REQUEST, ["<call:lookup>{}</call>"])
    assert choice["calls"] == [("lookup", {})]


@pytest.mark.asyncio
@pytest.mark.parametrize("parallel", [True, False])
async def test_parallel_tool_calls_false_returns_the_first_call(serve, parallel):
    reply = BEAM_THOUGHT + beam_call(
        "get_weather", end="<|end|><|start|>assistant", city="Paris"
    )
    reply += beam_call("get_weather", city="Rome")
    (choice,), _ = await serve(
        {**REQUEST, "parallel_tool_calls": parallel}, [reply], parser="beam"
    )
    rome = ("get_weather", {"city": "Rome"})
    assert choice["calls"] == ([PARIS_CALL, rome] if parallel else [PARIS_CALL])


@pytest.mark.asyncio
async def test_a_call_cut_off_by_the_token_limit_reports_length(serve):
    # Cut before the closer: the parser returns the call once told the stream
    # ended, and `length` still tells the client the reply was cut.
    (choice,), _ = await serve(REQUEST, [REPLY[: -len("</call>")]], finish="length")
    assert choice["calls"] == [PARIS_CALL]
    assert choice["finish_reason"] == "length"


@pytest.mark.asyncio
@pytest.mark.parametrize("include_reasoning", [True, False])
async def test_include_reasoning_false_hides_reasoning_and_its_logprobs(
    serve,
    include_reasoning,
):
    request = {**REQUEST, "include_reasoning": include_reasoning, "logprobs": True}
    (choice,), worker_request = await serve(request, [REPLY])
    assert choice["content"] == "Sure."
    assert choice["reasoning"] == ("Let me check." if include_reasoning else "")
    returned = [logprobs for logprobs in choice["logprobs"] if logprobs]
    assert bool(returned) == include_reasoning
    # Without reasoning in the response, a grammar has nothing to wait for.
    assert worker_request["reasoning_ended"] is not include_reasoning
    # The worker's reasoning parser reads the same template kwargs.
    assert worker_request["reasoning_parser_kwargs"] == {"chat_template_kwargs": {}}


@pytest.mark.asyncio
@pytest.mark.parametrize("response_format", [None, {"type": "json_object"}])
async def test_a_legacy_constraint_reaches_the_parser(serve, response_format):
    schema = {"type": "object", "properties": {"a": {"type": "integer"}}}
    request = {**REQUEST, "tools": None, "guided_json": schema}
    if response_format is not None:
        # The legacy constraint takes precedence, as for split parsers.
        request["response_format"] = response_format
    _, worker_request = await serve(request, ['<think>x</think>{"a": 1}'])
    assert worker_request["sampling_options"]["guided_decoding"] == {"json": schema}
    # As for split parsers, the constraint reaches the worker only once, as
    # guided decoding, and not through the frontend's own vLLM checks.
    assert worker_request["sampling_params"].structured_outputs is None


def calling_parser(tool_parser_cls):
    """A unified parser that returns a call whatever `tool_choice` says, which
    vLLM's chat serving allows for: it applies `tool_choice` itself."""

    class CallingParser:
        def parse_delta(self, *args, **kwargs):
            call = DeltaToolCall(
                index=0,
                id="call-0",
                type="function",
                function=DeltaFunctionCall(name="get_weather", arguments="{}"),
            )
            return DeltaMessage(tool_calls=[call])

    CallingParser.tool_parser_cls = tool_parser_cls
    return CallingParser()


@pytest.mark.parametrize(
    ("tool_parser", "fields", "returned"),
    [
        (True, {}, True),
        (True, {"tool_choice": "none"}, False),
        (False, {}, False),
        (False, {"tool_choice": "required"}, True),
        (
            False,
            {"tool_choice": {"type": "function", "function": {"name": "get_weather"}}},
            True,
        ),
    ],
)
def test_tool_choice_applies_to_any_unified_parser(tool_parser, fields, returned):
    request = ChatCompletionRequest(**{**REQUEST, **fields})
    post = UnifiedParserPostProcessor(
        calling_parser(ToolParser if tool_parser else None), None, request, []
    )
    choice = post.process_output(
        SimpleNamespace(
            index=0, text="x", token_ids=[1], finish_reason="stop", logprobs=None
        )
    )
    assert bool(choice["delta"].get("tool_calls")) == returned
    # Dynamo's response writer, not this step, decides between `stop` and
    # `tool_calls`.
    assert choice["finish_reason"] is not None


def worker_grammar(worker_request):
    tag = worker_request["sampling_options"]["guided_decoding"]["structural_tag"]
    return Grammar.from_structural_tag(tag if isinstance(tag, str) else json.dumps(tag))


def accepts(grammar, text):
    """Whether `grammar` accepts all of `text`."""
    compiled = GrammarCompiler(TokenizerInfo([])).compile_grammar(grammar)
    matcher = GrammarMatcher(compiled, terminate_without_stop_token=True)
    return matcher.accept_string(text) and matcher.is_terminated()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "structural_tag", [("off", "auto", "auto"), ("on", "always", "auto")]
)
@pytest.mark.parametrize("thinking", [True, False])
async def test_a_forced_call_is_constrained_in_the_models_format(
    serve, structural_tag, thinking
):
    request = {
        **REQUEST,
        "tool_choice": "required",
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    call = beam_call("get_weather", city="Paris")
    reply = BEAM_THOUGHT + call if thinking else call
    (choice,), worker_request = await serve(
        request, [reply], parser="beam", structural_tag=structural_tag
    )
    assert choice["calls"] == [PARIS_CALL]
    grammar = worker_grammar(worker_request)
    assert accepts(grammar, reply)
    # The grammar requires the reasoning only while thinking is on.
    assert accepts(grammar, call) is not thinking
    assert not accepts(grammar, "<|channel|>final<|message|>No call.<|return|>")
    # The grammar covers the reasoning, so it applies from the first token.
    assert worker_request["reasoning_ended"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "schema", "strict"),
    [("off", "strict", False), ("on", "auto", False), ("on", "strict", True)],
)
async def test_the_deployment_can_make_every_tool_strict(
    serve, monkeypatch, mode, schema, strict
):
    parser_class = response_template.ResponseTemplateParser
    built, adjusted = [], []
    init, adjust_request = parser_class.__init__, parser_class.adjust_request

    def spy_init(self, tokenizer, tools=None, **kwargs):
        if tools is not None:  # Not the startup check, which has no request.
            built.append([tool.function.strict for tool in tools])
        init(self, tokenizer, tools, **kwargs)

    def spy_adjust_request(self, request):
        adjusted.append([tool.function.strict for tool in request.tools])
        return adjust_request(self, request)

    monkeypatch.setattr(parser_class, "__init__", spy_init)
    monkeypatch.setattr(parser_class, "adjust_request", spy_adjust_request)
    tools = [{**TOOLS[0], "function": {**TOOLS[0]["function"], "strict": False}}]
    reply = BEAM_THOUGHT + beam_call("get_weather", city="Paris")
    (choice,), worker_request = await serve(
        {**REQUEST, "tools": tools},
        [reply],
        parser="beam",
        structural_tag=(mode, "always", schema),
    )
    assert choice["calls"] == [PARIS_CALL]
    assert "structural_tag" in worker_request["sampling_options"]["guided_decoding"]
    # The parser builds its grammar from the deployment's strictness...
    assert adjusted == [[strict]]
    # ...and every parser is built with the tools the client sent.
    assert built == [[False], [False]]


@pytest.mark.asyncio
async def test_strictness_a_parser_cannot_enforce_is_dropped(serve):
    # `hf` has no grammar; the deployment's strictness falls back, as for
    # split parsers, instead of failing every request.
    (choice,), worker_request = await serve(
        REQUEST, [REPLY], structural_tag=("on", "always", "auto")
    )
    assert choice["calls"] == [PARIS_CALL]
    assert "guided_decoding" not in worker_request["sampling_options"]


@pytest.mark.asyncio
async def test_a_guarantee_the_client_asks_for_and_the_parser_cannot_keep_is_a_400(
    serve,
):
    with pytest.raises(InvalidArgument, match="required tool choice"):
        await serve({**REQUEST, "tool_choice": "required"}, [REPLY])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool_choice",
    ["required", {"type": "function", "function": {"name": "get_weather"}}],
)
@pytest.mark.parametrize("parser", ["hf", "beam"])
async def test_a_forced_call_without_a_tool_parser_is_a_400(serve, parser, tool_choice):
    # Split parsers always constrain a forced call; this one could not even
    # return it as a call.
    with pytest.raises(InvalidArgument, match="--tool-call-parser"):
        await serve(
            {**REQUEST, "tool_choice": tool_choice},
            [REPLY],
            parser=parser,
            tool_parser=False,
        )


@pytest.mark.asyncio
async def test_a_grammar_the_workers_backend_cannot_read_is_a_400(serve):
    with pytest.raises(InvalidArgument, match="outlines"):
        await serve(
            {**REQUEST, "tool_choice": "required"},
            [BEAM_THOUGHT + beam_call("get_weather", city="Paris")],
            parser="beam",
            structural_tag_backend="outlines",
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("defers", "ended"),
    [(True, False), (False, False), (True, None), (False, None)],
)
async def test_warns_when_the_worker_cannot_hold_a_grammar_back(
    serve, monkeypatch, caplog, defers, ended
):
    vllm_processor = pytest.importorskip("dynamo.frontend.vllm_processor")
    vllm_processor._warn_grammar_without_reasoning_gate.cache_clear()
    if ended is None:
        # A parser that leaves the prompt to the engine's own reasoning parser,
        # as parsers built on vLLM's ParserEngine do.
        monkeypatch.setattr(
            response_template.ResponseTemplateParser,
            "is_reasoning_end",
            lambda self, input_ids: None,
        )
    request = {
        **REQUEST,
        "tools": None,
        "response_format": {"type": "json_object"},
    }
    with caplog.at_level(logging.WARNING, logger=vllm_processor.__name__):
        _, worker_request = await serve(
            request, ['<think>x</think>{"a": 1}'], backend_defers_grammar=defers
        )
    # The grammar starts after the reasoning, which only the worker can see.
    assert worker_request.get("reasoning_ended") is ended
    assert ("--reasoning-parser" in caplog.text) is not defers


@pytest.mark.asyncio
async def test_no_warning_for_a_parser_without_reasoning(serve, caplog):
    vllm_processor = pytest.importorskip("dynamo.frontend.vllm_processor")
    vllm_processor._warn_grammar_without_reasoning_gate.cache_clear()
    request = {**REQUEST, "tools": None, "response_format": {"type": "json_object"}}
    with caplog.at_level(logging.WARNING, logger=vllm_processor.__name__):
        await serve(
            request,
            ['{"a": 1}'],
            reasoning_parser=False,
            backend_defers_grammar=False,
        )
    assert "--reasoning-parser" not in caplog.text


@pytest.mark.parametrize(
    ("tool", "reasoning", "unified"),
    [
        ("hf", "hf", True),
        (None, "hf", True),
        ("hf", None, True),
        ("hermes", "qwen3", False),
        (None, None, False),
    ],
)
def test_resolves_the_unified_parser_either_name_stands_for(tool, reasoning, unified):
    parser_class = resolve_unified_parser(tool, reasoning, CharTokenizer(TEMPLATE))
    assert (parser_class is not None) == unified


@pytest.mark.parametrize(("tool", "reasoning"), [("hermes", "hf"), ("hf", "qwen3")])
def test_rejects_a_unified_parser_paired_with_another_parser(tool, reasoning):
    with pytest.raises(TypeError, match="cannot be combined"):
        resolve_unified_parser(tool, reasoning, CharTokenizer(TEMPLATE))


@pytest.mark.parametrize(
    ("always_adjust_request", "tool_choice", "adjusted"),
    [(False, "none", False), (False, "auto", True), (True, "none", True)],
)
def test_the_request_is_adjusted_when_vllms_renderer_would(
    monkeypatch, always_adjust_request, tool_choice, adjusted
):
    tokenizer = CharTokenizer(TEMPLATE)
    # A parser with no reasoning side: vLLM's response-template parsers always
    # adjust the request, other parsers only for a tool choice.
    parser_class = type(
        "ToolOnlyParser",
        (resolve_unified_parser("hf", None, tokenizer),),
        {"always_adjust_request": always_adjust_request},
    )
    request = ChatCompletionRequest(**{**REQUEST, "tool_choice": tool_choice})
    parser = new_unified_parser(parser_class, tokenizer, request, {}, None)
    calls = []
    adjust_request = parser.adjust_request
    monkeypatch.setattr(
        parser,
        "adjust_request",
        lambda request: calls.append(request) or adjust_request(request),
    )
    adjust_unified_request(
        parser,
        request,
        tokenizer.encode(PROMPTS["hf"]),
        structural_tag_mode="off",
        structural_tag_scope="always",
        structural_tag_schema="auto",
        structural_tag_backend=None,
    )
    assert bool(calls) is adjusted


def test_a_plugin_registered_over_the_name_keeps_the_split_path(monkeypatch):
    class PluginParser(ToolParser):
        pass

    monkeypatch.setitem(ToolParserManager.tool_parsers, "hf", PluginParser)
    assert resolve_unified_parser("hf", None, CharTokenizer(TEMPLATE)) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool", "reasoning", "unified"),
    [("hf", "hf", True), (None, "hf", True), ("hermes", None, False)],
)
async def test_the_engine_factory_hands_the_processor_one_kind_of_parser(
    processor_module, monkeypatch, tmp_path, tool, reasoning, unified
):
    tokenizer = CharTokenizer(TEMPLATE)

    class OutputProcessor:
        def __init__(self, tokenizer, log_stats=False, stream_interval=1):
            pass

    processors = []
    monkeypatch.setattr(
        processor_module,
        "ModelConfig",
        lambda **kwargs: SimpleNamespace(multimodal_config=None),
    )
    monkeypatch.setattr(processor_module, "VllmConfig", lambda **kwargs: None)
    monkeypatch.setattr(
        "dynamo.common.multimodal.media_connector.configure_vllm_media_connector",
        lambda model_config: None,
    )
    monkeypatch.setattr(
        processor_module,
        "InputProcessor",
        lambda vllm_config: SimpleNamespace(get_tokenizer=lambda: tokenizer),
    )
    monkeypatch.setattr(processor_module, "_ensure_chat_template", lambda *args: None)
    monkeypatch.setattr(processor_module, "OutputProcessor", OutputProcessor)
    monkeypatch.setattr(
        processor_module,
        "VllmProcessor",
        lambda *args, **kwargs: processors.append((args, kwargs))
        or SimpleNamespace(generator=None),
    )
    monkeypatch.setattr(processor_module, "PythonAsyncEngine", lambda *args: None)
    factory = processor_module.EngineFactory(
        SimpleNamespace(
            preprocess_workers=0,
            trust_remote_code=False,
            default_chat_template_kwargs=None,
            kv_cache_block_size=None,
            exclude_tools_when_tool_choice_none=True,
        ),
        SimpleNamespace(tool_call_parser=tool, reasoning_parser=reasoning),
    )
    mdc = SimpleNamespace(
        model_type=lambda: SimpleNamespace(supports_chat=lambda: True),
        local_dir=lambda: str(tmp_path),
        runtime_config=lambda: {},
    )

    await factory.chat_engine_factory(None, mdc, None)

    ((args, kwargs),) = processors
    tool_parser_class, reasoning_parser_class = args[3:5]
    if unified:
        assert kwargs["unified_parser_class"] is not None
        assert issubclass(kwargs["unified_parser_class"], vllm_unified_parser.Parser)
        # The names stand for the unified parser alone.
        assert tool_parser_class is reasoning_parser_class is None
    else:
        assert kwargs["unified_parser_class"] is None
        assert tool_parser_class is ToolParserManager.get_tool_parser("hermes")
