# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native SGLang chat conversion and token-ID output for Ergo.

Other model families retain Dynamo's existing renderer and parser paths.
SGLang's serving modules are loaded when the bridge is selected. Ergo requires
the native adapter; other families can use older supported SGLang builds.
Configuration is explicit and picklable so the pool and inline paths agree.
"""

from __future__ import annotations

import dataclasses
import importlib
import json
import logging
import os
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from threading import RLock
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import msgspec

from .thinking import apply_default_thinking_mode_to_template_kwargs

logger = logging.getLogger(__name__)

# Native context scopes change process globals. Serialize synchronous native
# work across bridges and threads; release the scope before returning to asyncio.
_NATIVE_CONTEXT_LOCK = RLock()

# The worker-side key for a native SGLang request (dynamo.sglang.engine_generate).
NATIVE_PAYLOAD_KEY = "sglang_tito"

_ERGO_NATIVE_BUILD = (
    "https://github.com/sgl-project/sglang/tree/"
    "2bff9ed8637509a02f473cfd6aa2c591823b0819"
)


def _ergo_adapter_error(reason: str) -> RuntimeError:
    return RuntimeError(
        "Ergo requires SGLang's native Ergo chat-encoding adapter; "
        f"{reason}. Use --dyn-chat-processor dynamo or the native-Ergo "
        f"SGLang source build at {_ERGO_NATIVE_BUILD} "
        "or a newer compatible build with the Ergo adapter registered. "
        "The stock SGLang 1.0.0 frontend does not provide this adapter."
    )


# GenerateReqInput fields the worker owns: it replaces the prompt with the routed
# token ids, the request id with its own, and sets streaming and PD bootstrap.
_WORKER_OWNED_FIELDS = frozenset(
    {
        "input_ids",
        "text",
        "rid",
        "stream",
        "bootstrap_host",
        "bootstrap_port",
        "bootstrap_room",
        "routed_dp_rank",
        "disagg_prefill_dp_rank",
        "received_time",
    }
)


class ChatEncodingBridgeError(ValueError):
    """A request the bridge rejects, with a message for the client."""


@dataclass(frozen=True)
class ChatEncodingBridgeConfig:
    """Everything a process needs to build the bridge; picklable for the pool."""

    spec: str
    model_path: str
    served_model_name: str
    tool_call_parser: str | None
    reasoning_parser: str | None
    trust_remote_code: bool
    context_length: int | None = None
    default_thinking_mode: str | None = None


def _config_namespace(model_path: str) -> SimpleNamespace | None:
    """The fields spec resolution reads from config.json, without loading the model."""
    try:
        with open(os.path.join(model_path, "config.json"), encoding="utf-8") as f:
            config = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        logger.debug("No config.json for chat-encoding resolution: %s", exc)
        return None
    if not isinstance(config, dict):
        return None
    text_config = config.get("text_config")
    if isinstance(text_config, dict) and not config.get("architectures"):
        config = {**text_config, **config}
    return SimpleNamespace(
        architectures=config.get("architectures") or [],
        model_type=config.get("model_type") or "",
    )


def _declares_ergo(
    model_path: str,
    hf_config: SimpleNamespace | None,
    tokenizer: Any,
    tool_call_parser: str | None,
    reasoning_parser: str | None,
) -> bool:
    if "ergo" in (tool_call_parser, reasoning_parser):
        return True
    if hf_config is not None and (
        hf_config.model_type == "ergo"
        or (
            isinstance(hf_config.architectures, list)
            and "ErgoForCausalLM" in hf_config.architectures
        )
    ):
        return True
    if type(tokenizer).__name__ == "ErgoTokenizer":
        return True
    try:
        with open(
            os.path.join(model_path, "tokenizer_config.json"), encoding="utf-8"
        ) as f:
            config = json.load(f)
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(config, dict) and config.get("tokenizer_class") == "ErgoTokenizer"


def resolve_bridge_config(
    model_path: str,
    tokenizer: Any,
    *,
    served_model_name: str,
    tool_call_parser: str | None,
    reasoning_parser: str | None,
    trust_remote_code: bool,
    chat_template_override: str | None,
    context_length: int | None = None,
    default_thinking_mode: str | None = None,
) -> ChatEncodingBridgeConfig | None:
    """Select the token-native Ergo adapter without rerouting other models."""
    hf_config = _config_namespace(model_path)
    requires_ergo = _declares_ergo(
        model_path, hf_config, tokenizer, tool_call_parser, reasoning_parser
    )
    if chat_template_override is not None:
        if requires_ergo:
            raise _ergo_adapter_error(
                "custom chat templates cannot preserve its native CONTROL framing"
            )
        return None
    try:
        chat_encoding = importlib.import_module(
            "sglang.srt.entrypoints.openai.chat_encoding"
        )
        chat_encoding_adapters = importlib.import_module(
            "sglang.srt.entrypoints.openai.chat_encoding_adapters"
        )
    except ModuleNotFoundError as exc:
        # The older supported SGLang releases have no adapter API. Do not hide
        # missing dependencies inside an installed adapter implementation.
        if exc.name in {
            "sglang.srt.entrypoints.openai.chat_encoding",
            "sglang.srt.entrypoints.openai.chat_encoding_adapters",
        }:
            if requires_ergo:
                raise _ergo_adapter_error("the native adapter API is missing") from exc
            return None
        raise
    if hf_config is None:
        if requires_ergo:
            raise _ergo_adapter_error("the checkpoint has no usable model config")
        return None
    spec = chat_encoding.resolve_chat_encoding_spec(
        hf_config=hf_config, tokenizer=tokenizer, tool_call_parser=tool_call_parser
    )
    if spec != "ergo":
        if requires_ergo:
            raise _ergo_adapter_error("the installed build does not select Ergo")
        return None
    if not chat_encoding_adapters.has_chat_encoding_adapter(spec):
        raise _ergo_adapter_error("the installed build has no registered Ergo adapter")
    native_reasoning, native_tools = chat_encoding_adapters.ADAPTER_OUTPUT_PARSERS.get(
        spec, (None, None)
    )
    return ChatEncodingBridgeConfig(
        spec=spec,
        model_path=model_path,
        served_model_name=served_model_name,
        tool_call_parser=tool_call_parser or native_tools,
        reasoning_parser=reasoning_parser or native_reasoning,
        trust_remote_code=trust_remote_code,
        context_length=context_length,
        default_thinking_mode=default_thinking_mode,
    )


class _FrontendTokenizerManager:
    """The parts of SGLang's TokenizerManager its OpenAI chat layer reads.

    The frontend runs no engine: it converts requests and never generates.
    """

    def __init__(
        self, server_args: Any, model_config: Any, tokenizer: Any, context: Any
    ):
        self.server_args = server_args
        self.model_config = model_config
        self.tokenizer = tokenizer
        self.processor = None
        self.model_path = model_config.model_path
        self.served_model_name = server_args.served_model_name
        self.request_logger = SimpleNamespace(log_requests=False, log_requests_level=0)
        self._context = context

    def config_value(self, name: str) -> Any:
        if name in ("model_path", "served_model_name"):
            return getattr(self, name)
        return self._context.config_leaf(name)

    def generate_request(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("the Dynamo frontend converts SGLang requests only")


def _server_argv(config: ChatEncodingBridgeConfig) -> list[str]:
    argv = [
        "--model-path",
        "dummy",
        "--tokenizer-path",
        config.model_path,
        "--served-model-name",
        config.served_model_name,
    ]
    if config.tool_call_parser:
        argv += ["--tool-call-parser", config.tool_call_parser]
    if config.reasoning_parser:
        argv += ["--reasoning-parser", config.reasoning_parser]
    if config.trust_remote_code:
        argv.append("--trust-remote-code")
    # Request conversion runs on the frontend CPU, never on a GPU worker.
    # SGLang's supported dummy profile resolves serving config without engine
    # hardware checks (the real MXFP4 checkpoint requires a Blackwell GPU).
    # ModelConfig and the tokenizer are loaded separately from the real path.
    argv += ["--device", "cpu", "--incremental-streaming-output"]
    if config.spec == "ergo":
        # These are the serving defaults in SGLang's Ergo model override; the
        # request-only profile deliberately does not run its kernel checks.
        argv += [
            "--enable-strict-thinking",
            "--grammar-backend",
            "xgrammar",
            "--default-chat-template-kwargs",
            '{"thinking":true}',
        ]
    if config.context_length is not None:
        argv += ["--context-length", str(config.context_length)]
    return argv


def _json_default(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json", exclude_none=True)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.asdict(value)
    return msgspec.to_builtins(value)


def native_payload_of(adapted: Any) -> dict[str, Any]:
    """The GenerateReqInput as a JSON body, without defaults or worker-owned fields."""
    payload: dict[str, Any] = {}
    for field in dataclasses.fields(adapted):
        if field.name in _WORKER_OWNED_FIELDS:
            continue
        value = getattr(adapted, field.name)
        if value is None:
            continue
        if field.default is not dataclasses.MISSING and value == field.default:
            continue
        if field.default_factory is not dataclasses.MISSING:  # type: ignore[misc]
            if value == field.default_factory():  # type: ignore[misc]
                continue
        payload[field.name] = value
    # The worker reconstructs the request from JSON, so it must round-trip.
    return json.loads(json.dumps(payload, default=_json_default))


@dataclass
class BridgePreprocessResult:
    """Picklable output of :meth:`SglangChatEncodingBridge.preprocess`."""

    prompt_token_ids: list[int]
    native_payload: dict[str, Any]
    require_reasoning: bool
    max_new_tokens: int | None
    # SGLang's request after conversion (server defaults merged), for parsing:
    # the ChatCompletionRequest itself, or its JSON dump when ``portable``.
    chat_request: Any


class SglangChatEncodingBridge:
    """SGLang's OpenAI chat layer, run in the frontend for one served model.

    Each model owns its SGLang config. Native calls activate it only for their
    synchronous work, so discovering another model cannot replace its settings.
    """

    def __init__(self, config: ChatEncodingBridgeConfig, tokenizer: Any = None):
        # Deferred optional backend initialization must not affect models that
        # use the existing renderer and parser paths.
        ModelConfig = importlib.import_module(
            "sglang.srt.configs.model_config"
        ).ModelConfig
        OpenAIServingChat = importlib.import_module(
            "sglang.srt.entrypoints.openai.serving_chat"
        ).OpenAIServingChat
        prepare_server_args = importlib.import_module(
            "sglang.srt.server_args"
        ).prepare_server_args
        TemplateManager = importlib.import_module(
            "sglang.srt.parser.template_manager"
        ).TemplateManager

        self.config = config
        server_args = prepare_server_args(_server_argv(config))
        self._runtime_context = importlib.import_module("sglang.srt.runtime_context")
        with _NATIVE_CONTEXT_LOCK:
            self._context = self._runtime_context.create_context(
                server_args, role="tokenizer"
            )
        with self._context_scope():
            model_config = ModelConfig.from_server_args(
                server_args, model_path=config.model_path
            )
            if tokenizer is None:
                tokenizer = _sglang_get_tokenizer(server_args)
            self.tokenizer = tokenizer
            self._tokenizer_manager = _FrontendTokenizerManager(
                server_args, model_config, tokenizer, self._context
            )
            template_manager = TemplateManager()
            template_manager.initialize_templates(
                tokenizer_manager=self._tokenizer_manager,
                model_path=config.model_path,
                chat_template=server_args.chat_template,
                completion_template=None,
            )
            self.chat = OpenAIServingChat(self._tokenizer_manager, template_manager)
            if self.chat.chat_encoding_spec != config.spec:
                raise RuntimeError(
                    f"SGLang resolved chat encoding {self.chat.chat_encoding_spec!r} "
                    f"with the served config, not {config.spec!r}"
                )
            adapter = self.chat.encoding_adapter
            if adapter is None or adapter.output is None:
                raise RuntimeError(
                    f"SGLang built no output adapter for chat encoding {config.spec!r}"
                )
            self.output = adapter.output
        logger.info(
            "Serving chat through SGLang's %r chat-encoding adapter "
            "(tool parser %s, reasoning parser %s)",
            config.spec,
            self.chat.tool_call_parser,
            self.chat.reasoning_parser,
        )

    @contextmanager
    def _context_scope(self) -> Iterator[None]:
        with _NATIVE_CONTEXT_LOCK, self._runtime_context.use_context(self._context):
            yield

    def preprocess(
        self, request: dict[str, Any], *, portable: bool = False
    ) -> BridgePreprocessResult:
        """Convert one OpenAI chat request as SGLang's HTTP server would.

        ``portable`` returns the converted request as JSON, for a result that
        crosses a process boundary.
        """
        with self._context_scope():
            return self._preprocess(request, portable=portable)

    def _preprocess(
        self, request: dict[str, Any], *, portable: bool
    ) -> BridgePreprocessResult:
        ChatCompletionRequest = importlib.import_module(
            "sglang.srt.entrypoints.openai.protocol"
        ).ChatCompletionRequest

        request = sglang_chat_fields(request)
        request = _native_sampling_fields(request)
        template_kwargs = request.get("chat_template_kwargs") or {}
        effective_kwargs = apply_default_thinking_mode_to_template_kwargs(
            template_kwargs,
            self.config.default_thinking_mode,
            request_has_root_thinking=request.get("thinking") is not None,
        )
        if effective_kwargs is not template_kwargs:
            request = {**request, "chat_template_kwargs": effective_kwargs}
        nvext = request.get("nvext")
        extra_fields = nvext.get("extra_fields") if isinstance(nvext, dict) else None
        # Match the processor: streaming prompt scores require an explicit
        # nvext.extra_fields opt-in.
        prompt_logprobs_requested = request.get("prompt_logprobs") is not None and (
            request.get("stream") is not True
            or (isinstance(extra_fields, list) and "prompt_logprobs" in extra_fields)
        )
        if (
            request.get("logprobs")
            or request.get("top_logprobs")
            or prompt_logprobs_requested
        ):
            raise ChatEncodingBridgeError(
                "logprobs are not supported for chat-encoding-adapter models"
            )
        try:
            chat_request = ChatCompletionRequest.model_validate(request)
        except ValueError as exc:
            raise ChatEncodingBridgeError(str(exc)) from exc
        error = self.chat._validate_request(chat_request)
        if error:
            raise ChatEncodingBridgeError(error)
        try:
            adapted, chat_request = self.chat._convert_to_internal_request(chat_request)
        except ValueError as exc:
            raise ChatEncodingBridgeError(str(exc)) from exc
        prompt_ids = adapted.input_ids
        catalog = request.get("chat_template_tools")
        if catalog is None:
            catalog = request.get("responses_declared_template_tools")
        if catalog is not None and catalog != request.get("tools"):
            # Dynamo separates prompt-visible catalog from callable tools.
            # Native SGLang has no allowed_tools catalog extension, so retain
            # its subset sampling/grammar while rendering its full catalog.
            catalog_fields = {**request, "tools": catalog}
            try:
                catalog_request = ChatCompletionRequest.model_validate(catalog_fields)
                catalog_error = self.chat._validate_request(catalog_request)
                if catalog_error:
                    raise ChatEncodingBridgeError(catalog_error)
                catalog_adapted, _ = self.chat._convert_to_internal_request(
                    catalog_request
                )
            except ValueError as exc:
                raise ChatEncodingBridgeError(str(exc)) from exc
            prompt_ids = catalog_adapted.input_ids
        if prompt_ids is None:
            # Only token-first encoders are bridged; a text prompt would be
            # tokenized differently here than by the worker's TokenizerManager.
            raise RuntimeError(
                f"SGLang chat encoding {self.config.spec!r} returned a text prompt"
            )
        sampling_params = adapted.sampling_params or {}
        return BridgePreprocessResult(
            prompt_token_ids=list(prompt_ids),
            native_payload=native_payload_of(adapted),
            require_reasoning=bool(adapted.require_reasoning),
            max_new_tokens=sampling_params.get("max_new_tokens"),
            chat_request=(
                chat_request.model_dump(mode="json") if portable else chat_request
            ),
        )

    def new_postprocessor(self, chat_request: Any) -> "AdapterStreamingPostProcessor":
        with self._context_scope():
            ChatCompletionRequest = importlib.import_module(
                "sglang.srt.entrypoints.openai.protocol"
            ).ChatCompletionRequest

            if isinstance(chat_request, dict):
                chat_request = ChatCompletionRequest.model_validate(chat_request)
            return AdapterStreamingPostProcessor(
                self.output, chat_request, context_scope=self._context_scope
            )


def _native_sampling_fields(request: dict[str, Any]) -> dict[str, Any]:
    stop = request.get("stop")
    token_stops: list[int] = []
    if type(stop) is int:
        token_stops = [stop]
    elif isinstance(stop, list):
        token_stops = [item for item in stop if type(item) is int]
    if not token_stops and request.get("top_k") != 0:
        return request
    request = dict(request)
    if request.get("top_k") == 0:
        request["top_k"] = -1
    if token_stops:
        existing = request.get("stop_token_ids")
        if existing is None:
            existing = []
        if not isinstance(existing, list) or any(
            type(item) is not int for item in existing
        ):
            raise ChatEncodingBridgeError(
                "stop_token_ids must be a list of integer token IDs"
            )
        request["stop_token_ids"] = list(dict.fromkeys([*existing, *token_stops]))
        text_stops = (
            [item for item in stop if type(item) is not int]
            if isinstance(stop, list)
            else []
        )
        if text_stops:
            request["stop"] = text_stops
        else:
            request.pop("stop")
    return request


def sglang_chat_fields(request: dict[str, Any]) -> dict[str, Any]:
    """The request with its template arguments where SGLang reads them.

    Dynamo's HTTP layer deserializes ``chat_template_kwargs`` as
    ``chat_template_args`` and resolves the request's reasoning controls
    (``thinking``, ``reasoning_effort``) into it, so the Python processor
    receives them there. SGLang's request model only reads
    ``chat_template_kwargs``; without this the thinking switch is dropped.
    """
    args = request.get("chat_template_args")
    if args is None:
        return request
    request = dict(request)
    request.pop("chat_template_args")
    merged = dict(args)
    merged.update(request.get("chat_template_kwargs") or {})
    request["chat_template_kwargs"] = merged
    return request


def _sglang_get_tokenizer(server_args: Any) -> Any:
    get_tokenizer = importlib.import_module("sglang.srt.hf_transformers").get_tokenizer
    return get_tokenizer(
        server_args.tokenizer_path,
        tokenizer_mode=server_args.tokenizer_mode,
        trust_remote_code=server_args.trust_remote_code,
    )


_FINISH_TYPES = {
    "stop": "stop",
    "eos": "stop",
    "length": "length",
    "tool_calls": "stop",
}


class AdapterStreamingPostProcessor:
    """Streams one choice through an SGLang adapter's token-level output parser.

    Implements the interface ``SglangProcessor`` reads from
    ``SglangStreamingPostProcessor``. Stop conditions stay with SGLang's engine
    and native adapter. Forward matched-stop metadata to that adapter beside
    the raw token IDs; do not reparse or trim decoded text here.
    """

    def __init__(
        self,
        output_adapter: Any,
        chat_request: Any,
        *,
        context_scope: Callable[[], AbstractContextManager[Any]],
    ):
        self._output = output_adapter
        self._request = chat_request
        self._context_scope = context_scope
        # Bridge configuration explicitly enables incremental output. Dynamo
        # workers already return disjoint token-ID chunks.
        self._incremental = True
        self._output_ids: list[int] = []
        self._parser_dict: dict[int, Any] = {}
        self._has_tool_calls: dict[int, bool] = {}
        self._created = int(time.time())
        self._has_emitted_role = False
        self._finished = False
        self._response_id = f"chatcmpl-{uuid4().hex}"

    @property
    def locally_finished(self) -> bool:
        return False

    @property
    def local_stop_reason(self) -> str | None:
        return None

    def post_stop_token_count(self) -> int:
        return 0

    @property
    def has_pending_stop_text(self) -> bool:
        return False

    @property
    def undecoded_token_count(self) -> int:
        # Native adapters own decoding and stop trimming. Dynamo can account
        # for every forwarded ID without keeping its own decoder holdback.
        return 0

    def process_output(
        self, engine_response: dict[str, Any]
    ) -> dict[str, Any] | list[dict[str, Any]] | None:
        if self._finished:
            return None
        raw_ids = engine_response.get("token_ids")
        token_ids = raw_ids if isinstance(raw_ids, list) else list(raw_ids or [])
        finish_reason = engine_response.get("finish_reason")
        self._output_ids.extend(token_ids)
        finish_type = None
        if finish_reason is not None:
            finish_type = (
                "abort"
                if engine_response.get("aborted")
                else _FINISH_TYPES.get(finish_reason, "abort")
            )
        content: dict[str, Any] = {
            "output_ids": token_ids if self._incremental else self._output_ids,
            "meta_info": {
                "id": self._response_id,
                "completion_tokens": len(self._output_ids),
                # Native adapters read this key on nonterminal chunks too.
                "finish_reason": None,
            },
        }
        if finish_type is not None:
            matched_stop = engine_response.get("stop_reason")
            if matched_stop is None:
                matched_stop = _native_matched_stop(engine_response)
            content["meta_info"]["finish_reason"] = {
                "type": finish_type,
                "matched": matched_stop,
            }
        with self._context_scope():
            chunks = self._output.stream_chat_chunks(
                content=content,
                index=0,
                request=self._request,
                created=self._created,
                parser_dict=self._parser_dict,
                has_tool_calls=self._has_tool_calls,
                choice_logprobs=None,
                finish_reason_type=finish_type,
                usage=None,
            )
            # Some adapters return a lazy iterable. Consume it before restoring
            # the previous model's context, without yielding to the event loop.
            deltas = _parse_sse_deltas(chunks)
        if finish_reason is not None:
            self._finished = True
            if finish_reason in ("stop", "eos") and self._has_tool_calls.get(0):
                finish_reason = "tool_calls"
        elif not deltas:
            return None
        if not deltas:
            deltas = [{}]
        if not self._has_emitted_role:
            deltas[0] = {"role": "assistant", **deltas[0]}
            self._has_emitted_role = True
        steps: list[dict[str, Any]] = [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": None,
                "logprobs": None,
            }
            for delta in deltas
        ]
        # The processor attaches this batch's token accounting and engine
        # metadata to the last step, after every ordered native delta.
        steps[-1]["finish_reason"] = finish_reason
        return steps[0] if len(steps) == 1 else steps


def _native_matched_stop(engine_response: dict[str, Any]) -> Any:
    """Recover native stop metadata preserved by the Generate worker."""
    value = engine_response.get("engine_data")
    for key in ("sglang_response", "meta_info", "finish_reason", "matched"):
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def _parse_sse_deltas(chunks: Iterable[str]) -> list[dict[str, Any]]:
    """Keep the order of SSE deltas an adapter built for one token batch."""
    deltas: list[dict[str, Any]] = []
    call_count = 0
    for chunk in chunks:
        body = chunk.strip()
        if body.startswith("data:"):
            body = body[len("data:") :].strip()
        if not body or body == "[DONE]":
            continue
        frame = json.loads(body)
        if frame.get("error"):
            raise ChatEncodingBridgeError(str(frame["error"]))
        for choice in frame.get("choices") or []:
            part = choice.get("delta") or {}
            delta: dict[str, Any] = {}
            for key in ("content", "reasoning_content"):
                text = part.get(key)
                if text:
                    delta[key] = text
            tool_calls: list[dict[str, Any]] = []
            for call in part.get("tool_calls") or []:
                function = call.get("function") or {}
                tool_calls.append(
                    {
                        "index": call.get("index", call_count),
                        "id": call.get("id"),
                        "type": call.get("type") or "function",
                        "function": {
                            "name": function.get("name"),
                            "arguments": function.get("arguments") or "",
                        },
                    }
                )
                call_count += 1
            if tool_calls:
                delta["tool_calls"] = tool_calls
            if delta:
                deltas.append(delta)
    return deltas
