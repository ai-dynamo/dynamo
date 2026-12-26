#  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#  SPDX-License-Identifier: Apache-2.0

#
# Use SGLang for input and output processing
#

import asyncio
import collections
import inspect
import json
import logging
import os
import sys
import threading
import time
import zlib
from collections.abc import AsyncGenerator, Mapping
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures import wait as _futures_wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from typing import Any

from sglang.srt.parser.conversation import chat_template_exists

try:
    import fastokens
except ImportError:  # Optional: only `--tokenizer fastokens` needs it.
    fastokens = None

from dynamo._internal import ModelDeploymentCard
from dynamo.common.constants import SGLANG_EBNF_FULL_ASSISTANT_CAPABILITY
from dynamo.common.http.url_validator import max_data_url_bytes
from dynamo.common.multimodal.cache_uuid import reject_unsupported_multimodal_uuids
from dynamo.common.utils.input_params import resolve_thinking_token_budget
from dynamo.frontend.frontend_args import FrontendConfig
from dynamo.llm import ModelCardInstanceId, PythonAsyncEngine, RoutedEngine
from dynamo.llm.exceptions import (
    InvalidArgument,
    RoutedEngineError,
    Unknown,
    WorkerUnavailable,
)

from .perf_instrumentation import enter_generator, exit_generator
from .responses_history import responses_tools_request
from .sglang_deepseek import create_recipe_output_parser
from .sglang_prepost import (
    JsonArrayParser,
    ReasoningParser,
    SglangStreamingPostProcessor,
    ToolCallParserType,
    _client_wants_separate_reasoning,
    _effective_reasoning_parser_name,
    _get_history_tool_calls_count,
    _guided_output_requires_reasoning,
    _is_named_tool_choice,
    _with_thinking_template_kwargs,
    convert_tools,
    create_parsers,
    detect_force_reasoning_from_template,
    preprocess_chat_request,
    resolve_responses_template,
    resolve_skip_special_tokens,
)
from .sglang_prompt_renderer import (
    DeepSeekPromptRenderer,
    PromptRenderer,
    build_prompt_renderer,
)
from .structural_tag_policy import runtime_structural_tag_options
from .thinking import runtime_default_thinking_mode
from .utils import (
    PreprocessError,
    PromptLogprobsAccumulator,
    as_error_envelope,
    extract_mm_urls,
    handle_engine_error,
    make_internal_error,
    nvext_extra_field_requested,
    parsed_finish_reason,
    read_jinja_chat_template,
    request_id_from_context,
    resolve_chat_template,
    worker_warmup,
)

try:
    from sglang.srt.hf_transformers import get_tokenizer
except ModuleNotFoundError as exc:
    if exc.name != "sglang.srt.hf_transformers":
        raise
    # SGLang 0.5.11 to 0.5.23 (current CUDA and XPU pins).
    # Remove once both pins are newer.
    from sglang.srt.utils.hf_transformers import get_tokenizer


logger = logging.getLogger(__name__)


def _merge_engine_report(
    target: dict[str, Any], engine_response: dict[str, Any]
) -> None:
    """Add a worker frame's usage and engine data to ``target``.

    A worker's reports can be sparse, so ``target`` keeps what this one leaves out.
    """
    for key in ("completion_usage", "engine_data"):
        report = engine_response.get(key)
        if isinstance(report, dict):
            target.setdefault(key, {}).update(
                (k, v) for k, v in report.items() if v is not None
            )


def _request_logprobs_count(request: dict[str, Any]) -> int | None:
    """Map OpenAI chat logprob fields onto ``output_options.logprobs``.

    The result is the number of alternatives per token. ``logprobs: true``
    without ``top_logprobs`` is ``0``: the sampled token only. A positive
    ``top_logprobs`` requires ``logprobs: true``, as in OpenAI.
    """
    logprobs = request.get("logprobs")
    top_logprobs = request.get("top_logprobs")
    if top_logprobs is not None and (
        not isinstance(top_logprobs, int)
        or isinstance(top_logprobs, bool)
        or top_logprobs < 0
    ):
        raise PreprocessError("`top_logprobs` must be an integer >= 0.")
    if top_logprobs and logprobs is not True:
        raise PreprocessError(
            "When using `top_logprobs`, `logprobs` must be set to true."
        )
    if logprobs is True:
        return top_logprobs if top_logprobs is not None else 0
    if isinstance(logprobs, int) and not isinstance(logprobs, bool):
        return logprobs
    return None


def _normalize_inline_audio(request: dict[str, Any]) -> dict[str, Any]:
    """Give the SGLang template renderer and media extractor the same audio URL."""
    messages = request.get("messages", [])
    normalized = None
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue
        parts = None
        for position, part in enumerate(content):
            if not isinstance(part, dict) or part.get("type") != "input_audio":
                continue
            audio = part.get("input_audio")
            if not isinstance(audio, dict) or audio.get("format") not in ("wav", "mp3"):
                raise InvalidArgument("input_audio requires wav or mp3 format")
            data = audio.get("data")
            if not isinstance(data, str) or not data or not data.isascii():
                raise InvalidArgument("input_audio requires nonempty base64 data")
            mime = "audio/wav" if audio["format"] == "wav" else "audio/mpeg"
            prefix = f"data:{mime};base64,"
            if len(prefix) + len(data) > max_data_url_bytes():
                raise InvalidArgument("input_audio exceeds DYN_MM_MAX_DATA_URL_MB")
            if parts is None:
                parts = content.copy()
            converted = part.copy()
            del converted["input_audio"]
            converted["type"] = "audio_url"
            converted["audio_url"] = {"url": prefix + data}
            parts[position] = converted
        if parts is not None:
            if normalized is None:
                normalized = messages.copy()
            normalized[index] = {**message, "content": parts}
    return request if normalized is None else {**request, "messages": normalized}


def _normalize_eos_token_ids(value: Any) -> list[int]:
    if isinstance(value, int) and not isinstance(value, bool):
        return [value]
    if isinstance(value, (list, tuple, set)):
        token_ids: list[int] = []
        seen: set[int] = set()
        for token_id in value:
            if isinstance(token_id, int) and not isinstance(token_id, bool):
                if token_id not in seen:
                    token_ids.append(token_id)
                    seen.add(token_id)
        return token_ids
    return []


def _request_stop_strings(request: dict[str, Any]) -> set[str]:
    stop = request.get("stop")
    if isinstance(stop, str):
        return {stop}
    if isinstance(stop, list):
        return {item for item in stop if isinstance(item, str)}
    return set()


def _request_stop_token_ids(request: dict[str, Any]) -> list[int]:
    """Merge ``stop_token_ids`` with the legacy integer-valued ``stop`` form."""
    values: list[Any] = list(request.get("stop_token_ids") or [])
    stop = request.get("stop")
    if isinstance(stop, list) and all(
        isinstance(item, int) and not isinstance(item, bool) for item in stop
    ):
        values.extend(stop)
    return _normalize_eos_token_ids(values)


def _tokenizer_eos_token_ids(tokenizer: Any) -> list[int]:
    eos_token_ids = _normalize_eos_token_ids(getattr(tokenizer, "eos_token_ids", None))
    if eos_token_ids:
        return eos_token_ids
    return _normalize_eos_token_ids(getattr(tokenizer, "eos_token_id", None))


def _model_eos_token_ids(tokenizer: Any, source_path: str) -> list[int]:
    """Merge tokenizer EOS IDs with the model generation configuration.

    SGLang mode detokenizes in the frontend, bypassing both Dynamo's Rust EOS
    resolution and SGLang's own ``trim_matched_stop``, so the merge is redone here.
    For most models the tokenizer's EOS is already the real terminal token and this
    is a no-op. Kimi-K3 splits them: it closes messages with the XTML protocol token
    163586 ``<|end_of_msg|>``, declared only in generation config, while the
    tokenizer reports a different token, 163585 ``[EOS]``.
    Strips the trailing token only; splitting reasoning is ``force_reasoning``'s job.
    """
    token_ids = _tokenizer_eos_token_ids(tokenizer)
    generation_config_path = os.path.join(source_path, "generation_config.json")
    try:
        with open(generation_config_path, encoding="utf-8") as config_file:
            generation_config = json.load(config_file)
    except FileNotFoundError:
        return token_ids
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning(
            "Could not read EOS IDs from %s: %s",
            generation_config_path,
            exc,
        )
        return token_ids

    configured_ids = _normalize_eos_token_ids(
        generation_config.get("eos_token_id")
        if isinstance(generation_config, dict)
        else None
    )
    seen = set(token_ids)
    token_ids.extend(token_id for token_id in configured_ids if token_id not in seen)
    return token_ids


def _sglang_tokenizer_backend(frontend_backend: str) -> str:
    """Map the frontend `--tokenizer` value to SGLang's `tokenizer_backend`."""
    if frontend_backend == "fastokens":
        return "fastokens"
    if frontend_backend != "default":
        logger.warning(
            "--tokenizer %s has no SGLang chat processor equivalent; using HuggingFace",
            frontend_backend,
        )
    return "huggingface"


def _load_tokenizer(
    source_path: str, trust_remote_code: bool, tokenizer_backend: str = "huggingface"
):
    """Load the SGLang tokenizer, falling back to an on-disk chat template
    (e.g. chat_template.json) when the tokenizer defines none."""
    if tokenizer_backend == "huggingface":
        tokenizer = get_tokenizer(source_path, trust_remote_code=trust_remote_code)
    else:
        if tokenizer_backend == "fastokens" and fastokens is not None:
            # Idempotent. SGLang patches only once per process, so re-patch here
            # in case an earlier model's fallback unpatched transformers.
            fastokens.patch_transformers()
        tokenizer = get_tokenizer(
            source_path,
            trust_remote_code=trust_remote_code,
            tokenizer_backend=tokenizer_backend,
        )
    if getattr(tokenizer, "chat_template", None) is None:
        tokenizer.chat_template = resolve_chat_template(source_path, backend="sglang")
    return tokenizer


def _load_tokenizer_with_fallback(
    source_path: str,
    trust_remote_code: bool,
    tokenizer_backend: str,
    tokenizer_fallback: bool,
) -> tuple[Any, str]:
    """Load the tokenizer; return it with the backend actually in use.

    Follows the Rust frontend's `--tokenizer-fallback` contract: when fastokens
    is missing or cannot load the model's tokenizer, log a warning and use
    HuggingFace, or raise when fallback is disabled.
    """
    try:
        return (
            _load_tokenizer(source_path, trust_remote_code, tokenizer_backend),
            tokenizer_backend,
        )
    except (ImportError, RuntimeError) as exc:
        if tokenizer_backend == "huggingface" or not tokenizer_fallback:
            raise
        logger.warning(
            "Failed to load the %s tokenizer backend, falling back to HuggingFace: %s",
            tokenizer_backend,
            exc,
        )
    if fastokens is not None:
        # The failed load left transformers patched process-wide, which would
        # also break the HuggingFace load.
        fastokens.unpatch_transformers()
    return _load_tokenizer(source_path, trust_remote_code), "huggingface"


def _runtime_config_parser_name(
    mdc: ModelDeploymentCard,
    key: str,
) -> str | None:
    runtime_config = mdc.runtime_config()
    if not isinstance(runtime_config, dict):
        return None
    value = runtime_config.get(key)
    return value if isinstance(value, str) and value else None


def _guided_json_is_content(preproc: dict[str, Any]) -> bool:
    return (
        "json" in (preproc["sampling_options"]["guided_decoding"] or {})
        and not preproc["require_reasoning"]
    )


def _unsupported_n_message(n: int) -> str:
    return f"Unsupported value: 'n={n}'. " "This endpoint currently supports only n=1."


_FINISH_REASON_MAP: dict[str, str] = {
    "eos": "stop",
    "stop": "stop",
    "length": "length",
    "error": "error",
    "abort": "stop",
    "cancelled": "stop",
    "content_filter": "stop",
}


def _finish_reason_error_message(
    raw_reason: str | dict[str, Any] | None,
) -> str | None:
    """Extract a backend error before OpenAI finish-reason projection."""
    if isinstance(raw_reason, dict):
        error_message = raw_reason.get("error")
        return error_message if isinstance(error_message, str) else None
    if isinstance(raw_reason, str) and raw_reason.startswith("error"):
        _, separator, detail = raw_reason.partition(":")
        return detail.strip() if separator and detail.strip() else raw_reason
    return None


def _map_finish_reason(raw: str | dict[str, Any] | None) -> str | None:
    """Map Dynamo router finish reasons to OpenAI finish reasons.

    Exact matches use the dict.  Prefixed variants (``error:timeout``,
    ``abort:cancelled``) are handled by ``startswith`` fallbacks.
    """
    if raw is None:
        return None
    if not isinstance(raw, str):
        logger.warning("Malformed finish_reason from router: %r", raw)
        return None
    mapped = _FINISH_REASON_MAP.get(raw)
    if mapped is not None:
        return mapped
    if raw.startswith("error"):
        return "error"
    if raw.startswith("abort"):
        return "stop"
    return raw


# ---------------------------------------------------------------------------
# Worker process globals (initialized once per process by _init_worker)
# ---------------------------------------------------------------------------
_w_tokenizer: Any = None
_w_tool_call_parser_name: str | None = None
_w_reasoning_parser_name: str | None = None
_w_exclude_tools_when_tool_choice_none: bool = True
_w_template_force_reasoning: bool = False
_w_default_thinking_mode: str | None = None
_w_structural_tag_mode: str = "off"
_w_structural_tag_scope: str = "auto"
_w_structural_tag_schema: str = "auto"
_w_full_assistant_ebnf_supported: bool = False
_w_prompt_renderer: PromptRenderer | None = None
_w_segment_memo: "_SegmentMemo | None" = None


# ---------------------------------------------------------------------------
# Segment token-id cache (DYN_SGLANG_SEGMENT_CACHE=1; off by default)
#
# An agent session's next turn re-renders and re-encodes its whole history
# before routing. Tokenizers that encode a chat prompt segment by segment
# (``_encode_chat_segments`` calling ``_encode_text_piece(text,
# allow_special_tokens)`` once per segment, as the tiktoken-based Kimi
# tokenizers do) re-encode every earlier segment unchanged. Each preprocess
# worker memoizes ``_encode_text_piece`` by (text, allow_special_tokens) in an
# LRU bounded by an estimate of its memory, and the pool sends every request of
# a session to the same worker, so the next turn finds the session's segments.
# A hit returns a copy of the ids the uncached call returned for that text, so
# the prompt ids are the uncached ones by construction. Tokenizers without a
# segment encoder of that signature are left as they are.
# ---------------------------------------------------------------------------
SEGMENT_CACHE_ENV = "DYN_SGLANG_SEGMENT_CACHE"
SEGMENT_CACHE_MB_ENV = "DYN_SGLANG_SEGMENT_CACHE_MB"
SEGMENT_CACHE_VERIFY_ENV = "DYN_SGLANG_SEGMENT_CACHE_VERIFY"
SEGMENT_CACHE_WORKERS_ENV = "DYN_SGLANG_SEGMENT_CACHE_WORKERS"
SEGMENT_CACHE_LOG_EVERY_ENV = "DYN_SGLANG_SEGMENT_CACHE_LOG_EVERY"
# Request metadata key of a session id given as the ``x-dynamo-meta-session-id``
# header (default metadata prefix); used when the frontend resolved no session.
SESSION_ID_METADATA_KEY = "session-id"
# Memory estimate per cached id (a tuple slot plus a Python int above 256) and
# per entry (the OrderedDict node, the key tuple and the value tuple header).
_SEGMENT_ID_BYTES = 36
_SEGMENT_ENTRY_BYTES = 240


def _env_int(environ: Mapping[str, str], name: str, default: int, minimum: int) -> int:
    raw = environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{name}={raw!r}: expected an integer") from None
    if value < minimum:
        raise ValueError(f"{name}={raw!r}: must be >= {minimum}")
    return value


@dataclass(frozen=True)
class SegmentCacheConfig:
    """Settings of the preprocess workers' segment token-id cache.

    ``budget_mb`` bounds each worker's cache. ``verify`` re-encodes the first N
    cache hits of each worker without the cache and compares; a difference is
    logged, turns the cache off in that worker and returns the uncached ids.
    ``cached_workers`` caches in workers ``0..K-1`` only (``None``: all), for an
    A/B in one deployment. ``log_every`` is the per-worker and per-pool log
    period, in requests.
    """

    enabled: bool = False
    budget_mb: int = 2048
    verify: int = 0
    cached_workers: int | None = None
    log_every: int = 500

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "SegmentCacheConfig":
        """Read the DYN_SGLANG_SEGMENT_CACHE* knobs; a bad value raises at start."""
        env = os.environ if environ is None else environ
        enabled = env.get(SEGMENT_CACHE_ENV, "").strip()
        if enabled not in ("", "0", "1"):
            raise ValueError(f"{SEGMENT_CACHE_ENV}={enabled!r}: expected 0 or 1")
        workers = _env_int(env, SEGMENT_CACHE_WORKERS_ENV, -1, 0)
        return cls(
            enabled=enabled == "1",
            budget_mb=_env_int(env, SEGMENT_CACHE_MB_ENV, 2048, 1),
            verify=_env_int(env, SEGMENT_CACHE_VERIFY_ENV, 0, 0),
            cached_workers=None if workers < 0 else workers,
            log_every=_env_int(env, SEGMENT_CACHE_LOG_EVERY_ENV, 500, 1),
        )

    def caches_worker(self, index: int) -> bool:
        return self.enabled and (
            self.cached_workers is None or index < self.cached_workers
        )


class _SegmentIdCache:
    """(text, allow_special_tokens) -> tuple of ids; least recently used out
    first once the estimated size exceeds the budget."""

    def __init__(self, budget_bytes: int):
        self.budget = int(budget_bytes)
        self.items: collections.OrderedDict[
            tuple[str, bool], tuple[tuple[int, ...], int]
        ] = collections.OrderedDict()
        self.bytes = 0
        self.evictions = 0

    @staticmethod
    def cost(text: str, n_ids: int) -> int:
        return sys.getsizeof(text) + _SEGMENT_ID_BYTES * n_ids + _SEGMENT_ENTRY_BYTES

    def get(self, key: tuple[str, bool]) -> tuple[int, ...] | None:
        entry = self.items.get(key)
        if entry is None:
            return None
        self.items.move_to_end(key)
        return entry[0]

    def put(self, key: tuple[str, bool], ids: tuple[int, ...]) -> bool:
        cost = self.cost(key[0], len(ids))
        if cost > self.budget:
            return False
        old = self.items.pop(key, None)
        if old is not None:
            self.bytes -= old[1]
        self.items[key] = (ids, cost)
        self.bytes += cost
        while self.bytes > self.budget:
            _, (_, freed) = self.items.popitem(last=False)
            self.bytes -= freed
            self.evictions += 1
        return True

    def clear(self) -> None:
        self.items.clear()
        self.bytes = 0

    def __len__(self) -> int:
        return len(self.items)


_FLAG_UNSET = object()


def _segment_encoder_flag(tokenizer: Any) -> inspect.Parameter | None:
    """The ``allow_special_tokens`` parameter of the tokenizer's
    ``_encode_text_piece(text, allow_special_tokens)``. ``None`` when the
    tokenizer has no ``_encode_chat_segments`` or its ``_encode_text_piece``
    takes other parameters: the memo replaces the method, so it must accept
    every call the tokenizer makes to it."""
    piece = getattr(tokenizer, "_encode_text_piece", None)
    if not callable(piece) or not callable(
        getattr(tokenizer, "_encode_chat_segments", None)
    ):
        return None
    try:
        params = list(inspect.signature(piece).parameters.values())
    except (TypeError, ValueError):  # no signature to read
        return None
    if len(params) != 2:
        return None
    text, flag = params
    if not (
        text.kind is inspect.Parameter.POSITIONAL_ONLY
        or (
            text.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD and text.name == "text"
        )
    ):
        return None
    if (
        flag.name != "allow_special_tokens"
        or flag.kind is not inspect.Parameter.POSITIONAL_OR_KEYWORD
    ):
        return None
    return flag


class _SegmentMemo:
    """One worker's memoized ``_encode_text_piece``, installed on its tokenizer."""

    def __init__(
        self,
        tokenizer: Any,
        index: int,
        config: SegmentCacheConfig,
        flag_default: Any = True,
    ):
        self.index = index
        self.log_every = max(1, config.log_every)
        self.piece = tokenizer._encode_text_piece  # the tokenizer's own, bound
        # The tokenizer's own default for an omitted flag (``Parameter.empty``:
        # none, the call goes to the tokenizer as made).
        self.flag_default = flag_default
        self.request_id: str | None = None  # the request being preprocessed
        self.cache = _SegmentIdCache(config.budget_mb << 20)
        self.verify_left = config.verify
        self.off = False
        self.counts = dict.fromkeys(
            (
                "requests",
                "hits",
                "misses",
                "hit_tokens",
                "miss_tokens",
                "verified",
                "mismatches",
            ),
            0,
        )
        tokenizer._encode_text_piece = self.encode_piece

    def encode_piece(self, text: Any, allow_special_tokens: Any = _FLAG_UNSET) -> Any:
        if allow_special_tokens is _FLAG_UNSET:
            if self.flag_default is inspect.Parameter.empty:
                return self.piece(text)
            allow_special_tokens = self.flag_default
        # Only (str, bool) calls are cached: the key must hold the whole call.
        if self.off or type(text) is not str or type(allow_special_tokens) is not bool:
            return self.piece(text, allow_special_tokens)
        key = (text, allow_special_tokens)
        hit = self.cache.get(key)
        if hit is not None:
            self.counts["hits"] += 1
            self.counts["hit_tokens"] += len(hit)
            ids = list(hit)  # a copy: the caller may change it
            return self._verify(key, ids) if self.verify_left > 0 else ids
        ids = self.piece(text, allow_special_tokens)
        self.counts["misses"] += 1
        self.counts["miss_tokens"] += len(ids)
        self.cache.put(key, tuple(ids))
        return ids

    def _verify(self, key: tuple[str, bool], ids: list[int]) -> list[int]:
        """The uncached ids for a hit; a difference turns the cache off here."""
        self.verify_left -= 1
        self.counts["verified"] += 1
        ref = self.piece(*key)
        if list(ref) == ids:
            return ids
        self.counts["mismatches"] += 1
        logger.error(
            "SGLang segment cache worker=%d mismatch in request %s: %d chars, "
            "allow_special=%s, uncached %d ids, cached %d; cache off in this worker",
            self.index,
            self.request_id,
            len(key[0]),
            key[1],
            len(ref),
            len(ids),
        )
        self.off = True
        self.cache.clear()
        return ref

    def note_request(self) -> None:
        self.counts["requests"] += 1
        if self.counts["requests"] % self.log_every == 0:
            logger.info("%s", self.summary())

    def summary(self) -> str:
        c = self.counts
        return (
            f"SGLang segment cache worker={self.index} pid={os.getpid()} "
            f"cache={'off' if self.off else 'on'} requests={c['requests']} "
            f"hits={c['hits']} misses={c['misses']} hit_tokens={c['hit_tokens']} "
            f"miss_tokens={c['miss_tokens']} entries={len(self.cache)} "
            f"mb={self.cache.bytes / 2**20:.1f} evictions={self.cache.evictions} "
            f"verified={c['verified']} mismatches={c['mismatches']}"
        )


def _install_segment_memo(
    tokenizer: Any, index: int, config: SegmentCacheConfig
) -> _SegmentMemo | None:
    """Memoize the tokenizer's segment encoder; ``None`` (tokenizer unchanged)
    when it has none of the expected signature."""
    flag = _segment_encoder_flag(tokenizer)
    if flag is None:
        logger.warning(
            "SGLang segment cache worker=%d not engaged: tokenizer %s has no "
            "segment encoder (_encode_chat_segments and "
            "_encode_text_piece(text, allow_special_tokens))",
            index,
            type(tokenizer).__name__,
        )
        return None
    memo = _SegmentMemo(tokenizer, index, config, flag.default)
    logger.info(
        "SGLang segment cache worker=%d pid=%d engaged: budget_mb=%d verify=%d",
        index,
        os.getpid(),
        config.budget_mb,
        config.verify,
    )
    return memo


def _init_sticky_worker(index: int, config: SegmentCacheConfig, *initargs: Any) -> None:
    global _w_segment_memo
    if not logging.getLogger().handlers:  # a spawned worker has no logging set up
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
    _init_worker(*initargs)
    _w_segment_memo = (
        _install_segment_memo(_w_tokenizer, index, config)
        if config.caches_worker(index)
        else None
    )


class StickyPreprocessPool:
    """N single-process executors in place of one ``ProcessPoolExecutor(N)``.

    A request with a session id goes to the worker its id hashes to, so that
    worker's segment cache holds the session's earlier turns; a request without
    one goes to the least busy worker. A worker that died is replaced at its
    next submit (with an empty cache).
    """

    def __init__(
        self,
        max_workers: int,
        initargs: tuple[Any, ...],
        config: SegmentCacheConfig,
        executor: Any = ProcessPoolExecutor,
    ):
        self.n = int(max_workers)
        self._executor = executor
        self._initargs = tuple(initargs)
        self._config = config
        self.log_every = max(1, config.log_every)
        self.executors = [self._make(i) for i in range(self.n)]
        self.inflight = [0] * self.n
        self.counts = dict.fromkeys(("submits", "sticky", "unkeyed", "restarts"), 0)
        self._lock = threading.Lock()
        self._next = 0

    def _make(self, index: int) -> Any:
        return self._executor(
            max_workers=1,
            initializer=_init_sticky_worker,
            initargs=(index, self._config, *self._initargs),
        )

    def pick(self, session_id: str | None) -> int:
        if session_id:
            self.counts["sticky"] += 1
            return zlib.crc32(session_id.encode("utf-8", "surrogatepass")) % self.n
        self.counts["unkeyed"] += 1
        with self._lock:
            order = [(self._next + k) % self.n for k in range(self.n)]
            index = min(order, key=lambda i: self.inflight[i])
            self._next = (index + 1) % self.n
        return index

    def _done(self, index: int, _future: Future) -> None:
        with self._lock:
            self.inflight[index] -= 1

    def submit(self, fn: Any, /, *args: Any, **kwargs: Any) -> Future:
        return self.submit_for_session(None, fn, *args, **kwargs)

    def submit_for_session(
        self,
        session_id: str | None,
        fn: Any,
        /,
        *args: Any,
        log_request_id: str | None = None,
        **kwargs: Any,
    ) -> Future:
        """Submit ``fn(*args, **kwargs)`` to the session's worker;
        ``log_request_id`` only labels a worker-restart warning."""
        index = self.pick(session_id)
        with self._lock:
            self.inflight[index] += 1
        try:
            try:
                future = self.executors[index].submit(fn, *args, **kwargs)
            except BrokenProcessPool:
                logger.warning(
                    "SGLang preprocess worker %d died; starting a new one for "
                    "request %s",
                    index,
                    log_request_id,
                )
                self.counts["restarts"] += 1
                self.executors[index].shutdown(wait=False, cancel_futures=True)
                self.executors[index] = self._make(index)
                future = self.executors[index].submit(fn, *args, **kwargs)
        except BaseException:
            with self._lock:
                self.inflight[index] -= 1
            raise
        future.add_done_callback(lambda f, i=index: self._done(i, f))
        self.counts["submits"] += 1
        if self.counts["submits"] % self.log_every == 0:
            logger.info("%s", self.summary())
        return future

    def summary(self) -> str:
        c = self.counts
        return (
            f"SGLang segment cache pool: submits={c['submits']} sticky={c['sticky']} "
            f"unkeyed={c['unkeyed']} restarts={c['restarts']} "
            f"inflight={','.join(map(str, self.inflight))}"
        )

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        for executor in self.executors:
            executor.shutdown(wait=wait, cancel_futures=cancel_futures)


def _request_session_id(context: Any | None) -> str | None:
    """The request's session id: the session the HTTP frontend resolved from
    the request's session headers (``x-dynamo-session-id``, a coding agent's
    session header or ``x-session-affinity``), else request metadata
    ``session-id``."""
    if context is None:
        return None
    metadata = getattr(context, "metadata", None)
    try:
        metadata_id = metadata.get(SESSION_ID_METADATA_KEY) if metadata else None
    except (AttributeError, TypeError):  # metadata without a dict-like get()
        metadata_id = None  # the session id is best effort: route as unkeyed
    for value in (getattr(context, "session_affinity_id", None), metadata_id):
        value = value.strip() if isinstance(value, str) else None
        if value:
            return value
    return None


def _load_chat_template(chat_template: str | None) -> str | None:
    """Load a chat template override from a Jinja template file."""
    if not chat_template:
        return None
    if chat_template_exists(chat_template):
        raise ValueError(
            "SGLang built-in chat template names are not supported by "
            "Dynamo's SGLang chat processor; pass a .jinja template file path."
        )
    expanded_template = os.path.expanduser(os.path.expandvars(chat_template))
    if not os.path.exists(expanded_template):
        raise FileNotFoundError(f"Chat template file not found: {expanded_template}")
    if not os.path.isfile(expanded_template):
        raise FileNotFoundError(
            f"Chat template path is not a file: {expanded_template}"
        )
    if not expanded_template.endswith(".jinja"):
        raise ValueError(
            "Dynamo's SGLang chat processor supports only .jinja chat template "
            f"files, got: {expanded_template}"
        )
    return read_jinja_chat_template(expanded_template, backend="sglang")


@dataclass
class SglangPreprocessWorkerResult:
    """Picklable return value from the SGLang preprocess worker."""

    prompt_token_ids: list[int]
    dynamo_preproc: dict[str, Any]
    request: dict[str, Any]
    force_reasoning: bool = False
    named_zero_arg_tool: str | None = None
    # Keep the same boundary parser in the pool and inline paths, including
    # tool requests that display reasoning as content.
    effective_reasoning_parser_name: str | None = None


def _init_worker(
    model_path: str,
    tool_call_parser_name: str | None,
    reasoning_parser_name: str | None,
    exclude_tools_when_tool_choice_none: bool = True,
    trust_remote_code: bool = False,
    template_force_reasoning: bool = False,
    chat_template: str | None = None,
    default_thinking_mode: str | None = None,
    structural_tag_mode: str = "off",
    structural_tag_scope: str = "auto",
    structural_tag_schema: str = "auto",
    full_assistant_ebnf_supported: bool = False,
    isolate_tool_call_markers: bool = False,
    tokenizer_backend: str = "huggingface",
    tokenizer_fallback: bool = True,
) -> None:
    """Initialize a worker process with its own tokenizer."""
    global _w_full_assistant_ebnf_supported
    global _w_tokenizer, _w_tool_call_parser_name, _w_reasoning_parser_name
    global _w_exclude_tools_when_tool_choice_none, _w_template_force_reasoning
    global _w_default_thinking_mode, _w_structural_tag_mode
    global _w_structural_tag_scope, _w_structural_tag_schema, _w_prompt_renderer
    _w_tokenizer, _ = _load_tokenizer_with_fallback(
        model_path, trust_remote_code, tokenizer_backend, tokenizer_fallback
    )
    if chat_template is not None:
        _w_tokenizer.chat_template = chat_template
    _w_tool_call_parser_name = tool_call_parser_name
    _w_reasoning_parser_name = reasoning_parser_name
    _w_exclude_tools_when_tool_choice_none = exclude_tools_when_tool_choice_none
    _w_template_force_reasoning = template_force_reasoning
    _w_default_thinking_mode = default_thinking_mode
    _w_structural_tag_mode = structural_tag_mode
    _w_structural_tag_scope = structural_tag_scope
    _w_structural_tag_schema = structural_tag_schema
    _w_full_assistant_ebnf_supported = full_assistant_ebnf_supported
    _w_prompt_renderer = build_prompt_renderer(
        _w_tokenizer,
        model_path=model_path,
        chat_template=chat_template,
        tool_call_parser_name=tool_call_parser_name,
        reasoning_parser_name=reasoning_parser_name,
        isolate_tool_call_markers=isolate_tool_call_markers,
    )


def _preprocess_worker(
    request: dict[str, Any],
    model_name: str,
    eos_token_ids: list[int] | None,
    request_id: str | None = None,
) -> SglangPreprocessWorkerResult:
    """Preprocess a request in a worker process and return a picklable result."""
    if _w_segment_memo is not None:
        _w_segment_memo.request_id = request_id
    pre = preprocess_chat_request(
        request,
        tokenizer=_w_tokenizer,
        tool_call_parser_name=_w_tool_call_parser_name,
        reasoning_parser_name=_w_reasoning_parser_name,
        exclude_tools_when_tool_choice_none=_w_exclude_tools_when_tool_choice_none,
        template_force_reasoning=_w_template_force_reasoning,
        default_thinking_mode=_w_default_thinking_mode,
        structural_tag_mode=_w_structural_tag_mode,
        structural_tag_scope=_w_structural_tag_scope,
        structural_tag_schema=_w_structural_tag_schema,
        prompt_renderer=_w_prompt_renderer,
        full_assistant_ebnf_supported=_w_full_assistant_ebnf_supported,
    )

    n = request.get("n", 1)
    if n != 1:
        raise PreprocessError(_unsupported_n_message(n))

    dynamo_preproc = _build_dynamo_preproc(
        request,
        pre.prompt_token_ids,
        model_name,
        eos_token_ids,
        pre.guided_decoding,
        pre.tool_call_parser,
        pre.reasoning_parser,
        require_reasoning=_guided_output_requires_reasoning(
            request, pre.force_reasoning, _w_reasoning_parser_name, pre.guided_decoding
        ),
        force_reasoning=pre.force_reasoning,
        rendered_image_urls=pre.rendered_image_urls,
        positional_tool_history=pre.positional_tool_history,
    )

    effective_reasoning_parser_name = _effective_reasoning_parser_name(
        request, _w_reasoning_parser_name, pre.force_reasoning
    )
    if _w_segment_memo is not None:
        _w_segment_memo.note_request()

    return SglangPreprocessWorkerResult(
        prompt_token_ids=pre.prompt_token_ids,
        dynamo_preproc=dynamo_preproc,
        request=request,
        force_reasoning=pre.force_reasoning,
        effective_reasoning_parser_name=effective_reasoning_parser_name,
        named_zero_arg_tool=pre.named_zero_arg_tool,
    )


def _build_dynamo_preproc(
    request: dict[str, Any],
    prompt_token_ids: list[int],
    model_name: str,
    eos_token_ids: int | list[int] | None,
    guided_decoding: dict[str, Any] | None = None,
    tool_call_parser: ToolCallParserType | None = None,
    reasoning_parser: ReasoningParser | None = None,
    require_reasoning: bool = False,
    force_reasoning: bool = False,
    *,
    positional_tool_history: list[dict[str, Any]] | None = None,
    rendered_image_urls: list[str] | None = None,
) -> dict[str, Any]:
    """Build the Dynamo preprocessed request dict from request fields.

    RoutedEngine.generate fills what is left out here from the client's
    request: routing hints, the cache salt and nvext passthrough arguments.
    """
    thinking_token_budget = resolve_thinking_token_budget(request)
    require_reasoning = require_reasoning or (
        thinking_token_budget is not None
        and force_reasoning
        and not (guided_decoding or {}).get("ebnf_full_assistant", False)
    )
    max_tokens = request.get("max_completion_tokens") or request.get("max_tokens")

    stop = request.get("stop")
    stop_token_ids = _request_stop_token_ids(request)
    if isinstance(stop, str):
        stop = [stop]
    elif isinstance(stop, list) and all(
        isinstance(item, int) and not isinstance(item, bool) for item in stop
    ):
        stop = []
    elif stop is None:
        stop = []

    # PreprocessedRequest.logit_bias is HashMap<u32, f32>, so JSON's str keys must
    # become int; the HTTP layer has already validated the keys and values.
    logit_bias = request.get("logit_bias")
    logit_bias = (
        {int(k): float(v) for k, v in logit_bias.items()} if logit_bias else None
    )

    preproc: dict[str, Any] = {
        "model": model_name,
        "token_ids": prompt_token_ids,
        "require_reasoning": require_reasoning,
        "stop_conditions": {
            "max_tokens": max_tokens,
            "stop": stop,
            "stop_token_ids": stop_token_ids,
            "min_tokens": request.get("min_tokens", 0),
            "ignore_eos": request.get("ignore_eos", False),
            "max_thinking_tokens": thinking_token_budget,
        },
        "sampling_options": {
            "n": request.get("n", 1),
            "presence_penalty": request.get("presence_penalty", 0.0),
            "frequency_penalty": request.get("frequency_penalty", 0.0),
            "repetition_penalty": request.get("repetition_penalty", 1.0),
            "temperature": request.get("temperature", 1.0),
            "top_p": request.get("top_p", 1.0),
            # SGLang uses -1 for "disabled", OpenAI/vLLM use 0
            "top_k": request.get("top_k", 0) or -1,
            "min_p": request.get("min_p", 0.0),
            "seed": request.get("seed"),
            "logit_bias": logit_bias,
            "guided_decoding": guided_decoding,
        },
        "output_options": {
            "logprobs": _request_logprobs_count(request),
            "prompt_logprobs": (
                request.get("prompt_logprobs")
                if request.get("stream") is not True
                or nvext_extra_field_requested(request, "prompt_logprobs")
                else None
            ),
            # Preserve special tokens when a parser is active so delimiters
            # remain visible. Mirrors the post-processor's decode behavior.
            "skip_special_tokens": resolve_skip_special_tokens(
                request.get("skip_special_tokens"),
                has_parser=tool_call_parser is not None or reasoning_parser is not None,
            ),
            "return_tokens_as_token_ids": request.get("return_tokens_as_token_ids"),
        },
        "eos_token_ids": _normalize_eos_token_ids(eos_token_ids),
        "annotations": [],
    }
    if (watermarking := request.get("watermarking")) is not None:
        preproc["sampling_options"]["watermarking"] = watermarking

    try:
        # Forward multimodal URLs so the backend handler can load the media.
        media_messages = (
            positional_tool_history
            if positional_tool_history is not None
            else request.get("messages", [])
        )
        mm_data, mm_uuids = extract_mm_urls(media_messages)
        reject_unsupported_multimodal_uuids(mm_uuids)
    except ValueError as exc:
        raise PreprocessError(str(exc)) from exc
    if mm_data:
        if rendered_image_urls is not None:
            mm_data["image_url"] = [{"Url": url} for url in rendered_image_urls]
        preproc["multi_modal_data"] = mm_data

    return preproc


class SglangProcessor:
    def __init__(
        self,
        tokenizer,
        routed_engine: RoutedEngine,
        tool_call_parser_name: str | None,
        reasoning_parser_name: str | None,
        eos_token_ids: list[int] | None,
        debug_perf: bool = False,
        preprocess_pool: ProcessPoolExecutor | StickyPreprocessPool | None = None,
        preprocess_workers: int = 0,
        stream_interval: int = 1,
        default_thinking_mode: str | None = None,
        structural_tag_mode: str = "off",
        structural_tag_scope: str = "auto",
        structural_tag_schema: str = "auto",
        prompt_renderer: PromptRenderer | None = None,
        full_assistant_ebnf_supported: bool = False,
    ):
        self.tokenizer = tokenizer
        # Detect force_reasoning once from the chat template, matching
        # sglang's template_manager. Per-request overrides still apply
        # (see resolve_request_force_reasoning).
        self.template_force_reasoning = detect_force_reasoning_from_template(
            getattr(tokenizer, "chat_template", None)
        )
        if self.template_force_reasoning:
            logger.info(
                "Detected force-reasoning pattern in chat template; "
                "thinking tokens will route to delta.reasoning_content by "
                "default (clients can opt out via "
                "separate_reasoning=false or "
                "chat_template_kwargs.enable_thinking=false)."
            )
        self.routed_engine = routed_engine
        self.tool_call_parser_name = tool_call_parser_name
        self.reasoning_parser_name = reasoning_parser_name
        self.exclude_tools_when_tool_choice_none = True
        self.eos_token_ids = _normalize_eos_token_ids(eos_token_ids)
        self.debug_perf = debug_perf
        self.stream_interval = stream_interval
        self.default_thinking_mode = default_thinking_mode
        self.structural_tag_mode = structural_tag_mode
        self.structural_tag_scope = structural_tag_scope
        self.structural_tag_schema = structural_tag_schema
        self.full_assistant_ebnf_supported = full_assistant_ebnf_supported
        self.prompt_renderer = prompt_renderer
        self.deepseek_spec = (
            prompt_renderer.recipe_spec
            if isinstance(prompt_renderer, DeepSeekPromptRenderer)
            else None
        )
        self.preprocess_pool = preprocess_pool
        if preprocess_pool is not None:
            self._worker_semaphore: asyncio.Semaphore | None = asyncio.Semaphore(
                preprocess_workers + 2
            )
        else:
            self._worker_semaphore = None

    async def generator(
        self, request: dict[str, Any], context: Any | None = None
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Main entry point: preprocess, route, post-process a chat request."""
        request = _normalize_inline_audio(request)
        if request.get("responses_native_tools") and not (
            self.exclude_tools_when_tool_choice_none
            and request.get("tool_choice") == "none"
        ):
            # Inline and pool postprocessing must use the same tool identities
            # as the prompt, including when parsers are recreated in the parent.
            request = responses_tools_request(
                request, resolve_responses_template(self.tokenizer, request)
            )
        if self.debug_perf:
            active = enter_generator()
            t_start = time.monotonic()
            logger.info("[perf] sglang generator enter: active_requests=%d", active)

        try:
            if self.preprocess_pool is None:
                async for item in self._generator_inner(request, context=context):
                    yield item
            else:
                async for item in self._generator_inner_pool(request, context=context):
                    yield item
        finally:
            if self.debug_perf:
                active = exit_generator()
                elapsed_ms = (time.monotonic() - t_start) * 1000.0
                logger.info(
                    "[perf] sglang generator exit: total=%.2fms active_requests=%d",
                    elapsed_ms,
                    active,
                )

    def _build_postprocessor(
        self,
        request: dict[str, Any],
        dynamo_preproc: dict[str, Any],
        *,
        tool_call_parser: ToolCallParserType | None,
        reasoning_parser: ReasoningParser | None,
        named_zero_arg_tool: str | None,
        prompt_token_ids: list[int],
    ) -> SglangStreamingPostProcessor:
        """Parsers are passed in because the pool path must recreate them in the
        main process; they are not picklable.
        """
        tool_choice = request.get("tool_choice")
        named_tool = (
            tool_choice["function"]["name"]
            if isinstance(tool_choice, dict) and _is_named_tool_choice(tool_choice)
            else None
        )
        recipe_parser = None
        if self.deepseek_spec is not None and not isinstance(
            tool_call_parser, JsonArrayParser
        ):
            recipe_request = _with_thinking_template_kwargs(
                request, self.default_thinking_mode
            )
            recipe_request["separate_reasoning"] = _client_wants_separate_reasoning(
                request
            )
            recipe_parser = create_recipe_output_parser(
                recipe_request,
                tokenizer=self.tokenizer,
                spec=self.deepseek_spec,
                reasoning_parser_name=self.reasoning_parser_name,
                tool_call_parser_name=self.tool_call_parser_name,
                parse_tool_calls=tool_call_parser is not None,
                json_content=_guided_json_is_content(dynamo_preproc),
            )
        return SglangStreamingPostProcessor(
            tokenizer=self.tokenizer,
            tool_call_parser=tool_call_parser,
            reasoning_parser=reasoning_parser,
            history_tool_calls_count=_get_history_tool_calls_count(
                request.get("messages", [])
            ),
            sglang_tools=convert_tools(
                request.get("chat_template_tools") or request.get("tools")
            ),
            tool_call_parser_name=self.tool_call_parser_name,
            named_zero_arg_tool=named_zero_arg_tool,
            named_tool=named_tool,
            guided_json_is_content=_guided_json_is_content(dynamo_preproc),
            separate_reasoning=_client_wants_separate_reasoning(request),
            eos_token_ids=self.eos_token_ids,
            prompt_token_ids=prompt_token_ids,
            stop_strings=_request_stop_strings(request),
            skip_special_tokens=request.get("skip_special_tokens"),
            stop_token_ids=set(_request_stop_token_ids(request)),
            recipe_parser=recipe_parser,
            native_glm_stream=(
                request.get("stream", False)
                if self.tool_call_parser_name == "glm47"
                and self.reasoning_parser_name in (None, "glm45")
                else None
            ),
        )

    async def _generator_inner(
        self, request: dict[str, Any], context: Any | None = None
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Single-process path: preprocess, dispatch, stream post-process."""
        request_id = request_id_from_context(context)

        try:
            if self.debug_perf:
                t0 = time.monotonic()

            pre = preprocess_chat_request(
                request,
                tokenizer=self.tokenizer,
                tool_call_parser_name=self.tool_call_parser_name,
                reasoning_parser_name=self.reasoning_parser_name,
                exclude_tools_when_tool_choice_none=self.exclude_tools_when_tool_choice_none,
                template_force_reasoning=self.template_force_reasoning,
                default_thinking_mode=self.default_thinking_mode,
                structural_tag_mode=self.structural_tag_mode,
                structural_tag_scope=self.structural_tag_scope,
                structural_tag_schema=self.structural_tag_schema,
                prompt_renderer=self.prompt_renderer,
                full_assistant_ebnf_supported=self.full_assistant_ebnf_supported,
            )

            if self.debug_perf:
                t1 = time.monotonic()
                logger.info(
                    "[perf] sglang preprocess: %.2fms (request=%s)",
                    (t1 - t0) * 1000.0,
                    request_id,
                )

            tokens = pre.prompt_token_ids

            n = request.get("n", 1)
            if n != 1:
                logger.error("Unsupported n=%d, only n=1 is supported", n)
                raise InvalidArgument(_unsupported_n_message(n))

            dynamo_preproc = _build_dynamo_preproc(
                request,
                tokens,
                request["model"],
                self.eos_token_ids,
                pre.guided_decoding,
                pre.tool_call_parser,
                pre.reasoning_parser,
                require_reasoning=_guided_output_requires_reasoning(
                    request,
                    pre.force_reasoning,
                    self.reasoning_parser_name,
                    pre.guided_decoding,
                ),
                force_reasoning=pre.force_reasoning,
                rendered_image_urls=pre.rendered_image_urls,
                positional_tool_history=pre.positional_tool_history,
            )
        except PreprocessError as exc:
            raise InvalidArgument(str(exc)) from exc
        except InvalidArgument:
            raise
        except Exception as exc:
            logger.exception("SGLang preprocessing failed for request %s", request_id)
            raise Unknown(f"Preprocessing error: {exc}") from exc

        post = self._build_postprocessor(
            request,
            dynamo_preproc,
            tool_call_parser=pre.tool_call_parser,
            reasoning_parser=pre.reasoning_parser,
            named_zero_arg_tool=pre.named_zero_arg_tool,
            prompt_token_ids=pre.prompt_token_ids,
        )

        async for item in self._generate_and_stream(
            request_id, request, dynamo_preproc, post, context=context
        ):
            yield item

    async def _generator_inner_pool(
        self, request: dict[str, Any], context: Any | None = None
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Pool path: preprocess in worker, stream in main process."""
        request_id = request_id_from_context(context)

        # --- Phase 1: Preprocess (semaphore held) ---
        assert self._worker_semaphore is not None
        assert self.preprocess_pool is not None
        try:
            async with self._worker_semaphore:
                work = (
                    _preprocess_worker,
                    request,
                    request["model"],
                    self.eos_token_ids,
                    request_id,
                )
                if isinstance(self.preprocess_pool, StickyPreprocessPool):
                    future = self.preprocess_pool.submit_for_session(
                        _request_session_id(context), *work, log_request_id=request_id
                    )
                else:
                    future = self.preprocess_pool.submit(*work)
                preproc_result: SglangPreprocessWorkerResult = (
                    await asyncio.wrap_future(future)
                )
        except InvalidArgument:
            raise
        except PreprocessError as exc:
            raise InvalidArgument(str(exc)) from exc
        except Exception as exc:
            logger.exception(
                "SGLang worker preprocessing failed for request %s", request_id
            )
            raise Unknown(f"Worker error: {exc}") from exc

        # --- Phase 2: Recreate parsers in main process (not picklable) ---
        # The worker already decided effective_reasoning_parser_name based on
        # the request's separate_reasoning flag and computed force_reasoning;
        # we mirror those choices to keep pool- and inline-path outputs
        # identical.
        tool_call_parser, reasoning_parser = create_parsers(
            request,
            tool_call_parser_name=self.tool_call_parser_name,
            reasoning_parser_name=preproc_result.effective_reasoning_parser_name,
            force_reasoning=preproc_result.force_reasoning,
            guided_decoding=preproc_result.dynamo_preproc["sampling_options"][
                "guided_decoding"
            ],
            tokenizer=self.tokenizer,
        )

        post = self._build_postprocessor(
            request,
            preproc_result.dynamo_preproc,
            tool_call_parser=tool_call_parser,
            reasoning_parser=reasoning_parser,
            named_zero_arg_tool=preproc_result.named_zero_arg_tool,
            prompt_token_ids=preproc_result.prompt_token_ids,
        )

        async for item in self._generate_and_stream(
            request_id,
            request,
            preproc_result.dynamo_preproc,
            post,
            context=context,
        ):
            yield item

    async def _generate_and_stream(
        self,
        request_id: str,
        request: dict[str, Any],
        dynamo_preproc: dict[str, Any],
        post: SglangStreamingPostProcessor,
        context: Any | None = None,
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Shared streaming logic for both single-process and pool paths.

        Yields parsed steps; Dynamo builds the response chunks from them.
        """
        token_count = 0
        post_proc_total_ms = 0.0
        stream_interval = self.stream_interval
        prompt_logprobs = PromptLogprobsAccumulator(request)
        logprobs_count = _request_logprobs_count(request)
        include_completion_ids = nvext_extra_field_requested(
            request, "completion_token_ids"
        )

        try:
            dynamo_stream = await self.routed_engine.generate(
                dynamo_preproc, context=context
            )

            # Accumulate tokens for batched detokenization when
            # stream_interval > 1.  Flush every N tokens or on
            # finish_reason.  Use si=1 for the first chunk to minimize
            # TTFT, then switch to the configured interval.
            pending_token_ids: list[int] = []
            pending_log_probs: list[float] | None = None
            pending_top_logprobs: list[list[dict[str, Any]]] | None = None
            # Requested generated IDs wait here while parsing emits no chunk.
            completion_ids: list[int] = []
            # Generated IDs no step has reported yet: their text is not decoded.
            unreported_ids: list[int] = []
            engine_report: dict[str, Any] = {}
            pending_terminal: dict[str, Any] | None = None
            first_chunk = True

            def flush_pending(
                *,
                finish_reason: str | None,
                raw_finish_reason: Any,
                stop_reason: Any | None,
                stop_terminated: bool,
                aborted: bool = False,
            ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
                nonlocal pending_token_ids
                nonlocal pending_log_probs
                nonlocal pending_top_logprobs
                nonlocal completion_ids
                nonlocal unreported_ids
                nonlocal engine_report
                nonlocal first_chunk
                nonlocal post_proc_total_ms
                nonlocal token_count

                chunk_token_count = len(pending_token_ids)
                mapped_response: dict[str, Any] = {
                    "token_ids": pending_token_ids,
                    "finish_reason": finish_reason,
                    "stop_reason": stop_reason,
                    "stop_terminated": stop_terminated,
                    "aborted": aborted,
                }
                if pending_log_probs is not None:
                    mapped_response["log_probs"] = pending_log_probs
                if pending_top_logprobs is not None:
                    mapped_response["top_logprobs"] = pending_top_logprobs

                if self.debug_perf:
                    t_pp0 = time.monotonic()

                output = post.process_output(mapped_response)
                prefixes = []
                if isinstance(output, list):
                    # The last step accounts for the whole batch. Earlier
                    # steps carry only the ordered deltas from that batch.
                    for earlier in output[:-1]:
                        prefix: dict[str, Any] = {
                            "_dynamo_parsed": True,
                            "index": 0,
                            "delta": earlier["delta"],
                        }
                        if include_completion_ids:
                            prefix["completion_token_ids"] = []
                        prefixes.append(prefix)
                    choice = output[-1] if output else None
                else:
                    choice = output
                # Tokens after a stop the processor matched are not reported. The
                # token that completes the stop is.
                dropped = post.post_stop_token_count() if post.locally_finished else 0
                # IDs whose text the decoder still holds wait for a later step: a
                # stop string found in that text drops the ones after it. The step
                # that ends the choice reports what is left.
                undecoded = (
                    0
                    if finish_reason is not None or aborted or post.locally_finished
                    else post.undecoded_token_count
                )
                if unreported_ids or dropped or undecoded:
                    unreported_ids.extend(pending_token_ids)
                    undecoded = min(undecoded, len(unreported_ids))
                    final = max(0, len(unreported_ids) - dropped - undecoded)
                    step_token_ids = unreported_ids[:final]
                    unreported_ids = (
                        unreported_ids[len(unreported_ids) - undecoded :]
                        if undecoded
                        else []
                    )
                else:
                    step_token_ids = pending_token_ids
                if include_completion_ids:
                    completion_ids.extend(pending_token_ids)
                    if dropped:
                        # IDs that decoding withheld before the stop are still queued.
                        del completion_ids[len(completion_ids) - dropped :]

                if self.debug_perf:
                    t_pp1 = time.monotonic()
                    post_proc_total_ms += (t_pp1 - t_pp0) * 1000.0
                    token_count += chunk_token_count

                # Every generated token up to a local stop counts, whether or not
                # the parsers released anything for it.
                step: dict[str, Any] = {
                    "_dynamo_parsed": True,
                    "index": 0,
                    "token_ids": step_token_ids,
                    **engine_report,
                }
                if include_completion_ids:
                    # IDs go out with the text they belong to.
                    step["completion_token_ids"] = completion_ids if choice else []
                if choice:
                    step["delta"] = choice["delta"]
                    step["logprobs"] = choice.get("logprobs")
                    step_finish = parsed_finish_reason(
                        choice.get("finish_reason"),
                        raw_finish_reason,
                        local_stop=post.locally_finished,
                    )
                    if step_finish is not None:
                        step["finish_reason"] = step_finish
                        # A stop the processor matched cut the output, so it is the
                        # reason, ahead of what the worker reports in the same frame.
                        local_stop_reason = post.local_stop_reason
                        if post.locally_finished and step_finish == "stop":
                            effective_stop_reason = (
                                local_stop_reason
                                if local_stop_reason is not None
                                else stop_reason
                            )
                        else:
                            effective_stop_reason = (
                                stop_reason
                                if stop_reason is not None
                                else local_stop_reason
                            )
                        if effective_stop_reason is not None:
                            step["stop_reason"] = effective_stop_reason
                    if include_completion_ids:
                        completion_ids = []

                pending_token_ids = []
                pending_log_probs = None
                pending_top_logprobs = None
                engine_report = {}
                first_chunk = False
                return prefixes, step

            async for dynamo_response in dynamo_stream:
                if dynamo_response.is_error():
                    comments = dynamo_response.comments() or []
                    message = "; ".join(comments) or "unknown routed_engine error"
                    logger.error(
                        "routed_engine error for request %s: %s",
                        request_id,
                        message,
                    )
                    yield as_error_envelope(make_internal_error(request_id, message))
                    break
                engine_response = dynamo_response.data()

                if engine_response is None:
                    # No data or error fields, means we may have a comment or other kind of event.
                    # Skip for now.
                    continue

                if (
                    not isinstance(engine_response, dict)
                    or "token_ids" not in engine_response
                ):
                    yield as_error_envelope(
                        handle_engine_error(engine_response, request_id, logger)
                    )
                    break

                raw_finish_reason = engine_response.get("finish_reason")
                # Backend errors (structured or legacy "error: ..." strings)
                # end the stream before OpenAI finish-reason projection.
                error_message = _finish_reason_error_message(raw_finish_reason)
                if error_message is not None:
                    logger.error(
                        "Router reported a generation error for request %s: %s",
                        request_id,
                        error_message,
                    )
                    yield as_error_envelope(
                        make_internal_error(request_id, error_message)
                    )
                    break
                finish_reason = _map_finish_reason(raw_finish_reason)
                aborted = isinstance(raw_finish_reason, str) and (
                    raw_finish_reason == "cancelled"
                    or raw_finish_reason.startswith("abort")
                )
                backend_finished = raw_finish_reason is not None
                prompt_logprobs.update(engine_response)
                if pending_terminal is not None:
                    # The held step ends the choice, so the worker's late reports
                    # go on it.
                    _merge_engine_report(pending_terminal, engine_response)
                    if prompt_logprobs.needs_payload and not backend_finished:
                        continue
                    yield pending_terminal
                    pending_terminal = None
                    break

                new_ids = engine_response["token_ids"]
                log_probs = (
                    engine_response.get("log_probs")
                    if logprobs_count is not None
                    else None
                )
                top_logprobs = (
                    engine_response.get("top_logprobs") if logprobs_count else None
                )
                if top_logprobs is not None:
                    top_logprobs = [
                        entries[:logprobs_count] for entries in top_logprobs
                    ]

                if new_ids and pending_token_ids and not aborted:
                    pending_logprob_shape = (
                        pending_log_probs is not None,
                        pending_top_logprobs is not None,
                    )
                    chunk_logprob_shape = (
                        log_probs is not None,
                        top_logprobs is not None,
                    )
                    if pending_logprob_shape != chunk_logprob_shape:
                        prefixes, step = flush_pending(
                            finish_reason=None,
                            raw_finish_reason=None,
                            stop_reason=None,
                            stop_terminated=False,
                        )
                        for prefix in prefixes:
                            yield prefix
                        if post.locally_finished:
                            # This frame's tokens follow the stop and are dropped,
                            # so its report goes on the choice's last step.
                            _merge_engine_report(step, engine_response)
                        if (
                            post.locally_finished
                            and prompt_logprobs.needs_payload
                            and not backend_finished
                        ):
                            pending_terminal = step
                            continue
                        yield step
                        if post.locally_finished:
                            break

                stop_reason = engine_response.get("stop_reason")
                stop_terminated = raw_finish_reason in {"eos", "stop"}

                # The frame's report leaves with the step that carries its tokens.
                _merge_engine_report(engine_report, engine_response)
                pending_token_ids.extend(new_ids)
                if log_probs is not None:
                    if pending_log_probs is None:
                        pending_log_probs = []
                    pending_log_probs.extend(log_probs)
                if top_logprobs is not None:
                    if pending_top_logprobs is None:
                        pending_top_logprobs = []
                    pending_top_logprobs.extend(top_logprobs)

                # Flush on finish or when we've accumulated enough tokens.
                # First chunk flushes immediately (si=1) to minimize TTFT.
                flush_threshold = (
                    1 if first_chunk or post.has_pending_stop_text else stream_interval
                )
                if finish_reason or len(pending_token_ids) >= flush_threshold:
                    prefixes, step = flush_pending(
                        finish_reason=finish_reason,
                        raw_finish_reason=raw_finish_reason,
                        stop_reason=stop_reason,
                        stop_terminated=stop_terminated,
                        aborted=aborted,
                    )
                    for prefix in prefixes:
                        yield prefix
                    if (
                        post.locally_finished
                        and prompt_logprobs.needs_payload
                        and not backend_finished
                    ):
                        # Preserve terminal metadata without emitting post-stop text.
                        pending_terminal = step
                        continue
                    yield step
                    if post.locally_finished or aborted:
                        break
            else:
                if pending_terminal is not None:
                    yield pending_terminal
        except (InvalidArgument, RoutedEngineError, Unknown, WorkerUnavailable):
            raise
        except Exception as e:
            logger.exception("Error generating response for request %s", request_id)
            raise Unknown(
                f"Error generating response for request {request_id}: {e}"
            ) from e
        finally:
            if self.debug_perf and token_count > 0:
                logger.info(
                    "[perf] sglang stream done: request=%s tokens=%d "
                    "post_processor_total=%.2fms (%.3fms/tok)",
                    request_id,
                    token_count,
                    post_proc_total_ms,
                    post_proc_total_ms / token_count,
                )


class SglangEngineFactory:
    def __init__(
        self,
        config: FrontendConfig,
        debug_perf: bool = False,
        tool_call_parser_name: str | None = None,
        reasoning_parser_name: str | None = None,
        chat_template: str | None = None,
    ):
        self.config = config
        self.debug_perf = debug_perf
        self.tool_call_parser_name = tool_call_parser_name
        self.reasoning_parser_name = reasoning_parser_name
        self.chat_template = chat_template

        self.trust_remote_code = config.trust_remote_code
        self.tokenizer_backend = _sglang_tokenizer_backend(config.tokenizer_backend)
        self.tokenizer_fallback = config.tokenizer_fallback
        self.stream_interval = 20
        raw_stream_interval = os.getenv("DYN_SGLANG_STREAM_INTERVAL")
        if raw_stream_interval:
            try:
                self.stream_interval = max(1, int(raw_stream_interval))
            except ValueError:
                logger.warning(
                    "Invalid DYN_SGLANG_STREAM_INTERVAL=%r, using default=%d",
                    raw_stream_interval,
                    self.stream_interval,
                )
        self.segment_cache = SegmentCacheConfig.from_env()

    async def chat_engine_factory(
        self,
        instance_id: ModelCardInstanceId,
        mdc: ModelDeploymentCard,
        routed_engine: RoutedEngine,
    ) -> PythonAsyncEngine:
        """Called by Rust when a model is discovered."""
        model_type = mdc.model_type()
        if not model_type.supports_chat():
            raise RuntimeError(
                f"model type {model_type} is not supported by this factory"
            )
        loop = asyncio.get_running_loop()

        local_dir = mdc.local_dir()
        if not os.path.isdir(local_dir):
            raise RuntimeError(
                f"MDC local_dir {local_dir!r} not populated for model {mdc.name()!r}; "
                f"download_config must run before the engine factory."
            )

        logger.info("Loading SGLang tokenizer from %s", local_dir)
        tokenizer, tokenizer_backend = _load_tokenizer_with_fallback(
            local_dir,
            self.trust_remote_code,
            self.tokenizer_backend,
            self.tokenizer_fallback,
        )
        logger.info("SGLang tokenizer backend: %s", tokenizer_backend)
        chat_template = _load_chat_template(self.chat_template)
        if chat_template is not None:
            logger.info("Using custom chat template override")
            tokenizer.chat_template = chat_template

        eos_token_ids = _model_eos_token_ids(tokenizer, local_dir)

        # Static reasoning-template scan (mirrors sglang's template_manager).
        # Shared with worker-pool processes via initargs so they compute the
        # same per-request force_reasoning flag as the main process.
        template_force_reasoning = detect_force_reasoning_from_template(
            getattr(tokenizer, "chat_template", None)
        )

        tool_call_parser_name = (
            self.tool_call_parser_name
            or _runtime_config_parser_name(mdc, "tool_call_parser")
        )
        reasoning_parser_name = (
            self.reasoning_parser_name
            or _runtime_config_parser_name(mdc, "reasoning_parser")
        )
        runtime_config = mdc.runtime_config()
        default_thinking_mode = runtime_default_thinking_mode(runtime_config)
        (
            structural_tag_mode,
            structural_tag_scope,
            structural_tag_schema,
        ) = runtime_structural_tag_options(runtime_config)
        runtime_data = runtime_config.get("runtime_data")
        full_assistant_ebnf_supported = (
            isinstance(runtime_data, dict)
            and runtime_data.get(SGLANG_EBNF_FULL_ASSISTANT_CAPABILITY) is True
        )

        if tool_call_parser_name:
            logger.info("SGLang tool call parser: %s", tool_call_parser_name)
        if reasoning_parser_name:
            logger.info("SGLang reasoning parser: %s", reasoning_parser_name)
        if default_thinking_mode:
            logger.info("SGLang default thinking mode: %s", default_thinking_mode)

        prompt_renderer = build_prompt_renderer(
            tokenizer,
            model_path=local_dir,
            chat_template=chat_template,
            tool_call_parser_name=tool_call_parser_name,
            reasoning_parser_name=reasoning_parser_name,
            isolate_tool_call_markers=self.config.isolate_tool_call_markers,
        )
        preprocess_pool: ProcessPoolExecutor | StickyPreprocessPool | None = None
        preprocess_workers = self.config.preprocess_workers
        assert preprocess_workers is not None  # Resolved by FrontendConfig.validate().
        if preprocess_workers > 0:
            logger.info(
                "Creating SGLang preprocess worker pool with %d workers for %s",
                preprocess_workers,
                local_dir,
            )
            initargs = (
                local_dir,
                tool_call_parser_name,
                reasoning_parser_name,
                self.config.exclude_tools_when_tool_choice_none,
                self.trust_remote_code,
                template_force_reasoning,
                chat_template,
                default_thinking_mode,
                structural_tag_mode,
                structural_tag_scope,
                structural_tag_schema,
                full_assistant_ebnf_supported,
                self.config.isolate_tool_call_markers,
                # The main process's result, so workers skip a failed backend.
                tokenizer_backend,
                self.tokenizer_fallback,
            )
            if self.segment_cache.enabled:
                c = self.segment_cache
                logger.info(
                    "SGLang segment cache on: segment ids memoized per preprocess "
                    "worker (budget_mb=%d, verify=%d, cached_workers=%s, "
                    "log_every=%d); sessions sticky by %r",
                    c.budget_mb,
                    c.verify,
                    "all" if c.cached_workers is None else c.cached_workers,
                    c.log_every,
                    SESSION_ID_METADATA_KEY,
                )
                preprocess_pool = StickyPreprocessPool(
                    preprocess_workers, initargs, self.segment_cache
                )
            else:
                preprocess_pool = ProcessPoolExecutor(
                    max_workers=preprocess_workers,
                    initializer=_init_worker,
                    initargs=initargs,
                )
            futures = [
                preprocess_pool.submit(worker_warmup) for _ in range(preprocess_workers)
            ]
            done, not_done = _futures_wait(futures, timeout=120)
            if not_done:
                for f in not_done:
                    f.cancel()
                preprocess_pool.shutdown(wait=False, cancel_futures=True)
                raise RuntimeError(
                    "Timed out waiting for SGLang preprocess worker pool warmup"
                )
            try:
                for f in done:
                    f.result()
            except Exception:
                preprocess_pool.shutdown(wait=False, cancel_futures=True)
                raise
            logger.info(
                "SGLang preprocess worker pool ready (%d workers)", preprocess_workers
            )
        elif self.segment_cache.enabled:
            logger.warning(
                "%s=1 needs --dyn-preprocess-workers > 0; the segment cache is off",
                SEGMENT_CACHE_ENV,
            )

        logger.info("SGLang processor stream_interval=%d", self.stream_interval)

        gen = SglangProcessor(
            tokenizer,
            routed_engine,
            tool_call_parser_name,
            reasoning_parser_name,
            eos_token_ids,
            debug_perf=self.debug_perf,
            preprocess_pool=preprocess_pool,
            preprocess_workers=preprocess_workers,
            stream_interval=self.stream_interval,
            default_thinking_mode=default_thinking_mode,
            structural_tag_mode=structural_tag_mode,
            structural_tag_scope=structural_tag_scope,
            structural_tag_schema=structural_tag_schema,
            prompt_renderer=prompt_renderer,
            full_assistant_ebnf_supported=full_assistant_ebnf_supported,
        )
        gen.exclude_tools_when_tool_choice_none = (
            self.config.exclude_tools_when_tool_choice_none
        )

        return PythonAsyncEngine(gen.generator, loop)
