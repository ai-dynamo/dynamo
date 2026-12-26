# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dynamo lifecycle and wire adaptation around vLLM's native decision strategies."""

import asyncio
import json
import logging
import math
import uuid
from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import cache
from typing import Any

from vllm.entrypoints.openai.decisions.adapters import (
    LABELS,
    input_text,
    make_read_question,
)
from vllm.entrypoints.openai.decisions.protocol import DecisionRequest
from vllm.entrypoints.openai.decisions.question_types import (
    Option,
    Question,
    StructuredDecisionError,
    get_question_type,
)
from vllm.entrypoints.openai.decisions.strategies import (
    ReadContext,
    ReadStrategy,
    select_read_strategy,
)
from vllm.renderers.online_renderer import OnlineRenderer

from dynamo.common.backend.health_check import build_raw_health_check_payload, is_probe
from dynamo.common.decision import DECISION_WORKER_V1, DecisionWorkerCapabilities
from dynamo.llm.exceptions import HttpError, InvalidArgument, WorkerOverloaded
from dynamo.runtime import Context

logger = logging.getLogger(__name__)
_CLEANUP_TIMEOUT = 5
_STARTUP_TIMEOUT = 30
_MAX_TOKENIZATION_BYTES = 16 * 1024 * 1024
_MAX_TOKENIZATION_TOKENS = 1_048_576
_request_scope: ContextVar["_ReadScope"] = ContextVar("decision_read_scope")


async def _join(task):
    interrupted = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            interrupted = True
    result = task.result()
    if interrupted:
        raise asyncio.CancelledError
    return result


async def _prepare(function, *args):
    # asyncio copies request-local budgets into the tokenizer thread.
    return await _join(asyncio.create_task(asyncio.to_thread(function, *args)))


@dataclass
class _ReadScope:
    input_limit: int
    context: Context
    bytes_left: int = _MAX_TOKENIZATION_BYTES
    tokens_left: int = _MAX_TOKENIZATION_TOKENS
    input_tokens: int = 0
    request_ids: set[str] = field(default_factory=set)
    iterators: set = field(default_factory=set)
    cleanup_errors: list[BaseException] = field(default_factory=list)

    def warn_cleanup(self, message, *, exc_info=None):
        logger.warning(
            "%s x_request_id=%s trace_id=%s span_id=%s",
            message,
            self.context.id(),
            self.context.trace_id,
            self.context.span_id,
            exc_info=exc_info,
        )

    def validate_prompts(self, prompts, context_length):
        if any(len(ids) > context_length for ids in prompts):
            raise InvalidArgument("decision prompt exceeds model context length")
        if sum(map(len, prompts)) > self.input_limit:
            raise InvalidArgument("decision input-token limit exceeded")

    def submit(self, prompt, request_id, context_length):
        ids = prompt["prompt_token_ids"]
        if len(ids) > context_length:
            raise InvalidArgument("decision prompt exceeds model context length")
        if self.input_tokens + len(ids) > self.input_limit:
            raise InvalidArgument("decision input-token limit exceeded")
        if request_id in self.request_ids:
            raise HttpError(502, "native decision reused an engine request ID")
        self.input_tokens += len(ids)
        self.request_ids.add(request_id)
        return ids


class _Tokenizer:
    def __init__(self, tokenizer):
        self._tokenizer = tokenizer

    def __getattr__(self, name):
        return getattr(self._tokenizer, name)

    def _tokenize(self, function, *args, **kwargs):
        scope = _request_scope.get(None)
        if scope is not None:
            scope.bytes_left -= len(
                json.dumps([args, kwargs], ensure_ascii=False).encode("utf-8")
            )
            if scope.bytes_left < 0:
                raise InvalidArgument("decision tokenization byte budget exceeded")
        result = function(*args, **kwargs)
        if scope is not None:
            ids = result["input_ids"] if isinstance(result, Mapping) else result
            scope.tokens_left -= (
                sum(map(len, ids))
                if ids and isinstance(ids[0], (list, tuple))
                else len(ids)
            )
            if scope.tokens_left < 0:
                raise InvalidArgument("decision tokenization work budget exceeded")
        return result

    def __call__(self, *args, **kwargs):
        return self._tokenize(self._tokenizer, *args, **kwargs)

    def encode(self, *args, **kwargs):
        return self._tokenize(self._tokenizer.encode, *args, **kwargs)

    def apply_chat_template(self, *args, **kwargs):
        return self._tokenize(self._tokenizer.apply_chat_template, *args, **kwargs)


class _Renderer:
    def __init__(self, renderer):
        self._renderer = renderer
        self._tokenizer = _Tokenizer(renderer.get_tokenizer())

    def __getattr__(self, name):
        return getattr(self._renderer, name)

    def get_tokenizer(self):
        return self._tokenizer


class _EngineClient:
    """Keep ownership of actual engine requests submitted by a native strategy."""

    def __init__(self, engine):
        self._engine = engine
        self.renderer = _Renderer(engine.renderer)

    def __getattr__(self, name):
        return getattr(self._engine, name)

    async def _stream(self, method, prompt, params, request_id, **kwargs):
        scope = _request_scope.get()
        ids = scope.submit(prompt, request_id, self.model_config.max_model_len)
        iterator = method(prompt, params, request_id, **kwargs)
        scope.iterators.add(iterator)
        finished = False
        completed = False
        try:
            async for output in iterator:
                if finished:
                    raise HttpError(
                        502, "native decision emitted output after its terminal result"
                    )
                error = getattr(output, "error", None)
                if error is not None:
                    raise error.to_exception()
                if output.finished:
                    if output.prompt_token_ids != list(ids):
                        raise HttpError(
                            502, "invalid native decision terminal metadata"
                        )
                    cached = output.num_cached_tokens
                    if type(cached) is not int or not 0 <= cached <= len(ids):
                        raise HttpError(502, "invalid native decision cache accounting")
                    finished = True
                yield output
            if not finished:
                raise HttpError(502, "native decision stream has no terminal result")
            completed = True
        finally:
            close = asyncio.ensure_future(iterator.aclose())
            try:
                await _join(close)
            except BaseException as cause:
                # _join can re-raise caller cancellation after a successful close.
                if close.cancelled() or close.exception() is not None:
                    scope.cleanup_errors.append(cause)
                    scope.warn_cleanup(
                        "Native decision iterator cleanup failed", exc_info=True
                    )
                else:
                    scope.iterators.discard(iterator)
                if completed:
                    raise
            else:
                scope.iterators.discard(iterator)

    def generate(self, prompt, sampling_params, request_id, **kwargs):
        return self._stream(
            self._engine.generate, prompt, sampling_params, request_id, **kwargs
        )

    def encode(self, prompt, pooling_params, request_id, **kwargs):
        return self._stream(
            self._engine.encode, prompt, pooling_params, request_id, **kwargs
        )


def _questions(request, max_options, adapt_question=make_read_question):
    if request["dialect"] == "OpenAi":
        questions = []
        for question in request["questions"]:
            candidates = question["candidates"]
            kind = question["kind"]
            item = {
                "type": kind.lower(),
                "instructions": question["instructions"],
            }
            if kind == "Choice":
                item["choices"] = [
                    {
                        "value": c["value"],
                        **(
                            {"description": c["description"]}
                            if c["description"] is not None
                            else {}
                        ),
                    }
                    for c in candidates
                ]
            elif kind == "Score":
                item["levels"] = [
                    {
                        "label": c["label"],
                        **(
                            {"description": c["description"]}
                            if c["description"] is not None
                            else {}
                        ),
                    }
                    for c in candidates
                ]
            questions.append(item)
        native = DecisionRequest.model_validate(
            {
                "model": request["model"],
                "input": request["input"],
                "questions": questions,
            }
        )
        return (
            input_text(native.input),
            [
                replace(adapt_question(i, q, max_options), id=f"question-{i}")
                for i, q in enumerate(native.questions)
            ],
        )

    questions = []
    for question in request["questions"]:
        candidates = question["candidates"]
        kind = question["kind"]
        instructions = question["instructions"]
        criteria: dict[str, str | None] | list[str | None]
        if kind == "Predicate":
            criteria = {
                value: c["description"]
                for value, c in zip(("true", "false"), candidates, strict=True)
                if c["description"] is not None
            }
        elif kind == "Choice":
            criteria = {str(c["value"]): c["description"] for c in candidates}
        else:
            criteria = [c["description"] for c in candidates]
        options = []
        typed = any(type(c["value"]) is bool for c in candidates)
        for candidate in candidates:
            name = (
                json.dumps(candidate["value"], ensure_ascii=False)
                if typed
                else str(candidate["value"])
            )
            description = candidate["description"]
            if kind == "Score":
                label = candidate["label"]
                name = label if label is not None else description or ""
                if label is not None and description:
                    name = f"{label} - {description}"
                description = None
            options.append(Option(name, description))
        native = {
            "id": f"question-{question['ordinal']}",
            "type": get_question_type(
                {"Predicate": "noul", "Choice": "choice", "Score": "score"}[kind]
            ),
            "instructions": instructions,
            "options": tuple(options),
            "labels": (),
        }
        # Older native SDKs only need rendered options; newer strategies also
        # preserve original criteria for checkpoint-owned interpretation.
        if "raw" in Question.__dataclass_fields__:
            native["raw"] = (instructions, criteria)
        questions.append(Question(**native))
    return request["input"], questions


@cache
def _request_limits():
    # Both public dialects share a capability, including native OpenAI adaptation.
    schema = DecisionRequest.model_json_schema()
    return (
        schema["properties"]["questions"]["maxItems"],
        len(LABELS),
    )


class DecisionWorker:
    def __init__(self, engine):
        if not (
            {"prepare", "validate_prompts"} <= ReadContext.__dataclass_fields__.keys()
            and {"_prepare", "_validate_prompts", "make_read_question"}
            <= ReadStrategy.__dict__.keys()
        ):
            raise RuntimeError(
                "native decision workers require the vLLM bounded-preparation SDK update"
            )
        self.engine = engine
        self.admission = asyncio.Semaphore(
            engine.vllm_config.scheduler_config.max_num_seqs
        )
        self.strategy: ReadStrategy | None = None
        self._unsettled = False
        self._drains = set()

    def capabilities(self) -> DecisionWorkerCapabilities:
        strategy = self.strategy
        assert strategy is not None, "decision worker is not initialized"
        limits = strategy.limits()
        questions, candidates = _request_limits()
        return {
            "max_questions": min(limits.max_questions, questions),
            "max_candidates": (
                min(limits.max_options, candidates)
                if limits.labeled
                else limits.max_options
            ),
            "question_types": ["Predicate", "Choice", "Score"],
            "measured_cache_reads": True,
            "prompt_format_version": 1,
        }

    @staticmethod
    def health_check_payload():
        return build_raw_health_check_payload(
            {
                "type": DECISION_WORKER_V1,
                "max_input_tokens": 1024,
                "request": {
                    "dialect": "Jev",
                    "model": "health",
                    "input": "health check",
                    "questions": [
                        {
                            "ordinal": 0,
                            "id": "health",
                            "kind": "Predicate",
                            "instructions": "Is this a health check?",
                            "candidates": [
                                {"value": True, "description": None},
                                {"value": False, "description": None},
                            ],
                        }
                    ],
                    "temperature": 1.0,
                    "chat_template_kwargs": {},
                },
            }
        )

    async def initialize(self, shutdown_event):
        async with asyncio.timeout(_STARTUP_TIMEOUT):
            native = _EngineClient(self.engine)
            renderer = OnlineRenderer(
                self.engine.model_config,
                native.renderer,
                request_logger=None,
                chat_template=None,
                chat_template_content_format="auto",
            )
            strategy = select_read_strategy(
                self.engine.model_config, await self.engine.get_supported_tasks()
            )
            self.strategy = strategy(
                ReadContext(
                    native,
                    renderer,
                    None,
                    "auto",
                    {},
                    prepare=_prepare,
                    validate_prompts=lambda prompts: _request_scope.get().validate_prompts(
                        prompts, self.engine.model_config.max_model_len
                    ),
                )
            )
            await self.execute(self.health_check_payload(), Context(), shutdown_event)

    async def handle(self, request, context, shutdown_event):
        if (
            not isinstance(request, Mapping)
            or request.get("type") != DECISION_WORKER_V1
        ):
            raise InvalidArgument(
                "this worker accepts canonical decision requests only"
            )
        if is_probe(request) and self.admission.locked():
            await self.engine.check_health()
            yield {}
            return
        async for output in self.generate(request, context, shutdown_event):
            yield output

    async def generate(self, envelope, context, shutdown_event):
        result = await self.execute(envelope, context, shutdown_event)
        yield {"type": DECISION_WORKER_V1, **result}

    async def execute(self, envelope, context, shutdown_event):
        if (
            not isinstance(envelope, Mapping)
            or envelope.get("type") != DECISION_WORKER_V1
            or not isinstance(envelope.get("request"), Mapping)
        ):
            raise InvalidArgument("invalid canonical decision worker request")
        limit = envelope.get("max_input_tokens")
        if type(limit) is not int or limit < 1:
            raise InvalidArgument("decision input-token limit must be positive")
        if (
            context.is_killed()
            or context.is_stopped()
            or (shutdown_event is not None and shutdown_event.is_set())
        ):
            raise asyncio.CancelledError
        if self._unsettled or self.admission.locked():
            raise WorkerOverloaded("decision worker capacity is exhausted")
        await self.admission.acquire()
        scope = _ReadScope(
            limit,
            context,
            tokens_left=_MAX_TOKENIZATION_TOKENS,
        )
        token = _request_scope.set(scope)
        tasks: list[asyncio.Future[Any]] = []
        failed = True
        try:
            result = await self._execute(envelope, context, shutdown_event, tasks)
            failed = False
            return result
        finally:
            _request_scope.reset(token)
            cleanup = asyncio.create_task(self._settle(scope, tasks))
            self._drains.add(cleanup)

            def complete(task):
                self._drains.discard(task)
                if task.cancelled() or task.exception() is not None:
                    self._unsettled = True
                    if shutdown_event is not None:
                        shutdown_event.set()
                self.admission.release()
                if not task.cancelled() and task.exception() is not None:
                    scope.warn_cleanup(
                        "Decision cleanup failed", exc_info=task.exception()
                    )

            cleanup.add_done_callback(complete)
            interrupted = False
            try:
                await _join(
                    asyncio.create_task(
                        asyncio.wait((cleanup,), timeout=_CLEANUP_TIMEOUT)
                    )
                )
            except asyncio.CancelledError:
                interrupted = True
            if (
                not cleanup.done()
                or cleanup.cancelled()
                or cleanup.exception() is not None
            ):
                self._unsettled = True
                if shutdown_event is not None:
                    shutdown_event.set()
                scope.warn_cleanup("Decision cleanup did not settle")
                if not failed and not interrupted:
                    raise HttpError(503, "decision cleanup did not settle")
            if interrupted and not failed:
                raise asyncio.CancelledError

    async def _settle(self, scope, tasks):
        abort = bool(
            tasks
            and (
                not tasks[0].done()
                or tasks[0].cancelled()
                or tasks[0].exception() is not None
            )
        )
        for task in tasks:
            if not task.done():
                task.cancel()
        operations = [asyncio.gather(*tasks, return_exceptions=True)]
        if abort and scope.request_ids:
            operations.append(self.engine.abort(list(scope.request_ids)))
        results = await asyncio.gather(*operations, return_exceptions=True)
        # A strategy may leave an iterator suspended after raising or returning.
        results.extend(
            await asyncio.gather(
                *(iterator.aclose() for iterator in tuple(scope.iterators)),
                return_exceptions=True,
            )
        )
        for result in [*results, *scope.cleanup_errors]:
            if isinstance(result, BaseException):
                raise result

    async def _execute(self, envelope, context, shutdown_event, tasks):
        strategy = self.strategy
        assert strategy is not None, "decision worker is not initialized"
        request = envelope["request"]
        read_kwargs = envelope.get("read_kwargs", {})
        if not isinstance(read_kwargs, dict):
            raise InvalidArgument("read_kwargs must be a JSON object")
        native_options: dict[str, Any] = {}
        if read_kwargs:
            try:
                strategy.check_read_kwargs(read_kwargs)
            except StructuredDecisionError as cause:
                raise InvalidArgument(str(cause)) from cause
            native_options["read_kwargs"] = read_kwargs
        if request["chat_template_kwargs"] or request["temperature"] != 1.0:
            raise InvalidArgument(
                "native decisions require checkpoint-owned prompting and calibration"
            )
        limit = envelope["max_input_tokens"]
        if type(limit) is not int or limit < 1:
            raise InvalidArgument("decision input-token limit must be positive")
        caps = self.capabilities()
        if not 1 <= len(request["questions"]) <= caps["max_questions"] or any(
            not 1 <= len(q["candidates"]) <= caps["max_candidates"]
            or q["kind"] not in caps["question_types"]
            for q in request["questions"]
        ):
            raise InvalidArgument("request exceeds advertised decision capabilities")

        async def native_read():
            def prepare_questions():
                state, questions = _questions(
                    request, caps["max_candidates"], strategy.make_read_question
                )
                if request["dialect"] == "Jev":
                    state = strategy.render_state(state)
                return state, questions

            try:
                state, questions = await _prepare(prepare_questions)
            except (TypeError, ValueError) as cause:
                raise InvalidArgument(str(cause)) from cause
            self.engine.check_admission(strategy.num_requests(questions))
            reads = await strategy.read(
                questions,
                None,
                state,
                request_id=context.id(),
                chat_template_kwargs=None,
                lora_request=None,
                priority=0,
                cache_salt=uuid.uuid4().hex,
                trace_headers=context.trace_headers(),
                **native_options,
            )
            return questions, reads

        read = asyncio.create_task(native_read())
        tasks.extend([read, asyncio.ensure_future(context.async_killed_or_stopped())])
        if shutdown_event is not None:
            tasks.append(asyncio.create_task(shutdown_event.wait()))
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        if any(task in done for task in tasks[1:]):
            raise asyncio.CancelledError
        try:
            questions, reads = read.result()
        except StructuredDecisionError as cause:
            raise InvalidArgument(str(cause)) from cause
        if len(reads) != len(request["questions"]):
            raise HttpError(502, "native decision answer count differs from request")
        outcomes = []
        for question, native_question, result in zip(
            request["questions"], questions, reads, strict=True
        ):
            probabilities = result.probs
            total = math.fsum(probabilities)
            if (
                len(probabilities) != len(question["candidates"])
                or any(not math.isfinite(p) or not 0 <= p <= 1 for p in probabilities)
                or abs(total - 1) > 1e-6
            ):
                raise HttpError(502, "invalid native decision probability distribution")
            # Native pooling uses float32; the canonical distribution is normalized.
            probabilities = [p / total for p in probabilities]
            if (
                request["dialect"] == "OpenAi"
                and question["kind"] == "Predicate"
                and native_question.type.name == "choice"
            ):
                probabilities = probabilities[::-1]
            outcomes.append(
                {
                    "ordinal": question["ordinal"],
                    "outcome": {
                        "Answer": {
                            "probabilities": probabilities,
                            "label_mass": result.label_mass,
                        }
                    },
                }
            )
        return {
            "outcomes": outcomes,
            "usage": {
                "input_tokens": sum(r.input_tokens for r in reads),
                "output_tokens": sum(r.output_tokens for r in reads),
                "cached_tokens": sum(r.cached_tokens for r in reads),
                "reasoning_tokens": 0,
            },
        }
