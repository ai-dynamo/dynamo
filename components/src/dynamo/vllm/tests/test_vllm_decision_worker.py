# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The same decision lifecycle for native generation and pooling strategies."""

import asyncio
import json
import logging
import threading
from collections import UserDict
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

pytest.importorskip("vllm.entrypoints.openai.decisions.strategies")

from vllm.entrypoints.openai.decisions.strategies import (
    ClefFlashStrategy,
    DecisionLimits,
)
from vllm.outputs import RequestOutput

from dynamo.llm.exceptions import HttpError, InvalidArgument, WorkerOverloaded
from dynamo.vllm import decision_worker as decisions

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.vllm,
    pytest.mark.core,
    pytest.mark.pre_merge,
]


def envelope(dialect="Jev", count=1):
    return {
        "type": decisions.DECISION_WORKER_V1,
        "max_input_tokens": 100,
        "request": {
            "dialect": dialect,
            "model": "test",
            "input": "test evidence",
            "questions": [
                {
                    "ordinal": i,
                    "id": "caller-name",
                    "kind": "Predicate",
                    "instructions": "Is this a test?",
                    "candidates": [
                        {"value": True, "description": None, "label": None},
                        {"value": False, "description": None, "label": None},
                    ],
                }
                for i in range(count)
            ],
            "temperature": 1.0,
            "chat_template_kwargs": {},
        },
    }


def context(name="request", cancelled=None):
    cancelled = cancelled or asyncio.Event()
    return SimpleNamespace(
        id=lambda: name,
        trace_id=None,
        span_id=None,
        is_killed=cancelled.is_set,
        is_stopped=lambda: False,
        trace_headers=lambda: {},
        async_killed_or_stopped=cancelled.wait,
    )


class Tokenizer:
    def __call__(self, texts, **kwargs):
        return UserDict(input_ids=[self.encode(text) for text in texts])

    def encode(self, text, **kwargs):
        return list(range(len(text)))

    def apply_chat_template(self, messages, **kwargs):
        return self.encode(kwargs["decision_content"])


class Engine:
    def __init__(self, max_num_seqs=2):
        self.renderer = SimpleNamespace(get_tokenizer=lambda: Tokenizer())
        self.model_config = SimpleNamespace(max_model_len=1024)
        self.vllm_config = SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs)
        )
        self.calls = []
        self.abort = AsyncMock()
        self.check_health = AsyncMock()
        self.check_admission = Mock()
        self.entered = asyncio.Event()
        self.release = None
        self.error = None
        self.invalid_metadata = False
        self.cleaned = []

    async def _stream(self, task, prompt, params, request_id, **kwargs):
        self.calls.append((task, request_id, prompt, kwargs))
        self.entered.set()
        try:
            if self.release is not None:
                await self.release.wait()
            output = SimpleNamespace(
                finished=True,
                error=self.error,
                prompt_token_ids=(
                    [] if self.invalid_metadata else prompt["prompt_token_ids"]
                ),
                num_cached_tokens=3,
            )
            if task == "generate" and self.error is None:
                output = RequestOutput(
                    request_id,
                    None,
                    output.prompt_token_ids,
                    None,
                    [],
                    finished=True,
                    num_cached_tokens=3,
                )
            yield output
        finally:
            self.cleaned.append(request_id)

    def generate(self, prompt, params, request_id, **kwargs):
        return self._stream("generate", prompt, params, request_id, **kwargs)

    def encode(self, prompt, params, request_id, **kwargs):
        return self._stream("token_classify", prompt, params, request_id, **kwargs)


class Strategy:
    def __init__(self, engine, task):
        self.client = decisions._EngineClient(engine)
        self.task = task
        self.ask = []

    def limits(self):
        return DecisionLimits(max_questions=200, max_options=26)

    def num_requests(self, questions):
        return 1 if self.task == "token_classify" else len(questions)

    def render_state(self, state):
        return state

    def prepare(self, state, questions):
        tokenizer = self.client.renderer.get_tokenizer()
        return [tokenizer.encode(state) for _ in range(self.num_requests(questions))]

    async def read(self, questions, _, state, *, request_id, **kwargs):
        self.ask = questions
        prompts = await decisions._prepare(self.prepare, state, questions)
        decisions._request_scope.get().validate_prompts(
            prompts, self.client.model_config.max_model_len
        )
        cached = 0
        for i, ids in enumerate(prompts):
            method = (
                self.client.encode
                if self.task == "token_classify"
                else self.client.generate
            )
            async for output in method(
                {"prompt_token_ids": ids}, None, f"{request_id}-native-{i}"
            ):
                cached += output.num_cached_tokens
        return [
            SimpleNamespace(
                probs=(
                    [0.25, 0.75]
                    if len(question.options) == 2
                    else [1 / len(question.options)] * len(question.options)
                ),
                label_mass=1.0,
                input_tokens=sum(map(len, prompts)) if i == 0 else 0,
                output_tokens=len(prompts) if i == 0 and self.task == "generate" else 0,
                cached_tokens=cached if i == 0 else 0,
            )
            for i, question in enumerate(questions)
        ]


def worker(task="generate", concurrency=2):
    make_question = getattr(decisions.ReadStrategy, "make_read_question", None)
    if make_question is None:
        pytest.skip("requires the native vLLM decision question-adapter SDK update")
    engine = Engine(concurrency)
    instance = object.__new__(decisions.DecisionWorker)
    instance.engine = engine
    instance.admission = asyncio.Semaphore(concurrency)
    instance.strategy = Strategy(engine, task)
    instance.strategy.make_read_question = make_question.__get__(instance.strategy)
    instance._unsettled = False
    instance._drains = set()
    return instance


@pytest.mark.parametrize("native_limit, expected", [(64, 64), (512, 200)])
@pytest.mark.parametrize(
    "labeled, max_options, expected_candidates",
    [(True, 8, 8), (True, 256, 26), (False, 77, 77), (False, 256, 256)],
)
def test_capabilities_intersect_strategy_and_native_request_limits(
    native_limit, expected, labeled, max_options, expected_candidates
):
    instance = worker()
    instance.strategy.limits = lambda: DecisionLimits(
        max_questions=native_limit, max_options=max_options, labeled=labeled
    )
    assert instance.capabilities()["max_questions"] == expected
    assert instance.capabilities()["max_candidates"] == expected_candidates


@pytest.mark.asyncio
@pytest.mark.parametrize("dialect", ["Jev", "OpenAi"])
@pytest.mark.parametrize("bound", ["questions", "candidates"])
async def test_shared_limits_reject_both_dialects_before_native_work(dialect, bound):
    instance = worker()
    instance.strategy.limits = lambda: DecisionLimits(
        max_questions=512, max_options=256
    )
    request = envelope(dialect, count=201 if bound == "questions" else 1)
    if bound == "candidates":
        request["request"]["questions"][0]["candidates"] *= 14
    with pytest.raises(InvalidArgument, match="capabilities"):
        await instance.execute(request, context(), None)
    assert not instance.engine.calls


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "dialect,count", [("Jev", 77), ("Jev", 256), ("OpenAi", 77), ("OpenAi", 255)]
)
async def test_unlabeled_strategy_accepts_more_candidates_than_letter_labels(
    dialect, count
):
    instance = worker()
    instance.strategy.limits = lambda: DecisionLimits(
        max_questions=200, max_options=count, labeled=False
    )
    request = envelope(dialect)
    question = request["request"]["questions"][0]
    question["kind"] = "Choice"
    question["candidates"] = [
        {"value": f"category-{i}", "description": None, "label": None}
        for i in range(count)
    ]
    response = await instance.execute(request, context(), None)
    assert len(instance.engine.calls) == 1
    native_values = [option.name for option in instance.strategy.ask[0].options]
    if dialect == "OpenAi":
        native_values = [json.loads(value) for value in native_values]
    assert native_values == [candidate["value"] for candidate in question["candidates"]]
    probabilities = response["outcomes"][0]["outcome"]["Answer"]["probabilities"]
    assert probabilities == pytest.approx([1 / count] * count)


@pytest.mark.parametrize(
    "labeled,limit,count,accepted",
    [
        (True, 256, 26, True),
        (True, 256, 27, False),
        (False, 77, 77, True),
        (False, 77, 78, False),
        (False, 256, 255, True),
    ],
)
def test_native_adapter_hook_respects_strategy_label_limits(
    labeled, limit, count, accepted
):
    instance = worker()
    instance.strategy.limits = lambda: DecisionLimits(
        max_questions=200, max_options=limit, labeled=labeled
    )
    question = decisions.DecisionRequest.model_validate(
        {
            "model": "test",
            "input": "test evidence",
            "questions": [
                {
                    "type": "choice",
                    "instructions": "Choose a category",
                    "choices": [{"value": f"category-{i}"} for i in range(count)],
                }
            ],
        }
    ).questions[0]
    if accepted:
        native = instance.strategy.make_read_question(0, question, limit)
        assert len(native.options) == count
    else:
        with pytest.raises(decisions.StructuredDecisionError, match="at most"):
            instance.strategy.make_read_question(0, question, limit)


@pytest.mark.asyncio
@pytest.mark.parametrize("dialect", ["Jev", "OpenAi"])
async def test_unlabeled_strategy_rejects_above_its_own_candidate_limit(dialect):
    instance = worker()
    instance.strategy.limits = lambda: DecisionLimits(
        max_questions=200, max_options=77, labeled=False
    )
    request = envelope(dialect)
    request["request"]["questions"][0].update(
        kind="Choice",
        candidates=[
            {"value": f"category-{i}", "description": None, "label": None}
            for i in range(78)
        ],
    )
    with pytest.raises(InvalidArgument, match="capabilities"):
        await instance.execute(request, context(), None)
    assert not instance.engine.calls


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "task,outputs,inputs,cached", [("generate", 2, 26, 6), ("token_classify", 0, 13, 3)]
)
@pytest.mark.parametrize(
    "dialect,native_predicate_type",
    [("Jev", "noul"), ("OpenAi", "choice"), ("OpenAi", "noul")],
)
async def test_shared_worker_preserves_native_results_and_actual_usage(
    task, outputs, inputs, cached, dialect, native_predicate_type
):
    instance = worker(task)

    def adapt_predicate(index, question, max_options):
        names = (
            ("false", "true")
            if native_predicate_type == "choice"
            else ("true", "false")
        )
        return decisions.Question(
            id=str(index),
            type=decisions.get_question_type(native_predicate_type),
            instructions=question.instructions,
            options=tuple(decisions.Option(name) for name in names),
            labels=(),
        )

    # Native SDKs represent predicates either as false/true choices or true/false nouls.
    instance.strategy.make_read_question = adapt_predicate
    response = await instance.execute(envelope(dialect, count=2), context(), None)
    assert response["usage"] == {
        "input_tokens": inputs,
        "output_tokens": outputs,
        "cached_tokens": cached,
        "reasoning_tokens": 0,
    }
    assert [q.id for q in instance.strategy.ask] == ["question-0", "question-1"]
    probabilities = [0.75, 0.25] if native_predicate_type == "choice" else [0.25, 0.75]
    assert (
        response["outcomes"][0]["outcome"]["Answer"]["probabilities"] == probabilities
    )
    assert instance.admission._value == 2
    assert not instance._drains
    instance.engine.abort.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("task", ["generate", "token_classify"])
async def test_cancelled_request_aborts_only_its_actual_native_ids(task):
    instance = worker(task)
    instance.engine.release = asyncio.Event()
    cancelled = asyncio.Event()
    first = asyncio.create_task(
        instance.execute(envelope(), context("cancelled", cancelled), None)
    )
    await asyncio.wait_for(instance.engine.entered.wait(), 1)
    instance.engine.entered.clear()
    survivor = asyncio.create_task(
        instance.execute(envelope(), context("survivor"), None)
    )
    await asyncio.wait_for(instance.engine.entered.wait(), 1)
    assert len(instance.engine.calls) == 2
    cancelled.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(first, 1)
    instance.engine.abort.assert_awaited_once_with(["cancelled-native-0"])
    assert not survivor.done()
    instance.engine.release.set()
    await asyncio.wait_for(survivor, 1)
    assert instance.admission._value == 2
    assert not instance._unsettled
    await instance.execute(envelope(), context("later"), None)


@pytest.mark.asyncio
async def test_scopes_keep_concurrent_token_budgets_isolated():
    instance = worker()
    limited, normal = envelope(), envelope()
    limited["max_input_tokens"] = 5
    results = await asyncio.gather(
        instance.execute(limited, context("limited"), None),
        instance.execute(normal, context("normal"), None),
        return_exceptions=True,
    )
    assert isinstance(results[0], InvalidArgument)
    assert results[1]["usage"]["input_tokens"] == 13
    assert [row[1] for row in instance.engine.calls] == ["normal-native-0"]


@pytest.mark.asyncio
@pytest.mark.parametrize("task", ["generate", "token_classify"])
async def test_overload_and_terminal_metadata_are_not_normal_answers(task):
    instance = worker(task)
    overloaded = WorkerOverloaded("native queue full")
    instance.engine.error = SimpleNamespace(to_exception=lambda: overloaded)
    with pytest.raises(WorkerOverloaded, match="native queue full"):
        await instance.execute(envelope(), context(), None)
    instance.engine.error = None
    instance.engine.invalid_metadata = True
    with pytest.raises(HttpError, match="terminal metadata"):
        await instance.execute(envelope(), context(), None)


@pytest.mark.asyncio
async def test_question_limits_come_from_strategy_and_reject_before_inference():
    instance = worker()
    instance.strategy.limits = lambda: DecisionLimits(max_questions=2, max_options=26)
    assert instance.capabilities()["max_questions"] == 2
    with pytest.raises(InvalidArgument, match="capabilities"):
        await instance.execute(envelope(count=3), context(), None)
    assert not instance.engine.calls


@pytest.mark.asyncio
@pytest.mark.parametrize("task", ["generate", "token_classify"])
async def test_worker_transport_returns_typed_decision_results(task):
    instance = worker(task)
    frames = [row async for row in instance.handle(envelope(), context(), None)]
    assert len(frames) == 1
    assert set(frames[0]) == {"type", "outcomes", "usage"}
    assert frames[0]["type"] == decisions.DECISION_WORKER_V1
    assert frames[0]["outcomes"][0]["ordinal"] == 0
    assert frames[0]["usage"]["input_tokens"] > 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {"token_ids": [], "extra_args": {decisions.DECISION_WORKER_V1: envelope()}},
        {key: value for key, value in envelope().items() if key != "type"},
        {**envelope(), "type": "worker_canonical_decision_v2"},
    ],
    ids=["generation-envelope", "missing-contract", "unknown-contract"],
)
async def test_worker_transport_rejects_noncanonical_requests_before_native_work(
    payload,
):
    instance = worker()
    with pytest.raises(InvalidArgument, match="canonical decision"):
        _ = [row async for row in instance.handle(payload, context(), None)]
    assert not instance.engine.calls
    assert instance.admission._value == 2


@pytest.mark.asyncio
async def test_idle_health_probe_runs_the_typed_decision_path():
    instance = worker()
    payload = instance.health_check_payload()
    frames = [row async for row in instance.handle(payload, context(), None)]
    assert payload["type"] == decisions.DECISION_WORKER_V1
    assert frames[0]["type"] == decisions.DECISION_WORKER_V1
    assert len(frames[0]["outcomes"]) == 1
    assert instance.engine.calls


@pytest.mark.asyncio
async def test_busy_health_probe_does_not_queue_inference():
    instance = worker(concurrency=1)
    await instance.admission.acquire()
    payload = instance.health_check_payload()
    assert [row async for row in instance.handle(payload, None, None)] == [{}]
    instance.engine.check_health.assert_awaited_once()
    assert not instance.engine.calls


@pytest.mark.asyncio
async def test_preparation_keeps_thread_owned_during_repeated_cancellation():
    entered, release = threading.Event(), threading.Event()

    def render():
        entered.set()
        release.wait()

    task = asyncio.create_task(decisions._prepare(render))
    try:
        assert await asyncio.wait_for(asyncio.to_thread(entered.wait, 1), 2)
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 1)
    finally:
        release.set()
        task.cancel()
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 1)


@pytest.mark.asyncio
async def test_cleanup_timeout_quarantines_worker_and_retains_admission(monkeypatch):
    instance = worker(concurrency=1)
    instance.engine.release = asyncio.Event()
    abort_release = asyncio.Event()
    shutdown = asyncio.Event()
    instance.engine.abort = AsyncMock(side_effect=lambda _: abort_release.wait())

    async def abort(_):
        await abort_release.wait()

    instance.engine.abort.side_effect = abort
    monkeypatch.setattr(decisions, "_CLEANUP_TIMEOUT", 0.01)
    cancelled = asyncio.Event()
    task = asyncio.create_task(
        instance.execute(envelope(), context(cancelled=cancelled), shutdown)
    )
    await asyncio.wait_for(instance.engine.entered.wait(), 1)
    cancelled.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 1)
    assert shutdown.is_set() and instance._unsettled
    assert instance.admission.locked()
    abort_release.set()
    await asyncio.wait_for(asyncio.gather(*instance._drains), 1)
    await asyncio.sleep(0)
    assert not instance.admission.locked()
    with pytest.raises(WorkerOverloaded):
        await instance.execute(envelope(), context(), None)


def test_chat_template_and_encode_share_the_tokenization_budget():
    wrapped = decisions._Tokenizer(Tokenizer())
    scope = decisions._ReadScope(20, context(), tokens_left=5)
    token = decisions._request_scope.set(scope)
    try:
        wrapped.encode("ab")
        with pytest.raises(InvalidArgument, match="work budget"):
            wrapped.apply_chat_template([], decision_content="cdef")
    finally:
        decisions._request_scope.reset(token)


@pytest.mark.parametrize("budget", ["bytes", "tokens"])
def test_callable_tokenizer_preserves_batch_output_and_enforces_budget(budget):
    wrapped = decisions._Tokenizer(Tokenizer())
    assert wrapped(["ab", "c"])["input_ids"] == [[0, 1], [0]]
    scope = decisions._ReadScope(
        20, context(), bytes_left=20 if budget == "bytes" else 100, tokens_left=3
    )
    token = decisions._request_scope.set(scope)
    try:
        wrapped(["ab", "c"])
        with pytest.raises(InvalidArgument, match="budget"):
            wrapped(["def"])
    finally:
        decisions._request_scope.reset(token)


def test_unpatched_sdk_fails_explicitly(monkeypatch):
    monkeypatch.setattr(
        decisions, "ReadContext", SimpleNamespace(__dataclass_fields__={})
    )
    with pytest.raises(RuntimeError, match="SDK update"):
        decisions.DecisionWorker(Engine())


@pytest.mark.asyncio
async def test_aggregate_input_limit_is_checked_before_any_engine_submission():
    instance = worker()
    request = envelope(count=2)
    request["max_input_tokens"] = 20
    with pytest.raises(InvalidArgument, match="input-token limit"):
        await instance.execute(request, context(), None)
    assert not instance.engine.calls


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [0, -1, True, None])
async def test_invalid_input_limits_do_not_take_admission(value):
    instance = worker()
    request = envelope()
    request["max_input_tokens"] = value
    with pytest.raises(InvalidArgument, match="positive"):
        await instance.execute(request, context(), None)
    assert instance.admission._value == 2
    assert not instance.engine.calls


@pytest.mark.asyncio
async def test_already_cancelled_context_starts_no_native_work():
    instance = worker()
    cancelled = asyncio.Event()
    cancelled.set()
    with pytest.raises(asyncio.CancelledError):
        await instance.execute(envelope(), context(cancelled=cancelled), None)
    assert instance.admission._value == 2
    assert not instance.engine.calls


@pytest.mark.asyncio
async def test_cancelled_preparation_retains_admission_until_thread_settles():
    instance = worker(concurrency=1)
    entered, release = threading.Event(), threading.Event()
    cancelled = asyncio.Event()

    def prepare(state, questions):
        entered.set()
        release.wait()
        return [[0, 1, 2]]

    instance.strategy.prepare = prepare
    task = asyncio.create_task(
        instance.execute(envelope(), context(cancelled=cancelled), None)
    )
    try:
        assert await asyncio.wait_for(asyncio.to_thread(entered.wait, 1), 2)
        cancelled.set()
        for _ in range(20):
            await asyncio.sleep(0)
        assert instance.admission.locked()
        assert not task.done()
        with pytest.raises(WorkerOverloaded):
            await instance.execute(envelope(), context("other"), None)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 1)
        assert not instance.admission.locked()
        assert not instance.engine.calls
        instance.engine.abort.assert_not_awaited()
    finally:
        release.set()
        task.cancel()
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 1)


@pytest.mark.skipif(
    not hasattr(ClefFlashStrategy, "make_read_question"),
    reason="requires the native vLLM decision question-adapter SDK update",
)
@pytest.mark.parametrize("kind", ["Predicate", "Choice", "Score"])
def test_native_joint_adapter_preserves_question_types(kind):
    native = object.__new__(ClefFlashStrategy)
    request = envelope("OpenAi")["request"]
    request["questions"][0]["kind"] = kind
    if kind != "Predicate":
        for i, candidate in enumerate(request["questions"][0]["candidates"]):
            candidate.update(
                value=str(i), label=f"Level {i}", description=f"Meaning {i}"
            )
    _, questions = decisions._questions(request, 26, native.make_read_question)
    assert (
        questions[0].type.name
        == {"Predicate": "noul", "Choice": "choice", "Score": "score"}[kind]
    )
    if kind == "Score":
        assert [o.name for o in questions[0].options] == [
            "Level 0 - Meaning 0",
            "Level 1 - Meaning 1",
        ]
    request["questions"][0]["id"] = "renamed"
    _, renamed = decisions._questions(request, 26, native.make_read_question)
    assert questions == renamed


@pytest.mark.asyncio
@pytest.mark.parametrize("primary_error", [False, True])
async def test_cancellation_during_successful_iterator_close_is_not_cleanup_failure(
    primary_error,
):
    closing = asyncio.Event()
    release = asyncio.Event()
    primary = WorkerOverloaded("native queue full")

    class Iterator:
        def __init__(self):
            self.finished = False

        def __aiter__(self):
            return self

        async def __anext__(self):
            if primary_error:
                raise primary
            if self.finished:
                raise StopAsyncIteration
            self.finished = True
            return SimpleNamespace(
                finished=True,
                prompt_token_ids=[1],
                num_cached_tokens=0,
            )

        async def aclose(self):
            closing.set()
            await release.wait()

    engine = Engine()
    engine.generate = lambda *args, **kwargs: Iterator()
    client = decisions._EngineClient(engine)
    scope = decisions._ReadScope(100, context())
    token = decisions._request_scope.set(scope)

    async def consume():
        async for _ in client.generate({"prompt_token_ids": [1]}, None, "test"):
            pass

    task = asyncio.create_task(consume())
    try:
        await asyncio.wait_for(closing.wait(), timeout=1)
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()
        release.set()
        with pytest.raises(
            WorkerOverloaded if primary_error else asyncio.CancelledError
        ):
            await task
        assert not scope.cleanup_errors
        assert not scope.iterators
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
        decisions._request_scope.reset(token)


@pytest.mark.asyncio
@pytest.mark.parametrize("traced", [False, True])
async def test_iterator_cleanup_failure_preserves_primary_error_and_quarantines_worker(
    caplog, traced
):
    instance = worker()
    primary = WorkerOverloaded("native queue full")

    class FailedIterator:
        def __aiter__(self):
            return self

        async def __anext__(self):
            return SimpleNamespace(error=SimpleNamespace(to_exception=lambda: primary))

        async def aclose(self):
            raise RuntimeError("iterator close failed")

    instance.engine.generate = lambda *args, **kwargs: FailedIterator()
    shutdown = asyncio.Event()
    request_context = context("cleanup-request")
    if traced:
        request_context.trace_id = "a" * 32
        request_context.span_id = "b" * 16
    with caplog.at_level(logging.WARNING, logger=decisions.__name__):
        with pytest.raises(WorkerOverloaded, match="native queue full"):
            await instance.execute(envelope(), request_context, shutdown)
    assert shutdown.is_set() and instance._unsettled
    warnings = [r.getMessage() for r in caplog.records if r.name == decisions.__name__]
    assert {message.split(" x_request_id=")[0] for message in warnings} == {
        "Native decision iterator cleanup failed",
        "Decision cleanup failed",
        "Decision cleanup did not settle",
    }
    for message in warnings:
        assert "x_request_id=cleanup-request" in message
        assert f"trace_id={request_context.trace_id}" in message
        assert f"span_id={request_context.span_id}" in message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "probabilities,valid",
    [
        ([0.25, 0.74999998], True),
        ([0.2, 0.3], False),
        ([float("nan"), 1.0], False),
        ([1.1, -0.1], False),
    ],
)
async def test_native_rounding_is_normalized_but_malformed_distributions_fail(
    probabilities, valid
):
    instance = worker()
    original = instance.strategy.read

    async def read(*args, **kwargs):
        results = await original(*args, **kwargs)
        results[0].probs = probabilities
        return results

    instance.strategy.read = read
    if valid:
        result = await instance.execute(envelope(), context(), None)
        assert sum(
            result["outcomes"][0]["outcome"]["Answer"]["probabilities"]
        ) == pytest.approx(1.0, abs=1e-12)
    else:
        with pytest.raises(HttpError, match="probability distribution"):
            await instance.execute(envelope(), context(), None)


@pytest.mark.asyncio
@pytest.mark.parametrize("task", ["generate", "token_classify"])
async def test_any_output_after_a_terminal_result_is_rejected(task):
    instance = worker(task)

    async def invalid_stream(task, prompt, params, request_id, **kwargs):
        for finished in (True, False):
            yield SimpleNamespace(
                finished=finished,
                error=None,
                prompt_token_ids=prompt["prompt_token_ids"],
                num_cached_tokens=3,
            )

    instance.engine._stream = invalid_stream
    with pytest.raises(HttpError, match="after its terminal result"):
        await instance.execute(envelope(), context(), None)


@pytest.mark.parametrize("kind", ["Predicate", "Choice", "Score"])
def test_openai_questions_accept_omitted_names_and_descriptions(kind):
    request = envelope("OpenAi")["request"]
    request["questions"][0]["kind"] = kind
    if kind != "Predicate":
        for i, candidate in enumerate(request["questions"][0]["candidates"]):
            candidate.update(value=str(i), label=f"Level {i}")
    state, questions = decisions._questions(request, 26)
    assert state == request["input"]
    assert len(questions) == 1
    assert questions[0].id == "question-0"


@pytest.mark.parametrize("description", [None, "", "Positive meaning"])
def test_systemone_predicate_preserves_candidate_order_and_descriptions(description):
    request = envelope()["request"]
    request["questions"][0]["candidates"][0]["description"] = description
    _, questions = decisions._questions(request, 26)
    assert [(option.name, option.description) for option in questions[0].options] == [
        ("true", description),
        ("false", None),
    ]
    if "raw" in decisions.Question.__dataclass_fields__:
        assert questions[0].raw == (
            request["questions"][0]["instructions"],
            {} if description is None else {"true": description},
        )


def test_openai_typed_choices_reach_native_adapter_without_coercion():
    request = envelope("OpenAi")["request"]
    request["questions"][0]["kind"] = "Choice"
    request["questions"][0]["candidates"][1]["value"] = "true"
    adapt = Mock(wraps=decisions.make_read_question)
    decisions._questions(request, 26, adapt)
    native = adapt.call_args.args[1]
    assert [choice.value for choice in native.choices] == [True, "true"]
    assert type(native.choices[0].value) is bool
    assert type(native.choices[1].value) is str


@pytest.mark.parametrize("description", [None, ""])
def test_openai_choice_descriptions_preserve_missing_versus_empty(description):
    request = envelope("OpenAi")["request"]
    request["questions"][0]["kind"] = "Choice"
    for i, candidate in enumerate(request["questions"][0]["candidates"]):
        candidate.update(value=str(i), description=description)
    adapt = Mock(wraps=decisions.make_read_question)
    decisions._questions(request, 26, adapt)
    for choice in adapt.call_args.args[1].choices:
        assert ("description" in choice.model_fields_set) is (description is not None)
        if description is not None:
            assert choice.description == description


def test_systemone_single_level_score_is_preserved_by_conversion():
    request = envelope()["request"]
    request["questions"][0].update(
        kind="Score", candidates=[{"value": "0", "description": "Only", "label": None}]
    )
    _, questions = decisions._questions(request, 26)
    assert questions[0].type.name == "score"
    assert [(option.name, option.description) for option in questions[0].options] == [
        ("Only", None)
    ]
    if "raw" in decisions.Question.__dataclass_fields__:
        assert questions[0].raw == (
            request["questions"][0]["instructions"],
            ["Only"],
        )


@pytest.mark.asyncio
async def test_native_read_options_are_validated_and_request_local():
    instance = worker()
    observed = []
    native_read = instance.strategy.read

    def check_options(options):
        if options != {"framework_option": "enabled"}:
            raise decisions.StructuredDecisionError("unsupported native read option")

    async def read(*args, **kwargs):
        observed.append(kwargs.pop("read_kwargs", None))
        return await native_read(*args, **kwargs)

    instance.strategy.check_read_kwargs = check_options
    instance.strategy.read = read
    request = envelope()
    request["read_kwargs"] = {"framework_option": "enabled"}
    await instance.execute(request, context(), None)
    await instance.execute(envelope(), context(), None)
    empty = envelope()
    empty["read_kwargs"] = {}
    await instance.execute(empty, context(), None)
    assert observed == [{"framework_option": "enabled"}, None, None]
    request["read_kwargs"] = {"unknown": True}
    with pytest.raises(InvalidArgument, match="unsupported native read option"):
        await instance.execute(request, context(), None)
    assert len(observed) == 3
    assert instance.admission._value == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("options", [None, [], True, "packed"])
async def test_invalid_native_read_options_do_not_submit_engine_work(options):
    instance = worker()
    request = envelope()
    request["read_kwargs"] = options
    with pytest.raises(InvalidArgument, match="JSON object"):
        await instance.execute(request, context(), None)
    assert not instance.engine.calls


@pytest.mark.asyncio
@pytest.mark.parametrize("blocked", ["discovery", "canary"])
async def test_initialization_deadline_covers_discovery_and_canary(
    monkeypatch, blocked
):
    instance = worker()
    budget = asyncio.timeout(0)

    async def stalled(*args):
        await asyncio.Event().wait()

    instance.engine.get_supported_tasks = AsyncMock(
        side_effect=stalled if blocked == "discovery" else None,
        return_value=("generate",),
    )
    instance.execute = AsyncMock(side_effect=stalled)
    monkeypatch.setattr(decisions, "OnlineRenderer", Mock())
    monkeypatch.setattr(decisions, "ReadContext", Mock())
    monkeypatch.setattr(
        decisions,
        "select_read_strategy",
        Mock(return_value=Mock(return_value=instance.strategy)),
    )
    monkeypatch.setattr(decisions.asyncio, "timeout", lambda _seconds: budget)
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(instance.initialize(asyncio.Event()), 1)
    assert budget.expired()
    instance.engine.get_supported_tasks.assert_awaited_once()
    assert instance.execute.await_count == (blocked == "canary")


@pytest.mark.asyncio
async def test_abort_failure_closes_decision_admission_and_requests_shutdown():
    instance = worker(concurrency=1)
    instance.engine.release = asyncio.Event()
    instance.engine.abort.side_effect = RuntimeError("abort failed")
    cancelled = asyncio.Event()
    shutdown = asyncio.Event()
    task = asyncio.create_task(
        instance.execute(envelope(), context(cancelled=cancelled), shutdown)
    )
    try:
        await asyncio.wait_for(instance.engine.entered.wait(), 1)
        cancelled.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 1)
        assert shutdown.is_set() and instance._unsettled
        instance.engine.abort.assert_awaited_once()
        with pytest.raises(WorkerOverloaded):
            await instance.execute(envelope(), context("later"), None)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
