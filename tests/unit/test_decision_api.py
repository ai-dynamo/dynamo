# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import builtins
import importlib.util
import json
import math
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests

from tests.utils import decision_api as client

pytestmark = [pytest.mark.unit, pytest.mark.gpu_0, pytest.mark.pre_merge]


def test_canonical_worker_fixture_matches_python_metadata():
    from dynamo.common.decision import DECISION_WORKER_V1

    fixture_path = (
        Path(__file__).resolve().parents[2]
        / "lib/frontend/protocols/tests/data/canonical-decision-v1.json"
    )
    fixture = json.loads(fixture_path.read_text())
    assert (
        fixture["request"]["type"] == fixture["response"]["type"] == DECISION_WORKER_V1
    )
    candidates = fixture["request"]["request"]["questions"][0]["candidates"]
    assert candidates[0]["value"] is True
    assert candidates[1]["value"] == "true"
    assert fixture["response"]["usage"]["output_tokens"] == 7


def _response(status, dialect="oai", code="rate_limit_exceeded", retry_after="1"):
    response = requests.Response()
    response.status_code = status
    if retry_after is not None:
        response.headers["Retry-After"] = retry_after
    if dialect == "oai":
        body = {"error": {"code": code, "type": code}}
    else:
        body = {"detail": "capacity", "code": code}
    response._content = json.dumps(body).encode()
    return response


@pytest.mark.parametrize("question", ["route", "severity"])
def test_systemone_contract_rejects_wrong_choice_and_score_type_tags(question):
    body = {
        "model": "model",
        "answers": {
            "route": {
                "type": "choice",
                "choice": "billing",
                "confidence": 0.5,
                "probabilities": {"billing": 0.6, "technical": 0.4},
            },
            "urgent": {"type": "noul", "noul": 0.6},
            "severity": {
                "type": "score",
                "score": 0.8,
                "confidence": 0.5,
                "probabilities": {"0": 0.4, "1": 0.4, "2": 0.2},
                "legend": {"0": "Low", "1": "Moderate", "2": "High"},
            },
        },
        "usage": {"input_tokens": 21, "output_tokens": 0},
    }
    client.assert_decision_body(body, "model", "systemone")
    invalid = {
        **body,
        "answers": {
            **body["answers"],
            question: {**body["answers"][question], "type": "noul"},
        },
    }
    with pytest.raises(AssertionError):
        client.assert_decision_body(invalid, "model", "systemone")


@pytest.mark.parametrize("finish_reason", ["stop", "length"])
def test_chat_decode_accepts_generated_tokens_and_normal_completion(finish_reason):
    client.assert_chat_decode(
        {
            "choices": [{"finish_reason": finish_reason}],
            "usage": {"completion_tokens": 1},
        }
    )


@pytest.mark.parametrize("tokens,finish_reason", [(0, "stop"), (1, None), (1, "error")])
def test_chat_decode_rejects_zero_decode_or_abnormal_completion(tokens, finish_reason):
    with pytest.raises(AssertionError):
        client.assert_chat_decode(
            {
                "choices": [{"finish_reason": finish_reason}],
                "usage": {"completion_tokens": tokens},
            }
        )


def test_native_parity_rejects_invalid_systemone_contract(monkeypatch):
    probabilities = {
        "route": [0.6, 0.4],
        "urgent": [0.6, 0.4],
        "severity": [0.4, 0.4, 0.2],
    }
    jev = {
        **_mocker_body(probabilities, "systemone"),
        "model": "wrong-model",
        "usage": {"input_tokens": 21, "output_tokens": 0},
    }
    oai = {
        "model": "model",
        "answers": [
            {
                "type": "choice",
                "name": "route",
                "choice": "billing",
                "confidence": 0.5,
                "probabilities": [
                    {"value": value, "probability": p}
                    for value, p in zip(
                        ("billing", "technical"), probabilities["route"]
                    )
                ],
            },
            {"type": "predicate", "name": "urgent", "probability": 0.6},
            {
                "type": "score",
                "name": "severity",
                "score": 0.8,
                "confidence": 0.5,
                "probabilities": [
                    {"value": i, "label": label, "probability": p}
                    for i, (label, p) in enumerate(
                        zip(("Low", "Moderate", "High"), probabilities["severity"])
                    )
                ],
            },
        ],
        "usage": {
            "input_tokens": 21,
            "output_tokens": 0,
            "total_tokens": 21,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
        },
    }
    jev = {
        **jev,
        "answers": {
            **jev["answers"],
            "severity": {**jev["answers"]["severity"], "score": 0.8},
        },
    }
    chat = {"choices": [{"finish_reason": "stop"}], "usage": {"completion_tokens": 1}}

    def post(url, **kwargs):
        body = (
            jev
            if url.endswith("systemone")
            else oai
            if url.endswith("decisions")
            else chat
        )
        return SimpleNamespace(
            status_code=200,
            text="",
            headers={"x-dynamo-systemone-version": "1"},
            json=lambda: body,
        )

    monkeypatch.setattr(client.requests, "post", post)
    references = iter(
        (probabilities[question], 0.1, 7)
        for question in ("route", "urgent", "severity")
    )
    monkeypatch.setattr(client, "_native_probabilities", lambda *args: next(references))
    with pytest.raises(AssertionError):
        client.assert_native_sglang_parity(
            "http://dynamo", "http://native", "model", None
        )


@pytest.mark.parametrize("dialect", ["oai", "systemone"])
@pytest.mark.parametrize("wrong_question", ["route", "urgent", "severity"])
def test_mocker_probability_oracle_rejects_uniform_scores(dialect, wrong_question):
    label_ids = {"route": [32, 33], "urgent": [0, 9], "severity": [0, 5, 9]}
    expected = {
        "route": [math.exp(-0.3), math.exp(-0.4)],
        "urgent": [math.exp(-0.1), math.exp(-1)],
        "severity": [math.exp(-0.1), math.exp(-0.6), math.exp(-1)],
    }
    probabilities = {
        key: [weight / sum(weights) for weight in weights]
        for key, weights in expected.items()
    }
    uniform = {
        **probabilities,
        wrong_question: [1 / len(probabilities[wrong_question])]
        * len(probabilities[wrong_question]),
    }
    client.assert_mocker_probabilities(
        _mocker_body(probabilities, dialect), dialect, label_ids
    )
    with pytest.raises(AssertionError):
        client.assert_mocker_probabilities(
            _mocker_body(uniform, dialect), dialect, label_ids
        )


def _mocker_body(probabilities, dialect):
    if dialect == "oai":
        return {
            "answers": [
                {"probability": probabilities[question][0]}
                if question == "urgent"
                else {
                    "probabilities": [
                        {"probability": p} for p in probabilities[question]
                    ]
                }
                for question in ("route", "urgent", "severity")
            ]
        }
    return {
        "answers": {
            "route": {"probabilities": dict(enumerate(probabilities["route"]))},
            "urgent": {"noul": probabilities["urgent"][0]},
            "severity": {"probabilities": dict(enumerate(probabilities["severity"]))},
        }
    }


def test_external_sdk_collection_does_not_import_native_backend(monkeypatch):
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        assert name not in ("transformers", "tests.serve.test_systemone_sglang"), name
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    path = Path(__file__).parents[1] / "serve" / "test_decisions_external.py"
    spec = importlib.util.spec_from_file_location("decision_external_import_test", path)
    spec.loader.exec_module(importlib.util.module_from_spec(spec))


def test_native_probability_reference_preserves_zero_decode_controls(monkeypatch):
    tokenizer = SimpleNamespace(
        apply_chat_template=lambda *args, **kwargs: "prompt",
        encode=lambda text, *, add_special_tokens: {
            "prompt": [1, 2],
            "promptA": [1, 2, 32],
            "promptB": [1, 2, 33],
        }[text],
    )
    frame = {
        "output_ids": [],
        "meta_info": {
            "completion_tokens": 0,
            "output_token_ids_logprobs": [[[-1, 32, None], [-2, 33, None]]],
        },
    }
    response = SimpleNamespace(
        status_code=200,
        text="",
        iter_lines=lambda: iter(
            [b"data: " + json.dumps(frame).encode(), b"data: [DONE]"]
        ),
    )

    def post(url, *, json, stream, timeout):
        assert url == "http://native/generate" and stream and timeout == 60
        assert json["input_ids"] == [1, 2]
        assert json["token_ids_logprob"] == [32, 33]
        assert json["return_logprob"] and not json["return_text_in_logprobs"]
        assert json["sampling_params"] == {
            "max_new_tokens": 0,
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": -1,
            "min_p": 0.0,
            "frequency_penalty": 0.0,
            "presence_penalty": 0.0,
            "repetition_penalty": 1.0,
            "n": 1,
        }
        return nullcontext(response)

    monkeypatch.setattr(client.requests, "post", post)
    probabilities, mass, input_tokens = client._native_probabilities(
        "http://native", tokenizer, "question", ["A", "B"], "model"
    )
    assert probabilities == pytest.approx(
        [1 / (1 + math.exp(-1)), 1 / (1 + math.exp(1))]
    )
    assert mass == pytest.approx(math.exp(-1) + math.exp(-2))
    assert input_tokens == 2


@pytest.mark.parametrize("status", [429, 503, 529])
@pytest.mark.parametrize("dialect", ["oai", "systemone"])
def test_systemone_client_retries_only_bounded_capacity_errors(
    monkeypatch, status, dialect
):
    sleeps = []
    calls = []
    monkeypatch.setattr(client.time, "sleep", sleeps.append)

    def post(*args, **kwargs):
        calls.append((args, kwargs))
        return next(responses)

    monkeypatch.setattr(client.requests, "post", post)
    overloaded = _response(status, dialect)
    responses = iter([overloaded, overloaded, _response(200, dialect)])
    assert client.post_with_capacity_retry("unused", {}).status_code == 200
    assert sleeps == [1, 1]
    assert len(calls) == 3
    calls.clear()
    responses = iter([overloaded, overloaded, overloaded])
    assert client.post_with_capacity_retry("unused", {}).status_code == status
    assert sleeps == [1, 1, 1, 1]
    assert len(calls) == 3


@pytest.mark.parametrize("retry_after", [None, "0", "2", "invalid"])
@pytest.mark.parametrize("status", [429, 503, 529])
def test_capacity_retry_rejects_invalid_retry_metadata(
    monkeypatch, status, retry_after
):
    response = _response(status, retry_after=retry_after)
    monkeypatch.setattr(client.requests, "post", lambda *args, **kwargs: response)
    monkeypatch.setattr(client.time, "sleep", lambda _: pytest.fail("must not sleep"))
    with pytest.raises(AssertionError, match="rate_limit_exceeded"):
        client.post_with_capacity_retry("unused", {})


@pytest.mark.parametrize("dialect", ["oai", "systemone"])
@pytest.mark.parametrize("status", [400, 429, 503, 529])
def test_non_capacity_errors_are_not_retried_even_with_retry_after(
    monkeypatch, dialect, status
):
    response = _response(status, dialect, code="server_error")
    calls = []

    def post(*args, **kwargs):
        calls.append((args, kwargs))
        return response

    monkeypatch.setattr(client.requests, "post", post)
    monkeypatch.setattr(client.time, "sleep", lambda _: pytest.fail("must not sleep"))
    assert client.post_with_capacity_retry("unused", {}) is response
    assert len(calls) == 1


@pytest.mark.parametrize(
    "body", [b"not-json", b"[]", b'{"error":null}', b'{"error":"capacity"}']
)
def test_malformed_error_is_not_retried(monkeypatch, body):
    response = _response(503)
    response._content = body
    monkeypatch.setattr(client.requests, "post", lambda *args, **kwargs: response)
    monkeypatch.setattr(client.time, "sleep", lambda _: pytest.fail("must not sleep"))
    assert client.post_with_capacity_retry("unused", {}) is response


@pytest.mark.parametrize(
    ("profile", "expected_tokens", "uses_template_overrides"),
    [("sglang", 0, True), ("vllm_causal", 3, True), ("canonical", None, False)],
)
def test_decision_fixture_profiles(profile, expected_tokens, uses_template_overrides):
    payload = client.decision_payload("model", "systemone", execution_profile=profile)
    assert (
        client.expected_decision_output_tokens(profile, len(payload["questions"]))
        == expected_tokens
    )
    assert ("chat_template_kwargs" in payload) == uses_template_overrides


def test_canonical_decision_usage_checks_request_totals():
    usage = {
        "input_tokens": 10,
        "output_tokens": 7,
        "total_tokens": 17,
        "input_tokens_details": {"cached_tokens": 2, "cache_write_tokens": 0},
        "output_tokens_details": {"reasoning_tokens": 3},
    }
    client.assert_decision_usage(usage, "oai", expected_output_tokens=None)
    client.assert_decision_usage(
        {"input_tokens": 10, "output_tokens": 7},
        "systemone",
        expected_output_tokens=None,
    )
    for invalid in (
        {**usage, "total_tokens": 16},
        {**usage, "output_tokens_details": {"reasoning_tokens": 8}},
        {
            **usage,
            "input_tokens_details": {"cached_tokens": 11, "cache_write_tokens": 0},
        },
    ):
        with pytest.raises(AssertionError):
            client.assert_decision_usage(invalid, "oai", expected_output_tokens=None)
    with pytest.raises(AssertionError):
        client.assert_decision_usage(
            {"input_tokens": 10, "output_tokens": -1},
            "systemone",
            expected_output_tokens=None,
        )


@pytest.mark.parametrize("candidate_logprob", [-3.0, None, -9999.0])
def test_vllm_native_reads_explicit_candidate_ids(monkeypatch, candidate_logprob):
    monkeypatch.setattr(client, "_native_prompt_ids", lambda *args: ([1, 2], [8, 9]))
    row = {"token_id:42": -0.1, "token_id:8": -2.0}
    if candidate_logprob is not None:
        row = {**row, "token_id:9": candidate_logprob}

    def post(url, *, json, timeout):
        assert url == "http://native/v1/completions"
        assert json["prompt"] == [1, 2]
        assert json["logprob_token_ids"] == [8, 9]
        return SimpleNamespace(
            status_code=200,
            text="",
            json=lambda: {
                "choices": [
                    {
                        "prompt_token_ids": [1, 2],
                        "token_ids": [42],
                        "logprobs": {"top_logprobs": [row]},
                    }
                ],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1},
            },
        )

    monkeypatch.setattr(client.requests, "post", post)
    if candidate_logprob == -3.0:
        probabilities, mass, tokens = client._native_vllm_probabilities(
            "http://native", None, "", (), "alias"
        )
        assert probabilities == pytest.approx([0.7310585786, 0.2689414214])
        assert mass == pytest.approx(math.exp(-2) + math.exp(-3))
        assert tokens == 2
    else:
        with pytest.raises(AssertionError):
            client._native_vllm_probabilities("http://native", None, "", (), "alias")
