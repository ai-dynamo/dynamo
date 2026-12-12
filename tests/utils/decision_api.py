# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Equivalent wire fixtures and assertions for decision API qualification."""

import json
import math
import time

import pytest
import requests

# (profile, output tokens per question or None for request-level usage, template overrides)
DECISION_EXECUTION_PROFILES = (
    ("sglang", 0, True),
    ("vllm_causal", 1, True),
    ("canonical", None, False),
)


def decision_profile(name):
    for profile, tokens_per_question, template_overrides in DECISION_EXECUTION_PROFILES:
        if profile == name:
            return tokens_per_question, template_overrides
    raise ValueError(f"Unknown decision execution profile: {name!r}")


def expected_decision_output_tokens(profile, question_count):
    tokens_per_question, _ = decision_profile(profile)
    return None if tokens_per_question is None else question_count * tokens_per_question


def post_with_capacity_retry(url, payload):
    for attempt in range(3):
        response = requests.post(url, json=payload, timeout=60)
        if not _is_capacity_rejection(response) or attempt == 2:
            return response
        assert response.headers.get("retry-after") == "1", response.text
        time.sleep(1)


def _is_capacity_rejection(response):
    if response.status_code not in (429, 503, 529):
        return False
    try:
        body = response.json()
    except ValueError:
        return False
    if not isinstance(body, dict):
        return False
    error = body.get("error", body)
    return isinstance(error, dict) and error.get("code") == "rate_limit_exceeded"


def decision_payload(model, dialect="oai", *, execution_profile="sglang"):
    _, template_overrides = decision_profile(execution_profile)
    state = "A customer was charged twice and requests a refund today."
    if dialect == "systemone":
        return {
            "model": model,
            "state": state,
            **(
                {"chat_template_kwargs": {"enable_thinking": False}}
                if template_overrides
                else {}
            ),
            "questions": {
                "route": {
                    "type": "choice",
                    "instructions": "Choose the responsible team.",
                    "criteria": {"billing": "Payments", "technical": "Software"},
                },
                "urgent": {"type": "noul", "instructions": "Action is needed today."},
                "severity": {
                    "type": "score",
                    "instructions": "Rate the impact.",
                    "criteria": ["Low", "Moderate", "High"],
                },
            },
        }
    if dialect != "oai":
        raise ValueError(f"Unknown decision fixture dialect: {dialect}")
    return {
        "model": model,
        "input": state,
        "questions": [
            {
                "type": "choice",
                "name": "route",
                "instructions": "Choose the responsible team.",
                "choices": [
                    {"value": "billing", "description": "Payments"},
                    {"value": "technical", "description": "Software"},
                ],
            },
            {
                "type": "predicate",
                "name": "urgent",
                "instructions": "Action is needed today.",
            },
            {
                "type": "score",
                "name": "severity",
                "instructions": "Rate the impact.",
                "levels": [{"label": value} for value in ("Low", "Moderate", "High")],
            },
        ],
    }


def assert_distribution(values):
    assert values
    assert all(math.isfinite(value) and 0 <= value <= 1 for value in values)
    assert sum(values) == pytest.approx(1.0, abs=1e-9)


def assert_decision_usage(usage, dialect, *, expected_output_tokens):
    assert dialect in ("oai", "systemone")
    input_tokens = usage["input_tokens"]
    output_tokens = usage["output_tokens"]
    assert type(input_tokens) is int and input_tokens >= 0
    assert type(output_tokens) is int and output_tokens >= 0
    if expected_output_tokens is not None:
        assert input_tokens > 0
        assert output_tokens == expected_output_tokens
    if dialect == "oai":
        cached_tokens = usage["input_tokens_details"]["cached_tokens"]
        assert type(cached_tokens) is int and 0 <= cached_tokens <= input_tokens
        assert usage["input_tokens_details"]["cache_write_tokens"] == 0
        reasoning_tokens = usage["output_tokens_details"]["reasoning_tokens"]
        assert type(reasoning_tokens) is int and 0 <= reasoning_tokens <= output_tokens
        if expected_output_tokens is not None:
            assert reasoning_tokens == 0
        assert type(usage["total_tokens"]) is int
        assert usage["total_tokens"] == input_tokens + output_tokens


def assert_decision_body(body, model, dialect, *, expected_output_tokens=0):
    assert dialect in ("oai", "systemone")
    assert body["model"] == model
    assert_decision_usage(
        body["usage"], dialect, expected_output_tokens=expected_output_tokens
    )
    if dialect == "oai":
        answers = body["answers"]
        assert [answer["name"] for answer in answers] == ["route", "urgent", "severity"]
        assert [answer["type"] for answer in answers] == [
            "choice",
            "predicate",
            "score",
        ]
        route, urgent, severity = answers
        assert [p["value"] for p in route["probabilities"]] == ["billing", "technical"]
        assert [p["value"] for p in severity["probabilities"]] == [0, 1, 2]
        assert [p["label"] for p in severity["probabilities"]] == [
            "Low",
            "Moderate",
            "High",
        ]
        probability = urgent["probability"]
        probabilities = [p["probability"] for p in severity["probabilities"]]
        for answer in (route, severity):
            assert_distribution([p["probability"] for p in answer["probabilities"]])
            assert (
                math.isfinite(answer["confidence"]) and 0 <= answer["confidence"] <= 1
            )
            assert "label_mass" not in answer and "x_label_mass" not in answer
    else:
        assert list(body["answers"]) == ["route", "urgent", "severity"]
        route, urgent, severity = body["answers"].values()
        assert list(route["probabilities"]) == ["billing", "technical"]
        assert list(severity["probabilities"]) == ["0", "1", "2"]
        probabilities = list(severity["probabilities"].values())
        for answer in (route, severity):
            assert_distribution(list(answer["probabilities"].values()))
        if dialect == "systemone":
            probability = urgent["noul"]
            assert route["type"] == "choice"
            assert urgent["type"] == "noul"
            assert severity["type"] == "score"
            assert severity["legend"] == {"0": "Low", "1": "Moderate", "2": "High"}
            for answer in (route, urgent, severity):
                if "x_label_mass" in answer:
                    assert (
                        math.isfinite(answer["x_label_mass"])
                        and 0 <= answer["x_label_mass"] <= 1
                    )
            for answer in (route, severity):
                assert (
                    math.isfinite(answer["confidence"])
                    and 0 <= answer["confidence"] <= 1
                )
    assert route["choice"] in ("billing", "technical")
    assert math.isfinite(probability) and 0 <= probability <= 1
    assert severity["score"] == pytest.approx(
        sum(index * probability for index, probability in enumerate(probabilities)),
        abs=1e-9,
    )


def assert_request_headers(response):
    assert response.headers["x-request-id"]
    assert response.headers["x-typesafe-request-id"] == response.headers["x-request-id"]


def assert_chat_decode(body):
    assert len(body["choices"]) == 1
    assert body["choices"][0]["finish_reason"] in ("stop", "length")
    assert body["usage"]["completion_tokens"] > 0


def assert_mocker_probabilities(body, dialect, label_token_ids):
    """Check the mocker's exact deterministic requested-token probabilities."""
    assert dialect in ("oai", "systemone")
    for index, question in enumerate(("route", "urgent", "severity")):
        # The mocker adds a common -10 offset; normalization cancels it out.
        weights = [
            math.exp(-0.1 * ((token_id % 10) + 1))
            for token_id in label_token_ids[question]
        ]
        expected = [weight / sum(weights) for weight in weights]
        answer = body["answers"][index if dialect == "oai" else question]
        if question == "urgent":
            actual = answer["probability" if dialect == "oai" else "noul"]
            assert actual == pytest.approx(expected[0], abs=1e-9, rel=0)
        else:
            actual = (
                [entry["probability"] for entry in answer["probabilities"]]
                if dialect == "oai"
                else list(answer["probabilities"].values())
            )
            assert actual == pytest.approx(expected, abs=1e-9, rel=0)


def _native_prompt_ids(tokenizer, content, labels):
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    label_ids = []
    for label in labels:
        encoded = tokenizer.encode(prompt + label, add_special_tokens=False)
        assert encoded[:-1] == prompt_ids and len(encoded) == len(prompt_ids) + 1
        label_ids.append(encoded[-1])
    assert len(set(label_ids)) == len(labels)
    return prompt_ids, label_ids


def _native_probabilities(base_url, tokenizer, content, labels, model):
    prompt_ids, label_ids = _native_prompt_ids(tokenizer, content, labels)
    payload = {
        "model": model,
        "input_ids": prompt_ids,
        "sampling_params": {
            "max_new_tokens": 0,
            "temperature": 1.0,
            "top_p": 1.0,
            "top_k": -1,
            "min_p": 0.0,
            "frequency_penalty": 0.0,
            "presence_penalty": 0.0,
            "repetition_penalty": 1.0,
            "n": 1,
        },
        "return_logprob": True,
        "return_text_in_logprobs": False,
        "token_ids_logprob": label_ids,
        "cache_salt": "systemone-parity-reference",
        "stream": True,
    }
    frames = []
    with requests.post(
        f"{base_url}/generate", json=payload, stream=True, timeout=60
    ) as response:
        assert response.status_code == 200, response.text
        for line in response.iter_lines():
            if line.startswith(b"data: ") and line != b"data: [DONE]":
                frames.append(json.loads(line[6:]))
    assert frames, "Native Generate returned no score frame"
    final = frames[-1]
    assert "error" not in final, final
    assert final.get("output_ids", []) == []
    assert final["meta_info"]["completion_tokens"] == 0
    rows = final["meta_info"]["output_token_ids_logprobs"]
    assert len(rows) == 1
    assert [row[1] for row in rows[0]] == label_ids
    logprobs = [row[0] for row in rows[0]]
    assert all(math.isfinite(value) for value in logprobs)
    return _probabilities_and_mass(logprobs, len(prompt_ids))


def _probabilities_and_mass(logprobs, input_tokens):
    weights = [math.exp(value - max(logprobs)) for value in logprobs]
    return (
        [weight / sum(weights) for weight in weights],
        sum(map(math.exp, logprobs)),
        input_tokens,
    )


def _native_vllm_probabilities(base_url, tokenizer, content, labels, model):
    prompt_ids, label_ids = _native_prompt_ids(tokenizer, content, labels)
    response = requests.post(
        f"{base_url}/v1/completions",
        json={
            "model": model,
            "prompt": prompt_ids,
            "max_tokens": 1,
            "temperature": 0.0,
            "logprobs": 0,
            "logprob_token_ids": label_ids,
            "return_tokens_as_token_ids": True,
            "return_token_ids": True,
        },
        timeout=60,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    (choice,) = body["choices"]
    assert choice["prompt_token_ids"] == prompt_ids
    assert len(choice["token_ids"]) == body["usage"]["completion_tokens"] == 1
    assert body["usage"]["prompt_tokens"] == len(prompt_ids)
    (row,) = choice["logprobs"]["top_logprobs"]
    candidate_keys = [f"token_id:{token}" for token in label_ids]
    assert set(candidate_keys) <= row.keys(), row
    logprobs = [row[key] for key in candidate_keys]
    # vLLM serializes negative infinity as -9999. Reject clipped reads.
    assert all(-9999 < value <= 0 for value in logprobs), logprobs
    return _probabilities_and_mass(logprobs, len(prompt_ids))


def assert_native_sglang_parity(base_url, native_url, model, tokenizer):
    return _assert_native_parity(
        base_url,
        native_url,
        model,
        tokenizer,
        "sglang",
        _native_probabilities,
        abs_tol=5e-4,
        rel_tol=1e-3,
    )


def assert_native_vllm_parity(base_url, native_url, model, tokenizer):
    return _assert_native_parity(
        base_url,
        native_url,
        model,
        tokenizer,
        "vllm_causal",
        _native_vllm_probabilities,
        abs_tol=1e-5,
        rel_tol=1e-4,
    )


def _assert_native_parity(
    base_url, native_url, model, tokenizer, profile, native_scorer, *, abs_tol, rel_tol
):
    payload = decision_payload(model, "systemone", execution_profile=profile)
    expected_output = expected_decision_output_tokens(
        profile, len(payload["questions"])
    )
    state = payload["state"]
    response = requests.post(f"{base_url}/v1/systemone", json=payload, timeout=60)
    assert response.status_code == 200, response.text
    assert response.headers["x-dynamo-systemone-version"] == "1"
    body = response.json()
    assert_decision_body(
        body, model, "systemone", expected_output_tokens=expected_output
    )
    oai_response = requests.post(
        f"{base_url}/v1/decisions",
        json=decision_payload(model, execution_profile=profile),
        timeout=60,
    )
    assert oai_response.status_code == 200, oai_response.text
    oai_body = oai_response.json()
    assert_decision_body(oai_body, model, "oai", expected_output_tokens=expected_output)
    references = (
        (
            "route",
            f"{state}\n\nQuestion: Choose the responsible team.\nA: billing - Payments\nB: technical - Software\nAnswer with the letter of one option only.",
            ["A", "B"],
        ),
        (
            "urgent",
            f"{state}\n\nIs the following true? Action is needed today.\nAnswer with yes or no only.",
            ["yes", "no"],
        ),
        (
            "severity",
            f"{state}\n\nQuestion: Rate the impact.\n0: Low\n1: Moderate\n2: High\nAnswer with the number of one level only.",
            ["0", "1", "2"],
        ),
    )
    total_input_tokens = 0
    comparisons = {}
    for ordinal, (question_id, content, labels) in enumerate(references):
        probabilities, label_mass, input_tokens = native_scorer(
            native_url, tokenizer, content, labels, model
        )
        total_input_tokens += input_tokens
        answer = body["answers"][question_id]
        oai_answer = oai_body["answers"][ordinal]
        if "x_label_mass" in answer:
            assert answer["x_label_mass"] == pytest.approx(
                label_mass, abs=abs_tol, rel=rel_tol
            )
        if question_id == "urgent":
            actual_oai = [oai_answer["probability"], 1 - oai_answer["probability"]]
            actual_jev = [answer["noul"], 1 - answer["noul"]]
        else:
            actual_oai = [entry["probability"] for entry in oai_answer["probabilities"]]
            actual_jev = list(answer["probabilities"].values())
        assert actual_oai == pytest.approx(probabilities, abs=abs_tol, rel=rel_tol)
        assert actual_jev == pytest.approx(probabilities, abs=abs_tol, rel=rel_tol)
        comparisons[question_id] = {
            "native_probabilities": probabilities,
            "native_label_mass": label_mass,
            "openai_probabilities": actual_oai,
            "jev_probabilities": actual_jev,
            "input_tokens": input_tokens,
            "max_absolute_delta": max(
                abs(actual - expected)
                for dialect in (actual_oai, actual_jev)
                for actual, expected in zip(dialect, probabilities)
            ),
        }
    assert body["usage"] == {
        "input_tokens": total_input_tokens,
        "output_tokens": expected_output,
    }
    assert oai_body["usage"]["input_tokens"] == total_input_tokens
    chat = requests.post(
        f"{base_url}/v1/chat/completions",
        json={
            "model": model,
            "messages": [{"role": "user", "content": "Say hello."}],
            "max_tokens": 16,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        timeout=60,
    )
    assert chat.status_code == 200, chat.text
    assert_chat_decode(chat.json())
    return comparisons
