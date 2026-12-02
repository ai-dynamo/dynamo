# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in qualification against an already running decision deployment.

Set DYNAMO_DECISION_TEST_URL and DYNAMO_DECISION_TEST_MODEL explicitly. This
client does not launch or download a model; default collection deselects this
module until the URL is set. Large-model qualification remains
outside the shared CI GPU budget. Set DYNAMO_DECISION_REQUIRE_SDKS=1 to make
missing official clients a failure instead of an optional-dependency skip.
DYNAMO_DECISION_TEST_PROFILE selects sglang (default), vllm_causal, or canonical.
The canonical profile checks request-level usage totals and omits causal template
overrides. It requires a worker that supports all three question types and
reports cache reads for the OpenAI endpoint.
Use DYNAMO_DECISION_TEST_PROFILE=vllm_nemotron for Nemotron concurrency checks.

Use the server origin without /v1 and the exact registered model alias. The
recorded client profile is openai==3.26.0 and typesafe-sdk==0.7.2 in an isolated
client environment; do not replace shared repository dependency pins. This
module exercises synchronous Python clients, not the complete SDK matrix.
For independent native numerical parity, also set DYNAMO_DECISION_NATIVE_URL
and DYNAMO_DECISION_TOKENIZER_PATH to the reference server and pinned local
tokenizer artifacts. These raw HTTP fixtures assume a trusted local test
deployment without gateway authentication and do not qualify authenticated
gateways, benchmark quality, throughput, or physical cancellation settlement.
"""

import asyncio
import importlib
import importlib.util
import os
from urllib.parse import urlsplit

import httpx
import pytest
import requests

from tests.utils.decision_api import (
    assert_decision_body,
    assert_decision_usage,
    assert_distribution,
    assert_native_sglang_parity,
    assert_request_headers,
    decision_payload,
    decision_profile,
    expected_decision_output_tokens,
)

pytestmark = [
    pytest.mark.post_merge,
    pytest.mark.gpu_0,
    pytest.mark.integration,
    pytest.mark.core,
    pytest.mark.timeout(180),
]


@pytest.fixture
def external_decision_server():
    base_url = os.environ["DYNAMO_DECISION_TEST_URL"].strip()
    parsed = urlsplit(base_url)
    assert parsed.scheme in ("http", "https") and parsed.netloc
    assert parsed.path in ("", "/"), "Use the server origin, without /v1"
    model = os.environ.get("DYNAMO_DECISION_TEST_MODEL")
    assert model, "Set the exact registered model in DYNAMO_DECISION_TEST_MODEL"
    profile = os.environ.get("DYNAMO_DECISION_TEST_PROFILE", "sglang")
    decision_profile(profile)
    return base_url.rstrip("/"), model, profile


def _sdk(module_name):
    if importlib.util.find_spec(module_name) is None:
        if os.environ.get("DYNAMO_DECISION_REQUIRE_SDKS") == "1":
            pytest.fail(f"Required official SDK is unavailable: {module_name}")
        pytest.skip(f"Optional official SDK is unavailable: {module_name}")
    return importlib.import_module(module_name)


@pytest.mark.parametrize("dialect", ("oai", "systemone"))
def test_external_decision_wire_contract(external_decision_server, dialect):
    base_url, model, profile = external_decision_server
    route = "systemone" if dialect == "systemone" else "decisions"
    payload = decision_payload(model, dialect, execution_profile=profile)
    response = requests.post(
        f"{base_url}/v1/{route}",
        json=payload,
        timeout=60,
    )
    assert response.status_code == 200, response.text
    assert_request_headers(response)
    assert_decision_body(
        response.json(),
        model,
        dialect,
        expected_output_tokens=expected_decision_output_tokens(
            profile, len(payload["questions"])
        ),
    )


def test_external_openai_sdk_evaluation(external_decision_server):
    base_url, model, profile = external_decision_server
    sdk = _sdk("openai")
    with sdk.OpenAI(
        base_url=f"{base_url}/v1",
        api_key=os.environ.get("DYNAMO_DECISION_TEST_API_KEY", "local-test-key"),
        max_retries=0,
        timeout=60,
        _strict_response_validation=True,
    ) as client:
        if not hasattr(client, "decisions"):
            message = f"OpenAI SDK {sdk.__version__} has no Decisions resource; qualify with 3.26.0"
            if os.environ.get("DYNAMO_DECISION_REQUIRE_SDKS") == "1":
                pytest.fail(message)
            pytest.skip(message)
        payload = decision_payload(model, execution_profile=profile)
        response = client.decisions.with_raw_response.create(**payload)
        assert_request_headers(response)
        result = response.parse()
        assert_decision_body(
            result.model_dump(),
            model,
            "oai",
            expected_output_tokens=expected_decision_output_tokens(
                profile, len(payload["questions"])
            ),
        )
        assert result._request_id == response.headers["x-request-id"]
        typed = client.decisions.create(
            model=model,
            input=[
                {"role": "user", "content": "A customer requests a refund."},
                {"role": "user", "content": "The customer needs help today."},
            ],
            questions=[
                {
                    "type": "choice",
                    "name": "duplicate",
                    "instructions": "Choose the best value.",
                    "choices": [{"value": True}, {"value": "true"}],
                },
                {
                    "type": "predicate",
                    "name": "duplicate",
                    "instructions": "Is help needed?",
                },
                {
                    "type": "score",
                    "name": "",
                    "instructions": "Rate the urgency.",
                    "levels": [{"label": "Low"}, {"label": "High"}],
                },
                {"type": "predicate", "instructions": "Is this a customer request?"},
            ],
        )
        typed_body = typed.model_dump()
        answers = typed_body["answers"]
        assert [answer.get("name") for answer in answers] == [
            "duplicate",
            "duplicate",
            "",
            None,
        ]
        candidates = answers[0]["probabilities"]
        assert [item["value"] for item in candidates] == [True, "true"]
        assert [type(item["value"]) for item in candidates] == [bool, str]
        assert_distribution([item["probability"] for item in candidates])
        assert_decision_usage(
            typed_body["usage"],
            "oai",
            expected_output_tokens=expected_decision_output_tokens(
                profile, len(answers)
            ),
        )
        assert typed._request_id
        with pytest.raises(sdk.BadRequestError) as error:
            client.decisions.create(
                **payload, extra_body={"nvext": {"format": "invalid"}}
            )
        assert error.value.status_code == 400
        assert error.value.request_id


def test_external_typesafe_sdk_evaluation(external_decision_server):
    base_url, model, profile = external_decision_server
    sdk = _sdk("typesafe_sdk")
    payload = decision_payload(model, "systemone", execution_profile=profile)
    questions = {
        "route": sdk.Choice(
            **{k: v for k, v in payload["questions"]["route"].items() if k != "type"}
        ),
        "urgent": sdk.Noul(instructions="Action is needed today."),
        "severity": sdk.Score(
            instructions="Rate the impact.", criteria=["Low", "Moderate", "High"]
        ),
    }
    with sdk.TypeSafeClient(
        base_url=base_url,
        model=model,
        api_key=os.environ.get("DYNAMO_DECISION_TEST_API_KEY", "local-test-key"),
        retry=sdk.RetryPolicy(max_retries=0),
        timeout=60,
    ) as client:
        result = client.system_one(state=payload["state"], questions=questions)
        assert list(result.answers) == ["route", "urgent", "severity"]
        assert result.choices["route"].choice in ("billing", "technical")
        assert 0 <= result.nouls["urgent"].noul <= 1
        assert 0 <= result.scores["severity"].score <= 2
        assert result.request_id
        assert_request_headers(result.raw_http_response)
        assert (
            result.request_id
            == result.raw_http_response.headers["x-typesafe-request-id"]
        )
        assert_decision_body(
            result.raw_http_response.json(),
            model,
            "systemone",
            expected_output_tokens=expected_decision_output_tokens(
                profile, len(questions)
            ),
        )
        with pytest.raises(sdk.TypeSafeUnprocessableEntityError) as error:
            client.system_one(
                state=payload["state"],
                questions=questions,
                extra_body={"questions": {}},
            )
        assert error.value.status == 422


@pytest.mark.sglang
@pytest.mark.timeout(600)  # Six sequential HTTP calls can each take 60 seconds.
def test_external_native_sglang_numeric_parity(external_decision_server):
    base_url, model, profile = external_decision_server
    if profile != "sglang":
        pytest.skip("Native SGLang parity applies only to the sglang profile")
    native_url = os.environ.get("DYNAMO_DECISION_NATIVE_URL")
    if not native_url:
        pytest.skip(
            "Set DYNAMO_DECISION_NATIVE_URL to an independently provisioned native SGLang server"
        )
    assert (
        native_url.rstrip("/") != base_url
    ), "Native parity requires an independent server, not Dynamo /generate"
    tokenizer_path = os.environ.get("DYNAMO_DECISION_TOKENIZER_PATH")
    # Only native numerical parity needs the optional tokenizer dependency.
    tokenizer = importlib.import_module("transformers").AutoTokenizer.from_pretrained(
        tokenizer_path or model, local_files_only=True
    )
    assert_native_sglang_parity(base_url, native_url.rstrip("/"), model, tokenizer)


@pytest.mark.asyncio
@pytest.mark.parametrize("dialect", ("oai", "systemone"))
async def test_external_nemotron_concurrent_requests(external_decision_server, dialect):
    base_url, model, profile = external_decision_server
    if profile != "vllm_nemotron":
        pytest.skip("Requires a concurrent vLLM Nemotron decision deployment")
    concurrency = int(os.environ.get("DYNAMO_DECISION_TEST_CONCURRENCY", "4"))
    assert concurrency > 1
    route = "decisions" if dialect == "oai" else "systemone"
    payloads = []
    states = (
        "A customer was charged twice and needs a refund today.",
        "A software error prevents signing in; payments are correct.",
        "A customer asks about next month's opening hours. No action is needed today.",
        "A failed payment blocks an urgent order that must ship today.",
    )
    for count, state in zip((1, 2, 4, 7), states, strict=True):
        payload = decision_payload(model, dialect, execution_profile=profile)
        payload["input" if dialect == "oai" else "state"] = state
        if dialect == "oai":
            templates = payload["questions"]
            payload["questions"] = [
                {**templates[i % len(templates)], "name": f"question-{i}"}
                for i in range(count)
            ]
        else:
            templates = list(payload["questions"].values())
            payload["questions"] = {
                f"question-{i}": templates[i % len(templates)] for i in range(count)
            }
        payloads.append(payload)

    def probabilities(body, payload):
        assert body["model"] == model
        questions = payload["questions"]
        if dialect == "oai":
            answers = body["answers"]
            assert [a["name"] for a in answers] == [q["name"] for q in questions]
            values = [
                (
                    [a["probability"], 1 - a["probability"]]
                    if a["type"] == "predicate"
                    else [p["probability"] for p in a["probabilities"]]
                )
                for a in answers
            ]
        else:
            assert list(body["answers"]) == list(questions)
            values = [
                (
                    [a["noul"], 1 - a["noul"]]
                    if a["type"] == "noul"
                    else list(a["probabilities"].values())
                )
                for a in body["answers"].values()
            ]
        assert_decision_usage(
            body["usage"],
            dialect,
            expected_output_tokens=expected_decision_output_tokens(
                profile, len(questions)
            ),
        )
        for distribution in values:
            assert_distribution(distribution)
        return [value for distribution in values for value in distribution]

    async with httpx.AsyncClient(
        timeout=120, limits=httpx.Limits(max_connections=concurrency)
    ) as client:

        async def send(payload):
            response = await client.post(f"{base_url}/v1/{route}", json=payload)
            assert response.status_code == 200, response.text
            assert_request_headers(response)
            return probabilities(response.json(), payload)

        baselines = [await send(payload) for payload in payloads]
        start = asyncio.Event()

        async def concurrent(index):
            await start.wait()
            values = await send(payloads[index % len(payloads)])
            assert values == pytest.approx(
                baselines[index % len(payloads)], abs=1e-3, rel=1e-3
            )

        tasks = [asyncio.create_task(concurrent(i)) for i in range(concurrency)]
        start.set()
        await asyncio.wait_for(asyncio.gather(*tasks), 150)
        await send(payloads[0])
