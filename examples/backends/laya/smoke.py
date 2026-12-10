# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Smoke-test a local Dynamo Laya worker using the OpenAI and TypeSafe SDKs."""

import argparse
from urllib.parse import urlsplit

import openai
import typesafe_sdk as jev
from openai.types.decision_create_params import Question

MODEL = "convaiinnovations/laya"
STATE = "My invoice shows the same charge twice. Can you check it?"
OVERSIZED_STATE = "The customer discussed the service by email. " * 400
NAMES = ("department", "duplicate_charge", "urgency")
DEPARTMENTS = {"billing": "Payment or invoice problem", "technical": "Software problem"}
LEVELS = ["low", "medium", "high"]
CHOICE = "Which department should handle the issue?"
PREDICATE = "Does the customer report a duplicate charge?"
SCORE = "How urgently should this be resolved?"


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def verify_request_id(headers, identifier):
    check(
        bool(identifier) and headers.get("x-request-id") == identifier, "Bad request ID"
    )
    check(headers.get("x-typesafe-request-id") == identifier, "Bad TypeSafe request ID")


def verify_usage(body):
    check(body["model"] == MODEL, "Dynamo returned an unexpected model ID")
    usage = body["usage"]
    check(usage["input_tokens"] > 0, "Expected measured input tokens")
    check(usage["output_tokens"] == 0, "Laya must not report generated tokens")
    return usage


def test_openai(client):
    questions: list[Question] = [
        {
            "name": NAMES[0],
            "type": "choice",
            "instructions": CHOICE,
            "choices": [
                {"value": value, "description": description}
                for value, description in DEPARTMENTS.items()
            ],
        },
        {"name": NAMES[1], "type": "predicate", "instructions": PREDICATE},
        {
            "name": NAMES[2],
            "type": "score",
            "instructions": SCORE,
            "levels": [{"label": label} for label in LEVELS],
        },
    ]

    def evaluate():
        raw = client.decisions.with_raw_response.create(
            model=MODEL, input=STATE, questions=questions
        )
        response = raw.parse()
        verify_request_id(raw.headers, response._request_id)
        check(
            [(answer.name, answer.type) for answer in response.answers]
            == list(zip(NAMES, ("choice", "predicate", "score"))),
            "OpenAI answers changed order or question types",
        )
        usage = verify_usage(raw.http_response.json())
        check(
            usage["total_tokens"] == usage["input_tokens"], "Inconsistent total tokens"
        )
        details = usage["input_tokens_details"]
        check(details["cached_tokens"] == 0, "Laya must not report cached tokens")
        return usage

    usage = evaluate()
    try:
        client.decisions.create(model=MODEL, input=OVERSIZED_STATE, questions=questions)
    except openai.BadRequestError as error:
        verify_request_id(error.response.headers, error.request_id)
        body = error.response.json()
        check(
            error.status_code == 400
            and {"message", "type", "param", "code"} <= body["error"].keys()
            and "answers" not in body,
            "Expected HTTP 400 with an OpenAI error envelope",
        )
    else:
        raise RuntimeError("OpenAI Decisions accepted oversized state")
    check(evaluate() == usage, "OpenAI usage changed on repeated input")
    print("OpenAI Decisions: success, HTTP 400 on truncation, repeat usage matches")
    return usage["input_tokens"]


def test_jev(client):
    questions = {
        NAMES[0]: jev.Choice(instructions=CHOICE, criteria=DEPARTMENTS),
        NAMES[1]: jev.Noul(instructions=PREDICATE),
        NAMES[2]: jev.Score(instructions=SCORE, criteria=LEVELS),
    }

    def evaluate():
        response = client.system_one(state=STATE, questions=questions)
        raw = response.raw_http_response
        verify_request_id(raw.headers, response.request_id)
        body = raw.json()
        check(
            [(name, answer.type) for name, answer in response.answers.items()]
            == list(zip(NAMES, ("choice", "noul", "score"))),
            "System One answers changed order or question types",
        )
        return verify_usage(body)

    usage = evaluate()
    try:
        client.system_one(state=OVERSIZED_STATE, questions=questions)
    except jev.TypeSafeUnprocessableEntityError as error:
        verify_request_id(error.headers, error.request_id)
        detail = error.body["detail"]
        check(
            error.status == 422
            and isinstance(detail, list)
            and bool(detail)
            and all({"loc", "msg", "type"} <= entry.keys() for entry in detail)
            and "answers" not in error.body,
            "Expected HTTP 422 with a Jev validation error envelope",
        )
    else:
        raise RuntimeError("System One accepted oversized state")
    check(evaluate() == usage, "System One usage changed on repeated input")
    print("Jev System One: success, HTTP 422 on truncation, repeat usage matches")
    return usage["input_tokens"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--origin", required=True, help="Local frontend URL without /v1"
    )
    args = parser.parse_args()
    url = urlsplit(args.origin)
    if (
        url.scheme != "http"
        or url.hostname not in {"localhost", "127.0.0.1", "::1"}
        or url.username is not None
        or url.port is None
        or url.path not in ("", "/")
        or url.query
        or url.fragment
    ):
        parser.error(
            "--origin must be an HTTP loopback origin including port, without /v1"
        )
    origin = args.origin.rstrip("/")
    with (
        openai.OpenAI(
            base_url=f"{origin}/v1",
            api_key="unused",
            max_retries=0,
            timeout=45,
            _strict_response_validation=True,
        ) as oai,
        jev.TypeSafeClient(
            base_url=origin,
            model=MODEL,
            api_key="unused",
            timeout=45,
            retry=jev.RetryPolicy(max_retries=0),
        ) as systemone,
    ):
        openai_tokens = test_openai(oai)
        jev_tokens = test_jev(systemone)
    check(
        openai_tokens == jev_tokens,
        "Equivalent requests reported different input usage",
    )
    print(f"Both SDKs reported {openai_tokens} input tokens and zero output tokens.")


if __name__ == "__main__":
    main()
