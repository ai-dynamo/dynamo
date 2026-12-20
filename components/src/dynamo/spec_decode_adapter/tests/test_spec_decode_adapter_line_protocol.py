# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The reference session protocol's open line and messages, without a connection."""

import pytest

from dynamo.spec_decode_adapter.line_protocol import (
    MAX_SESSION_ID,
    ProtocolFault,
    decode,
    encode,
    error_of,
    f32,
    id_of,
    open_message,
    sampling_values,
)
from dynamo.spec_decode_adapter.protocol import SessionInvalid

pytestmark = [pytest.mark.unit, pytest.mark.gpu_0, pytest.mark.pre_merge]

#: The reference open line: token ids [5, 0, 200008], temperature 0.7, top_p 0.95, top_k
#: 40, seed 7 and max_tokens 9.
REFERENCE = (
    b'{"version":2,"token_ids":[5,0,200008],"temperature":0.699999988079071,'
    b'"top_p":0.949999988079071,"top_k":40,"seed":7,"max_output_tokens":9}\n'
)


def _sampling(seed=7, max_tokens=9, **options):
    return {
        "sampling_options": {**options, "seed": seed},
        "stop_conditions": {"max_tokens": max_tokens},
    }


def test_the_open_line_is_the_reference_text():
    sampling = _sampling(temperature=0.7, top_p=0.95, top_k=40)
    assert encode(open_message([5, 0, 200008], sampling)) == REFERENCE


def test_the_optional_fields_follow_in_order_and_only_when_given():
    sampling = _sampling(temperature=0.7, top_p=0.95, top_k=40)
    assert (
        encode(open_message([5, 0, 200008], sampling, producer_url="10.0.0.1:7000"))
        == REFERENCE[:-2] + b',"producer_url":"10.0.0.1:7000"}\n'
    )
    assert (
        encode(open_message([5, 0, 200008], sampling, cache_salt="dynamo-cache-salt:a"))
        == REFERENCE[:-2] + b',"cache_salt":"dynamo-cache-salt:a"}\n'
    )
    both = open_message(
        [5, 0, 200008],
        sampling,
        producer_url="10.0.0.1:7000",
        cache_salt="dynamo-cache-salt:a",
    )
    assert list(both) == [
        "version",
        "token_ids",
        "temperature",
        "top_p",
        "top_k",
        "seed",
        "max_output_tokens",
        "producer_url",
        "cache_salt",
    ]


@pytest.mark.parametrize(
    "options, values",
    [
        # Missing values.
        ({}, (1.0, 1.0, 0)),
        ({"temperature": None, "top_p": None, "top_k": None}, (1.0, 1.0, 0)),
        # 32-bit floats, as the target decoder holds them.
        ({"temperature": 0.7, "top_p": 0.95, "top_k": 40}, (f32(0.7), f32(0.95), 40)),
        ({"temperature": 1, "top_p": 1, "top_k": 1}, (1.0, 1.0, 1)),
        # A negative top_k is no top_k.
        ({"temperature": 0.8, "top_k": -1}, (f32(0.8), 1.0, 0)),
        # Above 0 and below 0.01: 0.01. The 32-bit 0.01 is just below 0.01.
        ({"temperature": 0.005, "top_p": 0.9}, (0.01, f32(0.9), 0)),
        ({"temperature": 0.01}, (0.01, 1.0, 0)),
        ({"temperature": 1e-7, "top_k": 5}, (0.01, 1.0, 5)),
        ({"temperature": 0.02}, (f32(0.02), 1.0, 0)),
        # Below 1e-5: greedy, whatever top_p and top_k say.
        ({"temperature": 0.0, "top_p": 0.5, "top_k": 40}, (0.0, 1.0, 0)),
        ({"temperature": 0, "top_p": 0.5}, (0.0, 1.0, 0)),
    ],
)
def test_sampling_values_are_the_target_decoders(options, values):
    assert sampling_values(options) == values
    message = open_message([1], _sampling(**options))
    assert (message["temperature"], message["top_p"], message["top_k"]) == values
    assert type(message["temperature"]) is float
    assert type(message["top_p"]) is float


def test_the_reference_values_round_to_32_bits():
    assert f32(0.7) == 0.699999988079071
    assert f32(0.95) == 0.949999988079071
    assert f32(0.01) < 0.01


def test_the_seed_and_max_tokens_are_the_requests():
    message = open_message([1, 2], _sampling(seed=-3, max_tokens=4096))
    assert message["seed"] == -3
    assert message["max_output_tokens"] == 4096


@pytest.mark.parametrize(
    "sampling",
    [
        {"stop_conditions": {"max_tokens": 9}},
        {"sampling_options": {"seed": None}, "stop_conditions": {"max_tokens": 9}},
        {"sampling_options": {"seed": True}, "stop_conditions": {"max_tokens": 9}},
        {"sampling_options": {"seed": 7.0}, "stop_conditions": {"max_tokens": 9}},
        {"sampling_options": {"seed": 7}},
        {"sampling_options": {"seed": 7}, "stop_conditions": {"max_tokens": None}},
        {"sampling_options": {"seed": 7}, "stop_conditions": {"max_tokens": "9"}},
        {},
    ],
)
def test_a_request_without_a_seed_or_max_tokens_is_invalid(sampling):
    with pytest.raises(SessionInvalid, match="seed|max_tokens"):
        open_message([1], sampling)


@pytest.mark.parametrize(
    "options",
    [
        {"temperature": 1e300},
        {"temperature": float("inf")},
        {"top_p": float("nan")},
        {"temperature": "hot"},
        {"top_k": "40"},
    ],
)
def test_sampling_values_no_32_bit_number_holds_are_invalid(options):
    with pytest.raises(SessionInvalid, match="out of range"):
        open_message([1], _sampling(**options))


def test_messages_are_compact_json_lines():
    assert encode({"ready": 5}) == b'{"ready":5}\n'
    assert decode(b'{"ready": 5}') == {"ready": 5}
    for line in (b"not json", b"[1]", b'"ready"', b""):
        with pytest.raises(ProtocolFault):
            decode(line)


@pytest.mark.parametrize(
    "message, expected",
    [
        ({"ready": 1}, 1),
        ({"ready": MAX_SESSION_ID}, MAX_SESSION_ID),
        ({"ready": 0}, None),
        ({"ready": MAX_SESSION_ID + 1}, None),
        ({"ready": -5}, None),
        ({"ready": True}, None),
        ({"ready": 5.0}, None),
        ({"ready": "5"}, None),
        ({"ready": 5, "extra": 1}, None),
        ({"prefilled": 5}, None),
        ({}, None),
    ],
)
def test_a_session_id_is_an_integer_from_1_to_2_31_minus_1(message, expected):
    assert id_of(message, "ready") == expected


def test_an_error_is_exactly_one_text():
    assert error_of({"error": "draft session capacity is occupied"}) == (
        "draft session capacity is occupied"
    )
    assert error_of({"error": ""}) == ""
    assert error_of({"error": 5}) is None
    assert error_of({"error": "x", "code": 1}) is None
    assert error_of({"ready": 1}) is None
