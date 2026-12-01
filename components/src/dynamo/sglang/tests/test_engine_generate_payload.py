# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The opaque native request must preserve its JSON numbers across routing."""

import json

import pytest

pytest.importorskip("sglang", reason="sglang not installed in this container")

from dynamo.sglang.engine_generate import native_generate_payload  # noqa: E402

pytestmark = [
    pytest.mark.unit,
    pytest.mark.sglang,
    pytest.mark.core,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]


@pytest.mark.parametrize("encoded", [False, True])
def test_native_payload_json_text_and_legacy_mapping(encoded):
    payload = {
        "sampling_params": {"temperature": 0.001, "top_p": 1.0, "max_new_tokens": 8},
        "schema": {
            "const": 9007199254740993,
            "minimum": 0.001,
            "literal": {"$serde_json::private::Number": "10"},
        },
        "require_reasoning": True,
        "bootstrap_room": 0,
    }
    wire = json.dumps(payload) if encoded else payload
    decoded = native_generate_payload({"extra_args": {"sglang_tito": wire}})
    assert decoded == payload
    assert type(decoded["sampling_params"]["max_new_tokens"]) is int
    assert type(decoded["sampling_params"]["top_p"]) is float


@pytest.mark.parametrize("wire", ["[1]", "1", "true", "null", "not-json", [], 1, True])
def test_native_payload_rejects_present_non_object(wire):
    with pytest.raises(ValueError, match="(JSON object|Expecting value)"):
        native_generate_payload({"extra_args": {"sglang_tito": wire}})


@pytest.mark.parametrize(
    "body", [{}, {"extra_args": {}}, {"extra_args": {"sglang_tito": None}}]
)
def test_absent_native_payload_uses_generic_route(body):
    assert native_generate_payload(body) is None
