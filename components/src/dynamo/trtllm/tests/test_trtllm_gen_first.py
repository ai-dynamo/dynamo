# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the generation-first disaggregated handoff helpers.

Wheel-independent: the TensorRT-LLM imports are guarded, and ``DisaggScheduleStyle``
is replaced by a stand-in where a test needs it.
"""

import enum
from types import SimpleNamespace

import pytest

from dynamo.trtllm import gen_first

pytestmark = [
    pytest.mark.unit,
    pytest.mark.trtllm,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]


class _Style(enum.Enum):
    GENERATION_FIRST = "generation_first"
    CONTEXT_FIRST = "context_first"


@pytest.fixture
def fake_style(monkeypatch):
    monkeypatch.setattr(gen_first, "DisaggScheduleStyle", _Style)
    return _Style


def _params(**overrides):
    values = dict(
        request_type="context_only",
        schedule_style=_Style.GENERATION_FIRST,
        disagg_request_id=77,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_split_ctx_info_endpoint():
    assert gen_first.split_ctx_info_endpoint("tcp://10.0.0.1:5555") == (
        "10.0.0.1",
        5555,
    )
    assert gen_first.split_ctx_info_endpoint(["tcp://node:1"]) == ("node", 1)


@pytest.mark.parametrize(
    "endpoint",
    [None, [], "10.0.0.1:5555", "tcp://host", "tcp://:5", "tcp://h:0", "tcp://h:70000"],
)
def test_split_ctx_info_endpoint_rejects_invalid(endpoint):
    with pytest.raises(ValueError):
        gen_first.split_ctx_info_endpoint(endpoint)


def test_build_bootstrap_output(fake_style):
    out = gen_first.build_bootstrap_output(_params(), ("host", 9))
    assert out == {
        "token_ids": [],
        "disaggregated_params": {
            "bootstrap_host": "host",
            "bootstrap_port": 9,
            "bootstrap_room": 77,
            "ctx_request_id": 77,
            "request_type": "context_only",
        },
    }
    assert gen_first.is_bootstrap_output(out)


@pytest.mark.parametrize(
    "overrides",
    [
        {"request_type": "generation_only"},
        {"schedule_style": _Style.CONTEXT_FIRST},
        {"disagg_request_id": None},
    ],
)
def test_build_bootstrap_output_skips_context_first(fake_style, overrides):
    assert gen_first.build_bootstrap_output(_params(**overrides), ("h", 1)) is None
    assert gen_first.build_bootstrap_output(None, ("h", 1)) is None


def test_is_bootstrap_output_rejects_real_responses():
    assert not gen_first.is_bootstrap_output(None)
    assert not gen_first.is_bootstrap_output({"token_ids": [1]})
    assert not gen_first.is_bootstrap_output(
        {"token_ids": [], "finish_reason": "stop", "disaggregated_params": {}}
    )
    assert not gen_first.is_bootstrap_output(
        {"token_ids": [], "disaggregated_params": {"ctx_request_id": 1}}
    )


@pytest.mark.parametrize(
    "info",
    [
        {"bootstrap_host": "", "bootstrap_port": 5, "bootstrap_room": 1},
        {"bootstrap_host": "h", "bootstrap_port": 0, "bootstrap_room": 1},
        {"bootstrap_host": "h", "bootstrap_port": 5, "bootstrap_room": -1},
        {"bootstrap_host": "h", "bootstrap_port": 5, "bootstrap_room": 1 << 64},
    ],
)
def test_build_decode_params_rejects_invalid(fake_style, info):
    with pytest.raises(ValueError):
        gen_first.build_decode_params(info)


def test_build_bootstrap_output_none_without_bootstrap(fake_style):
    assert gen_first.build_bootstrap_output(_params(), None) is None


def test_mark_generation_first(fake_style):
    params = _params(schedule_style=fake_style.CONTEXT_FIRST)
    gen_first.mark_generation_first(params)
    assert params.schedule_style is fake_style.GENERATION_FIRST


def test_context_bootstrap():
    assert gen_first.context_bootstrap({"ctx_info_endpoint": "tcp://h:1234"}) == (
        "h",
        1234,
    )


@pytest.mark.parametrize("params", [None, {}, {"ctx_info_endpoint": "ipc://x"}])
def test_context_bootstrap_declines(params):
    assert gen_first.context_bootstrap(params) is None
