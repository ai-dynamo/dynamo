# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import base64
import re
from copy import deepcopy
from unittest.mock import Mock

import pytest

from tests.serve.conftest import (
    MULTIMODAL_IMG_URL,
    MULTIMODAL_VIDEO_URL,
    get_multimodal_test_image_bytes,
)
from tests.utils.engine_process import (
    EngineProcess,
    EngineResponseError,
    ResponseValidationError,
)
from tests.utils.multimodal import (
    UuidPassthroughChatPayload,
    make_encoder_image_payloads,
    make_mixed_image_video_payload,
    make_qwen35_custom_encoder_multi_image_payload,
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.pre_merge,
    pytest.mark.gpu_0,
]


def _image_part(body: dict) -> dict:
    return body["messages"][0]["content"][1]


def test_uuid_passthrough_payload_sends_fill_then_uuid_only() -> None:
    payload = UuidPassthroughChatPayload(expected_response=["green"])

    first_body = payload.body_for_iteration(0)
    fill = _image_part(first_body)
    assert payload.body_for_iteration(0) is first_body
    reuse = _image_part(payload.body_for_iteration(1))

    assert fill == {
        "type": "image_url",
        "image_url": {"url": MULTIMODAL_IMG_URL},
        "uuid": "dynamo-mm-cache-image-1",
    }
    assert reuse == {
        "type": "image_url",
        "image_url": None,
        "uuid": "dynamo-mm-cache-image-1",
    }
    assert payload.expected_log == []
    payload.final_validation()


def test_uuid_embedding_cache_payload_checks_hit_after_gpu_eviction() -> None:
    payload = UuidPassthroughChatPayload(
        expected_response=["green"],
        exercise_embedding_cache=True,
    )

    first_fill = _image_part(payload.body_for_iteration(0))
    assert first_fill["uuid"] == "dynamo-mm-cache-image-1"
    assert first_fill["image_url"] == {"url": MULTIMODAL_IMG_URL}
    assert payload.expected_log == []

    eviction_fill = _image_part(payload.body_for_iteration(1))
    assert eviction_fill["uuid"] == "dynamo-mm-cache-image-1-eviction"
    assert eviction_fill["image_url"] == {"url": MULTIMODAL_IMG_URL}
    assert payload.expected_log == []

    reuse = _image_part(payload.body_for_iteration(2))
    assert reuse["uuid"] == "dynamo-mm-cache-image-1"
    assert reuse["image_url"] is None
    assert payload.expected_log == [
        "Dynamo multimodal embedding cache hit: "
        r"identifier=(?:'dynamo\-mm\-cache\-image\-1'"
        r"|'uuid:dynamo\-mm\-cache\-image\-1')"
    ]
    payload.final_validation()


@pytest.mark.parametrize(
    "logged_prefix", ["", "uuid:"], ids=["vllm_0_34", "later_vllm"]
)
@pytest.mark.parametrize("image_uuid", ["dynamo-mm-cache-image-1", "it's-image-1"])
def test_uuid_embedding_cache_log_pattern_matches_the_logged_identifier(
    image_uuid: str, logged_prefix: str
) -> None:
    payload = UuidPassthroughChatPayload(
        expected_response=["green"],
        image_uuid=image_uuid,
        exercise_embedding_cache=True,
    )
    payload.body_for_iteration(2)
    (pattern,) = payload.expected_log

    # The embedding cache logs the identifier it was handed with %r, which
    # picks double quotes for an identifier that holds an apostrophe.
    logged = (
        "Dynamo multimodal embedding cache hit: "
        f"identifier={logged_prefix + image_uuid!r}"
    )
    assert re.search(pattern, logged)
    assert not re.search(pattern, logged.replace(image_uuid, "another-image"))


def test_qwen35_multi_image_payload_is_order_sensitive() -> None:
    payload = make_qwen35_custom_encoder_multi_image_payload()
    content = payload.body["messages"][0]["content"]

    assert payload.expected_response == ["green then red"]
    assert "green" not in content[0]["text"].lower()
    assert "red" not in content[0]["text"].lower()
    assert [part["image_url"]["url"] for part in content[1:]] == [
        "data:image/png;base64,"
        + base64.b64encode(get_multimodal_test_image_bytes(color)).decode()
        for color in ("green", "red")
    ]


def test_mixed_image_video_payload_requires_video_context() -> None:
    payload = make_mixed_image_video_payload(["triangle"], frontend_decoding=True)
    content = payload.body["messages"][0]["content"]

    assert content[1] == {
        "type": "image_url",
        "image_url": {"url": MULTIMODAL_IMG_URL},
    }
    assert content[2] == {
        "type": "video_url",
        "video_url": {"url": MULTIMODAL_VIDEO_URL},
    }
    assert payload.expected_response == ["triangle"]


def _sidecar_image_response(content: str, cached: int, hit_rate: float) -> Mock:
    response = Mock()
    response.status_code = 200
    response.json.return_value = {
        "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": 256,
            "completion_tokens": 1,
            "total_tokens": 257,
            "prompt_tokens_details": {"cached_tokens": cached},
        },
        "nvext": {"prompt_token_ids": [1, 2], "timing": {"kv_hit_rate": hit_rate}},
    }
    return response


@pytest.mark.parametrize("invalid", ["usage", "stages", "worker", "finish"])
def test_epd_empty_caption_does_not_hide_invalid_execution(
    tmp_path, monkeypatch, invalid
) -> None:
    payload = make_encoder_image_payloads(split=True)[0]
    payload.baseline_path = tmp_path / "baseline.json"
    baseline = deepcopy(payload)
    baseline.is_baseline = True
    process = object.__new__(EngineProcess)
    process.check_response(baseline, _sidecar_image_response("green", 0, 0.0))
    metrics = Mock(side_effect=[(0, 0, 0), (2 if invalid == "stages" else 1, 1, 1)])
    monkeypatch.setattr(payload, "_stage_counts", metrics)
    payload.before_request()
    response = _sidecar_image_response("", 0, 0.0)
    response.json.return_value["nvext"]["worker_id"] = {
        "prefill_worker_id": 1,
        "decode_worker_id": 1 if invalid == "worker" else 2,
    }
    if invalid == "usage":
        response.json.return_value["usage"]["total_tokens"] = 1
    elif invalid == "finish":
        response.json.return_value["choices"][0]["finish_reason"] = None
    with pytest.raises(EngineResponseError) as failure:
        process.check_response(payload, response)
    assert not isinstance(failure.value, ResponseValidationError)
    assert metrics.call_count == (1 if invalid in ("usage", "finish") else 2)


@pytest.mark.parametrize("answer", ["", "blue, not green"])
def test_epd_content_retry_checks_stages_once_and_preserves_baseline(
    tmp_path, monkeypatch, answer
) -> None:
    payload = make_encoder_image_payloads(split=True)[0]
    payload.baseline_path = tmp_path / "baseline.json"
    baseline = deepcopy(payload)
    baseline.is_baseline = True
    process = object.__new__(EngineProcess)
    with pytest.raises(ResponseValidationError):
        process.check_response(baseline, _sidecar_image_response("", 0, 0.0))
    assert not payload.baseline_path.exists()
    process.check_response(baseline, _sidecar_image_response("green", 0, 0.0))
    original = payload.baseline_path.read_bytes()
    metrics = Mock(side_effect=[(0, 0, 0), (1, 1, 1), (1, 1, 1), (2, 2, 2)])
    monkeypatch.setattr(payload, "_stage_counts", metrics)
    response = _sidecar_image_response(answer, 0, 0.0)
    response.json.return_value["usage"].update(completion_tokens=2, total_tokens=258)
    response.json.return_value["nvext"]["worker_id"] = {
        "prefill_worker_id": 1,
        "decode_worker_id": 2,
    }
    payload.before_request()
    with pytest.raises(ResponseValidationError):
        process.check_response(payload, response)
    assert metrics.call_count == 2
    payload.before_request()
    response.json.return_value["choices"][0]["message"]["content"] = "Green."
    response.json.return_value["usage"].update(completion_tokens=3, total_tokens=259)
    process.check_response(payload, response)
    assert metrics.call_count == 4
    assert payload.baseline_path.read_bytes() == original
