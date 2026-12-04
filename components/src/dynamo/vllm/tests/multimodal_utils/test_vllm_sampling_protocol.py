# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace

import pytest
from pydantic import TypeAdapter, ValidationError
from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams, StructuredOutputsParams

from dynamo.vllm.engine_generate import adapt_engine_generate_request
from dynamo.vllm.multimodal_utils.protocol import vLLMMultimodalRequest

pytestmark = [
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.multimodal,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]

PARAMS = {
    "temperature": 0.7,
    "top_p": 0.9,
    "top_k": 20,
    "max_tokens": 8,
    "seed": 17,
    "stop": ["END"],
    "stop_token_ids": [42],
}


def test_vllm_sampling_params_json_after_dynamo_import():
    """Preserve vLLM JSON serialization when Dynamo is imported first."""
    adapter = TypeAdapter(SamplingParams)
    encoded = adapter.dump_json(SamplingParams(**PARAMS))
    restored = adapter.validate_json(encoded)

    assert isinstance(restored, SamplingParams)
    assert restored == SamplingParams(**PARAMS)


@pytest.mark.parametrize("input_form", ["object", "dict", "legacy_json"])
def test_dynamo_multimodal_sampling_params_json_roundtrip(input_form):
    """Preserve explicit sampling values through every supported wire input."""
    raw = {
        "object": SamplingParams(**PARAMS),
        "dict": PARAMS,
        "legacy_json": json.dumps(PARAMS),
    }[input_form]
    request = vLLMMultimodalRequest(
        engine_prompt={"prompt_token_ids": [1, 2, 3]},
        sampling_params=raw,
        request_id="sampling-params",
    )
    payload = request.model_dump_json()
    serialized_params = json.loads(payload)["sampling_params"]
    assert {key: serialized_params[key] for key in PARAMS} == PARAMS

    restored = vLLMMultimodalRequest.model_validate_json(payload)
    assert restored.sampling_params == SamplingParams(**PARAMS)
    assert restored.engine_prompt == request.engine_prompt


def test_tito_adapter_accepts_logit_bias_after_dynamo_import():
    """Accept JSON string token IDs at the Dynamo TITO engine boundary."""
    request = {
        "token_ids": [1, 2, 3],
        "extra_args": {
            "vllm_tito": {
                "sampling_params": {"max_tokens": 4, "logit_bias": {"50256": -100}},
            },
        },
    }
    adapted = adapt_engine_generate_request(
        request,
        enable_multimodal=False,
        decode_capable=True,
        vllm_config=SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=8)),
        default_sampling_params={},
    )

    assert adapted is not None
    assert adapted.sampling_params.logit_bias == {50256: -100.0}


def test_multimodal_structured_sampling_roundtrip():
    schema = {"type": "object", "properties": {"_id": {"type": "string"}}}
    raw = {
        "structured_outputs": {"json": schema, "disable_any_whitespace": True},
        "logit_bias": {"50256": -100},
        "future_sampling_option": 1,
    }
    request = vLLMMultimodalRequest(
        engine_prompt={"prompt_token_ids": [1]},
        request_id="structured",
        sampling_params=raw,
    )
    structured = request.sampling_params.structured_outputs
    assert isinstance(structured, StructuredOutputsParams)
    assert structured.json == schema
    assert request.sampling_params.logit_bias == {50256: -100.0}
    structured._backend = "worker-local"
    payload = request.model_dump_json()
    params = json.loads(payload)["sampling_params"]
    assert "_all_stop_token_ids" not in params
    assert "future_sampling_option" not in params
    restored = vLLMMultimodalRequest.model_validate_json(payload)
    assert restored.sampling_params.structured_outputs.json == schema
    assert restored.sampling_params.structured_outputs.disable_any_whitespace is True
    assert restored.sampling_params.structured_outputs._backend is None
    assert structured._backend == "worker-local"


@pytest.mark.parametrize("legacy_sender", [False, True])
def test_encode_reply_preserves_sampling_field_presence(legacy_sender):
    payload = {"request_id": "encode", "engine_prompt": {"prompt_token_ids": []}}
    if legacy_sender:
        payload["sampling_params"] = {"max_tokens": 8}
    received = vLLMMultimodalRequest.model_validate_json(json.dumps(payload))
    reply = json.loads(received.encode_payload())
    assert ("sampling_params" in reply) == legacy_sender
    if legacy_sender:
        assert reply["sampling_params"]["max_tokens"] == 8
    assert vLLMMultimodalRequest.model_validate(reply).request_id == "encode"


def test_multimodal_rejects_conflicting_structured_constraints():
    raw = {"structured_outputs": {"regex": "a+", "choice": ["a"]}}
    message = "one kind of structured outputs constraint"
    # Older vLLM raises ValueError inside the schema (wrapped by Pydantic).
    # Newer vLLM propagates VLLMValidationError directly to the handler.
    with pytest.raises((ValidationError, VLLMValidationError), match=message) as native:
        TypeAdapter(SamplingParams).validate_python(raw)
    with pytest.raises(type(native.value), match=message) as worker:
        vLLMMultimodalRequest(
            engine_prompt={"prompt_token_ids": [1]},
            sampling_params=raw,
            request_id="conflicting-constraints",
        )
    assert type(worker.value) is type(native.value)
