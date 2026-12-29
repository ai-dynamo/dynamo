# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for dynamo.triton.classify_handler.ClassifyWorkerHandler:
config-driven input/output resolution, request/response translation for the
OpenAI /v1/classify wire, id2label lookup, and validation of unsupported
inputs (token-ID variants, pooling requests, empty payloads)."""

from __future__ import annotations

import asyncio
import types
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import tritonclient.grpc.model_config_pb2 as TritonModelConfigPb

from dynamo.triton.classify_handler import ClassifyWorkerHandler

pytestmark = [
    pytest.mark.unit,
    pytest.mark.triton,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

_DT = TritonModelConfigPb.DataType
_STRING = _DT.TYPE_STRING

# One optional dims=[1] control input per classify control field, covering
# BOOL, integer and STRING types.
_CONTROL_INPUTS = [
    ("use_activation", _DT.TYPE_BOOL, [1]),
    ("add_special_tokens", _DT.TYPE_BOOL, [1]),
    ("truncate_prompt_tokens", _DT.TYPE_INT64, [1]),
    ("truncation_side", _STRING, [1]),
    ("mm_processor_kwargs", _STRING, [1]),
    ("cache_salt", _STRING, [1]),
    ("priority", _DT.TYPE_INT32, [1]),
]
_CONTROL_NAMES = tuple(name for name, _, _ in _CONTROL_INPUTS)


def _make_config_proto(
    inputs: list[tuple],
    outputs: list[tuple[str, int]],
    name: str = "mock-classifier",
    max_batch_size: int = 8,
    optional_inputs: tuple[str, ...] = (),
) -> TritonModelConfigPb.ModelConfig:
    """Build a minimal ModelConfig with the given input/output (name, dtype) pairs.

    An input may add a third element, its dims (default ``[-1]``).
    """
    config = TritonModelConfigPb.ModelConfig(name=name, max_batch_size=max_batch_size)
    for input_name, dtype, *dims in inputs:
        config.input.add(
            name=input_name,
            data_type=dtype,
            dims=dims[0] if dims else [-1],
            optional=input_name in optional_inputs,
        )
    for output_name, dtype in outputs:
        config.output.add(name=output_name, data_type=dtype, dims=[-1])
    return config


class _MockModel:
    """Records the InferRequest built by the handler and replays fixed responses."""

    def __init__(
        self,
        responses: list[Any],
        max_batch_size: int = 8,
        name: str = "mock-classifier",
    ) -> None:
        self._responses = responses
        self._max_batch_size = max_batch_size
        self.name = name
        self.last_request: types.SimpleNamespace | None = None

    def create_request(self) -> types.SimpleNamespace:
        self.last_request = types.SimpleNamespace(inputs={})
        return self.last_request

    def config(self) -> dict[str, Any]:
        return {"max_batch_size": self._max_batch_size}

    def ready(self) -> bool:
        return True

    def async_infer(self, _inference_request: Any) -> AsyncIterator[Any]:
        async def _stream() -> AsyncIterator[Any]:
            for response in self._responses:
                yield response

        return _stream()


class _FakeOwner:
    """Mimics the memory_buffer.owner label-lookup surface Triton exposes."""

    def __init__(self, output_labels: dict[int, dict[int, str]]) -> None:
        self._output_labels = output_labels

    def output_classification_label(self, output_idx: int, class_index: int) -> str:
        return self._output_labels.get(output_idx, {}).get(class_index, "")


def _mock_fp32_tensor(array: np.ndarray, owner: Any = None) -> Any:
    """Wrap a numpy FP32 array so it looks like a Triton response tensor.

    ``ClassifyWorkerHandler`` reads FP32 outputs with ``np.from_dlpack`` (via
    ``__dlpack__``) and reaches into ``memory_buffer.owner`` for label lookup;
    supply both from the numpy array with a small helper class.
    """

    class _Tensor:
        # Not a TritonTensor, so the handler's isinstance guard against GPU
        # tensors falls through and we skip .to_host().
        def __dlpack__(self, *_args, **_kwargs):
            return array.__dlpack__()

        def __dlpack_device__(self):
            return array.__dlpack_device__()

    tensor = _Tensor()
    tensor.memory_buffer = types.SimpleNamespace(owner=owner)
    return tensor


def _run(
    handler: ClassifyWorkerHandler,
    request: dict,
    context: Any = None,
) -> list[dict]:
    async def _collect() -> list[dict]:
        return [response async for response in handler.generate(request, context)]

    return asyncio.run(_collect())


class _FakeContext:
    """Minimal stand-in for the worker runtime context object."""

    def __init__(self, request_id: str) -> None:
        self._id = request_id

    def id(self) -> str:
        return self._id


def _make_handler(
    *,
    inputs: list[tuple] | None = None,
    outputs: list[tuple[str, int]] | None = None,
    responses: list[Any] | None = None,
    max_batch_size: int = 8,
    classify_input_name: str | None = None,
    classify_output_name: str | None = None,
    optional_inputs: tuple[str, ...] = (),
) -> tuple[_MockModel, ClassifyWorkerHandler]:
    config = _make_config_proto(
        inputs=inputs or [("TEXT", TritonModelConfigPb.DataType.TYPE_STRING)],
        outputs=outputs or [("probs", TritonModelConfigPb.DataType.TYPE_FP32)],
        max_batch_size=max_batch_size,
        optional_inputs=optional_inputs,
    )
    model = _MockModel(responses or [], max_batch_size=max_batch_size)
    handler = ClassifyWorkerHandler(
        server=MagicMock(),
        model=model,
        triton_model_config=config,
        classify_input_name=classify_input_name,
        classify_output_name=classify_output_name,
    )
    return model, handler


# ---------------------------------------------------------------------------
# Constructor / auto-resolution
# ---------------------------------------------------------------------------


class TestInitAndResolve:
    def test_explicit_overrides_win(self) -> None:
        _, handler = _make_handler(
            inputs=[
                ("TEXT_A", TritonModelConfigPb.DataType.TYPE_STRING),
                ("TEXT_B", TritonModelConfigPb.DataType.TYPE_STRING),
            ],
            outputs=[
                ("probs_a", TritonModelConfigPb.DataType.TYPE_FP32),
                ("probs_b", TritonModelConfigPb.DataType.TYPE_FP32),
            ],
            classify_input_name="TEXT_B",
            optional_inputs=("TEXT_A",),
            classify_output_name="probs_a",
        )
        assert handler._input_name == "TEXT_B"
        assert handler._output_name == "probs_a"

    def test_override_rejects_required_unselected_string_input(self) -> None:
        # The handler sends only the selected input, so a required
        # TEXT_A would fail every request even under an override.
        with pytest.raises(ValueError, match=r"required input\(s\) \['TEXT_A'\]"):
            _make_handler(
                inputs=[
                    ("TEXT_A", TritonModelConfigPb.DataType.TYPE_STRING),
                    ("TEXT_B", TritonModelConfigPb.DataType.TYPE_STRING),
                ],
                classify_input_name="TEXT_B",
            )

    def test_required_extra_input_rejected(self) -> None:
        with pytest.raises(ValueError) as excinfo:
            _make_handler(
                inputs=[
                    ("TEXT", TritonModelConfigPb.DataType.TYPE_STRING),
                    ("IDS", TritonModelConfigPb.DataType.TYPE_INT32),
                ]
            )
        message = str(excinfo.value)
        assert "['IDS']" in message
        assert "STRING input 'TEXT'" in message
        assert "/v1/classify path" in message

    def test_ambiguous_bytes_input_without_override_fails(self) -> None:
        with pytest.raises(ValueError, match="TYPE_STRING input tensor"):
            _make_handler(
                inputs=[
                    ("A", TritonModelConfigPb.DataType.TYPE_STRING),
                    ("B", TritonModelConfigPb.DataType.TYPE_STRING),
                ]
            )

    def test_resolves_control_inputs_at_startup(self) -> None:
        # Beside optional STRING controls, the text input is the required
        # STRING input. Only optional dims=[1] inputs of a type a JSON value
        # can fill are controls; other optional inputs are allowed and unsent.
        _, handler = _make_handler(
            inputs=[("TEXT", _STRING, [1]), *_CONTROL_INPUTS]
            + [("ids", _DT.TYPE_INT32, [-1]), ("scale", _DT.TYPE_FP16, [1])],
            optional_inputs=(*_CONTROL_NAMES, "ids", "scale"),
        )
        assert handler._input_name == "TEXT"
        assert handler._controls == {name: dtype for name, dtype, _ in _CONTROL_INPUTS}

    def test_all_string_inputs_optional_fails(self) -> None:
        with pytest.raises(ValueError, match="0 required TYPE_STRING input tensor"):
            _make_handler(
                inputs=[("A", _STRING), ("B", _STRING)], optional_inputs=("A", "B")
            )

    def test_no_bytes_input_fails(self) -> None:
        with pytest.raises(ValueError, match="TYPE_STRING input tensor"):
            _make_handler(inputs=[("tokens", TritonModelConfigPb.DataType.TYPE_INT64)])

    def test_ambiguous_fp32_output_without_override_fails(self) -> None:
        with pytest.raises(ValueError, match="TYPE_FP32 output tensor"):
            _make_handler(
                outputs=[
                    ("probs", TritonModelConfigPb.DataType.TYPE_FP32),
                    ("scores", TritonModelConfigPb.DataType.TYPE_FP32),
                ]
            )

    def test_no_fp32_output_fails(self) -> None:
        with pytest.raises(ValueError, match="TYPE_FP32 output tensor"):
            _make_handler(
                outputs=[("classes", TritonModelConfigPb.DataType.TYPE_INT32)]
            )

    def test_explicit_input_name_unknown_raises(self) -> None:
        with pytest.raises(ValueError, match="no TYPE_STRING input named 'MISSING'"):
            _make_handler(classify_input_name="MISSING")

    def test_explicit_input_name_wrong_dtype_raises(self) -> None:
        with pytest.raises(ValueError, match="no TYPE_STRING input named 'tokens'"):
            _make_handler(
                inputs=[
                    ("TEXT", TritonModelConfigPb.DataType.TYPE_STRING),
                    ("tokens", TritonModelConfigPb.DataType.TYPE_INT64),
                ],
                classify_input_name="tokens",
            )

    def test_explicit_output_name_unknown_raises(self) -> None:
        with pytest.raises(ValueError, match="no TYPE_FP32 output named 'MISSING'"):
            _make_handler(classify_output_name="MISSING")

    def test_explicit_output_name_wrong_dtype_raises(self) -> None:
        with pytest.raises(ValueError, match="no TYPE_FP32 output named 'classes'"):
            _make_handler(
                outputs=[
                    ("probs", TritonModelConfigPb.DataType.TYPE_FP32),
                    ("classes", TritonModelConfigPb.DataType.TYPE_INT32),
                ],
                classify_output_name="classes",
            )

    def test_batched_reads_parsed_proto_not_runtime_config(self) -> None:
        # Regression: the disk-fallback path in main.py._read_model_config
        # leaves model.config() empty; batching must still come from the
        # parsed protobuf so batchable classifiers get the [N, 1] shape.
        class _EmptyRuntimeMockModel(_MockModel):
            def config(self) -> dict[str, Any]:
                return {}

        config = _make_config_proto(
            inputs=[("TEXT", TritonModelConfigPb.DataType.TYPE_STRING)],
            outputs=[("probs", TritonModelConfigPb.DataType.TYPE_FP32)],
            max_batch_size=8,
        )
        model = _EmptyRuntimeMockModel([])
        handler = ClassifyWorkerHandler(
            server=MagicMock(),
            model=model,
            triton_model_config=config,
        )
        assert handler._batched is True

    def _config_with_input_dims(
        self, dims: list[int]
    ) -> "TritonModelConfigPb.ModelConfig":
        """Build a classify-shaped ModelConfig with explicit STRING input
        dims so dims-validation tests can probe shapes the shared fixture
        does not expose."""
        config = TritonModelConfigPb.ModelConfig(
            name="mock-classifier", max_batch_size=8
        )
        config.input.add(
            name="TEXT", data_type=TritonModelConfigPb.DataType.TYPE_STRING, dims=dims
        )
        config.output.add(
            name="probs", data_type=TritonModelConfigPb.DataType.TYPE_FP32, dims=[-1]
        )
        return config

    def test_rank_2_string_input_dims_rejected(self) -> None:
        # Model declares dims=[1, 1], so Triton expects request shape
        # [N, 1, 1]. The handler always sends [N, 1], so every request
        # would fail. Reject at startup.
        with pytest.raises(ValueError, match=r"dims=\[1, 1\]"):
            ClassifyWorkerHandler(
                server=MagicMock(),
                model=_MockModel([]),
                triton_model_config=self._config_with_input_dims([1, 1]),
            )

    def test_multi_string_per_item_dims_rejected(self) -> None:
        # dims=[2] means two strings per request item; the OpenAI classify
        # request only carries one string per item, so this layout cannot
        # be served.
        with pytest.raises(ValueError, match=r"dims=\[2\]"):
            ClassifyWorkerHandler(
                server=MagicMock(),
                model=_MockModel([]),
                triton_model_config=self._config_with_input_dims([2]),
            )


# ---------------------------------------------------------------------------
# Classify happy paths
# ---------------------------------------------------------------------------


class TestClassify:
    def test_single_text_input_returns_probs_and_label(self) -> None:
        probs = np.array([[0.1, 0.7, 0.2]], dtype=np.float32)
        owner = _FakeOwner({0: {0: "neutral", 1: "positive", 2: "negative"}})
        model, handler = _make_handler(
            responses=[
                types.SimpleNamespace(
                    outputs={"probs": _mock_fp32_tensor(probs, owner=owner)}
                )
            ]
        )

        responses = _run(handler, {"model": "clf", "input": "hello world"})

        assert len(responses) == 1
        response = responses[0]
        assert response["model"] == "clf"
        assert response["object"] == "list"
        assert response["usage"]["completion_tokens"] == 0
        assert len(response["data"]) == 1
        entry = response["data"][0]
        assert entry["index"] == 0
        assert entry["num_classes"] == 3
        assert entry["label"] == "positive"  # argmax(probs) == 1
        assert entry["probs"] == pytest.approx([0.1, 0.7, 0.2])

        assert model.last_request is not None
        arr = model.last_request.inputs["TEXT"]
        assert arr.shape == (1, 1)
        assert arr[0, 0] == b"hello world"

    def test_batch_text_input_preserves_order(self) -> None:
        probs = np.array(
            [
                [0.6, 0.4],
                [0.1, 0.9],
                [0.5, 0.5],
            ],
            dtype=np.float32,
        )
        owner = _FakeOwner({0: {0: "no", 1: "yes"}})
        model, handler = _make_handler(
            responses=[
                types.SimpleNamespace(
                    outputs={"probs": _mock_fp32_tensor(probs, owner=owner)}
                )
            ]
        )

        responses = _run(handler, {"input": ["a", "b", "c"]})

        response = responses[0]
        assert [entry["index"] for entry in response["data"]] == [0, 1, 2]
        assert [entry["label"] for entry in response["data"]] == ["no", "yes", "no"]
        arr = model.last_request.inputs["TEXT"]
        assert arr.shape == (3, 1)
        assert [arr[i, 0] for i in range(3)] == [b"a", b"b", b"c"]

    def test_missing_label_owner_yields_none(self) -> None:
        probs = np.array([[0.9, 0.1]], dtype=np.float32)
        model, handler = _make_handler(
            responses=[
                types.SimpleNamespace(
                    outputs={"probs": _mock_fp32_tensor(probs, owner=None)}
                )
            ]
        )

        responses = _run(handler, {"input": "hi"})
        assert responses[0]["data"][0]["label"] is None

    def test_unbatched_output_is_normalized(self) -> None:
        probs = np.array([0.2, 0.5, 0.3], dtype=np.float32)
        owner = _FakeOwner({0: {0: "x", 1: "y", 2: "z"}})
        model, handler = _make_handler(
            responses=[
                types.SimpleNamespace(
                    outputs={"probs": _mock_fp32_tensor(probs, owner=owner)}
                )
            ],
            max_batch_size=0,
        )

        responses = _run(handler, {"input": "single"})
        assert len(responses[0]["data"]) == 1
        assert responses[0]["data"][0]["num_classes"] == 3
        assert responses[0]["data"][0]["label"] == "y"
        arr = model.last_request.inputs["TEXT"]
        assert arr.shape == (1,)
        assert arr[0] == b"single"

    def test_request_id_flows_into_response_id(self) -> None:
        probs = np.array([[0.1, 0.9]], dtype=np.float32)
        _, handler = _make_handler(
            responses=[
                types.SimpleNamespace(outputs={"probs": _mock_fp32_tensor(probs)})
            ]
        )
        responses = _run(handler, {"input": "x", "request_id": "req-42"})
        assert responses[0]["id"] == "classify-req-42"

    def test_context_id_is_response_id_fallback(self) -> None:
        # When the client omits ``request_id``, the response id must fall
        # back to the runtime context id so concurrent responses stay
        # correlatable, matching the vLLM classify adapter.
        probs = np.array([[0.1, 0.9]], dtype=np.float32)
        _, handler = _make_handler(
            responses=[
                types.SimpleNamespace(outputs={"probs": _mock_fp32_tensor(probs)})
            ]
        )
        responses = _run(handler, {"input": "x"}, context=_FakeContext("ctx-99"))
        assert responses[0]["id"] == "classify-ctx-99"

    def test_output_shape_flattened_from_3d(self) -> None:
        # A Triton output configured with dims=[1, classes] arrives as
        # [batch, 1, classes]. The handler must flatten non-batch dims per
        # row instead of failing at the 2-tuple unpack.
        probs = np.array(
            [
                [[0.1, 0.7, 0.2]],
                [[0.5, 0.4, 0.1]],
            ],
            dtype=np.float32,
        )
        assert probs.ndim == 3
        _, handler = _make_handler(
            responses=[
                types.SimpleNamespace(outputs={"probs": _mock_fp32_tensor(probs)})
            ]
        )
        responses = _run(handler, {"input": ["a", "b"]})
        assert len(responses[0]["data"]) == 2
        assert responses[0]["data"][0]["num_classes"] == 3
        assert responses[0]["data"][0]["probs"] == pytest.approx([0.1, 0.7, 0.2])
        assert responses[0]["data"][1]["probs"] == pytest.approx([0.5, 0.4, 0.1])

    def test_row_count_mismatch_raises(self) -> None:
        # 3 inputs sent, but the model only returns 2 rows (a misconfigured
        # ensemble, an unbatched model asked to batch, or a wrong output shape).
        # The handler must not silently return a truncated classify response;
        # it must raise so the misconfiguration is visible.
        probs = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.float32)
        _, handler = _make_handler(
            responses=[
                types.SimpleNamespace(outputs={"probs": _mock_fp32_tensor(probs)})
            ]
        )
        with pytest.raises(RuntimeError, match="expected one row per input"):
            _run(handler, {"input": ["a", "b", "c"]})

    def test_unbatched_rank_2_output_flattens_to_single_row(self) -> None:
        # Unbatched model with dims=[2, 2] returns shape (2, 2), four
        # class scores for one input. Rank alone would read this as two
        # rows and trip the row-count check; the handler must branch on
        # the batching contract and flatten to a single row.
        probs = np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32)
        _, handler = _make_handler(
            responses=[
                types.SimpleNamespace(outputs={"probs": _mock_fp32_tensor(probs)})
            ],
            max_batch_size=0,
        )
        responses = _run(handler, {"input": "single"})
        assert len(responses[0]["data"]) == 1
        entry = responses[0]["data"][0]
        assert entry["num_classes"] == 4
        assert entry["probs"] == pytest.approx([0.1, 0.2, 0.3, 0.4])

    def test_batched_declared_but_rank_1_output_raises(self) -> None:
        # A model with max_batch_size>0 must always return a leading
        # batch axis. A rank-1 response is a contract violation and must
        # raise loudly rather than be silently reshaped as one row.
        probs = np.array([0.1, 0.2, 0.3], dtype=np.float32)
        _, handler = _make_handler(
            responses=[
                types.SimpleNamespace(outputs={"probs": _mock_fp32_tensor(probs)})
            ]
        )
        with pytest.raises(RuntimeError, match="expected a leading batch axis"):
            _run(handler, {"input": "x"})

    def test_unbatched_rejects_multiple_prompts(self) -> None:
        # Unbatched models cannot serve more than one prompt per request;
        # the handler must reject the shape mismatch at the front door
        # instead of letting Triton emit an opaque infer-time error.
        _, handler = _make_handler(max_batch_size=0)
        with pytest.raises(ValueError, match="received 2 prompts"):
            _run(handler, {"input": ["a", "b"]})

    def test_batch_larger_than_max_batch_size_rejected(self) -> None:
        # A batchable model with max_batch_size=2 receiving 3 prompts must
        # 400 at the handler; otherwise Triton returns a shape-mismatch
        # server error for the [3, 1] tensor.
        _, handler = _make_handler(max_batch_size=2)
        with pytest.raises(ValueError, match="accepts at most 2 prompts"):
            _run(handler, {"input": ["a", "b", "c"]})


# ---------------------------------------------------------------------------
# Dispatch & validation
# ---------------------------------------------------------------------------


class TestValidation:
    def _handler(self) -> ClassifyWorkerHandler:
        _, handler = _make_handler()
        return handler

    def test_pooling_request_rejected_until_supported(self) -> None:
        handler = self._handler()
        with pytest.raises(ValueError, match="does not yet serve /v1/pooling"):
            _run(handler, {"input": "x", "encoding_format": "float"})

    def test_missing_input_field(self) -> None:
        with pytest.raises(ValueError, match="missing required 'input'"):
            _run(self._handler(), {"model": "clf"})

    def test_empty_string_input(self) -> None:
        with pytest.raises(ValueError, match="empty string"):
            _run(self._handler(), {"input": ""})

    def test_empty_list_input(self) -> None:
        with pytest.raises(ValueError, match="empty list"):
            _run(self._handler(), {"input": []})

    def test_list_with_empty_string_input(self) -> None:
        with pytest.raises(ValueError, match="empty strings"):
            _run(self._handler(), {"input": ["a", ""]})

    def test_token_id_input_rejected(self) -> None:
        with pytest.raises(ValueError, match="does not yet accept token-ID"):
            _run(self._handler(), {"input": [1, 2, 3]})

    def test_token_batch_input_rejected(self) -> None:
        with pytest.raises(ValueError, match="does not yet accept token-ID"):
            _run(self._handler(), {"input": [[1, 2], [3, 4]]})

    def test_unsupported_input_type(self) -> None:
        with pytest.raises(ValueError, match="unsupported type"):
            _run(self._handler(), {"input": 42})

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("use_activation", False),
            ("use_activation", True),
            ("add_special_tokens", False),
            ("add_special_tokens", True),
            ("truncate_prompt_tokens", 128),
            ("truncation_side", "left"),
            ("mm_processor_kwargs", {"do_resize": False}),
            ("cache_salt", "salt"),
            ("priority", -2),
        ],
    )
    def test_undeclared_control_rejected(self, field: str, value: Any) -> None:
        # Silently dropping a control the model does not declare would let a
        # client send ``truncate_prompt_tokens=128`` and get a full-length
        # classification back. Reject with 400 (ValueError ->
        # BackendError::InvalidArgument in the Rust binding) before inference.
        model, handler = _make_handler()
        with pytest.raises(ValueError, match=f"does not accept '{field}'"):
            _run(handler, {"input": "x", field: value})
        assert model.last_request is None

    def test_pooling_request_rejected_before_controls(self) -> None:
        with pytest.raises(ValueError, match="does not yet serve /v1/pooling"):
            _run(
                self._handler(),
                {"input": "x", "encoding_format": "float", "cache_salt": "s"},
            )

    def test_unset_default_and_unknown_fields_send_no_control(self) -> None:
        # null means unset; priority is always on the wire with default 0;
        # a field this worker does not know is ignored, not rejected.
        probs = np.array([[0.5, 0.5]], dtype=np.float32)
        for req in [
            {"input": "x", "use_activation": None, "priority": 0},
            {"input": "x"},
            {"input": "x", "some_future_field": 1},
        ]:
            model, handler = _make_handler(
                inputs=[("TEXT", _STRING, [1]), *_CONTROL_INPUTS],
                optional_inputs=_CONTROL_NAMES,
                responses=[
                    types.SimpleNamespace(outputs={"probs": _mock_fp32_tensor(probs)})
                ],
            )
            assert len(_run(handler, req)[0]["data"]) == 1
            assert list(model.last_request.inputs) == ["TEXT"]

    @pytest.mark.parametrize("max_batch_size", [8, 0])
    def test_sends_each_set_control_as_a_typed_tensor_per_prompt(
        self, max_batch_size: int
    ) -> None:
        prompts = ["a", "b"] if max_batch_size else ["a"]
        probs = np.full((len(prompts), 2), 0.5, dtype=np.float32)
        model, handler = _make_handler(
            inputs=[("TEXT", _STRING, [1]), *_CONTROL_INPUTS],
            optional_inputs=_CONTROL_NAMES,
            max_batch_size=max_batch_size,
            responses=[
                types.SimpleNamespace(outputs={"probs": _mock_fp32_tensor(probs)})
            ],
        )
        _run(
            handler,
            {
                "input": prompts,
                "use_activation": False,
                "add_special_tokens": True,
                "truncate_prompt_tokens": 128,
                "truncation_side": "left",
                "mm_processor_kwargs": {"do_resize": False, "size": [1, 2]},
                "cache_salt": "salt",
                "priority": -2,
            },
        )
        inputs = model.last_request.inputs
        shape = (len(prompts), 1) if max_batch_size else (1,)
        expected = {
            "use_activation": (np.bool_, False),
            "add_special_tokens": (np.bool_, True),
            "truncate_prompt_tokens": (np.int64, 128),
            "truncation_side": (np.object_, b"left"),
            "mm_processor_kwargs": (np.object_, b'{"do_resize":false,"size":[1,2]}'),
            "cache_salt": (np.object_, b"salt"),
            "priority": (np.int32, -2),
        }
        assert set(inputs) == {"TEXT", *expected}
        for name, (dtype, value) in expected.items():
            arr = inputs[name]
            assert arr.shape == shape, name
            assert arr.dtype == dtype, name
            assert all(element == value for element in arr.reshape(-1)), name

    @pytest.mark.parametrize(
        ("dtype", "value", "np_dtype"),
        [
            (_DT.TYPE_INT8, -128, np.int8),
            (_DT.TYPE_INT16, 32767, np.int16),
            (_DT.TYPE_UINT8, 255, np.uint8),
            (_DT.TYPE_UINT16, 65535, np.uint16),
            (_DT.TYPE_UINT32, 4294967295, np.uint32),
            (_DT.TYPE_UINT64, 2**64 - 1, np.uint64),
            (_DT.TYPE_FP32, 3, np.float32),
            (_DT.TYPE_FP32, 0.5, np.float32),
            (_DT.TYPE_FP64, 0.25, np.float64),
        ],
    )
    def test_numeric_control_types(self, dtype: int, value: Any, np_dtype) -> None:
        probs = np.array([[0.5, 0.5]], dtype=np.float32)
        model, handler = _make_handler(
            inputs=[("TEXT", _STRING, [1]), ("truncate_prompt_tokens", dtype, [1])],
            optional_inputs=("truncate_prompt_tokens",),
            responses=[
                types.SimpleNamespace(outputs={"probs": _mock_fp32_tensor(probs)})
            ],
        )
        _run(handler, {"input": "x", "truncate_prompt_tokens": value})
        arr = model.last_request.inputs["truncate_prompt_tokens"]
        assert arr.dtype == np_dtype
        assert arr.shape == (1, 1)
        assert arr[0, 0] == value

    @pytest.mark.parametrize(
        ("dtype", "value", "reason"),
        [
            (_DT.TYPE_INT8, 128, "an integer out of TYPE_INT8 range"),
            (_DT.TYPE_UINT8, -1, "an integer out of TYPE_UINT8 range"),
            (_DT.TYPE_INT64, 2**63, "an integer out of TYPE_INT64 range"),
            (_DT.TYPE_FP32, 1e39, "a number out of TYPE_FP32 range"),
            (_DT.TYPE_INT64, 5.0, "a number"),
            (_DT.TYPE_INT64, True, "a boolean"),
            (_DT.TYPE_FP64, False, "a boolean"),
            (_DT.TYPE_INT64, "5", "a string"),
            (_DT.TYPE_BOOL, 1, "an integer"),
            (_DT.TYPE_STRING, 7, "an integer"),
            (_DT.TYPE_STRING, True, "a boolean"),
        ],
    )
    def test_control_value_that_does_not_fit_rejected(
        self, dtype: int, value: Any, reason: str
    ) -> None:
        model, handler = _make_handler(
            inputs=[("TEXT", _STRING, [1]), ("truncate_prompt_tokens", dtype, [1])],
            optional_inputs=("truncate_prompt_tokens",),
        )
        type_name = TritonModelConfigPb.DataType.Name(dtype)
        with pytest.raises(ValueError) as excinfo:
            _run(handler, {"input": "x", "truncate_prompt_tokens": value})
        assert (
            f"declares input 'truncate_prompt_tokens' as {type_name}, which cannot "
            f"hold 'truncate_prompt_tokens' ({reason})"
        ) in str(excinfo.value)
        assert model.last_request is None


class TestHealthProbe:
    def test_probe_short_circuits_before_inference(self) -> None:
        from dynamo.health_check import HEALTH_CHECK_KEY

        _, handler = _make_handler()
        responses = _run(handler, {HEALTH_CHECK_KEY: True, "model": "clf"})
        assert len(responses) == 1
        response = responses[0]
        assert response["object"] == "list"
        assert response["data"] == []
        assert response["usage"]["prompt_tokens"] == 0
