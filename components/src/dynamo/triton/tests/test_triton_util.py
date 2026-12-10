# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for dynamo.triton.util: endpoint slugification, dtype mapping,
and Dynamo <-> NumPy tensor conversion helpers."""

import re

import ml_dtypes
import numpy as np
import pytest

from dynamo.triton.util import (
    DYNAMO_TO_TRITON_DTYPE,
    TRITON_TO_DYNAMO_DTYPE,
    dynamo_tensor_to_numpy,
    endpoint_slug,
    numpy_to_dynamo_values,
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.triton,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]


# --- endpoint_slug ---------------------------------------------------------


@pytest.mark.parametrize(
    ("model_name", "expected_prefix", "distinct_from"),
    [
        ("My.Model/With Spaces,commas", "my_model_with_spaces_commas", None),
        ("MyModel", "mymodel", None),
        ("nop_TYPE_BOOL_-1,-1", "nop_type_bool_-1_-1", None),
        ("abc-123_XYZ", "abc-123_xyz", None),
        ("identity", "identity", "Identity"),
        ("nop_-1_-1", "nop_-1_-1", "nop_-1_-1_-1"),
    ],
)
def test_endpoint_slug(
    model_name: str, expected_prefix: str, distinct_from: str | None
):
    """Slugs use only [a-z0-9_-], end in an 8-char hex sha256 suffix, are
    deterministic, and avoid prefix/case collisions across distinct names."""
    slug = endpoint_slug(model_name)
    assert re.fullmatch(r"[a-z0-9_-]+", slug), slug
    assert endpoint_slug(model_name) == slug

    prefix, _, suffix = slug.rpartition("_")
    assert prefix == expected_prefix
    assert re.fullmatch(r"[0-9a-f]{8}", suffix), suffix

    if distinct_from is not None:
        other = endpoint_slug(distinct_from)
        assert slug != other
        assert not slug.startswith(other) and not other.startswith(slug)


# --- dtype maps ------------------------------------------------------------


def test_dtype_maps_cover_supported_types_and_are_inverses():
    """TRITON_TO_DYNAMO_DTYPE covers all supported dtypes and DYNAMO_TO_TRITON_DTYPE is its exact inverse."""
    expected = {
        "BOOL",
        "UINT8",
        "UINT16",
        "UINT32",
        "UINT64",
        "INT8",
        "INT16",
        "INT32",
        "INT64",
        "FP16",
        "BF16",
        "FP32",
        "FP64",
        "BYTES",
    }
    assert set(TRITON_TO_DYNAMO_DTYPE) == expected
    assert DYNAMO_TO_TRITON_DTYPE == {v: k for k, v in TRITON_TO_DYNAMO_DTYPE.items()}


# --- dynamo_tensor_to_numpy & numpy_to_dynamo_values -----------------------


def _tensor(name: str, data_type: str, shape: list[int], values: list) -> dict:
    return {
        "metadata": {"name": name, "shape": shape, "data_type": data_type},
        "data": {"data_type": data_type, "values": values},
    }


# The Rust `half::f16` / `half::bf16` types serialize as their u16 bit
# patterns, so half-precision values arrive as ints that must be reinterpreted.
_HALF_DECODED = (1.5, -2.25, 3.125, -4.0)


@pytest.mark.parametrize(
    ("data_type", "shape", "values", "expected"),
    [
        ("Int32", [3], [1, 2, 3], np.array([1, 2, 3], np.int32)),
        (
            "Float32",
            [2, 2],
            [1.0, 2.0, 3.0, 4.0],
            np.array([[1.0, 2.0], [3.0, 4.0]], np.float32),
        ),
        (
            "Float16",
            [2, 2],
            [0x3E00, 0xC080, 0x4240, 0xC400],
            np.array(_HALF_DECODED, np.float16).reshape(2, 2),
        ),
        (
            "BFloat16",
            [2, 2],
            [0x3FC0, 0xC010, 0x4048, 0xC080],
            np.array(_HALF_DECODED, ml_dtypes.bfloat16).reshape(2, 2),
        ),
        ("Bytes", [1], [list(b"hello")], np.array([b"hello"], dtype=object)),
        (
            "Bytes",
            [2],
            [list(b"a"), list(b"bb")],
            np.array([b"a", b"bb"], dtype=object),
        ),
    ],
)
def test_dynamo_tensor_to_numpy(data_type, shape, values, expected):
    arr = dynamo_tensor_to_numpy(_tensor("IN", data_type, shape, values))
    assert arr.dtype == expected.dtype
    assert arr.shape == expected.shape
    if expected.dtype == object:
        assert arr.tolist() == expected.tolist()
    else:
        np.testing.assert_array_equal(arr, expected)


def test_dynamo_tensor_to_numpy_rejects_unknown_dtype():
    """An unrecognized dtype string surfaces as ValueError, not a NumPy crash."""
    with pytest.raises(ValueError, match="Unsupported tensor data type"):
        dynamo_tensor_to_numpy(_tensor("IN", "NotADtype", [1], [0]))


@pytest.mark.parametrize(
    ("arr", "data_type", "expected"),
    [
        (np.array([[1, 2], [3, 4]], np.int32), "Int32", [1, 2, 3, 4]),
        (np.array([1.5, 2.5], np.float32), "Float32", [1.5, 2.5]),
        (np.array([b"hi", b"bye"], dtype=object), "Bytes", [list(b"hi"), list(b"bye")]),
        (np.array([[b"a"], [b"b"]], dtype=object), "Bytes", [list(b"a"), list(b"b")]),
    ],
)
def test_numpy_to_dynamo_values(arr, data_type, expected):
    assert numpy_to_dynamo_values(arr, data_type) == expected
