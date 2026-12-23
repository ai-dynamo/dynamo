# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for dynamo.common.utils.nvext."""

import pytest

from dynamo.common.utils.nvext import nvext_extra_field_requested

pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]

FIELD = "stop_reason"


@pytest.mark.parametrize(
    ("request_body", "raw_only", "raw_or_preprocessed"),
    [
        ({"nvext": {"extra_fields": [FIELD]}}, True, True),
        ({"extra_args": {"nvext": {"extra_fields": [FIELD]}}}, False, True),
        (
            {
                "nvext": {"extra_fields": ["engine_data"]},
                "extra_args": {"nvext": {"extra_fields": [FIELD]}},
            },
            False,
            True,
        ),
        (
            {
                "nvext": {"extra_fields": [FIELD]},
                "extra_args": {"nvext": {"extra_fields": [FIELD]}},
            },
            True,
            True,
        ),
        ({}, False, False),
        ({"nvext": {}}, False, False),
        ({"nvext": None, "extra_args": None}, False, False),
        ({"nvext": [FIELD]}, False, False),
        ({"extra_args": [{"nvext": {"extra_fields": [FIELD]}}]}, False, False),
        ({"extra_args": {"nvext": [FIELD]}}, False, False),
        ({"nvext": {"extra_fields": FIELD}}, False, False),
        ({"nvext": {"extra_fields": (FIELD,)}}, False, False),
        ({"extra_args": {"nvext": {"extra_fields": FIELD}}}, False, False),
        ({"nvext": {"extra_fields": ["engine_data"]}}, False, False),
        ({"extra_args": {"nvext": {"extra_fields": ["engine_data"]}}}, False, False),
    ],
    ids=[
        "raw",
        "preprocessed",
        "field-only-in-preprocessed",
        "both",
        "neither",
        "empty-nvext",
        "none-values",
        "non-dict-nvext",
        "non-dict-extra-args",
        "non-dict-preprocessed-nvext",
        "string-extra-fields",
        "tuple-extra-fields",
        "string-preprocessed-extra-fields",
        "other-field-raw",
        "other-field-preprocessed",
    ],
)
def test_nvext_extra_field_requested(request_body, raw_only, raw_or_preprocessed):
    assert (
        nvext_extra_field_requested(request_body, FIELD, include_preprocessed=False)
        is raw_only
    )
    assert (
        nvext_extra_field_requested(request_body, FIELD, include_preprocessed=True)
        is raw_or_preprocessed
    )


def test_include_preprocessed_has_no_default():
    with pytest.raises(TypeError):
        nvext_extra_field_requested({}, FIELD)  # type: ignore[call-arg]
