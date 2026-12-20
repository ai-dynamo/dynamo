# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""`BackendProtocol` is the Python exception for `backend.protocol`: a request or first
frame that breaks the expected protocol, such as a speculative-decoding block at an
unknown version."""

import pytest

from dynamo import llm
from dynamo.llm import exceptions

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.parallel,
    pytest.mark.pre_merge,
    pytest.mark.unit,
]


def test_backend_protocol_is_a_distinct_dynamo_exception():
    assert llm.BackendProtocol is exceptions.BackendProtocol
    assert issubclass(exceptions.BackendProtocol, exceptions.DynamoException)
    # Its own class, so the generic DynamoException mapping (`backend.unknown`) does
    # not catch it first.
    for other in (
        exceptions.InvalidArgument,
        exceptions.Disconnected,
        exceptions.StreamIncomplete,
        exceptions.WorkerOverloaded,
        exceptions.Unknown,
    ):
        assert not issubclass(exceptions.BackendProtocol, other)
    with pytest.raises(exceptions.DynamoException, match="unknown version 9"):
        raise exceptions.BackendProtocol("disagg_spec_decode: unknown version 9")
