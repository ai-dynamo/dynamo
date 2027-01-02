# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Focused tests for cancellation response validation."""

from collections.abc import Iterator
from types import SimpleNamespace

import pytest
import requests

from tests.fault_tolerance.cancellation import utils as cancellation_utils
from tests.fault_tolerance.cancellation.utils import (
    CancellableRequest,
    poll_for_pattern,
    read_streaming_responses,
)

pytestmark = [
    pytest.mark.parallel,
    pytest.mark.gpu_0,
    pytest.mark.unit,
    pytest.mark.pre_merge,
]


class _StreamingResponse:
    """Minimal response surface consumed by read_streaming_responses()."""

    status_code = 200

    def __init__(self, *lines: bytes):
        self._lines = lines
        self.stream_closed = False

    def iter_lines(self) -> Iterator[bytes]:
        try:
            yield from self._lines
        finally:
            # urllib3 closes the connection at this point.
            self.stream_closed = True

    def close(self) -> None:
        pass


def _request_with_stream(*lines: bytes) -> CancellableRequest:
    request = CancellableRequest()
    request.response = _StreamingResponse(*lines)
    request._response_ready.set()
    return request


def test_completion_wait_preserves_response_readiness(monkeypatch):
    request = CancellableRequest()
    response = object()
    monkeypatch.setattr(request.session, "post", lambda *args, **kwargs: response)

    with pytest.raises(requests.exceptions.Timeout):
        request.get_response(timeout=0)

    request.post("http://unused")
    request.wait(timeout_s=1)

    assert request.get_response(timeout=0) is response


def test_drained_stream_can_require_generated_content():
    """Role and terminal metadata alone must not prove worker health."""
    request = _request_with_stream(
        b'data: {"choices":[{"delta":{"role":"assistant"},"finish_reason":null}]}',
        b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}',
        b"data: [DONE]",
    )

    with pytest.raises(pytest.fail.Exception, match="without generated content"):
        read_streaming_responses(
            request,
            expected_count=1,
            drain=True,
            require_content=True,
        )


def test_drained_stream_accepts_generated_content():
    """A generated text fragment plus terminal metadata proves worker health."""
    request = _request_with_stream(
        b'data: {"choices":[{"delta":{"content":"healthy"},"finish_reason":null}]}',
        b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}',
        b"data: [DONE]",
    )

    read_streaming_responses(
        request,
        expected_count=1,
        drain=True,
        require_content=True,
    )


def _event(content: str) -> bytes:
    return (
        b'data: {"choices":[{"delta":{"content":"'
        + content.encode()
        + b'"},"finish_reason":null}]}'
    )


def test_partial_read_keeps_stream_open_until_cancel():
    """Returning after expected_count must not disconnect the request."""
    request = _request_with_stream(_event("a"), _event("b"), b"data: [DONE]")
    response = request.response

    read_streaming_responses(request, expected_count=1)
    assert not response.stream_closed

    # A second read continues the same stream instead of restarting it.
    read_streaming_responses(request, expected_count=1)
    assert not response.stream_closed

    request.cancel()
    assert response.stream_closed


@pytest.mark.timeout(10)
def test_poll_for_pattern_resumes_after_matched_line(tmp_path):
    """A later line from the same read stays visible to the next poll."""
    log_path = tmp_path / "worker.log"
    log_path.write_text("New SGLang Request ID: x\nAborted Request ID: y\n")
    process = SimpleNamespace(log_path=str(log_path))

    request_id, offset = poll_for_pattern(
        process, "New SGLang Request ID: ", match_type="contains", max_wait_ms=50
    )
    assert request_id == "x"

    aborted_id, _ = poll_for_pattern(
        process,
        "Aborted Request ID: ",
        log_offset=offset,
        match_type="contains",
        max_wait_ms=50,
    )
    assert aborted_id == "y"


@pytest.mark.timeout(10)
def test_poll_for_pattern_waits_for_complete_line(monkeypatch):
    """A half-written line is not matched until its newline arrives."""
    snapshots = ["New Request ID: abc", "New Request ID: abcdef\n"]
    reads = 0

    def read_snapshot(_log_path: str) -> str:
        nonlocal reads
        reads += 1
        return snapshots[min(reads, len(snapshots)) - 1]

    monkeypatch.setattr(cancellation_utils, "read_log_content", read_snapshot)
    monkeypatch.setattr(cancellation_utils.time, "sleep", lambda _seconds: None)

    request_id, offset = poll_for_pattern(
        SimpleNamespace(log_path="worker.log"),
        "New Request ID: ",
        match_type="contains",
        max_wait_ms=50,
    )

    assert reads == 2
    assert request_id == "abcdef"
    assert offset == len(snapshots[1])
