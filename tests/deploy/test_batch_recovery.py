# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU checks for accepted-job collection without submission or cancellation."""

import contextlib
import http.client
import importlib.util
import io
import json
import stat
from pathlib import Path
from unittest.mock import Mock

import pytest

pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]

EXAMPLE = (
    Path(__file__).parents[2] / "examples/deployments/batch-gateway/run_example.py"
)
SPEC = importlib.util.spec_from_file_location("batch_recovery_example", EXAMPLE)
RECOVERY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RECOVERY)


@pytest.fixture
def client(monkeypatch):
    instance = RECOVERY.BatchClient("http://batch.invalid", "tenant", 10)
    instance.transport = Mock()
    monkeypatch.setattr(
        instance,
        "_open",
        lambda *args, **kwargs: http_response(instance.transport(*args, **kwargs)),
    )
    return instance


def batch(status="completed", **fields):
    return {"id": "batch-123", "status": status, **fields}


def test_completed_job_collects_raw_files_using_only_get(client, tmp_path):
    job = batch(output_file_id="file-output", error_file_id="file-errors")
    client.transport.side_effect = [json.dumps(job).encode(), b"output\n", b"error\n"]
    destination = tmp_path / "recovery"

    assert RECOVERY.recover_batch(client, "batch-123", destination, False) == 0

    assert json.loads((destination / "status.json").read_text()) == job
    assert (destination / "output.jsonl").read_bytes() == b"output\n"
    assert (destination / "errors.jsonl").read_bytes() == b"error\n"
    assert [
        (call.args[0], call.args[1]) for call in client.transport.call_args_list
    ] == [
        ("GET", "/v1/batches/batch-123"),
        ("GET", "/v1/files/file-output/content"),
        ("GET", "/v1/files/file-errors/content"),
    ]
    assert stat.S_IMODE(destination.stat().st_mode) == 0o700
    assert all(
        stat.S_IMODE(path.stat().st_mode) == 0o600 for path in destination.iterdir()
    )


@pytest.mark.parametrize(
    "status, expected",
    [("in_progress", 3), ("failed", 2), ("expired", 2), ("cancelled", 2)],
)
def test_pending_and_failed_jobs_retain_status(client, tmp_path, status, expected):
    job = batch(status, errors=None)
    client.transport.return_value = json.dumps(job).encode()
    destination = tmp_path / "recovery"
    assert RECOVERY.recover_batch(client, "batch-123", destination, False) == expected
    assert json.loads((destination / "status.json").read_text()) == job
    assert client.transport.call_count == 1


def test_failed_job_retains_partial_output_and_errors(client, tmp_path):
    client.transport.side_effect = [
        json.dumps(
            batch("failed", output_file_id="partial", error_file_id="failures")
        ).encode(),
        b'{"custom_id":"page-1"}\n',
        b'{"custom_id":"page-2","error":"failed"}\n',
    ]
    destination = tmp_path / "recovery"
    assert RECOVERY.recover_batch(client, "batch-123", destination, False) == 2
    assert (destination / "output.jsonl").exists()
    assert (destination / "errors.jsonl").exists()


def test_existing_directory_is_untouched(client, tmp_path):
    sentinel = tmp_path / "keep"
    sentinel.write_text("original")
    with pytest.raises(FileExistsError):
        RECOVERY.recover_batch(client, "batch-123", tmp_path, False)
    assert sentinel.read_text() == "original"
    client.transport.assert_not_called()


@pytest.mark.parametrize(
    "identifier", ["../other", "a/b", "a?b", "a#b", "%2f", "", "a\nb", ".."]
)
def test_invalid_job_identifier_makes_no_request(client, tmp_path, identifier):
    destination = tmp_path / "recovery"
    with pytest.raises(ValueError):
        RECOVERY.recover_batch(client, identifier, destination, False)
    client.transport.assert_not_called()
    assert not destination.exists()


def test_invalid_file_identifier_retains_status_without_request(client, tmp_path):
    job = batch(output_file_id="../secret")
    client.transport.return_value = json.dumps(job).encode()
    destination = tmp_path / "recovery"
    assert RECOVERY.recover_batch(client, "batch-123", destination, False) == 1
    assert json.loads((destination / "status.json").read_text()) == job
    assert (destination / "collection-errors.json").exists()
    assert client.transport.call_count == 1


def test_download_failure_does_not_discard_status_or_other_file(client, tmp_path):
    job = batch("failed", output_file_id="output", error_file_id="errors")
    client.transport.side_effect = [
        json.dumps(job).encode(),
        RuntimeError("HTTP 503"),
        b"diagnostics\n",
    ]
    destination = tmp_path / "recovery"
    assert RECOVERY.recover_batch(client, "batch-123", destination, False) == 1
    assert json.loads((destination / "status.json").read_text()) == job
    assert (destination / "errors.jsonl").read_bytes() == b"diagnostics\n"
    assert "HTTP 503" in (destination / "collection-errors.json").read_text()


def test_wait_timeout_keeps_latest_status(client, tmp_path, monkeypatch):
    job = batch("in_progress")
    client.transport.return_value = json.dumps(job).encode()
    monkeypatch.setattr(RECOVERY.time, "monotonic", Mock(side_effect=[0, 1, 11, 11]))
    monkeypatch.setattr(RECOVERY.time, "sleep", Mock())
    destination = tmp_path / "recovery"
    assert RECOVERY.recover_batch(client, "batch-123", destination, True) == 1
    assert json.loads((destination / "status.json").read_text()) == job
    assert "Timed out" in (destination / "collection-errors.json").read_text()
    assert client.transport.call_args.kwargs["timeout_seconds"] == 9


def test_wait_collects_completed_job(client, tmp_path, monkeypatch):
    client.transport.side_effect = [
        json.dumps(batch("in_progress")).encode(),
        json.dumps(batch()).encode(),
    ]
    monkeypatch.setattr(RECOVERY.time, "sleep", Mock())
    destination = tmp_path / "recovery"
    assert RECOVERY.recover_batch(client, "batch-123", destination, True) == 0
    assert (
        json.loads((destination / "status.json").read_text())["status"] == "completed"
    )
    assert all(call.args[0] == "GET" for call in client.transport.call_args_list)


def test_mismatched_job_does_not_download_files(client, tmp_path):
    client.transport.return_value = json.dumps(
        {"id": "another-job", "status": "completed", "output_file_id": "private-file"}
    ).encode()
    destination = tmp_path / "recovery"
    assert RECOVERY.recover_batch(client, "batch-123", destination, False) == 1
    assert client.transport.call_count == 1


def test_accepted_job_identifier_is_printed_before_polling(client, capsys):
    client.transport.return_value = b'{"id":"batch-123"}'
    assert client.create_batch("input") == "batch-123"
    assert "accepted batch batch-123" in capsys.readouterr().out


def test_later_mismatched_job_does_not_download_files(client, tmp_path, monkeypatch):
    client.transport.side_effect = [
        json.dumps(batch("in_progress")).encode(),
        json.dumps(
            {"id": "other", "status": "completed", "output_file_id": "private"}
        ).encode(),
    ]
    monkeypatch.setattr(RECOVERY.time, "sleep", Mock())
    destination = tmp_path / "recovery"
    assert RECOVERY.recover_batch(client, "batch-123", destination, True) == 1
    assert client.transport.call_count == 2


@pytest.mark.parametrize("status", [[], {}, None, "unknown"])
def test_invalid_state_retains_diagnostics(client, tmp_path, status):
    client.transport.return_value = json.dumps(batch(status)).encode()
    destination = tmp_path / "recovery"
    assert RECOVERY.recover_batch(client, "batch-123", destination, False) == 1
    assert (destination / "status.json").exists()
    assert (destination / "collection-errors.json").exists()


def test_artifact_get_uses_remaining_deadline(client, tmp_path, monkeypatch):
    client.transport.side_effect = [
        json.dumps(batch(output_file_id="output")).encode(),
        b"data",
    ]
    monkeypatch.setattr(RECOVERY.time, "monotonic", Mock(side_effect=[0, 1, 8]))
    assert (
        RECOVERY.recover_batch(client, "batch-123", tmp_path / "recovery", False) == 0
    )
    assert client.transport.call_args.kwargs["timeout_seconds"] == 2


def test_expired_deadline_does_not_start_artifact_get(client, tmp_path, monkeypatch):
    client.transport.return_value = json.dumps(batch(output_file_id="output")).encode()
    monkeypatch.setattr(RECOVERY.time, "monotonic", Mock(side_effect=[0, 1, 11]))
    destination = tmp_path / "recovery"
    assert RECOVERY.recover_batch(client, "batch-123", destination, False) == 1
    assert client.transport.call_count == 1
    assert (destination / "status.json").exists()


def test_recovery_refuses_redirects(client, tmp_path):
    client.transport.return_value = json.dumps(batch()).encode()
    RECOVERY.recover_batch(client, "batch-123", tmp_path / "recovery", False)
    assert client.follow_redirects is False
    assert (
        RECOVERY.NoRedirect().redirect_request(
            None, None, 302, "Found", {}, "https://other.invalid"
        )
        is None
    )


@pytest.mark.parametrize(
    "extra_args", [[], ["--output-dir", "unused"], ["--wait"], ["--success-only"]]
)
def test_empty_cli_job_id_never_starts_submission(monkeypatch, extra_args):
    factory = Mock()
    monkeypatch.setattr(RECOVERY, "BatchClient", factory)
    monkeypatch.setattr(
        RECOVERY.sys, "argv", [str(EXAMPLE), "--job-id", "", *extra_args]
    )

    with pytest.raises(SystemExit) as error:
        RECOVERY.main()

    assert error.value.code == 2
    factory.assert_not_called()


def test_absent_job_id_preserves_normal_submission(monkeypatch):
    factory = Mock()
    validate = Mock()
    monkeypatch.setattr(RECOVERY, "BatchClient", factory)
    monkeypatch.setattr(RECOVERY, "validate_success", validate)
    monkeypatch.setattr(RECOVERY.sys, "argv", [str(EXAMPLE), "--success-only"])

    assert RECOVERY.main() == 0

    factory.assert_called_once()
    validate.assert_called_once_with(
        factory.return_value, EXAMPLE.with_name("batch-input.jsonl"), "Qwen/Qwen3-0.6B"
    )


def http_response(body, *, missing_bytes=0, headers=None):
    if headers is None:
        headers = f"Content-Length: {len(body) + missing_bytes}\r\n".encode()
    raw = b"HTTP/1.1 200 OK\r\n" + headers + b"\r\n" + body
    connection = Mock()
    connection.makefile.return_value = io.BytesIO(raw)
    response = http.client.HTTPResponse(connection)
    response.begin()
    return response


@pytest.mark.parametrize("truncated_file", ["output", "errors"])
def test_truncated_download_preserves_status_and_other_file(
    tmp_path, monkeypatch, truncated_file
):
    job = batch("failed", output_file_id="output", error_file_id="errors")
    opener = Mock()
    opener.open.side_effect = [
        http_response(json.dumps(job).encode()),
        http_response(
            b"output data", missing_bytes=5 if truncated_file == "output" else 0
        ),
        http_response(
            b"error data", missing_bytes=5 if truncated_file == "errors" else 0
        ),
    ]
    monkeypatch.setattr(
        RECOVERY.urllib.request, "build_opener", Mock(return_value=opener)
    )
    instance = RECOVERY.BatchClient("http://batch.invalid", "tenant", 10)
    destination = tmp_path / "recovery"

    assert RECOVERY.recover_batch(instance, "batch-123", destination, False) == 1

    assert json.loads((destination / "status.json").read_text()) == job
    other_file = "errors" if truncated_file == "output" else "output"
    expected = b"error data" if other_file == "errors" else b"output data"
    assert (destination / f"{other_file}.jsonl").read_bytes() == expected
    assert not (destination / f"{truncated_file}.jsonl").exists()
    assert "IncompleteRead" in (destination / "collection-errors.json").read_text()
    assert [call.args[0].get_method() for call in opener.open.call_args_list] == [
        "GET",
        "GET",
        "GET",
    ]


@pytest.mark.parametrize("has_saved_status", [False, True])
def test_truncated_status_retains_collection_diagnostics(
    tmp_path, monkeypatch, has_saved_status
):
    job = batch("in_progress")
    responses = [http_response(b"{", missing_bytes=5)]
    if has_saved_status:
        responses.insert(0, http_response(json.dumps(job).encode()))
    opener = Mock()
    opener.open.side_effect = responses
    monkeypatch.setattr(
        RECOVERY.urllib.request, "build_opener", Mock(return_value=opener)
    )
    monkeypatch.setattr(RECOVERY.time, "sleep", Mock())
    instance = RECOVERY.BatchClient("http://batch.invalid", "tenant", 10)
    destination = tmp_path / "recovery"

    assert RECOVERY.recover_batch(instance, "batch-123", destination, True) == 1

    assert "IncompleteRead" in (destination / "collection-errors.json").read_text()
    if has_saved_status:
        assert json.loads((destination / "status.json").read_text()) == job
    else:
        assert not (destination / "status.json").exists()
    assert all(
        call.args[0].get_method() == "GET" for call in opener.open.call_args_list
    )


def test_streamed_download_uses_bounded_reads_and_private_atomic_file(
    tmp_path, monkeypatch
):
    contents = bytes(range(256)) * 10_000
    response = http_response(contents)
    original_read = response.read
    destination = tmp_path / "output.jsonl"
    read_sizes = []

    def read_chunk(size=-1):
        assert 0 < size <= 1024 * 1024
        assert not destination.exists()
        temporary_files = list(tmp_path.iterdir())
        assert len(temporary_files) == 1
        assert stat.S_IMODE(temporary_files[0].stat().st_mode) == 0o600
        read_sizes.append(size)
        return original_read(size)

    monkeypatch.setattr(response, "read", read_chunk)
    instance = RECOVERY.BatchClient("http://batch.invalid", "tenant", 10)
    monkeypatch.setattr(instance, "_open", Mock(return_value=response))

    instance.download_file("output", destination)

    assert len(read_sizes) >= 3
    assert destination.read_bytes() == contents
    assert stat.S_IMODE(destination.stat().st_mode) == 0o600
    assert list(tmp_path.iterdir()) == [destination]
    assert response.isclosed()


@pytest.mark.parametrize(
    "body, headers, expected",
    [
        (b"", b"Content-Length: 0\r\n", b""),
        (b"until close\n", b"", b"until close\n"),
        (
            b"3\r\nabc\r\n2\r\nde\r\n0\r\n\r\n",
            b"Transfer-Encoding: chunked\r\n",
            b"abcde",
        ),
    ],
    ids=["empty", "connection-close", "chunked"],
)
def test_streamed_download_handles_supported_framing(
    tmp_path, monkeypatch, body, headers, expected
):
    response = http_response(body, headers=headers)
    instance = RECOVERY.BatchClient("http://batch.invalid", "tenant", 10)
    monkeypatch.setattr(instance, "_open", Mock(return_value=response))
    destination = tmp_path / "output.jsonl"

    instance.download_file("output", destination)

    assert destination.read_bytes() == expected
    assert list(tmp_path.iterdir()) == [destination]


@pytest.mark.parametrize(
    "body, headers",
    [
        (b"short", b"Content-Length: 10\r\n"),
        (b"5\r\nabc", b"Transfer-Encoding: chunked\r\n"),
        (b"3\r\nabc\r\n", b"Transfer-Encoding: chunked\r\n"),
    ],
    ids=["content-length", "partial-chunk", "missing-final-chunk"],
)
def test_streamed_download_rejects_incomplete_response_and_removes_temporary_file(
    tmp_path, monkeypatch, body, headers
):
    response = http_response(body, headers=headers)
    instance = RECOVERY.BatchClient("http://batch.invalid", "tenant", 10)
    monkeypatch.setattr(instance, "_open", Mock(return_value=response))

    with pytest.raises(http.client.IncompleteRead):
        instance.download_file("output", tmp_path / "output.jsonl")

    assert not list(tmp_path.iterdir())
    assert response.isclosed()


def test_streamed_download_timeout_preserves_status_and_collects_other_file(
    tmp_path, monkeypatch
):
    job = batch(output_file_id="output", error_file_id="errors")
    timed_out_response = http_response(b"unread body")
    monkeypatch.setattr(
        timed_out_response,
        "read",
        Mock(side_effect=[b"partial", TimeoutError("socket timed out")]),
    )
    instance = RECOVERY.BatchClient("http://batch.invalid", "tenant", 10)
    monkeypatch.setattr(
        instance,
        "_open",
        Mock(
            side_effect=[
                http_response(json.dumps(job).encode()),
                timed_out_response,
                http_response(b"error details\n"),
            ]
        ),
    )
    destination = tmp_path / "recovery"

    assert RECOVERY.recover_batch(instance, "batch-123", destination, False) == 1

    assert json.loads((destination / "status.json").read_text()) == job
    assert (destination / "errors.jsonl").read_bytes() == b"error details\n"
    assert "socket timed out" in (destination / "collection-errors.json").read_text()
    assert sorted(path.name for path in destination.iterdir()) == [
        "collection-errors.json",
        "errors.jsonl",
        "status.json",
    ]
    assert timed_out_response.isclosed()


def test_streamed_download_write_failure_removes_temporary_file(tmp_path, monkeypatch):
    instance = RECOVERY.BatchClient("http://batch.invalid", "tenant", 10)
    response = http_response(b"data")
    monkeypatch.setattr(instance, "_open", Mock(return_value=response))
    fdopen = RECOVERY.os.fdopen

    def failing_writer(*args, **kwargs):
        stream = fdopen(*args, **kwargs)
        monkeypatch.setattr(stream, "write", Mock(side_effect=OSError("disk full")))
        return stream

    monkeypatch.setattr(RECOVERY.os, "fdopen", failing_writer)

    with pytest.raises(OSError, match="disk full"):
        instance.download_file("output", tmp_path / "output.jsonl")

    assert not list(tmp_path.iterdir())
    assert response.isclosed()


def test_streamed_download_preserves_request_headers_redirect_policy_and_timeout(
    tmp_path, monkeypatch
):
    opener = Mock()
    opener.open.return_value = http_response(b"data")
    build_opener = Mock(return_value=opener)
    monkeypatch.setattr(RECOVERY.urllib.request, "build_opener", build_opener)
    instance = RECOVERY.BatchClient("http://batch.invalid", "tenant", 10)
    instance.follow_redirects = False

    instance.download_file("output", tmp_path / "output.jsonl", timeout_seconds=2.5)

    build_opener.assert_called_once()
    assert isinstance(build_opener.call_args.args[0], RECOVERY.NoRedirect)
    opener.open.assert_called_once()
    request = opener.open.call_args.args[0]
    assert request.get_method() == "GET"
    assert request.full_url == "http://batch.invalid/v1/files/output/content"
    assert request.get_header("X-maas-username") == "tenant"
    assert request.get_header("Authorization") == instance._headers()["Authorization"]
    assert opener.open.call_args.kwargs["timeout"] == 2.5


def test_streamed_download_preserves_existing_temporary_file(tmp_path, monkeypatch):
    destination = tmp_path / "output.jsonl"
    temporary = tmp_path / "output.jsonl.tmp"
    temporary.write_bytes(b"existing download")
    instance = RECOVERY.BatchClient("http://batch.invalid", "tenant", 10)
    transport = Mock()
    monkeypatch.setattr(instance, "_open", transport)

    with pytest.raises(FileExistsError):
        instance.download_file("output", destination)

    assert temporary.read_bytes() == b"existing download"
    assert not destination.exists()
    transport.assert_not_called()


def test_streamed_download_close_failure_does_not_publish_file(tmp_path, monkeypatch):
    instance = RECOVERY.BatchClient("http://batch.invalid", "tenant", 10)
    response = http_response(b"complete response")
    monkeypatch.setattr(instance, "_open", Mock(return_value=response))
    fdopen = RECOVERY.os.fdopen
    destination = tmp_path / "output.jsonl"
    streams = []

    @contextlib.contextmanager
    def failing_close(*args, **kwargs):
        with fdopen(*args, **kwargs) as stream:
            streams.append(stream)
            yield stream
            assert stream.tell() == len(b"complete response")
            assert not destination.exists()
        raise OSError("close failed while flushing buffered data")

    monkeypatch.setattr(RECOVERY.os, "fdopen", failing_close)

    with pytest.raises(OSError, match="close failed"):
        instance.download_file("output", destination)

    assert streams[0].closed
    assert response.isclosed()
    assert not list(tmp_path.iterdir())
