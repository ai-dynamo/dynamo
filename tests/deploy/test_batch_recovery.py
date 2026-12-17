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
    transport = Mock()
    monkeypatch.setattr(instance, "_send", transport)
    return instance


def batch(status="completed", **fields):
    return {"id": "batch-123", "status": status, **fields}


def test_completed_job_collects_raw_files_using_only_get(client, tmp_path):
    job = batch(output_file_id="file-output", error_file_id="file-errors")
    client._send.side_effect = [json.dumps(job).encode(), b"output\n", b"error\n"]
    destination = tmp_path / "recovery"

    assert RECOVERY.recover_batch(client, "batch-123", destination, False) == 0

    assert json.loads((destination / "status.json").read_text()) == job
    assert (destination / "output.jsonl").read_bytes() == b"output\n"
    assert (destination / "errors.jsonl").read_bytes() == b"error\n"
    assert [(call.args[0], call.args[1]) for call in client._send.call_args_list] == [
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
    client._send.return_value = json.dumps(job).encode()
    destination = tmp_path / "recovery"
    assert RECOVERY.recover_batch(client, "batch-123", destination, False) == expected
    assert json.loads((destination / "status.json").read_text()) == job
    assert client._send.call_count == 1


def test_failed_job_retains_partial_output_and_errors(client, tmp_path):
    client._send.side_effect = [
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
    client._send.assert_not_called()


@pytest.mark.parametrize(
    "identifier", ["../other", "a/b", "a?b", "a#b", "%2f", "", "a\nb", ".."]
)
def test_invalid_job_identifier_makes_no_request(client, tmp_path, identifier):
    destination = tmp_path / "recovery"
    with pytest.raises(ValueError):
        RECOVERY.recover_batch(client, identifier, destination, False)
    client._send.assert_not_called()
    assert not destination.exists()


def test_invalid_file_identifier_retains_status_without_request(client, tmp_path):
    job = batch(output_file_id="../secret")
    client._send.return_value = json.dumps(job).encode()
    destination = tmp_path / "recovery"
    assert RECOVERY.recover_batch(client, "batch-123", destination, False) == 1
    assert json.loads((destination / "status.json").read_text()) == job
    assert (destination / "collection-errors.json").exists()
    assert client._send.call_count == 1


def test_download_failure_does_not_discard_status_or_other_file(client, tmp_path):
    job = batch("failed", output_file_id="output", error_file_id="errors")
    client._send.side_effect = [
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
    client._send.return_value = json.dumps(job).encode()
    monkeypatch.setattr(RECOVERY.time, "monotonic", Mock(side_effect=[0, 1, 11, 11]))
    monkeypatch.setattr(RECOVERY.time, "sleep", Mock())
    destination = tmp_path / "recovery"
    assert RECOVERY.recover_batch(client, "batch-123", destination, True) == 1
    assert json.loads((destination / "status.json").read_text()) == job
    assert "Timed out" in (destination / "collection-errors.json").read_text()
    assert client._send.call_args.kwargs["timeout_seconds"] == 9


def test_wait_collects_completed_job(client, tmp_path, monkeypatch):
    client._send.side_effect = [
        json.dumps(batch("in_progress")).encode(),
        json.dumps(batch()).encode(),
    ]
    monkeypatch.setattr(RECOVERY.time, "sleep", Mock())
    destination = tmp_path / "recovery"
    assert RECOVERY.recover_batch(client, "batch-123", destination, True) == 0
    assert (
        json.loads((destination / "status.json").read_text())["status"] == "completed"
    )
    assert all(call.args[0] == "GET" for call in client._send.call_args_list)


def test_mismatched_job_does_not_download_files(client, tmp_path):
    client._send.return_value = json.dumps(
        {"id": "another-job", "status": "completed", "output_file_id": "private-file"}
    ).encode()
    destination = tmp_path / "recovery"
    assert RECOVERY.recover_batch(client, "batch-123", destination, False) == 1
    assert client._send.call_count == 1


def test_accepted_job_identifier_is_printed_before_polling(client, capsys):
    client._send.return_value = b'{"id":"batch-123"}'
    assert client.create_batch("input") == "batch-123"
    assert "accepted batch batch-123" in capsys.readouterr().out


def test_later_mismatched_job_does_not_download_files(client, tmp_path, monkeypatch):
    client._send.side_effect = [
        json.dumps(batch("in_progress")).encode(),
        json.dumps(
            {"id": "other", "status": "completed", "output_file_id": "private"}
        ).encode(),
    ]
    monkeypatch.setattr(RECOVERY.time, "sleep", Mock())
    destination = tmp_path / "recovery"
    assert RECOVERY.recover_batch(client, "batch-123", destination, True) == 1
    assert client._send.call_count == 2


@pytest.mark.parametrize("status", [[], {}, None, "unknown"])
def test_invalid_state_retains_diagnostics(client, tmp_path, status):
    client._send.return_value = json.dumps(batch(status)).encode()
    destination = tmp_path / "recovery"
    assert RECOVERY.recover_batch(client, "batch-123", destination, False) == 1
    assert (destination / "status.json").exists()
    assert (destination / "collection-errors.json").exists()


def test_artifact_get_uses_remaining_deadline(client, tmp_path, monkeypatch):
    client._send.side_effect = [
        json.dumps(batch(output_file_id="output")).encode(),
        b"data",
    ]
    monkeypatch.setattr(RECOVERY.time, "monotonic", Mock(side_effect=[0, 1, 8]))
    assert (
        RECOVERY.recover_batch(client, "batch-123", tmp_path / "recovery", False) == 0
    )
    assert client._send.call_args.kwargs["timeout_seconds"] == 2


def test_expired_deadline_does_not_start_artifact_get(client, tmp_path, monkeypatch):
    client._send.return_value = json.dumps(batch(output_file_id="output")).encode()
    monkeypatch.setattr(RECOVERY.time, "monotonic", Mock(side_effect=[0, 1, 11]))
    destination = tmp_path / "recovery"
    assert RECOVERY.recover_batch(client, "batch-123", destination, False) == 1
    assert client._send.call_count == 1
    assert (destination / "status.json").exists()


def test_recovery_refuses_redirects(client, tmp_path):
    client._send.return_value = json.dumps(batch()).encode()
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


def http_response(body, *, missing_bytes=0):
    raw = (
        b"HTTP/1.1 200 OK\r\nContent-Length: "
        + str(len(body) + missing_bytes).encode()
        + b"\r\n\r\n"
        + body
    )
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
