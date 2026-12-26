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

# This test verifies that the HTTP server can be started and responds correctly to requests.

import asyncio
import base64
import contextlib
import json
import re
import time
from http import HTTPStatus
from pathlib import Path
from typing import AsyncGenerator, Dict

import aiohttp
import numpy as np
import pytest
import pytest_asyncio
from aiohttp import web

from dynamo._core import Context, _raise_routed_http_error
from dynamo.llm import HttpAsyncEngine, HttpError, HttpService
from dynamo.runtime import DistributedRuntime

try:
    from dynamo.common.multimodal.image_loader import ImageLoader
except ImportError:
    # CPU text-only test images do not install all multimodal dependencies.
    ImageLoader = None

# Real VP9 clip. The probe names vp9, so this is a video, not a 415.
_VALID_CLIP = (
    Path(__file__).resolve().parents[4] / "lib/frontend/llm/tests/data/media/2p_10.mp4"
)

MSG_CONTAINS_ERROR = "This message contains an 400error."
MSG_CONTAINS_STATUS_ERROR = "This message contains a 415 status error."
MSG_CONTAINS_UNPROCESSABLE_CODE = "This message contains a 422 code error."
MSG_CONTAINS_UNPROCESSABLE_STATUS = "This message contains a 422 status error."
MSG_CONTAINS_INVALID_ARGUMENT = "This message contains an invalid argument."
MSG_CONTAINS_INTERNAL_ERROR = "This message contains an internal server error."
MSG_CONTAINS_ROUTED_ERROR = "This message contains a routed worker's error."
MSG_CONTAINS_ENGINE_BUSY = "This message finds the engine busy."
MSG_CONTAINS_PROFILER_ACTIVE = "This message finds the profiler already active."
MSG_SETS_RESPONSE_HEADER = "This message sets a response header."
RUNTIME_ERROR_PREFIX = "runtime-http-error:"
# Mirrors ENGINE_ERROR_FINISH_MESSAGE in components/src/dynamo/vllm/errors.py;
# test_public_message_matches_binding_allowlist checks both copies.
ENGINE_ERROR_FINISH_MESSAGE = (
    "The engine ended the request with an internal error. "
    "Check the vLLM engine log for details."
)


class _OpenIfCodec:
    """Software-decode stand-in: a probed codec plays, anything else fails open."""

    def load_bytes(self, content: bytes):
        # Imported here: the multimodal package imports torch, which the
        # Triton CPU image does not install.
        from dynamo.common.multimodal import video_loader as video_loader_module

        if video_loader_module.probe_video_codec(content) is None:
            raise ValueError("Could not open video stream")
        frames = np.zeros((1, 2, 2, 3), dtype=np.uint8)
        return frames, {"fps": 1.0, "frames_indices": [0]}


async def _decode_request_media(content: list) -> None:
    """Load media through the real loaders before the mock completion."""
    from dynamo.common.multimodal.media_source import decode_data_uri
    from dynamo.common.multimodal.video_loader import VideoLoader

    loader = VideoLoader()
    for part in content:
        if isinstance(part, dict) and part.get("type") == "image_url":
            await ImageLoader().load_image(part["image_url"]["url"])
            continue
        if not isinstance(part, dict) or part.get("type") != "video_url":
            continue
        url = part["video_url"]["url"]
        await loader._decode_video_bytes(decode_data_uri(url), _OpenIfCodec(), url)


def _valid_clip_data_url() -> str:
    payload = base64.b64encode(_VALID_CLIP.read_bytes()).decode("ascii")
    return f"data:video/mp4;base64,{payload}"


def _non_video_data_url() -> str:
    payload = base64.b64encode(b"not-a-video").decode("ascii")
    return f"data:video/mp4;base64,{payload}"


def _sse_error(raw: str) -> Dict:
    """The error object from the first SSE data frame that carries one."""
    for line in raw.splitlines():
        if not line.startswith("data: "):
            continue
        payload = line[len("data: ") :]
        if payload.strip() == "[DONE]":
            continue
        event = json.loads(payload)
        if "error" in event:
            return event["error"]
    raise AssertionError(f"no SSE error frame; got: {raw}")


def _video_request(model_name: str, url: str, stream: bool) -> Dict:
    body = {
        "model": model_name,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this video."},
                    {"type": "video_url", "video_url": {"url": url}},
                ],
            }
        ],
    }
    if stream:
        body["stream"] = True
    return body


class _StatusLikeError(Exception):
    """Mimics dynamo.common.http.HttpStatusError's .status + .message shape."""

    def __init__(self, status: int, message: str):
        super().__init__(f"HTTP {status}: {message}")
        self.status = status
        self.message = message


class _GracefulHTTPError(Exception):
    """Mimics vLLM's GracefulHTTPError: .http_status + .message."""

    def __init__(self, message: str, http_status: HTTPStatus):
        self.message = message
        super().__init__(self.message)
        self.http_status = http_status


pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.integration,
]


class MockHttpEngine:
    """A mock engine that returns a completion or raises an error."""

    def __init__(self, model_name: str = "test_model"):
        self.model_name = model_name

    async def generate(self, request: Dict, context) -> AsyncGenerator[Dict, None]:
        """
        Raises the requested exception, otherwise streams a mock response.
        """
        user_message = ""
        for message in request.get("messages", []):
            if message.get("role") == "user":
                user_message = message.get("content", "")
                break
        if isinstance(user_message, list):
            await _decode_request_media(user_message)
            user_message = ""
        # verifies that cancellation is propagated
        if context.is_stopped():
            print(f"Request {context.id()} was cancelled before starting.")
            return

        if MSG_SETS_RESPONSE_HEADER.lower() in user_message.lower():
            context.set_response_header("x-mock-engine", "set")

        if user_message.startswith("public-http-test:"):
            status, message = json.loads(user_message.split(":", 1)[1])
            raise _StatusLikeError(status, message)
        if MSG_CONTAINS_ERROR.lower() in user_message.lower():
            raise HttpError(code=400, message=MSG_CONTAINS_ERROR)
        elif MSG_CONTAINS_STATUS_ERROR.lower() in user_message.lower():
            raise _StatusLikeError(status=415, message=MSG_CONTAINS_STATUS_ERROR)
        elif MSG_CONTAINS_UNPROCESSABLE_CODE.lower() in user_message.lower():
            raise HttpError(code=422, message="private token=secret")
        elif MSG_CONTAINS_UNPROCESSABLE_STATUS.lower() in user_message.lower():
            raise _StatusLikeError(status=422, message="private token=secret")
        elif MSG_CONTAINS_INVALID_ARGUMENT.lower() in user_message.lower():
            raise ValueError(MSG_CONTAINS_INVALID_ARGUMENT)
        elif MSG_CONTAINS_INTERNAL_ERROR.lower() in user_message.lower():
            raise RuntimeError("Simulated internal error")
        elif MSG_CONTAINS_ROUTED_ERROR.lower() in user_message.lower():
            # A worker's HttpError(503) as a routed engine raises it; escaping
            # the engine keeps the worker's status.
            _raise_routed_http_error(503, MSG_CONTAINS_ROUTED_ERROR)
        elif MSG_CONTAINS_ENGINE_BUSY.lower() in user_message.lower():
            raise _GracefulHTTPError(
                "The engine is currently busy and cannot accept new requests.",
                HTTPStatus.SERVICE_UNAVAILABLE,
            )
        elif MSG_CONTAINS_PROFILER_ACTIVE.lower() in user_message.lower():
            # Like vLLM's ProfilerAlreadyActiveError.
            raise _GracefulHTTPError(
                "A profiling session is already active.", HTTPStatus.CONFLICT
            )
        elif user_message.startswith(RUNTIME_ERROR_PREFIX):
            _, status, message = user_message.split(":", 2)
            raise HttpError(int(status), message)

        # Stream a mock response
        created = int(time.time())
        response_text = "This is a mock response."
        for i, char in enumerate(response_text):
            finish_reason = "stop" if i == len(response_text) - 1 else None
            chunk = {
                "id": f"chatcmpl-{context.id()}",
                "object": "chat.completion.chunk",
                "created": created,
                "model": self.model_name,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": char},
                        "finish_reason": finish_reason,
                    }
                ],
            }
            yield {"_dynamo_annotated": True, "data": chunk}
            await asyncio.sleep(0.01)


@pytest.mark.forked
def test_batch_endpoint_cannot_be_changed_at_runtime():
    service = HttpService()

    with pytest.raises(
        Exception,
        match="batch endpoint availability is fixed when the HTTP service is built",
    ):
        service.enable_endpoint("batch", True)


@pytest.fixture(scope="function", autouse=False)
async def http_server(
    request, unused_tcp_port: int, runtime: DistributedRuntime, monkeypatch
):
    async for server in _serve_mock_http(
        request, unused_tcp_port, runtime, monkeypatch
    ):
        yield server


@pytest_asyncio.fixture
async def pixel_limit_http_server(request, unused_tcp_port, tmp_path, monkeypatch):
    monkeypatch.setenv("DYN_FILE_KV", str(tmp_path))
    runtime = DistributedRuntime(
        asyncio.get_running_loop(), "file", "tcp", event_plane="zmq"
    )
    try:
        async for server in _serve_mock_http(
            request, unused_tcp_port, runtime, monkeypatch
        ):
            yield server
    finally:
        runtime.shutdown()


async def _serve_mock_http(
    request, unused_tcp_port: int, runtime: DistributedRuntime, monkeypatch
):
    """Fixture to start a mock HTTP server using HttpService, contributed by Baseten.

    Parametrize indirectly with ``wait_for_first_item`` or ``peek_ms`` settings.
    """
    settings = getattr(request, "param", {})
    if "peek_ms" in settings:
        monkeypatch.setenv(
            "DYN_HTTP_PRE_COMMIT_ERROR_PEEK_MS", str(settings["peek_ms"])
        )
    else:
        monkeypatch.delenv("DYN_HTTP_PRE_COMMIT_ERROR_PEEK_MS", raising=False)
    wait_for_first_item = settings.get("wait_for_first_item", False)
    port = unused_tcp_port
    model_name = "test_model"
    start_done = asyncio.Event()
    checksum = "abc123"  # Checksum of ModelDeplomentCard for that model
    # Create service outside worker so we can shutdown
    service = HttpService(port=port, wait_for_first_item=wait_for_first_item)

    async def worker():
        """The server worker task."""
        try:
            loop = asyncio.get_running_loop()
            python_engine = MockHttpEngine(model_name)
            engine = HttpAsyncEngine(python_engine.generate, loop)

            service.add_chat_completions_model(model_name, checksum, engine)
            service.enable_endpoint("chat", True)

            shutdown_signal = service.run(runtime)
            print("Starting service on port", port)
            start_done.set()
            await shutdown_signal
        except Exception as e:
            print("Server encountered an error:", e)
            start_done.set()
            raise ValueError(f"Server failed to start: {e}")

    server_task = asyncio.create_task(worker())

    def raise_if_server_exited():
        # A finished startup task means the server never came up.
        if server_task.done():
            raise ValueError(
                "HTTP server exited during startup"
            ) from server_task.exception()

    async def wait_until_accepting():
        # start_done fires when service.run() returns, but the socket is bound
        # later on the runtime's background threads; wait until it accepts.
        while True:
            try:
                _, writer = await asyncio.open_connection("localhost", port)
                writer.close()
            except OSError:
                # open_connection raises a bare OSError, not ConnectionError,
                # when every resolved address is refused; don't narrow this.
                raise_if_server_exited()
                await asyncio.sleep(0.1)
                continue
            raise_if_server_exited()  # a stale listener may answer; confirm ours bound
            return

    async def stop_server():
        service.shutdown()
        server_task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await asyncio.wait_for(server_task, timeout=10.0)

    try:
        await asyncio.wait_for(start_done.wait(), timeout=30.0)
        raise_if_server_exited()
        await asyncio.wait_for(wait_until_accepting(), timeout=10.0)
    except BaseException:
        await stop_server()  # teardown past the yield won't run on setup failure
        raise

    yield f"http://localhost:{port}", model_name

    await stop_server()


WAIT_FOR_FIRST_ITEM = pytest.param(
    {"wait_for_first_item": True}, id="wait_for_first_item"
)
DEFAULT_SERVICE = pytest.param({}, id="default")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "http_server", [DEFAULT_SERVICE, WAIT_FOR_FIRST_ITEM], indirect=True
)
@pytest.mark.timeout(60)
@pytest.mark.forked
async def test_chat_completion_success(http_server):
    """A streaming completion arrives in full, including its first chunk, whether
    or not the service waits for the first item before committing the status."""
    base_url, model_name = http_server
    url = f"{base_url}/v1/chat/completions"
    data = {
        "model": model_name,
        "messages": [{"role": "user", "content": "Hello, this is a test."}],
        "stream": True,
    }
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5)) as session:
        async with session.post(url, json=data) as response:
            response.raise_for_status()

            content = ""
            async for line in response.content:
                if line.startswith(b"data: "):
                    chunk_data = line[len(b"data: ") :]
                    if chunk_data.strip() == b"[DONE]":
                        break
                    chunk = json.loads(chunk_data)
                    if (
                        chunk["choices"]
                        and chunk["choices"][0]["delta"]
                        and chunk["choices"][0]["delta"].get("content")
                    ):
                        content += chunk["choices"][0]["delta"]["content"]

            assert content == "This is a mock response."


HTTP_ERROR_CASES = (
    (MSG_CONTAINS_ERROR, 400, "Bad Request", "Bad Request"),
    (
        MSG_CONTAINS_STATUS_ERROR,
        415,
        "Unsupported Media Type",
        "Unsupported Media Type",
    ),
    (
        MSG_CONTAINS_UNPROCESSABLE_CODE,
        422,
        "Unprocessable Entity",
        "Unprocessable Entity",
    ),
    (
        MSG_CONTAINS_UNPROCESSABLE_STATUS,
        422,
        "Unprocessable Entity",
        "Unprocessable Entity",
    ),
    (
        MSG_CONTAINS_INVALID_ARGUMENT,
        400,
        "Invalid request",
        "Bad Request",
    ),
    (
        MSG_CONTAINS_INTERNAL_ERROR,
        500,
        "Internal server error",
        "Internal Server Error",
    ),
    (
        MSG_CONTAINS_ROUTED_ERROR,
        503,
        "Service temporarily unavailable",
        "Service Unavailable",
    ),
    (
        MSG_CONTAINS_ENGINE_BUSY,
        503,
        "Service temporarily unavailable",
        "Service Unavailable",
    ),
    (
        MSG_CONTAINS_PROFILER_ACTIVE,
        409,
        "Conflict",
        "Conflict",
    ),
)


@pytest.mark.asyncio
@pytest.mark.parametrize("http_server", [WAIT_FOR_FIRST_ITEM], indirect=True)
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.timeout(60)
@pytest.mark.forked
async def test_runtime_http_error_public_symbols(http_server, streaming):
    base_url, model_name = http_server
    cases = (
        (404, "lora_not_found", 404, "lora_not_found"),
        (422, "invalid_lora_adapter", 400, "invalid_lora_adapter"),
        (500, "lora_plugin_error", 500, "lora_plugin_error"),
        (503, "lora_resolver_unavailable", 503, "lora_resolver_unavailable"),
        (400, "lora_not_found", 400, "Bad Request"),
        (
            503,
            "lora_resolver_unavailable token=secret",
            503,
            "Service temporarily unavailable",
        ),
        (500, ENGINE_ERROR_FINISH_MESSAGE, 500, ENGINE_ERROR_FINISH_MESSAGE),
    )
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=10)
    ) as session:
        for status, message, expected_status, expected in cases:
            data = {
                "model": model_name,
                "messages": [
                    {
                        "role": "user",
                        "content": f"{RUNTIME_ERROR_PREFIX}{status}:{message}",
                    }
                ],
                "stream": streaming,
            }
            async with session.post(
                f"{base_url}/v1/chat/completions", json=data
            ) as response:
                assert response.status == expected_status
                body = await response.json()
                assert body["code"] == expected_status
                assert body["message"] == expected
                assert "secret" not in json.dumps(body)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "symbol", "expected_code"),
    [(404, "lora_not_found", 404), (422, "invalid_lora_adapter", 400)],
)
@pytest.mark.timeout(60)
@pytest.mark.forked
async def test_runtime_http_error_public_symbol_after_headers(
    http_server, status, symbol, expected_code
):
    base_url, model_name = http_server
    data = {
        "model": model_name,
        "messages": [
            {"role": "user", "content": f"{RUNTIME_ERROR_PREFIX}{status}:{symbol}"}
        ],
        "stream": True,
    }
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=10)
    ) as session:
        async with session.post(
            f"{base_url}/v1/chat/completions", json=data
        ) as response:
            assert response.status == 200
            lines = (await response.text()).splitlines()
    errors = [
        json.loads(line[6:])["error"] for line in lines if line.startswith("data: {")
    ]
    assert len(errors) == 1
    assert errors[0]["message"] == symbol
    assert errors[0]["code"] == expected_code


def expected_error_body(status: int, message: str, error_type: str) -> Dict:
    body = {"message": message, "type": error_type, "code": status}
    if status == 500:
        body["details"] = {"backend_status": status}
    return body


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("trigger", "status", "expected_message", "expected_type"), HTTP_ERROR_CASES
)
@pytest.mark.timeout(60)
@pytest.mark.forked
async def test_chat_completion_http_error(
    http_server,
    trigger: str,
    status: int,
    expected_message: str,
    expected_type: str,
):
    """Tests that backend exceptions map to the expected HTTP responses."""
    base_url, model_name = http_server
    url = f"{base_url}/v1/chat/completions"
    data = {
        "model": model_name,
        "messages": [{"role": "user", "content": trigger}],
    }
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=10)
    ) as session:
        async with session.post(url, json=data) as response:
            assert response.status == status
            assert await response.json() == expected_error_body(
                status, expected_message, expected_type
            )


@pytest.mark.asyncio
@pytest.mark.timeout(60)
@pytest.mark.forked
async def test_valid_video_clip_completes_over_http(http_server):
    """A real VP9 clip is a video, so the client gets a completion, not 415."""
    base_url, model_name = http_server
    url = f"{base_url}/v1/chat/completions"
    data = _video_request(model_name, _valid_clip_data_url(), stream=False)
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=10)
    ) as session:
        async with session.post(url, json=data) as response:
            body = await response.text()
            assert response.status == 200, body
            assert "Unsupported video media" not in body


@pytest.mark.asyncio
@pytest.mark.timeout(60)
@pytest.mark.forked
async def test_valid_video_clip_streams_without_an_error_event(http_server):
    """The same clip on a stream returns content and no SSE error event."""
    base_url, model_name = http_server
    url = f"{base_url}/v1/chat/completions"
    data = _video_request(model_name, _valid_clip_data_url(), stream=True)
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=10)
    ) as session:
        async with session.post(url, json=data) as response:
            assert response.status == 200
            content = ""
            raw = ""
            async for line in response.content:
                raw += line.decode()
                if not line.startswith(b"data: "):
                    continue
                chunk_data = line[len(b"data: ") :]
                if chunk_data.strip() == b"[DONE]":
                    break
                chunk = json.loads(chunk_data)
                delta = (chunk.get("choices") or [{}])[0].get("delta") or {}
                content += delta.get("content") or ""
    assert content == "This is a mock response."
    assert '"error"' not in raw
    assert "Unsupported video media" not in raw


@pytest.mark.asyncio
@pytest.mark.timeout(60)
@pytest.mark.forked
async def test_non_video_data_url_is_unsupported_over_http(http_server):
    """Bytes with no codec and no container are a client error, not a completion."""
    base_url, model_name = http_server
    url = f"{base_url}/v1/chat/completions"
    data = _video_request(model_name, _non_video_data_url(), stream=False)
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=10)
    ) as session:
        async with session.post(url, json=data) as response:
            body = await response.text()
            assert response.status == 415, body
            assert json.loads(body) == {
                "message": "Unsupported video media",
                "type": "Unsupported Media Type",
                "code": 415,
            }


@pytest.mark.asyncio
@pytest.mark.parametrize("http_server", [{"peek_ms": 0}], indirect=True)
@pytest.mark.timeout(60)
@pytest.mark.forked
async def test_non_video_data_url_is_unsupported_over_sse(http_server):
    """The same bytes on a stream arrive as an SSE error, not a completion."""
    base_url, model_name = http_server
    url = f"{base_url}/v1/chat/completions"
    data = _video_request(model_name, _non_video_data_url(), stream=True)
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=10)
    ) as session:
        async with session.post(url, json=data) as response:
            assert response.status == 200
            assert response.content_type == "text/event-stream"
            raw = await response.text()

    assert _sse_error(raw) == {
        "message": "Unsupported video media",
        "type": "invalid_request_error",
        "code": 415,
    }
    assert "This is a mock response." not in raw


@pytest.mark.parametrize(
    ("producer", "sentence"),
    [
        (
            "components/src/dynamo/common/multimodal/video_loader.py",
            "Unsupported video media",
        ),
        ("components/src/dynamo/vllm/errors.py", ENGINE_ERROR_FINISH_MESSAGE),
    ],
)
def test_public_message_matches_binding_allowlist(producer, sentence):
    """The Python producer and the Rust allowlist must agree on each public text.

    A reworded sentence on either side would silently fall back to the catalog
    text, so this checks the literal in both files."""
    repo = Path(__file__).resolve().parents[4]
    producer_src = (repo / producer).read_text()
    errors_src = (repo / "lib/bindings/python/rust/errors.rs").read_text()

    # The producer may split a long literal over adjacent strings.
    groups = re.findall(r'((?:"[^"]*"\s*)+)', producer_src)
    assert any("".join(re.findall(r'"([^"]*)"', group)) == sentence for group in groups)
    allowlist = re.search(
        r"PUBLIC_HTTP_MESSAGES: &\[&str\] = &\[(.*?)\];", errors_src, re.DOTALL
    )
    assert allowlist is not None, "PUBLIC_HTTP_MESSAGES not found in errors.rs"
    assert f'"{sentence}"' in allowlist.group(1)


@pytest.mark.asyncio
@pytest.mark.skipif(
    ImageLoader is None, reason="multimodal image dependencies are not installed"
)
@pytest.mark.parametrize(
    "http_server,origin_status,after_commit",
    [({"wait_for_first_item": True}, 403, False), ({"peek_ms": 20}, 404, True)],
    indirect=["http_server"],
)
@pytest.mark.timeout(60)
@pytest.mark.forked
async def test_image_fetch_recovery_advice_survives_http_and_sse(
    http_server, unused_tcp_port_factory, monkeypatch, origin_status, after_commit
):
    monkeypatch.setenv("DYN_MM_ALLOW_INTERNAL", "1")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    origin_port = unused_tcp_port_factory()
    release_origin = asyncio.Event()

    async def refuse_image(request):
        await asyncio.wait_for(release_origin.wait(), timeout=10)
        return web.Response(status=origin_status, text="PRIVATE_ORIGIN_DETAILS")

    app = web.Application()
    app.router.add_get("/image.png", refuse_image)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", origin_port).start()
        if not after_commit:
            release_origin.set()
        base_url, model_name = http_server
        data = {
            "model": model_name,
            "stream": True,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"http://127.0.0.1:{origin_port}/image.png?token=SECRET"
                            },
                        }
                    ],
                }
            ],
        }
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=10)
        ) as session:
            async with session.post(
                f"{base_url}/v1/chat/completions", json=data
            ) as response:
                assert response.status == (200 if after_commit else 400)
                # The origin cannot fail until HTTP 200 has been committed.
                release_origin.set()
                raw = await response.text()
        error = _sse_error(raw) if after_commit else json.loads(raw)
        assert error["code"] == 400
        assert error["message"].startswith(
            f"Image download returned HTTP {origin_status}."
        )
        assert "resend the image data before retrying" in error["message"]
        assert "SECRET" not in raw
        assert "PRIVATE_ORIGIN_DETAILS" not in raw
        assert "This is a mock response." not in raw
    finally:
        release_origin.set()
        await runner.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("http_server", [WAIT_FOR_FIRST_ITEM], indirect=True)
@pytest.mark.timeout(60)
@pytest.mark.forked
async def test_streaming_chat_completion_http_error_waits_for_first_item(http_server):
    """With wait_for_first_item, an exception raised before the generator's first
    yield maps to the same HTTP error response for a streaming request as for a
    non-streaming one.

    The status mapping itself belongs to test_chat_completion_http_error; this
    pairs with test_streaming_chat_completion_http_error_default_commits_200 on
    the same trigger, so the only difference is the option under test."""
    base_url, model_name = http_server
    url = f"{base_url}/v1/chat/completions"
    data = {
        "model": model_name,
        "messages": [{"role": "user", "content": MSG_CONTAINS_ERROR}],
        "stream": True,
    }
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=10)
    ) as session:
        async with session.post(url, json=data) as response:
            assert response.status == 400
            assert await response.json() == expected_error_body(
                400, "Bad Request", "Bad Request"
            )


@pytest.mark.asyncio
@pytest.mark.timeout(60)
@pytest.mark.forked
async def test_streaming_chat_completion_http_error_default_commits_200(http_server):
    """The default streaming service reports backend errors inside HTTP 200."""
    base_url, model_name = http_server
    url = f"{base_url}/v1/chat/completions"
    data = {
        "model": model_name,
        "messages": [{"role": "user", "content": MSG_CONTAINS_ERROR}],
        "stream": True,
    }
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=10)
    ) as session:
        async with session.post(url, json=data) as response:
            assert response.status == 200
            assert response.content_type == "text/event-stream"
            body = await response.text()

    # The frame carries the sanitized stream error, not the backend's own
    # message: HTTP 200 is already committed, so there is no status left to
    # carry the 400, and the stream formatter does not forward backend text.
    assert (
        '"error"' in body
    ), f"the pre-yield failure must arrive as an SSE error frame; got: {body}"
    assert "mock response" not in body, (
        f"the generator raised before its first yield, so the stream must "
        f"carry no content; got: {body}"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("http_server", "stream", "trigger", "status", "has_header"),
    [
        pytest.param({}, False, "", 200, True, id="unary"),
        pytest.param({}, False, MSG_CONTAINS_ERROR, 400, True, id="unary_error"),
        pytest.param(
            {"wait_for_first_item": True},
            True,
            "",
            200,
            True,
            id="stream_wait_for_first_item",
        ),
        pytest.param({}, True, "", 200, False, id="stream_default"),
        pytest.param({"peek_ms": 1000}, True, "", 200, True, id="stream_peek_enabled"),
    ],
    indirect=["http_server"],
)
@pytest.mark.timeout(60)
@pytest.mark.forked
async def test_chat_engine_response_header(
    http_server, stream: bool, trigger: str, status: int, has_header: bool
):
    """A header the engine sets through its context is on the response, error
    responses included, when the service reads the engine's stream before it
    commits the response. Disabling the peek commits streaming headers first."""
    base_url, model_name = http_server
    data = {
        "model": model_name,
        "messages": [
            {"role": "user", "content": f"{MSG_SETS_RESPONSE_HEADER} {trigger}"}
        ],
        "stream": stream,
    }
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=10)
    ) as session:
        async with session.post(
            f"{base_url}/v1/chat/completions", json=data
        ) as response:
            assert response.status == status
            assert response.headers.get("x-mock-engine") == (
                "set" if has_header else None
            )
            await response.read()


def test_set_response_header_without_an_http_response():
    # A context with no HTTP response behind it reports that nothing was set.
    assert Context().set_response_header("x-mock-engine", "set") is False


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("status", "message", "public"),
    [
        (413, "Image exceeds the decoded pixel limit", True),
        (
            413,
            "Image exceeds the decoded pixel limit https://example.com/?secret=private",
            False,
        ),
        (413, "private https://example.com/?secret=private", False),
        (400, "Image exceeds the decoded pixel limit", True),
    ],
)
@pytest.mark.timeout(60)
@pytest.mark.forked
async def test_image_pixel_limit_public_response(
    pixel_limit_http_server, stream, status, message, public
):
    base_url, model_name = pixel_limit_http_server
    data = {
        "model": model_name,
        "stream": stream,
        "messages": [
            {
                "role": "user",
                "content": "public-http-test:" + json.dumps([status, message]),
            }
        ],
    }
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=10)
    ) as session:
        async with session.post(
            f"{base_url}/v1/chat/completions", json=data
        ) as response:
            assert response.status == (200 if stream else status)
            raw = await response.text()
    error = _sse_error(raw) if stream else json.loads(raw)
    assert error["code"] == status
    if public:
        error_type = {400: "Bad Request", 413: "Payload Too Large"}[status]
        assert error == {
            "message": "Image exceeds the decoded pixel limit",
            "type": "invalid_request_error" if stream else error_type,
            "code": status,
        }
    else:
        assert error["message"] != "Image exceeds the decoded pixel limit"
        assert "private" not in raw
        assert "secret" not in raw
