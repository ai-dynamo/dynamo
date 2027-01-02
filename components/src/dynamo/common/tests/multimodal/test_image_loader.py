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

"""Tests for ImageLoader in-flight dedup, cancellation, and error contract."""

import asyncio
import base64
import errno
import http.server
import logging
import random
import struct
import threading
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from urllib.parse import quote

import numpy as np
import pytest
from PIL import Image
from redis.exceptions import RedisClusterException, RedisError

from dynamo.common.http import (
    HttpConfigurationError,
    HttpConnectionError,
    HttpError,
    HttpStatusError,
    HttpTimeoutError,
)
from dynamo.common.http.media_reference import DYN_MM_MAX_FILE_SIZE_MB
from dynamo.common.http.url_validator import UrlValidationError, UrlValidationPolicy
from dynamo.common.multimodal import image_loader as il_mod
from dynamo.common.multimodal import image_loader as image_loader_module
from dynamo.common.multimodal import media_source
from dynamo.common.multimodal.image_loader import (
    URL_VARIANT_KEY,
    ImageLoader,
    image_cache_scope_from_request,
    read_decoded_media_via_nixl,
)
from dynamo.common.multimodal.shared_image_cache import (
    SharedImageCache,
    _RateLimitedErrorWarnings,
    _size_bucket,
)

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]

_FETCH_BYTES_PATH = "dynamo.common.multimodal.image_loader.fetch_bytes"
_REDIS_CLUSTER_FACTORY_PATH = (
    "dynamo.common.multimodal.shared_image_cache.RedisCluster.from_url"
)


def _make_png_bytes() -> bytes:
    """Create a minimal valid PNG in memory."""
    img = Image.new("RGB", (2, 2), color="red")
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


PNG_BYTES = _make_png_bytes()


# A presigned URL is a bearer credential for its lifetime: its signature must
# reach neither the worker log nor the error body returned to the client.
_SIGNATURE = "0123456789abcdef" * 16
_SIGNED_URL = (
    "https://bucket.s3.amazonaws.com/{name}?X-Amz-Algorithm=AWS4-HMAC-SHA256"
    "&X-Amz-Credential=AKIAEXAMPLE%2F20260101%2Fus-east-1%2Fs3%2Faws4_request"
    f"&X-Amz-Expires=900&X-Amz-SignedHeaders=host&X-Amz-Signature={_SIGNATURE}"
)


async def test_hard_pixel_limit_rejects_before_decode(monkeypatch) -> None:
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1)
    load = Mock(side_effect=AssertionError("pixel loading must not run"))
    monkeypatch.setattr(Image.Image, "load", load)
    with pytest.raises(HttpStatusError) as caught:
        await ImageLoader._open_image(BytesIO(PNG_BYTES))
    assert caught.value.status == 413
    assert caught.value.message == "Image exceeds the decoded pixel limit"
    assert isinstance(caught.value.__cause__, Image.DecompressionBombError)
    load.assert_not_called()


@pytest.mark.parametrize("source", ["inline", "fetched", "shared"])
async def test_hard_pixel_limit_across_sources(monkeypatch, loader, source) -> None:
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1)
    url = "https://example.com/image.png"
    fetch = _mock_fetch_bytes()
    if source == "inline":
        url = "data:image/png;base64," + base64.b64encode(PNG_BYTES).decode()
    elif source == "shared":
        loader._shared_image_cache = AsyncMock()
        loader._shared_image_cache.get.return_value = PNG_BYTES
    with patch(_FETCH_BYTES_PATH, fetch), pytest.raises(HttpStatusError) as caught:
        await loader.load_image(url)
    assert caught.value.status == 413
    assert caught.value.message == "Image exceeds the decoded pixel limit"
    if source == "fetched":
        fetch.assert_awaited_once()
    else:
        fetch.assert_not_awaited()


@pytest.mark.parametrize(
    "order", [(False,), (False, False), (True, False), (False, True)]
)
async def test_hard_pixel_limit_batches(monkeypatch, loader, order) -> None:
    small = BytesIO()
    Image.new("RGB", (1, 1)).save(small, format="PNG")
    urls = [
        {
            URL_VARIANT_KEY: "data:image/png;base64,"
            + base64.b64encode(small.getvalue() if valid else PNG_BYTES).decode()
        }
        for valid in order
    ]
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1)
    with pytest.raises(HttpStatusError) as caught:
        await loader.load_image_batch(urls)
    assert caught.value.status == 413
    assert caught.value.message == "Image exceeds the decoded pixel limit"


async def test_pillow_soft_pixel_warning_keeps_decoding(monkeypatch) -> None:
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 3)
    with pytest.warns(Image.DecompressionBombWarning):
        image = await ImageLoader._open_image(BytesIO(PNG_BYTES))
    assert image.size == (2, 2)
    assert image.mode == "RGB"


@pytest.mark.parametrize(
    "error", [RuntimeError("decoder fault"), MemoryError("host exhaustion")]
)
async def test_image_open_preserves_unexpected_faults(monkeypatch, error) -> None:
    with patch.object(Image, "open", side_effect=error), pytest.raises(
        type(error)
    ) as caught:
        await ImageLoader._open_image(BytesIO(PNG_BYTES))
    assert caught.value is error


def _permissive_policy(
    allowed_local_path: str | None = None,
) -> UrlValidationPolicy:
    """Return a policy that permits the schemes used by tests without DNS hits."""
    return UrlValidationPolicy(
        allow_http=True,
        allow_private_ips=True,
        allowed_local_path=allowed_local_path,
    )


def _mock_fetch_bytes(
    content: bytes = PNG_BYTES,
    delay: float = 0.0,
    side_effect: Exception | None = None,
) -> AsyncMock:
    """Return an AsyncMock drop-in for ``fetch_bytes(url, timeout, policy=...)``.

    Args:
        content: Raw bytes returned as the fetch result.
        delay: Seconds to sleep before responding (simulates network latency).
        side_effect: If set, the mock raises this exception instead of returning.
    """

    async def _fetch(url, timeout, *, policy=None, max_bytes=None):
        if delay > 0:
            await asyncio.sleep(delay)
        if side_effect is not None:
            raise side_effect
        return content

    return AsyncMock(side_effect=_fetch)


@pytest.fixture(autouse=True)
def loader() -> ImageLoader:
    # One try per fetch: these tests pin the result of a single fetch. The
    # retry tests build their own loader.
    return ImageLoader(
        cache_size=4,
        http_timeout=30.0,
        url_policy=_permissive_policy(),
        fetch_attempts=1,
    )


# --- Concurrent same-URL dedup ---


async def test_concurrent_same_url_deduplicates(loader: ImageLoader) -> None:
    """Two concurrent load_image calls for the same URL should issue only one HTTP fetch."""
    mock_fetch = _mock_fetch_bytes(delay=0.05)
    with patch(_FETCH_BYTES_PATH, mock_fetch):
        results = await asyncio.gather(
            loader.load_image("https://example.com/img.png"),
            loader.load_image("https://example.com/img.png"),
        )

    assert len(results) == 2
    assert results[0].size == results[1].size
    assert mock_fetch.call_count == 1


async def test_concurrent_different_urls_fetch_independently(
    loader: ImageLoader,
) -> None:
    """Different URLs should each get their own fetch."""
    mock_fetch = _mock_fetch_bytes()
    with patch(_FETCH_BYTES_PATH, mock_fetch):
        await asyncio.gather(
            loader.load_image("https://example.com/a.png"),
            loader.load_image("https://example.com/b.png"),
        )

    assert mock_fetch.call_count == 2


# --- Waiter cancellation isolation ---


async def test_waiter_cancellation_does_not_cancel_shared_task(
    loader: ImageLoader,
) -> None:
    """Cancelling one waiter should not prevent the other from getting the image."""
    mock_fetch = _mock_fetch_bytes(delay=0.1)
    with patch(_FETCH_BYTES_PATH, mock_fetch):
        task_a = asyncio.create_task(loader.load_image("https://example.com/img.png"))
        task_b = asyncio.create_task(loader.load_image("https://example.com/img.png"))
        await asyncio.sleep(0.01)
        task_a.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task_a

        result_b = await task_b
        assert isinstance(result_b, Image.Image)


# --- Retry after failure ---


async def test_retry_after_failure(loader: ImageLoader) -> None:
    """After a fetch failure, the next caller should start a fresh fetch."""
    fail_fetch = _mock_fetch_bytes(side_effect=HttpTimeoutError("timeout"))
    ok_fetch = _mock_fetch_bytes()

    with patch(_FETCH_BYTES_PATH, fail_fetch):
        with pytest.raises(HttpStatusError, match="Timeout"):
            await loader.load_image("https://example.com/img.png")

    # _inflight should be cleared after failure
    assert "https://example.com/img.png" not in loader._inflight

    with patch(_FETCH_BYTES_PATH, ok_fetch):
        result = await loader.load_image("https://example.com/img.png")
        assert isinstance(result, Image.Image)


# --- Error contract preserved for non-HTTP ---


async def test_http_rejected_by_default() -> None:
    """Wiring smoke: ImageLoader plumbs ``url_policy`` to the validator.

    Validator behavior is covered in ``test_url_validator.py``;
    per-hop SSRF revalidation in ``http/test_http_backends.py``.
    """
    strict_loader = ImageLoader(
        cache_size=4, http_timeout=30.0, url_policy=UrlValidationPolicy()
    )
    with pytest.raises(ValueError, match="scheme|not allowed"):
        await strict_loader.load_image("http://example.com/x.png")


async def test_data_url_invalid_base64_normalized(loader: ImageLoader) -> None:
    """Malformed base64 data URL should raise ValueError."""
    with pytest.raises(ValueError, match="Malformed base64"):
        await loader.load_image("data:image/png;base64,NOT_VALID!!!")


async def test_data_url_non_image_rejected(loader: ImageLoader, caplog) -> None:
    """data: URL with non-image media type should raise ValueError."""
    encoded = base64.b64encode(b"private inline reference" * 1000).decode()
    with pytest.raises(ValueError, match="Data URL must be an image type") as exc_info:
        await loader.load_image(f"data:text/plain;base64,{encoded}")
    _assert_inline_reference_elided(caplog, encoded)
    assert encoded[:32] not in str(exc_info.value)


@pytest.mark.parametrize("escaped", [False, True])
async def test_data_url_accepts_exact_byte_limit(escaped: bool) -> None:
    loader = ImageLoader(max_bytes=len(PNG_BYTES))
    encoded = base64.b64encode(PNG_BYTES).decode()
    if escaped:
        encoded = quote(encoded, safe="")

    image = await loader.load_image(f"data:image/png;base64,{encoded}")

    assert image.size == (2, 2)
    assert image.getpixel((0, 0)) == (255, 0, 0)


@pytest.mark.parametrize("limit_source", ["explicit", "environment"])
async def test_data_url_rejects_oversized_input_before_decode(
    limit_source: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(DYN_MM_MAX_FILE_SIZE_MB, "1")
    if limit_source == "explicit":
        loader = ImageLoader(max_bytes=len(PNG_BYTES) - 1)
        payload = PNG_BYTES
    else:
        loader = ImageLoader()
        payload = PNG_BYTES + b"\0" * (1024 * 1024 + 1 - len(PNG_BYTES))
    encoded = base64.b64encode(payload).decode()
    reference = f"data:image/png;base64,{encoded}"

    with patch.object(
        media_source, "_b64decode", wraps=media_source._b64decode
    ) as decode:
        with pytest.raises(ValueError, match="exceeds the maximum") as exc_info:
            await loader.load_image(reference)

    decode.assert_not_called()
    assert reference not in str(exc_info.value)


# --- HTTP error contract ---


async def test_http_timeout_raises_408(loader: ImageLoader) -> None:
    """A timeout on a user-supplied URL is a client error, so the
    frontend must surface 408 instead of an opaque 500."""
    mock_fetch = _mock_fetch_bytes(side_effect=HttpTimeoutError("timed out"))
    with patch(_FETCH_BYTES_PATH, mock_fetch):
        with pytest.raises(HttpStatusError) as exc_info:
            await loader.load_image("https://example.com/img.png")
        assert exc_info.value.status == 408
        assert "Timeout loading image" in exc_info.value.message
        assert "https://example.com/img.png" in exc_info.value.url


async def test_http_fetch_honors_configured_media_limit(
    loader: ImageLoader, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(DYN_MM_MAX_FILE_SIZE_MB, "1")
    mock_fetch = _mock_fetch_bytes()

    with patch(_FETCH_BYTES_PATH, mock_fetch):
        await loader.load_image("https://example.com/limited.png")

    assert mock_fetch.await_args.kwargs["max_bytes"] == 1024 * 1024


async def test_explicit_media_limit_overrides_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(DYN_MM_MAX_FILE_SIZE_MB, "1")
    loader = ImageLoader(
        max_bytes=2 * 1024 * 1024,
        url_policy=_permissive_policy(),
    )
    mock_fetch = _mock_fetch_bytes()

    with patch(_FETCH_BYTES_PATH, mock_fetch):
        await loader.load_image("https://example.com/explicit-limit.png")

    assert mock_fetch.await_args.kwargs["max_bytes"] == 2 * 1024 * 1024


async def test_http_connection_error_raises_400(loader: ImageLoader) -> None:
    """An unreachable user-supplied URL is a client error, so the
    frontend must surface 400 instead of an opaque 500."""
    mock_fetch = _mock_fetch_bytes(
        side_effect=HttpConnectionError("connection refused")
    )
    with patch(_FETCH_BYTES_PATH, mock_fetch):
        with pytest.raises(HttpStatusError) as exc_info:
            await loader.load_image("https://example.com/img.png")
        assert exc_info.value.status == 400
        assert "Connection error loading image" in exc_info.value.message
        assert "https://example.com/img.png" in exc_info.value.url


@pytest.mark.parametrize("status", [403, 404, 503])
async def test_http_status_error_propagated(loader: ImageLoader, status: int) -> None:
    url = "https://example.com/img.png?signature=SECRET"
    error = HttpStatusError(status, "private origin details: SECRET", url)
    mock_fetch = _mock_fetch_bytes(side_effect=error)
    with patch(_FETCH_BYTES_PATH, mock_fetch):
        with pytest.raises(HttpStatusError) as exc_info:
            await loader.load_image(url)
    raised = exc_info.value
    if status == 503:
        assert raised.status == status
        assert raised is error
    else:
        assert raised.status == 400
        assert raised.__cause__ is error
        assert raised.url == url
        assert raised.message.startswith(f"Image download returned HTTP {status}.")
        assert "resend the image data before retrying" in raised.message
        assert "SECRET" not in raised.message


# --- Retries of a remote fetch ---


def _fetch_bytes_failing_first(*errors: Exception) -> AsyncMock:
    """Return a ``fetch_bytes`` mock that raises ``errors`` in order, then answers."""
    remaining = list(errors)

    async def _fetch(url, timeout, *, policy=None, max_bytes=None):
        if remaining:
            raise remaining.pop(0)
        return PNG_BYTES

    return AsyncMock(side_effect=_fetch)


@pytest.fixture
def no_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the wait between two tries zero, so that the tests do not sleep."""
    monkeypatch.setattr(image_loader_module, "_FETCH_BACKOFF_BASE_S", 0.0)


@pytest.mark.parametrize(
    "failure", ["connection", "timeout", "408", "429", "500", "502", "503", "504"]
)
async def test_fetch_retries_a_fault_that_can_pass(no_backoff, failure) -> None:
    """A fault of the network or of the origin gets another try."""
    url = "https://example.com/img.png"
    error = {
        "connection": HttpConnectionError("connection reset"),
        "timeout": HttpTimeoutError("connect timed out"),
        "408": HttpStatusError(408, "Request Timeout", url),
        "500": HttpStatusError(500, "Internal Server Error", url),
        "502": HttpStatusError(502, "Bad Gateway", url),
        "503": HttpStatusError(503, "Unavailable", url),
        "504": HttpStatusError(504, "Gateway Timeout", url),
        "429": HttpStatusError(429, "Too Many Requests", url),
    }[failure]
    retrying = ImageLoader(url_policy=_permissive_policy(), fetch_attempts=3)
    fetch = _fetch_bytes_failing_first(error)

    with patch(_FETCH_BYTES_PATH, fetch):
        image = await retrying.load_image(url)

    assert image.size == (2, 2)
    assert fetch.await_count == 2


@pytest.mark.parametrize("status", [400, 401, 403, 404])
async def test_fetch_does_not_retry_a_verdict_on_the_link(no_backoff, status) -> None:
    """A second try of a refused link would get the same answer."""
    url = "https://example.com/img.png"
    error = HttpStatusError(status, "Refused", url)
    retrying = ImageLoader(url_policy=_permissive_policy(), fetch_attempts=3)
    fetch = _fetch_bytes_failing_first(error)

    with patch(_FETCH_BYTES_PATH, fetch), pytest.raises(HttpStatusError) as exc_info:
        await retrying.load_image(url)

    if status in il_mod.IMAGE_FETCH_ERROR_MESSAGES:
        assert exc_info.value.status == 400
        assert exc_info.value.__cause__ is error
    else:
        assert exc_info.value is error
    assert fetch.await_count == 1


@pytest.mark.parametrize("final_failure", ["connection", "timeout", "503"])
async def test_fetch_raises_the_last_error_after_all_tries(
    no_backoff, final_failure
) -> None:
    """The error contract of one fetch holds for the last try."""
    retrying = ImageLoader(url_policy=_permissive_policy(), fetch_attempts=3)
    url = "https://example.com/img.png"
    last_error, expected_status = {
        "connection": (HttpConnectionError("third connection failure"), 400),
        "timeout": (HttpTimeoutError("third timeout"), 408),
        "503": (HttpStatusError(503, "third status failure", url), 503),
    }[final_failure]
    fetch = _fetch_bytes_failing_first(
        HttpConnectionError("first failure"),
        HttpTimeoutError("second failure"),
        last_error,
    )

    with patch(_FETCH_BYTES_PATH, fetch), pytest.raises(HttpStatusError) as exc_info:
        await retrying.load_image(url)

    assert exc_info.value.status == expected_status
    assert (
        exc_info.value if expected_status == 503 else exc_info.value.__cause__
    ) is last_error
    assert fetch.await_count == 3


@pytest.fixture
def scripted_origin(monkeypatch: pytest.MonkeyPatch):
    """Serve the answers of ``state.script`` on loopback, one per request.

    An answer is ``(wait, status)``: the server waits ``wait`` seconds and then
    sends ``status``. A 200 carries a PNG, and a 302 sends the client to the
    same link again. A wait of ``None`` holds the response until cleanup.
    ``state.requests`` counts the requests that arrived.
    """
    for name in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("DYN_HTTP_TIMEOUT", raising=False)
    state = SimpleNamespace(
        script=[], requests=0, url="", on_request=lambda count: None
    )
    lock = threading.Lock()
    done = threading.Event()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - http.server API
            with lock:
                state.requests += 1
                wait, status = state.script.pop(0)
                state.on_request(state.requests)
            done.wait(wait)
            body = PNG_BYTES if status == 200 else b""
            try:
                self.send_response(status)
                if status == 302:
                    self.send_header("Location", state.url)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass  # the client gave up

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    ).start()
    state.url = f"http://127.0.0.1:{server.server_address[1]}/img.png"
    try:
        yield state
    finally:
        done.set()
        server.shutdown()
        server.server_close()


# The tests below build a real connector, and aiohttp then warns that
# enable_cleanup_closed does nothing on Python 3.12.7 and later.
_allows_cleanup_closed_notice = pytest.mark.filterwarnings(
    "ignore:enable_cleanup_closed ignored because:DeprecationWarning"
)


@_allows_cleanup_closed_notice
@pytest.mark.timeout(10)
async def test_fetch_retries_a_503_of_a_real_origin(
    no_backoff, scripted_origin
) -> None:
    """The loader and the HTTP client together get the image at the second try."""
    scripted_origin.script = [(0.0, 503), (0.0, 200)]
    retrying = ImageLoader(url_policy=_permissive_policy(), fetch_attempts=3)

    image = await retrying.load_image(scripted_origin.url)

    assert image.size == (2, 2)
    assert scripted_origin.requests == 2


@_allows_cleanup_closed_notice
@pytest.mark.timeout(10)
async def test_fetch_tries_fit_in_the_timeout_override(
    no_backoff, scripted_origin, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``DYN_HTTP_TIMEOUT`` bounds all tries together, not each try again."""
    monkeypatch.setenv("DYN_HTTP_TIMEOUT", "1.0")
    scripted_origin.script = [(None, 200)]
    retrying = ImageLoader(
        http_timeout=30.0, url_policy=_permissive_policy(), fetch_attempts=3
    )

    with pytest.raises(HttpStatusError) as exc_info:
        await retrying.load_image(scripted_origin.url)

    assert exc_info.value.status == 408
    assert scripted_origin.requests == 1


@_allows_cleanup_closed_notice
@pytest.mark.timeout(10)
async def test_fetch_retries_without_a_deadline_when_the_timeout_is_off(
    no_backoff, scripted_origin, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A time limit of 0 means no limit to the HTTP client, and to the tries."""
    monkeypatch.setenv("DYN_HTTP_TIMEOUT", "0")
    scripted_origin.script = [(0.0, 503), (0.0, 200)]
    retrying = ImageLoader(url_policy=_permissive_policy(), fetch_attempts=3)

    image = await retrying.load_image(scripted_origin.url)

    assert image.size == (2, 2)
    assert scripted_origin.requests == 2


@_allows_cleanup_closed_notice
@pytest.mark.timeout(10)
async def test_fetch_cancels_redirected_retry_when_shared_deadline_expires(
    no_backoff, scripted_origin, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Expire the real outer timeout only after the redirect target is reached."""
    loop = asyncio.get_running_loop()
    final_hop = asyncio.Event()
    limits = []
    timeout_at = asyncio.timeout_at

    def capture_timeout(deadline):
        limit = timeout_at(deadline)
        limits.append(limit)
        return limit

    def on_request(count):
        if count == 3:
            loop.call_soon_threadsafe(final_hop.set)

    monkeypatch.setattr(
        image_loader_module,
        "asyncio",
        SimpleNamespace(**{**vars(asyncio), "timeout_at": capture_timeout}),
    )
    scripted_origin.on_request = on_request
    scripted_origin.script = [(0.0, 503), (0.0, 302), (None, 200)]
    retrying = ImageLoader(
        http_timeout=60.0, url_policy=_permissive_policy(), fetch_attempts=3
    )
    task = asyncio.create_task(retrying.load_image(scripted_origin.url))
    try:
        await final_hop.wait()
        assert len(limits) == 1
        assert limits[0].when() is not None
        limits[0].reschedule(loop.time())
        with pytest.raises(HttpStatusError) as exc_info:
            await task
        assert exc_info.value.status == 408
        assert isinstance(exc_info.value.__cause__, HttpTimeoutError)
        assert scripted_origin.requests == 3
        assert limits[0].expired()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_fetch_with_one_attempt_is_one_call_of_the_client() -> None:
    """Retries turned off leave the fetch as it was: one call, its own timeout."""
    single = ImageLoader(
        http_timeout=30.0, url_policy=_permissive_policy(), fetch_attempts=1
    )
    fetch = _mock_fetch_bytes(side_effect=HttpStatusError(503, "Unavailable", "u"))

    with patch(_FETCH_BYTES_PATH, fetch), pytest.raises(HttpStatusError):
        await single.load_image("https://example.com/img.png")

    assert fetch.await_count == 1
    assert fetch.await_args.args[1] == 30.0


async def test_successful_retry_does_not_warn(no_backoff, caplog) -> None:
    url = "https://example.com/ref.png?sig=private-token"
    retrying = ImageLoader(url_policy=_permissive_policy(), fetch_attempts=2)
    fetch = _fetch_bytes_failing_first(HttpConnectionError(f"Connection failed: {url}"))

    with caplog.at_level(logging.WARNING), patch(_FETCH_BYTES_PATH, fetch):
        image = await retrying.load_image(url)

    assert image.size == (2, 2)
    assert fetch.await_count == 2
    assert caplog.records == []


async def test_exhausted_retries_log_one_redacted_error(no_backoff, caplog) -> None:
    url = "https://example.com/ref.png?sig=private-token"
    retrying = ImageLoader(url_policy=_permissive_policy(), fetch_attempts=2)
    fetch = _fetch_bytes_failing_first(
        HttpConnectionError(f"First connection failed: {url}"),
        HttpConnectionError(f"Last connection failed: {url}"),
    )

    with (
        caplog.at_level(logging.WARNING),
        patch(_FETCH_BYTES_PATH, fetch),
        pytest.raises(HttpStatusError),
    ):
        await retrying.load_image(url)

    assert fetch.await_count == 2
    assert len(caplog.records) == 1
    assert caplog.records[0].levelno == logging.ERROR
    assert "HttpConnectionError loading image" in caplog.text
    assert "private-token" not in caplog.text


@pytest.mark.parametrize("value", ["0", "-1", "two"])
async def test_fetch_attempts_env_rejects_invalid_value(
    monkeypatch: pytest.MonkeyPatch, value
) -> None:
    monkeypatch.setenv("DYN_MM_IMAGE_FETCH_ATTEMPTS", value)
    with pytest.raises(ValueError, match="DYN_MM_IMAGE_FETCH_ATTEMPTS"):
        ImageLoader(url_policy=_permissive_policy())


@pytest.mark.parametrize(
    "failure",
    [
        "status",
        "timeout",
        "connection",
        "configuration",
        "transport",
        "validation",
        "decode",
        "empty",
        "unsupported",
    ],
)
async def test_http_failure_logs_redact_reference(
    loader: ImageLoader, caplog, failure
) -> None:
    url = "https://example.com/ref.png?sig=private-token&padding=" + "x" * 2000
    errors = {
        "status": HttpStatusError(503, "Unavailable", url),
        "timeout": HttpTimeoutError(f"Timed out: {url}"),
        "connection": HttpConnectionError(f"Connection failed: {url}"),
        "configuration": HttpConfigurationError(f"Proxy rejected: {url}"),
        "transport": HttpError(f"Transport failed: {url}"),
        "validation": UrlValidationError(f"Redirect rejected: {url}"),
        "decode": OSError(f"Decode failed: {url}"),
    }
    expected_type = type(errors[failure]) if failure in errors else ValueError
    expected_status = {
        "status": 503,
        "timeout": 408,
        "connection": 400,
        "decode": 400,
        "unsupported": 415,
    }.get(failure)
    if expected_status is not None:
        expected_type = HttpStatusError
    fetch = AsyncMock(return_value=b"" if failure == "empty" else b"not an image")
    if failure == "decode":
        loader._open_image = AsyncMock(side_effect=errors[failure])
    elif failure in errors:
        fetch.side_effect = errors[failure]

    with patch(_FETCH_BYTES_PATH, fetch), pytest.raises(expected_type) as exc_info:
        await loader.load_image(url)

    if expected_status is not None:
        assert exc_info.value.status == expected_status
    if failure in errors and failure not in ("timeout", "connection", "decode"):
        assert exc_info.value is errors[failure]
    fetch.assert_awaited_once()
    assert fetch.await_args.args[0] == url
    assert caplog.records
    assert "private-token" not in caplog.text
    assert all(len(record.getMessage()) < 512 for record in caplog.records)


@pytest.mark.parametrize("error_type", [HttpStatusError, OSError])
async def test_http_batch_logs_redact_reference(
    loader: ImageLoader, caplog, error_type
) -> None:
    url = "https://example.com/ref.png?sig=private-token&padding=" + "x" * 2000
    if error_type is HttpStatusError:
        error = HttpStatusError(503, f"Unavailable: {url}", url)
    else:
        error = OSError(f"Decode failed: {url}")
    caplog.set_level(logging.DEBUG, logger="dynamo.common.multimodal.image_loader")

    with patch(_FETCH_BYTES_PATH, _mock_fetch_bytes(side_effect=error)):
        with pytest.raises(Exception) as exc_info:
            await loader.load_image_batch([{URL_VARIANT_KEY: url}])

    if error_type is HttpStatusError:
        assert exc_info.value is error
    else:
        assert not isinstance(exc_info.value, ValueError)
        assert "Decode failed" in str(exc_info.value)
    assert caplog.records
    assert "private-token" not in caplog.text
    assert all(len(record.getMessage()) < 512 for record in caplog.records)


# --- Cache behavior ---


async def test_cache_hit_skips_fetch(loader: ImageLoader) -> None:
    """A cached image should be returned without making an HTTP request."""
    img = Image.new("RGB", (2, 2))
    loader._image_cache["https://example.com/img.png"] = img

    result = await loader.load_image("https://example.com/img.png")
    assert result is img


def _png_bytes_of(color: tuple[int, int, int]) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (2, 2), color).save(buf, format="PNG")
    return buf.getvalue()


async def test_case_differing_paths_do_not_share_cache_entry(
    loader: ImageLoader,
) -> None:
    """Path case is part of the origin resource identity."""

    async def _fetch(url: str, *args, **kwargs) -> bytes:
        color = (255, 0, 0) if "Cat" in url else (0, 0, 255)
        return _png_bytes_of(color)

    mock_fetch = AsyncMock(side_effect=_fetch)
    with patch(_FETCH_BYTES_PATH, mock_fetch):
        first = await loader.load_image("https://example.com/Cat.png")
        second = await loader.load_image("https://example.com/cat.png")

    assert mock_fetch.call_count == 2
    assert first.getpixel((0, 0)) == (255, 0, 0)
    assert second.getpixel((0, 0)) == (0, 0, 255)


async def test_trailing_semicolon_path_does_not_share_cache_entry(
    loader: ImageLoader,
) -> None:
    """A trailing semicolon must survive URL parsing in the cache key."""

    async def _fetch(url: str, *args, **kwargs) -> bytes:
        color = (255, 0, 0) if url.endswith(";") else (0, 0, 255)
        return _png_bytes_of(color)

    mock_fetch = AsyncMock(side_effect=_fetch)
    with patch(_FETCH_BYTES_PATH, mock_fetch):
        first = await loader.load_image("https://example.com/img.png;")
        second = await loader.load_image("https://example.com/img.png")

    assert mock_fetch.call_count == 2
    assert first.getpixel((0, 0)) == (255, 0, 0)
    assert second.getpixel((0, 0)) == (0, 0, 255)


async def test_trailing_semicolon_path_does_not_dedupe_inflight() -> None:
    """Disabling the LRU isolates the in-flight key from cache eviction behavior."""

    # cache_size=0 turns caching off, leaving _inflight as the only dedup, so
    # this covers the concurrent path independently of the LRU.
    uncached_loader = ImageLoader(
        cache_size=0, http_timeout=30.0, url_policy=_permissive_policy()
    )

    async def _fetch(url: str, *args, **kwargs) -> bytes:
        await asyncio.sleep(0.05)
        return _png_bytes_of((255, 0, 0) if url.endswith(";") else (0, 0, 255))

    mock_fetch = AsyncMock(side_effect=_fetch)
    with patch(_FETCH_BYTES_PATH, mock_fetch):
        first, second = await asyncio.gather(
            uncached_loader.load_image("https://example.com/img.png;"),
            uncached_loader.load_image("https://example.com/img.png"),
        )

    assert mock_fetch.call_count == 2
    assert first.getpixel((0, 0)) == (255, 0, 0)
    assert second.getpixel((0, 0)) == (0, 0, 255)


async def test_case_differing_queries_do_not_share_cache_entry(
    loader: ImageLoader,
) -> None:
    """Query case can select different origin resources."""

    async def _fetch(url: str, *args, **kwargs) -> bytes:
        color = (255, 0, 0) if "v=A" in url else (0, 0, 255)
        return _png_bytes_of(color)

    mock_fetch = AsyncMock(side_effect=_fetch)
    with patch(_FETCH_BYTES_PATH, mock_fetch):
        first = await loader.load_image("https://example.com/img.png?v=A")
        second = await loader.load_image("https://example.com/img.png?v=a")

    assert mock_fetch.call_count == 2
    assert first.getpixel((0, 0)) == (255, 0, 0)
    assert second.getpixel((0, 0)) == (0, 0, 255)


async def test_case_differing_userinfo_do_not_share_cache_entry(
    loader: ImageLoader,
) -> None:
    """HTTP credentials are case-sensitive and must not be folded."""

    async def _fetch(url: str, *args, **kwargs) -> bytes:
        color = (255, 0, 0) if "User:Token@" in url else (0, 0, 255)
        return _png_bytes_of(color)

    mock_fetch = AsyncMock(side_effect=_fetch)
    with patch(_FETCH_BYTES_PATH, mock_fetch):
        first = await loader.load_image("https://User:Token@example.com/img.png")
        second = await loader.load_image("https://user:token@example.com/img.png")

    assert mock_fetch.call_count == 2
    assert first.getpixel((0, 0)) == (255, 0, 0)
    assert second.getpixel((0, 0)) == (0, 0, 255)


async def test_case_differing_ipv6_zone_ids_do_not_share_cache_entry(
    loader: ImageLoader,
) -> None:
    """IPv6 zone identifiers are case-sensitive interface names."""

    async def _fetch(url: str, *args, **kwargs) -> bytes:
        color = (255, 0, 0) if "%25ETH0" in url else (0, 0, 255)
        return _png_bytes_of(color)

    mock_fetch = AsyncMock(side_effect=_fetch)
    with patch(_FETCH_BYTES_PATH, mock_fetch):
        first = await loader.load_image("https://[fe80::1%25ETH0]/img.png")
        second = await loader.load_image("https://[fe80::1%25eth0]/img.png")

    assert mock_fetch.call_count == 2
    assert first.getpixel((0, 0)) == (255, 0, 0)
    assert second.getpixel((0, 0)) == (0, 0, 255)


async def test_scheme_and_host_case_still_share_cache_entry(
    loader: ImageLoader,
) -> None:
    """Only scheme and host case are normalized for equivalent origins."""

    mock_fetch = _mock_fetch_bytes()
    with patch(_FETCH_BYTES_PATH, mock_fetch):
        first = await loader.load_image("https://EXAMPLE.com/img.png")
        second = await loader.load_image("https://example.com/img.png")

    assert mock_fetch.call_count == 1
    assert first is second


async def test_fragment_is_excluded_from_cache_key(loader: ImageLoader) -> None:
    """Fragments are not sent to the origin and therefore share an entry."""

    mock_fetch = _mock_fetch_bytes()
    with patch(_FETCH_BYTES_PATH, mock_fetch):
        first = await loader.load_image("https://example.com/img.png#A")
        second = await loader.load_image("https://example.com/img.png#a")

    assert mock_fetch.call_count == 1
    assert first is second


async def test_leading_whitespace_does_not_collide_with_other_host(
    loader: ImageLoader,
) -> None:
    """Parser-stripped leading controls must not shift host boundaries."""

    async def _fetch(url: str, *args, **kwargs) -> bytes:
        color = (255, 0, 0) if "example.comm" in url else (0, 0, 255)
        return _png_bytes_of(color)

    mock_fetch = AsyncMock(side_effect=_fetch)
    with patch(_FETCH_BYTES_PATH, mock_fetch):
        first = await loader.load_image("https://example.comm/A")
        second = await loader.load_image("\nhttps://example.com/A")

    assert mock_fetch.call_count == 2
    assert first.getpixel((0, 0)) == (255, 0, 0)
    assert second.getpixel((0, 0)) == (0, 0, 255)


async def test_http_cache_logs_redact_without_changing_cache_keys(
    loader: ImageLoader, caplog
) -> None:
    url = "https://example.com/ref.png?sig=private-token&padding=" + "x" * 2000
    other_url = url.replace("private-token", "other-private-token")
    caplog.set_level(logging.DEBUG, logger="dynamo.common.multimodal.image_loader")
    with patch(_FETCH_BYTES_PATH, _mock_fetch_bytes()) as fetch:
        first = await loader.load_image(url)
        assert await loader.load_image(url) is first
        assert await loader.load_image(other_url) is not first

    assert [call.args[0] for call in fetch.await_args_list] == [url, other_url]
    assert caplog.records
    assert "private-token" not in caplog.text
    assert all(len(record.getMessage()) < 512 for record in caplog.records)


def _make_svg_bytes() -> bytes:
    return b"<svg xmlns='http://www.w3.org/2000/svg' width='10' height='10'/>"


def _assert_inline_reference_elided(caplog, encoded: str) -> None:
    assert caplog.records
    assert encoded[:32] not in caplog.text
    assert "payload elided" in caplog.text
    assert all(len(record.getMessage()) < 512 for record in caplog.records)


async def test_multi_picture_jpeg_loads_primary_frame(loader: ImageLoader) -> None:
    primary = Image.new("RGB", (4, 3), color="red")
    buf = BytesIO()
    primary.save(
        buf,
        format="MPO",
        save_all=True,
        append_images=[Image.new("RGB", (2, 2), color="blue")],
    )
    encoded = base64.b64encode(buf.getvalue()).decode()

    image = await loader.load_image(f"data:image/jpeg;base64,{encoded}")

    assert image.mode == "RGB"
    assert image.size == (4, 3)
    assert image.getpixel((0, 0))[0] > 200


@pytest.mark.parametrize("fmt", ["GIF", "BMP", "TIFF"])
async def test_pillow_format_outside_allowlist_raises_415(
    loader: ImageLoader, fmt: str
) -> None:
    buf = BytesIO()
    Image.new("RGB", (4, 3), color="red").save(buf, format=fmt)
    encoded = base64.b64encode(buf.getvalue()).decode()

    with pytest.raises(HttpStatusError) as exc_info:
        await loader.load_image(f"data:image/{fmt.lower()};base64,{encoded}")
    assert exc_info.value.status == 415


async def test_unsupported_format_url_raises_415(loader: ImageLoader) -> None:
    """Fetching a URL that returns an unsupported image format (e.g. SVG) should raise
    HttpStatusError with status 415, not 500."""
    mock_fetch = _mock_fetch_bytes(content=_make_svg_bytes())
    with patch(_FETCH_BYTES_PATH, mock_fetch):
        with pytest.raises(HttpStatusError) as exc_info:
            await loader.load_image("https://example.com/image.svg")
        assert exc_info.value.status == 415


async def test_unsupported_format_data_url_raises_415(loader: ImageLoader) -> None:
    """A data: URL carrying an SVG payload should raise HttpStatusError 415."""
    svg_b64 = base64.b64encode(_make_svg_bytes()).decode()
    with pytest.raises(HttpStatusError) as exc_info:
        await loader.load_image(f"data:image/svg+xml;base64,{svg_b64}")
    assert exc_info.value.status == 415


async def test_unsupported_format_batch_url_raises_415(loader: ImageLoader) -> None:
    """The batch path must preserve the 415 status instead of collapsing it into a
    generic Exception. This is the path the frontend actually drives, so the status
    has to survive load_image_batch's exception aggregation."""
    mock_fetch = _mock_fetch_bytes(content=_make_svg_bytes())
    with patch(_FETCH_BYTES_PATH, mock_fetch):
        with pytest.raises(HttpStatusError) as exc_info:
            await loader.load_image_batch(
                [{URL_VARIANT_KEY: "https://example.com/image.svg"}]
            )
        assert exc_info.value.status == 415


async def test_uuid_only_image_slots_preserve_batch_alignment(
    loader: ImageLoader,
) -> None:
    first = Image.new("RGB", (1, 1), color="red")
    second = Image.new("RGB", (1, 1), color="blue")
    loader.load_image = AsyncMock(  # type: ignore[method-assign]
        side_effect=[first, second]
    )

    images = await loader.load_image_batch(
        [
            {"Url": "https://example.com/first.png"},
            {"UuidOnly": "cached-image"},
            {"Url": "https://example.com/second.png"},
        ],
        preserve_uuid_slots=True,
    )

    assert images == [first, None, second]


async def test_uuid_only_image_slots_require_opt_in(loader: ImageLoader) -> None:
    with pytest.raises(RuntimeError, match="preserve_uuid_slots=True"):
        await loader.load_image_batch([{"UuidOnly": "cached-image"}])


async def test_batch_propagates_cancellation(loader: ImageLoader) -> None:
    loader.load_image = AsyncMock(  # type: ignore[method-assign]
        side_effect=asyncio.CancelledError
    )

    with pytest.raises(asyncio.CancelledError):
        await loader.load_image_batch(
            [{URL_VARIANT_KEY: "https://example.com/image.png"}]
        )


async def test_frontend_decoded_grayscale_image_is_converted_to_rgb(
    loader: ImageLoader,
) -> None:
    loader._nixl_connector = object()
    grayscale = np.full((2, 3, 1), 127, dtype=np.uint8)

    with patch(
        "dynamo.common.multimodal.image_loader.read_decoded_media_via_nixl",
        new=AsyncMock(return_value=grayscale),
    ):
        image = await loader._read_and_convert_nixl_image({})

    assert image.mode == "RGB"
    assert image.size == (3, 2)
    assert image.getpixel((0, 0)) == (127, 127, 127)


# 2x1 RGBA: an opaque red pixel, then a fully transparent pixel whose stored colour is black.
_RGBA_PIXELS = ((255, 0, 0, 255), (0, 0, 0, 0))


def _rgba_png_bytes() -> bytes:
    image = Image.new("RGBA", (2, 1))
    image.putdata(_RGBA_PIXELS)
    buf = BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


async def _load_rgba(loader: ImageLoader, source: str) -> Image.Image:
    content = _rgba_png_bytes()
    if source == "data":
        encoded = base64.b64encode(content).decode()
        return await loader.load_image(f"data:image/png;base64,{encoded}")
    if source == "http":
        with patch(_FETCH_BYTES_PATH, _mock_fetch_bytes(content)):
            return await loader.load_image("https://example.com/logo.png")
    # The frontend decoder hands RGBA pixels over NIXL as an (H, W, 4) uint8 array.
    loader._nixl_connector = object()
    decoded = np.array([_RGBA_PIXELS], dtype=np.uint8)
    with patch(
        "dynamo.common.multimodal.image_loader.read_decoded_media_via_nixl",
        new=AsyncMock(return_value=decoded),
    ):
        return await loader._read_and_convert_nixl_image({})


async def test_frontend_decoded_read_keeps_alpha_channel() -> None:
    """The NIXL read returns all four channels, so the loader's conversion sees the alpha."""
    decoded_meta = {
        "nixl_metadata": "metadata",
        "nixl_descriptor": {"addr": 1, "size": 16},
        "shape": [2, 2, 4],
    }

    array = await read_decoded_media_via_nixl(AsyncMock(), decoded_meta)

    assert array.shape == (2, 2, 4)


@pytest.mark.parametrize("source", ["data", "http", "decoded"])
async def test_default_conversion_drops_alpha(loader: ImageLoader, source: str) -> None:
    """A backend that passes no to_rgb keeps Pillow's convert("RGB") on every path."""
    image = await _load_rgba(loader, source)

    assert image.mode == "RGB"
    assert [image.getpixel((0, 0)), image.getpixel((1, 0))] == [(255, 0, 0), (0, 0, 0)]


@pytest.mark.parametrize("source", ["data", "http", "decoded"])
async def test_to_rgb_receives_alpha_on_every_path(source: str) -> None:
    """A backend's conversion sees the decoded image with its alpha, and owns the result."""
    seen: list[tuple[str, tuple[int, ...]]] = []

    def to_rgb(image: Image.Image) -> Image.Image:
        seen.append((image.mode, image.getpixel((1, 0))))
        return Image.new("RGB", image.size, (1, 2, 3))

    loader = ImageLoader(url_policy=_permissive_policy(), to_rgb=to_rgb)
    image = await _load_rgba(loader, source)

    assert seen == [("RGBA", (0, 0, 0, 0))]
    assert image.getpixel((1, 0)) == (1, 2, 3)


async def test_per_call_to_rgb_bypasses_the_in_process_cache(
    loader: ImageLoader,
) -> None:
    """A request-specific conversion neither reads nor fills the converted-image cache."""
    url = "https://example.com/transparent.png"
    custom = Image.new("RGB", (2, 1), (255, 0, 0))
    mock_fetch = _mock_fetch_bytes(content=_rgba_png_bytes())
    with patch(_FETCH_BYTES_PATH, mock_fetch):
        default = await loader.load_image(url)
        converted = await loader.load_image(url, to_rgb=lambda image: custom)
        cached = await loader.load_image(url)

    assert converted is custom
    assert cached is default
    assert mock_fetch.call_count == 2


async def test_per_call_to_rgb_bypasses_the_data_url_cache() -> None:
    """A request-specific conversion neither reads nor fills the inline-image cache."""
    loader = ImageLoader(cache_size=4, session_scoped_cache=False)
    reference = f"data:image/png;base64,{base64.b64encode(_rgba_png_bytes()).decode()}"
    custom = Image.new("RGB", (2, 1), (255, 0, 0))

    before = await loader.load_image(reference, to_rgb=lambda image: custom)
    default = await loader.load_image(reference)
    after = await loader.load_image(reference, to_rgb=lambda image: custom)

    assert before is custom
    assert default is not custom
    assert after is custom
    assert await loader.load_image(reference) is default


async def test_to_rgb_runs_on_shared_cache_hit(monkeypatch) -> None:
    """The shared cache holds encoded bytes, so a hit still goes through the conversion."""
    _enable_shared_image_cache(monkeypatch)
    client = AsyncMock()
    client.get.return_value = _rgba_png_bytes()
    seen: list[str] = []

    def to_rgb(image: Image.Image) -> Image.Image:
        seen.append(image.mode)
        return image.convert("RGB")

    with (
        patch(_REDIS_CLUSTER_FACTORY_PATH, return_value=client),
        patch(_FETCH_BYTES_PATH, _mock_fetch_bytes()) as origin_fetch,
    ):
        loader = ImageLoader(url_policy=_permissive_policy(), to_rgb=to_rgb)
        await loader.load_image("https://example.com/logo.png")

    origin_fetch.assert_not_called()
    assert seen == ["RGBA"]


async def test_per_call_to_rgb_runs_on_shared_cache_hit(monkeypatch) -> None:
    """A request-specific conversion still reads the shared cache of encoded bytes."""
    _enable_shared_image_cache(monkeypatch)
    client = AsyncMock()
    client.get.return_value = _rgba_png_bytes()
    seen: list[str] = []

    def to_rgb(image: Image.Image) -> Image.Image:
        seen.append(image.mode)
        return image.convert("RGB")

    with (
        patch(_REDIS_CLUSTER_FACTORY_PATH, return_value=client),
        patch(_FETCH_BYTES_PATH, _mock_fetch_bytes()) as origin_fetch,
    ):
        loader = ImageLoader(url_policy=_permissive_policy())
        await loader.load_image("https://example.com/logo.png", to_rgb=to_rgb)

    origin_fetch.assert_not_called()
    assert seen == ["RGBA"]


async def test_truncated_image_is_rejected_when_to_rgb_returns_its_argument() -> None:
    """The loader decodes before converting, so a conversion cannot hide truncated data."""
    buf = BytesIO()
    Image.new("RGB", (64, 64), (10, 20, 30)).save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()[:-40]).decode()
    loader = ImageLoader(url_policy=_permissive_policy(), to_rgb=lambda image: image)

    with pytest.raises(HttpStatusError) as exc_info:
        await loader.load_image(f"data:image/png;base64,{encoded}")

    assert exc_info.value.status == 400


async def test_unsupported_format_batch_data_url_raises_415(
    loader: ImageLoader, caplog
) -> None:
    """The batch path must preserve the 415 status for data: URLs as well."""
    caplog.set_level(logging.DEBUG, logger="dynamo.common.multimodal.image_loader")
    svg_b64 = base64.b64encode(_make_svg_bytes()).decode()
    with pytest.raises(HttpStatusError) as exc_info:
        await loader.load_image_batch(
            [{URL_VARIANT_KEY: f"data:image/svg+xml;base64,{svg_b64}"}]
        )
    assert exc_info.value.status == 415
    _assert_inline_reference_elided(caplog, svg_b64)


# --- SSRF / URL-validation error contract ---


# Cloud metadata IP (link-local) -- the canonical SSRF target; rejected as a
# blocked IP literal before any DNS/connect, so this test makes no network call.
_METADATA_IP_URL = "https://169.254.169.254/latest/meta-data/"


async def test_ssrf_blocked_batch_url_raises_url_validation_error() -> None:
    """An SSRF-blocked URL must escape load_image_batch as UrlValidationError (a
    ValueError -> 4xx), not the bare Exception the aggregator used to raise (500)."""
    strict_loader = ImageLoader(
        cache_size=4, http_timeout=30.0, url_policy=UrlValidationPolicy()
    )
    with pytest.raises(UrlValidationError, match="blocked range"):
        await strict_loader.load_image_batch([{URL_VARIANT_KEY: _METADATA_IP_URL}])


async def test_url_validation_error_from_fetch_preserved(
    loader: ImageLoader,
) -> None:
    """A UrlValidationError raised mid-fetch (redirect revalidation) must survive
    _fetch_and_process's except branch, not be flattened to a plain ValueError."""
    error = UrlValidationError("Too many redirects (max=3)")
    mock_fetch = _mock_fetch_bytes(side_effect=error)
    with patch(_FETCH_BYTES_PATH, mock_fetch):
        with pytest.raises(UrlValidationError, match="Too many redirects") as exc_info:
            await loader.load_image_batch(
                [{URL_VARIANT_KEY: "https://example.com/img.png"}]
            )

    assert exc_info.value is error


@pytest.mark.parametrize(
    "client_error",
    [
        UrlValidationError("blocked host"),
        HttpStatusError(415, "Unsupported Media Type", "https://example.com/x.svg"),
    ],
)
async def test_image_batch_prioritizes_typed_client_error(
    loader: ImageLoader, client_error: Exception
) -> None:
    """A concurrent decode failure cannot erase a terminal client verdict."""
    loader.load_image = AsyncMock(
        side_effect=[RuntimeError("decode failed"), client_error]
    )

    with pytest.raises(type(client_error)) as exc_info:
        await loader.load_image_batch(
            [
                {URL_VARIANT_KEY: "https://example.com/bad.png"},
                {URL_VARIANT_KEY: "https://example.com/rejected.png"},
            ]
        )

    assert exc_info.value is client_error


@pytest.mark.parametrize(
    "bad_url",
    [
        "data:image/png;base64,not!!!base64!!!",
        "data:image/png,abc",
    ],
    ids=["invalid-base64", "missing-base64-marker"],
)
async def test_malformed_data_url_batch_raises_value_error(
    loader: ImageLoader, bad_url: str
) -> None:
    """A malformed data: URI is a client error. The batch path must preserve
    ValueError — the bindings map it to Backend(InvalidArgument) → 4xx."""
    with pytest.raises(ValueError) as exc_info:
        await loader.load_image_batch([{URL_VARIANT_KEY: bad_url}])

    assert not isinstance(exc_info.value, UrlValidationError)
    assert "Failed to decode image" in str(exc_info.value)


async def test_unexpected_decoder_error_not_wrapped_as_value_error(
    loader: ImageLoader, caplog
) -> None:
    """An unexpected decoder failure must not be
    classified as a client validation error: it propagates unchanged from
    load_image and the batch path folds it into a generic Exception, so the
    frontend answers 500, not 400."""
    loader._open_image = AsyncMock(  # type: ignore[method-assign]
        side_effect=RuntimeError("decode engine fault")
    )

    with pytest.raises(RuntimeError, match="decode engine fault"):
        await loader.load_image("data:image/png;base64,aGVsbG8=")

    with pytest.raises(Exception) as exc_info:
        await loader.load_image_batch(
            [{URL_VARIANT_KEY: "data:image/png;base64,aGVsbG8="}]
        )
    assert not isinstance(exc_info.value, ValueError)
    assert "decode engine fault" in str(exc_info.value)
    _assert_inline_reference_elided(caplog, "aGVsbG8=")


async def test_truncated_data_url_batch_raises_400(loader: ImageLoader, caplog) -> None:
    """Truncated image bytes are malformed client input, not a server fault:
    the batch path should return 400."""
    img = Image.new("RGB", (64, 64), color="red")
    buf = BytesIO()
    img.save(buf, format="JPEG")
    encoded = base64.b64encode(buf.getvalue()[:-20]).decode()
    truncated_url = f"data:image/jpeg;base64,{encoded}"

    with pytest.raises(HttpStatusError) as exc_info:
        await loader.load_image_batch([{URL_VARIANT_KEY: truncated_url}])
    assert exc_info.value.status == 400
    assert "Invalid or truncated image data" in exc_info.value.message
    _assert_inline_reference_elided(caplog, encoded)


@pytest.mark.parametrize(
    "error",
    [
        OSError(errno.EMFILE, "Too many open files"),
        # Pillow's ImageFile.load raises this, without errno, when the codec
        # cannot allocate memory.
        OSError("out of memory when reading image file"),
    ],
    ids=["emfile", "pillow_codec_oom"],
)
async def test_unexpected_http_decoder_error_not_wrapped_as_value_error(
    loader: ImageLoader, error: OSError
) -> None:
    """Host resource exhaustion while decoding a fetched image must not be
    classified as a client error: it propagates unchanged from load_image
    and the batch path folds it into a generic Exception, so the frontend
    answers 500, not 400.
    """
    loader._open_image = AsyncMock(side_effect=error)  # type: ignore[method-assign]
    mock_fetch = _mock_fetch_bytes()

    with patch(_FETCH_BYTES_PATH, mock_fetch):
        with pytest.raises(OSError) as raised:
            await loader.load_image("https://example.com/img.png")
        assert raised.value is error

        with pytest.raises(Exception) as exc_info:
            await loader.load_image_batch(
                [{URL_VARIANT_KEY: "https://example.com/img.png"}]
            )
    assert not isinstance(exc_info.value, (ValueError, HttpStatusError))
    assert str(error) in str(exc_info.value)


def _truncated_jpeg_bytes() -> bytes:
    """Pillow identifies these bytes, then raises OSError while decoding."""
    buf = BytesIO()
    Image.new("RGB", (64, 64), color="red").save(buf, format="JPEG")
    return buf.getvalue()[:-20]


def _broken_png_chunk_bytes() -> bytes:
    """A short IDAT length makes Pillow read a chunk header from inside the
    image data, so decoding raises SyntaxError ("broken PNG file")."""
    idat = PNG_BYTES.find(b"IDAT")
    (length,) = struct.unpack(">I", PNG_BYTES[idat - 4 : idat])
    return PNG_BYTES[: idat - 4] + struct.pack(">I", length - 8) + PNG_BYTES[idat:]


@pytest.mark.parametrize(
    "content",
    [_truncated_jpeg_bytes(), _broken_png_chunk_bytes()],
    ids=["truncated_jpeg", "broken_png_chunk"],
)
async def test_corrupt_http_image_raises_400(
    loader: ImageLoader, content: bytes
) -> None:
    """A fetched image that Pillow identifies but cannot decode is malformed
    client input, as for the same bytes in a data: URL: both load_image and
    the batch path raise 400."""
    with patch(_FETCH_BYTES_PATH, _mock_fetch_bytes(content=content)):
        with pytest.raises(HttpStatusError) as exc_info:
            await loader.load_image("https://example.com/img")
        assert exc_info.value.status == 400
        assert exc_info.value.message == "Invalid or truncated image data"

        with pytest.raises(HttpStatusError) as exc_info:
            await loader.load_image_batch(
                [{URL_VARIANT_KEY: "https://example.com/img"}]
            )
        assert exc_info.value.status == 400
        assert exc_info.value.message == "Invalid or truncated image data"

    with pytest.raises(HttpStatusError) as exc_info:
        await loader.load_image(
            "data:image/png;base64," + base64.b64encode(content).decode()
        )
    assert exc_info.value.status == 400
    assert exc_info.value.message == "Invalid or truncated image data"


async def test_cache_is_lru_not_fifo(loader: ImageLoader) -> None:
    """Accessing a cached entry should protect it from eviction (LRU, not FIFO)."""
    loader._cache_size = 3
    mock_fetch = _mock_fetch_bytes()

    with patch(_FETCH_BYTES_PATH, mock_fetch):
        await loader.load_image("https://example.com/a.png")
        await loader.load_image("https://example.com/b.png")
        await loader.load_image("https://example.com/c.png")
        assert len(loader._image_cache) == 3

        # Touch "a" so it becomes most-recently-used
        await loader.load_image("https://example.com/a.png")

        # Insert "d" — should evict "b" (least recently used), not "a"
        await loader.load_image("https://example.com/d.png")

    assert "https://example.com/a.png" in loader._image_cache
    assert "https://example.com/b.png" not in loader._image_cache
    assert "https://example.com/c.png" in loader._image_cache
    assert "https://example.com/d.png" in loader._image_cache


# --- Shared encoded-image cache ---


def _enable_shared_image_cache(monkeypatch, ttl_seconds: int = 3600) -> None:
    monkeypatch.setenv("DYN_MM_SHARED_IMAGE_CACHE_ENABLED", "1")
    monkeypatch.setenv("DYN_MM_SHARED_IMAGE_CACHE_URL", "redis://dragonfly.invalid")
    monkeypatch.setenv("DYN_MM_SHARED_IMAGE_CACHE_TTL_SECS", str(ttl_seconds))


@pytest.mark.parametrize(
    ("size_bytes", "expected_bucket"),
    [
        (10 * 1024, "le_64kib"),
        (30 * 1024 * 1024, "le_32mib"),
        (33 * 1024 * 1024, "gt_32mib"),
        (None, "unknown"),
    ],
)
async def test_shared_cache_size_buckets(
    size_bytes: int | None, expected_bucket: str
) -> None:
    assert _size_bucket(size_bytes) == expected_bucket


async def test_shared_cache_disabled_does_not_create_client(monkeypatch) -> None:
    monkeypatch.setenv("DYN_MM_SHARED_IMAGE_CACHE_ENABLED", "0")
    with patch(_REDIS_CLUSTER_FACTORY_PATH) as client_factory:
        ImageLoader(cache_size=4, url_policy=_permissive_policy())

    client_factory.assert_not_called()


async def test_shared_cache_requires_url_when_enabled(monkeypatch) -> None:
    monkeypatch.setenv("DYN_MM_SHARED_IMAGE_CACHE_ENABLED", "1")
    monkeypatch.delenv("DYN_MM_SHARED_IMAGE_CACHE_URL", raising=False)

    with pytest.raises(ValueError, match="DYN_MM_SHARED_IMAGE_CACHE_URL"):
        ImageLoader(cache_size=4, url_policy=_permissive_policy())


async def test_shared_cache_uses_split_timeouts(monkeypatch) -> None:
    _enable_shared_image_cache(monkeypatch)
    monkeypatch.setenv("DYN_MM_SHARED_IMAGE_CACHE_CONNECT_TIMEOUT_SECS", "0.25")
    monkeypatch.setenv("DYN_MM_SHARED_IMAGE_CACHE_IO_TIMEOUT_SECS", "3.5")

    with patch(_REDIS_CLUSTER_FACTORY_PATH) as client_factory:
        ImageLoader(cache_size=4, url_policy=_permissive_policy())

    client_factory.assert_called_once()
    args, kwargs = client_factory.call_args
    retry = kwargs.pop("retry")
    assert args == ("redis://dragonfly.invalid",)
    assert kwargs == {
        "decode_responses": False,
        "socket_connect_timeout": 0.25,
        "socket_timeout": 3.5,
        "dynamic_startup_nodes": False,
    }
    # Retry has no __eq__ at the redis-py 6.2 floor; check the behavior instead.
    assert retry.get_retries() == 0


async def test_shared_cache_hit_skips_origin_fetch(monkeypatch) -> None:
    _enable_shared_image_cache(monkeypatch)
    client = AsyncMock()
    client.get.return_value = PNG_BYTES
    origin_fetch = _mock_fetch_bytes()

    with (
        patch(_REDIS_CLUSTER_FACTORY_PATH, return_value=client),
        patch(_FETCH_BYTES_PATH, origin_fetch),
    ):
        shared_loader = ImageLoader(cache_size=4, url_policy=_permissive_policy())
        image = await shared_loader.load_image("https://example.com/img.png?sig=one")

    assert image.size == (2, 2)
    origin_fetch.assert_not_awaited()
    client.get.assert_awaited_once()
    client.set.assert_not_awaited()


async def test_shared_cache_miss_writes_validated_origin_bytes(monkeypatch) -> None:
    _enable_shared_image_cache(monkeypatch, ttl_seconds=123)
    client = AsyncMock()
    client.get.return_value = None
    origin_fetch = _mock_fetch_bytes()

    with (
        patch(_REDIS_CLUSTER_FACTORY_PATH, return_value=client),
        patch(_FETCH_BYTES_PATH, origin_fetch),
    ):
        shared_loader = ImageLoader(cache_size=4, url_policy=_permissive_policy())
        image = await shared_loader.load_image("https://example.com/img.png?sig=one")

    assert image.size == (2, 2)
    origin_fetch.assert_awaited_once()
    client.set.assert_awaited_once()
    _, stored_content = client.set.await_args.args
    assert stored_content == PNG_BYTES
    assert client.set.await_args.kwargs == {"ex": 123}


async def test_shared_cache_does_not_write_invalid_origin_bytes(monkeypatch) -> None:
    """Origin bytes must decode successfully before they enter the shared cache."""
    _enable_shared_image_cache(monkeypatch)
    client = AsyncMock()
    client.get.return_value = None
    origin_fetch = _mock_fetch_bytes(content=b"not an image")

    with (
        patch(_REDIS_CLUSTER_FACTORY_PATH, return_value=client),
        patch(_FETCH_BYTES_PATH, origin_fetch),
    ):
        shared_loader = ImageLoader(cache_size=4, url_policy=_permissive_policy())
        with pytest.raises(HttpStatusError) as exc_info:
            await shared_loader.load_image("https://example.com/img.png")

    assert exc_info.value.status == 415
    origin_fetch.assert_awaited_once()
    client.set.assert_not_awaited()


@pytest.mark.parametrize(
    ("session_scoped_cache", "cache_scope"),
    [(False, None), (True, "session-a"), (True, None)],
    ids=["unscoped", "scoped", "missing-scope-cache-bypass"],
)
async def test_shared_cache_enabled_origin_fetch_uses_media_size_limit(
    monkeypatch,
    session_scoped_cache: bool,
    cache_scope: str | None,
) -> None:
    """Shared-cache configuration must cap even cache-bypassed downloads."""
    _enable_shared_image_cache(monkeypatch)
    monkeypatch.setenv("DYN_MM_MAX_FILE_SIZE_MB", "7")
    client = AsyncMock()
    client.get.return_value = None
    origin_fetch = _mock_fetch_bytes()

    with (
        patch(_REDIS_CLUSTER_FACTORY_PATH, return_value=client),
        patch(_FETCH_BYTES_PATH, origin_fetch),
    ):
        shared_loader = ImageLoader(
            cache_size=4,
            url_policy=_permissive_policy(),
            session_scoped_cache=session_scoped_cache,
        )
        await shared_loader.load_image(
            "https://example.com/img.png", cache_scope=cache_scope
        )

    assert origin_fetch.await_args.kwargs["max_bytes"] == 7 * 1024 * 1024


@pytest.mark.parametrize(
    "cache_error",
    [
        RedisError("cache unavailable"),
        RedisClusterException("Timeout connecting to server"),
    ],
    ids=["redis-error", "redis-cluster-error"],
)
async def test_shared_cache_errors_fall_back_to_origin(
    monkeypatch, cache_error: Exception
) -> None:
    _enable_shared_image_cache(monkeypatch)
    client = AsyncMock()
    client.get.side_effect = cache_error
    client.set.side_effect = cache_error
    origin_fetch = _mock_fetch_bytes()

    with (
        patch(_REDIS_CLUSTER_FACTORY_PATH, return_value=client),
        patch(_FETCH_BYTES_PATH, origin_fetch),
    ):
        shared_loader = ImageLoader(cache_size=4, url_policy=_permissive_policy())
        image = await shared_loader.load_image("https://example.com/img.png")

    assert image.size == (2, 2)
    origin_fetch.assert_awaited_once()
    client.set.assert_awaited_once()


async def test_shared_cache_outage_warnings_are_rate_limited(caplog) -> None:
    client = AsyncMock()
    client.get.side_effect = RedisError("read unavailable")
    client.set.side_effect = RedisError("write unavailable")
    client.delete.side_effect = RedisError("delete unavailable")
    cache = SharedImageCache(client, ttl_seconds=3600)

    with caplog.at_level(
        logging.DEBUG,
        logger="dynamo.common.multimodal.shared_image_cache",
    ):
        assert await cache.get("image") is None
        await cache.put("image", PNG_BYTES)
        await cache.delete("image")

    warning_records = [
        record for record in caplog.records if record.levelno == logging.WARNING
    ]
    debug_messages = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.DEBUG
    ]
    assert len(warning_records) == 1
    assert (
        "Requests continue without the shared cache" in warning_records[0].getMessage()
    )
    assert any("read failed" in message for message in debug_messages)
    assert any("write failed" in message for message in debug_messages)
    assert any("delete failed" in message for message in debug_messages)


async def test_shared_cache_outage_warning_repeats_periodically() -> None:
    warnings = _RateLimitedErrorWarnings(interval_seconds=60.0)

    assert warnings.record(100.0) == 1
    assert warnings.record(101.0) is None
    assert warnings.record(159.9) is None
    assert warnings.record(160.0) == 3


async def test_shared_cache_delete_cluster_error_falls_back_to_origin(
    monkeypatch,
) -> None:
    _enable_shared_image_cache(monkeypatch)
    client = AsyncMock()
    client.get.return_value = b"not an image"
    client.delete.side_effect = RedisClusterException("Timeout connecting to server")
    origin_fetch = _mock_fetch_bytes()

    with (
        patch(_REDIS_CLUSTER_FACTORY_PATH, return_value=client),
        patch(_FETCH_BYTES_PATH, origin_fetch),
    ):
        shared_loader = ImageLoader(cache_size=4, url_policy=_permissive_policy())
        image = await shared_loader.load_image("https://example.com/img.png")

    assert image.size == (2, 2)
    client.delete.assert_awaited_once()
    origin_fetch.assert_awaited_once()
    client.set.assert_awaited_once()


async def test_invalid_shared_cache_entry_is_deleted_and_refetched(
    monkeypatch, caplog
) -> None:
    _enable_shared_image_cache(monkeypatch)
    client = AsyncMock()
    client.get.return_value = b"not an image"
    origin_fetch = _mock_fetch_bytes()
    url = "https://example.com/img.png?sig=private-token&padding=" + "x" * 2000

    with (
        patch(_REDIS_CLUSTER_FACTORY_PATH, return_value=client),
        patch(_FETCH_BYTES_PATH, origin_fetch),
    ):
        shared_loader = ImageLoader(cache_size=4, url_policy=_permissive_policy())
        image = await shared_loader.load_image(url)

    assert image.size == (2, 2)
    client.delete.assert_awaited_once()
    origin_fetch.assert_awaited_once()
    assert origin_fetch.await_args.args[0] == url
    client.set.assert_awaited_once()
    assert caplog.records
    assert "private-token" not in caplog.text
    assert all(len(record.getMessage()) < 512 for record in caplog.records)


async def test_truncated_shared_cache_entry_is_deleted_and_refetched(
    monkeypatch,
) -> None:
    """Pillow reports some recognized-but-truncated images as plain OSError."""
    _enable_shared_image_cache(monkeypatch)
    client = AsyncMock()
    client.get.return_value = PNG_BYTES[:-30]
    origin_fetch = _mock_fetch_bytes()

    with (
        patch(_REDIS_CLUSTER_FACTORY_PATH, return_value=client),
        patch(_FETCH_BYTES_PATH, origin_fetch),
    ):
        shared_loader = ImageLoader(cache_size=4, url_policy=_permissive_policy())
        image = await shared_loader.load_image("https://example.com/img.png")

    assert image.size == (2, 2)
    client.delete.assert_awaited_once()
    origin_fetch.assert_awaited_once()
    client.set.assert_awaited_once()


async def test_cache_key_preserves_url_path_and_query_case(monkeypatch) -> None:
    _enable_shared_image_cache(monkeypatch)
    client = AsyncMock()
    client.get.return_value = None
    origin_fetch = _mock_fetch_bytes()

    with (
        patch(_REDIS_CLUSTER_FACTORY_PATH, return_value=client),
        patch(_FETCH_BYTES_PATH, origin_fetch),
    ):
        shared_loader = ImageLoader(cache_size=4, url_policy=_permissive_policy())
        await shared_loader.load_image("https://example.com/Image.png?sig=AbC")
        await shared_loader.load_image("https://example.com/image.png?sig=abc")

    assert origin_fetch.await_count == 2
    assert client.get.await_count == 2
    assert (
        client.get.await_args_list[0].args[0] != client.get.await_args_list[1].args[0]
    )


# --- Session-scoped image cache ---


async def test_session_scoped_cache_partitions_local_and_shared_keys(
    monkeypatch,
) -> None:
    _enable_shared_image_cache(monkeypatch)
    client = AsyncMock()
    client.get.return_value = None
    origin_fetch = _mock_fetch_bytes()

    with (
        patch(_REDIS_CLUSTER_FACTORY_PATH, return_value=client),
        patch(_FETCH_BYTES_PATH, origin_fetch),
    ):
        shared_loader = ImageLoader(
            cache_size=4,
            url_policy=_permissive_policy(),
            session_scoped_cache=True,
        )
        await shared_loader.load_image(
            "https://example.com/img.png", cache_scope="session-a"
        )
        await shared_loader.load_image(
            "https://example.com/img.png", cache_scope="session-b"
        )
        await shared_loader.load_image(
            "https://example.com/img.png", cache_scope="session-a"
        )

    assert origin_fetch.await_count == 2
    assert client.get.await_count == 2
    assert client.set.await_count == 2
    assert (
        client.get.await_args_list[0].args[0] != client.get.await_args_list[1].args[0]
    )


async def test_session_scoped_cache_partitions_inflight_dedup(monkeypatch) -> None:
    monkeypatch.setenv("DYN_MM_SHARED_IMAGE_CACHE_ENABLED", "0")
    origin_fetch = _mock_fetch_bytes(delay=0.05)
    shared_loader = ImageLoader(
        cache_size=4,
        url_policy=_permissive_policy(),
        session_scoped_cache=True,
    )

    with patch(_FETCH_BYTES_PATH, origin_fetch):
        await asyncio.gather(
            shared_loader.load_image(
                "https://example.com/img.png", cache_scope="session-a"
            ),
            shared_loader.load_image(
                "https://example.com/img.png", cache_scope="session-a"
            ),
            shared_loader.load_image(
                "https://example.com/img.png", cache_scope="session-b"
            ),
        )

    assert origin_fetch.await_count == 2


async def test_session_scope_is_ignored_when_flag_is_disabled(monkeypatch) -> None:
    monkeypatch.setenv("DYN_MM_SHARED_IMAGE_CACHE_ENABLED", "0")
    origin_fetch = _mock_fetch_bytes()
    shared_loader = ImageLoader(
        cache_size=4,
        url_policy=_permissive_policy(),
        session_scoped_cache=False,
    )

    with patch(_FETCH_BYTES_PATH, origin_fetch):
        await shared_loader.load_image(
            "https://example.com/img.png", cache_scope="session-a"
        )
        await shared_loader.load_image(
            "https://example.com/img.png", cache_scope="session-b"
        )

    origin_fetch.assert_awaited_once()


async def test_session_scoped_cache_can_be_enabled_by_env(monkeypatch) -> None:
    monkeypatch.setenv("DYN_MM_SHARED_IMAGE_CACHE_ENABLED", "0")
    monkeypatch.setenv("DYN_MM_IMAGE_CACHE_SESSION_SCOPED", "1")
    origin_fetch = _mock_fetch_bytes()
    shared_loader = ImageLoader(cache_size=4, url_policy=_permissive_policy())

    with patch(_FETCH_BYTES_PATH, origin_fetch):
        await shared_loader.load_image(
            "https://example.com/img.png", cache_scope="session-a"
        )
        await shared_loader.load_image(
            "https://example.com/img.png", cache_scope="session-b"
        )

    assert origin_fetch.await_count == 2


async def test_session_scoped_cache_bypasses_when_scope_is_missing(monkeypatch) -> None:
    _enable_shared_image_cache(monkeypatch)
    client = AsyncMock()
    origin_fetch = _mock_fetch_bytes()

    with (
        patch(_REDIS_CLUSTER_FACTORY_PATH, return_value=client),
        patch(_FETCH_BYTES_PATH, origin_fetch),
    ):
        shared_loader = ImageLoader(
            cache_size=4,
            url_policy=_permissive_policy(),
            session_scoped_cache=True,
        )
        await shared_loader.load_image("https://example.com/img.png")
        await shared_loader.load_image("https://example.com/img.png")

    assert origin_fetch.await_count == 2
    assert shared_loader.cache_entries == 0
    client.get.assert_not_awaited()
    client.set.assert_not_awaited()


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({"image_cache_scope": " session-a "}, "session-a"),
        ({"image_cache_scope": ""}, None),
        ({"image_cache_scope": 123}, None),
        ({}, None),
    ],
)
async def test_image_cache_scope_from_request(payload, expected) -> None:
    assert image_cache_scope_from_request(payload) == expected


@pytest.mark.parametrize(
    "fetch",
    [
        _mock_fetch_bytes(side_effect=HttpTimeoutError("timed out")),
        _mock_fetch_bytes(side_effect=HttpConnectionError("connection refused")),
        _mock_fetch_bytes(content=b""),
    ],
    ids=["timeout", "connection_error", "empty_body"],
)
async def test_load_image_failure_keeps_signed_url_out(
    loader: ImageLoader, fetch: AsyncMock, caplog
) -> None:
    url = _SIGNED_URL.format(name="img.png")
    with (
        patch(_FETCH_BYTES_PATH, fetch),
        caplog.at_level(logging.DEBUG),
        pytest.raises((HttpStatusError, ValueError)) as exc_info,
    ):
        await loader.load_image(url)

    assert _SIGNATURE not in str(exc_info.value)
    assert _SIGNATURE not in caplog.text
    assert "bucket.s3.amazonaws.com/img.png" in str(exc_info.value)


# --- Inline data URL cache ---


async def test_repeated_data_url_is_decoded_once() -> None:
    """Screenshots resent on every turn reuse the first decode."""
    loader = ImageLoader(cache_size=4, session_scoped_cache=False)
    reference = f"data:image/png;base64,{base64.b64encode(PNG_BYTES).decode()}"

    first = await loader.load_image(reference)
    assert await loader.load_image(reference) is first


def _noise_png_data_url(side: int) -> str:
    """An incompressible PNG, so the URL length tracks ``side``."""
    pixels = random.Random(side).randbytes(side * side * 3)
    buf = BytesIO()
    Image.frombytes("RGB", (side, side), pixels).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


async def test_data_url_leaves_the_loop_only_when_large() -> None:
    """Hashing and decoding a large data: URL on the event loop stalls it, so
    both run on the data-URL threads, not on asyncio's default executor. A
    short one is quicker to handle in place."""
    caller_thread = threading.current_thread().name
    seen: dict[str, list[str]] = {"hash": [], "decode": []}
    real_hash, real_decode = il_mod.sha256_hex, il_mod.decode_data_uri

    def _recording_hash(url):
        seen["hash"].append(threading.current_thread().name)
        return real_hash(url)

    def _recording_decode(url, max_bytes=None):
        seen["decode"].append(threading.current_thread().name)
        return real_decode(url, max_bytes=max_bytes)

    small, large = _noise_png_data_url(8), _noise_png_data_url(160)
    assert len(small) <= media_source._INLINE_DATA_URL_CHARS < len(large)
    loader = ImageLoader(cache_size=4, session_scoped_cache=False)

    with (
        patch.object(il_mod, "sha256_hex", side_effect=_recording_hash),
        patch.object(il_mod, "decode_data_uri", side_effect=_recording_decode),
    ):
        assert (await loader.load_image(small)).size == (8, 8)
        assert (await loader.load_image(large)).size == (160, 160)

    for small_thread, large_thread in seen.values():
        assert small_thread == caller_thread
        assert large_thread.startswith("mm-data-url")
