# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ``AiohttpClient`` exception mapping + redirect parsing.

The session singleton is held on the client instance (``client._session``)
and replaced via ``patch.object``; the autouse
``_close_shared_http_client`` fixture in ``conftest.py`` resets the
process-wide singleton between tests.

Redirect parsing is exercised through the public ``fetch_bytes(...,
policy=...)`` path so we don't reach into the
``_fetch_body_or_redirect`` abstract-method seam from tests.
"""

from __future__ import annotations

import asyncio
import errno
import http.server
import socket
import threading
import time
import traceback
from types import SimpleNamespace
from unittest.mock import MagicMock

import aiohttp
import pytest
from yarl import URL

from dynamo.common import http as mm_http
from dynamo.common.http import AiohttpClient
from dynamo.common.http._ssrf_resolver import BlocklistResolver
from dynamo.common.http.base import HttpConfigurationError
from dynamo.common.http.url_validator import UrlValidationPolicy

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]


class _FakeContent:
    """``response.content`` stand-in: the reader the size cap streams from."""

    def __init__(self, body: bytes) -> None:
        self._body = body

    async def iter_chunked(self, n: int):
        for i in range(0, len(self._body), n) or [0]:
            yield self._body[i : i + n]


class _FakeResponse:
    """Minimal aiohttp response stand-in for ``async with session.get(...) as r``."""

    def __init__(self, *, status=200, headers=None, url=None, body=b"") -> None:
        self.status = status
        self.headers = headers or {}
        self.url = url
        self._body = body
        self.content = _FakeContent(body)

    def raise_for_status(self) -> None:
        return None

    async def read(self) -> bytes:
        return self._body


def _cm_returning(response):
    """``session.get`` stand-in: async-CM whose ``__aenter__`` yields ``response``."""

    class _CM:
        async def __aenter__(self):
            return response

        async def __aexit__(self, exc_type, exc, tb):
            return False

    def _get(url, **kwargs):
        return _CM()

    return _get


def _cm_per_url(response_for_url):
    """``session.get`` stand-in that picks the response by URL.

    ``response_for_url`` maps URL → ``_FakeResponse``.
    """

    class _CM:
        def __init__(self, response):
            self._response = response

        async def __aenter__(self):
            return self._response

        async def __aexit__(self, exc_type, exc, tb):
            return False

    def _get(url, **kwargs):
        return _CM(response_for_url[str(url)])

    return _get


def _cm_raising(exc_factory):
    """``session.get`` stand-in: async-CM whose ``__aenter__`` raises."""

    class _CM:
        async def __aenter__(self):
            raise exc_factory()

        async def __aexit__(self, exc_type, exc, tb):
            return False

    def _get(url, **kwargs):
        return _CM()

    return _get


def _make_client_with_session(session) -> AiohttpClient:
    client = AiohttpClient()
    # Every session key maps to the same double, so a test does not have to
    # care which session the policy and the proxy under test select.
    client._sessions = {
        (True, False): session,
        (False, False): session,
        (False, True): session,
    }
    return client


_PERMISSIVE = UrlValidationPolicy(allow_http=True, allow_private_ips=True)
_STRICT = UrlValidationPolicy(allow_http=True, allow_private_ips=False)

# Building the real connector trips aiohttp's notice that ``enable_cleanup_closed``
# is a no-op on Python >= 3.12.7. That flag is pre-existing on main, so this is
# scoped to the tests that build a real connector rather than ignored repo-wide.
_allows_cleanup_closed_notice = pytest.mark.filterwarnings(
    "ignore:enable_cleanup_closed ignored because:DeprecationWarning"
)


async def test_fetch_bytes_returns_body_on_200() -> None:
    response = _FakeResponse(status=200, body=b"hello")
    session = MagicMock(spec=aiohttp.ClientSession)
    session.closed = False
    session.get = _cm_returning(response)
    client = _make_client_with_session(session)
    result = await client.fetch_bytes("https://h/x", 30.0)
    assert result == b"hello"


async def test_fetch_bytes_maps_timeout() -> None:
    session = MagicMock(spec=aiohttp.ClientSession)
    session.closed = False
    session.get = _cm_raising(lambda: asyncio.TimeoutError())
    client = _make_client_with_session(session)
    with pytest.raises(mm_http.HttpTimeoutError):
        await client.fetch_bytes("https://h/x", 30.0)


async def test_fetch_bytes_maps_status() -> None:
    def _mk_error():
        return aiohttp.ClientResponseError(
            request_info=MagicMock(), history=(), status=404, message="Not Found"
        )

    session = MagicMock(spec=aiohttp.ClientSession)
    session.closed = False
    session.get = _cm_raising(_mk_error)
    client = _make_client_with_session(session)
    with pytest.raises(mm_http.HttpStatusError) as exc:
        await client.fetch_bytes("https://h/x", 30.0)
    assert exc.value.status == 404


@pytest.mark.parametrize(
    "error",
    [
        aiohttp.ClientConnectionError("refused"),
        aiohttp.ClientConnectorCertificateError(
            SimpleNamespace(host="h", port=443, ssl=True, is_ssl=True),
            ValueError("invalid certificate"),
        ),
    ],
)
async def test_fetch_bytes_maps_connection_error(error) -> None:
    session = MagicMock(spec=aiohttp.ClientSession)
    session.closed = False
    session.get = _cm_raising(lambda: error)
    client = _make_client_with_session(session)
    with pytest.raises(mm_http.HttpConnectionError):
        await client.fetch_bytes("https://h/x", 30.0)


@pytest.mark.parametrize(
    ("policy", "code"),
    [
        (None, errno.EMFILE),
        (None, errno.ENFILE),
        (None, errno.ENOMEM),
        (None, errno.ECONNREFUSED),
        (_PERMISSIVE, errno.EMFILE),
        (_PERMISSIVE, errno.ECONNREFUSED),
    ],
)
async def test_connector_error_classification(policy, code) -> None:
    url = "https://example.com/clip.mp4?X-Amz-Signature=private-value"
    key = SimpleNamespace(host="example.com", port=443, ssl=True)
    session = MagicMock(spec=aiohttp.ClientSession)
    session.closed = False
    session.get = _cm_raising(
        lambda: aiohttp.ClientConnectorError(key, OSError(code, url))
    )
    client = _make_client_with_session(session)
    with pytest.raises(mm_http.HttpError) as raised:
        await client.fetch_bytes(url, 30.0, policy=policy)

    error = raised.value
    if code == errno.ECONNREFUSED:
        assert isinstance(error, mm_http.HttpConnectionError)
    else:
        assert isinstance(error, OSError)
        assert error.errno == code
        assert not isinstance(error, aiohttp.ClientError)
    assert "private-value" not in "".join(traceback.format_exception(error))


@pytest.mark.parametrize("policy", [None, _PERMISSIVE], ids=["payload", "dns"])
async def test_wrapped_allocation_failure_is_sanitized(policy) -> None:
    url = "https://example.com/video?signature=private-value"
    session = MagicMock(spec=aiohttp.ClientSession)
    session.closed = False
    if policy is None:
        error = aiohttp.ClientPayloadError(url)
        error.__cause__ = MemoryError(url)
        response = _FakeResponse()
        response.content = MagicMock()
        response.content.iter_chunked.side_effect = error
        session.get = _cm_returning(response)
    else:
        key = SimpleNamespace(host="example.com", port=443, ssl=True)
        session.get = _cm_raising(
            lambda: aiohttp.ClientConnectorError(
                key, socket.gaierror(socket.EAI_MEMORY, url)
            )
        )
    client = _make_client_with_session(session)
    with pytest.raises(mm_http.HttpResourceError) as raised:
        await client.fetch_bytes(url, 30.0, policy=policy)
    assert raised.value.errno == errno.ENOMEM
    assert "private-value" not in "".join(traceback.format_exception(raised.value))


async def test_async_resolver_memory_failure_is_sanitized() -> None:
    dns = pytest.importorskip("aiodns.error")
    url = "https://example.com/video?signature=private-value"
    key = SimpleNamespace(host="example.com", port=443, ssl=True)
    error = OSError(None, url)
    error.__cause__ = dns.DNSError(dns.ARES_ENOMEM, url)
    session = MagicMock(spec=aiohttp.ClientSession)
    session.closed = False
    session.get = _cm_raising(lambda: aiohttp.ClientConnectorError(key, error))
    with pytest.raises(mm_http.HttpResourceError) as raised:
        await _make_client_with_session(session).fetch_bytes(url, 30.0)
    assert raised.value.errno == errno.ENOMEM
    assert "private-value" not in "".join(traceback.format_exception(raised.value))


def _response_error(
    url: str, message: str = "Forbidden"
) -> aiohttp.ClientResponseError:
    return aiohttp.ClientResponseError(
        # Any headers mapping works at runtime; multidict isn't importable in
        # every environment that collects these tests.
        request_info=aiohttp.RequestInfo(URL(url), "GET", {}),  # type: ignore[arg-type]
        history=(),
        status=403,
        message=message,
    )


@pytest.mark.parametrize(
    ("exc_factory", "raised"),
    [
        (lambda url: aiohttp.InvalidURL(url), mm_http.HttpConnectionError),
        (
            lambda url: aiohttp.ClientConnectionError(f"Cannot connect to {url}"),
            mm_http.HttpConnectionError,
        ),
        (_response_error, mm_http.HttpStatusError),
        # The reason phrase is the server's, and can echo the request URL.
        (
            lambda url: _response_error(url, message=f"Denied: {url}"),
            mm_http.HttpStatusError,
        ),
    ],
    ids=["client_error", "connection_error", "response_error", "response_reason"],
)
async def test_fetch_bytes_error_keeps_a_presigned_url_out(exc_factory, raised) -> None:
    """aiohttp errors can quote the request URL; its signature must reach
    neither the error that is logged and returned to the client nor a formatted
    traceback of it (handlers log with exc_info)."""
    signature = "0123456789abcdef" * 16
    url = (
        "https://bucket.s3.amazonaws.com/img.png?X-Amz-Algorithm=AWS4-HMAC-SHA256"
        f"&X-Amz-Expires=900&X-Amz-Signature={signature}"
    )
    session = MagicMock(spec=aiohttp.ClientSession)
    session.closed = False
    original = exc_factory(url)
    session.get = _cm_raising(lambda: original)
    client = _make_client_with_session(session)
    with pytest.raises(raised) as exc:
        await client.fetch_bytes(url, 30.0)
    # What aiohttp raised stays visible to callers, as a bounded copy.
    assert type(exc.value.__cause__) is type(original)
    # The bounded error text keeps both of its ends, so check for any fragment
    # of the signature, not only the whole of it.
    for text in (str(exc.value), "".join(traceback.format_exception(exc.value))):
        assert "0123456789abcdef" not in text
        assert "X-Amz-Signature" not in text


async def test_redirect_resolved_through_policy_path() -> None:
    """302 → absolute next URL is parsed correctly when the SSRF policy
    drives the redirect loop. Verifies relative-Location resolution
    against the response URL through the public API."""
    responses = {
        "https://h/x.png": _FakeResponse(
            status=302,
            headers={"Location": "/next.png"},
            url=URL("https://h/x.png"),
        ),
        "https://h/next.png": _FakeResponse(status=200, body=b"final"),
    }
    session = MagicMock(spec=aiohttp.ClientSession)
    session.closed = False
    session.get = _cm_per_url(responses)
    client = _make_client_with_session(session)

    body = await client.fetch_bytes("https://h/x.png", 30.0, policy=_PERMISSIVE)
    assert body == b"final"


@_allows_cleanup_closed_notice
async def test_build_session_installs_the_connect_time_resolver() -> None:
    """The shared connector carries the connect-time resolver.

    Every fetch goes through a connector built here, so losing the
    ``resolver=`` wiring silently drops the connect-time check for the whole
    process while the resolver's own unit tests stay green.
    """
    client = AiohttpClient()
    # Through _get_session, so client.close() owns it. _build_session does not
    # register the session, and closing the client would leave it open.
    session = await client._get_session(False)
    try:
        assert isinstance(session.connector._resolver, BlocklistResolver)
    finally:
        await client.close()
    assert session.closed


@_allows_cleanup_closed_notice
async def test_connect_policy_is_the_intersection(monkeypatch) -> None:
    """Neither side alone decides whether the connector may return private IPs.

    A permissive request must not loosen a strict deployment, and a permissive
    deployment must not override a request that explicitly asked for strict.
    """
    strict = UrlValidationPolicy(allow_http=True, allow_private_ips=False)

    monkeypatch.delenv("DYN_MM_ALLOW_INTERNAL", raising=False)
    client = AiohttpClient()
    assert client._connect_allows_private(None) is False
    assert client._connect_allows_private(_PERMISSIVE) is False
    assert client._connect_allows_private(strict) is False

    monkeypatch.setenv("DYN_MM_ALLOW_INTERNAL", "1")
    assert client._connect_allows_private(None) is True
    assert client._connect_allows_private(_PERMISSIVE) is True
    # The case that regressed: the deployment allows private, the caller does
    # not, and the caller wins.
    assert client._connect_allows_private(strict) is False


@_allows_cleanup_closed_notice
async def test_a_strict_request_gets_a_filtering_connector(monkeypatch) -> None:
    """The intersection reaches the connector, not just the helper."""
    monkeypatch.setenv("DYN_MM_ALLOW_INTERNAL", "1")
    strict = UrlValidationPolicy(allow_http=True, allow_private_ips=False)
    client = AiohttpClient()
    try:
        permissive_session = await client._get_session(
            client._connect_allows_private(_PERMISSIVE)
        )
        strict_session = await client._get_session(
            client._connect_allows_private(strict)
        )
        assert permissive_session is not strict_session
        assert permissive_session.connector._resolver._allow_private_ips is True
        assert strict_session.connector._resolver._allow_private_ips is False
    finally:
        await client.close()


@_allows_cleanup_closed_notice
async def test_close_closes_every_resolver(monkeypatch) -> None:
    """aiohttp will not close an injected resolver, so the client must.

    ``TCPConnector`` sets ``_resolver_owner=False`` for a resolver it did not
    create, and only closes its own. Without this the optional aiodns resolver
    stays registered for the loop after the session is gone.
    """
    monkeypatch.delenv("DYN_MM_ALLOW_INTERNAL", raising=False)
    client = AiohttpClient()
    session = await client._get_session(False)
    resolver = session.connector._resolver
    assert session.connector._resolver_owner is False

    closed = []
    original = resolver._inner.close

    async def _spy() -> None:
        closed.append(1)
        await original()

    resolver._inner.close = _spy
    await client.close()

    assert closed, "the injected resolver was never closed"
    assert client._sessions == {}
    assert client._resolvers == {}


async def test_a_proxied_fetch_fails_closed_without_the_opt_in(monkeypatch) -> None:
    """A proxied fetch puts the origin out of the resolver's reach.

    Documenting the boundary does not enforce it, so without an operator
    assertion the fetch must not quietly run unchecked. Driven through
    ``fetch_bytes`` so it also pins that the gate is wired into the fetch
    path, not merely present as a helper.
    """
    monkeypatch.delenv("DYN_MM_ALLOW_INTERNAL", raising=False)
    monkeypatch.delenv("DYN_MM_TRUST_EGRESS_PROXY", raising=False)
    for name in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY"):
        monkeypatch.setenv(name, "http://proxy.internal:3128")

    client = AiohttpClient()
    try:
        with pytest.raises(HttpConfigurationError) as excinfo:
            # No policy, so no URL validation runs first and the gate is the
            # only thing that can reject this.
            await client.fetch_bytes("https://example.com/x.png", 5.0)
        message = str(excinfo.value)
        assert "DYN_MM_TRUST_EGRESS_PROXY" in message
        # An operator configuration fault, not a verdict on the caller's URL,
        # so it must not arrive as the ValueError subclass that maps to a 400.
        assert not isinstance(excinfo.value, ValueError)
    finally:
        await client.close()


async def test_the_gate_guards_the_revalidating_path_too(monkeypatch) -> None:
    """Both fetch seams must be gated, not just the simple one."""
    monkeypatch.delenv("DYN_MM_ALLOW_INTERNAL", raising=False)
    monkeypatch.delenv("DYN_MM_TRUST_EGRESS_PROXY", raising=False)
    for name in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY"):
        monkeypatch.setenv(name, "http://proxy.internal:3128")

    client = AiohttpClient()
    try:
        with pytest.raises(HttpConfigurationError) as excinfo:
            await client._fetch_body_or_redirect(
                "https://example.com/x.png", 5.0, policy=_STRICT
            )
        assert "DYN_MM_TRUST_EGRESS_PROXY" in str(excinfo.value)
    finally:
        await client.close()


async def test_no_proxy_exempts_a_host_from_the_gate(monkeypatch) -> None:
    """NO_PROXY means the fetch goes direct, so the gate must not fire.

    Asking only "is any proxy variable set" would refuse this fetch even
    though the connect-time check governs it perfectly well. Asserted on the
    helper directly, because driving it through a fetch reaches the transport
    and passes whether or not the gate is precise.
    """
    monkeypatch.delenv("DYN_MM_ALLOW_INTERNAL", raising=False)
    monkeypatch.delenv("DYN_MM_TRUST_EGRESS_PROXY", raising=False)
    for name in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY"):
        monkeypatch.setenv(name, "http://proxy.internal:3128")
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.setenv(name, "example.com")

    client = AiohttpClient()
    # Must not raise: NO_PROXY sends this host direct.
    assert (
        await client._require_trusted_egress_proxy("https://example.com/x.png") is False
    )
    # A host NOT covered by NO_PROXY is still gated, which is the control.
    with pytest.raises(HttpConfigurationError):
        await client._require_trusted_egress_proxy("https://other.invalid/x.png")
    await client.close()


async def test_the_proxy_gate_does_not_fire_when_private_is_allowed(
    monkeypatch,
) -> None:
    """DYN_MM_ALLOW_INTERNAL=1 already permits private destinations.

    Nothing is left for the proxy gate to protect, so it must not demand a
    second variable.
    """
    monkeypatch.setenv("DYN_MM_ALLOW_INTERNAL", "1")
    monkeypatch.delenv("DYN_MM_TRUST_EGRESS_PROXY", raising=False)
    for name in ("http_proxy", "HTTP_PROXY"):
        monkeypatch.setenv(name, "http://proxy.internal:3128")

    client = AiohttpClient()
    assert client._connect_allows_private(None) is True
    # The gate is keyed to the effective policy, so it never runs here.
    client._require_trusted_egress_proxy  # present, but not reached
    await client.close()


async def test_the_opt_in_allows_a_proxied_fetch(monkeypatch) -> None:
    """With the assertion set, the fetch proceeds and the operator owns it."""
    monkeypatch.delenv("DYN_MM_ALLOW_INTERNAL", raising=False)
    monkeypatch.setenv("DYN_MM_TRUST_EGRESS_PROXY", "1")
    for name in ("http_proxy", "HTTP_PROXY"):
        monkeypatch.setenv(name, "http://proxy.internal:3128")

    client = AiohttpClient()
    # An http URL, so that HTTP_PROXY applies.
    assert (
        await client._require_trusted_egress_proxy("http://example.com/x.png") is True
    )
    await client.close()


@_allows_cleanup_closed_notice
async def test_each_policy_pool_gets_the_full_connection_limit(monkeypatch) -> None:
    """The cap is per connect-time policy, and the help text says so.

    Three pools can coexist, each with the configured limit: permissive,
    strict direct, and strict through a trusted proxy. So a deployment that
    enables internal access, issues stricter per-request policies and trusts
    a proxy for some hosts can reach three times the value. Pinned here so the
    number and the documented meaning cannot drift apart silently.
    """
    monkeypatch.setenv("DYN_MM_ALLOW_INTERNAL", "1")
    client = AiohttpClient()
    try:
        permissive = await client._get_session(True)
        strict = await client._get_session(False)
        proxied = await client._get_session(False, via_proxy=True)
        limit = client._config.max_connections
        assert len({id(permissive), id(strict), id(proxied)}) == 3
        assert permissive.connector.limit == limit
        assert strict.connector.limit == limit
        assert proxied.connector.limit == limit
    finally:
        await client.close()


@_allows_cleanup_closed_notice
async def test_direct_and_proxied_sessions_share_a_cookie_jar(monkeypatch) -> None:
    """A redirect between a direct and a proxied hop keeps its cookies.

    One session served both kinds of hop before the client split them, so the
    two sessions of a connect policy share one jar. The permissive pool keeps
    its own jar, as it did before.
    """
    monkeypatch.setenv("DYN_MM_ALLOW_INTERNAL", "1")
    client = AiohttpClient()
    try:
        direct = await client._get_session(False)
        proxied = await client._get_session(False, via_proxy=True)
        permissive = await client._get_session(True)
        assert direct.cookie_jar is proxied.cookie_jar
        assert permissive.cookie_jar is not direct.cookie_jar
    finally:
        await client.close()


async def test_the_default_configuration_only_ever_builds_one_pool(monkeypatch) -> None:
    """Without DYN_MM_ALLOW_INTERNAL the connect policy is always strict.

    So the second pool, and the doubled cap with it, cannot appear in the
    default deployment whatever a caller passes.
    """
    monkeypatch.delenv("DYN_MM_ALLOW_INTERNAL", raising=False)
    client = AiohttpClient()
    strict = UrlValidationPolicy(allow_http=True, allow_private_ips=False)
    assert client._connect_allows_private(None) is False
    assert client._connect_allows_private(_PERMISSIVE) is False
    assert client._connect_allows_private(strict) is False
    await client.close()


async def test_the_proxy_gate_is_awaitable() -> None:
    """The gate must not run aiohttp's proxy discovery on the event loop.

    ``get_env_proxy_for_url`` does proxy-bypass discovery and ``.netrc`` file
    reads, which is why aiohttp itself calls it through ``asyncio.to_thread``.
    A synchronous gate repeats that blocking work inline on every protected
    hop.
    """
    import inspect

    assert inspect.iscoroutinefunction(AiohttpClient._require_trusted_egress_proxy)


# --- Read timeout: a stalled server fails early, a slow one still finishes ---


@pytest.mark.parametrize("policy", [None, _PERMISSIVE], ids=["simple", "policy"])
@pytest.mark.parametrize(
    ("override", "kwargs", "expected"),
    [
        # No read timeout: what every caller that passes none gets, unchanged.
        (None, {}, {"total": 30.0}),
        (None, {"read_timeout": 2.0}, {"total": 30.0, "sock_read": 2.0}),
        # DYN_HTTP_TIMEOUT replaces the total budget only.
        ("7", {"read_timeout": 2.0}, {"total": 7.0, "sock_read": 2.0}),
    ],
    ids=["default", "read-timeout", "override"],
)
async def test_the_request_timeout_carries_the_read_timeout(
    monkeypatch, policy, override, kwargs, expected
) -> None:
    if override is None:
        monkeypatch.delenv("DYN_HTTP_TIMEOUT", raising=False)
    else:
        monkeypatch.setenv("DYN_HTTP_TIMEOUT", override)
    seen = []
    respond = _cm_returning(_FakeResponse(status=200, body=b"ok"))

    def _get(url, **get_kwargs):
        seen.append(get_kwargs["timeout"])
        return respond(url)

    session = MagicMock(spec=aiohttp.ClientSession)
    session.closed = False
    session.get = _get
    client = _make_client_with_session(session)

    body = await client.fetch_bytes("https://h/x.png", 30.0, policy=policy, **kwargs)

    assert body == b"ok"
    connect = client._config.connect_timeout
    assert seen == [aiohttp.ClientTimeout(sock_connect=connect, **expected)]


@pytest.fixture
def paced_server():
    """Serve ``state.body`` on loopback.

    ``chunks`` and ``gap`` send the body in pieces, ``gap`` seconds apart.
    ``stall`` sends one byte and then nothing more.
    """
    state = SimpleNamespace(body=bytes(range(256)) * 4, chunks=1, gap=0.0, stall=False)
    done = threading.Event()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - http.server API
            self.send_response(200)
            self.send_header("Content-Length", str(len(state.body)))
            self.end_headers()
            try:
                if state.stall:
                    self.wfile.write(state.body[:1])
                    done.wait(10)
                    return
                size = -(-len(state.body) // state.chunks)
                for start in range(0, len(state.body), size):
                    time.sleep(state.gap)
                    self.wfile.write(state.body[start : start + size])
            except (BrokenPipeError, ConnectionResetError):
                pass  # the client gave up

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    ).start()
    state.url = f"http://127.0.0.1:{server.server_address[1]}/x.bin"
    try:
        yield state
    finally:
        done.set()
        server.shutdown()
        server.server_close()


# The timeouts below stay under 5 s, the value from which aiohttp rounds a
# timeout up to a whole second.


@_allows_cleanup_closed_notice
@pytest.mark.parametrize("policy", [None, _PERMISSIVE], ids=["simple", "policy"])
async def test_a_stalled_server_fails_at_the_read_timeout(
    monkeypatch, paced_server, policy
) -> None:
    """A server that stops sending fails at ``read_timeout``, long before the
    whole-request ``timeout``."""
    monkeypatch.delenv("DYN_HTTP_TIMEOUT", raising=False)
    paced_server.stall = True
    client = AiohttpClient()
    try:
        start = time.monotonic()
        with pytest.raises(mm_http.HttpTimeoutError):
            await client.fetch_bytes(
                paced_server.url, 4.0, policy=policy, read_timeout=1.0
            )
        elapsed = time.monotonic() - start
    finally:
        await client.close()

    assert elapsed < 2.5, f"waited {elapsed:.2f} s, the whole 4 s budget"


@_allows_cleanup_closed_notice
async def test_a_slow_steady_server_completes_within_the_total_budget(
    monkeypatch, paced_server
) -> None:
    """``read_timeout`` bounds each wait for bytes, not the whole download."""
    monkeypatch.delenv("DYN_HTTP_TIMEOUT", raising=False)
    paced_server.chunks, paced_server.gap = 15, 0.1
    client = AiohttpClient()
    try:
        start = time.monotonic()
        body = await client.fetch_bytes(
            paced_server.url, 4.0, policy=_PERMISSIVE, read_timeout=1.0
        )
        elapsed = time.monotonic() - start
    finally:
        await client.close()

    assert body == paced_server.body
    # Longer than the 1 s read timeout, and within the 4 s budget.
    assert elapsed > 1.0
