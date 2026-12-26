# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ``dynamo.common.http.url_validator``.

These cover scheme / IP / hostname / path / redirect logic in isolation of
the media loaders, so they run quickly with no network and no vLLM imports.
"""

from __future__ import annotations

import ipaddress
import logging
import re
import socket
from pathlib import Path
from typing import Any
from unittest.mock import patch
from urllib.parse import urlparse

import pytest
import yarl

from dynamo.common.http import HttpStatusError, url_validator
from dynamo.common.http.base import HttpClient
from dynamo.common.http.url_validator import (
    UrlValidationError,
    UrlValidationPolicy,
    describe_error_detail,
    describe_media_source,
    fast_url_scheme,
    is_blocked_ip,
    validate_local_path,
    validate_media_reference,
    validate_media_url,
    validate_url,
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.pre_merge,
    pytest.mark.gpu_0,
]


STRICT_HTTPS = UrlValidationPolicy()

PERMISSIVE = UrlValidationPolicy(
    allow_http=True,
    allow_private_ips=True,
)

_RUST_STRING_LITERAL = re.compile(r'"([^"\\]+)"')


def _find_rust_media_loader_source() -> Path:
    for parent in Path(__file__).resolve().parents:
        candidate = (
            parent / "lib" / "frontend" / "preprocessor" / "src" / "media" / "loader.rs"
        )
        if candidate.is_file():
            return candidate
    raise AssertionError("Could not locate the Rust media loader source")


def _rust_static_strings(source: str, name: str) -> set[str]:
    marker = f"static {name}:"
    declaration = source.find(marker)
    assert declaration >= 0, f"Rust {name} declaration not found"

    initializer = source.find("LazyLock::new(|| {", declaration)
    assert initializer >= 0, f"Rust {name} LazyLock initializer not found"
    array_start = source.find("[", initializer)
    array_end = source.find("]", array_start)
    assert (
        array_start >= 0 and array_end >= 0
    ), f"Rust {name} initializer is no longer a string array"

    values = set(_RUST_STRING_LITERAL.findall(source[array_start:array_end]))
    assert values, f"Rust {name} contains no string literals"
    return values


# ---------------------------------------------------------------------------
# is_blocked_ip()
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "ip",
    [
        "127.0.0.1",
        "10.0.0.1",
        "172.16.5.5",
        "192.168.1.1",
        "169.254.169.254",  # AWS metadata
        "100.64.0.1",  # CGNAT
        "0.0.0.0",
        "::1",
        "fe80::1",
        "fc00::1",
        "240.0.0.1",  # reserved
    ],
)
def test_is_blocked_ip_blocks_known_ranges(ip: str) -> None:
    assert is_blocked_ip(ip) is True


@pytest.mark.parametrize(
    "ip",
    [
        "8.8.8.8",
        "1.1.1.1",
        "93.184.216.34",  # example.com
        "2606:4700:4700::1111",  # Cloudflare
    ],
)
def test_is_blocked_ip_allows_public(ip: str) -> None:
    assert is_blocked_ip(ip) is False


def test_is_blocked_ip_non_ip_literal_returns_false() -> None:
    # A hostname, not an IP — is_blocked_ip only classifies literals.
    assert is_blocked_ip("example.com") is False


def test_python_and_rust_policy_constants_match() -> None:
    """Test that the production blocklists are synchronized."""
    rust_source = _find_rust_media_loader_source().read_text(encoding="utf-8")
    rust_networks = {
        ipaddress.ip_network(network)
        for network in _rust_static_strings(rust_source, "BLOCKED_IP_NETWORKS")
    }
    rust_hosts = _rust_static_strings(rust_source, "BLOCKED_HOSTS")

    assert set(url_validator._BLOCKED_IP_NETWORKS) == rust_networks
    assert set(url_validator._BLOCKED_HOSTS) == rust_hosts


def test_python_and_rust_data_url_cap_match() -> None:
    """The frontend and the workers read the same variable and default."""
    rust_source = _find_rust_media_loader_source().read_text(encoding="utf-8")
    assert f'"{url_validator.DYN_MM_MAX_DATA_URL_MB}"' in rust_source
    default = re.search(r"const DEFAULT_MAX_DATA_URL_MB: usize = (\d+);", rust_source)
    assert default is not None
    assert int(default.group(1)) == url_validator.DEFAULT_MAX_DATA_URL_MB


# ---------------------------------------------------------------------------
# validate_url() — scheme handling
# ---------------------------------------------------------------------------


async def test_validate_url_rejects_empty() -> None:
    with pytest.raises(UrlValidationError, match="empty"):
        await validate_url("", STRICT_HTTPS)


async def test_validate_url_rejects_http_by_default() -> None:
    with pytest.raises(UrlValidationError, match="not allowed"):
        await validate_url("http://example.com/x.png", STRICT_HTTPS)


async def test_validate_url_rejects_file_scheme() -> None:
    with pytest.raises(UrlValidationError, match="scheme 'file'"):
        await validate_url("file:///etc/passwd", STRICT_HTTPS)


async def test_validate_url_rejects_ftp() -> None:
    with pytest.raises(UrlValidationError, match="scheme 'ftp'"):
        await validate_url("ftp://example.com/x.png", STRICT_HTTPS)


async def test_validate_url_accepts_data_url_by_default() -> None:
    # data: URLs never touch the network — we allow them without further checks.
    await validate_url("data:image/png;base64,iVBORw0KGgoAAAA=", STRICT_HTTPS)


@pytest.mark.parametrize(
    "url",
    [
        "data:image/png;base64,AAAA",
        "DATA:image/png;base64,AAAA",
        " data:image/png;base64,AAAA",
        "https://example.com/x.png",
        "file:///etc/passwd",
        "/etc/passwd",
    ],
)
def test_fast_url_scheme_matches_urlparse(url: str) -> None:
    assert fast_url_scheme(url) == urlparse(url).scheme.lower()


_MIB = 1024 * 1024
_DATA_PREFIX = "data:text/plain;base64,"


def _data_url(size: int) -> str:
    """Return an ASCII data: URL of exactly ``size`` characters."""
    return _DATA_PREFIX + "A" * (size - len(_DATA_PREFIX))


async def test_validate_url_rejects_oversized_data_url(monkeypatch) -> None:
    # The cap is read per call, so a value set after import applies.
    monkeypatch.setenv("DYN_MM_MAX_DATA_URL_MB", "1")
    await validate_url(_data_url(_MIB), STRICT_HTTPS)
    with pytest.raises(
        UrlValidationError, match="exceeds the 1048576-byte limit"
    ) as exc_info:
        await validate_url(_data_url(_MIB + 1), STRICT_HTTPS)
    assert (
        "To raise the limit, set DYN_MM_MAX_DATA_URL_MB (in megabytes) "
        "on both the frontend and the workers." in str(exc_info.value)
    )


async def test_validate_url_measures_data_url_in_utf8_bytes(monkeypatch) -> None:
    # "é" is one character and two UTF-8 bytes: under the cap in characters,
    # over it in bytes.
    monkeypatch.setenv("DYN_MM_MAX_DATA_URL_MB", "1")
    url = _DATA_PREFIX + "é" * (_MIB // 2)
    assert len(url) < _MIB < len(url.encode("utf-8"))
    with pytest.raises(UrlValidationError, match="exceeds"):
        await validate_url(url, STRICT_HTTPS)


async def test_validate_url_measures_data_url_with_lone_surrogate() -> None:
    # A lone surrogate has no UTF-8 encoding. Measuring it must not raise
    # UnicodeEncodeError, which callers that catch UrlValidationError miss.
    await validate_url(_DATA_PREFIX + "\ud800", STRICT_HTTPS)


def test_max_data_url_bytes_defaults_when_unset_or_blank(monkeypatch) -> None:
    monkeypatch.delenv("DYN_MM_MAX_DATA_URL_MB", raising=False)
    assert url_validator.max_data_url_bytes() == 16 * _MIB
    monkeypatch.setenv("DYN_MM_MAX_DATA_URL_MB", " ")
    assert url_validator.max_data_url_bytes() == 16 * _MIB


@pytest.mark.parametrize("raw", ["abc", "1.5", "0", "-1"])
def test_max_data_url_bytes_falls_back_on_bad_value(monkeypatch, caplog, raw) -> None:
    monkeypatch.setenv("DYN_MM_MAX_DATA_URL_MB", raw)
    with caplog.at_level(logging.WARNING, logger=url_validator.__name__):
        assert url_validator.max_data_url_bytes() == 16 * _MIB
    assert "DYN_MM_MAX_DATA_URL_MB" in caplog.text


async def test_validate_url_http_allowed_when_opted_in() -> None:
    policy = PERMISSIVE
    # With public hostname + allow_private_ips=True (keeps DNS out of the test)
    await validate_url("http://example.com/x.png", policy)


@pytest.mark.parametrize(
    "url", ["https://example.com/x.png", "http://example.com/x.png"]
)
async def test_validate_url_rejects_remote_when_disabled(url: str) -> None:
    policy = UrlValidationPolicy(
        allow_http=True, allow_private_ips=True, allow_remote_urls=False
    )
    with pytest.raises(UrlValidationError, match="DYN_MM_ALLOW_REMOTE_URLS=0"):
        await validate_url(url, policy)


async def test_validate_url_accepts_data_url_when_remote_disabled() -> None:
    policy = UrlValidationPolicy(allow_remote_urls=False)
    await validate_url("data:image/png;base64,iVBORw0KGgoAAAA=", policy)


# ---------------------------------------------------------------------------
# validate_url() — IP literal handling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "https://127.0.0.1/x.png",
        "https://169.254.169.254/latest/meta-data/",
        "https://10.0.0.5/x.png",
        "https://192.168.1.1/x.png",
        "https://[::1]/x.png",
    ],
)
async def test_validate_url_rejects_private_ip_literal(url: str) -> None:
    with pytest.raises(UrlValidationError, match="blocked range"):
        await validate_url(url, STRICT_HTTPS)


async def test_validate_url_allows_public_ip_literal() -> None:
    # Public IP literal and allow_private_ips=False — should pass the IP test
    # and skip DNS resolution (the IP path short-circuits).
    await validate_url("https://8.8.8.8/x.png", STRICT_HTTPS)


async def test_validate_url_allows_private_ip_when_opted_in() -> None:
    await validate_url("https://127.0.0.1/x.png", PERMISSIVE)


# ---------------------------------------------------------------------------
# validate_url() — blocked hostnames
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "host",
    [
        "localhost",
        "metadata.google.internal",
        "metadata",
        "kubernetes.default.svc",
    ],
)
async def test_validate_url_rejects_blocked_hostname(host: str) -> None:
    with pytest.raises(UrlValidationError, match="blocked"):
        await validate_url(f"https://{host}/path", STRICT_HTTPS)


# ---------------------------------------------------------------------------
# validate_url() — DNS resolution
# ---------------------------------------------------------------------------


def _fake_getaddrinfo(addrs: list[str]):
    def _impl(host: str, *_args: Any, **_kwargs: Any):
        return [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", (addr, 0)) for addr in addrs
        ]

    return _impl


async def test_validate_url_rejects_host_resolving_to_private_ip() -> None:
    with patch(
        "dynamo.common.http.url_validator.socket.getaddrinfo",
        side_effect=_fake_getaddrinfo(["10.0.0.5"]),
    ):
        with pytest.raises(UrlValidationError, match="blocked IP"):
            await validate_url("https://attacker.example.com/x.png", STRICT_HTTPS)


async def test_validate_url_rejects_host_if_any_ip_is_private() -> None:
    # Even if the host resolves to a public IP too, any blocked IP is fatal.
    with patch(
        "dynamo.common.http.url_validator.socket.getaddrinfo",
        side_effect=_fake_getaddrinfo(["8.8.8.8", "169.254.169.254"]),
    ):
        with pytest.raises(UrlValidationError, match="169.254.169.254"):
            await validate_url("https://mixed.example.com/x.png", STRICT_HTTPS)


async def test_validate_url_accepts_public_host() -> None:
    with patch(
        "dynamo.common.http.url_validator.socket.getaddrinfo",
        side_effect=_fake_getaddrinfo(["93.184.216.34"]),
    ):
        await validate_url("https://example.com/x.png", STRICT_HTTPS)


async def test_validate_url_resolution_failure_raises() -> None:
    with patch(
        "dynamo.common.http.url_validator.socket.getaddrinfo",
        side_effect=socket.gaierror("nodename nor servname provided"),
    ):
        with pytest.raises(UrlValidationError, match="Could not resolve"):
            await validate_url("https://does-not-exist.invalid/x.png", STRICT_HTTPS)


async def test_validate_url_skips_resolution_when_private_allowed() -> None:
    # In developer mode we short-circuit DNS to keep tests deterministic.
    with patch("dynamo.common.http.url_validator.socket.getaddrinfo") as resolver:
        await validate_url("https://example.com/x.png", PERMISSIVE)
        resolver.assert_not_called()


# ---------------------------------------------------------------------------
# validate_local_path()
# ---------------------------------------------------------------------------


def test_validate_local_path_rejected_when_disabled() -> None:
    with pytest.raises(UrlValidationError, match="not permitted"):
        validate_local_path("/etc/passwd", STRICT_HTTPS)


def test_validate_local_path_accepts_inside_prefix(tmp_path) -> None:
    media = tmp_path / "media"
    media.mkdir()
    target = media / "sample.png"
    target.write_bytes(b"\x89PNG\r\n")

    policy = UrlValidationPolicy(allowed_local_path=str(media))
    resolved = validate_local_path(str(target), policy)
    assert resolved == target.resolve()


def test_validate_local_path_rejects_outside_prefix(tmp_path) -> None:
    media = tmp_path / "media"
    media.mkdir()
    other = tmp_path / "secrets"
    other.mkdir()
    secret = other / "creds.txt"
    secret.write_text("hunter2")

    policy = UrlValidationPolicy(allowed_local_path=str(media))
    with pytest.raises(UrlValidationError, match="outside the allowed directory"):
        validate_local_path(str(secret), policy)


def test_validate_local_path_rejects_symlink_escape(tmp_path) -> None:
    media = tmp_path / "media"
    media.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret")
    link = media / "link.png"
    link.symlink_to(outside)

    policy = UrlValidationPolicy(allowed_local_path=str(media))
    # Path.resolve() follows the symlink; the target is outside the prefix.
    with pytest.raises(UrlValidationError, match="outside the allowed directory"):
        validate_local_path(str(link), policy)


def test_validate_local_path_missing_file(tmp_path) -> None:
    policy = UrlValidationPolicy(allowed_local_path=str(tmp_path))
    with pytest.raises(UrlValidationError, match="File not found"):
        validate_local_path(str(tmp_path / "nope.png"), policy)


def test_validate_local_path_missing_prefix(tmp_path) -> None:
    target = tmp_path / "sample.png"
    target.write_bytes(b"x")
    policy = UrlValidationPolicy(allowed_local_path=str(tmp_path / "does-not-exist"))
    with pytest.raises(UrlValidationError, match="allowed_local_path does not exist"):
        validate_local_path(str(target), policy)


# ---------------------------------------------------------------------------
# UrlValidationPolicy.from_env()
# ---------------------------------------------------------------------------


def test_policy_from_env_defaults(monkeypatch) -> None:
    monkeypatch.delenv("DYN_MM_ALLOW_INTERNAL", raising=False)
    monkeypatch.delenv("DYN_MM_LOCAL_PATH", raising=False)
    monkeypatch.delenv("DYN_MM_ALLOW_REMOTE_URLS", raising=False)

    policy = UrlValidationPolicy.from_env()
    assert policy.allow_http is False
    assert policy.allow_private_ips is False
    assert policy.allowed_local_path is None
    assert policy.allow_remote_urls is True


@pytest.mark.parametrize("raw, expected", [("0", False), ("on", True), ("", True)])
def test_policy_from_env_allow_remote_urls(monkeypatch, raw, expected) -> None:
    monkeypatch.setenv("DYN_MM_ALLOW_REMOTE_URLS", raw)
    assert UrlValidationPolicy.from_env().allow_remote_urls is expected


def test_policy_from_env_allow_internal(monkeypatch) -> None:
    monkeypatch.setenv("DYN_MM_ALLOW_INTERNAL", "1")
    monkeypatch.setenv("DYN_MM_LOCAL_PATH", "/data/media")

    policy = UrlValidationPolicy.from_env()
    assert policy.allow_http is True
    assert policy.allow_private_ips is True
    assert policy.allowed_local_path == "/data/media"


# Fetch-with-revalidation tests now live in test_http_backends.py where
# they exercise the backend-neutral facade path against the aiohttp
# client. See ``test_fetch_with_policy_*``.


# ---------------------------------------------------------------------------
# validate_media_url() — high-level facade used by media loaders
#
# Exercised here once with a generic file extension; the per-loader test files
# only keep a single wiring smoke test confirming the loader plumbs its
# url_policy through to this function.
# ---------------------------------------------------------------------------


async def test_validate_media_url_converts_local_paths(tmp_path) -> None:
    media_path = tmp_path / "sample.bin"
    media_path.write_bytes(b"data")

    policy = UrlValidationPolicy(allowed_local_path=str(tmp_path))

    assert (
        await validate_media_url(str(media_path), policy)
        == media_path.resolve().as_uri()
    )


async def test_validate_media_url_preserves_data_urls() -> None:
    data_url = "data:application/octet-stream;base64,Zm9v"
    policy = UrlValidationPolicy()
    assert await validate_media_url(data_url, policy) == data_url


async def test_validate_media_url_preserves_http_urls() -> None:
    url = "https://example.com/sample.bin"
    assert await validate_media_url(url, PERMISSIVE) == url


async def test_validate_media_url_rejects_bare_path_by_default(tmp_path) -> None:
    media_path = tmp_path / "sample.bin"
    media_path.write_bytes(b"data")

    policy = UrlValidationPolicy()

    with pytest.raises(UrlValidationError, match="Local media paths are not permitted"):
        await validate_media_url(str(media_path), policy)


async def test_validate_media_url_rejects_private_ip() -> None:
    policy = UrlValidationPolicy()

    with pytest.raises(UrlValidationError):
        await validate_media_url("https://169.254.169.254/sample.bin", policy)


async def test_validate_media_url_accepts_file_uri_inside_prefix(tmp_path) -> None:
    media_path = tmp_path / "sample.bin"
    media_path.write_bytes(b"data")
    policy = UrlValidationPolicy(allowed_local_path=str(tmp_path))

    file_uri = media_path.resolve().as_uri()
    assert await validate_media_url(file_uri, policy) == file_uri


async def test_validate_media_url_rejects_file_uri_outside_prefix(tmp_path) -> None:
    allowed = tmp_path / "media"
    allowed.mkdir()
    other = tmp_path / "secret.bin"
    other.write_bytes(b"data")
    policy = UrlValidationPolicy(allowed_local_path=str(allowed))

    with pytest.raises(UrlValidationError, match="outside the allowed directory"):
        await validate_media_url(other.resolve().as_uri(), policy)


async def test_validate_media_url_rejects_a_percent_encoded_nul(tmp_path) -> None:
    """%00 must stay a UrlValidationError, not leak out as a bare ValueError.

    file:// paths are percent-decoded, so %00 reaches Path.resolve() as a real
    NUL and lstat() raises ValueError rather than OSError. Callers key their
    4xx-vs-5xx decision on the UrlValidationError type (see image_loader and
    video_loader), so letting a plain ValueError escape turns a rejected input
    into a server error.
    """
    policy = UrlValidationPolicy(allowed_local_path=str(tmp_path))

    with pytest.raises(UrlValidationError):
        await validate_media_url(f"file://{tmp_path}/x%00.png", policy)


def test_validate_local_path_bounds_the_path_in_its_message(tmp_path) -> None:
    """The rejected path is client-supplied and unbounded; the message is not.

    It lands in an error response and in a log line, so one request would
    otherwise amplify into that much text at every sink.
    """
    policy = UrlValidationPolicy(allowed_local_path=str(tmp_path))
    path = "/nope/" + "A" * 200_000 + ".png"

    with pytest.raises(UrlValidationError) as excinfo:
        validate_local_path(path, policy)

    assert len(str(excinfo.value)) < 500
    assert "200010 chars" in str(excinfo.value)  # true size stays visible


def test_validate_local_path_bounds_the_oserror_diagnostic(tmp_path) -> None:
    """The errno text repeats the filename, which the label bound does not cover.

    The ``/nope/`` case above stops at the missing parent and never reaches the
    filesystem. Under an *existing* parent the name is handed to lstat(),
    ENAMETOOLONG comes back, and ``str(exc)`` carries the whole
    200,000-character filename into the same error response and log line the
    label bound was there to protect.
    """
    policy = UrlValidationPolicy(allowed_local_path=str(tmp_path))
    path = str(tmp_path / ("n" * 200_000))

    with pytest.raises(UrlValidationError) as excinfo:
        validate_local_path(path, policy)

    assert len(str(excinfo.value)) < 500
    assert "n" * 200 not in str(excinfo.value)


def test_describe_media_source_bounds_data_uri_metadata() -> None:
    """Eliding the payload is not enough: the media-type field is client-supplied.

    Everything before the comma is the metadata, so a reference of
    ``"data:" + "A" * 200_000 + ",AAAA"`` rendered a 200,036-character label with
    the payload already elided. Omitting the comma takes the same branch.
    """
    for source in ("data:" + "A" * 200_000 + ",AAAA", "data:" + "A" * 200_000):
        label = describe_media_source(source)

        assert len(label) < 500
        assert "A" * 200 not in label
        assert f"({len(source)} chars" in label  # true size stays visible


@pytest.mark.parametrize("scheme", ["data", "DATA", " \tDaTa"])
def test_describe_media_source_elides_data_uri_payload(scheme) -> None:
    label = describe_media_source(scheme + ":image/png;base64," + "A" * 50_000)

    assert label.startswith("data:image/png (")
    assert "payload elided" in label


@pytest.mark.parametrize("scheme", ["data", "DATA", " \tDaTa"])
def test_malformed_inline_source_label_elides_payload(scheme) -> None:
    source = scheme + "://[;base64,private-inline-payload"

    label = describe_media_source(source)

    assert "private-inline-payload" not in label
    assert len(label) < 200


@pytest.mark.parametrize(
    "source, expected",
    [
        (
            "https://user:private-password@example.com/ref.png?sig=private-token#private-fragment",
            "https://example.com/ref.png",
        ),
        ("http://example.com/ref.png?sig=private-token", "http://example.com/ref.png"),
        (
            "https://user:private-password@[::1]:1234/ref.png?sig=private-token",
            "https://[::1]:1234/ref.png",
        ),
    ],
)
def test_http_source_label_redacts_credentials(source, expected) -> None:
    assert describe_media_source(source) == expected


def test_validate_local_path_keeps_an_ordinary_path_intact(tmp_path) -> None:
    """Control: bounding must not change the message for a normal path."""
    policy = UrlValidationPolicy(allowed_local_path=str(tmp_path))

    with pytest.raises(UrlValidationError, match=r"Path '/etc/passwd' is outside"):
        validate_local_path("/etc/passwd", policy)


async def test_validate_media_reference_rejects_empty(tmp_path) -> None:
    """Parity with validate_media_url, which guards the empty string."""
    policy = UrlValidationPolicy(allowed_local_path=str(tmp_path))

    with pytest.raises(UrlValidationError, match="empty"):
        await validate_media_reference("", policy)


@pytest.mark.parametrize(
    "url",
    [
        "https:///" + "A" * 200_000,  # no host component
        "A" * 200_000 + "://x",  # scheme is client-supplied too
    ],
    ids=["missing-host", "oversized-scheme"],
)
async def test_validate_url_bounds_the_url_in_its_message(url) -> None:
    """These messages became client-visible once the diffusion handlers
    started mapping UrlValidationError to a 400 that carries the reason."""
    with pytest.raises(UrlValidationError) as excinfo:
        await validate_url(url, STRICT_HTTPS)

    assert len(str(excinfo.value)) < 500


async def test_redirect_chain_in_the_limit_message_is_bounded() -> None:
    """The chain is entirely attacker-chosen URLs."""
    from dynamo.common.http.base import HttpClient

    long_hop = "https://example.com/" + "A" * 200_000

    class _Client(HttpClient):
        async def _fetch_simple(
            self, url, timeout, *, max_bytes=None, policy=None, read_timeout=None
        ):
            raise AssertionError("unused")

        async def _fetch_body_or_redirect(
            self, url, timeout, *, max_bytes=None, policy=None, read_timeout=None
        ):
            return None, long_hop

        async def close(self):
            return None

    policy = UrlValidationPolicy(allow_http=True, allow_private_ips=True)
    with pytest.raises(UrlValidationError, match="Too many redirects") as excinfo:
        await _Client().fetch_bytes(long_hop, 1.0, policy=policy)

    assert len(str(excinfo.value)) < 1000


async def test_a_data_uri_does_not_pay_for_a_label_it_cannot_use(monkeypatch) -> None:
    """describe_media_source copies the source, and a data: URI is the payload.

    The data branch returns before any message is built, so building the label
    first made validate_url O(payload): 1.35 ms for a 32 MiB URI against
    0.03 ms after.
    """
    calls = []
    monkeypatch.setattr(
        url_validator,
        "describe_media_source",
        lambda src, *a, **kw: calls.append(src) or src,
    )

    url = "data:image/png;base64,AAAA"
    assert await url_validator.validate_url(url, STRICT_HTTPS) == url
    assert calls == []


def test_missing_allowed_dir_does_not_name_it(tmp_path) -> None:
    """Same disclosure as the 'outside the allowed directory' message below it:
    this one reaches the client too, on an ordinary misconfiguration."""
    policy = UrlValidationPolicy(allowed_local_path=str(tmp_path / "gone"))
    # The input itself must resolve, or "File not found" fires first.
    media = tmp_path / "x.png"
    media.write_bytes(b"x")

    with pytest.raises(UrlValidationError, match="does not exist") as excinfo:
        validate_local_path(str(media), policy)

    assert "gone" not in str(excinfo.value)


def test_describe_error_detail_keeps_a_short_detail_intact() -> None:
    assert describe_error_detail("[Errno 8] not known") == "[Errno 8] not known"


def test_describe_error_detail_bounds_from_both_ends() -> None:
    detail = "head-of-the-message " + "x" * 40_000 + " tail-of-the-message"
    label = describe_error_detail(detail)

    assert len(label) < 300
    assert label.startswith("head-of-the-message")
    assert label.endswith("tail-of-the-message")
    assert str(len(detail)) in label  # true size stays visible


def test_describe_error_detail_redacts_a_presigned_url_in_the_text() -> None:
    signature = "0123456789abcdef" * 16
    url = (
        "https://bucket.s3.amazonaws.com/clip.wav?X-Amz-Algorithm=AWS4-HMAC-SHA256"
        f"&X-Amz-Expires=900&X-Amz-Signature={signature}"
    )
    for detail in (url, f"Invalid URL: '{url}'", f"Bad request to {url} (closed)"):
        label = describe_error_detail(detail)

        assert signature not in label
        assert "X-Amz" not in label
        assert "bucket.s3.amazonaws.com/clip.wav" in label


@pytest.mark.parametrize(
    "url",
    [
        "https://[2606:4700::1111]/img.png",
        "https://bucket.s3.amazonaws.com/a(1)/img.png",
        "https://bucket.example/o'reilly/img.png",
    ],
    ids=["ipv6_host", "parenthesis_in_path", "apostrophe_in_path"],
)
def test_presigned_url_with_brackets_stays_out_of_http_errors(url) -> None:
    """A bracketed IPv6 host, a parenthesis or an apostrophe in the path must
    not end the match early and leave the query unredacted."""
    signed = f"{url}?X-Amz-Expires=900&X-Amz-Signature={'0123456789abcdef' * 16}"
    error = HttpStatusError(400, f"Connection error loading image: '{signed}'", signed)

    for text in (
        describe_error_detail(f"Invalid URL: {signed}"),
        str(error),
        error.message,
    ):
        assert "0123456789abcdef" not in text
        assert "X-Amz" not in text


# ---------------------------------------------------------------------------
# normalize_allowed_domain / UrlValidationPolicy.allowed_domains
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("example.com", "example.com"),
        (" Example.COM. ", "example.com"),  # whitespace, case, trailing dot
        ("8.8.8.8", "8.8.8.8"),
        ("[::1]", "::1"),  # brackets stripped, canonical form
        ("[2001:0DB8:0:0:0:0:0:1]", "2001:db8::1"),
        ("bücher.de", "xn--bcher-kva.de"),  # IDNA
    ],
)
def test_normalize_allowed_domain(raw: str, expected: str) -> None:
    assert url_validator.normalize_allowed_domain(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        ".",
        "https://example.com",
        "example.com:8080",
        "example.com/path",
        "example.com?q=1",
        "example.com#f",
        "user@example.com",
        "[::1",  # unbalanced bracket -> ip parse fails -> ':' rejected
    ],
)
def test_normalize_allowed_domain_rejects_non_hosts(raw: str) -> None:
    with pytest.raises(ValueError):
        url_validator.normalize_allowed_domain(raw)


def test_normalize_allowed_domain_rejects_non_string() -> None:
    with pytest.raises(ValueError):
        url_validator.normalize_allowed_domain(123)  # type: ignore[arg-type]


def test_policy_normalizes_allowed_domains() -> None:
    policy = UrlValidationPolicy(allowed_domains=frozenset({"Example.COM.", "[::1]"}))
    assert policy.allowed_domains == frozenset({"example.com", "::1"})


def test_policy_rejects_invalid_allowed_domain_entry() -> None:
    with pytest.raises(ValueError):
        UrlValidationPolicy(allowed_domains=frozenset({"https://example.com"}))


def test_policy_rejects_bare_string_allowed_domains() -> None:
    # A bare string would silently become single-character domains.
    with pytest.raises(TypeError, match="not str/bytes"):
        UrlValidationPolicy(allowed_domains="example.com")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("url", "policy"),
    [
        # Allowed host passes (public DNS answer, private-IP check still runs).
        (
            "https://Example.COM/x.mp4",
            UrlValidationPolicy(allowed_domains=frozenset({"example.com"})),
        ),
        # An IP literal in the allowlist matches the URL's literal host.
        (
            "https://8.8.8.8/x.mp4",
            UrlValidationPolicy(allowed_domains=frozenset({"8.8.8.8"})),
        ),
    ],
)
async def test_validate_url_allowed_domains_passes(
    url: str, policy: UrlValidationPolicy
) -> None:
    with patch(
        "dynamo.common.http.url_validator.socket.getaddrinfo",
        side_effect=_fake_getaddrinfo(["93.184.216.34"]),
    ):
        assert await validate_url(url, policy) == url


@pytest.mark.parametrize(
    ("url", "policy"),
    [
        # Host outside the allowlist.
        (
            "https://attacker.example.com/x.mp4",
            UrlValidationPolicy(allowed_domains=frozenset({"example.com"})),
        ),
        # Subdomains are not implied by an allowed parent domain.
        (
            "https://cdn.example.com/x.mp4",
            UrlValidationPolicy(allowed_domains=frozenset({"example.com"})),
        ),
        # An empty allowlist fails closed: every host is rejected.
        (
            "https://example.com/x.mp4",
            UrlValidationPolicy(allowed_domains=frozenset()),
        ),
        # allow_private_ips does not bypass the allowlist.
        (
            "https://internal.example.com/x.mp4",
            UrlValidationPolicy(
                allow_private_ips=True, allowed_domains=frozenset({"example.com"})
            ),
        ),
        # An allowlisted host that resolves to a private IP is still blocked
        # by the resolver check when allow_private_ips is False.
        (
            "https://rebinding.example.com/x.mp4",
            UrlValidationPolicy(allowed_domains=frozenset({"rebinding.example.com"})),
        ),
    ],
    ids=[
        "disallowed",
        "subdomain",
        "empty-fails-closed",
        "private-ips-no-bypass",
        "allowed-host-private-ip",
    ],
)
async def test_validate_url_allowed_domains_rejects(
    url: str, policy: UrlValidationPolicy
) -> None:
    # The allowlist check runs before DNS: getaddrinfo must never be called
    # for a host outside it. For the private-resolution case the resolver IS
    # reached -- but only with the blocked-IP answer, so it still fails.
    addrs = ["10.0.0.5"] if "rebinding" in url else ["93.184.216.34"]
    with patch(
        "dynamo.common.http.url_validator.socket.getaddrinfo",
        side_effect=_fake_getaddrinfo(addrs),
    ) as resolver:
        with pytest.raises(UrlValidationError):
            await validate_url(url, policy)
    if "rebinding" not in url:
        resolver.assert_not_called()


async def test_validate_url_data_url_unaffected_by_allowed_domains() -> None:
    policy = UrlValidationPolicy(allowed_domains=frozenset())
    url = "data:video/mp4;base64,AAAA"
    assert await validate_url(url, policy) == url


# ---------------------------------------------------------------------------
# allowed_domains across redirect hops (HttpClient._fetch_with_revalidation)
# ---------------------------------------------------------------------------


class _HopClient(HttpClient):
    """Scripted hop client: returns queued (body, redirect) results in order."""

    def __init__(self, script):
        super().__init__()
        self._script = list(script)
        self.hops: list[str] = []

    async def _fetch_simple(
        self, url, timeout, *, max_bytes=None, policy=None, read_timeout=None
    ):
        raise AssertionError("unused")

    async def _fetch_body_or_redirect(
        self, url, timeout, *, max_bytes=None, policy=None, read_timeout=None
    ):
        self.hops.append(url)
        return self._script[len(self.hops) - 1]

    async def close(self):
        return None


async def test_fetch_redirect_to_disallowed_domain_blocked() -> None:
    """The allowlist revalidates before every redirect hop connects."""
    policy = UrlValidationPolicy(allowed_domains=frozenset({"example.com"}))
    client = _HopClient([(None, "https://evil.example.net/payload.mp4")])
    with (
        patch(
            "dynamo.common.http.url_validator.socket.getaddrinfo",
            side_effect=_fake_getaddrinfo(["93.184.216.34"]),
        ),
        pytest.raises(UrlValidationError, match="allowed_domains"),
    ):
        await client.fetch_bytes("https://example.com/start.mp4", 30.0, policy=policy)
    # Hop 0 connected; hop 1's URL was rejected before any fetch for it ran.
    assert client.hops == ["https://example.com/start.mp4"]


async def test_fetch_redirect_to_allowed_domain_succeeds() -> None:
    policy = UrlValidationPolicy(
        allowed_domains=frozenset({"example.com", "cdn.example.org"})
    )
    client = _HopClient(
        [(None, "https://cdn.example.org/final.mp4"), (b"video-bytes", None)]
    )
    with patch(
        "dynamo.common.http.url_validator.socket.getaddrinfo",
        side_effect=_fake_getaddrinfo(["93.184.216.34"]),
    ):
        body = await client.fetch_bytes(
            "https://example.com/start.mp4", 30.0, policy=policy
        )
    assert body == b"video-bytes"
    assert client.hops == [
        "https://example.com/start.mp4",
        "https://cdn.example.org/final.mp4",
    ]


# ---------------------------------------------------------------------------


def test_normalize_allowed_domain_uts46_matches_yarl() -> None:
    """Non-ASCII entries canonicalize the way aiohttp/yarl dial them."""
    assert (
        url_validator.normalize_allowed_domain("faß.de")
        == "xn--fa-hia.de"
        == yarl.URL("https://faß.de/v.mp4").raw_host
    )
    # Fullwidth dots count as separators under UTS #46.
    assert url_validator.normalize_allowed_domain("faß.de。") == "xn--fa-hia.de"


def test_normalize_allowed_domain_keeps_ascii_underscore_names() -> None:
    assert (
        url_validator.normalize_allowed_domain("my_svc.internal") == "my_svc.internal"
    )


async def test_validate_url_idn_host_matches_punycode_allowlist() -> None:
    # The raw IDN form of fass.de is a different name: it stays rejected.
    with pytest.raises(UrlValidationError):
        await validate_url(
            "https://faß.de/v.mp4",
            UrlValidationPolicy(allowed_domains=frozenset({"fass.de"})),
        )
    with patch(
        "dynamo.common.http.url_validator.socket.getaddrinfo",
        side_effect=_fake_getaddrinfo(["93.184.216.34"]),
    ) as resolver:
        await validate_url(
            "https://faß.de/v.mp4",
            UrlValidationPolicy(allowed_domains=frozenset({"xn--fa-hia.de"})),
        )
    # DNS runs on the punycode name aiohttp actually dials.
    assert resolver.call_args[0][0] == "xn--fa-hia.de"


async def test_validate_url_fullwidth_localhost_stays_blocked() -> None:
    """UTS #46 maps ｌｏｃａｌｈｏｓｔ to localhost, which _BLOCKED_HOSTS catches."""
    with pytest.raises(UrlValidationError, match="blocked"):
        await validate_url("https://ｌｏｃａｌｈｏｓｔ/v.mp4", UrlValidationPolicy())
