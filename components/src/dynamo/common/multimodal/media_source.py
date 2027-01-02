# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read media bytes from the non-HTTP sources the hardware decoder can use.

``fetch_bytes`` only speaks HTTP(S), so ``file://`` and ``data:`` media never
produced bytes at the routing layer and could not reach NVDEC -- they fell
through to the software decoder instead. The codec-compliant runtime images
ship no software video decoder, so that fallback no longer resolves and those
schemes lost video support entirely. This module supplies the missing bytes so
H.264/H.265 from a local file or a data URI decodes on the GPU like any other
source.

``file://`` stays behind ``validate_local_path``: local access is refused
unless ``DYN_MM_LOCAL_PATH`` is set, paths are resolved before the prefix check
(so symlinks cannot escape), and this adds no read surface beyond what the
existing media connectors already allow under the same policy.
"""

from __future__ import annotations

import asyncio
import base64
import errno
import logging
import os
import stat
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, Final, TypeVar
from urllib.parse import unquote, urlparse
from urllib.request import url2pathname

from dynamo._core import b64decode as _b64decode
from dynamo.common.http.url_validator import (
    SOURCE_LABEL_LIMIT,
    MediaSizeError,
    UrlValidationError,
    UrlValidationPolicy,
    describe_media_source,
    validate_local_path,
)

logger = logging.getLogger(__name__)

_T = TypeVar("_T")

# describe_media_source now lives beside the validators, which have to bound a
# client-supplied source in their own messages and cannot import this package
# (it pulls in torch). Re-exported here because callers import it from here.
__all__ = [
    "LOCAL_MEDIA_SCHEMES",
    "SOURCE_LABEL_LIMIT",
    "decode_data_uri",
    "decode_data_uri_head",
    "describe_media_source",
    "is_local_media_url",
    "off_loop_if_large",
    "read_local_media_bytes",
]

# Schemes this module can turn into bytes. http(s) is deliberately absent: it
# belongs to fetch_bytes, which applies SSRF revalidation on every redirect hop.
LOCAL_MEDIA_SCHEMES = frozenset({"file", "data"})


def is_local_media_url(url: str) -> bool:
    """True when :func:`read_local_media_bytes` can produce bytes for ``url``."""
    return urlparse(url).scheme in LOCAL_MEDIA_SCHEMES


def _padding_len(body: str) -> int:
    """Count trailing ``=`` without copying a multi-megabyte ``body``."""
    end = len(body)
    while body.endswith("=", 0, end):
        block = body[max(0, end - 4096) : end]
        end -= len(block) - len(block.rstrip("="))
    return len(body) - end


def decode_data_uri(url: str, max_bytes: int | None = None) -> bytes:
    """Decode a ``data:`` URI body to bytes.

    Only base64 payloads are accepted: a percent-encoded body would have to be
    re-encoded to bytes by guessing a charset, and media data URIs are base64
    in practice. ``max_bytes`` bounds the decoded size before anything is
    decoded, as ``fetch_bytes`` bounds a download.

    The payload is located by index and decoded in place by ``dynamo._core``
    with the GIL released. ``str.partition`` or a slice would copy the whole
    payload under the GIL, and ``base64.b64decode`` holds the GIL for the whole
    decode, which stalls every other Python thread on a multi-megabyte payload.
    """
    meta_start = url.find(":") + 1
    comma = url.find(",", meta_start) if meta_start else -1
    if comma == -1:
        raise UrlValidationError("Malformed data URI: missing ',' separator")
    if "base64" not in url[meta_start:comma].split(";"):
        raise UrlValidationError("Unsupported data URI: expected base64 payload")
    body, start = url, comma + 1
    if max_bytes is not None:
        # Percent escapes can triple each base64 character. Bound the raw
        # payload before unquoting, then check the decoded size below.
        max_encoded_chars = 4 * ((max_bytes + 2) // 3)
        if len(body) - start > 3 * max_encoded_chars:
            raise MediaSizeError(
                f"Data URI payload exceeds the maximum allowed size ({max_bytes} bytes)"
            )
    # Percent escapes are rare: only then copy the payload to unquote it.
    if body.find("%", start) != -1:
        body, start = unquote(body[start:]), 0
    if max_bytes is not None:
        # Padding after complete base64 quartets is accepted, so count symbols.
        if (len(body) - start - _padding_len(body)) * 3 // 4 > max_bytes:
            raise MediaSizeError(
                f"Data URI payload exceeds the maximum allowed size ({max_bytes} bytes)"
            )
    try:
        return _b64decode(body, start)
    except ValueError as exc:
        raise UrlValidationError(f"Malformed base64 in data URI: {exc}") from exc


# Hashing or decoding a data: URL this short takes under 0.1 ms, about what the
# hops to a worker thread and back cost. A longer one would stall the event loop.
_INLINE_DATA_URL_CHARS: Final = 64 * 1024

# Its own small pool, so that a burst of inline media cannot fill asyncio's
# default executor, which the Pillow decodes and other to_thread callers share.
# Two threads suffice for images: hashing and decoding one takes a small
# fraction of the time of the Pillow decode that follows.
_DATA_URL_EXECUTOR: Final = ThreadPoolExecutor(
    max_workers=2, thread_name_prefix="mm-data-url"
)


async def off_loop_if_large(func: Callable[..., _T], url: str, **kwargs: Any) -> _T:
    """Call ``func(url, **kwargs)``, on a data-URL thread when ``url`` is long.

    This spares the event loop only if ``func`` releases the GIL, as
    :func:`decode_data_uri` does.
    """
    if len(url) <= _INLINE_DATA_URL_CHARS:
        return func(url, **kwargs)
    return await asyncio.get_running_loop().run_in_executor(
        _DATA_URL_EXECUTOR, partial(func, url, **kwargs)
    )


def decode_data_uri_head(url: str, num_bytes: int) -> bytes:
    """Decode about the first ``num_bytes`` of a base64 ``data:`` URI body.

    Reads only a prefix of ``url``, so the cost does not grow with the
    payload. For a payload vLLM has already base64-decoded, which is
    unescaped base64.
    """
    start = url.index(",") + 1
    num_chars = 4 * -(-num_bytes // 3)
    return base64.b64decode(url[start : start + num_chars])


_LOCAL_FILE_READ_CHUNK_BYTES: Final = 64 * 1024


def _read_regular_file_bytes(path: Path, max_bytes: int | None) -> bytes:
    """Read a regular file, refusing non-regular paths and oversized reads.

    ``O_NONBLOCK`` plus the ``fstat`` check keeps FIFOs, sockets, and devices
    from blocking the event loop or the worker thread: the open fails or the
    mode check rejects before a byte is read. ``st_size`` bounds the read up
    front and the chunked loop caps it again so a file that grows mid-read
    still cannot exceed ``max_bytes``.
    """
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    except OSError as exc:
        if exc.errno in (errno.ENXIO, errno.EISDIR):
            raise UrlValidationError(
                f"Local media path '{describe_media_source(str(path))}' "
                "is not a regular file"
            ) from exc
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise UrlValidationError(
                f"Local media path '{describe_media_source(str(path))}' "
                "is not a regular file"
            )
        if max_bytes is not None and st.st_size > max_bytes:
            raise MediaSizeError(
                f"Local media file '{describe_media_source(str(path))}' "
                f"exceeds the maximum allowed size ({max_bytes} bytes)"
            )
    except BaseException:
        os.close(fd)
        raise
    with os.fdopen(fd, "rb") as handle:
        if max_bytes is None:
            return handle.read()
        buf = bytearray()
        while chunk := handle.read(_LOCAL_FILE_READ_CHUNK_BYTES):
            if len(buf) + len(chunk) > max_bytes:
                raise MediaSizeError(
                    f"Local media file '{describe_media_source(str(path))}' "
                    f"exceeds the maximum allowed size ({max_bytes} bytes)"
                )
            buf += chunk
        return bytes(buf)


async def read_local_media_bytes(
    url: str, policy: UrlValidationPolicy, *, max_bytes: int | None = None
) -> bytes:
    """Return the bytes behind a ``file://`` or ``data:`` media URL.

    Raises ``UrlValidationError`` when the scheme is unsupported, when local
    access is disabled or the path escapes ``allowed_local_path``, or when a
    data URI is malformed. ``MediaSizeError`` bounds ``file://`` and ``data:``
    payloads to ``max_bytes`` like ``fetch_bytes`` bounds a download.
    """
    scheme = urlparse(url).scheme
    if scheme == "data":
        return decode_data_uri(url, max_bytes=max_bytes)
    if scheme != "file":
        raise UrlValidationError(f"Unsupported local media scheme: {scheme!r}")

    # url2pathname handles the platform's file:// -> path rules; the policy
    # check below is what actually authorizes the read.
    parsed = urlparse(url)
    path = validate_local_path(url2pathname(parsed.path), policy)
    return await asyncio.to_thread(_read_regular_file_bytes, path, max_bytes)
