# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``b64decode`` and ``sha256_hex`` stand in for the stdlib on inline media.

They must return what the stdlib returns, and must not hold the GIL while they
work on a large input: holding it is what stalls a worker's event loop during
a burst of inline images.
"""

import base64
import hashlib
import random
import sys
import threading
from typing import Callable

import pytest

from dynamo._core import b64decode, sha256_hex

pytestmark = [
    pytest.mark.gpu_0,
    pytest.mark.parallel,
    pytest.mark.pre_merge,
    pytest.mark.unit,
]


@pytest.fixture(scope="module", autouse=True)
def nats_and_etcd():
    """Override the binding suite's service fixture for these pure helpers."""
    yield


# Every padding length on both sides of the size from which the decode
# releases the GIL (2048 encoded characters), then a multi-megabyte payload.
SIZES = [0, 1, 2, 3, 1531, 1532, 1533, 1534, 1535, 1536, 3 * 1024 * 1024 + 1]


@pytest.mark.parametrize("size", SIZES)
def test_b64decode_round_trips(size: int) -> None:
    raw = random.Random(size).randbytes(size)
    assert b64decode(base64.b64encode(raw).decode("ascii")) == raw


@pytest.mark.parametrize("encoded", ["QR==", "QUJ="])
def test_b64decode_ignores_trailing_bits_like_the_stdlib(encoded: str) -> None:
    assert b64decode(encoded) == base64.b64decode(encoded, validate=True)


@pytest.mark.parametrize("encoded", ["QUJD=", "QUJD==", "QUJD===", "QUJD===="])
def test_b64decode_ignores_padding_after_a_complete_quartet(encoded: str) -> None:
    """CPython accepted this in strict mode until 3.12.4. Requests that carry
    it today must keep working on every supported Python."""
    assert b64decode(encoded) == b"ABC"


@pytest.mark.parametrize(
    "malformed",
    [
        "QQ",
        "QQ=",
        "QQ===",
        "====",
        "=QQ=",
        "QQ==QUJD",
        "QUJD\n",
        "QU JD",
        "QUJD-_==",
        "QUJDéQQ",
    ],
)
def test_b64decode_rejects_malformed_input(malformed: str) -> None:
    with pytest.raises(ValueError):
        b64decode(malformed)


def test_b64decode_rejects_a_bad_character_in_a_long_input() -> None:
    """A long input is decoded with the GIL released. Its error must still
    reach the caller."""
    with pytest.raises(ValueError):
        b64decode("A" * 4096 + "!AAA")


def test_b64decode_starts_at_a_character_index() -> None:
    url = "data:image/png;base64,QUJD"
    assert b64decode(url, url.index(",") + 1) == b"ABC"
    assert b64decode(url, len(url)) == b""
    with pytest.raises(ValueError, match="start"):
        b64decode(url, len(url) + 1)
    # "é" is one character and two bytes: the index counts characters.
    non_ascii = "data:image/é;base64,QUJD"
    assert b64decode(non_ascii, non_ascii.index(",") + 1) == b"ABC"


@pytest.mark.parametrize(
    ("unit", "repeats"),
    [("", 1), ("abc", 1), ("héllo ✓", 1), ("x", 3 * 1024 * 1024)],
)
def test_sha256_hex_matches_hashlib(unit: str, repeats: int) -> None:
    text = unit * repeats
    assert sha256_hex(text) == hashlib.sha256(text.encode()).hexdigest()


@pytest.mark.parametrize("helper", [b64decode, sha256_hex])
def test_lone_surrogate_fails_as_str_encode_does(
    helper: Callable[[str], object]
) -> None:
    with pytest.raises(UnicodeEncodeError):
        helper("\ud800")


def _released_the_gil(call: Callable[[], object], calls: int = 50) -> bool:
    """Report whether ``call`` lets another thread run while it works.

    A worker thread makes the call again and again, and stops once this thread
    has run. This thread needs the GIL for that. The switch interval is raised,
    so the worker is never asked to hand the GIL over: this thread gets it only
    if the call itself releases it. No timing is involved. A call that holds
    the GIL keeps this thread out until the worker has made every call.
    """
    entered = threading.Event()
    resumed = threading.Event()
    released: list[bool] = []

    def work() -> None:
        entered.set()
        for _ in range(calls):
            call()
            if resumed.is_set():
                released.append(True)
                return

    worker = threading.Thread(target=work)
    interval = sys.getswitchinterval()
    sys.setswitchinterval(60)
    try:
        worker.start()
        entered.wait()
        resumed.set()
        worker.join()
    finally:
        sys.setswitchinterval(interval)
    return bool(released)


@pytest.mark.timeout(30)
@pytest.mark.parametrize("helper", [b64decode, sha256_hex])
def test_large_input_releases_the_gil(helper: Callable[[str], object]) -> None:
    text = "QUJD" * (12 * 1024 * 1024)
    assert _released_the_gil(lambda: helper(text))


@pytest.mark.timeout(30)
def test_the_probe_rejects_a_call_that_holds_the_gil() -> None:
    assert not _released_the_gil(lambda: sum(range(100_000)))
