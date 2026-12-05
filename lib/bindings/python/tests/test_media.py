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
import threading
import time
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
        "A" * 4096 + "!AAA",
    ],
)
def test_b64decode_rejects_malformed_input(malformed: str) -> None:
    with pytest.raises(ValueError):
        b64decode(malformed)


def test_b64decode_starts_at_a_character_index() -> None:
    url = "data:image/png;base64,QUJD"
    assert b64decode(url, url.index(",") + 1) == b"ABC"
    assert b64decode(url, len(url)) == b""
    with pytest.raises(ValueError, match="start"):
        b64decode(url, len(url) + 1)
    # "é" is one character and two bytes: the index counts characters.
    non_ascii = "data:image/é;base64,QUJD"
    assert b64decode(non_ascii, non_ascii.index(",") + 1) == b"ABC"


@pytest.mark.parametrize("text", ["", "abc", "héllo ✓", "x" * (3 * 1024 * 1024)])
def test_sha256_hex_matches_hashlib(text: str) -> None:
    assert sha256_hex(text) == hashlib.sha256(text.encode()).hexdigest()


@pytest.mark.parametrize("helper", [b64decode, sha256_hex])
def test_lone_surrogate_fails_as_str_encode_does(
    helper: Callable[[str], object]
) -> None:
    with pytest.raises(UnicodeEncodeError):
        helper("\ud800")


def _main_thread_ran_during(call: Callable[[], object]) -> bool:
    """Run ``call`` on a worker thread and report whether this thread got the
    GIL back with at least a quarter of the call still to run.

    The worker holds the GIL from ``entered.set()`` into the call, so this
    thread resumes that early only if the call released it.
    """
    entered = threading.Event()
    span: list[float] = []

    def work() -> None:
        span.append(time.perf_counter())
        entered.set()
        call()
        span.append(time.perf_counter())

    worker = threading.Thread(target=work)
    worker.start()
    entered.wait()
    resumed = time.perf_counter()
    worker.join()
    start, end = span
    return end - resumed > (end - start) / 4


@pytest.mark.timeout(30)
@pytest.mark.parametrize("helper", [b64decode, sha256_hex])
def test_large_input_releases_the_gil(helper: Callable[[str], object]) -> None:
    text = "QUJD" * (12 * 1024 * 1024)
    # A busy machine can delay this thread, so one early run in three is enough.
    # A helper that holds the GIL keeps this thread out until the call is over.
    assert any(_main_thread_ran_during(lambda: helper(text)) for _ in range(3))
