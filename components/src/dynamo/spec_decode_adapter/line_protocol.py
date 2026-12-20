# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The reference session protocol, version 2: what :class:`~.tcp_client.TcpSessionClient`
speaks, and what :mod:`.fake_service` and a draft decoder's session service answer.

One TCP connection carries one session. Each message is one compact JSON object on one line,
ending with ``\\n``. A service's lines are at most :data:`MAX_REPLY_BYTES` bytes, not counting
the ``\\n``.

1. **Open.** The client connects and sends one line::

       {"version":2,"token_ids":[...],"temperature":<float>,"top_p":<float>,"top_k":<int>,"seed":<int>,"max_output_tokens":<int>}

   It adds ``"producer_url":"<string>"`` when the frontend chose a draft prefill server (that
   server's address), and ``"cache_salt":"<string>"`` for a salted request. The fields come in
   this order, and no other field may come: the service refuses unknown fields.
2. **Admission.** The service answers with one line:

   - ``{"ready": N}``, N an integer from 1 to 2^31-1: the session is taken, and N is its id;
   - ``{"error": "draft session capacity is occupied"}``, or a close before any reply: the
     draft decoder is full;
   - any other ``{"error": "<text>"}``: the draft decoder will never take this request.

   Anything else is a fault, and the session is lost.
3. **Prefilled.** ``{"prefilled": N}``: the draft decoder has the prompt's draft state. Any
   other message before it, or a close, loses the session.
4. **Hold.** The service then sends nothing. Any message, or a close, loses the session.
5. **Close.** The client closes its sending side (a TCP half-close). The service answers
   ``{"released": N}`` once the session is fully released, then closes. ``{"prefilled": N}``
   may come first, if it had not come yet. Anything else loses the session.

**Sampling values** go as vLLM, the target decoder, uses them, so that both sides sample
alike. The frontend fills the values a request leaves open with those of the target's
generation config, so a value is missing here only when that config does not give it. The
request's temperature and ``top_p`` are taken as 32-bit floats. A missing temperature or
``top_p`` is 1.0, and a missing or negative ``top_k`` is 0. A temperature above 0 and below
0.01 becomes 0.01. Then a temperature below 1e-5 means greedy decoding, with ``top_p`` 1.0 and
``top_k`` 0. ``seed`` is ``sampling_options.seed`` and ``max_output_tokens`` is
``stop_conditions.max_tokens``: a request without either cannot have a session.

For token ids ``[5, 0, 200008]``, temperature 0.7, ``top_p`` 0.95, ``top_k`` 40, seed 7 and
``max_tokens`` 9, the open line is exactly::

    {"version":2,"token_ids":[5,0,200008],"temperature":0.699999988079071,"top_p":0.949999988079071,"top_k":40,"seed":7,"max_output_tokens":9}

**The descriptor** of a session is ``{"request_id": N}``. With the adapter's ``--draft-api
<host:port>``, it is ``{"request_id": N, "draft_api": "<host:port>"}``: where the target
decoder reaches the draft decoder for the draft tokens. It has no other key.
"""

from __future__ import annotations

import asyncio
import json
import math
import struct
from collections.abc import Mapping, Sequence
from typing import Any, Optional

from .protocol import SessionInvalid

VERSION = 2
#: The error a full draft decoder answers an open line with.
FULL_ERROR = "draft session capacity is occupied"
#: The longest line a service sends, not counting its newline.
MAX_REPLY_BYTES = 1024
#: The largest session id; the smallest is 1.
MAX_SESSION_ID = 2**31 - 1
#: A temperature above 0 and below this becomes this.
MIN_TEMPERATURE = 0.01
#: A temperature below this means greedy decoding.
GREEDY_TEMPERATURE = 1e-5

#: The open line's fields, in their order: required, then optional.
OPEN_FIELDS = (
    "version",
    "token_ids",
    "temperature",
    "top_p",
    "top_k",
    "seed",
    "max_output_tokens",
)
OPTIONAL_OPEN_FIELDS = ("producer_url", "cache_salt")

#: The keys of the service's messages.
READY = "ready"
PREFILLED = "prefilled"
RELEASED = "released"
ERROR = "error"


class ProtocolFault(Exception):
    """A line outside the protocol: too long, cut short by a close, or not a JSON object."""


def f32(value: float) -> float:
    """``value`` rounded to a 32-bit float, as the target decoder holds it; infinite when
    out of range."""
    try:
        return struct.unpack("f", struct.pack("f", value))[0]
    except OverflowError:
        # Before Python 3.12, packing refuses what it now rounds to infinity.
        return math.copysign(math.inf, value)


def sampling_values(options: Mapping[str, Any]) -> tuple[float, float, int]:
    """The temperature, ``top_p`` and ``top_k`` a request's ``sampling_options`` sample with,
    as vLLM uses them. Raises :class:`SessionInvalid` for values no 32-bit float or
    integer holds."""
    given_temperature = options.get("temperature")
    given_top_p = options.get("top_p")
    given_top_k = options.get("top_k")
    out_of_range = SessionInvalid(
        f"temperature {given_temperature!r}, top_p {given_top_p!r} or top_k "
        f"{given_top_k!r} is out of range"
    )
    try:
        temperature = (
            1.0 if given_temperature is None else f32(float(given_temperature))
        )
        top_p = 1.0 if given_top_p is None else f32(float(given_top_p))
        top_k = 0 if given_top_k is None or given_top_k < 0 else int(given_top_k)
    except (TypeError, ValueError):
        raise out_of_range from None
    if not math.isfinite(temperature) or not math.isfinite(top_p):
        raise out_of_range
    if 0 < temperature < MIN_TEMPERATURE:
        temperature = MIN_TEMPERATURE
    if temperature < GREEDY_TEMPERATURE:
        top_p, top_k = 1.0, 0
    return temperature, top_p, top_k


def is_int(value: Any) -> bool:
    """Whether ``value`` is an integer, and not a boolean."""
    return isinstance(value, int) and not isinstance(value, bool)


def open_message(
    prompt: Sequence[int],
    sampling: Mapping[str, Any],
    *,
    producer_url: Optional[str] = None,
    cache_salt: Optional[str] = None,
) -> dict[str, Any]:
    """The open line of a session on ``prompt``, for a request whose ``sampling`` holds its
    ``sampling_options`` and ``stop_conditions``. Raises :class:`SessionInvalid` for a request
    without an integer seed or ``max_tokens``."""
    options = sampling.get("sampling_options") or {}
    stop = sampling.get("stop_conditions") or {}
    seed = options.get("seed")
    max_tokens = stop.get("max_tokens")
    if not is_int(seed):
        raise SessionInvalid(
            f"a session needs the request's seed (sampling_options.seed), got {seed!r}"
        )
    if not is_int(max_tokens):
        raise SessionInvalid(
            "a session needs the request's max_tokens (stop_conditions.max_tokens), got "
            f"{max_tokens!r}"
        )
    temperature, top_p, top_k = sampling_values(options)
    message: dict[str, Any] = {
        "version": VERSION,
        "token_ids": list(prompt),
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "seed": seed,
        "max_output_tokens": max_tokens,
    }
    if producer_url is not None:
        message["producer_url"] = producer_url
    if cache_salt is not None:
        message["cache_salt"] = cache_salt
    return message


def encode(message: Mapping[str, Any]) -> bytes:
    """``message`` as one compact JSON line."""
    return json.dumps(message, separators=(",", ":")).encode() + b"\n"


async def read_line(reader: asyncio.StreamReader) -> Optional[bytes]:
    """The next line, without its newline; ``None`` when the stream ends between lines.
    Raises :class:`ProtocolFault` for a line longer than the reader's limit, or one the
    stream ends inside."""
    try:
        line = await reader.readuntil(b"\n")
    except asyncio.IncompleteReadError as error:
        if not error.partial:
            return None
        raise ProtocolFault(
            f"the connection closed inside a line: {error.partial[:200]!r}"
        ) from None
    except asyncio.LimitOverrunError as error:
        raise ProtocolFault(
            f"a line over the length limit ({error.consumed} bytes or more)"
        ) from None
    return line[:-1]


def decode(line: bytes) -> dict[str, Any]:
    """The JSON object on ``line``. Raises :class:`ProtocolFault` for anything else."""
    try:
        message = json.loads(line)
    except ValueError:
        raise ProtocolFault(f"a line that is not JSON: {line[:200]!r}") from None
    if not isinstance(message, dict):
        raise ProtocolFault(f"a line that is not a JSON object: {line[:200]!r}")
    return message


def id_of(message: Mapping[str, Any], key: str) -> Optional[int]:
    """N, when ``message`` is exactly ``{key: N}`` with N a session id; else ``None``."""
    if message.keys() != {key}:
        return None
    value = message[key]
    if not is_int(value) or not 1 <= value <= MAX_SESSION_ID:
        return None
    return value


def error_of(message: Mapping[str, Any]) -> Optional[str]:
    """The text, when ``message`` is exactly ``{"error": "<text>"}``; else ``None``."""
    if message.keys() != {ERROR} or not isinstance(message[ERROR], str):
        return None
    return message[ERROR]
