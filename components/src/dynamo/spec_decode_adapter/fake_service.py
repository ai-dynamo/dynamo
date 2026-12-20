# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A fake session service for tests. It speaks the reference session protocol, version 2
(:mod:`.line_protocol`), as a draft decoder's session service does, with ``capacity``
sessions at once.

Usage::

    python -m dynamo.spec_decode_adapter.fake_service --port 7100 [--host 127.0.0.1] \\
        [--capacity 4] [--prefill-delay-ms 10] [--fault-dir <dir>]

The service:

- checks each open line strictly, as a draft decoder does: a line that is not a JSON object,
  a missing or unknown field, a field of the wrong type, or a version other than 2 is
  answered with an error other than "full";
- answers "full" while ``capacity`` sessions are open;
- gives each session a random id from 1 to 2^31-1, unique among its open sessions;
- sends "prefilled" ``--prefill-delay-ms`` after "ready", or at once when the client closes
  its side first;
- sends "released" once the client closes its side, then closes the connection;
- loses a session whose client sends anything after the open line.

``--fault-dir`` turns on the fault channel of :mod:`.faults`: plan files keyed by the seed
of the request, naming the faults to inject and the request's test id.

It logs these lines (logger ``dynamo.spec_decode_adapter.fake_service``) for tests to read,
each with the test id of the seed's plan, or ``-`` without one:

- ``spec-decode session open test_id=<id> <field>=<value> ...``: each open line's fields,
  each value as compact JSON;
- ``spec-decode session refused test_id=<id> reason=<reason>``: ``full``; ``invalid``, the
  reason following on a warning line; or ``closed``, for the ``close_before_reply`` fault;
- ``spec-decode session ready test_id=<id> session=<N> open=<open sessions>``;
- ``spec-decode session prefilled test_id=<id> session=<N>``;
- ``spec-decode session ended test_id=<id> session=<N> outcome=<outcome> open=<open
  sessions>``, the outcome being ``released``; ``lost``, when a fault closed the
  connection or the client broke the protocol; ``unreleased``, when the client closed its
  side and the ``never_release`` fault kept the session; or ``dropped``, when the client
  reset the connection, or went away before "ready".
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import random
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Optional

from .faults import (
    CLOSE_AFTER_PREFILLED,
    CLOSE_AFTER_READY,
    CLOSE_BEFORE_REPLY,
    FULL,
    FULL_MS,
    INVALID,
    INVALID_ERROR,
    NEVER_RELEASE,
    SLOW_PREFILLED,
    SLOW_READY,
    SLOW_RELEASE,
    RequestFaults,
    UnknownFault,
    read_plan,
)
from .line_protocol import (
    ERROR,
    FULL_ERROR,
    MAX_SESSION_ID,
    OPEN_FIELDS,
    OPTIONAL_OPEN_FIELDS,
    PREFILLED,
    READY,
    RELEASED,
    VERSION,
    ProtocolFault,
    decode,
    encode,
    is_int,
    read_line,
)

logger = logging.getLogger(__name__)

#: The longest open line the service reads, not counting its newline: prompts are long.
MAX_OPEN_LINE = 64 * 1024 * 1024

#: Session outcomes.
RELEASED_OUTCOME = "released"
LOST = "lost"
UNRELEASED = "unreleased"
DROPPED = "dropped"

#: What the client does after its open line: closes its side, sends data, or resets the
#: connection.
_CLOSED = "closed"
_DATA = "data"
_BROKEN = "broken"


def check_open(message: Mapping[str, Any]) -> Optional[str]:
    """Why ``message`` is not a version-2 open line; ``None`` when it is one."""
    for name in message:
        if name not in OPEN_FIELDS and name not in OPTIONAL_OPEN_FIELDS:
            return f"unknown field {name!r}"
    for name in OPEN_FIELDS:
        if name not in message:
            return f"missing field {name!r}"
    if not is_int(message["version"]) or message["version"] != VERSION:
        return f"unsupported version {message['version']!r}"
    token_ids = message["token_ids"]
    if not isinstance(token_ids, list) or not all(
        is_int(token) and token >= 0 for token in token_ids
    ):
        return "token_ids must be a list of token ids"
    for name in ("temperature", "top_p"):
        value = message[name]
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return f"{name} must be a number, got {value!r}"
    for name in ("top_k", "seed", "max_output_tokens"):
        if not is_int(message[name]):
            return f"{name} must be an integer, got {message[name]!r}"
    for name in OPTIONAL_OPEN_FIELDS:
        if name in message and not isinstance(message[name], str):
            return f"{name} must be a string, got {message[name]!r}"
    return None


def _compact(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"))


def _log(event: str, **fields: Any) -> None:
    details = " ".join(f"{key}={value}" for key, value in fields.items())
    logger.info("spec-decode session %s %s", event, details)


async def _send(writer: asyncio.StreamWriter, message: dict[str, Any]) -> None:
    writer.write(encode(message))
    await writer.drain()


async def _client_event(reader: asyncio.StreamReader) -> str:
    """What the client does next: :data:`_CLOSED`, :data:`_DATA` or :data:`_BROKEN`."""
    try:
        data = await reader.read(4096)
    except OSError:
        return _BROKEN
    return _DATA if data else _CLOSED


async def _within(task: asyncio.Future, seconds: float) -> bool:
    """Wait at most ``seconds`` for ``task``, and return whether it is done."""
    if not task.done():
        await asyncio.wait({task}, timeout=seconds)
    return task.done()


class FakeSessionService:
    """The service, in this process's event loop."""

    def __init__(
        self,
        capacity: int,
        *,
        fault_dir: Optional[Path] = None,
        prefill_delay: float = 0.01,
    ) -> None:
        self.capacity = capacity
        self.fault_dir = fault_dir
        self.prefill_delay = prefill_delay
        #: Connections accepted.
        self.connections = 0
        #: Every open line received, without its newline, in order.
        self.open_lines: list[bytes] = []
        #: Where the service listens, once started.
        self.address: Optional[tuple[str, int]] = None
        self._server: Optional[asyncio.Server] = None
        self._connections: set[asyncio.Task] = set()
        self._ids: set[int] = set()
        self._random = random.Random()

    @property
    def open_sessions(self) -> int:
        """Sessions taken and not yet ended."""
        return len(self._ids)

    async def start(self, host: str = "127.0.0.1", port: int = 0) -> tuple[str, int]:
        """Listen on ``host:port``; port 0 picks a free one. Returns the address."""
        self._server = await asyncio.start_server(
            self._serve, host, port, limit=MAX_OPEN_LINE
        )
        bound = self._server.sockets[0].getsockname()
        self.address = (bound[0], bound[1])
        return self.address

    async def stop(self) -> None:
        """Stop listening, and drop every connection."""
        if self._server is None:
            return
        self._server.close()
        for task in list(self._connections):
            task.cancel()
        await asyncio.gather(*self._connections, return_exceptions=True)
        await self._server.wait_closed()
        self._server = None

    async def _serve(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        self.connections += 1
        task = asyncio.current_task()
        if task is not None:
            self._connections.add(task)
        try:
            await self._open(reader, writer)
        except OSError as error:
            logger.debug("session connection failed: %s", error)
        except asyncio.CancelledError:
            # The service is stopping.
            pass
        finally:
            if task is not None:
                self._connections.discard(task)
            writer.close()

    async def _open(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        """Read and check the open line, then run the session."""
        message: dict[str, Any] = {}
        faults = RequestFaults()
        try:
            line = await read_line(reader)
            if line is None:
                return
            self.open_lines.append(line)
            message = decode(line)
            problem = check_open(message)
            if problem is None:
                faults = RequestFaults.of(self.fault_dir, message["seed"])
        except (ProtocolFault, UnknownFault) as error:
            problem = str(error)
        if problem is not None:
            await self._refuse_invalid(writer, message.get("seed"), problem)
            return
        test_id = faults.test_id or "-"
        _log(
            "open",
            test_id=test_id,
            **{name: _compact(value) for name, value in message.items()},
        )
        await self._session(reader, writer, faults, test_id)

    async def _refuse_invalid(
        self, writer: asyncio.StreamWriter, seed: Any, problem: str
    ) -> None:
        try:
            test_id, _ = read_plan(self.fault_dir, seed)
        except UnknownFault:
            test_id = None
        _log("refused", test_id=test_id or "-", reason="invalid")
        logger.warning("Refused an open line: %s", problem)
        await _send(writer, {ERROR: f"invalid open line: {problem}"})

    async def _session(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        faults: RequestFaults,
        test_id: str,
    ) -> None:
        client = asyncio.ensure_future(_client_event(reader))
        session_id: Optional[int] = None
        outcome = DROPPED
        try:
            answer: Optional[dict[str, Any]]
            if CLOSE_BEFORE_REPLY in faults:
                answer = None
            elif INVALID in faults:
                answer = {ERROR: INVALID_ERROR}
            elif (
                FULL in faults
                or FULL_MS in faults
                or self.open_sessions >= self.capacity
            ):
                answer = {ERROR: FULL_ERROR}
            else:
                session_id = self._take()
                answer = {READY: session_id}
            if SLOW_READY in faults and await _within(
                client, faults.seconds(SLOW_READY)
            ):
                # The client went away before the answer.
                return
            if answer is None:
                _log("refused", test_id=test_id, reason="closed")
                writer.close()
                return
            if session_id is None:
                reason = "full" if answer[ERROR] == FULL_ERROR else "invalid"
                _log("refused", test_id=test_id, reason=reason)
                await _send(writer, answer)
                return

            await _send(writer, answer)
            _log("ready", test_id=test_id, session=session_id, open=self.open_sessions)
            prefilled = False
            if CLOSE_AFTER_READY in faults:
                if not await _within(client, faults.seconds(CLOSE_AFTER_READY)):
                    outcome = LOST
                    writer.close()
                    return
            else:
                delay = (
                    faults.seconds(SLOW_PREFILLED)
                    if SLOW_PREFILLED in faults
                    else self.prefill_delay
                )
                if not await _within(client, delay):
                    await _send(writer, {PREFILLED: session_id})
                    _log("prefilled", test_id=test_id, session=session_id)
                    prefilled = True
            if prefilled and CLOSE_AFTER_PREFILLED in faults:
                if not await _within(client, faults.seconds(CLOSE_AFTER_PREFILLED)):
                    outcome = LOST
                    writer.close()
                    return

            # Hold the session until the client acts.
            event = await client
            if event == _BROKEN:
                return
            if event == _DATA:
                logger.warning(
                    "Session %d: the client sent data after its open line", session_id
                )
                outcome = LOST
                writer.close()
                return

            # The client closed its side.
            if not prefilled:
                await _send(writer, {PREFILLED: session_id})
                _log("prefilled", test_id=test_id, session=session_id)
            if NEVER_RELEASE in faults:
                self._end(session_id, test_id, UNRELEASED)
                session_id = None
                # Hold the connection, silent, until the service stops.
                await asyncio.Event().wait()
            if SLOW_RELEASE in faults:
                await asyncio.sleep(faults.seconds(SLOW_RELEASE))
            await _send(writer, {RELEASED: session_id})
            outcome = RELEASED_OUTCOME
        finally:
            client.cancel()
            if session_id is not None:
                self._end(session_id, test_id, outcome)

    def _take(self) -> int:
        """A new session's id."""
        while True:
            session_id = self._random.randint(1, MAX_SESSION_ID)
            if session_id not in self._ids:
                self._ids.add(session_id)
                return session_id

    def _end(self, session_id: int, test_id: str, outcome: str) -> None:
        self._ids.discard(session_id)
        _log(
            "ended",
            test_id=test_id,
            session=session_id,
            outcome=outcome,
            open=self.open_sessions,
        )


async def _run(args: argparse.Namespace) -> None:
    service = FakeSessionService(
        args.capacity,
        fault_dir=args.fault_dir,
        prefill_delay=args.prefill_delay_ms / 1000,
    )
    host, port = await service.start(args.host, args.port)
    logger.info(
        "spec-decode session service listening host=%s port=%d capacity=%d",
        host,
        port,
        args.capacity,
    )
    try:
        await asyncio.Event().wait()
    finally:
        await service.stop()


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="A fake session service for tests: the reference session protocol, "
        "version 2."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument(
        "--capacity", type=int, default=4, help="Sessions open at once (default: 4)."
    )
    parser.add_argument(
        "--fault-dir",
        type=Path,
        default=None,
        help="The fault channel's directory: plan files keyed by a request's seed, and "
        "the markers of the faults that fired (default: no faults).",
    )
    parser.add_argument(
        "--prefill-delay-ms",
        type=int,
        default=10,
        help="Milliseconds from 'ready' to 'prefilled' (default: 10).",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        asyncio.run(_run(args))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
