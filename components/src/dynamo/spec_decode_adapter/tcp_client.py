# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The client for the reference session protocol, version 2 (:mod:`.line_protocol`): one
connection per session.

:meth:`TcpSessionClient.open` returns at the service's "ready"; the adapter then waits for
:meth:`TcpSession.prefilled`. A session's descriptor is ``{"request_id": N}``, N the id of the
service's "ready", plus ``"draft_api"`` when the client has a draft API address.

Closing a session closes the connection's sending side and waits for "released". Dropping one
(:meth:`TcpSession.abort`, or a cancelled :meth:`TcpSessionClient.open`) resets the
connection, so that the service can tell a dropped session from a closed one.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import socket
import struct
from collections.abc import Sequence
from typing import Any, Optional

from .line_protocol import (
    FULL_ERROR,
    MAX_REPLY_BYTES,
    PREFILLED,
    READY,
    RELEASED,
    ProtocolFault,
    decode,
    encode,
    error_of,
    id_of,
    open_message,
    read_line,
)
from .protocol import (
    Session,
    SessionClient,
    SessionInvalid,
    SessionLost,
    SessionRefused,
)

logger = logging.getLogger(__name__)

#: Seconds to connect to the service.
CONNECT_TIMEOUT = 5.0
#: The descriptor's keys.
REQUEST_ID_KEY = "request_id"
DRAFT_API_KEY = "draft_api"


def _drop(writer: asyncio.StreamWriter) -> None:
    """Drop the connection at once, with a reset rather than a close. A connection that is
    already closing, after a reset or an earlier drop, is left alone: its socket may be gone,
    and uvloop, which workers run on, then raises ``ValueError`` rather than ``OSError``.
    """
    transport = writer.transport
    if transport.is_closing():
        return
    sock = writer.get_extra_info("socket")
    if sock is not None:
        with contextlib.suppress(OSError, ValueError):
            sock.setsockopt(
                socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
            )
    transport.abort()


class TcpSession(Session):
    """A ready session, and the connection that holds it."""

    def __init__(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        session_id: int,
        descriptor: dict[str, Any],
    ) -> None:
        self.session_id = session_id
        self._writer = writer
        self._descriptor = descriptor
        self._prefilled = asyncio.Event()
        self._released = asyncio.Event()
        self._closing = False
        self._lost: asyncio.Future[
            SessionLost
        ] = asyncio.get_running_loop().create_future()
        self._reading = asyncio.ensure_future(self._read(reader))

    @property
    def descriptor(self) -> Any:
        return self._descriptor

    async def _read(self, reader: asyncio.StreamReader) -> None:
        """Read the service's messages after "ready", until "released" or a fault."""
        try:
            while not self._released.is_set():
                line = await read_line(reader)
                if line is None:
                    self._fail(
                        f"the session service closed the connection {self._stage()}"
                    )
                    return
                message = decode(line)
                if (
                    not self._prefilled.is_set()
                    and id_of(message, PREFILLED) == self.session_id
                ):
                    self._prefilled.set()
                elif self._closing and id_of(message, RELEASED) == self.session_id:
                    self._released.set()
                else:
                    self._fail(f"unexpected message {self._stage()}: {line[:200]!r}")
                    return
        except ProtocolFault as error:
            self._fail(f"{error}, {self._stage()}")
        except OSError as error:
            self._fail(f"the session connection broke {self._stage()}: {error!r}")

    def _stage(self) -> str:
        if self._closing:
            return "before 'released'"
        if self._prefilled.is_set():
            return "while the session was held"
        return "before 'prefilled'"

    def _fail(self, reason: str) -> None:
        """Lose the session, and drop its connection."""
        if not self._lost.done():
            self._lost.set_result(SessionLost(reason))
        _drop(self._writer)

    async def prefilled(self) -> None:
        if self._prefilled.is_set():
            return
        prefilled = asyncio.ensure_future(self._prefilled.wait())
        try:
            waiting: set[asyncio.Future[Any]] = {prefilled, self._lost}
            await asyncio.wait(waiting, return_when=asyncio.FIRST_COMPLETED)
        finally:
            prefilled.cancel()
        if not self._prefilled.is_set():
            raise self._lost.result()

    async def lost(self) -> SessionLost:
        return await asyncio.shield(self._lost)

    async def close(self) -> None:
        if self._lost.done():
            raise self._lost.result()
        self._closing = True
        try:
            self._writer.write_eof()
        except OSError as error:
            self._fail(f"the session connection broke {self._stage()}: {error!r}")
            raise self._lost.result() from None
        released = asyncio.ensure_future(self._released.wait())
        try:
            waiting: set[asyncio.Future[Any]] = {released, self._lost}
            await asyncio.wait(waiting, return_when=asyncio.FIRST_COMPLETED)
        finally:
            released.cancel()
        if not self._released.is_set():
            raise self._lost.result()
        self._writer.close()

    def abort(self) -> None:
        self._reading.cancel()
        if not self._released.is_set():
            self._fail("the adapter dropped it")


class TcpSessionClient(SessionClient):
    """Opens sessions on the service at ``host:port``.

    ``draft_api`` is the ``host:port`` where the target decoders reach the draft decoder for
    draft tokens; each descriptor then carries it. With ``send_cache_salts``, the draft
    decoder and its draft prefill servers keep the caches of different salts apart, and each
    salted request's open line carries its salt.
    """

    def __init__(
        self,
        host: str,
        port: int,
        *,
        connect_timeout: float = CONNECT_TIMEOUT,
        draft_api: Optional[str] = None,
        send_cache_salts: bool = False,
    ) -> None:
        self.host = host
        self.port = port
        self.connect_timeout = connect_timeout
        self.draft_api = draft_api
        self.send_cache_salts = send_cache_salts

    @property
    def service(self) -> str:
        return f"{self.host}:{self.port}"

    @property
    def separates_cache_salts(self) -> bool:
        return self.send_cache_salts

    def _descriptor(self, request_id: int) -> dict[str, Any]:
        descriptor: dict[str, Any] = {REQUEST_ID_KEY: request_id}
        if self.draft_api is not None:
            descriptor[DRAFT_API_KEY] = self.draft_api
        return descriptor

    async def open(
        self,
        prompt: Sequence[int],
        sampling: dict[str, Any],
        draft_prefill: Any,
        *,
        request_id: str,
        annotations: Sequence[str] = (),
        cache_salt: Optional[str] = None,
    ) -> Session:
        if draft_prefill is not None and not isinstance(draft_prefill, str):
            raise SessionInvalid(
                "this session service takes a draft prefill server's address as a "
                f"string; the chosen server published {draft_prefill!r}"
            )
        if cache_salt is not None and not self.send_cache_salts:
            raise SessionInvalid(
                "this session service does not keep the caches of different salts apart"
            )
        line = encode(
            open_message(
                prompt, sampling, producer_url=draft_prefill, cache_salt=cache_salt
            )
        )
        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection(self.host, self.port, limit=MAX_REPLY_BYTES),
                self.connect_timeout,
            )
        except (OSError, asyncio.TimeoutError) as error:
            raise SessionLost(
                f"cannot reach the session service at {self.service}: {error!r}"
            ) from None
        reply: Optional[bytes] = None
        try:
            writer.write(line)
            await writer.drain()
            reply = await read_line(reader)
            message = None if reply is None else decode(reply)
        except ConnectionError:
            # Reset or closed before any reply, as a service that is full may do.
            message = None
        except (OSError, ProtocolFault) as error:
            _drop(writer)
            raise SessionLost(
                f"the session connection broke before 'ready': {error!r}"
            ) from None
        except BaseException:
            # Cancelled: drop the session, ready or not.
            _drop(writer)
            raise
        if message is None:
            _drop(writer)
            raise SessionRefused(
                f"the session service at {self.service} closed the connection before "
                "replying"
            )
        ready = id_of(message, READY)
        if ready is not None:
            logger.debug(
                "Session %d on %s ready for request %s", ready, self.service, request_id
            )
            return TcpSession(reader, writer, ready, self._descriptor(ready))
        _drop(writer)
        refusal = error_of(message)
        if refusal == FULL_ERROR:
            raise SessionRefused(f"the draft decoder is full: {refusal}")
        if refusal is not None:
            raise SessionInvalid(f"the draft decoder refused the request: {refusal}")
        raise SessionLost(f"unexpected reply to the open line: {reply!r}")
