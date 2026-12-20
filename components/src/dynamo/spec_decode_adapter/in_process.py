# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An in-process fake session service, for unit tests: the fake service's behavior and its
faults (see :mod:`.fake_service` and :mod:`.faults`) without a connection.

Like a version-2 service, it refuses a request without a seed or ``max_tokens`` as invalid,
and its sessions' descriptors are ``{"request_id": N}``. Faults are planned by seed, in
``fault_dir``.
"""

from __future__ import annotations

import asyncio
import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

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
)
from .line_protocol import FULL_ERROR, open_message
from .protocol import (
    Session,
    SessionClient,
    SessionInvalid,
    SessionLost,
    SessionRefused,
)


@dataclass
class Opened:
    """What one ``open`` call asked for."""

    prompt: list[int]
    sampling: dict[str, Any]
    draft_prefill: Any
    request_id: str
    annotations: list[str]
    cache_salt: Optional[str]


class InProcessSession(Session):
    """A session of :class:`InProcessSessionClient`. ``outcome`` is ``None`` while it is
    open, then ``"released"``, ``"lost"``, ``"unreleased"`` (closed, never released, then
    dropped) or ``"dropped"`` (dropped without being closed)."""

    def __init__(
        self, client: InProcessSessionClient, session_id: int, faults: RequestFaults
    ) -> None:
        self._client = client
        self._faults = faults
        self.session_id = session_id
        self.outcome: Optional[str] = None
        self.ready = False
        self.closing = False
        self._prefilled = asyncio.Event()
        self._lost: asyncio.Future[
            SessionLost
        ] = asyncio.get_running_loop().create_future()
        self._timer: Optional[asyncio.TimerHandle] = None

    @property
    def descriptor(self) -> Any:
        return {"request_id": self.session_id}

    @property
    def is_prefilled(self) -> bool:
        return self._prefilled.is_set()

    def _after(self, seconds: float, callback: Callable[..., None], *args: Any) -> None:
        self._timer = asyncio.get_running_loop().call_later(seconds, callback, *args)

    def _became_ready(self) -> None:
        self.ready = True
        if CLOSE_AFTER_READY in self._faults:
            self._after(
                self._faults.seconds(CLOSE_AFTER_READY),
                self.lose,
                "it closed the session after 'ready'",
            )
            return
        delay = (
            self._faults.seconds(SLOW_PREFILLED)
            if SLOW_PREFILLED in self._faults
            else self._client.prefill_delay
        )
        self._after(delay, self._set_prefilled)

    def _set_prefilled(self) -> None:
        if self.outcome is not None or self._prefilled.is_set():
            return
        self._prefilled.set()
        if CLOSE_AFTER_PREFILLED in self._faults:
            self._after(
                self._faults.seconds(CLOSE_AFTER_PREFILLED),
                self.lose,
                "it closed the session after 'prefilled'",
            )

    def _end(self, outcome: str) -> None:
        if self.outcome is None:
            self.outcome = outcome
            if self._timer is not None:
                self._timer.cancel()

    def lose(self, reason: str = "lost") -> None:
        """Fail the session, as a service that loses it does."""
        if self.outcome is not None:
            return
        self._end("lost")
        self._lost.set_result(SessionLost(f"the session service lost it: {reason}"))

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
        self.closing = True
        # Closed first, the service drops its pending close fault, and sends "prefilled"
        # now if it had not.
        if self._timer is not None:
            self._timer.cancel()
        self._prefilled.set()
        if NEVER_RELEASE in self._faults:
            await asyncio.shield(self._lost)
        delay = self._client.release_delay
        if SLOW_RELEASE in self._faults:
            delay += self._faults.seconds(SLOW_RELEASE)
        release = asyncio.ensure_future(asyncio.sleep(delay))
        try:
            waiting: set[asyncio.Future[Any]] = {release, self._lost}
            await asyncio.wait(waiting, return_when=asyncio.FIRST_COMPLETED)
        finally:
            release.cancel()
        if self._lost.done():
            raise self._lost.result()
        self._end("released")

    def abort(self) -> None:
        if self.outcome is not None:
            return
        self._end("unreleased" if self.closing else "dropped")
        self._lost.set_result(SessionLost("the adapter dropped it"))


class InProcessSessionClient(SessionClient):
    """Sessions in this process: at most ``capacity`` open. Each is ready ``ready_delay``
    seconds after its open, prefilled ``prefill_delay`` seconds after "ready", and released
    ``release_delay`` seconds after it is closed. ``separates_cache_salts`` and
    ``release_timeout`` are what the client reports.
    """

    def __init__(
        self,
        capacity: int = 4,
        *,
        ready_delay: float = 0.0,
        prefill_delay: float = 0.0,
        release_delay: float = 0.0,
        fault_dir: Optional[Path] = None,
        separates_cache_salts: bool = False,
        release_timeout: Optional[float] = None,
    ) -> None:
        self.capacity = capacity
        self.ready_delay = ready_delay
        self.prefill_delay = prefill_delay
        self.release_delay = release_delay
        self.fault_dir = fault_dir
        self._separates_cache_salts = separates_cache_salts
        self._release_timeout = release_timeout
        #: Every ``open`` call, in order.
        self.opened: list[Opened] = []
        #: Every session taken, ready or not, in order.
        self.sessions: list[InProcessSession] = []
        self.closed = False
        self._ids = itertools.count(1)

    @property
    def separates_cache_salts(self) -> bool:
        return self._separates_cache_salts

    @property
    def release_timeout(self) -> Optional[float]:
        return self._release_timeout

    @property
    def open_sessions(self) -> int:
        return sum(1 for session in self.sessions if session.outcome is None)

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
        self.opened.append(
            Opened(
                list(prompt),
                sampling,
                draft_prefill,
                request_id,
                list(annotations),
                cache_salt,
            )
        )
        if cache_salt is not None and not self.separates_cache_salts:
            raise SessionInvalid(
                "this session service does not keep the caches of different salts apart"
            )
        # A version-2 service's checks: a seed and max_tokens.
        open_message(prompt, sampling, cache_salt=cache_salt)
        seed = (sampling.get("sampling_options") or {}).get("seed")
        try:
            faults = RequestFaults.of(self.fault_dir, seed)
        except UnknownFault as error:
            raise SessionInvalid(f"invalid open line: {error}") from None

        refusal: Optional[Exception] = None
        session: Optional[InProcessSession] = None
        if CLOSE_BEFORE_REPLY in faults:
            refusal = SessionRefused(
                "the session service closed the connection before replying"
            )
        elif INVALID in faults:
            refusal = SessionInvalid(
                f"the draft decoder refused the request: {INVALID_ERROR}"
            )
        elif FULL in faults or FULL_MS in faults or self.open_sessions >= self.capacity:
            refusal = SessionRefused(f"the draft decoder is full: {FULL_ERROR}")
        else:
            session = InProcessSession(self, next(self._ids), faults)
            self.sessions.append(session)
        try:
            delay = self.ready_delay if session is not None else 0.0
            if SLOW_READY in faults:
                delay += faults.seconds(SLOW_READY)
            if delay:
                await asyncio.sleep(delay)
        except BaseException:
            if session is not None:
                session.abort()
            raise
        if session is None:
            assert refusal is not None
            raise refusal
        session._became_ready()
        return session

    async def aclose(self) -> None:
        self.closed = True
        for session in self.sessions:
            session.abort()
