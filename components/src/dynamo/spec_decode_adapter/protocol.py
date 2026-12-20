# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the adapter shares with the frontend, and its view of a draft decoder's session
service.

The frontend sends the adapter one session request per request attempt. The adapter opens a
session through a :class:`SessionClient`. Once the service reports the session ready and the
draft decoder has the prompt's draft state ("prefilled"), the adapter reports the session ready
to the frontend, with an opaque descriptor: what the target decoder attaches to the session
with. It holds the session until the frontend stops the request, then closes it and waits until
the service releases it.

A client turns a session down in one of three ways: :class:`SessionRefused` when the draft
decoder is full, :class:`SessionInvalid` when it will never take the request, and
:class:`SessionLost` for any other failure. :class:`~.tcp_client.TcpSessionClient` speaks the
reference session protocol (:mod:`.line_protocol`). A draft decoder with another protocol needs
its own :class:`SessionClient`; nothing else in the adapter changes.

The block names mirror ``dynamo_model_card::spec_decode``. The adapter's card block adds two
optional keys for the frontend: :data:`CACHE_SALT_KEY` and :data:`RELEASE_TIMEOUT_KEY`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from typing import Any, Optional

BLOCK_KEY = "disagg_spec_decode"
VERSION_KEY = "version"
BLOCK_VERSION = 1
SESSION_KEY = "session"
DRAFT_PREFILL_KEY = "draft_prefill"
DESCRIPTOR_KEY = "descriptor"
DRAFT_DECODER_KEY = "draft_decoder"
MODEL_ROLE_DRAFT = "draft"
#: The ``runtime_data`` key under which a draft prefill server's card publishes its address.
DRAFT_PREFILL_SERVER_KEY = "spec_decode_draft_prefill_server"
#: In the adapter's card block, ``true`` when the draft decoder and its draft prefill servers
#: keep the caches of different salts apart. The frontend sends salted requests only to such
#: adapters.
CACHE_SALT_KEY = "cache_salt"
#: In the adapter's card block, its release limit in seconds. The frontend keeps a stopped
#: session's stream open that long, plus a margin.
RELEASE_TIMEOUT_KEY = "release_timeout_secs"

#: Where a session request carries the request's cache salt: ``routing.cache_salt``, which is
#: ``RoutingHints.cache_namespace`` on the wire.
ROUTING_KEY = "routing"
ROUTING_CACHE_SALT_KEY = "cache_salt"
#: The tag a salt carries to the draft side, so that Dynamo's KV-event readers can recover it.
#: Must match DYNAMO_CACHE_SALT_PREFIX in lib/router/kv-events/src/zmq_wire/extra_keys.rs.
CACHE_SALT_PREFIX = "dynamo-cache-salt:"

#: Names a request in the log lines tests read.
TEST_ID_ANNOTATION = "spec_decode_test_id"

#: Seconds the adapter waits, once it has closed a session, for the service to release it.
DEFAULT_RELEASE_TIMEOUT = 660.0


class BlockError(ValueError):
    """A session request whose block breaks the format."""


def draft_prefill_of(extra_args: Optional[dict[str, Any]]) -> Any:
    """The draft prefill server a session request names; ``None`` when the frontend chose
    none. Raises :class:`BlockError` for a request without a version-1 session block."""
    block = (extra_args or {}).get(BLOCK_KEY)
    if not isinstance(block, dict):
        raise BlockError(f"a session request needs the {BLOCK_KEY} block")
    version = block.get(VERSION_KEY)
    if version != BLOCK_VERSION:
        raise BlockError(
            f"the {BLOCK_KEY} block is at version {version!r}; this adapter takes "
            f"version {BLOCK_VERSION}"
        )
    session = block.get(SESSION_KEY)
    if not isinstance(session, dict):
        raise BlockError(f"the {BLOCK_KEY} block has no {SESSION_KEY!r} object")
    return session.get(DRAFT_PREFILL_KEY)


def cache_salt_of(request: dict[str, Any]) -> Optional[str]:
    """A session request's cache salt; ``None`` for an unsalted request, as an empty salt is.
    Raises :class:`BlockError` for a salt that is not a string."""
    routing = request.get(ROUTING_KEY)
    if not isinstance(routing, dict):
        return None
    salt = routing.get(ROUTING_CACHE_SALT_KEY)
    if salt is not None and not isinstance(salt, str):
        raise BlockError(
            f"{ROUTING_KEY}.{ROUTING_CACHE_SALT_KEY} must be a string, got {salt!r}"
        )
    return salt or None


def ready_params(descriptor: Any, draft_decoder: str) -> dict[str, Any]:
    """The ``disaggregated_params`` of the adapter's "ready" frame."""
    return {
        BLOCK_KEY: {
            VERSION_KEY: BLOCK_VERSION,
            DESCRIPTOR_KEY: descriptor,
            DRAFT_DECODER_KEY: draft_decoder,
        }
    }


def card_block(*, release_timeout: float, cache_salt: bool) -> dict[str, Any]:
    """The adapter's card block: the block version, its release limit and, when its draft
    side keeps the caches of different salts apart, ``"cache_salt": true``. A whole number of
    seconds is published as an integer."""
    block: dict[str, Any] = {
        VERSION_KEY: BLOCK_VERSION,
        RELEASE_TIMEOUT_KEY: (
            int(release_timeout)
            if float(release_timeout).is_integer()
            else release_timeout
        ),
    }
    if cache_salt:
        block[CACHE_SALT_KEY] = True
    return block


def annotation_value(annotations: Iterable[str], name: str) -> Optional[str]:
    """The value of the first ``<name>:<value>`` annotation."""
    prefix = f"{name}:"
    for annotation in annotations:
        if annotation.startswith(prefix):
            return annotation[len(prefix) :]
    return None


class SessionRefused(Exception):
    """The service refused the session, for want of room on its draft decoder."""


class SessionInvalid(Exception):
    """The service will never take this request: retrying it elsewhere cannot help."""


class SessionLost(Exception):
    """The service failed the session, ended it without releasing it, or cannot be
    reached."""


class Session(ABC):
    """A session the service reported ready."""

    @property
    @abstractmethod
    def descriptor(self) -> Any:
        """Opaque to Dynamo: what the target decoder attaches to the session with."""

    async def prefilled(self) -> None:
        """Wait until the draft decoder has the prompt's draft state. Raises
        :class:`SessionLost` when the session fails first. This default returns at once, for
        a service that has no such step."""

    @abstractmethod
    async def lost(self) -> SessionLost:
        """Wait until the session fails, and return why. Never returns for a session that
        is closed and released."""

    @abstractmethod
    async def close(self) -> None:
        """Close this side of the session, and wait until the service releases it. Raises
        :class:`SessionLost` when the service ends the session without releasing it."""

    @abstractmethod
    def abort(self) -> None:
        """Drop the session at once, without waiting for its release."""


class SessionClient(ABC):
    """A draft decoder's session service, as the adapter reaches it."""

    @property
    def separates_cache_salts(self) -> bool:
        """Whether the draft decoder and its draft prefill servers keep the caches of
        different salts apart, so that :meth:`open` can take a ``cache_salt``."""
        return False

    @property
    def release_timeout(self) -> Optional[float]:
        """Seconds the adapter should wait for a closed session's release, when this client
        knows its service's limit; ``None`` leaves the adapter's default."""
        return None

    @abstractmethod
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
        """Open a session on ``prompt`` and return it once the service reports it ready.

        ``sampling`` holds the request's ``sampling_options`` and ``stop_conditions``;
        ``draft_prefill`` is the draft prefill server the frontend chose, or ``None``;
        ``cache_salt`` is the request's salt, already tagged with :data:`CACHE_SALT_PREFIX`,
        and comes only to a client that :attr:`separates_cache_salts`. Raises
        :class:`SessionRefused`, :class:`SessionInvalid` or :class:`SessionLost`. Cancelling
        the call drops the session."""

    async def aclose(self) -> None:
        """Release the client's resources."""
