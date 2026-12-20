# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Topology B adapter: a draft-model decode worker that holds one draft session per
request.

Run one adapter per draft decoder. It registers under the draft model's name as a draft
decode worker with no client-facing endpoint, carrying the pairing taint of its draft
decoder. Its engine request limit is S, the sessions its draft decoder takes at once, and
it publishes S as its ``max_num_seqs``. Its request queue limit is 0, so a full adapter
refuses at once with ``WorkerOverloaded`` instead of queueing. It has no engine request
waiting limit, whatever the environment sets for other workers: an open session never
yields a token, so it would count as waiting for its whole life.

With ``--session-requests`` R, larger than S, the adapter takes R session requests at once:
R is then its engine request limit and its ``max_num_seqs``. It still holds at most S
sessions. A request that finds all S in use waits in the adapter, in the order of arrival,
until a session is released or dropped, and opens its own session then. The frontend runs
the target's prefill during that wait, so the request is ready for a decoder sooner once a
session is free. The wait counts against the frontend's session time limit
(``--spec-decode-session-timeout``): set that limit above the longest wait to expect.

Its card block is ``{"version": 1, "release_timeout_secs": <release limit>}``, plus
``"cache_salt": true`` when it separates cache salts. The frontend keeps a stopped session's
stream open for the release limit plus a margin, and sends salted requests only to adapters
that separate salts.

A health-check probe (a request with the ``_HEALTH_CHECK`` marker, as a global
``DYN_HEALTH_CHECK_PAYLOAD`` sends) is answered at once, without opening a session.

For each session request from the frontend, ``generate``:

1. checks the request's block; a bad one fails with ``backend.protocol``. A request with a
   cache salt (``routing.cache_namespace``) fails with ``InvalidArgument`` unless the
   adapter separates salts;
2. takes one of the adapter's S sessions, waiting for one when ``--session-requests``
   admitted more requests than S. A stop during that wait ends the request with no session;
   then opens a session on the draft decoder's session service, giving it the salt as
   ``dynamo-cache-salt:<salt>``. A "full" answer is retried every 100 ms for up to the open
   retry timeout, then fails with ``WorkerOverloaded``: the admission gate keeps the
   adapter's own sessions under S, so a "full" means the draft decoder still holds sessions
   the adapter let go, after an adapter restart or just after a "released". A request the
   service will never take fails with ``InvalidArgument``;
3. waits until the draft decoder has prefilled the prompt ("prefilled"), then yields the
   "ready" frame, which carries the session's descriptor. A session lost before then fails
   with ``Disconnected``, and a stop before then drops the session at once;
4. waits until the frontend stops the request, or the session fails; a lost session fails
   with ``Disconnected``;
5. once stopped, closes the session and waits for "released", at most the release limit,
   then ends the stream. The request holds its admission permit until then, so the limit
   counts sessions.

``abort`` takes the same close path. Dropping a session, and the leg's last log line, never
raise: an error from them would replace the request's own error, so it is logged instead.

Command line::

    python -m dynamo.spec_decode_adapter --model-name <draft model> \\
        --draft-decoder <id> --max-sessions <S> --session-service <host:port>

Optional flags, with their defaults:

- ``--release-timeout``: seconds to wait for a closed session's "released" before dropping
  it; the session client's own limit when it has one, else 660. The draft decoder answers
  "released" only once the session is final, so this must exceed its own release limit;
- ``--open-retry-timeout``: seconds to keep retrying a "full" answer (5; 0 never retries);
- ``--session-requests``: R, the session requests the adapter takes at once (S). A request
  above S waits in the adapter for a free session. Less than S is an error;
- ``--draft-api``: ``host:port`` where the target decoders reach the draft decoder for draft
  tokens, added to each session's descriptor (none);
- ``--separate-cache-salts``: the draft decoder and its draft prefill servers keep the
  caches of different salts apart, so the adapter takes salted requests (off);
- ``--node-rank``: this Pod's rank in a draft decoder that spans several nodes (the
  ``DYNAMO_RANK`` variable, else 0). Only rank 0 serves; any other rank runs as a standby
  (:mod:`.standby`);
- ``--model-path`` (the draft model's path or Hugging Face name, for its card's tokenizer;
  default: a card with the name only), ``--namespace`` (``dynamo``), ``--component``
  (``spec_decode_adapter``), ``--endpoint`` (``generate``), ``--discovery-backend``
  (``etcd``), ``--request-plane`` (``tcp``) and ``--event-plane``.

The target decoders paired with the adapter name the same draft decoder, with the mocker's
``--spec-decode-draft-decoder`` or a worker's equivalent. The adapter sets
``DYN_BACKEND_ADMISSION_ENGINE_REQUEST_LIMIT`` to ``--max-sessions``, or to
``--session-requests`` when given, and
``DYN_BACKEND_ADMISSION_REQUEST_QUEUE_LIMIT`` to 0 itself; ``DYN_SYSTEM_PORT`` serves its
admission metrics as for any worker.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import math
import os
from collections.abc import AsyncGenerator, Callable, Sequence
from typing import Any, Optional, cast

from dynamo._core import Context
from dynamo.common.backend.engine import (
    EngineConfig,
    GenerateChunk,
    GenerateRequest,
    LLMEngine,
    LlmRegistration,
)
from dynamo.common.backend.health_check import is_probe
from dynamo.common.backend.worker import WorkerConfig
from dynamo.common.constants import DisaggregationMode
from dynamo.llm.exceptions import (
    BackendProtocol,
    Disconnected,
    InvalidArgument,
    WorkerOverloaded,
)

from .protocol import (
    CACHE_SALT_PREFIX,
    DEFAULT_RELEASE_TIMEOUT,
    MODEL_ROLE_DRAFT,
    TEST_ID_ANNOTATION,
    BlockError,
    Session,
    SessionClient,
    SessionInvalid,
    SessionLost,
    SessionRefused,
    annotation_value,
    cache_salt_of,
    card_block,
    draft_prefill_of,
    ready_params,
)
from .tcp_client import TcpSessionClient

logger = logging.getLogger(__name__)

#: The admission gate's settings, read when the worker's gate is created.
ENGINE_REQUEST_LIMIT_ENV = "DYN_BACKEND_ADMISSION_ENGINE_REQUEST_LIMIT"
REQUEST_QUEUE_LIMIT_ENV = "DYN_BACKEND_ADMISSION_REQUEST_QUEUE_LIMIT"
#: Both names of the engine request waiting limit, which the adapter leaves unset.
ENGINE_REQUEST_WAITING_LIMIT_ENVS = (
    "DYN_BACKEND_ADMISSION_ENGINE_REQUEST_WAITING_LIMIT",
    "DYN_BACKEND_ADMISSION_ENGINE_WAIT_LIMIT",
)
#: The node rank the operator gives each Pod of a deployment that spans several nodes.
NODE_RANK_ENV = "DYNAMO_RANK"

#: Seconds the adapter keeps retrying a "full" answer, by default.
DEFAULT_OPEN_RETRY_TIMEOUT = 5.0
#: Seconds between two tries.
OPEN_RETRY_INTERVAL = 0.1


def _address(value: str) -> tuple[str, int]:
    """``host:port``, split."""
    host, separator, port = value.rpartition(":")
    if not separator or not host or not port.isascii() or not port.isdigit():
        raise argparse.ArgumentTypeError(f"must be host:port, got {value!r}")
    return host, int(port)


def _host_port(value: str) -> str:
    """``host:port``, checked and kept as given."""
    _address(value)
    return value


def _node_rank(value: str) -> int:
    if not value.isascii() or not value.isdigit():
        raise argparse.ArgumentTypeError(
            f"must be a node rank, a whole number from 0, got {value!r}"
        )
    return int(value)


def _seconds(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError:
        seconds = math.nan
    if not math.isfinite(seconds) or seconds < 0:
        raise argparse.ArgumentTypeError(
            f"must be a number of seconds from 0, got {value!r}"
        )
    return seconds


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """The adapter's command line; see the module's documentation."""
    parser = argparse.ArgumentParser(
        description="Disaggregated speculative decoding, session setting: the adapter "
        "for one draft decoder."
    )
    parser.add_argument(
        "--model-name", required=True, help="The draft model's served name."
    )
    parser.add_argument(
        "--model-path",
        default="",
        help="The draft model's path or Hugging Face name, for its card's tokenizer "
        "(default: a card with the name only).",
    )
    parser.add_argument("--namespace", default="dynamo")
    parser.add_argument("--component", default="spec_decode_adapter")
    parser.add_argument("--endpoint", default="generate")
    parser.add_argument(
        "--draft-decoder",
        required=True,
        help="The draft decoder this adapter holds sessions on. Its paired target "
        "decoders name it with --spec-decode-draft-decoder.",
    )
    parser.add_argument(
        "--max-sessions",
        type=int,
        required=True,
        help="S: the sessions the draft decoder takes at once. The adapter's engine "
        "request limit, published as its max_num_seqs.",
    )
    parser.add_argument(
        "--session-requests",
        type=int,
        default=None,
        help="R: the session requests the adapter takes at once. With R above "
        "--max-sessions, R is the adapter's engine request limit and its max_num_seqs, "
        "and a request that finds every session in use waits in the adapter, in the "
        "order of arrival, for a free one (default: --max-sessions).",
    )
    parser.add_argument(
        "--session-service",
        type=_address,
        required=True,
        help="host:port of the draft decoder's session service.",
    )
    parser.add_argument(
        "--release-timeout",
        type=_seconds,
        default=None,
        help="Seconds to wait, once a session is closed, for the service's 'released' "
        "before dropping the session; published in the adapter's card, so the frontend "
        "keeps a stopped session's stream open that long. The draft decoder answers "
        "'released' only once the session is final, so this must exceed the draft "
        "decoder's own release limit (default: the session client's limit, else "
        f"{DEFAULT_RELEASE_TIMEOUT:g}).",
    )
    parser.add_argument(
        "--open-retry-timeout",
        type=_seconds,
        default=DEFAULT_OPEN_RETRY_TIMEOUT,
        help="Seconds to keep retrying, every "
        f"{OPEN_RETRY_INTERVAL * 1000:g} ms, an open the draft decoder answers 'full', "
        "before refusing the request as overloaded; 0 never retries (default: "
        f"{DEFAULT_OPEN_RETRY_TIMEOUT:g}).",
    )
    parser.add_argument(
        "--draft-api",
        type=_host_port,
        default=None,
        help="host:port where the target decoders reach the draft decoder for draft "
        "tokens; each session's descriptor carries it (default: none).",
    )
    parser.add_argument(
        "--separate-cache-salts",
        action="store_true",
        help="The draft decoder and its draft prefill servers keep the caches of "
        "different cache salts apart: the adapter then takes salted requests, passes "
        "each salt to the session service, and says so in its card (default: off; a "
        "salted request is refused as invalid).",
    )
    parser.add_argument(
        "--node-rank",
        type=_node_rank,
        default=None,
        help="This Pod's rank in a draft decoder that spans several nodes. Only rank 0 "
        "serves; any other rank registers nothing and only answers the health probes "
        f"(default: ${NODE_RANK_ENV}, else 0).",
    )
    parser.add_argument("--discovery-backend", default="etcd")
    parser.add_argument("--request-plane", default="tcp")
    parser.add_argument("--event-plane", default=None)
    args = parser.parse_args(argv)
    if args.max_sessions < 1:
        parser.error("--max-sessions must be at least 1")
    if args.session_requests is None:
        args.session_requests = args.max_sessions
    elif args.session_requests < args.max_sessions:
        parser.error("--session-requests must be at least --max-sessions")
    if args.release_timeout is not None and args.release_timeout <= 0:
        parser.error("--release-timeout must be positive")
    if args.node_rank is None:
        value = os.environ.get(NODE_RANK_ENV)
        try:
            args.node_rank = 0 if value is None else _node_rank(value)
        except argparse.ArgumentTypeError as error:
            # A wrong default would make a second serving rank.
            parser.error(f"{NODE_RANK_ENV} {error}")
    return args


class _Leg:
    """The adapter's log lines for one session request, for tests to read."""

    def __init__(
        self, test_id: Optional[str], model: str, request_id: str, prompt_tokens: int
    ) -> None:
        self.test_id = test_id
        self.model = model
        self.request_id = request_id
        self.prompt_tokens = prompt_tokens
        self.outcome: Optional[str] = None
        #: Opens tried on the session service.
        self.attempts = 0

    def started(self) -> None:
        if self.test_id is not None:
            logger.info(
                "spec-decode leg started test_id=%s role=session model=%s "
                "request_id=%s prompt_tokens=%d images=0",
                self.test_id,
                self.model,
                self.request_id,
                self.prompt_tokens,
            )

    def ended(self) -> None:
        if self.test_id is not None:
            logger.info(
                "spec-decode leg ended test_id=%s role=session model=%s request_id=%s "
                "outcome=%s attempts=%d",
                self.test_id,
                self.model,
                self.request_id,
                self.outcome or "dropped",
                self.attempts,
            )


class _SessionPermit:
    """One of the sessions the draft decoder takes at once: taken before the open, in the
    order of arrival, and freed once, when the session is released or dropped."""

    def __init__(self, free: asyncio.Semaphore) -> None:
        self._free = free
        self._held = False

    async def take(self) -> None:
        await self._free.acquire()
        self._held = True

    def free(self) -> None:
        if self._held:
            self._held = False
            self._free.release()


class SessionAdapterEngine(LLMEngine):
    """The adapter for one draft decoder; see the module's documentation.

    ``release_timeout`` defaults to the client's :attr:`~.SessionClient.release_timeout`,
    else :data:`~.protocol.DEFAULT_RELEASE_TIMEOUT`.
    """

    def __init__(
        self,
        *,
        model_name: str,
        draft_decoder: str,
        max_sessions: int,
        client: SessionClient,
        release_timeout: Optional[float] = None,
        open_retry_timeout: float = DEFAULT_OPEN_RETRY_TIMEOUT,
        session_requests: Optional[int] = None,
    ) -> None:
        if max_sessions < 1:
            raise ValueError("max_sessions must be at least 1")
        if session_requests is None:
            session_requests = max_sessions
        if session_requests < max_sessions:
            raise ValueError("session_requests must be at least max_sessions")
        if release_timeout is None:
            release_timeout = client.release_timeout
        if release_timeout is None:
            release_timeout = DEFAULT_RELEASE_TIMEOUT
        if not release_timeout > 0:
            raise ValueError("release_timeout must be positive")
        if not open_retry_timeout >= 0:
            raise ValueError("open_retry_timeout must be at least 0")
        self.model_name = model_name
        self.draft_decoder = draft_decoder
        self.max_sessions = max_sessions
        self.session_requests = session_requests
        # One permit for each session the draft decoder takes. The admission gate lets in
        # `session_requests` requests; those above `max_sessions` wait here.
        self._free_sessions = asyncio.Semaphore(max_sessions)
        self.client = client
        self.release_timeout = release_timeout
        self.open_retry_timeout = open_retry_timeout
        # Each request's stop, by request id: `abort` sets it.
        self._stops: dict[str, asyncio.Event] = {}

    @classmethod
    async def from_args(
        cls, argv: list[str] | None = None
    ) -> tuple[SessionAdapterEngine, WorkerConfig]:
        return cls.from_parsed(parse_args(argv))

    @classmethod
    def from_parsed(
        cls, args: argparse.Namespace
    ) -> tuple[SessionAdapterEngine, WorkerConfig]:
        """The adapter and its worker's configuration, from :func:`parse_args`. Raises
        ``ValueError`` on a standby rank, which must not register."""
        if args.node_rank != 0:
            raise ValueError(
                f"node rank {args.node_rank} is a standby, which serves nothing: only "
                "rank 0 runs the adapter"
            )
        host, port = args.session_service
        client = TcpSessionClient(
            host,
            port,
            draft_api=args.draft_api,
            send_cache_salts=args.separate_cache_salts,
        )

        # The gate counts session requests: each holds its permit until its stream ends. A
        # full adapter refuses at once, so the frontend tries another.
        os.environ[ENGINE_REQUEST_LIMIT_ENV] = str(args.session_requests)
        os.environ[REQUEST_QUEUE_LIMIT_ENV] = "0"
        # An open session never yields a token, so a waiting limit meant for other
        # workers would refuse sessions the adapter has room for.
        for name in ENGINE_REQUEST_WAITING_LIMIT_ENVS:
            os.environ.pop(name, None)

        engine = cls(
            model_name=args.model_name,
            draft_decoder=args.draft_decoder,
            max_sessions=args.max_sessions,
            client=client,
            release_timeout=args.release_timeout,
            open_retry_timeout=args.open_retry_timeout,
            session_requests=args.session_requests,
        )
        worker_config = WorkerConfig(
            namespace=args.namespace,
            component=args.component,
            endpoint=args.endpoint,
            model_name=args.model_path,
            served_model_name=args.model_name,
            discovery_backend=args.discovery_backend,
            request_plane=args.request_plane,
            event_plane=args.event_plane,
            disaggregation_mode=DisaggregationMode.DECODE,
            enable_kv_routing=False,
        )
        return engine, worker_config

    async def start(self, worker_id: int) -> EngineConfig:
        del worker_id
        return EngineConfig(
            model=self.model_name,
            served_model_name=self.model_name,
            llm=LlmRegistration(
                max_num_seqs=self.session_requests,
                model_role=MODEL_ROLE_DRAFT,
                disagg_spec_decode=card_block(
                    release_timeout=self.release_timeout,
                    cache_salt=self.client.separates_cache_salts,
                ),
                draft_decoder=self.draft_decoder,
            ),
        )

    async def generate(
        self, request: GenerateRequest, context: Context
    ) -> AsyncGenerator[GenerateChunk, None]:
        fields = cast("dict[str, Any]", request)
        if is_probe(fields):
            # A health check carries no session block: answer it without a session.
            yield {"token_ids": [], "index": 0, "finish_reason": "stop"}
            return
        request_id = context.id()
        annotations = list(fields.get("annotations") or [])
        prompt = list(fields.get("token_ids") or [])
        leg = _Leg(
            annotation_value(annotations, TEST_ID_ANNOTATION),
            fields.get("model") or self.model_name,
            request_id,
            len(prompt),
        )
        leg.started()
        try:
            try:
                draft_prefill = draft_prefill_of(fields.get("extra_args"))
                salt = cache_salt_of(fields)
            except BlockError as error:
                leg.outcome = "refused"
                raise BackendProtocol(f"session request: {error}") from None
            if salt is not None and not self.client.separates_cache_salts:
                leg.outcome = "invalid"
                raise InvalidArgument(
                    f"draft decoder {self.draft_decoder} does not keep the caches of "
                    "different cache salts apart, and the request has a cache salt"
                )
            stop = self._stops.setdefault(request_id, asyncio.Event())
            stopped = asyncio.ensure_future(_stopped(context, stop))
            session: Optional[Session] = None
            permit = _SessionPermit(self._free_sessions)
            try:
                sampling = {
                    "sampling_options": fields.get("sampling_options") or {},
                    "stop_conditions": fields.get("stop_conditions") or {},
                }
                opening = asyncio.ensure_future(
                    self._open(
                        permit,
                        prompt,
                        sampling,
                        draft_prefill,
                        leg,
                        annotations=annotations,
                        cache_salt=None if salt is None else CACHE_SALT_PREFIX + salt,
                    )
                )
                if not await _first(opening, stopped):
                    # Stopped before "ready": dropping the call drops the session.
                    opening.cancel()
                    await asyncio.wait({opening})
                if stopped.done() and (
                    opening.cancelled() or opening.exception() is not None
                ):
                    leg.outcome = "cancelled"
                    yield _cancelled()
                    return
                try:
                    session = opening.result()
                except SessionRefused as error:
                    leg.outcome = "refused"
                    raise WorkerOverloaded(
                        f"draft decoder {self.draft_decoder} refused the session "
                        f"(attempts: {leg.attempts}): {error}"
                    ) from None
                except SessionInvalid as error:
                    leg.outcome = "invalid"
                    raise InvalidArgument(
                        f"draft decoder {self.draft_decoder} will never take the "
                        f"request: {error}"
                    ) from None
                except SessionLost as error:
                    leg.outcome = "failed"
                    raise Disconnected(
                        f"draft decoder {self.draft_decoder} lost the session before "
                        f"'prefilled': {error}"
                    ) from None

                if not stopped.done():
                    # Release a deferred abort: it waits for a first token, which a
                    # session request never yields.
                    context.notify_first_token()
                    yield {
                        "token_ids": [],
                        "index": 0,
                        "disaggregated_params": ready_params(
                            session.descriptor, self.draft_decoder
                        ),
                    }
                    lost = asyncio.ensure_future(session.lost())
                    try:
                        if await _first(lost, stopped) and not stopped.done():
                            leg.outcome = "lost"
                            raise Disconnected(
                                f"draft decoder {self.draft_decoder} lost the session: "
                                f"{lost.result()}"
                            )
                    finally:
                        lost.cancel()
                leg.outcome = await self._close(session, leg)
                session = None
                yield _cancelled()
            finally:
                stopped.cancel()
                if session is not None:
                    # The session failed, or the stream was dropped: drop it at once.
                    _cleanup(request_id, "dropping its session", session.abort)
                permit.free()
                if self._stops.get(request_id) is stop:
                    del self._stops[request_id]
        finally:
            _cleanup(request_id, "logging the end of its session leg", leg.ended)

    async def _open(
        self,
        permit: _SessionPermit,
        prompt: list[int],
        sampling: dict[str, Any],
        draft_prefill: Any,
        leg: _Leg,
        *,
        annotations: list[str],
        cache_salt: Optional[str],
    ) -> Session:
        """Take a free session, waiting for one in the order of arrival. Then open it,
        retrying a "full" answer until the open retry timeout, and return it once the
        draft decoder has prefilled the prompt. Cancelled meanwhile, drop it."""
        if self._free_sessions.locked():
            logger.debug(
                "Request %s waits for a free session of draft decoder %s",
                leg.request_id,
                self.draft_decoder,
            )
        await permit.take()
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.open_retry_timeout
        while True:
            leg.attempts += 1
            try:
                session = await self.client.open(
                    prompt,
                    sampling,
                    draft_prefill,
                    request_id=leg.request_id,
                    annotations=annotations,
                    cache_salt=cache_salt,
                )
                break
            except SessionRefused as error:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    raise
                logger.debug(
                    "Draft decoder %s refused request %s (attempt %d): %s; retrying",
                    self.draft_decoder,
                    leg.request_id,
                    leg.attempts,
                    error,
                )
                await asyncio.sleep(min(OPEN_RETRY_INTERVAL, remaining))
        try:
            await session.prefilled()
        except BaseException:
            _cleanup(leg.request_id, "dropping its session", session.abort)
            raise
        return session

    async def _close(self, session: Session, leg: _Leg) -> str:
        """Close a session the frontend is done with; returns how it ended."""
        try:
            await asyncio.wait_for(session.close(), self.release_timeout)
        except asyncio.TimeoutError:
            logger.warning(
                "Draft decoder %s did not release session %s of request %s within %gs; "
                "dropping it",
                self.draft_decoder,
                session.descriptor,
                leg.request_id,
                self.release_timeout,
            )
            _cleanup(leg.request_id, "dropping its unreleased session", session.abort)
            return "unreleased"
        except SessionLost as error:
            logger.warning(
                "Draft decoder %s lost session %s of request %s while closing it: %s",
                self.draft_decoder,
                session.descriptor,
                leg.request_id,
                error,
            )
            return "lost"
        return "released"

    async def abort(self, context: Context) -> None:
        stop = self._stops.get(context.id())
        if stop is not None:
            stop.set()

    async def cleanup(self) -> None:
        for stop in self._stops.values():
            stop.set()
        await self.client.aclose()


def _cleanup(request_id: str, step: str, action: Callable[[], None]) -> None:
    """Run ``action``, a cleanup step of request ``request_id`` that may run while the request
    fails. An error from it would replace the request's own error, and with it the request's
    status and whether it is retried; so it is logged as a warning, and dropped."""
    try:
        action()
    except Exception:
        # Dynamo's log handler can raise too.
        with contextlib.suppress(Exception):
            logger.warning(
                "Request %s: %s failed; ignoring it", request_id, step, exc_info=True
            )


async def _first(primary: asyncio.Future, stopped: asyncio.Future) -> bool:
    """Wait until ``primary`` or ``stopped`` is done, and return whether ``primary`` is.
    Cancelled meanwhile, cancel ``primary`` too."""
    try:
        await asyncio.wait({primary, stopped}, return_when=asyncio.FIRST_COMPLETED)
    except BaseException:
        primary.cancel()
        raise
    return primary.done()


async def _stopped(context: Context, stop: asyncio.Event) -> None:
    """Return once the request is stopped or killed, or aborted."""
    killed_or_stopped = asyncio.ensure_future(context.async_killed_or_stopped())
    aborted = asyncio.ensure_future(stop.wait())
    try:
        waiting: set[asyncio.Future[Any]] = {killed_or_stopped, aborted}
        await asyncio.wait(waiting, return_when=asyncio.FIRST_COMPLETED)
    finally:
        killed_or_stopped.cancel()
        aborted.cancel()


def _cancelled() -> GenerateChunk:
    return {"token_ids": [], "index": 0, "finish_reason": "cancelled"}
