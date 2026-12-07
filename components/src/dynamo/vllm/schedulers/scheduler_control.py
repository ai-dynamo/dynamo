# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in generic router-to-worker scheduler control receiver and priority waiting queue.

Consumes ``SchedulerControlMessage`` commands (starting with ``set_priority``)
and applies generic ``i32`` priority ordering with KV-fit skip/backfill on the
engine waiting queue without embedding any fairness-algorithm logic in vLLM.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Any, Callable, Iterable

from dynamo.common.scheduler_control import (
    SchedulerControlMessage,
    decode_scheduler_control,
)

logger = logging.getLogger(__name__)

ENV_ENABLE_SCHEDULER_CONTROL = "DYN_ENABLE_SCHEDULER_CONTROL"
ENV_SCHEDULER_CONTROL_ENDPOINT = "DYN_SCHEDULER_CONTROL_ENDPOINT"


def scheduler_control_enabled() -> bool:
    """Return True when generic runtime scheduler control is explicitly enabled."""
    return os.environ.get(ENV_ENABLE_SCHEDULER_CONTROL, "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _scheduler_control_explicitly_disabled() -> bool:
    return os.environ.get(ENV_ENABLE_SCHEDULER_CONTROL, "").strip().lower() in {
        "0",
        "false",
        "no",
        "off",
    }


class SchedulerControlReceiver:
    """Thread-safe receiver maintaining latest-seq live priority overrides."""

    def __init__(
        self,
        *,
        worker_id: str,
        dp_rank: int,
        endpoint: str | None = None,
    ) -> None:
        self._worker_id = worker_id
        self._dp_rank = dp_rank
        self._lock = threading.Lock()
        self._request_priorities: dict[str, tuple[int, int]] = {}
        self._session_priorities: dict[str, tuple[int, int]] = {}
        self._program_priorities: dict[str, tuple[int, int]] = {}
        self._stopped = threading.Event()
        self._thread: threading.Thread | None = None

        resolved_endpoint = (
            endpoint or os.environ.get(ENV_SCHEDULER_CONTROL_ENDPOINT, "").strip()
        )
        if resolved_endpoint:
            self._start_subscriber(resolved_endpoint)

    def _start_subscriber(self, endpoint: str) -> None:
        import zmq

        ctx = zmq.Context.instance()
        sock = ctx.socket(zmq.SUB)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.RCVTIMEO, 100)
        sock.setsockopt(zmq.SUBSCRIBE, b"")
        sock.connect(endpoint)

        def _loop() -> None:
            try:
                while not self._stopped.is_set():
                    try:
                        payload = sock.recv()
                    except zmq.Again:
                        continue
                    except Exception:
                        logger.debug(
                            "SchedulerControlReceiver recv error", exc_info=True
                        )
                        continue
                    try:
                        msg = decode_scheduler_control(payload)
                    except Exception:
                        logger.debug("Invalid scheduler-control frame", exc_info=True)
                        continue
                    self.apply_message(msg)
            finally:
                try:
                    sock.close(linger=0)
                except Exception:
                    pass

        self._thread = threading.Thread(
            target=_loop,
            name="dynamo-scheduler-control-sub",
            daemon=True,
        )
        self._thread.start()
        logger.info(
            "SchedulerControlReceiver: ZMQ SUB connected to %s (worker_id=%s, dp_rank=%d)",
            endpoint,
            self._worker_id,
            self._dp_rank,
        )

    def apply_message(self, msg: SchedulerControlMessage) -> bool:
        """Apply one decoded control message if it targets this rank and advances seq."""
        if msg.worker_id and self._worker_id and msg.worker_id != self._worker_id:
            return False
        if msg.dp_rank != self._dp_rank:
            return False
        if msg.action != "set_priority" or msg.priority is None:
            return False

        with self._lock:
            table = self._table_for_scope(msg.scope_kind)
            if table is None:
                return False
            prev = table.get(msg.scope_id)
            if prev is not None and msg.seq <= prev[0]:
                return False
            table[msg.scope_id] = (msg.seq, int(msg.priority))
            return True

    def _table_for_scope(self, scope_kind: str) -> dict[str, tuple[int, int]] | None:
        if scope_kind == "request":
            return self._request_priorities
        if scope_kind == "session":
            return self._session_priorities
        if scope_kind == "program":
            return self._program_priorities
        return None

    def priority_for(
        self,
        request_id: str,
        *,
        session_id: str | None = None,
        program_id: str | None = None,
        default: int = 0,
    ) -> int:
        """Resolve the effective live priority (request > session > program > default)."""
        with self._lock:
            if request_id in self._request_priorities:
                return self._request_priorities[request_id][1]
            if session_id and session_id in self._session_priorities:
                return self._session_priorities[session_id][1]
            if program_id and program_id in self._program_priorities:
                return self._program_priorities[program_id][1]
        return default

    def evict_request(self, request_id: str) -> None:
        with self._lock:
            self._request_priorities.pop(request_id, None)

    def rank_waiting(
        self,
        waiting: Iterable[Any],
        *,
        can_fit: Callable[[Any], bool] | None = None,
    ) -> list[Any]:
        """Order waiting requests by ``(-effective_priority, original_order)``.

        When ``can_fit`` is provided, requests that currently fit KV capacity are
        placed ahead of requests that do not fit while preserving priority order
        within each partition (generic KV-fit skip/backfill).
        """
        indexed = list(enumerate(waiting))
        if not indexed:
            return []

        def _sort_key(item: tuple[int, Any]) -> tuple[int, int]:
            idx, req = item
            req_id = str(getattr(req, "request_id", ""))
            base_prio = int(getattr(req, "priority", 0) or 0)
            prio = self.priority_for(req_id, default=base_prio)
            return (-prio, idx)

        ordered = [req for _, req in sorted(indexed, key=_sort_key)]
        if can_fit is None:
            return ordered
        fitting = [req for req in ordered if can_fit(req)]
        non_fitting = [req for req in ordered if not can_fit(req)]
        return fitting + non_fitting

    def reorder_waiting_in_place(self, waiting: Any) -> None:
        """Reorder a mutable deque/list waiting queue in place by live priority."""
        if not waiting:
            return
        ranked = self.rank_waiting(waiting)
        if hasattr(waiting, "clear") and hasattr(waiting, "extend"):
            waiting.clear()
            waiting.extend(ranked)

    def shutdown(self) -> None:
        self._stopped.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)


class SchedulerControlMixin:
    """Cooperative mixin adding live waiting-queue priority control to InstrumentedScheduler."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        control_endpoint = kwargs.pop("scheduler_control_endpoint", None)
        super().__init__(*args, **kwargs)
        worker_id = str(getattr(self, "_fpm_worker_id", "") or "")
        dp_rank = int(getattr(getattr(self, "_publisher", None), "_dp_rank", 0) or 0)
        if _scheduler_control_explicitly_disabled():
            self._scheduler_control: SchedulerControlReceiver | None = None
        else:
            self._scheduler_control = SchedulerControlReceiver(
                worker_id=worker_id,
                dp_rank=dp_rank,
                endpoint=control_endpoint,
            )

    def schedule(self, *args: Any, **kwargs: Any) -> Any:
        if self._scheduler_control is not None and not getattr(
            self, "_bench_active", False
        ):
            self._scheduler_control.reorder_waiting_in_place(self.waiting)
        return super().schedule(*args, **kwargs)

    def finish_requests(self, request_ids: Any, finished_status: Any) -> Any:
        aborted = super().finish_requests(request_ids, finished_status)
        if self._scheduler_control is not None:
            for req in aborted or ():
                self._scheduler_control.evict_request(
                    str(getattr(req, "request_id", ""))
                )
        return aborted

    def shutdown(self) -> None:
        if self._scheduler_control is not None:
            self._scheduler_control.shutdown()
        super().shutdown()
