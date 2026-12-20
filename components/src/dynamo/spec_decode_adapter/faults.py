# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The fake session services' fault channel, outside the session protocol.

A version-2 open line carries no annotations, so a test plans a request's faults ahead, in a
plan file keyed by the seed that the request's open line carries::

    <fault dir>/session-plan-<seed>.json
    {"test_id": "<the test's name for the request>", "faults": {"<fault>": <n>, ...}}

:func:`write_plan` writes one. A fake session service started with ``--fault-dir <dir>``, and
an :class:`~.in_process.InProcessSessionClient` given ``fault_dir``, read the plan of each
open line's seed. The plan's test id names the session in the service's log lines, so a test
gives every request a plan, with or without faults. Each fault fires once per seed, across
every service that shares the fault directory, so that a retry of the request succeeds. It
fires on the first open line that reaches the point where it acts: with ``{"full": 1,
"close_after_prefilled": 300}``, the first open is answered "full", and the retry's session
is closed 300 ms after its "prefilled". Without a fault directory, or without a plan for the
seed, no fault fires. The seeds of a fault directory's requests must be unique.

The faults. ``n`` is a whole number of milliseconds unless said otherwise; ``true`` stands
for 1 with ``full`` and for 0 elsewhere.

- ``full``: each of the first ``n`` opens (a count) is answered "full";
- ``full_ms``: each open in the ``n`` ms from the first is answered "full";
- ``invalid``: the open is answered with an error other than "full";
- ``close_before_reply``: the service closes the connection without replying;
- ``slow_ready``: the answer to the open, whatever it is, comes ``n`` ms late;
- ``close_after_ready``: the service closes the connection ``n`` ms after "ready", with no
  "prefilled";
- ``slow_prefilled``: "prefilled" comes ``n`` ms after "ready", instead of after the
  service's prefill delay;
- ``close_after_prefilled``: the service closes the connection ``n`` ms after "prefilled";
- ``never_release``: once the client closes its side, the service ends the session without
  releasing it, and holds the connection silent;
- ``slow_release``: "released" comes ``n`` ms after the client closes its side.

A fault that closes the connection after "ready" does not fire when the client closes its
side first: the service then releases the session as usual.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Optional

FULL = "full"
FULL_MS = "full_ms"
INVALID = "invalid"
CLOSE_BEFORE_REPLY = "close_before_reply"
SLOW_READY = "slow_ready"
CLOSE_AFTER_READY = "close_after_ready"
SLOW_PREFILLED = "slow_prefilled"
CLOSE_AFTER_PREFILLED = "close_after_prefilled"
NEVER_RELEASE = "never_release"
SLOW_RELEASE = "slow_release"

FAULTS = frozenset(
    {
        FULL,
        FULL_MS,
        INVALID,
        CLOSE_BEFORE_REPLY,
        SLOW_READY,
        CLOSE_AFTER_READY,
        SLOW_PREFILLED,
        CLOSE_AFTER_PREFILLED,
        NEVER_RELEASE,
        SLOW_RELEASE,
    }
)

#: The error the ``invalid`` fault answers an open line with.
INVALID_ERROR = "the draft decoder does not take this request (planned fault)"

PLAN_PREFIX = "session-plan-"
FIRED_PREFIX = "session-fired-"


class UnknownFault(ValueError):
    """A plan that names no fault or breaks the format, so that a typo in a test fails it."""


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _checked(faults: Mapping[str, Any]) -> dict[str, int]:
    checked = {}
    for name, value in faults.items():
        if name not in FAULTS:
            raise UnknownFault(f"unknown session fault {name!r}")
        if value is True:
            value = 1 if name == FULL else 0
        if not _is_int(value) or value < 0:
            raise UnknownFault(
                f"session fault {name!r} takes true or a whole number from 0, got "
                f"{value!r}"
            )
        checked[name] = value
    return checked


def plan_path(fault_dir: Path, seed: int) -> Path:
    """The plan file of the requests whose open line carries ``seed``."""
    return fault_dir / f"{PLAN_PREFIX}{seed}.json"


def write_plan(
    fault_dir: Path,
    seed: int,
    faults: Optional[Mapping[str, Any]] = None,
    *,
    test_id: Optional[str] = None,
) -> Path:
    """Plan the session faults of the request with ``seed``, and name it ``test_id`` in the
    services' log lines. Raises :class:`UnknownFault` for a fault that does not exist.
    """
    if not _is_int(seed):
        raise UnknownFault(f"a plan is keyed by an integer seed, got {seed!r}")
    plan = {"test_id": test_id, "faults": _checked(faults or {})}
    path = plan_path(fault_dir, seed)
    staged = path.with_name(f".{path.name}.{os.getpid()}")
    staged.write_text(json.dumps(plan))
    os.replace(staged, path)
    return path


def read_plan(
    fault_dir: Optional[Path], seed: Any
) -> tuple[Optional[str], dict[str, int]]:
    """The test id and the faults of the plan for ``seed``; ``(None, {})`` without one.
    Raises :class:`UnknownFault` for a plan that breaks the format."""
    if fault_dir is None or not _is_int(seed):
        return None, {}
    path = plan_path(fault_dir, seed)
    try:
        plan = json.loads(path.read_text())
    except FileNotFoundError:
        return None, {}
    except ValueError:
        raise UnknownFault(f"the session plan {path} is not JSON") from None
    if (
        not isinstance(plan, dict)
        or not isinstance(plan.get("test_id"), (str, type(None)))
        or not isinstance(plan.get("faults"), (dict, type(None)))
    ):
        raise UnknownFault(f"the session plan {path} breaks the format")
    return plan.get("test_id"), _checked(plan.get("faults") or {})


class RequestFaults:
    """The faults planned for one open line's seed, and the test id of the plan.

    ``fault in faults`` says whether ``fault`` fires for this open line. The first time a
    service asks, the fault fires unless it has already fired for the seed; the answer then
    holds for this open line."""

    def __init__(
        self,
        test_id: Optional[str] = None,
        planned: Optional[dict[str, int]] = None,
        *,
        fault_dir: Optional[Path] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.test_id = test_id
        self.planned = planned or {}
        self._fault_dir = fault_dir
        self._seed = seed
        self._answers: dict[str, bool] = {}

    @classmethod
    def of(cls, fault_dir: Optional[Path], seed: Any) -> RequestFaults:
        """The faults planned for an open line carrying ``seed``. Raises
        :class:`UnknownFault` for a plan that breaks the format."""
        test_id, planned = read_plan(fault_dir, seed)
        return cls(test_id, planned, fault_dir=fault_dir, seed=seed)

    def __contains__(self, fault: str) -> bool:
        if fault not in self._answers:
            self._answers[fault] = (
                fault in self.planned
                and self._fault_dir is not None
                and self._seed is not None
                and _fires(self._fault_dir, self._seed, fault, self.planned[fault])
            )
        return self._answers[fault]

    def seconds(self, fault: str) -> float:
        """The planned ``n`` ms of ``fault``, in seconds; 0 for a fault not planned."""
        return self.planned.get(fault, 0) / 1000


def _fires(fault_dir: Path, seed: int, fault: str, n: int) -> bool:
    """Whether ``fault`` fires now for ``seed``, across processes: once, except ``full``,
    on each of the first ``n`` opens, and ``full_ms``, on each open in the ``n`` ms from
    the first."""
    marker = fault_dir / f"{FIRED_PREFIX}{seed}-{fault}"
    if fault == FULL:
        return any(_create(marker.with_name(f"{marker.name}-{k}")) for k in range(n))
    if fault == FULL_MS:
        _create(marker)
        return time.time() < marker.stat().st_mtime + n / 1000
    return _create(marker)


def _create(path: Path) -> bool:
    """Create ``path``; False when it exists."""
    try:
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        return False
    return True
