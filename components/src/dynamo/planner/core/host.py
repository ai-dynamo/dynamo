# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What a live planner asks of the platform that runs it.

The planner reads and scales a deployment through its ``PlannerEnvironment``.
A ``PlannerHost`` adds the services that need more of the platform than that.
A planner without a host serves its metrics on its own port only, has no live
retune (it rejects a config that asks for one) and does not clean up after a
removed one.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from typing import TYPE_CHECKING, Any, Optional, Protocol

if TYPE_CHECKING:
    from dynamo.planner.core.base import NativePlannerBase
    from dynamo.planner.core.types import PlannerEffects, RetuneDecision, RetuneInputs
    from dynamo.planner.plugins.orchestrator.engine_adapter import RetuneHooks


class PlannerRuntime(Protocol):
    """The part of the platform's runtime that the core calls itself."""

    def register_engine_http_handler(
        self,
        name: str,
        callback: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]],
    ) -> None:
        ...

    def unregister_engine_http_handler(self, name: str) -> None:
        ...


class LiveRetuneHandle(Protocol):
    """A running live retune, as ``PlannerHost.build_live_retune`` returns it.

    ``retune_inputs`` is ``None`` while the frontend's startup router config
    does not satisfy the retune premises (the engine then starts with retune
    disabled). ``start`` runs after the engine is bootstrapped and may call
    back ``replace_live_retune``; ``on_effects`` sees every tick's effects
    (it must be cheap and never block); ``stop`` runs before the engine shuts
    down: it aborts the sweep, waits for the sweep thread and releases
    leadership.
    """

    def retune_inputs(self) -> Optional[RetuneInputs]:
        ...

    def hooks(self) -> RetuneHooks:
        ...

    async def start(self, planner: NativePlannerBase) -> None:
        ...

    async def stop(self) -> None:
        ...

    def on_effects(self, effects: PlannerEffects) -> Sequence[RetuneDecision]:
        """Take the tick's decisions; return the ones it queued to persist.
        The Planner fields of each apply once it is persisted
        (``retune_decision_persisted``)."""
        ...


class RetuneCleanupHandle(Protocol):
    """The clean-up of a removed live retune.

    A planner without retune config whose DGD still has the Leases of a
    removed live retune rolls back the routers that retune deployed, then
    deletes its Requests and Leases; ``start`` begins that clean-up and
    ``stop`` releases leadership.
    """

    async def start(self, planner: NativePlannerBase) -> None:
        ...

    async def stop(self) -> None:
        ...


class PlannerHost(Protocol):
    """Services of the platform around a live planner."""

    def export_metrics(self, namespace: str) -> Callable[[], None]:
        """Export the planner's Prometheus metrics through the platform as well.
        Returns the call that stops it."""
        ...

    async def build_live_retune(self, planner: NativePlannerBase) -> LiveRetuneHandle:
        """The live retune of a planner with ``retune.executor: dgdr``."""
        ...

    def supports_live_retune(self, planner: NativePlannerBase) -> bool:
        """Whether a live retune can run, or have run, on this deployment."""
        ...

    async def find_removed_live_retune(
        self, planner: NativePlannerBase
    ) -> Optional[RetuneCleanupHandle]:
        """The clean-up of a live retune whose config was removed, or ``None``
        when none ran or the check could not tell. Sets
        ``planner.retune_lease_found`` before the clean-up takes the leadership
        Lease."""
        ...
