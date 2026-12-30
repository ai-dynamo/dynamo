# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Retune is an extension of the planner core.

A retune replays recorded traffic through Dynamo's simulated frontend, router
and engines, so the core holds only its configuration schema and hosts its
controller. The package that implements retune registers itself here.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, Optional, Protocol

if TYPE_CHECKING:
    from dynamo.planner.config.planner_config import PlannerConfig
    from dynamo.planner.core.types import (
        RetuneInputs,
        RetuneTickResult,
        WorkerCapabilities,
        WorkerCounts,
    )
    from dynamo.planner.plugins.clock import Clock
    from dynamo.planner.plugins.orchestrator.engine_adapter import RetuneHooks


class RetuneControllerHandle(Protocol):
    """The part of a retune controller that the core calls."""

    def start(self, start_s: float, phase_s: Optional[float] = None) -> None:
        """Anchor the window schedule."""
        ...

    async def on_tick(
        self, now_s: float, worker_counts: Optional[WorkerCounts]
    ) -> RetuneTickResult:
        """Record state, harvest a finished sweep, launch a due window."""
        ...

    def drop_pending(self) -> None:
        """Abandon the running sweep without a decision."""
        ...

    def discard_planner_changes(self, changes: Mapping[str, Any]) -> None:
        """Forget ``changes`` of a decision that the host could not apply."""
        ...

    def close(self) -> None:
        ...


class RetuneExtension(Protocol):
    def validate_section(self, section: str, value: dict[str, Any]) -> None:
        """Check the syntax of ``retune.router`` or ``retune.planner``."""
        ...

    def validate(self, config: PlannerConfig) -> None:
        """Check ``config.retune`` against the rest of ``config``."""
        ...

    def build_controller(
        self,
        config: PlannerConfig,
        inputs: RetuneInputs,
        capabilities: WorkerCapabilities,
        clock: Clock,
        scale_interval_s: float,
        *,
        hooks: Optional[RetuneHooks] = None,
        generation: int = 0,
        executor: Optional[ThreadPoolExecutor] = None,
    ) -> RetuneControllerHandle:
        """The controller an engine runs. ``hooks``, ``generation`` and
        ``executor`` come from a live host; replay passes none of them."""
        ...


_load: Optional[Callable[[], RetuneExtension]] = None


def register_retune_extension(load: Callable[[], RetuneExtension]) -> None:
    """``load`` runs on every use, so that a planner without retune does not
    import the implementation."""

    global _load
    _load = load


def retune_extension() -> RetuneExtension:
    if _load is None:
        raise ValueError("planner.retune is not available in this installation")
    return _load()
