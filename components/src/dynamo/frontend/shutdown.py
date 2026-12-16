# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import logging
import signal
from typing import Protocol

logger = logging.getLogger(__name__)


class ShutdownRuntime(Protocol):
    """Runtime controls used by the frontend's signal handlers."""

    def shutdown(self) -> None:
        """Start the graceful shutdown sequence."""
        ...

    def force_shutdown(self) -> None:
        """Interrupt the propagation and drain waits after a second signal."""
        ...


def install_signal_handlers(
    loop: asyncio.AbstractEventLoop,
    runtime: ShutdownRuntime,
) -> None:
    """Start a graceful shutdown on the first SIGTERM or SIGINT.

    A second signal forces shutdown once, regardless of which signal arrives.
    """
    shutdown_requested = False
    force_stop_requested = False

    def signal_handler() -> None:
        nonlocal force_stop_requested, shutdown_requested
        if not shutdown_requested:
            shutdown_requested = True
            runtime.shutdown()
            return

        if not force_stop_requested:
            force_stop_requested = True
            logger.warning("Repeated shutdown signal; forcing runtime shutdown")
            runtime.force_shutdown()
            return

        logger.info("Shutdown already requested; ignoring repeated signal")

    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, signal_handler)
