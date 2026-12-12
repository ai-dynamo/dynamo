# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pool Relay CLI bootstrap with early signal handling for container PID 1."""

import logging
import signal
from types import FrameType
from typing import Any

logger = logging.getLogger(__name__)

_SHUTDOWN_SIGNALS: tuple[signal.Signals, ...] = (signal.SIGTERM, signal.SIGINT)


class _EarlySignalGuard:
    """Catch shutdown signals before native imports and DistributedRuntime init."""

    def __init__(self) -> None:
        self.received: signal.Signals | None = None
        self._previous: dict[signal.Signals, Any] = {}

    def _on_signal(self, signum: int, _frame: FrameType | None) -> None:
        if self.received is None:
            self.received = signal.Signals(signum)

    def __enter__(self) -> "_EarlySignalGuard":
        for sig in _SHUTDOWN_SIGNALS:
            try:
                self._previous[sig] = signal.signal(sig, self._on_signal)
            except (OSError, RuntimeError, ValueError) as exc:
                logger.warning(
                    "Cannot install early Pool Relay %s handler: %s", sig.name, exc
                )
        return self

    def __exit__(self, *_exc: object) -> None:
        for sig, previous in self._previous.items():
            try:
                signal.signal(sig, previous)
            except (OSError, RuntimeError, ValueError) as exc:
                logger.warning(
                    "Cannot restore Pool Relay %s handler: %s", sig.name, exc
                )


def main() -> None:
    with _EarlySignalGuard() as early_signals:
        if early_signals.received is not None:
            return
        from . import worker as relay_worker

        if early_signals.received is not None:
            relay_worker.logger.info(
                "Received %s before Pool Relay startup; exiting",
                early_signals.received.name,
            )
            return
        relay_worker.run(early_signals=early_signals)


if __name__ == "__main__":
    main()
