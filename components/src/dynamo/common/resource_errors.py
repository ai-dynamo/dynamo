# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host resource failures shared by media fetch and decode paths."""

from __future__ import annotations

import errno
import socket
import sys


def is_host_resource_error(exc: BaseException) -> bool:
    """Recognize local memory and file descriptor exhaustion."""
    if isinstance(exc, MemoryError):
        return True
    if not isinstance(exc, OSError):
        # Avoid importing the optional aiodns resolver in other media workers.
        dns = sys.modules.get("aiodns.error")
        return (
            dns is not None
            and isinstance(exc, dns.DNSError)
            and exc.args[:1] == (dns.ARES_ENOMEM,)
        )
    return exc.errno in (errno.EMFILE, errno.ENFILE, errno.ENOMEM) or (
        isinstance(exc, socket.gaierror) and exc.errno == socket.EAI_MEMORY
    )


def find_host_resource_error(exc: BaseException) -> BaseException | None:
    """Find the nearest host error in a wrapper's visible exception chain."""
    # Bound the walk even if a third-party wrapper creates a cycle.
    for _ in range(8):
        if is_host_resource_error(exc):
            return exc
        cause = exc.__cause__
        if cause is None and not exc.__suppress_context__:
            cause = exc.__context__
        if cause is None:
            break
        exc = cause
    return None
