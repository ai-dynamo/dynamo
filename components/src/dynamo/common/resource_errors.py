# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host resource failures during video decoding."""

from __future__ import annotations

import errno


def is_host_resource_error(exc: BaseException) -> bool:
    """Recognize local memory and file descriptor exhaustion."""
    return isinstance(exc, MemoryError) or (
        isinstance(exc, OSError)
        and exc.errno in (errno.EMFILE, errno.ENFILE, errno.ENOMEM)
    )
