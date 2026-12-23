# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host resource failures during video decoding."""

from __future__ import annotations

import errno
import traceback


def is_host_resource_error(exc: BaseException) -> bool:
    """Recognize local memory and file descriptor exhaustion."""
    return isinstance(exc, MemoryError) or (
        isinstance(exc, OSError)
        and exc.errno in (errno.EMFILE, errno.ENFILE, errno.ENOMEM)
    )


def nvdec_error_for_retry(exc: Exception) -> Exception | None:
    """Keep the resource error without holding decoded frames during software retry."""
    if not is_host_resource_error(exc):
        return None
    traceback.clear_frames(exc.__traceback__)
    return exc


def raise_video_resource_error(
    exc: Exception, nvdec_error: Exception | None = None
) -> None:
    """Prefer a wrapped software resource failure to this clip's NVDEC failure."""
    # SGLang wraps decode failures as bad input. Bound the walk in case of cycles.
    cause: BaseException | None = exc
    for _ in range(8):
        if cause is None:
            break
        if is_host_resource_error(cause):
            if cause is exc:
                return
            raise cause from None
        if cause.__cause__ is not None or cause.__suppress_context__:
            cause = cause.__cause__
        else:
            cause = cause.__context__
    if nvdec_error is not None:
        raise nvdec_error from exc
