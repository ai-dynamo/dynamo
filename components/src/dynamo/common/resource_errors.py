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
    # A failed frame conversion may have tried both DLPack and the CUDA interface.
    traceback.clear_frames(exc.__traceback__)
    other = exc.__cause__ if exc.__cause__ is not None else exc.__context__
    if other is not None:
        traceback.clear_frames(other.__traceback__)
    return exc


def _video_resource_error(exc: Exception) -> BaseException | None:
    """Find a resource failure wrapped by SGLang as bad input."""
    cause: BaseException | None = exc
    for _ in range(8):  # Bound the walk in case of cycles.
        if cause is None or is_host_resource_error(cause):
            return cause
        if cause.__cause__ is not None or cause.__suppress_context__:
            cause = cause.__cause__
        else:
            cause = cause.__context__
    return None


def raise_video_resource_error(
    exc: Exception, nvdec_error: Exception | None = None
) -> None:
    """Prefer a wrapped software resource failure to this clip's NVDEC failure."""
    error = _video_resource_error(exc)
    if error is exc:
        return  # The caller re-raises the original error.
    try:
        if error is not None:
            # Raising inside the handler would link the cause back to its wrapper.
            context = error.__context__
            try:
                raise error
            finally:
                error.__context__ = context
        if nvdec_error is not None:
            raise nvdec_error from exc
    finally:
        # A re-raised error's traceback includes this frame.
        del exc, error, nvdec_error
