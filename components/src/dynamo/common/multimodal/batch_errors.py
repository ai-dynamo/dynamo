# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Retain source ancestry when parallel media loads must report one failure."""

from collections.abc import Sequence

from dynamo.common.http import HttpError


def make_media_batch_error(
    message: str, failures: Sequence[BaseException]
) -> Exception:
    """Keep bounded batch provenance without changing the selected error or status."""
    # The first cause may be a decode failure; later fetch diagnostics still
    # need their known ancestry when the frontend inspects the aggregate.
    error: Exception
    if any(isinstance(failure, HttpError) for failure in failures):
        error = HttpError(message)
    else:
        error = Exception(message)
    # None records incomplete provenance; never silently drop later failures.
    setattr(
        error,
        "_dynamo_error_sources",
        tuple(failures) if len(failures) <= 16 else None,
    )
    return error
