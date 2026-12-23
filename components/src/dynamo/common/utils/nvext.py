# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Iterator, Mapping
from typing import Any


def iter_nvext_sources(
    request: Mapping[str, Any], *, include_preprocessed: bool
) -> Iterator[dict[str, Any]]:
    """Yield ``nvext`` dictionaries, with the raw request before preprocessing."""
    nvext = request.get("nvext")
    if isinstance(nvext, dict):
        yield nvext
    if include_preprocessed:
        extra_args = request.get("extra_args")
        if isinstance(extra_args, dict):
            nvext = extra_args.get("nvext")
            if isinstance(nvext, dict):
                yield nvext


def nvext_extra_field_requested(
    request: Mapping[str, Any], field: str, *, include_preprocessed: bool
) -> bool:
    """Return whether ``field`` is listed in the request's ``nvext.extra_fields``.

    The raw OpenAI request carries ``nvext`` at the top level. The Rust
    preprocessor moves it to ``extra_args.nvext``; ``include_preprocessed``
    also accepts that location. It has no default so each caller states which
    request shapes it accepts.
    """
    for source in iter_nvext_sources(
        request, include_preprocessed=include_preprocessed
    ):
        extra_fields = source.get("extra_fields")
        if isinstance(extra_fields, list) and field in extra_fields:
            return True
    return False
