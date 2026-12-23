# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check which response ``nvext`` fields a request opted into."""

from collections.abc import Mapping
from typing import Any


def nvext_extra_field_requested(
    request: Mapping[str, Any], field: str, *, include_preprocessed: bool
) -> bool:
    """Return whether ``field`` is listed in the request's ``nvext.extra_fields``.

    The raw OpenAI request carries ``nvext`` at the top level. The Rust
    preprocessor moves it to ``extra_args.nvext``; ``include_preprocessed``
    also accepts that location. It has no default so each caller states which
    request shapes it accepts.
    """
    sources = [request.get("nvext")]
    if include_preprocessed:
        extra_args = request.get("extra_args")
        if isinstance(extra_args, dict):
            sources.append(extra_args.get("nvext"))

    for source in sources:
        if not isinstance(source, dict):
            continue
        extra_fields = source.get("extra_fields")
        if isinstance(extra_fields, list) and field in extra_fields:
            return True
    return False
