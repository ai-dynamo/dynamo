# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Request-envelope normalization shared by the Python router services."""

from collections.abc import Mapping
from typing import Any


def normalize_preprocessed_request(request: Mapping[str, Any]) -> dict[str, Any]:
    """Shallow-copy a PreprocessedRequest-shaped dict for ``KvRouter.generate_from_request``.

    Every supplied field is kept, so fields the router does not inspect (multimodal
    data, KV hints, agent context, ...) survive the hop. ``model`` defaults to
    ``"unknown"``, and a legacy top-level ``dp_rank`` becomes routing hints when the
    request carries none.
    """
    normalized = dict(request)
    normalized.setdefault("model", "unknown")
    # Legacy callers send a top-level dp_rank instead of routing hints.
    dp_rank = normalized.get("dp_rank")
    if normalized.get("routing") is None and dp_rank is not None:
        normalized["routing"] = {"dp_rank": dp_rank}
    return normalized
