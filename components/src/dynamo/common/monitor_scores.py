# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os

from dynamo.llm.exceptions import InvalidArgument


def monitor_scores_handle(
    rid: str, *, owner: str | None = None, required: bool, unsupported: str | None = None
) -> dict[str, str] | None:
    """Return the scorer owning this generation. Inline scores allow a missing owner."""
    if unsupported is None:
        owner = owner or os.environ.get("DYN_MONITOR_SCORES_OWNER")
        if owner:
            return {"owner": owner, "rid": rid}
        unsupported = "This worker has no configured monitor score owner"
    if required:
        raise InvalidArgument(unsupported)
    return None
