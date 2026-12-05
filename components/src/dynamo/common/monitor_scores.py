# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os

from dynamo.llm.exceptions import InvalidArgument


def monitor_scores_handle(rid: str, owner: str | None = None) -> dict[str, str]:
    """Identify this generation in the worker's configured score service."""
    owner = owner or os.environ.get("DYN_MONITOR_SCORES_OWNER")
    if not owner:
        raise InvalidArgument("This worker has no configured monitor score owner")
    return {"owner": owner, "rid": rid}
