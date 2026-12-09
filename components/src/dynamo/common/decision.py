# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Discovery metadata for adapters that implement the canonical worker protocol.

Publish capabilities after the adapter initializes its executor and can handle
requests tagged with DECISION_WORKER_V1.
"""

from typing import Literal, NotRequired, TypedDict

DECISION_WORKER_V1 = "worker_canonical_decision_v1"
DECISION_READ_KWARGS = "worker_decision_read_kwargs"


class DecisionWorkerCapabilities(TypedDict):
    """Canonical decision execution capabilities advertised through discovery."""

    max_questions: int
    max_candidates: int
    question_types: list[Literal["Predicate", "Choice", "Score"]]
    measured_cache_reads: bool
    prompt_format_version: int
    supports_read_kwargs: NotRequired[bool]
