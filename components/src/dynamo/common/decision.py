# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared decision-worker contract metadata."""

from typing import Literal, TypedDict

DECISION_WORKER_V1 = "worker_canonical_decision_v1"


class DecisionWorkerCapabilities(TypedDict):
    """Canonical decision execution capabilities advertised through discovery."""

    max_questions: int
    max_candidates: int
    question_types: list[Literal["Predicate", "Choice", "Score"]]
    measured_cache_reads: bool
    prompt_format_version: int
