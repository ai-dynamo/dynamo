# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""YAML/JSON loading and serialization helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from global_router_gym.schema import EvalReport, ExecutionTarget, ScenarioSpec


def _read_mapping(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a top-level mapping")
    return data


def load_scenario(path: str | Path) -> ScenarioSpec:
    """Load and parse a ScenarioSpec from YAML or JSON."""
    resolved = Path(path)
    return ScenarioSpec.model_validate(_read_mapping(resolved))


def load_execution_target(path: str | Path) -> ExecutionTarget:
    """Load and parse an ExecutionTarget from YAML or JSON."""
    resolved = Path(path)
    return ExecutionTarget.model_validate(_read_mapping(resolved))


def dump_eval_report(report: EvalReport, path: str | Path) -> Path:
    """Persist an EvalReport as pretty-printed JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return out
