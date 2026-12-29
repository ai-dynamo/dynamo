# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model-family settings for the shared Custom scenario catalog."""

from __future__ import annotations

import copy
import dataclasses
import json
import re
from pathlib import Path
from typing import Any

MODEL_PROFILE_PATH = Path(__file__).resolve().parent / "configs" / "model_profiles.json"
_PROFILE_NAME = re.compile(r"^[a-z0-9][a-z0-9_]*$")


@dataclasses.dataclass(frozen=True)
class ModelProfile:
    reasoning_mode: str
    enabled_request: dict[str, Any]
    disabled_request: dict[str, Any]
    disabled_expectation: bool | None
    accepts_template_controls: bool
    forbidden_output_fragments: tuple[str, ...]
    temperature: float | None


def load_model_profiles(path: Path = MODEL_PROFILE_PATH) -> dict[str, ModelProfile]:
    """Load and validate settings without defining a second scenario catalog."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or type(payload.get("schema_version")) is not int:
        raise ValueError(f"model profile schema_version must be 1 in {path}")
    if payload["schema_version"] != 1:
        raise ValueError(f"unsupported model profile schema_version in {path}")
    profiles = payload.get("profiles")
    if not isinstance(profiles, dict) or "generic" not in profiles:
        raise ValueError(f"model profiles must include a generic profile in {path}")

    required_fields = {field.name for field in dataclasses.fields(ModelProfile)}
    result: dict[str, ModelProfile] = {}
    for name, values in profiles.items():
        if not isinstance(name, str) or not _PROFILE_NAME.fullmatch(name):
            raise ValueError(f"invalid model profile name {name!r} in {path}")
        if not isinstance(values, dict) or set(values) != required_fields:
            raise ValueError(f"model profile {name} has invalid fields in {path}")
        if values["reasoning_mode"] not in ("switchable", "always_on"):
            raise ValueError(
                f"model profile {name} has invalid reasoning_mode in {path}"
            )
        for field in ("enabled_request", "disabled_request"):
            controls = values[field]
            if not isinstance(controls, dict):
                raise ValueError(
                    f"model profile {name} request controls must be objects in {path}"
                )
            if "chat_template_kwargs" in controls and not isinstance(
                controls["chat_template_kwargs"], dict
            ):
                raise ValueError(
                    f"model profile {name} chat_template_kwargs must be an object in {path}"
                )
        if (
            values["disabled_expectation"] is not None
            and type(values["disabled_expectation"]) is not bool
        ):
            raise ValueError(
                f"model profile {name} disabled_expectation must be boolean or null in {path}"
            )
        if type(values["accepts_template_controls"]) is not bool:
            raise ValueError(
                f"model profile {name} accepts_template_controls must be boolean in {path}"
            )
        fragments = values["forbidden_output_fragments"]
        if (
            not isinstance(fragments, list)
            or not all(isinstance(fragment, str) and fragment for fragment in fragments)
            or len(fragments) != len(set(fragments))
        ):
            raise ValueError(
                f"model profile {name} forbidden_output_fragments must be unique strings in {path}"
            )
        temperature = values["temperature"]
        if temperature is not None and (
            type(temperature) not in (int, float) or not 0 <= temperature <= 2
        ):
            raise ValueError(
                f"model profile {name} temperature must be between 0 and 2 or null in {path}"
            )
        result[name] = ModelProfile(
            **{
                **values,
                "forbidden_output_fragments": tuple(fragments),
                "temperature": None if temperature is None else float(temperature),
            }
        )
    return result


_MODEL_PROFILES = load_model_profiles()
CASE_PROFILES = tuple(_MODEL_PROFILES)
# Keep the public probe constant available for existing dashboard callers.
INLINE_CASE_PROFILES = CASE_PROFILES


def model_profile(profile: str) -> ModelProfile:
    """Return independent settings for a family, or generic catalog inspection."""

    if profile in ("auto", "all"):
        profile = "generic"
    try:
        return copy.deepcopy(_MODEL_PROFILES[profile])
    except KeyError as exc:
        raise ValueError(f"unknown model profile {profile!r}") from exc


def model_case_profile(model: str) -> str:
    normalized = model.lower().replace("_", "-")
    if "kimi-k3" in normalized:
        return "kimi_k3"
    if "kimi-k2" in normalized or "kimi-k25" in normalized or "kimi-k26" in normalized:
        return "kimi_k2"
    if "deepseek-v4" in normalized:
        return "deepseek_v4"
    if "gemma-4" in normalized or "gemma4" in normalized:
        return "gemma4"
    if "qwen3.6-27b" in normalized or "qwen3-6-27b" in normalized:
        return "qwen3_coder_xml"
    if (
        "qwen3.6" in normalized
        or "qwen3-6" in normalized
        or "qwen3-coder" in normalized
    ):
        return "qwen3_coder"
    if "qwen3.5" in normalized or "qwen3-5" in normalized:
        return "qwen3_5"
    if "glm-5.3" in normalized or "glm53" in normalized or "glm-53" in normalized:
        return "glm53"
    if "glm5" in normalized or "glm-5" in normalized or "glm-51" in normalized:
        return "glm5"
    if "glm47" in normalized or "glm-4.7" in normalized or "glm-47" in normalized:
        return "glm47"
    if "minimax-m3" in normalized:
        return "minimax_m3"
    if "minimax-m2" in normalized or "m2.7" in normalized:
        return "minimax_m2"
    if "gpt-oss" in normalized or "gptoss" in normalized:
        return "gpt_oss"
    if (
        "muse-glimmer" in normalized
        or "muse-spark" in normalized
        or normalized == "muse"
    ):
        return "muse_glimmer"
    return "generic"
