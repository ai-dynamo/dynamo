#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Apply Dynamo request contracts to the custom parser qualification matrix."""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import sys
from pathlib import Path
from typing import Any, Iterable

RAW_REASONING_MARKERS = ("</think>", "<mm:think>", "</mm:think>")


def apply_request_contract(
    cases: Iterable[Any],
    contract: dict[str, Any],
    *,
    apply_reasoning_controls: bool = True,
) -> tuple[Any, ...]:
    enabled = contract.get("enabled", {})
    disabled = contract.get("disabled", {})
    if not isinstance(enabled, dict) or not isinstance(disabled, dict):
        raise ValueError("request contract enabled/disabled values must be objects")
    capabilities = contract.get("capabilities", [])
    provenance = contract.get("provenance", {})
    parser_configuration = contract.get("parser_configuration", {})
    schema_mode = contract.get("schema_mode")
    if not isinstance(capabilities, list) or not all(
        isinstance(value, str) for value in capabilities
    ):
        raise ValueError("request contract capabilities must be a string list")
    if not isinstance(provenance, dict):
        raise ValueError("request contract provenance must be an object")
    if not isinstance(parser_configuration, dict) or not all(
        isinstance(name, str) and isinstance(value, str)
        for name, value in parser_configuration.items()
    ):
        raise ValueError(
            "request contract parser_configuration must be a string mapping"
        )
    if schema_mode is not None and schema_mode not in ("auto", "strict", "off"):
        raise ValueError("request contract schema_mode must be auto, strict or off")
    if (
        not enabled
        and not disabled
        and not capabilities
        and not provenance
        and not parser_configuration
        and schema_mode is None
    ):
        return tuple(cases)
    result: list[Any] = []
    for case in cases:
        overrides = dict(getattr(case, "request_overrides", None) or {})
        current = overrides.get("chat_template_kwargs")
        current = dict(current) if isinstance(current, dict) else {}
        is_disabled = any(value is False for value in current.values())
        expected = disabled if is_disabled else enabled
        if apply_reasoning_controls and expected and not case.preserve_request_defaults:
            current.update(expected)
            overrides["chat_template_kwargs"] = current
        result.append(
            dataclasses.replace(
                case,
                request_overrides=overrides,
                available_capabilities=tuple(capabilities),
                runtime_provenance={
                    **provenance,
                    **(
                        {"parser_configuration": dict(parser_configuration)}
                        if parser_configuration
                        else {}
                    ),
                },
                schema_mode=case.schema_mode if schema_mode is None else schema_mode,
            )
        )
    return tuple(result)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--custom-root", type=Path, required=True)
    parser.add_argument("--request-contract-json", required=True)
    args, report_args = parser.parse_known_args(argv)
    if report_args[:1] == ["--"]:
        report_args = report_args[1:]
    contract = json.loads(args.request_contract_json)
    if not isinstance(contract, dict):
        raise ValueError("request contract must be an object")
    custom_root = args.custom_root.resolve()
    if not (custom_root / "tool_calling_static_report.py").exists():
        raise ValueError(f"custom tool-calling tests are missing: {custom_root}")
    sys.path.insert(0, str(custom_root))
    report = importlib.import_module("tool_calling_static_report")
    original_build_cases = report.probe.build_cases
    original_validate_result = report.probe.validate_result
    resolve_model_profile = getattr(report.probe, "model_profile", None)

    def contracted_build_cases(profile: str = "generic") -> tuple[Any, ...]:
        return apply_request_contract(
            original_build_cases(profile),
            contract,
            apply_reasoning_controls=(
                resolve_model_profile(profile).accepts_template_controls
                if resolve_model_profile is not None
                else True
            ),
        )

    def validate_with_reasoning_markers(case: Any, result: Any) -> tuple[Any, Any]:
        errors, warnings = original_validate_result(case, result)
        raw = json.dumps(result.raw_response, sort_keys=True, ensure_ascii=False)
        for marker in RAW_REASONING_MARKERS:
            marker_found = False
            if marker in (result.content or ""):
                marker_found = True
                errors.append(
                    report.probe.error(
                        "reasoning_marker_leaked_to_content",
                        f"content contains {marker!r}",
                    )
                )
            if marker in (result.reasoning_content or ""):
                marker_found = True
                errors.append(
                    report.probe.error(
                        "reasoning_marker_leaked_to_reasoning",
                        f"reasoning contains {marker!r}",
                    )
                )
            if not marker_found and marker in raw:
                errors.append(
                    report.probe.error(
                        "reasoning_marker_leaked_in_response",
                        f"response contains {marker!r}",
                    )
                )
        return errors, warnings

    report.probe.build_cases = contracted_build_cases
    report.probe.validate_result = validate_with_reasoning_markers
    original_argv = sys.argv
    try:
        sys.argv = [str(custom_root / "tool_calling_static_report.py"), *report_args]
        return int(report.main())
    finally:
        sys.argv = original_argv
        report.probe.build_cases = original_build_cases
        report.probe.validate_result = original_validate_result


if __name__ == "__main__":
    raise SystemExit(main())
