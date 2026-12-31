# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""AISimulate config helpers for the runtime bindings."""

from __future__ import annotations

import contextlib
import os
from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from aisim_core.sdk import ForwardPassPerfModelConfig


def config_to_dict(config: ForwardPassPerfModelConfig) -> dict[str, Any]:
    """Validate explicit roots while preserving ordered default-root entries."""
    payload = config.to_dict(resolve_systems_paths=False)
    roots = []
    require_directory = (
        not isinstance(config.estimator_config, Mapping)
        or config.estimator_config.get("state_snapshot") is None
    )
    for entry in config.systems_paths:
        if not isinstance(entry, str) or not entry.strip():
            raise ValueError("systems_paths entries must be nonempty strings")
        if entry.lower() == "default":
            path = "default"
        else:
            path = os.path.abspath(os.path.expanduser(entry))
            if require_directory and not os.path.isdir(path):
                raise ValueError(
                    f"forward-pass systems path is not a directory: {path}"
                )
        roots.append(path)
    payload["systems_paths"] = roots
    return payload


def op_data_errors() -> tuple[type[Exception], ...]:
    """Fetch and transport failures that can make operation data unavailable."""
    from importlib import import_module

    from aisim_core.data.fetch import DataFetchError

    errors = [DataFetchError]
    for module_name in ("httpx", "httpx2"):
        try:
            module = import_module(module_name)
        except ImportError:
            continue
        errors.append(module.TransportError)
    return tuple(errors)


def _has_dataset_pin() -> bool:
    return bool(os.environ.get("AISIM_DATASET") or os.environ.get("AISIM_DATA_LOCAL"))


def _has_op_latency_pin() -> bool:
    return bool(
        os.environ.get("AISIM_OP_LATENCY_DATASET")
        or os.environ.get("AISIM_OP_LATENCY_LOCAL")
    )


def resolve_config_systems_paths(config: Mapping[str, Any]) -> dict[str, Any]:
    """Apply dataset pins before resolving any remaining native default roots."""
    if _has_dataset_pin():
        # Native callers bypass the SDK's best_available, which verifies the pin
        # and can replace both the roots and the backend version. Snapshots own
        # their inputs and the loader's readiness check must not recurse.
        from aisim_core.data.ensure import ensure_data, ensuring, pin_from_environment

        estimator = config.get("estimator_config")
        if not ensuring() and not (
            isinstance(estimator, Mapping)
            and estimator.get("state_snapshot") is not None
        ):
            config = ensure_data(config, pin_from_environment()).config

    roots = config.get("systems_paths", ())
    if not any(
        isinstance(entry, str) and entry.lower() == "default" for entry in roots
    ):
        return config if isinstance(config, dict) else dict(config)
    from aisim_core.sdk import ForwardPassPerfModelConfig

    request = ForwardPassPerfModelConfig(**config)
    resolved = []
    missing_default = None
    for entry in roots:
        try:
            single_root = replace(request, systems_paths=(entry,))
            payload = (
                single_root.to_dict()
                if isinstance(entry, str) and entry.lower() == "default"
                else config_to_dict(single_root)
            )
            resolved.extend(payload["systems_paths"])
        except op_data_errors() as error:
            if (
                not isinstance(entry, str)
                or entry.lower() != "default"
                or _has_op_latency_pin()
            ):
                raise
            missing_default = error
    if not resolved and missing_default is not None:
        raise missing_default
    return {
        **request.to_dict(resolve_systems_paths=False),
        "systems_paths": list(dict.fromkeys(resolved)),
    }


def estimate_canonical_num_gpu_blocks(
    config, *, resolved: bool = False, **scheduler_options
) -> int:
    """Estimate capacity from the exact resolved canonical estimator identity.

    Pass ``resolved=True`` when ``config`` already came from
    ``resolve_config_systems_paths`` so a replay verifies its dataset once.
    """
    from aisim.capacity import materialize_aic_num_gpu_blocks
    from aisim_core.sdk import ForwardPassPerfModelConfig

    payload = (
        config_to_dict(config)
        if isinstance(config, ForwardPassPerfModelConfig)
        else config.to_dict()
        if hasattr(config, "to_dict")
        else dict(config)
    )
    prepared: contextlib.AbstractContextManager[None] = contextlib.nullcontext()
    if not resolved:
        payload = resolve_config_systems_paths(payload)
    elif _has_dataset_pin():
        # The lowering builds its model through best_available, which verifies
        # the environment pin again unless the config is marked as prepared.
        # Without that pin, best_available still applies the saved source.
        from aisim_core.data.ensure import _guard

        prepared = _guard()
    payload.setdefault("estimation_mode", "auto")
    payload.setdefault("fallback_policy", "deny")
    with prepared:
        lowered = materialize_aic_num_gpu_blocks(
            {
                **{
                    name: value
                    for name, value in scheduler_options.items()
                    if value is not None
                },
                "timing_model": {
                    "type": "external",
                    "provider": "aic",
                    "config": payload,
                },
            }
        )
    return int(lowered["num_gpu_blocks"])
