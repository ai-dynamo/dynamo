# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import sys
from argparse import Namespace
from typing import Any

import yaml

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


def load_hicache_extra_config(raw: str | dict | None) -> dict[str, Any]:
    """Read the inline or file-backed options accepted by SGLang HiCache."""
    if raw is None:
        return {}
    if isinstance(raw, str):
        raw = raw.strip()
        if not raw:
            return {}
        if raw.startswith("@"):
            path = raw[1:]
            ext = os.path.splitext(path)[1].lower()
            if ext == ".toml":
                with open(path, "rb") as f:
                    raw = tomllib.load(f)
            elif ext in (".json", ".yaml", ".yml"):
                with open(path, encoding="utf-8") as f:
                    raw = json.load(f) if ext == ".json" else yaml.safe_load(f)
            else:
                raise ValueError(f"unsupported config file {path!r} (format {ext!r})")
        else:
            raw = json.loads(raw)
    if not isinstance(raw, dict):
        raise ValueError("HiCache storage options must be a JSON object")
    return dict(raw)


def apply_monitor_cache_owner(args: Namespace, owner: str | None) -> None:
    """Keep Mooncake KV in the same namespace as its activation score history."""
    if not owner or not getattr(args, "activation_monitor_sidecar_probes", None):
        return
    linker = (
        getattr(args, "enable_unified_cache_external_linker", False)
        and getattr(args, "unified_cache_external_linker_backend", None) == "mooncake"
    )
    if not linker and getattr(args, "hicache_storage_backend", None) != "mooncake":
        return
    options = (
        getattr(args, "unified_cache_external_linker_config", None) if linker else None
    )
    if options is None:
        options = load_hicache_extra_config(args.hicache_storage_backend_extra_config)
    if options.get("extra_backend_tag") not in (None, owner):
        raise ValueError(
            "Mooncake extra_backend_tag must match the monitor score owner"
        )
    tagged = {**options, "extra_backend_tag": owner}
    if linker and hasattr(args, "unified_cache_external_linker_config"):
        args.unified_cache_external_linker_config = tagged
    else:
        args.hicache_storage_backend_extra_config = json.dumps(tagged)
