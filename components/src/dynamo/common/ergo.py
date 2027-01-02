# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ergo checkpoint declarations shared by the SGLang frontend and workers."""

import json
from pathlib import Path
from typing import Any


def declares_ergo(hf_config: Any, tokenizer_path: str | None) -> bool:
    """Identify native framing from loaded metadata or a local tokenizer path.

    Repository IDs are not resolved here; callers own checkpoint loading.
    """
    architectures = getattr(hf_config, "architectures", None)
    if (
        getattr(hf_config, "model_type", None) == "ergo"
        or (
            isinstance(architectures, (list, tuple))
            and "ErgoForCausalLM" in architectures
        )
        or getattr(hf_config, "tokenizer_class", None) == "ErgoTokenizer"
    ):
        return True
    if not tokenizer_path:
        return False
    try:
        with (Path(tokenizer_path) / "tokenizer_config.json").open(
            encoding="utf-8"
        ) as f:
            config = json.load(f)
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False
    return isinstance(config, dict) and config.get("tokenizer_class") == "ErgoTokenizer"
