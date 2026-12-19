# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Mapping
from typing import Any

SAMPLING_OPTION_FIELDS = (
    "presence_penalty",
    "frequency_penalty",
    "repetition_penalty",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "logit_bias",
)


def sampling_option_params(values: Mapping[str, Any]) -> dict[str, Any]:
    """Extract sampling options that SGLang accepts as sampling params."""
    params = {
        field: value
        for field in SAMPLING_OPTION_FIELDS
        if (value := values.get(field)) is not None
    }
    # The msgpack request plane delivers logit_bias with int keys, and SGLang's
    # msgpack IPC (SGLANG_USE_PICKLE_IPC=false) rejects anything but str keys.
    if params.get("logit_bias"):
        params["logit_bias"] = {
            str(token_id): bias for token_id, bias in params["logit_bias"].items()
        }
    if values.get("seed") is not None:
        params["sampling_seed"] = values.get("seed")
    if (enabled := values.get("watermarking")) is not None:
        params["watermark"] = {"enabled": enabled}
    return params


def request_cache_salt(request: Mapping[str, Any]) -> str | None:
    """Return the first non-empty cache salt, preferring resolved routing hints."""
    extra_args = request.get("extra_args") or {}
    for source in (
        request.get("routing"),
        extra_args.get("nvext") if isinstance(extra_args, Mapping) else None,
        request.get("nvext"),
        request,
    ):
        if isinstance(source, Mapping):
            salt = source.get("cache_salt")
            if salt:
                return salt
    return None
