# SPDX-FileCopyrightText: Copyright (c) 2026-2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Corrections and truncation for tokenized frontend prompts."""

from typing import Any

from .utils import PreprocessError


def apply_kimi_k3_tool_result_indices(
    tokenizer: Any,
    token_ids: list[int],
    result_indices: list[list[int]],
    *,
    result_count: int,
) -> list[int]:
    """Replace K3 tool-result indices with their calls' 1-based indices."""
    open_id, sep_id = tokenizer.convert_tokens_to_ids(["<|open|>", "<|sep|>"])
    tool_header = [
        token
        for piece in ("message", " role", '="', "tool", '"')
        for token in tokenizer.encode(piece)
    ]
    index_key = tokenizer.encode(" index") + tokenizer.encode('="')
    quote = tokenizer.encode('"')
    corrections = {int(ordinal): int(index) for ordinal, index in result_indices}

    updated: list[int] = []
    copied = 0
    ordinal = 0
    start = None
    for position, token in enumerate(token_ids):
        if token == open_id:
            start = position + 1
            continue
        if token != sep_id or start is None:
            continue
        header_start, start = start, None
        if token_ids[header_start : header_start + len(tool_header)] != tool_header:
            continue
        index = corrections.get(ordinal)
        ordinal += 1
        if index is None:
            continue
        # The encoder escapes quotes in the tool name, so the last ` index="`
        # in the header is the index attribute.
        value_end = position - len(quote)
        value_start = next(
            (
                key + len(index_key)
                for key in range(value_end - len(index_key), header_start - 1, -1)
                if token_ids[key : key + len(index_key)] == index_key
            ),
            None,
        )
        if (
            value_start is None
            or value_end <= value_start
            or token_ids[value_end:position] != quote
        ):
            raise PreprocessError("positional tool result is missing its index")
        updated.extend(token_ids[copied:value_start])
        updated.extend(tokenizer.encode(str(index)))
        copied = value_end
    if ordinal != result_count:
        raise PreprocessError(
            "positional prompt rendered an unexpected number of tool results"
        )
    updated.extend(token_ids[copied:])
    return updated


def truncate_prompt_token_ids(
    tokenizer: Any, prompt_token_ids: list[int], template_kwargs: dict[str, Any]
) -> list[int]:
    """Apply ``truncation``/``max_length`` as ``tokenizer.__call__`` would."""
    truncation = template_kwargs.get("truncation")
    if truncation not in (True, "longest_first", "only_first"):
        return prompt_token_ids
    limit = template_kwargs.get("max_length")
    if limit is None:
        limit = getattr(tokenizer, "model_max_length", None)
    if limit is None or len(prompt_token_ids) <= limit:
        return prompt_token_ids
    if limit == 0:
        return []
    if getattr(tokenizer, "truncation_side", "right") == "left":
        return prompt_token_ids[-limit:]
    return prompt_token_ids[:limit]
