# SPDX-FileCopyrightText: Copyright (c) 2027 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End an SGLang request at a stop token that the engine was told to ignore."""

import base64
from collections.abc import AsyncIterator, Callable
from typing import Any


async def end_at_token_stop(
    stream: AsyncIterator[dict[str, Any]],
    stop_token_ids: set[int],
    min_tokens: int,
    abort: Callable[[str], None],
) -> AsyncIterator[dict[str, Any]]:
    """Make *stream* end as if SGLang itself had stopped after ``min_tokens``.

    A stop ID counts once ``min_tokens`` tokens precede it. SGLang collects routed
    experts and other metadata only when a request finishes, and does so for an
    aborted one too. The chunk with the stop is therefore held until the abort brings
    the last chunk, and both leave as one, cut at the stop.
    """
    generated: dict[int, int] = {}
    held: dict[int, tuple[dict[str, Any], int]] = {}
    async for chunk in stream:
        index = chunk.get("index") or 0
        meta_info = chunk["meta_info"]
        finish_reason = meta_info.get("finish_reason")
        if index not in held:
            token_ids = chunk.get("output_ids") or []
            before = generated.get(index, 0)
            generated[index] = before + len(token_ids)
            stop = next(
                (
                    position
                    for position in range(max(0, min_tokens - before), len(token_ids))
                    if token_ids[position] in stop_token_ids
                ),
                None,
            )
            if stop is None:
                yield chunk
                continue
            held[index] = (chunk, stop + 1)
            if not finish_reason:
                abort(meta_info["id"])
        if not finish_reason:
            continue
        # An abort with a status code is an engine error, not the one sent above.
        if finish_reason.get("status_code") is not None:
            yield chunk
            continue
        stop_chunk, kept = held[index]
        dropped = len(stop_chunk["output_ids"]) - kept
        yield _cut_at_stop(stop_chunk, chunk, kept, generated[index] - dropped)


def _cut_at_stop(
    stop_chunk: dict[str, Any], last_chunk: dict[str, Any], kept: int, total: int
) -> dict[str, Any]:
    """Join the first *kept* tokens of *stop_chunk* with the metadata of *last_chunk*.

    *total* is the number of output tokens up to the stop.
    """
    token_ids = stop_chunk["output_ids"][:kept]
    meta_info = dict(last_chunk["meta_info"])
    for key in ("output_token_logprobs", "output_top_logprobs"):
        if stop_chunk["meta_info"].get(key):
            meta_info[key] = stop_chunk["meta_info"][key][:kept]
            meta_info["output_token_logprobs_length"] = total
    # Reasoning is counted from the start of the output.
    if meta_info.get("reasoning_tokens"):
        meta_info["reasoning_tokens"] = min(meta_info["reasoning_tokens"], total)
    routed_experts = meta_info.get("routed_experts")
    if routed_experts:
        # One row for each prompt and output token except the last.
        before_output = meta_info["prompt_tokens"] - 1
        rows = base64.b64decode(routed_experts)
        row_size = len(rows) // (before_output + meta_info["completion_tokens"])
        rows = rows[: row_size * (before_output + total)]
        meta_info["routed_experts"] = base64.b64encode(rows).decode()
    meta_info["completion_tokens"] = total
    meta_info["finish_reason"] = {"type": "stop", "matched": token_ids[-1]}
    return {**last_chunk, "output_ids": token_ids, "meta_info": meta_info}
