# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Accept ``token_ids`` in every form the request plane can carry.

The frontend sends token ids as a sequence, or, with ``DYN_TOKEN_IDS_AS_BYTES``,
as one packed little-endian int32 buffer. Python handlers that need a
``list[int]`` call :func:`token_ids_to_list` at their entry point; handlers that
only need the prompt length call :func:`token_ids_len`; handlers that can consume
a buffer directly leave the value alone.

The frontend tokenizes a control token spelled in request text as ordinary
text, so it cannot open or close a chat turn. That holds only while the prompt
stays token ids. An engine that tokenizes the prompt's text again for a request
with media turns the spelling back into the control token; the
``control_tokens_gained_*`` functions let a worker find and refuse that.
"""

import array
import os
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, MutableMapping, Sequence
from typing import Any, Optional, TypeVar, cast, overload

_INT32 = "i" if array.array("i").itemsize == 4 else "l"
_RequestT = TypeVar("_RequestT", bound=Mapping[str, Any])


@overload
def token_ids_to_list(value: None) -> None:
    ...


@overload
def token_ids_to_list(value: Any) -> list[int]:
    ...


def token_ids_to_list(value: Any) -> Optional[list[int]]:
    if value is None or isinstance(value, list):
        return value
    if isinstance(value, (bytes, bytearray, memoryview)):
        buf = memoryview(value).cast("B")
        if buf.nbytes % 4:
            raise ValueError(
                f"packed token_ids byte length {buf.nbytes} is not a multiple of 4"
            )
        ids = array.array(_INT32)
        ids.frombytes(buf)
        if sys.byteorder != "little":
            ids.byteswap()
        return ids.tolist()
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return tolist()
    return list(value)


def token_ids_len(value: Any) -> int:
    if value is None:
        return 0
    if isinstance(value, (bytes, bytearray, memoryview)):
        return memoryview(value).nbytes // 4
    return len(value)


def normalize_request_token_ids(request: _RequestT) -> _RequestT:
    ids = request.get("token_ids")
    if ids is not None and not isinstance(ids, list):
        cast(MutableMapping[str, Any], request)["token_ids"] = token_ids_to_list(ids)
    return request


def gained_control_tokens_check_enabled() -> bool:
    """Whether this worker checks media prompts for gained control tokens.

    Reads ``DYN_REQUEST_CONTROL_TOKENS_AS_TEXT`` in the worker's environment,
    the variable that turns the frontend's handling off, by the frontend's
    rule: on unless set to ``0``, ``false``, ``off`` or ``no``. Unset, blank
    and unrecognized values stay on.
    """
    value = os.environ.get("DYN_REQUEST_CONTROL_TOKENS_AS_TEXT", "")
    return value.strip().lower() not in ("0", "false", "off", "no")


def hf_added_tokens(tokenizer: Any) -> Optional[Mapping]:
    """The tokenizer's Hugging Face added tokens by id, or None without such a mapping.

    A mistral-common tokenizer has none: depending on the wrapper around it,
    ``added_tokens_decoder`` is missing, a method, or raises. The
    ``control_tokens_gained_*`` functions report nothing for such a tokenizer,
    so a worker asks here first and says once that it does not compare.
    """
    try:
        added_tokens = getattr(tokenizer, "added_tokens_decoder", None)
    except NotImplementedError:
        return None
    return added_tokens if isinstance(added_tokens, Mapping) else None


def _token_text(added_token: Any) -> str:
    # fastokens' stand-in for tokenizers.AddedToken has no __str__.
    return getattr(added_token, "content", None) or str(added_token)


def _added_token_counts(token_ids: Iterable[int], added_tokens: Mapping) -> Counter:
    return Counter(t for t in token_ids if t in added_tokens)


def control_tokens_gained_by_retokenizing(
    tokenizer: Any, token_ids: Sequence[int], text: Optional[str] = None
) -> list[str]:
    """Control tokens that tokenizing the prompt's text again creates.

    For an engine known to tokenize ``text`` or, without it, to decode
    ``token_ids`` and tokenize the result. Returns each added token of the
    Hugging Face ``tokenizer`` that the text yields more often than
    ``token_ids`` holds it.
    """
    added_tokens = hf_added_tokens(tokenizer)
    if added_tokens is None:
        return []
    if text is None:
        text = tokenizer.decode(token_ids)
    gained = _added_token_counts(
        tokenizer.encode(text, add_special_tokens=False), added_tokens
    ) - _added_token_counts(token_ids, added_tokens)
    return sorted(_token_text(added_tokens[t]) for t in gained)


def control_tokens_gained_by_engine(
    tokenizer: Any, caller_ids: Sequence[int], engine_ids: Sequence[int]
) -> list[str]:
    """Control tokens an engine made from text that ``caller_ids`` held as text.

    For an engine that may or may not tokenize a media prompt again: compare
    the ids it built with the ids the caller sent. The engine's multimodal
    processor also adds tokens of its own around each media item, so a gained
    token counts only if tokenizing the caller's prompt again produces it too.

    An engine that kept the caller's ids only adds control tokens for its
    media, so every other token is still there, in order, and nothing came
    from text. A processor that also adds ordinary tokens (a video's
    timestamps) hides that: text that spells the media placeholder is then
    reported even when the engine kept the ids, because the placeholder's
    expansion and a placeholder made from text cannot be told apart by
    counting.

    An engine that also shortens the prompt hides a gain the other way: a
    control token it cut from the prompt's end cancels one of the same kind
    made from text (SGLang with ``--allow-auto-truncate``).
    """
    added_tokens = hf_added_tokens(tokenizer)
    if added_tokens is None:
        return []
    gained = _added_token_counts(engine_ids, added_tokens) - _added_token_counts(
        caller_ids, added_tokens
    )
    if not gained:
        return []
    # Tokenizing again takes the pieces of a spelled control token away.
    if [t for t in engine_ids if t not in added_tokens] == [
        t for t in caller_ids if t not in added_tokens
    ]:
        return []
    from_text = control_tokens_gained_by_retokenizing(tokenizer, caller_ids)
    return sorted(
        {_token_text(added_tokens[t]) for t in gained}.intersection(from_text)
    )


def gained_control_tokens_message(engine: str, tokens: Sequence[str]) -> str:
    """The client-facing reason for refusing a prompt that gained ``tokens``."""
    return (
        f"Request text spells control tokens of this model ({', '.join(tokens)}). "
        f"{engine} tokenizes the prompt again for this request's media, which "
        "turns them into control tokens. Remove them from the text or send the "
        "request without media."
    )
