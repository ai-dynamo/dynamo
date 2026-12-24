# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Append-only token-id prefix sequence with O(1) membership lookups."""

from __future__ import annotations

import sys
from collections.abc import Iterator, Sequence
from itertools import islice
from typing import Any, overload


class TokenIdPrefix(Sequence[int]):
    """Immutable view of a prefix over a shared append-only token-id list.

    Extending from the current tip appends in place without copying the prefix,
    while older views retain their original length and O(1) membership view via
    a shared ``first_index`` map.
    """

    __slots__ = ("_tokens", "_first_index", "_counts", "_length")

    def __init__(
        self,
        tokens: Sequence[int] | None = None,
        *,
        _shared_tokens: list[int] | None = None,
        _first_index: dict[int, int] | None = None,
        _counts: dict[int, int] | None = None,
        _length: int | None = None,
    ) -> None:
        if _shared_tokens is not None:
            self._tokens = _shared_tokens
            self._first_index = _first_index if _first_index is not None else {}
            self._counts = _counts if _counts is not None else {}
            self._length = len(_shared_tokens) if _length is None else _length
            return

        backing = list(tokens) if tokens is not None else []
        first_index: dict[int, int] = {}
        counts: dict[int, int] = {}
        for idx, token_id in enumerate(backing):
            if token_id not in first_index:
                first_index[token_id] = idx
            counts[token_id] = counts.get(token_id, 0) + 1
        self._tokens = backing
        self._first_index = first_index
        self._counts = counts
        self._length = len(backing)

    def extend(self, delta: Sequence[int]) -> TokenIdPrefix:
        """Return a new prefix containing this view followed by ``delta``."""
        delta_len = len(delta)
        if delta_len == 0:
            return self
        tokens = self._tokens
        first_index = self._first_index
        counts = self._counts
        base = self._length
        if base == len(tokens):
            if delta_len == 1:
                token_id = delta[0]
                tokens.append(token_id)
                if token_id not in first_index:
                    first_index[token_id] = base
                counts[token_id] = counts.get(token_id, 0) + 1
            else:
                tokens.extend(delta)
                for offset, token_id in enumerate(delta):
                    if token_id not in first_index:
                        first_index[token_id] = base + offset
                    counts[token_id] = counts.get(token_id, 0) + 1
            return TokenIdPrefix(
                _shared_tokens=tokens,
                _first_index=first_index,
                _counts=counts,
                _length=base + delta_len,
            )
        # Defensive fork when extending an older non-tip snapshot.
        forked = tokens[:base]
        forked.extend(delta)
        return TokenIdPrefix(forked)

    def cleared(self) -> TokenIdPrefix:
        """Release the backing storage and reuse a view that holds no tokens."""
        # A zero-length snapshot can still share the backing list after extend().
        return TokenIdPrefix() if self._tokens else self

    def __len__(self) -> int:
        return self._length

    def __bool__(self) -> bool:
        return self._length != 0

    def __contains__(self, value: object) -> bool:
        if isinstance(value, int):
            idx = self._first_index.get(value)
            return idx is not None and idx < self._length
        try:
            idx = self._first_index[value]  # type: ignore[index]
        except (KeyError, TypeError):
            return False
        return idx < self._length

    @overload
    def __getitem__(self, index: int) -> int:
        ...

    @overload
    def __getitem__(self, index: slice) -> list[int]:
        ...

    def __getitem__(self, index: int | slice) -> int | list[int]:
        if isinstance(index, slice):
            start, stop, step = index.indices(self._length)
            if step > 0:
                return self._tokens[start:stop:step]
            if start <= stop:
                return []
            return self._tokens[start : (None if stop < 0 else stop) : step]
        if index < 0:
            index += self._length
        if index < 0 or index >= self._length:
            raise IndexError("token id prefix index out of range")
        return self._tokens[index]

    def __iter__(self) -> Iterator[int]:
        return islice(self._tokens, self._length)

    def __reversed__(self) -> Iterator[int]:
        tokens = self._tokens
        return (tokens[i] for i in range(self._length - 1, -1, -1))

    def index(self, value: Any, start: int = 0, stop: int = sys.maxsize) -> int:
        length = self._length
        if start < 0:
            start = max(length + start, 0)
        elif start > length:
            start = length
        if stop < 0:
            stop = max(length + stop, 0)
        elif stop > length:
            stop = length
        if start == 0:
            try:
                idx = self._first_index.get(value)
            except TypeError:
                idx = None
            if idx is None or idx >= stop:
                raise ValueError(f"{value!r} is not in token id prefix")
            return idx
        return self._tokens.index(value, start, stop)

    def count(self, value: Any) -> int:
        if isinstance(value, int):
            idx = self._first_index.get(value)
            if idx is None or idx >= self._length:
                return 0
            total = self._counts.get(value, 0)
        else:
            try:
                idx = self._first_index[value]  # type: ignore[index]
            except (KeyError, TypeError):
                return 0
            if idx >= self._length:
                return 0
            total = self._counts.get(value, 0)
        tokens = self._tokens
        total_len = len(tokens)
        if self._length == total_len:
            return total
        # Non-tip snapshot: scan whichever side is shorter without slicing.
        # For `previous_token_ids` right after `extend(delta)`, the tail has
        # length `len(delta)` (typically 1), so this runs in O(len(delta)) with
        # zero allocations.
        tail_len = total_len - self._length
        prefix_span = self._length - idx
        if tail_len <= prefix_span:
            tail_hits = 0
            for i in range(self._length, total_len):
                if tokens[i] == value:
                    tail_hits += 1
            return total - tail_hits
        hits = 0
        for i in range(idx, self._length):
            if tokens[i] == value:
                hits += 1
        return hits

    def __eq__(self, other: object) -> bool:
        if isinstance(other, TokenIdPrefix):
            if self._length != other._length:
                return False
            if self._tokens is other._tokens:
                return True
            return self._tokens[: self._length] == other._tokens[: other._length]
        if isinstance(other, list):
            if self._length != len(other):
                return False
            if self._length == len(self._tokens):
                return self._tokens == other
            return self._tokens[: self._length] == other
        return NotImplemented

    def __repr__(self) -> str:
        return repr(self._tokens[: self._length])
