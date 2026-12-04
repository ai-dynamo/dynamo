# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End the engine first-output NVTX range on the first raw engine chunk."""

from typing import Any, AsyncIterator, TypeVar

T = TypeVar("T")


class _FirstOutputStream(AsyncIterator[T]):
    __slots__ = ("_iterator", "_stages")

    def __init__(self, stream: AsyncIterator[T], stages: Any) -> None:
        self._iterator = aiter(stream)
        self._stages = stages

    def __aiter__(self) -> "_FirstOutputStream[T]":
        return self

    async def __anext__(self) -> T:
        item = await anext(self._iterator)
        if self._stages.first_output_pending:
            self._stages.first_output()
        return item

    async def aclose(self) -> None:
        aclose = getattr(self._iterator, "aclose", None)
        if aclose is not None:
            await aclose()


def observe_first_output(stream: AsyncIterator[T], stages: Any) -> AsyncIterator[T]:
    """Wrap ``stream`` so ``stages.first_output()`` runs when the engine yields.

    Response processing (filtering empty chunks, detokenizing, metadata upload)
    happens after this point, so it does not count as engine latency. Returns
    ``stream`` unchanged when no first-output range is open, including when
    NVTX is off.
    """
    if not stages.first_output_pending:
        return stream
    return _FirstOutputStream(stream, stages)
