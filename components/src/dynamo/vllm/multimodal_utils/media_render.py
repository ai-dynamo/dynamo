# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render media through a vllm-rs render server beside the worker.

Some models' media processing lives only in vLLM's Rust frontend, and their
Python processor refuses every media request. With ``--media-render-url`` the
aggregated worker posts each media item to ``vllm-rs render``, puts the item's
rendered placeholder run where the frontend's token ids hold its placeholder,
and submits vLLM's pre-rendered multimodal input.
"""

from __future__ import annotations

import asyncio
import collections
import dataclasses
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Optional

import aiohttp
import torch
from vllm.inputs import mm_input
from vllm.multimodal.inputs import (
    MultiModalKwargsItem,
    MultiModalKwargsItems,
    PlaceholderRange,
)

from dynamo.common.http.url_validator import (
    UrlValidationError,
    UrlValidationPolicy,
    check_remote_url_allowed,
)
from dynamo.common.multimodal.image_loader import URL_VARIANT_KEY
from dynamo.llm.exceptions import InvalidArgument

from .request_processor import get_mm_processor_kwargs

logger = logging.getLogger(__name__)

RENDER_PATH = "/v1/chat/completions/render"
# Dynamo's multi_modal_data keys and the vLLM modality of each.
MEDIA_MODALITIES = {"image_url": "image", "video_url": "video"}
# Rendered runs kept by client UUID, for later items that carry only the UUID.
UUID_RUNS = 1024


@dataclass(frozen=True)
class MediaItem:
    """One media item of a request, in the frontend's order for its modality."""

    modality: str
    url: Optional[str]
    uuid: Optional[str]


@dataclass(frozen=True)
class RenderedItem:
    """One media item as the render server expanded and processed it."""

    tokens: list[int]
    is_embed: Optional[list[bool]]
    identifier: str
    # None for an item whose tensors the engine has cached under its UUID.
    kwargs: Optional[MultiModalKwargsItem]


def placeholder_token_ids(hf_config: Any) -> dict[str, int]:
    """Return the token that stands for one item of each modality in a prompt.

    Raises:
        ValueError: The config names no such token, or one token for two
            modalities.
    """
    tokens: dict[str, int] = {}
    for modality in MEDIA_MODALITIES.values():
        token = getattr(hf_config, f"{modality}_token_id", None)
        if token is not None:
            tokens[modality] = int(token)
    if not tokens:
        raise ValueError(
            "--media-render-url needs a model config with image_token_id or "
            "video_token_id"
        )
    if len(set(tokens.values())) != len(tokens):
        raise ValueError("--media-render-url needs a distinct token per modality")
    return tokens


def media_items(
    multi_modal_data: Mapping[str, Sequence[Any]],
    mm_uuids: Optional[Mapping[str, Sequence[Optional[str]]]],
) -> list[MediaItem]:
    """List a request's media items with their URLs and cache identities."""
    items = []
    for key, values in multi_modal_data.items():
        modality = MEDIA_MODALITIES.get(key)
        if modality is None:
            raise InvalidArgument(f"{key} input is not supported by this worker")
        uuids = list((mm_uuids or {}).get(modality) or [])
        uuids += [None] * (len(values) - len(uuids))
        for value, uuid in zip(values, uuids):
            url = value if isinstance(value, str) else value.get(URL_VARIANT_KEY)
            items.append(MediaItem(modality, url, uuid))
    return items


def parse_rendered_item(payload: bytes, modality: str) -> RenderedItem:
    """Read the one media item of a chat render response.

    Raises:
        RuntimeError: The response carries no features for the item.
    """
    # The Generate API's serde is only needed where a render server is set.
    from vllm.entrypoints.scale_out.token_in_token_out.mm_serde import (
        decode_mm_kwargs_item,
    )

    rendered = json.loads(payload)
    try:
        features = rendered["features"]
        (placeholder,) = features["mm_placeholders"][modality]
        (identifier,) = features["mm_hashes"][modality]
        (kwargs_data,) = features["kwargs_data"][modality]
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(
            f"the media render response has no {modality} features"
        ) from exc
    start = placeholder["offset"]
    return RenderedItem(
        tokens=rendered["token_ids"][start : start + placeholder["length"]],
        is_embed=placeholder.get("is_embed"),
        identifier=identifier,
        kwargs=decode_mm_kwargs_item(kwargs_data),
    )


def splice_rendered_items(
    token_ids: Sequence[int],
    items: Sequence[MediaItem],
    rendered: Sequence[RenderedItem],
    placeholder_tokens: Mapping[str, int],
) -> Any:
    """Replace each item's placeholder token with its rendered run.

    Raises:
        InvalidArgument: The model takes no such modality, or the prompt holds
            a different number of placeholders than the request has items.
    """
    pending: dict[int, collections.deque] = {}
    for item, result in zip(items, rendered, strict=True):
        token = placeholder_tokens.get(item.modality)
        if token is None:
            raise InvalidArgument(f"this model takes no {item.modality} input")
        pending.setdefault(token, collections.deque()).append((item, result))

    prompt: list[int] = []
    mm_hashes = collections.defaultdict(list)
    mm_kwargs = collections.defaultdict(list)
    mm_placeholders = collections.defaultdict(list)
    for token in token_ids:
        queue = pending.get(token)
        if queue is None:
            prompt.append(token)
            continue
        if not queue:
            raise InvalidArgument("the prompt has more media placeholders than items")
        item, result = queue.popleft()
        is_embed = None if result.is_embed is None else torch.tensor(result.is_embed)
        mm_placeholders[item.modality].append(
            PlaceholderRange(
                offset=len(prompt), length=len(result.tokens), is_embed=is_embed
            )
        )
        mm_hashes[item.modality].append(item.uuid or result.identifier)
        mm_kwargs[item.modality].append(result.kwargs)
        prompt.extend(result.tokens)
    if any(pending.values()):
        raise InvalidArgument("the prompt has fewer media placeholders than items")
    return mm_input(
        prompt_token_ids=prompt,
        mm_kwargs=MultiModalKwargsItems(mm_kwargs),
        mm_hashes=dict(mm_hashes),
        mm_placeholders=dict(mm_placeholders),
    )


class MediaRenderClient:
    """Pre-renders a request's media through a vllm-rs render server."""

    def __init__(
        self,
        url: str,
        placeholder_tokens: Mapping[str, int],
        reuse_uuid_runs: bool,
    ) -> None:
        """Bind the server and the model's placeholder tokens.

        Args:
            url: The render server's base URL.
            placeholder_tokens: The prompt token of one item, by modality.
            reuse_uuid_runs: Whether the engine resolves an item sent without
                tensors from its own cache; without that, an item that
                carries only a UUID is refused.
        """
        self.url = url.rstrip("/") + RENDER_PATH
        self.placeholder_tokens = dict(placeholder_tokens)
        self.reuse_uuid_runs = reuse_uuid_runs
        self.url_policy = UrlValidationPolicy.from_env()
        # Items by (modality, source): url, uuid (a URL with a client UUID),
        # uuid_only (a UUID alone, reused) or uuid_only_refused.
        self.item_counts: collections.Counter[tuple[str, str]] = collections.Counter()
        self._uuid_runs: collections.OrderedDict[
            tuple[str, str], RenderedItem
        ] = collections.OrderedDict()

    async def render(
        self,
        request: dict[str, Any],
        mm_uuids: Optional[Mapping[str, Sequence[Optional[str]]]],
    ) -> Any:
        """Return the request's pre-rendered engine input.

        An item with only a client UUID reuses the run this worker rendered for
        that UUID and is sent without tensors; the engine supplies them from
        its cache, and ends the request with an error if it no longer holds
        them.

        Args:
            request: The worker request, with ``token_ids`` and
                ``multi_modal_data``.
            mm_uuids: The client's or frontend's item identities by modality;
                items without one keep the render server's content hash.

        Raises:
            InvalidArgument: The request sets processor or media IO kwargs, a
                URL breaks the worker's media URL policy, an item without media
                has a UUID this worker cannot reuse, the render server refused
                an item, or the prompt does not match the items.
            RuntimeError: The render server failed or could not be reached.
        """
        if get_mm_processor_kwargs(request) or request.get("media_io_kwargs"):
            raise InvalidArgument(
                "mm_processor_kwargs and media_io_kwargs are not supported "
                "with a media render server"
            )
        items = media_items(request["multi_modal_data"], mm_uuids)
        client_uuids = request.get("multi_modal_uuids") is not None
        cached: dict[int, RenderedItem] = {}
        for index, item in enumerate(items):
            if item.url is not None:
                try:
                    check_remote_url_allowed(item.url, self.url_policy)
                except UrlValidationError as exc:
                    raise InvalidArgument(str(exc)) from exc
                source = "uuid" if client_uuids and item.uuid else "url"
            else:
                run = self._reusable_run(item)
                source = "uuid_only_refused" if run is None else "uuid_only"
                if run is not None:
                    cached[index] = run
            self.item_counts[item.modality, source] += 1
            if source == "uuid_only_refused":
                raise InvalidArgument(
                    f"a {item.modality} item without media needs a UUID this "
                    "worker has rendered, and an engine multimodal cache"
                )
        async with aiohttp.ClientSession() as session:
            fresh = await asyncio.gather(
                *(
                    self._render_item(session, item)
                    for index, item in enumerate(items)
                    if index not in cached
                )
            )
        fresh_items = iter(fresh)
        rendered = [
            cached[index] if index in cached else next(fresh_items)
            for index in range(len(items))
        ]
        engine_input = splice_rendered_items(
            request["token_ids"], items, rendered, self.placeholder_tokens
        )
        if client_uuids and self.reuse_uuid_runs:
            for item, result in zip(items, rendered):
                if item.uuid is not None and result.kwargs is not None:
                    self._keep_run(item.modality, item.uuid, result)
        return engine_input

    def _reusable_run(self, item: MediaItem) -> Optional[RenderedItem]:
        if not self.reuse_uuid_runs or item.uuid is None:
            return None
        key = (item.modality, item.uuid)
        run = self._uuid_runs.get(key)
        if run is not None:
            self._uuid_runs.move_to_end(key)
        return run

    def _keep_run(self, modality: str, uuid: str, result: RenderedItem) -> None:
        key = (modality, uuid)
        self._uuid_runs[key] = dataclasses.replace(result, kwargs=None)
        self._uuid_runs.move_to_end(key)
        if len(self._uuid_runs) > UUID_RUNS:
            self._uuid_runs.popitem(last=False)

    async def _render_item(
        self, session: aiohttp.ClientSession, item: MediaItem
    ) -> RenderedItem:
        part = f"{item.modality}_url"
        body = {
            "messages": [
                {"role": "user", "content": [{"type": part, part: {"url": item.url}}]}
            ],
            "mm_payload": "tensors",
        }
        data = await asyncio.to_thread(json.dumps, body)
        try:
            async with session.post(
                self.url, data=data, headers={"Content-Type": "application/json"}
            ) as response:
                payload = await response.read()
        except aiohttp.ClientError as exc:
            raise RuntimeError("the media render server could not be reached") from exc
        if response.status >= 500:
            raise RuntimeError(f"media render server answered {response.status}")
        if response.status != 200:
            logger.warning(
                "Media render refused a %s item (%d): %s",
                item.modality,
                response.status,
                payload[:512],
            )
            raise InvalidArgument(f"the {item.modality} item could not be rendered")
        return await asyncio.to_thread(parse_rendered_item, payload, item.modality)
