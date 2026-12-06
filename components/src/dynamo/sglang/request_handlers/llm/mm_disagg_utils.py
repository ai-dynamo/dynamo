# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Multimodal media extraction shared by the disaggregated prefill and decode
workers, so both feed identical media URLs to the engine and reproduce the same
token layout the transferred KV depends on.
"""

import logging
from typing import Any, Dict, Optional

from dynamo.common.http.url_validator import (
    UrlValidationPolicy,
    check_remote_url_allowed,
)
from dynamo.common.multimodal.cache_uuid import reject_unsupported_multimodal_uuids
from dynamo.llm.exceptions import InvalidArgument
from dynamo.sglang._compat import supports_mm_routing_labels

logger = logging.getLogger(__name__)

IMAGE_URL_KEY = "image_url"
AUDIO_URL_KEY = "audio_url"
VIDEO_URL_KEY = "video_url"
_SUPPORTED_MULTIMODAL_CONTENT_TYPES = frozenset(
    {IMAGE_URL_KEY, AUDIO_URL_KEY, VIDEO_URL_KEY}
)
# BaseMultiModalProcessorOutput.organize_results() builds SGLang's mm_items in
# this order, independent of their order in the original prompt.
_SGLANG_MM_ITEM_MODALITY_ORDER = ("image", "video", "audio")
_MM_DATA_KEY_BY_MODALITY = {
    "image": IMAGE_URL_KEY,
    "video": VIDEO_URL_KEY,
    "audio": AUDIO_URL_KEY,
}


def _multi_modal_data(request: Dict[str, Any]) -> Dict[str, Any]:
    if "multi_modal_data" not in request or request.get("multi_modal_data") is None:
        return {}

    mm_data = request["multi_modal_data"]
    if not isinstance(mm_data, dict):
        raise ValueError(
            "multi_modal_data must be an object, " f"got {type(mm_data).__name__}"
        )
    return mm_data


def _raw_multimodal_content_types(request: Dict[str, Any]) -> set[str]:
    extra_args = request.get("extra_args") or {}
    messages = extra_args.get("messages") or request.get("messages") or []
    content_types: set[str] = set()

    for message in messages:
        if not isinstance(message, dict):
            continue
        content = message.get("content", [])
        if not isinstance(content, list):
            continue
        for part in content:
            if (
                isinstance(part, dict)
                and part.get("type") in _SUPPORTED_MULTIMODAL_CONTENT_TYPES
            ):
                content_types.add(part["type"])
    return content_types


def raise_if_unextracted_multimodal(request: Dict[str, Any]) -> None:
    """Reject unsupported UUIDs or media not extracted by the frontend."""

    reject_unsupported_multimodal_uuids(request.get("multi_modal_uuids"))
    mm_data = _multi_modal_data(request)
    raw_types = _raw_multimodal_content_types(request)
    if not (mm_data or raw_types):
        return

    missing_mm_types = {
        content_type for content_type in raw_types if not mm_data.get(content_type)
    }
    if not missing_mm_types:
        return

    types_str = ", ".join(sorted(missing_mm_types))
    message = (
        "Multimodal input received but SGLang worker did not receive "
        f"corresponding multi_modal_data for: {types_str}. Ensure the "
        "frontend processor extracted image_url/audio_url/video_url content or "
        "remove the corresponding multimodal content."
    )
    logger.error(message)
    # See the note in trtllm handler_base on why this is InvalidArgument
    # rather than RuntimeError, and on what a streaming client still sees.
    raise InvalidArgument(message)


def engine_consumes_media(engine: Any) -> bool:
    """Return False only when SGLang reports a text-only engine."""
    tokenizer_manager = getattr(engine, "tokenizer_manager", None)
    model_config = getattr(tokenizer_manager, "model_config", None)
    return getattr(model_config, "is_multimodal", None) is not False


def reject_unconsumed_media(request: Dict[str, Any], *, consumes_media: bool) -> None:
    """Reject media the engine would drop instead of answering without it.

    SGLang's Engine API skips the HTTP server's text-only media check and
    silently discards media when the model is not multimodal.
    """
    if consumes_media:
        return
    content_types = {
        content_type
        for content_type, items in _multi_modal_data(request).items()
        if content_type in _SUPPORTED_MULTIMODAL_CONTENT_TYPES and items
    } | _raw_multimodal_content_types(request)
    if not content_types:
        return
    content_type = min(content_types)
    raise InvalidArgument(
        f"Model does not accept {content_type.removesuffix('_url')} input; "
        f"received unsupported content type '{content_type}'."
    )


def extract_media_urls(
    mm_data: Optional[Dict[str, Any]], media_key: str
) -> list[str] | None:
    """Return the URLs under ``media_key`` (``{"Url": ...}`` or string items), or
    ``None`` if absent. Raises on malformed or frontend-decoded payloads rather
    than silently degrading a multimodal request to text, and raises
    ``UrlValidationError`` for an ``http(s)://`` URL when
    ``DYN_MM_ALLOW_REMOTE_URLS`` is off.
    """
    if not mm_data:
        return None

    items = mm_data.get(media_key)
    if items is None:
        return None
    if not isinstance(items, list):
        raise ValueError(
            f"{media_key} must be a list of URL items, got {type(items).__name__}"
        )
    if not items:
        return None

    urls: list[str] = []
    for item in items:
        if isinstance(item, str):
            urls.append(item)
            continue
        if isinstance(item, dict):
            variants = [key for key in ("Url", "Decoded") if key in item]
            if len(variants) != 1:
                raise ValueError(f"Unsupported {media_key} item: {item!r}")
            if variants[0] == "Url" and isinstance(item["Url"], str):
                urls.append(item["Url"])
                continue
            if variants[0] == "Decoded":
                raise ValueError(
                    f"Frontend-decoded media is not supported for disaggregated "
                    f"{media_key}; use URL-based inputs."
                )
        raise ValueError(f"Unsupported {media_key} item: {item!r}")

    # These URLs go to SGLang's own downloader, so enforce
    # DYN_MM_ALLOW_REMOTE_URLS before handing them over.
    policy = UrlValidationPolicy.from_env()
    for url in urls:
        check_remote_url_allowed(url, policy)

    return urls or None


def extract_mm_hashes(request: Dict[str, Any]) -> list[str] | None:
    """Return frontend MM hashes in SGLang's modality-grouped item order."""
    extra_args = request.get("extra_args")
    if not isinstance(extra_args, dict):
        return None

    grouped = extra_args.get("mm_hashes_by_modality")
    if grouped is not None:
        if not isinstance(grouped, dict):
            logger.warning(
                "extra_args.mm_hashes_by_modality is not an object; "
                "ignoring routing-side hashes and letting SGLang recompute"
            )
            return None

        unknown_modalities = {
            str(modality)
            for modality, hashes in grouped.items()
            if modality not in _SGLANG_MM_ITEM_MODALITY_ORDER and hashes
        }
        if unknown_modalities:
            logger.warning(
                "extra_args.mm_hashes_by_modality contains unsupported "
                "modalities %s; ignoring routing-side hashes and letting "
                "SGLang recompute",
                sorted(unknown_modalities),
            )
            return None

        hashes_by_modality: dict[str, list[str]] = {}
        for modality in _SGLANG_MM_ITEM_MODALITY_ORDER:
            hashes = grouped.get(modality)
            if hashes is None:
                hashes = []
            if not isinstance(hashes, list) or not all(
                isinstance(value, str) for value in hashes
            ):
                logger.warning(
                    "extra_args.mm_hashes_by_modality[%s] is not a string "
                    "list; ignoring routing-side hashes and letting SGLang recompute",
                    modality,
                )
                return None
            hashes_by_modality[modality] = hashes

        mm_data = request.get("multi_modal_data")
        if not isinstance(mm_data, dict):
            logger.warning(
                "extra_args.mm_hashes_by_modality has no matching "
                "multi_modal_data object; ignoring routing-side hashes and "
                "letting SGLang recompute"
            )
            return None

        flattened: list[str] = []
        for modality in _SGLANG_MM_ITEM_MODALITY_ORDER:
            hashes = hashes_by_modality[modality]
            media_items = mm_data.get(_MM_DATA_KEY_BY_MODALITY[modality])
            if media_items is None:
                media_items = []
            if not isinstance(media_items, list) or len(hashes) != len(media_items):
                media_count = (
                    len(media_items) if isinstance(media_items, list) else None
                )
                logger.warning(
                    "extra_args.mm_hashes_by_modality[%s] count (%d) does not "
                    "match multi_modal_data count (%s); ignoring routing-side "
                    "hashes and letting SGLang recompute",
                    modality,
                    len(hashes),
                    media_count,
                )
                return None
            flattened.extend(hashes)
        return flattened or None

    mm_hashes = extra_args.get("mm_hashes")
    if not mm_hashes or not isinstance(mm_hashes, list):
        return None
    if not all(isinstance(value, str) for value in mm_hashes):
        logger.warning(
            "extra_args.mm_hashes contained non-str entries; ignoring "
            "routing-side hashes and letting SGLang recompute"
        )
        return None
    return mm_hashes


def build_disagg_mm_kwargs(
    request: Dict[str, Any], *, engine: Any = None
) -> Dict[str, Any]:
    """Build media kwargs for a disaggregated worker's ``async_generate`` call.

    Media keys are always present (``None`` when absent). Routing labels are
    added only when the engine supports them and the request supplies them.
    """
    mm_data = _multi_modal_data(request)
    image_data = extract_media_urls(mm_data, IMAGE_URL_KEY)
    audio_data = extract_media_urls(mm_data, AUDIO_URL_KEY)
    video_data = extract_media_urls(mm_data, VIDEO_URL_KEY)
    # TODO: Native EP/D works with this raw-media path, but both prefill and
    # decode call it, so SGLang may fetch/load/preprocess the same media twice.
    # Remove the duplicate preprocessing once native EP/D can share processed
    # media or embeddings while preserving decode-side token layout.
    if image_data or audio_data or video_data:
        logger.debug(
            "disaggregated multimodal request: images=%d, audio=%d, videos=%d",
            len(image_data or []),
            len(audio_data or []),
            len(video_data or []),
        )
    kwargs = {
        "image_data": image_data,
        "audio_data": audio_data,
        "video_data": video_data,
    }
    if engine is not None:
        labels = extract_mm_hashes(request)
        if labels is not None and supports_mm_routing_labels(engine):
            kwargs["mm_routing_labels"] = labels
    return kwargs
