# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared vLLM multimodal request preparation.

The vLLM request handler receives Dynamo's ``PreprocessedRequest`` wire
shape. This module owns the engine-facing
translation: media loading, frontend-transferred ``mm_kwargs``, stable
multimodal UUIDs, and the model-specific prefill/decode handoff.
"""

from __future__ import annotations

import asyncio
import copy
import functools
import logging
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Optional

import torch
from vllm.config import ModelConfig
from vllm.inputs import TokensPrompt
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.cache import LruKeyReplicatedSenderCache
from vllm.multimodal.inputs import MultiModalKwargsItem, PlaceholderRange
from vllm.multimodal.media.image import ImageMediaIO

from dynamo.common.constants import DisaggregationMode
from dynamo.common.multimodal.audio_loader import AudioLoader
from dynamo.common.multimodal.image_loader import (
    URL_VARIANT_KEY,
    UUID_ONLY_VARIANT_KEY,
    ImageLoader,
    image_cache_scope_from_request,
)
from dynamo.common.multimodal.mm_kwargs_transfer import (
    MmKwargsNixlReceiver,
    MmKwargsReceiver,
    MmKwargsShmReceiver,
    MmKwargsShmTransferMetadata,
    MmKwargsTransferMetadata,
    decode_mm_kwargs_item,
)
from dynamo.common.multimodal.video_loader import VideoLoader
from dynamo.common.multimodal.vllm_image import vllm_rgb
from dynamo.common.utils import nvtx_utils as _nvtx
from dynamo.common.utils.token_ids import (
    control_tokens_gained_by_engine,
    gained_control_tokens_check_enabled,
    gained_control_tokens_message,
    hf_added_tokens,
)
from dynamo.llm.exceptions import InvalidArgument
from dynamo.vllm.errors import ControlTokensGainedError

from .hash_utils import compute_mm_uuids_from_images
from .model import ModelFamily, construct_qwen_decode_mm_data, resolve_model_family
from .models.inkling2 import (
    INKLING2_MODEL_TYPES,
    Inkling2ImagePlaceholders,
    inkling2_rgb,
)
from .models.mistral import MistralImagePlaceholders
from .models.qwen import (
    QwenGridParams,
    build_qwen_embedding_params,
    load_qwen_grid_params,
)
from .prefill_worker_utils import parse_image_item

logger = logging.getLogger(__name__)

IMAGE_URL_KEY = "image_url"
VIDEO_URL_KEY = "video_url"
AUDIO_URL_KEY = "audio_url"

MmUuids = dict[str, list[str | None]]

# Dedicated so that a burst of image hashes cannot occupy asyncio's default
# executor, which media loading and other to_thread callers share.
_MM_UUID_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="mm-uuid")

# Size at which the record of injected sender-cache hashes drops the hashes
# vLLM has already evicted.
_INJECTED_MM_HASHES_PRUNE_AT = 4096


def mark_forwarded_mm_hashes_for_routing(
    mm_hashes: Sequence[str | None],
) -> list[str | None]:
    """Encode frontend-approved hashes as vLLM routing UUID markers."""
    marked_hashes: list[str | None] = []
    for value in mm_hashes:
        if value is None:
            marked_hashes.append(None)
            continue

        digest = value.removeprefix("content:")
        prefix = digest[:16]
        if len(prefix) != 16 or any(
            char not in "0123456789abcdefABCDEF" for char in prefix
        ):
            raise RuntimeError(
                "forwarded multimodal routing hashes must start with 16 hex characters"
            )
        marked_hashes.append(prefix + "0" * 48)
    return marked_hashes


def _normalize_forwarded_mm_modality(
    modality: str,
    use_unified_vision_chunk: bool,
) -> str:
    """Map frontend modality names to the names expected by the model."""
    if use_unified_vision_chunk and modality == "image":
        return "vision_chunk"
    return modality


def _build_forwarded_mm_uuids(
    extra_args: dict[str, Any],
    use_unified_vision_chunk: bool,
) -> Optional[dict[str, list[str | None]]]:
    """Preserve frontend cache identities, including mixed modalities."""
    grouped_hashes = extra_args.get("mm_hashes_by_modality")
    if isinstance(grouped_hashes, dict):
        mm_uuids: dict[str, list[str | None]] = {}
        for modality, hashes in grouped_hashes.items():
            if not hashes:
                continue
            modality_key = _normalize_forwarded_mm_modality(
                str(modality),
                use_unified_vision_chunk,
            )
            mm_uuids.setdefault(modality_key, []).extend(
                mark_forwarded_mm_hashes_for_routing(list(hashes))
            )
        if mm_uuids:
            return mm_uuids

    forwarded_hashes = extra_args.get("mm_hashes")
    if forwarded_hashes:
        modality_key = _normalize_forwarded_mm_modality(
            "image",
            use_unified_vision_chunk,
        )
        marked_hashes = mark_forwarded_mm_hashes_for_routing(list(forwarded_hashes))
        return {modality_key: marked_hashes}

    return None


def _media_io_kwargs(request: dict, modality: str) -> dict:
    """Request-level options for one modality, shape-checked the way vLLM does.

    vLLM types this field as `dict[str, dict[str, Any]] | None` on its own
    OpenAI schemas, so pydantic rejects a malformed value before any handler
    runs. Dynamo's frontend forwards the field verbatim by design, so the
    same check has to land here -- otherwise a non-object reaches a media
    loader as keyword arguments and surfaces as a server error instead of a
    request error.
    """
    media_io_kwargs = request.get("media_io_kwargs")
    if media_io_kwargs is None:
        return {}
    if not isinstance(media_io_kwargs, dict):
        raise InvalidArgument("media_io_kwargs must be an object")

    if modality not in media_io_kwargs:
        return {}
    modality_kwargs = media_io_kwargs[modality]
    if not isinstance(modality_kwargs, dict):
        raise InvalidArgument(f"media_io_kwargs['{modality}'] must be an object")
    return modality_kwargs


def _request_background(request: dict) -> tuple[int, int, int] | None:
    """The colour that media_io_kwargs['image'] pastes transparency on.

    Checked as vLLM checks it. None means white, the default. The worker
    supports no image_mode other than RGB, so it rejects any other.
    """
    image_kwargs = _media_io_kwargs(request, "image")
    if not image_kwargs:
        return None
    try:
        image_io = ImageMediaIO(
            **({"image_mode": "RGB"} | image_kwargs), decoded_budget=None
        )
    except (TypeError, ValueError) as exc:
        raise InvalidArgument(f"media_io_kwargs['image']: {exc}") from exc
    if image_io.image_mode != "RGB":
        raise InvalidArgument("media_io_kwargs['image']['image_mode'] must be 'RGB'")
    background = image_io.rgba_background_color
    return None if background == (255, 255, 255) else background


def _build_user_mm_uuids(
    raw_uuids: Any,
    use_unified_vision_chunk: bool,
    use_audio_in_video: bool = False,
    explicit_audio_count: int | None = None,
    video_count: int | None = None,
) -> Optional[dict[str, list[str | None]]]:
    """Map Dynamo media keys to vLLM cache identities."""
    if use_audio_in_video and (explicit_audio_count is None or video_count is None):
        raise RuntimeError(
            "explicit_audio_count and video_count are required when "
            "use_audio_in_video is enabled"
        )
    if raw_uuids is None:
        return None
    if not isinstance(raw_uuids, dict):
        raise InvalidArgument("multi_modal_uuids must be an object")

    mm_uuids: dict[str, list[str | None]] = {}
    for modality, values in raw_uuids.items():
        if not isinstance(values, list):
            raise InvalidArgument(f"multi_modal_uuids[{modality!r}] must be a list")
        for index, value in enumerate(values):
            if value is not None and (not isinstance(value, str) or not value):
                raise InvalidArgument(
                    f"multi_modal_uuids[{modality!r}] entries must be non-empty "
                    f"strings or null; got invalid entry at index {index}"
                )

        backend_modality = str(modality)
        if backend_modality.endswith("_url"):
            backend_modality = backend_modality.removesuffix("_url")
        backend_modality = _normalize_forwarded_mm_modality(
            backend_modality,
            use_unified_vision_chunk,
        )
        mm_uuids.setdefault(backend_modality, []).extend(values)

    if use_audio_in_video:
        explicit_audio_count = explicit_audio_count or 0
        video_count = video_count or 0
        if "video" in mm_uuids or "audio" in mm_uuids:
            video_uuids = mm_uuids.get("video", [None] * video_count)
            audio_uuids = mm_uuids.get("audio", [None] * explicit_audio_count)
            mm_uuids["audio"] = audio_uuids + video_uuids

    mm_uuids = {
        modality: uuids
        for modality, uuids in mm_uuids.items()
        if any(uuid is not None for uuid in uuids)
    }
    return mm_uuids or None


def _get_modality_extra_values(
    extra_args: dict[str, Any],
    grouped_key: str,
    flat_key: str,
    metadata_modality: str,
    backend_modality: str,
) -> Any:
    """Read grouped transfer metadata with the image-only fallback."""
    grouped_values = extra_args.get(grouped_key)
    if isinstance(grouped_values, dict):
        for key in (metadata_modality, backend_modality):
            values = grouped_values.get(key)
            if values:
                return values
    if metadata_modality != "image":
        return None
    return extra_args.get(flat_key)


def _placeholder_range_from_extra_arg(value: Any) -> PlaceholderRange:
    """Restore placeholder ranges and optional partial-embedding masks."""
    if isinstance(value, dict):
        offset = int(value["offset"])
        length = int(value["length"])
        is_embed_raw = value.get("is_embed")
        is_embed = (
            None
            if is_embed_raw is None
            else torch.as_tensor(is_embed_raw, dtype=torch.bool)
        )
        if is_embed is not None and is_embed.numel() != length:
            raise RuntimeError(
                "forwarded mm placeholder is_embed length "
                f"{is_embed.numel()} does not match placeholder length {length}"
            )
        return PlaceholderRange(offset=offset, length=length, is_embed=is_embed)

    offset, length = value
    return PlaceholderRange(offset=offset, length=length)


def compute_mm_uuids(
    multi_modal_data: Optional[dict[str, Any]],
) -> Optional[dict[str, list[str | None]]]:
    """Compute image UUIDs when the frontend did not provide canonical hashes."""
    if not multi_modal_data:
        return None

    modality = "image"
    images = multi_modal_data.get(modality)
    if images is None and "vision_chunk" in multi_modal_data:
        modality = "vision_chunk"
        chunks = multi_modal_data[modality]
        if not isinstance(chunks, list):
            chunks = [chunks]
        if not all(chunk is None or isinstance(chunk, dict) for chunk in chunks):
            raise RuntimeError("vision_chunk entries must be objects or null")
        images = [None if chunk is None else chunk.get("image") for chunk in chunks]
    elif isinstance(images, dict):
        # Pre-computed embedding dictionaries do not have a stable raw-image
        # preimage here. Their identity is carried by the upstream encoder/cache.
        return None

    if images is None:
        return None
    if not isinstance(images, list):
        images = [images]
    if not images:
        return None
    if any(image is None for image in images):
        raise InvalidArgument(
            "UUID-only image slots require aligned multi_modal_uuids; "
            "no cache UUID was provided"
        )
    uuids: list[str | None] = list(compute_mm_uuids_from_images(images))
    return {modality: uuids}


def _split_multimodal_data(
    request: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    custom_data: dict[str, Any] = {}
    media_data: dict[str, Any] = {}
    for modality, items in (request.get("multi_modal_data") or {}).items():
        if (
            isinstance(items, list)
            and items
            and all(isinstance(item, dict) and set(item) == {"Json"} for item in items)
        ):
            values = [item["Json"] for item in items]
            custom_data[modality] = values[0] if len(values) == 1 else values
        else:
            media_data[modality] = items
    return custom_data, media_data


def get_mm_processor_kwargs(request: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Read processor kwargs from the canonical or router-compatible location."""
    value = request.get("mm_processor_kwargs")
    if value is None:
        extra_args = request.get("extra_args")
        if isinstance(extra_args, dict):
            value = extra_args.get("mm_processor_kwargs")
    return value


@dataclass
class PreparedMultimodalInput:
    """Mode-aware request state before the engine prompt is constructed."""

    request: dict[str, Any]
    multi_modal_data: Optional[dict[str, Any]]
    mm_processor_kwargs: Optional[dict[str, Any]]
    pre_rendered_prompt: Any = None
    # Custom JSON by engine modality; kept apart so media policy never reads it.
    custom_data: Optional[dict[str, Any]] = None
    mm_uuids: Optional[MmUuids] = None


class MissingMultimodalHandoffError(ValueError):
    """Prefill did not provide metadata required by multimodal decode."""


class MultimodalTransferError(RuntimeError):
    """Processed multimodal inputs could not reach the selected worker."""

    def __init__(
        self,
        transport: str,
        detail: str,
        *,
        guidance: str | None = None,
    ) -> None:
        self.transport = transport
        if guidance is None and transport == "shm":
            guidance = (
                "The frontend and worker must share /dev/shm when "
                "DYNAMO_MM_TRANSFER=shm; use DYNAMO_MM_TRANSFER=nixl for "
                "separate pods or nodes."
            )
        elif guidance is None:
            guidance = "Verify NIXL connectivity between the frontend and worker."
        super().__init__(
            f"Multimodal {transport.upper()} transfer failed: {detail}. {guidance}"
        )


def _advertised_mm_transfer(
    request: dict[str, Any],
) -> Optional[tuple[dict[str, Any], str, Any]]:
    """Return the first non-null processed-input transfer advertised."""
    extra_args = request.get("extra_args") or {}
    shm_metadata = extra_args.get("mm_kwargs_shm")
    if shm_metadata is not None:
        return extra_args, "shm", shm_metadata
    nixl_metadata = extra_args.get("mm_kwargs_nixl")
    if nixl_metadata is not None:
        return extra_args, "nixl", nixl_metadata
    return None


def reject_control_tokens_gained_by_engine(engine_client: Any) -> None:
    """Make vLLM refuse a media prompt that gained control tokens.

    vLLM expands media placeholders in the caller's ids, but when a
    placeholder does not match as tokens it decodes the whole prompt and
    tokenizes it again (see ``dynamo.common.utils.token_ids``). Which models
    take that path is not known before the call, so compare the ids vLLM built
    with the caller's, after vLLM's input processing and before the request
    reaches the engine core.

    A prompt the worker renders itself does not pass through that input
    processing; its caller compares with `gained_control_tokens_reason`.

    A request that fails the comparison does not reach the engine core, so
    vLLM is told to send its media again (`invalidate_carried_media`).

    Does nothing when ``DYN_REQUEST_CONTROL_TOKENS_AS_TEXT`` is off for this
    worker, and nothing but a warning when vLLM's tokenizer lists no added
    tokens to compare by; `gained_control_tokens_reason` then finds nothing to
    compare with.
    """
    if not gained_control_tokens_check_enabled():
        return
    input_processor = getattr(engine_client, "input_processor", None)
    tokenizer = getattr(input_processor, "tokenizer", None)
    if getattr(input_processor, "_dynamo_control_token_tokenizer", None) is not None:
        return
    process_inputs_async = getattr(input_processor, "process_inputs_async", None)
    if (
        input_processor is None
        or process_inputs_async is None
        or hf_added_tokens(tokenizer) is None
    ):
        logger.warning(
            "Media prompts are not checked for control tokens gained from "
            "request text: vLLM's input processor has no process_inputs_async, "
            "or its tokenizer lists no added tokens (for example a mistral-common one)"
        )
        return

    async def process_inputs_and_keep_caller_control_tokens(
        request_id: str, prompt: Any, *args: Any, **kwargs: Any
    ) -> Any:
        request = await process_inputs_async(request_id, prompt, *args, **kwargs)
        try:
            reason = await gained_control_tokens_reason(
                engine_client, prompt, request.prompt_token_ids
            )
            if reason:
                raise ControlTokensGainedError(reason)
        except BaseException:
            # Also on cancellation: the engine core does not get this request
            # or its media.
            invalidate_carried_media(engine_client, request)
            raise
        return request

    input_processor.process_inputs_async = process_inputs_and_keep_caller_control_tokens
    # vLLM tokenizes on its own threads; do not share its tokenizer object.
    input_processor._dynamo_control_token_tokenizer = copy.deepcopy(tokenizer)


def invalidate_carried_media(engine_client: Any, processed: Any) -> None:
    """Have vLLM send the engine core this request's media again.

    Processing a request's media makes vLLM's renderer note each new item as
    held by the engine core, and later requests then carry the item's hash
    without its data. Call this for a request that is dropped after that
    processing: the core never stored the items it carried, so the next
    request with the same media would fail there on a cache miss.

    ``processed`` is what vLLM's processing returned: the engine core request,
    or the prompt ``render_cmpl_async`` rendered. An item without data was
    noted before this request, so the core may hold it and it is left alone.

    Callers are already raising, so a failure here is logged, not raised.
    """
    try:
        if isinstance(processed, Mapping):
            mm_kwargs = processed.get("mm_kwargs") or {}
            carried = [
                mm_hash
                for modality, hashes in (processed.get("mm_hashes") or {}).items()
                for mm_hash, data in zip(hashes, mm_kwargs[modality], strict=True)
                if data is not None
            ]
        else:
            carried = [
                feature.mm_hash
                for feature in processed.mm_features or ()
                if feature.data is not None
            ]
        if carried:
            engine_client.renderer.queue_mm_cache_invalidations(carried)
    except Exception:
        logger.exception("Failed to queue vLLM's media cache invalidations")


async def gained_control_tokens_reason(
    engine_client: Any, caller_prompt: Any, engine_ids: Any
) -> Optional[str]:
    """Why the ids vLLM built for a media prompt must be refused, if they must.

    `engine_ids` are what vLLM made of `caller_prompt`. Returns None for a
    prompt without media or token ids, and for an engine client that
    `reject_control_tokens_gained_by_engine` has not prepared.
    """
    tokenizer = getattr(
        getattr(engine_client, "input_processor", None),
        "_dynamo_control_token_tokenizer",
        None,
    )
    if tokenizer is None or not (
        isinstance(caller_prompt, dict)
        and caller_prompt.get("multi_modal_data")
        and caller_prompt.get("prompt_token_ids")
        and engine_ids
    ):
        return None
    # May tokenize the whole prompt: keep it off the event loop.
    gained = await asyncio.to_thread(
        control_tokens_gained_by_engine,
        tokenizer,
        caller_prompt["prompt_token_ids"],
        engine_ids,
    )
    return gained_control_tokens_message("vLLM", gained) if gained else None


class VllmMultimodalRequestProcessor:
    """Translate Dynamo multimodal requests into vLLM engine inputs."""

    def __init__(
        self,
        *,
        model: str,
        engine_client: Any = None,
        enable_multimodal: bool = False,
        enable_frontend_decoding: bool = False,
        embedding_loader: Any = None,
        image_loader: Optional[ImageLoader] = None,
        video_loader: Optional[VideoLoader] = None,
        audio_loader: Optional[AudioLoader] = None,
        use_unified_vision_chunk: Optional[bool] = None,
        trust_remote_code: bool = False,
    ) -> None:
        """Bind the engine client, loaders, and model-specific multimodal policy."""
        self.model = model
        self.engine_client = engine_client
        self.enable_multimodal = enable_multimodal
        self.enable_frontend_decoding = enable_frontend_decoding
        self.trust_remote_code = trust_remote_code
        self.embedding_loader = embedding_loader
        model_config = getattr(
            getattr(engine_client, "vllm_config", None), "model_config", None
        )
        hf_config = getattr(model_config, "hf_config", None)
        to_rgb = (
            inkling2_rgb
            if getattr(hf_config, "model_type", None) in INKLING2_MODEL_TYPES
            else vllm_rgb
        )
        self.image_loader = image_loader or ImageLoader(
            enable_frontend_decoding=enable_frontend_decoding, to_rgb=to_rgb
        )
        self.video_loader = video_loader or VideoLoader(
            enable_frontend_decoding=enable_frontend_decoding
        )
        self.audio_loader = audio_loader or AudioLoader(
            enable_frontend_decoding=enable_frontend_decoding
        )
        self._mm_kwargs_receiver: Optional[MmKwargsNixlReceiver] = None
        self._cached_supported_modalities: Optional[frozenset[str]] = None
        self._model_family = resolve_model_family(model)
        self._qwen_grid_params: Optional[QwenGridParams] = None
        self._k3_expansion: Optional[tuple[int, list[int]]] = None
        self._k3_expansion_cached = False
        self._inkling2_placeholders: Optional[Inkling2ImagePlaceholders] = None
        self._inkling2_placeholders_cached = False
        self._mistral_placeholders: Optional[MistralImagePlaceholders] = None
        self._mistral_placeholders_cached = False
        # Hashes a transfer injected with empty prompt_updates, mapped to whether
        # each is vLLM's native hash. Raw-media renders must not read them.
        self._injected_mm_hashes: dict[str, bool] = {}
        self._injected_mm_hashes_prune_at = _INJECTED_MM_HASHES_PRUNE_AT

        if use_unified_vision_chunk is None:
            use_unified_vision_chunk = bool(
                getattr(
                    hf_config,
                    "use_unified_vision_chunk",
                    False,
                )
            )
        self.use_unified_vision_chunk = use_unified_vision_chunk

        if enable_multimodal and engine_client is not None:
            reject_control_tokens_gained_by_engine(engine_client)

    def _kimi_k3_pad_expansion(self) -> Optional[tuple[int, list[int]]]:
        """Return the structural-pad mapping for Kimi K3.

        The native frontend emits one ``<|media_pad|>`` token per image.
        vLLM's K3 processor instead matches the checkpoint's
        ``<|kimi_image_placeholder|>`` sequence, so the adapter converts the
        stable vocabulary token into that checkpoint-native sequence.

        Successful K3 mappings and definite non-K3 model types are cached.
        Incomplete engine metadata is not cached because it may become
        available later during startup. Once a model identifies itself as K3,
        malformed metadata is an error rather than a silent no-op.
        """
        if self._k3_expansion_cached:
            return self._k3_expansion

        model_config = getattr(
            getattr(self.engine_client, "vllm_config", None), "model_config", None
        )
        hf_config = getattr(model_config, "hf_config", None)
        if hf_config is None:
            return None

        model_type = getattr(hf_config, "model_type", None)
        if model_type is None:
            return None
        if model_type not in {"kimi_k3", "kimi_k31"}:
            self._k3_expansion_cached = True
            return None

        pad_id = getattr(hf_config, "media_placeholder_token_id", None)
        if type(pad_id) is not int:
            raise ValueError(
                "Kimi-K3 requires an integer media_placeholder_token_id in "
                "the model config"
            )

        image_placeholder = getattr(hf_config, "image_placeholder", None)
        if not isinstance(image_placeholder, str) or not image_placeholder:
            raise ValueError(
                "Kimi-K3 requires a non-empty image_placeholder in the model config"
            )

        tokenizer = self.engine_client.get_tokenizer()
        if tokenizer is None:
            raise RuntimeError("Kimi-K3 tokenizer is unavailable")
        native_ids = list(tokenizer.encode(image_placeholder, add_special_tokens=False))
        if not native_ids or any(type(token_id) is not int for token_id in native_ids):
            raise ValueError(
                "Kimi-K3 image_placeholder must encode to a non-empty integer "
                "token sequence"
            )

        self._k3_expansion = (pad_id, native_ids)
        self._k3_expansion_cached = True
        return self._k3_expansion

    def _expand_kimi_k3_pads(
        self, token_ids: list[int], multi_modal_data: Optional[dict[str, Any]]
    ) -> list[int]:
        """Replace each K3 structural image pad with its native token sequence."""
        if not multi_modal_data:
            return token_ids

        image_modality = _normalize_forwarded_mm_modality(
            "image",
            self.use_unified_vision_chunk,
        )
        images = multi_modal_data.get(image_modality)
        if images is None:
            return token_ids
        expected = len(images) if isinstance(images, (list, tuple)) else 1
        if expected == 0:
            return token_ids

        expansion = self._kimi_k3_pad_expansion()
        if expansion is None:
            return token_ids
        pad_id, native_ids = expansion

        # Prompts here can exceed 100k tokens while pads number in the single
        # digits. Locate the rare token in C and splice around it instead of
        # walking every id in Python.
        try:
            first = token_ids.index(pad_id)
        except ValueError:
            return token_ids

        pad_positions = [first]
        while True:
            try:
                pad_positions.append(token_ids.index(pad_id, pad_positions[-1] + 1))
            except ValueError:
                break

        if len(pad_positions) != expected:
            raise InvalidArgument(
                f"Kimi-K3 prompt carries {len(pad_positions)} <|media_pad|> "
                f"token(s) but {expected} image(s) were supplied; refusing to "
                "expand."
            )

        expanded: list[int] = []
        previous = 0
        for position in pad_positions:
            expanded.extend(token_ids[previous:position])
            expanded.extend(native_ids)
            previous = position + 1
        expanded.extend(token_ids[previous:])
        return expanded

    def _supported_modalities(self) -> Optional[frozenset[str]]:
        """Modalities this model can accept, or None when that is unknown.

        vLLM's per-prompt limit treats an unspecified modality as 999. That is
        a user cap, not model capability. A vision-language model with no audio
        tower omits ``audio`` from its supported limits; using 999 decodes the
        clip and reports a missing decoder as HTTP 500.
        """
        if self._cached_supported_modalities is not None:
            return self._cached_supported_modalities

        model_config = getattr(
            getattr(self.engine_client, "vllm_config", None), "model_config", None
        )
        # Unit-test doubles are not a loaded model. Leave their limits alone.
        if not isinstance(model_config, ModelConfig):
            return None

        try:
            info = MULTIMODAL_REGISTRY.get_processing_info(model_config)
        except ValueError:
            # No registered processor means the model accepts no media.
            modalities: frozenset[str] = frozenset()
        else:
            modalities = frozenset(info.supported_mm_limits)

        self._cached_supported_modalities = modalities
        return modalities

    def _mistral_image_placeholders(self) -> Optional[MistralImagePlaceholders]:
        """Return the image placeholders of a Mistral-format model.

        Tokenizers without a mistral-common image encoder are cached as
        ``None``. A missing tokenizer is not cached because it may become
        available later during startup.
        """
        if self._mistral_placeholders_cached:
            return self._mistral_placeholders
        get_tokenizer = getattr(self.engine_client, "get_tokenizer", None)
        if get_tokenizer is None:
            return None
        tokenizer = get_tokenizer()
        if tokenizer is None:
            return None
        self._mistral_placeholders = MistralImagePlaceholders.from_tokenizer(tokenizer)
        self._mistral_placeholders_cached = True
        return self._mistral_placeholders

    def _inkling2_image_placeholders(self) -> Optional[Inkling2ImagePlaceholders]:
        if self._inkling2_placeholders_cached:
            return self._inkling2_placeholders

        model_config = getattr(
            getattr(self.engine_client, "vllm_config", None), "model_config", None
        )
        hf_config = getattr(model_config, "hf_config", None)
        if hf_config is None:
            return None

        model_type = getattr(hf_config, "model_type", None)
        if model_type is None:
            return None
        if model_type not in INKLING2_MODEL_TYPES:
            self._inkling2_placeholders_cached = True
            return None

        get_tokenizer = getattr(self.engine_client, "get_tokenizer", None)
        tokenizer = get_tokenizer() if callable(get_tokenizer) else None
        if tokenizer is None:
            raise RuntimeError("Inkling 2 tokenizer is unavailable")

        self._inkling2_placeholders = Inkling2ImagePlaceholders.from_tokenizer(
            tokenizer
        )
        self._inkling2_placeholders_cached = True
        return self._inkling2_placeholders

    def _adapt_image_placeholders(
        self, token_ids: list[int], multi_modal_data: Optional[dict[str, Any]]
    ) -> list[int]:
        """Adapt the frontend's image placeholders for this model's vLLM processor.

        The frontend emits one placeholder per image. Kimi K3 renames it to the
        token vLLM expands. Inkling 2's HF Jinja template emits a seed pad after
        ``<|content_image|>`` that vLLM's processor otherwise leaves unembedded.
        vLLM never expands Mistral-format placeholders, so the worker expands
        them. Other models take the placeholder as is.
        """
        if not multi_modal_data:
            return token_ids
        # Route on the expansion's own model-type check, so every Kimi K3
        # variant it accepts skips the Mistral path.
        if self._kimi_k3_pad_expansion() is not None:
            return self._expand_kimi_k3_pads(token_ids, multi_modal_data)
        inkling2 = self._inkling2_image_placeholders()
        if inkling2 is not None:
            images = multi_modal_data.get("image")
            if images is None or isinstance(images, dict):
                return token_ids
            if not isinstance(images, (list, tuple)):
                images = [images]
            return inkling2.strip_seed_pads(token_ids, images)
        mistral = self._mistral_image_placeholders()
        if mistral is None:
            return token_ids
        images = multi_modal_data.get("image")
        if images is None or isinstance(images, dict):
            return token_ids
        if not isinstance(images, (list, tuple)):
            images = [images]
        return mistral.expand(token_ids, images)

    @staticmethod
    def _multimodal_disabled_error() -> InvalidArgument:
        return InvalidArgument(
            "Received multimodal data but multimodal processing is not enabled. "
            "Use --enable-multimodal flag to enable multimodal processing."
        )

    def validate_multimodal_request(self, request: dict[str, Any]) -> None:
        """Enforce opt-in and engine item limits before loading any media."""
        extra_args = request.get("extra_args")
        has_transfer = isinstance(extra_args, dict) and any(
            extra_args.get(key) is not None
            for key in ("mm_kwargs_shm", "mm_kwargs_nixl")
        )
        if (
            request.get("multi_modal_data") is not None
            or request.get("multi_modal_uuids") is not None
            or has_transfer
        ) and not self.enable_multimodal:
            raise self._multimodal_disabled_error()

        mm_map = request.get("multi_modal_data")
        if not mm_map:
            return
        vllm_config = getattr(self.engine_client, "vllm_config", None)
        if vllm_config is None:
            return
        mm_config = vllm_config.model_config.multimodal_config
        if mm_config is None:
            return

        mm_processor_kwargs = get_mm_processor_kwargs(request)
        video_audio_count = (
            len(mm_map.get(VIDEO_URL_KEY, []))
            if mm_processor_kwargs
            and mm_processor_kwargs.get("use_audio_in_video", False)
            else 0
        )

        # These are inbound media items, not decoded frames or image crops.
        supported = self._supported_modalities()
        for modality, key in (
            ("image", IMAGE_URL_KEY),
            ("video", VIDEO_URL_KEY),
            ("audio", AUDIO_URL_KEY),
        ):
            items = mm_map.get(key, [])
            count = len(items)
            if modality == "audio":
                count += video_audio_count
            # Kimi registers images as vision_chunk, so compare that key.
            limit_modality = _normalize_forwarded_mm_modality(
                modality, self.use_unified_vision_chunk
            )
            if supported is not None and limit_modality not in supported:
                if count > 0:
                    raise InvalidArgument(f"Model does not support {modality} input.")
                continue
            limit = mm_config.get_limit_per_prompt(limit_modality)
            if count > limit:
                raise InvalidArgument(
                    f"At most {limit} {modality}(s) may be provided in one prompt. "
                    "Set `--limit-mm-per-prompt` to increase this limit."
                )

    def initialize_prefill_handoff(self) -> None:
        """Load model policy needed to construct the P/D decode handoff."""
        if not self.enable_multimodal or self._model_family is not ModelFamily.QWEN_VL:
            return
        self._qwen_grid_params = load_qwen_grid_params(
            self.model, trust_remote_code=self.trust_remote_code
        )
        if self._qwen_grid_params is None and self.embedding_loader is None:
            raise RuntimeError(
                "Qwen-VL grid parameters could not be loaded and no encode "
                "worker is configured. Multimodal P/D requests cannot "
                "initialize decode mRoPE."
            )

    def build_prefill_handoff(
        self,
        *,
        multi_modal_data: Optional[dict[str, Any]],
        prompt_token_ids: list[int],
        mm_processor_kwargs: Optional[dict[str, Any]] = None,
    ) -> Optional[dict[str, Any]]:
        """Build the model-specific multimodal portion of a P/D handoff."""
        if not multi_modal_data:
            return None
        if self._model_family is ModelFamily.QWEN_VL:
            return build_qwen_embedding_params(
                multi_modal_data,
                self._qwen_grid_params,
                mm_processor_kwargs,
            )
        return {"expanded_prompt_token_ids": prompt_token_ids}

    async def extract_multimodal_data(
        self,
        request: dict[str, Any],
        request_id: str,
        context: Any,
        mm_processor_kwargs: Optional[dict[str, Any]] = None,
    ) -> Optional[dict[str, Any]]:
        """Load Dynamo URL/decoded media into vLLM's modality dictionary."""
        rng = _nvtx.start_range("mm_backend:extract_multimodal_data", color="orange")
        try:
            mm_map = request.get("multi_modal_data")
            if mm_map is None:
                return None

            vllm_mm_data: dict[str, Any] = {}
            image_items = mm_map.get(IMAGE_URL_KEY, [])
            background = _request_background(request) if image_items else None
            image_to_rgb = (
                None
                if background is None
                else functools.partial(vllm_rgb, background=background)
            )

            # A separate encoder consumes URL images and, when frontend
            # decoding is enabled, frontend-decoded pixels read via NIXL.
            # Keep processing other modalities locally so mixed image/video
            # requests preserve all of their inputs.
            if self.embedding_loader is not None:
                image_items_for_encoder: list[Any] = []
                # The encode worker gets no media_io_kwargs.
                supported = background is None
                for item in image_items:
                    if isinstance(item, dict) and UUID_ONLY_VARIANT_KEY in item:
                        supported = False
                        break
                    _url, decoded = parse_image_item(item)
                    if decoded is not None and not self.enable_frontend_decoding:
                        supported = False
                        break
                    image_items_for_encoder.append(item)
                if supported:
                    vllm_mm_data = (
                        await self.embedding_loader.load_multimodal_embeddings(
                            image_items_for_encoder,
                            request_id,
                            model=self.model,
                            context=context,
                            cache_scope=image_cache_scope_from_request(request),
                        )
                    )

            image_key = "vision_chunk" if self.use_unified_vision_chunk else "image"
            if image_key not in vllm_mm_data and image_items:
                # The encoder path also takes bare URL strings; the loader takes variants.
                local_items = [
                    {URL_VARIANT_KEY: item} if isinstance(item, str) else item
                    for item in image_items
                ]
                with _nvtx.annotate("mm_backend:image_download", color="green"):
                    images = await self.image_loader.load_image_batch(
                        local_items,
                        cache_scope=image_cache_scope_from_request(request),
                        preserve_uuid_slots=True,
                        to_rgb=image_to_rgb,
                    )
                if images:
                    if self.use_unified_vision_chunk:
                        # vLLM reads cache identities from the prompt-level
                        # multi_modal_uuids map, not this chunk metadata field.
                        # Keep UUID-only slots as bare None so cache misses fail
                        # before model-specific vision processing.
                        chunks = [
                            None
                            if image is None
                            else {"type": "image", "image": image, "uuid": None}
                            for image in images
                        ]
                        vllm_mm_data[image_key] = (
                            chunks[0]
                            if len(chunks) == 1 and chunks[0] is not None
                            else chunks
                        )
                    else:
                        vllm_mm_data[image_key] = (
                            images[0]
                            if len(images) == 1 and images[0] is not None
                            else images
                        )

            video_items = mm_map.get(VIDEO_URL_KEY, [])
            if video_items:
                video_io_kwargs = _media_io_kwargs(request, "video")
                videos = await self.video_loader.load_video_batch(
                    video_items, video_io_kwargs
                )
                if videos:
                    vllm_mm_data["video"] = videos[0] if len(videos) == 1 else videos

            audio_items = mm_map.get(AUDIO_URL_KEY, [])
            if audio_items:
                audios = await self.audio_loader.load_audio_batch(audio_items)
                if audios:
                    vllm_mm_data["audio"] = audios[0] if len(audios) == 1 else audios

            if (
                video_items
                and mm_processor_kwargs
                and mm_processor_kwargs.get("use_audio_in_video", False)
            ):
                video_audios = []
                for item in video_items:
                    url = item.get(URL_VARIANT_KEY) if isinstance(item, dict) else None
                    if not url:
                        raise InvalidArgument(
                            "use_audio_in_video requires all video items to be "
                            "URL-based. Got a non-URL video item (e.g. frontend-"
                            "decoded). Audio extraction from decoded video data "
                            "is not yet supported."
                        )
                    try:
                        video_audios.append(await self.audio_loader.load_audio(url))
                    except Exception:
                        logger.error(
                            "Request %s failed to extract audio from video. "
                            "use_audio_in_video requires every video to "
                            "contain an audio stream.",
                            request_id,
                        )
                        raise
                if video_audios:
                    existing = vllm_mm_data.get("audio")
                    existing_items = (
                        existing
                        if isinstance(existing, list)
                        else ([existing] if existing is not None else [])
                    )
                    all_audios = existing_items + video_audios
                    vllm_mm_data["audio"] = (
                        all_audios[0] if len(all_audios) == 1 else all_audios
                    )

            return vllm_mm_data or None
        finally:
            _nvtx.end_range(rng)

    async def try_receive_mm_kwargs(
        self, request: dict[str, Any]
    ) -> Optional[dict[str, Any]]:
        """Build a pre-rendered vLLM input from frontend SHM/NIXL metadata.

        Returns ``None`` only when the request has no transfer metadata. Once a
        transfer is advertised, failing closed prevents a multimodal request
        from silently reaching the engine as text-only.
        """
        advertised_transfer = _advertised_mm_transfer(request)
        if advertised_transfer is None:
            return None
        extra_args, transport, metadata_raw = advertised_transfer

        try:
            if transport == "shm":
                shm_metadata = MmKwargsShmTransferMetadata.model_validate(metadata_raw)
                return await self._receive_mm_kwargs(
                    extra_args, "shm", MmKwargsShmReceiver(), shm_metadata
                )

            nixl_metadata = MmKwargsTransferMetadata.model_validate(metadata_raw)
            if self._mm_kwargs_receiver is None:
                self._mm_kwargs_receiver = MmKwargsNixlReceiver()
            return await self._receive_mm_kwargs(
                extra_args, "nixl", self._mm_kwargs_receiver, nixl_metadata
            )
        except MultimodalTransferError:
            raise
        except Exception as exc:
            logger.exception("%s multimodal transfer setup failed", transport)
            raise MultimodalTransferError(
                transport, "metadata validation or receiver initialization failed"
            ) from exc

    async def _receive_mm_kwargs(
        self,
        extra_args: dict[str, Any],
        transport: str,
        receiver: MmKwargsReceiver,
        metadata: MmKwargsShmTransferMetadata | MmKwargsTransferMetadata,
    ) -> dict[str, Any]:
        color = "magenta" if transport == "nixl" else "cyan"
        rng = _nvtx.start_range(f"mm_backend:{transport}_receive", color=color)
        try:
            backend_modality = _normalize_forwarded_mm_modality(
                metadata.modality,
                self.use_unified_vision_chunk,
            )
            forwarded_mm_hashes = _get_modality_extra_values(
                extra_args,
                "mm_hashes_by_modality",
                "mm_hashes",
                metadata.modality,
                backend_modality,
            )
            mm_hashes = forwarded_mm_hashes or metadata.mm_hashes
            mm_placeholders = _get_modality_extra_values(
                extra_args,
                "mm_placeholders_by_modality",
                "mm_placeholders",
                metadata.modality,
                backend_modality,
            )
            expanded_token_ids = extra_args.get("expanded_token_ids")
            if not mm_hashes or not mm_placeholders or not expanded_token_ids:
                raise MultimodalTransferError(
                    transport, "transfer metadata is incomplete"
                )

            results = await receiver.receive(metadata)
            pickled_items = results.get("__pickled_kwargs_item__")
            if not pickled_items:
                raise MultimodalTransferError(
                    transport, "the receiver returned no multimodal items"
                )

            kwargs_items = []
            for payload in pickled_items:
                # Decode with the typed msgpack decoder. It yields only
                # MultiModalKwargsItem values and refuses the pickle extension
                # codes, whatever VLLM_ALLOW_INSECURE_SERIALIZATION says.
                item = decode_mm_kwargs_item(payload)
                if not isinstance(item, MultiModalKwargsItem):
                    raise MultimodalTransferError(
                        transport,
                        "the receiver produced "
                        f"{type(item).__name__} instead of MultiModalKwargsItem",
                    )
                kwargs_items.append(item)

            if not (len(kwargs_items) == len(mm_hashes) == len(mm_placeholders)):
                raise MultimodalTransferError(
                    transport,
                    "item, hash, and placeholder counts differ",
                )

            # Explicitly forwarded hashes mean the frontend built exact routing.
            # Mark those hashes so KV-event normalization is enabled. Transport
            # metadata alone is only a vLLM cache identity and must stay native;
            # otherwise worker-side processing could enable MM routing after the
            # frontend fell back to text-only routing.
            feature_hashes = (
                mark_forwarded_mm_hashes_for_routing(list(forwarded_mm_hashes))
                if forwarded_mm_hashes
                else list(mm_hashes)
            )
            mm_hashes_dict = {backend_modality: feature_hashes}
            mm_kwargs_dict = {backend_modality: kwargs_items}
            engine_input = {
                "type": "multimodal",
                "prompt_token_ids": expanded_token_ids,
                "mm_kwargs": mm_kwargs_dict,
                "mm_hashes": mm_hashes_dict,
                "mm_placeholders": {
                    backend_modality: [
                        _placeholder_range_from_extra_arg(placeholder)
                        for placeholder in mm_placeholders
                    ]
                },
            }

            input_processor = getattr(self.engine_client, "input_processor", None)
            cache = getattr(
                getattr(self.engine_client, "renderer", None),
                "mm_processor_cache",
                None,
            )
            # LRU injection keeps the sender cache in sync with the engine's
            # receiver cache, which stores every transferred item. Skipping it
            # lets the caches drift and can cause MultiModalCacheMissError.
            # Entries injected into shm or processor_only cannot be invalidated.
            if input_processor is not None and isinstance(
                cache, LruKeyReplicatedSenderCache
            ):
                try:
                    input_processor.inject_into_mm_cache(mm_hashes_dict, mm_kwargs_dict)
                except Exception:
                    logger.debug(
                        "Failed to inject transferred mm_kwargs into vLLM cache",
                        exc_info=True,
                    )
                else:
                    # vLLM replaces a hit with None in place. A remaining item
                    # was a miss, now cached with empty prompt_updates.
                    native = not forwarded_mm_hashes
                    self._injected_mm_hashes.update(
                        (mm_hash, native)
                        for mm_hash, item in zip(feature_hashes, kwargs_items)
                        if item is not None and mm_hash is not None
                    )
                    if (
                        len(self._injected_mm_hashes)
                        > self._injected_mm_hashes_prune_at
                    ):
                        self._injected_mm_hashes = {
                            mm_hash: native
                            for mm_hash, native in self._injected_mm_hashes.items()
                            if cache.is_cached_item(mm_hash)
                        }
                        self._injected_mm_hashes_prune_at = max(
                            _INJECTED_MM_HASHES_PRUNE_AT,
                            2 * len(self._injected_mm_hashes),
                        )
            return engine_input
        except MultimodalTransferError:
            raise
        except Exception as exc:
            logger.exception("%s multimodal transfer failed", transport)
            raise MultimodalTransferError(
                transport, "the worker could not receive the processed inputs"
            ) from exc
        finally:
            _nvtx.end_range(rng)

    def _invalidate_injected_mm_hashes(
        self,
        multi_modal_data: Optional[dict[str, Any]],
        mm_uuids: Optional[MmUuids],
    ) -> None:
        """Make vLLM drop injected sender-cache entries this raw render could hit.

        An injected entry has empty prompt_updates, so vLLM cannot expand the
        placeholders of a raw-media request that hits it. vLLM drains the queue
        before this request's render, which then misses, runs the HF processor,
        and caches the real prompt_updates.

        Concurrent transfers can still inject after this check, including while
        the raw request waits for vLLM's executor. See follow-up #20550.
        """
        if not self._injected_mm_hashes or not multi_modal_data:
            return
        uuids = mm_uuids or {}
        stale = {
            mm_hash
            for hashes in uuids.values()
            for mm_hash in hashes
            if mm_hash in self._injected_mm_hashes
        }
        if any(
            modality not in uuids or None in uuids[modality]
            for modality in multi_modal_data
        ):
            # vLLM hashes these items itself, so they can only hit a native-hash
            # entry, and that hash is not known here.
            stale.update(
                mm_hash
                for mm_hash, native in self._injected_mm_hashes.items()
                if native
            )
        if not stale:
            return
        for mm_hash in stale:
            del self._injected_mm_hashes[mm_hash]
        self.engine_client.renderer.queue_mm_cache_invalidations(list(stale))

    async def resolve_mm_uuids(
        self,
        request: dict[str, Any],
        multi_modal_data: Optional[dict[str, Any]],
        mm_processor_kwargs: Optional[dict[str, Any]],
    ) -> Optional[MmUuids]:
        """Return the client or frontend UUIDs, else hash the loaded images."""
        raw_mm_data = request.get("multi_modal_data") or {}
        mm_uuids = _build_user_mm_uuids(
            request.get("multi_modal_uuids"),
            self.use_unified_vision_chunk,
            use_audio_in_video=bool(
                mm_processor_kwargs
                and mm_processor_kwargs.get("use_audio_in_video", False)
            ),
            explicit_audio_count=len(raw_mm_data.get(AUDIO_URL_KEY, [])),
            video_count=len(raw_mm_data.get(VIDEO_URL_KEY, [])),
        )
        if mm_uuids is None:
            mm_uuids = _build_forwarded_mm_uuids(
                request.get("extra_args") or {},
                self.use_unified_vision_chunk,
            )
        # In EPD mode multi_modal_data carries pre-computed embeddings from the
        # encode worker, not raw images, and raw-image identity lives upstream
        # at the Router / URL-keyed encoder cache.
        if (
            mm_uuids is not None
            or self.embedding_loader is not None
            or not multi_modal_data
        ):
            return mm_uuids
        mm_uuids = await asyncio.get_running_loop().run_in_executor(
            _MM_UUID_EXECUTOR, compute_mm_uuids, multi_modal_data
        )
        if mm_uuids is not None:
            logger.warning(
                "No frontend multimodal hashes were provided; recomputed "
                "image UUIDs may not match routing decisions"
            )
        return mm_uuids

    def build_tokens_prompt(
        self,
        request: dict[str, Any],
        multi_modal_data: Optional[dict[str, Any]],
        mm_processor_kwargs: Optional[dict[str, Any]],
        *,
        custom_data: Optional[dict[str, Any]] = None,
        mm_uuids: Optional[MmUuids],
    ) -> TokensPrompt:
        """Create a TokensPrompt from UUIDs that resolve_mm_uuids returned."""
        prompt_kwargs: dict[str, Any] = {
            "prompt_token_ids": self._adapt_image_placeholders(
                request["token_ids"],
                multi_modal_data,
            ),
            "multi_modal_data": multi_modal_data,
        }
        if mm_uuids is not None:
            prompt_kwargs["multi_modal_uuids"] = mm_uuids
        if mm_processor_kwargs is not None:
            prompt_kwargs["mm_processor_kwargs"] = mm_processor_kwargs
        raw_mm_data = request.get("multi_modal_data") or {}
        background = (
            _request_background(request) if raw_mm_data.get(IMAGE_URL_KEY) else None
        )
        if background is not None:
            # vLLM hashes media_io_kwargs with each item, so a cached item
            # with another background is not reused under the same UUID.
            prompt_kwargs["media_io_kwargs"] = {
                "image": {"rgba_background_color": list(background)}
            }
        if custom_data:
            media = multi_modal_data or {}
            if media.keys() & custom_data.keys():
                raise InvalidArgument(
                    "Custom JSON and media inputs target the same engine modality"
                )
            prompt_kwargs["multi_modal_data"] = {**media, **custom_data}
        return TokensPrompt(**prompt_kwargs)

    async def prepare_input(
        self,
        request: dict[str, Any],
        request_id: str,
        context: Any,
        mode: DisaggregationMode,
    ) -> PreparedMultimodalInput:
        """Apply aggregated/P/D media policy to a validated request.

        Callers must call :meth:`validate_multimodal_request` on the raw
        request before invoking this transformation. The handler validates at
        ``generate`` so text and token modes share the same security boundary.
        """
        custom_data, media_data = _split_multimodal_data(request)
        if custom_data:
            if mode is not DisaggregationMode.AGGREGATED:
                raise InvalidArgument(
                    "Custom JSON content is supported only in aggregated serving; "
                    "disaggregated payload cache identity is not supported"
                )
            request = {k: v for k, v in request.items() if k != "multi_modal_data"}
            if media_data:
                request["multi_modal_data"] = media_data

        mm_processor_kwargs = get_mm_processor_kwargs(request)
        request_for_prompt = dict(request)
        has_mm_data = request.get("multi_modal_data") is not None
        multi_modal_data: Optional[dict[str, Any]] = None
        pre_rendered = None

        if mode == DisaggregationMode.DECODE:
            prefill_result = request.get("prefill_result") or {}
            disaggregated_params = prefill_result.get("disaggregated_params") or {}
            embedding_params = disaggregated_params.get("embedding_params") or None
            if self._model_family is ModelFamily.QWEN_VL:
                if embedding_params is not None:
                    multi_modal_data = construct_qwen_decode_mm_data(
                        embedding_params.get("image_grid_thw"),
                        embedding_params.get("embeddings_shape"),
                        request_id,
                    )
                elif has_mm_data and request["multi_modal_data"].get(IMAGE_URL_KEY):
                    prefill_result = request.get("prefill_result")
                    message = (
                        "Decode worker received multimodal request without "
                        "prefill result"
                        if prefill_result is None
                        else "Prefill did not produce required multimodal "
                        "embedding metadata (image_grid_thw) for Qwen-VL decode"
                    )
                    raise MissingMultimodalHandoffError(message)
            # Reload media on decode. Qwen reconstructs image placeholders from
            # the prefill handoff, so only video/audio are loaded again and
            # merged. Non-Qwen keeps multi_modal_data and loads images (and
            # other modalities) via ImageLoader so forwarded uuids/hashes are
            # honored. Do not also substitute expanded_prompt_token_ids when
            # an image is loaded: vLLM expands the placeholder again and the
            # decode prompt grows by N-1 tokens, which trips NIXL
            # num_decode_blocks <= len(prefill_group) (#15343).
            if has_mm_data:
                mm_map = request["multi_modal_data"]
                if self._model_family is ModelFamily.QWEN_VL:
                    local_mm_map = {
                        key: mm_map[key]
                        for key in (VIDEO_URL_KEY, AUDIO_URL_KEY)
                        if mm_map.get(key)
                    }
                else:
                    local_mm_map = mm_map
                if local_mm_map:
                    local_request = dict(request)
                    local_request["multi_modal_data"] = local_mm_map
                    local_mm_data = await self.extract_multimodal_data(
                        local_request,
                        request_id,
                        context,
                        mm_processor_kwargs,
                    )
                    if local_mm_data:
                        if multi_modal_data is None:
                            multi_modal_data = local_mm_data
                        else:
                            multi_modal_data.update(local_mm_data)
            # Expanded prefill tokens only when decode loaded no media.
            # With media present, the original placeholder ids are what
            # vLLM should expand, once, matching prefill's prompt length.
            # vision_chunk counts too, not only the image key.
            media_loaded = bool(multi_modal_data)
            if (
                self._model_family is not ModelFamily.QWEN_VL
                and not media_loaded
                and embedding_params
                and embedding_params.get("expanded_prompt_token_ids")
            ):
                request_for_prompt["token_ids"] = embedding_params[
                    "expanded_prompt_token_ids"
                ]
        elif mode == DisaggregationMode.AGGREGATED:
            transfer_error: MultimodalTransferError | None = None
            try:
                pre_rendered = await self.try_receive_mm_kwargs(request)
            except MultimodalTransferError as exc:
                transfer_error = exc
                if request.get("multi_modal_data") is None:
                    logger.error("%s No raw-media fallback is available.", exc)
                    raise
                logger.warning("%s Falling back to raw media.", exc)
            if pre_rendered is None:
                multi_modal_data = await self.extract_multimodal_data(
                    request,
                    request_id,
                    context,
                    mm_processor_kwargs,
                )
                if transfer_error is not None and not multi_modal_data:
                    logger.error(
                        "%s Raw-media fallback produced no multimodal input.",
                        transfer_error,
                    )
                    raise transfer_error
        else:
            # P/D prefill still needs the raw media object after generation to
            # construct model-specific decode metadata. The transferred
            # pre-rendered input intentionally remains an aggregated-only fast
            # path until that handoff can be derived from vLLM's processed
            # feature data.
            advertised_transfer = _advertised_mm_transfer(request)
            multi_modal_data = await self.extract_multimodal_data(
                request,
                request_id,
                context,
                mm_processor_kwargs,
            )
            if advertised_transfer is not None and not multi_modal_data:
                _, transport, _ = advertised_transfer
                raise MultimodalTransferError(
                    transport,
                    "P/D prefill requires usable raw media to construct "
                    "decode handoff metadata",
                    guidance=(
                        "Set DYNAMO_DISABLE_NIXL_MM=1 on the frontend so raw "
                        "media is forwarded."
                    ),
                )

        if custom_data and pre_rendered is not None:
            raise InvalidArgument(
                "Custom JSON cannot be merged into frontend-processed multimodal kwargs"
            )

        mm_uuids = None
        if pre_rendered is None and not request.get("prompt_embeds"):
            mm_uuids = await self.resolve_mm_uuids(
                request_for_prompt, multi_modal_data, mm_processor_kwargs
            )
            self._invalidate_injected_mm_hashes(multi_modal_data, mm_uuids)

        return PreparedMultimodalInput(
            request=request_for_prompt,
            multi_modal_data=multi_modal_data,
            mm_processor_kwargs=mm_processor_kwargs,
            pre_rendered_prompt=pre_rendered,
            custom_data=custom_data or None,
            mm_uuids=mm_uuids,
        )
