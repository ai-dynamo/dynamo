# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Custom vLLM MediaConnector that wraps dynamo's ImageLoader.

Register with vLLM by setting VLLM_MEDIA_CONNECTOR=dynamo before starting
the frontend. The renderer will use dynamo's ImageLoader (with LRU cache +
in-flight dedup) for all image fetching, eliminating data URI encoding and
double downloads.

Usage:
    # Import this module to register the connector, then set the env var:
    import dynamo.common.multimodal.media_connector  # noqa: F401
    os.environ["VLLM_MEDIA_CONNECTOR"] = "dynamo"
"""

import asyncio
import functools
import logging
import os
from collections.abc import Callable
from typing import Any, Final

from PIL import Image

from dynamo.common.http import HttpConfigurationError, HttpStatusError, fetch_bytes
from dynamo.common.http.media_reference import max_media_bytes
from dynamo.common.http.url_validator import (
    UrlValidationError,
    UrlValidationPolicy,
    check_remote_url_allowed,
    validate_media_url,
)
from dynamo.common.multimodal.codec_errors import (
    MEDIA_SIGNATURE_BYTES,
    SOUNDFILE_ERRORS,
    raise_if_invalid_audio,
    raise_if_not_media,
)
from dynamo.common.multimodal.image_loader import (
    INKLING2_MODEL_TYPES,
    ImageLoader,
    inkling2_rgb,
)
from dynamo.common.multimodal.media_source import decode_data_uri_head

logger = logging.getLogger(__name__)

# Download timeout when vLLM passes none, as ImageLoader and AudioLoader use.
_DEFAULT_FETCH_TIMEOUT_S = 30.0
DYNAMO_IMAGE_RGB_PROFILE_KEY: Final = "dynamo_rgb_profile"
_INKLING2_RGB_PROFILE: Final = "inkling2"

# Shared ImageLoader singletons — survive across connector instances.
# The MEDIA_CONNECTOR_REGISTRY creates a new connector per request,
# so the cache must live outside the connector.
_shared_image_loader: ImageLoader | None = None
_shared_inkling2_image_loader: ImageLoader | None = None


def _get_shared_image_loader(
    to_rgb: Callable[[Image.Image], Image.Image] | None = None,
    *,
    retain_bytes: bool = False,
) -> ImageLoader:
    global _shared_image_loader
    if _shared_image_loader is None:
        _shared_image_loader = (
            ImageLoader(retain_bytes=retain_bytes)
            if to_rgb is None
            else ImageLoader(to_rgb=to_rgb, retain_bytes=retain_bytes)
        )
        logger.info(
            "DynamoMediaConnector: shared ImageLoader initialized (cache_size=%d)",
            _shared_image_loader._cache_size,
        )
    return _shared_image_loader


def _get_shared_inkling2_image_loader() -> ImageLoader:
    global _shared_inkling2_image_loader
    if _shared_inkling2_image_loader is None:
        _shared_inkling2_image_loader = ImageLoader(to_rgb=inkling2_rgb)
        logger.info(
            "DynamoMediaConnector: shared Inkling 2 ImageLoader initialized (cache_size=%d)",
            _shared_inkling2_image_loader._cache_size,
        )
    return _shared_inkling2_image_loader


def configure_vllm_media_connector(model_config: Any = None) -> None:
    """Register ``DynamoMediaConnector`` and tag model-specific RGB decoding."""
    if os.environ.get("VLLM_MEDIA_CONNECTOR") != "dynamo":
        os.environ["VLLM_MEDIA_CONNECTOR"] = "dynamo"

    hf_config = getattr(model_config, "hf_config", None)
    if getattr(hf_config, "model_type", None) not in INKLING2_MODEL_TYPES:
        return

    mm_config = getattr(model_config, "multimodal_config", None)
    if mm_config is None:
        return

    media_io_kwargs = dict(getattr(mm_config, "media_io_kwargs", None) or {})
    image_kwargs = dict(media_io_kwargs.get("image") or {})
    image_kwargs[DYNAMO_IMAGE_RGB_PROFILE_KEY] = _INKLING2_RGB_PROFILE
    media_io_kwargs["image"] = image_kwargs
    mm_config.media_io_kwargs = media_io_kwargs


# Lazy registration — only register if vLLM is available.
try:
    from urllib3.util import parse_url
    from vllm.multimodal.media import (
        MEDIA_CONNECTOR_REGISTRY,
        MediaConnector,
        MediaWithBytes,
    )
    from vllm.multimodal.media.audio import AudioMediaIO
    from vllm.multimodal.media.image import ImageMediaIO

    from dynamo.common.multimodal.vllm_image import to_vllm_media, vllm_rgb

    @MEDIA_CONNECTOR_REGISTRY.register("dynamo")
    class DynamoMediaConnector(MediaConnector):
        """MediaConnector that uses dynamo's ImageLoader for image fetching.

        Benefits over the default HTTP connector:
        - In-memory LRU cache (configurable via DYN_MM_IMAGE_CACHE_SIZE)
        - In-flight request deduplication (concurrent requests for the same
          URL share a single fetch task)
        - Async-native with proper cancellation handling
        """

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            image_kwargs = self.media_io_kwargs.get("image") or {}
            self._is_inkling2 = (
                image_kwargs.get(DYNAMO_IMAGE_RGB_PROFILE_KEY) == _INKLING2_RGB_PROFILE
            )
            if self._is_inkling2:
                self._image_loader = _get_shared_inkling2_image_loader()
            else:
                self._image_loader = _get_shared_image_loader(
                    vllm_rgb, retain_bytes=True
                )

        async def fetch_image_async(
            self,
            image_url: str,
            *,
            image_mode: str = "RGB",
        ) -> Image.Image | MediaWithBytes[Image.Image]:
            """Async image fetch via dynamo's ImageLoader with LRU cache."""
            # ImageLoader bypasses the parent's download, so apply vLLM's
            # --allowed-media-domains here, as it does for audio and video.
            url_spec = parse_url(image_url)
            if url_spec.scheme and url_spec.scheme.lower().startswith("http"):
                self._assert_url_in_allowed_media_domains(url_spec)
            # vLLM merges these options from the server config, its renderer
            # and the request. The loader returns RGB, so only the background
            # colour applies here; image_mode keeps its old handling below.
            background = ImageMediaIO(
                **self.media_io_kwargs.get("image", {})
            ).rgba_background_color
            to_rgb: Callable[[Image.Image], Image.Image] | None = None
            if background != (255, 255, 255):
                to_rgb = functools.partial(vllm_rgb, background=background)
            # Wrap standard vLLM RGB loads in MediaWithBytes so vLLM's parser
            # skips a redundant normalize_image() copy and hashes encoded bytes.
            # Inkling2 stays bare PIL (its vLLM processor re-opens original_bytes
            # and already skips generic normalization), and explicit non-RGB
            # calls keep their existing bare-PIL conversion path.
            can_wrap = (
                image_mode == "RGB"
                and not getattr(self, "_is_inkling2", False)
                and type(self._image_loader) is ImageLoader
                and "load_image" not in self._image_loader.__dict__
                and self._image_loader.retain_bytes
                and self._image_loader.to_rgb is vllm_rgb
            )
            try:
                if can_wrap:
                    loaded = await self._image_loader.load_image_with_bytes(
                        image_url, to_rgb=to_rgb
                    )
                    return to_vllm_media(loaded, background=background)
                img = await self._image_loader.load_image(image_url, to_rgb=to_rgb)
            except (UrlValidationError, HttpStatusError, HttpConfigurationError):
                # These are deliberate client-error verdicts, not signals that
                # another loader should retry the same rejected URL.
                raise
            except (ValueError, FileNotFoundError, OSError) as exc:
                # Fall back to parent for unsupported URL schemes or local
                # file paths that ImageLoader doesn't handle.
                logger.debug(
                    "DynamoMediaConnector: falling back to parent for %s (%s)",
                    image_url[:80],
                    exc,
                )
                return await super().fetch_image_async(image_url, image_mode=image_mode)
            if image_mode != "RGB" and img.mode != image_mode:
                img = img.convert(image_mode)
            return img

        # The sync path, which the renderer does not use, still downloads
        # through vLLM's own client, so only DYN_MM_ALLOW_REMOTE_URLS is
        # checked before it.
        def load_from_url(self, url: str, media_io: Any, **kwargs: Any) -> Any:
            check_remote_url_allowed(url, UrlValidationPolicy.from_env())
            return super().load_from_url(url, media_io, **kwargs)

        async def load_from_url_async(
            self,
            url: str,
            media_io: Any,
            *,
            fetch_timeout: float | None = None,
        ) -> Any:
            """Load audio, video, or an image ImageLoader passed back.

            http(s) media is downloaded with dynamo's fetcher, as AudioLoader
            does: it applies the DYN_MM_* URL rules to every redirect hop,
            while vLLM's own client follows redirects without re-checking
            them. vLLM's media_io still decodes the bytes, so the renderer
            gets the same objects as from the parent. data: URLs and local
            files don't touch the network and stay with the parent, once
            they pass the same checks: DYN_MM_MAX_DATA_URL_MB for a data:
            URL, as ImageLoader applies to images, and DYN_MM_LOCAL_PATH for
            a local file.
            """
            policy = UrlValidationPolicy.from_env()
            await validate_media_url(url, policy)
            if url[:5].lower() == "data:":
                try:
                    return await super().load_from_url_async(
                        url, media_io, fetch_timeout=fetch_timeout
                    )
                except SOUNDFILE_ERRORS as exc:
                    if isinstance(media_io, AudioMediaIO):
                        raise_if_invalid_audio(exc)
                    raise
                except ImportError as exc:
                    if isinstance(media_io, AudioMediaIO):
                        raise_if_not_media(
                            exc, decode_data_uri_head(url, MEDIA_SIGNATURE_BYTES)
                        )
                    raise
            url_spec = parse_url(url)
            if not (url_spec.scheme and url_spec.scheme.lower() in ("http", "https")):
                return await super().load_from_url_async(
                    url, media_io, fetch_timeout=fetch_timeout
                )

            self._assert_url_in_allowed_media_domains(url_spec)
            limits = [
                limit
                for limit in (media_io.get_max_bytes(), max_media_bytes())
                if limit
            ]
            content = await fetch_bytes(
                url,
                fetch_timeout or _DEFAULT_FETCH_TIMEOUT_S,
                policy=policy,
                max_bytes=min(limits) if limits else None,
            )
            try:
                return await asyncio.to_thread(media_io.load_bytes, content)
            except SOUNDFILE_ERRORS as exc:
                if isinstance(media_io, AudioMediaIO):
                    raise_if_invalid_audio(exc)
                raise
            except ImportError as exc:
                if isinstance(media_io, AudioMediaIO):
                    raise_if_not_media(exc, content)
                raise

    logger.debug("Registered 'dynamo' MediaConnector with vLLM")

except ImportError:
    logger.debug("vLLM not available, skipping DynamoMediaConnector registration")
