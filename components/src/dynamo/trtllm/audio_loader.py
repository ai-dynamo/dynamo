# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import io
from typing import Any, Optional, Sequence
from urllib.parse import urlparse

import soundfile as sf

from dynamo.common.http import (
    HttpConnectionError,
    HttpStatusError,
    HttpTimeoutError,
    fetch_bytes,
)
from dynamo.common.http.url_validator import (
    UrlValidationError,
    UrlValidationPolicy,
    validate_media_url,
)
from dynamo.common.multimodal.codec_errors import SOUNDFILE_HOST_ERROR_CODES
from dynamo.common.multimodal.image_loader import DecodeGate
from dynamo.common.multimodal.media_source import (
    decode_data_uri,
    describe_media_source,
    drain_on_cancel,
)


def _audio_url(item: Any) -> Any:
    return item.get("Url") if isinstance(item, dict) else item


class AudioLoader:
    """Fetch and decode TRT-LLM audio inputs with bounded concurrency."""

    # Limit the float32 waveform to 256 MiB across all channels.
    _MAX_DECODED_SAMPLES = 64 * 1024 * 1024

    def __init__(self, max_bytes: int, url_policy: UrlValidationPolicy) -> None:
        self._max_bytes = max_bytes
        self._url_policy = url_policy
        self._prefetch = asyncio.Semaphore(4)
        self._prefetch_changed = asyncio.Event()
        self._fetch_slots = asyncio.Semaphore(4)
        self._readers = asyncio.Semaphore(4)

    def _wake_prefetchers(self) -> None:
        # Wake current waiters to recheck both admission and available permits.
        self._prefetch_changed.set()
        self._prefetch_changed.clear()

    async def load_audio_batch(
        self, items: Sequence[Any], decode_gate: Optional[DecodeGate] = None
    ) -> list[tuple[Any, int]]:
        """Load clips in input order, with up to four fetches and four readers.

        The first ready clip admits the request. Other clips can prefetch
        concurrently while there is room, but once admitted a request must
        never wait for prefetchers that need its decode slot.
        """
        # Inline batches already have all their bytes. Avoid expanding
        # multiple base64 payloads while waiting for a slot.
        if (
            decode_gate is not None
            and len(items) > 1
            and all(
                isinstance(url, str) and url.startswith("data:")
                for url in map(_audio_url, items)
            )
        ):
            await decode_gate()
            decode_gate = None

        admitted = False
        admitting = asyncio.Lock()

        async def load_one(index: int, item: Any) -> tuple[Any, int]:
            nonlocal admitted
            if decode_gate is not None:
                # Queue one clip per request. Siblings can take a freed permit
                # until admission, when they bypass the prefetch queue entirely.
                while index and not admitted and self._prefetch.locked():
                    await self._prefetch_changed.wait()
                if not admitted:
                    try:
                        async with self._prefetch:
                            async with self._fetch_slots:
                                content, source = await self._fetch_audio(item)
                            async with admitting:
                                if not admitted:
                                    await decode_gate()
                                    admitted = True
                                    if len(items) > 1:
                                        self._wake_prefetchers()
                            async with self._readers:
                                return await self._decode_audio(content, source)
                    finally:
                        self._wake_prefetchers()

            async with self._fetch_slots:
                content, source = await self._fetch_audio(item)
                async with self._readers:
                    return await self._decode_audio(content, source)

        if len(items) == 1:
            return [await load_one(0, items[0])]
        tasks = [asyncio.create_task(load_one(i, item)) for i, item in enumerate(items)]
        try:
            return await asyncio.gather(*tasks)
        except (Exception, asyncio.CancelledError):
            # gather does not cancel siblings when one clip fails.
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

    async def _fetch_audio(self, item: Any) -> tuple[bytes, str]:
        url = _audio_url(item)
        source = describe_media_source(url) if isinstance(url, str) else "audio item"
        if not isinstance(url, str):
            raise HttpStatusError(400, "Malformed audio_url item", source)
        try:
            normalized_url = await validate_media_url(url, self._url_policy)
            scheme = urlparse(normalized_url).scheme
            if scheme == "data":
                content = decode_data_uri(normalized_url, max_bytes=self._max_bytes)
            elif scheme in ("http", "https"):
                content = await fetch_bytes(
                    normalized_url,
                    30.0,
                    policy=self._url_policy,
                    max_bytes=self._max_bytes,
                )
            else:
                raise HttpStatusError(400, "Unsupported audio URL scheme", source)
        except UrlValidationError as exc:
            raise HttpStatusError(400, str(exc), source) from exc
        except HttpTimeoutError as exc:
            raise HttpStatusError(408, "Timed out loading audio", source) from exc
        except HttpConnectionError as exc:
            raise HttpStatusError(400, "Could not load audio URL", source) from exc
        return content, source

    async def _decode_audio(self, content: bytes, source: str) -> tuple[Any, int]:
        try:
            waveform, sample_rate = await drain_on_cancel(
                asyncio.to_thread(self._read_bounded, content, source)
            )
            if waveform.size == 0 or sample_rate <= 0 or waveform.ndim not in (1, 2):
                raise ValueError("Audio has no decodable samples")
            return waveform, sample_rate
        except (RuntimeError, ValueError) as exc:
            if (
                isinstance(exc, sf.LibsndfileError)
                and exc.code in SOUNDFILE_HOST_ERROR_CODES
            ):
                raise
            raise HttpStatusError(400, "Invalid audio data", source) from exc

    def _read_bounded(self, content: bytes, source: str) -> tuple[Any, int]:
        # Compressed audio can expand far beyond the encoded byte limit.
        with sf.SoundFile(io.BytesIO(content)) as audio:
            max_frames = self._MAX_DECODED_SAMPLES // audio.channels
            waveform = audio.read(frames=max_frames + 1, dtype="float32")
            if len(waveform) > max_frames:
                raise HttpStatusError(400, "Audio is too long", source)
            return waveform, audio.samplerate
