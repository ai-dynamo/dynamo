# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import io
from contextlib import suppress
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
from dynamo.common.multimodal.media_source import decode_data_uri, describe_media_source


class AudioLoader:
    """Fetch and decode TRT-LLM audio inputs with bounded concurrency."""

    # Limit the float32 waveform to 256 MiB across all channels.
    _MAX_DECODED_SAMPLES = 64 * 1024 * 1024

    def __init__(self, max_bytes: int, url_policy: UrlValidationPolicy) -> None:
        self._max_bytes = max_bytes
        self._url_policy = url_policy
        self._prefetch = asyncio.Semaphore(4)
        self._fetch_slots = asyncio.Semaphore(4)
        self._readers = asyncio.Semaphore(4)

    async def load_audio_batch(
        self, items: Sequence[Any], decode_gate: Optional[DecodeGate] = None
    ) -> list[tuple[Any, int]]:
        """Load clips in input order, with up to four fetches and four readers.

        A single clip can prefetch before acquiring the request's decode slot.
        A batch must never hold that slot while waiting for more prefetch
        capacity, which may all be held by requests waiting for a slot.
        """
        if decode_gate is not None and len(items) == 1:
            async with self._prefetch:
                async with self._fetch_slots:
                    content, source = await self._fetch_audio(items[0])
                await decode_gate()
                async with self._readers:
                    return [await self._decode_audio(content, source)]

        if decode_gate is not None and items:
            await decode_gate()

        async def load_one(item: Any) -> tuple[Any, int]:
            async with self._fetch_slots:
                content, source = await self._fetch_audio(item)
                async with self._readers:
                    return await self._decode_audio(content, source)

        tasks = [asyncio.create_task(load_one(item)) for item in items]
        try:
            return await asyncio.gather(*tasks)
        except (Exception, asyncio.CancelledError):
            # gather does not cancel siblings when one clip fails.
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

    async def _fetch_audio(self, item: Any) -> tuple[bytes, str]:
        url = item.get("Url") if isinstance(item, dict) else item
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
            # Cancelling to_thread cannot interrupt libsndfile. Keep both
            # the reader permit and the request slot until it actually stops.
            read = asyncio.create_task(
                asyncio.to_thread(self._read_bounded, content, source)
            )
            try:
                waveform, sample_rate = await asyncio.shield(read)
            except asyncio.CancelledError:
                # A stop and a client disconnect can both cancel the load.
                drained = asyncio.gather(read, return_exceptions=True)
                while not drained.done():
                    with suppress(asyncio.CancelledError):
                        await asyncio.shield(drained)
                raise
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
