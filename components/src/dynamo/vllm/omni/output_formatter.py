# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Convert vLLM-Omni stage outputs into Dynamo protocol responses.

``OutputFormatter`` is the caller entry point. Construct it once for a model and
pass each engine stage to ``await format(...)``. It dispatches on
``stage_output.final_output_type`` using this stage contract:

* ``"text"`` reads the stage's own ``outputs`` and the optional ``previous_text``
  context.
* ``"image"`` or ``"video"`` reads ``images``. Supply ``request_type`` to
  distinguish image, video, and chat-completion responses because a video
  diffusion stage may be labelled ``"image"``.
* ``"audio"`` reads ``multimodal_output``. Video stages may also use that mapping
  for video, audio, frame-rate, and sample-rate data.

A typical one-stage call is::

    formatter = OutputFormatter(model_name, media_fs, media_http_url)
    response = await formatter.format(
        stage_output,
        request_id,
        request_type=request_type,
        response_format="b64_json",
    )

The common context keys are ``response_format``, ``output_format``, ``fps``,
``speed``, and the audio state objects. URL responses require a writable
``media_fs``; ``media_http_url`` optionally rewrites the returned public URL.

Audio state belongs to one request. For streaming, pass the same
``AudioStreamState`` to every stage as ``audio_stream_state``. For one final
non-streaming response, pass one ``AudioAggregateState`` as
``audio_aggregate_state`` to every stage, then call ``await finish_audio(...)``
with that state after the engine finishes.

A video stage can also be delivered as a CMAF stream: ``stream_cmaf(...)`` is
an async generator of tagged ``NvVideosResponse`` mappings, one per frame of the
stream, for the frontend's CMAF route. It raises on failure; see DEP 0017.

Formatters return serialized response mappings, or ``None`` when a stage has no
response to emit. Invalid request options may raise ``ValueError``;
media-processing failures are normally represented by a modality response with
``status="failed"``.

The formatters are independent of engine construction and model loading, so
aggregated handlers, disaggregated routers, and tests can share them.
"""

import asyncio
import base64
import contextlib
import logging
import struct
import time
import uuid
from collections.abc import Mapping
from contextlib import aclosing
from dataclasses import dataclass, field
from io import BytesIO
from typing import Any, AsyncGenerator, Dict, Literal, Optional, cast

import numpy as np
import soundfile as sf
import torch
from PIL import Image

try:
    from vllm_omni.diffusion.utils.media_utils import mux_video_audio_bytes
except (ImportError, OSError):
    mux_video_audio_bytes = None  # type: ignore[assignment]

from dynamo.common.protocols.audio_protocol import AudioData, NvAudioSpeechResponse
from dynamo.common.protocols.image_protocol import (
    ImageAccounting,
    ImageData,
    ImagesResponseNvExt,
    NvImagesResponse,
)
from dynamo.common.protocols.video_protocol import NvVideosResponse, VideoData
from dynamo.common.storage import upload_to_fs
from dynamo.common.utils.cmaf_encoder import StreamingCmafEncoder, check_cmaf_ready
from dynamo.common.utils.cmaf_video import (
    CMAF_INIT_TAG,
    CMAF_METADATA_TAG,
    cmaf_gop_frames,
    cmaf_segment_seconds,
    iter_cmaf_chunks,
    metadata_bytes,
)
from dynamo.common.utils.engine_response import normalize_finish_reason
from dynamo.common.utils.output_modalities import RequestType
from dynamo.common.utils.video_utils import (
    encode_to_video_bytes,
    frames_to_numpy,
    normalize_video_frames,
)
from dynamo.vllm.handlers import build_prompt_tokens_details
from dynamo.vllm.omni.utils import is_empty_payload

logger = logging.getLogger(__name__)

DEFAULT_AUDIO_SAMPLE_RATE = 24000

# The encodings this handler writes, which are the values of
# `NvImagesResponse.output_format`. `_normalize_image_output_options` returns
# one of them, so the response model accepts what it returns.
ImageOutputFormat = Literal["png", "jpeg", "webp"]

_IMAGE_OUTPUT_FORMATS = {
    "png": ("PNG", "png", "image/png"),
    "jpeg": ("JPEG", "jpg", "image/jpeg"),
    "webp": ("WEBP", "webp", "image/webp"),
}


def _normalize_image_output_options(
    output_format: str | None,
    response_format: str | None,
    *,
    quality: str | None = None,
    background: str | None = None,
) -> ImageOutputFormat:
    if response_format not in (None, "url", "b64_json"):
        raise ValueError(
            f"Unsupported response_format: {response_format!r}; "
            "expected 'url' or 'b64_json'"
        )
    if quality is not None:
        raise ValueError(
            "quality is not supported by the Dynamo vLLM-Omni image handler"
        )
    if background is not None:
        raise ValueError(
            "background is not supported by the Dynamo vLLM-Omni image handler"
        )

    if output_format is None:
        return "png"
    if not isinstance(output_format, str):
        raise ValueError("output_format must be 'png', 'jpeg', or 'webp'")

    normalized = output_format.lower()
    if normalized not in _IMAGE_OUTPUT_FORMATS:
        raise ValueError(
            f"Unsupported output_format: {output_format!r}; "
            "expected 'png', 'jpeg', or 'webp'"
        )
    return cast(ImageOutputFormat, normalized)


def _resolved_image_size(images: list) -> str | None:
    dimensions = []
    for image in images:
        size = getattr(image, "size", None)
        if (
            not isinstance(size, tuple)
            or len(size) != 2
            or any(type(value) is not int or value <= 0 for value in size)
        ):
            return None
        dimensions.append(size)

    if not dimensions or any(size != dimensions[0] for size in dimensions[1:]):
        return None

    width, height = dimensions[0]
    return f"{width}x{height}"


@dataclass
class AudioStreamState:
    """Request-local state for incremental audio output."""

    emitted_chunks: int = 0
    sample_rate: int | None = None
    num_channels: int | None = None
    channel_axis: int | None = None


@dataclass
class AudioAggregateState:
    """Request-local raw audio accumulated for one final encode."""

    chunks: list[np.ndarray] = field(default_factory=list)
    sample_rate: int | None = None
    emitted_chunks: int = 0
    num_channels: int | None = None
    channel_axis: int | None = None
    cumulative: bool = False
    """Each payload is a snapshot of the whole waveform decoded so far.

    Set from the output kind the engine was actually given, not from the model:
    ``RequestOutputKind.CUMULATIVE`` consolidates the accumulated audio on every
    step and drains nothing, so the snapshots must be de-duplicated to the
    longest one rather than concatenated, while ``DELTA`` drains what it emits
    and yields disjoint pieces that must all be kept. See
    ``utils.audio_output_is_cumulative``, which the handler uses to fill this in.
    """


class TextFormatter:
    """Formats LLM text output as OpenAI chat completion chunks."""

    def __init__(self, model_name: str) -> None:
        """Initialize a text formatter.

        Args:
            model_name: Model identifier included in response chunks.

        Returns:
            None.
        """
        self._model_name = model_name

    def format(
        self,
        request_output: Any,
        request_id: str,
        *,
        previous_text: str = "",
    ) -> Dict[str, Any] | None:
        """Format the next text delta as a chat-completion chunk.

        Args:
            request_output: vLLM request output containing generated choices.
            request_id: Identifier included in the response chunk.
            previous_text: Text already emitted for this request.

        Returns:
            Dict[str, Any] | None: Formatted chunk or an engine-output error chunk.

        Raises:
            AttributeError: If the request output lacks required choice fields.
        """
        if not request_output.outputs:
            return _error_chunk(request_id, self._model_name, "No outputs from engine")

        output = request_output.outputs[0]
        delta_text = output.text[len(previous_text) :]

        chunk: Dict[str, Any] = {
            "id": request_id,
            "created": int(time.time()),
            "object": "chat.completion.chunk",
            "model": self._model_name,
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": delta_text},
                    "finish_reason": (
                        normalize_finish_reason(output.finish_reason)
                        if output.finish_reason
                        else None
                    ),
                }
            ],
        }

        if output.finish_reason:
            chunk["usage"] = _build_completion_usage(request_output)

        return chunk


class DiffusionFormatter:
    """Formats diffusion output (images/video frames) for the frontend.

    Handles both image and video — routes by request_type since vllm-omni
    reports final_output_type="image" for all diffusion outputs.
    """

    def __init__(
        self,
        model_name: str,
        media_fs: Any,
        media_http_url: Optional[str],
        default_fps: int = 16,
        image_png_compression_level: int = 6,
    ) -> None:
        """Initialize a diffusion formatter.

        Args:
            model_name: Model identifier included in responses.
            media_fs: Storage backend used for URL responses.
            media_http_url: Public base URL for stored media.
            default_fps: Frame rate used when output metadata omits one.
            image_png_compression_level: Lossless PNG compression level (0-9).

        Returns:
            None.
        """
        self._model_name = model_name
        self._media_fs = media_fs
        self._media_http_url = media_http_url
        self._default_fps = default_fps
        self._image_png_compression_level = image_png_compression_level

    async def format(
        self, stage_output: Any, request_id: str, *, request_type: Any, **ctx: Any
    ) -> Dict[str, Any] | None:
        """Format a diffusion stage output as an image or video response.

        Args:
            stage_output: vLLM-Omni stage output containing generated media.
            request_id: Identifier included in the response.
            request_type: Request kind used to distinguish image and video output.
            **ctx: Response format, output format, frame-rate overrides, and
                the image accounting inputs ``input_images`` and
                ``num_inference_steps``.

        Returns:
            Dict[str, Any] | None: Formatted response, or ``None`` for empty images.

        Raises:
            ValueError: If an image or video response option is unsupported.
        """
        images = (
            stage_output.images if hasattr(stage_output, "images") else stage_output
        )

        if request_type == RequestType.VIDEO_GENERATION:
            return await self._encode_video(
                images,
                request_id,
                multimodal_output=self._extract_multimodal_output(stage_output),
                fps=ctx.get("fps", self._default_fps),
                response_format=ctx.get("response_format"),
                output_format=ctx.get("output_format"),
            )
        if is_empty_payload(images):
            return None
        return await self._encode_image(
            images,
            request_id,
            request_type=request_type,
            response_format=ctx.get("response_format"),
            output_format=ctx.get("output_format"),
            input_images=ctx.get("input_images", 0),
            num_inference_steps=ctx.get("num_inference_steps"),
        )

    async def _encode_video(
        self,
        images: Any,
        request_id: str,
        fps: int,
        multimodal_output: dict[str, Any] | None = None,
        response_format: Optional[str] = None,
        output_format: Optional[str] = None,
    ) -> Dict[str, Any] | None:
        """Encode generated frames and optional audio as video responses.

        Args:
            images: Primary generated video-frame payload.
            request_id: Identifier included in the response and storage path.
            fps: Positive fallback frame rate when metadata does not provide one.
            multimodal_output: Optional video, audio, and encoding metadata.
            response_format: ``"url"`` or ``"b64_json"`` output representation.
            output_format: Video container format; currently only ``"mp4"``.

        Returns:
            Dict[str, Any] | None: Completed response, or a failed response for
                invalid media metadata, mismatched durations, or encoding errors.

        Raises:
            ValueError: If the response or output format is unsupported.
        """
        output_format = output_format or "mp4"
        response_format = response_format or "url"
        if response_format not in ("url", "b64_json"):
            raise ValueError(
                f"Unsupported response_format: {response_format!r}; expected 'url' or 'b64_json'"
            )
        if output_format != "mp4":
            raise ValueError(
                f"Unsupported output_format: {output_format!r}; only 'mp4' is supported"
            )
        try:
            start_time = time.time()
            multimodal_output = multimodal_output or {}
            videos, resolved_fps = self._resolve_video_outputs(
                images, multimodal_output, fps
            )
            audio_sample_rate = self._resolve_audio_sample_rate(multimodal_output)
            audio_outputs = self._split_audio_outputs(
                multimodal_output.get("audio"), len(videos)
            )

            data = []
            for index, (video, audio) in enumerate(
                zip(videos, audio_outputs, strict=True)
            ):
                frames_np = self._video_to_numpy_frames(video)
                if audio is None:
                    # The codec-compliant standard image retains its existing
                    # royalty-free VP9 path for silent video models.
                    video_bytes = await asyncio.to_thread(
                        encode_to_video_bytes,
                        frames_np,
                        fps=resolved_fps,
                        output_format=output_format,
                    )
                else:
                    if mux_video_audio_bytes is None:
                        raise RuntimeError(
                            "Generated audio requires PyAV with H.264 and AAC encoders; "
                            "use the video-audio codec overlay"
                        )
                    audio_np = self._audio_to_numpy(audio)
                    if audio_np.ndim in (1, 2):
                        # Match the muxer's channel-first/channel-last normalization.
                        audio_sample_count = max(audio_np.shape)
                        video_duration_s = frames_np.shape[0] / resolved_fps
                        audio_duration_s = audio_sample_count / audio_sample_rate
                        duration_tolerance_s = (
                            1.0 / resolved_fps + 1.0 / audio_sample_rate
                        )
                        if (
                            abs(video_duration_s - audio_duration_s)
                            > duration_tolerance_s
                        ):
                            raise ValueError(
                                "Audio/video duration mismatch: "
                                f"video={video_duration_s:.3f}s, "
                                f"audio={audio_duration_s:.3f}s, "
                                f"tolerance={duration_tolerance_s:.3f}s"
                            )
                    video_bytes = await asyncio.to_thread(
                        mux_video_audio_bytes,
                        frames_np,
                        audio_np,
                        fps=float(resolved_fps),
                        audio_sample_rate=audio_sample_rate,
                    )

                video_data = VideoData(
                    output_format=output_format,
                    fps=resolved_fps,
                    audio_sample_rate=audio_sample_rate if audio is not None else None,
                )
                if response_format == "b64_json":
                    video_data.b64_json = base64.b64encode(video_bytes).decode("utf-8")
                else:
                    filename = (
                        f"videos/{request_id}.{output_format}"
                        if len(videos) == 1
                        else f"videos/{request_id}/{index}.{output_format}"
                    )
                    video_data.url = await upload_to_fs(
                        self._media_fs,
                        filename,
                        video_bytes,
                        self._media_http_url,
                    )
                data.append(video_data)

            return NvVideosResponse(
                id=request_id,
                object="video",
                model=self._model_name,
                status="completed",
                progress=100,
                created=int(time.time()),
                data=data,
                inference_time_s=time.time() - start_time,
            ).model_dump()
        except Exception as e:
            logger.error("Failed to encode video for request %s: %s", request_id, e)
            return NvVideosResponse(
                id=request_id,
                object="video",
                model=self._model_name,
                status="failed",
                progress=0,
                created=int(time.time()),
                data=[],
                error=str(e),
            ).model_dump()

    def _resolve_video_outputs(
        self, images: Any, multimodal_output: dict[str, Any], fps: Any
    ) -> tuple[list[Any], int]:
        """Select the generated videos and their frame rate from a stage output.

        The one place that decides which payload is the video and what rate it
        plays at, shared by the batch response and the CMAF stream so both
        deliver the same clip.

        Args:
            images: Primary generated video-frame payload.
            multimodal_output: Metadata that may carry the video payload when
                ``images`` is empty, and the authoritative output frame rate.
            fps: Fallback frame rate when the metadata does not provide one.

        Returns:
            tuple[list[Any], int]: The individual videos and a positive frame rate.

        Raises:
            ValueError: If there is no video, or no positive frame rate.
        """
        videos = self._split_video_outputs(images, multimodal_output)
        if not videos:
            raise ValueError("No video outputs found in generation result")
        resolved_fps = self._resolve_int_metadata(multimodal_output, "fps", "video")
        if resolved_fps is None:
            resolved_fps = self._coerce_positive_int(fps)
        if resolved_fps is None:
            raise ValueError(f"Video fps must be greater than zero, got {fps!r}")
        return videos, resolved_fps

    @staticmethod
    def _extract_multimodal_output(stage_output: Any) -> dict[str, Any]:
        """Extract multimodal metadata from a stage output.

        Args:
            stage_output: vLLM-Omni stage result or compatibility wrapper.

        Returns:
            dict[str, Any]: A shallow metadata copy, or an empty dictionary.
        """
        multimodal_output = getattr(stage_output, "multimodal_output", None)
        if isinstance(multimodal_output, Mapping):
            return dict(multimodal_output)

        request_output = getattr(stage_output, "request_output", None)
        if isinstance(request_output, dict):
            multimodal_output = request_output.get("multimodal_output")
            if multimodal_output is None:
                multimodal_output = request_output.get("_multimodal_output")
        elif request_output is not None:
            multimodal_output = getattr(request_output, "multimodal_output", None)
            if multimodal_output is None:
                multimodal_output = getattr(request_output, "_multimodal_output", None)
        return dict(multimodal_output) if isinstance(multimodal_output, Mapping) else {}

    @staticmethod
    def _split_video_outputs(
        images: Any, multimodal_output: dict[str, Any]
    ) -> list[Any]:
        """Separate a batched diffusion payload into individual videos.

        Args:
            images: Primary video-frame payload from the stage output.
            multimodal_output: Metadata that may contain a fallback video payload.

        Returns:
            list[Any]: Individual video payloads, or an empty list when absent.

        Raises:
            ValueError: If a list mixes incompatible batched video payloads.
        """
        videos = images
        if is_empty_payload(videos):
            videos = multimodal_output.get("video")
        if videos is None:
            return []
        if isinstance(videos, (np.ndarray, torch.Tensor)):
            if videos.ndim == 5:
                return [videos[index] for index in range(videos.shape[0])]
            return [videos]
        if isinstance(videos, (list, tuple)):
            videos = list(videos)
            if not videos:
                return []
            first = videos[0]
            if isinstance(first, (np.ndarray, torch.Tensor)) and first.ndim == 5:
                flattened: list[Any] = []
                for batch in videos:
                    if (
                        not isinstance(batch, (np.ndarray, torch.Tensor))
                        or batch.ndim != 5
                    ):
                        raise ValueError("Video output batches must all be 5-D")
                    flattened.extend(batch[index] for index in range(batch.shape[0]))
                return flattened
            if isinstance(first, (np.ndarray, torch.Tensor)) and first.ndim == 4:
                return videos
            if isinstance(first, list):
                return videos
            return [videos]
        return [videos]

    @staticmethod
    def _video_to_numpy_frames(video: Any) -> np.ndarray:
        """Normalize one video to uint8 ``(frames, height, width, channels)``.

        Args:
            video: Video tensor, array, or sequence of image frames.

        Returns:
            np.ndarray: Contiguous FHWC frames with uint8 RGB values.

        Raises:
            ValueError: If frames are empty, inconsistent, or use an unsupported layout.
        """
        if isinstance(video, torch.Tensor):
            video = video.detach().float().cpu().numpy()

        if isinstance(video, np.ndarray):
            if video.ndim == 3:
                video = video[None, ...]
            if video.ndim != 4:
                raise ValueError(
                    f"Expected a 4-D video tensor, got shape {video.shape}"
                )
            if video.shape[-1] in (1, 3, 4):
                frames = video
            else:
                is_cfhw = video.shape[0] in (1, 3, 4)
                is_fchw = video.shape[1] in (1, 3, 4)
                if is_cfhw and is_fchw:
                    raise ValueError(
                        "Ambiguous channel-first video tensor; expected an "
                        "unambiguous CFHW or FCHW shape, "
                        f"got {video.shape}"
                    )
                if is_cfhw:
                    frames = video.transpose(1, 2, 3, 0)
                elif is_fchw:
                    frames = video.transpose(0, 2, 3, 1)
                else:
                    raise ValueError(
                        "Video tensor must use CFHW, FCHW, or FHWC channel layout, "
                        f"got shape {video.shape}"
                    )
            if frames.shape[-1] == 1:
                frames = np.repeat(frames, 3, axis=-1)
            elif frames.shape[-1] == 4:
                frames = frames[..., :3]
            if np.issubdtype(frames.dtype, np.floating) and frames.min(initial=0.0) < 0:
                frames = (frames + 1.0) / 2.0
            return frames_to_numpy(list(np.ascontiguousarray(frames)))

        frames = normalize_video_frames(video if isinstance(video, list) else [video])
        normalized = []
        for frame in frames:
            if isinstance(frame, torch.Tensor):
                frame = frame.detach().float().cpu().numpy()
            if isinstance(frame, np.ndarray) and frame.ndim == 3:
                if frame.shape[-1] in (1, 3, 4):
                    pass
                elif frame.shape[0] in (1, 3, 4):
                    frame = frame.transpose(1, 2, 0)
                else:
                    raise ValueError(
                        "Video frame must use CHW or HWC channel layout, "
                        f"got shape {frame.shape}"
                    )
                if frame.shape[-1] == 1:
                    frame = np.repeat(frame, 3, axis=-1)
                elif frame.shape[-1] == 4:
                    frame = frame[..., :3]
                if (
                    np.issubdtype(frame.dtype, np.floating)
                    and frame.min(initial=0.0) < 0
                ):
                    frame = (frame + 1.0) / 2.0
            normalized.append(frame)
        return frames_to_numpy(normalized)

    @staticmethod
    def _split_audio_outputs(audio: Any, expected_count: int) -> list[Any | None]:
        """Align generated audio payloads with their corresponding videos.

        Args:
            audio: Batched or per-video audio payload.
            expected_count: Number of video outputs requiring audio entries.

        Returns:
            list[Any | None]: One audio payload or ``None`` for each video.

        Raises:
            ValueError: If the audio payload count does not match the video count.
        """
        if audio is None:
            return [None] * expected_count
        if isinstance(audio, (np.ndarray, torch.Tensor)):
            if audio.ndim >= 3:
                if audio.shape[0] != expected_count:
                    raise ValueError(
                        f"Expected {expected_count} audio output(s) for "
                        f"{expected_count} videos"
                    )
                return [audio[index] for index in range(expected_count)]
            if expected_count == 1:
                return [audio]
        if isinstance(audio, (list, tuple)):
            if len(audio) == expected_count:
                return list(audio)
            if expected_count == 1:
                return [audio]
        raise ValueError(
            f"Expected {expected_count} audio output(s) for {expected_count} videos"
        )

    @staticmethod
    def _audio_to_numpy(audio: Any) -> np.ndarray:
        """Convert an audio payload to a float32 NumPy array.

        Args:
            audio: Tensor, array, or array-like audio samples.

        Returns:
            np.ndarray: Audio samples represented as float32 values.

        Raises:
            TypeError: If the payload cannot be interpreted as an array.
            ValueError: If the payload cannot be converted to float32 values.
        """
        if isinstance(audio, torch.Tensor):
            return audio.detach().float().cpu().numpy()
        if isinstance(audio, np.ndarray):
            return audio.astype(np.float32, copy=False)
        return np.asarray(audio, dtype=np.float32)

    @staticmethod
    def _resolve_int_metadata(
        multimodal_output: dict[str, Any],
        key: str,
        metadata_section: str,
        metadata_key: str | None = None,
    ) -> int | None:
        """Resolve positive numeric metadata rounded to the nearest integer.

        Args:
            multimodal_output: Multimodal payload containing optional metadata.
            key: Top-level metadata key to inspect first.
            metadata_section: Nested section under the ``metadata`` field.
            metadata_key: Nested key, defaulting to the top-level key.

        Returns:
            int | None: Positive resolved value, or ``None`` when absent or invalid.

        Raises:
            RuntimeError: If tensor metadata contains more than one value.
            OverflowError: If a non-finite numeric value cannot be converted.
        """
        value = multimodal_output.get(key)
        if value is None:
            metadata = multimodal_output.get("metadata")
            if isinstance(metadata, Mapping):
                section = metadata.get(metadata_section)
                if isinstance(section, Mapping):
                    value = section.get(metadata_key or key)
        if value is None:
            return None
        return DiffusionFormatter._coerce_positive_int(value)

    def _resolve_audio_sample_rate(self, multimodal_output: dict[str, Any]) -> int:
        """Resolve an audio sample rate from known metadata aliases.

        Args:
            multimodal_output: Multimodal payload containing audio metadata.

        Returns:
            int: Positive sample rate, or the default when none is valid.

        Raises:
            RuntimeError: If tensor metadata contains more than one value.
            OverflowError: If a non-finite numeric value cannot be converted.
        """
        for key in ("audio_sample_rate", "sample_rate", "sampling_rate", "sr"):
            sample_rate = self._coerce_positive_int(multimodal_output.get(key))
            if sample_rate is not None:
                return sample_rate

        metadata = multimodal_output.get("metadata")
        audio_metadata = (
            metadata.get("audio") if isinstance(metadata, Mapping) else None
        )
        if isinstance(audio_metadata, Mapping):
            for key in (
                "audio_sample_rate",
                "sample_rate",
                "sampling_rate",
                "sr",
            ):
                sample_rate = self._coerce_positive_int(audio_metadata.get(key))
                if sample_rate is not None:
                    return sample_rate

        return DEFAULT_AUDIO_SAMPLE_RATE

    @staticmethod
    def _coerce_positive_int(value: Any) -> int | None:
        """Round a scalar value to a positive integer when possible.

        Args:
            value: Scalar-like value to convert.

        Returns:
            int | None: Positive integer value, or ``None`` when invalid.

        Raises:
            RuntimeError: If a tensor contains more than one value.
            OverflowError: If a non-finite numeric value cannot be converted.
        """
        if value is None:
            return None
        try:
            scalar = value.item() if hasattr(value, "item") else value
            resolved = round(float(scalar))
        except (TypeError, ValueError):
            return None
        return resolved if resolved > 0 else None

    # ------------------------------------------------------------------
    # CMAF streaming
    # ------------------------------------------------------------------

    def cmaf_frame(
        self,
        request_id: str,
        tag: str,
        payload: bytes,
        *,
        progress: int = 0,
    ) -> Dict[str, Any]:
        """Wrap one CMAF payload in the tagged response the frontend reads.

        The payload is base64-encoded for the internal hop only, as the MJPEG
        stream route already does; the frontend emits the raw bytes.

        Args:
            request_id: Identifier included in the response.
            tag: CMAF frame tag from :mod:`dynamo.common.utils.cmaf_video`.
            payload: The frame's bytes.
            progress: Share of the clip handed to the encoder so far (0-100).

        Returns:
            Dict[str, Any]: Serialized ``NvVideosResponse`` carrying the tag.
        """
        return NvVideosResponse(
            id=request_id,
            object="video",
            model=self._model_name,
            status="completed",
            progress=progress,
            created=int(time.time()),
            data=[
                VideoData(
                    output_format="mp4",
                    b64_json=base64.b64encode(payload).decode("utf-8"),
                )
            ],
            cmaf=tag,
        ).model_dump()

    def cmaf_error(self, request_id: str, message: str) -> Dict[str, Any]:
        """Terminal error response for the CMAF stream.

        Shaped as a failed ``NvVideosResponse`` because that is what the
        frontend deserializes on this route; a bare end of stream is never
        acceptable after a failure, since it is indistinguishable from success.

        Args:
            request_id: Identifier included in the response.
            message: What went wrong, in text that is safe to show the client:
                the frontend puts it in the ``error`` frame as it is.

        Returns:
            Dict[str, Any]: Serialized failed ``NvVideosResponse``.
        """
        return NvVideosResponse(
            id=request_id,
            object="video",
            model=self._model_name,
            status="failed",
            progress=0,
            created=int(time.time()),
            data=[],
            error=message,
        ).model_dump()

    async def stream_cmaf(
        self,
        stage_output: Any,
        request_id: str,
        *,
        fps: Any = None,
        gop_frames: Optional[int] = None,
        cancelled: Any = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Encode a generated clip as a CMAF stream, yielding tagged frames.

        The clip is already complete when this runs: what streams is the encode
        and the delivery. One ffmpeg session covers the whole clip, fed a
        segment at a time, so the muxer authors a single continuous timeline.
        Output the engine emits while it is still generating is not consumed
        yet: a partial output is refused, because a session per chunk would
        hand the client a new init segment and restart the segment numbers
        with every chunk.

        The video and its frame rate are selected exactly as the batch response
        selects them (``_resolve_video_outputs``), so the stream plays the same
        clip at the same rate. A CMAF stream carries one video track: a stage
        that generated several videos is refused, and generated audio is not
        carried.

        Args:
            stage_output: vLLM-Omni stage output containing the generated video.
            request_id: Identifier included in every frame.
            fps: Fallback frame rate when the output metadata does not provide one.
            gop_frames: Frames per segment; defaults to ``DYN_CMAF_GOP_FRAMES``.
            cancelled: Zero-argument callable returning an awaitable that
                resolves when the request is cancelled, such as
                ``context.async_killed_or_stopped``. The encode session is
                torn down as soon as it does, and the stream ends.
                Generation is already over by then, so nothing else observes
                the cancellation, and a consumer that stopped pulling frames
                cannot be relied on to close this generator promptly.

        Yields:
            Dict[str, Any]: ``cmaf:metadata``, then ``cmaf:init``, then one
                ``cmaf:segment:{n}`` per segment.

        Raises:
            ValueError: If the stage carries no video, more than one, or no
                positive frame rate.
            RuntimeError: If the stage output is a partial one, or the encoder
                cannot start or fails. The caller turns this into the stream's
                terminal error; nothing is swallowed here.
        """
        if getattr(stage_output, "finished", True) is False:
            raise RuntimeError(
                "CMAF streaming needs the complete clip, but the engine returned "
                "a partial video output. vLLM-Omni's streaming_output is not "
                "supported on the CMAF route; disable it in the stage config."
            )
        images = (
            stage_output.images if hasattr(stage_output, "images") else stage_output
        )
        multimodal_output = self._extract_multimodal_output(stage_output)
        videos, resolved_fps = self._resolve_video_outputs(
            images, multimodal_output, fps if fps is not None else self._default_fps
        )
        if len(videos) != 1:
            raise ValueError(
                f"CMAF streaming carries one video per request, got {len(videos)}"
            )
        if multimodal_output.get("audio") is not None:
            logger.warning(
                "CMAF stream %s: generated audio is not carried; "
                "the stream has a single video track",
                request_id,
            )
        gop = int(gop_frames if gop_frames is not None else cmaf_gop_frames())
        start_time = time.time()

        frames = await asyncio.to_thread(self._video_to_numpy_frames, videos[0])
        total, height, width, _ = frames.shape
        segment_count = (total + gop - 1) // gop

        encoder = StreamingCmafEncoder(resolved_fps, width, height, gop_frames=gop)
        await encoder.start()
        request_cancelled = False

        async def stop_when_cancelled() -> None:
            """Tear the encode session down once the request is cancelled."""
            nonlocal request_cancelled
            await cancelled()
            request_cancelled = True
            logger.info(
                "CMAF stream %s: request cancelled, stopping the encoder", request_id
            )
            await encoder.aclose()

        watcher = (
            asyncio.create_task(stop_when_cancelled())
            if cancelled is not None
            else None
        )
        logger.info(
            "CMAF stream %s: %d frame(s) %dx%d @ %d fps -> %d segment(s) of %d",
            request_id,
            total,
            width,
            height,
            resolved_fps,
            segment_count,
            gop,
        )
        metadata_sent = False

        def frames_for(tag: str, payload: bytes, progress: int) -> list:
            """The response frames one encoder fragment turns into.

            The codec string comes from the init segment, so metadata can only
            be built once it exists -- yet it still has to reach the client
            first. push() only drains output ffmpeg has already written, so
            the init segment may not surface until finish(); the metadata has
            to lead it wherever it appears.
            """
            nonlocal metadata_sent
            out = []
            if tag == CMAF_INIT_TAG and not metadata_sent:
                out.append(
                    self.cmaf_frame(
                        request_id,
                        CMAF_METADATA_TAG,
                        metadata_bytes(
                            video_codec=encoder.codec_string(),
                            width=width,
                            height=height,
                            fps=resolved_fps,
                            target_duration=cmaf_segment_seconds(resolved_fps, gop),
                            segment_count=segment_count,
                        ),
                    )
                )
                metadata_sent = True
            out.append(self.cmaf_frame(request_id, tag, payload, progress=progress))
            return out

        pushed = 0
        try:
            for chunk in iter_cmaf_chunks(frames, gop):
                pushed += len(chunk)
                progress = min(99, 99 * pushed // max(total, 1))
                async for tag, payload in encoder.push(chunk):
                    for frame in frames_for(tag, payload, progress):
                        yield frame

            # A fragmented muxer cannot close the last fragment until the input
            # ends, so finish() is what produces it.
            async for tag, payload in encoder.finish():
                for frame in frames_for(tag, payload, 99):
                    yield frame
        except RuntimeError:
            if request_cancelled:
                # The watcher tore the session down on purpose; the failure it
                # caused in push()/finish() is the cancellation, not an error.
                return
            raise
        finally:
            # Also reached when the consumer goes away mid-stream: the generator
            # is closed and ffmpeg must not outlive the request.
            if watcher is not None:
                if not watcher.done():
                    watcher.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await watcher
            await encoder.aclose()
        logger.info(
            "CMAF stream %s complete in %.2fs", request_id, time.time() - start_time
        )

    async def _encode_image(
        self,
        images: list,
        request_id: str,
        *,
        request_type: Any,
        response_format: Optional[str] = None,
        output_format: Optional[str] = None,
        input_images: int = 0,
        num_inference_steps: int | None = None,
    ) -> Dict[str, Any] | None:
        """Encode generated images for chat or image-generation responses.

        Args:
            images: Generated image objects to encode.
            request_id: Identifier included in the response and storage path.
            request_type: Request kind selecting the response schema.
            response_format: ``"url"`` or ``"b64_json"`` output representation.
            output_format: ``"png"``, ``"jpeg"``, or ``"webp"`` encoding.
            input_images: Reference images the request consumed, reported as
                image accounting on an image-generation response.
            num_inference_steps: The step count the request asked for, or
                ``None`` when the model default applied. vLLM-Omni's stage
                output does not carry the count the engine ran.

        Returns:
            Dict[str, Any] | None: Formatted response or ``None`` for other request kinds.

        Raises:
            ValueError: If the response format is unsupported.
            OSError: If an image cannot be encoded or uploaded.
        """
        image_format = _normalize_image_output_options(output_format, response_format)
        if is_empty_payload(images):
            return _error_chunk(request_id, self._model_name, "No images generated")

        data_urls = await self._prepare_images(
            images, request_id, response_format, image_format
        )

        if request_type == RequestType.CHAT_COMPLETION:
            return {
                "id": request_id,
                "created": int(time.time()),
                "object": "chat.completion.chunk",
                "model": self._model_name,
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "content": [
                                {"type": "image_url", "image_url": {"url": u}}
                                for u in data_urls
                            ],
                        },
                        "finish_reason": "stop",
                    }
                ],
            }

        if request_type == RequestType.IMAGE_GENERATION:
            image_data_list = []
            for data_url in data_urls:
                if response_format == "url":
                    image_data_list.append(ImageData(url=data_url))
                elif response_format == "b64_json" or response_format is None:
                    b64 = (
                        data_url.split(",", 1)[1]
                        if data_url.startswith("data:")
                        else data_url
                    )
                    image_data_list.append(ImageData(b64_json=b64))
                else:
                    raise ValueError(f"Invalid response format: {response_format}")
            return NvImagesResponse(
                created=int(time.time()),
                data=image_data_list,
                output_format=image_format,
                size=_resolved_image_size(images),
                nvext=ImagesResponseNvExt(
                    usage=ImageAccounting(
                        output_images=len(image_data_list),
                        input_images=input_images,
                        num_inference_steps=num_inference_steps,
                    )
                ),
            ).model_dump(exclude_none=True)

        return None

    async def _prepare_images(
        self,
        images: list,
        request_id: str,
        response_format: Optional[str] = None,
        output_format: Optional[str] = None,
    ) -> list:
        """Serialize images as data URLs or upload-backed URLs.

        Args:
            images: Generated image objects supporting image serialization.
            request_id: Identifier used to construct storage paths.
            response_format: ``"url"`` or ``"b64_json"`` output representation.
            output_format: ``"png"``, ``"jpeg"``, or ``"webp"`` encoding.

        Returns:
            list: Encoded data URLs or uploaded media URLs.

        Raises:
            ValueError: If the response format is unsupported.
            OSError: If an image cannot be encoded or uploaded.
        """
        output_format = _normalize_image_output_options(output_format, response_format)
        image_encoder, file_extension, mime_type = _IMAGE_OUTPUT_FORMATS[output_format]
        save_kwargs = (
            {"compress_level": self._image_png_compression_level}
            if image_encoder == "PNG"
            else {}
        )
        outlist = []
        for img in images:
            buf = BytesIO()
            encoded_image = img
            if image_encoder == "JPEG":
                has_transparency = "transparency" in img.info
                if img.mode not in ("L", "RGB") or has_transparency:
                    if "A" in img.getbands() or has_transparency:
                        rgba = img.convert("RGBA")
                        encoded_image = Image.new("RGB", rgba.size, "white")
                        encoded_image.paste(rgba, mask=rgba.getchannel("A"))
                    else:
                        encoded_image = img.convert("RGB")
            encoded_image.save(buf, format=image_encoder, **save_kwargs)
            image_bytes = buf.getvalue()
            if response_format == "url":
                url = await upload_to_fs(
                    self._media_fs,
                    f"images/{request_id}/{uuid.uuid4()}.{file_extension}",
                    image_bytes,
                    self._media_http_url,
                )
                outlist.append(url)
            elif response_format == "b64_json" or response_format is None:
                outlist.append(
                    f"data:{mime_type};base64,{base64.b64encode(image_bytes).decode()}"
                )
            else:
                raise ValueError(f"Invalid response format: {response_format}")
        return outlist


class AudioFormatter:
    """Formats audio multimodal_output → NvAudioSpeechResponse."""

    def __init__(
        self, model_name: str, media_fs: Any, media_http_url: Optional[str]
    ) -> None:
        """Initialize an audio formatter.

        Args:
            model_name: Model identifier included in responses.
            media_fs: Storage backend used for URL responses.
            media_http_url: Public base URL for stored media.

        Returns:
            None.
        """
        self._model_name = model_name
        self._media_fs = media_fs
        self._media_http_url = media_http_url
        self._AudioData = AudioData  # stored for use in format()

    async def format(
        self, stage_output: Any, request_id: str, **ctx: Any
    ) -> Dict[str, Any] | None:
        """Format complete, streaming, or aggregate audio output.

        Args:
            stage_output: Stage output or multimodal audio mapping.
            request_id: Identifier included in the response and storage path.
            **ctx: Encoding, response, speed, and stream-state options.

        Returns:
            Dict[str, Any] | None: Audio response, failure response, or no streaming chunk.
        """
        stream_state = ctx.get("audio_stream_state")
        aggregate_state = ctx.get("audio_aggregate_state")
        mm_output = (
            stage_output.multimodal_output
            if hasattr(stage_output, "multimodal_output")
            else stage_output
        )
        if is_empty_payload(mm_output):
            if stream_state is not None or aggregate_state is not None:
                return None
            return self._error_response(request_id, "No audio generated")

        # DELTA output drains the audio key but can retain sample-rate metadata
        # and Qwen3-TTS's undrained running ``codec_frames`` (vllm-omni#8619).
        # It is not a media result or a failure. Aggregate completion and health
        # probes still require nonempty audio elsewhere in the response stream.
        if (
            isinstance(mm_output, Mapping)
            and set(mm_output) <= {"sr", "codec_frames"}
            and (
                stream_state is not None
                or (aggregate_state is not None and not aggregate_state.cumulative)
            )
        ):
            return None

        response_format = ctx.get("response_format")
        output_format = ctx.get("output_format")
        speed = ctx.get("speed", 1.0)

        try:
            start_time = time.time()
            # A cumulative payload already carries the earlier frames, so it is
            # taken whole and de-duplicated in _append_audio_chunk; tracking the
            # newly appended entries would keep only the first snapshot.
            chunk_state: AudioStreamState | AudioAggregateState | None
            if stream_state is not None:
                chunk_state = stream_state
            elif aggregate_state is not None and not aggregate_state.cumulative:
                chunk_state = aggregate_state
            else:
                chunk_state = None

            audio_np, sample_rate = self._extract_audio_tensor(
                mm_output, chunk_state=chunk_state
            )
            if audio_np.size == 0:
                return None

            if aggregate_state is not None:
                self._append_audio_chunk(aggregate_state, audio_np, sample_rate)
                return None

            encode_fmt = (output_format or "wav").lower()
            if stream_state is not None:
                audio_bytes, _ = await asyncio.to_thread(
                    self._encode_audio_chunk,
                    audio_np,
                    sample_rate,
                    encode_fmt,
                    stream_state,
                )
            else:
                audio_bytes, _ = await asyncio.to_thread(
                    self._encode_audio, audio_np, sample_rate, encode_fmt, speed
                )

            logger.debug(
                "Audio encoded for request %s: %d samples, sr=%d, %d bytes %s",
                request_id,
                audio_np.shape[-1],
                sample_rate,
                len(audio_bytes),
                encode_fmt,
            )

            if response_format == "url":
                ext = encode_fmt if encode_fmt != "opus" else "ogg"
                url = await upload_to_fs(
                    self._media_fs,
                    f"audios/{request_id}/{uuid.uuid4()}.{ext}",
                    audio_bytes,
                    self._media_http_url,
                )
                audio_data_obj = self._AudioData(output_format=encode_fmt, url=url)
            else:
                audio_data_obj = self._AudioData(
                    output_format=encode_fmt,
                    b64_json=base64.b64encode(audio_bytes).decode(),
                )

            return NvAudioSpeechResponse(
                id=request_id,
                object="audio.speech",
                model=self._model_name,
                status="completed",
                progress=100,
                created=int(time.time()),
                data=[audio_data_obj],
                inference_time_s=time.time() - start_time,
            ).model_dump()

        except Exception as e:
            logger.error("Failed to process audio for request %s: %s", request_id, e)
            return self._error_response(request_id, str(e))

    async def finish_aggregate(
        self, request_id: str, aggregate_state: AudioAggregateState, **ctx: Any
    ) -> Dict[str, Any]:
        """Encode all buffered raw chunks as one complete audio file.

        Args:
            request_id: Identifier included in the response and storage path.
            aggregate_state: Buffered audio chunks and their shared metadata.
            **ctx: Encoding, response, and speed options.

        Returns:
            Dict[str, Any]: Completed or failed audio response.

        Raises:
            ValueError: If buffered chunks cannot be concatenated.
        """
        if not aggregate_state.chunks or aggregate_state.sample_rate is None:
            return self._error_response(request_id, "No audio generated")

        audio_np = np.concatenate(aggregate_state.chunks, axis=-1)
        response = await self.format(
            {"audio": audio_np, "sr": aggregate_state.sample_rate},
            request_id,
            **ctx,
        )
        if response is None:
            return self._error_response(request_id, "No audio generated")
        return response

    def _append_audio_chunk(
        self,
        state: AudioAggregateState,
        audio_np: np.ndarray,
        sample_rate: int,
    ) -> None:
        """Normalize and append one chunk to aggregate audio state.

        Args:
            state: Aggregate state receiving the normalized chunk.
            audio_np: Raw mono or stereo audio samples.
            sample_rate: Chunk sample rate in hertz.

        Returns:
            None.

        Raises:
            ValueError: If the chunk shape or metadata conflicts with prior chunks.
        """
        audio_np, num_channels, channel_axis = self._channel_first_audio(
            audio_np,
            expected_channels=state.num_channels,
            expected_channel_axis=state.channel_axis,
        )
        self._validate_audio_metadata(state, sample_rate, num_channels, channel_axis)
        if not state.cumulative:
            state.chunks.append(audio_np)
            return

        # Snapshots only grow, but keep the longest rather than the latest so a
        # truncated trailing payload cannot drop already-decoded audio.
        if state.chunks and state.chunks[0].shape[-1] >= audio_np.shape[-1]:
            return
        state.chunks = [audio_np]

    @staticmethod
    def _validate_audio_metadata(
        state: AudioStreamState | AudioAggregateState,
        sample_rate: int,
        num_channels: int,
        channel_axis: int | None,
    ) -> None:
        """Validate and record stable audio-stream metadata.

        Args:
            state: Streaming or aggregate state to validate and update.
            sample_rate: Current chunk sample rate in hertz.
            num_channels: Current chunk channel count.
            channel_axis: Original channel axis, or ``None`` for mono samples.

        Returns:
            None.

        Raises:
            ValueError: If sample rate, channel count, or layout changes.
        """
        if state.sample_rate is not None and state.sample_rate != sample_rate:
            raise ValueError(
                f"Audio sample rate changed from {state.sample_rate} to {sample_rate}"
            )
        if state.num_channels is not None and state.num_channels != num_channels:
            raise ValueError("Audio channel count changed while generating")
        if (
            state.channel_axis is not None
            and channel_axis is not None
            and state.channel_axis != channel_axis
        ):
            raise ValueError("Audio channel layout changed while generating")
        state.sample_rate = sample_rate
        state.num_channels = num_channels
        if channel_axis is not None:
            state.channel_axis = channel_axis

    def _extract_audio_tensor(
        self,
        mm_output: Dict[str, Any],
        *,
        chunk_state: AudioStreamState | AudioAggregateState | None = None,
    ) -> tuple[np.ndarray, int]:
        """Extract new float32 audio samples and their sample rate.

        Args:
            mm_output: Multimodal mapping containing audio and sample-rate data.
            chunk_state: State used to skip chunks emitted previously.

        Returns:
            tuple[np.ndarray, int]: Audio samples and sample rate in hertz.

        Raises:
            ValueError: If audio data or sample-rate metadata is invalid.
            RuntimeError: If listed tensors cannot be concatenated.
            TypeError: If audio samples cannot be converted to a NumPy array.
        """
        audio_key = "audio" if "audio" in mm_output else "model_outputs"
        audio_val = mm_output.get(audio_key)
        if audio_val is None:
            raise ValueError(
                f"No audio data in multimodal_output. Keys: {list(mm_output.keys())}"
            )

        if isinstance(audio_val, list):
            if chunk_state is not None:
                # Slicing by a running count assumes each list *extends* the
                # previous one. That holds only while the engine does not drain
                # what it emits: a draining (``DELTA``) stage restarts its list
                # at index 0, and this would then keep just the tail. Audex
                # takes the delta path but yields bare tensors, which skip this
                # branch entirely. If a stage ever emits multi-entry lists under
                # DELTA, the count has to be per-payload rather than running.
                new_audio = audio_val[chunk_state.emitted_chunks :]
                chunk_state.emitted_chunks = len(audio_val)
                audio_val = new_audio
                if not audio_val:
                    return np.empty(0, dtype=np.float32), self._sample_rate(mm_output)
            audio_val = torch.cat(audio_val, dim=-1)

        if hasattr(audio_val, "float"):
            audio_np = audio_val.float().detach().cpu().numpy()
        elif isinstance(audio_val, np.ndarray):
            audio_np = audio_val.astype(np.float32)
        else:
            audio_np = np.array(audio_val, dtype=np.float32)

        return audio_np, self._sample_rate(mm_output)

    @staticmethod
    def _sample_rate(mm_output: Dict[str, Any]) -> int:
        """Resolve the latest sample rate from multimodal output.

        Args:
            mm_output: Multimodal mapping containing optional ``sr`` metadata.

        Returns:
            int: Resolved sample rate, defaulting to 24000 Hz.

        Raises:
            TypeError: If sample-rate metadata is not integer-compatible.
            ValueError: If sample-rate metadata cannot be converted to an integer.
            RuntimeError: If tensor metadata contains more than one value.
        """
        sr_raw = mm_output.get("sr", 24000)
        if isinstance(sr_raw, list):
            sr_raw = sr_raw[-1] if sr_raw else 24000
        return sr_raw.item() if hasattr(sr_raw, "item") else int(sr_raw)

    def _encode_audio_chunk(
        self,
        audio_np: np.ndarray,
        sample_rate: int,
        fmt: str,
        stream_state: AudioStreamState,
    ) -> tuple[bytes, str]:
        """Encode one incremental audio chunk as PCM or streaming WAV.

        Args:
            audio_np: Raw mono or stereo audio samples.
            sample_rate: Chunk sample rate in hertz.
            fmt: Requested streaming format, ``"wav"`` or raw PCM.
            stream_state: State tracking established stream metadata.

        Returns:
            tuple[bytes, str]: Encoded bytes and their media type.

        Raises:
            ValueError: If audio layout or metadata is invalid or changes.
            sf.LibsndfileError: If PCM encoding fails.
        """
        audio_np, num_channels, channel_axis = self._normalize_audio_layout(
            audio_np,
            expected_channels=stream_state.num_channels,
            expected_channel_axis=stream_state.channel_axis,
        )
        first_chunk = stream_state.sample_rate is None
        self._validate_audio_metadata(
            stream_state, sample_rate, num_channels, channel_axis
        )
        pcm_bytes, _ = self._write_audio(audio_np, sample_rate, "pcm")
        if fmt == "wav" and first_chunk:
            pcm_bytes = self._wav_stream_header(sample_rate, num_channels) + pcm_bytes
        return pcm_bytes, "audio/wav" if fmt == "wav" else "audio/pcm"

    @staticmethod
    def _channel_first_audio(
        audio_np: np.ndarray,
        *,
        expected_channels: int | None = None,
        expected_channel_axis: int | None = None,
    ) -> tuple[np.ndarray, int, int | None]:
        """Normalize mono or stereo audio to vLLM-Omni's channel-first layout.

        An established channel axis determines the layout, including for square
        chunks. Otherwise, channel count can disambiguate the axes. Shapes that
        remain ambiguous follow vLLM-Omni's channel-first contract.

        Args:
            audio_np: Audio samples in mono, batched, or two-dimensional layout.
            expected_channels: Channel count established by earlier chunks.
            expected_channel_axis: Channel axis established by earlier chunks.

        Returns:
            tuple[np.ndarray, int, int | None]: Channel-first samples, channel
                count, and the original channel axis.

        Raises:
            ValueError: If the shape is unsupported or conflicts with prior layout.
        """
        if audio_np.ndim == 3:
            if audio_np.shape[0] != 1:
                raise ValueError(
                    f"Expected one audio batch, got shape {audio_np.shape}"
                )
            audio_np = audio_np[0]

        if audio_np.ndim == 1:
            return audio_np, 1, None

        if audio_np.ndim != 2:
            raise ValueError(f"Unexpected audio shape {audio_np.shape}")

        if expected_channel_axis is not None:
            if expected_channel_axis not in (0, 1):
                raise ValueError(f"Invalid audio channel axis {expected_channel_axis}")
            num_channels = int(audio_np.shape[expected_channel_axis])
            if num_channels not in (1, 2):
                raise ValueError(
                    "Audio channel layout changed while generating: "
                    f"expected channel axis {expected_channel_axis}, "
                    f"got shape {audio_np.shape}"
                )
            if expected_channel_axis == 0:
                return audio_np, num_channels, 0
            return audio_np.T, num_channels, 1

        channel_first_possible = audio_np.shape[0] in (1, 2)
        frame_major_possible = audio_np.shape[1] in (1, 2)
        channel_axis = None

        if expected_channels is not None:
            channel_first_matches = audio_np.shape[0] == expected_channels
            frame_major_matches = audio_np.shape[1] == expected_channels
            if channel_first_matches and not frame_major_matches:
                channel_axis = 0
            elif frame_major_matches and not channel_first_matches:
                channel_axis = 1

        if channel_axis is None:
            if channel_first_possible and frame_major_possible:
                logger.warning(
                    "Ambiguous audio shape %s without an established channel layout; "
                    "assuming vLLM-Omni's channel-first layout",
                    audio_np.shape,
                )
                channel_axis = 0
            elif channel_first_possible:
                channel_axis = 0
            elif frame_major_possible:
                channel_axis = 1
            else:
                raise ValueError(
                    f"Expected mono or stereo audio, got shape {audio_np.shape}"
                )

        num_channels = int(audio_np.shape[channel_axis])
        if channel_axis == 0:
            return audio_np, num_channels, channel_axis
        return audio_np.T, num_channels, channel_axis

    @classmethod
    def _normalize_audio_layout(
        cls,
        audio_np: np.ndarray,
        *,
        expected_channels: int | None = None,
        expected_channel_axis: int | None = None,
    ) -> tuple[np.ndarray, int, int | None]:
        """Convert supported audio layouts to soundfile's frame-major layout.

        Args:
            audio_np: Raw mono or stereo audio samples.
            expected_channels: Channel count established by earlier chunks.
            expected_channel_axis: Channel axis established by earlier chunks.

        Returns:
            tuple[np.ndarray, int, int | None]: Frame-major samples, channel
                count, and the original channel axis.

        Raises:
            ValueError: If the shape is unsupported or conflicts with prior layout.
        """
        audio_np, num_channels, channel_axis = cls._channel_first_audio(
            audio_np,
            expected_channels=expected_channels,
            expected_channel_axis=expected_channel_axis,
        )
        if audio_np.ndim == 2:
            audio_np = audio_np.T
        return audio_np, num_channels, channel_axis

    @staticmethod
    def _wav_stream_header(
        sample_rate: int, num_channels: int = 1, bits_per_sample: int = 16
    ) -> bytes:
        """Build a PCM WAV header whose payload length is not known yet.

        Args:
            sample_rate: Audio sample rate in hertz.
            num_channels: Number of interleaved audio channels.
            bits_per_sample: PCM bit depth for each sample.

        Returns:
            bytes: WAV header with placeholder RIFF and data lengths.

        Raises:
            struct.error: If a numeric field does not fit the WAV header layout.
        """
        byte_rate = sample_rate * num_channels * bits_per_sample // 8
        block_align = num_channels * bits_per_sample // 8
        placeholder_size = 0xFFFFFFFF

        return struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF",
            placeholder_size,
            b"WAVE",
            b"fmt ",
            16,
            1,
            num_channels,
            sample_rate,
            byte_rate,
            block_align,
            bits_per_sample,
            b"data",
            placeholder_size,
        )

    def _encode_audio(
        self, audio_np: Any, sample_rate: int, fmt: str = "wav", speed: float = 1.0
    ) -> tuple[bytes, str]:
        """Normalize, optionally retime, and encode complete audio.

        Args:
            audio_np: Raw mono or stereo audio samples.
            sample_rate: Audio sample rate in hertz.
            fmt: Requested output format.
            speed: Playback-speed multiplier applied when librosa is available.

        Returns:
            tuple[bytes, str]: Encoded audio bytes and their media type.

        Raises:
            ValueError: If the audio layout or speed is invalid.
            sf.LibsndfileError: If audio encoding fails.
        """
        audio_np, _, _ = self._channel_first_audio(audio_np)
        if speed != 1.0:
            try:
                import librosa

                audio_np = librosa.effects.time_stretch(y=audio_np, rate=speed)
            except ImportError:
                logger.warning("librosa not installed, ignoring speed adjustment")

        if audio_np.ndim == 2:
            audio_np = audio_np.T
        return self._write_audio(audio_np, sample_rate, fmt)

    @staticmethod
    def _write_audio(
        audio_np: np.ndarray, sample_rate: int, fmt: str
    ) -> tuple[bytes, str]:
        """Encode frame-major audio with soundfile.

        Args:
            audio_np: Frame-major mono or stereo samples.
            sample_rate: Audio sample rate in hertz.
            fmt: Requested output format; unsupported values fall back to WAV.

        Returns:
            tuple[bytes, str]: Encoded audio bytes and their media type.

        Raises:
            sf.LibsndfileError: If the selected codec cannot encode the audio.
            TypeError: If samples or format parameters are incompatible.
        """
        fmt = (fmt or "wav").lower()
        format_map = {
            "wav": ("WAV", "audio/wav", {}),
            "pcm": ("RAW", "audio/pcm", {"subtype": "PCM_16"}),
            "flac": ("FLAC", "audio/flac", {}),
            "mp3": ("MP3", "audio/mpeg", {}),
            "aac": ("AAC", "audio/aac", {}),
            "opus": ("OGG", "audio/ogg", {"subtype": "OPUS"}),
        }

        if fmt not in format_map:
            logger.warning("Unsupported format '%s', defaulting to wav", fmt)
            fmt = "wav"

        sf_format, media_type, kwargs = format_map[fmt]

        buf = BytesIO()
        sf.write(buf, audio_np, sample_rate, format=sf_format, **kwargs)
        return buf.getvalue(), media_type

    def no_audio_response(self, request_id: str) -> Dict[str, Any]:
        """Build the failed response for a request that produced no audio.

        Args:
            request_id: Identifier included in the response.

        Returns:
            Dict[str, Any]: Serialized failed audio response.
        """
        return self._error_response(request_id, "No audio generated")

    def _error_response(self, request_id: str, error: str) -> Dict[str, Any]:
        """Build a failed audio-speech response.

        Args:
            request_id: Identifier included in the response.
            error: User-facing error description.

        Returns:
            Dict[str, Any]: Serialized failed audio response.
        """
        return NvAudioSpeechResponse(
            id=request_id,
            model=self._model_name,
            status="failed",
            created=int(time.time()),
            error=error,
        ).model_dump()


def _error_chunk(
    request_id: str, model_name: str, error_message: str
) -> Dict[str, Any]:
    """Build an OpenAI chat-completion error chunk.

    Args:
        request_id: Identifier included in the response chunk.
        model_name: Model identifier included in the response chunk.
        error_message: User-facing error description.

    Returns:
        Dict[str, Any]: Serialized chat-completion error chunk.
    """
    return {
        "id": request_id,
        "created": int(time.time()),
        "object": "chat.completion.chunk",
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "content": f"Error: {error_message}"},
                "finish_reason": "error",
            }
        ],
    }


def _build_completion_usage(request_output: Any) -> Dict[str, Any]:
    """Build token-usage statistics from a vLLM request output.

    Args:
        request_output: Request output containing prompt and completion token IDs.

    Returns:
        Dict[str, Any]: Prompt, completion, total, and cached-token statistics.

    Raises:
        AttributeError: If required output token fields are missing.
        IndexError: If the request output contains no choices.
        TypeError: If token identifiers do not provide a length.
    """
    prompt_token_ids = getattr(request_output, "prompt_token_ids", None)
    prompt_tokens = (
        len(prompt_token_ids)
        if prompt_token_ids is not None and not is_empty_payload(prompt_token_ids)
        else None
    )
    # Under DELTA, token_ids holds only the last step's tokens; vLLM-Omni keeps
    # the full list in cumulative_token_ids.
    output = request_output.outputs[0]
    token_ids = getattr(output, "cumulative_token_ids", None)
    completion_tokens = len(token_ids if token_ids is not None else output.token_ids)

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": (
            prompt_tokens + completion_tokens if prompt_tokens is not None else None
        ),
        "prompt_tokens_details": build_prompt_tokens_details(
            getattr(request_output, "num_cached_tokens", None)
        ),
    }


class OutputFormatter:
    """Dispatches raw engine output to modality-specific formatters.

    Shared by OmniHandler (aggregated) and any future disaggregated router.
    """

    def __init__(
        self,
        model_name: str,
        media_fs: Any = None,
        media_http_url: Optional[str] = None,
        default_fps: int = 16,
        image_png_compression_level: int = 6,
    ) -> None:
        """Initialize modality-specific output formatters.

        Args:
            model_name: Model identifier included in responses.
            media_fs: Storage backend used for URL responses.
            media_http_url: Public base URL for stored media.
            default_fps: Frame rate used when video metadata omits one.
            image_png_compression_level: Lossless PNG compression level (0-9).

        Returns:
            None.
        """
        diffusion_formatter = DiffusionFormatter(
            model_name,
            media_fs,
            media_http_url,
            default_fps,
            image_png_compression_level=image_png_compression_level,
        )
        self._formatters: Dict[str, Any] = {
            "text": TextFormatter(model_name),
            "image": diffusion_formatter,
            "video": diffusion_formatter,
            "audio": AudioFormatter(model_name, media_fs, media_http_url),
        }

    async def format(
        self,
        stage_output: Any,
        request_id: str,
        *,
        request_type: Any = None,
        **ctx: Any,
    ) -> Dict[str, Any] | None:
        """Dispatch a stage output to its modality formatter.

        Args:
            stage_output: vLLM-Omni output carrying ``final_output_type``.
            request_id: Identifier included in the formatted response.
            request_type: Request kind used by diffusion formatting.
            **ctx: Modality-specific formatting and stream-state options.

        Returns:
            Dict[str, Any] | None: Formatted response or ``None`` when unsupported.

        Raises:
            ValueError: If modality-specific formatting options are invalid.
            AttributeError: If a text output lacks required generation fields.
        """
        fmt_type = getattr(stage_output, "final_output_type", None)
        formatter = self._formatters.get(fmt_type) if fmt_type else None
        if formatter is None:
            return None

        # TextFormatter is sync. A text stage is itself the request output: since
        # vLLM-Omni 0.28 OmniRequestOutput carries ``outputs`` directly.
        if fmt_type == "text":
            if not getattr(stage_output, "outputs", None):
                return None
            return formatter.format(
                stage_output, request_id, previous_text=ctx.get("previous_text", "")
            )

        return await formatter.format(
            stage_output, request_id, request_type=request_type, **ctx
        )

    async def stream_cmaf(
        self,
        stage_output: Any,
        request_id: str,
        **ctx: Any,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Stream a diffusion stage's video as CMAF frames.

        Dispatches as ``format`` does, so a diffusion stage is streamed whether
        the runtime labels it ``"image"`` or ``"video"``, and any other stage
        yields nothing.

        Args:
            stage_output: vLLM-Omni output carrying ``final_output_type``.
            request_id: Identifier included in every frame.
            **ctx: ``fps`` fallback, ``gop_frames`` override, and the
                ``cancelled`` callable that ends the stream.

        Yields:
            Dict[str, Any]: Tagged ``NvVideosResponse`` mappings.

        Raises:
            ValueError: If the stage has no single video to stream.
            RuntimeError: If the encoder cannot start or fails.
        """
        formatter = self._cmaf_formatter(stage_output)
        if formatter is None:
            return
        async with aclosing(
            formatter.stream_cmaf(stage_output, request_id, **ctx)
        ) as frames:
            async for frame in frames:
                yield frame

    def _cmaf_formatter(self, stage_output: Any) -> Optional[DiffusionFormatter]:
        """The formatter that streams ``stage_output`` as CMAF, if any does."""
        fmt_type = getattr(stage_output, "final_output_type", None)
        formatter = self._formatters.get(fmt_type) if fmt_type else None
        return formatter if isinstance(formatter, DiffusionFormatter) else None

    def streams_cmaf(self, stage_output: Any) -> bool:
        """Whether :meth:`stream_cmaf` streams this stage output.

        Args:
            stage_output: vLLM-Omni output carrying ``final_output_type``.

        Returns:
            bool: True for a diffusion stage, under either label.
        """
        return self._cmaf_formatter(stage_output) is not None

    @staticmethod
    def check_cmaf_ready() -> None:
        """Fail now if this worker cannot encode a CMAF stream.

        For a caller to run before generation starts, so that a request is
        refused before the engine generates a clip that could not be streamed.

        Raises:
            RuntimeError: If ``DYN_CMAF_GOP_FRAMES`` is not a positive integer,
                or the ffmpeg binary is not an executable file.
        """
        check_cmaf_ready()

    def cmaf_error(self, request_id: str, message: str) -> Dict[str, Any]:
        """Terminal error response for the CMAF stream.

        Args:
            request_id: Identifier included in the response.
            message: What went wrong.

        Returns:
            Dict[str, Any]: Serialized failed ``NvVideosResponse``.
        """
        return self._formatters["video"].cmaf_error(request_id, message)

    async def finish_audio(
        self,
        request_id: str,
        aggregate_state: AudioAggregateState,
        **ctx: Any,
    ) -> Dict[str, Any]:
        """Finalize buffered audio through the audio formatter.

        Args:
            request_id: Identifier included in the formatted response.
            aggregate_state: Buffered audio chunks and their shared metadata.
            **ctx: Audio encoding, response, and speed options.

        Returns:
            Dict[str, Any]: Completed or failed audio response.

        Raises:
            ValueError: If buffered chunks cannot be concatenated.
        """
        return await self._formatters["audio"].finish_aggregate(
            request_id, aggregate_state, **ctx
        )

    def no_audio_response(self, request_id: str) -> Dict[str, Any]:
        """Build the failed response for an audio request that produced no audio.

        Args:
            request_id: Identifier included in the response.

        Returns:
            Dict[str, Any]: Serialized failed audio response.
        """
        return self._formatters["audio"].no_audio_response(request_id)
