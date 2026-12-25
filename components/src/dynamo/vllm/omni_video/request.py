# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the video sidecar sends to ``vllm serve --omni`` and hands back to the frontend.

To ``vllm serve --omni`` a video request is a set of form fields (``width``, ``height``,
``num_frames``, ``fps``, ``seed``, ``num_inference_steps``, ``flow_shift``,
``extra_params`` ...). :func:`engine_fields` rebuilds them from the request the frontend
forwards, and :class:`MediaSink` hands the finished MP4 back: as a ``file://`` URL under
``DYN_VIDEO_JOBS_FILE_ROOT`` (default ``/dev/shm``) when the frontend asks for ``url``
delivery (its video job store's same-host hand-off), as base64 otherwise.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import time
from pathlib import Path
from typing import Any, AsyncIterator, Mapping, Optional

from dynamo.common.protocols import sanitize_media_passthrough
from dynamo.common.protocols.video_protocol import NvVideosResponse, VideoData

# Typed fields of Dynamo's video request that mean the same to vLLM-Omni.
_TYPED_FIELDS = ("seconds", "size", "user")
# Dynamo's nvext video fields, under the names vLLM-Omni's form uses.
_NVEXT_FIELDS = (
    "negative_prompt",
    "num_inference_steps",
    "guidance_scale",
    "guidance_scale_2",
    "boundary_ratio",
    "seed",
    "num_frames",
    "fps",
)


def engine_fields(request: Mapping[str, Any]) -> dict[str, Any]:
    """The vLLM-Omni video fields of a request the Dynamo frontend forwarded.

    The frontend keeps the OpenAI fields typed and nests every other field the client sent
    under ``extra_args["media_passthrough"]``. Those go back to the top level, where
    vLLM-Omni reads them. ``response_format`` is between the frontend and this worker, so it
    is not forwarded, and nvext's video fields become vLLM-Omni's fields of the same name
    unless the client also sent those directly. Raises ``ValueError`` for what vLLM-Omni's
    video route does not take.
    """
    if request.get("input_reference") is not None:
        raise ValueError(
            "input_reference is not supported for vLLM-Omni video; send image_reference "
            "or video_reference as vLLM-Omni's /v1/videos takes them"
        )
    output_format = request.get("output_format")
    if output_format is not None and str(output_format).lower() != "mp4":
        raise ValueError(
            f"Unsupported output_format: {output_format!r}; only 'mp4' is supported"
        )
    prompt = request.get("prompt")
    if not isinstance(prompt, str):
        raise ValueError("prompt is required")
    fields: dict[str, Any] = {"prompt": prompt}
    if request.get("model"):
        fields["model"] = request["model"]
    for key in _TYPED_FIELDS:
        if request.get(key) is not None:
            fields[key] = request[key]
    if fields.get("seconds") is not None:
        fields["seconds"] = str(fields["seconds"])
    nvext = request.get("nvext") or {}
    for key in _NVEXT_FIELDS:
        if nvext.get(key) is not None:
            fields[key] = nvext[key]
    fields.update(sanitize_media_passthrough(request.get("extra_args")))
    return fields


def form_values(fields: Mapping[str, Any]) -> list[tuple[str, str]]:
    """The fields as ``multipart/form-data`` text values, as a vLLM-Omni client sends them."""
    values = []
    for key, value in fields.items():
        if value is None:
            continue
        if isinstance(value, bool):
            text = "true" if value else "false"
        elif isinstance(value, (dict, list)):
            text = json.dumps(value, separators=(",", ":"))
        else:
            text = str(value)
        values.append((key, text))
    return values


def job_object(
    job_id: str,
    model: str,
    *,
    data: list[VideoData],
    inference_time_s: Optional[float] = None,
    peak_memory_mb: Optional[float] = None,
) -> dict[str, Any]:
    """The finished job object for the frontend, with the clip."""
    return NvVideosResponse(
        id=job_id,
        model=model,
        status="completed",
        progress=100,
        created=int(time.time()),
        data=data,
        inference_time_s=inference_time_s,
        peak_memory_mb=peak_memory_mb,
    ).model_dump(exclude_none=True)


class MediaSink:
    """Hands a finished clip to the frontend, by same-host file or inline base64."""

    def __init__(self, root: Optional[str] = None):
        base = root or os.environ.get("DYN_VIDEO_JOBS_FILE_ROOT") or "/dev/shm"
        self.directory = Path(base) / "dynamo-videos"

    def _paths(self, job_id: str) -> tuple[Path, Path]:
        self.directory.mkdir(parents=True, exist_ok=True)
        name = re.sub(r"[^A-Za-z0-9_.-]", "_", job_id) or "video"
        return (
            self.directory / f"{name}.mp4",
            self.directory / f".{name}.{os.getpid()}.part",
        )

    async def to_file(
        self, job_id: str, chunks: AsyncIterator[bytes]
    ) -> tuple[VideoData, int]:
        """Write the clip to the job's hand-off file as it arrives. The frontend gets the
        ``file://`` URL once the file is complete."""
        path, partial = self._paths(job_id)
        size = 0
        try:
            with open(partial, "wb", buffering=0) as handle:
                async for chunk in chunks:
                    handle.write(chunk)  # tmpfs: a memory copy
                    size += len(chunk)
            os.replace(partial, path)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
        return VideoData(output_format="mp4", url=path.as_uri()), size

    @staticmethod
    async def to_base64(media: bytes) -> VideoData:
        encoded = await asyncio.to_thread(base64.b64encode, media)
        return VideoData(output_format="mp4", b64_json=encoded.decode("ascii"))
