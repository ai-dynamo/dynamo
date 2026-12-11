# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Map uploads to the selected Omni video pipeline's conditioning inputs."""

import asyncio
from collections import Counter, defaultdict
from contextlib import AsyncExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from dynamo.common.http import HttpStatusError
from dynamo.common.multimodal import ImageLoader
from dynamo.common.protocols.video_references import (
    VideoReference,
    decode_video_reference_uploads,
)
from dynamo.llm.exceptions import InvalidArgument

_MINIMAX_H3_PIPELINES = {"MiniMaxH3Pipeline", "MiniMaxH3ModularPipeline"}
_SINGLE_IMAGE_PIPELINES = {
    "HunyuanVideo15ImageToVideoPipeline",
    "Kandinsky6TI2VAPipeline",
    "Magi2Pipeline",
    "PAN2ModularPipeline",
    "SanaImageToVideoPipeline",
}
_MAX_IMAGE_PIXELS = 16_000_000
_MAX_TOTAL_IMAGE_PIXELS = 32_000_000


def _validate_references(refs: list[VideoReference], model_class: str | None) -> None:
    counts = Counter(ref.kind for ref in refs)
    roles = Counter(ref.role for ref in refs if ref.role is not None)
    if model_class in {"WanImageToVideoPipeline", "WanI2VDMD2Pipeline"}:
        if set(counts) == {"image"} and roles["last_frame"] <= 1:
            if counts["image"] - roles["last_frame"] == 1:
                return
    elif (
        model_class in _SINGLE_IMAGE_PIPELINES
        and counts == {"image": 1}
        and not roles["last_frame"]
    ):
        return
    elif (
        model_class == "WanS2VPipeline"
        and counts == {"image": 1, "audio": 1}
        and not roles["last_frame"]
    ):
        return
    elif not roles:
        if model_class == "WanVACEPipeline" and set(counts) == {"image"}:
            return
        if model_class in _MINIMAX_H3_PIPELINES:
            image_limit = 9 if counts["video"] or counts["audio"] else 2
            if (
                len(refs) <= 12
                and counts["image"] <= image_limit
                and 1 <= counts["image"] + counts["video"]
                and counts["video"] <= 3
                and counts["audio"] <= 3
                and all(ref.suffix != ".avi" for ref in refs)
            ):
                return
    raise InvalidArgument(
        "The selected Omni video model does not support these reference kinds, counts, or roles"
    )


async def load_video_reference_uploads(
    uploads: object,
    model_class: str | None,
    image_loader: ImageLoader,
    resources: AsyncExitStack,
) -> dict[str, Any]:
    references = await asyncio.to_thread(decode_video_reference_uploads, uploads)
    _validate_references(references, model_class)
    remaining_pixels = _MAX_TOTAL_IMAGE_PIXELS
    media = defaultdict(list)
    container_refs = []
    for ref in references:
        if ref.kind != "image":
            container_refs.append(ref)
            continue
        try:
            image = await image_loader.load_image_bytes(
                ref.data, max_pixels=min(_MAX_IMAGE_PIXELS, remaining_pixels)
            )
        except HttpStatusError as exc:
            raise InvalidArgument(
                "Uploaded video reference exceeds the image pixel limit"
            ) from exc
        except ValueError as exc:
            raise InvalidArgument("Invalid uploaded video reference image") from exc
        remaining_pixels -= image.width * image.height
        key = "last_image" if ref.role == "last_frame" else "image"
        media[key].append(image)
    if container_refs:
        media.update(await _persist_container_refs(container_refs, resources))
    return {
        key: values[0] if len(values) == 1 else values for key, values in media.items()
    }


def _write_container_refs(
    refs: list[VideoReference],
) -> tuple[TemporaryDirectory, dict[str, list[str]]]:
    # Omni's H3 reference encoders read the original video/audio containers.
    directory = TemporaryDirectory()
    paths = defaultdict(list)
    try:
        for index, ref in enumerate(refs):
            path = Path(directory.name) / f"{index}{ref.suffix}"
            path.write_bytes(ref.data)
            paths[ref.kind].append(str(path))
    except BaseException:
        directory.cleanup()
        raise
    return directory, paths


async def _persist_container_refs(
    refs: list[VideoReference], resources: AsyncExitStack
) -> dict[str, list[str]]:
    writing = asyncio.create_task(asyncio.to_thread(_write_container_refs, refs))
    try:
        directory, paths = await asyncio.shield(writing)
    except asyncio.CancelledError:
        # Join the writer so cleanup cannot race with a pending file write.
        [result] = await asyncio.gather(writing, return_exceptions=True)
        if not isinstance(result, BaseException):
            await asyncio.to_thread(result[0].cleanup)
        raise
    resources.push_async_callback(asyncio.to_thread, directory.cleanup)
    return paths
