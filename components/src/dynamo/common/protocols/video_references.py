# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Decode the ordered upload list set by the video multipart parser."""

import base64
import binascii
from dataclasses import dataclass
from typing import Literal

from pydantic import StrictStr, TypeAdapter, ValidationError

from dynamo.llm.exceptions import InvalidArgument

VIDEO_REFERENCE_UPLOADS = "video_reference_uploads"
VIDEO_REFERENCE_CAPABILITY = "video_reference_uploads_v1"

ReferenceKind = Literal["image", "video", "audio"]
ReferenceRole = Literal["first_frame", "last_frame"]


@dataclass(frozen=True)
class VideoReference:
    kind: ReferenceKind
    suffix: str
    data: bytes
    role: ReferenceRole | None = None


@dataclass
class _ReferenceUpload:
    field: Literal[
        "input_reference",
        "input_references",
        "image_reference",
        "video_reference",
        "audio_reference",
        "first_frame",
        "last_frame",
    ]
    data: StrictStr


_UPLOADS = TypeAdapter(list[_ReferenceUpload])


def _reference_format(data: bytes) -> tuple[ReferenceKind, str]:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image", ".png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image", ".jpg"
    if data.startswith(b"RIFF"):
        if data[8:12] == b"WEBP":
            return "image", ".webp"
        if data[8:12] == b"AVI ":
            return "video", ".avi"
        if data[8:12] == b"WAVE":
            return "audio", ".wav"
    if data[4:8] == b"ftyp" and len(data) >= 16:
        size = int.from_bytes(data[:4], "big")
        if not 16 <= size <= min(len(data), 1024):
            raise InvalidArgument("Invalid ISO media reference header")
        brands = {data[8:12], *(data[i : i + 4] for i in range(16, size, 4))}
        if brands & {
            b"avif",
            b"avis",
            b"heic",
            b"heix",
            b"hevc",
            b"hevx",
            b"mif1",
            b"msf1",
        }:
            raise InvalidArgument(
                "Use a PNG, JPEG, or WebP image for video conditioning"
            )
        if brands & {b"M4A ", b"M4B "}:
            return "audio", ".m4a"
        if b"qt  " in brands:
            return "video", ".mov"
        return "video", ".mp4"
    if data.startswith(b"fLaC"):
        return "audio", ".flac"
    if data.startswith(b"OggS"):
        return "audio", ".ogg"
    if len(data) >= 7 and data[0] == 0xFF and data[1] & 0xF6 == 0xF0:
        return "audio", ".aac"
    if data.startswith(b"ID3") or (
        len(data) >= 4 and data[0] == 0xFF and data[1] & 0xE6 == 0xE2
    ):
        return "audio", ".mp3"
    raise InvalidArgument("Unrecognized video reference upload format")


def decode_video_reference_uploads(uploads: object) -> list[VideoReference]:
    try:
        parts = _UPLOADS.validate_python(uploads)
    except ValidationError as exc:
        raise InvalidArgument("Invalid video reference upload list") from exc

    references = []
    for part in parts:
        try:
            data = base64.b64decode(part.data, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise InvalidArgument("Invalid video reference upload encoding") from exc
        kind, suffix = _reference_format(data)
        role: ReferenceRole | None = None
        if part.field in ("first_frame", "last_frame"):
            role = "first_frame" if part.field == "first_frame" else "last_frame"
            expected = "image"
        elif part.field in ("input_reference", "input_references"):
            expected = kind
        else:
            expected = part.field.removesuffix("_reference")
        if kind != expected:
            raise InvalidArgument(f"{part.field} must contain an uploaded {expected}")
        references.append(VideoReference(kind, suffix, data, role))
    return references
