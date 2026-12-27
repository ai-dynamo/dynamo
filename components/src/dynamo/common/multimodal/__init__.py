# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Multimodal utilities for Dynamo components."""

from importlib import import_module
from typing import TYPE_CHECKING

from dynamo.common.constants import EmbeddingTransferMode as EmbeddingTransferMode

__all__ = [
    "AsyncEncoderCache",
    "AudioLoader",
    "EMBEDDING_RECEIVER_FACTORIES",
    "EMBEDDING_SENDER_FACTORIES",
    "ImageLoader",
    "VideoLoader",
    "NixlReadEmbeddingReceiver",
    "NixlReadEmbeddingSender",
    "NixlWriteEmbeddingSender",
    "NixlWriteEmbeddingReceiver",
    "TransferRequest",
    "LocalEmbeddingReceiver",
    "LocalEmbeddingSender",
]

if TYPE_CHECKING:
    from .async_encoder_cache import AsyncEncoderCache
    from .audio_loader import AudioLoader
    from .embedding_transfer import (
        EMBEDDING_RECEIVER_FACTORIES,
        EMBEDDING_SENDER_FACTORIES,
    )
    from .embedding_transfer import (
        AbstractEmbeddingReceiver as AbstractEmbeddingReceiver,
    )
    from .embedding_transfer import AbstractEmbeddingSender as AbstractEmbeddingSender
    from .embedding_transfer import (
        LocalEmbeddingReceiver,
        LocalEmbeddingSender,
        NixlReadEmbeddingReceiver,
        NixlReadEmbeddingSender,
        NixlWriteEmbeddingReceiver,
        NixlWriteEmbeddingSender,
        TransferRequest,
    )
    from .image_loader import ImageLoader
    from .video_loader import VideoLoader
else:
    # Keep the cache, transfer classes and optional backends off the ImageLoader path.
    _EXPORTS = {
        "AsyncEncoderCache": "async_encoder_cache",
        "AudioLoader": "audio_loader",
        "ImageLoader": "image_loader",
        "VideoLoader": "video_loader",
        "EMBEDDING_RECEIVER_FACTORIES": "embedding_transfer",
        "EMBEDDING_SENDER_FACTORIES": "embedding_transfer",
        "AbstractEmbeddingReceiver": "embedding_transfer",
        "AbstractEmbeddingSender": "embedding_transfer",
        "LocalEmbeddingReceiver": "embedding_transfer",
        "LocalEmbeddingSender": "embedding_transfer",
        "NixlReadEmbeddingReceiver": "embedding_transfer",
        "NixlReadEmbeddingSender": "embedding_transfer",
        "NixlWriteEmbeddingReceiver": "embedding_transfer",
        "NixlWriteEmbeddingSender": "embedding_transfer",
        "TransferRequest": "embedding_transfer",
    }

    def __getattr__(name: str) -> object:
        if name in _EXPORTS.values():
            return import_module(f".{name}", __name__)
        if name not in _EXPORTS:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
        module = import_module(f".{_EXPORTS[name]}", __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value

    def __dir__() -> list[str]:
        return sorted(set(globals()).union(_EXPORTS, _EXPORTS.values()))
