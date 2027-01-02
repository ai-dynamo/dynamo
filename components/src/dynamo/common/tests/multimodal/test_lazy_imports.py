# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Import contracts for the multimodal package."""

import subprocess
import sys

import pytest

import dynamo.common.multimodal as multimodal

pytestmark = [pytest.mark.unit, pytest.mark.gpu_0, pytest.mark.pre_merge]


@pytest.mark.parametrize("mode", ["normal", "blocked"])
@pytest.mark.timeout(45)
def test_image_loader_import_without_torch(mode: str) -> None:
    # Collection may already have imported torch in the pytest process.
    probe = """
import sys

if sys.argv[1] == "blocked":
    sys.modules["torch"] = None

import dynamo.common.multimodal as mm

assert set(mm.__all__) <= set(dir(mm))
from dynamo.common.multimodal import ImageLoader
from dynamo.common.multimodal.image_loader import ImageLoader as DirectImageLoader

assert ImageLoader is DirectImageLoader
if sys.argv[1] == "normal":
    assert "torch" not in sys.modules
else:
    assert sys.modules["torch"] is None
siblings = ("async_encoder_cache", "audio_loader", "embedding_transfer", "video_loader")
for sibling in siblings:
    assert f"{mm.__name__}.{sibling}" not in sys.modules, sibling
"""
    result = subprocess.run(
        [sys.executable, "-c", probe, mode],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


def test_package_exports() -> None:
    pytest.importorskip("torch")
    from dynamo.common.multimodal import (
        EMBEDDING_RECEIVER_FACTORIES,
        EMBEDDING_SENDER_FACTORIES,
        AsyncEncoderCache,
        AudioLoader,
        ImageLoader,
        LocalEmbeddingReceiver,
        LocalEmbeddingSender,
        NixlReadEmbeddingReceiver,
        NixlReadEmbeddingSender,
        NixlWriteEmbeddingReceiver,
        NixlWriteEmbeddingSender,
        TransferRequest,
        VideoLoader,
    )

    exports = {
        "AsyncEncoderCache": AsyncEncoderCache,
        "AudioLoader": AudioLoader,
        "EMBEDDING_RECEIVER_FACTORIES": EMBEDDING_RECEIVER_FACTORIES,
        "EMBEDDING_SENDER_FACTORIES": EMBEDDING_SENDER_FACTORIES,
        "ImageLoader": ImageLoader,
        "VideoLoader": VideoLoader,
        "NixlReadEmbeddingReceiver": NixlReadEmbeddingReceiver,
        "NixlReadEmbeddingSender": NixlReadEmbeddingSender,
        "NixlWriteEmbeddingSender": NixlWriteEmbeddingSender,
        "NixlWriteEmbeddingReceiver": NixlWriteEmbeddingReceiver,
        "TransferRequest": TransferRequest,
        "LocalEmbeddingReceiver": LocalEmbeddingReceiver,
        "LocalEmbeddingSender": LocalEmbeddingSender,
    }
    assert list(exports) == multimodal.__all__
    for name, value in exports.items():
        assert getattr(multimodal, name) is value


def test_unknown_attribute() -> None:
    with pytest.raises(AttributeError, match="has no attribute 'UnknownLoader'"):
        getattr(multimodal, "UnknownLoader")
