# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes
import os
import subprocess
from pathlib import Path

import pytest

from dynamo.llm import MediaDecoder

pytestmark = [
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.multimodal,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]


# The names the frontend's video decoder loads libvpx by. The decoder is
# dynamo-multimodal's (video_decode/vpx.rs in ai-dynamo/frontend-crates).
LIBVPX_NAMES = ("libvpx.so.9", "libvpx.so.8", "libvpx.so.7", "libvpx.so")


def _loads(library: str) -> bool:
    try:
        ctypes.CDLL(library)
    except OSError:
        return False
    return True


def test_vllm_runtime_includes_working_frontend_video_decoder(tmp_path: Path):
    decoder = MediaDecoder()
    assert hasattr(decoder, "enable_video")
    decoder.enable_video({"num_frames": 2, "strict": True})

    # MediaDecoder is configuration-only, and the Rust extension links no video
    # library: the frontend decodes VP8/VP9 with a libvpx that it loads at run
    # time, and every video request fails without one. Load it the same way.
    assert any(
        _loads(name) for name in LIBVPX_NAMES
    ), f"the image has none of {LIBVPX_NAMES}; frontend video decoding needs one"

    # The in-tree FFmpeg is a separate user of VP9: video output encodes with
    # it, and the vllm-rs sidecar decodes with it. Decode and encode a VP9
    # fixture to prove that its allowlist still has both.
    fixture = (
        Path(__file__).resolve().parents[6]
        / "lib/frontend/llm/tests/data/media/2p_10.mp4"
    )
    output = tmp_path / "decoded.webm"
    ffmpeg = os.environ.get("IMAGEIO_FFMPEG_EXE") or "ffmpeg"
    result = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(fixture),
            "-frames:v",
            "2",
            "-an",
            "-c:v",
            "libvpx-vp9",
            str(output),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr
    assert output.stat().st_size > 0


def test_frontend_media_config_applies_exif_orientation():
    # SGLang and TRT-LLM build a bare MediaDecoder and rely on this default.
    assert MediaDecoder().apply_exif_orientation is False

    # The multimodal_utils package imports vLLM, which runtime-only images lack.
    media_config = pytest.importorskip("dynamo.vllm.multimodal_utils.media_config")

    # vLLM's loader applies EXIF, so the frontend must rotate to match it.
    media_decoder, media_fetcher = media_config.create_frontend_media_config(True)
    assert media_decoder is not None and media_fetcher is not None
    assert media_decoder.apply_exif_orientation is True

    assert media_config.create_frontend_media_config(False) == (None, None)
