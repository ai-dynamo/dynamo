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


def test_media_decoder_names_the_exif_data_of_the_turn():
    # SGLang and TRT-LLM build a bare MediaDecoder: it names no EXIF data, and
    # the frontend reads the default.
    decoder = MediaDecoder()
    assert decoder.exif_sources == "vllm_rs"

    decoder.exif_sources = "pillow"
    assert decoder.exif_sources == "pillow"

    with pytest.raises(ValueError, match="exiftool"):
        decoder.exif_sources = "exiftool"
    assert decoder.exif_sources == "pillow"


def test_frontend_media_config_reads_the_exif_data_that_pillow_reads():
    media_config = pytest.importorskip("dynamo.vllm.multimodal_utils.media_config")

    # vLLM's Python image loader turns an image with Pillow, so the frontend
    # must read the orientation where Pillow reads it.
    media_decoder, _ = media_config.create_frontend_media_config(True)
    assert media_decoder.apply_exif_orientation is True
    assert media_decoder.exif_sources == "pillow"


@pytest.mark.parametrize("model_type", ["inkling2", "inkling2_loop"])
def test_frontend_media_config_leaves_exif_orientation_off_for_inkling2(model_type):
    media_config = pytest.importorskip("dynamo.vllm.multimodal_utils.media_config")

    # Inkling 2's processor in vLLM decodes the encoded bytes itself and does
    # not turn the image by its EXIF orientation, so the frontend must not.
    media_decoder, _ = media_config.create_frontend_media_config(True, model_type)
    assert media_decoder.apply_exif_orientation is False

    # Every other model gets the turn, as vLLM's own image loader gives it.
    for other in ("qwen3_vl", None):
        media_decoder, _ = media_config.create_frontend_media_config(True, other)
        assert media_decoder.apply_exif_orientation is True


def test_inkling2_processor_in_vllm_does_not_turn_an_image_by_exif():
    """The reason for the Inkling 2 exception, checked against vLLM's own code.

    The recorded values are from vLLM 0.35.0 with Pillow 13.0.0: the stored
    image is 60 wide and 40 high, one row of two 40-pixel patches. Turned by
    its EXIF orientation 6 it would be 40 wide and 60 high, two rows of one.
    """
    processing = pytest.importorskip("vllm.models.inkling2.processing")
    image_io = pytest.importorskip("vllm.multimodal.media.image")
    np = pytest.importorskip("numpy")
    from io import BytesIO

    from PIL import Image, ImageOps

    from dynamo.common.multimodal.image_loader import inkling2_rgb

    stored = Image.new("RGB", (60, 40), color=(0, 0, 0))
    stored.putpixel((0, 0), (255, 0, 0))
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 degrees clockwise to show the image upright
    buffer = BytesIO()
    stored.save(buffer, format="PNG", exif=exif)
    encoded = buffer.getvalue()

    # What `vllm serve` hands the processor: the loader's image with the
    # encoded bytes beside it. The loader turned the image; the processor
    # decodes the bytes again and does not.
    served = image_io.ImageMediaIO(image_mode="RGB").load_bytes(encoded)
    assert served.media.size == (40, 60)
    processor = processing.Inkling2ImageProcessor()
    alone = processor.preprocess([served])
    assert processing.decode_image(served).shape == (40, 60, 3)
    assert alone["vision_grid_thw"].tolist() == [[1, 1, 2]]

    def worker(frontend_pixels):
        # What the worker builds from the pixels of the frontend.
        image = Image.fromarray(frontend_pixels)
        return image if image.mode == "RGB" else inkling2_rgb(image)

    # The frontend sends the image that Pillow loads. Without the EXIF turn
    # the processor gets the input of vLLM alone.
    loaded = Image.open(BytesIO(encoded))
    unturned = processor.preprocess([worker(np.asarray(loaded))])
    assert unturned["vision_grid_thw"].tolist() == [[1, 1, 2]]
    assert unturned["vision_pixels"].equal(alone["vision_pixels"])

    # With the turn it gets another image.
    turned = processor.preprocess([worker(np.asarray(ImageOps.exif_transpose(loaded)))])
    assert turned["vision_grid_thw"].tolist() == [[1, 2, 1]]
