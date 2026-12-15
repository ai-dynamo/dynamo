# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real (un-mocked) CMAF streaming test for the vLLM-Omni output path.

Drives DiffusionFormatter.stream_cmaf, and the encoder session under it, through
the ACTUAL ffmpeg baked into the shipped runtime image: no encoder fake and no
ffmpeg stand-in. The streaming encoder's own real-ffmpeg tests
(common/tests/test_cmaf_encoder.py) carry no backend marker, so CI runs them in
an image without an ffmpeg that has libvpx-vp9, where they skip. This is the
pre_merge guard that the CMAF route can encode in the image that serves it: a
missing ffmpeg, or one without the encoder, FAILS here instead of skipping.

What a player depends on is checked: the stream decodes, every segment starts
on a keyframe, the timeline is continuous, the last segment carries the
remainder, and segments are delivered while frames are still being written.

Runs on the CUDA image only (gpu_0, no xpu), as test_video_encode_real.py does,
because the in-tree ffmpeg is copied into the CUDA runtime; encoding VP9
(libvpx-vp9) is CPU-only, so no GPU is used.
"""

import asyncio
import base64
import json
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from dynamo.common.utils import cmaf_encoder
from dynamo.common.utils.cmaf_encoder import StreamingCmafEncoder, cmaf_ffmpeg_path
from dynamo.common.utils.cmaf_video import (
    CMAF_INIT_TAG,
    CMAF_METADATA_TAG,
    CMAF_SEGMENT_TAG_PREFIX,
    ENV_CMAF_GOP_FRAMES,
    iter_cmaf_chunks,
    segment_tag,
)
from dynamo.common.utils.ffmpeg_command import ENV_XPU_FFMPEG_PATH

try:
    from dynamo.vllm.omni.output_formatter import DiffusionFormatter, OutputFormatter
except ImportError:
    pytest.skip("vLLM omni dependencies not available", allow_module_level=True)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.pre_merge,
    pytest.mark.gpu_0,
    pytest.mark.profiled_vram_gib(0),
    pytest.mark.timeout(120),
]

FRAMES, HEIGHT, WIDTH, FPS = 20, 64, 96, 16


@pytest.fixture(autouse=True)
def default_segment_length(monkeypatch):
    """Stream with the default segment length whatever the shell declares."""
    monkeypatch.delenv(ENV_CMAF_GOP_FRAMES, raising=False)


@pytest.fixture(autouse=True)
def software_video_encoder(monkeypatch):
    """Encode in software whatever the shell declares.

    This guards the software encoder the image ships; with a hardware encoder
    declared in the environment the stream would be AV1, or the encode would
    fail.
    """
    monkeypatch.delenv(ENV_XPU_FFMPEG_PATH, raising=False)


def _clip(frames: int = FRAMES) -> np.ndarray:
    """A float32 [0, 1] clip with gradients and motion, as a pipeline emits it."""
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH]
    clip = np.empty((frames, HEIGHT, WIDTH, 3), dtype=np.float32)
    for t in range(frames):
        clip[t, ..., 0] = xx / (WIDTH - 1)
        clip[t, ..., 1] = yy / (HEIGHT - 1)
        clip[t, ..., 2] = (4 * t % 256) / 255.0
        x0 = (3 * t) % (WIDTH - 16)
        clip[t, 24:40, x0 : x0 + 16] = 1.0
    return clip


async def _stream(clip: np.ndarray) -> list:
    """Run the clip through the formatter's CMAF stream; return its frames."""
    # One video in a length-1 list, marked as the engine's final output: the
    # shape the Wan2.1 T2V serve path hands the formatter.
    stage = SimpleNamespace(final_output_type="video", images=[clip], finished=True)
    formatter = DiffusionFormatter(
        model_name="test", media_fs=None, media_http_url=None
    )
    return [frame async for frame in formatter.stream_cmaf(stage, "req-cmaf", fps=FPS)]


def _payload(frame: dict) -> bytes:
    return base64.b64decode(frame["data"][0]["b64_json"])


def _decode(stream: bytes, tmp_path) -> tuple:
    """Decode a stream with the shipped ffmpeg; return frames and the stream line."""
    path = tmp_path / "stream.mp4"
    path.write_bytes(stream)
    proc = subprocess.run(
        [
            cmaf_ffmpeg_path(),
            "-hide_banner",
            "-i",
            str(path),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        capture_output=True,
        timeout=60,
    )
    stderr = proc.stderr.decode(errors="replace")
    assert proc.returncode == 0, stderr[-2000:]
    frames = np.frombuffer(proc.stdout, dtype=np.uint8).reshape(-1, HEIGHT, WIDTH, 3)
    info = next((line for line in stderr.splitlines() if "Video:" in line), "")
    return frames, info


def _child(buf: bytes, start: int, end: int, *path: bytes) -> tuple:
    """``(payload_start, box_end)`` of the box at ``path`` below ``[start, end)``."""
    scope = (start, end)
    for name in path:
        found = cmaf_encoder._find_child(buf, scope[0], scope[1], name)
        assert found is not None, f"no {name!r} box"
        scope = found
    return scope


def _fragment_timing(segment: bytes) -> tuple:
    """``(sequence_number, base_media_decode_time, sample_count)`` of one fragment."""
    moof = _child(segment, 0, len(segment), b"moof")
    mfhd = _child(segment, *moof, b"mfhd")
    sequence = int.from_bytes(segment[mfhd[0] + 4 : mfhd[0] + 8], "big")
    traf = _child(segment, *moof, b"traf")
    tfdt = _child(segment, *traf, b"tfdt")
    width = 8 if segment[tfdt[0]] == 1 else 4
    decode_time = int.from_bytes(segment[tfdt[0] + 4 : tfdt[0] + 4 + width], "big")
    trun = _child(segment, *traf, b"trun")
    samples = int.from_bytes(segment[trun[0] + 4 : trun[0] + 8], "big")
    return sequence, decode_time, samples


def _timescale(init: bytes) -> int:
    """Media timescale from the init segment's ``mdhd``."""
    mdhd = _child(init, 0, len(init), b"moov", b"trak", b"mdia", b"mdhd")
    offset = mdhd[0] + 4 + (16 if init[mdhd[0]] == 1 else 8)
    return int.from_bytes(init[offset : offset + 4], "big")


def test_shipped_image_passes_the_cmaf_readiness_check():
    """What every CMAF request checks before generation holds in this image."""
    OutputFormatter.check_cmaf_ready()


@pytest.mark.asyncio
async def test_omni_cmaf_stream_is_playable_vp9_in_shipped_image(tmp_path):
    clip = _clip()
    frames = await _stream(clip)

    # A missing ffmpeg, or one without libvpx-vp9, raises in _stream above.
    assert [frame["cmaf"] for frame in frames] == [
        CMAF_METADATA_TAG,
        CMAF_INIT_TAG,
        segment_tag(1),
        segment_tag(2),
        segment_tag(3),
    ]
    metadata = json.loads(_payload(frames[0]))
    assert metadata["mime_type"].startswith('video/mp4; codecs="vp09.'), metadata
    assert (metadata["width"], metadata["height"], metadata["fps"]) == (
        WIDTH,
        HEIGHT,
        FPS,
    )
    assert metadata["segment_count"] == 3  # 20 frames at 8: 8 + 8 + 4

    # What a player does: the init segment, then every media segment in order.
    stream = b"".join(_payload(frame) for frame in frames[1:])
    decoded, info = _decode(stream, tmp_path)

    assert "vp9" in info and "yuv420p" in info, info
    assert decoded.shape == clip.shape
    source = np.clip(np.rint(clip * 255.0), 0, 255)
    mse = np.mean((decoded.astype(np.float64) - source) ** 2)
    psnr = 10 * np.log10(255.0**2 / mse)
    assert psnr >= 25.0, f"decoded picture does not match the input: {psnr:.1f} dB"


@pytest.mark.asyncio
async def test_omni_cmaf_segments_each_start_on_a_keyframe(tmp_path):
    """init + segment k decodes on its own, which is what lets a player seek."""
    frames = await _stream(_clip())
    init = _payload(frames[1])

    for index, frame in enumerate(frames[2:], start=1):
        decoded, _ = _decode(init + _payload(frame), tmp_path)
        assert len(decoded) == (8, 8, 4)[index - 1], f"segment {index}"


@pytest.mark.asyncio
async def test_omni_cmaf_timeline_is_continuous_and_the_tail_is_short():
    """One muxer authors the timeline: no restart, and 20 frames end in four."""
    frames = await _stream(_clip())
    timescale = _timescale(_payload(frames[1]))
    timing = [_fragment_timing(_payload(frame)) for frame in frames[2:]]

    sequences = [sequence for sequence, _, _ in timing]
    assert sequences == list(range(sequences[0], sequences[0] + len(timing)))
    assert [samples for _, _, samples in timing] == [8, 8, 4]

    frames_before = 0
    for index, (_, decode_time, samples) in enumerate(timing, start=1):
        # tfdt is in timescale units: frames already delivered, over fps.
        assert decode_time * FPS == frames_before * timescale, f"segment {index}"
        frames_before += samples


@pytest.mark.asyncio
async def test_cmaf_segments_arrive_while_frames_are_still_being_written():
    """A segment is delivered before the session is finished.

    Frames are paced to stand in for an encode that outlasts a single write. A
    fragment is complete once the next segment's keyframe has been written, so
    an early one must surface from push(), not only from finish().
    """
    clip = np.clip(np.rint(_clip(48) * 255.0), 0, 255).astype(np.uint8)
    encoder = StreamingCmafEncoder(FPS, WIDTH, HEIGHT)
    await encoder.start()
    early: list = []
    late: list = []
    try:
        for chunk in iter_cmaf_chunks(clip, encoder.gop_frames):
            early += [tag async for tag, _ in encoder.push(chunk)]
            await asyncio.sleep(0.3)
        late = [tag async for tag, _ in encoder.finish()]
    finally:
        await encoder.aclose()

    assert CMAF_INIT_TAG in early, "the init segment waited for end of input"
    assert any(
        tag.startswith(CMAF_SEGMENT_TAG_PREFIX) for tag in early
    ), "no media segment was delivered before the input ended"
    assert len([tag for tag in early + late if tag != CMAF_INIT_TAG]) == 6
