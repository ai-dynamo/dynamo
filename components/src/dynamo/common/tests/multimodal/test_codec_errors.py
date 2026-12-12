# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the actionable unsupported-codec error builders."""

import pytest

from dynamo.common.multimodal import codec_errors
from dynamo.common.multimodal.codec_errors import (
    MissingMediaDecoderError,
    audio_decoder_missing,
    has_media_signature,
    video_decoder_missing,
)
from dynamo.common.utils.install_media_decoders import VALIDATED_SPECS

pytestmark = [pytest.mark.unit, pytest.mark.pre_merge, pytest.mark.gpu_0]


@pytest.fixture(autouse=True)
def _carrier_absent(carrier_imports):
    """Make missing-carrier messages independent of installed packages."""
    carrier_imports()


def test_import_error_describes_a_module_that_fails_to_load():
    inner = ImportError("libavcodec.so: cannot open shared object file", name="av")
    outer = ImportError("Please install vllm[audio] for audio support")
    outer.__cause__ = inner

    assert codec_errors.describe_import_error(outer) == (
        "Please install vllm[audio] for audio support; failed to import module 'av': "
        "libavcodec.so: cannot open shared object file"
    )


def test_video_message_names_codec_and_spec(monkeypatch):
    monkeypatch.setattr(codec_errors, "nvdec_available", lambda: True)
    err = video_decoder_missing("vllm", "opencv-python-headless", "cv2", "vp9")

    assert isinstance(err, MissingMediaDecoderError)
    msg = str(err)
    assert "'vp9'" in msg
    assert "cv2" in msg
    # The bounded spec comes verbatim from the installer's constants, so the
    # message and the documented install can never drift apart.
    assert VALIDATED_SPECS["opencv-python-headless"] in msg
    assert "install_media_decoders vllm" in msg
    # Non-hardware codec: the hardware alternative is re-encoding.
    assert "H.264/H.265" in msg


def test_present_but_unusable_carrier_pins_the_installed_version(
    monkeypatch, carrier_imports
):
    """Replacing codec-free OpenCV must preserve the installed version."""
    carrier_imports(present=("cv2",))
    monkeypatch.setattr(
        codec_errors.importlib.metadata, "version", lambda p: "5.0.0.93"
    )
    msg = str(video_decoder_missing("vllm", "opencv-python-headless", "cv2", "vp9"))
    assert "--force-reinstall" in msg
    assert "--only-binary opencv-python-headless" in msg
    assert "opencv-python-headless==5.0.0.93" in msg
    assert VALIDATED_SPECS["opencv-python-headless"] not in msg


def test_present_carrier_without_metadata_requests_its_version(
    monkeypatch, carrier_imports
):
    """Without metadata, match the library version plus its packaging revision."""
    carrier_imports(present=("cv2",))

    def _missing(_package):
        raise codec_errors.importlib.metadata.PackageNotFoundError

    monkeypatch.setattr(codec_errors.importlib.metadata, "version", _missing)
    msg = str(video_decoder_missing("vllm", "opencv-python-headless", "cv2", "vp9"))
    assert "print(cv2.__version__)" in msg
    assert "opencv-python-headless==<cv2-version>.*" in msg
    assert VALIDATED_SPECS["opencv-python-headless"] not in msg
    assert "--force-reinstall" in msg


def test_broken_carrier_is_not_treated_as_the_source_build(carrier_imports):
    """Broken imports need a reinstall, not a missing-video-backend diagnosis."""
    carrier_imports(error=OSError("libGL.so.1: cannot open shared object file"))

    msg = str(
        video_decoder_missing(
            "vllm",
            "opencv-python-headless",
            "cv2",
            "vp9",
            cause="libGL.so.1: cannot open shared object file",
        )
    )
    assert "built without a video backend" not in msg
    assert VALIDATED_SPECS["opencv-python-headless"] in msg
    assert "--force-reinstall" in msg
    # Without this, pip may rebuild the codec-free sdist the operator is
    # trying to replace.
    assert "--only-binary opencv-python-headless" in msg
    # The carrier's own words are what identify the real fault.
    assert "libGL.so.1" in msg


def test_hw_codec_without_nvdec_points_at_driver_capability(monkeypatch):
    """H.264 with NVDEC unavailable is a capability problem first.

    The primary remedy is granting the container the 'video' driver
    capability, not installing a software decoder -- the message must lead
    with that.
    """
    monkeypatch.setattr(codec_errors, "nvdec_available", lambda: False)
    err = video_decoder_missing("vllm", "opencv-python-headless", "cv2", "h264")

    msg = str(err)
    assert "NVDEC is unavailable" in msg
    assert "NVIDIA_DRIVER_CAPABILITIES" in msg
    assert VALIDATED_SPECS["opencv-python-headless"] in msg


def test_hw_codec_with_nvdec_available_uses_generic_wording(monkeypatch):
    """h264 + NVDEC available but decode still fell through to software:
    the capability lead would be wrong, so the generic wording applies."""
    monkeypatch.setattr(codec_errors, "nvdec_available", lambda: True)
    err = video_decoder_missing("vllm", "opencv-python-headless", "cv2", "h264")

    assert "NVDEC is unavailable" not in str(err)


def test_unknown_codec_still_actionable(monkeypatch):
    monkeypatch.setattr(codec_errors, "nvdec_available", lambda: True)
    err = video_decoder_missing("sglang", "decord2", "decord", None)

    msg = str(err)
    assert "an undetected codec" in msg
    assert VALIDATED_SPECS["decord2"] in msg
    assert "install_media_decoders sglang" in msg


def test_audio_message_has_no_hardware_alternative():
    err = audio_decoder_missing("vllm")

    msg = str(err)
    assert isinstance(err, MissingMediaDecoderError)
    assert VALIDATED_SPECS["av"] in msg
    assert "NVDEC does not decode audio" in msg
    assert "install_media_decoders vllm" in msg


def test_cause_text_is_appended_and_optional(monkeypatch):
    """The underlying decoder text must survive wraps whose handlers ship
    only str(exc) to the client; absent a cause, no dangling suffix."""
    monkeypatch.setattr(codec_errors, "nvdec_available", lambda: True)
    with_cause = video_decoder_missing(
        "vllm", "opencv-python-headless", "cv2", "vp9", cause="No module named 'cv2'"
    )
    assert "(decoder reported: No module named 'cv2')" in str(with_cause)
    without = video_decoder_missing("vllm", "opencv-python-headless", "cv2", "vp9")
    assert "decoder reported" not in str(without)
    audio = audio_decoder_missing("vllm", cause="Please install vllm[audio]")
    assert "(decoder reported: Please install vllm[audio])" in str(audio)


def test_error_is_not_a_value_error():
    """Handlers map ValueError to client 4xx; a missing decoder is deployment
    configuration and must not be blamed on the request."""
    assert not issubclass(MissingMediaDecoderError, ValueError)
    assert issubclass(MissingMediaDecoderError, RuntimeError)


def test_every_referenced_package_has_a_validated_spec():
    """The builders promise a bounded spec for these packages; keep the
    installer's table covering them."""
    for package in ("opencv-python-headless", "decord2", "av"):
        spec = VALIDATED_SPECS[package]
        assert ">=" in spec and ",<" in spec


@pytest.mark.parametrize(
    "head, is_audio",
    [
        (b"RIFF\x24\x00\x00\x00WAVEfmt ", True),
        (b"RF64\xff\xff\xff\xffWAVEds64", True),
        (b"FORM\x00\x00\x00\x00AIFFCOMM", True),
        (b"fLaC\x00\x00\x00\x22", True),
        (b"OggS\x00\x02", True),
        (b"ID3\x04\x00", True),
        (b"\xff\xfb\x90\x00", True),  # MPEG-1 Layer III frame
        (b"\xff\xf1\x50\x80", True),  # ADTS AAC frame
        (b"\x56\xe0\x00\x20" + b"\x00" * 40, True),  # AAC LOAS/LATM
        (b"\x00\x00\x00\x20ftypM4A ", True),
        (b"\x1a\x45\xdf\xa3\x01\x00", True),
        (codec_errors._ASF_HEADER, True),
        (b"caff\x00\x01", True),
        (b".snd\x00\x00\x00\x18", True),
        (b"#!AMR\n", True),
        # Video containers can carry the soundtrack of use_audio_in_video.
        (b"RIFF\x24\x00\x00\x00AVI LIST", True),
        (b"\x00\x00\x00\x08wide\x00\x00\x00\x00mdat", True),
        (b"\x00\x00\x01\x00moov", True),
        ((b"\x47" + b"\x00" * 187) * 3, True),  # MPEG-TS
        (b"\x00\x00\x01\xba\x44", True),  # MPEG-PS
        (b"FLV\x01\x05", True),
        (b"\x0b\x77\x5a\x3c", True),  # raw AC-3
        (b"\x7f\xfe\x80\x01\xfc", True),  # raw DTS
        (b"\xff\x1f\x00\xe8\x07", True),  # 14-bit DTS
        (b"wvpk\x00\x00", True),
        (b"MAC \x96\x0f", True),
        (b"TTA1\x01\x00", True),
        (b"MPCK\x53\x48", True),
        (b"MP+\x07", True),
        (b"NOT_A_VALID_WAV_HEADER_1234567890" * 16, False),
        (b"G" + b"\x00" * 400, False),  # one 0x47 is not MPEG-TS
        (b"\x89PNG\r\n\x1a\n", False),
        (b"\xff\x00", False),
        (b"", False),
    ],
)
def test_has_media_signature(head, is_audio):
    assert has_media_signature(head) is is_audio
