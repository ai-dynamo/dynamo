# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the NVDEC-backed SGLang video decoder.

PyNvVideoCodec is mocked throughout -- these never touch a GPU. The point is the
*contract* SGLang's ``preprocess_video`` relies on: an ``isinstance`` check
against ``VideoDecoderWrapper``, then ``len()``, ``avg_fps`` and
``get_frames_as_tensor(indices)``.
"""

from __future__ import annotations

import os
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from dynamo.common.multimodal.codec_errors import MissingMediaDecoderError
from dynamo.sglang.request_handlers.multimodal import nvdec_video_decoder as mod
from dynamo.sglang.request_handlers.multimodal.nvdec_video_decoder import (
    NvdecVideoDecoder,
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.sglang,
    pytest.mark.gpu_0,
    pytest.mark.profiled_vram_gib(0),
    pytest.mark.pre_merge,
]

_WIDTH, _HEIGHT, _TOTAL, _FPS = 8, 6, 50, 10.0


class _FakeSimpleDecoder:
    """Stands in for nvc.SimpleDecoder: len() plus random access by index."""

    def __init__(self, path, **kwargs):
        self.path = path
        self.kwargs = kwargs
        self.requested: list[int] = []

    def __len__(self) -> int:
        return _TOTAL

    def __getitem__(self, idx):
        self.requested.append(idx)
        # Encode the index into the pixels so tests can prove which frames came back.
        return np.full((_HEIGHT, _WIDTH, 3), idx % 256, dtype=np.uint8)

    def get_stream_metadata(self):
        return SimpleNamespace(average_fps=_FPS, num_frames=_TOTAL, duration=5.0)


@pytest.fixture
def fake_nvc(monkeypatch):
    """Install a fake PyNvVideoCodec module and a passthrough frame converter."""
    nvc = MagicMock()
    nvc.SimpleDecoder = _FakeSimpleDecoder
    nvc.OutputColorType.RGB = "RGB"
    monkeypatch.setitem(sys.modules, "PyNvVideoCodec", nvc)
    # The real converter expects a CUDA DecodedFrame; our fake yields numpy already.
    monkeypatch.setattr(mod, "_frame_to_rgb_hwc", lambda frame: frame)
    return nvc


@pytest.fixture
def decoder(fake_nvc):
    d = NvdecVideoDecoder(b"fake-mp4-bytes")
    yield d
    d.close()


def test_reports_true_source_length_and_fps(decoder) -> None:
    """SGLang derives its frame policy from these, so they must be the source values."""
    assert len(decoder) == _TOTAL
    assert decoder.avg_fps == _FPS


def test_get_frames_as_tensor_returns_nhwc_uint8_cpu(decoder) -> None:
    """preprocess_video does video.permute(0, 3, 1, 2), so NHWC is required."""
    out = decoder.get_frames_as_tensor([0, 10, 20])
    assert isinstance(out, torch.Tensor)
    assert out.shape == (3, _HEIGHT, _WIDTH, 3)  # NHWC
    assert out.dtype == torch.uint8
    assert out.device.type == "cpu"


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="pinned host memory requires CUDA"
)
# The one test here that touches CUDA. It stays consistent with the file's
# gpu_0 mark because gpu_0 means "no GPU required": on the CPU-only lane it
# skips itself, and on the GPU job's gpu_0 stage it runs and guards pinning.
def test_frames_are_pinned_on_cuda(decoder) -> None:
    """Pinned memory is the performance contract of this return type.

    It lets the downstream host-to-device copy overlap instead of staging through
    a bounce buffer. The implementation degrades to unpinned rather than failing
    a request, so without this assertion a regression would show up only as lost
    throughput -- silently, and never in CI.
    """
    out = decoder.get_frames_as_tensor([0, 1, 2])
    assert out.is_pinned(), "video frames must be returned in pinned host memory"


def test_get_frames_as_tensor_returns_exactly_the_requested_frames(decoder) -> None:
    """Frame selection belongs to SGLang: return its indices, not a resample."""
    indices = [1, 17, 33, 49]
    out = decoder.get_frames_as_tensor(indices)
    assert out.shape[0] == len(indices)
    assert decoder._decoder.requested == indices
    # Pixel value encodes the source index, proving identity rather than count.
    assert [int(out[i, 0, 0, 0]) for i in range(len(indices))] == indices


def test_get_frames_as_tensor_rejects_empty_indices(decoder) -> None:
    with pytest.raises(ValueError):
        decoder.get_frames_as_tensor([])


def test_close_removes_the_backing_temp_file(fake_nvc) -> None:
    """SimpleDecoder needs a real path, so the temp file must be cleaned up."""
    d = NvdecVideoDecoder(b"fake-mp4-bytes")
    tmp_path = d._tmp_path
    assert tmp_path is not None and os.path.exists(tmp_path)
    d.close()
    assert not os.path.exists(tmp_path)
    d.close()  # idempotent


def test_temp_file_not_leaked_when_construction_fails(fake_nvc, monkeypatch) -> None:
    """__del__ never runs for an object whose __init__ raised."""
    seen: dict = {}

    class _Boom:
        def __init__(self, path, **kwargs):
            seen["path"] = path
            raise RuntimeError("decoder init failed")

    fake_nvc.SimpleDecoder = _Boom
    with pytest.raises(RuntimeError):
        NvdecVideoDecoder(b"fake-mp4-bytes")
    assert not os.path.exists(seen["path"])


def test_rejects_a_video_with_no_frames(fake_nvc) -> None:
    class _Empty(_FakeSimpleDecoder):
        def __len__(self) -> int:
            return 0

    fake_nvc.SimpleDecoder = _Empty
    with pytest.raises(RuntimeError, match="no frames"):
        NvdecVideoDecoder(b"fake-mp4-bytes")


@pytest.mark.skipif(
    not mod.SGLANG_VIDEO_DECODER_AVAILABLE, reason="SGLang not installed"
)
def test_satisfies_sglangs_isinstance_gate(decoder) -> None:
    """preprocess_video gates on isinstance -- duck typing would silently no-op.

    Without this, preprocess_video takes its ``return vr, None`` branch and
    SGLang's frame-selection policy is skipped entirely.
    """
    from sglang.srt.utils.video_decoder import VideoDecoderWrapper

    assert isinstance(decoder, VideoDecoderWrapper)


# ---------------------------------------------------------------------------
# frame_shape / get_frames_at / close lifecycle
# ---------------------------------------------------------------------------


def test_frame_shape_from_stream_metadata(fake_nvc) -> None:
    class _WithDims(_FakeSimpleDecoder):
        def get_stream_metadata(self):
            return SimpleNamespace(
                average_fps=_FPS, num_frames=_TOTAL, duration=5.0, height=7, width=9
            )

    fake_nvc.SimpleDecoder = _WithDims
    d = NvdecVideoDecoder(b"fake-mp4-bytes")
    height, width = d.frame_shape
    assert (height, width) == (7, 9)
    assert d._decoder.requested == []  # metadata path never decodes
    assert d.frame_shape == (7, 9)  # cached
    d.close()


def test_frame_shape_falls_back_to_first_frame(decoder) -> None:
    """_FakeSimpleDecoder metadata carries no height/width."""
    height, width = decoder.frame_shape
    assert (height, width) == (_HEIGHT, _WIDTH)
    assert decoder._decoder.requested == [0]
    # Cached: no further decode on repeat access.
    assert decoder.frame_shape == (_HEIGHT, _WIDTH)
    assert decoder._decoder.requested == [0]


def test_frame_shape_rejects_non_rgb_frame(fake_nvc) -> None:
    """A decoded frame without 3 channels is a decoder bug, not a shape."""

    class _Gray(_FakeSimpleDecoder):
        def __getitem__(self, idx):
            self.requested.append(idx)
            return np.full((_HEIGHT, _WIDTH), idx % 256, dtype=np.uint8)

    fake_nvc.SimpleDecoder = _Gray
    d = NvdecVideoDecoder(b"fake-mp4-bytes")
    with pytest.raises(RuntimeError, match="unexpected shape"):
        _ = d.frame_shape
    d.close()


def test_get_frames_at_returns_exact_frames_in_order(decoder) -> None:
    out = decoder.get_frames_at([2, 0, 2])
    assert isinstance(out, np.ndarray)
    assert out.shape == (3, _HEIGHT, _WIDTH, 3)
    assert out.dtype == np.uint8
    assert decoder._decoder.requested == [2, 0, 2]
    assert [int(out[i, 0, 0, 0]) for i in range(3)] == [2, 0, 2]


def test_get_frames_at_rejects_empty_indices(decoder) -> None:
    with pytest.raises(ValueError, match="at least one index"):
        decoder.get_frames_at([])


def test_close_releases_the_decoder_session(fake_nvc) -> None:
    """close() frees the NVDEC session promptly, not just the temp file."""
    d = NvdecVideoDecoder(b"fake-mp4-bytes")
    tmp_path = d._tmp_path
    assert d._decoder is not None
    d.close()
    assert d._decoder is None
    assert not os.path.exists(tmp_path)
    d.close()  # idempotent
    assert d._decoder is None


# ---------------------------------------------------------------------------
# install_load_video_passthrough
# ---------------------------------------------------------------------------


def _fake_load_video(video_file, *args, **kwargs):
    if isinstance(video_file, (bytes, bytearray)):
        return video_file
    raise ValueError(f"Unsupported video input type: {type(video_file)}")


@pytest.fixture
def fake_sglang_modules(monkeypatch):
    """Stand in for the sglang modules install_load_video_passthrough patches.

    Each module binds its own ``load_video`` name, matching how the real
    modules do ``from sglang.srt.utils import load_video`` -- patching one
    binding must not leak into another.
    """
    created = {}

    def make(name, with_load_video=True):
        m = types.ModuleType(name)
        if with_load_video:
            m.load_video = _fake_load_video
        monkeypatch.setitem(sys.modules, name, m)
        created[name] = m
        return m

    encoder = make("sglang.srt.disaggregation.encoder.preprocessor")
    make("sglang.srt.multimodal.multimodal_processor_mixin")
    make("sglang.srt.multimodal.media_io")
    make("sglang.srt.multimodal.processors.base_processor")
    make("sglang.srt.multimodal.processors.custom_model")
    make("sglang.srt.utils")
    make("sglang.srt.utils.common")

    class _Wrapper:
        pass

    monkeypatch.setattr(mod, "SGLANG_VIDEO_DECODER_AVAILABLE", True)
    monkeypatch.setattr(mod, "VideoDecoderWrapper", _Wrapper)
    monkeypatch.setattr(mod, "get_encoder_preprocessor_modules", lambda: (encoder,))
    return created


def test_install_load_video_passthrough_patches_each_binding(
    fake_sglang_modules,
) -> None:
    mod.install_load_video_passthrough()
    wrapper_instance = mod.VideoDecoderWrapper()
    for name in (
        "sglang.srt.disaggregation.encoder.preprocessor",
        "sglang.srt.multimodal.multimodal_processor_mixin",
        "sglang.srt.multimodal.media_io",
        "sglang.srt.multimodal.processors.base_processor",
        "sglang.srt.multimodal.processors.custom_model",
        "sglang.srt.utils",
        "sglang.srt.utils.common",
    ):
        lv = fake_sglang_modules[name].load_video
        assert lv(wrapper_instance) is wrapper_instance, name
        # Non-decoder input still flows to the original implementation.
        assert lv(b"raw-bytes") == b"raw-bytes", name


def test_install_load_video_passthrough_is_idempotent(fake_sglang_modules) -> None:
    mod.install_load_video_passthrough()
    first = fake_sglang_modules["sglang.srt.utils"].load_video
    mod.install_load_video_passthrough()
    assert fake_sglang_modules["sglang.srt.utils"].load_video is first


# ---------------------------------------------------------------------------
# engine_model_type / nvdec_video_enabled / resolve_sglang_video_inputs
# ---------------------------------------------------------------------------


def test_engine_model_type_reads_hf_config() -> None:
    engine = SimpleNamespace(
        tokenizer_manager=SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(model_type="qwen3_vl")
            )
        )
    )
    assert mod.engine_model_type(engine) == "qwen3_vl"


def test_engine_model_type_missing_returns_empty() -> None:
    assert mod.engine_model_type(SimpleNamespace()) == ""
    assert (
        mod.engine_model_type(SimpleNamespace(tokenizer_manager=SimpleNamespace()))
        == ""
    )


def test_engine_mm_processor_name_reads_processor() -> None:
    class Glm4vImageProcessor:
        pass

    engine = SimpleNamespace(
        tokenizer_manager=SimpleNamespace(mm_processor=Glm4vImageProcessor())
    )
    assert mod.engine_mm_processor_name(engine) == "Glm4vImageProcessor"


def test_engine_mm_processor_name_missing_returns_empty() -> None:
    assert mod.engine_mm_processor_name(SimpleNamespace()) == ""
    assert (
        mod.engine_mm_processor_name(
            SimpleNamespace(tokenizer_manager=SimpleNamespace())
        )
        == ""
    )
    assert (
        mod.engine_mm_processor_name(
            SimpleNamespace(tokenizer_manager=SimpleNamespace(mm_processor=None))
        )
        == ""
    )


@pytest.mark.asyncio
async def test_resolve_returns_urls_when_nvdec_disabled(monkeypatch) -> None:
    monkeypatch.setattr(
        mod,
        "nvdec_video_enabled",
        lambda model_type="", *, mm_processor_name="": False,
    )
    urls = ["https://example.com/v.mp4"]
    assert await mod.resolve_sglang_video_inputs(urls, model_type="anything") is urls
    assert await mod.resolve_sglang_video_inputs([]) == []
    assert await mod.resolve_sglang_video_inputs(None) is None


@pytest.mark.asyncio
async def test_resolve_gated_model_type_returns_urls(monkeypatch) -> None:
    """A gated model_type must keep the raw URLs even with NVDEC available."""
    monkeypatch.delenv(mod.DISABLE_ENV, raising=False)
    monkeypatch.setattr(mod, "nvdec_available", lambda: True)
    urls = ["https://example.com/v.mp4"]
    out = await mod.resolve_sglang_video_inputs(urls, model_type="qwen3_vl")
    assert out is urls


@pytest.mark.parametrize(
    "model_type",
    ["dots3_note", "moss_vl", "bailing_moe_v3_vl", "mimo_v2_flash"],
)
@pytest.mark.asyncio
async def test_resolve_raw_video_model_type_returns_urls(
    monkeypatch, model_type
) -> None:
    """Raw-video model types keep URLs even with NVDEC available."""
    monkeypatch.delenv(mod.DISABLE_ENV, raising=False)
    monkeypatch.setattr(mod, "nvdec_available", lambda: True)
    urls = ["https://example.com/v.mp4"]
    out = await mod.resolve_sglang_video_inputs(urls, model_type=model_type)
    assert out is urls


@pytest.mark.parametrize(
    "processor",
    [
        "DotsNoteOmniProcessor",
        "MossVLImageProcessor",
        "BailingMMMultimodalProcessor",
        "MiMoV2Processor",
        "TransformersAutoMultimodalProcessor",
    ],
)
@pytest.mark.asyncio
async def test_resolve_raw_video_processor_returns_urls(monkeypatch, processor) -> None:
    """Raw-video processors gate NVDEC regardless of a generic model_type."""
    monkeypatch.delenv(mod.DISABLE_ENV, raising=False)
    monkeypatch.setattr(mod, "nvdec_available", lambda: True)
    urls = ["https://example.com/v.mp4"]
    out = await mod.resolve_sglang_video_inputs(
        urls, model_type="custom_vlm", mm_processor_name=processor
    )
    assert out is urls


@pytest.mark.asyncio
async def test_disable_env_returns_urls_unchanged(resolver_env, monkeypatch) -> None:
    """DYN_DISABLE_NVDEC overrides availability and leaves URLs untouched."""
    monkeypatch.setenv(mod.DISABLE_ENV, "1")
    assert mod.nvdec_video_enabled() is False
    urls = ["https://example.com/a.mp4"]
    assert await mod.resolve_sglang_video_inputs(urls) is urls


@pytest.fixture
def resolver_env(monkeypatch):
    """NVDEC enabled; fetch/validate/probe all faked at the module seam."""
    monkeypatch.delenv(mod.DISABLE_ENV, raising=False)
    monkeypatch.setattr(mod, "nvdec_available", lambda: True)

    async def _validate(url, policy):
        return url

    async def _fetch(url, timeout, *, policy, max_bytes):
        return b"container:h264"

    monkeypatch.setattr(mod, "validate_media_url", _validate)
    monkeypatch.setattr(mod, "fetch_bytes", _fetch)
    monkeypatch.setattr(mod, "is_local_media_url", lambda url: url.startswith("data:"))

    async def _read_local(url, policy):
        return b"container:h264"

    monkeypatch.setattr(mod, "read_local_media_bytes", _read_local)
    monkeypatch.setattr(mod, "probe_video_codec", lambda content: "h264")
    monkeypatch.setattr(mod, "should_use_nvdec", lambda codec: codec == "h264")

    constructed = []

    class _FakeNvdec:
        def __init__(self, content):
            self.content = content
            self.closed = False
            constructed.append(self)

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(mod, "NvdecVideoDecoder", _FakeNvdec)
    return SimpleNamespace(constructed=constructed, FakeNvdec=_FakeNvdec)


@pytest.mark.asyncio
async def test_resolve_hw_codec_returns_nvdec_decoder(resolver_env) -> None:
    out = await mod.resolve_sglang_video_inputs(
        ["https://example.com/a.mp4", "data:video/mp4;base64,AAAA", b"already-bytes"]
    )
    assert out is not None
    assert len(out) == 3
    assert isinstance(out[0], resolver_env.FakeNvdec)
    assert isinstance(out[1], resolver_env.FakeNvdec)
    assert out[2] == b"already-bytes"
    assert len(resolver_env.constructed) == 2


@pytest.mark.asyncio
async def test_resolve_compatible_processor_still_routes_to_nvdec(
    resolver_env,
) -> None:
    out = await mod.resolve_sglang_video_inputs(
        ["https://example.com/a.mp4"],
        model_type="custom_vlm",
        mm_processor_name="Glm4vImageProcessor",
    )
    assert out is not None
    assert isinstance(out[0], resolver_env.FakeNvdec)


@pytest.mark.asyncio
async def test_resolve_closes_prior_decoders_on_error(
    resolver_env, monkeypatch
) -> None:
    """If a later video fails in a multi-video request, close earlier decoders."""

    async def _validate(url, policy):
        if "bad" in url:
            raise ValueError("blocked URL")
        return url

    monkeypatch.setattr(mod, "validate_media_url", _validate)
    with pytest.raises(ValueError, match="blocked URL"):
        await mod.resolve_sglang_video_inputs(
            ["https://example.com/ok.mp4", "https://example.com/bad.mp4"]
        )
    assert len(resolver_env.constructed) == 1
    assert resolver_env.constructed[0].closed is True


@pytest.mark.asyncio
async def test_resolve_sw_codec_without_software_decoder_raises(
    resolver_env, monkeypatch
) -> None:
    monkeypatch.setattr(mod, "probe_video_codec", lambda content: "vp9")
    monkeypatch.setattr(mod, "software_video_decoder_imports", lambda: False)
    with pytest.raises(MissingMediaDecoderError):
        await mod.resolve_sglang_video_inputs(["https://example.com/a.webm"])


@pytest.mark.asyncio
async def test_resolve_sw_codec_returns_validated_bytes(
    resolver_env, monkeypatch
) -> None:
    monkeypatch.setattr(mod, "probe_video_codec", lambda content: "vp9")
    monkeypatch.setattr(mod, "software_video_decoder_imports", lambda: True)
    out = await mod.resolve_sglang_video_inputs(["https://example.com/a.webm"])
    assert out == [b"container:h264"]


@pytest.mark.asyncio
async def test_resolve_decoder_failure_falls_back_to_bytes(
    resolver_env, monkeypatch
) -> None:
    class _Boom:
        def __init__(self, content):
            raise RuntimeError("nvdec exploded")

    monkeypatch.setattr(mod, "NvdecVideoDecoder", _Boom)
    monkeypatch.setattr(mod, "software_video_decoder_imports", lambda: True)
    out = await mod.resolve_sglang_video_inputs(["https://example.com/a.mp4"])
    assert out == [b"container:h264"]


@pytest.mark.asyncio
async def test_resolve_decoder_failure_without_software_decoder_raises(
    resolver_env, monkeypatch
) -> None:
    class _Boom:
        def __init__(self, content):
            raise RuntimeError("nvdec exploded")

    monkeypatch.setattr(mod, "NvdecVideoDecoder", _Boom)
    monkeypatch.setattr(mod, "software_video_decoder_imports", lambda: False)
    with pytest.raises(MissingMediaDecoderError):
        await mod.resolve_sglang_video_inputs(["https://example.com/a.mp4"])


@pytest.mark.asyncio
async def test_resolve_decoder_failure_logs_request_id(
    resolver_env, monkeypatch, caplog
) -> None:
    class _Boom:
        def __init__(self, content):
            raise RuntimeError("nvdec exploded")

    monkeypatch.setattr(mod, "NvdecVideoDecoder", _Boom)
    monkeypatch.setattr(mod, "software_video_decoder_imports", lambda: True)
    with caplog.at_level("WARNING", logger=mod.__name__):
        out = await mod.resolve_sglang_video_inputs(
            ["https://example.com/a.mp4"], request_id="req-42"
        )
    assert out == [b"container:h264"]
    assert any("req-42" in record.getMessage() for record in caplog.records)


@pytest.mark.asyncio
async def test_resolve_probe_typeerror_propagates(resolver_env, monkeypatch) -> None:
    """A bug in probing is not a decoder failure to fall back from."""

    def _boom(content):
        raise TypeError("probe bug")

    monkeypatch.setattr(mod, "probe_video_codec", _boom)
    monkeypatch.setattr(mod, "software_video_decoder_imports", lambda: True)
    with pytest.raises(TypeError):
        await mod.resolve_sglang_video_inputs(["https://example.com/a.mp4"])


@pytest.mark.asyncio
async def test_resolve_decoder_typeerror_propagates(resolver_env, monkeypatch) -> None:
    class _Boom:
        def __init__(self, content):
            raise TypeError("decoder bug")

    monkeypatch.setattr(mod, "NvdecVideoDecoder", _Boom)
    monkeypatch.setattr(mod, "software_video_decoder_imports", lambda: True)
    with pytest.raises(TypeError):
        await mod.resolve_sglang_video_inputs(["https://example.com/a.mp4"])


@pytest.mark.asyncio
async def test_resolve_pynvvc_exception_falls_back(
    resolver_env, monkeypatch, fake_nvc
) -> None:
    """PyNvVideoCodec's pybind11 exceptions subclass Exception directly."""

    class PyNvVCExceptionDecode(Exception):
        pass

    fake_nvc.PyNvVCExceptionDecode = PyNvVCExceptionDecode

    class _Boom:
        def __init__(self, content):
            raise PyNvVCExceptionDecode("hardware decode failed")

    monkeypatch.setattr(mod, "NvdecVideoDecoder", _Boom)
    monkeypatch.setattr(mod, "software_video_decoder_imports", lambda: True)
    out = await mod.resolve_sglang_video_inputs(["https://example.com/a.mp4"])
    assert out == [b"container:h264"]


@pytest.mark.asyncio
async def test_resolve_pynvvc_exception_without_software_decoder_raises(
    resolver_env, monkeypatch, fake_nvc
) -> None:
    class PyNvVCExceptionDecode(Exception):
        pass

    fake_nvc.PyNvVCExceptionDecode = PyNvVCExceptionDecode

    class _Boom:
        def __init__(self, content):
            raise PyNvVCExceptionDecode("hardware decode failed")

    monkeypatch.setattr(mod, "NvdecVideoDecoder", _Boom)
    monkeypatch.setattr(mod, "software_video_decoder_imports", lambda: False)
    with pytest.raises(MissingMediaDecoderError):
        await mod.resolve_sglang_video_inputs(["https://example.com/a.mp4"])


# ---------------------------------------------------------------------------
# software_video_decoder_imports
# ---------------------------------------------------------------------------


def _raising_import(exc):
    def _import(name):
        raise exc

    return _import


@pytest.mark.parametrize(
    "exc",
    [ImportError("no decord"), OSError("bad so"), RuntimeError("ffmpeg libs missing")],
)
def test_software_decoder_import_failures_count_as_absent(monkeypatch, exc) -> None:
    """Broken installs (incl. torchcodec's missing-FFmpeg RuntimeError) -> False."""
    monkeypatch.setattr(mod.importlib, "import_module", _raising_import(exc))
    assert mod.software_video_decoder_imports() is False


def test_software_decoder_unexpected_error_propagates(monkeypatch) -> None:
    monkeypatch.setattr(
        mod.importlib, "import_module", _raising_import(TypeError("weird"))
    )
    with pytest.raises(TypeError):
        mod.software_video_decoder_imports()


def test_software_decoder_importable_returns_true(monkeypatch) -> None:
    monkeypatch.setattr(
        mod.importlib, "import_module", lambda name: types.ModuleType(name)
    )
    assert mod.software_video_decoder_imports() is True
