# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the NVDEC-backed SGLang video decoder.

PyNvVideoCodec is mocked throughout -- these never touch a GPU. The point is the
*contract* SGLang's ``preprocess_video`` relies on: an ``isinstance`` check
against ``VideoDecoderWrapper``, then ``len()``, ``avg_fps`` and
``get_frames_as_tensor(indices)``.
"""

from __future__ import annotations

import base64
import os
import socket
import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from dynamo.common.http import get_default_client
from dynamo.common.http.base import collect_capped
from dynamo.common.http.url_validator import (
    MediaSizeError,
    UrlValidationError,
    UrlValidationPolicy,
)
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


def _fake_load_video(video_file, *args, **kwargs):
    if isinstance(video_file, (bytes, bytearray)):
        return video_file
    raise ValueError(f"Unsupported video input type: {type(video_file)}")


@pytest.fixture
def fake_sglang_modules(monkeypatch):
    """Each module binds its own ``load_video`` name, matching how the real
    modules do ``from sglang.srt.utils import load_video``."""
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


def test_engine_model_type() -> None:
    engine = SimpleNamespace(
        tokenizer_manager=SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(model_type="qwen3_vl")
            )
        )
    )
    assert mod.engine_model_type(engine) == "qwen3_vl"
    assert mod.engine_model_type(SimpleNamespace()) == ""
    assert (
        mod.engine_model_type(SimpleNamespace(tokenizer_manager=SimpleNamespace()))
        == ""
    )


def test_engine_mm_processor_name() -> None:
    class Glm4vImageProcessor:
        pass

    engine = SimpleNamespace(
        tokenizer_manager=SimpleNamespace(mm_processor=Glm4vImageProcessor())
    )
    assert mod.engine_mm_processor_name(engine) == "Glm4vImageProcessor"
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


@pytest.mark.parametrize(
    "model_type",
    ["qwen3_vl", "dots3_note", "moss_vl", "bailing_moe_v3_vl", "mimo_v2_flash"],
)
@pytest.mark.asyncio
async def test_resolve_gated_model_type_returns_urls(monkeypatch, model_type) -> None:
    """Gated model types keep raw URLs even with NVDEC available."""
    monkeypatch.delenv(mod.DISABLE_ENV, raising=False)
    monkeypatch.setattr(mod, "nvdec_available", lambda: True)
    urls = ["https://example.com/v.mp4"]
    assert await mod.resolve_sglang_video_inputs(urls, model_type=model_type) is urls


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

    async def _read_local(url, policy, *, max_bytes=None):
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


def _failing_decoder(exc):
    class _Boom:
        def __init__(self, content):
            raise exc

    return _Boom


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


@pytest.mark.parametrize("has_sw", [False, True])
@pytest.mark.asyncio
async def test_resolve_sw_codec_fallback(resolver_env, monkeypatch, has_sw) -> None:
    monkeypatch.setattr(mod, "probe_video_codec", lambda content: "vp9")
    monkeypatch.setattr(mod, "software_video_decoder_imports", lambda: has_sw)
    if has_sw:
        out = await mod.resolve_sglang_video_inputs(["https://example.com/a.webm"])
        assert out == [b"container:h264"]
    else:
        with pytest.raises(MissingMediaDecoderError):
            await mod.resolve_sglang_video_inputs(["https://example.com/a.webm"])


@pytest.mark.parametrize("use_pynvvc", [False, True])
@pytest.mark.parametrize("has_sw", [False, True])
@pytest.mark.asyncio
async def test_resolve_decoder_failure_fallback(
    resolver_env, monkeypatch, fake_nvc, caplog, use_pynvvc, has_sw
) -> None:
    """Fall back to bytes on decoder failure, or raise MissingMediaDecoderError."""
    if use_pynvvc:
        # PyNvVideoCodec's pybind11 exceptions subclass Exception directly.
        class PyNvVCExceptionDecode(Exception):
            pass

        fake_nvc.PyNvVCExceptionDecode = PyNvVCExceptionDecode
        exc = PyNvVCExceptionDecode("hardware decode failed")
    else:
        exc = RuntimeError("nvdec exploded")
    monkeypatch.setattr(mod, "NvdecVideoDecoder", _failing_decoder(exc))
    monkeypatch.setattr(mod, "software_video_decoder_imports", lambda: has_sw)
    if has_sw:
        with caplog.at_level("WARNING", logger=mod.__name__):
            out = await mod.resolve_sglang_video_inputs(
                ["https://example.com/a.mp4"], request_id="req-42"
            )
        assert out == [b"container:h264"]
        assert any("req-42" in record.getMessage() for record in caplog.records)
    else:
        with pytest.raises(MissingMediaDecoderError):
            await mod.resolve_sglang_video_inputs(["https://example.com/a.mp4"])


@pytest.mark.parametrize("target", ["probe_video_codec", "NvdecVideoDecoder"])
@pytest.mark.asyncio
async def test_resolve_unexpected_typeerror_propagates(
    resolver_env, monkeypatch, target
) -> None:
    """Bugs in probing/decoding are not decoder failures to fall back from."""
    if target == "probe_video_codec":

        def _probe_boom(content):
            raise TypeError("probe bug")

        monkeypatch.setattr(mod, target, _probe_boom)
    else:
        monkeypatch.setattr(mod, target, _failing_decoder(TypeError("decoder bug")))
    monkeypatch.setattr(mod, "software_video_decoder_imports", lambda: True)
    with pytest.raises(TypeError):
        await mod.resolve_sglang_video_inputs(["https://example.com/a.mp4"])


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


# ---------------------------------------------------------------------------
# SGLang media security policy <-> UrlValidationPolicy
# ---------------------------------------------------------------------------


def _module_stub(monkeypatch, name, **attrs):
    m = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(m, key, value)
    monkeypatch.setitem(sys.modules, name, m)
    return m


def _clear_sglang_allowlist_sources(monkeypatch) -> None:
    for name in ("sglang.srt.multimodal.media_io", "sglang.srt.runtime_context"):
        monkeypatch.delitem(sys.modules, name, raising=False)


def _engine_with_server_args(**kwargs):
    return SimpleNamespace(server_args=SimpleNamespace(**kwargs))


@pytest.mark.parametrize(
    ("media_io_attrs", "expected"),
    [
        # media_url_security_config() is SGLang 1.0.0's resolution point.
        (
            {
                "media_url_security_config": lambda: (
                    ["Example.COM"],
                    64,
                    30.0,
                    True,
                    False,
                )
            },
            mod.SglangMediaSecurityPolicy(
                allowed_domains=frozenset({"example.com"}),
                max_file_size_bytes=64 * 1024 * 1024,
                timeout=30.0,
            ),
        ),
        # 6-tuple carries allowed_local_media_paths at index 5.
        (
            {
                "media_url_security_config": lambda: (
                    ["d.com"],
                    1,
                    120.0,
                    False,
                    False,
                    ["/data/media"],
                )
            },
            mod.SglangMediaSecurityPolicy(
                allowed_domains=frozenset({"d.com"}),
                max_file_size_bytes=1024 * 1024,
                timeout=120.0,
                allow_local_files=False,
                allowed_local_paths=("/data/media",),
            ),
        ),
        # Fallback module attributes when no config callable exists.
        (
            {
                "_allowed_media_domains": ["a.example.com"],
                "media_url_max_file_size_bytes": lambda: 8 * 1024 * 1024,
                "_media_url_timeout": 45.0,
                "_allow_local_media_files": False,
                "_allowed_local_media_paths": ["/tmp/vids"],
            },
            mod.SglangMediaSecurityPolicy(
                allowed_domains=frozenset({"a.example.com"}),
                max_file_size_bytes=8 * 1024 * 1024,
                timeout=45.0,
                allow_local_files=False,
                allowed_local_paths=("/tmp/vids",),
            ),
        ),
    ],
    ids=["config-5tuple", "config-6tuple", "module-attrs"],
)
def test_engine_media_security_policy_media_io(
    monkeypatch, media_io_attrs, expected
) -> None:
    _clear_sglang_allowlist_sources(monkeypatch)
    _module_stub(monkeypatch, "sglang.srt.multimodal.media_io", **media_io_attrs)
    assert mod.engine_media_security_policy() == expected


@pytest.mark.parametrize(
    ("engine_kwargs", "expected_fields"),
    [
        (
            {
                "server_args": _engine_with_server_args(
                    allowed_media_domains=["sa.example.com"]
                ).server_args
            },
            {"allowed_domains": frozenset({"sa.example.com"})},
        ),
        (
            {
                "engine": _engine_with_server_args(
                    media_url_max_file_size_mb=2, media_url_timeout=99.0
                )
            },
            {"max_file_size_bytes": 2 * 1024 * 1024, "timeout": 99.0},
        ),
        (
            {
                "engine": SimpleNamespace(
                    tokenizer_manager=SimpleNamespace(
                        server_args=SimpleNamespace(
                            allowed_media_domains=["tm.example.com"],
                            allow_local_media_files=False,
                        )
                    )
                )
            },
            {
                "allowed_domains": frozenset({"tm.example.com"}),
                "allow_local_files": False,
            },
        ),
        ({"engine": SimpleNamespace()}, "runtime_context"),
    ],
    ids=["server_args", "engine.server_args", "tokenizer_manager", "runtime_context"],
)
def test_engine_media_security_policy_from_args(
    monkeypatch, engine_kwargs, expected_fields
) -> None:
    _clear_sglang_allowlist_sources(monkeypatch)
    if expected_fields == "runtime_context":
        _module_stub(
            monkeypatch,
            "sglang.srt.runtime_context",
            get_mm=lambda: SimpleNamespace(
                allowed_media_domains=["mm.example.com"],
                allowed_local_media_paths=["/mm"],
            ),
        )
        expected_fields = {
            "allowed_domains": frozenset({"mm.example.com"}),
            "allowed_local_paths": ("/mm",),
        }
    out = mod.engine_media_security_policy(**engine_kwargs)
    for field, value in expected_fields.items():
        assert getattr(out, field) == value, field


@pytest.mark.parametrize(
    "engine",
    [
        None,
        SimpleNamespace(),
        MagicMock(),  # MagicMock attrs are not container allowlists
        _engine_with_server_args(allowed_media_domains=[]),
        _engine_with_server_args(allowed_media_domains="x.com"),
    ],
    ids=["absent", "no-args", "magicmock", "empty-list", "bare-string"],
)
def test_engine_media_security_policy_absent_returns_defaults(
    monkeypatch, engine
) -> None:
    _clear_sglang_allowlist_sources(monkeypatch)
    assert mod.engine_media_security_policy(engine=engine) == (
        mod.SglangMediaSecurityPolicy()
    )


def test_engine_media_security_policy_zero_mb_is_unlimited(monkeypatch) -> None:
    """media_url_max_file_size_mb=0 means unlimited in SGLang: no extra cap."""
    _clear_sglang_allowlist_sources(monkeypatch)
    out = mod.engine_media_security_policy(
        server_args=SimpleNamespace(media_url_max_file_size_mb=0)
    )
    assert out.max_file_size_bytes is None


def test_engine_media_security_policy_strictest_cap_wins(monkeypatch) -> None:
    _clear_sglang_allowlist_sources(monkeypatch)
    _module_stub(
        monkeypatch,
        "sglang.srt.multimodal.media_io",
        media_url_security_config=lambda: ([], 1, 30.0, True, False),
    )
    out = mod.engine_media_security_policy(
        server_args=SimpleNamespace(media_url_max_file_size_mb=4)
    )
    assert out.max_file_size_bytes == 1024 * 1024


@pytest.mark.parametrize(
    ("policy_domains", "media_policy", "expect_domains", "expect_local"),
    [
        # No SGLang settings -> policy returned unchanged.
        (None, mod.SglangMediaSecurityPolicy(), "unchanged", "unchanged"),
        # SGLang allowlist populates policy.allowed_domains; remote domains
        # alone do not disable local files (media_io.py gating).
        (
            None,
            mod.SglangMediaSecurityPolicy(allowed_domains=frozenset({"example.com"})),
            {"example.com"},
            "unchanged",
        ),
        # Dynamo + SGLang allowlists intersect.
        (
            {"a.com", "b.com"},
            mod.SglangMediaSecurityPolicy(
                allowed_domains=frozenset({"b.com", "c.com"})
            ),
            {"b.com"},
            "unchanged",
        ),
        # A disjoint intersection stays frozenset(): every host rejected.
        (
            {"a.com"},
            mod.SglangMediaSecurityPolicy(allowed_domains=frozenset({"z.com"})),
            frozenset(),
            "unchanged",
        ),
        # allow_local_media_files=False strips allowed_local_path.
        (
            None,
            mod.SglangMediaSecurityPolicy(allow_local_files=False),
            "unchanged",
            None,
        ),
        # allow_local_files=False strips allowed_local_path even when SGLang
        # names allowed local roots: the flag is the outer gate.
        (
            None,
            mod.SglangMediaSecurityPolicy(
                allow_local_files=False,
                allowed_local_paths=("/data/media",),
            ),
            "unchanged",
            None,
        ),
    ],
    ids=[
        "none",
        "domains-keep-local",
        "intersect",
        "disjoint",
        "local-forbidden",
        "local-forbidden-with-paths",
    ],
)
def test_with_sglang_media_policy(
    monkeypatch, policy_domains, media_policy, expect_domains, expect_local
) -> None:
    _clear_sglang_allowlist_sources(monkeypatch)
    policy = mod.UrlValidationPolicy(
        allowed_domains=frozenset(policy_domains) if policy_domains else None,
        allowed_local_path="/tmp/dyn-local",
    )
    out = mod.with_sglang_media_policy(policy, media_policy=media_policy)
    if expect_domains == "unchanged" and expect_local == "unchanged":
        assert out is policy
        return
    if expect_domains == "unchanged":
        assert out.allowed_domains == policy.allowed_domains
    else:
        assert out.allowed_domains == frozenset(expect_domains)
    if expect_local == "unchanged":
        assert out.allowed_local_path == "/tmp/dyn-local"
    else:
        assert out.allowed_local_path is None


@pytest.fixture
def resolve_e2e_env(monkeypatch):
    """resolve_* over the REAL validate_media_url/fetch_bytes path.

    Only the transport hop and DNS are faked: everything between
    ``resolve_sglang_video_inputs`` and ``HttpClient._fetch_with_revalidation``
    -- including the allowed_domains revalidation on every redirect -- runs
    for real.
    """
    monkeypatch.delenv(mod.DISABLE_ENV, raising=False)
    monkeypatch.setattr(mod, "nvdec_available", lambda: True)
    monkeypatch.setattr(mod, "probe_video_codec", lambda content: "h264")
    monkeypatch.setattr(mod, "should_use_nvdec", lambda codec: codec == "h264")

    class _FakeNvdec:
        def __init__(self, content):
            self.content = content
            self.closed = False

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(mod, "NvdecVideoDecoder", _FakeNvdec)
    monkeypatch.setattr(
        "dynamo.common.http.url_validator.socket.getaddrinfo",
        lambda host, *_args, **_kw: [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 0))
        ],
    )
    _clear_sglang_allowlist_sources(monkeypatch)
    return SimpleNamespace(FakeNvdec=_FakeNvdec)


@pytest.mark.asyncio
async def test_e2e_disallowed_host_fails_before_any_hop(resolve_e2e_env) -> None:
    """Default UrlValidationPolicy() + SGLang allowlist -> zero hops."""
    engine = _engine_with_server_args(allowed_media_domains=["cdn.example.com"])
    hops: list[str] = []

    async def _fake(url, timeout, *, max_bytes=None, policy=None, read_timeout=None):
        hops.append(url)
        return b"container:h264", None

    with patch.object(get_default_client(), "_fetch_body_or_redirect", _fake):
        with pytest.raises(UrlValidationError):
            await mod.resolve_sglang_video_inputs(
                ["https://evil.example.net/v.mp4"],
                url_policy=UrlValidationPolicy(),
                engine=engine,
            )
    assert hops == []


@pytest.mark.asyncio
async def test_e2e_redirect_to_disallowed_host_blocked(
    resolve_e2e_env, monkeypatch
) -> None:
    """SGLang allowlist resolved from stubbed media_io (no explicit arg)."""
    _module_stub(
        monkeypatch,
        "sglang.srt.multimodal.media_io",
        _allowed_media_domains=["cdn.example.com"],
    )
    hops: list[str] = []

    async def _fake(url, timeout, *, max_bytes=None, policy=None, read_timeout=None):
        hops.append(url)
        return None, "https://evil.example.net/v.mp4"

    with patch.object(get_default_client(), "_fetch_body_or_redirect", _fake):
        with pytest.raises(UrlValidationError):
            await mod.resolve_sglang_video_inputs(
                ["https://cdn.example.com/v.mp4"],
                url_policy=UrlValidationPolicy(),
            )
    assert hops == ["https://cdn.example.com/v.mp4"]


@pytest.mark.asyncio
async def test_e2e_allowed_redirect_honors_sglang_caps(resolve_e2e_env) -> None:
    """Allowed redirect honors SGLang's size cap and fetch timeout."""
    engine = _engine_with_server_args(
        allowed_media_domains=["cdn.example.com", "media.example.com"],
        media_url_max_file_size_mb=1,
        media_url_timeout=120.0,
    )
    hops: list[tuple[str, int | None]] = []
    timeouts: list[float] = []

    async def _fake(url, timeout, *, max_bytes=None, policy=None, read_timeout=None):
        hops.append((url, max_bytes))
        timeouts.append(timeout)
        if len(hops) == 1:
            return None, "https://media.example.com/v.mp4"

        async def _chunks():
            yield b"container:h264" + b"x" * (1024 * 1024)  # 1 MiB + 17 B

        # Real capping logic: the 1 MiB cap must reject this body.
        return await collect_capped(_chunks(), url, max_bytes), None

    with patch.object(get_default_client(), "_fetch_body_or_redirect", _fake):
        with pytest.raises(MediaSizeError):
            await mod.resolve_sglang_video_inputs(
                ["https://cdn.example.com/v.mp4"],
                url_policy=UrlValidationPolicy(),
                engine=engine,
            )
    assert all(t == 120.0 for t in timeouts)
    assert all(mb == 1024 * 1024 for _, mb in hops)

    # A small video passes the same redirect and cap.
    async def _ok(url, timeout, *, max_bytes=None, policy=None, read_timeout=None):
        if url.endswith("cdn.example.com/v.mp4"):
            return None, "https://media.example.com/v.mp4"
        return b"container:h264", None

    with patch.object(get_default_client(), "_fetch_body_or_redirect", _ok):
        out = await mod.resolve_sglang_video_inputs(
            ["https://cdn.example.com/v.mp4"],
            url_policy=UrlValidationPolicy(),
            engine=engine,
        )
    assert isinstance(out[0], resolve_e2e_env.FakeNvdec)


@pytest.mark.asyncio
async def test_e2e_default_timeout_and_dynamo_cap(resolve_e2e_env, monkeypatch) -> None:
    """Unset SGLang timeout -> 30s default; Dynamo cap still applies."""
    monkeypatch.setenv("DYN_MM_MAX_FILE_SIZE_MB", "2")
    engine = _engine_with_server_args(
        allowed_media_domains=["cdn.example.com"],
        media_url_max_file_size_mb=64,
    )
    seen: dict = {}

    async def _fake(url, timeout, *, max_bytes=None, policy=None, read_timeout=None):
        seen["timeout"] = timeout
        seen["max_bytes"] = max_bytes
        return b"container:h264", None

    with patch.object(get_default_client(), "_fetch_body_or_redirect", _fake):
        out = await mod.resolve_sglang_video_inputs(
            ["https://cdn.example.com/v.mp4"],
            url_policy=UrlValidationPolicy(),
            engine=engine,
        )
    assert isinstance(out[0], resolve_e2e_env.FakeNvdec)
    assert seen == {
        "timeout": mod.DEFAULT_MEDIA_FETCH_TIMEOUT_SECS,
        "max_bytes": 2 * 1024 * 1024,  # Dynamo's stricter cap wins
    }


@pytest.mark.asyncio
async def test_e2e_local_files_forbidden_keeps_data_urls(
    resolve_e2e_env, monkeypatch, tmp_path
) -> None:
    """allow_local_media_files=False rejects file:// but not data: URLs."""
    monkeypatch.setenv("DYN_MM_LOCAL_PATH", str(tmp_path))
    video = tmp_path / "v.mp4"
    video.write_bytes(b"container:h264")
    media_policy = mod.SglangMediaSecurityPolicy(allow_local_files=False)

    with pytest.raises(UrlValidationError):
        await mod.resolve_sglang_video_inputs(
            [video.as_uri()],
            url_policy=UrlValidationPolicy.from_env(),
            media_policy=media_policy,
        )
    with pytest.raises(UrlValidationError):
        await mod.resolve_sglang_video_inputs(
            [str(video)],
            url_policy=UrlValidationPolicy.from_env(),
            media_policy=media_policy,
        )
    # Inline data: URLs never touch the filesystem and still resolve.
    out = await mod.resolve_sglang_video_inputs(
        ["data:video/mp4;base64,AAAABBBB"],
        url_policy=UrlValidationPolicy.from_env(),
        media_policy=media_policy,
    )
    assert out is not None and len(out) == 1


@pytest.mark.asyncio
async def test_e2e_sglang_allowed_local_paths(
    resolve_e2e_env, monkeypatch, tmp_path
) -> None:
    """SGLang's allowed_local_media_paths narrows Dynamo's local root."""
    monkeypatch.setenv("DYN_MM_LOCAL_PATH", str(tmp_path))
    inside = tmp_path / "media"
    inside.mkdir()
    ok = inside / "ok.mp4"
    ok.write_bytes(b"container:h264")
    outside = tmp_path / "other.mp4"
    outside.write_bytes(b"container:h264")
    media_policy = mod.SglangMediaSecurityPolicy(
        allowed_domains=frozenset({"cdn.example.com"}),
        allowed_local_paths=(str(inside),),
    )

    out = await mod.resolve_sglang_video_inputs(
        [ok.as_uri()],
        url_policy=UrlValidationPolicy.from_env(),
        media_policy=media_policy,
    )
    assert isinstance(out[0], resolve_e2e_env.FakeNvdec)

    # Inside Dynamo's local root but outside SGLang's: rejected.
    with pytest.raises(UrlValidationError):
        await mod.resolve_sglang_video_inputs(
            [outside.as_uri()],
            url_policy=UrlValidationPolicy.from_env(),
            media_policy=media_policy,
        )

    # An explicitly empty allowlist fails closed for every local file.
    closed = mod.SglangMediaSecurityPolicy(allowed_local_paths=())
    with pytest.raises(UrlValidationError):
        await mod.resolve_sglang_video_inputs(
            [ok.as_uri()],
            url_policy=UrlValidationPolicy.from_env(),
            media_policy=closed,
        )

    # Remote allowed_domains alone do not disable local files (media_io.py).
    domains_only = mod.SglangMediaSecurityPolicy(
        allowed_domains=frozenset({"cdn.example.com"})
    )
    out = await mod.resolve_sglang_video_inputs(
        [ok.as_uri()],
        url_policy=UrlValidationPolicy.from_env(),
        media_policy=domains_only,
    )
    assert isinstance(out[0], resolve_e2e_env.FakeNvdec)


@pytest.mark.asyncio
async def test_e2e_local_file_size_cap(resolve_e2e_env, monkeypatch, tmp_path) -> None:
    """SGLang's size cap bounds file:// reads like fetch bounds downloads."""
    monkeypatch.setenv("DYN_MM_LOCAL_PATH", str(tmp_path))
    small = tmp_path / "small.mp4"
    small.write_bytes(b"container:h264")
    big = tmp_path / "big.mp4"
    big.write_bytes(b"container:h264" + b"x" * (1024 * 1024))  # > 1 MiB
    engine = _engine_with_server_args(media_url_max_file_size_mb=1)
    env = UrlValidationPolicy.from_env()

    out = await mod.resolve_sglang_video_inputs(
        [small.as_uri()], url_policy=env, engine=engine
    )
    assert isinstance(out[0], resolve_e2e_env.FakeNvdec)

    with pytest.raises(MediaSizeError):
        await mod.resolve_sglang_video_inputs(
            [big.as_uri()], url_policy=env, engine=engine
        )

    # data: payloads get the same cap through read_local_media_bytes.
    oversized_data = (
        "data:video/mp4;base64,"
        + base64.b64encode(b"container:h264" + b"x" * (1024 * 1024)).decode()
    )
    with pytest.raises(MediaSizeError):
        await mod.resolve_sglang_video_inputs(
            [oversized_data], url_policy=env, engine=engine
        )
