# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import base64
import hashlib
import os
import re
from copy import deepcopy
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any, Callable, Optional, Type, TypeVar
from urllib.request import urlopen

import pytest
from PIL import Image, ImageOps, PngImagePlugin
from werkzeug.utils import send_file

from dynamo.common.utils.paths import WORKSPACE_DIR
from tests.serve.conftest import (
    MULTIMODAL_IMG_URL,
    MULTIMODAL_VIDEO_H264_URL,
    MULTIMODAL_VIDEO_H265_URL,
    MULTIMODAL_VIDEO_URL,
    get_multimodal_test_image_bytes,
)
from tests.utils.engine_process import EngineConfig
from tests.utils.payload_builder import chat_payload
from tests.utils.payloads import (
    AudioAccuracyPayload,
    BasePayload,
    CachedTokensChatPayload,
    ChatPayload,
    EncoderImagePayload,
    ImageAccuracyPayload,
    ImageCacheIdentityPayload,
    MediaAccuracyPayload,
    VideoAccuracyPayload,
)

# Same triangle clip the http fixtures use (see tests/serve/conftest.py), so the
# local-file and NVDEC paths describe identical content and can assert the same
# word. Keeping them different subjects is what let expectations drift from the
# footage they were written against.
LOCAL_VIDEO_TEST_PATH = Path(
    WORKSPACE_DIR, "lib/frontend/llm/tests/data/media/triangle_240p_10.mp4"
).resolve()
LOCAL_VIDEO_TEST_URI = LOCAL_VIDEO_TEST_PATH.as_uri()

AUDIO_TEST_URL = (
    "https://raw.githubusercontent.com/yuekaizhang/Triton-ASR-Client"
    "/main/datasets/mini_en/wav/1221-135766-0002.wav"
)


# ---------------------------------------------------------------------------
# Payload factories
# ---------------------------------------------------------------------------


_SIDECAR_IMAGE = "iVBORw0KGgoAAAANSUhEUgAAABwAAAAcCAIAAAD9b0jDAAAAK0lEQVR4nGP8z0AsYGQgVi0T0WaSAEYNHTV01NBRQ0cNHTV01NBRQwefoQBvcAI3xbX7+QAAAABJRU5ErkJggg=="
_SIDECAR_VIDEO_SHA256 = (
    "04171a85ee3ba5ac9118b0a5858adf0892b49474cdf15320e32599a3d1ab9919"
)
_SIDECAR_AUDIO_URL = "https://raw.githubusercontent.com/yuekaizhang/Triton-ASR-Client/8e35ed77aeece087fa53abf2a68a282dc13efc8c/datasets/mini_en/wav/1221-135766-0002.wav"
_SIDECAR_AUDIO_SHA256 = (
    "65b222837919ccbb924a4e1077413ea7cc6af3e68b663b012a9539d5c05850f0"
)


def _sidecar_image_source(_iteration: int) -> str:
    return "data:image/png;base64," + _SIDECAR_IMAGE


def _checked_media_uri(data: bytes, expected: str, mime: str) -> str:
    assert hashlib.sha256(data).hexdigest() == expected, f"{mime} fixture changed"
    return f"data:{mime};base64," + base64.b64encode(data).decode("ascii")


def _sidecar_video_source(_iteration: int) -> str:
    return _checked_media_uri(
        LOCAL_VIDEO_TEST_PATH.read_bytes(), _SIDECAR_VIDEO_SHA256, "video/mp4"
    )


def _sidecar_audio_source(_iteration: int) -> str:
    with urlopen(_SIDECAR_AUDIO_URL, timeout=30) as response:
        data = response.read(1024 * 1024 + 1)
    return _checked_media_uri(data, _SIDECAR_AUDIO_SHA256, "audio/wav")


_MediaPayload = TypeVar("_MediaPayload", bound=MediaAccuracyPayload)


def _sidecar_payload(
    payload_type: type[_MediaPayload],
    prompt: str,
    source: Callable[[int], str],
    initial_source: str,
    *,
    max_tokens: int | None = 64,
    repeat_count: int = 1,
) -> _MediaPayload:
    payload = chat_payload(
        [
            {
                "type": payload_type.media_part,
                payload_type.media_part: {"url": initial_source},
            },
            {"type": "text", "text": prompt},
        ],
        expected_response=[],
        temperature=0,
        extra_body={
            "seed": 0,
            "nvext": {"extra_fields": ["prompt_token_ids", "worker_id", "timing"]},
        },
    )
    if max_tokens is None:
        payload.body.pop("max_tokens")
    else:
        payload.body["max_tokens"] = max_tokens
    return payload_type(
        body=payload.body,
        expected_response=[],
        expected_log=[],
        media_source=source,
        repeat_count=repeat_count,
        timeout=120,
        max_attempts=3,
    )


def make_sidecar_image_payload() -> ImageAccuracyPayload:
    return _sidecar_payload(
        ImageAccuracyPayload,
        "Name the colors from left to right.",
        _sidecar_image_source,
        _sidecar_image_source(0),
        max_tokens=None,
    )


def make_sidecar_video_payload() -> VideoAccuracyPayload:
    return _sidecar_payload(
        VideoAccuracyPayload,
        "Describe the shape and its motion in this video.",
        _sidecar_video_source,
        LOCAL_VIDEO_TEST_URI,
    )


def make_sidecar_audio_payload() -> AudioAccuracyPayload:
    return _sidecar_payload(
        AudioAccuracyPayload,
        "",
        _sidecar_audio_source,
        _SIDECAR_AUDIO_URL,
        max_tokens=96,
    )


def make_sidecar_image_routing_payload() -> ImageCacheIdentityPayload:
    return _sidecar_payload(
        ImageCacheIdentityPayload,
        "Inspect the image carefully and answer only with the two colors in order. " * 8
        + "Name the colors from left to right.",
        _sidecar_image_source,
        _sidecar_image_source(0),
        repeat_count=4,
    )


_MULTIMODAL_COLOR_PROMPT = (
    "What colors are in the following image? Respond only with the colors."
)
IMAGE_COLOR_PROMPT = _MULTIMODAL_COLOR_PROMPT

# Topic-aligned filler sentence used by callers that need to pad the prompt
# past a coarse routing-block threshold without confusing the model's
# color-identification objective. ~30 tokens per copy.
_COLOR_PROMPT_FILLER = (
    " Analyze the image in detail; identify dominant tones, secondary hues, "
    "and surface textures across the foreground and background regions."
)


def make_image_payload(
    expected_response: list[str],
    *,
    max_attempts: int = 1,
    repeat_count: int = 1,
    expected_log: Optional[list[str]] = None,
    seed: Optional[int] = None,
) -> ChatPayload:
    """Standard image color-identification payload using MULTIMODAL_IMG_URL.

    ``max_attempts`` is the cap on validation attempts inside
    ``run_serve_deployment`` — set >1 only for known-flaky multimodal
    smoke checks (see tests/README.md "Flaky Tests"). The server stays
    up across attempts; only the request/response is re-issued.
    ``repeat_count`` sends the same image request repeatedly, which is useful
    for cache smoke coverage.
    ``expected_log`` contains regex patterns that must appear in the deployment
    log, allowing callers to verify that optional multimodal paths were enabled.
    ``seed`` is sent with the request when set, alongside ``temperature=0``.
    """
    return chat_payload(
        [
            {"type": "text", "text": _MULTIMODAL_COLOR_PROMPT},
            {
                "type": "image_url",
                "image_url": {"url": MULTIMODAL_IMG_URL},
            },
        ],
        repeat_count=repeat_count,
        expected_response=expected_response,
        expected_log=expected_log,
        temperature=0.0,
        max_tokens=100,
        extra_body={"seed": seed} if seed is not None else None,
        max_attempts=max_attempts,
    )


def make_image_payload_cached_tokens(
    expected_response: list[str],
    *,
    repeat_count: int = 3,
    min_cached_tokens: int = 1,
    require_rust_processor_init: bool = False,
    require_vllm_mm_processor_init: bool = False,
    min_routing_total_blocks: int = 0,
    min_avg_kv_hit_rate: float = 0.0,
    prompt_filler_repeats: int = 0,
    timeout: int = 60,
    payload_cls: type[CachedTokensChatPayload] = CachedTokensChatPayload,
) -> CachedTokensChatPayload:
    """Image payload that asserts MM-aware KV cache reuse on repeats.

    ``require_rust_processor_init`` / ``require_vllm_mm_processor_init`` assert
    the MM-routing init log fired. ``min_routing_total_blocks`` asserts the
    [ROUTING] block count is well above text-prefix fallback (~1-3 blocks).
    ``min_avg_kv_hit_rate`` asserts the post-R1 mean of router_kv_hit_rate
    >= threshold (fails closed when router-side hashes diverge from the worker).
    ``prompt_filler_repeats`` prepends N copies of a topic-aligned filler so
    the routing-token sequence spans multiple blocks on specs that use a
    coarse routing-block size (e.g. qwen3_5 family at block_size=544).
    ``payload_cls`` lets a backend substitute a subclass that adjusts the
    checks at run time (e.g. SGLang's wide-pad gate).
    """
    prompt = _MULTIMODAL_COLOR_PROMPT
    if prompt_filler_repeats > 0:
        prompt = (_COLOR_PROMPT_FILLER * prompt_filler_repeats).strip() + " " + prompt
    return payload_cls(
        body={
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": MULTIMODAL_IMG_URL},
                        },
                    ],
                }
            ],
            "max_tokens": 50,
            "temperature": 0.0,
            "stream": False,
        },
        repeat_count=repeat_count,
        expected_response=expected_response,
        min_cached_tokens=min_cached_tokens,
        require_rust_processor_init=require_rust_processor_init,
        require_vllm_mm_processor_init=require_vllm_mm_processor_init,
        min_routing_total_blocks=min_routing_total_blocks,
        min_avg_kv_hit_rate=min_avg_kv_hit_rate,
        timeout=timeout,
    )


class UuidPassthroughChatPayload(ChatPayload):
    """Send a URL+UUID cache fill followed by a UUID-only cache hit.

    When ``exercise_embedding_cache`` is true, insert a second URL+UUID fill
    with a different UUID. Tests can pair this sequence with a one-image GPU
    encoder cache so the final request must load the first embedding from
    Dynamo's CPU embedding cache.
    """

    def __init__(
        self,
        *,
        expected_response: list[str],
        image_uuid: str = "dynamo-mm-cache-image-1",
        max_tokens: int = 100,
        temperature: float = 0.0,
        timeout: int = 60,
        exercise_embedding_cache: bool = False,
    ):
        self._uuid_image_uuid = image_uuid
        self._uuid_eviction_image_uuid = (
            f"{image_uuid}-eviction" if exercise_embedding_cache else None
        )
        # vLLM 0.35+ prefixes caller-supplied UUIDs with "uuid:"; 0.33/0.34 keep them bare.
        logged_identifiers = "|".join(
            re.escape(repr(identifier))
            for identifier in (image_uuid, f"uuid:{image_uuid}")
        )
        self._uuid_final_expected_log = (
            [
                "Dynamo multimodal embedding cache hit: "
                f"identifier=(?:{logged_identifiers})"
            ]
            if exercise_embedding_cache
            else []
        )
        repeat_count = 3 if exercise_embedding_cache else 2
        self._uuid_bodies = [
            self._build_uuid_body(index, max_tokens, temperature)
            for index in range(repeat_count)
        ]
        self._uuid_iterations_requested: set[int] = set()
        super().__init__(
            body=self._uuid_bodies[0],
            expected_response=expected_response,
            expected_log=[],
            repeat_count=repeat_count,
            timeout=timeout,
        )

    def with_model(self, model):
        payload = deepcopy(self)
        for body in payload._uuid_bodies:
            body["model"] = model
        payload.body = payload._uuid_bodies[0]
        payload._uuid_iterations_requested = set()
        payload.expected_log = []
        return payload

    def _build_uuid_body(
        self,
        request_index: int,
        max_tokens: int,
        temperature: float,
    ) -> dict:
        eviction_image_uuid = self._uuid_eviction_image_uuid
        if request_index == 0:
            image_url = {"url": MULTIMODAL_IMG_URL}
            image_uuid = self._uuid_image_uuid
            text = _MULTIMODAL_COLOR_PROMPT
        elif request_index == 1 and eviction_image_uuid is not None:
            image_url = {"url": MULTIMODAL_IMG_URL}
            image_uuid = eviction_image_uuid
            text = _MULTIMODAL_COLOR_PROMPT
        else:
            image_url = None
            image_uuid = self._uuid_image_uuid
            text = (
                "What colors are prominent in the same image? "
                "Respond only with the colors."
            )

        return {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": text},
                        {
                            "type": "image_url",
                            "image_url": image_url,
                            "uuid": image_uuid,
                        },
                    ],
                }
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }

    def body_for_iteration(self, iteration: int) -> dict:
        if not 0 <= iteration < self.repeat_count:
            raise IndexError(f"UUID payload iteration {iteration} is out of range")
        self._uuid_iterations_requested.add(iteration)
        self.expected_log = (
            list(self._uuid_final_expected_log)
            if iteration == self.repeat_count - 1
            else []
        )
        return self._uuid_bodies[iteration]

    def final_validation(self) -> None:
        assert self._uuid_iterations_requested == set(
            range(self.repeat_count)
        ), "UUID passthrough payload did not send the expected request sequence"


def make_image_payload_uuid_passthrough(
    expected_response: list[str],
    *,
    exercise_embedding_cache: bool = False,
) -> ChatPayload:
    """Build the maintained vLLM cached multimodal UUID smoke payload."""
    return UuidPassthroughChatPayload(
        expected_response=expected_response,
        exercise_embedding_cache=exercise_embedding_cache,
    )


class Base64LazyChatPayload(ChatPayload):
    """ChatPayload variant that defers reading the multimodal test PNG until
    the first `.body` access.

    The LFS-tracked test image may be a pointer file when the workspace is
    fresh; eager reads at module import (i.e. pytest collection) would fail
    before pytest can apply the test's hardware preconditions. Materializing
    on first `.body` read defers that I/O to test execution.
    """

    def __init__(
        self,
        *,
        prompt: str,
        expected_response: list[str],
        max_tokens: int = 100,
        temperature: float = 0.0,
        repeat_count: int = 1,
        timeout: int = 60,
        expected_log: Optional[list[str]] = None,
        image_colors: tuple[str, ...] = ("green",),
    ) -> None:
        """Stash payload params for lazy body construction, then run parent init."""
        # Initialize lazy state and the init flag BEFORE super().__init__ —
        # the parent dataclass __init__ assigns self.body = ..., which routes
        # through our @body.setter.
        object.__setattr__(self, "_b64_initializing", True)
        object.__setattr__(self, "_b64_prompt", prompt)
        object.__setattr__(self, "_b64_max_tokens", max_tokens)
        object.__setattr__(self, "_b64_temperature", temperature)
        object.__setattr__(self, "_b64_image_colors", image_colors)
        object.__setattr__(self, "_b64_storage", None)
        object.__setattr__(self, "_b64_materialized", False)
        super().__init__(
            body=None,  # placeholder; replaced when .body is first read
            expected_response=expected_response,
            expected_log=list(expected_log or []),
            repeat_count=repeat_count,
            timeout=timeout,
        )
        object.__setattr__(self, "_b64_initializing", False)

    def _materialize_body(self) -> dict:
        """Read the LFS image, base64-encode it, and build the chat body dict."""
        encoded_images = [
            base64.b64encode(get_multimodal_test_image_bytes(color)).decode()
            for color in self._b64_image_colors
        ]
        content = [
            {"type": "text", "text": self._b64_prompt},
            *[
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{encoded}"},
                }
                for encoded in encoded_images
            ],
        ]
        ref = chat_payload(
            content,
            repeat_count=1,
            expected_response=list(self.expected_response),
            max_tokens=self._b64_max_tokens,
            temperature=self._b64_temperature,
        )
        return ref.body

    @property
    def body(self) -> dict:  # type: ignore[override]
        """Return the chat body, materializing the base64 image on first access."""
        if not self._b64_materialized:
            object.__setattr__(self, "_b64_storage", self._materialize_body())
            object.__setattr__(self, "_b64_materialized", True)
        return self._b64_storage

    @body.setter
    def body(self, value) -> None:
        """Store body; flip materialized so post-init writes survive next read."""
        object.__setattr__(self, "_b64_storage", value)
        if not getattr(self, "_b64_initializing", True):
            object.__setattr__(self, "_b64_materialized", True)


def make_image_payload_b64(
    expected_response: list[str], *, repeat_count: int = 1
) -> ChatPayload:
    """Inline-base64 PNG variant of :func:`make_image_payload`.

    The image bytes are read lazily on first `.body` access so pytest
    collection does not fail when the LFS image pointer has not been pulled.
    """
    return Base64LazyChatPayload(
        prompt=_MULTIMODAL_COLOR_PROMPT,
        expected_response=expected_response,
        max_tokens=100,
        temperature=0.0,
        repeat_count=repeat_count,
    )


def make_encoder_image_payloads(*, split: bool) -> list[EncoderImagePayload]:
    """Two distinct images requiring native encoder handoffs and expanded usage."""
    payloads = []
    for color in ("green", "red"):
        payload = chat_payload(
            [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "data:image/png;base64,"
                        + base64.b64encode(
                            get_multimodal_test_image_bytes(color)
                        ).decode()
                    },
                },
                {
                    "type": "text",
                    "text": "What color is the square? Answer with one color.",
                },
            ],
            temperature=0,
            max_tokens=16,
            expected_response=[color],
            extra_body={"seed": 0, "nvext": {"extra_fields": ["worker_id"]}},
        )
        payloads.append(
            EncoderImagePayload(
                body=payload.body,
                color=color,
                split=split,
                expected_response=payload.expected_response,
                expected_log=payload.expected_log,
                # Content-only retry: https://github.com/ai-dynamo/dynamo/issues/19445
                max_attempts=3,
            )
        )
    return payloads


def make_video_payload(
    expected_response: list[str], *, frontend_decoding: bool = False
) -> ChatPayload:
    """Standard video description payload using the local test video."""
    url = MULTIMODAL_VIDEO_URL if frontend_decoding else LOCAL_VIDEO_TEST_URI
    return chat_payload(
        [
            {"type": "text", "text": "Describe the video in detail"},
            {
                "type": "video_url",
                "video_url": {"url": url},
            },
        ],
        repeat_count=1,
        expected_response=expected_response,
        temperature=0.0,
        max_tokens=100,
    )


def make_mixed_image_video_payload(
    expected_response: list[str], *, frontend_decoding: bool = False
) -> ChatPayload:
    """Mixed image/video payload that requires usable video context."""
    video_url = MULTIMODAL_VIDEO_URL if frontend_decoding else LOCAL_VIDEO_TEST_URI
    return chat_payload(
        [
            {
                "type": "text",
                "text": (
                    "Ignore the image. What shape appears in the video? "
                    "Respond with only the shape."
                ),
            },
            {
                "type": "image_url",
                "image_url": {"url": MULTIMODAL_IMG_URL},
            },
            {
                "type": "video_url",
                "video_url": {"url": video_url},
            },
        ],
        repeat_count=1,
        expected_response=expected_response,
        temperature=0.0,
        max_tokens=16,
    )


def _make_http_video_payload(url: str, expected_response: list[str]) -> ChatPayload:
    return chat_payload(
        [
            {"type": "text", "text": "Describe the video in detail"},
            {"type": "video_url", "video_url": {"url": url}},
        ],
        repeat_count=1,
        expected_response=expected_response,
        temperature=0.0,
        max_tokens=100,
    )


def make_h264_video_payload(expected_response: list[str]) -> ChatPayload:
    """Video payload whose clip is fetched over http so the request exercises the
    NVDEC hardware-decode path (H.264). file:// video is not hardware-decoded."""
    return _make_http_video_payload(MULTIMODAL_VIDEO_H264_URL, expected_response)


def make_hevc_video_payload(expected_response: list[str]) -> ChatPayload:
    """H.265/HEVC counterpart of make_h264_video_payload (NVDEC hardware decode)."""
    return _make_http_video_payload(MULTIMODAL_VIDEO_H265_URL, expected_response)


def make_audio_payload(expected_response: list[str]) -> ChatPayload:
    """Standard audio transcription payload using the remote test WAV."""
    return chat_payload(
        [
            {"type": "text", "text": "What is recited in the audio?"},
            {
                "type": "audio_url",
                "audio_url": {"url": AUDIO_TEST_URL},
            },
        ],
        repeat_count=1,
        expected_response=expected_response,
        temperature=0.0,
        max_tokens=100,
    )


def make_custom_encoder_payload() -> ChatPayload:
    """Semantic check for the aggregated CustomEncoder path.

    The example HitchhikersVisionEncoder splices the embeddings of "the
    Ultimate Question of Life, the Universe, and Everything" at the image
    placeholder, so the assembled prompt must answer "42". The served image
    content is irrelevant (the encoder ignores the URL). ``expected_log``
    asserts the encoder loaded in-process at worker startup.
    """
    return chat_payload(
        [
            {
                "type": "text",
                "text": "Based on The Hitchhiker's Guide to the Galaxy, The Answer to",
            },
            {"type": "image_url", "image_url": {"url": MULTIMODAL_IMG_URL}},
            {"type": "text", "text": " is?"},
        ],
        repeat_count=1,
        expected_response=["42"],
        expected_log=["Loaded CustomEncoder", "LinearEmbedsAdapter"],
        max_tokens=32,
        temperature=0.0,
    )


def make_qwen35_custom_encoder_payload() -> ChatPayload:
    """Single-image semantic check for the native Qwen3.5 custom encoder."""
    return Base64LazyChatPayload(
        prompt="What color is the large square? Answer with one color.",
        expected_response=["green"],
        expected_log=["Qwen35VisionEncoder", "Qwen3VLNativeAdapter"],
        max_tokens=16,
        temperature=0.0,
    )


def make_qwen35_custom_encoder_multi_image_payload() -> ChatPayload:
    """Order-sensitive two-image check for multiple placeholder expansion."""
    return Base64LazyChatPayload(
        prompt=(
            "Name the square color in the first image and then the second image. "
            "Answer exactly as: COLOR then COLOR."
        ),
        expected_response=["green then red"],
        expected_log=["Qwen35VisionEncoder", "Qwen3VLNativeAdapter"],
        max_tokens=16,
        temperature=0.0,
        image_colors=("green", "red"),
    )


# ---------------------------------------------------------------------------
# Config dataclasses
# ---------------------------------------------------------------------------


@dataclass
class MmCase:
    """One test case emitted by a topology.

    Each :class:`MmCase` produces exactly one ``EngineConfig`` keyed
    ``mm_{topology}_{short_name}[_{suffix}]``. The case carries its own
    inference payload (HTTP-URL, base64-inline, video, audio), optional
    follow-up payloads such as metrics checks, and any per-case overrides
    on top of the parent :class:`TopologyConfig`.

    ``payload`` is the only required field; follow-up payloads run in order
    after it. Everything else either inherits from the parent
    ``TopologyConfig`` (marks, timeout) or extends it (extra script args,
    env overlay).
    """

    payload: BasePayload  # required — fully formed test payload
    followup_payloads: list[BasePayload] = field(default_factory=list)
    suffix: str = ""  # appended to config key; "" yields the bare topology key
    extra_script_args: list[str] = field(default_factory=list)
    marks: list[Any] = field(default_factory=list)  # if empty, inherit topology marks
    timeout_s: Optional[int] = None  # if None, inherit topology timeout
    env: dict[str, str] = field(
        default_factory=dict
    )  # extra env on top of topology env


@dataclass
class TopologyConfig:
    """Per-topology overrides for marks, timeout, and VRAM profiling.

    A topology must declare its tests explicitly via ``tests``. There is no
    implicit HTTP-URL test — each test case (HTTP, b64, video, audio) is a
    first-class :class:`MmCase` entry.
    """

    timeout_s: int = 300  # default for cases that don't override
    marks: list[Any] = field(default_factory=list)  # default for cases
    profiled_vram_gib: Optional[float] = None
    requested_vllm_kv_cache_bytes: Optional[int] = None
    requested_sglang_kv_tokens: Optional[int] = None
    delayed_start: int = 0
    directory: Optional[str] = None  # override profile-level directory
    gpu_marker: Optional[str] = None  # override profile-level gpu_marker
    single_gpu: bool = False  # append --single-gpu to script_args
    two_gpu: bool = False  # append --two-gpu to script_args (epd only)
    health_check_workers: bool = False
    health_check_worker_count: int = 2
    env: dict[str, str] = field(default_factory=dict)  # extra env vars for subprocess
    tests: list[MmCase] = field(default_factory=list)


@dataclass
class MultimodalModelProfile:
    """Describes a multimodal model's test-relevant properties.

    Each profile generates one config per :class:`MmCase` per topology
    via :func:`make_multimodal_configs`.
    """

    name: str  # HuggingFace model ID
    short_name: str  # kebab-case slug for config key
    topologies: dict[str, TopologyConfig]
    gpu_marker: str = "gpu_1"
    extra_vllm_args: list[str] = field(default_factory=list)
    marks: list[Any] = field(default_factory=list)  # shared across all topologies
    gated: bool = False  # if True, skip unless DYN_HF_GATED_MODELS_ENABLED=1


# ---------------------------------------------------------------------------
# Config generator
# ---------------------------------------------------------------------------


def make_multimodal_configs(
    profile: MultimodalModelProfile,
    config_cls: Type[EngineConfig],
    directory: str,
    topology_scripts: dict[str, str],
) -> dict[str, EngineConfig]:
    """Generate one ``EngineConfig`` per :class:`MmCase` per topology.

    Each case in ``topology.tests`` produces a config keyed
    ``mm_{topology}_{short_name}[_{case.suffix}]``. There is no implicit
    HTTP-URL config — a topology with empty ``tests`` emits nothing.

    Parameters
    ----------
    config_cls:
        The concrete config class to instantiate (e.g. ``VLLMConfig``).
    directory:
        Default directory; overridden by ``TopologyConfig.directory`` if set.
    topology_scripts:
        Mapping from topology key to shell script filename.
    """
    configs: dict[str, EngineConfig] = {}
    for topology, topo_cfg in profile.topologies.items():
        script_name = topology_scripts[topology]
        base_script_args = ["--model", profile.name] + profile.extra_vllm_args
        if topo_cfg.single_gpu:
            base_script_args.append("--single-gpu")
        if topo_cfg.two_gpu:
            base_script_args.append("--two-gpu")

        gpu = topo_cfg.gpu_marker or profile.gpu_marker
        topo_env = {
            "DYN_MM_ALLOW_INTERNAL": "1",
            "DYN_MM_LOCAL_PATH": str(WORKSPACE_DIR),
            **topo_cfg.env,
        }

        for case in topo_cfg.tests:
            key_suffix = f"_{case.suffix}" if case.suffix else ""
            key = f"mm_{topology}_{profile.short_name}{key_suffix}"

            timeout = case.timeout_s or topo_cfg.timeout_s
            marks: list[Any] = [
                getattr(pytest.mark, gpu),
                pytest.mark.timeout(timeout),
                pytest.mark.multimodal,
            ]
            marks.extend(case.marks if case.marks else topo_cfg.marks)
            if topo_cfg.profiled_vram_gib is not None:
                marks.append(pytest.mark.profiled_vram_gib(topo_cfg.profiled_vram_gib))
            if topo_cfg.requested_vllm_kv_cache_bytes is not None:
                marks.append(
                    pytest.mark.requested_vllm_kv_cache_bytes(
                        topo_cfg.requested_vllm_kv_cache_bytes
                    )
                )
            if topo_cfg.requested_sglang_kv_tokens is not None:
                marks.append(
                    pytest.mark.requested_sglang_kv_tokens(
                        topo_cfg.requested_sglang_kv_tokens
                    )
                )
            if profile.gated:
                marks.append(
                    pytest.mark.skipif(
                        not os.environ.get("DYN_HF_GATED_MODELS_ENABLED"),
                        reason=(
                            f"{profile.name} is gated; set "
                            "DYN_HF_GATED_MODELS_ENABLED=1 with an HF_TOKEN "
                            "that has accepted the license"
                        ),
                    )
                )
            marks.extend(profile.marks)

            configs[key] = config_cls(
                name=key,
                directory=topo_cfg.directory or directory,
                script_name=script_name,
                model=profile.name,
                script_args=list(base_script_args) + list(case.extra_script_args),
                marks=marks,
                delayed_start=topo_cfg.delayed_start,
                health_check_workers=topo_cfg.health_check_workers,
                health_check_worker_count=topo_cfg.health_check_worker_count,
                request_payloads=[case.payload, *case.followup_payloads],
                env={**topo_env, **case.env},
            )

    return configs


def sidecar_image_routing_uris() -> tuple[str, str, str]:
    """Return the base image URI, its mirror, and a same-pixel URI alias."""
    base_uri = _sidecar_image_source(0)
    encoded = base64.b64decode(base_uri.split(",", 1)[1])
    image = Image.open(BytesIO(encoded)).convert("RGB")
    alias, changed = BytesIO(), BytesIO()
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("cache-alias", "same pixels, different URI")
    image.save(alias, format="PNG", pnginfo=metadata)
    ImageOps.mirror(image).save(changed, format="PNG")
    changed_uri, alias_uri = (
        "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
        for buffer in (changed, alias)
    )
    return base_uri, changed_uri, alias_uri


def make_sidecar_image_identity_payload(server) -> ImageCacheIdentityPayload:
    """Keep the URL identity stable while replacing the pixels on the last request."""
    payload = make_sidecar_image_routing_payload()
    base_uri, changed_uri, alias_uri = sidecar_image_routing_uris()
    encoded, changed, alias = (
        base64.b64decode(uri.split(",", 1)[1])
        for uri in (base_uri, changed_uri, alias_uri)
    )
    state = {"pixels": encoded}
    server.expect_request("/identity.png").respond_with_handler(
        lambda req: send_file(
            BytesIO(state["pixels"]),
            req.environ,
            mimetype="image/png",
            conditional=True,
            etag=False,
        )
    )
    server.expect_request("/alias.png").respond_with_handler(
        lambda req: send_file(
            BytesIO(alias),
            req.environ,
            mimetype="image/png",
            conditional=True,
            etag=False,
        )
    )

    def source(iteration):
        if iteration == 3:
            state["pixels"] = changed
        return server.url_for("/alias.png" if iteration == 2 else "/identity.png")

    payload.media_source = source
    return payload
