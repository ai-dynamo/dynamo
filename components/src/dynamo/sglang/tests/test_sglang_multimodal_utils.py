# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from dynamo.common.constants import DisaggregationMode
from dynamo.common.http.url_validator import UrlValidationError
from dynamo.llm.exceptions import InvalidArgument
from dynamo.sglang.protocol import PreprocessedRequest, SglangMultimodalRequest
from dynamo.sglang.request_handlers.llm.mm_disagg_utils import (
    build_disagg_mm_kwargs,
    extract_media_urls,
    extract_mm_hashes,
    raise_if_unextracted_multimodal,
)
from dynamo.sglang.request_handlers.multimodal.worker_handler import (
    MultimodalWorkerHandler,
    StreamProcessor,
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.sglang,
    pytest.mark.multimodal,
    pytest.mark.gpu_0,
    pytest.mark.profiled_vram_gib(0),
    pytest.mark.pre_merge,
]


def test_extract_media_urls_supports_string_and_wire_items():
    mm_data = {
        "video_url": [
            "file:///tmp/test.mp4",
            {"Url": "https://example.com/test.mp4"},
        ]
    }

    assert extract_media_urls(mm_data, "video_url") == [
        "file:///tmp/test.mp4",
        "https://example.com/test.mp4",
    ]


def test_build_disagg_mm_kwargs_includes_audio_urls():
    request = {
        "multi_modal_data": {
            "image_url": [{"Url": "https://example.com/image.png"}],
            "audio_url": [{"Url": "https://example.com/audio.wav"}],
            "video_url": [{"Url": "https://example.com/video.mp4"}],
        }
    }

    assert build_disagg_mm_kwargs(request) == {
        "image_data": ["https://example.com/image.png"],
        "audio_data": ["https://example.com/audio.wav"],
        "video_data": ["https://example.com/video.mp4"],
    }


def test_extract_media_urls_returns_none_for_missing_modality():
    assert extract_media_urls({}, "image_url") is None
    assert extract_media_urls(None, "image_url") is None
    assert extract_media_urls({"image_url": []}, "image_url") is None


def test_extract_media_urls_rejects_malformed_payloads():
    with pytest.raises(ValueError, match="must be a list"):
        extract_media_urls({"image_url": "https://example.com/a.png"}, "image_url")

    with pytest.raises(ValueError, match="Frontend-decoded"):
        extract_media_urls({"image_url": [{"Decoded": "..."}]}, "image_url")

    with pytest.raises(ValueError, match="Unsupported"):
        extract_media_urls({"image_url": [{"ignored": "value"}]}, "image_url")

    with pytest.raises(ValueError, match="Unsupported"):
        extract_media_urls(
            {"image_url": [{"Url": "https://example.com/a.png", "Decoded": {}}]},
            "image_url",
        )

    with pytest.raises(ValueError, match="must be a list"):
        extract_media_urls({"image_url": ""}, "image_url")


def test_extract_media_urls_rejects_remote_urls_when_disabled(monkeypatch):
    monkeypatch.setenv("DYN_MM_ALLOW_REMOTE_URLS", "0")

    with pytest.raises(UrlValidationError, match="DYN_MM_ALLOW_REMOTE_URLS"):
        extract_media_urls(
            {"audio_url": [{"Url": "https://example.com/a.wav"}]}, "audio_url"
        )

    inline = ["data:audio/wav;base64,AAAA", "file:///tmp/a.wav"]
    assert extract_media_urls({"audio_url": inline}, "audio_url") == inline


def test_extract_mm_hashes_preserves_legacy_image_protocol():
    request = {"extra_args": {"mm_hashes": ["image-a", "image-b"]}}

    assert extract_mm_hashes(request) == ["image-a", "image-b"]


def test_extract_mm_hashes_flattens_in_sglang_item_order():
    request = {
        "multi_modal_data": {
            "image_url": ["image-a", "image-b"],
            "video_url": ["video-a"],
        },
        "extra_args": {
            "mm_hashes_by_modality": {
                "video": ["video-a"],
                "image": ["image-a", "image-b"],
            },
        },
    }

    assert extract_mm_hashes(request) == ["image-a", "image-b", "video-a"]


def test_extract_mm_hashes_rejects_per_modality_count_mismatch():
    request = {
        "multi_modal_data": {
            "image_url": ["image-a", "image-b"],
            "video_url": ["video-a"],
        },
        "extra_args": {
            "mm_hashes_by_modality": {
                # The total count still matches, but the modality association does not.
                "image": ["image-a"],
                "video": ["video-a", "video-b"],
            }
        },
    }

    assert extract_mm_hashes(request) is None


@pytest.mark.parametrize(
    "grouped",
    [
        ["not-an-object"],
        {"video": "not-a-list"},
        {"video": ["ok", 1]},
        {"future_modality": ["hash"]},
    ],
)
def test_extract_mm_hashes_rejects_malformed_grouped_protocol(grouped):
    assert extract_mm_hashes({"extra_args": {"mm_hashes_by_modality": grouped}}) is None


class TestMultimodalGuard:
    """Tests for multimodal guard when frontend extraction is missing."""

    @staticmethod
    def _image_message():
        return {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": "https://example.com/a.jpg"},
                },
                {"type": "text", "text": "describe image"},
            ],
        }

    @pytest.mark.parametrize(
        "request_factory",
        [
            lambda msg: {"token_ids": [1, 2, 3], "messages": [msg]},
            lambda msg: {"token_ids": [1, 2, 3], "extra_args": {"messages": [msg]}},
        ],
        ids=["top_level_messages", "extra_args_messages"],
    )
    def test_raises_for_image_url(self, request_factory):
        # InvalidArgument, not RuntimeError: the type is what makes the
        # frontend answer 4xx instead of 500.
        with pytest.raises(InvalidArgument, match="multi_modal_data"):
            raise_if_unextracted_multimodal(request_factory(self._image_message()))

    def test_raises_for_audio_url(self):
        request = {
            "token_ids": [1, 2, 3],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "audio_url",
                            "audio_url": {"url": "https://example.com/audio.wav"},
                        }
                    ],
                }
            ],
        }

        with pytest.raises(InvalidArgument, match="audio_url"):
            raise_if_unextracted_multimodal(request)

    def test_text_only_request_bypasses_guard(self):
        raise_if_unextracted_multimodal({"token_ids": [10, 20, 30]})

    def test_stripped_extra_args_still_uses_multi_modal_data(self):
        data_url = "data:image/png;base64,AAAA"
        request = {
            "token_ids": [1, 2, 3],
            "multi_modal_data": {"image_url": [{"Url": data_url}]},
            "extra_args": {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "describe"},
                            {"type": "image_url", "image_url": {"url": ""}},
                        ],
                    }
                ]
            },
        }
        raise_if_unextracted_multimodal(request)
        assert build_disagg_mm_kwargs(request)["image_data"] == [data_url]


async def _stream(items):
    for item in items:
        yield item


@pytest.mark.asyncio
async def test_multimodal_stream_keeps_reading_after_one_choice_finishes():
    chunks = [
        chunk
        async for chunk in StreamProcessor.process_sglang_stream(
            _stream(
                [
                    {
                        "index": 0,
                        "output_ids": [101],
                        "text": "a",
                        "meta_info": {"finish_reason": None},
                    },
                    {
                        "index": 1,
                        "output_ids": [201],
                        "text": "b",
                        "meta_info": {"finish_reason": None},
                    },
                    {
                        "index": 0,
                        "output_ids": [],
                        "text": "a",
                        "meta_info": {"finish_reason": {"type": "stop"}},
                    },
                    {
                        "index": 1,
                        "output_ids": [],
                        "text": "b",
                        "meta_info": {"finish_reason": {"type": "stop"}},
                    },
                ]
            )
        )
    ]

    outputs = [json.loads(chunk) for chunk in chunks]

    assert [output["index"] for output in outputs] == [0, 1, 0, 1]
    assert [output["finished"] for output in outputs] == [False, False, True, True]
    assert [output.get("finish_reason") for output in outputs] == [
        None,
        None,
        "stop",
        "stop",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("disaggregated", [False, True])
async def test_multimodal_worker_emits_the_generating_handle_once(
    monkeypatch, disaggregated
):
    monkeypatch.setenv("DYN_MONITOR_SCORES_OWNER", "zone-a")
    handler = MultimodalWorkerHandler.__new__(MultimodalWorkerHandler)
    handler.serving_mode = (
        DisaggregationMode.DECODE if disaggregated else DisaggregationMode.AGGREGATED
    )
    handler.enable_trace = handler.use_sglang_tokenizer = False
    handler.config = SimpleNamespace(
        server_args=SimpleNamespace(activation_monitor_sidecar_probes=["test"])
    )
    handler.embeddings_processor = None

    async def bootstrap():
        yield {"bootstrap_host": "test", "bootstrap_port": 1, "bootstrap_room": 2}

    handler.prefill_client = SimpleNamespace(
        generate=AsyncMock(return_value=bootstrap())
    )

    async def chunks():
        for ids, reason in [([], None), ([7], None), ([8], {"type": "length"})]:
            yield {"output_ids": ids, "meta_info": {"finish_reason": reason}}

    handler.engine = SimpleNamespace(async_generate=AsyncMock(return_value=chunks()))
    # Exercise the same validation and JSON hop used by the separate encode worker.
    encoded = PreprocessedRequest.model_validate(
        {
            "token_ids": [1],
            "stop_conditions": {},
            "sampling_options": {},
            "extra_args": {"nvext": {"extra_fields": ["monitor_scores_handle"]}},
        }
    )
    wire = SglangMultimodalRequest(request=encoded).model_dump_json()
    frames = [
        json.loads(item)
        async for item in handler.generate(
            wire, SimpleNamespace(trace_id="public-trace")
        )
    ]
    assert [frame["token_ids"] for frame in frames] == [[7], [8]]
    rid = handler.engine.async_generate.await_args.kwargs["rid"]
    assert [frame.get("engine_data") for frame in frames] == [
        {"monitor_scores_handle": {"owner": "zone-a", "rid": rid}},
        None,
    ]
    assert rid and rid != "public-trace"
    if disaggregated:
        forwarded = json.loads(handler.prefill_client.generate.await_args.args[0])
        assert forwarded["score_rid"] == rid


async def _rejecting_stream(chunks, error):
    for chunk in chunks:
        yield chunk
    raise error


@pytest.mark.asyncio
async def test_multimodal_stream_raises_sglang_validation_errors_as_invalid_argument():
    message = "logit_bias must has keys in [0, 151935], got 999999."
    stream = StreamProcessor.process_sglang_stream(
        _rejecting_stream([], ValueError(message))
    )

    with pytest.raises(InvalidArgument, match=re.escape(message)):
        await anext(stream)


@pytest.mark.asyncio
async def test_multimodal_stream_keeps_errors_after_output_in_band():
    chunks = [
        chunk
        async for chunk in StreamProcessor.process_sglang_stream(
            _rejecting_stream(
                [{"output_ids": [101], "meta_info": {"finish_reason": None}}],
                ValueError("late failure"),
            )
        )
    ]

    outputs = [json.loads(chunk) for chunk in chunks]

    assert outputs[0]["token_ids"] == [101]
    assert outputs[1] == {
        "token_ids": [],
        "finish_reason": "error",
        "error": "late failure",
        "finished": True,
    }
