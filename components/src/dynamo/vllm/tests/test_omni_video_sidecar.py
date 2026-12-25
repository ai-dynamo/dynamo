# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The vLLM-Omni video sidecar against a stand-in ``vllm serve --omni``."""

import asyncio
import base64
from pathlib import Path
from urllib.parse import unquote, urlparse

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from dynamo.common.protocols import MEDIA_PASSTHROUGH_KEY
from dynamo.llm.exceptions import InvalidArgument
from dynamo.vllm.omni_video.request import MediaSink, engine_fields, form_values
from dynamo.vllm.omni_video.sidecar import VideoSidecar

pytestmark = [
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.gpu_0,
    pytest.mark.multimodal,
    pytest.mark.pre_merge,
    pytest.mark.profiled_vram_gib(0),
    pytest.mark.timeout(60),
]

CLIP = b"\x00\x00\x00\x18ftypmp42 not really a video"
ENGINE_HEADERS = {
    "X-Request-Id": "video_sync-abc",
    "X-Inference-Time-S": "12.345",
    "X-Peak-Memory-MB": "2048.500",
    "X-Stage-Durations": '{"diffuse":12.0}',
}


class Context:
    """The request context the Dynamo runtime hands a worker."""

    def __init__(self, request_id: str):
        self._id = request_id
        self.killed = asyncio.Event()

    def id(self) -> str:
        return self._id

    async def async_killed_or_stopped(self) -> bool:
        await self.killed.wait()
        return True


class Engine:
    """A ``vllm serve --omni`` that answers ``/v1/videos/sync`` as ``mode`` says."""

    def __init__(self, mode: str):
        self.mode = mode
        self.forms: list[dict[str, str]] = []
        self.received = asyncio.Event()
        self.release = asyncio.Event()

    async def sync(self, request: web.Request) -> web.StreamResponse:
        self.forms.append(dict(await request.post()))
        self.received.set()
        if self.mode == "bad":
            return web.json_response(
                {"error": "t2va requires an explicit aspect_ratio"}, status=400
            )
        if self.mode == "hold":
            await self.release.wait()
        return web.Response(body=CLIP, content_type="video/mp4", headers=ENGINE_HEADERS)


@pytest.fixture
async def engine_server(request):
    engine = Engine(request.param)
    app = web.Application()
    app.router.add_post("/v1/videos/sync", engine.sync)
    server = TestServer(app)
    await server.start_server()
    yield engine, str(server.make_url("")).rstrip("/")
    engine.release.set()
    await server.close()


def video_request(**overrides):
    request = {
        "model": "MiniMaxAI/MiniMax-H3",
        "prompt": "a cat",
        "nvext": {"seed": 7, "num_inference_steps": 30},
        "extra_args": {
            MEDIA_PASSTHROUGH_KEY: {
                "width": 1280,
                "num_frames": 121,
                "seed": 11,
                "extra_params": {"task": "t2va"},
            }
        },
    }
    request.update(overrides)
    return request


def test_engine_fields_rebuild_the_clients_form():
    fields = engine_fields(video_request(seconds=5, response_format="url"))
    assert fields == {
        "prompt": "a cat",
        "model": "MiniMaxAI/MiniMax-H3",
        "seconds": "5",
        # The client's own seed wins over nvext's.
        "seed": 11,
        "num_inference_steps": 30,
        "width": 1280,
        "num_frames": 121,
        "extra_params": {"task": "t2va"},
    }
    form = dict(form_values(fields))
    assert form["extra_params"] == '{"task":"t2va"}'
    assert form["num_frames"] == "121"


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"input_reference": "https://example.com/a.png"}, "input_reference"),
        ({"output_format": "webm"}, "only 'mp4'"),
        ({"prompt": None}, "prompt is required"),
    ],
)
def test_engine_fields_refuse_what_vllm_omni_does_not_take(overrides, message):
    with pytest.raises(ValueError, match=message):
        engine_fields(video_request(**overrides))


@pytest.mark.parametrize("engine_server", ["ok"], indirect=True)
@pytest.mark.parametrize("response_format", ["url", None])
async def test_the_clip_reaches_the_frontend(engine_server, tmp_path, response_format):
    engine, url = engine_server
    sidecar = VideoSidecar(
        url, "MiniMaxAI/MiniMax-H3", 5, sink=MediaSink(str(tmp_path))
    )
    try:
        request = video_request(response_format=response_format)
        items = [item async for item in sidecar.generate(request, Context("job-1"))]
    finally:
        await sidecar.close()

    (done,) = items
    assert done["status"] == "completed"
    assert done["id"] == "job-1"
    assert engine.forms[0]["extra_params"] == '{"task":"t2va"}'
    assert done["inference_time_s"] == pytest.approx(12.345)
    assert done["peak_memory_mb"] == pytest.approx(2048.5)
    (video,) = done["data"]
    if response_format == "url":
        path = Path(unquote(urlparse(video["url"]).path))
        assert path.parent == tmp_path / "dynamo-videos"
        assert path.read_bytes() == CLIP
        assert not list(path.parent.glob(".*.part"))
    else:
        assert base64.b64decode(video["b64_json"]) == CLIP


@pytest.mark.parametrize("engine_server", ["bad"], indirect=True)
async def test_an_engine_rejection_is_an_invalid_argument(engine_server, tmp_path):
    _, url = engine_server
    sidecar = VideoSidecar(
        url, "MiniMaxAI/MiniMax-H3", 5, sink=MediaSink(str(tmp_path))
    )
    stream = sidecar.generate(video_request(), Context("job-2"))
    try:
        with pytest.raises(InvalidArgument, match="explicit aspect_ratio"):
            await stream.__anext__()
    finally:
        await stream.aclose()
        await sidecar.close()


@pytest.mark.parametrize("engine_server", ["hold"], indirect=True)
async def test_a_killed_request_stops_waiting_for_the_engine(engine_server, tmp_path):
    engine, url = engine_server
    sidecar = VideoSidecar(
        url, "MiniMaxAI/MiniMax-H3", 5, sink=MediaSink(str(tmp_path))
    )
    context = Context("job-3")
    stream = sidecar.generate(video_request(), context)
    try:
        pending = asyncio.ensure_future(stream.__anext__())
        await asyncio.wait_for(engine.received.wait(), timeout=10)
        context.killed.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(pending, timeout=10)
    finally:
        await stream.aclose()
        await sidecar.close()
