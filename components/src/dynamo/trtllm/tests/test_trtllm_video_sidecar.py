# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the TensorRT-LLM video sidecar against a fake trtllm-serve.

The fake serves trtllm-serve's video job API (POST, GET, content, DELETE, health) on a free
local port; the tests drive the sidecar's own code: the job report, the status reads, how the
clip is delivered, and what is left in trtllm-serve when a job ends or is cancelled.
"""

import asyncio
import base64
import json
import os
import struct
import sys
from pathlib import Path
from typing import Optional

import pytest
from aiohttp import web

from dynamo.trtllm.configs.diffusion_config import DiffusionConfig
from dynamo.trtllm.request_handlers.diffusion.video_sidecar_handler import (
    VideoSidecarHandler,
    _parse_inotify_events,
    _StoreWatch,
)
from dynamo.trtllm.request_handlers.diffusion.video_trtllm_path import (
    VIDEO_JOB_ANNOTATION,
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.trtllm,
    pytest.mark.gpu_0,
    pytest.mark.profiled_vram_gib(0),
    pytest.mark.pre_merge,
]

END = object()
CLIP = b"mp4 bytes"


class _FakeServe:
    """trtllm-serve's video job API, as far as the sidecar uses it."""

    def __init__(self, media_dir: Optional[Path] = None, hold: bool = False) -> None:
        self.media_dir = media_dir
        self.hold = hold
        # Seconds after which each held read answers before the job ends, in order.
        self.early: list[float] = []
        self.healthy = True
        self.reject: Optional[tuple[int, dict]] = None
        self.jobs: dict[str, dict] = {}
        self.ended: dict[str, asyncio.Event] = {}
        self.bodies: list[dict] = []
        self.reads: list[dict] = []
        self.deleted: list[str] = []
        self.port = 0
        self._runner: Optional[web.AppRunner] = None

    async def start(self) -> str:
        app = web.Application()
        app.router.add_get("/health", self._health)
        app.router.add_post("/v1/videos", self._post)
        app.router.add_get("/v1/videos/{id}", self._get)
        app.router.add_get("/v1/videos/{id}/content", self._content)
        app.router.add_delete("/v1/videos/{id}", self._delete)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        self.port = self._runner.addresses[0][1]
        return f"http://127.0.0.1:{self.port}"

    async def stop(self) -> None:
        for event in self.ended.values():
            event.set()
        if self._runner is not None:
            await self._runner.cleanup()

    def finish(self, job_id: str, status: str = "completed", error=None) -> None:
        """End the job; a completed job's clip is in the media store first."""
        job = self.jobs[job_id]
        if status == "completed" and self.media_dir is not None:
            (self.media_dir / f"{job_id}_0.mp4").write_bytes(CLIP)
        job.update(status=status, error=error)
        self.ended[job_id].set()

    async def _health(self, request):
        return web.json_response({}, status=200 if self.healthy else 503)

    async def _post(self, request):
        self.bodies.append(await request.json())
        if self.reject is not None:
            status, error = self.reject
            return web.json_response(error, status=status)
        job_id = f"video_{len(self.bodies):032x}"
        self.jobs[job_id] = {"id": job_id, "object": "video", "status": "queued"}
        self.jobs[job_id]["fps"] = 16
        self.ended[job_id] = asyncio.Event()
        return web.json_response(self.jobs[job_id], status=202)

    async def _get(self, request):
        job_id = request.match_info["id"]
        self.reads.append(dict(request.query))
        if job_id not in self.jobs:
            return web.json_response({"error": "not found"}, status=404)
        if self.hold and "wait_ms" in request.query:
            if self.early:
                try:
                    await asyncio.wait_for(self.ended[job_id].wait(), self.early.pop(0))
                except asyncio.TimeoutError:
                    pass
            else:
                await self.ended[job_id].wait()
        return web.json_response(self.jobs[job_id])

    async def _content(self, request):
        return web.Response(body=CLIP, content_type="video/mp4")

    async def _delete(self, request):
        job_id = request.match_info["id"]
        self.deleted.append(job_id)
        self.jobs.pop(job_id, None)
        if self.media_dir is not None:
            (self.media_dir / f"{job_id}_0.mp4").unlink(missing_ok=True)
        return web.json_response({"deleted": True})


class _Context:
    """The part of a Dynamo request context the sidecar uses."""

    def __init__(self) -> None:
        self._stopped = asyncio.Event()

    def id(self) -> str:
        return "request-1"

    def stop_generating(self) -> None:
        self._stopped.set()

    async def async_killed_or_stopped(self) -> bool:
        await self._stopped.wait()
        return True


@pytest.fixture
async def serve():
    fake = _FakeServe()
    yield fake
    await fake.stop()


async def _sidecar(fake: _FakeServe, **settings) -> VideoSidecarHandler:
    url = await fake.start()
    settings.setdefault("sidecar_poll_ms", 1)
    settings.setdefault("sidecar_slow_poll_ms", 2)
    config = DiffusionConfig(trtllm_url=url, sidecar_ready_timeout_s=2.0, **settings)
    return VideoSidecarHandler(config)


async def _next(stream):
    try:
        return await anext(stream)
    except StopAsyncIteration:
        return END


def _report(item) -> dict:
    assert item["event"] == VIDEO_JOB_ANNOTATION
    return json.loads(item["comment"][0])


async def _until(predicate, timeout: float = 2.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        assert asyncio.get_running_loop().time() < deadline
        await asyncio.sleep(0.005)


def _request(**fields) -> dict:
    request = {
        "model": "video-model",
        "prompt": "a cat",
        "nvext": {"annotations": [VIDEO_JOB_ANNOTATION]},
    }
    request.update(fields)
    return request


@pytest.mark.timeout(10)
async def test_a_job_is_reported_and_its_clip_returned_as_base64(serve):
    sidecar = await _sidecar(serve)
    request = _request(
        response_format="b64_json",
        output_format="mp4",
        extra_args={"media_passthrough": {"num_frames": 124}},
    )
    stream = sidecar.generate(request, _Context())

    report = _report(await _next(stream))
    (job_id,) = serve.jobs
    assert report == {"id": job_id, "status": "queued", "progress": 0}
    # trtllm-serve gets its own field names, and nothing of Dynamo's.
    assert serve.bodies == [
        {"model": "video-model", "prompt": "a cat", "num_frames": 124, "format": "mp4"}
    ]

    pending = asyncio.ensure_future(_next(stream))
    await _until(lambda: len(serve.reads) >= 2)  # the status is polled
    serve.finish(job_id)
    result = await pending
    assert result["id"] == job_id and result["status"] == "completed"
    (item,) = result["data"]
    assert base64.b64decode(item["b64_json"]) == CLIP
    assert item["output_format"] == "mp4" and item["fps"] == 16
    assert await _next(stream) is END
    # trtllm-serve keeps no record of the job.
    await _until(lambda: serve.deleted == [job_id])
    await sidecar.aclose()


@pytest.mark.timeout(10)
async def test_a_url_hands_over_the_clip_by_path_and_releases_the_job(tmp_path):
    media = tmp_path / "trtllm-media"
    media.mkdir()
    fake = _FakeServe(media_dir=media)
    try:
        sidecar = await _sidecar(fake, trtllm_media_dir=str(media))
        stream = sidecar.generate(_request(response_format="url"), _Context())
        job_id = _report(await _next(stream))["id"]
        fake.finish(job_id)
        result = await _next(stream)

        handoff = media.resolve() / "dynamo" / f"{job_id}_0.mp4"
        assert result["data"] == [
            {"output_format": "mp4", "url": f"file://{handoff}", "fps": 16}
        ]
        await _until(lambda: fake.deleted == [job_id])
        # trtllm-serve removed its own file; the handed-over link still has the clip.
        assert not (media / f"{job_id}_0.mp4").exists()
        assert handoff.read_bytes() == CLIP
        await sidecar.aclose()
    finally:
        await fake.stop()


@pytest.mark.timeout(10)
async def test_status_reads_are_held_when_trtllm_serve_holds_them():
    fake = _FakeServe(hold=True)
    try:
        sidecar = await _sidecar(fake, sidecar_status_wait_ms=5000)
        stream = sidecar.generate(_request(response_format="b64_json"), _Context())
        job_id = _report(await _next(stream))["id"]
        pending = asyncio.ensure_future(_next(stream))
        await _until(lambda: len(fake.reads) == 1)
        await asyncio.sleep(0.05)
        assert len(fake.reads) == 1  # one read, held until the job ends
        assert fake.reads[0] == {"wait_ms": "5000"}
        fake.finish(job_id)
        assert (await pending)["status"] == "completed"
        assert sidecar._holds is True
        await sidecar.aclose()
    finally:
        await fake.stop()


@pytest.mark.timeout(10)
async def test_a_holding_trtllm_serve_that_answers_early_is_still_held():
    # The first read is held past the slow poll interval, so the server holds reads; a
    # later early answer, such as one at the end of its hold, does not turn holding off.
    fake = _FakeServe(hold=True)
    fake.early = [0.3, 0.0]
    try:
        sidecar = await _sidecar(
            fake, sidecar_status_wait_ms=5000, sidecar_slow_poll_ms=100
        )
        stream = sidecar.generate(_request(response_format="b64_json"), _Context())
        job_id = _report(await _next(stream))["id"]
        pending = asyncio.ensure_future(_next(stream))
        await _until(lambda: len(fake.reads) == 3)
        fake.finish(job_id)
        assert (await pending)["status"] == "completed"
        assert fake.reads == [{"wait_ms": "5000"}] * 3
        assert sidecar._holds is True
        await sidecar.aclose()
    finally:
        await fake.stop()


@pytest.mark.timeout(10)
async def test_a_trtllm_serve_that_does_not_hold_status_reads_is_polled(serve):
    # A first read that comes back sooner than the slow poll interval was not held. The job
    # is encoding, so the polls after it run at the fast interval.
    sidecar = await _sidecar(
        serve, sidecar_status_wait_ms=5000, sidecar_slow_poll_ms=1000
    )
    stream = sidecar.generate(_request(response_format="b64_json"), _Context())
    job_id = _report(await _next(stream))["id"]
    serve.jobs[job_id]["status"] = "postprocessing"
    pending = asyncio.ensure_future(_next(stream))
    await _until(lambda: len(serve.reads) >= 3)
    serve.finish(job_id)
    assert (await pending)["status"] == "completed"

    assert sidecar._holds is False
    assert serve.reads[0] == {"wait_ms": "5000"}
    assert serve.reads[-1] == {}
    await sidecar.aclose()


@pytest.mark.timeout(10)
async def test_a_job_cancelled_while_it_runs_is_deleted_and_ends_without_a_result(
    serve,
):
    sidecar = await _sidecar(serve)
    context = _Context()
    stream = sidecar.generate(_request(response_format="b64_json"), context)
    job_id = _report(await _next(stream))["id"]

    pending = asyncio.ensure_future(_next(stream))
    await _until(lambda: len(serve.reads) >= 1)
    assert not pending.done()
    context.stop_generating()

    assert await pending is END
    assert serve.deleted == [job_id]
    await sidecar.aclose()


@pytest.mark.timeout(10)
async def test_a_request_trtllm_serve_refuses_fails_with_its_message(serve):
    serve.reject = (
        400,
        {"error": {"message": "Extra inputs are not permitted: bogus"}},
    )
    sidecar = await _sidecar(serve)
    stream = sidecar.generate(_request(), _Context())

    result = await _next(stream)
    assert result["status"] == "failed"
    assert "HTTP 400" in result["error"] and "bogus" in result["error"]
    assert result["id"] == "request-1"
    assert await _next(stream) is END
    assert serve.deleted == []
    await sidecar.aclose()


@pytest.mark.timeout(10)
async def test_a_failed_job_fails_and_is_deleted(serve):
    sidecar = await _sidecar(serve)
    stream = sidecar.generate(_request(response_format="b64_json"), _Context())
    job_id = _report(await _next(stream))["id"]
    serve.finish(job_id, status="failed", error="output.video is None")

    result = await _next(stream)
    assert result["id"] == job_id and result["status"] == "failed"
    assert "output.video is None" in result["error"]
    await _until(lambda: serve.deleted == [job_id])
    await sidecar.aclose()


@pytest.mark.timeout(10)
async def test_wait_ready_returns_once_trtllm_serve_is_healthy(serve):
    serve.healthy = False
    sidecar = await _sidecar(serve)
    ready = asyncio.ensure_future(sidecar.wait_ready())
    await asyncio.sleep(0.3)
    assert not ready.done()
    serve.healthy = True
    await asyncio.wait_for(ready, 2)
    await sidecar.aclose()


@pytest.mark.timeout(10)
async def test_wait_ready_gives_up_after_its_timeout(serve):
    serve.healthy = False
    sidecar = await _sidecar(serve)
    sidecar.ready_timeout_s = 0.3
    with pytest.raises(RuntimeError, match="did not answer /health"):
        await sidecar.wait_ready()
    await sidecar.aclose()


def test_inotify_events_are_parsed_with_their_names():
    def event(mask: int, name: bytes) -> bytes:
        padded = name + b"\0" * (16 - len(name))
        return struct.pack("iIII", 1, mask, 0, len(padded)) + padded

    data = event(_StoreWatch.IN_MOVED_TO, b"video_1_0.mp4") + event(
        _StoreWatch.IN_Q_OVERFLOW, b""
    )
    assert _parse_inotify_events(data) == [
        (_StoreWatch.IN_MOVED_TO, "video_1_0.mp4"),
        (_StoreWatch.IN_Q_OVERFLOW, ""),
    ]


@pytest.mark.timeout(10)
@pytest.mark.skipif(
    sys.platform != "linux", reason="the media store watch uses inotify"
)
async def test_the_watch_ends_the_wait_when_the_clip_gets_its_final_name(tmp_path):
    media = tmp_path / "trtllm-media"
    media.mkdir()
    fake = _FakeServe(media_dir=media, hold=True)
    try:
        sidecar = await _sidecar(
            fake,
            trtllm_media_dir=str(media),
            sidecar_watch=True,
            sidecar_status_wait_ms=5000,
        )
        stream = sidecar.generate(_request(response_format="url"), _Context())
        job_id = _report(await _next(stream))["id"]
        pending = asyncio.ensure_future(_next(stream))
        await _until(lambda: len(fake.reads) == 1)

        # trtllm-serve writes the clip elsewhere and links it to its final name.
        staged = tmp_path / "staged.mp4"
        staged.write_bytes(CLIP)
        os.link(staged, media / f"{job_id}_0.mp4")
        result = await pending
        handoff = media.resolve() / "dynamo" / f"{job_id}_0.mp4"
        assert result["data"][0]["url"] == f"file://{handoff}"
        # The job is deleted in trtllm-serve only once it has ended there.
        await asyncio.sleep(0.05)
        assert fake.deleted == []
        fake.jobs[job_id]["status"] = "completed"
        fake.ended[job_id].set()
        await _until(lambda: fake.deleted == [job_id])
        assert handoff.read_bytes() == CLIP
        sidecar.cleanup()
        await sidecar.aclose()
    finally:
        await fake.stop()
