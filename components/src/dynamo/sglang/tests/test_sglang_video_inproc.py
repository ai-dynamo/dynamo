# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for how the in-process video worker ends a job: with its clip, or, when the
request is cancelled, with SGLang's job stopped and no result.

SGLang's job store and its ``DELETE /v1/videos/{id}`` handler are faked; the worker follows
the job with its own code.
"""

import asyncio
import base64
import json
from types import SimpleNamespace

import pytest

from dynamo.sglang.video_inproc import VIDEO_JOB_ANNOTATION, InprocVideoHandler

pytestmark = [
    pytest.mark.unit,
    pytest.mark.sglang,
    pytest.mark.fault_tolerance,
    pytest.mark.gpu_0,
    pytest.mark.profiled_vram_gib(0),
    pytest.mark.pre_merge,
]

JOB_ID = "job-1"
REQUEST = {
    "model": "video-model",
    "prompt": "a cat",
    "nvext": {"annotations": [VIDEO_JOB_ANNOTATION]},
}
END = object()


class _Store:
    """SGLang's video job store, as far as the worker uses it."""

    def __init__(self) -> None:
        self.jobs: dict[str, dict] = {}

    async def get(self, key):
        return self.jobs.get(key)

    async def update_fields(self, key, updates):
        job = self.jobs.get(key)
        if job is not None:
            job.update(updates)
        return job

    async def record_scheduler_progress(self, job_id, progress):
        job = self.jobs[job_id]
        job["status"] = "in_progress"
        job["progress"] = max(job["progress"], min(progress, 99))


class _Context:
    """The part of a Dynamo request context the worker uses."""

    def __init__(self) -> None:
        self._stopped = asyncio.Event()

    def id(self) -> str:
        return "request-1"

    def is_stopped(self) -> bool:
        return self._stopped.is_set()

    def stop_generating(self) -> None:
        self._stopped.set()

    async def async_killed_or_stopped(self) -> bool:
        await self._stopped.wait()
        return True


def _handler(store: _Store, deleted: list) -> InprocVideoHandler:
    async def delete_video(video_id):
        deleted.append(video_id)
        return store.jobs.pop(video_id, None)

    handler = InprocVideoHandler.__new__(InprocVideoHandler)
    handler._video_api = SimpleNamespace(
        VIDEO_STORE=store, _VIDEO_JOB_TASKS={}, delete_video=delete_video
    )
    handler._forward_progress = True
    handler._terminal = {}
    handler._moved = {}
    handler._hook_store_updates()

    async def create(body):
        store.jobs[JOB_ID] = {"id": JOB_ID, "status": "queued", "progress": 0}
        return dict(store.jobs[JOB_ID])

    handler._create = create
    return handler


async def _next(stream):
    try:
        return await anext(stream)
    except StopAsyncIteration:
        return END


def _report(item) -> dict:
    assert item["event"] == VIDEO_JOB_ANNOTATION
    return json.loads(item["comment"][0])


@pytest.mark.timeout(5)
async def test_a_job_cancelled_while_it_runs_is_stopped_and_ends_without_a_result():
    store, deleted = _Store(), []
    handler = _handler(store, deleted)
    context = _Context()
    stream = handler.generate(dict(REQUEST), context)

    assert _report(await _next(stream)) == {
        "id": JOB_ID,
        "status": "queued",
        "progress": 0,
    }
    pending = asyncio.ensure_future(_next(stream))
    await store.record_scheduler_progress(JOB_ID, 40)
    assert _report(await pending) == {
        "id": JOB_ID,
        "status": "in_progress",
        "progress": 40,
    }

    pending = asyncio.ensure_future(_next(stream))
    for _ in range(3):
        await asyncio.sleep(0)
    assert not pending.done()  # the worker waits on the job
    context.stop_generating()

    # The stream ends, without an error and without a failed job, and SGLang's job is
    # deleted, which stops it on the GPU.
    assert await pending is END
    assert deleted == [JOB_ID]
    assert handler._terminal == {} and handler._moved == {}


@pytest.mark.timeout(5)
async def test_a_finished_job_yields_its_clip(tmp_path):
    clip = tmp_path / f"{JOB_ID}.mp4"
    clip.write_bytes(b"mp4 bytes")
    store, deleted = _Store(), []
    handler = _handler(store, deleted)
    stream = handler.generate(dict(REQUEST), _Context())

    assert _report(await _next(stream))["status"] == "queued"
    pending = asyncio.ensure_future(_next(stream))
    await store.update_fields(
        JOB_ID,
        {
            "status": "completed",
            "progress": 100,
            "file_path": str(clip),
            "inference_time_s": 1.5,
        },
    )
    result = await pending

    assert result["status"] == "completed"
    assert base64.b64decode(result["data"][0]["b64_json"]) == b"mp4 bytes"
    assert result["inference_time_s"] == 1.5
    assert await _next(stream) is END
    assert deleted == []
