# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for trtllm-serve's video request path in the TensorRT-LLM video worker.

TensorRT-LLM's request handling and VisualGen are faked. The tests check what the worker
does around them: the job report, where the clip goes, and how a cancelled or refused job
ends.
"""

import asyncio
import base64
import json
import threading
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Optional
from unittest.mock import MagicMock

import pytest
from pydantic import BaseModel, ConfigDict

from dynamo.common.storage import get_fs
from dynamo.trtllm.request_handlers.diffusion.video_trtllm_path import (
    VIDEO_JOB_ANNOTATION,
    TrtllmServeVideoPath,
    _import_first,
    client_body,
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.trtllm,
    pytest.mark.gpu_0,
    pytest.mark.profiled_vram_gib(0),
    pytest.mark.pre_merge,
]

END = object()
TENSOR_FORMATS = ("pt", "safetensors")


class _Request(BaseModel):
    """trtllm-serve's VideoGenerationRequest, as far as the tests use it."""

    model_config = ConfigDict(extra="forbid")

    prompt: str
    model: Optional[str] = None
    seconds: Optional[float] = None
    size: Optional[str] = None
    format: str = "auto"
    frame_rate: Optional[float] = None
    num_frames: Optional[int] = None
    seed: Optional[int] = None


class _Video:
    """A batch of one clip, as VisualGen returns it."""

    shape = (1, 2, 8, 8, 3)

    def dim(self) -> int:
        return 5


class _Output:
    """VisualGenOutput, as far as the worker uses it."""

    def __init__(self, video: Optional[_Video] = None, frame_rate=None) -> None:
        self.video = video
        self.audio = None
        self.audio_sample_rate = 48000
        self.frame_rate = frame_rate
        self.error = None
        self.metrics = None
        self.saves: list[tuple[list[Path], dict]] = []

    def save(self, paths, **kwargs):
        paths = [Path(path) for path in paths]
        self.saves.append((paths, kwargs))
        saved = []
        for path in paths:
            if not path.suffix:
                path = path.with_suffix("." + kwargs["format"])
            path.write_bytes(b"clip " + path.name.encode())
            saved.append(path)
        return saved


class _Handle:
    """VisualGen's handle on an engine request: awaiting it gives the output."""

    request_id = 7

    def __init__(self) -> None:
        self.future = asyncio.get_running_loop().create_future()

    def __await__(self):
        return self.future.__await__()


class _VisualGen:
    def __init__(self, handle: _Handle) -> None:
        self.handle = handle
        self.executor = SimpleNamespace(
            default_generation_params={}, extra_param_specs={}, ref_slot_specs={}
        )
        self.extra_param_specs: dict = {}
        self.submitted: list = []

    def generate_async(self, prompt, params):
        self.submitted.append((prompt, params))
        return self.handle


class _Context:
    """The part of a Dynamo request context the worker uses."""

    def __init__(self) -> None:
        self._stopped = asyncio.Event()

    def id(self) -> str:
        return "request-1"

    def stop_generating(self) -> None:
        self._stopped.set()

    async def async_killed_or_stopped(self) -> bool:
        await self._stopped.wait()
        return True


def _api(**overrides) -> SimpleNamespace:
    """trtllm-serve's request handling, faked."""
    api = SimpleNamespace(
        request_model=_Request,
        parse_params=lambda req, vg: SimpleNamespace(frame_rate=24.0, extra_params={}),
        request_reads_files=lambda req: False,
        validate_params=MagicMock(),
        resolve_tensor_only_format=lambda fmt, extra, specs: fmt,
        preflight_encoder_format=lambda fmt: None if fmt in TENSOR_FORMATS else "mp4",
        check_request_x264=MagicMock(),
        x264_save_kwargs=lambda req: {"x264_crf": 18},
        log_engine_request=MagicMock(),
        release_references=MagicMock(),
        resolve_video_format=lambda fmt: ("mp4", ".mp4"),
        is_tensor_format=lambda fmt: fmt in TENSOR_FORMATS,
    )
    for name, value in overrides.items():
        setattr(api, name, value)
    return api


def _path(media_url: str, handle: _Handle, **api_overrides):
    api = _api(**api_overrides)
    vg = _VisualGen(handle)
    return TrtllmServeVideoPath(vg, get_fs(media_url), api=api), vg, api


async def _next(stream):
    try:
        return await anext(stream)
    except StopAsyncIteration:
        return END


def _report(item) -> dict:
    assert item["event"] == VIDEO_JOB_ANNOTATION
    return json.loads(item["comment"][0])


def _request(**fields) -> dict:
    request = {"model": "video-model", "prompt": "a cat"}
    request.update(fields)
    return request


@pytest.mark.timeout(5)
async def test_a_job_is_reported_queued_and_its_clip_stays_in_the_local_media_store(
    tmp_path,
):
    handle = _Handle()
    path, vg, api = _path(f"file://{tmp_path}/media", handle)
    request = _request(
        response_format="url", nvext={"annotations": [VIDEO_JOB_ANNOTATION]}
    )
    stream = path.generate(request, _Context())

    report = _report(await _next(stream))
    job_id = report["id"]
    assert job_id.startswith("video_")
    assert report == {"id": job_id, "status": "queued", "progress": 0}
    api.log_engine_request.assert_called_once_with(job_id, handle)
    api.release_references.assert_called_once()
    api.check_request_x264.assert_called_once()
    assert vg.submitted[0][0] == "a cat"

    output = _Output(_Video())
    handle.future.set_result(output)
    result = await _next(stream)

    clip = tmp_path / "media" / "videos" / f"{job_id}_0.mp4"
    assert result["id"] == job_id
    assert result["status"] == "completed"
    assert result["data"] == [
        {"output_format": "mp4", "url": f"file://{clip}", "fps": 24}
    ]
    assert clip.read_bytes() == f"clip {clip.name}".encode()
    # The clip is encoded with the request's frame rate and x264 settings.
    assert output.saves[0][1] == {"format": "mp4", "frame_rate": 24.0, "x264_crf": 18}
    assert await _next(stream) is END


@pytest.mark.timeout(5)
async def test_b64_json_returns_the_clip_and_keeps_no_file(tmp_path):
    handle = _Handle()
    handle.future.set_result(_Output(_Video(), frame_rate=16.0))
    path, _, _ = _path(f"file://{tmp_path}/media", handle)
    stream = path.generate(_request(response_format="b64_json"), _Context())

    # No report is asked for: the result is the stream's one item.
    result = await _next(stream)
    assert result["status"] == "completed"
    (item,) = result["data"]
    assert base64.b64decode(item["b64_json"]).startswith(b"clip video_")
    assert item["fps"] == 16
    assert await _next(stream) is END

    assert not list((tmp_path / "media" / "videos").iterdir())
    scratch = path._scratch
    assert scratch is not None and not list(scratch.iterdir())
    path.cleanup()
    assert not scratch.exists()


@pytest.mark.timeout(5)
async def test_a_url_into_a_remote_media_store_uploads_the_clip(tmp_path):
    handle = _Handle()
    handle.future.set_result(_Output(_Video()))
    root = f"dynamo-test-{uuid.uuid4().hex}"
    path, _, _ = _path(f"memory://{root}", handle)
    result = await _next(path.generate(_request(response_format="url"), _Context()))

    (item,) = result["data"]
    name = item["url"].rsplit("/", 1)[1]
    assert item["url"].startswith("memory://") and name.endswith("_0.mp4")
    assert path.media_fs.cat(f"videos/{name}") == f"clip {name}".encode()
    assert not list(path._scratch.iterdir())
    path.media_fs.rm("videos", recursive=True)
    path.cleanup()


@pytest.mark.timeout(5)
async def test_a_tensor_format_is_saved_as_trtllm_serve_saves_it(tmp_path):
    handle = _Handle()
    output = _Output(_Video())
    handle.future.set_result(output)
    path, _, _ = _path(f"file://{tmp_path}/media", handle)
    request = _request(response_format="url", output_format="pt")
    result = await _next(path.generate(request, _Context()))

    (item,) = result["data"]
    assert item["output_format"] == "pt" and item["url"].endswith("_0.pt")
    assert "fps" not in item
    assert output.saves[0][1] == {"format": "pt"}


@pytest.mark.timeout(5)
async def test_a_job_cancelled_while_it_runs_ends_without_a_result(tmp_path):
    handle = _Handle()
    path, _, _ = _path(f"file://{tmp_path}/media", handle)
    context = _Context()
    request = _request(
        response_format="url", nvext={"annotations": [VIDEO_JOB_ANNOTATION]}
    )
    stream = path.generate(request, context)
    assert _report(await _next(stream))["status"] == "queued"

    pending = asyncio.ensure_future(_next(stream))
    for _ in range(3):
        await asyncio.sleep(0)
    assert not pending.done()  # the worker waits on the engine
    context.stop_generating()

    # The stream ends without an error and without a failed job. TensorRT-LLM cannot stop
    # the engine request, so its output is awaited in the background and dropped.
    assert await pending is END
    assert len(path._abandoned) == 1
    handle.future.set_result(_Output(_Video()))
    for _ in range(3):
        await asyncio.sleep(0)
    assert not path._abandoned
    assert not list((tmp_path / "media" / "videos").iterdir())


@pytest.mark.timeout(5)
async def test_a_job_cancelled_while_it_encodes_leaves_no_file(tmp_path):
    started, release = threading.Event(), threading.Event()

    class _SlowOutput(_Output):
        def save(self, paths, **kwargs):
            started.set()
            release.wait(timeout=4)
            return super().save(paths, **kwargs)

    handle = _Handle()
    handle.future.set_result(_SlowOutput(_Video()))
    path, _, _ = _path(f"file://{tmp_path}/media", handle)
    stream = path.generate(_request(response_format="url"), _Context())
    task = asyncio.ensure_future(_next(stream))
    while not started.is_set():
        await asyncio.sleep(0.01)

    task.cancel()
    await asyncio.sleep(0.05)
    assert not task.done()  # the job waits for the encode thread
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not list((tmp_path / "media" / "videos").iterdir())


@pytest.mark.timeout(5)
@pytest.mark.parametrize(
    "request_fields, api_overrides, error",
    [
        # trtllm-serve's request refuses a field it does not know.
        (
            {"extra_args": {"media_passthrough": {"bogus": 1}}},
            {},
            "bogus",
        ),
        # trtllm-serve's parameter checks run before the engine is asked.
        (
            {},
            {"validate_params": MagicMock(side_effect=ValueError("bad steps"))},
            "bad steps",
        ),
        # Dynamo's delivery choices.
        ({"response_format": "path"}, {}, "Unsupported response_format"),
    ],
)
async def test_a_refused_request_fails_before_the_engine_runs(
    tmp_path, request_fields, api_overrides, error
):
    handle = _Handle()
    path, vg, _ = _path(f"file://{tmp_path}/media", handle, **api_overrides)
    stream = path.generate(_request(**request_fields), _Context())

    result = await _next(stream)
    assert result["status"] == "failed"
    assert error in result["error"]
    assert result["data"] == []
    assert vg.submitted == []
    assert await _next(stream) is END


@pytest.mark.timeout(5)
async def test_an_output_without_video_fails_the_job(tmp_path):
    handle = _Handle()
    handle.future.set_result(_Output(video=None))
    path, _, _ = _path(f"file://{tmp_path}/media", handle)
    result = await _next(path.generate(_request(), _Context()))

    assert result["status"] == "failed"
    assert "output.video is None" in result["error"]


def test_the_client_body_uses_trtllm_serve_field_names():
    request = {
        "model": "video-model",
        "prompt": "a cat",
        "seconds": 4,
        "size": "1344x768",
        "output_format": "mp4",
        "response_format": "url",
        "nvext": {"annotations": [VIDEO_JOB_ANNOTATION], "seed": 1},
        "extra_args": {"media_passthrough": {"num_frames": 124, "seed": 42}},
    }
    assert client_body(request) == {
        "model": "video-model",
        "prompt": "a cat",
        "seconds": 4,
        "size": "1344x768",
        "num_frames": 124,
        "seed": 42,
        "format": "mp4",
    }
    # trtllm-serve's own "format" field wins over Dynamo's output_format.
    request["extra_args"]["media_passthrough"]["format"] = "auto"
    assert client_body(request)["format"] == "auto"


def test_import_first_skips_missing_modules_but_not_missing_dependencies(
    tmp_path, monkeypatch
):
    module = f"dynamo_test_broken_{uuid.uuid4().hex}"
    dependency = f"dynamo_test_missing_{uuid.uuid4().hex}"
    (tmp_path / f"{module}.py").write_text(f"import {dependency}\n")
    monkeypatch.syspath_prepend(str(tmp_path))

    assert _import_first(f"{dependency}.routes", "json") is json
    with pytest.raises(ModuleNotFoundError) as missing:
        _import_first(module, "json")
    assert missing.value.name == dependency
    with pytest.raises(ModuleNotFoundError):
        _import_first(f"{dependency}.a", f"{dependency}.b")
