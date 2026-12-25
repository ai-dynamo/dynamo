# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""trtllm-serve's video request path, run inside the Dynamo worker.

The TensorRT-LLM video worker takes this path when it starts with ``--visual-gen-args``:
VisualGen is then configured from the settings file that ``trtllm-serve --visual_gen_args``
reads, and each request is handled the way trtllm-serve's ``POST /v1/videos`` handles it, with
TensorRT-LLM's own code at every step that decides what is generated and how it is encoded:

- the request body is trtllm-serve's: the client's top-level fields, checked by trtllm-serve's
  ``VideoGenerationRequest``, which refuses a field it does not know;
- ``parse_visual_gen_params`` and ``validate_visual_gen_params`` build and check the engine
  parameters, and the output format and x264 settings are checked, before any GPU work;
- the job gets an id of trtllm-serve's shape (``video_<hex>``), and trtllm-serve's
  ``visual_gen_request`` work-log line names the engine request that runs it;
- ``VisualGenOutput.save`` encodes the clip with the request's format, frame rate and x264
  settings.

Delivery is Dynamo's. With ``response_format: url`` the clip goes to the worker's media store
(``--media-output-fs-url``) and the response carries its URL: a local store is written in
place and gives a ``file://`` URL, which a frontend that keeps video jobs takes over without a
copy when the store is under its ``DYN_VIDEO_JOBS_FILE_ROOT``. With ``b64_json`` the clip is
encoded to a temporary file and returned as base64.

A frontend that keeps video jobs asks for ``video_job`` reports (``nvext.annotations``): the
job is then reported ``queued``, under its id, as soon as the engine has accepted it. The
result is the stream's one data item. A cancelled request ends without a result. TensorRT-LLM
cannot stop an engine request that it has accepted, so that request runs on and its output is
dropped when it arrives.
"""

from __future__ import annotations

import asyncio
import base64
import importlib
import json
import logging
import shutil
import tempfile
import time
import uuid
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Any, AsyncGenerator, Optional

from dynamo.common.protocols.video_protocol import NvVideosResponse, VideoData
from dynamo.common.storage import get_media_url, upload_to_fs

if TYPE_CHECKING:
    from fsspec.implementations.dirfs import DirFileSystem

    from dynamo._core import Context

logger = logging.getLogger(__name__)

# The annotation a frontend that keeps video jobs asks for, and the event name of the reports
# (dynamo_frontend_protocols::worker::video_job).
VIDEO_JOB_ANNOTATION = "video_job"
# Typed fields of Dynamo's video request that trtllm-serve's request has under the same name.
_TYPED_FIELDS = ("seconds", "size", "input_reference", "user")
# Where the media store keeps videos, as the worker's other video path keeps them.
_MEDIA_DIR = "videos"


def asks_for_reports(request: dict[str, Any]) -> bool:
    """Whether the request asks for ``video_job`` reports in ``nvext.annotations``."""
    annotations = (request.get("nvext") or {}).get("annotations") or []
    return VIDEO_JOB_ANNOTATION in annotations


def job_report(job_id: str, status: str, progress: int) -> dict[str, Any]:
    """A ``video_job`` report on an unfinished job: an annotation, with no data."""
    report = {"id": job_id, "status": status, "progress": progress}
    return {
        "_dynamo_annotated": True,
        "event": VIDEO_JOB_ANNOTATION,
        "comment": [json.dumps(report)],
    }


def client_body(request: dict[str, Any]) -> dict[str, Any]:
    """The body of ``POST /v1/videos`` as the client would have sent it to trtllm-serve.

    The frontend keeps the fields that it does not model under
    ``extra_args["media_passthrough"]``; they go back to the top level. Dynamo's
    ``output_format`` is trtllm-serve's ``format``. ``response_format`` (delivery) and
    ``nvext`` are Dynamo's own and are not sent: send trtllm-serve's field names, such as
    ``num_frames`` or ``seed``, at the top level.
    """
    body: dict[str, Any] = {"prompt": request["prompt"]}
    if request.get("model"):
        body["model"] = request["model"]
    for key in _TYPED_FIELDS:
        if request.get(key) is not None:
            body[key] = request[key]
    body.update((request.get("extra_args") or {}).get("media_passthrough") or {})
    if request.get("output_format") is not None:
        body.setdefault("format", request["output_format"])
    return body


def _import_first(*names: str) -> ModuleType:
    """The first of ``names`` that this TensorRT-LLM has; a missing dependency still raises."""
    for name in names:
        try:
            return importlib.import_module(name)
        except ModuleNotFoundError as exc:
            missing = exc.name or ""
            if missing and (name == missing or name.startswith(missing + ".")):
                continue
            raise
    raise ModuleNotFoundError(f"TensorRT-LLM has none of {', '.join(names)}")


def load_trtllm_serve_api() -> SimpleNamespace:
    """trtllm-serve's own request handling, from the installed TensorRT-LLM.

    Newer TensorRT-LLM keeps its video routes in ``tensorrt_llm.serve.api.visual_gen``, older
    releases in ``tensorrt_llm.serve.openai_video_routes``. A step that an older release does
    not have (the x264 settings, the ``visual_gen_request`` work-log line) is left out, as
    that release's trtllm-serve leaves it out.
    """
    routes = _import_first(
        "tensorrt_llm.serve.api.visual_gen.serving_videos",
        "tensorrt_llm.serve.openai_video_routes",
    )
    utils = _import_first(
        "tensorrt_llm.serve.api.visual_gen.utils",
        "tensorrt_llm.serve.visual_gen_utils",
    )
    from tensorrt_llm.media.encoding import resolve_video_format
    from tensorrt_llm.media.tensor_payload import is_tensor_format
    from tensorrt_llm.visual_gen.params import validate_visual_gen_params

    return SimpleNamespace(
        request_model=routes.VideoGenerationRequest,
        parse_params=utils.parse_visual_gen_params,
        request_reads_files=getattr(utils, "request_reads_files", None),
        validate_params=validate_visual_gen_params,
        resolve_tensor_only_format=routes._resolve_tensor_only_format,
        preflight_encoder_format=routes._preflight_encoder_format,
        check_request_x264=getattr(routes, "_check_request_x264", None),
        x264_save_kwargs=getattr(routes, "_x264_save_kwargs", None),
        log_engine_request=getattr(routes, "_log_engine_request", None),
        release_references=getattr(routes, "_release_references", None),
        resolve_video_format=resolve_video_format,
        is_tensor_format=is_tensor_format,
    )


def _local_root(media_fs: DirFileSystem) -> Optional[Path]:
    """The media store's root directory when the store is on this host's file system."""
    protocol = media_fs.fs.protocol
    protocols = protocol if isinstance(protocol, (list, tuple)) else (protocol,)
    if "file" in protocols or "local" in protocols:
        return Path(media_fs.path)
    return None


async def _awaited(awaitable: Any) -> Any:
    return await awaitable


class TrtllmServeVideoPath:
    """Runs a Dynamo video request the way trtllm-serve's ``POST /v1/videos`` runs it."""

    def __init__(
        self,
        visual_gen: Any,
        media_fs: DirFileSystem,
        media_http_url: Optional[str] = None,
        api: Optional[SimpleNamespace] = None,
    ) -> None:
        self.vg = visual_gen
        self.api = api if api is not None else load_trtllm_serve_api()
        self.media_fs = media_fs
        self.media_http_url = media_http_url
        root = _local_root(media_fs)
        self._media_dir: Optional[Path] = None
        if root is not None:
            self._media_dir = root / _MEDIA_DIR
            self._media_dir.mkdir(parents=True, exist_ok=True)
        self._scratch: Optional[Path] = None
        # Engine requests of cancelled jobs, kept until their output arrives and is dropped.
        self._abandoned: set[asyncio.Future] = set()

    def _scratch_dir(self) -> Path:
        """A private directory for clips that are not delivered from the media store."""
        if self._scratch is None:
            self._scratch = Path(tempfile.mkdtemp(prefix="dynamo-video-"))
        return self._scratch

    async def _params(self, req: Any) -> Any:
        """trtllm-serve's engine parameters for the request.

        A request that reads files (a reference given by path) is parsed in a thread, as
        trtllm-serve parses it off its event loop.
        """
        api = self.api
        if api.request_reads_files is not None and api.request_reads_files(req):
            return await asyncio.to_thread(api.parse_params, req, self.vg)
        return api.parse_params(req, self.vg)

    async def _engine_output(self, handle: Any, context: Context) -> Any:
        """The engine's output, or None when the request is cancelled before it is ready."""
        result = asyncio.ensure_future(_awaited(handle))
        stopped = asyncio.ensure_future(context.async_killed_or_stopped())
        try:
            done, _ = await asyncio.wait(
                {result, stopped}, return_when=asyncio.FIRST_COMPLETED
            )
        except asyncio.CancelledError:
            result.cancel()
            stopped.cancel()
            raise
        if result in done:
            stopped.cancel()
            return result.result()
        # TensorRT-LLM cannot stop an accepted engine request: wait for its output in the
        # background, so the engine client does not keep it, and drop it.
        self._abandoned.add(result)
        result.add_done_callback(self._drop_abandoned)
        return None

    def _drop_abandoned(self, result: asyncio.Future) -> None:
        self._abandoned.discard(result)
        if not result.cancelled() and result.exception() is not None:
            logger.info(
                "engine request of a cancelled video job failed: %s", result.exception()
            )

    def _save(
        self,
        output: Any,
        directory: Path,
        job_id: str,
        request_format: str,
        save_kwargs: dict[str, Any],
    ) -> list[Path]:
        """Write the clips as trtllm-serve names them: ``<job id>_<batch index>.<format>``."""
        video = output.video
        batch = video.shape[0] if video.dim() == 5 else 1
        if self.api.is_tensor_format(request_format):
            paths = [directory / f"{job_id}_{i}.{request_format}" for i in range(batch)]
            saved = output.save(paths, format=request_format)
        else:
            stems = [directory / f"{job_id}_{i}" for i in range(batch)]
            saved = output.save(stems, **save_kwargs)
        return [Path(path) for path in saved]

    async def _save_in_thread(self, *args: Any) -> list[Path]:
        """Run ``_save`` in a thread, as trtllm-serve encodes off its event loop.

        A cancel cannot stop the encode once its thread runs: the cancelled job waits for
        the thread and removes the files that it wrote.
        """
        save = asyncio.ensure_future(asyncio.to_thread(self._save, *args))
        try:
            return await asyncio.shield(save)
        except asyncio.CancelledError:
            try:
                for path in await save:
                    path.unlink(missing_ok=True)
            except Exception as exc:  # the encode's own error ends the job anyway
                logger.debug("encode of a cancelled video job failed: %s", exc)
            raise

    async def _deliver(
        self, saved: list[Path], output_format: str, delivery: str, in_store: bool
    ) -> tuple[list[VideoData], int]:
        """The response's video items, and the bytes that passed through this process."""
        items: list[VideoData] = []
        size = 0
        for path in saved:
            if delivery == "url" and in_store:
                url = get_media_url(
                    self.media_fs, f"{_MEDIA_DIR}/{path.name}", self.media_http_url
                )
                items.append(VideoData(output_format=output_format, url=url))
                continue
            media = await asyncio.to_thread(path.read_bytes)
            path.unlink(missing_ok=True)
            size += len(media)
            if delivery == "url":
                url = await upload_to_fs(
                    self.media_fs,
                    f"{_MEDIA_DIR}/{path.name}",
                    media,
                    self.media_http_url,
                )
                items.append(VideoData(output_format=output_format, url=url))
            else:
                b64 = base64.b64encode(media).decode("ascii")
                items.append(VideoData(output_format=output_format, b64_json=b64))
        return items, size

    async def generate(
        self, request: dict[str, Any], context: Context
    ) -> AsyncGenerator[dict[str, Any], None]:
        start = time.monotonic()
        model = request.get("model", "")
        job_id = f"video_{uuid.uuid4().hex}"
        api = self.api
        try:
            delivery = request.get("response_format") or "url"
            if delivery not in ("url", "b64_json"):
                raise ValueError(
                    f"Unsupported response_format: {delivery!r}; expected 'url' or 'b64_json'"
                )
            req = api.request_model(**client_body(request))
            params = await self._params(req)
            executor = self.vg.executor
            api.validate_params(
                params,
                declared_defaults=executor.default_generation_params,
                extra_param_specs=executor.extra_param_specs,
                ref_slot_specs=executor.ref_slot_specs,
            )
            request_format = api.resolve_tensor_only_format(
                req.format, params.extra_params, self.vg.extra_param_specs
            )
            encoder_format = api.preflight_encoder_format(request_format)
            if api.check_request_x264 is not None:
                api.check_request_x264(req, request_format, encoder_format)
            frame_rate = req.frame_rate or params.frame_rate
            handle = await asyncio.to_thread(self.vg.generate_async, req.prompt, params)
            if api.log_engine_request is not None:
                api.log_engine_request(job_id, handle)
            if api.release_references is not None:
                api.release_references(params)
            accepted = time.monotonic()
            logger.info(
                "video job %s (request %s) is engine request %s",
                job_id,
                context.id(),
                handle.request_id,
            )
            if asks_for_reports(request):
                yield job_report(job_id, "queued", 0)

            output = await self._engine_output(handle, context)
            if output is None:
                logger.info(
                    "video job %s cancelled; its engine request runs to its end", job_id
                )
                return
            generated = time.monotonic()
            if getattr(output, "error", None):
                raise RuntimeError(output.error)
            if output.video is None:
                raise RuntimeError("Video generation failed: output.video is None")

            if api.is_tensor_format(request_format):
                output_format = request_format
                save_kwargs: dict[str, Any] = {}
            else:
                output_format, _ = api.resolve_video_format(request_format)
                save_kwargs = {
                    "format": output_format,
                    "frame_rate": output.frame_rate or frame_rate,
                }
                if api.x264_save_kwargs is not None:
                    save_kwargs.update(api.x264_save_kwargs(req))
            # A URL into a local media store needs no copy: the clip is written in place.
            store_dir = self._media_dir if delivery == "url" else None
            in_store = store_dir is not None
            directory = store_dir if store_dir is not None else self._scratch_dir()
            saved = await self._save_in_thread(
                output, directory, job_id, request_format, save_kwargs
            )
            encoded = time.monotonic()
            items, size = await self._deliver(saved, output_format, delivery, in_store)
            if save_kwargs:
                # An encoded clip: its frame rate, and its audio's sample rate if it has audio.
                fps = save_kwargs.get("frame_rate")
                audio_rate = getattr(output, "audio_sample_rate", None)
                has_audio = getattr(output, "audio", None) is not None
                for item in items:
                    if isinstance(fps, (int, float)) and fps > 0:
                        item.fps = int(fps)
                    if has_audio and isinstance(audio_rate, int):
                        item.audio_sample_rate = audio_rate
            done = time.monotonic()
            metrics = getattr(output, "metrics", None)
            logger.info(
                "video job %s: submit %.1f ms, engine %.3f s (generation %.3f s, "
                "denoise %.3f s), encode %.3f s, %s delivery %.1f ms (%d bytes)",
                job_id,
                (accepted - start) * 1e3,
                generated - accepted,
                getattr(metrics, "generation", 0.0) or 0.0,
                getattr(metrics, "denoise", 0.0) or 0.0,
                encoded - generated,
                delivery,
                (done - encoded) * 1e3,
                size,
            )
            yield NvVideosResponse(
                id=job_id,
                object="video",
                model=model,
                status="completed",
                progress=100,
                created=int(time.time()),
                data=items,
                inference_time_s=done - start,
            ).model_dump(exclude_none=True)
        except asyncio.CancelledError:
            logger.info("video job %s cancelled", job_id)
            raise
        except Exception as exc:
            logger.error("video job %s failed: %s", job_id, exc)
            yield NvVideosResponse(
                id=job_id,
                object="video",
                model=model,
                status="failed",
                progress=0,
                created=int(time.time()),
                data=[],
                error=str(exc),
                inference_time_s=time.monotonic() - start,
            ).model_dump(exclude_none=True)

    def cleanup(self) -> None:
        scratch, self._scratch = self._scratch, None
        if scratch is not None:
            shutil.rmtree(scratch, ignore_errors=True)
