# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Video generation through an unmodified trtllm-serve beside the worker (sidecar mode).

TensorRT-LLM's sidecar speaks OpenEngine gRPC, which has no video generation RPC. The video
sidecar drives trtllm-serve's own video API instead: it sends the client's request body to
``POST /v1/videos``, follows the job with ``GET /v1/videos/{id}``, and returns the finished
clip to the frontend. The engine, its request checks, its encoder and its work log are
trtllm-serve's.

The job keeps trtllm-serve's job id. A frontend that keeps video jobs asks for ``video_job``
reports (``nvext.annotations``): the job is then reported ``queued``, under that id, as soon
as trtllm-serve accepts it, and the result is the stream's one data item.

Following a job:

- trtllm-serve reports a job ``generating`` for most of its run and ``postprocessing`` while
  it encodes the clip. The sidecar reads the status every ``--sidecar-slow-poll-ms`` until
  the encode starts and every ``--sidecar-poll-ms`` after.
- With ``--sidecar-status-wait-ms`` above 0, the sidecar asks trtllm-serve to hold each
  status read until the job ends (``?wait_ms=N``). A trtllm-serve that does not hold status
  reads answers at once; the sidecar then polls, as above, for as long as it runs.
- With ``--sidecar-watch`` (Linux), an inotify watch on trtllm-serve's media store
  (``--trtllm-media-dir``) ends the wait when the clip gets its final name,
  ``<job id>_0.<ext>``. This needs a trtllm-serve that writes a clip elsewhere and gives it
  its final name when it is complete (TensorRT-LLM 1.4.0rc8 and later). The status reads go
  on until the job ends, and trtllm-serve's job is deleted then.

Delivering the clip:

- With ``response_format: url`` and ``--trtllm-media-dir``, the clip is handed over as a
  ``file://`` URL, without a copy. The sidecar links the clip to a name of its own under
  ``<media dir>/dynamo`` and then deletes trtllm-serve's job, so trtllm-serve keeps no
  record or file of it. A frontend that keeps video jobs takes the file over when it is
  under its ``DYN_VIDEO_JOBS_FILE_ROOT``, and removes it when the job leaves its store.
- Otherwise the sidecar reads the clip, from the media store or from
  ``GET /v1/videos/{id}/content``, deletes trtllm-serve's job and returns the clip as base64.

A cancelled request ends without a result. The sidecar deletes trtllm-serve's job, which stops
trtllm-serve's work on it and removes its files; the engine request itself runs to its end.
"""

from __future__ import annotations

import asyncio
import base64
import ctypes
import errno
import logging
import os
import struct
import time
from pathlib import Path
from typing import Any, AsyncGenerator, Optional

import aiohttp

from dynamo._core import Context
from dynamo.common.protocols.video_protocol import NvVideosResponse, VideoData
from dynamo.trtllm.configs.diffusion_config import DiffusionConfig
from dynamo.trtllm.request_handlers.base_generative_handler import BaseGenerativeHandler
from dynamo.trtllm.request_handlers.diffusion.video_trtllm_path import (
    asks_for_reports,
    client_body,
    job_report,
)

logger = logging.getLogger(__name__)

_TERMINAL = {"completed", "failed", "cancelled"}
_ENCODING = "postprocessing"
# How often trtllm-serve's /health is read while it starts.
_READY_POLL_SECONDS = 0.2
# How long a DELETE of a cancelled job may take before the stream ends without it.
_DELETE_TIMEOUT_SECONDS = 5.0
# The directory under trtllm-serve's media store that holds the clips handed over by path.
_HANDOFF_DIR = "dynamo"
_CONTENT_TYPES = {"video/mp4": "mp4", "video/x-msvideo": "avi"}


def _parse_inotify_events(data: bytes) -> list[tuple[int, str]]:
    """``(mask, name)`` of each ``struct inotify_event`` in a read from an inotify fd."""
    header = _StoreWatch.EVENT
    events = []
    offset = 0
    while offset + header.size <= len(data):
        _, mask, _, length = header.unpack_from(data, offset)
        raw = data[offset + header.size : offset + header.size + length]
        events.append((mask, os.fsdecode(raw.split(b"\0", 1)[0])))
        offset += header.size + length
    return events


class _StoreWatch:
    """An inotify watch on trtllm-serve's media store, for the clips of the followed jobs.

    ``expect(job_id)`` returns a future that gets the path of the job's clip when its final
    name, ``<job id>_0.<ext>``, has content. Linux only.
    """

    IN_CLOSE_WRITE = 0x00000008
    IN_MOVED_TO = 0x00000080
    IN_CREATE = 0x00000100
    IN_Q_OVERFLOW = 0x00004000
    IN_IGNORED = 0x00008000
    # struct inotify_event: wd, mask, cookie, len; then len bytes of NUL-padded name.
    EVENT = struct.Struct("iIII")

    def __init__(self, root: Path) -> None:
        self.root = root
        self.loop = asyncio.get_running_loop()
        self._waiters: dict[str, asyncio.Future] = {}
        libc = ctypes.CDLL(None, use_errno=True)
        libc.inotify_init1.argtypes = [ctypes.c_int]
        libc.inotify_add_watch.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint32,
        ]
        fd = libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
        if fd < 0:
            err = ctypes.get_errno()
            raise OSError(err, f"inotify_init1: {os.strerror(err)}")
        mask = self.IN_CREATE | self.IN_MOVED_TO | self.IN_CLOSE_WRITE
        if libc.inotify_add_watch(fd, os.fsencode(str(root)), mask) < 0:
            err = ctypes.get_errno()
            os.close(fd)
            raise OSError(err, f"inotify_add_watch {root}: {os.strerror(err)}")
        self._fd = fd
        self.loop.add_reader(fd, self._on_events)

    def expect(self, job_id: str) -> asyncio.Future:
        """A future for the clip of ``job_id``; a clip that is there already resolves it."""
        future = self.loop.create_future()
        self._waiters[job_id] = future
        for path in self.root.glob(f"{job_id}_0.*"):
            self._resolve(job_id, path)
        return future

    def forget(self, job_id: str) -> None:
        self._waiters.pop(job_id, None)

    def _resolve(self, job_id: str, path: Path) -> None:
        future = self._waiters.get(job_id)
        if future is None or future.done():
            return
        try:
            if path.stat().st_size <= 0:
                return  # a name with no clip in it yet
        except OSError:
            return
        future.set_result(path)

    def _on_events(self) -> None:
        try:
            data = os.read(self._fd, 65536)
        except (BlockingIOError, InterruptedError):
            return
        except OSError as exc:
            logger.warning("media store watch: read failed: %s", exc)
            return
        for mask, name in _parse_inotify_events(data):
            if mask & self.IN_Q_OVERFLOW:
                # The kernel dropped events: look for the clip of each followed job.
                for job_id in list(self._waiters):
                    for path in self.root.glob(f"{job_id}_0.*"):
                        self._resolve(job_id, path)
                continue
            if mask & self.IN_IGNORED:
                logger.warning(
                    "media store watch on %s ended; jobs follow their status only",
                    self.root,
                )
                continue
            stem, dot, _ = name.partition(".")
            if dot and stem.endswith("_0"):
                self._resolve(stem[:-2], self.root / name)

    def close(self) -> None:
        fd, self._fd = self._fd, -1
        if fd < 0:
            return
        try:
            self.loop.remove_reader(fd)
        except (RuntimeError, ValueError):
            pass
        os.close(fd)
        for future in self._waiters.values():
            if not future.done():
                future.cancel()
        self._waiters.clear()


class VideoSidecarHandler(BaseGenerativeHandler):
    """Forwards video requests to trtllm-serve and returns the finished clip."""

    def __init__(self, config: DiffusionConfig) -> None:
        if not config.trtllm_url:
            raise ValueError("the video sidecar needs --trtllm-url")
        self.base = config.trtllm_url.rstrip("/")
        self.poll_seconds = max(1, int(config.sidecar_poll_ms)) / 1000.0
        self.slow_poll_seconds = max(
            self.poll_seconds, max(1, int(config.sidecar_slow_poll_ms)) / 1000.0
        )
        self.status_wait_ms = max(0, int(config.sidecar_status_wait_ms))
        self.ready_timeout_s = float(config.sidecar_ready_timeout_s)
        self.media_dir: Optional[Path] = (
            Path(config.trtllm_media_dir).resolve() if config.trtllm_media_dir else None
        )
        self.watch_requested = bool(config.sidecar_watch)
        if self.watch_requested and self.media_dir is None:
            raise ValueError("--sidecar-watch needs --trtllm-media-dir")
        # Whether trtllm-serve holds status reads; learned from its first answer.
        self._holds: Optional[bool] = None if self.status_wait_ms else False
        self._session: Optional[aiohttp.ClientSession] = None
        self._watch: Optional[_StoreWatch] = None
        self._watch_failed = False
        self._tasks: set[asyncio.Future] = set()
        logger.info(
            "video sidecar for trtllm-serve at %s: %s, clips %s%s",
            self.base,
            f"status reads held up to {self.status_wait_ms} ms"
            if self.status_wait_ms
            else f"status polled every {self.slow_poll_seconds * 1e3:.0f} ms "
            f"({self.poll_seconds * 1e3:.0f} ms while the clip is encoded)",
            f"read from {self.media_dir}" if self.media_dir else "read over HTTP",
            ", media store watch" if self.watch_requested else "",
        )

    async def _client(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=None, sock_connect=30),
                connector=aiohttp.TCPConnector(limit=16, keepalive_timeout=600),
            )
        return self._session

    async def wait_ready(self) -> None:
        """Return once trtllm-serve answers ``GET /health`` with 200.

        The worker registers the model only after this, so the frontend never routes a
        request to a trtllm-serve that is still loading. The wait is bounded by
        ``--sidecar-ready-timeout-s``.
        """
        start = time.monotonic()
        session = await self._client()
        while True:
            try:
                async with session.get(
                    self.base + "/health", timeout=aiohttp.ClientTimeout(total=5)
                ) as reply:
                    if reply.status == 200:
                        logger.info(
                            "trtllm-serve at %s is ready (waited %.1f s)",
                            self.base,
                            time.monotonic() - start,
                        )
                        self._store_watch()
                        return
            except (aiohttp.ClientError, asyncio.TimeoutError):
                pass
            if time.monotonic() - start >= self.ready_timeout_s:
                raise RuntimeError(
                    f"trtllm-serve at {self.base} did not answer /health within "
                    f"{self.ready_timeout_s:.0f} s"
                )
            await asyncio.sleep(_READY_POLL_SECONDS)

    async def _json(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        session = await self._client()
        async with session.request(method, self.base + path, **kwargs) as reply:
            data = await reply.json(content_type=None)
            if reply.status >= 400:
                raise RuntimeError(
                    f"trtllm-serve {method} {path}: HTTP {reply.status}: {data}"
                )
            return data

    def _store_watch(self) -> Optional[_StoreWatch]:
        """The media store watch of this event loop, started on first use; None when off."""
        if not self.watch_requested or self._watch_failed or self.media_dir is None:
            return None
        if (
            self._watch is not None
            and self._watch.loop is not asyncio.get_running_loop()
        ):
            self._watch.close()
            self._watch = None
        if self._watch is None:
            try:
                self.media_dir.mkdir(parents=True, exist_ok=True)
                self._watch = _StoreWatch(self.media_dir)
            except (OSError, AttributeError) as exc:
                self._watch_failed = True
                logger.warning(
                    "no media store watch on %s (%s): jobs follow their status only",
                    self.media_dir,
                    exc,
                )
                return None
            logger.info("video sidecar watches %s for finished clips", self.media_dir)
        return self._watch

    def _background(self, coro: Any) -> None:
        """Run ``coro`` after the stream has ended, keeping a reference until it is done."""
        task = asyncio.ensure_future(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _delete(self, job_id: str) -> None:
        """Delete trtllm-serve's job: its record and files, or its work if it runs."""
        try:
            await self._json("DELETE", f"/v1/videos/{job_id}")
        except (aiohttp.ClientError, asyncio.TimeoutError, RuntimeError) as exc:
            logger.warning("video sidecar: DELETE of job %s failed: %s", job_id, exc)

    async def _poll(self, job_id: str, reply: dict[str, Any]) -> dict[str, Any]:
        """Read the job's status until it ends; returns trtllm-serve's last answer."""
        held_path = f"/v1/videos/{job_id}?wait_ms={self.status_wait_ms}"
        # A server that holds a read answers no sooner than this unless the job has ended.
        held_at_least = min(self.slow_poll_seconds, self.status_wait_ms / 2000.0)
        while reply.get("status") not in _TERMINAL:
            if self._holds is not False:
                asked = time.monotonic()
                reply = await self._json("GET", held_path)
                if reply.get("status") in _TERMINAL:
                    self._holds = True
                    break
                quick = time.monotonic() - asked < held_at_least
                if self._holds or not quick:
                    # A server that holds reads answers early only when its hold ends
                    # or, in some versions, when the status changes.
                    self._holds = True
                    if quick:
                        await asyncio.sleep(self.poll_seconds)
                    continue
                # The first read decides: an answer at once means no wait_ms support.
                logger.warning(
                    "trtllm-serve at %s answers status reads at once (no wait_ms "
                    "support): the video sidecar polls the status instead",
                    self.base,
                )
                self._holds = False
            encoding = reply.get("status") == _ENCODING
            await asyncio.sleep(
                self.poll_seconds if encoding else self.slow_poll_seconds
            )
            reply = await self._json("GET", f"/v1/videos/{job_id}")
        return reply

    async def _follow(
        self, job_id: str, reply: dict[str, Any]
    ) -> tuple[dict[str, Any], Optional[Path], Optional[asyncio.Future]]:
        """Follow the job until it ends or, with the watch, until its clip is complete.

        Returns trtllm-serve's last answer, the clip if the watch saw it first, and then
        the status reads that go on until the job ends.
        """
        watch = self._store_watch()
        if watch is None:
            return await self._poll(job_id, reply), None, None
        clip = watch.expect(job_id)
        follow = asyncio.ensure_future(self._poll(job_id, reply))
        try:
            await asyncio.wait({clip, follow}, return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            follow.cancel()
            raise
        finally:
            watch.forget(job_id)
        if clip.done() and not clip.cancelled():
            return {"id": job_id, "status": "completed"}, clip.result(), follow
        clip.cancel()
        return follow.result(), None, None

    async def _release(
        self, job_id: str, pending: Optional[asyncio.Future], delete: bool
    ) -> None:
        """Once trtllm-serve's job has ended, delete it if ``delete``: its record and files go."""
        if pending is not None:
            try:
                reply = await pending
                if reply.get("status") != "completed":
                    logger.warning(
                        "trtllm-serve job %s ended %s after its clip was complete",
                        job_id,
                        reply.get("status"),
                    )
            except (aiohttp.ClientError, asyncio.TimeoutError, RuntimeError) as exc:
                logger.warning(
                    "video sidecar job %s: status after its clip: %s", job_id, exc
                )
        if delete:
            await self._delete(job_id)

    def _stored_clip(self, job_id: str) -> Optional[Path]:
        """trtllm-serve's clip of a finished job in its media store, if this host sees it."""
        if self.media_dir is None:
            return None
        for path in sorted(self.media_dir.glob(f"{job_id}_0.*")):
            try:
                if path.stat().st_size > 0:
                    return path
            except OSError:
                continue
        logger.warning(
            "no clip of job %s in %s; reading it over HTTP", job_id, self.media_dir
        )
        return None

    def _hand_off(self, clip: Path) -> Optional[Path]:
        """Link the clip to a name of the sidecar's own, so trtllm-serve's job can go."""
        if self.media_dir is None:
            return None
        handoff = self.media_dir / _HANDOFF_DIR / clip.name
        try:
            handoff.parent.mkdir(exist_ok=True)
            os.link(clip, handoff)
        except FileExistsError:
            pass
        except OSError as exc:
            if exc.errno not in (errno.EXDEV, errno.EPERM, errno.EMLINK, errno.ENOTSUP):
                raise
            logger.warning(
                "cannot link %s (%s): handing over trtllm-serve's own file, and "
                "trtllm-serve keeps the job until it is deleted",
                clip,
                exc,
            )
            return None
        return handoff

    async def _content(self, job_id: str) -> tuple[bytes, Optional[str]]:
        """The clip over HTTP, and its format from the response's content type."""
        session = await self._client()
        async with session.get(f"{self.base}/v1/videos/{job_id}/content") as reply:
            if reply.status >= 400:
                text = (await reply.text())[:300]
                raise RuntimeError(
                    f"trtllm-serve content of job {job_id}: HTTP {reply.status}: {text}"
                )
            content_type = reply.content_type
            return await reply.read(), _CONTENT_TYPES.get(content_type)

    async def _ended_or_stopped(self, job: asyncio.Future, context: Context) -> bool:
        """Wait for ``job``; True if the request was stopped before it ended."""
        stopped = asyncio.ensure_future(context.async_killed_or_stopped())
        try:
            done, _ = await asyncio.wait(
                {job, stopped}, return_when=asyncio.FIRST_COMPLETED
            )
        except asyncio.CancelledError:
            job.cancel()
            stopped.cancel()
            raise
        if job in done:
            stopped.cancel()
            return False
        job.cancel()
        return True

    async def generate(
        self, request: dict[str, Any], context: Context
    ) -> AsyncGenerator[dict[str, Any], None]:
        start = time.monotonic()
        model = request.get("model", "")
        job_id: Optional[str] = None
        released = False
        try:
            delivery = request.get("response_format") or "url"
            if delivery not in ("url", "b64_json"):
                raise ValueError(
                    f"Unsupported response_format: {delivery!r}; expected 'url' or 'b64_json'"
                )
            body = client_body(request)
            submitted = await self._json("POST", "/v1/videos", json=body)
            job_id = submitted.get("id")
            if not isinstance(job_id, str) or not job_id:
                raise RuntimeError(f"trtllm-serve returned no job id: {submitted}")
            accepted = time.monotonic()
            logger.info("video request %s is trtllm-serve job %s", context.id(), job_id)
            if asks_for_reports(request):
                yield job_report(job_id, "queued", 0)

            follow = asyncio.ensure_future(self._follow(job_id, submitted))
            if await self._ended_or_stopped(follow, context):
                logger.info(
                    "video job %s cancelled; deleting it in trtllm-serve", job_id
                )
                released = True
                try:
                    await asyncio.wait_for(
                        self._delete(job_id), _DELETE_TIMEOUT_SECONDS
                    )
                except asyncio.TimeoutError:
                    logger.warning(
                        "video job %s: DELETE in trtllm-serve timed out", job_id
                    )
                return
            reply, seen, pending = follow.result()
            ended = time.monotonic()
            if reply.get("status") != "completed":
                error = reply.get("error") or "no error given"
                raise RuntimeError(
                    f"trtllm-serve job {job_id} ended {reply.get('status')}: {error}"
                )

            clip = seen if seen is not None else self._stored_clip(job_id)
            requested = str(body.get("format") or "mp4")
            output_format = clip.suffix.lstrip(".") if clip is not None else None
            size = 0
            if delivery == "url" and clip is not None:
                handoff = self._hand_off(clip)
                # Without a link of its own, the sidecar hands over trtllm-serve's file,
                # and trtllm-serve's job must stay: deleting it would remove the file.
                released = True
                self._background(self._release(job_id, pending, handoff is not None))
                url = f"file://{handoff if handoff is not None else clip}"
                data = VideoData(output_format=output_format or "mp4", url=url)
            else:
                if clip is not None:
                    media = await asyncio.to_thread(clip.read_bytes)
                else:
                    media, output_format = await self._content(job_id)
                released = True
                self._background(self._release(job_id, pending, True))
                size = len(media)
                data = VideoData(
                    output_format=output_format
                    or ("mp4" if requested == "auto" else requested),
                    b64_json=base64.b64encode(media).decode("ascii"),
                )
            fps = reply.get("fps") or submitted.get("fps")
            if isinstance(fps, (int, float)) and fps > 0 and float(fps).is_integer():
                data.fps = int(fps)
            done = time.monotonic()
            logger.info(
                "video job %s: submit %.1f ms, trtllm-serve %.3f s (%s), %s delivery "
                "%.1f ms (%d bytes)",
                job_id,
                (accepted - start) * 1e3,
                ended - accepted,
                "clip seen by the media store watch" if seen is not None else "status",
                delivery,
                (done - ended) * 1e3,
                size,
            )
            yield NvVideosResponse(
                id=job_id,
                object="video",
                model=model,
                status="completed",
                progress=100,
                created=int(time.time()),
                data=[data],
                inference_time_s=done - start,
            ).model_dump(exclude_none=True)
        except asyncio.CancelledError:
            logger.info("video job %s cancelled", job_id)
            if job_id is not None and not released:
                self._background(self._delete(job_id))
            raise
        except Exception as exc:
            logger.error("video job %s failed: %s", job_id, exc)
            if job_id is not None and not released:
                self._background(self._delete(job_id))
            yield NvVideosResponse(
                id=job_id or context.id(),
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
        watch, self._watch = self._watch, None
        if watch is not None:
            try:
                watch.close()
            except OSError as exc:
                logger.warning("media store watch close failed: %s", exc)

    async def aclose(self) -> None:
        """Close the HTTP session to trtllm-serve."""
        session, self._session = self._session, None
        if session is not None and not session.closed:
            await session.close()
