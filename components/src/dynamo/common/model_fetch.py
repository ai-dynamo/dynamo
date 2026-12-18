# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model prefetch helpers."""

import asyncio
import logging
import multiprocessing
import os
import sys
from contextlib import suppress
from multiprocessing.connection import Connection

from dynamo.common.snapshot.lifecycle import (
    SENTINEL_POLL_INTERVAL_SEC,
    is_snapshot_enabled,
)

logger = logging.getLogger(__name__)

NGC_URI_PREFIX = "ngc://"


def needs_local_model_path(model: str) -> bool:
    """Whether an engine must be given the fetched local path instead of ``model``.

    Engines resolve Hugging Face repo IDs against the HF cache themselves, but
    cannot resolve ``ngc://`` URIs.
    """
    return model.startswith(NGC_URI_PREFIX)


def _fetch_model_process_main(
    remote_name: str,
    ignore_weights: bool,
    result_conn: Connection,
) -> None:
    from dynamo._core import fetch_model

    async def fetch_model_async() -> str:
        return await fetch_model(remote_name, ignore_weights)

    try:
        local_path = asyncio.run(fetch_model_async())
        result_conn.send(("ok", local_path))
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
    except BaseException as exc:
        result_conn.send(("error", repr(exc)))
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)


def _receive_fetch_result(conn: Connection) -> tuple[str, str] | None:
    try:
        return conn.recv()
    except (EOFError, OSError):
        # The worker exited before sending a complete result.
        return None


async def fetch_model_in_subprocess(
    remote_name: str,
    ignore_weights: bool = False,
) -> str:
    """Fetch a model in a short-lived process before snapshotting."""
    logger.info("Fetching model %s in a subprocess", remote_name)
    ctx = multiprocessing.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=False)
    proc = ctx.Process(
        target=_fetch_model_process_main,
        args=(remote_name, ignore_weights, child_conn),
        name="dynamo-model-fetch",
    )
    with parent_conn:
        with child_conn:
            proc.start()

        receive = None
        try:
            # The worker sends before exiting. Waiting for exit first can
            # deadlock when the diagnostic is larger than the pipe buffer.
            while not parent_conn.poll():
                await asyncio.sleep(SENTINEL_POLL_INTERVAL_SEC)
            # Readability only guarantees part of the frame is available.
            receive = asyncio.get_running_loop().run_in_executor(
                None, _receive_fetch_result, parent_conn
            )
            result = await asyncio.shield(receive)

            while proc.is_alive():
                await asyncio.sleep(SENTINEL_POLL_INTERVAL_SEC)
        finally:
            if proc.is_alive():
                proc.terminate()
            proc.join()
            # Cancellation cannot stop a blocking read. Keep the descriptor
            # open until the reader finishes, even if cleanup is cancelled again.
            while receive is not None and not receive.done():
                with suppress(asyncio.CancelledError):
                    await asyncio.shield(receive)

    if proc.exitcode != 0:
        message = result[1] if result is not None else "no result"
        raise RuntimeError(
            f"Model fetch subprocess failed for {remote_name!r} "
            f"with exit code {proc.exitcode}: {message}"
        )

    if result is None:
        raise RuntimeError(
            f"Model fetch subprocess returned no result for {remote_name!r}"
        )
    status, payload = result
    if status != "ok":
        raise RuntimeError(
            f"Model fetch subprocess failed for {remote_name!r}: {payload}"
        )
    return payload


async def fetch_model(remote_name: str, ignore_weights: bool = False) -> str:
    if is_snapshot_enabled():
        # Keep Hugging Face TCP sockets out of the snapshotted process.
        return await fetch_model_in_subprocess(remote_name, ignore_weights)

    from dynamo.llm import fetch_model as llm_fetch_model

    return await llm_fetch_model(remote_name, ignore_weights)
