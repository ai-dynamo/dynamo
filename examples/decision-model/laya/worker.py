# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Serve the pinned Laya model on Dynamo's canonical decision-worker interface."""

import argparse
import asyncio
import json
import logging
import signal
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from threading import Event

from adapter import (
    MAX_CANDIDATES,
    MAX_QUESTIONS,
    MODEL_ID,
    MODEL_REVISION,
    PROTOCOL,
    LayaInputError,
    LocalLayaAdapter,
)

from dynamo.llm import (
    ModelInput,
    ModelRuntimeConfig,
    ModelType,
    WorkerType,
    register_model,
)
from dynamo.llm.exceptions import Cancelled, InvalidArgument, WorkerOverloaded
from dynamo.runtime import DistributedRuntime

logger = logging.getLogger(__name__)


def _consume_error(future):
    # Retrieve executor errors even if the request awaiting the work was cancelled.
    if not future.cancelled():
        future.exception()


def _run_startup_canary(adapter):
    result = adapter.evaluate(
        {
            "dialect": "Jev",
            "input": "I was billed twice.",
            "questions": [
                {
                    "ordinal": 0,
                    "kind": "Predicate",
                    "instructions": "Is this a billing issue?",
                    "candidates": [{"value": True}, {"value": False}],
                }
            ],
            "prompt_format_version": 1,
            "temperature": 1,
            "chat_template_kwargs": {},
        },
        512,
    )
    if result["type"] != PROTOCOL or result["usage"]["input_tokens"] <= 0:
        raise RuntimeError("invalid Laya startup canary")


def _handler(adapter, executor):
    loop = asyncio.get_running_loop()
    active = None

    async def handle(request, *, context):
        nonlocal active
        if request.get("type") != PROTOCOL:
            raise InvalidArgument("unsupported canonical decision protocol")
        if context.is_killed() or context.is_stopped():
            raise Cancelled("request cancelled before Laya execution")
        if active is not None and not active.done():
            raise WorkerOverloaded("Laya worker already has an active request")
        cancelled = Event()

        def check_before_forward():
            if cancelled.is_set() or context.is_killed() or context.is_stopped():
                raise Cancelled("request cancelled before Laya model forward")

        before = adapter.forward_count
        active = loop.run_in_executor(
            executor,
            partial(
                adapter.evaluate,
                request["request"],
                request["max_input_tokens"],
                before_forward=check_before_forward,
            ),
        )
        active.add_done_callback(_consume_error)
        # Shield the executor future so cancellation does not free the occupied slot.
        try:
            result = await asyncio.shield(active)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        except LayaInputError as exc:
            logger.debug(
                "Laya input rejected: forwards=%d reason=%s",
                adapter.forward_count - before,
                exc,
            )
            raise InvalidArgument(str(exc)) from None
        if context.is_killed() or context.is_stopped():
            raise Cancelled("request cancelled during Laya execution")
        yield result

    return handle


async def serve_worker(model_path, namespace):
    snapshot = Path(model_path).resolve(strict=True)
    loop = asyncio.get_running_loop()
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="laya-gpu") as executor:
        adapter = await loop.run_in_executor(executor, LocalLayaAdapter, snapshot)
        await loop.run_in_executor(executor, _run_startup_canary, adapter)
        runtime = DistributedRuntime(
            loop, "file", "tcp", event_plane="zmq", response_plane="tcp"
        )
        endpoint = runtime.endpoint(f"{namespace}.laya.decide")
        config = ModelRuntimeConfig()
        config.set_engine_specific(
            PROTOCOL,
            json.dumps(
                {
                    "max_questions": MAX_QUESTIONS,
                    "max_candidates": MAX_CANDIDATES,
                    "question_types": ["Predicate", "Choice", "Score"],
                    "measured_cache_reads": True,
                    "prompt_format_version": 1,
                }
            ),
        )
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, runtime.shutdown)
        try:
            await register_model(
                ModelInput.Text,
                ModelType.Empty,
                endpoint,
                str(snapshot),
                MODEL_ID,
                worker_type=WorkerType.Aggregated,
                runtime_config=config,
                skip_model_assets=True,
            )
            logger.info("Registered %s at revision %s", MODEL_ID, MODEL_REVISION)
            await endpoint.serve_endpoint(
                _handler(adapter, executor),
                graceful_shutdown=True,
                track_response_completion=True,
            )
        finally:
            for sig in (signal.SIGINT, signal.SIGTERM):
                loop.remove_signal_handler(sig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--namespace", default="laya")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    asyncio.run(serve_worker(args.model_path, args.namespace))


if __name__ == "__main__":
    main()
