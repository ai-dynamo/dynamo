# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Realtime Omni worker driven by a mock vLLM-Omni engine, for the bridge e2e.

Serves the real ``RealtimeOmniHandler`` (the production translation layer) but
backs it with a fake ``DuplexOmni`` whose session echoes the committed audio
back as vLLM-Omni's typed duplex events. This exercises the full bidirectional
bridge — frontend ``/v1/realtime`` -> PushRouter -> Python engine -> handler —
without a GPU or model download, so it runs in the same file-discovery e2e
shape as ``realtime_echo_worker.py``.
"""

from __future__ import annotations

import asyncio
import itertools
from types import SimpleNamespace

import uvloop

from dynamo.llm import ModelInput, ModelType, WorkerType, register_model
from dynamo.runtime import DistributedRuntime
from dynamo.vllm.omni.realtime_handler import RealtimeOmniHandler
from tests.frontend.test_realtime_omni_bridge import (
    ENDPOINT_PATH,
    MOCK_TRANSCRIPT,
    MODEL_NAME,
)
from tests.utils.realtime_omni import FakeDuplexSession


class _MockDuplexOmni:
    """Fake DuplexOmni: a new echoing session per call."""

    def __init__(self) -> None:
        self.duplex_session_config = SimpleNamespace(max_sessions=8)
        self._response_numbers = itertools.count(1)

    async def open_session(self, config) -> FakeDuplexSession:
        return FakeDuplexSession(
            text=MOCK_TRANSCRIPT,
            response_numbers=self._response_numbers,
            text_only=config.modalities is not None
            and "audio" not in config.modalities,
        )


async def main() -> None:
    """Register and serve the mock realtime worker with an explicit ZMQ event plane."""
    # Pass event_plane explicitly: DYN_EVENT_PLANE alone does not stop an ambient
    # NATS_SERVER from forcing a NATS connection that retries for up to 120s.
    runtime = DistributedRuntime(
        asyncio.get_running_loop(), "file", "tcp", event_plane="zmq"
    )
    endpoint = runtime.endpoint(ENDPOINT_PATH)
    handler = RealtimeOmniHandler(
        engine_client=_MockDuplexOmni(),
        model_name=MODEL_NAME,
    )
    await register_model(
        ModelInput.Text,
        ModelType.Realtime,
        endpoint,
        MODEL_NAME,
        model_name=MODEL_NAME,
        worker_type=WorkerType.Aggregated,
    )
    await endpoint.serve_bidirectional_endpoint(handler.generate)


if __name__ == "__main__":
    uvloop.run(main())
