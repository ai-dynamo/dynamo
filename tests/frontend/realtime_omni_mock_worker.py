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
import base64

import uvloop
from vllm_omni.engine.duplex.events import (
    AudioDelta,
    AudioDone,
    ResponseCreated,
    ResponseDone,
    SessionClosed,
    TranscriptDelta,
)

from dynamo.llm import ModelInput, ModelType, WorkerType, register_model
from dynamo.runtime import DistributedRuntime
from dynamo.vllm.omni.realtime_handler import RealtimeOmniHandler
from tests.frontend.test_realtime_omni_bridge import (
    ENDPOINT_PATH,
    MOCK_TRANSCRIPT,
    MODEL_NAME,
)


class _MockSession:
    """Fake duplex session: answers each commit by echoing its audio back."""

    def __init__(self) -> None:
        self.closed = False
        self._audio = bytearray()
        self._turns = 0
        self._events: asyncio.Queue = asyncio.Queue()

    async def update(self, session) -> None:
        pass

    async def append_audio(self, audio, *, format, sample_rate_hz) -> None:
        self._audio += audio

    async def commit(self, *, create_response=None) -> None:
        audio = base64.b64encode(bytes(self._audio)).decode()
        self._audio.clear()
        self._turns += 1
        rid, item = f"resp_mock_{self._turns}", f"item_mock_{self._turns}"
        for event in (
            ResponseCreated(response_id=rid, response={"id": rid}),
            TranscriptDelta(response_id=rid, item_id=item, delta=MOCK_TRANSCRIPT),
            AudioDelta(response_id=rid, item_id=item, delta=audio),
            AudioDone(response_id=rid, item_id=item),
            ResponseDone(response_id=rid, response={"id": rid, "status": "completed"}),
        ):
            self._events.put_nowait(event)

    async def clear_input(self) -> None:
        self._audio.clear()

    async def cancel_response(self) -> None:
        pass

    async def close(self, *, reason="client_close") -> None:
        self.closed = True
        self._events.put_nowait(SessionClosed(reason=reason))

    async def events(self):
        while True:
            event = await self._events.get()
            yield event
            if event.is_terminal:
                return


class _MockDuplexOmni:
    """Fake DuplexOmni: one echoing session per connection."""

    async def open_session(self, config) -> _MockSession:
        return _MockSession()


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
