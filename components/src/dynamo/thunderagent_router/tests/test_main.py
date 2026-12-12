# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the router entrypoint: replica extraction and the sticky pin.

The three pieces that turn a placement into a pin the KvRouter accepts. Pure dict
functions, no runtime needed.
"""

from __future__ import annotations

from typing import Any, Optional

import pytest

from dynamo.thunderagent_router.__main__ import ThunderAgentRouterHandler
from dynamo.thunderagent_router.program_state import ReplicaKey
from dynamo.thunderagent_router.router import PauseDecision

pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]


def make_handler() -> ThunderAgentRouterHandler:
    """A handler with only the state the tested methods touch."""
    return ThunderAgentRouterHandler(runtime=None, config=None)  # type: ignore[arg-type]


def chunk_with(worker_info: Any) -> dict[str, Any]:
    return {"routing_data": {"worker_id": worker_info}}


@pytest.mark.parametrize(
    "worker_info, expected",
    [
        (
            {
                "decode_worker_id": 7,
                "decode_dp_rank": 3,
                "prefill_worker_id": 9,
                "prefill_dp_rank": 1,
            },
            (7, 3),
        ),
        ({"prefill_worker_id": 9, "prefill_dp_rank": 1}, (9, 1)),
        ({"decode_worker_id": 7, "decode_dp_rank": 0}, (7, 0)),
    ],
    ids=["prefers_decode", "falls_back_to_prefill", "rank_zero_is_a_rank"],
)
def test_extract_replica_takes_both_halves_from_one_phase(worker_info, expected):
    assert make_handler()._extract_replica(chunk_with(worker_info)) == expected


def test_extract_replica_never_pairs_a_decode_worker_with_a_prefill_rank():
    """Per-field fallback would return ``(7, 1)`` here -- a replica that never served
    anything, because ``decode_dp_rank`` is only written when a rank was supplied."""
    worker_info = {
        "decode_worker_id": 7,
        "prefill_worker_id": 9,
        "prefill_dp_rank": 1,
    }

    assert make_handler()._extract_replica(chunk_with(worker_info)) == (9, 1)


@pytest.mark.parametrize(
    "chunk",
    [
        "not a dict",
        {},
        {"routing_data": "not a dict"},
        {"routing_data": {}},
        {"routing_data": {"worker_id": "not a dict"}},
        {"routing_data": {"worker_id": {"decode_worker_id": 7}}},
        {"routing_data": {"worker_id": {"decode_dp_rank": 3}}},
        {"routing_data": {"worker_id": {"decode_worker_id": "7", "decode_dp_rank": 3}}},
    ],
    ids=[
        "not_a_dict",
        "no_routing_data",
        "routing_data_not_a_dict",
        "no_worker_id",
        "worker_id_not_a_dict",
        "worker_without_rank",
        "rank_without_worker",
        "worker_id_not_an_int",
    ],
)
def test_extract_replica_returns_none_on_an_incomplete_payload(chunk):
    """Half an answer is not usable: the caller must leave the program unplaced."""
    assert make_handler()._extract_replica(chunk) is None


class FakeScheduler:
    """Records what the handler asked for and answers with a fixed decision."""

    def __init__(
        self,
        replica_hint: Optional[ReplicaKey],
        *,
        admission_epoch: int = 1,
    ) -> None:
        self._decision = PauseDecision(
            program_id="p1",
            assigned_replica_hint=replica_hint,
            admission_epoch=admission_epoch,
        )
        self.back_fills: list[tuple[Optional[ReplicaKey], int]] = []
        self.completed_requests: list[tuple[str, int, int]] = []

    async def before_request(self, program_id, estimated_prompt_tokens=0):
        return self._decision

    async def assign_worker(self, program_id, replica, *, admission_epoch):
        self.back_fills.append((replica, admission_epoch))
        return replica is not None

    def record_output_tokens(self, program_id, delta_tokens):
        pass

    async def after_request(self, program_id, prompt_tokens, completion_tokens):
        self.completed_requests.append((program_id, prompt_tokens, completion_tokens))


class FakeKvRouter:
    """Captures the outgoing request and replays fixed chunks."""

    def __init__(
        self, chunks: Optional[list[dict[str, Any]]] = None, *, error=None
    ) -> None:
        self.chunks = chunks if chunks is not None else []
        self.error = error
        self.sent: Optional[dict[str, Any]] = None
        self.context: Any = None

    async def generate_from_request(
        self, preprocessed, response_buffer_size=100, context=None
    ):
        self.sent = preprocessed
        self.context = context

        async def stream():
            for chunk in self.chunks:
                yield chunk
            if self.error is not None:
                raise self.error

        return stream()


async def drive(handler: ThunderAgentRouterHandler, context=None) -> None:
    request = {
        "token_ids": [1, 2, 3],
        "agent_context": {"session_id": "p1"},
    }
    async for _ in handler.generate(request, context=context):
        pass


@pytest.mark.asyncio
async def test_a_placed_program_pins_both_backend_id_and_dp_rank():
    """The actual fix for the reported 500: ``resolve_pinned_worker_rank`` rejects a
    ``backend_instance_id`` with no rank once the worker owns more than one."""
    handler = make_handler()
    handler._scheduler = FakeScheduler(replica_hint=(7, 3))  # type: ignore[assignment]
    handler._kv_router = FakeKvRouter()  # type: ignore[assignment]

    context = object()
    await drive(handler, context=context)
    assert handler._kv_router.context is context

    sent = handler._kv_router.sent
    assert sent is not None
    assert sent["routing"] == {
        "backend_instance_id": 7,
        "dp_rank": 3,
    }
    assert handler._stat_unpinned_turns == 0


@pytest.mark.asyncio
async def test_an_unplaced_program_sends_no_pin_and_is_counted():
    """A turn that lost sticky affinity must be visible: without the counter it is
    indistinguishable in the logs from a pinned one."""
    handler = make_handler()
    handler._scheduler = FakeScheduler(replica_hint=None)  # type: ignore[assignment]
    handler._kv_router = FakeKvRouter()  # type: ignore[assignment]

    await drive(handler)

    sent = handler._kv_router.sent
    assert sent is not None
    assert sent["routing"] is None
    assert handler._stat_unpinned_turns == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "agent_context", [{"session_id": "p1"}, None], ids=["program", "passthrough"]
)
async def test_the_upstream_arrival_stamp_reaches_the_kv_router(agent_context):
    """The KvRouter adds its own time to the age the frontend stamped. Without the
    stamp it starts from zero, and a backend that admits by arrival treats the
    request as new."""
    handler = make_handler()
    handler._scheduler = FakeScheduler(replica_hint=(7, 3))  # type: ignore[assignment]
    handler._kv_router = FakeKvRouter()  # type: ignore[assignment]

    request: dict[str, Any] = {
        "token_ids": [1, 2, 3],
        "elapsed_since_arrival_ms": 1500.0,
    }
    if agent_context is not None:
        request["agent_context"] = agent_context
    async for _ in handler.generate(request):
        pass

    sent = handler._kv_router.sent
    assert sent is not None
    assert sent["elapsed_since_arrival_ms"] == 1500.0


def unread_request_fields() -> dict[str, Any]:
    """PreprocessedRequest fields this router never reads, under their wire names
    (``is_probe`` travels as ``_HEALTH_CHECK``). Each call returns new objects, so
    one copy can stay as the expected result."""
    return {
        "multi_modal_data": {"image_url": [{"Url": "https://example.com/cat.png"}]},
        "multi_modal_uuids": {"image_url": ["cat"]},
        "multi_modal_order": [{"modality": "image_url", "index": 0}],
        "mm_routing_info": {
            "routing_token_ids": [1, 2, 3],
            "block_mm_infos": [None],
            "expanded_prompt_len": 3,
        },
        "prompt_embeds": "base64-encoded tensor",
        "encoder_result": {"embeddings": "handle"},
        "media_io_kwargs": {"video": {"num_frames": 8}},
        "image_cache_scope": "tenant-a",
        "mdc_sum": "abc123",
        "kv_hint": {"protocol_version": "0.1", "message_id": "m1", "actions": []},
        "require_reasoning": True,
        "router": {"ttft_target": 200.0},
        "migration_link": {
            "trace_id": "4bf92f3577b34da6a3ce929d0e0e4736",
            "span_id": "00f067aa0ba902b7",
        },
        "_HEALTH_CHECK": True,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "agent_context", [{"session_id": "p1"}, None], ids=["program", "passthrough"]
)
async def test_fields_the_router_does_not_read_reach_the_kv_router(agent_context):
    """The request goes on whole, as in dynamo.router. A fixed field list dropped
    these, so an image request reached the worker without its image."""
    handler = make_handler()
    handler._scheduler = FakeScheduler(replica_hint=(7, 3))  # type: ignore[assignment]
    handler._kv_router = FakeKvRouter()  # type: ignore[assignment]

    # A separate copy, so an in-place change to the request does not change it too.
    expected = unread_request_fields()
    request: dict[str, Any] = {"token_ids": [1, 2, 3], **unread_request_fields()}
    if agent_context is not None:
        request["agent_context"] = agent_context
    async for _ in handler.generate(request):
        pass

    sent = handler._kv_router.sent
    assert sent is not None
    assert [key for key in expected if key not in sent] == []
    assert {key: sent[key] for key in expected} == expected


@pytest.mark.asyncio
async def test_a_legacy_top_level_dp_rank_becomes_a_routing_hint():
    handler = make_handler()
    handler._scheduler = FakeScheduler(replica_hint=None)  # type: ignore[assignment]
    handler._kv_router = FakeKvRouter()  # type: ignore[assignment]

    async for _ in handler.generate({"token_ids": [1, 2, 3], "dp_rank": 2}):
        pass

    sent = handler._kv_router.sent
    assert sent is not None
    assert sent["routing"] == {"dp_rank": 2}


@pytest.mark.asyncio
async def test_an_unplaced_program_back_fills_the_replica_from_the_first_chunk():
    handler = make_handler()
    scheduler = FakeScheduler(replica_hint=None, admission_epoch=4)
    handler._scheduler = scheduler  # type: ignore[assignment]
    handler._kv_router = FakeKvRouter(  # type: ignore[assignment]
        [chunk_with({"decode_worker_id": 7, "decode_dp_rank": 3})]
    )

    await drive(handler)

    assert scheduler.back_fills == [((7, 3), 4)]


@pytest.mark.asyncio
async def test_a_rankless_first_chunk_offers_nothing_to_back_fill():
    """The scheduler is asked to record None rather than a worker without a rank."""
    handler = make_handler()
    scheduler = FakeScheduler(replica_hint=None)
    handler._scheduler = scheduler  # type: ignore[assignment]
    handler._kv_router = FakeKvRouter(  # type: ignore[assignment]
        [chunk_with({"decode_worker_id": 7})]
    )

    await drive(handler)

    assert scheduler.back_fills == [(None, 1)]


@pytest.mark.asyncio
async def test_a_placed_program_does_not_consult_the_first_chunk():
    """Admission already named the replica; the response is not asked to confirm it."""
    handler = make_handler()
    scheduler = FakeScheduler(replica_hint=(7, 3))
    handler._scheduler = scheduler  # type: ignore[assignment]
    handler._kv_router = FakeKvRouter(  # type: ignore[assignment]
        [chunk_with({"decode_worker_id": 9, "decode_dp_rank": 1})]
    )

    await drive(handler)

    assert scheduler.back_fills == []


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["finish", "disconnect", "error"])
async def test_sparse_usage_counts_tokens_until_a_terminal_report(ending):
    handler = make_handler()
    scheduler = FakeScheduler(replica_hint=(7, 0))
    handler._scheduler = scheduler
    chunks = [
        {
            "token_ids": [101],
            "completion_usage": {"prompt_tokens": 3, "completion_tokens": 1},
        },
        {"token_ids": [102, 103]},
    ]
    if ending == "finish":
        chunks.append(
            {
                "token_ids": [104],
                "finish_reason": "stop",
                "completion_usage": {
                    "prompt_tokens": 3,
                    "completion_tokens": 9,
                },
            }
        )
    handler._kv_router = FakeKvRouter(
        chunks,
        error=RuntimeError("engine stream failed") if ending == "error" else None,
    )
    stream = handler.generate(
        {"token_ids": [1, 2, 3], "agent_context": {"session_id": "p1"}}
    )
    await anext(stream)
    await anext(stream)
    if ending == "disconnect":
        await stream.aclose()
    elif ending == "error":
        with pytest.raises(RuntimeError, match="engine stream failed"):
            await anext(stream)
    else:
        assert len([chunk async for chunk in stream]) == 1
    assert scheduler.completed_requests == [("p1", 3, 9 if ending == "finish" else 3)]
