# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for embedding transfer (local, NIXL write, NIXL read, ring buffer)."""

import asyncio
import logging
import time
import zlib
from random import Random, randint
from unittest.mock import AsyncMock, MagicMock

import msgspec
import pytest
import torch

from dynamo import nixl_connect
from dynamo.common.multimodal import embedding_transfer
from dynamo.common.multimodal.embedding_transfer import (
    LocalEmbeddingReceiver,
    LocalEmbeddingSender,
    NixlReadEmbeddingReceiver,
    NixlReadEmbeddingSender,
    NixlTransferRequest,
    NixlWriteEmbeddingReceiver,
    NixlWriteEmbeddingSender,
    RingBuffer,
    TransferRequest,
)

# GPU tier is set per-class/per-test below (gpu_0 for local/ring buffer, gpu_1
# for NIXL which requires CUDA).  Total runtime ~1.6s for gpu_0 subset — no
# need for parallel marker.
pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.integration,
    pytest.mark.multimodal,
]

logger = logging.getLogger(__name__)

EMBEDDING_SIZE = 8 * 1024


async def benchmark(sender, receiver, tensors=None, from_cuda=False):
    if tensors is None:
        tensors = [
            torch.randn(256, EMBEDDING_SIZE, device="cuda" if from_cuda else "cpu")
            for _ in range(30)
        ]

    # warmup
    request, send_future = await sender.send_embeddings(tensors[0])
    tensor_id, response = await receiver.receive_embeddings(request)
    receiver.release_tensor(tensor_id)
    await send_future

    # benchmark
    send_start = time.perf_counter()
    sender_tasks = [
        asyncio.create_task(sender.send_embeddings(tensor, stage_embeddings=True))
        for tensor in tensors
    ]
    requests = await asyncio.gather(*sender_tasks)
    send_end = time.perf_counter()
    logger.info(f"Total send time for 30 tensors: {send_end - send_start:.2f} seconds")
    receive_start = time.perf_counter()
    receive_tasks = [
        asyncio.create_task(receiver.receive_embeddings(request[0]))
        for request in requests
    ]

    responses = await asyncio.gather(*receive_tasks)
    receive_end = time.perf_counter()
    logger.info(
        f"Total receive time for 30 tensors: {receive_end - receive_start:.2f} seconds"
    )
    for tensor, request, response in zip(tensors, requests, responses):
        tensor_id, received_tensor = response
        assert torch.equal(received_tensor, tensor.cpu())
        receiver.release_tensor(tensor_id)
        await request[1]


async def correctness(sender, receiver, tensors=None):
    if tensors is None:
        tensors = [torch.randn(256, 8 * 1024) for _ in range(3)]
    sender_tasks = [
        asyncio.create_task(sender.send_embeddings(tensor)) for tensor in tensors
    ]
    requests = await asyncio.gather(*sender_tasks)
    for idx, request in enumerate(requests):
        tensor_id, received_tensor = await receiver.receive_embeddings(request[0])
        assert torch.equal(received_tensor, tensors[idx])
        receiver.release_tensor(tensor_id)
        await request[1]


class TestLocalEmbeddingTransfer:
    @pytest.mark.asyncio
    @pytest.mark.gpu_0  # Echo tensor worker is CPU-only (no GPU required)
    async def test_correctness(self):
        sender = LocalEmbeddingSender()
        receiver = LocalEmbeddingReceiver()
        await correctness(sender, receiver)

    @pytest.mark.asyncio
    @pytest.mark.gpu_0  # Echo tensor worker is CPU-only (no GPU required)
    async def test_benchmark(self):
        sender = LocalEmbeddingSender()
        receiver = LocalEmbeddingReceiver()
        await benchmark(sender, receiver)

    @pytest.mark.asyncio
    @pytest.mark.gpu_1
    async def test_gpu_benchmark(self):
        sender = LocalEmbeddingSender()
        receiver = LocalEmbeddingReceiver()
        await benchmark(sender, receiver, from_cuda=True)


@pytest.mark.asyncio
@pytest.mark.gpu_1  # NIXL init requires proper CUDA environment
class TestNixlWriteEmbeddingTransfer:
    async def test_correctness(self):
        sender = NixlWriteEmbeddingSender()
        receiver = NixlWriteEmbeddingReceiver()

        await correctness(sender, receiver)

    async def test_benchmark(self):
        sender = NixlWriteEmbeddingSender()
        receiver = NixlWriteEmbeddingReceiver()

        await benchmark(sender, receiver)

    async def test_gpu_benchmark(self):
        sender = NixlWriteEmbeddingSender()
        receiver = NixlWriteEmbeddingReceiver()

        await benchmark(sender, receiver, from_cuda=True)


@pytest.mark.asyncio
@pytest.mark.gpu_1  # NIXL init requires proper CUDA environment
class TestNixlReadEmbeddingTransfer:
    async def test_correctness(self):
        sender = NixlReadEmbeddingSender()
        receiver = NixlReadEmbeddingReceiver()
        await correctness(sender, receiver)

    async def test_benchmark(self):
        sender = NixlReadEmbeddingSender()
        receiver = NixlReadEmbeddingReceiver(embedding_hidden_size=EMBEDDING_SIZE)
        await benchmark(sender, receiver)

    async def test_gpu_benchmark(self):
        sender = NixlReadEmbeddingSender()
        receiver = NixlReadEmbeddingReceiver(embedding_hidden_size=EMBEDDING_SIZE)
        await benchmark(sender, receiver, from_cuda=True)


@pytest.mark.gpu_0  # Native NIXL agent is mocked; buffers are CPU tensors
class TestNixlReadEmbeddingReceiverPreparation:
    @pytest.fixture
    def receiver(self, monkeypatch):
        # Real receiver with a one-descriptor pool of registered CPU buffers.
        # Only native NIXL agent calls are mocked.
        native = MagicMock()
        native.register_memory.side_effect = lambda *_: object()
        # A read that slips past validation fails instead of polling forever.
        native.check_xfer_state.return_value = "ERR"
        api = MagicMock()
        api.nixl_agent.return_value = native
        monkeypatch.setattr(nixl_connect, "nixl_api", api)
        receiver = NixlReadEmbeddingReceiver(
            embedding_hidden_size=16, max_item_mm_token=1, max_items=1
        )
        descriptor = receiver.warmedup_descriptors.get_nowait()
        receiver.warmedup_descriptors.put(descriptor)
        receiver.connector.begin_read = AsyncMock(wraps=receiver.connector.begin_read)
        try:
            yield receiver, descriptor, native
        finally:
            if descriptor._connection is not None:
                descriptor.deregister_with_connector(descriptor._connection)

    @staticmethod
    def request(shape=(2, 2), size=16):
        return TransferRequest(
            embeddings_shape=list(shape),
            embedding_dtype_str="torch.float32",
            serialized_request={
                "descriptors": [{"ptr": 1, "size": size, "device": "cpu"}],
                "operation_kind": nixl_connect.OperationKind.READ.value,
                "notification_key": "embedding-0",
                "nixl_metadata": zlib.compress(b"mock-agent").hex(),
            },
        )

    @staticmethod
    def assert_pool_preserved(receiver, descriptor, native, original_size):
        assert receiver.warmedup_descriptors.qsize() == 1
        pooled = receiver.warmedup_descriptors.get_nowait()
        receiver.warmedup_descriptors.put(pooled)
        assert pooled is descriptor
        assert descriptor._data_size == original_size
        assert receiver.inuse_descriptors == {}
        receiver.connector.begin_read.assert_not_called()
        native.initialize_xfer.assert_not_called()
        native.add_remote_agent.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "invalid_field, invalid_value, error",
        [
            ("operation_kind", nixl_connect.OperationKind.WRITE.value, "kind READ"),
            ("operation_kind", None, "kind READ"),
            ("descriptors", [], "at least one"),
            (
                "descriptors",
                [{"ptr": 1, "size": 8}, {"ptr": 2, "size": 8}],
                "exactly one",
            ),
            ("descriptors", [{"ptr": 1, "size": 32}], "same size"),
            ("descriptors", [{"size": 16}], "cannot be zero"),
            ("notification_key", "", "notification_key"),
            ("nixl_metadata", "", "cannot be empty"),
            ("nixl_metadata", "not-hex", "fromhex"),
            ("nixl_metadata", "00", "decompress"),
            ("nixl_metadata", zlib.compress(b"").hex(), "Decoded NIXL agent"),
        ],
        ids=[
            "write",
            "missing-kind",
            "empty-descriptors",
            "multiple-descriptors",
            "size-mismatch",
            "missing-pointer",
            "empty-notification",
            "empty-agent",
            "invalid-hex",
            "invalid-compression",
            "empty-decoded-agent",
        ],
    )
    async def test_invalid_read_metadata_does_not_borrow_buffer(
        self, receiver, invalid_field, invalid_value, error
    ):
        receiver, descriptor, native = receiver
        original_size = descriptor._data_size
        request = self.request()
        if invalid_value is None:
            request.serialized_request.pop(invalid_field)
        else:
            request.serialized_request[invalid_field] = invalid_value
        # These all pass schema validation but cannot start a matching READ.
        nixl_connect.RdmaMetadata.model_validate(request.serialized_request)
        with pytest.raises((ValueError, zlib.error), match=error):
            await receiver.receive_embeddings(request)
        self.assert_pool_preserved(receiver, descriptor, native, original_size)

    @pytest.mark.asyncio
    async def test_oversized_request_returns_borrowed_buffer(self, receiver):
        receiver, descriptor, native = receiver
        original_size = descriptor._data_size
        # Valid READ metadata, but larger than the 16-byte pooled buffer, so
        # building the view fails after the descriptor has been borrowed.
        with pytest.raises(RuntimeError):
            await receiver.receive_embeddings(self.request(shape=(4, 2), size=32))
        self.assert_pool_preserved(receiver, descriptor, native, original_size)

    @pytest.mark.asyncio
    async def test_failed_read_keeps_buffer_out_of_pool(self, receiver):
        receiver, descriptor, _ = receiver
        # Once a read has been created, NIXL may still write into the buffer,
        # so it must not be recycled even if the read fails.
        read_op = MagicMock()
        read_op.wait_for_completion = AsyncMock(side_effect=RuntimeError("failed"))
        receiver.connector.begin_read = AsyncMock(return_value=read_op)
        with pytest.raises(RuntimeError, match="failed"):
            await receiver.receive_embeddings(self.request())
        receiver.connector.begin_read.assert_awaited_once()
        assert receiver.connector.begin_read.await_args.args[1] is descriptor
        assert receiver.warmedup_descriptors.qsize() == 0
        assert receiver.inuse_descriptors == {}


@pytest.mark.gpu_0  # Echo tensor worker is CPU-only (no GPU required)
class TestRingBuffer:
    def test_does_not_wrap_twice_over_live_buffers(self):
        ring_buffer = RingBuffer(16)
        first, _ = ring_buffer.get_buffer(12)
        tail, tail_tensor = ring_buffer.get_buffer(2)
        tail_tensor.fill_(2)
        ring_buffer.release_buffer(first)
        head, head_tensor = ring_buffer.get_buffer(10)
        head_tensor.fill_(3)

        # Only [10, 12) is available before the oldest live tail allocation.
        # Wrapping again would reuse [0, 8), which belongs to head_tensor.
        rejected, tensor = ring_buffer.get_buffer(8)
        assert rejected is None
        assert tensor is None
        assert tail_tensor.tolist() == [2] * 2
        assert head_tensor.tolist() == [3] * 10

        gap, gap_tensor = ring_buffer.get_buffer(2)
        assert gap is not None
        assert gap_tensor.storage_offset() == 10
        gap_tensor.fill_(4)
        assert head_tensor.tolist() == [3] * 10
        assert tail_tensor.tolist() == [2] * 2

        for buffer_id in (tail, gap, head):
            ring_buffer.release_buffer(buffer_id)
        full, tensor = ring_buffer.get_buffer(16)
        assert full is not None
        assert tensor.numel() == 16
        ring_buffer.release_buffer(full)

    def test_variable_size_allocations_do_not_overlap_live_views(self):
        rng = Random(0)
        ring_buffer = RingBuffer(32)
        live = {}
        for _ in range(500):
            if live and rng.random() < 0.4:
                buffer_id = rng.choice(list(live))
                ring_buffer.release_buffer(buffer_id)
                del live[buffer_id]
            else:
                buffer_id, tensor = ring_buffer.get_buffer(rng.randint(1, 32))
                if buffer_id is None:
                    assert tensor is None
                    continue
                tensor.fill_(buffer_id % 127)
                live[buffer_id] = tensor
                intervals = sorted(
                    (view.storage_offset(), view.storage_offset() + view.numel())
                    for view in live.values()
                )
                assert all(
                    left[1] <= right[0] for left, right in zip(intervals, intervals[1:])
                )
                for live_id, view in live.items():
                    assert view.tolist() == [live_id % 127] * view.numel()
        for buffer_id in live:
            ring_buffer.release_buffer(buffer_id)
        buffer_id, tensor = ring_buffer.get_buffer(32)
        assert buffer_id is not None
        assert tensor.numel() == 32
        ring_buffer.release_buffer(buffer_id)

    def test_simple(self):
        buffer_size = 128
        ring_buffer = RingBuffer(buffer_size)
        # Fill buffer for debugging
        for idx in range(buffer_size):
            ring_buffer.buffer_tensor[idx] = idx

        for byte_size in [32, 64, 128]:
            id, tensor = ring_buffer.get_buffer(byte_size)
            assert id is not None, f"Failed to get buffer for size {byte_size}"
            assert tensor is not None, f"Failed to get tensor for size {byte_size}"
            assert (
                tensor.nbytes == byte_size
            ), f"Expected buffer of size {byte_size}, got {tensor.nbytes}"

            ring_buffer.release_buffer(id)
        # Test allocation that exceeds buffer size
        id, tensor = ring_buffer.get_buffer(buffer_size + 1)
        assert id is None, "Expected None when requesting buffer larger than capacity"
        assert (
            tensor is None
        ), "Expected None when requesting buffer larger than capacity"

    def test_release(self):
        buffer_size = 128
        ring_buffer = RingBuffer(buffer_size)
        # Fill buffer for debugging
        for idx in range(buffer_size):
            ring_buffer.buffer_tensor[idx] = idx

        allocated_ids = []
        for byte_size in [32, 32, 64]:
            id, tensor = ring_buffer.get_buffer(byte_size)
            assert id is not None, f"Failed to get buffer for size {byte_size}"
            assert tensor is not None, f"Failed to get tensor for size {byte_size}"
            assert (
                tensor.nbytes == byte_size
            ), f"Expected buffer of size {byte_size}, got {tensor.nbytes}"
            allocated_ids.append(id)

        # Release buffers except the first one, ring buffer will not actually reuse the released space
        # until the oldest allocated buffer is released, to maintain a simple implementation.
        # |-32-|*32*|*64*| (released but not claimed space marked with *)
        # | id1|    |    |
        for id in allocated_ids[1:2]:
            ring_buffer.release_buffer(id)

        failed_id, failed_tensor = ring_buffer.get_buffer(64)
        assert (
            failed_id is None
        ), "Expected None when requesting buffer larger than remaining capacity"
        assert (
            failed_tensor is None
        ), "Expected None when requesting buffer larger than remaining capacity"

        # Release the first allocated buffer to make sure the ring buffer can reuse the released space.
        ring_buffer.release_buffer(allocated_ids[0])

        # Now we should be able to allocate a buffer of size 64 again
        id, tensor = ring_buffer.get_buffer(64)
        assert id is not None, "Failed to get buffer after releasing space"
        assert tensor is not None, "Failed to get tensor after releasing space"
        assert tensor.nbytes == 64, f"Expected buffer of size 64, got {tensor.nbytes}"

    def test_wrap_around(self):
        buffer_size = 128
        ring_buffer = RingBuffer(buffer_size)
        # Fill buffer for debugging
        for idx in range(buffer_size):
            ring_buffer.buffer_tensor[idx] = idx

        # 32 bytes remaining after allocating 96 bytes, so this should succeed
        # |-32-|-32-|-32-| 32 |
        # | id1| id2| id3|    |
        allocated_id1, tensor1 = ring_buffer.get_buffer(32)
        allocated_id2, tensor2 = ring_buffer.get_buffer(32)
        allocated_id3, tensor3 = ring_buffer.get_buffer(32)
        assert (
            allocated_id1 is not None
            and allocated_id2 is not None
            and allocated_id3 is not None
        ), "Failed to allocate initial buffers"
        assert (
            tensor1.nbytes == 32 and tensor2.nbytes == 32 and tensor3.nbytes == 32
        ), "Expected buffers of size 32"

        # Out of space
        failed_allocation_id, failed_allocation_tensor = ring_buffer.get_buffer(64)
        assert (
            failed_allocation_id is None
        ), "Expected None when requesting buffer larger than remaining capacity"
        assert (
            failed_allocation_tensor is None
        ), "Expected None when requesting buffer larger than remaining capacity"

        # Release the first buffer to create free space at the beginning,
        # but the 64 bytes allocation will fail as we don't allocate
        # | 32 |-32-|-32-| 32 |
        # |    | id2| id3|    |
        ring_buffer.release_buffer(allocated_id1)

        # small allocation okay, and should occupy part of the last 32 bytes
        # | 32 |-32-|-32-|-16-| 16 |
        # |    | id2| id3| id4|    |
        allocated_id4, tensor4 = ring_buffer.get_buffer(16)
        assert (
            allocated_id4 is not None
        ), "Failed to allocate buffer after releasing space"
        assert tensor4.nbytes == 16, f"Expected buffer of size 16, got {tensor4.nbytes}"

        # Make room for large allocation
        # Implementation detail: after wrap around, the tailing free space is marked allocated
        # |-64-|-32-|-16-|*16*|
        # | id5| id3| id4|    |
        ring_buffer.release_buffer(allocated_id2)
        allocated_id5, tensor5 = ring_buffer.get_buffer(64)
        assert (
            allocated_id5 is not None
        ), "Failed to allocate buffer after releasing space"
        assert tensor5.nbytes == 64, f"Expected buffer of size 64, got {tensor5.nbytes}"

        failed_allocation_id, failed_allocation_tensor = ring_buffer.get_buffer(8)
        assert (
            failed_allocation_id is None
        ), "Expected None when requesting buffer larger than remaining capacity"
        assert (
            failed_allocation_tensor is None
        ), "Expected None when requesting buffer larger than remaining capacity"

        # Release all and make sure we have full capacity again
        ring_buffer.release_buffer(allocated_id3)
        ring_buffer.release_buffer(allocated_id4)
        ring_buffer.release_buffer(allocated_id5)
        print(ring_buffer)
        allocated_id6, tensor6 = ring_buffer.get_buffer(buffer_size)
        assert (
            allocated_id6 is not None
        ), "Failed to allocate buffer for full capacity after releasing all buffers"
        assert (
            tensor6.nbytes == buffer_size
        ), f"Expected buffer of size {buffer_size}, got {tensor6.nbytes}"

    def test_looping(self):
        buffer_size = 64 * 3
        ring_buffer = RingBuffer(buffer_size)
        # Fill buffer for debugging
        for idx in range(buffer_size):
            ring_buffer.buffer_tensor[idx] = idx % 128  # int8 max value

        allocated_batches: list[int] = []
        for _ in range(10):
            # On each batch, allocate buffers with total size of 64, afterwards
            # release previous batch if any.
            # Implementation detail: Each batch takes 1/3 of the buffer to avoid not enough
            # space with possible waste of tailing free space after wrap around.
            current_batch_ids: list[int] = []
            allocated_bytes = 0
            while allocated_bytes < 64:
                new_byte_size = min(randint(8, 64), 64 - allocated_bytes)
                allocated_id, tensor = ring_buffer.get_buffer(new_byte_size)
                assert (
                    allocated_id is not None
                ), "Failed to allocate buffer in looping test"
                assert (
                    tensor.nbytes == new_byte_size
                ), f"Expected buffer of size {new_byte_size} in looping test"
                allocated_bytes += new_byte_size
                current_batch_ids.append(allocated_id)
            # Release previous batch
            for allocated_id in allocated_batches:
                ring_buffer.release_buffer(allocated_id)
            allocated_batches = current_batch_ids


class _FakeNixlAgent:
    """Minimal fake NIXL agent for CPU unit tests of NixlWriteEmbeddingSender."""

    def __init__(
        self,
        terminal_state: str = "DONE",
        fail_transfer_on_call: int | None = None,
        check_state_by_handle: dict[str, str] | None = None,
        fail_release_counts: dict[str, int] | None = None,
        fail_deregister_counts: dict[str, int] | None = None,
    ):
        self.terminal_state = terminal_state
        self.fail_transfer_on_call = fail_transfer_on_call
        self.check_state_by_handle = check_state_by_handle or {}
        self.fail_release_counts = fail_release_counts or {}
        self.fail_deregister_counts = fail_deregister_counts or {}
        self.fail_get_xfer_descs = False
        self.get_xfer_descs_error: Exception | None = None
        self.next_reg_id = 1
        self.next_handle_id = 1
        self.init_calls = 0
        self.transfer_calls = 0
        self.deregister_calls: dict[str, int] = {}
        self.registered = []
        self.deregistered = []
        self.released_handles = []
        self.pending_notifs = {}

    def get_agent_metadata(self):
        return b"sender-metadata"

    def add_remote_agent(self, metadata):
        return "receiver-agent"

    def register_memory(self, tensor):
        reg_desc = f"reg-{self.next_reg_id}"
        self.next_reg_id += 1
        self.registered.append(reg_desc)
        return reg_desc

    def deregister_memory(self, reg_desc):
        self.deregister_calls[reg_desc] = self.deregister_calls.get(reg_desc, 0) + 1
        remaining = self.fail_deregister_counts.get(reg_desc, 0)
        if remaining > 0:
            self.fail_deregister_counts[reg_desc] = remaining - 1
            raise RuntimeError("mock deregister_memory failure")
        self.deregistered.append(reg_desc)

    def get_xfer_descs(self, arg, mem_type=None):
        if self.get_xfer_descs_error is not None:
            raise self.get_xfer_descs_error
        if self.fail_get_xfer_descs:
            raise RuntimeError("mock get_xfer_descs failure")
        return ("desc", arg, mem_type)

    def get_new_notifs(self):
        notifs = self.pending_notifs
        self.pending_notifs = {}
        return notifs

    def initialize_xfer(
        self, op, source_desc, target_desc, remote_agent_id, done_signal
    ):
        self.init_calls += 1
        handle = f"handle-{self.next_handle_id}"
        self.next_handle_id += 1
        return handle

    def transfer(self, xfer_handle, done_signal):
        self.transfer_calls += 1
        if (
            self.fail_transfer_on_call is not None
            and self.transfer_calls == self.fail_transfer_on_call
        ):
            raise RuntimeError("mock transfer submission failure")

    def check_xfer_state(self, xfer_handle):
        assert (
            xfer_handle not in self.released_handles
        ), f"Polled already-released handle {xfer_handle}"
        return self.check_state_by_handle.get(xfer_handle, self.terminal_state)

    def release_xfer_handle(self, xfer_handle):
        remaining = self.fail_release_counts.get(xfer_handle, 0)
        if remaining > 0:
            self.fail_release_counts[xfer_handle] = remaining - 1
            raise RuntimeError("mock release_xfer_handle refused")
        self.released_handles.append(xfer_handle)


def _decode_tensor_id(request: TransferRequest) -> int:
    return NixlTransferRequest.model_validate_json(request.serialized_request).tensor_id


def _encode_handshake(tensor_id: int, byte_size: int, write_done_id: int) -> bytes:
    return msgspec.msgpack.encode(
        (
            tensor_id,
            (0x1000 + tensor_id * 0x100, byte_size, 0, "cpu"),
            write_done_id,
            b"receiver-metadata",
        )
    )


class TestNixlWriteSenderHandleAndRegistrationCleanup:
    """CPU unit tests for NIXL WRITE sender xfer handle release and rollback."""

    def _create_sender(
        self, monkeypatch, agent: _FakeNixlAgent
    ) -> NixlWriteEmbeddingSender:
        monkeypatch.setattr(
            "dynamo.common.multimodal.embedding_transfer._load_nixl_api",
            lambda: (lambda *args, **kwargs: agent, lambda **kwargs: object()),
        )
        return NixlWriteEmbeddingSender()

    @pytest.mark.asyncio
    @pytest.mark.gpu_0
    @pytest.mark.parametrize("terminal_state", ["DONE", "ERR"])
    async def test_releases_xfer_handle_on_completion(
        self, monkeypatch, terminal_state
    ):
        agent = _FakeNixlAgent(terminal_state=terminal_state)
        sender = self._create_sender(monkeypatch, agent)
        try:
            tensor = torch.ones((2, 4), dtype=torch.float32)
            req, fut = await sender.send_embeddings(tensor, stage_embeddings=True)
            tensor_id = _decode_tensor_id(req)
            agent.pending_notifs = {
                "receiver-1": [_encode_handshake(tensor_id, tensor.nbytes, 1)]
            }

            await asyncio.wait_for(fut, timeout=2.0)

            assert agent.released_handles == ["handle-1"]
            assert agent.deregistered == ["reg-1"]
            assert sender.registered_descs == {}
            assert sender.transfer_tracker == {}
        finally:
            sender._state_update_task.cancel()
            await asyncio.gather(sender._state_update_task, return_exceptions=True)

    @pytest.mark.asyncio
    @pytest.mark.gpu_0
    async def test_transfer_submission_error_releases_handle_and_continues_batch(
        self, monkeypatch
    ):
        agent = _FakeNixlAgent(terminal_state="DONE", fail_transfer_on_call=1)
        sender = self._create_sender(monkeypatch, agent)
        try:
            tensor_0 = torch.ones((2, 4), dtype=torch.float32)
            tensor_1 = torch.full((2, 4), 2.0, dtype=torch.float32)
            req_0, fut_0 = await sender.send_embeddings(tensor_0, stage_embeddings=True)
            req_1, fut_1 = await sender.send_embeddings(tensor_1, stage_embeddings=True)

            agent.pending_notifs = {
                "receiver-1": [
                    _encode_handshake(_decode_tensor_id(req_0), tensor_0.nbytes, 1),
                    _encode_handshake(_decode_tensor_id(req_1), tensor_1.nbytes, 2),
                ]
            }

            await asyncio.wait_for(asyncio.gather(fut_0, fut_1), timeout=2.0)

            assert agent.released_handles == ["handle-1", "handle-2"]
            assert set(agent.deregistered) == {"reg-1", "reg-2"}
            assert sender.registered_descs == {}
            assert sender.transfer_tracker == {}
            assert not sender._state_update_task.done()
        finally:
            sender._state_update_task.cancel()
            await asyncio.gather(sender._state_update_task, return_exceptions=True)

    @pytest.mark.asyncio
    @pytest.mark.gpu_0
    async def test_send_embeddings_rolls_back_registration_on_get_xfer_descs_failure(
        self, monkeypatch
    ):
        agent = _FakeNixlAgent()
        sender = self._create_sender(monkeypatch, agent)
        try:
            isolated_tensor = torch.ones((2, 4), dtype=torch.float32)
            agent.fail_get_xfer_descs = True
            with pytest.raises(RuntimeError, match="mock get_xfer_descs failure"):
                await sender.send_embeddings(isolated_tensor, stage_embeddings=False)

            assert agent.registered == ["reg-1"]
            assert agent.deregistered == ["reg-1"]
            assert sender.registered_descs == {}
            assert sender.transfer_tracker == {}
            assert sender.transfer_queue.empty()

            # Shared tensor with an active transfer should preserve refcount=1
            agent.fail_get_xfer_descs = False
            shared_tensor = torch.zeros((2, 4), dtype=torch.float32)
            req_active, _ = await sender.send_embeddings(
                shared_tensor, stage_embeddings=True
            )
            desc_key = (shared_tensor.data_ptr(), shared_tensor.get_device())
            assert sender.registered_descs[desc_key][1] == 1

            agent.fail_get_xfer_descs = True
            with pytest.raises(RuntimeError, match="mock get_xfer_descs failure"):
                await sender.send_embeddings(shared_tensor, stage_embeddings=True)

            assert sender.registered_descs[desc_key][1] == 1
            assert agent.registered == ["reg-1", "reg-2"]
            assert agent.deregistered == ["reg-1"]
            assert list(sender.transfer_tracker.keys()) == [
                _decode_tensor_id(req_active)
            ]
        finally:
            sender._state_update_task.cancel()
            await asyncio.gather(sender._state_update_task, return_exceptions=True)

    @pytest.mark.asyncio
    @pytest.mark.gpu_0
    async def test_transfer_submission_error_keeps_buffer_alive_until_release_succeeds(
        self, monkeypatch
    ):
        agent = _FakeNixlAgent(
            terminal_state="DONE",
            fail_transfer_on_call=1,
            fail_release_counts={"handle-1": 1},
            check_state_by_handle={"handle-1": "PROC", "handle-2": "DONE"},
        )
        sender = self._create_sender(monkeypatch, agent)
        try:
            tensor_0 = torch.ones((2, 4), dtype=torch.float32)
            tensor_1 = torch.full((2, 4), 2.0, dtype=torch.float32)
            req_0, fut_0 = await sender.send_embeddings(tensor_0, stage_embeddings=True)
            req_1, fut_1 = await sender.send_embeddings(tensor_1, stage_embeddings=True)
            tensor_id_0 = _decode_tensor_id(req_0)
            tensor_id_1 = _decode_tensor_id(req_1)

            agent.pending_notifs = {
                "receiver-1": [
                    _encode_handshake(tensor_id_0, tensor_0.nbytes, 1),
                    _encode_handshake(tensor_id_1, tensor_1.nbytes, 2),
                ]
            }

            await asyncio.wait_for(fut_1, timeout=2.0)

            assert not fut_0.done()
            assert "reg-1" not in agent.deregistered
            assert tensor_id_0 in sender.transfer_tracker
            assert agent.released_handles == ["handle-2"]

            agent.check_state_by_handle["handle-1"] = "DONE"
            await asyncio.wait_for(fut_0, timeout=2.0)

            assert set(agent.released_handles) == {"handle-1", "handle-2"}
            assert set(agent.deregistered) == {"reg-1", "reg-2"}
            assert sender.registered_descs == {}
            assert sender.transfer_tracker == {}
        finally:
            sender._state_update_task.cancel()
            await asyncio.gather(sender._state_update_task, return_exceptions=True)

    @pytest.mark.asyncio
    @pytest.mark.gpu_0
    async def test_released_handle_not_polled_again_when_deregister_fails_then_recovers(
        self, monkeypatch
    ):
        agent = _FakeNixlAgent(
            terminal_state="DONE",
            fail_deregister_counts={"reg-1": 1},
        )
        sender = self._create_sender(monkeypatch, agent)
        try:
            tensor = torch.ones((2, 4), dtype=torch.float32)
            req, fut = await sender.send_embeddings(tensor, stage_embeddings=True)
            tensor_id = _decode_tensor_id(req)
            agent.pending_notifs = {
                "receiver-1": [_encode_handshake(tensor_id, tensor.nbytes, 1)]
            }

            await asyncio.wait_for(fut, timeout=2.0)

            assert agent.released_handles == ["handle-1"]
            assert agent.deregistered == ["reg-1"]
            assert sender.registered_descs == {}
            assert sender.transfer_tracker == {}
        finally:
            sender._state_update_task.cancel()
            await asyncio.gather(sender._state_update_task, return_exceptions=True)

    @pytest.mark.asyncio
    @pytest.mark.gpu_0
    async def test_send_embeddings_rollback_deregister_failure_preserves_original_error_and_retries(
        self, monkeypatch
    ):
        agent = _FakeNixlAgent(fail_deregister_counts={"reg-1": 1})
        sender = self._create_sender(monkeypatch, agent)
        sender._cleanup_retry_initial_backoff = 0.02
        try:
            tensor = torch.ones((2, 4), dtype=torch.float32)
            agent.get_xfer_descs_error = ValueError("mock descriptor error")
            with pytest.raises(ValueError, match="mock descriptor error"):
                await sender.send_embeddings(tensor, stage_embeddings=True)

            # Entry must already be removed from reusable lookup so no 0-count leak persists.
            assert sender.registered_descs == {}
            assert agent.deregistered == []

            # A subsequent tensor registers cleanly while failed reg-1 is retried asynchronously.
            agent.get_xfer_descs_error = None
            tensor_next = torch.full((2, 4), 2.0, dtype=torch.float32)
            req_next, fut_next = await sender.send_embeddings(
                tensor_next, stage_embeddings=True
            )
            agent.pending_notifs = {
                "receiver-1": [
                    _encode_handshake(
                        _decode_tensor_id(req_next), tensor_next.nbytes, 1
                    )
                ]
            }
            await asyncio.wait_for(fut_next, timeout=2.0)

            deadline = time.perf_counter() + 1.0
            while "reg-1" not in agent.deregistered and time.perf_counter() < deadline:
                await asyncio.sleep(0.01)

            assert set(agent.deregistered) == {"reg-1", "reg-2"}
            assert sender._pending_deregistrations == {}
            assert sender.registered_descs == {}
        finally:
            sender._state_update_task.cancel()
            await asyncio.gather(sender._state_update_task, return_exceptions=True)

    @pytest.mark.asyncio
    @pytest.mark.gpu_0
    async def test_send_embeddings_blocks_same_buffer_until_deferred_deregister_succeeds(
        self, monkeypatch
    ):
        agent = _FakeNixlAgent(
            terminal_state="DONE",
            fail_deregister_counts={"reg-1": 10},
        )
        sender = self._create_sender(monkeypatch, agent)
        try:
            tensor = torch.ones((2, 4), dtype=torch.float32)
            desc_key = (tensor.data_ptr(), tensor.get_device())
            agent.get_xfer_descs_error = ValueError("mock descriptor error")
            with pytest.raises(ValueError, match="mock descriptor error"):
                await sender.send_embeddings(tensor, stage_embeddings=True)

            assert sender.registered_descs == {}
            assert desc_key in sender._pending_deregistrations
            assert agent.registered == ["reg-1"]
            assert agent.deregistered == []

            # Retrying the same buffer while deferred deregistration still fails
            # must reject re-registration instead of colliding with pending cleanup.
            agent.get_xfer_descs_error = None
            with pytest.raises(
                RuntimeError, match="deferred deregistration is still pending"
            ):
                await sender.send_embeddings(tensor, stage_embeddings=True)

            assert agent.registered == ["reg-1"]
            assert agent.deregistered == []
            assert desc_key in sender._pending_deregistrations
            assert sender.registered_descs == {}

            # Once deferred deregistration succeeds, retrying the same buffer
            # immediately drains the pending cleanup and completes cleanly.
            agent.fail_deregister_counts["reg-1"] = 0
            req, fut = await sender.send_embeddings(tensor, stage_embeddings=True)
            assert agent.deregistered == ["reg-1"]
            assert agent.registered == ["reg-1", "reg-2"]
            assert sender._pending_deregistrations == {}

            agent.pending_notifs = {
                "receiver-1": [
                    _encode_handshake(_decode_tensor_id(req), tensor.nbytes, 1)
                ]
            }
            await asyncio.wait_for(fut, timeout=2.0)

            assert set(agent.deregistered) == {"reg-1", "reg-2"}
            assert sender._pending_deregistrations == {}
            assert sender.registered_descs == {}
            assert sender.transfer_tracker == {}
        finally:
            sender._state_update_task.cancel()
            await asyncio.gather(sender._state_update_task, return_exceptions=True)

    @pytest.mark.asyncio
    @pytest.mark.gpu_0
    async def test_failed_cleanup_backs_off_and_rate_limits_warnings(
        self, monkeypatch, caplog
    ):
        real_perf_counter = time.perf_counter
        now = [0.0]

        class _FakeTime:
            def perf_counter(self) -> float:
                return now[0]

            def __getattr__(self, name: str):
                return getattr(time, name)

        async def wait_until(pred, timeout: float = 1.0) -> None:
            deadline = real_perf_counter() + timeout
            while not pred():
                assert real_perf_counter() < deadline, "Timed out waiting for condition"
                await asyncio.sleep(0.005)

        monkeypatch.setattr(embedding_transfer, "time", _FakeTime())
        agent = _FakeNixlAgent(
            terminal_state="DONE",
            fail_deregister_counts={"reg-1": 100},
        )
        sender = self._create_sender(monkeypatch, agent)
        sender._cleanup_retry_initial_backoff = 0.05
        sender._cleanup_retry_max_backoff = 0.2
        sender._cleanup_warn_interval = 10.0
        try:
            with caplog.at_level(
                logging.WARNING, logger="dynamo.common.multimodal.embedding_transfer"
            ):
                tensor_0 = torch.ones((2, 4), dtype=torch.float32)
                req_0, _ = await sender.send_embeddings(tensor_0, stage_embeddings=True)
                agent.pending_notifs = {
                    "receiver-1": [
                        _encode_handshake(_decode_tensor_id(req_0), tensor_0.nbytes, 1)
                    ]
                }
                await wait_until(lambda: agent.deregister_calls.get("reg-1", 0) == 1)

                def dereg_warnings():
                    return [
                        rec
                        for rec in caplog.records
                        if "Failed to deregister NIXL memory" in rec.message
                    ]

                assert len(dereg_warnings()) == 1

                # Healthy writes must still finish quickly while failing reg-1 backs off.
                now[0] = 0.04
                tensor_1 = torch.full((2, 4), 2.0, dtype=torch.float32)
                req_1, fut_1 = await sender.send_embeddings(
                    tensor_1, stage_embeddings=True
                )
                agent.pending_notifs = {
                    "receiver-1": [
                        _encode_handshake(_decode_tensor_id(req_1), tensor_1.nbytes, 2)
                    ]
                }
                await asyncio.wait_for(fut_1, timeout=1.0)
                assert agent.deregister_calls.get("reg-1", 0) == 1
                assert set(agent.released_handles) == {"handle-1", "handle-2"}
                assert agent.deregistered == ["reg-2"]

                # First retry due at 0.05 (sets next deadline to 0.15).
                now[0] = 0.05
                await wait_until(lambda: agent.deregister_calls.get("reg-1", 0) == 2)

                # Must not retry before 0.15.
                now[0] = 0.14
                await asyncio.sleep(0.02)
                assert agent.deregister_calls.get("reg-1", 0) == 2

                # Second retry due at 0.05 + 0.10 (~0.15; nudge past float rounding), still rate-limited.
                now[0] = 0.16
                await wait_until(lambda: agent.deregister_calls.get("reg-1", 0) == 3)
                assert len(dereg_warnings()) == 1

                # Warning rate-limit window elapses at 10.0; retry fires and logs second warning.
                now[0] = 10.5
                await wait_until(lambda: agent.deregister_calls.get("reg-1", 0) == 4)
                assert len(dereg_warnings()) == 2

                agent.fail_deregister_counts["reg-1"] = 0
                now[0] = 10.75
                await wait_until(lambda: "reg-1" in agent.deregistered)

            assert set(agent.deregistered) == {"reg-1", "reg-2"}
            assert sender.registered_descs == {}
            assert sender.transfer_tracker == {}
        finally:
            sender._state_update_task.cancel()
            await asyncio.gather(sender._state_update_task, return_exceptions=True)
