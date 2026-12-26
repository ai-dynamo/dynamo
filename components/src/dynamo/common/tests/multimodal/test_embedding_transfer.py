# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for embedding transfer (local, NIXL write, NIXL read, ring buffer)."""

import asyncio
import logging
import time
import zlib
from random import Random, randint
from unittest.mock import AsyncMock, MagicMock

import pytest
import torch

from dynamo import nixl_connect
from dynamo.common.multimodal.embedding_transfer import (
    LocalEmbeddingReceiver,
    LocalEmbeddingSender,
    NixlReadEmbeddingReceiver,
    NixlReadEmbeddingSender,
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
class TestNixlWriteUnclaimedReclaim:
    async def test_unclaimed_tensor_is_reclaimed(self):
        sender = NixlWriteEmbeddingSender()
        sender.unclaimed_timeout = 0.5
        _, send_future = await sender.send_embeddings(
            torch.randn(256, EMBEDDING_SIZE), stage_embeddings=True
        )

        await asyncio.wait_for(send_future, timeout=10)
        assert not sender.transfer_tracker
        assert not sender.registered_descs

    async def test_claimed_transfer_unaffected_by_pending_unclaimed(self):
        sender = NixlWriteEmbeddingSender()
        sender.unclaimed_timeout = 30
        receiver = NixlWriteEmbeddingReceiver()
        await sender.send_embeddings(
            torch.randn(256, EMBEDDING_SIZE), stage_embeddings=True
        )

        await correctness(sender, receiver)
        assert len(sender.transfer_tracker) == 1

    @pytest.mark.timeout(30)
    async def test_in_flight_transfer_survives_expiry_sweep(self, monkeypatch):
        sender = NixlWriteEmbeddingSender()
        receiver = NixlWriteEmbeddingReceiver()
        claimed_tensor = torch.randn(256, EMBEDDING_SIZE)
        claimed_request, claimed_future = await sender.send_embeddings(
            claimed_tensor, stage_embeddings=True
        )
        claimed_id = next(iter(sender.transfer_tracker))
        _, unclaimed_future = await sender.send_embeddings(
            torch.randn(256, EMBEDDING_SIZE), stage_embeddings=True
        )

        # Report the claimed write as in progress until the test lets it finish.
        write_started, write_released = asyncio.Event(), asyncio.Event()
        check_xfer_state = sender.nixl_agent.check_xfer_state

        def held_xfer_state(handle):
            write_started.set()
            return check_xfer_state(handle) if write_released.is_set() else "PROC"

        monkeypatch.setattr(sender.nixl_agent, "check_xfer_state", held_xfer_state)
        receive = asyncio.create_task(receiver.receive_embeddings(claimed_request))
        await asyncio.wait_for(write_started.wait(), timeout=10)
        # Expire entries only once the claimed write is in flight.
        sender.unclaimed_timeout = 0.5

        # A sweep reclaims the unclaimed entry while the claimed one is in flight.
        await asyncio.wait_for(unclaimed_future, timeout=10)
        _, _, _, claimed_send_time = sender.transfer_tracker[claimed_id]
        assert time.perf_counter() - claimed_send_time > sender.unclaimed_timeout
        assert list(sender.transfer_tracker) == [claimed_id]
        assert not claimed_future.done()

        write_released.set()
        await asyncio.wait_for(claimed_future, timeout=10)
        tensor_id, received = await asyncio.wait_for(receive, timeout=10)
        assert torch.equal(received, claimed_tensor)
        receiver.release_tensor(tensor_id)
        assert not sender.transfer_tracker
        assert not sender.registered_descs

    async def test_late_claim_times_out_and_sender_keeps_serving(self):
        sender = NixlWriteEmbeddingSender()
        default_timeout = sender.unclaimed_timeout
        sender.unclaimed_timeout = 0.5
        receiver = NixlWriteEmbeddingReceiver()
        request, send_future = await sender.send_embeddings(
            torch.randn(256, EMBEDDING_SIZE), stage_embeddings=True
        )
        await asyncio.wait_for(send_future, timeout=10)

        with pytest.raises(TimeoutError):
            await receiver.receive_embeddings(request, receive_timeout=2)
        # Serve with the default timeout: claims below are sequential and slower than 0.5 s.
        sender.unclaimed_timeout = default_timeout
        await correctness(sender, receiver)

    @pytest.mark.parametrize("timeout", ["30", "60", "inf", "nan"])
    async def test_rejects_timeout_not_above_receiver_wait(self, monkeypatch, timeout):
        monkeypatch.setenv("DYN_NIXL_WRITE_UNCLAIMED_TIMEOUT_S", timeout)
        tasks_before = asyncio.all_tasks()
        with pytest.raises(ValueError, match="DYN_NIXL_WRITE_UNCLAIMED_TIMEOUT_S"):
            NixlWriteEmbeddingSender()
        assert asyncio.all_tasks() == tasks_before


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
