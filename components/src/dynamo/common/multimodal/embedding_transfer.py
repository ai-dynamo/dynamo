# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import base64
import logging
import math
import os
import tempfile
import time
import uuid
from abc import ABC, abstractmethod
from queue import Queue
from typing import Any, Awaitable, List, Optional

import msgspec
import torch
from pydantic import BaseModel
from safetensors import torch as safetensors_torch

from dynamo.common.utils import nvtx_utils as _nvtx
from dynamo.common.utils.runtime import run_async

logger = logging.getLogger(__name__)


def _load_nixl_api():
    try:
        from nixl._api import nixl_agent, nixl_agent_config
    except ImportError as exc:
        raise RuntimeError(
            "NIXL is required for NIXL embedding transfer; install nixl "
            "to use NIXL write-based multimodal embedding transfer."
        ) from exc

    return nixl_agent, nixl_agent_config


def _load_nixl_error_types() -> tuple[type[Exception], ...]:
    error_types: list[type[Exception]] = [RuntimeError, ValueError]
    try:
        from nixl import _bindings as nixl_bindings
    except ImportError:
        return tuple(error_types)

    for attr_name in dir(nixl_bindings):
        if attr_name.startswith("nixl") and attr_name.endswith("Error"):
            attr = getattr(nixl_bindings, attr_name)
            if isinstance(attr, type) and issubclass(attr, Exception):
                error_types.append(attr)
    return tuple(error_types)


def _load_nixl_connect():
    try:
        import dynamo.nixl_connect as nixl_connect
    except ImportError as exc:
        raise RuntimeError(
            "NIXL is required for NIXL embedding transfer; install "
            "dynamo.nixl_connect to use NIXL read-based transfers."
        ) from exc

    return nixl_connect


def torch_dtype_from_string(dtype_str: str) -> torch.dtype:
    """Convert dtype string to torch.dtype object.

    Args:
        dtype_str: String representation of torch dtype (e.g., "torch.float32")

    Returns:
        Corresponding torch.dtype object

    Example:
        >>> dtype = EncodeHelper.get_torch_dtype_from_string("torch.bfloat16")
        >>> # Result: torch.bfloat16
    """
    return getattr(torch, dtype_str.removeprefix("torch."), torch.float32)


def torch_dtype_to_string(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


# Opaque object to the caller, different implementation may carry
# different information (e.g. local file path vs nixl metadata)
class TransferRequest(BaseModel):
    """
    Data class for transfer requests containing necessary information for embedding transfer.
    """

    embeddings_shape: List[int]
    embedding_dtype_str: str
    serialized_request: Any


class AbstractEmbeddingReceiver(ABC):
    """
    Abstract base class for a receiver of precomputed embeddings from the encode worker.
    """

    @abstractmethod
    async def receive_embeddings(
        self, request: TransferRequest
    ) -> tuple[int, torch.Tensor]:
        """
        Abstract method to receive precomputed embeddings for a given request ID.

        Args:
            request: The TransferRequest object containing information to receive embeddings.

        Returns:
            A tuple containing the tensor ID and the received embeddings as a torch.Tensor.
            Caller should invoke release_tensor(tensor_id) when the tensor is no longer needed to free up resources.
        """
        pass

    @abstractmethod
    def release_tensor(self, tensor_id: int) -> None:
        """
        Abstract method to indicate that the tensor associated with the ID is no longer in use.
        Args:
            tensor_id: The ID of the tensor to release.
        """
        pass


class AbstractEmbeddingSender(ABC):
    """
    Abstract base class for a sender of precomputed embeddings to the downstream worker.
    """

    @abstractmethod
    async def send_embeddings(
        self, embeddings: torch.Tensor, stage_embeddings: bool = False
    ) -> tuple[TransferRequest, Awaitable[None]]:
        """
        Abstract method to send precomputed embeddings for a given request ID.

        Args:
            embeddings: A torch.Tensor of the embeddings to send.
            stage_embeddings: A boolean indicating whether the embeddings should be staged for the transfer,
            if True, the embeddings may be used as transfer buffer and must not be released until the return future is completed.
        Returns:
            A tuple containing the TransferRequest object and an awaitable that can be awaited to indicate the send is completed.
        """
        pass


class LocalEmbeddingSender(AbstractEmbeddingSender):
    """
    Sender that saves embeddings to a local file and sends the file path as the serialized request.
    """

    def __init__(self):
        self.sender_id = uuid.uuid4().hex
        self.embedding_counter = 0

    def save_embeddings_to_file(
        self, embedding_key: str, embeddings: torch.Tensor
    ) -> str:
        """
        Save the embeddings to a local file and return the file path.

        Args:
            embedding_key: A unique key for the embeddings.
            embeddings: A torch.Tensor of the embeddings to save.
        Returns:
            The file path where the embeddings are saved.
        """
        fd, tensor_path = tempfile.mkstemp(
            prefix=f"encoder_cache.{embedding_key}.", suffix=".safetensors"
        )
        os.close(fd)
        tensors = {"ec_cache": embeddings.cpu()}
        safetensors_torch.save_file(
            tensors,
            tensor_path,
        )
        return tensor_path

    @_nvtx.annotate("mm:local:send_embeddings", color="magenta")
    async def send_embeddings(
        self, embeddings: torch.Tensor, stage_embeddings: bool = False
    ) -> tuple[TransferRequest, Awaitable[None]]:
        """
        Send precomputed embeddings for a given request ID.

        Args:
            embeddings: A torch.Tensor of the embeddings to send.
            stage_embeddings: A boolean indicating whether the embeddings should be staged for the transfer,
            if True, the embeddings may be used as transfer buffer and must not be released until the return future is completed.
        Returns:
            A tuple containing the TransferRequest object and an awaitable that can be awaited to indicate the send is completed.
        """
        # Implementation to send embeddings to the downstream worker
        # This could involve publishing to a message queue or making an API call
        embedding_key = f"{self.sender_id}_{self.embedding_counter}"
        self.embedding_counter += 1
        tensor_path = await asyncio.to_thread(
            self.save_embeddings_to_file,
            embedding_key,
            embeddings,
        )
        fut = asyncio.get_event_loop().create_future()
        fut.set_result(None)
        return (
            TransferRequest(
                embeddings_shape=list(embeddings.shape),
                embedding_dtype_str=torch_dtype_to_string(embeddings.dtype),
                serialized_request=tensor_path,
            ),
            fut,
        )


class LocalEmbeddingReceiver(AbstractEmbeddingReceiver):
    """
    Receiver that reads embeddings from a local file path provided in the serialized request.
    """

    def __init__(self):
        super().__init__()
        self.received_tensors = {}
        self.tensor_id_counter = 0

    @_nvtx.annotate("mm:local:receive_embeddings", color="magenta")
    async def receive_embeddings(
        self, request: TransferRequest
    ) -> tuple[int, torch.Tensor]:
        """
        Receive precomputed embeddings for a given request ID.

        Args:
            request: The TransferRequest object containing information to receive embeddings for.

        Returns:
            A tuple containing the tensor ID and the received embeddings as a torch.Tensor.
            Caller should invoke release_tensor(tensor_id) when the tensor is no longer needed to free up resources.
        """
        tensor_path = request.serialized_request
        tensors = await asyncio.to_thread(safetensors_torch.load_file, tensor_path)
        embedding_tensor = tensors["ec_cache"]
        tensor_id = self.tensor_id_counter
        self.tensor_id_counter += 1
        self.received_tensors[tensor_id] = tensor_path
        return tensor_id, embedding_tensor

    def release_tensor(self, tensor_id: int) -> None:
        """
        Indicate that the tensor associated with the ID is no longer in use.

        Args:
            tensor_id: The ID of the tensor to release.
        """
        if tensor_id in self.received_tensors:
            file_path = self.received_tensors[tensor_id]
            os.remove(file_path)  # Clean up the local file
            del self.received_tensors[tensor_id]


class MonolithicCounter:
    """
    A simple counter implementation for generating unique IDs.
    """

    def __init__(self):
        self.counter = 0

    def get_next_id(self) -> int:
        current_id = self.counter
        self.counter += 1
        return current_id


class RingBuffer:
    """
    A ring buffer implementation for managing memory allocation.
    Uses a circular buffer pattern to efficiently reuse memory without wrapped-around allocations.
    When insufficient space remains at the end, allocation restarts from the beginning.
    """

    BufferId = int

    def __init__(self, buffer_size):
        self.buffer_tensor = torch.zeros(buffer_size, dtype=torch.int8)
        # Index tracking for the ring buffer, when
        # free_start_idx < allocated_start_idx, the allocation has been wrapped around,
        # so the allocation request should be rejected if the requested size is larger
        # than the remaining space before allocated_start_idx.
        self.free_start_idx = 0
        self.allocated_start_idx = 0
        self.buffer_size = buffer_size
        self.end_idx = buffer_size
        self.wrapped_around = False

        # Track allocated buffers and their release state,
        # keeping released range in 'freed_list' for simpler monotonical buffer release
        self.freed_list = {}
        self.allocated_buffer_id_to_range = {}
        # For generate buffer IDs
        self.id_counter = MonolithicCounter()

    def __repr__(self):
        return f"RingBuffer(size={self.buffer_size}, free_start_idx={self.free_start_idx}, allocated_start_idx={self.allocated_start_idx}, wrapped_around={self.wrapped_around}, freed_list={self.freed_list}, allocated_buffers={self.allocated_buffer_id_to_range})"

    def _flush_freed_list(self):
        allocated_end = self.freed_list.pop(self.allocated_start_idx, None)
        while allocated_end is not None:
            self.allocated_start_idx = allocated_end
            if self.allocated_start_idx == self.end_idx:
                self.allocated_start_idx = 0
                self.wrapped_around = False
            allocated_end = self.freed_list.pop(self.allocated_start_idx, None)
        # No allocated buffer, reset indices. Important as the ring buffer doesn't
        # support non-contiguous allocation, this make sure the next allocation can
        # use the full buffer.
        if not self.allocated_buffer_id_to_range:
            self.free_start_idx = 0
            self.allocated_start_idx = 0
            self.wrapped_around = False

    def get_buffer(self, size):
        """
        Get a buffer of given size in the form of 1D tensor with dtype int8,
        the buffer is owned by the RingBuffer instance.
        The returned ID will be used for releasing the buffer after use, as
        an indicator that the buffer can be reused for future allocation.

        Args:
            size: The size of the buffer to allocate.

        Returns:
            A tuple containing the buffer ID and the allocated tensor, or None if allocation fails.
        """
        # [gluo TODO] raise exception as there is no way to satisfy the request.
        # Can not allocate for sure
        if size > self.buffer_size:
            return None, None
        # Sanity clean up freed list
        self._flush_freed_list()

        # If the allocation will go over end boundary, simply try allocate from the start
        if self.free_start_idx + size > self.end_idx:
            # A wrapped allocation already occupies the start of the buffer.
            # Reject before changing cursors or marking the tail as freed.
            if self.wrapped_around or self.allocated_start_idx < size:
                return None, None
            # add artificial entry to freed_list to treat the remaining space to be
            # allocated and released.
            self.freed_list[self.free_start_idx] = self.end_idx
            self.free_start_idx = 0
            self.wrapped_around = True
        start_idx = self.free_start_idx
        end_idx = start_idx + size

        # Check availability of the buffer, if the allocation overlaps with allocated buffer,
        # return None for the caller to retry later after some buffers are released.
        if self.wrapped_around and end_idx > self.allocated_start_idx:
            return None, None

        # book-keep allocations
        buffer_id = self.id_counter.get_next_id()
        self.allocated_buffer_id_to_range[buffer_id] = (start_idx, end_idx)
        self.free_start_idx = end_idx

        return buffer_id, self.buffer_tensor[start_idx:end_idx]

    def release_buffer(self, buffer_id):
        start_end = self.allocated_buffer_id_to_range.pop(buffer_id, None)
        if start_end is not None:
            self.freed_list[start_end[0]] = start_end[1]
            self._flush_freed_list()


class NixlTransferRequest(BaseModel):
    """
    A TransferRequest subclass that includes additional fields specific to NIXL-based embedding transfer.
    """

    sender_agent_id: str
    # metadata of the given agent ID, can be None if
    # sender determines that the receiver already connected to the sender.
    agent_metadata: Optional[str]
    # The ID of the tensor to be written
    tensor_id: int
    tensor_size: int


class NixlWriteEmbeddingSender(AbstractEmbeddingSender):
    """NIXL WRITE-based implementation of the embedding sender interface.

    Designed for scenarios where the sender transmits dynamically allocated
    tensors. Because these tensors allocation is external to the sender,
    NIXL memory registration will perform on each send request. The receiver
    will manage a pre-allocated buffer, so its NIXL metadata is consistent once
    initialized. In such acenarios, let sender initiate the WRITE operations requires
    minimal metadata exchange.

    Protocol:
        1. Record the receiver NIXL metadata, this is done:
            * Implicitly through the first transfer request as fallback if the metadata
              hasn't been recorded.
            * [REMOVED] Explicitly through add_agent() API before calling send_embeddings().
              The receiver provides get_agent_metadata() API to return its NIXL metadata.
              This complicates the implementation and add extra responsiblity on the caller side,
              will revisit the necessity if metadata exchange overhead is significant.
        2. The sender prepares the embeddings and produces a TransferRequest
           containing sender contact and tensor metadata (shape, dtype, size, etc).
        3. The receiver responds with (optional) receiver contact, target tensor
           metadata (buffer address, device, etc) and done signal through NIXL notification.
        4. The sender performs a NIXL WRITE to push the data into the
           receiver's buffer.
    """

    def __init__(self):
        # NIXL agent setup
        nixl_agent, nixl_agent_config = _load_nixl_api()
        self.sender_id = f"sender_{str(uuid.uuid4())}"
        self.nixl_agent = nixl_agent(
            self.sender_id, nixl_agent_config(num_threads=8, capture_telemetry=True)
        )
        self._nixl_error_types = _load_nixl_error_types()
        self.remote_agents = {}
        self.agent_metadata = self.nixl_agent.get_agent_metadata()
        self.agent_metadata_b64 = base64.b64encode(self.agent_metadata).decode("utf-8")

        # tracker for the prepared embeddings
        self.transfer_tracker = {}

        # Track dynamically registered descriptors for cleanup,
        # there can be case of the same tensor being requested to be transferred multiple times,
        # we want to avoid duplicated registration or early deregistration while other transfer
        # of the tensor is still in-flight, so we track the inflight transfer with respect to
        # the actual tensor buffer and only deregister after all transfers of the same tensor is completed.
        self.registered_descs = {}

        self.id_counter = MonolithicCounter()
        self._pending_deregistrations: dict[tuple[int, int], list[Any]] = {}
        self._cleanup_retry_initial_backoff = 0.05
        self._cleanup_retry_max_backoff = 5.0
        self._cleanup_warn_interval = 10.0

        # Background transfer task..
        # Create a queue hinting whether the sender is expecting future transfer
        self.transfer_queue: asyncio.Queue[str] = asyncio.Queue()
        self._state_update_task = asyncio.create_task(self._state_update())
        self.transfer_timeout = 60  # seconds, can be tuned based on expected transfer time and network condition

    def __del__(self):
        state_update_task = getattr(self, "_state_update_task", None)
        if state_update_task is not None:
            state_update_task.cancel()

    async def _state_update(self):
        """Long-running async task that processes transfer requests."""
        inflight_transfers = {}
        failed_release_retries: dict[int, list[float]] = {}
        pending_completions: dict[int, list[float]] = {}
        scheduled_transfer_task = None
        while True:
            try:
                # If there is no scheduled transfer task, blocking wait for
                # a new transfer request because no state needs to be updated.
                if scheduled_transfer_task is None:
                    scheduled_transfer_task = await self.transfer_queue.get()

                # check if write is requested, initiate the write
                write_requests = self._get_receiver_handshakes()
                for (
                    remote_agent_id,
                    remote_agent_metadata,
                    tensor_id,
                    (target_buffer, target_byte_size, target_device_id, target_mem_str),
                    write_done_id,
                ) in write_requests:
                    # Just in time add remote agent if not added
                    if remote_agent_id not in self.remote_agents:
                        if len(remote_agent_metadata) == 0:
                            logger.error(
                                f"Received transfer notification from unknown agent {remote_agent_id} without metadata, cannot add remote agent for transfer"
                            )
                            # Can't proceed with the transfer without receiver metadata,
                            # mark the transfer as completed to unblock the sender.
                            if not self._complete_transfer(tensor_id):
                                now_fail = time.perf_counter()
                                pending_completions[tensor_id] = [
                                    now_fail + self._cleanup_retry_initial_backoff,
                                    self._cleanup_retry_initial_backoff,
                                    now_fail,
                                ]
                            continue
                        self.remote_agents[
                            remote_agent_id
                        ] = self.nixl_agent.add_remote_agent(remote_agent_metadata)

                    # initiate NIXL WRITE transfer
                    source_tensor, source_desc, _ = self.transfer_tracker[tensor_id]
                    xfer_handle = None
                    try:
                        target_desc = self.nixl_agent.get_xfer_descs(
                            [
                                (target_buffer, target_byte_size, target_device_id),
                            ],
                            mem_type=target_mem_str,
                        )
                        done_signal = str(write_done_id).encode()
                        xfer_handle = self.nixl_agent.initialize_xfer(
                            "WRITE",
                            source_desc,
                            target_desc,
                            remote_agent_id,
                            done_signal,
                        )
                        self.nixl_agent.transfer(xfer_handle, done_signal)
                    except self._nixl_error_types as e:
                        logger.error(
                            "Failed to initiate WRITE transfer for tensor_id %s: %s",
                            tensor_id,
                            e,
                        )
                        if xfer_handle is not None and not self._release_xfer_handle(
                            xfer_handle
                        ):
                            # NIXL may still have the handle active if release was refused;
                            # keep staged memory, registration, and future alive until poll/release succeeds.
                            inflight_transfers[tensor_id] = [
                                xfer_handle,
                                time.perf_counter(),
                            ]
                            continue
                        if not self._complete_transfer(tensor_id):
                            now_fail = time.perf_counter()
                            pending_completions[tensor_id] = [
                                now_fail + self._cleanup_retry_initial_backoff,
                                self._cleanup_retry_initial_backoff,
                                now_fail,
                            ]
                            continue
                        try:
                            scheduled_transfer_task = self.transfer_queue.get_nowait()
                        except asyncio.QueueEmpty:
                            if (
                                not inflight_transfers
                                and not pending_completions
                                and not self._pending_deregistrations
                            ):
                                scheduled_transfer_task = None
                        continue

                    inflight_transfers[tensor_id] = [
                        xfer_handle,
                        time.perf_counter(),
                    ]

                # check inflight transfer state, if completed, get another task to match
                # remaining transfers count
                # use list() to create a copy of the dict items since the dict will be modified in the loop
                now_time = time.perf_counter()
                for tensor_id, (
                    xfer_handle,
                    start_time,
                ) in list(inflight_transfers.items()):
                    release_retry = failed_release_retries.get(tensor_id)
                    if release_retry is not None:
                        if now_time < release_retry[0]:
                            continue
                    else:
                        state = self.nixl_agent.check_xfer_state(xfer_handle)
                        if state == "ERR":
                            logger.error(f"Transfer failed for tensor_id {tensor_id}")
                        elif state == "DONE":
                            logger.debug(
                                f"Send completed for tensor_id {tensor_id}, total wait time: {now_time - start_time:.2f} seconds"
                            )
                        else:
                            # still in-flight, check again later
                            if now_time - start_time > self.transfer_timeout:
                                logger.warning(
                                    f"Transfer for tensor_id {tensor_id} has been in-flight for more than {self.transfer_timeout} seconds, reseting its timer"
                                )
                                inflight_transfers[tensor_id][1] = now_time
                            continue
                    # NOTE future is set with result None in "ERR" and "DONE", so the sender will not
                    # be able to distinguish failure with success, we can consider
                    # adding more explicit failure signal in the future if needed.
                    should_warn = (
                        release_retry is None
                        or (now_time - release_retry[2]) >= self._cleanup_warn_interval
                    )
                    if not self._release_xfer_handle(
                        xfer_handle, log_warning=should_warn
                    ):
                        if release_retry is None:
                            failed_release_retries[tensor_id] = [
                                now_time + self._cleanup_retry_initial_backoff,
                                self._cleanup_retry_initial_backoff,
                                now_time,
                            ]
                        else:
                            next_backoff = min(
                                release_retry[1] * 2, self._cleanup_retry_max_backoff
                            )
                            release_retry[0] = now_time + next_backoff
                            release_retry[1] = next_backoff
                            if should_warn:
                                release_retry[2] = now_time
                        continue
                    failed_release_retries.pop(tensor_id, None)
                    inflight_transfers.pop(tensor_id)
                    if not self._complete_transfer(tensor_id):
                        pending_completions[tensor_id] = [
                            now_time + self._cleanup_retry_initial_backoff,
                            self._cleanup_retry_initial_backoff,
                            now_time,
                        ]
                        continue
                    try:
                        scheduled_transfer_task = self.transfer_queue.get_nowait()
                    except asyncio.QueueEmpty:
                        if (
                            inflight_transfers
                            or pending_completions
                            or self._pending_deregistrations
                        ):
                            logger.error(
                                f"Unexpected no scheduled transfer request, while there are still {len(inflight_transfers)} inflight transfers"
                            )
                            # Continue the loop to check the state of remaining inflight transfers
                            continue
                        logger.debug("No pending transfer task in the queue.")
                        scheduled_transfer_task = None
                        break

                for tensor_id, retry_state in list(pending_completions.items()):
                    if now_time < retry_state[0]:
                        continue
                    should_warn = (
                        now_time - retry_state[2]
                    ) >= self._cleanup_warn_interval
                    if not self._complete_transfer(tensor_id, log_warning=should_warn):
                        next_backoff = min(
                            retry_state[1] * 2, self._cleanup_retry_max_backoff
                        )
                        retry_state[0] = now_time + next_backoff
                        retry_state[1] = next_backoff
                        if should_warn:
                            retry_state[2] = now_time
                        continue
                    pending_completions.pop(tensor_id, None)
                    try:
                        scheduled_transfer_task = self.transfer_queue.get_nowait()
                    except asyncio.QueueEmpty:
                        if (
                            not inflight_transfers
                            and not pending_completions
                            and not self._pending_deregistrations
                        ):
                            scheduled_transfer_task = None
                            break

                completed_dereg_count = self._process_pending_deregistrations(now_time)
                for _ in range(completed_dereg_count):
                    try:
                        scheduled_transfer_task = self.transfer_queue.get_nowait()
                    except asyncio.QueueEmpty:
                        if (
                            not inflight_transfers
                            and not pending_completions
                            and not self._pending_deregistrations
                        ):
                            scheduled_transfer_task = None
                        break

                if (
                    scheduled_transfer_task is not None
                    and not self.transfer_tracker
                    and not inflight_transfers
                    and not pending_completions
                    and not self._pending_deregistrations
                    and self.transfer_queue.empty()
                ):
                    scheduled_transfer_task = None

                # short pause to yield control and allow cancellation
                await asyncio.sleep(0.001)
            except Exception as e:
                logger.error(f"Error in state update loop: {e}")
                await asyncio.sleep(1)  # Backoff on error to prevent tight error loop

    def _get_receiver_handshakes(self):
        write_requests = []
        notifs = self.nixl_agent.get_new_notifs()
        for remote_agent_id, notifs in notifs.items():
            for notif in notifs:
                (
                    tensor_id,
                    (target_buffer, target_byte_size, target_device_id, target_mem_str),
                    write_done_id,
                    remote_agent_metadata,
                ) = msgspec.msgpack.decode(notif)
                write_requests.append(
                    (
                        # receiver contact
                        remote_agent_id,
                        remote_agent_metadata,
                        # source tensor
                        tensor_id,
                        # target tensor
                        # (note byte size can be retrieved from source tensor)
                        (
                            target_buffer,
                            target_byte_size,
                            target_device_id,
                            target_mem_str,
                        ),
                        # done signal
                        write_done_id,
                    )
                )
        return write_requests

    def _release_xfer_handle(
        self, xfer_handle: Any, *, log_warning: bool = True
    ) -> bool:
        try:
            self.nixl_agent.release_xfer_handle(xfer_handle)
            return True
        except self._nixl_error_types as e:
            if log_warning:
                logger.warning("Failed to release NIXL xfer handle: %s", e)
            return False

    def _enqueue_failed_deregistration(
        self,
        desc_key: tuple[int, int],
        reg_desc: Any,
        embeddings: torch.Tensor,
        now_time: float,
    ) -> None:
        self._pending_deregistrations[desc_key] = [
            reg_desc,
            embeddings,
            now_time + self._cleanup_retry_initial_backoff,
            self._cleanup_retry_initial_backoff,
            now_time,
        ]
        self.transfer_queue.put_nowait("task_indicator")

    def _process_pending_deregistrations(self, now_time: float) -> int:
        completed = 0
        for desc_key, entry in list(self._pending_deregistrations.items()):
            reg_desc, _embeddings, next_retry_at, backoff_s, last_warn_at = entry
            if now_time < next_retry_at:
                continue
            try:
                self.nixl_agent.deregister_memory(reg_desc)
            except self._nixl_error_types as e:
                if (now_time - last_warn_at) >= self._cleanup_warn_interval:
                    logger.warning(
                        "Failed to deregister deferred NIXL memory: %s",
                        e,
                    )
                    entry[4] = now_time
                next_backoff = min(backoff_s * 2, self._cleanup_retry_max_backoff)
                entry[2] = now_time + next_backoff
                entry[3] = next_backoff
            else:
                self._pending_deregistrations.pop(desc_key, None)
                completed += 1
        return completed

    def _complete_transfer(self, tensor_id: Any, *, log_warning: bool = True) -> bool:
        transfer_info = self.transfer_tracker.get(tensor_id)
        if transfer_info is None:
            return True
        # Clean up registered memory after transfer completion
        embeddings, _, fut = transfer_info
        desc_key = (embeddings.data_ptr(), embeddings.get_device())
        reg_entry = self.registered_descs.get(desc_key)
        if reg_entry is not None:
            if reg_entry[1] <= 1:
                try:
                    self.nixl_agent.deregister_memory(reg_entry[0])
                except self._nixl_error_types as e:
                    if log_warning:
                        logger.warning(
                            "Failed to deregister NIXL memory for tensor_id %s: %s",
                            tensor_id,
                            e,
                        )
                    return False
                del self.registered_descs[desc_key]
            else:
                reg_entry[1] -= 1
        self.transfer_tracker.pop(tensor_id, None)
        # Future can be 'done' if the embeddings is not external
        # (send_embeddings with stage_embeddings=False)
        if not fut.done():
            fut.set_result(None)
        return True

    async def send_embeddings(
        self,
        embeddings: torch.Tensor,
        stage_embeddings: bool = False,
    ) -> tuple[TransferRequest, asyncio.Future]:
        """
        Send precomputed embeddings.

        Args:
            embeddings: A torch.Tensor of the embeddings to send.
            stage_embeddings: A boolean indicating whether the embeddings should be staged for the transfer,
            if True, the embeddings may be used as transfer buffer and must not be released until the return future is completed.
        Returns:
            A tuple containing the TransferRequest object and an awaitable that can be awaited to indicate the send is completed.
        """
        tensor_id = self.id_counter.get_next_id()
        fut = asyncio.get_event_loop().create_future()
        if not stage_embeddings:
            embeddings = embeddings.clone().detach()
            fut.set_result(None)

        # In case the same embedding tensor is sent multiple times,
        # we want to avoid potential issues with duplicated NIXL memory registration.
        desc_key = (embeddings.data_ptr(), embeddings.get_device())
        pending_dereg = self._pending_deregistrations.get(desc_key)
        if pending_dereg is not None:
            now_time = time.perf_counter()
            try:
                self.nixl_agent.deregister_memory(pending_dereg[0])
            except self._nixl_error_types as dereg_err:
                if (now_time - pending_dereg[4]) >= self._cleanup_warn_interval:
                    logger.warning(
                        "Failed to deregister deferred NIXL memory for buffer %s: %s",
                        desc_key,
                        dereg_err,
                    )
                    pending_dereg[4] = now_time
                raise RuntimeError(
                    f"Cannot register NIXL memory for buffer {desc_key} while "
                    "deferred deregistration is still pending"
                ) from dereg_err
            self._pending_deregistrations.pop(desc_key, None)
            try:
                self.transfer_queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        if desc_key not in self.registered_descs:
            registered_desc = self.nixl_agent.register_memory(embeddings)
            self.registered_descs[desc_key] = [registered_desc, 1]
        else:
            self.registered_descs[desc_key][1] += 1

        try:
            desc = self.nixl_agent.get_xfer_descs(embeddings)
        except Exception:
            self.registered_descs[desc_key][1] -= 1
            if self.registered_descs[desc_key][1] == 0:
                reg_desc = self.registered_descs.pop(desc_key)[0]
                try:
                    self.nixl_agent.deregister_memory(reg_desc)
                except self._nixl_error_types as dereg_err:
                    logger.warning(
                        "Failed to deregister NIXL memory during rollback: %s",
                        dereg_err,
                    )
                    self._enqueue_failed_deregistration(
                        desc_key, reg_desc, embeddings, time.perf_counter()
                    )
            raise

        # use tracker to also extend lifecycle of transfer-related objects
        self.transfer_tracker[tensor_id] = (embeddings, desc, fut)
        self.transfer_queue.put_nowait("task_indicator")

        request = TransferRequest(
            embeddings_shape=list(embeddings.shape),
            embedding_dtype_str=torch_dtype_to_string(embeddings.dtype),
            serialized_request=NixlTransferRequest(
                sender_agent_id=self.sender_id,
                agent_metadata=self.agent_metadata_b64,
                tensor_id=tensor_id,
                tensor_size=embeddings.nbytes,
            ).model_dump_json(),
        )
        return request, fut


class NixlWriteEmbeddingReceiver(AbstractEmbeddingReceiver):
    """
    Counter part of 'NixlWriteEmbeddingSender', see 'NixlWriteEmbeddingSender' for details.
    The receiver manages a ring buffer for sender to write the embeddings into, and respond
    to the sender's transfer request with the buffer information for the WRITE transfer.
    """

    def __init__(self, buffer_size=2 * 8 * 1024 * 1024 * 256 * 2):
        # the default buffer_size is the product of:
        # 2 (typical dtype size float16)
        # 8 * 1024 (typical embedding hidden size for Qwen-VL)
        # 256 * 1024 (1024 count of 256 mm token item)
        # 2 (extra copies) = 8 GB memory
        # ring buffer without wrapped around allocation, i.e. will allocate from
        # start if the last remaining buffer is not enough
        self.ring_buffer = RingBuffer(buffer_size)
        self.transfer_tensor = self.ring_buffer.buffer_tensor

        # NIXL agent setup
        nixl_agent, nixl_agent_config = _load_nixl_api()
        self.receiver_id = f"receiver_{str(uuid.uuid4())}"
        self.nixl_agent = nixl_agent(
            self.receiver_id, nixl_agent_config(num_threads=8, capture_telemetry=True)
        )
        self.remote_agents = {}
        self.reg_descs = self.nixl_agent.register_memory(self.transfer_tensor)
        self.agent_metadata = self.nixl_agent.get_agent_metadata()

        self.id_counter = MonolithicCounter()
        self.to_buffer_id = {}

    async def receive_embeddings(
        self, request: TransferRequest, receive_timeout=60
    ) -> tuple[int, torch.Tensor]:
        """
        Receive precomputed embeddings for a given request ID.

        Args:
            request: The TransferRequest object containing information to receive embeddings for.
            receive_timeout: Maximum time to wait for the transfer to complete before raising a TimeoutError.
            The timeout will be applied separately for waiting for available buffer and waiting for transfer completion.

        Returns:
            A tuple containing the tensor ID and the received embeddings as a torch.Tensor.
            Caller should invoke release_tensor(tensor_id) when the tensor is no longer needed to free up resources.
        """
        nixl_request = NixlTransferRequest.model_validate_json(
            request.serialized_request
        )
        if nixl_request.sender_agent_id not in self.remote_agents:
            if nixl_request.agent_metadata is None:
                raise ValueError(
                    f"Missing agent metadata for new sender {nixl_request.sender_agent_id}"
                )
            self.remote_agents[
                nixl_request.sender_agent_id
            ] = self.nixl_agent.add_remote_agent(
                base64.b64decode(nixl_request.agent_metadata)
            )

        # Allocate tensor to be written into.
        start_time = time.perf_counter()
        while True:
            buffer_id, transfer_tensor = self.ring_buffer.get_buffer(
                nixl_request.tensor_size
            )
            if transfer_tensor is not None:
                break

            # No available buffer, wait for a short period and retry.
            # The receiver side should have concurrent work on other
            # allocated buffer and release them in a timely manner,
            # so the wait time should not be long.
            #
            # NOTE This approach can result in deadlock due to
            # the current usage of the receiver:
            # The case of concurrent requests may request 2 buffer in order,
            # if all request get the first buffer and exhaust the ring buffer,
            # then no request can get the second buffer and proceed.
            # On raising the timeout error from this function, the caller must
            # release all previously allocated tensor of the request to unblock
            # other requests, and retry the request after some delay to avoid
            # repeated deadlock.
            # [gluo WIP] provide an API for batch allocation so some requests can
            # proceed.
            if time.perf_counter() - start_time > receive_timeout:
                raise TimeoutError("Timeout while waiting for available buffer.")
            await asyncio.sleep(0.005)
        # view as tensor matching the source tensor..
        embeddings_shape = request.embeddings_shape
        embeddings_dtype = torch_dtype_from_string(request.embedding_dtype_str)
        embedding_tensor = transfer_tensor.view(dtype=embeddings_dtype).view(
            embeddings_shape
        )

        # Request for transfer
        tensor_id = self.id_counter.get_next_id()
        notif_msg = msgspec.msgpack.encode(
            (
                nixl_request.tensor_id,
                (
                    transfer_tensor.data_ptr(),
                    nixl_request.tensor_size,
                    # torch returns -1 for CPU device, need to normalized there
                    max(transfer_tensor.get_device(), 0),
                    "cuda" if str(transfer_tensor.device).startswith("cuda") else "cpu",
                ),
                tensor_id,
                # side channel handshake fallback for receiver API consistency,
                # this will increase message size for the first few transfers before handshake
                self.agent_metadata if nixl_request.agent_metadata else b"",
            )
        )
        self.nixl_agent.send_notif(nixl_request.sender_agent_id, notif_msg=notif_msg)

        # await for write notification
        start_time = time.perf_counter()
        done_signal = str(tensor_id).encode()
        found = False
        while not found:
            # parse notifications to find done signal, we can't use 'check_remote_xfer_done' API
            # because it match requested string pattern in substring of the notifications instead
            # of exact match, which is not what we want, i.e. for two done signal "1" and "11",
            # 'check_remote_xfer_done("1")' will return True for both signal and "11" will be cleared
            # as a result, leading the subsequent 'check_remote_xfer_done("1")' returns False.
            notifs = self.nixl_agent.update_notifs()
            if nixl_request.sender_agent_id in notifs:
                for notif in notifs[nixl_request.sender_agent_id]:
                    if notif == done_signal:
                        self.nixl_agent.notifs[nixl_request.sender_agent_id].remove(
                            notif
                        )
                        found = True
                        break

            await asyncio.sleep(0.001)
            # Waited for too long without transfer completion, log for debugging
            if (time.perf_counter() - start_time) > receive_timeout:
                self.ring_buffer.release_buffer(buffer_id)
                raise TimeoutError(
                    f"Timeout while waiting for transfer completion for tensor_id {tensor_id} for more than {receive_timeout} seconds"
                )
        logger.debug(
            f"Transfer completed for tensor_id {tensor_id}, total wait time: {time.perf_counter() - start_time:.2f} seconds"
        )

        self.to_buffer_id[tensor_id] = buffer_id
        return tensor_id, embedding_tensor

    def release_tensor(self, tensor_id: int) -> None:
        """
        Indicate that the tensor associated with the ID is no longer in use.

        Args:
            tensor_id: The ID of the tensor to release.
        """
        buffer_id = self.to_buffer_id.pop(tensor_id)
        self.ring_buffer.release_buffer(buffer_id)


class NixlReadEmbeddingSender(AbstractEmbeddingSender):
    """NIXL READ based embedding transfer sender.

    Uses nixl_connect.Connector which now natively provides a shared singleton
    Connection (NIXL agent) and reference-counted Remote agent lifecycle.
    """

    def __init__(self):
        self._nixl_connect = _load_nixl_connect()
        self.connector = self._nixl_connect.Connector()

    @_nvtx.annotate("mm:nixl:send_embeddings", color="magenta")
    async def send_embeddings(
        self, embeddings: torch.Tensor, stage_embeddings: bool = False
    ) -> tuple[TransferRequest, Awaitable[None]]:
        """
        Send precomputed embeddings.

        Args:
            embeddings: A torch.Tensor of the embeddings to send.
            stage_embeddings: A boolean indicating whether the embeddings should be staged for the transfer,
            if True, the embeddings may be used as transfer buffer and must not be released until the return future is completed.
            if False, the sender will copy the embeddings.
        Returns:
            A tuple containing the TransferRequest object and an awaitable that can be awaited to indicate the send is completed.
        """
        if stage_embeddings:
            transfer_buf = embeddings
        else:
            transfer_buf = embeddings.clone().detach()
        with _nvtx.annotate("mm:nixl:create_descriptor", color="pink"):
            descriptor = self._nixl_connect.Descriptor(transfer_buf)
        with _nvtx.annotate("mm:nixl:create_readable", color="pink"):
            try:
                readable_op = await self.connector.create_readable(descriptor)
            except Exception as exc:
                # If NIXL registration fails for a device tensor, fall back to CPU staging.
                if not transfer_buf.device.type == "cpu":
                    logger.warning(
                        "NIXL registration failed for %s tensor, falling back "
                        "to CPU staging: %s",
                        transfer_buf.device.type,
                        exc,
                    )
                    transfer_buf = transfer_buf.cpu()
                    descriptor = self._nixl_connect.Descriptor(transfer_buf)
                    readable_op = await self.connector.create_readable(descriptor)
                else:
                    raise
        request = TransferRequest(
            embeddings_shape=list(embeddings.shape),
            embedding_dtype_str=torch_dtype_to_string(embeddings.dtype),
            serialized_request=readable_op.metadata().model_dump(),
        )
        return request, readable_op.wait_for_completion()


class NixlReadEmbeddingReceiver(AbstractEmbeddingReceiver):
    """NIXL READ based embedding transfer receiver.

    Uses nixl_connect.Connector which now natively provides a shared singleton
    Connection (NIXL agent) and reference-counted Remote agent lifecycle.
    """

    def __init__(
        self,
        embedding_hidden_size: int = 8 * 1024,
        max_item_mm_token: int = 1024,
        max_items: int = 1024,
    ) -> None:
        super().__init__()
        self._nixl_connect = _load_nixl_connect()
        self.connector = self._nixl_connect.Connector()
        self.tensor_id_counter = 0
        self.aggregated_op_create_time = 0
        self.aggregated_op_wait_time = 0
        self.warmedup_descriptors: Queue[Any] = Queue()
        self.inuse_descriptors: dict[int, tuple[Any, bool]] = {}
        connection = run_async(self.connector._create_connection)
        # Create descriptor for our allocated tensor
        for _ in range(max_items):
            encodings_tensor = torch.zeros(
                max_item_mm_token * embedding_hidden_size, dtype=torch.int8
            )
            descriptor = self._nixl_connect.Descriptor(encodings_tensor)
            descriptor.register_with_connector(connection)
            self.warmedup_descriptors.put(descriptor)

    @_nvtx.annotate("mm:nixl:receive_embeddings", color="magenta")
    async def receive_embeddings(
        self, request: TransferRequest
    ) -> tuple[int, torch.Tensor]:
        """
        Receive precomputed embeddings for a given request ID.

        Args:
            request: The TransferRequest object containing information to receive embeddings for.

        Returns:
            A tuple containing the tensor ID and the received embeddings as a torch.Tensor.
            Caller should invoke release_tensor(tensor_id) when the tensor is no longer needed to free up resources.
        """
        # Extract dynamic shape, metadata, and auxiliary data
        embeddings_shape = request.embeddings_shape
        embeddings_dtype = torch_dtype_from_string(request.embedding_dtype_str)
        readable_metadata = self._nixl_connect.RdmaMetadata.model_validate(
            request.serialized_request
        )
        tensor_size_bytes = embeddings_dtype.itemsize * math.prod(embeddings_shape)
        # Schema validation alone accepts non-READ kinds, empty descriptors and
        # defaults. Check the READ contract before borrowing a pooled buffer.
        if (
            readable_metadata.operation_kind
            != self._nixl_connect.OperationKind.READ.value
        ):
            raise ValueError("Embedding transfer metadata must be of kind READ")
        remote_desc = readable_metadata.to_descriptors()
        if isinstance(remote_desc, list):
            raise ValueError("Embedding READ requires exactly one remote descriptor")
        if remote_desc.ptr == 0:
            raise ValueError("Remote descriptor pointer cannot be zero")
        if remote_desc.size != tensor_size_bytes:
            raise ValueError("Local and remote descriptors must be the same size")
        if not readable_metadata.notification_key:
            raise ValueError("READ notification_key must not be empty")
        if not self._nixl_connect.Remote.decode_metadata(
            readable_metadata.nixl_metadata
        ):
            raise ValueError("Decoded NIXL agent metadata cannot be empty")

        original_descriptor_size = None
        if self.warmedup_descriptors.empty():
            logger.debug(
                "No warmed up descriptors available, creating a temporary one for transfer."
            )
            encodings_tensor = torch.zeros(*embeddings_shape, dtype=embeddings_dtype)
            descriptor = self._nixl_connect.Descriptor(encodings_tensor)
            dynamic_descriptor = True
        else:
            descriptor = self.warmedup_descriptors.get()
            # Slide view of pre-allocated tensor
            original_descriptor_size = descriptor._data_size
            # Return the descriptor only on failures before begin_read: once a
            # read exists, NIXL may still write into the buffer.
            try:
                descriptor._data_size = tensor_size_bytes
                assert descriptor._data_ref is not None
                encodings_tensor = (
                    descriptor._data_ref[:tensor_size_bytes]
                    .view(dtype=embeddings_dtype)
                    .view(embeddings_shape)
                )
            except BaseException:
                descriptor._data_size = original_descriptor_size
                self.warmedup_descriptors.put(descriptor)
                raise
            dynamic_descriptor = False

        with _nvtx.annotate("mm:nixl:begin_read", color="pink"):
            # Create read operation to read from EncodeHandler
            read_op = await self.connector.begin_read(readable_metadata, descriptor)
        with _nvtx.annotate("mm:nixl:wait_completion", color="pink"):
            # Wait for the read operation to complete
            await read_op.wait_for_completion()
        logging.debug(
            f"Successfully read embeddings via NIXL: {encodings_tensor.shape}"
        )
        if original_descriptor_size is not None:
            descriptor._data_size = original_descriptor_size
        tensor_id = self.tensor_id_counter
        self.tensor_id_counter += 1
        self.inuse_descriptors[tensor_id] = (descriptor, dynamic_descriptor)
        return tensor_id, encodings_tensor

    def release_tensor(self, tensor_id: int) -> None:
        """
        Indicate that the tensor associated with the ID is no longer in use.

        Args:
            tensor_id: The ID of the tensor to release.
        """
        if tensor_id in self.inuse_descriptors:
            descriptor, dynamic_descriptor = self.inuse_descriptors[tensor_id]
            # Only put back to warmedup_descriptors if it's not dynamically created, as dynamic ones
            # may have varied shapes and putting them back may cause shape mismatch for future receive operations.
            if not dynamic_descriptor:
                self.warmedup_descriptors.put(descriptor)
            del self.inuse_descriptors[tensor_id]
