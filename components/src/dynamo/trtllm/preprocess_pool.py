# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run TensorRT-LLM multimodal input processing in spawned processes, each with
its own GIL, so that it does not compete with the worker's event loop.

Pool processes import this module before they set ``TRT_LLM_NO_LIB_INIT``, so it
imports only the standard library at module level.
"""

import concurrent.futures
import contextlib
import dataclasses
import fcntl
import functools
import io
import logging
import multiprocessing
import multiprocessing.synchronize
import os
import pickle
import signal
import sys
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures.process import BrokenProcessPool
from multiprocessing.reduction import ForkingPickler
from types import ModuleType, SimpleNamespace
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Threads PyTorch may use in each process, so that the processes do not overload
# the CPUs.
TORCH_THREADS_PER_PROCESS = 4
STARTUP_TIMEOUT_S = 600.0
# How long terminated processes have to exit before they are killed.
TERMINATE_TIMEOUT_S = 5.0

# A processor returned by create_input_processor_with_hash.
Processor = Callable[[Any, Any], Any]

# The positional and keyword arguments of a create_input_processor call, and the
# input processor it returned.
ProcessorCall = tuple[tuple[Any, ...], dict[str, Any], Any]

# The processor and ready barrier, set in each pool process by _init_process.
_state = SimpleNamespace()


@contextlib.contextmanager
def record_input_processor_calls(
    llm_module: ModuleType,
) -> Iterator[list[ProcessorCall]]:
    """Record the create_input_processor calls that ``llm_module`` makes."""
    original = llm_module.create_input_processor
    calls: list[ProcessorCall] = []

    def create_input_processor(*args, **kwargs):
        processor = original(*args, **kwargs)
        calls.append((args, kwargs, processor))
        return processor

    setattr(llm_module, "create_input_processor", create_input_processor)
    try:
        yield calls
    finally:
        setattr(llm_module, "create_input_processor", original)


@dataclasses.dataclass
class InputProcessorSpec:
    """How an LLM built its hashing input processor."""

    # The create_input_processor arguments, pickled so that pool processes unpickle
    # them after TRT_LLM_NO_LIB_INIT is set.
    arguments: bytes
    encoder_cache_enabled: bool

    @classmethod
    def from_llm(
        cls, llm: Any, processor_calls: list[ProcessorCall]
    ) -> "InputProcessorSpec":
        """Take the recorded call that built ``llm``'s input processor, so that pool
        processes build theirs with exactly the same arguments."""
        for args, kwargs, processor in processor_calls:
            if processor is llm.input_processor:
                return cls(
                    arguments=pickle.dumps((args, kwargs)),
                    encoder_cache_enabled=(
                        llm.args.multimodal_config.encoder_cache_max_bytes > 0
                    ),
                )
        raise RuntimeError(
            "The LLM did not build its input processor with create_input_processor, "
            "so preprocessing processes cannot build the same one"
        )


def build_input_processor(spec: InputProcessorSpec) -> Processor:
    """Build the LLM's hashing input processor in a pool process."""
    # Skip TensorRT-LLM's CUDA library initialization. It runs when tensorrt_llm
    # is first imported, so these imports must follow the assignment.
    os.environ["TRT_LLM_NO_LIB_INIT"] = "1"
    import torch
    from tensorrt_llm.inputs import (
        create_input_processor,
        create_input_processor_with_hash,
    )

    torch.set_num_threads(TORCH_THREADS_PER_PROCESS)
    # Return tensors through named shared-memory files. The default strategy
    # passes a file descriptor per tensor over a socket, and that handshake
    # stalls whenever the worker's event loop holds the GIL.
    torch.multiprocessing.set_sharing_strategy("file_system")
    args, kwargs = pickle.loads(spec.arguments)
    processor = create_input_processor(*args, **kwargs)
    return create_input_processor_with_hash(
        processor, encoder_cache_enabled=spec.encoder_cache_enabled
    )


class InProcessLock:
    """Lets one thread at a time run the part of preprocessing that stays in the
    worker process, which shares one input processor and tokenizer. A thread
    holds it while it preprocesses a request and gives it up while it waits for
    a pool process."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._holder = threading.local()

    @contextlib.contextmanager
    def held(self) -> Iterator[None]:
        with self._lock:
            self._holder.holds = True
            try:
                yield
            finally:
                self._holder.holds = False

    @contextlib.contextmanager
    def released(self) -> Iterator[None]:
        """Give the lock up for the block if this thread holds it."""
        if not getattr(self._holder, "holds", False):
            yield
            return
        self._holder.holds = False
        self._lock.release()
        try:
            yield
        finally:
            self._lock.acquire()
            self._holder.holds = True


def _init_process(
    build: Callable[[], Processor], ready_barrier: multiprocessing.synchronize.Barrier
) -> None:
    # The worker process handles interrupts and stops the pool.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    # spawn passes inheritable pipes, including the write end of the process
    # sentinel. If torch_shm_manager inherits it on exec, the executor cannot
    # detect a worker that dies after returning its first tensor.
    if sys.platform == "linux":
        with os.scandir("/proc/self/fd") as descriptors:
            for entry in descriptors:
                fd = int(entry.name)
                if fd > 2:
                    os.set_inheritable(fd, False)
    _state.processor = build()
    _state.ready_barrier = ready_barrier


def _ready(timeout_s: float) -> int:
    # Every process waits here until all have built their processor, so each
    # process takes exactly one of these tasks.
    _state.ready_barrier.wait(timeout_s)
    return os.getpid()


@contextlib.contextmanager
def shm_allocation(storage: Any, *, named: bool = True) -> Iterator[None]:
    """Keep concurrent preprocessing exports from spending the same free space."""
    if sys.platform != "linux" or storage.is_shared():
        yield
        return

    # PyTorch can leak an fd on ENOSPC. Lock through allocation, across both
    # threads and processes. A fresh open per export makes flock independent
    # for each caller and lets the kernel release it on abrupt worker exit.
    fd = os.open("/dev/shm", os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        stats = os.statvfs(fd)
        # Named storage includes a 64-byte reference count header.
        if storage.nbytes() + (64 if named else 0) > stats.f_bavail * stats.f_frsize:
            raise RuntimeError("No space left on device for preprocessing (/dev/shm)")
        yield
    finally:
        os.close(fd)


def _shared_copy(storage: Any, *, named: bool) -> Any:
    """Reserve storage under the lock, then copy in parallel with other workers."""
    import torch

    if storage.is_shared():
        return storage
    allocate = (
        torch.UntypedStorage._new_using_filename_cpu
        if named
        else torch.UntypedStorage._new_using_fd_cpu
    )
    with shm_allocation(storage, named=named):
        shared = allocate(storage.nbytes())

    # Tensor.copy_ releases the GIL during the copy. UntypedStorage.copy_
    # serializes the preprocessing threads on large video inputs.
    def as_bytes(data):
        return torch.empty(0, dtype=torch.uint8, device="cpu").set_(data)

    as_bytes(shared).copy_(as_bytes(storage))
    return shared


def _open_input_storage(path: str, size: int) -> Any:
    import torch

    return torch.UntypedStorage.from_file(path, shared=True, nbytes=size)


@contextlib.contextmanager
def _serialize_request(
    inputs: Any, sampling_params: Any
) -> Iterator[tuple[Any, Any] | bytes]:
    """Keep anonymous video mappings alive until the pool call completes.

    The default queue reducer hands each fd to a resource sharer. If a later
    storage fails, no receiver will ever claim those fds. Here each side owns
    just its own mapping, with no reference in transit to roll back.
    """
    request = (inputs, sampling_params)
    torch = sys.modules.get("torch")
    # Only tensor-backed video needs the custom reducer. Leave PIL images
    # and NumPy audio/video on the queue's single serialization path.
    media = inputs.get("multi_modal_data") if isinstance(inputs, dict) else None
    if (
        torch is None
        or not media
        or not any(
            isinstance(video.frames[0], torch.Tensor)
            for video in media.get("video", ())
        )
    ):
        yield request
        return

    mappings = []

    def borrow(storage):
        # Open the parent's anonymous mapping directly. Unlike a named
        # PyTorch reference, the child's mapping disappears even on SIGKILL.
        shared = _shared_copy(storage, named=False)
        mappings.append(shared)
        fd, size = shared._share_fd_cpu_()
        return _open_input_storage, (f"/proc/{os.getpid()}/fd/{fd}", size)

    buffer = io.BytesIO()
    pickler = ForkingPickler(buffer)
    pickler.dispatch_table[torch.UntypedStorage] = borrow
    try:
        pickler.dump(request)
        yield buffer.getvalue()
    finally:
        mappings.clear()


def _serialize_result(result: Any) -> bytes:
    """Undo PyTorch's named-storage exports if a later reducer fails."""
    buffer = io.BytesIO()
    pickler = ForkingPickler(buffer)
    # The processor imports torch after setting TRT_LLM_NO_LIB_INIT. Keep
    # simple processors that do not use tensors independent of torch.
    torch = sys.modules.get("torch")
    with contextlib.ExitStack() as cleanup:
        if (
            torch is not None
            and torch.multiprocessing.get_sharing_strategy() == "file_system"
        ):
            reduce_storage = pickler.dispatch_table[torch.UntypedStorage]

            def export(storage):
                shared = _shared_copy(storage, named=True)
                reduced = reduce_storage(shared)
                cleanup.callback(shared._shared_decref)
                return reduced

            pickler.dispatch_table[torch.UntypedStorage] = export
        pickler.dump(result)
        serialized = buffer.getvalue()
        cleanup.pop_all()
        return serialized


def _process(request: tuple[Any, Any] | bytes) -> bytes:
    inputs, sampling_params = (
        pickle.loads(request) if isinstance(request, bytes) else request
    )
    # The processor may set sampling parameters, as Whisper's caps max_tokens. It
    # runs on a copy, so the fields it sets are returned with the result.
    fields = (
        [field.name for field in dataclasses.fields(sampling_params)]
        if dataclasses.is_dataclass(sampling_params)
        else []
    )
    before = {name: getattr(sampling_params, name) for name in fields}
    # Processing errors are returned rather than raised, so the caller can tell
    # them apart from failures to pickle the request or its result.
    try:
        processed = _state.processor(inputs, sampling_params)
    except Exception as e:
        return _serialize_result((None, {}, e))
    changed = {
        name: value
        for name in fields
        if (value := getattr(sampling_params, name)) is not before[name]
    }
    return _serialize_result((processed, changed, None))


class PreprocessPool:
    """Runs a hashing input processor in ``num_processes`` spawned processes.

    Processing errors are raised to the caller, and sampling parameters that the
    processor sets are copied to the caller's. A request or result that cannot be
    pickled is processed in this process by ``local`` instead, and so is every
    request once a pool process has died. A caller holding ``in_process`` gives
    it up while a pool process works on its request.
    """

    def __init__(
        self,
        num_processes: int,
        build: Callable[[], Processor],
        local: Processor,
        in_process: Optional[InProcessLock] = None,
    ) -> None:
        self._num_processes = num_processes
        self._local = local
        self._in_process = in_process if in_process is not None else InProcessLock()
        self._fallback_logged = False
        self._bypass_logged = False
        self._broken = False
        self._broken_lock = threading.Lock()
        # How many times TensorRT-LLM looked up the routed processor on each thread.
        self._lookups = threading.local()
        self._restore: Optional[Callable[[], None]] = None
        # Forking would copy the worker's CUDA, MPI and thread state. Spawned
        # processes started under ``python -m`` do not re-run the main module.
        mp_context = multiprocessing.get_context("spawn")
        self._executor = concurrent.futures.ProcessPoolExecutor(
            max_workers=num_processes,
            mp_context=mp_context,
            initializer=_init_process,
            initargs=(build, mp_context.Barrier(num_processes)),
        )

    @classmethod
    def start(
        cls,
        llm_module: ModuleType,
        llm: Any,
        processor_calls: list[ProcessorCall],
        num_processes: int,
        in_process: Optional[InProcessLock] = None,
    ) -> "PreprocessPool":
        """Start a pool and route ``llm``'s multimodal input processing to it.

        ``llm_module`` is the module whose ``create_input_processor_with_hash``
        TensorRT-LLM's LLM calls to process each multimodal request.
        ``processor_calls`` are the create_input_processor calls recorded while
        the LLM was built.
        """
        spec = InputProcessorSpec.from_llm(llm, processor_calls)
        local = llm_module.create_input_processor_with_hash(
            llm.input_processor, encoder_cache_enabled=spec.encoder_cache_enabled
        )
        build = functools.partial(build_input_processor, spec)
        pool = cls(num_processes, build, local, in_process)
        try:
            pool.wait_until_ready()
        except BaseException:
            pool.terminate()
            raise
        pool.route(llm_module, llm.input_processor, spec.encoder_cache_enabled)
        logger.info("Multimodal input processing runs in %d processes", num_processes)
        return pool

    def wait_until_ready(self, timeout_s: float = STARTUP_TIMEOUT_S) -> set[int]:
        """Start the processes, wait until each has built its processor and
        return their process ids."""
        futures = [
            self._executor.submit(_ready, timeout_s) for _ in range(self._num_processes)
        ]
        _, not_done = concurrent.futures.wait(futures, timeout=timeout_s)
        if not_done:
            raise TimeoutError(
                "Multimodal preprocessing processes did not start within "
                f"{timeout_s:.0f} s"
            )
        return {future.result() for future in futures}

    def route(
        self, llm_module: ModuleType, input_processor: Any, encoder_cache_enabled: bool
    ) -> None:
        """Send ``input_processor``'s hashing processor to this pool until close."""
        original = llm_module.create_input_processor_with_hash

        def create_input_processor_with_hash(processor, *args, **kwargs):
            # Other processors keep the in-process path.
            if processor is not input_processor:
                return original(processor, *args, **kwargs)
            self._lookups.count = self.lookups_on_this_thread() + 1
            if (
                args
                or kwargs.keys() - {"encoder_cache_enabled"}
                or kwargs.get("encoder_cache_enabled", False) != encoder_cache_enabled
            ):
                log = logger.debug if self._bypass_logged else logger.warning
                self._bypass_logged = True
                log(
                    "TensorRT-LLM hashed the input processor with arguments the "
                    "preprocessing processes were not built for (%s, %s); "
                    "processing multimodal requests in the worker process",
                    args,
                    kwargs,
                )
                return original(processor, *args, **kwargs)
            return self

        setattr(
            llm_module,
            "create_input_processor_with_hash",
            create_input_processor_with_hash,
        )
        self._restore = functools.partial(
            setattr, llm_module, "create_input_processor_with_hash", original
        )

    def lookups_on_this_thread(self) -> int:
        """How many times TensorRT-LLM looked up the routed processor on the
        calling thread."""
        return getattr(self._lookups, "count", 0)

    def __call__(self, inputs: Any, sampling_params: Any) -> Any:
        if self._broken:
            return self._local(inputs, sampling_params)
        try:
            with self._in_process.released(), _serialize_request(
                inputs, sampling_params
            ) as request:
                future = self._executor.submit(_process, request)
                processed, changed, error = pickle.loads(future.result())
        except BrokenProcessPool:
            self._mark_broken()
            return self._local(inputs, sampling_params)
        except (pickle.PicklingError, TypeError, AttributeError) as e:
            # The request or its result could not be pickled.
            log = logger.debug if self._fallback_logged else logger.warning
            self._fallback_logged = True
            log(
                "A multimodal request could not be sent to a preprocessing process "
                "(%s); processing it in the worker process",
                e,
            )
            return self._local(inputs, sampling_params)
        if error is not None:
            raise error
        # The processor ran on a copy of the sampling parameters.
        for name, value in changed.items():
            setattr(sampling_params, name, value)
        return processed

    def _mark_broken(self) -> None:
        with self._broken_lock:
            if self._broken:
                return
            self._broken = True
        # The executor stops its remaining processes itself once it is broken.
        logger.error(
            "A multimodal preprocessing process exited; processing multimodal "
            "requests in the worker process from now on"
        )

    def close(self) -> None:
        """Restore in-process input processing and stop the processes once they
        finish their work."""
        if self._restore is not None:
            self._restore()
            self._restore = None
        self._executor.shutdown(wait=False, cancel_futures=True)

    def terminate(self, timeout_s: float = TERMINATE_TIMEOUT_S) -> None:
        """Restore in-process input processing and stop the processes without
        waiting for their work, killing any still running after ``timeout_s``."""
        # The executor exposes its processes only privately and drops them on
        # shutdown.
        processes = list((self._executor._processes or {}).values())
        self.close()
        for process in processes:
            process.terminate()
        deadline = time.monotonic() + timeout_s
        for process in processes:
            process.join(max(0.0, deadline - time.monotonic()))
            if process.is_alive():
                process.kill()
                process.join(timeout_s)
