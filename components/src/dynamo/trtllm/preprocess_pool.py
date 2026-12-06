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
import functools
import logging
import multiprocessing.context
import multiprocessing.spawn
import multiprocessing.synchronize
import os
import pickle
import signal
import threading
import time
from collections.abc import Callable, Iterator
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


# Set on a thread while it starts a pool process.
_starting = threading.local()


class _PoolPreparationData:
    """Wraps multiprocessing.spawn.get_preparation_data to leave out the parent's
    main module for the pool processes that the calling thread starts."""

    def __init__(self, get_preparation_data: Callable[[str], dict[str, Any]]) -> None:
        self._get_preparation_data = get_preparation_data

    def __call__(self, name: str) -> dict[str, Any]:
        data = self._get_preparation_data(name)
        if getattr(_starting, "pool_process", False):
            data.pop("init_main_from_name", None)
            data.pop("init_main_from_path", None)
        return data


class _SpawnProcess(multiprocessing.context.SpawnProcess):
    """A spawned process that does not re-run the parent's main module, which
    may import TensorRT-LLM or start serving."""

    @staticmethod
    def _Popen(process_obj):
        # Popen reads the preparation data while it starts the child. The wrapper
        # is installed once and acts only on this thread, so processes that other
        # threads start keep the main module.
        get_preparation_data = multiprocessing.spawn.get_preparation_data
        if not isinstance(get_preparation_data, _PoolPreparationData):
            multiprocessing.spawn.get_preparation_data = _PoolPreparationData(
                get_preparation_data
            )
        _starting.pool_process = True
        try:
            return multiprocessing.context.SpawnProcess._Popen(process_obj)
        finally:
            _starting.pool_process = False


class _SpawnContext(multiprocessing.context.SpawnContext):
    Process = _SpawnProcess


def _init_process(
    build: Callable[[], Processor], ready_barrier: multiprocessing.synchronize.Barrier
) -> None:
    # The worker process handles interrupts and stops the pool.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _state.processor = build()
    _state.ready_barrier = ready_barrier


def _ready(timeout_s: float) -> int:
    # Every process waits here until all have built their processor, so each
    # process takes exactly one of these tasks.
    _state.ready_barrier.wait(timeout_s)
    return os.getpid()


def _process(
    inputs: Any, sampling_params: Any
) -> tuple[Any, dict[str, Any], Optional[Exception]]:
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
        return None, {}, e
    changed = {
        name: value
        for name in fields
        if (value := getattr(sampling_params, name)) is not before[name]
    }
    return processed, changed, None


class PreprocessPool:
    """Runs a hashing input processor in ``num_processes`` spawned processes.

    Processing errors are raised to the caller, and sampling parameters that the
    processor sets are copied to the caller's. A request or result that cannot be
    pickled is processed in this process by ``local`` instead.
    """

    def __init__(
        self, num_processes: int, build: Callable[[], Processor], local: Processor
    ) -> None:
        self._num_processes = num_processes
        self._local = local
        self._fallback_logged = False
        self._bypass_logged = False
        self._restore: Optional[Callable[[], None]] = None
        # Forking would copy the worker's CUDA, MPI and thread state.
        mp_context = _SpawnContext()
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
        pool = cls(num_processes, build, local)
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

    def __call__(self, inputs: Any, sampling_params: Any) -> Any:
        future = self._executor.submit(_process, inputs, sampling_params)
        try:
            processed, changed, error = future.result()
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
