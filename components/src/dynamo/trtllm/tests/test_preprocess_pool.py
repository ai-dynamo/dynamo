# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the multimodal preprocessing process pool.

Pool processes here run standard-library callables, or functions of this module,
in place of TensorRT-LLM input processors, so no TensorRT-LLM install, model, or
GPU is needed.
"""

import dataclasses
import fcntl
import functools
import logging
import multiprocessing
import operator
import os
import pickle
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import resource_sharer
from types import SimpleNamespace
from unittest import mock

import pytest

from dynamo.trtllm.preprocess_pool import (
    InProcessLock,
    InputProcessorSpec,
    PreprocessPool,
    _serialize_result,
    _shared_copy,
    record_input_processor_calls,
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.trtllm,
    pytest.mark.multimodal,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]

# Pool processes unpickle builders and processors by reference, so they are
# builtins or are defined at the top level of this module.
_BUILD = functools.partial(operator.itemgetter(0), [operator.add])


@dataclasses.dataclass(slots=True)
class _SamplingParams:
    max_tokens: int
    stop: list[str]


def _cap_max_tokens(inputs, sampling_params):
    """A processor that caps max_tokens in place, as Whisper's does."""
    sampling_params.max_tokens = min(sampling_params.max_tokens, 444)
    return inputs


def _sleep(seconds, sampling_params):
    """A processor that takes ``seconds`` to return them."""
    time.sleep(seconds)
    return seconds


@pytest.fixture
def local():
    return mock.Mock(return_value="in-process")


@pytest.fixture
def pool(local):
    pool = PreprocessPool(2, _BUILD, local)
    yield pool
    pool.close()


def _module():
    return SimpleNamespace(
        create_input_processor_with_hash=mock.Mock(return_value="in-process")
    )


def _llm(encoder_cache_max_bytes=0):
    return SimpleNamespace(
        input_processor=object(),
        args=SimpleNamespace(
            multimodal_config=SimpleNamespace(
                encoder_cache_max_bytes=encoder_cache_max_bytes
            )
        ),
    )


def _calls(llm):
    """The create_input_processor call that built ``llm``'s input processor."""
    return [(("model-dir", {"vocab": 3}), {}, llm.input_processor)]


@pytest.mark.timeout(60)
def test_every_process_is_ready_before_requests_are_processed(pool, local):
    assert len(pool.wait_until_ready()) == 2

    assert pool([1], [2]) == [1, 2]
    local.assert_not_called()


@pytest.mark.timeout(60)
def test_processing_error_is_raised_without_local_retry(pool, local):
    with pytest.raises(TypeError, match="unsupported operand"):
        pool(1, "a")
    local.assert_not_called()


@pytest.mark.timeout(60)
def test_unpicklable_request_is_processed_locally(pool, local):
    request = threading.Lock()

    assert pool(request, None) == "in-process"
    local.assert_called_once_with(request, None)


@pytest.mark.skipif(sys.platform != "linux", reason="uses Linux /dev/shm")
@pytest.mark.timeout(60)
def test_failed_video_transfer_leaves_no_unclaimed_storage(local):
    import torch

    # A second storage that cannot fit must not leave the first one in
    # multiprocessing's resource sharer. Fail before allocating the second.
    first = torch.arange(8).view(2, 4)
    second = torch.zeros(32)
    videos = [SimpleNamespace(frames=list(first)), SimpleNamespace(frames=[second])]
    request = {"multi_modal_data": {"video": videos}}
    build = functools.partial(operator.itemgetter(0), [_read_video])
    pool = PreprocessPool(1, build, local)
    try:
        pool.wait_until_ready()
        with (
            mock.patch.object(
                os, "statvfs", return_value=SimpleNamespace(f_bavail=1, f_frsize=64)
            ),
            mock.patch.object(resource_sharer, "DupFd") as duplicate,
            mock.patch.object(
                torch.UntypedStorage,
                "_new_using_fd_cpu",
                wraps=torch.UntypedStorage._new_using_fd_cpu,
            ) as allocate,
        ):
            with pytest.raises(RuntimeError, match="No space"):
                pool(request, None)
            allocate.assert_called_once_with(first.untyped_storage().nbytes())
            duplicate.assert_not_called()

        # The next transfer works and preserves the views into the first clip.
        assert pool(request, None) == (list(range(4, 8)), True)
        local.assert_not_called()
    finally:
        pool.close()


def _read_video(inputs, sampling_params):
    left, right = inputs["multi_modal_data"]["video"][0].frames
    return right.tolist(), left.untyped_storage() is right.untyped_storage()


@pytest.mark.skipif(sys.platform != "linux", reason="uses Linux /dev/shm")
def test_result_rechecks_space_after_concurrent_video_allocation(monkeypatch):
    import torch

    # The mount can fit either export but not both. Pause the video allocation
    # until the result exporter is competing for that same block.
    free = SimpleNamespace(f_bavail=1, f_frsize=4096)
    allocating, competing = threading.Event(), threading.Event()
    allocate = torch.UntypedStorage._new_using_fd_cpu
    flock = fcntl.flock

    def reserve(size):
        allocating.set()
        assert competing.wait(timeout=5)
        storage = allocate(size)
        free.f_bavail = 0
        return storage

    def lock(fd, operation):
        if allocating.is_set():
            competing.set()
        flock(fd, operation)

    monkeypatch.setattr(os, "statvfs", lambda fd: free)
    monkeypatch.setattr(fcntl, "flock", lock)
    monkeypatch.setattr(torch.UntypedStorage, "_new_using_fd_cpu", reserve)
    data = torch.ones(32).untyped_storage()
    with ThreadPoolExecutor(1) as executor:
        video = executor.submit(_shared_copy, data, named=False)
        assert allocating.wait(timeout=5)
        with pytest.raises(RuntimeError, match="No space"):
            _shared_copy(data, named=True)
        assert bytes(video.result()) == bytes(data)


def test_failed_pool_result_serialization_releases_earlier_storage(monkeypatch):
    import torch

    monkeypatch.setattr(
        torch.multiprocessing, "get_sharing_strategy", lambda: "file_system"
    )
    released = []
    decref = torch.UntypedStorage._shared_decref

    def release(storage):
        released.append(storage)
        return decref(storage)

    monkeypatch.setattr(torch.UntypedStorage, "_shared_decref", release)
    pixels = torch.ones(1)
    with pytest.raises(TypeError, match="pickle"):
        _serialize_result((pixels, threading.Lock()))
    (exported,) = released
    assert exported.is_shared()
    assert bytes(exported) == bytes(pixels.untyped_storage())


@pytest.mark.timeout(60)
def test_sampling_params_set_by_the_processor_reach_the_caller(local):
    build = functools.partial(operator.itemgetter(0), [_cap_max_tokens])
    pool = PreprocessPool(1, build, local)
    try:
        stop = ["</s>"]
        sampling_params = _SamplingParams(max_tokens=1000, stop=stop)

        assert pool("inputs", sampling_params) == "inputs"
        assert sampling_params.max_tokens == 444
        # Fields the processor did not set keep their objects.
        assert sampling_params.stop is stop
    finally:
        pool.close()


@pytest.mark.timeout(60)
def test_a_caller_gives_up_the_in_process_lock_while_a_process_works(local):
    in_process = InProcessLock()
    build = functools.partial(operator.itemgetter(0), [_sleep])
    pool = PreprocessPool(1, build, local, in_process)
    try:
        pool.wait_until_ready()
        holding, returned = threading.Event(), threading.Event()

        def preprocess():
            with in_process.held():
                holding.set()
                assert pool(2.0, None) == 2.0
                returned.set()

        caller = threading.Thread(target=preprocess)
        caller.start()
        assert holding.wait(timeout=10)
        # The lock is free while the pool process works on the request.
        with in_process.held():
            taken_while_processing = not returned.is_set()
        caller.join(timeout=30)
        assert taken_while_processing
        assert returned.is_set()
    finally:
        pool.close()


@pytest.mark.timeout(60)
def test_requests_run_in_process_once_a_pool_process_dies(local, caplog):
    pool = PreprocessPool(1, _BUILD, local)
    try:
        (pid,) = pool.wait_until_ready()
        os.kill(pid, signal.SIGKILL)

        with caplog.at_level(logging.ERROR, logger="dynamo.trtllm.preprocess_pool"):
            assert pool([1], [2]) == "in-process"
            assert pool([3], [4]) == "in-process"
    finally:
        pool.close()
    assert local.call_args_list == [mock.call([1], [2]), mock.call([3], [4])]
    assert [r.message for r in caplog.records].count(
        "A multimodal preprocessing process exited; processing multimodal "
        "requests in the worker process from now on"
    ) == 1


def _build_crashing_video_processor():
    import torch

    torch.multiprocessing.set_sharing_strategy("file_system")

    def process(inputs, sampling_params):
        if inputs is None:
            return torch.ones(1)
        assert inputs["multi_modal_data"]["video"][0].frames[0].item() == 7
        os._exit(1)

    return process


@pytest.mark.skipif(sys.platform != "linux", reason="uses Linux shared storage")
@pytest.mark.timeout(60)
def test_worker_death_with_borrowed_video_after_tensor_result(local):
    import torch

    frame = torch.tensor([7])
    request = {"multi_modal_data": {"video": [SimpleNamespace(frames=[frame])]}}
    pool = PreprocessPool(1, _build_crashing_video_processor, local)
    try:
        # Start torch_shm_manager before the worker exits with a live mapping.
        assert pool(None, None).item() == 1
        before = set(os.listdir("/dev/shm"))
        assert pool(request, None) == "in-process"
        local.assert_called_once_with(request, None)
        assert frame.item() == 7
        # No named storage from the interrupted import remains in /dev/shm.
        assert not any(
            name.startswith(f"torch_{os.getpid()}_")
            for name in set(os.listdir("/dev/shm")) - before
        )
    finally:
        pool.close()


@pytest.mark.timeout(60)
def test_startup_failure_is_raised(local):
    pool = PreprocessPool(1, functools.partial(int, "not a number"), local)
    try:
        with pytest.raises(BrokenProcessPool):
            pool.wait_until_ready()
    finally:
        pool.close()


@pytest.mark.timeout(60)
def test_terminate_stops_processes_that_are_still_starting(local):
    started_before = set(multiprocessing.active_children())
    # Building the processor takes longer than the test may run.
    pool = PreprocessPool(1, functools.partial(time.sleep, 120), local)
    with pytest.raises(TimeoutError):
        pool.wait_until_ready(timeout_s=0.5)
    processes = set(multiprocessing.active_children()) - started_before
    assert processes

    pool.terminate()

    # The executor also reaps its processes, which can make is_alive() report a
    # reaped process as alive, so ask the OS.
    for process in processes:
        with pytest.raises(ProcessLookupError):
            os.kill(process.pid, 0)


def test_routes_only_the_llm_input_processor(pool):
    module = _module()
    original = module.create_input_processor_with_hash
    processor, other = object(), object()
    pool.route(module, processor, encoder_cache_enabled=True)
    create = module.create_input_processor_with_hash

    assert create(processor, encoder_cache_enabled=True) is pool
    assert create(other, encoder_cache_enabled=True) == "in-process"
    assert create(processor) == "in-process"
    assert create(processor, "hasher", encoder_cache_enabled=True) == "in-process"
    assert create(processor, hash_lib="hasher") == "in-process"
    assert original.call_args_list == [
        mock.call(other, encoder_cache_enabled=True),
        mock.call(processor),
        mock.call(processor, "hasher", encoder_cache_enabled=True),
        mock.call(processor, hash_lib="hasher"),
    ]


def test_counts_lookups_of_the_routed_processor_per_thread(pool):
    module = _module()
    processor, other = object(), object()
    pool.route(module, processor, encoder_cache_enabled=False)
    create = module.create_input_processor_with_hash

    create(processor)
    create(other)
    create(processor, encoder_cache_enabled=True)
    other_thread = []
    thread = threading.Thread(
        target=lambda: other_thread.append(pool.lookups_on_this_thread())
    )
    thread.start()
    thread.join()

    assert pool.lookups_on_this_thread() == 2
    assert other_thread == [0]


def test_warns_once_when_the_llm_input_processor_is_hashed_differently(pool, caplog):
    module = _module()
    processor = object()
    pool.route(module, processor, encoder_cache_enabled=True)
    create = module.create_input_processor_with_hash

    with caplog.at_level(logging.DEBUG, logger="dynamo.trtllm.preprocess_pool"):
        create(processor)
        create(processor, hash_lib="hasher")
        create(object(), encoder_cache_enabled=True)

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "processing multimodal requests in the worker process" in (
        warnings[0].getMessage()
    )


def test_start_routes_once_the_processes_are_ready():
    module, llm = _module(), _llm()
    original = module.create_input_processor_with_hash
    with mock.patch.object(PreprocessPool, "wait_until_ready") as wait_until_ready:
        pool = PreprocessPool.start(module, llm, _calls(llm), 2)
    try:
        wait_until_ready.assert_called_once_with()
        original.assert_called_once_with(
            llm.input_processor, encoder_cache_enabled=False
        )
        routed = module.create_input_processor_with_hash(
            llm.input_processor, encoder_cache_enabled=False
        )
        assert routed is pool
    finally:
        pool.close()
    assert module.create_input_processor_with_hash is original


def test_start_does_not_route_when_the_processes_fail():
    module, llm = _module(), _llm()
    original = module.create_input_processor_with_hash
    with (
        mock.patch.object(
            PreprocessPool, "wait_until_ready", side_effect=TimeoutError("slow")
        ),
        mock.patch.object(PreprocessPool, "terminate") as terminate,
    ):
        with pytest.raises(TimeoutError):
            PreprocessPool.start(module, llm, _calls(llm), 2)

    # Processes that may still be starting are stopped rather than waited for.
    terminate.assert_called_once_with()
    assert module.create_input_processor_with_hash is original


def test_records_input_processor_calls_until_the_block_ends():
    module = SimpleNamespace(create_input_processor=mock.Mock(return_value="built"))
    original = module.create_input_processor
    with record_input_processor_calls(module) as calls:
        assert module.create_input_processor("model-dir", tokenizer=None) == "built"
    module.create_input_processor("other-dir")

    assert calls == [(("model-dir",), {"tokenizer": None}, "built")]
    assert module.create_input_processor is original


@pytest.mark.parametrize("encoder_cache_max_bytes", [0, 1024])
def test_spec_takes_the_call_that_built_the_llm_input_processor(
    encoder_cache_max_bytes,
):
    llm = _llm(encoder_cache_max_bytes)
    args = ("model-dir", {"vocab": 3}, "HF")
    # Arguments this module does not know about are passed on as well.
    kwargs = {"trust_remote_code": False, "vision_gpu_normalize": True}
    calls = [(("draft-dir",), {}, object()), (args, kwargs, llm.input_processor)]
    spec = InputProcessorSpec.from_llm(llm, calls)

    assert pickle.loads(spec.arguments) == (args, kwargs)
    assert spec.encoder_cache_enabled is (encoder_cache_max_bytes > 0)


def test_spec_needs_the_call_that_built_the_llm_input_processor():
    llm = _llm()
    with pytest.raises(RuntimeError, match="did not build its input processor"):
        InputProcessorSpec.from_llm(llm, [(("model-dir",), {}, object())])
