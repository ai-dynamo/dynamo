# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check router worker log isolation without loading an engine or a model."""

import logging

import pytest

from tests.router.test_router_e2e_with_sglang import SGLangProcess
from tests.router.test_router_e2e_with_trtllm import TRTLLMProcess
from tests.router.test_router_e2e_with_vllm import VLLMProcess
from tests.router.test_router_e2e_with_vllm_xpu import XPUVLLMProcess

pytestmark = [
    pytest.mark.parallel,
    pytest.mark.gpu_0,
    pytest.mark.unit,
    pytest.mark.pre_merge,
    pytest.mark.timeout(30),
]


@pytest.mark.parametrize(
    "process_cls,process_kwargs",
    [
        (VLLMProcess, {}),
        (VLLMProcess, {"disaggregation_mode": "prefill"}),
        (SGLangProcess, {}),
        (SGLangProcess, {"disaggregation_mode": "prefill"}),
        (TRTLLMProcess, {}),
        (XPUVLLMProcess, {}),
    ],
)
def test_router_workers_preserve_logs_and_timeout_diagnostics(
    request, tmp_path, caplog, monkeypatch, process_cls, process_kwargs
):
    # Fixture construction maps device indices, but these children use no device.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setenv("ZE_AFFINITY_MASK", "0,1")
    workers = process_cls(request, num_workers=2, **process_kwargs)
    workers.init_delay_seconds = 0
    workers.cleanup_delay_seconds = 0
    workers.wait_for_ready_before_next_launch = True
    for index, worker in enumerate(workers.worker_processes):
        marker = f"output from worker {index}"
        worker.command = [
            "python3",
            "-u",
            "-c",
            f"import signal; print({marker!r}); signal.pause()",
        ]
        worker.log_dir = str(tmp_path / worker.log_dir)
        worker.health_check_ports = []
        worker.health_check_urls = []
        worker.health_check_funcs = [
            lambda remaining_timeout, worker=worker, marker=marker: (
                marker in worker.read_logs()
            )
        ]
        worker.timeout = 5

    with workers:
        first, second = workers.worker_processes
        assert first.log_path != second.log_path
        assert first.read_logs().strip() == "[PYTHON3] output from worker 0"
        assert second.read_logs().strip() == "[PYTHON3] output from worker 1"

        second.health_check_funcs = [lambda: False]
        caplog.clear()
        with caplog.at_level(logging.ERROR):
            with pytest.raises(RuntimeError, match="FAILED: Custom health check"):
                second._check_funcs(0)
        messages = [record.getMessage() for record in caplog.records]
        assert "[PYTHON3] output from worker 1" in messages
        assert "[PYTHON3] output from worker 0" not in messages
