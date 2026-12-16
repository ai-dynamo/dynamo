# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Temporary CI regression requested in PR #21058; remove after CI confirms it."""

from types import SimpleNamespace

import pytest

from tests.router import test_router_e2e_with_sglang as sglang_router

pytestmark = [
    pytest.mark.router,
    pytest.mark.sglang,
    pytest.mark.pre_merge,
    pytest.mark.gpu_0,
    pytest.mark.unit,
    pytest.mark.parallel,
]


@pytest.mark.parametrize(
    "inherited,single_gpu,data_parallel_size,expected",
    [
        ("1", True, None, ["1", "1"]),
        ("3,1", False, None, ["3", "1"]),
        ("3,1,5,7", False, 2, ["3,1", "5,7"]),
    ],
)
def test_sglang_workers_keep_assigned_gpus(
    monkeypatch, request, inherited, single_gpu, data_parallel_size, expected
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", inherited)
    monkeypatch.setattr(
        sglang_router, "allocate_ports", lambda count, _: list(range(count))
    )
    monkeypatch.setattr(
        sglang_router,
        "allocate_contiguous_ports",
        lambda count, span, _: list(range(count * span)),
    )
    monkeypatch.setattr(sglang_router, "allocate_port", lambda _: 0)
    monkeypatch.setattr(sglang_router, "deallocate_ports", lambda _: None)
    monkeypatch.setattr(sglang_router, "build_gpu_mem_args", lambda _: [])
    monkeypatch.setattr(
        sglang_router, "ManagedProcess", lambda **kwargs: SimpleNamespace(**kwargs)
    )

    workers = sglang_router.SGLangProcess(
        request,
        num_workers=2,
        single_gpu=single_gpu,
        data_parallel_size=data_parallel_size,
    )

    assert [
        process.env["CUDA_VISIBLE_DEVICES"] for process in workers.worker_processes
    ] == expected
