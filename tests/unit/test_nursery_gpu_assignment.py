# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Temporary reviewer-requested GPU-free checks; remove after remote CI passes."""

import dataclasses
import importlib

import pytest

from tests.utils.gpu_args import map_cuda_visible_devices

pytestmark = [pytest.mark.unit, pytest.mark.gpu_0, pytest.mark.pre_merge]


@pytest.mark.parametrize(
    "assignment,indices,expected",
    [
        (None, [0, 1], "0,1"),
        ("2,3", [0, 1], "2,3"),
        (
            " GPU-abbreviated , MIG-GPU-example/1/0 ",
            [1, 0],
            "MIG-GPU-example/1/0,GPU-abbreviated",
        ),
        ("2,-1,3", [0], "2"),
        ("2,,3", [0], "2"),
        ("2,invalid,3", [0], "2"),
    ],
)
def test_cuda_assignment_maps_only_the_visible_prefix(assignment, indices, expected):
    assert map_cuda_visible_devices(indices, assignment) == expected


@pytest.mark.parametrize(
    "assignment,index",
    [("", 0), ("-1", 0), ("2,-1,3", 1), ("2,,3", 1), ("2,invalid,3", 1)],
)
def test_cuda_assignment_rejects_hidden_devices(assignment, index):
    with pytest.raises(ValueError):
        map_cuda_visible_devices([index], assignment)


@pytest.mark.vllm
@pytest.mark.parametrize(
    "assignment,kwargs,expected",
    [
        ("1", {"single_gpu": True}, ["1", "1"]),
        ("2,3", {}, ["2", "3"]),
        ("2,3", {"num_workers": 1, "data_parallel_size": 2}, ["2,3"]),
    ],
)
def test_vllm_workers_keep_the_runner_assignment(
    request, monkeypatch, assignment, kwargs, expected
):
    from tests.router.test_router_e2e_with_vllm import VLLMProcess

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", assignment)
    process = VLLMProcess(request, **kwargs)
    assert [
        worker.env["CUDA_VISIBLE_DEVICES"] for worker in process.worker_processes
    ] == expected


@pytest.mark.sglang
@pytest.mark.parametrize("harness_name", ["cancellation", "etcd_ha"])
@pytest.mark.parametrize("num_system_ports", [2], indirect=True)
def test_sglang_fault_tolerance_workers_keep_the_runner_assignment(
    request, monkeypatch, tmp_path, harness_name, dynamo_dynamic_ports
):
    harness = importlib.import_module(
        f"tests.fault_tolerance.{harness_name}.test_sglang"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    if harness_name == "cancellation":
        prefill = harness.DynamoWorkerProcess(
            request,
            system_port=dynamo_dynamic_ports.system_ports[0],
            frontend_port=dynamo_dynamic_ports.frontend_port,
            mode="prefill",
        )
        decode = harness.DynamoWorkerProcess(
            request,
            system_port=dynamo_dynamic_ports.system_ports[1],
            frontend_port=dynamo_dynamic_ports.frontend_port,
            mode="decode",
        )
    else:
        prefill = harness.DynamoWorkerProcess(
            request, etcd_endpoints=[], mode="prefill"
        )
        decode = harness.DynamoWorkerProcess(request, etcd_endpoints=[], mode="decode")
    assert prefill.env["CUDA_VISIBLE_DEVICES"] == "2"
    assert decode.env["CUDA_VISIBLE_DEVICES"] == "3"


@pytest.mark.sglang
@pytest.mark.parametrize(
    "config_name",
    ["video_agg_fd_qwen", "mm_agg_router_qwen3.5-0.8b"],
)
@pytest.mark.parametrize("assignment", [None, "2,3", ""])
def test_sglang_multimodal_defaults_only_an_unset_assignment(
    monkeypatch, config_name, assignment
):
    from tests.serve.test_sglang import (
        sglang_config_with_cuda_assignment,
        sglang_configs,
    )

    if assignment is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", assignment)
    config = sglang_configs[config_name]
    assigned = sglang_config_with_cuda_assignment.__wrapped__(config)
    if assignment is None:
        assert assigned.env["CUDA_VISIBLE_DEVICES"] == "0"
    else:
        assert "CUDA_VISIBLE_DEVICES" not in assigned.env
        assert assigned is config


@pytest.mark.sglang
def test_sglang_multimodal_retains_an_explicit_config_assignment(monkeypatch):
    from tests.serve.test_sglang import (
        sglang_config_with_cuda_assignment,
        sglang_configs,
    )

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    config = dataclasses.replace(
        sglang_configs["video_agg_fd_qwen"], env={"CUDA_VISIBLE_DEVICES": ""}
    )
    assert sglang_config_with_cuda_assignment.__wrapped__(config) is config
