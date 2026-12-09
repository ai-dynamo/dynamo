# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only attach: state that modules hold beyond their registered tensors."""

import pytest
from _deps import HAS_GMS, HAS_TORCH

if not HAS_GMS:
    pytest.skip(
        "gpu_memory_service package is not available in this test image",
        allow_module_level=True,
    )

if not HAS_TORCH:
    pytest.skip("torch is required", allow_module_level=True)

import torch
from gpu_memory_service.client.torch.module import (
    find_meta_tensors,
    materialize_empty_meta_tensors,
    relink_replaced_tensors,
)

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.none,
    pytest.mark.gpu_0,
]


class _Router:
    """Takes the gate's bias at construction, as vLLM's MoE routers do."""

    def __init__(self, bias: torch.Tensor):
        self.e_score_correction_bias = bias
        self.history = [bias]


class _Kernel:
    def __init__(self):
        self.workspace = torch.empty(0, device="meta")
        self.scales = {"w13": torch.empty(4, device="meta")}

    @property
    def derived(self) -> torch.Tensor:
        raise AssertionError("the walk must not run properties")


class _MoE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = torch.nn.Module()
        self.gate.e_score_correction_bias = torch.nn.Parameter(
            torch.empty(4, device="meta"), requires_grad=False
        )
        self.router = _Router(self.gate.e_score_correction_bias)
        self.kernel = _Kernel()


def _attach_gate(model: _MoE) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """What materialize_module_from_gms does to a meta parameter."""
    old = model.gate._parameters["e_score_correction_bias"]
    new = torch.nn.Parameter(torch.arange(4.0), requires_grad=False)
    model.gate._parameters["e_score_correction_bias"] = new
    return [(old, new)]


def test_relink_points_other_holders_at_the_attached_parameter():
    model = _MoE()
    replaced = _attach_gate(model)

    assert relink_replaced_tensors(model, replaced) == 2

    attached = model.gate.e_score_correction_bias
    assert model.router.e_score_correction_bias is attached
    assert model.router.history[0] is attached


def test_find_meta_tensors_reports_unattached_state_at_any_depth():
    model = _MoE()

    left = find_meta_tensors(model)

    assert "gate.e_score_correction_bias" in left
    assert "<model>|router.e_score_correction_bias" in left
    assert "<model>|kernel.scales['w13']" in left


def test_attached_and_relinked_model_leaves_only_unbuilt_state():
    model = _MoE()
    relink_replaced_tensors(model, _attach_gate(model))

    assert materialize_empty_meta_tensors(model, torch.device("cpu")) == 1

    assert model.kernel.workspace.device.type == "cpu"
    assert find_meta_tensors(model) == ["<model>|kernel.scales['w13']"]


def test_tensors_inside_tuples_are_replaced_by_rebuilding_the_tuple():
    model = torch.nn.Module()
    meta = torch.empty(2, device="meta")
    model.pair = (meta, [meta])
    attached = torch.zeros(2)

    assert relink_replaced_tensors(model, [(meta, attached)]) == 2

    assert model.pair[0] is attached
    assert model.pair[1][0] is attached


def test_empty_placeholders_in_a_tuple_are_created_on_the_device():
    """vLLM's Mamba layers hold their state-cache placeholders in a tuple."""
    model = torch.nn.Module()
    model.kv_cache = (torch.empty(0, device="meta"), torch.empty(0, device="meta"))

    assert materialize_empty_meta_tensors(model, torch.device("cpu")) == 2

    assert isinstance(model.kv_cache, tuple)
    assert find_meta_tensors(model) == []


def test_tensors_inside_sets_are_found_but_not_replaced():
    model = torch.nn.Module()
    meta = torch.empty(0, device="meta")
    model.held = frozenset([meta])

    assert materialize_empty_meta_tensors(model, torch.device("cpu")) == 0
    assert find_meta_tensors(model) == ["<model>|held[0]"]
