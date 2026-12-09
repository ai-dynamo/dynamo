# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load diff: writer-side selection and where the descriptor is stored."""

from types import SimpleNamespace

import pytest
from _deps import HAS_GMS, HAS_TORCH

if not HAS_GMS or not HAS_TORCH:
    pytest.skip("GMS and Torch are required", allow_module_level=True)

import torch
from gpu_memory_service.integrations.vllm.load_diff import writer

pytestmark = [
    pytest.mark.pre_merge,
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.none,
]


def _config(extra):
    return SimpleNamespace(load_config=SimpleNamespace(model_loader_extra_config=extra))


def test_option_selects_load_diff_and_rejects_unknown_modes():
    assert writer.selected(_config({"gms_reconstruction_mode": "load_diff"}))
    assert not writer.selected(_config({}))
    assert not writer.selected(_config(None))
    with pytest.raises(ValueError, match="gms_reconstruction_mode"):
        writer.selected(_config({"gms_reconstruction_mode": "glm"}))


def test_descriptor_goes_on_an_allocation_a_parameter_lives_in():
    model = torch.nn.Linear(2, 2)
    workspace = torch.zeros(64)
    mappings = {
        workspace.data_ptr(): SimpleNamespace(
            aligned_size=workspace.nbytes, allocation_id="workspace"
        ),
        model.weight.data_ptr(): SimpleNamespace(
            aligned_size=model.weight.nbytes, allocation_id="weight"
        ),
    }
    manager = SimpleNamespace(mappings=mappings)
    assert writer.descriptor_allocation(manager, model) == "weight"
    with pytest.raises(RuntimeError, match="parameter in GMS memory"):
        writer.descriptor_allocation(SimpleNamespace(mappings={}), model)


def test_vllm_shard_records_are_cleared_before_the_final_snapshot():
    """vLLM 0.34 leaves them filled on quantized models; a reader loads nothing."""
    loaded = torch.nn.Linear(2, 2)
    loaded.loaded_shard_ids = {"weight": {0, 1}, "weight_scale": {0, 1}}
    plain = torch.nn.Linear(2, 2)

    writer.forget_load_records(torch.nn.Sequential(loaded, plain))

    assert loaded.loaded_shard_ids == {}
    assert "loaded_shard_ids" not in vars(plain)


class _Method:
    def __init__(self, supported):
        self.supports_pre_processed_weights = supported


def test_only_quant_methods_without_a_pre_processed_path_are_signed():
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2))
    model[0].quant_method = _Method(False)
    model[1].quant_method = _Method(True)

    assert set(writer.unrebuilt_states(model)) == {"0"}
