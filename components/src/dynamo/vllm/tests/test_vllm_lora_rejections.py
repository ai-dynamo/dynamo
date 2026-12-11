# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""vLLM's own adapter rejections must keep matching the 422 classification."""

import json

import pytest

pytest.importorskip("vllm.lora.peft_helper")

import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from vllm.config.lora import LoRAConfig  # noqa: E402
from vllm.lora.lora_model import LoRAModel  # noqa: E402
from vllm.lora.peft_helper import PEFTHelper  # noqa: E402

from dynamo.vllm.lora_state import (  # noqa: E402
    add_lora_failure,
    is_incompatible_lora_error,
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.core,
    pytest.mark.vllm,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]

_CONFIG = {"r": 8, "lora_alpha": 16, "target_modules": ["q_proj"]}


def _config_rejection(**overrides):
    with pytest.raises(ValueError) as error:
        PEFTHelper.from_dict({**_CONFIG, **overrides}).validate_legal(
            LoRAConfig(max_lora_rank=16)
        )
    return error.value


def _checkpoint_rejection(lora_dir, tensors=None):
    if tensors is not None:
        save_file(tensors, str(lora_dir / "adapter_model.safetensors"))
    with pytest.raises(ValueError) as error:
        LoRAModel.from_local_checkpoint(
            str(lora_dir),
            {"q_proj"},
            PEFTHelper.from_dict(_CONFIG),
            device="cpu",
        )
    return error.value


@pytest.fixture
def rejections(tmp_path):
    unexpected = tmp_path / "unexpected_modules"
    unexpected.mkdir()
    (unexpected / "adapter_config.json").write_text(json.dumps(_CONFIG))
    empty = tmp_path / "no_tensors"
    empty.mkdir()
    with pytest.raises(ValueError) as missing_fields:
        PEFTHelper.from_dict({"r": 8})
    return {
        "target_modules": _checkpoint_rejection(
            unexpected,
            {
                "base_model.model.model.layers.0.linear_attn.in_proj_k.lora_A.weight": (
                    torch.zeros(8, 16)
                ),
                "base_model.model.model.layers.0.linear_attn.in_proj_k.lora_B.weight": (
                    torch.zeros(16, 8)
                ),
            },
        ),
        "no_tensors": _checkpoint_rejection(empty),
        "rank_above_max": _config_rejection(r=64),
        "non_positive_rank": _config_rejection(r=0),
        "dora": _config_rejection(use_dora=True),
        "lora_bias": _config_rejection(lora_bias=True),
        "adapter_bias": _config_rejection(bias="all"),
        "missing_fields": missing_fields.value,
    }


@pytest.mark.parametrize(
    "case",
    [
        "target_modules",
        "no_tensors",
        "rank_above_max",
        "non_positive_rank",
        "dora",
        "lora_bias",
        "adapter_bias",
        "missing_fields",
    ],
)
def test_vllm_rejection_is_classified_as_422(rejections, case):
    # The engine-core RPC delivers the rejection as a bare Exception.
    delivered = Exception(f"Call to add_lora method failed: {rejections[case]}")

    assert is_incompatible_lora_error(delivered), str(rejections[case])
    assert add_lora_failure("adapterA", delivered)["status_code"] == 422
