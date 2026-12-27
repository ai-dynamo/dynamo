# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression guard for the GPT-OSS config patch in trtllm_runtime.Dockerfile.

The image raises transformers past the 5.5.4 that tensorrt-llm pins. Newer
releases (5.10.4, 5.13.1) make GptOssConfig map ``num_experts`` to ``num_local_experts``, so TensorRT-LLM's
``hasattr(..., 'num_experts')`` check took every Hugging Face config for the
legacy OpenAI schema and failed on ``rope_scaling_factor``. The Dockerfile
patches that check to upstream's (NVIDIA/TensorRT-LLM#23407). Delete this file
with that step.
"""

from unittest import mock

import pytest

pytestmark = [
    pytest.mark.trtllm,
    pytest.mark.core,
    pytest.mark.pre_merge,
    pytest.mark.post_merge,
    pytest.mark.gpu_0,
    pytest.mark.unit,
]

# TRT-LLM images only (the patch is in trtllm_runtime.Dockerfile). Importing
# tensorrt_llm also needs libcuda.so.1, which CPU-only runners lack.
try:
    from tensorrt_llm._torch.models import modeling_gpt_oss
except ImportError as e:
    pytest.skip(f"tensorrt_llm import failed: {e}", allow_module_level=True)

_YARN = {
    "rope_type": "yarn",
    "factor": 32.0,
    "beta_fast": 32.0,
    "beta_slow": 1.0,
    "original_max_position_embeddings": 4096,
}


def _small_config(**fields):
    from transformers import GptOssConfig

    return GptOssConfig(
        num_hidden_layers=1,
        hidden_size=64,
        intermediate_size=64,
        head_dim=16,
        num_attention_heads=4,
        num_key_value_heads=1,
        vocab_size=128,
        num_local_experts=4,
        **fields,
    )


def _init_gpt_oss(config):
    """Run GptOssForCausalLM.__init__ without building the decoder layers."""
    import torch
    from tensorrt_llm._torch.model_config import ModelConfig

    with mock.patch.object(
        modeling_gpt_oss, "Transformer", lambda _config: torch.nn.Module()
    ):
        modeling_gpt_oss.GptOssForCausalLM(ModelConfig(pretrained_config=config))


def test_hf_config_keeps_its_fields():
    # openai/gpt-oss-20b's config.json also carries experts_per_token.
    config = _small_config(
        num_experts_per_tok=2, experts_per_token=2, rope_scaling=dict(_YARN)
    )
    # The alias that misled the unpatched check.
    assert hasattr(config, "num_experts")
    assert not hasattr(config, "rope_scaling_factor")
    rope_scaling = dict(config.rope_scaling)

    _init_gpt_oss(config)

    assert config.rope_scaling == rope_scaling
    assert config.rope_scaling["rope_type"] == "yarn"
    assert config.num_local_experts == 4
    assert config.num_experts_per_tok == 2


def test_legacy_config_is_converted():
    config = _small_config(
        experts_per_token=2,
        rope_scaling_factor=16.0,
        rope_ntk_beta=8.0,
        rope_ntk_alpha=2.0,
        initial_context_length=2048,
    )

    _init_gpt_oss(config)

    assert config.num_local_experts == 4
    assert config.num_experts_per_tok == 2
    assert config.rope_scaling == {
        "factor": 16.0,
        "beta_fast": 8.0,
        "beta_slow": 2.0,
        "original_max_position_embeddings": 2048,
    }
