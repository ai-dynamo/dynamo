# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Startup and installed-runtime contracts for decision execution profiles."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from dynamo.common.constants import DisaggregationMode
from dynamo.vllm import decision_execution as decisions

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.vllm,
    pytest.mark.core,
    pytest.mark.pre_merge,
]


@pytest.mark.parametrize("architecture", ["NemotronForDecision"])
def test_native_profile_delegates_validation_and_propagates_errors(
    monkeypatch, architecture
):
    runtime = SimpleNamespace(model_config=SimpleNamespace(architecture=architecture))
    config = SimpleNamespace(systemone_serial=False)
    validate = Mock()
    monkeypatch.setattr(decisions, "validate_native_decision_config", validate)
    decisions.qualify_vllm_decision_runtime(runtime, config)
    validate.assert_called_once_with(runtime, config)
    validate.side_effect = ValueError("unsupported checkpoint configuration")
    with pytest.raises(ValueError, match="unsupported checkpoint configuration"):
        decisions.qualify_vllm_decision_runtime(runtime, config)


def test_nemotron_profile_requires_supported_execution_configuration():
    config = SimpleNamespace(
        endpoint_types="none",
        systemone_serial=False,
        use_vllm_tokenizer=False,
        enable_multimodal=False,
        enable_rl=False,
        route_to_encoder=False,
        custom_encoder_class=None,
        custom_jinja_template=None,
        embedding_worker=False,
        transcription_worker=False,
        classify_worker=False,
        realtime=False,
        headless=False,
        benchmark_mode=None,
        engine_args=SimpleNamespace(scheduler_cls=None),
        disaggregation_mode=DisaggregationMode.AGGREGATED,
    )
    runtime = SimpleNamespace(
        model_config=SimpleNamespace(
            architecture="NemotronForDecision",
            hf_config=SimpleNamespace(is_causal=False, ar_mode=True),
            runner_type="generate",
            logprobs_mode="raw_logprobs",
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=1),
        parallel_config=SimpleNamespace(data_parallel_size=1),
        cache_config=SimpleNamespace(enable_prefix_caching=False),
        lora_config=None,
        speculative_config=None,
        kv_transfer_config=None,
        ec_transfer_config=None,
    )
    for max_num_seqs in (1, 4, 64, 1024):
        runtime.scheduler_config.max_num_seqs = max_num_seqs
        decisions.validate_native_decision_config(runtime, config)
    for owner, name, invalid, reason in [
        (runtime.model_config.hf_config, "is_causal", True, "bidirectional attention"),
        (runtime.model_config.hf_config, "ar_mode", False, "ar_mode=true"),
        (runtime.model_config, "runner_type", "pooling", "runner=generate"),
        (runtime.model_config, "logprobs_mode", "raw_logits", "raw_logprobs"),
        (runtime.cache_config, "enable_prefix_caching", True, "no prefix caching"),
        (config, "endpoint_types", "chat", "endpoint-types none"),
    ]:
        original = getattr(owner, name)
        setattr(owner, name, invalid)
        with pytest.raises(ValueError, match=reason):
            decisions.validate_native_decision_config(runtime, config)
        setattr(owner, name, original)
