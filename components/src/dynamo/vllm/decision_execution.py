# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qualify and advertise vLLM decision execution profiles."""

from dynamo.common.constants import DisaggregationMode

_NATIVE_DECISION_ARCHITECTURES = frozenset({"NemotronForDecision"})


def native_decision_model(model):
    return model is not None and model.architecture in _NATIVE_DECISION_ARCHITECTURES


def validate_native_decision_config(runtime, config):
    model = runtime.model_config
    checks = (
        ("--endpoint-types none", config.endpoint_types == "none"),
        ("worker-side token input", not config.use_vllm_tokenizer),
        ("no multimodal execution", not config.enable_multimodal),
        ("no RL execution", not config.enable_rl),
        ("no encoder routing", not config.route_to_encoder),
        ("no custom encoder", not config.custom_encoder_class),
        ("no custom chat template", config.custom_jinja_template is None),
        ("no embedding worker", not config.embedding_worker),
        ("no transcription worker", not config.transcription_worker),
        ("no classify worker", not config.classify_worker),
        ("no realtime worker", not config.realtime),
        ("no headless worker", not config.headless),
        ("no benchmark mode", not config.benchmark_mode),
        ("no custom scheduler", config.engine_args.scheduler_cls is None),
        (
            "aggregated execution",
            config.disaggregation_mode == DisaggregationMode.AGGREGATED,
        ),
        (
            "bidirectional attention (is_causal=false)",
            model.hf_config.is_causal is False,
        ),
        ("ar_mode=true", model.hf_config.ar_mode is True),
        ("runner=generate", model.runner_type == "generate"),
        ("logprobs-mode=raw_logprobs", model.logprobs_mode == "raw_logprobs"),
        ("data-parallel-size=1", runtime.parallel_config.data_parallel_size == 1),
        ("no prefix caching", not runtime.cache_config.enable_prefix_caching),
        ("no LoRA adapters", runtime.lora_config is None),
        ("no speculative decoding", runtime.speculative_config is None),
        ("no KV transfer", runtime.kv_transfer_config is None),
        ("no encoder transfer", runtime.ec_transfer_config is None),
    )
    for requirement, valid in checks:
        if not valid:
            raise ValueError(f"Nemotron decision requires {requirement}")


def qualify_vllm_decision_runtime(vllm_config, config):
    if native_decision_model(vllm_config.model_config):
        validate_native_decision_config(vllm_config, config)
