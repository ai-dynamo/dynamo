# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the vLLM Qwen video routing contract."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from dynamo.vllm.multimodal_utils.models import qwen_video_routing

pytestmark = [
    pytest.mark.unit,
    pytest.mark.pre_merge,
    pytest.mark.vllm,
    pytest.mark.gpu_0,
    pytest.mark.multimodal,
    pytest.mark.timeout(180),
]


def _qwen_vllm_config(multimodal_config):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                model_type="qwen3_5",
                architectures=["Qwen3_5ForConditionalGeneration"],
            ),
            multimodal_config=multimodal_config,
        )
    )


def _vllm_034_processor():
    """vLLM 0.32 to 0.34: a static method that checks the HF processor class."""
    calls = []

    class Qwen3VLMultiModalProcessor:
        @staticmethod
        def _expands_only_video_token(hf_processor):
            calls.append(type(hf_processor))
            mixin = qwen_video_routing.transformers.ProcessorMixin
            mixin_impl = getattr(mixin, "replace_video_token", None)
            proc_impl = getattr(type(hf_processor), "replace_video_token", None)
            return proc_impl is not None and proc_impl is not mixin_impl

    return Qwen3VLMultiModalProcessor, calls


def _vllm_035_processor(expands_only_video_token):
    """vLLM 0.35: a class attribute derived from the Transformers version."""

    class Qwen3VLMultiModalProcessor:
        _expands_only_video_token = expands_only_video_token

    return Qwen3VLMultiModalProcessor


class _NoTargetProcessor:
    pass


class _StringTargetProcessor:
    _expands_only_video_token = "bare"


class _InstanceMethodTargetProcessor:
    def _expands_only_video_token(self, hf_processor):
        return True


class _StaticTargetReadsInstanceProcessor:
    """The worker passes an uninitialized HF processor, so this raises."""

    @staticmethod
    def _expands_only_video_token(hf_processor):
        return hf_processor.video_token == "<|video_pad|>"


class _StaticTargetReturnsNoneProcessor:
    @staticmethod
    def _expands_only_video_token(hf_processor):
        return None


def _serve_with(monkeypatch, processor_class):
    """Make vLLM resolve the served model to a class with this processor."""
    model_cls = type("ServedModel", (), {})
    if processor_class is not None:
        model_cls._processor_factory = SimpleNamespace(processor=processor_class)
    monkeypatch.setattr(
        qwen_video_routing,
        "get_model_architecture",
        # vLLM takes the ModelConfig. Reading hf_config pins that argument.
        lambda model_config: (model_cls, model_config.hf_config.architectures[0]),
    )


def _install_qwen_processor(monkeypatch, overrides_video_replacement):
    class ProcessorMixin:
        def replace_video_token(self):
            pass

    if overrides_video_replacement:

        class Qwen3VLProcessor(ProcessorMixin):
            def replace_video_token(self):
                pass

    else:

        class Qwen3VLProcessor(ProcessorMixin):
            pass

    monkeypatch.setattr(
        qwen_video_routing.transformers, "ProcessorMixin", ProcessorMixin
    )
    monkeypatch.setattr(
        qwen_video_routing.transformers,
        "Qwen3VLProcessor",
        Qwen3VLProcessor,
        raising=False,
    )
    monkeypatch.setattr(
        qwen_video_routing,
        "_resolve_qwen_video_resize_mode",
        lambda: qwen_video_routing.QWEN_VIDEO_RESIZE_LEGACY_CEIL,
    )


def _publish_contract():
    runtime_config = SimpleNamespace(set_engine_specific=Mock())
    vllm_config = _qwen_vllm_config(
        SimpleNamespace(
            mm_processor_kwargs=None,
            get_video_pruning_spec=lambda: None,
        )
    )
    qwen_video_routing.publish_vllm_qwen_video_processor_contract(
        runtime_config, vllm_config
    )
    return runtime_config.set_engine_specific


def _assert_published_target(set_engine_specific, expected):
    set_engine_specific.assert_called_once_with(
        qwen_video_routing.VLLM_QWEN_VIDEO_PROCESSOR_CONTRACT_RUNTIME_KEY,
        json.dumps(
            {
                "placeholder_target": expected,
                "resize_mode": qwen_video_routing.QWEN_VIDEO_RESIZE_LEGACY_CEIL,
                # The frontend predicts the frames that the processor samples
                # only for a worker that says it lets the processor sample.
                "frame_sampling": "complete_clips",
            }
        ),
    )


@pytest.mark.parametrize("overrides_video_replacement", [True, False])
@pytest.mark.parametrize(
    ("expands_only_video_token", "expected"),
    [
        (False, "vision_wrapped_video_token"),
        (True, "bare_video_token"),
    ],
)
def test_vllm_class_attribute_decides_the_target(
    monkeypatch, overrides_video_replacement, expands_only_video_token, expected
):
    """vLLM 0.35 ignores the HF processor's override, so the worker must too."""
    _install_qwen_processor(monkeypatch, overrides_video_replacement)
    _serve_with(monkeypatch, _vllm_035_processor(expands_only_video_token))

    _assert_published_target(_publish_contract(), expected)


@pytest.mark.parametrize(
    ("overrides_video_replacement", "expected"),
    [
        (True, "bare_video_token"),
        (False, "vision_wrapped_video_token"),
    ],
)
def test_older_vllm_target_comes_from_its_own_check(
    monkeypatch, overrides_video_replacement, expected
):
    processor_class, calls = _vllm_034_processor()
    _install_qwen_processor(monkeypatch, overrides_video_replacement)
    _serve_with(monkeypatch, processor_class)

    _assert_published_target(_publish_contract(), expected)
    assert calls == [qwen_video_routing.transformers.Qwen3VLProcessor]


@pytest.mark.parametrize(
    "processor_class",
    [
        None,
        _NoTargetProcessor,
        _StringTargetProcessor,
        _InstanceMethodTargetProcessor,
        _StaticTargetReadsInstanceProcessor,
        _StaticTargetReturnsNoneProcessor,
    ],
    ids=[
        "no_processor",
        "no_target",
        "string_target",
        "instance_method_target",
        "static_target_reads_instance",
        "static_target_returns_none",
    ],
)
def test_skips_video_contract_when_vllm_reports_no_known_target(
    monkeypatch, processor_class
):
    """vLLM plans to drop the attribute once Transformers 5.25 is its minimum."""
    _install_qwen_processor(monkeypatch, overrides_video_replacement=True)
    _serve_with(monkeypatch, processor_class)

    _publish_contract().assert_not_called()


@pytest.mark.parametrize(
    "hf_config",
    [
        SimpleNamespace(model_type="llama"),
        SimpleNamespace(model_type="qwen3_5", architectures=["Qwen3_5ForCausalLM"]),
    ],
)
def test_skips_video_placeholder_target_for_non_video_models(hf_config):
    runtime_config = SimpleNamespace(set_engine_specific=Mock())
    vllm_config = SimpleNamespace(model_config=SimpleNamespace(hf_config=hf_config))

    qwen_video_routing.publish_vllm_qwen_video_processor_contract(
        runtime_config, vllm_config
    )

    runtime_config.set_engine_specific.assert_not_called()


def test_skips_video_placeholder_target_for_engine_processor_overrides():
    runtime_config = SimpleNamespace(set_engine_specific=Mock())
    vllm_config = _qwen_vllm_config(
        SimpleNamespace(
            mm_processor_kwargs={"max_pixels": 4096},
            get_video_pruning_spec=lambda: None,
        )
    )

    qwen_video_routing.publish_vllm_qwen_video_processor_contract(
        runtime_config, vllm_config
    )

    runtime_config.set_engine_specific.assert_not_called()


def test_skips_video_placeholder_target_for_video_pruning():
    runtime_config = SimpleNamespace(set_engine_specific=Mock())
    vllm_config = _qwen_vllm_config(
        SimpleNamespace(
            mm_processor_kwargs=None,
            get_video_pruning_spec=lambda: ("evs", 0.5),
        )
    )

    qwen_video_routing.publish_vllm_qwen_video_processor_contract(
        runtime_config, vllm_config
    )

    runtime_config.set_engine_specific.assert_not_called()


def test_skips_video_contract_when_pruning_api_is_unavailable():
    runtime_config = SimpleNamespace(set_engine_specific=Mock())
    vllm_config = _qwen_vllm_config(SimpleNamespace(mm_processor_kwargs=None))

    qwen_video_routing.publish_vllm_qwen_video_processor_contract(
        runtime_config, vllm_config
    )

    runtime_config.set_engine_specific.assert_not_called()


@pytest.mark.parametrize(
    ("resize_result", "expected"),
    [
        ((1216, 4096), "legacy_ceil"),
        ((1120, 3776), "round_ties_even"),
        ((999, 999), None),
    ],
)
def test_resolve_qwen_video_resize_mode(monkeypatch, resize_result, expected):
    resize = Mock(return_value=resize_result)
    monkeypatch.setattr(qwen_video_routing, "qwen3_smart_resize", resize)

    assert qwen_video_routing._resolve_qwen_video_resize_mode() == expected
    resize.assert_called_once_with(
        num_frames=5,
        height=1120,
        width=3760,
        temporal_factor=2,
        factor=32,
        min_pixels=4096,
        max_pixels=25165824,
    )


def test_resolve_qwen_video_resize_mode_without_qwen_processor(monkeypatch):
    monkeypatch.setattr(qwen_video_routing, "qwen3_smart_resize", None)

    assert qwen_video_routing._resolve_qwen_video_resize_mode() is None


def test_skips_video_contract_without_qwen_processor(monkeypatch):
    monkeypatch.setattr(
        qwen_video_routing.transformers,
        "Qwen3VLProcessor",
        None,
        raising=False,
    )
    runtime_config = SimpleNamespace(set_engine_specific=Mock())
    vllm_config = _qwen_vllm_config(
        SimpleNamespace(
            mm_processor_kwargs=None,
            get_video_pruning_spec=lambda: None,
        )
    )

    qwen_video_routing.publish_vllm_qwen_video_processor_contract(
        runtime_config, vllm_config
    )

    runtime_config.set_engine_specific.assert_not_called()
