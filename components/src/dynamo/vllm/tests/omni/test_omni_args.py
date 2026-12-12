# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for OmniConfig validation and omni argument parsing."""

import argparse
import contextlib
import dataclasses
import logging
import sys
import warnings
from types import SimpleNamespace

import pytest

from dynamo.common.configuration.groups.runtime_args import DynamoRuntimeArgGroup

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore", message="'audioop' is deprecated", category=DeprecationWarning
    )
    try:
        import vllm.platforms as vllm_platforms
        from vllm.engine.arg_utils import _compute_kwargs
        from vllm.platforms.interface import UnspecifiedPlatform
        from vllm_omni.config.config_factory import StageConfigFactory

        from dynamo.vllm import main as vllm_main
        from dynamo.vllm.omni.args import (
            FlexibleArgumentParser,
            OmniArgGroup,
            OmniConfig,
            OmniDiffusionKwargs,
            OmniEngineArgs,
            OmniParallelKwargs,
            parse_omni_args,
        )
        from dynamo.vllm.omni.utils import resolve_realtime_deploy_config
    except ImportError:
        pytest.skip("vLLM omni dependencies not available", allow_module_level=True)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.filterwarnings("ignore:'audioop' is deprecated:DeprecationWarning"),
    pytest.mark.vllm,
    pytest.mark.multimodal,
    pytest.mark.gpu_0,
    # Building the vLLM argument parser resolves a device; on an accelerator-less
    # host that raises unless a platform is pinned first.
    pytest.mark.usefixtures("vllm_cpu_platform_when_no_accelerator"),
    pytest.mark.xpu_1,
    pytest.mark.pre_merge,
    pytest.mark.profiled_vram_gib(0),
    pytest.mark.timeout(180),  # 0-GiB unit tests, floor 180s
]

_DIFFUSION_FIELDS = {f.name for f in dataclasses.fields(OmniDiffusionKwargs)}
_PARALLEL_FIELDS = {f.name for f in dataclasses.fields(OmniParallelKwargs)}


def _make_omni_config(**overrides) -> OmniConfig:
    """Build a minimal OmniConfig with valid defaults, applying overrides.

    Overrides for diffusion fields (e.g. boundary_ratio) and parallel fields
    (e.g. ulysses_degree) are automatically routed to the correct nested struct.
    """
    diffusion_overrides = {k: v for k, v in overrides.items() if k in _DIFFUSION_FIELDS}
    parallel_overrides = {k: v for k, v in overrides.items() if k in _PARALLEL_FIELDS}
    flat_overrides = {
        k: v
        for k, v in overrides.items()
        if k not in _DIFFUSION_FIELDS and k not in _PARALLEL_FIELDS
    }

    flat_defaults: dict = {
        "namespace": "dynamo",
        "component": "backend",
        "endpoint": None,
        "discovery_backend": "etcd",
        "request_plane": "tcp",
        "event_plane": "nats",
        "connector": [],
        "enable_local_indexer": True,
        "dyn_tool_call_parser": None,
        "dyn_reasoning_parser": None,
        "custom_jinja_template": None,
        "endpoint_types": "chat,completions",
        "dump_config_to": None,
        "multimodal_embedding_cache_capacity_gb": 0,
        "output_modalities": None,
        "media_output_fs_url": "file:///tmp/dynamo_media",
        "media_output_http_url": None,
        "model": "test-model",
        "served_model_name": None,
        "engine_args": SimpleNamespace(),
        "stage_configs_path": None,
        "default_video_fps": 16,
        "tts_max_instructions_length": 500,
        "tts_max_new_tokens_min": 1,
        "tts_max_new_tokens_max": 4096,
        "tts_ref_audio_timeout": 15,
        "tts_ref_audio_max_bytes": 50 * 1024 * 1024,
        "stage_id": None,
        "omni_router": False,
    }
    flat_defaults.update(flat_overrides)

    obj = OmniConfig.__new__(OmniConfig)
    for k, v in flat_defaults.items():
        setattr(obj, k, v)
    obj.diffusion = dataclasses.replace(OmniDiffusionKwargs(), **diffusion_overrides)
    obj.parallel = dataclasses.replace(OmniParallelKwargs(), **parallel_overrides)
    return obj


def test_omni_config_valid_defaults():
    config = _make_omni_config()
    config.validate()


@pytest.mark.parametrize(
    ("env_value", "cli_args", "expected"),
    [
        (None, [], 6),
        ("0", [], 0),
        ("9", [], 9),
        (None, ["--image-png-compression-level", "0"], 0),
        (None, ["--image-png-compression-level", "9"], 9),
        ("9", ["--image-png-compression-level", "0"], 0),
    ],
)
def test_image_png_compression_config(monkeypatch, env_value, cli_args, expected):
    monkeypatch.delenv("DYN_OMNI_IMAGE_PNG_COMPRESSION_LEVEL", raising=False)
    if env_value is not None:
        monkeypatch.setenv("DYN_OMNI_IMAGE_PNG_COMPRESSION_LEVEL", env_value)
    parser = argparse.ArgumentParser()
    DynamoRuntimeArgGroup().add_arguments(parser)
    OmniArgGroup().add_arguments(parser)

    config = OmniConfig.from_cli_args(parser.parse_args(cli_args))
    config.validate()

    assert config.image_png_compression_level == expected


@pytest.mark.parametrize("source", ["cli", "environment"])
@pytest.mark.parametrize("level", ["-1", "10", "1.5"])
def test_invalid_image_png_compression_rejected(monkeypatch, source, level):
    monkeypatch.delenv("DYN_OMNI_IMAGE_PNG_COMPRESSION_LEVEL", raising=False)
    argv = ["--image-png-compression-level", level]
    if source == "environment":
        monkeypatch.setenv("DYN_OMNI_IMAGE_PNG_COMPRESSION_LEVEL", level)
        argv = []

    with pytest.raises((ValueError, SystemExit)):
        parser = argparse.ArgumentParser()
        DynamoRuntimeArgGroup().add_arguments(parser)
        OmniArgGroup().add_arguments(parser)
        config = OmniConfig.from_cli_args(parser.parse_args(argv))
        config.validate()


def test_startup_lora_paths_parse_as_diffusion_options():
    parser = argparse.ArgumentParser()
    OmniArgGroup().add_arguments(parser)

    args = parser.parse_args(
        ["--lora-path", "/models/fast-a.safetensors", "/models/fast-b.safetensors"]
    )

    assert args.lora_path == [
        "/models/fast-a.safetensors",
        "/models/fast-b.safetensors",
    ]


def test_fastvideo_vsa_topk_parses_as_diffusion_option():
    parser = argparse.ArgumentParser()
    OmniArgGroup().add_arguments(parser)

    args = parser.parse_args(["--fastvideo-vsa-topk", "64"])

    assert args.fastvideo_vsa_topk == 64


def test_diffusion_only_options_remain_unset_when_omitted():
    parser = argparse.ArgumentParser()
    OmniArgGroup().add_arguments(parser)

    args = parser.parse_args([])

    assert {
        "enable_layerwise_offload": args.enable_layerwise_offload,
        "layerwise_num_gpu_layers": args.layerwise_num_gpu_layers,
        "vae_use_slicing": args.vae_use_slicing,
        "vae_use_tiling": args.vae_use_tiling,
        "boundary_ratio": args.boundary_ratio,
        "enable_cache_dit_summary": args.enable_cache_dit_summary,
        "enable_cpu_offload": args.enable_cpu_offload,
    } == {
        "enable_layerwise_offload": None,
        "layerwise_num_gpu_layers": None,
        "vae_use_slicing": None,
        "vae_use_tiling": None,
        "boundary_ratio": None,
        "enable_cache_dit_summary": None,
        "enable_cpu_offload": None,
    }


@pytest.mark.parametrize("source", ["cli", "environment"])
@pytest.mark.parametrize("layers", [0, 1])
def test_removed_layerwise_gpu_layers_rejected(monkeypatch, source, layers):
    monkeypatch.delenv("DYN_OMNI_LAYERWISE_NUM_GPU_LAYERS", raising=False)
    argv = []
    if source == "environment":
        monkeypatch.setenv("DYN_OMNI_LAYERWISE_NUM_GPU_LAYERS", str(layers))
    else:
        argv = ["--layerwise-num-gpu-layers", str(layers)]
    parser = argparse.ArgumentParser()
    OmniArgGroup().add_arguments(parser)
    args = parser.parse_args(argv)
    config = _make_omni_config(layerwise_num_gpu_layers=args.layerwise_num_gpu_layers)

    with pytest.raises(
        ValueError,
        match="--layerwise-num-gpu-layers.*no longer supported.*--enable-layerwise-offload",
    ):
        config.validate()


@pytest.mark.parametrize("source", ["cli", "environment"])
@pytest.mark.parametrize("mode", [None, "stage_id", "omni_router", "realtime"])
def test_custom_jinja_template_rejected(monkeypatch, tmp_path, source, mode):
    template = tmp_path / "template.jinja"
    template.write_text("{{ messages[0].content }}")
    monkeypatch.delenv("DYN_CUSTOM_JINJA_TEMPLATE", raising=False)
    argv = []
    if source == "environment":
        monkeypatch.setenv("DYN_CUSTOM_JINJA_TEMPLATE", str(template))
    else:
        argv = ["--custom-jinja-template", str(template)]
    parser = argparse.ArgumentParser()
    DynamoRuntimeArgGroup().add_arguments(parser)
    args = parser.parse_args(argv)
    mode_fields = {}
    if mode is not None:
        mode_fields = {
            "stage_configs_path": str(tmp_path / "stages.yaml"),
            mode: 0 if mode == "stage_id" else True,
        }
    config = _make_omni_config(
        custom_jinja_template=args.custom_jinja_template, **mode_fields
    )

    with pytest.raises(
        ValueError,
        match="--custom-jinja-template.*DYN_CUSTOM_JINJA_TEMPLATE.*ignored",
    ):
        config.validate()


@pytest.mark.parametrize("source", ["cli", "environment"])
def test_empty_custom_jinja_template_is_unset(monkeypatch, source):
    monkeypatch.delenv("DYN_CUSTOM_JINJA_TEMPLATE", raising=False)
    argv = []
    if source == "environment":
        monkeypatch.setenv("DYN_CUSTOM_JINJA_TEMPLATE", "")
    else:
        argv = ["--custom-jinja-template", ""]
    parser = argparse.ArgumentParser()
    DynamoRuntimeArgGroup().add_arguments(parser)
    args = parser.parse_args(argv)
    assert args.custom_jinja_template == ""

    _make_omni_config(custom_jinja_template=args.custom_jinja_template).validate()


def test_diffusion_bool_option_preserves_explicit_false():
    parser = argparse.ArgumentParser()
    OmniArgGroup().add_arguments(parser)

    args = parser.parse_args(["--no-vae-use-tiling"])

    assert args.vae_use_tiling is False


def test_diffusion_bool_environment_option_is_parsed(monkeypatch):
    monkeypatch.setenv("DYN_OMNI_VAE_USE_TILING", "false")
    parser = argparse.ArgumentParser()
    OmniArgGroup().add_arguments(parser)

    args = parser.parse_args([])

    assert args.vae_use_tiling is False


@pytest.mark.parametrize(
    ("env_value", "options", "expected"),
    [
        (None, [], None),
        (None, ["--no-guardrails"], {"guardrails": False}),
        ("true", [], {"guardrails": False}),
        ("false", [], None),
        ("false", ["--no-guardrails"], {"guardrails": False}),
    ],
)
def test_guardrail_option_builds_native_model_config(
    monkeypatch, tmp_path, env_value, options, expected
):
    monkeypatch.delenv("DYN_OMNI_NO_GUARDRAILS", raising=False)
    if env_value is not None:
        monkeypatch.setenv("DYN_OMNI_NO_GUARDRAILS", env_value)
    monkeypatch.setattr(
        sys,
        "argv",
        ["dynamo.vllm.omni", "--model", str(tmp_path), *options],
    )

    config = parse_omni_args()

    assert config.diffusion.model_config == expected


def test_invalid_guardrail_environment_value_rejected(monkeypatch):
    monkeypatch.setenv("DYN_OMNI_NO_GUARDRAILS", "maybe")

    with pytest.raises(argparse.ArgumentTypeError, match="expected one of"):
        OmniArgGroup().add_arguments(argparse.ArgumentParser())


def test_guardrail_option_preserves_other_model_settings(monkeypatch):
    monkeypatch.delenv("DYN_OMNI_NO_GUARDRAILS", raising=False)
    parser = argparse.ArgumentParser()
    OmniArgGroup().add_arguments(parser)
    args = parser.parse_args(["--no-guardrails"])
    original = {"guardrails": True, "offload_guardrail_models": True}
    args.model_config = original

    config = OmniConfig.from_cli_args(args)

    assert config.diffusion.model_config == {
        "guardrails": False,
        "offload_guardrail_models": True,
    }
    assert original == {"guardrails": True, "offload_guardrail_models": True}


@pytest.mark.parametrize("mode", ["stage_id", "omni_router", "realtime"])
def test_guardrail_option_rejected_for_other_worker_modes(tmp_path, mode):
    config = _make_omni_config(
        no_guardrails=True,
        stage_configs_path=str(tmp_path / "stages.yaml"),
        **{mode: 0 if mode == "stage_id" else True},
    )

    with pytest.raises(ValueError, match="only supported by aggregated Omni workers"):
        config.validate()


@pytest.mark.parametrize("fps", [0, -1, -100])
def test_omni_config_invalid_video_fps(fps):
    config = _make_omni_config(default_video_fps=fps)
    with pytest.raises(ValueError, match="--default-video-fps must be > 0"):
        config.validate()


@pytest.mark.parametrize(
    ("field", "flag"),
    [
        ("ulysses_degree", "--ulysses-degree"),
        ("ring_degree", "--ring-degree"),
        ("text_encoder_tp_size", "--text-encoder-tp-size"),
    ],
)
@pytest.mark.parametrize("degree", [0, -1])
def test_omni_config_invalid_parallel_degree(field, flag, degree):
    config = _make_omni_config(**{field: degree})
    with pytest.raises(ValueError, match=rf"{flag} must be > 0"):
        config.validate()


@pytest.mark.parametrize("ratio", [0, -0.1, 1.01, 2.0])
def test_omni_config_invalid_boundary_ratio(ratio):
    config = _make_omni_config(boundary_ratio=ratio)
    with pytest.raises(ValueError, match=r"--boundary-ratio must be in \(0, 1\]"):
        config.validate()


@pytest.mark.parametrize("ratio", [0.001, 0.5, 0.875, 1.0])
def test_omni_config_valid_boundary_ratio(ratio):
    config = _make_omni_config(boundary_ratio=ratio)
    config.validate()


@pytest.mark.parametrize("topk", [0, -1])
def test_omni_config_invalid_fastvideo_vsa_topk(topk):
    config = _make_omni_config(fastvideo_vsa_topk=topk)
    with pytest.raises(ValueError, match="--fastvideo-vsa-topk must be > 0"):
        config.validate()


def test_negative_stage_id_rejected():
    config = _make_omni_config(stage_id=-1, stage_configs_path="/fake/path.yaml")
    with pytest.raises(ValueError, match="--stage-id must be >= 0"):
        config.validate()


def test_stage_id_requires_stage_configs_path():
    config = _make_omni_config(stage_id=0, stage_configs_path=None)
    with pytest.raises(ValueError, match="--stage-id requires"):
        config.validate()


def test_omni_router_requires_stage_configs_path():
    config = _make_omni_config(omni_router=True, stage_configs_path=None)
    with pytest.raises(ValueError, match="--omni-router requires"):
        config.validate()


def test_stage_id_and_omni_router_mutually_exclusive(tmp_path):
    config = _make_omni_config(
        stage_id=0, omni_router=True, stage_configs_path=str(tmp_path / "stages.yaml")
    )
    with pytest.raises(ValueError, match="mutually exclusive"):
        config.validate()


def test_stage_id_with_stage_configs_path_valid(tmp_path):
    config = _make_omni_config(
        stage_id=0, stage_configs_path=str(tmp_path / "stages.yaml")
    )
    config.validate()


def test_omni_router_with_stage_configs_path_valid(tmp_path):
    config = _make_omni_config(
        omni_router=True, stage_configs_path=str(tmp_path / "stages.yaml")
    )
    config.validate()


# --- realtime deploy profile selection ---


@pytest.mark.parametrize(
    ("endpoint_env", "legacy_env", "options", "expected_types"),
    [
        (None, None, [], "chat,completions"),
        (None, None, ["--endpoint-types", "realtime"], "none"),
        ("realtime", None, [], "none"),
        (None, None, ["--endpoint-types", " Realtime "], "none"),
        (None, None, ["--realtime"], "none"),
        (None, "true", [], "none"),
        (None, "false", [], "chat,completions"),
        (None, "true", ["--no-realtime"], "chat,completions"),
        ("realtime", None, ["--endpoint-types", "chat"], "chat"),
        (None, "true", ["--endpoint-types", "chat"], "chat"),
        ("chat", "true", [], "chat"),
        ("chat", None, ["--realtime"], "none"),
        ("realtime", None, ["--no-realtime"], "chat,completions"),
        (None, None, ["--realtime", "--endpoint-types", "chat"], "chat"),
    ],
)
def test_realtime_endpoint_selector(
    monkeypatch, tmp_path, endpoint_env, legacy_env, options, expected_types
):
    monkeypatch.delenv("DYN_ENDPOINT_TYPES", raising=False)
    monkeypatch.delenv("DYN_OMNI_REALTIME", raising=False)
    if endpoint_env is not None:
        monkeypatch.setenv("DYN_ENDPOINT_TYPES", endpoint_env)
    if legacy_env is not None:
        monkeypatch.setenv("DYN_OMNI_REALTIME", legacy_env)
    monkeypatch.setattr(
        sys, "argv", ["dynamo.vllm.omni", "--model", str(tmp_path), *options]
    )
    legacy_used = legacy_env is not None or any(
        option in {"--realtime", "--no-realtime"} for option in options
    )
    warning = (
        pytest.warns(FutureWarning, match="deprecated.*--endpoint-types realtime")
        if legacy_used
        else contextlib.nullcontext()
    )

    with warning:
        config = parse_omni_args()

    assert config.realtime is (expected_types == "none")
    assert config.endpoint_types == expected_types


@pytest.mark.parametrize("source", ["cli", "environment"])
@pytest.mark.parametrize(
    "endpoint_types", ["chat,realtime", "realtime,completions", "none,realtime"]
)
def test_realtime_rejects_mixed_endpoint_types(
    monkeypatch, tmp_path, source, endpoint_types
):
    monkeypatch.delenv("DYN_ENDPOINT_TYPES", raising=False)
    monkeypatch.delenv("DYN_OMNI_REALTIME", raising=False)
    options = ["--endpoint-types", endpoint_types]
    if source == "environment":
        monkeypatch.setenv("DYN_ENDPOINT_TYPES", endpoint_types)
        options = []
    monkeypatch.setattr(
        sys, "argv", ["dynamo.vllm.omni", "--model", str(tmp_path), *options]
    )

    with pytest.raises(
        ValueError, match="cannot combine realtime.*alone.*separate worker"
    ):
        parse_omni_args()


@pytest.fixture
def qwen3_omni_pipeline(monkeypatch):
    """Resolve any model to the Qwen3-Omni pipeline, without a model download."""
    pipeline = SimpleNamespace(
        duplex_plugin="qwen3_omni_plugin",
        default_deploy_config_name="qwen3_omni_moe.yaml",
        default_session_mode="turn",
    )
    monkeypatch.setattr(StageConfigFactory, "get_pipeline_config", lambda **_: pipeline)
    return pipeline


def test_realtime_defaults_to_the_duplex_profile(qwen3_omni_pipeline):
    path = resolve_realtime_deploy_config(
        "Qwen/Qwen3-Omni-30B-A3B-Instruct",
        trust_remote_code=True,
        deploy_config_path=None,
    )
    assert path.endswith("/deploy/qwen3_omni_duplex_mrv2.yaml")


def test_realtime_keeps_an_explicit_duplex_profile(qwen3_omni_pipeline, tmp_path):
    profile = tmp_path / "my_duplex.yaml"
    profile.write_text("session_mode: duplex\n")
    path = resolve_realtime_deploy_config(
        "Qwen/Qwen3-Omni-30B-A3B-Instruct",
        trust_remote_code=True,
        deploy_config_path=str(profile),
    )
    assert path == str(profile)


def test_realtime_keeps_an_explicit_turn_profile(qwen3_omni_pipeline, tmp_path):
    profile = tmp_path / "turn.yaml"
    profile.write_text("session_mode: turn\n")
    assert resolve_realtime_deploy_config(
        "Qwen/Qwen3-Omni-30B-A3B-Instruct",
        trust_remote_code=True,
        deploy_config_path=str(profile),
    ) == str(profile)


@pytest.mark.parametrize(
    "default_profile", ["minicpmo_4_5.yaml", "aura_omni.yaml", "haru.yaml"]
)
def test_realtime_keeps_upstream_default_profile(qwen3_omni_pipeline, default_profile):
    qwen3_omni_pipeline.default_deploy_config_name = default_profile
    qwen3_omni_pipeline.default_session_mode = "duplex"
    assert (
        resolve_realtime_deploy_config(
            "upstream-duplex-model", trust_remote_code=True, deploy_config_path=None
        )
        is None
    )


def test_realtime_leaves_missing_pipeline_to_engine(monkeypatch):
    monkeypatch.setattr(StageConfigFactory, "get_pipeline_config", lambda **_: None)
    assert (
        resolve_realtime_deploy_config(
            "unknown-model", trust_remote_code=True, deploy_config_path=None
        )
        is None
    )


# --- parse_omni_args() on a host with no accelerator ---

_PLATFORM_UNSET = object()


@contextlib.contextmanager
def _no_accelerator():
    """Pin the platform a host with no accelerator resolves to.

    Every builtin plugin declines there and vLLM falls back to
    ``UnspecifiedPlatform``, whose ``device_type`` is the empty string -- the
    state ``DeviceConfig.__post_init__`` raises on. Restores exactly the way
    ``vllm_cpu_platform_when_no_accelerator`` does: *delete* the module-dict
    entry when there was none, so the PEP 562 lazy ``__getattr__`` in
    ``vllm.platforms`` is re-armed for later tests on this worker.
    """
    previous = vllm_platforms.__dict__.get("current_platform", _PLATFORM_UNSET)
    # Cached parser defaults include DeviceConfig from the previous platform.
    _compute_kwargs.cache_clear()
    vllm_platforms.current_platform = UnspecifiedPlatform()
    try:
        yield
    finally:
        _compute_kwargs.cache_clear()
        if previous is _PLATFORM_UNSET:
            del vllm_platforms.current_platform
        else:
            vllm_platforms.current_platform = previous


def _router_argv(tmp_path, *extra):
    return [
        "dynamo.vllm.omni",
        "--stage-configs-path",
        str(tmp_path / "stages.yaml"),
        "--model",
        "test-model",
        *extra,
    ]


def test_stage_router_parses_without_an_accelerator(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", _router_argv(tmp_path, "--omni-router"))

    with _no_accelerator():
        config = parse_omni_args()

    assert config.omni_router is True
    assert config.model == "test-model"
    assert config.engine_args.model == "test-model"
    assert config.engine_args.trust_remote_code is False


def test_stage_router_selected_by_environment_parses_without_an_accelerator(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("DYN_OMNI_ROUTER", "true")
    monkeypatch.setattr(sys, "argv", _router_argv(tmp_path))

    with _no_accelerator():
        config = parse_omni_args()

    assert config.omni_router is True
    assert config.model == "test-model"


def test_stage_router_ignores_engine_options_without_logging_values(
    monkeypatch, tmp_path, caplog
):
    secret = "secret-token-value"
    monkeypatch.setattr(
        sys,
        "argv",
        _router_argv(
            tmp_path,
            "--omni-router",
            "--hf-token",
            secret,
        ),
    )

    with _no_accelerator():
        config = parse_omni_args()

    assert config.omni_router is True
    assert config.model == "test-model"
    assert "Stage router ignored 2 unrecognized engine argument tokens" in caplog.text
    assert secret not in caplog.text


def test_stage_router_honors_negated_flag_over_environment(monkeypatch, tmp_path):
    # --no-omni-router must win over a truthy DYN_OMNI_ROUTER; losing that
    # would route an engine-building worker onto the reduced parser.
    monkeypatch.setenv("DYN_OMNI_ROUTER", "true")
    monkeypatch.setattr(sys, "argv", _router_argv(tmp_path, "--no-omni-router"))

    with _no_accelerator(), pytest.raises(RuntimeError, match="Failed to infer device"):
        parse_omni_args()


@pytest.mark.parametrize("warm_cache", [False, True])
def test_stage_worker_still_requires_an_accelerator(monkeypatch, tmp_path, warm_cache):
    _compute_kwargs.cache_clear()
    if warm_cache:
        OmniEngineArgs.add_cli_args(FlexibleArgumentParser(add_help=False))
    # Negative control: --stage-id builds an engine, so it must keep failing
    # loudly here rather than being swept up by the router's reduced parser.
    monkeypatch.setattr(sys, "argv", _router_argv(tmp_path, "--stage-id", "0"))

    with _no_accelerator(), pytest.raises(RuntimeError, match="Failed to infer device"):
        parse_omni_args()


def test_stage_router_ignores_stage_id_after_end_of_options(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys, "argv", _router_argv(tmp_path, "--omni-router", "--", "--stage-id", "0")
    )

    with _no_accelerator():
        config = parse_omni_args()

    assert config.omni_router is True
    assert config.stage_id is None
    assert config.model == "test-model"


def test_stage_router_ignores_negated_flag_after_end_of_options(monkeypatch, tmp_path):
    monkeypatch.setenv("DYN_OMNI_ROUTER", "true")
    monkeypatch.setattr(sys, "argv", _router_argv(tmp_path, "--", "--no-omni-router"))

    with _no_accelerator():
        config = parse_omni_args()

    assert config.omni_router is True
    assert config.model == "test-model"


def test_stage_id_keeps_the_full_parser_alongside_omni_router(monkeypatch, tmp_path):
    # --stage-id outranks --omni-router in the pre-scan, so this argv must still
    # build the engine parser. The device error is what observes that choice:
    # the reduced router parser resolves no device, so it would run on to the
    # mutual-exclusion ValueError instead -- a result this argv also produces
    # when the pre-scan is wrong, which is why it is asserted elsewhere.
    monkeypatch.setattr(
        sys, "argv", _router_argv(tmp_path, "--stage-id", "0", "--omni-router")
    )

    with _no_accelerator(), pytest.raises(RuntimeError, match="Failed to infer device"):
        parse_omni_args()


def test_stage_router_accepts_underscore_option_names(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys,
        "argv",
        _router_argv(tmp_path, "--omni-router", "--served_model_name", "public-alias"),
    )

    with _no_accelerator():
        config = parse_omni_args()

    assert config.served_model_name == "public-alias"
    assert config.engine_args.served_model_name == ["public-alias"]


def test_stage_router_loads_engine_options_from_config(monkeypatch, tmp_path):
    config_path = tmp_path / "router.yaml"
    config_path.write_text(
        "model: config-model\n"
        "served-model-name: [public-alias]\n"
        "trust-remote-code: true\n"
        "revision: test-revision\n"
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "dynamo.vllm.omni",
            "--stage-configs-path",
            str(tmp_path / "stages.yaml"),
            "--omni-router",
            "--config",
            str(config_path),
        ],
    )

    with _no_accelerator():
        config = parse_omni_args()

    assert config.model == "config-model"
    assert config.served_model_name == "public-alias"
    assert config.engine_args.served_model_name == ["public-alias"]
    assert config.engine_args.trust_remote_code is True
    assert config.engine_args.revision == "test-revision"


def test_stage_router_honors_disable_log_stats(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys,
        "argv",
        _router_argv(tmp_path, "--omni-router", "--disable-log-stats"),
    )

    with _no_accelerator():
        config = parse_omni_args()

    registered: list[dict] = []
    monkeypatch.setattr(
        vllm_main,
        "register_engine_metrics_callback",
        lambda **kwargs: registered.append(kwargs),
    )
    monkeypatch.delenv("PROMETHEUS_MULTIPROC_DIR", raising=False)

    vllm_main.setup_metrics_collection(
        config, SimpleNamespace(), logging.getLogger(__name__)
    )

    assert config.engine_args.disable_log_stats is True
    assert not registered


# --- vllm_omni API compatibility guards ---


def test_omni_engine_args_importable():
    from vllm_omni.engine.arg_utils import OmniEngineArgs

    assert hasattr(OmniEngineArgs, "add_cli_args")
    assert hasattr(OmniEngineArgs, "from_cli_args")


def test_omni_engine_args_add_cli_args_no_extra_params():
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    from vllm_omni.engine.arg_utils import OmniEngineArgs

    parser = FlexibleArgumentParser(add_help=False)
    OmniEngineArgs.add_cli_args(parser)


def test_omni_config_imports_cleanly():
    from dynamo.vllm.omni.args import OmniConfig, parse_omni_args

    assert OmniConfig is not None
    assert callable(parse_omni_args)
