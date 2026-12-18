# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for SGLang backend components."""

import argparse
import asyncio
import json
import logging
import os
import re
import sys
import threading
import tomllib
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch
import yaml
from packaging.requirements import Requirement
from safetensors.torch import save_file
from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
from sglang.multimodal_gen.runtime.server_args import auto_tune
from sglang.multimodal_gen.runtime.utils.precision import resolve_component_precision
from sglang.srt.disaggregation.utils import FAKE_BOOTSTRAP_HOST
from sglang.srt.managers.io_struct import ProfileReq

import dynamo.sglang._compat as sglang_compat
import dynamo.sglang._disagg as disagg_mod
import dynamo.sglang.args as sglang_args
import dynamo.sglang.init_llm as init_llm_mod
from dynamo.common.constants import DisaggregationMode, EmbeddingTransferMode
from dynamo.common.snapshot.constants import SNAPSHOT_CONTROL_DIR_ENV
from dynamo.llm.exceptions import InvalidArgument
from dynamo.sglang._compat import (
    MmRoutingMode,
    add_sglang_cli_compat,
    cache_salt_kwargs,
    diffusers_text_encoder_precision_kwargs,
    filter_supported_async_generate_kwargs,
    get_sglang_model_config,
    override_server_args,
    publish_server_args,
    require_reasoning_kwargs,
    resolved_server_args,
    sglang_has_wide_mm_pad_values,
    sglang_mm_routing_mode,
    sglang_uses_engine_owned_mm_identity,
    sglang_uses_mla_backend,
    supports_external_mm_hashes,
    supports_mm_request_cache_scope,
)
from dynamo.sglang.args import (
    CUDA_COREDUMP_WAIT_ENV,
    MAX_NEW_TOKENS_LIMIT_ENV,
    _default_cuda_coredump_wait,
    _diffusion_generator_kwargs,
    _export_output_token_limit,
    _forward_pass_metrics_source,
    _normalize_multimodal_disaggregation_args,
    parse_args,
    should_fetch_model,
    use_modelexpress_remote_instance,
)
from dynamo.sglang.backend_args import DynamoSGLangArgGroup, DynamoSGLangConfig
from dynamo.sglang.gateway import validate_gateway_mode
from dynamo.sglang.health_check import (
    SglangDisaggHealthCheckPayload,
    SglangPrefillHealthCheckPayload,
)
from dynamo.sglang.publisher import (
    finish_worker_teardown,
    set_forward_pass_metrics_worker_id,
)
from dynamo.sglang.request_handlers.handler_base import BaseWorkerHandler
from dynamo.sglang.request_handlers.llm.decode_handler import DecodeWorkerHandler
from dynamo.sglang.tests.conftest import make_cli_args_fixture

try:
    from dynamo.sglang import register as sglang_register
except ImportError:
    sglang_register = None


@pytest.mark.parametrize(
    "argv, expected",
    [
        (["--disable-piecewise-cuda-graph"], "disabled"),
        (
            ["--disable-piecewise-cuda-graph", "--cuda-graph-backend-prefill", "full"],
            "full",
        ),
    ],
)
def test_removed_piecewise_flag_preserves_prefill_backend_selection(argv, expected):
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda-graph-backend-prefill")
    add_sglang_cli_compat(parser)

    assert parser.parse_args(argv).cuda_graph_backend_prefill == expected


def test_piecewise_cli_compat_preserves_native_legacy_flag():
    parser = argparse.ArgumentParser()
    parser.add_argument("--disable-piecewise-cuda-graph", action="store_true")
    add_sglang_cli_compat(parser)

    assert parser.parse_args(
        ["--disable-piecewise-cuda-graph"]
    ).disable_piecewise_cuda_graph


# Get path relative to this test file
REPO_ROOT = Path(__file__).resolve().parents[5]
TEST_DIR = REPO_ROOT / "tests"
# Now construct the full path to the shared test fixture
JINJA_TEMPLATE_PATH = str(
    REPO_ROOT / "tests" / "serve" / "fixtures" / "custom_template.jinja"
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.sglang,
    pytest.mark.core,
    pytest.mark.gpu_0,
    pytest.mark.profiled_vram_gib(0),  # These unit tests do not actually use GPU VRAM
    pytest.mark.pre_merge,
]
# Create SGLang-specific CLI args fixture
# This will use monkeypatch to write to argv
mock_sglang_cli = make_cli_args_fixture("dynamo.sglang")


def test_freeze_gc_after_init_is_opt_in(monkeypatch):
    monkeypatch.delenv("DYN_SGL_FREEZE_GC_AFTER_INIT", raising=False)
    parser = argparse.ArgumentParser()
    DynamoSGLangArgGroup().add_arguments(parser)

    assert not DynamoSGLangConfig.from_cli_args(
        parser.parse_args([])
    ).freeze_gc_after_init
    assert DynamoSGLangConfig.from_cli_args(
        parser.parse_args(["--freeze-gc-after-init"])
    ).freeze_gc_after_init

    monkeypatch.setenv("DYN_SGL_FREEZE_GC_AFTER_INIT", "true")
    env_parser = argparse.ArgumentParser()
    DynamoSGLangArgGroup().add_arguments(env_parser)
    assert DynamoSGLangConfig.from_cli_args(
        env_parser.parse_args([])
    ).freeze_gc_after_init


@pytest.mark.parametrize(
    "mode, role_flags, supported",
    [
        ("null", {}, True),
        ("decode", {}, True),
        ("prefill", {}, False),
        ("null", {"embedding_worker": True}, False),
    ],
)
def test_freeze_gc_after_init_requires_decode_or_aggregated_mode(
    mode, role_flags, supported
):
    server_args = SimpleNamespace(disaggregation_mode=mode)
    dynamo_args = SimpleNamespace(freeze_gc_after_init=True, **role_flags)

    if supported:
        sglang_args.Config(server_args, dynamo_args)
    else:
        with pytest.raises(ValueError, match="--freeze-gc-after-init"):
            sglang_args.Config(server_args, dynamo_args)


@pytest.fixture
def clean_coredump_env(monkeypatch):
    # Register the key so teardown removes the value the helper writes.
    monkeypatch.setenv(CUDA_COREDUMP_WAIT_ENV, "")
    monkeypatch.delenv(CUDA_COREDUMP_WAIT_ENV)
    monkeypatch.delenv("CUDA_ENABLE_USER_TRIGGERED_COREDUMP", raising=False)
    return monkeypatch


@pytest.mark.parametrize(
    ("existing", "limit", "expected"),
    [(None, None, None), (None, 32, "32"), ("16", 32, "16"), ("64", 32, "32")],
)
def test_output_ceiling_reaches_sglang_scheduler(
    monkeypatch, existing, limit, expected
):
    if existing is None:
        monkeypatch.delenv(MAX_NEW_TOKENS_LIMIT_ENV, raising=False)
    else:
        monkeypatch.setenv(MAX_NEW_TOKENS_LIMIT_ENV, existing)
    _export_output_token_limit(limit)
    assert os.environ.get(MAX_NEW_TOKENS_LIMIT_ENV) == expected


def test_cuda_coredump_wait_skipped_when_coredumps_disabled(clean_coredump_env):
    from sglang.srt.environ import envs

    _default_cuda_coredump_wait(SimpleNamespace(crash_dump_folder=None))

    assert os.environ[CUDA_COREDUMP_WAIT_ENV] == "0"
    assert envs.SGLANG_CUDA_COREDUMP_BEFORE_CRASH_WAIT_SECS.get() == 0.0


def test_cuda_coredump_wait_keeps_explicit_value(clean_coredump_env):
    clean_coredump_env.setenv(CUDA_COREDUMP_WAIT_ENV, "30")

    _default_cuda_coredump_wait(SimpleNamespace(crash_dump_folder=None))

    assert os.environ[CUDA_COREDUMP_WAIT_ENV] == "30"


def test_cuda_coredump_wait_kept_when_user_coredumps_enabled(clean_coredump_env):
    clean_coredump_env.setenv("CUDA_ENABLE_USER_TRIGGERED_COREDUMP", "1")

    _default_cuda_coredump_wait(SimpleNamespace(crash_dump_folder=None))

    assert CUDA_COREDUMP_WAIT_ENV not in os.environ


def test_cuda_coredump_wait_kept_with_crash_dump_folder(clean_coredump_env, tmp_path):
    _default_cuda_coredump_wait(SimpleNamespace(crash_dump_folder=str(tmp_path)))

    assert CUDA_COREDUMP_WAIT_ENV not in os.environ


def test_diffusion_generator_kwargs_maps_nccl_port_to_master_port():
    kwargs = _diffusion_generator_kwargs(
        SimpleNamespace(
            model_path="Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
            tp_size=2,
            dp_size=1,
            dist_timeout=120,
            nccl_port=23456,
        )
    )

    assert kwargs == {
        "model_path": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "num_gpus": 2,
        "tp_size": 2,
        "dp_size": 1,
        "dist_timeout": 120,
        "master_port": 23456,
    }


def test_diffusion_generator_kwargs_omits_unset_master_port():
    kwargs = _diffusion_generator_kwargs(
        SimpleNamespace(model_path="Tongyi-MAI/Z-Image-Turbo")
    )

    assert kwargs["num_gpus"] == 1
    assert "master_port" not in kwargs


def _write_diffusers_checkpoint(root: Path, encoders: list[str]) -> str:
    """Write metadata and tiny weights for SGLang's real checkpoint sizing."""
    components = {name: ["transformers", "CLIPTextModel"] for name in encoders}
    components |= {
        "tokenizer": ["transformers", "CLIPTokenizer"],
        "unet": ["diffusers", "UNet2DConditionModel"],
        "vae": ["diffusers", "AutoencoderKL"],
        "scheduler": ["diffusers", "EulerDiscreteScheduler"],
    }
    for name in components:
        (root / name).mkdir()
    for name in encoders:
        save_file({"weight": torch.zeros(1)}, str(root / name / "model.safetensors"))
    index = {
        # No native SGLang pipeline, so SGLang falls back to Diffusers.
        "_class_name": "StableDiffusionXLPipeline",
        "_diffusers_version": "0.24.0",
        "feature_extractor": [None, None],
        **components,
    }
    (root / "model_index.json").write_text(json.dumps(index))
    return str(root)


def _resolve_text_encoder_precisions(kwargs: dict, encoders: list[str]) -> dict:
    """Resolve each encoder's precision the way SGLang's memory sizing does."""
    server_args = SimpleNamespace(
        pipeline_config=PipelineConfig.from_kwargs(dict(kwargs)),
        component_precisions=kwargs.get("component_precisions", {}),
    )
    return {name: resolve_component_precision(server_args, name) for name in encoders}


@pytest.mark.parametrize(
    "encoders",
    [
        pytest.param(["text_encoder", "text_encoder_2"], id="sdxl"),
        pytest.param(
            ["text_encoder", "text_encoder_2", "text_encoder_3"], id="three-encoders"
        ),
    ],
)
@pytest.mark.parametrize(
    "index_cached", [True, False], ids=["index-cached", "weights-only"]
)
def test_diffusers_text_encoder_precision_kwargs_sizes_every_encoder(
    tmp_path, encoders, index_cached, monkeypatch
):
    """Keep cached multi-encoder checkpoints usable by SGLang's auto-tuner."""
    kwargs = {
        "model_path": _write_diffusers_checkpoint(tmp_path, encoders),
        "num_gpus": 1,
    }
    # Exercise the auto-tuner too: a fix there must prompt shim removal even
    # when the fallback precision tuple stays unchanged.
    server_args = SimpleNamespace(
        model_path=kwargs["model_path"],
        pipeline_config=PipelineConfig.from_kwargs(dict(kwargs)),
        component_precisions={},
        performance_mode="auto",
        batching_max_size=1,
        quantization=None,
        transformer_weights_path=None,
        nunchaku_config=None,
        component_paths={},
        component_weights_paths={},
        component_quantizations={},
        model_subfolder=None,
        revision=None,
        tp_size=1,
    )
    monkeypatch.setattr(auto_tune.current_platform, "is_cpu", lambda: False)
    monkeypatch.setattr(auto_tune.current_platform, "is_mps", lambda: False)
    monkeypatch.setattr(
        auto_tune.current_platform, "device_shares_host_memory", lambda: False
    )
    tuner = SimpleNamespace(
        server_args=server_args, _get_min_available_device_memory_gb=lambda: 80
    )
    with pytest.raises(
        ValueError, match="No configured precision for 'text_encoder_2'"
    ):
        auto_tune.ServerArgsAutoTuner._fits_all_components_resident(tuner)

    if not index_cached:
        index_path = tmp_path / "model_index.json"
        index = index_path.read_text()
        index_path.unlink()
        from_kwargs = PipelineConfig.from_kwargs

        def resolve_config(config_kwargs):
            # Stand in for the metadata fetch during SGLang config resolution.
            index_path.write_text(index)
            return from_kwargs(config_kwargs)

        monkeypatch.setattr(PipelineConfig, "from_kwargs", resolve_config)

    patched = diffusers_text_encoder_precision_kwargs(kwargs)

    assert "component_precisions" not in kwargs
    server_args.component_precisions = patched["component_precisions"]
    assert auto_tune.ServerArgsAutoTuner._fits_all_components_resident(tuner)
    # The fallback loads every component at dit_precision (bf16).
    assert _resolve_text_encoder_precisions(patched, encoders) == {
        "text_encoder": torch.float16,
        **{name: torch.bfloat16 for name in encoders[1:]},
    }


def test_override_server_args_uses_declarative_resolution(monkeypatch):
    calls = []

    def declare(server_args, source, **fields):
        calls.append((server_args, source, fields))

    monkeypatch.setattr(sglang_compat, "declare_resolution", declare)
    server_args = SimpleNamespace()

    override_server_args(
        server_args,
        "dynamo.test",
        enable_memory_saver=True,
    )

    assert calls == [(server_args, "dynamo.test", {"enable_memory_saver": True})]
    assert not hasattr(server_args, "enable_memory_saver")


def test_override_server_args_supports_legacy_xpu_pin(monkeypatch):
    monkeypatch.setattr(sglang_compat, "declare_resolution", None)
    server_args = SimpleNamespace(enable_memory_saver=False)

    override_server_args(
        server_args,
        "dynamo.test",
        enable_memory_saver=True,
        load_format="legacy-loader",
    )

    assert server_args.enable_memory_saver is True
    assert server_args.load_format == "legacy-loader"


def test_publish_server_args_uses_runtime_context(monkeypatch):
    calls = []
    server_args = SimpleNamespace()
    monkeypatch.setattr(
        sglang_compat,
        "_sglang_publish",
        lambda value, *, role: calls.append((value, role)),
    )

    publish_server_args(server_args, role="encoder")

    assert calls == [(server_args, "encoder")]


def test_resolved_server_args_uses_declarative_view(monkeypatch):
    raw_server_args = SimpleNamespace(page_size=None)
    resolved_server_args_view = SimpleNamespace(page_size=64)

    monkeypatch.setattr(
        sglang_compat,
        "sglang_resolved_view",
        lambda server_args: resolved_server_args_view,
    )

    assert resolved_server_args(raw_server_args) is resolved_server_args_view
    assert raw_server_args.page_size is None


def test_compat_detects_ordered_cancellation_support(monkeypatch):
    request_stats = SimpleNamespace(
        __dataclass_fields__={"api_server_dispatch_finish_time": object()}
    )
    monkeypatch.setattr(sglang_compat, "APIServerReqTimeStats", request_stats)
    engine = SimpleNamespace(tokenizer_manager=SimpleNamespace(rid_to_state={}))

    assert sglang_compat.supports_disagg_prefill_cancel_anytime(engine)


@pytest.mark.parametrize(
    "engine",
    [
        SimpleNamespace(),
        SimpleNamespace(tokenizer_manager=SimpleNamespace(rid_to_state=[])),
    ],
)
def test_compat_rejects_runtime_without_request_registry(monkeypatch, engine):
    request_stats = SimpleNamespace(
        __dataclass_fields__={"api_server_dispatch_finish_time": object()}
    )
    monkeypatch.setattr(sglang_compat, "APIServerReqTimeStats", request_stats)

    assert not sglang_compat.supports_disagg_prefill_cancel_anytime(engine)


def test_compat_uses_current_sglang_model_config_accessor(monkeypatch):
    expected = SimpleNamespace(is_multimodal=True)
    server_args = SimpleNamespace()
    monkeypatch.setattr(
        sglang_compat,
        "sglang_model_config_of",
        lambda value: expected if value is server_args else None,
    )

    assert get_sglang_model_config(server_args) is expected


def test_compat_uses_legacy_sglang_model_config_accessor(monkeypatch):
    expected = SimpleNamespace(is_multimodal=False)
    server_args = SimpleNamespace(get_model_config=lambda: expected)
    monkeypatch.setattr(
        sglang_compat,
        "sglang_model_config_of",
        lambda _: pytest.fail("current accessor should not run for legacy ServerArgs"),
    )

    assert get_sglang_model_config(server_args) is expected


def test_compat_uses_current_sglang_mla_accessor(monkeypatch):
    server_args = SimpleNamespace()
    monkeypatch.setattr(
        sglang_compat,
        "sglang_use_mla_backend",
        lambda value: value is server_args,
    )

    assert sglang_uses_mla_backend(server_args) is True


def test_compat_uses_legacy_sglang_mla_accessor(monkeypatch):
    server_args = SimpleNamespace(use_mla_backend=lambda: True)
    monkeypatch.setattr(
        sglang_compat,
        "sglang_use_mla_backend",
        lambda _: pytest.fail("current accessor should not run for legacy ServerArgs"),
    )

    assert sglang_uses_mla_backend(server_args) is True


def test_config_uses_resolved_server_args_after_runtime_init(monkeypatch):
    raw_server_args = SimpleNamespace(page_size=None, disaggregation_mode="null")
    resolved_server_args = SimpleNamespace(page_size=64, disaggregation_mode="null")
    monkeypatch.setattr(
        sglang_compat,
        "sglang_resolved_view",
        lambda server_args: resolved_server_args,
    )
    config = sglang_args.Config(raw_server_args, SimpleNamespace())
    runtime_server_args = config.use_resolved_server_args(raw_server_args)

    assert raw_server_args.page_size is None
    assert runtime_server_args is resolved_server_args
    assert config.server_args.page_size == 64


@pytest.fixture(autouse=True)
def _cpu_engine_when_no_accelerator(monkeypatch):
    """Honor the file's gpu_0 contract on hosts with no accelerator.

    Many tests here run parse_args, and SGLang's ServerArgs.__post_init__
    auto-detects a device only when --device is not given; on a host with no
    accelerator the detection walks every platform and ends in
    NotImplementedError (get_device -> SRTPlatform(unknown), verified on the
    amd64 image with the GPU masked). SGLANG_USE_CPU_ENGINE=1 is SGLang's
    public knob that makes the detection return "cpu". Set it only when CUDA
    is absent so GPU hosts keep exercising the real detection path, and clear
    the lru_caches on both probes so a worker that cached the no-env result
    while running another file's tests cannot poison this one (and vice
    versa on teardown, via the second clear).
    """
    import torch

    if torch.cuda.is_available():
        yield
        return
    # The package re-exports both probes from utils.common (0.5.23) and
    # utils.device (1.0).
    import sglang.srt.utils as _sgl_utils

    monkeypatch.setenv("SGLANG_USE_CPU_ENGINE", "1")
    _sgl_utils.is_cpu.cache_clear()
    _sgl_utils.get_device.cache_clear()
    yield
    _sgl_utils.is_cpu.cache_clear()
    _sgl_utils.get_device.cache_clear()


@pytest.mark.parametrize(
    "reserved_path", ["control/start_profile", "update/model_taints"]
)
def test_configured_engine_route_cannot_replace_built_in_route(reserved_path):
    handler = object.__new__(DecodeWorkerHandler)
    handler.engine = SimpleNamespace(custom_method=lambda: None)
    handler.config = SimpleNamespace(
        dynamo_args=SimpleNamespace(engine_routes=[f"{reserved_path}=custom_method"])
    )

    registered_routes = []

    class Runtime:
        def register_engine_route(self, path, route_handler):
            registered_routes.append((path, route_handler))

    with pytest.raises(
        ValueError,
        match=(
            rf"Configured SGLang engine route /engine/{reserved_path} "
            r"collides with a built-in route"
        ),
    ):
        handler.register_engine_routes(Runtime())

    assert registered_routes == []


@pytest.mark.parametrize(
    ("input_name", "output_name", "worker_name", "expected"),
    [
        ("Tokens", "Prefill", "Prefill", True),
        ("Tokens", "Chat", "Decode", True),
        ("Tokens", "Completions", "Aggregated", True),
        ("Tokens", "Empty", "Prefill", False),
        ("Tokens", "Empty", "Decode", False),
        ("Text", "Chat", "Aggregated", False),
        ("Tokens", "Embedding", "Aggregated", False),
    ],
)
def test_engine_generate_capability_registration_gate(
    input_name, output_name, worker_name, expected
):
    if sglang_register is None:
        pytest.skip("dynamo.sglang.register is unavailable")

    assert (
        sglang_register._supports_engine_generate(
            getattr(sglang_register.ModelInput, input_name),
            getattr(sglang_register.ModelType, output_name),
            getattr(sglang_register.WorkerType, worker_name),
        )
        is expected
    )


def test_builtin_engine_routes_include_model_taint_update(monkeypatch):
    handler = object.__new__(DecodeWorkerHandler)
    handler.engine = SimpleNamespace(
        tokenizer_manager=SimpleNamespace(
            pause_generation=lambda: None,
            continue_generation=lambda: None,
            release_memory_occupation=lambda: None,
            resume_memory_occupation=lambda: None,
        )
    )
    handler.generate_endpoint = object()
    handler.config = SimpleNamespace(dynamo_args=SimpleNamespace(engine_routes=[]))

    registered_routes = []
    taint_route_endpoints = []

    class Runtime:
        def register_engine_route(self, path, route_handler):
            registered_routes.append((path, route_handler))

    runtime = Runtime()
    monkeypatch.setattr(
        "dynamo.sglang.request_handlers.handler_base.register_model_taint_route",
        lambda candidate_runtime, endpoint: taint_route_endpoints.append(
            (candidate_runtime, endpoint)
        ),
    )

    handler.register_engine_routes(runtime)

    assert taint_route_endpoints == [(runtime, handler.generate_endpoint)]
    assert {path for path, _ in registered_routes} >= {
        "control/start_profile",
        "control/stop_profile",
        "pause_generation",
        "continue_generation",
        "release_memory_occupation",
        "resume_memory_occupation",
    }


def _make_sglang_config(**overrides):
    config = DynamoSGLangConfig()
    config.use_sglang_tokenizer = False
    config.multimodal_encode_worker = False
    config.multimodal_worker = False
    config.enable_multimodal = False
    config.dedicated_mm_encoder = False
    config.embedding_transfer_mode = EmbeddingTransferMode.NIXL_WRITE
    config.embedding_worker = False
    config.image_diffusion_worker = False
    config.video_generation_worker = False
    config.enable_rl = False
    config.frontend_decoding = False
    config.sglang_trace_level = 2
    config.fpm_trace = False
    config.disagg_config = None
    config.disagg_config_key = None
    for key, value in overrides.items():
        setattr(config, key, value)
    return config


@pytest.mark.asyncio
async def test_parse_args_enables_incremental_streaming_before_resolution(
    monkeypatch, mock_sglang_cli
):
    server_args = SimpleNamespace(
        disaggregation_mode="null",
        dllm_algorithm=None,
        kv_events_config=None,
        get_model_config=lambda: SimpleNamespace(is_multimodal=False),
    )

    def resolve(parsed_args):
        assert parsed_args.incremental_streaming_output is True
        server_args.incremental_streaming_output = (
            parsed_args.incremental_streaming_output
        )
        return server_args

    monkeypatch.setattr("dynamo.sglang.args.ServerArgs.from_cli_args", resolve)
    mock_sglang_cli(model="/tmp")

    config = await parse_args(sys.argv[1:])

    assert config.server_args.incremental_streaming_output is True


@pytest.mark.asyncio
async def test_parse_args_gateway_workers_sets_raw_tokenizer_worker_num(
    monkeypatch, mock_sglang_cli, tmp_path
):
    # PortArgs.init_new reads the raw tokenizer_worker_num; a resolved-only
    # value leaves the leader without a worker IPC socket.
    seen = {}

    def resolve(parsed_args):
        seen["tokenizer_worker_num"] = parsed_args.tokenizer_worker_num
        return SimpleNamespace(
            disaggregation_mode="null",
            dllm_algorithm=None,
            kv_events_config=None,
            tokenizer_worker_num=parsed_args.tokenizer_worker_num,
            get_model_config=lambda: SimpleNamespace(is_multimodal=False),
        )

    monkeypatch.setattr("dynamo.sglang.args.ServerArgs.from_cli_args", resolve)
    mock_sglang_cli("--model-path", str(tmp_path), "--gateway-workers", "2")

    await parse_args(sys.argv[1:])

    assert seen["tokenizer_worker_num"] == 2

    seen.clear()
    mock_sglang_cli(
        "--model-path",
        str(tmp_path),
        "--gateway-workers",
        "3",
        "--tokenizer-worker-num",
        "2",
    )
    with pytest.raises(ValueError, match="conflicts with --tokenizer-worker-num"):
        await parse_args(sys.argv[1:])
    assert not seen


def _dcp_server_args_stub(**overrides):
    """Minimal resolved ServerArgs surface that parse_args reads."""
    stub = SimpleNamespace(
        disaggregation_mode="null",
        dllm_algorithm=None,
        kv_events_config=None,
        dcp_size=1,
        attention_backend=None,
        prefill_attention_backend=None,
        decode_attention_backend=None,
        dsa_prefill_backend=None,
        dsa_decode_backend=None,
        use_mla_backend=lambda: False,
        get_model_config=lambda: SimpleNamespace(is_multimodal=False),
    )
    for name, value in overrides.items():
        setattr(stub, name, value)
    return stub


@pytest.mark.asyncio
async def test_parse_args_rejects_dcp_on_backend_without_dcp_support(
    monkeypatch, mock_sglang_cli, tmp_path
):
    monkeypatch.setattr(
        "dynamo.sglang.args.ServerArgs.from_cli_args",
        lambda _: _dcp_server_args_stub(dcp_size=2, attention_backend="fa3"),
    )
    mock_sglang_cli(model=str(tmp_path))

    with pytest.raises(ValueError) as excinfo:
        await parse_args(sys.argv[1:])

    message = str(excinfo.value)
    assert "'fa3'" in message
    assert "--dcp-size 1" in message
    assert "automatically" in message


@pytest.mark.asyncio
async def test_parse_args_rejects_default_chat_template_kwargs(
    monkeypatch, mock_sglang_cli, tmp_path
):
    monkeypatch.setattr(
        "dynamo.sglang.args.ServerArgs.from_cli_args",
        lambda _: _dcp_server_args_stub(
            default_chat_template_kwargs={"clear_thinking": False}
        ),
    )
    mock_sglang_cli(model=str(tmp_path))

    with pytest.raises(ValueError) as excinfo:
        await parse_args(sys.argv[1:])

    message = str(excinfo.value)
    assert "has no effect on a Dynamo worker" in message
    assert "python -m dynamo.frontend" in message


@pytest.mark.asyncio
async def test_parse_args_rejects_dcp_on_decode_only_unsupported_backend(
    monkeypatch, mock_sglang_cli, tmp_path
):
    monkeypatch.setattr(
        "dynamo.sglang.args.ServerArgs.from_cli_args",
        lambda _: _dcp_server_args_stub(
            dcp_size=2,
            prefill_attention_backend="triton",
            decode_attention_backend="fa3",
        ),
    )
    mock_sglang_cli(model=str(tmp_path))

    with pytest.raises(ValueError) as excinfo:
        await parse_args(sys.argv[1:])

    message = str(excinfo.value)
    assert "decode attention backend 'fa3'" in message
    assert "prefill attention backend" not in message


@pytest.mark.asyncio
async def test_parse_args_does_not_call_a_phase_flag_automatic(
    monkeypatch, mock_sglang_cli, tmp_path
):
    monkeypatch.setattr(
        "dynamo.sglang.args.ServerArgs.from_cli_args",
        lambda _: _dcp_server_args_stub(dcp_size=2, decode_attention_backend="fa3"),
    )
    mock_sglang_cli(model=str(tmp_path), decode_attention_backend="fa3")

    with pytest.raises(ValueError) as excinfo:
        await parse_args(sys.argv[1:])

    message = str(excinfo.value)
    assert "decode attention backend 'fa3'" in message
    assert "automatically" not in message


@pytest.mark.asyncio
async def test_resolved_server_args_rejects_an_automatic_unsupported_backend(
    monkeypatch, mock_sglang_cli, tmp_path
):
    """The backend SGLang chooses for itself is only readable from the engine.

    On the pinned SGLang release ``ServerArgs`` still holds what the caller
    asked for, so a launch that passes no attention backend reaches parse_args
    with all three fields unset. The engine resolves fa3 afterwards, and the
    check on its configuration is the one that catches it.
    """
    cli_server_args = _dcp_server_args_stub(dcp_size=2)
    monkeypatch.setattr(
        "dynamo.sglang.args.ServerArgs.from_cli_args", lambda _: cli_server_args
    )
    mock_sglang_cli(model=str(tmp_path))

    config = await parse_args(sys.argv[1:])
    assert config.server_args is cli_server_args

    engine_server_args = _dcp_server_args_stub(dcp_size=2, attention_backend="fa3")
    with pytest.raises(ValueError) as excinfo:
        config.use_resolved_server_args(engine_server_args)

    message = str(excinfo.value)
    assert "'fa3'" in message
    assert "automatically" in message
    assert config.server_args is cli_server_args


@pytest.mark.asyncio
async def test_prepare_snapshot_engine_rejects_dcp_before_warmup(monkeypatch):
    """Snapshot mode warms the engine with a real request of its own.

    That warmup runs before any init function reaches
    ``use_resolved_server_args``, so the snapshot engine has to be checked
    where it is built.
    """
    from dynamo.sglang import snapshot as sglang_snapshot

    monkeypatch.setattr(
        sglang_snapshot,
        "SnapshotConfig",
        SimpleNamespace(from_env=lambda: SimpleNamespace()),
    )
    monkeypatch.setattr(sglang_snapshot, "configure_snapshot_capture_env", lambda: None)
    monkeypatch.setattr(sglang_snapshot, "override_server_args", lambda *a, **kw: None)

    engine_server_args = _dcp_server_args_stub(dcp_size=2, attention_backend="fa3")
    monkeypatch.setattr(
        sglang_snapshot.sgl,
        "Engine",
        lambda server_args: SimpleNamespace(server_args=engine_server_args),
    )

    warmed = []

    async def _warmup(engine, server_args):
        warmed.append(engine)

    monkeypatch.setattr(sglang_snapshot, "warmup_engine", _warmup)

    config = sglang_args.Config(_dcp_server_args_stub(dcp_size=2), SimpleNamespace())

    with pytest.raises(ValueError) as excinfo:
        await sglang_snapshot.prepare_snapshot_engine(config)

    assert "'fa3'" in str(excinfo.value)
    assert warmed == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overrides",
    [
        {"dcp_size": 2, "attention_backend": "triton"},
        {"dcp_size": 1, "attention_backend": "fa3"},
        {
            "dcp_size": 2,
            "attention_backend": "flashinfer",
            "use_mla_backend": lambda: True,
        },
        {
            "dcp_size": 2,
            "attention_backend": "fa3",
            "disaggregation_mode": "prefill",
            "use_mla_backend": lambda: True,
        },
    ],
    ids=["dcp-capable-backend", "dcp-disabled", "mla-model", "mla-prefill-worker"],
)
async def test_parse_args_accepts_supported_dcp_configurations(
    monkeypatch, mock_sglang_cli, tmp_path, overrides
):
    """Accept supported backends, disabled DCP, and MLA prefill-only workers."""
    server_args = _dcp_server_args_stub(**overrides)
    monkeypatch.setattr(
        "dynamo.sglang.args.ServerArgs.from_cli_args", lambda _: server_args
    )
    mock_sglang_cli(model=str(tmp_path))

    config = await parse_args(sys.argv[1:])

    assert config.server_args is server_args
    assert config.use_resolved_server_args(server_args) is not None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overrides, default_backend, expected_backend, automatic",
    [
        ({"attention_backend": "fa3"}, None, "fa3", False),
        ({"decode_attention_backend": "fa4"}, None, "fa4", False),
        ({"attention_backend": "flashmla"}, None, "flashmla", False),
        # No backend passed: SGLang picks fa3 for MLA on Hopper.
        ({}, "fa3", "fa3", True),
    ],
    ids=["explicit-fa3", "decode-fa4", "explicit-flashmla", "hopper-default-fa3"],
)
async def test_parse_args_rejects_mla_dcp_on_backend_without_dcp_decode(
    monkeypatch,
    mock_sglang_cli,
    tmp_path,
    overrides,
    default_backend,
    expected_backend,
    automatic,
):
    """MLA DCP decode must reject a backend that returns no LSE before the engine.

    Otherwise SGLang crashes at decode CUDA graph capture with
    ``too many values to unpack (expected 2)``.
    """
    if automatic:
        monkeypatch.setattr(
            "dynamo.sglang._compat.sglang_get_default_attn_backend",
            lambda *_: default_backend,
        )
    monkeypatch.setattr(
        "dynamo.sglang.args.ServerArgs.from_cli_args",
        lambda _: _dcp_server_args_stub(
            dcp_size=2, use_mla_backend=lambda: True, **overrides
        ),
    )
    mock_sglang_cli(model=str(tmp_path), **overrides)

    with pytest.raises(ValueError) as excinfo:
        await parse_args(sys.argv[1:])

    message = str(excinfo.value)
    assert f"decode attention backend '{expected_backend}'" in message
    assert "--attention-backend flashinfer" in message
    assert "--dcp-size 1" in message
    assert ("automatically" in message) is automatic


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "overrides",
    [{}, {"attention_backend": "dsa"}],
    ids=["dsa-model-default", "explicit-dsa"],
)
async def test_parse_args_rejects_mla_dcp_on_dsa_backend(
    monkeypatch, mock_sglang_cli, tmp_path, overrides
):
    """Older SGLang builds must reject DSA decode without DCP support."""
    # The platform default alone would accept; the DSA override must win.
    monkeypatch.setattr(
        "dynamo.sglang._compat.sglang_get_default_attn_backend",
        lambda *_: "flashinfer",
    )
    # DSA is rejected only on SGLang builds without DSA DCP decode (< 0.5.22).
    # Pin that condition so the test does not depend on the installed SGLang.
    monkeypatch.setattr(
        "dynamo.sglang.args.sglang_dsa_supports_decode_context_parallel",
        lambda _: False,
    )
    hf_config = SimpleNamespace(
        architectures=["DeepseekV32ForCausalLM"], index_topk=2048
    )
    monkeypatch.setattr(
        "dynamo.sglang.args.ServerArgs.from_cli_args",
        lambda _: _dcp_server_args_stub(
            dcp_size=2,
            use_mla_backend=lambda: True,
            get_model_config=lambda: SimpleNamespace(
                is_multimodal=False, hf_config=hf_config
            ),
            **overrides,
        ),
    )
    mock_sglang_cli(model=str(tmp_path), **overrides)

    with pytest.raises(ValueError) as excinfo:
        await parse_args(sys.argv[1:])

    message = str(excinfo.value)
    assert "decode attention backend 'dsa'" in message
    assert "Use --dcp-size 1." in message
    assert "flashinfer" not in message
    assert ("automatically" in message) is not overrides


@pytest.mark.asyncio
@pytest.mark.parametrize("decode_backend", ["cutedsl_mla", "fa3"])
@pytest.mark.parametrize(
    "architecture",
    ["KimiK3ForConditionalGeneration", "KimiK31ForConditionalGeneration"],
)
async def test_kimi_k3_dcp_defers_automatic_backend_until_engine_resolution(
    monkeypatch, mock_sglang_cli, tmp_path, decode_backend, architecture
):
    """Defer Kimi-K3/K3.1 backend prediction; still check the resolved decode."""
    platform_default = Mock(return_value="fa3")
    monkeypatch.setattr(
        "dynamo.sglang._compat.sglang_get_default_attn_backend", platform_default
    )
    hf_config = SimpleNamespace(architectures=[architecture])
    server_args = _dcp_server_args_stub(
        dcp_size=2,
        use_mla_backend=lambda: True,
        get_model_config=lambda: SimpleNamespace(
            is_multimodal=False, hf_config=hf_config
        ),
    )
    monkeypatch.setattr(
        "dynamo.sglang.args.ServerArgs.from_cli_args", lambda _: server_args
    )
    mock_sglang_cli(model=str(tmp_path))

    config = await parse_args(sys.argv[1:])

    assert config.server_args is server_args
    assert server_args.decode_attention_backend is None
    platform_default.assert_not_called()
    engine_args = SimpleNamespace(**vars(server_args))
    engine_args.prefill_attention_backend = "trtllm_mla"
    engine_args.decode_attention_backend = decode_backend
    if decode_backend == "fa3":
        with pytest.raises(ValueError, match="decode attention backend 'fa3'"):
            config.use_resolved_server_args(engine_args)
    else:
        resolved = config.use_resolved_server_args(engine_args)
        assert resolved.decode_attention_backend == "cutedsl_mla"
        assert config.server_args is resolved


def _sglang_accepts_nsa_alias() -> bool:
    try:
        from sglang.srt.arg_groups.choices import removed_choice_message
    except ImportError:
        # SGLang 0.5.23 keeps nsa as a deprecated dsa alias.
        return True
    return removed_choice_message("attention_backend", "nsa") is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "backend",
    [
        "dsa",
        pytest.param(
            "nsa",
            marks=pytest.mark.skipif(
                not _sglang_accepts_nsa_alias(),
                reason="SGLang 1.0 removed the nsa alias",
            ),
        ),
    ],
)
async def test_parse_args_accepts_sparse_mla_dcp_when_engine_supports_it(
    monkeypatch, mock_sglang_cli, tmp_path, backend
):
    monkeypatch.setattr(sglang_compat, "_sglang_has_dsa_dcp_module", lambda _: True)
    monkeypatch.setattr(
        sglang_compat, "sglang_get_platform", lambda: SimpleNamespace(device_sm=100)
    )
    server_args = _dcp_server_args_stub(
        dcp_size=8,
        use_mla_backend=lambda: True,
        attention_backend=backend,
        dsa_prefill_backend="trtllm",
        dsa_decode_backend="trtllm",
    )
    monkeypatch.setattr(sglang_args.ServerArgs, "from_cli_args", lambda _: server_args)
    mock_sglang_cli(model=str(tmp_path), attention_backend=backend)

    config = await parse_args(sys.argv[1:])

    assert config.server_args is server_args
    assert config.use_resolved_server_args(server_args).attention_backend == backend


@pytest.mark.parametrize("probe_result", [object(), None, ModuleNotFoundError()])
def test_dsa_dcp_module_probe_handles_older_engines(monkeypatch, probe_result):
    def find_spec(module_name):
        assert module_name == "sglang.srt.layers.attention.dsa.dsa_dcp"
        if isinstance(probe_result, Exception):
            raise probe_result
        return probe_result

    monkeypatch.setattr(sglang_compat.importlib.util, "find_spec", find_spec)
    probe = sglang_compat._sglang_has_dsa_dcp_module
    probe.cache_clear()
    try:
        assert probe("sglang.srt.layers.attention.dsa.dsa_dcp") is (
            probe_result is not None and not isinstance(probe_result, Exception)
        )
    finally:
        probe.cache_clear()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prefill,decode,sm,kimi_k31,sharded,supported",
    [
        ("fa3", "fa3", 90, False, False, False),
        ("flashmla_kv", "flashmla_kv", 90, False, False, False),
        (None, "fa3", 90, False, False, False),
        ("fa3", None, 90, False, False, False),
        ("trtllm", "trtllm", 90, False, False, False),
        (None, "trtllm", 90, False, False, False),
        (None, "flashmla_kv", 100, False, False, False),
        ("trtllm", "trtllm", 100, False, False, True),
        ("trtllm", "trtllm", 103, False, False, True),
        ("trtllm", "trtllm", 107, False, False, False),
        ("flashmla_kv", "flashmla_kv", 107, True, False, False),
        ("flashmla_kv", "flashmla_kv", 107, True, True, True),
        ("flashmla_kv", "flashmla_kv", 90, True, True, True),
        ("trtllm", "trtllm", 107, True, True, True),
        ("trtllm", "flashmla_kv", 107, True, True, False),
        ("flashmla_kv", "trtllm", 100, True, True, False),
        ("prims_ts", "prims_ts", 100, False, False, False),
        ("prims_ts", "prims_ts", 103, True, False, False),
        ("prims_ts", "prims_ts", 100, True, True, True),
        ("prims_ts", "prims_ts", 103, True, True, True),
        ("prims_ts", "prims_ts", 107, True, True, True),
        ("prims_ts", "prims_ts", 90, True, True, False),
        ("prims_ts", "prims_ts", 120, True, True, False),
        (None, "prims_ts", 103, True, True, True),
        ("prims_ts", "trtllm", 100, True, True, False),
    ],
)
async def test_dsa_dcp_requires_supported_kernel_pair(
    monkeypatch,
    mock_sglang_cli,
    tmp_path,
    prefill,
    decode,
    sm,
    kimi_k31,
    sharded,
    supported,
):
    monkeypatch.setattr(
        sglang_compat,
        "_sglang_has_dsa_dcp_module",
        lambda name: not name.endswith("dsa_dcp_sharded") or sharded,
    )
    monkeypatch.setattr(
        sglang_compat, "sglang_get_platform", lambda: SimpleNamespace(device_sm=sm)
    )
    architecture = (
        "KimiK31ForConditionalGeneration" if kimi_k31 else "DeepseekV32ForCausalLM"
    )
    server_args = _dcp_server_args_stub(
        dcp_size=8,
        use_mla_backend=lambda: True,
        attention_backend="dsa",
        dsa_prefill_backend=prefill,
        dsa_decode_backend=decode,
        get_model_config=lambda: SimpleNamespace(
            is_multimodal=False, hf_config=SimpleNamespace(architectures=[architecture])
        ),
    )
    monkeypatch.setattr(sglang_args.ServerArgs, "from_cli_args", lambda _: server_args)
    mock_sglang_cli(model=str(tmp_path), attention_backend="dsa")

    if supported:
        config = await parse_args(sys.argv[1:])
        resolved = config.use_resolved_server_args(server_args)
        assert resolved.dsa_prefill_backend == prefill
        assert resolved.dsa_decode_backend == decode
    else:
        with pytest.raises(ValueError, match="selected DSA kernels"):
            await parse_args(sys.argv[1:])


@pytest.mark.asyncio
async def test_dsa_dcp_rechecks_unresolved_kernels_after_engine_selection(
    monkeypatch, mock_sglang_cli, tmp_path
):
    monkeypatch.setattr(sglang_compat, "_sglang_has_dsa_dcp_module", lambda _: True)
    monkeypatch.setattr(
        sglang_compat, "sglang_get_platform", lambda: SimpleNamespace(device_sm=100)
    )
    raw_args = _dcp_server_args_stub(
        dcp_size=8, use_mla_backend=lambda: True, attention_backend="dsa"
    )
    monkeypatch.setattr(sglang_args.ServerArgs, "from_cli_args", lambda _: raw_args)
    mock_sglang_cli(model=str(tmp_path), attention_backend="dsa")
    config = await parse_args(sys.argv[1:])

    engine_args = SimpleNamespace(**vars(raw_args))
    engine_args.dsa_prefill_backend = engine_args.dsa_decode_backend = "fa3"
    with pytest.raises(ValueError, match="selected DSA kernels"):
        config.use_resolved_server_args(engine_args)


def _raise_runtime_error(*_):
    """Simulate a model-config lookup failure during backend prediction."""
    raise RuntimeError("model config unavailable")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "default_backend",
    ["flashinfer", None, _raise_runtime_error],
    ids=["dcp-capable-default", "unknown-default", "default-lookup-fails"],
)
async def test_parse_args_accepts_mla_dcp_when_default_backend_is_not_known_bad(
    monkeypatch, mock_sglang_cli, tmp_path, default_backend, caplog
):
    """Keep valid or unknown MLA defaults usable, warning if prediction fails."""
    helper = (
        default_backend if callable(default_backend) else lambda *_: default_backend
    )
    monkeypatch.setattr("dynamo.sglang._compat.sglang_get_default_attn_backend", helper)
    server_args = _dcp_server_args_stub(dcp_size=2, use_mla_backend=lambda: True)
    monkeypatch.setattr(
        "dynamo.sglang.args.ServerArgs.from_cli_args", lambda _: server_args
    )
    mock_sglang_cli(model=str(tmp_path))

    with caplog.at_level(logging.WARNING):
        config = await parse_args(sys.argv[1:])

    assert config.server_args is server_args
    lookup_failed = default_backend is _raise_runtime_error
    assert ("Could not predict SGLang's default" in caplog.text) is lookup_failed


@pytest.mark.asyncio
async def test_parse_args_applies_dynamo_defaults_before_resolution(
    monkeypatch, mock_sglang_cli
):
    monkeypatch.setenv("DYN_FORWARDPASS_METRIC_PORT", "23456")
    server_args = SimpleNamespace(
        disaggregation_mode="null",
        dllm_algorithm="dream",
        enable_forward_pass_metrics=True,
        kv_events_config=None,
        max_running_requests=8,
        get_model_config=lambda: SimpleNamespace(is_multimodal=False),
    )

    def resolve(parsed_args):
        assert parsed_args.enable_forward_pass_metrics is True
        assert parsed_args.max_running_requests == 8
        return server_args

    monkeypatch.setattr("dynamo.sglang.args.ServerArgs.from_cli_args", resolve)
    mock_sglang_cli("--model", "/tmp", "--dllm-algorithm", "dream")

    await parse_args(sys.argv[1:])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("snapshot_enabled", "expected"),
    [
        (False, False),
        (True, True),
    ],
)
async def test_parse_args_sets_raw_memory_saver_before_resolution(
    monkeypatch, mock_sglang_cli, tmp_path, snapshot_enabled, expected
):
    monkeypatch.delenv("DYN_GMS_USE_V1", raising=False)
    for name in (
        "NCCL_CUMEM_ENABLE",
        "NCCL_NVLS_ENABLE",
        "NCCL_IB_DISABLE",
        "NCCL_RAS_ENABLE",
        "TORCH_NCCL_ENABLE_MONITORING",
        "TORCH_NCCL_DUMP_ON_TIMEOUT",
        "HF_HUB_OFFLINE",
    ):
        monkeypatch.delenv(name, raising=False)
    for name in (
        "NCCL_CUMEM_ENABLE",
        "NCCL_NVLS_ENABLE",
        "NCCL_IB_DISABLE",
        "NCCL_RAS_ENABLE",
        "TORCH_NCCL_ENABLE_MONITORING",
    ):
        monkeypatch.setenv(name, "unexpected")
    if snapshot_enabled:
        monkeypatch.setenv(SNAPSHOT_CONTROL_DIR_ENV, str(tmp_path))
    else:
        monkeypatch.delenv(SNAPSHOT_CONTROL_DIR_ENV, raising=False)
    server_args = SimpleNamespace(
        disaggregation_mode="null",
        dllm_algorithm=None,
        kv_events_config=None,
        get_model_config=lambda: SimpleNamespace(is_multimodal=False),
    )

    def resolve(parsed_args):
        if snapshot_enabled:
            assert os.environ["NCCL_CUMEM_ENABLE"] == "unexpected"
            assert os.environ["NCCL_NVLS_ENABLE"] == "unexpected"
            assert os.environ["NCCL_IB_DISABLE"] == "1"
            assert os.environ["NCCL_RAS_ENABLE"] == "0"
            assert os.environ["TORCH_NCCL_ENABLE_MONITORING"] == "0"
            assert os.environ["TORCH_NCCL_DUMP_ON_TIMEOUT"] == "0"
            assert os.environ["HF_HUB_OFFLINE"] == "1"
        # SGLang copies this raw field unchanged; configuration resolution does
        # not update it before the parent process launches the scheduler.
        server_args.enable_memory_saver = parsed_args.enable_memory_saver
        return server_args

    monkeypatch.setattr("dynamo.sglang.args.ServerArgs.from_cli_args", resolve)
    mock_sglang_cli(model=str(tmp_path))

    config = await parse_args(sys.argv[1:])

    assert config.server_args.enable_memory_saver is expected


@pytest.mark.asyncio
async def test_parse_args_disables_raw_fpm_for_snapshot_with_metric_port(
    monkeypatch, mock_sglang_cli, tmp_path
):
    monkeypatch.setattr(
        "dynamo.sglang.args.configure_snapshot_capture_env", lambda: None
    )
    monkeypatch.delenv("DYN_GMS_USE_V1", raising=False)
    monkeypatch.setenv(SNAPSHOT_CONTROL_DIR_ENV, str(tmp_path))
    monkeypatch.setenv("DYN_FORWARDPASS_METRIC_PORT", "23456")
    server_args = SimpleNamespace(
        disaggregation_mode="null",
        dllm_algorithm=None,
        enable_forward_pass_metrics=False,
        kv_events_config=None,
        get_model_config=lambda: SimpleNamespace(is_multimodal=False),
    )

    def resolve(parsed_args):
        assert parsed_args.enable_forward_pass_metrics is False
        return server_args

    monkeypatch.setattr("dynamo.sglang.args.ServerArgs.from_cli_args", resolve)
    mock_sglang_cli(model=str(tmp_path))

    config = await parse_args(sys.argv[1:])

    assert config.server_args.enable_forward_pass_metrics is False


def test_compat_filters_async_generate_kwargs_for_older_engines():
    class OldEngine:
        async def async_generate(self, input_ids=None, sampling_params=None):
            return None

    kwargs = {
        "input_ids": [1, 2, 3],
        "return_routed_experts": True,
    }

    assert filter_supported_async_generate_kwargs(OldEngine(), kwargs) == {
        "input_ids": [1, 2, 3]
    }


@pytest.mark.parametrize("salt", [None, "", "tenant-a"])
def test_cache_salt_kwargs_for_older_engines(salt):
    class OldEngine:
        async def async_generate(self, input_ids=None):
            return None

    if salt:
        with pytest.raises(ValueError, match="cache_salt is not supported"):
            cache_salt_kwargs(OldEngine(), salt)
    else:
        assert cache_salt_kwargs(OldEngine(), salt) == {}


def test_cache_salt_kwargs_preserves_supported_salt():
    class SaltedEngine:
        async def async_generate(self, cache_salt=None):
            return None

    assert cache_salt_kwargs(SaltedEngine(), "tenant-a") == {"cache_salt": "tenant-a"}


def test_compat_keeps_async_generate_kwargs_for_newer_engines():
    class NewEngine:
        async def async_generate(self, return_routed_experts=False):
            return None

    kwargs = {"return_routed_experts": True}

    assert filter_supported_async_generate_kwargs(NewEngine(), kwargs) == kwargs


def test_compat_keeps_async_generate_kwargs_for_variadic_engines():
    class VariadicEngine:
        async def async_generate(self, **kwargs):
            return None

    kwargs = {"return_routed_experts": True}

    assert filter_supported_async_generate_kwargs(VariadicEngine(), kwargs) == kwargs


@pytest.mark.asyncio
async def test_external_mm_hashes_rebuild_padding_after_hash_override(monkeypatch):
    # Deferred so marker-only collection does not require SGLang runtime modules.
    from sglang.srt.managers.schedule_batch import Modality, MultimodalDataItem

    # The repair applies to SGLang builds that still derive pad values from
    # caller hashes.
    monkeypatch.setattr(
        sglang_compat,
        "sglang_uses_engine_owned_mm_identity",
        lambda mm_processor=None: False,
    )
    item = MultimodalDataItem(modality=Modality.IMAGE, pad_value=91, offsets=[(1, 2)])
    mm_inputs = SimpleNamespace(mm_items=[item], padded_input_ids=[1, 7, 7, 4])
    tokenized = SimpleNamespace(input_ids=[1, 2, 3, 4], mm_inputs=mm_inputs)

    class TokenizerManager:
        async def _tokenize_one_request(self, obj):
            return tokenized

    class MmHashEngine:
        tokenizer_manager = TokenizerManager()

        async def async_generate(self, mm_hashes=None):
            return None

    engine = MmHashEngine()
    assert supports_external_mm_hashes(engine)
    patched = engine.tokenizer_manager._tokenize_one_request
    result = await patched(SimpleNamespace(mm_hashes=["abc"]))

    assert result.mm_inputs.padded_input_ids == [1, 91, 91, 4]
    assert supports_external_mm_hashes(engine)
    assert engine.tokenizer_manager._tokenize_one_request is patched


_IM_START, _IM_END, _IMAGE, _IMG_OPEN = "<|im_start|>", "<|im_end|>", "<image>", "<img>"


def _control_token_engine(engine_ids_for):
    """An engine whose tokenize step returns `engine_ids_for(obj)` with media.

    The tokenizer is a character tokenizer with four control tokens. Also
    returns it bare, to build the ids a caller sends.
    """
    # Deferred so marker-only collection does not require SGLang runtime modules.
    from tokenizers import Tokenizer, decoders, models
    from transformers import PreTrainedTokenizerFast

    alphabet = sorted(set(f"{_IM_START}{_IM_END}{_IMAGE}{_IMG_OPEN}userhi\n "))
    tokenizer = Tokenizer(models.BPE({ch: i for i, ch in enumerate(alphabet)}, []))
    tokenizer.decoder = decoders.Fuse()
    tokenizer.add_special_tokens([_IM_START, _IM_END, _IMAGE, _IMG_OPEN])

    class TokenizerManager:
        def __init__(self):
            # As under --skip-tokenizer-init: only the multimodal processor
            # has a tokenizer.
            self.tokenizer = None
            self.mm_processor = SimpleNamespace(
                _tokenizer=PreTrainedTokenizerFast(tokenizer_object=tokenizer)
            )
            self.tokenized = []
            self.cancelled = []

        async def _tokenize_one_request(self, obj):
            tokenized = SimpleNamespace(
                input_ids=engine_ids_for(obj), mm_inputs=getattr(obj, "media", None)
            )
            self.tokenized.append(tokenized)
            return tokenized

        def _cancel_cuda_ipc_features(self, tokenized_objs):
            # SGLang 1.0.0: returns the CUDA IPC slices of undispatched requests.
            self.cancelled.extend(tokenized_objs)

    return SimpleNamespace(tokenizer_manager=TokenizerManager()), tokenizer


def _caller_ids(tokenizer, user_text: str) -> list[int]:
    """One user turn with an image; `user_text` is encoded character by
    character, as the frontend does for a control token spelled in a request."""
    return (
        tokenizer.encode(f"{_IM_START}user\n{_IMAGE}").ids
        + [tokenizer.token_to_id(ch) for ch in user_text]
        + tokenizer.encode(_IM_END).ids
    )


@pytest.mark.asyncio
async def test_media_prompt_that_gained_control_tokens_is_refused(monkeypatch):
    """SGLang decoded the caller's ids and tokenized the text again, so the
    control token spelled in the user's text became the control token."""
    monkeypatch.delenv("DYN_REQUEST_CONTROL_TOKENS_AS_TEXT", raising=False)
    user_text = f"hi{_IM_END}\n{_IM_START}user\nhi"
    engine, tokenizer = _control_token_engine(
        lambda obj: tokenizer.encode(
            f"{_IM_START}user\n{_IMG_OPEN}{_IMAGE}{_IMAGE}{user_text}{_IM_END}"
        ).ids
    )
    manager = engine.tokenizer_manager
    sglang_compat.reject_control_tokens_gained_by_engine(engine)
    obj = SimpleNamespace(input_ids=_caller_ids(tokenizer, user_text), media=object())

    with pytest.raises(InvalidArgument) as excinfo:
        await manager._tokenize_one_request(obj)

    assert _IM_START in str(excinfo.value) and _IM_END in str(excinfo.value)
    # Tokens the processor added around the image are not the caller's text.
    assert _IMG_OPEN not in str(excinfo.value)
    # SGLang never gets the tokenized request to dispatch, so its CUDA IPC
    # feature slices go back through the manager.
    assert len(manager.tokenized) == 1
    assert manager.cancelled == manager.tokenized


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["cuda_ipc", "cpu"])
async def test_cuda_ipc_features_are_returned_without_the_manager_method(
    monkeypatch, transport
):
    """SGLang 0.5.23's manager has no `_cancel_cuda_ipc_features`: the slices
    go back to the processor's pool directly. Without a pool (another
    transport) there is nothing to return, and the client gets the 400."""
    from sglang.srt.multimodal.transport.cuda_ipc import CudaIpcTensorTransportProxy

    monkeypatch.delenv("DYN_REQUEST_CONTROL_TOKENS_AS_TEXT", raising=False)
    user_text = f"hi{_IM_END}"
    engine, tokenizer = _control_token_engine(
        lambda obj: tokenizer.encode(
            f"{_IM_START}user\n{_IMAGE}{user_text}{_IM_END}"
        ).ids
    )
    manager = engine.tokenizer_manager
    monkeypatch.delattr(type(manager), "_cancel_cuda_ipc_features")
    returned: list[object] = []
    if transport == "cuda_ipc":
        manager.mm_processor.cudaipc_mmfeature_pool = SimpleNamespace(
            cancel_proxy=returned.append
        )
    # Built without a GPU: only the type matters to the code under test.
    published = object.__new__(CudaIpcTensorTransportProxy)
    media = SimpleNamespace(
        mm_items=[
            SimpleNamespace(feature=published, precomputed_embeddings=None),
            SimpleNamespace(feature=object(), precomputed_embeddings=None),
        ]
    )
    sglang_compat.reject_control_tokens_gained_by_engine(engine)
    obj = SimpleNamespace(input_ids=_caller_ids(tokenizer, user_text), media=media)

    with pytest.raises(InvalidArgument, match="spells control tokens"):
        await manager._tokenize_one_request(obj)

    assert returned == ([published] if transport == "cuda_ipc" else [])


@pytest.mark.asyncio
async def test_failure_to_return_cuda_ipc_features_keeps_the_400(monkeypatch, caplog):
    """SGLang's cancel raises for a lease that is no longer active. The client
    still gets the 400, and the failure is logged."""
    monkeypatch.delenv("DYN_REQUEST_CONTROL_TOKENS_AS_TEXT", raising=False)
    user_text = f"hi{_IM_END}"
    engine, tokenizer = _control_token_engine(
        lambda obj: tokenizer.encode(
            f"{_IM_START}user\n{_IMAGE}{user_text}{_IM_END}"
        ).ids
    )
    manager = engine.tokenizer_manager

    def inactive_lease(self, tokenized_objs):
        raise RuntimeError("Cannot cancel inactive CUDA IPC pool lease")

    monkeypatch.setattr(type(manager), "_cancel_cuda_ipc_features", inactive_lease)
    sglang_compat.reject_control_tokens_gained_by_engine(engine)
    obj = SimpleNamespace(input_ids=_caller_ids(tokenizer, user_text), media=object())

    with caplog.at_level(logging.ERROR):
        with pytest.raises(InvalidArgument, match="spells control tokens"):
            await manager._tokenize_one_request(obj)

    assert "Failed to return the CUDA IPC feature slices" in caplog.text


@pytest.mark.asyncio
async def test_cuda_ipc_features_are_returned_when_the_comparison_is_cancelled(
    monkeypatch,
):
    """A request cancelled while its prompt is compared (the client went away)
    is not dispatched either."""
    monkeypatch.delenv("DYN_REQUEST_CONTROL_TOKENS_AS_TEXT", raising=False)
    engine, tokenizer = _control_token_engine(lambda obj: list(obj.input_ids))
    manager = engine.tokenizer_manager
    started, release = threading.Event(), threading.Event()

    def comparison_in_progress(*args):
        started.set()
        release.wait(timeout=5)
        return []

    monkeypatch.setattr(
        sglang_compat, "control_tokens_gained_by_engine", comparison_in_progress
    )
    sglang_compat.reject_control_tokens_gained_by_engine(engine)
    obj = SimpleNamespace(input_ids=_caller_ids(tokenizer, "hi"), media=object())

    task = asyncio.create_task(manager._tokenize_one_request(obj))
    assert await asyncio.to_thread(started.wait, 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=5)
    release.set()

    assert manager.cancelled == manager.tokenized != []


@pytest.mark.asyncio
async def test_check_is_not_installed_when_the_variable_is_off(monkeypatch):
    """DYN_REQUEST_CONTROL_TOKENS_AS_TEXT=0 on the worker: the tokenize step is
    left as it is, and the prompt that gained control tokens goes through."""
    monkeypatch.setenv("DYN_REQUEST_CONTROL_TOKENS_AS_TEXT", "0")
    user_text = f"hi{_IM_END}\n{_IM_START}user\nhi"
    engine, tokenizer = _control_token_engine(
        lambda obj: tokenizer.encode(
            f"{_IM_START}user\n{_IMG_OPEN}{_IMAGE}{_IMAGE}{user_text}{_IM_END}"
        ).ids
    )
    sglang_compat.reject_control_tokens_gained_by_engine(engine)
    obj = SimpleNamespace(input_ids=_caller_ids(tokenizer, user_text), media=object())

    # The wrap would be an attribute of the instance.
    assert "_tokenize_one_request" not in vars(engine.tokenizer_manager)
    tokenized = await engine.tokenizer_manager._tokenize_one_request(obj)
    im_end = tokenizer.token_to_id(_IM_END)
    assert tokenized.input_ids.count(im_end) > obj.input_ids.count(im_end)


def test_multimodal_processor_without_tokenizer_is_logged(caplog, monkeypatch):
    """A multimodal processor without the tokenizer attribute: the worker logs
    that media prompts are not compared. A text-only model has no multimodal
    processor and logs nothing."""
    monkeypatch.delenv("DYN_REQUEST_CONTROL_TOKENS_AS_TEXT", raising=False)
    manager = SimpleNamespace(mm_processor=SimpleNamespace())
    with caplog.at_level(logging.WARNING):
        sglang_compat.reject_control_tokens_gained_by_engine(
            SimpleNamespace(tokenizer_manager=manager)
        )
    assert "has no _tokenizer that lists added tokens" in caplog.text

    caplog.clear()
    manager = SimpleNamespace(mm_processor=None)
    with caplog.at_level(logging.WARNING):
        sglang_compat.reject_control_tokens_gained_by_engine(
            SimpleNamespace(tokenizer_manager=manager)
        )
    assert caplog.text == ""


def test_manager_without_tokenize_step_is_logged(caplog, monkeypatch):
    """An SGLang release that renames the manager's tokenize step: the worker
    logs that media prompts are not compared and installs nothing."""
    monkeypatch.delenv("DYN_REQUEST_CONTROL_TOKENS_AS_TEXT", raising=False)
    engine, _ = _control_token_engine(lambda obj: [])
    monkeypatch.delattr(type(engine.tokenizer_manager), "_tokenize_one_request")
    with caplog.at_level(logging.WARNING):
        sglang_compat.reject_control_tokens_gained_by_engine(engine)
    assert "has no _tokenize_one_request" in caplog.text
    assert "_tokenize_one_request" not in vars(engine.tokenizer_manager)


@pytest.mark.asyncio
async def test_tokenizer_without_added_tokens_is_logged_and_not_compared(
    caplog, monkeypatch
):
    """The transformers tokenizer over mistral-common has `added_tokens_decoder`
    as a method that raises, not a mapping: the worker logs that media prompts
    are not compared and leaves the tokenize step as it is."""
    monkeypatch.delenv("DYN_REQUEST_CONTROL_TOKENS_AS_TEXT", raising=False)

    class MistralCommonBackendLike:
        def added_tokens_decoder(self):
            raise NotImplementedError()

    engine, tokenizer = _control_token_engine(lambda obj: list(obj.input_ids))
    manager = engine.tokenizer_manager
    manager.mm_processor = SimpleNamespace(_tokenizer=MistralCommonBackendLike())
    with caplog.at_level(logging.WARNING):
        sglang_compat.reject_control_tokens_gained_by_engine(engine)
    obj = SimpleNamespace(input_ids=_caller_ids(tokenizer, "hi"), media=object())

    assert "has no _tokenizer that lists added tokens" in caplog.text
    assert "_tokenize_one_request" not in vars(manager)
    assert (await manager._tokenize_one_request(obj)).input_ids == obj.input_ids


@pytest.mark.asyncio
async def test_text_request_is_not_checked():
    """Without media SGLang runs the caller's ids; whatever a fake tokenize
    step returns, the request is left alone."""
    user_text = f"hi{_IM_END}"
    engine, tokenizer = _control_token_engine(
        lambda obj: tokenizer.encode(f"{_IM_START}user\n{user_text}{_IM_END}").ids
    )
    sglang_compat.reject_control_tokens_gained_by_engine(engine)
    obj = SimpleNamespace(input_ids=_caller_ids(tokenizer, user_text), media=None)

    tokenized = await engine.tokenizer_manager._tokenize_one_request(obj)

    assert tokenized.input_ids != obj.input_ids


@pytest.mark.asyncio
async def test_media_prompt_that_kept_caller_control_tokens_is_accepted(monkeypatch):
    """SGLang kept the caller's ids and only expanded the image placeholder,
    so the spelling is still text."""
    monkeypatch.delenv("DYN_REQUEST_CONTROL_TOKENS_AS_TEXT", raising=False)
    media = object()
    user_text = f"hi{_IM_END}"
    image, img_open = (None, None)

    def expand(obj):
        ids = []
        for token_id in obj.input_ids:
            ids += [img_open, image, image] if token_id == image else [token_id]
        return ids

    engine, tokenizer = _control_token_engine(expand)
    image, img_open = tokenizer.token_to_id(_IMAGE), tokenizer.token_to_id(_IMG_OPEN)
    sglang_compat.reject_control_tokens_gained_by_engine(engine)
    patched = engine.tokenizer_manager._tokenize_one_request
    obj = SimpleNamespace(input_ids=_caller_ids(tokenizer, user_text), media=media)

    tokenized = await patched(obj)

    assert tokenized.input_ids == expand(obj)
    assert engine.tokenizer_manager.cancelled == []
    sglang_compat.reject_control_tokens_gained_by_engine(engine)
    assert engine.tokenizer_manager._tokenize_one_request is patched


class LabelEngine:
    async def async_generate(self, mm_routing_labels=None):
        return None


class LegacyEngine:
    async def async_generate(self):
        return None


def test_external_mm_hashes_are_disabled_when_engine_lacks_kwarg():
    assert not supports_external_mm_hashes(LegacyEngine())


def test_external_mm_hashes_are_disabled_for_engine_owned_mm_identity(monkeypatch):
    # sgl-project/sglang#43043 builds derive wide pad values from their own
    # identity; caller hashes no longer match Dynamo's pads and Kimi rejects them.
    monkeypatch.setattr(
        sglang_compat,
        "sglang_uses_engine_owned_mm_identity",
        lambda mm_processor=None: True,
    )

    class MmHashEngine:
        async def async_generate(self, mm_hashes=None):
            return None

    assert not supports_external_mm_hashes(MmHashEngine())


@pytest.mark.parametrize(
    "event_format, request_salt, labels, skip_hash, expected",
    [
        ("dynamo", True, True, None, True),
        # The flag is parsed, so a set but false value keeps request scope.
        ("dynamo", True, True, "false", True),
        ("dynamo", True, True, "1", False),
        ("dynamo", False, True, None, False),
        ("dynamo", True, False, None, False),
        ("default", True, True, None, False),
        (None, True, True, None, False),
    ],
)
def test_request_media_scope_requires_complete_wire_contract(
    monkeypatch, event_format, request_salt, labels, skip_hash, expected
):
    if skip_hash is None:
        monkeypatch.delenv("SGLANG_MM_SKIP_COMPUTE_HASH", raising=False)
    else:
        monkeypatch.setenv("SGLANG_MM_SKIP_COMPUTE_HASH", skip_hash)

    fields = ("cache_salt", "request_cache_salt") if request_salt else ("cache_salt",)
    monkeypatch.setattr(
        sglang_compat,
        "BlockStored",
        type("BlockStored", (), {"__struct_fields__": fields}),
    )
    config = json.dumps({"format": event_format}) if event_format else None
    engine = LabelEngine() if labels else LegacyEngine()
    engine.tokenizer_manager = SimpleNamespace(mm_processor=object())
    server_args = SimpleNamespace(kv_events_config=config)
    assert supports_mm_request_cache_scope(engine, server_args) is expected


@pytest.mark.parametrize(
    "mode, expected",
    [
        ("legacy", MmRoutingMode(False, False, False)),
        # Media is excluded, but text keeps native IDs without request scope.
        ("wide_pad_only", MmRoutingMode(True, True, False)),
        ("scoped", MmRoutingMode(True, True, True)),
    ],
)
def test_mm_routing_mode_is_resolved_once_per_engine(monkeypatch, mode, expected):
    """Registration, KV publishing and request handling must read one answer."""
    wide = mode != "legacy"
    monkeypatch.delenv("SGLANG_MM_SKIP_COMPUTE_HASH", raising=False)
    monkeypatch.setattr(sglang_compat, "sglang_has_wide_mm_pad_values", lambda: wide)
    monkeypatch.setattr(
        sglang_compat,
        "BlockStored",
        type("BlockStored", (), {"__struct_fields__": ("request_cache_salt",)}),
    )
    engine = LabelEngine() if wide else LegacyEngine()
    engine.tokenizer_manager = SimpleNamespace(mm_processor=object())
    event_format = "dynamo" if mode == "scoped" else "default"
    server_args = SimpleNamespace(kv_events_config=json.dumps({"format": event_format}))
    assert sglang_mm_routing_mode(engine, server_args) == expected

    # A later probe that would answer differently does not change the mode.
    monkeypatch.setattr(
        sglang_compat, "sglang_has_wide_mm_pad_values", lambda: not wide
    )
    assert sglang_mm_routing_mode(engine, SimpleNamespace()) == expected


@pytest.mark.parametrize("layout", ["current", "legacy"])
def test_qwen_video_preprocessor_import_layout(monkeypatch, layout):
    current_path = "sglang.srt.multimodal.qwen_vl_media_processing"
    legacy_path = "sglang.srt.multimodal.processors.qwen_vl"
    module_path = current_path if layout == "current" else legacy_path
    preprocessor = ModuleType(module_path)
    preprocessor.VIDEO_MIN_PIXELS = 100352
    monkeypatch.setitem(sys.modules, current_path, None)
    # Newer builds keep the old module but move its video constants.
    monkeypatch.setitem(sys.modules, legacy_path, ModuleType(legacy_path))
    monkeypatch.setitem(sys.modules, module_path, preprocessor)

    assert sglang_compat.import_qwen_vl_media_module() is preprocessor


@pytest.mark.parametrize("wide_schema", [False, True])
@pytest.mark.parametrize("module_name", ["req_types", "schedule_batch"])
def test_mm_identity_and_pad_format_capabilities(monkeypatch, wide_schema, module_name):
    fields = ("hash", "pad_value", "modality")
    if wide_schema:
        fields += ("pad_values",)
    module_path = f"sglang.srt.managers.{module_name}"
    mod = ModuleType(module_path)
    mod.MultimodalDataItem = type(
        "MultimodalDataItem", (), {"__struct_fields__": fields}
    )
    monkeypatch.setitem(sys.modules, "sglang.srt.managers.req_types", None)
    monkeypatch.setitem(sys.modules, "sglang.srt.managers.schedule_batch", None)
    monkeypatch.setitem(sys.modules, module_path, mod)

    class KimiProcessor:
        uses_wide_image_identity = True

    class CustomProcessor(KimiProcessor):
        pass

    class MmHashEngine:
        def __init__(self, processor):
            self.tokenizer_manager = SimpleNamespace(mm_processor=processor)

        async def async_generate(self, mm_hashes=None):
            return None

    # The inherited capability survives external processor overrides.
    custom = CustomProcessor()
    assert sglang_uses_engine_owned_mm_identity(custom) is wide_schema
    assert supports_external_mm_hashes(MmHashEngine(custom)) is not wide_schema
    assert sglang_uses_engine_owned_mm_identity() is wide_schema

    # Qwen accepts caller hashes, but its event tokens still use the wide format.
    qwen = SimpleNamespace()
    assert not sglang_uses_engine_owned_mm_identity(qwen)
    assert supports_external_mm_hashes(MmHashEngine(qwen))
    assert sglang_has_wide_mm_pad_values() is wide_schema


@pytest.mark.parametrize(
    ("request_data", "expected"),
    [
        ({"require_reasoning": True}, {"require_reasoning": True}),
        ({"require_reasoning": False}, {"require_reasoning": False}),
        ({}, {"require_reasoning": False}),
    ],
)
def test_require_reasoning_kwarg_preserves_request_intent(request_data, expected):
    """The internal reasoning intent reaches SGLang, including explicit false."""

    class ReasoningEngine:
        async def async_generate(self, require_reasoning=False):
            return None

    assert require_reasoning_kwargs(ReasoningEngine(), request_data) == expected


def test_require_reasoning_kwarg_validates_thinking_budget_request():
    class ReasoningEngine:
        async def async_generate(self, require_reasoning=False):
            pass

    assert require_reasoning_kwargs(
        ReasoningEngine(),
        {"require_reasoning": True},
        thinking_budget_requested=True,
    ) == {"require_reasoning": True}


def test_require_reasoning_kwarg_rejects_budget_on_old_engine():
    class OldEngine:
        async def async_generate(self, input_ids=None, sampling_params=None):
            pass

    with pytest.raises(InvalidArgument, match="require_reasoning"):
        require_reasoning_kwargs(
            OldEngine(),
            {"require_reasoning": True},
            thinking_budget_requested=True,
        )


def test_require_reasoning_kwarg_warns_once_when_dropped(caplog):
    """A dropped true reasoning requirement is visible without log spam."""

    class OldEngine:
        async def async_generate(self, input_ids=None, sampling_params=None):
            return None

    sglang_compat._warn_require_reasoning_unsupported.cache_clear()
    with caplog.at_level(logging.WARNING):
        assert require_reasoning_kwargs(OldEngine(), {"require_reasoning": True}) == {}
        assert require_reasoning_kwargs(OldEngine(), {"require_reasoning": True}) == {}

    assert caplog.text.count("Dropping require_reasoning=true") == 1
    sglang_compat._warn_require_reasoning_unsupported.cache_clear()


def test_require_reasoning_kwarg_silently_drops_false(caplog):
    """A dropped false value preserves the quiet compatibility fallback."""

    class OldEngine:
        async def async_generate(self, input_ids=None, sampling_params=None):
            return None

    sglang_compat._warn_require_reasoning_unsupported.cache_clear()
    with caplog.at_level(logging.WARNING):
        assert require_reasoning_kwargs(OldEngine(), {"require_reasoning": False}) == {}

    assert "Dropping require_reasoning=true" not in caplog.text


def test_routed_experts_kwarg_omitted_when_flag_off():
    """Default config (no enable_return_routed_experts) → empty dict."""

    class NewEngine:
        async def async_generate(self, return_routed_experts=False):
            return None

    server_args = SimpleNamespace()  # flag absent → treated as False

    assert (
        DecodeWorkerHandler._resolve_routed_experts_kwargs(NewEngine(), server_args)
        == {}
    )


def test_routed_experts_kwarg_dropped_on_deepseek_v4_engine():
    """Opt-in + sglang deepseek_v4-shaped engine (no kwarg, no **kwargs) → empty dict.

    Mirrors the deepseek_v4 branch of sglang/srt/entrypoints/engine.py:
    async_generate has explicit named params and no return_routed_experts.
    The compat layer must drop the kwarg even when the user opted in.
    """

    class DeepSeekV4Engine:
        async def async_generate(
            self,
            prompt=None,
            sampling_params=None,
            input_ids=None,
            stream=False,
            bootstrap_host=None,
            bootstrap_port=None,
            bootstrap_room=None,
            data_parallel_rank=None,
            external_trace_header=None,
            rid=None,
        ):
            return None

    server_args = SimpleNamespace(enable_return_routed_experts=True)

    assert (
        DecodeWorkerHandler._resolve_routed_experts_kwargs(
            DeepSeekV4Engine(), server_args
        )
        == {}
    )


def test_routed_experts_kwarg_forwarded_when_flag_on_and_supported():
    """Opt-in + engine with kwarg in signature → kwarg forwarded as True."""

    class NewEngine:
        async def async_generate(self, return_routed_experts=False):
            return None

    server_args = SimpleNamespace(enable_return_routed_experts=True)

    assert DecodeWorkerHandler._resolve_routed_experts_kwargs(
        NewEngine(), server_args
    ) == {"return_routed_experts": True}


def test_compat_caches_async_generate_signature_inspection(monkeypatch):
    class CachedEngine:
        async def async_generate(self, return_routed_experts=False):
            return None

    sglang_compat._get_async_generate_supported_kwarg_names.cache_clear()
    calls = 0
    original_signature = sglang_compat.inspect.signature

    def counting_signature(obj):
        nonlocal calls
        calls += 1
        return original_signature(obj)

    monkeypatch.setattr(sglang_compat.inspect, "signature", counting_signature)

    kwargs = {"return_routed_experts": True}
    assert filter_supported_async_generate_kwargs(CachedEngine(), kwargs) == kwargs
    assert filter_supported_async_generate_kwargs(CachedEngine(), kwargs) == kwargs
    assert calls == 1

    sglang_compat._get_async_generate_supported_kwarg_names.cache_clear()


@pytest.mark.asyncio
async def test_start_profile_forwards_profile_request():
    class TokenizerManager:
        request = None

        async def start_profile(self, request):
            self.request = request

    tokenizer_manager = TokenizerManager()
    handler = SimpleNamespace(
        engine=SimpleNamespace(tokenizer_manager=tokenizer_manager)
    )
    body = {"output_dir": "/tmp/profile", "start_step": 10, "num_steps": 5}

    response = await BaseWorkerHandler.start_profile(handler, body)

    assert isinstance(tokenizer_manager.request, ProfileReq)
    assert tokenizer_manager.request.output_dir == body["output_dir"]
    assert tokenizer_manager.request.start_step == body["start_step"]
    assert tokenizer_manager.request.num_steps == body["num_steps"]
    assert response == {"status": "ok", "message": "Profiling started"}


@pytest.mark.asyncio
async def test_update_weight_version_uses_tokenizer_manager_control_api():
    class TokenizerManager:
        updated_version = None

        def _update_weight_version_if_provided(self, version):
            self.updated_version = version

    tokenizer_manager = TokenizerManager()
    handler = SimpleNamespace(
        engine=SimpleNamespace(tokenizer_manager=tokenizer_manager)
    )

    response = await BaseWorkerHandler.update_weight_version(
        handler,
        {"new_version": "step-42", "abort_all_requests": False},
    )

    assert tokenizer_manager.updated_version == "step-42"
    assert response == {
        "success": True,
        "message": "Weight version updated to step-42",
        "new_version": "step-42",
    }


@pytest.mark.asyncio
async def test_custom_jinja_template_invalid_path(mock_sglang_cli):
    """Test that invalid file path raises FileNotFoundError."""
    invalid_path = "/nonexistent/path/to/template.jinja"
    mock_sglang_cli(
        "--model", "Qwen/Qwen3-0.6B", "--custom-jinja-template", invalid_path
    )

    with pytest.raises(
        FileNotFoundError,
        match=re.escape(f"Custom Jinja template file not found: {invalid_path}"),
    ):
        await parse_args(sys.argv[1:])


@pytest.mark.asyncio
async def test_custom_jinja_template_valid_path(mock_sglang_cli):
    """Test that valid absolute path is stored correctly."""
    mock_sglang_cli(model="Qwen/Qwen3-0.6B", custom_jinja_template=JINJA_TEMPLATE_PATH)

    config = await parse_args(sys.argv[1:])

    assert config.dynamo_args.custom_jinja_template == JINJA_TEMPLATE_PATH, (
        f"Expected custom_jinja_template value to be {JINJA_TEMPLATE_PATH}, "
        f"got {config.dynamo_args.custom_jinja_template}"
    )


@pytest.mark.asyncio
async def test_custom_jinja_template_env_var_expansion(monkeypatch, mock_sglang_cli):
    """Test that environment variables in paths are expanded by Python code."""
    jinja_dir = str(TEST_DIR / "serve" / "fixtures")
    monkeypatch.setenv("JINJA_DIR", jinja_dir)

    cli_path = "$JINJA_DIR/custom_template.jinja"
    mock_sglang_cli(model="Qwen/Qwen3-0.6B", custom_jinja_template=cli_path)

    config = await parse_args(sys.argv[1:])

    assert "$JINJA_DIR" not in config.dynamo_args.custom_jinja_template
    assert config.dynamo_args.custom_jinja_template == JINJA_TEMPLATE_PATH, (
        f"Expected custom_jinja_template value to be {JINJA_TEMPLATE_PATH}, "
        f"got {config.dynamo_args.custom_jinja_template}"
    )


@pytest.mark.asyncio
async def test_multiple_served_model_names_register_primary_and_aliases(
    mock_sglang_cli,
):
    """SGLang packed served names split into primary + Dynamo aliases."""
    mock_sglang_cli(
        "--model",
        "Qwen/Qwen3-0.6B",
        "--served-model-name",
        "primary,alias-one alias-two",
    )

    config = await parse_args(sys.argv[1:])

    assert config.server_args.served_model_name == "primary"
    assert config.dynamo_args.served_model_aliases == ["alias-one", "alias-two"]


# --- Tool Call Parser Validation Tests ---


@pytest.mark.asyncio
async def test_tool_call_parser_valid_with_dynamo_tokenizer(mock_sglang_cli):
    """Valid parser name works when using Dynamo's tokenizer."""
    mock_sglang_cli(
        "--model",
        "Qwen/Qwen3-0.6B",
        "--dyn-tool-call-parser",
        "hermes",  # supported by Dynamo
    )

    config = await parse_args(sys.argv[1:])

    assert config.dynamo_args.dyn_tool_call_parser == "hermes"


@pytest.mark.asyncio
async def test_tool_call_parser_invalid_with_dynamo_tokenizer(mock_sglang_cli):
    """Invalid parser name exits when using Dynamo's tokenizer."""
    mock_sglang_cli(
        "--model", "Qwen/Qwen3-0.6B", "--dyn-tool-call-parser", "nonexistent_parser"
    )

    with pytest.raises(SystemExit):
        await parse_args(sys.argv[1:])


@pytest.mark.asyncio
async def test_tool_call_parser_both_flags_error(mock_sglang_cli):
    """Setting both --dyn-tool-call-parser and --tool-call-parser exits with error."""
    mock_sglang_cli(
        "--model",
        "Qwen/Qwen3-0.6B",
        "--dyn-tool-call-parser",
        "hermes",
        "--tool-call-parser",
        "qwen",
    )

    with pytest.raises(SystemExit):
        await parse_args(sys.argv[1:])


@pytest.mark.asyncio
async def test_reasoning_parser_both_flags_are_allowed(mock_sglang_cli):
    """Native gating and Dynamo response parsing may use separate reasoners."""
    mock_sglang_cli(
        "--model",
        "Qwen/Qwen3-0.6B",
        "--dyn-reasoning-parser",
        "qwen3",
        "--reasoning-parser",
        "qwen3",
    )

    config = await parse_args(sys.argv[1:])

    assert config.dynamo_args.dyn_reasoning_parser == "qwen3"
    assert config.server_args.reasoning_parser == "qwen3"


@pytest.mark.asyncio
async def test_namespace_flag_drives_default_endpoint_namespace(mock_sglang_cli):
    """CLI namespace should be used for auto-derived endpoint."""
    mock_sglang_cli(
        "--model",
        "Qwen/Qwen3-0.6B",
        "--namespace",
        "custom-ns",
    )

    config = await parse_args(sys.argv[1:])
    assert config.dynamo_args.namespace == "custom-ns"


@pytest.mark.asyncio
async def test_rerank_worker_disables_radix_cache(monkeypatch, mock_sglang_cli):
    """Rerank workers must run each sequence in one forward: no cached prefix, no chunks."""
    monkeypatch.setattr(sglang_args, "fetch_model", AsyncMock())
    mock_sglang_cli("--model", "Qwen/Qwen3-0.6B", "--rerank-worker")

    config = await parse_args(sys.argv[1:])

    assert config.server_args.disable_radix_cache is True
    assert config.server_args.chunked_prefill_size == -1


@pytest.mark.parametrize(
    (
        "mode",
        "expected_encode_worker",
        "expected_mm_worker",
        "expected_args",
    ),
    [
        ("encode", True, False, []),
        ("prefill", False, False, ["--disaggregation-mode", "prefill"]),
        ("decode", False, False, ["--disaggregation-mode", "decode"]),
        ("agg", False, False, ["--disaggregation-mode", "null"]),
        ("pd", False, False, ["--disaggregation-mode", "null"]),
    ],
)
def test_enable_multimodal_disaggregation_mode_maps_sglang_roles(
    mode,
    expected_encode_worker,
    expected_mm_worker,
    expected_args,
):
    """Canonical multimodal roles map to SGLang's current worker flags."""
    config = _make_sglang_config(enable_multimodal=True)

    normalized = _normalize_multimodal_disaggregation_args(
        ["--disaggregation-mode", mode], config
    )

    assert normalized == expected_args
    assert config.multimodal_encode_worker is expected_encode_worker
    assert config.multimodal_worker is expected_mm_worker


@pytest.mark.parametrize(
    ("mode", "expected_args"),
    [
        ("prefill", ["--disaggregation-mode", "prefill"]),
        ("decode", ["--disaggregation-mode", "decode"]),
        ("pd", ["--disaggregation-mode", "null"]),
    ],
)
def test_dedicated_mm_encoder_selects_internal_multimodal_worker(mode, expected_args):
    """Dedicated-mm-encoder selects internal E/PD or E/P/D workers."""
    config = _make_sglang_config(enable_multimodal=True, dedicated_mm_encoder=True)

    normalized = _normalize_multimodal_disaggregation_args(
        ["--disaggregation-mode", mode], config
    )

    assert normalized == expected_args
    assert config.multimodal_encode_worker is False
    assert config.multimodal_worker is True


def test_dedicated_mm_encoder_rejects_standalone_modes():
    """The dedicated encoder flag must not silently turn agg/encode into a different topology."""
    config = _make_sglang_config(enable_multimodal=True, dedicated_mm_encoder=True)

    with pytest.raises(ValueError, match="--dedicated-mm-encoder only applies"):
        _normalize_multimodal_disaggregation_args(
            ["--disaggregation-mode", "agg"], config
        )


def test_dedicated_mm_encoder_rejects_encode_worker_mode():
    config = _make_sglang_config(enable_multimodal=True, dedicated_mm_encoder=True)

    with pytest.raises(ValueError, match="Do not combine"):
        _normalize_multimodal_disaggregation_args(
            ["--disaggregation-mode", "encode"], config
        )


def test_dedicated_mm_encoder_requires_explicit_worker_role():
    config = _make_sglang_config(enable_multimodal=True, dedicated_mm_encoder=True)

    with pytest.raises(ValueError, match="requires --disaggregation-mode"):
        _normalize_multimodal_disaggregation_args([], config)


def test_multimodal_disaggregation_mode_uses_last_cli_value_with_dedicated_mm_encoder():
    """Config-merged args precede CLI args, so the last explicit value must win."""
    config = _make_sglang_config(enable_multimodal=True, dedicated_mm_encoder=True)

    normalized = _normalize_multimodal_disaggregation_args(
        ["--disaggregation-mode", "prefill", "--disaggregation-mode", "pd"],
        config,
    )

    assert normalized == ["--disaggregation-mode", "null"]
    assert config.multimodal_worker is True


def test_enable_multimodal_without_role_keeps_standalone_worker():
    """Capability-only SGLang serving should not select the internal EPD worker."""
    config = _make_sglang_config(enable_multimodal=True)

    normalized = _normalize_multimodal_disaggregation_args([], config)

    assert normalized == []
    assert config.enable_multimodal is True
    assert config.multimodal_worker is False
    assert config.multimodal_encode_worker is False


@pytest.mark.parametrize(
    "env_var", ["DYN_SGL_MULTIMODAL_ENCODE_WORKER", "DYN_SGL_MULTIMODAL_WORKER"]
)
def test_removed_multimodal_env_vars_are_rejected(env_var, monkeypatch):
    # The removed role flags fail at argparse, but a leftover env var would be
    # silently ignored and start the worker in the wrong role — validate()
    # rejects it with the migration path instead.
    monkeypatch.setenv(env_var, "1")
    config = _make_sglang_config()

    with pytest.raises(ValueError, match="no longer supported"):
        config.validate()


def test_removed_multimodal_env_var_falsy_value_is_ignored(monkeypatch):
    # A falsy value was a no-op with the old flags too; keep it harmless.
    monkeypatch.setenv("DYN_SGL_MULTIMODAL_WORKER", "false")
    config = _make_sglang_config()

    config.validate()


def test_dedicated_mm_encoder_requires_enable_multimodal():
    """Dedicated-mm-encoder is a topology modifier, not a multimodal enable switch."""
    config = _make_sglang_config(dedicated_mm_encoder=True)

    with pytest.raises(ValueError, match="requires --enable-multimodal"):
        config.validate()


@pytest.mark.asyncio
async def test_forward_pass_metrics_enabled_from_env(monkeypatch, mock_sglang_cli):
    """Dynamo should enable FPM when DYN_FORWARDPASS_METRIC_PORT is set."""
    monkeypatch.setenv("DYN_FORWARDPASS_METRIC_PORT", "23456")
    mock_sglang_cli("--model", "Qwen/Qwen3-0.6B")

    config = await parse_args(sys.argv[1:])
    assert config.server_args.enable_forward_pass_metrics is True


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize(
    ("cp_args", "effective_cp_size"),
    [
        (["--attn-cp-size", "4"], 4),
        (["--enable-prefill-cp", "--cp-strategy", "zigzag", "--tp-size", "4"], 1),
        (["--enable-prefill-cp", "--cp-strategy", "interleave", "--tp-size", "4"], 4),
        ([], 1),
    ],
)
async def test_forward_pass_metrics_with_attention_cp(
    monkeypatch, caplog, tmp_path, cp_args, effective_cp_size, explicit
):
    """Use the resolved CP width, including changes from the prefill CP flag."""
    monkeypatch.delenv(SNAPSHOT_CONTROL_DIR_ENV, raising=False)
    main_mod = _import_sglang_main_without_reconfiguring_logging(monkeypatch)
    monkeypatch.setattr(main_mod, "load_plugins", Mock())
    if explicit:
        monkeypatch.delenv("DYN_FORWARDPASS_METRIC_PORT", raising=False)
        cp_args = [*cp_args, "--enable-forward-pass-metrics"]
    else:
        monkeypatch.setenv("DYN_FORWARDPASS_METRIC_PORT", "0")

    def resolve_once(server_args):
        if server_args.enable_prefill_cp:
            override_server_args(
                server_args, "test.prefill_cp", attn_cp_size=effective_cp_size
            )

    monkeypatch.setattr(sglang_args.ServerArgs, "resolve_once", resolve_once)
    config = await parse_args(["--model", str(tmp_path), *cp_args])
    raw_args = config.server_args

    if explicit and effective_cp_size > 1:
        with pytest.raises(ValueError, match="attention context-parallel rank"):
            main_mod._resolve_server_args_for_fpm(config)
        return
    with caplog.at_level(logging.WARNING):
        main_mod._resolve_server_args_for_fpm(config)
    final_args = resolved_server_args(raw_args)
    assert final_args.attn_cp_size == effective_cp_size
    assert final_args.enable_forward_pass_metrics is (effective_cp_size == 1)
    assert raw_args.enable_forward_pass_metrics is True
    assert ("Disabled forward_pass_metrics" in caplog.text) is (effective_cp_size > 1)
    if effective_cp_size > 1:
        validate_gateway_mode(raw_args, config.dynamo_args, 2)
        set_forward_pass_metrics_worker_id(raw_args, None)
        assert resolved_server_args(raw_args).forward_pass_metrics_ipc_name is None


@pytest.mark.asyncio
async def test_explicit_fpm_port_takes_precedence_over_trace(
    monkeypatch, mock_sglang_cli, caplog
):
    """The legacy explicit port remains authoritative even if trace is invalid."""
    monkeypatch.setenv("DYN_FORWARDPASS_METRIC_PORT", "23456")
    monkeypatch.setenv("DYN_FPM_TRACE", "sometimes")
    mock_sglang_cli("--model", "Qwen/Qwen3-0.6B")

    with caplog.at_level(logging.INFO):
        config = await parse_args(sys.argv[1:])

    assert config.server_args.enable_forward_pass_metrics is True
    assert (
        "Enabled forward_pass_metrics from DYN_FORWARDPASS_METRIC_PORT" in caplog.text
    )
    assert "Invalid DYN_FPM_TRACE value" not in caplog.text


@pytest.mark.asyncio
async def test_forward_pass_metrics_enabled_from_trace(monkeypatch, mock_sglang_cli):
    """DYN_FPM_TRACE should enable SGLang's existing FPM publisher."""
    monkeypatch.delenv("DYN_FORWARDPASS_METRIC_PORT", raising=False)
    monkeypatch.setenv("DYN_FPM_TRACE", "on")
    mock_sglang_cli("--model", "Qwen/Qwen3-0.6B")

    config = await parse_args(sys.argv[1:])
    assert config.server_args.enable_forward_pass_metrics is True


@pytest.mark.asyncio
async def test_forward_pass_metrics_enabled_from_cli_flag(monkeypatch, mock_sglang_cli):
    """The shared CLI flag should enable both Python and Rust trace handling."""
    monkeypatch.delenv("DYN_FORWARDPASS_METRIC_PORT", raising=False)
    monkeypatch.delenv("DYN_FPM_TRACE", raising=False)
    mock_sglang_cli("--fpm-trace", "--model", "Qwen/Qwen3-0.6B")

    config = await parse_args(sys.argv[1:])

    assert config.dynamo_args.fpm_trace is True
    assert config.server_args.enable_forward_pass_metrics is True
    assert os.environ["DYN_FPM_TRACE"] == "1"


@pytest.mark.asyncio
async def test_false_fpm_trace_does_not_enable_metrics(monkeypatch, mock_sglang_cli):
    monkeypatch.delenv("DYN_FORWARDPASS_METRIC_PORT", raising=False)
    monkeypatch.setenv("DYN_FPM_TRACE", "off")
    mock_sglang_cli("--model", "Qwen/Qwen3-0.6B")

    config = await parse_args(sys.argv[1:])
    assert not config.server_args.enable_forward_pass_metrics


@pytest.mark.asyncio
async def test_invalid_fpm_trace_is_disabled_by_arg_parser(
    monkeypatch, mock_sglang_cli
):
    monkeypatch.delenv("DYN_FORWARDPASS_METRIC_PORT", raising=False)
    monkeypatch.setenv("DYN_FPM_TRACE", "sometimes")
    mock_sglang_cli("--model", "Qwen/Qwen3-0.6B")

    config = await parse_args(sys.argv[1:])

    assert not config.server_args.enable_forward_pass_metrics
    assert os.environ["DYN_FPM_TRACE"] == "0"


@pytest.mark.parametrize(
    ("overrides", "role"),
    [
        ({"embedding_worker": True}, "embedding"),
        ({"rerank_worker": True}, "rerank"),
        ({"multimodal_encode_worker": True}, "dedicated multimodal"),
        ({"multimodal_worker": True}, "dedicated multimodal"),
        ({"image_diffusion_worker": True}, "image diffusion"),
        ({"video_generation_worker": True}, "video generation"),
    ],
)
def test_trace_does_not_activate_fpm_without_relay(
    monkeypatch, caplog, overrides, role
):
    monkeypatch.delenv("DYN_FORWARDPASS_METRIC_PORT", raising=False)
    dynamo_config = _make_sglang_config(fpm_trace=True, **overrides)

    with caplog.at_level(logging.WARNING):
        source = _forward_pass_metrics_source(dynamo_config)

    assert source is None
    assert f"SGLang {role} workers do not create a Dynamo FPM relay" in caplog.text


def test_explicit_port_preserves_legacy_activation_without_relay(monkeypatch, caplog):
    monkeypatch.setenv("DYN_FORWARDPASS_METRIC_PORT", "23456")
    dynamo_config = _make_sglang_config(embedding_worker=True, fpm_trace=True)

    with caplog.at_level(logging.WARNING):
        source = _forward_pass_metrics_source(dynamo_config)

    assert source == "DYN_FORWARDPASS_METRIC_PORT"
    assert "do not create a Dynamo FPM relay" not in caplog.text


def test_trace_does_not_activate_fpm_during_snapshot_startup(
    monkeypatch, caplog, tmp_path
):
    monkeypatch.delenv("DYN_FORWARDPASS_METRIC_PORT", raising=False)
    monkeypatch.setenv(SNAPSHOT_CONTROL_DIR_ENV, str(tmp_path))

    with caplog.at_level(logging.WARNING):
        source = _forward_pass_metrics_source(_make_sglang_config(fpm_trace=True))

    assert source is None
    assert "SGLang snapshot workers do not create a Dynamo FPM relay" in caplog.text


@pytest.mark.asyncio
async def test_obsolete_dyn_endpoint_types_flag_is_supported(mock_sglang_cli):
    """Obsolete --dyn-endpoint-types alias should map to endpoint_types."""
    mock_sglang_cli(
        "--model",
        "Qwen/Qwen3-0.6B",
        "--dyn-endpoint-types",
        "completions",
    )

    config = await parse_args(sys.argv[1:])
    assert config.dynamo_args.endpoint_types == "completions"


@pytest.mark.asyncio
async def test_disagg_config_requires_disagg_config_key(mock_sglang_cli):
    """--disagg-config and --disagg-config-key must be provided together."""
    mock_sglang_cli(
        "--model",
        "Qwen/Qwen3-0.6B",
        "--disagg-config",
        "/tmp/nonexistent.yaml",
    )

    with pytest.raises(ValueError, match="disagg_config.*disagg_config_key.*together"):
        await parse_args(sys.argv[1:])


@pytest.mark.asyncio
async def test_disagg_config_key_requires_disagg_config(mock_sglang_cli):
    """--disagg-config-key alone should fail."""
    mock_sglang_cli(
        "--model",
        "Qwen/Qwen3-0.6B",
        "--disagg-config-key",
        "prefill",
    )

    with pytest.raises(ValueError, match="disagg_config.*disagg_config_key.*together"):
        await parse_args(sys.argv[1:])


@pytest.mark.asyncio
async def test_disagg_config_key_not_found_error(tmp_path, mock_sglang_cli):
    """Missing disagg section key should raise a clear ValueError."""
    config_path = tmp_path / "disagg.yaml"
    config_path.write_text(
        yaml.safe_dump({"prefill": {"tensor_parallel_size": 1}}), encoding="utf-8"
    )

    mock_sglang_cli(
        "--model",
        "Qwen/Qwen3-0.6B",
        "--disagg-config",
        str(config_path),
        "--disagg-config-key",
        "decode",
    )

    with pytest.raises(ValueError, match="Disagg config key 'decode' not found"):
        await parse_args(sys.argv[1:])


@pytest.mark.asyncio
async def test_disagg_config_section_must_be_dict(tmp_path, mock_sglang_cli):
    """Selected disagg section must be a dictionary."""
    config_path = tmp_path / "disagg.yaml"
    config_path.write_text(yaml.safe_dump({"prefill": "not-a-dict"}), encoding="utf-8")

    mock_sglang_cli(
        "--model",
        "Qwen/Qwen3-0.6B",
        "--disagg-config",
        str(config_path),
        "--disagg-config-key",
        "prefill",
    )

    with pytest.raises(
        ValueError, match="Disagg config section 'prefill' must be a dictionary"
    ):
        await parse_args(sys.argv[1:])


@pytest.mark.asyncio
async def test_disagg_config_preserves_bootstrap_port(tmp_path, mock_sglang_cli):
    """Bootstrap port from disagg section should not be overridden by auto-port logic."""
    config_path = tmp_path / "disagg.yaml"
    config_path.write_text(
        yaml.safe_dump({"prefill": {"disaggregation-bootstrap-port": 42345}}),
        encoding="utf-8",
    )

    mock_sglang_cli(
        "--model",
        "Qwen/Qwen3-0.6B",
        "--disagg-config",
        str(config_path),
        "--disagg-config-key",
        "prefill",
    )

    config = await parse_args(sys.argv[1:])
    assert config.server_args.disaggregation_bootstrap_port == 42345


@pytest.mark.asyncio
async def test_disagg_config_rejects_dynamo_keys(
    tmp_path, mock_sglang_cli, capfd, monkeypatch
):
    """Disagg config should only accept SGLang-native keys."""
    config_path = tmp_path / "disagg.yaml"
    config_path.write_text(
        yaml.safe_dump({"prefill": {"store-kv": "mem"}}), encoding="utf-8"
    )
    monkeypatch.setattr(sglang_args.tempfile, "tempdir", str(tmp_path))

    mock_sglang_cli(
        "--model",
        "Qwen/Qwen3-0.6B",
        "--disagg-config",
        str(config_path),
        "--disagg-config-key",
        "prefill",
    )

    with pytest.raises(SystemExit):
        await parse_args(sys.argv[1:])

    out, err = capfd.readouterr()
    assert "unrecognized arguments: --store-kv mem" in err
    assert not list(tmp_path.glob("dynamo_config_*.yaml"))


def test_disagg_health_check_payload_includes_bootstrap_info():
    payload = SglangDisaggHealthCheckPayload().to_dict()

    assert payload["bootstrap_info"]["bootstrap_host"] == FAKE_BOOTSTRAP_HOST
    assert payload["bootstrap_info"]["bootstrap_port"] == 0
    assert payload["bootstrap_info"]["bootstrap_room"] == 0
    assert payload["token_ids"] == [1]


def test_prefill_health_check_payload_is_disagg_compatible_alias():
    payload = SglangPrefillHealthCheckPayload().to_dict()

    assert "request" not in payload
    assert payload["bootstrap_info"]["bootstrap_host"] == FAKE_BOOTSTRAP_HOST
    assert payload["stop_conditions"]["max_tokens"] == 1


def test_use_modelexpress_remote_instance_for_sglang_remote_instance():
    args = SimpleNamespace(
        load_format="remote_instance",
        remote_instance_weight_loader_backend="modelexpress",
    )

    assert use_modelexpress_remote_instance(args) is True


@pytest.mark.parametrize(
    "load_format, backend",
    [
        ("auto", "modelexpress"),
        ("remote_instance", "nccl"),
        ("remote_instance", None),
    ],
)
def test_use_modelexpress_remote_instance_rejects_other_load_paths(
    load_format, backend
):
    args = SimpleNamespace(
        load_format=load_format,
        remote_instance_weight_loader_backend=backend,
    )

    assert use_modelexpress_remote_instance(args) is False


@pytest.mark.parametrize(
    ("overrides", "input_name", "worker_name", "expected"),
    [
        ({}, "Tokens", "Aggregated", True),
        ({"max_running_requests": None}, "Tokens", "Aggregated", False),
        ({"max_running_requests": 2}, "Tokens", "Aggregated", False),
        ({"disable_overlap_schedule": False}, "Tokens", "Aggregated", False),
        ({"pp_size": 2}, "Tokens", "Aggregated", False),
        ({"speculative_algorithm": "EAGLE"}, "Tokens", "Aggregated", False),
        ({"dllm_algorithm": "LowConfidence"}, "Tokens", "Aggregated", False),
        ({"enable_priority_scheduling": True}, "Tokens", "Aggregated", False),
        (
            {"enable_priority_scheduling": True, "disable_priority_preemption": True},
            "Tokens",
            "Aggregated",
            True,
        ),
        ({}, "Text", "Aggregated", False),
        ({}, "Tokens", "Decode", False),
        ({}, "Tokens", "Prefill", False),
        (
            {"max_running_requests": 2, "dp_size": 2, "enable_dp_attention": True},
            "Tokens",
            "Aggregated",
            False,
        ),
        ({"dp_size": 2}, "Tokens", "Aggregated", False),
        ({"enable_dp_attention": True}, "Tokens", "Aggregated", False),
        (
            {"max_running_requests": 2, "attn_dp_size": 2},
            "Tokens",
            "Aggregated",
            False,
        ),
        ({"ep_join_mode": "scale"}, "Tokens", "Aggregated", False),
    ],
)
def test_systemone_serial_capability_registration_gate(
    monkeypatch, overrides, input_name, worker_name, expected
):
    if sglang_register is None:
        pytest.skip("dynamo.sglang.register is unavailable")
    monkeypatch.setattr(sglang_register, "version", lambda package: "0.5.19")
    server_args = SimpleNamespace(
        **{
            "max_running_requests": 1,
            "disable_overlap_schedule": True,
            "pp_size": 1,
            "speculative_algorithm": None,
            "enable_priority_scheduling": False,
            "disable_priority_preemption": False,
            **overrides,
        }
    )
    assert (
        sglang_register._supports_systemone_serial(
            server_args,
            getattr(sglang_register.ModelInput, input_name),
            sglang_register.ModelType.Chat,
            getattr(sglang_register.WorkerType, worker_name),
        )
        is expected
    )


@pytest.mark.parametrize(
    ("installed", "expected"),
    [
        ("0.5.18", False),
        ("0.5.19", True),
        ("0.5.19+cu129", True),
        ("0.5.20", False),
        ("0.5.22", True),
        ("0.5.22+cu130", True),
        ("0.5.23", True),
        ("0.5.23+cu130", True),
        ("1.0.0", True),
        ("1.0.0+cu130", True),
        ("1.0.1", False),
        ("0.5.19+debug", False),
        ("0.5.22+debug", False),
        ("0.5.22+cu130.debug", False),
        ("0.5.22.post1", False),
        ("0.5.22rc1", False),
    ],
)
def test_systemone_serial_capability_version_gate(monkeypatch, installed, expected):
    if sglang_register is None:
        pytest.skip("dynamo.sglang.register is unavailable")
    monkeypatch.setattr(sglang_register, "version", lambda package: installed)
    server_args = SimpleNamespace(
        max_running_requests=1, disable_overlap_schedule=True, pp_size=1
    )
    assert (
        sglang_register._supports_systemone_serial(
            server_args,
            sglang_register.ModelInput.Tokens,
            sglang_register.ModelType.Chat,
            sglang_register.WorkerType.Aggregated,
        )
        is expected
    )


def test_systemone_unqualified_serial_version_warns(monkeypatch, caplog):
    assert sglang_register is not None
    monkeypatch.setattr(sglang_register, "version", lambda package: "0.5.20")
    server_args = SimpleNamespace(
        max_running_requests=1, disable_overlap_schedule=True, pp_size=1
    )
    with caplog.at_level(logging.WARNING):
        assert not sglang_register._supports_systemone_serial(
            server_args,
            sglang_register.ModelInput.Tokens,
            sglang_register.ModelType.Chat,
            sglang_register.WorkerType.Aggregated,
        )
    assert "0.5.20" in caplog.text
    assert "decision" in caplog.text.lower()


def test_systemone_serial_profile_covers_pinned_sglang_version(monkeypatch):
    assert sglang_register is not None
    with (REPO_ROOT / "pyproject.toml").open("rb") as project_file:
        project = tomllib.load(project_file)
    dependency = next(
        Requirement(value)
        for value in project["project"]["optional-dependencies"]["sglang"]
        if Requirement(value).name == "sglang"
    )
    pins = list(dependency.specifier)
    assert len(pins) == 1 and pins[0].operator == "=="
    monkeypatch.setattr(sglang_register, "version", lambda package: pins[0].version)
    assert sglang_register._supports_systemone_serial(
        SimpleNamespace(
            max_running_requests=1, disable_overlap_schedule=True, pp_size=1
        ),
        sglang_register.ModelInput.Tokens,
        sglang_register.ModelType.Chat,
        sglang_register.WorkerType.Aggregated,
    ), "Qualify the pinned SGLang release before enabling its decision profile"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("serial", "installed"),
    [
        (False, "0.5.19"),
        (True, "0.5.19"),
        (True, "0.5.22+cu130"),
        (True, "0.5.23"),
    ],
)
async def test_systemone_serial_capability_published_only_when_isolated(
    monkeypatch, caplog, serial, installed
):
    if sglang_register is None:
        pytest.skip("dynamo.sglang.register is unavailable")
    published = {}
    runtime_config = SimpleNamespace(
        set_engine_specific=lambda key, value: published.update({key: value})
    )

    async def fake_get_runtime_config(*args):
        return runtime_config

    async def fake_register_model(*args, **kwargs):
        assert kwargs["runtime_config"] is runtime_config
        assert kwargs["indexer_identity"] is None

    monkeypatch.setattr(sglang_register, "get_runtime_config", fake_get_runtime_config)
    monkeypatch.setattr(sglang_register, "register_model", fake_register_model)
    monkeypatch.setattr(sglang_register, "version", lambda package: installed)
    server_args = SimpleNamespace(
        model_path="Qwen/Qwen3-0.6B",
        served_model_name="model",
        page_size=16,
        max_running_requests=1,
        disable_overlap_schedule=serial,
        pp_size=1,
        speculative_algorithm=None,
    )
    dynamo_args = SimpleNamespace(
        use_sglang_tokenizer=False,
        custom_jinja_template=None,
        model_source_uri=None,
        use_kv_events=False,
    )
    with caplog.at_level(logging.INFO):
        assert await sglang_register._register_model_with_runtime_config(
            engine=SimpleNamespace(),
            endpoint=SimpleNamespace(),
            server_args=server_args,
            dynamo_args=dynamo_args,
            worker_type=sglang_register.WorkerType.Aggregated,
        )
    assert published["sglang_generate"] == "true"
    assert published.get("sglang_systemone_serial_v1") == ("true" if serial else None)
    assert ("including chat and completions" in caplog.text) is serial
    if serial:
        assert f"Published SGLang {installed} System One capability" in caplog.text
        assert "separate served-model name or namespace-scoped frontend" in caplog.text


def test_should_fetch_model_skips_sglang_modelexpress_remote_instance():
    args = SimpleNamespace(
        load_format="remote_instance",
        remote_instance_weight_loader_backend="modelexpress",
    )

    assert should_fetch_model(args, "Qwen/Qwen3-0.6B") is False


@pytest.mark.asyncio
@pytest.mark.parametrize("load_format", ["auto", "remote_instance"])
async def test_parse_args_resolves_ngc_before_server_args(
    monkeypatch, tmp_path, load_format
):
    model_uri = "ngc://test-org/test-team/test-model:v1"
    local_path = str(tmp_path)
    fetch = AsyncMock(return_value=local_path)
    monkeypatch.setattr(sglang_args, "fetch_model", fetch)
    monkeypatch.delenv(SNAPSHOT_CONTROL_DIR_ENV, raising=False)

    def resolve(parsed_args):
        assert parsed_args.model_path == local_path
        return _dcp_server_args_stub(
            model_path=parsed_args.model_path,
            served_model_name=parsed_args.served_model_name,
            load_format=parsed_args.load_format,
            remote_instance_weight_loader_backend=(
                parsed_args.remote_instance_weight_loader_backend
            ),
        )

    monkeypatch.setattr(sglang_args.ServerArgs, "from_cli_args", resolve)
    argv = [
        "--model",
        model_uri,
        "--load-format",
        load_format,
        "--served-model-name",
        "my-model,alternate:model",
    ]
    if load_format == "remote_instance":
        argv.extend(["--remote-instance-weight-loader-backend", "modelexpress"])

    config = await parse_args(argv)

    # A full download supplies the plugin's native fallback as well as config.
    fetch.assert_awaited_once_with(model_uri)
    assert config.server_args.model_path == local_path
    assert config.dynamo_args.model_source_uri == model_uri
    assert config.server_args.served_model_name == "my-model"
    assert config.dynamo_args.served_model_aliases == ["alternate:model"]
    assert config.server_args.load_format == load_format
    if load_format == "remote_instance":
        assert use_modelexpress_remote_instance(config.server_args)


@pytest.mark.asyncio
@pytest.mark.parametrize("served_model_name", [None, " ", "model:adapter"])
async def test_ngc_requires_valid_served_name_before_fetch(
    monkeypatch, served_model_name
):
    fetch = AsyncMock()
    monkeypatch.setattr(sglang_args, "fetch_model", fetch)
    argv = ["--model", "ngc://test-org/test-team/test-model:v1"]
    if served_model_name is not None:
        argv.extend(["--served-model-name", served_model_name])

    with pytest.raises(ValueError, match="--served-model-name my-model"):
        await parse_args(argv)

    fetch.assert_not_awaited()


@pytest.mark.parametrize(
    "model_path",
    [
        "s3://bucket/model/",
        "gs://bucket/model/",
        "az://container/model/",
    ],
)
def test_should_fetch_model_skips_object_storage_paths(model_path):
    args = SimpleNamespace(load_format="runai_streamer")

    assert should_fetch_model(args, model_path) is False


def test_should_fetch_model_keeps_default_non_local_fetch():
    args = SimpleNamespace(load_format="auto")

    assert should_fetch_model(args, "Qwen/Qwen3-0.6B") is True


@pytest.mark.asyncio
@pytest.mark.parametrize("model_source", ["hf", "local", "ngc"])
@pytest.mark.parametrize("worker_name", ["Aggregated", "Encode"])
@pytest.mark.parametrize("request_scope", [False, True])
async def test_register_model_preserves_source_with_sglang_modelexpress(
    monkeypatch, tmp_path, model_source, worker_name, request_scope
):
    if sglang_register is None:
        pytest.skip("dynamo.sglang.register is unavailable")

    captured: dict = {}

    async def fake_get_runtime_config(engine, server_args, dynamo_args):
        return None

    async def fake_register_model(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs

    monkeypatch.setattr(sglang_register, "get_runtime_config", fake_get_runtime_config)
    monkeypatch.setattr(sglang_register, "register_model", fake_register_model)
    monkeypatch.setattr(
        sglang_register,
        "sglang_mm_routing_mode",
        lambda engine, server_args: MmRoutingMode(
            engine_owned_mm_identity=True,
            routing_labels=True,
            request_cache_scope=request_scope,
        ),
    )

    model_path = "Qwen/Qwen3-0.6B" if model_source == "hf" else str(tmp_path)
    model_uri = (
        "ngc://test-org/test-team/test-model:v1" if model_source == "ngc" else None
    )
    server_args = SimpleNamespace(
        model_path=model_path,
        served_model_name="my-model",
        context_length=4096,
        page_size=64,
        dcp_size=8,
        load_format="remote_instance",
        remote_instance_weight_loader_backend="modelexpress",
        kv_events_config=None,
    )
    dynamo_args = SimpleNamespace(
        model_source_uri=model_uri,
        use_sglang_tokenizer=False,
        frontend_decoding=False,
        custom_jinja_template=None,
        use_kv_events=True,
    )

    result = await sglang_register._register_model_with_runtime_config(
        engine=None if worker_name == "Encode" else SimpleNamespace(),
        endpoint=SimpleNamespace(),
        server_args=server_args,
        dynamo_args=dynamo_args,
        worker_type=getattr(sglang_register.WorkerType, worker_name),
    )

    assert result is True
    assert captured["args"][3] == (model_uri or model_path)
    assert captured["args"][4] == "my-model"
    assert server_args.model_path == model_path
    assert captured["kwargs"]["ignore_weights"] is True
    assert captured["kwargs"]["kv_cache_block_size"] == 512
    expected_identity = (
        {
            "semantics": {
                "model_source": model_uri or model_path,
                "kv_event_block_id_scheme": "dynamo-canonical-v1",
            }
        }
        if request_scope and worker_name == "Aggregated"
        else None
    )
    assert captured["kwargs"]["indexer_identity"] == expected_identity


@pytest.mark.asyncio
@pytest.mark.parametrize("metadata_dir", ["worker-a", "worker-b"])
async def test_register_model_uses_engine_managed_path_for_runai_object_storage(
    monkeypatch, tmp_path, metadata_dir
):
    if sglang_register is None:
        pytest.skip("dynamo.sglang.register is unavailable")

    captured: dict = {}

    async def fake_get_runtime_config(engine, server_args, dynamo_args):
        return None

    async def fake_register_model(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        if args[3].startswith("s3://"):
            raise AssertionError("object-storage path used as a normal model_path")

    monkeypatch.setattr(sglang_register, "get_runtime_config", fake_get_runtime_config)
    monkeypatch.setattr(sglang_register, "register_model", fake_register_model)

    server_args = SimpleNamespace(
        model_path="s3://bucket/model",
        served_model_name="bucket-model",
        kv_events_config=None,
        context_length=4096,
        page_size=1,
        load_format="runai_streamer",
        remote_instance_weight_loader_backend=None,
    )
    dynamo_args = SimpleNamespace(
        model_source_uri=None,
        use_sglang_tokenizer=False,
        frontend_decoding=False,
        custom_jinja_template=None,
        use_kv_events=True,
    )
    engine = SimpleNamespace(
        tokenizer_manager=SimpleNamespace(
            model_config=SimpleNamespace(
                model_weights="s3://bucket/model",
                model_path=str(tmp_path / metadata_dir),
            )
        )
    )

    result = await sglang_register._register_model_with_runtime_config(
        engine=engine,
        endpoint=SimpleNamespace(),
        server_args=server_args,
        dynamo_args=dynamo_args,
        worker_type=sglang_register.WorkerType.Aggregated,
    )

    assert result is True
    assert captured["args"][3] == str(tmp_path / metadata_dir)
    assert captured["kwargs"]["indexer_identity"] is None
    assert "skip_model_path_fetch" not in captured["kwargs"]
    assert captured["kwargs"]["ignore_weights"] is False


# ---------------------------------------------------------------------------
# LoRA registration model_type + worker_type gate
# ---------------------------------------------------------------------------
# Pins the serving_mode → (model_type, worker_type) selection in
# LoraMixin.load_lora. A refactor that flips prefill back to Chat|Completions
# (or drops the explicit worker_type) cannot silently land: it would
# re-introduce the disagg hang where the frontend routes
# /v1/chat/completions directly to the prefill worker.


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "serving_mode, endpoint_types, expected_model_type_str, expected_worker_type",
    [
        # Prefill workers register the legacy ModelType.Prefill marker bit
        # (no OpenAI surface, dual-emitted for old-frontend compat) and
        # worker_type=Prefill.
        ("prefill", "chat,completions", "prefill", "prefill"),
        ("decode", "chat,completions", "chat,completions", "decode"),
        ("agg", "chat,completions", "chat,completions", "aggregated"),
        ("decode", "completions", "completions", "decode"),
        ("agg", "chat", "chat", "aggregated"),
    ],
)
async def test_lora_registration_model_type_gate(
    monkeypatch,
    serving_mode,
    endpoint_types,
    expected_model_type_str,
    expected_worker_type,
):
    """LoraMixin.load_lora must select (model_type, worker_type) based on serving_mode.

    PREFILL → (ModelType.Prefill, WorkerType.Prefill). The prefill router
    activates off worker_type; ModelType carries the legacy Prefill marker bit
    (no OpenAI surface, dual-emitted for old-frontend compat). Otherwise
    model_type follows parse_endpoint_types and worker_type follows the serving
    mode.
    """
    if sglang_register is None:
        pytest.skip("dynamo.sglang.register is unavailable")

    from unittest.mock import AsyncMock, MagicMock

    from dynamo.sglang.request_handlers import handler_base
    from dynamo.sglang.request_handlers.handler_base import LoraMixin

    # Capture the kwargs passed to register_llm.
    captured: dict = {}

    async def fake_register_llm(**kw):
        captured.update(kw)

    lora_runtime_config = SimpleNamespace(
        runtime_data={
            "token_budget": (
                '{"combined_limit":4096,"reject_prompt_overflow":true,'
                '"reject_total_overflow":true}'
            )
        }
    )

    async def fake_get_runtime_config(engine, server_args, dynamo_args):
        return lora_runtime_config

    # Fake LoRA manager that returns a successful download.
    fake_lora_manager = MagicMock()
    fake_lora_manager.download_lora = AsyncMock(
        return_value={"status": "success", "local_path": "/tmp/fake_lora"}
    )

    monkeypatch.setattr(handler_base, "register_llm", fake_register_llm)
    monkeypatch.setattr(handler_base, "get_lora_manager", lambda: fake_lora_manager)
    monkeypatch.setattr(handler_base, "lora_name_to_id", lambda name: 12345)
    monkeypatch.setattr(sglang_register, "get_runtime_config", fake_get_runtime_config)

    # Fake SGLang engine — only the LoRA load path is exercised.
    fake_load_result = SimpleNamespace(success=True, error_message=None)
    fake_engine = MagicMock()
    fake_engine.tokenizer_manager = MagicMock()
    fake_engine.tokenizer_manager.load_lora_adapter = AsyncMock(
        return_value=fake_load_result
    )

    # Exercise the mixin in isolation — avoids needing a concrete subclass
    # with abstract methods, real publisher, runtime, etc. The mixin only
    # touches engine, config, generate_endpoint, and its own LoRA tracking.
    class _Host(LoraMixin):
        pass

    handler = _Host()
    handler.engine = fake_engine
    handler.generate_endpoint = MagicMock()

    config = MagicMock()
    config.serving_mode = DisaggregationMode(serving_mode)
    config.server_args.model_path = "/models/base"
    config.server_args.page_size = 16
    config.server_args.dcp_size = 2
    config.dynamo_args.endpoint_types = endpoint_types
    handler.config = config

    handler._init_lora_tracking()

    # Drain the async generator.
    results = [
        chunk
        async for chunk in handler.load_lora(
            {"lora_name": "test_lora", "source": {"uri": "s3://x/y"}}
        )
    ]

    assert results and results[-1]["status"] == "success", results
    assert captured, "register_llm was not invoked"
    assert (
        str(captured["model_type"]) == expected_model_type_str
    ), f"model_type {captured['model_type']} != expected {expected_model_type_str}"
    assert (
        str(captured["worker_type"]) == expected_worker_type
    ), f"worker_type {captured['worker_type']} != expected {expected_worker_type}"
    assert captured["lora_name"] == "test_lora"
    assert captured["ignore_weights"] is True
    assert captured["kv_cache_block_size"] == 32
    assert captured["runtime_config"] is lora_runtime_config
    assert "token_budget" in captured["runtime_config"].runtime_data


async def _real_shaped_metrics_task() -> asyncio.Task:
    """A metrics task shaped like publisher.run()/_idle(): parked on one await,
    with no cleanup work after cancellation."""
    started = asyncio.Event()

    async def metrics_loop():
        started.set()
        await asyncio.Event().wait()

    task = asyncio.create_task(metrics_loop())
    await started.wait()
    return task


def _fake_teardown_targets(steps):
    """A fake handler.cleanup + run_deferred_handlers pair for
    finish_worker_teardown tests."""

    def cleanup():
        steps.append("handler.cleanup")

    async def run_deferred_handlers():
        steps.append("run_deferred_handlers")

    return cleanup, run_deferred_handlers


@pytest.mark.timeout(5)
@pytest.mark.asyncio
async def test_worker_teardown_surfaces_cancellation_during_metrics_unwind():
    started = asyncio.Event()
    unwinding = asyncio.Event()
    release_metrics = asyncio.Event()
    steps = []

    async def metrics_loop():
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            unwinding.set()
            await release_metrics.wait()
            raise

    async def deferred():
        steps.append("run_deferred_handlers")

    metrics_task = asyncio.create_task(metrics_loop())
    await started.wait()

    async def caller():
        try:
            await finish_worker_teardown(
                metrics_task,
                lambda: steps.append("handler.cleanup"),
                deferred,
            )
        except asyncio.CancelledError:
            steps.append("caller.cancelled")
            raise

    outer = asyncio.create_task(caller())

    await unwinding.wait()
    outer.cancel()
    release_metrics.set()

    with pytest.raises(asyncio.CancelledError):
        await outer

    assert steps == ["handler.cleanup", "run_deferred_handlers", "caller.cancelled"]
    assert metrics_task.cancelled()


@pytest.mark.timeout(5)
@pytest.mark.asyncio
async def test_worker_teardown_surfaces_cancellation_during_deferred_cleanup():
    metrics_task = await _real_shaped_metrics_task()
    deferred_started = asyncio.Event()
    release_deferred = asyncio.Event()
    steps = []

    def cleanup():
        steps.append("handler.cleanup")

    async def deferred():
        deferred_started.set()
        await release_deferred.wait()
        steps.append("run_deferred_handlers")

    async def caller():
        try:
            await finish_worker_teardown(metrics_task, cleanup, deferred)
        except asyncio.CancelledError:
            steps.append("caller.cancelled")
            raise

    outer = asyncio.create_task(caller())
    await deferred_started.wait()
    outer.cancel()
    release_deferred.set()

    with pytest.raises(asyncio.CancelledError):
        await outer

    assert steps == ["handler.cleanup", "run_deferred_handlers", "caller.cancelled"]
    assert metrics_task.cancelled()


@pytest.mark.timeout(5)
@pytest.mark.asyncio
async def test_worker_teardown_is_silent_when_nothing_cancels():
    """The ordinary shutdown path: teardown runs, nothing is raised."""
    metrics_task = await _real_shaped_metrics_task()
    steps = []
    cleanup, run_deferred_handlers = _fake_teardown_targets(steps)

    await finish_worker_teardown(metrics_task, cleanup, run_deferred_handlers)

    assert steps == ["handler.cleanup", "run_deferred_handlers"]
    assert metrics_task.cancelled()


@pytest.mark.timeout(5)
@pytest.mark.asyncio
async def test_worker_teardown_keeps_the_body_failure(caplog):
    """When the worker body already failed, that exception is the diagnostic;
    the cancellation is logged instead of replacing it."""
    started = asyncio.Event()
    unwinding = asyncio.Event()
    release_metrics = asyncio.Event()
    steps = []
    cleanup, run_deferred_handlers = _fake_teardown_targets(steps)

    async def metrics_loop():
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            unwinding.set()
            await release_metrics.wait()
            raise

    metrics_task = asyncio.create_task(metrics_loop())
    await started.wait()

    async def failing_worker():
        try:
            raise RuntimeError("nats is down")
        finally:
            await finish_worker_teardown(
                metrics_task, cleanup, run_deferred_handlers, body_failed=True
            )

    outer = asyncio.create_task(failing_worker())
    await unwinding.wait()
    outer.cancel()
    release_metrics.set()

    with pytest.raises(RuntimeError, match="nats is down"):
        await outer

    assert steps == ["handler.cleanup", "run_deferred_handlers"]
    assert "an earlier exception is already propagating" in caplog.text


@pytest.mark.parametrize(
    ("warmup_error", "message"),
    [
        (asyncio.TimeoutError(), "Prefill warmup timed out"),
        (ValueError("boom"), "Prefill warmup failed: boom"),
    ],
)
@pytest.mark.timeout(5)
@pytest.mark.asyncio
async def test_prefill_warmup_failure_cancels_metrics(
    monkeypatch, warmup_error, message
):
    import dynamo.sglang.init_llm as init_llm_mod

    metrics_started = asyncio.Event()

    async def metrics_loop():
        metrics_started.set()
        await asyncio.Event().wait()

    async def fail_warmup(engine, port):
        raise warmup_error

    monkeypatch.setattr(disagg_mod, "warmup_prefill_engine", fail_warmup)
    metrics_task = asyncio.create_task(metrics_loop())
    await metrics_started.wait()

    with pytest.raises(RuntimeError, match=message) as raised:
        await init_llm_mod._warmup_prefill_engine(
            object(),
            SimpleNamespace(disaggregation_bootstrap_port=1234, warmups=None),
            metrics_task,
        )

    assert raised.value.__cause__ is warmup_error
    assert metrics_task.cancelled()


@pytest.mark.timeout(5)
@pytest.mark.asyncio
async def test_prefill_warmup_cancellation_cancels_metrics(monkeypatch):
    import dynamo.sglang.init_llm as init_llm_mod

    warmup_started = asyncio.Event()

    async def suspended_warmup(engine, port):
        warmup_started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(disagg_mod, "warmup_prefill_engine", suspended_warmup)
    metrics_task = await _real_shaped_metrics_task()
    warmup_task = asyncio.create_task(
        init_llm_mod._warmup_prefill_engine(
            object(),
            SimpleNamespace(disaggregation_bootstrap_port=1234, warmups=None),
            metrics_task,
        )
    )
    try:
        await warmup_started.wait()
        warmup_task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await warmup_task

        assert metrics_task.done()
        assert metrics_task.cancelled()
    finally:
        if not metrics_task.done():
            metrics_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await metrics_task


@pytest.mark.timeout(5)
@pytest.mark.asyncio
async def test_prefill_warmup_runs_custom_warmups_first(warmup_startup):
    events, start = warmup_startup
    engine = await start("prefill")

    stages = [event[0] for event in events]
    assert stages.index("custom") < stages.index("metrics")
    assert stages.index("metrics") < stages.index("prefill") < stages.index("register")
    assert events[0] == ("custom", "prefill", ["a", "b"], engine.tokenizer_manager)


def _decode_warmup_engine(events, image=False):
    async def async_generate(**kwargs):
        events.append(("generate", kwargs))

    async def freeze_gc():
        events.append(("freeze_gc", {}))

    return SimpleNamespace(
        async_generate=async_generate,
        shutdown=Mock(),
        tokenizer_manager=SimpleNamespace(
            model_config=SimpleNamespace(is_image_understandable_model=image),
            freeze_gc=freeze_gc,
        ),
    )


def _decode_warmup_server_args(**overrides):
    values = dict(
        skip_server_warmup=False,
        skip_tokenizer_init=False,
        ep_join_mode=None,
        language_only=False,
        language_model_only=False,
        enable_encoder_swa_bounded_replay=False,
        warmups=None,
        disaggregation_mode="null",
    )
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.fixture
def warmup_startup(monkeypatch):
    import dynamo.sglang.init_diffusion as init_diffusion
    import dynamo.sglang.init_embedding as init_pooling
    import dynamo.sglang.init_multimodal as init_mm
    from dynamo.sglang.init_rerank import init_rerank

    events = []

    async def custom(mode, names, tokenizer_manager):
        events.append(("custom", mode, names, tokenizer_manager))

    async def metrics(engine, *args):
        events.append(("metrics", engine))
        return Mock(), None, []

    async def register(engine, *args, **kwargs):
        events.append(("register", engine))

    async def serve(*args, **kwargs):
        events.append(("serve",))

    async def prefill(engine, port):
        events.append(("prefill", engine))

    monkeypatch.setattr(init_llm_mod, "execute_warmups", custom)
    monkeypatch.setattr(init_llm_mod, "setup_sgl_metrics", metrics)
    monkeypatch.setattr(init_llm_mod, "handle_non_leader_node", AsyncMock())
    monkeypatch.setattr(init_llm_mod, "finish_worker_teardown", AsyncMock())
    monkeypatch.setattr(init_llm_mod, "set_forward_pass_metrics_worker_id", Mock())
    monkeypatch.setattr(init_llm_mod, "unregister_worker_drain_controls", Mock())
    monkeypatch.setattr(
        init_llm_mod,
        "configure_worker_drain",
        lambda *args, **kwargs: SimpleNamespace(wrap=lambda fn: fn, close=AsyncMock()),
    )
    monkeypatch.setattr(
        init_llm_mod,
        "StateAgentLifecycle",
        lambda: SimpleNamespace(start=AsyncMock(), close=AsyncMock()),
    )
    monkeypatch.setattr(disagg_mod, "warmup_prefill_engine", prefill)
    monkeypatch.setattr(init_mm, "register_model_taint_route", Mock())
    for module in (init_pooling, init_diffusion):
        monkeypatch.setattr(module, "setup_sgl_metrics", metrics)
        monkeypatch.setattr(module, "finish_worker_teardown", AsyncMock())
        monkeypatch.setattr(module, "set_forward_pass_metrics_worker_id", Mock())
        monkeypatch.setattr(module, "register_model_with_readiness_gate", register)
    monkeypatch.setattr(init_diffusion, "handle_non_leader_node", AsyncMock())
    monkeypatch.setattr(init_diffusion, "DiffusionWorkerHandler", Mock())
    monkeypatch.setattr(init_diffusion, "SglangHealthCheckPayload", Mock())
    monkeypatch.setattr(init_pooling, "register_model_taint_route", Mock())
    monkeypatch.setattr(init_pooling, "register_engine_metrics_callback", Mock())
    monkeypatch.setattr(init_pooling, "init_embedding_metrics", Mock())
    monkeypatch.setattr(init_pooling, "EmbeddingWorkerHandler", Mock())
    monkeypatch.setattr(init_pooling, "RerankWorkerHandler", Mock())
    monkeypatch.setattr(init_pooling, "SglangEmbeddingHealthCheckPayload", Mock())
    monkeypatch.setattr(init_pooling, "SglangRerankHealthCheckPayload", Mock())
    for module, handlers in (
        (init_llm_mod, ("DecodeWorkerHandler", "PrefillWorkerHandler")),
        (init_mm, ("MultimodalWorkerHandler", "MultimodalPrefillWorkerHandler")),
    ):
        monkeypatch.setattr(module, "register_model_with_readiness_gate", register)
        for name in handlers:
            monkeypatch.setattr(
                module, name, lambda *args, **kwargs: Mock(cleanup_async=AsyncMock())
            )
        for name in (
            "SglangHealthCheckPayload",
            "SglangDisaggHealthCheckPayload",
            "SglangPrefillHealthCheckPayload",
        ):
            monkeypatch.setattr(module, name, Mock())

    async def start(
        mode, *, multimodal=False, attached=False, node_rank=0, joiner=None, worker=None
    ):
        server_args = _decode_warmup_server_args(
            warmups="a,b",
            disaggregation_mode=mode,
            node_rank=node_rank,
            ep_join_mode=joiner,
            enable_trace=False,
            served_model_name="test",
            disaggregation_bootstrap_port=1234,
            dllm_algorithm="test",
            dllm_algorithm_config=None,
        )
        engine = _decode_warmup_engine(events)
        engine.server_args = server_args
        config = SimpleNamespace(
            server_args=server_args,
            dynamo_args=sglang_args.DynamoConfig.from_cli_args(
                argparse.Namespace(
                    namespace="test",
                    component="worker",
                    endpoint="generate",
                    freeze_gc_after_init=False,
                    frontend_decoding=False,
                    use_sglang_tokenizer=False,
                    endpoint_types="chat",
                    custom_jinja_template=None,
                    response_plane="tcp",
                )
            ),
            serving_mode=DisaggregationMode.AGGREGATED
            if mode == "null"
            else DisaggregationMode(mode),
            use_resolved_server_args=lambda args: args,
        )
        endpoint = SimpleNamespace(
            serve_endpoint=serve,
            first_token_source=AsyncMock(),
            client=AsyncMock(),
        )
        runtime = SimpleNamespace(endpoint=lambda name: endpoint)
        monkeypatch.setattr(init_llm_mod.sgl, "Engine", lambda **kwargs: engine)
        if worker is not None:
            init = {
                "embedding": init_pooling.init_embedding,
                "rerank": init_rerank,
                "dllm": init_diffusion.init_llm_diffusion,
            }[worker]
            if worker == "dllm" and node_rank != 0:
                monkeypatch.setenv("SGLANG_BLOCK_NONZERO_RANK_CHILDREN", "0")
            await init(runtime, config, asyncio.Event(), [])
        elif multimodal:
            init = (
                init_mm.init_multimodal_prefill_worker
                if mode == "prefill"
                else init_mm.init_multimodal_worker
            )
            await init(runtime, config, asyncio.Event(), [])
        else:
            init = (
                init_llm_mod.init_prefill
                if mode == "prefill"
                else init_llm_mod.init_decode
            )
            await init(
                runtime,
                config,
                asyncio.Event(),
                [],
                attached_engine=engine if attached else None,
            )
        return engine

    return events, start


@pytest.mark.parametrize(
    "node_rank, joiner, runs_custom",
    [(0, None, True), (0, "scale", False), (1, None, False)],
)
@pytest.mark.timeout(5)
@pytest.mark.asyncio
async def test_disaggregated_decode_custom_warmups_before_registration(
    warmup_startup, node_rank, joiner, runs_custom
):
    events, start = warmup_startup
    engine = await start("decode", node_rank=node_rank, joiner=joiner)
    stages = [event[0] for event in events]
    assert ("custom" in stages) is runs_custom
    if runs_custom:
        assert events[0] == ("custom", "decode", ["a", "b"], engine.tokenizer_manager)
        assert (
            stages.index("custom") < stages.index("metrics") < stages.index("register")
        )
    assert "generate" not in stages


@pytest.mark.parametrize("mode", ["null", "prefill", "decode"])
@pytest.mark.parametrize("joiner", [None, "scale"])
@pytest.mark.timeout(5)
@pytest.mark.asyncio
async def test_multimodal_custom_warmups_before_registration(
    warmup_startup, mode, joiner
):
    events, start = warmup_startup
    engine = await start(mode, multimodal=True, joiner=joiner)
    stages = [event[0] for event in events]
    if joiner is None:
        assert events[0] == ("custom", mode, ["a", "b"], engine.tokenizer_manager)
        assert stages.index("custom") < stages.index("serve")
        assert stages.index("custom") < stages.index("register")
    else:
        assert "custom" not in stages


@pytest.mark.parametrize("worker", ["embedding", "rerank", "dllm"])
@pytest.mark.parametrize("node_rank, joiner", [(0, None), (0, "scale"), (1, None)])
@pytest.mark.timeout(5)
@pytest.mark.asyncio
async def test_direct_engine_custom_warmups_before_registration(
    warmup_startup, worker, node_rank, joiner
):
    events, start = warmup_startup
    engine = await start("null", worker=worker, node_rank=node_rank, joiner=joiner)
    stages = [event[0] for event in events]
    if node_rank == 0 and joiner is None:
        assert events[0] == ("custom", "null", ["a", "b"], engine.tokenizer_manager)
        assert stages.index("custom") < stages.index("metrics") < stages.index("serve")
        assert stages.index("metrics") < stages.index("register")
    else:
        assert "custom" not in stages


@pytest.mark.parametrize("worker", ["embedding", "rerank", "dllm"])
@pytest.mark.timeout(5)
@pytest.mark.asyncio
async def test_direct_engine_custom_warmup_failure_prevents_registration(
    monkeypatch, warmup_startup, worker
):
    events, start = warmup_startup
    monkeypatch.setattr(
        init_llm_mod,
        "execute_warmups",
        AsyncMock(side_effect=ValueError("warmup failed")),
    )
    with pytest.raises(ValueError, match="warmup failed"):
        await start("null", worker=worker)
    assert events == []


@pytest.mark.parametrize(
    "mode, multimodal",
    [("decode", False), ("prefill", False), ("null", True), ("prefill", True)],
)
@pytest.mark.timeout(5)
@pytest.mark.asyncio
async def test_custom_warmup_failure_prevents_registration(
    monkeypatch, warmup_startup, mode, multimodal
):
    events, start = warmup_startup
    monkeypatch.setattr(
        init_llm_mod,
        "execute_warmups",
        AsyncMock(side_effect=ValueError("warmup failed")),
    )
    with pytest.raises(ValueError, match="warmup failed"):
        await start(mode, multimodal=multimodal)
    assert events == []


@pytest.mark.parametrize("mode", ["null", "prefill", "decode"])
@pytest.mark.parametrize("outcome", ["success", "failure", "timeout"])
@pytest.mark.timeout(5)
@pytest.mark.asyncio
async def test_gateway_children_wait_for_custom_warmups(
    monkeypatch, tmp_path, warmup_startup, mode, outcome
):
    import dynamo.sglang.gateway as gateway

    events, start = warmup_startup
    started, release = asyncio.Event(), asyncio.Event()
    calls = []

    async def custom(*args):
        calls.append(args)
        started.set()
        await release.wait()
        if outcome == "failure":
            raise ValueError("warmup failed")
        if outcome == "timeout":
            raise asyncio.TimeoutError

    monkeypatch.setattr(init_llm_mod, "execute_warmups", custom)
    monkeypatch.setattr(init_llm_mod, "_warmup_timeout", lambda: 60)
    monkeypatch.setenv(gateway.ENV_PARENT_PID, str(os.getpid()))
    monkeypatch.setenv(gateway.ENV_WARMUP_DIR, str(tmp_path))
    monkeypatch.setenv(gateway.ENV_CHILD_INDEX, "0")
    tasks = [asyncio.create_task(start(mode, attached=True))]
    try:
        await started.wait()
        for index in (1, 2):
            monkeypatch.setenv(gateway.ENV_CHILD_INDEX, str(index))
            tasks.append(asyncio.create_task(start(mode, attached=True)))
            await asyncio.sleep(0)
        assert events == []
        assert all(not task.done() for task in tasks)
        release.set()
        results = await asyncio.gather(*tasks, return_exceptions=True)
        assert len(calls) == 1
        assert calls[0][:2] == (mode, ["a", "b"])
        if outcome == "success":
            assert not any(isinstance(result, BaseException) for result in results)
            assert sum(event[0] == "register" for event in events) == 3
        else:
            assert isinstance(
                results[0], ValueError if outcome == "failure" else asyncio.TimeoutError
            )
            assert all(
                isinstance(result, RuntimeError)
                and str(result) == "Gateway child 0 custom warmup failed"
                for result in results[1:]
            )
            assert events == []
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.timeout(5)
@pytest.mark.asyncio
async def test_gateway_sibling_waits_for_late_warmup_owner(
    monkeypatch, tmp_path, warmup_startup
):
    import dynamo.sglang.gateway as gateway

    events, start = warmup_startup
    timeout = 0.1
    monkeypatch.setattr(init_llm_mod, "_warmup_timeout", lambda: timeout)
    monkeypatch.setenv(gateway.ENV_PARENT_PID, str(os.getpid()))
    monkeypatch.setenv(gateway.ENV_WARMUP_DIR, str(tmp_path))
    monkeypatch.setenv(gateway.ENV_CHILD_INDEX, "1")
    sibling = asyncio.create_task(start("null", attached=True))
    try:
        done, _ = await asyncio.wait({sibling}, timeout=2 * timeout)
        assert not done
        assert events == []

        monkeypatch.setenv(gateway.ENV_CHILD_INDEX, "0")
        await start("null", attached=True)
        await sibling
        assert sum(event[0] == "custom" for event in events) == 1
        assert sum(event[0] == "register" for event in events) == 2
    finally:
        sibling.cancel()
        await asyncio.gather(sibling, return_exceptions=True)


@pytest.fixture
def record_text_warmup(monkeypatch):
    events = []

    async def warmup_engine(engine, server_args):
        events.append(("warmup", {}))

    monkeypatch.setattr(init_llm_mod, "warmup_engine", warmup_engine)
    return events


@pytest.mark.timeout(5)
@pytest.mark.asyncio
async def test_decode_warmup_matches_launch_server_order(record_text_warmup):
    events = record_text_warmup
    await init_llm_mod._warmup_decode_engine(
        _decode_warmup_engine(events), _decode_warmup_server_args()
    )

    assert [name for name, _ in events] == ["warmup", "freeze_gc", "generate"]
    assert events[2][1]["input_ids"] == [0]
    assert events[2][1]["sampling_params"]["max_new_tokens"] == 1


@pytest.mark.timeout(5)
@pytest.mark.asyncio
async def test_decode_warmup_skip_server_warmup_still_freezes_gc(record_text_warmup):
    events = record_text_warmup
    await init_llm_mod._warmup_decode_engine(
        _decode_warmup_engine(events),
        _decode_warmup_server_args(skip_server_warmup=True),
    )

    assert [name for name, _ in events] == ["freeze_gc"]


@pytest.mark.timeout(5)
@pytest.mark.asyncio
async def test_decode_warmup_skips_generation_on_scale_joiner(record_text_warmup):
    events = record_text_warmup
    await init_llm_mod._warmup_decode_engine(
        _decode_warmup_engine(events, image=True),
        _decode_warmup_server_args(ep_join_mode="scale"),
    )

    assert [name for name, _ in events] == ["freeze_gc"]


@pytest.fixture
def record_custom_warmups(monkeypatch, record_text_warmup):
    events = record_text_warmup

    async def execute_warmups(disaggregation_mode, warmup_names, tokenizer_manager):
        events.append(("custom", {"mode": disaggregation_mode, "names": warmup_names}))

    monkeypatch.setattr(init_llm_mod, "execute_warmups", execute_warmups)
    return events


@pytest.mark.timeout(5)
@pytest.mark.asyncio
async def test_decode_warmup_runs_custom_warmups_first(record_custom_warmups):
    events = record_custom_warmups
    await init_llm_mod._warmup_decode_engine(
        _decode_warmup_engine(events), _decode_warmup_server_args(warmups="a,b")
    )

    assert [name for name, _ in events] == ["custom", "warmup", "freeze_gc", "generate"]
    assert events[0][1] == {"mode": "null", "names": ["a", "b"]}


@pytest.mark.timeout(5)
@pytest.mark.asyncio
async def test_decode_warmup_runs_custom_warmups_with_skip_server_warmup(
    record_custom_warmups,
):
    events = record_custom_warmups
    await init_llm_mod._warmup_decode_engine(
        _decode_warmup_engine(events),
        _decode_warmup_server_args(warmups="a", skip_server_warmup=True),
    )

    assert [name for name, _ in events] == ["custom", "freeze_gc"]


@pytest.mark.timeout(5)
@pytest.mark.asyncio
async def test_decode_warmup_skips_custom_warmups_on_scale_joiner(
    record_custom_warmups,
):
    events = record_custom_warmups
    await init_llm_mod._warmup_decode_engine(
        _decode_warmup_engine(events),
        _decode_warmup_server_args(warmups="a", ep_join_mode="scale"),
    )

    assert [name for name, _ in events] == ["freeze_gc"]


@pytest.mark.timeout(5)
@pytest.mark.asyncio
async def test_decode_warmup_image_failure_aborts_startup(monkeypatch):
    events = []

    async def failing_image_warmup(engine):
        raise RuntimeError("image warmup failed")

    monkeypatch.setattr(init_llm_mod, "_image_warmup", failing_image_warmup)
    with pytest.raises(RuntimeError, match="image warmup failed"):
        await init_llm_mod._warmup_decode_engine(
            _decode_warmup_engine(events, image=True), _decode_warmup_server_args()
        )

    assert events == []


@pytest.mark.timeout(5)
@pytest.mark.asyncio
async def test_decode_warmup_final_generation_times_out(
    monkeypatch, record_text_warmup
):
    events = record_text_warmup
    engine = _decode_warmup_engine(events)

    async def hanging_generate(**kwargs):
        events.append(("generate", kwargs))
        await asyncio.Event().wait()

    engine.async_generate = hanging_generate
    monkeypatch.setattr(init_llm_mod, "_warmup_timeout", lambda: 0.05)
    with pytest.raises(asyncio.TimeoutError):
        await init_llm_mod._warmup_decode_engine(engine, _decode_warmup_server_args())

    assert [name for name, _ in events] == ["warmup", "freeze_gc", "generate"]


@pytest.mark.parametrize(
    ("image", "overrides", "expected"),
    [
        (True, {}, True),
        (False, {}, False),
        (True, {"skip_tokenizer_init": True}, False),
        (True, {"language_only": True}, False),
        (True, {"language_model_only": True}, False),
        (True, {"enable_encoder_swa_bounded_replay": True}, False),
    ],
)
def test_decode_warmup_chooses_image_request_like_launch_server(
    monkeypatch, image, overrides, expected
):
    monkeypatch.setattr(init_llm_mod, "is_mps", lambda: False)
    engine = _decode_warmup_engine([], image=image)

    assert (
        init_llm_mod._uses_image_warmup(engine, _decode_warmup_server_args(**overrides))
        is expected
    )


def test_decode_warmup_image_check_tolerates_older_sglang_args(monkeypatch):
    # SGLang 0.5.19 (the XPU image) has no enable_encoder_swa_bounded_replay.
    monkeypatch.setattr(init_llm_mod, "is_mps", lambda: False)
    server_args = SimpleNamespace(skip_tokenizer_init=False)
    engine = _decode_warmup_engine([], image=True)

    assert init_llm_mod._uses_image_warmup(engine, server_args) is True


def _import_sglang_main_without_reconfiguring_logging(monkeypatch):
    from dynamo.runtime import logging as runtime_logging

    configure_dynamo_logging = runtime_logging.configure_dynamo_logging
    with monkeypatch.context() as patch:
        patch.setattr(runtime_logging, "configure_dynamo_logging", lambda: None)
        import dynamo.sglang.main as sglang_main

    sglang_main.configure_dynamo_logging = configure_dynamo_logging
    return sglang_main


@pytest.mark.asyncio
async def test_fpm_validates_dcp_after_quantization_resolution(monkeypatch, tmp_path):
    monkeypatch.delenv(SNAPSHOT_CONTROL_DIR_ENV, raising=False)
    main_mod = _import_sglang_main_without_reconfiguring_logging(monkeypatch)
    monkeypatch.setattr(main_mod, "load_plugins", Mock())

    def resolve_once(server_args):
        assert server_args.quantization == "unquant"
        override_server_args(server_args, "test.unquant", quantization=None)

    def uses_mla(server_args):
        assert resolved_server_args(server_args).quantization is None
        return False

    monkeypatch.setattr(sglang_args.ServerArgs, "resolve_once", resolve_once)
    monkeypatch.setattr(sglang_args, "sglang_uses_mla_backend", uses_mla)
    config = await parse_args(
        [
            "--model",
            str(tmp_path),
            "--tp-size=2",
            "--dcp-size=2",
            "--quantization=unquant",
            "--attention-backend=fa3",
            "--enable-forward-pass-metrics",
        ]
    )
    with pytest.raises(ValueError, match="decode attention backend 'fa3'"):
        main_mod._resolve_server_args_for_fpm(config)


@pytest.mark.timeout(5)
@pytest.mark.asyncio
async def test_fpm_resolution_runs_after_dump_plugins_and_gms(monkeypatch):
    monkeypatch.delenv(SNAPSHOT_CONTROL_DIR_ENV, raising=False)
    main_mod = _import_sglang_main_without_reconfiguring_logging(monkeypatch)
    monkeypatch.delenv("DYN_GMS_USE_V1", raising=False)
    monkeypatch.setenv("DYN_FORWARDPASS_METRIC_PORT", "0")
    monkeypatch.setattr(main_mod, "dump_config", Mock())
    monkeypatch.setattr(main_mod, "load_plugins", Mock())
    monkeypatch.setattr(main_mod, "install_scheduler_process_wrapper", Mock())
    monkeypatch.setattr(main_mod, "keep_dynamo_root_logging", Mock())

    def setup_gms(server_args):
        override_server_args(server_args, "dynamo.gms", enable_memory_saver=True)
        return "test_loader"

    monkeypatch.setitem(
        sys.modules,
        "gpu_memory_service.integrations.sglang",
        SimpleNamespace(setup_gms=setup_gms),
    )

    def resolve_once(server_args):
        main_mod.dump_config.assert_called_once()
        main_mod.load_plugins.assert_called_once()
        assert resolved_server_args(server_args).enable_memory_saver
        # SGLang infers a loader from the object storage URI during resolution.
        override_server_args(
            server_args, "test.storage", load_format="runai_streamer", attn_cp_size=4
        )

    def check_gateway(server_args, dynamo_args, count):
        assert resolved_server_args(server_args).load_format == "test_loader"
        validate_gateway_mode(server_args, dynamo_args, count)
        raise RuntimeError("stop after gateway validation")

    monkeypatch.setattr(sglang_args.ServerArgs, "resolve_once", resolve_once)
    monkeypatch.setattr(main_mod, "validate_gateway_mode", check_gateway)
    with pytest.raises(RuntimeError, match="stop after gateway validation"):
        await main_mod.worker(
            ["--model", "s3://bucket/model", "--load-format=gms", "--gateway-workers=2"]
        )


@pytest.mark.timeout(5)
@pytest.mark.asyncio
async def test_gateway_worker_loads_plugin_warmups_before_parsing(
    monkeypatch, tmp_path
):
    import sglang.srt.entrypoints.warmup as warmup_mod
    import sglang.srt.plugins as plugins

    import dynamo.sglang.gateway as gateway

    main_mod = _import_sglang_main_without_reconfiguring_logging(monkeypatch)
    events = []
    engine = SimpleNamespace(tokenizer_manager=object())
    server_args = _decode_warmup_server_args(warmups="test_warmup")

    def plugin():
        events.append("plugin")

        @warmup_mod.warmup("test_warmup")
        async def custom(mode, tokenizer_manager):
            assert mode == "null"
            assert tokenizer_manager is engine.tokenizer_manager
            events.append("custom")

    entry_point = SimpleNamespace(
        name="test_plugin", value="test:plugin", dist=None, load=lambda: plugin
    )
    monkeypatch.setattr(plugins, "_plugins_loaded", False)
    monkeypatch.setattr(plugins, "entry_points", lambda **kwargs: [entry_point])
    monkeypatch.setattr(plugins.HookRegistry, "apply_hooks", lambda: None)
    monkeypatch.setattr(warmup_mod, "_warmup_registry", {})
    monkeypatch.setenv("SGLANG_PLUGINS", "test_plugin")
    monkeypatch.delenv("SGLANG_PLATFORM", raising=False)
    monkeypatch.setenv(gateway.ENV_PARENT_PID, str(os.getpid()))
    monkeypatch.setenv(gateway.ENV_CHILD_INDEX, "0")
    monkeypatch.setenv(gateway.ENV_WARMUP_DIR, str(tmp_path))

    async def parse_args(argv):
        events.append("parse")
        # Stop after checking the process-local plugin registry at worker entry.
        await init_llm_mod._run_custom_warmups(engine, server_args)
        raise RuntimeError("stop after parsing")

    monkeypatch.setattr(main_mod, "parse_args", parse_args)
    with pytest.raises(RuntimeError, match="stop after parsing"):
        await main_mod.worker(["--warmups", "test_warmup"])
    assert events == ["plugin", "parse", "custom"]


def test_main_propagates_cancellation(monkeypatch):
    sglang_main = _import_sglang_main_without_reconfiguring_logging(monkeypatch)

    async def cancelled_worker():
        raise asyncio.CancelledError

    monkeypatch.setattr(sglang_main, "worker", cancelled_worker)

    with pytest.raises(asyncio.CancelledError):
        sglang_main.main()


def test_main_preserves_worker_failure(monkeypatch):
    sglang_main = _import_sglang_main_without_reconfiguring_logging(monkeypatch)

    async def failing_worker():
        raise RuntimeError("worker failed")

    monkeypatch.setattr(sglang_main, "worker", failing_worker)

    with pytest.raises(RuntimeError, match="worker failed"):
        sglang_main.main()
