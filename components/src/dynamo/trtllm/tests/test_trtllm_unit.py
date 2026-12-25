# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for TRTLLM backend components."""

import asyncio
import os
import re
import warnings
from pathlib import Path
from unittest import mock

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip(
        "Skipping to avoid errors during collection with '-m gpu_0'. "
        "CUDA/GPU not available, but tensorrt_llm import and the test require GPU.",
        allow_module_level=True,
    )

from tensorrt_llm.llmapi import KvCacheConfig
from tensorrt_llm.llmapi.llm import SamplingParams

from dynamo.trtllm.args import Config, parse_args
from dynamo.trtllm.constants import DisaggregationMode, Modality
from dynamo.trtllm.publisher import KvEventPublicationMode
from dynamo.trtllm.tests.conftest import make_cli_args_fixture
from dynamo.trtllm.utils.trtllm_utils import deep_update, warn_override_collisions
from dynamo.trtllm.workers.llm_worker import (
    _cache_transceiver_runtime,
    _configure_kv_cache_manager,
    _populate_kv_cache_capacity,
    _resolve_streaming_kv_events_config,
    _strip_postprocess_workers,
    init_llm_worker,
)

# Get path relative to this test file
REPO_ROOT = Path(__file__).resolve().parents[5]
TEST_DIR = REPO_ROOT / "tests"
# Now construct the full path to the shared test fixture
JINJA_TEMPLATE_PATH = str(
    REPO_ROOT / "tests" / "serve" / "fixtures" / "custom_template.jinja"
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.trtllm,
    pytest.mark.gpu_1,
    pytest.mark.pre_merge,
]

# Intentionally unprofiled: these import-heavy, zero-VRAM tests run in the
# sequential GPU stage so TensorRT-LLM initialization is shared.


# Create TRTLLM-specific CLI args fixture
# This will use monkeypatch to write to argv
mock_trtllm_cli = make_cli_args_fixture("dynamo.trtllm")


def test_populate_kv_cache_capacity_publishes_engine_values():
    runtime_config = mock.Mock()
    engine = mock.Mock()
    engine.get_kv_cache_capacity.return_value = {
        "maxNumBlocks": 123,
        "tokensPerBlock": 64,
        "maxNumTokens": 7872,
    }

    block_size = _populate_kv_cache_capacity(runtime_config, engine, 32)

    assert runtime_config.total_kv_blocks == 123
    assert block_size == 64


def test_populate_kv_cache_capacity_falls_back_when_unavailable(caplog):
    runtime_config = mock.Mock()
    engine = mock.Mock()
    engine.get_kv_cache_capacity.return_value = {}

    with caplog.at_level("WARNING"):
        block_size = _populate_kv_cache_capacity(runtime_config, engine, 32)

    assert block_size == 32
    assert "Planner KV-rate scaling will remain unavailable" in caplog.text


def test_populate_kv_cache_capacity_rejects_invalid_values():
    runtime_config = mock.Mock()
    engine = mock.Mock()
    engine.get_kv_cache_capacity.return_value = {
        "maxNumBlocks": 0,
        "tokensPerBlock": 64,
        "maxNumTokens": 0,
    }

    with pytest.raises(ValueError, match="Invalid TRT-LLM KV-cache capacity"):
        _populate_kv_cache_capacity(runtime_config, engine, 32)


def test_custom_jinja_template_invalid_path(mock_trtllm_cli):
    """Test that invalid file path raises FileNotFoundError."""
    invalid_path = "/nonexistent/path/to/template.jinja"
    mock_trtllm_cli(
        "--model", "Qwen/Qwen3-0.6B", "--custom-jinja-template", invalid_path
    )

    with pytest.raises(
        FileNotFoundError,
        match=re.escape(f"Custom Jinja template file not found: {invalid_path}"),
    ):
        parse_args()  # Reads from argv set by fixture


def test_custom_jinja_template_valid_path(mock_trtllm_cli):
    """Test that valid absolute path is stored correctly."""
    mock_trtllm_cli(model="Qwen/Qwen3-0.6B", custom_jinja_template=JINJA_TEMPLATE_PATH)
    config = parse_args()

    assert config.custom_jinja_template == JINJA_TEMPLATE_PATH, (
        f"Expected custom_jinja_template value to be {JINJA_TEMPLATE_PATH}, "
        f"got {config.custom_jinja_template}"
    )


def test_custom_jinja_template_env_var_expansion(monkeypatch, mock_trtllm_cli):
    """Test that environment variables in paths are expanded by Python code."""
    jinja_dir = str(TEST_DIR / "serve" / "fixtures")
    monkeypatch.setenv("JINJA_DIR", jinja_dir)

    cli_path = "$JINJA_DIR/custom_template.jinja"
    mock_trtllm_cli(model="Qwen/Qwen3-0.6B", custom_jinja_template=cli_path)

    config = parse_args()

    assert "$JINJA_DIR" not in config.custom_jinja_template
    assert config.custom_jinja_template == JINJA_TEMPLATE_PATH, (
        f"Expected custom_jinja_template value to be {JINJA_TEMPLATE_PATH}, "
        f"got {config.custom_jinja_template}"
    )


# ---- Tests for trtllm/args.py (Config, parse_args) ----


def test_parse_args_returns_config_with_expected_attrs(monkeypatch):
    """parse_args returns a Config instance with model, component, and endpoint set."""
    monkeypatch.delenv("DYN_NAMESPACE", raising=False)
    monkeypatch.delenv("DYN_TRTLLM_MODEL", raising=False)
    config = parse_args(["--namespace", "testns", "--model-path", "Qwen/Qwen3-0.6B"])
    assert isinstance(config, Config)
    assert config.model == "Qwen/Qwen3-0.6B"
    assert config.namespace == "testns"
    assert config.component == "backend"
    assert config.endpoint == "generate"


def test_config_use_kv_events_derived_from_publish_kv_events(monkeypatch):
    """Config.validate derives use_kv_events from the event-publishing flag."""
    monkeypatch.delenv("DYN_TRTLLM_PUBLISH_KV_EVENTS", raising=False)
    config = parse_args(["--publish-kv-events"])
    assert config.publish_kv_events is True
    assert config.publish_metrics is False
    assert config.use_kv_events is True

    config_off = parse_args(["--no-publish-kv-events"])
    assert config_off.publish_kv_events is False
    assert config_off.use_kv_events is False


def test_publish_metrics_is_independent_from_kv_events(monkeypatch):
    monkeypatch.delenv("DYN_TRTLLM_PUBLISH_KV_EVENTS", raising=False)
    monkeypatch.delenv("DYN_TRTLLM_PUBLISH_METRICS", raising=False)
    config = parse_args(["--publish-metrics"])
    assert config.publish_kv_events is False
    assert config.publish_metrics is True
    assert config.use_kv_events is False


def test_publish_per_request_metrics_is_a_separate_opt_in(monkeypatch):
    monkeypatch.delenv("DYN_TRTLLM_PUBLISH_METRICS", raising=False)
    monkeypatch.delenv("DYN_TRTLLM_PUBLISH_PER_REQUEST_METRICS", raising=False)
    assert parse_args(["--publish-metrics"]).publish_per_request_metrics is False
    config = parse_args(["--publish-metrics", "--publish-per-request-metrics"])
    assert config.publish_metrics is True
    assert config.publish_per_request_metrics is True


def test_publish_per_request_metrics_requires_publish_metrics(monkeypatch):
    monkeypatch.delenv("DYN_TRTLLM_PUBLISH_METRICS", raising=False)
    monkeypatch.delenv("DYN_TRTLLM_PUBLISH_PER_REQUEST_METRICS", raising=False)
    with pytest.raises(
        ValueError, match="--publish-per-request-metrics requires --publish-metrics"
    ):
        parse_args(["--publish-per-request-metrics"])


def test_deprecated_publish_events_flag_alias_maps_to_both_controls(
    monkeypatch, caplog
):
    """The deprecated combined flag enables both independent publishing paths."""
    monkeypatch.delenv("DYN_TRTLLM_PUBLISH_KV_EVENTS", raising=False)
    monkeypatch.delenv("DYN_TRTLLM_PUBLISH_METRICS", raising=False)
    monkeypatch.delenv("DYN_TRTLLM_PUBLISH_EVENTS_AND_METRICS", raising=False)
    with caplog.at_level("WARNING"), pytest.warns(
        DeprecationWarning, match="--publish-events-and-metrics is deprecated"
    ):
        config = parse_args(["--publish-events-and-metrics"])
    assert config.publish_kv_events is True
    assert config.publish_metrics is True
    assert config.use_kv_events is True
    assert any(
        "--publish-events-and-metrics is deprecated" in r.message
        for r in caplog.records
    )


def test_deprecated_publish_events_env_alias_maps_to_both_controls(monkeypatch, caplog):
    """The deprecated DYN_TRTLLM_PUBLISH_EVENTS_AND_METRICS env var must still
    map to the new env var AND surface its deprecation notice on the log
    stream."""
    # parse_args copies the deprecated env var into the new one via a direct
    # os.environ write. Swap in a throwaway copy so monkeypatch restores the real
    # environment on teardown and that write does not leak into later tests.
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.delenv("DYN_TRTLLM_PUBLISH_KV_EVENTS", raising=False)
    monkeypatch.delenv("DYN_TRTLLM_PUBLISH_METRICS", raising=False)
    monkeypatch.setenv("DYN_TRTLLM_PUBLISH_EVENTS_AND_METRICS", "true")
    with caplog.at_level("WARNING"), pytest.warns(
        DeprecationWarning, match="DYN_TRTLLM_PUBLISH_EVENTS_AND_METRICS is deprecated"
    ):
        config = parse_args([])
    assert config.publish_kv_events is True
    assert config.publish_metrics is True
    assert config.use_kv_events is True
    assert os.environ["DYN_TRTLLM_PUBLISH_KV_EVENTS"] == "true"
    assert os.environ["DYN_TRTLLM_PUBLISH_METRICS"] == "true"
    assert any(
        "DYN_TRTLLM_PUBLISH_EVENTS_AND_METRICS is deprecated" in r.message
        for r in caplog.records
    )


@pytest.mark.asyncio
async def test_init_llm_worker_rejects_invalid_kv_cache_config_override(monkeypatch):
    monkeypatch.delenv("DYN_TRTLLM_OVERRIDE_ENGINE_ARGS", raising=False)
    monkeypatch.delenv("DYN_TRTLLM_PUBLISH_KV_EVENTS", raising=False)
    config = parse_args(
        [
            "--model",
            "fake-model",
            "--publish-kv-events",
            "--override-engine-args",
            '{"kv_cache_config": []}',
        ]
    )

    with pytest.raises(
        TypeError, match="kv_cache_config must be a dict or KvCacheConfig, got list"
    ):
        await init_llm_worker(
            runtime=mock.MagicMock(),
            config=config,
            shutdown_event=asyncio.Event(),
        )


def test_config_rejects_removed_kvbm_connector(monkeypatch):
    """Removed KVBM configuration fails before a worker starts without its cache."""
    monkeypatch.delenv("DYN_CONNECTOR", raising=False)
    config_none = parse_args(["--connector", "none"])
    assert config_none.connector == ["none"]
    assert config_none.has_connector("none") is True
    assert config_none.has_connector("kvbm") is False

    with pytest.raises(ValueError, match="KVBM integration has been removed"):
        parse_args(["--connector", "kvbm"])

    monkeypatch.setenv("DYN_CONNECTOR", "kvbm")
    with pytest.raises(ValueError, match="KVBM integration has been removed"):
        parse_args([])


def test_config_multiple_connectors_fails(monkeypatch):
    """Config.validate fails if multiple connectors are provided."""
    monkeypatch.delenv("DYN_CONNECTOR", raising=False)
    with pytest.raises(
        ValueError,
        match="TRT-LLM supports at most one connector entry",
    ):
        parse_args(["--connector", "none", "none"])


def test_visual_gen_args_reaches_the_video_diffusion_config(monkeypatch):
    from dynamo.trtllm.configs.diffusion_config import DiffusionConfig

    monkeypatch.delenv("DYN_TRTLLM_VISUAL_GEN_ARGS", raising=False)
    argv = ["--model", "fake-model", "--modality", "video_diffusion"]
    assert parse_args(argv).visual_gen_args is None
    config = parse_args([*argv, "--visual-gen-args", "/recipes/visual_gen.yaml"])
    assert config.visual_gen_args == "/recipes/visual_gen.yaml"
    assert DiffusionConfig.from_config(config).visual_gen_args == (
        "/recipes/visual_gen.yaml"
    )


def test_visual_gen_args_requires_video_diffusion(monkeypatch):
    monkeypatch.delenv("DYN_TRTLLM_VISUAL_GEN_ARGS", raising=False)
    with pytest.raises(ValueError, match="--visual-gen-args requires --modality"):
        parse_args(
            [
                "--model",
                "fake-model",
                "--modality",
                "image_diffusion",
                "--visual-gen-args",
                "/recipes/visual_gen.yaml",
            ]
        )


_VIDEO_SIDECAR_ENV = (
    "DYN_TRTLLM_VISUAL_GEN_ARGS",
    "DYN_TRTLLM_VIDEO_SIDECAR_URL",
    "DYN_TRTLLM_VIDEO_SIDECAR_MEDIA_DIR",
    "DYN_TRTLLM_VIDEO_SIDECAR_POLL_MS",
    "DYN_TRTLLM_VIDEO_SIDECAR_SLOW_POLL_MS",
    "DYN_TRTLLM_VIDEO_SIDECAR_STATUS_WAIT_MS",
    "DYN_TRTLLM_VIDEO_SIDECAR_WATCH",
)


def test_video_sidecar_flags_reach_the_diffusion_config(monkeypatch):
    from dynamo.trtllm.configs.diffusion_config import DiffusionConfig

    for name in _VIDEO_SIDECAR_ENV:
        monkeypatch.delenv(name, raising=False)
    config = parse_args(
        [
            "--model",
            "fake-model",
            "--modality",
            "video_diffusion",
            "--trtllm-url",
            "http://127.0.0.1:30284",
            "--trtllm-media-dir",
            "/dev/shm/trtllm-media",
            "--sidecar-status-wait-ms",
            "20000",
            "--sidecar-watch",
        ]
    )
    diffusion = DiffusionConfig.from_config(config)
    assert diffusion.trtllm_url == "http://127.0.0.1:30284"
    assert diffusion.trtllm_media_dir == "/dev/shm/trtllm-media"
    assert diffusion.sidecar_status_wait_ms == 20000
    assert diffusion.sidecar_watch is True
    assert (diffusion.sidecar_poll_ms, diffusion.sidecar_slow_poll_ms) == (5, 50)


@pytest.mark.parametrize(
    "extra, message",
    [
        (["--sidecar-watch"], "--sidecar-watch needs --trtllm-media-dir"),
        (["--visual-gen-args", "/recipes/visual_gen.yaml"], "--visual-gen-args"),
        (["--sidecar-poll-ms", "0"], "must be at least 1"),
    ],
)
def test_video_sidecar_flag_checks(monkeypatch, extra, message):
    for name in _VIDEO_SIDECAR_ENV:
        monkeypatch.delenv(name, raising=False)
    argv = ["--model", "fake-model", "--modality", "video_diffusion"]
    with pytest.raises(ValueError, match=message):
        parse_args([*argv, "--trtllm-url", "http://127.0.0.1:30284", *extra])


def test_enable_multimodal_maps_to_multimodal_modality():
    config = parse_args(["--model", "fake-model", "--enable-multimodal"])

    assert config.enable_multimodal is True
    assert config.modality == Modality.MULTIMODAL


def test_modality_multimodal_alias_does_not_warn():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        config = parse_args(["--model", "fake-model", "--modality", "multimodal"])

    assert config.enable_multimodal is True
    assert config.modality == Modality.MULTIMODAL
    assert not [
        warning
        for warning in caught
        if issubclass(warning.category, DeprecationWarning)
    ]


def test_disaggregation_mode_accepts_canonical_agg():
    config = parse_args(["--model", "fake-model", "--disaggregation-mode", "agg"])

    assert config.disaggregation_mode == DisaggregationMode.AGGREGATED
    assert config.component == "backend"


def test_disaggregation_mode_accepts_pd_alias():
    config = parse_args(["--model", "fake-model", "--disaggregation-mode", "pd"])

    assert config.disaggregation_mode == DisaggregationMode.AGGREGATED
    assert config.component == "backend"


def test_removed_disaggregation_mode_legacy_aggregated_value_is_rejected():
    with pytest.raises(SystemExit):
        parse_args(
            ["--model", "fake-model", "--disaggregation-mode", "prefill_and_decode"]
        )


def test_removed_disaggregation_mode_legacy_env_value_is_rejected(monkeypatch):
    monkeypatch.setenv("DYN_TRTLLM_DISAGGREGATION_MODE", "prefill_and_decode")

    with pytest.raises(ValueError, match="no longer supported"):
        parse_args(["--model", "fake-model"])


def test_conversation_affinity_cli_flag(monkeypatch):
    """--conversation-affinity sets conversation_affinity=True in Config."""
    monkeypatch.delenv("DYN_ENGINE_CONV_AFFINITY", raising=False)
    config = parse_args(["--model", "fake-model", "--conversation-affinity"])
    assert config.conversation_affinity is True


def test_conversation_affinity_env_var(monkeypatch):
    """DYN_ENGINE_CONV_AFFINITY=true is read and sets conversation_affinity=True."""
    monkeypatch.setenv("DYN_ENGINE_CONV_AFFINITY", "true")
    config = parse_args(["--model", "fake-model"])
    assert config.conversation_affinity is True


def test_conversation_affinity_defaults_false(monkeypatch):
    """conversation_affinity defaults to False when neither flag nor env var is set."""
    monkeypatch.delenv("DYN_ENGINE_CONV_AFFINITY", raising=False)
    config = parse_args(["--model", "fake-model"])
    assert config.conversation_affinity is False


def test_conversation_affinity_dp_rank_source_cli_flag(monkeypatch):
    """The initial affinity placement owner can be selected on the CLI."""
    monkeypatch.delenv(
        "DYN_ENGINE_CONV_AFFINITY_DP_RANK_SOURCE",
        raising=False,
    )
    config = parse_args(
        [
            "--model",
            "fake-model",
            "--conversation-affinity-dp-rank-source",
            "dynamo",
        ]
    )
    assert config.conversation_affinity_dp_rank_source == "dynamo"


def test_conversation_affinity_dp_rank_source_env_var(monkeypatch):
    """DYN_ENGINE_CONV_AFFINITY_DP_RANK_SOURCE selects initial placement."""
    monkeypatch.setenv("DYN_ENGINE_CONV_AFFINITY_DP_RANK_SOURCE", "dynamo")
    config = parse_args(["--model", "fake-model"])
    assert config.conversation_affinity_dp_rank_source == "dynamo"


def test_conversation_affinity_dp_rank_source_defaults_engine(monkeypatch):
    """TRT-LLM keeps ownership of first-turn placement by default."""
    monkeypatch.delenv(
        "DYN_ENGINE_CONV_AFFINITY_DP_RANK_SOURCE",
        raising=False,
    )
    config = parse_args(["--model", "fake-model"])
    assert config.conversation_affinity_dp_rank_source == "engine"


def test_enable_multimodal_rejects_diffusion_modality():
    with pytest.raises(ValueError, match="--enable-multimodal cannot be combined"):
        parse_args(
            [
                "--model",
                "fake-model",
                "--enable-multimodal",
                "--modality",
                "video_diffusion",
            ]
        )


# ---- Tests for trtllm_utils.deep_update ----


def test_deep_update_nested_merge():
    """deep_update merges nested dicts without removing existing keys."""
    target = {"a": 1, "b": {"x": 10, "y": 20}}
    source = {"b": {"y": 21, "z": 30}}
    deep_update(target, source)
    assert target == {"a": 1, "b": {"x": 10, "y": 21, "z": 30}}


def test_deep_update_overwrites_scalar_with_value():
    """deep_update overwrites a key with a non-dict value."""
    target = {"a": 1, "b": {"x": 10}}
    source = {"a": 2, "b": 99}
    deep_update(target, source)
    assert target == {"a": 2, "b": 99}


def test_deep_update_empty_source_unchanged():
    """deep_update with empty source leaves target unchanged."""
    target = {"a": 1, "b": {"x": 10}}
    deep_update(target, {})
    assert target == {"a": 1, "b": {"x": 10}}


def test_deep_update_adds_new_keys():
    """deep_update adds new keys from source that are not in target."""
    target = {"a": 1}
    source = {"b": 2, "c": {"nested": 3}}
    deep_update(target, source)
    assert target == {"a": 1, "b": 2, "c": {"nested": 3}}


# ---- Tests for trtllm_utils.warn_override_collisions ----


def test_warn_override_collisions_logs_replaced_scalar(caplog):
    """A scalar override that changes an existing value emits a warning."""
    target = {"max_seq_len": 1024}
    source = {"max_seq_len": 2048}
    with caplog.at_level("WARNING"):
        warn_override_collisions(target, source)
    assert any(
        "max_seq_len" in r.message and "1024" in r.message and "2048" in r.message
        for r in caplog.records
    )


def test_warn_override_collisions_recurses_into_nested_dicts(caplog):
    """Nested-dict overrides report the full dotted path."""
    target = {"kv_cache_config": {"max_tokens": 1000, "free_gpu_memory_fraction": 0.85}}
    source = {"kv_cache_config": {"max_tokens": 2592}}
    with caplog.at_level("WARNING"):
        warn_override_collisions(target, source)
    assert any("kv_cache_config.max_tokens" in r.message for r in caplog.records)
    # free_gpu_memory_fraction wasn't in source — should not warn.
    assert not any("free_gpu_memory_fraction" in r.message for r in caplog.records)


def test_warn_override_collisions_skips_new_keys(caplog):
    """Keys not present in target are additions, not collisions — no warning."""
    target = {"max_seq_len": 1024}
    source = {"max_batch_size": 32}
    with caplog.at_level("WARNING"):
        warn_override_collisions(target, source)
    assert caplog.records == []


def test_warn_override_collisions_skips_identical_values(caplog):
    """Override with the same value as target is a no-op — no warning."""
    target = {"max_seq_len": 1024}
    source = {"max_seq_len": 1024}
    with caplog.at_level("WARNING"):
        warn_override_collisions(target, source)
    assert caplog.records == []


# ---- Tests for engine_args resolution with extra/override engine args ----


class EngineArgsCaptured(Exception):
    """Raised by mocked get_llm_engine to capture engine_args and stop execution."""

    def __init__(self, engine_args):
        self.engine_args = engine_args


def _mock_get_llm_engine(engine_args, *args, **kwargs):
    """Mock for get_llm_engine that captures engine_args and short-circuits."""
    raise EngineArgsCaptured(engine_args)


def _sampling_params_recorder():
    """Return a list and a SamplingParams side effect that appends to it."""
    recorded = []

    def _record(*args, **kwargs):
        params = SamplingParams(*args, **kwargs)
        recorded.append(params)
        return params

    return recorded, _record


def test_resolve_streaming_kv_events_config_uses_nested_kv_cache_config():
    resolved = _resolve_streaming_kv_events_config(
        {
            "kv_cache_config": {
                "kv_events_config": {
                    "enable_kv_cache_events": True,
                    "publisher": "zmq",
                    "endpoint": "tcp://*:6000",
                    "topic": "kv-events",
                }
            }
        }
    )

    assert resolved == {
        "enable_kv_cache_events": True,
        "publisher": "zmq",
        "endpoint": "tcp://*:6000",
        "topic": "kv-events",
    }


@pytest.mark.parametrize(
    ("cli_args", "fpm_port_env", "expected"),
    [
        ([], None, False),
        (["--fpm-trace"], None, True),
        ([], "20380", True),
        (["--publish-kv-events"], None, False),
        (["--publish-metrics"], None, True),
        (["--publish-kv-events", "--publish-metrics"], None, True),
    ],
)
def test_config_publish_forward_pass_metrics_opt_in(
    monkeypatch, cli_args, fpm_port_env, expected
):
    """The Planner's forward-pass metrics follow the opt-in shared with vLLM
    and SGLang, plus --publish-metrics, which already pays for the iteration
    statistics both read. --publish-kv-events alone never enables them."""
    monkeypatch.delenv("DYN_FORWARDPASS_METRIC_PORT", raising=False)
    # Config.validate writes DYN_FPM_TRACE back; setenv restores it on teardown.
    monkeypatch.setenv("DYN_FPM_TRACE", "0")
    if fpm_port_env is not None:
        monkeypatch.setenv("DYN_FORWARDPASS_METRIC_PORT", fpm_port_env)

    config = parse_args(["--model", "fake-model", *cli_args])

    assert config.publish_forward_pass_metrics is expected


@pytest.mark.parametrize(
    (
        "publish_flags",
        "fpm_port_env",
        "expected_iter_perf_stats",
        "expected_request_perf_metrics",
    ),
    [
        (["--publish-kv-events"], None, False, False),
        (["--publish-metrics"], None, True, False),
        (["--publish-metrics", "--publish-per-request-metrics"], None, True, True),
        (["--fpm-trace"], None, True, False),
        ([], "20380", True, False),
        ([], None, False, False),
        (["--publish-kv-events", "--publish-metrics"], None, True, False),
        (["--publish-events-and-metrics"], None, True, False),
    ],
)
@pytest.mark.asyncio
async def test_init_llm_worker_engine_args_without_overrides(
    monkeypatch,
    publish_flags,
    fpm_port_env,
    expected_iter_perf_stats,
    expected_request_perf_metrics,
):
    """Iteration stats follow --publish-metrics and the forward-pass metrics
    opt-in, never --publish-kv-events alone. Per-request perf metrics follow
    only --publish-per-request-metrics, and the engine-level return_perf_metrics
    default stays off regardless."""
    monkeypatch.delenv("DYN_TRTLLM_MAX_NUM_TOKENS", raising=False)
    monkeypatch.delenv("DYN_TRTLLM_MAX_BATCH_SIZE", raising=False)
    monkeypatch.delenv("DYN_TRTLLM_EXTRA_ENGINE_ARGS", raising=False)
    monkeypatch.delenv("DYN_TRTLLM_OVERRIDE_ENGINE_ARGS", raising=False)
    monkeypatch.delenv("DYN_TRTLLM_PUBLISH_KV_EVENTS", raising=False)
    monkeypatch.delenv("DYN_TRTLLM_PUBLISH_METRICS", raising=False)
    monkeypatch.delenv("DYN_TRTLLM_PUBLISH_PER_REQUEST_METRICS", raising=False)
    monkeypatch.delenv("DYN_TRTLLM_PUBLISH_EVENTS_AND_METRICS", raising=False)
    monkeypatch.delenv("DYN_FORWARDPASS_METRIC_PORT", raising=False)
    monkeypatch.setenv("DYN_FPM_TRACE", "0")
    if fpm_port_env is not None:
        monkeypatch.setenv("DYN_FORWARDPASS_METRIC_PORT", fpm_port_env)

    sampling_params, _record_sampling_params = _sampling_params_recorder()

    if publish_flags == ["--publish-events-and-metrics"]:
        with pytest.warns(
            DeprecationWarning, match="--publish-events-and-metrics is deprecated"
        ):
            config = parse_args(["--model", "fake-model", *publish_flags])
    else:
        config = parse_args(["--model", "fake-model", *publish_flags])

    with (
        mock.patch("dynamo.trtllm.workers.llm_worker.tokenizer_factory"),
        mock.patch("dynamo.trtllm.workers.llm_worker.nixl_connect.Connector"),
        mock.patch("dynamo.trtllm.workers.llm_worker.dump_config"),
        mock.patch("dynamo.trtllm.workers.llm_worker.LLMBackendMetrics"),
        mock.patch(
            "dynamo.trtllm.workers.llm_worker.get_llm_engine",
            side_effect=_mock_get_llm_engine,
        ),
        mock.patch(
            "dynamo.trtllm.workers.llm_worker.SamplingParams",
            side_effect=_record_sampling_params,
        ),
    ):
        with pytest.raises(EngineArgsCaptured) as exc_info:
            await init_llm_worker(
                runtime=mock.MagicMock(),
                config=config,
                shutdown_event=asyncio.Event(),
            )

        engine_args = exc_info.value.engine_args
        assert engine_args["max_num_tokens"] == config.max_num_tokens
        assert engine_args["max_batch_size"] == config.max_batch_size
        assert engine_args["return_perf_metrics"] is False
        assert engine_args["enable_iter_perf_stats"] is expected_iter_perf_stats
        assert engine_args["kv_connector_config"] is None
        assert len(sampling_params) == 1
        assert sampling_params[0].return_perf_metrics is expected_request_perf_metrics


@pytest.mark.asyncio
async def test_init_llm_worker_engine_args_with_extra_engine_args(
    tmp_path, monkeypatch
):
    """--extra-engine-args YAML overrides are reflected in engine_args and MDC-visible config."""
    monkeypatch.delenv("DYN_TRTLLM_MAX_NUM_TOKENS", raising=False)
    monkeypatch.delenv("DYN_TRTLLM_MAX_BATCH_SIZE", raising=False)
    monkeypatch.delenv("DYN_TRTLLM_MAX_SEQ_LEN", raising=False)

    yaml_file = tmp_path / "engine_config.yaml"
    yaml_file.write_text(
        "max_seq_len: 32768\nmax_num_tokens: 32768\nmax_batch_size: 512\n"
    )

    config = parse_args(
        [
            "--model",
            "fake-model",
            "--max-seq-len",
            "131072",
            "--extra-engine-args",
            str(yaml_file),
        ]
    )
    # CLI config should NOT reflect the YAML values
    assert config.max_seq_len != 32768
    assert config.max_num_tokens != 32768
    assert config.max_batch_size != 512

    with (
        mock.patch("dynamo.trtllm.workers.llm_worker.tokenizer_factory"),
        mock.patch("dynamo.trtllm.workers.llm_worker.nixl_connect.Connector"),
        mock.patch("dynamo.trtllm.workers.llm_worker.dump_config"),
        mock.patch("dynamo.trtllm.workers.llm_worker.LLMBackendMetrics"),
        mock.patch(
            "dynamo.trtllm.workers.llm_worker.get_llm_engine",
            side_effect=_mock_get_llm_engine,
        ),
    ):
        with pytest.raises(EngineArgsCaptured) as exc_info:
            await init_llm_worker(
                runtime=mock.MagicMock(),
                config=config,
                shutdown_event=asyncio.Event(),
            )

        engine_args = exc_info.value.engine_args
        assert engine_args["max_seq_len"] == 32768, (
            f"Expected max_seq_len=32768 from YAML override, "
            f"got {engine_args['max_seq_len']}"
        )
        assert engine_args["max_num_tokens"] == 32768, (
            f"Expected max_num_tokens=32768 from YAML override, "
            f"got {engine_args['max_num_tokens']}"
        )
        assert engine_args["max_batch_size"] == 512, (
            f"Expected max_batch_size=512 from YAML override, "
            f"got {engine_args['max_batch_size']}"
        )
        # MDC registration reads config.max_seq_len, so keep it in sync with
        # the final engine args.
        assert config.max_seq_len == 32768
        assert config.max_num_tokens == 32768
        assert config.max_batch_size == 512


@pytest.mark.core
@pytest.mark.asyncio
async def test_publish_events_does_not_materialize_unset_kv_cache_defaults(monkeypatch):
    """Event setup must not turn an omitted TRT-LLM field into an override."""
    monkeypatch.delenv("DYN_TRTLLM_PUBLISH_KV_EVENTS", raising=False)
    # Keep extra_engine_args unset so kv_cache_config reaches event setup as the
    # typed model whose serialization caused this regression.
    config = parse_args(["--model", "fake-model", "--publish-kv-events"])

    with (
        mock.patch("dynamo.trtllm.workers.llm_worker.tokenizer_factory"),
        mock.patch("dynamo.trtllm.workers.llm_worker.nixl_connect.Connector"),
        mock.patch("dynamo.trtllm.workers.llm_worker.dump_config"),
        mock.patch("dynamo.trtllm.workers.llm_worker.LLMBackendMetrics"),
        mock.patch(
            "dynamo.trtllm.workers.llm_worker.get_llm_engine",
            side_effect=_mock_get_llm_engine,
        ),
    ):
        with pytest.raises(EngineArgsCaptured) as exc_info:
            await init_llm_worker(
                runtime=mock.MagicMock(),
                config=config,
                shutdown_event=asyncio.Event(),
            )

    kv_cache_config = exc_info.value.engine_args["kv_cache_config"]
    assert (
        kv_cache_config["free_gpu_memory_fraction"] == config.free_gpu_memory_fraction
    )
    assert kv_cache_config["event_buffer_max_size"] > 0
    # Text workers keep TRT-LLM's KV cache manager default.
    assert "use_kv_cache_manager_v2" not in kv_cache_config
    assert "enable_swa_scratch_reuse" not in kv_cache_config


@pytest.mark.core
@pytest.mark.asyncio
async def test_kv_cache_config_override_merges_into_yaml(monkeypatch, tmp_path):
    monkeypatch.delenv("DYN_TRTLLM_PUBLISH_KV_EVENTS", raising=False)
    yaml_file = tmp_path / "engine_config.yaml"
    yaml_file.write_text(
        "kv_cache_config:\n  free_gpu_memory_fraction: 0.5\n  event_buffer_max_size: 64\n"
    )
    config = parse_args(
        [
            "--model",
            "fake-model",
            "--publish-kv-events",
            "--extra-engine-args",
            str(yaml_file),
            "--override-engine-args",
            '{"kv_cache_config": {"use_kv_cache_manager_v2": true}}',
        ]
    )

    with (
        mock.patch("dynamo.trtllm.workers.llm_worker.tokenizer_factory"),
        mock.patch("dynamo.trtllm.workers.llm_worker.nixl_connect.Connector"),
        mock.patch("dynamo.trtllm.workers.llm_worker.dump_config"),
        mock.patch("dynamo.trtllm.workers.llm_worker.LLMBackendMetrics"),
        mock.patch(
            "dynamo.trtllm.workers.llm_worker.get_llm_engine",
            side_effect=_mock_get_llm_engine,
        ),
    ):
        with pytest.raises(EngineArgsCaptured) as exc_info:
            await init_llm_worker(
                runtime=mock.MagicMock(),
                config=config,
                shutdown_event=asyncio.Event(),
            )

    kv_cache_config = exc_info.value.engine_args["kv_cache_config"]
    assert kv_cache_config["use_kv_cache_manager_v2"] is True
    assert kv_cache_config["free_gpu_memory_fraction"] == 0.5
    assert kv_cache_config["event_buffer_max_size"] == 64


def _kv_engine_args(kv_cache_config=None, cache_transceiver_config=None, sleep=False):
    engine_args = {
        "kv_cache_config": {} if kv_cache_config is None else kv_cache_config
    }
    if cache_transceiver_config is not None:
        engine_args["cache_transceiver_config"] = cache_transceiver_config
    if sleep:
        engine_args["sleep_config"] = object()
    return engine_args


def _modality_config(modality):
    return mock.MagicMock(modality=modality)


_POLLING = KvEventPublicationMode.POLLING
_NO_EVENTS = KvEventPublicationMode.DISABLED


@pytest.mark.parametrize(
    "cache_transceiver_config, expected",
    [
        (None, None),
        ({}, None),
        ({"backend": None}, None),
        ({"backend": "DEFAULT"}, "PYTHON"),
        ({"backend": "NIXL", "transceiver_runtime": "PYTHON"}, "PYTHON"),
        ({"backend": "UCX", "transceiver_runtime": "CPP"}, "CPP"),
        ({"backend": "NIXL", "transceiver_runtime": None}, "CPP"),
        ({"backend": "NIXL", "transceiver_runtime": "auto"}, "auto"),
    ],
)
def test_cache_transceiver_runtime(cache_transceiver_config, expected):
    engine_args = _kv_engine_args(cache_transceiver_config=cache_transceiver_config)
    assert _cache_transceiver_runtime(engine_args) == expected


@pytest.mark.parametrize("modality", [Modality.TEXT, Modality.MULTIMODAL])
def test_configure_kv_cache_manager_leaves_python_transceiver_pairs_alone(modality):
    engine_args = _kv_engine_args(cache_transceiver_config={"backend": "NIXL"})
    _configure_kv_cache_manager(engine_args, _modality_config(modality), _NO_EVENTS)
    assert engine_args["kv_cache_config"] == {}
    assert engine_args["cache_transceiver_config"] == {"backend": "NIXL"}


def test_configure_kv_cache_manager_text_events_keep_default():
    engine_args = _kv_engine_args(cache_transceiver_config={"backend": "NIXL"})
    _configure_kv_cache_manager(engine_args, _modality_config(Modality.TEXT), _POLLING)
    assert engine_args["kv_cache_config"] == {}


@pytest.mark.parametrize("runtime", ["CPP", None])
def test_configure_kv_cache_manager_follows_cpp_runtime(runtime):
    transceiver = {"backend": "UCX", "transceiver_runtime": runtime}
    engine_args = _kv_engine_args(cache_transceiver_config=transceiver)
    _configure_kv_cache_manager(engine_args, _modality_config(Modality.TEXT), _POLLING)
    assert engine_args["kv_cache_config"] == {"use_kv_cache_manager_v2": False}
    assert engine_args["cache_transceiver_config"] == transceiver


def test_configure_kv_cache_manager_reads_unset_from_typed_config():
    kv_cache_config = KvCacheConfig(free_gpu_memory_fraction=0.5)
    engine_args = _kv_engine_args(
        kv_cache_config=kv_cache_config,
        cache_transceiver_config={"backend": "UCX", "transceiver_runtime": "CPP"},
    )
    _configure_kv_cache_manager(engine_args, _modality_config(Modality.TEXT), _POLLING)
    assert kv_cache_config.use_kv_cache_manager_v2 is False


def test_configure_kv_cache_manager_keeps_explicit_v2_with_cpp():
    # TRT-LLM rejects this pair with its own error; Dynamo does not rewrite it.
    engine_args = _kv_engine_args(
        kv_cache_config={"use_kv_cache_manager_v2": True},
        cache_transceiver_config={"backend": "UCX", "transceiver_runtime": "CPP"},
    )
    _configure_kv_cache_manager(engine_args, _modality_config(Modality.TEXT), _POLLING)
    assert engine_args["kv_cache_config"] == {"use_kv_cache_manager_v2": True}


def test_configure_kv_cache_manager_multimodal_events_use_v1():
    engine_args = _kv_engine_args()
    _configure_kv_cache_manager(
        engine_args, _modality_config(Modality.MULTIMODAL), _POLLING
    )
    assert engine_args["kv_cache_config"] == {"use_kv_cache_manager_v2": False}


@pytest.mark.parametrize("explicit_v2", [True, "auto"])
def test_configure_kv_cache_manager_multimodal_events_reject_v2(explicit_v2):
    engine_args = _kv_engine_args(
        kv_cache_config={"use_kv_cache_manager_v2": explicit_v2}
    )
    with pytest.raises(ValueError, match="multimodal workers"):
        _configure_kv_cache_manager(
            engine_args, _modality_config(Modality.MULTIMODAL), _POLLING
        )


@pytest.mark.parametrize(
    "modality, mode, sleep",
    [
        (Modality.MULTIMODAL, _POLLING, False),
        (Modality.TEXT, _NO_EVENTS, True),
    ],
    ids=["multimodal-events", "sleep"],
)
@pytest.mark.parametrize(
    "transceiver",
    [
        {"backend": "DEFAULT"},
        {"backend": "NIXL", "transceiver_runtime": "PYTHON"},
        {"backend": "NIXL", "transceiver_runtime": "auto"},
    ],
    ids=["default-runtime", "python", "auto"],
)
def test_configure_kv_cache_manager_v1_requires_cpp_transceiver(
    modality, mode, sleep, transceiver
):
    engine_args = _kv_engine_args(cache_transceiver_config=transceiver, sleep=sleep)
    with pytest.raises(ValueError, match="both the prefill and the decode worker"):
        _configure_kv_cache_manager(engine_args, _modality_config(modality), mode)
    assert engine_args["cache_transceiver_config"] == transceiver


@pytest.mark.parametrize(
    "modality, mode, sleep",
    [
        (Modality.MULTIMODAL, _POLLING, False),
        (Modality.TEXT, _NO_EVENTS, True),
    ],
    ids=["multimodal-events", "sleep"],
)
@pytest.mark.parametrize("runtime", ["CPP", None])
def test_configure_kv_cache_manager_v1_accepts_cpp_transceiver(
    modality, mode, sleep, runtime
):
    transceiver = {"backend": "UCX", "transceiver_runtime": runtime}
    engine_args = _kv_engine_args(cache_transceiver_config=transceiver, sleep=sleep)
    _configure_kv_cache_manager(engine_args, _modality_config(modality), mode)
    assert engine_args["kv_cache_config"] == {"use_kv_cache_manager_v2": False}
    assert engine_args["cache_transceiver_config"] == transceiver


def test_configure_kv_cache_manager_sleep_without_transceiver():
    # TRT-LLM selects KV cache manager v1 itself when sleep_config is set.
    engine_args = _kv_engine_args(sleep=True)
    _configure_kv_cache_manager(
        engine_args, _modality_config(Modality.TEXT), _NO_EVENTS
    )
    assert engine_args["kv_cache_config"] == {}


class MultimodalProcessorInstantiated(Exception):
    """Custom exception for testing MultimodalRequestProcessor."""


@pytest.mark.asyncio
async def test_init_llm_worker_creates_multimodal_processor():
    config = parse_args(["--model", "fake-model", "--modality", "multimodal"])
    assert config.modality == Modality.MULTIMODAL

    # Mock everything init_llm_worker touches before MultimodalRequestProcessor.
    with (
        mock.patch("dynamo.trtllm.workers.llm_worker.tokenizer_factory"),
        mock.patch(
            "dynamo.trtllm.workers.llm_worker.AutoConfig.from_pretrained",
        ),
        mock.patch(
            "dynamo.trtllm.workers.llm_worker.MultimodalRequestProcessor",
            side_effect=MultimodalProcessorInstantiated,
        ),
    ):
        with pytest.raises(MultimodalProcessorInstantiated):
            await init_llm_worker(
                runtime=mock.MagicMock(),
                config=config,
                shutdown_event=asyncio.Event(),
            )


@pytest.mark.parametrize(
    "cli_args",
    [
        [],
        ["--modality", "multimodal"],
        ["--modality", "multimodal", "--disaggregation-mode", "prefill"],
        ["--modality", "multimodal", "--disaggregation-mode", "decode"],
    ],
    ids=["text", "multimodal", "multimodal-prefill", "multimodal-decode"],
)
@pytest.mark.core
@pytest.mark.asyncio
async def test_init_llm_worker_turns_off_engine_detokenize(cli_args):
    """Workers return token ids and the frontend detokenizes them, so the
    engine must not also build output text, for text or multimodal requests."""
    config = parse_args(["--model", "fake-model", *cli_args])
    sampling_params, _record_sampling_params = _sampling_params_recorder()

    with (
        mock.patch("dynamo.trtllm.workers.llm_worker.tokenizer_factory"),
        mock.patch("dynamo.trtllm.workers.llm_worker.AutoConfig.from_pretrained"),
        mock.patch("dynamo.trtllm.workers.llm_worker.MultimodalRequestProcessor"),
        mock.patch("dynamo.trtllm.workers.llm_worker.dump_config"),
        mock.patch("dynamo.trtllm.workers.llm_worker.LLMBackendMetrics"),
        mock.patch(
            "dynamo.trtllm.workers.llm_worker.get_llm_engine",
            side_effect=_mock_get_llm_engine,
        ),
        mock.patch(
            "dynamo.trtllm.workers.llm_worker.SamplingParams",
            side_effect=_record_sampling_params,
        ),
    ):
        with pytest.raises(EngineArgsCaptured):
            await init_llm_worker(
                runtime=mock.MagicMock(),
                config=config,
                shutdown_event=asyncio.Event(),
            )

    assert len(sampling_params) == 1
    assert sampling_params[0].detokenize is False


# ---- Tests for _strip_postprocess_workers ----


@pytest.mark.core
def test_strip_postprocess_workers_handles_quoted_string_value(caplog):
    """Quoted YAML/JSON string values (e.g. "8") warn and are removed without TypeError."""
    engine_args = {"num_postprocess_workers": "8", "max_batch_size": 128}
    with caplog.at_level("WARNING"):
        _strip_postprocess_workers(engine_args)
    assert "num_postprocess_workers" not in engine_args
    assert any("num_postprocess_workers" in r.message for r in caplog.records)


@pytest.mark.core
@pytest.mark.asyncio
async def test_init_llm_worker_strips_num_postprocess_workers_from_extra_engine_args(
    tmp_path, monkeypatch, caplog
):
    """num_postprocess_workers in an extra-engine-args YAML is stripped with a warning."""
    monkeypatch.delenv("DYN_TRTLLM_MAX_NUM_TOKENS", raising=False)
    monkeypatch.delenv("DYN_TRTLLM_MAX_BATCH_SIZE", raising=False)
    monkeypatch.delenv("DYN_TRTLLM_MAX_SEQ_LEN", raising=False)

    yaml_file = tmp_path / "engine_config.yaml"
    yaml_file.write_text("max_batch_size: 64\nnum_postprocess_workers: 4\n")

    config = parse_args(
        ["--model", "fake-model", "--extra-engine-args", str(yaml_file)]
    )

    with (
        caplog.at_level("WARNING"),
        mock.patch("dynamo.trtllm.workers.llm_worker.tokenizer_factory"),
        mock.patch("dynamo.trtllm.workers.llm_worker.nixl_connect.Connector"),
        mock.patch("dynamo.trtllm.workers.llm_worker.dump_config"),
        mock.patch("dynamo.trtllm.workers.llm_worker.LLMBackendMetrics"),
        mock.patch(
            "dynamo.trtllm.workers.llm_worker.get_llm_engine",
            side_effect=_mock_get_llm_engine,
        ),
    ):
        with pytest.raises(EngineArgsCaptured) as exc_info:
            await init_llm_worker(
                runtime=mock.MagicMock(),
                config=config,
                shutdown_event=asyncio.Event(),
            )

    engine_args = exc_info.value.engine_args
    assert "num_postprocess_workers" not in engine_args
    assert any("num_postprocess_workers=4" in r.message for r in caplog.records)
