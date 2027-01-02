# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for vLLM backend components."""

import ast
import importlib
import inspect
import json
import logging
import os
import re
import socket
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
import torch
from vllm.config import KVTransferConfig, VllmConfig
from vllm.v1.engine.exceptions import EngineGenerateError

import dynamo.llm as dynamo_llm
from dynamo.llm.exceptions import HttpError, InvalidArgument
from dynamo.vllm import decision_execution as decisions
from dynamo.vllm import envs, errors
from dynamo.vllm import handlers as vllm_handlers
from dynamo.vllm.args import (
    _connector_to_kv_transfer_json,
    _is_routable,
    _reject_dynamo_connector,
    _uses_nixl_connector,
    configure_rl_logprobs_mode,
    ensure_side_channel_host,
    get_host_ip,
    parse_args,
    update_engine_config_with_dynamo,
)
from dynamo.vllm.benchmark_additional_config import (
    BenchmarkAdditionalConfig,
    get_benchmark_config,
)
from dynamo.vllm.constants import DisaggregationMode
from dynamo.vllm.handlers import _build_vllm_kv_hints, _translate_vllm_client_errors
from dynamo.vllm.headless import build_headless_namespace
from dynamo.vllm.state_agent import StateAgentSettings, state_agent_settings
from dynamo.vllm.tests.conftest import make_cli_args_fixture

# Get path relative to this test file
REPO_ROOT = Path(__file__).resolve().parents[5]
TEST_DIR = REPO_ROOT / "tests"
# Now construct the full path to the shared test fixture
JINJA_TEMPLATE_PATH = str(
    REPO_ROOT / "tests" / "serve" / "fixtures" / "custom_template.jinja"
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.vllm,
    pytest.mark.core,
    pytest.mark.gpu_0,
    # Building the vLLM argument parser resolves a device; on an accelerator-less
    # host that raises unless a platform is pinned first.
    pytest.mark.usefixtures("vllm_cpu_platform_when_no_accelerator"),
    pytest.mark.xpu_1,
    pytest.mark.profiled_vram_gib(0),
    pytest.mark.timeout(180),  # 0-GiB unit tests, floor 180s
    pytest.mark.pre_merge,
]

# Create vLLM-specific CLI args fixture
# This will use monkeypatch to write to argv
mock_vllm_cli = make_cli_args_fixture("dynamo.vllm")


def _load_vllm_main() -> ModuleType:
    """Load the entrypoint only in tests that need it.

    The lightweight pre-commit collection environment intentionally omits
    uvloop, which ``dynamo.vllm.main`` imports at module scope. Eagerly loading
    it here would prevent collection of every otherwise dependency-light test
    in this module.
    """
    return importlib.import_module("dynamo.vllm.main")


def _load_vllm_run_headless():
    """Load vLLM's ``run_headless()``; its module imports uvloop at module
    scope, like ``dynamo.vllm.main``."""
    return importlib.import_module("vllm.entrypoints.cli.serve").run_headless


@pytest.mark.parametrize(
    "configured", ["not-json", "{}", "[[1, 0, 1]]", "[[1, 8, 2], [1, 8, 2]]"]
)
def test_invalid_artifact_router_profile_fails_startup(configured):
    handlers = importlib.import_module("dynamo.vllm.handlers")
    with pytest.raises(ValueError, match="DYNAMO_ARTIFACT_ROUTER_PROFILE"):
        handlers._configured_artifact_router_profile(configured)


def test_artifact_router_profile_is_validated_once():
    handlers = importlib.import_module("dynamo.vllm.handlers")
    assert handlers._configured_artifact_router_profile("[[3, 8, 2]]") == ((3, 8, 2),)


@pytest.mark.parametrize(
    "enable_lora, model_type, expected",
    [
        (True, dynamo_llm.ModelType.Prefill, 3),
        (True, dynamo_llm.ModelType.Chat, 3),
        (True, dynamo_llm.ModelType.Embedding, None),
        (
            True,
            dynamo_llm.ModelType.Classify | dynamo_llm.ModelType.Pooling,
            None,
        ),
        (False, dynamo_llm.ModelType.Prefill, None),
    ],
)
def test_base_model_lora_capacity(enable_lora, model_type, expected):
    config = SimpleNamespace(
        engine_args=SimpleNamespace(enable_lora=enable_lora, max_loras=3)
    )

    assert _load_vllm_main()._base_model_lora_capacity(config, model_type) == expected


def test_kv_event_block_size_prefers_cached_main_attention_value():
    """LoRA MDC registration relies on this: the cached main-attention block
    size (configured at engine setup) wins over cache_config.block_size, so
    adapter cards carry the same block size as the base-model card on
    hybrid-attention models where vLLM inflates the attention block size."""
    from dynamo.vllm.cache_info import (
        DYNAMO_KV_EVENT_BLOCK_SIZE_KEY,
        get_configured_kv_event_block_size,
    )

    vllm_config = SimpleNamespace(
        additional_config={DYNAMO_KV_EVENT_BLOCK_SIZE_KEY: 1056},
        cache_config=SimpleNamespace(block_size=16),
    )
    assert get_configured_kv_event_block_size(vllm_config) == 1056


def test_kv_event_block_size_falls_back_to_cache_config():
    from dynamo.vllm.cache_info import get_configured_kv_event_block_size

    vllm_config = SimpleNamespace(
        additional_config=None,
        cache_config=SimpleNamespace(block_size=16),
    )
    assert get_configured_kv_event_block_size(vllm_config) == 16


@pytest.mark.parametrize(
    ("scheduling_options", "expected_budget"),
    [
        ({}, 256),
        ({"max_num_scheduled_tokens": None}, 256),
        ({"max_num_scheduled_tokens": 64}, 64),
        ({"max_num_scheduled_tokens": 256}, 256),
        ({"max_num_scheduled_tokens": 512}, 256),
    ],
    ids=["missing", "none", "smaller", "equal", "larger"],
)
def test_get_engine_cache_info_publishes_effective_token_budget(
    scheduling_options, expected_budget
):
    engine = SimpleNamespace(
        vllm_config=SimpleNamespace(
            additional_config=None,
            cache_config=SimpleNamespace(num_gpu_blocks=16, block_size=16),
            scheduler_config=SimpleNamespace(
                max_num_seqs=128,
                max_num_batched_tokens=256,
                **scheduling_options,
            ),
        )
    )

    info = _load_vllm_main().get_engine_cache_info(engine)

    assert info["max_num_batched_tokens"] == expected_budget
    assert info["max_num_seqs"] == 128


def test_custom_jinja_template_invalid_path(mock_vllm_cli):
    """Test that invalid file path raises FileNotFoundError."""
    invalid_path = "/nonexistent/path/to/template.jinja"

    mock_vllm_cli("--model", "Qwen/Qwen3-0.6B", "--custom-jinja-template", invalid_path)

    with pytest.raises(
        FileNotFoundError,
        match=re.escape(f"Custom Jinja template file not found: {invalid_path}"),
    ):
        parse_args()


def test_custom_jinja_template_valid_path(mock_vllm_cli):
    """Test that valid absolute path is stored correctly."""
    mock_vllm_cli(model="Qwen/Qwen3-0.6B", custom_jinja_template=JINJA_TEMPLATE_PATH)

    config = parse_args()

    assert config.custom_jinja_template == JINJA_TEMPLATE_PATH, (
        f"Expected custom_jinja_template value to be {JINJA_TEMPLATE_PATH}, "
        f"got {config.custom_jinja_template}"
    )


def test_custom_jinja_template_rejects_vllm_tokenizer(mock_vllm_cli):
    mock_vllm_cli(
        "--model",
        "Qwen/Qwen3-0.6B",
        "--custom-jinja-template",
        JINJA_TEMPLATE_PATH,
        "--use-vllm-tokenizer",
    )

    with pytest.raises(ValueError) as excinfo:
        parse_args()

    assert str(excinfo.value) == (
        "Cannot use --custom-jinja-template with --use-vllm-tokenizer: the worker "
        "renders with the model's own chat template. Remove --use-vllm-tokenizer. "
        "Then keep --custom-jinja-template to apply the template in Dynamo's "
        "preprocessor, or start the frontend with --dyn-chat-processor vllm "
        "--chat-template <file> to render it in vLLM."
    )


def test_custom_jinja_template_env_var_expansion(monkeypatch, mock_vllm_cli):
    """Test that environment variables in paths are expanded by Python code."""
    jinja_dir = str(TEST_DIR / "serve" / "fixtures")
    monkeypatch.setenv("JINJA_DIR", jinja_dir)

    cli_path = "$JINJA_DIR/custom_template.jinja"
    mock_vllm_cli(model="Qwen/Qwen3-0.6B", custom_jinja_template=cli_path)

    config = parse_args()

    assert "$JINJA_DIR" not in config.custom_jinja_template
    assert config.custom_jinja_template == JINJA_TEMPLATE_PATH, (
        f"Expected custom_jinja_template value to be {JINJA_TEMPLATE_PATH}, "
        f"got {config.custom_jinja_template}"
    )


# --endpoint flag tests


def test_endpoint_overrides_defaults(mock_vllm_cli):
    """Test that --endpoint overrides default namespace/component/endpoint."""
    mock_vllm_cli(
        "--model",
        "Qwen/Qwen3-0.6B",
        "--endpoint",
        "dyn://mynamespace.mycomponent.myendpoint",
    )
    config = parse_args()
    assert config.namespace == "mynamespace"
    assert config.component == "mycomponent"
    assert config.endpoint == "myendpoint"


def test_endpoint_not_provided_preserves_defaults(mock_vllm_cli):
    """Test that without --endpoint, defaults are preserved."""
    mock_vllm_cli("--model", "Qwen/Qwen3-0.6B")
    config = parse_args()
    assert config.namespace == "dynamo"
    assert config.component == "backend"
    assert config.endpoint == "generate"


def test_endpoint_overrides_with_prefill_worker(mock_vllm_cli):
    """Test that --endpoint overrides even with --disaggregation-mode prefill."""
    mock_vllm_cli(
        "--model",
        "Qwen/Qwen3-0.6B",
        "--endpoint",
        "dyn://custom.worker.serve",
        "--disaggregation-mode",
        "prefill",
        "--kv-transfer-config",
        '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}',
    )
    config = parse_args()
    assert config.namespace == "custom"
    assert config.component == "worker"
    assert config.endpoint == "serve"


def test_endpoint_invalid_format_raises(mock_vllm_cli):
    """Test that invalid --endpoint format raises ValueError."""
    mock_vllm_cli(
        "--model",
        "Qwen/Qwen3-0.6B",
        "--endpoint",
        "invalid-endpoint",
    )
    with pytest.raises(ValueError, match="Invalid endpoint format"):
        parse_args()


# --connector removal tests


def test_connector_nixl_raises_error_without_mode(mock_vllm_cli):
    mock_vllm_cli("--model", "Qwen/Qwen3-0.6B", "--connector", "nixl")
    with pytest.raises(ValueError, match="--connector is no longer supported"):
        parse_args()


@pytest.mark.parametrize(
    ("mode", "expected_role"),
    [("prefill", "kv_producer"), ("decode", "kv_consumer")],
)
def test_connector_nixl_migration_hint_uses_disaggregation_role(
    mock_vllm_cli, mode, expected_role
):
    mock_vllm_cli(
        "--model",
        "Qwen/Qwen3-0.6B",
        "--connector",
        "nixl",
        "--disaggregation-mode",
        mode,
    )
    with pytest.raises(ValueError, match=f'"kv_role": "{expected_role}"'):
        parse_args()


def test_connector_none_raises_error(mock_vllm_cli):
    """Test that --connector none raises ValueError telling user it's no longer needed."""
    mock_vllm_cli("--model", "Qwen/Qwen3-0.6B", "--connector", "none")
    with pytest.raises(ValueError, match="no longer needed"):
        parse_args()


def test_env_var_dyn_connector_raises_error(monkeypatch, mock_vllm_cli):
    """Test that DYN_CONNECTOR env var raises error for vLLM backend."""
    monkeypatch.setenv("DYN_CONNECTOR", "nixl")
    mock_vllm_cli("--model", "Qwen/Qwen3-0.6B")
    with pytest.raises(ValueError, match="no longer supported"):
        parse_args()


def test_connector_kvbm_raises_removed_error(monkeypatch, mock_vllm_cli):
    """Removed KVBM configuration fails with its own message, not a migration hint."""
    mock_vllm_cli("--model", "Qwen/Qwen3-0.6B", "--connector", "kvbm", "nixl")
    with pytest.raises(ValueError, match="KVBM integration has been removed"):
        parse_args()

    monkeypatch.setenv("DYN_CONNECTOR", "kvbm")
    mock_vllm_cli("--model", "Qwen/Qwen3-0.6B")
    with pytest.raises(ValueError, match="KVBM integration has been removed"):
        parse_args()


def test_model_express_url_is_accepted_for_compatibility(mock_vllm_cli):
    """Test that legacy ModelExpress manifests still parse."""
    mock_vllm_cli(
        "--model",
        "Qwen/Qwen3-0.6B",
        "--model-express-url",
        "http://model-express:8080",
    )

    config = parse_args()

    assert config.model_express_url == "http://model-express:8080"


def test_model_express_url_env_is_accepted_for_compatibility(
    monkeypatch, mock_vllm_cli
):
    """Test that legacy MODEL_EXPRESS_URL still maps to config."""
    monkeypatch.setenv("MODEL_EXPRESS_URL", "http://model-express:8080")
    mock_vllm_cli("--model", "Qwen/Qwen3-0.6B")

    config = parse_args()

    assert config.model_express_url == "http://model-express:8080"


def test_prefill_worker_without_kv_transfer_config_raises(mock_vllm_cli):
    """Test that --disaggregation-mode prefill without --kv-transfer-config raises ValueError."""
    mock_vllm_cli("--model", "Qwen/Qwen3-0.6B", "--disaggregation-mode", "prefill")
    with pytest.raises(ValueError, match="--kv-transfer-config"):
        parse_args()


def test_connector_to_kv_transfer_json_single():
    """Test _connector_to_kv_transfer_json returns valid JSON for a single connector."""
    result = json.loads(_connector_to_kv_transfer_json(["nixl"], "kv_producer"))
    assert result == {"kv_connector": "NixlConnector", "kv_role": "kv_producer"}


def test_connector_to_kv_transfer_json_multi():
    """Test _connector_to_kv_transfer_json wraps FlexKV+NIXL in PdConnector and LMCacheMP+NIXL in MultiConnector."""
    result = json.loads(
        _connector_to_kv_transfer_json(["lmcache", "nixl"], "kv_consumer")
    )
    assert result["kv_connector"] == "MultiConnector"
    assert result["kv_role"] == "kv_both"
    assert "kv_connector_module_path" not in result
    nested = result["kv_connector_extra_config"]["connectors"]
    assert {c["kv_connector"]: c["kv_role"] for c in nested} == {
        "LMCacheMPConnector": "kv_both",
        "NixlConnector": "kv_consumer",
    }

    pd_result = json.loads(
        _connector_to_kv_transfer_json(["flexkv", "nixl"], "kv_consumer")
    )
    assert pd_result["kv_connector"] == "PdConnector"
    assert pd_result["kv_connector_module_path"] == "dynamo.vllm.pd_connector"


def test_pd_connector_importable_from_module_path():
    """Test PdConnector resolves from the module path vLLM loads it by."""
    module = importlib.import_module("dynamo.vllm.pd_connector")
    assert module.PdConnector.__name__ == "PdConnector"


def _pd_connector_children(*classes):
    """Stand in for MultiConnector.__init__: mocked children plus the
    per-request state the real initializer sets up."""

    def init(self, vllm_config, role, kv_cache_config):
        self._connectors = [Mock(spec=cls) for cls in classes]
        self._requests_to_connector = {}
        self._extra_async_saves = {}
        self._range_load = False
        self._load_plans = {}
        self._async_load_connectors_to_send = {}

    return init


@pytest.mark.parametrize("offload", ["_LMCacheConnectorV1", "_FlexKVConnectorV1"])
def test_pd_connector_checks_connector_order(monkeypatch, offload):
    """Test PdConnector takes LMCache or FlexKV first and NIXL second."""
    pd = importlib.import_module("dynamo.vllm.pd_connector")
    offload_cls = getattr(pd, offload)
    if offload_cls is None:
        pytest.skip(f"{offload} is not available in this vLLM build")

    monkeypatch.setattr(
        pd.MultiConnector,
        "__init__",
        _pd_connector_children(offload_cls, pd.NixlConnector),
    )
    pd.PdConnector(vllm_config=None, role=None, kv_cache_config=None)

    monkeypatch.setattr(
        pd.MultiConnector,
        "__init__",
        _pd_connector_children(pd.NixlConnector, offload_cls),
    )
    with pytest.raises(TypeError, match="first connector"):
        pd.PdConnector(vllm_config=None, role=None, kv_cache_config=None)


@pytest.mark.parametrize("offload", ["_LMCacheConnectorV1", "_FlexKVConnectorV1"])
def test_pd_connector_records_offload_hits(monkeypatch, offload):
    """Test PdConnector records the offloading child as the owner of each hit,
    so the scheduler's get_loaded_kv_cache_group_ids lookup finds it."""
    pd = importlib.import_module("dynamo.vllm.pd_connector")
    offload_cls = getattr(pd, offload)
    if offload_cls is None:
        pytest.skip(f"{offload} is not available in this vLLM build")

    monkeypatch.setattr(
        pd.MultiConnector,
        "__init__",
        _pd_connector_children(offload_cls, pd.NixlConnector),
    )
    connector = pd.PdConnector(vllm_config=None, role=None, kv_cache_config=None)
    offload_child, nixl_child = connector._connectors

    matches = {
        "hit-async": (512, True),
        "hit-sync": (256, False),
        "miss": (0, False),
        "pending": (None, False),
    }
    requests = {rid: SimpleNamespace(request_id=rid) for rid in matches}
    offload_child.get_num_new_matched_tokens.side_effect = (
        lambda request, num_computed_tokens: matches[request.request_id]
    )

    for i, (rid, request) in enumerate(requests.items()):
        num_computed_tokens = 16 * i
        assert (
            connector.get_num_new_matched_tokens(request, num_computed_tokens)
            == matches[rid]
        )
        offload_child.get_num_new_matched_tokens.assert_called_with(
            request, num_computed_tokens
        )
    nixl_child.get_num_new_matched_tokens.assert_not_called()
    assert connector._requests_to_connector == {"hit-async": 0, "hit-sync": 0}

    matches["pending"] = (128, True)
    connector.get_num_new_matched_tokens(requests["pending"], 0)
    assert connector._requests_to_connector == {
        "hit-async": 0,
        "hit-sync": 0,
        "pending": 0,
    }

    group_ids = {"hit-async": (0,), "hit-sync": (0, 1), "pending": (1,)}
    offload_child.get_loaded_kv_cache_group_ids.side_effect = lambda request: group_ids[
        request.request_id
    ]
    for rid, expected in group_ids.items():
        assert connector.get_loaded_kv_cache_group_ids(requests[rid]) == expected
    nixl_child.get_loaded_kv_cache_group_ids.assert_not_called()

    # Cache-hit sources come from the offloading child, per request, instead
    # of the base connector's EXTERNAL_UNSPECIFIED fallback. CacheHitSource is
    # a StrEnum, so its values stand in for the members.
    hit_sources = {
        "hit-async": {"host": 384, "disk": 128},
        "hit-sync": {"host": 256},
        "pending": {"disk": 128},
    }
    offload_child.get_external_cache_hit_sources.side_effect = (
        lambda request, num_external_tokens: hit_sources[request.request_id]
    )
    for rid, expected in hit_sources.items():
        num_external_tokens = sum(expected.values())
        assert (
            connector.get_external_cache_hit_sources(requests[rid], num_external_tokens)
            == expected
        )
        offload_child.get_external_cache_hit_sources.assert_called_with(
            requests[rid], num_external_tokens
        )
    nixl_child.get_external_cache_hit_sources.assert_not_called()

    for child in connector._connectors:
        child.request_finished.return_value = (False, None)
    connector.request_finished(requests["hit-async"], [])
    assert connector._requests_to_connector == {"hit-sync": 0, "pending": 0}


# _uses_nixl_connector / _reject_dynamo_connector tests


def _make_engine_cfg(kv_connector=None, extra_config=None):
    """Build a minimal fake engine config for connector detection tests."""
    if kv_connector is None:
        return SimpleNamespace(kv_transfer_config=None)
    return SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector=kv_connector,
            kv_connector_extra_config=extra_config,
        )
    )


_PD_LMCACHE_NIXL = {
    "connectors": [
        {"kv_connector": "LMCacheConnectorV1", "kv_role": "kv_both"},
        {"kv_connector": "NixlConnector", "kv_role": "kv_producer"},
    ]
}


def test_uses_nixl_connector_direct_and_nested():
    """Test _uses_nixl_connector for direct, nested-in-PdConnector, and absent cases."""
    assert _uses_nixl_connector(_make_engine_cfg("NixlConnector")) is True
    assert (
        _uses_nixl_connector(_make_engine_cfg("PdConnector", _PD_LMCACHE_NIXL)) is True
    )
    assert _uses_nixl_connector(_make_engine_cfg("LMCacheConnectorV1")) is False
    assert _uses_nixl_connector(_make_engine_cfg("LMCacheMPConnector")) is False
    assert _uses_nixl_connector(_make_engine_cfg("FlexKVConnectorV1")) is False
    assert _uses_nixl_connector(_make_engine_cfg()) is False


@pytest.mark.parametrize(
    "connector_names, expected",
    [
        (("NixlConnector", "OffloadingConnector"), True),
        (("OffloadingConnector", "NixlConnector"), True),
        (("OffloadingConnector",), False),
    ],
)
def test_uses_nixl_connector_multi(connector_names, expected):
    extra = {"connectors": [{"kv_connector": name} for name in connector_names]}
    assert _uses_nixl_connector(_make_engine_cfg("MultiConnector", extra)) is expected


@pytest.mark.parametrize("wrapper", [None, "PdConnector", "MultiConnector"])
def test_reject_dynamo_connector_direct_and_nested(wrapper):
    """The removed KVBM DynamoConnector fails directly and inside a wrapper."""
    if wrapper is None:
        cfg = _make_engine_cfg("DynamoConnector")
    else:
        extra = {
            "connectors": [
                {"kv_connector": "DynamoConnector", "kv_role": "kv_both"},
                {"kv_connector": "NixlConnector", "kv_role": "kv_producer"},
            ]
        }
        cfg = _make_engine_cfg(wrapper, extra)
    with pytest.raises(ValueError, match="KVBM integration has been removed"):
        _reject_dynamo_connector(cfg)


def test_reject_dynamo_connector_accepts_other_connectors():
    """Connectors other than DynamoConnector pass the removed-KVBM check."""
    _reject_dynamo_connector(_make_engine_cfg("NixlConnector"))
    _reject_dynamo_connector(_make_engine_cfg("PdConnector", _PD_LMCACHE_NIXL))
    _reject_dynamo_connector(_make_engine_cfg())


def test_headless_namespace_has_required_fields(mock_vllm_cli):
    """Test that build_headless_namespace produces a Namespace with every
    field the installed vLLM's run_headless() reads as ``args.<field>``."""
    mock_vllm_cli(
        "--model",
        "Qwen/Qwen3-0.6B",
        "--headless",
    )
    config = parse_args()
    assert config.headless is True

    ns = build_headless_namespace(config)

    # Read the field list from vLLM's source so a vLLM upgrade that adds a
    # `vllm serve` command-line-only read fails here, not at multi-node launch.
    tree = ast.parse(inspect.getsource(_load_vllm_run_headless()))
    read = {
        node.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "args"
    }
    assert "api_server_count" in read, f"AST scan of run_headless() found {read}"
    missing = sorted(field for field in read if not hasattr(ns, field))
    assert not missing, f"Namespace lacks fields run_headless() reads: {missing}"

    assert ns.api_server_count == 0
    assert ns.headless_client_handshake_address is None


def test_rl_logprobs_force_converts_raw_mode():
    config = SimpleNamespace(
        enable_rl=True,
        engine_args=SimpleNamespace(logprobs_mode="raw_logprobs"),
    )

    configure_rl_logprobs_mode(config)

    assert config.engine_args.logprobs_mode == "processed_logprobs"


def test_rl_logprobs_keeps_processed_mode():
    config = SimpleNamespace(
        enable_rl=True,
        engine_args=SimpleNamespace(logprobs_mode="processed_logprobs"),
    )

    configure_rl_logprobs_mode(config)

    assert config.engine_args.logprobs_mode == "processed_logprobs"


def test_rl_logprobs_rejects_logits_modes():
    config = SimpleNamespace(
        enable_rl=True,
        engine_args=SimpleNamespace(logprobs_mode="raw_logits"),
    )

    with pytest.raises(ValueError, match="processed_logprobs"):
        configure_rl_logprobs_mode(config)


def test_parse_args_does_not_track_logprobs_mode_presence(mock_vllm_cli):
    mock_vllm_cli("--model", "Qwen/Qwen3-0.6B")
    config = parse_args()
    assert not hasattr(config, "logprobs_mode_explicitly_set")


def test_parse_args_splits_served_model_name_into_aliases(mock_vllm_cli):
    mock_vllm_cli(
        "--model",
        "Qwen/Qwen3-0.6B",
        "--served-model-name",
        "primary",
        "alias-one",
        "alias-two",
    )
    config = parse_args()
    assert config.served_model_name == "primary"
    assert config.served_model_aliases == ["alias-one", "alias-two"]


def test_parse_args_splits_comma_packed_served_model_name(mock_vllm_cli):
    mock_vllm_cli(
        "--model",
        "Qwen/Qwen3-0.6B",
        "--served-model-name",
        "primary,alias-one",
        "alias-two",
    )
    config = parse_args()
    assert config.served_model_name == "primary"
    assert config.served_model_aliases == ["alias-one", "alias-two"]


def test_parse_args_without_served_model_name_has_no_aliases(mock_vllm_cli):
    mock_vllm_cli("--model", "Qwen/Qwen3-0.6B")
    config = parse_args()
    assert config.served_model_aliases == []


def test_should_prefetch_model_for_default_load_format():
    from dynamo.vllm.main import should_prefetch_model

    config = SimpleNamespace(
        model="Qwen/Qwen3-0.6B",
        engine_args=SimpleNamespace(load_format="auto"),
    )

    assert should_prefetch_model(config) is True


@pytest.mark.parametrize(
    ("structured_outputs_config", "expected_excludes_reasoning"),
    [
        (
            SimpleNamespace(enable_in_reasoning=False, reasoning_parser=""),
            False,
        ),
        (
            SimpleNamespace(enable_in_reasoning=False, reasoning_parser="qwen3"),
            True,
        ),
        (
            SimpleNamespace(enable_in_reasoning=True, reasoning_parser="qwen3"),
            False,
        ),
    ],
)
def test_vllm_publishes_structural_tag_reasoning_policy(
    structured_outputs_config, expected_excludes_reasoning
):
    vllm_main = _load_vllm_main()
    runtime_config = SimpleNamespace(set_engine_specific=Mock())
    vllm_config = SimpleNamespace(structured_outputs_config=structured_outputs_config)

    vllm_main.publish_vllm_structural_tag_reasoning_policy(runtime_config, vllm_config)

    runtime_config.set_engine_specific.assert_called_once_with(
        vllm_main.TOOL_CALL_STRUCTURAL_TAG_EXCLUDES_REASONING_RUNTIME_KEY,
        json.dumps(expected_excludes_reasoning),
    )


@pytest.mark.parametrize(
    "tool_parser,reasoning_parser,expected",
    [
        ("muse_spark_open", None, True),
        ("muse_spark", None, True),
        (None, "muse_spark_open", True),
        (None, "muse_spark", True),
        ("qwen3_coder", "muse_spark_open", False),
        (None, None, False),
    ],
)
def test_muse_grammar_owns_reasoning_before_engine_launch(
    tool_parser, reasoning_parser, expected
):
    vllm_main = _load_vllm_main()
    config = SimpleNamespace(
        dyn_tool_call_parser=tool_parser, dyn_reasoning_parser=reasoning_parser
    )
    outputs = SimpleNamespace(enable_in_reasoning=False)
    vllm_main.configure_muse_structural_tag_reasoning(
        config, SimpleNamespace(structured_outputs_config=outputs)
    )
    assert outputs.enable_in_reasoning is expected


@pytest.mark.parametrize(
    ("backend", "expected"),
    [("auto", False), ("guidance", True), ("xgrammar", False), ("outlines", False)],
)
def test_vllm_publishes_llguidance_lark_grammar(backend: str, expected: bool) -> None:
    vllm_main = _load_vllm_main()
    runtime_config = SimpleNamespace(set_engine_specific=Mock())
    vllm_config = SimpleNamespace(
        structured_outputs_config=SimpleNamespace(backend=backend)
    )

    vllm_main.publish_vllm_llguidance_lark_grammar(runtime_config, vllm_config)

    runtime_config.set_engine_specific.assert_called_once_with(
        vllm_main.LLGUIDANCE_LARK_GRAMMAR_RUNTIME_KEY, json.dumps(expected)
    )


_MOCK_TEKKEN_DIR = (
    Path(__file__).resolve().parents[5]
    / "lib/frontend/llm/tests/data/sample-models/mock-mistral-tekken"
)


def _tekken_vllm_config(tokenizer: Path, outputs: object) -> SimpleNamespace:
    return SimpleNamespace(
        model_config=SimpleNamespace(tokenizer=str(tokenizer), tokenizer_revision=None),
        structured_outputs_config=outputs,
    )


@pytest.mark.parametrize(
    ("files", "backend", "expected"),
    [
        (["tekken.json"], "auto", "guidance"),
        (["tekken.json", "tokenizer.json"], "auto", "guidance"),
        (["tekken.json"], "xgrammar", "xgrammar"),
        (["tokenizer.json"], "auto", "auto"),
    ],
)
def test_tekken_checkpoints_pin_guidance(
    tmp_path: Path, files: list[str], backend: str, expected: str
) -> None:
    from vllm.transformers_utils.repo_utils import list_repo_files

    vllm_main = _load_vllm_main()
    for name in files:
        (tmp_path / name).write_text("{}")
    # vLLM caches each path's file listing for the whole process, and pytest
    # reuses this `tmp_path` name once an earlier passing case has deleted it.
    list_repo_files.cache_clear()
    outputs = SimpleNamespace(backend=backend)

    vllm_main.pin_guidance_for_tekken_checkpoints(
        _tekken_vllm_config(tmp_path, outputs)
    )

    assert outputs.backend == expected


def test_pinned_tekken_backend_serves_mixed_structured_outputs() -> None:
    """A regex, a JSON schema and a lark grammar resolve to one backend.

    Under `auto`, vLLM resolves the lark grammar to a different backend than
    the others, and the engine rejects whichever kind arrives second.
    """
    from vllm.config import StructuredOutputsConfig
    from vllm.sampling_params import SamplingParams, StructuredOutputsParams
    from vllm.tokenizers.mistral import MistralTokenizer

    vllm_main = _load_vllm_main()
    tokenizer = MistralTokenizer.from_pretrained(str(_MOCK_TEKKEN_DIR))

    def resolved_backends(config: StructuredOutputsConfig) -> list[str]:
        backends = []
        for constraint in (
            StructuredOutputsParams(regex="yes|no"),
            StructuredOutputsParams(json={"type": "object"}),
            StructuredOutputsParams(grammar='start: "yes" | "no"'),
        ):
            params = SamplingParams(structured_outputs=constraint)
            params._validate_structured_outputs(
                SimpleNamespace(is_diffusion=False), config, tokenizer
            )
            backends.append(params.structured_outputs._backend)
        return backends

    assert resolved_backends(StructuredOutputsConfig(backend="auto")) == [
        "xgrammar",
        "xgrammar",
        "guidance",
    ]
    pinned = StructuredOutputsConfig(backend="auto")
    vllm_main.pin_guidance_for_tekken_checkpoints(
        _tekken_vllm_config(_MOCK_TEKKEN_DIR, pinned)
    )
    assert resolved_backends(pinned) == ["guidance", "guidance", "guidance"]


@pytest.mark.parametrize(
    "engine_parser,structural_tag,expected",
    [
        # Unset engine parser: the validated frontend parser is applied.
        ("", None, "deepseek_v41"),
        # An explicit engine-side parser always wins.
        ("deepseek_r1", None, "deepseek_r1"),
        # The frontend tag owns the boundary: the engine parser stays unset.
        ("", {"scope": "always", "reasoning_boundary": "structural_tag"}, ""),
    ],
)
def test_engine_reasoning_parser_defaults_from_dyn_reasoning_parser(
    monkeypatch, engine_parser, structural_tag, expected
):
    vllm_main = _load_vllm_main()

    monkeypatch.setattr(vllm_main, "cached_tokenizer_from_config", lambda _: object())
    monkeypatch.setattr(
        vllm_main.ReasoningParserManager,
        "get_reasoning_parser",
        classmethod(lambda cls, name: lambda tokenizer: None),
    )
    config = SimpleNamespace(
        dyn_reasoning_parser="deepseek_v41", structural_tag=structural_tag
    )
    outputs = SimpleNamespace(reasoning_parser=engine_parser, enable_in_reasoning=False)
    vllm_main.configure_engine_reasoning_parser_for_structured_outputs(
        config,
        SimpleNamespace(structured_outputs_config=outputs, model_config=object()),
    )
    assert outputs.reasoning_parser == expected


@pytest.mark.parametrize(
    ("hf_config", "expected"),
    [
        (SimpleNamespace(video_token_id=101, video_token_index=202), 101),
        (SimpleNamespace(video_token_index=202), 202),
        (SimpleNamespace(), None),
    ],
)
def test_resolve_video_token_id(hf_config, expected):
    vllm_config = SimpleNamespace(model_config=SimpleNamespace(hf_config=hf_config))

    assert _load_vllm_main()._resolve_video_token_id(vllm_config) == expected


def test_kv_event_publisher_receives_video_token_id(monkeypatch):
    vllm_main = _load_vllm_main()
    publisher = Mock()
    monkeypatch.setattr(vllm_main, "KvEventPublisher", publisher)
    monkeypatch.setattr(vllm_main, "get_dp_range_for_worker", lambda _: (0, 1))
    monkeypatch.setattr(vllm_main, "get_configured_kv_event_block_size", lambda _: 16)
    monkeypatch.setattr(vllm_main, "_resolve_image_token_id", lambda *_: 100)
    monkeypatch.setattr(vllm_main, "_resolve_video_token_id", lambda _: 200)
    monkeypatch.setattr(
        vllm_main.ZmqEventPublisher,
        "offset_endpoint_port",
        lambda endpoint, data_parallel_rank: endpoint,
    )
    config = SimpleNamespace(
        engine_args=SimpleNamespace(
            enable_prefix_caching=True,
            kv_events_config=SimpleNamespace(
                enable_kv_cache_events=True,
                endpoint="tcp://*:5557",
            ),
        ),
        enable_local_indexer=True,
        kv_state_endpoint=None,
    )

    publishers = vllm_main.setup_kv_event_publisher(
        config, SimpleNamespace(), SimpleNamespace(num_hash_lookahead_tokens=0)
    )

    assert publishers is not None and len(publishers) == 1
    assert publisher.call_args.kwargs["image_token_id"] == 100
    assert publisher.call_args.kwargs["video_token_id"] == 200


@pytest.mark.parametrize(
    ("vllm_config", "expected"),
    [
        # vLLM 0.35 under MTP with three speculative tokens.
        (SimpleNamespace(num_hash_lookahead_tokens=3), 3),
        (SimpleNamespace(num_hash_lookahead_tokens=0), 0),
    ],
)
def test_kv_event_publisher_receives_hash_lookahead(monkeypatch, vllm_config, expected):
    """The publisher drops stores whose lookahead differs from this value, so
    it must be the lookahead vLLM hashes with."""
    vllm_main = _load_vllm_main()
    publisher = Mock()
    monkeypatch.setattr(vllm_main, "KvEventPublisher", publisher)
    monkeypatch.setattr(vllm_main, "get_dp_range_for_worker", lambda _: (0, 1))
    monkeypatch.setattr(vllm_main, "get_configured_kv_event_block_size", lambda _: 16)
    monkeypatch.setattr(vllm_main, "_resolve_image_token_id", lambda *_: None)
    monkeypatch.setattr(vllm_main, "_resolve_video_token_id", lambda _: None)
    monkeypatch.setattr(
        vllm_main.ZmqEventPublisher,
        "offset_endpoint_port",
        lambda endpoint, data_parallel_rank: endpoint,
    )
    config = SimpleNamespace(
        engine_args=SimpleNamespace(
            enable_prefix_caching=True,
            kv_events_config=SimpleNamespace(
                enable_kv_cache_events=True,
                endpoint="tcp://*:5557",
            ),
        ),
        enable_local_indexer=True,
        kv_state_endpoint=None,
    )

    publishers = vllm_main.setup_kv_event_publisher(
        config, SimpleNamespace(), vllm_config
    )

    assert publishers is not None and len(publishers) == 1
    assert publisher.call_args.kwargs["hash_lookahead_tokens"] == expected


_SELF_DESCRIBING = {"cpu_bytes_to_use": 1, "self_describing_kv_events": True}


@pytest.mark.parametrize(
    ("kv_connector", "extra_config", "warns"),
    [
        # What --kv-offloading-backend native builds.
        ("OffloadingConnector", {"cpu_bytes_to_use": 1}, True),
        ("OffloadingConnector", None, True),
        ("OffloadingConnector", _SELF_DESCRIBING, False),
        (
            "MultiConnector",
            {
                "connectors": [
                    {"kv_connector": "NixlConnector"},
                    {"kv_connector": "OffloadingConnector"},
                ]
            },
            True,
        ),
        (
            "PdConnector",
            {
                "connectors": [
                    {"kv_connector": "NixlConnector"},
                    {
                        "kv_connector": "OffloadingConnector",
                        "kv_connector_extra_config": _SELF_DESCRIBING,
                    },
                ]
            },
            False,
        ),
        ("NixlConnector", None, False),
        (None, None, False),
    ],
)
def test_warns_when_offloaded_kv_is_invisible_to_router(
    caplog, kv_connector, extra_config, warns
):
    vllm_main = _load_vllm_main()
    vllm_config = _make_engine_cfg(kv_connector, extra_config)

    with caplog.at_level(logging.WARNING, logger=vllm_main.logger.name):
        vllm_main._warn_if_offloaded_kv_is_invisible_to_router(vllm_config)

    assert ("self_describing_kv_events" in caplog.text) is warns


@pytest.mark.asyncio
@pytest.mark.parametrize("self_describing", [False, True])
async def test_state_agent_setup_warns_when_offloaded_kv_is_invisible(
    monkeypatch, caplog, self_describing
):
    vllm_main = _load_vllm_main()
    monkeypatch.setattr(
        vllm_main, "start_attachment_owner", AsyncMock(return_value=object())
    )
    monkeypatch.setattr(vllm_main, "_resolve_image_token_id", lambda *_: None)
    monkeypatch.setattr(
        vllm_main,
        "_worker_topology_config",
        lambda: SimpleNamespace(topology_domains={}),
    )
    config = SimpleNamespace()
    endpoint = SimpleNamespace()
    vllm_config = _make_engine_cfg(
        "OffloadingConnector", {"self_describing_kv_events": self_describing}
    )

    with caplog.at_level(logging.WARNING, logger=vllm_main.logger.name):
        await vllm_main.setup_kv_state_attachment_owner(config, endpoint, vllm_config)

    assert ("self_describing_kv_events" in caplog.text) is not self_describing


def _hybrid_vllm_config() -> SimpleNamespace:
    """A hybrid model in the geometry ``recurrent_kv_layout`` supports."""
    unit = 576
    return SimpleNamespace(
        cache_config=SimpleNamespace(
            block_size=unit,
            prefix_match_unit=None,
            enable_prefix_caching=True,
            mamba_cache_mode="align",
        ),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
        ),
        speculative_config=None,
        kv_transfer_config=None,
        num_hash_lookahead_tokens=0,
        additional_config={
            "dynamo_kv_event_block_size": unit,
            "dynamo_kv_cache_groups": [
                {"group_idx": 0, "kind": "mamba", "block_size": unit},
                {"group_idx": 1, "kind": "mamba", "block_size": unit},
                {"group_idx": 2, "kind": "full_attention", "block_size": unit},
            ],
        },
    )


@pytest.mark.parametrize(
    "kv_events_config", [None, SimpleNamespace(enable_kv_cache_events=False)]
)
def test_recurrent_kv_events_without_kv_events_fail_startup(
    monkeypatch, kv_events_config
):
    """A hybrid worker that publishes no KV events must not start with the
    option on: a router would wait for checkpoints that never arrive."""
    vllm_main = _load_vllm_main()
    config = SimpleNamespace(
        engine_args=SimpleNamespace(
            enable_prefix_caching=True, kv_events_config=kv_events_config
        )
    )
    vllm_config = _hybrid_vllm_config()
    runtime_config = SimpleNamespace(set_engine_specific=Mock())

    monkeypatch.setenv("DYN_VLLM_RECURRENT_KV_EVENTS", "1")
    with pytest.raises(ValueError, match="requires KV cache events"):
        vllm_main.setup_kv_event_publisher(config, SimpleNamespace(), vllm_config)
    vllm_main.publish_recurrent_kv_layout(runtime_config, vllm_config)
    runtime_config.set_engine_specific.assert_not_called()

    # Without the option the same worker starts and publishes nothing.
    monkeypatch.delenv("DYN_VLLM_RECURRENT_KV_EVENTS")
    assert (
        vllm_main.setup_kv_event_publisher(config, SimpleNamespace(), vllm_config)
        is None
    )


def test_recurrent_layout_is_advertised_only_after_publisher_setup(monkeypatch):
    vllm_main = _load_vllm_main()
    publisher = Mock()
    monkeypatch.setattr(vllm_main, "KvEventPublisher", publisher)
    monkeypatch.setattr(vllm_main, "get_dp_range_for_worker", lambda _: (0, 1))
    monkeypatch.setattr(vllm_main, "_resolve_image_token_id", lambda *_: None)
    monkeypatch.setattr(vllm_main, "_resolve_video_token_id", lambda _: None)
    monkeypatch.setattr(
        vllm_main.ZmqEventPublisher,
        "offset_endpoint_port",
        lambda endpoint, data_parallel_rank: endpoint,
    )
    monkeypatch.setenv("DYN_VLLM_RECURRENT_KV_EVENTS", "1")
    config = SimpleNamespace(
        engine_args=SimpleNamespace(
            enable_prefix_caching=True,
            kv_events_config=SimpleNamespace(
                enable_kv_cache_events=True,
                endpoint="tcp://*:5557",
            ),
        ),
        enable_local_indexer=True,
        kv_state_endpoint=None,
    )
    vllm_config = _hybrid_vllm_config()
    runtime_config = SimpleNamespace(set_engine_specific=Mock())

    # A worker type that sets up no publisher (realtime, embedding) advertises
    # nothing, even with the option on.
    vllm_main.publish_recurrent_kv_layout(runtime_config, vllm_config)
    runtime_config.set_engine_specific.assert_not_called()

    # Neither does a worker whose publisher could not be constructed.
    publisher.side_effect = RuntimeError("publisher setup failed")
    with pytest.raises(RuntimeError, match="publisher setup failed"):
        vllm_main.setup_kv_event_publisher(config, SimpleNamespace(), vllm_config)
    vllm_main.publish_recurrent_kv_layout(runtime_config, vllm_config)
    runtime_config.set_engine_specific.assert_not_called()
    publisher.side_effect = None

    publishers = vllm_main.setup_kv_event_publisher(
        config, SimpleNamespace(), vllm_config
    )
    assert publishers is not None and len(publishers) == 1
    assert publisher.call_args.kwargs["recurrent_groups"] == [0, 1]

    vllm_main.publish_recurrent_kv_layout(runtime_config, vllm_config)
    runtime_config.set_engine_specific.assert_called_once_with(
        "kv_cache_group_layout_v1",
        json.dumps({"recurrent_groups": [0, 1]}),
    )


@pytest.mark.parametrize("load_format", ["modelexpress", "mx"])
def test_should_not_prefetch_model_for_modelexpress_load_formats(load_format):
    from dynamo.vllm.main import (
        should_prefetch_model,
        should_register_model_ignore_weights,
        uses_modelexpress_load_format,
    )

    config = SimpleNamespace(
        model="Qwen/Qwen3-0.6B",
        engine_args=SimpleNamespace(load_format=load_format),
    )

    assert uses_modelexpress_load_format(config) is True
    assert should_prefetch_model(config) is False
    assert should_register_model_ignore_weights(config) is True


def test_should_not_prefetch_existing_local_model(tmp_path):
    from dynamo.vllm.main import should_prefetch_model

    config = SimpleNamespace(
        model=str(tmp_path),
        engine_args=SimpleNamespace(load_format="auto"),
    )

    assert should_prefetch_model(config) is False


def test_should_register_model_fetch_weights_for_default_load_format():
    from dynamo.vllm.main import should_register_model_ignore_weights

    config = SimpleNamespace(
        model="Qwen/Qwen3-0.6B",
        engine_args=SimpleNamespace(load_format="auto"),
    )

    assert should_register_model_ignore_weights(config) is False


class _FakeModelConfig:
    architecture = "Qwen3ForCausalLM"
    runner_type = "generate"
    logprobs_mode = "raw_logprobs"
    is_encoder_decoder = False
    is_diffusion = False
    is_moe = False
    model_impl = "auto"
    model_class_overrides = None
    convert_type = "none"
    max_model_len = 2048

    def get_diff_sampling_param(self):
        return {"temperature": 0.7}


class _FakeEngineArgs:
    enable_log_requests = False
    enable_lora = False
    disable_log_stats = True
    load_format = "modelexpress"

    def __init__(self, vllm_config, order):
        self.kv_transfer_config = vllm_config.kv_transfer_config
        self._vllm_config = vllm_config
        self._order = order

    def create_model_config(self):
        raise AssertionError("setup_vllm_engine must not create ModelConfig twice")

    def create_engine_config(self, usage_context):
        self._order.append("create_engine_config")
        return self._vllm_config


class _FakeMetrics:
    def __init__(self, **_kwargs):
        pass

    def set_model_load_time(self, _load_time):
        pass


def _engine_setup(monkeypatch, tmp_path, *, kv_transfer_config=None, dp_size=1):
    """Fake the resolved config and the engine factory around setup_vllm_engine.

    The factory records "engine_factory" in ``order`` and the vLLM config it
    receives in ``engine_vllm_configs``.
    """
    vllm_main = _load_vllm_main()
    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", str(tmp_path))
    monkeypatch.setenv("VLLM_NO_USAGE_STATS", "1")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    # Isolate NIXL env so allow_nixl_telemetry_capture() cannot leak into later tests.
    for var in (
        "NIXL_TELEMETRY_ENABLE",
        "NIXL_TELEMETRY_EXPORTER",
        "NIXL_TELEMETRY_DIR",
        "NIXL_TELEMETRY_PROMETHEUS_PORT",
    ):
        monkeypatch.delenv(var, raising=False)

    order = []
    engine_vllm_configs = []
    vllm_config = SimpleNamespace(
        additional_config={},
        cache_config=SimpleNamespace(block_size=None),
        model_config=_FakeModelConfig(),
        structured_outputs_config=SimpleNamespace(backend="xgrammar"),
        scheduler_config=SimpleNamespace(
            max_num_seqs=1, scheduler_cls=None, async_scheduling=False
        ),
        parallel_config=SimpleNamespace(data_parallel_size=dp_size),
        lora_config=None,
        speculative_config=None,
        kv_transfer_config=kv_transfer_config,
        ec_transfer_config=None,
    )

    def from_vllm_config(vllm_config, **_kwargs):
        order.append("engine_factory")
        engine_vllm_configs.append(vllm_config)
        return SimpleNamespace(vllm_config=vllm_config)

    monkeypatch.setattr(vllm_main, "setup_multiprocess_prometheus", lambda: None)
    monkeypatch.setattr(vllm_main, "LLMBackendMetrics", _FakeMetrics)
    monkeypatch.setattr(
        vllm_main, "AsyncLLM", SimpleNamespace(from_vllm_config=from_vllm_config)
    )
    monkeypatch.setattr(
        vllm_main,
        "get_engine_cache_info",
        lambda _engine: {"block_size": 16},
    )
    config = SimpleNamespace(
        component="backend",
        namespace="dynamo",
        engine_args=_FakeEngineArgs(vllm_config, order),
        embedding_worker=False,
        embedding_worker_processes=1,
        engine_fpm=False,
        systemone_serial=False,
        dyn_tool_call_parser=None,
        dyn_reasoning_parser=None,
        gms_shadow_mode=False,
        multimodal_embedding_cache_capacity_gb=0,
        route_to_encoder=False,
        served_model_name="Qwen/Qwen3-0.6B",
    )
    return SimpleNamespace(
        main=vllm_main,
        vllm_config=vllm_config,
        config=config,
        order=order,
        engine_vllm_configs=engine_vllm_configs,
    )


@pytest.mark.parametrize(
    "shared_embedding, qualification, benchmark_enabled, dp_size, is_moe, rejects_benchmark",
    [
        (False, "disabled", False, 1, False, False),
        (True, "disabled", False, 1, False, False),
        (False, "qualified", False, 1, False, False),
        (True, "qualified", False, 1, False, False),
        (False, "architecture", False, 1, False, False),
        (True, "architecture", False, 1, False, False),
        (False, "scheduler", False, 1, False, False),
        (True, "scheduler", False, 1, False, False),
        pytest.param(
            False, "disabled", True, 2, False, True, id="dense-dp-benchmark-rejected"
        ),
        pytest.param(False, "disabled", True, 2, True, False, id="moe-dp-benchmark"),
        pytest.param(
            False, "disabled", True, 1, False, False, id="dense-single-rank-benchmark"
        ),
        pytest.param(False, "disabled", False, 2, False, False, id="dense-dp-serving"),
    ],
)
def test_setup_vllm_engine_validates_resolved_config_before_factory(
    monkeypatch,
    tmp_path,
    shared_embedding,
    qualification,
    benchmark_enabled,
    dp_size,
    is_moe,
    rejects_benchmark,
):
    setup = _engine_setup(monkeypatch, tmp_path, dp_size=dp_size)
    vllm_main, vllm_config, config, order = (
        setup.main,
        setup.vllm_config,
        setup.config,
        setup.order,
    )
    vllm_config.model_config.is_moe = is_moe

    def create_shared_engine(**_kwargs):
        order.append("shared_engine_factory")
        return SimpleNamespace(vllm_config=vllm_config), vllm_config, None

    runtime_condition = decisions._unqualified_runtime_condition

    def unqualified_runtime_condition(runtime):
        order.append("qualify")
        return runtime_condition(runtime)

    monkeypatch.setattr(
        decisions, "_unqualified_runtime_condition", unqualified_runtime_condition
    )
    if qualification == "architecture":
        vllm_config.model_config.architecture = "UnknownForCausalLM"
    elif qualification == "scheduler":
        vllm_config.scheduler_config.scheduler_cls = "custom.Scheduler"

    monkeypatch.setattr(
        vllm_main, "create_shared_embedding_engine_client", create_shared_engine
    )

    config.embedding_worker = shared_embedding
    config.embedding_worker_processes = 2 if shared_embedding else 1
    config.systemone_serial = qualification != "disabled"
    if benchmark_enabled:
        config._benchmark_additional_config = {"mode": "agg"}

    if rejects_benchmark:
        with pytest.raises(ValueError) as exc_info:
            vllm_main.setup_vllm_engine(config)
        assert "--benchmark-mode" in str(exc_info.value)
        assert "--data-parallel-size" in str(exc_info.value)
        assert order == ["create_engine_config"]
        return

    errors = {
        "architecture": "unsupported model architecture",
        "scheduler": "standard scheduler_cls",
    }
    if qualification in errors:
        with pytest.raises(ValueError, match=errors[qualification]):
            vllm_main.setup_vllm_engine(config)
        assert "engine_factory" not in order
        assert "shared_engine_factory" not in order
        assert order[0] == "create_engine_config"
    else:
        _, _, default_sampling_params, _, _ = vllm_main.setup_vllm_engine(config)

        assert (
            get_benchmark_config(vllm_config.additional_config) is not None
        ) is benchmark_enabled
        assert default_sampling_params == {"temperature": 0.7}
        factory_name = "shared_engine_factory" if shared_embedding else "engine_factory"
        assert order == (
            ["create_engine_config", factory_name]
            if qualification == "disabled"
            else ["create_engine_config", "qualify", factory_name]
        )


@pytest.mark.parametrize("additional_config", [{}, {"groups": [1, 2]}])
def test_enabling_benchmark_preserves_vllm_compile_factors(additional_config):
    config = VllmConfig(additional_config=additional_config)
    disabled_factors = config.compile_factors()

    config.additional_config = BenchmarkAdditionalConfig(
        additional_config, {"mode": "prefill"}
    )

    assert config.compile_factors() == disabled_factors


def test_setup_vllm_engine_gives_vllm_no_state_agent_section(monkeypatch, tmp_path):
    """vLLM's OffloadingConnector rejects top-level extra-config keys that it
    does not declare, so the engine must not get dynamo_state_agent. Dynamo's
    own engine args keep the section for the state agent."""
    owner = f"{'01' * 16}:{'02' * 16}/{'03' * 8}/{'a' * 32}"
    transfer = KVTransferConfig(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "cpu_bytes_to_use": 1 << 30,
            "dynamo_state_agent": {
                "raw_advertise_host": "worker-a.example",
                "cache_owner_ids": {"0": owner},
            },
        },
    )
    setup = _engine_setup(monkeypatch, tmp_path, kv_transfer_config=transfer)

    setup.main.setup_vllm_engine(setup.config)

    [engine_vllm_config] = setup.engine_vllm_configs
    given = engine_vllm_config.kv_transfer_config
    assert given.kv_connector_extra_config == {"cpu_bytes_to_use": 1 << 30}
    assert given.kv_connector == "OffloadingConnector"
    assert given.engine_id == transfer.engine_id
    assert state_agent_settings(setup.config) == StateAgentSettings(
        "worker-a.example", {0: owner}
    )


# --disaggregation-mode tests


def test_disaggregation_mode_default(mock_vllm_cli):
    """Test that default disaggregation mode is AGGREGATED."""
    mock_vllm_cli("--model", "Qwen/Qwen3-0.6B")
    config = parse_args()
    assert config.disaggregation_mode == DisaggregationMode.AGGREGATED


def test_kv_events_disabled_by_default_without_explicit_config(mock_vllm_cli):
    """Test that vLLM no longer auto-creates kv_events_config."""
    mock_vllm_cli("--model", "Qwen/Qwen3-0.6B")
    config = parse_args()
    assert config.engine_args.kv_events_config is None
    assert config.use_kv_events is False


def test_disaggregation_mode_prefill(mock_vllm_cli):
    """Test --disaggregation-mode prefill sets correct state."""
    mock_vllm_cli(
        "--model",
        "Qwen/Qwen3-0.6B",
        "--disaggregation-mode",
        "prefill",
        "--kv-transfer-config",
        '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}',
    )
    config = parse_args()
    assert config.disaggregation_mode == DisaggregationMode.PREFILL
    assert config.component == "prefill"


def test_disaggregation_mode_decode(mock_vllm_cli):
    """Test --disaggregation-mode decode sets correct state."""
    mock_vllm_cli("--model", "Qwen/Qwen3-0.6B", "--disaggregation-mode", "decode")
    config = parse_args()
    assert config.disaggregation_mode == DisaggregationMode.DECODE


# --- _is_routable tests (pure logic, no mocking) ---


class TestIsRoutable:
    @pytest.mark.parametrize(
        ("ip", "expected"),
        [
            ("10.0.0.5", True),
            ("192.168.1.1", True),
            ("fd00::1", True),
            ("127.0.0.1", False),
            ("::1", False),
            ("169.254.1.1", False),
            ("fe80::1", False),
            ("0.0.0.0", False),
            ("::", False),
            ("224.0.0.1", False),
            ("not-an-ip", False),
        ],
    )
    def test_is_routable(self, ip, expected):
        assert _is_routable(ip) is expected


# --- get_host_ip tests (mock socket module functions) ---


class TestGetHostIp:
    def test_hostname_resolution_success(self):
        """getaddrinfo returns routable IPv4 → returns it."""
        with patch(
            "dynamo.vllm.args._try_hostname_resolution", return_value="10.0.0.5"
        ):
            result = get_host_ip()
        assert result == "10.0.0.5"

    def test_hostname_loopback_falls_through_to_udp(self):
        """getaddrinfo returns 127.0.0.1, UDP returns 10.0.0.5 → returns 10.0.0.5."""
        with (
            patch(
                "dynamo.vllm.args._try_hostname_resolution", return_value="127.0.0.1"
            ),
            patch("dynamo.vllm.args._try_udp_connect") as mock_udp,
        ):
            mock_udp.side_effect = lambda family, target: (
                "10.0.0.5" if family == socket.AF_INET else None
            )
            result = get_host_ip()
        assert result == "10.0.0.5"

    def test_hostname_link_local_falls_through_to_udp(self):
        """getaddrinfo returns 169.254.1.1, UDP returns 10.0.0.5 → returns 10.0.0.5."""
        with (
            patch(
                "dynamo.vllm.args._try_hostname_resolution", return_value="169.254.1.1"
            ),
            patch("dynamo.vllm.args._try_udp_connect") as mock_udp,
        ):
            mock_udp.side_effect = lambda family, target: (
                "10.0.0.5" if family == socket.AF_INET else None
            )
            result = get_host_ip()
        assert result == "10.0.0.5"

    def test_ipv6_fallback(self):
        """IPv4 strategies fail, IPv6 UDP returns fd00::1 → returns fd00::1."""
        with (
            patch("dynamo.vllm.args._try_hostname_resolution", return_value=None),
            patch("dynamo.vllm.args._try_udp_connect") as mock_udp,
        ):
            mock_udp.side_effect = lambda family, target: (
                "fd00::1" if family == socket.AF_INET6 else None
            )
            result = get_host_ip()
        assert result == "fd00::1"

    def test_all_fail_raises_runtime_error(self):
        """All strategies fail → RuntimeError with VLLM_NIXL_SIDE_CHANNEL_HOST in message."""
        with (
            patch("dynamo.vllm.args._try_hostname_resolution", return_value=None),
            patch("dynamo.vllm.args._try_udp_connect", return_value=None),
        ):
            with pytest.raises(RuntimeError, match="VLLM_NIXL_SIDE_CHANNEL_HOST"):
                get_host_ip()


# --- ensure_side_channel_host tests ---


class TestEnsureSideChannelHost:
    def test_preserves_existing_env_var(self, monkeypatch):
        """Pre-set env var → verify not overwritten."""
        monkeypatch.setenv("VLLM_NIXL_SIDE_CHANNEL_HOST", "192.168.99.99")
        with patch("dynamo.vllm.args.get_host_ip") as mock_get:
            ensure_side_channel_host()
            mock_get.assert_not_called()
        import os

        assert os.environ["VLLM_NIXL_SIDE_CHANNEL_HOST"] == "192.168.99.99"

    def test_sets_env_var_on_successful_detection(self, monkeypatch):
        """No env var set, successful detection populates the side-channel host."""
        monkeypatch.delenv("VLLM_NIXL_SIDE_CHANNEL_HOST", raising=False)
        with patch("dynamo.vllm.args.get_host_ip", return_value="10.0.0.5"):
            ensure_side_channel_host()

        import os

        assert os.environ["VLLM_NIXL_SIDE_CHANNEL_HOST"] == "10.0.0.5"

    def test_raises_when_detection_fails_and_no_env(self, monkeypatch):
        """All strategies fail, no env var → RuntimeError."""
        monkeypatch.delenv("VLLM_NIXL_SIDE_CHANNEL_HOST", raising=False)
        with patch(
            "dynamo.vllm.args.get_host_ip",
            side_effect=RuntimeError("Unable to determine"),
        ):
            with pytest.raises(RuntimeError, match="Unable to determine"):
                ensure_side_channel_host()


# --- vllm_omni optional dependency tests ---


class TestVllmOmniOptionalDependency:
    def test_dynamo_vllm_main_importable_without_vllm_omni(self):
        """dynamo.vllm.main must import cleanly even when vllm_omni is absent.

        Setting sys.modules["vllm_omni"] = None blocks ALL imports from the
        vllm_omni package — Python always resolves the top-level package first,
        so a None sentinel at the root raises ImportError for any submodule import.
        """
        # Save and evict any already-cached vllm_omni and dynamo.vllm.omni modules
        saved = {
            k: sys.modules.pop(k)
            for k in list(sys.modules)
            if k == "vllm_omni"
            or k.startswith("vllm_omni.")
            or k == "dynamo.vllm.main"
            or k.startswith("dynamo.vllm.omni")
        }
        # Explicitly block the top-level vllm_omni package regardless of prior imports
        sys.modules["vllm_omni"] = None  # type: ignore[assignment]

        try:
            import dynamo.vllm.main  # noqa: F401
        except ImportError as e:
            pytest.fail(f"dynamo.vllm.main has a hard dependency on vllm_omni: {e}")
        finally:
            sys.modules.pop("vllm_omni", None)
            # Remove any modules imported during this test
            for mod in list(sys.modules):
                if mod == "dynamo.vllm.main" or mod.startswith("dynamo.vllm.omni"):
                    sys.modules.pop(mod, None)
            # Restore original state
            sys.modules.update(saved)


# ---------------------------------------------------------------------------
# Benchmark mode unit tests
# ---------------------------------------------------------------------------


class TestBenchmarkConfig:
    """Tests for BenchmarkConfig dataclass and grid generation."""

    @pytest.mark.parametrize(
        ("trace", "worker_cls"),
        [(False, "auto"), (True, "auto"), (False, "example.ServingWorker")],
    )
    def test_disabled_benchmark_preserves_serving_worker(
        self, monkeypatch, mock_vllm_cli, trace, worker_cls
    ):
        for name in (
            "DYN_BENCHMARK_MODE",
            "DYN_BENCHMARK_RANDOMIZE_KDA_STATE",
            "DYN_FORWARDPASS_METRIC_PORT",
            "DYN_FPM_TRACE",
            "DYN_GMS_USE_V1",
        ):
            monkeypatch.delenv(name, raising=False)
        monkeypatch.setenv("DYN_FPM_GC_POLICY", "freeze")
        flags = [
            "--model",
            "Qwen/Qwen3-0.6B",
            "--worker-cls",
            worker_cls,
            "--worker-extension-cls",
            "example.ServingExtension",
            "--additional-config",
            '{"application_setting": "preserved"}',
        ]
        if trace:
            flags.append("--fpm-trace")
        mock_vllm_cli(*flags)

        config = parse_args()

        assert config.benchmark_mode is None
        assert config.benchmark_randomize_kda_state is False
        assert getattr(config, "_benchmark_additional_config", None) is None
        assert config.engine_args.additional_config == {
            "application_setting": "preserved"
        }
        assert config.engine_args.worker_cls == worker_cls
        assert config.engine_args.worker_extension_cls == "example.ServingExtension"
        expected_scheduler = (
            "dynamo.vllm.instrumented_scheduler.InstrumentedScheduler"
            if trace and not config.engine_fpm
            else None
        )
        assert config.engine_args.scheduler_cls == expected_scheduler

    def test_benchmark_operational_controls_reach_scheduler_config(
        self, mock_vllm_cli, tmp_path
    ):
        output = tmp_path / "benchmark.json"
        mock_vllm_cli(
            "--model",
            "Qwen/Qwen3-0.6B",
            "--benchmark-mode",
            "prefill",
            "--benchmark-warmup-iterations",
            "2",
            "--benchmark-output-path",
            str(output),
        )

        config = parse_args()

        assert config._benchmark_additional_config == {
            "mode": "prefill",
            "randomize_kda_state": False,
            "hybrid_live_state": False,
            "warmup_iterations": 2,
            "output_path": str(output),
            "timeout": 900,
            "max_batch_size": None,
            "prefill_max_new_token_samples": 64,
            "prefill_max_kv_read_token_samples": 16,
            "decode_max_kv_read_token_samples": 128,
            "decode_max_batch_size_samples": 128,
            "prefix_max_batch_size_samples": 3,
            "collect_imbalanced": False,
            "power_window_s": 0.0,
            "worker_extension_installed": True,
            "cudagraph_metrics_auto_enabled": True,
        }

    def test_benchmark_power_window_reaches_scheduler_config(self, mock_vllm_cli):
        mock_vllm_cli(
            "--model",
            "Qwen/Qwen3-0.6B",
            "--benchmark-mode",
            "agg",
            "--benchmark-power-window-s",
            "2.5",
        )
        config = parse_args()
        assert config._benchmark_additional_config["power_window_s"] == 2.5

    @pytest.mark.parametrize("value", ["0.5", "1.5", "-1", "inf"])
    def test_benchmark_power_window_rejects_a_window_below_the_minimum(
        self, mock_vllm_cli, value
    ):
        mock_vllm_cli(
            "--model",
            "Qwen/Qwen3-0.6B",
            "--benchmark-mode",
            "agg",
            "--benchmark-power-window-s",
            value,
        )
        with pytest.raises(ValueError, match="--benchmark-power-window-s"):
            parse_args()

    def test_random_kda_config_selects_worker_and_reaches_scheduler(
        self, mock_vllm_cli
    ):
        mock_vllm_cli(
            "--model",
            "Qwen/Qwen3-0.6B",
            "--benchmark-mode",
            "decode",
            "--benchmark-randomize-kda-state",
        )
        config = parse_args()
        assert (
            config.engine_args.worker_cls
            == "dynamo.vllm.benchmark_worker.BenchmarkWorker"
        )
        assert config._benchmark_additional_config["randomize_kda_state"] is True

    @pytest.mark.parametrize("mode", [None, "prefill"])
    def test_random_kda_requires_decode_benchmark(self, mock_vllm_cli, mode):
        flags = ["--model", "Qwen/Qwen3-0.6B", "--benchmark-randomize-kda-state"]
        if mode:
            flags.extend(["--benchmark-mode", mode])
        mock_vllm_cli(*flags)
        with pytest.raises(ValueError, match="requires --benchmark-mode"):
            parse_args()

    def test_random_kda_rejects_custom_worker(self, mock_vllm_cli):
        mock_vllm_cli(
            "--model",
            "Qwen/Qwen3-0.6B",
            "--benchmark-mode",
            "decode",
            "--benchmark-randomize-kda-state",
            "--worker-cls",
            "custom.Worker",
        )
        with pytest.raises(ValueError, match="standard --worker-cls"):
            parse_args()

    def test_benchmark_points_file_is_embedded_in_benchmark_config(
        self, mock_vllm_cli, tmp_path
    ):
        points_path = tmp_path / "points.json"
        points = {
            "schema_version": 1,
            "prefill": [
                {
                    "total_prefill_tokens": 8,
                    "total_kv_read_tokens": 0,
                    "batch_size": 1,
                }
            ],
            "decode": [{"total_kv_read_tokens": 32, "batch_size": 2}],
        }
        points_path.write_text(json.dumps(points))
        mock_vllm_cli(
            "--model",
            "Qwen/Qwen3-0.6B",
            "--benchmark-mode",
            "agg",
            "--benchmark-points-file",
            str(points_path),
        )

        config = parse_args()

        bench = config._benchmark_additional_config
        assert bench["points"] == points
        assert "benchmark_points_file" not in bench
        assert not any(key.endswith("_samples") for key in bench)

    def test_benchmark_sampling_controls_reach_scheduler_config(self, mock_vllm_cli):
        mock_vllm_cli(
            "--model",
            "Qwen/Qwen3-0.6B",
            "--benchmark-mode",
            "agg",
            "--prefill-max-new-token-samples",
            "12",
            "--prefill-max-kv-read-token-samples",
            "6",
            "--decode-max-kv-read-token-samples",
            "24",
            "--decode-max-batch-size-samples",
            "20",
            "--prefix-max-batch-size-samples",
            "2",
        )

        config = parse_args()

        assert (
            config._benchmark_additional_config["prefill_max_new_token_samples"] == 12
        )
        assert (
            config._benchmark_additional_config["prefill_max_kv_read_token_samples"]
            == 6
        )
        assert (
            config._benchmark_additional_config["decode_max_kv_read_token_samples"]
            == 24
        )
        assert (
            config._benchmark_additional_config["decode_max_batch_size_samples"] == 20
        )
        assert config._benchmark_additional_config["prefix_max_batch_size_samples"] == 2

    @pytest.mark.parametrize(
        ("legacy_flag", "replacement_name", "legacy_value", "expected"),
        [
            ("--benchmark-prefill-granularity", "prefill_max_new_token_samples", 1, 2),
            (
                "--benchmark-prefill-kv-read-granularity",
                "prefill_max_kv_read_token_samples",
                6,
                6,
            ),
            (
                "--benchmark-prefill-batch-granularity",
                "prefix_max_batch_size_samples",
                1,
                1,
            ),
            (
                "--benchmark-decode-length-granularity",
                "decode_max_kv_read_token_samples",
                1,
                2,
            ),
            (
                "--benchmark-decode-batch-granularity",
                "decode_max_batch_size_samples",
                7,
                7,
            ),
        ],
    )
    def test_legacy_benchmark_sampling_flags_are_mapped(
        self,
        mock_vllm_cli,
        legacy_flag,
        replacement_name,
        legacy_value,
        expected,
    ):
        mock_vllm_cli(
            "--model",
            "Qwen/Qwen3-0.6B",
            "--benchmark-mode",
            "agg",
            legacy_flag,
            str(legacy_value),
        )

        with pytest.warns(DeprecationWarning):
            config = parse_args()

        assert getattr(config, replacement_name) == expected
        assert config._benchmark_additional_config[replacement_name] == expected

    @pytest.mark.parametrize(
        ("legacy_env", "replacement_name", "expected"),
        [
            ("DYN_BENCHMARK_PREFILL_GRANULARITY", "prefill_max_new_token_samples", 2),
            (
                "DYN_BENCHMARK_PREFILL_KV_READ_GRANULARITY",
                "prefill_max_kv_read_token_samples",
                5,
            ),
            (
                "DYN_BENCHMARK_PREFILL_BATCH_GRANULARITY",
                "prefix_max_batch_size_samples",
                1,
            ),
            (
                "DYN_BENCHMARK_DECODE_LENGTH_GRANULARITY",
                "decode_max_kv_read_token_samples",
                2,
            ),
            (
                "DYN_BENCHMARK_DECODE_BATCH_GRANULARITY",
                "decode_max_batch_size_samples",
                9,
            ),
        ],
    )
    def test_legacy_benchmark_sampling_env_vars_are_mapped(
        self,
        mock_vllm_cli,
        monkeypatch,
        legacy_env,
        replacement_name,
        expected,
    ):
        monkeypatch.setenv(legacy_env, str(expected))
        mock_vllm_cli("--model", "Qwen/Qwen3-0.6B", "--benchmark-mode", "agg")

        with pytest.warns(DeprecationWarning):
            config = parse_args()

        assert getattr(config, replacement_name) == expected
        assert isinstance(getattr(config, replacement_name), int)

    def test_legacy_and_new_benchmark_sampling_conflict(self, mock_vllm_cli):
        mock_vllm_cli(
            "--model",
            "Qwen/Qwen3-0.6B",
            "--benchmark-mode",
            "prefill",
            "--benchmark-prefill-granularity",
            "12",
            "--prefill-max-new-token-samples",
            "20",
        )

        with pytest.raises(ValueError, match="cannot combine"):
            parse_args()

    def test_legacy_conflicts_with_explicit_new_default(self, mock_vllm_cli):
        mock_vllm_cli(
            "--model",
            "Qwen/Qwen3-0.6B",
            "--benchmark-mode",
            "prefill",
            "--benchmark-prefill-granularity",
            "12",
            "--prefill-max-new-token-samples",
            "64",
        )

        with pytest.raises(ValueError, match="cannot combine"):
            parse_args()

    def test_legacy_env_conflicts_with_explicit_new_default_env(
        self, mock_vllm_cli, monkeypatch
    ):
        monkeypatch.setenv("DYN_BENCHMARK_PREFILL_GRANULARITY", "12")
        monkeypatch.setenv("DYN_PREFILL_MAX_NEW_TOKEN_SAMPLES", "64")
        mock_vllm_cli("--model", "Qwen/Qwen3-0.6B", "--benchmark-mode", "prefill")

        with pytest.raises(ValueError, match="cannot combine"):
            parse_args()

    @pytest.mark.parametrize("value", [0, 1025])
    def test_legacy_benchmark_sampling_range_is_validated(self, mock_vllm_cli, value):
        mock_vllm_cli(
            "--model",
            "Qwen/Qwen3-0.6B",
            "--benchmark-mode",
            "prefill",
            "--benchmark-prefill-granularity",
            str(value),
        )

        with pytest.raises(ValueError, match="must be between 1 and 1024"):
            parse_args()

    def test_prefill_without_prefix_caching_is_allowed(self, mock_vllm_cli):
        mock_vllm_cli(
            "--model",
            "Qwen/Qwen3-0.6B",
            "--benchmark-mode",
            "prefill",
            "--no-enable-prefix-caching",
        )

        assert parse_args().benchmark_mode == "prefill"


class TestBenchmarkGrid:
    """Tests for benchmark grid generation logic (no GPU required)."""

    def _make_grid_helper(self):
        """Return (prefill_grid_fn, decode_grid_fn) that operate on plain params."""
        import numpy as np

        def generate_prefill_grid(max_num_scheduled_tokens, granularity):
            isls = np.unique(
                np.linspace(10, max_num_scheduled_tokens, granularity, dtype=int)
            )
            return [int(x) for x in isls]

        def generate_decode_grid(
            block_size,
            max_model_len,
            max_num_running_reqs,
            num_gpu_blocks,
            length_granularity,
            batch_granularity,
        ):
            total_kv_tokens = num_gpu_blocks * block_size
            ctx_lens = np.unique(
                np.linspace(block_size, max_model_len, length_granularity, dtype=int)
            )
            points = []
            for ctx_len in ctx_lens:
                ctx_len = int(ctx_len)
                max_batch = min(max_num_running_reqs, total_kv_tokens // ctx_len)
                if max_batch < 1:
                    continue
                batch_sizes = np.unique(
                    np.linspace(1, max_batch, batch_granularity, dtype=int)
                )
                for bs in batch_sizes:
                    points.append((ctx_len, int(bs)))
            return points

        return generate_prefill_grid, generate_decode_grid

    def test_prefill_grid_count(self):
        gen_prefill, _ = self._make_grid_helper()
        isls = gen_prefill(max_num_scheduled_tokens=8192, granularity=10)
        assert len(isls) == 10
        assert isls[0] == 10
        assert isls[-1] == 8192

    def test_prefill_grid_dedup(self):
        gen_prefill, _ = self._make_grid_helper()
        isls = gen_prefill(max_num_scheduled_tokens=20, granularity=100)
        assert len(isls) == len(set(isls))

    def test_decode_grid_batch_capped(self):
        _, gen_decode = self._make_grid_helper()
        points = gen_decode(
            block_size=16,
            max_model_len=4096,
            max_num_running_reqs=64,
            num_gpu_blocks=256,
            length_granularity=3,
            batch_granularity=3,
        )
        total_kv = 256 * 16
        for ctx_len, bs in points:
            assert bs <= min(64, total_kv // ctx_len)
            assert bs >= 1

    def test_decode_grid_skips_large_ctx(self):
        _, gen_decode = self._make_grid_helper()
        points = gen_decode(
            block_size=16,
            max_model_len=100000,
            max_num_running_reqs=64,
            num_gpu_blocks=100,
            length_granularity=5,
            batch_granularity=3,
        )
        total_kv = 100 * 16
        for ctx_len, bs in points:
            assert ctx_len <= total_kv


def test_build_vllm_kv_hints_constructs_envelope():
    source_locations_payload = {
        "source_control_endpoint": "tcp://127.0.0.1:23280",
        "block_hashes": [11, 22],
    }
    kv_hint = {
        "protocol_version": "0.1",
        "message_id": "msg-123",
        "actions": [
            {
                "action_id": "a1",
                "action_type": "kv.fetch",
                "action_version": "1.0",
                "payload": source_locations_payload,
            }
        ],
    }
    envelope = _build_vllm_kv_hints({"kv_hint": kv_hint})

    assert envelope.protocol_version == "0.1"
    assert envelope.message_id == "msg-123"
    assert len(envelope.actions) == 1
    assert envelope.actions[0].action_id == "a1"
    assert envelope.actions[0].action_type == "kv.fetch"
    assert envelope.actions[0].action_version == "1.0"
    assert envelope.actions[0].payload == source_locations_payload


def test_build_vllm_kv_hints_rejects_structural_breaks_as_internal_errors():
    with pytest.raises(RuntimeError, match="kv_hint must be an object"):
        _build_vllm_kv_hints({"kv_hint": "not-an-object"})

    with pytest.raises(RuntimeError, match="kv_hint.actions must be a list"):
        _build_vllm_kv_hints({"kv_hint": {"actions": {}}})

    with pytest.raises(RuntimeError, match="each kv_hint action must be an object"):
        _build_vllm_kv_hints({"kv_hint": {"actions": ["not-an-object"]}})

    with pytest.raises(RuntimeError, match="kv_hint action payload must be an object"):
        _build_vllm_kv_hints({"kv_hint": {"actions": [{"payload": "not-an-object"}]}})


def test_update_kv_transfer_params_copies_extra_args_before_mutating():
    from dynamo.vllm.handlers import _update_kv_transfer_params

    shared_extra_args = {
        "kv_transfer_params": {"internal": "kept-in-default"},
        "other_internal": "kept",
    }
    sampling_params = SimpleNamespace(extra_args=shared_extra_args)

    _update_kv_transfer_params(sampling_params, {"transfer_id": "prefill-1"})

    assert shared_extra_args == {
        "kv_transfer_params": {"internal": "kept-in-default"},
        "other_internal": "kept",
    }
    assert sampling_params.extra_args is not shared_extra_args
    assert sampling_params.extra_args == {
        "kv_transfer_params": {
            "transfer_id": "prefill-1",
        },
        "other_internal": "kept",
    }


def test_build_sampling_params_maps_max_thinking_tokens():
    from dynamo.vllm.handlers import build_sampling_params

    request = {
        "token_ids": [1, 2, 3],
        "sampling_options": {},
        "stop_conditions": {"max_thinking_tokens": 1024},
        "output_options": {},
    }
    sp = build_sampling_params(request, default_sampling_params={})
    assert sp.thinking_token_budget == 1024


def _token_request(**sampling_options):
    return {
        "token_ids": [1, 2, 3],
        "sampling_options": sampling_options,
        "stop_conditions": {},
        "output_options": {},
    }


@pytest.mark.parametrize("text_mode", [False, True], ids=["token-mode", "text-mode"])
@pytest.mark.parametrize(
    ("temperature", "expected"),
    [
        (0.0, (0.0, 1.0, 0, 0.0)),
        # vLLM raises 0 < temperature < 0.01 to 0.01, so this is not greedy.
        (1e-6, (0.01, 0.8, 20, 0.05)),
    ],
    ids=["greedy", "tiny-temperature"],
)
def test_build_sampling_params_applies_vllm_post_init_after_overlays(
    text_mode, temperature, expected
):
    from dynamo.vllm.handlers import build_sampling_params, build_sampling_params_openai

    defaults = {"top_p": 0.8, "top_k": 20, "min_p": 0.05}
    if text_mode:
        sp = build_sampling_params_openai({"temperature": temperature}, defaults)
    else:
        sp = build_sampling_params(
            _token_request(temperature=temperature), default_sampling_params=defaults
        )
    assert (sp.temperature, sp.top_p, sp.top_k, sp.min_p) == expected


def test_build_sampling_params_rejects_out_of_range_greedy_values():
    from vllm.exceptions import VLLMValidationError

    from dynamo.vllm.handlers import build_sampling_params

    with pytest.raises(VLLMValidationError, match="top_p"):
        build_sampling_params(
            _token_request(temperature=0.0, top_p=0.0), default_sampling_params={}
        )


@pytest.mark.parametrize(
    ("constraint_name", "constraint_value"),
    [
        pytest.param(
            "json",
            {
                "type": "object",
                "properties": {"answer": {"type": "string"}},
                "required": ["answer"],
            },
            id="json-object",
        ),
        pytest.param(
            "json",
            json.dumps(
                {
                    "type": "object",
                    "properties": {"answer": {"type": "string"}},
                    "required": ["answer"],
                }
            ),
            id="json-string",
        ),
        pytest.param("regex", r"(red|blue|green)", id="regex"),
        pytest.param(
            "grammar",
            'root ::= "red" | "blue" | "green"',
            id="grammar",
        ),
        pytest.param("choice", ["red", "blue", "green"], id="choice"),
    ],
)
def test_build_sampling_params_maps_guided_decoding(constraint_name, constraint_value):
    from vllm.sampling_params import StructuredOutputsParams

    from dynamo.vllm.handlers import build_sampling_params

    request = {
        "token_ids": [1, 2, 3],
        "sampling_options": {
            "guided_decoding": {constraint_name: constraint_value},
        },
        "stop_conditions": {},
        "output_options": {},
    }

    sp = build_sampling_params(request, default_sampling_params={})

    assert isinstance(sp.structured_outputs, StructuredOutputsParams)
    for field in ("json", "regex", "grammar", "choice"):
        expected = constraint_value if field == constraint_name else None
        assert getattr(sp.structured_outputs, field) == expected


@pytest.mark.parametrize(
    "schema",
    [
        {"$ref": "#"},
        json.dumps({"$ref": "#"}),
        {
            "$defs": {
                "A": {"$ref": "#/$defs/B"},
                "B": {"$ref": "#/$defs/A"},
            },
            "$ref": "#/$defs/A",
        },
    ],
)
def test_build_sampling_params_rejects_guided_json_reference_cycles(schema):
    from dynamo.vllm.handlers import build_sampling_params

    request = {
        "token_ids": [1, 2, 3],
        "sampling_options": {"guided_decoding": {"json": schema}},
        "stop_conditions": {},
        "output_options": {},
    }

    with pytest.raises(HttpError) as error:
        build_sampling_params(request, default_sampling_params={})

    assert error.value.code == 400


@pytest.mark.parametrize(
    ("error_type", "expected_status"),
    [
        ("VLLMClientError", 400),
        ("VLLMValidationError", 400),
        ("VLLMNotFoundError", 404),
        ("VLLMUnprocessableEntityError", 422),
    ],
)
def test_vllm_client_error_preserves_http_status(error_type, expected_status):
    from vllm import exceptions as vllm_exceptions

    from dynamo.vllm.errors import vllm_client_error_to_http_error

    diagnostic = "/private/worker.py: enum array must not be empty"
    if error_type != "VLLMValidationError":
        diagnostic = f"Grammar error: {diagnostic}"
    error = getattr(vllm_exceptions, error_type)(diagnostic)
    translated = vllm_client_error_to_http_error(error)

    assert isinstance(translated, HttpError)
    assert translated.code == expected_status
    assert translated.message == diagnostic


@pytest.mark.parametrize(
    ("error_type", "expected_status"),
    [
        ("VLLMNotFoundError", 404),
        ("VLLMUnprocessableEntityError", 422),
    ],
)
def test_vllm_client_error_public_error_keeps_status_for_non_400(
    error_type, expected_status
):
    from vllm import exceptions as vllm_exceptions

    from dynamo.vllm.errors import vllm_client_error_to_public_error

    error = getattr(vllm_exceptions, error_type)("invalid request")
    public_error = vllm_client_error_to_public_error(error)

    assert isinstance(public_error, HttpError)
    assert public_error.code == expected_status


def test_vllm_validation_error_is_public_invalid_argument():
    from vllm.exceptions import VLLMValidationError

    from dynamo.llm.exceptions import InvalidArgument
    from dynamo.vllm.errors import vllm_client_error_to_public_error

    message = "The decoder prompt is longer than the maximum model length."
    public_error = vllm_client_error_to_public_error(VLLMValidationError(message))

    assert isinstance(public_error, InvalidArgument)
    assert str(public_error) == message


def test_vllm_validation_error_public_message_is_truncated():
    from vllm.exceptions import VLLMValidationError

    from dynamo.llm.exceptions import _MAX_MESSAGE_LENGTH, InvalidArgument
    from dynamo.vllm.errors import vllm_client_error_to_public_error

    message = "bad_words entry rejected: " + "x" * (2 * _MAX_MESSAGE_LENGTH)
    public_error = vllm_client_error_to_public_error(VLLMValidationError(message))

    assert isinstance(public_error, InvalidArgument)
    assert len(str(public_error)) == _MAX_MESSAGE_LENGTH
    assert str(public_error).startswith("bad_words entry rejected: ")


@pytest.mark.parametrize(
    ("processor_error", "expect_client_error"),
    [
        (
            ValueError(
                "absolute aspect ratio must be smaller than 200, got 400.0; "
                "secret processor prompt"
            ),
            True,
        ),
        (TypeError("'NoneType' object is not subscriptable"), False),
        (None, False),
        ("memory_error", False),
        ("cpu_allocation_error", False),
    ],
    ids=[
        "processor_rejects_input",
        "processor_bug",
        "engine_fault",
        "processor_out_of_memory",
        "processor_cpu_allocation_failure",
    ],
)
@pytest.mark.asyncio
async def test_translate_vllm_client_errors_processor_rejection(
    processor_error, expect_client_error
):
    # vLLM's chain: EngineGenerateError wraps ValueError("Failed to apply ..."),
    # which wraps the processor error and embeds the request data in its text.
    if processor_error in ("memory_error", "cpu_allocation_error"):
        # Transformers' BatchFeature.convert_to_tensors re-raises any
        # tensor-creation failure as ValueError.
        if processor_error == "memory_error":
            allocation_error: BaseException = MemoryError()
        else:
            # PyTorch's CPU allocator raises a plain RuntimeError.
            with pytest.raises(
                RuntimeError,
                match="DefaultCPUAllocator: (can't allocate memory|not enough memory)",
            ) as alloc:
                torch.empty(2**62, dtype=torch.uint8)
            allocation_error = alloc.value
        processor_error = ValueError("Unable to convert output 'pixel_values'")
        processor_error.__cause__ = allocation_error
    if processor_error is None:
        cause: Exception = RuntimeError("engine step failed")
    else:
        cause = ValueError(
            "Failed to apply Qwen2VLProcessor on data={'text': 'secret prompt', "
            "'images': [<PIL.Image.Image size=1x400>]} with kwargs={}"
        )
        cause.__cause__ = processor_error
    error = EngineGenerateError()
    error.__cause__ = cause

    async def failing_generator():
        yield "first"
        raise error

    chunks = []
    with (
        patch.object(errors.logger, "warning") as warning,
        pytest.raises((InvalidArgument, EngineGenerateError)) as raised,
    ):
        async for chunk in _translate_vllm_client_errors(
            failing_generator(), {}, "req-123"
        ):
            chunks.append(chunk)

    assert chunks == ["first"]
    if expect_client_error:
        assert isinstance(raised.value, InvalidArgument)
        assert raised.value.__cause__ is error
        assert str(raised.value) == errors.PROCESSOR_REJECTED_INPUT_MESSAGE
        assert "data=" not in str(raised.value)
        assert "secret prompt" not in str(raised.value)
        assert "secret processor prompt" not in str(raised.value)
        assert warning.call_args.args[1] == "req-123"
    else:
        assert raised.value is error


def test_build_sampling_params_accepts_productive_recursive_guided_json():
    from dynamo.vllm.handlers import build_sampling_params

    schema = {
        "$defs": {
            "Node": {
                "type": "object",
                "properties": {
                    "children": {
                        "type": "array",
                        "items": {"$ref": "#/$defs/Node"},
                    }
                },
            }
        },
        "$ref": "#/$defs/Node",
    }
    request = {
        "token_ids": [1, 2, 3],
        "sampling_options": {"guided_decoding": {"json": schema}},
        "stop_conditions": {},
        "output_options": {},
    }

    sampling_params = build_sampling_params(request, default_sampling_params={})

    assert sampling_params.structured_outputs.json == schema


@pytest.mark.parametrize(
    "stop_conditions, defaults, expected",
    [
        ({}, {}, 16),
        ({"max_tokens": None}, {"max_tokens": 32}, 32),
        ({"max_tokens": 64}, {"max_tokens": 32}, 64),
    ],
    ids=["engine-default", "model-default", "explicit-limit"],
)
def test_build_sampling_params_completion_defaults(stop_conditions, defaults, expected):
    from dynamo.vllm.handlers import build_sampling_params

    request = {
        "token_ids": [1, 2, 3],
        "sampling_options": {},
        "stop_conditions": stop_conditions,
        "output_options": {},
        "extra_args": {"request_type": "completions"},
    }
    assert build_sampling_params(request, defaults, 100).max_tokens == expected


@pytest.mark.parametrize("stop_conditions", [{}, {"max_tokens": None}])
def test_build_sampling_params_chat_and_responses_use_remaining_context(
    stop_conditions,
):
    from dynamo.vllm.handlers import build_sampling_params

    request = {
        "token_ids": [1, 2, 3],
        "sampling_options": {},
        "stop_conditions": stop_conditions,
        "output_options": {},
    }
    assert build_sampling_params(request, {}, 100).max_tokens == 97
    assert build_sampling_params(request, {"max_tokens": 32}, 100).max_tokens == 32


@pytest.mark.parametrize(
    "extra_args",
    [
        {"nvext": {"token_in": True}},
        {"nvext": {"token_in": True}, "request_type": "completions"},
    ],
    ids=["chat", "completions"],
)
def test_build_sampling_params_rl_token_in_keeps_existing_limit(extra_args):
    handlers = importlib.import_module("dynamo.vllm.handlers")
    request = {
        "token_ids": [1, 2, 3],
        "sampling_options": {},
        "stop_conditions": {},
        "output_options": {},
        "extra_args": extra_args,
    }
    assert (
        handlers.build_sampling_params(request, {}, 100, enable_rl=True).max_tokens
        == 97
    )
    assert (
        handlers.build_sampling_params(
            request, {"max_tokens": 64}, 100, enable_rl=True
        ).max_tokens
        == 64
    )


def _ceiling_request(max_tokens, *, request_type=None, min_tokens=None):
    return {
        "token_ids": [1, 2, 3, 4],
        "sampling_options": {},
        "stop_conditions": {
            "max_tokens": max_tokens,
            "min_tokens": min_tokens,
            "ignore_eos": True,
        },
        "output_options": {},
        "extra_args": {"request_type": request_type} if request_type else {},
    }


@pytest.mark.parametrize(
    ("requested", "expected"),
    [(None, 32), (8, 8), (32, 32), (64, 32), (1_000_000, 32)],
)
def test_token_builder_resolves_ceiling_before_context_validation(requested, expected):
    from dynamo.vllm.handlers import build_sampling_params

    params = build_sampling_params(
        _ceiling_request(requested), {}, model_max_len=262_144, max_output_tokens=32
    )
    assert params.max_tokens == expected
    assert params.ignore_eos is True


def test_token_builder_keeps_remaining_context_below_ceiling():
    from dynamo.vllm.handlers import build_sampling_params

    params = build_sampling_params(
        _ceiling_request(None), {}, model_max_len=20, max_output_tokens=32
    )
    assert params.max_tokens == 16


@pytest.mark.parametrize(("requested", "expected"), [(None, 16), (64, 32)])
def test_token_builder_keeps_completions_default_below_ceiling(requested, expected):
    from dynamo.vllm.handlers import build_sampling_params

    params = build_sampling_params(
        _ceiling_request(requested, request_type="completions"),
        {},
        model_max_len=4096,
        max_output_tokens=32,
    )
    assert params.max_tokens == expected


@pytest.mark.parametrize("requested", [None, 512, 131072, 131073, 1000000])
def test_text_mode_ceiling_after_client_sampling_overrides(requested):
    from dynamo.vllm.handlers import DecodeWorkerHandler, build_sampling_params_openai

    handler = DecodeWorkerHandler.__new__(DecodeWorkerHandler)
    handler.max_output_tokens = 131072
    params = build_sampling_params_openai(
        {"max_tokens": requested, "ignore_eos": True}, {"max_tokens": 131072}
    )
    handler._cap_sampling_params(params)
    assert params.max_tokens == (
        131072 if requested is None else min(requested, 131072)
    )
    assert params.ignore_eos is True


def test_worker_ceiling_rejects_incompatible_minimum():
    from dynamo.vllm.handlers import build_sampling_params

    with pytest.raises(InvalidArgument):
        build_sampling_params(
            _ceiling_request(1_000_000, min_tokens=131073),
            {},
            model_max_len=2_000_000,
            max_output_tokens=131072,
        )


def _make_dynamo_config(**overrides):
    """Build a minimal fake DynamoConfig for update_engine_config_with_dynamo tests."""
    defaults = {
        "disaggregation_mode": DisaggregationMode.AGGREGATED,
        "use_kv_events": False,
        "enable_local_indexer": True,
        "embedding_worker": False,
        "classify_worker": False,
        "transcription_worker": False,
        "headless": False,
        "enable_multimodal": False,
        "fpm_trace": False,
        "benchmark_mode": None,
        "benchmark_randomize_kda_state": False,
        "benchmark_hybrid_live_state": False,
        "benchmark_max_batch_size": None,
        "benchmark_power_window_s": 0.0,
        "benchmark_warmup_iterations": 5,
        "benchmark_output_path": "/tmp/benchmark_results.json",
        "benchmark_timeout": 900,
        "prefill_max_new_token_samples": 64,
        "prefill_max_kv_read_token_samples": 16,
        "decode_max_kv_read_token_samples": 128,
        "decode_max_batch_size_samples": 128,
        "prefix_max_batch_size_samples": 3,
        "benchmark_collect_imbalanced": False,
        "_benchmark_points": None,
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _make_engine_config_with_runner(runner="auto", **overrides):
    """Build a fake engine config with runner and other fields used by defaults loop."""
    defaults = {
        "runner": runner,
        "enable_prefix_caching": True,
        "block_size": 16,
        "skip_tokenizer_init": True,
        "enable_log_requests": True,
        "disable_log_stats": True,
        "kv_events_config": None,
        "kv_transfer_config": None,
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


class TestPoolingWorkerPrefixCachingDefault:
    """Pooling-family workers must not default prefix caching on: pooling
    engines never decode, and force-enabling it crashes hybrid-attention
    models (e.g. ModernBERT: "HybridKVCacheCoordinator requires at least two
    attention groups") that bare `vllm serve` runs fine.
    """

    @pytest.mark.parametrize("role", ["embedding_worker", "classify_worker"])
    def test_pooling_family_defaults_to_disabled(self, role):
        dynamo_cfg = _make_dynamo_config(**{role: True})
        engine_cfg = _make_engine_config_with_runner(
            runner="pooling", enable_prefix_caching=None
        )

        update_engine_config_with_dynamo(dynamo_cfg, engine_cfg)

        assert engine_cfg.enable_prefix_caching is False

    @pytest.mark.parametrize("role", ["embedding_worker", "classify_worker"])
    def test_explicit_enable_is_preserved(self, role):
        dynamo_cfg = _make_dynamo_config(**{role: True})
        engine_cfg = _make_engine_config_with_runner(
            runner="pooling", enable_prefix_caching=True
        )

        update_engine_config_with_dynamo(dynamo_cfg, engine_cfg)

        assert engine_cfg.enable_prefix_caching is True

    def test_generative_worker_still_defaults_to_enabled(self):
        dynamo_cfg = _make_dynamo_config()
        engine_cfg = _make_engine_config_with_runner(enable_prefix_caching=None)

        update_engine_config_with_dynamo(dynamo_cfg, engine_cfg)

        assert engine_cfg.enable_prefix_caching is True


class TestTranscriptionWorkerPrefixCachingDefault:
    def test_transcription_defaults_to_disabled(self):
        dynamo_cfg = _make_dynamo_config(transcription_worker=True)
        engine_cfg = _make_engine_config_with_runner(enable_prefix_caching=None)

        update_engine_config_with_dynamo(dynamo_cfg, engine_cfg)

        assert engine_cfg.enable_prefix_caching is False

    def test_explicit_enable_is_preserved(self):
        dynamo_cfg = _make_dynamo_config(transcription_worker=True)
        engine_cfg = _make_engine_config_with_runner(enable_prefix_caching=True)

        update_engine_config_with_dynamo(dynamo_cfg, engine_cfg)

        assert engine_cfg.enable_prefix_caching is True


class TestRunnerPreservation:
    """update_engine_config_with_dynamo must not overwrite a user-set --runner."""

    @pytest.mark.parametrize("runner", ["auto", "pooling", "generate", "draft"])
    def test_runner_is_preserved(self, runner):
        dynamo_cfg = _make_dynamo_config()
        engine_cfg = _make_engine_config_with_runner(runner=runner)

        update_engine_config_with_dynamo(dynamo_cfg, engine_cfg)

        assert engine_cfg.runner == runner


class TestEngineForwardPassMetricsActivation:
    """vLLM's own stats feed the FPMs where the installed version has them."""

    @pytest.fixture(autouse=True)
    def _vllm_reports_idle_state(self, monkeypatch):
        monkeypatch.setattr(
            "dynamo.vllm.args.SchedulerStats",
            SimpleNamespace(__dataclass_fields__={"engine_idle": None}),
        )
        monkeypatch.delenv("DYN_FORWARDPASS_METRIC_PORT", raising=False)

    @pytest.mark.parametrize("source", ["trace", "port"])
    def test_engine_keeps_its_scheduler(self, monkeypatch, caplog, source):
        if source == "port":
            monkeypatch.setenv("DYN_FORWARDPASS_METRIC_PORT", "23456")
        dynamo_cfg = _make_dynamo_config(fpm_trace=source == "trace")
        engine_cfg = _make_engine_config_with_runner(
            scheduler_cls="example.CustomScheduler",
            enable_logging_iteration_details=False,
        )

        with caplog.at_level(logging.WARNING, logger="dynamo.vllm.args"):
            update_engine_config_with_dynamo(dynamo_cfg, engine_cfg)

        assert dynamo_cfg.engine_fpm is True
        assert engine_cfg.scheduler_cls == "example.CustomScheduler"
        assert caplog.text == ""
        # setup_vllm_engine decides once it knows how the engine runs.
        assert engine_cfg.enable_logging_iteration_details is False

    def test_headless_node_times_iterations_for_the_leader(self, caplog):
        dynamo_cfg = _make_dynamo_config(fpm_trace=True, headless=True)
        engine_cfg = _make_engine_config_with_runner(
            scheduler_cls=None, enable_logging_iteration_details=False
        )

        with caplog.at_level(logging.WARNING, logger="dynamo.vllm.args"):
            update_engine_config_with_dynamo(dynamo_cfg, engine_cfg)

        assert engine_cfg.enable_logging_iteration_details is True
        assert engine_cfg.scheduler_cls is None
        assert caplog.text == ""

    def test_self_benchmark_keeps_the_instrumented_scheduler(self, tmp_path):
        dynamo_cfg = _make_dynamo_config(
            fpm_trace=True,
            benchmark_mode="agg",
            benchmark_output_path=str(tmp_path / "benchmark_results.json"),
        )
        engine_cfg = _make_engine_config_with_runner(scheduler_cls=None)

        update_engine_config_with_dynamo(dynamo_cfg, engine_cfg)

        assert dynamo_cfg.engine_fpm is False
        assert (
            engine_cfg.scheduler_cls
            == "dynamo.vllm.instrumented_scheduler.InstrumentedScheduler"
        )

    def test_disabled_metrics_leave_the_engine_alone(self):
        dynamo_cfg = _make_dynamo_config()
        engine_cfg = _make_engine_config_with_runner(scheduler_cls=None)

        update_engine_config_with_dynamo(dynamo_cfg, engine_cfg)

        assert dynamo_cfg.engine_fpm is False

    def test_engine_setup_selects_the_source_before_the_engine_starts(
        self, monkeypatch, tmp_path
    ):
        setup = _engine_setup(monkeypatch, tmp_path)
        setup.config.engine_fpm = True
        fpm = Mock()

        def select(vllm_config):
            assert vllm_config is setup.vllm_config
            setup.order.append("select_fpm_source")
            return fpm

        monkeypatch.setattr(setup.main, "select_fpm_source", select)
        stat_logger = SimpleNamespace(embedding_worker=False, fpm=None)

        setup.main.setup_vllm_engine(setup.config, stat_logger)

        assert setup.order == [
            "create_engine_config",
            "select_fpm_source",
            "engine_factory",
        ]
        assert stat_logger.fpm is fpm

    def test_relay_setup_starts_the_engine_metrics(self):
        vllm_main = _load_vllm_main()
        endpoint = SimpleNamespace(connection_id=lambda: 42)
        fpm = Mock()

        relays = vllm_main.setup_fpm_relay(
            _make_dynamo_config(fpm_trace=True),
            endpoint,
            SimpleNamespace(),
            SimpleNamespace(fpm=fpm),
        )

        fpm.start.assert_called_once_with(endpoint, "42")
        assert relays == [fpm.start.return_value]


class TestForwardPassMetricsActivation:
    """FPM tracing should activate InstrumentedScheduler on a vLLM without the
    stats that replace it."""

    @pytest.fixture(autouse=True)
    def _vllm_without_idle_state(self, monkeypatch):
        monkeypatch.setattr(
            "dynamo.vllm.args.SchedulerStats", SimpleNamespace(__dataclass_fields__={})
        )

    def test_cli_flag_enables_trace_and_exports_env(self, monkeypatch, mock_vllm_cli):
        monkeypatch.delenv("DYN_FORWARDPASS_METRIC_PORT", raising=False)
        monkeypatch.setenv("DYN_FPM_TRACE", "0")
        mock_vllm_cli("--fpm-trace", "--model", "Qwen/Qwen3-0.6B")

        config = parse_args()

        assert config.fpm_trace is True
        assert os.environ["DYN_FPM_TRACE"] == "1"
        assert (
            config.engine_args.scheduler_cls
            == "dynamo.vllm.instrumented_scheduler.InstrumentedScheduler"
        )

    def test_trace_enables_instrumented_scheduler_with_default_port(self, monkeypatch):
        monkeypatch.delenv("DYN_FORWARDPASS_METRIC_PORT", raising=False)
        dynamo_cfg = _make_dynamo_config(fpm_trace=True)
        engine_cfg = _make_engine_config_with_runner(scheduler_cls=None)

        update_engine_config_with_dynamo(dynamo_cfg, engine_cfg)

        assert (
            engine_cfg.scheduler_cls
            == "dynamo.vllm.instrumented_scheduler.InstrumentedScheduler"
        )
        assert envs.DYN_FORWARDPASS_METRIC_PORT == 20380

    def test_explicit_port_wins_when_trace_is_enabled(self, monkeypatch):
        monkeypatch.setenv("DYN_FORWARDPASS_METRIC_PORT", "23456")
        dynamo_cfg = _make_dynamo_config(fpm_trace=True)
        engine_cfg = _make_engine_config_with_runner(scheduler_cls=None)

        update_engine_config_with_dynamo(dynamo_cfg, engine_cfg)

        assert (
            engine_cfg.scheduler_cls
            == "dynamo.vllm.instrumented_scheduler.InstrumentedScheduler"
        )
        assert envs.DYN_FORWARDPASS_METRIC_PORT == 23456

    def test_disabled_trace_does_not_start_relay(self, monkeypatch):
        vllm_main = _load_vllm_main()
        monkeypatch.delenv("DYN_FORWARDPASS_METRIC_PORT", raising=False)
        dynamo_cfg = _make_dynamo_config()
        engine_cfg = _make_engine_config_with_runner(scheduler_cls=None)

        update_engine_config_with_dynamo(dynamo_cfg, engine_cfg)
        assert (
            vllm_main.setup_fpm_relay(dynamo_cfg, SimpleNamespace(), SimpleNamespace())
            is None
        )

        assert engine_cfg.scheduler_cls is None

    def test_custom_scheduler_warns_and_serving_configuration_continues(
        self, monkeypatch, caplog
    ):
        monkeypatch.delenv("DYN_FORWARDPASS_METRIC_PORT", raising=False)
        dynamo_cfg = _make_dynamo_config(fpm_trace=True)
        engine_cfg = _make_engine_config_with_runner(
            scheduler_cls="example.CustomScheduler"
        )

        with caplog.at_level(logging.WARNING, logger="dynamo.vllm.args"):
            update_engine_config_with_dynamo(dynamo_cfg, engine_cfg)

        assert engine_cfg.scheduler_cls == "example.CustomScheduler"
        assert "InstrumentedScheduler will NOT be injected" in caplog.text

    def test_trace_only_groups_worker_ranks_on_default_ports(self, monkeypatch):
        vllm_main = _load_vllm_main()
        monkeypatch.delenv("DYN_FORWARDPASS_METRIC_PORT", raising=False)
        monkeypatch.setattr(
            vllm_main, "get_dp_range_for_worker", lambda _config: (4, 2)
        )

        constructed = []

        class FakeRelay:
            @classmethod
            def for_ranks(cls, endpoint, first_rank, sockets):
                constructed.append((endpoint, first_rank, sockets))
                return cls()

        monkeypatch.setattr(dynamo_llm, "FpmEventRelay", FakeRelay, raising=False)
        dynamo_cfg = _make_dynamo_config(fpm_trace=True)
        endpoint = SimpleNamespace()

        relays = vllm_main.setup_fpm_relay(dynamo_cfg, endpoint, SimpleNamespace())

        assert relays is not None
        assert len(relays) == 1
        assert constructed == [
            (endpoint, 4, ["tcp://127.0.0.1:20384", "tcp://127.0.0.1:20385"])
        ]

    @pytest.mark.parametrize(
        ("overrides", "role"),
        [
            ({"embedding_worker": True}, "embedding"),
            ({"classify_worker": True}, "classify"),
            ({"transcription_worker": True}, "transcription"),
            ({"headless": True}, "headless"),
            (
                {"disaggregation_mode": DisaggregationMode.ENCODE},
                "multimodal encode",
            ),
        ],
    )
    def test_trace_does_not_inject_scheduler_without_relay(
        self,
        monkeypatch,
        caplog,
        overrides,
        role,
    ):
        monkeypatch.delenv("DYN_FORWARDPASS_METRIC_PORT", raising=False)
        dynamo_cfg = _make_dynamo_config(fpm_trace=True, **overrides)
        engine_cfg = _make_engine_config_with_runner(scheduler_cls=None)

        with caplog.at_level(logging.WARNING, logger="dynamo.vllm.args"):
            update_engine_config_with_dynamo(dynamo_cfg, engine_cfg)

        assert engine_cfg.scheduler_cls is None
        assert f"vLLM {role} workers do not create a Dynamo FPM relay" in caplog.text

    def test_explicit_port_preserves_legacy_activation_for_unsupported_role(
        self, monkeypatch
    ):
        monkeypatch.setenv("DYN_FORWARDPASS_METRIC_PORT", "23456")
        dynamo_cfg = _make_dynamo_config(embedding_worker=True)
        engine_cfg = _make_engine_config_with_runner(scheduler_cls=None)

        update_engine_config_with_dynamo(dynamo_cfg, engine_cfg)

        assert (
            engine_cfg.scheduler_cls
            == "dynamo.vllm.instrumented_scheduler.InstrumentedScheduler"
        )

    def test_benchmark_does_not_reapply_trace_scheduler(
        self, monkeypatch, caplog, tmp_path
    ):
        monkeypatch.delenv("DYN_FORWARDPASS_METRIC_PORT", raising=False)
        dynamo_cfg = _make_dynamo_config(
            fpm_trace=True,
            benchmark_mode="agg",
            benchmark_warmup_iterations=5,
            benchmark_output_path=str(tmp_path / "benchmark_results.json"),
            benchmark_timeout=300,
        )
        engine_cfg = _make_engine_config_with_runner(scheduler_cls=None)

        with caplog.at_level(logging.INFO, logger="dynamo.vllm.args"):
            update_engine_config_with_dynamo(dynamo_cfg, engine_cfg)

        assert (
            engine_cfg.scheduler_cls
            == "dynamo.vllm.instrumented_scheduler.InstrumentedScheduler"
        )
        assert "Forward pass metrics enabled" in caplog.text
        assert "Benchmark mode: auto-enabling InstrumentedScheduler" not in caplog.text


@pytest.mark.parametrize("benchmark_mode", [None, "prefill", "decode", "agg"])
@pytest.mark.parametrize("initial_metrics", [False, True])
def test_cuda_graph_dispatch_metrics_enabled_only_for_benchmark(
    benchmark_mode, initial_metrics
):
    dynamo_cfg = _make_dynamo_config(benchmark_mode=benchmark_mode)
    engine_cfg = _make_engine_config_with_runner(
        scheduler_cls=None, cudagraph_metrics=initial_metrics
    )

    update_engine_config_with_dynamo(dynamo_cfg, engine_cfg)

    assert engine_cfg.cudagraph_metrics is (
        True if benchmark_mode is not None else initial_metrics
    )


def test_benchmark_cudagraph_metrics_auto_enabled_is_recorded_for_restore():
    dynamo_cfg = _make_dynamo_config(benchmark_mode="agg")
    engine_cfg = _make_engine_config_with_runner(
        scheduler_cls=None, cudagraph_metrics=False
    )

    update_engine_config_with_dynamo(dynamo_cfg, engine_cfg)

    assert engine_cfg.cudagraph_metrics is True
    bench = dynamo_cfg._benchmark_additional_config
    assert bench["cudagraph_metrics_auto_enabled"] is True


def test_benchmark_cudagraph_metrics_user_enabled_is_left_alone_and_not_recorded():
    dynamo_cfg = _make_dynamo_config(benchmark_mode="agg")
    engine_cfg = _make_engine_config_with_runner(
        scheduler_cls=None, cudagraph_metrics=True
    )

    update_engine_config_with_dynamo(dynamo_cfg, engine_cfg)

    assert engine_cfg.cudagraph_metrics is True
    bench = dynamo_cfg._benchmark_additional_config
    assert "cudagraph_metrics_auto_enabled" not in bench


@pytest.mark.parametrize(
    "gc_policy, configured, expected",
    [
        (
            None,
            "",
            "dynamo.vllm.benchmark_worker_extension.FpmBenchmarkWorkerExtension",
        ),
        ("freeze", "", "dynamo.vllm.gc_policy.FpmGcWorkerExtension"),
        (None, "user.Extension", "user.Extension"),
    ],
)
def test_benchmark_cudagraph_metrics_restore_reaches_workers_by_extension(
    monkeypatch, gc_policy, configured, expected
):
    if gc_policy is None:
        monkeypatch.delenv("DYN_FPM_GC_POLICY", raising=False)
    else:
        monkeypatch.setenv("DYN_FPM_GC_POLICY", gc_policy)
    dynamo_cfg = _make_dynamo_config(benchmark_mode="agg")
    engine_cfg = _make_engine_config_with_runner(
        scheduler_cls=None, cudagraph_metrics=False, worker_extension_cls=configured
    )

    update_engine_config_with_dynamo(dynamo_cfg, engine_cfg)

    # Both Dynamo classes provide the restore method; a user's class is kept.
    assert engine_cfg.worker_extension_cls == expected
    bench = dynamo_cfg._benchmark_additional_config
    assert bench["cudagraph_metrics_auto_enabled"] is True


@pytest.mark.parametrize(
    "gc_policy, configured, installed, user_class",
    [
        pytest.param(None, "", True, None, id="benchmark-extension-injected"),
        pytest.param("freeze", "", True, None, id="gc-extension-injected"),
        pytest.param(
            None, "user.Extension", False, "user.Extension", id="users-own-class"
        ),
        pytest.param(
            None,
            "dynamo.vllm.benchmark_worker_extension.FpmBenchmarkWorkerExtension",
            True,
            None,
            id="benchmark-extension-named-by-the-user",
        ),
        pytest.param(
            "freeze",
            "dynamo.vllm.gc_policy.FpmGcWorkerExtension",
            True,
            None,
            id="gc-extension-named-by-the-user",
        ),
    ],
)
def test_benchmark_cudagraph_metrics_worker_extension_installed_is_recorded(
    monkeypatch, gc_policy, configured, installed, user_class
):
    """The launcher calls the model workers by name only when the class they
    load is one of Dynamo's; for a user's own class it records which one."""
    if gc_policy is None:
        monkeypatch.delenv("DYN_FPM_GC_POLICY", raising=False)
    else:
        monkeypatch.setenv("DYN_FPM_GC_POLICY", gc_policy)
    dynamo_cfg = _make_dynamo_config(benchmark_mode="agg")
    engine_cfg = _make_engine_config_with_runner(
        scheduler_cls=None, cudagraph_metrics=False, worker_extension_cls=configured
    )

    update_engine_config_with_dynamo(dynamo_cfg, engine_cfg)

    bench = dynamo_cfg._benchmark_additional_config
    assert bench["worker_extension_installed"] is installed
    assert bench.get("user_worker_extension_cls") == user_class


def test_benchmark_cudagraph_metrics_user_enabled_still_gets_the_worker_extension(
    monkeypatch,
):
    """The engine probe needs the extension in every benchmark run, not only
    when Dynamo turned cudagraph_metrics on."""
    monkeypatch.delenv("DYN_FPM_GC_POLICY", raising=False)
    dynamo_cfg = _make_dynamo_config(benchmark_mode="agg")
    engine_cfg = _make_engine_config_with_runner(
        scheduler_cls=None, cudagraph_metrics=True, worker_extension_cls=""
    )

    update_engine_config_with_dynamo(dynamo_cfg, engine_cfg)

    assert engine_cfg.worker_extension_cls == (
        "dynamo.vllm.benchmark_worker_extension.FpmBenchmarkWorkerExtension"
    )
    bench = dynamo_cfg._benchmark_additional_config
    assert "cudagraph_metrics_auto_enabled" not in bench
    assert bench["worker_extension_installed"] is True


def test_benchmark_cudagraph_metrics_absent_option_is_not_recorded():
    """A vLLM without the option: nothing is enabled, so nothing is restored."""
    dynamo_cfg = _make_dynamo_config(benchmark_mode="agg")
    engine_cfg = _make_engine_config_with_runner(scheduler_cls=None)

    update_engine_config_with_dynamo(dynamo_cfg, engine_cfg)

    assert not hasattr(engine_cfg, "cudagraph_metrics")
    bench = dynamo_cfg._benchmark_additional_config
    assert "cudagraph_metrics_auto_enabled" not in bench


class TestEmbeddingWorkerFlag:
    """Parsing + validation for --embedding-worker."""

    def test_default_false(self, mock_vllm_cli):
        """Without --embedding-worker, the flag is False."""
        mock_vllm_cli("--model", "Qwen/Qwen3-0.6B")
        config = parse_args()
        assert config.embedding_worker is False
        assert config.embedding_worker_processes == 1

    def test_flag_sets_true(self, mock_vllm_cli):
        """--embedding-worker on its own with default agg mode parses cleanly."""
        mock_vllm_cli(
            "--model",
            "Qwen/Qwen3-0.6B",
            "--embedding-worker",
            "--runner",
            "pooling",
        )
        config = parse_args()
        assert config.embedding_worker is True

    def test_embedding_worker_processes_parse(self, mock_vllm_cli):
        mock_vllm_cli(
            "--model",
            "Qwen/Qwen3-0.6B",
            "--embedding-worker",
            "--embedding-worker-processes",
            "8",
            "--runner",
            "pooling",
        )
        config = parse_args()
        assert config.embedding_worker_processes == 8

    def test_embedding_worker_processes_require_embedding_worker(self, mock_vllm_cli):
        mock_vllm_cli("--model", "Qwen/Qwen3-0.6B", "--embedding-worker-processes", "4")
        with pytest.raises(ValueError, match="requires --embedding-worker"):
            parse_args()

    def test_embedding_worker_processes_reject_data_parallel(self, mock_vllm_cli):
        mock_vllm_cli(
            "--model",
            "Qwen/Qwen3-0.6B",
            "--embedding-worker",
            "--embedding-worker-processes",
            "4",
            "--runner",
            "pooling",
            "--data-parallel-size",
            "2",
        )
        with pytest.raises(ValueError, match="data-parallel-size=1"):
            parse_args()

    def test_embedding_worker_processes_reject_lora(self, mock_vllm_cli):
        mock_vllm_cli(
            "--model",
            "Qwen/Qwen3-0.6B",
            "--embedding-worker",
            "--embedding-worker-processes",
            "4",
            "--runner",
            "pooling",
            "--enable-lora",
        )
        with pytest.raises(ValueError, match="--enable-lora"):
            parse_args()

    def test_rejects_prefill_disagg(self, mock_vllm_cli):
        """--embedding-worker combined with --disaggregation-mode prefill is rejected."""
        mock_vllm_cli(
            "--model",
            "Qwen/Qwen3-0.6B",
            "--embedding-worker",
            "--runner",
            "pooling",
            "--disaggregation-mode",
            "prefill",
            "--kv-transfer-config",
            '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}',
        )
        with pytest.raises(ValueError, match="--embedding-worker is only valid"):
            parse_args()

    def test_rejects_decode_disagg(self, mock_vllm_cli):
        """--embedding-worker combined with --disaggregation-mode decode is rejected."""
        mock_vllm_cli(
            "--model",
            "Qwen/Qwen3-0.6B",
            "--embedding-worker",
            "--runner",
            "pooling",
            "--disaggregation-mode",
            "decode",
        )
        with pytest.raises(ValueError, match="--embedding-worker is only valid"):
            parse_args()

    def test_rejects_multimodal_combo(self, mock_vllm_cli):
        """--embedding-worker combined with multimodal flags is rejected."""
        mock_vllm_cli(
            "--model",
            "Qwen/Qwen3-0.6B",
            "--embedding-worker",
            "--runner",
            "pooling",
            "--enable-multimodal",
        )
        with pytest.raises(
            ValueError, match="--embedding-worker cannot be combined with multimodal"
        ):
            parse_args()


class TestRealtimeWorkerFlag:
    """Parsing for the generic realtime worker mode."""

    def test_default_false(self, mock_vllm_cli):
        mock_vllm_cli("--model", "Qwen/Qwen3-0.6B")

        config = parse_args()

        assert config.realtime is False
        assert config.endpoint_types == "chat,completions"

    @pytest.mark.parametrize(
        ("endpoint_types", "openai_types"),
        [
            ("realtime", "none"),
            ("chat,realtime", "chat"),
            ("realtime, Chat ,completions", "chat,completions"),
        ],
    )
    def test_endpoint_type_sets_true(self, mock_vllm_cli, endpoint_types, openai_types):
        mock_vllm_cli("--model", "Qwen/Qwen3-0.6B", "--endpoint-types", endpoint_types)

        config = parse_args()

        assert config.realtime is True
        assert config.endpoint_types == openai_types

    def test_deprecated_flag_sets_true(self, mock_vllm_cli):
        mock_vllm_cli("--model", "Qwen/Qwen3-0.6B", "--realtime")

        with pytest.warns(FutureWarning, match="--endpoint-types realtime"):
            config = parse_args()

        assert config.realtime is True
        assert config.endpoint_types == "none"

    @pytest.mark.parametrize("endpoint_types", ["realtime,bogus", "realtime,none,chat"])
    def test_invalid_types_with_realtime_are_rejected(
        self, mock_vllm_cli, endpoint_types
    ):
        mock_vllm_cli("--model", "Qwen/Qwen3-0.6B", "--endpoint-types", endpoint_types)

        with pytest.raises(ValueError, match="(?i)endpoint type"):
            parse_args()


def test_build_sampling_params_openai_preserves_watermark_opt_out():
    params = vllm_handlers.build_sampling_params_openai(
        {"watermarking": False}, default_sampling_params={"watermarking": True}
    )
    assert params.watermarking is False


def test_build_sampling_params_openai_maps_max_thinking_tokens():
    from dynamo.vllm.handlers import build_sampling_params_openai

    request = {
        "model": "test-model",
        "prompt": "Solve: 1+1.",
        "max_tokens": 32,
        "nvext": {"max_thinking_tokens": 1024},
    }
    sp = build_sampling_params_openai(request, default_sampling_params={})
    assert sp.thinking_token_budget == 1024


def test_build_sampling_params_openai_maps_root_thinking_token_budget():
    from dynamo.vllm.handlers import build_sampling_params_openai

    request = {
        "model": "test-model",
        "prompt": "Solve: 1+1.",
        "max_tokens": 32,
        "thinking_token_budget": 2048,
    }
    sp = build_sampling_params_openai(request, default_sampling_params={})
    assert sp.thinking_token_budget == 2048


def test_build_sampling_params_openai_root_thinking_token_budget_overrides_nvext():
    from dynamo.vllm.handlers import build_sampling_params_openai

    request = {
        "model": "test-model",
        "prompt": "Solve: 1+1.",
        "max_tokens": 32,
        "thinking_token_budget": 2048,
        "nvext": {"max_thinking_tokens": 1024},
    }
    sp = build_sampling_params_openai(request, default_sampling_params={})
    assert sp.thinking_token_budget == 2048


@pytest.mark.asyncio
async def test_generate_text_mode_applies_nvext_cache_salt():
    from dynamo.vllm.handlers import DecodeWorkerHandler

    captured = {}

    class InputParams:
        def get_input_param(self, request, use_tokenizer):
            assert use_tokenizer is True
            return [1, 2, 3]

    class EngineClient:
        def generate(self, prompt, *args, **kwargs):
            captured["prompt"] = prompt

            async def gen():
                output = SimpleNamespace(index=0, text="ok", finish_reason=None)
                yield SimpleNamespace(outputs=[output])

            return gen()

    @asynccontextmanager
    async def abort_monitor(*args, **kwargs):
        yield

    handler = DecodeWorkerHandler.__new__(DecodeWorkerHandler)
    handler.__dict__.update(
        input_param_manager=InputParams(),
        default_sampling_params={},
        config=SimpleNamespace(disaggregation_mode=DisaggregationMode.AGGREGATED),
        engine_client=EngineClient(),
        _shutdown_on_engine_dead=lambda exc: None,
        _abort_monitor=abort_monitor,
        _to_local_dp_rank=lambda rank: None,
    )
    context = SimpleNamespace(trace_headers=lambda: {})
    request = {
        "model": "test-model",
        "prompt": "ignored after tokenization",
        "nvext": {"cache_salt": "tenant-a"},
    }

    chunks = [
        chunk
        async for chunk in DecodeWorkerHandler._generate_text_mode(
            handler, request, context, "req-1"
        )
    ]

    assert chunks
    assert captured["prompt"]["cache_salt"] == "dynamo-cache-salt:tenant-a"


@pytest.mark.asyncio
async def test_generate_text_mode_notifies_for_empty_decoded_token():
    from dynamo.vllm.handlers import DecodeWorkerHandler

    class InputParams:
        def get_input_param(self, request, use_tokenizer):
            assert use_tokenizer is True
            return [1, 2, 3]

    class Context:
        def __init__(self):
            self.notifications = 0

        def trace_headers(self):
            return {}

        def notify_first_token(self):
            self.notifications += 1

    context = Context()

    class EngineClient:
        def generate(self, prompt, *args, **kwargs):
            async def gen():
                yield SimpleNamespace(
                    outputs=[
                        SimpleNamespace(
                            index=0,
                            text="",
                            token_ids=[101],
                            finish_reason=None,
                        )
                    ]
                )
                assert context.notifications == 1
                yield SimpleNamespace(
                    outputs=[
                        SimpleNamespace(
                            index=0,
                            text="a",
                            token_ids=[101, 102],
                            finish_reason=None,
                        )
                    ]
                )

            return gen()

    @asynccontextmanager
    async def abort_monitor(*args, **kwargs):
        yield

    handler = DecodeWorkerHandler.__new__(DecodeWorkerHandler)
    handler.__dict__.update(
        input_param_manager=InputParams(),
        default_sampling_params={},
        config=SimpleNamespace(disaggregation_mode=DisaggregationMode.AGGREGATED),
        engine_client=EngineClient(),
        _shutdown_on_engine_dead=lambda exc: None,
        _abort_monitor=abort_monitor,
        _to_local_dp_rank=lambda rank: None,
    )
    request = {"model": "test-model", "prompt": "ignored after tokenization"}

    chunks = [
        chunk
        async for chunk in DecodeWorkerHandler._generate_text_mode(
            handler, request, context, "req-1"
        )
    ]

    assert chunks[0]["choices"][0]["delta"]["content"] == ""
    assert context.notifications == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_model", "with_outputs", "expected_model"),
    [
        pytest.param("requested-model", True, "requested-model", id="request"),
        pytest.param("requested-model", False, "requested-model", id="no-outputs"),
        pytest.param(None, True, "served-model", id="served-name-fallback"),
    ],
)
async def test_generate_text_mode_chunks_carry_the_model_name(
    request_model, with_outputs, expected_model
):
    class InputParams:
        def get_input_param(self, request, use_tokenizer):
            return [1, 2, 3]

    class EngineClient:
        def generate(self, prompt, *args, **kwargs):
            async def gen():
                output = SimpleNamespace(
                    index=0, text="hi", token_ids=[11], finish_reason=None
                )
                yield SimpleNamespace(outputs=[output] if with_outputs else [])

            return gen()

    @asynccontextmanager
    async def abort_monitor(*args, **kwargs):
        yield

    handler = vllm_handlers.DecodeWorkerHandler.__new__(
        vllm_handlers.DecodeWorkerHandler
    )
    handler.__dict__.update(
        input_param_manager=InputParams(),
        default_sampling_params={},
        engine_client=EngineClient(),
        _abort_monitor=abort_monitor,
        _to_local_dp_rank=lambda rank: None,
        _served_model_name="served-model",
    )
    context = SimpleNamespace(trace_headers=lambda: {}, notify_first_token=lambda: None)
    request = {"prompt": "hi"}
    if request_model is not None:
        request["model"] = request_model

    chunks = [
        chunk
        async for chunk in vllm_handlers.DecodeWorkerHandler._generate_text_mode(
            handler, request, context, "req-1"
        )
    ]

    assert [chunk["model"] for chunk in chunks] == [expected_model]


@pytest.mark.parametrize("enabled", [True, False])
def test_maybe_freeze_gc_after_init_runs_once(monkeypatch, enabled):
    vllm_main = _load_vllm_main()
    freeze = Mock()
    monkeypatch.setattr(vllm_main, "freeze_gc_heap", freeze)
    monkeypatch.setattr(vllm_main, "_gc_frozen_after_init", False)

    vllm_main.maybe_freeze_gc_after_init(enabled)
    vllm_main.maybe_freeze_gc_after_init(enabled)

    assert freeze.call_count == (1 if enabled else 0)


def _stub_register_vllm_model_deps(monkeypatch, vllm_main, dp_size=1):
    # Keep the real runtime config and LoRA capacity calculation; stub unrelated
    # capability publishers so tests check the card passed to registration.
    for name in (
        "publish_json_multimodal_capability",
        "publish_vllm_structural_tag_reasoning_policy",
        "publish_vllm_structural_tag_backend",
        "publish_vllm_llguidance_lark_grammar",
        "publish_vllm_qwen_video_processor_contract",
        "publish_vllm_nemotron_video_processor_contract",
        "publish_vllm_decision_capability",
        "apply_data_parallel_runtime_config",
        "publish_kv_hint_capabilities",
        "publish_vllm_token_budget",
        "publish_vllm_max_logprobs",
        "apply_topology_config",
        "_register_model_source_path",
        "build_router_config",
        "should_register_model_ignore_weights",
    ):
        monkeypatch.setattr(vllm_main, name, Mock())
    monkeypatch.setattr(vllm_main, "get_dp_range_for_worker", lambda _: (0, dp_size))
    monkeypatch.setattr(vllm_main, "state_agent_settings", lambda _: None)
    monkeypatch.setattr(
        vllm_main, "publish_engine_generate_capability", lambda *_: False
    )
    monkeypatch.setattr(vllm_main, "get_spec_decode_runtime_data", lambda *_: None)
    monkeypatch.setattr(
        vllm_main, "create_frontend_media_config", lambda _: (None, None)
    )


def _register_vllm_model_config(enable_lora=False):
    return Mock(
        freeze_gc_after_init=True,
        dyn_default_thinking_mode=None,
        dyn_tool_call_parser=None,
        dyn_reasoning_parser=None,
        enable_local_indexer=False,
        use_kv_events=False,
        kv_state_endpoint=None,
        exclude_tools_when_tool_choice_none=False,
        structural_tag=None,
        engine_args=SimpleNamespace(
            enable_lora=enable_lora,
            max_loras=3,
            stream_interval=None,
            kv_transfer_config=None,
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("enable_lora", [True, False])
@pytest.mark.parametrize(
    "model_type,worker_type,lora_capable",
    [
        (dynamo_llm.ModelType.Chat, dynamo_llm.WorkerType.Aggregated, True),
        (dynamo_llm.ModelType.Chat, dynamo_llm.WorkerType.Decode, True),
        (dynamo_llm.ModelType.Prefill, dynamo_llm.WorkerType.Prefill, True),
        (dynamo_llm.ModelType.Embedding, dynamo_llm.WorkerType.Aggregated, False),
        (
            dynamo_llm.ModelType.Classify | dynamo_llm.ModelType.Pooling,
            dynamo_llm.WorkerType.Aggregated,
            False,
        ),
    ],
)
async def test_register_vllm_model_publishes_lora_registration_contract(
    monkeypatch, enable_lora, model_type, worker_type, lora_capable
):
    vllm_main = _load_vllm_main()
    order: list[str] = []
    monkeypatch.setattr(
        vllm_main, "freeze_gc_heap", lambda: order.append("freeze_gc_heap")
    )
    monkeypatch.setattr(vllm_main, "_gc_frozen_after_init", False)

    async def fake_register_model(*_args, **kwargs):
        order.append("register_model")
        runtime_data = kwargs["runtime_config"].runtime_data
        if enable_lora and lora_capable:
            assert json.loads(runtime_data["lora_requires_registration"]) is True
            assert kwargs["max_gpu_lora_count"] == 3
        else:
            assert "lora_requires_registration" not in runtime_data
            assert kwargs["max_gpu_lora_count"] is None

    monkeypatch.setattr(vllm_main, "register_model", fake_register_model)
    _stub_register_vllm_model_deps(monkeypatch, vllm_main)
    monkeypatch.setattr(vllm_main, "per_rank_kv_blocks", lambda blocks, _: blocks)
    monkeypatch.setattr(
        vllm_main,
        "get_engine_cache_info",
        lambda _: {
            "num_gpu_blocks": 16,
            "max_num_seqs": 8,
            "max_num_batched_tokens": 512,
            "block_size": 16,
            "kv_event_block_size": 16,
        },
    )

    config = _register_vllm_model_config(enable_lora)
    vllm_config = Mock(lora_config=None, model_config=Mock(max_model_len=2048))
    vllm_config.num_hash_lookahead_tokens = 0

    await vllm_main.register_vllm_model(
        dynamo_llm.ModelInput.Tokens,
        model_type,
        Mock(),
        config,
        Mock(),
        vllm_config,
        worker_type=worker_type,
    )

    assert order == ["freeze_gc_heap", "register_model"]


async def _register_with_num_gpu_blocks(monkeypatch, num_gpu_blocks, dp_size=1):
    vllm_main = _load_vllm_main()
    register_model = AsyncMock()
    monkeypatch.setattr(vllm_main, "register_model", register_model)
    monkeypatch.setattr(vllm_main, "freeze_gc_heap", Mock())
    monkeypatch.setattr(vllm_main, "_gc_frozen_after_init", False)
    _stub_register_vllm_model_deps(monkeypatch, vllm_main, dp_size)
    # get_engine_cache_info runs for real against this config.
    vllm_config = Mock(
        lora_config=None,
        model_config=Mock(max_model_len=2048),
        additional_config=None,
        cache_config=SimpleNamespace(num_gpu_blocks=num_gpu_blocks, block_size=16),
        scheduler_config=SimpleNamespace(max_num_seqs=8, max_num_batched_tokens=512),
    )
    vllm_config.num_hash_lookahead_tokens = 0

    await vllm_main.register_vllm_model(
        dynamo_llm.ModelInput.Tokens,
        dynamo_llm.ModelType.Chat,
        Mock(),
        _register_vllm_model_config(),
        SimpleNamespace(vllm_config=vllm_config),
        vllm_config,
        worker_type=dynamo_llm.WorkerType.Aggregated,
    )
    return register_model


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "num_gpu_blocks,dp_size,expected",
    [(4096, 1, 4096), (4096, 2, 2048), (0, 1, 0)],
)
async def test_register_vllm_model_publishes_engine_kv_blocks(
    monkeypatch, num_gpu_blocks, dp_size, expected
):
    register_model = await _register_with_num_gpu_blocks(
        monkeypatch, num_gpu_blocks, dp_size
    )

    runtime_config = register_model.await_args.kwargs["runtime_config"]
    assert runtime_config.total_kv_blocks == expected


@pytest.mark.asyncio
async def test_register_vllm_model_rejects_missing_num_gpu_blocks(monkeypatch):
    with pytest.raises(RuntimeError, match="num_gpu_blocks"):
        await _register_with_num_gpu_blocks(monkeypatch, None)

    _load_vllm_main().register_model.assert_not_awaited()


@pytest.mark.parametrize(
    "backend,expected",
    [
        ("auto", True),
        ("xgrammar", True),
        ("guidance", False),
        ("outlines", False),
        ("lm-format-enforcer", False),
        ("future", None),
    ],
)
def test_publish_structural_tag_backend(backend, expected):
    main = _load_vllm_main()
    runtime = SimpleNamespace(set_engine_specific=Mock())
    main.publish_vllm_structural_tag_backend(
        runtime,
        SimpleNamespace(structured_outputs_config=SimpleNamespace(backend=backend)),
    )
    assert runtime.set_engine_specific.call_args_list == [
        (("vllm_structured_output_backend", json.dumps(backend)),),
        (("vllm_structural_tag_format_supported", json.dumps(expected)),),
    ]


@pytest.mark.parametrize(
    "rel_path,stub_module",
    [
        ("__main__.py", None),
        ("omni/__main__.py", "dynamo.vllm.omni.main"),
    ],
)
@pytest.mark.parametrize("initial,expected", [(None, "0"), ("1", "1")])
def test_vllm_entrypoints_default_use_hub_kernels_off(
    monkeypatch, rel_path, stub_module, initial, expected
):
    import runpy

    entrypoint = Path(__file__).resolve().parents[1] / rel_path
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    monkeypatch.setenv("USE_HUB_KERNELS", initial or "")
    if initial is None:
        monkeypatch.delenv("USE_HUB_KERNELS")
    if stub_module is not None:
        monkeypatch.setitem(sys.modules, stub_module, SimpleNamespace(main=Mock()))

    runpy.run_path(str(entrypoint), run_name="_test_vllm_entrypoint")
    assert os.environ["USE_HUB_KERNELS"] == expected
